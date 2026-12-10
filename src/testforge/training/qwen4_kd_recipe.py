"""Compatibility adapters, policy validators, and cost planner for `qwen4_35b_a3b_50k` KD waves.

Bridges `scripts/generate_qwen4_kd_pack.py` (`QWEN4_KD_PARQUET_SCHEMA`) outputs cleanly into
both downstream distillation lines without duplicating parsing logic:
  1. `herb-150m`: high-K (`noul`/`choice`/`score`, up to `120+` options via replay mixing) +
     reasoning offline KL/W-Clip training gated strictly against `herb-150m` (`43.03` Official /
     `42.61` `fixed-1k` DI).
  2. `EG2-Omni` (`arm_2g_modulewise`): English text KD + single/multi-image VQA soft KD with
     strict modulewise tower preservation (`85.62%` Photo Box / `88.33%` Audio / `97.50%`
     Multi-Image Box / `62.50%` `realworld_vqa` baseline) and `text_cal_keep_mm_unscaled`
     modality-aware calibration.

Delisted `herb-380m` models are strictly excluded across configs, targets, and validators.
"""

from __future__ import annotations

import argparse
import base64
import collections
import glob
import gzip
import hashlib
import json
import math
import random
import re
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from testforge.eval.eval_firewall import (
    _extract_row_fingerprints,
    bytes_sha256,
    check_source_path_and_split,
    file_sha256,
    normalize_text_for_hash,
    text_fingerprint,
)

DEFAULT_QWEN4_50K_DIR = Path("~/bucket/kd_packs/qwen4_35b_a3b_50k")

SUPPORTED_HOLDOUT_EXTENSIONS: frozenset[str] = frozenset(
    {".parquet", ".json", ".jsonl", ".ndjson", ".jsonl.gz", ".ndjson.gz"}
)

DEFAULT_HOLDOUT_MANIFEST_PATHS: dict[str, Path] = {
    "eval_firewall": Path("~/bucket/eval_harness/eval_firewall_v1.json"),
    "fixed1k": Path("~/bucket/eval_harness/eval/fixed-1k.jsonl.gz"),
    "sealed_gate": Path("~/bucket/eval_harness/eval_invariance_gate_v1/sealed_gate.jsonl"),
    "cert_suite_v2_needle_32k": Path("~/bucket/eval_harness/cert_suite_v2/needle_32k_cert_v2_manifest.jsonl"),
}

DEFAULT_EG2_VQA_CERT_MANIFEST_PATHS: tuple[Path, ...] = (
    Path("~/bucket/eval_harness/cert_suite_v2/needle_32k_cert_v2_manifest.jsonl"),
    Path("~/bucket/eval_harness/cert_suite_v2/realworld_multimodal_v2/manifest.jsonl"),
    Path("~/bucket/eval_harness/cert_suite_v2/real_box_cert_v2/manifest_cert_v2.jsonl"),
    Path("~/bucket/eval_harness/cert_suite_v2/multi_image_box_cert_v2/manifest_cert_v2.jsonl"),
)

HERB150M_PROD_BASELINES: dict[str, float] = {
    "official_di03_o1": 43.03,
    "official_di03_o2": 43.33,
    "fixed1k_di03_o1": 42.61,
    "sealed_negation_acc": 0.9906,
}

ARM2G_OMNI_BASELINES: dict[str, Any] = {
    "photo_box_gated_acc50": 0.8562,
    "photo_box_absent_fp_k": 5,
    "photo_box_absent_fp_n": 320,
    "audio_sealed_real_acc": 0.8833,
    "audio_sealed_ece": 0.05213,
    "multi_image_box_raw_acc50": 0.9750,
    "multi_image_box_gated_acc50": 0.4300,
    "multi_image_box_absent_fp": 0,
    "realworld_vqa_real_acc": 0.6250,
}

FORBIDDEN_DELISTED_MODEL_RE = re.compile(r"\bherb[-_]?380m\b", re.IGNORECASE)

BLOCKED_SOURCE_NAMES: frozenset[str] = frozenset(
    {
        # Blocked upstream datasets / research-only / non-commercial ToS sources
        "polyguard-itw",
        "wildguardmix",
        "wildjailbreak",
        "wildjailbreak-eval",
        "hackaprompt",
        "coconot",
        "jailbreakhub",
        "few-nerd",
        "refchecker",
        "dolly",
        "stackexchange",
        "exams",
        "sgd",
        "toxicchat",
        "summedits",
        "wildbench",
        "supergpqa",
        "shroom",
        "uner-ewt",
        "ai4privacy",
        "factbench",
        "shipped-factcheck",
        "shipped-modality",
        "shipped-feedback",
        "tensor-trust",
        "yahoo",
        "anyinstruct",
        # Blocked eval / sealed / calibration suites as training sources
        "eval",
        "test",
        "testdev",
        "val",
        "validation",
        "dev",
        "hold",
        "holdout",
        "fresh",
        "sealed",
        "fixed1k",
        "fixed-1k",
        "fixed_1k",
        "sealed_gate",
        "sealed-gate",
        "cert_suite",
        "cert-suite",
        "cert_suite_v2",
        "decision_index",
        "di03",
        "di_03",
        "amber_gold_val",
        "nli_144_confirmation",
        "public_core_val",
        "routing_cal",
        "v11_ood_cal",
        "v11_val_balanced",
        "when2call_pref_val",
        "eval_invariance_gate_v1",
        "multi_image_box_sealed_v1",
        "span_eval_sealed_v1",
        "entity_other_v1_sealed",
        "realworld_vqa_sealed",
    }
)

BLOCKED_SPLIT_NAMES: frozenset[str] = frozenset(
    {
        "eval",
        "test",
        "testdev",
        "val",
        "validation",
        "dev",
        "hold",
        "holdout",
        "fresh",
        "sealed",
        "fixed1k",
        "fixed_1k",
        "fixed-1k",
        "sealed_gate",
        "sealed-gate",
        "cert_suite",
        "cert-suite",
        "cert_suite_v2",
        "decision_index",
        "di03",
        "di_03",
    }
)

_BLOCKED_SPLIT_RE = re.compile(
    r"(?:^|[/_.-])(?:eval|test|testdev|val|validation|dev|hold|holdout|fresh|sealed|"
    r"fixed[-_]?1k|sealed[-_]?gate|cert[-_]?suite|decision[-_]?index|seed[-_]?9115)(?:[/_.-]|$)",
    re.IGNORECASE,
)

_BLOCKED_SOURCE_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"fixed[-_]?1k", re.IGNORECASE),
    re.compile(r"sealed[-_]?gate", re.IGNORECASE),
    re.compile(r"cert[-_]?suite", re.IGNORECASE),
    re.compile(r"decision[-_]?index", re.IGNORECASE),
    re.compile(r"eval[-_]?(?:sealed|cal|harness|invariance|suite|gate|only)", re.IGNORECASE),
    re.compile(r"(?:^|[/_.-])(?:eval|sealed|holdout|fresh|seed[-_]?9115)(?:[/_.-]|$)", re.IGNORECASE),
    re.compile(r"(?:^|[/_.-])(?:chartqa|gqa|mmlu|arc|hellaswag|winogrande|gsm8k|agieval)[-_]?(?:val|validation|test|testdev|dev|eval)(?:[/_.-]|$)", re.IGNORECASE),
    re.compile(r"(?:polyguard|wildguardmix|wildjailbreak|hackaprompt|coconot|jailbreakhub|few-nerd|refchecker|toxicchat|summedits|wildbench|supergpqa|tensor-trust|anyinstruct)", re.IGNORECASE),
)

_IMAGE_MIME_HDRS: tuple[bytes, ...] = (b"\x89PNG\r\n\x1a\n", b"\xff\xd8\xff", b"GIF87a", b"GIF89a", b"RIFF")

_LITERAL_PLACEHOLDER_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"`(?:photo|image|img|img_\d+|picture|frame|scene|screenshot|asset_[a-z0-9_]+)`", re.I), "the image"),
    (re.compile(r"<(?:image|photo|img|img_\d+|scene|exemplar|asset_key|visual|picture)>", re.I), "the image"),
    (re.compile(r"\bthe\s+the\s+image\b", re.I), "the image"),
    (re.compile(r"\bthis\s+the\s+image\b", re.I), "this image"),
    (re.compile(r"\bin\s+a\s+the\s+image\b", re.I), "in the image"),
)

# Verified read-only Vast.ai single-GPU quotes (`vast_fleet.py search`, 2026-12-04T22:42Z-22:44Z).
LIVE_SINGLE_GPU_VAST_QUOTES: dict[str, dict[str, Any]] = {
    "rtx_5090_1x": {
        "gpu_name": "1x RTX 5090",
        "offer_id": 63139427,
        "location": "California, US",
        "dph_usd": 0.47,
        "vram_gib": 31.8,
        "inet_down_mbps": 1684.0,
        "recommended_for": ["herb_150m_text_highk_reasoning", "eg2_omni_text_leg_grad_ckpt"],
    },
    "l40s_1x": {
        "gpu_name": "1x L40S",
        "offer_id": 58081963,
        "location": "Israel, IL",
        "dph_usd": 0.57,
        "vram_gib": 45.0,
        "inet_down_mbps": 907.0,
        "recommended_for": ["herb_150m_text_highk_reasoning", "eg2_omni_vqa_grad_ckpt"],
    },
    "h200_1x_ro": {
        "gpu_name": "1x H200",
        "offer_id": 63504576,
        "location": "Romania, RO",
        "dph_usd": 3.75,
        "vram_gib": 140.4,
        "inet_down_mbps": 895.0,
        "recommended_for": ["eg2_omni_arm2g_vqa_multi_image", "combined_track4_single_gpu"],
    },
    "h200_1x_us": {
        "gpu_name": "1x H200",
        "offer_id": 55289464,
        "location": "Georgia, US",
        "dph_usd": 5.26,
        "vram_gib": 140.4,
        "inet_down_mbps": 12575.0,
        "recommended_for": ["eg2_omni_arm2g_vqa_multi_image", "combined_track4_single_gpu"],
    },
    "b200_1x_us": {
        "gpu_name": "1x B200",
        "offer_id": 50255938,
        "location": "Oregon, US",
        "dph_usd": 7.50,
        "vram_gib": 180.0,
        "inet_down_mbps": 8441.0,
        "recommended_for": ["combined_track4_single_gpu_fast_turnaround"],
    },
}


def sanitize_vision_question_text(question: str) -> str:
    """Strip brittle literal image placeholders cleanly into natural phrasing."""
    out = str(question or "").strip()
    for pat, repl in _LITERAL_PLACEHOLDER_PATTERNS:
        out = pat.sub(repl, out)
    return re.sub(r"\s{2,}", " ", out).strip()


def _maybe_json_mapping(val: Any) -> Any:
    if isinstance(val, Mapping):
        return val
    if isinstance(val, str):
        s = val.strip()
        if (s.startswith("{") and s.endswith("}")) or (s.startswith("[") and s.endswith("]")):
            try:
                return json.loads(s)
            except Exception:
                return val
    return val


def _id_sha256(value: str) -> str:
    return hashlib.sha256(str(value).strip().encode("utf-8")).hexdigest()


def _extract_row_source_label(row: Mapping[str, Any]) -> str:
    for k in ("source", "source_family", "dataset", "benchmark", "source_repo", "source_path"):
        v = row.get(k)
        if v is not None and str(v).strip():
            return str(v).strip()
    return "unknown"


def _is_raw_image_bytes(data: bytes) -> bool:
    return any(data.startswith(hdr) for hdr in _IMAGE_MIME_HDRS)


def _decode_image_entry(val: Any) -> bytes | None:
    if isinstance(val, (bytes, bytearray)) and len(val) > 0:
        return bytes(val)
    if isinstance(val, Mapping):
        for k in ("bytes", "image_bytes", "bytes_b64", "image_bytes_b64", "b64", "data"):
            if val.get(k) is not None:
                dec = _decode_image_entry(val[k])
                if dec is not None:
                    return dec
        return None
    if isinstance(val, str):
        s = val.strip()
        if not s or (s.startswith("<") and s.endswith(">")) or s in ("<image>", "<image> <image>"):
            return None
        if s.startswith("data:image/") and ";base64," in s:
            s = s.split(";base64,", 1)[1].strip()
        # Reject short non-base64 tokens/filepaths cleanly
        if "/" in s and not s.startswith("/") and len(s) < 128 and "." in Path(s).name:
            return None
        try:
            raw = base64.b64decode(s, validate=True)
            if len(raw) > 8 and _is_raw_image_bytes(raw):
                return raw
            # Also allow synthetic PNG/JPEG-like base64 blobs >= 16 bytes when valid b64
            if len(raw) >= 16:
                return raw
        except Exception:
            return None
    return None


def _extract_row_image_payloads(
    row: Mapping[str, Any],
    *,
    pack_dir: Path | None = None,
) -> tuple[bytes | None, str | None, list[bytes], list[str]]:
    """Extract `(primary_bytes, primary_path, multi_bytes_list, multi_paths_list)` from flat or nested `QWEN4_KD_PARQUET_SCHEMA` rows."""
    img_bytes: bytes | None = None
    json_multi_bytes: list[bytes] = []
    raw_top_bytes = row.get("image_bytes")
    if isinstance(raw_top_bytes, (bytes, bytearray)) and len(raw_top_bytes) > 0:
        b = bytes(raw_top_bytes)
        if _is_raw_image_bytes(b):
            img_bytes = b
        else:
            parsed_top = _maybe_json_mapping(b.decode("utf-8", errors="ignore").strip())
            if isinstance(parsed_top, Sequence) and not isinstance(parsed_top, (str, bytes)):
                for item in parsed_top:
                    dec = _decode_image_entry(item)
                    if dec is not None:
                        json_multi_bytes.append(dec)
            elif isinstance(parsed_top, Mapping):
                for key in ("image_bytes_list", "images_b64", "image_b64_list", "images"):
                    seq = parsed_top.get(key)
                    if isinstance(seq, Sequence) and not isinstance(seq, (str, bytes)):
                        for item in seq:
                            dec = _decode_image_entry(item)
                            if dec is not None:
                                json_multi_bytes.append(dec)
            if not json_multi_bytes:
                img_bytes = b

    img_path_raw = row.get("image_path") or row.get("image_file") or row.get("img_path")
    img_path: str | None = None
    if img_path_raw:
        p = Path(str(img_path_raw))
        if not p.is_absolute() and pack_dir is not None:
            p = pack_dir / p
        img_path = str(p)

    img_bytes_list: list[bytes] = list(json_multi_bytes)
    img_paths: list[str] = []

    def _consume_seq(seq: Any, *, allow_paths: bool = True) -> None:
        if not isinstance(seq, Sequence) or isinstance(seq, (str, bytes)):
            return
        for item in seq:
            dec = _decode_image_entry(item)
            if dec is not None:
                img_bytes_list.append(dec)
            elif allow_paths and isinstance(item, (str, Path)):
                rs = str(item).strip()
                if not rs or (rs.startswith("<") and rs.endswith(">")):
                    continue
                p = Path(rs)
                if not p.is_absolute() and pack_dir is not None:
                    p = pack_dir / p
                img_paths.append(str(p))

    _consume_seq(row.get("image_bytes_list"), allow_paths=False)
    _consume_seq(row.get("images"), allow_paths=True)
    _consume_seq(row.get("image_paths"), allow_paths=True)

    parsed_state = _maybe_json_mapping(row.get("state"))
    if isinstance(parsed_state, Mapping):
        for skey in ("image_bytes_list", "images_b64", "image_b64_list", "extra_images_b64", "images"):
            _consume_seq(parsed_state.get(skey), allow_paths=(skey == "images"))
        _consume_seq(parsed_state.get("image_paths"), allow_paths=True)

    if img_bytes is not None and img_bytes_list:
        if img_bytes_list[0] != img_bytes:
            img_bytes_list = [img_bytes, *img_bytes_list]
    elif img_bytes is None and img_bytes_list:
        img_bytes = img_bytes_list[0]

    if img_path is not None and img_paths:
        if img_paths[0] != img_path:
            img_paths = [img_path, *img_paths]
    elif img_path is None and img_paths:
        img_path = img_paths[0]

    return img_bytes, img_path, img_bytes_list, img_paths


def _canonical_json_str(value: Any) -> str:
    parsed = _maybe_json_mapping(value)
    if isinstance(parsed, (Mapping, list, tuple)):
        return json.dumps(parsed, ensure_ascii=False, sort_keys=True, separators=(",", ":"), default=str)
    if parsed is None:
        return ""
    return str(parsed).strip()


def _canonical_norm_sha256(value: Any) -> str:
    norm = " ".join(_canonical_json_str(value).lower().split())
    if not norm:
        return ""
    return hashlib.sha256(norm.encode("utf-8")).hexdigest()


def _sq_sha256(state: Any, question: Any) -> str:
    s_norm = " ".join(_canonical_json_str(state).lower().split())
    q_norm = " ".join(_canonical_json_str(question).lower().split())
    return hashlib.sha256(f"{s_norm}\n{q_norm}".encode("utf-8")).hexdigest()


def _resolve_existing_image_path(raw_path: Any, base_dir: Path | None) -> Path | None:
    if raw_path is None:
        return None
    s = str(raw_path).strip()
    if not s or (s.startswith("<") and s.endswith(">")):
        return None
    p = Path(s).expanduser()
    if p.is_file():
        return p
    if base_dir is not None and not p.is_absolute():
        cand = base_dir / p
        if cand.is_file():
            return cand
        cand_imgs = base_dir / "images" / p.name
        if cand_imgs.is_file():
            return cand_imgs
    elif base_dir is not None:
        cand_imgs = base_dir / "images" / p.name
        if cand_imgs.is_file():
            return cand_imgs
    return None


def extract_canonical_row_identities(
    row: Mapping[str, Any],
    *,
    base_dir: Path | None = None,
) -> dict[str, set[str]]:
    """Extract canonical ID, text-fingerprint, state, `(state, question)`, and embedded/path image hashes.

    Mirrors `generate_qwen4_kd_pack.BlockedEvalRegistry._collect_row_identities` and
    `eval_firewall._extract_row_fingerprints` while additionally hashing path-backed images
    from disk so changed-ID or embedded-vs-path-backed eval duplicates cannot slip through.
    """
    case_ids: set[str] = set()
    id_hashes: set[str] = set()
    family_id_hashes: set[str] = set()
    state_hashes: set[str] = set()
    sq_hashes: set[str] = set()
    text_hashes: set[str] = set()
    image_hashes: set[str] = set()

    for id_k in ("id", "source_id", "row_id", "case_id", "item_id", "run_id", "uid", "example_id", "question_id", "triplet_id"):
        val = row.get(id_k)
        if val is not None and str(val).strip():
            sv = str(val).strip()
            case_ids.add(sv)
            id_hashes.add(_id_sha256(sv))
            if ":" in sv:
                base_id = sv.rsplit(":", 1)[0].strip()
                if base_id:
                    case_ids.add(base_id)
                    id_hashes.add(_id_sha256(base_id))

    fam = row.get("family_id")
    if fam is not None and str(fam).strip():
        fs = str(fam).strip()
        case_ids.add(fs)
        id_hashes.add(_id_sha256(fs))
        family_id_hashes.add(_id_sha256(fs))

    ev = row.get("_evaluation")
    if isinstance(ev, Mapping) and ev.get("run_id"):
        sv = str(ev["run_id"]).strip()
        case_ids.add(sv)
        id_hashes.add(_id_sha256(sv))

    fw_hashes, fw_ids = _extract_row_fingerprints(row)
    text_hashes.update(h.lower() for h in fw_hashes if h)
    for cid in fw_ids:
        if cid:
            case_ids.add(cid)
            id_hashes.add(_id_sha256(cid))

    state = row.get("state")
    parsed_state = _maybe_json_mapping(state)
    st_canon = _canonical_json_str(state)
    if state is not None and st_canon not in ("", "{}", "[]", "null"):
        if len(st_canon) >= 16:
            st_h = _canonical_norm_sha256(state)
            if st_h:
                state_hashes.add(st_h)
        for st_variant in (state, parsed_state, st_canon):
            fp = text_fingerprint(st_variant)
            if fp:
                text_hashes.add(fp)

    for hk in ("text_hash", "state_hash", "sq_hash"):
        hv = row.get(hk)
        if isinstance(hv, str) and len(hv.strip()) >= 16:
            hl = hv.strip().lower()
            text_hashes.add(hl)
            if hk == "state_hash":
                state_hashes.add(hl)
            elif hk == "sq_hash":
                sq_hashes.add(hl)

    for qk in ("question", "instructions", "prompt"):
        qv = row.get(qk)
        if qv is not None:
            sq_hashes.add(_sq_sha256(state, qv))
            parsed_q = _maybe_json_mapping(qv)
            q_canon = _canonical_json_str(qv)
            for q_variant in (qv, parsed_q, q_canon):
                fp = text_fingerprint(q_variant)
                if fp:
                    text_hashes.add(fp)
            for st_v, q_v in ((parsed_state, parsed_q), (st_canon, q_canon)):
                combined = f"{normalize_text_for_hash(st_v)} || {normalize_text_for_hash(q_v)}"
                fp_c = text_fingerprint(combined)
                if fp_c:
                    text_hashes.add(fp_c)

    qs = _maybe_json_mapping(row.get("questions"))
    if isinstance(qs, Mapping):
        for qid, qspec in qs.items():
            if not isinstance(qspec, Mapping):
                continue
            q_raw = qspec.get("instructions")
            if q_raw is None:
                q_raw = qspec.get("prompt")
            if q_raw is None:
                q_raw = qspec.get("question")
            if q_raw is None:
                q_raw = str(qid)
            sq_hashes.add(_sq_sha256(state, q_raw))
            parsed_q = _maybe_json_mapping(q_raw)
            q_canon = _canonical_json_str(q_raw)
            for st_v, q_v in ((parsed_state, parsed_q), (st_canon, q_canon)):
                combined = f"{normalize_text_for_hash(st_v)} || {normalize_text_for_hash(q_v)}"
                fp_c = text_fingerprint(combined)
                if fp_c:
                    text_hashes.add(fp_c)

    img_b, img_p, img_bl, img_pl = _extract_row_image_payloads(row, pack_dir=base_dir)
    for ib in (img_bl if img_bl else ([img_b] if img_b is not None else [])):
        image_hashes.add(bytes_sha256(ib).lower())

    for ik in (
        "image_sha256",
        "image_raw_sha256",
        "image_rgb_sha256",
        "scene_sha256",
        "scene_raw_sha256",
        "exemplar_sha256",
        "exemplar_raw_sha256",
    ):
        iv = row.get(ik)
        if isinstance(iv, str) and len(iv.strip()) >= 16:
            image_hashes.add(iv.strip().lower())

    path_candidates: list[Any] = []
    if img_p:
        path_candidates.append(img_p)
    path_candidates.extend(img_pl)
    for pk in ("scene_path", "exemplar_path", "image_path", "image_file", "img_path"):
        if row.get(pk) is not None:
            path_candidates.append(row.get(pk))
    raw_im = row.get("image")
    if isinstance(raw_im, Mapping) and raw_im.get("path"):
        path_candidates.append(raw_im["path"])
    elif isinstance(raw_im, str):
        path_candidates.append(raw_im)
    seen_img_paths: set[Path] = set()
    for pc in path_candidates:
        resolved = _resolve_existing_image_path(pc, base_dir)
        if resolved is not None:
            rp = resolved.resolve()
            if rp not in seen_img_paths:
                seen_img_paths.add(rp)
                image_hashes.add(file_sha256(rp).lower())

    return {
        "case_ids": case_ids,
        "id_hashes": id_hashes,
        "family_id_hashes": family_id_hashes,
        "state_hashes": state_hashes,
        "sq_hashes": sq_hashes,
        "text_hashes": text_hashes,
        "image_hashes": image_hashes,
    }


def _iter_holdout_manifest_records(path: Path) -> tuple[str, list[dict[str, Any]] | Any]:
    """Load records or an `EvalFirewallIndex` from `.json`, `.jsonl`, `.ndjson`, `.jsonl.gz`, `.ndjson.gz`, or `.parquet`."""
    from testforge.eval.eval_firewall import EvalFirewallIndex

    if not path.is_file():
        raise FileNotFoundError(f"Holdout manifest/firewall not found: {path}")
    low = path.name.lower()
    if not any(low.endswith(ext) for ext in SUPPORTED_HOLDOUT_EXTENSIONS):
        raise ValueError(
            f"Unsupported holdout manifest extension for {path!s}; "
            f"expected one of {sorted(SUPPORTED_HOLDOUT_EXTENSIONS)}"
        )

    if low.endswith(".parquet"):
        import pyarrow.parquet as pq

        pf = pq.ParquetFile(str(path))
        rows: list[dict[str, Any]] = []
        for batch in pf.iter_batches(batch_size=4096):
            for row in batch.to_pylist():
                if not isinstance(row, Mapping):
                    raise ValueError(f"Non-mapping Parquet row in {path!s}: {type(row).__name__}")
                rows.append(dict(row))
        return "rows", rows

    if low.endswith(".json"):
        data = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(data, Mapping) and (
            str(data.get("schema_version") or "").startswith("eval_firewall")
            or any(k in data for k in ("text_hashes", "case_ids", "image_hashes"))
        ):
            return "firewall_index", EvalFirewallIndex.from_dict(data)
        if isinstance(data, list):
            for idx_i, item in enumerate(data):
                if not isinstance(item, Mapping):
                    raise ValueError(f"Non-object JSON record at index {idx_i} in {path!s}")
            return "rows", [dict(item) for item in data]
        if isinstance(data, Mapping):
            container_key = next((k for k in ("rows", "items", "cases") if k in data), None)
            if container_key is not None:
                seq = data[container_key]
                if not isinstance(seq, list):
                    raise ValueError(f"Expected list for {container_key!r} in {path!s}")
                for idx_i, item in enumerate(seq):
                    if not isinstance(item, Mapping):
                        raise ValueError(f"Non-object JSON record in {container_key!r}[{idx_i}] in {path!s}")
                return "rows", [dict(item) for item in seq]
            return "rows", [dict(data)]
        raise ValueError(f"Unsupported top-level JSON structure ({type(data).__name__}) in {path!s}")

    opener = gzip.open if low.endswith(".gz") else open
    out_rows: list[dict[str, Any]] = []
    with opener(path, "rt", encoding="utf-8") as fh:
        for lineno, line in enumerate(fh, 1):
            if not line.strip():
                continue
            obj = json.loads(line)
            if not isinstance(obj, Mapping):
                raise ValueError(f"Non-object JSONL record at line {lineno} in {path!s}")
            out_rows.append(dict(obj))
    return "rows", out_rows


def _new_empty_probe() -> dict[str, Any]:
    return {
        "_is_compiled_holdout_probe": True,
        "check_row": None,
        "case_ids": set(),
        "id_hashes": set(),
        "family_id_hashes": set(),
        "text_hashes": set(),
        "image_hashes": set(),
        "state_hashes": set(),
        "sq_hashes": set(),
        "registries": {},
    }


def _merge_mapping_or_obj_into_probe(probe: dict[str, Any], label: str, idx: Any) -> dict[str, Any]:
    id_hs: set[str] = set()
    fam_hs: set[str] = set()
    txt_hs: set[str] = set()
    img_hs: set[str] = set()
    st_hs: set[str] = set()
    sq_hs: set[str] = set()
    cids: set[str] = set()

    if callable(getattr(idx, "check_row", None)) and probe["check_row"] is None:
        probe["check_row"] = idx.check_row

    if isinstance(idx, Mapping):
        for cid in idx.get("case_ids") or idx.get("ids") or ():
            s = str(cid or "").strip()
            if s:
                cids.add(s)
                id_hs.add(_id_sha256(s))
        id_hs.update(str(h).strip().lower() for h in (idx.get("id_hashes") or ()) if str(h).strip())
        fam_hs.update(str(h).strip().lower() for h in (idx.get("family_id_hashes") or ()) if str(h).strip())
        txt_hs.update(str(h).strip().lower() for h in (idx.get("text_hashes") or idx.get("text_fps") or ()) if str(h).strip())
        img_hs.update(str(h).strip().lower() for h in (idx.get("image_hashes") or ()) if str(h).strip())
        st_hs.update(str(h).strip().lower() for h in (idx.get("state_hashes") or ()) if str(h).strip())
        sq_hs.update(str(h).strip().lower() for h in (idx.get("sq_hashes") or ()) if str(h).strip())
        if isinstance(idx.get("registries"), Mapping):
            for rk, rv in idx["registries"].items():
                probe["registries"][str(rk)] = dict(rv)
    else:
        for cid in getattr(idx, "case_ids", ()) or ():
            s = str(cid or "").strip()
            if s:
                cids.add(s)
                id_hs.add(_id_sha256(s))
        for attr, dst in (
            ("id_hashes", id_hs),
            ("family_id_hashes", fam_hs),
            ("text_hashes", txt_hs),
            ("text_fps", txt_hs),
            ("image_hashes", img_hs),
            ("state_hashes", st_hs),
            ("sq_hashes", sq_hs),
        ):
            dst.update(str(h).strip().lower() for h in (getattr(idx, attr, ()) or ()) if str(h).strip())

    probe["case_ids"].update(cids)
    probe["id_hashes"].update(id_hs)
    probe["family_id_hashes"].update(fam_hs)
    probe["text_hashes"].update(txt_hs)
    probe["image_hashes"].update(img_hs)
    probe["state_hashes"].update(st_hs)
    probe["sq_hashes"].update(sq_hs)
    return {
        "rows": len(cids) + len(txt_hs) + len(st_hs) + len(sq_hs),
        "id_hashes_added": len(id_hs | fam_hs),
        "text_hashes_added": len(txt_hs),
        "state_hashes_added": len(st_hs),
        "sq_hashes_added": len(sq_hs),
        "image_hashes_added": len(img_hs),
        "total_identities_added": len(id_hs) + len(fam_hs) + len(txt_hs) + len(st_hs) + len(sq_hs) + len(img_hs),
    }


def _load_single_holdout_into_probe(probe: dict[str, Any], label: str, target: Any) -> None:
    if isinstance(target, (str, Path)):
        p = Path(target).expanduser()
        kind, loaded = _iter_holdout_manifest_records(p)
        manifest_sha = file_sha256(p)
        if kind == "firewall_index":
            st = _merge_mapping_or_obj_into_probe(probe, label, loaded)
            st["path"] = str(p)
            st["sha256"] = manifest_sha
        else:
            rows: list[dict[str, Any]] = loaded
            id_hs: set[str] = set()
            fam_hs: set[str] = set()
            txt_hs: set[str] = set()
            st_hs: set[str] = set()
            sq_hs: set[str] = set()
            img_hs: set[str] = set()
            cids: set[str] = set()
            for r in rows:
                idents = extract_canonical_row_identities(r, base_dir=p.parent)
                cids.update(idents["case_ids"])
                id_hs.update(idents["id_hashes"])
                fam_hs.update(idents["family_id_hashes"])
                st_hs.update(idents["state_hashes"])
                sq_hs.update(idents["sq_hashes"])
                txt_hs.update(idents["text_hashes"])
                img_hs.update(idents["image_hashes"])
            probe["case_ids"].update(cids)
            probe["id_hashes"].update(id_hs)
            probe["family_id_hashes"].update(fam_hs)
            probe["state_hashes"].update(st_hs)
            probe["sq_hashes"].update(sq_hs)
            probe["text_hashes"].update(txt_hs)
            probe["image_hashes"].update(img_hs)
            st = {
                "path": str(p),
                "sha256": manifest_sha,
                "rows": len(rows),
                "id_hashes_added": len(id_hs),
                "text_hashes_added": len(txt_hs),
                "state_hashes_added": len(st_hs),
                "sq_hashes_added": len(sq_hs),
                "image_hashes_added": len(img_hs),
                "total_identities_added": len(id_hs) + len(fam_hs) + len(txt_hs) + len(st_hs) + len(sq_hs) + len(img_hs),
            }
        if int(st.get("total_identities_added") or 0) <= 0:
            raise ValueError(f"Holdout registry {label!r} ({p}) contributed 0 identities; failing closed.")
        probe["registries"][str(label)] = st
        return

    st = _merge_mapping_or_obj_into_probe(probe, label, target)
    if int(st.get("total_identities_added") or 0) <= 0 and not probe["registries"]:
        raise ValueError(f"Holdout registry {label!r} contributed 0 identities; failing closed.")
    if str(label) not in probe["registries"]:
        probe["registries"][str(label)] = st


def build_holdout_identity_probe(
    registries: Mapping[str, Any] | Sequence[Any],
    *,
    blocked_ids: Iterable[str] | None = None,
    blocked_hashes: Iterable[str] | None = None,
    allow_unprotected_no_firewall: bool = False,
) -> dict[str, Any] | None:
    """Build a fail-closed compiled holdout identity probe verifying EVERY configured registry contributes `> 0` identities."""
    probe = _new_empty_probe()
    items: list[tuple[str, Any]] = []
    if isinstance(registries, Mapping):
        for k, v in registries.items():
            if v is not None:
                items.append((str(k), v))
    else:
        for i, v in enumerate(registries):
            if v is not None:
                lbl = Path(v).name if isinstance(v, (str, Path)) else f"registry_{i}"
                items.append((lbl, v))

    has_explicit_ids = False
    for raw_id in blocked_ids or ():
        s = str(raw_id or "").strip()
        if s:
            probe["case_ids"].add(s)
            probe["id_hashes"].add(_id_sha256(s))
            has_explicit_ids = True
    for raw_h in blocked_hashes or ():
        s = str(raw_h or "").strip().lower()
        if s:
            probe["text_hashes"].add(s)
            probe["image_hashes"].add(s)
            probe["id_hashes"].add(s)
            probe["family_id_hashes"].add(s)
            probe["state_hashes"].add(s)
            probe["sq_hashes"].add(s)
            has_explicit_ids = True

    if not items and not has_explicit_ids:
        if allow_unprotected_no_firewall:
            return None
        raise ValueError(
            "Fail-closed firewall requires at least one configured holdout registry "
            "(eval_firewall, fixed1k, sealed_gate, cert_manifest, or blocked_manifest)."
        )

    for lbl, target in items:
        _load_single_holdout_into_probe(probe, lbl, target)

    return probe


def _compile_blocked_identity_probe(
    *,
    blocked_eval_index: Any | None = None,
    blocked_ids: Iterable[str] | None = None,
    blocked_hashes: Iterable[str] | None = None,
) -> dict[str, Any] | None:
    """Compile O(1) lookup sets from a compiled probe, `EvalFirewallIndex`, `BlockedEvalRegistry`, Path(s), or ID/hash sets."""
    if blocked_eval_index is None and not blocked_ids and not blocked_hashes:
        return None

    if (
        isinstance(blocked_eval_index, Mapping)
        and blocked_eval_index.get("_is_compiled_holdout_probe") is True
        and not blocked_ids
        and not blocked_hashes
    ):
        return dict(blocked_eval_index)

    probe = _new_empty_probe()
    if blocked_eval_index is not None:
        if isinstance(blocked_eval_index, (str, Path)):
            p = Path(blocked_eval_index).expanduser()
            _load_single_holdout_into_probe(probe, p.name, p)
        elif isinstance(blocked_eval_index, Mapping) and not (
            blocked_eval_index.get("_is_compiled_holdout_probe") is True
            or any(k in blocked_eval_index for k in ("case_ids", "ids", "id_hashes", "text_hashes", "text_fps", "image_hashes", "state_hashes", "sq_hashes"))
        ):
            for k, v in blocked_eval_index.items():
                if v is not None:
                    _load_single_holdout_into_probe(probe, str(k), v)
        elif isinstance(blocked_eval_index, Sequence) and not isinstance(blocked_eval_index, (str, bytes)):
            for i, elem in enumerate(blocked_eval_index):
                if elem is not None:
                    lbl = Path(elem).name if isinstance(elem, (str, Path)) else f"registry_{i}"
                    _load_single_holdout_into_probe(probe, lbl, elem)
        else:
            _merge_mapping_or_obj_into_probe(probe, "blocked_eval_index", blocked_eval_index)

    for raw_id in blocked_ids or ():
        s = str(raw_id or "").strip()
        if s:
            probe["case_ids"].add(s)
            probe["id_hashes"].add(_id_sha256(s))
    for raw_h in blocked_hashes or ():
        s = str(raw_h or "").strip().lower()
        if s:
            probe["text_hashes"].add(s)
            probe["image_hashes"].add(s)
            probe["id_hashes"].add(s)
            probe["family_id_hashes"].add(s)
            probe["state_hashes"].add(s)
            probe["sq_hashes"].add(s)

    return probe


def classify_row_exclusion(
    row: Mapping[str, Any],
    *,
    blocked_eval_index: Any | None = None,
    blocked_ids: Iterable[str] | None = None,
    blocked_hashes: Iterable[str] | None = None,
    _compiled_probe: Mapping[str, Any] | None = None,
    base_dir: Path | None = None,
) -> tuple[bool, str | None, str]:
    """Return `(excluded, reason, source_label)` enforcing row-level source, split, and canonical eval-identity exclusions."""
    source_label = _extract_row_source_label(row)

    role = str(row.get("role") or "").strip().lower()
    if role in ("eval", "eval_only", "sealed_eval"):
        return True, "blocked_role", source_label

    fw_status = str(row.get("firewall_status") or "").strip().lower()
    if fw_status in ("blocked", "rejected", "fail", "failed", "eval_only"):
        return True, "blocked_firewall_status", source_label

    sp_raw = str(row.get("split") or "").strip().lower()
    if sp_raw:
        if (
            sp_raw in BLOCKED_SPLIT_NAMES
            or any(sp_raw.startswith(b + "-") or sp_raw.startswith(b + "_") for b in BLOCKED_SPLIT_NAMES)
            or _BLOCKED_SPLIT_RE.search(sp_raw)
        ):
            return True, "blocked_split", source_label

    for src_key in ("source", "source_family", "source_path", "source_repo", "dataset", "benchmark"):
        src_val = row.get(src_key)
        if src_val is None:
            continue
        src_str = str(src_val).strip()
        if not src_str:
            continue
        ok_fw, _ = check_source_path_and_split(src_str, split=(sp_raw or None))
        if not ok_fw:
            return True, "blocked_source", source_label
        src_low = src_str.lower()
        tokens = [t for t in re.split(r"[/.\s:]+", src_low) if t]
        if src_low in BLOCKED_SOURCE_NAMES or any(tok in BLOCKED_SOURCE_NAMES for tok in tokens):
            return True, "blocked_source", source_label
        if any(pat.search(src_str) for pat in _BLOCKED_SOURCE_PATTERNS):
            return True, "blocked_source", source_label

    probe = _compiled_probe
    if probe is None and (blocked_eval_index is not None or blocked_ids is not None or blocked_hashes is not None):
        probe = _compile_blocked_identity_probe(
            blocked_eval_index=blocked_eval_index,
            blocked_ids=blocked_ids,
            blocked_hashes=blocked_hashes,
        )

    if probe is not None:
        if probe.get("check_row") is not None:
            hit, fw_reason = probe["check_row"](row)
            if hit:
                r = str(fw_reason or "eval_registry")
                return True, (r if r.startswith("blocked_") else f"blocked_{r}"), source_label

        idents = extract_canonical_row_identities(row, base_dir=base_dir)
        for cid in idents["case_ids"]:
            if cid in probe["case_ids"]:
                return True, "blocked_eval_id", source_label
        if idents["id_hashes"] & probe["id_hashes"] or idents["family_id_hashes"] & probe.get("family_id_hashes", set()):
            return True, "blocked_eval_id", source_label
        if idents["family_id_hashes"] & probe["id_hashes"]:
            return True, "blocked_eval_id", source_label

        if idents["state_hashes"] & probe["state_hashes"]:
            return True, "blocked_eval_hash", source_label
        if idents["sq_hashes"] & probe["sq_hashes"]:
            return True, "blocked_eval_hash", source_label
        t_hashes = idents["text_hashes"]
        if (
            not t_hashes.isdisjoint(probe["text_hashes"])
            or not t_hashes.isdisjoint(probe["state_hashes"])
            or not t_hashes.isdisjoint(probe["sq_hashes"])
        ):
            return True, "blocked_eval_hash", source_label
        if idents["image_hashes"] & probe["image_hashes"]:
            return True, "blocked_eval_hash", source_label

    return False, None, source_label


def _per_source_summary_maps(by_source_out: Mapping[str, Mapping[str, Any]]) -> dict[str, dict[str, int]]:
    """Return positive-count per-source summary maps aligned to before-cap, after-cap, and cap-drop totals."""
    return {
        "admitted_before_cap_by_source": {
            k: int(v["admitted_before_cap"]) for k, v in by_source_out.items() if int(v["admitted_before_cap"]) > 0
        },
        "admitted_after_cap_by_source": {
            k: int(v["admitted_after_cap"]) for k, v in by_source_out.items() if int(v["admitted_after_cap"]) > 0
        },
        "dropped_by_cap_by_source": {
            k: int(v["dropped_by_cap"]) for k, v in by_source_out.items() if int(v["dropped_by_cap"]) > 0
        },
    }


def filter_excluded_training_rows(
    rows: Iterable[Mapping[str, Any]],
    *,
    blocked_eval_index: Any | None = None,
    blocked_ids: Iterable[str] | None = None,
    blocked_hashes: Iterable[str] | None = None,
    max_rows: int = 0,
    seed: int = 20261204,
    base_dir: Path | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Filter candidate training/replay rows against mandatory source, split, and canonical eval-identity exclusions."""
    probe = _compile_blocked_identity_probe(
        blocked_eval_index=blocked_eval_index,
        blocked_ids=blocked_ids,
        blocked_hashes=blocked_hashes,
    )
    admitted_pairs: list[tuple[str, dict[str, Any]]] = []
    dropped_by_reason: collections.Counter[str] = collections.Counter()
    before_cap_counts: collections.Counter[str] = collections.Counter()
    by_source_drops: dict[str, collections.Counter[str]] = {}
    total_scanned = 0

    for raw in rows:
        total_scanned += 1
        excluded, reason, src = classify_row_exclusion(raw, _compiled_probe=probe, base_dir=base_dir)
        by_source_drops.setdefault(src, collections.Counter())
        if excluded:
            r_key = str(reason or "excluded")
            by_source_drops[src][r_key] += 1
            dropped_by_reason[r_key] += 1
            continue
        before_cap_counts[src] += 1
        admitted_pairs.append((src, dict(raw)))

    pre_cap_total = len(admitted_pairs)
    if int(max_rows) > 0 and len(admitted_pairs) > int(max_rows):
        rng = random.Random(int(seed))
        rng.shuffle(admitted_pairs)
        admitted_pairs = admitted_pairs[: int(max_rows)]

    after_cap_counts = collections.Counter(src for src, _ in admitted_pairs)
    admitted_rows = [row for _, row in admitted_pairs]

    by_source_out: dict[str, dict[str, Any]] = {}
    for src in sorted(by_source_drops):
        b_cnt = int(before_cap_counts.get(src, 0))
        a_cnt = int(after_cap_counts.get(src, 0))
        drops = dict(sorted(by_source_drops[src].items()))
        by_source_out[src] = {
            "admitted_before_cap": b_cnt,
            "admitted_after_cap": a_cnt,
            "admitted": a_cnt,
            "dropped_by_cap": b_cnt - a_cnt,
            "dropped": int(sum(drops.values())),
            "dropped_by_reason": drops,
        }

    audit = {
        "total_scanned": total_scanned,
        "admitted_before_cap": pre_cap_total,
        "admitted_after_cap": len(admitted_rows),
        "admitted": len(admitted_rows),
        "dropped_by_cap": pre_cap_total - len(admitted_rows),
        "dropped": int(sum(dropped_by_reason.values())),
        "dropped_by_reason": dict(sorted(dropped_by_reason.items())),
        **_per_source_summary_maps(by_source_out),
        "by_source": by_source_out,
    }
    return admitted_rows, audit


def aggregate_exclusion_audits(audits: Mapping[str, Mapping[str, Any] | None]) -> dict[str, Any]:
    """Aggregate per-stream `(admitted_before_cap, admitted_after_cap, dropped_by_cap, dropped, dropped_by_reason, by_source)` cleanly."""
    total_before_cap = 0
    total_after_cap = 0
    total_dropped = 0
    dropped_by_reason: collections.Counter[str] = collections.Counter()
    by_source: dict[str, dict[str, Any]] = {}
    streams: dict[str, Any] = {}

    for stream_name, a in audits.items():
        if not a:
            continue
        a_after = int(a.get("admitted_after_cap", a.get("admitted", 0)))
        a_before = int(a.get("admitted_before_cap", a_after))
        a_cap_drop = int(a.get("dropped_by_cap", max(0, a_before - a_after)))
        a_drop = int(a.get("dropped", 0))
        streams[stream_name] = {
            "admitted_before_cap": a_before,
            "admitted_after_cap": a_after,
            "admitted": a_after,
            "dropped_by_cap": a_cap_drop,
            "dropped": a_drop,
            "dropped_by_reason": dict(a.get("dropped_by_reason") or {}),
            "admitted_before_cap_by_source": dict(a.get("admitted_before_cap_by_source") or {}),
            "admitted_after_cap_by_source": dict(a.get("admitted_after_cap_by_source") or {}),
            "dropped_by_cap_by_source": dict(a.get("dropped_by_cap_by_source") or {}),
            "by_source": dict(a.get("by_source") or {}),
        }
        total_before_cap += a_before
        total_after_cap += a_after
        total_dropped += a_drop
        for rk, rv in (a.get("dropped_by_reason") or {}).items():
            dropped_by_reason[str(rk)] += int(rv)
        for sk, sv in (a.get("by_source") or {}).items():
            s_after = int(sv.get("admitted_after_cap", sv.get("admitted", 0)))
            s_before = int(sv.get("admitted_before_cap", s_after))
            s_cap_drop = int(sv.get("dropped_by_cap", max(0, s_before - s_after)))
            dst = by_source.setdefault(
                str(sk),
                {
                    "admitted_before_cap": 0,
                    "admitted_after_cap": 0,
                    "admitted": 0,
                    "dropped_by_cap": 0,
                    "dropped": 0,
                    "dropped_by_reason": {},
                },
            )
            dst["admitted_before_cap"] += s_before
            dst["admitted_after_cap"] += s_after
            dst["admitted"] += s_after
            dst["dropped_by_cap"] += s_cap_drop
            dst["dropped"] += int(sv.get("dropped", 0))
            for rk, rv in (sv.get("dropped_by_reason") or {}).items():
                dst["dropped_by_reason"][str(rk)] = int(dst["dropped_by_reason"].get(str(rk), 0)) + int(rv)

    by_source_sorted = {k: by_source[k] for k in sorted(by_source)}
    return {
        "admitted_before_cap": total_before_cap,
        "admitted_after_cap": total_after_cap,
        "admitted": total_after_cap,
        "dropped_by_cap": total_before_cap - total_after_cap,
        "dropped": total_dropped,
        "dropped_by_reason": dict(sorted(dropped_by_reason.items())),
        **_per_source_summary_maps(by_source_sorted),
        "by_source": by_source_sorted,
        "streams": streams,
    }


def _extract_ordered_keys_and_options(kind: str, criteria: Any) -> tuple[list[str], dict[str, str]] | None:
    if kind == "noul":
        if isinstance(criteria, Mapping) and criteria:
            low = {str(k).strip().lower(): str(k) for k in criteria.keys()}
            if "false" in low and "true" in low:
                keys = [low["false"], low["true"]]
                return keys, {k: str(criteria[k] or k) for k in keys}
            if "no" in low and "yes" in low:
                keys = [low["no"], low["yes"]]
                return keys, {k: str(criteria[k] or k) for k in keys}
        return ["false", "true"], {
            "false": "False — unsupported / condition does not hold",
            "true": "True — supported / condition holds",
        }

    if isinstance(criteria, Mapping) and len(criteria) >= 2:
        keys = [str(k) for k in criteria.keys()]
        return keys, {k: str(criteria[k] if criteria[k] is not None else k) for k in keys}
    if isinstance(criteria, Sequence) and not isinstance(criteria, (str, bytes)) and len(criteria) >= 2:
        keys = [str(i) for i in range(len(criteria))]
        return keys, {str(i): str(v if v is not None else i) for i, v in enumerate(criteria)}
    return None


def _align_keyed_dist(
    raw_map: Any,
    kind: str,
    canon_keys: Sequence[str],
    *,
    is_logits: bool = False,
) -> dict[str, float] | None:
    if not isinstance(raw_map, Mapping):
        return None
    if raw_map.get("score_complete") is False or raw_map.get("quarantined") is True:
        return None
    if not is_logits and isinstance(raw_map.get("probabilities"), Mapping):
        raw_map = raw_map["probabilities"]
    elif is_logits and isinstance(raw_map.get("logits"), Mapping):
        raw_map = raw_map["logits"]

    str_map = {str(k): v for k, v in raw_map.items()}
    low_map = {str(k).strip().lower(): v for k, v in raw_map.items()}
    vals: list[float] = []
    for idx, k in enumerate(canon_keys):
        raw_v = str_map.get(k)
        if raw_v is None and kind == "noul":
            kl = k.strip().lower()
            aliases = ("true", "yes", "1") if kl in ("true", "yes", "1") else ("false", "no", "0")
            for al in aliases:
                if al in low_map:
                    raw_v = low_map[al]
                    break
        if raw_v is None and str(idx) in str_map:
            raw_v = str_map[str(idx)]
        if raw_v is None or isinstance(raw_v, bool):
            return None
        try:
            fv = float(raw_v)
        except (TypeError, ValueError):
            return None
        if not math.isfinite(fv) or (not is_logits and fv < 0.0):
            return None
        vals.append(fv)

    if not is_logits:
        tot = math.fsum(vals)
        if tot <= 1e-12:
            return None
        vals = [v / tot for v in vals]
    return {str(k): float(v) for k, v in zip(canon_keys, vals)}


def _extract_qid_entry(spec: Any, qid: str, total_qs: int) -> Any:
    if not isinstance(spec, Mapping):
        return None
    if qid in spec:
        return spec[qid]
    if total_qs == 1:
        return spec
    return None


def _passes_kd_row_quality(
    row: Mapping[str, Any],
    *,
    min_valid_mass: float,
    allow_brief_cot_low_mass: bool,
    required_license_tier: str | None,
) -> tuple[bool, str]:
    if required_license_tier:
        tier = str(row.get("license_tier") or "").strip().lower()
        if tier != str(required_license_tier).strip().lower():
            return False, "license_tier_filtered"

    kd_mode = str(row.get("kd_mode") or "1tok_logprob").strip().lower()
    vm = row.get("valid_mass")
    if vm is not None:
        try:
            vm_f = float(vm)
        except (TypeError, ValueError):
            return False, "invalid_valid_mass"
        if kd_mode == "1tok_logprob" and vm_f < float(min_valid_mass):
            return False, "low_valid_mass"
        if kd_mode == "brief_cot" and not allow_brief_cot_low_mass and vm_f < float(min_valid_mass):
            return False, "low_valid_mass_cot"
    return True, "ok"


def qwen4_kd_row_to_tern_row(
    row: Mapping[str, Any],
    *,
    disagreement_policy: str = "wclip",
    min_valid_mass: float = 0.95,
    allow_brief_cot_low_mass: bool = True,
    required_license_tier: str | None = None,
) -> tuple[dict[str, Any] | None, str]:
    """Validate and adapt one `QWEN4_KD_PARQUET_SCHEMA` row into canonical Tern row format.

    Enforces `cot_trace` isolation: reasoning traces are NEVER appended to `state` or `questions`.
    """
    ok, reason = _passes_kd_row_quality(
        row,
        min_valid_mass=min_valid_mass,
        allow_brief_cot_low_mass=allow_brief_cot_low_mass,
        required_license_tier=required_license_tier,
    )
    if not ok:
        return None, reason

    agrees = row.get("teacher_agrees_with_gold")
    pol = str(disagreement_policy).strip().lower()
    if pol not in ("wclip", "keep_all", "require_agree", "gold_fallback"):
        raise ValueError(f"Unsupported disagreement_policy: {disagreement_policy!r}")
    if pol == "require_agree" and agrees is False:
        return None, "teacher_disagrees_filtered"

    qs = _maybe_json_mapping(row.get("questions"))
    gs = _maybe_json_mapping(row.get("gold"))
    if not isinstance(qs, Mapping) or not isinstance(gs, Mapping) or not qs:
        return None, "missing_questions_or_gold"

    out = dict(row)
    # Prompt isolation guardrail: never allow cot_trace to contaminate student inputs.
    out["cot_trace"] = ""

    if pol == "gold_fallback" and agrees is False:
        out["teacher_probs"] = None
        out["teacher_logits"] = None
    return out, "ok"


def qwen4_kd_row_to_vision_record(
    row: Mapping[str, Any],
    *,
    pack_dir: Path | None = None,
    disagreement_policy: str = "wclip",
    min_valid_mass: float = 0.95,
    allow_brief_cot_low_mass: bool = True,
    blocked_eval_index: Any | None = None,
    blocked_ids: Iterable[str] | None = None,
    blocked_hashes: Iterable[str] | None = None,
) -> dict[str, Any] | None:
    """Adapt a `QWEN4_KD_PARQUET_SCHEMA` (or multi-image Tern/VQA) row into a normalized EG2 VQA item."""
    excluded, _excl_reason, _src = classify_row_exclusion(
        row,
        blocked_eval_index=blocked_eval_index,
        blocked_ids=blocked_ids,
        blocked_hashes=blocked_hashes,
    )
    if excluded:
        return None

    ok, _reason = _passes_kd_row_quality(
        row,
        min_valid_mass=min_valid_mass,
        allow_brief_cot_low_mass=allow_brief_cot_low_mass,
        required_license_tier=None,
    )
    if not ok:
        return None

    agrees = row.get("teacher_agrees_with_gold")
    pol = str(disagreement_policy).strip().lower()
    if pol == "require_agree" and agrees is False:
        return None

    img_bytes, img_path, img_bytes_list, img_paths = _extract_row_image_payloads(row, pack_dir=pack_dir)
    if img_bytes is None and img_path is None and not img_bytes_list and not img_paths:
        return None

    qs = _maybe_json_mapping(row.get("questions"))
    gs = _maybe_json_mapping(row.get("gold"))
    if not isinstance(qs, Mapping) or not isinstance(gs, Mapping) or not qs:
        return None

    tp_root = _maybe_json_mapping(row.get("teacher_probs"))
    tl_root = _maybe_json_mapping(row.get("teacher_logits"))
    qid = next(iter(qs.keys()))
    raw_q = qs.get(qid)
    raw_g = gs.get(qid)
    if not isinstance(raw_q, Mapping) or not isinstance(raw_g, Mapping):
        return None

    kind = str(raw_q.get("type") or raw_q.get("kind") or "choice").strip().lower()
    if kind == "verify":
        kind = "noul"
    if kind not in ("choice", "noul", "score"):
        return None

    crit_res = _extract_ordered_keys_and_options(kind, raw_q.get("criteria") if raw_q.get("criteria") is not None else raw_q.get("options"))
    if crit_res is None:
        return None
    canon_keys, options = crit_res

    gold_dist = _align_keyed_dist(raw_g, kind, canon_keys, is_logits=False)
    if gold_dist is None:
        lbl = raw_g.get("label", raw_g.get("choice", raw_g.get("score")))
        if lbl is not None:
            sl = str(lbl).strip()
            low_keys = [k.lower() for k in canon_keys]
            if kind == "noul":
                is_t = sl.lower() in ("true", "yes", "1", "t", "y")
                gold_dist = {k: (1.0 if (k.lower() in ("true", "yes", "1")) == is_t else 0.0) for k in canon_keys}
            elif sl in canon_keys:
                gold_dist = {k: (1.0 if k == sl else 0.0) for k in canon_keys}
            elif sl.lower() in low_keys:
                hit = canon_keys[low_keys.index(sl.lower())]
                gold_dist = {k: (1.0 if k == hit else 0.0) for k in canon_keys}
    if gold_dist is None:
        return None

    gold_probs = [gold_dist[k] for k in canon_keys]
    gold_idx = max(range(len(gold_probs)), key=lambda i: gold_probs[i])

    teacher_probs_map: dict[str, float] | None = None
    teacher_logits_map: dict[str, float] | None = None
    if not (pol == "gold_fallback" and agrees is False):
        tp_q = _extract_qid_entry(tp_root, str(qid), len(qs))
        tl_q = _extract_qid_entry(tl_root, str(qid), len(qs))
        teacher_probs_map = _align_keyed_dist(tp_q, kind, canon_keys, is_logits=False)
        teacher_logits_map = _align_keyed_dist(tl_q, kind, canon_keys, is_logits=True)

    instr = raw_q.get("instructions") or raw_q.get("prompt") or raw_q.get("question") or qid
    q_text = sanitize_vision_question_text(json.dumps(instr, sort_keys=True) if isinstance(instr, Mapping) else str(instr))
    if not q_text:
        return None

    raw_bucket = str(row.get("workflow") or row.get("source_family") or row.get("source") or "").lower()
    if any(k in raw_bucket for k in ("defect", "damage", "crack", "inspect", "highres", "device")):
        bucket = "defect_attribute"
    elif any(k in raw_bucket for k in ("claim", "contrastive", "verify", "entail", "support")):
        bucket = "claim_verify"
    elif kind == "noul":
        bucket = "binary_noul"
    else:
        bucket = "vqa_mcq"

    return {
        "id": str(row.get("id") or ""),
        "kind": kind,
        "bucket": bucket,
        "question": q_text,
        "options": options,
        "opt_keys": list(canon_keys),
        "gold_idx": int(gold_idx),
        "gold_probs": gold_probs,
        "teacher_probs": ([teacher_probs_map[k] for k in canon_keys] if teacher_probs_map is not None else None),
        "teacher_logits": ([teacher_logits_map[k] for k in canon_keys] if teacher_logits_map is not None else None),
        "teacher_map": teacher_probs_map,
        "teacher_logits_map": teacher_logits_map,
        "kd_mode": str(row.get("kd_mode") or "1tok_logprob"),
        "valid_mass": float(row["valid_mass"]) if row.get("valid_mass") is not None else 1.0,
        "teacher_agrees_with_gold": bool(agrees) if agrees is not None else True,
        "high_res": bool(bucket == "defect_attribute"),
        "image_path": img_path,
        "image_bytes": img_bytes,
        "image_paths": img_paths or None,
        "image_bytes_list": img_bytes_list or None,
        "raw_state": _maybe_json_mapping(row.get("state")),
        "source": str(row.get("source_family") or row.get("source") or "qwen4_kd_vqa"),
        "infonce_caption": row.get("infonce_caption"),
    }


def resolve_parquet_files(patterns: Sequence[str | Path]) -> list[Path]:
    """Expand file paths, directories, or glob patterns into sorted Parquet paths."""
    out: list[Path] = []
    seen: set[Path] = set()
    for pat in patterns:
        raw = str(pat)
        p = Path(raw).expanduser()
        matches: list[Path] = []
        if p.is_dir():
            matches = sorted(p.rglob("*.parquet"))
        elif p.is_file():
            matches = [p]
        else:
            matches = sorted(Path(m) for m in glob.glob(str(p), recursive=True) if Path(m).is_file())
        for m in matches:
            rm = m.resolve()
            if rm not in seen:
                seen.add(rm)
                out.append(m)
    return out


def _build_capped_by_source(
    *,
    by_source_drops: Mapping[str, collections.Counter[str]],
    before_cap_counts: collections.Counter[str],
    after_cap_counts: collections.Counter[str],
) -> dict[str, dict[str, Any]]:
    all_sources = sorted(set(by_source_drops) | set(before_cap_counts) | set(after_cap_counts))
    out: dict[str, dict[str, Any]] = {}
    for src in all_sources:
        b_cnt = int(before_cap_counts.get(src, 0))
        a_cnt = int(after_cap_counts.get(src, 0))
        drops = dict(sorted((by_source_drops.get(src) or {}).items()))
        out[src] = {
            "admitted_before_cap": b_cnt,
            "admitted_after_cap": a_cnt,
            "admitted": a_cnt,
            "dropped_by_cap": b_cnt - a_cnt,
            "dropped": int(sum(drops.values())),
            "dropped_by_reason": drops,
        }
    return out


def load_qwen4_kd_parquet_rows(
    parquet_patterns: Sequence[str | Path],
    *,
    modality: str | None = None,
    disagreement_policy: str = "wclip",
    min_valid_mass: float = 0.95,
    allow_brief_cot_low_mass: bool = True,
    required_license_tier: str | None = None,
    max_rows: int = 0,
    seed: int = 20261204,
    blocked_eval_index: Any | None = None,
    blocked_ids: Iterable[str] | None = None,
    blocked_hashes: Iterable[str] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Load and audit `qwen4_35b_a3b_50k` Parquet rows with fail-closed source, split, canonical eval-ID, & `cot_trace` isolation."""
    import pyarrow.parquet as pq

    files = resolve_parquet_files(parquet_patterns)
    if not files:
        raise FileNotFoundError(f"No Parquet files matched patterns: {[str(x) for x in parquet_patterns]}")

    want_mod = str(modality).strip().lower() if modality else None
    probe = _compile_blocked_identity_probe(
        blocked_eval_index=blocked_eval_index,
        blocked_ids=blocked_ids,
        blocked_hashes=blocked_hashes,
    )
    candidates_meta: list[tuple[str, bool, bool, dict[str, Any]]] = []
    skipped: collections.Counter[str] = collections.Counter()
    dropped_by_reason: collections.Counter[str] = collections.Counter()
    by_source_drops: dict[str, collections.Counter[str]] = {}
    before_cap_counts: collections.Counter[str] = collections.Counter()

    def _record_drop(src: str, reason: str) -> None:
        by_source_drops.setdefault(src, collections.Counter())[reason] += 1
        dropped_by_reason[reason] += 1
        skipped[reason] += 1

    for fp in files:
        ok_path, path_reason = check_source_path_and_split(fp, split=None)
        if not ok_path:
            raise ValueError(f"Blocked KD Parquet path ({fp}): {path_reason}")
        pf = pq.ParquetFile(str(fp))
        for batch in pf.iter_batches(batch_size=2048):
            for raw in batch.to_pylist():
                img_b, _, img_bl, img_pl = _extract_row_image_payloads(raw, pack_dir=fp.parent)
                has_media = bool(img_b is not None or img_bl or img_pl)
                row_mod = str(raw.get("modality") or ("vision" if has_media else "text")).strip().lower()
                if want_mod is not None and row_mod != want_mod:
                    skipped["modality_filtered"] += 1
                    continue

                excluded, excl_reason, src_label = classify_row_exclusion(
                    raw,
                    _compiled_probe=probe,
                    base_dir=fp.parent,
                )
                if excluded:
                    _record_drop(src_label, str(excl_reason or "excluded"))
                    continue

                adapted, reason = qwen4_kd_row_to_tern_row(
                    raw,
                    disagreement_policy=disagreement_policy,
                    min_valid_mass=min_valid_mass,
                    allow_brief_cot_low_mass=allow_brief_cot_low_mass,
                    required_license_tier=required_license_tier,
                )
                if adapted is None:
                    _record_drop(src_label, reason)
                    continue

                by_source_drops.setdefault(src_label, collections.Counter())
                before_cap_counts[src_label] += 1
                had_cot = bool(str(raw.get("cot_trace") or "").strip())
                is_multi_img = len(img_bl) > 1 or len(img_pl) > 1
                candidates_meta.append((src_label, had_cot, is_multi_img, adapted))

    pre_cap_admitted = len(candidates_meta)
    if int(max_rows) > 0 and len(candidates_meta) > int(max_rows):
        rng = random.Random(int(seed))
        rng.shuffle(candidates_meta)
        candidates_meta = candidates_meta[: int(max_rows)]

    after_cap_counts: collections.Counter[str] = collections.Counter()
    by_kind: collections.Counter[str] = collections.Counter()
    by_kd_mode: collections.Counter[str] = collections.Counter()
    max_num_options = 0
    with_logits = 0
    probs_only = 0
    disagree_cnt = 0
    cot_withheld = 0
    multi_img_rows = 0
    raw_candidates: list[dict[str, Any]] = []

    for src_label, had_cot, is_multi_img, adapted in candidates_meta:
        after_cap_counts[src_label] += 1
        if had_cot:
            cot_withheld += 1
        if adapted.get("teacher_logits"):
            with_logits += 1
        elif adapted.get("teacher_probs"):
            probs_only += 1
        if adapted.get("teacher_agrees_with_gold") is False:
            disagree_cnt += 1
        by_kind[str(adapted.get("question_type") or "unknown")] += 1
        by_kd_mode[str(adapted.get("kd_mode") or "unknown")] += 1
        max_num_options = max(max_num_options, int(adapted.get("num_options") or 0))
        if is_multi_img:
            multi_img_rows += 1
        raw_candidates.append(adapted)

    by_source_out = _build_capped_by_source(
        by_source_drops=by_source_drops,
        before_cap_counts=before_cap_counts,
        after_cap_counts=after_cap_counts,
    )
    stats: dict[str, Any] = {
        "files": [str(f) for f in files],
        "admitted": len(raw_candidates),
        "admitted_before_cap": pre_cap_admitted,
        "admitted_after_cap": len(raw_candidates),
        "dropped_by_cap": pre_cap_admitted - len(raw_candidates),
        "dropped": int(sum(dropped_by_reason.values())),
        "dropped_by_reason": dict(sorted(dropped_by_reason.items())),
        **_per_source_summary_maps(by_source_out),
        "by_source": by_source_out,
        "skipped": dict(skipped),
        "by_kind": dict(by_kind),
        "by_kd_mode": dict(by_kd_mode),
        "with_teacher_logits": with_logits,
        "probs_only_fallback": probs_only,
        "teacher_disagrees_kept": disagree_cnt,
        "cot_traces_withheld_from_student_prompt": cot_withheld,
        "max_num_options": max_num_options,
        "multi_image_rows": multi_img_rows,
    }
    return raw_candidates, stats


def load_replay_parquet_rows(
    parquet_patterns: Sequence[str | Path],
    *,
    max_rows: int = 0,
    seed: int = 20261204,
    blocked_eval_index: Any | None = None,
    blocked_ids: Iterable[str] | None = None,
    blocked_hashes: Iterable[str] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Load baseline/High-K replay Parquet rows while enforcing fail-closed path & canonical row-level firewall exclusions."""
    import pyarrow.parquet as pq

    files = resolve_parquet_files(parquet_patterns)
    if not files:
        raise FileNotFoundError(f"No replay Parquet files matched patterns: {[str(x) for x in parquet_patterns]}")

    probe = _compile_blocked_identity_probe(
        blocked_eval_index=blocked_eval_index,
        blocked_ids=blocked_ids,
        blocked_hashes=blocked_hashes,
    )
    admitted_pairs: list[tuple[str, dict[str, Any]]] = []
    dropped_by_reason: collections.Counter[str] = collections.Counter()
    by_source_drops: dict[str, collections.Counter[str]] = {}
    before_cap_counts: collections.Counter[str] = collections.Counter()
    total_scanned = 0

    for fp in files:
        ok_path, path_reason = check_source_path_and_split(fp, split=None)
        if not ok_path:
            raise ValueError(f"Blocked replay Parquet path ({fp}): {path_reason}")
        pf = pq.ParquetFile(str(fp))
        for batch in pf.iter_batches(batch_size=2048):
            for raw in batch.to_pylist():
                total_scanned += 1
                excluded, excl_reason, src_label = classify_row_exclusion(
                    raw,
                    _compiled_probe=probe,
                    base_dir=fp.parent,
                )
                by_source_drops.setdefault(src_label, collections.Counter())
                if excluded:
                    r_key = str(excl_reason or "excluded")
                    by_source_drops[src_label][r_key] += 1
                    dropped_by_reason[r_key] += 1
                    continue
                before_cap_counts[src_label] += 1
                out_row = dict(raw)
                if "cot_trace" in out_row:
                    out_row["cot_trace"] = ""
                admitted_pairs.append((src_label, out_row))

    pre_cap_admitted = len(admitted_pairs)
    if int(max_rows) > 0 and len(admitted_pairs) > int(max_rows):
        rng = random.Random(int(seed))
        rng.shuffle(admitted_pairs)
        admitted_pairs = admitted_pairs[: int(max_rows)]

    after_cap_counts = collections.Counter(src for src, _ in admitted_pairs)
    admitted_rows = [row for _, row in admitted_pairs]
    by_source_out = _build_capped_by_source(
        by_source_drops=by_source_drops,
        before_cap_counts=before_cap_counts,
        after_cap_counts=after_cap_counts,
    )
    stats: dict[str, Any] = {
        "files": [str(f) for f in files],
        "total_scanned": total_scanned,
        "admitted": len(admitted_rows),
        "admitted_before_cap": pre_cap_admitted,
        "admitted_after_cap": len(admitted_rows),
        "dropped_by_cap": pre_cap_admitted - len(admitted_rows),
        "dropped": int(sum(dropped_by_reason.values())),
        "dropped_by_reason": dict(sorted(dropped_by_reason.items())),
        **_per_source_summary_maps(by_source_out),
        "by_source": by_source_out,
    }
    return admitted_rows, stats


def add_holdout_firewall_args(
    p: argparse.ArgumentParser,
    *,
    default_cert_manifests: Sequence[Path] = (DEFAULT_HOLDOUT_MANIFEST_PATHS["cert_suite_v2_needle_32k"],),
) -> None:
    """Attach canonical fail-closed holdout firewall and no-compute preflight CLI options."""
    p.add_argument(
        "--eval-firewall",
        type=Path,
        default=DEFAULT_HOLDOUT_MANIFEST_PATHS["eval_firewall"],
        help="Path to eval_firewall_v1.json (required unless --allow-unprotected-no-firewall).",
    )
    p.add_argument(
        "--fixed1k",
        type=Path,
        default=DEFAULT_HOLDOUT_MANIFEST_PATHS["fixed1k"],
        help="Path to fixed-1k.jsonl(.gz) holdout manifest (required unless --allow-unprotected-no-firewall).",
    )
    p.add_argument(
        "--sealed-gate",
        type=Path,
        default=DEFAULT_HOLDOUT_MANIFEST_PATHS["sealed_gate"],
        help="Path to sealed_gate.jsonl holdout manifest (required unless --allow-unprotected-no-firewall).",
    )
    p.add_argument(
        "--cert-manifest",
        type=Path,
        action="append",
        default=None,
        help="Cert suite holdout manifest(s) (defaults to fleet cert_suite_v2 manifests).",
    )
    p.add_argument("--blocked-manifest", type=Path, action="append", default=[], help="Extra blocked eval manifest(s).")
    p.add_argument("--blocked-id", action="append", default=[], help="Explicit blocked eval row IDs.")
    p.add_argument("--blocked-hash", action="append", default=[], help="Explicit blocked eval text/image hashes.")
    p.add_argument(
        "--allow-unprotected-no-firewall",
        action="store_true",
        default=False,
        help="Diagnostic-only override disabling mandatory holdout registries.",
    )
    p.add_argument(
        "--preflight-audit",
        "--check-firewall-only",
        dest="preflight_audit",
        action="store_true",
        default=False,
        help="Verify holdout registries, SHA-256 input files, and run full row-level/identity exclusions with zero GPU/torch model load.",
    )
    p.set_defaults(_default_cert_manifests=[Path(x) for x in default_cert_manifests])


def resolve_configured_holdout_specs(args: argparse.Namespace) -> dict[str, Path]:
    """Return mapping of ALL configured holdout registries from default or overridden CLI args."""
    specs: dict[str, Path] = {}
    if getattr(args, "eval_firewall", None) is not None:
        specs["eval_firewall"] = Path(args.eval_firewall).expanduser()
    if getattr(args, "fixed1k", None) is not None:
        specs["fixed1k"] = Path(args.fixed1k).expanduser()
    if getattr(args, "sealed_gate", None) is not None:
        specs["sealed_gate"] = Path(args.sealed_gate).expanduser()
    cert_list = getattr(args, "cert_manifest", None)
    if cert_list is None:
        cert_list = getattr(args, "_default_cert_manifests", [DEFAULT_HOLDOUT_MANIFEST_PATHS["cert_suite_v2_needle_32k"]])
    for i, cp in enumerate(cert_list or ()):
        if cp is not None:
            specs[f"cert_manifest_{i}"] = Path(cp).expanduser()
    for i, bp in enumerate(getattr(args, "blocked_manifest", None) or ()):
        if bp is not None:
            specs[f"blocked_manifest_{i}"] = Path(bp).expanduser()
    return specs


def has_explicit_holdout_override(args: argparse.Namespace) -> bool:
    """Return True if any non-default holdout CLI flag was explicitly provided."""
    return bool(
        getattr(args, "blocked_manifest", None)
        or getattr(args, "blocked_id", None)
        or getattr(args, "blocked_hash", None)
        or getattr(args, "cert_manifest", None) is not None
        or getattr(args, "eval_firewall", None) != DEFAULT_HOLDOUT_MANIFEST_PATHS["eval_firewall"]
        or getattr(args, "fixed1k", None) != DEFAULT_HOLDOUT_MANIFEST_PATHS["fixed1k"]
        or getattr(args, "sealed_gate", None) != DEFAULT_HOLDOUT_MANIFEST_PATHS["sealed_gate"]
    )


def build_mandatory_holdout_probe_from_args(args: argparse.Namespace) -> tuple[dict[str, Any] | None, dict[str, Any]]:
    """Build and fail-closed validate the mandatory holdout probe across ALL configured holdout registries."""
    if bool(getattr(args, "allow_unprotected_no_firewall", False)):
        return None, {"unprotected_override": True}
    specs = resolve_configured_holdout_specs(args)
    probe = build_holdout_identity_probe(
        specs,
        blocked_ids=getattr(args, "blocked_id", None),
        blocked_hashes=getattr(args, "blocked_hash", None),
        allow_unprotected_no_firewall=False,
    )
    assert probe is not None
    return probe, dict(probe.get("registries") or {})


def compute_input_files_sha256(paths: Sequence[str | Path]) -> dict[str, str]:
    """Compute SHA-256 digests for all distinct resolved input files."""
    out: dict[str, str] = {}
    seen: set[Path] = set()
    for raw in paths:
        p = Path(raw).expanduser()
        if not p.is_file():
            continue
        rp = p.resolve()
        if rp in seen:
            continue
        seen.add(rp)
        out[str(p)] = file_sha256(p)
    return out


def extract_registry_digests(firewall_registries: Mapping[str, Any]) -> tuple[dict[str, str], list[str]]:
    """Extract validated 64-hex SHA-256 digests and identity-coverage errors for holdout registries."""
    digests: dict[str, str] = {}
    errors: list[str] = []
    for raw_name, meta in sorted(firewall_registries.items()):
        name = str(raw_name)
        if name == "unprotected_override":
            continue
        if not isinstance(meta, Mapping):
            errors.append(f"{name}:invalid_metadata")
            continue
        sha = str(meta.get("sha256") or "").strip().lower()
        if len(sha) != 64 or any(c not in "0123456789abcdef" for c in sha):
            errors.append(f"{name}:missing_or_invalid_sha256")
        else:
            digests[name] = sha
        if int(meta.get("total_identities_added") or 0) <= 0:
            errors.append(f"{name}:zero_identities")
    return digests, errors


def build_preflight_audit_report(
    *,
    entry_point: str,
    input_files: Sequence[str | Path],
    firewall_registries: Mapping[str, Any],
    stream_audits: Mapping[str, Mapping[str, Any] | None],
    allow_unprotected_no_firewall: bool = False,
    gate_failure_reasons: Sequence[str] | None = None,
    extra: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Assemble uniform release-gate JSON report for `--preflight-audit` / `--check-firewall-only` runs."""
    combined = aggregate_exclusion_audits(stream_audits)
    input_sha_map = compute_input_files_sha256(input_files)
    registry_digests, reg_errors = extract_registry_digests(firewall_registries)

    failures: list[str] = []
    if bool(allow_unprotected_no_firewall) or bool(firewall_registries.get("unprotected_override")):
        failures.append("unprotected_no_firewall_override_forbidden")
    if not registry_digests:
        failures.append("missing_populated_holdout_registries")
    failures.extend(reg_errors)
    if not input_sha_map:
        failures.append("missing_input_files_sha256")
    if int(combined["admitted_after_cap"]) <= 0:
        failures.append("zero_admitted_rows_after_exclusion")
    for r in gate_failure_reasons or ():
        rs = str(r).strip()
        if rs and rs not in failures:
            failures.append(rs)

    gate_pass = len(failures) == 0
    report: dict[str, Any] = {
        "preflight_audit": True,
        "gate_pass": gate_pass,
        "gate_failure_reasons": failures,
        "entry_point": str(entry_point),
        "registry_digests": registry_digests,
        "input_files_sha256": input_sha_map,
        "firewall_registries": dict(firewall_registries),
        "admitted_before_cap": combined["admitted_before_cap"],
        "admitted_after_cap": combined["admitted_after_cap"],
        "dropped_by_cap": combined["dropped_by_cap"],
        "dropped": combined["dropped"],
        "admitted_before_cap_by_source": combined["admitted_before_cap_by_source"],
        "admitted_after_cap_by_source": combined["admitted_after_cap_by_source"],
        "dropped_by_cap_by_source": combined["dropped_by_cap_by_source"],
        "dropped_by_reason": combined["dropped_by_reason"],
        "by_source": combined["by_source"],
        "streams": combined["streams"],
        "exclusion_audit": combined,
    }
    if extra:
        report.update(extra)
    return report


def _find_forbidden_herb380m_paths(obj: Any, prefix: str = "") -> list[str]:
    hits: list[str] = []
    if isinstance(obj, Mapping):
        for k, v in obj.items():
            p = f"{prefix}.{k}" if prefix else str(k)
            if FORBIDDEN_DELISTED_MODEL_RE.search(str(k)):
                hits.append(p)
            hits.extend(_find_forbidden_herb380m_paths(v, p))
    elif isinstance(obj, Sequence) and not isinstance(obj, (str, bytes)):
        for idx, v in enumerate(obj):
            hits.extend(_find_forbidden_herb380m_paths(v, f"{prefix}[{idx}]"))
    elif isinstance(obj, str):
        if FORBIDDEN_DELISTED_MODEL_RE.search(obj):
            hits.append(prefix or "<root>")
    return hits


def validate_qwen4_50k_recipe(recipe: Mapping[str, Any]) -> list[str]:
    """Return a list of schema, compatibility, baseline, or policy violations (empty == valid)."""
    errors: list[str] = []

    def _req(cond: bool, msg: str) -> None:
        if not cond:
            errors.append(msg)

    _req(recipe.get("schema_version") == "herb.qwen4_50k_kd_wave.v1", "invalid schema_version")
    _req(recipe.get("recipe_id") == "qwen4_50k_kd_wave1", "invalid recipe_id")
    bad_380_hits = _find_forbidden_herb380m_paths(recipe)
    _req(not bad_380_hits, f"delisted model references forbidden: {bad_380_hits}")

    pack = recipe.get("teacher_pack") or {}
    _req("qwen4_35b_a3b_50k" in str(pack.get("bucket_dir") or ""), "teacher_pack.bucket_dir must point to qwen4_35b_a3b_50k")
    _req(int(pack.get("qwen4_max_options_per_question", 0)) == 26, "teacher_pack.qwen4_max_options_per_question must reflect 26-letter ceiling")
    cot_pol = pack.get("brief_cot_policy") or {}
    _req(cot_pol.get("forbid_cot_trace_in_student_input") is True, "brief_cot_policy.forbid_cot_trace_in_student_input must be true")
    _req(cot_pol.get("allow_missing_teacher_logits_fallback") is True, "brief_cot_policy.allow_missing_teacher_logits_fallback must be true")

    tracks = recipe.get("tracks") or {}

    # Track A: herb-150m
    t_h150 = tracks.get("herb_150m_text_highk_reasoning") or {}
    base_h = t_h150.get("prod_baseline") or {}
    _req(abs(float(base_h.get("official_di03_o1", 0.0)) - 43.03) <= 1e-3, "herb-150m prod_baseline.official_di03_o1 must be 43.03")
    _req(abs(float(base_h.get("fixed1k_di03_o1", 0.0)) - 42.61) <= 1e-3, "herb-150m prod_baseline.fixed1k_di03_o1 must be 42.61")
    h_modes = t_h150.get("supported_primitives") or []
    for prim in ("noul", "choice", "score"):
        _req(prim in h_modes, f"herb-150m supported_primitives missing {prim}")
    _req(int(t_h150.get("high_k_replay_max_options", 0)) >= 120, "herb-150m high_k_replay_max_options must be >= 120")
    h_loss = t_h150.get("loss") or {}
    _req(h_loss.get("use_wclip") is True, "herb-150m loss.use_wclip must be true")
    _req(float(h_loss.get("tau", 0.0)) >= 1.2, "herb-150m loss.tau must be >= 1.2")
    _req((t_h150.get("calibration") or {}).get("refit_on_val_balanced") is True, "herb-150m calibration.refit_on_val_balanced must be true")
    _req((t_h150.get("parity_gate") or {}).get("require_fixed1k_non_regression") is True, "herb-150m parity_gate.require_fixed1k_non_regression must be true")
    _req(float((t_h150.get("parity_gate") or {}).get("fixed1k_min_di", 0.0)) >= 42.61, "herb-150m parity_gate.fixed1k_min_di must be >= 42.61")

    # Track B: EG2-Omni (arm_2g_modulewise)
    t_eg2 = tracks.get("eg2_omni_arm2g_vqa_multi_image") or {}
    base_e = t_eg2.get("prod_baseline") or {}
    _req(abs(float(base_e.get("photo_box_gated_acc50", 0.0)) - 0.8562) <= 1e-4, "EG2 photo_box_gated_acc50 baseline must be 0.8562")
    _req(abs(float(base_e.get("audio_sealed_real_acc", 0.0)) - 0.8833) <= 1e-4, "EG2 audio_sealed_real_acc baseline must be 0.8833")
    _req(abs(float(base_e.get("multi_image_box_raw_acc50", 0.0)) - 0.9750) <= 1e-4, "EG2 multi_image_box_raw_acc50 baseline must be 0.9750")
    _req(abs(float(base_e.get("realworld_vqa_real_acc", 0.0)) - 0.6250) <= 1e-4, "EG2 realworld_vqa_real_acc baseline must be 0.6250")
    cal_e = t_eg2.get("modality_aware_calibration") or {}
    _req(cal_e.get("regime") == "text_cal_keep_mm_unscaled", "EG2 calibration regime must be text_cal_keep_mm_unscaled")
    _req(cal_e.get("vision_cal_a") == [0.0, 0.0, 0.0], "EG2 vision_cal_a must stay [0,0,0]")
    _req(cal_e.get("audio_cal_a") == [0.0, 0.0, 0.0], "EG2 audio_cal_a must stay [0,0,0]")
    _req(cal_e.get("omni_cal_a") == [0.0, 0.0, 0.0], "EG2 omni_cal_a must stay [0,0,0]")
    graft = t_eg2.get("modulewise_graft") or {}
    _req(graft.get("preserve_box_and_audio_towers") is True, "EG2 modulewise_graft.preserve_box_and_audio_towers must be true")
    _req((t_eg2.get("vqa_kd") or {}).get("multi_image_enabled") is True, "EG2 vqa_kd.multi_image_enabled must be true")

    finops = recipe.get("finops") or {}
    _req(finops.get("dry_run_first") is True, "finops.dry_run_first must be true")
    _req(finops.get("no_paid_launch_during_prep") is True, "finops.no_paid_launch_during_prep must be true")
    return errors


def estimate_single_gpu_vast_cost(
    *,
    herb150m_steps: int = 2400,
    eg2_text_steps: int = 3000,
    eg2_omni_vqa_steps: int = 900,
    gpu_tier: str = "rtx_5090_1x",
    omni_gpu_tier: str = "h200_1x_us",
) -> dict[str, Any]:
    """Compute single-GPU Vast time and USD cost estimates from observed throughput + live offers."""
    if gpu_tier not in LIVE_SINGLE_GPU_VAST_QUOTES:
        raise KeyError(f"Unknown gpu_tier {gpu_tier!r}")
    if omni_gpu_tier not in LIVE_SINGLE_GPU_VAST_QUOTES:
        raise KeyError(f"Unknown omni_gpu_tier {omni_gpu_tier!r}")

    q150 = LIVE_SINGLE_GPU_VAST_QUOTES[gpu_tier]
    qeg2 = LIVE_SINGLE_GPU_VAST_QUOTES[omni_gpu_tier]

    # Herb-150M (152.9M BF16, ~16K tok/step micro * grad_accum=2):
    # Conservative 0.55 s/step train + ~0.25h sync/WiSE-FT/cal/fixed-1k parity gate
    h150_sec_per_step = 0.55 if "5090" in gpu_tier or "l40s" in gpu_tier else 0.32
    h150_train_h = (int(herb150m_steps) * h150_sec_per_step) / 3600.0
    h150_overhead_h = 0.25
    h150_total_h = round(h150_train_h + h150_overhead_h, 2)
    h150_cost = round(h150_total_h * float(q150["dph_usd"]), 2)

    # EG2-Omni Text leg anchored directly to c1_v4_full_kd observed GPU throughput:
    # 12,648 steps in 10,201s on 8 GPUs (19.2K tok/GPU/step, grad_accum=2 -> ~0.81 s/step per GPU).
    # Single GPU runs same 19.2K tok/step at ~0.85 s/step on H200/B200 (0.95 s/step on 5090 w/ grad_ckpt).
    eg2_txt_sps = 0.95 if "5090" in omni_gpu_tier else (0.85 if "h200" in omni_gpu_tier or "l40s" in omni_gpu_tier else 0.65)
    eg2_vqa_sps = 1.60 if "h200" in omni_gpu_tier else (1.20 if "b200" in omni_gpu_tier else 2.20)
    eg2_text_h = (int(eg2_text_steps) * eg2_txt_sps) / 3600.0
    eg2_vqa_h = (int(eg2_omni_vqa_steps) * eg2_vqa_sps) / 3600.0
    eg2_eval_overhead_h = 0.40  # soup + text_cal_keep_mm_unscaled + fixed-1k + cert_suite_v2
    eg2_total_h = round(eg2_text_h + eg2_vqa_h + eg2_eval_overhead_h, 2)
    eg2_cost = round(eg2_total_h * float(qeg2["dph_usd"]), 2)

    return {
        "herb_150m_run": {
            "gpu_tier": gpu_tier,
            "gpu_name": q150["gpu_name"],
            "offer_id": q150["offer_id"],
            "dph_usd": q150["dph_usd"],
            "steps": int(herb150m_steps),
            "train_hours": round(h150_train_h, 2),
            "eval_and_sync_hours": h150_overhead_h,
            "total_hours": h150_total_h,
            "estimated_cost_usd": h150_cost,
        },
        "eg2_omni_arm2g_run": {
            "gpu_tier": omni_gpu_tier,
            "gpu_name": qeg2["gpu_name"],
            "offer_id": qeg2["offer_id"],
            "dph_usd": qeg2["dph_usd"],
            "text_steps": int(eg2_text_steps),
            "vqa_steps": int(eg2_omni_vqa_steps),
            "text_hours": round(eg2_text_h, 2),
            "vqa_multi_image_hours": round(eg2_vqa_h, 2),
            "soup_cal_cert_hours": eg2_eval_overhead_h,
            "total_hours": eg2_total_h,
            "estimated_cost_usd": eg2_cost,
        },
        "combined_sequential_total_usd": round(h150_cost + eg2_cost, 2),
    }
