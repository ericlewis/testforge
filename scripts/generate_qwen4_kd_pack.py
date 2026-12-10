#!/usr/bin/env python3
"""Zero-Cost Qwen4-35B-A3B KD Soft-Label Factory (`herb-150m` & `EG2-Omni VQA`).

Generates firewall-certified, resume-safe TestForge KD Parquet packs from a local
OpenAI-compatible `llama-server` (`http://127.0.0.1:8096`, `enable_thinking=False`)
targeting strictly `herb-150m` (text flagship) and `EG2-Omni VQA` (vision).

Supports two complementary distillation modes:
  1. `1tok_logprob` (`max_tokens=1`, `top_logprobs=20`): verifies `valid_mass >= 0.95`
     and `0` reasoning leaks, emitting full aligned normalized `teacher_probs`
     distributions across canonical options (`choice`, `noul`, `score`, plus
     multimodal `realworld_vqa` training rows via `--mmproj`).
  2. `brief_cot` (`brief-CoT -> FINAL: <LETTER>`): targets multi-step reasoning and
     high-K (`>=8`-way) math/knowledge packs, strictly validating the extracted
     option and recording soft/hard `teacher_probs` + concise `cot_trace`.

Fail-Closed Zero-Leakage Firewall (enforced BEFORE any teacher HTTP call):
  - `check_source_path_and_split` (`eval_firewall.py`) + blocked corpus path check
  - Deterministic `seed=9115` 300-row index holdout exclusion for protected
    `stage3_ready` / `allow380` / `v21+` packs
  - Explicit `fixed-1k`, `sealed_gate`, `--blocked-manifest`, and `eval_firewall_v1.json`
    exclusion matching source IDs, `family_id`, canonical sorted-JSON `state` /
    `(state, question)` hashes, and `image_sha256`
  - Natural multimodal phrasing guard (`check_natural_phrasing`)
"""

from __future__ import annotations

import argparse
import base64
import collections
import concurrent.futures
import dataclasses
import gzip
import hashlib
import json
import logging
import math
import os
import random
import re
import statistics
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence

import pyarrow as pa
import pyarrow.parquet as pq

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC_ROOT = _REPO_ROOT / "src"
if str(_SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(_SRC_ROOT))

from testforge.core.types import KIND_TO_TYPE_ID  # noqa: E402
from testforge.eval.eval_firewall import (  # noqa: E402
    EvalFirewallIndex,
    _extract_row_fingerprints as extract_eval_firewall_fingerprints,
    bytes_sha256,
    check_natural_phrasing,
    check_source_path_and_split,
    classify_license_tier,
    file_sha256,
    normalize_text_for_hash,
    text_fingerprint,
)

_LOGGER = logging.getLogger("generate_qwen4_kd_pack")
_SUPPORTED_RECORD_EXTENSIONS: frozenset[str] = frozenset(
    {".parquet", ".json", ".jsonl", ".ndjson", ".jsonl.gz", ".ndjson.gz"}
)

OPTION_ALPHABET = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
DEFAULT_TEACHER_NAME = "Qwen4-35B-A3B"
DEFAULT_TARGET_MODELS = ("herb-150m", "eg2-omni-vqa")
DEFAULT_COT_FAMILY_KEYWORDS: tuple[str, ...] = (
    "mmlu_pro",
    "mmlu-pro",
    "gsm8k",
    "math",
    "aqua",
    "gpqa",
    "simplebench",
    "causal",
    "python_trace",
    "pyexec",
    "multihop",
    "reasoning",
    "logic",
)

_PROTECTED_SEED9115_RE = re.compile(
    r"(?:^|[/_\-])(?:stage3_ready|stage3|allow380|longctx|v(?:2[1-9]|[3-9]\d))",
    re.IGNORECASE,
)

_BLOCKED_CORPUS_PATTERNS: tuple[tuple[str, str], ...] = (
    ("vela3_gold_gated", "eval_contaminated_vela3_gated"),
    ("stage3_pending/", "unscored_or_superseded_stage3_pending"),
    ("stage3_unscored/", "unscored_stage3_unscored"),
    ("stage2/", "duplicate_or_contaminated_legacy_stage2"),
    ("cert_suite_v2", "sealed_cert_suite_v2"),
)

_FINAL_LINE_RE = re.compile(
    r"(?:^|\n)\s*(?:FINAL|ANSWER|CHOICE)\s*:\s*\**\(?([A-Z])\)?\**\s*(?:\.|\))?\s*$",
    re.IGNORECASE,
)

_NOUL_TRUE_ALIASES = frozenset({"true", "yes", "1", "t", "y"})
_NOUL_FALSE_ALIASES = frozenset({"false", "no", "0", "f", "n"})

QWEN4_KD_PARQUET_SCHEMA = pa.schema(
    [
        ("id", pa.string()),
        ("source_family", pa.string()),
        ("source", pa.string()),
        ("workflow", pa.string()),
        ("triplet_id", pa.string()),
        ("state", pa.string()),
        ("questions", pa.string()),
        ("gold", pa.string()),
        ("teacher_probs", pa.string()),
        ("teacher_logits", pa.string()),
        ("target_models", pa.string()),
        ("modality", pa.string()),
        ("split", pa.string()),
        ("license", pa.string()),
        ("license_tier", pa.string()),
        ("kd_mode", pa.string()),
        ("teacher_model", pa.string()),
        ("valid_mass", pa.float64()),
        ("cot_trace", pa.string()),
        ("teacher_agrees_with_gold", pa.bool_()),
        ("question_type", pa.string()),
        ("num_options", pa.int32()),
        ("image_bytes", pa.binary()),
        ("image_sha256", pa.string()),
        ("infonce_caption", pa.string()),
    ]
)

PostChatFn = Callable[[str, Mapping[str, Any]], tuple[float, dict[str, Any]]]


def post_chat_completion(
    base_url: str,
    payload: Mapping[str, Any],
    *,
    timeout: float = 180.0,
) -> tuple[float, dict[str, Any]]:
    """POST a chat completion request to local OpenAI-compatible `llama-server`."""
    url = f"{base_url.rstrip('/')}/v1/chat/completions"
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        body = json.loads(resp.read().decode("utf-8"))
    return (time.perf_counter() - t0) * 1000.0, body


def _http_get_json(url: str, timeout: float = 10.0) -> dict[str, Any]:
    with urllib.request.urlopen(url, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _maybe_json(value: Any) -> Any:
    if isinstance(value, str):
        s = value.strip()
        if (s.startswith("{") and s.endswith("}")) or (s.startswith("[") and s.endswith("]")):
            try:
                return json.loads(s)
            except Exception:
                return value
    return value


def _canonical_json_str(value: Any) -> str:
    """Serialize dicts/lists deterministically via sorted compact JSON, else stripped text."""
    parsed = _maybe_json(value)
    if isinstance(parsed, (Mapping, list, tuple)):
        return json.dumps(parsed, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    if parsed is None:
        return ""
    return str(parsed).strip()


def _canonical_norm_sha256(value: Any) -> str:
    raw = _canonical_json_str(value)
    norm = " ".join(raw.lower().split())
    if not norm:
        return ""
    return hashlib.sha256(norm.encode("utf-8")).hexdigest()


def _sq_sha256(state: Any, question: Any) -> str:
    s_norm = " ".join(_canonical_json_str(state).lower().split())
    q_norm = " ".join(_canonical_json_str(question).lower().split())
    return hashlib.sha256(f"{s_norm}\n{q_norm}".encode("utf-8")).hexdigest()


def _id_sha256(val: str) -> str:
    return hashlib.sha256(val.strip().encode("utf-8")).hexdigest()


def compute_generation_config_fingerprint(
    *,
    mode: str,
    model_name: str,
    min_valid_mass: float = 0.95,
    cot_max_tokens: int = 384,
    cot_min_options: int = 8,
    cot_label_smoothing: float = 0.0,
    cot_for_vision: bool = False,
) -> str:
    """Return a deterministic fingerprint of teacher model & generation settings."""
    payload = {
        "mode": str(mode),
        "model_name": str(model_name),
        "min_valid_mass": round(float(min_valid_mass), 6),
        "cot_max_tokens": int(cot_max_tokens),
        "cot_min_options": int(cot_min_options),
        "cot_label_smoothing": round(float(cot_label_smoothing), 6),
        "cot_for_vision": bool(cot_for_vision),
    }
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:12]


def build_task_record_uid(
    source_file: str | Path,
    global_row_idx: int,
    qid: str,
    config_fingerprint: str = "",
) -> str:
    """Build collision-free `record_uid` from resolved path digest, row index, qid, and config."""
    resolved = str(Path(source_file).expanduser().resolve())
    src_digest = hashlib.sha256(resolved.encode("utf-8")).hexdigest()[:16]
    base = f"{src_digest}:{int(global_row_idx)}:{qid}"
    return f"{base}:{config_fingerprint}" if config_fingerprint else base


def _detect_mime(raw: bytes) -> str:
    if raw[:8] == b"\x89PNG\r\n\x1a\n":
        return "image/png"
    if raw[:2] == b"\xff\xd8":
        return "image/jpeg"
    if raw[:4] == b"RIFF" and raw[8:12] == b"WEBP":
        return "image/webp"
    return "image/png"


def compute_seed9115_holdout_indices(total_rows: int, *, holdout_n: int = 300, seed: int = 9115) -> set[int]:
    """Return deterministic `seed=9115` 300-row holdout indices matching `train_eg2_text_kd.py`."""
    if total_rows <= 0 or holdout_n <= 0:
        return set()
    idx = list(range(total_rows))
    random.Random(seed).shuffle(idx)
    return set(idx[: min(holdout_n, total_rows)])


def is_protected_seed9115_path(path: str | Path) -> bool:
    """Return True for `stage3_ready` / `allow380` / `v21+` packs subject to `seed=9115` exclusion."""
    return bool(_PROTECTED_SEED9115_RE.search(str(path)))


def validate_input_source_path(path: str | Path, *, split: str | None = None) -> None:
    """Fail-closed path & split validation before reading or generating from an input pack."""
    ok, reason = check_source_path_and_split(path, split=split)
    if not ok:
        raise ValueError(f"Blocked input path {path!r}: {reason}")
    low = str(path).replace("\\", "/").lower()
    for pat, b_reason in _BLOCKED_CORPUS_PATTERNS:
        if pat.lower() in low:
            raise ValueError(f"Blocked input path {path!r}: {b_reason}")
    if low.endswith("_unscored.parquet") or "_unmined." in low:
        raise ValueError(f"Blocked unscored/unmined input path {path!r}")


def _iter_records_any(path: Path) -> Iterable[dict[str, Any]]:
    name = path.name.lower()
    if not any(name.endswith(ext) for ext in _SUPPORTED_RECORD_EXTENSIONS):
        raise ValueError(
            f"Unsupported record file extension for {path!s}; "
            f"expected one of {sorted(_SUPPORTED_RECORD_EXTENSIONS)}"
        )
    if name.endswith(".parquet"):
        pf = pq.ParquetFile(path)
        for batch in pf.iter_batches(batch_size=4096):
            for row in batch.to_pylist():
                if not isinstance(row, Mapping):
                    raise ValueError(f"Non-mapping Parquet row in {path!s}: {type(row).__name__}")
                yield dict(row)
        return
    if name.endswith(".json"):
        data = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(data, list):
            for idx, item in enumerate(data):
                if not isinstance(item, Mapping):
                    raise ValueError(f"Non-object JSON record at index {idx} in {path!s}")
                yield dict(item)
        elif isinstance(data, Mapping):
            container_key = next((k for k in ("rows", "items", "cases") if k in data), None)
            if container_key is not None:
                rows = data[container_key]
                if not isinstance(rows, list):
                    raise ValueError(f"Expected list for {container_key!r} in {path!s}")
                for idx, item in enumerate(rows):
                    if not isinstance(item, Mapping):
                        raise ValueError(f"Non-object JSON record in {container_key!r}[{idx}] in {path!s}")
                    yield dict(item)
            else:
                yield dict(data)
        else:
            raise ValueError(f"Unsupported top-level JSON structure ({type(data).__name__}) in {path!s}")
        return
    opener = gzip.open if name.endswith(".gz") else open
    with opener(path, "rt", encoding="utf-8") as fh:
        for lineno, line in enumerate(fh, 1):
            if line.strip():
                obj = json.loads(line)
                if not isinstance(obj, Mapping):
                    raise ValueError(f"Non-object JSONL record at line {lineno} in {path!s}")
                yield dict(obj)


@dataclasses.dataclass
class BlockedEvalRegistry:
    """Fail-closed in-memory registry of blocked eval IDs, family IDs, canonical hashes, and images."""

    id_hashes: set[str] = dataclasses.field(default_factory=set)
    family_id_hashes: set[str] = dataclasses.field(default_factory=set)
    state_hashes: set[str] = dataclasses.field(default_factory=set)
    sq_hashes: set[str] = dataclasses.field(default_factory=set)
    text_fps: set[str] = dataclasses.field(default_factory=set)
    case_ids: set[str] = dataclasses.field(default_factory=set)
    image_hashes: set[str] = dataclasses.field(default_factory=set)
    source_counts: dict[str, int] = dataclasses.field(default_factory=dict)
    source_stats: dict[str, dict[str, int]] = dataclasses.field(default_factory=dict)

    def _collect_row_identities(
        self,
        row: Mapping[str, Any],
    ) -> tuple[set[str], set[str], set[str], set[str], set[str], set[str], set[str]]:
        row_case_ids: set[str] = set()
        row_id_hashes: set[str] = set()
        row_family_id_hashes: set[str] = set()
        row_state_hashes: set[str] = set()
        row_sq_hashes: set[str] = set()
        row_text_fps: set[str] = set()
        row_image_hashes: set[str] = set()

        ev = row.get("_evaluation")
        cands: list[Any] = [
            row.get(k)
            for k in (
                "id",
                "source_id",
                "row_id",
                "case_id",
                "item_id",
                "run_id",
                "uid",
                "example_id",
                "question_id",
            )
        ]
        if isinstance(ev, Mapping):
            cands.append(ev.get("run_id"))
        for raw_id in cands:
            if raw_id is None:
                continue
            s = str(raw_id).strip()
            if s:
                row_case_ids.add(s)
                row_id_hashes.add(_id_sha256(s))

        fam = row.get("family_id")
        if fam is not None and str(fam).strip():
            f_str = str(fam).strip()
            row_case_ids.add(f_str)
            row_id_hashes.add(_id_sha256(f_str))
            row_family_id_hashes.add(_id_sha256(f_str))

        fw_hashes, fw_ids = extract_eval_firewall_fingerprints(row)
        row_text_fps.update(fw_hashes)
        for cid in fw_ids:
            row_case_ids.add(cid)
            row_id_hashes.add(_id_sha256(cid))

        state = row.get("state")
        parsed_state = _maybe_json(state)
        if state is not None and _canonical_json_str(state) not in ("", "{}", "[]", "null"):
            st_canon = _canonical_json_str(state)
            if len(st_canon) >= 16:
                row_state_hashes.add(_canonical_norm_sha256(state))
            for variant in (state, parsed_state, st_canon):
                fp = text_fingerprint(variant)
                if fp:
                    row_text_fps.add(fp)

        for qk in ("question", "instructions", "prompt"):
            qv = row.get(qk)
            if qv is not None:
                row_sq_hashes.add(_sq_sha256(state, qv))
                for variant in (qv, _canonical_json_str(qv)):
                    fp = text_fingerprint(variant)
                    if fp:
                        row_text_fps.add(fp)

        qs = _maybe_json(row.get("questions"))
        if isinstance(qs, Mapping):
            for qid, qspec in qs.items():
                if isinstance(qspec, Mapping):
                    q_raw = qspec.get("instructions")
                    if q_raw is None:
                        q_raw = qspec.get("prompt")
                    if q_raw is None:
                        q_raw = qspec.get("question")
                    if q_raw is None:
                        q_raw = str(qid)
                    row_sq_hashes.add(_sq_sha256(state, q_raw))
                    for st_v, q_v in (
                        (parsed_state, _maybe_json(q_raw)),
                        (_canonical_json_str(state), _canonical_json_str(q_raw)),
                    ):
                        combined = f"{normalize_text_for_hash(st_v)} || {normalize_text_for_hash(q_v)}"
                        fp = text_fingerprint(combined)
                        if fp:
                            row_text_fps.add(fp)

        img_b = row.get("image_bytes")
        if isinstance(img_b, (bytes, bytearray)) and img_b:
            row_image_hashes.add(bytes_sha256(bytes(img_b)))
        for ik in ("image_sha256", "image_raw_sha256"):
            iv = row.get(ik)
            if isinstance(iv, str) and len(iv.strip()) >= 16:
                row_image_hashes.add(iv.strip().lower())

        return (
            row_case_ids,
            row_id_hashes,
            row_family_id_hashes,
            row_state_hashes,
            row_sq_hashes,
            row_text_fps,
            row_image_hashes,
        )

    def _add_row(self, row: Mapping[str, Any]) -> None:
        cids, idhs, famhs, sths, sqhs, tfps, imghs = self._collect_row_identities(row)
        self.case_ids.update(cids)
        self.id_hashes.update(idhs)
        self.family_id_hashes.update(famhs)
        self.state_hashes.update(sths)
        self.sq_hashes.update(sqhs)
        self.text_fps.update(tfps)
        self.image_hashes.update(imghs)

    def add_manifest(self, label: str, path: Path) -> int:
        p = Path(path).expanduser()
        if not p.is_file():
            raise FileNotFoundError(f"Blocked manifest {label!r} not found: {p}")
        src_id_hashes: set[str] = set()
        src_text_fps: set[str] = set()
        src_state_hashes: set[str] = set()
        src_sq_hashes: set[str] = set()
        src_image_hashes: set[str] = set()
        n = 0
        for row in _iter_records_any(p):
            n += 1
            cids, idhs, famhs, sths, sqhs, tfps, imghs = self._collect_row_identities(row)
            src_id_hashes.update(idhs)
            src_text_fps.update(tfps)
            src_state_hashes.update(sths)
            src_sq_hashes.update(sqhs)
            src_image_hashes.update(imghs)
            self.case_ids.update(cids)
            self.id_hashes.update(idhs)
            self.family_id_hashes.update(famhs)
            self.state_hashes.update(sths)
            self.sq_hashes.update(sqhs)
            self.text_fps.update(tfps)
            self.image_hashes.update(imghs)

        stats = {
            "rows": n,
            "id_hashes_added": len(src_id_hashes),
            "text_fps_added": len(src_text_fps),
            "state_hashes_added": len(src_state_hashes),
            "sq_hashes_added": len(src_sq_hashes),
            "image_hashes_added": len(src_image_hashes),
        }
        stats["total_identities_added"] = (
            stats["id_hashes_added"]
            + stats["text_fps_added"]
            + stats["state_hashes_added"]
            + stats["sq_hashes_added"]
            + stats["image_hashes_added"]
        )
        if n <= 0 or stats["total_identities_added"] <= 0:
            raise ValueError(
                f"Blocked manifest {label!r} ({p}) contributed 0 identities "
                f"(stats={stats}); failing closed."
            )
        self.source_counts[label] = n
        self.source_stats[label] = stats
        _LOGGER.info(
            "Firewall registry loaded source=%s rows=%d id_hashes=%d text_fps=%d state_hashes=%d sq_hashes=%d image_hashes=%d total=%d",
            label,
            stats["rows"],
            stats["id_hashes_added"],
            stats["text_fps_added"],
            stats["state_hashes_added"],
            stats["sq_hashes_added"],
            stats["image_hashes_added"],
            stats["total_identities_added"],
        )
        return n

    def add_eval_firewall_index(self, path: Path) -> dict[str, int]:
        p = Path(path).expanduser()
        if not p.is_file():
            raise FileNotFoundError(f"Eval firewall index not found: {p}")
        idx = EvalFirewallIndex.load(p)
        src_id_hashes = {_id_sha256(cid) for cid in idx.case_ids if str(cid).strip()}
        src_text_fps = {str(h) for h in idx.text_hashes if str(h).strip()}
        src_image_hashes = {str(h).lower() for h in idx.image_hashes if str(h).strip()}

        self.text_fps.update(src_text_fps)
        self.case_ids.update(idx.case_ids)
        self.id_hashes.update(src_id_hashes)
        self.image_hashes.update(src_image_hashes)

        label = f"eval_firewall:{p.name}"
        stats = {
            "rows": len(idx.text_hashes) + len(idx.case_ids),
            "id_hashes_added": len(src_id_hashes),
            "text_fps_added": len(src_text_fps),
            "state_hashes_added": 0,
            "sq_hashes_added": 0,
            "image_hashes_added": len(src_image_hashes),
        }
        stats["total_identities_added"] = (
            stats["id_hashes_added"] + stats["text_fps_added"] + stats["image_hashes_added"]
        )
        if stats["total_identities_added"] <= 0:
            raise ValueError(
                f"Eval firewall index {label!r} ({p}) contributed 0 identities "
                f"(stats={stats}); failing closed."
            )
        self.source_counts[label] = stats["rows"]
        self.source_stats[label] = stats
        _LOGGER.info(
            "Firewall registry loaded source=%s rows=%d id_hashes=%d text_fps=%d image_hashes=%d total=%d",
            label,
            stats["rows"],
            stats["id_hashes_added"],
            stats["text_fps_added"],
            stats["image_hashes_added"],
            stats["total_identities_added"],
        )
        return {
            "text_hashes": len(src_text_fps),
            "case_ids": len(idx.case_ids),
            "image_hashes": len(src_image_hashes),
        }


def resolve_default_registry_paths(
    bucket_root: Path | None = None,
) -> dict[str, Any]:
    """Locate default fleet exclusion registries (`eval_firewall_v1.json`, `fixed-1k`, `sealed_gate`)."""
    root_env = os.environ.get("TESTFORGE_BUCKET_ROOT", "").strip()
    root = Path(bucket_root or (root_env if root_env else "~/bucket")).expanduser()
    eval_fw = root / "eval_harness" / "eval_firewall_v1.json"
    fixed1k = root / "eval_harness" / "eval" / "fixed-1k.jsonl.gz"
    if not fixed1k.is_file():
        alt_fixed1k = Path("/home/ericlewis/herb_work/eval/fixed-1k.jsonl.gz")
        if alt_fixed1k.is_file():
            fixed1k = alt_fixed1k
    sealed_gate = root / "eval_harness" / "eval_invariance_gate_v1" / "sealed_gate.jsonl"
    return {
        "eval_firewall_path": eval_fw if eval_fw.is_file() else None,
        "fixed1k_path": fixed1k if fixed1k.is_file() else None,
        "sealed_gate_path": sealed_gate if sealed_gate.is_file() else None,
    }


def build_blocked_registry(
    *,
    fixed1k_path: Path | None = None,
    sealed_gate_path: Path | None = None,
    blocked_manifests: Sequence[Path] = (),
    eval_firewall_path: Path | None = None,
    expected_sources: Sequence[str] = (),
    allow_unprotected_no_firewall: bool = False,
) -> BlockedEvalRegistry:
    """Load all fail-closed blocked eval sets before processing any training row."""
    reg = BlockedEvalRegistry()
    if eval_firewall_path is not None:
        reg.add_eval_firewall_index(eval_firewall_path)
    if fixed1k_path is not None:
        reg.add_manifest("fixed1k", fixed1k_path)
    if sealed_gate_path is not None:
        reg.add_manifest("sealed_gate", sealed_gate_path)
    for mp in blocked_manifests:
        p = Path(mp)
        reg.add_manifest(f"blocked:{p.name}", p)
    if not reg.source_stats and not allow_unprotected_no_firewall:
        raise ValueError(
            "Fail-closed firewall requires at least one exclusion registry "
            "(--eval-firewall, --fixed1k, --sealed-gate, or --blocked-manifest). "
            "Pass --allow-unprotected-no-firewall only for isolated unprotected runs."
        )
    for label, st in reg.source_stats.items():
        if int(st.get("total_identities_added") or 0) <= 0:
            raise ValueError(f"Registry source {label!r} contributed 0 identities; failing closed.")
    for exp in expected_sources:
        exp_key = str(exp).strip()
        if not exp_key:
            continue
        matched = [
            k
            for k in reg.source_stats
            if k == exp_key or k == f"blocked:{exp_key}" or k == f"eval_firewall:{exp_key}"
        ]
        if not matched:
            raise ValueError(
                f"Expected firewall registry source {exp_key!r} was not loaded "
                f"(loaded={sorted(reg.source_stats.keys())})"
            )
        if all(int(reg.source_stats[m].get("total_identities_added") or 0) <= 0 for m in matched):
            raise ValueError(f"Expected firewall registry source {exp_key!r} contributed 0 identities")
    return reg


@dataclasses.dataclass
class CandidateTask:
    """Normalized sub-question candidate ready for firewall inspection and teacher KD."""

    record_uid: str
    row_id: str
    family_id: str
    source_family: str
    source: str
    source_checks: tuple[str, ...]
    workflow: str
    triplet_id: str
    state: Any
    qid: str
    kind: str
    instructions: Any
    criteria: Any
    gold_probs: dict[str, float]
    gold_label: str
    modality: str
    split: str
    license: str
    license_tier: str
    image_bytes: bytes | None
    infonce_caption: str | None
    global_row_idx: int
    source_file: str


def _extract_gold_map(
    raw_gold: Any,
    kind: str,
    canon_keys: Sequence[str],
) -> tuple[dict[str, float], str] | None:
    if isinstance(raw_gold, Mapping):
        if raw_gold.get("score_complete") is False or raw_gold.get("quarantined") is True:
            return None
        probs_raw = raw_gold.get("probabilities") or raw_gold.get("probs")
        if isinstance(probs_raw, Mapping):
            vec = []
            for k in canon_keys:
                v = probs_raw.get(k)
                if v is None:
                    v = 0.0
                if isinstance(v, bool):
                    return None
                fv = float(v)
                if not math.isfinite(fv) or fv < 0.0:
                    return None
                vec.append(fv)
            tot = sum(vec)
            if tot > 1e-12:
                norm = {k: round(v / tot, 8) for k, v in zip(canon_keys, vec)}
                best = max(canon_keys, key=lambda k: norm[k])
                return norm, best
        elif isinstance(probs_raw, Sequence) and not isinstance(probs_raw, (str, bytes)):
            if len(probs_raw) == len(canon_keys):
                vec = [float(x) for x in probs_raw]
                tot = sum(vec)
                if tot > 1e-12 and all(math.isfinite(v) and v >= 0.0 for v in vec):
                    norm = {k: round(v / tot, 8) for k, v in zip(canon_keys, vec)}
                    best = max(canon_keys, key=lambda k: norm[k])
                    return norm, best

        if kind == "noul" and raw_gold.get("noul") is not None:
            rn = raw_gold["noul"]
            p_true = 1.0 if rn is True else (0.0 if rn is False else float(rn))
            if math.isfinite(p_true) and 0.0 <= p_true <= 1.0:
                t_key = next((k for k in canon_keys if k.lower() in _NOUL_TRUE_ALIASES), canon_keys[-1])
                f_key = next((k for k in canon_keys if k.lower() in _NOUL_FALSE_ALIASES), canon_keys[0])
                norm = {f_key: 1.0 - p_true, t_key: p_true}
                best = t_key if p_true >= 0.5 else f_key
                return norm, best

        for lk in ("label", "choice", "score", "answer", "gold_key", "value"):
            lv = raw_gold.get(lk)
            if lv is not None:
                s = str(lv)
                if s in canon_keys:
                    norm = {k: (1.0 if k == s else 0.0) for k in canon_keys}
                    return norm, s
                low_map = {k.lower(): k for k in canon_keys}
                if s.lower() in low_map:
                    hit = low_map[s.lower()]
                    norm = {k: (1.0 if k == hit else 0.0) for k in canon_keys}
                    return norm, hit
                if s.isdigit() and 0 <= int(s) < len(canon_keys):
                    hit = canon_keys[int(s)]
                    norm = {k: (1.0 if k == hit else 0.0) for k in canon_keys}
                    return norm, hit
    elif isinstance(raw_gold, (str, int, float, bool)):
        s = str(raw_gold)
        if kind == "noul":
            sl = s.strip().lower()
            if sl in _NOUL_TRUE_ALIASES:
                t_key = next((k for k in canon_keys if k.lower() in _NOUL_TRUE_ALIASES), canon_keys[-1])
                f_key = next((k for k in canon_keys if k.lower() in _NOUL_FALSE_ALIASES), canon_keys[0])
                return {f_key: 0.0, t_key: 1.0}, t_key
            if sl in _NOUL_FALSE_ALIASES:
                t_key = next((k for k in canon_keys if k.lower() in _NOUL_TRUE_ALIASES), canon_keys[-1])
                f_key = next((k for k in canon_keys if k.lower() in _NOUL_FALSE_ALIASES), canon_keys[0])
                return {f_key: 1.0, t_key: 0.0}, f_key
        if s in canon_keys:
            return {k: (1.0 if k == s else 0.0) for k in canon_keys}, s
    return None


def _normalize_criteria(kind: str, raw_criteria: Any) -> tuple[Any, list[str]] | None:
    if kind == "noul":
        if isinstance(raw_criteria, Mapping) and raw_criteria:
            low_map = {str(k).lower(): str(k) for k in raw_criteria.keys()}
            if "false" in low_map and "true" in low_map:
                keys = [low_map["false"], low_map["true"]]
                crit = {k: str(raw_criteria[k] or "") for k in keys}
                return crit, keys
            if "no" in low_map and "yes" in low_map:
                keys = [low_map["no"], low_map["yes"]]
                crit = {k: str(raw_criteria[k] or "") for k in keys}
                return crit, keys
        crit = {
            "false": "False — unsupported / condition does not hold",
            "true": "True — supported / condition holds",
        }
        return crit, ["false", "true"]

    if isinstance(raw_criteria, Mapping):
        keys = [str(k) for k in raw_criteria.keys()]
        if len(keys) < 2 or len(keys) > len(OPTION_ALPHABET):
            return None
        crit = {str(k): str(raw_criteria[k] if raw_criteria[k] is not None else k) for k in raw_criteria.keys()}
        return crit, keys
    if isinstance(raw_criteria, Sequence) and not isinstance(raw_criteria, (str, bytes)):
        items = [str(x) for x in raw_criteria]
        if len(items) < 2 or len(items) > len(OPTION_ALPHABET):
            return None
        keys = [str(i) for i in range(len(items))]
        return items, keys
    return None


def normalize_source_row(
    row: Mapping[str, Any],
    *,
    global_row_idx: int,
    source_file: str,
    default_split: str = "train",
    config_fingerprint: str = "",
) -> list[CandidateTask]:
    """Normalize a Tern/stage_decision_v1 OR flat VQA row into `CandidateTask` items."""
    row_id = str(row.get("id") or row.get("uid") or row.get("example_id") or row.get("case_id") or f"row_{global_row_idx}")
    family_id = str(row.get("family_id") or "")
    source_family = str(row.get("source_family") or row.get("benchmark") or row.get("source") or row.get("workflow") or "unknown")
    source_checks = tuple(
        str(row[k]).strip()
        for k in ("source_path", "source_repo", "source", "source_family")
        if row.get(k) is not None and str(row[k]).strip()
    ) or (source_family,)
    source = source_checks[0]
    workflow = str(row.get("workflow") or row.get("bucket") or source_family)
    triplet_id = str(row.get("triplet_id") or "")
    split = str(row.get("split") or default_split)
    lic = str(row.get("license") or "")
    lic_tier = str(row.get("license_tier") or (classify_license_tier(lic) if lic else ""))

    raw_img = row.get("image_bytes")
    img_bytes = bytes(raw_img) if isinstance(raw_img, (bytes, bytearray)) and len(raw_img) > 0 else None
    modality = "vision" if img_bytes is not None else str(row.get("modality") or "text").lower()
    infonce_cap = str(row["infonce_caption"]) if isinstance(row.get("infonce_caption"), str) and row.get("infonce_caption") else None

    state = _maybe_json(row.get("state"))
    tasks: list[CandidateTask] = []

    qs = _maybe_json(row.get("questions"))
    gs = _maybe_json(row.get("gold"))
    if isinstance(qs, Mapping) and isinstance(gs, Mapping):
        for qid, qspec in qs.items():
            if not isinstance(qspec, Mapping):
                continue
            kind = str(qspec.get("type") or qspec.get("kind") or "choice").strip().lower()
            if kind == "verify":
                kind = "noul"
            if kind not in KIND_TO_TYPE_ID:
                continue
            norm_crit = _normalize_criteria(kind, qspec.get("criteria") if qspec.get("criteria") is not None else qspec.get("options"))
            if norm_crit is None:
                continue
            crit_obj, canon_keys = norm_crit
            gold_res = _extract_gold_map(gs.get(qid), kind, canon_keys)
            if gold_res is None:
                continue
            gold_probs, gold_label = gold_res
            raw_instr = qspec.get("instructions")
            if raw_instr is None:
                raw_instr = qspec.get("prompt")
            if raw_instr is None:
                raw_instr = qspec.get("question")
            if raw_instr is None:
                raw_instr = str(qid)
            tasks.append(
                CandidateTask(
                    record_uid=build_task_record_uid(
                        source_file,
                        global_row_idx,
                        str(qid),
                        config_fingerprint=config_fingerprint,
                    ),
                    row_id=row_id,
                    family_id=family_id,
                    source_family=source_family,
                    source=source,
                    source_checks=source_checks,
                    workflow=workflow,
                    triplet_id=triplet_id,
                    state=state,
                    qid=str(qid),
                    kind=kind,
                    instructions=raw_instr,
                    criteria=crit_obj,
                    gold_probs=gold_probs,
                    gold_label=gold_label,
                    modality=modality,
                    split=split,
                    license=lic,
                    license_tier=lic_tier,
                    image_bytes=img_bytes,
                    infonce_caption=infonce_cap,
                    global_row_idx=global_row_idx,
                    source_file=source_file,
                )
            )
        return tasks

    # Flat VQA / broad-pack fallback (`question`, `options_json`/`options`, `gold_key`, `question_type`)
    q_text = row.get("question") or row.get("instructions")
    if q_text is None:
        return []
    kind = str(row.get("question_type") or row.get("task_type") or row.get("kind") or "choice").strip().lower()
    if kind == "verify":
        kind = "noul"
    if kind not in KIND_TO_TYPE_ID:
        return []
    raw_opts = _maybe_json(row.get("options_json"))
    if raw_opts is None:
        raw_opts = _maybe_json(row.get("options") or row.get("criteria"))
    norm_crit = _normalize_criteria(kind, raw_opts)
    if norm_crit is None:
        return []
    crit_obj, canon_keys = norm_crit
    raw_g = row.get("gold_key") if row.get("gold_key") is not None else _maybe_json(row.get("gold"))
    gold_res = _extract_gold_map(raw_g, kind, canon_keys)
    if gold_res is None:
        return []
    gold_probs, gold_label = gold_res
    tasks.append(
        CandidateTask(
            record_uid=build_task_record_uid(
                source_file,
                global_row_idx,
                "q0",
                config_fingerprint=config_fingerprint,
            ),
            row_id=row_id,
            family_id=family_id,
            source_family=source_family,
            source=source,
            source_checks=source_checks,
            workflow=workflow,
            triplet_id=triplet_id,
            state=state,
            qid="q0",
            kind=kind,
            instructions=q_text,
            criteria=crit_obj,
            gold_probs=gold_probs,
            gold_label=gold_label,
            modality=modality,
            split=split,
            license=lic,
            license_tier=lic_tier,
            image_bytes=img_bytes,
            infonce_caption=infonce_cap,
            global_row_idx=global_row_idx,
            source_file=source_file,
        )
    )
    return tasks


def check_candidate_firewall(
    task: CandidateTask,
    *,
    registry: BlockedEvalRegistry,
    holdout_indices: set[int],
    required_license_tier: str | None = None,
) -> tuple[bool, str]:
    """Fail-closed zero-leakage check executed BEFORE any teacher HTTP call."""
    if task.global_row_idx in holdout_indices:
        return False, "seed9115_holdout"

    for src_val in task.source_checks:
        ok_src, src_reason = check_source_path_and_split(src_val, split=task.split)
        if not ok_src:
            return False, f"forbidden_source_split:{src_reason}"

    if required_license_tier:
        allowed = (
            ("commercial_clean",)
            if required_license_tier == "commercial_clean"
            else ("commercial_clean", "research_kd")
        )
        tier = task.license_tier or classify_license_tier(task.license)
        if tier not in allowed:
            return False, f"license_tier_violation:{tier}"

    q_str = _canonical_json_str(task.instructions)
    if task.modality == "vision" or task.image_bytes is not None:
        ok_ph, hits = check_natural_phrasing(q_str)
        if not ok_ph:
            return False, f"brittle_placeholder_phrasing:{hits}"

    for raw_id in (task.row_id, task.family_id):
        s = str(raw_id or "").strip()
        if not s:
            continue
        if s in registry.case_ids or _id_sha256(s) in registry.id_hashes:
            return False, "blocked_id_or_family_match"
        if ":" in s:
            base_s = s.rsplit(":", 1)[0]
            if base_s and (base_s in registry.case_ids or _id_sha256(base_s) in registry.id_hashes):
                return False, "blocked_id_or_family_match"

    if task.family_id and _id_sha256(task.family_id) in registry.family_id_hashes:
        return False, "blocked_family_id_match"

    parsed_state = _maybe_json(task.state)
    parsed_instr = _maybe_json(task.instructions)
    st_canon = _canonical_json_str(task.state)
    if len(st_canon) >= 16 and _canonical_norm_sha256(task.state) in registry.state_hashes:
        return False, "blocked_canonical_state_match"

    if _sq_sha256(task.state, task.instructions) in registry.sq_hashes:
        return False, "blocked_canonical_sq_match"

    # Match eval_firewall.py's exact extractor (default sorted JSON) AND compact JSON serialization
    fw_row_probe = {
        "state": parsed_state,
        "question": q_str if not isinstance(parsed_instr, Mapping) else None,
        "questions": {task.qid: {"instructions": parsed_instr}},
    }
    fw_hashes, _ = extract_eval_firewall_fingerprints(fw_row_probe)
    for fp in fw_hashes:
        if fp in registry.text_fps:
            return False, "blocked_eval_firewall_text_fp"

    for txt in (
        parsed_state,
        st_canon,
        parsed_instr,
        q_str,
        f"{normalize_text_for_hash(parsed_state)} || {normalize_text_for_hash(parsed_instr)}",
        f"{st_canon.lower()} || {q_str.lower()}",
    ):
        fp = text_fingerprint(txt)
        if fp and fp in registry.text_fps:
            return False, "blocked_eval_firewall_text_fp"

    if task.image_bytes is not None:
        ih = bytes_sha256(task.image_bytes)
        if ih in registry.image_hashes:
            return False, "blocked_image_hash_match"

    return True, "ok"


def question_option_mapping(kind: str, criteria: Any) -> list[tuple[str, str, str]]:
    """Map canonical options (`choice`, `noul`, `score`) onto single-token letters `A..Z`."""
    if kind == "noul" and isinstance(criteria, Mapping):
        low_map = {str(k).lower(): str(k) for k in criteria.keys()}
        t_key = low_map.get("true", low_map.get("yes", "true"))
        f_key = low_map.get("false", low_map.get("no", "false"))
        t_desc = str(criteria.get(t_key, "True — supported / condition holds"))
        f_desc = str(criteria.get(f_key, "False — unsupported / condition does not hold"))
        return [("A", t_key, f"TRUE: {t_desc}"), ("B", f_key, f"FALSE: {f_desc}")]

    if isinstance(criteria, Mapping):
        keys = [str(k) for k in criteria.keys()]
        if len(keys) > len(OPTION_ALPHABET):
            raise ValueError(f"Criteria length {len(keys)} exceeds {len(OPTION_ALPHABET)} letters")
        out: list[tuple[str, str, str]] = []
        for idx, k in enumerate(keys):
            desc = str(criteria[k] if criteria[k] is not None else k).strip() or str(k)
            if kind == "score" and str(k) not in desc:
                desc = f"Score {k}: {desc}"
            out.append((OPTION_ALPHABET[idx], k, desc))
        return out

    if isinstance(criteria, Sequence) and not isinstance(criteria, (str, bytes)):
        if len(criteria) > len(OPTION_ALPHABET):
            raise ValueError(f"Criteria length {len(criteria)} exceeds {len(OPTION_ALPHABET)} letters")
        out = []
        for idx, desc in enumerate(criteria):
            d = str(desc or idx).strip()
            if kind == "score" and str(idx) not in d:
                d = f"Score {idx}: {d}"
            out.append((OPTION_ALPHABET[idx], str(idx), d))
        return out

    raise ValueError(f"Unsupported criteria for {kind!r}: {type(criteria).__name__}")


def _format_context_for_prompt(state: Any, *, has_image: bool) -> str:
    parsed = _maybe_json(state)
    if parsed is None or parsed == "" or parsed == {}:
        return ""
    if isinstance(parsed, Mapping):
        cleaned = dict(parsed)
        if has_image and cleaned.get("image") == "<image>":
            cleaned.pop("image", None)
        if not cleaned:
            return ""
        return json.dumps(cleaned, ensure_ascii=False, separators=(",", ":"))
    return str(parsed).strip()


def build_kd_messages(
    task: CandidateTask,
    option_items: Sequence[tuple[str, str, str]],
    *,
    cot_mode: bool,
) -> list[dict[str, Any]]:
    """Construct OpenAI chat messages for `1tok_logprob` or `brief_cot` (+ optional VQA image)."""
    letters = ", ".join(letter for letter, _, _ in option_items)
    has_img = task.image_bytes is not None
    if cot_mode:
        role_desc = "visual reasoning evaluator" if has_img else "precise reasoning evaluator"
        sys_msg = (
            f"You are a {role_desc}. Solve the problem concisely in 2-5 short lines, "
            f"then end on a new line with exactly `FINAL: <LETTER>` choosing one of [{letters}]."
        )
    else:
        if has_img:
            sys_msg = (
                "You are a visual decision evaluator. Inspect the image and reply with ONLY the single "
                f"capital option letter from [{letters}] with no punctuation or explanation."
            )
        else:
            sys_msg = (
                "You are a precise decision evaluator. Reply with ONLY the single capital option letter "
                f"from [{letters}] with no punctuation or explanation."
            )

    q_inst = _canonical_json_str(task.instructions)
    opts_block = "\n".join(f"{letter}) {desc}" for letter, _, desc in option_items)
    ctx_str = _format_context_for_prompt(task.state, has_image=has_img)
    suffix = (
        f"Question:\n{q_inst}\n\nOptions:\n{opts_block}\n\nShow concise steps, then `FINAL: <LETTER>`."
        if cot_mode
        else f"Question:\n{q_inst}\n\nOptions:\n{opts_block}\n\nAnswer:"
    )
    text_prompt = f"Context:\n{ctx_str}\n\n{suffix}" if ctx_str else suffix

    if has_img and task.image_bytes is not None:
        mime = _detect_mime(task.image_bytes)
        b64 = base64.b64encode(task.image_bytes).decode("ascii")
        user_content: Any = [
            {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{b64}"}},
            {"type": "text", "text": text_prompt},
        ]
    else:
        user_content = text_prompt

    return [
        {"role": "system", "content": sys_msg},
        {"role": "user", "content": user_content},
    ]


def _logsumexp(xs: Sequence[float]) -> float:
    m = max(xs)
    return m + math.log(sum(math.exp(x - m) for x in xs))


def _has_reasoning_leak(msg: Mapping[str, Any], raw_content: str) -> bool:
    if msg.get("reasoning_content"):
        return True
    low = raw_content.lower()
    return "<think>" in low or "</think>" in low


def _extract_top_logprobs_dist(
    top_list: Sequence[Mapping[str, Any]],
    option_items: Sequence[tuple[str, str, str]],
    *,
    floor_logprob: float = -30.0,
) -> tuple[dict[str, float], dict[str, float], float, str]:
    valid_letters = {letter for letter, _, _ in option_items}
    by_letter: dict[str, list[float]] = collections.defaultdict(list)
    raw_mass = 0.0
    for cand in top_list:
        tok_norm = str(cand.get("token") or "").strip()
        if tok_norm in valid_letters:
            lp = float(cand.get("logprob", floor_logprob))
            by_letter[tok_norm].append(lp)
            raw_mass += math.exp(lp)

    letter_lps = {
        letter: (_logsumexp(by_letter[letter]) if letter in by_letter else floor_logprob)
        for letter, _, _ in option_items
    }
    lse = _logsumexp(list(letter_lps.values()))
    probs_by_letter = {letter: math.exp(lp - lse) for letter, lp in letter_lps.items()}
    probs_canon = {canon: probs_by_letter[letter] for letter, canon, _ in option_items}
    logits_canon = {canon: round(letter_lps[letter], 6) for letter, canon, _ in option_items}
    best_canon = max(probs_canon, key=lambda k: probs_canon[k])
    return probs_canon, logits_canon, min(1.0, raw_mass), best_canon


def extract_1tok_logprob_kd(
    resp: Mapping[str, Any],
    option_items: Sequence[tuple[str, str, str]],
    *,
    min_valid_mass: float = 0.95,
    floor_logprob: float = -30.0,
) -> dict[str, Any]:
    """Validate and extract normalized `teacher_probs` from a `1-tok logprob` response."""
    choice_obj = (resp.get("choices") or [{}])[0]
    msg = choice_obj.get("message") or {}
    raw_content = str(msg.get("content") or "")
    if _has_reasoning_leak(msg, raw_content):
        return {"ok": False, "reason": "reasoning_leak"}

    lp_content = (choice_obj.get("logprobs") or {}).get("content") or []
    if not lp_content:
        return {"ok": False, "reason": "missing_logprobs"}

    top_list = lp_content[0].get("top_logprobs") or []
    for step in lp_content[:3]:
        if str(step.get("token") or "").strip():
            top_list = step.get("top_logprobs") or top_list
            break

    probs_canon, logits_canon, valid_mass, best_canon = _extract_top_logprobs_dist(
        top_list, option_items, floor_logprob=floor_logprob
    )
    if valid_mass < min_valid_mass:
        return {"ok": False, "reason": "low_valid_mass", "valid_mass": round(valid_mass, 6)}

    return {
        "ok": True,
        "probs_by_canonical": probs_canon,
        "logits_by_canonical": logits_canon,
        "best_canonical": best_canon,
        "valid_mass": round(valid_mass, 6),
        "cot_trace": "",
    }


def parse_strict_cot_response(
    resp: Mapping[str, Any],
    option_items: Sequence[tuple[str, str, str]],
    *,
    min_cot_logprob_mass: float = 0.80,
    cot_label_smoothing: float = 0.0,
    floor_logprob: float = -30.0,
) -> dict[str, Any]:
    """Strictly parse `FINAL: <LETTER>` from `brief_cot` and emit soft/hard target + CoT trace."""
    choice_obj = (resp.get("choices") or [{}])[0]
    msg = choice_obj.get("message") or {}
    raw_content = str(msg.get("content") or "")
    if _has_reasoning_leak(msg, raw_content):
        return {"ok": False, "reason": "reasoning_leak"}

    valid_letters = {letter for letter, _, _ in option_items}
    s = raw_content.strip()
    if not s:
        return {"ok": False, "reason": "cot_parse_failed"}

    picked: str | None = None
    cot_trace = ""
    matches = list(_FINAL_LINE_RE.finditer(s))
    if matches:
        last_m = matches[-1]
        cand = last_m.group(1).upper()
        if cand in valid_letters:
            picked = cand
            cot_trace = s[: last_m.start()].strip()
    elif len(s) == 1 and s.upper() in valid_letters:
        picked = s.upper()
        cot_trace = ""

    if picked is None:
        return {"ok": False, "reason": "cot_parse_failed"}

    best_canon = next(canon for letter, canon, _ in option_items if letter == picked)

    # Attempt soft probability extraction from the final-letter token's top_logprobs if present
    lp_content = (choice_obj.get("logprobs") or {}).get("content") or []
    if lp_content:
        for step in reversed(lp_content):
            tok_s = str(step.get("token") or "").strip().upper()
            if tok_s == picked:
                top_list = step.get("top_logprobs") or []
                if top_list:
                    probs_canon, logits_canon, valid_mass, lp_best = _extract_top_logprobs_dist(
                        top_list, option_items, floor_logprob=floor_logprob
                    )
                    if valid_mass >= min_cot_logprob_mass and lp_best == best_canon:
                        return {
                            "ok": True,
                            "probs_by_canonical": probs_canon,
                            "logits_by_canonical": logits_canon,
                            "best_canonical": best_canon,
                            "valid_mass": round(valid_mass, 6),
                            "cot_trace": cot_trace,
                        }
                break

    # Fallback: crisp hard (or label-smoothed) target aligned to canonical options
    k = len(option_items)
    eps = max(0.0, min(0.2, float(cot_label_smoothing)))
    hi = 1.0 - eps
    lo = eps / max(1, k - 1) if k > 1 else 0.0
    probs_canon = {canon: (hi if canon == best_canon else lo) for _, canon, _ in option_items}
    return {
        "ok": True,
        "probs_by_canonical": probs_canon,
        "logits_by_canonical": None,
        "best_canonical": best_canon,
        "valid_mass": 1.0,
        "cot_trace": cot_trace,
    }


def resolve_kd_mode(
    task: CandidateTask,
    *,
    requested_mode: str = "auto",
    cot_min_options: int = 8,
    cot_keywords: Sequence[str] = DEFAULT_COT_FAMILY_KEYWORDS,
    cot_for_vision: bool = False,
) -> str:
    """Choose `1tok_logprob` vs `brief_cot` for a single candidate task."""
    if requested_mode in ("1tok_logprob", "brief_cot"):
        return requested_mode
    if task.modality == "vision" and not cot_for_vision:
        return "1tok_logprob"
    if task.kind == "choice" and len(task.gold_probs) >= int(cot_min_options):
        return "brief_cot"
    hay = f"{task.source_family} {task.source} {task.workflow}".lower()
    if any(kw in hay for kw in cot_keywords):
        return "brief_cot"
    return "1tok_logprob"


def _canonical_row_dict(task: CandidateTask, kd_res: Mapping[str, Any], kd_mode: str, target_models: str) -> dict[str, Any]:
    state_str = _canonical_json_str(task.state)
    q_obj = {
        task.qid: {
            "type": task.kind,
            "instructions": task.instructions,
            "criteria": task.criteria,
        }
    }
    g_obj = {
        task.qid: {
            "type": task.kind,
            "probabilities": task.gold_probs,
            "label": task.gold_label,
        }
    }
    tp_obj = {task.qid: kd_res["probs_by_canonical"]}
    tl_obj = {task.qid: kd_res["logits_by_canonical"]} if kd_res.get("logits_by_canonical") else None
    agrees = str(kd_res["best_canonical"]) == str(task.gold_label)
    img_sha = bytes_sha256(task.image_bytes) if task.image_bytes is not None else None

    return {
        "id": f"{task.row_id}:{task.qid}" if task.qid != "q0" else task.row_id,
        "source_family": task.source_family,
        "source": task.source,
        "workflow": task.workflow,
        "triplet_id": task.triplet_id,
        "state": state_str,
        "questions": json.dumps(q_obj, ensure_ascii=False),
        "gold": json.dumps(g_obj, ensure_ascii=False),
        "teacher_probs": json.dumps(tp_obj, ensure_ascii=False),
        "teacher_logits": json.dumps(tl_obj, ensure_ascii=False) if tl_obj is not None else None,
        "target_models": target_models,
        "modality": task.modality,
        "split": task.split,
        "license": task.license,
        "license_tier": task.license_tier,
        "kd_mode": kd_mode,
        "teacher_model": DEFAULT_TEACHER_NAME,
        "valid_mass": float(kd_res["valid_mass"]),
        "cot_trace": str(kd_res.get("cot_trace") or ""),
        "teacher_agrees_with_gold": bool(agrees),
        "question_type": task.kind,
        "num_options": int(len(task.gold_probs)),
        "image_bytes": task.image_bytes,
        "image_sha256": img_sha,
        "infonce_caption": task.infonce_caption,
    }


def write_parquet_atomic(
    rows: Iterable[Mapping[str, Any]],
    out_path: Path,
    *,
    batch_size: int = 512,
) -> str:
    """Stream KD rows into Parquet atomically (`tmp` -> `os.replace`) and return SHA-256 hex digest."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_name(f".{out_path.name}.tmp.{os.getpid()}")
    bs = max(1, int(batch_size))
    wrote_any = False
    try:
        with pq.ParquetWriter(tmp_path, QWEN4_KD_PARQUET_SCHEMA, compression="zstd") as writer:
            buf: list[Mapping[str, Any]] = []
            for r in rows:
                buf.append(r)
                if len(buf) >= bs:
                    cols = {field.name: [row.get(field.name) for row in buf] for field in QWEN4_KD_PARQUET_SCHEMA}
                    writer.write_table(pa.table(cols, schema=QWEN4_KD_PARQUET_SCHEMA))
                    wrote_any = True
                    buf.clear()
            if buf or not wrote_any:
                cols = {field.name: [row.get(field.name) for row in buf] for field in QWEN4_KD_PARQUET_SCHEMA}
                writer.write_table(pa.table(cols, schema=QWEN4_KD_PARQUET_SCHEMA))
        os.replace(tmp_path, out_path)
    finally:
        if tmp_path.exists():
            tmp_path.unlink()
    return file_sha256(out_path)


def _fsync_dir_best_effort(dir_path: Path) -> None:
    try:
        fd = os.open(str(dir_path), os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
    except OSError:
        pass


def _atomic_write_bytes(target_path: Path, data: bytes) -> None:
    """Crash-safe atomic replacement (`tmp` -> `flush` + `os.fsync` -> `os.replace` -> dir fsync)."""
    target_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target_path.with_name(f".{target_path.name}.repair.{os.getpid()}.{threading.get_ident()}")
    try:
        with tmp_path.open("wb") as fh:
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, target_path)
        _fsync_dir_best_effort(target_path.parent)
    finally:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass


def _load_checkpoint(ckpt_path: Path) -> tuple[dict[str, dict[str, Any]], set[str]]:
    """Load checkpoint JSONL, atomically repair unterminated trailing writes, and skip `http_error:*`."""
    done: dict[str, dict[str, Any]] = {}
    if not ckpt_path.is_file():
        return done, set()

    raw_bytes = ckpt_path.read_bytes()
    if not raw_bytes:
        return done, set()

    if not raw_bytes.endswith(b"\n"):
        last_nl = raw_bytes.rfind(b"\n")
        tail = raw_bytes[last_nl + 1 :]
        if tail.strip():
            try:
                tail_obj = json.loads(tail.decode("utf-8"))
                if not isinstance(tail_obj, Mapping):
                    raise ValueError("Trailing checkpoint line is not a JSON object")
                repaired_bytes = raw_bytes + b"\n"
            except (UnicodeDecodeError, json.JSONDecodeError, ValueError):
                repaired_bytes = raw_bytes[: last_nl + 1] if last_nl >= 0 else b""
        else:
            repaired_bytes = raw_bytes[: last_nl + 1] if last_nl >= 0 else b""
        _atomic_write_bytes(ckpt_path, repaired_bytes)
        raw_bytes = repaired_bytes

    for line in raw_bytes.decode("utf-8").splitlines():
        if not line.strip():
            continue
        obj = json.loads(line)
        if not isinstance(obj, Mapping):
            raise ValueError("Checkpoint line must be a JSON object")
        uid = str(obj.get("record_uid") or "")
        if uid:
            done[uid] = dict(obj)

    completed_uids = {
        uid
        for uid, rec in done.items()
        if not str(rec.get("reason") or "").startswith("http_error:")
    }
    return done, completed_uids


def _count_rows_in_file(path: Path) -> int:
    if path.name.lower().endswith(".parquet"):
        return int(pq.ParquetFile(path).metadata.num_rows)
    return sum(1 for _ in _iter_records_any(path))


def collect_firewall_cleared_tasks(
    input_paths: Sequence[Path],
    *,
    registry: BlockedEvalRegistry,
    exclude_seed9115: bool | None = None,
    seed9115_holdout_n: int = 300,
    required_license_tier: str | None = None,
    max_tasks: int = 0,
    max_per_input: int = 0,
    only_kinds: frozenset[str] = frozenset(),
    min_options: int = 0,
    source_filter_keywords: Sequence[str] = (),
    seed: int = 20261204,
    config_fingerprint: str = "",
) -> tuple[list[CandidateTask], dict[str, int]]:
    """Stream inputs, enforce fail-closed firewall BEFORE any teacher call, and return cleared tasks."""
    cleared: list[CandidateTask] = []
    fw_stats: dict[str, int] = collections.Counter()

    for raw_p in input_paths:
        p = Path(raw_p).expanduser()
        validate_input_source_path(p)
        if not p.is_file():
            raise FileNotFoundError(f"Input file not found: {p}")

        use_9115 = is_protected_seed9115_path(p) if exclude_seed9115 is None else bool(exclude_seed9115)
        holdout_idx: set[int] = set()
        if use_9115:
            total_rows = _count_rows_in_file(p)
            holdout_idx = compute_seed9115_holdout_indices(total_rows, holdout_n=seed9115_holdout_n, seed=9115)

        file_candidates: list[CandidateTask] = []
        file_raw_rows = 0
        for idx, raw_row in enumerate(_iter_records_any(p)):
            file_raw_rows += 1
            tasks = normalize_source_row(
                raw_row,
                global_row_idx=idx,
                source_file=str(p),
                config_fingerprint=config_fingerprint,
            )
            for task in tasks:
                fw_stats["scanned_subquestions"] += 1
                if only_kinds and task.kind not in only_kinds:
                    fw_stats["filtered_kind"] += 1
                    continue
                if min_options > 0 and len(task.gold_probs) < min_options:
                    fw_stats["filtered_min_options"] += 1
                    continue
                if source_filter_keywords:
                    hay = f"{task.source_family} {task.source} {task.workflow}".lower()
                    if not any(kw.lower() in hay for kw in source_filter_keywords):
                        fw_stats["filtered_source_keyword"] += 1
                        continue
                ok, reason = check_candidate_firewall(
                    task,
                    registry=registry,
                    holdout_indices=holdout_idx,
                    required_license_tier=required_license_tier,
                )
                if not ok:
                    key = reason.split(":", 1)[0]
                    fw_stats[f"blocked_{key}"] += 1
                    continue
                fw_stats["firewall_cleared"] += 1
                file_candidates.append(task)

        if file_raw_rows == 0:
            raise ValueError(f"Input task file {p!s} contains 0 rows; failing closed.")

        if max_per_input > 0 and len(file_candidates) > max_per_input:
            random.Random(seed).shuffle(file_candidates)
            file_candidates = file_candidates[:max_per_input]
        cleared.extend(file_candidates)

    if max_tasks > 0 and len(cleared) > max_tasks:
        random.Random(seed).shuffle(cleared)
        cleared = cleared[:max_tasks]
    if not cleared:
        raise ValueError(
            f"No firewall-cleared tasks found across {len(input_paths)} input(s) "
            f"(stats={dict(fw_stats)}); failing closed before teacher calls."
        )
    return cleared, dict(fw_stats)


class _EndpointBalancer:
    """Thread-safe least-in-flight load balancer with single-retry failover across teacher URLs."""

    def __init__(self, urls: Sequence[str]) -> None:
        cleaned = [str(u).strip().rstrip("/") for u in urls if str(u).strip()]
        if not cleaned:
            cleaned = ["http://127.0.0.1:8096"]
        self.urls: list[str] = cleaned
        self._lock = threading.Lock()
        self._rr_cursor = 0
        self._in_flight: dict[str, int] = {u: 0 for u in self.urls}
        self._requests: dict[str, int] = {u: 0 for u in self.urls}
        self._errors: dict[str, int] = {u: 0 for u in self.urls}
        self._lat_ms_sum: dict[str, float] = {u: 0.0 for u in self.urls}

    def acquire(self, *, exclude: set[str] | None = None) -> str:
        with self._lock:
            candidates = [u for u in self.urls if not exclude or u not in exclude]
            if not candidates:
                candidates = list(self.urls)
            n = len(self.urls)
            ordered = [
                self.urls[(self._rr_cursor + i) % n]
                for i in range(n)
                if self.urls[(self._rr_cursor + i) % n] in candidates
            ]
            best = min(ordered, key=lambda u: (self._in_flight[u], self._errors[u]))
            self._rr_cursor = (self.urls.index(best) + 1) % n
            self._in_flight[best] += 1
            self._requests[best] += 1
            return best

    def release(self, url: str, *, ok: bool, latency_ms: float = 0.0) -> None:
        with self._lock:
            self._in_flight[url] = max(0, self._in_flight[url] - 1)
            if ok:
                self._lat_ms_sum[url] += float(latency_ms)
            else:
                self._errors[url] += 1

    def stats(self) -> dict[str, dict[str, Any]]:
        with self._lock:
            out: dict[str, dict[str, Any]] = {}
            for u in self.urls:
                req = self._requests[u]
                err = self._errors[u]
                ok = max(0, req - err)
                out[u] = {
                    "requests": req,
                    "errors": err,
                    "ok": ok,
                    "mean_wall_ms": round(self._lat_ms_sum[u] / ok, 2) if ok > 0 else 0.0,
                }
            return out


def parse_server_urls(base_url: str, server_urls: str | Sequence[str] | None = None) -> list[str]:
    """Resolve explicit `--server-urls` / `--base-urls` or fall back to `--base-url`."""
    raw_items: list[str] = []
    if isinstance(server_urls, str):
        raw_items.extend(x.strip() for x in server_urls.split(",") if x.strip())
    elif server_urls:
        for item in server_urls:
            raw_items.extend(x.strip() for x in str(item).split(",") if x.strip())
    if not raw_items and base_url:
        raw_items.extend(x.strip() for x in str(base_url).split(",") if x.strip())
    seen: set[str] = set()
    out: list[str] = []
    for u in raw_items:
        norm = u.rstrip("/")
        if norm and norm not in seen:
            seen.add(norm)
            out.append(norm)
    return out or ["http://127.0.0.1:8096"]


def run_kd_factory(
    *,
    tasks: Sequence[CandidateTask],
    out_parquet: Path,
    base_url: str = "http://127.0.0.1:8096",
    server_urls: Sequence[str] | str | None = None,
    model_name: str = "qwen4",
    mode: str = "auto",
    min_valid_mass: float = 0.95,
    cot_max_tokens: int = 384,
    cot_min_options: int = 8,
    cot_label_smoothing: float = 0.0,
    cot_for_vision: bool = False,
    target_models: str = "herb-150m,eg2-omni-vqa",
    checkpoint_jsonl: Path | None = None,
    manifest_json: Path | None = None,
    flush_every: int = 50,
    workers: int = 1,
    firewall_stats: Mapping[str, int] | None = None,
    registry_counts: Mapping[str, int] | None = None,
    registry_stats: Mapping[str, Mapping[str, int]] | None = None,
    post_fn: PostChatFn = post_chat_completion,
) -> dict[str, Any]:
    """Execute resume-safe KD label generation over firewall-cleared tasks."""
    if not tasks:
        raise ValueError("Refusing to run KD factory with 0 cleared tasks; failing closed.")
    out_parquet = Path(out_parquet).expanduser()
    ckpt_path = Path(checkpoint_jsonl).expanduser() if checkpoint_jsonl else out_parquet.with_suffix(".ckpt.jsonl")
    man_path = Path(manifest_json).expanduser() if manifest_json else out_parquet.with_suffix(".manifest.json")
    sha_path = out_parquet.with_suffix(out_parquet.suffix + ".sha256")

    cfg_fp = compute_generation_config_fingerprint(
        mode=mode,
        model_name=model_name,
        min_valid_mass=min_valid_mass,
        cot_max_tokens=cot_max_tokens,
        cot_min_options=cot_min_options,
        cot_label_smoothing=cot_label_smoothing,
        cot_for_vision=cot_for_vision,
    )

    def _effective_uid(task: CandidateTask) -> str:
        return task.record_uid if task.record_uid.endswith(f":{cfg_fp}") else f"{task.record_uid}:{cfg_fp}"

    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    ckpt_map, completed_uids = _load_checkpoint(ckpt_path)
    resumed_count = sum(1 for t in tasks if _effective_uid(t) in completed_uids)

    pending_tasks = [t for t in tasks if _effective_uid(t) not in completed_uids]
    gen_stats: dict[str, int] = collections.Counter()
    gen_stats["total_cleared_tasks"] = len(tasks)
    gen_stats["resumed_from_checkpoint"] = resumed_count
    gen_stats["retried_http_errors"] = sum(
        1
        for t in tasks
        if _effective_uid(t) in ckpt_map and _effective_uid(t) not in completed_uids
    )

    wall_latencies_ms: list[float] = []
    prompt_toks_total = 0
    gen_toks_total = 0
    prompt_rates: list[float] = []
    gen_rates: list[float] = []

    t_start = time.perf_counter()
    ckpt_lock = threading.Lock()
    resolved_urls = parse_server_urls(base_url, server_urls)
    balancer = _EndpointBalancer(resolved_urls)

    def _post_with_failover(payload: Mapping[str, Any]) -> tuple[float, dict[str, Any], str]:
        tried: set[str] = set()
        last_exc: Exception | None = None
        max_attempts = max(1, len(resolved_urls))
        for _ in range(max_attempts):
            target_url = balancer.acquire(exclude=tried)
            tried.add(target_url)
            try:
                wall_ms, resp = post_fn(target_url, payload)
                balancer.release(target_url, ok=True, latency_ms=wall_ms)
                return wall_ms, resp, target_url
            except (urllib.error.URLError, TimeoutError, OSError, ValueError) as exc:
                balancer.release(target_url, ok=False)
                last_exc = exc
        assert last_exc is not None
        raise last_exc

    def _process_one(task: CandidateTask) -> tuple[CandidateTask, dict[str, Any]]:
        eff_uid = _effective_uid(task)
        kd_mode = resolve_kd_mode(
            task,
            requested_mode=mode,
            cot_min_options=cot_min_options,
            cot_for_vision=cot_for_vision,
        )
        option_items = question_option_mapping(task.kind, task.criteria)
        cot_flag = kd_mode == "brief_cot"
        msgs = build_kd_messages(task, option_items, cot_mode=cot_flag)
        payload: dict[str, Any] = {
            "model": model_name,
            "messages": msgs,
            "temperature": 0.0,
            "max_tokens": cot_max_tokens if cot_flag else 1,
            "logprobs": True,
            "top_logprobs": 20,
            "cache_prompt": task.image_bytes is None,
            "chat_template_kwargs": {"enable_thinking": False},
        }
        try:
            wall_ms, resp, used_url = _post_with_failover(payload)
        except (urllib.error.URLError, TimeoutError, OSError, ValueError) as exc:
            return task, {
                "record_uid": eff_uid,
                "status": "rejected",
                "reason": f"http_error:{type(exc).__name__}",
                "kd_mode": kd_mode,
            }

        if cot_flag:
            res = parse_strict_cot_response(
                resp,
                option_items,
                cot_label_smoothing=cot_label_smoothing,
            )
        else:
            res = extract_1tok_logprob_kd(resp, option_items, min_valid_mass=min_valid_mass)

        tm = resp.get("timings") or {}
        usage = resp.get("usage") or {}
        p_n = int(tm.get("prompt_n") or usage.get("prompt_tokens") or 0)
        g_n = int(tm.get("predicted_n") or usage.get("completion_tokens") or 0)
        p_s = float(tm.get("prompt_per_second") or 0.0)
        g_s = float(tm.get("predicted_per_second") or 0.0)

        entry: dict[str, Any] = {
            "record_uid": eff_uid,
            "status": "accepted" if res["ok"] else "rejected",
            "reason": str(res.get("reason") or "ok"),
            "kd_mode": kd_mode,
            "wall_ms": round(wall_ms, 2),
            "prompt_tokens": p_n,
            "gen_tokens": g_n,
            "prompt_tok_s": p_s,
            "gen_tok_s": g_s,
        }
        if res["ok"]:
            entry.update(
                {
                    "probs_by_canonical": res["probs_by_canonical"],
                    "logits_by_canonical": res.get("logits_by_canonical"),
                    "best_canonical": res["best_canonical"],
                    "valid_mass": res["valid_mass"],
                    "cot_trace": res.get("cot_trace") or "",
                }
            )
        elif "valid_mass" in res:
            entry["valid_mass"] = res["valid_mass"]
        return task, entry

    def _iter_accepted_rows() -> Iterable[dict[str, Any]]:
        for t in tasks:
            rec = ckpt_map.get(_effective_uid(t))
            if rec and rec.get("status") == "accepted":
                yield _canonical_row_dict(t, rec, str(rec["kd_mode"]), target_models)

    def _record_entry(task: CandidateTask, entry: dict[str, Any], ckpt_fh: Any, idx: int) -> None:
        eff_uid = _effective_uid(task)
        ckpt_map[eff_uid] = entry
        ckpt_fh.write(json.dumps(entry, ensure_ascii=False) + "\n")
        ckpt_fh.flush()
        if flush_every > 0 and (idx % flush_every == 0):
            os.fsync(ckpt_fh.fileno())
        gen_stats["newly_processed"] += 1
        if entry.get("wall_ms"):
            wall_latencies_ms.append(float(entry["wall_ms"]))
        nonlocal prompt_toks_total, gen_toks_total
        prompt_toks_total += int(entry.get("prompt_tokens") or 0)
        gen_toks_total += int(entry.get("gen_tokens") or 0)
        if entry.get("prompt_tok_s"):
            prompt_rates.append(float(entry["prompt_tok_s"]))
        if entry.get("gen_tok_s"):
            gen_rates.append(float(entry["gen_tok_s"]))

    with ckpt_path.open("a", encoding="utf-8") as ckpt_fh:
        if int(workers) <= 1:
            iterator: Iterable[tuple[CandidateTask, dict[str, Any]]] = (_process_one(t) for t in pending_tasks)
            for idx, (task, entry) in enumerate(iterator, 1):
                _record_entry(task, entry, ckpt_fh, idx)
        else:
            with concurrent.futures.ThreadPoolExecutor(max_workers=int(workers)) as ex:
                futs = [ex.submit(_process_one, t) for t in pending_tasks]
                for idx, fut in enumerate(concurrent.futures.as_completed(futs), 1):
                    task, entry = fut.result()
                    with ckpt_lock:
                        _record_entry(task, entry, ckpt_fh, idx)

    elapsed_s = max(1e-6, time.perf_counter() - t_start)
    # Materialize Parquet ONCE in a single streaming pass (eliminates O(N^2) rewriting)
    out_sha256 = write_parquet_atomic(_iter_accepted_rows(), out_parquet)
    sha_path.write_text(f"{out_sha256}  {out_parquet.name}\n", encoding="utf-8")

    # Aggregate quality & rejection breakdown across all tasks in run
    valid_masses: list[float] = []
    agreements: list[bool] = []
    by_mode: dict[str, dict[str, Any]] = collections.defaultdict(lambda: {"accepted": 0, "agrees": 0, "masses": []})
    by_type: dict[str, dict[str, Any]] = collections.defaultdict(lambda: {"accepted": 0, "agrees": 0})
    for t in tasks:
        rec = ckpt_map.get(_effective_uid(t))
        if not rec:
            continue
        if rec.get("status") == "accepted":
            gen_stats["accepted"] += 1
            vm = float(rec.get("valid_mass") or 0.0)
            valid_masses.append(vm)
            ag = str(rec.get("best_canonical")) == str(t.gold_label)
            agreements.append(ag)
            km = str(rec.get("kd_mode") or "unknown")
            by_mode[km]["accepted"] += 1
            by_mode[km]["agrees"] += int(ag)
            by_mode[km]["masses"].append(vm)
            by_type[t.kind]["accepted"] += 1
            by_type[t.kind]["agrees"] += int(ag)
        else:
            reason_key = str(rec.get("reason") or "unknown").split(":", 1)[0]
            gen_stats[f"rejected_{reason_key}"] += 1

    rows_per_sec = len(pending_tasks) / elapsed_s if pending_tasks else 0.0
    accepted_rows_per_sec = (
        sum(
            1
            for t in pending_tasks
            if (ckpt_map.get(_effective_uid(t)) or {}).get("status") == "accepted"
        )
        / elapsed_s
        if pending_tasks
        else 0.0
    )
    accepted_row_count = gen_stats["accepted"]
    total_toks = prompt_toks_total + gen_toks_total
    tok_per_sec = total_toks / elapsed_s if total_toks > 0 else 0.0
    eta_50k_hours = (50_000.0 / rows_per_sec / 3600.0) if rows_per_sec > 0 else 0.0

    vm_sorted = sorted(valid_masses)
    p10_vm = vm_sorted[max(0, math.ceil(len(vm_sorted) * 0.10) - 1)] if vm_sorted else 0.0
    manifest: dict[str, Any] = {
        "schema_version": "qwen4_kd_pack_v1",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "teacher_model": DEFAULT_TEACHER_NAME,
        "target_models": [x.strip() for x in target_models.split(",") if x.strip()],
        "base_url": resolved_urls[0],
        "base_urls": resolved_urls,
        "mode": mode,
        "min_valid_mass": min_valid_mass,
        "firewall": {
            "registry_counts": dict(registry_counts or {}),
            "registry_stats": {k: dict(v) for k, v in (registry_stats or {}).items()},
            "filter_stats": dict(firewall_stats or {}),
        },
        "generation_stats": dict(gen_stats),
        "quality_metrics": {
            "yield_rate": round(gen_stats["accepted"] / max(1, len(tasks)), 5),
            "valid_mass_mean": round(statistics.mean(valid_masses), 5) if valid_masses else 0.0,
            "valid_mass_p10": round(p10_vm, 5),
            "teacher_gold_agreement": round(sum(agreements) / max(1, len(agreements)), 5) if agreements else 0.0,
            "by_mode": {
                k: {
                    "accepted": v["accepted"],
                    "teacher_gold_agreement": round(v["agrees"] / max(1, v["accepted"]), 5),
                    "valid_mass_mean": round(statistics.mean(v["masses"]), 5) if v["masses"] else 0.0,
                }
                for k, v in sorted(by_mode.items())
            },
            "by_type": {
                k: {
                    "accepted": v["accepted"],
                    "teacher_gold_agreement": round(v["agrees"] / max(1, v["accepted"]), 5),
                }
                for k, v in sorted(by_type.items())
            },
        },
        "throughput": {
            "newly_processed_rows": len(pending_tasks),
            "elapsed_s": round(elapsed_s, 3),
            "rows_per_sec": round(rows_per_sec, 3),
            "accepted_rows_per_sec": round(accepted_rows_per_sec, 3),
            "prompt_tokens_total": prompt_toks_total,
            "gen_tokens_total": gen_toks_total,
            "effective_tok_per_sec": round(tok_per_sec, 2),
            "prompt_tok_s_median": round(statistics.median(prompt_rates), 2) if prompt_rates else 0.0,
            "gen_tok_s_median": round(statistics.median(gen_rates), 2) if gen_rates else 0.0,
            "wall_ms_p50": round(statistics.median(wall_latencies_ms), 2) if wall_latencies_ms else 0.0,
            "eta_50k_hours_at_measured_rate": round(eta_50k_hours, 2),
            "endpoint_stats": balancer.stats(),
        },
        "output_parquet": {
            "path": str(out_parquet),
            "row_count": accepted_row_count,
            "size_bytes": out_parquet.stat().st_size if out_parquet.is_file() else 0,
            "sha256": out_sha256,
            "sha256_file": str(sha_path),
            "checkpoint_jsonl": str(ckpt_path),
        },
    }
    tmp_man = man_path.with_name(f".{man_path.name}.tmp.{os.getpid()}")
    tmp_man.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp_man, man_path)
    return manifest


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Generate firewall-certified Qwen4-35B-A3B KD soft-label Parquet packs for herb-150m & EG2-Omni VQA."
    )
    ap.add_argument("--input", dest="inputs", action="append", required=True, type=Path, help="Input Parquet/JSONL training file (repeatable).")
    ap.add_argument("--out-parquet", type=Path, required=True, help="Output TestForge KD Parquet path.")
    ap.add_argument("--base-url", default="http://127.0.0.1:8096", help="Local llama-server base URL (or comma-separated list).")
    ap.add_argument("--server-urls", "--base-urls", dest="server_urls", default="", help="Comma-separated teacher llama-server base URLs for multi-node load balancing.")
    ap.add_argument("--model", default="qwen4", help="Model name passed in OpenAI payload.")
    ap.add_argument("--mode", choices=("auto", "1tok_logprob", "brief_cot"), default="auto")
    ap.add_argument("--min-valid-mass", type=float, default=0.95, help="Minimum raw probability mass on valid options for 1tok_logprob.")
    ap.add_argument("--cot-max-tokens", type=int, default=384)
    ap.add_argument("--cot-min-options", type=int, default=8)
    ap.add_argument("--cot-label-smoothing", type=float, default=0.0)
    ap.add_argument("--cot-for-vision", action="store_true")
    ap.add_argument("--target-models", default="herb-150m,eg2-omni-vqa", help="Explicitly tagged target models (never herb-380m).")
    ap.add_argument("--fixed1k", type=Path, default=None, help="Path to fixed-1k.jsonl(.gz) for firewall exclusion.")
    ap.add_argument("--sealed-gate", type=Path, default=None, help="Path to sealed_gate.jsonl for firewall exclusion.")
    ap.add_argument("--blocked-manifest", action="append", default=[], type=Path, help="Additional blocked eval manifest(s) (repeatable).")
    ap.add_argument("--eval-firewall", type=Path, default=None, help="Path to eval_firewall_v1.json.")
    ap.add_argument(
        "--expected-firewall-source",
        action="append",
        default=[],
        help="Expected firewall registry label that MUST load >0 identities (repeatable).",
    )
    ap.add_argument(
        "--allow-unprotected-no-firewall",
        action="store_true",
        help="Explicit opt-out allowing execution with zero blocked eval registries (isolated testing only).",
    )
    ap.add_argument("--exclude-seed9115", action=argparse.BooleanOptionalAction, default=None, help="Force/disable seed=9115 300-row holdout (default: auto for stage3/allow380).")
    ap.add_argument("--required-license-tier", choices=("commercial_clean", "research_kd"), default=None)
    ap.add_argument("--max-tasks", type=int, default=0)
    ap.add_argument("--max-per-input", type=int, default=0)
    ap.add_argument("--only-kinds", default="", help="Comma-separated question types to keep (e.g. choice,noul,score).")
    ap.add_argument("--min-options", type=int, default=0)
    ap.add_argument("--source-keywords", default="", help="Comma-separated substring filter on source/source_family/workflow.")
    ap.add_argument("--checkpoint-jsonl", type=Path, default=None)
    ap.add_argument("--manifest-json", type=Path, default=None)
    ap.add_argument("--flush-every", type=int, default=50)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--seed", type=int, default=20261204)
    ap.add_argument("--skip-health-check", action="store_true")
    return ap.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    if not logging.getLogger().handlers and not _LOGGER.handlers:
        logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    _LOGGER.setLevel(logging.INFO)
    args = parse_args(argv)
    if "herb-380m" in args.target_models.lower():
        raise ValueError("herb-380m is delisted; target_models must target herb-150m and/or eg2-omni-vqa only.")

    explicit_reg = any(
        (args.fixed1k is not None, args.sealed_gate is not None, bool(args.blocked_manifest), args.eval_firewall is not None)
    )
    fixed1k_path = args.fixed1k
    sealed_gate_path = args.sealed_gate
    eval_firewall_path = args.eval_firewall
    if not explicit_reg and not args.allow_unprotected_no_firewall:
        defaults = resolve_default_registry_paths()
        fixed1k_path = defaults["fixed1k_path"]
        sealed_gate_path = defaults["sealed_gate_path"]
        eval_firewall_path = defaults["eval_firewall_path"]

    registry = build_blocked_registry(
        fixed1k_path=fixed1k_path,
        sealed_gate_path=sealed_gate_path,
        blocked_manifests=args.blocked_manifest,
        eval_firewall_path=eval_firewall_path,
        expected_sources=args.expected_firewall_source,
        allow_unprotected_no_firewall=args.allow_unprotected_no_firewall,
    )

    resolved_urls = parse_server_urls(args.base_url, args.server_urls)
    if not args.skip_health_check:
        for u in resolved_urls:
            health = _http_get_json(f"{u}/health")
            if health.get("status") != "ok":
                raise RuntimeError(f"Unexpected teacher server health from {u}: {health}")

    only_kinds = frozenset(k.strip().lower() for k in args.only_kinds.split(",") if k.strip())
    src_kws = [k.strip() for k in args.source_keywords.split(",") if k.strip()]
    cfg_fp = compute_generation_config_fingerprint(
        mode=args.mode,
        model_name=args.model,
        min_valid_mass=args.min_valid_mass,
        cot_max_tokens=args.cot_max_tokens,
        cot_min_options=args.cot_min_options,
        cot_label_smoothing=args.cot_label_smoothing,
        cot_for_vision=args.cot_for_vision,
    )

    tasks, fw_stats = collect_firewall_cleared_tasks(
        args.inputs,
        registry=registry,
        exclude_seed9115=args.exclude_seed9115,
        required_license_tier=args.required_license_tier,
        max_tasks=args.max_tasks,
        max_per_input=args.max_per_input,
        only_kinds=only_kinds,
        min_options=args.min_options,
        source_filter_keywords=src_kws,
        seed=args.seed,
        config_fingerprint=cfg_fp,
    )
    manifest = run_kd_factory(
        tasks=tasks,
        out_parquet=args.out_parquet,
        base_url=args.base_url,
        server_urls=resolved_urls,
        model_name=args.model,
        mode=args.mode,
        min_valid_mass=args.min_valid_mass,
        cot_max_tokens=args.cot_max_tokens,
        cot_min_options=args.cot_min_options,
        cot_label_smoothing=args.cot_label_smoothing,
        cot_for_vision=args.cot_for_vision,
        target_models=args.target_models,
        checkpoint_jsonl=args.checkpoint_jsonl,
        manifest_json=args.manifest_json,
        flush_every=args.flush_every,
        workers=args.workers,
        firewall_stats=fw_stats,
        registry_counts=registry.source_counts,
        registry_stats=registry.source_stats,
    )
    print(json.dumps(manifest, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
