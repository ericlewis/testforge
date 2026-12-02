#!/usr/bin/env python3
"""Pod 4A Real-World VQA / OCR / Chart / Caption Pack Builder (`#1041` / `#1057`).

Builds and firewall-certifies `~/bucket/data_packs/real_vision_vqa_ocr_v1/` (`40,000+` rows
matching `OMNI_V3_WAVE3_SCHEMA` from `build_omniv3_vision_wave3_pack.py` across shards named
`real_vision_vqa_ocr_0000.parquet`, `real_vision_vqa_ocr_0001.parquet`, ...):
  1. `HuggingFaceM4/A-OKVQA` (`Apache-2.0`, `split="train"` ONLY) — visual reasoning MCQ,
     rationale-backed `infonce_caption`, and paired `noul` verification.
  2. `pixparse/docvqa-single-page-questions` (`MIT`, `split="train"`, `data_split=="train"`) —
     high-res document / invoice / form OCR.
  3. `Multimodal-Fatima/TextVQA_train` (`CC-BY-4.0`, `split="train"`) — scene-text OCR.
  4. `HuggingFaceM4/ChartQA` (`MIT`, `split="train"` ONLY) — chart numeric & label VQA.
  5. `HuggingFaceM4/the_cauldron` (`tallyqa` `MIT`, `textcaps` `CC-BY-4.0`,
     `localized_narratives` `CC-BY-4.0`, `split="train"`) — counting & dense scene captions.

Safety & Firewall Guarantees:
  - Strictly `commercial_clean` (`Apache-2.0`, `MIT`, `CC-BY-4.0`, `CC0-1.0`); explicitly
    blocks `ODC-BY` (`allenai/pixmo-*`), `CC-BY-SA`, `CC-BY-NC`, and eval/val/test splits.
  - Fail-closed `eval_firewall_v1.json` + `SixGramFirewall(n=6)` (against `fixed-1k.jsonl.gz`
    and all 7 `eval_cal/*.parquet`) across `question`, `options_json`, `infonce_caption`,
    and `state`.
  - Raw + pixel-level SHA-256 OOD image denylist (`eval_firewall_v1.image_hashes`,
    `multi_image_box_sealed_v1/images/`, and optional eval image directories) + cross-pack
    deduplication against `omniv3_vision_wave2` and `omniv3_vision_wave3`.
  - Exact 1:1 paired `(true, false)` `noul` claims, zero placeholder leaks in `question`,
    and `infonce_caption=None` on every negative `noul` row.
"""

from __future__ import annotations

import os

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import argparse
import hashlib
import io
import json
import random
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence

import pyarrow as pa
import pyarrow.parquet as pq
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent.parent
for _p in (REPO_ROOT / "src", REPO_ROOT / "scripts"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from build_commercial_clean_broad_qa_pack import (  # noqa: E402
    DEFAULT_EVAL_CAL_DIR,
    DEFAULT_FIREWALL_PATH,
    DEFAULT_FIXED1K_PATH,
    _iter_records_from_file,
    build_eval_six_gram_firewall,
)
from build_omniv3_vision_wave2_pack import (  # noqa: E402
    _NOUL_OPTIONS_CLAIM,
    _lower_first,
    build_mcq_options,
    encode_image_jpeg,
    format_natural_question,
    parse_list_field,
    pick_majority_answer,
)
from build_omniv3_vision_wave3_pack import (  # noqa: E402
    OMNI_V3_WAVE3_SCHEMA,
    ShardedWave3Writer,
    _CAPTION_NOUL_TEMPLATES,
    _COUNT_NOUL_TEMPLATES,
    _OCR_NOUL_TEMPLATES,
    _extract_pil_image,
    clean_text,
    load_dataset_with_backoff,
    make_wave3_row,
    perturb_count_hard_negative,
    perturb_ocr_hard_negative,
    row_passes_firewall,
)
from testforge.data.firewall import SixGramFirewall  # noqa: E402
from testforge.eval.eval_firewall import (  # noqa: E402
    EvalFirewallIndex,
    audit_training_rows,
    bytes_sha256,
    classify_license_tier,
    text_fingerprint,
)

DEFAULT_SEALED_BOX_DIR = Path("~/bucket/eval_harness/multi_image_box_sealed_v1/images")
DEFAULT_WAVE2_DIR = Path("~/bucket/data_packs/omniv3_vision_wave2")
DEFAULT_WAVE3_DIR = Path("~/bucket/data_packs/omniv3_vision_wave3")
DEFAULT_SEED = 20261204

REAL_VISION_SOURCE_LICENSES: dict[str, dict[str, str]] = {
    "aokvqa_train_r1": {"repo": "HuggingFaceM4/A-OKVQA", "license": "Apache-2.0", "split": "train"},
    "docvqa_train_r1": {"repo": "pixparse/docvqa-single-page-questions", "license": "MIT", "split": "train"},
    "textvqa_train_r1": {"repo": "Multimodal-Fatima/TextVQA_train", "license": "CC-BY-4.0", "split": "train"},
    "chartqa_train_r1": {"repo": "HuggingFaceM4/ChartQA", "license": "MIT", "split": "train"},
    "cauldron_tallyqa_r1": {"repo": "HuggingFaceM4/the_cauldron:tallyqa", "license": "MIT", "split": "train"},
    "cauldron_textcaps_r1": {"repo": "HuggingFaceM4/the_cauldron:textcaps", "license": "CC-BY-4.0", "split": "train"},
    "cauldron_locnar_r1": {
        "repo": "HuggingFaceM4/the_cauldron:localized_narratives",
        "license": "CC-BY-4.0",
        "split": "train",
    },
}

BLOCKED_REPO_SUBSTRINGS: tuple[str, ...] = (
    "pixmo",
    "karpo",
    "mme",
    "mmstar",
    "pope",
    "gqa",
)


def assert_commercial_clean_vision_source(
    repo_or_source: str,
    license_name: str,
    *,
    split: str = "train",
) -> None:
    """Fail closed on non-commercial licenses, forbidden eval/ODC repos, or non-train splits."""
    low_src = str(repo_or_source or "").strip().lower()
    if any(bad in low_src for bad in BLOCKED_REPO_SUBSTRINGS):
        raise ValueError(f"Forbidden vision source {repo_or_source!r}")
    sp = str(split or "").strip().lower()
    if sp != "train":
        raise ValueError(f"Only train split is allowed (got {split!r} for {repo_or_source!r})")
    tier = classify_license_tier(str(license_name or ""))
    if tier != "commercial_clean":
        raise ValueError(
            f"Disallowed license {license_name!r} (tier={tier!r}; strictly commercial_clean required)"
        )


def compute_image_pixel_sha256(img_or_bytes: Image.Image | bytes) -> str:
    """Compute canonical RGB pixel SHA-256 `(W,H,RGB bytes)` resilient to JPEG recompression."""
    if isinstance(img_or_bytes, (bytes, bytearray)):
        im = Image.open(io.BytesIO(img_or_bytes)).convert("RGB")
    else:
        im = img_or_bytes.convert("RGB")
    h = hashlib.sha256()
    h.update(f"{im.width}x{im.height}:".encode("utf-8"))
    h.update(im.tobytes())
    return h.hexdigest()


def build_ood_image_denylist(
    *,
    fw_index: EvalFirewallIndex,
    extra_image_dirs: Sequence[Path] = (),
) -> tuple[set[str], set[str]]:
    """Build `(raw_sha256_set, pixel_sha256_set)` from `eval_firewall_v1` and OOD/sealed image dirs."""
    raw_hashes: set[str] = set(fw_index.image_hashes)
    pixel_hashes: set[str] = set()
    for d in extra_image_dirs:
        base = Path(d).expanduser()
        if not base.is_dir():
            continue
        for p in sorted(base.rglob("*")):
            if not p.is_file() or p.suffix.lower() not in (".jpg", ".jpeg", ".png", ".webp", ".bmp"):
                continue
            try:
                raw = p.read_bytes()
                raw_hashes.add(bytes_sha256(raw))
                pixel_hashes.add(compute_image_pixel_sha256(raw))
            except Exception:
                continue
    return raw_hashes, pixel_hashes


def load_prior_pack_dedup_keys(pack_dirs: Sequence[Path]) -> set[str]:
    """Load `(image_sha256, question_fp)` dedup signatures from existing Wave 2/3 parquet packs."""
    keys: set[str] = set()
    for pd in pack_dirs:
        p = Path(pd).expanduser()
        if not p.is_dir():
            continue
        for fp in sorted(p.glob("*.parquet")):
            try:
                tbl = pq.read_table(fp, columns=["question", "image_bytes"])
                qs = tbl["question"].to_pylist()
                ibs = tbl["image_bytes"].to_pylist()
                for q, ib in zip(qs, ibs):
                    if isinstance(ib, (bytes, bytearray)) and q:
                        ih = bytes_sha256(bytes(ib))[:20]
                        qfp = text_fingerprint(str(q))[:20]
                        keys.add(f"{ih}:{qfp}")
            except Exception:
                continue
    return keys


def extract_vision_row_text_fragments(row: Mapping[str, Any]) -> list[str]:
    """Extract `question`, `options_json` option strings, `infonce_caption`, and `state` text leaves."""
    frags: list[str] = []
    for k in ("question", "infonce_caption", "transcript"):
        val = row.get(k)
        if isinstance(val, str) and val.strip():
            frags.append(val.strip())
    opts_raw = row.get("options_json") or row.get("options")
    if isinstance(opts_raw, str) and opts_raw.strip().startswith("{"):
        try:
            opts_raw = json.loads(opts_raw)
        except Exception:
            opts_raw = None
    if isinstance(opts_raw, Mapping):
        for v in opts_raw.values():
            if isinstance(v, str) and v.strip():
                frags.append(v.strip())
    elif isinstance(opts_raw, Sequence) and not isinstance(opts_raw, (str, bytes)):
        for v in opts_raw:
            if isinstance(v, str) and v.strip():
                frags.append(v.strip())
    st = row.get("state")
    if isinstance(st, str) and st.strip():
        frags.append(st.strip())
        if st.strip().startswith("{"):
            try:
                parsed = json.loads(st)
                if isinstance(parsed, Mapping):
                    for lv in parsed.values():
                        if isinstance(lv, str) and lv.strip():
                            frags.append(lv.strip())
            except Exception:
                pass
    return frags


def _validate_admit_vision_row(
    row: Mapping[str, Any],
    *,
    fw_index: EvalFirewallIndex,
    six_fw: SixGramFirewall,
    ood_raw_hashes: set[str],
    ood_pixel_hashes: set[str],
    seen_row_sigs: set[str],
    seen_uids: set[str],
    drop_stats: Counter[str],
) -> dict[str, Any] | None:
    """Fail-closed per-row admission checking license, firewall, 6-gram, pixel OOD, & dedup."""
    try:
        assert_commercial_clean_vision_source(
            str(row.get("source") or ""),
            str(row.get("license") or ""),
            split=str(row.get("split") or ""),
        )
    except ValueError as exc:
        msg = str(exc).lower()
        if "train split" in msg:
            drop_stats["non_train_split_excluded"] += 1
        else:
            drop_stats["blocked_license"] += 1
        return None

    qt = str(row.get("question_type") or "").strip().lower()
    gk = str(row.get("gold_key") or "").strip()
    if qt == "noul" and gk.lower() != "true" and row.get("infonce_caption") is not None:
        drop_stats["negative_noul_caption_leak"] += 1
        return None

    ok_fw, reason_fw = row_passes_firewall(row, fw_index)
    if not ok_fw:
        drop_stats[f"firewall:{reason_fw}"] += 1
        return None

    ib = row.get("image_bytes")
    if not isinstance(ib, (bytes, bytearray)) or not ib:
        drop_stats["missing_image_bytes"] += 1
        return None
    raw_h = bytes_sha256(bytes(ib))
    if raw_h in ood_raw_hashes:
        drop_stats["sealed_image_raw_collision"] += 1
        return None
    try:
        pix_h = compute_image_pixel_sha256(bytes(ib))
    except Exception:
        drop_stats["corrupt_image"] += 1
        return None
    if pix_h in ood_pixel_hashes:
        drop_stats["sealed_image_pixel_collision"] += 1
        return None

    for frag in extract_vision_row_text_fragments(row):
        fp = text_fingerprint(frag)
        if fp and fp in fw_index.text_hashes:
            drop_stats["eval_firewall_text_collision"] += 1
            return None
        hit, _ = six_fw.check_contaminated(frag, dedup_train=False)
        if hit:
            drop_stats["six_gram_collision"] += 1
            return None

    uid = str(row.get("uid") or "").strip()
    sig = f"{raw_h[:20]}:{text_fingerprint(str(row.get('question') or ''))[:20]}"
    if sig in seen_row_sigs or (uid and uid in seen_uids):
        drop_stats["exact_or_prior_pack_duplicate"] += 1
        return None

    seen_row_sigs.add(sig)
    if uid:
        seen_uids.add(uid)
    return dict(row)


def _iter_local_records(repo_id: str, subdir: str, local_fixtures_dir: Path | None) -> Iterable[Mapping[str, Any]] | None:
    """Resolve optional local JSONL/Parquet fixture files for offline testing."""
    if local_fixtures_dir is None:
        return None
    base = Path(local_fixtures_dir)
    slug = repo_id.replace("/", "__")
    for rel in (
        base / slug / f"{subdir}.jsonl",
        base / slug / f"{subdir}.parquet",
        base / f"{slug}__{subdir}.jsonl",
        base / f"{slug}__{subdir}.parquet",
        base / f"{subdir}.jsonl",
        base / f"{subdir}.parquet",
    ):
        if rel.is_file():
            return _iter_records_from_file(rel)
    return ()


def _load_fail_closed_eval_firewall(firewall_path: Path | None) -> tuple[EvalFirewallIndex, str]:
    if firewall_path is None:
        raise FileNotFoundError("Fail-closed: --firewall path is required.")
    path = Path(firewall_path).expanduser()
    if not path.is_file():
        raise FileNotFoundError(f"Fail-closed: eval_firewall_v1.json not found at {path}")
    fw_idx = EvalFirewallIndex.load(path)
    if not fw_idx.text_hashes or not fw_idx.case_ids:
        raise ValueError(
            f"Fail-closed: eval_firewall_v1.json at {path} has empty index "
            f"(text_hashes={len(fw_idx.text_hashes)}, case_ids={len(fw_idx.case_ids)})"
        )
    return fw_idx, hashlib.sha256(path.read_bytes()).hexdigest()


def _seed_full_six_gram_firewall(
    *,
    fixed1k_path: Path | None,
    eval_cal_dir: Path | None,
    extra_eval_paths: Sequence[Path],
) -> tuple[SixGramFirewall, dict[str, int]]:
    from build_commercial_clean_broad_qa_pack import EVAL_CAL_SEED_FILES

    six_fw, seed_counts = build_eval_six_gram_firewall(
        fixed1k_path=fixed1k_path,
        eval_cal_dir=eval_cal_dir,
        extra_eval_paths=extra_eval_paths,
    )
    extra_paths: list[Path] = []
    if fixed1k_path is not None and Path(fixed1k_path).expanduser().is_file():
        extra_paths.append(Path(fixed1k_path).expanduser())
    if eval_cal_dir is not None:
        ec = Path(eval_cal_dir).expanduser()
        extra_paths.extend(ec / fn for fn in EVAL_CAL_SEED_FILES if (ec / fn).is_file())
    extra_paths.extend(Path(p).expanduser() for p in extra_eval_paths if Path(p).expanduser().is_file())
    for sp in extra_paths:
        for obj in _iter_records_from_file(sp):
            for frag in extract_vision_row_text_fragments(obj):
                if len(frag.split()) >= 6:
                    six_fw.add_protected(frag)
    return six_fw, seed_counts


def finalize_real_vision_manifest_and_firewall(
    out_dir: Path,
    *,
    firewall_path: Path,
    seed: int = DEFAULT_SEED,
    rejected_counts: Mapping[str, int] | None = None,
    six_fw: SixGramFirewall | None = None,
    six_seed_counts: Mapping[str, int] | None = None,
    ood_raw_hashes: set[str] | None = None,
    ood_pixel_hashes: set[str] | None = None,
    prior_dedup_count: int = 0,
) -> dict[str, Any]:
    """Scan all `real_vision_vqa_ocr_*.parquet` shards in `out_dir` and write manifest + certified receipt."""
    fw_index, fw_sha = _load_fail_closed_eval_firewall(firewall_path)
    out_dir = Path(out_dir)
    shard_paths = sorted(out_dir.glob("real_vision_vqa_ocr_*.parquet"))
    if not shard_paths:
        raise RuntimeError(f"No real_vision_vqa_ocr_*.parquet shards found under {out_dir}")

    bucket_counts: Counter[str] = Counter()
    source_counts: Counter[str] = Counter()
    qtype_counts: Counter[str] = Counter()
    noul_gold_counts: Counter[str] = Counter()
    license_counts: Counter[str] = Counter()
    infonce_positive_rows = 0
    total_rows = 0
    post_six_hits = 0
    post_sealed_img_hits = 0
    post_neg_caption_hits = 0
    shards_meta: list[dict[str, Any]] = []

    def _iter_all_rows() -> Iterable[dict[str, Any]]:
        nonlocal total_rows, infonce_positive_rows, post_six_hits, post_sealed_img_hits, post_neg_caption_hits
        for sp in shard_paths:
            tbl = pq.read_table(sp)
            for r in tbl.to_pylist():
                total_rows += 1
                bucket_counts[str(r.get("bucket") or "")] += 1
                source_counts[str(r.get("source") or "")] += 1
                qt = str(r.get("question_type") or "").lower()
                gk = str(r.get("gold_key") or "").lower()
                qtype_counts[qt] += 1
                if qt == "noul":
                    noul_gold_counts[gk] += 1
                    if gk != "true" and r.get("infonce_caption") is not None:
                        post_neg_caption_hits += 1
                license_counts[str(r.get("license") or "")] += 1
                if r.get("infonce_caption"):
                    infonce_positive_rows += 1
                if six_fw is not None:
                    for frag in extract_vision_row_text_fragments(r):
                        hit, _ = six_fw.check_contaminated(frag, dedup_train=False)
                        if hit:
                            post_six_hits += 1
                            break
                ib = r.get("image_bytes")
                if isinstance(ib, (bytes, bytearray)) and ib:
                    if ood_raw_hashes and bytes_sha256(bytes(ib)) in ood_raw_hashes:
                        post_sealed_img_hits += 1
                    elif ood_pixel_hashes and compute_image_pixel_sha256(bytes(ib)) in ood_pixel_hashes:
                        post_sealed_img_hits += 1
                yield r

    fw_receipt = audit_training_rows(
        _iter_all_rows(),
        fw_index,
        required_license_tier="commercial_clean",
        check_multimodal_phrasing=True,
    )
    total_v = int(fw_receipt["total_violations"]) + post_six_hits + post_sealed_img_hits + post_neg_caption_hits
    fw_receipt["total_violations"] = total_v
    fw_receipt["verdict"] = "GO" if total_v == 0 else "NO-GO"
    fw_receipt["six_gram_collisions"] = post_six_hits
    fw_receipt["sealed_image_collisions"] = post_sealed_img_hits + int(
        fw_receipt.get("counts", {}).get("sealed_image_hash_collisions", 0)
    )
    fw_receipt["negative_noul_caption_leaks"] = post_neg_caption_hits
    fw_receipt["firewall_path"] = str(Path(firewall_path).expanduser())
    fw_receipt["firewall_sha256"] = fw_sha
    fw_receipt["firewall_text_hash_count"] = len(fw_index.text_hashes)
    fw_receipt["firewall_case_id_count"] = len(fw_index.case_ids)
    fw_receipt["firewall_image_hash_count"] = len(fw_index.image_hashes)
    fw_receipt["ood_pixel_denylist_count"] = len(ood_pixel_hashes or ())
    fw_receipt["prior_pack_dedup_keys"] = int(prior_dedup_count)
    fw_receipt["six_gram_seed_counts"] = dict(six_seed_counts or {})
    fw_receipt["dropped_counts"] = dict(rejected_counts or {})

    n_true = int(noul_gold_counts.get("true", 0))
    n_false = int(noul_gold_counts.get("false", 0))
    n_tot = n_true + n_false
    fw_receipt["noul_label_balance"] = {
        "total": n_tot,
        "true_count": n_true,
        "false_count": n_false,
        "true_frac": round(n_true / max(1, n_tot), 6),
        "false_frac": round(n_false / max(1, n_tot), 6),
    }
    fw_receipt["license_counts"] = dict(license_counts)
    fw_receipt["source_counts"] = dict(source_counts)
    fw_receipt["bucket_counts"] = dict(bucket_counts)

    if total_v != 0:
        raise RuntimeError(f"Post-build firewall verification failed: {fw_receipt}")

    for sp in shard_paths:
        shards_meta.append(
            {
                "filename": sp.name,
                "size_bytes": sp.stat().st_size,
                "sha256": hashlib.sha256(sp.read_bytes()).hexdigest(),
                "num_rows": pq.ParquetFile(sp).metadata.num_rows,
            }
        )

    manifest = {
        "pack": "real_vision_vqa_ocr_v1",
        "total_rows": total_rows,
        "infonce_positive_rows": infonce_positive_rows,
        "seed": seed,
        "schema_columns": OMNI_V3_WAVE3_SCHEMA.names,
        "bucket_counts": dict(bucket_counts),
        "source_counts": dict(source_counts),
        "question_type_counts": dict(qtype_counts),
        "noul_gold_counts": dict(noul_gold_counts),
        "license_counts": dict(license_counts),
        "firewall_rejected_during_build": dict(rejected_counts or {}),
        "eval_firewall_verdict": fw_receipt["verdict"],
        "eval_firewall_total_violations": total_v,
        "shards": shards_meta,
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    (out_dir / "eval_firewall_receipt.json").write_text(json.dumps(fw_receipt, indent=2) + "\n", encoding="utf-8")
    (out_dir / "README.md").write_text(
        "# Real Vision VQA / OCR / Chart / Caption Pack (`real_vision_vqa_ocr_v1`)\n\n"
        f"- Total rows: `{total_rows}` (`infonce_positive_rows={infonce_positive_rows}`)\n"
        f"- Shards: `{len(shards_meta)}`\n"
        f"- Eval Firewall: **`{fw_receipt['verdict']}`** (`total_violations={total_v}`, `six_gram_collisions={post_six_hits}`)\n"
        f"- Sources: `{json.dumps(dict(source_counts))}`\n"
        f"- Licenses: `{json.dumps(dict(license_counts))}`\n",
        encoding="utf-8",
    )
    return {"manifest": manifest, "firewall_receipt": fw_receipt}


def build_real_vision_vqa_ocr_v1_pack(
    out_dir: Path,
    *,
    firewall_path: Path = DEFAULT_FIREWALL_PATH,
    fixed1k_path: Path | None = DEFAULT_FIXED1K_PATH,
    eval_cal_dir: Path | None = DEFAULT_EVAL_CAL_DIR,
    extra_eval_paths: Sequence[Path] = (),
    sealed_box_images_dir: Path | None = DEFAULT_SEALED_BOX_DIR,
    prior_pack_dirs: Sequence[Path] = (DEFAULT_WAVE2_DIR, DEFAULT_WAVE3_DIR),
    local_fixtures_dir: Path | None = None,
    seed: int = DEFAULT_SEED,
    max_shard_mb: int = 80,
    target_aokvqa: int = 14000,
    target_docvqa: int = 8000,
    target_textvqa: int = 8000,
    target_chartqa: int = 6000,
    target_tallyqa: int = 4000,
    target_captions: int = 4000,
) -> dict[str, Any]:
    """Build all firewall-audited `real_vision_vqa_ocr_v1` shards (`OMNI_V3_WAVE3_SCHEMA`)."""
    fw_index, _ = _load_fail_closed_eval_firewall(firewall_path)
    six_fw, six_seed_counts = _seed_full_six_gram_firewall(
        fixed1k_path=fixed1k_path,
        eval_cal_dir=eval_cal_dir,
        extra_eval_paths=extra_eval_paths,
    )
    ood_dirs: list[Path] = []
    if sealed_box_images_dir is not None:
        ood_dirs.append(Path(sealed_box_images_dir))
    ood_raw_hashes, ood_pixel_hashes = build_ood_image_denylist(
        fw_index=fw_index,
        extra_image_dirs=ood_dirs,
    )
    seen_row_sigs = load_prior_pack_dedup_keys(prior_pack_dirs)
    prior_dedup_count = len(seen_row_sigs)
    seen_uids: set[str] = set()
    rejected_counts: Counter[str] = Counter()

    out_dir = Path(out_dir)
    writer = ShardedWave3Writer(out_dir, prefix="real_vision_vqa_ocr", max_shard_mb=max_shard_mb)
    rng = random.Random(int(seed))

    def emit(row: dict[str, Any]) -> bool:
        admitted = _validate_admit_vision_row(
            row,
            fw_index=fw_index,
            six_fw=six_fw,
            ood_raw_hashes=ood_raw_hashes,
            ood_pixel_hashes=ood_pixel_hashes,
            seen_row_sigs=seen_row_sigs,
            seen_uids=seen_uids,
            drop_stats=rejected_counts,
        )
        if admitted is None:
            return False
        writer.add(admitted)
        return True

    def _encode_safe(pil: Image.Image, *, min_side_floor: int = 0) -> tuple[bytes, int, int] | None:
        try:
            pre_pix = compute_image_pixel_sha256(pil)
            if pre_pix in ood_pixel_hashes:
                rejected_counts["sealed_image_pixel_collision"] += 1
                return None
        except Exception:
            rejected_counts["corrupt_image"] += 1
            return None
        enc = encode_image_jpeg(pil, min_side_floor=min_side_floor, max_side_cap=1024)
        if enc is None and min_side_floor > 0:
            enc = encode_image_jpeg(pil, max_side_cap=1024)
        return enc

    def _emit_atomic_noul_pair(r_pos: dict[str, Any], r_neg: dict[str, Any]) -> int:
        ad_pos = _validate_admit_vision_row(
            r_pos,
            fw_index=fw_index,
            six_fw=six_fw,
            ood_raw_hashes=ood_raw_hashes,
            ood_pixel_hashes=ood_pixel_hashes,
            seen_row_sigs=seen_row_sigs,
            seen_uids=seen_uids,
            drop_stats=rejected_counts,
        )
        if ad_pos is None:
            return 0
        ad_neg = _validate_admit_vision_row(
            r_neg,
            fw_index=fw_index,
            six_fw=six_fw,
            ood_raw_hashes=ood_raw_hashes,
            ood_pixel_hashes=ood_pixel_hashes,
            seen_row_sigs=seen_row_sigs,
            seen_uids=seen_uids,
            drop_stats=rejected_counts,
        )
        if ad_neg is None:
            return 0
        writer.add(ad_pos)
        writer.add(ad_neg)
        return 2

    def _emit_qa_and_atomic_noul(
        *,
        uid_prefix: str,
        source: str,
        benchmark: str,
        bucket: str,
        license_name: str,
        task_choice: str,
        task_noul: str,
        q_raw: str,
        ans: str,
        image_bytes: bytes,
        w: int,
        h: int,
        need_choice: bool,
        need_noul_pair: bool,
        noul_templates: Sequence[str],
        neg_fn: Callable[[str], str],
        infonce_caption: str,
    ) -> tuple[int, int]:
        added_c = 0
        added_n = 0
        if need_choice:
            dists = [neg_fn(ans) for _ in range(3)]
            opts_json, gold_key = build_mcq_options(ans, dists, rng)
            row_c = make_wave3_row(
                uid=f"{uid_prefix}_c",
                source=source,
                benchmark=benchmark,
                split="train",
                question_type="choice",
                task_name=task_choice,
                bucket=bucket,
                license_name=license_name,
                question=format_natural_question(q_raw, rng),
                options_json=opts_json,
                gold_key=gold_key,
                image_bytes=image_bytes,
                width=w,
                height=h,
                infonce_caption=infonce_caption,
            )
            if emit(row_c):
                added_c = 1
        if need_noul_pair:
            tmpl = rng.choice(noul_templates)
            bad_ans = neg_fn(ans)
            if bad_ans.strip().lower() != ans.strip().lower():
                r_pos = make_wave3_row(
                    uid=f"{uid_prefix}_np",
                    source=source,
                    benchmark=f"{benchmark}-Verify",
                    split="train",
                    question_type="noul",
                    task_name=task_noul,
                    bucket=bucket,
                    license_name=license_name,
                    question=tmpl.format(q=q_raw, cand=ans, claim=infonce_caption, claim_lower=_lower_first(infonce_caption)),
                    options_json=_NOUL_OPTIONS_CLAIM,
                    gold_key="true",
                    image_bytes=image_bytes,
                    width=w,
                    height=h,
                    infonce_caption=infonce_caption,
                )
                r_neg = make_wave3_row(
                    uid=f"{uid_prefix}_nn",
                    source=source,
                    benchmark=f"{benchmark}-Verify",
                    split="train",
                    question_type="noul",
                    task_name=task_noul,
                    bucket=bucket,
                    license_name=license_name,
                    question=tmpl.format(q=q_raw, cand=bad_ans, claim=f"{q_raw} {bad_ans}", claim_lower=_lower_first(f"{q_raw} {bad_ans}")),
                    options_json=_NOUL_OPTIONS_CLAIM,
                    gold_key="false",
                    image_bytes=image_bytes,
                    width=w,
                    height=h,
                    infonce_caption=None,
                )
                added_n = _emit_atomic_noul_pair(r_pos, r_neg)
        return added_c, added_n

    # ------------------------------------------------------------------
    # 1. A-OKVQA (Apache-2.0, train ONLY — fast local cache -> Shard 0!)
    # ------------------------------------------------------------------
    if target_aokvqa > 0:
        assert_commercial_clean_vision_source("HuggingFaceM4/A-OKVQA", "Apache-2.0", split="train")
        loc = _iter_local_records("HuggingFaceM4/A-OKVQA", "train", local_fixtures_dir)
        ds_aok = loc if loc is not None else load_dataset_with_backoff("HuggingFaceM4/A-OKVQA", split="train", streaming=False)
        aok_c_lim = target_aokvqa // 2
        aok_n_lim = target_aokvqa - aok_c_lim
        aok_c, aok_n = 0, 0
        ans_pool: list[str] = []
        for idx, ex in enumerate(ds_aok):
            if aok_c >= aok_c_lim and aok_n >= aok_n_lim:
                break
            q_raw = clean_text(ex.get("question"))
            choices = [clean_text(c) for c in (ex.get("choices") or ()) if clean_text(c)]
            try:
                gold_i = int(ex.get("correct_choice_idx"))
            except (TypeError, ValueError):
                continue
            if not q_raw or len(choices) < 2 or not (0 <= gold_i < len(choices)):
                continue
            ans = choices[gold_i]
            pil = _extract_pil_image(ex.get("image"))
            if pil is None:
                continue
            enc = _encode_safe(pil)
            if enc is None:
                continue
            ib, w, h = enc
            ans_pool.append(ans)
            if len(ans_pool) > 3000:
                ans_pool.pop(0)
            rats = parse_list_field(ex.get("rationales"))
            rat = clean_text(rats[0]) if rats else ""
            cap_pos = rat if len(rat) >= 16 else f"{q_raw} The visual answer is {ans}."

            if aok_c < aok_c_lim:
                dists = [c for j, c in enumerate(choices) if j != gold_i][:3]
                if len(dists) == 3:
                    opts_json, gold_key = build_mcq_options(ans, dists, rng)
                    row_c = make_wave3_row(
                        uid=f"r1_aokvqa_c_{idx}",
                        source="aokvqa_train_r1",
                        benchmark="A-OKVQA-RealV1",
                        split="train",
                        question_type="choice",
                        task_name="visual_reasoning_mcq",
                        bucket="vqa_mcq",
                        license_name="Apache-2.0",
                        question=format_natural_question(q_raw, rng),
                        options_json=opts_json,
                        gold_key=gold_key,
                        image_bytes=ib,
                        width=w,
                        height=h,
                        infonce_caption=cap_pos,
                    )
                    if emit(row_c):
                        aok_c += 1

            if aok_n + 2 <= aok_n_lim:
                wrong_cands = [c for j, c in enumerate(choices) if j != gold_i]
                bad_ans = rng.choice(wrong_cands) if wrong_cands else perturb_ocr_hard_negative(ans, ans_pool, rng)
                if bad_ans.lower() != ans.lower():
                    tmpl = rng.choice(_OCR_NOUL_TEMPLATES)
                    row_p = make_wave3_row(
                        uid=f"r1_aokvqa_np_{idx}",
                        source="aokvqa_train_r1",
                        benchmark="A-OKVQA-Verify-RealV1",
                        split="train",
                        question_type="noul",
                        task_name="visual_reasoning_verify",
                        bucket="claim_verify",
                        license_name="Apache-2.0",
                        question=tmpl.format(q=q_raw, cand=ans),
                        options_json=_NOUL_OPTIONS_CLAIM,
                        gold_key="true",
                        image_bytes=ib,
                        width=w,
                        height=h,
                        infonce_caption=cap_pos,
                    )
                    row_n = make_wave3_row(
                        uid=f"r1_aokvqa_nn_{idx}",
                        source="aokvqa_train_r1",
                        benchmark="A-OKVQA-Verify-RealV1",
                        split="train",
                        question_type="noul",
                        task_name="visual_reasoning_verify",
                        bucket="claim_verify",
                        license_name="Apache-2.0",
                        question=tmpl.format(q=q_raw, cand=bad_ans),
                        options_json=_NOUL_OPTIONS_CLAIM,
                        gold_key="false",
                        image_bytes=ib,
                        width=w,
                        height=h,
                        infonce_caption=None,
                    )
                    aok_n += _emit_atomic_noul_pair(row_p, row_n)
        print(f"[real-vision] A-OKVQA done: choice={aok_c}, noul={aok_n}", flush=True)

    # ------------------------------------------------------------------
    # 2. DocVQA (MIT, pixparse/docvqa-single-page-questions train ONLY)
    # ------------------------------------------------------------------
    if target_docvqa > 0:
        assert_commercial_clean_vision_source("pixparse/docvqa-single-page-questions", "MIT", split="train")
        loc = _iter_local_records("pixparse/docvqa-single-page-questions", "train", local_fixtures_dir)
        ds_doc = (
            loc
            if loc is not None
            else load_dataset_with_backoff("pixparse/docvqa-single-page-questions", split="train", streaming=True)
        )
        skip_offset = 0 if loc is not None else 10000
        doc_c_lim = target_docvqa // 2
        doc_n_lim = target_docvqa - doc_c_lim
        doc_c, doc_n = 0, 0
        doc_pool: list[str] = []
        for idx, ex in enumerate(ds_doc):
            if doc_c >= doc_c_lim and doc_n >= doc_n_lim:
                break
            if str(ex.get("data_split", "train")).strip().lower() != "train":
                rejected_counts["non_train_split_excluded"] += 1
                continue
            if idx < skip_offset:
                continue
            ans = pick_majority_answer(parse_list_field(ex.get("answers")))
            q_raw = clean_text(ex.get("question"))
            if not ans or not q_raw or len(ans) > 64:
                continue
            pil = _extract_pil_image(ex.get("image"))
            if pil is None:
                continue
            enc = _encode_safe(pil, min_side_floor=512)
            if enc is None:
                continue
            ib, w, h = enc
            doc_pool.append(ans)
            if len(doc_pool) > 4000:
                doc_pool.pop(0)
            ac, an = _emit_qa_and_atomic_noul(
                uid_prefix=f"r1_docvqa_{idx}",
                source="docvqa_train_r1",
                benchmark="DocVQA-RealV1",
                bucket="D_highres_ocr",
                license_name="MIT",
                task_choice="document_ocr_mcq",
                task_noul="document_ocr_verify",
                q_raw=q_raw,
                ans=ans,
                image_bytes=ib,
                w=w,
                h=h,
                need_choice=(doc_c < doc_c_lim),
                need_noul_pair=(doc_n + 2 <= doc_n_lim),
                noul_templates=_OCR_NOUL_TEMPLATES,
                neg_fn=lambda a: perturb_ocr_hard_negative(a, doc_pool, rng),
                infonce_caption=f"Document page where '{q_raw}' states '{ans}'.",
            )
            doc_c += ac
            doc_n += an
        print(f"[real-vision] DocVQA done: choice={doc_c}, noul={doc_n}", flush=True)

    # ------------------------------------------------------------------
    # 3. TextVQA_train (CC-BY-4.0, train ONLY, disjoint from Wave 2/3)
    # ------------------------------------------------------------------
    if target_textvqa > 0:
        assert_commercial_clean_vision_source("Multimodal-Fatima/TextVQA_train", "CC-BY-4.0", split="train")
        loc = _iter_local_records("Multimodal-Fatima/TextVQA_train", "train", local_fixtures_dir)
        ds_txt = (
            loc
            if loc is not None
            else load_dataset_with_backoff("Multimodal-Fatima/TextVQA_train", split="train", streaming=True)
        )
        skip_offset = 0 if loc is not None else 12000
        txt_c_lim = target_textvqa // 2
        txt_n_lim = target_textvqa - txt_c_lim
        txt_c, txt_n = 0, 0
        txt_pool: list[str] = []
        for idx, ex in enumerate(ds_txt):
            if txt_c >= txt_c_lim and txt_n >= txt_n_lim:
                break
            if idx < skip_offset:
                continue
            ans = pick_majority_answer(parse_list_field(ex.get("answers")))
            q_raw = clean_text(ex.get("question"))
            if not ans or not q_raw or len(ans) > 64 or ans.lower() in {"yes", "no"}:
                continue
            pil = _extract_pil_image(ex.get("image"))
            if pil is None:
                continue
            enc = _encode_safe(pil)
            if enc is None:
                continue
            ib, w, h = enc
            txt_pool.append(ans)
            if len(txt_pool) > 4000:
                txt_pool.pop(0)
            ac, an = _emit_qa_and_atomic_noul(
                uid_prefix=f"r1_textvqa_{idx}",
                source="textvqa_train_r1",
                benchmark="TextVQA-RealV1",
                bucket="D_highres_ocr",
                license_name="CC-BY-4.0",
                task_choice="scene_text_ocr_mcq",
                task_noul="scene_text_ocr_verify",
                q_raw=q_raw,
                ans=ans,
                image_bytes=ib,
                w=w,
                h=h,
                need_choice=(txt_c < txt_c_lim),
                need_noul_pair=(txt_n + 2 <= txt_n_lim),
                noul_templates=_OCR_NOUL_TEMPLATES,
                neg_fn=lambda a: perturb_ocr_hard_negative(a, txt_pool, rng),
                infonce_caption=f"Photo with visible text where '{q_raw}' reads '{ans}'.",
            )
            txt_c += ac
            txt_n += an
        print(f"[real-vision] TextVQA done: choice={txt_c}, noul={txt_n}", flush=True)

    # ------------------------------------------------------------------
    # 4. ChartQA (MIT, split="train" ONLY — NEVER test/val)
    # ------------------------------------------------------------------
    if target_chartqa > 0:
        assert_commercial_clean_vision_source("HuggingFaceM4/ChartQA", "MIT", split="train")
        loc = _iter_local_records("HuggingFaceM4/ChartQA", "train", local_fixtures_dir)
        ds_chart = (
            loc
            if loc is not None
            else load_dataset_with_backoff("HuggingFaceM4/ChartQA", split="train", streaming=True)
        )
        skip_offset = 0 if loc is not None else 4500
        ch_c_lim = target_chartqa // 2
        ch_n_lim = target_chartqa - ch_c_lim
        ch_c, ch_n = 0, 0
        chart_pool: list[str] = []
        for idx, ex in enumerate(ds_chart):
            if ch_c >= ch_c_lim and ch_n >= ch_n_lim:
                break
            if idx < skip_offset:
                continue
            q_raw = clean_text(ex.get("query") or ex.get("question"))
            lbls = parse_list_field(ex.get("label"))
            ans = clean_text(lbls[0]) if lbls else ""
            if not q_raw or not ans or len(ans) > 64:
                continue
            pil = _extract_pil_image(ex.get("image"))
            if pil is None:
                continue
            enc = _encode_safe(pil)
            if enc is None:
                continue
            ib, w, h = enc
            chart_pool.append(ans)
            if len(chart_pool) > 3000:
                chart_pool.pop(0)
            ac, an = _emit_qa_and_atomic_noul(
                uid_prefix=f"r1_chartqa_{idx}",
                source="chartqa_train_r1",
                benchmark="ChartQA-Train-RealV1",
                bucket="D_highres_ocr",
                license_name="MIT",
                task_choice="chart_reading_mcq",
                task_noul="chart_reading_verify",
                q_raw=q_raw,
                ans=ans,
                image_bytes=ib,
                w=w,
                h=h,
                need_choice=(ch_c < ch_c_lim),
                need_noul_pair=(ch_n + 2 <= ch_n_lim),
                noul_templates=_OCR_NOUL_TEMPLATES,
                neg_fn=lambda a: perturb_ocr_hard_negative(a, chart_pool, rng),
                infonce_caption=f"Chart showing '{q_raw}' with value '{ans}'.",
            )
            ch_c += ac
            ch_n += an
        print(f"[real-vision] ChartQA-train done: choice={ch_c}, noul={ch_n}", flush=True)

    # ------------------------------------------------------------------
    # 5. TallyQA (MIT via the_cauldron): Exact Counting
    # ------------------------------------------------------------------
    if target_tallyqa > 0:
        assert_commercial_clean_vision_source("HuggingFaceM4/the_cauldron:tallyqa", "MIT", split="train")
        loc = _iter_local_records("HuggingFaceM4/the_cauldron", "tallyqa", local_fixtures_dir)
        ds_tal = (
            loc
            if loc is not None
            else load_dataset_with_backoff("HuggingFaceM4/the_cauldron", "tallyqa", split="train", streaming=True)
        )
        skip_offset = 0 if loc is not None else 10000
        tal_c_lim = target_tallyqa // 2
        tal_n_lim = target_tallyqa - tal_c_lim
        tal_c, tal_n = 0, 0
        for idx, ex in enumerate(ds_tal):
            if tal_c >= tal_c_lim and tal_n >= tal_n_lim:
                break
            if idx < skip_offset:
                continue
            imgs = ex.get("images") or []
            texts = ex.get("texts") or []
            if not imgs or not texts:
                continue
            pil = _extract_pil_image(imgs[0])
            if pil is None:
                continue
            enc = _encode_safe(pil)
            if enc is None:
                continue
            ib, w, h = enc
            for t_idx, turn in enumerate(texts[:2]):
                if tal_c >= tal_c_lim and tal_n >= tal_n_lim:
                    break
                q_raw = clean_text(str(turn.get("user", "")).split("\n")[0])
                ans = clean_text(str(turn.get("assistant", "")).rstrip("."))
                if not q_raw or not ans.isdigit():
                    continue
                val = int(ans)
                if val > 15:
                    continue
                ac, an = _emit_qa_and_atomic_noul(
                    uid_prefix=f"r1_tally_{idx}_{t_idx}",
                    source="cauldron_tallyqa_r1",
                    benchmark="TallyQA-RealV1",
                    bucket="C_exact_counting",
                    license_name="MIT",
                    task_choice="exact_counting_mcq",
                    task_noul="exact_counting_verify",
                    q_raw=q_raw,
                    ans=str(val),
                    image_bytes=ib,
                    w=w,
                    h=h,
                    need_choice=(tal_c < tal_c_lim),
                    need_noul_pair=(tal_n + 2 <= tal_n_lim),
                    noul_templates=_COUNT_NOUL_TEMPLATES,
                    neg_fn=lambda a: str(perturb_count_hard_negative(int(a), rng)),
                    infonce_caption=f"Image counting scene: {q_raw} There are exactly {val}.",
                )
                tal_c += ac
                tal_n += an
        print(f"[real-vision] TallyQA done: choice={tal_c}, noul={tal_n}", flush=True)

    # ------------------------------------------------------------------
    # 6. Dense & Scene-Text Captions (textcaps + localized_narratives, CC-BY-4.0)
    # ------------------------------------------------------------------
    if target_captions > 0:
        cap_sources = [
            ("textcaps", "cauldron_textcaps_r1", "TextCaps-RealV1", "CC-BY-4.0", target_captions // 2),
            (
                "localized_narratives",
                "cauldron_locnar_r1",
                "LocalizedNarratives-RealV1",
                "CC-BY-4.0",
                target_captions - target_captions // 2,
            ),
        ]
        caption_pool: list[str] = []
        for cfg_name, src_name, bench_name, lic_name, sub_target in cap_sources:
            assert_commercial_clean_vision_source(f"HuggingFaceM4/the_cauldron:{cfg_name}", lic_name, split="train")
            loc = _iter_local_records("HuggingFaceM4/the_cauldron", cfg_name, local_fixtures_dir)
            ds_cap = (
                loc
                if loc is not None
                else load_dataset_with_backoff("HuggingFaceM4/the_cauldron", cfg_name, split="train", streaming=True)
            )
            skip_offset = 0 if loc is not None else 10000
            sub_c_lim = sub_target // 3
            sub_n_lim = sub_target - sub_c_lim
            sub_c, sub_n = 0, 0
            for idx, ex in enumerate(ds_cap):
                if sub_c >= sub_c_lim and sub_n >= sub_n_lim:
                    break
                if idx < skip_offset:
                    continue
                imgs = ex.get("images") or []
                texts = ex.get("texts") or []
                if not imgs or not texts:
                    continue
                pil = _extract_pil_image(imgs[0])
                if pil is None:
                    continue
                enc = encode_image_jpeg(pil, max_side_cap=1024)
                if enc is None:
                    continue
                ib, w, h = enc
                cap = clean_text(texts[0].get("assistant", ""))
                if len(cap) < 20 or len(cap) > 280:
                    continue
                caption_pool.append(cap)
                if len(caption_pool) > 3000:
                    caption_pool.pop(0)
                if len(caption_pool) < 8:
                    continue
                if sub_c < sub_c_lim:
                    dists = [
                        c
                        for c in rng.sample(caption_pool[:-1], k=min(3, len(caption_pool) - 1))
                        if c.lower() != cap.lower()
                    ]
                    if len(dists) == 3:
                        opts_json, gold_key = build_mcq_options(cap, dists, rng)
                        row_c = make_wave3_row(
                            uid=f"r1_{cfg_name}_c_{idx}",
                            source=src_name,
                            benchmark=bench_name,
                            split="train",
                            question_type="choice",
                            task_name="dense_caption_match_mcq",
                            bucket="E_dense_caption",
                            license_name=lic_name,
                            question="Look closely at this photograph. Which description accurately depicts the scene?",
                            options_json=opts_json,
                            gold_key=gold_key,
                            image_bytes=ib,
                            width=w,
                            height=h,
                            infonce_caption=cap,
                        )
                        if emit(row_c):
                            sub_c += 1
                if sub_n + 2 <= sub_n_lim:
                    neg_cap = rng.choice(caption_pool[:-1])
                    if neg_cap.lower() != cap.lower():
                        tmpl = rng.choice(_CAPTION_NOUL_TEMPLATES)
                        r_pos = make_wave3_row(
                            uid=f"r1_{cfg_name}_np_{idx}",
                            source=src_name,
                            benchmark=f"{bench_name}-Verify",
                            split="train",
                            question_type="noul",
                            task_name="dense_caption_verify",
                            bucket="E_dense_caption",
                            license_name=lic_name,
                            question=tmpl.format(claim=cap),
                            options_json=_NOUL_OPTIONS_CLAIM,
                            gold_key="true",
                            image_bytes=ib,
                            width=w,
                            height=h,
                            infonce_caption=cap,
                        )
                        r_neg = make_wave3_row(
                            uid=f"r1_{cfg_name}_nn_{idx}",
                            source=src_name,
                            benchmark=f"{bench_name}-Verify",
                            split="train",
                            question_type="noul",
                            task_name="dense_caption_verify",
                            bucket="E_dense_caption",
                            license_name=lic_name,
                            question=tmpl.format(claim=neg_cap),
                            options_json=_NOUL_OPTIONS_CLAIM,
                            gold_key="false",
                            image_bytes=ib,
                            width=w,
                            height=h,
                            infonce_caption=None,
                        )
                        sub_n += _emit_atomic_noul_pair(r_pos, r_neg)
            print(f"[real-vision] {cfg_name} done: choice={sub_c}, noul={sub_n}", flush=True)

    writer.close()
    return finalize_real_vision_manifest_and_firewall(
        out_dir,
        firewall_path=firewall_path,
        seed=seed,
        rejected_counts=dict(rejected_counts),
        six_fw=six_fw,
        six_seed_counts=six_seed_counts,
        ood_raw_hashes=ood_raw_hashes,
        ood_pixel_hashes=ood_pixel_hashes,
        prior_dedup_count=prior_dedup_count,
    )


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Build firewall-certified real_vision_vqa_ocr_v1 pack.")
    ap.add_argument("--out-dir", "--output-dir", dest="out_dir", type=Path, required=True)
    ap.add_argument("--firewall", "--firewall-path", dest="firewall", type=Path, default=DEFAULT_FIREWALL_PATH)
    ap.add_argument("--fixed1k-path", type=Path, default=DEFAULT_FIXED1K_PATH)
    ap.add_argument("--eval-cal-dir", type=Path, default=DEFAULT_EVAL_CAL_DIR)
    ap.add_argument("--extra-six-gram-eval", type=Path, nargs="*", default=())
    ap.add_argument("--sealed-box-images-dir", type=Path, default=DEFAULT_SEALED_BOX_DIR)
    ap.add_argument("--prior-pack-dirs", type=Path, nargs="*", default=(DEFAULT_WAVE2_DIR, DEFAULT_WAVE3_DIR))
    ap.add_argument("--local-fixtures-dir", type=Path, default=None)
    ap.add_argument("--seed", type=int, default=DEFAULT_SEED)
    ap.add_argument("--max-shard-mb", type=int, default=80)
    ap.add_argument("--target-aokvqa", type=int, default=14000)
    ap.add_argument("--target-docvqa", type=int, default=8000)
    ap.add_argument("--target-textvqa", type=int, default=8000)
    ap.add_argument("--target-chartqa", type=int, default=6000)
    ap.add_argument("--target-tallyqa", type=int, default=4000)
    ap.add_argument("--target-captions", type=int, default=4000)
    return ap.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    res = build_real_vision_vqa_ocr_v1_pack(
        out_dir=args.out_dir.expanduser(),
        firewall_path=args.firewall.expanduser(),
        fixed1k_path=args.fixed1k_path,
        eval_cal_dir=args.eval_cal_dir,
        extra_eval_paths=args.extra_six_gram_eval,
        sealed_box_images_dir=args.sealed_box_images_dir,
        prior_pack_dirs=args.prior_pack_dirs,
        local_fixtures_dir=args.local_fixtures_dir,
        seed=int(args.seed),
        max_shard_mb=int(args.max_shard_mb),
        target_aokvqa=int(args.target_aokvqa),
        target_docvqa=int(args.target_docvqa),
        target_textvqa=int(args.target_textvqa),
        target_chartqa=int(args.target_chartqa),
        target_tallyqa=int(args.target_tallyqa),
        target_captions=int(args.target_captions),
    )
    print(json.dumps(res["manifest"], indent=2))
    if res["firewall_receipt"]["verdict"] != "GO":
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
