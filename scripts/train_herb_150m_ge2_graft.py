#!/usr/bin/env python3
"""Two-Stage Offline Trainer & Holdout Audit CLI for ``Herb-150M + EG2`` Single-Checkpoint Graft (`HER-69`).

Trains ``Herb150mGe2Graft`` across two zero-text-drift stages:
  1. ``stage1_projector``: trains ``vision_proj``, ``audio_proj``, boundary token embeddings,
     and ``SpatialBoxHeadV3`` while keeping ``Herb-150M v1.1.4`` base trunk + ``HybridSetAttentionHead``
     + ``ModalityLoRALinear`` frozen.
  2. ``stage2_modality_lora``: unfreezes ``ModalityLoRALinear`` (``lora_A``/``lora_B`` across all 24
     layers, active ONLY when ``has_media=True``) alongside projectors & ``box_head`` (with optional
     ``--no-freeze-vision-encoder`` / ``--no-freeze-audio-encoder``), while keeping ALL
     ``Herb-150M`` base trunk weights & decision head permanently ``requires_grad=False``.

Pure-text invariance invariant: ``has_media=False`` requests bypass all modal towers and run
with ``modality_lora_context(active=False)``, guaranteeing exact ``0.000000`` max abs diff vs
``Herb-150M v1.1.4`` across training and export.

Zero-torch contract: ``--plan-only`` and ``--preflight-audit`` never import PyTorch.
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import hmac
import io
import json
import math
import os
import random
import re
import sys
import time
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

_REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(_REPO_ROOT / "src"), str(_REPO_ROOT / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from testforge.eval.eval_firewall import check_source_path_and_split  # noqa: E402
from testforge.training.qwen4_kd_recipe import (  # noqa: E402
    ARM2G_OMNI_BASELINES,
    DEFAULT_EG2_VQA_CERT_MANIFEST_PATHS,
    DEFAULT_QWEN4_50K_DIR,
    HERB150M_PROD_BASELINES,
    _extract_row_image_payloads,
    _maybe_json_mapping,
    add_holdout_firewall_args,
    build_mandatory_holdout_probe_from_args,
    build_preflight_audit_report,
    classify_row_exclusion,
    load_qwen4_kd_parquet_rows,
    resolve_configured_holdout_specs,
    resolve_parquet_files,
)

DEFAULT_VQA_KD_PARQUET = DEFAULT_QWEN4_50K_DIR / "qwen4_35b_a3b_vqa_25k.parquet"


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Herb-150M + EG2 Single-Checkpoint Graft Trainer (HER-69)")
    p.add_argument("--stage", choices=("all", "stage1_projector", "stage2_modality_lora", "stage2_lora"), default="all")
    p.add_argument("--herb150m-dir", type=str, default="ericlewis/herb-150m")
    p.add_argument("--eg2-dir", type=str, default="google/embeddinggemma-2")
    p.add_argument("--eg2-proc-dir", type=str, default=None, help="Optional dir/repo for EG2 AutoProcessor.")
    p.add_argument("--init-ckpt", type=Path, default=None, help="Optional existing Herb150mGe2Graft checkpoint dir.")
    p.add_argument("--out-dir", type=Path, default=Path("/tmp/herb_150m_ge2_graft_out"))

    p.add_argument("--vqa-kd-parquet", type=Path, action="append", default=[], help="VQA KD Parquet file/dir/glob.")
    p.add_argument("--photo-box-parquet", type=Path, action="append", default=[], help="Photo Box Parquet file/dir/glob.")
    p.add_argument(
        "--photo-box-dev-parquet",
        type=Path,
        default=None,
        help="Optional pre-split Photo Box dev Parquet (verified strictly scene/hash-disjoint from train).",
    )
    p.add_argument(
        "--photo-box-dev-out",
        type=Path,
        default=None,
        help="Optional output path to write carved scene/hash-disjoint Photo Box dev Parquet.",
    )
    p.add_argument("--photo-box-dev-pos", type=int, default=120, help="Target present count for carved Photo Box dev split.")
    p.add_argument("--photo-box-dev-neg", type=int, default=80, help="Target absent count for carved Photo Box dev split.")
    p.add_argument("--multi-image-parquet", type=Path, action="append", default=[], help="Multi-Image Box/VQA Parquet.")
    p.add_argument("--audio-parquet", type=Path, action="append", default=[], help="Audio Sealed-clean train Parquet.")
    p.add_argument("--val-parquet", type=Path, default=None, help="Optional held-out val Parquet for logging/SHA.")

    p.add_argument("--disagreement-policy", choices=("wclip", "keep_all", "require_agree", "gold_fallback"), default="wclip")
    p.add_argument("--min-valid-mass", type=float, default=0.95)
    p.add_argument("--max-rows-per-stream", type=int, default=0, help="0 = keep all admitted rows.")

    p.add_argument("--stage1-steps", type=int, default=400)
    p.add_argument("--stage2-steps", type=int, default=800)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--grad-accum", type=int, default=4)
    p.add_argument("--max-seq-len", type=int, default=1536)
    p.add_argument("--lr-proj", type=float, default=1e-3)
    p.add_argument("--lr-box", type=float, default=5e-4)
    p.add_argument("--lr-mm-head", type=float, default=2e-4)
    p.add_argument("--lr-lora", type=float, default=2e-4)
    p.add_argument("--lr-encoder", type=float, default=1e-5)
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--lora-rank", type=int, default=32)
    p.add_argument("--lora-alpha", type=float, default=32.0)
    p.add_argument("--has-mm-head", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--box-absent-conf-weight", type=float, default=2.5)
    p.add_argument("--noul-polarity-weight", type=float, default=0.15)
    p.add_argument("--option-perm-weight", type=float, default=0.15)
    p.add_argument("--kd-tau", type=float, default=1.4)
    p.add_argument("--kd-weight", type=float, default=0.5)
    p.add_argument("--brier-weight", type=float, default=0.5)

    p.add_argument(
        "--freeze-vision-encoder",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Keep gemma4_vision frozen (pass --no-freeze-vision-encoder to co-adapt).",
    )
    p.add_argument(
        "--freeze-audio-encoder",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Keep gemma4_audio frozen (pass --no-freeze-audio-encoder to co-adapt).",
    )
    p.add_argument("--seed", type=int, default=20261205)
    p.add_argument("--log-every", type=int, default=25)
    p.add_argument("--save-every", type=int, default=200)
    p.add_argument("--plan-only", action="store_true", default=False, help="Print zero-GPU execution plan and exit 0.")

    add_holdout_firewall_args(p, default_cert_manifests=DEFAULT_EG2_VQA_CERT_MANIFEST_PATHS)
    return p


def _normalize_stage(stage: str) -> list[str]:
    s = str(stage).strip().lower()
    if s == "all":
        return ["stage1_projector", "stage2_modality_lora"]
    if s in ("stage2_lora", "stage2_modality_lora"):
        return ["stage2_modality_lora"]
    if s == "stage1_projector":
        return ["stage1_projector"]
    raise ValueError(f"Unsupported stage: {stage!r}")


def audit_generic_multimodal_parquet(
    patterns: Sequence[str | Path],
    *,
    stream_name: str,
    max_rows: int = 0,
    seed: int = 20261205,
    blocked_eval_index: Any | None = None,
    blocked_ids: Iterable[str] | None = None,
    blocked_hashes: Iterable[str] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Fail-closed Parquet loader + holdout firewall audit for box / multi-image / audio streams."""
    import pyarrow.parquet as pq
    from testforge.training.qwen4_kd_recipe import _build_capped_by_source, _per_source_summary_maps

    files = resolve_parquet_files(patterns)
    if not files:
        raise FileNotFoundError(f"No Parquet files matched for {stream_name}: {[str(x) for x in patterns]}")

    dropped_by_reason: collections.Counter[str] = collections.Counter()
    by_source_drops: dict[str, collections.Counter[str]] = {}
    before_cap_counts: collections.Counter[str] = collections.Counter()
    candidates: list[tuple[str, dict[str, Any]]] = []

    for fp in files:
        ok_path, path_reason = check_source_path_and_split(fp, split=None)
        if not ok_path:
            raise ValueError(f"Blocked {stream_name} Parquet path ({fp}): {path_reason}")
        pf = pq.ParquetFile(str(fp))
        for batch in pf.iter_batches(batch_size=2048):
            for raw in batch.to_pylist():
                excluded, excl_reason, src_label = classify_row_exclusion(
                    raw,
                    blocked_eval_index=blocked_eval_index,
                    blocked_ids=blocked_ids,
                    blocked_hashes=blocked_hashes,
                    base_dir=fp.parent,
                )
                by_source_drops.setdefault(src_label, collections.Counter())
                if excluded:
                    r_key = str(excl_reason or "excluded")
                    by_source_drops[src_label][r_key] += 1
                    dropped_by_reason[r_key] += 1
                    continue
                before_cap_counts[src_label] += 1
                row = dict(raw)
                row["_pack_dir"] = str(fp.parent)
                if "cot_trace" in row:
                    row["cot_trace"] = ""
                candidates.append((src_label, row))

    pre_cap = len(candidates)
    if int(max_rows) > 0 and len(candidates) > int(max_rows):
        rng = random.Random(int(seed))
        rng.shuffle(candidates)
        candidates = candidates[: int(max_rows)]

    after_cap_counts = collections.Counter(src for src, _ in candidates)
    admitted_rows = [row for _, row in candidates]
    by_source_out = _build_capped_by_source(
        by_source_drops=by_source_drops,
        before_cap_counts=before_cap_counts,
        after_cap_counts=after_cap_counts,
    )
    audit: dict[str, Any] = {
        "files": [str(f) for f in files],
        "admitted": len(admitted_rows),
        "admitted_before_cap": pre_cap,
        "admitted_after_cap": len(admitted_rows),
        "dropped_by_cap": pre_cap - len(admitted_rows),
        "dropped": int(sum(dropped_by_reason.values())),
        "dropped_by_reason": dict(sorted(dropped_by_reason.items())),
        **_per_source_summary_maps(by_source_out),
        "by_source": by_source_out,
    }
    return admitted_rows, audit


def _collect_audited_streams(args: argparse.Namespace, fw_probe: Any) -> dict[str, Any]:
    """Load and audit all configured streams (`vqa_kd`, `photo_box`, `multi_image`, `audio`)."""
    vqa_patterns = list(args.vqa_kd_parquet) if args.vqa_kd_parquet else [DEFAULT_VQA_KD_PARQUET]
    unprotected = bool(args.allow_unprotected_no_firewall)
    gate_failures: list[str] = []
    input_files: list[str] = []
    stream_audits: dict[str, dict[str, Any] | None] = {}
    stream_rows: dict[str, list[dict[str, Any]]] = {}

    if resolve_parquet_files(vqa_patterns):
        rows_vqa, audit_vqa = load_qwen4_kd_parquet_rows(
            vqa_patterns,
            modality="vision",
            disagreement_policy=args.disagreement_policy,
            min_valid_mass=args.min_valid_mass,
            max_rows=args.max_rows_per_stream,
            seed=args.seed,
            blocked_eval_index=fw_probe,
            blocked_ids=args.blocked_id,
            blocked_hashes=args.blocked_hash,
        )
        stream_rows["vqa_kd"] = rows_vqa
        stream_audits["vqa_kd"] = audit_vqa
        input_files.extend(audit_vqa["files"])
        if not rows_vqa:
            gate_failures.append("zero_vqa_kd_rows_survived_exclusion")
    elif not unprotected and not (args.photo_box_parquet or args.multi_image_parquet or args.audio_parquet):
        raise FileNotFoundError(f"No VQA KD Parquet files matched: {[str(x) for x in vqa_patterns]}")
    else:
        stream_rows["vqa_kd"] = []
        stream_audits["vqa_kd"] = None
        if not (args.photo_box_parquet or args.multi_image_parquet or args.audio_parquet):
            gate_failures.append("missing_vqa_kd_parquet_files")

    for name, pats in (
        ("photo_box", args.photo_box_parquet),
        ("multi_image", args.multi_image_parquet),
        ("audio", args.audio_parquet),
    ):
        if not pats:
            stream_rows[name] = []
            stream_audits[name] = None
            continue
        if resolve_parquet_files(pats):
            r_list, a_dict = audit_generic_multimodal_parquet(
                pats,
                stream_name=name,
                max_rows=args.max_rows_per_stream,
                seed=args.seed,
                blocked_eval_index=fw_probe,
                blocked_ids=args.blocked_id,
                blocked_hashes=args.blocked_hash,
            )
            stream_rows[name] = r_list
            stream_audits[name] = a_dict
            input_files.extend(a_dict["files"])
            if not r_list:
                gate_failures.append(f"zero_{name}_rows_survived_exclusion")
        elif not unprotected:
            raise FileNotFoundError(f"No {name} Parquet files matched: {[str(x) for x in pats]}")
        else:
            stream_rows[name] = []
            stream_audits[name] = None
            gate_failures.append(f"missing_{name}_parquet_files")

    if args.val_parquet is not None and Path(args.val_parquet).expanduser().is_file():
        input_files.append(str(Path(args.val_parquet).expanduser()))

    return {
        "stream_rows": stream_rows,
        "stream_audits": stream_audits,
        "input_files": input_files,
        "gate_failures": gate_failures,
    }


def _build_plan_dict(args: argparse.Namespace) -> dict[str, Any]:
    stages = _normalize_stage(args.stage)
    vqa_pats = [str(x) for x in (args.vqa_kd_parquet or [DEFAULT_VQA_KD_PARQUET])]
    holdout_specs = {k: str(v) for k, v in resolve_configured_holdout_specs(args).items()}
    return {
        "schema_version": "herb.herb150m_ge2_graft_plan.v1",
        "stages": stages,
        "herb150m_dir": args.herb150m_dir,
        "eg2_dir": args.eg2_dir,
        "out_dir": str(args.out_dir),
        "single_checkpoint_format": "config.json + unified model.safetensors",
        "pure_text_invariant": {
            "has_media_false": "0 modal encoder calls + modality_lora_context(active=False)",
            "expected_max_abs_diff_vs_herb150m": 0.0,
            "permanently_frozen_modules": ["backbone base trunk", "head (HybridSetAttentionHead)", "text cal_a/cal_b"],
        },
        "stage_config": {
            "stage1_projector": {
                "steps": int(args.stage1_steps),
                "trainable": ["vision_proj", "audio_proj", "img/aud boundary embeds", "box_head"]
                + (["mm_head"] if args.has_mm_head else []),
            },
            "stage2_modality_lora": {
                "steps": int(args.stage2_steps),
                "lora_rank": int(args.lora_rank),
                "lora_alpha": float(args.lora_alpha),
                "trainable": ["ModalityLoRALinear (lora_A/lora_B)", "vision_proj", "audio_proj", "box_head"]
                + (["mm_head"] if args.has_mm_head else [])
                + ([] if args.freeze_vision_encoder else ["gemma4_vision"])
                + ([] if args.freeze_audio_encoder else ["gemma4_audio"]),
            },
        },
        "regularizers": {
            "noul_polarity_weight": float(args.noul_polarity_weight),
            "option_perm_weight": float(args.option_perm_weight),
            "disagreement_policy": args.disagreement_policy,
            "kd_tau": float(args.kd_tau),
            "box_absent_conf_weight": float(args.box_absent_conf_weight),
            "box_donor_swap_enabled": False,
        },
        "streams": {
            "vqa_kd_parquet": vqa_pats,
            "photo_box_parquet": [str(x) for x in args.photo_box_parquet],
            "photo_box_dev_parquet": str(args.photo_box_dev_parquet) if args.photo_box_dev_parquet else None,
            "photo_box_dev_out": str(args.photo_box_dev_out) if args.photo_box_dev_out else None,
            "multi_image_parquet": [str(x) for x in args.multi_image_parquet],
            "audio_parquet": [str(x) for x in args.audio_parquet],
        },
        "holdout_firewall_specs": holdout_specs,
        "baselines": {
            "herb150m_prod": HERB150M_PROD_BASELINES,
            "arm2g_omni": ARM2G_OMNI_BASELINES,
        },
    }


_PHOTO_FAMILY_META_KEYS = (
    "coco_image_id",
    "scene_coco_id",
    "scene_id",
    "image_id",
    "family_id",
    "scene_family_id",
    "source_image_id",
    "group_id",
)
_COCO_12DIGIT_RE = re.compile(r"0\d{11}")


def _resolve_photo_media_path(raw_path: Any, rel_path: Any, base_dir: Path | None) -> Path | None:
    if raw_path:
        p = Path(str(raw_path))
        if p.is_file():
            return p
        if base_dir is not None:
            for cand in (
                base_dir / str(rel_path or ""),
                base_dir / p,
                base_dir / "images" / p.name,
            ):
                if str(cand) and cand.is_file():
                    return cand
    if rel_path and base_dir is not None:
        cand = base_dir / str(rel_path)
        if cand.is_file():
            return cand
    return None


def extract_photo_scene_identity(
    row: Mapping[str, Any],
    *,
    base_dir: Path | None = None,
) -> dict[str, Any]:
    """Extract scene/COCO family keys and exact media SHA256s for zero-leak train/dev/cert partitioning."""
    eff_base = Path(str(row["_pack_dir"])) if row.get("_pack_dir") else base_dir
    img_b, img_p, img_bl, img_pl = _extract_row_image_payloads(row, pack_dir=eff_base)

    family_keys: set[str] = set()
    media_sha256s: set[str] = set()
    resolved_scene_paths: set[str] = set()

    # 1. Explicit scene / COCO / family metadata on top-level row or nested meta mappings
    sources: list[Mapping[str, Any]] = [row]
    for mk in ("meta", "metadata", "meta_json", "source_meta"):
        parsed = _maybe_json_mapping(row.get(mk))
        if isinstance(parsed, Mapping):
            sources.append(parsed)
    for src in sources:
        for fk in _PHOTO_FAMILY_META_KEYS:
            val = src.get(fk)
            if val is not None and str(val).strip() != "":
                sval = str(val).strip()
                norm_k = "coco_id" if "coco" in fk else fk
                family_keys.add(f"{norm_k}:{sval}")

    # 2. Inline image byte digests
    raw_bytes_seq = list(img_bl) if img_bl else ([img_b] if img_b is not None else [])
    scene_sha256 = ""
    for idx, raw_bytes in enumerate(raw_bytes_seq):
        digest = hashlib.sha256(raw_bytes).hexdigest()
        media_sha256s.add(digest)
        if idx == 0 and not scene_sha256:
            scene_sha256 = digest

    # 3. Path-referenced scene / exemplar files (supports both Parquet image_paths and cert manifest JSONL)
    path_specs: list[tuple[Any, Any]] = [(p, None) for p in (img_pl or ([img_p] if img_p is not None else []))]
    if row.get("scene_path") or row.get("scene_rel"):
        path_specs.insert(0, (row.get("scene_path"), row.get("scene_rel")))
    if row.get("exemplar_path") or row.get("exemplar_rel"):
        path_specs.append((row.get("exemplar_path"), row.get("exemplar_rel")))

    seen_path_strs: set[str] = set()
    for p_idx, (raw_p, rel_p) in enumerate(path_specs):
        if not raw_p and not rel_p:
            continue
        resolved = _resolve_photo_media_path(raw_p, rel_p, eff_base)
        target_p = resolved if resolved is not None else Path(str(raw_p or rel_p))
        if _COCO_12DIGIT_RE.fullmatch(target_p.stem):
            family_keys.add(f"coco_id:{target_p.stem}")
        canon_p = str(resolved.resolve()) if resolved is not None else str(raw_p or rel_p)
        if canon_p in seen_path_strs:
            continue
        seen_path_strs.add(canon_p)
        if p_idx == 0 and canon_p:
            resolved_scene_paths.add(canon_p)
            family_keys.add(f"scene_path:{canon_p}")
        if resolved is not None:
            digest = hashlib.sha256(resolved.read_bytes()).hexdigest()
            media_sha256s.add(digest)
            if p_idx == 0 and not scene_sha256:
                scene_sha256 = digest

    if scene_sha256:
        family_keys.add(f"scene_sha:{scene_sha256}")

    row_id = str(row.get("id") or row.get("case_id") or "").strip()
    if not family_keys and row_id:
        family_keys.add(f"row_id:{row_id}")

    return {
        "row_id": row_id,
        "scene_sha256": scene_sha256,
        "family_keys": family_keys,
        "media_sha256s": media_sha256s,
        "resolved_scene_paths": resolved_scene_paths,
    }


def verify_photo_split_disjointness(
    rows_a: Sequence[Mapping[str, Any]],
    rows_b: Sequence[Mapping[str, Any]],
    *,
    name_a: str = "split_a",
    name_b: str = "split_b",
    base_dir_a: Path | None = None,
    base_dir_b: Path | None = None,
    raise_on_overlap: bool = True,
) -> dict[str, Any]:
    """Verify strict zero overlap on scene/COCO family keys, media SHA256s, scene paths, and IDs."""
    ids_a: set[str] = set()
    fams_a: set[str] = set()
    sha_a: set[str] = set()
    paths_a: set[str] = set()
    for r in rows_a:
        ident = extract_photo_scene_identity(r, base_dir=base_dir_a)
        if ident["row_id"]:
            ids_a.add(ident["row_id"])
        fams_a.update(ident["family_keys"])
        sha_a.update(ident["media_sha256s"])
        paths_a.update(ident["resolved_scene_paths"])

    ids_b: set[str] = set()
    fams_b: set[str] = set()
    sha_b: set[str] = set()
    paths_b: set[str] = set()
    for r in rows_b:
        ident = extract_photo_scene_identity(r, base_dir=base_dir_b)
        if ident["row_id"]:
            ids_b.add(ident["row_id"])
        fams_b.update(ident["family_keys"])
        sha_b.update(ident["media_sha256s"])
        paths_b.update(ident["resolved_scene_paths"])

    ov_ids = sorted(ids_a & ids_b)
    ov_fams = sorted(fams_a & fams_b)
    ov_sha = sorted(sha_a & sha_b)
    ov_paths = sorted(paths_a & paths_b)
    disjoint_ok = not (ov_ids or ov_fams or ov_sha or ov_paths)

    audit = {
        "name_a": name_a,
        "name_b": name_b,
        "n_a": len(rows_a),
        "n_b": len(rows_b),
        "overlap_id_count": len(ov_ids),
        "overlap_family_key_count": len(ov_fams),
        "overlap_media_sha256_count": len(ov_sha),
        "overlap_scene_path_count": len(ov_paths),
        "overlap_sample_ids": ov_ids[:5],
        "overlap_sample_family_keys": ov_fams[:5],
        "overlap_sample_media_sha256s": ov_sha[:5],
        "disjoint_ok": disjoint_ok,
    }
    if raise_on_overlap and not disjoint_ok:
        raise ValueError(
            f"Photo Box split leakage between {name_a} and {name_b}: "
            f"ids={len(ov_ids)} ({ov_ids[:3]}), "
            f"family_keys={len(ov_fams)} ({ov_fams[:3]}), "
            f"media_sha256s={len(ov_sha)} ({ov_sha[:3]}), "
            f"scene_paths={len(ov_paths)} ({ov_paths[:3]})"
        )
    return audit


def partition_photo_box_train_dev_disjoint(
    rows: Sequence[Mapping[str, Any]],
    *,
    dev_pos: int = 120,
    dev_neg: int = 80,
    seed: int = 20261219,
    base_dir: Path | None = None,
    blocked_rows: Sequence[Mapping[str, Any]] = (),
    blocked_base_dir: Path | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    """Partition Photo Box rows into strictly scene-family & media-SHA256 disjoint ``(train_rows, dev_rows, audit)``."""
    n = len(rows)
    if n < 2:
        raise ValueError(f"Need at least 2 Photo Box rows to form disjoint train/dev split, got {n}")

    idents = [extract_photo_scene_identity(r, base_dir=base_dir) for r in rows]
    blocked_fams: set[str] = set()
    blocked_shas: set[str] = set()
    blocked_paths: set[str] = set()
    blocked_ids: set[str] = set()
    for br in blocked_rows:
        bi = extract_photo_scene_identity(br, base_dir=blocked_base_dir)
        if bi["row_id"]:
            blocked_ids.add(bi["row_id"])
        blocked_fams.update(bi["family_keys"])
        blocked_shas.update(bi["media_sha256s"])
        blocked_paths.update(bi["resolved_scene_paths"])

    parent = list(range(n))

    def _find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def _union(a: int, b: int) -> None:
        ra, rb = _find(a), _find(b)
        if ra != rb:
            parent[rb] = ra

    # Connect all rows sharing any scene/COCO family key, resolved scene path, row_id, OR media SHA256
    token_owner: dict[str, int] = {}
    for idx, ident in enumerate(idents):
        tokens: list[str] = [f"F:{k}" for k in ident["family_keys"]]
        tokens.extend(f"M:{s}" for s in ident["media_sha256s"])
        tokens.extend(f"P:{p}" for p in ident["resolved_scene_paths"])
        if ident["row_id"]:
            tokens.append(f"I:{ident['row_id']}")
        for tok in tokens:
            prev = token_owner.get(tok)
            if prev is None:
                token_owner[tok] = idx
            else:
                _union(prev, idx)

    groups_map: dict[int, list[int]] = {}
    for idx in range(n):
        groups_map.setdefault(_find(idx), []).append(idx)

    # Sort component representatives deterministically, then shuffle components by seed
    groups = [groups_map[k] for k in sorted(groups_map.keys())]
    rng = random.Random(int(seed))
    rng.shuffle(groups)

    def _is_present(r: Mapping[str, Any]) -> bool:
        return bool(r.get("present", (r.get("gt_box") or r.get("box")) is not None))

    def _hits_blocked(grp: Sequence[int]) -> bool:
        if not blocked_rows:
            return False
        for i in grp:
            idn = idents[i]
            if (idn["row_id"] and idn["row_id"] in blocked_ids) or (idn["family_keys"] & blocked_fams) or (
                idn["media_sha256s"] & blocked_shas
            ) or (idn["resolved_scene_paths"] & blocked_paths):
                return True
        return False

    dev_indices: list[int] = []
    train_indices: list[int] = []
    cur_pos = 0
    cur_neg = 0

    for g_idx, grp in enumerate(groups):
        remaining_rows = sum(len(g) for g in groups[g_idx:])
        # Always reserve at least 1 component / >=1 row for train
        can_take_for_train_reserve = (len(train_indices) + (remaining_rows - len(grp))) >= 1
        need_pos = cur_pos < int(dev_pos)
        need_neg = cur_neg < int(dev_neg)
        g_pos = sum(1 for i in grp if _is_present(rows[i]))
        g_neg = len(grp) - g_pos

        wants_grp = ((need_pos and g_pos > 0) or (need_neg and g_neg > 0))
        if wants_grp and can_take_for_train_reserve and not _hits_blocked(grp):
            dev_indices.extend(grp)
            cur_pos += g_pos
            cur_neg += g_neg
        else:
            train_indices.extend(grp)

    train_rows = [dict(rows[i]) for i in sorted(train_indices)]
    dev_rows = [dict(rows[i]) for i in sorted(dev_indices)]
    if not train_rows or not dev_rows:
        raise ValueError(
            f"Disjoint Photo Box split failed to populate both splits: "
            f"train={len(train_rows)}, dev={len(dev_rows)} across {len(groups)} scene components"
        )

    audit = verify_photo_split_disjointness(
        train_rows,
        dev_rows,
        name_a="photo_box_train",
        name_b="photo_box_dev",
        base_dir_a=base_dir,
        base_dir_b=base_dir,
        raise_on_overlap=True,
    )
    audit["num_scene_components"] = len(groups)
    audit["dev_present"] = cur_pos
    audit["dev_absent"] = cur_neg
    audit["train_present"] = sum(1 for r in train_rows if _is_present(r))
    audit["train_absent"] = len(train_rows) - audit["train_present"]
    return train_rows, dev_rows, audit


def photo_identity_token_hashes(
    row: Mapping[str, Any],
    *,
    base_dir: Path | None = None,
) -> list[str]:
    """Return sorted SHA-256 digests of canonical identity tokens (`F:`, `M:`, `P:`, `I:`) for a Photo Box row."""
    ident = extract_photo_scene_identity(row, base_dir=base_dir)
    raw_tokens: set[str] = {f"F:{k}" for k in ident["family_keys"]}
    raw_tokens.update(f"M:{s}" for s in ident["media_sha256s"])
    raw_tokens.update(f"P:{p}" for p in ident["resolved_scene_paths"])
    if ident["row_id"]:
        raw_tokens.add(f"I:{ident['row_id']}")
    return sorted(hashlib.sha256(tok.encode("utf-8")).hexdigest() for tok in raw_tokens)


def compute_files_manifest_sha256(paths: Sequence[Path]) -> str:
    """Compute a deterministic SHA-256 digest over one or more existing Parquet files."""
    resolved = sorted({Path(p).resolve() for p in paths if Path(p).is_file()}, key=lambda x: str(x))
    if not resolved:
        return ""
    if len(resolved) == 1:
        return hashlib.sha256(resolved[0].read_bytes()).hexdigest()
    h = hashlib.sha256()
    for fp in resolved:
        fsha = hashlib.sha256(fp.read_bytes()).hexdigest()
        h.update(f"{fp.name}:{fsha}\n".encode("utf-8"))
    return h.hexdigest()


def _sha256_file_streaming(path: Path, chunk_bytes: int = 8 * 1024 * 1024) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            buf = fh.read(chunk_bytes)
            if not buf:
                break
            h.update(buf)
    return h.hexdigest()


def _checkpoint_binding_digests(ckpt_dir: Path) -> tuple[str, str]:
    """Return ``(config_json_sha256, model_safetensors_sha256)`` binding a receipt to exact checkpoint weights."""
    cfg_path = ckpt_dir / "config.json"
    sd_path = ckpt_dir / "model.safetensors"
    if not cfg_path.is_file():
        raise FileNotFoundError(f"Missing checkpoint config.json for split receipt binding: {cfg_path}")
    if not sd_path.is_file():
        raise FileNotFoundError(f"Missing checkpoint model.safetensors for split receipt binding: {sd_path}")
    cfg_sha = hashlib.sha256(cfg_path.read_bytes()).hexdigest()
    sd_sha = _sha256_file_streaming(sd_path)
    return cfg_sha, sd_sha


def compute_split_receipt_sha256(receipt: Mapping[str, Any]) -> str:
    """Canonical SHA-256 digest over the split receipt payload (excluding `split_receipt_sha256`)."""
    body = {k: v for k, v in receipt.items() if k != "split_receipt_sha256"}
    canonical = json.dumps(body, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


def build_photo_box_split_receipt(
    *,
    ckpt_dir: Path,
    train_rows: Sequence[Mapping[str, Any]],
    dev_rows: Sequence[Mapping[str, Any]],
    train_parquet_paths: Sequence[Path],
    dev_parquet: Path | None,
    split_audit: Mapping[str, Any] | None = None,
    extra_train_family_hashes: Iterable[str] = (),
    train_base_dir: Path | None = None,
    dev_base_dir: Path | None = None,
) -> dict[str, Any]:
    """Build a checkpoint-bound Photo Box split provenance receipt."""
    fam_hashes: set[str] = {str(x) for x in extra_train_family_hashes if str(x)}
    for r in train_rows:
        fam_hashes.update(photo_identity_token_hashes(r, base_dir=train_base_dir))
    sorted_fam_hashes = sorted(fam_hashes)
    fam_digest = hashlib.sha256(
        json.dumps(sorted_fam_hashes, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    ).hexdigest()

    dev_sha = hashlib.sha256(dev_parquet.read_bytes()).hexdigest() if (dev_parquet is not None and dev_parquet.is_file()) else None
    dev_hashes: set[str] = set()
    for dr in dev_rows:
        dev_hashes.update(photo_identity_token_hashes(dr, base_dir=dev_base_dir))
    overlap = sorted(dev_hashes & fam_hashes)
    if overlap:
        raise ValueError(
            f"Cannot issue Photo Box split receipt: {len(overlap)} dev identity token(s) appear in effective train pool"
        )

    cfg_sha, sd_sha = _checkpoint_binding_digests(ckpt_dir)
    resolved_train_files = sorted({str(Path(p).resolve()) for p in train_parquet_paths if Path(p).is_file()})
    receipt: dict[str, Any] = {
        "schema_version": "herb.photo_box_split_receipt.v2",
        "checkpoint_dir": str(ckpt_dir.resolve()),
        "checkpoint_config_sha256": cfg_sha,
        "checkpoint_safetensors_sha256": sd_sha,
        "train_parquet_paths": resolved_train_files,
        "train_parquet_sha256": compute_files_manifest_sha256(train_parquet_paths),
        "dev_parquet": str(dev_parquet.resolve()) if dev_parquet is not None else None,
        "dev_parquet_sha256": dev_sha,
        "train_row_count": len(train_rows),
        "dev_row_count": len(dev_rows),
        "effective_train_family_hashes_count": len(sorted_fam_hashes),
        "effective_train_family_hashes_digest": fam_digest,
        "effective_train_family_hashes": sorted_fam_hashes,
        "split_audit": dict(split_audit or {}),
    }
    receipt["split_receipt_sha256"] = compute_split_receipt_sha256(receipt)
    return receipt


def write_checkpoint_photo_box_split_receipt(
    *,
    ckpt_dir: Path,
    train_rows: Sequence[Mapping[str, Any]],
    dev_rows: Sequence[Mapping[str, Any]],
    train_parquet_paths: Sequence[Path],
    dev_parquet: Path | None,
    split_audit: Mapping[str, Any] | None = None,
    extra_train_family_hashes: Iterable[str] = (),
    train_base_dir: Path | None = None,
    dev_base_dir: Path | None = None,
) -> Path:
    """Write ``photo_box_split_receipt.json`` alongside a checkpoint and return its path."""
    receipt = build_photo_box_split_receipt(
        ckpt_dir=ckpt_dir,
        train_rows=train_rows,
        dev_rows=dev_rows,
        train_parquet_paths=train_parquet_paths,
        dev_parquet=dev_parquet,
        split_audit=split_audit,
        extra_train_family_hashes=extra_train_family_hashes,
        train_base_dir=train_base_dir,
        dev_base_dir=dev_base_dir,
    )
    out_p = ckpt_dir / "photo_box_split_receipt.json"
    out_p.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    return out_p


def verify_checkpoint_photo_box_split_receipt(
    *,
    ckpt_dir: Path,
    dev_parquet: Path,
    dev_rows: Sequence[Mapping[str, Any]],
    dev_base_dir: Path | None = None,
    train_parquet: Path | None = None,
) -> dict[str, Any]:
    """Fail-closed verifier proving ``dev_parquet`` matches the checkpoint's training split receipt."""
    receipt_path = ckpt_dir / "photo_box_split_receipt.json"
    if not receipt_path.is_file():
        raise ValueError(
            f"Certification requires training-produced photo_box_split_receipt.json in checkpoint dir {ckpt_dir}"
        )
    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    if receipt.get("schema_version") != "herb.photo_box_split_receipt.v2":
        raise ValueError(f"Unsupported photo_box_split_receipt schema_version: {receipt.get('schema_version')!r}")

    expected_sha = str(receipt.get("split_receipt_sha256") or "")
    actual_sha = compute_split_receipt_sha256(receipt)
    if not expected_sha or not hmac.compare_digest(expected_sha, actual_sha):
        raise ValueError(f"photo_box_split_receipt.json failed digest integrity check in {receipt_path}")

    cfg_sha, sd_sha = _checkpoint_binding_digests(ckpt_dir)
    if not hmac.compare_digest(str(receipt.get("checkpoint_config_sha256") or ""), cfg_sha):
        raise ValueError(f"Checkpoint config.json SHA-256 mismatch vs {receipt_path}")
    if not hmac.compare_digest(str(receipt.get("checkpoint_safetensors_sha256") or ""), sd_sha):
        raise ValueError(f"Checkpoint model.safetensors SHA-256 mismatch vs {receipt_path}")

    fam_list = [str(x) for x in (receipt.get("effective_train_family_hashes") or [])]
    fam_digest_expected = str(receipt.get("effective_train_family_hashes_digest") or "")
    fam_digest_actual = hashlib.sha256(
        json.dumps(sorted(fam_list), separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    ).hexdigest()
    if not fam_digest_expected or not hmac.compare_digest(fam_digest_expected, fam_digest_actual):
        raise ValueError(f"effective_train_family_hashes failed digest verification in {receipt_path}")

    if not dev_parquet.is_file():
        raise ValueError(f"Missing Photo Box dev Parquet for receipt verification: {dev_parquet}")
    expected_dev_sha = str(receipt.get("dev_parquet_sha256") or "")
    actual_dev_sha = hashlib.sha256(dev_parquet.read_bytes()).hexdigest()
    if not expected_dev_sha or not hmac.compare_digest(expected_dev_sha, actual_dev_sha):
        raise ValueError(
            f"Photo Box dev Parquet SHA-256 mismatch: eval={actual_dev_sha[:12]} vs receipt={expected_dev_sha[:12] or 'None'}"
        )
    if len(dev_rows) != int(receipt.get("dev_row_count", -1)):
        raise ValueError(
            f"Photo Box dev row count mismatch: eval={len(dev_rows)} vs receipt={receipt.get('dev_row_count')}"
        )

    if train_parquet is not None and train_parquet.is_file():
        rec_tr_sha = str(receipt.get("train_parquet_sha256") or "")
        act_tr_sha = compute_files_manifest_sha256([train_parquet])
        if rec_tr_sha and not hmac.compare_digest(rec_tr_sha, act_tr_sha):
            raise ValueError(
                f"Photo Box train Parquet SHA-256 mismatch: eval={act_tr_sha[:12]} vs receipt={rec_tr_sha[:12]}"
            )

    train_fam_set = set(fam_list)
    overlap_rows: list[str] = []
    for idx, dr in enumerate(dev_rows):
        d_hashes = set(photo_identity_token_hashes(dr, base_dir=dev_base_dir))
        if d_hashes & train_fam_set:
            overlap_rows.append(str(dr.get("id") or f"row_{idx}"))
    if overlap_rows:
        raise ValueError(
            f"Photo Box certification failure: {len(overlap_rows)} dev row(s) overlap checkpoint's effective training pool ({overlap_rows[:5]})"
        )

    return {
        "cert_valid": True,
        "diagnostic_only_unverified_split": False,
        "receipt_path": str(receipt_path),
        "split_receipt_sha256": expected_sha,
        "train_parquet_sha256": str(receipt.get("train_parquet_sha256") or ""),
        "dev_parquet_sha256": actual_dev_sha,
        "train_row_count": int(receipt.get("train_row_count", 0)),
        "dev_row_count": int(receipt.get("dev_row_count", 0)),
        "effective_train_family_hashes_count": len(train_fam_set),
        "effective_train_overlap_count": 0,
    }


def _write_photo_box_dev_parquet(
    dev_rows: Sequence[Mapping[str, Any]],
    out_path: Path,
    split_audit: Mapping[str, Any],
) -> dict[str, Any]:
    import pyarrow as pa
    import pyarrow.parquet as pq

    out_path.parent.mkdir(parents=True, exist_ok=True)
    clean_rows: list[dict[str, Any]] = []
    for raw in dev_rows:
        pack_dir = Path(str(raw["_pack_dir"])) if raw.get("_pack_dir") else None
        rec = {k: v for k, v in raw.items() if k != "_pack_dir"}
        if isinstance(rec.get("image_paths"), Sequence) and not isinstance(rec["image_paths"], (str, bytes)):
            resolved_list: list[str] = []
            for p_str in rec["image_paths"]:
                rp = _resolve_photo_media_path(p_str, None, pack_dir)
                resolved_list.append(str(rp) if rp is not None else str(p_str))
            rec["image_paths"] = resolved_list
        if rec.get("image_path") and pack_dir is not None:
            rp = _resolve_photo_media_path(rec["image_path"], None, pack_dir)
            if rp is not None:
                rec["image_path"] = str(rp)
        clean_rows.append(rec)

    tbl = pa.Table.from_pylist(clean_rows)
    pq.write_table(tbl, str(out_path))
    sha256 = hashlib.sha256(out_path.read_bytes()).hexdigest()
    receipt = {
        "schema_version": "herb.photo_box_dev_split_receipt.v1",
        "dev_parquet": str(out_path),
        "dev_parquet_sha256": sha256,
        **dict(split_audit),
    }
    receipt_path = out_path.with_suffix(".split_receipt.json")
    receipt_path.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    return receipt


def _decode_pil_images(row: Mapping[str, Any]) -> list[Any]:
    from PIL import Image

    pack_dir = Path(row["_pack_dir"]) if row.get("_pack_dir") else None
    img_b, img_p, img_bl, img_pl = _extract_row_image_payloads(row, pack_dir=pack_dir)
    out: list[Any] = []
    for raw_b in img_bl or ([img_b] if img_b is not None else []):
        try:
            with Image.open(io.BytesIO(raw_b)) as im:
                out.append(im.convert("RGB"))
        except Exception:
            continue
    if not out:
        for p_str in img_pl or ([img_p] if img_p is not None else []):
            fp = Path(p_str)
            if fp.is_file():
                try:
                    with Image.open(fp) as im:
                        out.append(im.convert("RGB"))
                except Exception:
                    continue
    return out


def _tokenize_decision_sequence(
    tokenizer: Any,
    *,
    state_text: str,
    question: str,
    options: Sequence[tuple[str, str]],
    max_seq_len: int,
    known_media_keys: Sequence[str] | None = None,
) -> tuple[Any, tuple[int, int], list[tuple[int, int]], list[tuple[str, int, int]]]:
    """Tokenize state/question/options cleanly with exact span indices & `<asset>` placeholder offsets."""
    import torch

    from testforge.modeling.herb_150m_ge2_graft import find_asset_placeholder_spans

    state_clean = str(state_text or "").strip()
    if len(state_clean) > max_seq_len * 4:
        half = max_seq_len * 2
        state_clean = state_clean[:half] + " ... " + state_clean[-half:]

    chunks: list[str] = []
    if state_clean:
        chunks.append(state_clean)
    chunks.append("\nQuestion: ")
    qs_c = sum(len(c) for c in chunks)
    chunks.append(str(question or "").strip())
    qe_c = sum(len(c) for c in chunks)
    chunks.append("\nOptions:")
    opt_char_spans: list[tuple[int, int]] = []
    for k, v in options:
        chunks.append(f"\n- {k}: ")
        os_c = sum(len(c) for c in chunks)
        chunks.append(str(v or k))
        oe_c = sum(len(c) for c in chunks)
        opt_char_spans.append((os_c, oe_c))

    full_text = "".join(chunks).lstrip("\n")
    shift = len("".join(chunks)) - len(full_text)
    qs_c -= shift
    qe_c -= shift
    opt_char_spans = [(a - shift, b - shift) for a, b in opt_char_spans]

    enc = tokenizer(
        full_text,
        return_offsets_mapping=True,
        truncation=True,
        max_length=int(max_seq_len),
        return_tensors="pt",
    )
    offsets = enc["offset_mapping"][0].tolist()

    def _char_to_tok(cs: int, ce: int) -> tuple[int, int]:
        hits = [i for i, (ts, te) in enumerate(offsets) if te > ts and te > cs and ts < ce]
        if hits:
            return (hits[0], hits[-1] + 1)
        real = [i for i, (ts, te) in enumerate(offsets) if te > ts]
        if real:
            return (real[-1], real[-1] + 1)
        return (0, 1)

    q_span = _char_to_tok(qs_c, qe_c)
    o_spans = [_char_to_tok(a, b) for a, b in opt_char_spans]
    placeholders = [
        (sp.key, sp.start, sp.end)
        for sp in find_asset_placeholder_spans(full_text, offsets, known_keys=known_media_keys)
    ]
    return enc["input_ids"], q_span, o_spans, placeholders


def _canonical_option_pairs(options: Mapping[str, Any] | Sequence[Any], kind: str) -> list[tuple[str, str]]:
    """Zero-torch canonical ``(slot_key, option_text)`` ordering matching ``ordered_option_pairs``."""
    if isinstance(options, Mapping):
        raw = {str(k): str(v) for k, v in options.items()}
    else:
        raw = {f"opt_{i}": str(v) for i, v in enumerate(options)}
    k_norm = str(kind or "choice").strip().lower()
    if k_norm == "noul":
        if {k.lower() for k in raw} == {"false", "true"}:
            low = {k.lower(): k for k in raw}
            return [(low["false"], raw[low["false"]]), (low["true"], raw[low["true"]])]
        return [(k, raw[k]) for k in raw.keys()]
    if k_norm == "score":
        return [(k, raw[k]) for k in raw.keys()]
    return [(k, raw[k]) for k in sorted(raw.keys(), key=str)]


def resolve_vqa_option_pairs_and_targets(rec: Mapping[str, Any]) -> dict[str, Any]:
    """Remap ``gold_probs``, ``teacher_probs``, ``teacher_logits``, and ``gold_idx`` to canonical option order by key."""
    kind = str(rec.get("kind") or "choice").strip().lower()
    pairs = _canonical_option_pairs(rec["options"], kind)
    tgt_keys = [k for k, _ in pairs]
    src_keys = [str(k) for k in (rec.get("opt_keys") or tgt_keys)]
    key_to_src = {k: i for i, k in enumerate(src_keys)}

    def _remap(vals: Sequence[Any] | None, keyed_map: Mapping[str, Any] | None) -> list[float] | None:
        if isinstance(keyed_map, Mapping) and all(k in keyed_map for k in tgt_keys):
            return [float(keyed_map[k]) for k in tgt_keys]
        if vals is None:
            return None
        if len(vals) == len(src_keys) and all(k in key_to_src for k in tgt_keys):
            return [float(vals[key_to_src[k]]) for k in tgt_keys]
        return [float(x) for x in vals]

    gold_probs = _remap(rec.get("gold_probs"), None)
    if gold_probs is None:
        gold_probs = [1.0 / max(1, len(tgt_keys))] * len(tgt_keys)
    teacher_probs = _remap(rec.get("teacher_probs"), rec.get("teacher_map"))
    teacher_logits = _remap(rec.get("teacher_logits"), rec.get("teacher_logits_map"))

    raw_gold_idx = rec.get("gold_idx")
    if raw_gold_idx is not None and 0 <= int(raw_gold_idx) < len(src_keys):
        gold_key = src_keys[int(raw_gold_idx)]
        gold_idx = tgt_keys.index(gold_key) if gold_key in tgt_keys else max(range(len(gold_probs)), key=lambda i: gold_probs[i])
    else:
        gold_idx = max(range(len(gold_probs)), key=lambda i: gold_probs[i])

    return {
        "kind": kind,
        "pairs": pairs,
        "opt_keys": tgt_keys,
        "gold_idx": int(gold_idx),
        "gold_probs": gold_probs,
        "teacher_probs": teacher_probs,
        "teacher_logits": teacher_logits,
    }


def _run_training(args: argparse.Namespace) -> int:
    import numpy as np
    import torch
    import torch.nn.functional as F
    from transformers import AutoConfig, AutoModel, AutoProcessor, AutoTokenizer

    from testforge.core.types import KIND_TO_TYPE_ID
    from testforge.modeling.herb_150m_ge2_graft import (
        Herb150mGe2Graft,
        Herb150mGe2GraftConfig,
        ModalityLoRAConfig,
        cast_graft_precision,
        compute_spatial_box_v3_loss,
        graft_weights_from_150m_and_eg2,
        ordered_option_pairs,
    )
    from testforge.training.losses import logit_distillation_loss, perm_consistency_kl_loss, typed_proper_scoring_loss

    if bool(args.allow_unprotected_no_firewall):
        raise SystemExit("Fail-closed: live training forbids --allow-unprotected-no-firewall (exit 2).")

    fw_probe, fw_registries = build_mandatory_holdout_probe_from_args(args)
    audited = _collect_audited_streams(args, fw_probe)
    report = build_preflight_audit_report(
        entry_point="scripts/train_herb_150m_ge2_graft.py",
        input_files=audited["input_files"],
        firewall_registries=fw_registries,
        stream_audits=audited["stream_audits"],
        allow_unprotected_no_firewall=False,
        gate_failure_reasons=audited["gate_failures"],
    )
    if not report["gate_pass"]:
        print(json.dumps(report, indent=2))
        return 2

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    rng = random.Random(int(args.seed))
    torch.manual_seed(int(args.seed))

    if args.init_ckpt is not None:
        model = Herb150mGe2Graft.from_pretrained(
            args.init_ckpt,
            device=device,
            dtype=dtype,
            has_mm_head=bool(args.has_mm_head),
        )
        tokenizer = AutoTokenizer.from_pretrained(str(args.init_ckpt), trust_remote_code=True)
        proc_src = args.eg2_proc_dir or (
            args.eg2_dir if (Path(args.eg2_dir) / "preprocessor_config.json").is_file() else "google/embeddinggemma-2"
        )
        eg2_proc = AutoProcessor.from_pretrained(proc_src)
        tok_src_dir: Path | str | None = args.init_ckpt
    else:
        h_cfg = AutoConfig.from_pretrained(args.herb150m_dir, trust_remote_code=True)
        h_backbone = AutoModel.from_config(h_cfg, trust_remote_code=True)
        tokenizer = AutoTokenizer.from_pretrained(args.herb150m_dir, trust_remote_code=True)

        e_dir = Path(args.eg2_dir)
        e_bb_dir = str(e_dir / "backbone") if (e_dir / "backbone" / "config.json").is_file() else args.eg2_dir
        e_cfg = AutoConfig.from_pretrained(e_bb_dir)
        proc_src = args.eg2_proc_dir
        if proc_src is None:
            if (Path(e_bb_dir) / "preprocessor_config.json").is_file():
                proc_src = e_bb_dir
            elif (e_dir / "preprocessor_config.json").is_file():
                proc_src = str(e_dir)
            else:
                proc_src = "google/embeddinggemma-2"
        eg2_proc = AutoProcessor.from_pretrained(proc_src)

        from transformers.models.gemma4.modeling_gemma4 import Gemma4AudioModel, Gemma4VisionModel

        vis_enc = Gemma4VisionModel(e_cfg.vision_config)
        aud_enc = Gemma4AudioModel(e_cfg.audio_config)

        dec_cfg_path = Path(args.herb150m_dir) / "decision_config.json"
        dec_cfg = json.loads(dec_cfg_path.read_text(encoding="utf-8")) if dec_cfg_path.is_file() else {}

        graft_cfg = Herb150mGe2GraftConfig.from_component_configs(
            h_cfg,
            e_cfg.vision_config,
            e_cfg.audio_config,
            dec_cfg,
            herb150m_name_or_path=str(args.herb150m_dir),
            eg2_name_or_path=str(args.eg2_dir),
            has_mm_head=bool(args.has_mm_head),
            modality_lora=ModalityLoRAConfig(rank=int(args.lora_rank), alpha=float(args.lora_alpha)),
        )
        model = Herb150mGe2Graft(
            graft_cfg,
            backbone=h_backbone,
            gemma4_vision=vis_enc,
            gemma4_audio=aud_enc,
            attach_lora=True,
        )
        graft_weights_from_150m_and_eg2(model, herb150m_dir=args.herb150m_dir, eg2_dir=args.eg2_dir)
        cast_graft_precision(model, device=device, backbone_dtype=dtype)
        tok_src_dir = args.herb150m_dir if Path(args.herb150m_dir).is_dir() else None

    if bool(args.has_mm_head) and (model.mm_head is None or not model.config.has_mm_head):
        raise RuntimeError("has_mm_head=True requested, but model.mm_head is missing/inactive after load.")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "preflight_audit.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    # Build stream training pools (keep photo_box and multi_image balanced independently)
    vqa_pool = audited["stream_rows"]["vqa_kd"]
    photo_pool = audited["stream_rows"]["photo_box"]
    photo_train_files = [Path(p) for p in ((audited["stream_audits"].get("photo_box") or {}).get("files") or [])]
    photo_dev_path: Path | None = None
    photo_dev_rows: list[dict[str, Any]] = []
    photo_split_audit: dict[str, Any] = {}
    inherited_train_hashes: set[str] = set()
    if args.init_ckpt is not None:
        init_receipt_p = Path(args.init_ckpt) / "photo_box_split_receipt.json"
        if init_receipt_p.is_file():
            init_receipt = json.loads(init_receipt_p.read_text(encoding="utf-8"))
            inherited_train_hashes.update(str(x) for x in (init_receipt.get("effective_train_family_hashes") or []))

    if args.photo_box_dev_parquet is not None:
        photo_dev_path = Path(args.photo_box_dev_parquet)
        photo_dev_rows, _ = audit_generic_multimodal_parquet(
            [photo_dev_path],
            stream_name="photo_box_dev",
            max_rows=0,
            seed=args.seed,
            blocked_eval_index=fw_probe,
            blocked_ids=args.blocked_id,
            blocked_hashes=args.blocked_hash,
        )
        if photo_pool:
            photo_split_audit = verify_photo_split_disjointness(
                photo_pool,
                photo_dev_rows,
                name_a="photo_box_train",
                name_b="photo_box_dev",
                raise_on_overlap=True,
            )
            print(json.dumps({"event": "photo_box_dev_verified", **photo_split_audit}), flush=True)
    elif photo_pool and (
        args.photo_box_dev_out is not None
        or len(photo_pool) >= int(args.photo_box_dev_pos) + int(args.photo_box_dev_neg) + 50
    ):
        photo_pool, photo_dev_rows, photo_split_audit = partition_photo_box_train_dev_disjoint(
            photo_pool,
            dev_pos=int(args.photo_box_dev_pos),
            dev_neg=int(args.photo_box_dev_neg),
            seed=20261219,
        )
        photo_dev_path = args.photo_box_dev_out or (args.out_dir / "photo_box_dev.parquet")
        dev_receipt = _write_photo_box_dev_parquet(photo_dev_rows, photo_dev_path, photo_split_audit)
        print(json.dumps({"event": "photo_box_dev_carved", **dev_receipt}), flush=True)

    def _emit_split_receipt_for_ckpt(ckpt_dir: Path) -> None:
        if not (photo_pool or photo_dev_rows or inherited_train_hashes):
            return
        receipt_p = write_checkpoint_photo_box_split_receipt(
            ckpt_dir=ckpt_dir,
            train_rows=photo_pool,
            dev_rows=photo_dev_rows,
            train_parquet_paths=photo_train_files,
            dev_parquet=photo_dev_path,
            split_audit=photo_split_audit,
            extra_train_family_hashes=inherited_train_hashes,
        )
        print(json.dumps({"event": "photo_box_split_receipt_written", "path": str(receipt_p)}), flush=True)

    multi_pool = audited["stream_rows"]["multi_image"]
    box_pool = photo_pool + multi_pool
    aud_pool = audited["stream_rows"]["audio"]

    stages = _normalize_stage(args.stage)
    for st in stages:
        steps = int(args.stage1_steps if st == "stage1_projector" else args.stage2_steps)
        if steps <= 0:
            continue
        counts = model.configure_training_stage(
            st,  # type: ignore[arg-type]
            freeze_vision_encoder=bool(args.freeze_vision_encoder),
            freeze_audio_encoder=bool(args.freeze_audio_encoder),
        )
        # Hard assertion: ZERO Herb-150M base weights, HybridSetAttentionHead/ScalarMix, or text cal_a/cal_b may be trainable!
        for pname, p in model.named_parameters():
            if p.requires_grad and (
                pname.startswith("head.")
                or pname in ("modality_cal.cal_a", "modality_cal.cal_b")
                or (pname.startswith("backbone.") and not pname.endswith((".lora_A", ".lora_B")))
            ):
                raise AssertionError(f"Invariant violation: Herb-150M pure-text parameter {pname} became trainable in {st}!")

        param_groups = model.build_optimizer_param_groups(
            lr_proj=float(args.lr_proj),
            lr_box=float(args.lr_box),
            lr_mm_head=float(args.lr_mm_head),
            lr_lora=float(args.lr_lora),
            lr_encoder=float(args.lr_encoder),
            weight_decay=float(args.weight_decay),
        )
        optim = torch.optim.AdamW(param_groups)
        opt_param_ids = {id(p) for g in param_groups for p in g.get("params", [])}
        mm_params = list(model.mm_head.parameters()) if model.mm_head is not None else []
        mm_trainable_count = sum(1 for p in mm_params if p.requires_grad)
        mm_opt_count = sum(1 for p in mm_params if id(p) in opt_param_ids)
        self_head_trainable_count = sum(1 for p in model.head.parameters() if p.requires_grad)
        if bool(args.has_mm_head) and (mm_opt_count == 0 or mm_trainable_count == 0):
            raise RuntimeError(
                f"has_mm_head=True in {st}, but mm_head optimizer/trainable check failed: "
                f"mm_trainable={mm_trainable_count}, mm_in_opt={mm_opt_count}"
            )
        if self_head_trainable_count != 0:
            raise AssertionError(f"self.head must have 0 trainable parameters, got {self_head_trainable_count}")
        print(
            json.dumps(
                {
                    "event": "stage_startup_receipt",
                    "stage": st,
                    "has_mm_head": bool(model.config.has_mm_head and model.mm_head is not None),
                    "mm_head_tensor_count": len(mm_params),
                    "mm_head_trainable_tensor_count": mm_trainable_count,
                    "mm_head_in_optimizer": bool(mm_opt_count > 0),
                    "mm_head_optimizer_tensor_count": mm_opt_count,
                    "self_head_trainable_count": self_head_trainable_count,
                    "box_donor_swap_enabled": False,
                }
            ),
            flush=True,
        )
        model.train()
        optim.zero_grad(set_to_none=True)

        running_loss = 0.0
        running_n = 0
        mm_grad_norm_sum = 0.0
        last_mm_head_grad_norm = 0.0
        t0 = time.monotonic()
        warmup_steps = max(1, min(steps // 10, max(10, int(0.05 * steps))))

        for step in range(1, steps + 1):
            if step <= warmup_steps:
                lr_mult = float(step) / float(warmup_steps)
            else:
                prog = float(step - warmup_steps) / float(max(1, steps - warmup_steps))
                lr_mult = 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog))
            for pg in optim.param_groups:
                pg["lr"] = float(pg["base_lr"]) * lr_mult

            step_loss = torch.zeros((), device=device, dtype=torch.float32)
            for _ in range(int(args.grad_accum)):
                use_box = bool(box_pool) and (not vqa_pool or rng.random() < 0.20)
                use_aud = bool(aud_pool) and (not vqa_pool or rng.random() < 0.25)

                with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                    if use_box and not use_aud:
                        is_photo_choice = bool(photo_pool) and (not multi_pool or rng.random() >= 0.40)
                        row = rng.choice(photo_pool if is_photo_choice else multi_pool)
                        imgs = _decode_pil_images(row)
                        if not imgs:
                            continue
                        gt_box = row.get("gt_box") or row.get("box")
                        present = bool(row.get("present", gt_box is not None))
                        img_enc = eg2_proc.image_processor(images=imgs, return_tensors="pt")
                        pv = img_enc["pixel_values"].to(device=device, dtype=dtype)
                        ip_ids = img_enc["image_position_ids"].to(device=device)
                        state_s = json.dumps(row.get("state") or "") if isinstance(row.get("state"), Mapping) else str(row.get("state") or "")
                        q_txt = str(row.get("question") or row.get("instructions") or "Locate target.")
                        keys = [f"img_{i}" for i in range(len(imgs))]
                        ids, q_sp, _, ph = _tokenize_decision_sequence(
                            tokenizer,
                            state_text=state_s,
                            question=q_txt,
                            options=[],
                            max_seq_len=args.max_seq_len,
                            known_media_keys=keys,
                        )
                        box_out = model.forward_box(
                            input_ids=ids.to(device=device),
                            pixel_values=pv,
                            image_position_ids=ip_ids,
                            placeholder_spans=ph,
                            media_keys=keys,
                            target_box_key=keys[0],
                            question_span=q_sp,
                        )
                        conf_w = 1.5 if present else float(args.box_absent_conf_weight)
                        loss_d = compute_spatial_box_v3_loss(box_out, gt_box, present=present, conf_weight=conf_w)
                        sub_loss = loss_d["loss"]

                    elif use_aud and aud_pool:
                        row = rng.choice(aud_pool)
                        qs = _maybe_json_mapping(row.get("questions")) or {}
                        gs = _maybe_json_mapping(row.get("gold")) or {}
                        if not isinstance(qs, Mapping) or not qs:
                            continue
                        qid = next(iter(qs.keys()))
                        rq, rg = qs[qid], gs.get(qid, {})
                        kind = str(rq.get("type") or rq.get("kind") or "choice").lower()
                        opts_raw = rq.get("criteria") or rq.get("options") or {}
                        pairs = ordered_option_pairs(opts_raw, kind)
                        if len(pairs) < 2:
                            continue
                        audio_arr = row.get("audio_array") or row.get("audio")
                        if audio_arr is None:
                            continue
                        wav_np = np.asarray(audio_arr, dtype=np.float32).reshape(-1)
                        aud_in = eg2_proc.feature_extractor([wav_np], sampling_rate=16000, return_tensors="pt")
                        in_feat = aud_in["input_features"].to(device=device, dtype=dtype)
                        in_mask = aud_in.get("input_features_mask")
                        if in_mask is not None:
                            in_mask = in_mask.to(device=device)

                        av_imgs = _decode_pil_images(row)
                        pv_av = None
                        ip_av = None
                        m_keys = ["aud_0"]
                        if av_imgs:
                            img_enc = eg2_proc.image_processor(images=av_imgs, return_tensors="pt")
                            pv_av = img_enc["pixel_values"].to(device=device, dtype=dtype)
                            ip_av = img_enc["image_position_ids"].to(device=device)
                            m_keys = [f"img_{i}" for i in range(len(av_imgs))] + ["aud_0"]

                        ids, q_sp, o_sps, ph = _tokenize_decision_sequence(
                            tokenizer,
                            state_text=str(row.get("state") or ""),
                            question=str(rq.get("instructions") or rq.get("question") or ""),
                            options=pairs,
                            max_seq_len=args.max_seq_len,
                            known_media_keys=m_keys,
                        )
                        out = model.forward_decisions(
                            input_ids=ids.to(device=device),
                            question_spans=[q_sp],
                            option_spans=[o_sps],
                            q_types=torch.tensor([KIND_TO_TYPE_ID.get(kind, 0)], device=device),
                            pixel_values=pv_av,
                            image_position_ids=ip_av,
                            input_features=in_feat,
                            input_features_mask=in_mask,
                            placeholder_spans=ph,
                            media_keys=m_keys,
                        )
                        lbl = str(rg.get("label", rg.get("choice", pairs[0][0])))
                        keys_l = [k for k, _ in pairs]
                        g_idx = keys_l.index(lbl) if lbl in keys_l else 0
                        t_dist = torch.zeros((1, len(pairs)), device=device, dtype=torch.float32)
                        t_dist[0, g_idx] = 1.0
                        sub_loss, _ = typed_proper_scoring_loss(
                            out["logits"],
                            t_dist,
                            out["opt_mask"],
                            out["q_types"],
                            out["q_num_opts"],
                            w_brier=float(args.brier_weight),
                            reduction="mean",
                        )

                    elif vqa_pool:
                        row = rng.choice(vqa_pool)
                        from testforge.training.qwen4_kd_recipe import qwen4_kd_row_to_vision_record

                        rec = qwen4_kd_row_to_vision_record(
                            row,
                            pack_dir=Path(row["_pack_dir"]) if row.get("_pack_dir") else None,
                            disagreement_policy=args.disagreement_policy,
                            min_valid_mass=args.min_valid_mass,
                        )
                        if rec is None:
                            continue
                        imgs = _decode_pil_images(row)
                        if not imgs:
                            continue
                        img_enc = eg2_proc.image_processor(images=imgs, return_tensors="pt")
                        pv = img_enc["pixel_values"].to(device=device, dtype=dtype)
                        ip_ids = img_enc["image_position_ids"].to(device=device)

                        aligned = resolve_vqa_option_pairs_and_targets(rec)
                        kind = aligned["kind"]
                        pairs = aligned["pairs"]
                        state_s = json.dumps(rec.get("raw_state") or "") if isinstance(rec.get("raw_state"), Mapping) else str(rec.get("raw_state") or "")
                        v_keys = [f"img_{i}" for i in range(len(imgs))]
                        ids, q_sp, o_sps, ph = _tokenize_decision_sequence(
                            tokenizer,
                            state_text=state_s,
                            question=rec["question"],
                            options=pairs,
                            max_seq_len=args.max_seq_len,
                            known_media_keys=v_keys,
                        )
                        qt = torch.tensor([KIND_TO_TYPE_ID.get(kind, 0)], device=device)
                        out = model.forward_decisions(
                            input_ids=ids.to(device=device),
                            question_spans=[q_sp],
                            option_spans=[o_sps],
                            q_types=qt,
                            pixel_values=pv,
                            image_position_ids=ip_ids,
                            placeholder_spans=ph,
                            media_keys=v_keys,
                        )
                        gold_vec = torch.tensor([aligned["gold_probs"]], device=device, dtype=torch.float32)
                        has_tp = aligned.get("teacher_probs") is not None
                        has_tl = aligned.get("teacher_logits") is not None
                        if (has_tp or has_tl) and float(args.kd_weight) > 0.0:
                            t_probs = (
                                torch.tensor([aligned["teacher_probs"]], device=device, dtype=torch.float32)
                                if has_tp
                                else None
                            )
                            t_logits = (
                                torch.tensor([aligned["teacher_logits"]], device=device, dtype=torch.float32)
                                if has_tl
                                else None
                            )
                            sub_loss, _ = logit_distillation_loss(
                                out["logits"],
                                gold_vec,
                                out["opt_mask"],
                                out["q_types"],
                                out["q_num_opts"],
                                teacher_probs=t_probs,
                                has_teacher_probs=(torch.tensor([True], device=device) if has_tp else None),
                                teacher_logits=t_logits,
                                has_teacher_logits=(torch.tensor([True], device=device) if has_tl else None),
                                mode=("wclip_kd" if args.disagreement_policy == "wclip" else "temp_kl"),
                                alpha_kd=float(args.kd_weight),
                                tau=float(args.kd_tau),
                                use_wclip=(args.disagreement_policy == "wclip"),
                                w_brier=float(args.brier_weight),
                                reduction="mean",
                            )
                        else:
                            sub_loss, _ = typed_proper_scoring_loss(
                                out["logits"],
                                gold_vec,
                                out["opt_mask"],
                                out["q_types"],
                                out["q_num_opts"],
                                w_brier=float(args.brier_weight),
                                reduction="mean",
                            )

                        # Option permutation / noul polarity-key flip consistency regularizers
                        if kind == "noul" and float(args.noul_polarity_weight) > 0.0 and len(pairs) == 2:
                            flipped_pairs = [pairs[1], pairs[0]]
                            f_ids, f_q, f_o, f_ph = _tokenize_decision_sequence(
                                tokenizer,
                                state_text=state_s,
                                question=rec["question"],
                                options=flipped_pairs,
                                max_seq_len=args.max_seq_len,
                                known_media_keys=v_keys,
                            )
                            f_out = model.forward_decisions(
                                input_ids=f_ids.to(device=device),
                                question_spans=[f_q],
                                option_spans=[f_o],
                                q_types=qt,
                                pixel_values=pv,
                                image_position_ids=ip_ids,
                                placeholder_spans=f_ph,
                                media_keys=v_keys,
                            )
                            pol_kl, _ = perm_consistency_kl_loss(
                                torch.cat([out["logits"], f_out["logits"]], dim=0),
                                out["q_num_opts"].repeat(2),
                                torch.tensor([0, 0], device=device, dtype=torch.long),
                                torch.tensor([[0, 1], [1, 0]], device=device, dtype=torch.long),
                                tau=1.0,
                            )
                            sub_loss = sub_loss + float(args.noul_polarity_weight) * pol_kl
                        elif kind == "choice" and float(args.option_perm_weight) > 0.0 and len(pairs) >= 2:
                            perm_idx = list(range(len(pairs)))
                            rng.shuffle(perm_idx)
                            perm_pairs = [pairs[i] for i in perm_idx]
                            p_ids, p_q, p_o, p_ph = _tokenize_decision_sequence(
                                tokenizer,
                                state_text=state_s,
                                question=rec["question"],
                                options=perm_pairs,
                                max_seq_len=args.max_seq_len,
                                known_media_keys=v_keys,
                            )
                            p_out = model.forward_decisions(
                                input_ids=p_ids.to(device=device),
                                question_spans=[p_q],
                                option_spans=[p_o],
                                q_types=qt,
                                pixel_values=pv,
                                image_position_ids=ip_ids,
                                placeholder_spans=p_ph,
                                media_keys=v_keys,
                            )
                            k_len = len(pairs)
                            orig_row = list(range(k_len))
                            p_kl, _ = perm_consistency_kl_loss(
                                torch.cat([out["logits"], p_out["logits"]], dim=0),
                                out["q_num_opts"].repeat(2),
                                torch.tensor([0, 0], device=device, dtype=torch.long),
                                torch.tensor([orig_row, perm_idx], device=device, dtype=torch.long),
                                tau=1.0,
                            )
                            sub_loss = sub_loss + float(args.option_perm_weight) * p_kl
                    else:
                        continue

                (sub_loss / float(args.grad_accum)).backward()
                step_loss = step_loss + sub_loss.detach() / float(args.grad_accum)

            for pname, p in model.head.named_parameters():
                if p.grad is not None:
                    raise AssertionError(f"Invariant violation: frozen head.{pname} received non-None gradient in {st}!")
            mm_grad_sq = 0.0
            if model.mm_head is not None:
                for p in model.mm_head.parameters():
                    if p.grad is not None:
                        g = p.grad.detach().float()
                        mm_grad_sq += float(torch.sum(g * g).item())
            last_mm_head_grad_norm = math.sqrt(mm_grad_sq)
            mm_grad_norm_sum += last_mm_head_grad_norm

            torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
            optim.step()
            optim.zero_grad(set_to_none=True)
            running_loss += float(step_loss.item())
            running_n += 1

            if step % max(1, int(args.log_every)) == 0 or step == steps:
                avg_l = running_loss / max(1, running_n)
                avg_mm_gn = mm_grad_norm_sum / max(1, running_n)
                elapsed = time.monotonic() - t0
                print(
                    json.dumps(
                        {
                            "stage": st,
                            "step": step,
                            "steps": steps,
                            "loss": round(avg_l, 5),
                            "mm_head_grad_norm": round(last_mm_head_grad_norm, 6),
                            "mm_head_grad_norm_mean": round(avg_mm_gn, 6),
                            "elapsed_s": round(elapsed, 2),
                            **counts,
                        }
                    ),
                    flush=True,
                )
                running_loss = 0.0
                running_n = 0
                mm_grad_norm_sum = 0.0

            if step % max(1, int(args.save_every)) == 0 or step == steps:
                saved_ckpt = model.save_pretrained(args.out_dir / f"{st}_step{step}", tokenizer_dir=tok_src_dir)
                _emit_split_receipt_for_ckpt(saved_ckpt)

    final_dir = model.save_pretrained(args.out_dir / "final", tokenizer_dir=tok_src_dir)
    _emit_split_receipt_for_ckpt(final_dir)
    print(json.dumps({"status": "completed", "final_checkpoint": str(final_dir)}), flush=True)
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    if args.plan_only:
        print(json.dumps(_build_plan_dict(args), indent=2))
        return 0

    if args.preflight_audit:
        fw_probe, fw_registries = build_mandatory_holdout_probe_from_args(args)
        unprotected = bool(args.allow_unprotected_no_firewall)
        audited = _collect_audited_streams(args, fw_probe)
        report = build_preflight_audit_report(
            entry_point="scripts/train_herb_150m_ge2_graft.py",
            input_files=audited["input_files"],
            firewall_registries=fw_registries,
            stream_audits=audited["stream_audits"],
            allow_unprotected_no_firewall=unprotected,
            gate_failure_reasons=audited["gate_failures"],
            extra={"stages": _normalize_stage(args.stage)},
        )
        print(json.dumps(report, indent=2))
        return 0 if report["gate_pass"] else 2

    return _run_training(args)


if __name__ == "__main__":
    raise SystemExit(main())
