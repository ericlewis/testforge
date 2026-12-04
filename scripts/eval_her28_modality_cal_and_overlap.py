#!/usr/bin/env python3
"""HER-28: Disjoint Modality-Aware Calibration & Full Panel-Comparable Identity Overlap Audit.

Evaluates raw vs text-only vs modality-aware calibration on `arm_2g_modulewise` raw weights
(`herb_eg2_config.json.raw_bak` baseline) on `codex-banana` (`$0`), comparing:
  - `raw_uncalibrated` (`cal_a=0, cal_b=0`)
  - `text_only_legacy` (text-fitted `cal_a/b` applied globally across all modalities)
  - `text_cal_keep_mm_unscaled` (`cal_a/b` on text, `[0,0,0]` explicit on vision/audio/omni_av)
  - `modality_aware_per_modality` (per-modality disjoint fit + disjoint OOD gate per modality)
  - `modality_aware_unconstrained_audio` (same, ablating audio `a < 0` vs `a >= 0`)

And executes a full panel-comparable identity overlap audit across:
  - `sealed_gate` (`eval_invariance_gate_v1/sealed_gate.jsonl`)
  - `cert_suite_v2` (`real_box_cert_v2`, `multi_image_box_cert_v2`, `realworld_multimodal_v2`, `needle_32k_cert_v2_manifest.jsonl`)
  - `cert_suite_v2_confirm` (METADATA / HASHES ONLY — zero holdout scoring!)
  - `audio_decision_sealed_v1` (`eval_sealed.parquet` + WAV/image asset hashes)
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
import re
import sys
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import soundfile as sf
import torch
from PIL import Image

_REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(_REPO_ROOT / "src"), str(_REPO_ROOT / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from build_realworld_multimodal_v2 import load_realworld_v2_as_ood_items  # noqa: E402
from calibrate_eg2 import (  # noqa: E402
    DEFAULT_FIT_PARQUET,
    DEFAULT_TEXT_OOD_VAL_PARQUETS,
    _compute_group_balanced_weights,
    _convert_mm_split_items,
    collect_raw_eg2_logits,
    evaluate_calibrator_on_records,
    fit_and_gate_eg2_calibrator,
    fit_modality_aware_eg2_calibrators,
    parse_eg2_eval_cal_parquet,
)
from eval_cert_v2_eg2 import (  # noqa: E402
    _augment_transfer_cp95,
    score_box_records_at_threshold,
    score_eg2_box_cases,
    score_realworld_v2_eg2,
)
from diag_eg2_stage2_ab import fit_dev_and_transfer_to_sealed  # noqa: E402
from diag_eg2_stage2_d import clopper_pearson_one_sided_upper  # noqa: E402
from fit_mm_calibration import (  # noqa: E402
    build_audio_splits,
    build_omni_av_splits,
    build_vision_splits,
)
from train_omni_v3_audio_lora import load_audio_decision_rows, normalize_audio_row  # noqa: E402
from testforge.calibration.calibrator import LogCardinalityTemperatureCalibrator  # noqa: E402
from testforge.calibration.metrics import evaluate_predictions  # noqa: E402
from testforge.core.types import KIND_TO_TYPE_ID  # noqa: E402
from testforge.eval.di_herb_eg2_engine import resolve_eg2_processor, resolve_eg2_processor_source  # noqa: E402
from testforge.eval.multi_image_box_bench import generate_multi_image_box_suite  # noqa: E402
from testforge.modeling.herb_embeddinggemma2 import (  # noqa: E402
    HerbEmbeddingGemma2Config,
    load_eg2_checkpoint,
    ordered_option_pairs,
    resolve_eg2_modality_calibrator,
)

_WS_RE = re.compile(r"\s+")
_COCO_RE = re.compile(r"_(\d{6,12})(?:\.\w+)?$")


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_text(text: str) -> str:
    return _sha256_bytes(text.encode("utf-8"))


def _canonical_state_str(state: Any) -> str:
    if state is None:
        return ""
    if isinstance(state, str):
        return state
    return json.dumps(state, ensure_ascii=False, sort_keys=True)


def _norm_text(s: Any) -> str:
    return _WS_RE.sub(" ", str(s or "").strip().lower())


def _sq_hashes(state: Any, question: str) -> tuple[str, str, str, str]:
    st_raw = _canonical_state_str(state)
    q_raw = str(question or "").strip()
    can_sq = _sha256_text(f"{st_raw}\n||{q_raw}")
    norm_sq = _sha256_text(f"{_norm_text(st_raw)}\n||{_norm_text(q_raw)}")
    st_only = _sha256_text(_norm_text(st_raw)) if _norm_text(st_raw) else ""
    q_only = _sha256_text(_norm_text(q_raw)) if _norm_text(q_raw) else ""
    return can_sq, norm_sq, st_only, q_only


def _image_rgb_sha256(img: Image.Image) -> str:
    return _sha256_bytes(img.convert("RGB").tobytes())


def _audio_pcm_sha256(wav: np.ndarray) -> str:
    arr = np.asarray(wav, dtype=np.float32)
    if arr.ndim > 1:
        arr = arr.mean(axis=1)
    return _sha256_bytes(np.ascontiguousarray(arr, dtype=np.float32).tobytes())


def _extract_coco_id(val: Any) -> str | None:
    if val is None:
        return None
    s = str(val).strip()
    if not s:
        return None
    if s.isdigit():
        return str(int(s))
    m = _COCO_RE.search(s)
    if m:
        return str(int(m.group(1)))
    return None


def compute_item_identities(item: Mapping[str, Any]) -> dict[str, Any]:
    """Extract all comparable identity keys from a candidate calibration/eval item."""
    q = str(item.get("question") or item.get("instructions") or "")
    can_sq, norm_sq, st_only, q_only = _sq_hashes(item.get("state"), q)
    img_raw: set[str] = set()
    img_rgb: set[str] = set()
    aud_raw: set[str] = set()
    aud_pcm: set[str] = set()
    coco_ids: set[str] = set()

    for k in ("image_raw_sha256", "scene_raw_sha256", "exemplar_raw_sha256"):
        if item.get(k):
            img_raw.add(str(item[k]))
    for k in ("image_rgb_sha256", "scene_rgb_sha256", "exemplar_rgb_sha256"):
        if item.get(k):
            img_rgb.add(str(item[k]))
    if item.get("audio_sha256"):
        aud_raw.add(str(item["audio_sha256"]))
    for k in ("coco_image_id", "exemplar_coco_image_id", "image_source"):
        cid = _extract_coco_id(item.get(k))
        if cid:
            coco_ids.add(cid)

    raw_imgs = item.get("images", item.get("image"))
    if raw_imgs is not None:
        imgs = list(raw_imgs) if isinstance(raw_imgs, (list, tuple)) else [raw_imgs]
        for im in imgs:
            if isinstance(im, Image.Image):
                img_rgb.add(_image_rgb_sha256(im))

    raw_aud = item.get("audio")
    if raw_aud is not None:
        if isinstance(raw_aud, Mapping) and "array" in raw_aud:
            aud_pcm.add(_audio_pcm_sha256(np.asarray(raw_aud["array"], dtype=np.float32)))
        elif isinstance(raw_aud, np.ndarray):
            aud_pcm.add(_audio_pcm_sha256(raw_aud))

    ids: set[str] = set()
    for ik in ("id", "case_id", "item_id"):
        if item.get(ik):
            ids.add(str(item[ik]))

    return {
        "canonical_sq": can_sq,
        "norm_sq": norm_sq,
        "state_only": st_only,
        "question_only": q_only,
        "image_raw_sha256": img_raw,
        "image_rgb_sha256": img_rgb,
        "audio_raw_sha256": aud_raw,
        "audio_pcm_sha256": aud_pcm,
        "coco_ids": coco_ids,
        "ids": ids,
    }


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        raise FileNotFoundError(f"Missing blocked panel manifest: {path}")
    return [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


def build_blocked_panel_index(
    *,
    sealed_gate_path: Path,
    cert_v2_dir: Path,
    confirm_meta_dir: Path,
    audio_sealed_dir: Path,
) -> dict[str, dict[str, Any]]:
    """Index comparable identities across sealed_gate, cert_suite_v2, confirm metadata, and audio_sealed."""
    panels: dict[str, dict[str, Any]] = {}

    def _new_panel(group: str, path: Path, keys_desc: Sequence[str], n_rows: int) -> dict[str, Any]:
        return {
            "panel_group": group,
            "manifest_path": str(path),
            "manifest_sha256": _sha256_bytes(path.read_bytes()),
            "n_rows": n_rows,
            "comparable_identity_key": list(keys_desc),
            "canonical_sq": set(),
            "norm_sq": set(),
            "state_only": set(),
            "question_only": set(),
            "image_raw_sha256": set(),
            "image_rgb_sha256": set(),
            "audio_raw_sha256": set(),
            "audio_pcm_sha256": set(),
            "coco_ids": set(),
            "ids": set(),
        }

    def _add_row_text_and_ids(blk: dict[str, Any], row: Mapping[str, Any], q_keys: Sequence[str]) -> None:
        q = ""
        for qk in q_keys:
            if row.get(qk):
                q = str(row[qk])
                break
        can_sq, norm_sq, st_only, q_only = _sq_hashes(row.get("state"), q)
        if q:
            blk["canonical_sq"].add(can_sq)
            blk["norm_sq"].add(norm_sq)
            blk["question_only"].add(q_only)
        if st_only:
            blk["state_only"].add(st_only)
        for ik in ("id", "case_id", "item_id"):
            if row.get(ik):
                blk["ids"].add(str(row[ik]))

    # 1. sealed_gate
    sg_rows = _read_jsonl(sealed_gate_path)
    sg = _new_panel("sealed_gate", sealed_gate_path, ["state", "question", "family_id", "view_id"], len(sg_rows))
    for r in sg_rows:
        _add_row_text_and_ids(sg, r, ("question",))
    panels["sealed_gate"] = sg

    # 2a. cert_v2 real_box
    rb_p = cert_v2_dir / "real_box_cert_v2" / "manifest_cert_v2.jsonl"
    rb_rows = _read_jsonl(rb_p)
    rb = _new_panel(
        "cert_suite_v2", rb_p, ["exemplar_raw_sha256", "scene_raw_sha256", "coco_image_id", "instructions"], len(rb_rows)
    )
    for r in rb_rows:
        _add_row_text_and_ids(rb, r, ("instructions", "description"))
        for hk in ("scene_raw_sha256", "exemplar_raw_sha256"):
            if r.get(hk):
                rb["image_raw_sha256"].add(str(r[hk]))
        if r.get("scene_rgb_sha256"):
            rb["image_rgb_sha256"].add(str(r["scene_rgb_sha256"]))
        for ck in ("coco_image_id", "exemplar_coco_image_id"):
            cid = _extract_coco_id(r.get(ck))
            if cid:
                rb["coco_ids"].add(cid)
        for pk_field in ("scene_path", "exemplar_path"):
            p = Path(str(r.get(pk_field) or ""))
            if not p.is_file():
                p = rb_p.parent / "images" / p.name
            if p.is_file():
                with Image.open(p) as im:
                    rb["image_rgb_sha256"].add(_image_rgb_sha256(im))
    panels["cert_v2_real_box"] = rb

    # 2b. cert_v2 multi_image_box
    mib_p = cert_v2_dir / "multi_image_box_cert_v2" / "manifest_cert_v2.jsonl"
    mib_rows = _read_jsonl(mib_p)
    mib = _new_panel("cert_suite_v2", mib_p, ["scene_sha256", "exemplar_sha256", "category", "instructions"], len(mib_rows))
    for r in mib_rows:
        _add_row_text_and_ids(mib, r, ("instructions",))
        for pk_field in ("scene_path", "exemplar_path"):
            p = Path(str(r.get(pk_field) or ""))
            if not p.is_file():
                p = mib_p.parent / "images" / p.name
            if p.is_file():
                mib["image_raw_sha256"].add(_sha256_bytes(p.read_bytes()))
                with Image.open(p) as im:
                    mib["image_rgb_sha256"].add(_image_rgb_sha256(im))
    panels["cert_v2_multi_image_box"] = mib

    # 2c. cert_v2 realworld_multimodal_v2
    rw_p = cert_v2_dir / "realworld_multimodal_v2" / "manifest.jsonl"
    rw_rows = _read_jsonl(rw_p)
    rw = _new_panel("cert_suite_v2", rw_p, ["image_rgb_sha256", "image_raw_sha256", "question", "benchmark"], len(rw_rows))
    for r in rw_rows:
        _add_row_text_and_ids(rw, r, ("question",))
        if r.get("image_raw_sha256"):
            rw["image_raw_sha256"].add(str(r["image_raw_sha256"]))
        if r.get("image_rgb_sha256"):
            rw["image_rgb_sha256"].add(str(r["image_rgb_sha256"]))
    panels["cert_v2_realworld_mm"] = rw

    # 2d. cert_v2 needle_32k
    n32_p = cert_v2_dir / "needle_32k_cert_v2_manifest.jsonl"
    n32_rows = _read_jsonl(n32_p)
    n32 = _new_panel("cert_suite_v2", n32_p, ["id", "case_seed", "filler_template", "gold_carrier"], len(n32_rows))
    for r in n32_rows:
        _add_row_text_and_ids(n32, r, ("question",))
    panels["cert_v2_needle_32k"] = n32

    # 3. cert_suite_v2_confirm (STRICTLY METADATA/HASHES ONLY - ZERO SCORING!)
    crb_p = confirm_meta_dir / "real_box_cert_v2_confirm" / "manifest_cert_v2.jsonl"
    crb_rows = _read_jsonl(crb_p)
    crb = _new_panel("cert_suite_v2_confirm", crb_p, ["exemplar_raw_sha256", "scene_raw_sha256", "coco_image_id"], len(crb_rows))
    for r in crb_rows:
        _add_row_text_and_ids(crb, r, ("instructions", "description"))
        for hk in ("scene_raw_sha256", "exemplar_raw_sha256"):
            if r.get(hk):
                crb["image_raw_sha256"].add(str(r[hk]))
        if r.get("scene_rgb_sha256"):
            crb["image_rgb_sha256"].add(str(r["scene_rgb_sha256"]))
        for ck in ("coco_image_id", "exemplar_coco_image_id"):
            cid = _extract_coco_id(r.get(ck))
            if cid:
                crb["coco_ids"].add(cid)
    panels["cert_v2_confirm_real_box"] = crb

    cmib_p = confirm_meta_dir / "multi_image_box_cert_v2_confirm" / "manifest_cert_v2_confirm.jsonl"
    cmib_rows = _read_jsonl(cmib_p)
    cmib = _new_panel("cert_suite_v2_confirm", cmib_p, ["case_id", "scene_path", "exemplar_path", "category"], len(cmib_rows))
    for r in cmib_rows:
        _add_row_text_and_ids(cmib, r, ("instructions",))
    panels["cert_v2_confirm_multi_image_box"] = cmib

    crw_p = confirm_meta_dir / "realworld_multimodal_v2_confirm" / "manifest.jsonl"
    crw_rows = _read_jsonl(crw_p)
    crw = _new_panel("cert_suite_v2_confirm", crw_p, ["image_rgb_sha256", "image_raw_sha256", "question"], len(crw_rows))
    for r in crw_rows:
        _add_row_text_and_ids(crw, r, ("question",))
        if r.get("image_raw_sha256"):
            crw["image_raw_sha256"].add(str(r["image_raw_sha256"]))
        if r.get("image_rgb_sha256"):
            crw["image_rgb_sha256"].add(str(r["image_rgb_sha256"]))
    panels["cert_v2_confirm_realworld_mm"] = crw

    cn32_p = confirm_meta_dir / "needle_32k_confirm_manifest.jsonl"
    cn32_rows = _read_jsonl(cn32_p)
    cn32 = _new_panel("cert_suite_v2_confirm", cn32_p, ["id", "state", "question"], len(cn32_rows))
    for r in cn32_rows:
        _add_row_text_and_ids(cn32, r, ("question",))
    panels["cert_v2_confirm_needle_32k"] = cn32

    # 4. audio_decision_sealed_v1
    aud_pq = audio_sealed_dir / "eval_sealed.parquet"
    if not aud_pq.is_file():
        raise FileNotFoundError(f"Missing audio_decision_sealed_v1 eval_sealed.parquet: {aud_pq}")
    aud_rows_raw = load_audio_decision_rows(audio_sealed_dir, split="eval")
    aud = _new_panel(
        "audio_sealed", aud_pq, ["audio_sha256", "audio_pcm_sha256", "image_rgb_sha256", "question", "id"], len(aud_rows_raw)
    )
    for r in aud_rows_raw:
        norm = normalize_audio_row(r, audio_sealed_dir)
        _add_row_text_and_ids(aud, {"state": norm["state_str"], "question": norm["question"], "id": norm["id"]}, ("question",))
        if r.get("audio_sha256"):
            aud["audio_raw_sha256"].add(str(r["audio_sha256"]))
        ap = Path(norm["audio_path"])
        if ap.is_file():
            aud["audio_raw_sha256"].add(_sha256_bytes(ap.read_bytes()))
            wav, _sr = sf.read(str(ap), dtype="float32")
            aud["audio_pcm_sha256"].add(_audio_pcm_sha256(wav))
        ip = norm.get("image_path")
        if ip is not None and Path(ip).is_file():
            ip_p = Path(ip)
            aud["image_raw_sha256"].add(_sha256_bytes(ip_p.read_bytes()))
            with Image.open(ip_p) as im:
                aud["image_rgb_sha256"].add(_image_rgb_sha256(im))
    panels["audio_decision_sealed_v1"] = aud
    return panels


def audit_and_filter_calibration_pools(
    named_pools: Mapping[str, Sequence[Mapping[str, Any]]],
    blocked_panels: Mapping[str, Mapping[str, Any]],
    *,
    drop_question_only_collisions: bool = False,
) -> tuple[dict[str, list[dict[str, Any]]], dict[str, Any]]:
    """Audit comparable identities across all candidate pools & filter any colliding item fail-closed."""
    # Aggregate all blocked keys for O(1) collision checking while keeping per-panel counts
    panel_summary: dict[str, Any] = {}
    filtered_pools: dict[str, list[dict[str, Any]]] = {}
    pre_overlap_events: list[dict[str, Any]] = []

    def _check_item(ident: Mapping[str, Any], pdata: Mapping[str, Any]) -> list[str]:
        hits: list[str] = []
        if ident["canonical_sq"] in pdata["canonical_sq"]:
            hits.append("canonical_sq")
        if ident["norm_sq"] in pdata["norm_sq"]:
            hits.append("norm_sq")
        if ident["image_raw_sha256"] & pdata["image_raw_sha256"]:
            hits.append("image_raw_sha256")
        if ident["image_rgb_sha256"] & pdata["image_rgb_sha256"]:
            hits.append("image_rgb_sha256")
        if ident["audio_raw_sha256"] & pdata["audio_raw_sha256"]:
            hits.append("audio_raw_sha256")
        if ident["audio_pcm_sha256"] & pdata["audio_pcm_sha256"]:
            hits.append("audio_pcm_sha256")
        if ident["coco_ids"] & pdata["coco_ids"]:
            hits.append("coco_image_id")
        if ident["ids"] & pdata["ids"]:
            hits.append("id")
        if drop_question_only_collisions and ident["question_only"] in pdata["question_only"]:
            hits.append("question_only")
        return hits

    kept_identities_by_pool: dict[str, list[dict[str, Any]]] = {}
    for pool_name, items in named_pools.items():
        kept: list[dict[str, Any]] = []
        kept_ids: list[dict[str, Any]] = []
        dropped = 0
        for idx, it in enumerate(items):
            ident = compute_item_identities(it)
            row_hits: dict[str, list[str]] = {}
            for pname, pdata in blocked_panels.items():
                h = _check_item(ident, pdata)
                if h:
                    row_hits[pname] = h
            if row_hits:
                dropped += 1
                pre_overlap_events.append(
                    {
                        "pool": pool_name,
                        "index": idx,
                        "source": str(it.get("source", "")),
                        "question": str(it.get("question", ""))[:120],
                        "collisions": row_hits,
                    }
                )
            else:
                kept.append(dict(it))
                kept_ids.append(ident)
        filtered_pools[pool_name] = kept
        kept_identities_by_pool[pool_name] = kept_ids

    # Build final post-filter 0-overlap matrix + comparable-identity coverage stats
    for pname, pdata in blocked_panels.items():
        by_pool: dict[str, Any] = {}
        tot_overlaps = 0
        for pool_name, idents in kept_identities_by_pool.items():
            counts = {
                "canonical_sq_overlap": sum(1 for idd in idents if idd["canonical_sq"] in pdata["canonical_sq"]),
                "norm_sq_overlap": sum(1 for idd in idents if idd["norm_sq"] in pdata["norm_sq"]),
                "image_raw_sha256_overlap": sum(1 for idd in idents if bool(idd["image_raw_sha256"] & pdata["image_raw_sha256"])),
                "image_rgb_sha256_overlap": sum(1 for idd in idents if bool(idd["image_rgb_sha256"] & pdata["image_rgb_sha256"])),
                "audio_raw_sha256_overlap": sum(1 for idd in idents if bool(idd["audio_raw_sha256"] & pdata["audio_raw_sha256"])),
                "audio_pcm_sha256_overlap": sum(1 for idd in idents if bool(idd["audio_pcm_sha256"] & pdata["audio_pcm_sha256"])),
                "coco_image_id_overlap": sum(1 for idd in idents if bool(idd["coco_ids"] & pdata["coco_ids"])),
                "id_overlap": sum(1 for idd in idents if bool(idd["ids"] & pdata["ids"])),
            }
            tot_overlaps += sum(counts.values())
            by_pool[pool_name] = {"n_kept": len(idents), **counts}
        if tot_overlaps != 0:
            raise RuntimeError(f"Post-filter firewall violation against {pname}: total={tot_overlaps}")
        panel_summary[pname] = {
            "panel_group": pdata["panel_group"],
            "manifest_path": pdata["manifest_path"],
            "manifest_sha256": pdata["manifest_sha256"],
            "n_rows": pdata["n_rows"],
            "comparable_identity_key": pdata["comparable_identity_key"],
            "indexed_counts": {
                "canonical_sq": len(pdata["canonical_sq"]),
                "image_raw_sha256": len(pdata["image_raw_sha256"]),
                "image_rgb_sha256": len(pdata["image_rgb_sha256"]),
                "audio_raw_sha256": len(pdata["audio_raw_sha256"]),
                "audio_pcm_sha256": len(pdata["audio_pcm_sha256"]),
                "coco_ids": len(pdata["coco_ids"]),
            },
            "post_filter_total_overlap": tot_overlaps,
            "by_pool": by_pool,
        }

    # Check comparable identity coverage per pool
    pool_coverage = {}
    for pool_name, idents in kept_identities_by_pool.items():
        n_k = len(idents)
        pool_coverage[pool_name] = {
            "n_input": len(named_pools[pool_name]),
            "n_kept": n_k,
            "n_excluded_collisions": len(named_pools[pool_name]) - n_k,
            "has_text_sq_pct": round(100.0 * sum(1 for idd in idents if idd["canonical_sq"]) / max(1, n_k), 2),
            "has_image_rgb_hash_pct": round(100.0 * sum(1 for idd in idents if idd["image_rgb_sha256"]) / max(1, n_k), 2),
            "has_audio_pcm_hash_pct": round(100.0 * sum(1 for idd in idents if idd["audio_pcm_sha256"]) / max(1, n_k), 2),
        }

    audit = {
        "schema_version": "eg2_modality_aware_panel_comparable_overlap_v1",
        "audit_mode": "PANEL_COMPARABLE_IDENTITIES_ZERO_CONFIRM_SCORING",
        "pre_filter_collision_count": len(pre_overlap_events),
        "pre_filter_collisions": pre_overlap_events,
        "post_filter_total_overlap": 0,
        "verdict": "FULL_ZERO_OVERLAP_PANEL_COMPARABLE",
        "pool_identity_coverage": pool_coverage,
        "blocked_panels": panel_summary,
    }
    return filtered_pools, audit


def _attach_pope_coco_ids(mm_items: list[dict[str, Any]], pope_ds: Sequence[Mapping[str, Any]] | None = None) -> None:
    """Best-effort annotation not needed unless explicit COCO ID present; RGB hashes always cover POPE."""
    del mm_items, pope_ds


def _eval_raw_records_with_cfg(
    raw_by_modality: Mapping[str, tuple[list[list[float]], list[list[float]], list[int]]],
    cfg_patch: Mapping[str, Any],
) -> dict[str, Any]:
    """Evaluate exact FP64 calibration metrics across text, vision, audio, and omni_av raw pools."""
    out: dict[str, Any] = {}
    for mod, (zs, ys, ts) in raw_by_modality.items():
        if not zs:
            continue
        ca, cb = resolve_eg2_modality_calibrator(cfg_patch, mod)
        cal = LogCardinalityTemperatureCalibrator(ca, cb)
        res = evaluate_calibrator_on_records(zs, ys, ts, cal)
        out[mod] = {
            "cal_a": [round(float(x), 6) for x in ca],
            "cal_b": [round(float(x), 6) for x in cb],
            "overall": res["overall"],
            "by_primitive": res["by_primitive"],
        }
    return out


def _eval_audio_sealed_from_raw(
    *,
    real_logits: Sequence[Sequence[float]],
    silence_logits: Sequence[Sequence[float]],
    targets: Sequence[Sequence[float]],
    qtypes: Sequence[int],
    families: Sequence[str],
    cfg_patch: Mapping[str, Any],
) -> dict[str, Any]:
    ca, cb = resolve_eg2_modality_calibrator(cfg_patch, "audio")
    cal = LogCardinalityTemperatureCalibrator(ca, cb)
    probs_r: list[list[float]] = []
    hits_r = hits_s = flips = 0
    by_fam: dict[str, list[int]] = collections.defaultdict(list)
    for zr, zs, y, qt, fam in zip(real_logits, silence_logits, targets, qtypes, families):
        pr = cal.calibrate_probs(zr, int(qt)).tolist()
        ps = cal.calibrate_probs(zs, int(qt)).tolist()
        probs_r.append(pr)
        gidx = int(np.argmax(y))
        hr = int(int(np.argmax(pr)) == gidx)
        hs = int(int(np.argmax(ps)) == gidx)
        hits_r += hr
        hits_s += hs
        flips += int(int(np.argmax(pr)) != int(np.argmax(ps)))
        by_fam[fam].append(hr)
    ev = evaluate_predictions(probs_r, list(targets), list(qtypes))
    n = max(1, len(targets))
    return {
        "n": len(targets),
        "audio_cal_a": [round(float(x), 6) for x in ca],
        "audio_cal_b": [round(float(x), 6) for x in cb],
        "real_acc": round(hits_r / n, 5),
        "silence_acc": round(hits_s / n, 5),
        "real_minus_silence_lift_pp": round((hits_r - hits_s) / n * 100.0, 3),
        "flip_rate": round(flips / n, 5),
        "ece": round(float(ev["ece"]), 5),
        "nll": round(float(ev["soft_nll"]), 5),
        "brier": round(float(ev["brier"]), 5),
        "mean_conf": round(float(ev["mean_conf"]), 5),
        "by_family_acc": {k: round(sum(v) / len(v), 4) for k, v in sorted(by_fam.items())},
    }


def _eval_realworld_v2_from_raw(
    items: Sequence[Any],
    real_logits: Sequence[Sequence[float]],
    blank_logits: Sequence[Sequence[float]],
    swap_logits: Sequence[Sequence[float]],
    cfg_patch: Mapping[str, Any],
) -> dict[str, Any]:
    ca, cb = resolve_eg2_modality_calibrator(cfg_patch, "vision")
    cal = LogCardinalityTemperatureCalibrator(ca, cb)
    probs_r: list[list[float]] = []
    targets: list[list[float]] = []
    qtypes: list[int] = []
    hits_r = hits_b = hits_s = flips_b = flips_s = 0
    for it, zr, zb, zs in zip(items, real_logits, blank_logits, swap_logits):
        qt = KIND_TO_TYPE_ID.get(str(it.kind).lower(), 0)
        pr = cal.calibrate_probs(zr, qt).tolist()
        pb = cal.calibrate_probs(zb, qt).tolist()
        ps = cal.calibrate_probs(zs, qt).tolist()
        gidx = list(it.option_keys).index(str(it.gold_label))
        probs_r.append(pr)
        targets.append([1.0 if j == gidx else 0.0 for j in range(len(it.option_keys))])
        qtypes.append(qt)
        ir, ib, isw = int(np.argmax(pr)), int(np.argmax(pb)), int(np.argmax(ps))
        hits_r += int(ir == gidx)
        hits_b += int(ib == gidx)
        hits_s += int(isw == gidx)
        flips_b += int(ir != ib)
        flips_s += int(ir != isw)
    ev = evaluate_predictions(probs_r, targets, qtypes)
    n = max(1, len(items))
    return {
        "n": len(items),
        "vision_cal_a": [round(float(x), 6) for x in ca],
        "vision_cal_b": [round(float(x), 6) for x in cb],
        "real_acc": round(hits_r / n, 5),
        "blank_acc": round(hits_b / n, 5),
        "swap_acc": round(hits_s / n, 5),
        "real_minus_blank_lift_pp": round((hits_r - hits_b) / n * 100.0, 2),
        "real_minus_swap_lift_pp": round((hits_r - hits_s) / n * 100.0, 2),
        "blank_flip_rate": round(flips_b / n, 4),
        "swap_flip_rate": round(flips_s / n, 4),
        "ece": round(float(ev["ece"]), 5),
        "nll": round(float(ev["soft_nll"]), 5),
        "brier": round(float(ev["brier"]), 5),
    }


def _check_mm_override_conditioning(
    modality: str,
    fit_report: Mapping[str, Any] | None,
    cfg_patch: Mapping[str, Any],
    *,
    min_fit_n: int = 1000,
    max_abs_a_bound: float = 2.45,
    max_abs_b_bound: float = 0.5,
) -> tuple[bool, dict[str, Any]]:
    """Reject small-sample or optimizer-saturated multimodal calibration overrides on disjoint dev splits."""
    key_map = {
        "vision": ("vision_cal_a", "vision_cal_b"),
        "audio": ("audio_cal_a", "audio_cal_b"),
        "omni_av": ("omni_cal_a", "omni_cal_b"),
    }
    ak, bk = key_map[modality]
    a_vec = [float(x) for x in cfg_patch.get(ak, [0.0, 0.0, 0.0])]
    b_vec = [float(x) for x in cfg_patch.get(bk, [0.0, 0.0, 0.0])]
    mod_rep = ((fit_report or {}).get("modalities") or {}).get(modality) or {}
    gate_passed = bool(mod_rep.get("gate_passed"))
    fit_summary = mod_rep.get("fit_summary") or {}
    if isinstance(fit_summary.get("n"), (int, float)):
        n_fit = int(fit_summary["n"])
    else:
        n_fit = sum(
            int(v.get("n") or 0)
            for v in fit_summary.values()
            if isinstance(v, Mapping)
        )
    max_abs_a = max((abs(x) for x in a_vec), default=0.0)
    max_abs_b = max((abs(x) for x in b_vec), default=0.0)
    has_nonzero = any(abs(x) > 1e-9 for x in (*a_vec, *b_vec))

    reasons: list[str] = []
    if not gate_passed:
        reasons.append("disjoint_ood_gate_failed")
    if not has_nonzero:
        reasons.append("identity_zero_override")
    if n_fit < min_fit_n:
        reasons.append(f"insufficient_fit_support(n={n_fit}<{min_fit_n})")
    if max_abs_a >= max_abs_a_bound:
        reasons.append(f"saturated_log_scale(max_abs_a={max_abs_a:.4f}>={max_abs_a_bound})")
    if max_abs_b >= max_abs_b_bound:
        reasons.append(f"excessive_bias_shift(max_abs_b={max_abs_b:.4f}>={max_abs_b_bound})")

    accepted = len(reasons) == 0
    return accepted, {
        "accepted": accepted,
        "gate_passed": gate_passed,
        "n_fit": n_fit,
        "max_abs_a": round(max_abs_a, 6),
        "max_abs_b": round(max_abs_b, 6),
        "rejection_reasons": reasons,
    }


def select_her28_recommended_regime(
    regimes_out: Mapping[str, Mapping[str, Any]],
    *,
    min_mm_fit_n: int = 1000,
    max_abs_a_bound: float = 2.45,
    max_abs_b_bound: float = 0.5,
) -> tuple[str, dict[str, Any]]:
    """Select the safest non-regressing regime purely from disjoint dev OOD + parameter conditioning checks."""
    raw_text_ood = (
        (regimes_out.get("raw_uncalibrated", {}).get("disjoint_ood_eval") or {})
        .get("text", {})
        .get("overall", {})
    )
    raw_text_ece = float(raw_text_ood.get("ece", 1.0))
    raw_text_nll = float(raw_text_ood.get("soft_nll", 1e9))

    candidate_checks: dict[str, Any] = {}
    for candidate_name, mods_to_check in (
        ("modality_aware_per_modality_nonsharp", ("vision", "audio", "omni_av")),
        ("modality_aware_keep_audio_unscaled", ("vision",)),
    ):
        r_entry = regimes_out.get(candidate_name)
        if not r_entry:
            continue
        mod_checks = {
            m: _check_mm_override_conditioning(
                m,
                r_entry.get("fit_report"),
                r_entry.get("config_patch", {}),
                min_fit_n=min_mm_fit_n,
                max_abs_a_bound=max_abs_a_bound,
                max_abs_b_bound=max_abs_b_bound,
            )
            for m in mods_to_check
        }
        all_ok = all(ok for ok, _ in mod_checks.values())
        candidate_checks[candidate_name] = {
            "accepted": all_ok,
            "modality_checks": {m: detail for m, (_, detail) in mod_checks.items()},
        }
        if all_ok:
            return candidate_name, candidate_checks

    text_unscaled = regimes_out.get("text_cal_keep_mm_unscaled", {})
    t_ood = (text_unscaled.get("disjoint_ood_eval") or {}).get("text", {}).get("overall", {})
    if t_ood and float(t_ood.get("ece", 1.0)) <= raw_text_ece and float(t_ood.get("soft_nll", 1e9)) <= raw_text_nll:
        return "text_cal_keep_mm_unscaled", candidate_checks
    return "raw_uncalibrated", candidate_checks


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ckpt-dir", type=Path, required=True)
    ap.add_argument("--processor-path", type=str, required=True)
    ap.add_argument("--eval-cal-dir", type=Path, required=True)
    ap.add_argument("--sealed-gate-path", type=Path, required=True)
    ap.add_argument("--cert-v2-dir", type=Path, required=True)
    ap.add_argument("--confirm-meta-dir", type=Path, required=True)
    ap.add_argument("--audio-sealed-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--mm-pope-n", type=int, default=400)
    ap.add_argument("--mm-aokvqa-n", type=int, default=400)
    ap.add_argument("--mm-ai2d-n", type=int, default=300)
    ap.add_argument("--mm-adb-n", type=int, default=600)
    ap.add_argument("--mm-esc50-n", type=int, default=300)
    ap.add_argument("--mm-av-pairs", type=int, default=200)
    ap.add_argument("--max-seq-len", type=int, default=8192)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--device", type=str, default="cuda")
    ap.add_argument("--write-winner-config-path", type=Path, default=None)
    args = ap.parse_args(argv)

    t0 = time.perf_counter()
    ckpt_dir = args.ckpt_dir.expanduser().resolve()
    raw_bak = ckpt_dir / "herb_eg2_config.json.raw_bak"
    if not raw_bak.is_file():
        raise FileNotFoundError(f"Expected raw baseline config at {raw_bak}")
    raw_bak_obj = json.loads(raw_bak.read_text(encoding="utf-8"))
    if any(abs(float(x)) > 1e-9 for x in (*raw_bak_obj.get("cal_a", []), *raw_bak_obj.get("cal_b", []))):
        raise ValueError(f"Expected zero raw calibration in {raw_bak}, got {raw_bak_obj.get('cal_a')}")

    # 1. Build disjoint calibration fit & OOD pools
    eval_cal_dir = args.eval_cal_dir.expanduser()
    text_fit = parse_eg2_eval_cal_parquet(eval_cal_dir / DEFAULT_FIT_PARQUET)
    text_ood_splits = {
        (eval_cal_dir / fn).stem: parse_eg2_eval_cal_parquet(eval_cal_dir / fn)
        for fn in DEFAULT_TEXT_OOD_VAL_PARQUETS
        if (eval_cal_dir / fn).is_file()
    }
    v_fit_raw, v_test_raw = build_vision_splits(
        pope_n=args.mm_pope_n, aokvqa_n=args.mm_aokvqa_n, ai2d_n=args.mm_ai2d_n
    )
    a_fit_raw, a_test_raw = build_audio_splits(adb_max_rows=args.mm_adb_n, esc50_n=args.mm_esc50_n)
    av_fit_raw, av_test_raw = build_omni_av_splits(
        v_fit_raw, v_test_raw, a_fit_raw, a_test_raw, pairs_per_split=args.mm_av_pairs
    )

    candidate_pools: dict[str, list[dict[str, Any]]] = {
        "text_fit:v11_ood_cal": text_fit,
        **{f"text_ood:{k}": v for k, v in text_ood_splits.items()},
        "vision_fit": _convert_mm_split_items(v_fit_raw, domain="vision"),
        "vision_ood": _convert_mm_split_items(v_test_raw, domain="vision"),
        "audio_fit": _convert_mm_split_items(a_fit_raw, domain="audio"),
        "audio_ood": _convert_mm_split_items(a_test_raw, domain="audio"),
        "omni_av_fit": _convert_mm_split_items(av_fit_raw, domain="omni"),
        "omni_av_ood": _convert_mm_split_items(av_test_raw, domain="omni"),
    }

    # 2. Full Panel-Comparable Identity Overlap Check & fail-closed filtering
    blocked_panels = build_blocked_panel_index(
        sealed_gate_path=args.sealed_gate_path.expanduser(),
        cert_v2_dir=args.cert_v2_dir.expanduser(),
        confirm_meta_dir=args.confirm_meta_dir.expanduser(),
        audio_sealed_dir=args.audio_sealed_dir.expanduser(),
    )
    filtered_pools, overlap_audit = audit_and_filter_calibration_pools(candidate_pools, blocked_panels)

    out_dir = args.out_dir.expanduser()
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "calibration_overlap_audit.json").write_text(json.dumps(overlap_audit, indent=2) + "\n", encoding="utf-8")

    # 3. Load raw baseline model strictly with herb_eg2_config.json.raw_bak parameters
    device = torch.device(args.device if (args.device == "cpu" or torch.cuda.is_available()) else "cpu")
    fallback_proc = resolve_eg2_processor_source(str(ckpt_dir), processor_path=args.processor_path)
    model, processor = load_eg2_checkpoint(
        ckpt_dir,
        fallback_backbone_path=fallback_proc,
        device=device,
        dtype=torch.bfloat16 if device.type == "cuda" else torch.float32,
    )
    if args.processor_path.strip():
        processor = resolve_eg2_processor(
            str(ckpt_dir), processor_path=args.processor_path, backbone_model_id=model.config.backbone_name_or_path
        )
    model.config = HerbEmbeddingGemma2Config.from_dict(raw_bak_obj)

    # 4. Extract raw FP64 logits once across all disjoint fit & OOD pools
    raw_fit_records: dict[str, tuple[list[list[float]], list[list[float]], list[int], list[float]]] = {}
    for pname, mod_key in (
        ("text_fit:v11_ood_cal", "text"),
        ("vision_fit", "vision"),
        ("audio_fit", "audio"),
        ("omni_av_fit", "omni_av"),
    ):
        zs, ys, ts, kept = collect_raw_eg2_logits(
            model, processor, filtered_pools[pname], device=device, batch_size=args.batch_size, max_seq_len=args.max_seq_len
        )
        raw_fit_records[mod_key] = (zs, ys, ts, _compute_group_balanced_weights(kept))

    text_ood_records: dict[str, tuple[list[list[float]], list[list[float]], list[int]]] = {}
    for k in text_ood_splits:
        pname = f"text_ood:{k}"
        zs, ys, ts, _ = collect_raw_eg2_logits(
            model, processor, filtered_pools[pname], device=device, batch_size=args.batch_size, max_seq_len=args.max_seq_len
        )
        if zs:
            text_ood_records[k] = (zs, ys, ts)

    mm_ood_records: dict[str, dict[str, tuple[list[list[float]], list[list[float]], list[int]]]] = {}
    for pname, mod_key in (("vision_ood", "vision"), ("audio_ood", "audio"), ("omni_av_ood", "omni_av")):
        zs, ys, ts, _ = collect_raw_eg2_logits(
            model, processor, filtered_pools[pname], device=device, batch_size=args.batch_size, max_seq_len=args.max_seq_len
        )
        mm_ood_records[mod_key] = {pname: (zs, ys, ts)} if zs else {}

    pooled_ood_by_mod: dict[str, tuple[list[list[float]], list[list[float]], list[int]]] = {
        "text": (
            [z for zs, _, _ in text_ood_records.values() for z in zs],
            [y for _, ys, _ in text_ood_records.values() for y in ys],
            [t for _, _, ts in text_ood_records.values() for t in ts],
        ),
        "vision": mm_ood_records["vision"].get("vision_ood", ([], [], [])),
        "audio": mm_ood_records["audio"].get("audio_ood", ([], [], [])),
        "omni_av": mm_ood_records["omni_av"].get("omni_av_ood", ([], [], [])),
    }

    # 5. Extract raw logits once for held-out audio_sealed (240 Real & Silence) and realworld_multimodal_v2 (160)
    aud_raw_rows = load_audio_decision_rows(args.audio_sealed_dir.expanduser(), split="eval")[:240]
    aud_items = [normalize_audio_row(r, args.audio_sealed_dir.expanduser()) for r in aud_raw_rows]
    aud_real_in, aud_sil_in = [], []
    for it in aud_items:
        wav, _sr = sf.read(str(it["audio_path"]), dtype="float32")
        if wav.ndim > 1:
            wav = wav.mean(axis=1)
        sil = np.zeros_like(wav)
        img = Image.open(it["image_path"]).convert("RGB") if it.get("image_path") else None
        base = {
            "state": it["state_str"],
            "question": it["question"],
            "options": it["options"],
            "kind": it["task_type"],
            "images": [img] if img is not None else None,
        }
        aud_real_in.append({**base, "audio": wav})
        aud_sil_in.append({**base, "audio": sil})

    def _collect_presorted_raw_logits(
        in_rows: Sequence[Mapping[str, Any]],
    ) -> tuple[list[list[float]], list[list[float]], list[int], list[list[str]]]:
        from testforge.modeling.herb_embeddinggemma2 import move_model_inputs, prepare_eg2_decision_batch
        from calibrate_eg2 import align_target_vector

        zs_out, ys_out, ts_out, keys_out = [], [], [], []
        for row in in_rows:
            b = prepare_eg2_decision_batch(processor, [row], max_seq_len=args.max_seq_len)
            di = move_model_inputs(b["model_inputs"], device)
            with torch.inference_mode(), torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                res = model(
                    mode="decisions",
                    model_inputs=di,
                    question_spans=b["question_spans"],
                    option_spans=b["option_spans"],
                    q_types=b["q_types"].to(device=device),
                )
            keys = list(b["opt_keys"][0])
            k = len(keys)
            zs_out.append([float(x) for x in res["logits"][0, :k].detach().float().cpu().tolist()])
            if "target_map" in row:
                ys_out.append(align_target_vector(row["target_map"], row["kind"], keys))
            ts_out.append(int(b["q_types"][0].item()))
            keys_out.append(keys)
        return zs_out, ys_out, ts_out, keys_out

    aud_real_in_t = []
    aud_sil_in_t = []
    aud_families: list[str] = []
    _pos_noul = {"true", "yes", "1"}
    for it, rr, sr in zip(aud_items, aud_real_in, aud_sil_in):
        ks = [k for k, _ in ordered_option_pairs(it["options"], it["task_type"])]
        gidx = ks.index(str(it["gold_key"]))
        if it["task_type"] == "noul":
            is_pos = str(it["gold_key"]).strip().lower() in _pos_noul
            tmap = {"true": 1.0 if is_pos else 0.0, "false": 0.0 if is_pos else 1.0}
        else:
            tmap = {k: (1.0 if i == gidx else 0.0) for i, k in enumerate(ks)}
        aud_real_in_t.append({**rr, "target_map": tmap})
        aud_sil_in_t.append({**sr, "target_map": tmap})
        aud_families.append(str(it["family"]))

    aud_z_real, aud_y_real, aud_t_real, _ = _collect_presorted_raw_logits(aud_real_in_t)
    aud_z_sil, _, _, _ = _collect_presorted_raw_logits(aud_sil_in_t)

    # Realworld VQA (160 paired real / blank / swap)
    rw_items = load_realworld_v2_as_ood_items(args.cert_v2_dir.expanduser() / "realworld_multimodal_v2" / "manifest.jsonl")
    from testforge.eval.vision_ood_gate import make_blank_control_image

    def _rw_row(it: Any, img: Image.Image) -> dict[str, Any]:
        opts = it.options if it.options is not None else {"false": "No / False", "true": "Yes / True"}
        return {"state": it.state, "question": it.question, "options": opts, "kind": it.kind, "images": [img]}

    n_rw = len(rw_items)
    rw_z_real, _, _, rw_keys = _collect_presorted_raw_logits([_rw_row(it, it.image) for it in rw_items])
    rw_z_blank, _, _, _ = _collect_presorted_raw_logits([_rw_row(it, make_blank_control_image(it.image)) for it in rw_items])
    rw_z_swap, _, _, _ = _collect_presorted_raw_logits([_rw_row(it, rw_items[(i + max(1, n_rw // 3)) % n_rw].image) for i, it in enumerate(rw_items)])

    # Re-align rw_items gold_label to the actual option key order returned by prepare_eg2_decision_batch
    class _AlignedRWItem:
        def __init__(self, orig: Any, aligned_keys: Sequence[str]):
            self.kind = orig.kind
            self.option_keys = list(aligned_keys)
            gl = str(orig.gold_label)
            if gl not in self.option_keys and str(orig.kind).lower() == "noul":
                gl = "true" if gl.strip().lower() in _pos_noul else "false"
            self.gold_label = gl

    rw_items_aligned = [_AlignedRWItem(it, ks) for it, ks in zip(rw_items, rw_keys)]

    # 6. Score cert_suite_v2 box panels (raw_bak checkpoint, untouched cert_suite_v2 only)
    import tempfile

    with tempfile.TemporaryDirectory() as tmpd:
        dev_dir = Path(tmpd) / "dev_cal_v2"
        dev_cases = [
            c.to_dict() for c in generate_multi_image_box_suite(dev_dir, n_present=120, n_absent=30, seed=20261209, split="dev_cal_v2")
        ]
        _, dev_recs, dev_meta = score_eg2_box_cases(model, processor, dev_cases, base_dir=dev_dir, device=device, log_every=150)

    cert_dir = args.cert_v2_dir.expanduser()
    rb_dir = cert_dir / "real_box_cert_v2"
    rb_cases = [json.loads(ln) for ln in (rb_dir / "manifest_cert_v2.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
    _, rb_recs, rb_meta = score_eg2_box_cases(model, processor, rb_cases, base_dir=rb_dir, device=device)
    rb_xfer = _augment_transfer_cp95(rb_recs, fit_dev_and_transfer_to_sealed(dev_recs, rb_recs))

    mib_dir = cert_dir / "multi_image_box_cert_v2"
    mib_cases = [json.loads(ln) for ln in (mib_dir / "manifest_cert_v2.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
    _, mib_recs, mib_meta = score_eg2_box_cases(model, processor, mib_cases, base_dir=mib_dir, device=device)
    mib_xfer = _augment_transfer_cp95(mib_recs, fit_dev_and_transfer_to_sealed(dev_recs, mib_recs))

    comb_recs = rb_recs + mib_recs
    comb_xfer = _augment_transfer_cp95(comb_recs, fit_dev_and_transfer_to_sealed(dev_recs, comb_recs))
    k_comb_050 = sum(1 for r in comb_recs if not r["present"] and float(r["confidence"]) >= 0.5)
    n_comb_neg = sum(1 for r in comb_recs if not r["present"])

    # 7. Fit and compare ALL 6 calibration regimes cleanly
    ood_by_mod_all = {"text": text_ood_records, **mm_ood_records}
    text_fit_z, text_fit_y, text_fit_t, text_fit_w = raw_fit_records["text"]
    text_cal, text_rep = fit_and_gate_eg2_calibrator(
        fit_logits=text_fit_z, fit_targets=text_fit_y, fit_qtypes=text_fit_t, fit_weights=text_fit_w, ood_splits=text_ood_records
    )

    patch_keep_mm_unscaled, rep_keep_mm_unscaled = fit_modality_aware_eg2_calibrators(
        fit_by_modality=raw_fit_records,
        ood_splits_by_modality=ood_by_mod_all,
        keep_unscaled_modalities=("vision", "audio", "omni_av"),
    )
    patch_keep_aud_unscaled, rep_keep_aud_unscaled = fit_modality_aware_eg2_calibrators(
        fit_by_modality=raw_fit_records,
        ood_splits_by_modality=ood_by_mod_all,
        keep_unscaled_modalities=("audio", "omni_av"),
    )
    patch_mod_strict, rep_mod_strict = fit_modality_aware_eg2_calibrators(
        fit_by_modality=raw_fit_records,
        ood_splits_by_modality=ood_by_mod_all,
        non_sharpening_modalities=("audio", "omni_av"),
    )
    patch_mod_unconstrained_aud, rep_mod_unconstrained_aud = fit_modality_aware_eg2_calibrators(
        fit_by_modality=raw_fit_records,
        ood_splits_by_modality=ood_by_mod_all,
        non_sharpening_modalities=(),
    )

    regimes_spec: list[tuple[str, dict[str, Any], dict[str, Any] | None]] = [
        (
            "raw_uncalibrated",
            {
                "cal_a": [0.0, 0.0, 0.0],
                "cal_b": [0.0, 0.0, 0.0],
                "vision_cal_a": [0.0, 0.0, 0.0],
                "vision_cal_b": [0.0, 0.0, 0.0],
                "audio_cal_a": [0.0, 0.0, 0.0],
                "audio_cal_b": [0.0, 0.0, 0.0],
                "omni_cal_a": [0.0, 0.0, 0.0],
                "omni_cal_b": [0.0, 0.0, 0.0],
            },
            None,
        ),
        (
            "text_only_legacy",
            # Legacy configs omit modality overrides, so text cal_a/b applies across all modalities
            {"cal_a": text_cal.a.tolist(), "cal_b": text_cal.b.tolist()},
            text_rep,
        ),
        ("text_cal_keep_mm_unscaled", patch_keep_mm_unscaled, rep_keep_mm_unscaled),
        ("modality_aware_keep_audio_unscaled", patch_keep_aud_unscaled, rep_keep_aud_unscaled),
        ("modality_aware_per_modality_nonsharp", patch_mod_strict, rep_mod_strict),
        ("modality_aware_per_modality_unconstrained", patch_mod_unconstrained_aud, rep_mod_unconstrained_aud),
    ]

    regimes_out: dict[str, Any] = {}
    for rname, patch, fit_rep in regimes_spec:
        regimes_out[rname] = {
            "config_patch": {k: [round(float(v), 6) for v in vec] for k, vec in patch.items()},
            "disjoint_ood_eval": _eval_raw_records_with_cfg(pooled_ood_by_mod, patch),
            "audio_sealed": _eval_audio_sealed_from_raw(
                real_logits=aud_z_real,
                silence_logits=aud_z_sil,
                targets=aud_y_real,
                qtypes=aud_t_real,
                families=aud_families,
                cfg_patch=patch,
            ),
            "realworld_multimodal_v2": _eval_realworld_v2_from_raw(
                rw_items_aligned, rw_z_real, rw_z_blank, rw_z_swap, patch
            ),
            "fit_report": fit_rep,
        }

    # Select winning regime strictly from disjoint OOD validation + conditioning checks (never peeking at sealed sets!)
    recommended_regime, selection_details = select_her28_recommended_regime(regimes_out)

    winner_patch = {
        k: list(v) for k, v in dict(
            next(p for name, p, _ in regimes_spec if name == recommended_regime)
        ).items()
    }
    if args.write_winner_config_path is not None:
        wcfg = dict(raw_bak_obj)
        wcfg.update(winner_patch)
        args.write_winner_config_path.parent.mkdir(parents=True, exist_ok=True)
        args.write_winner_config_path.write_text(json.dumps(wcfg, indent=2) + "\n", encoding="utf-8")

    # Also verify live score_realworld_v2_eg2 with winner config loaded on model.config
    model.config = HerbEmbeddingGemma2Config.from_dict({**raw_bak_obj, **winner_patch})
    rw_live = score_realworld_v2_eg2(
        model, processor, cert_dir / "realworld_multimodal_v2" / "manifest.jsonl", device=device, label=recommended_regime, batch_size=args.batch_size
    )

    report = {
        "schema_version": "her28_modality_aware_cal_report_v1",
        "scope_note": "Zero cert_suite_v2_confirm scoring executed; confirm touched strictly for metadata/hash overlap audit.",
        "ckpt_dir": str(ckpt_dir),
        "raw_bak_sha256": _sha256_bytes(raw_bak.read_bytes()),
        "overlap_audit_path": str(out_dir / "calibration_overlap_audit.json"),
        "post_filter_total_overlap": overlap_audit["post_filter_total_overlap"],
        "recommended_regime": recommended_regime,
        "selection_rule": "Strictly decided on disjoint OOD splits + optimizer conditioning bounds (n_fit >= 1000, max_abs_a < 2.45, max_abs_b < 0.5); zero fitting or selection on sealed_gate/audio_sealed/cert_v2/confirm.",
        "selection_details": selection_details,
        "box_panels_invariant_to_decision_cal": {
            "dev_cal_v2": dev_meta,
            "real_box_cert_v2": {
                **rb_meta,
                "tau_dev_0fp_frozen": rb_xfer["sealed_zero_leak_transfer"]["tau_dev_0fp_frozen"],
            },
            "multi_image_box_cert_v2": {
                **mib_meta,
                "tau_dev_0fp_frozen": mib_xfer["sealed_zero_leak_transfer"]["tau_dev_0fp_frozen"],
            },
            "combined_box_cert_v2": {
                "n_present": sum(1 for r in comb_recs if r["present"]),
                "n_absent": n_comb_neg,
                "absent_fp_050_k": k_comb_050,
                "absent_fp_050_cp95_upper": clopper_pearson_one_sided_upper(k_comb_050, max(1, n_comb_neg), 0.05),
                "tau_dev_0fp_frozen": comb_xfer["sealed_zero_leak_transfer"]["tau_dev_0fp_frozen"],
            },
        },
        "realworld_v2_live_with_winner_cfg": rw_live,
        "regimes": regimes_out,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }

    (out_dir / "modality_aware_calibration_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    summary_line = {
        "recommended_regime": recommended_regime,
        "post_filter_total_overlap": 0,
        "regimes": {
            k: {
                "text_ood_ece": v["disjoint_ood_eval"].get("text", {}).get("overall", {}).get("ece"),
                "text_ood_nll": v["disjoint_ood_eval"].get("text", {}).get("overall", {}).get("soft_nll"),
                "audio_sealed_ece": v["audio_sealed"]["ece"],
                "audio_sealed_nll": v["audio_sealed"]["nll"],
                "audio_sealed_acc": v["audio_sealed"]["real_acc"],
                "rw_v2_acc": v["realworld_multimodal_v2"]["real_acc"],
                "rw_v2_ece": v["realworld_multimodal_v2"]["ece"],
            }
            for k, v in regimes_out.items()
        },
    }
    print(json.dumps(summary_line, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
