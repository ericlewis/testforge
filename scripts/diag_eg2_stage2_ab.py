#!/usr/bin/env python3
"""Stage 2.0a & 2.0b ($0/hr Spark Diagnostics) for Herb-EmbeddingGemma2 Phase 2.

2.0a — Box Confidence Calibration vs Representation Audit:
  Compares raw ``SpatialBoxHeadV3`` confidence logits across Arm 2 (``full_unified``)
  and Arm 3 (``full_unified_contrastive``) on ``SEALED150`` (`120` pos / `30` neg):
  AUROC, pos/neg distributions, abstention threshold sweep (``absent_fp <= 1%``),
  before/after Acc@50 (raw & confidence-gated), and ``hard_distractor`` / ``small_scale``.

2.0b — 5-Family Trunk Gradient Conflict Cosine Matrix:
  Measures pairwise trunk gradient cosine similarity on Arm 2 (``full_unified``)
  across ``box``, ``vision_qa``, ``audio``, ``invariance_text`` (plus decomposed
  ``text_core`` & ``failure_family``), and ``global_infonce`` over ``K`` matched
  macro-batches cleanly separated into ``lm_trunk_130m``, ``vision_tower_167m``,
  and ``full_backbone_744m``.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import random
import sys
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
try:
    import soundfile as sf
except ImportError:  # CPU hub venv may omit audio libs when running unit checks
    sf = None  # type: ignore[assignment]
import torch
from PIL import Image

_REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(_REPO_ROOT / "src"), str(_REPO_ROOT / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from testforge.eval.multi_image_box_bench import (  # noqa: E402
    compute_box_iou,
    generate_multi_image_box_suite,
    point_in_box,
)
from testforge.modeling.herb_embeddinggemma2 import (  # noqa: E402
    DEFAULT_EG2_MODEL_ID,
    configure_trainable_arm,
    load_eg2_checkpoint,
    move_model_inputs,
    ordered_option_pairs,
    prepare_eg2_box_input,
)
from testforge.training.invariance_losses import group_rows_into_families  # noqa: E402
from train_embeddinggemma2_omni import (  # noqa: E402
    _compute_contrastive_vision_loss,
    _compute_decision_batch_loss,
    _compute_family_invariance_loss,
    _open_vision_image,
    extract_positive_infonce_caption,
    load_text_commercial_clean,
    verify_pack_firewalls,
)
from train_omni_v3_stage3_box import compute_stage3_box_loss, sample_real_or_procedural_box_pair  # noqa: E402


def compute_auroc(pos_scores: Sequence[float], neg_scores: Sequence[float]) -> float:
    """Exact tie-aware Mann-Whitney ROC AUC separating positive from negative scores."""
    if not pos_scores or not neg_scores:
        return 0.5
    wins = 0.0
    for p in pos_scores:
        for n in neg_scores:
            if p > n:
                wins += 1.0
            elif p == n:
                wins += 0.5
    return round(float(wins / (len(pos_scores) * len(neg_scores))), 5)


def _dist_stats(xs: Sequence[float]) -> dict[str, float]:
    if not xs:
        return {"n": 0}
    arr = np.asarray(xs, dtype=np.float64)
    return {
        "n": int(arr.size),
        "mean": round(float(arr.mean()), 4),
        "std": round(float(arr.std()), 4),
        "min": round(float(arr.min()), 4),
        "p10": round(float(np.percentile(arr, 10)), 4),
        "p25": round(float(np.percentile(arr, 25)), 4),
        "p50": round(float(np.percentile(arr, 50)), 4),
        "p75": round(float(np.percentile(arr, 75)), 4),
        "p90": round(float(np.percentile(arr, 90)), 4),
        "max": round(float(arr.max()), 4),
    }


def evaluate_box_records_at_threshold(
    records: Sequence[Mapping[str, Any]],
    threshold_logit: float,
) -> dict[str, Any]:
    """Compute un-gated & confidence-gated SEALED150 metrics at a fixed ``conf_logit`` threshold."""
    pos = [r for r in records if r["present"]]
    neg = [r for r in records if not r["present"]]
    tau = float(threshold_logit)

    absent_fp = sum(1 for r in neg if float(r["conf_logit"]) >= tau) / max(1, len(neg))
    raw_acc50 = sum(1 for r in pos if float(r["iou"]) >= 0.50) / max(1, len(pos))
    raw_acc75 = sum(1 for r in pos if float(r["iou"]) >= 0.75) / max(1, len(pos))
    raw_pt = sum(1 for r in pos if bool(r["point_in"])) / max(1, len(pos))
    raw_miou = sum(float(r["iou"]) for r in pos) / max(1, len(pos))

    # Gated: when conf_logit < tau, model abstains on present scenes (scored as miss on deployment gate)
    gated_acc50 = sum(1 for r in pos if float(r["conf_logit"]) >= tau and float(r["iou"]) >= 0.50) / max(1, len(pos))
    gated_pt = sum(1 for r in pos if float(r["conf_logit"]) >= tau and bool(r["point_in"])) / max(1, len(pos))
    pos_abstain = sum(1 for r in pos if float(r["conf_logit"]) < tau) / max(1, len(pos))

    by_diff: dict[str, dict[str, Any]] = {}
    for diff in ("easy", "hard_distractor", "small_scale"):
        sub = [r for r in pos if r["difficulty"] == diff]
        if not sub:
            continue
        by_diff[diff] = {
            "n": len(sub),
            "raw_acc50": round(sum(1 for r in sub if float(r["iou"]) >= 0.50) / len(sub), 4),
            "gated_acc50": round(sum(1 for r in sub if float(r["conf_logit"]) >= tau and float(r["iou"]) >= 0.50) / len(sub), 4),
            "point_acc": round(sum(1 for r in sub if bool(r["point_in"])) / len(sub), 4),
            "miou": round(sum(float(r["iou"]) for r in sub) / len(sub), 4),
            "pos_abstain_rate": round(sum(1 for r in sub if float(r["conf_logit"]) < tau) / len(sub), 4),
            "mean_conf_logit": round(float(np.mean([float(r["conf_logit"]) for r in sub])), 4),
        }

    return {
        "threshold_logit": round(tau, 5),
        "threshold_prob": round(1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, tau)))), 5),
        "recommended_cal_b_shift": round(-tau, 5),
        "absent_fp_rate": round(absent_fp, 4),
        "absent_fp_count": f"{sum(1 for r in neg if float(r['conf_logit']) >= tau)}/{len(neg)}",
        "raw_acc50": round(raw_acc50, 4),
        "gated_acc50": round(gated_acc50, 4),
        "pos_abstain_rate": round(pos_abstain, 4),
        "raw_acc75": round(raw_acc75, 4),
        "raw_point_acc": round(raw_pt, 4),
        "gated_point_acc": round(gated_pt, 4),
        "raw_miou": round(raw_miou, 4),
        "by_difficulty": by_diff,
    }


def summarize_box_confidence_audit(records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Produce complete 2.0a AUROC, distribution, and threshold-sweep breakdown from case records."""
    pos = [r for r in records if r["present"]]
    neg = [r for r in records if not r["present"]]
    pos_logits = [float(r["conf_logit"]) for r in pos]
    neg_logits = [float(r["conf_logit"]) for r in neg]
    pos_probs = [float(r["confidence"]) for r in pos]
    neg_probs = [float(r["confidence"]) for r in neg]

    auroc_all = compute_auroc(pos_logits, neg_logits)
    auroc_by_diff = {
        diff: compute_auroc([float(r["conf_logit"]) for r in pos if r["difficulty"] == diff], neg_logits)
        for diff in ("easy", "hard_distractor", "small_scale")
    }

    # Sweep thresholds: default (0.0 -> p=0.5), absent_fp <= 1% (0/30 since 1/30=3.33%),
    # relaxed absent_fp <= 1/30, and Youden-J optimal gated accuracy
    tau_zero_fp = (max(neg_logits) + 1e-4) if neg_logits else 0.0
    neg_sorted = sorted(neg_logits, reverse=True)
    tau_one_fp = ((neg_sorted[0] + neg_sorted[1]) * 0.5) if len(neg_sorted) >= 2 else tau_zero_fp

    cands = sorted(set([0.0, tau_zero_fp, tau_one_fp] + [r["conf_logit"] + eps for r in records for eps in (-1e-4, 1e-4)]))
    best_youden_tau = 0.0
    best_youden_score = -1e9
    for tau in cands:
        tpr = sum(1 for v in pos_logits if v >= tau) / max(1, len(pos_logits))
        fpr = sum(1 for v in neg_logits if v >= tau) / max(1, len(neg_logits))
        j = tpr - fpr
        if j > best_youden_score:
            best_youden_score = j
            best_youden_tau = float(tau)

    sweep_grid = []
    for pct in (0, 5, 10, 20, 30, 50, 70, 90):
        tau = float(np.percentile(neg_logits, 100 - pct)) + 1e-4 if neg_logits else 0.0
        sweep_grid.append(evaluate_box_records_at_threshold(records, tau))

    return {
        "auroc_pos_vs_neg": auroc_all,
        "auroc_by_difficulty_vs_neg": auroc_by_diff,
        "pos_conf_logit": _dist_stats(pos_logits),
        "neg_conf_logit": _dist_stats(neg_logits),
        "pos_conf_prob": _dist_stats(pos_probs),
        "neg_conf_prob": _dist_stats(neg_probs),
        "difficulty_conf_logit": {
            diff: _dist_stats([float(r["conf_logit"]) for r in pos if r["difficulty"] == diff])
            for diff in ("easy", "hard_distractor", "small_scale")
        },
        "mask_max_stats": {
            "pos": _dist_stats([float(r["mask_max"]) for r in pos]),
            "neg": _dist_stats([float(r["mask_max"]) for r in neg]),
        },
        "before_default_p05": evaluate_box_records_at_threshold(records, 0.0),
        "after_absent_fp_0pct": evaluate_box_records_at_threshold(records, tau_zero_fp),
        "after_absent_fp_1of30": evaluate_box_records_at_threshold(records, tau_one_fp),
        "after_youden_j": evaluate_box_records_at_threshold(records, best_youden_tau),
        "sweep_grid": sweep_grid,
    }


def compute_ece_and_brier(probs: Sequence[float], labels: Sequence[int], n_bins: int = 10) -> dict[str, float]:
    """Compute binary ECE (10 equal-width bins) and Brier score."""
    if not probs:
        return {"ece": 0.0, "brier": 0.0}
    p = np.clip(np.asarray(probs, dtype=np.float64), 0.0, 1.0)
    y = np.asarray(labels, dtype=np.float64)
    brier = float(np.mean((p - y) ** 2))
    ece = 0.0
    n = float(len(p))
    for bi in range(n_bins):
        lo = bi / n_bins
        hi = (bi + 1) / n_bins
        mask = (p >= lo) & (p <= hi if bi == n_bins - 1 else p < hi)
        if np.any(mask):
            ece += (float(np.sum(mask)) / n) * abs(float(np.mean(p[mask])) - float(np.mean(y[mask])))
    return {"ece": round(float(ece), 5), "brier": round(float(brier), 5)}


def fit_platt_scaling_1d(logits: Sequence[float], labels: Sequence[int], l2_reg: float = 1e-4) -> tuple[float, float]:
    """Fit 1D Platt scaling ``P(y=1|z) = sigmoid(a*z + b)`` on dev logits only via Newton-Raphson."""
    if not logits:
        return (1.0, 0.0)
    z = np.asarray(logits, dtype=np.float64)
    y = np.asarray(labels, dtype=np.float64)
    a, b = 1.0, 0.0
    for _ in range(50):
        lin = np.clip(a * z + b, -30.0, 30.0)
        p = 1.0 / (1.0 + np.exp(-lin))
        w = np.maximum(p * (1.0 - p), 1e-8)
        g_a = float(np.mean((p - y) * z) + l2_reg * (a - 1.0))
        g_b = float(np.mean(p - y) + l2_reg * b)
        h_aa = float(np.mean(w * z * z) + l2_reg)
        h_ab = float(np.mean(w * z))
        h_bb = float(np.mean(w) + l2_reg)
        det = h_aa * h_bb - h_ab * h_ab
        if det < 1e-12:
            break
        da = (h_bb * g_a - h_ab * g_b) / det
        db = (-h_ab * g_a + h_aa * g_b) / det
        a = max(0.05, min(20.0, a - da))
        b = max(-20.0, min(20.0, b - db))
        if abs(da) < 1e-8 and abs(db) < 1e-8:
            break
    return (round(float(a), 6), round(float(b), 6))


@torch.inference_mode()
def collect_box_case_records(
    model: Any,
    processor: Any,
    manifest_path: Path,
    *,
    device: torch.device,
) -> list[dict[str, Any]]:
    """Run BF16 Stage-3 box inference and collect per-case raw logits/IoU records."""
    cases = [json.loads(ln) for ln in Path(manifest_path).read_text(encoding="utf-8").splitlines() if ln.strip()]
    img_dir = Path(manifest_path).parent / "images"

    def _open_img(raw_p: str) -> Image.Image:
        p = Path(raw_p)
        if not p.is_file():
            p = img_dir / p.name
        return Image.open(p).convert("RGB")

    model.eval()
    records: list[dict[str, Any]] = []
    for c in cases:
        sc = _open_img(str(c["scene_path"]))
        ex = _open_img(str(c["exemplar_path"]))
        box_in = prepare_eg2_box_input(
            processor,
            scene_image=sc,
            exemplar_image=ex,
            instructions=str(c.get("instructions", "")),
            state=c.get("state", ""),
        )
        dev_in = move_model_inputs(box_in["model_inputs"], device)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            out = model(
                mode="box",
                model_inputs=dev_in,
                scene_image_idx=box_in["scene_image_idx"],
                ref_image_indices=box_in["ref_image_indices"],
                question_span=box_in["question_span"],
            )
        pbox = [float(v) for v in out["box"].detach().cpu().tolist()]
        present = bool(c["present"])
        gt = c.get("gt_box")
        iou = compute_box_iou(pbox, gt) if (present and gt is not None) else 0.0
        pt_in = point_in_box(pbox, gt) if (present and gt is not None) else False
        records.append(
            {
                "case_id": str(c["case_id"]),
                "present": present,
                "difficulty": str(c.get("difficulty", "unknown")),
                "iou": float(iou),
                "point_in": bool(pt_in),
                "conf_logit": float(out["conf_logit"].detach().cpu().item()),
                "confidence": float(out["confidence"].detach().cpu().item()),
                "mask_max": float(out["mask_prob"].detach().cpu().max().item()),
                "mask_mean": float(out["mask_prob"].detach().cpu().mean().item()),
            }
        )
    return records


def fit_dev_and_transfer_to_sealed(
    dev_records: Sequence[Mapping[str, Any]],
    sealed_records: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Fit Platt (a, b) + thresholds ONLY on disjoint dev split, then evaluate frozen on SEALED150."""
    dev_logits = [float(r["conf_logit"]) for r in dev_records]
    dev_labels = [1 if r["present"] else 0 for r in dev_records]
    dev_raw_probs = [float(r["confidence"]) for r in dev_records]

    sealed_logits = [float(r["conf_logit"]) for r in sealed_records]
    sealed_labels = [1 if r["present"] else 0 for r in sealed_records]
    sealed_raw_probs = [float(r["confidence"]) for r in sealed_records]

    a, b = fit_platt_scaling_1d(dev_logits, dev_labels)

    def _platt_probs(ls: Sequence[float]) -> list[float]:
        return [1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, a * x + b)))) for x in ls]

    dev_sum = summarize_box_confidence_audit(dev_records)
    tau_platt_p05 = -b / max(1e-6, a)
    tau_dev_0fp = float(dev_sum["after_absent_fp_0pct"]["threshold_logit"])
    tau_dev_1of30 = float(dev_sum["after_absent_fp_1of30"]["threshold_logit"])
    tau_dev_youden = float(dev_sum["after_youden_j"]["threshold_logit"])

    def _eval_with_cal(tau: float) -> dict[str, Any]:
        res = evaluate_box_records_at_threshold(sealed_records, tau)
        res["calibrated_prob_threshold"] = round(1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, a * tau + b)))), 5)
        return res

    return {
        "dev_split_n": {"present": sum(dev_labels), "absent": len(dev_labels) - sum(dev_labels)},
        "platt_params_fit_on_dev": {"a": a, "b": b, "platt_p05_equiv_logit": round(tau_platt_p05, 5)},
        "calibration_metrics_dev": {
            "raw": compute_ece_and_brier(dev_raw_probs, dev_labels),
            "platt_dev_in_sample": compute_ece_and_brier(_platt_probs(dev_logits), dev_labels),
        },
        "calibration_metrics_sealed_frozen": {
            "raw": compute_ece_and_brier(sealed_raw_probs, sealed_labels),
            "platt_frozen_transfer": compute_ece_and_brier(_platt_probs(sealed_logits), sealed_labels),
        },
        "dev_summary": {
            "auroc_pos_vs_neg": dev_sum["auroc_pos_vs_neg"],
            "pos_conf_logit": dev_sum["pos_conf_logit"],
            "neg_conf_logit": dev_sum["neg_conf_logit"],
            "before_default_p05": dev_sum["before_default_p05"],
            "after_absent_fp_0pct": dev_sum["after_absent_fp_0pct"],
            "after_youden_j": dev_sum["after_youden_j"],
        },
        "sealed_zero_leak_transfer": {
            "platt_p05_frozen": _eval_with_cal(tau_platt_p05),
            "tau_dev_0fp_frozen": _eval_with_cal(tau_dev_0fp),
            "tau_dev_1of30_frozen": _eval_with_cal(tau_dev_1of30),
            "tau_dev_youden_frozen": _eval_with_cal(tau_dev_youden),
        },
    }


def compute_arm2_vs_arm3_sampling_audit(bucket_root: Path | None = None) -> dict[str, Any]:
    """Quantify exact sampling mix and loss-weight dilution between Arm 2 and Arm 3."""
    # Exact schedule from train_embeddinggemma2_omni.py (lines 866-944, default flags)
    arm2_weights = {"text_core": 1.0, "vision_qa": 1.0, "audio": 0.5, "box": 0.5}
    arm3_weights = {"text_core": 1.0, "vision_qa": 1.0, "contrastive_vis_infonce": 0.35, "audio": 0.5, "box": 0.5, "family_invariance": 0.5}
    arm2_total = sum(arm2_weights.values())
    arm3_total = sum(arm3_weights.values())

    arm2_items = {"text_core": 4, "vision_qa": 4, "audio": 1, "box": 2}
    arm3_items = {"text_core": 4, "vision_qa": 4, "contrastive_vis_infonce": 4, "audio": 1, "box": 2, "family_invariance": 4}

    audit: dict[str, Any] = {
        "schedule_source": "scripts/train_embeddinggemma2_omni.py:866-944",
        "arm2_full_unified": {
            "backward_microsteps_per_step": 4,
            "items_per_step_approx": sum(arm2_items.values()),
            "total_loss_weight": arm2_total,
            "loss_weight_shares_pct": {k: round(100.0 * v / arm2_total, 2) for k, v in arm2_weights.items()},
            "non_box_weight_share_pct": round(100.0 * (arm2_total - arm2_weights["box"]) / arm2_total, 2),
        },
        "arm3_full_unified_contrastive": {
            "backward_microsteps_per_step": 5,
            "items_per_step_approx": sum(arm3_items.values()),
            "total_loss_weight": arm3_total,
            "loss_weight_shares_pct": {k: round(100.0 * v / arm3_total, 2) for k, v in arm3_weights.items()},
            "non_box_weight_share_pct": round(100.0 * (arm3_total - arm3_weights["box"]) / arm3_total, 2),
        },
        "relative_changes_arm3_vs_arm2": {
            "microsteps_ratio": round(5.0 / 4.0, 4),
            "total_loss_weight_ratio": round(arm3_total / arm2_total, 4),
            "box_weight_share_pp": round(100.0 * (arm3_weights["box"] / arm3_total - arm2_weights["box"] / arm2_total), 2),
            "box_weight_relative_factor": round((arm3_weights["box"] / arm3_total) / (arm2_weights["box"] / arm2_total), 4),
            "non_box_trunk_weight_ratio": round((arm3_total - arm3_weights["box"]) / (arm2_total - arm2_weights["box"]), 4),
            "note": "Identical box pair count (1/step) & LR, but Arm 3 adds +28.3% total trunk weight per step (contrastive +0.35 inside vis microstep + invariance +0.50), diluting box loss share from 16.67% -> 12.99%.",
        },
    }
    if bucket_root is not None:
        observed_runs: dict[str, Any] = {}
        for arm_name in ("full_unified", "full_unified_contrastive"):
            ep = Path(bucket_root).expanduser() / arm_name / "eval_summary.json"
            if ep.is_file():
                d = json.loads(ep.read_text(encoding="utf-8"))
                observed_runs[arm_name] = {
                    "steps": d.get("steps"),
                    "train_sec": d.get("train_sec"),
                    "counts": d.get("counts"),
                }
        if observed_runs:
            audit["observed_phase1_runs"] = observed_runs
    return audit


@torch.inference_mode()
def run_2a_box_audit(
    model: Any,
    processor: Any,
    manifest_path: Path,
    *,
    device: torch.device,
    dev_manifest_path: Path | None = None,
) -> dict[str, Any]:
    """Run Stage 2.0a raw-logit box audit on ``SEALED150`` plus disjoint-dev Platt calibration transfer."""
    sealed_records = collect_box_case_records(model, processor, manifest_path, device=device)
    out = summarize_box_confidence_audit(sealed_records)
    if dev_manifest_path is not None and Path(dev_manifest_path).is_file():
        dev_records = collect_box_case_records(model, processor, dev_manifest_path, device=device)
        out["disjoint_dev_calibration"] = fit_dev_and_transfer_to_sealed(dev_records, sealed_records)
    return out


def _cosine_matrix(vecs: Mapping[str, torch.Tensor], keys: Sequence[str]) -> dict[str, dict[str, float]]:
    mat: dict[str, dict[str, float]] = {}
    vecs_f64 = {k: vecs[k].detach().to(dtype=torch.float64) for k in keys}
    norms = {k: float(vecs_f64[k].norm().item()) for k in keys}
    for ki in keys:
        row: dict[str, float] = {}
        ni = norms[ki]
        for kj in keys:
            nj = norms[kj]
            if ni < 1e-12 or nj < 1e-12:
                row[kj] = 0.0
            else:
                row[kj] = round(float(torch.dot(vecs_f64[ki], vecs_f64[kj]).item() / (ni * nj)), 5)
        mat[ki] = row
    return mat


def load_lightweight_multimodal_pools(
    data_root: Path,
    *,
    seed: int = 20261203,
    max_vision_rows_per_pack: int = 48,
    max_box_per_class: int = 48,
) -> dict[str, Any]:
    """Stream-sample a small, firewall-verified multimodal pool (<100MB RAM) for 2.0b grad conflict."""
    import pyarrow.parquet as pq
    from train_omni_v3_audio_lora import load_audio_decision_rows, normalize_audio_row
    from train_omni_v3_wave2 import format_natural_vision_prompt, normalize_wave2_record

    p_text = data_root / "herb_380m_v3_pack"
    p_fail = data_root / "failure_family_no_teacher_v1"
    p_w2 = data_root / "omniv3_vision_wave2"
    p_w3 = data_root / "omniv3_vision_wave3"
    p_rv = data_root / "real_vision_vqa_ocr_v1"
    p_aud = data_root / "audio_decision_v1"
    p_box = data_root / "real_box_grounding_v1"

    vis_dirs = [d for d in (p_rv, p_w2, p_w3) if d.exists()]
    required = [p_text, p_fail, p_aud, p_box, *vis_dirs]
    verify_pack_firewalls(required)

    rng = random.Random(seed)
    text_rows = load_text_commercial_clean(p_text, max_rows=256, seed=seed)
    raw_ff = [json.loads(ln) for ln in (p_fail / "train.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
    families = group_rows_into_families(raw_ff, allowed_splits=("train",))

    vis_rows: list[dict[str, Any]] = []
    for pd in vis_dirs:
        pqs = sorted([p for p in pd.glob("*.parquet") if not any(t in p.name.lower() for t in ("eval", "sealed", "manifest", "stats", "audit", "report", "pool"))])
        rng.shuffle(pqs)
        pack_collected = 0
        for fp in pqs[:3]:
            pf = pq.ParquetFile(fp)
            for batch in pf.iter_batches(batch_size=32):
                for rec in batch.to_pylist():
                    row = normalize_wave2_record(rec, pack_dir=pd)
                    if row is None:
                        continue
                    opts = row["options"]
                    pairs = ordered_option_pairs(opts, row["kind"])
                    opt_keys = [k for k, _ in pairs]
                    orig_keys = list(opts.keys())
                    gold_key = orig_keys[row["gold_idx"]]
                    if gold_key not in opt_keys:
                        continue
                    gidx = opt_keys.index(gold_key)
                    state_d, nat_q = format_natural_vision_prompt(
                        row["question"], kind=row["kind"], rng=rng, varied_phrasing=True
                    )
                    cap = extract_positive_infonce_caption(
                        kind=row["kind"],
                        question=row["question"],
                        options=opts,
                        gold_key=gold_key,
                        infonce_caption=row.get("infonce_caption"),
                    )
                    vis_rows.append(
                        {
                            "state": state_d,
                            "question": nat_q,
                            "options": dict(pairs),
                            "opt_keys": opt_keys,
                            "kind": row["kind"],
                            "target": [1.0 if i == gidx else 0.0 for i in range(len(opt_keys))],
                            "image_path": row.get("image_path"),
                            "image_bytes": row.get("image_bytes"),
                            "infonce_caption": cap,
                        }
                    )
                    pack_collected += 1
                    if pack_collected >= max_vision_rows_per_pack:
                        break
                if pack_collected >= max_vision_rows_per_pack:
                    break
            if pack_collected >= max_vision_rows_per_pack:
                break
    rng.shuffle(vis_rows)

    raw_aud = load_audio_decision_rows(p_aud, split="train")
    aud_rows: list[dict[str, Any]] = []
    for r in raw_aud:
        it = normalize_audio_row(r, p_aud)
        pairs = ordered_option_pairs(it["options"], it["task_type"])
        opt_keys = [k for k, _ in pairs]
        gk = str(it["gold_key"])
        if gk not in opt_keys:
            continue
        gidx = opt_keys.index(gk)
        aud_rows.append(
            {
                "state": it["state_str"],
                "question": it["question"],
                "options": dict(pairs),
                "opt_keys": opt_keys,
                "kind": it["task_type"],
                "target": [1.0 if i == gidx else 0.0 for i in range(len(opt_keys))],
                "audio_path": it["audio_path"],
                "image_path": it.get("image_path"),
            }
        )

    box_pres: list[dict[str, Any]] = []
    box_abs: list[dict[str, Any]] = []
    box_src = (p_box / "shard_00.jsonl") if (p_box / "shard_00.jsonl").is_file() else (p_box / "train.jsonl")
    with box_src.open("r", encoding="utf-8") as fh:
        for ln in fh:
            s = ln.strip()
            if not s:
                continue
            row = json.loads(s)
            if str(row.get("split") or "train").strip().lower() != "train":
                continue
            sc_rel = row.get("scene_rel")
            ex_rel = row.get("exemplar_rel")
            sc_p = (p_box / str(sc_rel)) if sc_rel else Path(str(row.get("scene_path") or ""))
            ex_p = (p_box / str(ex_rel)) if ex_rel else Path(str(row.get("exemplar_path") or ""))
            is_pres = bool(row.get("present", True))
            if is_pres and len(box_pres) >= max_box_per_class:
                if len(box_abs) >= max_box_per_class:
                    break
                continue
            if (not is_pres) and len(box_abs) >= max_box_per_class:
                continue
            if not sc_p.is_file() or not ex_p.is_file():
                continue
            gb = row.get("gt_box")
            if is_pres:
                if not isinstance(gb, (list, tuple)) or len(gb) != 4:
                    continue
                y1, x1, y2, x2 = [float(v) for v in gb]
                if not (0.0 <= y1 < y2 <= 1.0 and 0.0 <= x1 < x2 <= 1.0):
                    continue
                box_pres.append({"scene_path": sc_p, "exemplar_path": ex_p, "present": True, "gt_box": [y1, x1, y2, x2]})
            else:
                box_abs.append({"scene_path": sc_p, "exemplar_path": ex_p, "present": False, "gt_box": None})

    print(
        f"[2.0b] Streamed lightweight pools: text={len(text_rows)} fam={len(families)} vis={len(vis_rows)} aud={len(aud_rows)} box={len(box_pres)}+{len(box_abs)}",
        flush=True,
    )
    return {"text": text_rows, "families": families, "vision": vis_rows, "audio": aud_rows, "box_present": box_pres, "box_absent": box_abs}


def run_2b_grad_conflict_matrix(
    model: Any,
    processor: Any,
    *,
    data_root: Path,
    device: torch.device,
    num_batches: int = 8,
    seed: int = 20261203,
    synthetic_pools: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Measure pairwise trunk gradient cosine matrices across 5/6 task families on Arm 2."""
    configure_trainable_arm(model, "full_unified")
    if hasattr(model.backbone, "gradient_checkpointing_enable"):
        try:
            model.backbone.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        except TypeError:
            model.backbone.gradient_checkpointing_enable()
    model.train()

    if synthetic_pools is not None:
        pools = synthetic_pools
    else:
        pools = load_lightweight_multimodal_pools(Path(data_root), seed=seed)

    # Disjoint parameter index groups inside backbone for exact subspace & full-backbone norms/dots
    bb_params: list[tuple[str, torch.nn.Parameter]] = [
        (n, p) for n, p in model.backbone.named_parameters() if p.requires_grad
    ]
    subspace_names = ("lm_trunk_130m", "vision_tower_167m", "other_backbone")
    subspace_params: dict[str, list[torch.nn.Parameter]] = {k: [] for k in subspace_names}
    for n, p in bb_params:
        if n.startswith("language_model.layers."):
            subspace_params["lm_trunk_130m"].append(p)
        elif n.startswith(("vision_tower.", "embed_vision.")):
            subspace_params["vision_tower_167m"].append(p)
        else:
            subspace_params["other_backbone"].append(p)

    all_families_6 = ("box", "vision_qa", "audio", "text_core", "failure_family", "global_infonce")
    core_families_5 = ("box", "vision_qa", "audio", "invariance_text", "global_infonce")

    def _capture_grad_buckets() -> dict[str, torch.Tensor]:
        out: dict[str, torch.Tensor] = {}
        for sk, plist in subspace_params.items():
            if not plist:
                out[sk] = torch.zeros(1, dtype=torch.float32)
                continue
            chunks = [
                (p.grad.detach().float().cpu().reshape(-1) if p.grad is not None else torch.zeros(p.numel(), dtype=torch.float32))
                for p in plist
            ]
            out[sk] = torch.cat(chunks, dim=0)
        return out

    def _family_backward(fam_name: str, batch_spec: Mapping[str, Any], step_idx: int) -> float:
        model.zero_grad(set_to_none=True)
        if fam_name == "box":
            losses = []
            for idx, bsamp in enumerate(batch_spec["box"]):
                box_in = prepare_eg2_box_input(
                    processor,
                    scene_image=bsamp["scene"],
                    exemplar_image=bsamp["exemplar"],
                    instructions="Locate the matching exemplar object in the target scene.",
                )
                with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                    box_out = model(
                        mode="box",
                        model_inputs=move_model_inputs(box_in["model_inputs"], device),
                        scene_image_idx=box_in["scene_image_idx"],
                        ref_image_indices=box_in["ref_image_indices"],
                        question_span=box_in["question_span"],
                    )
                lb = compute_stage3_box_loss(box_out, bsamp.get("gt_box"), present=bool(bsamp["present"]), step=step_idx * 2 + idx)["loss"]
                losses.append(lb)
            loss = torch.stack(losses).mean()
        elif fam_name == "vision_qa":
            loss, _ = _compute_decision_batch_loss(model, processor, batch_spec["vision_qa"], device=device, max_seq_len=2048)
        elif fam_name == "audio":
            losses = []
            for aud_item in batch_spec["audio"]:
                la, _ = _compute_decision_batch_loss(model, processor, [aud_item], device=device, max_seq_len=2048)
                losses.append(la)
            loss = torch.stack(losses).mean()
        elif fam_name == "text_core":
            loss, _ = _compute_decision_batch_loss(model, processor, batch_spec["text_core"], device=device, max_seq_len=2048)
        elif fam_name == "failure_family":
            loss = _compute_family_invariance_loss(model, processor, batch_spec["failure_family"], device=device)
        elif fam_name == "global_infonce":
            vis_items = batch_spec["vision_qa"]
            _, out_vis = _compute_decision_batch_loss(model, processor, vis_items, device=device, max_seq_len=2048)
            loss, _ = _compute_contrastive_vision_loss(model, model, processor, vis_items, out_vis, device=device)
        else:
            raise ValueError(fam_name)
        loss.backward()
        return float(loss.detach().item())

    rng = random.Random(seed)
    accum: dict[str, dict[str, torch.Tensor]] = {}
    per_batch_cos: dict[str, list[dict[str, dict[str, float]]]] = {
        "lm_trunk_130m": [],
        "vision_tower_167m": [],
        "full_backbone_744m": [],
        "lm_trunk_130m_6x6": [],
        "full_backbone_744m_6x6": [],
    }
    loss_log: dict[str, list[float]] = {f: [] for f in all_families_6}

    for b_idx in range(max(1, int(num_batches))):
        # Construct matched macro-batch for step b_idx
        box_pres = sample_real_or_procedural_box_pair(
            rng, absent_prob=0.0, real_present_pool=pools["box_present"], real_absent_pool=pools["box_absent"], real_box_prob=0.75
        )
        box_abs = sample_real_or_procedural_box_pair(
            rng, absent_prob=1.0, real_present_pool=pools["box_present"], real_absent_pool=pools["box_absent"], real_box_prob=0.75
        )
        vis_raw = [rng.choice(pools["vision"]) for _ in range(4)]
        vis_items = [{**r, "images": [_open_vision_image(r)]} for r in vis_raw]

        aud_items: list[dict[str, Any]] = []
        for _ in range(2):
            ar = rng.choice(pools["audio"])
            if "audio" in ar:
                wav = ar["audio"]
            else:
                wav, _ = sf.read(str(ar["audio_path"]), dtype="float32")
                if wav.ndim > 1:
                    wav = wav.mean(axis=1)
            ait = {
                "state": ar["state"],
                "question": ar["question"],
                "options": ar["options"],
                "kind": ar["kind"],
                "target": ar["target"],
                "audio": wav,
            }
            if ar.get("image"):
                ait["images"] = [ar["image"]]
            elif ar.get("image_path"):
                ait["images"] = [Image.open(str(ar["image_path"])).convert("RGB")]
            aud_items.append(ait)

        txt_items = [rng.choice(pools["text"]) for _ in range(4)]
        ff_item = rng.choice(pools["families"])
        spec = {
            "box": [box_pres, box_abs],
            "vision_qa": vis_items,
            "audio": aud_items,
            "text_core": txt_items,
            "failure_family": ff_item,
        }

        b_grads: dict[str, dict[str, torch.Tensor]] = {}
        for fam in all_families_6:
            tf0 = time.time()
            print(f"  [2.0b] b{b_idx + 1} fam={fam} start...", flush=True)
            lv = _family_backward(fam, spec, b_idx)
            loss_log[fam].append(lv)
            b_grads[fam] = _capture_grad_buckets()
            model.zero_grad(set_to_none=True)
            if device.type == "cuda":
                torch.cuda.empty_cache()
            print(f"  [2.0b] b{b_idx + 1} fam={fam} done loss={lv:.4f} ({time.time() - tf0:.2f}s)", flush=True)

        # Keep full-32 population sums ONLY for lm_trunk_130m + vision_tower_167m (~4GB total),
        # and store other_backbone sums in bfloat16 (~4GB total) to stay well within unified 119GB RAM.
        for fam in all_families_6:
            if fam not in accum:
                accum[fam] = {
                    sk: (b_grads[fam][sk].to(torch.bfloat16) if sk == "other_backbone" else b_grads[fam][sk].clone())
                    for sk in subspace_names
                }
            else:
                for sk in subspace_names:
                    if sk == "other_backbone":
                        accum[fam][sk] = (accum[fam][sk].float() + b_grads[fam][sk]).to(torch.bfloat16)
                    else:
                        accum[fam][sk].add_(b_grads[fam][sk])

        # Exact linear invariance_text = 0.5*(text_core + failure_family) computed without copying other_backbone until needed
        b_grads["invariance_text"] = {
            sk: 0.5 * b_grads["text_core"][sk] + 0.5 * b_grads["failure_family"][sk]
            for sk in subspace_names
        }
        if "invariance_text" not in accum:
            accum["invariance_text"] = {
                sk: (b_grads["invariance_text"][sk].to(torch.bfloat16) if sk == "other_backbone" else b_grads["invariance_text"][sk].clone())
                for sk in subspace_names
            }
        else:
            for sk in subspace_names:
                if sk == "other_backbone":
                    accum["invariance_text"][sk] = (accum["invariance_text"][sk].float() + b_grads["invariance_text"][sk]).to(torch.bfloat16)
                else:
                    accum["invariance_text"][sk].add_(b_grads["invariance_text"][sk])

        # Compute symmetric subspace dot tables ONCE across all 7 keys (~28 upper-tri dots vs 122 redundant calls)
        all7 = (*all_families_6, "invariance_text")
        sub_dots: dict[str, dict[tuple[str, str], float]] = {sk: {} for sk in subspace_names}
        for sk in subspace_names:
            for i_k, ki in enumerate(all7):
                vi = b_grads[ki][sk]
                for j_k in range(i_k, len(all7)):
                    kj = all7[j_k]
                    if device.type == "cuda" and vi.numel() > 1_000_000:
                        dp = float(torch.dot(vi.to(device), b_grads[kj][sk].to(device)).item())
                    else:
                        dp = float(torch.dot(vi, b_grads[kj][sk]).item())
                    sub_dots[sk][(ki, kj)] = dp
                    sub_dots[sk][(kj, ki)] = dp

        def _cos_from_dot_tbl(tbl: Mapping[tuple[str, str], float], keys_sel: Sequence[str]) -> dict[str, dict[str, float]]:
            norms = {k: math.sqrt(max(0.0, tbl[(k, k)])) for k in keys_sel}
            return {
                ki: {
                    kj: round(tbl[(ki, kj)] / (norms[ki] * norms[kj]), 5) if norms[ki] > 1e-12 and norms[kj] > 1e-12 else 0.0
                    for kj in keys_sel
                }
                for ki in keys_sel
            }

        full_dots = {
            (ki, kj): sum(sub_dots[sk][(ki, kj)] for sk in subspace_names)
            for ki in all7
            for kj in all7
        }
        per_batch_cos["lm_trunk_130m"].append(_cos_from_dot_tbl(sub_dots["lm_trunk_130m"], core_families_5))
        per_batch_cos["vision_tower_167m"].append(_cos_from_dot_tbl(sub_dots["vision_tower_167m"], ("box", "vision_qa", "global_infonce")))
        per_batch_cos["full_backbone_744m"].append(_cos_from_dot_tbl(full_dots, core_families_5))
        per_batch_cos["lm_trunk_130m_6x6"].append(_cos_from_dot_tbl(sub_dots["lm_trunk_130m"], all_families_6))
        per_batch_cos["full_backbone_744m_6x6"].append(_cos_from_dot_tbl(full_dots, all_families_6))
        del b_grads
        model.zero_grad(set_to_none=True)
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
        print(f"[2.0b] Completed batch {b_idx + 1}/{max(1, int(num_batches))}", flush=True)

    def _agg_mean_std(mats: Sequence[Mapping[str, Mapping[str, float]]], keys: Sequence[str]) -> dict[str, Any]:
        mean_m: dict[str, dict[str, float]] = {}
        std_m: dict[str, dict[str, float]] = {}
        neg_frac: dict[str, dict[str, float]] = {}
        conflicts: list[dict[str, Any]] = []
        for i, ki in enumerate(keys):
            mean_m[ki], std_m[ki], neg_frac[ki] = {}, {}, {}
            for j, kj in enumerate(keys):
                vals = [float(m[ki][kj]) for m in mats]
                mv = float(np.mean(vals))
                sv = float(np.std(vals))
                nf = sum(1 for v in vals if v < 0.0) / len(vals)
                mean_m[ki][kj] = round(mv, 5)
                std_m[ki][kj] = round(sv, 5)
                neg_frac[ki][kj] = round(nf, 3)
                if j > i and mv < 0.0:
                    conflicts.append({"pair": f"{ki} vs {kj}", "mean_cos": round(mv, 5), "std": round(sv, 5), "neg_batch_frac": round(nf, 3)})
        conflicts.sort(key=lambda x: x["mean_cos"])
        return {"mean_cos": mean_m, "std_cos": std_m, "neg_batch_frac": neg_frac, "negative_pairs": conflicts}

    # Population accumulated cosine matrix (FP64 to prevent CPU FP32 mantissa saturation on 130M+ elements)
    def _accum_full_cos(keys_sel: Sequence[str]) -> dict[str, dict[str, float]]:
        norms = {
            ki: math.sqrt(sum(float(torch.dot(accum[ki][sk].double(), accum[ki][sk].double()).item()) for sk in subspace_names))
            for ki in keys_sel
        }
        return {
            ki: {
                kj: (
                    round(
                        sum(float(torch.dot(accum[ki][sk].double(), accum[kj][sk].double()).item()) for sk in subspace_names) / (norms[ki] * norms[kj]),
                        5,
                    )
                    if norms[ki] > 1e-12 and norms[kj] > 1e-12
                    else 0.0
                )
                for kj in keys_sel
            }
            for ki in keys_sel
        }

    accum_lm_5 = _cosine_matrix({k: accum[k]["lm_trunk_130m"] for k in core_families_5}, core_families_5)
    accum_vis_3 = _cosine_matrix({k: accum[k]["vision_tower_167m"] for k in ("box", "vision_qa", "global_infonce")}, ("box", "vision_qa", "global_infonce"))
    accum_full_5 = _accum_full_cos(core_families_5)
    accum_lm_6 = _cosine_matrix({k: accum[k]["lm_trunk_130m"] for k in all_families_6}, all_families_6)

    return {
        "num_batches": int(num_batches),
        "param_counts": {sk: sum(p.numel() for p in subspace_params[sk]) for sk in subspace_names},
        "mean_losses": {f: round(float(np.mean(vs)), 4) for f, vs in loss_log.items()},
        "lm_trunk_130m_5x5": {
            **_agg_mean_std(per_batch_cos["lm_trunk_130m"], core_families_5),
            "accum_cos": accum_lm_5,
        },
        "vision_tower_167m_3x3": {
            **_agg_mean_std(per_batch_cos["vision_tower_167m"], ("box", "vision_qa", "global_infonce")),
            "accum_cos": accum_vis_3,
        },
        "full_backbone_744m_5x5": {
            **_agg_mean_std(per_batch_cos["full_backbone_744m"], core_families_5),
            "accum_cos": accum_full_5,
        },
        "lm_trunk_130m_6x6": {
            **_agg_mean_std(per_batch_cos["lm_trunk_130m_6x6"], all_families_6),
            "accum_cos": accum_lm_6,
        },
    }


def _format_markdown_report(res: Mapping[str, Any]) -> str:
    lines = ["# EG2 Stage 2.0a & 2.0b Diagnostic Report\n"]
    if "stage_2a_box_audit" in res:
        lines.append("## Stage 2.0a: SEALED150 Box Confidence Calibration vs Representation Audit\n")
        for arm_name, a in res["stage_2a_box_audit"].items():
            lines.append(f"### `{arm_name}`")
            lines.append(f"- AUROC (pos vs neg): `{a['auroc_pos_vs_neg']}` | by difficulty: `{a['auroc_by_difficulty_vs_neg']}`")
            lines.append(f"- Pos `conf_logit`: `{a['pos_conf_logit']}`")
            lines.append(f"- Neg `conf_logit`: `{a['neg_conf_logit']}`")
            lines.append(f"- Before (`p=0.5`, logit `0.0`): `{a['before_default_p05']}`")
            lines.append(f"- After (`absent_fp=0%`): `{a['after_absent_fp_0pct']}`")
            lines.append(f"- After (`absent_fp<=1/30`): `{a['after_absent_fp_1of30']}`")
            lines.append(f"- After (`Youden-J`): `{a['after_youden_j']}`")
            dd = a.get("disjoint_dev_calibration")
            if dd:
                lines.append(f"- Disjoint Dev Platt `(a, b)`: `{dd['platt_params_fit_on_dev']}` | Sealed ECE raw->Platt: `{dd['calibration_metrics_sealed_frozen']}`")
                tr = dd["sealed_zero_leak_transfer"]
                lines.append(f"- Zero-leak `SEALED150` `platt_p05_frozen`: `{tr['platt_p05_frozen']}`")
                lines.append(f"- Zero-leak `SEALED150` `tau_dev_0fp_frozen`: `{tr['tau_dev_0fp_frozen']}`\n")
            else:
                lines.append("")
    if "arm2_vs_arm3_sampling_audit" in res:
        sa = res["arm2_vs_arm3_sampling_audit"]
        lines.append("## Stage 2.0a Sampling Mix & Effective Step-Ratio Audit (Arm 2 vs Arm 3)\n")
        lines.append(f"- Arm 2 (`full_unified`) loss shares: `{sa['arm2_full_unified']['loss_weight_shares_pct']}` (box share `{100 - sa['arm2_full_unified']['non_box_weight_share_pct']:.2f}%`)")
        lines.append(f"- Arm 3 (`full_unified_contrastive`) loss shares: `{sa['arm3_full_unified_contrastive']['loss_weight_shares_pct']}` (box share `{100 - sa['arm3_full_unified_contrastive']['non_box_weight_share_pct']:.2f}%`)")
        lines.append(f"- Relative shift: `{sa['relative_changes_arm3_vs_arm2']}`\n")
    if "stage_2b_grad_conflict" in res:
        g = res["stage_2b_grad_conflict"]
        lines.append("## Stage 2.0b: 5-Family Trunk Gradient Conflict Cosine Matrix (Arm 2 `full_unified`)\n")
        lines.append(f"- Batches: `{g['num_batches']}` | Param counts: `{g['param_counts']}`")
        for sub_key in ("lm_trunk_130m_5x5", "vision_tower_167m_3x3", "full_backbone_744m_5x5", "lm_trunk_130m_6x6"):
            blk = g[sub_key]
            keys = list(blk["mean_cos"].keys())
            lines.append(f"\n### `{sub_key}` (Mean Per-Batch Cosine)")
            lines.append("| Family | " + " | ".join(keys) + " |")
            lines.append("| :--- | " + " | ".join([":---:" for _ in keys]) + " |")
            for ki in keys:
                lines.append("| **" + ki + "** | " + " | ".join(f"{blk['mean_cos'][ki][kj]:+.4f}" for kj in keys) + " |")
            lines.append(f"- Negative pairs: `{blk['negative_pairs']}`")
    return "\n".join(lines) + "\n"


def _run_synthetic_smoke() -> dict[str, Any]:
    from train_embeddinggemma2_omni import _SyntheticMultimodalProcessor, _build_tiny_eg2_config
    from testforge.modeling.herb_embeddinggemma2 import HerbEmbeddingGemma2, HerbEmbeddingGemma2Config
    from testforge.training.invariance_losses import group_rows_into_families

    torch.manual_seed(7)
    hf_cfg = _build_tiny_eg2_config()
    bb = __import__("transformers.models.embedding_gemma2.modeling_embedding_gemma2", fromlist=["EmbeddingGemma2Model"]).EmbeddingGemma2Model(hf_cfg)
    proc = _SyntheticMultimodalProcessor(hf_cfg)
    cfg = HerbEmbeddingGemma2Config.from_backbone_config(hf_cfg, head_width=32, sab_heads=2, sab_ffn=64, box_head_dim=32, scalar_mix_stride=2)
    m = HerbEmbeddingGemma2(bb, cfg)
    dev = torch.device("cpu")

    # Smoke 2.0a summary logic
    dummy_records = [
        {"present": True, "difficulty": "easy", "iou": 0.8, "point_in": True, "conf_logit": 1.2, "confidence": 0.77, "mask_max": 0.9},
        {"present": True, "difficulty": "hard_distractor", "iou": 0.6, "point_in": True, "conf_logit": 0.9, "confidence": 0.71, "mask_max": 0.8},
        {"present": True, "difficulty": "small_scale", "iou": 0.3, "point_in": False, "conf_logit": 0.4, "confidence": 0.60, "mask_max": 0.6},
        {"present": False, "difficulty": "absent", "iou": 0.0, "point_in": False, "conf_logit": 0.1, "confidence": 0.52, "mask_max": 0.4},
    ]
    a_sum = summarize_box_confidence_audit(dummy_records)
    dd_smoke = fit_dev_and_transfer_to_sealed(dummy_records, dummy_records)
    sa_smoke = compute_arm2_vs_arm3_sampling_audit(None)

    img_r = Image.new("RGB", (96, 96), (220, 40, 40))
    img_g = Image.new("RGB", (96, 96), (40, 200, 50))
    wav = np.sin(2.0 * math.pi * 440.0 * np.arange(1600) / 16000.0).astype(np.float32)
    raw_ff = [
        {"family_id": "f1", "slice": "router", "split": "train", "kind": "choice", "view_type": "base", "state": {"ok": 1}, "question": "Pick", "options": {"A": "Alpha", "B": "Beta"}, "slot_to_choice_id": {"A": "c0", "B": "c1"}, "gold_id": "c0"},
        {"family_id": "f1", "slice": "router", "split": "train", "kind": "choice", "view_type": "shuffle_1", "state": {"ok": 1}, "question": "Pick", "options": {"A": "Beta", "B": "Alpha"}, "slot_to_choice_id": {"A": "c1", "B": "c0"}, "gold_id": "c0"},
        {"family_id": "f1", "slice": "router", "split": "train", "kind": "choice", "view_type": "counterfactual", "state": {"ok": 0}, "question": "Pick", "options": {"A": "Alpha", "B": "Beta"}, "slot_to_choice_id": {"A": "c0", "B": "c1"}, "gold_id": "c1"},
    ]
    import tempfile

    with tempfile.TemporaryDirectory() as tmpd:
        rp = str(Path(tmpd) / "r.png")
        gp = str(Path(tmpd) / "g.png")
        img_r.save(rp)
        img_g.save(gp)
        syn_pools = {
            "text": [{"state": {"paid": True}, "question": "Paid?", "options": {"false": "No", "true": "Yes"}, "kind": "noul", "target": [0.0, 1.0]}],
            "families": group_rows_into_families(raw_ff, allowed_splits=("train",)),
            "vision": [
                {"state": "Photo", "question": "Color?", "options": {"red": "Red", "green": "Green"}, "kind": "choice", "target": [1.0, 0.0], "image": img_r, "infonce_caption": "Red square"},
                {"state": "Photo", "question": "Color?", "options": {"red": "Red", "green": "Green"}, "kind": "choice", "target": [0.0, 1.0], "image": img_g, "infonce_caption": "Green square"},
            ],
            "audio": [{"state": "Tone", "question": "Bursts?", "options": {"1": "One", "2": "Two"}, "kind": "choice", "target": [1.0, 0.0], "audio": wav, "image": img_r}],
            "box_present": [{"scene_path": rp, "exemplar_path": gp, "gt_box": [0.2, 0.2, 0.6, 0.6], "present": True}],
            "box_absent": [{"scene_path": rp, "exemplar_path": gp, "gt_box": None, "present": False}],
        }
        b_res = run_2b_grad_conflict_matrix(m, proc, data_root=Path("/tmp"), device=dev, num_batches=2, synthetic_pools=syn_pools)
    return {
        "auroc": a_sum["auroc_pos_vs_neg"],
        "after_0fp": a_sum["after_absent_fp_0pct"]["absent_fp_rate"],
        "platt_a": dd_smoke["platt_params_fit_on_dev"]["a"],
        "box_share_pp_diff": sa_smoke["relative_changes_arm3_vs_arm2"]["box_weight_share_pp"],
        "lm_keys": list(b_res["lm_trunk_130m_5x5"]["mean_cos"].keys()),
    }


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Stage 2.0a & 2.0b EG2 Omni Diagnostics ($0/hr)")
    p.add_argument("--smoke-synthetic", action="store_true")
    p.add_argument("--bucket-root", type=Path, default=Path("~/bucket/research/embeddinggemma2_omni_v1").expanduser())
    p.add_argument("--data-root", type=Path, default=Path("~/bucket/data_packs").expanduser())
    p.add_argument("--box-eval-manifest", type=Path, default=Path("~/bucket/eval_harness/multi_image_box_sealed_v1/manifest_sealed_v1.jsonl").expanduser())
    p.add_argument("--out-dir", type=Path, default=Path("~/bucket/research/embeddinggemma2_omni_v2_diag").expanduser())
    p.add_argument("--fallback-backbone", type=str, default=DEFAULT_EG2_MODEL_ID)
    p.add_argument("--num-grad-batches", type=int, default=8)
    p.add_argument("--seed", type=int, default=20261203)
    p.add_argument("--skip-2a", action="store_true")
    p.add_argument("--skip-2b", action="store_true")
    p.add_argument("--disjoint-dev-only", action="store_true", help="Only compute disjoint dev Platt transfer + sampling audit and optionally merge into --merge-into JSON.")
    p.add_argument("--merge-into", type=Path, default=None, help="Existing stage2_ab_results.json to augment with disjoint dev transfer & sampling audit.")
    p.add_argument("--dev-seed", type=int, default=20261209)
    args = p.parse_args(argv)

    if args.smoke_synthetic:
        print(json.dumps(_run_synthetic_smoke(), indent=2))
        return 0

    t0 = time.time()
    out_dir = Path(args.out_dir).expanduser()
    out_dir.mkdir(parents=True, exist_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if args.merge_into is not None and Path(args.merge_into).expanduser().is_file():
        results: dict[str, Any] = json.loads(Path(args.merge_into).expanduser().read_text(encoding="utf-8"))
        results["augmented_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    else:
        results = {"timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}

    import tempfile

    with tempfile.TemporaryDirectory() as dev_tmpd:
        dev_dir = Path(dev_tmpd) / "dev_cal_v2"
        generate_multi_image_box_suite(dev_dir, n_present=120, n_absent=30, seed=int(args.dev_seed), split="dev_cal_v2")
        dev_manifest = dev_dir / "manifest_dev_cal_v2.jsonl"

        if args.disjoint_dev_only:
            audit_2a = dict(results.get("stage_2a_box_audit", {}))
            sealed_manifest = Path(args.box_eval_manifest).expanduser()
            for arm_name in ("full_unified", "full_unified_contrastive"):
                ckpt_dir = Path(args.bucket_root).expanduser() / arm_name / "checkpoint"
                print(f"[2.0a-dev] Loading {arm_name} from {ckpt_dir}...", flush=True)
                model, proc = load_eg2_checkpoint(ckpt_dir, fallback_backbone_path=args.fallback_backbone, dtype=torch.bfloat16, device=dev)
                dev_recs = collect_box_case_records(model, proc, dev_manifest, device=dev)
                sealed_recs = collect_box_case_records(model, proc, sealed_manifest, device=dev)
                base_entry = summarize_box_confidence_audit(sealed_recs)
                base_entry["disjoint_dev_calibration"] = fit_dev_and_transfer_to_sealed(dev_recs, sealed_recs)
                audit_2a[arm_name] = base_entry
                print(
                    f"[2.0a-dev] {arm_name}: platt={base_entry['disjoint_dev_calibration']['platt_params_fit_on_dev']} "
                    f"sealed_platt_p05={base_entry['disjoint_dev_calibration']['sealed_zero_leak_transfer']['platt_p05_frozen']}",
                    flush=True,
                )
                del model
                if dev.type == "cuda":
                    torch.cuda.empty_cache()
            results["stage_2a_box_audit"] = audit_2a
            results["arm2_vs_arm3_sampling_audit"] = compute_arm2_vs_arm3_sampling_audit(Path(args.bucket_root).expanduser())
        else:
            if not args.skip_2a:
                audit_2a: dict[str, Any] = {}
                for arm_name in ("full_unified", "full_unified_contrastive"):
                    ckpt_dir = Path(args.bucket_root).expanduser() / arm_name / "checkpoint"
                    print(f"[2.0a] Loading {arm_name} from {ckpt_dir}...", flush=True)
                    model, proc = load_eg2_checkpoint(ckpt_dir, fallback_backbone_path=args.fallback_backbone, dtype=torch.bfloat16, device=dev)
                    audit_2a[arm_name] = run_2a_box_audit(
                        model,
                        proc,
                        Path(args.box_eval_manifest).expanduser(),
                        device=dev,
                        dev_manifest_path=dev_manifest,
                    )
                    print(
                        f"[2.0a] {arm_name}: AUROC={audit_2a[arm_name]['auroc_pos_vs_neg']} "
                        f"before_fp={audit_2a[arm_name]['before_default_p05']['absent_fp_rate']} "
                        f"after0fp_gated_acc50={audit_2a[arm_name]['after_absent_fp_0pct']['gated_acc50']} "
                        f"(raw={audit_2a[arm_name]['after_absent_fp_0pct']['raw_acc50']})",
                        flush=True,
                    )
                    del model
                    if dev.type == "cuda":
                        torch.cuda.empty_cache()
                results["stage_2a_box_audit"] = audit_2a
                results["arm2_vs_arm3_sampling_audit"] = compute_arm2_vs_arm3_sampling_audit(Path(args.bucket_root).expanduser())

            if not args.skip_2b:
                ckpt_dir = Path(args.bucket_root).expanduser() / "full_unified" / "checkpoint"
                print(f"[2.0b] Loading Arm 2 full_unified FP32 from {ckpt_dir}...", flush=True)
                model, proc = load_eg2_checkpoint(ckpt_dir, fallback_backbone_path=args.fallback_backbone, dtype=torch.float32, device=dev)
                results["stage_2b_grad_conflict"] = run_2b_grad_conflict_matrix(
                    model,
                    proc,
                    data_root=Path(args.data_root).expanduser(),
                    device=dev,
                    num_batches=int(args.num_grad_batches),
                    seed=int(args.seed),
                )
                print(f"[2.0b] LM 130M negative pairs: {results['stage_2b_grad_conflict']['lm_trunk_130m_5x5']['negative_pairs']}", flush=True)

    results["elapsed_sec"] = round(time.time() - t0, 2)
    (out_dir / "stage2_ab_results.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    (out_dir / "stage2_ab_summary.md").write_text(_format_markdown_report(results), encoding="utf-8")
    print(f"[stage2_ab] DONE in {results['elapsed_sec']}s -> {out_dir / 'stage2_ab_results.json'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
