"""Forensic and sentinel evaluation metrics (FP64-safe): ECE, KL, Brier, RPS, MAE, S_sentinel, Flip/RStd."""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np

from testforge.core.types import TYPE_SCORE, brier_score, entropy, kl_divergence, rps_score


def compute_ece(
    confidences: np.ndarray,
    correct: np.ndarray,
    n_bins: int = 15,
) -> float:
    """Standard 15-bin plug-in Expected Calibration Error (FP64)."""
    confs = np.asarray(confidences, dtype=np.float64)
    corr = np.asarray(correct, dtype=np.float64)
    n = len(confs)
    if n == 0:
        return 0.0
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        in_bin = (confs >= lo) & (confs <= hi if i == n_bins - 1 else confs < hi)
        cnt = int(np.sum(in_bin))
        if cnt > 0:
            ece += (cnt / n) * abs(float(np.mean(confs[in_bin])) - float(np.mean(corr[in_bin])))
    return float(ece)


def compute_debiased_ece(
    confidences: np.ndarray,
    correct: np.ndarray,
    n_bins: int = 15,
) -> float:
    """
    Debiased L2 ECE estimator (Kumar, Liang & Ma, NeurIPS 2019):
    subtracts the finite-sample binomial variance bias p_hat*(1 - p_hat) / (n_b - 1)
    inside each bin before taking the square root, eliminating plug-in ECE's systematic
    upward bias on small/single-seed evaluation panels.
    """
    confs = np.asarray(confidences, dtype=np.float64)
    corr = np.asarray(correct, dtype=np.float64)
    n = len(confs)
    if n == 0:
        return 0.0
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    sq_err = 0.0
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        in_bin = (confs >= lo) & (confs <= hi if i == n_bins - 1 else confs < hi)
        cnt = int(np.sum(in_bin))
        if cnt == 0:
            continue
        mean_c = float(np.mean(confs[in_bin]))
        mean_y = float(np.mean(corr[in_bin]))
        raw_sq = (mean_c - mean_y) ** 2
        bias = (mean_y * (1.0 - mean_y)) / float(cnt - 1) if cnt > 1 else 0.0
        sq_err += (cnt / n) * max(0.0, raw_sq - bias)
    return float(np.sqrt(max(0.0, sq_err)))


def bootstrap_metric_ci(
    values: Sequence[float],
    *,
    n_bootstrap: int = 1000,
    alpha: float = 0.05,
    seed: int = 42,
) -> dict[str, float]:
    """Computes bootstrap mean and (1 - alpha) percentile confidence interval."""
    arr = np.asarray(values, dtype=np.float64)
    n = len(arr)
    if n == 0:
        return {"mean": 0.0, "ci_lo": 0.0, "ci_hi": 0.0}
    if n == 1:
        v = float(arr[0])
        return {"mean": v, "ci_lo": v, "ci_hi": v}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_bootstrap, n))
    means = arr[idx].mean(axis=1)
    lo = float(np.quantile(means, alpha / 2.0))
    hi = float(np.quantile(means, 1.0 - alpha / 2.0))
    return {"mean": float(arr.mean()), "ci_lo": lo, "ci_hi": hi}


def compute_useful_automation(
    automated_flags: Sequence[bool],
    automated_correct_flags: Sequence[bool],
    *,
    tolerated_error_rate: float = 0.05,
    cost_inference: float = 0.002,
    cost_review: float = 2.50,
    cost_error: float = 45.0,
) -> dict[str, Any]:
    """
    Company Metric #1 — Useful Automation:
      Measures the fraction of eligible cases auto-resolved, empirical error rate AND exact
      one-sided 95% Clopper-Pearson upper error bound (`exact_binomial_95_risk_ucb`) on
      automated cases, whether the tolerated error bound is met, and cost per correctly resolved case.
    """
    n = len(automated_flags)
    if n == 0:
        return {
            "eligible_cases": 0,
            "automation_rate": 0.0,
            "automated_error_rate": 0.0,
            "observed_error_rate_within_tolerance": True,
            "exact_binomial_95_risk_ucb": 1.0,
            "meets_production_risk_bound": False,
            "meets_error_tolerance": False,
            "cost_per_resolved_case": 0.0,
        }
    n_auto = sum(1 for f in automated_flags if f)
    n_auto_err = sum(1 for f, ok in zip(automated_flags, automated_correct_flags) if f and not ok)
    n_escalated = n - n_auto
    auto_err_rate = float(n_auto_err) / float(n_auto) if n_auto > 0 else 0.0
    from testforge.box.identities import exact_binomial_risk_ucb

    risk_ucb = exact_binomial_risk_ucb(n_auto_err, n_auto, confidence=0.95)
    meets_bound = bool(n_auto > 0 and risk_ucb <= float(tolerated_error_rate))
    total_cost = n * cost_inference + n_escalated * cost_review + n_auto_err * cost_error
    n_resolved_correctly = (n_auto - n_auto_err) + n_escalated  # escalated handled by human review
    return {
        "eligible_cases": n,
        "automated_cases": n_auto,
        "escalated_cases": n_escalated,
        "automation_rate": round(float(n_auto) / float(n), 4),
        "automated_error_rate": round(auto_err_rate, 4),
        "tolerated_error_rate": float(tolerated_error_rate),
        "observed_error_rate_within_tolerance": auto_err_rate <= float(tolerated_error_rate),
        "exact_binomial_95_risk_ucb": round(float(risk_ucb), 4),
        "meets_production_risk_bound": meets_bound,
        "meets_error_tolerance": meets_bound,
        "cost_per_resolved_case": round(total_cost / max(1, n_resolved_correctly), 4),
    }


def confusion_matrix_np(
    gold_indices: Sequence[int],
    pred_indices: Sequence[int],
    num_classes: int,
) -> np.ndarray:
    cm = np.zeros((num_classes, num_classes), dtype=np.int64)
    for g, p in zip(gold_indices, pred_indices):
        if 0 <= g < num_classes and 0 <= p < num_classes:
            cm[g, p] += 1
    return cm


def compute_s_sentinel(
    stratified_tern_sel: float,
    synthetic_heldout_sel: float,
    mix_dev_sel: float,
) -> float:
    """
    Multi-domain EMA checkpoint selection metric (replacing raw Original Tern 5k):
        S_sentinel = 0.25 * S_Stratified_Tern + 0.35 * S_Synthetic + 0.40 * S_mix_dev
    """
    return float(0.25 * stratified_tern_sel + 0.35 * synthetic_heldout_sel + 0.40 * mix_dev_sel)


def evaluate_predictions(
    probs_list: Sequence[Sequence[float]],
    targets_list: Sequence[Sequence[float]],
    q_types: Sequence[int] | None = None,
    n_ece_bins: int = 15,
) -> dict[str, float]:
    """
    Computes complete typed-decision diagnostic metrics over variable-cardinality rows:
      accuracy, soft_nll, kl, gold_entropy, brier, ece, mean_conf, conf_minus_acc,
      rps_score, argmax_mae_score, expected_mae_score, selection_score.
    """
    n = len(probs_list)
    if n == 0:
        return {}

    accs: list[float] = []
    confs: list[float] = []
    kls: list[float] = []
    h_ys: list[float] = []
    briers: list[float] = []
    score_rps: list[float] = []
    score_argmax_mae: list[float] = []
    score_exp_mae: list[float] = []

    for idx, (p_raw, y_raw) in enumerate(zip(probs_list, targets_list)):
        p = np.asarray(p_raw, dtype=np.float64)
        y = np.asarray(y_raw, dtype=np.float64)
        p = p / max(float(np.sum(p)), 1e-12)
        y = y / max(float(np.sum(y)), 1e-12)

        pred_i = int(np.argmax(p))
        gold_i = int(np.argmax(y))
        accs.append(1.0 if pred_i == gold_i else 0.0)
        confs.append(float(p[pred_i]))
        kls.append(kl_divergence(y.tolist(), p.tolist()))
        h_ys.append(entropy(y.tolist()))
        briers.append(brier_score(p.tolist(), y.tolist()))

        if q_types is not None and q_types[idx] == TYPE_SCORE:
            K = len(p)
            grid = np.arange(K, dtype=np.float64)
            score_rps.append(rps_score(p.tolist(), y.tolist()))
            score_argmax_mae.append(abs(pred_i - gold_i))
            exp_p = float(np.sum(p * grid))
            exp_y = float(np.sum(y * grid))
            score_exp_mae.append(abs(exp_p - exp_y))

    acc = float(np.mean(accs))
    mean_conf = float(np.mean(confs))
    kl = float(np.mean(kls))
    gold_h = float(np.mean(h_ys))
    brier = float(np.mean(briers))
    ece = compute_ece(np.asarray(confs), np.asarray(accs), n_bins=n_ece_bins)
    debiased_ece = compute_debiased_ece(np.asarray(confs), np.asarray(accs), n_bins=n_ece_bins)
    acc_ci = bootstrap_metric_ci(accs, n_bootstrap=400, seed=42)
    # Selection score favors both accuracy and calibrated probability fidelity
    sel = acc - 0.5 * brier - 0.5 * ece

    out = {
        "n_rows": float(n),
        "accuracy": acc,
        "accuracy_ci_lo": acc_ci["ci_lo"],
        "accuracy_ci_hi": acc_ci["ci_hi"],
        "soft_nll": kl + gold_h,
        "kl": kl,
        "gold_entropy": gold_h,
        "brier": brier,
        "ece": ece,
        "debiased_ece": debiased_ece,
        "mean_conf": mean_conf,
        "conf_minus_acc": mean_conf - acc,
        "selection_score": sel,
    }
    if score_rps:
        out["rps_score"] = float(np.mean(score_rps))
        out["argmax_mae_score"] = float(np.mean(score_argmax_mae))
        out["expected_mae_score"] = float(np.mean(score_exp_mae))
    return out


def compute_cyclic_rotation_diagnostics(
    canonical_probs_by_shift: dict[int, np.ndarray],  # shift -> [N, K] probs inverted back to canonical order
    gold_indices: np.ndarray,                         # [N] canonical gold indices
    bucket_size: int = 5,
) -> dict[str, Any]:
    """
    Gate 0 Probe 1 diagnostic separating physical-slot decay from canonical label difficulty
    on cyclic rotations (e.g., shifts 0, 5, 10, 15 on 20-way Finance).
    """
    shifts = sorted(canonical_probs_by_shift.keys())
    if not shifts:
        raise ValueError("canonical_probs_by_shift cannot be empty")
    gold = np.asarray(gold_indices, dtype=np.int64)
    first = np.asarray(canonical_probs_by_shift[shifts[0]], dtype=np.float64)
    N, K = first.shape

    preds_per_shift = {s: np.argmax(canonical_probs_by_shift[s], axis=-1) for s in shifts}
    pred_stack = np.stack([preds_per_shift[s] for s in shifts], axis=0)  # [S, N]

    # Any-flip rate across shifts + pairwise flip rate across shift pairs
    any_flip = float(np.mean(np.any(pred_stack != pred_stack[0:1], axis=0)))
    pair_flips = []
    for i in range(len(shifts)):
        for j in range(i + 1, len(shifts)):
            pair_flips.append(float(np.mean(pred_stack[i] != pred_stack[j])))
    pairwise_flip = float(np.mean(pair_flips)) if pair_flips else 0.0

    # Physical-slot recall vs canonical-label recall averaged over shifts
    slot_correct = np.zeros(K, dtype=np.float64)
    slot_total = np.zeros(K, dtype=np.float64)
    label_correct = np.zeros(K, dtype=np.float64)
    label_total = np.zeros(K, dtype=np.float64)

    for s in shifts:
        preds = preds_per_shift[s]
        for i in range(N):
            g = int(gold[i])
            p = int(preds[i])
            shown_slot = (g - s) % K
            hit = 1.0 if p == g else 0.0
            slot_correct[shown_slot] += hit
            slot_total[shown_slot] += 1.0
            label_correct[g] += hit
            label_total[g] += 1.0

    slot_recalls = np.where(slot_total > 0, slot_correct / np.maximum(slot_total, 1.0), np.nan)
    label_recalls = np.where(label_total > 0, label_correct / np.maximum(label_total, 1.0), np.nan)

    slot_buckets: dict[str, float] = {}
    label_buckets: dict[str, float] = {}
    for start in range(0, K, bucket_size):
        end = min(K, start + bucket_size)
        tag = f"{start + 1}-{end}"
        sb = slot_recalls[start:end]
        lb = label_recalls[start:end]
        slot_buckets[tag] = float(np.nanmean(sb)) if np.any(~np.isnan(sb)) else 0.0
        label_buckets[tag] = float(np.nanmean(lb)) if np.any(~np.isnan(lb)) else 0.0

    # 4-rotation ensemble distribution
    ens_probs = np.mean([canonical_probs_by_shift[s] for s in shifts], axis=0)
    ens_preds = np.argmax(ens_probs, axis=-1)
    ens_acc = float(np.mean(ens_preds == gold))
    ens_nll = float(-np.mean(np.log(np.maximum(ens_probs[np.arange(N), gold], 1e-12))))

    return {
        "shifts": shifts,
        "any_flip_rate": any_flip,
        "pairwise_flip_rate": pairwise_flip,
        "slot_rstd": float(np.nanstd(slot_recalls)),
        "label_rstd": float(np.nanstd(label_recalls)),
        "physical_slot_bucket_recall": slot_buckets,
        "canonical_label_bucket_recall": label_buckets,
        "ensemble_accuracy": ens_acc,
        "ensemble_kl": ens_nll,  # Exact KL on one-hot gold targets
        "shift0_accuracy": float(np.mean(preds_per_shift[shifts[0]] == gold)),
    }
