"""Transferable 3-Layer Calibration, Zero-Shot Debiasing, LTT & O(K) RPS Conformal Sets.

All optimization runs strictly in FP64 on EMA/merged checkpoint logits (never raw weights):
  1. LogCardinalityTemperatureCalibrator: 6-parameter log T(type, K) = a_type + b_type * log(K/2)
     minimizing NLL + Brier via convex L-BFGS-B on a balanced multi-domain calibration split.
  2. contextual_debias_logits (default prior-agnostic zero-shot debiaser) and
     batch_debias_logits (explicitly gated by `balanced_prior_only=True`).
  3. LearnThenTestCalibrator: exact finite-sample Clopper-Pearson threshold guarantees.
  4. RPSConformalOrdinalPredictor: O(K) conformal prediction returning guaranteed contiguous
     ordinal prediction intervals (e.g. {B1, B2}) on `score` questions.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np
from scipy.optimize import minimize
from scipy.stats import beta as beta_dist

from testforge.core.types import softmax_np


# -----------------------------------------------------------------------------
# 1. 6-Parameter Per-Type + Log-Cardinality FP64 Calibrator
# -----------------------------------------------------------------------------

@dataclass
class LogCardinalityTemperatureCalibrator:
    """
    6-parameter log-linear temperature curve across question types (choice=0, score=1, noul=2):
        log T(type, K) = a[type] + b[type] * log(K / 2)
    Because T(type, K) > 0 is a single positive scalar per decision, argmax accuracy is
    strictly invariant while eliminating K=2 vs K=6 vs K=20-150 sharpness mismatch.
    """

    a: np.ndarray  # shape [3], float64
    b: np.ndarray  # shape [3], float64

    def __init__(self, a: Sequence[float] | None = None, b: Sequence[float] | None = None):
        self.a = np.asarray(a if a is not None else [0.0, 0.0, 0.0], dtype=np.float64)
        self.b = np.asarray(b if b is not None else [0.0, 0.0, 0.0], dtype=np.float64)

    def temperature(self, q_type: int, k: int) -> float:
        log_t = float(self.a[q_type] + self.b[q_type] * math.log(max(2, int(k)) / 2.0))
        log_t = max(-2.5, min(2.5, log_t))
        return math.exp(log_t)

    def calibrate_logits(self, logits: Sequence[float] | np.ndarray, q_type: int) -> np.ndarray:
        arr = np.asarray(logits, dtype=np.float64)
        return arr / self.temperature(q_type, len(arr))

    def calibrate_probs(self, logits: Sequence[float] | np.ndarray, q_type: int) -> np.ndarray:
        return softmax_np(self.calibrate_logits(logits, q_type))

    def fit(
        self,
        logits_list: Sequence[Sequence[float]],
        targets_list: Sequence[Sequence[float]],
        q_types: Sequence[int],
        *,
        sample_weights: Sequence[float] | None = None,
        brier_weight: float = 0.25,
        l2_reg: float = 1e-4,
        max_iter: int = 200,
        min_slope_samples: int = 50,
        non_sharpening_types: Sequence[int] = (),
        a_bounds_by_type: Mapping[int, tuple[float, float]] | None = None,
        b_bounds_by_type: Mapping[int, tuple[float, float]] | None = None,
    ) -> dict[str, Any]:
        """Fits per-type (a_t, b_t) in vectorized FP64 via L-BFGS-B minimizing weighted NLL + brier_weight * Brier."""
        n = len(logits_list)
        if n == 0:
            raise ValueError("Cannot fit calibrator on empty dataset")

        w_all = (
            np.asarray(sample_weights, dtype=np.float64)
            if sample_weights is not None
            else np.ones(n, dtype=np.float64)
        )
        summary: dict[str, Any] = {}

        for t_id in (0, 1, 2):
            idxs = [i for i, qt in enumerate(q_types) if int(qt) == t_id]
            if not idxs:
                continue
            n_t = len(idxs)
            t_widths = [len(logits_list[i]) for i in idxs]
            max_k = max(t_widths)
            Z = np.zeros((n_t, max_k), dtype=np.float64)
            Y = np.zeros((n_t, max_k), dtype=np.float64)
            valid_mask = np.zeros((n_t, max_k), dtype=bool)
            for r, idx in enumerate(idxs):
                w = t_widths[r]
                if w > 0:
                    Z[r, :w] = np.asarray(logits_list[idx], dtype=np.float64)
                    Y[r, :w] = np.asarray(targets_list[idx], dtype=np.float64)
                    valid_mask[r, :w] = True

            t_log_k = np.asarray([math.log(max(2, w) / 2.0) for w in t_widths], dtype=np.float64)
            t_w = w_all[idxs]
            t_w = t_w / max(float(np.sum(t_w)), 1e-12)
            has_k_spread = bool(np.ptp(t_log_k) > 1e-6 and n_t >= min_slope_samples)

            def _objective(params: np.ndarray) -> float:
                a_t = float(params[0])
                b_t = float(params[1]) if has_k_spread else 0.0
                temps = np.exp(np.clip(a_t + b_t * t_log_k, -2.5, 2.5))[:, None]
                scaled = Z / temps
                row_max = np.max(np.where(valid_mask, scaled, -np.inf), axis=-1, keepdims=True)
                shifted = np.where(valid_mask, scaled - row_max, 0.0)
                exp_s = np.where(valid_mask, np.exp(shifted), 0.0)
                lse = np.log(np.clip(np.sum(exp_s, axis=-1, keepdims=True), 1e-300, None))
                log_p = np.where(valid_mask, shifted - lse, 0.0)
                p = np.where(valid_mask, np.exp(log_p), 0.0)
                nll = -np.sum(np.where(valid_mask, Y * log_p, 0.0), axis=-1)
                brier = np.sum(np.where(valid_mask, (p - Y) ** 2, 0.0), axis=-1)
                total = float(np.dot(t_w, nll + brier_weight * brier))
                reg = l2_reg * (a_t * a_t + b_t * b_t)
                return float(total + reg)

            a_lo, a_hi = (-2.5, 2.5)
            if a_bounds_by_type and t_id in a_bounds_by_type:
                a_lo, a_hi = float(a_bounds_by_type[t_id][0]), float(a_bounds_by_type[t_id][1])
            if t_id in non_sharpening_types:
                a_lo = max(a_lo, 0.0)
            b_lo, b_hi = (-1.5, 1.5)
            if b_bounds_by_type and t_id in b_bounds_by_type:
                b_lo, b_hi = float(b_bounds_by_type[t_id][0]), float(b_bounds_by_type[t_id][1])
            if t_id in non_sharpening_types and not (b_bounds_by_type and t_id in b_bounds_by_type):
                b_lo = max(b_lo, 0.0)

            res = minimize(
                _objective,
                x0=np.array(
                    [
                        min(a_hi, max(a_lo, float(self.a[t_id]))),
                        min(b_hi, max(b_lo, float(self.b[t_id]))) if has_k_spread else 0.0,
                    ],
                    dtype=np.float64,
                ),
                method="L-BFGS-B",
                bounds=[(a_lo, a_hi), (b_lo, b_hi)],
                options={"maxiter": max_iter},
            )
            self.a[t_id] = float(res.x[0])
            self.b[t_id] = float(res.x[1]) if has_k_spread else 0.0
            summary[f"type_{t_id}"] = {
                "n": len(idxs),
                "a": round(self.a[t_id], 6),
                "b": round(self.b[t_id], 6),
                "T_at_K2": round(self.temperature(t_id, 2), 4),
                "T_at_K6": round(self.temperature(t_id, 6), 4),
                "T_at_K20": round(self.temperature(t_id, 20), 4),
                "success": bool(res.success),
            }

        return summary

    def to_dict(self) -> dict[str, list[float]]:
        return {"cal_a": self.a.tolist(), "cal_b": self.b.tolist()}


# -----------------------------------------------------------------------------
# 2. Zero-Shot Inference Debiasing (Contextual Default + Guarded Batch)
# -----------------------------------------------------------------------------

def contextual_debias_logits(
    logits: np.ndarray,                 # [..., K]
    content_free_logits: np.ndarray,    # [K] logits from cached `state=""` / `"N/A"` pass
    strength: float = 1.0,
) -> np.ndarray:
    """
    Production-safe prior-agnostic zero-shot debiasing (Zhao et al. / Contextual Calibration):
    subtracts the content-free log-probability prior without assuming balanced test streams.
    """
    z = np.asarray(logits, dtype=np.float64)
    p_cf = softmax_np(np.asarray(content_free_logits, dtype=np.float64))
    log_cf = np.log(np.maximum(p_cf, 1e-6))
    return z - float(strength) * log_cf


def batch_debias_logits(
    logits: np.ndarray,                 # [N, K]
    *,
    balanced_prior_only: bool = False,
    eps: float = 1e-6,
) -> np.ndarray:
    """
    Zero-shot Batch Calibration: z'_k = z_k - log(max(p_bar_k, eps)).

    WARNING: Assumes an approximately uniform test-stream class prior!
    Caller must explicitly pass `balanced_prior_only=True` to prevent accidental use on
    imbalanced production streams (where it forces rare classes toward uniform frequency).
    """
    if not balanced_prior_only:
        raise ValueError(
            "Batch Calibration assumes a balanced class prior and harms imbalanced production streams. "
            "Use `contextual_debias_logits` by default, or pass `balanced_prior_only=True` explicitly."
        )
    z = np.asarray(logits, dtype=np.float64)
    probs = softmax_np(z, axis=-1)
    p_bar = np.mean(probs, axis=0)
    return z - np.log(np.maximum(p_bar, eps))[None, :]


# -----------------------------------------------------------------------------
# 3. Learn-Then-Test (LTT) Finite-Sample Threshold Calibrator
# -----------------------------------------------------------------------------

@dataclass(frozen=True)
class LTTThresholdResult:
    threshold: float | None
    feasible: bool
    empirical_risk: float
    upper_confidence_bound: float
    accepted_coverage: float
    n_accepted: int


class LearnThenTestCalibrator:
    """
    Finite-sample Learn-Then-Test (Angelopoulos et al.) threshold selection using exact
    Clopper-Pearson upper confidence bounds with Bonferroni FWER control over the grid.
    Guarantees P(Risk(tau_hat) <= alpha_risk) >= 1 - delta on exchangeable streams.
    """

    def __init__(self, alpha_risk: float = 0.05, delta: float = 0.05, grid_size: int = 25):
        if not (0.0 < alpha_risk < 1.0) or not (0.0 < delta < 1.0):
            raise ValueError("alpha_risk and delta must lie in (0, 1)")
        self.alpha_risk = float(alpha_risk)
        self.delta = float(delta)
        self.grid_size = int(grid_size)

    @staticmethod
    def clopper_pearson_ucb(n_errors: int, n_total: int, delta_adj: float) -> float:
        if n_total <= 0:
            return 1.0
        if n_errors >= n_total:
            return 1.0
        return float(beta_dist.ppf(1.0 - delta_adj, n_errors + 1, n_total - n_errors))

    def fit(
        self,
        confidences: Sequence[float],
        correct: Sequence[bool | int],
    ) -> LTTThresholdResult:
        confs = np.asarray(confidences, dtype=np.float64)
        corr = np.asarray(correct, dtype=np.int64)
        n = len(confs)
        if n == 0:
            return LTTThresholdResult(None, False, 1.0, 1.0, 0.0, 0)

        grid = np.linspace(0.0, 0.99, self.grid_size)
        delta_adj = self.delta / float(len(grid))

        # Pick the SMALLEST threshold (highest coverage) whose UCB <= alpha_risk
        for tau in grid:
            acc_mask = confs >= tau
            n_acc = int(np.sum(acc_mask))
            if n_acc == 0:
                continue
            n_err = int(np.sum(corr[acc_mask] == 0))
            ucb = self.clopper_pearson_ucb(n_err, n_acc, delta_adj)
            if ucb <= self.alpha_risk:
                return LTTThresholdResult(
                    threshold=float(tau),
                    feasible=True,
                    empirical_risk=float(n_err / n_acc),
                    upper_confidence_bound=ucb,
                    accepted_coverage=float(n_acc / n),
                    n_accepted=n_acc,
                )

        return LTTThresholdResult(
            threshold=None,
            feasible=False,
            empirical_risk=float(np.mean(corr == 0)),
            upper_confidence_bound=1.0,
            accepted_coverage=0.0,
            n_accepted=0,
        )


# -----------------------------------------------------------------------------
# 4. O(K) RPS Conformal Prediction for Contiguous Ordinal Intervals (`score`)
# -----------------------------------------------------------------------------

class RPSConformalOrdinalPredictor:
    """
    Distribution-free O(K) conformal predictor for ordinal `score` questions using the
    exact Ranked Probability Score nonconformity measure:
        s(p, y) = RPS(p, e_y) = (1 / (K - 1)) * sum_{c=0}^{K-2} (CDF_p[c] - 1[y <= c])^2

    Because s(p, y) is unimodal/convex along the ordinal axis y = 0..K-1, the sublevel set
    {y : s(p, y) <= q_hat} is mathematically guaranteed to be a CONTIGUOUS interval [lo, hi]
    (e.g., {B1, B2}) with finite-sample marginal coverage >= 1 - alpha!
    """

    def __init__(self, alpha: float = 0.10):
        if not (0.0 < alpha < 1.0):
            raise ValueError("alpha must lie in (0, 1)")
        self.alpha = float(alpha)
        self.q_hat: float | None = None

    @staticmethod
    def all_class_rps_scores(probs: Sequence[float] | np.ndarray) -> np.ndarray:
        """Computes RPS(p, e_y) for all y in 0..K-1 in O(K) operations."""
        p = np.asarray(probs, dtype=np.float64)
        p = p / max(float(np.sum(p)), 1e-12)
        K = len(p)
        if K <= 1:
            return np.zeros(K, dtype=np.float64)
        cdf = np.cumsum(p)[:-1]  # length K - 1
        # For class y, target CDF is 0 for c < y and 1 for c >= y.
        # Prefix sums of cdf^2 (for c < y) + suffix sums of (cdf - 1)^2 (for c >= y) -> O(K)!
        sq0 = cdf * cdf
        sq1 = (cdf - 1.0) ** 2
        pref0 = np.concatenate([[0.0], np.cumsum(sq0)])        # len K
        suff1 = np.concatenate([np.cumsum(sq1[::-1])[::-1], [0.0]])  # len K
        return (pref0 + suff1) / float(K - 1)

    def fit(self, probs_cal: Sequence[Sequence[float]], gold_indices: Sequence[int]) -> float:
        scores = [
            float(self.all_class_rps_scores(p)[int(y)])
            for p, y in zip(probs_cal, gold_indices)
        ]
        n = len(scores)
        if n == 0:
            raise ValueError("Calibration set cannot be empty")
        level = min(1.0, math.ceil((n + 1) * (1.0 - self.alpha)) / float(n))
        self.q_hat = float(np.quantile(np.asarray(scores, dtype=np.float64), level, method="higher"))
        return self.q_hat

    def predict_interval(self, probs: Sequence[float] | np.ndarray) -> list[int]:
        if self.q_hat is None:
            raise RuntimeError("Call fit() before predict_interval()")
        scores = self.all_class_rps_scores(probs)
        included = [int(i) for i, s in enumerate(scores) if s <= self.q_hat + 1e-12]
        if not included:
            return [int(np.argmin(scores))]
        # Enforce contiguous span [min, max] (already contiguous by RPS convexity)
        return list(range(min(included), max(included) + 1))
