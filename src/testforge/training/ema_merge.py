"""Dual EDM2 Power-Function EMA, overflow-safe KKT post-hoc synthesis, corrected WSM, and souping.

Key engineering fixes over raw draft prototypes:
  1. `wsm_merge_coefficients` uses the exact decreasing remaining-LR telescoping schedule so all
     weights are strictly non-negative, sum to 1.0 identically, and place monotone increasing weight
     on later stable-phase checkpoints for tail-weighted profiles (`1-sqrt`, `cosine-tail`).
  2. `DualEDM2PowerEMA.update` handles mixed-dtype HF backbones (BF16/FP16 params + FP32 shadows)
     cleanly without `_foreach_lerp_` dtype errors.
  3. Supports pausing during frozen-backbone head warmup + `reset_from(model)` on unfreeze.
"""

from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

import numpy as np

try:
    import torch
    import torch.nn as nn

    _HAS_TORCH = True
except ImportError:  # pragma: no cover
    _HAS_TORCH = False


# -----------------------------------------------------------------------------
# 1. EDM2 Power-Function EMA Math & Overflow-Safe KKT Synthesis (Pure NumPy)
# -----------------------------------------------------------------------------

def edm2_sigma_rel(gamma: float) -> float:
    """Relative EMA width sigma_rel = (g+1)^(1/2) * (g+2)^(-1) * (g+3)^(-1/2)."""
    return math.sqrt(gamma + 1.0) / ((gamma + 2.0) * math.sqrt(gamma + 3.0))


def edm2_gamma_from_sigma_rel(sigma_rel: float) -> float:
    """Solves sigma_rel(gamma) = target via monotone bisection for gamma > 0."""
    if not (0.0 < sigma_rel < 0.2886):
        raise ValueError(f"sigma_rel must lie in (0, 0.2886), got {sigma_rel}")
    lo, hi = 1e-3, 1e6
    for _ in range(100):
        mid = 0.5 * (lo + hi)
        if edm2_sigma_rel(mid) > sigma_rel:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def _power_ema_inner_product(t_i: float, g_i: float, t_j: float, g_j: float) -> float:
    """
    Exact Hilbert inner product <w_i, w_j> on [0, T] in overflow-safe ratio form:
        w_i(s) = ((g_i + 1) / t_i^(g_i + 1)) * s^(g_i)  for s in [0, t_i], else 0.
    """
    m = min(t_i, t_j)
    if m <= 0.0:
        return 0.0
    log_r_i = (g_i + 1.0) * math.log(m / t_i)
    log_r_j = (g_j + 1.0) * math.log(m / t_j)
    return ((g_i + 1.0) * (g_j + 1.0) / (g_i + g_j + 1.0)) * math.exp(log_r_i + log_r_j) / m


def solve_edm2_synthesis_weights(
    snapshot_meta: Sequence[tuple[float, float]],  # list of (t_i, gamma_i)
    target_t: float,
    target_gamma: float,
    ridge: float = 1e-10,
    constrain_sum_to_one: bool = True,
) -> np.ndarray:
    """
    Computes exact linear combination weights `alpha` over saved (t_i, gamma_i) EMA snapshots
    to synthesize an arbitrary power-function EMA profile (target_t, target_gamma) offline.
    """
    n = len(snapshot_meta)
    if n == 0:
        raise ValueError("snapshot_meta cannot be empty")

    A = np.zeros((n, n), dtype=np.float64)
    b = np.zeros(n, dtype=np.float64)
    for i, (ti, gi) in enumerate(snapshot_meta):
        b[i] = _power_ema_inner_product(ti, gi, target_t, target_gamma)
        for j in range(i, n):
            tj, gj = snapshot_meta[j]
            val = _power_ema_inner_product(ti, gi, tj, gj)
            A[i, j] = val
            A[j, i] = val

    diag_scale = float(np.mean(np.diag(A))) if n > 0 else 1.0
    A_reg = A + (ridge * max(diag_scale, 1e-12)) * np.eye(n, dtype=np.float64)

    if constrain_sum_to_one:
        K = np.zeros((n + 1, n + 1), dtype=np.float64)
        K[:n, :n] = A_reg
        K[:n, n] = 1.0
        K[n, :n] = 1.0
        rhs = np.zeros(n + 1, dtype=np.float64)
        rhs[:n] = b
        rhs[n] = 1.0
        sol = np.linalg.lstsq(K, rhs, rcond=None)[0]
        return sol[:n]

    return np.linalg.lstsq(A_reg, b, rcond=None)[0]


def _linear_combine_state_dicts(
    state_dicts: Sequence[Mapping[str, Any]],
    weights: Sequence[float],
) -> dict[str, Any]:
    """Combines either PyTorch Tensor state_dicts or NumPy array/scalar state_dicts in FP32/FP64."""
    keys = list(state_dicts[0].keys())
    out: dict[str, Any] = {}
    sample = state_dicts[0][keys[0]]
    is_torch = _HAS_TORCH and isinstance(sample, torch.Tensor)

    for k in keys:
        if is_torch:
            acc = torch.zeros_like(state_dicts[0][k], dtype=torch.float32)
            for w, sd in zip(weights, state_dicts):
                if abs(float(w)) > 1e-12:
                    acc.add_(sd[k].float(), alpha=float(w))
            out[k] = acc
        else:
            acc_np = np.zeros_like(np.asarray(state_dicts[0][k], dtype=np.float64))
            for w, sd in zip(weights, state_dicts):
                if abs(float(w)) > 1e-12:
                    acc_np += float(w) * np.asarray(sd[k], dtype=np.float64)
            out[k] = acc_np
    return out


def synthesize_edm2_state_dict(
    snapshots: Sequence[Mapping[str, Any]],  # {"t", "gamma", "state_dict"}
    target_t: float,
    target_sigma_rel: float,
) -> tuple[dict[str, Any], np.ndarray]:
    """Synthesizes an arbitrary EDM2 sigma_rel checkpoint offline without retraining."""
    target_gamma = edm2_gamma_from_sigma_rel(target_sigma_rel)
    meta = [(float(s["t"]), float(s["gamma"])) for s in snapshots]
    alphas = solve_edm2_synthesis_weights(meta, target_t=target_t, target_gamma=target_gamma)
    merged = _linear_combine_state_dicts([s["state_dict"] for s in snapshots], alphas.tolist())
    return merged, alphas


# -----------------------------------------------------------------------------
# 2. Corrected Warmup-Stable-Merge (WSM, ICLR 2026) & Souping
# -----------------------------------------------------------------------------

def wsm_merge_coefficients(
    num_checkpoints: int,
    profile: str = "1-sqrt",
) -> list[float]:
    """
    Computes exact non-negative Warmup-Stable-Merge coefficients summing to 1.0 for `m`
    chronologically ordered stable-phase checkpoints (earliest -> latest).

    Telescoping identity: for a decreasing remaining-LR curve r(u) with r(0)=1 and r(1)=0,
        c_j = r(j / m) - r((j + 1) / m)  >= 0,   sum_{j=0}^{m-1} c_j = 1.0.

    Profiles:
      - "1-sqrt":       r(u) = sqrt(1 - u)          -> strictly increasing tail-weighted (heaviest on latest)
      - "cosine-tail":  r(u) = cos(0.5 * pi * u)    -> strictly increasing tail-weighted
      - "cosine":       r(u) = 0.5 * (1 + cos(pi*u))-> symmetric S-curve bell weights
      - "linear":       r(u) = 1 - u                -> exact uniform 1/m (WSM linear-decay theorem)
      - "uniform":      explicit 1/m
      - "1-sqrt-front": r(u) = 1 - sqrt(u)          -> front-loaded decay simulation
    """
    m = int(num_checkpoints)
    if m <= 0:
        raise ValueError("num_checkpoints must be >= 1")
    if m == 1:
        return [1.0]
    if profile in ("uniform", "linear"):
        return [1.0 / m] * m

    def _remaining_lr(u: float) -> float:
        if profile == "1-sqrt":
            return math.sqrt(max(0.0, 1.0 - u))
        if profile == "cosine-tail":
            return math.cos(0.5 * math.pi * u)
        if profile == "cosine":
            return 0.5 * (1.0 + math.cos(math.pi * u))
        if profile == "1-sqrt-front":
            return max(0.0, 1.0 - math.sqrt(max(0.0, u)))
        raise ValueError(f"Unknown WSM profile: {profile}")

    rs = [_remaining_lr(j / m) for j in range(m + 1)]
    rs[0] = 1.0
    rs[-1] = 0.0
    coeffs = [max(0.0, rs[j] - rs[j + 1]) for j in range(m)]
    tot = sum(coeffs)
    return [c / tot for c in coeffs]


def wsm_merge_state_dicts(
    checkpoints: Sequence[Mapping[str, Any]],
    profile: str = "1-sqrt",
) -> tuple[dict[str, Any], list[float]]:
    coeffs = wsm_merge_coefficients(len(checkpoints), profile=profile)
    merged = _linear_combine_state_dicts(checkpoints, coeffs)
    return merged, coeffs


def soup_state_dicts(checkpoints: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Uniform N-point model soup (e.g., 3-point Stage 2B soup over theta_{T/2}, theta_{3T/4}, theta_T)."""
    m = len(checkpoints)
    if m == 0:
        raise ValueError("checkpoints cannot be empty")
    return _linear_combine_state_dicts(checkpoints, [1.0 / m] * m)


# -----------------------------------------------------------------------------
# 3. Dtype-Safe Dual EDM2 Power-Function EMA (PyTorch)
# -----------------------------------------------------------------------------

if _HAS_TORCH:

    class DualEDM2PowerEMA:
        """
        Tracks two GPU-resident FP32 EDM2 Power-Function EMA shadows simultaneously:
            beta_gamma(t) = (1 - 1 / t) ** (gamma + 1),  t = 1, 2, ...

        - At t = 1, beta = 0.0 -> step-0 random-head bias vanishes immediately.
        - Pause during frozen-backbone head warmup, then call `reset_from(model)` on unfreeze.
        - Dtype-safe: supports FP32, BF16, and FP16 HF model parameters without `_foreach_lerp_` errors.
        """

        def __init__(
            self,
            model: nn.Module,
            gammas: tuple[float, float] = (16.97, 6.94),
        ):
            self.gammas = tuple(float(g) for g in gammas)
            self.step_count = 0
            self.paused = False
            self.param_names = [name for name, _ in model.named_parameters()]
            self.shadows: list[dict[str, torch.Tensor]] = [
                {name: p.detach().clone().float() for name, p in model.named_parameters()}
                for _ in self.gammas
            ]

        def pause(self) -> None:
            self.paused = True

        def resume(self) -> None:
            self.paused = False

        @torch.no_grad()
        def reset_from(self, model: nn.Module) -> None:
            """Call once right after frozen-backbone head warmup finishes so t=1 starts cleanly."""
            self.step_count = 0
            self.paused = False
            for shadow in self.shadows:
                for name, p in model.named_parameters():
                    shadow[name].copy_(p.detach().float())

        @torch.no_grad()
        def update(self, model: nn.Module) -> tuple[float, ...]:
            if self.paused:
                return tuple(1.0 for _ in self.gammas)

            self.step_count += 1
            t = self.step_count
            params_by_name = dict(model.named_parameters())
            # Cast any non-FP32 (BF16/FP16) source tensors cleanly so _foreach_lerp_ never fails
            src_list = [
                params_by_name[name].detach()
                if params_by_name[name].dtype == torch.float32
                else params_by_name[name].detach().float()
                for name in self.param_names
            ]

            betas: list[float] = []
            for g, shadow in zip(self.gammas, self.shadows):
                beta = (1.0 - 1.0 / t) ** (g + 1.0)
                alpha = 1.0 - beta
                shadow_list = [shadow[name] for name in self.param_names]
                torch._foreach_lerp_(shadow_list, src_list, alpha)
                betas.append(beta)
            return tuple(betas)

        def snapshot_state_dicts(self) -> list[dict[str, Any]]:
            return [
                {
                    "t": self.step_count,
                    "gamma": g,
                    "sigma_rel": edm2_sigma_rel(g),
                    "state_dict": {k: v.cpu().clone() for k, v in shadow.items()},
                }
                for g, shadow in zip(self.gammas, self.shadows)
            ]

        def state_dict(self) -> dict[str, Any]:
            return {
                "gammas": list(self.gammas),
                "step_count": self.step_count,
                "paused": self.paused,
                "shadows": [{k: v.cpu() for k, v in sh.items()} for sh in self.shadows],
            }

        def load_state_dict(self, state: dict[str, Any], device: torch.device) -> None:
            self.gammas = tuple(float(g) for g in state["gammas"])
            self.step_count = int(state["step_count"])
            self.paused = bool(state.get("paused", False))
            self.shadows = [
                {k: v.to(device=device, dtype=torch.float32) for k, v in sh.items()}
                for sh in state["shadows"]
            ]
