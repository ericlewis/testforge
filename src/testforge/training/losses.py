"""Strictly proper scoring losses, WSD 1-sqrt schedules, LLRD & zero-WD parameter grouping."""

from __future__ import annotations

import math
import re
from typing import Any, Iterable, Sequence

import numpy as np

from testforge.core.types import TYPE_SCORE

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    _HAS_TORCH = True
except ImportError:  # pragma: no cover
    _HAS_TORCH = False


DEFAULT_ZERO_WD_PATTERNS: tuple[str, ...] = (
    "log_scale",
    "logit_scale",
    "log_temp",
    "card_slope",
    "lin_gate",
    "rank_gate",
    "norm",
    "bias",
    "layer_logits",
    "gamma",
    "q_query",
    "o_query",
)

_LAYER_INDEX_RE = re.compile(r"(?:^|\.)(?:layers|layer|h|blocks|transformer_encoder)\.(\d+)\.")


def is_zero_wd_param(
    name: str,
    ndim: int | None = None,
    patterns: Sequence[str] = DEFAULT_ZERO_WD_PATTERNS,
) -> bool:
    """Returns True if parameter must be strictly exempted from AdamW weight decay."""
    if ndim is not None and ndim <= 1:
        return True
    low = name.lower()
    return any(pat in low for pat in patterns)


def audit_zero_wd_names(
    param_groups: Sequence[dict[str, Any]],
    patterns: Sequence[str] = DEFAULT_ZERO_WD_PATTERNS,
) -> list[str]:
    """
    Gate 1 mandatory safety audit: returns any parameter name that matched a zero-WD pattern
    yet accidentally received `weight_decay > 0.0`. Empty list == PASS.
    """
    violations: list[str] = []
    for grp in param_groups:
        wd = float(grp.get("weight_decay", 0.0))
        if wd <= 0.0:
            continue
        for pname in grp.get("param_names", []):
            if is_zero_wd_param(str(pname), patterns=patterns):
                violations.append(str(pname))
    return violations


def wsd_lr_multiplier(
    step: int,
    total_steps: int,
    *,
    warmup_frac: float = 0.03,
    stable_frac: float = 0.77,
    cooldown_profile: str = "1-sqrt",
    min_lr_ratio: float = 0.0,
) -> float:
    """
    Warmup-Stable-Decay (WSD) schedule multiplier in [min_lr_ratio, 1.0]:
      - [0, warmup_steps): linear warmup
      - [warmup_steps, stable_end): constant 1.0
      - [stable_end, total_steps]: `1-sqrt` (1 - sqrt(u)), `cosine`, or `linear` cooldown
    """
    if total_steps <= 0:
        return 1.0
    s = max(0, min(step, total_steps))
    warmup_steps = max(1, int(round(total_steps * warmup_frac)))
    stable_end = max(warmup_steps, int(round(total_steps * (warmup_frac + stable_frac))))

    if s < warmup_steps:
        return float(s + 1) / float(warmup_steps)
    if s < stable_end or stable_end >= total_steps:
        return 1.0

    u = float(s - stable_end) / float(max(1, total_steps - stable_end))
    u = max(0.0, min(1.0, u))
    if cooldown_profile == "1-sqrt":
        raw = 1.0 - math.sqrt(u)
    elif cooldown_profile == "cosine":
        raw = 0.5 * (1.0 + math.cos(math.pi * u))
    elif cooldown_profile == "linear":
        raw = 1.0 - u
    else:
        raise ValueError(f"Unknown cooldown_profile: {cooldown_profile}")
    return min_lr_ratio + (1.0 - min_lr_ratio) * raw


def exact_rps_np(
    probs: np.ndarray,      # [Q, max_opts]
    targets: np.ndarray,    # [Q, max_opts]
    q_num_opts: np.ndarray, # [Q] int
) -> np.ndarray:
    """NumPy exact strictly proper Ranked Probability Score (Epstein, 1969)."""
    p = np.asarray(probs, dtype=np.float64)
    y = np.asarray(targets, dtype=np.float64)
    k = np.asarray(q_num_opts, dtype=np.int64)
    cdf_p = np.cumsum(p, axis=-1)
    cdf_y = np.cumsum(y, axis=-1)
    slots = np.arange(p.shape[-1])[None, :]
    cut_mask = slots < (k[:, None] - 1)
    sq_diff = ((cdf_p - cdf_y) ** 2) * cut_mask
    return sq_diff.sum(axis=-1) / np.maximum(k - 1, 1)


if _HAS_TORCH:

    def exact_differentiable_rps(
        probs: torch.Tensor,          # [Q, max_opts] float32
        targets: torch.Tensor,        # [Q, max_opts] float32
        q_num_opts: torch.Tensor,     # [Q] long
    ) -> torch.Tensor:
        """
        Exact strictly proper Ranked Probability Score (Epstein 1969):
            RPS(p, y) = (1 / (K - 1)) * sum_{k=0}^{K-2} (CDF_p[k] - CDF_y[k])^2
        Replaces improper Expected-L1 so p* = y remains strictly Bayes-optimal on soft ordinal targets.
        """
        cdf_p = probs.float().cumsum(dim=-1)
        cdf_y = targets.float().cumsum(dim=-1)
        slot_idx = torch.arange(probs.size(-1), device=probs.device).unsqueeze(0)
        cut_mask = slot_idx < (q_num_opts.unsqueeze(1) - 1)
        sq_diff = (cdf_p - cdf_y).pow(2) * cut_mask.float()
        return sq_diff.sum(dim=-1) / (q_num_opts - 1).clamp_min(1).float()


    def typed_proper_scoring_loss(
        logits: torch.Tensor,          # [Q, max_opts]
        targets: torch.Tensor,         # [Q, max_opts] soft or one-hot
        opt_mask: torch.Tensor,        # [Q, max_opts] bool
        q_types: torch.Tensor,         # [Q] long (0=choice, 1=score, 2=noul)
        q_num_opts: torch.Tensor,      # [Q] long
        w_rps: float = 0.50,
        w_brier: float = 0.0,
        reduction: str = "sum",        # "sum" for exact DDP world_size / Q_global parity
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """
        Strictly proper typed decision loss (label_smoothing = 0.0 always):
          - score:       CE + w_rps * RPS
          - choice/noul: CE + w_brier * Brier
        """
        masked = logits.float().masked_fill(~opt_mask, -1e4)
        log_p = F.log_softmax(masked, dim=-1)
        p = log_p.exp()
        y = targets.float()

        ce = -(y * log_p).sum(dim=-1)
        brier = ((p - y).pow(2) * opt_mask.float()).sum(dim=-1)
        rps = exact_differentiable_rps(p, y, q_num_opts)

        is_score = q_types == TYPE_SCORE
        per_q = torch.where(is_score, ce + w_rps * rps, ce + w_brier * brier)
        loss = per_q.sum() if reduction == "sum" else per_q.mean()
        stats = {
            "ce": float(ce.detach().mean().item()),
            "brier": float(brier.detach().mean().item()),
            "rps_score": float(rps[is_score].detach().mean().item()) if is_score.any() else 0.0,
        }
        return loss, stats


    def build_optimizer_param_groups(
        model: nn.Module,
        *,
        encoder_lr: float = 1.2e-5,
        head_lr: float = 1.2e-4,
        llrd: float = 0.94,
        embedding_lr_mult: float = 0.20,
        encoder_weight_decay: float = 0.10,
        head_weight_decay: float = 0.01,
        num_layers: int | None = None,
        zero_wd_patterns: Sequence[str] = DEFAULT_ZERO_WD_PATTERNS,
    ) -> list[dict[str, Any]]:
        """
        Builds AdamW parameter groups across any HF backbone + decision head with:
          - Strict zero weight decay on scales, slopes, gates, norms, biases, ScalarMix, pool queries
          - Geometric LLRD across backbone layers (`llrd ** (num_layers - 1 - layer_idx)`)
          - Lower embedding LR (`embedding_lr_mult * encoder_lr`)
        """
        # Infer num_layers if not passed
        inferred_max_layer = -1
        for name, _ in model.named_parameters():
            m = _LAYER_INDEX_RE.search(name)
            if m:
                inferred_max_layer = max(inferred_max_layer, int(m.group(1)))
        n_layers = num_layers if num_layers is not None else max(1, inferred_max_layer + 1)

        buckets: dict[tuple[float, float], dict[str, Any]] = {}
        for name, param in model.named_parameters():
            if not param.requires_grad:
                continue
            is_head = name.startswith("head.") or ".head." in name
            no_wd = is_zero_wd_param(name, ndim=param.ndim, patterns=zero_wd_patterns)

            if is_head:
                lr = head_lr
                wd = 0.0 if no_wd else head_weight_decay
            else:
                m = _LAYER_INDEX_RE.search(name)
                if "embed" in name.lower():
                    lr = encoder_lr * embedding_lr_mult
                elif m:
                    layer_idx = int(m.group(1))
                    depth_from_top = max(0, (n_layers - 1) - layer_idx)
                    lr = encoder_lr * (llrd ** depth_from_top)
                else:
                    lr = encoder_lr
                wd = 0.0 if no_wd else encoder_weight_decay

            key = (round(lr, 12), round(wd, 12))
            if key not in buckets:
                buckets[key] = {"params": [], "param_names": [], "lr": lr, "weight_decay": wd}
            buckets[key]["params"].append(param)
            buckets[key]["param_names"].append(name)

        groups = list(buckets.values())
        violations = audit_zero_wd_names(groups, patterns=zero_wd_patterns)
        if violations:
            raise RuntimeError(f"Zero-WD audit failed for parameters: {violations}")
        return groups
