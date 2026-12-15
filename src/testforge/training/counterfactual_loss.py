"""Counterfactual invariance, decisive-flip margin, and whole-case contradiction losses."""

from __future__ import annotations

from typing import Sequence

import torch
import torch.nn.functional as F


def invariance_kl_loss(
    logits_base: torch.Tensor,
    logits_irrel: torch.Tensor,
    *,
    temperature: float = 1.0,
) -> torch.Tensor:
    """Symmetric KL divergence enforcing invariant distributions across irrelevant edits."""
    t = max(float(temperature), 1e-4)
    lb = logits_base.float() / t
    li = logits_irrel.float() / t

    log_pb = F.log_softmax(lb, dim=-1)
    log_pi = F.log_softmax(li, dim=-1)
    pb = log_pb.exp()
    pi = log_pi.exp()

    kl_bi = (pb * (log_pb - log_pi)).sum(dim=-1)
    kl_ib = (pi * (log_pi - log_pb)).sum(dim=-1)
    return (0.5 * (kl_bi + kl_ib)).mean() * (t * t)


def decisive_flip_margin_loss(
    logits_flip: torch.Tensor,
    gold_flip: int | torch.Tensor,
    gold_base: int | torch.Tensor,
    *,
    margin: float = 1.0,
) -> torch.Tensor:
    """Margin ranking loss requiring `logits_flip[gold_flip] - logits_flip[gold_base] >= margin`."""
    lf = logits_flip.float()
    if lf.ndim == 1:
        gf = int(gold_flip)
        gb = int(gold_base)
        if gf == gb:
            return lf.sum() * 0.0
        gap = lf[gf] - lf[gb]
        return F.relu(float(margin) - gap)

    if lf.ndim != 2:
        raise ValueError(f"Expected 1D [K] or 2D [B, K] logits_flip, got shape {tuple(lf.shape)}")

    bsz = lf.size(0)
    gf_t = torch.as_tensor(gold_flip, device=lf.device, dtype=torch.long).view(bsz)
    gb_t = torch.as_tensor(gold_base, device=lf.device, dtype=torch.long).view(bsz)
    active = gf_t != gb_t
    if not bool(active.any()):
        return lf.sum() * 0.0

    b_idx = torch.arange(bsz, device=lf.device, dtype=torch.long)
    gap = lf[b_idx, gf_t] - lf[b_idx, gb_t]
    losses = F.relu(float(margin) - gap)
    return losses[active].mean()


def whole_case_contradiction_loss(
    logits_a: torch.Tensor,
    logits_b: torch.Tensor,
    forbidden_pairs: Sequence[tuple[int, int]] | torch.Tensor,
    *,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Smooth joint penalty on mutually contradictory multi-question option pairs `(i, j)`."""
    la = logits_a.float()
    lb = logits_b.float()
    pairs_t = (
        forbidden_pairs.to(device=la.device, dtype=torch.long)
        if isinstance(forbidden_pairs, torch.Tensor)
        else torch.tensor(list(forbidden_pairs), device=la.device, dtype=torch.long)
    )
    if pairs_t.numel() == 0:
        return (la.sum() + lb.sum()) * 0.0

    pa = F.softmax(la, dim=-1)
    pb = F.softmax(lb, dim=-1)
    ia = pairs_t[:, 0]
    jb = pairs_t[:, 1]
    joint_bad = pa[..., ia] * pb[..., jb]
    penalty = -torch.log(torch.clamp(1.0 - joint_bad, min=float(eps)))
    return penalty.mean()
