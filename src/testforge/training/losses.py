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
    "listwise_alpha",
    "log_temp",
    "card_slope",
    "lin_gate",
    "rank_gate",
    "mask_gate",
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


    def stable_forward_kl_from_log_probs(
        log_p_target: torch.Tensor,
        log_p_pred: torch.Tensor,
        opt_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Numerically stable, term-wise non-negative Forward KL(target || pred) per row.

        Uses the Bregman identity KL(p || q) = sum_i p_i * (exp(u_i) - 1 - u_i)
        where u_i = log_q_i - log_p_i. Every term is >= 0, eliminating cross-class
        catastrophic cancellation when p ~ q (e.g. RLCD ref_logits anchor or
        near-identical distillation) and preserving exact analytic gradients (q - p).
        """
        lpt = torch.where(opt_mask, log_p_target, torch.zeros_like(log_p_target))
        lps = torch.where(opt_mask, log_p_pred, torch.zeros_like(log_p_pred))
        p_t = torch.where(opt_mask, lpt.exp(), torch.zeros_like(lpt))
        p_s = torch.where(opt_mask, lps.exp(), torch.zeros_like(lps))
        u = lps - lpt
        u_small = u.clamp(-0.05, 0.05)
        g_taylor = (u_small * u_small) * (
            0.5 + u_small * (1.0 / 6.0 + u_small * (1.0 / 24.0 + u_small * (1.0 / 120.0 + u_small / 720.0)))
        )
        u_mid = u.clamp(-80.0, 10.0)
        g_expm1 = torch.expm1(u_mid) - u_mid
        term_small = p_t * g_taylor
        term_mid = p_t * g_expm1
        term_large = p_s - p_t * (1.0 + u)
        term = torch.where(
            u.abs() <= 0.05,
            term_small,
            torch.where(u <= 10.0, term_mid, term_large),
        )
        return torch.where(opt_mask, term, torch.zeros_like(term)).sum(dim=-1)


    def _per_question_gold_losses(
        logits: torch.Tensor,          # [Q, max_opts]
        targets: torch.Tensor,         # [Q, max_opts]
        opt_mask: torch.Tensor,        # [Q, max_opts] bool
        q_types: torch.Tensor,         # [Q] long
        q_num_opts: torch.Tensor,      # [Q] long
        w_rps: float = 0.50,
        w_brier: float = 0.0,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Per-question `[Q]` proper scoring loss plus `(ce, brier, rps)` components in FP32."""
        masked = logits.float().masked_fill(~opt_mask, -1e4)
        log_p = F.log_softmax(masked, dim=-1)
        p = log_p.exp()
        y = targets.float()

        ce = -(y * log_p).sum(dim=-1)
        brier = ((p - y).pow(2) * opt_mask.float()).sum(dim=-1)
        rps = exact_differentiable_rps(p, y, q_num_opts)

        is_score = q_types == TYPE_SCORE
        per_q = torch.where(is_score, ce + w_rps * rps, ce + w_brier * brier)
        return per_q, ce, brier, rps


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
        per_q, ce, brier, rps = _per_question_gold_losses(
            logits, targets, opt_mask, q_types, q_num_opts, w_rps=w_rps, w_brier=w_brier
        )
        is_score = q_types == TYPE_SCORE
        loss = per_q.sum() if reduction == "sum" else per_q.mean()
        stats = {
            "ce": float(ce.detach().mean().item()),
            "brier": float(brier.detach().mean().item()),
            "rps_score": float(rps[is_score].detach().mean().item()) if is_score.any() else 0.0,
        }
        return loss, stats


    def _resolve_teacher_logits_and_probs(
        opt_mask: torch.Tensor,
        gold_targets: torch.Tensor,
        *,
        teacher_probs: torch.Tensor | None,
        has_teacher_probs: torch.Tensor | None,
        teacher_logits: torch.Tensor | None,
        has_teacher_logits: torch.Tensor | None,
        use_wclip: bool,
        wclip_eta: float,
        wclip_margin: float,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, dict[str, float]]:
        """Resolves masked teacher logits/probs with optional EMNLP 2026 W-Clip protection."""
        Q, K = opt_mask.shape
        device = opt_mask.device
        has_l = (
            has_teacher_logits.bool().to(device)
            if has_teacher_logits is not None
            else torch.full((Q,), teacher_logits is not None, dtype=torch.bool, device=device)
        )
        has_p = (
            has_teacher_probs.bool().to(device)
            if has_teacher_probs is not None
            else torch.full((Q,), teacher_probs is not None, dtype=torch.bool, device=device)
        )
        has_t = has_l | has_p

        z_l = (
            teacher_logits.float().to(device).masked_fill(~opt_mask, -1e9)
            if teacher_logits is not None
            else torch.zeros((Q, K), dtype=torch.float32, device=device)
        )
        if teacher_probs is not None:
            p_raw_in = teacher_probs.float().to(device) * opt_mask.float()
            p_norm_in = p_raw_in / p_raw_in.sum(dim=-1, keepdim=True).clamp_min(1e-12)
            z_p = torch.log(p_norm_in.clamp_min(1e-7)).masked_fill(~opt_mask, -1e9)
        else:
            p_norm_in = torch.zeros((Q, K), dtype=torch.float32, device=device)
            z_p = torch.zeros((Q, K), dtype=torch.float32, device=device)

        z_t_raw = torch.where(has_l.unsqueeze(-1), z_l, z_p)
        p_from_l = F.softmax(z_t_raw, dim=-1) * opt_mask.float()
        p_t_raw = torch.where(has_p.unsqueeze(-1), p_norm_in, p_from_l)

        wclip_trig_frac = 0.0
        if use_wclip and bool(has_t.any().item()):
            from testforge.distill.wclip_distill import apply_wclip

            y_g = gold_targets.float().to(device)
            p_t_clean, _ = apply_wclip(
                teacher_probs=p_t_raw,
                gold_targets=y_g,
                opt_mask=opt_mask,
                eta=wclip_eta,
                margin_scale=wclip_margin,
            )
            y_pos = torch.where(y_g > 1e-12, y_g, torch.ones_like(y_g))
            h_gold = -torch.where(y_g > 1e-12, y_g * torch.log(y_pos), torch.zeros_like(y_g)).sum(dim=-1)
            k_star = p_t_raw.masked_fill(~opt_mask, -1.0).argmax(dim=-1)
            y_idx = y_g.masked_fill(~opt_mask, -1.0).argmax(dim=-1)
            triggered = has_t & (h_gold <= 1e-4) & (k_star != y_idx)
            wclip_trig_frac = float(triggered[has_t].float().mean().item())
            z_t_clipped = torch.log(p_t_clean.clamp_min(1e-7)).masked_fill(~opt_mask, -1e9)
            z_t = torch.where(triggered.unsqueeze(-1), z_t_clipped, z_t_raw)
            p_t = torch.where(triggered.unsqueeze(-1), p_t_clean, p_t_raw)
        else:
            z_t = z_t_raw
            p_t = p_t_raw

        return z_t, p_t, has_t, {
            "teacher_active_frac": float(has_t.float().mean().item()),
            "wclip_triggered_frac": wclip_trig_frac,
        }


    def logit_distillation_loss(
        student_logits: torch.Tensor,          # [Q, max_opts]
        gold_targets: torch.Tensor,            # [Q, max_opts]
        opt_mask: torch.Tensor,                # [Q, max_opts] bool
        q_types: torch.Tensor,                 # [Q] long
        q_num_opts: torch.Tensor,              # [Q] long
        *,
        teacher_probs: torch.Tensor | None = None,
        has_teacher_probs: torch.Tensor | None = None,
        teacher_logits: torch.Tensor | None = None,
        has_teacher_logits: torch.Tensor | None = None,
        mode: str = "temp_kl",
        alpha_kd: float = 0.5,
        tau: float = 2.0,
        tau_gt2_only: bool = False,
        use_wclip: bool = False,
        wclip_eta: float = 0.50,
        wclip_margin: float = 0.70,
        w_rps: float = 0.0,
        w_brier: float = 0.0,
        reduction: str = "sum",
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """Direct raw-logit / W-Clip / 50:50 Crivo-Amber distillation with seamless per-row fallback to gold loss."""
        valid_modes = ("temp_kl", "zscore_logit_mse", "centered_logit_mse", "wclip_kd", "blend_50_50", "switch_dual_t")
        if mode not in valid_modes:
            raise ValueError(f"Unknown distill mode {mode!r}; expected one of {valid_modes}")

        per_q_gold, _, _, _ = _per_question_gold_losses(
            student_logits, gold_targets, opt_mask, q_types, q_num_opts, w_rps=w_rps, w_brier=w_brier
        )
        effective_wclip = bool(use_wclip or mode in ("wclip_kd", "switch_dual_t"))
        z_t, p_t, has_t, t_stats = _resolve_teacher_logits_and_probs(
            opt_mask=opt_mask,
            gold_targets=gold_targets,
            teacher_probs=teacher_probs,
            has_teacher_probs=has_teacher_probs,
            teacher_logits=teacher_logits,
            has_teacher_logits=has_teacher_logits,
            use_wclip=effective_wclip,
            wclip_eta=wclip_eta,
            wclip_margin=wclip_margin,
        )
        if not bool(has_t.any().item()):
            loss = per_q_gold.sum() if reduction == "sum" else per_q_gold.mean()
            return loss, {
                "kd_loss": 0.0,
                "gold_loss": float(per_q_gold.detach().mean().item()),
                **t_stats,
            }

        z_s_raw = student_logits.float()
        z_s_masked = z_s_raw.masked_fill(~opt_mask, -1e9)
        tau_safe = max(float(tau), 1e-4)
        tau_vec = (
            torch.where(q_num_opts > 2, torch.full_like(q_num_opts, tau_safe, dtype=torch.float32), 1.0)
            if tau_gt2_only
            else torch.full_like(q_num_opts, tau_safe, dtype=torch.float32)
        )
        tau_col = tau_vec.unsqueeze(-1)
        extra_rps = torch.zeros_like(per_q_gold)
        a = float(alpha_kd)

        if mode == "blend_50_50":
            # Exact Amber/Crivo mixture CE((1-a)*y + a*p_T, p_S) when tau==1; tau^2-scaled KL mix when tau>1
            y_g = gold_targets.float() * opt_mask.float()
            p_t_clean = p_t * opt_mask.float()
            log_p_s_tau = F.log_softmax(z_s_masked / tau_col, dim=-1)
            log_p_t_tau = F.log_softmax(torch.log(p_t_clean.clamp_min(1e-12)).masked_fill(~opt_mask, -1e9) / tau_col, dim=-1)
            kl_tau = (tau_vec ** 2) * stable_forward_kl_from_log_probs(log_p_t_tau, log_p_s_tau, opt_mask)

            log_p_s = F.log_softmax(z_s_masked, dim=-1)
            target_mix = ((1.0 - a) * y_g + a * p_t_clean) * opt_mask.float()
            ce_mix = -torch.where(opt_mask, target_mix * log_p_s, torch.zeros_like(target_mix)).sum(dim=-1)
            p_s = log_p_s.exp()
            brier_g = ((p_s - y_g).pow(2) * opt_mask.float()).sum(dim=-1)
            rps_g = exact_differentiable_rps(p_s, y_g, q_num_opts)
            non_score_ce = torch.where(tau_vec > 1.0 + 1e-5, (1.0 - a) * (-torch.where(opt_mask, y_g * log_p_s, torch.zeros_like(y_g)).sum(dim=-1)) + a * kl_tau, ce_mix)
            per_q_blend = torch.where(
                q_types == TYPE_SCORE,
                non_score_ce + float(w_rps) * rps_g,
                non_score_ce + float(w_brier) * brier_g,
            )
            per_q = torch.where(has_t, per_q_blend, per_q_gold)
            loss = per_q.sum() if reduction == "sum" else per_q.mean()
            return loss, {
                "kd_loss": float(kl_tau[has_t].detach().mean().item()),
                "gold_loss": float(per_q_gold.detach().mean().item()),
                **t_stats,
            }

        if mode == "switch_dual_t":
            z_src = z_t.masked_fill(~opt_mask, -1e9)
            log_p_t_tau = F.log_softmax(z_src / tau_col, dim=-1)
            p_t_tau = log_p_t_tau.exp() * opt_mask.float()
            log_p_s_tau = F.log_softmax(z_s_masked / tau_col, dim=-1)
            kl_tau = (tau_vec ** 2) * torch.where(
                opt_mask, p_t_tau * (log_p_t_tau - log_p_s_tau), torch.zeros_like(p_t_tau)
            ).sum(dim=-1)

            log_p_t_1 = F.log_softmax(z_src, dim=-1)
            p_t_1 = log_p_t_1.exp() * opt_mask.float()
            log_p_s_1 = F.log_softmax(z_s_masked, dim=-1)
            kl_t1 = torch.where(
                opt_mask, p_t_1 * (log_p_t_1 - log_p_s_1), torch.zeros_like(p_t_1)
            ).sum(dim=-1)

            kd_per_q = 0.74 * kl_tau + 0.26 * kl_t1
            h_t = -torch.where(opt_mask, p_t_1 * log_p_t_1, torch.zeros_like(p_t_1)).sum(dim=-1)
            log_k = torch.log(q_num_opts.float().clamp_min(2.0))
            h_norm = (h_t / log_k).clamp(0.0, 1.0)
            y_g = gold_targets.float() * opt_mask.float()
            t_agree = (z_src.argmax(dim=-1) == y_g.masked_fill(~opt_mask, -1.0).argmax(dim=-1))
            alpha_hi = float(alpha_kd)
            alpha_lo = min(0.60, alpha_hi)
            frac = ((h_norm - 0.45) / 0.45).clamp(0.0, 1.0)
            alpha_q = alpha_hi - frac * (alpha_hi - alpha_lo)
            alpha_q = torch.where(t_agree, alpha_q, torch.full_like(alpha_q, alpha_lo))

            blended = alpha_q * kd_per_q + (1.0 - alpha_q) * per_q_gold + extra_rps
            per_q = torch.where(has_t, blended, per_q_gold)
            loss = per_q.sum() if reduction == "sum" else per_q.mean()
            return loss, {
                "kd_loss": float(kd_per_q[has_t].detach().mean().item()),
                "gold_loss": float(per_q_gold.detach().mean().item()),
                "alpha_q_mean": float(alpha_q[has_t].detach().mean().item()),
                **t_stats,
            }

        if mode in ("temp_kl", "wclip_kd"):
            z_src = (
                torch.log(p_t.clamp_min(1e-12)).masked_fill(~opt_mask, -1e9)
                if mode == "wclip_kd"
                else z_t.masked_fill(~opt_mask, -1e9)
            )
            log_p_t_tau = F.log_softmax(z_src / tau_col, dim=-1)
            log_p_s_tau = F.log_softmax(z_s_masked / tau_col, dim=-1)
            fwd_kl = stable_forward_kl_from_log_probs(log_p_t_tau, log_p_s_tau, opt_mask)
            kd_per_q = (tau_vec ** 2) * fwd_kl
            if mode == "wclip_kd" and float(w_rps) > 0.0:
                p_s = F.softmax(z_s_masked, dim=-1)
                rps_t = exact_differentiable_rps(p_s, p_t, q_num_opts)
                extra_rps = torch.where(q_types == TYPE_SCORE, float(w_rps) * rps_t, extra_rps)
        else:
            m_f = opt_mask.float()
            k_cnt = m_f.sum(dim=-1, keepdim=True).clamp_min(1.0)
            z_t_zero = torch.where(opt_mask, z_t, torch.zeros_like(z_t))
            z_s_zero = torch.where(opt_mask, z_s_raw, torch.zeros_like(z_s_raw))
            mu_s = z_s_zero.sum(dim=-1, keepdim=True) / k_cnt
            mu_t = z_t_zero.sum(dim=-1, keepdim=True) / k_cnt
            cs = (z_s_zero - mu_s) * m_f
            ct = (z_t_zero - mu_t) * m_f
            if mode == "zscore_logit_mse":
                vs = (cs.pow(2) * m_f).sum(dim=-1, keepdim=True) / k_cnt
                vt = (ct.pow(2) * m_f).sum(dim=-1, keepdim=True) / k_cnt
                cs = cs / torch.sqrt(vs + 1e-6)
                ct = ct / torch.sqrt(vt + 1e-6)
            kd_per_q = ((cs - ct).pow(2) * m_f).sum(dim=-1) / k_cnt.squeeze(-1)

        a = float(alpha_kd)
        blended = a * kd_per_q + (1.0 - a) * per_q_gold + extra_rps
        per_q = torch.where(has_t, blended, per_q_gold)
        loss = per_q.sum() if reduction == "sum" else per_q.mean()
        return loss, {
            "kd_loss": float(kd_per_q[has_t].detach().mean().item()),
            "gold_loss": float(per_q_gold.detach().mean().item()),
            **t_stats,
        }


    def within_triplet_margin_loss(
        student_logits: torch.Tensor,          # [Q, max_opts]
        gold_targets: torch.Tensor,            # [Q, max_opts]
        opt_mask: torch.Tensor,                # [Q, max_opts] bool
        group_ids: torch.Tensor,               # [Q] long (-1 = ungrouped)
        *,
        teacher_logits: torch.Tensor | None = None,
        has_teacher_logits: torch.Tensor | None = None,
        teacher_probs: torch.Tensor | None = None,
        has_teacher_probs: torch.Tensor | None = None,
        margin: float = 2.0,
        w_gold_margin: float = 1.0,
        w_teacher_margin: float = 0.0,
        tau: float = 2.0,
        use_wclip: bool = False,
        wclip_eta: float = 0.50,
        wclip_margin: float = 0.70,
        reduction: str = "sum",
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """Direct contrastive margin + teacher-shift matching across minimal-pair siblings sharing a `group_id`."""
        Q = student_logits.size(0)
        device = student_logits.device
        if Q < 2:
            return student_logits.sum() * 0.0, {
                "triplet_pairs_active": 0.0,
                "mean_student_delta": 0.0,
                "mean_teacher_delta": 0.0,
                "gold_margin_loss": 0.0,
                "teacher_margin_loss": 0.0,
            }

        grp = group_ids.long().to(device)
        is_grp = grp >= 0
        y_g = gold_targets.float().to(device)
        y_pos = torch.where(y_g > 1e-12, y_g, torch.ones_like(y_g))
        h_gold = -torch.where(y_g > 1e-12, y_g * torch.log(y_pos), torch.zeros_like(y_g)).sum(dim=-1)
        is_hard = h_gold <= 1e-3
        gold_idx = y_g.masked_fill(~opt_mask, -1.0).argmax(dim=-1)
        k_valid = opt_mask.sum(dim=-1)

        triu = torch.triu(torch.ones((Q, Q), dtype=torch.bool, device=device), diagonal=1)
        same_grp = (grp[:, None] == grp[None, :]) & is_grp[:, None] & is_grp[None, :]
        same_k = (k_valid[:, None] == k_valid[None, :]) & (k_valid[:, None] >= 2)
        diff_gold = (gold_idx[:, None] != gold_idx[None, :]) & is_hard[:, None] & is_hard[None, :]
        ii, jj = torch.nonzero(triu & same_grp & same_k & diff_gold, as_tuple=True)

        if ii.numel() == 0:
            return student_logits.sum() * 0.0, {
                "triplet_pairs_active": 0.0,
                "mean_student_delta": 0.0,
                "mean_teacher_delta": 0.0,
                "gold_margin_loss": 0.0,
                "teacher_margin_loss": 0.0,
            }

        a = gold_idx[ii]
        b = gold_idx[jj]
        z_s = student_logits.float()
        delta_s = (z_s[ii, a] - z_s[ii, b]) - (z_s[jj, a] - z_s[jj, b])
        gold_vec = F.softplus(float(margin) - delta_s) * float(w_gold_margin)

        t_vec = torch.zeros_like(gold_vec)
        mean_t_delta = 0.0
        if float(w_teacher_margin) > 0.0 and (teacher_logits is not None or teacher_probs is not None):
            z_t, _, has_t, _ = _resolve_teacher_logits_and_probs(
                opt_mask=opt_mask,
                gold_targets=y_g,
                teacher_probs=teacher_probs,
                has_teacher_probs=has_teacher_probs,
                teacher_logits=teacher_logits,
                has_teacher_logits=has_teacher_logits,
                use_wclip=use_wclip,
                wclip_eta=wclip_eta,
                wclip_margin=wclip_margin,
            )
            pair_has_t = has_t[ii] & has_t[jj]
            if bool(pair_has_t.any().item()):
                delta_t = (z_t[ii, a] - z_t[ii, b]) - (z_t[jj, a] - z_t[jj, b])
                if use_wclip:
                    delta_t = delta_t.clamp_min(0.0)
                tau_safe = max(float(tau), 1e-4)
                raw_t = (
                    F.smooth_l1_loss(delta_s / tau_safe, delta_t.detach() / tau_safe, reduction="none")
                    * tau_safe
                    * float(w_teacher_margin)
                )
                t_vec = torch.where(pair_has_t, raw_t, t_vec)
                mean_t_delta = float(delta_t[pair_has_t].detach().mean().item())

        total_vec = gold_vec + t_vec
        loss = total_vec.sum() if reduction == "sum" else total_vec.mean()
        return loss, {
            "triplet_pairs_active": float(ii.numel()),
            "mean_student_delta": float(delta_s.detach().mean().item()),
            "mean_teacher_delta": mean_t_delta,
            "gold_margin_loss": float(gold_vec.detach().mean().item()),
            "teacher_margin_loss": float(t_vec.detach().mean().item()),
        }


    def perm_consistency_kl_loss(
        logits: torch.Tensor,         # [Q, max_opts]
        q_num_opts: torch.Tensor,     # [Q]
        perm_pair_ids: torch.Tensor,  # [Q] (-1 = unpaired)
        perm_orig_idx: torch.Tensor,  # [Q, max_opts]
        *,
        tau: float = 1.0,
    ) -> tuple[torch.Tensor, int]:
        """Symmetric stop-grad KL divergence across permuted option orderings sharing `perm_pair_ids`."""
        device = logits.device
        pids = perm_pair_ids.long().to(device)
        qnum = q_num_opts.long().to(device)
        orig = perm_orig_idx.long().to(device)
        tau_safe = max(float(tau), 1e-4)

        buckets: dict[int, list[int]] = {}
        for idx, pid in enumerate(pids.tolist()):
            if pid >= 0:
                buckets.setdefault(int(pid), []).append(idx)

        losses: list[torch.Tensor] = []
        for idxs in buckets.values():
            if len(idxs) < 2:
                continue
            r1, r2 = idxs[0], idxs[1]
            k1 = int(qnum[r1].item())
            k2 = int(qnum[r2].item())
            if k1 < 2 or k1 != k2:
                continue
            c1 = torch.zeros(k1, dtype=torch.float32, device=device).scatter(0, orig[r1, :k1], logits[r1, :k1].float())
            c2 = torch.zeros(k1, dtype=torch.float32, device=device).scatter(0, orig[r2, :k1], logits[r2, :k1].float())
            log_p1 = F.log_softmax(c1 / tau_safe, dim=-1)
            log_p2 = F.log_softmax(c2 / tau_safe, dim=-1)
            p1 = log_p1.exp()
            p2 = log_p2.exp()
            pair_loss = 0.5 * (
                (p1.detach() * (log_p1.detach() - log_p2)).sum()
                + (p2.detach() * (log_p2.detach() - log_p1)).sum()
            ) * (tau_safe * tau_safe)
            losses.append(pair_loss)

        if not losses:
            return logits.sum() * 0.0, 0
        return torch.stack(losses).sum(), len(losses)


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
            is_head = (
                name.startswith("head.")
                or ".head." in name
                or name.startswith("aux_head.")
                or ".aux_head." in name
                or name.endswith(("mask_gate", "mask_bias"))
            )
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
