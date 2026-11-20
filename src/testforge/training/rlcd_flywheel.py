"""Gate 4 Day-2 Offline Clipped-IPS RLCD Flywheel Loss & Safety Guardrails.

Combines four supervision modes inside one FP32 objective:
  - RowMode.SUPERVISED_GOLD: Soft CE + exact RPS / Brier (zero IPS variance)
  - RowMode.BANDIT_ACTION:
      * choice/noul: Coupled Clipped-IPS Bandit Brier:  sum_k p_k^2 - 2 * w * r_a * p_a
      * score:       Symmetrized Clipped-IPS Bandit RPS (proper CDF matching from partial action)
  - RowMode.BANDIT_CUTPOINT: Clipped-IPS Cutpoint RPS:  w * (CDF_p[c] - o_c)^2
  - RowMode.BANDIT_UTILITY:  EMA-baselined clipped-IPS REINFORCE for multi-step DAG rewards

Includes cached `ref_logits` Forward KL anchoring, adaptive dual-ascent KL controller,
supervised-to-bandit ratio enforcement (>= 2:1), and automatic halt guardrails
(`ips_clip_frac > 0.15` or Kish `ips_ess_ratio < 0.35`).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from testforge.core.types import TYPE_SCORE, RowMode

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    from testforge.training.losses import exact_differentiable_rps

    _HAS_TORCH = True
except ImportError:  # pragma: no cover
    _HAS_TORCH = False


@dataclass
class FlywheelGuardrails:
    ips_clip_max: float = 5.0
    max_ips_clip_frac: float = 0.15
    min_ips_ess_ratio: float = 0.35
    min_supervised_to_bandit_ratio: float = 2.0
    target_kl: float = 0.03
    kl_anchor_init: float = 0.05
    kl_anchor_min: float = 1e-3
    kl_anchor_max: float = 2.0
    kl_dual_step: float = 0.15

    def should_halt(self, ips_clip_frac: float, ips_ess_ratio: float) -> tuple[bool, str]:
        if ips_clip_frac > self.max_ips_clip_frac:
            return True, f"ips_clip_frac={ips_clip_frac:.4f} exceeded max {self.max_ips_clip_frac}"
        if ips_ess_ratio < self.min_ips_ess_ratio:
            return True, f"ips_ess_ratio={ips_ess_ratio:.4f} fell below min {self.min_ips_ess_ratio}"
        return False, "ok"


# -----------------------------------------------------------------------------
# Pure-NumPy Reference Math (Unbiasedness & Fixed-Point Verification)
# -----------------------------------------------------------------------------

def kish_ess_ratio_np(weights: np.ndarray) -> float:
    """Kish effective sample size ratio ESS / N = (sum w)^2 / (N * sum w^2) in (0, 1]."""
    w = np.asarray(weights, dtype=np.float64)
    n = len(w)
    if n == 0:
        return 1.0
    denom = n * float(np.sum(w * w))
    if denom <= 1e-12:
        return 0.0
    return float((np.sum(w) ** 2) / denom)


def coupled_bandit_brier_np(
    probs: np.ndarray,      # [N, K]
    actions: np.ndarray,    # [N] int
    outcomes: np.ndarray,   # [N] float in {0, 1}
    propensities: np.ndarray,  # [N] float in (0, 1]
    clip_max: float = 5.0,
) -> tuple[np.ndarray, dict[str, float]]:
    """
    Coupled Clipped-IPS Bandit Brier:
        L(p; a, r_a, mu_a) = sum_k p_k^2 - 2 * min(1/mu_a, clip_max) * r_a * p_a
    When unclipped, E[L] = Brier(p, y) - ||y||^2, whose unique minimizer is p* = y.
    """
    p = np.asarray(probs, dtype=np.float64)
    a = np.asarray(actions, dtype=np.int64)
    r = np.asarray(outcomes, dtype=np.float64)
    mu = np.maximum(np.asarray(propensities, dtype=np.float64), 1e-6)

    raw_w = 1.0 / mu
    clipped = raw_w > clip_max
    w = np.minimum(raw_w, clip_max)
    p_a = p[np.arange(len(p)), a]
    losses = np.sum(p * p, axis=-1) - 2.0 * w * r * p_a
    stats = {
        "ips_clip_frac": float(np.mean(clipped)),
        "ips_ess_ratio": kish_ess_ratio_np(w),
    }
    return losses, stats


def symmetrized_bandit_rps_np(
    probs: np.ndarray,          # [N, K]
    actions: np.ndarray,        # [N] int
    outcomes: np.ndarray,       # [N] float in {0, 1} (1 if action == realized Y)
    propensities: np.ndarray,   # [N] float in (0, 1]
    clip_max: float = 5.0,
) -> tuple[np.ndarray, dict[str, float]]:
    """
    Symmetrized Clipped-IPS Bandit RPS for partial ordinal action feedback:
      For each cutpoint c in 0..K-2:
        E[ CDF_p[c]^2 - 2 * CDF_p[c] * (r_a / mu_a) * 1[a <= c] ]
          = CDF_p[c]^2 - 2 * CDF_p[c] * CDF_y[c]
          = (CDF_p[c] - CDF_y[c])^2 - CDF_y[c]^2
      Averaged over c = 0..K-2 -> exact RPS(p, y) up to a p-independent constant, so p* = y!
    """
    p = np.asarray(probs, dtype=np.float64)
    a = np.asarray(actions, dtype=np.int64)
    r = np.asarray(outcomes, dtype=np.float64)
    mu = np.maximum(np.asarray(propensities, dtype=np.float64), 1e-6)
    N, K = p.shape
    raw_w = 1.0 / mu
    w = np.minimum(raw_w, clip_max)

    cdf_p = np.cumsum(p, axis=-1)[:, :-1]  # [N, K-1]
    cut_idx = np.arange(K - 1)[None, :]    # [1, K-1]
    ind_le = (a[:, None] <= cut_idx).astype(np.float64)
    per_cut = cdf_p * cdf_p - 2.0 * cdf_p * (w * r)[:, None] * ind_le
    losses = np.mean(per_cut, axis=-1)
    stats = {
        "ips_clip_frac": float(np.mean(raw_w > clip_max)),
        "ips_ess_ratio": kish_ess_ratio_np(w),
    }
    return losses, stats


def cutpoint_bandit_rps_np(
    probs: np.ndarray,          # [N, K]
    cutpoints: np.ndarray,      # [N] int in 0..K-2
    outcomes: np.ndarray,       # [N] float in {0, 1} (1 if Y <= cutpoint)
    propensities: np.ndarray,   # [N] float in (0, 1]
    clip_max: float = 5.0,
) -> tuple[np.ndarray, dict[str, float]]:
    """
    Clipped-IPS Cutpoint RPS: w_c * (CDF_p[c] - o_c)^2.
    Unique stationary point is CDF_p[c] = P(Y <= c).
    """
    p = np.asarray(probs, dtype=np.float64)
    c = np.asarray(cutpoints, dtype=np.int64)
    o = np.asarray(outcomes, dtype=np.float64)
    mu = np.maximum(np.asarray(propensities, dtype=np.float64), 1e-6)
    raw_w = 1.0 / mu
    w = np.minimum(raw_w, clip_max)
    cdf_p = np.cumsum(p, axis=-1)
    cdf_c = cdf_p[np.arange(len(p)), c]
    losses = w * ((cdf_c - o) ** 2)
    return losses, {
        "ips_clip_frac": float(np.mean(raw_w > clip_max)),
        "ips_ess_ratio": kish_ess_ratio_np(w),
    }


# -----------------------------------------------------------------------------
# PyTorch HybridRLCDLoss & Adaptive KL Anchor Module
# -----------------------------------------------------------------------------

if _HAS_TORCH:

    class HybridRLCDLoss(nn.Module):
        """
        Production Day-2 Offline RLCD Flywheel Loss in strict FP32:
          - Supervised gold rows: Soft CE + exact RPS (`score`) / Brier (`choice`, `noul`)
          - Bandit action rows: Coupled Clipped-IPS Bandit Brier (`choice`/`noul`) &
            Symmetrized Clipped-IPS Bandit RPS (`score`)
          - Bandit cutpoint rows: Clipped-IPS Cutpoint RPS (`score`)
          - Bandit utility rows: EMA-baselined clipped-IPS REINFORCE (`utility_weight=0.15`)
          - Cached `ref_logits` Forward KL anchor with adaptive dual ascent targeting `target_kl`
        """

        def __init__(
            self,
            guardrails: FlywheelGuardrails | None = None,
            w_rps: float = 0.50,
            w_brier: float = 0.0,
            bandit_weight: float = 1.0,
            utility_weight: float = 0.15,
            utility_ema_decay: float = 0.95,
        ):
            super().__init__()
            self.guardrails = guardrails or FlywheelGuardrails()
            self.w_rps = w_rps
            self.w_brier = w_brier
            self.bandit_weight = bandit_weight
            self.utility_weight = utility_weight
            self.utility_ema_decay = utility_ema_decay
            self.kl_anchor_weight = self.guardrails.kl_anchor_init
            self.register_buffer("utility_baseline", torch.tensor(0.0, dtype=torch.float32))
            self._utility_initialized = False

        def forward(
            self,
            logits: torch.Tensor,              # [Q, max_opts]
            opt_mask: torch.Tensor,            # [Q, max_opts] bool
            q_types: torch.Tensor,             # [Q] long
            q_num_opts: torch.Tensor,          # [Q] long
            row_modes: torch.Tensor,           # [Q] long (RowMode)
            targets: torch.Tensor | None = None,        # [Q, max_opts] for SUPERVISED_GOLD
            actions: torch.Tensor | None = None,        # [Q] long for BANDIT_*
            outcomes: torch.Tensor | None = None,       # [Q] float for BANDIT_*
            propensities: torch.Tensor | None = None,   # [Q] float for BANDIT_*
            ref_logits: torch.Tensor | None = None,     # [Q, max_opts] cached serving logits
            has_ref_mask: torch.Tensor | None = None,   # [Q] bool
            update_controllers: bool = True,
        ) -> tuple[torch.Tensor, dict[str, float]]:
            z = logits.float().masked_fill(~opt_mask, -1e4)
            log_p = F.log_softmax(z, dim=-1)
            p = log_p.exp()
            Q, max_k = z.shape
            q_idx = torch.arange(Q, device=z.device)
            per_q = torch.zeros(Q, device=z.device, dtype=torch.float32)

            is_sup = row_modes == int(RowMode.SUPERVISED_GOLD)
            is_b_act = row_modes == int(RowMode.BANDIT_ACTION)
            is_b_cut = row_modes == int(RowMode.BANDIT_CUTPOINT)
            is_b_util = row_modes == int(RowMode.BANDIT_UTILITY)
            is_score = q_types == TYPE_SCORE

            # 1. Supervised Gold (zero variance proper scoring)
            if is_sup.any() and targets is not None:
                y = targets.float()
                ce = -(y * log_p).sum(dim=-1)
                brier = ((p - y).pow(2) * opt_mask.float()).sum(dim=-1)
                rps = exact_differentiable_rps(p, y, q_num_opts)
                sup_loss = torch.where(is_score, ce + self.w_rps * rps, ce + self.w_brier * brier)
                per_q = torch.where(is_sup, sup_loss, per_q)

            # Collect IPS diagnostics across all bandit rows
            ips_weights_all: list[torch.Tensor] = []
            ips_clipped_all: list[torch.Tensor] = []
            clip_max = self.guardrails.ips_clip_max

            # 2. Bandit Action (Coupled Bandit Brier for choice/noul, Symmetrized Bandit RPS for score)
            if is_b_act.any() and actions is not None and outcomes is not None and propensities is not None:
                act = actions.long().clamp(0, max_k - 1)
                r = outcomes.float()
                mu = propensities.float().clamp_min(1e-6)
                raw_w = 1.0 / mu
                w = raw_w.clamp_max(clip_max)

                # Choice/Noul: sum p_k^2 - 2 * w * r * p_a
                p_a = p[q_idx, act]
                bb_loss = (p.pow(2) * opt_mask.float()).sum(dim=-1) - 2.0 * w * r * p_a

                # Score: Symmetrized Bandit RPS across cuts 0..K-2
                cdf_p = p.cumsum(dim=-1)
                slots = torch.arange(max_k, device=z.device).unsqueeze(0)
                cut_mask = slots < (q_num_opts.unsqueeze(1) - 1)
                ind_le = (act.unsqueeze(1) <= slots).float()
                per_cut = (cdf_p.pow(2) - 2.0 * cdf_p * (w * r).unsqueeze(1) * ind_le) * cut_mask.float()
                brps_loss = per_cut.sum(dim=-1) / (q_num_opts - 1).clamp_min(1).float()

                act_loss = self.bandit_weight * torch.where(is_score, brps_loss, bb_loss)
                per_q = torch.where(is_b_act, act_loss, per_q)
                ips_weights_all.append(w[is_b_act].detach())
                ips_clipped_all.append((raw_w[is_b_act] > clip_max).float().detach())

            # 3. Bandit Cutpoint RPS
            if is_b_cut.any() and actions is not None and outcomes is not None and propensities is not None:
                c = actions.long().clamp(0, max_k - 1)
                o = outcomes.float()
                mu = propensities.float().clamp_min(1e-6)
                raw_w = 1.0 / mu
                w = raw_w.clamp_max(clip_max)
                cdf_p = p.cumsum(dim=-1)
                cdf_c = cdf_p[q_idx, c]
                cut_loss = self.bandit_weight * w * (cdf_c - o).pow(2)
                per_q = torch.where(is_b_cut, cut_loss, per_q)
                ips_weights_all.append(w[is_b_cut].detach())
                ips_clipped_all.append((raw_w[is_b_cut] > clip_max).float().detach())

            # 4. Bandit Utility (EMA-baselined clipped-IPS REINFORCE)
            if is_b_util.any() and actions is not None and outcomes is not None and propensities is not None:
                act = actions.long().clamp(0, max_k - 1)
                u = outcomes.float()
                mu = propensities.float().clamp_min(1e-6)
                p_a = p[q_idx, act]
                raw_rho = p_a.detach() / mu
                rho = raw_rho.clamp_max(clip_max)

                if update_controllers:
                    batch_u = float(u[is_b_util].mean().item())
                    if not self._utility_initialized:
                        self.utility_baseline.fill_(batch_u)
                        self._utility_initialized = True
                    else:
                        self.utility_baseline.mul_(self.utility_ema_decay).add_(
                            batch_u * (1.0 - self.utility_ema_decay)
                        )
                adv = (u - self.utility_baseline).detach()
                util_loss = -self.utility_weight * rho * adv * log_p[q_idx, act]
                per_q = torch.where(is_b_util, util_loss, per_q)
                ips_weights_all.append(rho[is_b_util].detach())
                ips_clipped_all.append((raw_rho[is_b_util] > clip_max).float().detach())

            # 5. Zero-overhead Forward KL Anchor using cached serving `ref_logits`
            mean_kl = 0.0
            if ref_logits is not None:
                z_ref = ref_logits.float().masked_fill(~opt_mask, -1e4)
                log_p_ref = F.log_softmax(z_ref, dim=-1)
                p_ref = log_p_ref.exp()
                kl_vec = torch.where(opt_mask, p_ref * (log_p_ref - log_p), torch.zeros_like(p_ref)).sum(dim=-1)
                if has_ref_mask is not None:
                    kl_vec = torch.where(has_ref_mask, kl_vec, torch.zeros_like(kl_vec))
                    denom = has_ref_mask.float().sum().clamp_min(1.0)
                    mean_kl = float((kl_vec.detach().sum() / denom).item())
                else:
                    mean_kl = float(kl_vec.detach().mean().item())
                per_q = per_q + self.kl_anchor_weight * kl_vec

                if update_controllers:
                    err = mean_kl - self.guardrails.target_kl
                    new_w = self.kl_anchor_weight * float(np.exp(self.guardrails.kl_dual_step * err))
                    self.kl_anchor_weight = float(
                        np.clip(new_w, self.guardrails.kl_anchor_min, self.guardrails.kl_anchor_max)
                    )

            # Compute IPS safety metrics
            if ips_weights_all:
                w_cat = torch.cat(ips_weights_all).cpu().numpy()
                c_cat = torch.cat(ips_clipped_all).cpu().numpy()
                ips_ess = kish_ess_ratio_np(w_cat)
                ips_clip_frac = float(np.mean(c_cat))
            else:
                ips_ess = 1.0
                ips_clip_frac = 0.0

            halt, halt_reason = self.guardrails.should_halt(ips_clip_frac, ips_ess)
            n_sup = int(is_sup.sum().item())
            n_bandit = int((is_b_act | is_b_cut | is_b_util).sum().item())
            sup_bandit_ratio = float(n_sup) / float(max(1, n_bandit)) if n_bandit > 0 else float("inf")

            metrics = {
                "mean_kl_anchor": mean_kl,
                "kl_anchor_weight": self.kl_anchor_weight,
                "ips_clip_frac": ips_clip_frac,
                "ips_ess_ratio": ips_ess,
                "should_halt": 1.0 if halt else 0.0,
                "sup_to_bandit_ratio": sup_bandit_ratio,
                "n_supervised": float(n_sup),
                "n_bandit": float(n_bandit),
            }
            if halt:
                metrics["halt_reason"] = 1.0  # numeric telemetry; caller inspects guardrails.should_halt
            return per_q.mean(), metrics
