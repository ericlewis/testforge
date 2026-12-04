"""Phase 5C same-family Super-Teacher KD (Herb-380M -> Herb-150M).

Implements three-level distillation with zero inference overhead in Herb-150M:
  1. Calibrated dual-temperature menu-logit KL with optional gold-gating.
  2. Multi-layer hidden-state cosine + smooth-L1 alignment via a training-only
     ``LayerHiddenProjector`` (768 -> 1024, discarded at export).
  3. ``SetAttentionBlock`` pairwise option-relation similarity alignment.
"""

from __future__ import annotations

from typing import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F


class LayerHiddenProjector(nn.Module):
    """Training-only linear projectors mapping student taps (768) -> teacher dim (1024).

    Discarded at export so Herb-150M incurs zero inference overhead.
    """

    def __init__(
        self,
        num_taps: int = 6,
        student_dim: int = 768,
        teacher_dim: int = 1024,
    ) -> None:
        super().__init__()
        self.num_taps = int(num_taps)
        self.student_dim = int(student_dim)
        self.teacher_dim = int(teacher_dim)
        self.projectors = nn.ModuleList(
            [nn.Linear(self.student_dim, self.teacher_dim, bias=False) for _ in range(self.num_taps)]
        )

    def forward(self, student_taps: Sequence[torch.Tensor]) -> list[torch.Tensor]:
        if len(student_taps) != len(self.projectors):
            raise ValueError(
                f"Expected {len(self.projectors)} student taps, got {len(student_taps)}"
            )
        return [proj(tap.float()) for proj, tap in zip(self.projectors, student_taps)]


class SameFamilySuperTeacherKD(nn.Module):
    """Three-level same-family knowledge distillation from Herb-380M to Herb-150M."""

    def __init__(
        self,
        num_taps: int = 6,
        student_dim: int = 768,
        teacher_dim: int = 1024,
    ) -> None:
        super().__init__()
        self.hidden_projector = LayerHiddenProjector(
            num_taps=num_taps,
            student_dim=student_dim,
            teacher_dim=teacher_dim,
        )

    def _compute_logit_loss(
        self,
        student_logits: torch.Tensor,
        teacher_logits: torch.Tensor,
        *,
        gold_idx: torch.Tensor | None,
        gold_probs: torch.Tensor | None = None,
        opt_mask: torch.Tensor | None,
        tau: float,
    ) -> tuple[torch.Tensor, float]:
        s_f = student_logits.float()
        t_f = teacher_logits.detach().float()
        if opt_mask is not None:
            s_f = s_f.masked_fill(~opt_mask, -1e9)
            t_f = t_f.masked_fill(~opt_mask, -1e9)

        log_p_s = F.log_softmax(s_f / tau, dim=-1)
        p_t = F.softmax(t_f / tau, dim=-1)
        kl_per_row = F.kl_div(log_p_s, p_t, reduction="none").sum(dim=-1) * (tau**2)

        effective_gold_idx = gold_idx
        g_probs_norm: torch.Tensor | None = None
        has_soft_row: torch.Tensor | None = None
        if gold_probs is not None:
            g_p = gold_probs.detach().float()
            if opt_mask is not None:
                g_p = g_p.masked_fill(~opt_mask, 0.0)
            g_sum = g_p.sum(dim=-1, keepdim=True)
            has_soft_row = g_sum.squeeze(-1) > 0.0
            g_probs_norm = g_p / g_sum.clamp_min(1e-9)
            if effective_gold_idx is None:
                effective_gold_idx = torch.where(
                    has_soft_row,
                    g_probs_norm.argmax(dim=-1),
                    torch.full((s_f.shape[0],), -1, dtype=torch.long, device=s_f.device),
                )

        if effective_gold_idx is None:
            return kl_per_row.mean(), 1.0

        valid_gold = (effective_gold_idx >= 0) & (effective_gold_idx < s_f.shape[-1])
        if not valid_gold.any():
            return kl_per_row.mean(), 1.0

        teacher_pred = t_f.argmax(dim=-1)
        agree = valid_gold & (teacher_pred == effective_gold_idx)
        agree_rate = float(agree[valid_gold].float().mean().item())

        safe_gold = effective_gold_idx.clamp(min=0, max=s_f.shape[-1] - 1)
        ce_gold = F.cross_entropy(s_f, safe_gold, reduction="none")
        if g_probs_norm is not None and has_soft_row is not None:
            soft_ce = -(g_probs_norm * F.log_softmax(s_f, dim=-1)).sum(dim=-1)
            gold_loss = torch.where(has_soft_row, soft_ce, ce_gold)
        else:
            gold_loss = ce_gold

        use_teacher = (~valid_gold) | agree
        per_row = torch.where(use_teacher, kl_per_row, gold_loss)
        return per_row.mean(), agree_rate

    def _compute_hidden_loss(
        self,
        student_taps: Sequence[torch.Tensor],
        teacher_taps: Sequence[torch.Tensor],
    ) -> torch.Tensor:
        if len(student_taps) != len(teacher_taps):
            raise ValueError(
                f"Mismatched tap count: student={len(student_taps)} vs teacher={len(teacher_taps)}"
            )
        projected = self.hidden_projector(student_taps)
        losses: list[torch.Tensor] = []
        for s_proj, t_tap in zip(projected, teacher_taps):
            tgt = t_tap.detach().float()
            cos_loss = (1.0 - F.cosine_similarity(s_proj, tgt, dim=-1)).mean()
            l1_loss = F.smooth_l1_loss(s_proj, tgt)
            losses.append(0.5 * cos_loss + 0.5 * l1_loss)
        return torch.stack(losses).mean()

    def _compute_relation_loss(
        self,
        student_opt_vecs: torch.Tensor,
        teacher_opt_vecs: torch.Tensor,
        *,
        opt_mask: torch.Tensor | None,
    ) -> torch.Tensor:
        o_s = F.normalize(student_opt_vecs.float(), p=2, dim=-1, eps=1e-6)
        o_t = F.normalize(teacher_opt_vecs.detach().float(), p=2, dim=-1, eps=1e-6)
        sim_s = torch.matmul(o_s, o_s.transpose(-2, -1))
        sim_t = torch.matmul(o_t, o_t.transpose(-2, -1))
        sq_diff = (sim_s - sim_t).pow(2)

        if opt_mask is None:
            return sq_diff.mean()

        pair_mask = (opt_mask.unsqueeze(-1) & opt_mask.unsqueeze(-2)).float()
        denom = pair_mask.sum().clamp_min(1.0)
        return (sq_diff * pair_mask).sum() / denom

    def compute_super_teacher_kd_loss(
        self,
        student_logits: torch.Tensor,
        teacher_logits: torch.Tensor,
        *,
        gold_idx: torch.Tensor | None = None,
        gold_probs: torch.Tensor | None = None,
        student_taps: Sequence[torch.Tensor] | None = None,
        teacher_taps: Sequence[torch.Tensor] | None = None,
        student_opt_vecs: torch.Tensor | None = None,
        teacher_opt_vecs: torch.Tensor | None = None,
        opt_mask: torch.Tensor | None = None,
        tau: float = 1.8,
        alpha_logit: float = 0.70,
        alpha_hid: float = 0.15,
        alpha_rel: float = 0.15,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """Computes 3-level super-teacher KD loss and component metrics."""
        loss_logit, agree_rate = self._compute_logit_loss(
            student_logits,
            teacher_logits,
            gold_idx=gold_idx,
            gold_probs=gold_probs,
            opt_mask=opt_mask,
            tau=float(tau),
        )
        total = float(alpha_logit) * loss_logit

        loss_hid_val = 0.0
        if student_taps is not None and teacher_taps is not None:
            loss_hid = self._compute_hidden_loss(student_taps, teacher_taps)
            total = total + float(alpha_hid) * loss_hid
            loss_hid_val = float(loss_hid.item())

        loss_rel_val = 0.0
        if student_opt_vecs is not None and teacher_opt_vecs is not None:
            loss_rel = self._compute_relation_loss(
                student_opt_vecs,
                teacher_opt_vecs,
                opt_mask=opt_mask,
            )
            total = total + float(alpha_rel) * loss_rel
            loss_rel_val = float(loss_rel.item())

        metrics: dict[str, float] = {
            "total": float(total.item()),
            "logit": float(loss_logit.item()),
            "hidden": loss_hid_val,
            "relation": loss_rel_val,
            "teacher_agree_rate": agree_rate,
        }
        return total, metrics

    def forward(
        self,
        student_logits: torch.Tensor,
        teacher_logits: torch.Tensor,
        **kwargs,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        return self.compute_super_teacher_kd_loss(student_logits, teacher_logits, **kwargs)
