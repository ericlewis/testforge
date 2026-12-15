"""Zero-initialized gated state-cosine residual head (~295k params) for Herb encoders."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class StateCosineResidualHead(nn.Module):
    """Additive gated cosine alignment between `(q + opt)` and `state_proj(pooled_state)`.

    Computes in FP32:
        ``logits = herb_logits + gate[q_type] * cos(q_proj(q_vec) + o_proj(o_vecs), state_proj(pooled_state))``

    Zero-initialized per-question-type gates preserve incumbent `herb_logits` identically at step 0.
    """

    def __init__(
        self,
        hidden_size: int = 768,
        proj_dim: int = 128,
        num_question_types: int = 3,
        *,
        eps: float = 1e-8,
    ) -> None:
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.proj_dim = int(proj_dim)
        self.num_question_types = int(num_question_types)
        self.eps = float(eps)

        self.q_proj = nn.Linear(self.hidden_size, self.proj_dim)
        self.o_proj = nn.Linear(self.hidden_size, self.proj_dim)
        self.state_proj = nn.Linear(self.hidden_size, self.proj_dim)
        self.gate = nn.Parameter(torch.zeros(self.num_question_types, dtype=torch.float32))

    def forward(
        self,
        herb_logits: torch.Tensor,
        q_vec: torch.Tensor,
        o_vecs: torch.Tensor,
        pooled_state: torch.Tensor,
        q_type: int | torch.Tensor = 0,
    ) -> torch.Tensor:
        """Apply zero-init gated state-cosine residual to `[K]` or `[B, K]` base logits."""
        dev_type = herb_logits.device.type if herb_logits.device.type in ("cuda", "cpu", "mps") else "cpu"
        with torch.amp.autocast(device_type=dev_type, enabled=False):
            hl = herb_logits.float()
            qv = self.q_proj(q_vec.float())
            ov = self.o_proj(o_vecs.float())
            sv = self.state_proj(pooled_state.float())

            if ov.ndim == 2:
                # Single case: qv [D], ov [K, D], sv [D]
                qo = ov + qv.unsqueeze(0)
                st = sv.unsqueeze(0).expand_as(qo)
            elif ov.ndim == 3:
                # Batched: qv [B, D], ov [B, K, D], sv [B, D]
                qo = ov + qv.unsqueeze(1)
                st = sv.unsqueeze(1).expand_as(qo)
            else:
                raise ValueError(f"Expected 2D [K, H] or 3D [B, K, H] o_vecs, got shape {tuple(o_vecs.shape)}")

            cos_sim = F.cosine_similarity(qo, st, dim=-1, eps=self.eps)

            if isinstance(q_type, int):
                g = self.gate.float()[int(q_type)]
                if hl.ndim == 2:
                    g = g.view(1, 1)
            else:
                qt = q_type.to(device=hl.device, dtype=torch.long)
                g = self.gate.float()[qt]
                if hl.ndim == 2 and g.ndim == 1:
                    g = g.unsqueeze(-1)

            return hl + g * cos_sim
