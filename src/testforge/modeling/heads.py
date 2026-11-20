"""Typed Decision Readout Heads (PyTorch, FP32-safe):
  1. LayerScalarMix (memory-safe strided subset support)
  2. AttentiveSpanPool (vectorized FP32 role-query span pooling)
  3. SetAttentionBlock (1-layer permutation-equivariant option-to-option contrast)
  4. HybridSetAttentionHead (~1.8M params at width=384, score-gated rank emb, RMSNorm-gated
     hybrid cosine + linear readout with zero-WD scale & log-cardinality slope)
  5. CosineSpanHead (compact baseline / Gate 1D-a comparison head with zero-WD scale)
  6. LMHeadLogprobReadout (for large causal HF decoders >= 4B)
"""

from __future__ import annotations

import math
from typing import Sequence

from testforge.core.types import TYPE_SCORE

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    _HAS_TORCH = True
except ImportError:  # pragma: no cover
    _HAS_TORCH = False


def _require_torch() -> None:
    if not _HAS_TORCH:
        raise ImportError("PyTorch is required for testforge.modeling.heads. Install with `pip install -e '.[torch]'`.")


if _HAS_TORCH:

    class RMSNormFP32(nn.Module):
        def __init__(self, dim: int, eps: float = 1e-6):
            super().__init__()
            self.eps = eps
            self.weight = nn.Parameter(torch.ones(dim, dtype=torch.float32))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            xf = x.float()
            rms = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps)
            return xf * rms * self.weight.float()


    class LayerScalarMix(nn.Module):
        """
        Top-biased learned scalar mix across backbone layers in FP32:
            h_tilde = gamma * sum_l softmax(layer_logits)_l * RMSNorm(h^(l))
        Supports `layer_stride > 1` or explicit `layer_indices` to bound activation memory
        at 8K-32K context on 380M-7B backbones.
        """

        def __init__(
            self,
            num_layers: int,
            hidden_size: int,
            *,
            layer_stride: int = 1,
            layer_indices: Sequence[int] | None = None,
        ):
            super().__init__()
            if layer_indices is not None:
                self.selected_indices = sorted(set(int(i) for i in layer_indices))
            else:
                stride = max(1, int(layer_stride))
                idxs = list(range(stride - 1, num_layers, stride))
                if (num_layers - 1) not in idxs:
                    idxs.append(num_layers - 1)
                self.selected_indices = idxs

            n_sel = len(self.selected_indices)
            self.layer_logits = nn.Parameter(torch.linspace(-2.5, 2.5, n_sel, dtype=torch.float32))
            self.gamma = nn.Parameter(torch.ones(1, dtype=torch.float32))
            self.norms = nn.ModuleList([RMSNormFP32(hidden_size) for _ in range(n_sel)])

        def forward(self, hidden_states: Sequence[torch.Tensor]) -> torch.Tensor:
            # hidden_states can be length num_layers or num_layers + 1 (including embeddings at index 0)
            offset = 1 if len(hidden_states) == (max(self.selected_indices) + 2) else 0
            weights = F.softmax(self.layer_logits.float(), dim=0)
            acc: torch.Tensor | None = None
            for i, layer_idx in enumerate(self.selected_indices):
                normed = self.norms[i](hidden_states[layer_idx + offset])
                term = normed * weights[i]
                acc = term if acc is None else (acc + term)
            assert acc is not None
            return acc * self.gamma.float()


    class AttentiveSpanPool(nn.Module):
        """Vectorized FP32 role-query attentive pooling over arbitrary token spans."""

        def __init__(self, hidden_size: int):
            super().__init__()
            self.q_query = nn.Parameter(torch.randn(hidden_size, dtype=torch.float32) * (hidden_size ** -0.5))
            self.o_query = nn.Parameter(torch.randn(hidden_size, dtype=torch.float32) * (hidden_size ** -0.5))

        def pool_spans(
            self,
            hidden: torch.Tensor,          # [L, H] float32
            spans: Sequence[tuple[int, int]],
            role: str = "option",
        ) -> torch.Tensor:
            query = self.q_query.float() if role == "question" else self.o_query.float()
            hf = hidden.float()
            scale = 1.0 / math.sqrt(hf.size(-1))
            pooled = []
            for start, end in spans:
                if end <= start:
                    pooled.append(torch.zeros(hf.size(-1), device=hf.device, dtype=torch.float32))
                    continue
                seg = hf[start:end]  # [S, H]
                scores = torch.matmul(seg, query) * scale
                attn = F.softmax(scores, dim=0)
                pooled.append(torch.matmul(attn, seg))
            return torch.stack(pooled, dim=0) if pooled else hf.new_zeros((0, hf.size(-1)))


    class SetAttentionBlock(nn.Module):
        """
        1-layer Pre-Norm permutation-equivariant Self-Attention Block (SAB) in FP32.
        Zero positional encoding -> strictly 0.0% option-order flip rate on `choice`.
        """

        def __init__(self, width: int = 384, num_heads: int = 6, ffn_dim: int = 768, dropout: float = 0.0):
            super().__init__()
            if width % num_heads != 0:
                raise ValueError(f"width ({width}) must be divisible by num_heads ({num_heads})")
            self.width = width
            self.num_heads = num_heads
            self.head_dim = width // num_heads
            self.norm1 = RMSNormFP32(width)
            self.qkv = nn.Linear(width, 3 * width, bias=False)
            self.out_proj = nn.Linear(width, width, bias=False)
            self.norm2 = RMSNormFP32(width)
            self.ffn_in = nn.Linear(width, ffn_dim, bias=False)
            self.ffn_out = nn.Linear(ffn_dim, width, bias=False)
            self.dropout = dropout

        def forward(
            self,
            x: torch.Tensor,          # [Q, max_opts, W] float32
            opt_mask: torch.Tensor,   # [Q, max_opts] bool
        ) -> torch.Tensor:
            xf = x.float()
            Q, K, W = xf.shape
            h = self.norm1(xf)
            qkv = self.qkv(h).view(Q, K, 3, self.num_heads, self.head_dim)
            q, k, v = qkv[:, :, 0].transpose(1, 2), qkv[:, :, 1].transpose(1, 2), qkv[:, :, 2].transpose(1, 2)

            attn_scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)
            key_mask = opt_mask[:, None, None, :]  # [Q, 1, 1, K]
            attn_scores = attn_scores.masked_fill(~key_mask, -1e9)
            attn_probs = F.softmax(attn_scores, dim=-1)
            attn_probs = attn_probs * key_mask.float()
            if self.dropout > 0.0 and self.training:
                attn_probs = F.dropout(attn_probs, p=self.dropout, training=True)

            ctx = torch.matmul(attn_probs, v).transpose(1, 2).contiguous().view(Q, K, W)
            xf = xf + self.out_proj(ctx)
            xf = xf + self.ffn_out(F.gelu(self.ffn_in(self.norm2(xf))))
            return xf * opt_mask.unsqueeze(-1).float()


    class HybridSetAttentionHead(nn.Module):
        """
        Compact ~1.8M-parameter FP32 Typed Decision Readout Head:
          1. Optional LayerScalarMix across backbone layers
          2. FP32 AttentiveSpanPool for question & option spans
          3. Linear projection to head width (default 384)
          4. `is_score`-gated normalized ordinal rank embedding MLP(k/(K-1), 1/K)
          5. 1-layer permutation-equivariant SetAttentionBlock over sibling options
          6. Scale-safe Hybrid Cosine + RMSNorm-gated Linear readout:
               z_k = exp(log_scale[type] + card_slope[type] * log(K/2)) * <q_hat, o_hat_k>
                     + lin_gate[type] * (w^T RMSNorm(o_tilde_k))

        All scale/gate/norm/mix/query parameters are tagged for weight_decay=0.0.
        """

        def __init__(
            self,
            hidden_size: int,
            num_layers: int = 24,
            *,
            width: int = 384,
            sab_heads: int = 6,
            sab_ffn: int = 768,
            scalar_mix_stride: int = 1,
            use_scalar_mix: bool = True,
            init_scale: float = 12.0,
        ):
            super().__init__()
            self.hidden_size = hidden_size
            self.width = width
            self.use_scalar_mix = use_scalar_mix

            self.scalar_mix = (
                LayerScalarMix(num_layers=num_layers, hidden_size=hidden_size, layer_stride=scalar_mix_stride)
                if use_scalar_mix
                else None
            )
            self.span_pool = AttentiveSpanPool(hidden_size)
            self.q_proj = nn.Linear(hidden_size, width, bias=False)
            self.o_proj = nn.Linear(hidden_size, width, bias=False)

            # Ordinal rank embedding active STRICTLY on score questions
            self.rank_mlp = nn.Sequential(
                nn.Linear(2, width // 2),
                nn.GELU(),
                nn.Linear(width // 2, width),
            )
            self.rank_gate = nn.Parameter(torch.tensor(0.25, dtype=torch.float32))

            self.sab = SetAttentionBlock(width=width, num_heads=sab_heads, ffn_dim=sab_ffn)
            self.lin_norm = RMSNormFP32(width)
            self.lin_readout = nn.Linear(width, 1, bias=False)

            # Per-type (choice=0, score=1, noul=2) scale, log-cardinality slope, and linear residual gate
            self.log_scale = nn.Parameter(torch.full((3,), math.log(init_scale), dtype=torch.float32))
            self.card_slope = nn.Parameter(torch.zeros((3,), dtype=torch.float32))
            self.lin_gate = nn.Parameter(torch.full((3,), 0.25, dtype=torch.float32))

        def score_pooled(
            self,
            q_vecs: torch.Tensor,      # [Q, H] float32
            o_vecs: torch.Tensor,      # [Q, max_opts, H] float32
            opt_mask: torch.Tensor,    # [Q, max_opts] bool
            q_types: torch.Tensor,     # [Q] long (0=choice, 1=score, 2=noul)
            q_num_opts: torch.Tensor,  # [Q] long
        ) -> torch.Tensor:
            """
            Scores already-pooled question & option representations.
            Supports exact backbone-pass option slicing (pool chunks first, then call `score_pooled` once).
            """
            qf = self.q_proj(q_vecs.float())           # [Q, W]
            of = self.o_proj(o_vecs.float())           # [Q, K, W]
            Q, max_k, _ = of.shape

            # Inject ordinal ladder topology STRICTLY when q_type == TYPE_SCORE
            is_score = (q_types == TYPE_SCORE).float().view(Q, 1, 1)
            k_idx = torch.arange(max_k, device=of.device, dtype=torch.float32).unsqueeze(0).expand(Q, max_k)
            denom = (q_num_opts.float() - 1.0).clamp_min(1.0).unsqueeze(1)
            norm_rank = (k_idx / denom).clamp(0.0, 1.0)
            inv_k = (1.0 / q_num_opts.float().clamp_min(1.0)).unsqueeze(1).expand(Q, max_k)
            rank_feats = torch.stack([norm_rank, inv_k], dim=-1)  # [Q, K, 2]
            rank_emb = self.rank_mlp(rank_feats) * self.rank_gate.float()
            of = of + is_score * rank_emb * opt_mask.unsqueeze(-1).float()

            # 1-layer permutation-equivariant Set-Attention Block across sibling options
            o_tilde = self.sab(of, opt_mask)  # [Q, K, W]

            # Hybrid Cosine + RMSNorm-gated Linear Readout
            q_hat = F.normalize(qf, p=2, dim=-1, eps=1e-6)
            o_hat = F.normalize(o_tilde, p=2, dim=-1, eps=1e-6)
            cos_sim = (q_hat.unsqueeze(1) * o_hat).sum(dim=-1)  # [Q, K]

            log_k_ratio = torch.log(q_num_opts.float().clamp_min(2.0) / 2.0)  # [Q]
            scale = torch.exp(self.log_scale[q_types] + self.card_slope[q_types] * log_k_ratio).unsqueeze(1)
            lin_term = self.lin_readout(self.lin_norm(o_tilde)).squeeze(-1)   # [Q, K]
            gate = self.lin_gate[q_types].unsqueeze(1)

            logits = scale * cos_sim + gate * lin_term
            return logits.masked_fill(~opt_mask, -1e4)


    class CosineSpanHead(nn.Module):
        """Compact ~0.8M baseline head (for Gate 1B/1C & 1D-a comparisons) with fixed zero-WD scale."""

        def __init__(
            self,
            hidden_size: int,
            width: int = 512,
            init_scale: float = 12.0,
            use_input_norm: bool = False,
        ):
            super().__init__()
            self.use_input_norm = use_input_norm
            self.q_norm = RMSNormFP32(hidden_size) if use_input_norm else None
            self.o_norm = RMSNormFP32(hidden_size) if use_input_norm else None
            self.q_proj = nn.Linear(hidden_size, width, bias=False)
            self.o_proj = nn.Linear(hidden_size, width, bias=False)
            self.log_scale = nn.Parameter(torch.full((3,), math.log(init_scale), dtype=torch.float32))
            self.card_slope = nn.Parameter(torch.zeros((3,), dtype=torch.float32))

        def score_pooled(
            self,
            q_vecs: torch.Tensor,
            o_vecs: torch.Tensor,
            opt_mask: torch.Tensor,
            q_types: torch.Tensor,
            q_num_opts: torch.Tensor,
        ) -> torch.Tensor:
            qf = q_vecs.float()
            of = o_vecs.float()
            if self.q_norm is not None:
                qf = self.q_norm(qf)
            if self.o_norm is not None:
                of = self.o_norm(of)
            q_hat = F.normalize(self.q_proj(qf), p=2, dim=-1, eps=1e-6)
            o_hat = F.normalize(self.o_proj(of), p=2, dim=-1, eps=1e-6)
            cos_sim = (q_hat.unsqueeze(1) * o_hat).sum(dim=-1)
            log_k_ratio = torch.log(q_num_opts.float().clamp_min(2.0) / 2.0)
            scale = torch.exp(self.log_scale[q_types] + self.card_slope[q_types] * log_k_ratio).unsqueeze(1)
            return (scale * cos_sim).masked_fill(~opt_mask, -1e4)


    class NativeJointCosineHead(nn.Module):
        """
        Drop-in FP32 head matching `ericlewis/tern-ultrabert-150m-decisions-17m`
        (`joint_head.safetensors`: 9 tensors with Linear+LayerNorm projections and shared `logit_scale`).
        """

        def __init__(self, hidden_size: int, width: int = 512, init_scale: float = 8.0):
            super().__init__()
            self.hidden_size = int(hidden_size)
            self.width = int(width)
            self.question_projection = nn.Sequential(nn.Linear(hidden_size, width), nn.LayerNorm(width))
            self.option_projection = nn.Sequential(nn.Linear(hidden_size, width), nn.LayerNorm(width))
            self.logit_scale = nn.Parameter(torch.tensor(math.log(init_scale), dtype=torch.float32))

        def score_pooled(
            self,
            q_vecs: torch.Tensor,
            o_vecs: torch.Tensor,
            opt_mask: torch.Tensor,
            q_types: torch.Tensor,
            q_num_opts: torch.Tensor,
        ) -> torch.Tensor:
            q_hat = F.normalize(self.question_projection(q_vecs.float()), p=2, dim=-1, eps=1e-6)
            o_hat = F.normalize(self.option_projection(o_vecs.float()), p=2, dim=-1, eps=1e-6)
            cos_sim = (q_hat.unsqueeze(1) * o_hat).sum(dim=-1)
            scale = self.logit_scale.float().clamp(max=math.log(100.0)).exp()
            return (scale * cos_sim).masked_fill(~opt_mask, -1e4)


    class LMHeadLogprobReadout(nn.Module):
        """
        Extracts calibrated option logits directly from a pretrained HF causal decoder's
        `lm_head` at the final prompt position (for 4B-32B models where preserving closed-book
        world knowledge outweighs adding a newly initialized readout head).
        """

        def __init__(self, init_temp: float = 1.0):
            super().__init__()
            self.log_temp = nn.Parameter(torch.full((3,), math.log(init_temp), dtype=torch.float32))
            self.card_slope = nn.Parameter(torch.zeros((3,), dtype=torch.float32))

        def forward(
            self,
            next_token_logits: torch.Tensor,  # [Q, vocab_size]
            option_token_ids: torch.Tensor,   # [Q, max_opts] long
            opt_mask: torch.Tensor,           # [Q, max_opts] bool
            q_types: torch.Tensor,            # [Q] long
            q_num_opts: torch.Tensor,         # [Q] long
        ) -> torch.Tensor:
            gathered = torch.gather(next_token_logits.float(), dim=-1, index=option_token_ids.clamp_min(0))
            log_k_ratio = torch.log(q_num_opts.float().clamp_min(2.0) / 2.0)
            temp = torch.exp(self.log_temp[q_types] + self.card_slope[q_types] * log_k_ratio).unsqueeze(1)
            return (gathered / temp.clamp_min(1e-3)).masked_fill(~opt_mask, -1e4)
