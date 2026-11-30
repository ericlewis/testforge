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
from typing import Any, Mapping, Sequence

import numpy as np

from testforge.core.types import TYPE_CHOICE, TYPE_SCORE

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

    def _next_power_of_two_bucket(x: int, buckets: tuple[int, ...] = (4, 8, 16, 32, 64, 128)) -> int:
        val = max(1, int(x))
        for b in buckets:
            if val <= b:
                return b
        return ((val + 63) // 64) * 64

    def _project_to_fp32(module: nn.Module, x: torch.Tensor) -> torch.Tensor:
        """Runs a module at its parameter dtype (safe under pure BF16) and returns FP32."""
        p = next(module.parameters(), None)
        target_dtype = p.dtype if p is not None else torch.float32
        return module(x.to(dtype=target_dtype)).float()

    def _resolve_span_batch_indices(
        batch_size: int,
        spans: torch.Tensor,
        seq_indices: torch.Tensor | None,
    ) -> torch.Tensor:
        dev = spans.device
        prefix_shape = spans.shape[:-1]
        if seq_indices is None:
            if spans.size(0) != batch_size:
                raise ValueError(
                    f"spans batch dim ({spans.size(0)}) != hidden_states batch dim ({batch_size}) without seq_indices"
                )
            b_idx = torch.arange(batch_size, device=dev, dtype=torch.long)
            for _ in range(len(prefix_shape) - 1):
                b_idx = b_idx.unsqueeze(-1)
            return b_idx.expand(*prefix_shape).reshape(-1)
        seq_idx = seq_indices.long().to(dev)
        b_idx = seq_idx
        for _ in range(len(prefix_shape) - 1):
            b_idx = b_idx.unsqueeze(-1)
        return b_idx.expand(*prefix_shape).reshape(-1)

    def _cumsum_pool_spans(
        hidden_states: torch.Tensor,
        spans: torch.Tensor,
        seq_indices: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """O(B*L*H) FP32 prefix-sum mean pooling over `[B, Q, 1+O, 2]` or `[Q_total, M, 2]` spans."""
        b_sz, seq_len, _ = hidden_states.shape
        prefix_shape = spans.shape[:-1]
        with torch.autocast(device_type=hidden_states.device.type, enabled=False):
            cs = F.pad(hidden_states.float().cumsum(dim=1), (0, 0, 1, 0))
            starts = spans[..., 0].long().clamp(0, seq_len).reshape(-1)
            ends = spans[..., 1].long().clamp(0, seq_len).reshape(-1)
            b_idx = _resolve_span_batch_indices(b_sz, spans, seq_indices)
            lengths = (ends - starts).clamp_min(1).unsqueeze(-1).float()
            valid = (ends > starts).unsqueeze(-1).float()
            pooled = ((cs[b_idx, ends] - cs[b_idx, starts]) / lengths) * valid
            return pooled.view(*prefix_shape, hidden_states.size(-1))

    def _direct_span_pool(
        hidden_states: torch.Tensor,
        spans: torch.Tensor,
        seq_indices: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """
        Span-token-only FP32 reduction (`index_select` + `index_add_`): skips state tokens
        completely so peak FP32 activation memory is O(N_span * H) rather than O(B * L * H).
        """
        b_sz, seq_len, h_dim = hidden_states.shape
        dev = hidden_states.device
        prefix_shape = spans.shape[:-1]
        with torch.autocast(device_type=dev.type, enabled=False):
            flat_spans = spans.reshape(-1, 2).long()
            starts = flat_spans[:, 0].clamp(0, seq_len)
            ends = flat_spans[:, 1].clamp(0, seq_len)
            lens = (ends - starts).clamp_min(0)
            n_spans = flat_spans.size(0)
            total_tok = int(lens.sum().item())
            if total_tok == 0:
                return torch.zeros((*prefix_shape, h_dim), device=dev, dtype=torch.float32)

            b_idx = _resolve_span_batch_indices(b_sz, spans, seq_indices)
            span_ids = torch.repeat_interleave(
                torch.arange(n_spans, device=dev, dtype=torch.long),
                lens,
                output_size=total_tok,
            )
            cum = lens.cumsum(0) - lens
            within_off = torch.arange(total_tok, device=dev, dtype=torch.long) - cum[span_ids]
            flat_tok_idx = (b_idx[span_ids] * seq_len) + starts[span_ids] + within_off
            gathered = hidden_states.reshape(b_sz * seq_len, h_dim).index_select(0, flat_tok_idx).float()

            out = torch.zeros((n_spans, h_dim), device=dev, dtype=torch.float32)
            out.index_add_(0, span_ids, gathered)
            valid = (ends > starts).unsqueeze(-1).float()
            out = (out / lens.clamp_min(1).unsqueeze(-1).float()) * valid
            return out.view(*prefix_shape, h_dim)

    def _dense_span_pool(
        hidden_states: torch.Tensor,
        spans: torch.Tensor,
        seq_indices: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Dense `[N_spans, L]` mask matmul baseline in FP32 for exact parity and memory comparison."""
        b_sz, seq_len, h_dim = hidden_states.shape
        dev = hidden_states.device
        prefix_shape = spans.shape[:-1]
        with torch.autocast(device_type=dev.type, enabled=False):
            pos = torch.arange(seq_len, device=dev, dtype=torch.long)
            starts = spans[..., 0].long().clamp(0, seq_len)
            ends = spans[..., 1].long().clamp(0, seq_len)
            inside = (pos >= starts.unsqueeze(-1)) & (pos < ends.unsqueeze(-1))
            if seq_indices is None:
                inside_flat = inside.reshape(b_sz, -1, seq_len).float()
                sums = torch.bmm(inside_flat, hidden_states.float()).reshape(-1, h_dim)
            else:
                seq_idx = seq_indices.long().to(dev)
                h_rows = hidden_states.float()[seq_idx]
                inside_flat = inside.reshape(h_rows.size(0), -1, seq_len).float()
                sums = torch.bmm(inside_flat, h_rows).reshape(-1, h_dim)
            lens = (ends - starts).reshape(-1).clamp_min(1).unsqueeze(-1).float()
            valid = (ends > starts).reshape(-1).unsqueeze(-1).float()
            return ((sums / lens) * valid).view(*prefix_shape, h_dim)

    def _pool_spans(
        hidden_states: torch.Tensor,
        spans: torch.Tensor,
        *,
        mode: str = "auto",
        seq_indices: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if mode == "auto":
            seq_len = int(hidden_states.size(1))
            n_spans = int(spans.reshape(-1, 2).size(0))
            chosen = "dense" if (seq_len <= 1024 and n_spans <= 256) else "direct"
        else:
            chosen = mode
        if chosen == "direct":
            return _direct_span_pool(hidden_states, spans, seq_indices=seq_indices)
        if chosen == "cumsum":
            return _cumsum_pool_spans(hidden_states, spans, seq_indices=seq_indices)
        if chosen == "dense":
            return _dense_span_pool(hidden_states, spans, seq_indices=seq_indices)
        raise ValueError(f"Unknown span pool mode {mode!r}; expected 'auto', 'direct', 'cumsum', or 'dense'")

    def fast_spans_of(
        records: Sequence[Any],
        *,
        questions: int | None = None,
        options: int | None = None,
        bucket_multiple: int = 4,
        bucket_powers_of_two: bool = False,
        device: torch.device | str | None = None,
        pin_memory: bool = False,
    ) -> torch.Tensor:
        """Builds `[B, Q_pad, 1 + O_pad, 2]` spans in one NumPy buffer, bucketed for `torch.compile`."""
        b_sz = len(records)
        m = max(1, int(bucket_multiple))
        raw_q = max((len(r.questions) for r in records), default=1)
        raw_o = max((len(q.option_spans) for r in records for q in r.questions), default=1)
        if questions is not None:
            q_pad = int(questions)
        elif bucket_powers_of_two:
            q_pad = _next_power_of_two_bucket(raw_q)
        else:
            q_pad = ((raw_q + m - 1) // m) * m
        if options is not None:
            o_pad = int(options)
        elif bucket_powers_of_two:
            o_pad = _next_power_of_two_bucket(raw_o)
        else:
            o_pad = ((raw_o + m - 1) // m) * m
        arr = np.zeros((b_sz, q_pad, 1 + o_pad, 2), dtype=np.int64)
        for bi, rec in enumerate(records):
            for qi, q in enumerate(rec.questions):
                if qi >= q_pad:
                    break
                qs, qe = q.question_span
                arr[bi, qi, 0, 0] = int(qs)
                arr[bi, qi, 0, 1] = int(qe)
                for oi, (os_, oe_) in enumerate(q.option_spans):
                    if oi >= o_pad:
                        break
                    arr[bi, qi, 1 + oi, 0] = int(os_)
                    arr[bi, qi, 1 + oi, 1] = int(oe_)
        t = torch.from_numpy(arr)
        if device is not None:
            dev = torch.device(device)
            if pin_memory and dev.type == "cuda":
                return t.pin_memory().to(device=dev, non_blocking=True)
            return t.to(device=dev)
        return t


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
            per_type: bool = False,
        ):
            super().__init__()
            self.num_layers = int(num_layers)
            self.per_type = bool(per_type)
            if layer_indices is not None:
                self.selected_indices = sorted(set(int(i) for i in layer_indices))
            else:
                stride = max(1, int(layer_stride))
                idxs = list(range(stride - 1, num_layers, stride))
                if (num_layers - 1) not in idxs:
                    idxs.append(num_layers - 1)
                self.selected_indices = idxs

            n_sel = len(self.selected_indices)
            base_logits = torch.linspace(-2.5, 2.5, n_sel, dtype=torch.float32)
            if self.per_type:
                self.layer_logits = nn.Parameter(base_logits.unsqueeze(0).expand(3, -1).clone())
                self.gamma = nn.Parameter(torch.ones(3, dtype=torch.float32))
            else:
                self.layer_logits = nn.Parameter(base_logits)
                self.gamma = nn.Parameter(torch.ones(1, dtype=torch.float32))
            self.norms = nn.ModuleList([RMSNormFP32(hidden_size) for _ in range(n_sel)])

        def forward(
            self,
            hidden_states: Sequence[torch.Tensor] | Mapping[int, torch.Tensor],
            q_types: torch.Tensor | None = None,
        ) -> torch.Tensor:
            # hidden_states can be Mapping[layer_idx -> Tensor], length num_layers, or num_layers + 1 (with embeddings)
            is_map = isinstance(hidden_states, Mapping)
            offset = 0 if is_map else (1 if len(hidden_states) == (self.num_layers + 1) else 0)
            if self.per_type:
                if q_types is None:
                    raise ValueError("q_types must be provided when LayerScalarMix.per_type=True")
                weights_3 = F.softmax(self.layer_logits.float(), dim=-1)  # [3, n_sel]
                qt = q_types.long().view(-1)
                w_b = weights_3[qt]                                       # [B, n_sel]
                g_b = self.gamma.float()[qt].view(-1, 1, 1)               # [B, 1, 1]
                acc: torch.Tensor | None = None
                for i, layer_idx in enumerate(self.selected_indices):
                    normed = self.norms[i](hidden_states[layer_idx] if is_map else hidden_states[layer_idx + offset])
                    term = normed * w_b[:, i].view(-1, 1, 1)
                    acc = term if acc is None else (acc + term)
                assert acc is not None
                return acc * g_b
            weights = F.softmax(self.layer_logits.float(), dim=0)
            acc = None
            for i, layer_idx in enumerate(self.selected_indices):
                normed = self.norms[i](hidden_states[layer_idx] if is_map else hidden_states[layer_idx + offset])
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
            with torch.autocast(device_type=xf.device.type, enabled=False):
                h = self.norm1(xf)
                qkv = _project_to_fp32(self.qkv, h).view(Q, K, 3, self.num_heads, self.head_dim)
                q, k, v = qkv[:, :, 0].transpose(1, 2), qkv[:, :, 1].transpose(1, 2), qkv[:, :, 2].transpose(1, 2)

                attn_scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)
                key_mask = opt_mask[:, None, None, :]  # [Q, 1, 1, K]
                attn_scores = attn_scores.masked_fill(~key_mask, -1e9)
                attn_probs = F.softmax(attn_scores, dim=-1)
                attn_probs = attn_probs * key_mask.float()
                if self.dropout > 0.0 and self.training:
                    attn_probs = F.dropout(attn_probs, p=self.dropout, training=True)

                ctx = torch.matmul(attn_probs, v).transpose(1, 2).contiguous().view(Q, K, W)
                xf = xf + _project_to_fp32(self.out_proj, ctx)
                ffn_h = F.gelu(_project_to_fp32(self.ffn_in, self.norm2(xf)))
                xf = xf + _project_to_fp32(self.ffn_out, ffn_h)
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
            per_type_scalar_mix: bool = False,
            init_scale: float = 12.0,
        ):
            super().__init__()
            self.hidden_size = hidden_size
            self.width = width
            self.use_scalar_mix = use_scalar_mix
            self.per_type_scalar_mix = bool(per_type_scalar_mix)

            self.scalar_mix = (
                LayerScalarMix(
                    num_layers=num_layers,
                    hidden_size=hidden_size,
                    layer_stride=scalar_mix_stride,
                    per_type=self.per_type_scalar_mix,
                )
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
            Scores already-pooled question & option representations in strict FP32
            (safe even if parameters or outer autocast are BF16).
            """
            with torch.autocast(device_type=q_vecs.device.type, enabled=False):
                qf = _project_to_fp32(self.q_proj, q_vecs.float())           # [Q, W]
                of = _project_to_fp32(self.o_proj, o_vecs.float())           # [Q, K, W]
                Q, max_k, _ = of.shape

                # Inject ordinal ladder topology STRICTLY when q_type == TYPE_SCORE
                is_score = (q_types == TYPE_SCORE).float().view(Q, 1, 1)
                k_idx = torch.arange(max_k, device=of.device, dtype=torch.float32).unsqueeze(0).expand(Q, max_k)
                denom = (q_num_opts.float() - 1.0).clamp_min(1.0).unsqueeze(1)
                norm_rank = (k_idx / denom).clamp(0.0, 1.0)
                inv_k = (1.0 / q_num_opts.float().clamp_min(1.0)).unsqueeze(1).expand(Q, max_k)
                rank_feats = torch.stack([norm_rank, inv_k], dim=-1)  # [Q, K, 2]
                rank_emb = _project_to_fp32(self.rank_mlp, rank_feats) * self.rank_gate.float()
                of = of + is_score * rank_emb * opt_mask.unsqueeze(-1).float()

                # 1-layer permutation-equivariant Set-Attention Block across sibling options
                o_tilde = self.sab(of, opt_mask)  # [Q, K, W]

                # Hybrid Cosine + RMSNorm-gated Linear Readout
                q_hat = F.normalize(qf, p=2, dim=-1, eps=1e-6)
                o_hat = F.normalize(o_tilde, p=2, dim=-1, eps=1e-6)
                cos_sim = (q_hat.unsqueeze(1) * o_hat).sum(dim=-1)  # [Q, K]

                log_k_ratio = torch.log(q_num_opts.float().clamp_min(2.0) / 2.0)  # [Q]
                raw_log_s = (
                    self.log_scale.float()[q_types] + self.card_slope.float()[q_types] * log_k_ratio
                ).clamp(min=0.0, max=math.log(100.0))
                scale = torch.exp(raw_log_s).unsqueeze(1)
                lin_term = _project_to_fp32(self.lin_readout, self.lin_norm(o_tilde)).squeeze(-1)   # [Q, K]
                gate = self.lin_gate.float()[q_types].unsqueeze(1)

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
            use_post_layernorm: bool = False,
            use_listwise_centering: bool = False,
            num_layers: int = 24,
            global_layer_indices: Sequence[int] | None = None,
        ):
            super().__init__()
            self.hidden_size = int(hidden_size)
            self.width = int(width)
            self.use_input_norm = use_input_norm
            self.use_post_layernorm = use_post_layernorm
            self.use_listwise_centering = use_listwise_centering
            self.scalar_mix = (
                LayerScalarMix(
                    num_layers=int(num_layers),
                    hidden_size=int(hidden_size),
                    layer_indices=global_layer_indices,
                )
                if global_layer_indices is not None
                else None
            )
            self.q_norm = RMSNormFP32(hidden_size) if use_input_norm else None
            self.o_norm = RMSNormFP32(hidden_size) if use_input_norm else None
            self.q_proj = nn.Linear(hidden_size, width, bias=False)
            self.o_proj = nn.Linear(hidden_size, width, bias=False)
            self.q_post_ln = nn.LayerNorm(width, elementwise_affine=False) if use_post_layernorm else None
            self.o_post_ln = nn.LayerNorm(width, elementwise_affine=False) if use_post_layernorm else None
            self.log_scale = nn.Parameter(torch.full((3,), math.log(init_scale), dtype=torch.float32))
            self.card_slope = nn.Parameter(torch.zeros((3,), dtype=torch.float32))
            self.listwise_alpha = (
                nn.Parameter(torch.zeros((3,), dtype=torch.float32))
                if use_listwise_centering
                else None
            )

        def score_pooled(
            self,
            q_vecs: torch.Tensor,
            o_vecs: torch.Tensor,
            opt_mask: torch.Tensor,
            q_types: torch.Tensor,
            q_num_opts: torch.Tensor,
        ) -> torch.Tensor:
            with torch.autocast(device_type=q_vecs.device.type, enabled=False):
                qf = q_vecs.float()
                of = o_vecs.float()
                if self.q_norm is not None:
                    qf = self.q_norm(qf)
                if self.o_norm is not None:
                    of = self.o_norm(of)
                qp = _project_to_fp32(self.q_proj, qf)
                op = _project_to_fp32(self.o_proj, of)
                if self.q_post_ln is not None:
                    qp = self.q_post_ln(qp)
                if self.o_post_ln is not None:
                    op = self.o_post_ln(op)
                if self.listwise_alpha is not None:
                    valid_f = opt_mask.unsqueeze(-1).float()
                    mean_opt = (op * valid_f).sum(dim=1, keepdim=True) / valid_f.sum(dim=1, keepdim=True).clamp_min(1.0)
                    alpha = torch.tanh(self.listwise_alpha.float()[q_types]).view(-1, 1, 1)
                    op = (op - alpha * mean_opt) * valid_f
                q_hat = F.normalize(qp, p=2, dim=-1, eps=1e-6)
                o_hat = F.normalize(op, p=2, dim=-1, eps=1e-6)
                cos_sim = (q_hat.unsqueeze(1) * o_hat).sum(dim=-1)
                log_k_ratio = torch.log(q_num_opts.float().clamp_min(2.0) / 2.0)
                raw_log_s = (
                    self.log_scale.float()[q_types] + self.card_slope.float()[q_types] * log_k_ratio
                ).clamp(min=0.0, max=math.log(100.0))
                scale = torch.exp(raw_log_s).unsqueeze(1)
                return (scale * cos_sim).masked_fill(~opt_mask, -1e4)

        def score_spans(
            self,
            hidden_states: torch.Tensor,
            spans: torch.Tensor,
            q_types: torch.Tensor | None = None,
            *,
            pool_mode: str = "auto",
        ) -> torch.Tensor:
            """Scores `[B, L, H]` + `[B, Q, 1 + O, 2]` spans in O(N_span * H) or O(B * L * H) FP32."""
            pooled = _pool_spans(hidden_states, spans, mode=pool_mode)
            b_sz, n_q, _, h_dim = pooled.shape
            n_o = spans.size(2) - 1
            q_flat = pooled[:, :, 0, :].reshape(b_sz * n_q, h_dim)
            o_flat = pooled[:, :, 1:, :].reshape(b_sz * n_q, n_o, h_dim)
            opt_mask = (spans[:, :, 1:, 1] > spans[:, :, 1:, 0]).reshape(b_sz * n_q, n_o)
            qt = (
                q_types.long().reshape(b_sz * n_q)
                if q_types is not None
                else torch.full((b_sz * n_q,), TYPE_CHOICE, dtype=torch.long, device=hidden_states.device)
            )
            qn = opt_mask.sum(dim=-1).clamp_min(1)
            return self.score_pooled(q_flat, o_flat, opt_mask, qt, qn).view(b_sz, n_q, n_o)


    class NativeJointCosineHead(nn.Module):
        """
        Drop-in FP32 head matching `ericlewis/herb-150m` (formerly `ericlewis/tern-ultrabert-150m-decisions-17m`)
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
            with torch.autocast(device_type=q_vecs.device.type, enabled=False):
                q_hat = F.normalize(_project_to_fp32(self.question_projection, q_vecs.float()), p=2, dim=-1, eps=1e-6)
                o_hat = F.normalize(_project_to_fp32(self.option_projection, o_vecs.float()), p=2, dim=-1, eps=1e-6)
                cos_sim = (q_hat.unsqueeze(1) * o_hat).sum(dim=-1)
                scale = self.logit_scale.float().clamp(min=0.0, max=math.log(100.0)).exp()
                return (scale * cos_sim).masked_fill(~opt_mask, -1e4)

        def score_spans(
            self,
            hidden_states: torch.Tensor,
            spans: torch.Tensor,
            *,
            pool_mode: str = "auto",
        ) -> torch.Tensor:
            """FP32 span pooling (`direct` / `cumsum` / `dense`) + pure-BF16-safe projection & normalization."""
            pooled = _pool_spans(hidden_states, spans, mode=pool_mode)
            with torch.autocast(device_type=hidden_states.device.type, enabled=False):
                q_hat = F.normalize(_project_to_fp32(self.question_projection, pooled[:, :, :1]), p=2, dim=-1, eps=1e-6)
                o_hat = F.normalize(_project_to_fp32(self.option_projection, pooled[:, :, 1:]), p=2, dim=-1, eps=1e-6)
                scale = self.logit_scale.float().clamp(min=0.0, max=math.log(100.0)).exp()
                logits = scale * (q_hat * o_hat).sum(dim=-1)
                valid_opt = spans[:, :, 1:, 1] > spans[:, :, 1:, 0]
                return logits.masked_fill(~valid_opt, -1e4)


    class AmberMLPHead(nn.Module):
        """
        Amber-style Option-Aware Readout MLP in FP32 for direct head-only ablation vs CosineSpanHead.

        Reads `[RMSNorm(cls), RMSNorm(q_mean), RMSNorm(opt_marker), RMSNorm(opt_mean), RMSNorm(opt_mean - mean_valid_opts)]`,
        adds `is_score`-gated ordinal rank embedding `rank_mlp([k/(K-1), 1/K])` strictly when `q_types == TYPE_SCORE`
        so `choice`/`noul` stay 100% option-order permutation equivariant, and scores via a 2-layer GELU MLP + clamped per-type scale.
        """

        def __init__(self, hidden_size: int, width: int = 512, init_scale: float = 1.0):
            super().__init__()
            self.hidden_size = int(hidden_size)
            self.width = int(width)
            proj_dim = max(64, int(width) // 4)
            self.cls_norm = RMSNormFP32(hidden_size)
            self.q_norm = RMSNormFP32(hidden_size)
            self.marker_norm = RMSNormFP32(hidden_size)
            self.opt_norm = RMSNormFP32(hidden_size)
            self.ctx_norm = RMSNormFP32(hidden_size)

            self.cls_proj = nn.Linear(hidden_size, proj_dim, bias=False)
            self.q_proj = nn.Linear(hidden_size, proj_dim, bias=False)
            self.marker_proj = nn.Linear(hidden_size, proj_dim, bias=False)
            self.opt_proj = nn.Linear(hidden_size, proj_dim, bias=False)
            self.ctx_proj = nn.Linear(hidden_size, proj_dim, bias=False)

            self.rank_mlp = nn.Sequential(
                nn.Linear(2, proj_dim // 2),
                nn.GELU(),
                nn.Linear(proj_dim // 2, proj_dim),
            )
            self.rank_gate = nn.Parameter(torch.tensor(0.25, dtype=torch.float32))

            self.mlp_in = nn.Linear(proj_dim * 5, width, bias=False)
            self.mlp_norm = RMSNormFP32(width)
            self.mlp_hidden = nn.Linear(width, width, bias=False)
            self.mlp_out = nn.Linear(width, 1, bias=False)
            self.log_scale = nn.Parameter(torch.full((3,), math.log(max(1.0, float(init_scale))), dtype=torch.float32))

        def score_pooled(
            self,
            q_vecs: torch.Tensor,            # [Q, H]
            o_vecs: torch.Tensor,            # [Q, K, H]
            opt_mask: torch.Tensor,          # [Q, K] bool
            q_types: torch.Tensor,           # [Q] long
            q_num_opts: torch.Tensor,        # [Q] long
            *,
            cls_vecs: torch.Tensor | None = None,        # [Q, H]
            opt_marker_vecs: torch.Tensor | None = None, # [Q, K, H]
        ) -> torch.Tensor:
            Q, K, H = o_vecs.shape
            dev = o_vecs.device
            with torch.autocast(device_type=dev.type, enabled=False):
                qf = q_vecs.float()
                of = o_vecs.float()
                clsf = cls_vecs.float() if cls_vecs is not None else qf
                mkf = opt_marker_vecs.float() if opt_marker_vecs is not None else of

                valid_f = opt_mask.unsqueeze(-1).float()
                mean_opt = (of * valid_f).sum(dim=1, keepdim=True) / valid_f.sum(dim=1, keepdim=True).clamp_min(1.0)
                ctx_f = (of - mean_opt) * valid_f

                f_cls = _project_to_fp32(self.cls_proj, self.cls_norm(clsf)).unsqueeze(1).expand(-1, K, -1)
                f_q = _project_to_fp32(self.q_proj, self.q_norm(qf)).unsqueeze(1).expand(-1, K, -1)
                f_mk = _project_to_fp32(self.marker_proj, self.marker_norm(mkf))
                f_opt = _project_to_fp32(self.opt_proj, self.opt_norm(of))
                f_ctx = _project_to_fp32(self.ctx_proj, self.ctx_norm(ctx_f))

                # Strictly gated ordinal rank embedding on TYPE_SCORE only -> 0% choice flip rate
                is_score = (q_types == TYPE_SCORE).float().view(Q, 1, 1)
                if bool(is_score.any().item()):
                    k_idx = torch.arange(K, device=dev, dtype=torch.float32).unsqueeze(0).expand(Q, -1)
                    denom = (q_num_opts.float().clamp_min(2.0) - 1.0).unsqueeze(-1)
                    inv_k = (1.0 / q_num_opts.float().clamp_min(2.0)).unsqueeze(-1).expand(-1, K)
                    rank_feats = torch.stack([(k_idx / denom).clamp(0.0, 1.0), inv_k], dim=-1)
                    r_emb = self.rank_mlp(rank_feats)
                    f_opt = f_opt + self.rank_gate.float() * is_score * r_emb

                cat = torch.cat([f_cls, f_q, f_mk, f_opt, f_ctx], dim=-1)
                h = self.mlp_norm(F.gelu(_project_to_fp32(self.mlp_in, cat)))
                h = F.gelu(_project_to_fp32(self.mlp_hidden, h))
                raw_logits = _project_to_fp32(self.mlp_out, h).squeeze(-1)
                scale = torch.exp(self.log_scale.float()[q_types].clamp(min=0.0, max=math.log(100.0))).unsqueeze(1)
                return (raw_logits * scale).masked_fill(~opt_mask, -1e4)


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


    class UltrabertMLMPredictionHead(nn.Module):
        """
        Matches UltraBERT's pretrained 5%-masking 1.3B-teacher-distilled MLM prediction head
        (`head.linear1` -> `gelu_pytorch_tanh` -> `head.linear2` -> `gelu_pytorch_tanh`,
        plus optional frozen untied `cls.weight` vocab projection).
        Used for training-only auxiliary state MLM (zero inference cost) and/or optional
        residual `<|mask|>` verbalizer readout on `noul` questions.

        Note: `cls_weight` is intentionally stored as a plain attribute rather than an
        `nn.Module` buffer so PyTorch DDP never broadcasts the immutable `[V, H]` matrix
        on every synchronized forward pass.
        """

        def __init__(self, hidden_size: int, prediction_head_size: int | None = None):
            super().__init__()
            self.hidden_size = int(hidden_size)
            self.prediction_head_size = int(prediction_head_size or hidden_size)
            self.linear1 = nn.Linear(self.hidden_size, self.prediction_head_size, bias=False)
            self.linear2 = nn.Linear(self.prediction_head_size, self.hidden_size, bias=False)
            self._cls_weight: torch.Tensor | None = None
            self.uses_untied_cls: bool = False

        @property
        def cls_weight(self) -> torch.Tensor | None:
            return self._cls_weight

        @cls_weight.setter
        def cls_weight(self, value: torch.Tensor | None) -> None:
            if value is None:
                self._cls_weight = None
                return
            if value.ndim != 2 or int(value.shape[1]) != self.hidden_size:
                raise ValueError(
                    f"cls_weight must have shape [V, {self.hidden_size}], got {tuple(value.shape)}"
                )
            self._cls_weight = value.detach().to(device=self.linear1.weight.device, dtype=torch.float32)
            self.uses_untied_cls = True

        def _apply(self, fn: Any, recurse: bool = True) -> "UltrabertMLMPredictionHead":
            res = super()._apply(fn, recurse=recurse)
            if self._cls_weight is not None:
                self._cls_weight = self._cls_weight.detach().to(
                    device=self.linear1.weight.device,
                    dtype=torch.float32,
                )
            return res

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            with torch.autocast(device_type=x.device.type, enabled=False):
                xf = x.float()
                h = F.gelu(_project_to_fp32(self.linear1, xf), approximate="tanh")
                return F.gelu(_project_to_fp32(self.linear2, h), approximate="tanh")


    def resolve_noul_verbalizer_token_ids(tokenizer: Any) -> tuple[list[int], list[int]]:
        """Collects single-token IDs for True/Yes and False/No verbalizer variants."""
        true_words = ("True", "true", " True", "Yes", "yes", " Yes")
        false_words = ("False", "false", " False", "No", "no", " No")
        true_ids: list[int] = []
        false_ids: list[int] = []
        for w in true_words:
            ids = tokenizer.encode(w, add_special_tokens=False)
            if len(ids) == 1 and int(ids[0]) not in true_ids:
                true_ids.append(int(ids[0]))
        for w in false_words:
            ids = tokenizer.encode(w, add_special_tokens=False)
            if len(ids) == 1 and int(ids[0]) not in false_ids:
                false_ids.append(int(ids[0]))
        if not true_ids or not false_ids:
            raise ValueError(f"Could not resolve single-token noul verbalizers: true={true_ids}, false={false_ids}")
        return true_ids, false_ids


    def _resolve_model_safetensor_files(model_id_or_path: str | Any) -> list[Any]:
        from pathlib import Path

        raw = str(model_id_or_path or "").strip()
        if not raw:
            return []
        path = Path(raw)
        if path.is_dir():
            single = path / "model.safetensors"
            if single.is_file():
                return [single]
            return sorted(path.glob("model-*.safetensors"))
        if path.is_file() and path.suffix == ".safetensors":
            return [path]
        try:
            from huggingface_hub import hf_hub_download

            return [Path(hf_hub_download(raw, "model.safetensors"))]
        except Exception:
            return []


    def load_pretrained_ultrabert_cls_weight(
        model_id_or_path: str | Any,
        hidden_size: int,
    ) -> torch.Tensor | None:
        """Loads untied pretrained `cls.weight` `[V, hidden_size]` from a checkpoint or HF model if present."""
        st_files = _resolve_model_safetensor_files(model_id_or_path)
        if not st_files:
            return None
        from safetensors import safe_open

        for sf in st_files:
            with safe_open(str(sf), framework="pt", device="cpu") as f:
                if "cls.weight" in set(f.keys()):
                    tensor = f.get_tensor("cls.weight").float()
                    if tensor.ndim == 2 and int(tensor.shape[1]) == int(hidden_size):
                        return tensor
        return None


    def load_pretrained_ultrabert_mlm_weights(
        model_id_or_path: str | Any,
        mlm_head: UltrabertMLMPredictionHead,
        *,
        load_cls_weight: bool = True,
    ) -> bool:
        """
        Loads UltraBERT's pretrained `head.linear1.weight`, `head.linear2.weight`, and
        (when present and `load_cls_weight=True`) its untied `cls.weight` vocab projection matrix.
        """
        st_files = _resolve_model_safetensor_files(model_id_or_path)
        found: dict[str, torch.Tensor] = {}
        found_cls: torch.Tensor | None = None
        if st_files:
            from safetensors import safe_open

            for sf in st_files:
                with safe_open(str(sf), framework="pt", device="cpu") as f:
                    keys = set(f.keys())
                    for k_src, k_dst in (("head.linear1.weight", "linear1.weight"), ("head.linear2.weight", "linear2.weight")):
                        if k_src in keys and k_dst not in found:
                            found[k_dst] = f.get_tensor(k_src).float()
                    if load_cls_weight and "cls.weight" in keys and found_cls is None:
                        found_cls = f.get_tensor("cls.weight").float()

        if "linear1.weight" in found and "linear2.weight" in found:
            if (
                tuple(found["linear1.weight"].shape) == tuple(mlm_head.linear1.weight.shape)
                and tuple(found["linear2.weight"].shape) == tuple(mlm_head.linear2.weight.shape)
            ):
                mlm_head.load_state_dict(found, strict=True)
                if found_cls is not None and found_cls.ndim == 2 and int(found_cls.shape[1]) == mlm_head.hidden_size:
                    mlm_head.cls_weight = found_cls
                return True
        return False


    class NoulMaskVerbalizerReadout(nn.Module):
        """
        Zero-overhead residual `<|mask|>` verbalizer readout strictly for `noul` questions.
        Projects final-layer hidden state at the `<|mask|>` position through UltraBERT's pretrained
        `UltrabertMLMPredictionHead` into pretrained `cls.weight` rows (falling back to tied
        input embeddings when `cls.weight` is absent) for True/Yes vs False/No tokens, and fuses
        via a zero-WD learned gate and bias.
        """

        def __init__(
            self,
            true_token_ids: Sequence[int],
            false_token_ids: Sequence[int],
            *,
            hidden_size: int = 768,
            init_gate: float = 0.20,
        ):
            super().__init__()
            if not true_token_ids or not false_token_ids:
                raise ValueError("true_token_ids and false_token_ids must be non-empty")
            self.hidden_size = int(hidden_size)
            self.register_buffer("true_token_ids", torch.tensor(list(true_token_ids), dtype=torch.long))
            self.register_buffer("false_token_ids", torch.tensor(list(false_token_ids), dtype=torch.long))
            self.register_buffer(
                "true_cls_weights",
                torch.zeros((len(true_token_ids), self.hidden_size), dtype=torch.float32),
            )
            self.register_buffer(
                "false_cls_weights",
                torch.zeros((len(false_token_ids), self.hidden_size), dtype=torch.float32),
            )
            self.register_buffer("has_cls_weights", torch.zeros((1,), dtype=torch.bool))
            self.mask_gate = nn.Parameter(torch.tensor(float(init_gate), dtype=torch.float32))
            self.mask_bias = nn.Parameter(torch.tensor(0.0, dtype=torch.float32))

        def set_cls_weights(self, cls_weight: torch.Tensor) -> None:
            """Populates the compact `[Nt, H]` / `[Nf, H]` verbalizer buffers from pretrained `cls.weight`."""
            with torch.no_grad():
                dev = self.true_cls_weights.device
                cw = cls_weight.detach().to(device=dev, dtype=torch.float32)
                self.true_cls_weights.copy_(cw.index_select(0, self.true_token_ids))
                self.false_cls_weights.copy_(cw.index_select(0, self.false_token_ids))
                self.has_cls_weights.fill_(True)

        def compute_residual(
            self,
            mlm_head: UltrabertMLMPredictionHead,
            embed_weight: torch.Tensor,       # [V, H]
            h_mask: torch.Tensor,             # [Q, H]
            active_mask: torch.Tensor,        # [Q] bool (q_type == TYPE_NOUL & mask_pos >= 0)
            noul_true_idx: torch.Tensor,      # [Q] long (0 or 1: which option slot is "true")
            max_k: int,
        ) -> torch.Tensor:
            """Returns `[Q, max_k]` FP32 residual logits (strictly 0 on non-noul rows)."""
            with torch.autocast(device_type=h_mask.device.type, enabled=False):
                pred_h = mlm_head(h_mask.float())  # [Q, H]
                if bool(self.has_cls_weights.item()):
                    w_t = self.true_cls_weights.detach().float()
                    w_f = self.false_cls_weights.detach().float()
                else:
                    w_emb = embed_weight.detach().float()
                    w_t = w_emb.index_select(0, self.true_token_ids)   # [Nt, H]
                    w_f = w_emb.index_select(0, self.false_token_ids)  # [Nf, H]
                s_true = torch.logsumexp(torch.matmul(pred_h, w_t.t()), dim=-1)   # [Q]
                s_false = torch.logsumexp(torch.matmul(pred_h, w_f.t()), dim=-1)  # [Q]
                delta = 0.5 * (s_true - s_false) + self.mask_bias.float()
                scaled = self.mask_gate.float() * delta * active_mask.float()     # [Q]

                res = h_mask.new_zeros((h_mask.size(0), int(max_k)), dtype=torch.float32)
                if max_k >= 2:
                    t_idx = noul_true_idx.long().clamp(0, 1)
                    f_idx = 1 - t_idx
                    res = res.scatter_add(1, t_idx.unsqueeze(1), scaled.unsqueeze(1))
                    res = res.scatter_add(1, f_idx.unsqueeze(1), (-scaled).unsqueeze(1))
                return res
