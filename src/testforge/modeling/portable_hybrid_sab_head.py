"""Self-contained portable HybridSetAttentionHead & Multi-Layer Clef wrapper.

Zero `testforge` imports: copied standalone as `hybrid_sab_head.py` into Unsloth
lean-start portable model bundles alongside `encoder_decision_hybrid.py`.

Parameter names, buffer names, and FP32 math match `testforge.modeling.heads.HybridSetAttentionHead`
1:1 so `load_state_dict(..., strict=True)` loads saved checkpoints directly.
"""
from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from unsloth.models.clef import ClefLogits
except ImportError:  # pragma: no cover - pure PyTorch test environments without Unsloth
    ClefLogits = None  # type: ignore[assignment]

# Unsloth Clef encodes QUESTION_TYPES = {"noul": 0, "choice": 1, "score": 2}.
# TestForge HybridSetAttentionHead indexes per-type parameters as
# TYPE_CHOICE = 0, TYPE_SCORE = 1, TYPE_NOUL = 2.
_CLEF_TO_TF_TYPE: tuple[int, int, int] = (2, 0, 1)
_TF_TYPE_SCORE: int = 1


def _project_to_fp32(module: nn.Module, x: torch.Tensor) -> torch.Tensor:
    p = next(module.parameters(), None)
    target_dtype = p.dtype if p is not None else torch.float32
    return module(x.to(dtype=target_dtype)).float()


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
    """Top-biased learned scalar mix across backbone layers in FP32."""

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
        is_map = isinstance(hidden_states, Mapping)
        offset = 0 if is_map else (1 if len(hidden_states) == (self.num_layers + 1) else 0)
        if self.per_type:
            if q_types is None:
                raise ValueError("q_types must be provided when LayerScalarMix.per_type=True")
            weights_3 = F.softmax(self.layer_logits.float(), dim=-1)
            qt = q_types.long().view(-1)
            w_b = weights_3[qt]
            g_b = self.gamma.float()[qt].view(-1, 1, 1)
            acc: torch.Tensor | None = None
            for i, layer_idx in enumerate(self.selected_indices):
                h_i = hidden_states[layer_idx] if is_map else hidden_states[layer_idx + offset]
                normed = self.norms[i](h_i)
                term = normed * w_b[:, i].view(-1, 1, 1)
                acc = term if acc is None else (acc + term)
            assert acc is not None
            return acc * g_b
        weights = F.softmax(self.layer_logits.float(), dim=0)
        acc = None
        for i, layer_idx in enumerate(self.selected_indices):
            h_i = hidden_states[layer_idx] if is_map else hidden_states[layer_idx + offset]
            normed = self.norms[i](h_i)
            term = normed * weights[i]
            acc = term if acc is None else (acc + term)
        assert acc is not None
        return acc * self.gamma.float()


class AttentiveSpanPool(nn.Module):
    """FP32 role-query attentive pooling over arbitrary token spans."""

    def __init__(self, hidden_size: int):
        super().__init__()
        self.q_query = nn.Parameter(torch.randn(hidden_size, dtype=torch.float32) * (hidden_size**-0.5))
        self.o_query = nn.Parameter(torch.randn(hidden_size, dtype=torch.float32) * (hidden_size**-0.5))

    def pool_spans(
        self,
        hidden: torch.Tensor,  # [L, H] float32
        spans: Sequence[tuple[int, int]],
        role: str = "option",
    ) -> torch.Tensor:
        query = self.q_query.float() if role == "question" else self.o_query.float()
        hf = hidden.float()
        seq_len, hidden_dim = hf.shape
        scale = 1.0 / math.sqrt(hidden_dim)
        pooled = []
        for start, end in spans:
            s_c = max(0, min(int(start), seq_len))
            e_c = max(s_c, min(int(end), seq_len))
            if e_c <= s_c:
                pooled.append(torch.zeros(hidden_dim, device=hf.device, dtype=torch.float32))
                continue
            seg = hf[s_c:e_c]  # [S, H]
            scores = torch.matmul(seg, query) * scale
            attn = F.softmax(scores, dim=0)
            pooled.append(torch.matmul(attn, seg))
        return torch.stack(pooled, dim=0) if pooled else hf.new_zeros((0, hidden_dim))


class SetAttentionBlock(nn.Module):
    """1-layer Pre-Norm permutation-equivariant Self-Attention Block (SAB) in FP32."""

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
        x: torch.Tensor,  # [Q, max_opts, W] float32
        opt_mask: torch.Tensor,  # [Q, max_opts] bool
    ) -> torch.Tensor:
        xf = x.float()
        q_cnt, k_cnt, w_dim = xf.shape
        with torch.autocast(device_type=xf.device.type, enabled=False):
            h = self.norm1(xf)
            qkv = _project_to_fp32(self.qkv, h).view(q_cnt, k_cnt, 3, self.num_heads, self.head_dim)
            q = qkv[:, :, 0].transpose(1, 2)
            k = qkv[:, :, 1].transpose(1, 2)
            v = qkv[:, :, 2].transpose(1, 2)

            attn_scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)
            key_mask = opt_mask[:, None, None, :]
            attn_scores = attn_scores.masked_fill(~key_mask, -1e9)
            attn_probs = F.softmax(attn_scores, dim=-1) * key_mask.float()
            if self.dropout > 0.0 and self.training:
                attn_probs = F.dropout(attn_probs, p=self.dropout, training=True)

            ctx = torch.matmul(attn_probs, v).transpose(1, 2).contiguous().view(q_cnt, k_cnt, w_dim)
            xf = xf + _project_to_fp32(self.out_proj, ctx)
            ffn_h = F.gelu(_project_to_fp32(self.ffn_in, self.norm2(xf)))
            xf = xf + _project_to_fp32(self.ffn_out, ffn_h)
            return xf * opt_mask.unsqueeze(-1).float()


class PortableHybridSetAttentionHead(nn.Module):
    """Unsloth/Clef-compatible HybridSetAttentionHead matching training checkpoints strictly."""

    def __init__(
        self,
        hidden_size: int = 768,
        num_layers: int = 24,
        *,
        width: int = 384,
        sab_heads: int = 6,
        sab_ffn: int = 768,
        scalar_mix_stride: int = 2,
        use_scalar_mix: bool = True,
        per_type_scalar_mix: bool = False,
        init_scale: float = 12.0,
        **unused: Any,
    ):
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.num_layers = int(num_layers)
        self.width = int(width)
        self.use_scalar_mix = bool(use_scalar_mix)
        self.per_type_scalar_mix = bool(per_type_scalar_mix)
        self.config = dict(
            kind="hybrid_sab",
            hidden_size=self.hidden_size,
            num_layers=self.num_layers,
            width=self.width,
            sab_heads=int(sab_heads),
            sab_ffn=int(sab_ffn),
            scalar_mix_stride=int(scalar_mix_stride),
            use_scalar_mix=self.use_scalar_mix,
            per_type_scalar_mix=self.per_type_scalar_mix,
        )

        self.scalar_mix = (
            LayerScalarMix(
                num_layers=self.num_layers,
                hidden_size=self.hidden_size,
                layer_stride=scalar_mix_stride,
                per_type=self.per_type_scalar_mix,
            )
            if self.use_scalar_mix
            else None
        )
        self.span_pool = AttentiveSpanPool(self.hidden_size)
        self.q_proj = nn.Linear(self.hidden_size, self.width, bias=False)
        self.o_proj = nn.Linear(self.hidden_size, self.width, bias=False)

        self.rank_mlp = nn.Sequential(
            nn.Linear(2, self.width // 2),
            nn.GELU(),
            nn.Linear(self.width // 2, self.width),
        )
        self.rank_gate = nn.Parameter(torch.tensor(0.25, dtype=torch.float32))

        self.sab = SetAttentionBlock(width=self.width, num_heads=int(sab_heads), ffn_dim=int(sab_ffn))
        self.lin_norm = RMSNormFP32(self.width)
        self.lin_readout = nn.Linear(self.width, 1, bias=False)

        self.log_scale = nn.Parameter(torch.full((3,), math.log(init_scale), dtype=torch.float32))
        self.card_slope = nn.Parameter(torch.zeros((3,), dtype=torch.float32))
        self.lin_gate = nn.Parameter(torch.full((3,), 0.25, dtype=torch.float32))

    def score_pooled(
        self,
        q_vecs: torch.Tensor,  # [Q, H] float32
        o_vecs: torch.Tensor,  # [Q, max_opts, H] float32
        opt_mask: torch.Tensor,  # [Q, max_opts] bool
        q_types: torch.Tensor,  # [Q] long (TestForge: 0=choice, 1=score, 2=noul)
        q_num_opts: torch.Tensor,  # [Q] long
    ) -> torch.Tensor:
        with torch.autocast(device_type=q_vecs.device.type, enabled=False):
            qf = _project_to_fp32(self.q_proj, q_vecs.float())  # [Q, W]
            of = _project_to_fp32(self.o_proj, o_vecs.float())  # [Q, K, W]
            q_cnt, max_k, _ = of.shape

            is_score = (q_types == _TF_TYPE_SCORE).float().view(q_cnt, 1, 1)
            k_idx = torch.arange(max_k, device=of.device, dtype=torch.float32).unsqueeze(0).expand(q_cnt, max_k)
            denom = (q_num_opts.float() - 1.0).clamp_min(1.0).unsqueeze(1)
            norm_rank = (k_idx / denom).clamp(0.0, 1.0)
            inv_k = (1.0 / q_num_opts.float().clamp_min(1.0)).unsqueeze(1).expand(q_cnt, max_k)
            rank_feats = torch.stack([norm_rank, inv_k], dim=-1)
            rank_emb = _project_to_fp32(self.rank_mlp, rank_feats) * self.rank_gate.float()
            of = of + is_score * rank_emb * opt_mask.unsqueeze(-1).float()

            o_tilde = self.sab(of, opt_mask)  # [Q, K, W]

            q_hat = F.normalize(qf, p=2, dim=-1, eps=1e-6)
            o_hat = F.normalize(o_tilde, p=2, dim=-1, eps=1e-6)
            cos_sim = (q_hat.unsqueeze(1) * o_hat).sum(dim=-1)  # [Q, K]

            log_k_ratio = torch.log(q_num_opts.float().clamp_min(2.0) / 2.0)
            raw_log_s = (
                self.log_scale.float()[q_types] + self.card_slope.float()[q_types] * log_k_ratio
            ).clamp(min=0.0, max=math.log(100.0))
            scale = torch.exp(raw_log_s).unsqueeze(1)
            lin_term = _project_to_fp32(self.lin_readout, self.lin_norm(o_tilde)).squeeze(-1)
            gate = self.lin_gate.float()[q_types].unsqueeze(1)

            logits = scale * cos_sim + gate * lin_term
            return logits.masked_fill(~opt_mask, -1e4)

    def score_from_spans(
        self,
        hidden_states: torch.Tensor | Mapping[int, torch.Tensor],
        records: Sequence[Any],
    ) -> torch.Tensor:
        """Scores all Clef records from hidden states `[B, L, H]` (or `dict[tf_type -> [B, L, H]]`) and returns `[Q_total, max_opts]` logits."""
        is_per_type_map = isinstance(hidden_states, Mapping)
        ref_tensor = next(iter(hidden_states.values())) if is_per_type_map else hidden_states
        device = ref_tensor.device
        q_list: list[torch.Tensor] = []
        o_list: list[torch.Tensor] = []
        q_types_list: list[int] = []
        q_num_opts_list: list[int] = []

        with torch.autocast(device_type=device.type, enabled=False):
            for b, record in enumerate(records):
                for question in record.questions:
                    clef_type = int(question.question_type)
                    tf_type = _CLEF_TO_TF_TYPE[clef_type] if 0 <= clef_type < len(_CLEF_TO_TF_TYPE) else 0
                    h_b = hidden_states[tf_type][b].float() if is_per_type_map else hidden_states[b].float()
                    q_vec = self.span_pool.pool_spans(h_b, [tuple(question.question_span)], role="question")[0]
                    o_spans = [tuple(sp) for sp in question.option_spans]
                    o_vecs_q = self.span_pool.pool_spans(h_b, o_spans, role="option")
                    q_list.append(q_vec)
                    o_list.append(o_vecs_q)
                    q_types_list.append(tf_type)
                    q_num_opts_list.append(len(o_spans))

            if not q_list:
                return ref_tensor.new_zeros((0, 0), dtype=torch.float32)

            max_opts = max(max(q_num_opts_list), 1)
            q_cnt = len(q_list)
            q_vecs = torch.stack(q_list, dim=0)  # [Q, H]
            o_vecs = ref_tensor.new_zeros((q_cnt, max_opts, self.hidden_size), dtype=torch.float32)
            opt_mask = torch.zeros((q_cnt, max_opts), dtype=torch.bool, device=device)
            for idx, (ov, k_q) in enumerate(zip(o_list, q_num_opts_list)):
                if k_q > 0:
                    o_vecs[idx, :k_q] = ov
                    opt_mask[idx, :k_q] = True
            q_types = torch.tensor(q_types_list, dtype=torch.long, device=device)
            q_num_opts = torch.tensor(q_num_opts_list, dtype=torch.long, device=device)
            return self.score_pooled(q_vecs, o_vecs, opt_mask, q_types, q_num_opts)

    def forward(
        self,
        hidden_states: torch.Tensor,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        records: Sequence[Any],
        output_embedding_weight: torch.Tensor | None = None,
    ):
        del input_ids, attention_mask, output_embedding_weight
        flat_padded = self.score_from_spans(hidden_states, records)
        if ClefLogits is not None:
            return ClefLogits(flat_padded, records)
        return flat_padded


def multi_layer_clef_decision_model():
    """Returns a ClefDecisionModel subclass capturing strided layers for LayerScalarMix."""
    from unsloth.models.decision import ClefDecisionModel

    class MultiLayerClefDecisionModel(ClefDecisionModel):
        def forward(
            self,
            input_ids,
            attention_mask,
            records,
            head=None,
            **kwargs,
        ):
            from unsloth._vendor.clef.joint_schema_model import MEDIA_BATCH_KEYS, MEDIA_TOKEN_KEYS

            active_head = self.head if head is None else head
            backbone = self._backbone()
            text_model = getattr(backbone, "model", None) or backbone.base_model
            media = {
                k: kwargs[k]
                for k in (*MEDIA_BATCH_KEYS, *MEDIA_TOKEN_KEYS)
                if kwargs.get(k) is not None
            }
            if not media:
                text_model = getattr(text_model, "language_model", text_model)

            scalar_mix = getattr(active_head, "scalar_mix", None)
            layers = getattr(text_model, "layers", None)
            if scalar_mix is not None and layers is not None:
                n_layers = len(layers)
                wanted = set(scalar_mix.selected_indices)
                captured: dict[int, torch.Tensor] = {}
                handles = []

                def _make_hook(layer_idx: int):
                    def _hook(_mod, _inp, out):
                        captured[layer_idx] = out[0] if isinstance(out, tuple) else out

                    return _hook

                try:
                    for idx in sorted(wanted):
                        if 0 <= idx < n_layers - 1:
                            handles.append(layers[idx].register_forward_hook(_make_hook(idx)))
                    outputs = text_model(
                        input_ids=input_ids,
                        attention_mask=attention_mask,
                        use_cache=False,
                        return_dict=True,
                        **media,
                    )
                finally:
                    for handle in handles:
                        handle.remove()

                if (n_layers - 1) in wanted:
                    captured[n_layers - 1] = outputs.last_hidden_state
                with torch.autocast(outputs.last_hidden_state.device.type, enabled=False):
                    if getattr(scalar_mix, "per_type", False):
                        dev = outputs.last_hidden_state.device
                        rec_types = [
                            [
                                _CLEF_TO_TF_TYPE[int(q.question_type)]
                                if 0 <= int(q.question_type) < len(_CLEF_TO_TF_TYPE)
                                else 0
                                for q in rec.questions
                            ]
                            for rec in records
                        ]
                        unique_types = sorted({t for ts in rec_types for t in ts})
                        if not unique_types:
                            hidden: torch.Tensor | dict[int, torch.Tensor] = scalar_mix(
                                captured, q_types=torch.zeros(len(records), dtype=torch.long, device=dev)
                            ).float()
                        elif all(len(set(ts)) <= 1 for ts in rec_types):
                            seq_t = torch.tensor(
                                [ts[0] if ts else 0 for ts in rec_types], dtype=torch.long, device=dev
                            )
                            hidden = scalar_mix(captured, q_types=seq_t).float()
                        else:
                            b_sz = len(records)
                            hidden = {
                                ut: scalar_mix(
                                    captured, q_types=torch.full((b_sz,), ut, dtype=torch.long, device=dev)
                                ).float()
                                for ut in unique_types
                            }
                    else:
                        hidden = scalar_mix(captured).float()
                captured.clear()
            else:
                hidden = text_model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    use_cache=False,
                    return_dict=True,
                    **media,
                ).last_hidden_state

            logits = active_head(
                hidden,
                input_ids,
                attention_mask,
                records,
                backbone.get_output_embeddings().weight.detach(),
            )
            if hasattr(logits, "flat_padded"):
                return logits.flat_padded, None
            flat = [question for record in logits for question in record]
            padded = torch.full(
                (len(flat), max(len(z) for z in flat)), -1e4, dtype=flat[0].dtype, device=flat[0].device
            )
            for i, z in enumerate(flat):
                padded[i, : len(z)] = z
            return padded, None

    return MultiLayerClefDecisionModel
