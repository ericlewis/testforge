"""Universal Hugging Face TypedDecisionModel wrapper.

Wraps any compatible HF AutoModel (UltraBERT, ModernBERT, DeBERTa-v3, RoBERTa, Qwen3,
Llama-3, Gemma-3, etc.) with:
  - Automatic BackboneSpec resolution from Hugging Face config
  - FP32 master weights + BF16 autocast contract (UltraBERT-JEV Sec. 5.3)
  - Prefix-Tree Shared Logical RoPE (FlexAttention w/ automatic 4D SDPA fallback)
  - Exact backbone-pass option slicing for massive menus (150-255 options)
  - Backward-compatible checkpoint saving/loading via `decision_config.json`
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Sequence

from testforge.core.types import DecisionConfig
from testforge.modeling.registry import BackboneSpec, inspect_hf_model_config
from testforge.modeling.sequence import (
    PackedTreeSequence,
    build_dense_tree_mask_np,
    build_prefix_tree_sequence,
    slice_option_chunks,
)

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    from testforge.modeling.heads import (
        CosineSpanHead,
        HybridSetAttentionHead,
        LMHeadLogprobReadout,
        NativeJointCosineHead,
    )

    _HAS_TORCH = True
except ImportError:  # pragma: no cover
    _HAS_TORCH = False


if _HAS_TORCH:

    class TypedDecisionModel(nn.Module):
        """Unified typed-decision wrapper over any pretrained Hugging Face backbone."""

        def __init__(
            self,
            backbone: nn.Module,
            decision_config: DecisionConfig,
            backbone_spec: BackboneSpec | None = None,
        ):
            super().__init__()
            self.backbone = backbone
            self.decision_config = decision_config
            self.backbone_spec = backbone_spec or inspect_hf_model_config(getattr(backbone, "config", {}))

            hf_cfg = getattr(backbone, "config", None)
            hidden_size = int(getattr(hf_cfg, "hidden_size", 768))
            num_layers = int(getattr(hf_cfg, "num_hidden_layers", 24))

            if decision_config.head_type == "hybrid_sab":
                self.head: nn.Module = HybridSetAttentionHead(
                    hidden_size=hidden_size,
                    num_layers=num_layers,
                    width=decision_config.head_width,
                    sab_heads=decision_config.sab_heads,
                    sab_ffn=decision_config.sab_ffn,
                    scalar_mix_stride=decision_config.scalar_mix_stride,
                )
            elif decision_config.head_type == "cosine":
                self.head = CosineSpanHead(
                    hidden_size=hidden_size,
                    width=decision_config.head_width,
                    use_input_norm=decision_config.use_input_norm,
                )
            elif decision_config.head_type == "native_cosine":
                self.head = NativeJointCosineHead(
                    hidden_size=hidden_size,
                    width=decision_config.head_width,
                )
            elif decision_config.head_type == "lm_head":
                self.head = LMHeadLogprobReadout()
            else:
                raise ValueError(f"Unknown head_type: {decision_config.head_type}")

        @classmethod
        def from_hf_pretrained(
            cls,
            model_id_or_path: str | Path,
            decision_config: DecisionConfig | None = None,
            *,
            trust_remote_code: bool = True,
            **hf_kwargs: Any,
        ) -> "TypedDecisionModel":
            from transformers import AutoConfig, AutoModel

            path = Path(model_id_or_path)
            cfg_file = path / "decision_config.json"
            joint_head_path = path / "joint_head.safetensors"
            joint_cfg_path = path / "joint_head_config.json"
            if decision_config is None and cfg_file.exists():
                decision_config = DecisionConfig.from_dict(json.loads(cfg_file.read_text(encoding="utf-8")))

            hf_cfg = AutoConfig.from_pretrained(model_id_or_path, trust_remote_code=trust_remote_code)
            spec = inspect_hf_model_config(hf_cfg)
            if decision_config is None and joint_head_path.exists():
                jh_cfg = json.loads(joint_cfg_path.read_text(encoding="utf-8")) if joint_cfg_path.exists() else {}
                decision_config = DecisionConfig(
                    backbone_id=str(model_id_or_path),
                    model_type=spec.model_type,
                    sequence="tree",
                    head_type="native_cosine",
                    head_width=int(jh_cfg.get("width", 512)),
                    scalar_mix_stride=spec.recommended_scalar_mix_stride,
                    allow_state_to_single_q=False,
                    max_seq_len=min(4096, spec.native_max_context),
                    pad_multiple=64,
                )
            elif decision_config is None:
                decision_config = DecisionConfig(
                    backbone_id=str(model_id_or_path),
                    model_type=spec.model_type,
                    sequence=spec.default_sequence_mode,
                    head_type=spec.default_head_type,
                    scalar_mix_stride=spec.recommended_scalar_mix_stride,
                    max_seq_len=min(4096, spec.native_max_context),
                )

            # Enforce FP32 master weight loading for UltraBERT and sensitive encoders
            if spec.require_fp32_master_weights:
                hf_kwargs.setdefault("torch_dtype", torch.float32)
            # Ensure 4D SDPA masks preserve exact sibling isolation (FlashAttn ignores arbitrary 4D tree masks)
            if spec.model_type == "ultrabert":
                hf_kwargs.setdefault("attn_implementation", "sdpa")

            backbone = AutoModel.from_pretrained(
                model_id_or_path, config=hf_cfg, trust_remote_code=trust_remote_code, **hf_kwargs
            )
            model = cls(backbone=backbone, decision_config=decision_config, backbone_spec=spec)

            head_path = path / "decision_head.pt"
            if head_path.exists():
                model.head.load_state_dict(torch.load(head_path, map_location="cpu"))
            elif isinstance(model.head, NativeJointCosineHead) and joint_head_path.exists():
                from safetensors.torch import load_file

                model.head.load_state_dict(load_file(str(joint_head_path)), strict=True)
            return model

        def save_pretrained(self, save_dir: str | Path) -> None:
            out = Path(save_dir)
            out.mkdir(parents=True, exist_ok=True)
            if hasattr(self.backbone, "save_pretrained"):
                self.backbone.save_pretrained(out)
            torch.save(self.head.state_dict(), out / "decision_head.pt")
            if isinstance(self.head, NativeJointCosineHead):
                from safetensors.torch import save_file

                head_sd = {k: v.detach().cpu().contiguous() for k, v in self.head.state_dict().items()}
                save_file(head_sd, str(out / "joint_head.safetensors"))
                jh_cfg = {
                    "kind": "cosine",
                    "hidden_size": self.head.hidden_size,
                    "width": self.head.width,
                    "scale": round(float(self.head.logit_scale.detach().exp().item()), 6),
                }
                (out / "joint_head_config.json").write_text(json.dumps(jh_cfg, indent=2), encoding="utf-8")
            (out / "decision_config.json").write_text(
                json.dumps(self.decision_config.to_dict(), indent=2), encoding="utf-8"
            )

        def _forward_backbone_tree(
            self,
            input_ids: torch.Tensor,          # [B, L] long
            pos_ids: torch.Tensor,            # [B, L] long
            global_bool_mask: torch.Tensor,   # [B, L, L] bool
            local_bool_mask: torch.Tensor | None = None,  # [B, L, L] bool
            *,
            use_bf16_autocast: bool = True,
        ) -> torch.Tensor:
            """
            Runs a batch `[B, L]` through any supported HF backbone under FP32 master weights
            + optional BF16 CUDA autocast, preserving exact Prefix-Tree global + local window masks
            and shared logical `pos_ids`. Returns FP32 hidden states `[B, L, H]`.
            """
            B, L = input_ids.shape
            device = input_ids.device
            need_all_layers = isinstance(self.head, HybridSetAttentionHead) and self.head.use_scalar_mix
            autocast_enabled = use_bf16_autocast and device.type == "cuda"

            # Guarantee every PAD row has at least a self-loop so SDPA softmax never sees all -inf
            eye = torch.eye(L, dtype=torch.bool, device=device).unsqueeze(0)
            g_safe = global_bool_mask | ((~global_bool_mask.any(dim=-1, keepdim=True)) & eye)
            if local_bool_mask is not None:
                l_safe = local_bool_mask | ((~local_bool_mask.any(dim=-1, keepdim=True)) & eye)
            else:
                l_safe = g_safe

            b_cfg = getattr(self.backbone, "config", None)
            is_native_ultrabert = (
                getattr(b_cfg, "model_type", "") == "ultrabert"
                and hasattr(self.backbone, "embed_tokens")
                and hasattr(self.backbone, "layers")
                and hasattr(self.backbone, "rotary_emb")
                and hasattr(self.backbone, "norm")
            )

            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=autocast_enabled):
                if is_native_ultrabert:
                    hidden_states = self.backbone.embed_tokens(input_ids)
                    min_val = torch.finfo(hidden_states.dtype).min
                    g_add = torch.where(g_safe, 0.0, min_val).to(hidden_states.dtype).unsqueeze(1)
                    l_add = torch.where(l_safe, 0.0, min_val).to(hidden_states.dtype).unsqueeze(1)
                    mask_by_win = {None: g_add}
                    windows = list(getattr(b_cfg, "attention_windows", []))
                    for w in set(windows):
                        if w is not None:
                            mask_by_win[w] = l_add

                    rope_thetas = list(getattr(b_cfg, "rope_theta", []))
                    pos_embs = {}
                    for base in set(rope_thetas):
                        key = str(base).replace(".", "_")
                        if key not in self.backbone.rotary_emb:
                            key = str(float(base)).replace(".", "_")
                        pos_embs[base] = self.backbone.rotary_emb[key](hidden_states, pos_ids)

                    all_hidden: list[torch.Tensor] = []
                    n_layers = int(getattr(b_cfg, "num_hidden_layers", len(self.backbone.layers)))
                    for i, decoder_layer in enumerate(self.backbone.layers[:n_layers]):
                        win = windows[i] if i < len(windows) else None
                        layer_mask = mask_by_win.get(win, l_add if win is not None else g_add)
                        layer_kwargs: dict[str, Any] = {
                            "attention_mask": layer_mask,
                            "position_ids": pos_ids,
                        }
                        if i < len(rope_thetas) and rope_thetas[i] in pos_embs:
                            layer_kwargs["position_embeddings"] = pos_embs[rope_thetas[i]]
                        if win is not None:
                            layer_kwargs["sliding_window"] = win
                        hidden_states = decoder_layer(hidden_states, **layer_kwargs)
                        if need_all_layers:
                            all_hidden.append(hidden_states)

                    hidden_states = self.backbone.norm(hidden_states)
                    if need_all_layers and all_hidden:
                        all_hidden[-1] = hidden_states
                        assert isinstance(self.head, HybridSetAttentionHead) and self.head.scalar_mix is not None
                        return self.head.scalar_mix(tuple(all_hidden)).float()
                    return hidden_states.float()

                # Generic HF AutoModel fallback
                outputs = self.backbone(
                    input_ids=input_ids,
                    position_ids=pos_ids,
                    attention_mask=g_safe.unsqueeze(1),
                    output_hidden_states=need_all_layers,
                    return_dict=True,
                )

            if need_all_layers and outputs.hidden_states is not None:
                assert isinstance(self.head, HybridSetAttentionHead) and self.head.scalar_mix is not None
                return self.head.scalar_mix(outputs.hidden_states).float()
            return outputs.last_hidden_state.float()

        def forward_tree_batch(
            self,
            batch: dict[str, torch.Tensor],
            *,
            use_bf16_autocast: bool = True,
        ) -> torch.Tensor:
            """
            End-to-end differentiable forward pass for a padded batch of single-question Prefix-Tree
            sequences. Pools question + option spans cleanly in FP32 and returns logits `[B, max_K]`.
            """
            hidden = self._forward_backbone_tree(
                batch["input_ids"],
                batch["pos_ids"],
                batch["global_mask"],
                batch.get("local_mask"),
                use_bf16_autocast=use_bf16_autocast,
            )  # [B, L, H] float32
            B, _, H = hidden.shape
            q_mask = batch["q_token_mask"].bool()          # [B, L]
            opt_masks = batch["opt_token_masks"].bool()    # [B, K, L]
            opt_valid = batch["opt_valid"].bool()          # [B, K]

            if isinstance(self.head, HybridSetAttentionHead):
                scale = 1.0 / math.sqrt(H)
                q_scores = torch.matmul(hidden, self.head.span_pool.q_query.float()) * scale  # [B, L]
                q_has = q_mask.any(dim=-1, keepdim=True)
                q_scores = q_scores.masked_fill(~q_mask & q_has, -1e9)
                q_attn = F.softmax(q_scores, dim=-1) * q_mask.float()
                q_vecs = torch.bmm(q_attn.unsqueeze(1), hidden).squeeze(1)

                o_scores = torch.matmul(hidden, self.head.span_pool.o_query.float()) * scale  # [B, L]
                o_scores_bk = o_scores.unsqueeze(1).expand(-1, opt_masks.size(1), -1)         # [B, K, L]
                o_has = opt_masks.any(dim=-1, keepdim=True)
                o_scores_bk = o_scores_bk.masked_fill(~opt_masks & o_has, -1e9)
                o_attn = F.softmax(o_scores_bk, dim=-1) * opt_masks.float()
                o_vecs = torch.bmm(o_attn, hidden)                                            # [B, K, H]
            else:
                qm = q_mask.float().unsqueeze(-1)
                q_vecs = (hidden * qm).sum(dim=1) / qm.sum(dim=1).clamp_min(1.0)
                om = opt_masks.float()
                o_vecs = torch.bmm(om, hidden) / om.sum(dim=-1, keepdim=True).clamp_min(1.0)

            return self.head.score_pooled(
                q_vecs,
                o_vecs,
                opt_valid,
                batch["q_types"].long(),
                batch["q_num_opts"].long(),
            )

        def encode_tree_sequence(
            self,
            seq: PackedTreeSequence,
            *,
            device: torch.device,
            is_causal: bool | None = None,
            local_window_radius: int | None = None,
            allow_state_to_single_q: bool | None = None,
            global_bool_mask: torch.Tensor | None = None,
            local_bool_mask: torch.Tensor | None = None,
            use_bf16_autocast: bool = True,
        ) -> torch.Tensor:
            """
            Runs a single packed Prefix-Tree sequence through the HF backbone using shared
            logical `position_ids` and exact global + local 4D tree masks. Returns `[L, H]` float32.
            """
            input_ids = torch.as_tensor(seq.input_ids, dtype=torch.long, device=device).unsqueeze(0)
            pos_ids = torch.as_tensor(seq.logical_pos, dtype=torch.long, device=device).unsqueeze(0)
            causal_flag = (
                (self.decision_config.sequence == "tree_causal" or self.backbone_spec.is_causal)
                if is_causal is None
                else bool(is_causal)
            )
            allow_s2q = (
                self.decision_config.allow_state_to_single_q
                if allow_state_to_single_q is None
                else bool(allow_state_to_single_q)
            )
            loc_rad = self.backbone_spec.local_window_radius if local_window_radius is None else local_window_radius

            g_bool = (
                global_bool_mask
                if global_bool_mask is not None
                else torch.as_tensor(
                    build_dense_tree_mask_np(
                        seq,
                        is_causal=causal_flag,
                        local_window_radius=None,
                        allow_state_to_single_q=allow_s2q,
                    ),
                    dtype=torch.bool,
                    device=device,
                ).unsqueeze(0)
            )
            if local_bool_mask is not None:
                l_bool: torch.Tensor | None = local_bool_mask
            elif loc_rad is not None:
                l_bool = torch.as_tensor(
                    build_dense_tree_mask_np(
                        seq,
                        is_causal=causal_flag,
                        local_window_radius=loc_rad,
                        allow_state_to_single_q=allow_s2q,
                    ),
                    dtype=torch.bool,
                    device=device,
                ).unsqueeze(0)
            else:
                l_bool = None

            return self._forward_backbone_tree(
                input_ids,
                pos_ids,
                g_bool,
                l_bool,
                use_bf16_autocast=use_bf16_autocast,
            )[0]

        def _pool_question_and_options(
            self,
            hidden: torch.Tensor,
            q_span: tuple[int, int],
            opt_spans: Sequence[tuple[int, int]],
        ) -> tuple[torch.Tensor, torch.Tensor]:
            if isinstance(self.head, HybridSetAttentionHead):
                q_vec = self.head.span_pool.pool_spans(hidden, [q_span], role="question")[0]
                o_vecs = self.head.span_pool.pool_spans(hidden, opt_spans, role="option")
                return q_vec, o_vecs
            qs, qe = q_span
            q_vec = hidden[qs:qe].mean(dim=0)
            o_vecs = torch.stack([hidden[os_:oe_].mean(dim=0) for os_, oe_ in opt_spans], dim=0)
            return q_vec, o_vecs

        @torch.no_grad()
        def score_tree_sequence(
            self,
            seq: PackedTreeSequence,
            q_types: Sequence[int],
            *,
            device: torch.device,
            is_causal: bool | None = None,
            local_window_radius: int | None = None,
            allow_state_to_single_q: bool | None = None,
            global_bool_mask: torch.Tensor | None = None,
            local_bool_mask: torch.Tensor | None = None,
            use_bf16_autocast: bool = True,
        ) -> list[torch.Tensor]:
            """Scores all questions inside a single or multi-question `PackedTreeSequence` cleanly."""
            if len(seq.question_spans) != len(q_types):
                raise ValueError("q_types length must match seq.question_spans length")
            hidden = self.encode_tree_sequence(
                seq,
                device=device,
                is_causal=is_causal,
                local_window_radius=local_window_radius,
                allow_state_to_single_q=allow_state_to_single_q,
                global_bool_mask=global_bool_mask,
                local_bool_mask=local_bool_mask,
                use_bf16_autocast=use_bf16_autocast,
            )
            out: list[torch.Tensor] = []
            for q_span, o_spans, qt in zip(seq.question_spans, seq.option_spans, q_types):
                q_vec, o_vecs = self._pool_question_and_options(hidden, q_span, o_spans)
                k = len(o_spans)
                opt_mask = torch.ones((1, k), dtype=torch.bool, device=device)
                qt_t = torch.tensor([int(qt)], dtype=torch.long, device=device)
                kn_t = torch.tensor([k], dtype=torch.long, device=device)
                logits = self.head.score_pooled(q_vec.unsqueeze(0), o_vecs.unsqueeze(0), opt_mask, qt_t, kn_t)
                out.append(logits[0])
            return out

        @torch.no_grad()
        def score_single_question_sliced(
            self,
            state_ids: Sequence[int],
            question_ids: Sequence[int],
            option_ids: Sequence[Sequence[int]],
            q_type_id: int,
            *,
            max_options_per_chunk: int = 32,
            device: torch.device,
            use_bf16_autocast: bool = True,
        ) -> torch.Tensor:
            """
            Exact backbone-pass option slicing for massive menus (e.g. 150-255 options):
            encodes `(State, Question)` + option chunks independently, pools all K option
            vectors, then runs ONE single head/SAB pass across all K options.
            """
            chunks = slice_option_chunks(option_ids, max_options_per_chunk=max_options_per_chunk)
            q_vec: torch.Tensor | None = None
            pooled_opts: list[torch.Tensor] = []

            for _, chunk_opts in chunks:
                seq = build_prefix_tree_sequence(
                    state_ids=state_ids,
                    question_ids_list=[question_ids],
                    option_ids_nested=[chunk_opts],
                    max_seq_len=self.decision_config.max_seq_len,
                    pad_multiple=self.decision_config.pad_multiple,
                )
                hidden = self.encode_tree_sequence(seq, device=device, use_bf16_autocast=use_bf16_autocast)
                if isinstance(self.head, HybridSetAttentionHead):
                    if q_vec is None:
                        q_vec = self.head.span_pool.pool_spans(hidden, [seq.question_spans[0]], role="question")[0]
                    chunk_o = self.head.span_pool.pool_spans(hidden, seq.option_spans[0], role="option")
                else:
                    qs, qe = seq.question_spans[0]
                    if q_vec is None:
                        q_vec = hidden[qs:qe].mean(dim=0)
                    chunk_o = torch.stack([hidden[os:oe].mean(dim=0) for os, oe in seq.option_spans[0]], dim=0)
                pooled_opts.append(chunk_o)

            assert q_vec is not None
            all_o = torch.cat(pooled_opts, dim=0).unsqueeze(0)  # [1, K, H]
            K = all_o.size(1)
            opt_mask = torch.ones((1, K), dtype=torch.bool, device=device)
            q_types = torch.tensor([q_type_id], dtype=torch.long, device=device)
            q_num_opts = torch.tensor([K], dtype=torch.long, device=device)
            logits = self.head.score_pooled(q_vec.unsqueeze(0), all_o, opt_mask, q_types, q_num_opts)
            return logits[0]
