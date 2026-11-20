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

    from testforge.modeling.heads import CosineSpanHead, HybridSetAttentionHead, LMHeadLogprobReadout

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
                self.head = CosineSpanHead(hidden_size=hidden_size, width=decision_config.head_width)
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
            if decision_config is None and cfg_file.exists():
                decision_config = DecisionConfig.from_dict(json.loads(cfg_file.read_text(encoding="utf-8")))

            hf_cfg = AutoConfig.from_pretrained(model_id_or_path, trust_remote_code=trust_remote_code)
            spec = inspect_hf_model_config(hf_cfg)
            if decision_config is None:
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

            backbone = AutoModel.from_pretrained(
                model_id_or_path, config=hf_cfg, trust_remote_code=trust_remote_code, **hf_kwargs
            )
            model = cls(backbone=backbone, decision_config=decision_config, backbone_spec=spec)

            head_path = path / "decision_head.pt"
            if head_path.exists():
                model.head.load_state_dict(torch.load(head_path, map_location="cpu"))
            return model

        def save_pretrained(self, save_dir: str | Path) -> None:
            out = Path(save_dir)
            out.mkdir(parents=True, exist_ok=True)
            if hasattr(self.backbone, "save_pretrained"):
                self.backbone.save_pretrained(out)
            torch.save(self.head.state_dict(), out / "decision_head.pt")
            (out / "decision_config.json").write_text(
                json.dumps(self.decision_config.to_dict(), indent=2), encoding="utf-8"
            )

        def encode_tree_sequence(
            self,
            seq: PackedTreeSequence,
            *,
            device: torch.device,
            use_bf16_autocast: bool = True,
        ) -> torch.Tensor:
            """
            Runs a single packed Prefix-Tree sequence through the HF backbone using shared
            logical `position_ids` and exact 4D tree attention mask (with BF16 autocast on CUDA).
            Returns FP32 mixed token hidden states `[L, H]`.
            """
            input_ids = torch.as_tensor(seq.input_ids, dtype=torch.long, device=device).unsqueeze(0)
            pos_ids = torch.as_tensor(seq.logical_pos, dtype=torch.long, device=device).unsqueeze(0)
            is_causal = self.decision_config.sequence == "tree_causal" or self.backbone_spec.is_causal

            bool_mask = build_dense_tree_mask_np(
                seq,
                is_causal=is_causal,
                local_window_radius=None,  # Global mask; local layers apply logical window inside backbone hook
                allow_state_to_single_q=self.decision_config.allow_state_to_single_q,
            )
            # Additive 4D attention mask `[1, 1, L, L]` compatible with HF SDPA implementations
            attn_mask = torch.as_tensor(bool_mask, dtype=torch.bool, device=device)[None, None, :, :]
            need_all_layers = isinstance(self.head, HybridSetAttentionHead) and self.head.use_scalar_mix

            autocast_enabled = use_bf16_autocast and device.type == "cuda"
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=autocast_enabled):
                outputs = self.backbone(
                    input_ids=input_ids,
                    position_ids=pos_ids,
                    attention_mask=attn_mask,
                    output_hidden_states=need_all_layers,
                    return_dict=True,
                )

            if need_all_layers and outputs.hidden_states is not None:
                assert isinstance(self.head, HybridSetAttentionHead) and self.head.scalar_mix is not None
                return self.head.scalar_mix(outputs.hidden_states)[0].float()
            return outputs.last_hidden_state[0].float()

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
