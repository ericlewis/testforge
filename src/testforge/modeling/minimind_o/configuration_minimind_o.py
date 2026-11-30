"""Configuration for native MiniMind-3o Thinker backbone in TestForge."""

from __future__ import annotations

from typing import Any

from transformers.configuration_utils import PretrainedConfig


class MiniMindOmniConfig(PretrainedConfig):
    """Configuration class for the native `minimind-o` Thinker backbone."""

    model_type = "minimind-o"

    def __init__(
        self,
        hidden_size: int = 768,
        num_hidden_layers: int = 8,
        num_attention_heads: int = 8,
        num_key_value_heads: int = 4,
        head_dim: int | None = None,
        intermediate_size: int = 2432,
        hidden_act: str = "silu",
        vocab_size: int = 6400,
        bos_token_id: int = 1,
        eos_token_id: int = 2,
        pad_token_id: int = 0,
        max_position_embeddings: int = 32768,
        rms_norm_eps: float = 1e-6,
        rope_theta: float = 1e6,
        tie_word_embeddings: bool = True,
        dropout: float = 0.0,
        flash_attn: bool = True,
        inference_rope_scaling: bool = False,
        rope_scaling: dict[str, Any] | None = None,
        use_moe: bool = False,
        num_experts: int = 4,
        num_experts_per_tok: int = 1,
        moe_intermediate_size: int = 2432,
        norm_topk_prob: bool = True,
        router_aux_loss_coef: float = 5e-4,
        num_talker_hidden_layers: int = 4,
        talker_hidden_size: int = 768,
        audio_ids: list[int] | None = None,
        audio_special_token: str = "<|audio_pad|>",
        audio_hidden_size: int = 512,
        audio_vocab_size: int = 2112,
        audio_pad_token: int = 2049,
        audio_stop_token: int = 2050,
        audio_spk_token: int = 2051,
        spk_emb_size: int = 192,
        think_end_ids: list[int] | None = None,
        image_ids: list[int] | None = None,
        image_special_token: str = "<|image_pad|>",
        image_hidden_size: int = 768,
        image_token_len: int = 64,
        bridge_layer: int | None = 3,
        use_bidirectional_attention: bool = False,
        **kwargs: Any,
    ) -> None:
        self.hidden_size = int(hidden_size)
        self.num_hidden_layers = int(num_hidden_layers)
        self.num_attention_heads = int(num_attention_heads)
        self.num_key_value_heads = int(num_key_value_heads)
        self.head_dim = int(head_dim) if head_dim is not None else (self.hidden_size // self.num_attention_heads)
        self.intermediate_size = int(intermediate_size)
        self.hidden_act = str(hidden_act)
        self.vocab_size = int(vocab_size)
        self.max_position_embeddings = int(max_position_embeddings)
        self.rms_norm_eps = float(rms_norm_eps)
        self.rope_theta = float(rope_theta)
        self.dropout = float(dropout)
        self.flash_attn = bool(flash_attn)
        self.inference_rope_scaling = bool(inference_rope_scaling)
        resolved_rope_scaling: dict[str, Any] | None
        if rope_scaling is None and self.inference_rope_scaling:
            resolved_rope_scaling = {
                "beta_fast": 32,
                "beta_slow": 1,
                "factor": 16,
                "original_max_position_embeddings": 2048,
                "attention_factor": 1.0,
                "type": "yarn",
            }
        else:
            resolved_rope_scaling = dict(rope_scaling) if rope_scaling is not None else None

        if isinstance(getattr(PretrainedConfig, "rope_scaling", None), property):
            if resolved_rope_scaling is not None:
                rp = dict(resolved_rope_scaling)
                if "rope_type" not in rp and "type" in rp:
                    rp["rope_type"] = rp["type"]
                rp.setdefault("rope_theta", self.rope_theta)
                self.rope_parameters = rp
            else:
                self.rope_parameters = None
        else:
            self.rope_scaling = resolved_rope_scaling

        # MoE fields
        self.use_moe = bool(use_moe)
        self.num_experts = int(num_experts)
        self.num_experts_per_tok = int(num_experts_per_tok)
        self.moe_intermediate_size = int(moe_intermediate_size)
        self.norm_topk_prob = bool(norm_topk_prob)
        self.router_aux_loss_coef = float(router_aux_loss_coef)

        # Omni / Talker / Audio / Vision fields from jingyaogong/minimind-3o/config.json
        self.num_talker_hidden_layers = int(num_talker_hidden_layers)
        self.talker_hidden_size = int(talker_hidden_size)
        self.audio_ids = list(audio_ids) if audio_ids is not None else [16]
        self.audio_special_token = str(audio_special_token)
        self.audio_hidden_size = int(audio_hidden_size)
        self.audio_vocab_size = int(audio_vocab_size)
        self.audio_pad_token = int(audio_pad_token)
        self.audio_stop_token = int(audio_stop_token)
        self.audio_spk_token = int(audio_spk_token)
        self.spk_emb_size = int(spk_emb_size)
        self.think_end_ids = list(think_end_ids) if think_end_ids is not None else [26, 234, 234]
        self.image_ids = list(image_ids) if image_ids is not None else [12]
        self.image_special_token = str(image_special_token)
        self.image_hidden_size = int(image_hidden_size)
        self.image_token_len = int(image_token_len)
        self.bridge_layer = int(bridge_layer) if bridge_layer is not None else max(0, self.num_hidden_layers // 2 - 1)
        self.use_bidirectional_attention = bool(use_bidirectional_attention)

        super().__init__(
            bos_token_id=bos_token_id,
            eos_token_id=eos_token_id,
            pad_token_id=pad_token_id,
            tie_word_embeddings=tie_word_embeddings,
            **kwargs,
        )


__all__ = ["MiniMindOmniConfig"]
