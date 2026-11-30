"""Universal Hugging Face Backbone Adapter Registry for Typed Decision Models.

Maps any Hugging Face `model_type` or `AutoConfig`-like dict into a validated `BackboneSpec`
covering sequence topology, attention masking backend, local/global window geometry,
precision policy, readout head, and safe optimization defaults.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from enum import Enum
from typing import Any, Literal


class BackboneFamily(str, Enum):
    HYBRID_ROPE_ENCODER = "hybrid_rope_encoder"
    GLOBAL_ROPE_ENCODER = "global_rope_encoder"
    REL_OR_ABS_ENCODER = "rel_or_abs_encoder"
    CAUSAL_DECODER = "causal_decoder"
    SLIDING_CAUSAL_DECODER = "sliding_causal_decoder"


@dataclass(frozen=True)
class BackboneSpec:
    model_type: str
    family: BackboneFamily
    is_causal: bool
    position_encoding: Literal["rope", "relative_bias", "absolute"]
    default_sequence_mode: Literal["tree", "tree_causal", "lm_head", "sequential"]
    default_head_type: Literal["hybrid_sab", "cosine", "lm_head"]
    attention_backend: Literal["flex_or_sdpa", "sdpa_4d"]
    local_window_radius: int | None  # Half-window radius (e.g., 128 for UltraBERT ±128)
    global_layer_every: int | None   # e.g., 3 for UltraBERT/ModernBERT 2:1 local:global
    native_max_context: int
    require_fp32_master_weights: bool
    supports_kv_state_cache: bool
    supports_mlm_scoring: bool
    # Recommended optimization defaults
    recommended_enc_lr: float
    recommended_head_lr: float
    recommended_llrd: float
    recommended_enc_wd: float
    recommended_scalar_mix_stride: int
    # Layer attribute paths for LLRD & un-fused Muon hooks
    layer_name_hint: str
    notes: str = ""

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["family"] = self.family.value
        return d


# Canonical adapter table covering all major suitable HF text architectures
_REGISTRY: dict[str, BackboneSpec] = {
    # 1. Hybrid Local-Global RoPE Bidirectional Encoders
    "ultrabert": BackboneSpec(
        model_type="ultrabert",
        family=BackboneFamily.HYBRID_ROPE_ENCODER,
        is_causal=False,
        position_encoding="rope",
        default_sequence_mode="tree",
        default_head_type="hybrid_sab",
        attention_backend="flex_or_sdpa",
        local_window_radius=128,
        global_layer_every=3,
        native_max_context=32768,
        require_fp32_master_weights=True,
        supports_kv_state_cache=False,
        supports_mlm_scoring=True,
        recommended_enc_lr=1.2e-5,
        recommended_head_lr=1.2e-4,
        recommended_llrd=0.94,
        recommended_enc_wd=0.10,
        recommended_scalar_mix_stride=1,
        layer_name_hint="encoder.layers",
        notes=(
            "UltraBERT-150M/380M (and reranker/embed inits): 2:1 local (±128) / global RoPE. "
            "Must keep FP32 master weights under BF16 autocast (UltraBERT-JEV Sec 5.3). "
            "Use default 5% classification-distilled head if enabling MLM scoring."
        ),
    ),
    "modernbert": BackboneSpec(
        model_type="modernbert",
        family=BackboneFamily.HYBRID_ROPE_ENCODER,
        is_causal=False,
        position_encoding="rope",
        default_sequence_mode="tree",
        default_head_type="hybrid_sab",
        attention_backend="flex_or_sdpa",
        local_window_radius=64,
        global_layer_every=3,
        native_max_context=8192,
        require_fp32_master_weights=True,
        supports_kv_state_cache=False,
        supports_mlm_scoring=True,
        recommended_enc_lr=2.5e-5,
        recommended_head_lr=1.5e-4,
        recommended_llrd=0.95,
        recommended_enc_wd=0.05,
        recommended_scalar_mix_stride=1,
        layer_name_hint="layers",
        notes="ModernBERT / Ettin encoders: 2:1 local (±64) / global RoPE, 8K native context.",
    ),
    "ettin": BackboneSpec(
        model_type="ettin",
        family=BackboneFamily.HYBRID_ROPE_ENCODER,
        is_causal=False,
        position_encoding="rope",
        default_sequence_mode="tree",
        default_head_type="hybrid_sab",
        attention_backend="flex_or_sdpa",
        local_window_radius=64,
        global_layer_every=3,
        native_max_context=8192,
        require_fp32_master_weights=True,
        supports_kv_state_cache=False,
        supports_mlm_scoring=True,
        recommended_enc_lr=2.5e-5,
        recommended_head_lr=1.5e-4,
        recommended_llrd=0.95,
        recommended_enc_wd=0.05,
        recommended_scalar_mix_stride=1,
        layer_name_hint="layers",
        notes="Ettin ModernBERT-family bidirectional encoder.",
    ),
    # 2. Full-Attention RoPE Bidirectional Encoders
    "neobert": BackboneSpec(
        model_type="neobert",
        family=BackboneFamily.GLOBAL_ROPE_ENCODER,
        is_causal=False,
        position_encoding="rope",
        default_sequence_mode="tree",
        default_head_type="hybrid_sab",
        attention_backend="flex_or_sdpa",
        local_window_radius=None,
        global_layer_every=1,
        native_max_context=4096,
        require_fp32_master_weights=True,
        supports_kv_state_cache=False,
        supports_mlm_scoring=True,
        recommended_enc_lr=2.0e-5,
        recommended_head_lr=1.5e-4,
        recommended_llrd=0.95,
        recommended_enc_wd=0.05,
        recommended_scalar_mix_stride=1,
        layer_name_hint="transformer_encoder",
        notes="NeoBERT full-attention RoPE encoder.",
    ),
    "eurobert": BackboneSpec(
        model_type="eurobert",
        family=BackboneFamily.GLOBAL_ROPE_ENCODER,
        is_causal=False,
        position_encoding="rope",
        default_sequence_mode="tree",
        default_head_type="hybrid_sab",
        attention_backend="flex_or_sdpa",
        local_window_radius=None,
        global_layer_every=1,
        native_max_context=8192,
        require_fp32_master_weights=True,
        supports_kv_state_cache=False,
        supports_mlm_scoring=True,
        recommended_enc_lr=2.0e-5,
        recommended_head_lr=1.5e-4,
        recommended_llrd=0.95,
        recommended_enc_wd=0.05,
        recommended_scalar_mix_stride=1,
        layer_name_hint="layers",
        notes="EuroBERT multilingual RoPE encoder (8K context).",
    ),
    "nomic_bert": BackboneSpec(
        model_type="nomic_bert",
        family=BackboneFamily.GLOBAL_ROPE_ENCODER,
        is_causal=False,
        position_encoding="rope",
        default_sequence_mode="tree",
        default_head_type="hybrid_sab",
        attention_backend="flex_or_sdpa",
        local_window_radius=None,
        global_layer_every=1,
        native_max_context=8192,
        require_fp32_master_weights=True,
        supports_kv_state_cache=False,
        supports_mlm_scoring=False,
        recommended_enc_lr=2.0e-5,
        recommended_head_lr=1.5e-4,
        recommended_llrd=0.95,
        recommended_enc_wd=0.05,
        recommended_scalar_mix_stride=1,
        layer_name_hint="encoder.layers",
        notes="NomicBERT RoPE encoder.",
    ),
    "new": BackboneSpec(
        model_type="new",
        family=BackboneFamily.GLOBAL_ROPE_ENCODER,
        is_causal=False,
        position_encoding="rope",
        default_sequence_mode="tree",
        default_head_type="hybrid_sab",
        attention_backend="flex_or_sdpa",
        local_window_radius=None,
        global_layer_every=1,
        native_max_context=8192,
        require_fp32_master_weights=True,
        supports_kv_state_cache=False,
        supports_mlm_scoring=False,
        recommended_enc_lr=2.0e-5,
        recommended_head_lr=1.5e-4,
        recommended_llrd=0.95,
        recommended_enc_wd=0.05,
        recommended_scalar_mix_stride=1,
        layer_name_hint="encoder.layer",
        notes="Alibaba GTE-multilingual / GTE-large-en-v1.5 RoPE encoder (`model_type='new'`).",
    ),
    "nandi_encoder": BackboneSpec(
        model_type="nandi_encoder",
        family=BackboneFamily.GLOBAL_ROPE_ENCODER,
        is_causal=False,
        position_encoding="rope",
        default_sequence_mode="tree",
        default_head_type="hybrid_sab",
        attention_backend="sdpa_4d",
        local_window_radius=None,
        global_layer_every=1,
        native_max_context=16384,
        require_fp32_master_weights=True,
        supports_kv_state_cache=False,
        supports_mlm_scoring=True,
        recommended_enc_lr=2.0e-5,
        recommended_head_lr=1.5e-4,
        recommended_llrd=0.95,
        recommended_enc_wd=0.05,
        recommended_scalar_mix_stride=2,
        layer_name_hint="layers",
        notes=(
            "FrontiersMind NandiBERT / EmbeddingNandi bidirectional RoPE GQA encoder "
            "(28L x 768, 6Q/2KV, QK-norm, SwiGLU, rank-192 factorized 100K vocab, 16K ctx; SDPA only)."
        ),
    ),
    # 3. Relative-Bias / Absolute-Position Encoders
    "deberta-v2": BackboneSpec(
        model_type="deberta-v2",
        family=BackboneFamily.REL_OR_ABS_ENCODER,
        is_causal=False,
        position_encoding="relative_bias",
        default_sequence_mode="tree",
        default_head_type="hybrid_sab",
        attention_backend="sdpa_4d",
        local_window_radius=None,
        global_layer_every=1,
        native_max_context=1536,
        require_fp32_master_weights=True,
        supports_kv_state_cache=False,
        supports_mlm_scoring=True,
        recommended_enc_lr=2.0e-5,
        recommended_head_lr=1.5e-4,
        recommended_llrd=0.92,
        recommended_enc_wd=0.01,
        recommended_scalar_mix_stride=1,
        layer_name_hint="encoder.layer",
        notes=(
            "DeBERTa-v2/v3 uses disentangled relative position biases (not RoPE). "
            "Must compute relative-distance matrix from shared logical_pos and use 4D additive mask."
        ),
    ),
    "roberta": BackboneSpec(
        model_type="roberta",
        family=BackboneFamily.REL_OR_ABS_ENCODER,
        is_causal=False,
        position_encoding="absolute",
        default_sequence_mode="tree",
        default_head_type="hybrid_sab",
        attention_backend="sdpa_4d",
        local_window_radius=None,
        global_layer_every=1,
        native_max_context=512,
        require_fp32_master_weights=True,
        supports_kv_state_cache=False,
        supports_mlm_scoring=True,
        recommended_enc_lr=2.0e-5,
        recommended_head_lr=1.5e-4,
        recommended_llrd=0.92,
        recommended_enc_wd=0.01,
        recommended_scalar_mix_stride=1,
        layer_name_hint="encoder.layer",
        notes="RoBERTa / BGE-en: absolute position embeddings accept shared logical position_ids directly.",
    ),
    "xlm-roberta": BackboneSpec(
        model_type="xlm-roberta",
        family=BackboneFamily.REL_OR_ABS_ENCODER,
        is_causal=False,
        position_encoding="absolute",
        default_sequence_mode="tree",
        default_head_type="hybrid_sab",
        attention_backend="sdpa_4d",
        local_window_radius=None,
        global_layer_every=1,
        native_max_context=8192,
        require_fp32_master_weights=True,
        supports_kv_state_cache=False,
        supports_mlm_scoring=True,
        recommended_enc_lr=2.0e-5,
        recommended_head_lr=1.5e-4,
        recommended_llrd=0.92,
        recommended_enc_wd=0.01,
        recommended_scalar_mix_stride=1,
        layer_name_hint="encoder.layer",
        notes="XLM-RoBERTa / BGE-M3 / BGE-Reranker-v2-M3 (8K context on BGE-M3 variants).",
    ),
    "bert": BackboneSpec(
        model_type="bert",
        family=BackboneFamily.REL_OR_ABS_ENCODER,
        is_causal=False,
        position_encoding="absolute",
        default_sequence_mode="tree",
        default_head_type="hybrid_sab",
        attention_backend="sdpa_4d",
        local_window_radius=None,
        global_layer_every=1,
        native_max_context=512,
        require_fp32_master_weights=True,
        supports_kv_state_cache=False,
        supports_mlm_scoring=True,
        recommended_enc_lr=2.5e-5,
        recommended_head_lr=1.5e-4,
        recommended_llrd=0.92,
        recommended_enc_wd=0.01,
        recommended_scalar_mix_stride=1,
        layer_name_hint="encoder.layer",
        notes="Classic BERT / MiniLM / BGE-small/base/large.",
    ),
    "electra": BackboneSpec(
        model_type="electra",
        family=BackboneFamily.REL_OR_ABS_ENCODER,
        is_causal=False,
        position_encoding="absolute",
        default_sequence_mode="tree",
        default_head_type="hybrid_sab",
        attention_backend="sdpa_4d",
        local_window_radius=None,
        global_layer_every=1,
        native_max_context=512,
        require_fp32_master_weights=True,
        supports_kv_state_cache=False,
        supports_mlm_scoring=False,
        recommended_enc_lr=3.0e-5,
        recommended_head_lr=1.5e-4,
        recommended_llrd=0.90,
        recommended_enc_wd=0.01,
        recommended_scalar_mix_stride=1,
        layer_name_hint="encoder.layer",
        notes="ELECTRA discriminator backbone.",
    ),
    # 4. Causal Decoders (Prefix-Tree Causal w/ KV State Reuse OR LM-Head Readout)
    "qwen2": BackboneSpec(
        model_type="qwen2",
        family=BackboneFamily.CAUSAL_DECODER,
        is_causal=True,
        position_encoding="rope",
        default_sequence_mode="tree_causal",
        default_head_type="hybrid_sab",
        attention_backend="flex_or_sdpa",
        local_window_radius=None,
        global_layer_every=1,
        native_max_context=32768,
        require_fp32_master_weights=False,
        supports_kv_state_cache=True,
        supports_mlm_scoring=False,
        recommended_enc_lr=1.0e-5,
        recommended_head_lr=1.0e-4,
        recommended_llrd=0.95,
        recommended_enc_wd=0.05,
        recommended_scalar_mix_stride=2,
        layer_name_hint="model.layers",
        notes="Qwen2/2.5 causal decoder: supports tree_causal (KV-cacheable State) or lm_head readout.",
    ),
    "qwen3": BackboneSpec(
        model_type="qwen3",
        family=BackboneFamily.CAUSAL_DECODER,
        is_causal=True,
        position_encoding="rope",
        default_sequence_mode="tree_causal",
        default_head_type="hybrid_sab",
        attention_backend="flex_or_sdpa",
        local_window_radius=None,
        global_layer_every=1,
        native_max_context=32768,
        require_fp32_master_weights=False,
        supports_kv_state_cache=True,
        supports_mlm_scoring=False,
        recommended_enc_lr=1.0e-5,
        recommended_head_lr=1.0e-4,
        recommended_llrd=0.95,
        recommended_enc_wd=0.05,
        recommended_scalar_mix_stride=2,
        layer_name_hint="model.layers",
        notes="Qwen3 / Qwen3.5 / Qwen3-Reranker/Embed: use tree_causal at <=4B or lm_head at >=4B.",
    ),
    "qwen3_bidirectional": BackboneSpec(
        model_type="qwen3_bidirectional",
        family=BackboneFamily.GLOBAL_ROPE_ENCODER,
        is_causal=False,
        position_encoding="rope",
        default_sequence_mode="tree",
        default_head_type="hybrid_sab",
        attention_backend="sdpa_4d",
        local_window_radius=None,
        global_layer_every=1,
        native_max_context=40960,
        require_fp32_master_weights=True,
        supports_kv_state_cache=False,
        supports_mlm_scoring=False,
        recommended_enc_lr=2.0e-5,
        recommended_head_lr=1.5e-4,
        recommended_llrd=0.95,
        recommended_enc_wd=0.05,
        recommended_scalar_mix_stride=1,
        layer_name_hint="model.layers",
        notes="Bidirectional Qwen3 encoder (e.g. MongoDB/voyage-4-nano Qwen3BidirectionalModel).",
    ),
    "qwen3_moe": BackboneSpec(
        model_type="qwen3_moe",
        family=BackboneFamily.CAUSAL_DECODER,
        is_causal=True,
        position_encoding="rope",
        default_sequence_mode="lm_head",
        default_head_type="lm_head",
        attention_backend="flex_or_sdpa",
        local_window_radius=None,
        global_layer_every=1,
        native_max_context=32768,
        require_fp32_master_weights=False,
        supports_kv_state_cache=True,
        supports_mlm_scoring=False,
        recommended_enc_lr=1.0e-4,
        recommended_head_lr=1.0e-4,
        recommended_llrd=1.0,
        recommended_enc_wd=0.01,
        recommended_scalar_mix_stride=4,
        layer_name_hint="model.layers",
        notes="Qwen3 MoE (e.g. Qwen3-30B-A3B): ideal as fast CoT/logprob teacher or LoRA lm_head decider.",
    ),
    "llama": BackboneSpec(
        model_type="llama",
        family=BackboneFamily.CAUSAL_DECODER,
        is_causal=True,
        position_encoding="rope",
        default_sequence_mode="tree_causal",
        default_head_type="hybrid_sab",
        attention_backend="flex_or_sdpa",
        local_window_radius=None,
        global_layer_every=1,
        native_max_context=131072,
        require_fp32_master_weights=False,
        supports_kv_state_cache=True,
        supports_mlm_scoring=False,
        recommended_enc_lr=1.0e-5,
        recommended_head_lr=1.0e-4,
        recommended_llrd=0.95,
        recommended_enc_wd=0.05,
        recommended_scalar_mix_stride=2,
        layer_name_hint="model.layers",
        notes="Llama-3 / 3.2 / SmolLM2/3 causal decoder.",
    ),
    "phi3": BackboneSpec(
        model_type="phi3",
        family=BackboneFamily.CAUSAL_DECODER,
        is_causal=True,
        position_encoding="rope",
        default_sequence_mode="tree_causal",
        default_head_type="hybrid_sab",
        attention_backend="flex_or_sdpa",
        local_window_radius=None,
        global_layer_every=1,
        native_max_context=131072,
        require_fp32_master_weights=False,
        supports_kv_state_cache=True,
        supports_mlm_scoring=False,
        recommended_enc_lr=1.0e-5,
        recommended_head_lr=1.0e-4,
        recommended_llrd=0.95,
        recommended_enc_wd=0.05,
        recommended_scalar_mix_stride=2,
        layer_name_hint="model.layers",
        notes="Phi-3 / Phi-4-mini causal decoder (fused QKV/gate_up; un-fuse before Muon).",
    ),
    "exaone": BackboneSpec(
        model_type="exaone",
        family=BackboneFamily.CAUSAL_DECODER,
        is_causal=True,
        position_encoding="rope",
        default_sequence_mode="tree_causal",
        default_head_type="hybrid_sab",
        attention_backend="flex_or_sdpa",
        local_window_radius=None,
        global_layer_every=1,
        native_max_context=32768,
        require_fp32_master_weights=False,
        supports_kv_state_cache=True,
        supports_mlm_scoring=False,
        recommended_enc_lr=1.0e-5,
        recommended_head_lr=1.0e-4,
        recommended_llrd=0.95,
        recommended_enc_wd=0.05,
        recommended_scalar_mix_stride=2,
        layer_name_hint="transformer.h",
        notes="EXAONE-4.0 small/midsize causal decoder.",
    ),
    "granite": BackboneSpec(
        model_type="granite",
        family=BackboneFamily.CAUSAL_DECODER,
        is_causal=True,
        position_encoding="rope",
        default_sequence_mode="tree_causal",
        default_head_type="hybrid_sab",
        attention_backend="flex_or_sdpa",
        local_window_radius=None,
        global_layer_every=1,
        native_max_context=131072,
        require_fp32_master_weights=False,
        supports_kv_state_cache=True,
        supports_mlm_scoring=False,
        recommended_enc_lr=1.0e-5,
        recommended_head_lr=1.0e-4,
        recommended_llrd=0.95,
        recommended_enc_wd=0.05,
        recommended_scalar_mix_stride=2,
        layer_name_hint="model.layers",
        notes="IBM Granite causal decoder.",
    ),
    # 5. Sliding-Window Causal Decoders
    "gemma2": BackboneSpec(
        model_type="gemma2",
        family=BackboneFamily.SLIDING_CAUSAL_DECODER,
        is_causal=True,
        position_encoding="rope",
        default_sequence_mode="tree_causal",
        default_head_type="hybrid_sab",
        attention_backend="flex_or_sdpa",
        local_window_radius=4096,
        global_layer_every=2,
        native_max_context=8192,
        require_fp32_master_weights=False,
        supports_kv_state_cache=True,
        supports_mlm_scoring=False,
        recommended_enc_lr=1.0e-5,
        recommended_head_lr=1.0e-4,
        recommended_llrd=0.95,
        recommended_enc_wd=0.05,
        recommended_scalar_mix_stride=2,
        layer_name_hint="model.layers",
        notes="Gemma-2 alternating local (4096) / global causal decoder; apply sliding window on logical_pos.",
    ),
    "gemma3": BackboneSpec(
        model_type="gemma3",
        family=BackboneFamily.SLIDING_CAUSAL_DECODER,
        is_causal=True,
        position_encoding="rope",
        default_sequence_mode="tree_causal",
        default_head_type="hybrid_sab",
        attention_backend="flex_or_sdpa",
        local_window_radius=1024,
        global_layer_every=6,
        native_max_context=131072,
        require_fp32_master_weights=False,
        supports_kv_state_cache=True,
        supports_mlm_scoring=False,
        recommended_enc_lr=1.0e-5,
        recommended_head_lr=1.0e-4,
        recommended_llrd=0.95,
        recommended_enc_wd=0.05,
        recommended_scalar_mix_stride=2,
        layer_name_hint="model.layers",
        notes="Gemma-3 5:1 local (1024) / global causal decoder; enforce local window on logical_pos.",
    ),
    "mistral": BackboneSpec(
        model_type="mistral",
        family=BackboneFamily.SLIDING_CAUSAL_DECODER,
        is_causal=True,
        position_encoding="rope",
        default_sequence_mode="tree_causal",
        default_head_type="hybrid_sab",
        attention_backend="flex_or_sdpa",
        local_window_radius=4096,
        global_layer_every=1,
        native_max_context=32768,
        require_fp32_master_weights=False,
        supports_kv_state_cache=True,
        supports_mlm_scoring=False,
        recommended_enc_lr=1.0e-5,
        recommended_head_lr=1.0e-4,
        recommended_llrd=0.95,
        recommended_enc_wd=0.05,
        recommended_scalar_mix_stride=2,
        layer_name_hint="model.layers",
        notes="Mistral / Ministral sliding-window causal decoder.",
    ),
    "klm": BackboneSpec(
        model_type="klm",
        family=BackboneFamily.CAUSAL_DECODER,
        is_causal=True,
        position_encoding="rope",
        default_sequence_mode="sequential",
        default_head_type="hybrid_sab",
        attention_backend="flex_or_sdpa",
        local_window_radius=None,
        global_layer_every=4,
        native_max_context=32768,
        require_fp32_master_weights=True,
        supports_kv_state_cache=False,
        supports_mlm_scoring=False,
        recommended_enc_lr=1.5e-4,
        recommended_head_lr=6.0e-4,
        recommended_llrd=0.95,
        recommended_enc_wd=0.05,
        recommended_scalar_mix_stride=1,
        layer_name_hint="layers",
        notes="MinimaLabs KLM-1.6 hybrid Gated DeltaNet-2 + full-attention backbone with native FLA kernels.",
    ),
    "minimind-o": BackboneSpec(
        model_type="minimind-o",
        family=BackboneFamily.CAUSAL_DECODER,
        is_causal=True,
        position_encoding="rope",
        default_sequence_mode="tree_causal",
        default_head_type="hybrid_sab",
        attention_backend="sdpa_4d",
        local_window_radius=None,
        global_layer_every=1,
        native_max_context=32768,
        require_fp32_master_weights=True,
        supports_kv_state_cache=True,
        supports_mlm_scoring=False,
        recommended_enc_lr=8.0e-5,
        recommended_head_lr=4.0e-4,
        recommended_llrd=0.92,
        recommended_enc_wd=0.05,
        recommended_scalar_mix_stride=1,
        layer_name_hint="layers",
        notes=(
            "MiniMind-3o Thinker backbone (8L x 768, 8Q/4KV, head_dim=96, QK-norm, SwiGLU, 32K RoPE). "
            "Supports causal tree_causal and optional bidirectional mode via use_bidirectional_attention=True."
        ),
    ),
}

_ALIASES: dict[str, str] = {
    "ultra_bert": "ultrabert",
    "ultrabert-150m": "ultrabert",
    "ultrabert-380m": "ultrabert",
    "modern_bert": "modernbert",
    "deberta_v2": "deberta-v2",
    "deberta-v3": "deberta-v2",
    "deberta_v3": "deberta-v2",
    "xlm_roberta": "xlm-roberta",
    "bge-m3": "xlm-roberta",
    "qwen2.5": "qwen2",
    "qwen3.5": "qwen3",
    "qwen3_5": "qwen3",
    "smollm2": "llama",
    "smollm3": "llama",
    "phi4": "phi3",
    "gemma3_text": "gemma3",
    "ministral": "mistral",
    "gte": "new",
    "nandi": "nandi_encoder",
    "embeddingnandi": "nandi_encoder",
    "nandibert": "nandi_encoder",
    "minimind_o": "minimind-o",
    "minimind-3o": "minimind-o",
    "minimind3o": "minimind-o",
    "minimind": "minimind-o",
}


def resolve_backbone_spec(model_type: str) -> BackboneSpec:
    """Resolves a Hugging Face `model_type` or alias to its `BackboneSpec`."""
    key = model_type.strip().lower()
    canonical = _ALIASES.get(key, key)
    if canonical in _REGISTRY:
        return _REGISTRY[canonical]
    raise KeyError(
        f"Unsupported model_type '{model_type}'. Supported keys: {sorted(_REGISTRY.keys())}"
    )


def inspect_hf_model_config(config_or_dict: Any) -> BackboneSpec:
    """
    Accepts either a Hugging Face `PretrainedConfig` object or a plain `config.json` dict
    and derives a refined `BackboneSpec` (incorporating exact context length, sliding window,
    and large-decoder lm_head recommendation when hidden_size >= 3072).
    """
    if isinstance(config_or_dict, dict):
        cfg = config_or_dict
    else:
        cfg = config_or_dict.to_dict() if hasattr(config_or_dict, "to_dict") else vars(config_or_dict)

    raw_type = str(cfg.get("model_type") or "").strip().lower()
    if raw_type == "qwen3" and (
        bool(cfg.get("use_bidirectional_attention", False))
        or "bidirectional" in str(cfg.get("auto_map", "")).lower()
    ):
        raw_type = "qwen3_bidirectional"
    if not raw_type:
        archs = [str(a).lower() for a in (cfg.get("architectures") or [])]
        joined = " ".join(archs)
        for cand in _REGISTRY:
            if cand.replace("-", "") in joined.replace("-", ""):
                raw_type = cand
                break

    if not raw_type:
        # Generic fallback for unknown HF text models
        is_causal = bool(cfg.get("is_decoder", False)) or any(
            "forcausallm" in str(a).lower() for a in (cfg.get("architectures") or [])
        )
        return BackboneSpec(
            model_type="generic_causal" if is_causal else "generic_encoder",
            family=BackboneFamily.CAUSAL_DECODER if is_causal else BackboneFamily.GLOBAL_ROPE_ENCODER,
            is_causal=is_causal,
            position_encoding="rope",
            default_sequence_mode="tree_causal" if is_causal else "tree",
            default_head_type="hybrid_sab",
            attention_backend="sdpa_4d",
            local_window_radius=cfg.get("sliding_window"),
            global_layer_every=1,
            native_max_context=int(cfg.get("max_position_embeddings") or 4096),
            require_fp32_master_weights=not is_causal,
            supports_kv_state_cache=is_causal,
            supports_mlm_scoring=not is_causal,
            recommended_enc_lr=1.0e-5 if is_causal else 2.0e-5,
            recommended_head_lr=1.0e-4,
            recommended_llrd=0.95,
            recommended_enc_wd=0.05,
            recommended_scalar_mix_stride=2 if int(cfg.get("num_hidden_layers", 12)) > 24 else 1,
            layer_name_hint="model.layers" if is_causal else "encoder.layer",
            notes="Auto-inferred generic HF adapter; verify RoPE logical position_ids support before GPU launch.",
        )

    base = resolve_backbone_spec(raw_type)
    if base.model_type == "minimind-o" and bool(cfg.get("use_bidirectional_attention", False)):
        base = BackboneSpec(
            model_type=base.model_type,
            family=BackboneFamily.GLOBAL_ROPE_ENCODER,
            is_causal=False,
            position_encoding=base.position_encoding,
            default_sequence_mode="tree",
            default_head_type=base.default_head_type,
            attention_backend=base.attention_backend,
            local_window_radius=base.local_window_radius,
            global_layer_every=base.global_layer_every,
            native_max_context=base.native_max_context,
            require_fp32_master_weights=base.require_fp32_master_weights,
            supports_kv_state_cache=False,
            supports_mlm_scoring=base.supports_mlm_scoring,
            recommended_enc_lr=base.recommended_enc_lr,
            recommended_head_lr=base.recommended_head_lr,
            recommended_llrd=base.recommended_llrd,
            recommended_enc_wd=base.recommended_enc_wd,
            recommended_scalar_mix_stride=base.recommended_scalar_mix_stride,
            layer_name_hint=base.layer_name_hint,
            notes="MiniMind-3o Thinker in bidirectional RoPE encoder mode (use_bidirectional_attention=True).",
        )
    max_pos = int(cfg.get("max_position_embeddings") or base.native_max_context)
    num_layers = int(cfg.get("num_hidden_layers", 24))
    hidden_size = int(cfg.get("hidden_size", 768))
    local_rad = base.local_window_radius
    if isinstance(cfg.get("sliding_window"), int) and int(cfg["sliding_window"]) > 0:
        local_rad = int(cfg["sliding_window"])
    elif isinstance(cfg.get("local_attention"), int) and int(cfg["local_attention"]) > 0:
        local_rad = int(cfg["local_attention"]) // 2

    # For large causal decoders (>= ~7B, hidden_size >= 3584), prefer lm_head readout by default
    seq_mode = base.default_sequence_mode
    head_type = base.default_head_type
    if base.is_causal and hidden_size >= 3584:
        seq_mode = "lm_head"
        head_type = "lm_head"

    stride = base.recommended_scalar_mix_stride
    if num_layers >= 32:
        stride = max(stride, 2)
    if num_layers >= 48:
        stride = max(stride, 4)

    return BackboneSpec(
        model_type=base.model_type,
        family=base.family,
        is_causal=base.is_causal,
        position_encoding=base.position_encoding,
        default_sequence_mode=seq_mode,
        default_head_type=head_type,
        attention_backend=base.attention_backend,
        local_window_radius=local_rad,
        global_layer_every=base.global_layer_every,
        native_max_context=max_pos,
        require_fp32_master_weights=base.require_fp32_master_weights,
        supports_kv_state_cache=base.supports_kv_state_cache,
        supports_mlm_scoring=base.supports_mlm_scoring,
        recommended_enc_lr=base.recommended_enc_lr,
        recommended_head_lr=base.recommended_head_lr,
        recommended_llrd=base.recommended_llrd,
        recommended_enc_wd=base.recommended_enc_wd,
        recommended_scalar_mix_stride=stride,
        layer_name_hint=base.layer_name_hint,
        notes=base.notes,
    )


def list_supported_families() -> list[BackboneSpec]:
    return [spec for _, spec in sorted(_REGISTRY.items())]
