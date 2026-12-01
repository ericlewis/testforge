"""Weight surgery and Candle-compatible bundle builders for Herb-380M.

Converts Apache-2.0 ``vllm-sr/vela3-fast`` (``UltraBERT-380M``, ``vocab_size=49160``)
into ``Herb-380M`` (``vocab_size=49152``) with a fresh FP32
``PortableHybridSetAttentionHead`` matching ``Herb-150M`` and ``herb_serve_rs``.
"""

from __future__ import annotations

import copy
from typing import Any, Mapping

import torch

from testforge.modeling.portable_hybrid_sab_head import PortableHybridSetAttentionHead

HERB_380M_CONFIG_DEFAULTS: dict[str, Any] = {
    "model_type": "ultrabert",
    "architectures": ["UltrabertModel"],
    "num_hidden_layers": 24,
    "hidden_size": 1024,
    "intermediate_size": 3072,
    "num_attention_heads": 8,
    "num_key_value_heads": 8,
    "head_dim": 128,
    "vocab_size": 49152,
    "max_position_embeddings": 32768,
    "hidden_act": "silu",
    "rms_norm_eps": 1e-6,
    "attention_windows": [128, 128, None] * 8,
    "rope_theta": [10000.0, 10000.0, 2560000.0] * 8,
    "tie_word_embeddings": False,
}

_KNOWN_PREFIXES: tuple[str, ...] = ("encoder.", "backbone.", "enc.", "model.", "ultrabert.")

_LAYER_KEY_ALIASES: dict[str, str] = {
    "attn_norm.weight": "input_layernorm.weight",
    "mlp_norm.weight": "post_attention_layernorm.weight",
}

_EXPECTED_LAYER_SHAPES: dict[str, tuple[int, ...]] = {
    "input_layernorm.weight": (1024,),
    "post_attention_layernorm.weight": (1024,),
    "self_attn.q_proj.weight": (1024, 1024),
    "self_attn.k_proj.weight": (1024, 1024),
    "self_attn.v_proj.weight": (1024, 1024),
    "self_attn.o_proj.weight": (1024, 1024),
    "mlp.gate_proj.weight": (3072, 1024),
    "mlp.up_proj.weight": (3072, 1024),
    "mlp.down_proj.weight": (1024, 3072),
}

_VELA_HEAD_PREFIXES: tuple[str, ...] = (
    "w_p",
    "w_q",
    "w_o",
    "cls_mlp",
    "log_tau",
    "w_t",
    "w_e",
    "log_tau_span",
    "head.",
)


def _strip_known_prefixes(key: str) -> str:
    changed = True
    out = key
    while changed:
        changed = False
        for pfx in _KNOWN_PREFIXES:
            if out.startswith(pfx):
                out = out[len(pfx) :]
                changed = True
                break
    return out


def _canonicalize_layer_subkey(subkey: str) -> str:
    return _LAYER_KEY_ALIASES.get(subkey, subkey)


def _is_vela_head_key(norm_key: str) -> bool:
    return any(norm_key == pfx or norm_key.startswith(pfx + ".") or norm_key.startswith(pfx) for pfx in _VELA_HEAD_PREFIXES)


def convert_vela3_fast_state_dict(
    vela_sd: Mapping[str, torch.Tensor],
    *,
    target_vocab_size: int = 49152,
    prefix: str = "backbone.",
) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    """Converts a ``vela3-fast`` state dict to ``Herb-380M`` backbone weights.

    Handles raw ``embed_tokens.weight`` / ``layers.*`` keys as well as
    ``backbone.*`` / ``enc.*`` prefixes, slices ``embed_tokens.weight`` from
    ``49160`` (or ``>= target_vocab_size``) down to ``target_vocab_size``,
    verifies all 24 transformer layers + final ``norm.weight`` shapes strictly,
    and drops Vela's single-layer head weights.
    """
    num_layers = int(HERB_380M_CONFIG_DEFAULTS["num_hidden_layers"])
    hidden_size = int(HERB_380M_CONFIG_DEFAULTS["hidden_size"])
    if target_vocab_size <= 0:
        raise ValueError(f"target_vocab_size must be positive, got {target_vocab_size}")

    converted: dict[str, torch.Tensor] = {}
    copied_keys: list[str] = []
    dropped_keys: list[str] = []
    source_embed_shape: list[int] | None = None
    sliced_embed_shape: list[int] | None = None
    seen_canonical: set[str] = set()

    # In real vllm-sr/vela3-fast/model.safetensors, backbone keys live under `encoder.*`
    # while top-level `norm.{weight,bias}` belong to Vela's head LayerNorm — never let
    # top-level head `norm.weight` overwrite `encoder.norm.weight`!
    has_prefixed_backbone_norm = any(
        k != "norm.weight" and _strip_known_prefixes(k) == "norm.weight" for k in vela_sd
    )

    for raw_key, tensor in vela_sd.items():
        if raw_key == "norm.weight" and has_prefixed_backbone_norm:
            dropped_keys.append(raw_key)
            continue
        norm_key = _strip_known_prefixes(raw_key)

        if _is_vela_head_key(norm_key):
            dropped_keys.append(raw_key)
            continue

        if norm_key == "embed_tokens.weight":
            if tensor.ndim != 2 or tensor.shape[1] != hidden_size or tensor.shape[0] < target_vocab_size:
                raise ValueError(
                    f"Invalid embed_tokens.weight shape {tuple(tensor.shape)}; "
                    f"expected [>={target_vocab_size}, {hidden_size}]"
                )
            source_embed_shape = list(tensor.shape)
            sliced = tensor[:target_vocab_size, :].contiguous().clone()
            sliced_embed_shape = list(sliced.shape)
            out_key = f"{prefix}embed_tokens.weight"
            converted[out_key] = sliced
            copied_keys.append(out_key)
            seen_canonical.add("embed_tokens.weight")
            continue

        if norm_key == "norm.weight":
            if tuple(tensor.shape) != (hidden_size,):
                raise ValueError(
                    f"Invalid norm.weight shape {tuple(tensor.shape)}; expected ({hidden_size},)"
                )
            out_key = f"{prefix}norm.weight"
            converted[out_key] = tensor.contiguous()
            copied_keys.append(out_key)
            seen_canonical.add("norm.weight")
            continue

        if norm_key.startswith("layers."):
            parts = norm_key.split(".", 2)
            if len(parts) == 3 and parts[1].isdigit():
                layer_idx = int(parts[1])
                if not (0 <= layer_idx < num_layers):
                    raise ValueError(f"Layer index {layer_idx} out of range [0, {num_layers}) for key {raw_key!r}")
                subkey = _canonicalize_layer_subkey(parts[2])
                expected_shape = _EXPECTED_LAYER_SHAPES.get(subkey)
                if expected_shape is None:
                    dropped_keys.append(raw_key)
                    continue
                if tuple(tensor.shape) != expected_shape:
                    raise ValueError(
                        f"Shape mismatch for {raw_key!r} (canonical {subkey!r}): "
                        f"got {tuple(tensor.shape)}, expected {expected_shape}"
                    )
                canon = f"layers.{layer_idx}.{subkey}"
                out_key = f"{prefix}{canon}"
                converted[out_key] = tensor.contiguous()
                copied_keys.append(out_key)
                seen_canonical.add(canon)
                continue

        dropped_keys.append(raw_key)

    expected_canonical = {"embed_tokens.weight", "norm.weight"}
    for idx in range(num_layers):
        for subkey in _EXPECTED_LAYER_SHAPES:
            expected_canonical.add(f"layers.{idx}.{subkey}")

    missing = sorted(expected_canonical - seen_canonical)
    if missing:
        raise ValueError(
            f"Missing {len(missing)} required UltraBERT-380M backbone tensors "
            f"(first 5: {missing[:5]})"
        )

    report: dict[str, Any] = {
        "copied_keys": sorted(copied_keys),
        "dropped_keys": sorted(dropped_keys),
        "source_embed_shape": source_embed_shape,
        "sliced_embed_shape": sliced_embed_shape,
        "num_layers_copied": num_layers,
        "target_vocab_size": int(target_vocab_size),
        "prefix": prefix,
    }
    return converted, report


def build_herb_380m_head(
    num_layers: int = 24,
    hidden_size: int = 1024,
    width: int = 512,
    layer_stride: int = 4,
    num_sab_layers: int = 1,
    num_sab_heads: int = 8,
) -> PortableHybridSetAttentionHead:
    """Constructs a fresh FP32 ``PortableHybridSetAttentionHead`` for ``Herb-380M``."""
    head = PortableHybridSetAttentionHead(
        hidden_size=int(hidden_size),
        num_layers=int(num_layers),
        width=int(width),
        sab_heads=int(num_sab_heads),
        sab_ffn=int(width) * 2,
        scalar_mix_stride=int(layer_stride),
        use_scalar_mix=True,
        per_type_scalar_mix=True,
        num_sab_layers=int(num_sab_layers),
    )
    head.config["num_sab_layers"] = int(num_sab_layers)
    return head.float()


def build_herb_380m_config_json(
    base_v114_config: Mapping[str, Any],
    *,
    vela_config: Mapping[str, Any] | None = None,
    head_width: int = 512,
) -> dict[str, Any]:
    """Emits a complete, Candle-compatible ``config.json`` for ``Herb-380M``."""
    cfg = copy.deepcopy(dict(base_v114_config))

    if vela_config is not None:
        for passthrough_key in ("initializer_range", "attention_bias", "mlp_bias", "attention_dropout"):
            if passthrough_key in vela_config:
                cfg[passthrough_key] = copy.deepcopy(vela_config[passthrough_key])

    for key, val in HERB_380M_CONFIG_DEFAULTS.items():
        cfg[key] = copy.deepcopy(val)

    cfg["prediction_head_size"] = int(HERB_380M_CONFIG_DEFAULTS["hidden_size"])
    cfg["head_width"] = int(head_width)
    return cfg


def normalize_portable_head_state_dict(
    head_sd: Mapping[str, torch.Tensor],
) -> dict[str, torch.Tensor]:
    """Normalize FP32 portable ``joint_head.safetensors`` shapes for Candle Rust parity (`#599`/`#601`).

    Guarantees scalar ``rank_gate`` is ALWAYS saved with shape ``()`` (0-D FP32) even if a
    training/souping wrapper produced a 1-element ``(1,)`` tensor that would otherwise crash
    ``herb_serve_rs::model::head`` (``expected: [], got: [1]``).
    """
    out: dict[str, torch.Tensor] = {}
    for k, v in head_sd.items():
        t = v.detach().float().cpu()
        if k == "rank_gate" or k.endswith(".rank_gate"):
            if t.numel() != 1:
                raise ValueError(f"Expected 1-element scalar tensor for {k!r}, got shape {tuple(t.shape)}")
            t = t.reshape(())
        out[k] = t.contiguous()
    return out


def build_herb_380m_joint_head_config(
    *,
    hidden_size: int = 1024,
    num_layers: int = 24,
    head_width: int = 512,
    num_sab_heads: int = 8,
    scalar_mix_stride: int = 4,
) -> dict[str, Any]:
    """Emits ``joint_head_config.json`` matching ``herb_serve_rs::JointHeadConfig``."""
    return {
        "kind": "hybrid_sab",
        "hidden_size": int(hidden_size),
        "num_layers": int(num_layers),
        "width": int(head_width),
        "sab_heads": int(num_sab_heads),
        "sab_ffn": int(head_width) * 2,
        "scalar_mix_stride": int(scalar_mix_stride),
        "use_scalar_mix": True,
        "per_type_scalar_mix": True,
    }
