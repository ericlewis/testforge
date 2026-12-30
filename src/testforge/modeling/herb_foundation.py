"""From-scratch System One bidirectional encoder foundation model (`HerbFoundation`).

Implements the Division 4 multi-tier (`50M` proxy, `150M`, `380M` primary, `500M` GQA)
bidirectional encoder family natively for single-pass `[STATE]/[Q]/[O]` inference with
exact safetensors key, config, tokenizer, head, and FP8 quantization parity against Rust
``deploy/herb_serve_rs/src/model/{ultrabert,head,span_head,quant}.rs``.

Key design contracts:
  - Exact ``vocab_size=49152`` special-token parity (``bos=0, pad=0, eos=0, sep=15, mask=16``).
  - Pre-norm FP32-variance RMSNorm + NeoX RoPE (2:1 local ``sw=128`` @ ``10k`` / global @ ``2.56M``)
    + bias-free SwiGLU MLP + GQA-ready attention projections.
  - Dual attention backend: CUDA BF16/FP16 ``flash_attn_varlen_func`` (``causal=False``,
    ``window_size=(128,128)|(-1,-1)``) and Prefix-Tree Shared Logical RoPE 4D SDPA.
  - System One task heads: ``PortableHybridSetAttentionHead`` (with strict 0-D FP32
    ``rank_gate`` shape ``()``), ``SpanBilinearHead``, and untied ``UltrabertMLMPredictionHead``.
  - ContextVar-gated ``TaskLoRALinear`` and ``ModalityLoRALinear`` hooks guaranteeing
    exact ``0.000000`` off-adapter diff.
"""

from __future__ import annotations

import importlib.util
import json
import math
import shutil
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal, Mapping, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from testforge.core.types import TYPE_CHOICE, TYPE_NOUL, TYPE_SCORE
from testforge.modeling.heads import UltrabertMLMPredictionHead
from testforge.modeling.herb_380m_surgery import normalize_portable_head_state_dict
from testforge.modeling.herb_omni_v3 import (
    DEFAULT_MODALITY_LORA_TARGETS,
    ModalityLoRALinear,
    attach_modality_lora as _attach_modality_lora,
    modality_lora_context,
)
from testforge.modeling.portable_hybrid_sab_head import PortableHybridSetAttentionHead
from testforge.modeling.sequence import PackedTreeSequence, build_dense_tree_mask_np
from testforge.modeling.span_head import (
    SPAN_MODES,
    SpanBilinearHead,
    TaskLoRALinear,
    export_span_adapter_state_dict,
    task_lora_context,
    wrap_linears_with_task_lora,
)

__all__ = [
    "HERB_SPECIAL_TOKENS",
    "HERB_FOUNDATION_TIERS",
    "HerbFoundationConfig",
    "HerbRMSNorm",
    "HerbRotaryEmbedding",
    "HerbSwiGLUMLP",
    "HerbBidirectionalAttention",
    "HerbEncoderLayer",
    "HerbFoundationModel",
    "HerbFoundationForMaskedLM",
    "HerbFoundationForDecisions",
    "apply_rotary_pos_emb",
    "assemble_system_one_ids",
    "build_2d_window_mask",
    "build_layer_schedule",
    "export_herb_bundle",
    "has_flash_attn_varlen",
    "load_herb_bundle",
    "parse_recurrence_blocks",
    "parse_recurrence_steps",
    "repeat_kv",
]


def parse_recurrence_blocks(spec: str | Sequence[Sequence[int]] | None) -> list[list[int]]:
    """Parse ``'6-9,9-12,12-15'`` or ``[[6, 9], ...]`` into ``[[start, stop], ...]``."""
    if not spec:
        return []
    if isinstance(spec, str):
        blocks: list[list[int]] = []
        for part in spec.split(","):
            s = part.strip()
            if not s:
                continue
            if "-" not in s:
                raise ValueError(f"Invalid recurrence block {s!r}; expected 'start-stop'")
            a, b = s.split("-", 1)
            blocks.append([int(a.strip()), int(b.strip())])
        return blocks
    return [[int(blk[0]), int(blk[1])] for blk in spec]


def parse_recurrence_steps(spec: str | Sequence[float] | None) -> list[float]:
    """Parse ``'0.5,0.5'`` or ``[0.5, 0.5]`` into a list of Euler damping floats."""
    if not spec:
        return []
    if isinstance(spec, str):
        return [float(x.strip()) for x in spec.split(",") if x.strip()]
    return [float(x) for x in spec]


def build_layer_schedule(
    num_layers: int,
    recurrence_blocks: Sequence[Sequence[int]] = (),
    recurrence_steps: Sequence[float] = (),
) -> list[tuple[list[int], list[float]]]:
    """Build ordered execution segments ``(layer_indices, damping_steps)``.

    Non-looped layers emit ``([i], [])``. Each configured block ``[start, stop)``
    emits ``(list(range(start, stop)), list(recurrence_steps))`` so every block
    runs ``len(recurrence_steps)`` damped laps with ``0`` extra parameters.
    """
    n = int(num_layers)
    blocks = [[int(b[0]), int(b[1])] for b in recurrence_blocks]
    steps = [float(s) for s in recurrence_steps]
    if not blocks or not steps:
        return [([i], []) for i in range(n)]

    ordered = sorted(blocks, key=lambda pair: (pair[0], pair[1]))
    prev_stop = 0
    for start, stop in ordered:
        if start < 0 or stop <= start or stop > n:
            raise ValueError(f"Invalid recurrence block [{start}, {stop}) for num_hidden_layers={n}")
        if start < prev_stop:
            raise ValueError(f"Overlapping recurrence block [{start}, {stop}) overlaps previous stop={prev_stop}")
        prev_stop = stop

    segs: list[tuple[list[int], list[float]]] = []
    cursor = 0
    for start, stop in ordered:
        for i in range(cursor, start):
            segs.append(([i], []))
        segs.append((list(range(start, stop)), steps))
        cursor = stop
    for i in range(cursor, n):
        segs.append(([i], []))
    return segs


HERB_SPECIAL_TOKENS: dict[str, Any] = {
    "vocab_size": 49152,
    "bos_token": "<|endoftext|>",
    "pad_token": "<|endoftext|>",
    "eos_token": "<|endoftext|>",
    "sep_token": "<|sep|>",
    "mask_token": "<|mask|>",
    "im_start_token": "<|im_start|>",
    "im_end_token": "<|im_end|>",
    "bos_token_id": 0,
    "pad_token_id": 0,
    "eos_token_id": 0,
    "sep_token_id": 15,
    "mask_token_id": 16,
    "im_start_token_id": 1,
    "im_end_token_id": 2,
}


def _default_layer_schedule(
    num_layers: int,
    *,
    local_window: int = 128,
    global_every: int = 3,
    rope_local: float = 10000.0,
    rope_global: float = 2560000.0,
) -> tuple[list[int | None], list[float]]:
    windows: list[int | None] = []
    thetas: list[float] = []
    for i in range(int(num_layers)):
        is_global = ((i + 1) % max(1, int(global_every))) == 0
        windows.append(None if is_global else int(local_window))
        thetas.append(float(rope_global) if is_global else float(rope_local))
    return windows, thetas


HERB_FOUNDATION_TIERS: dict[str, dict[str, Any]] = {
    "herb_50m_proxy": {
        "role": "spark_isoflop_and_mixture_proxy",
        "vocab_size": 49152,
        "hidden_size": 512,
        "intermediate_size": 1024,
        "num_hidden_layers": 12,
        "num_attention_heads": 4,
        "num_key_value_heads": 4,
        "head_dim": 128,
        "head_width": 256,
        "sab_heads": 4,
        "sab_ffn": 512,
        "scalar_mix_stride": 2,
        "backbone_params_exact": 56635904,
        "non_embedding_params_exact": 31470080,
        "head_params_exact": 824991,
        "total_params_exact": 57460895,
    },
    "herb_150m": {
        "role": "edge_tier_and_phase5c_kd_student",
        "rust_parity_model": "herb-150m-rs",
        "vocab_size": 49152,
        "hidden_size": 768,
        "intermediate_size": 1024,
        "num_hidden_layers": 24,
        "num_attention_heads": 6,
        "num_key_value_heads": 6,
        "head_dim": 128,
        "head_width": 384,
        "sab_heads": 6,
        "sab_ffn": 768,
        "scalar_mix_stride": 2,
        "backbone_params_exact": 151032576,
        "non_embedding_params_exact": 113283840,
        "head_params_exact": 1856497,
        "total_params_exact": 152889073,
    },
    "herb_380m": {
        "role": "primary_flagship",
        "rust_parity_model": "herb-380m-rs",
        "vocab_size": 49152,
        "hidden_size": 1024,
        "intermediate_size": 3072,
        "num_hidden_layers": 24,
        "num_attention_heads": 8,
        "num_key_value_heads": 8,
        "head_dim": 128,
        "head_width": 512,
        "sab_heads": 8,
        "sab_ffn": 1024,
        "scalar_mix_stride": 4,
        "backbone_params_exact": 377537536,
        "non_embedding_params_exact": 327205888,
        "head_params_exact": 3288351,
        "total_params_exact": 380825887,
    },
    "herb_500m": {
        "role": "stretch_capacity_gqa_tier",
        "rust_parity_model": "herb-serve-rs (dynamic UltrabertConfig GQA)",
        "vocab_size": 49152,
        "hidden_size": 1280,
        "intermediate_size": 3456,
        "num_hidden_layers": 24,
        "num_attention_heads": 10,
        "num_key_value_heads": 5,
        "head_dim": 128,
        "head_width": 512,
        "sab_heads": 8,
        "sab_ffn": 1024,
        "scalar_mix_stride": 4,
        "backbone_params_exact": 499447040,
        "non_embedding_params_exact": 436532480,
        "head_params_exact": 3552543,
        "total_params_exact": 502999583,
    },
}


def has_flash_attn_varlen() -> bool:
    """Return True if CUDA and ``flash_attn.flash_attn_varlen_func`` are importable."""
    if not torch.cuda.is_available():
        return False
    cached = sys.modules.get("flash_attn")
    if cached is not None and hasattr(cached, "flash_attn_varlen_func"):
        return True
    try:
        if importlib.util.find_spec("flash_attn") is None:
            return False
        from flash_attn import flash_attn_varlen_func  # noqa: F401

        return True
    except Exception:
        return False


def _get_flash_attn_varlen_func():
    from flash_attn import flash_attn_varlen_func

    return flash_attn_varlen_func


@dataclass
class HerbFoundationConfig:
    """Configuration for ``HerbFoundation`` encoders with Candle Rust ``UltrabertConfig`` parity."""

    model_type: str = "ultrabert"
    architectures: list[str] = field(default_factory=lambda: ["UltrabertModel"])
    vocab_size: int = 49152
    hidden_size: int = 1024
    intermediate_size: int = 3072
    num_hidden_layers: int = 24
    num_attention_heads: int = 8
    num_key_value_heads: int = 8
    head_dim: int = 128
    rms_norm_eps: float = 1e-6
    hidden_act: str = "silu"
    attention_bias: bool = False
    mlp_bias: bool = False
    tie_word_embeddings: bool = False
    max_position_embeddings: int = 32768
    initializer_range: float = 0.02
    attention_windows: list[int | None] = field(default_factory=list)
    rope_theta: list[float] = field(default_factory=list)

    # Special tokens matching herb-serve render.rs
    bos_token_id: int = 0
    pad_token_id: int = 0
    eos_token_id: int = 0
    sep_token_id: int = 15
    mask_token_id: int = 16
    im_start_token_id: int = 1
    im_end_token_id: int = 2

    # HybridSetAttentionHead defaults
    head_width: int = 512
    sab_heads: int = 8
    sab_ffn: int = 1024
    scalar_mix_stride: int = 4
    use_scalar_mix: bool = True
    per_type_scalar_mix: bool = True

    # Mid-backbone MOBIUS-style Euler-damped block recurrence (0 extra params)
    recurrence_blocks: list[list[int]] = field(default_factory=list)
    recurrence_steps: list[float] = field(default_factory=list)

    # Runtime flags (not required by Rust UltrabertConfig)
    attn_implementation: Literal["auto", "sdpa", "flash_attention_2"] = "auto"
    use_cache: bool = False
    tier_name: str | None = None

    def __post_init__(self) -> None:
        self.vocab_size = int(self.vocab_size)
        self.hidden_size = int(self.hidden_size)
        self.intermediate_size = int(self.intermediate_size)
        self.num_hidden_layers = int(self.num_hidden_layers)
        self.num_attention_heads = int(self.num_attention_heads)
        self.num_key_value_heads = int(self.num_key_value_heads)
        self.head_dim = int(self.head_dim)
        self.rms_norm_eps = float(self.rms_norm_eps)
        self.max_position_embeddings = int(self.max_position_embeddings)
        self.initializer_range = float(self.initializer_range)
        self.head_width = int(self.head_width)
        self.sab_heads = int(self.sab_heads)
        self.sab_ffn = int(self.sab_ffn)
        self.scalar_mix_stride = int(self.scalar_mix_stride)

        if self.num_hidden_layers <= 0:
            raise ValueError(f"num_hidden_layers must be > 0, got {self.num_hidden_layers}")
        if self.num_attention_heads <= 0 or self.num_key_value_heads <= 0:
            raise ValueError("num_attention_heads and num_key_value_heads must be > 0")
        if self.num_attention_heads % self.num_key_value_heads != 0:
            raise ValueError(
                f"num_attention_heads ({self.num_attention_heads}) must be divisible by "
                f"num_key_value_heads ({self.num_key_value_heads})"
            )
        if self.head_dim % 2 != 0:
            raise ValueError(f"head_dim ({self.head_dim}) must be even for RoPE")

        default_win, default_theta = _default_layer_schedule(self.num_hidden_layers)
        if not self.attention_windows:
            self.attention_windows = default_win
        elif len(self.attention_windows) != self.num_hidden_layers:
            raise ValueError(
                f"attention_windows length ({len(self.attention_windows)}) != num_hidden_layers ({self.num_hidden_layers})"
            )
        else:
            self.attention_windows = [None if w is None else int(w) for w in self.attention_windows]

        if not self.rope_theta:
            self.rope_theta = default_theta
        elif isinstance(self.rope_theta, (int, float)):
            self.rope_theta = [float(self.rope_theta)] * self.num_hidden_layers
        elif len(self.rope_theta) == 1:
            self.rope_theta = [float(self.rope_theta[0])] * self.num_hidden_layers
        elif len(self.rope_theta) != self.num_hidden_layers:
            raise ValueError(
                f"rope_theta length ({len(self.rope_theta)}) != num_hidden_layers ({self.num_hidden_layers})"
            )
        else:
            self.rope_theta = [float(t) for t in self.rope_theta]

        self.recurrence_blocks = parse_recurrence_blocks(self.recurrence_blocks)
        self.recurrence_steps = parse_recurrence_steps(self.recurrence_steps)
        if bool(self.recurrence_blocks) != bool(self.recurrence_steps):
            if self.recurrence_blocks and not self.recurrence_steps:
                self.recurrence_steps = [0.5, 0.5]
            elif self.recurrence_steps and not self.recurrence_blocks:
                raise ValueError("recurrence_steps provided without recurrence_blocks")
        for s in self.recurrence_steps:
            if not math.isfinite(s) or s <= 0.0:
                raise ValueError(f"recurrence_steps entries must be finite floats > 0, got {s!r}")
        if self.recurrence_blocks:
            # Validate non-overlapping bounds eagerly.
            build_layer_schedule(self.num_hidden_layers, self.recurrence_blocks, self.recurrence_steps)

    @property
    def num_kv_groups(self) -> int:
        return self.num_attention_heads // self.num_key_value_heads

    @classmethod
    def list_tiers(cls) -> tuple[str, ...]:
        return tuple(HERB_FOUNDATION_TIERS.keys())

    @classmethod
    def from_tier(cls, tier_name: str, **overrides: Any) -> "HerbFoundationConfig":
        if tier_name not in HERB_FOUNDATION_TIERS:
            raise KeyError(
                f"Unknown HerbFoundation tier {tier_name!r}; expected one of {tuple(HERB_FOUNDATION_TIERS)}"
            )
        spec = HERB_FOUNDATION_TIERS[tier_name]
        windows, thetas = _default_layer_schedule(int(spec["num_hidden_layers"]))
        kwargs: dict[str, Any] = {
            "vocab_size": spec["vocab_size"],
            "hidden_size": spec["hidden_size"],
            "intermediate_size": spec["intermediate_size"],
            "num_hidden_layers": spec["num_hidden_layers"],
            "num_attention_heads": spec["num_attention_heads"],
            "num_key_value_heads": spec["num_key_value_heads"],
            "head_dim": spec["head_dim"],
            "attention_windows": windows,
            "rope_theta": thetas,
            "head_width": spec["head_width"],
            "sab_heads": spec["sab_heads"],
            "sab_ffn": spec["sab_ffn"],
            "scalar_mix_stride": spec["scalar_mix_stride"],
            "tier_name": tier_name,
        }
        kwargs.update(overrides)
        return cls(**kwargs)

    def to_dict(self) -> dict[str, Any]:
        """Serialize to Candle Rust ``UltrabertConfig``-compatible JSON dictionary."""
        d = asdict(self)
        d.pop("attn_implementation", None)
        d.pop("use_cache", None)
        if d.get("tier_name") is None:
            d.pop("tier_name", None)
        return d

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "HerbFoundationConfig":
        valid_fields = set(cls.__dataclass_fields__.keys())
        filtered = {k: v for k, v in data.items() if k in valid_fields}
        return cls(**filtered)

    def save_pretrained(self, save_dir: str | Path) -> Path:
        out = Path(save_dir)
        out.mkdir(parents=True, exist_ok=True)
        cfg_path = out / "config.json"
        cfg_path.write_text(json.dumps(self.to_dict(), indent=2) + "\n", encoding="utf-8")
        return cfg_path

    @classmethod
    def from_pretrained(cls, model_dir: str | Path) -> "HerbFoundationConfig":
        cfg_path = Path(model_dir) / "config.json"
        return cls.from_dict(json.loads(cfg_path.read_text(encoding="utf-8")))


class HerbRMSNorm(nn.Module):
    """Pre-norm RMSNorm matching Candle ``ops::rms_norm`` (FP32 variance, output in input dtype)."""

    def __init__(self, hidden_size: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = float(eps)
        self.weight = nn.Parameter(torch.ones(int(hidden_size)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_dtype = x.dtype
        xf = x.float()
        rms = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (xf * rms * self.weight.float()).to(orig_dtype)


class HerbRotaryEmbedding(nn.Module):
    """NeoX-style Rotary Position Embedding matching Candle ``rotary_emb::rope`` / ``rope_thd``."""

    def __init__(
        self,
        head_dim: int,
        max_position_embeddings: int = 32768,
        base: float = 10000.0,
    ) -> None:
        super().__init__()
        self.head_dim = int(head_dim)
        self.max_position_embeddings = int(max_position_embeddings)
        self.base = float(base)
        inv_freq = 1.0 / (
            self.base ** (torch.arange(0, self.head_dim, 2, dtype=torch.float32) / self.head_dim)
        )
        # Non-persistent so backbone state_dict contains zero extra buffers vs Rust UltrabertBackbone.
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def forward(
        self,
        x: torch.Tensor,
        position_ids: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute ``(cos, sin)`` in ``x.dtype`` matching ``position_ids`` shape + ``[head_dim]``."""
        dev_type = position_ids.device.type if position_ids.device.type in ("cuda", "cpu", "mps") else "cpu"
        with torch.amp.autocast(device_type=dev_type, enabled=False):
            inv_freq = self.inv_freq.to(device=position_ids.device, dtype=torch.float32)
            pos_f = position_ids.to(device=position_ids.device, dtype=torch.float32)
            freqs = torch.einsum("...i,j->...ij", pos_f, inv_freq)
            emb = torch.cat((freqs, freqs), dim=-1)
            cos = emb.cos().to(dtype=x.dtype)
            sin = emb.sin().to(dtype=x.dtype)
        return cos, sin


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


def apply_rotary_pos_emb(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply NeoX RoPE to 4D ``[B, H, L, D]`` or 3D varlen ``[T, H, D]`` tensors."""
    if q.ndim == 4:
        # cos/sin: [B, L, D] -> [B, 1, L, D]
        cos_u = cos.unsqueeze(1)
        sin_u = sin.unsqueeze(1)
    elif q.ndim == 3:
        # cos/sin: [T, D] -> [T, 1, D]
        cos_u = cos.unsqueeze(1)
        sin_u = sin.unsqueeze(1)
    else:
        raise ValueError(f"Expected 3D or 4D q/k for RoPE, got shape {tuple(q.shape)}")
    q_rot = (q * cos_u) + (_rotate_half(q) * sin_u)
    k_rot = (k * cos_u) + (_rotate_half(k) * sin_u)
    return q_rot, k_rot


def repeat_kv(hidden_states: torch.Tensor, n_rep: int) -> torch.Tensor:
    """Repeat KV heads along head axis for GQA in SDPA (``[B, KV_H, L, D] -> [B, H, L, D]``)."""
    if n_rep == 1:
        return hidden_states
    b, kv_h, s, d = hidden_states.shape
    return hidden_states[:, :, None, :, :].expand(b, kv_h, n_rep, s, d).reshape(b, kv_h * n_rep, s, d)


def build_2d_window_mask(
    attention_mask: torch.Tensor | None,
    seq_len: int,
    *,
    window_radius: int | None = None,
    position_ids: torch.Tensor | None = None,
    use_logical_window: bool = False,
    device: torch.device,
) -> torch.Tensor | None:
    """Build ``[B, 1, L, L]`` boolean mask combining padding validity and bidirectional window."""
    if attention_mask is None and window_radius is None:
        return None

    if attention_mask is not None:
        valid = attention_mask.bool()
        mask = valid.unsqueeze(2) & valid.unsqueeze(1)  # [B, L, L]
        bsz = valid.size(0)
    else:
        bsz = 1 if position_ids is None else int(position_ids.size(0))
        mask = torch.ones((bsz, seq_len, seq_len), dtype=torch.bool, device=device)

    if window_radius is not None:
        rad = int(window_radius)
        if use_logical_window and position_ids is not None:
            band = (position_ids.unsqueeze(2) - position_ids.unsqueeze(1)).abs() <= rad
        else:
            idx = torch.arange(seq_len, device=device)
            band = ((idx.unsqueeze(1) - idx.unsqueeze(0)).abs() <= rad).unsqueeze(0)
        mask = mask & band

    # Guarantee every padded query row has a self-loop so SDPA softmax never produces NaN.
    eye = torch.eye(seq_len, dtype=torch.bool, device=device).unsqueeze(0)
    mask = mask | ((~mask.any(dim=-1, keepdim=True)) & eye)
    return mask.unsqueeze(1)


class HerbSwiGLUMLP(nn.Module):
    """Bias-free SwiGLU feed-forward block matching Candle ``UltrabertLayer::mlp``."""

    def __init__(self, config: HerbFoundationConfig) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(config.hidden_size, config.intermediate_size, bias=config.mlp_bias)
        self.up_proj = nn.Linear(config.hidden_size, config.intermediate_size, bias=config.mlp_bias)
        self.down_proj = nn.Linear(config.intermediate_size, config.hidden_size, bias=config.mlp_bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class HerbBidirectionalAttention(nn.Module):
    """Full-bidirectional GQA attention with dual FlashAttention-2 varlen and SDPA backends."""

    def __init__(self, config: HerbFoundationConfig, layer_idx: int) -> None:
        super().__init__()
        self.layer_idx = int(layer_idx)
        self.hidden_size = config.hidden_size
        self.num_heads = config.num_attention_heads
        self.num_kv_heads = config.num_key_value_heads
        self.num_kv_groups = config.num_kv_groups
        self.head_dim = config.head_dim
        self.local_window = config.attention_windows[layer_idx]
        self.scale = 1.0 / math.sqrt(self.head_dim)

        self.q_proj = nn.Linear(self.hidden_size, self.num_heads * self.head_dim, bias=config.attention_bias)
        self.k_proj = nn.Linear(self.hidden_size, self.num_kv_heads * self.head_dim, bias=config.attention_bias)
        self.v_proj = nn.Linear(self.hidden_size, self.num_kv_heads * self.head_dim, bias=config.attention_bias)
        self.o_proj = nn.Linear(self.num_heads * self.head_dim, self.hidden_size, bias=config.attention_bias)

    def forward_sdpa(
        self,
        hidden_states: torch.Tensor,  # [B, L, H]
        cos: torch.Tensor,            # [B, L, D]
        sin: torch.Tensor,            # [B, L, D]
        attn_mask_4d: torch.Tensor | None = None,  # [B, 1, L, L] bool or float
    ) -> torch.Tensor:
        b_sz, seq_len, _ = hidden_states.shape
        q = self.q_proj(hidden_states).view(b_sz, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(hidden_states).view(b_sz, seq_len, self.num_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(hidden_states).view(b_sz, seq_len, self.num_kv_heads, self.head_dim).transpose(1, 2)

        q, k = apply_rotary_pos_emb(q, k, cos, sin)
        k = repeat_kv(k, self.num_kv_groups)
        v = repeat_kv(v, self.num_kv_groups)

        ctx = F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=attn_mask_4d,
            dropout_p=0.0,
            is_causal=False,
            scale=self.scale,
        )
        ctx = ctx.transpose(1, 2).contiguous().view(b_sz, seq_len, self.num_heads * self.head_dim)
        return self.o_proj(ctx)

    def forward_varlen(
        self,
        hidden_states: torch.Tensor,  # [T, H]
        cos: torch.Tensor,            # [T, D]
        sin: torch.Tensor,            # [T, D]
        cu_seqlens: torch.Tensor,     # [B + 1] int32
        max_seqlen: int,
        *,
        use_flash_attn: bool = True,
    ) -> torch.Tensor:
        total_tokens, _ = hidden_states.shape
        q = self.q_proj(hidden_states).view(total_tokens, self.num_heads, self.head_dim)
        k = self.k_proj(hidden_states).view(total_tokens, self.num_kv_heads, self.head_dim)
        v = self.v_proj(hidden_states).view(total_tokens, self.num_kv_heads, self.head_dim)

        q, k = apply_rotary_pos_emb(q, k, cos, sin)

        if (
            use_flash_attn
            and hidden_states.is_cuda
            and hidden_states.dtype in (torch.bfloat16, torch.float16)
            and has_flash_attn_varlen()
        ):
            fa2_varlen = _get_flash_attn_varlen_func()
            win = (int(self.local_window), int(self.local_window)) if self.local_window is not None else (-1, -1)
            ctx = fa2_varlen(
                q.contiguous(),
                k.contiguous(),
                v.contiguous(),
                cu_seqlens.to(dtype=torch.int32),
                cu_seqlens.to(dtype=torch.int32),
                int(max_seqlen),
                int(max_seqlen),
                dropout_p=0.0,
                softmax_scale=self.scale,
                causal=False,
                window_size=win,
            )
            return self.o_proj(ctx.reshape(total_tokens, self.num_heads * self.head_dim))

        # Deterministic SDPA fallback for packed varlen inputs on CPU/FP32 or without flash_attn.
        cu_cpu = cu_seqlens.tolist()
        out_chunks: list[torch.Tensor] = []
        for b in range(len(cu_cpu) - 1):
            s, e = int(cu_cpu[b]), int(cu_cpu[b + 1])
            if e <= s:
                continue
            seg_len = e - s
            qb = q[s:e].transpose(0, 1).unsqueeze(0)  # [1, H_q, S, D]
            kb = repeat_kv(k[s:e].transpose(0, 1).unsqueeze(0), self.num_kv_groups)
            vb = repeat_kv(v[s:e].transpose(0, 1).unsqueeze(0), self.num_kv_groups)
            mask = build_2d_window_mask(
                None,
                seg_len,
                window_radius=self.local_window,
                device=hidden_states.device,
            )
            ctx_b = F.scaled_dot_product_attention(
                qb, kb, vb, attn_mask=mask, dropout_p=0.0, is_causal=False, scale=self.scale
            )
            out_chunks.append(ctx_b.squeeze(0).transpose(0, 1).contiguous().view(seg_len, -1))
        ctx = torch.cat(out_chunks, dim=0) if out_chunks else hidden_states.new_zeros((0, self.num_heads * self.head_dim))
        return self.o_proj(ctx)


class HerbEncoderLayer(nn.Module):
    """Pre-norm Transformer encoder layer matching Candle ``UltrabertLayer``."""

    def __init__(self, config: HerbFoundationConfig, layer_idx: int) -> None:
        super().__init__()
        self.layer_idx = int(layer_idx)
        self.input_layernorm = HerbRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.self_attn = HerbBidirectionalAttention(config, layer_idx)
        self.post_attention_layernorm = HerbRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.mlp = HerbSwiGLUMLP(config)

    def forward(
        self,
        hidden_states: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        *,
        attn_mask_4d: torch.Tensor | None = None,
        cu_seqlens: torch.Tensor | None = None,
        max_seqlen: int | None = None,
        use_flash_attn: bool = True,
    ) -> torch.Tensor:
        residual = hidden_states
        normed = self.input_layernorm(hidden_states)
        if cu_seqlens is not None:
            assert max_seqlen is not None
            attn_out = self.self_attn.forward_varlen(
                normed,
                cos,
                sin,
                cu_seqlens,
                max_seqlen,
                use_flash_attn=use_flash_attn,
            )
        else:
            attn_out = self.self_attn.forward_sdpa(normed, cos, sin, attn_mask_4d=attn_mask_4d)
        hidden_states = residual + attn_out
        residual = hidden_states
        mlp_out = self.mlp(self.post_attention_layernorm(hidden_states))
        return residual + mlp_out


class HerbFoundationModel(nn.Module):
    """From-scratch bidirectional encoder matching Candle Rust ``UltrabertBackbone`` 1:1."""

    def __init__(self, config: HerbFoundationConfig) -> None:
        super().__init__()
        self.config = config
        self.gradient_checkpointing: bool = False
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)
        self.layers = nn.ModuleList([HerbEncoderLayer(config, i) for i in range(config.num_hidden_layers)])
        self.norm = HerbRMSNorm(config.hidden_size, eps=config.rms_norm_eps)

        self.rotary_emb = nn.ModuleDict()
        for theta in sorted(set(float(t) for t in config.rope_theta)):
            key = self._theta_key(theta)
            self.rotary_emb[key] = HerbRotaryEmbedding(
                config.head_dim,
                max_position_embeddings=config.max_position_embeddings,
                base=theta,
            )

        self.apply(self._init_weights)

    @staticmethod
    def _theta_key(theta: float) -> str:
        return str(float(theta)).replace(".", "_")

    def _init_weights(self, module: nn.Module) -> None:
        std = self.config.initializer_range
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=std)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=std)

    def get_input_embeddings(self) -> nn.Embedding:
        return self.embed_tokens

    def enable_gradient_checkpointing(self, enabled: bool = True) -> None:
        self.gradient_checkpointing = bool(enabled)

    def _compute_rope_by_theta(
        self,
        ref: torch.Tensor,
        position_ids: torch.Tensor,
    ) -> dict[str, tuple[torch.Tensor, torch.Tensor]]:
        out: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
        for key, rope in self.rotary_emb.items():
            out[key] = rope(ref, position_ids)
        return out

    def _run_layer(
        self,
        layer: HerbEncoderLayer,
        hidden_states: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        *,
        attn_mask_4d: torch.Tensor | None = None,
        cu_seqlens: torch.Tensor | None = None,
        max_seqlen: int | None = None,
        use_flash_attn: bool = True,
    ) -> torch.Tensor:
        if self.training and self.gradient_checkpointing:
            from torch.utils.checkpoint import checkpoint

            return checkpoint(
                lambda h: layer(
                    h,
                    cos,
                    sin,
                    attn_mask_4d=attn_mask_4d,
                    cu_seqlens=cu_seqlens,
                    max_seqlen=max_seqlen,
                    use_flash_attn=use_flash_attn,
                ),
                hidden_states,
                use_reentrant=False,
            )
        return layer(
            hidden_states,
            cos,
            sin,
            attn_mask_4d=attn_mask_4d,
            cu_seqlens=cu_seqlens,
            max_seqlen=max_seqlen,
            use_flash_attn=use_flash_attn,
        )

    def forward(
        self,
        input_ids: torch.Tensor | None = None,
        *,
        inputs_embeds: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
        local_attention_mask: torch.Tensor | None = None,
        position_ids: torch.Tensor | None = None,
        use_logical_window: bool = False,
        selected_layer_indices: Sequence[int] | None = None,
        output_hidden_states: bool = False,
    ) -> dict[str, Any]:
        """Forward pass for padded ``[B, L]`` inputs (2D padding or 3D/4D Prefix-Tree masks)."""
        if inputs_embeds is None:
            if input_ids is None:
                raise ValueError("Either input_ids or inputs_embeds must be provided")
            hidden_states = self.embed_tokens(input_ids)
        else:
            hidden_states = inputs_embeds

        b_sz, seq_len, _ = hidden_states.shape
        device = hidden_states.device
        if position_ids is None:
            position_ids = torch.arange(seq_len, device=device, dtype=torch.long).unsqueeze(0).expand(b_sz, seq_len)

        # Normalize masks for global and local-window layers
        global_mask_4d: torch.Tensor | None = None
        local_masks_4d: dict[int, torch.Tensor | None] = {}
        if attention_mask is not None and attention_mask.ndim in (3, 4):
            g_raw = attention_mask.unsqueeze(1) if attention_mask.ndim == 3 else attention_mask
            if g_raw.dtype == torch.bool:
                eye = torch.eye(seq_len, dtype=torch.bool, device=device).view(1, 1, seq_len, seq_len)
                g_raw = g_raw | ((~g_raw.any(dim=-1, keepdim=True)) & eye)
            global_mask_4d = g_raw
            l_raw = local_attention_mask if local_attention_mask is not None else g_raw
            if l_raw.ndim == 3:
                l_raw = l_raw.unsqueeze(1)
            if l_raw.dtype == torch.bool:
                eye = torch.eye(seq_len, dtype=torch.bool, device=device).view(1, 1, seq_len, seq_len)
                l_raw = l_raw | ((~l_raw.any(dim=-1, keepdim=True)) & eye)
            for w in set(w for w in self.config.attention_windows if w is not None):
                local_masks_4d[w] = l_raw
        else:
            global_mask_4d = build_2d_window_mask(
                attention_mask,
                seq_len,
                window_radius=None,
                position_ids=position_ids,
                use_logical_window=use_logical_window,
                device=device,
            )
            for w in set(w for w in self.config.attention_windows if w is not None):
                local_masks_4d[w] = build_2d_window_mask(
                    attention_mask,
                    seq_len,
                    window_radius=w,
                    position_ids=position_ids,
                    use_logical_window=use_logical_window,
                    device=device,
                )

        rope_by_theta = self._compute_rope_by_theta(hidden_states, position_ids)
        wanted = set(selected_layer_indices or ())
        n_layers = len(self.layers)
        layer_taps: dict[int, torch.Tensor] = {}
        all_hidden: list[torch.Tensor] | None = [hidden_states] if output_hidden_states else None
        schedule = build_layer_schedule(
            n_layers,
            self.config.recurrence_blocks,
            self.config.recurrence_steps,
        )

        for seg_indices, seg_steps in schedule:
            if not seg_steps:
                i = seg_indices[0]
                cos, sin = rope_by_theta[self._theta_key(self.config.rope_theta[i])]
                w = self.config.attention_windows[i]
                mask_4d = global_mask_4d if w is None else local_masks_4d[w]
                hidden_states = self._run_layer(self.layers[i], hidden_states, cos, sin, attn_mask_4d=mask_4d)
                if all_hidden is not None and i < n_layers - 1:
                    all_hidden.append(hidden_states)
                if i < n_layers - 1 and i in wanted:
                    layer_taps[i] = hidden_states
            else:
                x = hidden_states
                n_laps = len(seg_steps)
                for lap_idx, step in enumerate(seg_steps):
                    is_final_lap = lap_idx == (n_laps - 1)
                    y = x
                    for i in seg_indices:
                        cos, sin = rope_by_theta[self._theta_key(self.config.rope_theta[i])]
                        w = self.config.attention_windows[i]
                        mask_4d = global_mask_4d if w is None else local_masks_4d[w]
                        y = self._run_layer(self.layers[i], y, cos, sin, attn_mask_4d=mask_4d)
                        if is_final_lap:
                            if all_hidden is not None and i < n_layers - 1:
                                all_hidden.append(y)
                            if i < n_layers - 1 and i in wanted:
                                layer_taps[i] = y
                    x = (x.float() + float(step) * (y.float() - x.float())).to(x.dtype)
                hidden_states = x

        last_hidden = self.norm(hidden_states)
        if all_hidden is not None:
            all_hidden.append(last_hidden)
        if (n_layers - 1) in wanted:
            layer_taps[n_layers - 1] = last_hidden

        return {
            "last_hidden_state": last_hidden,
            "layer_taps": layer_taps,
            "hidden_states": tuple(all_hidden) if all_hidden is not None else None,
        }

    def forward_packed(
        self,
        input_ids: torch.Tensor | None = None,  # [T]
        *,
        inputs_embeds: torch.Tensor | None = None,  # [T, H]
        cu_seqlens: torch.Tensor,  # [B + 1]
        max_seqlen: int,
        position_ids: torch.Tensor | None = None,  # [T]
        selected_layer_indices: Sequence[int] | None = None,
        use_flash_attn: bool = True,
    ) -> dict[str, Any]:
        """Packed zero-pad varlen forward (uses FlashAttention-2 varlen on CUDA BF16/FP16)."""
        if inputs_embeds is None:
            if input_ids is None:
                raise ValueError("Either input_ids or inputs_embeds must be provided")
            hidden_states = self.embed_tokens(input_ids)
        else:
            hidden_states = inputs_embeds

        total_tokens, _ = hidden_states.shape
        device = hidden_states.device
        if position_ids is None:
            cu_list = cu_seqlens.tolist()
            pos_parts = [
                torch.arange(int(cu_list[b + 1]) - int(cu_list[b]), device=device, dtype=torch.long)
                for b in range(len(cu_list) - 1)
            ]
            position_ids = torch.cat(pos_parts, dim=0) if pos_parts else torch.zeros(0, device=device, dtype=torch.long)

        if position_ids.numel() != total_tokens:
            raise ValueError(f"position_ids len ({position_ids.numel()}) != total_tokens ({total_tokens})")

        rope_by_theta = self._compute_rope_by_theta(hidden_states, position_ids)
        wanted = set(selected_layer_indices or ())
        n_layers = len(self.layers)
        layer_taps: dict[int, torch.Tensor] = {}

        fa_flag = bool(use_flash_attn and self.config.attn_implementation != "sdpa")
        schedule = build_layer_schedule(
            n_layers,
            self.config.recurrence_blocks,
            self.config.recurrence_steps,
        )
        for seg_indices, seg_steps in schedule:
            if not seg_steps:
                i = seg_indices[0]
                cos, sin = rope_by_theta[self._theta_key(self.config.rope_theta[i])]
                hidden_states = self._run_layer(
                    self.layers[i],
                    hidden_states,
                    cos,
                    sin,
                    cu_seqlens=cu_seqlens,
                    max_seqlen=int(max_seqlen),
                    use_flash_attn=fa_flag,
                )
                if i < n_layers - 1 and i in wanted:
                    layer_taps[i] = hidden_states
            else:
                x = hidden_states
                n_laps = len(seg_steps)
                for lap_idx, step in enumerate(seg_steps):
                    is_final_lap = lap_idx == (n_laps - 1)
                    y = x
                    for i in seg_indices:
                        cos, sin = rope_by_theta[self._theta_key(self.config.rope_theta[i])]
                        y = self._run_layer(
                            self.layers[i],
                            y,
                            cos,
                            sin,
                            cu_seqlens=cu_seqlens,
                            max_seqlen=int(max_seqlen),
                            use_flash_attn=fa_flag,
                        )
                        if is_final_lap and i < n_layers - 1 and i in wanted:
                            layer_taps[i] = y
                    x = (x.float() + float(step) * (y.float() - x.float())).to(x.dtype)
                hidden_states = x

        last_hidden = self.norm(hidden_states)
        if (n_layers - 1) in wanted:
            layer_taps[n_layers - 1] = last_hidden

        return {
            "last_hidden_state": last_hidden,
            "layer_taps": layer_taps,
        }


class HerbFoundationForMaskedLM(nn.Module):
    """Stage-1 masked language modeling / span-corruption pretraining wrapper."""

    def __init__(self, config: HerbFoundationConfig, *, prediction_head_size: int | None = None) -> None:
        super().__init__()
        self.config = config
        self.backbone = HerbFoundationModel(config)
        pred_dim = int(prediction_head_size or config.hidden_size)
        self.head = UltrabertMLMPredictionHead(hidden_size=config.hidden_size, prediction_head_size=pred_dim)
        # Untied classification projection (config.tie_word_embeddings == False).
        self.cls = nn.Linear(pred_dim, config.vocab_size, bias=False)
        nn.init.normal_(self.cls.weight, mean=0.0, std=config.initializer_range)

    def forward(
        self,
        input_ids: torch.Tensor,
        *,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.Tensor | None = None,
        labels: torch.Tensor | None = None,
        cu_seqlens: torch.Tensor | None = None,
        max_seqlen: int | None = None,
    ) -> dict[str, Any]:
        if cu_seqlens is not None:
            assert max_seqlen is not None
            bb_out = self.backbone.forward_packed(
                input_ids,
                cu_seqlens=cu_seqlens,
                max_seqlen=max_seqlen,
                position_ids=position_ids,
            )
        else:
            bb_out = self.backbone(
                input_ids,
                attention_mask=attention_mask,
                position_ids=position_ids,
            )
        last_hidden = bb_out["last_hidden_state"]
        with torch.autocast(device_type=last_hidden.device.type, enabled=False):
            proj = self.head(last_hidden.float())
            logits = F.linear(proj, self.cls.weight.float())
            loss = None
            if labels is not None:
                loss = F.cross_entropy(logits.view(-1, self.config.vocab_size), labels.view(-1), ignore_index=-100)
        return {
            "loss": loss,
            "logits": logits,
            "last_hidden_state": last_hidden,
        }


class HerbFoundationForDecisions(nn.Module):
    """System One single-pass decision + span + multimodal-hook model over ``HerbFoundationModel``."""

    def __init__(
        self,
        config: HerbFoundationConfig,
        *,
        with_span_head: bool = False,
        span_proj_dim: int = 192,
        max_span_tokens: int = 64,
        cal_span_t: float = 1.0,
        label_scale: float = 10.0,
    ) -> None:
        super().__init__()
        self.config = config
        self.backbone = HerbFoundationModel(config)
        self.head = PortableHybridSetAttentionHead(
            hidden_size=config.hidden_size,
            num_layers=config.num_hidden_layers,
            width=config.head_width,
            sab_heads=config.sab_heads,
            sab_ffn=config.sab_ffn,
            scalar_mix_stride=config.scalar_mix_stride,
            use_scalar_mix=config.use_scalar_mix,
            per_type_scalar_mix=config.per_type_scalar_mix,
        ).float()
        self.span_head: SpanBilinearHead | None = (
            SpanBilinearHead(
                hidden_size=config.hidden_size,
                proj_dim=span_proj_dim,
                max_span_tokens=max_span_tokens,
                cal_span_T=cal_span_t,
                label_scale=label_scale,
            ).float()
            if with_span_head
            else None
        )
        self.task_lora_adapters: tuple[str, ...] = ()
        self.modality_lora_attached: bool = False

    def attach_span_head(
        self,
        *,
        proj_dim: int = 192,
        max_span_tokens: int = 64,
        cal_span_t: float = 1.0,
        label_scale: float = 10.0,
    ) -> SpanBilinearHead:
        dev = next(self.backbone.parameters()).device
        self.span_head = SpanBilinearHead(
            hidden_size=self.config.hidden_size,
            proj_dim=proj_dim,
            max_span_tokens=max_span_tokens,
            cal_span_T=cal_span_t,
            label_scale=label_scale,
        ).to(device=dev, dtype=torch.float32)
        return self.span_head

    def attach_task_lora(
        self,
        adapter_names: Sequence[str] = SPAN_MODES,
        *,
        rank: int = 32,
        alpha: float = 64.0,
        targets: Sequence[str] = DEFAULT_MODALITY_LORA_TARGETS,
    ) -> list[str]:
        wrapped = wrap_linears_with_task_lora(
            self.backbone,
            target_suffixes=targets,
            adapter_names=adapter_names,
            rank=rank,
            alpha=alpha,
        )
        self.task_lora_adapters = tuple(adapter_names)
        return wrapped

    def attach_modality_lora(
        self,
        *,
        rank: int = 32,
        alpha: float = 32.0,
        dropout: float = 0.0,
        targets: Sequence[str] = DEFAULT_MODALITY_LORA_TARGETS,
    ) -> list[ModalityLoRALinear]:
        wrapped = _attach_modality_lora(
            self.backbone,
            rank=rank,
            alpha=alpha,
            dropout=dropout,
            targets=targets,
        )
        self.modality_lora_attached = bool(wrapped)
        return wrapped

    def _selected_indices(self) -> list[int]:
        if self.head.scalar_mix is not None:
            return list(self.head.scalar_mix.selected_indices)
        return [self.config.num_hidden_layers - 1]

    def _mix_taps(
        self,
        layer_taps: Mapping[int, torch.Tensor],
        q_types: torch.Tensor,
    ) -> torch.Tensor:
        if self.head.scalar_mix is None:
            return layer_taps[self.config.num_hidden_layers - 1].float()
        return self.head.scalar_mix(layer_taps, q_types=q_types).float()

    def forward_tree_sequence(
        self,
        seq: PackedTreeSequence,
        q_types: Sequence[int],
        *,
        device: torch.device | None = None,
        local_window_radius: int | None = 128,
        allow_state_to_single_q: bool = False,
        adapter_name: str | None = None,
        use_modality_lora: bool = False,
    ) -> list[torch.Tensor]:
        """Score a ``PackedTreeSequence`` under Prefix-Tree Shared Logical RoPE."""
        if len(seq.question_spans) != len(q_types):
            raise ValueError("q_types length must match seq.question_spans length")
        dev = device or next(self.backbone.parameters()).device
        input_ids = torch.as_tensor(seq.input_ids, dtype=torch.long, device=dev).unsqueeze(0)
        pos_ids = torch.as_tensor(seq.logical_pos, dtype=torch.long, device=dev).unsqueeze(0)
        g_mask = torch.as_tensor(
            build_dense_tree_mask_np(
                seq,
                is_causal=False,
                local_window_radius=None,
                allow_state_to_single_q=allow_state_to_single_q,
            ),
            dtype=torch.bool,
            device=dev,
        ).unsqueeze(0)
        l_mask = (
            torch.as_tensor(
                build_dense_tree_mask_np(
                    seq,
                    is_causal=False,
                    local_window_radius=local_window_radius,
                    allow_state_to_single_q=allow_state_to_single_q,
                ),
                dtype=torch.bool,
                device=dev,
            ).unsqueeze(0)
            if local_window_radius is not None
            else None
        )

        with task_lora_context(adapter_name), modality_lora_context(use_modality_lora):
            bb_out = self.backbone(
                input_ids,
                attention_mask=g_mask,
                local_attention_mask=l_mask,
                position_ids=pos_ids,
                use_logical_window=True,
                selected_layer_indices=self._selected_indices(),
            )
        taps = bb_out["layer_taps"]

        # Mix per unique q_type cleanly in FP32
        unique_types = sorted({int(qt) for qt in q_types})
        hidden_by_type = {
            ut: self._mix_taps(taps, torch.tensor([ut], dtype=torch.long, device=dev))[0]
            for ut in unique_types
        }
        out: list[torch.Tensor] = []
        for q_span, o_spans, qt in zip(seq.question_spans, seq.option_spans, q_types):
            h_q = hidden_by_type[int(qt)]
            q_vec = self.head.span_pool.pool_spans(h_q, [q_span], role="question")[0]
            o_vecs = self.head.span_pool.pool_spans(h_q, o_spans, role="option")
            k = len(o_spans)
            opt_mask = torch.ones((1, k), dtype=torch.bool, device=dev)
            qt_t = torch.tensor([int(qt)], dtype=torch.long, device=dev)
            kn_t = torch.tensor([k], dtype=torch.long, device=dev)
            logits = self.head.score_pooled(q_vec.unsqueeze(0), o_vecs.unsqueeze(0), opt_mask, qt_t, kn_t)
            out.append(logits[0])
        return out

    def forward_packed_decisions(
        self,
        input_ids: torch.Tensor,           # [T]
        cu_seqlens: torch.Tensor,          # [B + 1]
        max_seqlen: int,
        q_spans: Sequence[tuple[int, int]],
        o_spans_list: Sequence[Sequence[tuple[int, int]]],
        q_types: Sequence[int],
        *,
        adapter_name: str | None = None,
        use_modality_lora: bool = False,
        use_flash_attn: bool = True,
    ) -> torch.Tensor:
        """Packed varlen forward matching Rust ``herb-serve`` ``forward_tapped_spans_packed``."""
        dev = input_ids.device
        b_sz = len(q_spans)
        if b_sz == 0:
            return torch.zeros((0, 0), dtype=torch.float32, device=dev)
        with task_lora_context(adapter_name), modality_lora_context(use_modality_lora):
            bb_out = self.backbone.forward_packed(
                input_ids,
                cu_seqlens=cu_seqlens,
                max_seqlen=max_seqlen,
                selected_layer_indices=self._selected_indices(),
                use_flash_attn=use_flash_attn,
            )
        taps = bb_out["layer_taps"]
        cu_list = cu_seqlens.tolist()

        q_vecs_list: list[torch.Tensor] = []
        o_vecs_list: list[torch.Tensor] = []
        k_list: list[int] = []
        for b in range(b_sz):
            s, e = int(cu_list[b]), int(cu_list[b + 1])
            item_taps = {idx: t[s:e].unsqueeze(0) for idx, t in taps.items()}
            qt_t = torch.tensor([int(q_types[b])], dtype=torch.long, device=dev)
            mixed = self._mix_taps(item_taps, qt_t)[0]
            q_vecs_list.append(self.head.span_pool.pool_spans(mixed, [q_spans[b]], role="question")[0])
            o_vecs_list.append(self.head.span_pool.pool_spans(mixed, o_spans_list[b], role="option"))
            k_list.append(len(o_spans_list[b]))

        max_k = max(max(k_list), 1)
        q_vecs = torch.stack(q_vecs_list, dim=0)
        o_vecs = q_vecs.new_zeros((b_sz, max_k, self.config.hidden_size))
        opt_mask = torch.zeros((b_sz, max_k), dtype=torch.bool, device=dev)
        for b, (ov, k_b) in enumerate(zip(o_vecs_list, k_list)):
            if k_b > 0:
                o_vecs[b, :k_b] = ov
                opt_mask[b, :k_b] = True

        return self.head.score_pooled(
            q_vecs,
            o_vecs,
            opt_mask,
            torch.tensor(list(q_types), dtype=torch.long, device=dev),
            torch.tensor(k_list, dtype=torch.long, device=dev),
        )

    def forward_span(
        self,
        input_ids: torch.Tensor,
        *,
        attention_mask: torch.Tensor | None = None,
        target_mask: torch.Tensor | None = None,
        e_labels: torch.Tensor | None = None,
        adapter_name: str | None = "ner",
    ) -> dict[str, torch.Tensor | None]:
        """Run full-bidirectional backbone under ``task_lora_context`` + ``SpanBilinearHead``."""
        if self.span_head is None:
            raise RuntimeError("SpanBilinearHead not attached; call attach_span_head() first.")
        with task_lora_context(adapter_name):
            bb_out = self.backbone(input_ids, attention_mask=attention_mask)
        h_last = bb_out["last_hidden_state"].float()
        mask = target_mask if target_mask is not None else attention_mask
        return self.span_head(h_last, attention_mask=mask, e_labels=e_labels)


def assemble_system_one_ids(
    state_ids: Sequence[int],
    question_ids: Sequence[int],
    option_ids_list: Sequence[Sequence[int]],
    *,
    bos_token_id: int = HERB_SPECIAL_TOKENS["bos_token_id"],
    sep_token_id: int = HERB_SPECIAL_TOKENS["sep_token_id"],
    max_seq_len: int = 32768,
) -> dict[str, Any]:
    """Assemble ``[BOS, state..., SEP, q..., SEP, o_0..., ...]`` matching ``render.rs::assemble_sequence``."""
    qo_len = (1 + len(question_ids)) + sum(1 + len(o) for o in option_ids_list)
    if 1 + qo_len > max_seq_len:
        raise ValueError(f"Q+O ({1 + qo_len}) exceed max_seq_len={max_seq_len}")
    room = max_seq_len - 1 - qo_len
    trimmed_state = list(state_ids[:room])

    ids: list[int] = [int(bos_token_id)]
    ids.extend(int(t) for t in trimmed_state)

    q_start = len(ids) + 1
    ids.append(int(sep_token_id))
    ids.extend(int(t) for t in question_ids)
    q_span = (q_start, len(ids))

    o_spans: list[tuple[int, int]] = []
    for o_ids in option_ids_list:
        o_start = len(ids) + 1
        ids.append(int(sep_token_id))
        ids.extend(int(t) for t in o_ids)
        o_spans.append((o_start, len(ids)))

    return {
        "input_ids": ids,
        "q_span": q_span,
        "o_spans": o_spans,
        "truncated_state_tokens": max(0, len(state_ids) - len(trimmed_state)),
    }


def _backbone_safetensors_state_dict(
    backbone: HerbFoundationModel,
    *,
    dtype: torch.dtype = torch.bfloat16,
) -> dict[str, torch.Tensor]:
    """Extract exact Rust-compatible backbone state dict (strips LoRA tensors if attached)."""
    out: dict[str, torch.Tensor] = {}
    for k, v in backbone.state_dict().items():
        if k.endswith(".lora_A") or k.endswith(".lora_B") or ".lora_A." in k or ".lora_B." in k:
            continue
        out[k] = v.detach().cpu().to(dtype=dtype).contiguous()
    return out


def export_herb_bundle(
    model: HerbFoundationForDecisions | HerbFoundationModel,
    out_dir: str | Path,
    *,
    backbone_dtype: torch.dtype = torch.bfloat16,
    quantize: Literal["fp8", "int8"] | None = None,
    cal_a: Sequence[float] = (0.0, 0.0, 0.0),
    cal_b: Sequence[float] = (0.0, 0.0, 0.0),
    max_seq_len: int = 32768,
    tokenizer_dir: str | Path | None = None,
    span_adapter_modes: Sequence[str] = (),
) -> dict[str, Any]:
    """Export a Candle Rust ``herb-serve`` compatible model directory.

    Writes ``config.json``, ``model.safetensors`` (BF16/FP32 or per-channel FP8/INT8),
    ``joint_head_config.json``, ``joint_head.safetensors`` (strictly 0-D FP32 ``rank_gate``),
    ``decision_config.json``, and optional tokenizer/adapter artifacts.
    """
    from safetensors.torch import save_file

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    backbone = model.backbone if isinstance(model, HerbFoundationForDecisions) else model
    cfg = backbone.config
    cfg_dict = cfg.to_dict()

    raw_sd = _backbone_safetensors_state_dict(backbone, dtype=backbone_dtype)
    if quantize is not None:
        from importlib.util import module_from_spec, spec_from_file_location

        eq_path = Path(__file__).resolve().parents[3] / "deploy" / "hf_endpoint" / "export_quants.py"
        spec = spec_from_file_location("herb_export_quants", eq_path)
        assert spec is not None and spec.loader is not None
        eq_mod = module_from_spec(spec)
        spec.loader.exec_module(eq_mod)

        expected = cfg.num_hidden_layers * 7
        raw_sd, q_count = eq_mod.quantize_encoder_state_dict(raw_sd, quantize, expected_layers=expected)
        cfg_dict = eq_mod.build_quant_config(cfg_dict, quantize, quantized_layers=q_count)

    (out / "config.json").write_text(json.dumps(cfg_dict, indent=2) + "\n", encoding="utf-8")
    save_file(raw_sd, str(out / "model.safetensors"))

    if isinstance(model, HerbFoundationForDecisions):
        head_sd = normalize_portable_head_state_dict(model.head.state_dict())
        save_file(head_sd, str(out / "joint_head.safetensors"))
        jh_cfg = {
            "kind": "hybrid_sab",
            "hidden_size": int(cfg.hidden_size),
            "num_layers": int(cfg.num_hidden_layers),
            "width": int(model.head.width),
            "sab_heads": int(model.head.sab.num_heads),
            "sab_ffn": int(model.head.sab.ffn_in.out_features),
            "scalar_mix_stride": int(cfg.scalar_mix_stride),
            "use_scalar_mix": bool(model.head.use_scalar_mix),
            "per_type_scalar_mix": bool(model.head.per_type_scalar_mix),
        }
        (out / "joint_head_config.json").write_text(json.dumps(jh_cfg, indent=2) + "\n", encoding="utf-8")

        dc = {
            "backbone_id": cfg.tier_name or "ericlewis/herb-foundation",
            "max_seq_len": int(max_seq_len),
            "max_position_window": int(cfg.max_position_embeddings),
            "cal_a": [float(x) for x in cal_a],
            "cal_b": [float(x) for x in cal_b],
        }
        (out / "decision_config.json").write_text(json.dumps(dc, indent=2) + "\n", encoding="utf-8")

        for mode in span_adapter_modes:
            export_span_adapter_state_dict(
                backbone,
                mode,
                head=model.span_head,
                dtype=backbone_dtype,
                path=out / "adapters" / f"span_{mode}.safetensors",
            )

    if tokenizer_dir is not None:
        tdir = Path(tokenizer_dir)
        for fname in ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json"):
            src = tdir / fname
            if src.is_file():
                shutil.copy2(src, out / fname)

    return {
        "out_dir": str(out),
        "backbone_tensors": len(raw_sd),
        "quantize": quantize,
        "rank_gate_shape": list(head_sd["rank_gate"].shape) if isinstance(model, HerbFoundationForDecisions) else None,
    }


def _dequantize_backbone_sd(sd: Mapping[str, torch.Tensor], dtype: torch.dtype) -> dict[str, torch.Tensor]:
    out: dict[str, torch.Tensor] = {}
    for k, v in sd.items():
        if k.endswith("_scale"):
            continue
        scale_key = f"{k}_scale"
        if scale_key in sd:
            sc = sd[scale_key].float()
            vf = v.float()
            if sc.ndim == 1 and vf.ndim >= 2 and sc.numel() == vf.shape[0]:
                vf = vf * sc.view(-1, *([1] * (vf.ndim - 1)))
            else:
                vf = vf * sc
            out[k] = vf.to(dtype=dtype)
        else:
            out[k] = v.to(dtype=dtype)
    return out


def load_herb_bundle(
    bundle_dir: str | Path,
    *,
    device: str | torch.device = "cpu",
    dtype: torch.dtype = torch.float32,
) -> HerbFoundationForDecisions:
    """Load an exported ``HerbFoundationForDecisions`` bundle (including FP8/INT8 dequant)."""
    from safetensors.torch import load_file

    bdir = Path(bundle_dir)
    cfg = HerbFoundationConfig.from_pretrained(bdir)
    jh_path = bdir / "joint_head_config.json"
    if jh_path.is_file():
        jh_cfg = json.loads(jh_path.read_text(encoding="utf-8"))
        cfg.head_width = int(jh_cfg.get("width", cfg.head_width))
        cfg.sab_heads = int(jh_cfg.get("sab_heads", cfg.sab_heads))
        cfg.sab_ffn = int(jh_cfg.get("sab_ffn", cfg.sab_ffn))
        cfg.scalar_mix_stride = int(jh_cfg.get("scalar_mix_stride", cfg.scalar_mix_stride))
        cfg.use_scalar_mix = bool(jh_cfg.get("use_scalar_mix", cfg.use_scalar_mix))
        cfg.per_type_scalar_mix = bool(jh_cfg.get("per_type_scalar_mix", cfg.per_type_scalar_mix))

    model = HerbFoundationForDecisions(cfg)
    raw_bb = load_file(str(bdir / "model.safetensors"), device="cpu")
    deq_bb = _dequantize_backbone_sd(raw_bb, dtype=dtype)
    model.backbone.load_state_dict(deq_bb, strict=True)
    model.backbone.to(device=device, dtype=dtype)

    head_path = bdir / "joint_head.safetensors"
    if head_path.is_file():
        raw_head = load_file(str(head_path), device="cpu")
        if "rank_gate" in raw_head and raw_head["rank_gate"].shape != ():
            raise ValueError(
                f"Expected scalar rank_gate with shape (), got {tuple(raw_head['rank_gate'].shape)}"
            )
        model.head.load_state_dict({k: v.float() for k, v in raw_head.items()}, strict=True)
        model.head.to(device=device, dtype=torch.float32)

    return model
