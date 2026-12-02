"""Herb-Omni v3 ("No-Bridge" Early-Fusion) Architecture Module.

Drops both external cross-attention bridges (`VisionCrossAttnBridge` and
`AudioCrossAttnBridge`) and performs unified early-fusion directly inside
bidirectional `UltraBERT-150M` (`num_hidden_layers` resolved dynamically,
default 24 layers `L0..23`, `hidden_size=768`) via:

1. **Inline `<asset>` Span Injection (`splice_inline_media_embeds`):**
   Replaces `<asset_key>` placeholder token spans inside `UltraBERT`
   `inputs_embeds` with boundary-wrapped projected media tensors
   `[<img_start>, patches, <img_end>]` or `[<aud_start>, frames, <aud_end>]`
   (plus prefix fallback when no `<asset>` placeholder appears in text),
   tracking exact `(start, end, content_start, content_end, hp, wp, hg, wg)`
   coordinates so all `N` bidirectional layers jointly attend across
   `image_1 <-> image_2 <-> audio <-> JSON state <-> question <-> options`.

2. **ContextVar-Gated Modality LoRA (`ModalityLoRALinear`):**
   Thread- and task-safe `ContextVar` gate (`modality_lora_context(active=...)`)
   with flat Candle-compatible safetensors layout:
   `backbone.layers.{i}.{self_attn|mlp}.{proj}.lora_A` (`[r, in]`) and
   `.lora_B` (`[out, r]`, zero-initialized). Guarantees exact `0.000000` max abs
   diff on text-only calls (`active=False`) and supports `merge_modality_lora()`
   (`W + (alpha/r) * B @ A`) for `HERB_MERGE_MODALITY_LORA=1` `0.00ms` overhead
   on multimodal-only serving replicas.

3. **Bridge-Free `SpatialBoxHeadV3`:**
   Reads last-layer `UltraBERT` contextualized visual patch hidden states at the
   spliced target-scene span `[content_start : content_start + hg*wg]` fused
   with pre-shuffle high-resolution `SigLIP2` patch tokens `[hp*wp, vis_dim]`
   via a lightweight 2-level UNet/FPN skip conv -> dense foreground mask +
   marginal 1D `(top, left, bottom, right)` edge distributions + calibrated
   IoU/presence `confidence`. Works identically for single-image and multi-image
   cross-reference with zero bespoke cross-image adapters.

4. **Shared-State Block-Diagonal Multi-Question Packing:**
   `build_shared_state_block_diag_mask(prefix_len, q_lens)` and
   `build_shared_state_position_ids(prefix_len, q_lens)` pack `K` questions
   (e.g., `6q` TypeSafe Payload 2) behind a single shared `[media + state]`
   prefix with strict zero sibling attention (`q_k` never attends to `q_j`) and
   zero question-to-prefix leakage, enabling Candle dense SDPA fast-path for
   `total_len <= 1024` and `MediaContextCache` + batched FA2 `varlen` fallback
   when `total_len > 1024`.
"""

from __future__ import annotations

import contextlib
import math
import os
import re
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import Any, Iterator, Literal, Mapping, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

# ---------------------------------------------------------------------------
# Constants & Backward-Compatible Config Helpers
# ---------------------------------------------------------------------------

FUSION_MODE_BRIDGE: Literal["bridge"] = "bridge"
FUSION_MODE_EARLY_INLINE: Literal["early_inline"] = "early_inline"

DEFAULT_MODALITY_LORA_TARGETS: tuple[str, ...] = (
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
)

# Locked live L4 / GB10 token budgets (#143 / #146):
# - 64 tokens/image = 256 raw SigLIP2 patches + 2x2 PixelShuffle (~11.1ms 4-img 6q packed on L4)
# - 144 tokens/image = 576 raw SigLIP2 patches + 2x2 PixelShuffle (~13.9-16ms 4-img 6q packed on L4)
DEFAULT_IMAGE_TOKENS: int = 64
HIGHRES_BOX_TOKENS: int = 144
SHARED_STATE_DENSE_SDPA_MAX_LEN: int = 1024

_ASSET_PLACEHOLDER_RE = re.compile(r"<([A-Za-z0-9_.:-]+)>")

_BACKBONE_PARENT_TO_TARGETS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("self_attn", ("q_proj", "k_proj", "v_proj", "o_proj")),
    ("mlp", ("gate_proj", "up_proj", "down_proj")),
)


def resolve_fusion_mode(config: Mapping[str, Any] | Any) -> Literal["bridge", "early_inline"]:
    """Resolve `fusion_mode` with strict backward compatibility for v2.1/v2.2.

    When `fusion_mode` is absent from a legacy `config.json`, defaults to
    `"bridge"` so existing `HerbMultimodalForDecisions` (`v2.1`/`v2.2`)
    checkpoints remain 100% unaffected.
    """
    raw: Any
    if isinstance(config, Mapping):
        raw = config.get("fusion_mode", FUSION_MODE_BRIDGE)
    else:
        raw = getattr(config, "fusion_mode", FUSION_MODE_BRIDGE)
    mode = str(raw or FUSION_MODE_BRIDGE).strip().lower()
    if mode not in (FUSION_MODE_BRIDGE, FUSION_MODE_EARLY_INLINE):
        raise ValueError(
            f"Unsupported fusion_mode={raw!r}; expected {FUSION_MODE_BRIDGE!r} or {FUSION_MODE_EARLY_INLINE!r}."
        )
    return mode  # type: ignore[return-value]


def should_merge_modality_lora_from_env(env: Mapping[str, str] | None = None) -> bool:
    """Return True when `HERB_MERGE_MODALITY_LORA=1` requests load-time LoRA merge."""
    source = os.environ if env is None else env
    val = str(source.get("HERB_MERGE_MODALITY_LORA", "")).strip().lower()
    return val in {"1", "true", "yes", "on"}


@dataclass
class ModalityLoRAConfig:
    """Configuration for ContextVar-gated flat Modality LoRA adapters."""

    rank: int = 32
    alpha: float = 32.0
    targets: tuple[str, ...] = DEFAULT_MODALITY_LORA_TARGETS
    dropout: float = 0.0
    start_layer: int = 0
    end_layer: int | None = None

    def __post_init__(self) -> None:
        self.rank = int(self.rank)
        self.alpha = float(self.alpha)
        self.dropout = float(self.dropout)
        self.start_layer = int(self.start_layer)
        self.end_layer = None if self.end_layer is None else int(self.end_layer)
        self.targets = tuple(str(t) for t in self.targets)
        if self.rank < 0:
            raise ValueError(f"modality_lora.rank must be >= 0, got {self.rank}")
        if self.dropout < 0.0 or self.dropout >= 1.0:
            raise ValueError(f"modality_lora.dropout must be in [0, 1), got {self.dropout}")

    @property
    def scaling(self) -> float:
        return self.alpha / float(max(1, self.rank))

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "rank": self.rank,
            "alpha": self.alpha,
            "targets": list(self.targets),
        }
        if self.dropout > 0.0:
            out["dropout"] = self.dropout
        if self.start_layer != 0:
            out["start_layer"] = self.start_layer
        if self.end_layer is not None:
            out["end_layer"] = self.end_layer
        return out

    @classmethod
    def from_dict(cls, data: Mapping[str, Any] | None) -> "ModalityLoRAConfig":
        if not data:
            return cls()
        return cls(
            rank=int(data.get("rank", 32)),
            alpha=float(data.get("alpha", 32.0)),
            targets=tuple(data.get("targets", DEFAULT_MODALITY_LORA_TARGETS)),
            dropout=float(data.get("dropout", 0.0)),
            start_layer=int(data.get("start_layer", 0)),
            end_layer=data.get("end_layer"),
        )


@dataclass
class HerbOmniV3Config:
    """Configuration for Herb-Omni v3 ("No-Bridge" Early-Fusion).

    Matches Candle/Rust serving co-design pins (`#136`) and locked L4/GB10
    token budgets (`#143`/`#146`). Layer counts are dynamic (`num_hidden_layers`,
    default `24` for `UltraBERT-150M` `v1.1.4` `6bff1d3c`).
    """

    model_type: str = "herb_multimodal"
    fusion_mode: Literal["early_inline", "bridge"] = FUSION_MODE_EARLY_INLINE
    has_vision_fusion: bool = False
    has_audio_fusion: bool = False
    box_head_version: int = 3

    # Dynamic UltraBERT backbone geometry (never hardcode 22 or 24 in loops!)
    num_hidden_layers: int = 24
    hidden_size: int = 768
    intermediate_size: int = 1024
    num_attention_heads: int = 6
    num_key_value_heads: int = 6
    vocab_size: int = 49152

    # Vision (SigLIP2-NaFlex + NaFlexPixelShuffleProjector)
    has_vision: bool = True
    vision_type: str = "siglip2_naflex"
    vision_hidden_size: int = 768
    vision_projector_hidden_size: int = 768
    vision_pixel_shuffle_factor: int = 2
    default_image_tokens: int = DEFAULT_IMAGE_TOKENS
    highres_box_tokens: int = HIGHRES_BOX_TOKENS
    vision_max_num_patches: int = 256  # 256 raw -> 64 projected tokens at scale=2

    # Audio (Dasheng + DashengAudioProjector)
    has_audio: bool = True
    audio_type: str = "dasheng"
    audio_hidden_size: int = 768
    audio_projector_hidden_size: int = 768
    audio_pool_stride: int = 4

    # Bridge-free SpatialBoxHeadV3
    has_box_head: bool = True
    box_head_dim: int = 256

    # ContextVar-gated flat Modality LoRA
    modality_lora: ModalityLoRAConfig = field(default_factory=ModalityLoRAConfig)

    # Serving attention packing threshold (#136 pin 4)
    shared_state_dense_sdpa_max_len: int = SHARED_STATE_DENSE_SDPA_MAX_LEN

    # Unified single-temperature calibration parameters [choice, score, noul]
    cal_a: list[float] = field(default_factory=lambda: [0.0, 0.0, 0.0])
    cal_b: list[float] = field(default_factory=lambda: [0.0, 0.0, 0.0])

    def __post_init__(self) -> None:
        self.fusion_mode = resolve_fusion_mode({"fusion_mode": self.fusion_mode})
        self.has_vision_fusion = bool(self.has_vision_fusion)
        self.has_audio_fusion = bool(self.has_audio_fusion)
        self.box_head_version = int(self.box_head_version)
        self.num_hidden_layers = int(self.num_hidden_layers)
        self.hidden_size = int(self.hidden_size)
        self.vision_hidden_size = int(self.vision_hidden_size)
        self.vision_projector_hidden_size = int(self.vision_projector_hidden_size)
        self.vision_pixel_shuffle_factor = int(self.vision_pixel_shuffle_factor)
        self.default_image_tokens = int(self.default_image_tokens)
        self.highres_box_tokens = int(self.highres_box_tokens)
        self.vision_max_num_patches = int(self.vision_max_num_patches)
        self.audio_hidden_size = int(self.audio_hidden_size)
        self.audio_projector_hidden_size = int(self.audio_projector_hidden_size)
        self.audio_pool_stride = int(self.audio_pool_stride)
        self.box_head_dim = int(self.box_head_dim)
        self.shared_state_dense_sdpa_max_len = int(self.shared_state_dense_sdpa_max_len)

        if isinstance(self.modality_lora, Mapping):
            self.modality_lora = ModalityLoRAConfig.from_dict(self.modality_lora)

        if self.fusion_mode == FUSION_MODE_EARLY_INLINE:
            if self.has_vision_fusion or self.has_audio_fusion:
                raise ValueError(
                    "HerbOmniV3 early_inline mode forbids cross-attention bridges: "
                    "has_vision_fusion and has_audio_fusion must both be False."
                )
        if self.num_hidden_layers <= 0:
            raise ValueError(f"num_hidden_layers must be > 0, got {self.num_hidden_layers}")
        if self.vision_pixel_shuffle_factor <= 0:
            raise ValueError(
                f"vision_pixel_shuffle_factor must be > 0, got {self.vision_pixel_shuffle_factor}"
            )
        if self.audio_pool_stride <= 0:
            raise ValueError(f"audio_pool_stride must be > 0, got {self.audio_pool_stride}")

    def max_raw_patches_for_mode(self, *, high_res: bool = False) -> int:
        """Compute SigLIP2 raw patch budget from projected token budget & shuffle stride."""
        tok_budget = self.highres_box_tokens if high_res else self.default_image_tokens
        return int(tok_budget) * (self.vision_pixel_shuffle_factor**2)

    def to_dict(self) -> dict[str, Any]:
        """Serialize to Candle-compatible `config.json` dictionary."""
        return {
            "model_type": self.model_type,
            "architectures": ["HerbOmniV3ForDecisions"],
            "fusion_mode": self.fusion_mode,
            "has_vision": self.has_vision,
            "has_audio": self.has_audio,
            "has_box_head": self.has_box_head,
            "has_vision_fusion": self.has_vision_fusion,
            "has_audio_fusion": self.has_audio_fusion,
            "box_head_version": self.box_head_version,
            "box_head_dim": self.box_head_dim,
            "num_hidden_layers": self.num_hidden_layers,
            "hidden_size": self.hidden_size,
            "intermediate_size": self.intermediate_size,
            "num_attention_heads": self.num_attention_heads,
            "num_key_value_heads": self.num_key_value_heads,
            "vocab_size": self.vocab_size,
            "vision_type": self.vision_type,
            "vision_hidden_size": self.vision_hidden_size,
            "vision_projector_hidden_size": self.vision_projector_hidden_size,
            "vision_pixel_shuffle_factor": self.vision_pixel_shuffle_factor,
            "default_image_tokens": self.default_image_tokens,
            "highres_box_tokens": self.highres_box_tokens,
            "vision_max_num_patches": self.vision_max_num_patches,
            "audio_type": self.audio_type,
            "audio_hidden_size": self.audio_hidden_size,
            "audio_projector_hidden_size": self.audio_projector_hidden_size,
            "audio_pool_stride": self.audio_pool_stride,
            "modality_lora": self.modality_lora.to_dict(),
            "shared_state_dense_sdpa_max_len": self.shared_state_dense_sdpa_max_len,
            "cal_a": list(self.cal_a),
            "cal_b": list(self.cal_b),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "HerbOmniV3Config":
        text_cfg = data.get("text_config") if isinstance(data.get("text_config"), Mapping) else {}
        vis_cfg = data.get("vision_config") if isinstance(data.get("vision_config"), Mapping) else {}
        aud_cfg = data.get("audio_config") if isinstance(data.get("audio_config"), Mapping) else {}
        fusion_mode = resolve_fusion_mode(data)
        return cls(
            model_type=str(data.get("model_type", "herb_multimodal")),
            fusion_mode=fusion_mode,
            has_vision_fusion=bool(data.get("has_vision_fusion", False)),
            has_audio_fusion=bool(data.get("has_audio_fusion", False)),
            box_head_version=int(data.get("box_head_version", 3)),
            num_hidden_layers=int(
                data.get("num_hidden_layers", text_cfg.get("num_hidden_layers", 24))
            ),
            hidden_size=int(data.get("hidden_size", text_cfg.get("hidden_size", 768))),
            intermediate_size=int(
                data.get("intermediate_size", text_cfg.get("intermediate_size", 1024))
            ),
            num_attention_heads=int(
                data.get("num_attention_heads", text_cfg.get("num_attention_heads", 6))
            ),
            num_key_value_heads=int(
                data.get("num_key_value_heads", text_cfg.get("num_key_value_heads", 6))
            ),
            vocab_size=int(data.get("vocab_size", text_cfg.get("vocab_size", 49152))),
            has_vision=bool(data.get("has_vision", True)),
            vision_type=str(data.get("vision_type", "siglip2_naflex")),
            vision_hidden_size=int(
                data.get("vision_hidden_size", vis_cfg.get("hidden_size", 768))
            ),
            vision_projector_hidden_size=int(data.get("vision_projector_hidden_size", 768)),
            vision_pixel_shuffle_factor=int(data.get("vision_pixel_shuffle_factor", 2)),
            default_image_tokens=int(data.get("default_image_tokens", DEFAULT_IMAGE_TOKENS)),
            highres_box_tokens=int(data.get("highres_box_tokens", HIGHRES_BOX_TOKENS)),
            vision_max_num_patches=int(data.get("vision_max_num_patches", 256)),
            has_audio=bool(data.get("has_audio", True)),
            audio_type=str(data.get("audio_type", "dasheng")),
            audio_hidden_size=int(
                data.get("audio_hidden_size", aud_cfg.get("embed_dim", 768))
            ),
            audio_projector_hidden_size=int(data.get("audio_projector_hidden_size", 768)),
            audio_pool_stride=int(data.get("audio_pool_stride", 4)),
            has_box_head=bool(data.get("has_box_head", True)),
            box_head_dim=int(data.get("box_head_dim", 256)),
            modality_lora=ModalityLoRAConfig.from_dict(data.get("modality_lora")),
            shared_state_dense_sdpa_max_len=int(
                data.get("shared_state_dense_sdpa_max_len", SHARED_STATE_DENSE_SDPA_MAX_LEN)
            ),
            cal_a=[float(x) for x in data.get("cal_a", [0.0, 0.0, 0.0])],
            cal_b=[float(x) for x in data.get("cal_b", [0.0, 0.0, 0.0])],
        )


# ---------------------------------------------------------------------------
# ContextVar-Gated Flat Modality LoRA (0.000000 Text-Only Diff + Mergeable)
# ---------------------------------------------------------------------------

_ACTIVE_MODALITY_LORA: ContextVar[bool | torch.Tensor] = ContextVar(
    "herb_omni_v3_modality_lora", default=False
)


@contextlib.contextmanager
def modality_lora_context(active: bool | torch.Tensor = True) -> Iterator[None]:
    """Thread/async-safe ContextVar gate controlling `ModalityLoRALinear` layers.

    - `active=False`: every `ModalityLoRALinear` executes `F.linear(x, weight, bias)`
      directly with zero extra ops -> exact `0.000000` max abs diff vs base weights.
    - `active=True`: applies `(alpha / r) * x @ A^T @ B^T` across all wrapped layers.
    - `active=Tensor([B])`: per-sample gate (`0.0` for text-only rows, `1.0` for
      multimodal rows) for mixed-modality training batches.
    """
    value: bool | torch.Tensor = active if isinstance(active, torch.Tensor) else bool(active)
    token = _ACTIVE_MODALITY_LORA.set(value)
    try:
        yield
    finally:
        _ACTIVE_MODALITY_LORA.reset(token)


def is_modality_lora_active() -> bool | torch.Tensor:
    """Inspect the current ContextVar modality LoRA gate state."""
    return _ACTIVE_MODALITY_LORA.get()


class ModalityLoRALinear(nn.Module):
    """Drop-in `nn.Linear` wrapper with ContextVar gate and flat Candle safetensors keys.

    Preserves base parameter names (`weight`, `bias`) AND registers flat LoRA
    parameters (`lora_A` `[rank, in_features]`, `lora_B` `[out_features, rank]`,
    zero-initialized) directly on the module so state-dict keys match Candle
    `#136` pin 3 exactly:
      - `backbone.layers.{i}.{self_attn|mlp}.{proj}.weight`
      - `backbone.layers.{i}.{self_attn|mlp}.{proj}.lora_A`
      - `backbone.layers.{i}.{self_attn|mlp}.{proj}.lora_B`
    """

    def __init__(
        self,
        base_linear: nn.Linear,
        *,
        rank: int = 32,
        alpha: float = 32.0,
        dropout: float = 0.0,
        lora_dtype: torch.dtype = torch.float32,
    ) -> None:
        super().__init__()
        if not isinstance(base_linear, nn.Linear):
            raise TypeError(f"Expected nn.Linear, got {type(base_linear).__name__}")
        if int(rank) <= 0:
            raise ValueError(f"ModalityLoRALinear rank must be > 0, got {rank}")

        self.in_features = int(base_linear.in_features)
        self.out_features = int(base_linear.out_features)
        self.rank = int(rank)
        self.alpha = float(alpha)
        self.scaling = self.alpha / float(self.rank)
        self._merged: bool = False

        # Keep exact base parameter references and names (`weight`, `bias`).
        self.weight = base_linear.weight
        self.bias = base_linear.bias

        dev = base_linear.weight.device
        self.lora_A = nn.Parameter(
            torch.empty((self.rank, self.in_features), device=dev, dtype=lora_dtype)
        )
        self.lora_B = nn.Parameter(
            torch.zeros((self.out_features, self.rank), device=dev, dtype=lora_dtype)
        )
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        self.dropout: nn.Module = nn.Dropout(p=float(dropout)) if float(dropout) > 0.0 else nn.Identity()

    @property
    def is_merged(self) -> bool:
        return self._merged

    def _delta_weight(self) -> torch.Tensor:
        return (self.lora_B.detach().float() @ self.lora_A.detach().float()) * self.scaling

    @torch.no_grad()
    def merge_modality_lora(self) -> None:
        """Fold `(alpha / r) * B @ A` into `self.weight` in-place (idempotent)."""
        if self._merged:
            return
        delta = self._delta_weight().to(device=self.weight.device, dtype=self.weight.dtype)
        self.weight.data.add_(delta)
        self._merged = True

    @torch.no_grad()
    def unmerge_modality_lora(self) -> None:
        """Subtract `(alpha / r) * B @ A` from `self.weight` in-place (idempotent)."""
        if not self._merged:
            return
        delta = self._delta_weight().to(device=self.weight.device, dtype=self.weight.dtype)
        self.weight.data.sub_(delta)
        self._merged = False

    @torch.no_grad()
    def to_merged_linear(self) -> nn.Linear:
        """Materialize a plain `nn.Linear` with `W + (alpha / r) * B @ A` (`0.00ms` overhead)."""
        linear = nn.Linear(
            self.in_features,
            self.out_features,
            bias=self.bias is not None,
            device=self.weight.device,
            dtype=self.weight.dtype,
        )
        w = self.weight.detach().clone()
        if not self._merged:
            w.add_(self._delta_weight().to(device=w.device, dtype=w.dtype))
        linear.weight.copy_(w)
        if self.bias is not None and linear.bias is not None:
            linear.bias.copy_(self.bias.detach())
        return linear

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = F.linear(x, self.weight, self.bias)
        if self._merged:
            return out

        gate = _ACTIVE_MODALITY_LORA.get()
        if gate is False:
            return out

        dev_type = x.device.type if x.device.type in ("cpu", "cuda") else "cpu"
        with torch.autocast(device_type=dev_type, enabled=False):
            xf = self.dropout(x.float())
            h = F.linear(xf, self.lora_A.float())
            delta = F.linear(h, self.lora_B.float()) * self.scaling

        delta = delta.to(dtype=out.dtype)
        if isinstance(gate, torch.Tensor):
            mask = gate.to(device=out.device, dtype=out.dtype).view(-1, *([1] * (out.ndim - 1)))
            return out + delta * mask
        return out + delta

    def extra_repr(self) -> str:
        return (
            f"in_features={self.in_features}, out_features={self.out_features}, "
            f"bias={self.bias is not None}, rank={self.rank}, alpha={self.alpha}, "
            f"merged={self._merged}"
        )


def attach_modality_lora(
    backbone: nn.Module,
    *,
    rank: int = 32,
    alpha: float = 32.0,
    dropout: float = 0.0,
    targets: Sequence[str] = DEFAULT_MODALITY_LORA_TARGETS,
    start_layer: int = 0,
    end_layer: int | None = None,
    lora_dtype: torch.dtype = torch.float32,
) -> list[ModalityLoRALinear]:
    """Attach `ModalityLoRALinear` dynamically across all `backbone.layers[start:end]`.

    Never hardcodes 22 or 24 layers: resolves layer count directly from
    `len(backbone.layers)` so any `UltraBERT` depth works cleanly.
    """
    if int(rank) <= 0:
        return []
    layers = getattr(backbone, "layers", None)
    if layers is None:
        raise ValueError("Backbone must expose a `layers` ModuleList/sequence for attach_modality_lora().")

    target_set = set(str(t) for t in targets)
    num_layers = len(layers)
    lo = max(0, int(start_layer))
    hi = num_layers if end_layer is None else min(num_layers, int(end_layer))

    wrapped: list[ModalityLoRALinear] = []
    for idx in range(lo, hi):
        layer = layers[idx]
        for parent_attr, known_projs in _BACKBONE_PARENT_TO_TARGETS:
            parent = getattr(layer, parent_attr, None)
            if parent is None:
                continue
            for proj_name in known_projs:
                if proj_name not in target_set:
                    continue
                child = getattr(parent, proj_name, None)
                if child is None:
                    continue
                if isinstance(child, ModalityLoRALinear):
                    wrapped.append(child)
                    continue
                if not isinstance(child, nn.Linear):
                    continue
                mod = ModalityLoRALinear(
                    child,
                    rank=rank,
                    alpha=alpha,
                    dropout=dropout,
                    lora_dtype=lora_dtype,
                )
                setattr(parent, proj_name, mod)
                wrapped.append(mod)
    return wrapped


def merge_modality_lora(module: nn.Module, *, replace_with_linear: bool = False) -> int:
    """Merge all `ModalityLoRALinear` layers in `module` via `W + (alpha/r) * B @ A`.

    When `replace_with_linear=True`, replaces each `ModalityLoRALinear` with a
    plain `nn.Linear` for zero Python/Candle wrapper overhead (`HERB_MERGE_MODALITY_LORA=1`).
    Returns the number of merged layers.
    """
    count = 0
    if not replace_with_linear:
        for mod in module.modules():
            if isinstance(mod, ModalityLoRALinear):
                mod.merge_modality_lora()
                count += 1
        return count

    # Walk parent -> child so we can replace in-place cleanly.
    for parent in list(module.modules()):
        for name, child in list(parent.named_children()):
            if isinstance(child, ModalityLoRALinear):
                setattr(parent, name, child.to_merged_linear())
                count += 1
    return count


def unmerge_modality_lora(module: nn.Module) -> int:
    """Unmerge all in-place merged `ModalityLoRALinear` layers in `module`."""
    count = 0
    for mod in module.modules():
        if isinstance(mod, ModalityLoRALinear):
            mod.unmerge_modality_lora()
            count += 1
    return count


def extract_modality_lora_state_dict(module: nn.Module) -> dict[str, torch.Tensor]:
    """Return ONLY flat `.lora_A` and `.lora_B` tensors for Candle/safetensors export."""
    return {
        name: tensor
        for name, tensor in module.state_dict().items()
        if name.endswith(".lora_A") or name.endswith(".lora_B")
    }


# ---------------------------------------------------------------------------
# Media Projectors (Reused from v2.1; No Cross-Attention Bridges)
# ---------------------------------------------------------------------------


@dataclass
class ProjectedVisionGrid:
    """Projected SigLIP2 visual grid plus pre-shuffle & post-shuffle spatial shapes."""

    tokens: torch.Tensor  # [hg * wg, out_dim]
    hp: int
    wp: int
    hg: int
    wg: int


def _adaptive_grid_budget(hg: int, wg: int, max_tokens: int) -> tuple[int, int]:
    """Shrink `(hg, wg)` proportionally to fit within `max_tokens` while preserving aspect ratio."""
    if hg * wg <= max_tokens:
        return hg, wg
    ratio = math.sqrt(float(max_tokens) / float(hg * wg))
    nh = max(1, int(math.floor(hg * ratio)))
    nw = max(1, int(math.floor(wg * ratio)))
    while nh * nw > max_tokens:
        if nh >= nw and nh > 1:
            nh -= 1
        elif nw > 1:
            nw -= 1
        else:
            break
    # Greedily recover 1 row/col if it still fits within budget
    while (nh + 1) * nw <= max_tokens and (nh + 1) <= hg:
        if (nw + 1) * nh <= max_tokens and (nw + 1) <= wg and (wg / nw) > (hg / nh):
            nw += 1
        else:
            nh += 1
    while (nw + 1) * nh <= max_tokens and (nw + 1) <= wg:
        nw += 1
    return nh, nw


class NaFlexPixelShuffleProjector(nn.Module):
    """Aspect-preserving `s x s` PixelShuffle + LayerNorm + 2-layer GELU MLP for SigLIP2-NaFlex.

    Supports configurable `scale` (default `2`) and optional `max_tokens` cap
    (e.g. `64 / 100 / 144` patches/image per `#143`/`#146` L4 token budget).
    """

    OUT_SCALE_MAX: float = 0.30

    def __init__(
        self,
        in_dim: int = 768,
        hidden_dim: int = 768,
        out_dim: int = 768,
        scale: int = 2,
        max_tokens: int | None = None,
    ) -> None:
        super().__init__()
        self.in_dim = int(in_dim)
        self.hidden_dim = int(hidden_dim)
        self.out_dim = int(out_dim)
        self.scale = int(scale)
        self.max_tokens = None if max_tokens is None else int(max_tokens)
        packed_dim = self.in_dim * (self.scale * self.scale)
        self.norm = nn.LayerNorm(packed_dim)
        self.fc1 = nn.Linear(packed_dim, self.hidden_dim)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(self.hidden_dim, self.out_dim)
        nn.init.normal_(self.fc2.weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.fc2.bias)
        self.out_scale = nn.Parameter(torch.tensor(0.06, dtype=torch.float32))

    def forward_with_grids(
        self,
        patch_tokens: torch.Tensor,
        spatial_shapes: torch.Tensor,
        *,
        max_tokens: int | None = None,
    ) -> list[ProjectedVisionGrid]:
        bsz, _, dim = patch_tokens.shape
        s = self.scale
        cap = self.max_tokens if max_tokens is None else int(max_tokens)

        packed_list: list[torch.Tensor] = []
        lengths: list[int] = []
        meta: list[tuple[int, int, int, int]] = []
        for idx in range(bsz):
            hp = int(spatial_shapes[idx, 0].item())
            wp = int(spatial_shapes[idx, 1].item())
            grid = patch_tokens[idx, : hp * wp].view(hp, wp, dim)
            pad_h = (-hp) % s
            pad_w = (-wp) % s
            if pad_h or pad_w:
                grid = F.pad(grid, (0, 0, 0, pad_w, 0, pad_h))
            hp_pad = hp + pad_h
            wp_pad = wp + pad_w
            hg = hp_pad // s
            wg = wp_pad // s
            packed = (
                grid.view(hg, s, wg, s, dim)
                .permute(0, 2, 1, 3, 4)
                .reshape(hg * wg, dim * s * s)
            )
            packed_list.append(packed)
            lengths.append(packed.shape[0])
            meta.append((hp, wp, hg, wg))

        cat_x = torch.cat(packed_list, dim=0)
        raw = self.fc2(self.act(self.fc1(self.norm(cat_x))))
        normed = F.layer_norm(raw.float(), (raw.shape[-1],)).to(dtype=raw.dtype)
        scaled = normed * self.out_scale.clamp(-self.OUT_SCALE_MAX, self.OUT_SCALE_MAX).to(dtype=raw.dtype)

        results: list[ProjectedVisionGrid] = []
        for chunk, (hp, wp, hg, wg) in zip(scaled.split(lengths, dim=0), meta):
            if cap is not None and hg * wg > cap:
                nh, nw = _adaptive_grid_budget(hg, wg, cap)
                g2d = chunk.view(hg, wg, self.out_dim).permute(2, 0, 1).unsqueeze(0)
                pooled = F.adaptive_avg_pool2d(g2d, (nh, nw)).squeeze(0).permute(1, 2, 0)
                chunk = pooled.reshape(nh * nw, self.out_dim)
                hg, wg = nh, nw
            results.append(ProjectedVisionGrid(tokens=chunk, hp=hp, wp=wp, hg=hg, wg=wg))
        return results

    def forward(
        self,
        patch_tokens: torch.Tensor,
        spatial_shapes: torch.Tensor,
        *,
        max_tokens: int | None = None,
    ) -> list[torch.Tensor]:
        return [
            item.tokens
            for item in self.forward_with_grids(patch_tokens, spatial_shapes, max_tokens=max_tokens)
        ]


class DashengAudioProjector(nn.Module):
    """Temporal `AvgPool1d` stride compression + LayerNorm + 2-layer GELU MLP for Dasheng."""

    def __init__(
        self,
        in_dim: int = 768,
        hidden_dim: int = 768,
        out_dim: int = 768,
        pool_stride: int = 4,
    ) -> None:
        super().__init__()
        self.in_dim = int(in_dim)
        self.hidden_dim = int(hidden_dim)
        self.out_dim = int(out_dim)
        self.pool_stride = int(pool_stride)
        self.norm = nn.LayerNorm(self.in_dim)
        self.fc1 = nn.Linear(self.in_dim, self.hidden_dim)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(self.hidden_dim, self.out_dim)
        nn.init.normal_(self.fc2.weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.fc2.bias)
        self.out_scale = nn.Parameter(torch.tensor(0.06, dtype=torch.float32))

    def forward(
        self,
        enc_hidden: torch.Tensor,
        actual_mel_frames: Sequence[int] | None = None,
    ) -> tuple[torch.Tensor, list[int]]:
        bsz, n_tok, _ = enc_hidden.shape
        if n_tok < self.pool_stride:
            enc_hidden = F.pad(enc_hidden, (0, 0, 0, self.pool_stride - n_tok))
        pooled = F.avg_pool1d(
            enc_hidden.transpose(1, 2),
            kernel_size=self.pool_stride,
            stride=self.pool_stride,
            ceil_mode=True,
        ).transpose(1, 2)
        raw = self.fc2(self.act(self.fc1(self.norm(pooled))))
        normed = F.layer_norm(raw.float(), (raw.shape[-1],)).to(dtype=raw.dtype)
        proj = normed * self.out_scale.clamp(-0.15, 0.15).to(dtype=raw.dtype)
        max_pool = proj.shape[1]
        if actual_mel_frames is None:
            lengths = [max_pool] * bsz
        else:
            step_mel = 4 * self.pool_stride
            lengths = [
                max(1, min(max_pool, (int(mf) + step_mel - 1) // step_mel))
                for mf in actual_mel_frames
            ]
        return proj, lengths


# ---------------------------------------------------------------------------
# Inline `<asset>` Span Injection into UltraBERT `inputs_embeds`
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PlaceholderSpan:
    """Half-open `[start, end)` token span of an `<asset_key>` placeholder in text."""

    key: str
    start: int
    end: int

    def __post_init__(self) -> None:
        if self.start < 0 or self.end < self.start:
            raise ValueError(f"Invalid placeholder span [{self.start}, {self.end}) for key={self.key!r}")


@dataclass
class MediaSpan:
    """Boundary-wrapped projected media tensor ready for inline `inputs_embeds` splicing.

    Matches `@vp-serving` `#136` pin 2: media boundary vectors
    (`[<img_start>, patches, <img_end>]` or `[<aud_start>, frames, <aud_end>]`)
    live inside `embeds` so `ultrabert.rs` only splices `inline_spans: Vec<(usize, Tensor)>`.
    """

    key: str
    modality: Literal["image", "audio"]
    embeds: torch.Tensor  # [L_m, H]
    has_boundary_tokens: bool = True
    hp: int = 0
    wp: int = 0
    hg: int = 0
    wg: int = 0
    num_frames: int = 0

    def __post_init__(self) -> None:
        if self.embeds.ndim != 2:
            raise ValueError(f"MediaSpan.embeds must be 2D [L_m, H], got shape={tuple(self.embeds.shape)}")
        if self.modality not in ("image", "audio"):
            raise ValueError(f"MediaSpan.modality must be 'image' or 'audio', got {self.modality!r}")
        content_len = self.embeds.shape[0] - (2 if self.has_boundary_tokens else 0)
        if content_len < 0:
            raise ValueError(
                f"MediaSpan {self.key!r} has has_boundary_tokens=True but length={self.embeds.shape[0]} < 2."
            )
        if self.modality == "image" and (self.hg > 0 or self.wg > 0):
            if content_len != self.hg * self.wg:
                raise ValueError(
                    f"Image MediaSpan {self.key!r} content length {content_len} != hg*wg ({self.hg}*{self.wg})."
                )


def wrap_media_span(
    key: str,
    modality: Literal["image", "audio"],
    content_embeds: torch.Tensor,
    start_embed: torch.Tensor,
    end_embed: torch.Tensor,
    *,
    hp: int = 0,
    wp: int = 0,
    hg: int = 0,
    wg: int = 0,
) -> MediaSpan:
    """Wrap `[N, H]` projected patches/frames with `[<start>, content, <end>]` boundary vectors."""
    if content_embeds.ndim != 2:
        raise ValueError(f"content_embeds must be 2D [N, H], got {tuple(content_embeds.shape)}")
    s_tok = start_embed.reshape(1, -1).to(device=content_embeds.device, dtype=content_embeds.dtype)
    e_tok = end_embed.reshape(1, -1).to(device=content_embeds.device, dtype=content_embeds.dtype)
    wrapped = torch.cat([s_tok, content_embeds, e_tok], dim=0)
    return MediaSpan(
        key=key,
        modality=modality,
        embeds=wrapped,
        has_boundary_tokens=True,
        hp=int(hp),
        wp=int(wp),
        hg=int(hg),
        wg=int(wg),
        num_frames=int(content_embeds.shape[0]) if modality == "audio" else 0,
    )


@dataclass(frozen=True)
class SplicedMediaCoord:
    """Exact coordinates of a spliced media span inside the post-splice `inputs_embeds`."""

    key: str
    modality: Literal["image", "audio"]
    start: int
    end: int
    content_start: int
    content_end: int
    hp: int = 0
    wp: int = 0
    hg: int = 0
    wg: int = 0
    was_inline: bool = True

    @property
    def num_content_tokens(self) -> int:
        return self.content_end - self.content_start


@dataclass
class SplicedSequence:
    """Result of `splice_inline_media_embeds` with full span tracking and coordinate remapping."""

    inputs_embeds: torch.Tensor  # [L_out, H] or [1, L_out, H]
    media_coords: list[SplicedMediaCoord]
    inline_spans_candle: list[tuple[int, torch.Tensor]]  # Matches Candle `Vec<(usize, Tensor)>`
    orig_text_len: int
    _text_segments: list[tuple[int, int, int]]  # (orig_start, orig_end, new_start)

    @property
    def seq_len(self) -> int:
        return int(self.inputs_embeds.shape[-2])

    def coords_for(self, key: str) -> list[SplicedMediaCoord]:
        return [c for c in self.media_coords if c.key == key]

    def coord_for(self, key: str, occurrence: int = 0) -> SplicedMediaCoord:
        matches = self.coords_for(key)
        if not matches:
            raise KeyError(f"No spliced media span found for asset key {key!r}.")
        return matches[occurrence]

    def image_coords(self) -> list[SplicedMediaCoord]:
        return [c for c in self.media_coords if c.modality == "image"]

    def audio_coords(self) -> list[SplicedMediaCoord]:
        return [c for c in self.media_coords if c.modality == "audio"]

    def remap_pos(self, orig_pos: int, *, side: Literal["left", "right"] = "left") -> int:
        """Map an original text token boundary `[0..orig_text_len]` to post-splice index."""
        if orig_pos < 0 or orig_pos > self.orig_text_len:
            raise ValueError(f"orig_pos={orig_pos} outside [0, {self.orig_text_len}]")
        # Find where `orig_pos` lands relative to surviving text segments.
        for orig_s, orig_e, new_s in self._text_segments:
            if orig_s <= orig_pos <= orig_e:
                if orig_pos == orig_e and side == "right":
                    return new_s + (orig_pos - orig_s)
                if orig_pos < orig_e or side == "left":
                    return new_s + (orig_pos - orig_s)
        # If `orig_pos` fell inside a replaced placeholder span, snap to the span edge.
        prev_end = 0
        for orig_s, orig_e, new_s in self._text_segments:
            if orig_pos < orig_s:
                return new_s if side == "right" else prev_end
            prev_end = new_s + (orig_e - orig_s)
        return self.seq_len

    def remap_span(self, orig_start: int, orig_end: int) -> tuple[int, int]:
        """Map an original half-open text token span `[orig_start, orig_end)` post-splice."""
        return (
            self.remap_pos(orig_start, side="left"),
            self.remap_pos(orig_end, side="right"),
        )


def find_asset_placeholder_spans(
    text: str,
    token_char_spans: Sequence[tuple[int, int]],
    known_keys: Sequence[str] | set[str] | None = None,
) -> list[PlaceholderSpan]:
    """Locate `<asset_key>` placeholders in `text` and align them to token `[start, end)` spans.

    `token_char_spans` follows Hugging Face fast tokenizer `offset_mapping`
    format (`[(char_start, char_end), ...]`, ignoring `(0, 0)` special tokens).
    """
    allowed = set(known_keys) if known_keys is not None else None
    found: list[PlaceholderSpan] = []
    for match in _ASSET_PLACEHOLDER_RE.finditer(text):
        key = match.group(1)
        if allowed is not None and key not in allowed:
            continue
        c_start, c_end = match.span()
        tok_indices = [
            idx
            for idx, (ts, te) in enumerate(token_char_spans)
            if te > ts and not (te <= c_start or ts >= c_end)
        ]
        if tok_indices:
            found.append(PlaceholderSpan(key=key, start=tok_indices[0], end=tok_indices[-1] + 1))
    return found


def _coerce_placeholders(
    placeholder_spans: Sequence[PlaceholderSpan | tuple[str, int, int]],
) -> list[PlaceholderSpan]:
    out: list[PlaceholderSpan] = []
    for item in placeholder_spans:
        if isinstance(item, PlaceholderSpan):
            out.append(item)
        else:
            key, start, end = item
            out.append(PlaceholderSpan(key=str(key), start=int(start), end=int(end)))
    out.sort(key=lambda sp: (sp.start, sp.end))
    return out


def _coerce_media_spans(
    media_spans: Mapping[str, MediaSpan] | Sequence[MediaSpan],
) -> tuple[dict[str, MediaSpan], list[str]]:
    if isinstance(media_spans, Mapping):
        order = list(media_spans.keys())
        by_key = {str(k): v for k, v in media_spans.items()}
        return by_key, order
    by_key = {}
    order = []
    for span in media_spans:
        by_key[span.key] = span
        order.append(span.key)
    return by_key, order


def splice_inline_media_embeds(
    text_embeds: torch.Tensor,
    placeholder_spans: Sequence[PlaceholderSpan | tuple[str, int, int]],
    media_spans: Mapping[str, MediaSpan] | Sequence[MediaSpan],
    *,
    prefix_insert_pos: int = 0,
) -> SplicedSequence:
    """Splice projected media tensors inline at `<asset_key>` placeholder spans in `inputs_embeds`.

    Supports:
    - **Multi-image / audio inline cross-reference** (e.g., `state: "<shelf_liquids>"`,
      `instructions: "Where is <water_molecule>?"` — both spans spliced inline so
      all `N` bidirectional `UltraBERT` layers jointly attend across every image,
      audio clip, JSON state, question, and option).
    - **Prefix fallback**: any `MediaSpan` whose key does NOT appear in
      `placeholder_spans` (including when `placeholder_spans` is empty) is
      inserted at `prefix_insert_pos` (e.g. `0` or `1` after BOS) in input order.
    - **Exact coordinate tracking**: records `(start, end, content_start,
      content_end, hp, wp, hg, wg, was_inline)` for every spliced media span and
      emits Candle-compatible `inline_spans_candle: list[tuple[int, Tensor]]`.
    """
    squeeze_batch = False
    if text_embeds.ndim == 3:
        if text_embeds.shape[0] != 1:
            raise ValueError(
                f"splice_inline_media_embeds expects [L, H] or [1, L, H], got {tuple(text_embeds.shape)}"
            )
        base = text_embeds[0]
        squeeze_batch = True
    elif text_embeds.ndim == 2:
        base = text_embeds
    else:
        raise ValueError(
            f"splice_inline_media_embeds expects 2D [L, H] or 3D [1, L, H], got {text_embeds.ndim}D"
        )

    orig_len, hidden_size = int(base.shape[0]), int(base.shape[1])
    if prefix_insert_pos < 0 or prefix_insert_pos > orig_len:
        raise ValueError(f"prefix_insert_pos={prefix_insert_pos} outside [0, {orig_len}]")

    placeholders = _coerce_placeholders(placeholder_spans)
    media_by_key, media_order = _coerce_media_spans(media_spans)

    # Validate placeholder spans: bounds, non-overlapping, and hidden dimension match.
    prev_end = 0
    active_placeholders: list[PlaceholderSpan] = []
    for sp in placeholders:
        if sp.end > orig_len:
            raise ValueError(f"Placeholder {sp!r} exceeds text_embeds length {orig_len}.")
        if sp.start < prev_end:
            raise ValueError(f"Overlapping placeholder spans detected near {sp!r} (prev_end={prev_end}).")
        prev_end = sp.end
        if sp.key in media_by_key:
            active_placeholders.append(sp)

    for key, mspan in media_by_key.items():
        if int(mspan.embeds.shape[1]) != hidden_size:
            raise ValueError(
                f"MediaSpan {key!r} hidden_size={mspan.embeds.shape[1]} != text_embeds hidden_size={hidden_size}"
            )

    referenced_keys = {sp.key for sp in active_placeholders}
    fallback_spans = [media_by_key[k] for k in media_order if k not in referenced_keys]

    # Check that prefix fallback does not land strictly inside an inline placeholder.
    if fallback_spans:
        for sp in active_placeholders:
            if sp.start < prefix_insert_pos < sp.end:
                raise ValueError(
                    f"prefix_insert_pos={prefix_insert_pos} falls inside placeholder span {sp!r}."
                )

    chunks: list[torch.Tensor] = []
    coords: list[SplicedMediaCoord] = []
    candle_spans: list[tuple[int, torch.Tensor]] = []
    text_segments: list[tuple[int, int, int]] = []

    cursor_text = 0
    cursor_out = 0
    fallback_inserted = False

    def _emit_text(t_start: int, t_end: int) -> None:
        nonlocal cursor_out
        if t_end > t_start:
            chunks.append(base[t_start:t_end])
            text_segments.append((t_start, t_end, cursor_out))
            cursor_out += t_end - t_start

    def _emit_media(mspan: MediaSpan, *, was_inline: bool) -> None:
        nonlocal cursor_out
        emb = mspan.embeds.to(device=base.device, dtype=base.dtype)
        m_len = int(emb.shape[0])
        m_start = cursor_out
        m_end = cursor_out + m_len
        if mspan.has_boundary_tokens:
            c_start = m_start + 1
            c_end = m_end - 1
        else:
            c_start = m_start
            c_end = m_end
        chunks.append(emb)
        coords.append(
            SplicedMediaCoord(
                key=mspan.key,
                modality=mspan.modality,
                start=m_start,
                end=m_end,
                content_start=c_start,
                content_end=c_end,
                hp=mspan.hp,
                wp=mspan.wp,
                hg=mspan.hg,
                wg=mspan.wg,
                was_inline=was_inline,
            )
        )
        candle_spans.append((m_start, emb))
        cursor_out = m_end

    def _maybe_insert_fallback_up_to(limit_text_pos: int) -> None:
        nonlocal cursor_text, fallback_inserted
        if fallback_inserted or not fallback_spans:
            return
        if prefix_insert_pos <= limit_text_pos:
            _emit_text(cursor_text, prefix_insert_pos)
            cursor_text = prefix_insert_pos
            for mspan in fallback_spans:
                _emit_media(mspan, was_inline=False)
            fallback_inserted = True

    for sp in active_placeholders:
        _maybe_insert_fallback_up_to(sp.start)
        _emit_text(cursor_text, sp.start)
        _emit_media(media_by_key[sp.key], was_inline=True)
        cursor_text = sp.end

    _maybe_insert_fallback_up_to(orig_len)
    _emit_text(cursor_text, orig_len)

    if chunks:
        out_embeds = torch.cat(chunks, dim=0)
    else:
        out_embeds = base.new_empty((0, hidden_size))

    if squeeze_batch:
        out_embeds = out_embeds.unsqueeze(0)

    return SplicedSequence(
        inputs_embeds=out_embeds,
        media_coords=coords,
        inline_spans_candle=candle_spans,
        orig_text_len=orig_len,
        _text_segments=text_segments,
    )


# ---------------------------------------------------------------------------
# Bridge-Free SpatialBoxHeadV3 (UltraBERT Visual Span + SigLIP2 UNet/FPN Skip)
# ---------------------------------------------------------------------------


def box_iou_and_giou(pred: torch.Tensor, target: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute elementwise IoU and GIoU for `[..., 4]` boxes in `[top, left, bottom, right]` order."""
    pt, pl, pb, pr = pred.unbind(-1)
    gt, gl, gb, gr = target.unbind(-1)

    inter_t = torch.maximum(pt, gt)
    inter_l = torch.maximum(pl, gl)
    inter_b = torch.minimum(pb, gb)
    inter_r = torch.minimum(pr, gr)

    inter_h = (inter_b - inter_t).clamp(min=0.0)
    inter_w = (inter_r - inter_l).clamp(min=0.0)
    inter_area = inter_h * inter_w

    area_p = (pb - pt).clamp(min=1e-6) * (pr - pl).clamp(min=1e-6)
    area_g = (gb - gt).clamp(min=1e-6) * (gr - gl).clamp(min=1e-6)
    union = (area_p + area_g - inter_area).clamp(min=1e-6)
    iou = inter_area / union

    enc_t = torch.minimum(pt, gt)
    enc_l = torch.minimum(pl, gl)
    enc_b = torch.maximum(pb, gb)
    enc_r = torch.maximum(pr, gr)
    enc_area = ((enc_b - enc_t).clamp(min=1e-6) * (enc_r - enc_l).clamp(min=1e-6)).clamp(min=1e-6)
    giou = iou - (enc_area - union) / enc_area
    return iou, giou


def _choose_gn_groups(channels: int, max_groups: int = 8) -> int:
    for g in range(min(max_groups, channels), 0, -1):
        if channels % g == 0:
            return g
    return 1


class _SepConv2dBlock(nn.Module):
    """Lightweight depthwise-separable 3x3 spatial residual block with GroupNorm."""

    def __init__(self, dim: int, dilation: int = 1) -> None:
        super().__init__()
        self.dw = nn.Conv2d(dim, dim, kernel_size=3, padding=dilation, dilation=dilation, groups=dim)
        self.gn = nn.GroupNorm(_choose_gn_groups(dim, 8), dim)
        self.pw1 = nn.Conv2d(dim, dim * 2, kernel_size=1)
        self.pw2 = nn.Conv2d(dim * 2, dim, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.dw(x)
        h = self.gn(h)
        h = self.pw2(F.gelu(self.pw1(h)))
        return x + h


class SpatialBoxHeadV3(nn.Module):
    """Bridge-free 2-level UNet/FPN high-res skip localization head (`box_head_version=3`).

    Eliminates ALL cross-attention bridges and bespoke multi-image adapters:
      - **Level 1 (Coarse contextualized semantics):** reads last-layer `UltraBERT`
        hidden states sliced at the target scene span `[scene_start : scene_start + hg*wg]`
        (which have ALREADY bidirectionally attended to all other inline images such
        as `<water_molecule>`/`<ghs02>`/`<jev_ph>`, audio, JSON state, and instructions
        across all `N` UltraBERT layers).
      - **Level 2 (High-res pre-shuffle skip):** fuses bilinearly upsampled `[hg, wg]`
        features with pre-shuffle `SigLIP2` patch tokens `[hp*wp, vis_dim]` via a
        2-level UNet/FPN skip conv.
      - **Outputs:** dense `[hp, wp]` foreground mask + mask-gated 1D marginal
        `(top, left, bottom, right)` edge distributions with differentiable box-order
        invariants + calibrated IoU/presence `confidence`.
    """

    def __init__(
        self,
        vis_dim: int = 768,
        text_dim: int = 768,
        hidden_dim: int = 256,
    ) -> None:
        super().__init__()
        self.vis_dim = int(vis_dim)
        self.text_dim = int(text_dim)
        self.hidden_dim = int(hidden_dim)

        # Level 1: Coarse contextualized UltraBERT visual tokens [hg, wg]
        self.ctx_proj = nn.Sequential(nn.LayerNorm(self.text_dim), nn.Linear(self.text_dim, self.hidden_dim))
        self.coarse_coord_proj = nn.Sequential(
            nn.Linear(4, self.hidden_dim),
            nn.GELU(),
            nn.Linear(self.hidden_dim, self.hidden_dim),
        )
        self.coarse_conv = _SepConv2dBlock(self.hidden_dim, dilation=1)

        # Level 2: Pre-shuffle high-res SigLIP2 skip [hp, wp]
        self.vis_proj = nn.Sequential(nn.LayerNorm(self.vis_dim), nn.Linear(self.vis_dim, self.hidden_dim))
        self.vis_raw_proj = nn.Linear(self.vis_dim, self.hidden_dim, bias=False)
        self.mag_proj = nn.Linear(1, self.hidden_dim)
        self.hi_coord_proj = nn.Sequential(
            nn.Linear(4, self.hidden_dim),
            nn.GELU(),
            nn.Linear(self.hidden_dim, self.hidden_dim),
        )

        # 2-level UNet/FPN skip fusion conv + multi-scale spatial refinement (zero x-attn!)
        self.fpn_fuse = nn.Sequential(
            nn.Conv2d(self.hidden_dim * 2, self.hidden_dim, kernel_size=1),
            nn.GroupNorm(_choose_gn_groups(self.hidden_dim, 8), self.hidden_dim),
            nn.GELU(),
        )
        self.fpn_conv1 = _SepConv2dBlock(self.hidden_dim, dilation=1)
        self.fpn_conv2 = _SepConv2dBlock(self.hidden_dim, dilation=2)

        # Dense 2D patch foreground mask head
        mask_mid = max(16, self.hidden_dim // 2)
        self.mask_head = nn.Sequential(
            nn.Conv2d(self.hidden_dim, mask_mid, kernel_size=3, padding=1),
            nn.GroupNorm(_choose_gn_groups(mask_mid, 8), mask_mid),
            nn.GELU(),
            nn.Conv2d(mask_mid, 1, kernel_size=1),
        )

        # Mask-gated 1D marginal edge scorers (row-wise top/bottom, col-wise left/right)
        edge_in = self.hidden_dim * 3 + 2
        self.y_head = nn.Sequential(
            nn.LayerNorm(edge_in),
            nn.Linear(edge_in, self.hidden_dim),
            nn.GELU(),
            nn.Linear(self.hidden_dim, 4),  # top_logit, bot_logit, top_off, bot_off
        )
        self.x_head = nn.Sequential(
            nn.LayerNorm(edge_in),
            nn.Linear(edge_in, self.hidden_dim),
            nn.GELU(),
            nn.Linear(self.hidden_dim, 4),  # left_logit, right_logit, left_off, right_off
        )

        # Optional instruction summary projection + calibrated IoU / presence confidence head
        self.summary_proj = nn.Sequential(
            nn.LayerNorm(self.text_dim),
            nn.Linear(self.text_dim, self.hidden_dim),
        )
        self.conf_head = nn.Sequential(
            nn.LayerNorm(self.hidden_dim * 2 + 10),
            nn.Linear(self.hidden_dim * 2 + 10, self.hidden_dim),
            nn.GELU(),
            nn.Linear(self.hidden_dim, 1),
        )

        # Direct 1D mask-to-edge residual shortcut (`[mask_amax, mask_mean]` -> `[top/left, bot/right]`):
        # Prevents `y_head`/`x_head` from collapsing to uniform center-box `[0.5, 0.5, 0.5, 0.5]`
        # under short training budgets (#344/#345) and propagates cross-ref peaks cleanly from step 0!
        self.mask_to_y_edges = nn.Conv1d(2, 2, kernel_size=5, padding=2)
        self.mask_to_x_edges = nn.Conv1d(2, 2, kernel_size=5, padding=2)
        nn.init.zeros_(self.mask_to_y_edges.weight)
        nn.init.zeros_(self.mask_to_y_edges.bias)
        nn.init.zeros_(self.mask_to_x_edges.weight)
        nn.init.zeros_(self.mask_to_x_edges.bias)
        with torch.no_grad():
            top_k = torch.tensor([-0.45, -0.20, 0.90, 0.55, 0.20], dtype=torch.float32)
            bot_k = torch.tensor([0.20, 0.55, 0.90, -0.20, -0.45], dtype=torch.float32)
            self.mask_to_y_edges.weight[0, 0].copy_(top_k)
            self.mask_to_y_edges.weight[1, 0].copy_(bot_k)
            self.mask_to_x_edges.weight[0, 0].copy_(top_k)
            self.mask_to_x_edges.weight[1, 0].copy_(bot_k)

        # Optional 4-channel border-suppressed SigLIP2 cross-image similarity shortcut (#274/#275):
        # Active ONLY when `ref_vis_patches` is provided (exact 0.000000 single-image passthrough!).
        # Warm-starts mask_logits channel 3 (z-scored interior-minus-border similarity) so cross-ref
        # localization starts near ~59% PointAcc zero-shot on step 0 of Omni v3 training!
        self.cross_ref_fpn_proj = nn.Conv2d(4, self.hidden_dim, kernel_size=1)
        self.cross_ref_mask_proj = nn.Conv2d(4, 1, kernel_size=1)
        self.cross_ref_conf_proj = nn.Linear(4, 1)
        nn.init.zeros_(self.cross_ref_fpn_proj.weight)
        nn.init.zeros_(self.cross_ref_fpn_proj.bias)
        nn.init.zeros_(self.cross_ref_mask_proj.weight)
        nn.init.zeros_(self.cross_ref_mask_proj.bias)
        with torch.no_grad():
            self.cross_ref_mask_proj.weight[0, 3, 0, 0] = 1.5
        nn.init.zeros_(self.cross_ref_conf_proj.weight)
        nn.init.zeros_(self.cross_ref_conf_proj.bias)

    @staticmethod
    def _compute_cross_ref_sim_maps(
        scene_patches: torch.Tensor,  # [hp * wp, D]
        hp: int,
        wp: int,
        ref_vis_patches: torch.Tensor | Sequence[torch.Tensor],
        ref_grids: Sequence[tuple[int, int]] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute 4-channel border-suppressed SigLIP2 similarity maps `[1, 4, hp, wp]` + `[4]` stats."""
        from testforge.modeling.cross_image_box import compute_cross_image_similarity_maps

        refs = [ref_vis_patches] if isinstance(ref_vis_patches, torch.Tensor) else list(ref_vis_patches)
        refs = [r for r in refs if r is not None and int(r.numel()) > 0]
        if not refs:
            z_map = torch.zeros((1, 4, hp, wp), device=scene_patches.device, dtype=torch.float32)
            z_stat = torch.zeros((4,), device=scene_patches.device, dtype=torch.float32)
            return z_map, z_stat

        # Compute border-suppressed interior-minus-border similarity when ref_grids available,
        # else exact cosine [sim_max, sim_top3, sim_mean, sim_z] from cross_image_box.py
        if ref_grids is not None and len(ref_grids) == len(refs):
            scene_n = F.normalize(scene_patches[: hp * wp].float(), dim=-1)
            per_ref_maps: list[torch.Tensor] = []
            for r_p, (rh, rw) in zip(refs, ref_grids):
                rn = F.normalize(r_p[: rh * rw].float(), dim=-1)
                sim = scene_n @ rn.transpose(0, 1)  # [N_s, rh*rw]
                if rh >= 3 and rw >= 3:
                    grid_idx = torch.arange(rh * rw, device=sim.device).view(rh, rw)
                    interior = grid_idx[1:-1, 1:-1].reshape(-1)
                    border_mask = torch.ones(rh * rw, dtype=torch.bool, device=sim.device)
                    border_mask[interior] = False
                    border = torch.nonzero(border_mask, as_tuple=False).squeeze(-1)
                    s_int = sim[:, interior]
                    s_brd = sim[:, border]
                    s_max = s_int.amax(dim=1) - 0.5 * s_brd.mean(dim=1)
                    k3 = min(3, int(s_int.shape[1]))
                    s_top3 = s_int.topk(k3, dim=1).values.mean(dim=1) - 0.5 * s_brd.mean(dim=1)
                    s_mean = s_int.mean(dim=1) - 0.5 * s_brd.mean(dim=1)
                else:
                    s_max = sim.amax(dim=1)
                    k3 = min(3, int(sim.shape[1]))
                    s_top3 = sim.topk(k3, dim=1).values.mean(dim=1)
                    s_mean = sim.mean(dim=1)
                s_z = (s_max - s_max.mean()) / s_max.std(unbiased=False).clamp(min=1e-4)
                per_ref_maps.append(torch.stack([s_max, s_top3, s_mean, s_z], dim=0).view(4, hp, wp))
            sim_4 = torch.stack(per_ref_maps, dim=0).amax(dim=0)  # [4, hp, wp]
        else:
            sim_4 = compute_cross_image_similarity_maps(scene_patches[: hp * wp].float(), refs, hp, wp)

        s_max_f = sim_4[0].reshape(-1)
        s_top3_f = sim_4[1].reshape(-1)
        s_mean_f = sim_4[2].reshape(-1)
        s_z_f = sim_4[3].reshape(-1)
        stats = torch.stack(
            [s_max_f.max(), s_top3_f.max(), s_mean_f.mean(), s_z_f.max()],
            dim=0,
        )
        return sim_4.unsqueeze(0), stats

    @staticmethod
    def _compute_adaptive_peak_radii(
        mask_logits: torch.Tensor,
        ry: int,
        rx: int,
        *,
        rel_ratio: float = 0.50,
        abs_min: float = 0.20,
        pad: float = 0.06,
        min_r: float = 0.14,
    ) -> tuple[float, float, float, float]:
        """Pure-math 4-connected FWHM foreground support radii `(r_top, r_bot, r_left, r_right)` around `(ry, rx)`."""
        hp, wp = int(mask_logits.shape[0]), int(mask_logits.shape[1])
        mp = torch.sigmoid(mask_logits.detach().float())
        thr = max(float(abs_min), float(mp[ry, rx].item()) * float(rel_ratio))
        active = (mp >= thr).cpu().tolist()
        vis = [[False] * wp for _ in range(hp)]
        vis[ry][rx] = True
        stack = [(ry, rx)]
        min_y = max_y = ry
        min_x = max_x = rx
        while stack:
            y, x = stack.pop()
            if y < min_y:
                min_y = y
            if y > max_y:
                max_y = y
            if x < min_x:
                min_x = x
            if x > max_x:
                max_x = x
            for ny, nx in ((y - 1, x), (y + 1, x), (y, x - 1), (y, x + 1)):
                if 0 <= ny < hp and 0 <= nx < wp and not vis[ny][nx] and active[ny][nx]:
                    vis[ny][nx] = True
                    stack.append((ny, nx))
        py = (float(ry) + 0.5) / float(hp)
        px = (float(rx) + 0.5) / float(wp)
        r_top = max(float(min_r), min(1.0, (py - float(min_y) / float(hp)) + float(pad)))
        r_bot = max(float(min_r), min(1.0, (float(max_y + 1) / float(hp) - py) + float(pad)))
        r_left = max(float(min_r), min(1.0, (px - float(min_x) / float(wp)) + float(pad)))
        r_right = max(float(min_r), min(1.0, (float(max_x + 1) / float(wp) - px) + float(pad)))
        return r_top, r_bot, r_left, r_right

    @staticmethod
    def _make_2d_coords(h: int, w: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        ys = (torch.arange(h, device=device, dtype=torch.float32) + 0.5) / float(h)
        xs = (torch.arange(w, device=device, dtype=torch.float32) + 0.5) / float(w)
        yy, xx = torch.meshgrid(ys, xs, indexing="ij")
        coords = torch.stack([yy, xx, yy - 0.5, xx - 0.5], dim=-1).reshape(h * w, 4)
        return ys, xs, coords

    def forward_single(
        self,
        ctx_vis: torch.Tensor,  # [hg * wg, text_dim] from UltraBERT last_hidden_state
        hg: int,
        wg: int,
        vis_patches: torch.Tensor,  # [hp * wp, vis_dim] pre-shuffle SigLIP2 high-res skip
        hp: int,
        wp: int,
        query_summary: torch.Tensor | None = None,  # optional [text_dim] or [L_q, text_dim]
        ref_vis_patches: torch.Tensor | Sequence[torch.Tensor] | None = None,
        ref_grids: Sequence[tuple[int, int]] | None = None,
    ) -> dict[str, torch.Tensor]:
        if hg <= 0 or wg <= 0 or hp <= 0 or wp <= 0:
            raise ValueError(f"Grid dimensions must be > 0, got coarse=({hg},{wg}), hi=({hp},{wp})")
        if int(ctx_vis.shape[0]) < hg * wg:
            raise ValueError(f"ctx_vis has {ctx_vis.shape[0]} tokens, expected at least hg*wg={hg * wg}")
        if int(vis_patches.shape[0]) < hp * wp:
            raise ValueError(f"vis_patches has {vis_patches.shape[0]} tokens, expected at least hp*wp={hp * wp}")

        dev = ctx_vis.device
        cv = ctx_vis[: hg * wg].float()
        vp = vis_patches[: hp * wp].float()

        # Level 1: Coarse contextualized UltraBERT visual grid [1, D, hg, wg]
        _, _, coarse_coords = self._make_2d_coords(hg, wg, dev)
        coarse_feat = self.ctx_proj(cv) + self.coarse_coord_proj(coarse_coords)
        coarse_2d = coarse_feat.view(hg, wg, self.hidden_dim).permute(2, 0, 1).unsqueeze(0)
        coarse_2d = self.coarse_conv(coarse_2d)  # [1, D, hg, wg]
        coarse_up = F.interpolate(coarse_2d, size=(hp, wp), mode="bilinear", align_corners=False)

        # Level 2: High-res pre-shuffle SigLIP2 skip [1, D, hp, wp]
        log_mag = torch.log1p(vp.norm(dim=-1, keepdim=True))
        mag_std = log_mag.std(dim=0, keepdim=True, unbiased=False).clamp(min=1e-4)
        log_mag = (log_mag - log_mag.mean(dim=0, keepdim=True)) / mag_std

        ys, xs, hi_coords = self._make_2d_coords(hp, wp, dev)
        hi_feat = (
            self.vis_proj(vp)
            + self.vis_raw_proj(vp * 0.04)
            + self.mag_proj(log_mag)
            + self.hi_coord_proj(hi_coords)
        )
        hi_skip = hi_feat.view(hp, wp, self.hidden_dim).permute(2, 0, 1).unsqueeze(0)

        # 2-level UNet/FPN skip fusion
        fused = self.fpn_fuse(torch.cat([coarse_up, hi_skip], dim=1))
        f_2d = self.fpn_conv2(self.fpn_conv1(fused)).squeeze(0)  # [D, hp, wp]

        # Optional cross-image SigLIP2 similarity shortcut (exact 0.0 single-image passthrough when None)
        cross_ref_mask_delta: torch.Tensor | None = None
        cross_ref_conf_delta: torch.Tensor | None = None
        if ref_vis_patches is not None:
            sim_map_4, sim_stats_4 = self._compute_cross_ref_sim_maps(
                vp, hp, wp, ref_vis_patches, ref_grids=ref_grids
            )
            f_2d = f_2d + self.cross_ref_fpn_proj(sim_map_4).squeeze(0)
            cross_ref_mask_delta = self.cross_ref_mask_proj(sim_map_4).squeeze(0).squeeze(0)
            cross_ref_conf_delta = self.cross_ref_conf_proj(sim_stats_4).squeeze(-1)

        # Dense 2D foreground mask prediction
        mask_logits = self.mask_head(f_2d.unsqueeze(0)).squeeze(0).squeeze(0)  # [hp, wp]
        if cross_ref_mask_delta is not None:
            mask_logits = mask_logits + cross_ref_mask_delta
        mask_prob = torch.sigmoid(mask_logits)
        f_masked = f_2d * mask_prob.unsqueeze(0)

        # Mask-gated 1D marginal edge features
        y_feat = torch.cat(
            [
                f_2d.mean(dim=2),
                f_2d.amax(dim=2),
                f_masked.mean(dim=2),
                mask_prob.mean(dim=1).unsqueeze(0),
                mask_prob.amax(dim=1).unsqueeze(0),
            ],
            dim=0,
        ).transpose(0, 1)  # [hp, 3D + 2]
        x_feat = torch.cat(
            [
                f_2d.mean(dim=1),
                f_2d.amax(dim=1),
                f_masked.mean(dim=1),
                mask_prob.mean(dim=0).unsqueeze(0),
                mask_prob.amax(dim=0).unsqueeze(0),
            ],
            dim=0,
        ).transpose(0, 1)  # [wp, 3D + 2]

        y_out = self.y_head(y_feat)  # [hp, 4]
        x_out = self.x_head(x_feat)  # [wp, 4]

        # Direct 1D mask-to-edge residual shortcut (`[1, 2, hp/wp]` -> `[2, hp/wp]`)
        y_m_in = torch.stack([mask_logits.amax(dim=1), mask_prob.mean(dim=1)], dim=0).unsqueeze(0)
        x_m_in = torch.stack([mask_logits.amax(dim=0), mask_prob.mean(dim=0)], dim=0).unsqueeze(0)
        y_m_edge = self.mask_to_y_edges(y_m_in).squeeze(0)  # [2, hp]
        x_m_edge = self.mask_to_x_edges(x_m_in).squeeze(0)  # [2, wp]

        y_top_logits = y_out[:, 0] + y_m_edge[0]
        y_bot_logits = y_out[:, 1] + y_m_edge[1]
        x_left_logits = x_out[:, 0] + x_m_edge[0]
        x_right_logits = x_out[:, 1] + x_m_edge[1]

        # Multi-image cross-reference peak-localized half-plane marginal prior (zero new params,
        # exact 0.0 single-image passthrough when `ref_vis_patches is None`):
        # Suppresses secondary distractor modes in 1D edge distributions so expected-value edges
        # lock tightly around the primary `mask_logits` peak (`top <= py <= bot`, `left <= px <= right`),
        # while keeping unclipped `y_top_logits..x_right_logits` for smooth edge-CE gradients & conf stats!
        if ref_vis_patches is not None:
            peak_flat = int(mask_logits.detach().argmax().item())
            ry_peak = peak_flat // wp
            rx_peak = peak_flat % wp
            py_peak = (float(ry_peak) + 0.5) / float(hp)
            px_peak = (float(rx_peak) + 0.5) / float(wp)
            # Mask-Adaptive 2D 4-connected FWHM peak window (zero new params, exact 0.0 single-image
            # passthrough, mirrored 1:1 in omni_v3.rs): tightens around tiny cluttered icons (~0.14-0.22)
            # to suppress distant distractors while expanding up to 1.0 on full-frame real objects.
            r_top, r_bot, r_left, r_right = self._compute_adaptive_peak_radii(
                mask_logits, ry_peak, rx_peak
            )
            pen = 35.0
            y_top_w = y_top_logits - pen * F.relu(ys - py_peak) - pen * F.relu((py_peak - ys) - r_top)
            y_bot_w = y_bot_logits - pen * F.relu(py_peak - ys) - pen * F.relu((ys - py_peak) - r_bot)
            x_left_w = x_left_logits - pen * F.relu(xs - px_peak) - pen * F.relu((px_peak - xs) - r_left)
            x_right_w = x_right_logits - pen * F.relu(px_peak - xs) - pen * F.relu((xs - px_peak) - r_right)
            p_top = F.softmax(y_top_w, dim=0)
            p_bot = F.softmax(y_bot_w, dim=0)
            p_left = F.softmax(x_left_w, dim=0)
            p_right = F.softmax(x_right_w, dim=0)
        else:
            p_top = F.softmax(y_top_logits, dim=0)
            p_bot = F.softmax(y_bot_logits, dim=0)
            p_left = F.softmax(x_left_logits, dim=0)
            p_right = F.softmax(x_right_logits, dim=0)

        # Expected edge position + bounded sub-patch refinement (+- 0.5 patch)
        dy = 0.5 / float(hp)
        dx = 0.5 / float(wp)
        top_raw = (p_top * (ys + dy * torch.tanh(y_out[:, 2]))).sum()
        bot_raw = (p_bot * (ys + dy * torch.tanh(y_out[:, 3]))).sum()
        left_raw = (p_left * (xs + dx * torch.tanh(x_out[:, 2]))).sum()
        right_raw = (p_right * (xs + dx * torch.tanh(x_out[:, 3]))).sum()

        # Differentiable box-order invariants: 0 <= top <= bottom <= 1, 0 <= left <= right <= 1
        top = torch.minimum(top_raw, bot_raw).clamp(0.0, 0.995)
        bottom = torch.maximum(top_raw, bot_raw).clamp(0.005, 1.0)
        left = torch.minimum(left_raw, right_raw).clamp(0.0, 0.995)
        right = torch.maximum(left_raw, right_raw).clamp(0.005, 1.0)
        box = torch.stack([top, left, bottom, right], dim=0)  # [4]

        # Soft inside-box pooling + distribution sharpness stats -> calibrated confidence
        in_y = torch.sigmoid((ys - top) * (hp * 2.0)) * torch.sigmoid((bottom - ys) * (hp * 2.0))
        in_x = torch.sigmoid((xs - left) * (wp * 2.0)) * torch.sigmoid((right - xs) * (wp * 2.0))
        box_w = in_y[:, None] * in_x[None, :]
        box_w = box_w / box_w.sum().clamp(min=1e-6)
        region_feat = (f_2d * box_w.unsqueeze(0)).sum(dim=(1, 2))  # [D]

        if query_summary is not None:
            qs = query_summary.float()
            if qs.ndim == 2:
                qs = qs.mean(dim=0)
            ctx_summary = self.summary_proj(qs)
        else:
            ctx_summary = coarse_2d.squeeze(0).mean(dim=(1, 2))  # [D]

        def _sharp(p: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            denom = max(math.log(max(p.numel(), 2)), 1e-6)
            ent = -(p * p.clamp(min=1e-8).log()).sum() / denom
            return p.max(), 1.0 - ent

        s_t, e_t = _sharp(F.softmax(y_top_logits, dim=0))
        s_b, e_b = _sharp(F.softmax(y_bot_logits, dim=0))
        s_l, e_l = _sharp(F.softmax(x_left_logits, dim=0))
        s_r, e_r = _sharp(F.softmax(x_right_logits, dim=0))
        m_max = mask_prob.max()
        m_in = (mask_prob * box_w).sum()
        stats = torch.stack([s_t, e_t, s_b, e_b, s_l, e_l, s_r, e_r, m_max, m_in], dim=0)
        conf_logit = self.conf_head(torch.cat([region_feat, ctx_summary, stats], dim=0)).squeeze(-1)
        if cross_ref_conf_delta is not None:
            conf_logit = conf_logit + cross_ref_conf_delta
        confidence = torch.sigmoid(conf_logit)

        return {
            "box": box,
            "raw_pair": torch.stack([top_raw, left_raw, bot_raw, right_raw], dim=0),
            "conf_logit": conf_logit,
            "confidence": confidence,
            "p_top": p_top,
            "p_bot": p_bot,
            "p_left": p_left,
            "p_right": p_right,
            "y_top_logits": y_top_logits,
            "y_bot_logits": y_bot_logits,
            "x_left_logits": x_left_logits,
            "x_right_logits": x_right_logits,
            "mask_logits": mask_logits,
            "mask_prob": mask_prob,
        }

    def forward(
        self,
        ctx_vis: torch.Tensor,
        hg: int,
        wg: int,
        vis_patches: torch.Tensor,
        hp: int,
        wp: int,
        query_summary: torch.Tensor | None = None,
        ref_vis_patches: torch.Tensor | Sequence[torch.Tensor] | None = None,
        ref_grids: Sequence[tuple[int, int]] | None = None,
    ) -> dict[str, torch.Tensor]:
        return self.forward_single(
            ctx_vis=ctx_vis,
            hg=hg,
            wg=wg,
            vis_patches=vis_patches,
            hp=hp,
            wp=wp,
            query_summary=query_summary,
            ref_vis_patches=ref_vis_patches,
            ref_grids=ref_grids,
        )

    def forward_from_sequence(
        self,
        last_hidden_state: torch.Tensor,  # [L, text_dim] or [1, L, text_dim]
        target_coord: SplicedMediaCoord,
        vis_patches: torch.Tensor,  # [hp * wp, vis_dim]
        query_summary: torch.Tensor | None = None,
        ref_vis_patches: torch.Tensor | Sequence[torch.Tensor] | None = None,
        ref_grids: Sequence[tuple[int, int]] | None = None,
    ) -> dict[str, torch.Tensor]:
        """Slice `[content_start : content_end]` from `UltraBERT` output and predict box."""
        if target_coord.modality != "image":
            raise ValueError(
                f"SpatialBoxHeadV3 requires an 'image' target_coord, got {target_coord.modality!r}."
            )
        seq = last_hidden_state[0] if last_hidden_state.ndim == 3 else last_hidden_state
        expected = target_coord.hg * target_coord.wg
        ctx_vis = seq[target_coord.content_start : target_coord.content_end]
        if int(ctx_vis.shape[0]) != expected:
            raise ValueError(
                f"Spliced target span {target_coord.key!r} has {ctx_vis.shape[0]} tokens, "
                f"expected hg*wg={target_coord.hg}*{target_coord.wg}={expected}."
            )
        return self.forward_single(
            ctx_vis=ctx_vis,
            hg=target_coord.hg,
            wg=target_coord.wg,
            vis_patches=vis_patches,
            hp=target_coord.hp,
            wp=target_coord.wp,
            query_summary=query_summary,
            ref_vis_patches=ref_vis_patches,
            ref_grids=ref_grids,
        )


# ---------------------------------------------------------------------------
# Shared-State Block-Diagonal Multi-Question Packing (`6q` Requests)
# ---------------------------------------------------------------------------


def compute_spatial_box_v3_loss(
    box_out: Mapping[str, torch.Tensor],
    gt_box: Sequence[float] | torch.Tensor | None,
    *,
    present: bool = True,
    mask_pos_weight: float = 8.0,
    edge_sigma: float = 0.75,
    conf_weight: float = 1.5,
) -> dict[str, torch.Tensor]:
    """Composite `SpatialBoxHeadV3` loss fixing center-collapse & absent-FP (`#344`/`#345`).

    Combines:
      1. GIoU + 2*L1 on `box` (present only)
      2. 1D Gaussian-smoothed marginal KL loss on `y_top/y_bot/x_left/x_right_logits`
         (gives direct O(1) gradients to edge distributions from step 1!)
      3. Pos-weighted 2D foreground mask BCE (`pos_weight=8.0`) on present rows AND
         all-zero negative mask supervision on absent rows!
      4. Balanced binary confidence BCE (`conf_weight=1.5`) on both present and absent rows.
    """
    mask_logits = box_out["mask_logits"].float()
    hp, wp = int(mask_logits.shape[0]), int(mask_logits.shape[1])
    dev = mask_logits.device

    conf_logit = box_out["conf_logit"].float()
    conf_target = torch.tensor(1.0 if present else 0.0, device=dev, dtype=torch.float32)
    conf_loss = F.binary_cross_entropy_with_logits(conf_logit, conf_target)
    zero = conf_loss.new_zeros(())

    if not present or gt_box is None:
        gt_mask = torch.zeros((hp, wp), device=dev, dtype=torch.float32)
        mask_loss = F.binary_cross_entropy_with_logits(mask_logits, gt_mask)
        total = conf_weight * conf_loss + mask_loss
        return {"loss": total, "box": zero, "edge": zero, "mask": mask_loss, "conf": conf_loss}

    gt = (
        gt_box.to(device=dev, dtype=torch.float32)
        if isinstance(gt_box, torch.Tensor)
        else torch.tensor(list(gt_box), device=dev, dtype=torch.float32)
    )
    pred = box_out["box"].float()
    _iou, giou = box_iou_and_giou(pred, gt)
    box_loss = (1.0 - giou) + 2.0 * F.l1_loss(pred, gt)

    # 1D Gaussian-smoothed marginal edge targets (direct O(1) edge gradients)
    def _edge_ce(logits: torch.Tensor, coord_norm: torch.Tensor) -> torch.Tensor:
        n = int(logits.shape[0])
        centers = (torch.arange(n, device=dev, dtype=torch.float32) + 0.5) / float(n)
        dist = (centers - coord_norm) * float(n)
        target = F.softmax(-0.5 * (dist / float(edge_sigma)).pow(2), dim=0)
        return -(target * F.log_softmax(logits.float(), dim=0)).sum()

    edge_loss = 0.25 * (
        _edge_ce(box_out["y_top_logits"], gt[0])
        + _edge_ce(box_out["y_bot_logits"], gt[2])
        + _edge_ce(box_out["x_left_logits"], gt[1])
        + _edge_ce(box_out["x_right_logits"], gt[3])
    )

    # Pos-weighted 2D foreground mask BCE
    ys = (torch.arange(hp, device=dev, dtype=torch.float32) + 0.5) / float(hp)
    xs = (torch.arange(wp, device=dev, dtype=torch.float32) + 0.5) / float(wp)
    gt_mask = (
        ((ys >= gt[0]) & (ys <= gt[2])).float()[:, None]
        * ((xs >= gt[1]) & (xs <= gt[3])).float()[None, :]
    )
    if gt_mask.sum() < 0.5:
        cy_i = int(torch.clamp(((gt[0] + gt[2]) * 0.5 * hp).long(), 0, hp - 1).item())
        cx_i = int(torch.clamp(((gt[1] + gt[3]) * 0.5 * wp).long(), 0, wp - 1).item())
        gt_mask[cy_i, cx_i] = 1.0
    pw = torch.tensor(float(mask_pos_weight), device=dev, dtype=torch.float32)
    mask_loss = F.binary_cross_entropy_with_logits(mask_logits, gt_mask, pos_weight=pw)

    total = box_loss + edge_loss + mask_loss + conf_weight * conf_loss
    return {"loss": total, "box": box_loss, "edge": edge_loss, "mask": mask_loss, "conf": conf_loss}


def build_shared_state_block_diag_mask(
    prefix_len: int,
    q_lens: Sequence[int],
    *,
    dtype: torch.dtype | None = None,
    device: torch.device | str | None = None,
    return_additive: bool = False,
    neg_inf: float = float("-inf"),
) -> torch.Tensor:
    """Build exact `[total_len, total_len]` shared-state block-diagonal attention mask.

    Visibility invariants (`total_len = prefix_len + sum(q_lens)`):
    1. Shared prefix `[0 : prefix_len]` (inline media + JSON state) attends
       bidirectionally to `[0 : prefix_len]` and NEVER attends to any question
       span `[prefix_len : total_len]` (zero multi-question leakage into shared state).
    2. Each question span `q_k` attends bidirectionally within `q_k` AND attends
       to all shared prefix tokens `[0 : prefix_len]`.
    3. Strict sibling isolation: zero attention between `q_k` and `q_j` for all `k != j`.

    Returns a boolean `[total_len, total_len]` mask (`True` = attend, `False` = mask)
    by default, or an additive floating-point mask (`0.0` = attend, `neg_inf` = mask)
    when `return_additive=True` or a floating `dtype` is specified.
    """
    p_len = int(prefix_len)
    if p_len < 0:
        raise ValueError(f"prefix_len must be >= 0, got {p_len}")
    q_list = [int(ql) for ql in q_lens]
    if any(ql < 0 for ql in q_list):
        raise ValueError(f"All q_lens must be >= 0, got {q_list}")

    total_len = p_len + sum(q_list)
    mask = torch.zeros((total_len, total_len), dtype=torch.bool, device=device)

    # 1. Shared media+state prefix attends bidirectionally within [0 : prefix_len] only.
    if p_len > 0:
        mask[:p_len, :p_len] = True

    # 2. Each question span q_k attends to [0 : prefix_len] + itself [s : e], zero siblings.
    cursor = p_len
    for ql in q_list:
        end = cursor + ql
        if ql > 0:
            if p_len > 0:
                mask[cursor:end, :p_len] = True
            mask[cursor:end, cursor:end] = True
        cursor = end

    want_additive = return_additive or (dtype is not None and dtype.is_floating_point)
    if not want_additive:
        return mask

    out_dtype = dtype if (dtype is not None and dtype.is_floating_point) else torch.float32
    additive = torch.full((total_len, total_len), neg_inf, dtype=out_dtype, device=device)
    additive.masked_fill_(mask, 0.0)
    return additive


def build_shared_state_position_ids(
    prefix_len: int,
    q_lens: Sequence[int],
    *,
    device: torch.device | str | None = None,
) -> torch.Tensor:
    """Build shared logical RoPE position IDs `[total_len]` for packed multi-question passes.

    Prefix gets `0..prefix_len-1`; EVERY sibling question `q_k` starts at
    `prefix_len..prefix_len + q_len_k - 1` so packed `6q` passes match `1q`
    passes identically under both global and sliding-window RoPE layers.
    """
    p_len = int(prefix_len)
    if p_len < 0:
        raise ValueError(f"prefix_len must be >= 0, got {p_len}")
    parts: list[torch.Tensor] = []
    if p_len > 0:
        parts.append(torch.arange(p_len, dtype=torch.long, device=device))
    for ql in q_lens:
        q = int(ql)
        if q < 0:
            raise ValueError(f"q_len must be >= 0, got {q}")
        if q > 0:
            parts.append(torch.arange(p_len, p_len + q, dtype=torch.long, device=device))
    if not parts:
        return torch.empty((0,), dtype=torch.long, device=device)
    return torch.cat(parts, dim=0)


def apply_sliding_window_to_mask(
    mask: torch.Tensor,
    position_ids: torch.Tensor,
    local_window: int | None,
    *,
    neg_inf: float = float("-inf"),
) -> torch.Tensor:
    """Intersect a 2D boolean or additive mask with UltraBERT's logical sliding window."""
    if local_window is None:
        return mask
    pos = position_ids.reshape(-1)
    within = (pos[:, None] - pos[None, :]).abs() <= int(local_window)
    if mask.dtype == torch.bool:
        return mask & within.to(device=mask.device)
    return mask.masked_fill(~within.to(device=mask.device), neg_inf)


def select_serving_attention_path(
    total_len: int,
    *,
    dense_sdpa_max_len: int = SHARED_STATE_DENSE_SDPA_MAX_LEN,
    question_type: str | None = None,
) -> Literal["dense_sdpa_packed", "media_cache_varlen", "full_bidirectional_box"]:
    """Select Candle serving execution path (`#136` pin 4 + `#175` box guard):

    - `question_type == "box"`: ALWAYS dispatch in a **full-bidirectional** pass
      (reusing `MediaContextCache`, `media_enc ~0.05ms`) so target-scene visual tokens
      inside the prefix attend directly to the box query and reference exemplar.
      Running a `box` question under the prefix-isolated shared-state packed mask would
      mask `Prefix -> q_k` and make `SpatialBoxHeadV3` question-blind!
    - Non-box (`noul`/`choice`/`score`) with `total_len <= dense_sdpa_max_len` (default
      `1024`): single packed forward pass with dense SDPA + 2D prefix-isolated
      shared-state block-diagonal mask (encodes media+state ONCE).
    - Non-box with `total_len > dense_sdpa_max_len`: fall back to `MediaContextCache` +
      batched `candle_flash_attn::flash_attn_varlen`.
    """
    if question_type is not None and str(question_type).strip().lower() == "box":
        return "full_bidirectional_box"
    if int(total_len) <= int(dense_sdpa_max_len):
        return "dense_sdpa_packed"
    return "media_cache_varlen"


def compute_omni_v3_token_budget(
    *,
    num_images: int,
    tokens_per_image: int,
    state_tokens: int,
    q_lens: Sequence[int],
    audio_tokens: int = 0,
    num_audio_clips: int = 0,
    dense_sdpa_max_len: int = SHARED_STATE_DENSE_SDPA_MAX_LEN,
) -> dict[str, Any]:
    """Compute exact packed vs naive token counts and Candle serving path selection."""
    img_overhead = int(num_images) * (int(tokens_per_image) + 2)  # +2 for <img_start>/<img_end>
    aud_overhead = int(audio_tokens) + (2 * int(num_audio_clips) if audio_tokens > 0 else 0)
    prefix_len = img_overhead + aud_overhead + int(state_tokens)
    q_total = sum(int(q) for q in q_lens)
    packed_total = prefix_len + q_total
    naive_total = len(q_lens) * prefix_len + q_total if q_lens else prefix_len
    return {
        "prefix_len": prefix_len,
        "q_total": q_total,
        "packed_total_len": packed_total,
        "naive_total_len": naive_total,
        "token_reduction_factor": round(float(naive_total) / float(max(1, packed_total)), 2),
        "serving_path": select_serving_attention_path(packed_total, dense_sdpa_max_len=dense_sdpa_max_len),
    }


# ---------------------------------------------------------------------------
# Unified HerbOmniV3 ("No-Bridge") Early-Fusion Model Wrapper
# ---------------------------------------------------------------------------


class HerbOmniV3(nn.Module):
    """Bridge-free Early-Fusion Herb-Omni v3 wrapper around `UltraBERT-150M`.

    Explicitly omits `VisionCrossAttnBridge` and `AudioCrossAttnBridge`.
    Works with both production `UltrabertModel` / `Siglip2VisionModel` /
    `DashengAudioEncoder` / `PortableHybridSetAttentionHead` and lightweight
    CPU test backbones for `@vp-training`'s Stage 1/2 Spark pilot and unit tests.
    """

    def __init__(
        self,
        config: HerbOmniV3Config,
        *,
        backbone: nn.Module,
        vision_encoder: nn.Module | None = None,
        audio_encoder: nn.Module | None = None,
        decision_head: nn.Module | None = None,
        attach_lora: bool = True,
    ) -> None:
        super().__init__()
        if config.fusion_mode != FUSION_MODE_EARLY_INLINE:
            raise ValueError(
                f"HerbOmniV3 requires fusion_mode={FUSION_MODE_EARLY_INLINE!r}, got {config.fusion_mode!r}."
            )
        self.config = config
        self.backbone = backbone
        self.vision_encoder = vision_encoder
        self.audio_encoder = audio_encoder
        self.decision_head = decision_head

        # Explicitly no cross-attention bridges in Omni v3!
        self.vision_fusion = None
        self.audio_fusion = None

        h_dim = int(config.hidden_size)
        if config.has_vision:
            self.vision_projector: NaFlexPixelShuffleProjector | None = NaFlexPixelShuffleProjector(
                in_dim=int(config.vision_hidden_size),
                hidden_dim=int(config.vision_projector_hidden_size),
                out_dim=h_dim,
                scale=int(config.vision_pixel_shuffle_factor),
            )
            self.img_start_embed: nn.Parameter | None = nn.Parameter(torch.empty(1, h_dim))
            self.img_end_embed: nn.Parameter | None = nn.Parameter(torch.empty(1, h_dim))
            nn.init.normal_(self.img_start_embed, std=0.02)
            nn.init.normal_(self.img_end_embed, std=0.02)
        else:
            self.vision_projector = None
            self.img_start_embed = None
            self.img_end_embed = None

        if config.has_audio:
            self.audio_projector: DashengAudioProjector | None = DashengAudioProjector(
                in_dim=int(config.audio_hidden_size),
                hidden_dim=int(config.audio_projector_hidden_size),
                out_dim=h_dim,
                pool_stride=int(config.audio_pool_stride),
            )
            self.aud_start_embed: nn.Parameter | None = nn.Parameter(torch.empty(1, h_dim))
            self.aud_end_embed: nn.Parameter | None = nn.Parameter(torch.empty(1, h_dim))
            nn.init.normal_(self.aud_start_embed, std=0.02)
            nn.init.normal_(self.aud_end_embed, std=0.02)
        else:
            self.audio_projector = None
            self.aud_start_embed = None
            self.aud_end_embed = None

        if config.has_box_head:
            self.box_head: SpatialBoxHeadV3 | None = SpatialBoxHeadV3(
                vis_dim=int(config.vision_hidden_size),
                text_dim=h_dim,
                hidden_dim=int(config.box_head_dim),
            )
        else:
            self.box_head = None

        self.lora_modules: list[ModalityLoRALinear] = []
        if attach_lora and config.modality_lora.rank > 0:
            self.lora_modules = attach_modality_lora(
                self.backbone,
                rank=config.modality_lora.rank,
                alpha=config.modality_lora.alpha,
                dropout=config.modality_lora.dropout,
                targets=config.modality_lora.targets,
                start_layer=config.modality_lora.start_layer,
                end_layer=config.modality_lora.end_layer,
            )

        if should_merge_modality_lora_from_env():
            self.merge_modality_lora(replace_with_linear=False)

    def get_config_dict(self) -> dict[str, Any]:
        """Return Candle-compatible `config.json` dictionary."""
        return self.config.to_dict()

    def merge_modality_lora(self, *, replace_with_linear: bool = False) -> int:
        """Fold Modality LoRA into base backbone weights (`HERB_MERGE_MODALITY_LORA=1`)."""
        count = merge_modality_lora(self.backbone, replace_with_linear=replace_with_linear)
        if replace_with_linear:
            self.lora_modules = []
        return count

    def unmerge_modality_lora(self) -> int:
        """Reverse an in-place `merge_modality_lora(replace_with_linear=False)`."""
        return unmerge_modality_lora(self.backbone)

    def modality_lora_state_dict(self) -> dict[str, torch.Tensor]:
        """Return flat Candle-compatible `backbone.layers.{i}.{self_attn|mlp}.{proj}.lora_{A|B}`."""
        return extract_modality_lora_state_dict(self)

    def prepare_vision_span(
        self,
        key: str,
        vis_patches: torch.Tensor,  # [hp * wp, vis_dim] or [1, N, vis_dim]
        spatial_shape: tuple[int, int],
        *,
        high_res: bool = False,
        max_tokens: int | None = None,
    ) -> tuple[MediaSpan, torch.Tensor]:
        """Project raw SigLIP2 patch tokens into a boundary-wrapped `MediaSpan` + clean high-res skip."""
        if self.vision_projector is None or self.img_start_embed is None or self.img_end_embed is None:
            raise RuntimeError("HerbOmniV3 was initialized with has_vision=False.")
        hp, wp = int(spatial_shape[0]), int(spatial_shape[1])
        tokens_3d = vis_patches.unsqueeze(0) if vis_patches.ndim == 2 else vis_patches
        shapes = torch.tensor([[hp, wp]], dtype=torch.long, device=tokens_3d.device)
        budget = (
            int(max_tokens)
            if max_tokens is not None
            else (self.config.highres_box_tokens if high_res else self.config.default_image_tokens)
        )
        grid = self.vision_projector.forward_with_grids(tokens_3d, shapes, max_tokens=budget)[0]
        span = wrap_media_span(
            key=key,
            modality="image",
            content_embeds=grid.tokens,
            start_embed=self.img_start_embed,
            end_embed=self.img_end_embed,
            hp=grid.hp,
            wp=grid.wp,
            hg=grid.hg,
            wg=grid.wg,
        )
        raw_skip = tokens_3d[0, : hp * wp]
        return span, raw_skip

    def prepare_audio_span(
        self,
        key: str,
        audio_enc_hidden: torch.Tensor,  # [T, aud_dim] or [1, T, aud_dim]
        actual_mel_frames: int | None = None,
    ) -> MediaSpan:
        """Project Dasheng frame states into a boundary-wrapped audio `MediaSpan`."""
        if self.audio_projector is None or self.aud_start_embed is None or self.aud_end_embed is None:
            raise RuntimeError("HerbOmniV3 was initialized with has_audio=False.")
        hidden_3d = audio_enc_hidden.unsqueeze(0) if audio_enc_hidden.ndim == 2 else audio_enc_hidden
        mel_arg = [int(actual_mel_frames)] if actual_mel_frames is not None else None
        proj, lengths = self.audio_projector(hidden_3d, actual_mel_frames=mel_arg)
        content = proj[0, : lengths[0]]
        return wrap_media_span(
            key=key,
            modality="audio",
            content_embeds=content,
            start_embed=self.aud_start_embed,
            end_embed=self.aud_end_embed,
        )

    def embed_tokens(self, input_ids: torch.Tensor) -> torch.Tensor:
        """Embed token IDs using the underlying `UltraBERT` embedding table."""
        emb_layer = getattr(self.backbone, "embed_tokens", None)
        if emb_layer is None and hasattr(self.backbone, "get_input_embeddings"):
            emb_layer = self.backbone.get_input_embeddings()
        if emb_layer is None:
            raise AttributeError("Backbone does not expose `embed_tokens` or `get_input_embeddings()`.")
        return emb_layer(input_ids)

    def forward_backbone(
        self,
        *,
        input_ids: torch.Tensor | None = None,
        inputs_embeds: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.Tensor | None = None,
        has_media: bool | torch.Tensor = False,
        **backbone_kwargs: Any,
    ) -> Any:
        """Run `UltraBERT` under `modality_lora_context(active=has_media)`.

        When `has_media=False` (text-only), ContextVar stays inactive -> exact
        `0.000000` max abs diff vs base text backbone.
        """
        call_kwargs: dict[str, Any] = dict(backbone_kwargs)
        if input_ids is not None:
            call_kwargs["input_ids"] = input_ids
        if inputs_embeds is not None:
            call_kwargs["inputs_embeds"] = inputs_embeds
        if attention_mask is not None:
            call_kwargs["attention_mask"] = attention_mask
        if position_ids is not None:
            call_kwargs["position_ids"] = position_ids

        with modality_lora_context(active=has_media):
            return self.backbone(**call_kwargs)

    @staticmethod
    def _extract_last_hidden(backbone_out: Any) -> torch.Tensor:
        if isinstance(backbone_out, torch.Tensor):
            return backbone_out
        if hasattr(backbone_out, "last_hidden_state"):
            return backbone_out.last_hidden_state
        if isinstance(backbone_out, Mapping) and "last_hidden_state" in backbone_out:
            return backbone_out["last_hidden_state"]
        if isinstance(backbone_out, (tuple, list)) and len(backbone_out) > 0:
            return backbone_out[0]
        raise TypeError(f"Unsupported backbone output type: {type(backbone_out).__name__}")

    def forward_inline(
        self,
        *,
        text_embeds: torch.Tensor | None = None,
        input_ids: torch.Tensor | None = None,
        placeholder_spans: Sequence[PlaceholderSpan | tuple[str, int, int]] = (),
        media_spans: Mapping[str, MediaSpan] | Sequence[MediaSpan] = (),
        raw_vision_skips: Mapping[str, torch.Tensor] | None = None,
        target_box_key: str | None = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.Tensor | None = None,
        prefix_insert_pos: int = 0,
        **backbone_kwargs: Any,
    ) -> dict[str, Any]:
        """End-to-end No-Bridge inline early-fusion forward + optional `SpatialBoxHeadV3`."""
        if text_embeds is None:
            if input_ids is None:
                raise ValueError("Provide either `text_embeds` or `input_ids`.")
            text_embeds = self.embed_tokens(input_ids)

        has_media = bool(media_spans)
        if has_media:
            spliced = splice_inline_media_embeds(
                text_embeds,
                placeholder_spans=placeholder_spans,
                media_spans=media_spans,
                prefix_insert_pos=prefix_insert_pos,
            )
            in_embeds = spliced.inputs_embeds
            if in_embeds.ndim == 2:
                in_embeds = in_embeds.unsqueeze(0)
        else:
            spliced = None
            in_embeds = text_embeds.unsqueeze(0) if text_embeds.ndim == 2 else text_embeds

        backbone_out = self.forward_backbone(
            inputs_embeds=in_embeds,
            attention_mask=attention_mask,
            position_ids=position_ids,
            has_media=has_media,
            **backbone_kwargs,
        )
        last_hidden = self._extract_last_hidden(backbone_out)

        box_out: dict[str, torch.Tensor] | None = None
        if target_box_key is not None:
            if self.box_head is None:
                raise RuntimeError("target_box_key requested but has_box_head=False.")
            if spliced is None:
                raise ValueError("target_box_key requires at least one spliced image MediaSpan.")
            if raw_vision_skips is None or target_box_key not in raw_vision_skips:
                raise KeyError(
                    f"Missing pre-shuffle high-res SigLIP2 skip tensor in raw_vision_skips for {target_box_key!r}."
                )
            coord = spliced.coord_for(target_box_key)
            ref_patches: list[torch.Tensor] = []
            ref_grids: list[tuple[int, int]] = []
            seen_refs: set[str] = set()
            for mc in spliced.media_coords:
                if (
                    mc.modality == "image"
                    and mc.key != target_box_key
                    and mc.key not in seen_refs
                    and mc.key in raw_vision_skips
                ):
                    seen_refs.add(mc.key)
                    ref_patches.append(raw_vision_skips[mc.key])
                    ref_grids.append((mc.hp, mc.wp))
            box_out = self.box_head.forward_from_sequence(
                last_hidden_state=last_hidden,
                target_coord=coord,
                vis_patches=raw_vision_skips[target_box_key],
                ref_vis_patches=ref_patches if ref_patches else None,
                ref_grids=ref_grids if ref_grids else None,
            )

        return {
            "last_hidden_state": last_hidden,
            "backbone_output": backbone_out,
            "spliced": spliced,
            "box_output": box_out,
            "has_media": has_media,
        }

    def configure_training_stage(
        self,
        stage: Literal["stage1_projector", "stage2_lora", "stage2_full"],
    ) -> dict[str, int]:
        """Configure trainable vs frozen parameters for the 2-stage No-Bridge Spark pilot.

        - `stage1_projector`: freezes `backbone`, `vision_encoder`, `audio_encoder`,
          and `decision_head`; trains ONLY projectors, boundary embeddings, and `box_head`.
        - `stage2_lora` (Arm A): freezes base `backbone` weights, `vision_encoder`,
          `audio_encoder`, and `decision_head`; trains ONLY flat `lora_A`/`lora_B`
          + projectors + boundary embeddings + `box_head`.
        - `stage2_full` (Arm B): unfreezes `backbone` + projectors + boundary
          embeddings + `box_head` (keeping vision/audio encoders frozen).
        """
        if stage not in ("stage1_projector", "stage2_lora", "stage2_full"):
            raise ValueError(f"Unknown training stage {stage!r}")

        # Freeze everything first.
        for p in self.parameters():
            p.requires_grad_(False)

        # Always train projectors, media boundary embeddings, and SpatialBoxHeadV3.
        always_train_modules = (self.vision_projector, self.audio_projector, self.box_head)
        for mod in always_train_modules:
            if mod is not None:
                for p in mod.parameters():
                    p.requires_grad_(True)
        for emb_param in (
            self.img_start_embed,
            self.img_end_embed,
            self.aud_start_embed,
            self.aud_end_embed,
        ):
            if emb_param is not None:
                emb_param.requires_grad_(True)

        if stage == "stage2_lora":
            for name, param in self.backbone.named_parameters():
                if name.endswith(".lora_A") or name.endswith(".lora_B"):
                    param.requires_grad_(True)
        elif stage == "stage2_full":
            for name, param in self.backbone.named_parameters():
                if not (name.endswith(".lora_A") or name.endswith(".lora_B")):
                    param.requires_grad_(True)

        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        frozen = sum(p.numel() for p in self.parameters() if not p.requires_grad)
        return {"trainable_params": trainable, "frozen_params": frozen}


# Alias matching training pilot convention (`#140`).
HerbOmniV3ForDecisions = HerbOmniV3


__all__ = [
    "FUSION_MODE_BRIDGE",
    "FUSION_MODE_EARLY_INLINE",
    "DEFAULT_MODALITY_LORA_TARGETS",
    "DEFAULT_IMAGE_TOKENS",
    "HIGHRES_BOX_TOKENS",
    "SHARED_STATE_DENSE_SDPA_MAX_LEN",
    "resolve_fusion_mode",
    "should_merge_modality_lora_from_env",
    "ModalityLoRAConfig",
    "HerbOmniV3Config",
    "modality_lora_context",
    "is_modality_lora_active",
    "ModalityLoRALinear",
    "attach_modality_lora",
    "merge_modality_lora",
    "unmerge_modality_lora",
    "extract_modality_lora_state_dict",
    "ProjectedVisionGrid",
    "NaFlexPixelShuffleProjector",
    "DashengAudioProjector",
    "PlaceholderSpan",
    "MediaSpan",
    "SplicedMediaCoord",
    "SplicedSequence",
    "wrap_media_span",
    "find_asset_placeholder_spans",
    "splice_inline_media_embeds",
    "box_iou_and_giou",
    "SpatialBoxHeadV3",
    "compute_spatial_box_v3_loss",
    "build_shared_state_block_diag_mask",
    "build_shared_state_position_ids",
    "apply_sliding_window_to_mask",
    "select_serving_attention_path",
    "compute_omni_v3_token_budget",
    "HerbOmniV3",
    "HerbOmniV3ForDecisions",
]
