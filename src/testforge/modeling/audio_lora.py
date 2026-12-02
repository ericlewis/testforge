"""ContextVar-Gated Flat `audio_lora` Adapter for Native Audio & Cross-Modal AV Grounding.

Wraps `ModalityLoRALinear` (or `nn.Linear`) with an independent ContextVar-gated
low-rank residual (`audio_lora_A`, `audio_lora_B`) so native audio & AV training:
  1. Preserves exact `0.00000000` bit-identity for text-only (`modality=False, audio=False`).
  2. Preserves exact `0.00000000` bit-identity for Stage-2 vision-only (`modality=True, audio=False`).
  3. Exports a flat `~14.8 MB` BF16 `audio_decision_lora.safetensors` (`r=28`) with
     Candle-compatible `backbone.layers.{i}...{lora_A,lora_B}` keys.
"""

from __future__ import annotations

import contextlib
from contextvars import ContextVar
import math
from typing import Iterator, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from testforge.modeling.herb_omni_v3 import (
    DEFAULT_MODALITY_LORA_TARGETS,
    ModalityLoRALinear,
)

_ACTIVE_AUDIO_LORA: ContextVar[bool] = ContextVar("herb_omni_v3_audio_lora", default=False)


@contextlib.contextmanager
def audio_lora_context(active: bool = True) -> Iterator[None]:
    """Thread/async-safe ContextVar gate controlling `AudioLoRALinear` layers."""
    token = _ACTIVE_AUDIO_LORA.set(bool(active))
    try:
        yield
    finally:
        _ACTIVE_AUDIO_LORA.reset(token)


def is_audio_lora_active() -> bool:
    """Return whether `AudioLoRALinear` is currently active in this context."""
    return _ACTIVE_AUDIO_LORA.get()


class AudioLoRALinear(nn.Module):
    """Wraps a frozen `ModalityLoRALinear` or `nn.Linear` with a gated `audio_lora` residual."""

    def __init__(
        self,
        base_module: nn.Module,
        *,
        rank: int = 28,
        alpha: float = 28.0,
        dropout: float = 0.0,
        lora_dtype: torch.dtype = torch.float32,
    ) -> None:
        super().__init__()
        if not isinstance(base_module, (ModalityLoRALinear, nn.Linear)):
            raise TypeError(
                f"Expected ModalityLoRALinear or nn.Linear, got {type(base_module).__name__}"
            )
        if int(rank) <= 0:
            raise ValueError(f"AudioLoRALinear rank must be > 0, got {rank}")

        self.base_module = base_module
        self.in_features = int(base_module.in_features)
        self.out_features = int(base_module.out_features)
        self.rank = int(rank)
        self.alpha = float(alpha)
        self.scaling = self.alpha / float(self.rank)

        dev = base_module.weight.device
        self.audio_lora_A = nn.Parameter(
            torch.empty((self.rank, self.in_features), device=dev, dtype=lora_dtype)
        )
        self.audio_lora_B = nn.Parameter(
            torch.zeros((self.out_features, self.rank), device=dev, dtype=lora_dtype)
        )
        nn.init.kaiming_uniform_(self.audio_lora_A, a=math.sqrt(5))
        self.dropout: nn.Module = (
            nn.Dropout(p=float(dropout)) if float(dropout) > 0.0 else nn.Identity()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base_module(x)
        if not _ACTIVE_AUDIO_LORA.get():
            return out

        dev_type = x.device.type if x.device.type in ("cpu", "cuda") else "cpu"
        with torch.autocast(device_type=dev_type, enabled=False):
            xf = self.dropout(x.float())
            h = F.linear(xf, self.audio_lora_A.float())
            delta = F.linear(h, self.audio_lora_B.float()) * self.scaling
        return out + delta.to(dtype=out.dtype)

    def extra_repr(self) -> str:
        return (
            f"in_features={self.in_features}, out_features={self.out_features}, "
            f"rank={self.rank}, alpha={self.alpha}"
        )


def attach_audio_lora(
    backbone: nn.Module,
    *,
    rank: int = 28,
    alpha: float = 28.0,
    dropout: float = 0.0,
    targets: Sequence[str] = DEFAULT_MODALITY_LORA_TARGETS,
    start_layer: int = 0,
    end_layer: int | None = None,
    lora_dtype: torch.dtype = torch.float32,
) -> list[AudioLoRALinear]:
    """Attach `AudioLoRALinear` across `backbone.layers[start:end]` over target projections."""
    layers = getattr(backbone, "layers", None)
    if layers is None:
        raise ValueError("backbone must expose `.layers` ModuleList")
    n_layers = len(layers)
    hi = n_layers if end_layer is None else min(n_layers, int(end_layer))
    lo = max(0, int(start_layer))
    target_set = set(targets)
    wrapped: list[AudioLoRALinear] = []

    for li in range(lo, hi):
        layer = layers[li]
        for parent_name, child_name in (
            ("self_attn", "q_proj"),
            ("self_attn", "k_proj"),
            ("self_attn", "v_proj"),
            ("self_attn", "o_proj"),
            ("mlp", "gate_proj"),
            ("mlp", "up_proj"),
            ("mlp", "down_proj"),
        ):
            if child_name not in target_set:
                continue
            parent = getattr(layer, parent_name, None)
            if parent is None:
                continue
            child = getattr(parent, child_name, None)
            if child is None or isinstance(child, AudioLoRALinear):
                continue
            if not isinstance(child, (ModalityLoRALinear, nn.Linear)):
                continue
            mod = AudioLoRALinear(
                child,
                rank=rank,
                alpha=alpha,
                dropout=dropout,
                lora_dtype=lora_dtype,
            )
            setattr(parent, child_name, mod)
            wrapped.append(mod)
    return wrapped


def extract_audio_lora_state_dict(
    model: nn.Module,
    *,
    dtype: torch.dtype = torch.bfloat16,
    flat_candle_keys: bool = True,
) -> dict[str, torch.Tensor]:
    """Extract `audio_lora` weights into a compact CPU dict (`~14.8 MB` at r=28 BF16)."""
    out: dict[str, torch.Tensor] = {}
    for k, v in model.state_dict().items():
        if k.endswith(".audio_lora_A") or k.endswith(".audio_lora_B"):
            clean_k = k.replace(".audio_lora_A", ".lora_A").replace(".audio_lora_B", ".lora_B") if flat_candle_keys else k
            out[clean_k] = v.detach().to(dtype=dtype, device="cpu").contiguous()
    return out


def load_audio_lora_state_dict(
    model: nn.Module,
    state_dict: dict[str, torch.Tensor],
) -> int:
    """Reload flat Candle-keyed or `audio_lora_*`-keyed weights into attached `AudioLoRALinear`s."""
    remapped: dict[str, torch.Tensor] = {}
    model_keys = set(model.state_dict().keys())
    for k, v in state_dict.items():
        if k in model_keys:
            remapped[k] = v
            continue
        if k.endswith(".lora_A"):
            cand = k[: -len(".lora_A")] + ".audio_lora_A"
            if cand in model_keys:
                remapped[cand] = v
                continue
        if k.endswith(".lora_B"):
            cand = k[: -len(".lora_B")] + ".audio_lora_B"
            if cand in model_keys:
                remapped[cand] = v
                continue
    missing_or_unexpected = model.load_state_dict(remapped, strict=False)
    _ = missing_or_unexpected
    return len(remapped)
