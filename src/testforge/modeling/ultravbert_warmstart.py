"""UltraVBERT (MIT) warm-start bridge for Herb-Omni v3 Arm C.

Provides:
  * `UltraVBertConnector`: 4x4 pixel-shuffle + bias-free Linear(12288->768) + RMSNorm,
    weight-compatible with `athrael-soju/UltraVBERT` `connector.*`.
  * `remap_ultravbert_state_dict`: vision/connector key remap with the CHW->HWC
    patch-embedding permute (Candle `media.rs:181` parity) and a `WarmStartReport`.
  * `init_modality_lora_from_backbone_delta`: truncated-SVD warm start of
    `ModalityLoRALinear` from `W_uvb - W_base`; base weights are never modified.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Mapping

import torch
import torch.nn as nn
import torch.nn.functional as F

from testforge.modeling.herb_omni_v3 import ModalityLoRALinear

__all__ = [
    "UltraVBertConnector",
    "WarmStartReport",
    "LoraInitReport",
    "pixel_shuffle",
    "tile_2x2_plus_global",
    "remap_ultravbert_state_dict",
    "init_modality_lora_from_backbone_delta",
]


def pixel_shuffle(x: torch.Tensor, factor: int) -> torch.Tensor:
    """Idefics3/ModernVBert pixel shuffle: [B, H*W, C] -> [B, (H/f)*(W/f), C*f*f]."""
    b, n, c = x.shape
    side = int(round(n**0.5))
    if side * side != n or side % factor:
        raise ValueError(f"cannot pixel-shuffle {n} tokens (side {side}) by {factor}")
    x = x.view(b, side, side, c)
    x = x.view(b, side, side // factor, c * factor)
    x = x.permute(0, 2, 1, 3)
    x = x.reshape(b, side // factor, side // factor, c * factor * factor)
    x = x.permute(0, 2, 1, 3)
    return x.reshape(b, (side // factor) ** 2, c * factor * factor)


class _RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        xf = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps)
        return self.weight * xf.to(x.dtype)


class _Proj(nn.Module):
    def __init__(self, i: int, o: int) -> None:
        super().__init__()
        self.proj = nn.Linear(i, o, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(x)


def tile_2x2_plus_global(pixels: torch.Tensor, tile: int = 512) -> torch.Tensor:
    """[B,3,2T,2T] -> [B,5,3,T,T]: four quadrant tiles (row-major) + bilinear global view."""
    b, c, h, w = pixels.shape
    if h != 2 * tile or w != 2 * tile:
        raise ValueError(f"expected {2 * tile}px square input, got {h}x{w}")
    tiles = [
        pixels[:, :, r * tile : (r + 1) * tile, q * tile : (q + 1) * tile]
        for r in range(2)
        for q in range(2)
    ]
    glob = F.interpolate(pixels, size=(tile, tile), mode="bilinear", align_corners=False, antialias=True)
    return torch.stack(tiles + [glob], dim=1)


class UltraVBertConnector(nn.Module):
    """Pixel-shuffle connector. State-dict keys: `proj.weight [768,12288]`, `norm.weight [768]`.

    (`connector.modality_projection.proj.weight` / `connector.norm.weight` upstream.)
    """

    def __init__(self, vision_dim: int = 768, out_dim: int = 768, pixel_shuffle_factor: int = 4,
                 eps: float = 1e-6) -> None:
        super().__init__()
        self.factor = int(pixel_shuffle_factor)
        self.vision_dim = vision_dim
        self.proj = nn.Linear(vision_dim * self.factor**2, out_dim, bias=False)
        self.norm = _RMSNorm(out_dim, eps)

    def forward(self, feats: torch.Tensor, return_skip: bool = False):
        """feats: [B, 1024, 768] (32x32 grid) -> [B, 64, 768]; with skip: (tokens, feats)."""
        out = self.norm(self.proj(pixel_shuffle(feats, self.factor)))
        return (out, feats) if return_skip else out

    def forward_tiled(self, feats: torch.Tensor, return_skip: bool = False):
        """feats: [B, 5, 1024, 768] (2x2 tiles + global) -> [B, 320, 768]."""
        b, t, n, c = feats.shape
        out = self.forward(feats.reshape(b * t, n, c)).reshape(b, t * (n // self.factor**2), -1)
        return (out, feats) if return_skip else out


@dataclass
class WarmStartReport:
    mapped_keys: list[str] = field(default_factory=list)
    skipped_keys: list[str] = field(default_factory=list)
    hwc_permuted_keys: list[str] = field(default_factory=list)
    shape_verified: int = 0
    shape_mismatch: list[str] = field(default_factory=list)


def _strip(k: str) -> str:
    return k[len("model."):] if k.startswith("model.") else k


def remap_ultravbert_state_dict(
    state: Mapping[str, torch.Tensor],
    *,
    expected_shapes: Mapping[str, tuple[int, ...]] | None = None,
    vision_prefix: str = "vision_encoder.",
    projector_prefix: str = "vision_projector.",
) -> tuple[dict[str, torch.Tensor], WarmStartReport]:
    """Remap UltraVBERT vision tower + connector tensors to HerbOmniV3 keys.

    Text-model tensors are skipped (handled by the SVD LoRA init); `vision_model.head.*` dropped.
    """
    out: dict[str, torch.Tensor] = {}
    rep = WarmStartReport()
    for raw, t in state.items():
        k = _strip(raw)
        if k.startswith("vision_model.") and not k.startswith("vision_model.head."):
            dst = vision_prefix + k[len("vision_model."):]
            if k == "vision_model.embeddings.patch_embedding.weight" and t.ndim == 4:
                o, c, ph, pw = t.shape
                t = t.permute(0, 2, 3, 1).reshape(o, ph * pw * c).contiguous()
                rep.hwc_permuted_keys.append(dst)
        elif k == "connector.modality_projection.proj.weight":
            dst = projector_prefix + "proj.weight"
        elif k == "connector.norm.weight":
            dst = projector_prefix + "norm.weight"
        else:
            rep.skipped_keys.append(raw)
            continue
        out[dst] = t
        rep.mapped_keys.append(dst)
        if expected_shapes is not None and dst in expected_shapes:
            if tuple(t.shape) == tuple(expected_shapes[dst]):
                rep.shape_verified += 1
            else:
                rep.shape_mismatch.append(f"{dst}: {tuple(t.shape)} != {tuple(expected_shapes[dst])}")
    return out, rep


@dataclass
class LoraInitReport:
    initialized: list[str] = field(default_factory=list)
    missing: list[str] = field(default_factory=list)
    rel_error: dict[str, float] = field(default_factory=dict)


def _lookup(uvb: Mapping[str, torch.Tensor], name: str) -> torch.Tensor | None:
    cands = [name, name.replace("backbone.", "text_model.", 1)]
    cands += ["model." + c for c in cands]
    for c in cands:
        for suffix in (".weight",):
            if c + suffix in uvb:
                return uvb[c + suffix]
    return None


@torch.no_grad()
def init_modality_lora_from_backbone_delta(
    model: nn.Module,
    uvb_state: Mapping[str, torch.Tensor],
    base_state: Mapping[str, torch.Tensor] | None = None,
    *,
    init_scale: float = 1.0,
) -> LoraInitReport:
    """SVD-init every `ModalityLoRALinear` so scaling * B@A ~= init_scale * (W_uvb - W_base).

    `base_state` maps `<module name>.weight` -> W_base; defaults to the module's own (frozen)
    weight. Base weights are never written. SVD is done in FP32.
    """
    rep = LoraInitReport()
    for name, mod in model.named_modules():
        if not isinstance(mod, ModalityLoRALinear):
            continue
        w_uvb = _lookup(uvb_state, name)
        if w_uvb is None:
            rep.missing.append(name)
            continue
        w_base = base_state[name + ".weight"] if base_state is not None else mod.weight
        delta = w_uvb.detach().float().cpu() - w_base.detach().float().cpu()
        if delta.shape != (mod.out_features, mod.in_features):
            raise ValueError(f"{name}: delta shape {tuple(delta.shape)} != "
                             f"({mod.out_features}, {mod.in_features})")
        u, s, vh = torch.linalg.svd(delta, full_matrices=False)
        r = min(mod.rank, s.numel())
        root = (s[:r] * float(init_scale)).sqrt() / (mod.scaling**0.5)
        a = torch.zeros_like(mod.lora_A, dtype=torch.float32, device="cpu")
        b = torch.zeros_like(mod.lora_B, dtype=torch.float32, device="cpu")
        a[:r] = root[:, None] * vh[:r]
        b[:, :r] = u[:, :r] * root[None, :]
        mod.lora_A.copy_(a.to(mod.lora_A.device, mod.lora_A.dtype))
        mod.lora_B.copy_(b.to(mod.lora_B.device, mod.lora_B.dtype))
        approx = mod.scaling * (b @ a)
        target = delta * float(init_scale)
        rep.rel_error[name] = float((approx - target).norm() / target.norm().clamp_min(1e-12))
        rep.initialized.append(name)
    return rep
