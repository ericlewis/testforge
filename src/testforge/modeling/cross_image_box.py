"""Cross-Image SpatialBoxHead v2.5 & Dense SigLIP2 Similarity Primitives for Herb-Omni.

Implements BOTH:
  1. The exact Candle<->PyTorch bit-parity `SpatialBoxHead v2.5` residual serving contract
     (`docs/SPATIAL_BOX_V25_SERVING_SPEC.md`, safetensors prefix `box_head.cross_ref.*`):
       - Pin 1: `q_raw_proj` applied strictly to `q_text_toks` slice and added ONLY to
         `qf[L_ref : L_ref + L_q]` (zero `LnLinear` bias leak onto `ctx_ref`).
       - Pin 2: `sim_proj.0` `Conv2d(4, D, 3, padding=1)`, `sim_proj.1` `GroupNorm(8, D, eps=1e-5)`,
         `sim_proj.2` & `conf_delta.1` exact `nn.GELU()` (`gelu_erf`), zero-init `sim_proj.3` & `conf_delta.2`.
       - Pin 3: `f_vis += sim_proj(sim_map_2d).flatten(1).T` injected BEFORE both
         `f = f_vis + coord_proj(coords)` and `align_v(f_vis)`.
       - Pin 4: `lower_median(sim_max)` (`sorted[(n-1)//2]`) + `cross_ref_zeroshot_alpha` (default `0.0`).
  2. Higher-capacity `CrossImageBoxAdapter` (multi-scale similarity + exemplar-conditioned
     cross-attention) for pilot capacity comparisons.
  3. Zero-shot dense SigLIP2 similarity map box extraction & 2-stage coarse-to-fine zoom helpers.

Strict Backward-Compatibility Invariant:
  When `ref_vis_patches` is `None` or empty, `SpatialBoxHeadV25.forward_single(...)` delegates
  directly to `base_head.forward_single(...)` with literal 0.0 single-image regression.

Pure PyTorch, Apache-2.0, zero external runtime dependencies.
"""
from __future__ import annotations

import math
from collections import deque
from pathlib import Path
from typing import Any, Mapping, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F


def box_iou_and_giou(pred: torch.Tensor, target: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute elementwise IoU and Generalized IoU for ``[..., 4]`` boxes in ``[top, left, bottom, right]`` order."""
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


def clamp_valid_box(box: torch.Tensor, min_span: float = 0.005) -> torch.Tensor:
    """Enforce ordered, clamped normalized ``[top, left, bottom, right]`` coordinates in ``[0, 1]``."""
    t_raw, l_raw, b_raw, r_raw = box.unbind(-1)
    top = torch.minimum(t_raw, b_raw).clamp(0.0, 1.0 - min_span)
    bot = torch.maximum(t_raw, b_raw).clamp(min_span, 1.0)
    bot = torch.maximum(bot, top + min_span).clamp(max=1.0)
    top = torch.minimum(top, bot - min_span).clamp(min=0.0)

    left = torch.minimum(l_raw, r_raw).clamp(0.0, 1.0 - min_span)
    right = torch.maximum(l_raw, r_raw).clamp(min_span, 1.0)
    right = torch.maximum(right, left + min_span).clamp(max=1.0)
    left = torch.minimum(left, right - min_span).clamp(min=0.0)
    return torch.stack([top, left, bot, right], dim=-1)


def lower_median(x: torch.Tensor) -> torch.Tensor:
    """Exact PyTorch lower median ``sorted[(n - 1) // 2]`` pinned for Rust Candle parity (Pin 4)."""
    flat = x.reshape(-1)
    n = int(flat.numel())
    if n == 0:
        return flat.new_tensor(0.0)
    vals, _ = torch.sort(flat)
    return vals[(n - 1) // 2]


def _normalize_ref_entries(
    ref_vis_patches: torch.Tensor | Sequence[torch.Tensor | tuple[torch.Tensor, int, int]],
) -> list[tuple[torch.Tensor, int, int]]:
    """Normalize reference visual patch inputs to a list of ``(patches [N_r, D], hr, wr)`` tuples."""
    if isinstance(ref_vis_patches, torch.Tensor):
        if ref_vis_patches.ndim == 3:
            hr, wr, d = ref_vis_patches.shape
            return [(ref_vis_patches.reshape(hr * wr, d), int(hr), int(wr))]
        n_r = int(ref_vis_patches.shape[0])
        side = max(1, int(round(math.sqrt(n_r))))
        hr = side
        wr = max(1, (n_r + hr - 1) // hr)
        return [(ref_vis_patches, hr, wr)]

    out: list[tuple[torch.Tensor, int, int]] = []
    for item in ref_vis_patches:
        if isinstance(item, tuple) and len(item) == 3:
            p, hr, wr = item
            hr_i, wr_i = max(1, int(hr)), max(1, int(wr))
            out.append((p[: hr_i * wr_i], hr_i, wr_i))
        elif isinstance(item, torch.Tensor):
            if item.ndim == 3:
                hr, wr, d = item.shape
                out.append((item.reshape(hr * wr, d), int(hr), int(wr)))
            else:
                n_r = int(item.shape[0])
                side = max(1, int(round(math.sqrt(n_r))))
                hr = side
                wr = max(1, (n_r + hr - 1) // hr)
                out.append((item, hr, wr))
        else:
            raise TypeError(f"Unsupported reference patch entry: {type(item)!r}")
    return out


def compute_spec_similarity_map(
    vis_scene: torch.Tensor,
    hp: int,
    wp: int,
    ref_vis_patches: torch.Tensor | Sequence[torch.Tensor | tuple[torch.Tensor, int, int]],
    *,
    topk: int = 3,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact Step C of `SPATIAL_BOX_V25_SERVING_SPEC.md` in FP32.

    Returns:
      - ``sim_map_2d``: ``[4, hp, wp]`` = ``[sim_max, sim_top3, sim_mean, sim_z]``
      - ``sim_stats``: ``[4]`` = ``[max(sim_max), max(sim_top3), max(sim_z), max(sim_max) - lower_median(sim_max)]``
    """
    dev = vis_scene.device
    hp_i, wp_i = max(1, int(hp)), max(1, int(wp))
    scene_flat = vis_scene[: hp_i * wp_i].float()
    if scene_flat.shape[0] < hp_i * wp_i:
        scene_flat = torch.cat(
            [scene_flat, scene_flat.new_zeros((hp_i * wp_i - scene_flat.shape[0], scene_flat.shape[-1]))], dim=0
        )

    refs = _normalize_ref_entries(ref_vis_patches)
    if not refs:
        raise ValueError("ref_vis_patches must contain at least one reference image.")
    ref_all = torch.cat([rp.to(device=dev, dtype=torch.float32) for rp, _, _ in refs], dim=0)

    vs = F.normalize(scene_flat, dim=-1, eps=1e-6)
    vr = F.normalize(ref_all, dim=-1, eps=1e-6)
    sim = vs @ vr.T  # [hp*wp, N_ref]

    k = max(1, min(int(topk), int(vr.shape[0])))
    sim_max = sim.amax(dim=-1)
    sim_top3 = sim.topk(k, dim=-1).values.mean(dim=-1)
    sim_mean = sim.mean(dim=-1)
    sim_z = (sim_max - sim_max.mean()) / sim_max.std(unbiased=False).clamp(min=1e-4)

    sim_map_2d = torch.stack([sim_max, sim_top3, sim_mean, sim_z], dim=0).reshape(4, hp_i, wp_i)
    peak_max = sim_max.amax()
    sim_stats = torch.stack(
        [
            peak_max,
            sim_top3.amax(),
            sim_z.amax(),
            peak_max - lower_median(sim_max),
        ],
        dim=0,
    )
    return sim_map_2d, sim_stats


def _exemplar_interior_weights(hr: int, wr: int, device: torch.device, sigma: float = 0.35) -> torch.Tensor:
    ys = (torch.arange(hr, device=device, dtype=torch.float32) + 0.5) / float(max(1, hr))
    xs = (torch.arange(wr, device=device, dtype=torch.float32) + 0.5) / float(max(1, wr))
    yy, xx = torch.meshgrid(ys, xs, indexing="ij")
    dist2 = (yy - 0.5) ** 2 + (xx - 0.5) ** 2
    return torch.exp(-0.5 * dist2 / max(sigma * sigma, 1e-4)).reshape(-1)


def _exemplar_interior_mask(hr: int, wr: int, device: torch.device) -> torch.Tensor:
    if hr < 4 or wr < 4:
        return torch.ones(hr * wr, device=device, dtype=torch.bool)
    mask = torch.zeros((hr, wr), device=device, dtype=torch.bool)
    by = max(1, hr // 6)
    bx = max(1, wr // 6)
    if hr - 2 * by >= 2 and wr - 2 * bx >= 2:
        mask[by : hr - by, bx : wr - bx] = True
    else:
        mask[1 : hr - 1, 1 : wr - 1] = True
    return mask.reshape(-1)


def _pool_sim_channels(sim_mat: torch.Tensor, hp: int, wp: int, topk: int = 3) -> torch.Tensor:
    n_r = int(sim_mat.shape[-1])
    k = max(1, min(int(topk), n_r))
    max_s = sim_mat.amax(dim=-1)
    top_s = sim_mat.topk(k, dim=-1).values.mean(dim=-1)
    mean_s = sim_mat.mean(dim=-1)
    med = lower_median(max_s)
    std = max_s.std(unbiased=False).clamp(min=1e-4)
    z_s = ((max_s - med) / std).clamp(-6.0, 10.0)
    return torch.stack(
        [max_s.view(hp, wp), top_s.view(hp, wp), mean_s.view(hp, wp), z_s.view(hp, wp)],
        dim=0,
    )


def compute_cross_image_similarity_maps(
    vis_scene: torch.Tensor,
    hp: int,
    wp: int,
    ref_vis_patches: torch.Tensor | Sequence[torch.Tensor | tuple[torch.Tensor, int, int]],
    *,
    topk: int = 3,
    center_sigma: float = 0.35,
) -> dict[str, Any]:
    """Compute dense cross-image patch cosine similarity maps between scene and reference exemplar(s)."""
    dev = vis_scene.device
    hp_i, wp_i = max(1, int(hp)), max(1, int(wp))
    scene_flat = vis_scene[: hp_i * wp_i].float()
    if scene_flat.shape[0] < hp_i * wp_i:
        pad = scene_flat.new_zeros((hp_i * wp_i - scene_flat.shape[0], scene_flat.shape[-1]))
        scene_flat = torch.cat([scene_flat, pad], dim=0)

    refs = _normalize_ref_entries(ref_vis_patches)
    if not refs:
        raise ValueError("ref_vis_patches must contain at least one reference image.")

    ref_parts: list[torch.Tensor] = []
    int_masks: list[torch.Tensor] = []
    cw_parts: list[torch.Tensor] = []
    for rp, hr, wr in refs:
        rp_f = rp.to(device=dev, dtype=torch.float32)
        n_tok = int(rp_f.shape[0])
        ref_parts.append(rp_f)
        if hr * wr == n_tok:
            int_masks.append(_exemplar_interior_mask(hr, wr, dev))
            cw_parts.append(_exemplar_interior_weights(hr, wr, dev, sigma=center_sigma))
        else:
            int_masks.append(torch.ones(n_tok, device=dev, dtype=torch.bool))
            cw_parts.append(torch.ones(n_tok, device=dev, dtype=torch.float32))

    ref_all = torch.cat(ref_parts, dim=0)
    int_mask = torch.cat(int_masks, dim=0)
    center_w = torch.cat(cw_parts, dim=0)

    s_norm = F.normalize(scene_flat, dim=-1, eps=1e-6)
    r_norm = F.normalize(ref_all, dim=-1, eps=1e-6)
    sim_mat = s_norm @ r_norm.T

    sim_channels = _pool_sim_channels(sim_mat, hp_i, wp_i, topk=topk)
    sim_int = sim_mat[:, int_mask] if bool(int_mask.any().item()) else sim_mat
    center_sim_channels = _pool_sim_channels(sim_int, hp_i, wp_i, topk=topk)

    border_mask = ~int_mask
    int_top = center_sim_channels[1]
    if bool(border_mask.any().item()):
        sim_border = sim_mat[:, border_mask]
        kb = max(1, min(topk, int(sim_border.shape[-1])))
        border_top = sim_border.topk(kb, dim=-1).values.mean(dim=-1).view(hp_i, wp_i)
        bg_sup = int_top - 0.55 * border_top
    else:
        bg_sup = int_top

    w_norm = center_w / center_w.sum().clamp(min=1e-6)
    ref_vec = F.normalize((r_norm * w_norm.unsqueeze(-1)).sum(dim=0, keepdim=True), dim=-1, eps=1e-6)
    pooled_cos = (s_norm @ ref_vec.T).squeeze(-1).view(hp_i, wp_i)

    int_flat = int_top.reshape(-1)
    peak_sim = float(int_flat.max().item())
    med_sim = float(lower_median(int_flat).item())
    std_sim = float(int_flat.std(unbiased=False).clamp(min=1e-4).item())
    peak_z = (peak_sim - med_sim) / std_sim
    bg_flat = bg_sup.reshape(-1)
    bg_peak = float(bg_flat.max().item())
    bg_med = float(lower_median(bg_flat).item())
    bg_std = float(bg_flat.std(unbiased=False).clamp(min=1e-4).item())
    bg_z = (bg_peak - bg_med) / bg_std

    spec_map_2d, spec_stats = compute_spec_similarity_map(scene_flat, hp_i, wp_i, refs, topk=topk)

    return {
        "sim_channels": sim_channels,
        "center_sim_channels": center_sim_channels,
        "spec_sim_map_2d": spec_map_2d,
        "spec_sim_stats": spec_stats,
        "bg_suppressed_map": bg_sup,
        "pooled_cos_map": pooled_cos,
        "sim_matrix": sim_mat,
        "stats": {
            "peak_sim": peak_sim,
            "median_sim": med_sim,
            "peak_z": peak_z,
            "bg_peak": bg_peak,
            "bg_z": bg_z,
            "pooled_cos_peak": float(pooled_cos.max().item()),
        },
    }


def extract_box_from_similarity_map(
    sim_map: torch.Tensor,
    *,
    z_map: torch.Tensor | None = None,
    peak_frac: float = 0.50,
    min_rel_z: float = 1.2,
    conf_sim_mid: float = 0.45,
    conf_z_mid: float = 3.0,
    pad_patches: float = 0.35,
) -> dict[str, Any]:
    """Extract normalized ``[top, left, bottom, right]`` box and absent-target confidence from a 2D similarity map."""
    hm = sim_map.detach().float()
    if hm.ndim != 2:
        raise ValueError(f"Expected 2D sim_map [hp, wp], got shape {tuple(hm.shape)}")
    hp, wp = int(hm.shape[0]), int(hm.shape[1])

    flat = hm.reshape(-1)
    peak_idx = int(flat.argmax().item())
    py, px = divmod(peak_idx, wp)
    peak_val = float(flat[peak_idx].item())
    med_val = float(lower_median(flat).item())
    std_val = float(flat.std(unbiased=False).clamp(min=1e-4).item())
    if z_map is not None:
        z_hm = z_map.detach().float()
        peak_z = float(z_hm[py, px].item())
    else:
        z_hm = (hm - med_val) / std_val
        peak_z = (peak_val - med_val) / std_val

    thr_val = med_val + peak_frac * max(peak_val - med_val, 1e-4)
    fg = ((hm >= thr_val) & (z_hm >= min_rel_z)).cpu().numpy()
    fg[py, px] = True

    visited = set()
    queue: deque[tuple[int, int]] = deque([(py, px)])
    visited.add((py, px))
    comp: list[tuple[int, int]] = []
    max_comp_cells = max(4, int(0.28 * hp * wp))
    while queue and len(comp) < max_comp_cells:
        cy, cx = queue.popleft()
        comp.append((cy, cx))
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                if dy == 0 and dx == 0:
                    continue
                ny, nx = cy + dy, cx + dx
                if 0 <= ny < hp and 0 <= nx < wp and (ny, nx) not in visited and bool(fg[ny, nx]):
                    visited.add((ny, nx))
                    queue.append((ny, nx))

    ys = [p[0] for p in comp]
    xs = [p[1] for p in comp]
    y0 = max(0.0, (min(ys) - pad_patches) / float(hp))
    x0 = max(0.0, (min(xs) - pad_patches) / float(wp))
    y1 = min(1.0, (max(ys) + 1.0 + pad_patches) / float(hp))
    x1 = min(1.0, (max(xs) + 1.0 + pad_patches) / float(wp))

    box_t = clamp_valid_box(torch.tensor([y0, x0, y1, x1], dtype=torch.float32))

    comp_mask = torch.zeros((hp, wp), dtype=torch.bool, device=hm.device)
    for cy, cx in comp:
        comp_mask[cy, cx] = True
    dilated = F.max_pool2d(comp_mask.float()[None, None], kernel_size=3, stride=1, padding=1)[0, 0] > 0.5
    outside = hm[~dilated]
    second_peak = float(outside.max().item()) if outside.numel() > 0 else med_val
    peak_margin = peak_val - second_peak

    c_sim = 1.0 / (1.0 + math.exp(-10.0 * (peak_val - conf_sim_mid)))
    c_z = 1.0 / (1.0 + math.exp(-1.1 * (peak_z - conf_z_mid)))
    c_margin = 1.0 / (1.0 + math.exp(-14.0 * (peak_margin - 0.03)))
    confidence = float(max(0.0, min(1.0, (c_sim ** 0.45) * (c_z ** 0.35) * (c_margin ** 0.20))))

    return {
        "box": box_t.tolist(),
        "confidence": round(confidence, 4),
        "peak_sim": round(peak_val, 4),
        "peak_z": round(peak_z, 4),
        "peak_margin": round(peak_margin, 4),
        "component_cells": len(comp),
    }


def compute_zoom_crop_window(
    coarse_box: Sequence[float],
    img_w: int,
    img_h: int,
    *,
    scale: float = 2.5,
    min_crop_frac: float = 0.35,
    max_crop_frac: float = 0.65,
) -> tuple[int, int, int, int]:
    """Compute a pixel crop window ``(x0, y0, x1, y1)`` centered on a coarse normalized box."""
    t, l, b, r = [float(v) for v in coarse_box]
    cy = 0.5 * (t + b)
    cx = 0.5 * (l + r)
    bh = max(0.02, b - t)
    bw = max(0.02, r - l)

    win_h = max(min_crop_frac, min(max_crop_frac, bh * scale))
    win_w = max(min_crop_frac, min(max_crop_frac, bw * scale))

    ny0 = max(0.0, min(1.0 - win_h, cy - 0.5 * win_h))
    nx0 = max(0.0, min(1.0 - win_w, cx - 0.5 * win_w))
    ny1 = min(1.0, ny0 + win_h)
    nx1 = min(1.0, nx0 + win_w)

    x0 = max(0, min(img_w - 2, int(round(nx0 * img_w))))
    y0 = max(0, min(img_h - 2, int(round(ny0 * img_h))))
    x1 = max(x0 + 2, min(img_w, int(round(nx1 * img_w))))
    y1 = max(y0 + 2, min(img_h, int(round(ny1 * img_h))))
    return (x0, y0, x1, y1)


def map_crop_box_to_full(
    crop_box: Sequence[float],
    crop_window_px: tuple[int, int, int, int],
    img_w: int,
    img_h: int,
) -> list[float]:
    """Map normalized ``[top, left, bottom, right]`` box inside a pixel crop back to full-image normalized coords."""
    x0, y0, x1, y1 = crop_window_px
    cw = max(1, x1 - x0)
    ch = max(1, y1 - y0)
    ct, cl, cb, cr = [float(v) for v in crop_box]

    ft = (y0 + ct * ch) / float(max(1, img_h))
    fl = (x0 + cl * cw) / float(max(1, img_w))
    fb = (y0 + cb * ch) / float(max(1, img_h))
    fr = (x0 + cr * cw) / float(max(1, img_w))
    return clamp_valid_box(torch.tensor([ft, fl, fb, fr], dtype=torch.float32)).tolist()


class CrossRefResidualModule(nn.Module):
    """Exact Candle<->PyTorch `box_head.cross_ref.*` residual adapter from `SPATIAL_BOX_V25_SERVING_SPEC.md`.

    Parameter keys (when mounted as `box_head.cross_ref`):
      - `box_head.cross_ref.sim_proj.0.{weight,bias}`  ([D, 4, 3, 3], [D])
      - `box_head.cross_ref.sim_proj.1.{weight,bias}`  GroupNorm(8, D, eps=1e-5)
      - `box_head.cross_ref.sim_proj.3.{weight,bias}`  ([D, D, 1, 1], [D], zero-init)
      - `box_head.cross_ref.align_w`                   ([4], zero-init)
      - `box_head.cross_ref.align_b`                   ([], zero-init)
      - `box_head.cross_ref.conf_delta.0.{weight,bias}` ([D, 4], [D])
      - `box_head.cross_ref.conf_delta.2.{weight,bias}` ([1, D], [1], zero-init)
    """

    def __init__(self, hidden_dim: int = 320, num_groups: int = 8) -> None:
        super().__init__()
        self.hidden_dim = int(hidden_dim)
        g = min(int(num_groups), self.hidden_dim)
        while self.hidden_dim % g != 0 and g > 1:
            g -= 1
        self.sim_proj = nn.Sequential(
            nn.Conv2d(4, self.hidden_dim, kernel_size=3, padding=1),
            nn.GroupNorm(g, self.hidden_dim, eps=1e-5),
            nn.GELU(),  # exact gelu_erf matching box_head.rs (Pin 2)
            nn.Conv2d(self.hidden_dim, self.hidden_dim, kernel_size=1),
        )
        nn.init.zeros_(self.sim_proj[3].weight)
        nn.init.zeros_(self.sim_proj[3].bias)

        self.align_w = nn.Parameter(torch.zeros(4, dtype=torch.float32))
        self.align_b = nn.Parameter(torch.tensor(0.0, dtype=torch.float32))

        self.conf_delta = nn.Sequential(
            nn.Linear(4, self.hidden_dim),
            nn.GELU(),  # exact gelu_erf matching box_head.rs (Pin 2)
            nn.Linear(self.hidden_dim, 1),
        )
        nn.init.zeros_(self.conf_delta[2].weight)
        nn.init.zeros_(self.conf_delta[2].bias)

    def project_sim_to_vis(self, sim_map_2d: torch.Tensor) -> torch.Tensor:
        """Project ``[4, hp, wp]`` -> ``[hp * wp, hidden_dim]``."""
        return self.sim_proj(sim_map_2d.unsqueeze(0)).squeeze(0).flatten(1).transpose(0, 1)

    def align_residual(self, sim_map_2d: torch.Tensor) -> torch.Tensor:
        """Compute ``[hp, wp]`` additive residual for ``align_logits``."""
        return (sim_map_2d * self.align_w[:, None, None]).sum(dim=0) + self.align_b

    def conf_residual(self, sim_stats: torch.Tensor) -> torch.Tensor:
        """Compute scalar additive logit adjustment for ``conf_logit``."""
        return self.conf_delta(sim_stats).squeeze(-1)

    def export_safetensors_dict(self, prefix: str = "box_head.cross_ref.") -> dict[str, torch.Tensor]:
        """Return exact FP32 safetensors state dict matching `SPATIAL_BOX_V25_SERVING_SPEC.md`."""
        return {f"{prefix}{k}": v.detach().cpu().float().contiguous() for k, v in self.state_dict().items()}


class _SepConv2dBlock(nn.Module):
    """Lightweight depthwise-separable 3x3 spatial conv residual block with GroupNorm."""

    def __init__(self, dim: int, dilation: int = 1) -> None:
        super().__init__()
        self.dw = nn.Conv2d(dim, dim, kernel_size=3, padding=dilation, dilation=dilation, groups=dim)
        self.gn = nn.GroupNorm(8, dim)
        self.pw1 = nn.Conv2d(dim, dim * 2, kernel_size=1)
        self.pw2 = nn.Conv2d(dim * 2, dim, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.dw(x)
        h = self.gn(h)
        h = self.pw2(F.gelu(self.pw1(h)))
        return x + h


class _MultiScaleSimEncoder(nn.Module):
    """Multi-scale 2D convolutional encoder for dense cross-image similarity channels."""

    def __init__(self, in_ch: int, hidden_dim: int) -> None:
        super().__init__()
        branch_dim = hidden_dim // 4
        rem = hidden_dim - branch_dim * 3
        self.b1 = nn.Conv2d(in_ch, branch_dim, kernel_size=1)
        self.b3 = nn.Conv2d(in_ch, branch_dim, kernel_size=3, padding=1)
        self.b5 = nn.Conv2d(in_ch, branch_dim, kernel_size=3, padding=2, dilation=2)
        self.b_coarse = nn.Conv2d(in_ch, rem, kernel_size=3, padding=1)
        self.gn = nn.GroupNorm(8, hidden_dim)
        self.fuse = nn.Sequential(
            nn.Conv2d(hidden_dim, hidden_dim, kernel_size=1),
            nn.GELU(),
            nn.Conv2d(hidden_dim, hidden_dim, kernel_size=1),
        )

    def forward(self, sim_4d: torch.Tensor) -> torch.Tensor:
        _, _, hp, wp = sim_4d.shape
        c1 = self.b1(sim_4d)
        c3 = self.b3(sim_4d)
        c5 = self.b5(sim_4d)
        if hp >= 4 and wp >= 4:
            pooled = F.avg_pool2d(sim_4d, kernel_size=2, stride=2, ceil_mode=True)
            cc = F.interpolate(self.b_coarse(pooled), size=(hp, wp), mode="bilinear", align_corners=False)
        else:
            cc = self.b_coarse(sim_4d)
        h = F.gelu(self.gn(torch.cat([c1, c3, c5, cc], dim=1)))
        return h + self.fuse(h)


class CrossImageBoxAdapter(nn.Module):
    """Higher-capacity Cross-Image Box Adapter with learned metric + exemplar-conditioned cross-attention."""

    def __init__(
        self,
        vis_dim: int = 768,
        text_dim: int = 768,
        hidden_dim: int = 256,
        num_heads: int = 8,
    ) -> None:
        super().__init__()
        self.vis_dim = int(vis_dim)
        self.text_dim = int(text_dim)
        self.hidden_dim = int(hidden_dim)
        self.num_heads = int(num_heads)

        self.sim_metric = nn.Sequential(
            nn.LayerNorm(vis_dim),
            nn.Linear(vis_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.sim_metric_skip = nn.Linear(vis_dim, hidden_dim, bias=False)

        self.sim_in_ch = 14
        self.sim_encoder = _MultiScaleSimEncoder(self.sim_in_ch, hidden_dim)

        self.vis_proj = nn.Sequential(nn.LayerNorm(vis_dim), nn.Linear(vis_dim, hidden_dim))
        self.vis_raw_proj = nn.Linear(vis_dim, hidden_dim, bias=False)
        self.mag_proj = nn.Linear(1, hidden_dim)
        self.ctx_proj = nn.Sequential(nn.LayerNorm(text_dim), nn.Linear(text_dim, hidden_dim))
        self.coord_proj = nn.Sequential(nn.Linear(4, hidden_dim), nn.GELU(), nn.Linear(hidden_dim, hidden_dim))

        self.ref_vis_proj = nn.Sequential(nn.LayerNorm(vis_dim), nn.Linear(vis_dim, hidden_dim))
        self.ref_vis_raw_proj = nn.Linear(vis_dim, hidden_dim, bias=False)
        self.ref_coord_proj = nn.Sequential(nn.Linear(5, hidden_dim), nn.GELU(), nn.Linear(hidden_dim, hidden_dim))
        self.q_proj = nn.Sequential(nn.LayerNorm(text_dim), nn.Linear(text_dim, hidden_dim))

        self.s2r_norm1 = nn.LayerNorm(hidden_dim)
        self.s2r_xattn1 = nn.MultiheadAttention(hidden_dim, num_heads, batch_first=True)
        self.cmp_fuse1 = nn.Sequential(
            nn.LayerNorm(hidden_dim * 3),
            nn.Linear(hidden_dim * 3, hidden_dim * 2),
            nn.GELU(),
            nn.Linear(hidden_dim * 2, hidden_dim),
        )

        self.s_snorm1 = nn.LayerNorm(hidden_dim)
        self.s_sattn1 = nn.MultiheadAttention(hidden_dim, num_heads, batch_first=True)
        self.s_sffn1 = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim * 2),
            nn.GELU(),
            nn.Linear(hidden_dim * 2, hidden_dim),
        )

        self.s2r_norm2 = nn.LayerNorm(hidden_dim)
        self.s2r_xattn2 = nn.MultiheadAttention(hidden_dim, num_heads, batch_first=True)
        self.cmp_fuse2 = nn.Sequential(
            nn.LayerNorm(hidden_dim * 3),
            nn.Linear(hidden_dim * 3, hidden_dim * 2),
            nn.GELU(),
            nn.Linear(hidden_dim * 2, hidden_dim),
        )

        self.s_snorm2 = nn.LayerNorm(hidden_dim)
        self.s_sattn2 = nn.MultiheadAttention(hidden_dim, num_heads, batch_first=True)
        self.s_sffn2 = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim * 2),
            nn.GELU(),
            nn.Linear(hidden_dim * 2, hidden_dim),
        )

        self.ref_film = nn.Linear(hidden_dim, hidden_dim * 2)
        self.conv1 = _SepConv2dBlock(hidden_dim, dilation=1)
        self.conv2 = _SepConv2dBlock(hidden_dim, dilation=2)

        self.align_conv = nn.Conv2d(self.sim_in_ch, 1, kernel_size=1)
        nn.init.zeros_(self.align_conv.bias)

        self.mask_head = nn.Sequential(
            nn.Conv2d(hidden_dim + self.sim_in_ch + 1, hidden_dim // 2, kernel_size=3, padding=1),
            nn.GroupNorm(8, hidden_dim // 2),
            nn.GELU(),
            nn.Conv2d(hidden_dim // 2, 1, kernel_size=1),
        )

        edge_in = hidden_dim * 3 + 4
        self.y_head = nn.Sequential(
            nn.LayerNorm(edge_in),
            nn.Linear(edge_in, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 4),
        )
        self.x_head = nn.Sequential(
            nn.LayerNorm(edge_in),
            nn.Linear(edge_in, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 4),
        )

        self.conf_stats_dim = 18
        self.conf_head = nn.Sequential(
            nn.LayerNorm(hidden_dim * 4 + self.conf_stats_dim),
            nn.Linear(hidden_dim * 4 + self.conf_stats_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Linear(hidden_dim // 2, 1),
        )

    def _encode_metric(self, x: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.sim_metric(x) + self.sim_metric_skip(x * 0.05), dim=-1, eps=1e-6)

    def forward_cross_image(
        self,
        vis_patches: torch.Tensor,
        hp: int,
        wp: int,
        ctx_vis: torch.Tensor,
        hg: int,
        wg: int,
        q_tokens: torch.Tensor,
        ref_vis_patches: torch.Tensor | Sequence[torch.Tensor | tuple[torch.Tensor, int, int]],
        *,
        q_raw_tokens: torch.Tensor | None = None,
        ref_ctx_vis: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        del q_raw_tokens, ref_ctx_vis
        dev = vis_patches.device
        hp_i, wp_i = max(1, int(hp)), max(1, int(wp))
        hg_i, wg_i = max(1, int(hg)), max(1, int(wg))

        vp = vis_patches[: hp_i * wp_i].float()
        if vp.shape[0] < hp_i * wp_i:
            vp = torch.cat([vp, vp.new_zeros((hp_i * wp_i - vp.shape[0], vp.shape[-1]))], dim=0)
        cv = ctx_vis[: hg_i * wg_i].float()
        if cv.shape[0] < hg_i * wg_i:
            cv = torch.cat([cv, cv.new_zeros((hg_i * wg_i - cv.shape[0], cv.shape[-1]))], dim=0)
        qt = q_tokens.float()

        refs = _normalize_ref_entries(ref_vis_patches)
        if not refs:
            raise ValueError("ref_vis_patches must be non-empty for forward_cross_image.")

        sim_bundle = compute_cross_image_similarity_maps(vp, hp_i, wp_i, refs, topk=3)
        raw_sim_ch = sim_bundle["sim_channels"]
        ctr_sim_ch = sim_bundle["center_sim_channels"]
        bg_sup_map = sim_bundle["bg_suppressed_map"]
        pooled_cos_map = sim_bundle["pooled_cos_map"]

        ref_vp_list: list[torch.Tensor] = []
        ref_coord_list: list[torch.Tensor] = []
        ref_cw_list: list[torch.Tensor] = []
        ref_int_list: list[torch.Tensor] = []
        for rp, hr, wr in refs:
            rp_f = rp.to(device=dev, dtype=torch.float32)
            n_tok = int(rp_f.shape[0])
            ref_vp_list.append(rp_f)
            if hr * wr == n_tok:
                rys = (torch.arange(hr, device=dev, dtype=torch.float32) + 0.5) / float(hr)
                rxs = (torch.arange(wr, device=dev, dtype=torch.float32) + 0.5) / float(wr)
                ryy, rxx = torch.meshgrid(rys, rxs, indexing="ij")
                cw = _exemplar_interior_weights(hr, wr, dev)
                rc = torch.stack(
                    [ryy.reshape(-1), rxx.reshape(-1), ryy.reshape(-1) - 0.5, rxx.reshape(-1) - 0.5, cw], dim=-1
                )
                im = _exemplar_interior_mask(hr, wr, dev)
            else:
                cw = torch.ones(n_tok, device=dev, dtype=torch.float32)
                rc = torch.zeros((n_tok, 5), device=dev, dtype=torch.float32)
                rc[:, 4] = 1.0
                im = torch.ones(n_tok, device=dev, dtype=torch.bool)
            ref_coord_list.append(rc)
            ref_cw_list.append(cw)
            ref_int_list.append(im)

        ref_vp = torch.cat(ref_vp_list, dim=0)
        ref_coords = torch.cat(ref_coord_list, dim=0)
        ref_cw = torch.cat(ref_cw_list, dim=0)
        ref_int = torch.cat(ref_int_list, dim=0)

        s_met = self._encode_metric(vp)
        r_met = self._encode_metric(ref_vp)
        r_met_int = r_met[ref_int] if bool(ref_int.any().item()) else r_met
        l_sim_mat = s_met @ r_met_int.T
        l_sim_ch = _pool_sim_channels(l_sim_mat, hp_i, wp_i, topk=3)

        all_sim = torch.cat(
            [raw_sim_ch, ctr_sim_ch, l_sim_ch, bg_sup_map.unsqueeze(0), pooled_cos_map.unsqueeze(0)],
            dim=0,
        )
        sim_2d = self.sim_encoder(all_sim.unsqueeze(0)).squeeze(0)
        sim_seq = sim_2d.permute(1, 2, 0).reshape(hp_i * wp_i, self.hidden_dim)

        log_mag = torch.log1p(vp.norm(dim=-1, keepdim=True))
        log_mag = (log_mag - log_mag.mean(dim=0, keepdim=True)) / log_mag.std(dim=0, keepdim=True).clamp(min=1e-4)

        cv_2d = self.ctx_proj(cv).view(hg_i, wg_i, self.hidden_dim).permute(2, 0, 1).unsqueeze(0)
        cv_up = (
            F.interpolate(cv_2d, size=(hp_i, wp_i), mode="bilinear", align_corners=False)
            .squeeze(0)
            .permute(1, 2, 0)
            .reshape(hp_i * wp_i, self.hidden_dim)
        )

        ys = (torch.arange(hp_i, device=dev, dtype=torch.float32) + 0.5) / float(hp_i)
        xs = (torch.arange(wp_i, device=dev, dtype=torch.float32) + 0.5) / float(wp_i)
        yy, xx = torch.meshgrid(ys, xs, indexing="ij")
        coords = torch.stack([yy, xx, yy - 0.5, xx - 0.5], dim=-1).reshape(hp_i * wp_i, 4)

        f_scene = (
            self.vis_proj(vp)
            + self.vis_raw_proj(vp * 0.04)
            + self.mag_proj(log_mag)
            + cv_up
            + self.coord_proj(coords)
            + sim_seq
        )

        f_ref = self.ref_vis_proj(ref_vp) + self.ref_vis_raw_proj(ref_vp * 0.04) + self.ref_coord_proj(ref_coords)
        ref_w_norm = ref_cw / ref_cw.sum().clamp(min=1e-6)
        ref_pool = (f_ref * ref_w_norm.unsqueeze(-1)).sum(dim=0, keepdim=True)

        qf = self.q_proj(qt)
        ref_kv1 = f_ref.unsqueeze(0)
        ref_kv2 = torch.cat([f_ref, qf], dim=0).unsqueeze(0)

        f_seq = f_scene.unsqueeze(0)
        q1 = self.s2r_norm1(f_seq)
        m1, _ = self.s2r_xattn1(q1, ref_kv1, ref_kv1, need_weights=False)
        f_seq = f_seq + self.cmp_fuse1(torch.cat([m1, (q1 - m1).abs(), q1 * m1], dim=-1))

        s1_in = self.s_snorm1(f_seq)
        sa1, _ = self.s_sattn1(s1_in, s1_in, s1_in, need_weights=False)
        f_seq = f_seq + sa1
        f_seq = f_seq + self.s_sffn1(f_seq)

        q2 = self.s2r_norm2(f_seq)
        m2, _ = self.s2r_xattn2(q2, ref_kv2, ref_kv2, need_weights=False)
        f_seq = f_seq + self.cmp_fuse2(torch.cat([m2, (q2 - m2).abs(), q2 * m2], dim=-1))

        s2_in = self.s_snorm2(f_seq)
        sa2, _ = self.s_sattn2(s2_in, s2_in, s2_in, need_weights=False)
        f_seq = f_seq + sa2
        f_seq = f_seq + self.s_sffn2(f_seq)

        gamma, beta = self.ref_film(ref_pool).chunk(2, dim=-1)
        f_seq = f_seq * (1.0 + 0.2 * torch.tanh(gamma).unsqueeze(1)) + 0.2 * beta.unsqueeze(1)
        f_2d = f_seq.squeeze(0).view(hp_i, wp_i, self.hidden_dim).permute(2, 0, 1).unsqueeze(0)
        f_2d = self.conv2(self.conv1(f_2d)).squeeze(0)

        align_logits = self.align_conv(all_sim.unsqueeze(0)).squeeze(0).squeeze(0) + l_sim_ch[3]
        mask_in = torch.cat([f_2d, all_sim, align_logits.unsqueeze(0)], dim=0).unsqueeze(0)
        mask_logits = self.mask_head(mask_in).squeeze(0).squeeze(0)
        mask_prob = torch.sigmoid(mask_logits)
        f_masked = f_2d * mask_prob.unsqueeze(0)

        sim_guide = ctr_sim_ch[1]
        y_feat = torch.cat(
            [
                f_2d.mean(dim=2),
                f_2d.amax(dim=2),
                f_masked.mean(dim=2),
                mask_prob.mean(dim=1).unsqueeze(0),
                mask_prob.amax(dim=1).unsqueeze(0),
                sim_guide.amax(dim=1).unsqueeze(0),
                l_sim_ch[0].amax(dim=1).unsqueeze(0),
            ],
            dim=0,
        ).transpose(0, 1)
        x_feat = torch.cat(
            [
                f_2d.mean(dim=1),
                f_2d.amax(dim=1),
                f_masked.mean(dim=1),
                mask_prob.mean(dim=0).unsqueeze(0),
                mask_prob.amax(dim=0).unsqueeze(0),
                sim_guide.amax(dim=0).unsqueeze(0),
                l_sim_ch[0].amax(dim=0).unsqueeze(0),
            ],
            dim=0,
        ).transpose(0, 1)

        y_out = self.y_head(y_feat)
        x_out = self.x_head(x_feat)

        y_top_logits, y_bot_logits = y_out[:, 0], y_out[:, 1]
        x_left_logits, x_right_logits = x_out[:, 0], x_out[:, 1]

        p_top = F.softmax(y_top_logits, dim=0)
        p_bot = F.softmax(y_bot_logits, dim=0)
        p_left = F.softmax(x_left_logits, dim=0)
        p_right = F.softmax(x_right_logits, dim=0)

        dy = 0.5 / float(hp_i)
        dx = 0.5 / float(wp_i)
        top_raw = (p_top * (ys + dy * torch.tanh(y_out[:, 2]))).sum()
        bot_raw = (p_bot * (ys + dy * torch.tanh(y_out[:, 3]))).sum()
        left_raw = (p_left * (xs + dx * torch.tanh(x_out[:, 2]))).sum()
        right_raw = (p_right * (xs + dx * torch.tanh(x_out[:, 3]))).sum()

        raw_pair = torch.stack([top_raw, left_raw, bot_raw, right_raw], dim=0)
        box = clamp_valid_box(raw_pair)
        top, left, bottom, right = box.unbind(0)

        in_y = torch.sigmoid((ys - top) * (hp_i * 2.5)) * torch.sigmoid((bottom - ys) * (hp_i * 2.5))
        in_x = torch.sigmoid((xs - left) * (wp_i * 2.5)) * torch.sigmoid((right - xs) * (wp_i * 2.5))
        box_soft = in_y[:, None] * in_x[None, :]
        box_w = box_soft / box_soft.sum().clamp(min=1e-6)
        out_mask = (1.0 - box_soft).clamp(0.0, 1.0)
        out_w = out_mask / out_mask.sum().clamp(min=1e-6)

        region_feat = (f_2d * box_w.unsqueeze(0)).sum(dim=(1, 2))
        ref_vec_h = ref_pool.squeeze(0)

        box_w_flat = box_w.reshape(-1)
        vp_box = F.normalize((vp * box_w_flat.unsqueeze(-1)).sum(dim=0, keepdim=True), dim=-1, eps=1e-6)
        vp_ref = F.normalize((ref_vp * ref_w_norm.unsqueeze(-1)).sum(dim=0, keepdim=True), dim=-1, eps=1e-6)
        raw_box_cos = (vp_box * vp_ref).sum()

        met_box = F.normalize((s_met * box_w_flat.unsqueeze(-1)).sum(dim=0, keepdim=True), dim=-1, eps=1e-6)
        met_ref = F.normalize((r_met * ref_w_norm.unsqueeze(-1)).sum(dim=0, keepdim=True), dim=-1, eps=1e-6)
        met_box_cos = (met_box * met_ref).sum()

        ctr_top = ctr_sim_ch[1]
        l_max = l_sim_ch[0]
        in_sim = (ctr_top * box_w).sum()
        out_sim = (ctr_top * out_w).sum()
        sim_margin = (ctr_top * box_soft).amax() - (ctr_top * (1.0 - box_soft)).amax()
        l_in_sim = (l_max * box_w).sum()
        l_margin = (l_max * box_soft).amax() - (l_max * (1.0 - box_soft)).amax()
        z_in = (ctr_sim_ch[3] * box_w).sum()
        m_max = mask_prob.amax()
        m_in = (mask_prob * box_w).sum()
        m_out_max = (mask_prob * (1.0 - box_soft)).amax()
        bg_in = (bg_sup_map * box_w).sum()

        def _sharp(p: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            ent = -(p * p.clamp(min=1e-8).log()).sum() / max(math.log(max(2, p.numel())), 1e-6)
            return p.max(), 1.0 - ent

        s_t, e_t = _sharp(p_top)
        s_b, e_b = _sharp(p_bot)
        s_l, e_l = _sharp(p_left)
        s_r, e_r = _sharp(p_right)

        stats = torch.stack(
            [
                raw_box_cos,
                met_box_cos,
                in_sim,
                in_sim - out_sim,
                sim_margin,
                l_in_sim,
                l_margin,
                z_in * 0.25,
                m_max,
                m_in,
                m_in - m_out_max,
                bg_in,
                s_t,
                e_t,
                s_b,
                e_b,
                s_l,
                s_r,
            ],
            dim=0,
        )
        conf_in = torch.cat(
            [region_feat, ref_vec_h, (region_feat - ref_vec_h).abs(), region_feat * ref_vec_h, stats],
            dim=0,
        )
        conf_logit = self.conf_head(conf_in).squeeze(-1)

        return {
            "box": box,
            "raw_pair": raw_pair,
            "conf_logit": conf_logit,
            "p_top": p_top,
            "p_bot": p_bot,
            "p_left": p_left,
            "p_right": p_right,
            "y_top_logits": y_top_logits,
            "y_bot_logits": y_bot_logits,
            "x_left_logits": x_left_logits,
            "x_right_logits": x_right_logits,
            "mask_logits": mask_logits,
            "align_logits": align_logits,
            "sim_channels": raw_sim_ch,
            "center_sim_channels": ctr_sim_ch,
            "learned_sim_channels": l_sim_ch,
        }


class SpatialBoxHeadV25(nn.Module):
    """Unified SpatialBoxHead v2.5 supporting BOTH the exact Candle Rust serving contract
    (`mode="cross_ref"`, `<0.35M` params, `box_head.cross_ref.*`) AND the full `CrossImageBoxAdapter`
    (`mode="full_adapter"`), with strict bit-identical 0.0-regression single-image passthrough.
    """

    def __init__(
        self,
        base_head: nn.Module,
        *,
        vis_dim: int = 768,
        text_dim: int = 768,
        adapter_dim: int = 256,
        adapter_heads: int = 8,
        freeze_base: bool = True,
        mode: str = "cross_ref",
        cross_ref_zeroshot_alpha: float = 0.0,
    ) -> None:
        super().__init__()
        if mode not in ("cross_ref", "full_adapter"):
            raise ValueError(f"Unsupported mode {mode!r}; expected 'cross_ref' or 'full_adapter'.")
        self.base_head = base_head
        self.mode = str(mode)
        self.cross_ref_zeroshot_alpha = float(cross_ref_zeroshot_alpha)

        if freeze_base:
            for p in self.base_head.parameters():
                p.requires_grad_(False)

        base_hidden = int(getattr(base_head, "hidden_dim", 320))
        self.cross_ref = CrossRefResidualModule(hidden_dim=base_hidden, num_groups=8)
        self.adapter = CrossImageBoxAdapter(
            vis_dim=vis_dim,
            text_dim=text_dim,
            hidden_dim=adapter_dim,
            num_heads=adapter_heads,
        )

    def _forward_base_with_cross_ref(
        self,
        vis_patches: torch.Tensor,
        hp: int,
        wp: int,
        ctx_vis: torch.Tensor,
        hg: int,
        wg: int,
        q_tokens: torch.Tensor,
        q_raw_tokens: torch.Tensor | None,
        ref_vis_patches: torch.Tensor | Sequence[torch.Tensor | tuple[torch.Tensor, int, int]],
        ref_ctx_vis: torch.Tensor | None = None,
        *,
        use_learned_cross_ref: bool = True,
    ) -> dict[str, torch.Tensor]:
        """Exact `SPATIAL_BOX_V25_SERVING_SPEC.md` forward pass (Pins 1–4)."""
        bh = self.base_head
        dev = vis_patches.device
        hp_i, wp_i = max(1, int(hp)), max(1, int(wp))
        hg_i, wg_i = max(1, int(hg)), max(1, int(wg))

        vp = vis_patches[: hp_i * wp_i].float()
        cv = ctx_vis[: hg_i * wg_i].float()
        qt_text = q_tokens.float()

        # Step C (Pin 4): FP32 dense 4-ch similarity map & lower-median stats
        sim_map_2d, sim_stats = compute_spec_similarity_map(vp, hp_i, wp_i, ref_vis_patches, topk=3)

        log_mag = torch.log1p(vp.norm(dim=-1, keepdim=True))
        log_mag = (log_mag - log_mag.mean(dim=0, keepdim=True)) / log_mag.std(dim=0, keepdim=True).clamp(min=1e-4)

        cv_2d = bh.ctx_proj(cv).view(hg_i, wg_i, bh.hidden_dim).permute(2, 0, 1).unsqueeze(0)
        cv_up = (
            F.interpolate(cv_2d, size=(hp_i, wp_i), mode="bilinear", align_corners=False)
            .squeeze(0)
            .permute(1, 2, 0)
            .reshape(hp_i * wp_i, bh.hidden_dim)
        )

        ys = (torch.arange(hp_i, device=dev, dtype=torch.float32) + 0.5) / float(hp_i)
        xs = (torch.arange(wp_i, device=dev, dtype=torch.float32) + 0.5) / float(wp_i)
        yy, xx = torch.meshgrid(ys, xs, indexing="ij")
        coords = torch.stack([yy, xx, yy - 0.5, xx - 0.5], dim=-1).reshape(hp_i * wp_i, 4)

        f_vis = bh.vis_proj(vp) + bh.vis_raw_proj(vp * 0.04) + bh.mag_proj(log_mag) + cv_up
        # Pin 3: inject sim_proj(sim_map_2d) BEFORE BOTH `f = f_vis + coord_proj(coords)` AND `align_v(f_vis)`!
        if use_learned_cross_ref:
            f_vis = f_vis + self.cross_ref.project_sim_to_vis(sim_map_2d)
        f = f_vis + bh.coord_proj(coords)

        # Pin 1: q_tokens = cat([ctx_ref, q_text_toks]), q_raw_proj applied strictly to q_text_toks slice!
        if ref_ctx_vis is not None and int(ref_ctx_vis.numel()) > 0:
            r_ctx = ref_ctx_vis.to(device=dev, dtype=torch.float32)
            l_ref = int(r_ctx.shape[0])
            q_all = torch.cat([r_ctx, qt_text], dim=0)
        else:
            l_ref = 0
            q_all = qt_text

        qf = bh.q_proj(q_all)
        l_q = int(qt_text.shape[0])
        if q_raw_tokens is not None and int(q_raw_tokens.shape[0]) == l_q:
            q_raw_delta = bh.q_raw_proj(q_raw_tokens.to(device=dev, dtype=torch.float32))
            if l_ref > 0:
                qf = torch.cat([qf[:l_ref], qf[l_ref : l_ref + l_q] + q_raw_delta], dim=0)
            else:
                qf = qf + q_raw_delta
        qf = qf.unsqueeze(0)
        q_pool = qf.mean(dim=1)

        va = F.normalize(bh.align_v(f_vis), dim=-1)
        qa = F.normalize(bh.align_q(q_pool), dim=-1)
        align_logits = ((va @ qa.T).squeeze(-1) * 10.0 + bh.align_bias).view(hp_i, wp_i)
        if use_learned_cross_ref:
            align_logits = align_logits + self.cross_ref.align_residual(sim_map_2d)
        elif self.cross_ref_zeroshot_alpha != 0.0:
            align_logits = align_logits + self.cross_ref_zeroshot_alpha * sim_map_2d[3]

        f_seq = f.unsqueeze(0)
        a1, _ = bh.xattn1(bh.xnorm1(f_seq), qf, qf, need_weights=False)
        f_seq = f_seq + a1
        f_seq = f_seq + bh.xffn1(f_seq)

        vs_in = bh.v_snorm(f_seq)
        sa, _ = bh.v_sattn(vs_in, vs_in, vs_in, need_weights=False)
        f_seq = f_seq + sa
        f_seq = f_seq + bh.v_sffn(f_seq)

        a2, _ = bh.xattn2(bh.xnorm2(f_seq), qf, qf, need_weights=False)
        f_seq = f_seq + a2
        f_seq = f_seq + bh.xffn2(f_seq)

        gamma, beta = bh.q_film(q_pool).chunk(2, dim=-1)
        f_seq = f_seq * (1.0 + 0.2 * torch.tanh(gamma).unsqueeze(1)) + 0.2 * beta.unsqueeze(1)
        f_2d = f_seq.squeeze(0).view(hp_i, wp_i, bh.hidden_dim).permute(2, 0, 1).unsqueeze(0)
        f_2d = bh.conv2(bh.conv1(f_2d)).squeeze(0)

        mask_in = torch.cat([f_2d, align_logits.unsqueeze(0)], dim=0).unsqueeze(0)
        mask_logits = bh.mask_head(mask_in).squeeze(0).squeeze(0)
        mask_prob = torch.sigmoid(mask_logits)
        f_masked = f_2d * mask_prob.unsqueeze(0)

        y_feat = torch.cat(
            [
                f_2d.mean(dim=2),
                f_2d.amax(dim=2),
                f_masked.mean(dim=2),
                mask_prob.mean(dim=1).unsqueeze(0),
                mask_prob.amax(dim=1).unsqueeze(0),
            ],
            dim=0,
        ).transpose(0, 1)
        x_feat = torch.cat(
            [
                f_2d.mean(dim=1),
                f_2d.amax(dim=1),
                f_masked.mean(dim=1),
                mask_prob.mean(dim=0).unsqueeze(0),
                mask_prob.amax(dim=0).unsqueeze(0),
            ],
            dim=0,
        ).transpose(0, 1)

        y_out = bh.y_head(y_feat)
        x_out = bh.x_head(x_feat)

        y_top_logits, y_bot_logits = y_out[:, 0], y_out[:, 1]
        x_left_logits, x_right_logits = x_out[:, 0], x_out[:, 1]

        p_top = F.softmax(y_top_logits, dim=0)
        p_bot = F.softmax(y_bot_logits, dim=0)
        p_left = F.softmax(x_left_logits, dim=0)
        p_right = F.softmax(x_right_logits, dim=0)

        dy = 0.5 / float(hp_i)
        dx = 0.5 / float(wp_i)
        top_raw = (p_top * (ys + dy * torch.tanh(y_out[:, 2]))).sum()
        bot_raw = (p_bot * (ys + dy * torch.tanh(y_out[:, 3]))).sum()
        left_raw = (p_left * (xs + dx * torch.tanh(x_out[:, 2]))).sum()
        right_raw = (p_right * (xs + dx * torch.tanh(x_out[:, 3]))).sum()

        raw_pair = torch.stack([top_raw, left_raw, bot_raw, right_raw], dim=0)
        box = clamp_valid_box(raw_pair)
        top, left, bottom, right = box.unbind(0)

        in_y = torch.sigmoid((ys - top) * (hp_i * 2.0)) * torch.sigmoid((bottom - ys) * (hp_i * 2.0))
        in_x = torch.sigmoid((xs - left) * (wp_i * 2.0)) * torch.sigmoid((right - xs) * (wp_i * 2.0))
        box_w = in_y[:, None] * in_x[None, :]
        box_w = box_w / box_w.sum().clamp(min=1e-6)
        region_feat = (f_2d * box_w.unsqueeze(0)).sum(dim=(1, 2))

        def _sharp(p: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            ent = -(p * p.clamp(min=1e-8).log()).sum() / max(math.log(max(2, p.numel())), 1e-6)
            return p.max(), 1.0 - ent

        s_t, e_t = _sharp(p_top)
        s_b, e_b = _sharp(p_bot)
        s_l, e_l = _sharp(p_left)
        s_r, e_r = _sharp(p_right)
        m_max = mask_prob.max()
        m_in = (mask_prob * box_w).sum()
        stats = torch.stack([s_t, e_t, s_b, e_b, s_l, e_l, s_r, e_r, m_max, m_in], dim=0)
        conf_logit = bh.conf_head(torch.cat([region_feat, q_pool.squeeze(0), stats], dim=0)).squeeze(-1)
        if use_learned_cross_ref:
            conf_logit = conf_logit + self.cross_ref.conf_residual(sim_stats)

        return {
            "box": box,
            "raw_pair": raw_pair,
            "conf_logit": conf_logit,
            "p_top": p_top,
            "p_bot": p_bot,
            "p_left": p_left,
            "p_right": p_right,
            "y_top_logits": y_top_logits,
            "y_bot_logits": y_bot_logits,
            "x_left_logits": x_left_logits,
            "x_right_logits": x_right_logits,
            "mask_logits": mask_logits,
            "align_logits": align_logits,
            "sim_channels": sim_map_2d,
            "sim_stats": sim_stats,
        }

    def forward_single(
        self,
        vis_patches: torch.Tensor,
        hp: int,
        wp: int,
        ctx_vis: torch.Tensor,
        hg: int,
        wg: int,
        q_tokens: torch.Tensor,
        q_raw_tokens: torch.Tensor | None = None,
        *,
        ref_vis_patches: torch.Tensor | Sequence[torch.Tensor | tuple[torch.Tensor, int, int]] | None = None,
        ref_ctx_vis: torch.Tensor | None = None,
        mode: str | None = None,
    ) -> dict[str, torch.Tensor]:
        has_refs = False
        if isinstance(ref_vis_patches, torch.Tensor):
            has_refs = ref_vis_patches.numel() > 0
        elif ref_vis_patches is not None:
            has_refs = len(ref_vis_patches) > 0

        if not has_refs:
            return self.base_head.forward_single(
                vis_patches,
                hp,
                wp,
                ctx_vis,
                hg,
                wg,
                q_tokens,
                q_raw_tokens=q_raw_tokens,
            )

        active_mode = mode or self.mode
        if active_mode == "cross_ref":
            return self._forward_base_with_cross_ref(
                vis_patches,
                hp,
                wp,
                ctx_vis,
                hg,
                wg,
                q_tokens,
                q_raw_tokens,
                ref_vis_patches,
                ref_ctx_vis=ref_ctx_vis,
                use_learned_cross_ref=True,
            )
        return self.adapter.forward_cross_image(
            vis_patches,
            hp,
            wp,
            ctx_vis,
            hg,
            wg,
            q_tokens,
            ref_vis_patches,
            q_raw_tokens=q_raw_tokens,
            ref_ctx_vis=ref_ctx_vis,
        )

    def save_adapter(self, path: str | Path, metadata: Mapping[str, Any] | None = None) -> Path:
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "version": "spatial_box_head_v2.5",
            "mode": self.mode,
            "cross_ref_zeroshot_alpha": self.cross_ref_zeroshot_alpha,
            "cross_ref_state_dict": {k: v.detach().cpu() for k, v in self.cross_ref.state_dict().items()},
            "cross_ref_safetensors_keys": list(self.cross_ref.export_safetensors_dict().keys()),
            "adapter_config": {
                "vis_dim": self.adapter.vis_dim,
                "text_dim": self.adapter.text_dim,
                "hidden_dim": self.adapter.hidden_dim,
                "num_heads": self.adapter.num_heads,
            },
            "adapter_state_dict": {k: v.detach().cpu() for k, v in self.adapter.state_dict().items()},
            "metadata": dict(metadata or {}),
        }
        torch.save(payload, out_path)
        return out_path

    def load_adapter(self, path: str | Path, *, map_location: str | torch.device = "cpu") -> dict[str, Any]:
        payload = torch.load(Path(path), map_location=map_location, weights_only=False)
        if "cross_ref_state_dict" in payload:
            self.cross_ref.load_state_dict(payload["cross_ref_state_dict"], strict=True)
        if "adapter_state_dict" in payload:
            self.adapter.load_state_dict(payload["adapter_state_dict"], strict=True)
        return dict(payload.get("metadata", {}))
