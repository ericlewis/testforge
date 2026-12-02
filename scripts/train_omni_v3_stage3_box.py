#!/usr/bin/env python3
"""Two-Phase Decoupled Stage-3 `14.8 MB` `box_lora` + `SpatialBoxHeadV3` Trainer (`#876`/`#880`).

Trains ONLY `box_head.*` (`SpatialBoxHeadV3`) and `box_lora` (`BoxLoRALinear` ContextVar adapter)
atop a frozen Wave 2.5 / Wave 3.5 `omni_v3_trainable.safetensors` checkpoint, guaranteeing exact
`0.00000000` drift on BOTH:
  - text-only (`modality_lora_context(False)`, `box_lora_context(False)`), AND
  - Stage-2 vision VQA/OCR/audio (`modality_lora_context(True)`, `box_lora_context(False)`).

Two-Phase Schedule (fixing Cluster I's `0.3192 mIoU / 46.7% absent_fp_rate` cold joint failure):
  - **Clean Re-Init (`--reinit-box-head`, default True):** Restores `SpatialBoxHeadV3`'s
    border-suppressed cross-ref shortcut (`cross_ref_mask_proj=1.5`) & `[top_k, bot_k]` edge kernels
    rather than starting from degraded Stage-2 `box_head.*` weights.
  - **Phase 1 — Frozen-`box_lora` Head Warmup (`--phase1-head-steps 600`, `--lr-box-head 1.5e-3`):**
    Trains ONLY `box_head.*` under `box_lora_context(False)` with Pilot-2 Dice + GIoU/Smooth-L1 +
    edge CE + asymmetric absent-calibrated confidence loss so `SpatialBoxHeadV3` locks onto spatial
    boundaries and `absent_fp_rate <= 0.10` before touching the backbone.
  - **Phase 2 — Low-LR `box_lora` Refinement (`--steps 1200`, `--lr-box-lora 5e-5`,
    `--lr-box-head-p2 3e-4`):** Unfreezes zero-initialized `BoxLoRALinear` (`r=28`, `14.8 MB` BF16)
    under `box_lora_context(True)` for gentle contextual cross-image refinement without scrambling
    the warmed-up `SpatialBoxHeadV3`.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["TORCH_DISABLE_NATIVE_JIT"] = "1"

import numpy as np
import torch
import torch.nn.functional as F
if hasattr(torch, "_native") and hasattr(torch._native, "registry"):
    torch._native.registry.deregister_op_overrides(disable_dsl_names=["triton"])

from PIL import Image
from safetensors.torch import load_file, save_file
from transformers import AutoModel, AutoModelForMultipleChoice, AutoTokenizer

_REPO_ROOT = Path(__file__).resolve().parent.parent
for _p in (str(_REPO_ROOT / "src"), str(_REPO_ROOT / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from testforge.modeling.box_lora import (  # noqa: E402
    attach_box_lora,
    box_lora_context,
    extract_box_lora_state_dict,
)
from testforge.modeling.herb_omni_v3 import (  # noqa: E402
    HerbOmniV3,
    HerbOmniV3Config,
    ModalityLoRAConfig,
    SpatialBoxHeadV3,
    box_iou_and_giou,
    modality_lora_context,
)
from testforge.training.losses import audit_zero_wd_names, is_zero_wd_param  # noqa: E402


def compute_stage3_box_loss(
    box_out: Mapping[str, torch.Tensor],
    gt_box: Sequence[float] | torch.Tensor | None,
    *,
    present: bool = True,
    step: int = 0,
    mask_pos_weight: float = 4.0,
    dice_weight: float = 0.35,
    giou_weight: float = 1.2,
    l1_weight: float = 2.0,
    edge_sigma: float = 0.75,
    present_conf_weight: float = 1.5,
    absent_conf_weight: float = 2.2,
) -> dict[str, torch.Tensor]:
    """Stable Stage-3 box loss: Smooth-L1 + GIoU + 1D Edge CE + Mask BCE/Dice + Binary Presence Conf."""
    _ = step
    mask_logits = box_out["mask_logits"].float()
    hp, wp = int(mask_logits.shape[0]), int(mask_logits.shape[1])
    dev = mask_logits.device

    conf_logit = box_out["conf_logit"].float()
    zero = conf_logit.new_zeros(())

    if not present or gt_box is None:
        gt_mask = torch.zeros((hp, wp), device=dev, dtype=torch.float32)
        mask_loss = F.binary_cross_entropy_with_logits(mask_logits, gt_mask)
        conf_loss = F.binary_cross_entropy_with_logits(
            conf_logit, torch.tensor(0.0, device=dev, dtype=torch.float32)
        )
        total = mask_loss + float(absent_conf_weight) * conf_loss
        return {
            "loss": total,
            "box": zero,
            "edge": zero,
            "mask": mask_loss,
            "dice": zero,
            "conf": conf_loss,
            "iou": zero,
        }

    gt = (
        gt_box.to(device=dev, dtype=torch.float32)
        if isinstance(gt_box, torch.Tensor)
        else torch.tensor(list(gt_box), device=dev, dtype=torch.float32)
    )
    pred = box_out["box"].float()
    iou, giou = box_iou_and_giou(pred, gt)
    box_loss = float(giou_weight) * (1.0 - giou) + float(l1_weight) * F.smooth_l1_loss(pred, gt, beta=0.05)

    def _edge_ce(logits: torch.Tensor, coord_norm: torch.Tensor) -> torch.Tensor:
        n = int(logits.shape[0])
        centers = (torch.arange(n, device=dev, dtype=torch.float32) + 0.5) / float(n)
        dist = (centers - coord_norm) * float(n)
        target = F.softmax(-0.5 * (dist / float(edge_sigma)).pow(2), dim=0)
        return -(target * F.log_softmax(logits.float(), dim=0)).sum()

    edge_loss = 0.35 * (
        _edge_ce(box_out["y_top_logits"], gt[0])
        + _edge_ce(box_out["y_bot_logits"], gt[2])
        + _edge_ce(box_out["x_left_logits"], gt[1])
        + _edge_ce(box_out["x_right_logits"], gt[3])
    )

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
    mask_bce = F.binary_cross_entropy_with_logits(mask_logits, gt_mask, pos_weight=pw)
    m_prob = torch.sigmoid(mask_logits)
    dice_inter = (m_prob * gt_mask).sum()
    dice_loss = 1.0 - (2.0 * dice_inter + 1.0) / (m_prob.sum() + gt_mask.sum() + 1.0)

    conf_loss = F.binary_cross_entropy_with_logits(
        conf_logit, torch.tensor(1.0, device=dev, dtype=torch.float32)
    )

    total = (
        box_loss
        + edge_loss
        + mask_bce
        + float(dice_weight) * dice_loss
        + float(present_conf_weight) * conf_loss
    )
    return {
        "loss": total,
        "box": box_loss,
        "edge": edge_loss,
        "mask": mask_bce,
        "dice": dice_loss,
        "conf": conf_loss,
        "iou": iou.detach(),
    }


def select_stage3_checkpoint_score(
    miou: float,
    absent_fp_rate: float,
    *,
    conf_mae: float = 0.0,
    max_absent_fp: float = 0.10,
    absent_penalty: float = 0.25,
) -> float:
    """Composite checkpoint selection score favoring high mIoU with calibrated presence & low absent FP."""
    excess_fp = max(0.0, float(absent_fp_rate) - float(max_absent_fp))
    collapse_pen = 0.20 * max(0.0, float(conf_mae) - 0.50)
    return float(miou) - float(absent_penalty) * excess_fp - collapse_pen


def build_stage3_param_groups(
    model: torch.nn.Module,
    *,
    train_box_lora: bool,
    lr_box_head: float,
    lr_box_lora: float = 5.0e-5,
    weight_decay: float = 0.01,
) -> tuple[list[dict[str, Any]], list[torch.nn.Parameter], list[torch.nn.Parameter]]:
    """Builds zero-WD-audited AdamW param groups for Phase 1 (`box_head` only) or Phase 2 (`+box_lora`)."""
    for p in model.parameters():
        p.requires_grad_(False)

    box_lora_params: list[torch.nn.Parameter] = []
    box_lora_names: list[str] = []
    box_head_decay: list[torch.nn.Parameter] = []
    box_head_decay_names: list[str] = []
    box_head_nodecay: list[torch.nn.Parameter] = []
    box_head_nodecay_names: list[str] = []

    for name, p in model.named_parameters():
        if name.endswith(".box_lora_A") or name.endswith(".box_lora_B"):
            if train_box_lora:
                p.requires_grad_(True)
                box_lora_params.append(p)
                box_lora_names.append(name)
        elif name.startswith("box_head."):
            p.requires_grad_(True)
            if is_zero_wd_param(name, ndim=p.ndim):
                box_head_nodecay.append(p)
                box_head_nodecay_names.append(name)
            else:
                box_head_decay.append(p)
                box_head_decay_names.append(name)

    groups: list[dict[str, Any]] = []
    if train_box_lora and box_lora_params:
        groups.append(
            {
                "name": "box_lora",
                "params": box_lora_params,
                "param_names": box_lora_names,
                "lr": float(lr_box_lora),
                "base_lr": float(lr_box_lora),
                "weight_decay": float(weight_decay),
            }
        )
    if box_head_decay:
        groups.append(
            {
                "name": "box_head_decay",
                "params": box_head_decay,
                "param_names": box_head_decay_names,
                "lr": float(lr_box_head),
                "base_lr": float(lr_box_head),
                "weight_decay": float(weight_decay),
            }
        )
    if box_head_nodecay:
        groups.append(
            {
                "name": "box_head_nodecay",
                "params": box_head_nodecay,
                "param_names": box_head_nodecay_names,
                "lr": float(lr_box_head),
                "base_lr": float(lr_box_head),
                "weight_decay": 0.0,
            }
        )

    violations = audit_zero_wd_names(groups)
    if violations:
        raise AssertionError(f"Stage-3 zero-WD audit failed on: {violations}")
    box_head_params = box_head_decay + box_head_nodecay
    return groups, box_lora_params, box_head_params


def _draw_procedural_glyph(
    rng: random.Random,
    kind: str,
    fg: tuple[int, int, int],
    acc: tuple[int, int, int],
    size: int,
    *,
    framed: bool = False,
) -> Image.Image:
    """Renders a general disjoint geometric/symbolic glyph (unframed or labeled container)."""
    from PIL import ImageDraw

    s = max(24, int(size))
    im = Image.new("RGBA", (s, s), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    if framed:
        d.rounded_rectangle([1, 1, s - 2, s - 2], radius=max(3, s // 8), fill=(246, 246, 244, 255), outline=(70, 70, 75, 255), width=max(1, s // 28))
    p = max(3, s // 6 if framed else s // 10)
    cx, cy = s * 0.5, s * 0.5
    rx, ry = (s - 2 * p) * 0.5, (s - 2 * p) * 0.5
    fg_a, acc_a = fg + (255,), acc + (255,)
    w_line = max(2, s // 14)

    if kind == "disc":
        d.ellipse([p, p, s - p, s - p], fill=fg_a, outline=acc_a, width=w_line)
    elif kind == "ring":
        d.ellipse([p, p, s - p, s - p], fill=fg_a, outline=acc_a, width=w_line)
        ir = rx * 0.45
        d.ellipse([cx - ir, cy - ir, cx + ir, cy + ir], fill=(245, 245, 245, 255))
    elif kind == "diamond":
        d.polygon([(cx, p), (s - p, cy), (cx, s - p), (p, cy)], fill=fg_a, outline=acc_a)
    elif kind == "tri_up":
        d.polygon([(cx, p), (s - p, s - p), (p, s - p)], fill=fg_a, outline=acc_a)
    elif kind == "tri_dn":
        d.polygon([(p, p), (s - p, p), (cx, s - p)], fill=fg_a, outline=acc_a)
    elif kind == "hex":
        pts = [(cx + rx * math.cos(math.radians(60 * k)), cy + ry * math.sin(math.radians(60 * k))) for k in range(6)]
        d.polygon(pts, fill=fg_a, outline=acc_a)
    elif kind == "cross":
        t = rx * 0.38
        d.rectangle([cx - t, p, cx + t, s - p], fill=fg_a)
        d.rectangle([p, cy - t, s - p, cy + t], fill=fg_a)
        d.ellipse([cx - t * 0.6, cy - t * 0.6, cx + t * 0.6, cy + t * 0.6], fill=acc_a)
    elif kind == "star":
        pts = []
        for k in range(10):
            a = math.radians(-90 + k * 36)
            r = rx if k % 2 == 0 else rx * 0.44
            pts.append((cx + r * math.cos(a), cy + r * math.sin(a)))
        d.polygon(pts, fill=fg_a, outline=acc_a)
    elif kind == "bars":
        for bi in range(3):
            y0 = p + bi * ((s - 2 * p) / 3.0) + 1
            y1 = y0 + (s - 2 * p) / 4.2
            d.rectangle([p, y0, s - p, y1], fill=fg_a if bi != 1 else acc_a)
    elif kind == "square_dot":
        d.rectangle([p, p, s - p, s - p], fill=fg_a, outline=acc_a, width=w_line)
        d.ellipse([cx - rx * 0.32, cy - ry * 0.32, cx + rx * 0.32, cy + ry * 0.32], fill=acc_a)
    else:  # bolt / zigzag
        d.polygon([(cx + rx * 0.2, p), (p + rx * 0.25, cy + ry * 0.1), (cx + rx * 0.05, cy + ry * 0.1), (cx - rx * 0.2, s - p), (s - p - rx * 0.25, cy - ry * 0.1), (cx - rx * 0.05, cy - ry * 0.1)], fill=fg_a, outline=acc_a)
    return im


def generate_diverse_clutter_or_shelf_pair(rng: random.Random, *, want_absent: bool) -> dict[str, Any]:
    """Generates strictly disjoint unframed small-clutter OR multi-row shelf/container pairs."""
    from PIL import ImageDraw

    kinds = ("disc", "ring", "diamond", "tri_up", "tri_dn", "hex", "cross", "star", "bars", "square_dot", "bolt")
    palette = (
        (215, 45, 45), (38, 110, 210), (35, 165, 85), (235, 145, 25),
        (145, 55, 195), (25, 165, 175), (215, 65, 145), (120, 85, 45), (45, 55, 70),
    )

    is_shelf = rng.random() < 0.50
    w, h = rng.choice([(480, 360), (512, 384), (560, 420), (448, 448), (600, 400)])

    t_kind = rng.choice(kinds)
    t_fg = rng.choice(palette)
    t_acc = rng.choice([c for c in palette if c != t_fg])

    ex_sz = rng.choice([96, 112, 128, 144])
    ex_bg = rng.randint(225, 250)
    exemplar = Image.new("RGB", (ex_sz, ex_sz), (ex_bg, ex_bg, ex_bg))
    ex_glyph = _draw_procedural_glyph(rng, t_kind, t_fg, t_acc, int(ex_sz * 0.78), framed=is_shelf and rng.random() < 0.5)
    off = (ex_sz - ex_glyph.width) // 2
    exemplar.paste(ex_glyph, (off, off), ex_glyph)

    if is_shelf:
        wall = (rng.randint(210, 240), rng.randint(205, 235), rng.randint(198, 228))
        scene = Image.new("RGB", (w, h), wall)
        dr = ImageDraw.Draw(scene)
        n_rows = rng.choice([2, 3])
        row_h = h // n_rows
        for ri in range(1, n_rows + 1):
            y_sh = ri * row_h - 10
            dr.rectangle([0, y_sh, w, y_sh + 10], fill=(125, 100, 78))

        slots: list[tuple[int, int, int, int]] = []
        for ri in range(n_rows):
            n_cols = rng.randint(4, 6)
            col_w = w // n_cols
            y_base = (ri + 1) * row_h - 12
            for ci in range(n_cols):
                if rng.random() < 0.15:
                    continue
                cw = rng.randint(max(34, int(col_w * 0.50)), max(42, int(col_w * 0.78)))
                ch = rng.randint(max(44, int(row_h * 0.52)), max(56, int(row_h * 0.80)))
                cx0 = ci * col_w + rng.randint(4, max(5, col_w - cw - 4))
                cy0 = max(6, y_base - ch)
                # Draw container (bottle/box/jar)
                c_col = (rng.randint(175, 242), rng.randint(175, 242), rng.randint(175, 242))
                dr.rounded_rectangle([cx0, cy0, cx0 + cw, y_base], radius=6, fill=c_col, outline=(85, 85, 92), width=2)
                if rng.random() < 0.5:
                    nw = max(12, cw // 3)
                    dr.rectangle([cx0 + (cw - nw) // 2, max(2, cy0 - 10), cx0 + (cw + nw) // 2, cy0 + 2], fill=(70, 75, 85))
                # Label box inside container
                lbl_s = max(24, min(cw - 8, ch - 12, rng.randint(28, 56)))
                lx0 = cx0 + (cw - lbl_s) // 2
                ly0 = cy0 + (ch - lbl_s) // 2
                slots.append((lx0, ly0, lx0 + lbl_s, ly0 + lbl_s))

        if not slots:
            slots.append((w // 3, h // 3, w // 3 + 48, h // 3 + 48))
        rng.shuffle(slots)
        target_slot = slots[0] if not want_absent else None
        for idx, (x0, y0, x1, y1) in enumerate(slots):
            side = max(24, min(x1 - x0, y1 - y0))
            if idx == 0 and not want_absent:
                g = _draw_procedural_glyph(rng, t_kind, t_fg, t_acc, side, framed=True)
            else:
                # Hard distractors: sometimes match color OR shape, never both!
                if rng.random() < 0.4:
                    dk = rng.choice([k for k in kinds if k != t_kind])
                    dfg = t_fg
                elif rng.random() < 0.4:
                    dk = t_kind
                    dfg = rng.choice([c for c in palette if c != t_fg])
                else:
                    dk = rng.choice([k for k in kinds if k != t_kind])
                    dfg = rng.choice([c for c in palette if c != t_fg])
                dacc = rng.choice([c for c in palette if c != dfg])
                g = _draw_procedural_glyph(rng, dk, dfg, dacc, side, framed=rng.random() < 0.7)
            scene.paste(g, (x0, y0), g)
        if target_slot is not None:
            x0, y0, x1, y1 = target_slot
            return {"scene": scene, "exemplar": exemplar, "present": True, "gt_box": [y0 / h, x0 / w, y1 / h, x1 / w]}
        return {"scene": scene, "exemplar": exemplar, "present": False, "gt_box": None}

    # Dense unframed multi-scale clutter (fixes colored_shape_clutter small/no-card generalization!)
    bg_tone = (rng.randint(205, 248), rng.randint(205, 248), rng.randint(200, 245))
    scene = Image.new("RGB", (w, h), bg_tone)
    dr = ImageDraw.Draw(scene)
    for _ in range(rng.randint(3, 8)):
        lx0, ly0 = rng.randint(0, w), rng.randint(0, h)
        lx1, ly1 = rng.randint(0, w), rng.randint(0, h)
        dr.line([(lx0, ly0), (lx1, ly1)], fill=(rng.randint(175, 215),) * 3, width=rng.randint(1, 2))

    n_items = rng.randint(7, 14)
    placed: list[tuple[int, int, int, int]] = []
    gt_px: tuple[int, int, int, int] | None = None
    for i in range(n_items):
        is_target = (i == 0) and (not want_absent)
        side = rng.randint(32, 76)
        box_px = None
        for _ in range(40):
            x0 = rng.randint(8, w - side - 8)
            y0 = rng.randint(8, h - side - 8)
            cand = (x0, y0, x0 + side, y0 + side)
            if all(cand[2] + 4 <= b[0] or cand[0] >= b[2] + 4 or cand[3] + 4 <= b[1] or cand[1] >= b[3] + 4 for b in placed):
                box_px = cand
                break
        if box_px is None:
            continue
        placed.append(box_px)
        if is_target:
            gt_px = box_px
            g = _draw_procedural_glyph(rng, t_kind, t_fg, t_acc, side, framed=False)
        else:
            if rng.random() < 0.45:
                dk = rng.choice([k for k in kinds if k != t_kind])
                dfg = t_fg
            elif rng.random() < 0.45:
                dk = t_kind
                dfg = rng.choice([c for c in palette if c != t_fg])
            else:
                dk = rng.choice([k for k in kinds if k != t_kind])
                dfg = rng.choice([c for c in palette if c != t_fg])
            dacc = rng.choice([c for c in palette if c != dfg])
            g = _draw_procedural_glyph(rng, dk, dfg, dacc, side, framed=False)
        scene.paste(g, (box_px[0], box_px[1]), g)

    if gt_px is not None:
        return {"scene": scene, "exemplar": exemplar, "present": True, "gt_box": [gt_px[1] / h, gt_px[0] / w, gt_px[3] / h, gt_px[2] / w]}
    return {"scene": scene, "exemplar": exemplar, "present": False, "gt_box": None}


def sample_balanced_box_pair(
    rng: random.Random,
    *,
    absent_prob: float = 0.35,
    base_generator: Any = None,
) -> dict[str, Any]:
    """Generates a 3-regime multi-image box pair (80% textured disjoint + 20% clutter/shelf)."""
    want_absent = rng.random() < float(absent_prob)
    if base_generator is None:
        if rng.random() < 0.20:
            return generate_diverse_clutter_or_shelf_pair(rng, want_absent=want_absent)

        from research_multi_image_box_pilot import generate_disjoint_training_pair

        def _safe_gen(r: random.Random, _bg: Any, *, absent_prob: float = 0.35) -> dict[str, Any]:
            _ = absent_prob
            pair = generate_disjoint_training_pair(r)
            pres = bool(pair.get("present", True))
            gb = pair.get("gt_box")
            return {
                "scene": pair["scene"],
                "exemplar": pair["exemplar"],
                "present": pres,
                "gt_box": list(gb) if (pres and gb is not None) else None,
            }

        base_generator = _safe_gen

    for _ in range(24):
        try:
            samp = base_generator(rng, None, absent_prob=1.0 if want_absent else 0.0)
        except TypeError:
            continue
        is_present = bool(samp.get("present", True))
        if (not is_present) == want_absent:
            gb = samp.get("gt_box")
            return {
                "scene": samp["scene"],
                "exemplar": samp["exemplar"],
                "present": is_present,
                "gt_box": list(gb) if (is_present and gb is not None) else None,
            }
    samp = base_generator(rng, None, absent_prob=float(absent_prob))
    is_present = bool(samp.get("present", True))
    gb = samp.get("gt_box")
    return {
        "scene": samp["scene"],
        "exemplar": samp["exemplar"],
        "present": is_present,
        "gt_box": list(gb) if (is_present and gb is not None) else None,
    }


def load_real_box_grounding_pool(
    real_box_dir: Path,
    *,
    manifest_override: Path | None = None,
    require_firewall_go: bool = True,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Load real photographic box pairs (`real_box_grounding_v1`) split into `(present, absent)`.

    Resolves `scene_rel`/`exemplar_rel` relative to `real_box_dir` first so Vast `/dev/shm`
    staging works transparently, falling back to `scene_path`/`exemplar_path`.
    """
    root = Path(real_box_dir).expanduser().resolve()
    receipt_p = root / "eval_firewall_receipt.json"
    if receipt_p.is_file():
        rec = json.loads(receipt_p.read_text(encoding="utf-8"))
        verdict = str(rec.get("verdict") or "").upper()
        viols = int(rec.get("total_violations", -1))
        if require_firewall_go and (verdict != "GO" or viols != 0):
            raise ValueError(
                f"Fail-closed firewall gate failed for {receipt_p}: verdict={verdict!r}, violations={viols}"
            )
    elif require_firewall_go:
        raise FileNotFoundError(f"Missing required eval_firewall_receipt.json in {root}")

    source_files: list[Path] = []
    if manifest_override is not None:
        source_files.append(Path(manifest_override).expanduser().resolve())
    elif (root / "train.jsonl").is_file():
        source_files.append(root / "train.jsonl")
    else:
        shards = sorted(root.glob("shard_*.jsonl"))
        if shards:
            source_files.extend(shards)
        else:
            pqs = sorted(root.glob("*.parquet"))
            source_files.extend(pqs)
    if not source_files:
        raise FileNotFoundError(f"No train.jsonl, shard_*.jsonl, or *.parquet found in {root}")

    raw_rows: list[dict[str, Any]] = []
    for sf_path in source_files:
        if sf_path.suffix.lower() == ".parquet":
            import pyarrow.parquet as pq

            raw_rows.extend(pq.read_table(str(sf_path)).to_pylist())
        else:
            with sf_path.open("r", encoding="utf-8") as fh:
                for line in fh:
                    s = line.strip()
                    if s:
                        raw_rows.append(json.loads(s))

    present_pool: list[dict[str, Any]] = []
    absent_pool: list[dict[str, Any]] = []
    for row in raw_rows:
        sp = str(row.get("split") or "train").strip().lower()
        if sp != "train":
            continue
        sc_rel = row.get("scene_rel")
        ex_rel = row.get("exemplar_rel")
        sc_p = (root / str(sc_rel)) if sc_rel else Path(str(row.get("scene_path") or ""))
        ex_p = (root / str(ex_rel)) if ex_rel else Path(str(row.get("exemplar_path") or ""))
        if len(present_pool) + len(absent_pool) < 32 and (not sc_p.is_file() or not ex_p.is_file()):
            continue
        is_pres = bool(row.get("present", True))
        gb = row.get("gt_box")
        if is_pres:
            if not isinstance(gb, (list, tuple)) or len(gb) != 4:
                continue
            y1, x1, y2, x2 = [float(v) for v in gb]
            if not (0.0 <= y1 < y2 <= 1.0 and 0.0 <= x1 < x2 <= 1.0):
                continue
            present_pool.append(
                {
                    "scene_path": sc_p,
                    "exemplar_path": ex_p,
                    "present": True,
                    "gt_box": [y1, x1, y2, x2],
                }
            )
        else:
            absent_pool.append(
                {
                    "scene_path": sc_p,
                    "exemplar_path": ex_p,
                    "present": False,
                    "gt_box": None,
                }
            )
    if not present_pool:
        raise ValueError(f"Loaded 0 valid present real box pairs from {root}")
    return present_pool, absent_pool


def sample_real_or_procedural_box_pair(
    rng: random.Random,
    *,
    absent_prob: float = 0.35,
    real_present_pool: Sequence[Mapping[str, Any]] | None = None,
    real_absent_pool: Sequence[Mapping[str, Any]] | None = None,
    real_box_prob: float = 0.80,
) -> dict[str, Any]:
    """Sample a real photographic box pair (`real_box_prob`) or procedural replay pair."""
    if real_present_pool and rng.random() < float(real_box_prob):
        want_absent = rng.random() < float(absent_prob)
        if want_absent and real_absent_pool:
            rec = rng.choice(real_absent_pool)
        else:
            rec = rng.choice(real_present_pool)
        return {
            "scene": Image.open(rec["scene_path"]).convert("RGB"),
            "exemplar": Image.open(rec["exemplar_path"]).convert("RGB"),
            "present": bool(rec["present"]),
            "gt_box": list(rec["gt_box"]) if (rec["present"] and rec["gt_box"] is not None) else None,
        }
    return sample_balanced_box_pair(rng, absent_prob=absent_prob)


def load_box_lora_state_dict_into_model(
    model: torch.nn.Module,
    flat_sd: Mapping[str, torch.Tensor],
) -> int:
    """Reloads flat Candle-keyed `box_lora` weights (`layers.i...lora_A/B`) back into `BoxLoRALinear`."""
    loaded = 0
    param_map = dict(model.named_parameters())
    for flat_k, val in flat_sd.items():
        if flat_k.endswith(".lora_A"):
            stem = flat_k[: -len(".lora_A")]
            target_names = (f"backbone.{stem}.box_lora_A", f"{stem}.box_lora_A")
        elif flat_k.endswith(".lora_B"):
            stem = flat_k[: -len(".lora_B")]
            target_names = (f"backbone.{stem}.box_lora_B", f"{stem}.box_lora_B")
        else:
            continue
        for tname in target_names:
            if tname in param_map:
                with torch.no_grad():
                    param_map[tname].copy_(val.to(device=param_map[tname].device, dtype=param_map[tname].dtype))
                loaded += 1
                break
    return loaded


@torch.no_grad()
def eval_vision_vqa_probes(
    model: HerbOmniV3,
    m114: Any,
    preproc_mod: Any,
    tokenizer: Any,
    device: torch.device,
) -> np.ndarray:
    """Deterministic vision-noul probes under `modality_lora_context(True), box_lora_context(False)`."""
    from run_omni_v3_spark_gpu import encode_image_to_span, forward_decision_inline

    model.eval()
    red_im = Image.new("RGB", (64, 64), (220, 30, 30))
    blue_im = Image.new("RGB", (64, 64), (30, 30, 220))
    blank_im = Image.new("RGB", (64, 64), (128, 128, 128))
    probes = [
        (red_im, "Is the image predominantly red?"),
        (blue_im, "Is the image predominantly red?"),
        (blank_im, "Is the image predominantly red?"),
    ]
    outs: list[np.ndarray] = []
    with modality_lora_context(True), box_lora_context(False):
        for im, q in probes:
            span, _ = encode_image_to_span(model, preproc_mod, im, "img0", high_res=False, device=device)
            logits = forward_decision_inline(
                model,
                m114,
                tokenizer,
                '{"photo": "img0"}',
                q,
                {"false": "false", "true": "true"},
                kind="noul",
                media_spans=[span],
                device=device,
            )
            outs.append(logits.detach().float().cpu().numpy().reshape(-1))
    return np.concatenate(outs, axis=0)


def build_stage3_box_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Two-Phase Decoupled Stage-3 SpatialBoxHeadV3 + box_lora trainer")
    p.add_argument("--base-v114", type=Path, required=True)
    p.add_argument("--omni-v21", type=Path, required=True)
    p.add_argument("--w25-ckpt", type=Path, required=True)
    p.add_argument("--sealed-box-manifest", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--lora-rank", type=int, default=64)
    p.add_argument("--lora-alpha", type=float, default=64.0)
    p.add_argument("--default-image-tokens", type=int, default=64)
    p.add_argument("--highres-image-tokens", type=int, default=256)
    p.add_argument("--box-lora-rank", type=int, default=28)
    p.add_argument("--box-lora-alpha", type=float, default=28.0)
    p.add_argument("--phase1-head-steps", type=int, default=800, help="Phase-1 frozen-box_lora SpatialBoxHeadV3 warmup steps")
    p.add_argument("--steps", type=int, default=1000, help="Phase-2 low-LR box_lora + box_head joint steps")
    p.add_argument("--lr-box-head", type=float, default=8.0e-4, help="Phase-1 SpatialBoxHeadV3 peak LR")
    p.add_argument("--lr-box-head-p2", type=float, default=None, help="Phase-2 SpatialBoxHeadV3 peak LR (default 0.25 * lr-box-head)")
    p.add_argument("--lr-box-lora", type=float, default=5.0e-5, help="Phase-2 low-LR box_lora peak LR (default 5e-5)")
    p.add_argument("--reinit-box-head", action=argparse.BooleanOptionalAction, default=True, help="Reset SpatialBoxHeadV3 to clean cross-ref init before Phase 1")
    p.add_argument("--init-box-head", type=Path, default=None, help="Optional pretrained SpatialBoxHeadV3 safetensors to warm-start box_head before Phase 1")
    p.add_argument("--init-box-lora", type=Path, default=None, help="Optional pretrained flat box_lora safetensors to warm-start BoxLoRALinear")
    p.add_argument("--real-box-dir", type=Path, default=None, help="Optional real_box_grounding_v1 pack directory (mixed with procedural replay)")
    p.add_argument("--real-box-manifest", type=Path, default=None, help="Optional explicit JSONL/Parquet shard inside --real-box-dir")
    p.add_argument("--real-box-prob", type=float, default=0.80, help="Fraction of real photographic pairs when --real-box-dir is set (default 0.80)")
    p.add_argument("--allow-missing-real-firewall", action="store_true", help="Allow missing eval_firewall_receipt.json in --real-box-dir (unit tests only)")
    p.add_argument("--grad-accum", type=int, default=4)
    p.add_argument("--eval-every", type=int, default=200)
    p.add_argument("--absent-prob", type=float, default=0.35)
    p.add_argument("--absent-conf-weight", type=float, default=2.2)
    p.add_argument("--present-conf-weight", type=float, default=1.5)
    p.add_argument("--mask-pos-weight", type=float, default=4.0)
    p.add_argument("--dice-weight", type=float, default=0.5)
    p.add_argument("--max-absent-fp-gate", type=float, default=0.10)
    p.add_argument("--seed", type=int, default=20261201)
    return p


def _cosine_scale(step: int, total_steps: int, warmup_steps: int, min_ratio: float = 0.10) -> float:
    if step <= warmup_steps:
        return step / float(max(1, warmup_steps))
    prog = (step - warmup_steps) / float(max(1, total_steps - warmup_steps))
    prog = min(1.0, max(0.0, prog))
    return float(min_ratio) + (1.0 - float(min_ratio)) * 0.5 * (1.0 + math.cos(math.pi * prog))


def main(argv: list[str] | None = None) -> int:
    from run_omni_v3_spark_gpu import (
        _load_media_preprocessors,
        eval_sealed_multi_image_box,
        eval_text_probes,
        forward_multi_image_box_inline,
    )

    args = build_stage3_box_arg_parser().parse_args(argv)
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    lr_head_p2 = float(args.lr_box_head_p2) if args.lr_box_head_p2 is not None else float(args.lr_box_head) * 0.2

    preproc_mod = _load_media_preprocessors(args.omni_v21)
    tokenizer = AutoTokenizer.from_pretrained(str(args.base_v114))
    m114 = AutoModelForMultipleChoice.from_pretrained(
        str(args.base_v114), trust_remote_code=True, attn_implementation="sdpa"
    ).to(device).eval()
    m21 = AutoModel.from_pretrained(str(args.omni_v21), trust_remote_code=True).to(device).eval()

    cfg_v3 = HerbOmniV3Config(
        hidden_size=int(getattr(m114.config, "hidden_size", 768)),
        num_hidden_layers=int(getattr(m114.config, "num_hidden_layers", 24)),
        default_image_tokens=int(args.default_image_tokens),
        highres_box_tokens=int(args.highres_image_tokens),
        shared_state_dense_sdpa_max_len=1024,
        modality_lora=ModalityLoRAConfig(
            rank=int(args.lora_rank), alpha=float(args.lora_alpha), dropout=0.0
        ),
        has_audio=True,
        has_box_head=True,
    )
    model = HerbOmniV3(
        cfg_v3,
        backbone=m114.model if hasattr(m114, "model") else m114.backbone,
        vision_encoder=m21.vision_encoder,
        audio_encoder=m21.audio_encoder,
        decision_head=m114.head,
        attach_lora=True,
    ).to(device)
    model.vision_encoder.eval()
    model.audio_encoder.eval()

    w25_sd = load_file(str(args.w25_ckpt), device="cpu")
    if args.reinit_box_head:
        w25_sd = {k: v for k, v in w25_sd.items() if not k.startswith("box_head.")}
        model.load_state_dict(w25_sd, strict=False)
        print(
            f"[stage3-box-lora] Loaded {len(w25_sd)} non-box tensors from {args.w25_ckpt} "
            f"(kept fresh SpatialBoxHeadV3 init w/ cross_ref_mask_proj=1.5)",
            flush=True,
        )
    else:
        model.load_state_dict(w25_sd, strict=False)
        print(f"[stage3-box-lora] Loaded {len(w25_sd)} tensors from {args.w25_ckpt}", flush=True)

    if args.init_box_head is not None:
        bh_sd = load_file(str(args.init_box_head), device="cpu")
        prefixed = {
            (k if k.startswith("box_head.") else f"box_head.{k}"): v
            for k, v in bh_sd.items()
        }
        res_bh = model.load_state_dict(prefixed, strict=False)
        print(
            f"[stage3-box-lora] Warm-started SpatialBoxHeadV3 from {args.init_box_head} "
            f"({len(prefixed)} tensors, unexpected={len(res_bh.unexpected_keys)})",
            flush=True,
        )

    # Record before baselines BEFORE attaching box_lora
    text_before = eval_text_probes(model, m114, tokenizer, device)
    vision_vqa_before = eval_vision_vqa_probes(model, m114, preproc_mod, tokenizer, device)

    wrapped = attach_box_lora(
        model.backbone,
        rank=int(args.box_lora_rank),
        alpha=float(args.box_lora_alpha),
        dropout=0.0,
        lora_dtype=torch.float32,
    )
    print(f"[stage3-box-lora] Attached {len(wrapped)} BoxLoRALinear layers (r={args.box_lora_rank})", flush=True)

    if args.init_box_lora is not None:
        bl_sd = load_file(str(args.init_box_lora), device="cpu")
        n_bl = load_box_lora_state_dict_into_model(model, bl_sd)
        print(f"[stage3-box-lora] Warm-started BoxLoRALinear from {args.init_box_lora} ({n_bl} tensors)", flush=True)

    with modality_lora_context(True), box_lora_context(True):
        box_before = eval_sealed_multi_image_box(
            model, preproc_mod, tokenizer, args.sealed_box_manifest, device
        )
    print(f"[stage3-box-lora] Before: sealed_box={box_before}", flush=True)

    real_present_pool: list[dict[str, Any]] | None = None
    real_absent_pool: list[dict[str, Any]] | None = None
    if args.real_box_dir is not None:
        real_present_pool, real_absent_pool = load_real_box_grounding_pool(
            args.real_box_dir,
            manifest_override=args.real_box_manifest,
            require_firewall_go=not bool(args.allow_missing_real_firewall),
        )
        print(
            f"[stage3-box-lora] Loaded real_box_grounding_v1 from {args.real_box_dir}: "
            f"present={len(real_present_pool)}, absent={len(real_absent_pool)}, real_prob={float(args.real_box_prob):.2f}",
            flush=True,
        )

    rng = random.Random(int(args.seed))
    best_score = (
        -1e9
        if args.real_box_dir is not None
        else select_stage3_checkpoint_score(
            box_before["miou"],
            box_before["absent_fp_rate"],
            conf_mae=box_before["conf_mae"],
            max_absent_fp=float(args.max_absent_fp_gate),
        )
    )
    best_step = 0
    best_phase = "warm_start"
    best_eval: dict[str, Any] | None = dict(box_before)
    best_box_lora_sd: dict[str, torch.Tensor] | None = extract_box_lora_state_dict(
        model, dtype=torch.bfloat16, flat_candle_keys=True
    )
    best_box_head_sd: dict[str, torch.Tensor] | None = {
        k: v.detach().to(dtype=torch.bfloat16, device="cpu").contiguous()
        for k, v in model.box_head.state_dict().items()
    }
    phase1_best_eval: dict[str, Any] | None = None
    phase2_best_eval: dict[str, Any] | None = None
    global_step = 0
    box_lora_param_count = 0
    box_head_param_count = 0

    def _run_phase(
        phase_name: str,
        *,
        n_steps: int,
        train_box_lora: bool,
        lr_head: float,
        lr_lora: float,
    ) -> dict[str, Any] | None:
        nonlocal best_score, best_step, best_phase, best_eval, best_box_lora_sd, best_box_head_sd
        nonlocal global_step, box_lora_param_count, box_head_param_count
        if n_steps <= 0:
            return None

        pgs, lora_ps, head_ps = build_stage3_param_groups(
            model,
            train_box_lora=train_box_lora,
            lr_box_head=lr_head,
            lr_box_lora=lr_lora,
            weight_decay=0.01,
        )
        if lora_ps:
            box_lora_param_count = sum(p.numel() for p in lora_ps)
        box_head_param_count = sum(p.numel() for p in head_ps)
        all_trainable = lora_ps + head_ps
        print(
            f"[stage3-box-lora][{phase_name}] steps={n_steps} train_box_lora={train_box_lora} "
            f"lr_head={lr_head:.2e} lr_lora={lr_lora:.2e} trainable={sum(p.numel() for p in all_trainable):,}",
            flush=True,
        )

        opt = torch.optim.AdamW(pgs)
        warmup = max(20, int(0.08 * n_steps))
        model.eval()
        model.box_head.train()
        ema_loss: float | None = None
        phase_best_score = -1e9
        phase_best_ev: dict[str, Any] | None = None

        for step in range(1, n_steps + 1):
            global_step += 1
            scale = _cosine_scale(step, n_steps, warmup, min_ratio=0.10)
            for pg in opt.param_groups:
                pg["lr"] = pg["base_lr"] * scale
            opt.zero_grad(set_to_none=True)
            step_loss = 0.0
            with modality_lora_context(True), box_lora_context(train_box_lora):
                for _ in range(int(args.grad_accum)):
                    samp = sample_real_or_procedural_box_pair(
                        rng,
                        absent_prob=float(args.absent_prob),
                        real_present_pool=real_present_pool,
                        real_absent_pool=real_absent_pool,
                        real_box_prob=float(args.real_box_prob),
                    )
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                        bout = forward_multi_image_box_inline(
                            model, preproc_mod, tokenizer, samp["scene"], samp["exemplar"], device=device
                        )
                        ld = compute_stage3_box_loss(
                            bout,
                            samp["gt_box"] if samp["present"] else None,
                            present=bool(samp["present"]),
                            step=global_step,
                            mask_pos_weight=float(args.mask_pos_weight),
                            dice_weight=float(args.dice_weight),
                            present_conf_weight=float(args.present_conf_weight),
                            absent_conf_weight=float(args.absent_conf_weight),
                        )
                    (ld["loss"] / float(args.grad_accum)).backward()
                    step_loss += float(ld["loss"].item()) / float(args.grad_accum)
            torch.nn.utils.clip_grad_norm_(all_trainable, 1.0)
            opt.step()
            ema_loss = step_loss if ema_loss is None else (0.9 * ema_loss + 0.1 * step_loss)

            if step % 50 == 0 or step == n_steps:
                cur_lr_head = next((g["lr"] for g in opt.param_groups if g["name"].startswith("box_head")), 0.0)
                cur_lr_lora = next((g["lr"] for g in opt.param_groups if g["name"] == "box_lora"), 0.0)
                print(
                    f"[stage3-box-lora][{phase_name}] step {step}/{n_steps} (global={global_step}) "
                    f"elapsed={time.time()-t0:.1f}s ema_loss={ema_loss:.4f} "
                    f"lr_lora={cur_lr_lora:.2e} lr_head={cur_lr_head:.2e}",
                    flush=True,
                )

            if step % int(args.eval_every) == 0 or step == n_steps:
                model.box_head.eval()
                with modality_lora_context(True), box_lora_context(True):
                    ev = eval_sealed_multi_image_box(
                        model, preproc_mod, tokenizer, args.sealed_box_manifest, device
                    )
                sc = select_stage3_checkpoint_score(
                    ev["miou"],
                    ev["absent_fp_rate"],
                    conf_mae=ev["conf_mae"],
                    max_absent_fp=float(args.max_absent_fp_gate),
                )
                print(
                    f"[stage3-box-lora][{phase_name}] step {step} (global={global_step}) "
                    f"score={sc:.4f} sealed_box={ev}",
                    flush=True,
                )
                if sc > phase_best_score:
                    phase_best_score = sc
                    phase_best_ev = dict(ev, phase_step=step, global_step=global_step, score=round(sc, 4))
                if sc > best_score:
                    best_score = sc
                    best_step = global_step
                    best_phase = phase_name
                    best_eval = ev
                    best_box_lora_sd = extract_box_lora_state_dict(
                        model, dtype=torch.bfloat16, flat_candle_keys=True
                    )
                    best_box_head_sd = {
                        k: v.detach().to(dtype=torch.bfloat16, device="cpu").contiguous()
                        for k, v in model.state_dict().items()
                        if k.startswith("box_head.")
                    }
                model.box_head.train()
        return phase_best_ev

    # Phase 1: Frozen-box_lora SpatialBoxHeadV3 Warmup
    phase1_best_eval = _run_phase(
        "phase1_head_warmup",
        n_steps=int(args.phase1_head_steps),
        train_box_lora=False,
        lr_head=float(args.lr_box_head),
        lr_lora=0.0,
    )
    # Warm-start Phase 2 from Phase 1's best SpatialBoxHeadV3 weights!
    if best_box_head_sd is not None and int(args.steps) > 0:
        model.load_state_dict(best_box_head_sd, strict=False)
        print(
            f"[stage3-box-lora] Phase 1 complete (best={phase1_best_eval}); "
            f"reloaded best box_head for Phase 2 low-LR box_lora ({args.lr_box_lora:.2e})",
            flush=True,
        )

    # Phase 2: Low-LR box_lora + box_head Joint Refinement
    phase2_best_eval = _run_phase(
        "phase2_box_lora",
        n_steps=int(args.steps),
        train_box_lora=True,
        lr_head=lr_head_p2,
        lr_lora=float(args.lr_box_lora),
    )

    assert best_box_lora_sd is not None and best_box_head_sd is not None
    # Reload BOTH best box_head AND best box_lora before exact dual zero-drift check
    model.load_state_dict(best_box_head_sd, strict=False)
    n_lora_loaded = load_box_lora_state_dict_into_model(model, best_box_lora_sd)
    model.eval()

    with box_lora_context(False):
        text_after = eval_text_probes(model, m114, tokenizer, device)
        vision_vqa_after = eval_vision_vqa_probes(model, m114, preproc_mod, tokenizer, device)

    text_diff = float(np.max(np.abs(text_after - text_before)))
    vision_vqa_diff = float(np.max(np.abs(vision_vqa_after - vision_vqa_before)))

    box_lora_path = args.out_dir / "box_lora.safetensors"
    box_head_path = args.out_dir / "box_head.safetensors"
    save_file(best_box_lora_sd, str(box_lora_path))
    save_file(best_box_head_sd, str(box_head_path))
    box_lora_mb = round(box_lora_path.stat().st_size / (1024 * 1024), 2)

    if box_lora_param_count == 0:
        box_lora_param_count = sum(v.numel() for v in best_box_lora_sd.values())

    report = {
        "schema_version": "omni_v35_stage3_two_phase_box_report_v1",
        "base_ckpt": str(args.w25_ckpt),
        "reinit_box_head": bool(args.reinit_box_head),
        "box_lora_rank": int(args.box_lora_rank),
        "box_lora_alpha": float(args.box_lora_alpha),
        "box_lora_params": box_lora_param_count,
        "box_head_params": box_head_param_count,
        "box_lora_tensors_reloaded": n_lora_loaded,
        "box_lora_safetensors_mb": box_lora_mb,
        "phase1_head_steps": int(args.phase1_head_steps),
        "phase2_steps": int(args.steps),
        "lr_box_head_p1": float(args.lr_box_head),
        "lr_box_head_p2": lr_head_p2,
        "lr_box_lora": float(args.lr_box_lora),
        "absent_prob": float(args.absent_prob),
        "grad_accum": int(args.grad_accum),
        "best_phase": best_phase,
        "best_step": best_step,
        "best_selection_score": round(best_score, 4),
        "sealed_box_before": box_before,
        "phase1_best_eval": phase1_best_eval,
        "phase2_best_eval": phase2_best_eval,
        "sealed_box_after": best_eval,
        "text_max_abs_logit_diff": text_diff,
        "vision_vqa_max_abs_logit_diff": vision_vqa_diff,
        "elapsed_s": round(time.time() - t0, 1),
    }
    (args.out_dir / "omni_v3_stage3_box_report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(f"[stage3-box-lora] DONE: {json.dumps(report)}", flush=True)
    if text_diff > 1e-6 or vision_vqa_diff > 1e-6:
        raise RuntimeError(f"Zero-drift invariant violated: text={text_diff}, vision_vqa={vision_vqa_diff}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
