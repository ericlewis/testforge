"""Sealed Multi-Image Cross-Reference `box` Grounding Benchmark & Scorer.

Generates deterministic, held-out synthetic scene + exemplar image pairs (e.g., finding a
specific symbol/badge/product exemplar `<ref>` inside a cluttered multi-object `<scene>`)
with exact normalized `[top, left, bottom, right]` ground-truth bounding boxes, hard
near-duplicate visual distractors, scale/aspect jitter, and absent-target negative controls.

Provides pure-NumPy/PIL evaluation scoring:
  - `Acc@50` (IoU >= 0.50), `Acc@75` (IoU >= 0.75), `PointAcc` (predicted center inside GT box),
  - `mIoU`, `conf_mae` (calibration error of box confidence vs Acc@50),
  - `absent_fp_rate` (fraction of target-absent scenes where predicted confidence >= 0.50).
"""

from __future__ import annotations

import hashlib
import json
import math
import random
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
from PIL import Image, ImageDraw


@dataclass(frozen=True)
class MultiImageBoxCase:
    case_id: str
    split: str
    category: str  # "symbol_in_shelf" | "badge_in_grid" | "colored_shape_clutter" | "absent_target"
    scene_path: str
    exemplar_path: str
    state: str
    instructions: str
    present: bool
    gt_box: list[float] | None  # [top, left, bottom, right] normalized in [0, 1]
    distractor_boxes: list[list[float]]
    difficulty: str  # "easy" | "hard_distractor" | "small_scale" | "absent"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


_PALETTE = [
    ("red", (212, 62, 46)),
    ("blue", (42, 108, 188)),
    ("green", (38, 148, 92)),
    ("amber", (222, 154, 34)),
    ("purple", (134, 72, 178)),
    ("teal", (28, 146, 152)),
    ("slate", (74, 88, 104)),
    ("coral", (232, 108, 72)),
]

_SHAPES = ("diamond", "triangle", "circle", "cross", "hexagon", "stripe_box", "ring", "bottle")


def _draw_emblem(
    draw: ImageDraw.ImageDraw,
    box: tuple[int, int, int, int],
    shape: str,
    fg: tuple[int, int, int],
    accent: tuple[int, int, int],
) -> None:
    x0, y0, x1, y1 = box
    cx, cy = (x0 + x1) // 2, (y0 + y1) // 2
    w, h = max(4, x1 - x0), max(4, y1 - y0)
    pad = max(2, min(w, h) // 8)

    # Light card backdrop
    draw.rectangle([x0, y0, x1, y1], fill=(248, 247, 242), outline=(185, 182, 172), width=2)

    ix0, iy0, ix1, iy1 = x0 + pad, y0 + pad, x1 - pad, y1 - pad
    if shape == "diamond":
        draw.polygon([(cx, iy0), (ix1, cy), (cx, iy1), (ix0, cy)], fill=fg, outline=accent)
    elif shape == "triangle":
        draw.polygon([(cx, iy0), (ix1, iy1), (ix0, iy1)], fill=fg, outline=accent)
    elif shape == "circle":
        draw.ellipse([ix0, iy0, ix1, iy1], fill=fg, outline=accent, width=2)
    elif shape == "ring":
        draw.ellipse([ix0, iy0, ix1, iy1], fill=fg, outline=accent, width=2)
        in_p = max(2, min(w, h) // 4)
        draw.ellipse([x0 + in_p, y0 + in_p, x1 - in_p, y1 - in_p], fill=(248, 247, 242))
    elif shape == "cross":
        t = max(3, min(w, h) // 5)
        draw.rectangle([cx - t, iy0, cx + t, iy1], fill=fg)
        draw.rectangle([ix0, cy - t, ix1, cy + t], fill=fg)
        draw.ellipse([cx - t // 2, cy - t // 2, cx + t // 2, cy + t // 2], fill=accent)
    elif shape == "hexagon":
        rx, ry = (ix1 - ix0) / 2.0, (iy1 - iy0) / 2.0
        pts = [
            (cx + rx * math.cos(math.radians(60 * k)), cy + ry * math.sin(math.radians(60 * k)))
            for k in range(6)
        ]
        draw.polygon(pts, fill=fg, outline=accent)
    elif shape == "stripe_box":
        draw.rectangle([ix0, iy0, ix1, iy1], fill=fg)
        mid_h = max(3, (iy1 - iy0) // 4)
        draw.rectangle([ix0, cy - mid_h // 2, ix1, cy + mid_h // 2], fill=accent)
    elif shape == "bottle":
        bw = max(4, (ix1 - ix0) // 3)
        neck_h = max(4, (iy1 - iy0) // 3)
        draw.rectangle([cx - bw // 2, iy0, cx + bw // 2, iy0 + neck_h], fill=accent)
        draw.rectangle([ix0 + bw // 3, iy0 + neck_h, ix1 - bw // 3, iy1], fill=fg)
        draw.rectangle([ix0 + bw // 2, cy, ix1 - bw // 2, cy + max(4, neck_h // 2)], fill=(250, 248, 240))


def _boxes_overlap(a: tuple[int, int, int, int], b: tuple[int, int, int, int], margin: int = 8) -> bool:
    return not (a[2] + margin <= b[0] or b[2] + margin <= a[0] or a[3] + margin <= b[1] or b[3] + margin <= a[1])


def generate_multi_image_box_suite(
    out_dir: str | Path,
    *,
    n_present: int = 120,
    n_absent: int = 30,
    seed: int = 20261201,
    split: str = "sealed_v1",
) -> list[MultiImageBoxCase]:
    """Generates a deterministic held-out multi-image cross-reference box benchmark on disk."""
    rng = random.Random(seed)
    root = Path(out_dir)
    img_dir = root / "images"
    img_dir.mkdir(parents=True, exist_ok=True)

    cases: list[MultiImageBoxCase] = []
    total = n_present + n_absent

    for idx in range(total):
        is_present = idx < n_present
        if not is_present:
            difficulty = "absent"
            category = "absent_target"
        elif idx % 3 == 0:
            difficulty = "easy"
            category = "badge_in_grid"
        elif idx % 3 == 1:
            difficulty = "hard_distractor"
            category = "symbol_in_shelf"
        else:
            difficulty = "small_scale"
            category = "colored_shape_clutter"

        w, h = (640, 420) if idx % 2 == 0 else (512, 512)
        bg_val = rng.randint(218, 236)
        scene = Image.new("RGB", (w, h), (bg_val, bg_val - 2, bg_val - 6))
        sdraw = ImageDraw.Draw(scene)

        # Draw shelf lines for realism
        if category in ("symbol_in_shelf", "absent_target"):
            for sy in range(h // 3, h, h // 3):
                sdraw.line([(12, sy), (w - 12, sy)], fill=(155, 148, 138), width=4)

        # Pick target emblem (shape, fg, accent)
        t_shape = rng.choice(_SHAPES)
        fg_idx = rng.randrange(len(_PALETTE))
        acc_idx = (fg_idx + rng.randint(1, len(_PALETTE) - 1)) % len(_PALETTE)
        _, t_fg = _PALETTE[fg_idx]
        _, t_acc = _PALETTE[acc_idx]

        # Render standalone exemplar image (different canvas size/scale than in scene)
        ex_sz = rng.choice([128, 160, 192])
        exemplar = Image.new("RGB", (ex_sz, ex_sz), (242, 242, 238))
        edraw = ImageDraw.Draw(exemplar)
        _draw_emblem(edraw, (12, 12, ex_sz - 12, ex_sz - 12), t_shape, t_fg, t_acc)

        # Place target + distractors in scene without overlap
        placed: list[tuple[int, int, int, int]] = []
        gt_box_norm: list[float] | None = None
        distractor_norm: list[list[float]] = []

        if difficulty == "small_scale":
            obj_min, obj_max = 46, 68
            n_dist = rng.randint(6, 9)
        elif difficulty == "hard_distractor":
            obj_min, obj_max = 68, 96
            n_dist = rng.randint(5, 8)
        else:
            obj_min, obj_max = 76, 108
            n_dist = rng.randint(4, 6)

        def _place_rect() -> tuple[int, int, int, int] | None:
            for _ in range(80):
                ow = rng.randint(obj_min, obj_max)
                oh = int(ow * rng.uniform(0.85, 1.15))
                x0 = rng.randint(16, max(17, w - ow - 16))
                y0 = rng.randint(16, max(17, h - oh - 16))
                cand = (x0, y0, x0 + ow, y0 + oh)
                if all(not _boxes_overlap(cand, p, margin=10) for p in placed):
                    placed.append(cand)
                    return cand
            return None

        if is_present:
            t_rect = _place_rect()
            assert t_rect is not None
            _draw_emblem(sdraw, t_rect, t_shape, t_fg, t_acc)
            gt_box_norm = [
                round(t_rect[1] / h, 5),
                round(t_rect[0] / w, 5),
                round(t_rect[3] / h, 5),
                round(t_rect[2] / w, 5),
            ]

        for d_i in range(n_dist):
            d_rect = _place_rect()
            if d_rect is None:
                break
            # Hard distractor: share either shape OR primary color (never both!)
            if difficulty == "hard_distractor" and d_i % 2 == 0:
                d_shape = t_shape
                d_fg = _PALETTE[(fg_idx + 1 + (d_i % (len(_PALETTE) - 1))) % len(_PALETTE)][1]
                d_acc = t_acc
            else:
                other_shapes = [s for s in _SHAPES if s != t_shape]
                d_shape = rng.choice(other_shapes)
                d_fg = t_fg if (difficulty == "hard_distractor" and d_i % 2 == 1) else rng.choice(_PALETTE)[1]
                d_acc = rng.choice(_PALETTE)[1]
            _draw_emblem(sdraw, d_rect, d_shape, d_fg, d_acc)
            distractor_norm.append(
                [
                    round(d_rect[1] / h, 5),
                    round(d_rect[0] / w, 5),
                    round(d_rect[3] / h, 5),
                    round(d_rect[2] / w, 5),
                ]
            )

        cid = f"mib_{split}_{idx:04d}"
        sc_path = img_dir / f"{cid}_scene.png"
        ex_path = img_dir / f"{cid}_ref.png"
        scene.save(sc_path)
        exemplar.save(ex_path)

        cases.append(
            MultiImageBoxCase(
                case_id=cid,
                split=split,
                category=category,
                scene_path=str(sc_path),
                exemplar_path=str(ex_path),
                state="<scene_image>",
                instructions="Locate the item matching <ref_exemplar> inside <scene_image>.",
                present=is_present,
                gt_box=gt_box_norm,
                distractor_boxes=distractor_norm,
                difficulty=difficulty,
            )
        )

    manifest_path = root / f"manifest_{split}.jsonl"
    payload = "\n".join(json.dumps(c.to_dict(), sort_keys=True) for c in cases) + "\n"
    manifest_path.write_text(payload, encoding="utf-8")
    sha_path = root / f"manifest_{split}.sha256"
    sha_path.write_text(hashlib.sha256(payload.encode("utf-8")).hexdigest() + "\n", encoding="utf-8")
    return cases


def compute_box_iou(a: Sequence[float], b: Sequence[float]) -> float:
    """Computes IoU for normalized `[top, left, bottom, right]` boxes."""
    top = max(float(a[0]), float(b[0]))
    left = max(float(a[1]), float(b[1]))
    bottom = min(float(a[2]), float(b[2]))
    right = min(float(a[3]), float(b[3]))
    inter = max(0.0, bottom - top) * max(0.0, right - left)
    area_a = max(0.0, float(a[2]) - float(a[0])) * max(0.0, float(a[3]) - float(a[1]))
    area_b = max(0.0, float(b[2]) - float(b[0])) * max(0.0, float(b[3]) - float(b[1]))
    union = area_a + area_b - inter
    return float(inter / union) if union > 1e-12 else 0.0


def point_in_box(pred: Sequence[float], gt: Sequence[float]) -> bool:
    cy = 0.5 * (float(pred[0]) + float(pred[2]))
    cx = 0.5 * (float(pred[1]) + float(pred[3]))
    return (float(gt[0]) <= cy <= float(gt[2])) and (float(gt[1]) <= cx <= float(gt[3]))


def score_multi_image_box_predictions(
    cases: Sequence[Mapping[str, Any]],
    predictions_by_id: Mapping[str, Mapping[str, Any]],
    *,
    absent_conf_threshold: float = 0.50,
) -> dict[str, Any]:
    """Scores multi-image cross-reference box predictions against sealed ground truth."""
    ious: list[float] = []
    acc50: list[float] = []
    acc75: list[float] = []
    pt_hits: list[float] = []
    conf_errs: list[float] = []
    distractor_hits: list[float] = []
    absent_fps: list[float] = []
    by_diff: dict[str, dict[str, list[float]]] = {}

    for c in cases:
        cid = str(c["case_id"])
        pred = predictions_by_id.get(cid)
        diff = str(c.get("difficulty", "unknown"))
        if c["present"]:
            gt = c["gt_box"]
            if pred is None or not pred.get("box"):
                iou, a50, a75, pt, conf = 0.0, 0.0, 0.0, 0.0, 0.0
                hit_dist = 0.0
            else:
                pbox = pred["box"]
                conf = float(pred.get("confidence", 0.0))
                iou = compute_box_iou(pbox, gt)
                a50 = 1.0 if iou >= 0.50 else 0.0
                a75 = 1.0 if iou >= 0.75 else 0.0
                pt = 1.0 if point_in_box(pbox, gt) else 0.0
                hit_dist = 1.0 if (
                    a50 == 0.0
                    and any(compute_box_iou(pbox, db) >= 0.50 for db in c.get("distractor_boxes", ()))
                ) else 0.0
            ious.append(iou)
            acc50.append(a50)
            acc75.append(a75)
            pt_hits.append(pt)
            conf_errs.append(abs(conf - a50))
            distractor_hits.append(hit_dist)
            grp = by_diff.setdefault(diff, {"iou": [], "acc50": [], "pt": []})
            grp["iou"].append(iou)
            grp["acc50"].append(a50)
            grp["pt"].append(pt)
        else:
            conf = float(pred.get("confidence", 0.0)) if pred is not None else 0.0
            absent_fps.append(1.0 if conf >= absent_conf_threshold else 0.0)

    def _mean(xs: Sequence[float]) -> float:
        return round(float(np.mean(xs)), 4) if xs else 0.0

    return {
        "n_present": len(ious),
        "n_absent": len(absent_fps),
        "acc50": _mean(acc50),
        "acc75": _mean(acc75),
        "point_acc": _mean(pt_hits),
        "miou": _mean(ious),
        "distractor_confusion_rate": _mean(distractor_hits),
        "conf_mae": _mean(conf_errs),
        "absent_fp_rate": _mean(absent_fps),
        "by_difficulty": {
            k: {"n": len(v["iou"]), "acc50": _mean(v["acc50"]), "point_acc": _mean(v["pt"]), "miou": _mean(v["iou"])}
            for k, v in sorted(by_diff.items())
        },
    }
