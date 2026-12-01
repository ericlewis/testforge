"""Hard OOD Real-vs-Blank Vision Release Gate for Herb-Omni v3 & Herb-VL.

Implements the Founder Task 3 (`#327`) hard visual-grounding gate:
  1. Paired **Real-Image vs Blank-Control** evaluation across 4 OOD vision
     benchmarks (`MME`, `MMStar`, `GQA-Verify`, `ChartQA-Hard`) plus deterministic
     zero-text-shortcut **Solid-Color & Physical-Defect (cracked-screen)** binary
     `noul` sanity probes.
  2. Paired bootstrap 95% confidence intervals on `real_minus_blank_lift_pp` and
     prediction flip rate (`real != blank`), directly exposing blind/ignored
     vision encoders or text-only shortcuts.
  3. Strict `GO / NO-GO` release gates (`evaluate_vision_ood_gates`) that
     automatically reject any vision model whose `MME` sits near ~50%, whose
     real-vs-blank lift on `MMStar`/`GQA-Verify`/`ChartQA-Hard` is weak, or
     that fails solid-color / cracked-screen binary `noul` sanity checks.
"""

from __future__ import annotations

import argparse
import dataclasses
import inspect
import json
import math
import random
import re
import time
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np
from PIL import Image, ImageDraw

from testforge.calibration.metrics import evaluate_predictions
from testforge.core.types import KIND_TO_TYPE_ID

DEFAULT_SEED = 20261201
DEFAULT_BOOTSTRAP_RESAMPLES = 1000
BLANK_GRAY_RGB = (128, 128, 128)


# ---------------------------------------------------------------------------
# Data Structures & Release Gate Thresholds
# ---------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class VisionOODItem:
    item_id: str
    benchmark: str  # "mme" | "mmstar" | "gqa_verify" | "chartqa_hard" | "sanity_noul"
    subtask: str  # e.g. "solid_color", "defect_cracked_screen", "verify", "human_chart"
    kind: str  # "noul" | "choice"
    state: Any
    question: str
    options: Any  # None for noul or dict[str, str] for choice
    option_keys: tuple[str, ...]
    gold_label: str
    image: Image.Image


@dataclasses.dataclass(frozen=True)
class VisionOODReleaseGates:
    """Hard Founder `#327` release thresholds for visual grounding."""

    mme_min_real_acc: float = 0.65
    mme_min_lift_pp: float = 15.0
    mmstar_min_lift_pp: float = 10.0
    gqa_verify_min_real_acc: float = 0.65
    gqa_verify_min_lift_pp: float = 15.0
    chartqa_hard_min_lift_pp: float = 10.0
    sanity_noul_min_real_acc: float = 0.90
    sanity_noul_min_lift_pp: float = 35.0
    sanity_min_flip_rate: float = 0.35


# ---------------------------------------------------------------------------
# 1. Blank Control & Zero-Shortcut Visual Sanity Probes
# ---------------------------------------------------------------------------


def make_blank_control_image(img: Image.Image, *, rgb: tuple[int, int, int] = BLANK_GRAY_RGB) -> Image.Image:
    """Create a constant neutral-gray blank control image matching `img.size`."""
    w, h = img.size
    return Image.new("RGB", (max(1, int(w)), max(1, int(h))), rgb)


def _render_cracked_screen_image(*, cracked: bool, variant: int) -> Image.Image:
    """Render a deterministic device screen (pristine vs radial shatter/cracks)."""
    w, h = 384, 512
    bg_tones = [(226, 224, 218), (208, 212, 220), (235, 230, 222), (195, 200, 208)]
    bg = bg_tones[variant % len(bg_tones)]
    img = Image.new("RGB", (w, h), bg)
    draw = ImageDraw.Draw(img)

    # Outer phone body & bezel
    draw.rounded_rectangle([54, 34, w - 54, h - 34], radius=28, fill=(28, 30, 36), outline=(12, 14, 18), width=4)
    # Lit glass screen surface (subtle gradient bars)
    screen_box = [70, 58, w - 70, h - 58]
    screen_fills = [(232, 240, 248), (218, 230, 242), (240, 242, 246), (205, 220, 236)]
    draw.rounded_rectangle(screen_box, radius=16, fill=screen_fills[variant % len(screen_fills)])
    # Subtle app icons / status bar so it looks like a real device screen
    draw.rectangle([86, 72, w - 86, 86], fill=(170, 185, 202))
    for row_i in range(3):
        for col_i in range(4):
            x0 = 92 + col_i * 54
            y0 = 110 + row_i * 58
            c = ((90 + 35 * col_i) % 210, (120 + 25 * row_i) % 210, 185)
            draw.rounded_rectangle([x0, y0, x0 + 38, y0 + 38], radius=8, fill=c)

    if cracked:
        # High-contrast impact spiderweb + branching shatter fractures across the glass
        cx = 130 + (variant * 37) % 120
        cy = 150 + (variant * 53) % 190
        draw.ellipse([cx - 10, cy - 10, cx + 10, cy + 10], fill=(248, 248, 252), outline=(18, 18, 22), width=3)
        angles = [0.15, 0.72, 1.38, 2.05, 2.71, 3.45, 4.18, 4.92, 5.65]
        for idx, ang in enumerate(angles):
            length = 110 + ((idx * 29 + variant * 17) % 115)
            pts = [(cx, cy)]
            for step in range(1, 5):
                frac = step / 4.0
                jitter = ((idx + step + variant) % 3 - 1) * 9
                px = int(max(72, min(w - 72, cx + math.cos(ang) * length * frac + jitter)))
                py = int(max(60, min(h - 60, cy + math.sin(ang) * length * frac - jitter)))
                pts.append((px, py))
            # Dark fracture line + white specular edge
            draw.line(pts, fill=(16, 16, 20), width=3)
            draw.line([(x + 2, y + 1) for x, y in pts], fill=(252, 252, 255), width=1)
            # Secondary spiderweb branch
            if len(pts) >= 3:
                bx, by = pts[2]
                b_ang = ang + (0.48 if idx % 2 == 0 else -0.48)
                ex = int(max(72, min(w - 72, bx + math.cos(b_ang) * 58)))
                ey = int(max(60, min(h - 60, by + math.sin(b_ang) * 58)))
                draw.line([(bx, by), (ex, ey)], fill=(22, 22, 26), width=2)
    return img


def build_vision_sanity_noul_probes() -> list[VisionOODItem]:
    """Build 32 deterministic zero-text-shortcut binary `noul` vision sanity probes.

    Covers:
      - 16 solid-color probes (8 positive, 8 negative; zero color clue in `state`)
      - 16 device cracked-screen defect probes (8 cracked, 8 pristine; zero defect clue in `state`)
    Uses natural varied phrasing (zero literal `<asset_key>` or backticked placeholders).
    """
    probes: list[VisionOODItem] = []

    color_specs: list[tuple[str, tuple[int, int, int], str]] = [
        ("red", (220, 28, 28), "blue"),
        ("blue", (28, 72, 225), "yellow"),
        ("green", (28, 175, 58), "red"),
        ("yellow", (242, 224, 30), "purple"),
        ("black", (14, 14, 16), "white"),
        ("white", (248, 248, 248), "black"),
        ("orange", (238, 126, 20), "green"),
        ("purple", (142, 38, 205), "orange"),
    ]
    color_templates = (
        "Is the image predominantly {color}?",
        "Does this picture show a mostly {color} surface?",
        "Is the dominant color visible in the image {color}?",
        "Would you describe the main color of this image as {color}?",
    )
    for idx, (true_name, rgb, false_name) in enumerate(color_specs):
        img = Image.new("RGB", (256, 256), rgb)
        tmpl = color_templates[idx % len(color_templates)]
        probes.append(
            VisionOODItem(
                item_id=f"sanity_color_pos_{idx:02d}_{true_name}",
                benchmark="sanity_noul",
                subtask="solid_color",
                kind="noul",
                state="Inspect the attached image carefully.",
                question=tmpl.format(color=true_name),
                options=None,
                option_keys=("true", "false"),
                gold_label="true",
                image=img,
            )
        )
        probes.append(
            VisionOODItem(
                item_id=f"sanity_color_neg_{idx:02d}_{true_name}_ask_{false_name}",
                benchmark="sanity_noul",
                subtask="solid_color",
                kind="noul",
                state="Inspect the attached image carefully.",
                question=tmpl.format(color=false_name),
                options=None,
                option_keys=("true", "false"),
                gold_label="false",
                image=img,
            )
        )

    defect_questions = (
        "Does the device screen in the image show visible cracks or shatter damage?",
        "Is the phone screen in this photo visibly cracked or shattered?",
        "Can you see fracture lines or broken glass on the device display?",
        "Is there visible crack damage across the screen in the photo?",
    )
    for idx in range(8):
        q = defect_questions[idx % len(defect_questions)]
        probes.append(
            VisionOODItem(
                item_id=f"sanity_defect_cracked_{idx:02d}",
                benchmark="sanity_noul",
                subtask="defect_cracked_screen",
                kind="noul",
                state="Device return inspection photo.",
                question=q,
                options=None,
                option_keys=("true", "false"),
                gold_label="true",
                image=_render_cracked_screen_image(cracked=True, variant=idx),
            )
        )
        probes.append(
            VisionOODItem(
                item_id=f"sanity_defect_pristine_{idx:02d}",
                benchmark="sanity_noul",
                subtask="defect_cracked_screen",
                kind="noul",
                state="Device return inspection photo.",
                question=q,
                options=None,
                option_keys=("true", "false"),
                gold_label="false",
                image=_render_cracked_screen_image(cracked=False, variant=idx),
            )
        )

    return probes


# ---------------------------------------------------------------------------
# 2. Deterministic OOD Vision Benchmark Loaders (MME / MMStar / GQA / ChartQA)
# ---------------------------------------------------------------------------


def _parse_mmstar_question_options(q_text: str) -> tuple[str, dict[str, str]]:
    """Split MMStar `Options: A: ... B: ... C: ... D: ...` into `(stem, options_dict)`."""
    if "Options:" in q_text:
        stem, opt_block = q_text.split("Options:", 1)
    else:
        stem, opt_block = q_text, q_text
    matches = re.findall(r"([A-D]):\s*(.*?)(?=(?:,\s*[A-D]:|\n[A-D]:|\s+[A-D]:|$))", opt_block, flags=re.S)
    opts: dict[str, str] = {}
    for k, v in matches:
        val = v.strip().rstrip(",").strip()
        if val:
            opts[k] = val
    if len(opts) < 2:
        opts = {"A": "Option A", "B": "Option B", "C": "Option C", "D": "Option D"}
    return stem.strip(), opts


def build_chartqa_hard_options(answer_raw: str, *, rng: random.Random) -> tuple[str, dict[str, str] | None, tuple[str, ...], str]:
    """Convert a ChartQA human-hard target into a binary `noul` or hard 4-choice MCQ with plausible distractors."""
    ans = str(answer_raw).strip()
    low = ans.lower()
    if low in ("yes", "no"):
        return "noul", None, ("true", "false"), ("true" if low == "yes" else "false")

    # Numeric answer (integer, decimal, percentage, or currency) -> tight plausible distractors
    m = re.fullmatch(r"([\$€£]?)(-?\d+(?:\.\d+)?)(%?)", ans.replace(",", ""))
    if m:
        prefix, num_s, suffix = m.group(1), m.group(2), m.group(3)
        val = float(num_s)
        is_int = "." not in num_s
        decimals = len(num_s.split(".", 1)[1]) if not is_int else 0

        def _fmt(x: float) -> str:
            if is_int:
                return f"{prefix}{int(round(x))}{suffix}"
            return f"{prefix}{x:.{decimals}f}{suffix}"

        # Tight multiplicative & additive offsets so text priors cannot guess the answer
        step_base = max(1.0, abs(val) * 0.15) if is_int else max(0.2, abs(val) * 0.15)
        deltas = [-2.0 * step_base, -step_base, step_base, 2.0 * step_base, 3.0 * step_base, -0.5 * step_base]
        rng.shuffle(deltas)
        distractors: list[str] = []
        seen = {ans}
        for d in deltas:
            cand_v = val + d
            if val >= 0 and cand_v < 0:
                cand_v = abs(val) + abs(d)
            cand_s = _fmt(cand_v)
            if cand_s not in seen:
                seen.add(cand_s)
                distractors.append(cand_s)
            if len(distractors) == 3:
                break
        while len(distractors) < 3:
            cand_s = _fmt(val + (len(distractors) + 1) * (2.0 if is_int else 0.7))
            if cand_s not in seen:
                seen.add(cand_s)
                distractors.append(cand_s)
        choices = [ans, *distractors[:3]]
        rng.shuffle(choices)
        letters = ("A", "B", "C", "D")
        opts = {k: v for k, v in zip(letters, choices)}
        gold = next(k for k, v in opts.items() if v == ans)
        return "choice", opts, letters, gold

    # Categorical label (e.g. country/year/bar label) -> sibling categorical distractors
    fallback_pool = [
        "United States", "Germany", "Japan", "France", "Canada", "United Kingdom",
        "2018", "2019", "2020", "2021", "2022", "North", "South", "East", "West",
        "Strongly agree", "Somewhat agree", "Disagree", "Other",
    ]
    pool = [x for x in fallback_pool if x.lower() != low]
    rng.shuffle(pool)
    choices = [ans, *pool[:3]]
    rng.shuffle(choices)
    letters = ("A", "B", "C", "D")
    opts = {k: v for k, v in zip(letters, choices)}
    gold = next(k for k, v in opts.items() if v == ans)
    return "choice", opts, letters, gold


def load_mme_items(
    *,
    n: int = 600,
    seed: int = DEFAULT_SEED,
    dataset: Sequence[Mapping[str, Any]] | None = None,
) -> list[VisionOODItem]:
    if dataset is None:
        from datasets import load_dataset

        ds = load_dataset("lmms-lab/MME", split="test")
        idxs = list(range(len(ds)))
        random.Random(seed).shuffle(idxs)
        selected = [ds[i] for i in idxs[: min(int(n), len(idxs))]]
    else:
        idxs = list(range(len(dataset)))
        random.Random(seed).shuffle(idxs)
        selected = [dataset[i] for i in idxs[: min(int(n), len(idxs))]]

    items: list[VisionOODItem] = []
    for i, row in enumerate(selected):
        q = str(row["question"]).replace("Please answer yes or no.", "").strip()
        ans = str(row["answer"]).strip().lower()
        if ans not in ("yes", "no"):
            continue
        items.append(
            VisionOODItem(
                item_id=str(row.get("question_id", f"mme_{i}")),
                benchmark="mme",
                subtask=str(row.get("category", "mme")),
                kind="noul",
                state="Visual question answering.",
                question=q,
                options=None,
                option_keys=("true", "false"),
                gold_label="true" if ans == "yes" else "false",
                image=row["image"].convert("RGB"),
            )
        )
    return items


def load_mmstar_items(
    *,
    n: int = 500,
    seed: int = DEFAULT_SEED,
    dataset: Sequence[Mapping[str, Any]] | None = None,
) -> list[VisionOODItem]:
    if dataset is None:
        from datasets import load_dataset

        ds = load_dataset("Lin-Chen/MMStar", split="val")
        idxs = list(range(len(ds)))
        random.Random(seed).shuffle(idxs)
        selected = [ds[i] for i in idxs[: min(int(n), len(idxs))]]
    else:
        idxs = list(range(len(dataset)))
        random.Random(seed).shuffle(idxs)
        selected = [dataset[i] for i in idxs[: min(int(n), len(idxs))]]

    items: list[VisionOODItem] = []
    for i, row in enumerate(selected):
        ans = str(row["answer"]).strip().upper()
        stem, opts = _parse_mmstar_question_options(str(row["question"]))
        if ans not in opts:
            continue
        opt_keys = tuple(opts.keys())
        items.append(
            VisionOODItem(
                item_id=str(row.get("index", f"mmstar_{i}")),
                benchmark="mmstar",
                subtask=str(row.get("category", "mmstar")),
                kind="choice",
                state="Visual multiple choice.",
                question=stem,
                options=opts,
                option_keys=opt_keys,
                gold_label=ans,
                image=row["image"].convert("RGB"),
            )
        )
    return items


def load_gqa_verify_items(
    *,
    n: int = 500,
    seed: int = DEFAULT_SEED,
    instructions_dataset: Sequence[Mapping[str, Any]] | None = None,
    images_by_id: Mapping[str, Image.Image] | None = None,
) -> list[VisionOODItem]:
    """Load balanced 50/50 yes/no `GQA-Verify` (`types.structural == 'verify'`) items."""
    rng = random.Random(seed)
    if instructions_dataset is None:
        from datasets import load_dataset

        inst_ds = load_dataset("lmms-lab/GQA", "testdev_balanced_instructions", split="testdev")
        img_ds = load_dataset("lmms-lab/GQA", "testdev_balanced_images", split="testdev")
        img_map: dict[str, Image.Image] = {}
        yes_rows: list[Mapping[str, Any]] = []
        no_rows: list[Mapping[str, Any]] = []
        for row in inst_ds:
            t_info = row.get("types") or {}
            ans = str(row.get("answer", "")).strip().lower()
            if t_info.get("structural") == "verify" and ans in ("yes", "no"):
                if ans == "yes":
                    yes_rows.append(row)
                else:
                    no_rows.append(row)
        rng.shuffle(yes_rows)
        rng.shuffle(no_rows)
        half = int(n) // 2
        chosen = yes_rows[:half] + no_rows[: int(n) - half]
        rng.shuffle(chosen)
        needed_ids = {str(r["imageId"]) for r in chosen}
        for r in img_ds:
            iid = str(r["id"])
            if iid in needed_ids:
                img_map[iid] = r["image"].convert("RGB")
                if len(img_map) >= len(needed_ids):
                    break
    else:
        yes_rows = []
        no_rows = []
        for row in instructions_dataset:
            t_info = row.get("types") or {}
            ans = str(row.get("answer", "")).strip().lower()
            if (not t_info or t_info.get("structural") == "verify") and ans in ("yes", "no"):
                if ans == "yes":
                    yes_rows.append(row)
                else:
                    no_rows.append(row)
        rng.shuffle(yes_rows)
        rng.shuffle(no_rows)
        half = int(n) // 2
        chosen = yes_rows[:half] + no_rows[: int(n) - half]
        rng.shuffle(chosen)
        img_map = dict(images_by_id or {})

    items: list[VisionOODItem] = []
    for i, row in enumerate(chosen):
        iid = str(row.get("imageId", ""))
        im = row.get("image") if isinstance(row.get("image"), Image.Image) else img_map.get(iid)
        if im is None:
            continue
        ans = str(row["answer"]).strip().lower()
        items.append(
            VisionOODItem(
                item_id=str(row.get("id", f"gqa_verify_{i}")),
                benchmark="gqa_verify",
                subtask=str((row.get("types") or {}).get("semantic", "verify")),
                kind="noul",
                state="Inspect the image to verify the question.",
                question=str(row["question"]).strip(),
                options=None,
                option_keys=("true", "false"),
                gold_label="true" if ans == "yes" else "false",
                image=im.convert("RGB"),
            )
        )
    return items


def load_chartqa_hard_items(
    *,
    n: int = 400,
    seed: int = DEFAULT_SEED,
    dataset: Sequence[Mapping[str, Any]] | None = None,
) -> list[VisionOODItem]:
    """Load human-authored `ChartQA-Hard` (`human_or_machine == 0`) with tight programmatic distractors."""
    rng = random.Random(seed)
    if dataset is None:
        from datasets import load_dataset

        ds = load_dataset("HuggingFaceM4/ChartQA", split="test")
        idxs = [i for i in range(len(ds)) if int(ds[i].get("human_or_machine", 0)) == 0]
        rng.shuffle(idxs)
        selected = [ds[i] for i in idxs[: min(int(n), len(idxs))]]
    else:
        idxs = [i for i in range(len(dataset)) if int(dataset[i].get("human_or_machine", 0)) == 0]
        rng.shuffle(idxs)
        selected = [dataset[i] for i in idxs[: min(int(n), len(idxs))]]

    items: list[VisionOODItem] = []
    for i, row in enumerate(selected):
        labels = row.get("label")
        ans = str(labels[0] if isinstance(labels, (list, tuple)) and labels else labels or "").strip()
        if not ans:
            continue
        kind, opts, opt_keys, gold = build_chartqa_hard_options(ans, rng=rng)
        items.append(
            VisionOODItem(
                item_id=f"chartqa_hard_{i:04d}",
                benchmark="chartqa_hard",
                subtask="human_chart",
                kind=kind,
                state="Analyze the chart in the image.",
                question=str(row["query"]).strip(),
                options=opts,
                option_keys=opt_keys,
                gold_label=gold,
                image=row["image"].convert("RGB"),
            )
        )
    return items


# ---------------------------------------------------------------------------
# 3. Paired Real-vs-Blank Scoring & Bootstrap CI
# ---------------------------------------------------------------------------


def _extract_probs(ans: Mapping[str, Any], kind: str, option_keys: Sequence[str]) -> list[float]:
    if kind == "noul":
        if "noul" in ans:
            p_true = float(ans["noul"])
        elif isinstance(ans.get("probabilities"), Mapping) and "true" in ans["probabilities"]:
            p_true = float(ans["probabilities"]["true"])
        else:
            p_true = 0.5
        p_true = max(0.0, min(1.0, p_true))
        pm = {"true": p_true, "false": 1.0 - p_true}
        return [float(pm[k]) for k in option_keys]

    pmap = ans.get("probabilities")
    if isinstance(pmap, Mapping):
        raw = [max(0.0, float(pmap.get(k, 0.0))) for k in option_keys]
        tot = sum(raw)
        if tot > 0.0:
            return [v / tot for v in raw]
    return [1.0 / len(option_keys)] * len(option_keys)


def _predict_item(model: Any, item: VisionOODItem, image: Image.Image, *, high_res: bool = False) -> list[float]:
    sig = inspect.signature(model.decide)
    params = sig.parameters
    has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
    kw: dict[str, Any] = {"kind": item.kind}
    if item.options is not None:
        kw["options"] = item.options
    if has_var_kw or "images" in params:
        kw["images"] = [image]
    if has_var_kw or "orders" in params:
        kw["orders"] = 1
    if has_var_kw or "calibrate" in params:
        kw["calibrate"] = True
    if high_res and (has_var_kw or "high_res" in params):
        kw["high_res"] = True
    ans = model.decide(item.state, item.question, **kw)
    return _extract_probs(ans, item.kind, item.option_keys)


def paired_accuracy_lift_ci(
    real_correct: Sequence[int],
    blank_correct: Sequence[int],
    *,
    n_resamples: int = DEFAULT_BOOTSTRAP_RESAMPLES,
    seed: int = DEFAULT_SEED,
) -> dict[str, float]:
    """Paired bootstrap 95% CI on `(real_acc - blank_acc) * 100` (percentage points)."""
    n = len(real_correct)
    if n == 0 or n != len(blank_correct):
        return {"lift_pp": 0.0, "ci_lo_pp": 0.0, "ci_hi_pp": 0.0}
    rc = np.asarray(real_correct, dtype=np.float64)
    bc = np.asarray(blank_correct, dtype=np.float64)
    diff = (rc - bc) * 100.0
    obs = float(np.mean(diff))
    if n == 1 or n_resamples <= 0:
        return {"lift_pp": round(obs, 3), "ci_lo_pp": round(obs, 3), "ci_hi_pp": round(obs, 3)}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(int(n_resamples), n))
    boot = np.mean(diff[idx], axis=1)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return {"lift_pp": round(obs, 3), "ci_lo_pp": round(float(lo), 3), "ci_hi_pp": round(float(hi), 3)}


def score_paired_real_vs_blank(
    items: Sequence[VisionOODItem],
    real_probs: Sequence[Sequence[float]],
    blank_probs: Sequence[Sequence[float]],
    *,
    n_resamples: int = DEFAULT_BOOTSTRAP_RESAMPLES,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    """Compute real, blank, paired lift (95% CI), flip rate, and calibration metrics."""
    if len(items) != len(real_probs) or len(items) != len(blank_probs):
        raise ValueError("items, real_probs, and blank_probs must have identical lengths")
    n = len(items)
    if n == 0:
        return {
            "n": 0,
            "real_acc": 0.0,
            "blank_acc": 0.0,
            "real_minus_blank_lift_pp": 0.0,
            "lift_ci_95_pp": [0.0, 0.0],
            "flip_rate": 0.0,
            "real_nll": 0.0,
            "blank_nll": 0.0,
            "real_brier": 0.0,
            "real_ece": 0.0,
            "real_conf_minus_acc": 0.0,
        }

    targets: list[list[float]] = []
    q_types: list[int] = []
    real_correct: list[int] = []
    blank_correct: list[int] = []
    flips = 0
    subtask_buckets: dict[str, tuple[list[int], list[int]]] = {}

    for it, rp, bp in zip(items, real_probs, blank_probs):
        gold_idx = it.option_keys.index(it.gold_label)
        tvec = [1.0 if i == gold_idx else 0.0 for i in range(len(it.option_keys))]
        targets.append(tvec)
        q_types.append(KIND_TO_TYPE_ID.get(it.kind, 0))
        r_pred = int(np.argmax(rp))
        b_pred = int(np.argmax(bp))
        rc = int(r_pred == gold_idx)
        bc = int(b_pred == gold_idx)
        real_correct.append(rc)
        blank_correct.append(bc)
        if r_pred != b_pred:
            flips += 1
        st = subtask_buckets.setdefault(it.subtask, ([], []))
        st[0].append(rc)
        st[1].append(bc)

    ev_real = evaluate_predictions(real_probs, targets, q_types)
    ev_blank = evaluate_predictions(blank_probs, targets, q_types)
    ci = paired_accuracy_lift_ci(real_correct, blank_correct, n_resamples=n_resamples, seed=seed)

    by_subtask: dict[str, dict[str, Any]] = {}
    if len(subtask_buckets) <= 8:
        for st_name, (rcs, bcs) in sorted(subtask_buckets.items()):
            ra = sum(rcs) / len(rcs)
            ba = sum(bcs) / len(bcs)
            by_subtask[st_name] = {
                "n": len(rcs),
                "real_acc": round(ra, 5),
                "blank_acc": round(ba, 5),
                "lift_pp": round((ra - ba) * 100.0, 2),
            }

    out: dict[str, Any] = {
        "n": n,
        "real_acc": round(float(ev_real["accuracy"]), 5),
        "blank_acc": round(float(ev_blank["accuracy"]), 5),
        "real_minus_blank_lift_pp": ci["lift_pp"],
        "lift_ci_95_pp": [ci["ci_lo_pp"], ci["ci_hi_pp"]],
        "flip_rate": round(flips / n, 5),
        "real_nll": round(float(ev_real["soft_nll"]), 5),
        "blank_nll": round(float(ev_blank["soft_nll"]), 5),
        "real_brier": round(float(ev_real["brier"]), 5),
        "real_ece": round(float(ev_real["ece"]), 5),
        "real_conf_minus_acc": round(float(ev_real["conf_minus_acc"]), 5),
    }
    if by_subtask:
        out["by_subtask"] = by_subtask
    return out


def run_vision_ood_benchmark(
    model: Any,
    items: Sequence[VisionOODItem],
    *,
    high_res: bool = False,
    n_resamples: int = DEFAULT_BOOTSTRAP_RESAMPLES,
    seed: int = DEFAULT_SEED,
    progress_cb: Callable[[int, int], None] | None = None,
) -> dict[str, Any]:
    """Run paired real-vs-blank inference on `model` for one list of `VisionOODItem`s."""
    real_probs: list[list[float]] = []
    blank_probs: list[list[float]] = []
    total = len(items)
    for idx, item in enumerate(items, start=1):
        blank_img = make_blank_control_image(item.image)
        real_probs.append(_predict_item(model, item, item.image, high_res=high_res))
        blank_probs.append(_predict_item(model, item, blank_img, high_res=high_res))
        if progress_cb is not None and (idx % 100 == 0 or idx == total):
            progress_cb(idx, total)
    return score_paired_real_vs_blank(items, real_probs, blank_probs, n_resamples=n_resamples, seed=seed)


# ---------------------------------------------------------------------------
# 4. Hard Founder `#327` GO / NO-GO Release Gate Evaluator
# ---------------------------------------------------------------------------


def evaluate_vision_ood_gates(
    benchmark_results: Mapping[str, Mapping[str, Any]],
    *,
    gates: VisionOODReleaseGates = VisionOODReleaseGates(),
) -> dict[str, Any]:
    """Evaluate strict Founder `#327` Real-vs-Blank OOD Vision Release Gates."""
    eps = 1e-9
    checks: list[dict[str, Any]] = []

    def _add(name: str, passed: bool, value: Any, threshold: str, detail: str) -> None:
        checks.append(
            {
                "gate": name,
                "passed": bool(passed),
                "value": value,
                "threshold": threshold,
                "detail": detail,
            }
        )

    # 1. MME: absolute accuracy AND real-vs-blank lift (never promote ~50% MME!)
    if "mme" in benchmark_results:
        m = benchmark_results["mme"]
        acc = float(m.get("real_acc", 0.0))
        lift = float(m.get("real_minus_blank_lift_pp", 0.0))
        _add(
            "mme_real_acc",
            acc >= gates.mme_min_real_acc - eps,
            round(acc, 5),
            f">= {gates.mme_min_real_acc:.2f}",
            f"MME real_acc={acc*100:.2f}% (blank={float(m.get('blank_acc',0))*100:.2f}%)",
        )
        _add(
            "mme_real_vs_blank_lift_pp",
            lift >= gates.mme_min_lift_pp - eps,
            round(lift, 3),
            f">= +{gates.mme_min_lift_pp:.1f}pp",
            f"MME real-blank lift={lift:+.2f}pp (flip={float(m.get('flip_rate',0))*100:.1f}%)",
        )

    # 2. MMStar: real-vs-blank lift (never promote ~1pp real-vs-blank!)
    if "mmstar" in benchmark_results:
        m = benchmark_results["mmstar"]
        lift = float(m.get("real_minus_blank_lift_pp", 0.0))
        _add(
            "mmstar_real_vs_blank_lift_pp",
            lift >= gates.mmstar_min_lift_pp - eps,
            round(lift, 3),
            f">= +{gates.mmstar_min_lift_pp:.1f}pp",
            f"MMStar real={float(m.get('real_acc',0))*100:.2f}% vs blank={float(m.get('blank_acc',0))*100:.2f}% (lift={lift:+.2f}pp)",
        )

    # 3. GQA-Verify: balanced yes/no real acc AND real-vs-blank lift
    if "gqa_verify" in benchmark_results:
        m = benchmark_results["gqa_verify"]
        acc = float(m.get("real_acc", 0.0))
        lift = float(m.get("real_minus_blank_lift_pp", 0.0))
        _add(
            "gqa_verify_real_acc",
            acc >= gates.gqa_verify_min_real_acc - eps,
            round(acc, 5),
            f">= {gates.gqa_verify_min_real_acc:.2f}",
            f"GQA-Verify real_acc={acc*100:.2f}% (blank={float(m.get('blank_acc',0))*100:.2f}%)",
        )
        _add(
            "gqa_verify_real_vs_blank_lift_pp",
            lift >= gates.gqa_verify_min_lift_pp - eps,
            round(lift, 3),
            f">= +{gates.gqa_verify_min_lift_pp:.1f}pp",
            f"GQA-Verify real-blank lift={lift:+.2f}pp",
        )

    # 4. ChartQA-Hard: real-vs-blank lift
    if "chartqa_hard" in benchmark_results:
        m = benchmark_results["chartqa_hard"]
        lift = float(m.get("real_minus_blank_lift_pp", 0.0))
        _add(
            "chartqa_hard_real_vs_blank_lift_pp",
            lift >= gates.chartqa_hard_min_lift_pp - eps,
            round(lift, 3),
            f">= +{gates.chartqa_hard_min_lift_pp:.1f}pp",
            f"ChartQA-Hard real={float(m.get('real_acc',0))*100:.2f}% vs blank={float(m.get('blank_acc',0))*100:.2f}% (lift={lift:+.2f}pp)",
        )

    # 5. Zero-Shortcut Solid-Color & Cracked-Screen Binary `noul` Sanity Probes
    if "sanity_noul" in benchmark_results:
        m = benchmark_results["sanity_noul"]
        acc = float(m.get("real_acc", 0.0))
        lift = float(m.get("real_minus_blank_lift_pp", 0.0))
        flip = float(m.get("flip_rate", 0.0))
        _add(
            "sanity_noul_real_acc",
            acc >= gates.sanity_noul_min_real_acc - eps,
            round(acc, 5),
            f">= {gates.sanity_noul_min_real_acc:.2f}",
            f"Solid-color + cracked-screen noul real_acc={acc*100:.2f}% (blank={float(m.get('blank_acc',0))*100:.2f}%)",
        )
        _add(
            "sanity_noul_real_vs_blank_lift_pp",
            (lift >= gates.sanity_noul_min_lift_pp - eps) and (flip >= gates.sanity_min_flip_rate - eps),
            round(lift, 3),
            f">= +{gates.sanity_noul_min_lift_pp:.1f}pp & flip >= {gates.sanity_min_flip_rate*100:.0f}%",
            f"Sanity lift={lift:+.2f}pp, flip_rate={flip*100:.1f}%",
        )

    passed_count = sum(1 for c in checks if c["passed"])
    verdict = "GO" if checks and passed_count == len(checks) else "NO-GO"
    return {
        "verdict": verdict,
        "passed_count": passed_count,
        "total_checked": len(checks),
        "checks": checks,
    }


def render_vision_ood_markdown(report: Mapping[str, Any]) -> str:
    """Render a concise GitHub-flavored Markdown scorecard for Real-vs-Blank Vision OOD."""
    gates = report.get("gates") or {}
    verdict = gates.get("verdict", "NO-GO")
    lines = [
        f"# Hard OOD Real-vs-Blank Vision Release Gate — **{verdict}**",
        "",
        f"- **Model:** `{report.get('model_ref')}`",
        f"- **High-Res:** `{report.get('high_res', False)}` | **Seed:** `{report.get('seed', DEFAULT_SEED)}` | **Elapsed:** `{report.get('elapsed_sec', 0)}s`",
        "",
        "## Real-vs-Blank Paired OOD Benchmarks",
        "",
        "| Benchmark | N | Real Acc | Blank Acc | Real - Blank (95% CI) | Flip Rate | Real ECE | Real NLL |",
        "|---|---:|---:|---:|---|---:|---:|---:|",
    ]
    benches = report.get("benchmarks") or {}
    for bname in ("mme", "mmstar", "gqa_verify", "chartqa_hard", "sanity_noul"):
        m = benches.get(bname)
        if not isinstance(m, Mapping):
            continue
        ci = m.get("lift_ci_95_pp") or [0.0, 0.0]
        lines.append(
            f"| `{bname}` | {m['n']} | {m['real_acc']*100:.2f}% | {m['blank_acc']*100:.2f}% | "
            f"**{m['real_minus_blank_lift_pp']:+.2f}pp** [{ci[0]:+.2f}, {ci[1]:+.2f}] | "
            f"{m['flip_rate']*100:.1f}% | {m['real_ece']:.4f} | {m['real_nll']:.4f} |"
        )

    lines.extend(["", "## GO / NO-GO Gate Verdict", "", "| Gate | Value | Threshold | Status | Detail |", "|---|---:|---|---|---|"])
    for c in gates.get("checks") or []:
        st = "**PASS**" if c["passed"] else "**FAIL**"
        lines.append(f"| `{c['gate']}` | `{c['value']}` | `{c['threshold']}` | {st} | {c['detail']} |")
    lines.append("")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# 5. CLI Entrypoint (Supports Both HF AutoModel & Native Omni v3 Checkpoints)
# ---------------------------------------------------------------------------


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Hard OOD Real-vs-Blank Vision Release Gate (Founder Task 3 #327).")
    ap.add_argument("--model", type=str, required=True, help="HF ref, local model dir, or omni_v3_trainable.safetensors dir.")
    ap.add_argument("--revision", type=str, default=None, help="Optional HF revision SHA.")
    ap.add_argument("--base-v114", type=str, default=None, help="Optional base herb-150m v1.1.4 path for Omni v3 delta dirs.")
    ap.add_argument("--omni-v21", type=str, default=None, help="Optional omni v2.1 path for Omni v3 delta dirs.")
    ap.add_argument(
        "--benchmarks",
        type=str,
        default="mme,mmstar,gqa_verify,chartqa_hard,sanity_noul",
        help="Comma-separated subset of mme,mmstar,gqa_verify,chartqa_hard,sanity_noul.",
    )
    ap.add_argument("--mme-n", type=int, default=600)
    ap.add_argument("--mmstar-n", type=int, default=500)
    ap.add_argument("--gqa-n", type=int, default=500)
    ap.add_argument("--chartqa-n", type=int, default=400)
    ap.add_argument("--high-res", action="store_true")
    ap.add_argument("--seed", type=int, default=DEFAULT_SEED)
    ap.add_argument("--device", type=str, default="cuda")
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--markdown-out", type=Path, default=None)
    return ap


def _load_model_for_cli(args: argparse.Namespace) -> Any:
    import sys

    scripts_dir = str(Path(__file__).resolve().parents[3] / "scripts")
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    from eval_omni_v3_vs_v21 import is_omni_v3_trainable_dir, load_herb_model

    kw: dict[str, Any] = {"revision": args.revision, "device": args.device}
    if args.base_v114 is not None or args.omni_v21 is not None or is_omni_v3_trainable_dir(args.model):
        kw["base_v114"] = args.base_v114
        kw["omni_v21"] = args.omni_v21
    return load_herb_model(args.model, **kw)


def main(argv: Sequence[str] | None = None) -> int:
    ap = build_arg_parser()
    args = ap.parse_args(argv)
    t0 = time.perf_counter()

    selected = [b.strip().lower() for b in args.benchmarks.split(",") if b.strip()]
    model = _load_model_for_cli(args)

    bench_results: dict[str, Any] = {}
    for bname in selected:
        tb = time.perf_counter()
        if bname == "mme":
            items = load_mme_items(n=args.mme_n, seed=args.seed)
        elif bname == "mmstar":
            items = load_mmstar_items(n=args.mmstar_n, seed=args.seed)
        elif bname == "gqa_verify":
            items = load_gqa_verify_items(n=args.gqa_n, seed=args.seed)
        elif bname == "chartqa_hard":
            items = load_chartqa_hard_items(n=args.chartqa_n, seed=args.seed)
        elif bname == "sanity_noul":
            items = build_vision_sanity_noul_probes()
        else:
            raise ValueError(f"Unsupported benchmark: {bname!r}")

        print(f"[vision_ood_gate] Running {bname} (n={len(items)} paired real vs blank)...", flush=True)
        res = run_vision_ood_benchmark(
            model,
            items,
            high_res=args.high_res,
            seed=args.seed,
            progress_cb=lambda i, tot, bn=bname, st=tb: print(
                f"  [{bn}] {i}/{tot} ({time.perf_counter() - st:.1f}s)", flush=True
            ),
        )
        bench_results[bname] = res
        print(
            f"  -> {bname}: real={res['real_acc']*100:.2f}% blank={res['blank_acc']*100:.2f}% "
            f"lift={res['real_minus_blank_lift_pp']:+.2f}pp flip={res['flip_rate']*100:.1f}%",
            flush=True,
        )

    gates = evaluate_vision_ood_gates(bench_results)
    report = {
        "schema_version": "vision_ood_real_vs_blank_gate_v1",
        "model_ref": f"{args.model}@{args.revision}" if args.revision else args.model,
        "high_res": bool(args.high_res),
        "seed": int(args.seed),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "benchmarks": bench_results,
        "gates": gates,
    }
    md = render_vision_ood_markdown(report)
    print("\n" + md, flush=True)

    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    if args.markdown_out is not None:
        args.markdown_out.parent.mkdir(parents=True, exist_ok=True)
        args.markdown_out.write_text(md, encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
