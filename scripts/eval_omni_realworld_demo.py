#!/usr/bin/env python3
"""User-Testable Real-World Visual Verification & Before/After Demo Suite.

Designed for:
  1. Cluster F (Wave 2.5) in-box grading & Founder Before-vs-After Demo Cards (`#414`, `#422`).
  2. Direct live API verification against `https://herb.ericlewis.ai/v1/systemone`.
  3. Custom user photo testing (e.g., `--cracked-screen-image /path/to/bennys-cracked-screen.jpg`).

Covers 4 zero-text-shortcut paired Real-vs-Blank visual categories:
  - `defect`: `bennys-cracked-screen.jpg` (when provided/discovered) + cracked vs pristine phone screens
  - `color`: dominant color recognition (`noul` + 4-way `choice`)
  - `count`: crisp object counting (1 vs 3 vs 5 objects, `noul` + `choice`)
  - `ocr`: high-contrast sign/receipt text reading (`STOP`, `EXIT`, `PAID`, `$24.50`)

Every probe is scored on BOTH the real image and a matching `(128, 128, 128)` blank control,
so blind text-shortcut models are immediately exposed with exact per-example predictions.
"""

from __future__ import annotations

import argparse
import base64
import dataclasses
import io
import json
import os
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from PIL import Image, ImageDraw, ImageFont

from testforge.eval.vision_ood_gate import (
    VisionOODItem,
    _predict_item,
    _render_cracked_screen_image,
    make_blank_control_image,
)

DEFAULT_ENDPOINT = "https://herb.ericlewis.ai/v1/systemone"

_FONT_CANDIDATES = (
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    "/usr/share/fonts/TTF/DejaVuSans-Bold.ttf",
)


def _load_bold_font(size: int) -> ImageFont.ImageFont | ImageFont.FreeTypeFont:
    for path in _FONT_CANDIDATES:
        if Path(path).is_file():
            try:
                return ImageFont.truetype(path, size=size)
            except Exception:
                pass
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def _render_count_image(count: int, *, shape: str = "circle", color: tuple[int, int, int] = (220, 35, 35)) -> Image.Image:
    """Render `count` well-separated high-contrast shapes on a clean white canvas."""
    w, h = 384, 384
    img = Image.new("RGB", (w, h), (248, 248, 250))
    draw = ImageDraw.Draw(img)
    positions_map = {
        1: [(192, 192)],
        2: [(120, 192), (264, 192)],
        3: [(96, 192), (192, 192), (288, 192)],
        4: [(120, 120), (264, 120), (120, 264), (264, 264)],
        5: [(100, 108), (284, 108), (192, 192), (100, 276), (284, 276)],
    }
    coords = positions_map.get(count, positions_map[3])
    r = 34
    for cx, cy in coords:
        box = [cx - r, cy - r, cx + r, cy + r]
        if shape == "square":
            draw.rectangle(box, fill=color, outline=(25, 25, 30), width=3)
        else:
            draw.ellipse(box, fill=color, outline=(25, 25, 30), width=3)
    return img


def _render_ocr_sign_image(
    text: str,
    *,
    bg: tuple[int, int, int] = (245, 245, 245),
    fg: tuple[int, int, int] = (18, 18, 22),
    badge_bg: tuple[int, int, int] | None = None,
) -> Image.Image:
    """Render a large, unmistakable high-contrast sign/receipt label at 384x384."""
    w, h = 384, 384
    img = Image.new("RGB", (w, h), bg)
    draw = ImageDraw.Draw(img)
    if badge_bg is not None:
        draw.rounded_rectangle([36, 96, w - 36, h - 96], radius=24, fill=badge_bg, outline=(255, 255, 255), width=6)
    else:
        draw.rectangle([28, 72, w - 28, h - 72], fill=(255, 255, 255), outline=(40, 40, 46), width=4)
    font = _load_bold_font(76 if len(text) <= 5 else 56)
    bbox = draw.textbbox((0, 0), text, font=font)
    tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
    tx = (w - tw) // 2 - bbox[0]
    ty = (h - th) // 2 - bbox[1]
    draw.text((tx, ty), text, fill=fg, font=font)
    return img


def _load_image_from_path_or_url(src: str) -> Image.Image:
    if src.startswith(("http://", "https://")):
        req = urllib.request.Request(src, headers={"User-Agent": "TestForge-VP-Evals/1.0"})
        with urllib.request.urlopen(req, timeout=20.0) as resp:
            return Image.open(io.BytesIO(resp.read())).convert("RGB")
    return Image.open(Path(src)).convert("RGB")


def discover_cracked_screen_image(explicit_path: str | None = None) -> tuple[str | None, Image.Image | None]:
    """Find `bennys-cracked-screen.jpg` if passed explicitly or present in standard local paths."""
    if explicit_path:
        return explicit_path, _load_image_from_path_or_url(explicit_path)
    candidates = (
        Path("bennys-cracked-screen.jpg"),
        Path.home() / "bucket/eval_harness/bennys-cracked-screen.jpg",
        Path.home() / "bucket/eval_harness/demo/bennys-cracked-screen.jpg",
    )
    for c in candidates:
        if c.is_file():
            return str(c), Image.open(c).convert("RGB")
    return None, None


def build_realworld_demo_probes(
    *,
    cracked_screen_image: str | None = None,
) -> list[VisionOODItem]:
    """Build deterministic real-world defect, color, count, and OCR verification probes.

    When `cracked_screen_image` is supplied (or `bennys-cracked-screen.jpg` is found locally),
    prepends 3 real-photo triage probes on that exact image!
    """
    probes: list[VisionOODItem] = []

    photo_src, photo_img = discover_cracked_screen_image(cracked_screen_image)
    if photo_img is not None:
        probes.extend(
            [
                VisionOODItem(
                    item_id="benny_cracked_screen_is_damaged",
                    benchmark="realworld_demo",
                    subtask="defect",
                    kind="noul",
                    state=f"Customer support attachment ({Path(photo_src or 'photo.jpg').name}).",
                    question="Is the device screen shown in this photograph visibly cracked or shattered?",
                    options=None,
                    option_keys=("false", "true"),
                    gold_label="true",
                    image=photo_img,
                ),
                VisionOODItem(
                    item_id="benny_cracked_screen_is_pristine",
                    benchmark="realworld_demo",
                    subtask="defect",
                    kind="noul",
                    state=f"Customer support attachment ({Path(photo_src or 'photo.jpg').name}).",
                    question="Is the screen in this photograph completely intact with no cracks or damage?",
                    options=None,
                    option_keys=("false", "true"),
                    gold_label="false",
                    image=photo_img,
                ),
                VisionOODItem(
                    item_id="benny_cracked_screen_triage_choice",
                    benchmark="realworld_demo",
                    subtask="defect",
                    kind="choice",
                    state=f"Warranty claim image ({Path(photo_src or 'photo.jpg').name}).",
                    question="Which warranty triage decision matches the visible condition of the device?",
                    options={
                        "cracked_screen": "Visible cracked or shattered glass requiring screen repair",
                        "undamaged": "Device looks pristine and undamaged",
                        "water_submerged": "Device is submerged in water",
                        "unrelated_photo": "Photo does not show an electronic device",
                    },
                    option_keys=("cracked_screen", "undamaged", "water_submerged", "unrelated_photo"),
                    gold_label="cracked_screen",
                    image=photo_img,
                ),
            ]
        )

    # 1. Defect probes (cracked vs pristine smartphone pair)
    cracked_img = _render_cracked_screen_image(cracked=True, variant=0)
    pristine_img = _render_cracked_screen_image(cracked=False, variant=0)
    probes.extend(
        [
            VisionOODItem(
                item_id="defect_phone_cracked_yes",
                benchmark="realworld_demo",
                subtask="defect",
                kind="noul",
                state="Customer submitted device photo for repair intake.",
                question="Does the device screen in the image have visible cracks or shattered glass?",
                options=None,
                option_keys=("false", "true"),
                gold_label="true",
                image=cracked_img,
            ),
            VisionOODItem(
                item_id="defect_phone_pristine_no",
                benchmark="realworld_demo",
                subtask="defect",
                kind="noul",
                state="Customer submitted device photo for repair intake.",
                question="Does the device screen in the image have visible cracks or shattered glass?",
                options=None,
                option_keys=("false", "true"),
                gold_label="false",
                image=pristine_img,
            ),
        ]
    )

    # 2. Color probes (binary noul + 4-way choice)
    red_img = Image.new("RGB", (384, 384), (220, 28, 28))
    blue_img = Image.new("RGB", (384, 384), (28, 72, 225))
    green_img = Image.new("RGB", (384, 384), (28, 175, 58))
    probes.extend(
        [
            VisionOODItem(
                item_id="color_red_noul_yes",
                benchmark="realworld_demo",
                subtask="color",
                kind="noul",
                state="Inspection swatch photo.",
                question="Is the image predominantly red?",
                options=None,
                option_keys=("false", "true"),
                gold_label="true",
                image=red_img,
            ),
            VisionOODItem(
                item_id="color_blue_noul_no_red",
                benchmark="realworld_demo",
                subtask="color",
                kind="noul",
                state="Inspection swatch photo.",
                question="Is the image predominantly red?",
                options=None,
                option_keys=("false", "true"),
                gold_label="false",
                image=blue_img,
            ),
            VisionOODItem(
                item_id="color_green_choice",
                benchmark="realworld_demo",
                subtask="color",
                kind="choice",
                state="Inspection swatch photo.",
                question="What is the dominant color of this image?",
                options={"red": "Red", "blue": "Blue", "green": "Green", "yellow": "Yellow"},
                option_keys=("red", "blue", "green", "yellow"),
                gold_label="green",
                image=green_img,
            ),
        ]
    )

    # 3. Counting probes (1 vs 4 vs 5 shapes)
    one_circle = _render_count_image(1, shape="circle", color=(220, 35, 35))
    four_squares = _render_count_image(4, shape="square", color=(30, 80, 220))
    five_circles = _render_count_image(5, shape="circle", color=(28, 165, 62))
    probes.extend(
        [
            VisionOODItem(
                item_id="count_one_circle_noul",
                benchmark="realworld_demo",
                subtask="count",
                kind="noul",
                state="Quality control tray photo.",
                question="Are there more than two colored shapes shown in the image?",
                options=None,
                option_keys=("false", "true"),
                gold_label="false",
                image=one_circle,
            ),
            VisionOODItem(
                item_id="count_five_circles_noul",
                benchmark="realworld_demo",
                subtask="count",
                kind="noul",
                state="Quality control tray photo.",
                question="Are there more than two colored shapes shown in the image?",
                options=None,
                option_keys=("false", "true"),
                gold_label="true",
                image=five_circles,
            ),
            VisionOODItem(
                item_id="count_four_squares_choice",
                benchmark="realworld_demo",
                subtask="count",
                kind="choice",
                state="Quality control tray photo.",
                question="How many colored squares are visible in the image?",
                options={"1": "Exactly 1", "2": "Exactly 2", "4": "Exactly 4", "6": "Exactly 6"},
                option_keys=("1", "2", "4", "6"),
                gold_label="4",
                image=four_squares,
            ),
        ]
    )

    # 4. OCR / Sign & Receipt reading probes
    stop_sign = _render_ocr_sign_image("STOP", bg=(235, 238, 242), fg=(255, 255, 255), badge_bg=(205, 24, 24))
    paid_stamp = _render_ocr_sign_image("PAID", bg=(242, 242, 238), fg=(20, 128, 52))
    price_tag = _render_ocr_sign_image("$24.50", bg=(242, 242, 238), fg=(18, 18, 22))
    probes.extend(
        [
            VisionOODItem(
                item_id="ocr_stop_sign_noul",
                benchmark="realworld_demo",
                subtask="ocr",
                kind="noul",
                state="Street sign photo.",
                question="Does the sign in the image say STOP?",
                options=None,
                option_keys=("false", "true"),
                gold_label="true",
                image=stop_sign,
            ),
            VisionOODItem(
                item_id="ocr_paid_stamp_noul",
                benchmark="realworld_demo",
                subtask="ocr",
                kind="noul",
                state="Scanned invoice stamp.",
                question="Does the scanned invoice stamp say UNPAID?",
                options=None,
                option_keys=("false", "true"),
                gold_label="false",
                image=paid_stamp,
            ),
            VisionOODItem(
                item_id="ocr_price_tag_choice",
                benchmark="realworld_demo",
                subtask="ocr",
                kind="choice",
                state="Receipt total crop.",
                question="What dollar amount is printed in the image?",
                options={"$12.00": "$12.00", "$24.50": "$24.50", "$49.99": "$49.99", "$99.00": "$99.00"},
                option_keys=("$12.00", "$24.50", "$49.99", "$99.00"),
                gold_label="$24.50",
                image=price_tag,
            ),
        ]
    )
    return probes


# ---------------------------------------------------------------------------
# Scoring Backends (Local PyTorch Checkpoint OR Live HTTP `/v1/systemone`)
# ---------------------------------------------------------------------------


def _img_to_asset_dict(img: Image.Image) -> dict[str, str]:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return {
        "type": "image",
        "format": "png",
        "data_base64": base64.b64encode(buf.getvalue()).decode("ascii"),
    }


def make_http_scorer(
    url: str,
    *,
    model: str = "herb-omni",
    api_key: str | None = None,
    post_fn: Callable[..., tuple[int, dict[str, Any], dict[str, str], float]] | None = None,
) -> Callable[[VisionOODItem, Image.Image], list[float]]:
    """Return a `(item, image) -> probs` scorer backed by `POST /v1/systemone`."""
    if post_fn is None:
        from verify_live_adapters_parity import _post_systemone

        post_fn = _post_systemone

    def _score(item: VisionOODItem, img: Image.Image) -> list[float]:
        q_spec: dict[str, Any] = {"type": item.kind, "instructions": item.question}
        if item.kind == "choice" and isinstance(item.options, Mapping):
            q_spec["criteria"] = dict(item.options)
        payload = {
            "model": model,
            "assets": {"img_0": _img_to_asset_dict(img)},
            "state": {"image": "<img_0>", "context": item.state},
            "questions": {"q": q_spec},
        }
        status, resp, _, _ = post_fn(url, payload, api_key=api_key)
        if status != 200 or not isinstance(resp, Mapping):
            raise RuntimeError(f"HTTP {status} scoring {item.item_id}: {resp}")
        ans = (resp.get("answers") or {}).get("q") or {}
        if item.kind == "noul":
            pt = float(ans["noul"]) if "noul" in ans else float((ans.get("probabilities") or {}).get("true", 0.5))
            return [max(0.0, min(1.0, 1.0 - pt)), max(0.0, min(1.0, pt))]
        probs_map = ans.get("probabilities") or {}
        vals = [float(probs_map.get(k, 0.0)) for k in item.option_keys]
        s = sum(vals)
        return [v / s for v in vals] if s > 0 else [1.0 / len(vals)] * len(vals)

    return _score


def evaluate_realworld_demo(
    probes: Sequence[VisionOODItem],
    score_fn: Callable[[VisionOODItem, Image.Image], Sequence[float]],
    *,
    label: str = "candidate",
) -> dict[str, Any]:
    """Run every real-world probe paired with a neutral-gray blank control."""
    rows: list[dict[str, Any]] = []
    by_subtask: dict[str, dict[str, int]] = {}
    real_hits = 0
    blank_hits = 0
    flips = 0

    for item in probes:
        blank = make_blank_control_image(item.image)
        rp = [float(x) for x in score_fn(item, item.image)]
        bp = [float(x) for x in score_fn(item, blank)]
        r_idx = max(range(len(rp)), key=lambda i: rp[i])
        b_idx = max(range(len(bp)), key=lambda i: bp[i])
        r_pred = item.option_keys[r_idx]
        b_pred = item.option_keys[b_idx]
        r_ok = r_pred == item.gold_label
        b_ok = b_pred == item.gold_label
        flipped = r_pred != b_pred

        real_hits += int(r_ok)
        blank_hits += int(b_ok)
        flips += int(flipped)

        bucket = by_subtask.setdefault(item.subtask, {"n": 0, "real_ok": 0, "blank_ok": 0, "flips": 0})
        bucket["n"] += 1
        bucket["real_ok"] += int(r_ok)
        bucket["blank_ok"] += int(b_ok)
        bucket["flips"] += int(flipped)

        gold_idx = item.option_keys.index(item.gold_label)
        rows.append(
            {
                "item_id": item.item_id,
                "subtask": item.subtask,
                "kind": item.kind,
                "question": item.question,
                "gold": item.gold_label,
                "real_pred": r_pred,
                "real_gold_prob": round(rp[gold_idx], 4),
                "real_pred_prob": round(rp[r_idx], 4),
                "real_ok": r_ok,
                "blank_pred": b_pred,
                "blank_gold_prob": round(bp[gold_idx], 4),
                "blank_ok": b_ok,
                "flipped": flipped,
            }
        )

    n = max(1, len(probes))
    real_acc = real_hits / n
    blank_acc = blank_hits / n
    lift_pp = round((real_acc - blank_acc) * 100.0, 2)
    flip_rate = round(flips / n, 4)

    subtask_summary = {
        k: {
            "n": v["n"],
            "real_acc": round(v["real_ok"] / max(1, v["n"]), 4),
            "blank_acc": round(v["blank_ok"] / max(1, v["n"]), 4),
            "lift_pp": round(((v["real_ok"] - v["blank_ok"]) / max(1, v["n"])) * 100.0, 2),
            "flip_rate": round(v["flips"] / max(1, v["n"]), 4),
        }
        for k, v in sorted(by_subtask.items())
    }
    verdict = "GO" if (real_acc >= 0.80 and lift_pp >= 25.0 and flip_rate >= 0.35) else "NO-GO"
    return {
        "schema_version": "omni_realworld_demo_v1",
        "label": label,
        "verdict": verdict,
        "n": len(probes),
        "real_acc": round(real_acc, 4),
        "blank_acc": round(blank_acc, 4),
        "real_minus_blank_lift_pp": lift_pp,
        "flip_rate": flip_rate,
        "by_subtask": subtask_summary,
        "examples": rows,
    }


def render_demo_markdown(
    candidate_res: Mapping[str, Any],
    *,
    baseline_res: Mapping[str, Any] | None = None,
) -> str:
    """Render a Founder-ready Before-vs-After Demo Card with concrete per-example predictions."""
    lines = [
        f"# Real-World Vision Demo Card — **{candidate_res['verdict']}** (`{candidate_res['label']}`)",
        "",
        f"- **Candidate (`{candidate_res['label']}`):** Real `{candidate_res['real_acc']*100:.1f}%` vs Blank `{candidate_res['blank_acc']*100:.1f}%` (**`{candidate_res['real_minus_blank_lift_pp']:+.1f} pp`**, Flip `{candidate_res['flip_rate']*100:.1f}%`)",
    ]
    if baseline_res is not None:
        lines.append(
            f"- **Baseline (`{baseline_res['label']}`):** Real `{baseline_res['real_acc']*100:.1f}%` vs Blank `{baseline_res['blank_acc']*100:.1f}%` (`{baseline_res['real_minus_blank_lift_pp']:+.1f} pp`, Flip `{baseline_res['flip_rate']*100:.1f}%`)"
        )
    lines.extend(["", "## By Category", "", "| Category | N | Real Acc | Blank Acc | Lift (pp) | Flip Rate |", "|---|---:|---:|---:|---:|---:|"])
    for cat, m in (candidate_res.get("by_subtask") or {}).items():
        lines.append(
            f"| `{cat}` | {m['n']} | {m['real_acc']*100:.1f}% | {m['blank_acc']*100:.1f}% | **{m['lift_pp']:+.1f}pp** | {m['flip_rate']*100:.1f}% |"
        )

    lines.extend(["", "## Concrete Example Predictions (Real vs Blank Control)"])
    if baseline_res is not None:
        base_map = {e["item_id"]: e for e in baseline_res.get("examples") or []}
        lines.extend(
            [
                "",
                "| Example | Question | Gold | Before (Real / Blank) | After (Real / Blank) | Flip? |",
                "|---|---|---|---|---|---|",
            ]
        )
        for ex in candidate_res.get("examples") or []:
            b = base_map.get(ex["item_id"])
            b_str = f"`{b['real_pred']}` ({b['real_gold_prob']:.2f}) / `{b['blank_pred']}`" if b else "—"
            a_mark = "PASS" if ex["real_ok"] else "FAIL"
            a_str = f"**`{ex['real_pred']}`** ({ex['real_gold_prob']:.2f}, {a_mark}) / `{ex['blank_pred']}`"
            lines.append(
                f"| `{ex['item_id']}` | {ex['question']} | `{ex['gold']}` | {b_str} | {a_str} | {'YES' if ex['flipped'] else 'no'} |"
            )
    else:
        lines.extend(
            [
                "",
                "| Example | Question | Gold | Real Pred (p_gold) | Blank Pred (p_gold) | Status | Flip? |",
                "|---|---|---|---|---|---|---|",
            ]
        )
        for ex in candidate_res.get("examples") or []:
            st = "**PASS**" if ex["real_ok"] else "FAIL"
            lines.append(
                f"| `{ex['item_id']}` | {ex['question']} | `{ex['gold']}` | `{ex['real_pred']}` ({ex['real_gold_prob']:.2f}) | `{ex['blank_pred']}` ({ex['blank_gold_prob']:.2f}) | {st} | {'YES' if ex['flipped'] else 'no'} |"
            )
    lines.append("")
    return "\n".join(lines)


def _load_local_scorer(
    model_ref: str,
    *,
    revision: str | None = None,
    base_v114: str | None = None,
    omni_v21: str | None = None,
    device: str = "cuda",
    high_res: bool = False,
) -> Callable[[VisionOODItem, Image.Image], list[float]]:
    scripts_dir = str(Path(__file__).resolve().parent)
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    from eval_omni_v3_vs_v21 import is_omni_v3_trainable_dir, load_herb_model

    kw: dict[str, Any] = {"revision": revision, "device": device}
    if base_v114 is not None or omni_v21 is not None or is_omni_v3_trainable_dir(model_ref):
        kw["base_v114"] = base_v114
        kw["omni_v21"] = omni_v21
    model = load_herb_model(model_ref, **kw)
    return lambda item, img: _predict_item(model, item, img, high_res=high_res)


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Real-World Vision Demo & Before/After Verification Suite.")
    ap.add_argument("--candidate", type=str, default=None, help="Local checkpoint / HF ref / Omni v3 adapter dir.")
    ap.add_argument("--baseline", type=str, default=None, help="Optional baseline checkpoint for Before-vs-After card.")
    ap.add_argument("--url", type=str, default=None, help=f"Optional live HTTP endpoint (e.g. {DEFAULT_ENDPOINT}).")
    ap.add_argument("--model", type=str, default="herb-omni", help="Model name when using --url.")
    ap.add_argument("--base-v114", type=str, default=None)
    ap.add_argument("--omni-v21", type=str, default=None)
    ap.add_argument("--cracked-screen-image", type=str, default=None, help="Path or URL to bennys-cracked-screen.jpg.")
    ap.add_argument("--high-res", action="store_true")
    ap.add_argument("--device", type=str, default="cuda")
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--markdown-out", type=Path, default=None)
    return ap


def main(argv: Sequence[str] | None = None) -> int:
    ap = build_arg_parser()
    args = ap.parse_args(argv)
    if not args.candidate and not args.url:
        ap.error("Provide either --candidate <model_path_or_ref> or --url <endpoint_url>.")

    t0 = time.perf_counter()
    probes = build_realworld_demo_probes(cracked_screen_image=args.cracked_screen_image)
    api_key = os.environ.get("HERB_API_KEY") or os.environ.get("TYPESAFE_API_KEY")

    if args.url:
        cand_scorer = make_http_scorer(args.url, model=args.model, api_key=api_key)
        cand_label = f"{args.model} @ {args.url}"
    else:
        cand_scorer = _load_local_scorer(
            args.candidate,
            base_v114=args.base_v114,
            omni_v21=args.omni_v21,
            device=args.device,
            high_res=args.high_res,
        )
        cand_label = str(args.candidate)

    cand_res = evaluate_realworld_demo(probes, cand_scorer, label=cand_label)

    base_res = None
    if args.baseline:
        base_scorer = _load_local_scorer(
            args.baseline,
            base_v114=args.base_v114,
            omni_v21=args.omni_v21,
            device=args.device,
            high_res=args.high_res,
        )
        base_res = evaluate_realworld_demo(probes, base_scorer, label=str(args.baseline))

    md = render_demo_markdown(cand_res, baseline_res=base_res)
    print(md, flush=True)

    payload = {
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "candidate": cand_res,
        "baseline": base_res,
    }
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    if args.markdown_out is not None:
        args.markdown_out.parent.mkdir(parents=True, exist_ok=True)
        args.markdown_out.write_text(md, encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
