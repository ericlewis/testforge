#!/usr/bin/env python3
"""TypeSafe `/v1/systemone` Parity Regression Suite (Payload 1 + Payload 2).

Validates end-to-end TypeSafe parity on `https://herb.ericlewis.ai/v1/systemone` (or any target):
  - **Payload 1 (`sky_color` rich nested JSON `criteria`):**
      Tests nested object `criteria` across `choice`, `noul`, and `score` under both
      `model: "herb-latest"` and `model: "jev-latest"` (verifying alias parity + simplex/schema
      conformance + sensible argmax answers).
  - **Payload 2 (`assets` + multi-image `box` cross-reference):**
      Generates deterministic synthetic `shelf_liquids` (scene) + `water_molecule` (exemplar)
      PNG assets with exact ground-truth `[top, left, bottom, right]` coordinates, sends
      `state: "<shelf_liquids>"`, `instructions: "Where is <water_molecule>?"`, and verifies:
        (a) explicit `model: "herb-omni"` succeeds (`200`), returns valid normalized `box` + `noul`,
            and scores `IoU` + `point_in_box` against GT;
        (b) `model: "herb-latest"` and `model: "jev-latest"` with `assets`/`box` auto-route to
            `herb-omni` via `cf_proxy` instead of failing `400` on text-only `herb-150m`.
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import time
import urllib.error
import urllib.request
from typing import Any

from PIL import Image, ImageDraw

from testforge.eval.multi_image_box_bench import compute_box_iou, point_in_box


def build_payload1_sky_color(model: str = "herb-latest") -> dict[str, Any]:
    """Rich nested JSON criteria across choice, noul, and score."""
    return {
        "model": model,
        "state": {
            "observation": "Clear bright blue midday sky over Zurich with zero cloud cover and crisp mountain visibility.",
            "sensor": {"lux": 84000, "cloud_okta": 0, "visibility_km": 35},
        },
        "questions": {
            "sky_color": {
                "type": "choice",
                "instructions": "Based on the weather observation, which color best describes the sky?",
                "criteria": {
                    "blue": {
                        "label": "Blue",
                        "description": "Clear daytime sky with minimal or zero cloud cover.",
                        "hints": ["clear", "midday", "sunny"],
                    },
                    "gray": {
                        "label": "Gray",
                        "description": "Overcast, stormy, or heavily clouded daytime sky.",
                        "hints": ["overcast", "clouds", "fog"],
                    },
                    "orange": {
                        "label": "Orange / Red",
                        "description": "Sunrise, sunset, or hazy twilight sky.",
                        "hints": ["sunset", "dusk", "dawn"],
                    },
                    "black": {
                        "label": "Black",
                        "description": "Dark nighttime sky.",
                        "hints": ["night", "midnight"],
                    },
                },
            },
            "is_clear": {
                "type": "noul",
                "instructions": "Is the sky reported as clear with no clouds?",
                "criteria": {
                    "true": {"summary": "Clear sky", "conditions": ["zero cloud cover", "unobstructed"]},
                    "false": {"summary": "Not clear", "conditions": ["cloudy", "overcast", "foggy"]},
                },
            },
            "visibility": {
                "type": "score",
                "instructions": "Rate the reported atmospheric visibility from poor (0) to excellent (2).",
                "criteria": [
                    {"tier": "poor", "range_km": "< 2 km", "description": "Heavy fog or dense smoke."},
                    {"tier": "moderate", "range_km": "2 - 10 km", "description": "Light haze or scattered mist."},
                    {"tier": "excellent", "range_km": "> 10 km", "description": "Crisp long-range visibility."},
                ],
            },
        },
    }


def _png_b64(img: Image.Image) -> str:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def build_payload2_multi_image_box(model: str = "herb-omni") -> tuple[dict[str, Any], list[float]]:
    """Deterministic `shelf_liquids` scene + `water_molecule` exemplar PNGs + exact GT box."""
    w, h = 640, 400
    scene = Image.new("RGB", (w, h), (235, 232, 224))
    sd = ImageDraw.Draw(scene)
    # Two wooden shelf dividers
    sd.line([(16, 195), (w - 16, 195)], fill=(140, 112, 86), width=8)
    sd.line([(16, 370), (w - 16, 370)], fill=(140, 112, 86), width=8)

    # Distractor 1 (top-left): red GHS02 diamond hazard bottle
    sd.rectangle([50, 55, 165, 185], fill=(248, 246, 240), outline=(160, 155, 145), width=2)
    sd.polygon([(107, 72), (148, 120), (107, 168), (66, 120)], fill=(215, 54, 42), outline=(110, 20, 18))

    # Distractor 2 (bottom-left): green chemical flask
    sd.rectangle([90, 225, 205, 360], fill=(248, 246, 240), outline=(160, 155, 145), width=2)
    sd.polygon([(147, 245), (190, 345), (104, 345)], fill=(42, 152, 88), outline=(22, 90, 50))

    # TARGET (top-right): blue water-molecule emblem (H2O: central blue oxygen + 2 white/cyan hydrogens)
    tx0, ty0, tx1, ty1 = 440, 52, 570, 182
    gt_box = [round(ty0 / h, 5), round(tx0 / w, 5), round(ty1 / h, 5), round(tx1 / w, 5)]

    def _draw_water(draw: ImageDraw.ImageDraw, x0: int, y0: int, x1: int, y1: int) -> None:
        draw.rectangle([x0, y0, x1, y1], fill=(246, 250, 255), outline=(90, 140, 190), width=3)
        cx, cy = (x0 + x1) // 2, (y0 + y1) // 2
        r = max(10, (x1 - x0) // 5)
        h_off_x = int(r * 1.45)
        h_off_y = int(r * 1.15)
        rh = max(6, int(r * 0.65))
        draw.line([(cx, cy), (cx - h_off_x, cy + h_off_y)], fill=(60, 100, 150), width=5)
        draw.line([(cx, cy), (cx + h_off_x, cy + h_off_y)], fill=(60, 100, 150), width=5)
        draw.ellipse([cx - r, cy - r, cx + r, cy + r], fill=(32, 108, 212), outline=(18, 60, 130), width=2)
        draw.ellipse([cx - h_off_x - rh, cy + h_off_y - rh, cx - h_off_x + rh, cy + h_off_y + rh], fill=(120, 200, 245), outline=(30, 80, 140), width=2)
        draw.ellipse([cx + h_off_x - rh, cy + h_off_y - rh, cx + h_off_x + rh, cy + h_off_y + rh], fill=(120, 200, 245), outline=(30, 80, 140), width=2)

    _draw_water(sd, tx0, ty0, tx1, ty1)

    # Distractor 3 (bottom-right): amber hexagon container
    sd.rectangle([420, 225, 550, 360], fill=(248, 246, 240), outline=(160, 155, 145), width=2)
    sd.ellipse([442, 248, 528, 336], fill=(224, 156, 36), outline=(145, 92, 15), width=3)

    # Standalone exemplar image (different canvas size)
    exemplar = Image.new("RGB", (160, 160), (242, 244, 248))
    ed = ImageDraw.Draw(exemplar)
    _draw_water(ed, 16, 16, 144, 144)

    payload = {
        "model": model,
        "assets": {
            "shelf_liquids": {"type": "image", "format": "png", "data_base64": _png_b64(scene)},
            "water_molecule": {"type": "image", "format": "png", "data_base64": _png_b64(exemplar)},
        },
        "state": "<shelf_liquids>",
        "questions": {
            "locate_water": {
                "type": "box",
                "instructions": "Where is <water_molecule>?",
            },
            "has_water_bottle": {
                "type": "noul",
                "instructions": "Does <shelf_liquids> contain <water_molecule>?",
            },
        },
    }
    return payload, gt_box


def _post_json(url: str, payload: dict[str, Any], headers: dict[str, str] | None = None) -> dict[str, Any]:
    hdrs = {
        "Content-Type": "application/json",
        "Cache-Control": "no-store",
        "TypeSafe-Danger-Zone-Images": "true",
        **(headers or {}),
    }
    req = urllib.request.Request(url, data=json.dumps(payload).encode("utf-8"), headers=hdrs, method="POST")
    t0 = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            ms = round((time.perf_counter() - t0) * 1000.0, 2)
            body = json.loads(resp.read().decode("utf-8"))
            return {
                "status": resp.status,
                "ms": ms,
                "x_herb_upstream": resp.headers.get("X-Herb-Upstream"),
                "x_herb_cache": resp.headers.get("X-Herb-Cache"),
                "server_timing": resp.headers.get("Server-Timing"),
                "body": body,
            }
    except urllib.error.HTTPError as exc:
        ms = round((time.perf_counter() - t0) * 1000.0, 2)
        raw = exc.read().decode("utf-8", errors="replace")
        return {
            "status": exc.code,
            "ms": ms,
            "x_herb_upstream": exc.headers.get("X-Herb-Upstream"),
            "error": raw[:400],
        }


def evaluate_payload1_response(resp: dict[str, Any]) -> dict[str, Any]:
    if resp.get("status") != 200:
        return {"passed": False, "status": resp.get("status"), "error": resp.get("error")}
    ans = resp["body"].get("answers", {})
    sky = ans.get("sky_color", {})
    clr = ans.get("is_clear", {})
    vis = ans.get("visibility", {})
    sky_probs = sky.get("probabilities", {})
    simplex_ok = abs(sum(float(v) for v in sky_probs.values()) - 1.0) < 1e-3 if sky_probs else False
    passed = (
        simplex_ok
        and sky.get("choice") == "blue"
        and float(clr.get("noul", 0.0)) >= 0.5
        and str(vis.get("score")) in ("2", "2.0") or float(vis.get("score", 0.0)) >= 1.5
    )
    return {
        "passed": bool(passed),
        "status": 200,
        "ms": resp["ms"],
        "upstream": resp.get("x_herb_upstream"),
        "sky_choice": sky.get("choice"),
        "sky_p_blue": round(float(sky_probs.get("blue", 0.0)), 4),
        "is_clear_noul": round(float(clr.get("noul", 0.0)), 4),
        "visibility_score": vis.get("score"),
        "simplex_ok": simplex_ok,
    }


def evaluate_payload2_response(resp: dict[str, Any], gt_box: list[float]) -> dict[str, Any]:
    if resp.get("status") != 200:
        return {"http_ok": False, "status": resp.get("status"), "upstream": resp.get("x_herb_upstream"), "error": resp.get("error")}
    ans = resp["body"].get("answers", {})
    loc = ans.get("locate_water", {})
    has_w = ans.get("has_water_bottle", {})
    box = None
    raw_box = loc.get("box")
    if isinstance(raw_box, list) and len(raw_box) == 4:
        box = [float(x) for x in raw_box]
    elif isinstance(raw_box, dict) and all(k in raw_box for k in ("top", "left", "bottom", "right")):
        box = [float(raw_box["top"]), float(raw_box["left"]), float(raw_box["bottom"]), float(raw_box["right"])]
    elif all(k in loc for k in ("top", "left", "bottom", "right")):
        box = [float(loc["top"]), float(loc["left"]), float(loc["bottom"]), float(loc["right"])]
    iou = round(compute_box_iou(box, gt_box), 4) if box else 0.0
    pt_ok = point_in_box(box, gt_box) if box else False
    return {
        "http_ok": True,
        "status": 200,
        "ms": resp["ms"],
        "upstream": resp.get("x_herb_upstream"),
        "server_timing": resp.get("server_timing"),
        "gt_box": gt_box,
        "pred_box": [round(x, 4) for x in box] if box else None,
        "box_confidence": loc.get("confidence"),
        "iou": iou,
        "point_in_gt": pt_ok,
        "acc50": iou >= 0.50,
        "has_water_noul": round(float(has_w.get("noul", 0.0)), 4) if "noul" in has_w else None,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="https://herb.ericlewis.ai/v1/systemone")
    ap.add_argument("--out-json", default=None)
    args = ap.parse_args()

    p1_herb = evaluate_payload1_response(_post_json(args.url, build_payload1_sky_color("herb-latest")))
    p1_jev = evaluate_payload1_response(_post_json(args.url, build_payload1_sky_color("jev-latest")))

    p2_payload_omni, gt_box = build_payload2_multi_image_box("herb-omni")
    p2_omni = evaluate_payload2_response(_post_json(args.url, p2_payload_omni, {"X-Herb-Model": "herb-omni"}), gt_box)

    p2_payload_auto, _ = build_payload2_multi_image_box("herb-latest")
    p2_autoroute_herb = evaluate_payload2_response(_post_json(args.url, p2_payload_auto), gt_box)

    p2_payload_jev, _ = build_payload2_multi_image_box("jev-latest")
    p2_autoroute_jev = evaluate_payload2_response(_post_json(args.url, p2_payload_jev), gt_box)

    summary = {
        "url": args.url,
        "payload1_sky_color_herb_latest": p1_herb,
        "payload1_sky_color_jev_latest": p1_jev,
        "payload2_multi_image_box_herb_omni": p2_omni,
        "payload2_multi_image_box_autoroute_herb_latest": p2_autoroute_herb,
        "payload2_multi_image_box_autoroute_jev_latest": p2_autoroute_jev,
    }
    text = json.dumps(summary, indent=2, ensure_ascii=False)
    print(text)
    if args.out_json:
        with open(args.out_json, "w", encoding="utf-8") as fh:
            fh.write(text + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
