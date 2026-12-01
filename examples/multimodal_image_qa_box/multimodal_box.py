#!/usr/bin/env python3
"""Zero-dependency Multimodal Image QA & Bounding Box using Herb /v1/systemone (herb-omni-fp8)."""

from __future__ import annotations

import base64
import json
import os
import urllib.request
from pathlib import Path
from typing import Any

SAMPLE_PNG_B64 = (
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII="
)


def build_multimodal_payload(
    image_b64: str = SAMPLE_PNG_B64,
    image_format: str = "png",
    model: str = "herb-omni",
) -> dict[str, Any]:
    return {
        "model": model,
        "state": {
            "photo": "<scene>",
        },
        "assets": {
            "scene": {
                "type": "image",
                "format": image_format,
                "data_base64": image_b64,
            }
        },
        "questions": {
            "screen_damaged": {
                "type": "noul",
                "instructions": "Does the device in `photo` show visible screen damage?",
            },
            "triage_action": {
                "type": "choice",
                "instructions": "Select the recommended warranty action for `photo`.",
                "criteria": {
                    "approve_repair": "Visible physical damage requiring repair",
                    "request_photo": "Image is unclear or obstructed",
                    "no_defect": "No visible defect",
                },
            },
            "damage_box": {
                "type": "box",
                "instructions": "Locate the damaged area in `photo`.",
            },
        },
    }


def evaluate_image(
    image_path: str | Path | None = None,
    base_url: str | None = None,
    api_key: str | None = None,
) -> tuple[dict[str, Any], str]:
    if image_path is not None:
        raw = Path(image_path).read_bytes()
        b64 = base64.b64encode(raw).decode("ascii")
        fmt = Path(image_path).suffix.lstrip(".").lower() or "png"
    else:
        b64 = SAMPLE_PNG_B64
        fmt = "png"

    url = (base_url or os.environ.get("HERB_BASE_URL", "https://herb.ericlewis.ai")).rstrip("/")
    key = api_key if api_key is not None else os.environ.get("HERB_API_KEY", "")
    headers = {
        "Content-Type": "application/json",
        "TypeSafe-Danger-Zone-Images": "true",
    }
    if key:
        headers["Authorization"] = f"Bearer {key}"

    body = json.dumps(build_multimodal_payload(b64, fmt)).encode("utf-8")
    req = urllib.request.Request(f"{url}/v1/systemone", data=body, headers=headers, method="POST")
    with urllib.request.urlopen(req, timeout=30) as resp:
        server_timing = resp.headers.get("Server-Timing", "")
        return json.loads(resp.read().decode("utf-8")), server_timing


if __name__ == "__main__":
    result, timing = evaluate_image()
    print("Server-Timing:", timing)
    print("Usage:", result["usage"])
    print("Answers:", json.dumps(result["answers"], indent=2))
