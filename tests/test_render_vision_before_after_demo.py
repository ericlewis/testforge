"""Unit tests for scripts/render_vision_before_after_demo.py."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import render_vision_before_after_demo as rvd


def _sample_before_payload(*, wrapped: bool = True) -> dict:
    inner = {
        "schema_version": "omni_realworld_demo_v1",
        "label": "ericlewis/herb-omni@239a25d6",
        "verdict": "NO-GO",
        "n": 11,
        "real_acc": 0.3636,
        "blank_acc": 0.3636,
        "real_minus_blank_lift_pp": 0.0,
        "flip_rate": 0.1818,
        "by_subtask": {
            "color": {"n": 3, "real_acc": 0.6667, "blank_acc": 0.3333, "lift_pp": 33.33, "flip_rate": 0.3333},
            "count": {"n": 3, "real_acc": 0.0, "blank_acc": 0.3333, "lift_pp": -33.33, "flip_rate": 0.3333},
            "defect": {"n": 2, "real_acc": 0.5, "blank_acc": 0.5, "lift_pp": 0.0, "flip_rate": 0.0},
            "ocr": {"n": 3, "real_acc": 0.3333, "blank_acc": 0.3333, "lift_pp": 0.0, "flip_rate": 0.0},
        },
        "examples": [
            {
                "item_id": "defect_phone_cracked_yes",
                "subtask": "defect",
                "kind": "noul",
                "question": "Does the device screen in the image have visible cracks or shattered glass?",
                "gold": "true",
                "real_pred": "true",
                "real_gold_prob": 0.54,
                "real_pred_prob": 0.54,
                "real_ok": True,
                "blank_pred": "true",
                "blank_gold_prob": 0.51,
                "blank_ok": True,
                "flipped": False,
            },
            {
                "item_id": "defect_phone_pristine_no",
                "subtask": "defect",
                "kind": "noul",
                "question": "Does the device screen in the image have visible cracks or shattered glass?",
                "gold": "false",
                "real_pred": "true",
                "real_gold_prob": 0.46,
                "real_pred_prob": 0.54,
                "real_ok": False,
                "blank_pred": "true",
                "blank_gold_prob": 0.49,
                "blank_ok": False,
                "flipped": False,
            },
        ],
    }
    return {"elapsed_sec": 6.4, "candidate": inner} if wrapped else inner


def _sample_after_payload() -> dict:
    return {
        "elapsed_sec": 5.1,
        "candidate": {
            "schema_version": "omni_realworld_demo_v1",
            "label": "omni_v3_wave25_infonce",
            "verdict": "GO",
            "n": 14,
            "real_acc": 0.9286,
            "blank_acc": 0.3571,
            "real_minus_blank_lift_pp": 57.14,
            "flip_rate": 0.7857,
            "by_subtask": {
                "color": {"n": 3, "real_acc": 1.0, "blank_acc": 0.3333, "lift_pp": 66.67, "flip_rate": 0.6667},
                "count": {"n": 3, "real_acc": 1.0, "blank_acc": 0.3333, "lift_pp": 66.67, "flip_rate": 0.6667},
                "defect": {"n": 5, "real_acc": 1.0, "blank_acc": 0.4, "lift_pp": 60.0, "flip_rate": 0.8},
                "ocr": {"n": 3, "real_acc": 0.6667, "blank_acc": 0.3333, "lift_pp": 33.33, "flip_rate": 1.0},
            },
            "examples": [
                {
                    "item_id": "benny_cracked_screen_is_damaged",
                    "subtask": "defect",
                    "kind": "noul",
                    "question": "Is the device screen shown in this photograph visibly cracked or shattered?",
                    "gold": "true",
                    "real_pred": "true",
                    "real_gold_prob": 0.97,
                    "real_pred_prob": 0.97,
                    "real_ok": True,
                    "blank_pred": "false",
                    "blank_gold_prob": 0.12,
                    "blank_ok": False,
                    "flipped": True,
                },
                {
                    "item_id": "defect_phone_cracked_yes",
                    "subtask": "defect",
                    "kind": "noul",
                    "question": "Does the device screen in the image have visible cracks or shattered glass?",
                    "gold": "true",
                    "real_pred": "true",
                    "real_gold_prob": 0.95,
                    "real_pred_prob": 0.95,
                    "real_ok": True,
                    "blank_pred": "false",
                    "blank_gold_prob": 0.22,
                    "blank_ok": False,
                    "flipped": True,
                },
                {
                    "item_id": "defect_phone_pristine_no",
                    "subtask": "defect",
                    "kind": "noul",
                    "question": "Does the device screen in the image have visible cracks or shattered glass?",
                    "gold": "false",
                    "real_pred": "false",
                    "real_gold_prob": 0.93,
                    "real_pred_prob": 0.93,
                    "real_ok": True,
                    "blank_pred": "true",
                    "blank_gold_prob": 0.41,
                    "blank_ok": False,
                    "flipped": True,
                },
            ],
        },
    }


def test_load_realworld_payload_supports_wrapped_and_unwrapped(tmp_path: Path) -> None:
    p_wrapped = tmp_path / "wrapped.json"
    p_unwrapped = tmp_path / "unwrapped.json"
    p_wrapped.write_text(json.dumps(_sample_before_payload(wrapped=True)), encoding="utf-8")
    p_unwrapped.write_text(json.dumps(_sample_before_payload(wrapped=False)), encoding="utf-8")

    w = rvd.load_realworld_payload(p_wrapped)
    u = rvd.load_realworld_payload(p_unwrapped)
    assert w["real_acc"] == pytest.approx(0.3636)
    assert u["real_acc"] == pytest.approx(0.3636)

    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps({"foo": "bar"}), encoding="utf-8")
    with pytest.raises(ValueError, match="missing keys"):
        rvd.load_realworld_payload(bad)


def test_cli_renders_markdown_card_json_summary_and_ood_section(tmp_path: Path) -> None:
    before_path = tmp_path / "omni_v211_realworld_baseline.json"
    after_path = tmp_path / "omni_v3_wave25.json"
    before_ood_path = tmp_path / "before_ood.json"
    after_ood_path = tmp_path / "after_ood.json"
    md_out = tmp_path / "demo_card.md"
    json_out = tmp_path / "demo_summary.json"

    before_path.write_text(json.dumps(_sample_before_payload(wrapped=True)), encoding="utf-8")
    after_path.write_text(json.dumps(_sample_after_payload()), encoding="utf-8")
    before_ood_path.write_text(
        json.dumps(
            {
                "schema_version": "vision_ood_real_vs_blank_gate_v1",
                "benchmarks": {
                    "mme": {"n": 600, "real_acc": 0.5117, "real_minus_blank_lift_pp": -0.17, "flip_rate": 0.1717},
                },
            }
        ),
        encoding="utf-8",
    )
    after_ood_path.write_text(
        json.dumps(
            {
                "schema_version": "vision_ood_real_vs_blank_gate_v1",
                "benchmarks": {
                    "mme": {"n": 600, "real_acc": 0.725, "real_minus_blank_lift_pp": 22.0, "flip_rate": 0.48},
                },
            }
        ),
        encoding="utf-8",
    )

    rc = rvd.main(
        [
            "--before",
            str(before_path),
            "--after",
            str(after_path),
            "--before-ood",
            str(before_ood_path),
            "--after-ood",
            str(after_ood_path),
            "--cracked-screen-image",
            "/tmp/bennys-cracked-screen.jpg",
            "--markdown-out",
            str(md_out),
            "--json-out",
            str(json_out),
        ]
    )
    assert rc == 0

    md = md_out.read_text(encoding="utf-8")
    assert "Founder Vision Before/After Demo Card" in md
    assert "**GO**" in md
    assert "benny_cracked_screen_is_damaged" in md
    assert "defect_phone_pristine_no" in md
    assert "OOD Real-vs-Blank Gate" in md
    assert "https://herb.ericlewis.ai/v1/systemone" in md
    assert "/tmp/bennys-cracked-screen.jpg" in md
    assert '"data_base64"' in md
    assert "output_tokens" not in md

    summary = json.loads(json_out.read_text(encoding="utf-8"))
    assert summary["schema_version"] == "vision_before_after_demo_v1"
    assert summary["verdict"] == "GO"
    assert summary["deltas"]["lift_pp"] == pytest.approx(57.14)
    assert summary["by_subtask"]["defect"]["delta_lift_pp"] == pytest.approx(60.0)
    assert summary["ood_gate"]["mme"]["after_real_acc"] == pytest.approx(0.725)
