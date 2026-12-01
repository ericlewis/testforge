"""CPU unit tests for scripts/stage_mm_v211_calibrated_pack.py."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest


def _load_module():
    script_path = Path(__file__).resolve().parents[1] / "scripts" / "stage_mm_v211_calibrated_pack.py"
    spec = importlib.util.spec_from_file_location("stage_mm_v211_calibrated_pack", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_apply_mm_calibration_patch_enforces_audio_guardrail():
    mod = _load_module()
    base_cfg = {
        "model_type": "herb_multimodal",
        "decision_config": {"cal_a": [0.0, 0.0, 0.0], "cal_b": [0.0, 0.0, 0.0]},
        "vision_cal_a": [0.0, 0.0, 0.0],
        "vision_cal_b": [0.0, 0.0, 0.0],
        "audio_cal_a": [0.0, 0.0, 0.0],
        "audio_cal_b": [0.0, 0.0, 0.0],
        "omni_cal_a": [0.0, 0.0, 0.0],
        "omni_cal_b": [0.0, 0.0, 0.0],
    }
    patch = {
        "decision_config.cal_a": [0.40, 0.41, 0.70],
        "decision_config.cal_b": [0.03, -0.41, 0.0],
        "vision_cal_a": [0.89, 0.0, -0.27],
        "vision_cal_b": [-0.12, 0.0, 0.0],
        "audio_cal_a": [-0.32, 0.0, 0.45],
        "audio_cal_b": [0.05, 0.0, 0.0],
        "omni_cal_a": [-0.05, 0.0, 1.35],
        "omni_cal_b": [0.02, 0.0, 0.0],
    }
    patched, notes = mod.apply_mm_calibration_patch(base_cfg, patch, is_omni=True, enforce_audio_t_ge_1=True)
    assert patched["decision_config"]["release_date"] == "2026-12-01"
    assert patched["decision_config"]["cal_a"] == [0.4, 0.41, 0.7]
    # #151 fixes: vision inherits text noul [2] & score [1]; audio/omni inherit score [1] and clamp T<1 -> 0.0
    assert patched["vision_cal_a"] == [0.89, 0.41, 0.7]
    assert patched["vision_cal_b"] == [-0.12, -0.41, 0.0]
    assert patched["audio_cal_a"] == [0.0, 0.41, 0.45]
    assert patched["audio_cal_b"] == [0.05, -0.41, 0.0]
    assert patched["omni_cal_a"] == [0.0, 0.41, 1.35]
    assert patched["omni_cal_b"] == [0.02, -0.41, 0.0]
    assert any("Audio guardrail" in n for n in notes)
    assert any("Omni guardrail" in n for n in notes)
    assert any("Vision noul guardrail" in n for n in notes)
    assert base_cfg["audio_cal_a"] == [0.0, 0.0, 0.0]


def test_apply_mm_calibration_patch_rejects_non_finite():
    mod = _load_module()
    with pytest.raises(ValueError):
        mod.apply_mm_calibration_patch(
            {"decision_config": {}},
            {"decision_config.cal_a": [float("nan"), 0.0, 0.0]},
            is_omni=False,
        )


def test_stage_single_bundle_non_destructive_and_sha256(tmp_path: Path):
    mod = _load_module()
    src = tmp_path / "src"
    dst = tmp_path / "dst"
    src.mkdir()
    (src / "config.json").write_text(json.dumps({"decision_config": {"cal_a": [0, 0, 0], "cal_b": [0, 0, 0]}}), encoding="utf-8")
    (src / "model.safetensors").write_bytes(b"fakeweights")

    info = mod.stage_single_bundle(
        src,
        dst,
        {"decision_config.cal_a": [0.4, 0.4, 0.7], "decision_config.cal_b": [0.03, -0.4, 0.0]},
        is_omni=False,
    )
    assert info["file_count"] == 2
    assert (dst / "SHA256SUMS").is_file()
    # Original untouched
    orig_cfg = json.loads((src / "config.json").read_text(encoding="utf-8"))
    assert orig_cfg["decision_config"]["cal_a"] == [0, 0, 0]


def test_apply_mm_calibration_patch_clamps_vision_cal_a_min():
    mod = _load_module()
    base_cfg = {
        "model_type": "herb_multimodal",
        "decision_config": {"cal_a": [0.0, 0.0, 0.0], "cal_b": [0.0, 0.0, 0.0]},
        "vision_cal_a": [0.0, 0.0, 0.0],
        "vision_cal_b": [0.0, 0.0, 0.0],
    }
    patch = {
        "decision_config.cal_a": [0.40, 0.41, 0.70],
        "decision_config.cal_b": [0.03, -0.41, 0.0],
        "vision_cal_a": [0.8914, 0.0, -0.2709],
        "vision_cal_b": [-0.12, 0.0, 0.05],
    }
    patched, notes = mod.apply_mm_calibration_patch(
        base_cfg,
        patch,
        is_omni=False,
        inherit_vision_noul_from_text=False,
        inherit_score_from_text=False,
        clamp_vision_cal_a_min=0.0,
    )
    assert patched["vision_cal_a"] == [0.8914, 0.0, 0.0]
    assert patched["vision_cal_b"] == [-0.12, 0.0, 0.05]
    assert len(notes) == 1
    assert "Vision guardrail" in notes[0]

    # Non-finite clamp rejected
    with pytest.raises(ValueError):
        mod.apply_mm_calibration_patch(
            base_cfg,
            patch,
            is_omni=False,
            clamp_vision_cal_a_min=float("nan"),
        )
