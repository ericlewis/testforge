"""Tests for optional LogCardinalityTemperatureCalibrator integration in native_di03_8gpu."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

from testforge.core.types import softmax_np
from testforge.eval.native_di03_8gpu import _apply_calibrator_to_logits, _load_calibrator


def test_load_calibrator_none_and_zero(tmp_path: Path) -> None:
    assert _load_calibrator(tmp_path) is None

    (tmp_path / "decision_config.json").write_text(
        json.dumps({"cal_a": [0.0, 0.0, 0.0], "cal_b": [0.0, 0.0, 0.0]}),
        encoding="utf-8",
    )
    assert _load_calibrator(tmp_path) is None

    raw = np.array([2.5, -0.5, 0.3], dtype=np.float32)
    out = _apply_calibrator_to_logits(raw, "choice", None)
    assert np.allclose(out, raw)


def test_cal_json_overrides_model_dir_and_preserves_argmax(tmp_path: Path) -> None:
    model_dir = tmp_path / "model"
    model_dir.mkdir()
    (model_dir / "decision_config.json").write_text(
        json.dumps({"cal_a": [0.1, 0.1, 0.1], "cal_b": [0.0, 0.0, 0.0]}),
        encoding="utf-8",
    )

    cal_a = [0.8882, -0.2639, 0.4524]
    cal_b = [-0.0317, 0.4060, 0.4524]
    cal_json = tmp_path / "cal.json"
    cal_json.write_text(json.dumps({"cal_a": cal_a, "cal_b": cal_b}), encoding="utf-8")

    cal = _load_calibrator(model_dir, str(cal_json))
    assert cal is not None

    for q_type, q_idx in (("choice", 0), ("score", 1), ("noul", 2)):
        k = 2 if q_type == "noul" else 6
        logits = np.array([3.1, -0.4, 1.2, 0.5, -1.8, 0.0][:k], dtype=np.float64)
        scaled = _apply_calibrator_to_logits(logits, q_type, cal)
        expected_temp = math.exp(cal_a[q_idx] + cal_b[q_idx] * math.log(k / 2.0))
        assert np.allclose(scaled, logits / expected_temp, atol=1e-9)

        p_raw = softmax_np(logits)
        p_cal = softmax_np(scaled)
        assert int(np.argmax(p_cal)) == int(np.argmax(p_raw))
