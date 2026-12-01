"""Unit tests for scripts/fit_mm_calibration.py."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest

from testforge.calibration.calibrator import LogCardinalityTemperatureCalibrator


def _load_module():
    script_path = Path(__file__).resolve().parents[1] / "scripts" / "fit_mm_calibration.py"
    spec = importlib.util.spec_from_file_location("fit_mm_calibration", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_thermometer_calibrator_matches_core_calibrator():
    mod = _load_module()
    rng = np.random.default_rng(42)
    logits = []
    targets = []
    qtypes = []
    for qt in (0, 1, 2):
        for i in range(60):
            k = 2 if qt == 2 else (2 if i % 3 == 0 else (4 if i % 3 == 1 else 8))
            z = rng.normal(0.0, 3.0, size=k)
            gold = int(np.argmax(z + rng.normal(0.0, 1.0, size=k)))
            y = np.zeros(k, dtype=np.float64)
            y[gold] = 1.0
            logits.append(z.tolist())
            targets.append(y.tolist())
            qtypes.append(qt)

    c_script = mod.ThermometerCalibrator()
    c_core = LogCardinalityTemperatureCalibrator()
    c_script.fit(logits, targets, qtypes)
    c_core.fit(logits, targets, qtypes)

    np.testing.assert_allclose(c_script.a, c_core.a, atol=1e-6)
    np.testing.assert_allclose(c_script.b, c_core.b, atol=1e-6)
    for k in (2, 4, 8):
        for qt in (0, 1, 2):
            assert c_script.temperature(qt, k) == pytest.approx(c_core.temperature(qt, k), abs=1e-7)


def test_extract_target_noul_orders_true_first():
    mod = _load_module()
    # modeling_herb_mm always returns noul logits in [true, false] order
    assert mod._extract_target_for_mm({"probabilities": {"false": 0.8, "true": 0.2}}, "noul", ["false", "true"]) == [
        pytest.approx(0.2),
        pytest.approx(0.8),
    ]
    assert mod._extract_target_for_mm({"probabilities": {"no": 0.3, "yes": 0.7}}, "noul", ["no", "yes"]) == [
        pytest.approx(0.7),
        pytest.approx(0.3),
    ]
    assert mod._extract_target_for_mm({"label": "no"}, "noul", ["no", "yes"]) == [0.0, 1.0]
    assert mod._extract_target_for_mm({"verdict": True}, "noul", ["true", "false"]) == [1.0, 0.0]
    assert mod._extract_target_for_mm({"noul": 1.0}, "noul", ["no", "yes"]) == [1.0, 0.0]
    assert mod._extract_target_for_mm({"noul": 0.0}, "noul", ["no", "yes"]) == [0.0, 1.0]


def test_align_pass_logits_reorders_permuted_choice_keys():
    mod = _load_module()
    meta = {
        "orig_keys": ["entailed", "contradicted", "not_mentioned"],
        "perm_keys": [["contradicted", "entailed", "not_mentioned"]],
    }
    aligned = mod.align_pass_logits([1.5, 4.2, -0.3], "choice", meta)
    assert aligned == [4.2, 1.5, -0.3]
    # noul & score keep pass-0 order unchanged
    assert mod.align_pass_logits([2.0, -1.0], "noul", {}) == [2.0, -1.0]
    assert mod.align_pass_logits([0.1, 0.2, 0.3], "score", {"keys": ["0", "1", "2"]}) == [0.1, 0.2, 0.3]


def test_compute_prob_metrics_improves_overconfident_logits():
    mod = _load_module()
    # Overconfident logits (scale=4.0) with 75% accuracy
    logits = [[4.0, 0.0] for _ in range(75)] + [[4.0, 0.0] for _ in range(25)]
    targets = [[1.0, 0.0] for _ in range(75)] + [[0.0, 1.0] for _ in range(25)]
    qtypes = [2] * 100

    zero_cal = mod.ThermometerCalibrator()
    fitted = mod.ThermometerCalibrator()
    fitted.fit(logits, targets, qtypes)

    pre = mod.compute_prob_metrics(logits, targets, qtypes, zero_cal)["overall"]
    post = mod.compute_prob_metrics(logits, targets, qtypes, fitted)["overall"]
    assert post["accuracy"] == pre["accuracy"]
    assert post["nll"] < pre["nll"]
    assert post["ece"] < pre["ece"]
