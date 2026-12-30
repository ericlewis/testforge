"""Unit tests for P1 option-count-bucketed pure-temperature calibration."""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_ROOT / "src"))
if str(_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(_ROOT / "scripts"))

from fit_herb_v2_calib import fit_choice_calibration
from preflight_loop_guard import check_calib_json
from testforge.eval.di_herb_v2_engine import apply_calibration, choice_option_bucket


def _softmax(z: np.ndarray) -> np.ndarray:
    x = z - np.max(z)
    e = np.exp(x)
    return e / np.sum(e)


def test_choice_option_bucket_boundaries() -> None:
    assert choice_option_bucket(2) == "2"
    assert choice_option_bucket(3) == "3-4"
    assert choice_option_bucket(4) == "3-4"
    assert choice_option_bucket(5) == "5-9"
    assert choice_option_bucket(9) == "5-9"
    assert choice_option_bucket(10) == "10+"
    assert choice_option_bucket(26) == "10+"


def test_bucketed_calibration_application_and_fallback() -> None:
    cal = {
        "choice": {"T": 1.2, "buckets": {"2": 0.8, "3-4": 1.5, "5-9": 2.0}},
        "noul": {"T": 1.1, "b": 0.0},
    }
    raw_3 = {"a": 0.6, "b": 0.3, "c": 0.1}
    raw_12 = {f"o{i}": (0.35 if i == 0 else 0.65 / 11.0) for i in range(12)}
    ans = {
        "q3": {"type": "choice", "choice": "a", "probabilities": dict(raw_3)},
        "q12": {"type": "choice", "choice": "o0", "probabilities": dict(raw_12)},
        "qb": {"type": "noul", "noul": 0.8},
    }
    apply_calibration(ans, cal)

    exp_3 = _softmax(np.log(np.array([0.6, 0.3, 0.1])) / 1.5)
    np.testing.assert_allclose([ans["q3"]["probabilities"][k] for k in ("a", "b", "c")], exp_3, atol=1e-9)

    exp_12 = _softmax(np.log(np.array(list(raw_12.values()))) / 1.2)
    np.testing.assert_allclose(list(ans["q12"]["probabilities"].values()), exp_12, atol=1e-9)

    # Pure temperature preserves top-1 choice and keeps probabilities normalized.
    assert ans["q3"]["choice"] == "a"
    assert ans["q12"]["choice"] == "o0"
    assert abs(sum(ans["q3"]["probabilities"].values()) - 1.0) < 1e-12
    assert math.isfinite(ans["qb"]["noul"])


def test_fit_choice_calibration_and_preflight_guard(tmp_path: Path) -> None:
    rng = np.random.default_rng(7)
    logits_list: list[np.ndarray] = []
    golds: list[int] = []
    # Overconfident 3-option questions vs underconfident 10-option questions
    for _ in range(60):
        lg = np.array([2.5, 0.0, -0.5]) + rng.normal(0, 0.6, size=3)
        logits_list.append(lg)
        golds.append(int(rng.random() < 0.7))
    for _ in range(60):
        lg = np.zeros(10)
        lg[0] = 0.7
        logits_list.append(lg + rng.normal(0, 0.15, size=10))
        golds.append(0)

    c_cfg, stats = fit_choice_calibration(logits_list, golds, bucket_choice=True, min_bucket_samples=30)
    assert set(c_cfg["buckets"].keys()) == {"2", "3-4", "5-9", "10+"}
    assert stats["buckets"]["2"]["source"] == "fallback_flat"
    assert stats["buckets"]["3-4"]["source"] == "fitted"
    assert stats["buckets"]["10+"]["source"] == "fitted"
    assert c_cfg["buckets"]["3-4"] > c_cfg["buckets"]["10+"]

    good = tmp_path / "calib_good.json"
    good.write_text(json.dumps({"choice": c_cfg, "noul": {"T": 1.0, "b": 0.0}}), encoding="utf-8")
    ok, rep = check_calib_json(good)
    assert ok and not rep["errors"]

    bad = tmp_path / "calib_bad.json"
    bad.write_text(json.dumps({"choice": {"T": 1.0, "buckets": {"2": 0.0, "3-4": 1.2}}}), encoding="utf-8")
    ok_bad, rep_bad = check_calib_json(bad)
    assert not ok_bad
    assert any("choice.buckets['2']" in e for e in rep_bad["errors"])
