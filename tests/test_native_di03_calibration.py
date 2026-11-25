"""Tests for optional LogCardinalityTemperatureCalibrator integration in native_di03_8gpu."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

from testforge.core.types import softmax_np
from testforge.eval.native_di03_8gpu import (
    _apply_calibrator_to_logits,
    _clef_parsed_state,
    _clef_question_options,
    _clef_render,
    _finalize_choice_answer,
    _load_calibrator,
    _option_orders,
)


def test_option_orders_and_averaging() -> None:
    assert _option_orders(2, 1) == [[0, 1]]
    assert _option_orders(2, 4) == [[0, 1], [1, 0]]
    assert _option_orders(3, 4) == [[0, 1, 2], [2, 1, 0], [1, 2, 0], [0, 2, 1]]
    assert _option_orders(6, 2) == [[0, 1, 2, 3, 4, 5], [5, 4, 3, 2, 1, 0]]

    orig = ["B", "A", "C"]
    runs = [
        {"A": 0.6, "B": 0.3, "C": 0.1},
        {"A": 0.2, "B": 0.7, "C": 0.1},
    ]
    ans = _finalize_choice_answer(orig, runs)
    assert ans["type"] == "choice"
    assert ans["choice"] == "B"
    assert list(ans["probabilities"].keys()) == ["B", "A", "C"]
    assert math.isclose(sum(ans["probabilities"].values()), 1.0, rel_tol=1e-9)
    assert math.isclose(ans["probabilities"]["B"], 0.5, rel_tol=1e-9)


def test_clef_render_and_question_options() -> None:
    assert _clef_render("raw string") == "raw string"
    assert _clef_render({"b": 1, "a": [1, 2]}) == '{"a":[1,2],"b":1}'
    assert _clef_parsed_state('{"x": 1}') == {"x": 1}

    noul_opts, _ = _clef_question_options(
        {
            "type": "noul",
            "instructions": "Supported?",
            "criteria": {"false": "Unsupported", "true": "Supported"},
        }
    )
    assert noul_opts == [("true", "Supported"), ("false", "Unsupported")]

    choice_opts, choice_meta = _clef_question_options(
        {
            "type": "choice",
            "instructions": "Pick",
            "criteria": {"option_10": "ten", "option_2": "two", "option_1": "one"},
        }
    )
    assert [k for k, _ in choice_opts] == ["option_1", "option_10", "option_2"]
    assert choice_meta["sorted_keys"] == ["option_1", "option_10", "option_2"]
    assert choice_meta["orig_keys"] == ["option_10", "option_2", "option_1"]

    cf_opts, _ = _clef_question_options(
        {
            "type": "choice",
            "instructions": "Palette",
            "criteria": {"B": ["#111", "#222"], "A": ["#aaa", "#bbb"]},
        }
    )
    assert [
        _clef_render({"option_id": k, "description": desc}) for k, desc in cf_opts
    ] == [
        '{"description":["#aaa","#bbb"],"option_id":"A"}',
        '{"description":["#111","#222"],"option_id":"B"}',
    ]

    score_opts, score_meta = _clef_question_options(
        {"type": "score", "instructions": "Rate", "criteria": ["low", "mid", "high"]}
    )
    assert score_opts == [("0", "low"), ("1", "mid"), ("2", "high")]
    assert score_meta["levels"] == ["0", "1", "2"]
    assert score_meta["legend"] == {"0": "low", "1": "mid", "2": "high"}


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
