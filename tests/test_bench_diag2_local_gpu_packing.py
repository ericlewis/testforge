"""Unit tests for `scripts/bench_diag2_local_gpu_packing.py`."""

from __future__ import annotations

import pytest

from scripts.bench_diag2_local_gpu_packing import (
    NEEDLE_SCENARIOS,
    answer_to_dist,
    build_budgeted_state,
    compute_isolation_metrics,
    score_needle_answers,
    tv_distance,
)


class _WhitespaceTokenizer:
    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        del add_special_tokens
        return list(range(len(text.split())))


def test_build_budgeted_state_placements_preserve_needle_and_budget():
    tok = _WhitespaceTokenizer()
    needle = NEEDLE_SCENARIOS[0]["needle"]

    for placement in ("start", "middle", "end"):
        txt, ntok = build_budgeted_state(tok, needle, 400, placement)
        assert needle in txt
        assert 300 <= ntok <= 400
        pos = txt.index(needle) / max(1, len(txt))
        if placement == "start":
            assert pos < 0.30
        elif placement == "middle":
            assert 0.25 <= pos <= 0.75
        else:
            assert pos > 0.65

    short_txt, short_tok = build_budgeted_state(tok, needle, 256, "short")
    assert needle in short_txt
    assert short_tok < 256


def test_tv_distance_and_isolation_metrics():
    assert tv_distance({"a": 0.8, "b": 0.2}, {"a": 0.8, "b": 0.2}) == pytest.approx(0.0)
    assert tv_distance({"a": 1.0, "b": 0.0}, {"a": 0.0, "b": 1.0}) == pytest.approx(1.0)

    single = {
        "q1": {"type": "choice", "choice": "billing", "probabilities": {"billing": 0.9, "legal": 0.1}},
        "q2": {"type": "noul", "noul": 0.85},
    }
    packed_same = {
        "q1": {"type": "choice", "choice": "billing", "probabilities": {"billing": 0.89, "legal": 0.11}},
        "q2": {"type": "noul", "noul": 0.85},
    }
    iso_ok = compute_isolation_metrics(single, packed_same)
    assert iso_ok["top_choice_flips"] == 0
    assert iso_ok["max_tv"] == pytest.approx(0.01)

    packed_flip = {
        "q1": {"type": "choice", "choice": "legal", "probabilities": {"billing": 0.3, "legal": 0.7}},
        "q2": {"type": "noul", "noul": 0.85},
    }
    iso_bad = compute_isolation_metrics(single, packed_flip)
    assert iso_bad["top_choice_flips"] == 1
    assert iso_bad["max_tv"] == pytest.approx(0.6)


def test_score_needle_answers_separately_for_choice_noul_score():
    sc = NEEDLE_SCENARIOS[0]
    answers = {
        "q_choice": {"type": "choice", "choice": "billing", "probabilities": {"billing": 0.95, "security": 0.02, "shipping": 0.02, "legal": 0.01}},
        "q_noul_true": {"type": "noul", "noul": 0.92},
        "q_noul_false": {"type": "noul", "noul": 0.04},
        "q_score": {"type": "score", "score": 2.91, "probabilities": {"0": 0.01, "1": 0.02, "2": 0.05, "3": 0.92}},
    }
    scored = score_needle_answers(answers, sc["expected"])
    assert scored["choice"]["correct"] is True
    assert scored["noul_true"]["correct"] is True
    assert scored["noul_false"]["correct"] is True
    assert scored["score"]["correct"] is True
    assert scored["score"]["pred_idx"] == 3
    assert answer_to_dist(answers["q_noul_true"]) == {"true": pytest.approx(0.92), "false": pytest.approx(0.08)}
