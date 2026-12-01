"""Unit tests for `testforge.eval.di_herb_engine`."""

from __future__ import annotations

import os
import pytest

from testforge.eval.di_herb_engine import (
    DEFAULT_MAX_SEQ_LEN,
    HerbEngine,
    Unsupported,
    apply_spark_triton_guard,
    normalize_question_spec,
)


class _DummyHerbModel:
    def __init__(self, *, raise_exc: Exception | None = None) -> None:
        self.raise_exc = raise_exc
        self.calls: list[dict] = []

    def ask_many(self, state, q_list, *, orders=1, max_seq_len=32768, on_overflow="error"):
        self.calls.append(
            {
                "state": state,
                "q_list": q_list,
                "orders": orders,
                "max_seq_len": max_seq_len,
                "on_overflow": on_overflow,
            }
        )
        if self.raise_exc is not None:
            raise self.raise_exc
        return [
            {
                "type": q["type"],
                "choice": "a",
                "probabilities": {"a": 0.8, "b": 0.2},
            }
            for q in q_list
        ]


def test_normalize_question_spec_choice_verify_score():
    c = normalize_question_spec({"type": "choice", "instructions": "Pick", "criteria": {"a": "A", "b": "B"}})
    assert c["type"] == "choice"
    assert c["options"] == {"a": "A", "b": "B"}

    v = normalize_question_spec({"kind": "verify", "instructions": "True?"})
    assert v["type"] == "noul"
    assert v["kind"] == "noul"

    s = normalize_question_spec({"type": "score", "criteria": ["low", "high"]})
    assert s["type"] == "score"
    assert s["levels"] == ["low", "high"]
    assert s["question"] == ""


def test_herb_engine_enforces_no_truncation_and_32k_default():
    dummy = _DummyHerbModel()
    engine = HerbEngine(_model_instance=dummy, orders=2)
    assert engine.max_seq_len == DEFAULT_MAX_SEQ_LEN == 32768
    assert engine.on_overflow == "error"
    assert engine.provenance["on_overflow"] == "error"
    assert engine.provenance["max_seq_len"] == 32768

    resp, raw = engine("hello state", {"q1": {"type": "choice", "instructions": "Pick", "criteria": {"a": "A", "b": "B"}}})
    assert raw is None
    assert resp["model"] == "ericlewis/herb-150m"
    assert resp["answers"]["q1"]["choice"] == "a"
    assert dummy.calls[0]["max_seq_len"] == 32768
    assert dummy.calls[0]["on_overflow"] == "error"
    assert dummy.calls[0]["orders"] == 2


def test_herb_engine_maps_overflow_value_error_to_unsupported():
    dummy = _DummyHerbModel(
        raise_exc=ValueError("Input (40000 tokens) exceeds max_seq_len=32768 (on_overflow='error').")
    )
    engine = HerbEngine(_model_instance=dummy)
    with pytest.raises(Unsupported, match="exceeds max_seq_len=32768"):
        engine("huge state", {"q1": {"type": "choice", "instructions": "Pick", "criteria": {"a": "A", "b": "B"}}})


def test_herb_engine_reraises_non_capacity_value_error():
    dummy = _DummyHerbModel(raise_exc=ValueError("malformed payload"))
    engine = HerbEngine(_model_instance=dummy)
    with pytest.raises(ValueError, match="malformed payload"):
        engine("state", {"q1": {"type": "choice", "instructions": "Pick", "criteria": {"a": "A", "b": "B"}}})


def test_spark_triton_guard_activates_on_aarch64(monkeypatch):
    monkeypatch.setattr("platform.machine", lambda: "aarch64")
    monkeypatch.delenv("HERB_ALLOW_SPARK_TRITON", raising=False)
    monkeypatch.delenv("TORCHINDUCTOR_DISABLE", raising=False)
    monkeypatch.delenv("HERB_COMPILE", raising=False)
    assert apply_spark_triton_guard() is True
    assert os.environ["TORCHINDUCTOR_DISABLE"] == "1"
    assert os.environ["HERB_COMPILE"] == "0"
