"""Regression tests for `noul` polarity and `teacher_probs` key alignment in `train_herb_380m_8gpu.py`."""

from __future__ import annotations

import sys
from pathlib import Path

_REPO = Path(__file__).resolve().parent.parent
for _p in (str(_REPO / "src"), str(_REPO / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from train_herb_380m_8gpu import _extract_teacher_probs, _resolve_gold_index  # noqa: E402


def test_noul_true_is_index_0_matching_modeling_herb_and_render_rs() -> None:
    """modeling_herb._prepare_question_spec(kind='noul') & render.rs use ['true', 'false']."""
    perm_keys = ["true", "false"]
    assert _resolve_gold_index("noul", True, perm_keys, None) == 0
    assert _resolve_gold_index("noul", False, perm_keys, None) == 1
    assert _resolve_gold_index("noul", {"label": "true"}, perm_keys, None) == 0
    assert _resolve_gold_index("noul", {"label": "false"}, perm_keys, None) == 1
    assert _resolve_gold_index("noul", 1, perm_keys, None) == 0
    assert _resolve_gold_index("noul", 0, perm_keys, None) == 1
    assert _resolve_gold_index("noul", {"noul": 1.0}, perm_keys, None) == 0
    assert _resolve_gold_index("noul", {"noul": 0.0}, perm_keys, None) == 1
    assert _resolve_gold_index("noul", {"noul": 0.85}, perm_keys, None) == 0
    assert _resolve_gold_index("noul", {"noul": 0.15}, perm_keys, None) == 1
    assert _resolve_gold_index("noul", {"choice": "false"}, perm_keys, None) == 1
    assert _resolve_gold_index("noul", 0.8, perm_keys, None) == 0
    assert _resolve_gold_index("noul", 0.2, perm_keys, None) == 1
    assert _resolve_gold_index("noul", "yes", [], None) == 0
    assert _resolve_gold_index("noul", "no", [], None) == 1


def test_teacher_probs_extraction_for_choice_noul_and_score() -> None:
    noul_tp = {"q": {"true": 0.92, "false": 0.08}}
    assert _extract_teacher_probs({"teacher_probs": noul_tp}, ["true", "false"]) == [0.92, 0.08]

    score_keys = ["low", "medium", "high"]
    score_tp = {"q": {"low": 0.1, "medium": 0.3, "high": 0.6}}
    assert _extract_teacher_probs({"teacher_probs": score_tp}, score_keys) == [0.1, 0.3, 0.6]

    choice_keys = ["b", "a"]
    choice_tp = {"q": {"a": 0.25, "b": 0.75}}
    assert _extract_teacher_probs({"teacher_probs": choice_tp}, choice_keys) == [0.75, 0.25]
