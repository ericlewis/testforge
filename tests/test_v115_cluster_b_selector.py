"""Regression tests for `scripts/select_v115_cluster_b_winner.py` matching `grade_v115_candidate.py`."""

from __future__ import annotations

import json
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT / "scripts"))

from select_v115_cluster_b_winner import extract_grade_record, rank_grade_dir  # noqa: E402


def _make_grade(
    *,
    cand_ref: str,
    verdict: str = "GO",
    h2_macro: float = 0.72,
    decisive_pair_rate: float = 0.65,
    overall_acc: float = 0.80,
    rt_other_fp: float = 0.05,
    v11_acc: float = 0.87,
) -> dict:
    return {
        "candidate_ref": cand_ref,
        "gates": {"verdict": verdict, "passed_count": 6 if verdict == "GO" else 4, "failed_count": 0 if verdict == "GO" else 2},
        "candidate": {
            "h2_probe": {"macro_acc": h2_macro},
            "entity_other": {
                "overall": {"acc": overall_acc},
                "paired_transfer": {"decisive_pair_rate": decisive_pair_rate},
                "by_workflow": {"repair_triage": {"other_fp_rate": rt_other_fp}},
            },
            "v11_val": {"acc": v11_acc},
        },
    }


def test_extracts_exact_grade_v115_schema() -> None:
    rec = extract_grade_record(
        _make_grade(
            cand_ref="/runs/arm_go",
            verdict="GO",
            h2_macro=0.75,
            decisive_pair_rate=0.68,
            rt_other_fp=0.06,
            v11_acc=0.88,
        ),
        "arm_go",
    )
    assert rec.go is True
    assert rec.h2 == 0.75
    assert rec.ent == 0.68
    assert rec.rt_other_fp == 0.06
    assert rec.v11 == 0.88
    assert abs(rec.score - (10.0 + 0.75 + 0.68 + 0.44)) < 1e-9


def test_go_candidate_beats_high_raw_nogo_candidate(tmp_path: Path) -> None:
    (tmp_path / "01_nogo_trap.json").write_text(
        json.dumps(_make_grade(cand_ref="/runs/nogo_trap", verdict="NO-GO", h2_macro=0.95, decisive_pair_rate=0.95, rt_other_fp=0.02, v11_acc=0.95)),
        encoding="utf-8",
    )
    (tmp_path / "02_true_go.json").write_text(
        json.dumps(_make_grade(cand_ref="/runs/true_go", verdict="GO", h2_macro=0.70, decisive_pair_rate=0.60, rt_other_fp=0.04, v11_acc=0.86)),
        encoding="utf-8",
    )
    winner, lb = rank_grade_dir(tmp_path)
    assert winner == "/runs/true_go"
    assert lb[0]["go"] is True
    assert lb[1]["go"] is False


def test_repair_triage_other_fp_penalty_threshold(tmp_path: Path) -> None:
    (tmp_path / "high_fp.json").write_text(
        json.dumps(_make_grade(cand_ref="/runs/high_fp", verdict="GO", rt_other_fp=0.30)),
        encoding="utf-8",
    )
    (tmp_path / "low_fp.json").write_text(
        json.dumps(_make_grade(cand_ref="/runs/low_fp", verdict="GO", rt_other_fp=0.10)),
        encoding="utf-8",
    )
    winner, lb = rank_grade_dir(tmp_path)
    assert winner == "/runs/low_fp"
    assert abs((lb[0]["score"] - lb[1]["score"]) - 0.30) < 1e-4


def test_fallback_to_overall_acc_when_paired_transfer_absent() -> None:
    payload = _make_grade(cand_ref="/runs/no_pt", verdict="GO", overall_acc=0.81)
    del payload["candidate"]["entity_other"]["paired_transfer"]
    rec = extract_grade_record(payload, "no_pt")
    assert rec.ent == 0.81


def test_empty_grades_dir_uses_fallback(tmp_path: Path) -> None:
    lb_out = tmp_path / "lb.json"
    winner, lb = rank_grade_dir(tmp_path / "missing", out_leaderboard=lb_out, fallback_dir="/fallback/init")
    assert winner == "/fallback/init"
    assert lb == []
    assert lb_out.is_file()


def test_missing_optional_blocks_default_to_zero() -> None:
    rec = extract_grade_record({"candidate_ref": "/runs/min", "gates": {"verdict": "NO-GO"}, "candidate": {"h2_probe": None, "entity_other": None, "v11_val": None}}, "min")
    assert rec.go is False
    assert rec.h2 == 0.0
    assert rec.ent == 0.0
    assert rec.v11 == 0.0
    assert rec.score == 0.0


def test_deterministic_tie_break(tmp_path: Path) -> None:
    (tmp_path / "cand_a.json").write_text(json.dumps(_make_grade(cand_ref="/runs/cand_a")), encoding="utf-8")
    (tmp_path / "cand_b.json").write_text(json.dumps(_make_grade(cand_ref="/runs/cand_b")), encoding="utf-8")
    winner, lb = rank_grade_dir(tmp_path)
    assert winner == "/runs/cand_b"
    assert len(lb) == 2
