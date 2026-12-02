"""Unit tests for deterministic WorkflowEvals-style replay harness (`eval_workflow_replay_v1.py`)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

import eval_workflow_replay_v1 as ewr


def test_suite_determinism_domains_regimes_and_question_specs() -> None:
    s1 = ewr.build_workflow_replay_suite(per_regime=4, seed=1234)
    s2 = ewr.build_workflow_replay_suite(per_regime=4, seed=1234)
    assert [c.case_id for c in s1] == [c.case_id for c in s2]
    assert len(s1) == 4 * 4 * 4  # 4 domains * 4 regimes * 4 per_regime = 64

    by_dom = {d: [c for c in s1 if c.domain == d] for d in ewr.DOMAINS}
    for d, items in by_dom.items():
        assert len(items) == 16
        for r in ewr.REGIMES:
            assert sum(1 for c in items if c.regime == r) == 4
        for c in items:
            qs = c.to_question_specs()
            assert qs["q_action"]["type"] == "choice"
            assert c.gold_action in qs["q_action"]["criteria"]
            assert qs["q_noul"]["type"] == "noul"
            assert set(qs["q_noul"]["criteria"]) == {"true", "false"}
            assert qs["q_score"]["type"] == "score"
            assert list(qs["q_score"]["criteria"].keys()) == ["0", "1", "2", "3", "4"]
            assert c.gold_score in qs["q_score"]["criteria"]


def test_operational_cost_matrix_penalizes_catastrophic_errors_strictly() -> None:
    suite = ewr.build_workflow_replay_suite(per_regime=1, seed=7)
    inv_block = next(c for c in suite if c.domain == "invoice_processing" and c.regime == "decisive_block")
    inv_esc = next(c for c in suite if c.domain == "invoice_processing" and c.regime == "mandatory_escalate")

    assert ewr.score_workflow_action_cost(inv_block, inv_block.gold_action) == 0.0
    assert ewr.score_workflow_action_cost(inv_block, inv_block.escalate_action) == 1.0
    assert ewr.score_workflow_action_cost(inv_block, inv_block.permissive_action) == 10.0
    assert ewr.score_workflow_action_cost(inv_block, "request_amendment") == 4.0
    assert ewr.score_workflow_action_cost(inv_esc, "reject") == 6.0


def test_evaluate_replay_perfect_vs_noisy_and_cli_export(tmp_path: Path) -> None:
    suite = ewr.build_workflow_replay_suite(per_regime=6, seed=99)

    perfect_rep = ewr.evaluate_workflow_replay(
        suite,
        ewr.make_mock_replay_scorer(accuracy=1.0, seed=1),
        label="perfect_mock",
    )
    assert perfect_rep["total_scenarios"] == 96
    assert perfect_rep["total_decisions"] == 288
    assert perfect_rep["overall"]["action_accuracy"] == 1.0
    assert perfect_rep["overall"]["over_deferral_rate"] == 0.0
    assert perfect_rep["overall"]["catastrophic_error_rate"] == 0.0
    assert perfect_rep["overall"]["aurc"] == 0.0

    noisy_out = tmp_path / "replay_report.json"
    noisy_md = tmp_path / "replay_report.md"
    gate_jsonl = tmp_path / "eval_workflow_replay_gate_v1.jsonl"
    rc = ewr.main(
        [
            "--mock-model",
            "--mock-accuracy",
            "0.75",
            "--per-regime",
            "8",
            "--label",
            "noisy_mock",
            "--export-gate-jsonl",
            str(gate_jsonl),
            "--out",
            str(noisy_out),
            "--markdown-out",
            str(noisy_md),
        ]
    )
    assert rc == 0
    rep = json.loads(noisy_out.read_text(encoding="utf-8"))
    assert rep["schema_version"] == "workflow_replay_v1"
    assert rep["total_scenarios"] == 128
    assert set(rep["by_domain"]) == set(ewr.DOMAINS)
    assert set(rep["overall"]["matched_escalation"]) == {"esc_10pct", "esc_20pct", "esc_30pct"}
    assert set(rep["overall"]["selective_risk_at_coverage"]) == {"cov_100pct", "cov_90pct", "cov_75pct", "cov_60pct"}
    assert set(rep["probability_calibration"]["by_kind"]) == {"noul", "choice", "score"}
    assert rep["latency_cost"]["decisions_per_sec"] > 0.0
    assert noisy_md.is_file() and "Workflow Replay v1 Scorecard" in noisy_md.read_text(encoding="utf-8")
    gate_lines = [json.loads(line) for line in gate_jsonl.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(gate_lines) == 128

    with pytest.raises(ValueError):
        ewr.main(["--per-regime", "2"])
