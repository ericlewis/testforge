"""Tests for HER-32 no-cost External Workflow Pilot preparation harness."""

from __future__ import annotations

import importlib.util
import json
import sys
import tempfile
from pathlib import Path
from typing import Any

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
PILOT_PREP_PATH = REPO_ROOT / "examples" / "pilot_shadow_prep.py"


def _load_pilot_mod() -> Any:
    spec = importlib.util.spec_from_file_location("pilot_shadow_prep", PILOT_PREP_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["pilot_shadow_prep"] = mod
    spec.loader.exec_module(mod)
    return mod


def test_deterministic_baseline_uses_literal_match_and_escalates_linguistic(tmp_path: Path) -> None:
    mod = _load_pilot_mod()
    report = mod.run_isolated_shadow_prep(shadow_dir=tmp_path / "shadow", repo_root=REPO_ROOT)

    assert report["prod_pointer_mutated"] is False
    assert report["evaluation_mode"] == "workflow_only_evaluation"
    assert "not_a_matched_training_comparison" in report["training_control_status"]

    base = report["deterministic_baseline"]
    assert base["integrity_verified"] is True, base["integrity_errors"]
    sc = base["scorecard"]
    # Linguistic pairs cannot be solved by deterministic literal regex alone
    assert sc["behavior_receipt"]["both_sides_correct_rate"] == 0.0
    # Deterministic literal serial cases run via route_kind=deterministic_literal_match
    assert sc["use_receipt"]["deterministic_literal_code_share"] > 0.0
    assert sc["use_receipt"]["verdict_scope"] == "offline_research_verdict_only_underpowered"

    # Model-only automated denominator must stay 0 for the zero-model baseline
    scoped = base["scoped_auto_risk"]
    assert scoped["model_only_automated"]["independent_families"] == 0
    assert scoped["deterministic_literal_automated"]["independent_families"] >= 1


def test_scoped_auto_risk_enforces_independent_149_family_gate(tmp_path: Path) -> None:
    mod = _load_pilot_mod()

    def _write_fixture(n_rows: int, *, n_unique_families: int, err_at: int | None = None) -> tuple[Path, Path]:
        p_path = tmp_path / f"preds_{n_rows}_{n_unique_families}.jsonl"
        k_path = tmp_path / f"keys_{n_rows}_{n_unique_families}.jsonl"
        p_lines, k_lines = [], []
        for i in range(n_rows):
            fam = f"fam_{i % n_unique_families}"
            rid = f"req_{i}"
            action = "propose_review_await_original" if err_at == i else "propose_verification_present"
            p_lines.append(
                json.dumps(
                    {
                        "request_id": rid,
                        "outcome": {
                            "action": action,
                            "automated": True,
                            "route_kind": "model_linguistic_judgment",
                        },
                        "readout_receipt": {"unsupported_reason": None},
                    }
                )
            )
            k_lines.append(
                json.dumps(
                    {
                        "request_id": rid,
                        "source_family_id": fam,
                        "expected_policy_action": "propose_verification_present",
                    }
                )
            )
        p_path.write_text("\n".join(p_lines) + "\n", encoding="utf-8")
        k_path.write_text("\n".join(k_lines) + "\n", encoding="utf-8")
        return p_path, k_path

    # 148 zero-error independent families is still underpowered (< 149)
    p148, k148 = _write_fixture(148, n_unique_families=148)
    r148 = mod.compute_scoped_auto_risk(p148, k148)
    assert r148["model_only_automated"]["underpowered"] is True
    assert r148["model_only_automated"]["meets_bound"] is False

    # 200 rows sharing only 10 families must NOT inflate n beyond 10
    p_dup, k_dup = _write_fixture(200, n_unique_families=10)
    r_dup = mod.compute_scoped_auto_risk(p_dup, k_dup)
    assert r_dup["model_only_automated"]["independent_families"] == 10
    assert r_dup["model_only_automated"]["meets_bound"] is False

    # 149 zero-error independent families passes <2% 95% upper bound
    p149, k149 = _write_fixture(149, n_unique_families=149)
    r149 = mod.compute_scoped_auto_risk(p149, k149)
    assert r149["model_only_automated"]["independent_families"] == 149
    assert r149["model_only_automated"]["underpowered"] is False
    assert r149["model_only_automated"]["exact_binomial_95_risk_ucb"] <= 0.02
    assert r149["model_only_automated"]["meets_bound"] is True

    # 1 error in 149 families fails <2% bound
    p149_err, k149_err = _write_fixture(149, n_unique_families=149, err_at=7)
    r149_err = mod.compute_scoped_auto_risk(p149_err, k149_err)
    assert r149_err["model_only_automated"]["family_errors"] == 1
    assert r149_err["model_only_automated"]["meets_bound"] is False


def test_shadow_prep_refuses_box_data_dir_and_runs_mock_herb_adapter(tmp_path: Path) -> None:
    mod = _load_pilot_mod()
    from testforge.box.engines import HerbSystemOneEngineAdapter

    with pytest.raises(ValueError, match="Refusing to run shadow prep inside tracked box_data"):
        mod.run_isolated_shadow_prep(shadow_dir=REPO_ROOT / "box_data" / "unsafe_shadow", repo_root=REPO_ROOT)

    def mock_transport(url: str, headers: dict[str, str], body: bytes, timeout: float) -> tuple[int, dict[str, str], bytes]:
        req = json.loads(body.decode("utf-8"))
        qs = req["questions"]
        answers: dict[str, Any] = {}
        for qid, qspec in qs.items():
            qtype = qspec["type"]
            if qtype == "noul":
                answers[qid] = {"type": "noul", "noul": 0.92}
            elif qtype == "choice":
                keys = list(qspec["criteria"].keys())
                probs = {k: (0.9 if i == 0 else 0.1 / max(1, len(keys) - 1)) for i, k in enumerate(keys)}
                answers[qid] = {"type": "choice", "choice": keys[0], "confidence": 0.9, "probabilities": probs}
            else:
                n = len(qspec["criteria"])
                probs = {str(i): (0.7 if i == 0 else 0.3 / max(1, n - 1)) for i in range(n)}
                answers[qid] = {"type": "score", "score": 0.3, "confidence": 0.7, "probabilities": probs}
        payload = {"model": req["model"], "answers": answers, "usage": {"input_tokens": 210}}
        return (
            200,
            {"server-timing": "infer;dur=4.1, total;dur=4.5", "x-herb-upstream": "herb-150m"},
            json.dumps(payload).encode("utf-8"),
        )

    adapter = HerbSystemOneEngineAdapter(model="herb-150m", orders=1, no_store=True, transport=mock_transport)
    report = mod.run_isolated_shadow_prep(
        shadow_dir=tmp_path / "isolated_shadow",
        repo_root=REPO_ROOT,
        candidate_engine=adapter,
    )
    cand = report["candidate_shadow"]
    assert cand["integrity_verified"] is True
    assert cand["orders"] == 1
    assert cand["last_telemetry"]["usage"] == {"input_tokens": 210}
    assert cand["promotion_gate_status"]["use_gate_passed"] is False
    md = mod.format_markdown_summary(report)
    assert "workflow_only_evaluation" in md
