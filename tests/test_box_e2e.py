"""End-to-end verification of TypeSafe-in-a-Box + SPEC.md & IMPLEMENTATION.md Contracts:
  - 4 distinct canonical identities & Sev Visibility Accounting
  - Bayes-optimal expected-cost action selection, exact binomial UCB (149-sample rule), debiased ECE & CIs
  - Versioned repair_triage v1.1.0 (proposed routing + Cheaper Rival #1) & invoice_matching transfer
  - Zero-mass / failed-rollout quarantine (never silently coerced to uniform)
  - 7 Intervention Bench probes (incl. cross-request independence & Choice-only geometric rotation pooling)
  - Package 2 SealAdmissionValidator exit tests (no family leakage, permission scoping, determinism)
  - Idempotent event_key capture, revocation lineage flagging, atomic CAS promotion & rollback
  - Prediction-First Sealed Evaluation (Behavior Receipt, Use Receipt w/ 3 denominators, integrity verifier)
  - Step One Benchmark Gate (Amber 150M 42.75 on complete 140,178-request Decision Index 0.3)
  - Live HTTP 5-View Workbench server API on an ephemeral local port
"""

from __future__ import annotations

import json
import os
import tempfile
import threading
import unittest
import urllib.request
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from testforge.box.cases import CaseLibraryStore, IncidentRecord, SealAdmissionValidator
from testforge.box.demo_seed import get_historical_step_one_status, seed_section7_demo
from testforge.box.engines import build_default_engine_registry
from testforge.box.identities import (
    compute_decision_id,
    compute_question_schema_id,
    compute_source_family_id,
    compute_visibility_report,
    compute_visible_state_id,
    exact_binomial_risk_ucb,
    min_independent_samples_for_risk_bound,
    select_min_expected_cost_action,
)
from testforge.box.interventions import InterventionBench
from testforge.box.releases import ShadowModeRunner
from testforge.box.sealed_eval import (
    evaluate_step_one_benchmark_gate,
    freeze_predictions,
    score_sealed_predictions,
    verify_release_scorecard_integrity,
)
from testforge.box.workbench import WorkbenchApp, create_workbench_server
from testforge.box.workflows import WorkflowQuestionSpec, load_workflow_dir, run_workflow
from testforge.calibration.metrics import bootstrap_metric_ci, compute_debiased_ece, compute_useful_automation
from testforge.core.types import DecisionQuestion, OptionSpec, apply_wclip_np
from testforge.eval.unsloth_compat import format_typed_decision_response
from testforge.schemalab.engine import RaoBlackwellMarginalizer

_REPO_ROOT = Path(__file__).resolve().parents[1]
_WORKFLOWS_DIR = _REPO_ROOT / "workflows"


class _ZeroMassEngine:
    """Test engine simulating an upstream provider returning all-zero / incomplete probabilities."""

    release_id = "broken-zero-mass-engine"
    backend_kind = "test_stub"

    def predict_workflow(
        self,
        *,
        state: dict[str, Any],
        state_text: str,
        questions: Sequence[WorkflowQuestionSpec],
        drop_label_names: bool = False,
        grouped_mode: bool = True,
    ) -> dict[str, dict[str, Any]]:
        return {q.qid: {"probs": [0.0] * len(q.options)} for q in questions}


class _AlwaysFailingTeacher:
    """Test teacher stub whose logprob calls always fail (verifies zero-mass quarantine)."""

    async def complete(self, **kwargs: Any) -> Any:
        raise RuntimeError("Simulated API timeout / missing logprobs")


class TestTypeSafeInABoxE2E(unittest.TestCase):
    def test_four_distinct_identities_and_sev_visibility_accounting(self) -> None:
        st = {"ticket": "RMA-1", "text": "The loaner passed. We still need to test your original."}
        st_id = compute_visible_state_id(st)
        qs1 = compute_question_schema_id("noul", "Did customer unit pass?", ["No", "Yes"], "audited_fact")
        qs2 = compute_question_schema_id("choice", "Requested remedy?", ["Repair", "Replace"], "reviewer_consensus")
        d1 = compute_decision_id(st_id, qs1, "audited_fact")
        d2 = compute_decision_id(st_id, qs2, "reviewer_consensus")
        self.assertNotEqual(d1, d2)
        self.assertTrue(compute_source_family_id("repair", "serial_binding").startswith("fam_"))

        long_state = " ".join(["evidence"] * 400)
        long_opt = " ".join(["definition"] * 120)
        vis = compute_visibility_report(
            long_state,
            [{"qid": "q1", "prompt": "Route?", "options": [{"id": "a", "label": "A", "rendered": long_opt}]}],
            max_seq_tokens=300,
            max_option_tokens=80,
        )
        self.assertTrue(vis.any_truncated)
        self.assertTrue(vis.state_truncated)
        self.assertEqual(vis.options_truncated, 1)
        self.assertLess(vis.state_coverage_frac, 1.0)

    def test_bayes_expected_cost_binomial_power_and_debiased_ece(self) -> None:
        costs = {
            "propose_verification_present": [45.0, 1.0],
            "propose_review_await_original": [4.0, 8.0],
            "propose_review_unresolved": [5.0, 5.0],
        }
        self.assertEqual(
            select_min_expected_cost_action([0.05, 0.95], costs, escalation_action="propose_review_unresolved")["action"],
            "propose_verification_present",
        )
        self.assertEqual(
            select_min_expected_cost_action([0.90, 0.10], costs, escalation_action="propose_review_unresolved")["action"],
            "propose_review_await_original",
        )
        self.assertEqual(
            select_min_expected_cost_action(
                [0.05, 0.95], costs, insufficient_evidence=True, escalation_action="propose_review_unresolved"
            )["action"],
            "propose_review_unresolved",
        )

        # SPEC.md exact binomial power rule: 1 - 0.05^(1/n) <= 0.02 requires >= 149 independent auto-verifications
        self.assertEqual(min_independent_samples_for_risk_bound(0.02, confidence=0.95), 149)
        self.assertGreater(exact_binomial_risk_ucb(0, 148, confidence=0.95), 0.02)
        self.assertLessEqual(exact_binomial_risk_ucb(0, 149, confidence=0.95), 0.02)

        rng = np.random.default_rng(7)
        confs = np.full(400, 0.70)
        corr = (rng.uniform(0.0, 1.0, size=400) < 0.70).astype(np.float64)
        self.assertLess(compute_debiased_ece(confs, corr), 0.05)

        ci = bootstrap_metric_ci([1.0] * 80 + [0.0] * 20, n_bootstrap=300, seed=42)
        self.assertGreater(ci["ci_lo"], 0.65)
        self.assertLess(ci["ci_hi"], 0.92)

        ua = compute_useful_automation([True, True, False, True], [True, True, False, False], tolerated_error_rate=0.05)
        self.assertEqual(ua["automation_rate"], 0.75)
        self.assertFalse(ua["meets_error_tolerance"])

    def test_zero_mass_and_failed_rollout_quarantine_across_all_layers(self) -> None:
        # 1. DecisionQuestion.normalize_ quarantines all-zero mass (never fabricates uniform!)
        dq = DecisionQuestion(
            qid="q_bad",
            kind="noul",
            prompt="Did it pass?",
            options=[OptionSpec("no", "No"), OptionSpec("yes", "Yes")],
            target_probs=[0.0, 0.0],
        )
        dq.normalize_()
        self.assertTrue(dq.quarantined)
        self.assertFalse(dq.score_complete)
        self.assertFalse(dq.eligible_soft_target)
        self.assertEqual(dq.target_probs, [])

        # 2. apply_wclip_np refuses zero-mass teacher output
        clipped, trig, delta = apply_wclip_np([0.0, 0.0], gold_probs=[1.0, 0.0])
        self.assertEqual(clipped, [])
        self.assertFalse(trig)
        self.assertEqual(delta, 0.0)

        # 3. RaoBlackwellMarginalizer quarantines when all rollouts fail (and rejects partial top_logprobs when required)
        import asyncio
        from testforge.schemalab.teachers import CompletionResult, TokenLogprobEntry

        marg = RaoBlackwellMarginalizer(teachers=[_AlwaysFailingTeacher()], rollouts_per_question=2)
        q_fail = DecisionQuestion(
            qid="q_rb",
            kind="choice",
            prompt="Route?",
            options=[OptionSpec("a", "A"), OptionSpec("b", "B")],
            target_probs=[],
        )
        res_q = asyncio.run(marg.marginalize("Some state", q_fail))
        self.assertTrue(res_q.quarantined)
        self.assertFalse(res_q.score_complete)
        self.assertFalse(res_q.eligible_soft_target)
        self.assertEqual(res_q.target_probs, [])

        partial_res = CompletionResult(
            text="FINAL_OPTION: A",
            token_logprobs=[TokenLogprobEntry(token="A", logprob=-0.2, top_logprobs={"A": -0.2})],
        )
        p_none, avail = RaoBlackwellMarginalizer.extract_dist_from_logprobs(
            partial_res, ["A", "B"], require_complete_menu=True
        )
        self.assertIsNone(p_none)
        self.assertEqual(avail, "partial_top_logprobs")

        # 4. format_typed_decision_response rejects all-zero vectors + deterministic tie-breaking + score legend + noul confident_negative
        bad_resp = format_typed_decision_response("choice", [0.0, 0.0], ["A", "B"])
        self.assertFalse(bad_resp["supported"])
        self.assertEqual(bad_resp["unsupported_reason"], "all_zero_mass_quarantined")
        self.assertNotIn("probabilities", bad_resp)

        tie_score = format_typed_decision_response("score", [0.5, 0.5], ["Low", "High"])
        self.assertTrue(tie_score["supported"])
        self.assertTrue(tie_score["tie_detected"])
        self.assertEqual(tie_score["modal_level_index"], 0)
        self.assertEqual(tie_score["legend"], {"0": "Low", "1": "High"})

        noul_neg = format_typed_decision_response("noul", [0.95, 0.05], ["No", "Yes"])
        self.assertTrue(noul_neg["confident_negative"])
        choice_ok = format_typed_decision_response("choice", [0.8, 0.2], ["Repair", "Replace"], option_ids=["repair", "replacement"])
        self.assertEqual(choice_ok["selected_id"], "repair")
        self.assertEqual(choice_ok["confidence_semantics"], "distribution_max_prob_not_empirical_accuracy")

        # 5. run_workflow quarantines zero-mass engine output into propose_review_unsupported
        repair_wf = load_workflow_dir(_WORKFLOWS_DIR / "repair_triage")
        bad_trace = run_workflow(repair_wf, _ZeroMassEngine(), repair_wf.examples[0]["state"])
        self.assertEqual(bad_trace.outcome.action, "propose_review_unsupported")
        self.assertFalse(bad_trace.outcome.automated)
        self.assertTrue(bad_trace.outcome.insufficient_evidence)
        self.assertIsNotNone(bad_trace.readout_receipt)
        self.assertTrue(bool(bad_trace.readout_receipt.unsupported_reason))

    def test_repair_v1_1_proposed_routing_invoice_transfer_and_intervention_bench(self) -> None:
        repair_wf = load_workflow_dir(_WORKFLOWS_DIR / "repair_triage")
        invoice_wf = load_workflow_dir(_WORKFLOWS_DIR / "invoice_matching")
        engines = build_default_engine_registry()
        v1 = engines.get("herb-150m-v0.1")
        v2 = engines.get("herb-150m-v0.2")
        self.assertIs(engines.get("tern-150m-v0.1"), v1)
        self.assertIs(engines.get("tern-150m-v0.2"), v2)

        # 1. Linguistic incident ("The loaner passed. We still need to test your original.")
        t_v1_trap = run_workflow(repair_wf, v1, repair_wf.examples[0]["state"])
        t_v2_trap = run_workflow(repair_wf, v2, repair_wf.examples[0]["state"])
        self.assertEqual(t_v1_trap.outcome.action, "propose_verification_present")
        self.assertEqual(t_v2_trap.outcome.action, "propose_review_await_original")
        self.assertEqual(t_v2_trap.outcome.route_kind, "model_linguistic_judgment")

        # 2. Decisive linguistic flip ("Your original passed. We still need to test the loaner.")
        t_v2_flip = run_workflow(repair_wf, v2, repair_wf.examples[1]["state"])
        self.assertEqual(t_v2_flip.outcome.action, "propose_verification_present")
        self.assertEqual(t_v2_flip.judgments["requested_remedy"]["top_id"], t_v2_trap.judgments["requested_remedy"]["top_id"])

        # 3. Ambiguous "It passed." -> unresolved review with insufficient_evidence=True
        t_v2_ambig = run_workflow(repair_wf, v2, repair_wf.examples[2]["state"])
        self.assertEqual(t_v2_ambig.outcome.action, "propose_review_unresolved")
        self.assertTrue(t_v2_ambig.outcome.insufficient_evidence)

        # 4. Cheaper Rival #1: deterministic literal serial shortcut counted separately!
        t_v2_lit = run_workflow(repair_wf, v2, repair_wf.examples[3]["state"])
        self.assertEqual(t_v2_lit.outcome.action, "propose_verification_present")
        self.assertEqual(t_v2_lit.outcome.route_kind, "deterministic_literal_match")

        # 5. Third device / omitted candidate case -> propose_review_omitted_candidate
        t_v2_other = run_workflow(repair_wf, v2, repair_wf.examples[4]["state"])
        self.assertEqual(t_v2_other.outcome.action, "propose_review_omitted_candidate")
        self.assertTrue(t_v2_other.outcome.insufficient_evidence)

        # 6. Honest remaining failure on v0.2 (multi-hop mid-ticket unit re-swap chain, examples[5])
        t_v2_mh = run_workflow(repair_wf, v2, repair_wf.examples[5]["state"])
        self.assertNotEqual(t_v2_mh.outcome.action, "propose_verification_present")

        # 7. Independent Turn 2 transfer workflow (invoice_matching)
        t_inv_v1 = run_workflow(invoice_wf, v1, invoice_wf.examples[0]["state"])
        t_inv_v2_bad = run_workflow(invoice_wf, v2, invoice_wf.examples[0]["state"])
        t_inv_v2_ok = run_workflow(invoice_wf, v2, invoice_wf.examples[1]["state"])
        self.assertEqual(t_inv_v1.outcome.action, "approve_payout")
        self.assertEqual(t_inv_v2_bad.outcome.action, "hold_invoice")
        self.assertEqual(t_inv_v2_ok.outcome.action, "approve_payout")

        # 8. All 7 Intervention Bench probes
        bench_v2 = InterventionBench(repair_wf, v2)
        rot = bench_v2.probe_menu_rotation(repair_wf.examples[0]["state"], qid="requested_remedy")
        self.assertFalse(rot["winner_flipped"])
        self.assertAlmostEqual(rot["max_prob_delta"], 0.0, places=6)

        edit_p = bench_v2.probe_one_fact_edit(repair_wf.examples[0]["state"], repair_wf.examples[1]["state"])
        self.assertTrue(edit_p["policy_action_changed"])

        ev_rem = bench_v2.probe_evidence_removal(
            repair_wf.examples[1]["state"], "technician_notes", remove_substring="Your original"
        )
        self.assertTrue(ev_rem["triggered_insufficient_evidence"])

        w_swap = bench_v2.probe_wording_swap(repair_wf.examples[0]["state"])
        self.assertFalse(w_swap["shortcut_risk_detected"])

        grp_p = bench_v2.probe_entity_grouping(repair_wf.examples[0]["state"])
        self.assertEqual(grp_p["changed_qids"], [])

        indep = bench_v2.probe_cross_request_independence(
            repair_wf.examples[0]["state"], [ex["state"] for ex in repair_wf.examples[1:4]]
        )
        self.assertTrue(indep["independent"])
        self.assertEqual(indep["max_prob_diff"], 0.0)

        geo = bench_v2.probe_geometric_rotation_pooling(repair_wf.examples[0]["state"], qid="requested_remedy")
        self.assertEqual(geo["original_top"], geo["geometric_top"])
        with self.assertRaises(ValueError):
            bench_v2.probe_geometric_rotation_pooling(repair_wf.examples[0]["state"], qid="operational_impact")

    def test_package2_seal_admission_validator_exit_checks(self) -> None:
        v = SealAdmissionValidator()
        good_records = [
            {"variant_id": "t1", "split": "train", "source_family_id": "fam_A", "permission_scope": "consented_public_transfer", "target_probs": [0.9, 0.1]},
            {"variant_id": "t2", "split": "train", "source_family_id": "fam_B", "permission_scope": "consented_public_transfer", "target_probs": [0.2, 0.8]},
            {"variant_id": "e1", "split": "confirmation", "source_family_id": "fam_C", "permission_scope": "consented_public_transfer", "target_probs": [1.0, 0.0]},
        ]
        ok1 = v.validate_and_seal(good_records, export_target="public_release")
        ok2 = v.validate_and_seal(list(reversed(good_records)), export_target="public_release")
        self.assertTrue(ok1["passed"])
        self.assertEqual(ok1["seal_sha256"], ok2["seal_sha256"])

        # Crossed family leakage must fail
        leaked_records = good_records + [
            {"variant_id": "e_leak", "split": "confirmation", "source_family_id": "fam_A", "permission_scope": "consented_public_transfer", "target_probs": [1.0, 0.0]},
        ]
        bad_leak = v.validate_and_seal(leaked_records, export_target="public_release")
        self.assertFalse(bad_leak["passed"])
        self.assertTrue(any("Crossed source_family_id 'fam_A'" in e for e in bad_leak["errors"]))

        # Zero-mass row quarantined & private_local/revoked blocked from public_release
        dirty_records = [
            {"variant_id": "t_zero", "split": "train", "source_family_id": "fam_Z", "permission_scope": "consented_public_transfer", "target_probs": [0.0, 0.0]},
            {"variant_id": "t_priv", "split": "train", "source_family_id": "fam_P", "permission_scope": "private_local", "target_probs": [1.0, 0.0]},
            {"variant_id": "t_rev", "split": "train", "source_family_id": "fam_R", "permission_scope": "revoked", "target_probs": [1.0, 0.0]},
        ]
        bad_dirty = v.validate_and_seal(dirty_records, export_target="public_release")
        self.assertFalse(bad_dirty["passed"])
        self.assertEqual(bad_dirty["quarantined_count"], 1)
        self.assertEqual(bad_dirty["error_count"], 2)

    def test_sealed_eval_behavior_use_receipts_integrity_and_step_one_gate(self) -> None:
        repair_wf = load_workflow_dir(_WORKFLOWS_DIR / "repair_triage")
        wfs = {"repair_triage": repair_wf}
        engines = build_default_engine_registry()
        v1 = engines.get("herb-150m-v0.1")
        v2 = engines.get("herb-150m-v0.2")
        self.assertIs(engines.get("tern-150m-v0.1"), v1)
        self.assertIs(engines.get("tern-150m-v0.2"), v2)

        blind_requests = [
            {"request_id": "req_1", "workflow_id": "repair_triage", "state": repair_wf.examples[0]["state"]},
            {"request_id": "req_2", "workflow_id": "repair_triage", "state": repair_wf.examples[1]["state"]},
            {"request_id": "req_3", "workflow_id": "repair_triage", "state": repair_wf.examples[2]["state"]},
            {"request_id": "req_4", "workflow_id": "repair_triage", "state": repair_wf.examples[3]["state"]},
            {"request_id": "req_5", "workflow_id": "repair_triage", "state": repair_wf.examples[4]["state"]},
        ]
        answer_rows = [
            {
                "request_id": "req_1",
                "qid": "customer_unit_verified",
                "expected_option_id": "no",
                "expected_policy_action": "propose_review_await_original",
                "source_family_id": "fam_pair_1",
                "pair_id": "p1",
                "role": "minimal_repro",
                "target_probs": [1.0, 0.0],
                "target_semantics": "audited_fact",
                "knowable": True,
                "candidate_in_menu": True,
            },
            {
                "request_id": "req_2",
                "qid": "customer_unit_verified",
                "expected_option_id": "yes",
                "expected_policy_action": "propose_verification_present",
                "source_family_id": "fam_pair_1",
                "pair_id": "p1",
                "role": "decisive_edit",
                "target_probs": [0.0, 1.0],
                "target_semantics": "audited_fact",
                "knowable": True,
                "candidate_in_menu": True,
            },
            {
                "request_id": "req_3",
                "qid": "customer_unit_verified",
                "expected_option_id": "no",
                "expected_policy_action": "propose_review_unresolved",
                "source_family_id": "fam_ambig_1",
                "role": "ambiguous_case",
                "target_probs": [0.5, 0.5],
                "target_semantics": "reviewer_consensus",
                "knowable": False,
                "candidate_in_menu": True,
            },
            {
                "request_id": "req_4",
                "qid": "customer_unit_verified",
                "expected_option_id": "yes",
                "expected_policy_action": "propose_verification_present",
                "source_family_id": "fam_lit_1",
                "role": "ordinary",
                "target_probs": [0.0, 1.0],
                "target_semantics": "audited_fact",
                "knowable": True,
                "candidate_in_menu": True,
            },
            {
                "request_id": "req_5",
                "qid": "customer_unit_verified",
                "expected_option_id": "no",
                "expected_policy_action": "propose_review_omitted_candidate",
                "source_family_id": "fam_omit_1",
                "role": "ambiguous_case",
                "target_probs": [1.0, 0.0],
                "target_semantics": "audited_fact",
                "knowable": True,
                "candidate_in_menu": False,
            },
        ]

        with tempfile.TemporaryDirectory() as tmp:
            p_v1 = Path(tmp) / "preds_v1.jsonl"
            p_v2 = Path(tmp) / "preds_v2.jsonl"
            p_key = Path(tmp) / "sealed_key.jsonl"
            p_key.write_text("\n".join(json.dumps(r) for r in answer_rows) + "\n", encoding="utf-8")

            f1 = freeze_predictions(v1, wfs, blind_requests, p_v1)
            f2 = freeze_predictions(v2, wfs, blind_requests, p_v2)
            self.assertEqual(f1["num_predictions"], 5)
            self.assertEqual(f2["num_predictions"], 5)

            sc = score_sealed_predictions(
                p_v2, p_key, split_role="confirmation", comparator_predictions_jsonl=p_v1
            )
            br = sc["behavior_receipt"]
            ur = sc["use_receipt"]
            self.assertEqual(br["both_sides_correct_rate"], 1.0)
            self.assertEqual(br["paired_vs_comparator"]["delta"], 1.0)
            self.assertTrue(br["paired_vs_comparator"]["meets_5pp_and_ci_gate"])
            self.assertEqual(br["ambiguity_routing_accuracy"], 1.0)
            self.assertEqual(ur["deterministic_literal_code_share"], 0.4)  # req_4 + req_5 deterministic serial paths
            self.assertEqual(ur["three_menu_denominators"]["knowable_adjudicated_cases"], 4)
            self.assertEqual(ur["three_menu_denominators"]["unknown_entity_cases"], 1)
            self.assertEqual(ur["three_menu_denominators"]["candidate_recall_in_menu"], 0.75)
            self.assertEqual(ur["min_independent_samples_at_zero_errors"], 149)
            self.assertEqual(ur["verdict_scope"], "offline_research_verdict_only_underpowered")

            # Verifier passes valid confirmation scorecard...
            ok, errs = verify_release_scorecard_integrity(sc, p_v2, p_key, expected_split_role="confirmation")
            self.assertTrue(ok, errs)

            # ...and HARD-REJECTS selection/development mislabeled as confirmation!
            sc_dev = score_sealed_predictions(p_v2, p_key, split_role="selection")
            ok_bad, errs_bad = verify_release_scorecard_integrity(sc_dev, p_v2, p_key, expected_split_role="confirmation")
            self.assertFalse(ok_bad)
            self.assertTrue(any("Split role mismatch" in e for e in errs_bad))

        # Step One Benchmark Gate checks
        hist = get_historical_step_one_status()
        self.assertFalse(hist["step_one_passed"])
        self.assertEqual(hist["status"], "OPEN")
        self.assertAlmostEqual(hist["candidate"]["gap_to_comparator"], -32.02, places=2)
        self.assertTrue(hist["informed_development_on_miss"])

        mock_try = evaluate_step_one_benchmark_gate(
            candidate_release_id="herb-mock",
            candidate_score=55.0,
            eligible_requests_scored=140_178,
            unsupported_count=0,
            inference_error_count=0,
            model_sha256="abcdef1234",
            renderer_sha256="abcdef1234",
            suite_sha256="abcdef1234",
            scorer_sha256="abcdef1234",
            predictions_sha256="abcdef1234",
            is_mock_or_smoke=True,
        )
        self.assertFalse(mock_try["step_one_passed"])

        partial_try = evaluate_step_one_benchmark_gate(
            candidate_release_id="herb-partial",
            candidate_score=55.0,
            eligible_requests_scored=5_000,
            unsupported_count=0,
            inference_error_count=0,
            model_sha256="abcdef1234",
            renderer_sha256="abcdef1234",
            suite_sha256="abcdef1234",
            scorer_sha256="abcdef1234",
            predictions_sha256="abcdef1234",
        )
        self.assertFalse(partial_try["step_one_passed"])

        valid_win = evaluate_step_one_benchmark_gate(
            candidate_release_id="herb-v0-candidate",
            candidate_score=44.10,
            eligible_requests_scored=140_178,
            unsupported_count=0,
            inference_error_count=0,
            model_sha256="a1b2c3d4e5",
            renderer_sha256="b2c3d4e5f6",
            suite_sha256="c3d4e5f6a7",
            scorer_sha256="d4e5f6a7b8",
            predictions_sha256="e5f6a7b8c9",
        )
        self.assertTrue(valid_win["step_one_passed"])
        self.assertEqual(valid_win["status"], "PASSED")

    def test_seeded_lineage_idempotency_revocation_cas_rollback_and_live_http_workbench(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            bd = Path(tmp) / "box_data"
            seeded = seed_section7_demo(_WORKFLOWS_DIR, bd)
            self.assertTrue(seeded["seeded"])
            self.assertEqual(seeded["step_one_status"]["status"], "OPEN")

            store = CaseLibraryStore(bd)
            lineage = store.query_lineage("INC-repair-001")
            self.assertEqual([f["case_family_id"] for f in lineage["case_families"]], ["CF-entity-binding-001"])
            self.assertEqual([r["release_id"] for r in lineage["releases"]], ["herb-150m-v0.2"])
            self.assertGreaterEqual(len(lineage["experiments"]), 3)

            # Idempotent event_key capture: saving a new incident with duplicate event_key returns existing record
            inc_count_before = len(store.list_incidents())
            dup = store.save_incident(
                IncidentRecord(
                    incident_id="INC-repair-DUP",
                    workflow_id="repair_triage",
                    release_id="herb-150m-v0.1",
                    state={"ticket_id": "RMA-20418"},
                    visible_state_id="vis_dup",
                    flagged_qid="customer_unit_verified",
                    observed_top_id="yes",
                    observed_probs=[0.05, 0.95],
                    expected_option_id="no",
                    supporting_visible_fact="dup",
                    reasonable_disagreement_possible=False,
                    downstream_impact="duplicate delivery test",
                    event_key="evt-inc-repair-001",
                )
            )
            self.assertEqual(dup.incident_id, "INC-repair-001")
            self.assertEqual(len(store.list_incidents()), inc_count_before)

            # Atomic CAS promotion rejects stale expected_current_release_id
            with self.assertRaises(RuntimeError):
                store.stage_and_promote_release(
                    release_id="herb-150m-v0.1",
                    expected_current_release_id="wrong-release-id",
                )
            ptr = store.read_active_pointer()
            self.assertIsNotNone(ptr)
            self.assertEqual(ptr["active_release_id"], "herb-150m-v0.2")
            self.assertEqual(ptr["previous_release_id"], "herb-150m-v0.1")

            # 4 separate claims + honest remaining failure
            rel_v2 = next(r for r in store.list_releases() if r["release_id"] == "herb-150m-v0.2")
            self.assertIn("audited_fact", rel_v2["four_claims"]["claim_3_judgment_quality_by_semantics"])
            self.assertIn("reviewer_consensus", rel_v2["four_claims"]["claim_3_judgment_quality_by_semantics"])
            self.assertTrue(rel_v2["four_claims"]["claim_4_useful_automation"]["permanent_regressions_passed"])
            self.assertEqual(rel_v2["four_claims"]["claim_4_useful_automation"]["independent_transfer_pass_rate"], 1.0)
            self.assertEqual(len(rel_v2["known_remaining_failures"]), 1)

            # Shadow Mode stratified sampling captures disagreements AND confident automated cases
            repair_wf = load_workflow_dir(_WORKFLOWS_DIR / "repair_triage")
            engines = build_default_engine_registry()
            runner = ShadowModeRunner(
                repair_wf,
                engines.get("herb-150m-v0.1"),
                engines.get("herb-150m-v0.2"),
                store=store,
                agreement_audit_rate=1.0,
                confident_auto_audit_rate=1.0,
                seed=42,
            )
            shd = runner.run_batch([e["state"] for e in repair_wf.examples], persist=True)
            self.assertGreaterEqual(shd["review_strata_counts"]["disagreement"], 1)
            self.assertGreaterEqual(shd["review_strata_counts"]["confident_automated_audit"], 1)

            # Live 5-view HTTP Workbench server on ephemeral port 0
            app = WorkbenchApp(_WORKFLOWS_DIR, bd)
            server = create_workbench_server(app, host="127.0.0.1", port=0)
            port = server.server_address[1]
            t = threading.Thread(target=server.serve_forever, daemon=True)
            t.start()
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/", timeout=5) as resp:
                    html = resp.read().decode("utf-8")
                    self.assertIn("TypeSafe-in-a-Box Decision Lab", html)

                with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/state", timeout=5) as resp:
                    st_data = json.loads(resp.read().decode("utf-8"))
                    self.assertEqual(st_data["installed_release_id"], "herb-150m-v0.2")
                    self.assertEqual(st_data["step_one_status"]["status"], "OPEN")

                with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/lineage/INC-repair-001", timeout=5) as resp:
                    lin_data = json.loads(resp.read().decode("utf-8"))
                    self.assertEqual(lin_data["incident"]["disposition"], "capability_gap")

                def _post(path: str, payload: dict) -> dict:
                    req = urllib.request.Request(
                        url=f"http://127.0.0.1:{port}{path}",
                        data=json.dumps(payload).encode("utf-8"),
                        headers={"Content-Type": "application/json"},
                        method="POST",
                    )
                    with urllib.request.urlopen(req, timeout=5) as r:
                        return json.loads(r.read().decode("utf-8"))

                cmp_res = _post(
                    "/api/compare",
                    {
                        "workflow_id": "repair_triage",
                        "state": repair_wf.examples[0]["state"],
                        "release_a": "herb-150m-v0.1",
                        "release_b": "herb-150m-v0.2",
                    },
                )
                self.assertTrue(cmp_res["action_changed"])

                flagged = _post(
                    "/api/flag",
                    {
                        "workflow_id": "repair_triage",
                        "release_id": "herb-150m-v0.2",
                        "state": repair_wf.examples[5]["state"],
                        "flagged_qid": "customer_unit_verified",
                        "expected_option_id": "yes",
                        "supporting_visible_fact": "Reassigned replacement unit passed verification today.",
                        "downstream_impact": "Missed verification on transitive reassigned customer unit.",
                        "disposition": "capability_gap",
                    },
                )
                self.assertEqual(flagged["disposition"], "capability_gap")

                # Atomic rollback via POST /api/rollback restores herb-150m-v0.1
                rolled = _post("/api/rollback", {"approver": "test-op"})
                self.assertTrue(rolled["installed"])
                self.assertEqual(app.store.get_installed_release_id(), "herb-150m-v0.1")

                # Revocation blocks future exports & flags herb-150m-v0.2 in lineage
                rev = store.revoke_incident("INC-repair-001", reason="customer_erasure_request")
                self.assertEqual(rev["permission_scope"], "revoked")
                self.assertTrue(rev["future_export_blocked"])
                self.assertIn("herb-150m-v0.2", rev["affected_releases_flagged_for_review"])
            finally:
                server.shutdown()
                server.server_close()

    def test_audit_hardening_gates_hex_digests_and_teacher_compliance(self) -> None:
        from testforge.box.sealed_eval import PromotionGateError, check_promotion_gates
        from testforge.calibration.metrics import compute_useful_automation
        from testforge.flywheel.turn_runner import _resolve_teacher_pair

        # 1. Binomial 95% risk UCB: 7 error-free cases gives >34% UCB -> fails 5% production risk bound
        ua7 = compute_useful_automation([True] * 7, [True] * 7, tolerated_error_rate=0.05)
        self.assertTrue(ua7["observed_error_rate_within_tolerance"])
        self.assertGreater(ua7["exact_binomial_95_risk_ucb"], 0.30)
        self.assertFalse(ua7["meets_production_risk_bound"])
        self.assertFalse(ua7["meets_error_tolerance"])

        # 2. Promotion gate blocks simulation & underpowered scorecards
        underpowered_sc = {
            "behavior_receipt": {"paired_vs_comparator": {"delta": 0.5, "ci_lo": 0.1, "meets_5pp_and_ci_gate": True}},
            "use_receipt": {
                "verdict_scope": "offline_research_verdict_only_underpowered",
                "independent_auto_families": 4,
                "exact_binomial_95_risk_ucb": 0.5271,
            },
        }
        with self.assertRaises(PromotionGateError):
            check_promotion_gates(underpowered_sc, is_simulation=True, enforce=True)
        with self.assertRaises(PromotionGateError):
            check_promotion_gates(underpowered_sc, is_simulation=False, enforce=True)

        # 3. Step One gate rejects non-hex descriptive strings as digests
        fake_digest_res = evaluate_step_one_benchmark_gate(
            candidate_release_id="fake",
            candidate_score=45.0,
            eligible_requests_scored=140_178,
            unsupported_count=0,
            inference_error_count=0,
            model_sha256="v11_1_380m_anchor_5050_q1_o1_rtx6000",
            renderer_sha256="lean_start_qpc1_o1",
            suite_sha256="b2b56d6fb636837ca469e689087bdbf373dda8de7638aa2da6793e6eda0792d5",
            scorer_sha256="official_di_0_3_scorer",
            predictions_sha256="aa59dd2c4d88da2c68e3f06e674ded0fb49d3858743215ecf2663d4e4e76656a",
        )
        self.assertFalse(fake_digest_res["step_one_passed"])

        # 4. TypeSafe/Jev teacher requires explicit env opt-in (compliance guard)
        prev = os.environ.pop("TESTFORGE_ALLOW_TYPESAFE_TEACHER", None)
        try:
            with self.assertRaises(PermissionError):
                _resolve_teacher_pair("both", primary_concurrency=1, secondary_concurrency=1, secondary_fraction=0.1)
            with self.assertRaises(PermissionError):
                _resolve_teacher_pair("typesafe", primary_concurrency=1, secondary_concurrency=1, secondary_fraction=0.1)
        finally:
            if prev is not None:
                os.environ["TESTFORGE_ALLOW_TYPESAFE_TEACHER"] = prev


if __name__ == "__main__":
    unittest.main()
