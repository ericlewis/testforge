"""Portable Release Bundles, 4-Claim Release Scorecards, Shadow Mode Stratified Sampling & Company Metrics."""

from __future__ import annotations

import hashlib
import json
import random
import time
import uuid
from dataclasses import asdict, dataclass, field
from typing import Any, Mapping, Sequence

import numpy as np

from testforge.box.cases import CaseLibraryStore
from testforge.box.workflows import WorkflowPackage, run_workflow
from testforge.calibration.calibrator import LogCardinalityTemperatureCalibrator
from testforge.calibration.metrics import compute_useful_automation, evaluate_predictions
from testforge.core.types import KIND_TO_TYPE_ID


@dataclass
class ReleaseBundle:
    release_id: str
    engine_id: str
    backbone_ref: str
    head_type: str
    sequence_mode: str
    tokenizer_ref: str
    renderer_version: str
    schema_version: str
    objective_policy: str
    calibration_thermometer: dict[str, Any]
    content_hashes: dict[str, str]
    lineage: dict[str, list[str]]  # {"incident_ids", "case_family_ids", "experiment_ids"}
    four_claims: dict[str, Any]
    permanent_regressions: list[dict[str, Any]]
    known_remaining_failures: list[dict[str, Any]]
    rollback_target: str | None = None
    installed: bool = False
    is_simulation: bool = False
    engine_backend: str = "unknown"
    production_gates_passed: bool | None = None
    created_ts: float = field(default_factory=time.time)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def evaluate_four_claims(
    engine: Any,
    workflows: Mapping[str, WorkflowPackage],
    case_variants: Sequence[dict[str, Any]],
    *,
    tolerated_error_rate: float = 0.05,
) -> dict[str, Any]:
    """
    Host-owned 4-claim Release Scorecard (never collapses distinct claims into one badge):
      1. Runtime Conformance (valid simplex probabilities, zero exceptions, median latency ms)
      2. Supported Coverage & Visibility (eligible served fraction, zero silent option truncation)
      3. Judgment Quality split strictly by `target_semantics` (acc + 95% bootstrap CI, KL, Brier,
         debiased ECE, post-TS NLL/Brier where applicable)
      4. Useful Automation (automation rate at fixed error tolerance, cost/resolved case,
         permanent regression status, and independent-transfer pass rate)
    """
    latencies: list[float] = []
    valid_simplex_count = 0
    total_evaluated = 0
    zero_trunc_count = 0
    state_covs: list[float] = []

    by_semantics: dict[str, dict[str, list[Any]]] = {}
    auto_flags: list[bool] = []
    auto_correct_flags: list[bool] = []
    perm_regressions: list[dict[str, Any]] = []
    transfer_hits = 0
    transfer_total = 0

    for v in case_variants:
        wf_id = v["workflow_id"]
        if wf_id not in workflows:
            continue
        wf = workflows[wf_id]
        trace = run_workflow(wf, engine, v["state"])
        total_evaluated += 1
        latencies.append(trace.latency_ms)
        if not trace.visibility.any_truncated:
            zero_trunc_count += 1
        state_covs.append(trace.visibility.state_coverage_frac)

        # Conformance: every question returns valid probability simplex
        all_simplex = all(
            abs(sum(j["probs"]) - 1.0) < 1e-4 and all(p >= 0.0 for p in j["probs"])
            for j in trace.judgments.values()
        )
        if all_simplex:
            valid_simplex_count += 1

        # Judgment quality grouped strictly by target_semantics
        qid = v["qid"]
        tgt = v.get("target_probs")
        if qid in trace.judgments and tgt is not None:
            j = trace.judgments[qid]
            sem = str(v["target_semantics"])
            grp = by_semantics.setdefault(sem, {"probs": [], "targets": [], "types": []})
            grp["probs"].append(j["probs"])
            grp["targets"].append(tgt)
            grp["types"].append(KIND_TO_TYPE_ID[j["kind"]])

        # End-to-end policy automation & correctness
        expected_action = str(v["expected_policy_action"])
        action_ok = trace.outcome.action == expected_action
        auto_flags.append(bool(trace.outcome.automated))
        auto_correct_flags.append(action_ok)

        if v.get("permanent_regression"):
            perm_regressions.append(
                {
                    "variant_id": v["variant_id"],
                    "workflow_id": wf_id,
                    "expected_action": expected_action,
                    "actual_action": trace.outcome.action,
                    "passed": action_ok,
                }
            )
        if v.get("role") == "independent_transfer":
            transfer_total += 1
            if action_ok:
                transfer_hits += 1

    # Summarize Claim 3 per target_semantics
    quality_by_semantics: dict[str, Any] = {}
    for sem, grp in sorted(by_semantics.items()):
        m = evaluate_predictions(grp["probs"], grp["targets"], q_types=grp["types"])
        quality_by_semantics[sem] = {k: round(val, 4) for k, val in m.items()}

    # Claim 4: Useful automation
    useful_auto = compute_useful_automation(
        auto_flags, auto_correct_flags, tolerated_error_rate=tolerated_error_rate
    )
    useful_auto["independent_transfer_pass_rate"] = (
        round(transfer_hits / transfer_total, 4) if transfer_total > 0 else None
    )
    useful_auto["permanent_regressions_passed"] = (
        all(r["passed"] for r in perm_regressions) if perm_regressions else True
    )

    return {
        "claim_1_runtime_conformance": {
            "evaluated_cases": total_evaluated,
            "simplex_conformance_rate": round(valid_simplex_count / max(1, total_evaluated), 4),
            "median_latency_ms": round(float(np.median(latencies)) if latencies else 0.0, 3),
        },
        "claim_2_supported_coverage_and_visibility": {
            "request_coverage_rate": round(total_evaluated / max(1, len(case_variants)), 4),
            "zero_truncation_rate": round(zero_trunc_count / max(1, total_evaluated), 4),
            "mean_state_visibility_frac": round(float(np.mean(state_covs)) if state_covs else 1.0, 4),
        },
        "claim_3_judgment_quality_by_semantics": quality_by_semantics,
        "claim_4_useful_automation": useful_auto,
        "permanent_regression_details": perm_regressions,
    }


class ShadowModeRunner:
    """
    Runs incumbent and candidate releases on identical eligible workflow inputs and builds
    a stratified human adjudication queue covering:
      1. Disagreements (100% up to cap)
      2. Random sample of agreements (prevents shared-blindspot drift)
      3. Random sample of confidently automated cases (catches confident errors!)
    """

    def __init__(
        self,
        workflow: WorkflowPackage,
        incumbent: Any,
        candidate: Any,
        store: CaseLibraryStore | None = None,
        *,
        agreement_audit_rate: float = 0.25,
        confident_auto_audit_rate: float = 0.35,
        confident_threshold: float = 0.85,
        seed: int = 42,
    ):
        self.workflow = workflow
        self.incumbent = incumbent
        self.candidate = candidate
        self.store = store
        self.agreement_audit_rate = float(agreement_audit_rate)
        self.confident_auto_audit_rate = float(confident_auto_audit_rate)
        self.confident_threshold = float(confident_threshold)
        self.rng = random.Random(seed)

    def run_batch(self, states: Sequence[dict[str, Any]], persist: bool = False) -> dict[str, Any]:
        records: list[dict[str, Any]] = []
        review_queue: list[dict[str, Any]] = []
        n_disagree = 0
        n_agree = 0
        n_conf_auto = 0

        for idx, state in enumerate(states):
            inc_trace = run_workflow(self.workflow, self.incumbent, state)
            cand_trace = run_workflow(self.workflow, self.candidate, state)

            action_disagree = inc_trace.outcome.action != cand_trace.outcome.action
            q_disagrees = [
                q.qid
                for q in self.workflow.questions
                if inc_trace.judgments[q.qid]["top_id"] != cand_trace.judgments[q.qid]["top_id"]
            ]
            disagreed = action_disagree or bool(q_disagrees)
            confs = [j["confidence"] for j in cand_trace.judgments.values()]
            mean_conf = float(sum(confs) / max(1, len(confs)))
            confidently_automated = bool(cand_trace.outcome.automated and mean_conf >= self.confident_threshold)

            if disagreed:
                n_disagree += 1
            else:
                n_agree += 1
            if confidently_automated:
                n_conf_auto += 1

            # Stratified sampling strata
            strata: list[str] = []
            if disagreed:
                strata.append("disagreement")
            else:
                if self.rng.random() < self.agreement_audit_rate:
                    strata.append("random_agreement_audit")
            if confidently_automated and self.rng.random() < self.confident_auto_audit_rate:
                strata.append("confident_automated_audit")

            rec = {
                "shadow_id": f"SHD-{uuid.uuid4().hex[:8]}",
                "index": idx,
                "workflow_id": self.workflow.workflow_id,
                "incumbent_release": inc_trace.release_id,
                "candidate_release": cand_trace.release_id,
                "visible_state_id": cand_trace.visible_state_id,
                "incumbent_action": inc_trace.outcome.action,
                "candidate_action": cand_trace.outcome.action,
                "disagreed": disagreed,
                "disagreed_qids": q_disagrees,
                "candidate_mean_confidence": round(mean_conf, 4),
                "confidently_automated": confidently_automated,
                "sampled_for_review": bool(strata),
                "review_strata": strata,
                "visibility_truncated": cand_trace.visibility.any_truncated,
                "ts": time.time(),
            }
            records.append(rec)
            if strata:
                review_queue.append(rec)
            if persist and self.store is not None:
                self.store.append_shadow_receipt(rec)

        return {
            "workflow_id": self.workflow.workflow_id,
            "incumbent_release": self.incumbent.release_id,
            "candidate_release": self.candidate.release_id,
            "total_requests": len(states),
            "disagreements": n_disagree,
            "agreements": n_agree,
            "confidently_automated": n_conf_auto,
            "review_queue_size": len(review_queue),
            "review_strata_counts": {
                "disagreement": sum(1 for r in review_queue if "disagreement" in r["review_strata"]),
                "random_agreement_audit": sum(1 for r in review_queue if "random_agreement_audit" in r["review_strata"]),
                "confident_automated_audit": sum(
                    1 for r in review_queue if "confident_automated_audit" in r["review_strata"]
                ),
            },
            "review_queue": review_queue,
            "records": records,
        }


def compute_company_metrics(store: CaseLibraryStore) -> dict[str, Any]:
    """Computes headline metrics across indexed releases & experiments, separating simulations from production."""
    releases = store.list_releases()
    experiments = store.list_experiments()
    installed = next((r for r in releases if r.get("installed")), releases[-1] if releases else None)

    promoted_exps = [e for e in experiments if e.get("status") == "promoted"]
    sim_exps = [e for e in promoted_exps if isinstance(e.get("cost"), dict) and e["cost"].get("simulated_rehearsal")]
    prod_exps = [e for e in promoted_exps if e not in sim_exps]
    total_gpu_hrs = sum(float(e.get("cost", {}).get("gpu_hours", 0.0)) for e in prod_exps)
    total_rev_hrs = sum(float(e.get("cost", {}).get("reviewer_hours", 0.0)) for e in prod_exps)
    total_teacher = sum(int(e.get("cost", {}).get("teacher_calls", 0)) for e in prod_exps)

    is_sim_release = bool((installed or {}).get("is_simulation", False))
    c4 = (installed or {}).get("four_claims", {}).get("claim_4_useful_automation", {})
    return {
        "installed_release": installed["release_id"] if installed else None,
        "claim_scope": "offline_rehearsal_simulation" if is_sim_release else "verified_production",
        "simulation_only": is_sim_release or len(prod_exps) == 0,
        "production_gates_passed": (installed or {}).get("production_gates_passed"),
        "1_useful_automation": {
            "automation_rate": c4.get("automation_rate"),
            "automated_error_rate": c4.get("automated_error_rate"),
            "observed_error_rate_within_tolerance": c4.get("observed_error_rate_within_tolerance"),
            "exact_binomial_95_risk_ucb": c4.get("exact_binomial_95_risk_ucb"),
            "meets_production_risk_bound": c4.get("meets_production_risk_bound"),
            "meets_error_tolerance": c4.get("meets_error_tolerance"),
            "cost_per_resolved_case_usd": c4.get("cost_per_resolved_case"),
        },
        "2_learning_efficiency": {
            "promoted_experiments": len(promoted_exps),
            "production_promoted_experiments": len(prod_exps),
            "simulation_rehearsal_experiments": len(sim_exps),
            "failed_experiments_preserved": sum(1 for e in experiments if e.get("status") == "rejected"),
            "gpu_hours_per_confirmed_gain": round(total_gpu_hrs / max(1, len(prod_exps)), 3) if prod_exps else 0.0,
            "reviewer_hours_per_confirmed_gain": round(total_rev_hrs / max(1, len(prod_exps)), 3) if prod_exps else 0.0,
            "teacher_calls_per_confirmed_gain": round(total_teacher / max(1, len(prod_exps)), 1) if prod_exps else 0.0,
        },
        "3_transfer": {
            "independent_transfer_pass_rate": c4.get("independent_transfer_pass_rate"),
            "permanent_regressions_passed": c4.get("permanent_regressions_passed"),
            "known_remaining_failures": len((installed or {}).get("known_remaining_failures", [])),
        },
    }
