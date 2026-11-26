"""Prediction-First Sealed Evaluation, Behavior Receipt, Use Receipt & Release Scorecard Verifier.

Implements `IMPLEMENTATION.md` Module `evaluate` and `SPEC.md` Acceptance Checks:
  1. `freeze_predictions`: runs an engine over blind requests (NO answer key loaded) and writes
     frozen `predictions.jsonl` + SHA-256 digest.
  2. `score_sealed_predictions`: joins frozen predictions against a separate sealed answer key
     and computes BOTH:
       - Behavior Receipt: family-grouped decisive pairs both-sides-correct, paired family-bootstrap
         95% CI vs. comparator/ordinary control (+5 pp & CI lower bound > 0 gate), irrelevant-edit
         stability, ambiguity routing, and candidate-omission handling.
       - Use Receipt: THREE menu-coverage denominators (candidate recall on knowable cases, reader
         accuracy conditional on candidate presence, end-to-end proposed routing on ALL eligible
         cases + count unknown), exact one-sided 95% Clopper-Pearson risk UCB with 149-case power
         check, useful coverage, p95 latency, and deterministic literal-code share.
  3. `verify_release_scorecard_integrity`: recomputes headline metrics from frozen rows and
     hard-rejects any `selection` / `development` panel metric mislabeled as `confirmation`.
"""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any, Literal, Mapping, Sequence

import numpy as np

from testforge.box.identities import (
    exact_binomial_risk_ucb,
    min_independent_samples_for_risk_bound,
)
from testforge.box.workflows import WorkflowPackage, run_workflow
from testforge.calibration.metrics import evaluate_predictions
from testforge.core.types import KIND_TO_TYPE_ID

SplitRole = Literal["development", "selection", "calibration", "confirmation", "shadow_fresh"]


def freeze_predictions(
    engine: Any,
    workflows: Mapping[str, WorkflowPackage],
    blind_requests: Sequence[dict[str, Any]],
    out_jsonl: str | Path,
) -> dict[str, Any]:
    """
    Runs `engine` strictly blind to answer keys and freezes exact prediction records + SHA-256 digest.
    Each blind request requires: `request_id`, `workflow_id`, `state`.
    """
    out_p = Path(out_jsonl)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    lines: list[str] = []

    for req in blind_requests:
        wf = workflows[req["workflow_id"]]
        trace = run_workflow(wf, engine, req["state"])
        row = {
            "request_id": str(req["request_id"]),
            "workflow_id": wf.workflow_id,
            "workflow_version": wf.version,
            "release_id": trace.release_id,
            "visible_state_id": trace.visible_state_id,
            "judgments": trace.judgments,
            "outcome": trace.outcome.to_dict(),
            "visibility": trace.visibility.to_dict(),
            "readout_receipt": trace.readout_receipt.to_dict() if trace.readout_receipt else None,
            "latency_ms": round(trace.latency_ms, 4),
        }
        lines.append(json.dumps(row, sort_keys=True, ensure_ascii=False))

    payload = "\n".join(lines) + ("\n" if lines else "")
    out_p.write_text(payload, encoding="utf-8")
    digest = hashlib.sha256(payload.encode("utf-8")).hexdigest()
    return {
        "predictions_path": str(out_p),
        "release_id": getattr(engine, "release_id", "unknown"),
        "num_predictions": len(lines),
        "predictions_sha256": digest,
    }


def _load_jsonl_by_id(path: str | Path) -> tuple[dict[str, dict[str, Any]], str]:
    raw = Path(path).read_text(encoding="utf-8")
    digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()
    out: dict[str, dict[str, Any]] = {}
    for line in raw.splitlines():
        if not line.strip():
            continue
        obj = json.loads(line)
        out[str(obj["request_id"])] = obj
    return out, digest


def _paired_family_bootstrap_diff(
    cand_by_family: Mapping[str, float],
    ctrl_by_family: Mapping[str, float],
    *,
    n_bootstrap: int = 1000,
    seed: int = 42,
) -> dict[str, float]:
    fams = sorted(set(cand_by_family.keys()) & set(ctrl_by_family.keys()))
    if not fams:
        return {"delta": 0.0, "ci_lo": 0.0, "ci_hi": 0.0, "n_families": 0}
    diffs = np.array([cand_by_family[f] - ctrl_by_family[f] for f in fams], dtype=np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diffs), size=(n_bootstrap, len(diffs)))
    boot = diffs[idx].mean(axis=1)
    return {
        "delta": round(float(diffs.mean()), 5),
        "ci_lo": round(float(np.quantile(boot, 0.025)), 5),
        "ci_hi": round(float(np.quantile(boot, 0.975)), 5),
        "n_families": len(fams),
    }


def score_sealed_predictions(
    predictions_jsonl: str | Path,
    answer_key_jsonl: str | Path,
    *,
    split_role: SplitRole = "confirmation",
    scoring_revision: str = "score-v1.0",
    comparator_predictions_jsonl: str | Path | None = None,
    tolerated_auto_error_rate: float = 0.02,
    min_pair_gain_over_control: float = 0.05,
) -> dict[str, Any]:
    """
    Joins frozen predictions against a separate answer key and emits BOTH:
      - `behavior_receipt`: decisive pair both-sides-correct + paired family-bootstrap 95% CI,
        irrelevant-edit stability, ambiguity & omission routing.
      - `use_receipt`: 3 menu denominators, exact Clopper-Pearson 95% risk UCB, 149-case power check,
        deterministic literal-code share, useful coverage, and p95 latency.
    """
    preds, pred_sha = _load_jsonl_by_id(predictions_jsonl)
    keys, key_sha = _load_jsonl_by_id(answer_key_jsonl)
    comp_preds: dict[str, dict[str, Any]] | None = None
    comp_release: str | None = None
    if comparator_predictions_jsonl is not None:
        comp_preds, _ = _load_jsonl_by_id(comparator_predictions_jsonl)
        if comp_preds:
            comp_release = next(iter(comp_preds.values())).get("release_id")

    producing_release = next(iter(preds.values())).get("release_id", "unknown") if preds else "unknown"

    # Group decisive pairs by (source_family_id, pair_id)
    pair_hits_cand: dict[str, list[bool]] = {}
    pair_hits_comp: dict[str, list[bool]] = {}
    irrel_hits: list[bool] = []
    ambig_hits: list[bool] = []

    # Three menu denominators (SPEC.md)
    knowable_total = 0
    candidate_in_menu_count = 0
    reader_correct_given_present = 0
    unknown_entity_count = 0

    # Use receipt counters
    total_eligible = 0
    unsupported_count = 0
    deterministic_literal_count = 0
    auto_proposals = 0
    auto_errors = 0
    auto_independent_families: set[str] = set()
    latencies: list[float] = []
    by_semantics: dict[str, dict[str, list[Any]]] = {}

    for req_id, krow in sorted(keys.items()):
        total_eligible += 1
        prow = preds.get(req_id)
        if prow is None:
            unsupported_count += 1
            continue

        latencies.append(float(prow.get("latency_ms", 0.0)))
        outcome = prow["outcome"]
        receipt = prow.get("readout_receipt") or {}
        is_unsupported = bool(receipt.get("unsupported_reason")) or outcome["action"] == "propose_review_unsupported"
        if is_unsupported:
            unsupported_count += 1

        if outcome.get("route_kind") == "deterministic_literal_match":
            deterministic_literal_count += 1

        qid = str(krow["qid"])
        expected_opt = krow.get("expected_option_id")
        expected_action = str(krow["expected_policy_action"])
        fam_id = str(krow["source_family_id"])
        role = str(krow.get("role", "ordinary"))
        knowable = bool(krow.get("knowable", True))
        cand_in_menu = bool(krow.get("candidate_in_menu", True))

        j = prow["judgments"].get(qid, {})
        pred_opt = j.get("top_id")
        action_ok = (not is_unsupported) and (outcome["action"] == expected_action)
        opt_ok = (not is_unsupported) and (expected_opt is not None and pred_opt == expected_opt)

        # Menu denominators
        if not knowable:
            unknown_entity_count += 1
        else:
            knowable_total += 1
            if cand_in_menu:
                candidate_in_menu_count += 1
                if opt_ok:
                    reader_correct_given_present += 1

        # Auto-verification risk tracking (distinct from review/defer)
        if outcome.get("automated"):
            auto_proposals += 1
            auto_independent_families.add(fam_id)
            if not action_ok:
                auto_errors += 1

        # Behavior receipt grouping
        if role in ("minimal_repro", "decisive_edit") and krow.get("pair_id"):
            pkey = f"{fam_id}::{krow['pair_id']}"
            pair_hits_cand.setdefault(pkey, []).append(action_ok and (opt_ok if expected_opt else True))
            if comp_preds is not None and req_id in comp_preds:
                cprow = comp_preds[req_id]
                cj = cprow["judgments"].get(qid, {})
                c_ok = (cprow["outcome"]["action"] == expected_action) and (
                    (cj.get("top_id") == expected_opt) if expected_opt else True
                )
                pair_hits_comp.setdefault(pkey, []).append(c_ok)
        elif role == "irrelevant_edit":
            irrel_hits.append(action_ok)
        elif role == "ambiguous_case":
            ambig_hits.append(action_ok)

        # Per-semantics probability scoring
        tgt = krow.get("target_probs")
        if tgt is not None and j.get("score_complete") and len(j.get("probs", [])) == len(tgt):
            sem = str(krow["target_semantics"])
            grp = by_semantics.setdefault(sem, {"probs": [], "targets": [], "types": []})
            grp["probs"].append(j["probs"])
            grp["targets"].append(tgt)
            grp["types"].append(KIND_TO_TYPE_ID[j["kind"]])

    # Aggregate family-level both-sides-correct rates
    fam_pair_cand: dict[str, list[float]] = {}
    for pkey, sides in pair_hits_cand.items():
        fid = pkey.split("::", 1)[0]
        both = 1.0 if (len(sides) >= 2 and all(sides)) else 0.0
        fam_pair_cand.setdefault(fid, []).append(both)
    cand_fam_means = {f: float(np.mean(vs)) for f, vs in fam_pair_cand.items()}
    both_sides_rate = float(np.mean(list(cand_fam_means.values()))) if cand_fam_means else 0.0

    paired_vs_ctrl = None
    if pair_hits_comp:
        fam_pair_comp: dict[str, list[float]] = {}
        for pkey, sides in pair_hits_comp.items():
            fid = pkey.split("::", 1)[0]
            both = 1.0 if (len(sides) >= 2 and all(sides)) else 0.0
            fam_pair_comp.setdefault(fid, []).append(both)
        comp_fam_means = {f: float(np.mean(vs)) for f, vs in fam_pair_comp.items()}
        paired_vs_ctrl = _paired_family_bootstrap_diff(cand_fam_means, comp_fam_means)
        paired_vs_ctrl["meets_5pp_and_ci_gate"] = bool(
            paired_vs_ctrl["delta"] >= min_pair_gain_over_control and paired_vs_ctrl["ci_lo"] > 0.0
        )

    # Exact binomial risk UCB & independent sample power check
    n_indep_auto = len(auto_independent_families)
    min_needed = min_independent_samples_for_risk_bound(tolerated_auto_error_rate, confidence=0.95)
    risk_ucb = exact_binomial_risk_ucb(auto_errors, max(0, n_indep_auto), confidence=0.95)
    underpowered_for_prod_claim = n_indep_auto < min_needed

    quality_by_sem = {
        sem: {k: round(v, 4) for k, v in evaluate_predictions(g["probs"], g["targets"], g["types"]).items()}
        for sem, g in sorted(by_semantics.items())
    }

    behavior_receipt = {
        "decisive_pairs_total": len(pair_hits_cand),
        "decisive_families_total": len(cand_fam_means),
        "both_sides_correct_rate": round(both_sides_rate, 4),
        "paired_vs_comparator": paired_vs_ctrl,
        "irrelevant_edit_stability": round(float(np.mean(irrel_hits)), 4) if irrel_hits else None,
        "ambiguity_routing_accuracy": round(float(np.mean(ambig_hits)), 4) if ambig_hits else None,
        "judgment_quality_by_semantics": quality_by_sem,
    }

    use_receipt = {
        "eligible_tickets_denominator": total_eligible,
        "unsupported_count": unsupported_count,
        "deterministic_literal_code_share": round(deterministic_literal_count / max(1, total_eligible), 4),
        "three_menu_denominators": {
            "knowable_adjudicated_cases": knowable_total,
            "unknown_entity_cases": unknown_entity_count,
            "candidate_recall_in_menu": round(candidate_in_menu_count / max(1, knowable_total), 4),
            "reader_accuracy_given_candidate_present": round(
                reader_correct_given_present / max(1, candidate_in_menu_count), 4
            ),
            "useful_automation_coverage_all_eligible": round(auto_proposals / max(1, total_eligible), 4),
        },
        "auto_proposals_count": auto_proposals,
        "independent_auto_families": n_indep_auto,
        "auto_errors_count": auto_errors,
        "exact_binomial_95_risk_ucb": round(risk_ucb, 4),
        "tolerated_risk_limit": tolerated_auto_error_rate,
        "min_independent_samples_at_zero_errors": min_needed,
        "verdict_scope": (
            "offline_research_verdict_only_underpowered"
            if underpowered_for_prod_claim
            else ("meets_production_risk_bound" if risk_ucb <= tolerated_auto_error_rate else "fails_production_risk_bound")
        ),
        "p95_latency_ms": round(float(np.percentile(latencies, 95)) if latencies else 0.0, 3),
    }

    return {
        "metadata": {
            "producing_release": producing_release,
            "comparator_release": comp_release,
            "split_role": split_role,
            "scoring_revision": scoring_revision,
            "predictions_sha256": pred_sha,
            "answer_key_sha256": key_sha,
            "denominator": total_eligible,
            "unsupported_count": unsupported_count,
        },
        "behavior_receipt": behavior_receipt,
        "use_receipt": use_receipt,
    }


def verify_release_scorecard_integrity(
    claimed_scorecard: Mapping[str, Any],
    predictions_jsonl: str | Path,
    answer_key_jsonl: str | Path,
    *,
    expected_split_role: SplitRole = "confirmation",
    atol: float = 1e-4,
) -> tuple[bool, list[str]]:
    """
    AutoJev Acceptance Check 3:
      Recomputes headline metrics directly from frozen prediction rows + answer key and
      HARD-REJECTS any selection/development panel metric mislabeled as `confirmation`.
    """
    errors: list[str] = []
    meta = claimed_scorecard.get("metadata") or {}
    claimed_role = str(meta.get("split_role") or "")
    if claimed_role != expected_split_role:
        errors.append(
            f"Split role mismatch: scorecard claims '{claimed_role}', expected '{expected_split_role}' "
            "(selection/development metrics cannot be labeled as confirmation)."
        )

    recomputed = score_sealed_predictions(
        predictions_jsonl,
        answer_key_jsonl,
        split_role=expected_split_role,
        scoring_revision=str(meta.get("scoring_revision") or "score-v1.0"),
    )

    if meta.get("predictions_sha256") != recomputed["metadata"]["predictions_sha256"]:
        errors.append("Frozen predictions SHA-256 mismatch.")

    c_bsc = float((claimed_scorecard.get("behavior_receipt") or {}).get("both_sides_correct_rate", -1.0))
    r_bsc = float(recomputed["behavior_receipt"]["both_sides_correct_rate"])
    if abs(c_bsc - r_bsc) > atol:
        errors.append(f"both_sides_correct_rate mismatch: claimed {c_bsc} vs recomputed {r_bsc}.")

    c_cov = float(
        ((claimed_scorecard.get("use_receipt") or {}).get("three_menu_denominators") or {}).get(
            "useful_automation_coverage_all_eligible", -1.0
        )
    )
    r_cov = float(recomputed["use_receipt"]["three_menu_denominators"]["useful_automation_coverage_all_eligible"])
    if abs(c_cov - r_cov) > atol:
        errors.append(f"useful_automation_coverage mismatch: claimed {c_cov} vs recomputed {r_cov}.")

    return len(errors) == 0, errors


class PromotionGateError(RuntimeError):
    """Raised when a release candidate fails required non-simulation, Behavior, or Use gates."""


def check_promotion_gates(
    scorecard: Mapping[str, Any],
    *,
    is_simulation: bool = False,
    enforce: bool = True,
) -> dict[str, Any]:
    """
    Enforces the three production promotion requirements from SPEC.md:
      1. Candidate must not be an offline rule-based / demo simulation (`is_simulation=False`).
      2. Paired Behavior gate (`+5 pp` and 95% family bootstrap CI lower bound > 0) must pass.
      3. Sealed Use risk bound (`use_receipt.verdict_scope == 'meets_production_risk_bound'`,
         requiring n >= 149 independent families at 0 errors for 95% UCB <= 2%) must pass.
    """
    blocked: list[str] = []
    non_sim_ok = not bool(is_simulation)
    if not non_sim_ok:
        blocked.append("Simulation / local demo engine cannot be promoted as a production release.")

    beh = scorecard.get("behavior_receipt") or {}
    paired = beh.get("paired_vs_comparator")
    beh_ok = bool(isinstance(paired, Mapping) and paired.get("meets_5pp_and_ci_gate") is True)
    if not beh_ok:
        blocked.append("Paired behavior gate (delta >= +5 pp with 95% CI > 0) is not satisfied.")

    use_rec = scorecard.get("use_receipt") or {}
    use_scope = str(use_rec.get("verdict_scope") or "")
    use_ok = use_scope == "meets_production_risk_bound"
    if not use_ok:
        blocked.append(
            f"Use risk gate is '{use_scope or 'missing'}' "
            f"(independent_auto_families={use_rec.get('independent_auto_families')}, "
            f"exact_binomial_95_risk_ucb={use_rec.get('exact_binomial_95_risk_ucb')})."
        )

    passed = non_sim_ok and beh_ok and use_ok
    report = {
        "passed": passed,
        "non_simulation_passed": non_sim_ok,
        "behavior_gate_passed": beh_ok,
        "use_gate_passed": use_ok,
        "blocked_reasons": blocked,
    }
    if enforce and not passed:
        raise PromotionGateError("Production promotion blocked: " + " ".join(blocked))
    return report


_HEX_DIGEST_RE = re.compile(r"^[0-9a-fA-F]{10,64}$")


# -----------------------------------------------------------------------------
# Step One Competitive Benchmark Gate (Amber 150M 42.75 on Full Decision Index 0.3)
# -----------------------------------------------------------------------------

def evaluate_step_one_benchmark_gate(
    *,
    candidate_release_id: str,
    candidate_score: float,
    eligible_requests_scored: int,
    unsupported_count: int,
    inference_error_count: int,
    model_sha256: str,
    renderer_sha256: str,
    suite_sha256: str,
    scorer_sha256: str,
    predictions_sha256: str,
    area_scores: Mapping[str, float] | None = None,
    comparator_name: str = "Amber 150M",
    comparator_revision: str = "experiments/competitors_20261113/amber-hub.json",
    benchmark_edition: str = "Decision Index 0.3 Public",
    comparator_score: float = 42.75,
    expected_eligible_requests: int = 140_178,
    published_precision: int = 2,
    is_mock_or_smoke: bool = False,
) -> dict[str, Any]:
    """
    Host-owned Step One Gate (SPEC.md + IMPLEMENTATION.md):
      - Refuses partial/smoke subsets (`eligible_requests_scored != expected_eligible_requests`)
        or mock predictions from claiming Step One.
      - Compares official chance-adjusted public score against predeclared comparator at
        published precision (`round(candidate, p) > round(comparator, p)`).
      - A miss keeps Step One OPEN and marks `informed_development=True` for audit logging.
    """
    reasons: list[str] = []
    if is_mock_or_smoke:
        reasons.append("Mock or smoke runs can exercise plumbing only and cannot pass Step One.")
    if eligible_requests_scored != expected_eligible_requests:
        reasons.append(
            f"Incomplete benchmark denominator: scored {eligible_requests_scored:,} of "
            f"{expected_eligible_requests:,} required requests on {benchmark_edition}."
        )
    if inference_error_count > 0:
        reasons.append(f"Non-zero unhandled inference errors: {inference_error_count}.")
    for label, digest in (
        ("model_sha256", model_sha256),
        ("renderer_sha256", renderer_sha256),
        ("suite_sha256", suite_sha256),
        ("scorer_sha256", scorer_sha256),
        ("predictions_sha256", predictions_sha256),
    ):
        clean_digest = str(digest or "").strip()
        if not _HEX_DIGEST_RE.match(clean_digest):
            reasons.append(f"Invalid or non-hex artifact SHA-256 digest '{label}': {clean_digest!r}.")

    cand_rounded = round(float(candidate_score), published_precision)
    comp_rounded = round(float(comparator_score), published_precision)
    gap = round(float(candidate_score) - float(comparator_score), published_precision)
    beat_comparator = cand_rounded > comp_rounded
    if not beat_comparator:
        reasons.append(
            f"Score {cand_rounded:.{published_precision}f} did not exceed comparator "
            f"{comparator_name} ({comp_rounded:.{published_precision}f}); gap={gap:+.{published_precision}f}."
        )

    passed = len(reasons) == 0
    return {
        "milestone": "step_one_general_model_win",
        "step_one_passed": passed,
        "status": "PASSED" if passed else "OPEN",
        "benchmark_edition": benchmark_edition,
        "comparator": {
            "name": comparator_name,
            "revision": comparator_revision,
            "score": comp_rounded,
            "published_precision": published_precision,
            "expected_eligible_requests": expected_eligible_requests,
        },
        "candidate": {
            "release_id": candidate_release_id,
            "score": cand_rounded,
            "raw_score": float(candidate_score),
            "gap_to_comparator": gap,
            "eligible_requests_scored": eligible_requests_scored,
            "unsupported_count": unsupported_count,
            "inference_error_count": inference_error_count,
            "coverage_rate": round(
                max(0, eligible_requests_scored - unsupported_count) / max(1, expected_eligible_requests), 6
            ),
            "area_scores": dict(area_scores or {}),
        },
        "digests": {
            "model_sha256": model_sha256,
            "renderer_sha256": renderer_sha256,
            "suite_sha256": suite_sha256,
            "scorer_sha256": scorer_sha256,
            "predictions_sha256": predictions_sha256,
        },
        "informed_development_on_miss": not passed,
        "reasons": reasons if reasons else [f"PASS: {candidate_release_id} ({cand_rounded}) > {comparator_name} ({comp_rounded}) on full {expected_eligible_requests:,} suite."],
    }
