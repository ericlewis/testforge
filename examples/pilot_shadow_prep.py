#!/usr/bin/env python3
"""No-cost External Workflow Pilot preparation harness (`HER-32`).

Reuses existing repository workflows, adapters, and sealed-evaluation primitives:
  - `workflows/repair_triage/` & `workflows/invoice_matching/`
  - `testforge.box.engines.HerbSystemOneEngineAdapter` (isolated shadow runs only)
  - `testforge.box.sealed_eval` (`freeze_predictions`, `score_sealed_predictions`,
    `verify_release_scorecard_integrity`, `check_promotion_gates`)
  - `testforge.box.identities` (`exact_binomial_risk_ucb`, `min_independent_samples_for_risk_bound`)

Enforces strict no-cost / no-prod guardrails:
  - Never writes to `box_data/` or modifies `active_release.json`
  - Never invokes external customer data, paid LLM APIs, or live operational actions
  - Separates workflow-only baseline comparison from matched-budget training comparisons
  - Computes 95% Clopper-Pearson UCB strictly on the independent automated-proposal denominator
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path
from typing import Any, Mapping, Sequence

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from testforge.box.engines import DecisionEngine, HerbSystemOneEngineAdapter  # noqa: E402
from testforge.box.identities import (  # noqa: E402
    compute_source_family_id,
    exact_binomial_risk_ucb,
    min_independent_samples_for_risk_bound,
)
from testforge.box.sealed_eval import (  # noqa: E402
    SplitRole,
    check_promotion_gates,
    freeze_predictions,
    score_sealed_predictions,
    verify_release_scorecard_integrity,
)
from testforge.box.workflows import WorkflowPackage, WorkflowQuestionSpec, list_workflows  # noqa: E402


class DeterministicCodeBaselineEngine:
    """Zero-model-call Cheaper Rival #1 baseline exercising pure deterministic workflow policies.

    Emits calibrated-neutral/unresolved placeholder judgments so `workflows/repair_triage/policy.py`
    (literal serial regex, warranty, truncation) and `workflows/invoice_matching/policy.py`
    (`fact_join` conflict/missing detection, USD ceiling, truncation) execute deterministically while
    non-literal linguistic cases safely escalate to manual review.
    """

    backend_kind = "deterministic_code_baseline"

    def __init__(self, release_id: str = "deterministic-code-baseline-v1") -> None:
        self.release_id = release_id
        self.model_calls = 0

    def predict_workflow(
        self,
        *,
        state: dict[str, Any],
        state_text: str,
        questions: Sequence[WorkflowQuestionSpec],
        drop_label_names: bool = False,
        grouped_mode: bool = True,
    ) -> dict[str, dict[str, Any]]:
        out: dict[str, dict[str, Any]] = {}
        for q in questions:
            k = len(q.options)
            probs = [1.0 / k] * k if k else []
            top_id = q.options[0].id if q.options else "unresolved"
            if q.qid == "tested_device_ref" and any(o.id == "unresolved" for o in q.options):
                idx = next(i for i, o in enumerate(q.options) if o.id == "unresolved")
                probs = [0.70 if i == idx else 0.30 / max(1, k - 1) for i in range(k)]
                top_id = "unresolved"
            elif q.qid == "approved_po_target" and any(o.id == "po_unspecified" for o in q.options):
                idx = next(i for i, o in enumerate(q.options) if o.id == "po_unspecified")
                probs = [0.70 if i == idx else 0.30 / max(1, k - 1) for i in range(k)]
                top_id = "po_unspecified"
            elif q.kind == "noul" and k == 2:
                probs = [0.5, 0.5]
                top_id = q.options[0].id
            out[q.qid] = {
                "probs": probs,
                "top_id": top_id,
                "score_availability": "complete",
            }
        return out


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def load_repo_shadow_dataset(repo_root: Path = REPO_ROOT) -> tuple[dict[str, WorkflowPackage], list[dict[str, Any]], list[dict[str, Any]]]:
    """Assemble deduplicated blind requests + sealed keys strictly from existing repo fixtures."""
    workflows = {wf.workflow_id: wf for wf in list_workflows(repo_root / "workflows")}
    requests_by_id: dict[str, dict[str, Any]] = {}
    keys_by_id: dict[str, dict[str, Any]] = {}

    # 1. Canonical family-grouped case families from box_data/case_families/
    sealed_meta_by_id: dict[str, dict[str, Any]] = {}
    for key_file in (
        repo_root / "box_data" / "autopilot" / "baseline_sealed" / "key.jsonl",
        repo_root / "box_data" / "autopilot" / "sealed_eval" / "sealed_key.jsonl",
    ):
        if key_file.exists():
            for row in _read_jsonl(key_file):
                sealed_meta_by_id[str(row["request_id"])] = row

    cf_dir = repo_root / "box_data" / "case_families"
    for cf_path in sorted(cf_dir.glob("*.json")):
        fam = json.loads(cf_path.read_text(encoding="utf-8"))
        for var in fam.get("variants", []):
            rid = str(var["variant_id"])
            requests_by_id[rid] = {
                "request_id": rid,
                "workflow_id": str(var["workflow_id"]),
                "state": dict(var["state"]),
            }
            meta = sealed_meta_by_id.get(rid, {})
            tp = list(var.get("target_probs") or [])
            opt_ids = list(var.get("option_ids") or [])
            exp_opt = meta.get("expected_option_id")
            if exp_opt is None and not (var.get("role") == "ambiguous_case" and len(set(tp)) == 1):
                if len(tp) == len(opt_ids) and tp:
                    exp_opt = opt_ids[max(range(len(tp)), key=lambda i: tp[i])]
            keys_by_id[rid] = {
                "request_id": rid,
                "qid": str(var["qid"]),
                "expected_option_id": exp_opt,
                "expected_policy_action": str(var["expected_policy_action"]),
                "source_family_id": str(var["source_family_id"]),
                "pair_id": meta.get("pair_id"),
                "role": str(var.get("role", "ordinary")),
                "target_probs": tp,
                "target_semantics": str(var["target_semantics"]),
                "knowable": bool(
                    meta.get(
                        "knowable",
                        not (var.get("role") == "ambiguous_case" and var.get("target_semantics") == "reviewer_consensus"),
                    )
                ),
                "candidate_in_menu": bool(
                    meta.get(
                        "candidate_in_menu",
                        var["expected_policy_action"] != "propose_review_omitted_candidate",
                    )
                ),
            }

    # 2. Add deterministic Cheaper Rival #1 literal-serial and missing-PO workflow examples
    extra_examples = [
        (
            "EX-repair-literal-serial",
            "repair_triage",
            "ex_deterministic_literal_rival",
            "customer_unit_verified",
            "yes",
            "propose_verification_present",
            compute_source_family_id("workflow_examples", "repair_literal_serial"),
            "ordinary",
            [0.0, 1.0],
            "audited_fact",
            True,
            True,
        ),
        (
            "EX-invoice-missing-po",
            "invoice_matching",
            "inv_missing_po_number",
            "invoice_match_verified",
            None,
            "escalate_ap_review",
            compute_source_family_id("workflow_examples", "invoice_missing_po"),
            "ambiguous_case",
            [0.5, 0.5],
            "audited_fact",
            False,
            True,
        ),
    ]
    for rid, wf_id, ex_id, qid, exp_opt, exp_act, fam_id, role, tprobs, sem, knowable, in_menu in extra_examples:
        wf = workflows[wf_id]
        ex = next((e for e in wf.examples if e["id"] == ex_id), None)
        if ex is None or rid in requests_by_id:
            continue
        requests_by_id[rid] = {"request_id": rid, "workflow_id": wf_id, "state": dict(ex["state"])}
        keys_by_id[rid] = {
            "request_id": rid,
            "qid": qid,
            "expected_option_id": exp_opt,
            "expected_policy_action": exp_act,
            "source_family_id": fam_id,
            "pair_id": None,
            "role": role,
            "target_probs": tprobs,
            "target_semantics": sem,
            "knowable": knowable,
            "candidate_in_menu": in_menu,
        }

    ordered_ids = sorted(requests_by_id.keys())
    return workflows, [requests_by_id[i] for i in ordered_ids], [keys_by_id[i] for i in ordered_ids]


def _family_scoped_risk(
    rows: Sequence[tuple[str, bool]],
    *,
    tolerated_risk: float,
    confidence: float,
) -> dict[str, Any]:
    """Aggregate outcomes per independent source_family_id (worst-case family error) and compute Clopper-Pearson UCB."""
    by_family: dict[str, list[bool]] = {}
    for fam_id, ok in rows:
        by_family.setdefault(fam_id, []).append(ok)
    n_families = len(by_family)
    n_family_errors = sum(1 for oks in by_family.values() if not all(oks))
    min_needed = min_independent_samples_for_risk_bound(tolerated_risk, confidence=confidence)
    ucb = exact_binomial_risk_ucb(n_family_errors, n_families, confidence=confidence)
    return {
        "requests_in_scope": len(rows),
        "independent_families": n_families,
        "family_errors": n_family_errors,
        "exact_binomial_95_risk_ucb": round(ucb, 4),
        "tolerated_risk_limit": tolerated_risk,
        "min_independent_families_at_zero_errors": min_needed,
        "underpowered": n_families < min_needed,
        "meets_bound": n_families >= min_needed and ucb <= tolerated_risk,
    }


def compute_scoped_auto_risk(
    predictions_jsonl: str | Path,
    answer_key_jsonl: str | Path,
    *,
    tolerated_risk: float = 0.02,
    confidence: float = 0.95,
) -> dict[str, Any]:
    """Compute independent-family 95% risk bounds strictly scoped to the automated-proposal denominator.

    Separates `all_automated`, `model_only_automated` (`route_kind == 'model_linguistic_judgment'`),
    and `deterministic_literal_automated` (`route_kind == 'deterministic_literal_match'`) so literal
    regex shortcuts cannot dilute or game model-judgment error bounds.
    """
    preds = {str(r["request_id"]): r for r in _read_jsonl(Path(predictions_jsonl))}
    keys = {str(r["request_id"]): r for r in _read_jsonl(Path(answer_key_jsonl))}

    all_auto: list[tuple[str, bool]] = []
    model_auto: list[tuple[str, bool]] = []
    literal_auto: list[tuple[str, bool]] = []

    for req_id, krow in sorted(keys.items()):
        prow = preds.get(req_id)
        if prow is None:
            continue
        outcome = prow.get("outcome") or {}
        if not outcome.get("automated"):
            continue
        receipt = prow.get("readout_receipt") or {}
        is_unsupported = bool(receipt.get("unsupported_reason")) or outcome.get("action") == "propose_review_unsupported"
        ok = (not is_unsupported) and (outcome.get("action") == krow["expected_policy_action"])
        fam_id = str(krow["source_family_id"])
        all_auto.append((fam_id, ok))
        if outcome.get("route_kind") == "deterministic_literal_match":
            literal_auto.append((fam_id, ok))
        else:
            model_auto.append((fam_id, ok))

    return {
        "total_eligible": len(keys),
        "all_automated": _family_scoped_risk(all_auto, tolerated_risk=tolerated_risk, confidence=confidence),
        "model_only_automated": _family_scoped_risk(model_auto, tolerated_risk=tolerated_risk, confidence=confidence),
        "deterministic_literal_automated": _family_scoped_risk(
            literal_auto, tolerated_risk=tolerated_risk, confidence=confidence
        ),
    }


def _percentile(values: Sequence[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    if len(ordered) == 1:
        return float(ordered[0])
    rank = (pct / 100.0) * (len(ordered) - 1)
    lo = int(rank)
    hi = min(len(ordered) - 1, lo + 1)
    frac = rank - lo
    return float(ordered[lo] + frac * (ordered[hi] - ordered[lo]))


def _assert_isolated_shadow_dir(shadow_dir: Path, repo_root: Path) -> None:
    resolved_shadow = shadow_dir.resolve()
    resolved_box = (repo_root / "box_data").resolve()
    if resolved_shadow == resolved_box or resolved_box in resolved_shadow.parents:
        raise ValueError(
            f"Refusing to run shadow prep inside tracked box_data ({resolved_box}); pass an isolated /tmp directory."
        )


def run_isolated_shadow_prep(
    *,
    shadow_dir: str | Path,
    repo_root: Path = REPO_ROOT,
    candidate_engine: DecisionEngine | None = None,
    split_role: SplitRole = "shadow_fresh",
    model_name: str = "herb-150m",
    base_url: str = "https://herb.ericlewis.ai/v1/systemone",
    live_candidate: bool = False,
) -> dict[str, Any]:
    """Run deterministic code baseline and optional isolated shadow incumbent against frozen repo fixtures."""
    out_dir = Path(shadow_dir)
    _assert_isolated_shadow_dir(out_dir, repo_root)
    out_dir.mkdir(parents=True, exist_ok=True)

    workflows, blind_requests, answer_rows = load_repo_shadow_dataset(repo_root)
    key_path = out_dir / "sealed_key.jsonl"
    key_path.write_text(
        "\n".join(json.dumps(r, sort_keys=True, ensure_ascii=False) for r in answer_rows) + "\n",
        encoding="utf-8",
    )

    baseline_engine = DeterministicCodeBaselineEngine()
    base_preds_path = out_dir / "preds_deterministic_baseline.jsonl"
    base_freeze = freeze_predictions(baseline_engine, workflows, blind_requests, base_preds_path)
    base_scorecard = score_sealed_predictions(
        base_preds_path,
        key_path,
        split_role=split_role,
        scoring_revision="pilot-prep-v1",
    )
    base_ok, base_errs = verify_release_scorecard_integrity(
        base_scorecard, base_preds_path, key_path, expected_split_role=split_role
    )
    base_scoped = compute_scoped_auto_risk(base_preds_path, key_path)

    report: dict[str, Any] = {
        "claim_scope": "no_cost_isolated_shadow_prep_not_customer_proof",
        "evaluation_mode": "workflow_only_evaluation",
        "training_control_status": (
            "not_a_matched_training_comparison: deterministic baseline and frozen incumbent evaluate "
            "workflow routing only; matched equal-budget training controls require identical base "
            "checkpoint, dataset, optimizer steps, and research objective"
        ),
        "prod_pointer_mutated": False,
        "shadow_dir": str(out_dir),
        "dataset": {
            "total_requests": len(blind_requests),
            "workflows": sorted({r["workflow_id"] for r in blind_requests}),
            "unique_families": len({r["source_family_id"] for r in answer_rows}),
        },
        "deterministic_baseline": {
            "release_id": baseline_engine.release_id,
            "freeze": base_freeze,
            "integrity_verified": base_ok,
            "integrity_errors": base_errs,
            "scorecard": base_scorecard,
            "scoped_auto_risk": base_scoped,
        },
    }

    cand = candidate_engine
    if cand is None and live_candidate:
        cand = HerbSystemOneEngineAdapter(
            release_id=f"{model_name}-o1-shadow",
            model=model_name,
            endpoint_url=base_url,
            orders=1,
            no_store=True,
        )

    if cand is not None:
        cand_preds_path = out_dir / "preds_candidate_shadow.jsonl"
        cand_freeze = freeze_predictions(cand, workflows, blind_requests, cand_preds_path)
        cand_rows = _read_jsonl(cand_preds_path)
        latencies = [float(r.get("latency_ms", 0.0)) for r in cand_rows]
        cand_scorecard = score_sealed_predictions(
            cand_preds_path,
            key_path,
            split_role=split_role,
            scoring_revision="pilot-prep-v1",
            comparator_predictions_jsonl=base_preds_path,
        )
        cand_ok, cand_errs = verify_release_scorecard_integrity(
            cand_scorecard, cand_preds_path, key_path, expected_split_role=split_role
        )
        gate_status = check_promotion_gates(cand_scorecard, is_simulation=False, enforce=False)
        cand_scoped = compute_scoped_auto_risk(cand_preds_path, key_path)
        report["candidate_shadow"] = {
            "release_id": getattr(cand, "release_id", "unknown"),
            "backend_kind": getattr(cand, "backend_kind", "unknown"),
            "orders": getattr(cand, "orders", 1),
            "freeze": cand_freeze,
            "integrity_verified": cand_ok,
            "integrity_errors": cand_errs,
            "promotion_gate_status": gate_status,
            "scorecard": cand_scorecard,
            "scoped_auto_risk": cand_scoped,
            "latency_ms": {
                "p50": round(_percentile(latencies, 50), 2),
                "p95": round(_percentile(latencies, 95), 2),
            },
            "last_telemetry": getattr(cand, "last_telemetry", {}),
        }

    return report


def format_markdown_summary(report: Mapping[str, Any]) -> str:
    base = report["deterministic_baseline"]
    b_use = base["scorecard"]["use_receipt"]
    b_beh = base["scorecard"]["behavior_receipt"]
    lines = [
        "### External Workflow Pilot — Isolated No-Cost Prep Summary (`HER-32`)",
        "",
        f"- **Evaluation Mode:** `{report['evaluation_mode']}` · **Prod Pointer Mutated:** `{report['prod_pointer_mutated']}`",
        f"- **Fixtures:** `{report['dataset']['total_requests']}` requests across `{', '.join(report['dataset']['workflows'])}` (`{report['dataset']['unique_families']}` independent `source_family_id`s)",
        "",
        "| Engine (`orders=1`) | Both-Sides-Correct | Auto Coverage | Det. Literal Share | Scoped Auto Families (Model / All) | 95% Risk UCB (All) | Gate Scope |",
        "| :--- | ---: | ---: | ---: | :---: | ---: | :--- |",
        (
            f"| `{base['release_id']}` | `{b_beh['both_sides_correct_rate']:.1%}` | "
            f"`{b_use['three_menu_denominators']['useful_automation_coverage_all_eligible']:.1%}` | "
            f"`{b_use['deterministic_literal_code_share']:.1%}` | "
            f"`{base['scoped_auto_risk']['model_only_automated']['independent_families']}` / "
            f"`{base['scoped_auto_risk']['all_automated']['independent_families']}` | "
            f"`{base['scoped_auto_risk']['all_automated']['exact_binomial_95_risk_ucb']:.4f}` | "
            f"`{b_use['verdict_scope']}` |"
        ),
    ]
    if "candidate_shadow" in report:
        cand = report["candidate_shadow"]
        c_use = cand["scorecard"]["use_receipt"]
        c_beh = cand["scorecard"]["behavior_receipt"]
        lines.append(
            f"| `{cand['release_id']}` (`o{cand['orders']}`) | `{c_beh['both_sides_correct_rate']:.1%}` | "
            f"`{c_use['three_menu_denominators']['useful_automation_coverage_all_eligible']:.1%}` | "
            f"`{c_use['deterministic_literal_code_share']:.1%}` | "
            f"`{cand['scoped_auto_risk']['model_only_automated']['independent_families']}` / "
            f"`{cand['scoped_auto_risk']['all_automated']['independent_families']}` | "
            f"`{cand['scoped_auto_risk']['all_automated']['exact_binomial_95_risk_ucb']:.4f}` | "
            f"`{c_use['verdict_scope']}` (`p50={cand['latency_ms']['p50']} ms`) |"
        )
    lines.append("")
    lines.append(f"> **Control Note:** {report['training_control_status']}.")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run no-cost External Workflow Pilot prep in isolated temp dir.")
    parser.add_argument("--shadow-dir", default="", help="Isolated output directory (defaults to secure /tmp dir).")
    parser.add_argument("--live", action="store_true", help="Also run isolated shadow smoke via HerbSystemOneEngineAdapter.")
    parser.add_argument("--model", default="herb-150m", help="Certified incumbent model for --live shadow smoke.")
    parser.add_argument("--base-url", default="https://herb.ericlewis.ai/v1/systemone")
    parser.add_argument("--json", action="store_true", dest="as_json")
    args = parser.parse_args()

    if args.shadow_dir:
        report = run_isolated_shadow_prep(
            shadow_dir=args.shadow_dir,
            live_candidate=args.live,
            model_name=args.model,
            base_url=args.base_url,
        )
    else:
        with tempfile.TemporaryDirectory(prefix="herb_pilot_shadow_") as tmp_dir:
            report = run_isolated_shadow_prep(
                shadow_dir=tmp_dir,
                live_candidate=args.live,
                model_name=args.model,
                base_url=args.base_url,
            )
    if args.as_json:
        print(json.dumps(report, indent=2))
    else:
        print(format_markdown_summary(report))


if __name__ == "__main__":
    main()
