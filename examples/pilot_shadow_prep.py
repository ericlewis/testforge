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
import csv
import json
import sys
import tempfile
from pathlib import Path
from typing import Any, Literal, Mapping, Sequence

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from testforge.box.cases import SealAdmissionValidator  # noqa: E402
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


def _load_workflows_map(repo_root: Path) -> dict[str, WorkflowPackage]:
    return {wf.workflow_id: wf for wf in list_workflows(repo_root / "workflows")}


def load_repo_shadow_dataset(repo_root: Path = REPO_ROOT) -> tuple[dict[str, WorkflowPackage], list[dict[str, Any]], list[dict[str, Any]]]:
    """Assemble deduplicated blind requests + sealed keys strictly from existing repo fixtures."""
    workflows = _load_workflows_map(repo_root)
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


_VALID_PARTNER_SPLITS = frozenset(
    {"train", "development", "selection", "calibration", "confirmation", "shadow_fresh"}
)
_VALID_PARTNER_ROLES = frozenset(
    {"ordinary", "minimal_repro", "decisive_edit", "irrelevant_edit", "ambiguous_case", "independent_transfer"}
)
_VALID_PERMISSION_SCOPES = frozenset({"private_local", "consented_public_transfer", "revoked"})
_WORKFLOW_STATE_KEYS: dict[str, tuple[str, ...]] = {
    "repair_triage": (
        "ticket_id",
        "customer_serial",
        "loaner_serial",
        "warranty_active",
        "customer_message",
        "technician_notes",
    ),
    "invoice_matching": (
        "invoice_id",
        "invoice_po_ref",
        "other_po_ref",
        "invoice_amount_usd",
        "vendor_note",
        "approval_memo",
    ),
}


def _parse_bool_flag(raw: Any, *, default: bool = True) -> bool:
    if raw is None or raw == "":
        return default
    if isinstance(raw, bool):
        return raw
    txt = str(raw).strip().lower()
    if txt in ("true", "1", "yes"):
        return True
    if txt in ("false", "0", "no"):
        return False
    raise ValueError(f"Invalid boolean flag value: {raw!r}")


def _parse_float_list(raw: Any) -> list[float]:
    if raw is None or raw == "":
        return []
    parsed = json.loads(raw) if isinstance(raw, str) else raw
    if not isinstance(parsed, Sequence) or isinstance(parsed, (str, bytes)):
        raise ValueError(f"target_probs must be a JSON array, got {raw!r}")
    return [float(x) for x in parsed]


def _coerce_csv_state(row: Mapping[str, str], workflow_id: str) -> dict[str, Any]:
    raw_state = (row.get("state") or "").strip()
    state: dict[str, Any] = json.loads(raw_state) if raw_state else {}
    if not isinstance(state, dict):
        raise ValueError("CSV 'state' column must decode to a JSON object.")

    for key in _WORKFLOW_STATE_KEYS.get(workflow_id, ()):
        val = row.get(key)
        if val is None or val == "":
            continue
        if key == "warranty_active":
            state[key] = _parse_bool_flag(val)
        elif key == "invoice_amount_usd":
            state[key] = float(val)
        else:
            state[key] = str(val)

    for col, val in row.items():
        if col.startswith("state.") and val not in (None, ""):
            subkey = col[len("state.") :]
            if subkey == "warranty_active":
                state[subkey] = _parse_bool_flag(val)
            elif subkey == "invoice_amount_usd":
                state[subkey] = float(val)
            else:
                state[subkey] = str(val)
    return state


def load_partner_intake_records(intake_path: str | Path) -> list[dict[str, Any]]:
    """Load candidate external workflow intake rows from `.jsonl` or `.csv` without mutating prod state."""
    path = Path(intake_path)
    suffix = path.suffix.lower()
    if suffix == ".jsonl":
        records: list[dict[str, Any]] = []
        for line_no, raw_line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
            stripped = raw_line.strip()
            if not stripped:
                continue
            obj = json.loads(stripped)
            if not isinstance(obj, dict):
                raise ValueError(f"{path}:{line_no}: expected JSON object row.")
            records.append(obj)
        return records

    if suffix == ".csv":
        rows: list[dict[str, Any]] = []
        with path.open("r", encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle)
            for row in reader:
                wf_id = str(row.get("workflow_id") or "").strip()
                exp_opt = row.get("expected_option_id")
                pair_id = row.get("pair_id")
                rows.append(
                    {
                        "request_id": str(row.get("request_id") or "").strip(),
                        "workflow_id": wf_id,
                        "qid": str(row.get("qid") or "").strip(),
                        "state": _coerce_csv_state(row, wf_id),
                        "expected_policy_action": str(row.get("expected_policy_action") or "").strip(),
                        "expected_option_id": exp_opt.strip() if exp_opt and exp_opt.strip() else None,
                        "source_family_id": str(row.get("source_family_id") or "").strip(),
                        "split": str(row.get("split") or "shadow_fresh").strip(),
                        "permission_scope": str(row.get("permission_scope") or "private_local").strip(),
                        "role": str(row.get("role") or "ordinary").strip(),
                        "pair_id": pair_id.strip() if pair_id and pair_id.strip() else None,
                        "target_probs": _parse_float_list(row.get("target_probs")),
                        "target_semantics": str(row.get("target_semantics") or "").strip() or None,
                        "knowable": _parse_bool_flag(row.get("knowable"), default=True),
                        "candidate_in_menu": _parse_bool_flag(row.get("candidate_in_menu"), default=True),
                        "score_complete": _parse_bool_flag(row.get("score_complete"), default=True),
                    }
                )
        return rows

    raise ValueError(f"Unsupported partner intake extension '{path.suffix}'; expected '.jsonl' or '.csv'.")


def validate_partner_intake_records(
    records: Sequence[Mapping[str, Any]],
    *,
    repo_root: Path = REPO_ROOT,
    export_target: Literal["private_local", "public_release"] = "private_local",
    min_independent_families: int = 149,
) -> dict[str, Any]:
    """Validate external pilot intake schema, SealAdmissionValidator invariants, and >=149 family power."""
    workflows = _load_workflows_map(repo_root)
    schema_errors: list[str] = []
    warnings: list[str] = []
    seen_request_ids: set[str] = set()
    pair_families: dict[str, set[str]] = {}
    seal_records: list[dict[str, Any]] = []
    normalized_requests: list[dict[str, Any]] = []
    normalized_keys: list[dict[str, Any]] = []
    families_by_split: dict[str, set[str]] = {}
    families_by_workflow: dict[str, set[str]] = {}

    if not records:
        schema_errors.append("Partner intake contains zero records.")

    for idx, rec in enumerate(records):
        rid = str(rec.get("request_id") or "").strip()
        wf_id = str(rec.get("workflow_id") or "").strip()
        qid = str(rec.get("qid") or "").strip()
        fam_id = str(rec.get("source_family_id") or "").strip()
        split = str(rec.get("split") or "shadow_fresh").strip()
        role = str(rec.get("role") or "ordinary").strip()
        perm = str(rec.get("permission_scope") or "private_local").strip()
        exp_act = str(rec.get("expected_policy_action") or "").strip()
        pair_id = str(rec.get("pair_id")).strip() if rec.get("pair_id") else None
        state = rec.get("state")

        row_err = False
        if not rid:
            schema_errors.append(f"Row {idx}: missing required 'request_id'.")
            row_err = True
        elif rid in seen_request_ids:
            schema_errors.append(f"Row {idx}: duplicate request_id '{rid}'.")
            row_err = True
        else:
            seen_request_ids.add(rid)

        wf = workflows.get(wf_id)
        if wf is None:
            schema_errors.append(f"Row {idx} ({rid}): unknown workflow_id '{wf_id}'.")
            row_err = True

        if not isinstance(state, Mapping) or not state:
            schema_errors.append(f"Row {idx} ({rid}): 'state' must be a non-empty JSON object.")
            row_err = True

        if not fam_id:
            schema_errors.append(f"Row {idx} ({rid}): missing required independent 'source_family_id'.")
            row_err = True
        elif pair_id:
            pair_families.setdefault(pair_id, set()).add(fam_id)

        if split not in _VALID_PARTNER_SPLITS:
            schema_errors.append(f"Row {idx} ({rid}): invalid split '{split}'.")
            row_err = True
        if role not in _VALID_PARTNER_ROLES:
            schema_errors.append(f"Row {idx} ({rid}): invalid role '{role}'.")
            row_err = True
        if perm not in _VALID_PERMISSION_SCOPES:
            schema_errors.append(f"Row {idx} ({rid}): invalid permission_scope '{perm}'.")
            row_err = True

        qspec: WorkflowQuestionSpec | None = None
        if wf is not None:
            q_by_id = {q.qid: q for q in wf.questions}
            qspec = q_by_id.get(qid)
            if qspec is None:
                schema_errors.append(f"Row {idx} ({rid}): unknown qid '{qid}' for workflow '{wf_id}'.")
                row_err = True
            allowed_actions = set(wf.cost_matrix.keys()) | {"propose_review_omitted_candidate"}
            if exp_act not in allowed_actions:
                schema_errors.append(
                    f"Row {idx} ({rid}): invalid expected_policy_action '{exp_act}' for '{wf_id}'."
                )
                row_err = True

        try:
            score_complete = _parse_bool_flag(rec.get("score_complete", True), default=True)
            tprobs = _parse_float_list(rec.get("target_probs"))
        except (TypeError, ValueError) as exc:
            schema_errors.append(f"Row {idx} ({rid}): {exc}")
            score_complete = False
            tprobs = []
            row_err = True

        if qspec is not None and score_complete and len(tprobs) != len(qspec.options):
            schema_errors.append(
                f"Row {idx} ({rid}): target_probs length {len(tprobs)} != {len(qspec.options)} options for '{qid}'."
            )
            row_err = True

        exp_opt = rec.get("expected_option_id")
        if qspec is not None and exp_opt is not None:
            valid_opts = {str(opt.id) for opt in qspec.options}
            if str(exp_opt) not in valid_opts:
                schema_errors.append(
                    f"Row {idx} ({rid}): expected_option_id '{exp_opt}' not in options {sorted(valid_opts)}."
                )
                row_err = True

        seal_records.append(
            {
                "variant_id": rid or f"row_{idx}",
                "decision_id": rid or f"row_{idx}",
                "source_family_id": fam_id,
                "split": split,
                "permission_scope": perm,
                "target_probs": tprobs,
                "score_complete": score_complete,
            }
        )

        if fam_id:
            families_by_split.setdefault(split, set()).add(fam_id)
            if wf_id:
                families_by_workflow.setdefault(wf_id, set()).add(fam_id)

        if not row_err and wf is not None and qspec is not None:
            knowable = _parse_bool_flag(rec.get("knowable"), default=(role != "ambiguous_case"))
            in_menu = _parse_bool_flag(
                rec.get("candidate_in_menu"),
                default=(exp_act != "propose_review_omitted_candidate"),
            )
            tsem = str(rec.get("target_semantics") or qspec.target_semantics)
            normalized_requests.append({"request_id": rid, "workflow_id": wf_id, "state": dict(state)})
            normalized_keys.append(
                {
                    "request_id": rid,
                    "qid": qid,
                    "expected_option_id": str(exp_opt) if exp_opt is not None else None,
                    "expected_policy_action": exp_act,
                    "source_family_id": fam_id,
                    "pair_id": pair_id,
                    "role": role,
                    "target_probs": tprobs,
                    "target_semantics": tsem,
                    "knowable": knowable,
                    "candidate_in_menu": in_menu,
                }
            )

    for pid, fams in sorted(pair_families.items()):
        if len(fams) > 1:
            schema_errors.append(
                f"pair_id '{pid}' crosses distinct source_family_ids {sorted(fams)}; paired edits must share 1 source_family_id."
            )

    seal = SealAdmissionValidator.validate_and_seal(seal_records, export_target=export_target)
    all_fams = set().union(*families_by_split.values()) if families_by_split else set()
    shadow_fams = len(families_by_split.get("shadow_fresh", set()))
    underpowered = shadow_fams < min_independent_families
    passed = len(schema_errors) == 0 and bool(seal["passed"])
    if passed and underpowered:
        warnings.append(
            f"Valid schema/seal, but shadow_fresh independent families ({shadow_fams}) < {min_independent_families}; "
            "remains offline/underpowered for <2% 95% upper risk gate."
        )

    return {
        "passed": passed,
        "export_target": export_target,
        "schema_error_count": len(schema_errors),
        "schema_errors": schema_errors,
        "warnings": warnings,
        "seal": seal,
        "dataset_summary": {
            "total_rows": len(records),
            "unique_families": len(all_fams),
            "families_by_split": {k: len(v) for k, v in sorted(families_by_split.items())},
            "families_by_workflow": {k: len(v) for k, v in sorted(families_by_workflow.items())},
            "shadow_fresh_families": shadow_fams,
            "required_zero_error_families_95_ucb_2pct": min_independent_samples_for_risk_bound(0.02, confidence=0.95),
            "underpowered_for_2pct_gate": underpowered,
        },
        "normalized_requests": normalized_requests,
        "normalized_keys": normalized_keys,
    }


def validate_partner_intake_file(
    intake_path: str | Path,
    *,
    repo_root: Path = REPO_ROOT,
    export_target: Literal["private_local", "public_release"] = "private_local",
    min_independent_families: int = 149,
) -> dict[str, Any]:
    """Load `.jsonl` or `.csv` partner intake export and validate schema, seal invariants, and family power."""
    records = load_partner_intake_records(intake_path)
    out = validate_partner_intake_records(
        records,
        repo_root=repo_root,
        export_target=export_target,
        min_independent_families=min_independent_families,
    )
    out["intake_path"] = str(intake_path)
    return out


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
    intake_path: str | Path | None = None,
    export_target: Literal["private_local", "public_release"] = "private_local",
) -> dict[str, Any]:
    """Run deterministic code baseline and optional isolated shadow incumbent against frozen fixtures or validated partner intake."""
    out_dir = Path(shadow_dir)
    _assert_isolated_shadow_dir(out_dir, repo_root)
    out_dir.mkdir(parents=True, exist_ok=True)

    intake_summary: dict[str, Any] | None = None
    if intake_path is not None:
        intake_rep = validate_partner_intake_file(
            intake_path,
            repo_root=repo_root,
            export_target=export_target,
        )
        if not intake_rep["passed"]:
            raise ValueError(
                f"Partner intake failed validation: errors={intake_rep['schema_errors'] + intake_rep['seal']['errors']}, "
                f"quarantined={intake_rep['seal']['quarantined']}"
            )
        workflows = _load_workflows_map(repo_root)
        blind_requests = intake_rep["normalized_requests"]
        answer_rows = intake_rep["normalized_keys"]
        intake_summary = {
            k: v
            for k, v in intake_rep.items()
            if k not in ("normalized_requests", "normalized_keys")
        }
    else:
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
    if intake_summary is not None:
        report["intake_validation"] = intake_summary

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
    parser = argparse.ArgumentParser(description="Run no-cost External Workflow Pilot prep or validate partner intake.")
    parser.add_argument("--shadow-dir", default="", help="Isolated output directory (defaults to secure /tmp dir).")
    parser.add_argument("--intake", default="", help="Optional validated partner CSV/JSONL intake file for isolated shadow run.")
    parser.add_argument(
        "--validate-intake",
        default="",
        help="Validate a partner .jsonl or .csv intake file against SealAdmissionValidator and exit.",
    )
    parser.add_argument(
        "--export-target",
        choices=("private_local", "public_release"),
        default="private_local",
        help="Admission permission policy enforced by SealAdmissionValidator.",
    )
    parser.add_argument("--live", action="store_true", help="Also run isolated shadow smoke via HerbSystemOneEngineAdapter.")
    parser.add_argument("--model", default="herb-150m", help="Certified incumbent model for --live shadow smoke.")
    parser.add_argument("--base-url", default="https://herb.ericlewis.ai/v1/systemone")
    parser.add_argument("--json", action="store_true", dest="as_json")
    args = parser.parse_args()

    if args.validate_intake:
        intake_rep = validate_partner_intake_file(args.validate_intake, export_target=args.export_target)
        out_rep = {k: v for k, v in intake_rep.items() if k not in ("normalized_requests", "normalized_keys")}
        if args.as_json:
            print(json.dumps(out_rep, indent=2))
        else:
            print(
                f"Intake validation passed={out_rep['passed']} · rows={out_rep['dataset_summary']['total_rows']} · "
                f"families={out_rep['dataset_summary']['unique_families']} · "
                f"underpowered_for_2pct={out_rep['dataset_summary']['underpowered_for_2pct_gate']} · "
                f"seal_sha256={out_rep['seal']['seal_sha256'][:12]}"
            )
            for err in out_rep["schema_errors"] + out_rep["seal"]["errors"]:
                print(f"ERROR: {err}", file=sys.stderr)
        if not out_rep["passed"]:
            raise SystemExit(1)
        return

    intake_arg: str | None = args.intake or None
    if args.shadow_dir:
        report = run_isolated_shadow_prep(
            shadow_dir=args.shadow_dir,
            live_candidate=args.live,
            model_name=args.model,
            base_url=args.base_url,
            intake_path=intake_arg,
            export_target=args.export_target,
        )
    else:
        with tempfile.TemporaryDirectory(prefix="herb_pilot_shadow_") as tmp_dir:
            report = run_isolated_shadow_prep(
                shadow_dir=tmp_dir,
                live_candidate=args.live,
                model_name=args.model,
                base_url=args.base_url,
                intake_path=intake_arg,
                export_target=args.export_target,
            )
    if args.as_json:
        print(json.dumps(report, indent=2))
    else:
        print(format_markdown_summary(report))


if __name__ == "__main__":
    main()
