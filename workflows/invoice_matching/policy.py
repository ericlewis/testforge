"""Pure deterministic application policy for `invoice_matching` (independent transfer workflow)."""

from __future__ import annotations

from typing import Any, Mapping

from testforge.box.identities import VisibilityReport, select_min_expected_cost_action
from testforge.box.workflows import DecisionOutcome
from testforge.fact_join import JoinHop, join_prose_evidence, join_structured_facts, should_escalate


_INVOICE_HOPS = (
    JoinHop(
        from_field="po_id",
        to_table="purchase_orders",
        to_key="po_id",
        label="purchase_order",
    ),
)


def preprocess_state(raw_state: Mapping[str, Any]) -> dict[str, Any]:
    """Resolves AP tables or retrieved prose chunks via `testforge.fact_join` without mutating input."""
    state = dict(raw_state)
    tables = raw_state.get("tables")
    target_id = raw_state.get("target_id", raw_state.get("invoice_id"))

    if isinstance(tables, Mapping) and target_id is not None:
        joined = join_structured_facts(
            tables,
            root_table="invoices",
            root_key="invoice_id",
            target_id=target_id,
            hops=_INVOICE_HOPS,
            root_label="invoice",
            event_table="approval_events",
            event_fk="po_id",
        )
        state["resolved_facts"] = joined
        state["evidence_status"] = joined.get("evidence_status", "missing_evidence")
        state["sources"] = joined.get("sources", [])
        if "missing_keys" in joined:
            state["missing_keys"] = joined["missing_keys"]
        if "conflicts" in joined:
            state["conflicts"] = joined["conflicts"]
        entity = joined.get("resolved_entity")
        inv_row = entity.get("invoice") if isinstance(entity, Mapping) else None
        if isinstance(inv_row, Mapping):
            if "invoice_amount_usd" not in state and inv_row.get("invoice_amount_usd") is not None:
                state["invoice_amount_usd"] = inv_row["invoice_amount_usd"]
            if "invoice_id" not in state and inv_row.get("invoice_id") is not None:
                state["invoice_id"] = inv_row["invoice_id"]
            if "invoice_po_ref" not in state and inv_row.get("po_id") is not None:
                state["invoice_po_ref"] = inv_row["po_id"]
        return state

    if "retrieved_chunks" in raw_state:
        entity_id = raw_state.get("invoice_id", raw_state.get("entity_id", ""))
        prose = join_prose_evidence(str(entity_id), raw_state.get("retrieved_chunks"))
        state["resolved_evidence"] = prose
        if "FLAG: CONFLICTING_TIMESTAMPS" in prose:
            state["evidence_status"] = "conflict_detected"
        elif "FLAG: MISSING_EVIDENCE" in prose:
            state["evidence_status"] = "missing_evidence"
        else:
            state["evidence_status"] = "resolved_ok"
        return state

    return state


def decide(
    state: dict[str, Any],
    judgments: dict[str, dict[str, Any]],
    thresholds: dict[str, float],
    visibility: VisibilityReport,
) -> DecisionOutcome:
    if visibility.any_truncated:
        return DecisionOutcome(
            action="escalate_ap_review",
            automated=False,
            insufficient_evidence=True,
            reason="Invoice or approval text truncated; escalated for AP review.",
        )

    work_state = preprocess_state(state) if ("tables" in state or "retrieved_chunks" in state) else state
    if (
        should_escalate(work_state)
        or should_escalate(work_state.get("resolved_facts"))
        or should_escalate(work_state.get("resolved_evidence"))
    ):
        return DecisionOutcome(
            action="escalate_ap_review",
            automated=False,
            insufficient_evidence=True,
            reason=(
                "Deterministic fact-join detected missing or conflicting AP evidence "
                f"(status={work_state.get('evidence_status', 'unknown')}); escalated for AP review."
            ),
            checks={
                "evidence_status": work_state.get("evidence_status"),
                "missing_keys": work_state.get("missing_keys"),
                "conflicts": work_state.get("conflicts"),
            },
        )

    amt = float(work_state.get("invoice_amount_usd") or 0.0)
    max_auto = float(thresholds.get("auto_approve_max_usd", 50000.0))
    if amt > max_auto:
        return DecisionOutcome(
            action="escalate_ap_review",
            automated=False,
            insufficient_evidence=False,
            reason=f"Invoice amount ${amt:,.2f} exceeds deterministic auto-approval ceiling ${max_auto:,.2f}.",
            checks={"amount_usd": amt, "max_auto": max_auto},
        )

    match_j = judgments["invoice_match_verified"]
    po_j = judgments["approved_po_target"]
    p_no, p_yes = float(match_j["probs"][0]), float(match_j["probs"][1])
    min_conf = float(thresholds.get("min_match_confidence", 0.75))

    if po_j["top_id"] == "po_unspecified" or max(p_no, p_yes) < min_conf:
        return DecisionOutcome(
            action="escalate_ap_review",
            automated=False,
            insufficient_evidence=True,
            reason=(
                f"Insufficient PO evidence (approved_po_target={po_j['top_id']}, "
                f"p_verified={p_yes:.2f} < {min_conf:.2f}); routed to AP review."
            ),
            checks={"approved_po_target": po_j["top_id"], "p_verified": round(p_yes, 4)},
        )

    cost_matrix = {
        "approve_payout": [60.0, 1.0],
        "hold_invoice": [3.0, 10.0],
        "escalate_ap_review": [5.0, 5.0],
    }
    choice = select_min_expected_cost_action([p_no, p_yes], cost_matrix, escalation_action="escalate_ap_review")
    action = choice["action"]
    return DecisionOutcome(
        action=action,
        automated=action != "escalate_ap_review",
        insufficient_evidence=False,
        reason=(
            f"Bayes-optimal AP action '{action}' (expected_cost={choice['chosen_expected_cost']:.2f}, "
            f"approved_po_target={po_j['top_id']}, p_verified={p_yes:.2f})."
        ),
        expected_costs=choice["expected_costs"],
        checks={"approved_po_target": po_j["top_id"], "p_verified": round(p_yes, 4), "amount_usd": amt},
    )
