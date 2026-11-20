"""Pure deterministic application policy for `invoice_matching` (independent transfer workflow)."""

from __future__ import annotations

from typing import Any

from testforge.box.identities import VisibilityReport, select_min_expected_cost_action
from testforge.box.workflows import DecisionOutcome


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

    amt = float(state.get("invoice_amount_usd") or 0.0)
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
