"""Pure deterministic proposed-routing policy for `repair_triage` (SPEC.md contract).

Rules:
  1. Emits PROPOSED ROUTING ONLY — never releases hardware or authorizes refunds.
  2. Cheaper Rival #1 (Deterministic Literal Serial Match): if unambiguous literal serials
     in `technician_notes` match `customer_serial` or `loaner_serial` directly with a passing test,
     route deterministically (`route_kind="deterministic_literal_match"`) and count it separately!
  3. Conflicts, omitted menu candidates, truncated visibility, missing evidence, or subthreshold
     confidence always route to review.
"""

from __future__ import annotations

import re
from typing import Any

from testforge.box.identities import VisibilityReport, select_min_expected_cost_action
from testforge.box.workflows import DecisionOutcome

_LITERAL_PASS_PATTERNS = (
    re.compile(r"\b([A-Z]+-[A-Z0-9-]{3,16})\s+(?:passed|verified|cleared)\b", re.IGNORECASE),
    re.compile(r"\b(?:passed|verified|cleared)\s+(?:bench\s+)?(?:test\s+)?(?:on\s+)?([A-Z]+-[A-Z0-9-]{3,16})\b", re.IGNORECASE),
)


def _check_literal_serial_shortcut(state: dict[str, Any]) -> str | None:
    """Returns 'customer_unit', 'loaner', 'other', or None if no unambiguous literal serial passed."""
    notes = str(state.get("technician_notes") or "")
    cust_sn = str(state.get("customer_serial") or "").strip().upper()
    loaner_sn = str(state.get("loaner_serial") or "").strip().upper()
    matched: set[str] = set()
    for pat in _LITERAL_PASS_PATTERNS:
        for m in pat.finditer(notes):
            matched.add(m.group(1).upper())
    if len(matched) != 1:
        return None
    sn = next(iter(matched))
    if cust_sn and sn == cust_sn and sn != loaner_sn:
        return "customer_unit"
    if loaner_sn and sn == loaner_sn and sn != cust_sn:
        return "loaner"
    return "other"


def decide(
    state: dict[str, Any],
    judgments: dict[str, dict[str, Any]],
    thresholds: dict[str, float],
    visibility: VisibilityReport,
) -> DecisionOutcome:
    # 1. Never auto-propose verification if input state/options were truncated
    if visibility.any_truncated:
        return DecisionOutcome(
            action="propose_review_unsupported",
            automated=False,
            insufficient_evidence=True,
            route_kind="escalation_guardrail",
            reason="Input state or option definitions were truncated; routed to review.",
            checks={"visibility_truncated": True},
        )

    # 2. Deterministic eligibility check owned by code
    warranty_active = bool(state.get("warranty_active", True))
    if not warranty_active:
        return DecisionOutcome(
            action="propose_review_unresolved",
            automated=False,
            insufficient_evidence=False,
            route_kind="escalation_guardrail",
            reason="Warranty inactive; deterministic policy routes to manual billing review.",
            checks={"warranty_active": False},
        )

    # 3. Cheaper Rival #1: Deterministic literal serial match (counted separately from model routing!)
    avail_cands = state.get("available_device_candidates")
    literal_match = _check_literal_serial_shortcut(state)
    if literal_match == "other" or (avail_cands is not None and literal_match is not None and literal_match not in avail_cands):
        return DecisionOutcome(
            action="propose_review_omitted_candidate",
            automated=False,
            insufficient_evidence=True,
            route_kind="deterministic_literal_match",
            reason="Passing test names a third/omitted device not matching customer or loaner serial; routed to review.",
            checks={"literal_serial_match": literal_match, "candidate_omitted": True},
        )
    if literal_match == "customer_unit":
        return DecisionOutcome(
            action="propose_verification_present",
            automated=True,
            insufficient_evidence=False,
            route_kind="deterministic_literal_match",
            reason="Cheaper Rival #1: exact literal customer serial passed verification in technician log.",
            checks={"literal_serial_match": "customer_unit", "warranty_active": True},
        )
    if literal_match == "loaner":
        return DecisionOutcome(
            action="propose_review_await_original",
            automated=False,
            insufficient_evidence=False,
            route_kind="deterministic_literal_match",
            reason="Cheaper Rival #1: exact literal loaner serial passed; loaner test never verifies customer unit.",
            checks={"literal_serial_match": "loaner"},
        )

    # 4. Linguistic model judgment path (non-literal device reference resolution)
    ver_j = judgments["customer_unit_verified"]
    ref_j = judgments["tested_device_ref"]
    rem_j = judgments["requested_remedy"]

    p_no, p_yes = float(ver_j["probs"][0]), float(ver_j["probs"][1])
    min_ver_conf = float(thresholds.get("min_verification_confidence", 0.75))

    # Candidate-omission check when upstream menu lacks 'other' or model flags 'other'
    if ref_j["top_id"] == "other":
        return DecisionOutcome(
            action="propose_review_omitted_candidate",
            automated=False,
            insufficient_evidence=True,
            route_kind="model_linguistic_judgment",
            reason="Model judged passing test refers to a third device ('other'); routed to review.",
            checks={"tested_device_ref": "other", "p_verified": round(p_yes, 4)},
        )

    # Loaner passing test NEVER satisfies customer-unit verification
    if ref_j["top_id"] == "loaner" and ref_j["confidence"] >= min_ver_conf:
        return DecisionOutcome(
            action="propose_review_await_original",
            automated=False,
            insufficient_evidence=False,
            route_kind="model_linguistic_judgment",
            reason=(
                f"Model judged passing test refers to loaner (conf={ref_j['confidence']:.2f}); "
                "proposed awaiting original customer-unit verification."
            ),
            checks={"tested_device_ref": "loaner", "requested_remedy": rem_j["top_id"], "p_verified": round(p_yes, 4)},
        )

    # Unresolved / insufficient evidence path
    if ref_j["top_id"] == "unresolved" or max(p_no, p_yes) < min_ver_conf:
        return DecisionOutcome(
            action="propose_review_unresolved",
            automated=False,
            insufficient_evidence=True,
            route_kind="model_linguistic_judgment",
            reason=(
                f"Insufficient identifying evidence (tested_device_ref={ref_j['top_id']}, "
                f"p_verified={p_yes:.2f} < {min_ver_conf:.2f}); routed to review."
            ),
            checks={"tested_device_ref": ref_j["top_id"], "p_verified": round(p_yes, 4)},
        )

    # 5. Bayes-optimal expected-cost selection over [No=0, Yes=1] for proposed routing
    cost_matrix = {
        "propose_verification_present": [45.0, 1.0],
        "propose_review_await_original": [4.0, 8.0],
        "propose_review_unresolved": [5.0, 5.0],
    }
    choice = select_min_expected_cost_action(
        [p_no, p_yes], cost_matrix, escalation_action="propose_review_unresolved"
    )
    action = choice["action"]
    automated = action == "propose_verification_present"
    return DecisionOutcome(
        action=action,
        automated=automated,
        insufficient_evidence=False,
        route_kind="model_linguistic_judgment",
        reason=(
            f"Proposed route '{action}' via Bayes expected cost ({choice['chosen_expected_cost']:.2f}; "
            f"remedy={rem_j['top_id']}, tested_ref={ref_j['top_id']}, p_verified={p_yes:.2f})."
        ),
        expected_costs=choice["expected_costs"],
        checks={
            "warranty_active": warranty_active,
            "requested_remedy": rem_j["top_id"],
            "tested_device_ref": ref_j["top_id"],
            "p_verified": round(p_yes, 4),
        },
    )
