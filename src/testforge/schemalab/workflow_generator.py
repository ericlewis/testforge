"""Small offline workflow generator with labels computed from displayed facts."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from typing import Any

from testforge.core.types import DecisionQuestion, OptionSpec, PrimitiveKind, WorkflowRecord, compute_schema_fingerprint


@dataclass(frozen=True)
class Domain:
    id: str
    subject: str
    document: str
    attachment: str
    reference_prefix: str


DOMAINS = (
    Domain("repair", "repair ticket", "bench technician's release note", "bench photo", "UNIT"),
    Domain("accounts_payable", "invoice", "accounts payable approval memo", "receiving receipt", "PO"),
    Domain("facilities", "maintenance work order", "facilities dispatch instruction", "site plan", "SITE"),
)

MECHANISMS = {
    "entity_binding": (
        "The approval must refer to the requested reference. A different reference blocks the request.",
        "Does the approval name the same reference as the {subject}?",
    ),
    "latest_revision": (
        "Use the decision on the highest numbered revision. An unreadable latest decision leaves the status open.",
        "What approval status does the latest revision establish for this {subject}?",
    ),
    "corroboration": (
        "Both reports must agree. Conflicting reports require review. An absent report leaves the status open.",
        "What approval status do the primary and secondary reports establish for this {subject}?",
    ),
    "approval_limit": (
        "The approved amount must cover the full request, including a request exactly at the limit.",
        "Does the approved limit cover the amount on this {subject}?",
    ),
    "prerequisites": (
        "An inspection and a sign-off are both required. Any explicitly failed prerequisite blocks the request.",
        "Have the inspection and sign-off requirements for this {subject} been met?",
    ),
    "waiver": (
        "A passing standard check or an active waiver satisfies the requirement. "
        "If the check fails, the waiver status is required.",
        "Does this {subject} satisfy the standard check or have an active waiver?",
    ),
}

RESULTS = {
    "supported": ("Supported", "The visible evidence satisfies the stated rule."),
    "blocked": ("Blocked", "The visible evidence establishes that the rule is not satisfied."),
    "conflict": ("Conflicting reports", "The two reports give opposite decisions."),
    "unresolved": ("Unresolved", "Evidence needed to apply the rule is missing."),
}
ACTIONS = {"supported": "proceed", "blocked": "hold", "conflict": "review", "unresolved": "review"}


def _boolean_result(value: bool | None) -> str:
    if value is None:
        return "unresolved"
    return "supported" if value else "blocked"


def evaluate_evidence(mechanism: str, evidence: Mapping[str, Any]) -> str:
    """Return the known status of the rule using only the evidence in the input."""
    if mechanism == "entity_binding":
        requested, approved = evidence.get("requested_ref"), evidence.get("approval_ref")
        return _boolean_result(requested == approved if requested is not None and approved is not None else None)
    if mechanism == "latest_revision":
        latest = max(evidence.get("revisions", ()), key=lambda row: row["revision"], default={})
        return _boolean_result(latest.get("approved"))
    if mechanism == "corroboration":
        primary, secondary = evidence.get("primary"), evidence.get("secondary")
        if primary is None or secondary is None:
            return "unresolved"
        return _boolean_result(primary) if primary == secondary else "conflict"
    if mechanism == "approval_limit":
        requested, limit = evidence.get("requested"), evidence.get("approved_limit")
        return _boolean_result(requested <= limit if requested is not None and limit is not None else None)
    if mechanism == "prerequisites":
        values = (evidence.get("inspection_complete"), evidence.get("signoff_complete"))
        if False in values:
            return "blocked"
        return _boolean_result(None if None in values else True)
    if mechanism == "waiver":
        values = (evidence.get("standard_check"), evidence.get("waiver_active"))
        if True in values:
            return "supported"
        return _boolean_result(None if None in values else False)
    raise ValueError(f"Unknown workflow mechanism {mechanism!r}")


def _evidence_edits(
    mechanism: str, favorable: bool, reference: str, other_reference: str, amount: int
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    """Build a base observation, a one-fact edit, and the same observation with that fact removed."""
    if mechanism == "latest_revision":
        old = {"revision": 1, "approved": not favorable}

        def with_current(current: dict[str, Any]) -> dict[str, Any]:
            # Keep the display order fixed within a family and vary it across families.
            return {"revisions": [old, current] if amount % 2 else [current, old]}

        return (
            with_current({"revision": 2, "approved": favorable}),
            with_current({"revision": 2, "approved": not favorable}),
            with_current({"revision": 2}),
        )
    if mechanism == "entity_binding":
        given = {"requested_ref": reference}
        field = "approval_ref"
        before, after = (reference, other_reference) if favorable else (other_reference, reference)
    elif mechanism == "corroboration":
        given = {"primary": favorable}
        field, before, after = "secondary", favorable, not favorable
    elif mechanism == "approval_limit":
        given = {"currency": "USD", "requested": amount}
        field = "approved_limit"
        before, after = (amount, amount - 1) if favorable else (amount - 1, amount)
    elif mechanism == "prerequisites":
        given = {"inspection_complete": True}
        field, before, after = "signoff_complete", favorable, not favorable
    elif mechanism == "waiver":
        given = {"standard_check": False}
        field, before, after = "waiver_active", favorable, not favorable
    else:
        raise ValueError(f"Unknown workflow mechanism {mechanism!r}")
    return {**given, field: before}, {**given, field: after}, given


def _question(
    qid: str, kind: PrimitiveKind, prompt: str, options: list[OptionSpec], gold: str
) -> DecisionQuestion:
    index = next(i for i, opt in enumerate(options) if opt.id == gold)
    targets = [0.0] * len(options)
    targets[index] = 1.0
    return DecisionQuestion(
        qid=qid, kind=kind, prompt=prompt, options=options, target_probs=targets, gold_index=index,
        metadata={"target_semantics": "audited_fact", "evidence_source": "deterministic_code"},
    )


def generate_workflows(*, seed: int = 3407, families_per_cell: int = 1) -> Iterator[WorkflowRecord]:
    """Yield four native records per family across the complete six-by-three grid."""
    if families_per_cell < 1:
        raise ValueError("families_per_cell must be positive")
    for domain_index, domain in enumerate(DOMAINS):
        for mechanism_index, (mechanism, (rule, prompt)) in enumerate(MECHANISMS.items()):
            workflow_id = f"{domain.id}/{mechanism}"
            for sample in range(families_per_cell):
                key = f"v1/{seed}/{workflow_id}/{sample}"
                digest = hashlib.sha256(key.encode()).hexdigest()[:20]
                family_id = f"workflow_{digest}"
                ref, other_ref = (f"{domain.reference_prefix}-{digest[:8]}-{n}" for n in (1, 2))
                favorable = (seed + domain_index + mechanism_index + sample) % 2 == 0
                amount = 100 + int(digest[8:12], 16) % 5000
                base, decisive, missing = _evidence_edits(mechanism, favorable, ref, other_ref, amount)
                attachment_present = int(digest[-1], 16) % 2 == 0
                common = {
                    "record_reference": ref,
                    "record_type": domain.subject,
                    "source_document": domain.document,
                    "rule": rule,
                    "attachments": [domain.attachment] if attachment_present else [],
                }
                cases = (
                    ("seed", base, "Received during the morning intake."),
                    ("decisive_edit", decisive, "Received during the morning intake."),
                    ("irrelevant_edit", base, "Received during the afternoon intake."),
                    ("missing_evidence", missing, "Received during the morning intake."),
                )
                for role, evidence, note in cases:
                    state = {**common, "evidence": evidence, "note": note}
                    result = evaluate_evidence(mechanism, state["evidence"])
                    option_ids = ("supported", "blocked", "conflict", "unresolved") if mechanism == "corroboration" else (
                        "supported", "blocked", "unresolved"
                    )
                    questions = [
                        _question(
                            "evidence_status", "choice",
                            prompt.format(subject=domain.subject),
                            [OptionSpec(opt, *RESULTS[opt]) for opt in option_ids], result,
                        ),
                        _question(
                            "attachment_present", "noul",
                            f"Does this {domain.subject} list a {domain.attachment} among its attachments?",
                            [OptionSpec("no", "No"), OptionSpec("yes", "Yes")],
                            "yes" if domain.attachment in state["attachments"] else "no",
                        ),
                    ]
                    yield WorkflowRecord(
                        record_id=f"{family_id}_{role}", family_id=family_id, workflow_id=workflow_id,
                        schema_fingerprint=compute_schema_fingerprint(questions),
                        state=json.dumps(state, ensure_ascii=False, sort_keys=True),
                        questions=questions, variant=role, source_artifact_id=family_id,
                        source_family="schemalab_workflow_generator", task=mechanism,
                        metadata={"domain": domain.id, "generator_version": 1, "seed": seed,
                                  "expected_action": ACTIONS[result]},
                    )
