"""Morphological-negation & interrogative `noul` counterfactual pack and sealed evaluator.

Targets the Herb-150M negated-interrogative polarity gap (e.g. "Is the invoice unpaid?"
vs "The invoice is unpaid.") with a strict 2x5 counterfactual polarity grid per entity
family and disjoint train vs. held-out transfer predicate lexicons.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import urllib.error
import urllib.request
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

COLS: tuple[str, ...] = ("id", "source_family", "source", "workflow", "state", "questions", "gold")

DEFAULT_NOUL_CRITERIA: dict[str, str] = {
    "true": "The proposition is true or the answer is yes.",
    "false": "The proposition is false or the answer is no.",
}
YES_NO_NOUL_CRITERIA: dict[str, str] = {
    "true": "Yes",
    "false": "No",
}

FRAME_ORDER: tuple[str, ...] = (
    "decl_pos",
    "decl_neg_morph",
    "interrog_pos",
    "interrog_neg_morph",
    "interrog_neg_analytic",
)

_ACTORS: tuple[str, ...] = (
    "Alice Chen",
    "Marcus Vance",
    "Priya Nair",
    "Jonas Weber",
    "Sofia Reyes",
    "David Okafor",
    "Elena Novak",
    "Kenji Sato",
)
_VENDORS: tuple[str, ...] = (
    "Northwind Freight",
    "Cobalt Cloud Ltd",
    "Helios Labs",
    "Redwood Precision",
    "Kestrel Logistics",
    "Boreal Bio",
)
_RAILS: tuple[str, ...] = ("ACH", "wire transfer", "corporate card", "SEPA", "FedNow")
_DATES: tuple[str, ...] = (
    "2026-10-14",
    "2026-10-29",
    "2026-11-04",
    "2026-11-12",
    "2026-11-19",
    "2026-11-26",
)
_REGIONS: tuple[str, ...] = ("us-east", "eu-west", "ap-south", "us-west")


@dataclass(frozen=True)
class NegationSpec:
    pair_id: str
    prefix_kind: str  # "un" | "in_im_il_ir" | "dis_non" | "lexical"
    domain: str
    subject_noun: str
    pos_adj: str
    neg_adj: str
    pos_prose: tuple[str, ...]
    neg_prose: tuple[str, ...]
    pos_json_fields: dict[str, Any]
    neg_json_fields: dict[str, Any]
    interrog_aux: str = "Is"


def _spec(
    pair_id: str,
    prefix_kind: str,
    domain: str,
    subject_noun: str,
    pos_adj: str,
    neg_adj: str,
    pos_prose: tuple[str, ...],
    neg_prose: tuple[str, ...],
    status_key: str,
    pos_val: Any,
    neg_val: Any,
    extra_pos: dict[str, Any] | None = None,
    extra_neg: dict[str, Any] | None = None,
    interrog_aux: str = "Is",
) -> NegationSpec:
    p_json = {status_key: pos_val, **(extra_pos or {})}
    n_json = {status_key: neg_val, **(extra_neg or {})}
    return NegationSpec(
        pair_id=pair_id,
        prefix_kind=prefix_kind,
        domain=domain,
        subject_noun=subject_noun,
        pos_adj=pos_adj,
        neg_adj=neg_adj,
        pos_prose=pos_prose,
        neg_prose=neg_prose,
        pos_json_fields=p_json,
        neg_json_fields=n_json,
        interrog_aux=interrog_aux,
    )


TRAIN_NEGATION_SPECS: tuple[NegationSpec, ...] = (
    # --- "un-" morphological negation (12 specs) ---
    _spec(
        "paid_unpaid",
        "un",
        "billing",
        "invoice",
        "paid",
        "unpaid",
        (
            "Invoice #{eid} (${amt}.00) from {vendor} was paid on {date} via {rail}.",
            "Payment of ${amt}.00 for invoice #{eid} settled in full on {date} ({rail}).",
        ),
        (
            "Invoice #{eid} (${amt}.00) from {vendor} remains unpaid as of {date}; balance due is ${amt}.00.",
            "No payment has been received for invoice #{eid} (${amt}.00) due {date}.",
        ),
        "payment_status",
        "paid",
        "unpaid",
        extra_pos={"paid_on": "{date}", "method": "{rail}", "balance_due_usd": 0},
        extra_neg={"paid_on": None, "balance_due_usd": "{amt}"},
    ),
    _spec(
        "verified_unverified",
        "un",
        "identity",
        "user",
        "verified",
        "unverified",
        (
            "User {actor} (account {eid}) passed KYC identity verification on {date}.",
            "Identity check for user {actor} ({eid}) completed and was verified on {date}.",
        ),
        (
            "User {actor} (account {eid}) has not completed identity verification; KYC status is pending.",
            "Account {eid} belonging to {actor} remains unverified as of {date}.",
        ),
        "kyc_verified",
        True,
        False,
        extra_pos={"verified_at": "{date}"},
        extra_neg={"verified_at": None},
    ),
    _spec(
        "resolved_unresolved",
        "un",
        "support",
        "ticket",
        "resolved",
        "unresolved",
        (
            "Support ticket #{eid} filed by {actor} was resolved and closed on {date}.",
            "Engineering resolved incident ticket #{eid} on {date}; root cause remediated.",
        ),
        (
            "Support ticket #{eid} filed by {actor} is still open and unresolved since {date}.",
            "Ticket #{eid} remains unresolved with an active escalation assigned to {actor}.",
        ),
        "ticket_state",
        "resolved",
        "unresolved",
        extra_pos={"closed_at": "{date}"},
        extra_neg={"closed_at": None},
    ),
    _spec(
        "approved_unapproved",
        "un",
        "procurement",
        "expense",
        "approved",
        "unapproved",
        (
            "Expense report #{eid} (${amt}.00) submitted by {actor} was approved by finance on {date}.",
            "Finance manager signed off and approved expense #{eid} (${amt}.00) on {date}.",
        ),
        (
            "Expense report #{eid} (${amt}.00) by {actor} has not been approved by finance yet.",
            "Expense #{eid} (${amt}.00) remains unapproved pending budget review.",
        ),
        "approval_status",
        "approved",
        "unapproved",
        extra_pos={"approved_by": "finance", "approved_on": "{date}"},
        extra_neg={"approved_by": None, "approved_on": None},
    ),
    _spec(
        "assigned_unassigned",
        "un",
        "operations",
        "case",
        "assigned",
        "unassigned",
        (
            "Case #{eid} in queue {region} was assigned to specialist {actor} on {date}.",
            "Owner {actor} picked up case #{eid}; assignment confirmed on {date}.",
        ),
        (
            "Case #{eid} in queue {region} has no owner and sits in the unassigned triage pool.",
            "No specialist is assigned to case #{eid} as of {date}.",
        ),
        "assignee",
        "{actor}",
        None,
        extra_pos={"queue_status": "assigned"},
        extra_neg={"queue_status": "unassigned"},
    ),
    _spec(
        "locked_unlocked",
        "un",
        "security",
        "vault",
        "locked",
        "unlocked",
        (
            "Storage vault {eid} in {region} was sealed and locked after shift change on {date}.",
            "Deadbolt and electronic latch on vault {eid} are currently engaged and locked.",
        ),
        (
            "Storage vault {eid} in {region} was left unlocked; latch sensor reports open access.",
            "Electronic lock on vault {eid} is disengaged and unlocked as of {date}.",
        ),
        "lock_state",
        "locked",
        "unlocked",
        extra_pos={"latch_engaged": True},
        extra_neg={"latch_engaged": False},
    ),
    _spec(
        "confirmed_unconfirmed",
        "un",
        "scheduling",
        "booking",
        "confirmed",
        "unconfirmed",
        (
            "Reservation booking #{eid} for {actor} was confirmed by the venue on {date}.",
            "Venue issued confirmation code for booking #{eid} on {date}.",
        ),
        (
            "Reservation booking #{eid} for {actor} has not been confirmed by the venue.",
            "Booking #{eid} remains unconfirmed and awaiting host response since {date}.",
        ),
        "booking_confirmed",
        True,
        False,
        extra_pos={"confirmed_on": "{date}"},
        extra_neg={"confirmed_on": None},
    ),
    _spec(
        "delivered_undelivered",
        "un",
        "logistics",
        "parcel",
        "delivered",
        "undelivered",
        (
            "Parcel #{eid} from {vendor} was delivered to {actor} on {date} with drop-off scan.",
            "Carrier completed delivery of parcel #{eid} at front desk on {date}.",
        ),
        (
            "Parcel #{eid} from {vendor} has not been delivered yet and remains undelivered in transit.",
            "Delivery attempt for parcel #{eid} failed on {date}; package is undelivered.",
        ),
        "delivery_status",
        "delivered",
        "undelivered",
        extra_pos={"delivered_on": "{date}"},
        extra_neg={"delivered_on": None},
    ),
    _spec(
        "settled_unsettled",
        "un",
        "treasury",
        "trade",
        "settled",
        "unsettled",
        (
            "Treasury trade #{eid} (${amt}.00) cleared and settled via {rail} on {date}.",
            "Settlement finality confirmed for trade #{eid} on {date}.",
        ),
        (
            "Treasury trade #{eid} (${amt}.00) is pending clearing and remains unsettled since {date}.",
            "Counterparty cash leg for trade #{eid} has not settled yet.",
        ),
        "settlement_state",
        "settled",
        "unsettled",
        extra_pos={"settled_at": "{date}"},
        extra_neg={"settled_at": None},
    ),
    _spec(
        "signed_unsigned",
        "un",
        "legal",
        "contract",
        "signed",
        "unsigned",
        (
            "Master contract #{eid} with {vendor} was countersigned by {actor} on {date}.",
            "Both parties signed contract #{eid} on {date}; executed PDF archived.",
        ),
        (
            "Master contract #{eid} with {vendor} is missing signatures and remains unsigned.",
            "Draft contract #{eid} sent to {actor} on {date} has not been signed yet.",
        ),
        "signature_status",
        "signed",
        "unsigned",
        extra_pos={"signed_by": "{actor}", "signed_on": "{date}"},
        extra_neg={"signed_by": None, "signed_on": None},
    ),
    _spec(
        "insured_uninsured",
        "un",
        "underwriting",
        "shipment",
        "insured",
        "uninsured",
        (
            "Freight shipment #{eid} (${amt}.00) carries an active cargo policy issued on {date}.",
            "All-risk transit insurance is bound for shipment #{eid} with {vendor}.",
        ),
        (
            "Freight shipment #{eid} (${amt}.00) has no cargo coverage and is shipping uninsured.",
            "No insurance policy is attached to shipment #{eid} as of {date}.",
        ),
        "cargo_insured",
        True,
        False,
        extra_pos={"policy_bound_on": "{date}"},
        extra_neg={"policy_bound_on": None},
    ),
    _spec(
        "shipped_unshipped",
        "un",
        "fulfillment",
        "order",
        "shipped",
        "unshipped",
        (
            "Order #{eid} from {vendor} shipped from warehouse {region} on {date}.",
            "Carrier picked up order #{eid}; tracking departed {region} on {date}.",
        ),
        (
            "Order #{eid} from {vendor} is still sitting in warehouse {region} and has not shipped.",
            "Fulfillment status for order #{eid} remains unshipped as of {date}.",
        ),
        "fulfillment_state",
        "shipped",
        "unshipped",
        extra_pos={"shipped_at": "{date}"},
        extra_neg={"shipped_at": None},
    ),
    # --- "in-/im-/il-/ir-" morphological negation (4 specs) ---
    _spec(
        "active_inactive",
        "in_im_il_ir",
        "subscriptions",
        "subscription",
        "active",
        "inactive",
        (
            "Subscription #{eid} for {actor} is active and renewing normally since {date}.",
            "Billing plan #{eid} is currently active in region {region}.",
        ),
        (
            "Subscription #{eid} for {actor} was canceled on {date} and is now inactive.",
            "Plan #{eid} has expired and remains inactive as of {date}.",
        ),
        "subscription_status",
        "active",
        "inactive",
        extra_pos={"enabled": True},
        extra_neg={"enabled": False},
    ),
    _spec(
        "valid_invalid",
        "in_im_il_ir",
        "auth",
        "token",
        "valid",
        "invalid",
        (
            "API token #{eid} passed HMAC signature verification and has valid expiry past {date}.",
            "Session token #{eid} for {actor} is valid and accepted in {region}.",
        ),
        (
            "API token #{eid} failed HMAC signature verification and is marked invalid.",
            "Session token #{eid} expired before {date} and is invalid.",
        ),
        "token_valid",
        True,
        False,
        extra_pos={"signature_ok": True},
        extra_neg={"signature_ok": False},
    ),
    _spec(
        "complete_incomplete",
        "in_im_il_ir",
        "onboarding",
        "application",
        "complete",
        "incomplete",
        (
            "Onboarding application #{eid} for {actor} contains all required exhibits and is complete.",
            "All mandatory sections of application #{eid} were submitted on {date}; package complete.",
        ),
        (
            "Onboarding application #{eid} for {actor} is missing tax forms and remains incomplete.",
            "Application #{eid} has 2 unanswered mandatory fields as of {date}; status incomplete.",
        ),
        "completeness",
        "complete",
        "incomplete",
        extra_pos={"missing_fields": 0},
        extra_neg={"missing_fields": 2},
    ),
    _spec(
        "eligible_ineligible",
        "in_im_il_ir",
        "benefits",
        "claim",
        "eligible",
        "ineligible",
        (
            "Warranty claim #{eid} (${amt}.00) meets all coverage rules and is eligible for payout.",
            "Claim #{eid} filed on {date} qualifies as eligible under standard policy.",
        ),
        (
            "Warranty claim #{eid} (${amt}.00) falls outside the coverage window and is ineligible.",
            "Policy audit flagged claim #{eid} as ineligible on {date}.",
        ),
        "eligibility",
        "eligible",
        "ineligible",
        extra_pos={"qualifies": True},
        extra_neg={"qualifies": False},
    ),
    # --- "dis-/non-" morphological negation (5 specs) ---
    _spec(
        "compliant_noncompliant",
        "dis_non",
        "governance",
        "vendor",
        "compliant",
        "noncompliant",
        (
            "Supplier {vendor} (ID {eid}) passed SOC2 controls on {date} and is fully compliant.",
            "Audit review on {date} certified {vendor} ({eid}) as policy compliant.",
        ),
        (
            "Supplier {vendor} (ID {eid}) failed mandatory encryption controls on {date} and is noncompliant.",
            "Compliance audit marked {vendor} ({eid}) noncompliant pending remediation.",
        ),
        "compliance_state",
        "compliant",
        "noncompliant",
        extra_pos={"audit_passed": True},
        extra_neg={"audit_passed": False},
    ),
    _spec(
        "authorized_unauthorized",
        "dis_non",
        "payments",
        "transfer",
        "authorized",
        "unauthorized",
        (
            "Wire transfer #{eid} (${amt}.00) via {rail} was explicitly authorized by {actor} on {date}.",
            "Multi-factor approval recorded for transfer #{eid}; transaction authorized.",
        ),
        (
            "Wire transfer #{eid} (${amt}.00) via {rail} had no approval on file and was flagged unauthorized.",
            "Security blocked transfer #{eid} on {date} as an unauthorized attempt.",
        ),
        "authorization",
        "authorized",
        "unauthorized",
        extra_pos={"approved_by": "{actor}"},
        extra_neg={"approved_by": None},
    ),
    _spec(
        "enabled_disabled",
        "dis_non",
        "feature_flags",
        "feature",
        "enabled",
        "disabled",
        (
            "Feature flag {eid} in cluster {region} was turned on and is enabled as of {date}.",
            "Runtime config confirms feature {eid} is enabled for all tenants.",
        ),
        (
            "Feature flag {eid} in cluster {region} was turned off and is disabled as of {date}.",
            "Kill switch set feature {eid} to disabled across all nodes.",
        ),
        "flag_state",
        "enabled",
        "disabled",
        extra_pos={"active": True},
        extra_neg={"active": False},
    ),
    _spec(
        "connected_disconnected",
        "dis_non",
        "telemetry",
        "sensor",
        "connected",
        "disconnected",
        (
            "Telemetry sensor {eid} in {region} maintains a live heartbeat and is connected.",
            "Gateway link for sensor {eid} came online on {date}; status connected.",
        ),
        (
            "Telemetry sensor {eid} in {region} lost network carrier on {date} and is disconnected.",
            "Heartbeat timeout for sensor {eid}; device is currently disconnected.",
        ),
        "link_status",
        "connected",
        "disconnected",
        extra_pos={"heartbeat_ok": True},
        extra_neg={"heartbeat_ok": False},
    ),
    _spec(
        "refundable_nonrefundable",
        "dis_non",
        "ticketing",
        "fare",
        "refundable",
        "nonrefundable",
        (
            "Ticket fare #{eid} (${amt}.00) includes flexible cancellation and is 100% refundable.",
            "Booking class for fare #{eid} purchased on {date} is refundable.",
        ),
        (
            "Ticket fare #{eid} (${amt}.00) is basic economy and strictly nonrefundable after {date}.",
            "Policy states fare #{eid} is nonrefundable except for taxes.",
        ),
        "refund_policy",
        "refundable",
        "nonrefundable",
        extra_pos={"allows_refund": True},
        extra_neg={"allows_refund": False},
    ),
    # --- lexical antonym pair (1 spec) ---
    _spec(
        "open_closed",
        "lexical",
        "facilities",
        "branch",
        "open",
        "closed",
        (
            "Service branch {eid} in {region} unlocked doors at 08:00 on {date} and is open for visitors.",
            "Front desk at branch {eid} confirmed operations are open today.",
        ),
        (
            "Service branch {eid} in {region} shut down for maintenance on {date} and is closed.",
            "Branch {eid} is closed to visitors until further notice.",
        ),
        "branch_status",
        "open",
        "closed",
        extra_pos={"accepting_visitors": True},
        extra_neg={"accepting_visitors": False},
    ),
)

EVAL_ANCHOR_NEGATION_SPECS: tuple[NegationSpec, ...] = (
    _spec(
        "anchor_paid_unpaid",
        "un",
        "billing",
        "invoice",
        "paid",
        "unpaid",
        (
            "Invoice #{eid} (${amt}.00) was paid on {date} via {rail}.",
            "Ledger marks invoice #{eid} (${amt}.00) paid in full via {rail} on {date}.",
        ),
        (
            "Invoice #{eid} (${amt}.00) is unpaid and past due since {date}.",
            "Ledger marks invoice #{eid} (${amt}.00) unpaid with ${amt}.00 balance outstanding.",
        ),
        "invoice_status",
        "paid",
        "unpaid",
        extra_pos={"amount_paid_usd": "{amt}", "method": "{rail}"},
        extra_neg={"amount_paid_usd": 0, "balance_due_usd": "{amt}"},
    ),
    _spec(
        "anchor_verified_unverified",
        "un",
        "identity",
        "user",
        "verified",
        "unverified",
        (
            "User {actor} (ID {eid}) passed KYC verification on {date}.",
            "Compliance verified user {actor} ({eid}) on {date}.",
        ),
        (
            "User {actor} (ID {eid}) has not passed KYC verification and remains unverified.",
            "Compliance lists user {actor} ({eid}) as unverified as of {date}.",
        ),
        "kyc_status",
        "verified",
        "unverified",
        extra_pos={"verified": True},
        extra_neg={"verified": False},
    ),
    _spec(
        "anchor_valid_invalid",
        "in_im_il_ir",
        "auth",
        "token",
        "valid",
        "invalid",
        (
            "Access token #{eid} in {region} verified cleanly and is valid until next month.",
            "Token #{eid} passed signature check on {date}; status valid.",
        ),
        (
            "Access token #{eid} in {region} was revoked on {date} and is invalid.",
            "Token #{eid} failed signature check on {date}; status invalid.",
        ),
        "token_state",
        "valid",
        "invalid",
        extra_pos={"valid": True},
        extra_neg={"valid": False},
    ),
    _spec(
        "anchor_authorized_unauthorized",
        "dis_non",
        "payments",
        "transfer",
        "authorized",
        "unauthorized",
        (
            "Transfer #{eid} (${amt}.00) via {rail} was authorized by {actor} on {date}.",
            "Risk review marked transfer #{eid} authorized after 2FA check.",
        ),
        (
            "Transfer #{eid} (${amt}.00) via {rail} was flagged unauthorized and blocked on {date}.",
            "No approval exists for transfer #{eid}; status unauthorized.",
        ),
        "transfer_auth",
        "authorized",
        "unauthorized",
        extra_pos={"authorized": True},
        extra_neg={"authorized": False},
    ),
)

EVAL_HELDOUT_NEGATION_SPECS: tuple[NegationSpec, ...] = (
    # Strictly disjoint predicates (never present in TRAIN_NEGATION_SPECS)
    _spec(
        "fulfilled_unfulfilled",
        "un",
        "commerce",
        "requisition",
        "fulfilled",
        "unfulfilled",
        (
            "Requisition #{eid} for {vendor} was completely fulfilled from {region} stock on {date}.",
            "Warehouse fulfilled all line items on requisition #{eid} on {date}.",
        ),
        (
            "Requisition #{eid} for {vendor} has zero items picked and remains unfulfilled since {date}.",
            "Backorder leaves requisition #{eid} unfulfilled as of {date}.",
        ),
        "fulfillment",
        "fulfilled",
        "unfulfilled",
        extra_pos={"fulfilled_on": "{date}"},
        extra_neg={"fulfilled_on": None},
    ),
    _spec(
        "documented_undocumented",
        "un",
        "compliance",
        "exception",
        "documented",
        "undocumented",
        (
            "Policy exception #{eid} submitted by {actor} has full written justification and is documented.",
            "Audit folder contains signed memo for exception #{eid} dated {date}; status documented.",
        ),
        (
            "Policy exception #{eid} linked to {actor} lacks any written record and is undocumented.",
            "No rationale or memo exists in audit logs for exception #{eid}; status undocumented.",
        ),
        "documentation_status",
        "documented",
        "undocumented",
        extra_pos={"memo_attached": True},
        extra_neg={"memo_attached": False},
    ),
    _spec(
        "enrolled_unenrolled",
        "un",
        "hr",
        "employee",
        "enrolled",
        "unenrolled",
        (
            "Employee {actor} ({eid}) completed benefits election on {date} and is enrolled.",
            "HR roster shows {actor} ({eid}) actively enrolled in the retirement plan.",
        ),
        (
            "Employee {actor} ({eid}) opted out on {date} and is currently unenrolled.",
            "HR roster shows {actor} ({eid}) unenrolled in the retirement plan.",
        ),
        "enrollment_status",
        "enrolled",
        "unenrolled",
        extra_pos={"enrolled": True},
        extra_neg={"enrolled": False},
    ),
    _spec(
        "encrypted_unencrypted",
        "un",
        "security",
        "archive",
        "encrypted",
        "unencrypted",
        (
            "Backup archive #{eid} in {region} uses AES-256 KMS wrapping and is encrypted at rest.",
            "Storage scan on {date} confirmed archive #{eid} is encrypted.",
        ),
        (
            "Backup archive #{eid} in {region} was written in plaintext and is unencrypted.",
            "Storage scan on {date} flagged archive #{eid} as unencrypted plaintext.",
        ),
        "encryption",
        "encrypted",
        "unencrypted",
        extra_pos={"cipher": "AES-256-GCM"},
        extra_neg={"cipher": None},
    ),
    _spec(
        "reconciled_unreconciled",
        "un",
        "accounting",
        "statement",
        "reconciled",
        "unreconciled",
        (
            "Bank statement #{eid} (${amt}.00) matched ledger entries and was reconciled on {date}.",
            "Controller marked statement #{eid} reconciled with zero variance.",
        ),
        (
            "Bank statement #{eid} (${amt}.00) has unmatched {rail} entries and remains unreconciled.",
            "Controller flagged statement #{eid} as unreconciled on {date}.",
        ),
        "reconciliation",
        "reconciled",
        "unreconciled",
        extra_pos={"variance_usd": 0},
        extra_neg={"variance_usd": "{amt}"},
    ),
    _spec(
        "audited_unaudited",
        "un",
        "finance",
        "ledger",
        "audited",
        "unaudited",
        (
            "Quarterly ledger #{eid} for {vendor} passed external CPA review on {date} and is audited.",
            "External audit sign-off recorded for ledger #{eid} on {date}.",
        ),
        (
            "Quarterly ledger #{eid} for {vendor} has not undergone CPA review and remains unaudited.",
            "No external audit sign-off exists for ledger #{eid} as of {date}.",
        ),
        "audit_status",
        "audited",
        "unaudited",
        extra_pos={"cpa_signed": True},
        extra_neg={"cpa_signed": False},
    ),
    _spec(
        "accurate_inaccurate",
        "in_im_il_ir",
        "data_quality",
        "report",
        "accurate",
        "inaccurate",
        (
            "Telemetry report #{eid} matched ground-truth meters within 0.01% on {date} and is accurate.",
            "QA verification confirmed figures in report #{eid} are accurate.",
        ),
        (
            "Telemetry report #{eid} contains a 10x scaling bug discovered on {date} and is inaccurate.",
            "QA verification rejected report #{eid} as factually inaccurate.",
        ),
        "accuracy_check",
        "accurate",
        "inaccurate",
        extra_pos={"verified_accurate": True},
        extra_neg={"verified_accurate": False},
    ),
    _spec(
        "consistent_inconsistent",
        "in_im_il_ir",
        "databases",
        "replica",
        "consistent",
        "inconsistent",
        (
            "Database replica #{eid} in {region} passed checksum comparison on {date} and is consistent.",
            "Primary and replica #{eid} share identical row hashes; state consistent.",
        ),
        (
            "Database replica #{eid} in {region} diverged from primary checksums on {date} and is inconsistent.",
            "Replication checksum mismatch detected on replica #{eid}; state inconsistent.",
        ),
        "consistency_state",
        "consistent",
        "inconsistent",
        extra_pos={"checksum_match": True},
        extra_neg={"checksum_match": False},
    ),
    _spec(
        "sufficient_insufficient",
        "in_im_il_ir",
        "treasury",
        "collateral",
        "sufficient",
        "insufficient",
        (
            "Posted collateral #{eid} (${amt}.00) exceeds margin minimum on {date} and is sufficient.",
            "Margin engine confirmed collateral #{eid} is sufficient for settlement.",
        ),
        (
            "Posted collateral #{eid} (${amt}.00) falls below margin minimum on {date} and is insufficient.",
            "Margin engine flagged collateral #{eid} as insufficient; top-up required.",
        ),
        "margin_coverage",
        "sufficient",
        "insufficient",
        extra_pos={"margin_met": True},
        extra_neg={"margin_met": False},
    ),
    _spec(
        "exempt_nonexempt",
        "dis_non",
        "tax",
        "purchase",
        "exempt",
        "nonexempt",
        (
            "Purchase #{eid} (${amt}.00) by {vendor} holds a valid resale certificate and is tax exempt.",
            "Tax engine classified purchase #{eid} as exempt on {date}.",
        ),
        (
            "Purchase #{eid} (${amt}.00) by {vendor} has no resale certificate and is nonexempt.",
            "Tax engine classified purchase #{eid} as taxable nonexempt on {date}.",
        ),
        "tax_status",
        "exempt",
        "nonexempt",
        extra_pos={"tax_exempt": True},
        extra_neg={"tax_exempt": False},
    ),
    _spec(
        "continued_discontinued",
        "dis_non",
        "catalog",
        "model",
        "continued",
        "discontinued",
        (
            "Hardware SKU {eid} from {vendor} remains in active production on {date} and is continued.",
            "Catalog notes SKU {eid} is actively manufactured and continued for 2027.",
        ),
        (
            "Hardware SKU {eid} from {vendor} reached end-of-life on {date} and is discontinued.",
            "Catalog notes SKU {eid} is retired and permanently discontinued.",
        ),
        "lifecycle",
        "continued",
        "discontinued",
        extra_pos={"in_production": True},
        extra_neg={"in_production": False},
    ),
    _spec(
        "granted_revoked",
        "lexical",
        "iam",
        "permission",
        "granted",
        "revoked",
        (
            "IAM permission #{eid} for {actor} in {region} was granted on {date} and remains in effect.",
            "Access control list shows permission #{eid} is granted to {actor}.",
        ),
        (
            "IAM permission #{eid} for {actor} in {region} was revoked on {date} and is no longer allowed.",
            "Access control list shows permission #{eid} was permanently revoked.",
        ),
        "permission_state",
        "granted",
        "revoked",
        extra_pos={"allowed": True},
        extra_neg={"allowed": False},
    ),
)


def _format_obj(obj: Any, ctx: Mapping[str, Any]) -> Any:
    if isinstance(obj, str):
        if obj == "{amt}":
            return int(ctx["amt"])
        return obj.format(**ctx)
    if isinstance(obj, dict):
        return {k: _format_obj(v, ctx) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_format_obj(v, ctx) for v in obj]
    return obj


def _build_question_text(spec: NegationSpec, frame: str) -> str:
    decl_aux = "was" if spec.interrog_aux == "Was" else "is"
    if frame == "decl_pos":
        return f"The {spec.subject_noun} {decl_aux} {spec.pos_adj}."
    if frame == "decl_neg_morph":
        return f"The {spec.subject_noun} {decl_aux} {spec.neg_adj}."
    if frame == "interrog_pos":
        return f"{spec.interrog_aux} the {spec.subject_noun} {spec.pos_adj}?"
    if frame == "interrog_neg_morph":
        return f"{spec.interrog_aux} the {spec.subject_noun} {spec.neg_adj}?"
    if frame == "interrog_neg_analytic":
        return f"{spec.interrog_aux} the {spec.subject_noun} not {spec.pos_adj}?"
    raise ValueError(f"Unknown frame {frame!r}")


def _frame_gold(state_polarity: str, frame: str) -> bool:
    is_pos_state = state_polarity == "pos"
    is_pos_frame = frame in ("decl_pos", "interrog_pos")
    return is_pos_state if is_pos_frame else (not is_pos_state)


def _make_noul_row(
    *,
    rid: str,
    source_family: str,
    source: str,
    workflow: str,
    state_obj: Any,
    question_text: str,
    criteria: Mapping[str, str],
    gold_bool: bool,
    family_id: str,
    spec: NegationSpec,
    state_polarity: str,
    state_format: str,
    frame: str,
    eval_split: str,
) -> dict[str, str]:
    st_str = state_obj if isinstance(state_obj, str) else json.dumps(state_obj, ensure_ascii=False)
    v = 1.0 if gold_bool else 0.0
    questions_obj = {
        "q": {
            "type": "noul",
            "instructions": question_text,
            "criteria": dict(criteria),
        }
    }
    gold_obj = {
        "q": {
            "type": "noul",
            "noul": v,
            "probabilities": {"false": 1.0 - v, "true": v},
        }
    }
    return {
        "id": rid,
        "source_family": source_family,
        "source": source,
        "workflow": workflow,
        "state": st_str,
        "questions": json.dumps(questions_obj, ensure_ascii=False),
        "gold": json.dumps(gold_obj, ensure_ascii=False),
        "family_id": family_id,
        "pair_id": spec.pair_id,
        "prefix_kind": spec.prefix_kind,
        "state_polarity": state_polarity,
        "state_format": state_format,
        "frame": frame,
        "eval_split": eval_split,
    }


def _generate_families_for_specs(
    specs: Sequence[NegationSpec],
    *,
    n_families_per_spec: int,
    seed: int,
    source_family: str,
    source: str,
    eval_split: str,
    include_yes_no_criteria: bool,
) -> list[dict[str, str]]:
    rng = random.Random(seed)
    rows: list[dict[str, str]] = []

    for spec_idx, spec in enumerate(specs):
        for fam_idx in range(n_families_per_spec):
            family_id = f"{eval_split}_{spec.pair_id}_f{fam_idx:04d}"
            state_format = "prose" if (fam_idx % 2 == 0) else "json"
            criteria = (
                YES_NO_NOUL_CRITERIA
                if (include_yes_no_criteria and (fam_idx % 4 == 3))
                else DEFAULT_NOUL_CRITERIA
            )
            ctx = {
                "eid": f"{100 + ((seed + spec_idx * 97 + fam_idx * 13) % 899)}",
                "amt": 120 + ((fam_idx * 45 + spec_idx * 30) % 750),
                "actor": _ACTORS[(fam_idx + spec_idx) % len(_ACTORS)],
                "vendor": _VENDORS[(fam_idx + spec_idx * 2) % len(_VENDORS)],
                "rail": _RAILS[(fam_idx + spec_idx) % len(_RAILS)],
                "date": _DATES[(fam_idx + spec_idx) % len(_DATES)],
                "region": _REGIONS[(fam_idx + spec_idx) % len(_REGIONS)],
            }

            pos_tpl = spec.pos_prose[fam_idx % len(spec.pos_prose)]
            neg_tpl = spec.neg_prose[fam_idx % len(spec.neg_prose)]
            if state_format == "prose":
                s_pos: Any = pos_tpl.format(**ctx)
                s_neg: Any = neg_tpl.format(**ctx)
            else:
                base_meta = {
                    "record_id": f"{spec.subject_noun}-{ctx['eid']}",
                    "domain": spec.domain,
                    "actor": ctx["actor"],
                    "vendor": ctx["vendor"],
                    "region": ctx["region"],
                    "updated_on": ctx["date"],
                }
                s_pos = {**base_meta, **_format_obj(spec.pos_json_fields, ctx)}
                s_neg = {**base_meta, **_format_obj(spec.neg_json_fields, ctx)}

            for state_polarity, state_obj in (("pos", s_pos), ("neg", s_neg)):
                for frame in FRAME_ORDER:
                    q_text = _build_question_text(spec, frame)
                    gold_bool = _frame_gold(state_polarity, frame)
                    rid = f"{family_id}_{state_polarity}_{frame}"
                    rows.append(
                        _make_noul_row(
                            rid=rid,
                            source_family=source_family,
                            source=source,
                            workflow=f"negation_noul_{spec.domain}",
                            state_obj=state_obj,
                            question_text=q_text,
                            criteria=criteria,
                            gold_bool=gold_bool,
                            family_id=family_id,
                            spec=spec,
                            state_polarity=state_polarity,
                            state_format=state_format,
                            frame=frame,
                            eval_split=eval_split,
                        )
                    )

    rng.shuffle(rows)
    return rows


def generate_negation_noul_train_pack(
    n_families_per_spec: int = 24,
    *,
    seed: int = 7101,
    include_yes_no_criteria: bool = True,
) -> list[dict[str, str]]:
    """Generates balanced 2x5 counterfactual `noul` rows over `TRAIN_NEGATION_SPECS`."""
    return _generate_families_for_specs(
        TRAIN_NEGATION_SPECS,
        n_families_per_spec=int(n_families_per_spec),
        seed=int(seed),
        source_family="negation_noul_counterfactual",
        source="negation_noul_train_v1",
        eval_split="train",
        include_yes_no_criteria=include_yes_no_criteria,
    )


def generate_negation_noul_eval_suite(
    n_families_per_spec: int = 3,
    *,
    seed: int = 7909,
) -> list[dict[str, str]]:
    """Generates sealed eval rows (`anchor` + strictly disjoint `heldout_transfer`) with canonical criteria."""
    anchor_rows = _generate_families_for_specs(
        EVAL_ANCHOR_NEGATION_SPECS,
        n_families_per_spec=int(n_families_per_spec),
        seed=int(seed),
        source_family="negation_noul_eval",
        source="negation_noul_eval_anchor_v1",
        eval_split="anchor",
        include_yes_no_criteria=False,
    )
    heldout_rows = _generate_families_for_specs(
        EVAL_HELDOUT_NEGATION_SPECS,
        n_families_per_spec=int(n_families_per_spec),
        seed=int(seed) + 101,
        source_family="negation_noul_eval",
        source="negation_noul_eval_heldout_v1",
        eval_split="heldout_transfer",
        include_yes_no_criteria=False,
    )
    return anchor_rows + heldout_rows


def _extract_probs(resp: Mapping[str, Any]) -> tuple[float, float]:
    probs = resp.get("probabilities")
    if isinstance(probs, Mapping) and "true" in probs and "false" in probs:
        pt = float(probs["true"])
        pf = float(probs["false"])
        tot = pt + pf
        if tot > 0:
            return pt / tot, pf / tot
    if "value" in resp:
        v = 1.0 if bool(resp["value"]) else 0.0
        return v, 1.0 - v
    raise ValueError(f"Unable to extract noul probabilities from response: {resp}")


def evaluate_negation_noul_suite(
    rows: Sequence[Mapping[str, Any]],
    predict_batch_fn: Callable[[list[dict[str, Any]]], list[dict[str, Any]]],
) -> dict[str, Any]:
    """Evaluates a model/endpoint on the sealed negation `noul` suite and reports consistency & breakdowns."""
    if not rows:
        raise ValueError("Evaluation rows must be non-empty.")

    requests: list[dict[str, Any]] = []
    parsed_meta: list[dict[str, Any]] = []
    for row in rows:
        qd = json.loads(row["questions"]) if isinstance(row["questions"], str) else row["questions"]
        gd = json.loads(row["gold"]) if isinstance(row["gold"], str) else row["gold"]
        q_spec = qd["q"]
        g_spec = gd["q"]
        gold_bool = float(g_spec["noul"]) >= 0.5
        requests.append(
            {
                "state": row["state"],
                "question": q_spec["instructions"],
                "kind": "noul",
                "options": q_spec.get("criteria", DEFAULT_NOUL_CRITERIA),
            }
        )
        parsed_meta.append(
            {
                "id": row["id"],
                "family_id": row["family_id"],
                "pair_id": row["pair_id"],
                "prefix_kind": row["prefix_kind"],
                "state_polarity": row["state_polarity"],
                "state_format": row["state_format"],
                "frame": row["frame"],
                "eval_split": row["eval_split"],
                "question": q_spec["instructions"],
                "state": row["state"],
                "gold_bool": gold_bool,
            }
        )

    responses = predict_batch_fn(requests)
    if len(responses) != len(rows):
        raise ValueError(f"Expected {len(rows)} responses, got {len(responses)}")

    records: list[dict[str, Any]] = []
    for meta, resp in zip(parsed_meta, responses):
        p_t, p_f = _extract_probs(resp)
        pred_bool = p_t >= p_f
        gold_bool = meta["gold_bool"]
        y = 1.0 if gold_bool else 0.0
        p_gold = p_t if gold_bool else p_f
        brier = (p_t - y) ** 2
        nll = -math.log(max(p_gold, 1e-12))
        records.append(
            {
                **meta,
                "p_true": p_t,
                "p_false": p_f,
                "p_gold": p_gold,
                "pred_bool": pred_bool,
                "correct": pred_bool == gold_bool,
                "brier": brier,
                "nll": nll,
            }
        )

    def _agg(items: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
        n = len(items)
        if n == 0:
            return {"count": 0, "accuracy": 0.0, "brier": 0.0, "nll": 0.0, "mean_p_gold": 0.0}
        return {
            "count": n,
            "accuracy": round(sum(1 for x in items if x["correct"]) / n, 6),
            "brier": round(sum(x["brier"] for x in items) / n, 6),
            "nll": round(sum(x["nll"] for x in items) / n, 6),
            "mean_p_gold": round(sum(x["p_gold"] for x in items) / n, 6),
        }

    by_split_raw: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_frame_raw: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_prefix_raw: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_pair_raw: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_family: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_fam_pol: dict[tuple[str, str], dict[str, dict[str, Any]]] = defaultdict(dict)
    by_fam_frame: dict[tuple[str, str], dict[str, dict[str, Any]]] = defaultdict(dict)

    for rec in records:
        by_split_raw[rec["eval_split"]].append(rec)
        by_frame_raw[rec["frame"]].append(rec)
        by_prefix_raw[rec["prefix_kind"]].append(rec)
        by_pair_raw[rec["pair_id"]].append(rec)
        by_family[rec["family_id"]].append(rec)
        by_fam_pol[(rec["family_id"], rec["state_polarity"])][rec["frame"]] = rec
        by_fam_frame[(rec["family_id"], rec["frame"])][rec["state_polarity"]] = rec

    # Pairwise declarative-negative vs interrogative-negative agreement
    cons_total = 0
    cons_agree = 0
    for fdict in by_fam_pol.values():
        if "decl_neg_morph" in fdict and "interrog_neg_morph" in fdict:
            cons_total += 1
            if fdict["decl_neg_morph"]["pred_bool"] == fdict["interrog_neg_morph"]["pred_bool"]:
                cons_agree += 1

    # State flip sensitivity: both S_pos and S_neg predicted accurately (and opposite)
    flip_total = 0
    flip_ok = 0
    for pdict in by_fam_frame.values():
        if "pos" in pdict and "neg" in pdict:
            flip_total += 1
            if pdict["pos"]["correct"] and pdict["neg"]["correct"]:
                flip_ok += 1

    fam_exact = sum(1 for items in by_family.values() if all(x["correct"] for x in items))

    by_prefix: dict[str, Any] = {}
    for pk, items in sorted(by_prefix_raw.items()):
        agg = _agg(items)
        inm = [x for x in items if x["frame"] == "interrog_neg_morph"]
        agg["interrog_neg_morph_accuracy"] = round(sum(1 for x in inm if x["correct"]) / max(1, len(inm)), 6)
        by_prefix[pk] = agg

    worst_pairs: list[dict[str, Any]] = []
    for pid, items in by_pair_raw.items():
        inm = [x for x in items if x["frame"] == "interrog_neg_morph"]
        dnm = [x for x in items if x["frame"] == "decl_neg_morph"]
        inm_acc = sum(1 for x in inm if x["correct"]) / max(1, len(inm))
        dnm_acc = sum(1 for x in dnm if x["correct"]) / max(1, len(dnm))
        overall_acc = sum(1 for x in items if x["correct"]) / len(items)
        failing = [
            {
                "id": x["id"],
                "frame": x["frame"],
                "state_polarity": x["state_polarity"],
                "question": x["question"],
                "state": x["state"],
                "gold_bool": x["gold_bool"],
                "pred_bool": x["pred_bool"],
                "p_true": round(x["p_true"], 4),
            }
            for x in items
            if not x["correct"]
        ]
        worst_pairs.append(
            {
                "pair_id": pid,
                "prefix_kind": items[0]["prefix_kind"],
                "eval_split": items[0]["eval_split"],
                "count": len(items),
                "overall_accuracy": round(overall_acc, 6),
                "interrog_neg_morph_accuracy": round(inm_acc, 6),
                "decl_neg_morph_accuracy": round(dnm_acc, 6),
                "failing_examples": failing[:3],
            }
        )
    worst_pairs.sort(key=lambda d: (d["interrog_neg_morph_accuracy"], d["overall_accuracy"], d["pair_id"]))

    overall = _agg(records)
    return {
        "total_rows": len(records),
        "total_families": len(by_family),
        "overall_accuracy": overall["accuracy"],
        "overall_brier": overall["brier"],
        "overall_nll": overall["nll"],
        "by_split": {k: _agg(v) for k, v in sorted(by_split_raw.items())},
        "by_frame": {f: _agg(by_frame_raw[f]) for f in FRAME_ORDER if f in by_frame_raw},
        "by_prefix": by_prefix,
        "decl_vs_interrog_neg_consistency": round(cons_agree / max(1, cons_total), 6),
        "state_flip_sensitivity": round(flip_ok / max(1, flip_total), 6),
        "family_exact_match": round(fam_exact / max(1, len(by_family)), 6),
        "worst_pairs": worst_pairs,
    }


def make_http_endpoint_scorer(
    endpoint_url: str,
    *,
    batch_size: int = 16,
    timeout_s: int = 180,
) -> Callable[[list[dict[str, Any]]], list[dict[str, Any]]]:
    """Builds a `predict_batch_fn` calling a deployed HF Endpoint (`POST /` with `requests`)."""
    url = endpoint_url.rstrip("/") + "/"
    bs = max(1, int(batch_size))

    def _predict(requests: list[dict[str, Any]]) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for idx in range(0, len(requests), bs):
            chunk = requests[idx : idx + bs]
            body = json.dumps({"requests": chunk}).encode("utf-8")
            req = urllib.request.Request(
                url,
                data=body,
                method="POST",
                headers={
                    "Content-Type": "application/json",
                    "X-Scale-Up-Timeout": "300",
                    "User-Agent": "testforge-negation-eval",
                },
            )
            try:
                with urllib.request.urlopen(req, timeout=timeout_s) as resp:
                    parsed = json.loads(resp.read().decode("utf-8"))
            except urllib.error.HTTPError as err:
                detail = err.read().decode("utf-8", errors="replace")
                raise RuntimeError(f"Endpoint HTTP {err.code} on chunk {idx}: {detail}") from err
            if not isinstance(parsed, list) or len(parsed) != len(chunk):
                raise RuntimeError(f"Unexpected endpoint batch response len={len(parsed) if isinstance(parsed, list) else type(parsed)}")
            out.extend(parsed)
        return out

    return _predict


def write_pack_jsonl(rows: Sequence[Mapping[str, Any]], path: str | Path) -> Path:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(dict(row), ensure_ascii=False) + "\n")
    return out


def read_pack_jsonl(path: str | Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with Path(path).open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def write_pack_parquet(rows: Sequence[Mapping[str, Any]], path: str | Path) -> Path | None:
    try:
        import pyarrow as pa
        import pyarrow.parquet as pq
    except ImportError:
        return None
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    table = pa.Table.from_pylist([dict(r) for r in rows])
    pq.write_table(table, str(out))
    return out


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build & evaluate morphological-negation noul packs.")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_build = sub.add_parser("build", help="Generate train and sealed eval packs.")
    p_build.add_argument("--out-dir", default="data_packs/negation_noul_v1")
    p_build.add_argument("--train-families-per-spec", type=int, default=24)
    p_build.add_argument("--eval-families-per-spec", type=int, default=3)
    p_build.add_argument("--seed", type=int, default=7101)
    p_build.add_argument("--eval-seed", type=int, default=7909)

    p_eval = sub.add_parser("eval-http", help="Evaluate live HTTP endpoint on sealed negation noul suite.")
    p_eval.add_argument("--url", required=True)
    p_eval.add_argument("--eval-jsonl", default="data_packs/negation_noul_v1/eval_sealed.jsonl")
    p_eval.add_argument("--batch-size", type=int, default=16)
    p_eval.add_argument("--timeout", type=int, default=180)
    p_eval.add_argument("--out-json", default=None)

    args = parser.parse_args(list(argv) if argv is not None else None)
    if args.cmd == "build":
        out_dir = Path(args.out_dir)
        train_rows = generate_negation_noul_train_pack(args.train_families_per_spec, seed=args.seed)
        eval_rows = generate_negation_noul_eval_suite(args.eval_families_per_spec, seed=args.eval_seed)
        train_jsonl = write_pack_jsonl(train_rows, out_dir / "train.jsonl")
        eval_jsonl = write_pack_jsonl(eval_rows, out_dir / "eval_sealed.jsonl")
        train_pq = write_pack_parquet(train_rows, out_dir / "train.parquet")
        eval_pq = write_pack_parquet(eval_rows, out_dir / "eval_sealed.parquet")
        summary = {
            "train_rows": len(train_rows),
            "train_specs": len(TRAIN_NEGATION_SPECS),
            "eval_rows": len(eval_rows),
            "eval_anchor_specs": len(EVAL_ANCHOR_NEGATION_SPECS),
            "eval_heldout_specs": len(EVAL_HELDOUT_NEGATION_SPECS),
            "files": [str(p) for p in (train_jsonl, eval_jsonl, train_pq, eval_pq) if p is not None],
        }
        print(json.dumps(summary, indent=2))
        return 0

    if args.cmd == "eval-http":
        rows = read_pack_jsonl(args.eval_jsonl)
        scorer = make_http_endpoint_scorer(args.url, batch_size=args.batch_size, timeout_s=args.timeout)
        report = evaluate_negation_noul_suite(rows, scorer)
        if args.out_json:
            out_p = Path(args.out_json)
            out_p.parent.mkdir(parents=True, exist_ok=True)
            out_p.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(json.dumps(report, indent=2))
        return 0

    return 1


__all__ = [
    "COLS",
    "DEFAULT_NOUL_CRITERIA",
    "EVAL_ANCHOR_NEGATION_SPECS",
    "EVAL_HELDOUT_NEGATION_SPECS",
    "FRAME_ORDER",
    "NegationSpec",
    "TRAIN_NEGATION_SPECS",
    "YES_NO_NOUL_CRITERIA",
    "evaluate_negation_noul_suite",
    "generate_negation_noul_eval_suite",
    "generate_negation_noul_train_pack",
    "make_http_endpoint_scorer",
    "read_pack_jsonl",
    "write_pack_jsonl",
    "write_pack_parquet",
]


if __name__ == "__main__":
    raise SystemExit(main())
