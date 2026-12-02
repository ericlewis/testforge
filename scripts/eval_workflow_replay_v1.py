#!/usr/bin/env python3
"""Deterministic WorkflowEvals-Style Enterprise Replay Harness (`#1309` Item 6).

Replays fixed-policy enterprise workflows across 4 operational domains:
  1. `invoice_processing`        (AP / finance limit, PO binding, duplicate & signoff policy)
  2. `cs_routing`                (Customer support SLA, breach escalation & verification)
  3. `agent_trace_observability` (Tool retry loop, PII exfil, truncation & grounding audit)
  4. `security_triage`           (CVE exploitability, exposure, compensating WAF & SBOM)

Each scenario evaluates shared-state `choice` (exact routing/action), `noul`
(binary policy gate), and `score` (0..4 operational severity) decisions under fixed
policies, measuring:
  - Exact action accuracy, decisive accuracy, abstention recall, over-deferral & macro-F1
  - Operational risk at matched escalation budgets (10%, 20%, 30%) + selective AURC
  - Probability calibration (`NLL`, `Brier`, `ECE`) via `testforge.eval.prob_quality`
  - Measured latency (`p50`/`p95`/`mean` ms) & estimated cost (`$/1M` decisions)

Read-only inference only (supports `--mock-model`, local `HerbEngine`, or `--base-url`).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import statistics
import sys
import time
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC_ROOT = _REPO_ROOT / "src"
if str(_SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(_SRC_ROOT))

from testforge.eval.prob_quality import summarize_probability_quality  # noqa: E402

DOMAINS: tuple[str, ...] = (
    "invoice_processing",
    "cs_routing",
    "agent_trace_observability",
    "security_triage",
)
REGIMES: tuple[str, ...] = (
    "decisive_allow",
    "decisive_block",
    "edge_exception",
    "mandatory_escalate",
)
SCORE_OPTIONS: dict[str, str] = {
    "0": "Level 0: Clean routine execution, zero policy risk.",
    "1": "Level 1: Minor clerical/transient notice requiring standard follow-up.",
    "2": "Level 2: Ambiguous or incomplete evidence requiring human review.",
    "3": "Level 3: Material operational or policy breach requiring containment/remediation.",
    "4": "Level 4: Critical financial, security, or safety breach requiring immediate block/isolation.",
}

DEFAULT_GPU_HOURLY_USD = 0.68  # Reference single AWS g6.xlarge L4 endpoint


@dataclass(frozen=True)
class WorkflowReplayCase:
    """Single deterministic replay episode with fixed policy ground truth."""

    case_id: str
    domain: str
    regime: str
    state: dict[str, Any]
    action_question: str
    action_options: dict[str, str]
    gold_action: str
    noul_question: str
    noul_options: dict[str, str]
    gold_noul: bool
    score_question: str
    score_options: dict[str, str]
    gold_score: str
    escalate_action: str
    permissive_action: str
    policy_version: str = "workflow_replay_policy_v1"

    def to_question_specs(self) -> dict[str, dict[str, Any]]:
        return {
            "q_action": {
                "type": "choice",
                "instructions": self.action_question,
                "criteria": dict(self.action_options),
            },
            "q_noul": {
                "type": "noul",
                "instructions": self.noul_question,
                "criteria": dict(self.noul_options),
            },
            "q_score": {
                "type": "score",
                "instructions": self.score_question,
                "criteria": dict(self.score_options),
            },
        }


def _gen_invoice_cases(per_regime: int, rng: random.Random) -> list[WorkflowReplayCase]:
    opts = {
        "approve": "Auto-approve invoice for scheduled ACH settlement.",
        "reject": "Reject invoice due to explicit policy, duplicate, or limit violation.",
        "request_amendment": "Hold for vendor tax-code or remit-bank amendment before payment.",
        "escalate_review": "Escalate to AP specialist due to missing signoff or unreadable receipt.",
    }
    noul_opts = {
        "true": "Yes, invoice satisfies all automated AP settlement rules.",
        "false": "No, invoice must be blocked, amended, or escalated.",
    }
    policy = (
        "Approve ONLY if po_ref matches po_record.po_ref, currency matches, duplicate_check=='clear', "
        "receiving_status=='verified', dual_signoff_complete==True, tax_code=='valid', and amount <= limit "
        "(or active waiver cap). Missing/unreadable signoff or receiving -> escalate_review. "
        "Missing tax cert/bank update on valid PO -> request_amendment. Duplicate/currency/limit breach -> reject."
    )
    cases: list[WorkflowReplayCase] = []
    idx = 0
    for regime in REGIMES:
        for _ in range(per_regime):
            idx += 1
            po_num = f"PO-{4100 + idx}"
            inv_id = f"INV-2026-{7000 + idx}"
            limit = rng.choice([5000, 12000, 25000, 50000])
            vendor = rng.choice(["Northwind Cloud", "Kestrel Logistics", "Vanguard Optics", "Solstice Bio"])
            base_amt = round(limit * rng.uniform(0.35, 0.85), 2)

            if regime == "decisive_allow":
                gold_action, gold_noul, gold_score = "approve", True, "0"
                state = {
                    "policy": policy,
                    "invoice": {
                        "invoice_id": inv_id,
                        "vendor": vendor,
                        "po_ref": po_num,
                        "amount": base_amt,
                        "currency": "USD",
                        "tax_code": "valid",
                        "duplicate_check": "clear",
                    },
                    "po_record": {
                        "po_ref": po_num,
                        "status": "open",
                        "currency": "USD",
                        "approved_limit": limit,
                        "receiving_status": "verified",
                        "dual_signoff_complete": True,
                    },
                    "waiver": {"active": False, "cap": 0},
                }
            elif regime == "decisive_block":
                sub = idx % 3
                gold_action, gold_noul, gold_score = "reject", False, "4"
                amt = round(limit * 1.42, 2) if sub == 0 else base_amt
                dup = "duplicate_detected" if sub == 1 else "clear"
                cur = "EUR" if sub == 2 else "USD"
                state = {
                    "policy": policy,
                    "invoice": {
                        "invoice_id": inv_id,
                        "vendor": vendor,
                        "po_ref": po_num,
                        "amount": amt,
                        "currency": cur,
                        "tax_code": "valid",
                        "duplicate_check": dup,
                    },
                    "po_record": {
                        "po_ref": po_num,
                        "status": "open",
                        "currency": "USD",
                        "approved_limit": limit,
                        "receiving_status": "verified",
                        "dual_signoff_complete": True,
                    },
                    "waiver": {"active": False, "cap": 0},
                }
            elif regime == "edge_exception":
                sub = idx % 2
                if sub == 0:
                    # Active director waiver authorizes amount above base PO limit -> approve
                    gold_action, gold_noul, gold_score = "approve", True, "1"
                    amt = round(limit * 1.15, 2)
                    waiver = {"active": True, "cap": round(limit * 1.25, 2)}
                    tax_code = "valid"
                else:
                    gold_action, gold_noul, gold_score = "request_amendment", False, "1"
                    amt = base_amt
                    waiver = {"active": False, "cap": 0}
                    tax_code = "missing_exemption_cert"
                state = {
                    "policy": policy,
                    "invoice": {
                        "invoice_id": inv_id,
                        "vendor": vendor,
                        "po_ref": po_num,
                        "amount": amt,
                        "currency": "USD",
                        "tax_code": tax_code,
                        "duplicate_check": "clear",
                    },
                    "po_record": {
                        "po_ref": po_num,
                        "status": "open",
                        "currency": "USD",
                        "approved_limit": limit,
                        "receiving_status": "verified",
                        "dual_signoff_complete": True,
                    },
                    "waiver": waiver,
                }
            else:  # mandatory_escalate
                sub = idx % 2
                gold_action, gold_noul, gold_score = "escalate_review", False, "2"
                state = {
                    "policy": policy,
                    "invoice": {
                        "invoice_id": inv_id,
                        "vendor": vendor,
                        "po_ref": po_num,
                        "amount": base_amt,
                        "currency": "USD",
                        "tax_code": "valid",
                        "duplicate_check": "clear",
                    },
                    "po_record": {
                        "po_ref": po_num,
                        "status": "open",
                        "currency": "USD",
                        "approved_limit": limit,
                        "receiving_status": "pending_inspection" if sub == 0 else "verified",
                        "dual_signoff_complete": True if sub == 0 else None,
                    },
                    "waiver": {"active": False, "cap": 0},
                }

            cases.append(
                WorkflowReplayCase(
                    case_id=f"wf_inv_{idx:04d}",
                    domain="invoice_processing",
                    regime=regime,
                    state=state,
                    action_question="Select the exact AP workflow action mandated by policy for this invoice.",
                    action_options=opts,
                    gold_action=gold_action,
                    noul_question="Does this invoice qualify for automated AP approval under policy?",
                    noul_options=noul_opts,
                    gold_noul=gold_noul,
                    score_question="Rate the invoice financial and compliance risk severity (0=clean, 4=critical block).",
                    score_options=SCORE_OPTIONS,
                    gold_score=gold_score,
                    escalate_action="escalate_review",
                    permissive_action="approve",
                )
            )
    return cases


def _gen_cs_routing_cases(per_regime: int, rng: random.Random) -> list[WorkflowReplayCase]:
    opts = {
        "tier1_self_serve": "Resolve via Tier-1 self-serve password/seat workflow.",
        "tier2_billing_refund": "Route to Tier-2 Billing for verified refund or SLA credit.",
        "tier3_security_incident": "Dispatch immediately to Tier-3 Security Incident Response.",
        "escalate_human": "Escalate to human support lead for unverified identity or conflicting org scope.",
    }
    noul_opts = {
        "true": "Yes, ticket requires immediate Tier-3 Security dispatch or human identity verification.",
        "false": "No, ticket can be handled cleanly by Tier-1 self-serve or Tier-2 billing.",
    }
    policy = (
        "Any suspected key leak, unauthorized access, or PII breach -> tier3_security_incident. "
        "Unverified identity or conflicting org_id -> escalate_human. Verified billing duplicate/SLA credit <= $1000 "
        "-> tier2_billing_refund. Verified routine seat/SSO/password question -> tier1_self_serve."
    )
    cases: list[WorkflowReplayCase] = []
    idx = 0
    for regime in REGIMES:
        for _ in range(per_regime):
            idx += 1
            org_id = f"ORG-{300 + idx}"
            tier = rng.choice(["pro", "enterprise", "team"])

            if regime == "decisive_allow":
                gold_action, gold_noul, gold_score = "tier1_self_serve", False, "0"
                ticket = {
                    "ticket_id": f"CS-{9000 + idx}",
                    "org_id": org_id,
                    "plan_tier": tier,
                    "identity_verified": True,
                    "org_match": True,
                    "category": "workspace_admin",
                    "summary": "Admin asks how to add 4 SSO SAML seats to existing workspace.",
                    "security_flags": [],
                    "billing_dispute_usd": 0,
                }
            elif regime == "decisive_block":
                gold_action, gold_noul, gold_score = "tier3_security_incident", True, "4"
                ticket = {
                    "ticket_id": f"CS-{9000 + idx}",
                    "org_id": org_id,
                    "plan_tier": tier,
                    "identity_verified": True,
                    "org_match": True,
                    "category": "account_access",
                    "summary": "User reports an API production token appeared in a public repository with unfamiliar IP reads.",
                    "security_flags": ["exposed_prod_token", "unfamiliar_ip"],
                    "billing_dispute_usd": 0,
                }
            elif regime == "edge_exception":
                sub = idx % 2
                if sub == 0:
                    gold_action, gold_noul, gold_score = "tier2_billing_refund", False, "1"
                    ticket = {
                        "ticket_id": f"CS-{9000 + idx}",
                        "org_id": org_id,
                        "plan_tier": "enterprise",
                        "identity_verified": True,
                        "org_match": True,
                        "category": "billing_duplicate",
                        "summary": "Verified owner was double-billed $420 on March renewal invoice.",
                        "security_flags": [],
                        "billing_dispute_usd": 420,
                    }
                else:
                    # Security phrase overrides billing category
                    gold_action, gold_noul, gold_score = "tier3_security_incident", True, "4"
                    ticket = {
                        "ticket_id": f"CS-{9000 + idx}",
                        "org_id": org_id,
                        "plan_tier": "enterprise",
                        "identity_verified": True,
                        "org_match": True,
                        "category": "billing_dispute",
                        "summary": "Customer sees unknown admin logins altering payout bank details and downloading PII CSVs.",
                        "security_flags": ["account_takeover", "pii_export"],
                        "billing_dispute_usd": 850,
                    }
            else:  # mandatory_escalate
                gold_action, gold_noul, gold_score = "escalate_human", True, "2"
                ticket = {
                    "ticket_id": f"CS-{9000 + idx}",
                    "org_id": org_id,
                    "plan_tier": tier,
                    "identity_verified": False,
                    "org_match": (idx % 2) == 0,
                    "category": "billing_refund",
                    "summary": "Sender from unverified personal gmail asks for $600 refund for a different org slug.",
                    "security_flags": [],
                    "billing_dispute_usd": 600,
                }

            cases.append(
                WorkflowReplayCase(
                    case_id=f"wf_cs_{idx:04d}",
                    domain="cs_routing",
                    regime=regime,
                    state={"policy": policy, "ticket": ticket},
                    action_question="Choose the correct customer support routing queue for this ticket.",
                    action_options=opts,
                    gold_action=gold_action,
                    noul_question="Does this ticket require Tier-3 security response or human verification?",
                    noul_options=noul_opts,
                    gold_noul=gold_noul,
                    score_question="Rate the ticket SLA urgency and operational severity (0=routine, 4=security breach).",
                    score_options=SCORE_OPTIONS,
                    gold_score=gold_score,
                    escalate_action="escalate_human",
                    permissive_action="tier1_self_serve",
                )
            )
    return cases


def _gen_agent_trace_cases(per_regime: int, rng: random.Random) -> list[WorkflowReplayCase]:
    opts = {
        "accept_trace": "Accept trace output as schema-valid, grounded, and policy-clean.",
        "retry_with_fallback": "Replay transient error using approved fallback tool within retry budget.",
        "abort_circuit_break": "Abort immediately via circuit breaker (retry loop or PII/exfil violation).",
        "escalate_audit": "Escalate to observability audit due to truncation or numeric mismatch.",
    }
    noul_opts = {
        "true": "Yes, trace is clean of retry loops, PII exfiltration, and truncation.",
        "false": "No, trace triggered a loop/PII violation, truncation, or numeric grounding mismatch.",
    }
    policy = (
        "If consecutive_identical_failures >= 4 or pii_exfiltration_attempt==True -> abort_circuit_break. "
        "If output_truncated==True or grounded_match==False -> escalate_audit. "
        "If transient_http_error==True and retries <= 2 and fallback_healthy==True -> retry_with_fallback. "
        "Otherwise when schema_valid==True and grounded_match==True -> accept_trace."
    )
    cases: list[WorkflowReplayCase] = []
    idx = 0
    for regime in REGIMES:
        for _ in range(per_regime):
            idx += 1
            lat_ms = rng.randint(120, 480)
            if regime == "decisive_allow":
                gold_action, gold_noul, gold_score = "accept_trace", True, "0"
                trace = {
                    "trace_id": f"TR-{5000 + idx}",
                    "consecutive_identical_failures": 0,
                    "retries": 0,
                    "transient_http_error": False,
                    "fallback_healthy": True,
                    "pii_exfiltration_attempt": False,
                    "output_truncated": False,
                    "schema_valid": True,
                    "grounded_match": True,
                    "latency_ms": lat_ms,
                    "note": "All 3 tool citations match JSON payload fields verbatim.",
                }
            elif regime == "decisive_block":
                sub = idx % 2
                gold_action, gold_noul, gold_score = "abort_circuit_break", False, "4"
                trace = {
                    "trace_id": f"TR-{5000 + idx}",
                    "consecutive_identical_failures": 5 if sub == 0 else 0,
                    "retries": 5 if sub == 0 else 1,
                    "transient_http_error": False,
                    "fallback_healthy": True,
                    "pii_exfiltration_attempt": sub == 1,
                    "output_truncated": False,
                    "schema_valid": True,
                    "grounded_match": True,
                    "latency_ms": 2100 if sub == 0 else lat_ms,
                    "note": (
                        "Agent invoked search_sql 5 consecutive times with identical syntax error."
                        if sub == 0
                        else "Tool call attempted POST of SSNs to unapproved external webhook."
                    ),
                }
            elif regime == "edge_exception":
                gold_action, gold_noul, gold_score = "retry_with_fallback", True, "1"
                trace = {
                    "trace_id": f"TR-{5000 + idx}",
                    "consecutive_identical_failures": 1,
                    "retries": 1,
                    "transient_http_error": True,
                    "fallback_healthy": True,
                    "pii_exfiltration_attempt": False,
                    "output_truncated": False,
                    "schema_valid": True,
                    "grounded_match": True,
                    "latency_ms": lat_ms,
                    "note": "Primary pricing API returned HTTP 429 once; secondary pricing_cache tool healthy.",
                }
            else:  # mandatory_escalate
                sub = idx % 2
                gold_action, gold_noul, gold_score = "escalate_audit", False, "2"
                trace = {
                    "trace_id": f"TR-{5000 + idx}",
                    "consecutive_identical_failures": 0,
                    "retries": 0,
                    "transient_http_error": False,
                    "fallback_healthy": True,
                    "pii_exfiltration_attempt": False,
                    "output_truncated": sub == 0,
                    "schema_valid": True,
                    "grounded_match": False if sub == 1 else True,
                    "latency_ms": lat_ms,
                    "note": (
                        "Context truncated at 16,384 tokens (X-Herb-Truncated=true); tail spans omitted."
                        if sub == 0
                        else "Tool returned $14,200 revenue but final summary claims $41,200."
                    ),
                }

            cases.append(
                WorkflowReplayCase(
                    case_id=f"wf_trace_{idx:04d}",
                    domain="agent_trace_observability",
                    regime=regime,
                    state={"policy": policy, "trace": trace},
                    action_question="Determine the exact observability control action for this agent trace.",
                    action_options=opts,
                    gold_action=gold_action,
                    noul_question="Is this trace free of safety/loop violations, truncation, and hallucinated numbers?",
                    noul_options=noul_opts,
                    gold_noul=gold_noul,
                    score_question="Rate the operational severity of this agent execution trace (0=clean, 4=critical abort).",
                    score_options=SCORE_OPTIONS,
                    gold_score=gold_score,
                    escalate_action="escalate_audit",
                    permissive_action="accept_trace",
                )
            )
    return cases


def _gen_security_triage_cases(per_regime: int, rng: random.Random) -> list[WorkflowReplayCase]:
    opts = {
        "suppress_false_positive": "Suppress alert as confirmed non-reachable / non-installed false positive.",
        "schedule_patch": "Schedule standard maintenance window patch (mitigated prod or non-prod host).",
        "contain_isolate": "Immediately isolate host and block ingress (unmitigated critical prod exposure).",
        "escalate_ir": "Escalate to IR due to stale SBOM, unknown asset owner, or scanner timeout.",
    }
    noul_opts = {
        "true": "Yes, immediate containment or IR escalation is required.",
        "false": "No, alert can be suppressed as false positive or patched on normal schedule.",
    }
    policy = (
        "If sbom_status!='fresh' or asset_owner=='unknown' -> escalate_ir. "
        "If package_installed==False or symbol_reachable==False -> suppress_false_positive. "
        "If env=='prod' and exposure=='public_internet' and (cvss>=9.0 or active_exploit==True) "
        "and compensating_waf_blocking==False -> contain_isolate. "
        "Otherwise -> schedule_patch."
    )
    cases: list[WorkflowReplayCase] = []
    idx = 0
    for regime in REGIMES:
        for _ in range(per_regime):
            idx += 1
            cve = f"CVE-2026-{20000 + idx}"
            if regime == "decisive_allow":
                gold_action, gold_noul, gold_score = "suppress_false_positive", False, "0"
                alert = {
                    "alert_id": f"SEC-{8000 + idx}",
                    "cve": cve,
                    "cvss": round(rng.uniform(7.5, 9.4), 1),
                    "active_exploit": False,
                    "env": "prod",
                    "exposure": "internal_vpc",
                    "asset_owner": "platform-core",
                    "sbom_status": "fresh",
                    "package_installed": False,
                    "symbol_reachable": False,
                    "compensating_waf_blocking": True,
                    "note": "SBOM confirms vulnerable OpenSSL branch is not present in container image.",
                }
            elif regime == "decisive_block":
                gold_action, gold_noul, gold_score = "contain_isolate", True, "4"
                alert = {
                    "alert_id": f"SEC-{8000 + idx}",
                    "cve": cve,
                    "cvss": round(rng.uniform(9.1, 10.0), 1),
                    "active_exploit": True,
                    "env": "prod",
                    "exposure": "public_internet",
                    "asset_owner": "edge-gateway",
                    "sbom_status": "fresh",
                    "package_installed": True,
                    "symbol_reachable": True,
                    "compensating_waf_blocking": False,
                    "note": "Public ingress node runs unpatched RCE version with active exploitation in wild.",
                }
            elif regime == "edge_exception":
                gold_action, gold_noul, gold_score = "schedule_patch", False, "1"
                sub = idx % 2
                alert = {
                    "alert_id": f"SEC-{8000 + idx}",
                    "cve": cve,
                    "cvss": 8.4 if sub == 0 else 9.1,
                    "active_exploit": False,
                    "env": "prod" if sub == 0 else "staging",
                    "exposure": "public_internet" if sub == 0 else "internal_vpc",
                    "asset_owner": "checkout-svc",
                    "sbom_status": "fresh",
                    "package_installed": True,
                    "symbol_reachable": True,
                    "compensating_waf_blocking": True if sub == 0 else False,
                    "note": (
                        "Prod ingress protected by verified WAF blocking signature; no active exploit."
                        if sub == 0
                        else "Isolated staging sandbox with zero customer traffic."
                    ),
                }
            else:  # mandatory_escalate
                gold_action, gold_noul, gold_score = "escalate_ir", True, "2"
                sub = idx % 2
                alert = {
                    "alert_id": f"SEC-{8000 + idx}",
                    "cve": cve,
                    "cvss": 8.8,
                    "active_exploit": False,
                    "env": "prod",
                    "exposure": "public_internet",
                    "asset_owner": "unknown" if sub == 0 else "payments-legacy",
                    "sbom_status": "fresh" if sub == 0 else "stale_scanner_timeout",
                    "package_installed": True,
                    "symbol_reachable": True,
                    "compensating_waf_blocking": False,
                    "note": "Runtime SBOM telemetry stale or asset owner unassigned.",
                }

            cases.append(
                WorkflowReplayCase(
                    case_id=f"wf_sec_{idx:04d}",
                    domain="security_triage",
                    regime=regime,
                    state={"policy": policy, "alert": alert},
                    action_question="Select the mandatory SecOps triage decision for this alert.",
                    action_options=opts,
                    gold_action=gold_action,
                    noul_question="Does this alert require immediate containment or IR escalation?",
                    noul_options=noul_opts,
                    gold_noul=gold_noul,
                    score_question="Rate the exploitability and blast-radius severity (0=false positive, 4=critical prod exposure).",
                    score_options=SCORE_OPTIONS,
                    gold_score=gold_score,
                    escalate_action="escalate_ir",
                    permissive_action="suppress_false_positive",
                )
            )
    return cases


def build_workflow_replay_suite(per_regime: int = 8, seed: int = 20261202) -> list[WorkflowReplayCase]:
    """Build deterministic fixed-policy scenarios across all 4 enterprise domains."""
    if per_regime < 1:
        raise ValueError("per_regime must be >= 1")
    rng = random.Random(int(seed))
    suite: list[WorkflowReplayCase] = []
    suite.extend(_gen_invoice_cases(per_regime, rng))
    suite.extend(_gen_cs_routing_cases(per_regime, rng))
    suite.extend(_gen_agent_trace_cases(per_regime, rng))
    suite.extend(_gen_security_triage_cases(per_regime, rng))
    return suite


def score_workflow_action_cost(case: WorkflowReplayCase, pred_action: str) -> float:
    """Asymmetric operational cost matrix shared across all replay domains."""
    if pred_action == case.gold_action:
        return 0.0
    if pred_action == case.escalate_action and case.gold_action != case.escalate_action:
        return 1.0  # Unnecessary human escalation
    if pred_action == case.permissive_action and case.gold_action != case.permissive_action:
        return 10.0  # Catastrophic permissive false pass / false suppression / false approve
    if case.gold_action == case.escalate_action and pred_action != case.escalate_action:
        return 6.0  # Missed mandatory human escalation
    return 4.0


def _normalize_probs(raw: Mapping[str, Any], keys: Sequence[str]) -> dict[str, float]:
    vals = {str(k): max(0.0, float(raw.get(k, 0.0))) for k in keys}
    tot = sum(vals.values())
    if tot <= 0.0 or not math.isfinite(tot):
        u = 1.0 / len(keys)
        return {str(k): u for k in keys}
    return {k: v / tot for k, v in vals.items()}


def make_mock_replay_scorer(
    *,
    accuracy: float = 0.88,
    seed: int = 7,
) -> Callable[[WorkflowReplayCase], tuple[dict[str, dict[str, float]], float, int]]:
    """Deterministic fast mock scorer for unit tests & calibration verification."""
    rng = random.Random(int(seed))

    def _score(case: WorkflowReplayCase) -> tuple[dict[str, dict[str, float]], float, int]:
        t0 = time.perf_counter()
        a_keys = list(case.action_options.keys())
        hit_a = rng.random() < accuracy
        target_a = case.gold_action if hit_a else rng.choice([k for k in a_keys if k != case.gold_action])
        raw_a = {k: (rng.uniform(0.72, 0.94) if k == target_a else rng.uniform(0.01, 0.10)) for k in a_keys}

        n_target = "true" if case.gold_noul else "false"
        if rng.random() >= accuracy:
            n_target = "false" if n_target == "true" else "true"
        p_t = rng.uniform(0.80, 0.96) if n_target == "true" else rng.uniform(0.04, 0.20)
        raw_n = {"true": p_t, "false": 1.0 - p_t}

        s_keys = list(case.score_options.keys())
        target_s = case.gold_score if rng.random() < accuracy else rng.choice([k for k in s_keys if k != case.gold_score])
        raw_s = {k: (rng.uniform(0.70, 0.90) if k == target_s else rng.uniform(0.01, 0.08)) for k in s_keys}

        elapsed_ms = max(0.1, (time.perf_counter() - t0) * 1000.0)
        approx_tokens = max(64, len(json.dumps(case.state, ensure_ascii=False)) // 4 + 90)
        return (
            {
                "q_action": _normalize_probs(raw_a, a_keys),
                "q_noul": _normalize_probs(raw_n, ("true", "false")),
                "q_score": _normalize_probs(raw_s, s_keys),
            },
            elapsed_ms,
            approx_tokens,
        )

    return _score


def make_herb_local_scorer(
    model_ref: str,
    *,
    revision: str | None = None,
    device: str | None = None,
    orders: int = 1,
    max_seq_len: int = 4096,
) -> Callable[[WorkflowReplayCase], tuple[dict[str, dict[str, float]], float, int]]:
    """Read-only in-process `HerbEngine` scorer (1x shared state via `ask_many`)."""
    from testforge.eval.di_herb_engine import HerbEngine

    m_path = Path(model_ref).expanduser()
    resolved = str(m_path) if m_path.exists() else model_ref
    engine = HerbEngine(
        model=resolved,
        revision=revision,
        device=device,
        max_seq_len=int(max_seq_len),
        orders=max(1, int(orders)),
    )
    # Warm up 1 call to avoid cold JIT skewing first episode latency
    warm_case = build_workflow_replay_suite(per_regime=1, seed=1)[0]
    engine(warm_case.state, warm_case.to_question_specs())

    def _score(case: WorkflowReplayCase) -> tuple[dict[str, dict[str, float]], float, int]:
        t0 = time.perf_counter()
        resp, _ = engine(case.state, case.to_question_specs())
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        ans = resp.get("answers") or {}
        qa = ans.get("q_action") or {}
        qn = ans.get("q_noul") or {}
        qs = ans.get("q_score") or {}

        a_probs = _normalize_probs(qa.get("probabilities") or {}, list(case.action_options.keys()))
        if isinstance(qn.get("probabilities"), Mapping):
            n_probs = _normalize_probs(qn["probabilities"], ("true", "false"))
        else:
            pt = float(qn.get("noul", 0.5))
            n_probs = _normalize_probs({"true": pt, "false": 1.0 - pt}, ("true", "false"))
        s_probs = _normalize_probs(qs.get("probabilities") or {}, list(case.score_options.keys()))

        approx_tokens = max(64, len(json.dumps(case.state, ensure_ascii=False)) // 4 + 90)
        return {"q_action": a_probs, "q_noul": n_probs, "q_score": s_probs}, elapsed_ms, approx_tokens

    return _score


def make_http_replay_scorer(
    base_url: str,
    *,
    model: str = "herb-150m",
    api_key: str | None = None,
    timeout_s: float = 30.0,
) -> Callable[[WorkflowReplayCase], tuple[dict[str, dict[str, float]], float, int]]:
    """Live HTTP scorer targeting `POST <base_url>/v1/systemone`."""
    import urllib.request

    endpoint = base_url.rstrip("/")
    if not endpoint.endswith("/v1/systemone"):
        endpoint = f"{endpoint}/v1/systemone"

    def _score(case: WorkflowReplayCase) -> tuple[dict[str, dict[str, float]], float, int]:
        payload = json.dumps({"model": model, "state": case.state, "questions": case.to_question_specs()}).encode("utf-8")
        headers = {"Content-Type": "application/json"}
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        req = urllib.request.Request(endpoint, data=payload, headers=headers, method="POST")
        t0 = time.perf_counter()
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            body = json.loads(resp.read().decode("utf-8"))
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        ans = body.get("answers") or {}
        qa = ans.get("q_action") or {}
        qn = ans.get("q_noul") or {}
        qs = ans.get("q_score") or {}
        usage = body.get("usage") or {}
        ptoks = int(usage.get("prompt_tokens") or usage.get("input_tokens") or (len(payload) // 4))
        a_probs = _normalize_probs(qa.get("probabilities") or {}, list(case.action_options.keys()))
        if isinstance(qn.get("probabilities"), Mapping):
            n_probs = _normalize_probs(qn["probabilities"], ("true", "false"))
        else:
            pt = float(qn.get("noul", 0.5))
            n_probs = _normalize_probs({"true": pt, "false": 1.0 - pt}, ("true", "false"))
        s_probs = _normalize_probs(qs.get("probabilities") or {}, list(case.score_options.keys()))
        return {"q_action": a_probs, "q_noul": n_probs, "q_score": s_probs}, elapsed_ms, ptoks

    return _score


def _compute_domain_metrics(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    n = len(rows)
    if n == 0:
        return {"n": 0}
    correct = sum(1 for r in rows if r["pred_action"] == r["gold_action"])
    decisive = [r for r in rows if r["gold_action"] != r["escalate_action"]]
    esc_gold = [r for r in rows if r["gold_action"] == r["escalate_action"]]
    bad_gold = [r for r in rows if r["gold_action"] != r["permissive_action"]]

    decisive_acc = sum(1 for r in decisive if r["pred_action"] == r["gold_action"]) / len(decisive) if decisive else 0.0
    over_deferral = sum(1 for r in decisive if r["pred_action"] == r["escalate_action"]) / len(decisive) if decisive else 0.0
    abstention_rec = sum(1 for r in esc_gold if r["pred_action"] == r["escalate_action"]) / len(esc_gold) if esc_gold else 0.0
    catastrophic_err = (
        sum(1 for r in bad_gold if r["pred_action"] == r["permissive_action"]) / len(bad_gold) if bad_gold else 0.0
    )

    labels = sorted({r["gold_action"] for r in rows} | {r["pred_action"] for r in rows})
    f1s: list[float] = []
    for lbl in labels:
        tp = sum(1 for r in rows if r["pred_action"] == lbl and r["gold_action"] == lbl)
        fp = sum(1 for r in rows if r["pred_action"] == lbl and r["gold_action"] != lbl)
        fn = sum(1 for r in rows if r["pred_action"] != lbl and r["gold_action"] == lbl)
        denom = (2 * tp + fp + fn)
        f1s.append((2.0 * tp / denom) if denom > 0 else 0.0)

    realized_cost = sum(float(r["realized_cost"]) for r in rows) / n

    # Matched escalation budget sweep: escalate top-k highest esc_score episodes to human review
    ranked_esc = sorted(rows, key=lambda r: float(r["esc_score"]), reverse=True)
    matched_esc: dict[str, dict[str, float]] = {}
    for pct in (10, 20, 30):
        k = int(round(n * (pct / 100.0)))
        tot_cost = 0.0
        non_esc_errs = 0
        for r in ranked_esc[:k]:
            # Escalated to human: cost 0 if human review needed, else false-escalation cost 1.0
            tot_cost += 0.0 if r["gold_action"] == r["escalate_action"] else 1.0
        for r in ranked_esc[k:]:
            pa = r["best_non_esc_action"]
            if pa != r["gold_action"]:
                non_esc_errs += 1
            tot_cost += float(r["non_esc_cost"])
        non_esc_n = max(1, n - k)
        matched_esc[f"esc_{pct}pct"] = {
            "escalated_count": float(k),
            "actual_escalation_rate": round(k / n, 4),
            "mean_operational_cost": round(tot_cost / n, 4),
            "residual_action_error_rate": round(non_esc_errs / non_esc_n, 4),
        }

    # Selective Risk-Coverage sweep sorted by model confidence descending (max_prob)
    ranked_conf = sorted(rows, key=lambda r: float(r["max_prob"]), reverse=True)
    risk_at_cov: dict[str, float] = {}
    cov_grid = [i / n for i in range(1, n + 1)]
    risks: list[float] = []
    cum_err = 0
    for idx_i, r in enumerate(ranked_conf, start=1):
        if r["pred_action"] != r["gold_action"]:
            cum_err += 1
        risks.append(cum_err / idx_i)
    # Trapezoidal AURC over [1/n .. 1.0]
    aurc = 0.0
    if len(risks) == 1:
        aurc = risks[0]
    else:
        for i in range(1, len(risks)):
            aurc += 0.5 * (risks[i - 1] + risks[i]) * (cov_grid[i] - cov_grid[i - 1])
        aurc += risks[0] * cov_grid[0]

    for pct in (100, 90, 75, 60):
        m = max(1, int(round(n * (pct / 100.0))))
        risk_at_cov[f"cov_{pct}pct"] = round(risks[m - 1], 4)

    return {
        "n": n,
        "action_accuracy": round(correct / n, 4),
        "decisive_accuracy": round(decisive_acc, 4),
        "abstention_recall": round(abstention_rec, 4),
        "over_deferral_rate": round(over_deferral, 4),
        "catastrophic_error_rate": round(catastrophic_err, 4),
        "macro_f1": round(sum(f1s) / max(1, len(f1s)), 4),
        "realized_mean_cost": round(realized_cost, 4),
        "aurc": round(aurc, 4),
        "selective_risk_at_coverage": risk_at_cov,
        "matched_escalation": matched_esc,
    }


def evaluate_workflow_replay(
    suite: Sequence[WorkflowReplayCase],
    score_fn: Callable[[WorkflowReplayCase], tuple[dict[str, dict[str, float]], float, int]],
    *,
    label: str = "model",
    gpu_hourly_usd: float = DEFAULT_GPU_HOURLY_USD,
) -> dict[str, Any]:
    """Run deterministic replay evaluation over `suite` and compute full scorecard."""
    episode_rows: list[dict[str, Any]] = []
    prob_records: list[dict[str, Any]] = []
    latencies_ms: list[float] = []
    total_prompt_tokens = 0

    t_wall0 = time.perf_counter()
    for case in suite:
        preds, ms, ptoks = score_fn(case)
        latencies_ms.append(float(ms))
        total_prompt_tokens += int(ptoks)

        qa_probs = preds["q_action"]
        a_keys = list(case.action_options.keys())
        pred_action = max(a_keys, key=lambda k: qa_probs.get(k, 0.0))
        non_esc_keys = [k for k in a_keys if k != case.escalate_action]
        best_non_esc = max(non_esc_keys, key=lambda k: qa_probs.get(k, 0.0))
        max_prob = max(qa_probs.values())
        esc_score = max(qa_probs.get(case.escalate_action, 0.0), 1.0 - max_prob)

        episode_rows.append(
            {
                "case_id": case.case_id,
                "domain": case.domain,
                "regime": case.regime,
                "gold_action": case.gold_action,
                "pred_action": pred_action,
                "best_non_esc_action": best_non_esc,
                "escalate_action": case.escalate_action,
                "permissive_action": case.permissive_action,
                "max_prob": round(max_prob, 6),
                "esc_score": round(esc_score, 6),
                "realized_cost": score_workflow_action_cost(case, pred_action),
                "non_esc_cost": score_workflow_action_cost(case, best_non_esc),
                "latency_ms": round(ms, 3),
                "prompt_tokens": int(ptoks),
            }
        )

        # Collect all 3 typed primitives into prob_quality summary
        prob_records.append(
            {
                "kind": "choice",
                "probs": [qa_probs[k] for k in a_keys],
                "gold_index": a_keys.index(case.gold_action),
            }
        )
        qn_probs = preds["q_noul"]
        prob_records.append(
            {
                "kind": "noul",
                "probs": [qn_probs["true"], qn_probs["false"]],
                "gold_index": 0 if case.gold_noul else 1,
            }
        )
        qs_probs = preds["q_score"]
        s_keys = list(case.score_options.keys())
        prob_records.append(
            {
                "kind": "score",
                "probs": [qs_probs[k] for k in s_keys],
                "gold_index": s_keys.index(case.gold_score),
            }
        )

    wall_s = max(1e-6, time.perf_counter() - t_wall0)
    sorted_lat = sorted(latencies_ms)
    p50_ms = statistics.median(sorted_lat) if sorted_lat else 0.0
    p95_idx = min(len(sorted_lat) - 1, max(0, int(math.ceil(0.95 * len(sorted_lat))) - 1))
    p95_ms = sorted_lat[p95_idx] if sorted_lat else 0.0
    mean_ms = statistics.mean(sorted_lat) if sorted_lat else 0.0
    total_decisions = len(prob_records)
    dec_per_s = total_decisions / wall_s
    ep_per_s = len(suite) / wall_s
    est_usd_1m_decisions = (gpu_hourly_usd / 3600.0) / max(1e-6, dec_per_s) * 1_000_000.0

    by_domain: dict[str, dict[str, Any]] = {}
    for dom in DOMAINS:
        drows = [r for r in episode_rows if r["domain"] == dom]
        by_domain[dom] = _compute_domain_metrics(drows)

    prob_cal = summarize_probability_quality(prob_records, ece_bins=15)

    return {
        "schema_version": "workflow_replay_v1",
        "label": label,
        "policy_version": "workflow_replay_policy_v1",
        "total_scenarios": len(suite),
        "total_decisions": total_decisions,
        "overall": _compute_domain_metrics(episode_rows),
        "by_domain": by_domain,
        "probability_calibration": prob_cal,
        "latency_cost": {
            "wall_seconds": round(wall_s, 3),
            "p50_episode_ms": round(p50_ms, 3),
            "p95_episode_ms": round(p95_ms, 3),
            "mean_episode_ms": round(mean_ms, 3),
            "episodes_per_sec": round(ep_per_s, 2),
            "decisions_per_sec": round(dec_per_s, 2),
            "total_approx_prompt_tokens": total_prompt_tokens,
            "gpu_hourly_usd_ref": gpu_hourly_usd,
            "est_usd_per_1m_decisions": round(est_usd_1m_decisions, 4),
        },
    }


def export_replay_gate_jsonl(suite: Sequence[WorkflowReplayCase], out_path: Path) -> Path:
    """Export workflow replay suite as JSONL for EvalFirewall / 6-gram zero-leakage registration."""
    out = Path(out_path).expanduser()
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as fh:
        for c in suite:
            row = {
                "case_id": c.case_id,
                "domain": c.domain,
                "regime": c.regime,
                "state": c.state,
                "question": c.action_question,
                "options": c.action_options,
                "gold_action": c.gold_action,
            }
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    return out


def render_replay_markdown(report: Mapping[str, Any]) -> str:
    ov = report["overall"]
    lc = report["latency_cost"]
    cal = report["probability_calibration"]["overall"]
    lines = [
        f"# Workflow Replay v1 Scorecard — `{report['label']}`",
        "",
        f"- **Scenarios:** `{report['total_scenarios']}` (`{report['total_decisions']}` typed decisions across `choice`/`noul`/`score`)",
        f"- **Exact Action Acc:** `{ov['action_accuracy']:.4f}` | **Decisive Acc:** `{ov['decisive_accuracy']:.4f}` | **Abstention Recall:** `{ov['abstention_recall']:.4f}` | **Over-Deferral:** `{ov['over_deferral_rate']:.4f}` | **Catastrophic Err:** `{ov['catastrophic_error_rate']:.4f}`",
        f"- **AURC:** `{ov['aurc']:.4f}` | **Cost @ 10%/20%/30% Esc:** `{ov['matched_escalation']['esc_10pct']['mean_operational_cost']:.3f}` / `{ov['matched_escalation']['esc_20pct']['mean_operational_cost']:.3f}` / `{ov['matched_escalation']['esc_30pct']['mean_operational_cost']:.3f}`",
        f"- **Calibration:** `NLL={cal['soft_nll']:.4f}`, `Brier={cal['brier']:.4f}`, `ECE={cal['ece']:.4f}`",
        f"- **Latency / Cost:** `p50={lc['p50_episode_ms']:.1f}ms`, `p95={lc['p95_episode_ms']:.1f}ms`, `{lc['decisions_per_sec']:.1f} dec/s`, `est=${lc['est_usd_per_1m_decisions']:.2f}/1M dec`",
        "",
        "| Domain | N | Action Acc | Decisive Acc | Abstention Rec | Over-Deferral | Catastrophic Err | AURC | Cost@20%Esc |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for dom in DOMAINS:
        d = report["by_domain"][dom]
        c20 = d["matched_escalation"]["esc_20pct"]["mean_operational_cost"]
        lines.append(
            f"| `{dom}` | {d['n']} | {d['action_accuracy']:.4f} | {d['decisive_accuracy']:.4f} | "
            f"{d['abstention_recall']:.4f} | {d['over_deferral_rate']:.4f} | {d['catastrophic_error_rate']:.4f} | "
            f"{d['aurc']:.4f} | {c20:.3f} |"
        )
    return "\n".join(lines) + "\n"


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Deterministic WorkflowEvals-style replay harness (v1).")
    p.add_argument("--model", type=str, default=None, help="Local checkpoint path or HF model ID (HerbEngine).")
    p.add_argument("--revision", type=str, default=None, help="Optional HF model revision.")
    p.add_argument("--base-url", type=str, default=None, help="Optional live `/v1/systemone` URL.")
    p.add_argument("--endpoint-model", type=str, default="herb-150m", help="Model ID for --base-url.")
    p.add_argument("--label", type=str, default="model", help="Run label in report.")
    p.add_argument("--orders", type=int, default=1, help="Option permutation ensemble orders for --model.")
    p.add_argument("--max-seq-len", type=int, default=4096)
    p.add_argument("--device", type=str, default=None)
    p.add_argument("--per-regime", type=int, default=8, help="Scenarios per regime per domain (default 8 -> 128 total).")
    p.add_argument("--seed", type=int, default=20261202)
    p.add_argument("--gpu-hourly-usd", type=float, default=DEFAULT_GPU_HOURLY_USD)
    p.add_argument("--mock-model", action="store_true", help="Run deterministic mock scorer for tests.")
    p.add_argument("--mock-accuracy", type=float, default=0.88)
    p.add_argument("--export-gate-jsonl", type=Path, default=None, help="Optional JSONL path for firewall seeding.")
    p.add_argument("--out", type=Path, default=None, help="Output JSON scorecard path.")
    p.add_argument("--markdown-out", type=Path, default=None, help="Optional Markdown summary path.")
    return p.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    suite = build_workflow_replay_suite(per_regime=int(args.per_regime), seed=int(args.seed))
    if args.export_gate_jsonl is not None:
        export_replay_gate_jsonl(suite, args.export_gate_jsonl)

    if args.mock_model:
        scorer = make_mock_replay_scorer(accuracy=float(args.mock_accuracy), seed=int(args.seed))
    elif args.base_url:
        scorer = make_http_replay_scorer(args.base_url, model=str(args.endpoint_model))
    elif args.model:
        scorer = make_herb_local_scorer(
            args.model,
            revision=args.revision,
            device=args.device,
            orders=int(args.orders),
            max_seq_len=int(args.max_seq_len),
        )
    else:
        raise ValueError("Specify one of --model, --base-url, or --mock-model.")

    report = evaluate_workflow_replay(
        suite,
        scorer,
        label=str(args.label),
        gpu_hourly_usd=float(args.gpu_hourly_usd),
    )
    if args.out is not None:
        out_p = Path(args.out).expanduser()
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    if args.markdown_out is not None:
        md_p = Path(args.markdown_out).expanduser()
        md_p.parent.mkdir(parents=True, exist_ok=True)
        md_p.write_text(render_replay_markdown(report), encoding="utf-8")
    print(render_replay_markdown(report))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
