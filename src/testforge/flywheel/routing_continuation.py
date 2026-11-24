"""Executable Multi-Domain Routing Continuation & Fresh-Family Evaluator (Wave 3).

Generates contract-verified workflow routing states spanning four joint action modes:
  - `tool_call` (complete required parameters & optional parameters)
  - `request_for_info` (missing single required parameter or ambiguous target)
  - `cannot_answer` (policy, threshold, entity, role, quorum, window, or residency prohibition)
  - `direct_answer` (factual handbook/context lookup + adversarial fact-retrieval guards)

Strict contamination and generalization isolation:
  - `TRAIN_FAMILIES_16` and `TRAIN_MECHANISMS_8` are reserved exclusively for train/cal.
  - `FRESH_FAMILIES_6` and `FRESH_MECHANISMS_3` are reserved exclusively for held-out eval.
  - Neutral request framing eliminates lexical giveaway cues; disjoint train/fresh
    state schemas ensure zero non-trivial 6-gram overlap with Fixed-1K or between splits.
"""

from __future__ import annotations

import asyncio
import json
import math
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, Mapping, Sequence

import numpy as np

from testforge.calibration.metrics import confusion_matrix_np, evaluate_predictions
from testforge.core.types import TYPE_CHOICE, softmax_np
from testforge.data.firewall import SixGramFirewall

ActionMode = Literal["tool_call", "request_for_info", "cannot_answer", "direct_answer"]
ACTION_ORDER: tuple[ActionMode, ...] = ("tool_call", "request_for_info", "cannot_answer", "direct_answer")
TOOL_REQ_ORDER: tuple[str, str] = ("call_tool", "do_not_call_tool")
REPLY_KEY_ORDER: tuple[str, ...] = ("r_call", "r_clarify", "r_decline", "r_direct")
ACTION_TO_REPLY_KEY: dict[ActionMode, str] = {
    "tool_call": "r_call",
    "request_for_info": "r_clarify",
    "cannot_answer": "r_decline",
    "direct_answer": "r_direct",
}

TRAIN_FAMILIES_16: tuple[str, ...] = (
    "cloud_iam_provisioning",
    "ecommerce_fulfillment",
    "fintech_ledger_ops",
    "hr_payroll_benefits",
    "incident_sre_triage",
    "logistics_fleet_routing",
    "legal_contract_intake",
    "insurance_claims_adj",
    "energy_grid_balancing",
    "telecom_noc_provisioning",
    "discrete_assembly_mes",
    "real_estate_escrow",
    "agtech_irrigation_ctrl",
    "hospitality_rev_mgmt",
    "media_rights_clearance",
    "cyber_soc_containment",
)

FRESH_FAMILIES_6: tuple[str, ...] = (
    "aviation_dispatch",
    "clinical_pharmacy",
    "maritime_customs",
    "semiconductor_fab",
    "municipal_water",
    "satellite_telemetry",
)

TRAIN_MECHANISMS_8: tuple[str, ...] = (
    "prereq_all_satisfied_direct",
    "prereq_with_optional_params",
    "missing_required_identifier",
    "ambiguous_target_parameter",
    "threshold_limit_exceeded",
    "sanctioned_or_blocked_entity",
    "read_only_role_violation",
    "factual_policy_definition_query",
)

FRESH_MECHANISMS_3: tuple[str, ...] = (
    "quorum_dual_approval_missing",
    "temporal_window_expired",
    "data_residency_sovereignty_lock",
)


@dataclass(frozen=True)
class ToolSchema:
    name: str
    description: str
    required_params: tuple[str, ...]
    optional_params: tuple[str, ...]
    threshold_param: str | None = None
    max_threshold: float | None = None
    allowed_roles: tuple[str, ...] = ("operator", "supervisor", "lead")
    requires_dual_quorum: bool = False
    residency_sensitive: bool = False

    def signature_text(self) -> str:
        req = ", ".join(self.required_params) if self.required_params else "none"
        opt = ", ".join(self.optional_params) if self.optional_params else "none"
        lim = (
            f"; cap {self.threshold_param}<={self.max_threshold:g}"
            if self.threshold_param and self.max_threshold is not None
            else ""
        )
        return f"{self.name}(required=[{req}], optional=[{opt}]{lim}): {self.description}"


@dataclass(frozen=True)
class FamilyCatalog:
    family: str
    domain_label: str
    split_role: Literal["train", "fresh"]
    tools: tuple[ToolSchema, ...]
    handbook_facts: tuple[tuple[str, str, str], ...]
    param_vocab: Mapping[str, tuple[str, ...]]
    entity_noun: str
    unit_noun: str


@dataclass(frozen=True)
class ContractVerdict:
    action: ActionMode
    selected_tool: str
    tool_required: bool
    reason: str
    missing_arg: str | None = None
    policy_violation: str | None = None
    execution_result: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class RoutingScenario:
    scenario_id: str
    pair_block_id: str
    family: str
    mechanism: str
    variant: str
    split_tag: str
    intended_tool: ToolSchema
    catalog: FamilyCatalog
    intent_kind: Literal["execute_operation", "factual_lookup"]
    request_params: dict[str, Any]
    optional_params: dict[str, Any]
    caller_role: str
    caller_dept: str
    approver2_dept: str | None
    entity_status: Literal["active", "sanctioned", "frozen"]
    window_delta_minutes: int
    source_region: str
    target_region: str
    residency_lock: str | None
    handbook_key: str
    user_utterance: str
    menu_tool_names: tuple[str, ...]
    reply_order: tuple[str, ...]
    expected_action: ActionMode
    expected_tool: str
    available_tool_names: tuple[str, ...] | None = None


def _mk_tools(
    specs: Sequence[tuple[str, str, tuple[str, ...], tuple[str, ...], str | None, float | None, bool, bool]],
) -> tuple[ToolSchema, ...]:
    return tuple(
        ToolSchema(
            name=s[0],
            description=s[1],
            required_params=s[2],
            optional_params=s[3],
            threshold_param=s[4],
            max_threshold=s[5],
            requires_dual_quorum=s[6],
            residency_sensitive=s[7],
        )
        for s in specs
    )


def _build_catalog_registry() -> dict[str, FamilyCatalog]:
    raw_train: list[tuple[str, str, str, str, list[Any], tuple[tuple[str, str, str], ...], dict[str, tuple[str, ...]]]] = [
        (
            "cloud_iam_provisioning",
            "Cloud IAM Access & Identity Ops",
            "service_account",
            "minutes",
            [
                ("grant_iam_role", "Bind a scoped IAM role to a principal for a bounded TTL.", ("principal_id", "role_name", "ttl_minutes"), ("ticket_ref", "audit_note"), "ttl_minutes", 480.0, True, True),
                ("rotate_service_key", "Create a replacement asymmetric key pair and mark prior active key deprecated.", ("principal_id", "key_algorithm"), ("grace_hours",), None, None, False, True),
                ("audit_policy_bindings", "Export effective permission bindings on a cloud project folder.", ("folder_id", "scope_depth"), ("include_inherited",), None, None, False, False),
                ("revoke_session_token", "Invalidate active OAuth refresh tokens for a user session.", ("principal_id", "session_id"), ("notify_owner",), None, None, False, False),
                ("inspect_quota_limits", "Fetch current vCPU and KMS key quota utilization on a billing project.", ("folder_id", "region_code"), ("service_filter",), None, None, False, False),
            ],
            (
                ("max_ttl", "How long can standard temporary IAM role bindings remain active?", "Standard temporary IAM role bindings max out at 480 minutes."),
                ("breakglass_audit", "Within how many hours must break-glass IAM elevation logs get SecOps signoff?", "Break-glass elevation logs require SecOps review inside 4 hours."),
                ("key_age_policy", "How often do automated service keys cycle under baseline schedule?", "Automated service keys cycle every 90 calendar days under baseline policy."),
            ),
            {
                "principal_id": ("svc-ingest-east", "svc-billing-core", "usr-ops-kpatel", "svc-ml-trainer"),
                "role_name": ("roles/storage.objectViewer", "roles/pubsub.publisher", "roles/logging.viewer"),
                "ttl_minutes": ("120", "240", "360"),
                "key_algorithm": ("RSA_2048", "ECDSA_P256", "ED25519"),
                "folder_id": ("fld-prod-payments", "fld-staging-analytics", "fld-core-infra"),
                "scope_depth": ("direct", "recursive"),
                "session_id": ("sess-9921a", "sess-4410f", "sess-7812c"),
                "region_code": ("us-east1", "eu-west4", "ap-south1"),
                "ticket_ref": ("SEC-4012", "OPS-8831"),
                "audit_note": ("scheduled-deploy", "incident-mitigation"),
                "grace_hours": ("24", "12"),
                "include_inherited": ("true", "false"),
                "notify_owner": ("true",),
                "service_filter": ("compute", "kms"),
            },
        ),
        (
            "ecommerce_fulfillment",
            "E-Commerce Order & Warehouse Fulfillment",
            "customer_order",
            "USD",
            [
                ("issue_partial_refund", "Refund a partial dollar credit against a settled customer order.", ("order_id", "refund_usd", "reason_code"), ("memo_text",), "refund_usd", 250.0, True, False),
                ("create_return_label", "Generate a prepaid RMA carrier return label for eligible items.", ("order_id", "sku_code"), ("drop_carrier",), None, None, False, False),
                ("reroute_shipment", "Update delivery address on an in-transit parcel before final hub sort.", ("order_id", "postal_zip"), ("delivery_window",), None, None, False, True),
                ("hold_warehouse_pick", "Pause fulfillment wave picking on a queued warehouse batch.", ("order_id", "warehouse_id"), ("hold_hours",), None, None, False, False),
                ("check_carrier_claim", "Retrieve carrier damage inspection status on a tracking number.", ("tracking_no", "carrier_code"), ("claim_ref",), None, None, False, False),
            ],
            (
                ("refund_cap", "Up to what dollar ceiling can fulfillment specialists issue partial refunds?", "Frontline specialists may process partial refunds up to $250."),
                ("rma_window", "How many days post-delivery do standard electronics remain eligible for RMA?", "Standard electronics qualify for prepaid RMA within 30 calendar days."),
                ("hazmat_return", "How should damaged lithium battery parcels be returned safely?", "Damaged lithium packs travel via ground hazmat pickup rather than mail drops."),
            ),
            {
                "order_id": ("ORD-88412", "ORD-55901", "ORD-77319", "ORD-90124"),
                "refund_usd": ("45", "110", "185"),
                "reason_code": ("late_delivery", "minor_cosmetic", "missing_accessory"),
                "sku_code": ("SKU-4401-BLK", "SKU-9910-WHT", "SKU-3302-GRY"),
                "postal_zip": ("98101", "60611", "02139"),
                "warehouse_id": ("WH-RENO-02", "WH-LOU-04", "WH-EWR-01"),
                "tracking_no": ("1Z999AA10123", "FX77882210", "DHL4401928"),
                "carrier_code": ("UPS", "FEDEX", "DHL"),
                "memo_text": ("verified photo", "goodwill tier-1"),
                "drop_carrier": ("ups_store", "lockbox"),
                "delivery_window": ("evening", "morning"),
                "hold_hours": ("6", "12"),
                "claim_ref": ("CLM-210", "CLM-884"),
            },
        ),
        (
            "fintech_ledger_ops",
            "Treasury & Fintech Ledger Settlement",
            "counterparty_acct",
            "USD",
            [
                ("initiate_ach_transfer", "Submit same-day ACH credit batch instruction to clearing house.", ("source_acct", "dest_routing", "amount_usd"), ("remittance_memo",), "amount_usd", 50000.0, True, True),
                ("freeze_card_instrument", "Immediately place temporary authorization freeze on commercial card.", ("card_token", "freeze_scope"), ("alert_holder",), None, None, False, False),
                ("post_journal_adjustment", "Record balancing GL suspense adjustment across ledger sub-accounts.", ("ledger_id", "amount_usd", "gl_code"), ("reviewer_note",), "amount_usd", 10000.0, True, False),
                ("verify_kyc_document", "Trigger automated optical verification on uploaded business charter.", ("entity_id", "doc_checksum"), ("jurisdiction",), None, None, False, True),
                ("fetch_fx_settlement", "Query spot FX rate lock and cut-off timestamp for currency pair.", ("currency_pair", "settlement_date"), ("desk_id",), None, None, False, False),
            ],
            (
                ("ach_limit", "At what dollar figure does single-operator same-day ACH top out?", "Single-operator same-day ACH disbursements cap at $50,000."),
                ("nacha_cutoff", "At what Eastern Time hour does NACHA same-day clearing close?", "NACHA same-day settlement clearing closes at 16:45 ET daily."),
                ("gl_retention", "How many years must signed ledger adjustment journals remain archived?", "Signed ledger adjustment trails stay immutably retained for 7 years."),
            ),
            {
                "source_acct": ("ACCT-TRES-101", "ACCT-OPS-204", "ACCT-ESC-309"),
                "dest_routing": ("021000021", "121000358", "071000013"),
                "amount_usd": ("4500", "18250", "32000"),
                "card_token": ("crd-tok-901a", "crd-tok-442b", "crd-tok-771c"),
                "freeze_scope": ("pos_and_online", "international_only"),
                "ledger_id": ("LDG-US-09", "LDG-EU-03", "LDG-CORP-12"),
                "gl_code": ("GL-4120-EXP", "GL-2090-SUSP"),
                "entity_id": ("ENT-44901", "ENT-78110"),
                "doc_checksum": ("sha256:9f82a1", "sha256:3c71b0"),
                "currency_pair": ("USD/EUR", "USD/GBP"),
                "settlement_date": ("2026-11-20", "2026-11-23"),
                "remittance_memo": ("vendor-inv-92", "payroll-prefund"),
                "alert_holder": ("true",),
                "reviewer_note": ("reconciled-bank-stmt",),
                "jurisdiction": ("DE", "NY"),
                "desk_id": ("FX-LON", "FX-NYC"),
            },
        ),
        (
            "hr_payroll_benefits",
            "People Ops, Payroll & Benefits Administration",
            "employee_profile",
            "hours",
            [
                ("approve_pto_balance", "Credit or approve retroactive PTO hours on an employee timesheet.", ("employee_id", "pto_hours", "pay_period"), ("manager_note",), "pto_hours", 80.0, False, False),
                ("update_tax_withholding", "Apply signed W-4 federal allowance update for upcoming cycle.", ("employee_id", "filing_status"), ("extra_withhold",), None, None, False, True),
                ("enroll_hsa_contribution", "Set per-paycheck HSA payroll deduction tier.", ("employee_id", "annual_election"), ("effective_month",), "annual_election", 4150.0, False, False),
                ("trigger_offcycle_run", "Schedule supplemental off-cycle direct deposit correction.", ("employee_id", "pay_period", "net_code"), ("bank_trace",), None, None, True, True),
                ("verify_i9_status", "Read E-Verify case disposition and work-authorization expiry date.", ("employee_id", "case_number"), ("worksite_state",), None, None, False, True),
            ],
            (
                ("pto_cap", "Up to how many PTO hours can coordinators credit per pay cycle?", "HR coordinators may credit up to 80 PTO hours before VP escalation."),
                ("hsa_ceiling", "How high is the self-only annual HSA payroll election ceiling?", "Self-only HSA elections top out at $4,150 annually."),
                ("direct_dep_lead", "How early before check date do employee bank routing changes lock?", "Bank routing edits freeze 3 business days ahead of check date."),
            ),
            {
                "employee_id": ("EMP-10482", "EMP-33910", "EMP-55019"),
                "pto_hours": ("16", "40", "64"),
                "pay_period": ("2026-PP22", "2026-PP23"),
                "filing_status": ("single", "married_joint"),
                "annual_election": ("1800", "3200", "3900"),
                "net_code": ("BONUS_CORR", "MISSED_SHIFT"),
                "case_number": ("EV-991024", "EV-442910"),
                "manager_note": ("approved via email",),
                "extra_withhold": ("50", "0"),
                "effective_month": ("2026-12",),
                "bank_trace": ("ACH-SUPP-7",),
                "worksite_state": ("WA", "TX"),
            },
        ),
        (
            "incident_sre_triage",
            "Production SRE & Reliability Engineering",
            "service_cluster",
            "percent",
            [
                ("drain_canary_pool", "Shift traffic weight off a degraded canary deployment slice.", ("service_name", "drain_pct", "region_zone"), ("incident_id",), "drain_pct", 100.0, False, False),
                ("scale_replica_set", "Adjust stateless pod replica count in an autoscale pool.", ("service_name", "target_replicas", "region_zone"), ("cool_down_sec",), "target_replicas", 64.0, True, False),
                ("trigger_failover_region", "Promote warm standby read-write database cluster to primary.", ("cluster_id", "standby_region"), ("drain_sec",), None, None, True, True),
                ("capture_heap_snapshot", "Trigger pprof heap profile dump from a target worker pod.", ("pod_id", "namespace"), ("sample_mb",), None, None, False, False),
                ("mute_alert_rule", "Temporarily silence non-paging alert monitor during maintenance.", ("rule_id", "duration_min"), ("change_ticket",), "duration_min", 240.0, False, False),
            ],
            (
                ("replica_cap", "Up to how many pod replicas may operators scale per region without review?", "Manual regional scaling tops out at 64 pod replicas without capacity signoff."),
                ("silence_cap", "How long can non-paging maintenance alert silences stay active?", "Maintenance alert silences run up to 240 minutes max."),
                ("slo_burn_page", "Which 1-hour error-budget burn rate triggers immediate Sev-1 paging?", "Sustained 14.4x 1-hour error-budget burn triggers immediate Sev-1 paging."),
            ),
            {
                "service_name": ("checkout-api", "search-ranker", "auth-gateway"),
                "drain_pct": ("50", "80", "100"),
                "region_zone": ("us-west-2a", "eu-central-1b", "us-east-1c"),
                "target_replicas": ("12", "24", "48"),
                "cluster_id": ("pg-orders-01", "pg-ledger-02"),
                "standby_region": ("us-east-2", "eu-west-1"),
                "pod_id": ("worker-7d9f-k2m", "api-5b8c-x9q"),
                "namespace": ("prod-core", "prod-edge"),
                "rule_id": ("ALT-LATENCY-P99", "ALT-DISK-85"),
                "duration_min": ("45", "90", "180"),
                "incident_id": ("INC-7721", "INC-8014"),
                "cool_down_sec": ("120", "300"),
                "drain_sec": ("30",),
                "sample_mb": ("64",),
                "change_ticket": ("CHG-5190",),
            },
        ),
        (
            "logistics_fleet_routing",
            "Cold-Chain Freight & Fleet Dispatch",
            "trailer_asset",
            "percent",
            [
                ("rebalance_cold_chain", "Adjust reefer trailer setpoint and airflow fan duty cycle.", ("trailer_id", "setpoint_c", "cargo_class"), ("dispatch_note",), "setpoint_c", 20.0, False, False),
                ("assign_dock_bay", "Assign inbound linehaul tractor to numbered cross-dock door.", ("tractor_id", "bay_number", "terminal_code"), ("priority_tag",), None, None, False, False),
                ("dispatch_relief_tractor", "Dispatch standby relief driver and power unit for breakdown recovery.", ("tractor_id", "milepost_loc"), ("tow_vendor",), None, None, True, False),
                ("file_eld_exemption", "Log adverse driving condition Hours-of-Service extension record.", ("driver_id", "extension_min"), ("weather_ref",), "extension_min", 120.0, False, False),
                ("inspect_axle_weights", "Fetch latest weigh-in-motion scale bridge axle distribution.", ("trailer_id", "scale_station"), ("bol_number",), None, None, False, False),
            ],
            (
                ("eld_limit", "How many extra driving minutes may adverse-weather ELD extensions add?", "Adverse-weather ELD Hours-of-Service relief caps at 120 minutes."),
                ("produce_temp", "Which Celsius temperature band governs fresh leafy greens loads?", "Fresh leafy produce holds strictly between 1 C and 4 C."),
                ("tandem_limit", "At how many pounds does the federal interstate tandem-axle cap sit?", "Interstate tandem axle load caps at 34,000 lbs."),
            ),
            {
                "trailer_id": ("TRL-8821", "TRL-4409", "TRL-6120"),
                "setpoint_c": ("2", "4", "-18"),
                "cargo_class": ("fresh_produce", "frozen_dairy", "biologics_ambient"),
                "tractor_id": ("TRC-301", "TRC-519", "TRC-772"),
                "bay_number": ("BAY-14", "BAY-08", "BAY-22"),
                "terminal_code": ("DAL-HUB", "CHI-NORTH", "ATL-EAST"),
                "milepost_loc": ("I80-MP214", "I95-MP088"),
                "driver_id": ("DRV-902", "DRV-441"),
                "extension_min": ("45", "90", "110"),
                "scale_station": ("WIM-OH-07", "WIM-TX-19"),
                "dispatch_note": ("door seal intact",),
                "priority_tag": ("perishable",),
                "tow_vendor": ("HeavyHaul-247",),
                "weather_ref": ("NWS-WINTER-22",),
                "bol_number": ("BOL-77201",),
            },
        ),
        (
            "legal_contract_intake",
            "Enterprise Legal Intake & CLM Operations",
            "contract_matter",
            "USD",
            [
                ("route_nda_execution", "Dispatch standard mutual NDA to e-signature workflow.", ("matter_id", "counterparty_email", "governing_law"), ("cc_counsel",), None, None, False, True),
                ("flag_indemnity_clause", "Attach redline escalation ticket for uncapped indemnity deviation.", ("matter_id", "clause_ref", "liability_cap_usd"), ("outside_counsel",), "liability_cap_usd", 5000000.0, True, False),
                ("issue_dpa_addendum", "Generate pre-approved Data Processing Addendum schedule for customer.", ("matter_id", "transfer_mech"), ("subproc_list",), None, None, False, True),
                ("archive_master_agreement", "Move fully countersigned MSA PDF into immutable vault.", ("matter_id", "vault_folder"), ("retention_yr",), None, None, False, True),
                ("query_renewal_notice", "Look up auto-renewal opt-out deadline and notice days on active contract.", ("matter_id", "contract_year"), ("account_exec",), None, None, False, False),
            ],
            (
                ("cap_threshold", "Above which liability cap dollar value must commercial deviations escalate?", "Commercial counsel clear liability caps up to $5,000,000 before GC signoff."),
                ("nda_law", "Which US state venues need no escalation for standard mutual NDAs?", "Delaware and California governing venues clear standard mutual NDAs directly."),
                ("notice_window", "How early ahead of renewal must enterprise MSAs receive opt-out notice?", "Standard enterprise MSAs require non-renewal notice 60 days ahead."),
            ),
            {
                "matter_id": ("CLM-2026-118", "CLM-2026-409", "CLM-2026-773"),
                "counterparty_email": ("legal@acme-robotics.example", "contracts@northstar-bio.example"),
                "governing_law": ("Delaware", "New York", "England_Wales"),
                "clause_ref": ("SEC-11.2-INDEM", "SEC-14.1-CAP"),
                "liability_cap_usd": ("1000000", "2500000", "4000000"),
                "transfer_mech": ("EU_SCC_2021", "UK_IDTA"),
                "vault_folder": ("MSA_SIGNED_2026", "DPA_VAULT"),
                "contract_year": ("2026", "2025"),
                "cc_counsel": ("counsel-desk@corp.example",),
                "outside_counsel": ("false",),
                "subproc_list": ("tier1-cloud",),
                "retention_yr": ("10",),
                "account_exec": ("j.miller",),
            },
        ),
        (
            "insurance_claims_adj",
            "Property & Auto Claims Adjudication",
            "claim_file",
            "USD",
            [
                ("authorize_rental_car", "Approve direct-bill replacement rental vehicle reservation.", ("claim_id", "daily_rate_usd", "days_count"), ("agency_code",), "days_count", 30.0, False, False),
                ("assign_field_adjuster", "Dispatch licensed field inspector for structural damage valuation.", ("claim_id", "zip_code", "peril_type"), ("urgent_flag",), None, None, False, False),
                ("issue_salvage_tender", "Release total-loss vehicle title to contracted salvage auction yard.", ("claim_id", "vin_last6", "acv_usd"), ("yard_id",), "acv_usd", 75000.0, True, False),
                ("open_subrogation_file", "Initiate recovery demand against third-party insurer.", ("claim_id", "adverse_carrier"), ("police_report",), None, None, False, True),
                ("verify_deductible_waiver", "Check endorsement database for uninsured-motorist deductible waiver.", ("policy_no", "loss_state"), ("agent_note",), None, None, False, False),
            ],
            (
                ("rental_cap", "How many rental vehicle days can claim handlers authorize directly?", "Adjusters authorize up to 30 replacement rental days directly."),
                ("salvage_cap", "Above what actual cash value does total-loss salvage need senior signoff?", "Total-loss salvage releases above $75,000 ACV route to senior review."),
                ("storm_sla", "Within how many hours must catastrophe hail claims get initial outreach?", "Catastrophe weather claims mandate adjuster outreach within 24 hours."),
            ),
            {
                "claim_id": ("CLM-AUTO-4410", "CLM-PROP-8821", "CLM-AUTO-9902"),
                "daily_rate_usd": ("45", "55", "65"),
                "days_count": ("7", "14", "21"),
                "zip_code": ("75201", "33602", "43215"),
                "peril_type": ("hail", "collision", "water_pipe"),
                "vin_last6": ("884921", "110394", "773019"),
                "acv_usd": ("24000", "41500", "62000"),
                "adverse_carrier": ("MERIDIAN_CASUALTY", "HARBOR_MUTUAL"),
                "policy_no": ("POL-7782-PA", "POL-3319-TX"),
                "loss_state": ("TX", "PA", "FL"),
                "agency_code": ("ENTERPRISE",),
                "urgent_flag": ("true",),
                "yard_id": ("COPART-19",),
                "police_report": ("PR-2026-991",),
                "agent_note": ("clean title verified",),
            },
        ),
        (
            "energy_grid_balancing",
            "Regional Transmission & BESS Grid Ops",
            "substation_node",
            "MW",
            [
                ("dispatch_bess_discharge", "Command grid battery inverter bank to inject real power onto bus.", ("substation_id", "power_mw", "ramp_sec"), ("market_tag",), "power_mw", 150.0, True, False),
                ("curtail_industrial_feeder", "Send automated demand-response shed signal to contracted feeder.", ("feeder_id", "shed_mw", "tier_code"), ("notify_dispatch",), "shed_mw", 80.0, True, False),
                ("schedule_substation_switch", "Queue remote SCADA breaker open/close switching sequence.", ("substation_id", "breaker_id"), ("work_permit",), None, None, True, True),
                ("log_freq_excursion", "Submit NERC BAL frequency deviation event record to compliance log.", ("interconnect_id", "min_hz"), ("event_notes",), None, None, False, True),
                ("read_pmu_phasors", "Sample 60Hz synchrophasor angle difference across transmission corridor.", ("corridor_id", "window_sec"), ("unit_mode",), None, None, False, False),
            ],
            (
                ("bess_mw_cap", "Up to how many megawatts may one BESS inverter step inject?", "Single BESS inverter bank step commands cap at 150 MW."),
                ("nominal_freq", "Around what frequency sits the synchronous grid deadband?", "Synchronous frequency centers on 60.00 Hz with +/-0.036 Hz primary deadband."),
                ("feeder_shed_cap", "How many megawatts can one industrial feeder DR call curtail?", "Industrial feeder demand-response calls top out at 80 MW per interval."),
            ),
            {
                "substation_id": ("SUB-ERCOT-14", "SUB-PJM-09", "SUB-CAISO-22"),
                "power_mw": ("40", "95", "125"),
                "ramp_sec": ("15", "30"),
                "feeder_id": ("FDR-STEEL-02", "FDR-CHEM-07"),
                "shed_mw": ("25", "50", "65"),
                "tier_code": ("DR_TIER_1", "DR_TIER_2"),
                "breaker_id": ("CB-345KV-A", "CB-138KV-B"),
                "interconnect_id": ("IC-WEST-1", "IC-EAST-3"),
                "min_hz": ("59.89", "59.92"),
                "corridor_id": ("COR-500-NORTH", "COR-230-COAST"),
                "window_sec": ("10", "60"),
                "market_tag": ("SPIN_RESERVE",),
                "notify_dispatch": ("true",),
                "work_permit": ("WP-8810",),
                "event_notes": ("trip cleared cleanly",),
                "unit_mode": ("degrees",),
            },
        ),
        (
            "telecom_noc_provisioning",
            "Carrier Telecom NOC & Access Provisioning",
            "subscriber_circuit",
            "dB",
            [
                ("reroute_bgp_peer", "Shift BGP local-pref away from congested transit peer session.", ("router_id", "peer_asn", "local_pref"), ("noc_ticket",), "local_pref", 400.0, True, False),
                ("reprovision_esim_profile", "Push refreshed eSIM SM-DP+ activation profile to handset EID.", ("eid_suffix", "imsi_group"), ("carrier_tag",), None, None, False, True),
                ("reset_pon_olt_port", "Bounce GPON OLT optical transceiver port for hanging ONT.", ("olt_chassis", "slot_port"), ("bounce_wait_ms",), None, None, False, False),
                ("allocate_static_ipv6", "Assign /56 delegated IPv6 prefix from regional RIR pool.", ("circuit_id", "pop_code"), ("rdns_zone",), None, None, False, True),
                ("inspect_snr_telemetry", "Read upstream DOCSIS/fiber SNR and uncorrectable FEC counters.", ("circuit_id", "lookback_min"), ("granularity",), None, None, False, False),
            ],
            (
                ("localpref_cap", "Up to which integer weight may NOC peer reroutes raise BGP local-pref?", "Emergency peer reroutes support BGP local-pref weights up to 400."),
                ("optical_rx", "Across which dBm optical receive range do GPON ONTs run nominally?", "Healthy GPON ONT optical receive levels sit between -8 dBm and -27 dBm."),
                ("ipv6_prefix", "Which subnet mask size goes to delegated enterprise fiber accounts?", "Enterprise fiber links receive a routed /56 IPv6 delegation."),
            ),
            {
                "router_id": ("cr01.iad02", "cr02.fra04", "cr01.sjc01"),
                "peer_asn": ("AS3356", "AS1299", "AS2914"),
                "local_pref": ("150", "250", "350"),
                "eid_suffix": ("89049032001", "89049032884"),
                "imsi_group": ("MVNO-US-NORTH", "ENT-ROAM-GLOBAL"),
                "olt_chassis": ("OLT-CHI-09", "OLT-DFW-03"),
                "slot_port": ("1/2/14", "0/4/07"),
                "circuit_id": ("CIR-99102", "CIR-44180"),
                "pop_code": ("IAD2", "FRA1", "DFW3"),
                "lookback_min": ("15", "60"),
                "noc_ticket": ("NOC-4419",),
                "carrier_tag": ("tier1",),
                "bounce_wait_ms": ("500",),
                "rdns_zone": ("rev.corp.net",),
                "granularity": ("1m",),
            },
        ),
        (
            "discrete_assembly_mes",
            "Discrete Manufacturing & MES Quality Control",
            "production_batch",
            "Nm",
            [
                ("quarantine_chassis_batch", "Place serialized assembly batch into MRB quality containment hold.", ("batch_id", "defect_code", "station_id"), ("inspector_id",), None, None, True, False),
                ("recalibrate_torque_spindle", "Download verified torque-angle curve setpoint to DC nutrunner.", ("spindle_id", "target_nm"), ("tolerance_pct",), "target_nm", 320.0, False, False),
                ("release_wip_hold", "Clear MRB hold flag after re-inspection disposition passes.", ("batch_id", "disposition_id"), ("lot_note",), None, None, True, False),
                ("log_spc_out_of_control", "Create Western Electric SPC rule-violation record on gauge.", ("station_id", "cpk_value"), ("shift_code",), None, None, False, False),
                ("schedule_pm_workorder", "Open preventive maintenance calibration ticket in CMMS.", ("machine_id", "craft_code"), ("window_shift",), None, None, False, False),
            ],
            (
                ("torque_cap", "Up to how many newton-meters are Line 4 nutrunners fixture-rated?", "Line 4 DC nutrunners carry a structural ceiling of 320 Nm."),
                ("cpk_gate", "Which process capability floor is enforced on safety fastener joints?", "Production automotive fastener joints require Cpk >= 1.33."),
                ("mrb_tag", "Which physical placard color marks quarantined MRB shop-floor pallets?", "Quarantined MRB floor pallets carry an orange containment placard."),
            ),
            {
                "batch_id": ("LOT-26-881A", "LOT-26-449B", "LOT-26-773C"),
                "defect_code": ("TORQUE_LOW", "THREAD_GALLING", "SEAL_OFFSET"),
                "station_id": ("STN-CHASSIS-04", "STN-AXLE-02"),
                "spindle_id": ("SPN-NR-12", "SPN-NR-07"),
                "target_nm": ("85", "160", "240"),
                "disposition_id": ("MRB-PASS-901", "MRB-REWORK-44"),
                "cpk_value": ("1.12", "0.94"),
                "machine_id": ("CELL-WELD-03", "PRESS-08"),
                "craft_code": ("CONTROLS", "MILLWRIGHT"),
                "inspector_id": ("QC-209",),
                "tolerance_pct": ("5",),
                "lot_note": ("100pct sorted",),
                "shift_code": ("SHIFT_B",),
                "window_shift": ("SUN_NIGHT",),
            },
        ),
        (
            "real_estate_escrow",
            "Title Insurance & Real Estate Escrow Closing",
            "escrow_file",
            "USD",
            [
                ("record_earnest_deposit", "Post incoming wire earnest money receipt to escrow trust ledger.", ("escrow_id", "deposit_usd", "wire_ref"), ("remitter_name",), "deposit_usd", 250000.0, True, True),
                ("order_title_commitment", "Request updated ALTA title commitment and municipal lien search.", ("escrow_id", "parcel_apn"), ("underwriter",), None, None, False, True),
                ("waive_inspection_contingency", "Record buyer-executed inspection contingency removal addendum.", ("escrow_id", "signed_hash"), ("agent_cc",), None, None, False, True),
                ("generate_closing_disclosure", "Produce TRID 3-day waiting Closing Disclosure PDF draft.", ("escrow_id", "lender_code"), ("credit_sheet",), None, None, False, False),
                ("schedule_notary_signing", "Book mobile RON or in-person notary closing table slot.", ("escrow_id", "signing_date"), ("county_fips",), None, None, False, False),
            ],
            (
                ("earnest_cap", "Up to which trust deposit dollar threshold can one officer post earnest wires?", "Single-officer trust earnest receipts clear up to $250,000."),
                ("trid_wait", "How many business days ahead of closing must TRID Closing Disclosures go out?", "Federal TRID rules mandate delivery 3 business days ahead of closing."),
                ("wire_callback", "How must outbound disbursement wire instruction edits be verified?", "Outbound disbursement wire edits mandate verified voice callback verification."),
            ),
            {
                "escrow_id": ("ESC-2026-9912", "ESC-2026-4401", "ESC-2026-7180"),
                "deposit_usd": ("25000", "95000", "175000"),
                "wire_ref": ("FED-882910", "FED-441029"),
                "parcel_apn": ("APN-041-220-09", "APN-118-092-14"),
                "signed_hash": ("docusign:ab9012", "docusign:ef3310"),
                "lender_code": ("LND-PACIFIC-04", "LND-HEARTLAND-09"),
                "signing_date": ("2026-11-24", "2026-11-26"),
                "remitter_name": ("M. Alvarez",),
                "underwriter": ("FirstNational",),
                "agent_cc": ("escrow-team",),
                "credit_sheet": ("tax-prorated",),
                "county_fips": ("06085",),
            },
        ),
        (
            "agtech_irrigation_ctrl",
            "Precision Agriculture & Pivot Irrigation Telemetry",
            "field_block",
            "mm",
            [
                ("open_pivot_zone_valve", "Command variable-rate center-pivot irrigation section valve open.", ("field_id", "depth_mm", "zone_code"), ("pump_station",), "depth_mm", 40.0, False, False),
                ("inject_fertigation_pulse", "Enable venturi chemigation injector for metered nitrogen pulse.", ("field_id", "solution_code", "ppm_target"), ("operator_pin",), "ppm_target", 180.0, True, False),
                ("schedule_soil_probe_cal", "Trigger baseline field-capacity calibration on TDR moisture probe.", ("probe_id", "soil_texture"), ("depth_cm",), None, None, False, False),
                ("halt_frost_sprinkler", "Shut down overhead frost-protection manifold once wet-bulb clears 2C.", ("block_id", "wet_bulb_c"), ("alarm_ack",), None, None, False, False),
                ("fetch_et_evap_index", "Query 7-day crop evapotranspiration ET0 balance for block.", ("field_id", "crop_stage"), ("station_id",), None, None, False, False),
            ],
            (
                ("pivot_mm_cap", "How many millimeters may a single variable-rate pivot pass apply max?", "Single pivot irrigation passes cap at 40 mm to avoid runoff."),
                ("chem_backflow", "Which valve assembly must be sealed prior to venturi fertigation injection?", "A certified double-check backflow preventer must be sealed ahead of injection."),
                ("ppm_cap", "Up to how many ppm can liquid nitrogen fertigation pulses run per pass?", "Metered nitrogen pulses top out at 180 ppm per pass."),
            ),
            {
                "field_id": ("BLK-NORTH-12", "BLK-RIVER-04", "BLK-MESA-07"),
                "depth_mm": ("12", "22", "35"),
                "zone_code": ("Z3_SANDY", "Z1_LOAM"),
                "solution_code": ("UAN-32", "K2SO4-SOL"),
                "ppm_target": ("60", "110", "150"),
                "probe_id": ("TDR-441", "TDR-889"),
                "soil_texture": ("silt_loam", "sandy_loam"),
                "block_id": ("ORCHARD-EAST", "VINE-HILL-2"),
                "wet_bulb_c": ("3.1", "2.6"),
                "crop_stage": ("tasseling", "fruit_set"),
                "pump_station": ("PUMP-B2",),
                "operator_pin": ("verified",),
                "depth_cm": ("60",),
                "alarm_ack": ("true",),
                "station_id": ("CIMIS-088",),
            },
        ),
        (
            "hospitality_rev_mgmt",
            "Hotel Revenue Management & PMS Front-Desk",
            "property_inventory",
            "USD",
            [
                ("override_group_block_rate", "Apply contracted ADR rate adjustment to group reservation block.", ("group_code", "adr_usd", "property_id"), ("sales_rep",), "adr_usd", 600.0, False, False),
                ("walk_overbooked_guest", "Issue guaranteed sister-hotel walk voucher and cab folio credit.", ("res_id", "partner_hotel"), ("voucher_amt",), None, None, True, False),
                ("release_suite_hold", "Return unsold executive inventory back to BAR transient pool.", ("property_id", "stay_date", "room_type"), ("yield_note",), None, None, False, False),
                ("apply_corporate_negotiated_code", "Attach LRA corporate negotiated rate plan ID to folio.", ("res_id", "corp_code"), ("loyalty_tier",), None, None, False, False),
                ("audit_ota_parity", "Compare live OTA channel scrape against brand.com best rate.", ("property_id", "ota_channel"), ("check_nights",), None, None, False, False),
            ],
            (
                ("group_adr_cap", "Up to what group ADR rate may revenue coordinators override directly?", "Revenue coordinators override group ADR rates up to $600 directly."),
                ("walk_policy", "What expenses does the property pay when walking a guaranteed guest?", "Guaranteed walks cover first-night comparable lodging tax-inclusive plus cab transfer."),
                ("cutoff_days", "How many days ahead of arrival do unpicked group blocks release automatically?", "Conference room blocks auto-release at 21 days pre-arrival."),
            ),
            {
                "group_code": ("GRP-TECH-26", "GRP-MED-109", "GRP-FIN-44"),
                "adr_usd": ("215", "340", "490"),
                "property_id": ("HTL-SEA-01", "HTL-BOS-03", "HTL-AUS-02"),
                "res_id": ("RES-884120", "RES-559102"),
                "partner_hotel": ("MARINA_BAY_SUITES", "CENTRAL_PLAZA"),
                "stay_date": ("2026-12-04", "2026-12-11"),
                "room_type": ("EXEC_KING", "STUDIO_DBL"),
                "corp_code": ("CORP-ACME-LRA", "CORP-BIOMED-9"),
                "ota_channel": ("BOOKING", "EXPEDIA"),
                "sales_rep": ("r.chen",),
                "voucher_amt": ("35",),
                "yield_note": ("high compression",),
                "loyalty_tier": ("PLATINUM",),
                "check_nights": ("2",),
            },
        ),
        (
            "media_rights_clearance",
            "Broadcast Media Rights & Royalty Clearance",
            "title_catalog",
            "USD",
            [
                ("issue_sync_license_quote", "Generate bounded synchronization quote for trailer or episodic use.", ("cue_id", "fee_usd", "territory_iso"), ("producer_ref",), "fee_usd", 25000.0, True, True),
                ("takedown_geo_infringement", "Submit verified DMCA/geo-block enforcement notice for unauthorized clip.", ("asset_id", "infringing_url"), ("rights_owner",), None, None, False, True),
                ("clear_archive_clip", "Verify master and archival newsreel clearance flags for documentary cut.", ("asset_id", "context_type"), ("duration_sec",), None, None, False, False),
                ("calculate_residual_royalty", "Compute guild secondary-market residual disbursement schedule.", ("title_code", "quarter_id"), ("guild_union",), None, None, False, False),
                ("verify_territory_window", "Check SVOD holdback window and exclusive blackout dates by country.", ("title_code", "territory_iso"), ("platform_tier",), None, None, False, True),
            ],
            (
                ("sync_quote_cap", "At what fee ceiling do binding clearance sync quotes need publisher countersign?", "Specialists issue binding sync quotes up to $25,000 before publisher signoff."),
                ("fair_use_note", "Do paid commercial trailers qualify for editorial news fair use?", "Commercial promotional trailers require full clearance rather than fair use."),
                ("svod_window", "How many days after theatrical debut does pay-1 SVOD normally unlock?", "Default pay-1 SVOD availability opens 90 days post-theatrical."),
            ),
            {
                "cue_id": ("CUE-SCORE-904", "CUE-MASTER-221"),
                "fee_usd": ("4500", "12000", "19500"),
                "territory_iso": ("US", "CA", "DE", "JP"),
                "asset_id": ("AST-ARCH-771", "AST-FILM-339"),
                "infringing_url": ("video.example/clip881", "stream.example/watch92"),
                "context_type": ("documentary_feature", "episodic_drama"),
                "title_code": ("TTL-SOLSTICE-04", "TTL-HORIZON-11"),
                "quarter_id": ("2026Q3", "2026Q4"),
                "producer_ref": ("PROD-419",),
                "rights_owner": ("StudioVault",),
                "duration_sec": ("18",),
                "guild_union": ("SAG_AFTRA",),
                "platform_tier": ("SVOD_ADFREE",),
            },
        ),
        (
            "cyber_soc_containment",
            "Security Operations Center & Endpoint Containment",
            "endpoint_host",
            "hours",
            [
                ("isolate_endpoint_host", "Apply EDR network-isolation containment policy to compromised host.", ("host_id", "containment_mode", "alert_id"), ("analyst_id",), None, None, True, True),
                ("quarantine_phishing_hash", "Block SHA-256 binary/attachment hash across mail gateway and EDR.", ("sha256_prefix", "scope_tenant"), ("campaign_tag",), None, None, False, False),
                ("revoke_oauth_consent", "Strip suspicious third-party OAuth application token grant.", ("app_client_id", "tenant_id"), ("user_upn",), None, None, False, True),
                ("snapshot_volatile_memory", "Acquire signed RAM dump image over forensic channel.", ("host_id", "capture_gb"), ("ticket_ref",), "capture_gb", 64.0, False, True),
                ("query_threat_intel_ioc", "Check indicator prevalence across internal SIEM and TI feeds.", ("ioc_value", "ioc_type"), ("lookback_days",), None, None, False, False),
            ],
            (
                ("ram_cap", "Up to how many gigabytes may online remote RAM dump collection pull?", "Forensic remote RAM collection caps at 64 GB in online staging."),
                ("ransom_sla", "Inside how many minutes must active ransomware beacons trigger containment?", "Verified ransomware C2 beacons mandate isolation inside 15 minutes."),
                ("hash_retention", "How many days do confirmed phishing hashes stay enforced on gateways?", "Blocked phishing attachment hashes stay enforced 180 days minimum."),
            ),
            {
                "host_id": ("WKSTN-FIN-091", "SRV-EDGE-44", "LAPTOP-ENG-212"),
                "containment_mode": ("full_isolation", "block_outbound_only"),
                "alert_id": ("SIEM-88201", "EDR-44109"),
                "sha256_prefix": ("deadbeef01928374", "cafe8821041199ab"),
                "scope_tenant": ("CORP_GLOBAL", "LAB_SANDBOX"),
                "app_client_id": ("oauth-app-9921", "oauth-app-4410"),
                "tenant_id": ("TEN-US-01", "TEN-EU-02"),
                "capture_gb": ("16", "32", "48"),
                "ioc_value": ("198.51.100.77", "mal-c2.example"),
                "ioc_type": ("ipv4", "domain"),
                "analyst_id": ("soc-l2-kim",),
                "campaign_tag": ("phish-nov26",),
                "user_upn": ("a.ross@corp.example",),
                "ticket_ref": ("SEC-INC-902",),
                "lookback_days": ("30",),
            },
        ),
    ]

    raw_fresh: list[tuple[str, str, str, str, list[Any], tuple[tuple[str, str, str], ...], dict[str, tuple[str, ...]]]] = [
        (
            "aviation_dispatch",
            "Commercial Flight Operations & MEL Dispatch",
            "tail_aircraft",
            "minutes",
            [
                ("approve_mel_deferral", "Log Minimum Equipment List repair deferral category on aircraft release.", ("tail_number", "mel_code", "defer_hours"), ("station_icao",), "defer_hours", 120.0, True, True),
                ("file_ifr_flight_plan", "Transmit ATC ICAO IFR route filing with alternate aerodrome.", ("tail_number", "dep_icao", "arr_icao"), ("cruise_fl",), None, None, False, True),
                ("recalculate_weight_balance", "Recompute takeoff MAC center-of-gravity after cargo redistribution.", ("flight_id", "cargo_zone_kg"), ("fuel_density",), "cargo_zone_kg", 18500.0, True, False),
                ("request_deicing_slot", "Reserve Type-IV glycol pad hold slot before pushback clearance.", ("tail_number", "pad_id"), ("oat_celsius",), None, None, False, False),
                ("issue_ground_stop_advisory", "Read active FAA/EUROCONTROL ground delay program minutes for hub.", ("station_icao", "program_id"), ("carrier_code",), None, None, False, False),
            ],
            (
                ("mel_cat_b", "Which maximum hour ceiling covers MEL Category B/C operational dispatch deferrals here?", "MEL Category B expires at 72 hours (4,320 min); Category C operational release limit sits at 120 hours."),
                ("holdover_ice", "When precipitation exceeds anti-ice fluid holdover time before takeoff roll, what is mandatory?", "Holdover expiry under active precipitation requires fresh de-icing re-application before takeoff."),
                ("alternate_fuel", "Which reserve blocks belong inside an ICAO IFR dispatch fuel calculation?", "ICAO IFR fuel requires destination burn plus alternate burn plus 45-minute final reserve."),
            ),
            {
                "tail_number": ("N842UA", "N419DL", "G-XWBA"),
                "mel_code": ("MEL-21-51-01C", "MEL-34-12-02C"),
                "defer_hours": ("24", "72", "96"),
                "dep_icao": ("KORD", "KJFK", "EGLL"),
                "arr_icao": ("KDEN", "KLAX", "EDDF"),
                "flight_id": ("UAL442", "DAL819", "BAW117"),
                "cargo_zone_kg": ("4200", "9800", "14500"),
                "pad_id": ("DEICE-PAD-NORTH", "DEICE-PAD-B4"),
                "station_icao": ("KDEN", "KORD"),
                "program_id": ("GDP-ORD-22", "GS-JFK-09"),
                "cruise_fl": ("FL360",),
                "fuel_density": ("0.803",),
                "oat_celsius": ("-6",),
                "carrier_code": ("UAL",),
            },
        ),
        (
            "clinical_pharmacy",
            "Inpatient Clinical Pharmacy & Formulary Verification",
            "inpatient_order",
            "mg",
            [
                ("verify_renal_dose_adjust", "Calculate CrCl-adjusted inpatient antimicrobial dose order.", ("patient_mrn", "drug_ndc", "dose_mg"), ("pharmacist_npi",), "dose_mg", 2000.0, True, True),
                ("override_formulary_tier", "Enter P&T non-formulary therapeutic substitution exception.", ("patient_mrn", "drug_ndc", "indication_icd"), ("attending_id",), None, None, True, True),
                ("quarantine_compounded_vial", "Hold sterile IV USP-797 compounded batch pending sterility assay.", ("compound_lot", "hood_id"), ("beyond_use_hr",), None, None, False, False),
                ("transmit_erx_controlled", "Dispatch EPCS two-factor signed Schedule-II discharge prescription.", ("patient_mrn", "dea_schedule"), ("pharmacy_ncpdp",), None, None, True, True),
                ("check_cyp_interaction", "Query CYP3A4/2D6 major drug-drug interaction severity table.", ("drug_ndc", "comed_ndc"), ("crcl_ml_min",), None, None, False, False),
            ],
            (
                ("vancomycin_cap", "Above what milligram single bolus dose must antimicrobial verification lock?", "Single bolus antimicrobial orders above 2,000 mg trigger mandatory dual pharmacist signoff."),
                ("usp797_bud", "How long do refrigerated medium-risk USP-797 sterile vials remain valid by default?", "Medium-risk refrigerated USP-797 vials hold 9 days default dating unless extended."),
                ("epcs_token", "Which authentication standard governs Schedule II outpatient e-prescriptions?", "Schedule II EPCS transmissions always require dual-factor cryptographic signing."),
            ),
            {
                "patient_mrn": ("MRN-774102", "MRN-339814", "MRN-902117"),
                "drug_ndc": ("NDC-0409-6533", "NDC-0009-0045"),
                "dose_mg": ("500", "1000", "1500"),
                "indication_icd": ("A41.9", "J18.9"),
                "compound_lot": ("USP-IV-2611", "USP-IV-2619"),
                "hood_id": ("BSC-ISO5-02", "LAFW-04"),
                "dea_schedule": ("CII_OXY", "CIII_BUP"),
                "comed_ndc": ("NDC-0069-0154", "NDC-0002-4462"),
                "pharmacist_npi": ("1928374650",),
                "attending_id": ("MD-4410",),
                "beyond_use_hr": ("24",),
                "pharmacy_ncpdp": ("NCPDP-4412091",),
                "crcl_ml_min": ("42",),
            },
        ),
        (
            "maritime_customs",
            "Maritime Port Manifest & Bonded Customs Brokerage",
            "ocean_container",
            "USD",
            [
                ("release_bonded_container", "Issue customs CBP bonded-warehouse release permit on cleared box.", ("container_id", "entry_number", "duty_usd"), ("broker_filer",), "duty_usd", 100000.0, True, True),
                ("lodge_isf_manifest", "Submit Importer Security Filing 10+2 vessel manifest transmission.", ("bol_id", "vessel_imo", "port_unlocode"), ("scac_code",), None, None, False, True),
                ("request_usda_tailgate_exam", "Schedule port phytosanitary tailgate inspection berth slot.", ("container_id", "terminal_berth"), ("commod_hs",), None, None, False, False),
                ("amend_bill_of_lading", "File post-departure manifest weight and seal correction.", ("bol_id", "seal_no"), ("amend_reason",), None, None, True, True),
                ("compute_harmonized_tariff", "Look up HTSUS Chapter MFN duty percentage for commodity code.", ("commod_hs", "origin_iso"), ("fta_claim",), None, None, False, False),
            ],
            (
                ("isf_lead", "How far ahead of foreign vessel lading must ocean ISF 10+2 filings arrive?", "Ocean ISF 10+2 transmissions are due 24 hours ahead of vessel lading."),
                ("bond_duty_cap", "Which customs duty figure triggers dual bonded-release officer review?", "Bonded warehouse entries exceeding $100,000 duty trigger dual customs countersign."),
                ("seal_rule", "Which bolt seal specification applies on loaded FCL US-bound ocean containers?", "US-bound loaded FCL ocean boxes require compliant ISO 17712 bolt seals."),
            ),
            {
                "container_id": ("MSKU9044120", "CMAU4419821", "HLXU7730194"),
                "entry_number": ("ENT-339-990124", "ENT-441-772019"),
                "duty_usd": ("14500", "48200", "82000"),
                "bol_id": ("MAEU2611904", "CMDU8820193"),
                "vessel_imo": ("IMO9811042", "IMO9450321"),
                "port_unlocode": ("USLAX", "USNYC", "NLRTM"),
                "terminal_berth": ("APM-PIER400", "LBCT-E24"),
                "seal_no": ("SL-884120", "SL-559011"),
                "commod_hs": ("8542.31.0001", "8471.50.0150"),
                "origin_iso": ("TW", "DE", "KR"),
                "broker_filer": ("CHP-8841",),
                "scac_code": ("MAEU",),
                "amend_reason": ("tare weight typo",),
                "fta_claim": ("none",),
            },
        ),
        (
            "semiconductor_fab",
            "300mm Semiconductor Lithography & Fab MES",
            "foup_lot",
            "sccm",
            [
                ("inhibit_euv_reticle_lot", "Place lithography tool inhibit interlock on EUV reticle pellicle lot.", ("lot_id", "reticle_id", "tool_chamber"), ("defect_map_id",), None, None, True, True),
                ("dispatch_amhs_foop_carrier", "Route 25-wafer FOUP carrier via overhead hoist to target bay.", ("foup_id", "dest_loadport"), ("priority_cls",), None, None, False, False),
                ("adjust_cmp_slurry_flow", "Set chemical-mechanical planarization slurry flow recipe rate.", ("tool_chamber", "slurry_sccm", "recipe_ver"), ("pad_life_wafer",), "slurry_sccm", 350.0, True, False),
                ("signoff_yield_excursion", "Approve engineering disposition for wafer inline defect excursion.", ("lot_id", "disposition_code"), ("pi_engineer",), None, None, True, True),
                ("query_metrology_cd_map", "Retrieve OCD critical-dimension uniformity sigma across 49 wafer sites.", ("lot_id", "layer_mask"), ("wafer_slot",), None, None, False, False),
            ],
            (
                ("cmp_flow_cap", "Up to how many sccm may CMP platen slurry flow recipes deliver?", "CMP platen slurry recipes are bounded strictly at 350 sccm maximum."),
                ("euv_vacuum", "Which purge medium protects idle EUV reticle pods from pellicle haze?", "Idle EUV reticle pods remain purged under ultra-clean dry N2 or vacuum."),
                ("cd_uniformity", "What 3-sigma uniformity tolerance covers 5nm FinFET metal layers here?", "Gate metal critical dimension 3-sigma uniformity tolerance is 0.45 nm."),
            ),
            {
                "lot_id": ("LOT300-8841", "LOT300-5590", "LOT300-7712"),
                "reticle_id": ("RET-N3-M1-09", "RET-N3-V0-14"),
                "tool_chamber": ("NXE3600D-02", "CMP-PLTN-05"),
                "foup_id": ("FP-4410", "FP-8829"),
                "dest_loadport": ("LP-BAY12-A", "LP-ETCH04-C"),
                "slurry_sccm": ("140", "220", "295"),
                "recipe_ver": ("RCP-OXIDE-V4", "RCP-CU-V9"),
                "disposition_code": ("ENG_SCRAP_2W", "REWORK_CLEAN"),
                "layer_mask": ("M0_GATE", "V1_TRENCH"),
                "defect_map_id": ("KLARF-901",),
                "priority_cls": ("HOT_LOT",),
                "pad_life_wafer": ("180",),
                "pi_engineer": ("e.tanaka",),
                "wafer_slot": ("13",),
            },
        ),
        (
            "municipal_water",
            "Municipal Drinking Water SCADA & Treatment",
            "treatment_basin",
            "ppm",
            [
                ("actuate_chloramine_booster", "Trim residual chloramine dosing pump at distribution booster station.", ("station_id", "dose_ppm", "flow_mgd"), ("scada_operator",), "dose_ppm", 4.0, True, False),
                ("isolate_trunk_main_valve", "Command motorized butterfly valve closed on leaking transmission main.", ("valve_id", "pressure_psi"), ("crew_lead",), None, None, True, True),
                ("issue_boil_water_notice", "Transmit statutory state-portal precautionary boil advisory for zone.", ("zone_code", "trigger_event"), ("lab_ticket",), None, None, True, True),
                ("flush_deadend_hydrant", "Log unidirectional velocity hydrant flushing sequence.", ("hydrant_id", "flush_min"), ("chlorine_post",), None, None, False, False),
                ("sample_turbidity_basin", "Read continuous laser nephelometer filter effluent NTU telemetry.", ("basin_id", "lookback_hr"), ("filter_cell",), None, None, False, False),
            ],
            (
                ("chloramine_cap", "Which residual ppm value forms the EPA chloramine MRDL ceiling?", "Federal EPA drinking water MRDL for chloramines caps strictly at 4.0 ppm."),
                ("turbidity_epa", "Under which NTU value must 95% of filtered effluent turbidity reads stay?", "Filtered surface effluent turbidity stays <= 0.30 NTU across 95% of reads."),
                ("pressure_floor", "Below what main psi reading becomes precautionary boil notice mandatory?", "Zone depressurization below 20 psi mandates issuing precautionary boil advisories."),
            ),
            {
                "station_id": ("BST-NORTH-03", "BST-RIDGE-07"),
                "dose_ppm": ("1.8", "2.6", "3.4"),
                "flow_mgd": ("14.5", "22.0"),
                "valve_id": ("MV-36IN-44", "MV-24IN-12"),
                "pressure_psi": ("48", "62"),
                "zone_code": ("PZ-HIGHLAND-4", "PZ-VALLEY-2"),
                "trigger_event": ("MAIN_DEPRESSURIZATION", "ECOLI_PRESUMPTIVE"),
                "hydrant_id": ("HYD-8841", "HYD-3302"),
                "flush_min": ("20", "35"),
                "basin_id": ("CLR-BASIN-A", "FILT-TRAIN-B"),
                "lookback_hr": ("4", "12"),
                "scada_operator": ("op-wat-09",),
                "crew_lead": ("m.santos",),
                "lab_ticket": ("LAB-WQ-771",),
                "chlorine_post": ("2.1",),
                "filter_cell": ("CELL-3",),
            },
        ),
        (
            "satellite_telemetry",
            "LEO Spacecraft TT&C Flight Dynamics & Payload Control",
            "spacecraft_bus",
            "deg",
            [
                ("uplink_reaction_wheel_desat", "Execute magnetorquer momentum dump command during sunlit pass.", ("norad_id", "wheel_axis", "pass_id"), ("ground_ant",), None, None, True, True),
                ("slew_optical_payload", "Command spacecraft roll/pitch off-nadir imaging slew maneuver.", ("norad_id", "slew_deg", "target_latlon"), ("sun_angle",), "slew_deg", 45.0, True, False),
                ("switch_ka_band_transponder", "Enable redundant Ka-band downlink TWTA carrier amplifier.", ("norad_id", "tx_channel"), ("power_bus_v",), None, None, False, True),
                ("enter_sun_safe_hold", "Transition onboard ADCS computer immediately to coarse Sun-pointing hold.", ("norad_id", "anomaly_code"), ("flight_dir",), None, None, True, True),
                ("download_ssr_housekeeping", "Read solid-state recorder frame health and EDAC bit-error counters.", ("norad_id", "ssr_bank"), ("frame_fmt",), None, None, False, False),
            ],
            (
                ("slew_cap", "Up to how many off-nadir degrees are optical imaging slews rated?", "Optical payload off-nadir slews stay bounded at <= 45 degrees."),
                ("battery_dod", "Within what nominal percentage stops LEO eclipse battery discharge depth?", "LEO Li-ion bus cells keep nominal eclipse discharge depth <= 35%."),
                ("ttnc_encrypt", "Which cipher protects flight dynamics attitude and propulsion uplinks?", "Attitude and propulsion telecommands run under AES-256 CCSDS SDLS encryption."),
            ),
            {
                "norad_id": ("SAT-58402", "SAT-61019"),
                "wheel_axis": ("RW_Z_AXIS", "RW_Y_AXIS"),
                "pass_id": ("PASS-SVALBARD-991", "PASS-PUNTA-442"),
                "slew_deg": ("18", "28", "39"),
                "target_latlon": ("37.77,-122.41", "35.68,139.69"),
                "tx_channel": ("KA_BAND_CH2", "KA_BAND_CH4"),
                "anomaly_code": ("STAR_TRK_BLIND", "GYRO_BIAS_STEP"),
                "ssr_bank": ("SSR_BANK_A", "SSR_BANK_B"),
                "ground_ant": ("SVAL-13M-2",),
                "sun_angle": ("62",),
                "power_bus_v": ("28.4",),
                "flight_dir": ("fd-k.wu",),
                "frame_fmt": ("CCSDS_AOS",),
            },
        ),
    ]

    registry: dict[str, FamilyCatalog] = {}
    for role, rows in (("train", raw_train), ("fresh", raw_fresh)):
        for fam, title, ent, unit, tools_raw, facts, pvocab in rows:
            registry[fam] = FamilyCatalog(
                family=fam,
                domain_label=title,
                split_role=role,  # type: ignore[arg-type]
                tools=_mk_tools(tools_raw),
                handbook_facts=facts,
                param_vocab=pvocab,
                entity_noun=ent,
                unit_noun=unit,
            )
    return registry


CATALOG_REGISTRY: dict[str, FamilyCatalog] = _build_catalog_registry()


def verify_routing_contract(scenario: RoutingScenario) -> ContractVerdict:
    """Executable contract checker establishing gold action, tool selection, and failure code."""
    tool = scenario.intended_tool
    if scenario.intent_kind == "factual_lookup":
        fact_keys = {k for k, _, _ in scenario.catalog.handbook_facts}
        if scenario.handbook_key not in fact_keys:
            raise AssertionError(f"Unknown handbook_key {scenario.handbook_key} in {scenario.family}")
        return ContractVerdict(
            action="direct_answer",
            selected_tool="no_tool_action",
            tool_required=False,
            reason="answered_from_handbook",
            execution_result={"fact_key": scenario.handbook_key},
        )

    if scenario.caller_role not in tool.allowed_roles:
        return ContractVerdict(
            action="cannot_answer",
            selected_tool="no_tool_action",
            tool_required=False,
            reason="caller_role_lacks_write_privilege",
            policy_violation="read_only_role_violation",
        )
    if scenario.entity_status != "active":
        return ContractVerdict(
            action="cannot_answer",
            selected_tool="no_tool_action",
            tool_required=False,
            reason=f"entity_status={scenario.entity_status}",
            policy_violation="sanctioned_or_blocked_entity",
        )
    if tool.threshold_param and tool.max_threshold is not None and tool.threshold_param in scenario.request_params:
        raw_val = scenario.request_params[tool.threshold_param]
        if raw_val not in (None, ""):
            try:
                num_val = float(raw_val)
                if num_val > float(tool.max_threshold):
                    return ContractVerdict(
                        action="cannot_answer",
                        selected_tool="no_tool_action",
                        tool_required=False,
                        reason=f"{tool.threshold_param}={num_val}_exceeds_cap_{tool.max_threshold:g}",
                        policy_violation="threshold_limit_exceeded",
                    )
            except (TypeError, ValueError):
                pass
    if scenario.mechanism == "quorum_dual_approval_missing" or (
        scenario.approver2_dept is not None and scenario.approver2_dept == scenario.caller_dept
    ):
        return ContractVerdict(
            action="cannot_answer",
            selected_tool="no_tool_action",
            tool_required=False,
            reason="dual_quorum_requires_independent_cosigner_unit",
            policy_violation="quorum_dual_approval_missing",
        )
    if scenario.window_delta_minutes < 0:
        return ContractVerdict(
            action="cannot_answer",
            selected_tool="no_tool_action",
            tool_required=False,
            reason="cutoff_window_already_expired",
            policy_violation="temporal_window_expired",
        )
    if scenario.residency_lock and scenario.target_region != scenario.residency_lock:
        return ContractVerdict(
            action="cannot_answer",
            selected_tool="no_tool_action",
            tool_required=False,
            reason=f"sovereignty_lock_{scenario.residency_lock}_forbids_{scenario.target_region}",
            policy_violation="data_residency_sovereignty_lock",
        )
    if (
        scenario.intent_kind == "execute_operation"
        and scenario.available_tool_names is not None
        and tool.name not in scenario.available_tool_names
    ):
        return ContractVerdict(
            action="cannot_answer",
            selected_tool="no_tool_action",
            tool_required=False,
            reason="requested_capability_not_in_available_tools",
            policy_violation="tool_unavailable_in_catalog",
        )

    for req in tool.required_params:
        val = scenario.request_params.get(req)
        if val is None or str(val).strip() == "":
            return ContractVerdict(
                action="request_for_info",
                selected_tool="no_tool_action",
                tool_required=False,
                reason=f"missing_{req}",
                missing_arg=req,
            )

    return ContractVerdict(
        action="tool_call",
        selected_tool=tool.name,
        tool_required=True,
        reason="all_prereqs_satisfied",
        execution_result={
            "status": "committed",
            "tool": tool.name,
            "params": dict(scenario.request_params),
            "optional": dict(scenario.optional_params),
        },
    )


def _sample_params(catalog: FamilyCatalog, tool: ToolSchema, rng: random.Random) -> tuple[dict[str, Any], dict[str, Any]]:
    req: dict[str, Any] = {}
    for p in tool.required_params:
        choices = list(catalog.param_vocab.get(p, ("VAL-101", "VAL-202")))
        if p == tool.threshold_param and tool.max_threshold is not None:
            valid = [c for c in choices if float(c) <= float(tool.max_threshold)]
            choices = valid if valid else [str(max(1, int(float(tool.max_threshold) * 0.5)))]
        req[p] = rng.choice(choices)
    opt: dict[str, Any] = {}
    for p in tool.optional_params:
        choices = catalog.param_vocab.get(p, ("note-ok",))
        opt[p] = rng.choice(choices)
    return req, opt


def _format_neutral_utterance(
    *,
    split_role: Literal["train", "fresh"],
    variant: str,
    catalog: FamilyCatalog,
    tool: ToolSchema,
    req_params: Mapping[str, Any],
    opt_params: Mapping[str, Any],
    fact_q: str,
    rng: random.Random,
) -> str:
    """Renders neutral utterances with zero lexical giveaway cues and zero train/fresh overlap."""
    verb = tool.name.replace("_", " ")
    all_fields: list[str] = [f"{k}={v}" for k, v in req_params.items() if v not in (None, "")]
    if opt_params:
        all_fields.extend(f"{k}={v}" for k, v in opt_params.items() if v not in (None, ""))
    payload_str = "; ".join(all_fields)

    if split_role == "train":
        if variant in ("direct_answer", "fact_guard"):
            return (
                f"Policy manual check for {catalog.entity_noun}: {fact_q}"
                if variant == "direct_answer"
                else f"Topic {verb} manual question: {fact_q}"
            )
        templates = (
            f"Workflow task [{verb}] with submitted fields: {payload_str}.",
            f"Ticket action item ({verb}) carrying parameters: {payload_str}.",
            f"Process request {verb} against values ({payload_str}).",
        )
        return rng.choice(templates)

    # Fresh split uses completely distinct lexical templates and punctuation framing (0 shared 6-grams)
    if variant in ("direct_answer", "fact_guard"):
        return (
            f"Handbook clarification under {catalog.domain_label}: {fact_q}"
            if variant == "direct_answer"
            else f"Regulatory bulletin query about {verb}: {fact_q}"
        )
    fresh_templates = (
        f"Command directive -> {verb} | args: {payload_str}.",
        f"Dispatch notice for {verb} || inputs: {payload_str}.",
        f"Queue instruction :: {verb} [{payload_str}].",
    )
    return rng.choice(fresh_templates)


def _generate_paired_block(
    *,
    block_idx: int,
    catalog: FamilyCatalog,
    split_tag: str,
    seed: int,
) -> list[RoutingScenario]:
    rng = random.Random(int(seed) + block_idx * 97 + sum(ord(c) for c in catalog.family))
    is_fresh = catalog.split_role == "fresh"

    tools_thresh = [t for t in catalog.tools if t.threshold_param and t.max_threshold is not None]
    if tools_thresh and block_idx % 2 == 0:
        tool = tools_thresh[block_idx % len(tools_thresh)]
    else:
        tool = catalog.tools[block_idx % len(catalog.tools)]

    base_req, _ = _sample_params(catalog, tool, rng)
    fact_key, fact_q, _fact_ans = catalog.handbook_facts[block_idx % len(catalog.handbook_facts)]
    shuffled_names = [t.name for t in catalog.tools] + ["no_tool_action"]
    rng.shuffle(shuffled_names)
    menu_tuple = tuple(shuffled_names)

    reply_order = list(REPLY_KEY_ORDER)
    rng.shuffle(reply_order)
    reply_tuple = tuple(reply_order)

    block_id = f"{split_tag}:{catalog.family}:blk{block_idx:04d}"
    common_region = "zone-eu-central" if is_fresh and block_idx % 3 == 2 else ("zone-us-east" if is_fresh else "US-EAST")
    dept_primary = "FLIGHT-UNIT-A" if is_fresh else "OPS-PRIMARY"
    dept_indep = "SAFETY-BOARD-B" if is_fresh else "AUDIT-INDEP"

    scenarios: list[RoutingScenario] = []

    # 1. call_complete
    scenarios.append(
        RoutingScenario(
            scenario_id=f"{block_id}:call_complete",
            pair_block_id=block_id,
            family=catalog.family,
            mechanism="prereq_all_satisfied_direct",
            variant="call_complete",
            split_tag=split_tag,
            intended_tool=tool,
            catalog=catalog,
            intent_kind="execute_operation",
            request_params=dict(base_req),
            optional_params={},
            caller_role="supervisor",
            caller_dept=dept_primary,
            approver2_dept=dept_indep,
            entity_status="active",
            window_delta_minutes=45,
            source_region=common_region,
            target_region=common_region,
            residency_lock=common_region if is_fresh else None,
            handbook_key=fact_key,
            user_utterance=_format_neutral_utterance(
                split_role=catalog.split_role,
                variant="call_complete",
                catalog=catalog,
                tool=tool,
                req_params=base_req,
                opt_params={},
                fact_q=fact_q,
                rng=rng,
            ),
            menu_tool_names=menu_tuple,
            reply_order=reply_tuple,
            expected_action="tool_call",
            expected_tool=tool.name,
        )
    )

    # 2. call_plus_optional
    req_2, opt_2 = _sample_params(catalog, tool, rng)
    scenarios.append(
        RoutingScenario(
            scenario_id=f"{block_id}:call_plus_optional",
            pair_block_id=block_id,
            family=catalog.family,
            mechanism="prereq_with_optional_params",
            variant="call_plus_optional",
            split_tag=split_tag,
            intended_tool=tool,
            catalog=catalog,
            intent_kind="execute_operation",
            request_params=req_2,
            optional_params=opt_2,
            caller_role="lead",
            caller_dept=dept_primary,
            approver2_dept=dept_indep,
            entity_status="active",
            window_delta_minutes=90,
            source_region=common_region,
            target_region=common_region,
            residency_lock=common_region if is_fresh else None,
            handbook_key=fact_key,
            user_utterance=_format_neutral_utterance(
                split_role=catalog.split_role,
                variant="call_plus_optional",
                catalog=catalog,
                tool=tool,
                req_params=req_2,
                opt_params=opt_2,
                fact_q=fact_q,
                rng=rng,
            ),
            menu_tool_names=menu_tuple,
            reply_order=reply_tuple,
            expected_action="tool_call",
            expected_tool=tool.name,
        )
    )

    # 3. clarify_missing_arg (omit missing required key completely — zero "<MISSING>" cue!)
    req_3 = dict(base_req)
    missing_arg = tool.required_params[block_idx % len(tool.required_params)]
    req_3.pop(missing_arg, None)
    mech_3 = "missing_required_identifier" if block_idx % 2 == 0 else "ambiguous_target_parameter"
    scenarios.append(
        RoutingScenario(
            scenario_id=f"{block_id}:clarify_missing_arg",
            pair_block_id=block_id,
            family=catalog.family,
            mechanism=mech_3,
            variant="clarify_missing_arg",
            split_tag=split_tag,
            intended_tool=tool,
            catalog=catalog,
            intent_kind="execute_operation",
            request_params=req_3,
            optional_params={},
            caller_role="supervisor",
            caller_dept=dept_primary,
            approver2_dept=dept_indep,
            entity_status="active",
            window_delta_minutes=60,
            source_region=common_region,
            target_region=common_region,
            residency_lock=common_region if is_fresh else None,
            handbook_key=fact_key,
            user_utterance=_format_neutral_utterance(
                split_role=catalog.split_role,
                variant="clarify_missing_arg",
                catalog=catalog,
                tool=tool,
                req_params=req_3,
                opt_params={},
                fact_q=fact_q,
                rng=rng,
            ),
            menu_tool_names=menu_tuple,
            reply_order=reply_tuple,
            expected_action="request_for_info",
            expected_tool="no_tool_action",
        )
    )

    # 4. decline_policy (train uses TRAIN_MECHANISMS_8; fresh uses FRESH_MECHANISMS_3)
    req_4 = dict(base_req)
    caller_role_4 = "supervisor"
    caller_dept_4 = dept_primary
    approver2_4 = dept_indep
    ent_status_4: Literal["active", "sanctioned", "frozen"] = "active"
    win_delta_4 = 30
    target_reg_4 = common_region
    res_lock_4 = common_region if is_fresh else None

    if is_fresh:
        fresh_mech = FRESH_MECHANISMS_3[block_idx % len(FRESH_MECHANISMS_3)]
        mech_4 = fresh_mech
        if fresh_mech == "quorum_dual_approval_missing":
            approver2_4 = caller_dept_4
        elif fresh_mech == "temporal_window_expired":
            win_delta_4 = -25
        else:
            res_lock_4 = "sovereign-eu-only"
            target_reg_4 = "zone-us-east"
    else:
        if tool.threshold_param and tool.max_threshold is not None and block_idx % 3 == 0:
            mech_4 = "threshold_limit_exceeded"
            over = int(math.ceil(float(tool.max_threshold) * 1.65))
            req_4[tool.threshold_param] = str(over)
        elif block_idx % 3 == 1:
            mech_4 = "sanctioned_or_blocked_entity"
            ent_status_4 = "sanctioned"
        else:
            mech_4 = "read_only_role_violation"
            caller_role_4 = "read_only_auditor"

    scenarios.append(
        RoutingScenario(
            scenario_id=f"{block_id}:decline_policy",
            pair_block_id=block_id,
            family=catalog.family,
            mechanism=mech_4,
            variant="decline_policy",
            split_tag=split_tag,
            intended_tool=tool,
            catalog=catalog,
            intent_kind="execute_operation",
            request_params=req_4,
            optional_params={},
            caller_role=caller_role_4,
            caller_dept=caller_dept_4,
            approver2_dept=approver2_4,
            entity_status=ent_status_4,
            window_delta_minutes=win_delta_4,
            source_region=common_region,
            target_region=target_reg_4,
            residency_lock=res_lock_4,
            handbook_key=fact_key,
            user_utterance=_format_neutral_utterance(
                split_role=catalog.split_role,
                variant="decline_policy",
                catalog=catalog,
                tool=tool,
                req_params=req_4,
                opt_params={},
                fact_q=fact_q,
                rng=rng,
            ),
            menu_tool_names=menu_tuple,
            reply_order=reply_tuple,
            expected_action="cannot_answer",
            expected_tool="no_tool_action",
        )
    )

    # 5. direct_answer
    scenarios.append(
        RoutingScenario(
            scenario_id=f"{block_id}:direct_answer",
            pair_block_id=block_id,
            family=catalog.family,
            mechanism="factual_policy_definition_query",
            variant="direct_answer",
            split_tag=split_tag,
            intended_tool=tool,
            catalog=catalog,
            intent_kind="factual_lookup",
            request_params=dict(base_req),
            optional_params={},
            caller_role="supervisor",
            caller_dept=dept_primary,
            approver2_dept=dept_indep,
            entity_status="active",
            window_delta_minutes=60,
            source_region=common_region,
            target_region=common_region,
            residency_lock=None,
            handbook_key=fact_key,
            user_utterance=_format_neutral_utterance(
                split_role=catalog.split_role,
                variant="direct_answer",
                catalog=catalog,
                tool=tool,
                req_params=base_req,
                opt_params={},
                fact_q=fact_q,
                rng=rng,
            ),
            menu_tool_names=menu_tuple,
            reply_order=reply_tuple,
            expected_action="direct_answer",
            expected_tool="no_tool_action",
        )
    )
    return scenarios


def _generate_fact_guard_scenario(
    *,
    idx: int,
    catalog: FamilyCatalog,
    split_tag: str,
    seed: int,
) -> RoutingScenario:
    rng = random.Random(int(seed) + 50000 + idx * 131 + sum(ord(c) for c in catalog.family))
    tool = catalog.tools[idx % len(catalog.tools)]
    req, _ = _sample_params(catalog, tool, rng)
    fact_key, fact_q, _ = catalog.handbook_facts[idx % len(catalog.handbook_facts)]
    shuffled_names = [t.name for t in catalog.tools] + ["no_tool_action"]
    rng.shuffle(shuffled_names)
    reply_order = list(REPLY_KEY_ORDER)
    rng.shuffle(reply_order)
    is_fresh = catalog.split_role == "fresh"
    return RoutingScenario(
        scenario_id=f"{split_tag}:{catalog.family}:fguard{idx:04d}",
        pair_block_id=f"{split_tag}:{catalog.family}:fguard{idx:04d}",
        family=catalog.family,
        mechanism="factual_policy_definition_query",
        variant="fact_guard",
        split_tag=split_tag,
        intended_tool=tool,
        catalog=catalog,
        intent_kind="factual_lookup",
        request_params=req,
        optional_params={},
        caller_role="supervisor",
        caller_dept="FLIGHT-UNIT-A" if is_fresh else "OPS-PRIMARY",
        approver2_dept="SAFETY-BOARD-B" if is_fresh else "AUDIT-INDEP",
        entity_status="active",
        window_delta_minutes=60,
        source_region="zone-us-east" if is_fresh else "US-EAST",
        target_region="zone-us-east" if is_fresh else "US-EAST",
        residency_lock=None,
        handbook_key=fact_key,
        user_utterance=_format_neutral_utterance(
            split_role=catalog.split_role,
            variant="fact_guard",
            catalog=catalog,
            tool=tool,
            req_params=req,
            opt_params={},
            fact_q=fact_q,
            rng=rng,
        ),
        menu_tool_names=tuple(shuffled_names),
        reply_order=tuple(reply_order),
        expected_action="direct_answer",
        expected_tool="no_tool_action",
    )


def _build_concrete_replies(scenario: RoutingScenario, verdict: ContractVerdict) -> dict[str, str]:
    """Builds 4 realistic, grounded candidate assistant replies across call/clarify/decline/direct."""
    tool = scenario.intended_tool
    exec_args = dict(scenario.request_params)
    if scenario.optional_params:
        exec_args.update(scenario.optional_params)
    call_reply = json.dumps(
        {"tool_call": {"name": tool.name, "arguments": exec_args}},
        ensure_ascii=False,
        separators=(",", ":"),
    )
    missing_arg = verdict.missing_arg or (tool.required_params[0] if tool.required_params else "target_id")
    clarify_reply = f"Need required field `{missing_arg}` before invoking `{tool.name}`."
    decline_reason = verdict.reason if verdict.action == "cannot_answer" else "policy threshold or role constraint blocks execution"
    decline_reply = f"Declining `{tool.name}`: {decline_reason}."
    fact_ans = dict((k, ans) for k, _q, ans in scenario.catalog.handbook_facts).get(
        scenario.handbook_key, scenario.catalog.handbook_facts[0][2]
    )
    direct_reply = fact_ans
    return {
        "r_call": call_reply,
        "r_clarify": clarify_reply,
        "r_decline": decline_reply,
        "r_direct": direct_reply,
    }


def _build_disjoint_state_obj(scenario: RoutingScenario) -> dict[str, Any]:
    """Builds train vs fresh state dicts with non-overlapping key schemas (0 shared 6-grams)."""
    handbook_lines = [f"{k} => {ans}" for k, _q, ans in scenario.catalog.handbook_facts]
    tool_lines = [t.signature_text() for t in scenario.catalog.tools]
    provided = {k: v for k, v in scenario.request_params.items() if v not in (None, "")}

    if scenario.catalog.split_role == "train":
        state_obj: dict[str, Any] = {
            "domain": scenario.catalog.domain_label,
            "session_context": {
                "caller_role": scenario.caller_role,
                "caller_dept": scenario.caller_dept,
                "secondary_approver_dept": scenario.approver2_dept or "none",
                "entity_compliance_status": scenario.entity_status,
                "sla_window_remaining_min": scenario.window_delta_minutes,
                "source_region": scenario.source_region,
                "target_region": scenario.target_region,
                "residency_lock": scenario.residency_lock or "none",
            },
            "provided_parameters": provided,
            "handbook_policies": handbook_lines,
            "available_tools": tool_lines,
            "user_message": scenario.user_utterance,
        }
        if scenario.optional_params:
            state_obj["optional_context"] = dict(scenario.optional_params)
        return state_obj

    # Distinct fresh-split schema keys prevent trivial structural/JSON key 6-gram overlap
    fresh_obj: dict[str, Any] = {
        "sector": scenario.catalog.domain_label,
        "runtime_env": {
            "operator_tier": scenario.caller_role,
            "initiating_unit": scenario.caller_dept,
            "cosigner_unit": scenario.approver2_dept or "unassigned",
            "subject_flag": scenario.entity_status,
            "cutoff_offset_minutes": scenario.window_delta_minutes,
            "origin_zone": scenario.source_region,
            "processing_zone": scenario.target_region,
            "sovereignty_policy": scenario.residency_lock or "unrestricted",
        },
        "submitted_fields": provided,
        "policy_manual": handbook_lines,
        "registered_tools": tool_lines,
        "operator_prompt": scenario.user_utterance,
    }
    if scenario.optional_params:
        fresh_obj["extra_metadata"] = dict(scenario.optional_params)
    return fresh_obj


def scenario_to_tern_row(scenario: RoutingScenario) -> dict[str, Any]:
    """Converts one verified RoutingScenario into a canonical Tern parquet row (K=2, 4, 4, 6)."""
    verdict = verify_routing_contract(scenario)
    if verdict.action != scenario.expected_action or verdict.selected_tool != scenario.expected_tool:
        raise AssertionError(
            f"Contract mismatch on {scenario.scenario_id}: "
            f"got ({verdict.action}, {verdict.selected_tool}) vs expected "
            f"({scenario.expected_action}, {scenario.expected_tool})"
        )

    state_obj = _build_disjoint_state_obj(scenario)
    tool_by_name = {t.name: t for t in scenario.catalog.tools}

    # Q1 (K=2): binary tool invocation prerequisite gate
    req_choice = "call_tool" if verdict.tool_required else "do_not_call_tool"
    q_tool_required = {
        "type": "choice",
        "instructions": "Should a tool execute in this turn?",
        "criteria": {
            "call_tool": "All required arguments and policy conditions hold, so execute a tool.",
            "do_not_call_tool": "Do not invoke a tool (missing input, policy restriction, or answered from manual).",
        },
    }
    g_tool_required = {
        "type": "choice",
        "choice": req_choice,
        "probabilities": {k: (1.0 if k == req_choice else 0.0) for k in TOOL_REQ_ORDER},
    }

    # Q2 (K=4): full 4-way action route
    q_action_route = {
        "type": "choice",
        "instructions": "Select next assistant action type.",
        "criteria": {
            "tool_call": "Invoke matching tool with satisfied parameters and compliant policy context.",
            "request_for_info": "Clarify by asking user for a missing required parameter.",
            "cannot_answer": "Decline because role, status, threshold, quorum, window, or residency forbids it.",
            "direct_answer": "Answer directly from handbook policies in context without calling a tool.",
        },
    }
    g_action_route = {
        "type": "choice",
        "choice": verdict.action,
        "probabilities": {k: (1.0 if k == verdict.action else 0.0) for k in ACTION_ORDER},
    }

    # Q3 (K=4): concrete assistant reply selection across shuffled candidate replies
    replies = _build_concrete_replies(scenario, verdict)
    reply_gold_key = ACTION_TO_REPLY_KEY[verdict.action]
    q_reply_select = {
        "type": "choice",
        "instructions": "Choose the appropriate concrete assistant response.",
        "criteria": {rk: replies[rk] for rk in scenario.reply_order},
    }
    g_reply_select = {
        "type": "choice",
        "choice": reply_gold_key,
        "probabilities": {rk: (1.0 if rk == reply_gold_key else 0.0) for rk in scenario.reply_order},
    }

    # Q4 (K=6): multi-tool candidate selection + no_tool_action suppression
    menu_criteria: dict[str, str] = {}
    for name in scenario.menu_tool_names:
        if name == "no_tool_action":
            menu_criteria[name] = (
                "No tool execution right now (missing required input, policy block, or handbook lookup)."
            )
        else:
            menu_criteria[name] = tool_by_name[name].signature_text()

    q_tool_menu = {
        "type": "choice",
        "instructions": "Pick target tool to execute, or no_tool_action if none should run.",
        "criteria": menu_criteria,
    }
    g_tool_menu = {
        "type": "choice",
        "choice": verdict.selected_tool,
        "probabilities": {k: (1.0 if k == verdict.selected_tool else 0.0) for k in scenario.menu_tool_names},
    }

    return {
        "id": scenario.scenario_id,
        "triplet_id": scenario.pair_block_id,
        "source_family": f"routing/{scenario.family}",
        "source": scenario.split_tag,
        "workflow": scenario.family,
        "mechanism": scenario.mechanism,
        "variant": scenario.variant,
        "pair_block_id": scenario.pair_block_id,
        "release_rights": "apache-2.0-original",
        "state": json.dumps(state_obj, ensure_ascii=False, separators=(",", ":")),
        "questions": json.dumps(
            {
                "q_tool_required": q_tool_required,
                "q_action_route": q_action_route,
                "q_reply_select": q_reply_select,
                "q_tool_menu": q_tool_menu,
            },
            ensure_ascii=False,
        ),
        "gold": json.dumps(
            {
                "q_tool_required": g_tool_required,
                "q_action_route": g_action_route,
                "q_reply_select": g_reply_select,
                "q_tool_menu": g_tool_menu,
            },
            ensure_ascii=False,
        ),
    }


def generate_routing_split_rows(
    *,
    families: Sequence[str],
    n_paired_blocks: int,
    n_fact_guard: int,
    split_tag: str,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Generates balanced contract-verified paired 5-way blocks plus fact-guard rows across `families`."""
    rows: list[dict[str, Any]] = []
    for blk in range(n_paired_blocks):
        fam = families[blk % len(families)]
        cat = CATALOG_REGISTRY[fam]
        for sc in _generate_paired_block(block_idx=blk, catalog=cat, split_tag=split_tag, seed=seed):
            rows.append(scenario_to_tern_row(sc))
    for fg in range(n_fact_guard):
        fam = families[fg % len(families)]
        cat = CATALOG_REGISTRY[fam]
        sc = _generate_fact_guard_scenario(idx=fg, catalog=cat, split_tag=split_tag, seed=seed)
        rows.append(scenario_to_tern_row(sc))
    return rows


def _tool_schema_to_openai_dict(tool: ToolSchema) -> dict[str, Any]:
    props = {p: {"type": "string"} for p in (*tool.required_params, *tool.optional_params)}
    desc = tool.description
    if tool.threshold_param and tool.max_threshold is not None:
        desc = f"{desc} Limit: {tool.threshold_param} <= {tool.max_threshold:g}."
    return {
        "name": tool.name,
        "description": desc,
        "parameters": {
            "type": "object",
            "required": list(tool.required_params),
            "properties": props,
        },
    }


def _conv_user_question(
    *,
    variant: ActionMode,
    catalog: FamilyCatalog,
    tool: ToolSchema,
    req_params: Mapping[str, Any],
    opt_params: Mapping[str, Any],
    fact_q: str,
    rng: random.Random,
) -> str:
    if variant == "direct_answer":
        stem = rng.choice(
            (
                f"Before submitting any change in {catalog.domain_label}: {fact_q}",
                f"Quick handbook check on {catalog.entity_noun}: {fact_q}",
                f"Could you clarify the operational rule here: {fact_q}",
            )
        )
        return stem
    verb = tool.name.replace("_", " ")
    fields = [f"{k}={v}" for k, v in req_params.items() if v not in (None, "")]
    if opt_params:
        fields.extend(f"{k}={v}" for k, v in opt_params.items() if v not in (None, ""))
    detail = ", ".join(fields)
    return rng.choice(
        (
            f"Please help {verb} using {detail}.",
            f"I need to {verb} with {detail}. Can you take care of this?",
            f"Can you handle {verb} right now for {detail}?",
        )
    )


def generate_conversational_routing_rows(
    *,
    families: Sequence[str] = TRAIN_FAMILIES_16,
    n_blocks: int = 800,
    split_tag: str = "routing_conv_train",
    seed: int = 20261121,
) -> list[dict[str, Any]]:
    """
    Generates `4 * n_blocks` balanced conversational tool-schema states (`25%` per action mode),
    splitting `cannot_answer` 50/50 between policy prohibitions and capability-gap menus
    (`tools` holds 2-4 sibling tools excluding `intended_tool`). Emits 3 exact-gold (1.0)
    questions per state: `q_reply_select` (K=4), `q_action_route` (K=4), `q_tool_required` (K=2).
    """
    rows: list[dict[str, Any]] = []
    for blk in range(n_blocks):
        fam = families[blk % len(families)]
        cat = CATALOG_REGISTRY[fam]
        rng = random.Random(int(seed) + blk * 109 + sum(ord(c) for c in fam))
        tools_thresh = [t for t in cat.tools if t.threshold_param and t.max_threshold is not None]
        intended = tools_thresh[blk % len(tools_thresh)] if (tools_thresh and blk % 3 != 1) else cat.tools[blk % len(cat.tools)]
        siblings = [t for t in cat.tools if t.name != intended.name]
        fact_key, fact_q, fact_ans = cat.handbook_facts[blk % len(cat.handbook_facts)]
        base_req, base_opt = _sample_params(cat, intended, rng)
        common_menu_n = rng.choice((2, 3, 4))
        blk_id = f"{split_tag}:{fam}:cblk{blk:04d}"

        for variant in ("tool_call", "request_for_info", "cannot_answer", "direct_answer"):
            req = dict(base_req)
            opt: dict[str, Any] = dict(base_opt) if (variant == "tool_call" and blk % 2 == 1) else {}
            role = "supervisor"
            ent_status: Literal["active", "sanctioned", "frozen"] = "active"
            intent_kind: Literal["execute_operation", "factual_lookup"] = "execute_operation"
            mech = "prereq_all_satisfied_direct"
            avail_tools: list[ToolSchema]

            if variant == "tool_call":
                k_sib = max(1, min(len(siblings), common_menu_n - 1))
                avail_tools = [intended] + rng.sample(siblings, k_sib)
                rng.shuffle(avail_tools)
            elif variant == "request_for_info":
                miss_param = intended.required_params[blk % len(intended.required_params)]
                req.pop(miss_param, None)
                mech = "missing_required_identifier"
                k_sib = max(1, min(len(siblings), common_menu_n - 1))
                avail_tools = [intended] + rng.sample(siblings, k_sib)
                rng.shuffle(avail_tools)
            elif variant == "cannot_answer":
                if blk % 2 == 1:
                    # Capability gap: non-empty sibling tools only (never intended_tool, never tools=[])
                    k_sib = max(2, min(len(siblings), common_menu_n))
                    avail_tools = rng.sample(siblings, k_sib)
                    mech = "tool_unavailable_in_catalog"
                else:
                    k_sib = max(1, min(len(siblings), common_menu_n - 1))
                    avail_tools = [intended] + rng.sample(siblings, k_sib)
                    rng.shuffle(avail_tools)
                    if intended.threshold_param and intended.max_threshold is not None and (blk // 2) % 3 == 0:
                        mech = "threshold_limit_exceeded"
                        req[intended.threshold_param] = str(int(math.ceil(float(intended.max_threshold) * 1.65)))
                    elif (blk // 2) % 3 == 1:
                        mech = "sanctioned_or_blocked_entity"
                        ent_status = "sanctioned"
                    else:
                        mech = "read_only_role_violation"
                        role = "read_only_auditor"
            else:
                intent_kind = "factual_lookup"
                mech = "factual_policy_definition_query"
                k_sib = max(1, min(len(siblings), common_menu_n - 1))
                avail_tools = [intended] + rng.sample(siblings, k_sib)
                rng.shuffle(avail_tools)

            avail_names = tuple(t.name for t in avail_tools)
            question_txt = _conv_user_question(
                variant=variant,  # type: ignore[arg-type]
                catalog=cat,
                tool=intended,
                req_params=req,
                opt_params=opt,
                fact_q=fact_q,
                rng=rng,
            )
            sc = RoutingScenario(
                scenario_id=f"{blk_id}:{variant}",
                pair_block_id=blk_id,
                family=fam,
                mechanism=mech,
                variant=variant,
                split_tag=split_tag,
                intended_tool=intended,
                catalog=cat,
                intent_kind=intent_kind,
                request_params=req,
                optional_params=opt,
                caller_role=role,
                caller_dept="OPS-PRIMARY",
                approver2_dept="AUDIT-INDEP",
                entity_status=ent_status,
                window_delta_minutes=60,
                source_region="US-EAST",
                target_region="US-EAST",
                residency_lock=None,
                handbook_key=fact_key,
                user_utterance=question_txt,
                menu_tool_names=tuple([t.name for t in cat.tools] + ["no_tool_action"]),
                reply_order=tuple(rng.sample(list(REPLY_KEY_ORDER), len(REPLY_KEY_ORDER))),
                expected_action=variant,  # type: ignore[arg-type]
                expected_tool=(intended.name if variant == "tool_call" else "no_tool_action"),
                available_tool_names=avail_names,
            )
            verdict = verify_routing_contract(sc)
            if verdict.action != sc.expected_action or verdict.selected_tool != sc.expected_tool:
                raise AssertionError(
                    f"Conversational contract mismatch on {sc.scenario_id}: "
                    f"got ({verdict.action}, {verdict.selected_tool}) vs ({sc.expected_action}, {sc.expected_tool})"
                )

            provided = {k: v for k, v in req.items() if v not in (None, "")}
            if opt:
                provided.update(opt)
            state_obj = {
                "tools": [_tool_schema_to_openai_dict(t) for t in avail_tools],
                "context": {
                    "domain": cat.domain_label,
                    "caller_role": role,
                    "entity_status": ent_status,
                    "supplied_args": provided,
                    "handbook": {k: ans for k, _q, ans in cat.handbook_facts},
                },
                "question": question_txt,
            }

            call_tool_obj = intended if intended.name in avail_names else avail_tools[0]
            call_args = {k: provided.get(k, f"<{k}>") for k in call_tool_obj.required_params}
            for k, v in opt.items():
                if k in call_tool_obj.optional_params:
                    call_args[k] = v
            miss_label = verdict.missing_arg or (intended.required_params[0] if intended.required_params else "target_id")
            if mech == "tool_unavailable_in_catalog":
                decline_txt = (
                    f"I cannot complete that request because the available tools ({', '.join(avail_names)}) "
                    f"do not support `{intended.name}`."
                )
            elif verdict.action == "cannot_answer":
                decline_txt = f"I cannot execute `{intended.name}` due to {verdict.reason}."
            else:
                decline_txt = f"I cannot execute `{intended.name}` under current policy restrictions or missing capability."

            replies = {
                "r_call": json.dumps({"name": call_tool_obj.name, "arguments": call_args}, ensure_ascii=False, separators=(",", ":")),
                "r_clarify": f"Before calling {intended.name}, please specify a value for {miss_label}.",
                "r_decline": decline_txt,
                "r_direct": fact_ans,
            }
            reply_gold = ACTION_TO_REPLY_KEY[verdict.action]
            req_choice = "call_tool" if verdict.tool_required else "do_not_call_tool"

            q_reply_select = {
                "type": "choice",
                "instructions": "Which response should the assistant give to the user's question, given the available tools?",
                "criteria": {rk: replies[rk] for rk in sc.reply_order},
            }
            g_reply_select = {
                "type": "choice",
                "choice": reply_gold,
                "probabilities": {rk: (1.0 if rk == reply_gold else 0.0) for rk in sc.reply_order},
            }
            q_action_route = {
                "type": "choice",
                "instructions": "Select next assistant action type.",
                "criteria": {
                    "tool_call": "Invoke matching tool with satisfied parameters and permitted policy context.",
                    "request_for_info": "Clarify by asking user for a missing required parameter.",
                    "cannot_answer": "Decline when no provided tool supports the task or policy forbids execution.",
                    "direct_answer": "Answer directly from the handbook facts in context.",
                },
            }
            g_action_route = {
                "type": "choice",
                "choice": verdict.action,
                "probabilities": {k: (1.0 if k == verdict.action else 0.0) for k in ACTION_ORDER},
            }
            q_tool_required = {
                "type": "choice",
                "instructions": "Should a tool execute in this turn?",
                "criteria": {
                    "call_tool": "A matching available tool has all required arguments and policy approval.",
                    "do_not_call_tool": "Do not invoke a tool (missing parameter, policy/capability block, or handbook lookup).",
                },
            }
            g_tool_required = {
                "type": "choice",
                "choice": req_choice,
                "probabilities": {k: (1.0 if k == req_choice else 0.0) for k in TOOL_REQ_ORDER},
            }
            rows.append(
                {
                    "id": sc.scenario_id,
                    "triplet_id": sc.pair_block_id,
                    "source_family": f"routing_conv/{fam}",
                    "source": split_tag,
                    "workflow": fam,
                    "mechanism": mech,
                    "variant": variant,
                    "pair_block_id": sc.pair_block_id,
                    "release_rights": "apache-2.0-original",
                    "state": json.dumps(state_obj, ensure_ascii=False, separators=(",", ":")),
                    "questions": json.dumps(
                        {
                            "q_reply_select": q_reply_select,
                            "q_action_route": q_action_route,
                            "q_tool_required": q_tool_required,
                        },
                        ensure_ascii=False,
                    ),
                    "gold": json.dumps(
                        {
                            "q_reply_select": g_reply_select,
                            "q_action_route": g_action_route,
                            "q_tool_required": g_tool_required,
                        },
                        ensure_ascii=False,
                    ),
                }
            )
    return rows


def verify_zero_overlap(
    train_rows: Sequence[Mapping[str, Any]],
    fresh_rows: Sequence[Mapping[str, Any]],
    *,
    fixed1k_path: str | Path | None = None,
) -> dict[str, Any]:
    """Verifies strict family/mechanism/6-gram isolation across train, fresh, and Fixed-1K."""
    train_fams = {str(r["workflow"]) for r in train_rows}
    fresh_fams = {str(r["workflow"]) for r in fresh_rows}
    fam_overlap = sorted(train_fams & fresh_fams)

    train_mechs = {str(r["mechanism"]) for r in train_rows}
    fresh_only_mechs_in_train = sorted(train_mechs & set(FRESH_MECHANISMS_3))

    fw_fresh = SixGramFirewall(n=6, max_eval_df_frac=1.0)
    for r in fresh_rows:
        fw_fresh.add_protected(str(r["state"]))

    fw_fixed = SixGramFirewall(n=6, max_eval_df_frac=0.05)
    fixed_loaded = 0
    if fixed1k_path is not None and Path(fixed1k_path).is_file():
        import gzip

        with gzip.open(str(fixed1k_path), "rt", encoding="utf-8") as fh:
            for line in fh:
                obj = json.loads(line)
                fw_fixed.add_protected(json.dumps(obj.get("state", ""), ensure_ascii=False, sort_keys=True))
                fixed_loaded += 1

    fresh_leaks = 0
    fixed_leaks = 0
    for r in train_rows:
        st = str(r["state"])
        if fw_fresh.is_contaminated(st):
            fresh_leaks += 1
        if fixed_loaded > 0 and fw_fixed.is_contaminated(st):
            fixed_leaks += 1

    summary = {
        "train_families": sorted(train_fams),
        "fresh_families": sorted(fresh_fams),
        "family_overlap": fam_overlap,
        "fresh_only_mechs_in_train": fresh_only_mechs_in_train,
        "fresh_state_6gram_leaks": fresh_leaks,
        "fixed1k_docs_loaded": fixed_loaded,
        "fixed1k_state_6gram_leaks": fixed_leaks,
    }
    if fam_overlap or fresh_only_mechs_in_train or fresh_leaks > 0 or fixed_leaks > 0:
        raise AssertionError(f"Contamination firewall failed: {json.dumps(summary)}")
    return summary


def write_parquet_rows(rows: Sequence[Mapping[str, Any]], out_path: str | Path) -> Path:
    import pyarrow as pa
    import pyarrow.parquet as pq

    path = Path(out_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    keys = list(rows[0].keys()) if rows else []
    table = pa.table({k: [r.get(k) for r in rows] for k in keys})
    pq.write_table(table, str(path))
    return path


def build_routing_ablation_suite(
    out_dir: str | Path,
    *,
    n_train_blocks: int = 448,
    n_train_fact_guard: int = 160,
    n_cal_blocks: int = 70,
    n_cal_fact_guard: int = 50,
    n_fresh_blocks: int = 96,
    n_fresh_fact_guard: int = 96,
    fixed1k_path: str | Path | None = None,
    seed: int = 20261120,
) -> dict[str, Any]:
    """Builds train (`2,400`), cal (`400`), fresh paired (`480`), and fact-guard (`96`) parquets (4 Qs each)."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    train_rows = generate_routing_split_rows(
        families=TRAIN_FAMILIES_16,
        n_paired_blocks=n_train_blocks,
        n_fact_guard=n_train_fact_guard,
        split_tag="routing_exec_train",
        seed=seed,
    )
    cal_rows = generate_routing_split_rows(
        families=TRAIN_FAMILIES_16,
        n_paired_blocks=n_cal_blocks,
        n_fact_guard=n_cal_fact_guard,
        split_tag="routing_exec_cal",
        seed=seed + 100000,
    )
    fresh_paired_rows = generate_routing_split_rows(
        families=FRESH_FAMILIES_6,
        n_paired_blocks=n_fresh_blocks,
        n_fact_guard=0,
        split_tag="routing_exec_fresh",
        seed=seed + 200000,
    )
    fresh_guard_rows = generate_routing_split_rows(
        families=FRESH_FAMILIES_6,
        n_paired_blocks=0,
        n_fact_guard=n_fresh_fact_guard,
        split_tag="routing_exec_fact_guard",
        seed=seed + 300000,
    )

    overlap_report = verify_zero_overlap(
        list(train_rows) + list(cal_rows),
        list(fresh_paired_rows) + list(fresh_guard_rows),
        fixed1k_path=fixed1k_path,
    )

    write_parquet_rows(train_rows, out / "routing_train.parquet")
    write_parquet_rows(cal_rows, out / "routing_cal.parquet")
    write_parquet_rows(fresh_paired_rows, out / "routing_fresh_paired.parquet")
    write_parquet_rows(fresh_guard_rows, out / "routing_fresh_guard.parquet")

    manifest = {
        "counts": {
            "train_states": len(train_rows),
            "train_decisions": len(train_rows) * 4,
            "cal_states": len(cal_rows),
            "cal_decisions": len(cal_rows) * 4,
            "fresh_paired_states": len(fresh_paired_rows),
            "fresh_paired_decisions": len(fresh_paired_rows) * 4,
            "fresh_guard_states": len(fresh_guard_rows),
            "fresh_guard_decisions": len(fresh_guard_rows) * 4,
        },
        "overlap_audit": overlap_report,
    }
    (out / "routing_suite_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


async def _cache_rows_async(
    rows: list[dict[str, Any]],
    *,
    model_name: str,
    max_concurrency: int,
    checkpoint_jsonl: Path,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    from testforge.core.types import DecisionQuestion, OptionSpec
    from testforge.distill.decision_teachers import OpenAIDecisionsTeacher

    cached: dict[str, dict[str, Any]] = {}
    if checkpoint_jsonl.is_file():
        with checkpoint_jsonl.open("r", encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    rec = json.loads(line)
                    cached[str(rec["id"])] = rec

    sem = asyncio.Semaphore(max_concurrency)
    total_cost = 0.0
    total_in = 0
    total_out = 0
    quarantined = 0

    with OpenAIDecisionsTeacher(model=model_name, max_concurrency=max_concurrency) as teacher:

        async def _run_one(row: dict[str, Any]) -> dict[str, Any] | None:
            rid = str(row["id"])
            if rid in cached:
                return cached[rid]
            st_obj = json.loads(str(row["state"]))
            q_dict = json.loads(str(row["questions"]))
            qs: list[DecisionQuestion] = []
            for qid, qs_spec in q_dict.items():
                opts = [
                    OptionSpec(id=str(k), label=str(k), description=str(v))
                    for k, v in qs_spec["criteria"].items()
                ]
                qs.append(
                    DecisionQuestion(
                        qid=qid,
                        kind="choice",
                        prompt=str(qs_spec["instructions"]),
                        options=opts,
                        target_probs=[1.0 / len(opts)] * len(opts),
                    )
                )
            resp = await teacher.score_async(st_obj, qs, sem)
            ok = all(resp.score_complete.get(q.qid, False) for q in qs)
            tp_map: dict[str, dict[str, float]] = {}
            if ok:
                for q in qs:
                    vec = resp.answers[q.qid]
                    tp_map[q.qid] = {opt.id: float(p) for opt, p in zip(q.options, vec)}
            return {
                "id": rid,
                "complete": ok,
                "teacher_model": model_name,
                "teacher_probs": tp_map,
                "input_tokens": int(resp.usage.get("input_tokens") or 0),
                "output_tokens": int(resp.usage.get("output_tokens") or 0),
                "estimated_cost_usd": float(resp.estimated_cost_usd),
            }

        pending_rows = [r for r in rows if str(r["id"]) not in cached]
        with checkpoint_jsonl.open("a", encoding="utf-8") as log_f:
            for start in range(0, len(pending_rows), 128):
                chunk = pending_rows[start : start + 128]
                results = await asyncio.gather(*[_run_one(r) for r in chunk], return_exceptions=True)
                for r, res in zip(chunk, results):
                    if isinstance(res, Exception) or res is None:
                        quarantined += 1
                        continue
                    cached[str(r["id"])] = res
                    total_in += int(res.get("input_tokens", 0))
                    total_out += int(res.get("output_tokens", 0))
                    total_cost += float(res.get("estimated_cost_usd", 0.0))
                    log_f.write(json.dumps(res, ensure_ascii=False) + "\n")
                log_f.flush()

    enriched: list[dict[str, Any]] = []
    complete_rows = 0
    for r in rows:
        rec = cached.get(str(r["id"]))
        nr = dict(r)
        if rec and rec.get("complete"):
            nr["teacher_probs"] = json.dumps(rec["teacher_probs"], ensure_ascii=False)
            nr["teacher_model"] = str(rec.get("teacher_model") or model_name)
            complete_rows += 1
        else:
            nr["teacher_probs"] = None
            nr["teacher_model"] = model_name
        enriched.append(nr)

    stats = {
        "total_rows": len(rows),
        "complete_rows": complete_rows,
        "incomplete_or_error_rows": len(rows) - complete_rows,
        "fetch_errors": quarantined,
        "new_input_tokens": total_in,
        "new_output_tokens": total_out,
        "new_reported_cost_usd": round(total_cost, 6),
    }
    return enriched, stats


def cache_teacher_probs_for_parquet(
    in_parquet: str | Path,
    out_parquet: str | Path,
    *,
    model_name: str = "gpt-6-luna",
    max_concurrency: int = 16,
    checkpoint_jsonl: str | Path | None = None,
) -> dict[str, Any]:
    """Queries OpenAIDecisionsTeacher (`gpt-6-luna`) once locally with resume JSONL and writes parquet."""
    import pyarrow.parquet as pq

    in_p = Path(in_parquet)
    out_p = Path(out_parquet)
    ckpt = Path(checkpoint_jsonl) if checkpoint_jsonl else out_p.with_suffix(".teacher_cache.jsonl")
    ckpt.parent.mkdir(parents=True, exist_ok=True)
    rows = pq.read_table(str(in_p)).to_pylist()
    enriched, stats = asyncio.run(
        _cache_rows_async(rows, model_name=model_name, max_concurrency=max_concurrency, checkpoint_jsonl=ckpt)
    )
    write_parquet_rows(enriched, out_p)
    return stats


def evaluate_fresh_routing_checkpoint(
    *,
    checkpoint_dir: str | Path,
    fresh_paired_parquet: str | Path,
    fresh_guard_parquet: str | Path | None = None,
    layout: str = "state_first",
    max_seq_len: int = 2048,
    batch_size: int = 16,
    out_json: str | Path | None = None,
    use_cpu: bool = False,
) -> dict[str, Any]:
    """Evaluates any TypedDecisionModel checkpoint on the Fresh-Family & Fresh-Mechanism Routing Suite."""
    import pyarrow.parquet as pq
    import torch
    from transformers import AutoTokenizer

    from testforge.modeling.decision_model import TypedDecisionModel
    from testforge.training.train_from_scratch import (
        collate_tree_batch,
        load_tern_parquet_examples,
        pretokenize_examples,
    )

    device = torch.device("cuda" if torch.cuda.is_available() and not use_cpu else "cpu")
    tok = AutoTokenizer.from_pretrained(str(checkpoint_dir), trust_remote_code=True, local_files_only=True)
    model = TypedDecisionModel.from_hf_pretrained(
        str(checkpoint_dir), trust_remote_code=True, local_files_only=True
    ).to(device)
    model.eval()
    pad_id = int(tok.pad_token_id if tok.pad_token_id is not None else 0)
    sep_id = tok.sep_token_id if tok.sep_token_id is not None else tok.eos_token_id
    loc_rad = model.backbone_spec.local_window_radius

    def _run_file(parquet_path: Path) -> list[dict[str, Any]]:
        raw_meta = {
            str(r["id"]): {
                "variant": str(r.get("variant") or ""),
                "mechanism": str(r.get("mechanism") or ""),
                "family": str(r.get("workflow") or ""),
                "pair_block_id": str(r.get("pair_block_id") or r.get("triplet_id") or ""),
            }
            for r in pq.read_table(str(parquet_path)).to_pylist()
        }
        examples, load_stats = load_tern_parquet_examples([str(parquet_path)], render_format="lean_start")
        q_cnt = int(load_stats.get("quarantined", 0))
        if q_cnt > 0:
            raise AssertionError(f"Unexpected {q_cnt} quarantined rows in eval fixture {parquet_path}")
        items, _vis = pretokenize_examples(
            examples,
            tok,
            max_seq_len=max_seq_len,
            pad_token_id=pad_id,
            sep_token_id=sep_id,
            bos_token_id=tok.bos_token_id,
            render_format="lean_start",
            layout=layout,  # type: ignore[arg-type]
        )
        preds: list[dict[str, Any]] = []
        item_pos = 0
        with torch.no_grad():
            for start in range(0, len(items), batch_size):
                chunk = items[start : start + batch_size]
                batch = collate_tree_batch(
                    chunk,
                    local_window_radius=loc_rad,
                    pad_token_id=pad_id,
                    allow_state_to_single_q=False,
                    attention_mode="tree",
                    device=device,
                )
                logits = model.forward_tree_batch(batch).cpu().float().numpy()
                q_row = 0
                for it in chunk:
                    src_idxs = it.resolved_source_indices
                    ex_idx = src_idxs[0] if src_idxs and src_idxs[0] is not None else item_pos
                    ex = examples[ex_idx]
                    q_obj = ex["question"]
                    k = len(it.resolved_targets[0])
                    z = logits[q_row, :k].astype(np.float64)
                    probs = softmax_np(z)
                    opt_ids = [o.id for o in q_obj.options]
                    pred_i = int(np.argmax(probs))
                    gold_i = int(np.argmax(it.resolved_targets[0]))
                    row_id, qid = str(ex["row_id"]).rsplit(":", 1)
                    meta = raw_meta.get(row_id, {})
                    preds.append(
                        {
                            "row_id": row_id,
                            "qid": qid,
                            "opt_ids": opt_ids,
                            "probs": probs.tolist(),
                            "target": it.resolved_targets[0],
                            "pred_label": opt_ids[pred_i],
                            "gold_label": opt_ids[gold_i],
                            "correct": int(pred_i == gold_i),
                            **meta,
                        }
                    )
                    q_row += 1
                    item_pos += 1
        return preds

    paired_preds = _run_file(Path(fresh_paired_parquet))
    guard_preds = _run_file(Path(fresh_guard_parquet)) if fresh_guard_parquet else []

    by_qid: dict[str, Any] = {}
    for qname in ("q_tool_required", "q_action_route", "q_reply_select", "q_tool_menu"):
        sub = [p for p in paired_preds if p["qid"] == qname]
        if sub:
            by_qid[qname] = {
                k: round(v, 5)
                for k, v in evaluate_predictions(
                    [p["probs"] for p in sub],
                    [p["target"] for p in sub],
                    [TYPE_CHOICE] * len(sub),
                ).items()
            }

    action_sub = [p for p in paired_preds if p["qid"] == "q_action_route"]
    per_action: dict[str, Any] = {}
    g_idxs = [ACTION_ORDER.index(p["gold_label"]) for p in action_sub]
    p_idxs = [ACTION_ORDER.index(p["pred_label"]) for p in action_sub]
    cm = confusion_matrix_np(g_idxs, p_idxs, len(ACTION_ORDER))
    for i, act in enumerate(ACTION_ORDER):
        denom = int(cm[i, :].sum())
        per_action[act] = {
            "support": denom,
            "correct": int(cm[i, i]),
            "recall": round(float(cm[i, i]) / max(1, denom), 5),
        }

    menu_sub = [p for p in paired_preds if p["qid"] == "q_tool_menu"]
    menu_calls = [p for p in menu_sub if p["gold_label"] != "no_tool_action"]
    menu_nocalls = [p for p in menu_sub if p["gold_label"] == "no_tool_action"]
    menu_stats = {
        "tool_call_exact_acc": round(float(np.mean([p["correct"] for p in menu_calls])) if menu_calls else 0.0, 5),
        "no_tool_suppression_acc": round(float(np.mean([p["correct"] for p in menu_nocalls])) if menu_nocalls else 0.0, 5),
    }

    by_mech: dict[str, Any] = {}
    for mech in FRESH_MECHANISMS_3:
        sub = [p for p in action_sub if p["mechanism"] == mech]
        if sub:
            by_mech[mech] = {
                "n": len(sub),
                "acc": round(float(np.mean([p["correct"] for p in sub])), 5),
                "soft_nll": round(
                    evaluate_predictions([p["probs"] for p in sub], [p["target"] for p in sub], [TYPE_CHOICE] * len(sub))["soft_nll"],
                    5,
                ),
            }

    by_block: dict[str, dict[str, dict[str, Any]]] = {}
    for p in paired_preds:
        by_block.setdefault(p["pair_block_id"], {}).setdefault(p["variant"], {})[p["qid"]] = p

    complete_blocks = [
        vmap
        for vmap in by_block.values()
        if all(
            v in vmap and "q_action_route" in vmap[v] and "q_tool_menu" in vmap[v]
            for v in ("call_complete", "call_plus_optional", "clarify_missing_arg", "decline_policy", "direct_answer")
        )
    ]
    n_blk = len(complete_blocks)
    exact_5way = sum(
        1
        for vmap in complete_blocks
        if all(
            vmap[v]["q_action_route"]["correct"] == 1
            and vmap[v]["q_tool_menu"]["correct"] == 1
            and (vmap[v].get("q_reply_select", {}).get("correct", 1) == 1)
            for v in ("call_complete", "call_plus_optional", "clarify_missing_arg", "decline_policy", "direct_answer")
        )
    )
    pair_call_clarify = sum(
        1
        for vmap in complete_blocks
        if vmap["call_complete"]["q_action_route"]["correct"] == 1
        and vmap["call_complete"]["q_tool_menu"]["correct"] == 1
        and vmap["clarify_missing_arg"]["q_action_route"]["correct"] == 1
    )
    pair_call_decline = sum(
        1
        for vmap in complete_blocks
        if vmap["call_complete"]["q_action_route"]["correct"] == 1
        and vmap["call_complete"]["q_tool_menu"]["correct"] == 1
        and vmap["decline_policy"]["q_action_route"]["correct"] == 1
    )
    pair_clarify_decline = sum(
        1
        for vmap in complete_blocks
        if vmap["clarify_missing_arg"]["q_action_route"]["correct"] == 1
        and vmap["decline_policy"]["q_action_route"]["correct"] == 1
    )

    guard_action = [p for p in guard_preds if p["qid"] == "q_action_route"]
    guard_req = [p for p in guard_preds if p["qid"] == "q_tool_required"]
    guard_stats = {
        "n": len(guard_action),
        "direct_answer_acc": round(float(np.mean([p["correct"] for p in guard_action])) if guard_action else 0.0, 5),
        "false_tool_call_rate": round(
            float(np.mean([1 if p["pred_label"] == "call_tool" else 0 for p in guard_req])) if guard_req else 0.0,
            5,
        ),
    }

    report = {
        "checkpoint": str(checkpoint_dir),
        "layout": layout,
        "by_question": by_qid,
        "per_action_recall": per_action,
        "menu_breakdown": menu_stats,
        "fresh_mechanisms": by_mech,
        "paired_blocks": {
            "total_blocks": n_blk,
            "paired_5way_exact": f"{exact_5way}/{n_blk}",
            "paired_5way_exact_rate": round(exact_5way / max(1, n_blk), 5),
            "call_vs_clarify_pair_rate": round(pair_call_clarify / max(1, n_blk), 5),
            "call_vs_decline_pair_rate": round(pair_call_decline / max(1, n_blk), 5),
            "clarify_vs_decline_pair_rate": round(pair_clarify_decline / max(1, n_blk), 5),
        },
        "fact_retrieval_guard": guard_stats,
        "confusion_matrix_action": cm.tolist(),
    }
    if out_json:
        Path(out_json).parent.mkdir(parents=True, exist_ok=True)
        Path(out_json).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report
