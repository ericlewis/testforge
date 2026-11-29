"""Domain-disjoint counterfactual training pack for resolved-fact joins, missing keys, and conflicts."""

from __future__ import annotations

import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

from testforge.fact_join import JoinHop, join_prose_evidence, join_structured_facts


@dataclass(frozen=True)
class DomainSpec:
    domain: str
    root_table: str
    root_key: str
    root_label: str
    fk_field: str
    mid_table: str
    mid_key: str
    mid_label: str
    event_table: str
    question: str
    options: tuple[tuple[str, str], tuple[str, str], tuple[str, str]]
    status_a: str
    status_b: str
    action_a: str
    action_b: str
    action_escalate: str
    prose_a: str
    prose_b: str
    prose_old: str


DOMAIN_SPECS: tuple[DomainSpec, ...] = (
    DomainSpec(
        domain="warranty_claim",
        root_table="customers",
        root_key="customer_id",
        root_label="customer",
        fk_field="claim_id",
        mid_table="claims",
        mid_key="claim_id",
        mid_label="claim",
        event_table="inspection_logs",
        question="Which warranty disposition matches policy?",
        options=(
            ("approve_replacement", "Approve replacement unit because latest inspection confirmed a manufacturing defect."),
            ("deny_claim", "Deny warranty claim because latest inspection found physical misuse outside coverage."),
            ("escalate_warranty", "Escalate claim due to missing claim linkage or conflicting inspection findings."),
        ),
        status_a="defect_confirmed",
        status_b="misuse_detected",
        action_a="approve_replacement",
        action_b="deny_claim",
        action_escalate="escalate_warranty",
        prose_a="Certified tech inspection confirms factory solder defect on {eid}; replacement eligible.",
        prose_b="Field teardown for {eid} confirms liquid spill and unauthorized modification; coverage void.",
        prose_old="Initial intake opened for {eid}; inspection pending.",
    ),
    DomainSpec(
        domain="lease_renewal",
        root_table="tenants",
        root_key="tenant_id",
        root_label="tenant",
        fk_field="lease_id",
        mid_table="leases",
        mid_key="lease_id",
        mid_label="lease",
        event_table="compliance_checks",
        question="Which lease renewal action should run?",
        options=(
            ("issue_renewal", "Issue standard lease renewal because latest compliance check passed without arrears."),
            ("serve_nonrenewal", "Serve non-renewal notice because latest compliance check flagged unresolved arrears."),
            ("escalate_leasing", "Escalate to leasing counsel due to missing lease record or conflicting compliance timestamps."),
        ),
        status_a="good_standing",
        status_b="arrears_default",
        action_a="issue_renewal",
        action_b="serve_nonrenewal",
        action_escalate="escalate_leasing",
        prose_a="Final ledger audit confirms {eid} cleared all balances and passed inspection.",
        prose_b="Delinquency notice recorded for {eid}; account remains 60 days past due.",
        prose_old="Automatic 90-day renewal reminder queued for {eid}.",
    ),
    DomainSpec(
        domain="vendor_payout",
        root_table="suppliers",
        root_key="supplier_id",
        root_label="supplier",
        fk_field="batch_id",
        mid_table="payout_batches",
        mid_key="batch_id",
        mid_label="batch",
        event_table="settlement_checks",
        question="Which vendor payout step applies?",
        options=(
            ("release_wire", "Release ACH/wire payout because latest settlement check verified tax and bank match."),
            ("hold_payout", "Place payout on compliance hold because latest settlement check failed sanctions screening."),
            ("escalate_treasury", "Escalate to treasury ops due to missing payout batch or conflicting settlement checks."),
        ),
        status_a="bank_verified",
        status_b="sanctions_hold",
        action_a="release_wire",
        action_b="hold_payout",
        action_escalate="escalate_treasury",
        prose_a="Treasury verification completed for {eid}: W-9 active and micro-deposit verified.",
        prose_b="Compliance alert on {eid}: beneficial owner check failed and payout is frozen.",
        prose_old="Batch draft registered for {eid} awaiting treasury queue.",
    ),
    DomainSpec(
        domain="lab_sample_routing",
        root_table="patients",
        root_key="order_id",
        root_label="order",
        fk_field="specimen_id",
        mid_table="specimens",
        mid_key="specimen_id",
        mid_label="specimen",
        event_table="assay_events",
        question="Which lab specimen workflow applies?",
        options=(
            ("run_assay", "Proceed with diagnostic assay because latest specimen event passed cold-chain intake."),
            ("reject_specimen", "Reject specimen and request redraw because latest event recorded hemolysis."),
            ("escalate_pathology", "Escalate to pathology QA due to missing specimen record or conflicting intake logs."),
        ),
        status_a="cold_chain_valid",
        status_b="sample_hemolyzed",
        action_a="run_assay",
        action_b="reject_specimen",
        action_escalate="escalate_pathology",
        prose_a="Accessioning verified {eid} remained at 4C with intact barcode seal; cleared for analyzer.",
        prose_b="QC rejected {eid}: severe hemolysis and temperature excursion detected at bench.",
        prose_old="Courier handoff logged for {eid} at central receiving.",
    ),
    DomainSpec(
        domain="incident_triage",
        root_table="services",
        root_key="service_id",
        root_label="service",
        fk_field="incident_id",
        mid_table="incidents",
        mid_key="incident_id",
        mid_label="incident",
        event_table="probe_results",
        question="Which incident response step should execute?",
        options=(
            ("resolve_incident", "Resolve incident because latest synthetic probe confirms zero 5xx errors after mitigation."),
            ("page_oncall", "Page primary SRE on-call because latest probe still shows active outage."),
            ("escalate_command", "Escalate to incident commander due to missing incident link or conflicting probe statuses."),
        ),
        status_a="mitigated_healthy",
        status_b="outage_active",
        action_a="resolve_incident",
        action_b="page_oncall",
        action_escalate="escalate_command",
        prose_a="Post-rollback check confirms {eid} p99 latency normalized and health probes pass 100%.",
        prose_b="Multi-region synthetic probes report {eid} returning HTTP 503 with connection timeouts.",
        prose_old="Alert fired for {eid}; automated traffic drain initiated.",
    ),
    DomainSpec(
        domain="credential_rotation",
        root_table="workloads",
        root_key="workload_id",
        root_label="workload",
        fk_field="secret_id",
        mid_table="secrets",
        mid_key="secret_id",
        mid_label="secret",
        event_table="kms_events",
        question="Which credential rotation action applies?",
        options=(
            ("retire_old_key", "Retire previous key version because latest KMS event confirmed cutover success."),
            ("rollback_key", "Keep prior key active and rollback because latest KMS event reported auth failures."),
            ("escalate_secops", "Escalate to SecOps due to missing secret metadata or conflicting KMS events."),
        ),
        status_a="cutover_confirmed",
        status_b="auth_failure",
        action_a="retire_old_key",
        action_b="rollback_key",
        action_escalate="escalate_secops",
        prose_a="Fleet telemetry confirms {eid} completed zero-error KMS cutover to key v2.",
        prose_b="Staging and prod pods for {eid} failed token validation against new KMS key; cutover aborted.",
        prose_old="Dual-key overlap window started for {eid}.",
    ),
)

EVIDENCE_CONFLICT_DOMAINS: tuple[str, ...] = tuple(spec.domain for spec in DOMAIN_SPECS)

_REGIONS = ("us-east", "us-west", "eu-central", "ap-south")
_CATEGORIES = ("tier1", "tier2", "priority", "standard")


def _make_choice_row(
    *,
    rid: str,
    domain: str,
    modality: str,
    variant: str,
    state_str: str,
    spec: DomainSpec,
    gold_key: str,
    rng: random.Random,
) -> dict[str, str]:
    opts = list(spec.options)
    rng.shuffle(opts)
    criteria = {k: desc for k, desc in opts}
    probs = {k: (1.0 if k == gold_key else 0.0) for k in criteria}
    questions_obj = {
        "q": {
            "type": "choice",
            "instructions": spec.question,
            "criteria": criteria,
        }
    }
    gold_obj = {
        "q": {
            "type": "choice",
            "choice": gold_key,
            "probabilities": probs,
        }
    }
    return {
        "id": rid,
        "source_family": f"evidence_conflict/{domain}_{modality}",
        "source": f"evidence_conflict/{domain}",
        "workflow": "evidence_conflict_v1",
        "state": state_str,
        "questions": json.dumps(questions_obj, ensure_ascii=False),
        "gold": json.dumps(gold_obj, ensure_ascii=False),
        "domain": domain,
        "modality": modality,
        "variant": variant,
        "gold_choice": gold_key,
    }


def generate_evidence_conflict_train_pack(
    *,
    structured_families_per_domain: int = 75,
    prose_families_per_domain: int = 25,
    seed: int = 20261129,
) -> list[dict[str, str]]:
    """Generates balanced resolved/missing/conflict counterfactual training rows across 6 disjoint domains."""
    rng = random.Random(seed)
    rows: list[dict[str, str]] = []

    for dom_idx, spec in enumerate(DOMAIN_SPECS):
        hops = [
            JoinHop(
                from_field=spec.fk_field,
                to_table=spec.mid_table,
                to_key=spec.mid_key,
                label=spec.mid_label,
            )
        ]

        # 1. Structured multi-hop resolved_facts counterfactual families
        for fam_idx in range(structured_families_per_domain):
            root_id = f"W{dom_idx + 1}-{fam_idx + 100:03d}"
            mid_id = f"K{dom_idx + 1}-{fam_idx + 500:03d}"
            other_root = f"W9-{dom_idx}{fam_idx:03d}"
            other_mid = f"K9-{dom_idx}{fam_idx:03d}"
            region = _REGIONS[(dom_idx + fam_idx) % len(_REGIONS)]
            tier = _CATEGORIES[(dom_idx * 3 + fam_idx) % len(_CATEGORIES)]
            base_is_a = (fam_idx % 2 == 0)
            old_ts = f"2026-10-{(fam_idx % 25) + 1:02d}T09:00:00Z"
            new_ts = f"2026-11-{(fam_idx % 26) + 1:02d}T16:30:00Z"

            def _tables(latest_events: list[dict[str, Any]], *, drop_mid: bool = False) -> dict[str, Any]:
                roots = [
                    {spec.root_key: root_id, "region": region, "tier": tier, spec.fk_field: mid_id},
                    {spec.root_key: other_root, "region": "us-east", "tier": "standard", spec.fk_field: other_mid},
                ]
                mids = ([] if drop_mid else [{spec.mid_key: mid_id, "priority": fam_idx % 3}]) + [
                    {spec.mid_key: other_mid, "priority": 0}
                ]
                other_status = spec.status_b if base_is_a else spec.status_a
                events = (
                    [{"event_id": "EV-OLD-1", spec.mid_key: mid_id, "ts": old_ts, "status": other_status}]
                    + latest_events
                    + [{"event_id": "EV-OTH-9", spec.mid_key: other_mid, "ts": new_ts, "status": other_status}]
                )
                return {spec.root_table: roots, spec.mid_table: mids, spec.event_table: events}

            def _join_json(tables_obj: Mapping[str, Any]) -> str:
                joined = join_structured_facts(
                    tables_obj,
                    root_table=spec.root_table,
                    root_key=spec.root_key,
                    target_id=root_id,
                    hops=hops,
                    root_label=spec.root_label,
                    event_table=spec.event_table,
                    event_fk=spec.mid_key,
                )
                return json.dumps(joined, ensure_ascii=False)

            st_a_state = _join_json(_tables([{"event_id": "EV-NEW-A", spec.mid_key: mid_id, "ts": new_ts, "status": spec.status_a}]))
            st_b_state = _join_json(_tables([{"event_id": "EV-NEW-B", spec.mid_key: mid_id, "ts": new_ts, "status": spec.status_b}]))
            if fam_idx % 2 == 0:
                st_miss_state = _join_json(_tables([], drop_mid=True))
            else:
                st_miss_state = json.dumps(
                    join_structured_facts(
                        {
                            spec.root_table: [{spec.root_key: root_id, "region": region, "tier": tier, spec.fk_field: mid_id}],
                            spec.mid_table: [{spec.mid_key: mid_id, "priority": fam_idx % 3}],
                            spec.event_table: [],
                        },
                        root_table=spec.root_table,
                        root_key=spec.root_key,
                        target_id=root_id,
                        hops=hops,
                        root_label=spec.root_label,
                        event_table=spec.event_table,
                        event_fk=spec.mid_key,
                    ),
                    ensure_ascii=False,
                )
            st_conf_state = _join_json(
                _tables(
                    [
                        {"event_id": "EV-CONF-1", spec.mid_key: mid_id, "ts": new_ts, "status": spec.status_a},
                        {"event_id": "EV-CONF-2", spec.mid_key: mid_id, "ts": new_ts, "status": spec.status_b},
                    ]
                )
            )

            for variant, state_str, gold_key in (
                ("resolved_a", st_a_state, spec.action_a),
                ("resolved_b", st_b_state, spec.action_b),
                ("missing_evidence", st_miss_state, spec.action_escalate),
                ("conflict_detected", st_conf_state, spec.action_escalate),
            ):
                rows.append(
                    _make_choice_row(
                        rid=f"ec_{spec.domain}_struct_{fam_idx:03d}_{variant}",
                        domain=spec.domain,
                        modality="structured",
                        variant=variant,
                        state_str=state_str,
                        spec=spec,
                        gold_key=gold_key,
                        rng=rng,
                    )
                )

        # 2. Prose resolved_facts counterfactual families
        for fam_idx in range(prose_families_per_domain):
            eid = f"{spec.domain[:3].upper()}-{fam_idx + 200:03d}"
            distractor = f"OTH-{fam_idx + 900:03d}"
            old_ts = f"2026-10-{(fam_idx % 25) + 1:02d}T10:00:00Z"
            new_ts = f"2026-11-{(fam_idx % 26) + 1:02d}T18:00:00Z"

            noise_chunk = {"chunk_id": "ch_noise", "ts": new_ts, "text": f"Unrelated digest note mentioning {distractor}."}
            old_chunk = {"chunk_id": "ch_old", "ts": old_ts, "text": spec.prose_old.format(eid=eid)}
            a_chunk = {"chunk_id": "ch_new_a", "ts": new_ts, "text": spec.prose_a.format(eid=eid)}
            b_chunk = {"chunk_id": "ch_new_b", "ts": new_ts, "text": spec.prose_b.format(eid=eid)}

            pr_a = join_prose_evidence(eid, [noise_chunk, old_chunk, a_chunk])
            pr_b = join_prose_evidence(eid, [noise_chunk, old_chunk, b_chunk])
            pr_miss = join_prose_evidence(eid, [noise_chunk])
            pr_conf = join_prose_evidence(eid, [old_chunk, a_chunk, b_chunk])

            for variant, state_str, gold_key in (
                ("resolved_a", pr_a, spec.action_a),
                ("resolved_b", pr_b, spec.action_b),
                ("missing_evidence", pr_miss, spec.action_escalate),
                ("conflict_detected", pr_conf, spec.action_escalate),
            ):
                rows.append(
                    _make_choice_row(
                        rid=f"ec_{spec.domain}_prose_{fam_idx:03d}_{variant}",
                        domain=spec.domain,
                        modality="prose",
                        variant=variant,
                        state_str=state_str,
                        spec=spec,
                        gold_key=gold_key,
                        rng=rng,
                    )
                )

    rng.shuffle(rows)
    return rows


def write_evidence_conflict_jsonl(rows: Sequence[Mapping[str, Any]], path: str | Path) -> Path:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(dict(row), ensure_ascii=False) + "\n")
    return out
