"""Experiment #1: Deterministic Fact Join vs. Retrieved Passages at `orders=1`.

Measures how much accuracy, shuffle consistency, and decisive-fact flip sensitivity
improve on Herb-150M (`orders=1`) purely by resolving foreign-key joins and
chronological prose evidence in application code before calling the model, and
surfaces the exact failures that remain after the join.
"""

from __future__ import annotations

import argparse
import json
import random
import re
import time
import urllib.error
import urllib.request
from collections import defaultdict
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence


def _shuffle_dict_keys(obj: Any, rng: random.Random) -> Any:
    if isinstance(obj, dict):
        items = list(obj.items())
        rng.shuffle(items)
        return {k: _shuffle_dict_keys(v, rng) for k, v in items}
    if isinstance(obj, list):
        copied = [_shuffle_dict_keys(x, rng) for x in obj]
        rng.shuffle(copied)
        return copied
    return obj


def resolve_structured_state(raw_state: Mapping[str, Any]) -> dict[str, Any]:
    """Deterministically resolves multi-hop foreign keys, sorts by timestamp, and flags gaps/conflicts."""
    table_kind = str(raw_state.get("workflow_kind", ""))
    target_id = str(raw_state.get("target_id", ""))
    tables = raw_state.get("tables", {})
    if not isinstance(tables, Mapping):
        return {"error": "invalid_tables", "missing_keys": ["tables"]}

    missing_keys: list[str] = []
    conflicts: list[str] = []
    source_ids: list[str] = []

    if table_kind == "shipment_fulfillment":
        cust = next((r for r in tables.get("customers", []) if r.get("customer_id") == target_id), None)
        if cust is None:
            missing_keys.append(f"customer:{target_id}")
            return _packed_join(None, [], [], source_ids, missing_keys, conflicts)
        source_ids.append(f"customers:{target_id}")
        ship_id = cust.get("active_shipment_id")
        ship = next((r for r in tables.get("shipments", []) if r.get("shipment_id") == ship_id), None)
        if not ship_id or ship is None:
            missing_keys.append(f"shipment:{ship_id}")
            return _packed_join(cust, [target_id], [], source_ids, missing_keys, conflicts)
        source_ids.append(f"shipments:{ship_id}")
        events = [e for e in tables.get("carrier_events", []) if e.get("shipment_id") == ship_id]
        chain = [f"customer={target_id}", f"shipment={ship_id}"]
        ev_prefix = "carrier_events"
        entity = {"customer": cust, "shipment": ship}
    elif table_kind == "invoice_billing":
        acct = next((r for r in tables.get("accounts", []) if r.get("account_id") == target_id), None)
        if acct is None:
            missing_keys.append(f"account:{target_id}")
            return _packed_join(None, [], [], source_ids, missing_keys, conflicts)
        source_ids.append(f"accounts:{target_id}")
        inv_id = acct.get("latest_invoice_id")
        inv = next((r for r in tables.get("invoices", []) if r.get("invoice_id") == inv_id), None)
        if not inv_id or inv is None:
            missing_keys.append(f"invoice:{inv_id}")
            return _packed_join(acct, [target_id], [], source_ids, missing_keys, conflicts)
        source_ids.append(f"invoices:{inv_id}")
        events = [e for e in tables.get("ledger_entries", []) if e.get("invoice_id") == inv_id]
        chain = [f"account={target_id}", f"invoice={inv_id}"]
        ev_prefix = "ledger_entries"
        entity = {"account": acct, "invoice": inv}
    elif table_kind == "iam_access":
        emp = next((r for r in tables.get("employees", []) if r.get("employee_id") == target_id), None)
        if emp is None:
            missing_keys.append(f"employee:{target_id}")
            return _packed_join(None, [], [], source_ids, missing_keys, conflicts)
        source_ids.append(f"employees:{target_id}")
        badge_id = emp.get("badge_id")
        badge = next((r for r in tables.get("badges", []) if r.get("badge_id") == badge_id), None)
        if not badge_id or badge is None:
            missing_keys.append(f"badge:{badge_id}")
            return _packed_join(emp, [target_id], [], source_ids, missing_keys, conflicts)
        source_ids.append(f"badges:{badge_id}")
        events = [e for e in tables.get("access_events", []) if e.get("badge_id") == badge_id]
        chain = [f"employee={target_id}", f"badge={badge_id}"]
        ev_prefix = "access_events"
        entity = {"employee": emp, "badge": badge}
    elif table_kind == "device_calibration":
        dev = next((r for r in tables.get("devices", []) if r.get("device_id") == target_id), None)
        if dev is None:
            missing_keys.append(f"device:{target_id}")
            return _packed_join(None, [], [], source_ids, missing_keys, conflicts)
        source_ids.append(f"devices:{target_id}")
        tkt_id = dev.get("ticket_id")
        tkt = next((r for r in tables.get("work_orders", []) if r.get("ticket_id") == tkt_id), None)
        if not tkt_id or tkt is None:
            missing_keys.append(f"work_order:{tkt_id}")
            return _packed_join(dev, [target_id], [], source_ids, missing_keys, conflicts)
        source_ids.append(f"work_orders:{tkt_id}")
        events = [e for e in tables.get("lab_readings", []) if e.get("ticket_id") == tkt_id]
        chain = [f"device={target_id}", f"ticket={tkt_id}"]
        ev_prefix = "lab_readings"
        entity = {"device": dev, "work_order": tkt}
    else:
        raise ValueError(f"Unsupported workflow_kind: {table_kind!r}")

    if not events:
        missing_keys.append(f"{ev_prefix}:none")
        return _packed_join(entity, chain, [], source_ids, missing_keys, conflicts)

    sorted_events = sorted(events, key=lambda e: str(e.get("ts", "")), reverse=True)
    top_ts = str(sorted_events[0].get("ts", ""))
    same_top = [e for e in sorted_events if str(e.get("ts", "")) == top_ts]
    if len(same_top) > 1:
        statuses = {str(e.get("status")) for e in same_top}
        if len(statuses) > 1:
            conflicts.append(f"conflicting_latest_status_at_{top_ts}:{sorted(statuses)}")

    relevant = same_top if conflicts else [sorted_events[0]]
    for e in relevant:
        if "event_id" in e:
            source_ids.append(f"{ev_prefix}:{e['event_id']}")

    return _packed_join(entity, chain, relevant, source_ids, missing_keys, conflicts)


def _packed_join(
    entity: Any,
    chain: list[str],
    relevant_events: list[dict[str, Any]],
    source_ids: list[str],
    missing_keys: list[str],
    conflicts: list[str],
) -> dict[str, Any]:
    out: dict[str, Any] = {
        "resolved_entity": entity,
        "resolved_key_chain": chain,
        "latest_event": relevant_events[0] if (relevant_events and not conflicts) else None,
        "sources": source_ids,
        "evidence_status": (
            "conflict_detected"
            if conflicts
            else ("missing_evidence" if missing_keys else "resolved_ok")
        ),
    }
    if missing_keys:
        out["missing_keys"] = missing_keys
    if conflicts:
        out["conflicts"] = conflicts
        out["conflicting_events"] = relevant_events
    return out


def resolve_prose_evidence(raw_state: Mapping[str, Any]) -> str:
    """Filters retrieved chunks to the target entity, sorts chronologically, and formats clean prose."""
    entity_id = str(raw_state.get("entity_id", ""))
    chunks = raw_state.get("retrieved_chunks", [])
    if not isinstance(chunks, Sequence):
        return f"Entity: {entity_id}\nFLAG: MISSING_EVIDENCE"

    pat = re.compile(re.escape(entity_id))
    matched = [dict(c) for c in chunks if pat.search(str(c.get("text", "")))]
    matched.sort(key=lambda c: str(c.get("ts", "")))

    lines = [f"Entity: {entity_id}"]
    for c in matched:
        lines.append(f"[{c.get('ts', '')} | {c.get('chunk_id', '')}] {c.get('text', '')}")

    if not matched:
        lines.append("FLAG: MISSING_EVIDENCE")
    else:
        ts_groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for c in matched:
            ts_groups[str(c.get("ts", ""))].append(c)
        dup_ts = [ts for ts, grp in ts_groups.items() if len(grp) > 1]
        if dup_ts:
            lines.append(f"FLAG: CONFLICTING_TIMESTAMPS ({', '.join(sorted(dup_ts))})")

    return "\n".join(lines)


def _build_structured_families() -> list[dict[str, Any]]:
    cases: list[dict[str, Any]] = []
    specs = [
        ("shipment_fulfillment", "Which fulfillment action matches policy?", {
            "issue_refund": "Issue a refund for a confirmed lost shipment.",
            "confirm_delivered": "Close case because latest carrier scan confirms delivery.",
            "escalate_dispatch": "Escalate due to missing tracking key or conflicting latest carrier scans.",
        }, "lost_in_transit", "delivered_signed", "issue_refund", "confirm_delivered", "escalate_dispatch"),
        ("invoice_billing", "Which billing action applies to the resolved invoice?", {
            "mark_settled": "Mark account clear because latest ledger entry confirms full payment.",
            "collect_overdue": "Initiate collection because latest ledger entry shows invoice unpaid.",
            "escalate_billing": "Escalate due to missing invoice record or conflicting ledger timestamps.",
        }, "paid_full", "unpaid_overdue", "mark_settled", "collect_overdue", "escalate_billing"),
        ("iam_access", "Which access control decision applies to this employee badge?", {
            "allow_entry": "Allow badge entry because latest security event shows active clearance.",
            "deny_entry": "Deny badge entry because latest security event shows badge revoked.",
            "escalate_security": "Escalate due to missing badge link or conflicting latest access logs.",
        }, "clearance_active", "badge_revoked", "allow_entry", "deny_entry", "escalate_security"),
        ("device_calibration", "Which QA disposition applies to this instrument?", {
            "release_unit": "Release instrument because latest calibration reading passed tolerance.",
            "quarantine_unit": "Quarantine instrument because latest calibration reading failed tolerance.",
            "escalate_qa": "Escalate due to missing work order or conflicting calibration readings.",
        }, "calibration_pass", "calibration_fail", "release_unit", "quarantine_unit", "escalate_qa"),
    ]

    for kind_idx, (wkind, question, options, st_a, st_b, gold_a, gold_b, gold_esc) in enumerate(specs):
        for fam_i in range(4):
            fid = f"struct_{wkind}_{fam_i:02d}"
            # Alternate base polarity across families so gold is balanced
            base_is_a = (fam_i % 2 == 0)
            base_st, flip_st = (st_a, st_b) if base_is_a else (st_b, st_a)
            base_gold, flip_gold = (gold_a, gold_b) if base_is_a else (gold_b, gold_a)

            t_id = f"ENT-{kind_idx + 1}{fam_i + 1}0"
            mid_id = f"KEY-{kind_idx + 1}{fam_i + 1}9"
            other_ids = [f"ENT-9{k}{fam_i}" for k in range(1, 5)]
            other_mids = [f"KEY-9{k}{fam_i}" for k in range(1, 5)]

            def _make_tables(latest_events: list[dict[str, Any]], *, drop_mid: bool = False) -> dict[str, Any]:
                if wkind == "shipment_fulfillment":
                    custs = [{"customer_id": t_id, "tier": "pro", "active_shipment_id": mid_id}] + [
                        {"customer_id": oid, "tier": "std", "active_shipment_id": omid}
                        for oid, omid in zip(other_ids, other_mids)
                    ]
                    ships = ([] if drop_mid else [{"shipment_id": mid_id, "carrier": "UPS", "value_usd": 320}]) + [
                        {"shipment_id": omid, "carrier": "FedEx", "value_usd": 90 + j * 10}
                        for j, omid in enumerate(other_mids)
                    ]
                    evs = (
                        [{"event_id": "E-OLD-1", "shipment_id": mid_id, "ts": "2026-11-02T09:00:00Z", "status": flip_st}]
                        + latest_events
                        + [
                            {"event_id": f"E-OTH-{j}", "shipment_id": omid, "ts": "2026-11-25T12:00:00Z", "status": st_a if j % 2 else st_b}
                            for j, omid in enumerate(other_mids)
                        ]
                    )
                    return {"workflow_kind": wkind, "target_id": t_id, "tables": {"customers": custs, "shipments": ships, "carrier_events": evs}}

                if wkind == "invoice_billing":
                    accts = [{"account_id": t_id, "plan": "enterprise", "latest_invoice_id": mid_id}] + [
                        {"account_id": oid, "plan": "starter", "latest_invoice_id": omid}
                        for oid, omid in zip(other_ids, other_mids)
                    ]
                    invs = ([] if drop_mid else [{"invoice_id": mid_id, "amount_usd": 480, "currency": "USD"}]) + [
                        {"invoice_id": omid, "amount_usd": 110 + j * 15, "currency": "USD"}
                        for j, omid in enumerate(other_mids)
                    ]
                    evs = (
                        [{"event_id": "L-OLD-1", "invoice_id": mid_id, "ts": "2026-11-03T10:00:00Z", "status": flip_st}]
                        + latest_events
                        + [
                            {"event_id": f"L-OTH-{j}", "invoice_id": omid, "ts": "2026-11-24T11:00:00Z", "status": st_a if j % 2 else st_b}
                            for j, omid in enumerate(other_mids)
                        ]
                    )
                    return {"workflow_kind": wkind, "target_id": t_id, "tables": {"accounts": accts, "invoices": invs, "ledger_entries": evs}}

                if wkind == "iam_access":
                    emps = [{"employee_id": t_id, "dept": "infra", "badge_id": mid_id}] + [
                        {"employee_id": oid, "dept": "sales", "badge_id": omid}
                        for oid, omid in zip(other_ids, other_mids)
                    ]
                    badges = ([] if drop_mid else [{"badge_id": mid_id, "zone": "prod-dc-1"}]) + [
                        {"badge_id": omid, "zone": "lobby"} for omid in other_mids
                    ]
                    evs = (
                        [{"event_id": "A-OLD-1", "badge_id": mid_id, "ts": "2026-11-01T08:00:00Z", "status": flip_st}]
                        + latest_events
                        + [
                            {"event_id": f"A-OTH-{j}", "badge_id": omid, "ts": "2026-11-22T15:00:00Z", "status": st_a if j % 2 else st_b}
                            for j, omid in enumerate(other_mids)
                        ]
                    )
                    return {"workflow_kind": wkind, "target_id": t_id, "tables": {"employees": emps, "badges": badges, "access_events": evs}}

                devs = [{"device_id": t_id, "model": "spectrometer-v4", "ticket_id": mid_id}] + [
                    {"device_id": oid, "model": "sensor-v2", "ticket_id": omid}
                    for oid, omid in zip(other_ids, other_mids)
                ]
                wk = ([] if drop_mid else [{"ticket_id": mid_id, "lab": "metrology-west"}]) + [
                    {"ticket_id": omid, "lab": "field"} for omid in other_mids
                ]
                evs = (
                    [{"event_id": "Q-OLD-1", "ticket_id": mid_id, "ts": "2026-11-04T09:00:00Z", "status": flip_st}]
                    + latest_events
                    + [
                        {"event_id": f"Q-OTH-{j}", "ticket_id": omid, "ts": "2026-11-23T16:00:00Z", "status": st_a if j % 2 else st_b}
                        for j, omid in enumerate(other_mids)
                    ]
                )
                return {"workflow_kind": wkind, "target_id": t_id, "tables": {"devices": devs, "work_orders": wk, "lab_readings": evs}}

            fk_field = {
                "shipment_fulfillment": "shipment_id",
                "invoice_billing": "invoice_id",
                "iam_access": "badge_id",
                "device_calibration": "ticket_id",
            }[wkind]

            raw_base = _make_tables([{"event_id": "E-NEW-2", fk_field: mid_id, "ts": "2026-11-26T18:00:00Z", "status": base_st}])
            raw_shuf = _shuffle_dict_keys(raw_base, random.Random(1000 + kind_idx * 10 + fam_i))
            raw_flip = _make_tables([{"event_id": "E-NEW-2", fk_field: mid_id, "ts": "2026-11-26T18:00:00Z", "status": flip_st}])
            if fam_i % 2 == 0:
                raw_mc = _make_tables([], drop_mid=True)
            else:
                raw_mc = _make_tables([
                    {"event_id": "E-NEW-2A", fk_field: mid_id, "ts": "2026-11-26T18:00:00Z", "status": st_a},
                    {"event_id": "E-NEW-2B", fk_field: mid_id, "ts": "2026-11-26T18:00:00Z", "status": st_b},
                ])

            for variant, raw_obj, gold in (
                ("base", raw_base, base_gold),
                ("shuffled", raw_shuf, base_gold),
                ("flipped", raw_flip, flip_gold),
                ("missing_or_conflict", raw_mc, gold_esc),
            ):
                cases.append(
                    {
                        "id": f"{fid}_{variant}",
                        "family_id": fid,
                        "track": "structured_multihop",
                        "variant": variant,
                        "question": question,
                        "options": dict(options),
                        "gold": gold,
                        "retrieved_state": raw_obj,
                        "resolved_state": resolve_structured_state(raw_obj),
                    }
                )
    return cases


def _build_prose_families() -> list[dict[str, Any]]:
    cases: list[dict[str, Any]] = []
    templates = [
        (
            "ORD",
            "Can the customer receive an instant replacement without waiting?",
            {"yes": "Yes, expedited replacement is approved.", "no": "No, expedited replacement is denied."},
            lambda eid: f"Order #{eid} qualifies for instant replacement only if the parcel was lost and NOT signed at delivery.",
            lambda eid: f"Carrier update for Order #{eid}: sorting scan confirms parcel was lost in transit; no signature collected.",
            lambda eid: f"Carrier update for Order #{eid}: parcel was NOT lost; delivered intact and signed at bay B.",
            "yes",
            "no",
        ),
        (
            "CNT",
            "Is vendor penalty waived for this contract?",
            {"yes": "Yes, SLA penalty is waived.", "no": "No, SLA penalty applies."},
            lambda eid: f"Contract #{eid} waives late-delivery SLA penalties if force majeure was filed within 48 hours.",
            lambda eid: f"Legal log for Contract #{eid}: force majeure notice filed 12 hours after storm; waiver approved.",
            lambda eid: f"Legal log for Contract #{eid}: vendor did NOT file force majeure notice within 48 hours; no waiver granted.",
            "yes",
            "no",
        ),
        (
            "CLM",
            "Should the reimbursement claim be paid?",
            {"yes": "Yes, pay the reimbursement claim.", "no": "No, reject the reimbursement claim."},
            lambda eid: f"Claim #{eid} is eligible for reimbursement only when an itemized receipt is attached and travel was NOT canceled.",
            lambda eid: f"Audit note on Claim #{eid}: itemized hotel receipt verified; trip completed as scheduled.",
            lambda eid: f"Audit note on Claim #{eid}: trip was canceled and NOT taken; itemized receipt is void.",
            "yes",
            "no",
        ),
        (
            "REL",
            "Is deployment release approved to promote to production?",
            {"yes": "Yes, promote release to production.", "no": "No, block release promotion."},
            lambda eid: f"Release #{eid} may promote to production only if canary error rate stays below 0.5% with zero unresolved Sev-1 alerts.",
            lambda eid: f"Canary summary for Release #{eid}: error rate 0.08% over 2 hours and all Sev-1 alerts resolved.",
            lambda eid: f"Canary summary for Release #{eid}: error rate spiked to 2.4% and Sev-1 alert remains unresolved.",
            "yes",
            "no",
        ),
    ]

    distractors = [
        "2026-11-05 | Archive digest: Order #ORD-9910 was lost in transit and refunded automatically.",
        "2026-11-08 | Legal digest: Contract #CNT-8820 penalty was waived after timely notice.",
        "2026-11-10 | Claims digest: Claim #CLM-9004 rejected because travel was canceled.",
        "2026-11-11 | SRE digest: Release #REL-9102 promoted to production with 0.02% errors.",
        "2026-11-14 | Ops memo: Order #ORD-9912 delivered and signed; no replacement needed.",
        "2026-11-16 | Policy addendum: Contract #CNT-8825 did not submit notice; penalty enforced.",
    ]

    for t_idx, (prefix, question, options, rule_fn, pos_fn, neg_fn, g_pos, g_neg) in enumerate(templates):
        for fam_i in range(4):
            fid = f"prose_{prefix.lower()}_{fam_i:02d}"
            eid = f"{prefix}-{410 + t_idx * 20 + fam_i}"
            base_is_pos = (fam_i % 2 == 0)

            c_rule = {"chunk_id": "chunk_rule", "ts": "2026-11-01", "text": rule_fn(eid)}
            c_pos = {"chunk_id": "chunk_update", "ts": "2026-11-20", "text": pos_fn(eid)}
            c_neg = {"chunk_id": "chunk_update", "ts": "2026-11-20", "text": neg_fn(eid)}
            dist_chunks = [
                {"chunk_id": f"chunk_dist_{j}", "ts": f"2026-11-{10 + j:02d}", "text": txt}
                for j, txt in enumerate(distractors)
            ]

            base_update, flip_update = (c_pos, c_neg) if base_is_pos else (c_neg, c_pos)
            base_gold, flip_gold = (g_pos, g_neg) if base_is_pos else (g_neg, g_pos)

            # Bury the 2 decisive chunks inside 6 distractors
            raw_base_chunks = [dist_chunks[0], dist_chunks[1], c_rule, dist_chunks[2], dist_chunks[3], base_update, dist_chunks[4], dist_chunks[5]]
            rng = random.Random(2000 + t_idx * 10 + fam_i)
            raw_shuf_chunks = list(raw_base_chunks)
            rng.shuffle(raw_shuf_chunks)
            raw_flip_chunks = [dist_chunks[0], dist_chunks[1], c_rule, dist_chunks[2], dist_chunks[3], flip_update, dist_chunks[4], dist_chunks[5]]

            for variant, ch_list, gold in (
                ("base", raw_base_chunks, base_gold),
                ("shuffled", raw_shuf_chunks, base_gold),
                ("flipped", raw_flip_chunks, flip_gold),
            ):
                raw_obj = {"entity_id": eid, "retrieved_chunks": ch_list}
                cases.append(
                    {
                        "id": f"{fid}_{variant}",
                        "family_id": fid,
                        "track": "prose_buried",
                        "variant": variant,
                        "question": question,
                        "options": dict(options),
                        "gold": gold,
                        "retrieved_state": raw_obj,
                        "resolved_state": resolve_prose_evidence(raw_obj),
                    }
                )
    return cases


def build_fact_join_cases() -> list[dict[str, Any]]:
    """Builds all 112 Experiment #1 cases (64 structured multi-hop + 48 buried prose)."""
    return _build_structured_families() + _build_prose_families()


def make_http_choice_scorer(
    endpoint_url: str,
    *,
    batch_size: int = 16,
    timeout_s: int = 180,
) -> Callable[[list[dict[str, Any]]], tuple[list[dict[str, Any]], float]]:
    """Calls the live HF endpoint (`orders=1`) and returns `(responses, elapsed_ms)`."""
    url = endpoint_url.rstrip("/") + "/"
    bs = max(1, int(batch_size))

    def _predict(requests: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], float]:
        out: list[dict[str, Any]] = []
        t0 = time.perf_counter()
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
                    "User-Agent": "testforge-fact-join-exp1",
                },
            )
            try:
                with urllib.request.urlopen(req, timeout=timeout_s) as resp:
                    parsed = json.loads(resp.read().decode("utf-8"))
            except urllib.error.HTTPError as err:
                detail = err.read().decode("utf-8", errors="replace")
                raise RuntimeError(f"Endpoint HTTP {err.code} on chunk {idx}: {detail}") from err
            if not isinstance(parsed, list) or len(parsed) != len(chunk):
                raise RuntimeError(f"Unexpected batch response length for chunk {idx}")
            out.extend(parsed)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return out, elapsed_ms

    return _predict


def _score_arm(
    cases: Sequence[Mapping[str, Any]],
    arm_key: str,
    predict_fn: Callable[[list[dict[str, Any]]], tuple[list[dict[str, Any]], float]],
) -> dict[str, Any]:
    reqs = [
        {
            "state": c[arm_key],
            "question": c["question"],
            "options": c["options"],
            "kind": "choice",
            "orders": 1,
        }
        for c in cases
    ]
    resps, total_ms = predict_fn(reqs)
    if len(resps) != len(cases):
        raise ValueError(f"Expected {len(cases)} responses, got {len(resps)}")

    records: list[dict[str, Any]] = []
    by_track: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_variant: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_fam: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)

    for case, resp in zip(cases, resps):
        pred = str(resp.get("choice"))
        gold = str(case["gold"])
        correct = pred == gold
        rec = {
            "id": case["id"],
            "family_id": case["family_id"],
            "track": case["track"],
            "variant": case["variant"],
            "question": case["question"],
            "gold": gold,
            "pred": pred,
            "correct": correct,
            "probabilities": resp.get("probabilities"),
            "input_tokens": int(resp.get("input_tokens", 0)),
        }
        records.append(rec)
        by_track[case["track"]].append(rec)
        by_variant[case["variant"]].append(rec)
        by_fam[case["family_id"]][case["variant"]] = rec

    def _acc(items: Sequence[Mapping[str, Any]]) -> float:
        return round(sum(1 for x in items if x["correct"]) / max(1, len(items)), 6)

    shuf_fams = [f for f in by_fam.values() if "base" in f and "shuffled" in f]
    shuf_ok = sum(
        1 for f in shuf_fams if f["base"]["correct"] and f["shuffled"]["correct"] and f["base"]["pred"] == f["shuffled"]["pred"]
    )
    flip_fams = [f for f in by_fam.values() if "base" in f and "flipped" in f]
    flip_ok = sum(1 for f in flip_fams if f["base"]["correct"] and f["flipped"]["correct"])

    mean_toks = sum(r["input_tokens"] for r in records) / max(1, len(records))
    failures = [
        {k: r[k] for k in ("id", "track", "variant", "question", "gold", "pred", "probabilities")}
        for r in records
        if not r["correct"]
    ]

    return {
        "arm": arm_key,
        "count": len(records),
        "overall_accuracy": _acc(records),
        "by_track": {k: {"count": len(v), "accuracy": _acc(v)} for k, v in sorted(by_track.items())},
        "by_variant": {k: {"count": len(v), "accuracy": _acc(v)} for k, v in sorted(by_variant.items())},
        "shuffle_consistency": round(shuf_ok / max(1, len(shuf_fams)), 6),
        "flip_accuracy": round(flip_ok / max(1, len(flip_fams)), 6),
        "mean_input_tokens": round(mean_toks, 1),
        "total_latency_ms": round(total_ms, 1),
        "mean_latency_ms": round(total_ms / max(1, len(records)), 2),
        "failures": failures,
    }


def run_fact_join_experiment(
    predict_fn: Callable[[list[dict[str, Any]]], tuple[list[dict[str, Any]], float]],
    *,
    cases: Sequence[Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    """Runs side-by-side Experiment #1 comparing `retrieved_state` vs `resolved_state` at `orders=1`."""
    all_cases = list(cases) if cases is not None else build_fact_join_cases()
    retrieved_res = _score_arm(all_cases, "retrieved_state", predict_fn)
    resolved_res = _score_arm(all_cases, "resolved_state", predict_fn)
    return {
        "orders": 1,
        "total_cases": len(all_cases),
        "retrieved_passages": retrieved_res,
        "resolved_facts": resolved_res,
        "delta_overall_accuracy": round(resolved_res["overall_accuracy"] - retrieved_res["overall_accuracy"], 6),
        "token_reduction_ratio": round(
            1.0 - (resolved_res["mean_input_tokens"] / max(1.0, retrieved_res["mean_input_tokens"])), 4
        )
        if retrieved_res["mean_input_tokens"] > 0
        else 0.0,
        "remaining_failures_after_join": resolved_res["failures"],
    }


def main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Run Experiment #1: resolved facts vs retrieved passages (orders=1).")
    p.add_argument("--url", required=True)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--timeout", type=int, default=180)
    p.add_argument("--out-json", default="data_packs/fact_join_exp1/results.json")
    args = p.parse_args(list(argv) if argv is not None else None)

    scorer = make_http_choice_scorer(args.url, batch_size=args.batch_size, timeout_s=args.timeout)
    report = run_fact_join_experiment(scorer)
    if args.out_json:
        out_p = Path(args.out_json)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


__all__ = [
    "build_fact_join_cases",
    "make_http_choice_scorer",
    "resolve_prose_evidence",
    "resolve_structured_state",
    "run_fact_join_experiment",
]


if __name__ == "__main__":
    raise SystemExit(main())
