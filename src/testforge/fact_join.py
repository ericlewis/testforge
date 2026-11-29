"""Reusable deterministic fact-join preprocessors for structured tables and retrieved prose."""

from __future__ import annotations

import re
from collections import defaultdict
from dataclasses import dataclass
from typing import Any, Mapping, Sequence


@dataclass(frozen=True)
class JoinHop:
    """One foreign-key join step from the current record to the next table."""

    from_field: str
    to_table: str
    to_key: str
    label: str


def _lookup_row(
    rows: Any,
    key_field: str,
    key_value: Any,
) -> dict[str, Any] | None:
    if not isinstance(rows, Sequence) or isinstance(rows, (str, bytes)):
        return None
    for row in rows:
        if isinstance(row, Mapping) and row.get(key_field) == key_value:
            return dict(row)
    return None


def _pack_structured_result(
    resolved_entity: dict[str, Any],
    chain: list[str],
    relevant_events: list[dict[str, Any]],
    source_ids: list[str],
    missing_keys: list[str],
    conflicts: list[str],
) -> dict[str, Any]:
    out: dict[str, Any] = {
        "resolved_entity": resolved_entity or None,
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


def join_structured_facts(
    tables: Mapping[str, Any],
    *,
    root_table: str,
    root_key: str,
    target_id: Any,
    hops: Sequence[JoinHop],
    root_label: str | None = None,
    event_table: str | None = None,
    event_fk: str | None = None,
    event_source_field: str | None = None,
    timestamp_field: str = "ts",
    status_field: str = "status",
    event_id_field: str = "event_id",
) -> dict[str, Any]:
    """Resolves multi-hop foreign keys, extracts the latest event, and flags gaps or conflicts."""
    if not isinstance(tables, Mapping):
        return {"error": "invalid_tables", "missing_keys": ["tables"], "evidence_status": "missing_evidence"}

    label0 = root_label or root_table
    current = _lookup_row(tables.get(root_table, []), root_key, target_id)
    if current is None:
        return _pack_structured_result({}, [], [], [], [f"{label0}:{target_id}"], [])

    resolved_entity: dict[str, Any] = {label0: current}
    chain: list[str] = [f"{label0}={target_id}"]
    source_ids: list[str] = [f"{root_table}:{target_id}"]
    missing_keys: list[str] = []
    conflicts: list[str] = []
    final_key_val: Any = target_id

    for hop in hops:
        fk_val = current.get(hop.from_field)
        nxt = None if fk_val is None or fk_val == "" else _lookup_row(tables.get(hop.to_table, []), hop.to_key, fk_val)
        if nxt is None:
            missing_keys.append(f"{hop.label}:{fk_val}")
            return _pack_structured_result(resolved_entity, chain, [], source_ids, missing_keys, conflicts)
        resolved_entity[hop.label] = nxt
        chain.append(f"{hop.label}={fk_val}")
        source_ids.append(f"{hop.to_table}:{fk_val}")
        current = nxt
        final_key_val = fk_val

    if event_table is None:
        return _pack_structured_result(resolved_entity, chain, [], source_ids, missing_keys, conflicts)

    if event_source_field is not None:
        join_val = current.get(event_source_field, final_key_val)
    else:
        join_val = final_key_val
    fk_col = event_fk or (hops[-1].to_key if hops else root_key)

    raw_events = tables.get(event_table, [])
    events = [
        dict(ev)
        for ev in raw_events
        if isinstance(ev, Mapping) and ev.get(fk_col) == join_val
    ] if isinstance(raw_events, Sequence) and not isinstance(raw_events, (str, bytes)) else []

    if not events:
        missing_keys.append(f"{event_table}:none")
        return _pack_structured_result(resolved_entity, chain, [], source_ids, missing_keys, conflicts)

    sorted_events = sorted(events, key=lambda e: str(e.get(timestamp_field, "")), reverse=True)
    top_ts = str(sorted_events[0].get(timestamp_field, ""))
    same_top = [e for e in sorted_events if str(e.get(timestamp_field, "")) == top_ts]
    if len(same_top) > 1:
        statuses = {str(e.get(status_field)) for e in same_top}
        if len(statuses) > 1:
            conflicts.append(f"conflicting_latest_status_at_{top_ts}:{sorted(statuses)}")

    relevant = same_top if conflicts else [sorted_events[0]]
    for ev in relevant:
        if event_id_field in ev:
            source_ids.append(f"{event_table}:{ev[event_id_field]}")

    return _pack_structured_result(resolved_entity, chain, relevant, source_ids, missing_keys, conflicts)


def join_prose_evidence(
    entity_id: str,
    chunks: Any,
    *,
    timestamp_field: str = "ts",
    text_field: str = "text",
    id_field: str = "chunk_id",
    case_sensitive: bool = True,
) -> str:
    """Filters prose chunks to one entity, sorts chronologically, and flags missing or conflicting timestamps."""
    eid = str(entity_id)
    if not isinstance(chunks, Sequence) or isinstance(chunks, (str, bytes)):
        return f"Entity: {eid}\nFLAG: MISSING_EVIDENCE"

    flags = 0 if case_sensitive else re.IGNORECASE
    pat = re.compile(re.escape(eid), flags=flags)
    matched = [
        dict(chunk)
        for chunk in chunks
        if isinstance(chunk, Mapping) and pat.search(str(chunk.get(text_field, "")))
    ]
    matched.sort(key=lambda c: (str(c.get(timestamp_field, "")), str(c.get(id_field, ""))))

    lines = [f"Entity: {eid}"]
    for chunk in matched:
        lines.append(f"[{chunk.get(timestamp_field, '')} | {chunk.get(id_field, '')}] {chunk.get(text_field, '')}")

    if not matched:
        lines.append("FLAG: MISSING_EVIDENCE")
    else:
        ts_groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for chunk in matched:
            ts_groups[str(chunk.get(timestamp_field, ""))].append(chunk)
        dup_ts = [ts for ts, grp in ts_groups.items() if len(grp) > 1]
        if dup_ts:
            lines.append(f"FLAG: CONFLICTING_TIMESTAMPS ({', '.join(sorted(dup_ts))})")

    return "\n".join(lines)


def should_escalate(joined_state: Any) -> bool:
    """Returns True when pre-joined structured facts or prose evidence signal missing or conflicting data."""
    if isinstance(joined_state, Mapping):
        if joined_state.get("evidence_status") in ("missing_evidence", "conflict_detected"):
            return True
        if joined_state.get("missing_keys") or joined_state.get("conflicts"):
            return True
        return False
    if isinstance(joined_state, str):
        return "FLAG: MISSING_EVIDENCE" in joined_state or "FLAG: CONFLICTING_TIMESTAMPS" in joined_state
    return False
