"""Adapter for converting Bekko (`hotchpotch/bekko-system-one-dataset-v0`) cases into Tern schema."""

from __future__ import annotations

import json
import math
from typing import Any, Mapping, Sequence


def _parse_json_field(val: Any) -> Any:
    """Decodes a JSON-encoded string once if valid JSON; otherwise returns the scalar cleanly."""
    if isinstance(val, str):
        s = val.strip()
        if not s:
            return ""
        if s.startswith(("{", "[", '"')) or s in ("true", "false", "null"):
            try:
                return json.loads(s)
            except json.JSONDecodeError:
                return s
        return s
    return val


def _canonical_json(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":"), sort_keys=True)


def _ordered_json(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":"))


def parse_bekko_case_rows(
    case_row: Mapping[str, Any],
    *,
    subset_name: str,
) -> tuple[list[dict[str, str]], int]:
    """
    Converts one Bekko case row into a validated Tern decision row (`[row]` or `[]`)
    plus the count of quarantined decisions.

    Contracts enforced:
      1. `input.state_json` is parsed once per case into canonical JSON text.
      2. Targets are matched to decisions by `decision_id`, and probabilities are
         aligned against criteria by exact option ID (`target.ids[i] <-> criterion.id`).
      3. Preserves `type` (`choice` / `noul` / `score`), numeric Score `criteria_values`,
         `case_id`, `group_id`, and `input_hash`, while quarantining zero-mass, NaN,
         duplicate-ID, or mismatched distributions.
    """
    inp = case_row.get("input")
    if not isinstance(inp, Mapping):
        return [], 1

    decisions_raw = inp.get("decisions")
    if not isinstance(decisions_raw, Sequence) or isinstance(decisions_raw, (str, bytes)) or not decisions_raw:
        return [], 1

    raw_state = inp.get("state_json")
    try:
        if isinstance(raw_state, str):
            state_obj = json.loads(raw_state) if raw_state.strip() else {}
        elif raw_state is None:
            state_obj = {}
        else:
            state_obj = raw_state
    except json.JSONDecodeError:
        return [], len(decisions_raw)

    if isinstance(state_obj, (Mapping, list, tuple)):
        state_str = _canonical_json(state_obj)
    else:
        state_str = str(state_obj)

    targets_raw = case_row.get("targets") or []
    target_by_id: dict[str, Mapping[str, Any]] = {}
    if isinstance(targets_raw, Sequence) and not isinstance(targets_raw, (str, bytes)):
        for t in targets_raw:
            if isinstance(t, Mapping) and t.get("decision_id") is not None:
                tid = str(t["decision_id"])
                if tid not in target_by_id:
                    target_by_id[tid] = t

    questions: dict[str, Any] = {}
    gold: dict[str, Any] = {}
    quarantined = 0

    for dec in decisions_raw:
        if not isinstance(dec, Mapping):
            quarantined += 1
            continue
        did = str(dec.get("id") or "").strip()
        kind = str(dec.get("type") or dec.get("kind") or "").strip().lower()
        if not did or did in questions or kind not in ("choice", "noul", "score"):
            quarantined += 1
            continue

        t = target_by_id.get(did)
        criteria_raw = dec.get("criteria")
        if t is None or not isinstance(criteria_raw, Sequence) or isinstance(criteria_raw, (str, bytes)) or len(criteria_raw) < 2:
            quarantined += 1
            continue

        t_ids = t.get("ids")
        t_probs = t.get("probabilities")
        if (
            not isinstance(t_ids, Sequence)
            or isinstance(t_ids, (str, bytes))
            or not isinstance(t_probs, Sequence)
            or isinstance(t_probs, (str, bytes))
            or len(t_ids) != len(t_probs)
        ):
            quarantined += 1
            continue

        prob_map: dict[str, float] = {}
        bad_prob = False
        for oid_raw, p_raw in zip(t_ids, t_probs):
            oid = str(oid_raw)
            if oid in prob_map:
                bad_prob = True
                break
            try:
                pv = float(p_raw)
            except (TypeError, ValueError):
                bad_prob = True
                break
            if not math.isfinite(pv) or pv < 0.0:
                bad_prob = True
                break
            prob_map[oid] = pv
        if bad_prob:
            quarantined += 1
            continue

        criteria_dict: dict[str, str] = {}
        criteria_values: dict[str, float] = {}
        aligned_probs: list[float] = []
        crit_ids: list[str] = []
        bad_crit = False
        for c in criteria_raw:
            if not isinstance(c, Mapping) or c.get("id") is None:
                bad_crit = True
                break
            cid = str(c["id"])
            if cid in criteria_dict or cid not in prob_map:
                bad_crit = True
                break
            desc_parsed = _parse_json_field(c.get("description_json", ""))
            desc = "" if desc_parsed is None else str(desc_parsed).strip()
            val = c.get("value")
            if val is not None:
                try:
                    fval = float(val)
                except (TypeError, ValueError):
                    fval = None
                if fval is not None and math.isfinite(fval):
                    criteria_values[cid] = fval
                if not desc:
                    desc = str(val)
            criteria_dict[cid] = desc
            crit_ids.append(cid)
            aligned_probs.append(prob_map[cid])

        if bad_crit:
            quarantined += 1
            continue

        # Preserve explicit ascending numeric order for ordinal Score criteria (critical for RPS loss).
        if kind == "score" and len(criteria_values) == len(crit_ids):
            order = sorted(range(len(crit_ids)), key=lambda i: (criteria_values[crit_ids[i]], i))
            crit_ids = [crit_ids[i] for i in order]
            aligned_probs = [aligned_probs[i] for i in order]
            criteria_dict = {cid: criteria_dict[cid] for cid in crit_ids}
            criteria_values = {cid: criteria_values[cid] for cid in crit_ids}

        mass = sum(aligned_probs)
        if not math.isfinite(mass) or mass <= 1e-12:
            quarantined += 1
            continue
        norm_probs = [p / mass for p in aligned_probs]

        instr_parsed = _parse_json_field(dec.get("instructions_json", ""))
        instructions = "" if instr_parsed is None else str(instr_parsed).strip()
        q_entry: dict[str, Any] = {
            "type": kind,
            "instructions": instructions,
            "criteria": criteria_dict,
        }
        if criteria_values:
            q_entry["criteria_values"] = criteria_values
        if dec.get("documents"):
            q_entry["documents"] = list(dec["documents"])
        if dec.get("scoring") is not None:
            q_entry["scoring"] = dec["scoring"]
        if dec.get("system_prompt"):
            q_entry["system_prompt"] = str(dec["system_prompt"])

        best_idx = max(range(len(crit_ids)), key=lambda i: norm_probs[i])
        g_entry: dict[str, Any] = {
            "type": kind,
            "choice": crit_ids[best_idx],
            "probabilities": {cid: float(p) for cid, p in zip(crit_ids, norm_probs)},
        }
        if t.get("annotation_kind"):
            g_entry["annotation_kind"] = str(t["annotation_kind"])

        questions[did] = q_entry
        gold[did] = g_entry

    if not questions:
        return [], quarantined

    case_id = str(case_row.get("case_id") or "")
    group_id = str(case_row.get("group_id") or "")
    input_hash = str(case_row.get("input_hash") or "")
    src = f"bekko/{subset_name}"
    out_row = {
        "id": case_id or f"{src}:{input_hash}",
        "source_family": "bekko",
        "source": src,
        "workflow": src,
        "state": state_str,
        "questions": _ordered_json(questions),
        "gold": _ordered_json(gold),
        "case_id": case_id,
        "group_id": group_id,
        "input_hash": input_hash,
    }
    return [out_row], quarantined
