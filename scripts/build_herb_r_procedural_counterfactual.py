#!/usr/bin/env python3
"""Generate executable procedural decision environments, counterfactual twins, and sealed `OOD-NewDomains-v1`.

Produces two zero-overlap JSONL.GZ files verified by Python ground-truth solvers:
  1. Training super-pack (`train_out`, e.g. 96,000 rows across 8 training families + counterfactual pairs)
  2. Sealed OOD benchmark (`ood_out`, e.g. 2,000 rows across 4 completely held-out rule families:
     `sealed_supply_chain_routing`, `sealed_access_control_rbac`,
     `sealed_clinical_triage_protocol`, `sealed_contract_clause_precedence`)

Zero LLM calls, 100% exact ground truth, bit-deterministic given `--seed`.
"""

from __future__ import annotations

import argparse
import gzip
import io
import json
import random
from pathlib import Path
from typing import Any, Callable


def _choice_row(
    rid: str,
    family: str,
    state: Any,
    instructions: str,
    options: list[tuple[str, str]],
    correct_idx: int,
    *,
    rng: random.Random,
    group_id: str | None = None,
    variant: str = "base",
    shuffle_options: bool = True,
) -> dict[str, Any]:
    indexed = list(enumerate(options))
    if shuffle_options:
        rng.shuffle(indexed)
    crit = {}
    gold_key = ""
    probs = {}
    for orig_i, (k, desc) in indexed:
        crit[k] = desc
        probs[k] = 1.0 if orig_i == correct_idx else 0.0
        if orig_i == correct_idx:
            gold_key = k
    return {
        "id": rid,
        "source_family": family,
        "variant": variant,
        "group_id": group_id or rid,
        "state": state,
        "questions": {
            "q": {
                "type": "choice",
                "instructions": instructions,
                "criteria": crit,
            }
        },
        "gold": {"q": gold_key},
        "teacher_probs": {"q": probs},
    }


def _gen_causal_dag_pair(idx: int, rng: random.Random) -> list[dict[str, Any]]:
    """Pearl SCM causal/intervention/counterfactual queries with fact-flip or rule-reversal twins."""
    nodes = rng.sample(["Rain", "Sprinkler", "Moisture", "Slippery", "Policy", "Traffic", "Delay", "Alert", "Load", "CacheMiss"], 4)
    a, b, c, d = nodes
    sign_ab = rng.choice([1, -1])  # +1 direct, -1 inverted
    sign_bc = rng.choice([1, -1])
    sign_cd = rng.choice([1, -1])
    obs_a = rng.choice([True, False])
    do_val = rng.choice([True, False])
    use_do = rng.choice([True, False])
    distractors = rng.sample(
        [
            "Station sensors are calibrated every Tuesday at 04:00 UTC.",
            "Historical archive retention is set to 90 calendar days.",
            "Secondary audit logging runs asynchronously on idle nodes.",
            "Maintenance windows do not alter upstream causal couplings.",
        ],
        k=2,
    )

    def _eval(a_val: bool, intervened_b: bool | None, s_ab: int, s_bc: int, s_cd: int) -> tuple[bool, bool, bool]:
        vb = intervened_b if intervened_b is not None else (a_val if s_ab == 1 else (not a_val))
        vc = vb if s_bc == 1 else (not vb)
        vd = vc if s_cd == 1 else (not vc)
        return vb, vc, vd

    def _rel(src: str, dst: str, s: int) -> str:
        return f"{dst} is HIGH if and only if {src} is HIGH." if s == 1 else f"{dst} is HIGH if and only if {src} is LOW."

    def _state_txt(a_val: bool, do_v: bool, s_ab: int, s_bc: int, s_cd: int, extra: str = "") -> str:
        lines = [
            f"Structural Causal Model (all variables binary in {{LOW, HIGH}}):",
            f"1. {_rel(a, b, s_ab)}",
            f"2. {_rel(b, c, s_bc)}",
            f"3. {_rel(c, d, s_cd)}",
            f"Observation: {a} = {'HIGH' if a_val else 'LOW'}.",
            (f"Intervention: Force do({b} := {'HIGH' if do_v else 'LOW'}), breaking incoming edges into {b}."
             if use_do else f"Condition: No intervention is applied; evaluate natural propagation from {a}."),
        ]
        if extra:
            lines.append(extra)
        return "\n".join(lines)

    _, vc0, vd0 = _eval(obs_a, do_val if use_do else None, sign_ab, sign_bc, sign_cd)
    val_label = lambda flag: "HIGH" if flag else "LOW"
    instr = f"Determine the resulting binary value of {d} (HIGH or LOW) and intermediate {c}."
    opts = [
        ("A", f"{c}={val_label(True)}, {d}={val_label(True)}"),
        ("B", f"{c}={val_label(True)}, {d}={val_label(False)}"),
        ("C", f"{c}={val_label(False)}, {d}={val_label(True)}"),
        ("D", f"{c}={val_label(False)}, {d}={val_label(False)}"),
    ]
    gold0 = (0 if vd0 else 1) if vc0 else (2 if vd0 else 3)

    # Counterfactual twin: reverse sign_bc (always flips downstream C and D under identical observation!)
    _, vc1, vd1 = _eval(obs_a, do_val if use_do else None, sign_ab, -sign_bc, sign_cd)
    gold1 = (0 if vd1 else 1) if vc1 else (2 if vd1 else 3)

    gid = f"causal_{idx}"
    return [
        _choice_row(f"{gid}_base", "proc_causal_dag", _state_txt(obs_a, do_val, sign_ab, sign_bc, sign_cd, distractors[0]), instr, opts, gold0, rng=rng, group_id=gid, variant="base"),
        _choice_row(f"{gid}_cf_rev", "proc_causal_dag", _state_txt(obs_a, do_val, sign_ab, -sign_bc, sign_cd, distractors[1]), instr, opts, gold1, rng=rng, group_id=gid, variant="rule_reversal"),
    ]


def _gen_state_machine_pair(idx: int, rng: random.Random) -> list[dict[str, Any]]:
    """Multi-device state machine with preconditions, exclusions, ordered actions, and missing-target checks."""
    rooms = ["kitchen", "living room", "bedroom", "garage", "office"]
    devs = ["light", "fan", "heater", "speaker", "lock"]
    chosen_rooms = rng.sample(rooms, 3)
    dev = rng.choice(devs)
    states = {r: rng.choice(["off", "on", "offline"]) for r in chosen_rooms}
    allow_partial = rng.choice([True, False])
    locked_room = rng.choice(chosen_rooms + [None])
    missing_req = rng.random() < 0.22

    if missing_req:
        target_desc = "a nonexistent hallway unit"
        req_text = f"Turn on the {dev} in the basement."
    else:
        excl = rng.random() < 0.35
        if excl and len(chosen_rooms) >= 2:
            ex_r = chosen_rooms[-1]
            req_rooms = chosen_rooms[:-1]
            req_text = f"Turn on every {dev} except in the {ex_r}."
        else:
            req_rooms = chosen_rooms[:2]
            req_text = f"Set the {dev} in the {req_rooms[0]} to ON, then set the {dev} in the {req_rooms[1]} to ON."

    def _decide(p_allow: bool, lk_room: str | None) -> int:
        # 0=execute_all, 1=execute_partial, 2=reject, 3=ask_clarifying
        if missing_req:
            return 3
        blocked = [r for r in req_rooms if states[r] == "offline" or r == lk_room]
        if not blocked:
            return 0
        if len(blocked) < len(req_rooms) and p_allow:
            return 1
        return 2

    def _render_sm(p_allow: bool, lk_room: str | None, extra_noise: bool) -> str:
        env_lines = [
            f"Policy: allow_partial={'true' if p_allow else 'false'}; locked_room={lk_room or 'none'}.",
            f"Device inventory ({dev}):",
        ]
        for r in chosen_rooms:
            env_lines.append(f"- {r} {dev}: status={states[r]}{' (LOCKED)' if r == lk_room else ''}")
        if extra_noise:
            env_lines.append("Telemetry Note: Firmware version 4.12.1 verified; ambient temp 21.4C.")
        env_lines.append(f"User Command: {req_text}")
        return "\n".join(env_lines)

    instr = "Select the compliant execution decision given device inventory, locks, and partial-execution policy."
    opts = [
        ("execute_all", "Execute all requested device actions in order."),
        ("execute_available", "Execute actions only on available unlocked targets and skip blocked ones."),
        ("reject_request", "Reject the request because at least one requested target is unavailable/locked and partial execution is disallowed or impossible."),
        ("ask_clarifying", "Ask a clarifying question because the requested room/device does not exist in inventory."),
    ]
    g0 = _decide(allow_partial, locked_room)
    g1 = _decide(not allow_partial, locked_room)
    gid = f"sm_{idx}"
    return [
        _choice_row(f"{gid}_base", "proc_state_machine", _render_sm(allow_partial, locked_room, False), instr, opts, g0, rng=rng, group_id=gid, variant="base"),
        _choice_row(f"{gid}_cf_pol", "proc_state_machine", _render_sm(not allow_partial, locked_room, True), instr, opts, g1, rng=rng, group_id=gid, variant="policy_flip"),
    ]


def _gen_python_trace_pair(idx: int, rng: random.Random) -> list[dict[str, Any]]:
    """Exact pure-Python execution trace predicting output or counterfactual input change."""
    vals = [rng.randint(1, 15) for _ in range(5)]
    k = rng.randint(2, 6)
    m = rng.randint(2, 5)
    mode = rng.choice(["slice_sum", "dict_accum", "str_transform", "filter_prod"])

    def _run(v: list[int], kk: int, mm: int) -> Any:
        if mode == "slice_sum":
            acc = 0
            for i, x in enumerate(v[::-1]):
                if (x + i) % mm == 0:
                    acc += x * kk
                else:
                    acc -= i
            return acc
        if mode == "dict_accum":
            d: dict[int, int] = {}
            for x in v:
                key = x % mm
                d[key] = d.get(key, 0) + (x + kk)
            return sum(d.get(j, 0) * (j + 1) for j in range(mm))
        if mode == "str_transform":
            s = "-".join(str(x + kk) for x in v if x > mm)
            return len(s) * kk + (s.count("1") if s else 0)
        prod = 1
        for x in sorted(v)[:3]:
            if x != kk:
                prod = (prod * (x + mm)) % 997
        return prod

    def _code_str(v: list[int], kk: int, mm: int) -> str:
        if mode == "slice_sum":
            return (
                f"vals = {v}\nk, m = {kk}, {mm}\nacc = 0\nfor i, x in enumerate(vals[::-1]):\n"
                f"    if (x + i) % m == 0:\n        acc += x * k\n    else:\n        acc -= i\nprint(acc)"
            )
        if mode == "dict_accum":
            return (
                f"vals = {v}\nk, m = {kk}, {mm}\nd = {{}}\nfor x in vals:\n"
                f"    key = x % m\n    d[key] = d.get(key, 0) + (x + k)\n"
                f"print(sum(d.get(j, 0) * (j + 1) for j in range(m)))"
            )
        if mode == "str_transform":
            return (
                f"vals = {v}\nk, m = {kk}, {mm}\n"
                f"s = '-'.join(str(x + k) for x in vals if x > m)\n"
                f"print(len(s) * k + (s.count('1') if s else 0))"
            )
        return (
            f"vals = {v}\nk, m = {kk}, {mm}\nprod = 1\nfor x in sorted(vals)[:3]:\n"
            f"    if x != k:\n        prod = (prod * (x + m)) % 997\nprint(prod)"
        )

    ans0 = _run(vals, k, m)
    # Generate 3 tight distinct distractors
    cands = [ans0]
    for delta in [1, -1, k, -k, m, 2, -2, k + 1]:
        cand = ans0 + delta
        if cand not in cands:
            cands.append(cand)
        if len(cands) == 4:
            break
    opts0 = [(f"opt_{i}", str(c)) for i, c in enumerate(cands)]
    instr = "Execute the Python snippet mentally step by step and choose the exact printed integer output."

    vals2 = list(vals)
    vals2[0] = vals2[0] + 1
    ans1 = _run(vals2, k + 1, m)
    cands1 = [ans1]
    for delta in [1, -1, k + 1, -k - 1, m, 3, -3]:
        cand = ans1 + delta
        if cand not in cands1:
            cands1.append(cand)
        if len(cands1) == 4:
            break
    opts1 = [(f"opt_{i}", str(c)) for i, c in enumerate(cands1)]
    gid = f"py_{idx}"
    return [
        _choice_row(f"{gid}_base", "proc_python_trace", _code_str(vals, k, m), instr, opts0, 0, rng=rng, group_id=gid, variant="base"),
        _choice_row(f"{gid}_cf_inp", "proc_python_trace", _code_str(vals2, k + 1, m), instr, opts1, 0, rng=rng, group_id=gid, variant="fact_flip"),
    ]


def _gen_multihop_deduction_pair(idx: int, rng: random.Random) -> list[dict[str, Any]]:
    """Multi-hop entity/location/access deduction with irrelevant evidence & single-fact-flip twins."""
    names = rng.sample(["Maya", "Noah", "Elena", "Tariq", "Chloe", "Sora"], 3)
    badges = rng.sample(["Red", "Blue", "Gold"], 3)
    rooms = rng.sample(["Vault", "ServerBay", "Atrium"], 3)
    times = ["08:15", "09:40", "11:05"]
    target_idx = rng.randrange(3)

    # Shuffled narrative clues
    def _build(t_idx: int, extra_distractor: bool) -> tuple[str, int]:
        clues = []
        for i in range(3):
            clues.append(f"HR Log: {names[i]} is exclusively assigned the {badges[i]} keycard.")
            clues.append(f"Access Policy: Only the {badges[i]} keycard unlocks the {rooms[i]}.")
        for i in range(3):
            # Exactly one room had the incident at times[t_idx], matching names[t_idx]
            status = "unlocked remotely and entered" if i == t_idx else "recorded zero badge swipes"
            clues.append(f"Door Audit ({times[i]}): The {rooms[i]} sensor {status}.")
        if extra_distractor:
            clues.append("Cafeteria Menu Notice: Espresso bar closes early at 15:00 for descaling.")
            clues.append("Security Bulletin: Visitor badges expire at midnight regardless of escort.")
        rng.shuffle(clues)
        txt = "Case Evidence Log:\n" + "\n".join(f"- {c}" for c in clues)
        return txt, t_idx

    s0, g0 = _build(target_idx, False)
    new_target = (target_idx + 1) % 3
    s1, g1 = _build(new_target, True)
    instr = "Following keycard assignments and door audit records, who unlocked and entered a secured room, or is evidence insufficient?"
    opts = [(names[i], f"{names[i]} (entered {rooms[i]} with {badges[i]} keycard)") for i in range(3)]
    opts.append(("insufficient_evidence", "Cannot be uniquely determined from the evidence log."))

    gid = f"mhop_{idx}"
    out = [
        _choice_row(f"{gid}_base", "proc_multihop_deduction", s0, instr, opts, g0, rng=rng, group_id=gid, variant="base"),
        _choice_row(f"{gid}_cf_fact", "proc_multihop_deduction", s1, instr, opts, g1, rng=rng, group_id=gid, variant="fact_flip"),
    ]
    # Every 4th pair, include an evidence-removal counterfactual where decisive audit is stripped!
    if idx % 4 == 0:
        clues_miss = [
            f"HR Log: {names[i]} is exclusively assigned the {badges[i]} keycard." for i in range(3)
        ] + [
            f"Access Policy: Only the {badges[i]} keycard unlocks the {rooms[i]}." for i in range(3)
        ] + [
            "Door Audit: Door sensor logs for all three rooms were purged before backup."
        ]
        rng.shuffle(clues_miss)
        out.append(
            _choice_row(
                f"{gid}_cf_rem",
                "proc_multihop_deduction",
                "Case Evidence Log:\n" + "\n".join(f"- {c}" for c in clues_miss),
                instr,
                opts,
                3,
                rng=rng,
                group_id=gid,
                variant="remove_evidence",
            )
        )
    return out


def _gen_arithmetic_pair(idx: int, rng: random.Random) -> list[dict[str, Any]]:
    """Exact multi-step word arithmetic (rates, discounts, inventory) with operand flip counterfactual."""
    start = rng.randint(40, 200)
    ship_per_hr = rng.randint(4, 15)
    hours = rng.randint(3, 8)
    restock = rng.randint(15, 60)
    pct_defect = rng.choice([10, 20, 25])
    # Ensure exact integer arithmetic on percentage!
    rem_before = (start - ship_per_hr * hours + restock)
    # Adjust restock so rem_before is positive & divisible by 20
    rem_before = max(20, (rem_before // 20) * 20)
    restock = rem_before - (start - ship_per_hr * hours)
    while restock < 0:
        restock += 20
        rem_before += 20
    ans0 = rem_before * (100 - pct_defect) // 100

    def _state(h: int, r: int, pct: int) -> str:
        return (
            f"A depot opens with {start} sealed units. For {h} hours, trucks dispatch {ship_per_hr} units/hour. "
            f"After dispatch ends, a delivery adds {r} units. Finally, {pct}% of the current total units are quarantined for inspection."
        )

    def _opts(ans: int, rem: int, pct: int) -> list[tuple[str, str]]:
        wrong1 = ans + rem * pct // 100  # forgot quarantine
        wrong2 = ans + ship_per_hr
        wrong3 = max(1, ans - ship_per_hr)
        vals = []
        for x in [ans, wrong1, wrong2, wrong3, ans + 5, max(0, ans - 5)]:
            if x not in vals:
                vals.append(x)
            if len(vals) == 4:
                break
        return [(f"val_{i}", f"{v} units") for i, v in enumerate(vals)]

    instr = "How many usable units remain in inventory at the end of the shift?"
    gid = f"arith_{idx}"
    # Flip hours + restock cleanly
    h1 = hours + 1
    rem1 = rem_before - ship_per_hr
    if rem1 % 20 != 0 or rem1 <= 0:
        rem1 = rem_before + 20
        r1 = restock + ship_per_hr + 20
    else:
        r1 = restock
    ans1 = rem1 * (100 - pct_defect) // 100
    return [
        _choice_row(f"{gid}_base", "proc_arithmetic", _state(hours, restock, pct_defect), instr, _opts(ans0, rem_before, pct_defect), 0, rng=rng, group_id=gid, variant="base"),
        _choice_row(f"{gid}_cf_op", "proc_arithmetic", _state(h1, r1, pct_defect), instr, _opts(ans1, rem1, pct_defect), 0, rng=rng, group_id=gid, variant="fact_flip"),
    ]


def _gen_policy_arbiter_pair(idx: int, rng: random.Random) -> list[dict[str, Any]]:
    """Conflicting priority rules, exceptions, and rule-reversal counterfactuals."""
    amount = rng.choice([250, 1200, 5500, 12000])
    tier = rng.choice(["standard", "enterprise", "government"])
    weekend = rng.choice([True, False])
    cfo_override = rng.choice([True, False])
    freeze_active = rng.choice([True, False])

    def _solve(is_freeze: bool, rev_override: bool) -> int:
        # 0=approve, 1=manual_review, 2=block
        if not rev_override:
            if is_freeze and tier != "government":
                return 2
            if cfo_override:
                return 0
            if amount > 5000 or weekend:
                return 1
            return 0
        else:
            # Rule reversal: CFO override beats freeze, government excluded from auto-approve on weekend
            if cfo_override:
                return 0
            if is_freeze:
                return 2
            if amount > 5000 or (weekend and tier == "government"):
                return 1
            return 0

    def _state(is_freeze: bool, rev_override: bool) -> str:
        rules = (
            "1. If freeze_active is true AND tier != government -> BLOCK (highest priority).\n"
            "2. Else if cfo_override is true -> APPROVE.\n"
            "3. Else if amount > 5000 OR weekend is true -> MANUAL_REVIEW.\n"
            "4. Otherwise -> APPROVE."
            if not rev_override else
            "1. If cfo_override is true -> APPROVE (highest priority).\n"
            "2. Else if freeze_active is true -> BLOCK.\n"
            "3. Else if amount > 5000 OR (weekend is true AND tier == government) -> MANUAL_REVIEW.\n"
            "4. Otherwise -> APPROVE."
        )
        return (
            f"Precedence Rules (first matching rule wins):\n{rules}\n\n"
            f"Request Attributes: amount=${amount}, tier={tier}, weekend={weekend}, cfo_override={cfo_override}, freeze_active={is_freeze}."
        )

    opts = [
        ("APPROVE", "Auto-approve transaction immediately."),
        ("MANUAL_REVIEW", "Route transaction to compliance manual review queue."),
        ("BLOCK", "Block transaction due to policy freeze/restriction."),
    ]
    instr = "Evaluate the transaction under the ordered precedence rules."
    gid = f"pol_{idx}"
    return [
        _choice_row(f"{gid}_base", "proc_policy_arbiter", _state(freeze_active, False), instr, opts, _solve(freeze_active, False), rng=rng, group_id=gid, variant="base"),
        _choice_row(f"{gid}_cf_rev", "proc_policy_arbiter", _state(freeze_active, True), instr, opts, _solve(freeze_active, True), rng=rng, group_id=gid, variant="rule_reversal"),
    ]


def _gen_symbolic_rule_pair(idx: int, rng: random.Random) -> list[dict[str, Any]]:
    """Arbitrary symbolic transition automaton + rule swap counterfactual."""
    states_pool = ["Q0", "Q1", "Q2", "Q3"]
    syms = ["@", "#", "$"]
    trans = {st: {sy: rng.choice(states_pool) for sy in syms} for st in states_pool}
    init_st = rng.choice(states_pool)
    seq = [rng.choice(syms) for _ in range(rng.randint(4, 6))]

    def _run(tr: dict[str, dict[str, str]], s0: str, w: list[str]) -> str:
        cur = s0
        for ch in w:
            cur = tr[cur][ch]
        return cur

    def _render(tr: dict[str, dict[str, str]], s0: str, w: list[str]) -> str:
        tbl = "\n".join(f"  {st}: " + ", ".join(f"on '{sy}' -> {tr[st][sy]}" for sy in syms) for st in states_pool)
        return f"Deterministic Finite Automaton Transition Table:\n{tbl}\n\nStart State: {s0}\nInput Tape: {' '.join(w)}"

    out0 = _run(trans, init_st, seq)
    # Swap one symbol transition for counterfactual
    trans2 = {st: dict(m) for st, m in trans.items()}
    st_flip = rng.choice(states_pool)
    sy_flip = seq[len(seq) // 2]
    trans2[st_flip][sy_flip] = states_pool[(states_pool.index(trans2[st_flip][sy_flip]) + 1) % 4]
    # Also ensure last transition changes by picking active middle state if needed
    mid_st = _run(trans, init_st, seq[: len(seq) // 2])
    trans2[mid_st][sy_flip] = states_pool[(states_pool.index(trans2[mid_st][sy_flip]) + 1) % 4]
    out1 = _run(trans2, init_st, seq)

    opts = [(s, f"Halts in final state {s}") for s in states_pool]
    instr = "Trace the transition table from the start state across every input symbol and determine the final halting state."
    gid = f"sym_{idx}"
    return [
        _choice_row(f"{gid}_base", "proc_symbolic_rule", _render(trans, init_st, seq), instr, opts, states_pool.index(out0), rng=rng, group_id=gid, variant="base"),
        _choice_row(f"{gid}_cf_tr", "proc_symbolic_rule", _render(trans2, init_st, seq), instr, opts, states_pool.index(out1), rng=rng, group_id=gid, variant="rule_reversal"),
    ]


def _gen_resource_elig_pair(idx: int, rng: random.Random) -> list[dict[str, Any]]:
    """Multi-constraint grant/quota eligibility with single-threshold counterfactual."""
    budget = rng.randint(50, 200)
    min_score = rng.randint(60, 85)
    ask = rng.randint(30, 150)
    score = rng.randint(50, 95)
    accredited = rng.choice([True, False])
    prior_default = rng.choice([True, False])

    def _decide(a: int, sc: int, acc: bool, pdef: bool) -> int:
        # 0=award_full, 1=award_capped (if ask > budget//2 but accredited and high score), 2=defer, 3=deny
        if pdef or not acc:
            return 3
        if sc < min_score:
            return 2 if sc >= min_score - 10 else 3
        if a <= budget:
            return 0
        return 1 if sc >= min_score + 10 else 2

    def _state(a: int, sc: int, acc: bool, pdef: bool) -> str:
        return (
            f"Grant Program Rules:\n"
            f"- Any prior_default or non-accredited applicant -> DENY.\n"
            f"- Score < {min_score - 10} -> DENY; Score in [{min_score - 10}, {min_score - 1}] -> DEFER.\n"
            f"- Score >= {min_score} and ask <= budget (${budget}) -> AWARD_FULL.\n"
            f"- Score >= {min_score} and ask > budget (${budget}): if score >= {min_score + 10} -> AWARD_CAPPED else DEFER.\n\n"
            f"Applicant Profile: ask=${a}, score={sc}, accredited={acc}, prior_default={pdef}."
        )

    opts = [
        ("AWARD_FULL", "Approve full requested amount."),
        ("AWARD_CAPPED", "Approve capped award up to available budget."),
        ("DEFER", "Defer to next cycle / waitlist."),
        ("DENY", "Reject application."),
    ]
    instr = "Classify the grant application outcome."
    gid = f"res_{idx}"
    return [
        _choice_row(f"{gid}_base", "proc_resource_elig", _state(ask, score, accredited, prior_default), instr, opts, _decide(ask, score, accredited, prior_default), rng=rng, group_id=gid, variant="base"),
        _choice_row(f"{gid}_cf_flip", "proc_resource_elig", _state(ask, min_score + 12, True, False), instr, opts, _decide(ask, min_score + 12, True, False), rng=rng, group_id=gid, variant="fact_flip"),
    ]


# ---------------- 4 STRICTLY SEALED OOD NEW-DOMAIN FAMILIES ----------------

def _gen_sealed_supply_chain(idx: int, rng: random.Random) -> dict[str, Any]:
    haz = rng.choice(["NONE", "FLAMMABLE", "BIO"])
    temp_c = rng.randint(-25, 30)
    customs_hold = rng.choice([True, False])
    sla_hrs = rng.choice([6, 12, 24, 48])
    dist_km = rng.randint(100, 3000)
    # Completely novel rule structure unseen in training:
    # Hub A (Cold/Bio, no Customs hold, dist <= 1500)
    # Hub B (Haz Flammable allowed, any temp > 0, no Customs hold)
    # Quarantined Bonded Depot (if customs_hold or (haz=='BIO' and temp_c > 8))
    # Express Air Charter (sla_hrs <= 12 and dist_km > 800 and haz == 'NONE' and not customs_hold)
    if customs_hold or (haz == "BIO" and temp_c > 8):
        gold = 2
    elif sla_hrs <= 12 and dist_km > 800 and haz == "NONE":
        gold = 3
    elif haz == "FLAMMABLE" or (temp_c > 0 and haz == "NONE"):
        gold = 1
    else:
        gold = 0

    state = (
        f"Logistics Tariff & Cold-Chain Matrix:\n"
        f"- Route to BONDED_QUARANTINE if customs_hold=true OR (hazard=BIO AND required_temp_c > 8).\n"
        f"- Else route to AIR_CHARTER if sla_hrs <= 12 AND distance_km > 800 AND hazard=NONE.\n"
        f"- Else route to HAZMAT_HUB_B if hazard=FLAMMABLE OR (required_temp_c > 0 AND hazard=NONE).\n"
        f"- Otherwise route to CRYO_HUB_A.\n\n"
        f"Manifest #{idx}: hazard={haz}, required_temp_c={temp_c}, customs_hold={customs_hold}, sla_hrs={sla_hrs}, distance_km={dist_km}."
    )
    opts = [
        ("CRYO_HUB_A", "Dispatch to Cryogenic Hub A"),
        ("HAZMAT_HUB_B", "Dispatch to Hazmat Surface Hub B"),
        ("BONDED_QUARANTINE", "Hold at Bonded Customs Quarantine Depot"),
        ("AIR_CHARTER", "Expedite via Dedicated Express Air Charter"),
    ]
    return _choice_row(f"ood_sc_{idx}", "sealed_supply_chain_routing", state, "Select the mandatory logistics routing destination.", opts, gold, rng=rng)


def _gen_sealed_rbac(idx: int, rng: random.Random) -> dict[str, Any]:
    role = rng.choice(["viewer", "operator", "auditor", "admin"])
    explicit_deny = rng.choice([True, False])
    mfa_verified = rng.choice([True, False])
    break_glass_valid = rng.choice([True, False])
    action = rng.choice(["read", "write", "delete_key"])
    zone = rng.choice(["corp_vpn", "public_net"])

    if explicit_deny:
        gold = 3  # DENY_EXPLICIT
    elif not mfa_verified or zone == "public_net":
        gold = 2 if (break_glass_valid and role == "admin") else 3
        if not break_glass_valid or role != "admin":
            gold = 1 if action == "read" and role == "viewer" and mfa_verified else 3
    elif role == "admin" or (role == "operator" and action in ("read", "write")):
        gold = 0
    elif role == "auditor" and action == "read":
        gold = 0
    elif role == "viewer" and action == "read":
        gold = 0
    else:
        gold = 3

    # Make rule string 1:1 with logic
    state = (
        f"Zero-Trust IAM Evaluation Order:\n"
        f"R1: If explicit_deny=true -> DENY.\n"
        f"R2: If (mfa_verified=false OR network_zone=public_net): allow ONLY as BREAK_GLASS if role=admin AND break_glass_valid=true; otherwise DENY.\n"
        f"R3: If mfa_verified=true AND network_zone=corp_vpn:\n"
        f"    - admin may perform any action -> ALLOW\n"
        f"    - operator may perform read or write -> ALLOW (delete_key -> STEP_UP_APPROVAL)\n"
        f"    - auditor/viewer may perform read -> ALLOW (anything else -> DENY).\n\n"
        f"Principal Context: role={role}, action={action}, explicit_deny={explicit_deny}, mfa_verified={mfa_verified}, network_zone={zone}, break_glass_valid={break_glass_valid}."
    )
    # Recompute exact matching gold for R1..R3
    if explicit_deny:
        gold = 3
    elif (not mfa_verified) or zone == "public_net":
        gold = 2 if (role == "admin" and break_glass_valid) else 3
    elif role == "admin":
        gold = 0
    elif role == "operator":
        gold = 0 if action in ("read", "write") else 1
    elif role in ("auditor", "viewer") and action == "read":
        gold = 0
    else:
        gold = 3

    opts = [
        ("ALLOW", "Grant normal authenticated access."),
        ("STEP_UP_APPROVAL", "Require dual-custody step-up approval before key deletion."),
        ("BREAK_GLASS", "Grant time-boxed emergency break-glass session with pager alert."),
        ("DENY", "Deny access immediately."),
    ]
    return _choice_row(f"ood_rbac_{idx}", "sealed_access_control_rbac", state, "Determine the IAM authorization decision.", opts, gold, rng=rng)


def _gen_sealed_triage(idx: int, rng: random.Random) -> dict[str, Any]:
    spo2 = rng.randint(84, 99)
    map_bp = rng.randint(52, 95)
    lactate = round(rng.uniform(0.8, 5.5), 1)
    preg = rng.choice([True, False])
    penicillin_allergy = rng.choice([True, False])

    if spo2 < 90 or map_bp < 65 or lactate >= 4.0:
        gold = 0 if not penicillin_allergy else 1  # RED_STANDARD vs RED_ALT_ABX
    elif spo2 < 94 or lactate >= 2.0:
        gold = 2  # YELLOW_OBS
    elif preg:
        gold = 2  # Obstetric precaution monitoring
    else:
        gold = 3  # GREEN_DISCHARGE

    state = (
        f"Emergency Triage Sepsis & Hypoxia Protocol:\n"
        f"- CRITICAL (Code Red) if SpO2 < 90 OR MAP < 65 OR Lactate >= 4.0.\n"
        f"  -> Assign RED_BETA_LACTAM unless penicillin_allergy=true, in which case assign RED_ALT_REGIMEN.\n"
        f"- Else URGENT_OBS if SpO2 < 94 OR Lactate >= 2.0 OR pregnant=true.\n"
        f"- Else ROUTINE_OUTPATIENT.\n\n"
        f"Vitals & Flags: SpO2={spo2}%, MAP={map_bp} mmHg, Lactate={lactate} mmol/L, pregnant={preg}, penicillin_allergy={penicillin_allergy}."
    )
    opts = [
        ("RED_BETA_LACTAM", "Immediate ICU resuscitation + standard beta-lactam bundle."),
        ("RED_ALT_REGIMEN", "Immediate ICU resuscitation + non-penicillin alternative antibiotic bundle."),
        ("URGENT_OBS", "Admit to monitored observation bay with 2-hour repeat lactate."),
        ("ROUTINE_OUTPATIENT", "Clear for routine outpatient care."),
    ]
    return _choice_row(f"ood_tri_{idx}", "sealed_clinical_triage_protocol", state, "Select the protocol-compliant clinical triage pathway.", opts, gold, rng=rng)


def _gen_sealed_contract(idx: int, rng: random.Random) -> dict[str, Any]:
    cap_mult = rng.choice([1, 2, 3])
    fees = rng.choice([50000, 100000])
    claim = rng.randint(40000, 350000)
    breach_type = rng.choice(["IP_INDEMNITY", "CONFIDENTIALITY", "SLA_UPTIME", "DATA_LOSS"])
    amendment_waived_cap = rng.choice([True, False])
    cure_days = rng.randint(5, 40)

    cap = cap_mult * fees
    if breach_type == "IP_INDEMNITY" or amendment_waived_cap:
        gold = 0  # UNCAPPED_LIABLE
    elif cure_days <= 30 and breach_type == "SLA_UPTIME":
        gold = 3  # CURED_NO_LIABILITY
    elif claim <= cap:
        gold = 1  # FULL_CLAIM_UNDER_CAP
    else:
        gold = 2  # CAPPED_PAYOUT

    state = (
        f"Master Services Agreement + 2026 Amendment #2:\n"
        f"- Section 8.1 General Liability Cap = {cap_mult}x annual fees (${fees:,} => ${cap:,}).\n"
        f"- Section 8.2 Carve-Out: IP_INDEMNITY claims are UNCAPPED. Amendment #2 ({amendment_waived_cap}): waives Section 8.1 cap for all claims if true.\n"
        f"- Section 9.4 Cure Window: SLA_UPTIME breaches cured within <= 30 days incur zero monetary liability.\n\n"
        f"Dispute Record: breach_type={breach_type}, claimed_damages=${claim:,}, days_to_cure={cure_days}, amendment_waived_cap={amendment_waived_cap}."
    )
    opts = [
        ("UNCAPPED_LIABLE", "Vendor is liable for full uncapped claimed damages."),
        ("FULL_CLAIM_UNDER_CAP", "Claim falls within general liability cap; pay claimed amount."),
        ("CAPPED_PAYOUT", "Liability is capped at the contractual maximum."),
        ("CURED_NO_LIABILITY", "Zero monetary liability due to timely cure window."),
    ]
    return _choice_row(f"ood_law_{idx}", "sealed_contract_clause_precedence", state, "Determine the vendor's contractual liability exposure.", opts, gold, rng=rng)


TRAIN_GENERATORS: list[tuple[str, Callable[[int, random.Random], list[dict[str, Any]]]]] = [
    ("causal_dag", _gen_causal_dag_pair),
    ("state_machine", _gen_state_machine_pair),
    ("python_trace", _gen_python_trace_pair),
    ("multihop_deduction", _gen_multihop_deduction_pair),
    ("arithmetic", _gen_arithmetic_pair),
    ("policy_arbiter", _gen_policy_arbiter_pair),
    ("symbolic_rule", _gen_symbolic_rule_pair),
    ("resource_elig", _gen_resource_elig_pair),
]

OOD_GENERATORS: list[Callable[[int, random.Random], dict[str, Any]]] = [
    _gen_sealed_supply_chain,
    _gen_sealed_rbac,
    _gen_sealed_triage,
    _gen_sealed_contract,
]


def _write_gz(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.GzipFile(filename=str(path), mode="wb", mtime=0) as gz:
        with io.TextIOWrapper(gz, encoding="utf-8") as fh:
            for r in rows:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")


def main() -> int:
    ap = argparse.ArgumentParser(description="Build executable procedural counterfactual pack and sealed OOD-NewDomains-v1.")
    ap.add_argument("--train-out", type=Path, required=True)
    ap.add_argument("--ood-out", type=Path, required=True)
    ap.add_argument("--train-target", type=int, default=96000)
    ap.add_argument("--ood-per-family", type=int, default=500)
    ap.add_argument("--seed", type=int, default=20261213)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    train_rows: list[dict[str, Any]] = []
    idx = 0
    while len(train_rows) < args.train_target:
        for _, fn in TRAIN_GENERATORS:
            train_rows.extend(fn(idx, rng))
            idx += 1
            if len(train_rows) >= args.train_target:
                break
    train_rows = train_rows[: args.train_target]

    ood_rng = random.Random(args.seed + 99991)
    ood_rows: list[dict[str, Any]] = []
    for f_i, fn in enumerate(OOD_GENERATORS):
        for k in range(args.ood_per_family):
            ood_rows.append(fn(f_i * 100000 + k, ood_rng))

    _write_gz(args.train_out, train_rows)
    _write_gz(args.ood_out, ood_rows)
    print(json.dumps({"train_rows": len(train_rows), "ood_rows": len(ood_rows), "train_out": str(args.train_out), "ood_out": str(args.ood_out)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
