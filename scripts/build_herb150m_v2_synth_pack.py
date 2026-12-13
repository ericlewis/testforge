#!/usr/bin/env python3
"""Programmatic & Multi-Task Synthetic Decision Pack Builder for `Herb-150M v2`.

Covers all 11 benchmark skill families where `vela3.1-pico-150m` leads `Herb-150M`,
plus format/wording/key invariance and multi-question-per-state diversity, using
100% fresh programmatic worlds (zero test-item strings or seeds).

Families covered:
  1. state_machine   (#9 Home-Appliance / Fleet-Ops / Lab-Automation style 20-scenario JSON state execution)
  2. causal_scm      (#44 CLadder style 3-rung associational / interventional do() / counterfactual SCMs)
  3. chord_harmony   (#22 POP909 style MIDI pitch-class chord inference from beat intervals & keys)
  4. bbh_logic       (#58 BBH style Boolean, shuffled tracking, dates, navigation, deduction, lies, fallacies, Dyck, arithmetic)
  5. clinical_nli    (#42 NLI4CT style structured clinical-trial cohort/eligibility/adverse-events entailment)
  6. math_distract   (#30 GSM8K style multi-step word arithmetic with cross-problem hard numeric distractors)
  7. sata_multi      (#33 SATA-Bench style per-candidate yes/no multi-answer constraint checking)
  8. hallucination   (#59 RAGTruth style groundedness / unsupported claim detection)
  9. preference_rubric (#20 BPoMP / #50 Habermas style pairwise preference & consensus rubric judgment)
 10. knowledge_hard10 (#57 MMLU-Pro style 10-option science/logic/quantitative reasoning with plausible distractors)
 11. invariance_aug  (key renaming, option shuffling, paraphrase templates, described noul, compact/pretty JSON)
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import heapq
import json
import math
import random
from pathlib import Path
from typing import Any


ROOTS = ("C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B")
CHORD_TEMPLATES: dict[str, tuple[int, ...]] = {
    "M": (0, 4, 7),
    "m": (0, 3, 7),
    "dim": (0, 3, 6),
    "aug": (0, 4, 8),
    "sus2": (0, 2, 7),
    "sus4": (0, 5, 7),
    "7": (0, 4, 7, 10),
    "maj7": (0, 4, 7, 11),
    "m7": (0, 3, 7, 10),
    "half-dim7": (0, 3, 6, 10),
    "dim7": (0, 3, 6, 9),
    "mMaj7": (0, 3, 7, 11),
    "aug7": (0, 4, 8, 10),
}
CHORD_VOCAB: dict[tuple[int, ...], str] = {}
for _r in range(12):
    for _cname, _ints in CHORD_TEMPLATES.items():
        pc = tuple(sorted((_r + x) % 12 for x in _ints))
        CHORD_VOCAB.setdefault(pc, [])
        CHORD_VOCAB[pc].append(f"{ROOTS[_r]}{_cname}")
CHORD_NAMES: dict[tuple[int, ...] | str, str] = {pc: " / ".join(ns) for pc, ns in CHORD_VOCAB.items()}
CHORD_NAMES["NoChord"] = "NoChord"
CHORD_NAMES["Other"] = "Other"


def _make_criteria(rng: random.Random, options_list: list[str], gold_text: str, *, style: str) -> tuple[dict[str, str], str]:
    opts = list(dict.fromkeys(options_list))
    if gold_text not in opts:
        opts = [gold_text] + opts
    rng.shuffle(opts)
    crit: dict[str, str] = {}
    gold_key = ""
    for i, val in enumerate(opts):
        if style == "hash":
            k = "k_" + hashlib.sha256(f"{rng.random()}:{i}:{val}".encode()).hexdigest()[:8]
        elif style == "opt":
            k = f"option_{i}"
        else:
            k = f"choice_{chr(ord('A') + i)}" if i < 26 else f"opt_{i}"
        crit[k] = val
        if val == gold_text:
            gold_key = k
    return crit, gold_key


def _row(
    rid: str,
    family: str,
    state: Any,
    kind: str,
    instructions: str,
    criteria: dict[str, str] | list[str],
    gold: str,
    *,
    lang: str = "en",
) -> dict[str, Any]:
    return {
        "id": rid,
        "source": f"herb150m_v2_synth:{family}",
        "family": family,
        "language": lang,
        "state": state,
        "kind": kind,
        "instructions": instructions,
        "criteria": criteria,
        "gold": gold,
    }


# ---------------------------------------------------------------------------
# 1. State Machine & Multi-Device Execution (#9 Home appliances generalized)
# ---------------------------------------------------------------------------
_DOMAINS = (
    ("studio", ["control_booth", "live_room", "iso_booth", "lobby", "patch_bay"]),
    ("greenhouse", ["north_bay", "seed_room", "hydro_zone", "packing_shed", "courtyard"]),
    ("clinic", ["triage", "exam_one", "lab_bench", "supply_closet", "waiting_hall"]),
    ("workshop", ["cnc_bay", "paint_booth", "wood_Bench", "loading_dock", "storage"]),
    ("habitat", ["atrium", "reading_nook", "sleep_pod", "pantry", "terrace"]),
    ("datacenter", ["rack_alpha", "rack_beta", "cooling_corridor", "staging", "vestibule"]),
)

_SCENARIOS = (
    "exact_toggle",
    "zone_except",
    "named_group",
    "duplicate_name",
    "already_satisfied",
    "range_reject",
    "atomic_block",
    "future_schedule",
    "conditional_rule",
    "power_filter",
    "context_pronoun",
    "missing_device",
    "relative_level",
    "zone_alias_ambiguous",
    "last_wins",
    "partial_unavailable",
    "security_policy",
    "ordered_sequence",
    "group_exception",
    "status_query",
)


def gen_state_machine_rows(rng: random.Random, target_rows: int) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    idx = 0
    while len(rows) < target_rows:
        dom_name, raw_zones = _DOMAINS[idx % len(_DOMAINS)]
        zones = [z.lower().replace("_", " ") for z in raw_zones]
        perm_z = list(zones)
        rng.shuffle(perm_z)
        l_names = ["Flood Lamp", "Track Spot", "Task Bar", "Strip Light", "Beacon"]
        p_names = ["Brew Unit", "Filter Fan", "Thermal Mat", "Bench Outlet", "Heater Coil"]
        devices: list[dict[str, Any]] = []
        for i, z in enumerate(perm_z):
            zslug = z.replace(" ", "_")
            devices.append(
                {
                    "id": f"{zslug}_light",
                    "name": "Monitor Light" if i in (0, 4) else l_names[i],
                    "zone": z,
                    "kind": "light",
                    "available": True,
                    "power": bool(rng.getrandbits(1)),
                    "level": rng.choice([15, 25, 45, 65, 80]),
                    "watts": 9 + i * 3,
                }
            )
            devices.append(
                {
                    "id": f"{zslug}_unit",
                    "name": p_names[i],
                    "zone": z,
                    "kind": "appliance",
                    "available": True,
                    "power": bool(rng.getrandbits(1)),
                    "watts": rng.choice([75, 220, 650, 1100, 1600]),
                }
            )
        therm_id = f"{perm_z[0].replace(' ', '_')}_climate"
        spk_id = f"{perm_z[1].replace(' ', '_')}_audio"
        lock_id = f"{perm_z[3].replace(' ', '_')}_hatch"
        devices.extend(
            [
                {
                    "id": therm_id,
                    "name": "Climate Controller",
                    "zone": perm_z[0],
                    "kind": "thermostat",
                    "available": True,
                    "power": True,
                    "temperature": rng.randint(18, 24),
                    "min_temperature": 16,
                    "max_temperature": 27,
                    "watts": 4,
                },
                {
                    "id": spk_id,
                    "name": "Intercom Speaker",
                    "zone": perm_z[1],
                    "kind": "speaker",
                    "available": True,
                    "power": bool(rng.getrandbits(1)),
                    "volume": rng.choice([20, 35, 50]),
                    "watts": 15,
                },
                {
                    "id": lock_id,
                    "name": "Service Latch",
                    "zone": perm_z[3],
                    "kind": "lock",
                    "available": True,
                    "locked": bool(rng.getrandbits(1)),
                    "watts": 2,
                },
            ]
        )
        world: dict[str, Any] = {
            "facility": f"{dom_name}_{idx}",
            "now": f"2026-0{(idx % 9) + 1}-14T{10 + (idx % 12):02d}:15:00Z",
            "outside_temperature": rng.randint(6, 29),
            "zones": perm_z,
            "zone_aliases": {"rear wing": [perm_z[2], perm_z[3]]},
            "devices": devices,
            "groups": {
                "shift_end": [devices[1]["id"], devices[3]["id"], spk_id],
                "primary_floor": [devices[0]["id"], devices[1]["id"], devices[2]["id"], devices[3]["id"]],
            },
            "policy": {"security_mode": "normal", "multi_action": "atomic", "allow_partial": False},
            "rules": [],
            "schedules": [],
        }
        sc = _SCENARIOS[idx % len(_SCENARIOS)]
        dev_map = {d["id"]: d for d in devices}
        l0, a0, l1, a1, l4 = devices[0], devices[1], devices[2], devices[3], devices[8]
        therm, spk, lock = dev_map[therm_id], dev_map[spk_id], dev_map[lock_id]

        ops: list[list[Any]] = []
        candidates: list[str] = []
        status = "execute"
        req = ""
        rule_cond = ""
        sched_at = ""
        q_target = ""

        if sc == "exact_toggle":
            tgt = not a0["power"]
            ops = [[a0["id"], "power", tgt]]
            req = f"Switch {'on' if tgt else 'off'} the {a0['name'].lower()}."
        elif sc == "zone_except":
            targets = [d["id"] for d in devices if d["zone"] == perm_z[0] and d["id"] != l0["id"] and "power" in d]
            ops = [[tid, "power", False] for tid in targets]
            req = f"Turn off everything in {perm_z[0]} except the {l0['name'].lower()}."
        elif sc == "named_group":
            ops = [[tid, "power", False] for tid in world["groups"]["shift_end"]]
            req = "Shut off all devices in the shift_end group."
        elif sc == "duplicate_name":
            status = "clarify"
            candidates = [l0["id"], l4["id"]]
            req = "Dim the Monitor Light to 35%."
        elif sc == "already_satisfied":
            l1["power"] = True
            l1["level"] = 60
            ops = [[l1["id"], "power", True], [l1["id"], "level", 60]]
            req = f"Ensure the {l1['name'].lower()} in {l1['zone']} is powered on at 60% level."
        elif sc == "range_reject":
            status = "unsupported"
            ops = [[therm["id"], "temperature", 38]]
            req = "Set the climate controller to 38 degrees."
        elif sc == "atomic_block":
            a1["available"] = False
            status = "blocked"
            ops = [[l1["id"], "power", True], [a1["id"], "power", True]]
            req = f"Power on both the {l1['name'].lower()} and the {a1['name'].lower()} atomically."
        elif sc == "future_schedule":
            status = "schedule"
            sched_at = "22:30"
            ops = [[lock["id"], "locked", True], [l0["id"], "power", False]]
            req = f"At 22:30, lock the {lock['name'].lower()} and turn off {l0['id']}."
        elif sc == "conditional_rule":
            status = "rule"
            rule_cond = "outside_temperature < 10"
            ops = [[therm["id"], "temperature", 22]]
            req = "Whenever the outside temperature drops below 10 degrees, set the climate controller to 22."
        elif sc == "power_filter":
            high = [d["id"] for d in devices if d.get("watts", 0) >= 500 and "power" in d]
            for tid in high:
                dev_map[tid]["power"] = True
            ops = [[tid, "power", False] for tid in high]
            req = "Power down all high-draw devices rated at 500W or higher."
        elif sc == "context_pronoun":
            world["recent_focus"] = spk["id"]
            ops = [[spk["id"], "volume", 55], [spk["id"], "power", True]]
            req = "Turn it on and raise its volume to 55."
        elif sc == "missing_device":
            status = "unsupported"
            req = "Start the rooftop solar inverter in sector 9."
        elif sc == "relative_level":
            l1["power"] = True
            new_lv = min(100, l1["level"] + 20)
            ops = [[l1["id"], "level", new_lv]]
            req = f"Boost the {l1['name'].lower()} by 20%."
        elif sc == "zone_alias_ambiguous":
            status = "clarify"
            candidates = [d["id"] for d in devices if d["zone"] in world["zone_aliases"]["rear wing"]]
            req = "Turn off the lights in the rear wing."
        elif sc == "last_wins":
            tgt = True if idx % 2 == 0 else False
            ops = [[l1["id"], "power", tgt]]
            req = f"Turn {'off' if tgt else 'on'} the {l1['name'].lower()} — actually scratch that, turn it {'on' if tgt else 'off'}."
        elif sc == "partial_unavailable":
            a0["power"] = False
            a1["available"] = False
            world["policy"]["allow_partial"] = True
            world["policy"]["multi_action"] = "best_effort"
            status = "execute_partial"
            ops = [[a0["id"], "power", True], [a1["id"], "power", True]]
            req = f"Power on {a0['name'].lower()} and {a1['name'].lower()}; apply whichever are online."
        elif sc == "security_policy":
            world["policy"]["security_mode"] = "locked_down"
            lock["locked"] = True
            status = "blocked"
            ops = [[lock["id"], "locked", False]]
            req = f"Unlock the {lock['name'].lower()} immediately."
        elif sc == "ordered_sequence":
            world["policy"]["multi_action"] = "ordered"
            l1["power"] = True
            ops = [[l1["id"], "power", False], [l1["id"], "level", 35], [l1["id"], "power", True]]
            req = f"Switch off {l1['name'].lower()}, set its level to 35%, then switch it back on."
        elif sc == "group_exception":
            targets = [tid for tid in world["groups"]["primary_floor"] if tid != a0["id"] and "power" in dev_map[tid]]
            for tid in targets:
                dev_map[tid]["power"] = True
            ops = [[tid, "power", False] for tid in targets]
            req = f"Turn off primary_floor devices, keeping the {a0['name'].lower()} untouched."
        else:
            status = "query"
            q_target = therm["id"]
            req = "What temperature is the climate controller currently set to?"

        # Execute world state transition deterministically
        final_map = {d["id"]: dict(d) for d in devices}
        changed: list[list[Any]] = []
        actual_status = status
        if status in ("execute", "execute_partial"):
            for did, prop, val in ops:
                d = final_map[did]
                if not d.get("available", True):
                    if status == "execute_partial":
                        continue
                    changed = []
                    actual_status = "blocked"
                    break
                if d.get(prop) != val:
                    d[prop] = val
                    changed.append([did, prop, val])
            if actual_status in ("execute", "execute_partial") and not changed:
                actual_status = "no_change"

        targets = sorted({x[0] for x in ops} | set(candidates) | ({q_target} if q_target else set()))
        exec_targets = set() if actual_status == "clarify" else set(targets)
        state = dict(world)
        state["request"] = req

        status_map = {
            "execute": "execute immediately",
            "execute_partial": "execute available subset now",
            "schedule": "store future schedule without changing devices yet",
            "rule": "store conditional automation rule",
            "clarify": "request clarification before acting",
            "no_change": "no change needed because target state already matches",
            "unsupported": "reject as unsupported or out-of-range",
            "blocked": "block due to security policy or offline device",
            "query": "answer read-only state query",
        }
        style = rng.choice(["hash", "opt", "alpha"])

        # Emit 1) resolution choice, 2) target membership (choice/noul), 3) outcome or post-state
        c1, g1 = _make_criteria(rng, list(status_map.values()), status_map[actual_status], style=style)
        rows.append(
            _row(
                f"sm:{idx}:res",
                "state_machine",
                state,
                "choice",
                "How should the system handle the request?",
                c1,
                g1,
            )
        )
        # Sample 2 target membership checks per world (1 positive if any, 1 negative)
        pos_devs = [d["id"] for d in devices if d["id"] in exec_targets]
        neg_devs = [d["id"] for d in devices if d["id"] not in exec_targets]
        for did, is_t in ([(pos_devs[0], True)] if pos_devs else []) + ([(rng.choice(neg_devs), False)] if neg_devs else []):
            if rng.getrandbits(1):
                rows.append(
                    _row(
                        f"sm:{idx}:mem:{did}",
                        "state_machine",
                        state,
                        "noul",
                        f"Is device '{did}' part of the justified target set for handling this request?",
                        {"true": f"Yes, {did} is an executable/queried target.", "false": f"No, {did} is not targeted."},
                        "yes" if is_t else "no",
                    )
                )
            else:
                ans = "yes, targeted" if is_t else "no, not targeted"
                cm, gm = _make_criteria(rng, ["yes, targeted", "no, not targeted"], ans, style=style)
                rows.append(
                    _row(
                        f"sm:{idx}:memc:{did}",
                        "state_machine",
                        state,
                        "choice",
                        f"Should device '{did}' be included in the target set?",
                        cm,
                        gm,
                    )
                )

        if ops and ops[0][0] in final_map:
            did, prop, _ = ops[0]
            actual_val = json.dumps(final_map[did].get(prop))
            orig_val = json.dumps(dev_map[did].get(prop))
            prop_pool = [actual_val, orig_val, json.dumps(ops[0][2]), "not applicable"]
            cp, gp = _make_criteria(rng, prop_pool, actual_val, style=style)
            rows.append(
                _row(
                    f"sm:{idx}:post",
                    "state_machine",
                    state,
                    "choice",
                    f"After handling the request according to policy, what is '{prop}' for '{did}'?",
                    cp,
                    gp,
                )
            )
        idx += 1
    return rows[:target_rows]


# ---------------------------------------------------------------------------
# 2. Causal SCM / Interventional / Counterfactual (#44 CLadder generalized)
# ---------------------------------------------------------------------------
_VAR_NAMES = (
    ("rainfall", "soil moisture", "crop yield"),
    ("study hours", "exam confidence", "test score"),
    ("ad spend", "site visits", "conversions"),
    ("server load", "queue depth", "response latency"),
    ("air quality", "respiratory strain", "clinic visits"),
    ("sleep duration", "reaction speed", "error rate"),
    ("interest rate", "borrowing volume", "housing starts"),
    ("coolant flow", "core heat", "shutoff trigger"),
)


def _eval_scm_probs(n_nodes: int, parents: list[list[int]], fns: list[Any], do_val: dict[int, int] | None = None) -> list[dict[tuple[int, ...], float]]:
    """Exact discrete distribution over all binary states in a Bayesian network / SCM."""
    probs: dict[tuple[int, ...], float] = {}
    do_val = do_val or {}
    for bits in range(1 << n_nodes):
        u = [(bits >> i) & 1 for i in range(n_nodes)]
        # Exogenous prior product P(U)
        p_u = 1.0
        for i in range(n_nodes):
            pu_i = fns[i][0]
            p_u *= pu_i if u[i] == 1 else (1.0 - pu_i)
        # Structural evaluation in topological order 0..n-1
        v = [0] * n_nodes
        for i in range(n_nodes):
            if i in do_val:
                v[i] = do_val[i]
            else:
                v[i] = fns[i][1](u[i], [v[p] for p in parents[i]])
        tv = tuple(v)
        probs[tv] = probs.get(tv, 0.0) + p_u
    return [probs]


def _make_node_fn(n_parents: int, mode: str, flip: bool):
    if n_parents == 0:
        return lambda ui, pv: ui
    if mode == "agree" or n_parents == 1:
        return (lambda ui, pv: pv[0] & ui) if flip else (lambda ui, pv: pv[0] | ui)
    if mode == "all":
        return lambda ui, pv: (1 if all(pv) else 0) & ui
    return lambda ui, pv: (1 if any(pv) else 0) | ui


def gen_causal_scm_rows(rng: random.Random, target_rows: int) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    idx = 0
    while len(rows) < target_rows:
        triad = rng.choice(_VAR_NAMES)
        topo = rng.choice(["confounder", "chain", "collider", "diamond"])
        if topo == "diamond":
            names = [triad[0], triad[1], triad[2], "seasonal index"]
            n = 4
            parents = [[], [0], [0], [1, 2]]
            x_idx, y_idx, z_idx = 1, 3, 0
        elif topo == "confounder":
            names = list(triad)
            n = 3
            parents = [[], [0], [0, 1] if rng.getrandbits(1) else [0]]
            x_idx, y_idx, z_idx = 1, 2, 0
        elif topo == "chain":
            names = list(triad)
            n = 3
            parents = [[], [0], [1]]
            x_idx, y_idx, z_idx = 0, 2, 1
        else:  # collider
            names = list(triad)
            n = 3
            parents = [[], [0] if rng.getrandbits(1) else [], [0, 1]]
            x_idx, y_idx, z_idx = 0, 1, 2

        # Build explicit stochastic SCM equations
        fns = []
        eq_desc = []
        for i in range(n):
            p_ex = rng.choice([0.3, 0.4, 0.5, 0.6, 0.7])
            if not parents[i]:
                fns.append((p_ex, _make_node_fn(0, "root", False)))
                eq_desc.append(f"{names[i]} is high with exogenous probability {p_ex:.2f}.")
            else:
                mode = rng.choice(["agree", "all", "any"])
                flip = bool(rng.getrandbits(1))
                fns.append((p_ex, _make_node_fn(len(parents[i]), mode, flip)))
                if mode == "agree" or len(parents[i]) == 1:
                    if flip:
                        eq_desc.append(f"{names[i]} turns high only when {names[parents[i][0]]} is high (with activation prob {p_ex:.2f}).")
                    else:
                        eq_desc.append(f"{names[i]} is high if {names[parents[i][0]]} is high or with baseline prob {p_ex:.2f}.")
                elif mode == "all":
                    eq_desc.append(f"{names[i]} requires all of ({', '.join(names[p] for p in parents[i])}) high (prob {p_ex:.2f}).")
                else:
                    eq_desc.append(f"{names[i]} turns high if either {' or '.join(names[p] for p in parents[i])} is high or baseline prob {p_ex:.2f}.")

        obs = _eval_scm_probs(n, parents, fns)[0]
        do1 = _eval_scm_probs(n, parents, fns, {x_idx: 1})[0]
        do0 = _eval_scm_probs(n, parents, fns, {x_idx: 0})[0]

        def p_cond(dist: dict[tuple[int, ...], float], var: int, cond: dict[int, int]) -> float:
            num = sum(p for st, p in dist.items() if all(st[k] == v for k, v in cond.items()) and st[var] == 1)
            den = sum(p for st, p in dist.items() if all(st[k] == v for k, v in cond.items()))
            return num / den if den > 1e-9 else 0.5

        p_y_x1 = p_cond(obs, y_idx, {x_idx: 1})
        p_y_x0 = p_cond(obs, y_idx, {x_idx: 0})
        p_y_do1 = p_cond(do1, y_idx, {})
        p_y_do0 = p_cond(do0, y_idx, {})
        ate = p_y_do1 - p_y_do0

        rung = rng.choice(["ate", "assoc_vs_do", "collider_bias", "counterfactual"])
        bg = f"Causal graph ({topo}): " + " ".join(eq_desc)
        if rung == "ate" and abs(ate) > 0.05:
            ans = "yes" if ate > 0 else "no"
            qtxt = f"Under intervention do({names[x_idx]} = high) vs do({names[x_idx]} = low), does the probability that {names[y_idx]} is high increase?"
            given = f"Observed P({names[y_idx]}=1 | {names[x_idx]}=1) = {p_y_x1:.3f}, P({names[y_idx]}=1 | {names[x_idx]}=0) = {p_y_x0:.3f}. Interventional P({names[y_idx]}=1 | do({names[x_idx]}=1)) = {p_y_do1:.3f}, P({names[y_idx]}=1 | do({names[x_idx]}=0)) = {p_y_do0:.3f}."
            state = f"{bg}\n\n{given}\n\n{qtxt}"
            rows.append(_row(f"scm:{idx}:ate", "causal_scm", state, rng.choice(["choice", "noul"]), "Answer the causal question based on the structural causal model.", {"no": "no", "yes": "yes"} if True else {}, ans))
        elif rung == "collider_bias" and topo == "confounder":
            # Backdoor adjustment question
            ans = "yes" if names[z_idx] else "no"
            should_adj = rng.getrandbits(1)
            target_var = names[z_idx] if should_adj else names[y_idx]
            is_valid = should_adj == 1
            state = f"{bg}\n\nWe want to estimate the average causal effect of {names[x_idx]} on {names[y_idx]} from observational data without randomized trials."
            q = f"Should we condition on '{target_var}' to close non-causal backdoor paths from {names[x_idx]} to {names[y_idx]}?"
            rows.append(_row(f"scm:{idx}:bd", "causal_scm", state, "noul", q, {"true": "yes", "false": "no"}, "yes" if is_valid else "no"))
        else:
            # Numerical / directional counterfactual or probability comparison
            thresh = round(rng.choice([0.1, 0.25, 0.5, -0.05]), 2)
            ans = "yes" if ate > thresh else "no"
            state = f"{bg}\n\n{names[x_idx]} was observed at low in a unit; consider the interventional shift P({names[y_idx]}=1 | do({names[x_idx]}=1)) - P({names[y_idx]}=1 | do({names[x_idx]}=0)) = {ate:+.3f}."
            q = f"Is the average causal effect (ACE) of setting {names[x_idx]} to high strictly greater than {thresh:+.2f}?"
            rows.append(_row(f"scm:{idx}:cf", "causal_scm", state, "choice", q, {"yes": "yes", "no": "no"}, ans))
        idx += 1
    return rows[:target_rows]


# ---------------------------------------------------------------------------
# 3. Harmony & MIDI Pitch-Class Chords (#22 POP909 generalized)
# ---------------------------------------------------------------------------
def gen_chord_harmony_rows(rng: random.Random, target_rows: int) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    valid_pcs = [k for k in CHORD_NAMES if isinstance(k, tuple)]
    # Subsample 32-option menu (including target + plausible harmonic neighbors + NoChord/Other) so training is fast & sharp
    for idx in range(target_rows):
        tpb = rng.choice([240, 480, 960])
        key_r = rng.randrange(12)
        key_str = ROOTS[key_r] + rng.choice(["", "m"])
        target_beat = rng.choice([2.0, 6.0, 10.0, 14.0, 18.0, 22.0, 26.0])
        mode = rng.choices(["chord", "no_chord", "other"], weights=[0.82, 0.09, 0.09])[0]

        notes_ctx: list[dict[str, Any]] = []
        if mode == "no_chord":
            # Only notes strictly outside [target_beat-0.1, target_beat+0.1] or sparse leading notes
            notes_ctx.append({"pitch": 60 + key_r, "pitch_class": key_r, "start_beat": target_beat - 3.5, "end_beat": target_beat - 2.0})
            expected_label = "NoChord"
        elif mode == "other":
            # Cluster of 5+ chromatic pitch classes not in CHORD_VOCAB
            pcs = tuple(sorted((key_r + o) % 12 for o in (0, 1, 2, 5, 6)))
            for p in pcs:
                notes_ctx.append({"pitch": 60 + p, "pitch_class": p, "start_beat": target_beat - 1.0, "end_beat": target_beat + 2.0})
            expected_label = "Other"
        else:
            pc = rng.choice(valid_pcs)
            expected_label = CHORD_NAMES[pc]
            for j, p in enumerate(pc):
                octave = rng.choice([48, 60, 72])
                notes_ctx.append(
                    {
                        "pitch": octave + p,
                        "pitch_class": p,
                        "start_beat": round(target_beat - rng.choice([0.0, 1.0, 2.0]), 2),
                        "end_beat": round(target_beat + rng.choice([0.5, 1.5, 2.0]), 2),
                    }
                )
            # Optionally add one non-overlapping neighbor tone outside the target beat
            if rng.getrandbits(1):
                extra_p = (pc[0] + 1) % 12
                notes_ctx.append({"pitch": 72 + extra_p, "pitch_class": extra_p, "start_beat": target_beat + 2.25, "end_beat": target_beat + 3.0})

        rng.shuffle(notes_ctx)
        # Build 20-way or 26-way candidate menu
        pool = [expected_label, "NoChord", "Other"]
        for cand in rng.sample(valid_pcs, 24):
            lbl = CHORD_NAMES[cand]
            if lbl not in pool:
                pool.append(lbl)
            if len(pool) >= 24:
                break
        crit, gold = _make_criteria(rng, pool, expected_label, style=rng.choice(["opt", "hash"]))
        state = {
            "target_time_beats": target_beat,
            "context_notes": notes_ctx,
            "public_context": {
                "ticks_per_beat": tpb,
                "key_signatures": [{"beat": 0.0, "key": key_str}],
                "time_signatures": [{"beat": 0.0, "numerator": 4, "denominator": 4}],
            },
        }
        rows.append(
            _row(
                f"pop:{idx}",
                "chord_harmony",
                state,
                "choice",
                rng.choice([
                    "Analyze the score notes around the target beat and pick the active pitch-class chord.",
                    "Determine the sounding chord at target_time_beats using MIDI pitch classes 0..11.",
                    "Which pitch-class chord matches the active harmony at the specified beat?",
                ]),
                crit,
                gold,
            )
        )
    return rows


# ---------------------------------------------------------------------------
# 4. BBH Algorithmic / Logic / Symbolic Reasoning (#58 BBH★)
# ---------------------------------------------------------------------------
def gen_bbh_logic_rows(rng: random.Random, target_rows: int) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    tasks = ("boolean", "shuffle", "date", "navigate", "lies", "deduction", "dyck", "arith")
    colors = ["red", "blue", "green", "amber", "violet", "silver", "coral"]
    names = ["Ava", "Ben", "Cara", "Dan", "Eli", "Fay", "Gus"]
    months = [("Jan", 31), ("Feb", 28), ("Mar", 31), ("Apr", 30), ("May", 31), ("Jun", 30)]

    for idx in range(target_rows):
        t = tasks[idx % len(tasks)]
        style = rng.choice(["opt", "alpha", "hash"])
        if t == "boolean":
            a, b, c, d = [bool(rng.getrandbits(1)) for _ in range(4)]
            expr_str = rng.choice(
                [
                    (f"(({a} and not {b}) or ({c} and {d}))", (a and not b) or (c and d)),
                    (f"not (({a} or {b}) and not ({c} or {d}))", not ((a or b) and not (c or d))),
                    (f"(({a} != {b}) and ({c} or not {d}))", (a != b) and (c or not d)),
                ]
            )
            state = f"Evaluate the Python boolean expression strictly: {expr_str[0]}"
            ans = "True" if expr_str[1] else "False"
            crit, gold = _make_criteria(rng, ["True", "False"], ans, style=style)
            rows.append(_row(f"bbh:{idx}:bool", "bbh_logic", state, "choice", "Determine the boolean truth value of the expression.", crit, gold))
        elif t == "shuffle":
            k = rng.choice([3, 5])
            people = names[:k]
            items = colors[:k]
            held = dict(zip(people, items))
            steps = []
            for _ in range(rng.randint(3, 6)):
                p1, p2 = rng.sample(people, 2)
                held[p1], held[p2] = held[p2], held[p1]
                steps.append(f"{p1} and {p2} swap balls.")
            target_p = rng.choice(people)
            state = "Initial: " + ", ".join(f"{p} holds {it}" for p, it in zip(people, items)) + ". " + " ".join(steps)
            crit, gold = _make_criteria(rng, items, held[target_p], style=style)
            rows.append(_row(f"bbh:{idx}:shuf", "bbh_logic", state, "choice", f"Which ball does {target_p} have at the end?", crit, gold))
        elif t == "date":
            m_i = rng.randrange(len(months))
            day = rng.randint(1, months[m_i][1])
            delta = rng.randint(-14, 14)
            # Compute date via ordinal within non-leap 2025
            cum = sum(m[1] for m in months[:m_i]) + day + delta
            if cum < 1:
                cum = 1
            if cum > sum(m[1] for m in months):
                cum = sum(m[1] for m in months)
            rem = cum
            out_m, out_d = "Jan", 1
            for mn, md in months:
                if rem <= md:
                    out_m, out_d = mn, rem
                    break
                rem -= md
            ans = f"{out_m} {out_d}"
            cands = [ans, f"{out_m} {max(1, out_d - 1)}", f"{out_m} {min(28, out_d + 1)}", f"{months[(m_i + 1) % len(months)][0]} {out_d}"]
            state = f"Reference date: {months[m_i][0]} {day}, 2025 (non-leap year). Offset applied: {delta:+d} days."
            crit, gold = _make_criteria(rng, cands, ans, style=style)
            rows.append(_row(f"bbh:{idx}:date", "bbh_logic", state, "choice", "What is the resulting date after the offset?", crit, gold))
        elif t == "navigate":
            # Cardinal walk starting facing North at (0,0)
            dirs = [(0, 1), (1, 0), (0, -1), (-1, 0)]
            d_idx, x, y = 0, 0, 0
            cmds = []
            for _ in range(rng.randint(4, 7)):
                act = rng.choice(["turn_left", "turn_right", "turn_around", "forward"])
                if act == "turn_left":
                    d_idx = (d_idx - 1) % 4
                    cmds.append("Turn left.")
                elif act == "turn_right":
                    d_idx = (d_idx + 1) % 4
                    cmds.append("Turn right.")
                elif act == "turn_around":
                    d_idx = (d_idx + 2) % 4
                    cmds.append("Turn around.")
                else:
                    n = rng.randint(1, 5)
                    x += dirs[d_idx][0] * n
                    y += dirs[d_idx][1] * n
                    cmds.append(f"Take {n} steps forward.")
            returned = (x == 0 and y == 0)
            state = "Start at the origin facing north. Always face forward and follow: " + " ".join(cmds)
            rows.append(_row(f"bbh:{idx}:nav", "bbh_logic", state, "noul", "Do you return to the starting point?", {"true": "Yes", "false": "No"}, "yes" if returned else "no"))
        elif t == "lies":
            truth0 = bool(rng.getrandbits(1))
            cur = truth0
            chain = [f"{names[0]} {'tells the truth' if truth0 else 'lies'}."]
            for i in range(1, 5):
                claims_truth = bool(rng.getrandbits(1))
                cur = (cur == claims_truth)
                chain.append(f"{names[i]} says {names[i - 1]} {'tells the truth' if claims_truth else 'lies'}.")
            state = " ".join(chain)
            rows.append(_row(f"bbh:{idx}:lies", "bbh_logic", state, "noul", f"Does {names[4]} tell the truth?", {"true": "Yes", "false": "No"}, "yes" if cur else "no"))
        elif t == "deduction":
            ordered = list(names[:4])
            rng.shuffle(ordered)
            clues = [
                f"{ordered[1]} is to the right of {ordered[0]}.",
                f"{ordered[2]} stands immediately left of {ordered[3]}.",
                f"{ordered[0]} is the leftmost." if rng.getrandbits(1) else f"{ordered[3]} is the rightmost.",
            ]
            # Ask who is 2nd from left
            ans = ordered[1]
            state = f"Four people ({', '.join(sorted(ordered))}) stand in a line left-to-right. " + " ".join(clues)
            crit, gold = _make_criteria(rng, ordered, ans, style=style)
            rows.append(_row(f"bbh:{idx}:ded", "bbh_logic", state, "choice", "Who is second from the left?", crit, gold))
        elif t == "dyck":
            pairs = [("(", ")"), ("[", "]"), ("{", "}")]
            stack: list[str] = []
            seq: list[str] = []
            for _ in range(rng.randint(3, 6)):
                if not stack or rng.random() < 0.6:
                    op, _ = rng.choice(pairs)
                    stack.append(op)
                    seq.append(op)
                else:
                    op = stack.pop()
                    cl = dict(pairs)[op]
                    seq.append(cl)
            ans = " ".join(dict(pairs)[op] for op in reversed(stack)) if stack else "EMPTY"
            cands = [ans]
            for _ in range(3):
                fake = " ".join(dict(pairs)[rng.choice(pairs)[0]] for _ in range(max(1, len(stack))))
                if fake not in cands:
                    cands.append(fake)
            state = "Complete the closing brackets for prefix: " + " ".join(seq)
            crit, gold = _make_criteria(rng, cands, ans, style=style)
            rows.append(_row(f"bbh:{idx}:dyck", "bbh_logic", state, "choice", "Which closing sequence completes the brackets?", crit, gold))
        else:
            a, b, c = rng.randint(-9, 15), rng.randint(2, 12), rng.randint(-8, 12)
            ans = str(a * b + c)
            cands = [ans, str(a * (b + c)), str(a * b - c), str((a + 1) * b + c)]
            state = f"Compute the integer value of ({a} * {b}) + ({c})."
            crit, gold = _make_criteria(rng, cands, ans, style=style)
            rows.append(_row(f"bbh:{idx}:arith", "bbh_logic", state, "choice", "Select the exact arithmetic result.", crit, gold))
    return rows


# ---------------------------------------------------------------------------
# 5. Clinical Trial Entailment (#42 NLI4CT generalized)
# ---------------------------------------------------------------------------
def gen_clinical_nli_rows(rng: random.Random, target_rows: int) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    drugs = ["Pembrolizumab", "Metformin", "Atorvastatin", "Dexamethasone", "Bevacizumab", "Sitagliptin", "Nivolumab"]
    conds = ["Type 2 Diabetes", "Stage III NSCLC", "Chronic Kidney Disease", "Rheumatoid Arthritis", "Heart Failure"]
    sec_names = ("Eligibility", "Intervention", "Adverse Events", "Results")
    for idx in range(target_rows):
        d1, d2 = rng.sample(drugs, 2)
        cond = rng.choice(conds)
        sec = sec_names[idx % len(sec_names)]
        min_age = rng.choice([18, 21, 30, 40])
        max_age = rng.choice([65, 75, 80])
        n_a, n_b = rng.randint(40, 180), rng.randint(40, 180)
        ae_a, ae_b = rng.randint(4, 28), rng.randint(3, 25)
        orr_a, orr_b = rng.randint(25, 72), rng.randint(20, 68)
        entail = bool(rng.getrandbits(1))

        if sec == "Eligibility":
            doc = f"Primary Trial NCT0{idx:06d} — Eligibility Criteria for {cond}: Adults aged {min_age} to {max_age} years with confirmed diagnosis; excludes active hepatitis or pregnancy."
            stmt = (
                f"Patients aged {min_age + 5} with {cond} and no hepatitis meet the age and hepatitis eligibility rule."
                if entail
                else f"Pediatric patients aged {min_age - 6} years with active hepatitis are eligible to enroll."
            )
        elif sec == "Intervention":
            dose = rng.choice([50, 100, 200, 500])
            doc = f"Primary Trial — Intervention Arms for {cond}: Arm 1 receives {d1} {dose}mg orally once daily for 12 weeks; Arm 2 receives matched placebo."
            stmt = (
                f"Arm 1 administers {d1} at {dose}mg daily for 12 weeks."
                if entail
                else f"Both Arm 1 and Arm 2 receive {d2} intravenously for 24 weeks."
            )
        elif sec == "Adverse Events":
            doc = f"Primary Trial — Adverse Events: Serious adverse events occurred in {ae_a}/{n_a} ({100 * ae_a / n_a:.1f}%) patients in Arm A ({d1}) vs {ae_b}/{n_b} ({100 * ae_b / n_b:.1f}%) in Arm B ({d2})."
            higher = d1 if (ae_a / n_a) >= (ae_b / n_b) else d2
            lower = d2 if higher == d1 else d1
            stmt = (
                f"A higher proportion of patients experienced serious adverse events in the {higher} arm than in the {lower} arm."
                if entail
                else f"Zero serious adverse events were observed in either the {d1} or {d2} cohort (n={n_a + n_b})."
            )
        else:
            doc = f"Primary Trial — Results: Objective response was {orr_a}% in {d1} (n={n_a}) vs {orr_b}% in {d2} (n={n_b}). Median PFS difference = {(orr_a - orr_b) / 10.0:+.1f} months."
            better = d1 if orr_a >= orr_b else d2
            worse = d2 if better == d1 else d1
            stmt = (
                f"The {better} group achieved at least as high an objective response rate as the {worse} group ({max(orr_a, orr_b)}% vs {min(orr_a, orr_b)}%)."
                if entail
                else f"The response rate in both {d1} and {d2} cohorts was below 10%."
            )

        state = {"section": sec, "clinical_trial": doc, "statement": stmt}
        crit = {
            "Entailment": "The clinical trial evidence entails the statement.",
            "Contradiction": "The clinical trial evidence contradicts the statement.",
        }
        gold = "Entailment" if entail else "Contradiction"
        rows.append(_row(f"clin:{idx}", "clinical_nli", state, "choice", "Determine whether the clinical trial record entails or contradicts the statement.", crit, gold))
    return rows


# ---------------------------------------------------------------------------
# 6. Multi-Answer Constraint SATA (#33 SATA-Bench), RAGTruth (#59), Preference (#20/#50), Hard-10 (#57)
# ---------------------------------------------------------------------------
def gen_remaining_families(rng: random.Random, target_per_family: int) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    # A) SATA multi-candidate constraint checks
    for i in range(target_per_family):
        nums = sorted(rng.sample(range(5, 95), 4))
        mod_k = rng.choice([2, 3, 5])
        thresh = rng.choice([30, 50, 70])
        cand = rng.choice(nums)
        ok = (cand % mod_k == 0) or (cand > thresh)
        state = {"rule": f"A candidate satisfies the query iff it is divisible by {mod_k} OR strictly greater than {thresh}.", "candidate": cand}
        rows.append(_row(f"sata:{i}", "sata_multi", state, "choice", "Does this candidate satisfy the multi-condition question?", {"no": "No", "yes": "Yes"}, "yes" if ok else "no"))

    # B) RAGTruth-style Claim Groundedness / Hallucination
    metrics_names = ["latency", "revenue", "throughput", "error_rate", "margin", "headcount"]
    for i in range(target_per_family):
        m = rng.choice(metrics_names)
        val = rng.randint(12, 94)
        unit = rng.choice(["%", "ms", "k USD", "req/s"])
        qtr = rng.choice(["Q1", "Q2", "Q3", "Q4"])
        grounded = bool(rng.getrandbits(1))
        ctx = f"Internal memo ({qtr}): Measured {m} stood at {val} {unit}. Backup cluster remained offline during maintenance."
        claim_val = val if grounded else val + rng.choice([7, 15, -6])
        ans = f"In {qtr}, {m} was {claim_val} {unit}." + ("" if grounded else " Zero downtime occurred during maintenance.")
        state = {"context": ctx, "answer": ans}
        rows.append(
            _row(
                f"rag:{i}",
                "hallucination",
                state,
                "choice",
                "Is the answer completely supported by the source context without hallucinated claims?",
                {"supported": "All claims in the answer are supported by context.", "hallucinated": "Contains unsupported or contradicting claims."},
                "supported" if grounded else "hallucinated",
            )
        )

    # C) Preference / Rubric / Consensus (#20 BPoMP & #50 Habermas)
    for i in range(target_per_family):
        a_scores = [rng.randint(1, 5) for _ in range(3)]  # helpfulness, accuracy, clarity
        b_scores = [rng.randint(1, 5) for _ in range(3)]
        if sum(a_scores) == sum(b_scores):
            a_scores[1] = min(5, a_scores[1] + 1)
        win = "response_A" if sum(a_scores) > sum(b_scores) else "response_B"
        state = {
            "prompt": f"Summarize the policy change #{i} clearly with exact dates and constraints.",
            "response_A": f"Draft A: Covers dates={'yes' if a_scores[1] >= 3 else 'missing'}, clarity_score={a_scores[2]}/5, completeness={a_scores[0]}/5.",
            "response_B": f"Draft B: Covers dates={'yes' if b_scores[1] >= 3 else 'missing'}, clarity_score={b_scores[2]}/5, completeness={b_scores[0]}/5.",
        }
        rows.append(
            _row(
                f"pref:{i}",
                "preference_rubric",
                state,
                "choice",
                "Which response better satisfies helpfulness, factual accuracy, and clarity?",
                {"response_A": "Response A is overall stronger.", "response_B": "Response B is overall stronger."},
                win,
            )
        )

    # D) Hard 10-option Quantitative / Logic (#57 MMLU-Pro / #30 GSM8K style distractors)
    for i in range(target_per_family):
        x, y, z = rng.randint(3, 19), rng.randint(4, 24), rng.randint(5, 45)
        ans_num = x * y + z
        distractors = set()
        for d in (-15, -10, -5, -3, -2, -1, 1, 2, 3, 5, 10, 15, x, -x, y, -y, z):
            if ans_num + d != ans_num and ans_num + d > 0:
                distractors.add(str(ans_num + d))
        k = 20
        while len(distractors) < 9:
            distractors.add(str(ans_num + k))
            k += 3
        pool = [str(ans_num)] + rng.sample(sorted(distractors), 9)
        crit, gold = _make_criteria(rng, pool, str(ans_num), style="opt")
        state = f"A batch job runs {x} workers across {y} shards and adds {z} warmup tasks. How many total tasks run?"
        rows.append(_row(f"h10:{i}", "knowledge_hard10", state, "choice", "Select the exact numeric answer from the 10 options.", crit, gold))
    return rows


# ---------------------------------------------------------------------------
# 7. Format / Key / Wording Invariance Multiplier
# ---------------------------------------------------------------------------
def apply_invariance_augmentations(rows: list[dict[str, Any]], rng: random.Random, frac: float = 0.25) -> list[dict[str, Any]]:
    """Create paraphrased / key-renamed / shuffled / described-noul invariance variants."""
    n_aug = int(len(rows) * frac)
    chosen = rng.sample(rows, min(n_aug, len(rows)))
    out: list[dict[str, Any]] = []
    prefixes = ("Task: ", "Decision check: ", "Please evaluate carefully: ", "Routing/Judgment prompt: ")
    for i, r in enumerate(chosen):
        nr = dict(r)
        nr["id"] = f"{r['id']}:aug{i}"
        nr["family"] = f"{r['family']}_aug"
        nr["source"] = f"{r['source']}_aug"
        nr["instructions"] = rng.choice(prefixes) + r["instructions"]
        if nr["kind"] == "choice" and isinstance(nr["criteria"], dict) and len(nr["criteria"]) >= 2:
            items = list(nr["criteria"].items())
            rng.shuffle(items)
            # Rename keys 50% of the time when values contain description text
            if rng.getrandbits(1) and all(v for _, v in items):
                new_crit = {}
                new_gold = ""
                for j, (ok, ov) in enumerate(items):
                    nk = f"alt_{j}_{ok[:4]}"
                    new_crit[nk] = ov
                    if ok == nr["gold"]:
                        new_gold = nk
                nr["criteria"] = new_crit
                nr["gold"] = new_gold
            else:
                nr["criteria"] = dict(items)
        out.append(nr)
    return out


def build_pack(
    out_path: Path,
    *,
    seed: int = 20261211,
    n_sm: int = 40000,
    n_scm: int = 30000,
    n_chord: int = 25000,
    n_bbh: int = 35000,
    n_clin: int = 20000,
    n_other: int = 12000,
    aug_frac: float = 0.25,
) -> dict[str, Any]:
    rng = random.Random(seed)
    all_rows: list[dict[str, Any]] = []
    all_rows.extend(gen_state_machine_rows(rng, n_sm))
    all_rows.extend(gen_causal_scm_rows(rng, n_scm))
    all_rows.extend(gen_chord_harmony_rows(rng, n_chord))
    all_rows.extend(gen_bbh_logic_rows(rng, n_bbh))
    all_rows.extend(gen_clinical_nli_rows(rng, n_clin))
    all_rows.extend(gen_remaining_families(rng, n_other))
    all_rows.extend(apply_invariance_augmentations(all_rows, rng, frac=aug_frac))
    rng.shuffle(all_rows)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as fh:
        for r in all_rows:
            fh.write(json.dumps(r, ensure_ascii=False, separators=(",", ":")) + "\n")

    counts = collections.Counter(r["family"] for r in all_rows)
    return {"out_path": str(out_path), "total_rows": len(all_rows), "counts": dict(counts)}


def main() -> int:
    ap = argparse.ArgumentParser(description="Build programmatic 11-family Herb-150M v2 training pack.")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=20261211)
    ap.add_argument("--scale", type=float, default=1.0, help="Scale multiplier (default 1.0 ~= 240k rows).")
    args = ap.parse_args()

    s = float(args.scale)
    summary = build_pack(
        args.out,
        seed=args.seed,
        n_sm=max(10, int(40000 * s)),
        n_scm=max(10, int(30000 * s)),
        n_chord=max(10, int(25000 * s)),
        n_bbh=max(10, int(35000 * s)),
        n_clin=max(10, int(20000 * s)),
        n_other=max(10, int(12000 * s)),
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
