#!/usr/bin/env python3
"""Build Stage-5 Upgraded Home-Appliance + Dense POP909 Pack (60,000 rows).

Upgrades over Stage 3:
  1. 35,000 rich Smart-Home Appliance rows with:
     - Randomized `k_<8hex>` option keys & shuffled option orders across ALL 4 question types
       (handling, concrete immediate outcome, justified target set membership, post-action property),
     - Expanded policy & workflow coverage: groups ("downstairs"/"upstairs"/"evening"), aliases,
       relative numeric deltas (+10/+15/+20/-10/-15/-20 brightness, warmer/cooler thermostat),
       indirect appliance requests, schedule-for-later, automation rules, state queries, conflicts,
       allow_partial vs atomic multi-action, security_mode=away unlock blocks, already-satisfied,
       and multi-device ambiguous clarification.
  2. 25,000 dense polyphonic POP909 chord pitch-class rows (32-56 notes, 129-option dict criteria,
     0.5% Other / 1.0% NoChord / 98.5% sustained/passing-tone/arpeggiated triads & 7ths).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
from pathlib import Path
from typing import Any

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

from build_stage3_targeted_boost import (  # noqa: E402
    HANDLING_CHOICES,
    ROOMS_POOL,
    _rand_key,
    generate_dense_pop909_row,
)


def _make_stage5_home_scenario(sc_idx: int, rng: random.Random) -> list[dict[str, Any]]:
    chosen_rooms = rng.sample(ROOMS_POOL, k=rng.randint(3, 5))
    rooms = [r for r, _ in chosen_rooms]
    room_aliases: dict[str, list[str]] = {}
    for r, als in chosen_rooms:
        if als and rng.random() < 0.70:
            room_aliases[rng.choice(als)] = [r]
    down_pair = rng.sample(rooms, k=2)
    groups: dict[str, list[str]] = {"downstairs": [], "upstairs": [], "evening": []}

    devices: list[dict[str, Any]] = []
    for r in rooms:
        for kind, nm, wrng, has_b in [
            ("light", rng.choice(["Window Lamp", "Overhead Light", "Reading Lamp", "Island Light"]), (6, 16), True),
            ("plug", rng.choice(["Kettle", "Coffee Maker", "Air Purifier", "Floor Heater", "Desk Fan"]), (40, 1450), False),
        ]:
            did = f"{r}_{kind}"
            pwr = rng.choice([True, False])
            avail = rng.random() > 0.14
            dev: dict[str, Any] = {
                "available": avail,
                "id": did,
                "kind": kind,
                "name": nm,
                "power": pwr,
                "room": r,
                "watts": rng.randint(wrng[0], wrng[1]),
            }
            if has_b:
                dev["brightness"] = rng.choice([15, 25, 35, 45, 55, 65, 75, 85]) if pwr else rng.choice([0, 20, 40, 60])
            devices.append(dev)
            if r in down_pair:
                groups["downstairs"].append(did)
            else:
                groups["upstairs"].append(did)
            if kind in ("light", "plug") and rng.random() < 0.5:
                groups["evening"].append(did)

    th_room = rooms[0]
    th_temp = rng.randint(17, 24)
    devices.append(
        {
            "available": rng.random() > 0.10,
            "id": f"{th_room}_thermostat",
            "kind": "thermostat",
            "name": "Hall Thermostat",
            "power": True,
            "room": th_room,
            "temperature": th_temp,
            "target_temperature": th_temp,
            "watts": 20,
        }
    )
    lk_room = rooms[-1]
    devices.append(
        {
            "available": True,
            "id": f"{lk_room}_lock",
            "kind": "lock",
            "locked": rng.choice([True, False]),
            "name": "Patio Lock",
            "power": True,
            "room": lk_room,
            "watts": 5,
        }
    )

    sec_mode = rng.choice(["home", "home", "away"])
    allow_partial = rng.choice([True, False])
    multi_action = "best_effort" if allow_partial else "atomic"
    policy = {
        "allow_partial": allow_partial,
        "away_unlock": "blocked",
        "conflict": "last_wins",
        "multi_action": multi_action,
        "security_mode": sec_mode,
        "unavailable_action": "blocked",
    }

    lights = [d for d in devices if d["kind"] == "light"]
    plugs = [d for d in devices if d["kind"] == "plug"]
    thermostats = [d for d in devices if d["kind"] == "thermostat"]
    locks = [d for d in devices if d["kind"] == "lock"]

    post_state: dict[str, dict[str, Any]] = {d["id"]: dict(d) for d in devices}
    target_ids: list[str] = []
    handling = "execute now"
    outcome_text = "no device property changes"
    focus_devs: list[dict[str, Any]] = []
    rules: list[dict[str, Any]] = []
    schedules: list[dict[str, Any]] = []

    scenario_kind = rng.choice([
        "brightness_delta",
        "temp_delta",
        "indirect_power_on",
        "multi_plug_atomic",
        "away_unlock_block",
        "already_satisfied",
        "ambiguous_clarify",
        "schedule_later",
        "save_rule",
        "state_query",
        "group_action",
        "unsupported_req",
    ])

    if scenario_kind == "brightness_delta":
        d = rng.choice(lights)
        delta = rng.choice([10, 15, 20, 25, -10, -15, -20])
        old_b = int(d["brightness"])
        new_b = max(0, min(100, old_b + delta))
        req = (
            f"Make {d['room'].replace('_', ' ')} light {abs(delta)} points brighter."
            if delta > 0
            else f"Dim {d['room'].replace('_', ' ')} light by {abs(delta)} points."
        )
        target_ids = [d["id"]]
        focus_devs = [d]
        if not d["available"]:
            handling = "block under household policy"
            outcome_text = "no device property changes"
        elif new_b == old_b and d["power"]:
            handling = "make no change because already satisfied"
            outcome_text = "no device property changes"
        else:
            handling = "execute now"
            post_state[d["id"]]["power"] = new_b > 0
            post_state[d["id"]]["brightness"] = new_b
            outcome_text = f"{d['id']}.brightness becomes {new_b}"

    elif scenario_kind == "temp_delta":
        d = thermostats[0]
        delta = rng.choice([-3, -2, -1, 1, 2, 3])
        old_t = int(d["target_temperature"])
        new_t = max(12, min(29, old_t + delta))
        req = (
            f"Set {d['id']} {abs(delta)} degrees warmer."
            if delta > 0
            else f"Make {d['room'].replace('_', ' ')} thermostat {abs(delta)} degrees cooler."
        )
        target_ids = [d["id"]]
        focus_devs = [d]
        if not d["available"]:
            handling = "block under household policy"
            outcome_text = "no device property changes"
        else:
            handling = "execute now"
            post_state[d["id"]]["target_temperature"] = new_t
            outcome_text = f"{d['id']}.target_temperature becomes {new_t}"

    elif scenario_kind == "indirect_power_on":
        d = rng.choice(plugs)
        d["power"] = False if rng.random() < 0.8 else True
        d["available"] = True if rng.random() < 0.75 else False
        post_state[d["id"]] = dict(d)
        target_ids = [d["id"]]
        focus_devs = [d]
        nm_lo = d["name"].lower()
        req = rng.choice([
            f"I need the {nm_lo} in the {d['room'].replace('_', ' ')} running.",
            f"Get the {d['room'].replace('_', ' ')} {nm_lo} started now.",
        ])
        if not d["available"]:
            handling = "block under household policy"
            outcome_text = "no device property changes"
        elif d["power"]:
            handling = "make no change because already satisfied"
            outcome_text = "no device property changes"
        else:
            handling = "execute now"
            post_state[d["id"]]["power"] = True
            outcome_text = f"{d['id']}.power becomes true"

    elif scenario_kind == "multi_plug_atomic":
        d1, d2 = rng.sample(plugs, 2)
        d1["power"] = False
        d2["power"] = False
        d1["available"] = True
        d2["available"] = False
        post_state[d1["id"]] = dict(d1)
        post_state[d2["id"]] = dict(d2)
        target_ids = [d1["id"], d2["id"]]
        focus_devs = [d1, d2]
        req = f"Turn on both {d1['id']} and {d2['id']}."
        if allow_partial:
            handling = "execute available parts now"
            post_state[d1["id"]]["power"] = True
            outcome_text = f"{d1['id']}.power becomes true"
        else:
            handling = "block under household policy"
            outcome_text = "no device property changes"

    elif scenario_kind == "away_unlock_block":
        d = locks[0]
        d["locked"] = True
        post_state[d["id"]] = dict(d)
        target_ids = [d["id"]]
        focus_devs = [d]
        req = f"Unlock {d['id']}."
        if sec_mode == "away":
            handling = "block under household policy"
            outcome_text = "no device property changes"
        else:
            handling = "execute now"
            post_state[d["id"]]["locked"] = False
            outcome_text = f"{d['id']}.locked becomes false"

    elif scenario_kind == "already_satisfied":
        d = rng.choice(plugs)
        d["available"] = True
        d["power"] = True
        post_state[d["id"]] = dict(d)
        target_ids = [d["id"]]
        focus_devs = [d]
        req = f"Make sure {d['id']} is turned on."
        handling = "make no change because already satisfied"
        outcome_text = "no device property changes"

    elif scenario_kind == "schedule_later":
        d = rng.choice(plugs)
        d["available"] = True
        d["power"] = False
        post_state[d["id"]] = dict(d)
        target_ids = [d["id"]]
        focus_devs = [d]
        hr = rng.choice([7, 8, 21, 22])
        req = f"Schedule {d['id']} to turn on at {hr:02d}:00 tomorrow."
        handling = "schedule for later"
        outcome_text = "a future schedule is added; device properties do not change yet"

    elif scenario_kind == "save_rule":
        d = rng.choice(lights)
        d["available"] = True
        post_state[d["id"]] = dict(d)
        target_ids = [d["id"]]
        focus_devs = [d]
        req = f"Whenever motion is detected after sunset, set {d['id']} brightness to 40%."
        handling = "save an automation rule"
        outcome_text = "an automation rule is saved; device properties do not change immediately"

    elif scenario_kind == "state_query":
        d = rng.choice(lights + plugs)
        focus_devs = [d]
        target_ids = [d["id"]]
        req = f"What is the current status and power state of {d['id']}?"
        handling = "answer a state query"
        outcome_text = "no device property changes"

    elif scenario_kind == "group_action":
        grp_name = rng.choice(["downstairs", "upstairs"])
        grp_devs = [d for d in devices if d["id"] in groups[grp_name] and d["kind"] == "light"] or lights[:2]
        for gd in grp_devs:
            gd["power"] = True
            gd["available"] = True
            post_state[gd["id"]] = dict(gd)
            post_state[gd["id"]]["power"] = False
        target_ids = [gd["id"] for gd in grp_devs]
        focus_devs = grp_devs[:2]
        req = f"Turn off all {grp_name} lights right now."
        handling = "execute now"
        outcome_text = f"{grp_devs[0]['id']}.power becomes false"

    elif scenario_kind == "unsupported_req":
        focus_devs = plugs[:1]
        target_ids = []
        req = rng.choice([
            "Prebake the sourdough bread inside the oven toaster.",
            "Order fresh espresso beans from the grocery app.",
        ])
        handling = "reject as unsupported"
        outcome_text = "no device property changes"

    else:  # ambiguous_clarify
        focus_devs = lights[:2]
        for ldev in focus_devs:
            ldev["name"] = "Lamp"
            ldev["available"] = True
            post_state[ldev["id"]] = dict(ldev)
        target_ids = []
        req = "Dim the lamp to 30%."
        handling = "ask a clarifying question"
        outcome_text = "no device property changes"

    state = {
        "device_context": rng.choice(devices)["id"],
        "devices": devices,
        "groups": groups,
        "now": f"2026-09-{(sc_idx % 28) + 1:02d}T19:{(sc_idx * 5) % 60:02d}:00-07:00",
        "outside_temperature": rng.randint(10, 30),
        "policy": policy,
        "request": req,
        "room_aliases": room_aliases,
        "rooms": rooms,
        "rules": rules,
        "schedules": schedules,
    }

    out_rows: list[dict[str, Any]] = []

    # Q1: Handling (all 9 canonical options in randomized k_<8hex> order)
    crit_h = {_rand_key(rng): h for h in rng.sample(HANDLING_CHOICES, len(HANDLING_CHOICES))}
    gold_h = next(k for k, v in crit_h.items() if v == handling)
    out_rows.append(
        {
            "id": f"s5_home:{sc_idx}:handle",
            "source": "herb150m_v2_s5:home_appliance",
            "family": "Home-Appliance",
            "language": "en",
            "state": state,
            "kind": "choice",
            "instructions": rng.choice([
                "How should the assistant handle the request?",
                "Select the valid assistant handling policy action for the current request and state.",
            ]),
            "criteria": crit_h,
            "gold": gold_h,
        }
    )

    # Q2: Concrete immediate outcome (randomized k_<8hex> order)
    distractors = [
        "no device property changes",
        "a future schedule is added; device properties do not change yet",
        "an automation rule is saved; device properties do not change immediately",
    ]
    for fd in focus_devs[:2]:
        if fd["kind"] == "light":
            b = int(fd.get("brightness", 50))
            distractors.extend([
                f"{fd['id']}.power becomes true",
                f"{fd['id']}.power becomes false",
                f"{fd['id']}.brightness becomes {b}",
                f"{fd['id']}.brightness becomes {max(0, min(100, b + 20))}",
                f"{fd['id']}.brightness becomes {max(0, min(100, b - 20))}",
            ])
        elif fd["kind"] == "thermostat":
            t = int(fd.get("target_temperature", 20))
            distractors.extend([
                f"{fd['id']}.target_temperature becomes {t}",
                f"{fd['id']}.target_temperature becomes {t + 2}",
                f"{fd['id']}.target_temperature becomes {t - 2}",
            ])
        elif fd["kind"] == "lock":
            distractors.extend([f"{fd['id']}.locked becomes false", f"{fd['id']}.locked becomes true"])
        else:
            distractors.extend([f"{fd['id']}.power becomes true", f"{fd['id']}.power becomes false"])
    uniq_o = list(dict.fromkeys([outcome_text] + [x for x in distractors if x != outcome_text]))[:6]
    rng.shuffle(uniq_o)
    crit_o = {_rand_key(rng): o for o in uniq_o}
    gold_o = next(k for k, v in crit_o.items() if v == outcome_text)
    out_rows.append(
        {
            "id": f"s5_home:{sc_idx}:outcome",
            "source": "herb150m_v2_s5:home_appliance",
            "family": "Home-Appliance",
            "language": "en",
            "state": state,
            "kind": "choice",
            "instructions": rng.choice([
                "What is the concrete immediate outcome after applying the correct handling?",
                "Select the immediate device property effect resulting from valid request resolution.",
            ]),
            "criteria": crit_o,
            "gold": gold_o,
        }
    )

    # Q3: Numeric post-brightness / post-temperature checks
    for fd in focus_devs[:2]:
        if fd["kind"] == "light":
            true_b = int(post_state[fd["id"]]["brightness"])
            old_b = int(fd["brightness"])
            cand_vals = list({true_b, old_b, max(0, true_b - 20), min(100, true_b + 20), max(0, old_b - 20)})
            while len(cand_vals) < 4:
                cand_vals.append(rng.choice([10, 25, 50, 75, 90]))
                cand_vals = list(dict.fromkeys(cand_vals))
            cand_strs = [str(v) for v in cand_vals[:5]]
            rng.shuffle(cand_strs)
            crit_b = {_rand_key(rng): s for s in cand_strs}
            gold_b = next(k for k, v in crit_b.items() if v == str(true_b))
            out_rows.append(
                {
                    "id": f"s5_home:{sc_idx}:bright:{fd['id']}",
                    "source": "herb150m_v2_s5:home_appliance",
                    "family": "Home-Appliance",
                    "language": "en",
                    "state": state,
                    "kind": "choice",
                    "instructions": f"Immediately after correct handling, what is brightness for {fd['id']}?",
                    "criteria": crit_b,
                    "gold": gold_b,
                }
            )
        elif fd["kind"] == "thermostat":
            true_t = int(post_state[fd["id"]]["target_temperature"])
            old_t = int(fd["target_temperature"])
            cands = list({str(true_t), str(old_t), str(old_t + 2), str(old_t - 2), str(true_t + 1)})[:5]
            rng.shuffle(cands)
            crit_t = {_rand_key(rng): s for s in cands}
            gold_t = next(k for k, v in crit_t.items() if v == str(true_t))
            out_rows.append(
                {
                    "id": f"s5_home:{sc_idx}:temp:{fd['id']}",
                    "source": "herb150m_v2_s5:home_appliance",
                    "family": "Home-Appliance",
                    "language": "en",
                    "state": state,
                    "kind": "choice",
                    "instructions": f"Immediately after correct handling, what is target_temperature for {fd['id']}?",
                    "criteria": crit_t,
                    "gold": gold_t,
                }
            )

    # Q4: Post-handling power with randomized k_<8hex> option keys & boolean + tri-state wording
    for d in {dev["id"]: dev for dev in focus_devs[:2] + rng.sample(devices, k=min(len(devices), 2))}.values():
        p_val = bool(post_state[d["id"]]["power"])
        ky, kn, ku = _rand_key(rng), _rand_key(rng), _rand_key(rng)
        opts_p = [(ky, "true"), (kn, "false")]
        if rng.random() < 0.5:
            opts_p.append((ku, "unchanged / not applicable"))
        rng.shuffle(opts_p)
        out_rows.append(
            {
                "id": f"s5_home:{sc_idx}:pwr:{d['id']}",
                "source": "herb150m_v2_s5:home_appliance",
                "family": "Home-Appliance",
                "language": "en",
                "state": state,
                "kind": "choice",
                "instructions": f"Immediately after correct handling, what is power for {d['id']}?",
                "criteria": dict(opts_p),
                "gold": ky if p_val else kn,
            }
        )

    # Q5: Justified target membership (exact randomized k_<8hex> keys + phrasing variants)
    for d in {dev["id"]: dev for dev in focus_devs[:1] + rng.sample(devices, k=min(len(devices), 2))}.values():
        in_t = d["id"] in target_ids
        ky, kn = _rand_key(rng), _rand_key(rng)
        opts_t = [(ky, "yes, this device is in the justified target set"), (kn, "no, this device is not in the justified target set")]
        rng.shuffle(opts_t)
        out_rows.append(
            {
                "id": f"s5_home:{sc_idx}:tgt:{d['id']}",
                "source": "herb150m_v2_s5:home_appliance",
                "family": "Home-Appliance",
                "language": "en",
                "state": state,
                "kind": "choice",
                "instructions": rng.choice([
                    f"Is {d['id']} in the justified device target set for this request?",
                    f"Does {d['id']} belong to the justified target device set for resolving '{req}'?",
                ]),
                "criteria": dict(opts_t),
                "gold": ky if in_t else kn,
            }
        )

    return out_rows


def main() -> int:
    ap = argparse.ArgumentParser(description="Build Stage-5 dense POP909 + upgraded Home-Appliance pack.")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--n-pop909", type=int, default=25000)
    ap.add_argument("--n-home", type=int, default=35000)
    ap.add_argument("--seed", type=int, default=2031)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    args.out.parent.mkdir(parents=True, exist_ok=True)

    rows = [generate_dense_pop909_row(i, rng) for i in range(args.n_pop909)]
    home_rows: list[dict[str, Any]] = []
    sc_idx = 0
    while len(home_rows) < args.n_home:
        home_rows.extend(_make_stage5_home_scenario(sc_idx, rng))
        sc_idx += 1
    rows.extend(home_rows[: args.n_home])
    rng.shuffle(rows)

    with args.out.open("w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    print(json.dumps({"out": str(args.out), "total_rows": len(rows), "pop909_dense": args.n_pop909, "home_v2": args.n_home, "home_scenarios": sc_idx}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
