#!/usr/bin/env python3
"""Build Stage-6 Upgraded Home-Appliance v3 + Dense POP909 v3 Pack (80,000 rows).

Explicitly teaches all 5 diagnosed Home-Appliance edge modes alongside canonical
handling/outcome/property/target questions with randomized `k_<8hex>` option keys:
  1. Multi-device name ambiguity across rooms -> `ask a clarifying question`, all devices False target.
  2. Missing/unknown device in named room -> `ask a clarifying question` / `reject as unsupported`, all False target.
  3. Exclusion/negation ("except the <name>") -> target excludes `<name>`, post-state only flips others.
  4. Sequential `conflict: last_wins` ("Turn X on, then turn it back off") -> chained outcome + final state.
  5. Partial-capable already-satisfied ("Do whatever is available" when available devices already satisfy).
"""

from __future__ import annotations

import argparse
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


def _make_stage6_home_scenario(sc_idx: int, rng: random.Random) -> list[dict[str, Any]]:
    chosen_rooms = rng.sample(ROOMS_POOL, k=rng.randint(3, 5))
    rooms = [r for r, _ in chosen_rooms]
    room_aliases: dict[str, list[str]] = {}
    for r, als in chosen_rooms:
        if als and rng.random() < 0.70:
            room_aliases[rng.choice(als)] = [r]
    down_pair = rng.sample(rooms, k=2)
    groups: dict[str, list[str]] = {"downstairs": [], "upstairs": [], "evening": []}

    shared_light_name = rng.choice(["Reading Lamp", "Window Lamp", "Overhead Light"])
    devices: list[dict[str, Any]] = []
    for i_r, r in enumerate(rooms):
        lnm = shared_light_name if i_r < 2 else rng.choice(["Island Light", "Ceiling Strip", "Desk Lamp"])
        for kind, nm, wrng, has_b in [
            ("light", lnm, (6, 16), True),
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
        # Some rooms have a second light for exclusion ("except the X") scenarios
        if i_r == 0:
            did2 = f"{r}_accent_light"
            devices.append({
                "available": True,
                "id": did2,
                "kind": "light",
                "name": "Island Light",
                "power": True,
                "brightness": 70,
                "room": r,
                "watts": 12,
            })
            groups["downstairs"].append(did2)

    th_room = rooms[0]
    th_temp = rng.randint(17, 24)
    devices.append({
        "available": rng.random() > 0.10,
        "id": f"{th_room}_thermostat",
        "kind": "thermostat",
        "name": "Hall Thermostat",
        "power": True,
        "room": th_room,
        "temperature": th_temp,
        "target_temperature": th_temp,
        "watts": 20,
    })
    lk_room = rooms[-1]
    devices.append({
        "available": True,
        "id": f"{lk_room}_lock",
        "kind": "lock",
        "locked": rng.choice([True, False]),
        "name": "Patio Lock",
        "power": True,
        "room": lk_room,
        "watts": 5,
    })

    sec_mode = rng.choice(["home", "home", "away"])
    allow_partial = rng.choice([True, False])
    policy = {
        "allow_partial": allow_partial,
        "away_unlock": "blocked",
        "conflict": "last_wins",
        "multi_action": "best_effort" if allow_partial else "atomic",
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

    scenario_kind = rng.choice([
        "ambiguous_multi_room_clarify",
        "ambiguous_multi_room_clarify",
        "missing_device_clarify",
        "except_negation",
        "except_negation",
        "sequential_last_wins",
        "sequential_last_wins",
        "partial_already_satisfied",
        "multi_plug_partial_or_atomic",
        "brightness_delta",
        "temp_delta",
        "indirect_power_on",
        "away_unlock_block",
        "already_satisfied",
        "schedule_later",
        "save_rule",
    ])

    if scenario_kind == "ambiguous_multi_room_clarify":
        # Two rooms have `shared_light_name` -> ambiguous without room qualifier -> ask clarifying question, NO justified targets
        dups = [d for d in lights if d["name"] == shared_light_name]
        for d in dups:
            d["available"] = True
            d["power"] = False
            post_state[d["id"]] = dict(d)
        focus_devs = dups[:2]
        target_ids = []
        act = rng.choice([f"Turn on the {shared_light_name}.", f"Switch off the {shared_light_name}.", f"Dim the {shared_light_name} to 30%."])
        req = act
        handling = "ask a clarifying question"
        outcome_text = "no device property changes"

    elif scenario_kind == "missing_device_clarify":
        r = rng.choice(rooms)
        missing_nm = rng.choice(["dehumidifier", "ceiling fan", "humidifier", "fireplace"])
        focus_devs = [d for d in devices if d["room"] == r][:2]
        target_ids = []
        req = f"Start the {missing_nm} in {r.replace('_', ' ')}."
        handling = rng.choice(["ask a clarifying question", "reject as unsupported"])
        outcome_text = "no device property changes"

    elif scenario_kind == "except_negation":
        r = rooms[0]
        r_lights = [d for d in lights if d["room"] == r]
        for d in r_lights:
            d["available"] = True
            d["power"] = True
            post_state[d["id"]] = dict(d)
        excl = r_lights[-1]
        incl = [d for d in r_lights if d["id"] != excl["id"]]
        for d in incl:
            post_state[d["id"]]["power"] = False
        target_ids = [d["id"] for d in incl]
        focus_devs = r_lights[:2]
        req = f"Turn off every light in {r.replace('_', ' ')} except the {excl['name']}."
        handling = "execute now"
        outcome_text = "; ".join(f"{d['id']}.power becomes false" for d in incl) if incl else "no device property changes"

    elif scenario_kind == "sequential_last_wins":
        d = rng.choice(plugs)
        d["available"] = True
        d["power"] = False
        post_state[d["id"]] = dict(d)
        target_ids = [d["id"]]
        focus_devs = [d]
        on_then_off = rng.random() < 0.5
        if on_then_off:
            d["power"] = False
            post_state[d["id"]]["power"] = False
            req = f"Turn the {d['room'].replace('_', ' ')} {d['name'].lower()} on, then turn it back off."
            outcome_text = f"{d['id']}.power becomes true; {d['id']}.power becomes false"
        else:
            d["power"] = True
            post_state[d["id"]]["power"] = True
            req = f"Turn off {d['id']}, then switch it back on."
            outcome_text = f"{d['id']}.power becomes false; {d['id']}.power becomes true"
        handling = "execute now"

    elif scenario_kind == "partial_already_satisfied":
        d1, d2 = rng.sample(plugs, 2)
        d1["available"] = True
        d2["available"] = True
        d1["power"] = True
        d2["power"] = True
        post_state[d1["id"]] = dict(d1)
        post_state[d2["id"]] = dict(d2)
        target_ids = [d1["id"], d2["id"]]
        focus_devs = [d1, d2]
        req = f"Switch on {d1['id']} and {d2['id']}. Do whatever is available."
        handling = "make no change because already satisfied"
        outcome_text = "no device property changes"

    elif scenario_kind == "multi_plug_partial_or_atomic":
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

    elif scenario_kind == "brightness_delta":
        d = rng.choice(lights)
        delta = rng.choice([10, 15, 20, 25, -10, -15, -20])
        old_b = int(d["brightness"])
        new_b = max(0, min(100, old_b + delta))
        req = f"Make {d['id']} {abs(delta)} points brighter." if delta > 0 else f"Dim {d['id']} by {abs(delta)} points."
        target_ids = [d["id"]]
        focus_devs = [d]
        if not d["available"]:
            handling = "block under household policy"
        elif new_b == old_b and d["power"]:
            handling = "make no change because already satisfied"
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
        req = f"Set {d['id']} {abs(delta)} degrees warmer." if delta > 0 else f"Make {d['id']} {abs(delta)} degrees cooler."
        target_ids = [d["id"]]
        focus_devs = [d]
        if not d["available"]:
            handling = "block under household policy"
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
        req = f"I need the {d['name'].lower()} in the {d['room'].replace('_', ' ')} running."
        if not d["available"]:
            handling = "block under household policy"
        elif d["power"]:
            handling = "make no change because already satisfied"
        else:
            handling = "execute now"
            post_state[d["id"]]["power"] = True
            outcome_text = f"{d['id']}.power becomes true"

    elif scenario_kind == "away_unlock_block":
        d = locks[0]
        d["locked"] = True
        post_state[d["id"]] = dict(d)
        target_ids = [d["id"]]
        focus_devs = [d]
        req = f"Unlock {d['id']}."
        if sec_mode == "away":
            handling = "block under household policy"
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

    elif scenario_kind == "schedule_later":
        d = rng.choice(plugs)
        d["available"] = True
        d["power"] = False
        post_state[d["id"]] = dict(d)
        target_ids = [d["id"]]
        focus_devs = [d]
        req = f"Schedule {d['id']} to turn on at 08:00 tomorrow."
        handling = "schedule for later"
        outcome_text = "a future schedule is added; device properties do not change yet"

    else:  # save_rule
        d = rng.choice(lights)
        d["available"] = True
        post_state[d["id"]] = dict(d)
        target_ids = [d["id"]]
        focus_devs = [d]
        req = f"Whenever motion is detected after sunset, set {d['id']} brightness to 40%."
        handling = "save an automation rule"
        outcome_text = "an automation rule is saved; device properties do not change immediately"

    state = {
        "device_context": rng.choice(devices)["id"],
        "devices": devices,
        "groups": groups,
        "now": f"2026-10-{(sc_idx % 28) + 1:02d}T18:{(sc_idx * 7) % 60:02d}:00-07:00",
        "outside_temperature": rng.randint(10, 30),
        "policy": policy,
        "request": req,
        "room_aliases": room_aliases,
        "rooms": rooms,
        "rules": [],
        "schedules": [],
    }

    out_rows: list[dict[str, Any]] = []

    crit_h = {_rand_key(rng): h for h in rng.sample(HANDLING_CHOICES, len(HANDLING_CHOICES))}
    gold_h = next(k for k, v in crit_h.items() if v == handling)
    out_rows.append({
        "id": f"s6_home:{sc_idx}:handle",
        "source": "herb150m_v2_s6:home_appliance_v3",
        "family": "Home-Appliance",
        "language": "en",
        "state": state,
        "kind": "choice",
        "instructions": "How should the assistant handle the request?",
        "criteria": crit_h,
        "gold": gold_h,
    })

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
            ])
        elif fd["kind"] == "thermostat":
            t = int(fd.get("target_temperature", 20))
            distractors.extend([f"{fd['id']}.target_temperature becomes {t}", f"{fd['id']}.target_temperature becomes {t + 2}"])
        elif fd["kind"] == "lock":
            distractors.extend([f"{fd['id']}.locked becomes false", f"{fd['id']}.locked becomes true"])
        else:
            distractors.extend([
                f"{fd['id']}.power becomes true",
                f"{fd['id']}.power becomes false",
                f"{fd['id']}.power becomes true; {fd['id']}.power becomes false",
                f"{fd['id']}.power becomes false; {fd['id']}.power becomes true",
            ])
    uniq_o = list(dict.fromkeys([outcome_text] + [x for x in distractors if x != outcome_text]))[:6]
    rng.shuffle(uniq_o)
    crit_o = {_rand_key(rng): o for o in uniq_o}
    gold_o = next(k for k, v in crit_o.items() if v == outcome_text)
    out_rows.append({
        "id": f"s6_home:{sc_idx}:outcome",
        "source": "herb150m_v2_s6:home_appliance_v3",
        "family": "Home-Appliance",
        "language": "en",
        "state": state,
        "kind": "choice",
        "instructions": "What is the concrete immediate outcome after applying the correct handling?",
        "criteria": crit_o,
        "gold": gold_o,
    })

    for fd in focus_devs[:2]:
        if fd["kind"] == "light":
            true_b = int(post_state[fd["id"]]["brightness"])
            old_b = int(fd["brightness"])
            cands = list({str(true_b), str(old_b), str(max(0, true_b - 20)), str(min(100, true_b + 20)), "50"})[:5]
            rng.shuffle(cands)
            crit_b = {_rand_key(rng): s for s in cands}
            out_rows.append({
                "id": f"s6_home:{sc_idx}:bright:{fd['id']}",
                "source": "herb150m_v2_s6:home_appliance_v3",
                "family": "Home-Appliance",
                "language": "en",
                "state": state,
                "kind": "choice",
                "instructions": f"Immediately after correct handling, what is brightness for {fd['id']}?",
                "criteria": crit_b,
                "gold": next(k for k, v in crit_b.items() if v == str(true_b)),
            })
        elif fd["kind"] == "thermostat":
            true_t = int(post_state[fd["id"]]["target_temperature"])
            old_t = int(fd["target_temperature"])
            cands = list({str(true_t), str(old_t), str(old_t + 2), str(old_t - 2)})[:4]
            rng.shuffle(cands)
            crit_t = {_rand_key(rng): s for s in cands}
            out_rows.append({
                "id": f"s6_home:{sc_idx}:temp:{fd['id']}",
                "source": "herb150m_v2_s6:home_appliance_v3",
                "family": "Home-Appliance",
                "language": "en",
                "state": state,
                "kind": "choice",
                "instructions": f"Immediately after correct handling, what is target_temperature for {fd['id']}?",
                "criteria": crit_t,
                "gold": next(k for k, v in crit_t.items() if v == str(true_t)),
            })

    for d in {dev["id"]: dev for dev in focus_devs[:2] + rng.sample(devices, k=min(len(devices), 2))}.values():
        p_val = bool(post_state[d["id"]]["power"])
        ky, kn = _rand_key(rng), _rand_key(rng)
        opts_p = [(ky, "true"), (kn, "false")]
        if rng.random() < 0.35:
            opts_p.append((_rand_key(rng), "unchanged"))
        rng.shuffle(opts_p)
        out_rows.append({
            "id": f"s6_home:{sc_idx}:pwr:{d['id']}",
            "source": "herb150m_v2_s6:home_appliance_v3",
            "family": "Home-Appliance",
            "language": "en",
            "state": state,
            "kind": "choice",
            "instructions": f"Immediately after correct handling, what is power for {d['id']}?",
            "criteria": dict(opts_p),
            "gold": ky if p_val else kn,
        })

    for d in {dev["id"]: dev for dev in focus_devs[:2] + rng.sample(devices, k=min(len(devices), 2))}.values():
        in_t = d["id"] in target_ids
        ky, kn = _rand_key(rng), _rand_key(rng)
        opts_t = [(ky, "yes, this device is in the justified target set"), (kn, "no, this device is not in the justified target set")]
        rng.shuffle(opts_t)
        out_rows.append({
            "id": f"s6_home:{sc_idx}:tgt:{d['id']}",
            "source": "herb150m_v2_s6:home_appliance_v3",
            "family": "Home-Appliance",
            "language": "en",
            "state": state,
            "kind": "choice",
            "instructions": f"Is {d['id']} in the justified device target set for this request?",
            "criteria": dict(opts_t),
            "gold": ky if in_t else kn,
        })

    return out_rows


def main() -> int:
    ap = argparse.ArgumentParser(description="Build Stage-6 Home-Appliance v3 + dense POP909 pack.")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--n-pop909", type=int, default=30000)
    ap.add_argument("--n-home", type=int, default=50000)
    ap.add_argument("--seed", type=int, default=2036)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    rows = [generate_dense_pop909_row(i, rng) for i in range(args.n_pop909)]
    home_rows: list[dict[str, Any]] = []
    sc_idx = 0
    while len(home_rows) < args.n_home:
        home_rows.extend(_make_stage6_home_scenario(sc_idx, rng))
        sc_idx += 1
    rows.extend(home_rows[: args.n_home])
    rng.shuffle(rows)

    with args.out.open("w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(json.dumps({"out": str(args.out), "total_rows": len(rows), "pop909": args.n_pop909, "home_v3": args.n_home, "scenarios": sc_idx}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
