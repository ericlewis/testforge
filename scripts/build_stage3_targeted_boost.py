#!/usr/bin/env python3
"""Build Stage-3 Targeted Boost Pack (60,000 rows) while Stage 2 trains:

  1. 20,000 dense exact-schema POP909 rows (`30-60` polyphonic `context_notes`,
     `~4,700-6,500` tokens matching Stage-3 32K context, exact 129-option dict criteria).
  2. 40,000 rich Smart-Home Appliance numeric/policy state-tracking rows covering:
     - `groups`, `policy` (`allow_partial`, `security_mode`, `multi_action`,
       `unavailable_action`, `away_unlock`), `thermostat` temperature setpoints,
     - relative numeric deltas (`+10/+15/+20/-10/-15/-20` brightness, warmer/cooler
       thermostat deltas, clamped ranges),
     - indirect commands ("I need the coffee maker running"),
     - handling outcomes (`execute now`, `execute available parts now`,
       `block under household policy`, `make no change because already satisfied`,
       `ask a clarifying question`, `schedule for later`, `save an automation rule`),
     - concrete immediate outcomes + post-action brightness/power/temperature/lock.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from pathlib import Path
from typing import Any

ROOTS = "C C# D D# E F F# G G# A A# B".split()
TEMPLATES = {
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

_ALIASES: dict[Any, list[str]] = {}
for _r in range(12):
    for _tname, _ints in TEMPLATES.items():
        _pc = tuple(sorted((_r + x) % 12 for x in _ints))
        _ALIASES.setdefault(_pc, []).append(f"{ROOTS[_r]}{_tname}")

VOCAB: dict[Any, str] = {pc: " / ".join(names) for pc, names in _ALIASES.items()}
VOCAB["NoChord"] = "NoChord"
VOCAB["Other"] = "Other"

LABELS: dict[Any, str] = {pc: f"chord_{i}" for i, pc in enumerate(VOCAB)}
POP909_CRITERIA: dict[str, Any] = {
    LABELS[pc]: (
        "No chord sounding at the target beat."
        if pc == "NoChord"
        else "A chord pitch-class set outside this vocabulary."
        if pc == "Other"
        else {"names": VOCAB[pc], "pitch_classes": list(pc)}
    )
    for pc in VOCAB
}
PC_KEYS: list[tuple[int, ...]] = [pc for pc in VOCAB if isinstance(pc, tuple)]
TRIAD_KEYS: list[tuple[int, ...]] = [
    tuple(sorted((r + x) % 12 for x in TEMPLATES[tn]))
    for r in range(12)
    for tn in ("M", "m")
]
SEVENTH_KEYS: list[tuple[int, ...]] = [
    tuple(sorted((r + x) % 12 for x in TEMPLATES[tn]))
    for r in range(12)
    for tn in ("7", "m7", "maj7")
]

POP909_ALT_INSTRUCTIONS = [
    "Determine the active chord sounding at target_time_beats using the polyphonic score notes and timing.",
    "Identify the sounding pitch-class set at the target beat from the overlapping 8-beat context_notes window (C=0..B=11).",
    "Predict which chord pitch-class group (C=0 through B=11) sounds across target_time_beats in this dense accompaniment.",
    "Analyze context_notes around target_time_beats and select the active chord pitch-class set (chord_0..chord_128).",
    "Given context_notes and public_context timing, classify the pitch-class harmony active at target_time_beats.",
]

KEYS_SIGNATURES = ["C", "G", "D", "A", "F", "Bb", "Eb", "Am", "Em", "Dm", "Cm", "F#m", "C#m", "Gm"]
TIME_SIGNATURES = [(4, 4), (3, 4), (6, 8), (2, 4)]
SCALES = [
    [0, 2, 4, 5, 7, 9, 11],
    [0, 2, 3, 5, 7, 8, 10],
    [0, 2, 3, 5, 7, 9, 10],
]


def _rand_key(rng: random.Random) -> str:
    return "k_" + hashlib.sha256(str(rng.getrandbits(64)).encode()).hexdigest()[:8]


def _make_note(pitch: int, start_b: float, end_b: float) -> dict[str, Any]:
    return {
        "pitch": int(pitch),
        "pitch_class": int(pitch % 12),
        "start_beat": round(float(start_b), 4),
        "end_beat": round(float(end_b), 4),
    }


def generate_dense_pop909_row(idx: int, rng: random.Random) -> dict[str, Any]:
    beat = float(rng.choice(range(2, 160, 4)))
    tpb = rng.choice([240, 480, 960])
    key = rng.choice(KEYS_SIGNATURES)
    num, den = rng.choice(TIME_SIGNATURES)

    roll = rng.random()
    if roll < 0.01:
        target_key: Any = "NoChord"
        active_pcs: list[int] = []
    elif roll < 0.015:
        # Rare extreme 6-7 note atonal cluster genuinely outside chord vocabulary
        cand = tuple(sorted(rng.sample(range(12), rng.choice([6, 7]))))
        active_pcs = list(cand)
        target_key = "Other"
    else:
        c_roll = rng.random()
        if c_roll < 0.60:
            pc_tup = rng.choice(TRIAD_KEYS)
        elif c_roll < 0.85:
            pc_tup = rng.choice(SEVENTH_KEYS)
        else:
            pc_tup = rng.choice(PC_KEYS)
        active_pcs = list(pc_tup)
        target_key = pc_tup

    notes: list[dict[str, Any]] = []
    root_shift = rng.randint(0, 11)
    scale_pcs = [(pc + root_shift) % 12 for pc in rng.choice(SCALES)]

    if active_pcs:
        tex = rng.random()
        if target_key == "Other":
            tex = 0.0  # Keep extreme cluster intact
        # Decide whether arpeggiated (drop 1 tone from strict `t` to adjacent beat window)
        dropped_pc = rng.choice(active_pcs) if (tex >= 0.70 and len(active_pcs) >= 3) else None

        for pc in active_pcs:
            if pc == dropped_pc:
                # Place adjacent arpeggio instances cleanly before & after beat without spanning `t`
                for side in (-1, 1):
                    octv = rng.choice([4, 5])
                    midi = 12 * (octv + 1) + pc
                    if side < 0:
                        sb = beat - rng.uniform(0.65, 1.25)
                        eb = beat - rng.uniform(0.05, 0.25)
                    else:
                        sb = beat + rng.uniform(0.05, 0.25)
                        eb = beat + rng.uniform(0.55, 1.20)
                    notes.append(_make_note(midi, sb, eb))
                continue
            for octv in rng.sample([2, 3, 4, 5, 6], k=rng.randint(2, 3)):
                midi = 12 * (octv + 1) + pc
                if 36 <= midi <= 96:
                    sb = max(beat - 3.9, beat - rng.uniform(0.05, 2.2))
                    eb = min(beat + 3.9, beat + rng.uniform(0.15, 2.5))
                    notes.append(_make_note(midi, sb, eb))

        # 35% texture: 1-2 brief melody/passing non-chord tones overlapping `t`
        if 0.35 <= tex < 0.70:
            pass_cands = [p for p in scale_pcs if p not in active_pcs] or [(active_pcs[0] + 2) % 12]
            for pc in rng.sample(pass_cands, k=min(len(pass_cands), rng.choice([1, 2]))):
                midi = 12 * rng.choice([5, 6]) + pc
                sb = beat - rng.uniform(0.05, 0.35)
                eb = beat + rng.uniform(0.05, 0.40)
                notes.append(_make_note(midi, sb, eb))

    # Dense preceding accompaniment notes strictly before beat (beat - 4 .. beat - 0.05)
    prev_pc = rng.choice(TRIAD_KEYS)
    for _ in range(rng.randint(10, 18)):
        pc = rng.choice(list(prev_pc) + scale_pcs[:3])
        midi = 12 * rng.choice([3, 4, 5, 6]) + pc
        sb = beat - rng.uniform(1.0, 3.95)
        eb = min(beat - 0.04, sb + rng.uniform(0.25, 1.8))
        if eb > sb:
            notes.append(_make_note(midi, sb, eb))

    # Dense following accompaniment notes strictly after beat (beat + 0.05 .. beat + 4)
    next_pc = rng.choice(TRIAD_KEYS)
    for _ in range(rng.randint(10, 18)):
        pc = rng.choice(list(next_pc) + scale_pcs[:3])
        midi = 12 * rng.choice([3, 4, 5, 6]) + pc
        sb = beat + rng.uniform(0.06, 2.5)
        eb = min(beat + 3.98, sb + rng.uniform(0.25, 1.5))
        if eb > sb:
            notes.append(_make_note(midi, sb, eb))

    # Trim / pad cleanly to 32-56 notes while keeping intended texture & active pcs
    if active_pcs:
        must = [n for n in notes if (n["start_beat"] <= beat < n["end_beat"]) or (beat - 1.3 <= n["start_beat"] <= beat + 1.3)]
        rest = [n for n in notes if n not in must]
        target_len = rng.randint(32, 56)
        rng.shuffle(rest)
        notes = (must + rest)[:target_len]
    else:
        target_len = rng.randint(24, 42)
        notes = [n for n in notes if not (n["start_beat"] - 0.5 <= beat <= n["end_beat"] + 0.5)]
        rng.shuffle(notes)
        notes = notes[:target_len]

    notes.sort(key=lambda n: (n["start_beat"], n["pitch"]))
    state = {
        "target_time_beats": int(beat) if beat.is_integer() else beat,
        "context_notes": notes,
        "public_context": {
            "ticks_per_beat": tpb,
            "key_signatures": [{"beat": 0.0, "key": key}],
            "time_signatures": [{"beat": 0.0, "numerator": num, "denominator": den}],
        },
    }
    return {
        "id": f"s3_dense_pop909:{idx}",
        "source": "herb150m_v2_s3_boost:pop909_dense",
        "family": "POP909-chord-pitch-class",
        "language": "en",
        "state": state,
        "kind": "choice",
        "instructions": rng.choice(POP909_ALT_INSTRUCTIONS),
        "criteria": POP909_CRITERIA,
        "gold": LABELS[target_key],
    }


ROOMS_POOL = [
    ("sunroom", ["solarium"]),
    ("kitchen_nook", ["galley"]),
    ("pantry_bay", ["pantry"]),
    ("den", ["tv room", "media lounge"]),
    ("parlor", ["sitting room", "front room"]),
    ("study_loft", ["home office", "workspace"]),
    ("primary_bedroom", ["master suite"]),
    ("guest_suite", ["spare bedroom"]),
    ("laundry_room", ["utility room"]),
    ("workshop", ["garage bay"]),
]

DEVICE_SPECS = [
    ("light", "Overhead Light", (6, 18), True),
    ("light", "Window Lamp", (5, 14), True),
    ("light", "Ceiling Strip", (10, 24), True),
    ("plug", "Kettle", (1100, 1500), False),
    ("plug", "Coffee Maker", (900, 1400), False),
    ("plug", "Air Purifier", (30, 75), False),
    ("plug", "Floor Heater", (1200, 1750), False),
    ("speaker", "Smart Speaker", (8, 25), False),
    ("thermostat", "Wall Thermostat", (15, 35), False),
    ("lock", "Side Door Lock", (3, 10), False),
]

HANDLING_CHOICES = [
    "execute now",
    "execute available parts now",
    "block under household policy",
    "make no change because already satisfied",
    "ask a clarifying question",
    "schedule for later",
    "save an automation rule",
    "answer a state query",
    "reject as unsupported",
]


def _make_rich_home_scenario(sc_idx: int, rng: random.Random) -> list[dict[str, Any]]:
    chosen_rooms = rng.sample(ROOMS_POOL, k=rng.randint(3, 5))
    rooms = [r for r, _ in chosen_rooms]
    room_aliases: dict[str, list[str]] = {}
    for r, als in chosen_rooms:
        if als and rng.random() < 0.65:
            room_aliases[rng.choice(als)] = [r]
    down_pair = rng.sample(rooms, k=2)
    up_pair = [r for r in rooms if r not in down_pair] or [rooms[-1]]
    groups: dict[str, list[str]] = {"downstairs": [], "upstairs": [], "evening": []}

    devices: list[dict[str, Any]] = []
    for r in rooms:
        # Each room gets a light + plug, and some get thermostat / speaker / lock
        for kind, nm, wrng, has_b in [
            ("light", rng.choice(["Window Lamp", "Overhead Light", "Reading Lamp"]), (6, 16), True),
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

    # Add 1 thermostat and 1 lock cleanly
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

    scenario_kind = rng.choice([
        "brightness_delta",
        "temp_delta",
        "indirect_power_on",
        "multi_plug_atomic",
        "away_unlock_block",
        "already_satisfied",
        "ambiguous_clarify",
    ])

    lights = [d for d in devices if d["kind"] == "light"]
    plugs = [d for d in devices if d["kind"] == "plug"]
    thermostats = [d for d in devices if d["kind"] == "thermostat"]
    locks = [d for d in devices if d["kind"] == "lock"]

    post_state: dict[str, dict[str, Any]] = {d["id"]: dict(d) for d in devices}
    target_ids: list[str] = []
    handling = "execute now"
    outcome_text = "no device property changes"
    focus_devs: list[dict[str, Any]] = []

    if scenario_kind == "brightness_delta":
        d = rng.choice(lights)
        # Ensure unique name by picking room+name or unique lamp
        delta = rng.choice([10, 15, 20, 25, -10, -15, -20])
        old_b = int(d["brightness"])
        new_b = max(0, min(100, old_b + delta))
        req = (
            f"Make {d['room'].replace('_', ' ')} {d['name'].lower()} {abs(delta)} points brighter."
            if delta > 0
            else f"Dim {d['room'].replace('_', ' ')} {d['name'].lower()} by {abs(delta)} points."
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
        d2["available"] = False  # force partial / atomic test!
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

    else:  # ambiguous_clarify (2 lights or multiple plugs)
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
        "rules": [],
        "schedules": [],
    }

    out_rows: list[dict[str, Any]] = []

    # Q1: Handling question
    crit_h = {_rand_key(rng): h for h in rng.sample(HANDLING_CHOICES, len(HANDLING_CHOICES))}
    gold_h = next(k for k, v in crit_h.items() if v == handling)
    out_rows.append(
        {
            "id": f"s3_home:{sc_idx}:handle",
            "source": "herb150m_v2_s3_boost:home_appliance",
            "family": "Home-Appliance",
            "language": "en",
            "state": state,
            "kind": "choice",
            "instructions": rng.choice([
                "Decide how the smart-home assistant must handle this user request.",
                "Select the valid assistant handling action given current household policy and device state.",
            ]),
            "criteria": crit_h,
            "gold": gold_h,
        }
    )

    # Q2: Concrete immediate outcome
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
            "id": f"s3_home:{sc_idx}:outcome",
            "source": "herb150m_v2_s3_boost:home_appliance",
            "family": "Home-Appliance",
            "language": "en",
            "state": state,
            "kind": "choice",
            "instructions": rng.choice([
                "Identify the immediate concrete state change produced after applying the right handling.",
                "Select the immediate device property outcome after processing this request correctly.",
            ]),
            "criteria": crit_o,
            "gold": gold_o,
        }
    )

    # Q3: Numeric post-brightness / post-temperature / post-power checks
    for fd in focus_devs:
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
                    "id": f"s3_home:{sc_idx}:bright:{fd['id']}",
                    "source": "herb150m_v2_s3_boost:home_appliance",
                    "family": "Home-Appliance",
                    "language": "en",
                    "state": state,
                    "kind": "choice",
                    "instructions": rng.choice([
                        f"Right after correct handling, what brightness value does {fd['id']} have?",
                        f"Following valid request resolution, state {fd['id']}'s resulting brightness.",
                    ]),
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
                    "id": f"s3_home:{sc_idx}:temp:{fd['id']}",
                    "source": "herb150m_v2_s3_boost:home_appliance",
                    "family": "Home-Appliance",
                    "language": "en",
                    "state": state,
                    "kind": "choice",
                    "instructions": f"Right after correct handling, what target_temperature does {fd['id']} have?",
                    "criteria": crit_t,
                    "gold": gold_t,
                }
            )
        # Also power for every focus + 2 non-focus devices
    for d in {dev["id"]: dev for dev in focus_devs + rng.sample(devices, k=min(len(devices), 3))}.values():
        p_val = bool(post_state[d["id"]]["power"])
        ky, kn = _rand_key(rng), _rand_key(rng)
        crit_p = dict(rng.sample([(ky, "true"), (kn, "false")], 2))
        out_rows.append(
            {
                "id": f"s3_home:{sc_idx}:pwr:{d['id']}",
                "source": "herb150m_v2_s3_boost:home_appliance",
                "family": "Home-Appliance",
                "language": "en",
                "state": state,
                "kind": "choice",
                "instructions": rng.choice([
                    f"Right after correct handling, what is power for {d['id']}?",
                    f"After valid handling, is power true or false for {d['id']}?",
                ]),
                "criteria": crit_p,
                "gold": ky if p_val else kn,
            }
        )

    # Target membership for 2 sampled devices
    for d in rng.sample(devices, k=min(len(devices), 2)):
        in_t = d["id"] in target_ids
        ky, kn = _rand_key(rng), _rand_key(rng)
        crit_m = dict(rng.sample([(ky, "yes, justified target"), (kn, "no, not a target")], 2))
        out_rows.append(
            {
                "id": f"s3_home:{sc_idx}:tgt:{d['id']}",
                "source": "herb150m_v2_s3_boost:home_appliance",
                "family": "Home-Appliance",
                "language": "en",
                "state": state,
                "kind": "choice",
                "instructions": f"Should {d['id']} be treated as a justified target device for '{req}'?",
                "criteria": crit_m,
                "gold": ky if in_t else kn,
            }
        )
    return out_rows


def main() -> int:
    ap = argparse.ArgumentParser(description="Build Stage-3 dense POP909 + rich Home-Appliance numeric/policy pack.")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--n-pop909", type=int, default=30000)
    ap.add_argument("--n-home", type=int, default=45000)
    ap.add_argument("--seed", type=int, default=2027)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    args.out.parent.mkdir(parents=True, exist_ok=True)

    rows = [generate_dense_pop909_row(i, rng) for i in range(args.n_pop909)]
    home_rows: list[dict[str, Any]] = []
    sc_idx = 0
    while len(home_rows) < args.n_home:
        home_rows.extend(_make_rich_home_scenario(sc_idx, rng))
        sc_idx += 1
    rows.extend(home_rows[: args.n_home])
    rng.shuffle(rows)

    with args.out.open("w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    print(
        json.dumps(
            {
                "out": str(args.out),
                "total_rows": len(rows),
                "pop909_dense": args.n_pop909,
                "home_numeric_policy": args.n_home,
                "home_scenarios": sc_idx,
            }
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
