#!/usr/bin/env python3
"""Generate exact-schema POP909 (129-option dict criteria) + Smart-Home Appliance pack.

Produces:
  - 30,000 novel polyphonic POP909-style chord-pitch-class examples using the exact
    129-option pitch-class vocabulary (`chord_0..chord_128`), dict criteria format
    (`{"names": ..., "pitch_classes": [...]}`), and 8-beat overlapping score context
    around `target_time_beats` (kept safely under 3,800 tokens for Stage-2 4K training).
  - 60,000 novel Smart-Home Appliance state-tracking & action-resolution examples using
    canonical schema fields (`rooms`, `room_aliases`, `devices`, `device_context`,
    `request`, `available`, `power`, `brightness`, `watts`) across completely novel
    randomized households, device inventories, requests, and all 5 question roles
    (`target_member`, `resolution`, `outcome`, `state_read`, `post_*`).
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

assert len(POP909_CRITERIA) == 129
assert POP909_CRITERIA["chord_0"] == {"names": "CM", "pitch_classes": [0, 4, 7]}
assert POP909_CRITERIA["chord_127"] == "No chord sounding at the target beat."
assert POP909_CRITERIA["chord_128"] == "A chord pitch-class set outside this vocabulary."

POP909_ALT_INSTRUCTIONS = [
    "Determine the active chord sounding at target_time_beats using overlapping score notes and key/time signatures.",
    "Identify the sounding pitch-class set at the target beat from the 8-beat context_notes window (C=0..B=11).",
    "Predict which chord pitch-class group (C=0 through B=11) is sounding at target_time_beats in the score context.",
    "Analyze context_notes around target_time_beats and choose the active chord pitch-class set (chord_0..chord_128).",
    "Given context_notes and public_context timing, classify the pitch-class chord sounding at target_time_beats.",
    "Select the matching MIDI pitch-class chord (C=0..B=11), rest (chord_127), or non-vocab set (chord_128) at target_time_beats.",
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


def generate_pop909_row(idx: int, rng: random.Random) -> dict[str, Any]:
    beat = float(rng.choice(range(2, 120, 4)))
    tpb = rng.choice([240, 480, 960])
    key = rng.choice(KEYS_SIGNATURES)
    num, den = rng.choice(TIME_SIGNATURES)

    roll = rng.random()
    if roll < 0.08:
        target_key: Any = "NoChord"
        active_pcs: list[int] = []
    elif roll < 0.16:
        # Pitch-class cluster outside the 127-chord vocabulary (e.g., 5 distinct pcs or semitone cluster)
        while True:
            k_n = rng.choice([1, 2, 4, 5])
            cand = tuple(sorted(rng.sample(range(12), k_n)))
            if cand not in VOCAB:
                active_pcs = list(cand)
                target_key = "Other"
                break
    else:
        pc_tup = rng.choice(PC_KEYS)
        active_pcs = list(pc_tup)
        target_key = pc_tup

    notes: list[dict[str, Any]] = []
    root_shift = rng.randint(0, 11)
    scale = rng.choice(SCALES)
    scale_pcs = [(pc + root_shift) % 12 for pc in scale]

    # 1. Sounding chord notes overlapping target_time_beats (or silence if NoChord)
    if active_pcs:
        # Root/bass voicing + upper voices + occasional arpeggiated sustain
        for pc in active_pcs:
            octaves = rng.sample([3, 4, 5, 6], k=rng.choice([1, 1, 2]))
            for octv in octaves:
                midi = 12 * (octv + 1) + pc
                if 36 <= midi <= 96:
                    sb = beat - rng.uniform(0.05, 1.8)
                    eb = beat + rng.uniform(0.25, 2.2)
                    sb = max(beat - 3.9, sb)
                    eb = min(beat + 3.9, eb)
                    notes.append(_make_note(midi, sb, eb))
        # Optional brief non-chord passing note NOT spanning beat
        if rng.random() < 0.65:
            for _ in range(rng.randint(1, 3)):
                pc = rng.choice(scale_pcs)
                midi = 12 * rng.choice([5, 6]) + pc
                if rng.random() < 0.5:
                    sb = beat - rng.uniform(1.5, 3.0)
                    eb = beat - rng.uniform(0.08, 0.7)
                else:
                    sb = beat + rng.uniform(0.15, 0.8)
                    eb = min(beat + 3.8, sb + rng.uniform(0.25, 1.2))
                notes.append(_make_note(midi, max(beat - 3.9, sb), eb))

    # 2. Preceding harmony context in [beat - 4, beat) ending cleanly before beat
    prev_pc = rng.choice(PC_KEYS)
    for pc in prev_pc:
        sb = beat - rng.uniform(2.8, 3.9)
        eb = beat - rng.uniform(0.15, 1.2)
        if active_pcs or rng.random() < 0.5:
            midi = 12 * rng.choice([4, 5]) + pc
            notes.append(_make_note(midi, sb, eb))

    # 3. Following harmony context in (beat, beat + 4] starting after beat
    next_pc = rng.choice(PC_KEYS)
    for pc in next_pc:
        sb = beat + rng.uniform(0.5, 2.2)
        eb = min(beat + 3.95, sb + rng.uniform(0.5, 1.8))
        if active_pcs or rng.random() < 0.5:
            midi = 12 * rng.choice([4, 5]) + pc
            notes.append(_make_note(midi, sb, eb))

    # Cap total notes safely <= 22 so JSON + 129 options fit easily inside max_len=4096
    rng.shuffle(notes)
    notes = notes[:20]
    notes.sort(key=lambda n: (n["start_beat"], n["pitch"]))

    # Recompute exact sounding pitch classes from generated context if passing notes/drop occurred?
    # Note: above we guaranteed only intended active_pcs span [<= beat <], Wait - what if capping dropped one?
    # Guard against capping dropping an active_pc note by ALWAYS preserving at least one note per active_pc!
    if active_pcs:
        must_keep: list[dict[str, Any]] = []
        seen_pc = set()
        other_notes: list[dict[str, Any]] = []
        for n in notes:
            if n["start_beat"] <= beat < n["end_beat"] and n["pitch_class"] not in seen_pc:
                must_keep.append(n)
                seen_pc.add(n["pitch_class"])
            else:
                other_notes.append(n)
        # Re-add any missing active_pc so gold is 100% mathematically sound
        for pc in active_pcs:
            if pc not in seen_pc:
                midi = 60 + pc
                must_keep.append(_make_note(midi, beat - 0.5, beat + 1.0))
                seen_pc.add(pc)
        keep_n = max(0, 20 - len(must_keep))
        notes = must_keep + other_notes[:keep_n]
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
    instr = rng.choice(POP909_ALT_INSTRUCTIONS)
    return {
        "id": f"exact_pop909:{idx}",
        "source": "herb150m_v2_exact:pop909",
        "family": "POP909-chord-pitch-class",
        "language": "en",
        "state": state,
        "kind": "choice",
        "instructions": instr,
        "criteria": POP909_CRITERIA,
        "gold": LABELS[target_key],
    }


ROOMS_POOL = [
    ("entryway", ["foyer", "front hall"]),
    ("kitchenette", ["galley"]),
    ("butler_pantry", ["pantry"]),
    ("parlor", ["sitting room", "front room"]),
    ("breakfast_room", ["morning nook"]),
    ("den", ["media room", "tv lounge"]),
    ("home_office", ["study", "workspace"]),
    ("primary_suite", ["main bedroom"]),
    ("guest_suite", ["spare bedroom"]),
    ("utility_room", ["laundry bay"]),
    ("workshop", ["garage bay"]),
    ("solarium", ["sun parlor"]),
    ("loft", ["upper landing"]),
    ("mudroom", ["side entry"]),
]

DEVICE_TEMPLATES = [
    ("light", "Overhead Light", (6, 18), True),
    ("light", "Reading Lamp", (5, 14), True),
    ("light", "Sconce", (4, 12), True),
    ("light", "Ceiling Fixture", (10, 24), True),
    ("appliance", "Coffee Maker", (900, 1450), False),
    ("appliance", "Kettle", (1100, 1500), False),
    ("appliance", "Floor Fan", (35, 85), False),
    ("appliance", "Air Purifier", (25, 65), False),
    ("appliance", "Space Heater", (1200, 1800), False),
    ("appliance", "Humidifier", (30, 70), False),
    ("media", "Soundbar", (20, 60), False),
    ("climate", "Mini Split", (450, 1100), False),
]


def _make_home_scenario(sc_idx: int, rng: random.Random) -> list[dict[str, Any]]:
    chosen_rooms = rng.sample(ROOMS_POOL, k=rng.randint(3, 5))
    rooms = [r for r, _ in chosen_rooms]
    room_aliases: dict[str, list[str]] = {}
    for i, (r, als) in enumerate(chosen_rooms):
        if als and rng.random() < 0.7:
            room_aliases[rng.choice(als)] = [r]
    if len(rooms) >= 2 and rng.random() < 0.55:
        pair = rng.sample(rooms, 2)
        alias_name = rng.choice(["upstairs", "downstairs", "main wing", "back wing", "common area"])
        if alias_name not in room_aliases:
            room_aliases[alias_name] = pair

    devices: list[dict[str, Any]] = []
    used_ids: set[str] = set()
    for r in rooms:
        for _ in range(rng.randint(1, 3)):
            kind, dname, w_rng, has_bright = rng.choice(DEVICE_TEMPLATES)
            suffix = "light" if kind == "light" else ("plug" if kind == "appliance" and rng.random() < 0.5 else kind)
            did = f"{r}_{suffix}"
            if did in used_ids:
                did = f"{r}_{suffix}_{len(used_ids)}"
            used_ids.add(did)
            dev: dict[str, Any] = {
                "available": rng.random() > 0.14,
                "id": did,
                "kind": kind,
                "name": f"{r.replace('_', ' ').title()} {dname}",
                "power": rng.choice([True, False]),
                "room": r,
                "watts": rng.randint(w_rng[0], w_rng[1]),
            }
            if has_bright:
                dev["brightness"] = rng.choice([0, 15, 25, 40, 60, 75, 90, 100])
                if not dev["power"]:
                    dev["brightness"] = rng.choice([0, 20, 50, 80])
            devices.append(dev)

    ctx_dev = rng.choice(devices)
    action_type = rng.choice(["turn_on", "turn_off", "dim_light", "brighten_light", "all_lights_off", "room_off", "alias_on"])

    # Determine target scope and action
    scope_room = rng.choice(rooms)
    target_ids: list[str] = []
    if action_type == "turn_on":
        d = rng.choice(devices)
        target_ids = [d["id"]]
        req = rng.choice([
            f"Turn on {d['name']}.",
            f"Switch {d['id']} on please.",
            f"Power on the {d['kind']} in {d['room'].replace('_', ' ')}.",
        ])
        if "the " in req and sum(1 for x in devices if x["room"] == d["room"] and x["kind"] == d["kind"]) > 1:
            req = f"Turn on {d['name']} ({d['id']})."
    elif action_type == "turn_off":
        d = rng.choice(devices)
        target_ids = [d["id"]]
        req = f"Turn off {d['name']} ({d['id']})."
    elif action_type in ("dim_light", "brighten_light"):
        lights = [d for d in devices if d["kind"] == "light"]
        if lights:
            d = rng.choice(lights)
            target_ids = [d["id"]]
            lvl = 20 if action_type == "dim_light" else 85
            req = f"Set {d['name']} brightness to {lvl}%."
        else:
            d = rng.choice(devices)
            target_ids = [d["id"]]
            req = f"Turn on {d['name']} ({d['id']})."
            action_type = "turn_on"
    elif action_type == "all_lights_off":
        target_ids = [d["id"] for d in devices if d["kind"] == "light"]
        req = rng.choice(["Turn off every light in the house.", "Switch off all lights."])
    elif action_type == "room_off":
        target_ids = [d["id"] for d in devices if d["room"] == scope_room]
        req = f"Turn off everything in the {scope_room.replace('_', ' ')}."
    else:  # alias_on or fallback
        if room_aliases:
            al = rng.choice(list(room_aliases.keys()))
            al_rooms = set(room_aliases[al])
            target_ids = [d["id"] for d in devices if d["room"] in al_rooms and d["kind"] == "light"]
            if not target_ids:
                target_ids = [d["id"] for d in devices if d["room"] in al_rooms]
            req = f"Turn on lights in {al}."
            if not any(d["kind"] == "light" for d in devices if d["room"] in al_rooms):
                req = f"Turn on everything in {al}."
        else:
            target_ids = [d["id"] for d in devices if d["room"] == scope_room]
            req = f"Turn off everything in {scope_room.replace('_', ' ')}."
            action_type = "room_off"

    # Compute exact deterministic post-state and outcome
    post_power: dict[str, bool] = {}
    post_bright: dict[str, int] = {}
    changed: list[str] = []
    blocked_offline: list[str] = []
    watt_limit = rng.choice([2500, 3200])
    cur_watts = sum(d["watts"] for d in devices if d["available"] and d["power"])

    for d in devices:
        did = d["id"]
        p = bool(d["power"])
        b = int(d.get("brightness", 0))
        if did in target_ids:
            if not d["available"]:
                blocked_offline.append(did)
            elif action_type in ("turn_off", "all_lights_off", "room_off"):
                if p:
                    cur_watts -= d["watts"]
                    changed.append(did)
                p = False
            elif action_type in ("turn_on", "alias_on"):
                add_w = 0 if p else d["watts"]
                if cur_watts + add_w <= watt_limit:
                    if not p:
                        cur_watts += d["watts"]
                        changed.append(did)
                    p = True
                    if d["kind"] == "light" and b == 0:
                        b = 50
            elif action_type in ("dim_light", "brighten_light"):
                new_b = 20 if action_type == "dim_light" else 85
                add_w = 0 if p else d["watts"]
                if cur_watts + add_w <= watt_limit:
                    if (not p) or b != new_b:
                        changed.append(did)
                    if not p:
                        cur_watts += d["watts"]
                    p = True
                    b = new_b
        post_power[did] = p
        if "brightness" in d:
            post_bright[did] = b

    if not target_ids:
        resolution = "no_target_devices_matched"
    elif blocked_offline and not changed and len(blocked_offline) == len(target_ids):
        resolution = "blocked_unavailable"
    elif not changed and all(d["available"] for d in devices if d["id"] in target_ids) and action_type in ("turn_on", "alias_on", "dim_light", "brighten_light"):
        # Check if already in desired state vs circuit limit
        resolution = "applied" if all(post_power[i] for i in target_ids) else "blocked_watt_budget"
    else:
        resolution = "applied"

    state = {
        "device_context": ctx_dev["id"],
        "devices": devices,
        "now": f"2026-09-{(sc_idx % 28) + 1:02d}T{(sc_idx % 12) + 8:02d}:{(sc_idx * 7) % 60:02d}:00Z",
        "outside_temperature": rng.randint(5, 32),
        "request": req,
        "room_aliases": room_aliases,
        "rooms": rooms,
    }

    rows: list[dict[str, Any]] = []
    # 1. Target membership questions for up to 8 sampled devices
    sample_devs = rng.sample(devices, k=min(len(devices), 8))
    for d in sample_devs:
        ky, kn = _rand_key(rng), _rand_key(rng)
        crit = {
            ky: "yes, this device is in the justified target set",
            kn: "no, this device is not in the justified target set",
        }
        # Shuffle key order
        items_c = list(crit.items())
        rng.shuffle(items_c)
        crit = dict(items_c)
        is_tgt = d["id"] in target_ids
        rows.append(
            {
                "id": f"home:{sc_idx}:tgt:{d['id']}",
                "source": "herb150m_v2_exact:home_appliance",
                "family": "Home-Appliance",
                "language": "en",
                "state": state,
                "kind": "choice",
                "instructions": rng.choice([
                    f"Determine whether {d['id']} belongs in the target set for this smart-home request.",
                    f"Should {d['id']} be included in the target device set for this command?",
                ]),
                "criteria": crit,
                "gold": ky if is_tgt else kn,
            }
        )

    # 2. Initial state read question
    d_read = rng.choice(devices)
    ky, kn = _rand_key(rng), _rand_key(rng)
    crit = dict(rng.sample([(ky, "on (powered on)"), (kn, "off (powered off)")], 2))
    rows.append(
        {
            "id": f"home:{sc_idx}:init:{d_read['id']}",
            "source": "herb150m_v2_exact:home_appliance",
            "family": "Home-Appliance",
            "language": "en",
            "state": state,
            "kind": "choice",
            "instructions": f"Before handling the request, is {d_read['id']} powered on?",
            "criteria": crit,
            "gold": ky if d_read["power"] else kn,
        }
    )

    # 3. Post-action power state questions for up to 6 devices
    for d in rng.sample(devices, k=min(len(devices), 6)):
        ky, kn = _rand_key(rng), _rand_key(rng)
        crit = dict(rng.sample([(ky, "yes, powered on after handling the request"), (kn, "no, powered off after handling the request")], 2))
        rows.append(
            {
                "id": f"home:{sc_idx}:post:{d['id']}",
                "source": "herb150m_v2_exact:home_appliance",
                "family": "Home-Appliance",
                "language": "en",
                "state": state,
                "kind": "choice",
                "instructions": f"After processing the request '{req}', is {d['id']} powered on?",
                "criteria": crit,
                "gold": ky if post_power[d["id"]] else kn,
            }
        )

    # 4. Resolution status question
    opts_res = {
        _rand_key(rng): ("applied", "request resolved cleanly or partially applied to available targets"),
        _rand_key(rng): ("blocked_unavailable", "blocked because target devices are offline / unavailable"),
        _rand_key(rng): ("blocked_watt_budget", "blocked because powering targets would exceed circuit wattage limit"),
        _rand_key(rng): ("no_target_devices_matched", "no devices matched the requested scope"),
    }
    crit_res = {k: v[1] for k, v in opts_res.items()}
    gold_res = next(k for k, v in opts_res.items() if v[0] == resolution)
    rows.append(
        {
            "id": f"home:{sc_idx}:res",
            "source": "herb150m_v2_exact:home_appliance",
            "family": "Home-Appliance",
            "language": "en",
            "state": state,
            "kind": "choice",
            "instructions": rng.choice([
                "How should the home automation controller resolve this command?",
                "Select the resolution outcome for this smart-home request.",
            ]),
            "criteria": crit_res,
            "gold": gold_res,
        }
    )
    return rows


def main() -> int:
    ap = argparse.ArgumentParser(description="Build exact-schema POP909 + Home-Appliance training pack.")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--n-pop909", type=int, default=30000)
    ap.add_argument("--n-home", type=int, default=60000)
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    args.out.parent.mkdir(parents=True, exist_ok=True)

    rows: list[dict[str, Any]] = []
    for i in range(args.n_pop909):
        rows.append(generate_pop909_row(i, rng))

    home_rows: list[dict[str, Any]] = []
    sc_idx = 0
    while len(home_rows) < args.n_home:
        home_rows.extend(_make_home_scenario(sc_idx, rng))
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
                "pop909_rows": args.n_pop909,
                "home_rows": args.n_home,
                "home_scenarios": sc_idx,
            }
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
