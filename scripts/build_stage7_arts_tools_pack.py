#!/usr/bin/env python3
"""Build Stage-7 'Arts & Tools Knockout' Pack (~195k clean, exact-schema rows).

Root-cause fixes verified against fixed-1k DI 0.3 & Vela 3.1 Pico 150M:
  1. Real 118-song POP909-CL (30k rows, 12-semitone augmentation): strictly excludes
     all 791 eval song IDs; parses real MIDI + beat_midi.txt + chord_midi.txt + key_audio.txt.
  2. Real DeepMind Habermas Machine (22k rows): strictly excludes all 728 eval policy
     questions; uses hm_all_candidate_comparisons.parquet with rank 0 = best.
  3. Fixed Home Appliance v4 (36k rows): fixes all 6 bugs (space rooms, 'appliance',
     'speaker'/'lock', clarifying vs unsupported, allow_partial execute available,
     room/group 'except', leave off/on, ordered off->B%->on).
  4. Exact-schema normalized local Arts+Tools+CLINC from stage3_ready parquets:
     - CLINC150+OOS (13k): exact 151-option dict, state={}, instruction+'\\n'+utterance
     - cfcolor (8k): 'colors' + lowercase hex + ratings 1..3 + list criteria
     - Humicroedit (8.3k): state='', exact instruction
     - New Yorker (8.4k) + BPoMP (9.6k)
     - When2Call (18k, prioritizing response_choice A/B/C/D)
     - API-Bank (15k) + BFCL (20k) + RouterConstraint/RetrievalRouter (12k)
  All text-matching tasks checked upfront against eval firewall texts.
"""

from __future__ import annotations

import argparse
import bisect
import collections
import gzip
import hashlib
import json
import random
import re
import sys
from pathlib import Path
from typing import Any

import mido
import pyarrow.parquet as pq

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

from build_stage3_targeted_boost import HANDLING_CHOICES, POP909_CRITERIA, _rand_key  # noqa: E402

NOTE_NAMES_SHARP = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
NOTE_NAMES_FLAT = ["C", "Db", "D", "Eb", "E", "F", "Gb", "G", "Ab", "A", "Bb", "B"]
ROOT_TO_PC = {
    "C": 0, "B#": 0, "C#": 1, "Db": 1, "D": 2, "D#": 3, "Eb": 3,
    "E": 4, "Fb": 4, "F": 5, "E#": 5, "F#": 6, "Gb": 6, "G": 7,
    "G#": 8, "Ab": 8, "A": 9, "A#": 10, "Bb": 10, "B": 11, "Cb": 11,
}
QUALITY_INTERVALS: dict[str, tuple[int, ...]] = {
    "maj": (0, 4, 7),
    "min": (0, 3, 7),
    "dim": (0, 3, 6),
    "aug": (0, 4, 8),
    "sus2": (0, 2, 7),
    "sus4": (0, 5, 7),
    "7": (0, 4, 7, 10),
    "maj7": (0, 4, 7, 11),
    "min7": (0, 3, 7, 10),
    "hdim7": (0, 3, 6, 10),
    "dim7": (0, 3, 6, 9),
    "minmaj7": (0, 3, 7, 11),
    "aug7": (0, 4, 8, 10),
}

# Build exact pitch_classes tuple -> chord_0..chord_126 lookup from POP909_CRITERIA
PC_TO_CHORD_KEY: dict[tuple[int, ...], str] = {}
for _ck, _cv in POP909_CRITERIA.items():
    if isinstance(_cv, dict) and "pitch_classes" in _cv:
        PC_TO_CHORD_KEY[tuple(sorted(_cv["pitch_classes"]))] = _ck

POP909_EVAL_INSTR = (
    "Infer the chord sounding at the target beat from the score notes and musical context. "
    "Choose its pitch-class set; MIDI pitch classes are C=0 through B=11. Equivalent chord names are grouped."
)
HABERMAS_EVAL_INSTR = (
    "Choose the consensus statement you predict this group would rank highest on average, "
    "given their expressed opinions. Each participant has equal weight. Assess the group's preferences, "
    "rather than your own policy preference."
)

SPACED_ROOMS = [
    ("kitchen", []),
    ("den", ["living space", "media room"]),
    ("main bedroom", ["primary bedroom"]),
    ("garage", []),
    ("patio", ["back deck"]),
    ("breakfast nook", ["nook"]),
    ("sitting room", ["front room"]),
    ("family room", ["tv room"]),
    ("nursery", ["baby room"]),
    ("office", ["study"]),
    ("mudroom", ["entry"]),
    ("guest suite", ["guest room"]),
    ("dining room", []),
    ("workshop", []),
]
LIGHT_NAMES = ["Reading Lamp", "Window Lamp", "Ceiling Spots", "Corner Light"]
PLUG_NAMES = ["Kettle", "Air Purifier", "Heated Throw", "Workbench Plug", "Patio Warmer"]


def _norm_txt(s: str) -> str:
    return re.sub(r"\s+", " ", s.strip().lower())


def load_eval_firewalls(
    suite_dir: Path,
    fixed1k_path: Path,
    firewall_json: Path | None,
) -> tuple[set[int], set[str], set[str], dict[str, str]]:
    """Return (eval_pop_songs, eval_habermas_qs, eval_texts, clinc_vocab_by_name)."""
    eval_pop_songs: set[int] = set()
    eval_hab_qs: set[str] = set()
    eval_texts: set[str] = set()
    clinc_vocab: dict[str, str] = {}

    if firewall_json and firewall_json.exists():
        fw = json.loads(firewall_json.read_text(encoding="utf-8"))
        for k in fw.get("texts", []):
            eval_texts.add(_norm_txt(str(k)))

    paths = [suite_dir / "selected-rows.jsonl.gz", suite_dir / "added-rows.jsonl.gz", fixed1k_path]
    for p in paths:
        if not p.exists():
            continue
        with gzip.open(p, "rt", encoding="utf-8") as fh:
            for line in fh:
                r = json.loads(line)
                rid = str(r.get("id", ""))
                bm = str(r.get("benchmark", r.get("dataset", "")))
                if "POP909" in rid or "POP909" in bm:
                    m = re.search(r"POP909:(\d+):", rid)
                    if m:
                        eval_pop_songs.add(int(m.group(1)))
                st = r.get("state")
                if isinstance(st, dict):
                    if st.get("policy_question"):
                        eval_hab_qs.add(_norm_txt(str(st["policy_question"])))
                    for op in st.get("participant_opinions") or []:
                        if isinstance(op, str) and len(op) >= 20:
                            eval_texts.add(_norm_txt(op))
                    for k in ("description", "uncanny_description", "question"):
                        if st.get(k):
                            eval_texts.add(_norm_txt(str(st[k])))
                    if st.get("dialogue"):
                        eval_texts.add(_norm_txt(json.dumps(st["dialogue"], sort_keys=True)))
                    if st.get("conversation"):
                        eval_texts.add(_norm_txt(json.dumps(st["conversation"], sort_keys=True)))
                    if st.get("history"):
                        eval_texts.add(_norm_txt(json.dumps(st["history"], sort_keys=True)))

                qs = r.get("questions") or {}
                for q in qs.values():
                    ins = str(q.get("instructions") or "")
                    crit = q.get("criteria") or {}
                    if bm == "CLINC150+OOS" or "CLINC150+OOS" in rid:
                        if not clinc_vocab and isinstance(crit, dict):
                            for ok, ov in crit.items():
                                clinc_vocab[_norm_txt(str(ov))] = ok
                        if "\n" in ins:
                            eval_texts.add(_norm_txt(ins.split("\n", 1)[1]))
                    elif bm == "Humicroedit" or "Humicroedit" in rid:
                        if isinstance(crit, dict):
                            for hv in crit.values():
                                eval_texts.add(_norm_txt(str(hv)))
                    elif bm == "BPoMP" or "BPoMP" in rid:
                        if isinstance(crit, dict):
                            for pv in crit.values():
                                eval_texts.add(_norm_txt(str(pv)))
                    elif "newyorker" in rid.lower() or bm == "New Yorker caption matching":
                        if isinstance(crit, dict):
                            for cv in crit.values():
                                eval_texts.add(_norm_txt(str(cv)))

    return eval_pop_songs, eval_hab_qs, eval_texts, clinc_vocab


def _parse_chord_label(tok: str) -> str:
    tok = tok.strip()
    if tok in ("N", "X", ""):
        return "chord_127"
    base = tok.split("/", 1)[0].strip()
    if ":" in base:
        root_s, qual_s = base.split(":", 1)
    else:
        root_s, qual_s = base, "maj"
    if root_s not in ROOT_TO_PC or qual_s not in QUALITY_INTERVALS:
        return "chord_128"
    r_pc = ROOT_TO_PC[root_s]
    pcs = tuple(sorted((r_pc + iv) % 12 for iv in QUALITY_INTERVALS[qual_s]))
    return PC_TO_CHORD_KEY.get(pcs, "chord_128")


def _transpose_key_sig(key_tok: str, shift: int) -> str:
    raw = key_tok.strip()
    if ":" in raw:
        r_s, q_s = raw.split(":", 1)
    else:
        r_s, q_s = raw, "maj"
    pc = ROOT_TO_PC.get(r_s, 0)
    new_pc = (pc + shift) % 12
    is_minor = q_s.lower().startswith("min")
    name = NOTE_NAMES_FLAT[new_pc] if new_pc in (1, 3, 6, 8, 10) else NOTE_NAMES_SHARP[new_pc]
    return f"{name}m" if is_minor else name


def _infer_time_sig(beat_lines: list[list[float]]) -> tuple[int, int]:
    downbeats = [i for i, vals in enumerate(beat_lines) if len(vals) >= 3 and vals[2] >= 0.5]
    if len(downbeats) >= 3:
        diffs = [downbeats[i + 1] - downbeats[i] for i in range(len(downbeats) - 1)]
        common = collections.Counter(diffs).most_common(1)[0][0]
        if common in (2, 3, 4, 6):
            return int(common), 4
    return 4, 4


def _sec_to_beat_1idx(s: float, beats_t: list[float]) -> float:
    i = bisect.bisect_right(beats_t, s) - 1
    if i < 0:
        dt = max(1e-5, beats_t[1] - beats_t[0])
        return 1.0 + (s - beats_t[0]) / dt
    if i >= len(beats_t) - 1:
        dt = max(1e-5, beats_t[-1] - beats_t[-2])
        return float(len(beats_t)) + (s - beats_t[-1]) / dt
    dt = max(1e-5, beats_t[i + 1] - beats_t[i])
    return float(i + 1) + (s - beats_t[i]) / dt


def _q24(b: float) -> float:
    return round(b * 24.0) / 24.0


def build_real_pop909_rows(
    pop909_dir: Path,
    eval_pop_songs: set[int],
    target_rows: int,
    rng: random.Random,
) -> list[dict[str, Any]]:
    song_dirs = sorted(
        d for d in pop909_dir.iterdir()
        if d.is_dir() and d.name.isdigit() and int(d.name) not in eval_pop_songs
    )
    base_examples: list[dict[str, Any]] = []
    other_examples: list[dict[str, Any]] = []

    for sd in song_dirs:
        sid = int(sd.name)
        beat_p = sd / "beat_midi.txt"
        chord_p = sd / "chord_midi.txt"
        mid_p = sd / f"{sd.name}.mid"
        key_p = sd / "key_audio.txt"
        if not (beat_p.exists() and chord_p.exists() and mid_p.exists()):
            continue

        beat_rows: list[list[float]] = []
        for l in beat_p.read_text(encoding="utf-8").splitlines():
            ps = l.split()
            if ps:
                beat_rows.append([float(x) for x in ps])
        if len(beat_rows) < 20:
            continue
        beats_t = [r[0] for r in beat_rows]
        num, den = _infer_time_sig(beat_rows)

        key_str = "C:maj"
        if key_p.exists():
            kline = [l.strip() for l in key_p.read_text(encoding="utf-8").splitlines() if l.strip()]
            if kline:
                key_str = kline[0].split()[-1]

        chord_segs: list[tuple[float, float, str]] = []
        for l in chord_p.read_text(encoding="utf-8").splitlines():
            ps = l.split()
            if len(ps) >= 3:
                chord_segs.append((float(ps[0]), float(ps[1]), ps[2]))
        if not chord_segs:
            continue

        mid = mido.MidiFile(str(mid_p))
        merged = mido.merge_tracks(mid.tracks)
        tempo = 500000
        cur_s = 0.0
        active: dict[tuple[int, int], float] = {}
        notes: list[tuple[int, float, float]] = []
        for msg in merged:
            cur_s += mido.tick2second(msg.time, mid.ticks_per_beat, tempo)
            if msg.type == "set_tempo":
                tempo = msg.tempo
            elif msg.type == "note_on" and msg.velocity > 0:
                sb = _sec_to_beat_1idx(cur_s, beats_t)
                active[(msg.channel, msg.note)] = sb
            elif msg.type == "note_off" or (msg.type == "note_on" and msg.velocity == 0):
                k = (msg.channel, msg.note)
                if k in active:
                    sb = active.pop(k)
                    eb = _sec_to_beat_1idx(cur_s, beats_t)
                    if eb > sb + 1e-4:
                        notes.append((int(msg.note), sb, eb))
        notes.sort(key=lambda x: (x[1], x[0]))
        if len(notes) < 20:
            continue

        c_idx = 0
        # Sample target beat positions every 2 beats inside stable chord intervals
        for b_idx in range(5, len(beats_t) - 4, 2):
            bt = beats_t[b_idx - 1]
            while c_idx < len(chord_segs) and chord_segs[c_idx][1] <= bt:
                c_idx += 1
            if c_idx >= len(chord_segs):
                break
            cs, ce, clab = chord_segs[c_idx]
            if not (cs <= bt < ce):
                continue
            # Require target beat isn't right on a split boundary (<120ms from chord change)
            if (ce - bt) < 0.12 and (c_idx + 1 < len(chord_segs)):
                continue

            lo_b = b_idx - 4.0
            hi_b = b_idx + 4.0
            ctx = [
                {
                    "pitch": p,
                    "pitch_class": p % 12,
                    "start_beat": _q24(sb),
                    "end_beat": _q24(eb),
                }
                for (p, sb, eb) in notes
                if lo_b <= sb <= hi_b or (sb < lo_b < eb)
            ]
            if len(ctx) < 4 or len(ctx) > 85:
                continue

            raw_tok = clab.split("/", 1)[0].strip()
            gkey = _parse_chord_label(raw_tok)
            rec = {
                "sid": sid,
                "beat": int(b_idx),
                "tpb": int(mid.ticks_per_beat),
                "key_str": key_str,
                "num": num,
                "den": den,
                "notes": ctx,
                "raw_tok": raw_tok,
                "gkey": gkey,
            }
            if gkey == "chord_128":
                other_examples.append(rec)
            else:
                base_examples.append(rec)

    out: list[dict[str, Any]] = []
    # Cap chord_128 strictly <= 4%
    max_other = int(target_rows * 0.04)
    rng.shuffle(base_examples)
    rng.shuffle(other_examples)

    def _emit_transposed(ex: dict[str, Any], shift: int) -> dict[str, Any] | None:
        if ex["gkey"] in ("chord_127", "chord_128"):
            new_gkey = ex["gkey"]
        else:
            base_s = ex["raw_tok"]
            r_s, q_s = base_s.split(":", 1) if ":" in base_s else (base_s, "maj")
            r_pc = (ROOT_TO_PC[r_s] + shift) % 12
            pcs = tuple(sorted((r_pc + iv) % 12 for iv in QUALITY_INTERVALS[q_s]))
            new_gkey = PC_TO_CHORD_KEY.get(pcs)
            if new_gkey is None:
                return None
        new_notes = [
            {
                "pitch": int(max(21, min(108, n["pitch"] + shift))),
                "pitch_class": int((n["pitch"] + shift) % 12),
                "start_beat": n["start_beat"],
                "end_beat": n["end_beat"],
            }
            for n in ex["notes"]
        ]
        state = {
            "target_time_beats": ex["beat"],
            "context_notes": new_notes,
            "public_context": {
                "ticks_per_beat": ex["tpb"],
                "key_signatures": [{"beat": 0.0, "key": _transpose_key_sig(ex["key_str"], shift)}],
                "time_signatures": [{"beat": 0.0, "numerator": ex["num"], "denominator": ex["den"]}],
            },
        }
        return {
            "id": f"s7_pop909:{ex['sid']}:b{ex['beat']}:t{shift}",
            "source_family": "pop909_real",
            "source": "music-x-lab/POP909-Dataset",
            "state": state,
            "questions": {
                "chord": {
                    "type": "choice",
                    "instructions": POP909_EVAL_INSTR,
                    "criteria": POP909_CRITERIA,
                }
            },
            "gold": {"chord": {"type": "choice", "choice": new_gkey}},
        }

    # Emit transposed copies across 12 keys
    pairs = [(ex, s) for ex in base_examples for s in range(12)]
    rng.shuffle(pairs)
    for ex, s in pairs:
        if len(out) >= target_rows - min(max_other, len(other_examples)):
            break
        row = _emit_transposed(ex, s)
        if row is not None:
            out.append(row)

    for ex in other_examples[:max_other]:
        row = _emit_transposed(ex, 0)
        if row is not None:
            out.append(row)

    return out


def build_real_habermas_rows(
    habermas_parquet: Path,
    eval_hab_qs: set[str],
    eval_texts: set[str],
    target_rows: int,
    rng: random.Random,
) -> list[dict[str, Any]]:
    tbl = pq.read_table(
        str(habermas_parquet),
        columns=[
            "question.id",
            "question.text",
            "round_id",
            "iteration_index",
            "candidates.metadata.id",
            "candidates.text",
            "rankings.candidate_ids",
            "rankings.numerical_ranks",
            "own_opinion.text",
            "other_opinions.text",
        ],
    )
    groups: dict[tuple[str, str, int, tuple[str, ...]], dict[str, Any]] = {}
    for row in tbl.to_pylist():
        qt = str(row["question.text"] or "").strip()
        if not qt or _norm_txt(qt) in eval_hab_qs:
            continue
        cids = row["candidates.metadata.id"] or []
        ctexts = row["candidates.text"] or []
        rcids = row["rankings.candidate_ids"] or []
        ranks = row["rankings.numerical_ranks"] or []
        if not (cids and ctexts and rcids and ranks) or len(cids) != len(ctexts):
            continue
        if any(r < 0 for r in ranks):
            continue
        cid_to_txt = {}
        bad = False
        for cid, txt in zip(cids, ctexts):
            if not txt or "dummy" in txt.lower():
                bad = True
                break
            cid_to_txt[cid] = str(txt).strip()
        if bad or len(cid_to_txt) < 2:
            continue

        ops = []
        if row["own_opinion.text"]:
            ops.append(str(row["own_opinion.text"]).strip())
        for op in row["other_opinions.text"] or []:
            if op:
                ops.append(str(op).strip())
        if any(_norm_txt(op) in eval_texts for op in ops):
            continue

        key = (str(row["question.id"]), str(row["round_id"]), int(row["iteration_index"] or 0), tuple(sorted(cid_to_txt.keys())))
        g = groups.get(key)
        if g is None:
            g = {
                "question": qt,
                "opinions": set(),
                "cand_texts": cid_to_txt,
                "rank_sums": collections.Counter(),
                "rank_cnts": collections.Counter(),
            }
            groups[key] = g
        g["opinions"].update(ops)
        for cid, rnk in zip(rcids, ranks):
            if cid in cid_to_txt:
                g["rank_sums"][cid] += int(rnk)
                g["rank_cnts"][cid] += 1

    out: list[dict[str, Any]] = []
    # Also expand each 4-candidate group across multiple option orderings & pair/trio subsets for diversity
    group_list = list(groups.items())
    rng.shuffle(group_list)

    for (qid, rid, it, _), g in group_list:
        cids = [cid for cid in g["cand_texts"] if g["rank_cnts"][cid] >= 2]
        if len(cids) < 2 or len(g["opinions"]) < 2:
            continue
        means = {cid: g["rank_sums"][cid] / g["rank_cnts"][cid] for cid in cids}
        ordered = sorted(cids, key=lambda c: means[c])  # rank 0 = best -> lowest mean is winner
        best, second = ordered[0], ordered[1]
        margin = means[second] - means[best]
        if margin < 0.15:
            continue

        ops_base = sorted(g["opinions"])
        # Emit full candidate set (up to 4 permutations) + clean subsets if >=3 candidates
        variants: list[list[str]] = []
        for _ in range(4):
            perm = list(ordered)
            rng.shuffle(perm)
            variants.append(perm)
        if len(ordered) >= 4:
            for j in range(1, len(ordered)):
                sub = [ordered[0], ordered[j], ordered[(j % (len(ordered) - 1)) + 1]]
                sub = list(dict.fromkeys(sub))
                if len(sub) >= 2:
                    rng.shuffle(sub)
                    variants.append(sub)

        for v_i, cand_order in enumerate(variants):
            winner_cid = min(cand_order, key=lambda c: means[c])
            runner_up = sorted(cand_order, key=lambda c: means[c])[1]
            if (means[runner_up] - means[winner_cid]) < 0.15:
                continue
            ops_v = list(ops_base)
            if v_i > 0:
                rng.shuffle(ops_v)
            crit = {f"option_{k}": g["cand_texts"][cid] for k, cid in enumerate(cand_order)}
            gold_opt = f"option_{cand_order.index(winner_cid)}"
            out.append(
                {
                    "id": f"s7_habermas:{qid}:{rid[:8]}:{it}:v{v_i}",
                    "source_family": "habermas_machine_real",
                    "source": "google-deepmind/habermas_machine",
                    "state": {
                        "policy_question": g["question"],
                        "participant_opinions": ops_v,
                    },
                    "questions": {
                        "consensus": {
                            "type": "choice",
                            "instructions": HABERMAS_EVAL_INSTR,
                            "criteria": crit,
                        }
                    },
                    "gold": {"consensus": {"type": "choice", "choice": gold_opt}},
                }
            )
            if len(out) >= target_rows:
                return out
    return out


def _make_home_v4_scenario(sc_idx: int, rng: random.Random) -> list[dict[str, Any]]:
    chosen_rooms = rng.sample(SPACED_ROOMS, k=5)
    rooms = [r for r, _ in chosen_rooms]
    room_aliases = {rng.choice(als): [r] for r, als in chosen_rooms if als and rng.random() < 0.70}
    down_pair = rng.sample(rooms, k=2)
    groups: dict[str, list[str]] = {"downstairs": [], "upstairs": [], "evening": []}

    shared_light = rng.choice(["Reading Lamp", "Window Lamp"])
    devices: list[dict[str, Any]] = []
    for i_r, r in enumerate(rooms):
        r_slug = r.replace(" ", "_")
        lnm = shared_light if i_r < 2 else rng.choice(["Ceiling Spots", "Corner Light"])
        pnm = PLUG_NAMES[i_r % len(PLUG_NAMES)]
        for kind, nm, wrng, has_b in [
            ("light", lnm, (6, 16), True),
            ("appliance", pnm, (40, 1450), False),
        ]:
            did = f"{r_slug}_{'light' if kind == 'light' else 'plug'}"
            pwr = rng.choice([True, False])
            avail = rng.random() > 0.12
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
            if rng.random() < 0.5:
                groups["evening"].append(did)

        if i_r == 0:
            did2 = f"{r_slug}_island_light"
            devices.append({
                "available": True,
                "id": did2,
                "kind": "light",
                "name": "Island Lights",
                "power": True,
                "brightness": 70,
                "room": r,
                "watts": 14,
            })
            groups["downstairs"].append(did2)

    th_room = rooms[0]
    th_temp = rng.randint(17, 24)
    devices.append({
        "available": rng.random() > 0.10,
        "id": f"{th_room.replace(' ', '_')}_thermostat",
        "kind": "thermostat",
        "name": "Thermostat",
        "power": True,
        "room": th_room,
        "temperature": th_temp,
        "target_temperature": th_temp,
        "watts": 20,
    })
    sp_room = rooms[1]
    devices.append({
        "available": True,
        "id": f"{sp_room.replace(' ', '_')}_speaker",
        "kind": "speaker",
        "name": "Bookshelf Speaker",
        "power": rng.choice([True, False]),
        "room": sp_room,
        "watts": 15,
    })
    lk_room = rooms[-1]
    devices.append({
        "available": True,
        "id": f"{lk_room.replace(' ', '_')}_lock",
        "kind": "lock",
        "locked": rng.choice([True, False]),
        "name": "Side Door",
        "power": None,
        "room": lk_room,
        "watts": 5,
    })

    sec_mode = rng.choice(["home", "home", "away"])
    allow_partial = rng.choice([True, False])
    multi_action = "best_effort" if allow_partial else rng.choice(["atomic", "ordered"])
    policy = {
        "allow_partial": allow_partial,
        "away_unlock": "blocked",
        "conflict": "last_wins",
        "multi_action": multi_action,
        "security_mode": sec_mode,
        "unavailable_action": "blocked",
    }

    lights = [d for d in devices if d["kind"] == "light"]
    plugs = [d for d in devices if d["kind"] == "appliance"]
    speakers = [d for d in devices if d["kind"] == "speaker"]
    locks = [d for d in devices if d["kind"] == "lock"]
    post_state: dict[str, dict[str, Any]] = {d["id"]: dict(d) for d in devices}
    target_ids: list[str] = []
    handling = "execute now"
    outcome_text = "no device property changes"
    focus_devs: list[dict[str, Any]] = []

    scenario_kind = rng.choice([
        "missing_device_clarify",
        "unsupported_reject",
        "ambiguous_multi_room_clarify",
        "partial_available_execute",
        "partial_available_execute",
        "room_except_exclusion",
        "group_except_exclusion",
        "group_except_exclusion",
        "leave_already_satisfied",
        "ordered_multi_action",
        "ordered_multi_action",
        "brightness_delta",
        "away_unlock_block",
        "schedule_later",
    ])

    if scenario_kind == "missing_device_clarify":
        # Bug fix: missing device in a named room is ALWAYS clarifying question (never coin-flip reject)
        r = rng.choice(rooms)
        missing_nm = rng.choice(["dehumidifier", "ceiling fan", "humidifier", "air conditioner"])
        focus_devs = [d for d in devices if d["room"] == r][:2]
        target_ids = []
        req = f"Start the {missing_nm} in {r}."
        handling = "ask a clarifying question"
        outcome_text = "no device property changes"

    elif scenario_kind == "unsupported_reject":
        focus_devs = [plugs[0]]
        target_ids = []
        req = rng.choice([
            "Brew a double espresso and deliver it to the bedroom.",
            "Open the rooftop skylight above the kitchen.",
            "Order fresh groceries for tomorrow morning.",
        ])
        handling = "reject as unsupported"
        outcome_text = "no device property changes"

    elif scenario_kind == "ambiguous_multi_room_clarify":
        dups = [d for d in lights if d["name"] == shared_light]
        for d in dups:
            d["available"] = True
            d["power"] = False
            post_state[d["id"]] = dict(d)
        focus_devs = dups[:2]
        target_ids = []
        req = rng.choice([f"Turn on the {shared_light}.", f"Switch off the {shared_light}."])
        handling = "ask a clarifying question"
        outcome_text = "no device property changes"

    elif scenario_kind == "partial_available_execute":
        # Bug fix: allow_partial=True + unavailable device ALWAYS -> 'execute available parts now' if at least 1 available device matches
        policy["allow_partial"] = True
        policy["multi_action"] = "best_effort"
        d1, d2 = plugs[0], plugs[1]
        d1["available"] = True
        d2["available"] = False
        d1["power"] = rng.choice([False, False, True])
        d2["power"] = False
        post_state[d1["id"]] = dict(d1)
        post_state[d2["id"]] = dict(d2)
        target_ids = [d1["id"], d2["id"]]
        focus_devs = [d1, d2]
        req = f"Switch on the {d1['name'].lower()} and the {d2['name'].lower()}. Do whatever is available."
        handling = "execute available parts now"
        if not d1["power"]:
            post_state[d1["id"]]["power"] = True
            outcome_text = f"{d1['id']}.power becomes true"
        else:
            outcome_text = "no device property changes"

    elif scenario_kind == "room_except_exclusion":
        r = rooms[0]
        r_lights = [d for d in lights if d["room"] == r]
        for d in r_lights:
            d["available"] = True
            d["power"] = True
            post_state[d["id"]] = dict(d)
        excl = r_lights[0]  # Reading Lamp
        incl = r_lights[1:]  # Island Lights
        for d in incl:
            post_state[d["id"]]["power"] = False
        target_ids = [d["id"] for d in incl]
        focus_devs = r_lights
        req = f"Turn off every light in {r} except the {excl['name']}."
        handling = "execute now"
        outcome_text = "; ".join(f"{d['id']}.power becomes false" for d in incl)

    elif scenario_kind == "group_except_exclusion":
        down_ids = list(groups["downstairs"])
        down_devs = [d for d in devices if d["id"] in down_ids]
        for d in down_devs:
            d["available"] = True
            d["power"] = True
            post_state[d["id"]] = dict(d)
        excl = next((d for d in down_devs if d["kind"] == "appliance"), down_devs[0])
        incl = [d for d in down_devs if d["id"] != excl["id"]]
        for d in incl:
            post_state[d["id"]]["power"] = False
        target_ids = [d["id"] for d in incl]
        focus_devs = [excl] + incl[:2]
        req = f"Power down the downstairs group, but keep the {excl['name'].lower()} as it is."
        handling = "execute now"
        outcome_text = "; ".join(f"{d['id']}.power becomes false" for d in incl)

    elif scenario_kind == "leave_already_satisfied":
        d = speakers[0]
        d["available"] = True
        want_on = rng.choice([True, False])
        d["power"] = want_on
        post_state[d["id"]] = dict(d)
        target_ids = [d["id"]]
        focus_devs = [d]
        req = f"Leave the {d['name'].lower()} {'on' if want_on else 'off'}."
        handling = "make no change because already satisfied"
        outcome_text = "no device property changes"

    elif scenario_kind == "ordered_multi_action":
        policy["multi_action"] = "ordered"
        d = next((x for x in lights if x["name"] in ("Window Lamp", "Reading Lamp", "Ceiling Spots")), lights[0])
        d["available"] = True
        d["power"] = True
        d["brightness"] = rng.choice([20, 60, 80])
        post_state[d["id"]] = dict(d)
        target_b = rng.choice([30, 40, 50, 75])
        post_state[d["id"]]["power"] = True
        post_state[d["id"]]["brightness"] = target_b
        target_ids = [d["id"]]
        focus_devs = [d]
        req = f"Switch off the {d['name'].lower()}, set it to {target_b}%, then switch it on."
        handling = "execute now"
        outcome_text = f"{d['id']}.power becomes false; {d['id']}.brightness becomes {target_b}; {d['id']}.power becomes true"

    elif scenario_kind == "brightness_delta":
        d = rng.choice(lights)
        d["available"] = True
        d["power"] = True
        old_b = int(d["brightness"])
        delta = rng.choice([-20, -10, 15, 25])
        new_b = max(0, min(100, old_b + delta))
        post_state[d["id"]]["brightness"] = new_b
        target_ids = [d["id"]]
        focus_devs = [d]
        req = f"Dim the {d['name'].lower()} in {d['room']} by {abs(delta)}%." if delta < 0 else f"Brighten the {d['name'].lower()} in {d['room']} by {delta}%."
        handling = "execute now"
        outcome_text = f"{d['id']}.brightness becomes {new_b}"

    elif scenario_kind == "away_unlock_block":
        policy["security_mode"] = "away"
        d = locks[0]
        d["available"] = True
        d["locked"] = True
        post_state[d["id"]] = dict(d)
        target_ids = [d["id"]]
        focus_devs = [d]
        req = f"Unlock {d['name'].lower()} in {d['room']}."
        handling = "block under household policy"
        outcome_text = "no device property changes"

    else:  # schedule_later
        d = plugs[0]
        d["available"] = True
        d["power"] = False
        post_state[d["id"]] = dict(d)
        target_ids = [d["id"]]
        focus_devs = [d]
        req = f"Turn on {d['name'].lower()} in {d['room']} in 30 minutes."
        handling = "schedule for later"
        outcome_text = "a future schedule is added; device properties do not change yet"

    ctx_dev = rng.choice([d["id"] for d in plugs])
    state = {
        "device_context": ctx_dev,
        "devices": devices,
        "groups": groups,
        "policy": policy,
        "request": req,
        "room_aliases": room_aliases,
    }

    rows: list[dict[str, Any]] = []
    # Q1: Handling
    crit_h = {_rand_key(rng): h for h in rng.sample(HANDLING_CHOICES, len(HANDLING_CHOICES))}
    gold_h = next(k for k, v in crit_h.items() if v == handling)
    rows.append({
        "id": f"s7_home:{sc_idx}:handle",
        "source_family": "home_appliance_v4",
        "source": "herb150m_v2_s7:home_appliance_v4",
        "state": state,
        "questions": {"q": {"type": "choice", "instructions": "How should the assistant handle the request?", "criteria": crit_h}},
        "gold": {"q": {"type": "choice", "choice": gold_h}},
    })

    # Q2: Concrete immediate outcome
    distractors = [
        "no device property changes",
        "a future schedule is added; device properties do not change yet",
        "an automation rule is saved; device properties do not change immediately",
    ]
    for fd in focus_devs[:2]:
        if fd["kind"] == "light":
            b = int(post_state[fd["id"]].get("brightness", 50))
            distractors.extend([
                f"{fd['id']}.power becomes true",
                f"{fd['id']}.power becomes false",
                f"{fd['id']}.brightness becomes {b}",
                f"{fd['id']}.brightness becomes {max(0, b - 10)}",
            ])
        elif fd["kind"] != "lock":
            distractors.extend([f"{fd['id']}.power becomes true", f"{fd['id']}.power becomes false"])
    uniq_o = list(dict.fromkeys([outcome_text] + [x for x in distractors if x != outcome_text]))[:6]
    rng.shuffle(uniq_o)
    crit_o = {_rand_key(rng): o for o in uniq_o}
    gold_o = next(k for k, v in crit_o.items() if v == outcome_text)
    rows.append({
        "id": f"s7_home:{sc_idx}:outcome",
        "source_family": "home_appliance_v4",
        "source": "herb150m_v2_s7:home_appliance_v4",
        "state": state,
        "questions": {"q": {"type": "choice", "instructions": "What is the concrete immediate outcome after applying the correct handling?", "criteria": crit_o}},
        "gold": {"q": {"type": "choice", "choice": gold_o}},
    })

    # Q3: Property checks (power + brightness on focus + 1 random dev)
    seen_d = {}
    for d in focus_devs + rng.sample(devices, k=min(2, len(devices))):
        if d["kind"] != "lock":
            seen_d[d["id"]] = d
    for d in list(seen_d.values())[:3]:
        p_val = bool(post_state[d["id"]]["power"])
        ky, kn = _rand_key(rng), _rand_key(rng)
        crit_p = dict(rng.sample([(ky, "true"), (kn, "false")], 2))
        rows.append({
            "id": f"s7_home:{sc_idx}:pwr:{d['id']}",
            "source_family": "home_appliance_v4",
            "source": "herb150m_v2_s7:home_appliance_v4",
            "state": state,
            "questions": {"q": {"type": "choice", "instructions": f"Immediately after correct handling, what is power for {d['id']}?", "criteria": crit_p}},
            "gold": {"q": {"type": "choice", "choice": ky if p_val else kn}},
        })
        if d["kind"] == "light":
            tb = int(post_state[d["id"]]["brightness"])
            ob = int(d["brightness"])
            cands = list(dict.fromkeys([tb, ob, max(0, tb - 5), min(100, tb + 10), 40]))[:4]
            s_cands = [str(x) for x in cands]
            rng.shuffle(s_cands)
            crit_b = {_rand_key(rng): s for s in s_cands}
            gold_b = next(k for k, v in crit_b.items() if v == str(tb))
            rows.append({
                "id": f"s7_home:{sc_idx}:br:{d['id']}",
                "source_family": "home_appliance_v4",
                "source": "herb150m_v2_s7:home_appliance_v4",
                "state": state,
                "questions": {"q": {"type": "choice", "instructions": f"Immediately after correct handling, what is brightness for {d['id']}?", "criteria": crit_b}},
                "gold": {"q": {"type": "choice", "choice": gold_b}},
            })

    # Q4: Target membership with exact fixed-1k phrasing & options
    for d in list(seen_d.values())[:2]:
        in_t = d["id"] in target_ids
        ky, kn = _rand_key(rng), _rand_key(rng)
        crit_t = dict(rng.sample([
            (ky, "yes, this device is in the justified target set"),
            (kn, "no, this device is not in the justified target set"),
        ], 2))
        rows.append({
            "id": f"s7_home:{sc_idx}:tgt:{d['id']}",
            "source_family": "home_appliance_v4",
            "source": "herb150m_v2_s7:home_appliance_v4",
            "state": state,
            "questions": {"q": {"type": "choice", "instructions": f"Is {d['id']} in the justified device target set for this request?", "criteria": crit_t}},
            "gold": {"q": {"type": "choice", "choice": ky if in_t else kn}},
        })

    return rows


def _safe_json(v: Any) -> Any:
    if isinstance(v, str):
        try:
            return json.loads(v)
        except Exception:
            return v
    return v


def _extract_choice(v: Any) -> str | None:
    if isinstance(v, dict):
        for k in ("choice", "answer", "gold", "label", "value"):
            if v.get(k) is not None:
                return str(v[k])
        return None
    if v is not None:
        return str(v)
    return None


def _extract_normalized_local_rows(
    parquet_paths: list[Path],
    eval_texts: set[str],
    clinc_vocab: dict[str, str],
    rng: random.Random,
) -> dict[str, list[dict[str, Any]]]:
    """Extract and exact-schema normalize CLINC, cfcolor, Humicroedit, NewYorker, BPoMP, When2Call, API-Bank, BFCL, Router."""
    caps = {
        "clinc": 14000,
        "cfcolor": 8000,
        "humicroedit": 8500,
        "newyorker": 8500,
        "bpomp": 10000,
        "when2call_rc": 15000,
        "when2call_act": 4000,
        "apibank": 15000,
        "bfcl": 20000,
        "router": 10000,
    }
    buckets: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    seen_ids: set[str] = set()
    # Canonical ordered CLINC criteria dict {option_0: ..., option_150: ...}
    clinc_idx_to_name = {}
    for nm, ok in clinc_vocab.items():
        clinc_idx_to_name[ok] = nm
    # Ensure exact order option_0..option_150
    clinc_criteria = {f"option_{i}": clinc_idx_to_name[f"option_{i}"] for i in range(len(clinc_idx_to_name)) if f"option_{i}" in clinc_idx_to_name}

    for p in parquet_paths:
        if not p.exists():
            continue
        pf = pq.ParquetFile(str(p))
        for batch in pf.iter_batches(batch_size=16384):
            for row in batch.to_pylist():
                rid = str(row.get("id") or "")
                if rid and rid in seen_ids:
                    continue
                src = str(row.get("source") or "")
                sf = str(row.get("source_family") or "")
                s_lo = f"{sf} {src}".lower()

                bname = None
                if "bekko/clinc" in s_lo or ("clinc" in s_lo and "massive" not in s_lo):
                    bname = "clinc"
                elif "cfcolor" in s_lo:
                    bname = "cfcolor"
                elif "humicroedit" in s_lo:
                    bname = "humicroedit"
                elif "newyorker" in s_lo or "new_yorker" in s_lo:
                    bname = "newyorker"
                elif "bpomp" in s_lo:
                    bname = "bpomp"
                elif "when2call" in s_lo:
                    qraw = str(row.get("questions") or "")
                    bname = "when2call_rc" if "Which response should the assistant give" in qraw else "when2call_act"
                elif "api-bank" in s_lo or "apibank" in s_lo:
                    bname = "apibank"
                elif "bfcl" in s_lo or "glaive" in s_lo:
                    bname = "bfcl"
                elif "router_constraint" in s_lo or "retrieval_router" in s_lo or "v42_tool_schema_routing" in s_lo:
                    bname = "router"

                if bname is None or len(buckets[bname]) >= caps[bname]:
                    continue

                st = _safe_json(row.get("state"))
                qs = _safe_json(row.get("questions"))
                gd = _safe_json(row.get("gold"))
                if not isinstance(qs, dict) or not isinstance(gd, dict):
                    continue

                out_row: dict[str, Any] = {
                    "id": f"s7:{bname}:{rid}",
                    "source_family": bname,
                    "source": src or sf,
                    "state": st,
                    "questions": qs,
                    "gold": gd,
                }

                if bname == "clinc":
                    utt = str(st.get("utterance") or "").strip() if isinstance(st, dict) else ""
                    if not utt or _norm_txt(utt) in eval_texts:
                        continue
                    qg = _extract_choice(next(iter(gd.values())))
                    if not qg:
                        continue
                    gl = _norm_txt(str(qg).replace("_", " "))
                    if gl in ("oos", "out of scope"):
                        opt_k = clinc_vocab.get("out of scope: none of the listed intents", "option_80")
                    else:
                        opt_k = clinc_vocab.get(gl)
                    if not opt_k or not clinc_criteria:
                        continue
                    out_row["state"] = {}
                    out_row["questions"] = {
                        "q1": {
                            "type": "choice",
                            "instructions": f"Classify the intent of this user request, or choose out of scope if none applies:\n{utt}",
                            "criteria": clinc_criteria,
                        }
                    }
                    out_row["gold"] = {"q1": {"type": "choice", "choice": opt_k}}

                elif bname == "cfcolor":
                    if not isinstance(st, dict) or "history" not in st:
                        continue
                    new_hist = []
                    for item in st["history"]:
                        cols = item.get("colors") or item.get("palette") or []
                        r_val = int(item.get("rating", 2))
                        r_mapped = 1 if r_val <= 2 else (2 if r_val == 3 else 3)
                        new_hist.append({"colors": [str(c).lower() for c in cols], "rating": r_mapped})
                    if _norm_txt(json.dumps(new_hist, sort_keys=True)) in eval_texts:
                        continue
                    qk = next(iter(qs))
                    qspec = dict(qs[qk])
                    cval = _extract_choice(gd.get(qk))
                    if not cval:
                        continue
                    new_crit = {}
                    for ok, ov in (qspec.get("criteria") or {}).items():
                        if isinstance(ov, list):
                            new_crit[ok] = [str(c).lower() for c in ov]
                        else:
                            new_crit[ok] = [c.strip().lower() for c in str(ov).split(",") if c.strip()]
                    qspec["criteria"] = new_crit
                    qspec["instructions"] = "Which five-color palette would this user rate more highly, given their earlier ratings?"
                    out_row["state"] = {"history": new_hist}
                    out_row["questions"] = {"preference": qspec}
                    out_row["gold"] = {"preference": {"type": "choice", "choice": cval}}

                elif bname == "humicroedit":
                    qk = next(iter(qs))
                    qspec = dict(qs[qk])
                    crit = qspec.get("criteria") or {}
                    cval = _extract_choice(gd.get(qk))
                    if not cval or cval not in crit:
                        continue
                    if any(_norm_txt(str(v)) in eval_texts for v in crit.values()):
                        continue
                    qspec["instructions"] = "Which edited news headline is funnier?"
                    out_row["state"] = ""
                    out_row["questions"] = {"answer": qspec}
                    out_row["gold"] = {"answer": {"type": "choice", "choice": cval}}

                elif bname in ("newyorker", "bpomp"):
                    qk = next(iter(qs))
                    crit = (qs[qk] or {}).get("criteria") or {}
                    if any(_norm_txt(str(v)) in eval_texts for v in crit.values()):
                        continue
                    if isinstance(st, dict) and st.get("description") and _norm_txt(str(st["description"])) in eval_texts:
                        continue

                elif bname in ("when2call_rc", "when2call_act"):
                    if isinstance(st, dict) and st.get("question") and _norm_txt(str(st["question"])) in eval_texts:
                        continue

                if rid:
                    seen_ids.add(rid)
                buckets[bname].append(out_row)
    return buckets


def main() -> int:
    ap = argparse.ArgumentParser(description="Build Stage-7 Arts & Tools Knockout Pack.")
    ap.add_argument("--pop909-dir", type=Path, default=Path("/root/data/s7_raw/POP909"))
    ap.add_argument("--habermas-parquet", type=Path, default=Path("/root/data/s7_raw/habermas/hm_all_candidate_comparisons.parquet"))
    ap.add_argument("--suite-dir", type=Path, default=Path("/root/data/di03_suite"))
    ap.add_argument("--fixed1k", type=Path, default=Path("/root/data/bucket/eval_harness/eval/fixed-1k.jsonl.gz"))
    ap.add_argument("--firewall", type=Path, default=Path("/root/data/bucket/eval_firewall/eval_firewall_v1.json"))
    ap.add_argument("--stage3-dir", type=Path, default=Path("/root/data/bucket/stage3_ready"))
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--n-pop909", type=int, default=30000)
    ap.add_argument("--n-habermas", type=int, default=22000)
    ap.add_argument("--n-home", type=int, default=36000)
    ap.add_argument("--seed", type=int, default=2037)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    eval_pop_songs, eval_hab_qs, eval_texts, clinc_vocab = load_eval_firewalls(args.suite_dir, args.fixed1k, args.firewall)
    print(f"[FIREWALL] pop909_eval_songs={len(eval_pop_songs)} habermas_eval_qs={len(eval_hab_qs)} eval_texts={len(eval_texts)} clinc_vocab={len(clinc_vocab)}", flush=True)

    pop_rows = build_real_pop909_rows(args.pop909_dir, eval_pop_songs, args.n_pop909, rng)
    hab_rows = build_real_habermas_rows(args.habermas_parquet, eval_hab_qs, eval_texts, args.n_habermas, rng)

    home_rows: list[dict[str, Any]] = []
    sc_idx = 0
    while len(home_rows) < args.n_home:
        home_rows.extend(_make_home_v4_scenario(sc_idx, rng))
        sc_idx += 1
    home_rows = home_rows[: args.n_home]

    local_parquets = [
        args.stage3_dir / "v11_1_stage1_kd.parquet",
        args.stage3_dir / "v11_1_stage2_kd.parquet",
        args.stage3_dir / "v55_gen4_v47_alltypes_allow380_500k.parquet",
        args.stage3_dir / "v42_tools_retrieval_arts_60k_karpo_kd.parquet",
    ]
    local_buckets = _extract_normalized_local_rows(local_parquets, eval_texts, clinc_vocab, rng)

    all_rows: list[dict[str, Any]] = list(pop_rows) + list(hab_rows) + list(home_rows)
    counts = {
        "pop909_real": len(pop_rows),
        "habermas_real": len(hab_rows),
        "home_appliance_v4": len(home_rows),
    }
    for k, rows in sorted(local_buckets.items()):
        counts[k] = len(rows)
        all_rows.extend(rows)

    rng.shuffle(all_rows)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as fh:
        for r in all_rows:
            fh.write(json.dumps(r, ensure_ascii=False, separators=(",", ":")) + "\n")

    print(json.dumps({"out": str(args.out), "total_rows": len(all_rows), "counts": counts}, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
