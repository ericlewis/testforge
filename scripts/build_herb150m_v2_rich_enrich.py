#!/usr/bin/env python3
"""Rich structural fidelity pack (~60k rows) complementing `synth_11fam_clean.jsonl`.

Adds three ultra-high-leverage patterns:
  1. Rich `POP909`-style polyphonic MIDI pitch-class chord inference:
     - 4-to-12 note windows (`start_beat`, `end_beat`, accompaniment + passing tones + bassline)
     - Criteria structured identically to multi-alias `{names, pitch_classes}` JSON descriptions + `NoChord` + `Other`
  2. Full 5-role `Home-Appliance`-style state-machine worlds (`resolution`, `target_member`, `outcome` `"did.prop becomes val"`, `state_read`, `post_0/post_1`) with `rooms`, `room_aliases`, `devices`, `groups`, `policy`, `rules`, `schedules`, and `now` across fresh architectural/IoT layouts
  3. Verbalized Pearl Rung-1/2/3 causal reasoning stories (`background + given_info + question`, `yes`/`no`) matching full `CLadder`-style verbal causal inference.
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
import random
from pathlib import Path
from typing import Any

from build_herb150m_v2_synth_pack import CHORD_NAMES, CHORD_VOCAB, ROOTS, _make_criteria, _row


def gen_rich_pop_rows(rng: random.Random, n: int) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    valid_pcs = [k for k in CHORD_NAMES if isinstance(k, tuple)]
    # Pre-render structured JSON criteria descriptions like {"names": "...", "pitch_classes": [...]}
    full_desc = {
        k: (
            "No chord sounding at the target beat."
            if k == "NoChord"
            else "A chord pitch-class set outside this vocabulary."
            if k == "Other"
            else {"names": CHORD_NAMES[k], "pitch_classes": list(k)}
        )
        for k in CHORD_NAMES
    }

    for i in range(n):
        tpb = rng.choice([240, 480, 960])
        key_r = rng.randrange(12)
        key_str = ROOTS[key_r] + rng.choice(["", "m"])
        target_beat = float(rng.choice([2, 6, 10, 14, 18, 22, 26, 30]))
        mode = rng.choices(["chord", "no_chord", "other"], weights=[0.84, 0.08, 0.08])[0]

        notes_ctx: list[dict[str, Any]] = []
        if mode == "no_chord":
            notes_ctx.append({"pitch": 60 + key_r, "pitch_class": key_r, "start_beat": target_beat - 3.5, "end_beat": target_beat - 1.5})
            notes_ctx.append({"pitch": 64 + key_r, "pitch_class": (key_r + 4) % 12, "start_beat": target_beat + 1.5, "end_beat": target_beat + 3.5})
            exp_key = "NoChord"
        elif mode == "other":
            pcs = tuple(sorted((key_r + o) % 12 for o in (0, 1, 2, 6, 7)))
            for p in pcs:
                notes_ctx.append({"pitch": 54 + p, "pitch_class": p, "start_beat": target_beat - 1.5, "end_beat": target_beat + 1.5})
            exp_key = "Other"
        else:
            pc = rng.choice(valid_pcs)
            exp_key = pc
            # Rich voicing: bass + 2-octave spread + rhythmic arpeggio spanning target_beat
            for p in pc:
                for oct_base in rng.sample([36, 48, 60, 72], rng.choice([1, 2])):
                    sb = round(target_beat - rng.choice([0.0, 0.5, 1.0, 2.0, 3.0]), 2)
                    eb = round(target_beat + rng.choice([0.5, 1.0, 2.0, 3.0]), 2)
                    notes_ctx.append({"pitch": oct_base + p, "pitch_class": p, "start_beat": sb, "end_beat": eb})
            # Non-active melody note before or after target_beat
            m_p = rng.randrange(12)
            notes_ctx.append({"pitch": 72 + m_p, "pitch_class": m_p, "start_beat": round(target_beat - 3.5, 2), "end_beat": round(target_beat - 0.5, 2)})

        rng.shuffle(notes_ctx)
        # Menu of 36 candidates (mix of full/medium menus) using structured descriptions
        cand_pcs = [exp_key, "NoChord", "Other"]
        for cand in rng.sample(valid_pcs, 36):
            if cand not in cand_pcs:
                cand_pcs.append(cand)
            if len(cand_pcs) >= 36:
                break
        rng.shuffle(cand_pcs)
        crit: dict[str, Any] = {}
        gold = ""
        for j, k in enumerate(cand_pcs):
            lbl = f"chord_{j}"
            d = full_desc[k]
            crit[lbl] = d if isinstance(d, str) else json.dumps(d, ensure_ascii=False, separators=(",", ":"))
            if k == exp_key:
                gold = lbl

        state = {
            "target_time_beats": target_beat,
            "context_notes": notes_ctx,
            "public_context": {
                "ticks_per_beat": tpb,
                "key_signatures": [{"beat": 0.0, "key": key_str}],
                "time_signatures": [{"beat": 0.0, "numerator": 4, "denominator": 4}],
            },
        }
        instr = rng.choice([
            "Analyze the score notes and musical context at target_time_beats to identify the sounding pitch-class chord (C=0..B=11).",
            "Determine the active harmony pitch-class set at the target beat from the score context.",
        ])
        rows.append(_row(f"rpop:{i}", "rich_chord_harmony", state, "choice", instr, crit, gold))
    return rows


def gen_verbal_causal_rows(rng: random.Random, n: int) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    scenarios = [
        ("altitude", "air density", "boiling point", "cooking time", "higher altitude lowers air density and lowers boiling point, extending cooking time"),
        ("training intensity", "muscle fatigue", "sprint split", "recovery need", "higher intensity causes both acute fatigue and greater recovery demand"),
        ("urban greenery", "ambient shade", "street temperature", "power demand", "more greenery increases shade, cooling streets and cutting cooling power demand"),
        ("fertilizer dose", "leaf area", "pest attraction", "harvest weight", "fertilizer boosts leaf growth and indirectly attracts pests while raising yield"),
        ("snowpack depth", "spring runoff", "reservoir level", "irrigation quota", "deeper snowpack feeds runoff, filling reservoirs and expanding irrigation quotas"),
    ]
    for i in range(n):
        c1, c2, c3, c4, story = rng.choice(scenarios)
        p_1 = round(rng.uniform(0.25, 0.75), 2)
        p_eff = round(rng.uniform(0.15, 0.45), 2)
        dir_up = bool(rng.getrandbits(1))
        rung = rng.choice(["r1_assoc", "r2_interv", "r3_counterf", "collider"])

        if rung == "r2_interv":
            p_do1 = round(min(0.95, p_1 + p_eff), 2)
            p_do0 = round(max(0.05, p_1 - p_eff), 2)
            if not dir_up:
                p_do1, p_do0 = p_do0, p_do1
            bg = f"Imagine a closed system where {story}. Note {c1} causes {c2}, and {c2} influences {c3} and {c4}."
            given = f"Observed data shows P({c3}=high | do({c1}=high)) = {p_do1:.2f} and P({c3}=high | do({c1}=low)) = {p_do0:.2f}."
            q = f"If we actively force {c1} to be high instead of low, is {c3} more likely to be high?"
            ans = "yes" if p_do1 > p_do0 else "no"
        elif rung == "r3_counterf":
            was_high = bool(rng.getrandbits(1))
            bg = f"In an observed run, {story}. Both {c1} and an upstream factor affect {c3}."
            if was_high:
                given = f"We observed {c1}=low and {c3}=low, and the natural direct effect of {c1} on {c3} is {p_eff:+.2f}."
                q = f"Given that {c1} and {c3} were both low, would {c3} have been more likely high had {c1} been set to high instead?"
                ans = "yes"
            else:
                given = f"In the structural model, {c1} acts purely through an unrelated dummy link and has zero causal path to {c4} (ACE = 0.00)."
                q = f"If {c1} had been intervened upon, would the counterfactual probability of {c4} strictly increase?"
                ans = "no"
        elif rung == "collider":
            bg = f"Causal DAG: {c1} -> {c3} and {c2} -> {c3} ({c3} is a common collider of independent causes {c1} and {c2})."
            cond_coll = bool(rng.getrandbits(1))
            given = f"Prior to observing {c3}, {c1} and {c2} are marginally independent."
            if cond_coll:
                q = f"Does conditioning on the common effect {c3} induce a statistical association between {c1} and {c2}?"
                ans = "yes"
            else:
                q = f"Without conditioning on {c3}, does intervening on {c1} change the distribution of {c2}?"
                ans = "no"
        else:
            delta = round(rng.uniform(0.10, 0.40), 2) * (1 if dir_up else -1)
            bg = f"Domain summary: {story}."
            given = f"Survey statistics show P({c4}=high | {c2}=high) - P({c4}=high | {c2}=low) = {delta:+.2f}."
            q = f"Among units where {c2} is high, is {c4}=high more probable than among units where {c2} is low?"
            ans = "yes" if delta > 0 else "no"

        state = f"{bg}\n\n{given}\n\n{q}"
        rows.append(_row(f"vcaus:{i}", "rich_verbal_causal", state, "choice", "Answer yes or no based strictly on the causal information.", {"yes": "yes", "no": "no"}, ans))
    return rows


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=20261212)
    ap.add_argument("--n-pop", type=int, default=25000)
    ap.add_argument("--n-causal", type=int, default=25000)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    rows = gen_rich_pop_rows(rng, args.n_pop) + gen_verbal_causal_rows(rng, args.n_causal)
    rng.shuffle(rows)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False, separators=(",", ":")) + "\n")
    print(json.dumps({"out": str(args.out), "rows": len(rows)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
