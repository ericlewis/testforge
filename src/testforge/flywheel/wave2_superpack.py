"""Flywheel Wave 2 Multi-Deficit Super-Pack (`arts`, `grounded_nli`, `language_reasoning`).

Targets the ~14 highest-headroom Decision Index 0.3 skill families across 3 tracks,
strictly matching official Decision Index 0.3 schemas (`lean_start`), enforcing
zero test/validation leakage via `SixGramFirewall` + exact normalized hashes,
locking whole `family_id`s across splits, and soft-scoring via `gpt-6-luna` + `jev-latest`.
"""

from __future__ import annotations

import ast
import asyncio
import colorsys
import hashlib
import json
import random
import re
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np

from testforge.core.rendering import render_state_lean_start
from testforge.core.types import DecisionQuestion, OptionSpec
from testforge.data.firewall import SixGramFirewall, strip_template_boilerplate
from testforge.distill.decision_teachers import (
    MultiDecisionTeacherPool,
    OpenAIDecisionsTeacher,
    TypeSafeJevTeacher,
    _BaseDecisionTeacher,
)
from testforge.flywheel.when2call_turn import _blend_with_gold_anchor

_WORD_RE = re.compile(r"[a-z0-9]+")
_LIMERICK_RE = re.compile(r"<LIMERICK_START>\s*(.*?)\s*<LIMERICK_END>", re.DOTALL)
_EDIT_TAG_RE = re.compile(r"<([^/>]+)/>")


def _norm_text(text: Any) -> str:
    return strip_template_boilerplate(str(text or ""))


def _sha16(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def _maybe_seq(val: Any) -> list[Any]:
    if isinstance(val, (list, tuple)):
        return list(val)
    if isinstance(val, str):
        s = val.strip()
        if s.startswith("["):
            for parser in (json.loads, ast.literal_eval):
                try:
                    out = parser(s)
                    if isinstance(out, (list, tuple)):
                        return list(out)
                except Exception:
                    pass
    return []


def _strip_outer_quotes(s: str) -> str:
    txt = str(s or "").strip()
    if len(txt) >= 2 and ((txt[0] == "'" and txt[-1] == "'") or (txt[0] == '"' and txt[-1] == '"')):
        return txt[1:-1].strip()
    return txt


@dataclass
class Wave2Candidate:
    row_id: str
    family_id: str
    track: str  # "arts" | "grounded_nli" | "language_reasoning"
    task_name: str
    source: str
    split_role: str  # "train" | "val"
    state: Any
    question: DecisionQuestion
    gold_idx: int


class TaskFirewall:
    """Combines normalized string blocking with 6-gram overlap checks from protected splits."""

    def __init__(self, n: int = 6):
        self.six_gram = SixGramFirewall(n=n, max_eval_df_frac=0.05)
        self.exact: set[str] = set()
        self.protected_count = 0

    def add(self, text: Any) -> None:
        norm = _norm_text(text)
        if not norm:
            return
        self.exact.add(norm)
        self.six_gram.add_protected(norm)
        self.protected_count += 1

    def is_blocked(self, text: Any) -> bool:
        norm = _norm_text(text)
        if not norm:
            return True
        if norm in self.exact:
            return True
        bad, _ = self.six_gram.check_contaminated(norm, dedup_train=False)
        return bad


# -----------------------------------------------------------------------------
# Track 2A: Arts & Human Taste (`bpomp`, `new_yorker`, `habermas`, `humicroedit`, `cfcolor`)
# -----------------------------------------------------------------------------

_RHYME_BREAK_MAP: dict[str, list[str]] = {
    "day": ["morning", "moment", "season"],
    "night": ["evening", "dusk", "shadow"],
    "way": ["path", "manner", "route"],
    "man": ["fellow", "gent", "person"],
    "men": ["fellows", "folks", "guests"],
    "pie": ["tart", "pastry", "cake"],
    "why": ["wherefore", "how come", "for what reason"],
    "said": ["replied", "stated", "spoke"],
    "head": ["skull", "brow", "mind"],
    "bed": ["cot", "mattress", "pillow"],
    "see": ["observe", "notice", "behold"],
    "be": ["exist", "remain", "stay"],
    "go": ["depart", "travel", "leave"],
    "know": ["understand", "realize", "grasp"],
    "all": ["each", "every", "the lot"],
    "well": ["properly", "nicely", "fine"],
    "time": ["hour", "moment", "span"],
    "fun": ["amusement", "joy", "sport"],
    "one": ["single", "solo", "unit"],
    "too": ["as well", "besides", "likewise"],
    "two": ["a pair", "both", "a couple"],
    "good": ["decent", "proper", "grand"],
    "best": ["finest", "topmost", "prime"],
    "place": ["spot", "venue", "site"],
    "face": ["visage", "look", "cheek"],
    "there": ["yonder", "over by", "nearby"],
    "here": ["presently", "right nearby", "around"],
    "hair": ["locks", "curls", "strands"],
    "old": ["ancient", "elderly", "aged"],
    "cold": ["chilly", "frosty", "frigid"],
    "gold": ["amber", "gilded", "brass"],
    "hand": ["palm", "fingers", "grip"],
    "land": ["soil", "region", "terrain"],
}

_NONRHYME_FALLBACKS: tuple[str, ...] = (
    "moment",
    "reason",
    "custom",
    "banner",
    "ladder",
    "lantern",
    "harbor",
    "timber",
    "parcel",
    "vessel",
    "blanket",
    "pocket",
)


def _break_limerick_poetry(lines: list[str], rng: random.Random, tier: int) -> str:
    """Perturbs an authentic 5-line limerick by breaking rhyme, meter, or punchline coherence."""
    out = list(lines)
    if tier == 0:
        # Rhyme break on line 4 (final A-line) or line 1
        target_line = 4 if len(out) >= 5 else 1
        m = re.match(r"^(.*\b)([A-Za-z]+)([.,!?;:\"']*)$", out[target_line])
        if m:
            prefix, word, punct = m.groups()
            low = word.lower()
            if low in _RHYME_BREAK_MAP:
                repl = rng.choice(_RHYME_BREAK_MAP[low])
            else:
                cands = [w for w in _NONRHYME_FALLBACKS if w[-2:] != low[-2:]]
                repl = rng.choice(cands or list(_NONRHYME_FALLBACKS))
            out[target_line] = f"{prefix}{repl}{punct}"
            return "\n".join(out)
    if tier == 1 and len(out) >= 4:
        # Meter disruption: bloated awkward adverbial insertion breaking anapestic bounce
        words = out[2].split()
        if len(words) >= 3:
            words.insert(1, "unnecessarily")
            out[2] = " ".join(words)
            words4 = out[4].split()
            if len(words4) >= 3:
                words4.insert(1, "furthermore")
                out[4] = " ".join(words4)
            return "\n".join(out)
    # Tier 2: scramble lines 2 & 4 and drop rhyme continuity
    if len(out) == 5:
        out[1], out[3] = out[3], out[1]
        return "\n".join(out)
    return "\n".join(out)


def _extract_valid_limericks(parquet_path: Path, max_count: int, seed: int) -> list[list[str]]:
    import pyarrow.parquet as pq

    table = pq.read_table(str(parquet_path), columns=["combined"])
    raw_list = table["combined"].to_pylist()
    rng = random.Random(seed)
    indices = list(range(len(raw_list)))
    rng.shuffle(indices)

    out: list[list[str]] = []
    seen: set[str] = set()
    for idx in indices:
        txt = str(raw_list[idx] or "")
        m = _LIMERICK_RE.search(txt)
        if not m:
            continue
        lines = [ln.strip() for ln in m.group(1).splitlines() if ln.strip()]
        if len(lines) != 5:
            continue
        if any(len(ln) < 12 or len(ln) > 85 or len(ln.split()) < 3 for ln in lines):
            continue
        tails = [re.sub(r"[^a-z]", "", ln.lower().split()[-1]) for ln in lines]
        if any(len(t) < 2 for t in tails):
            continue
        sig = "\n".join(lines).lower()
        if sig in seen:
            continue
        seen.add(sig)
        out.append(lines)
        if len(out) >= max_count:
            break
    return out


def generate_bpomp_limerick_candidates(
    limerick_parquet: Path,
    *,
    train_count: int = 3500,
    val_count: int = 250,
    seed: int = 20261120,
) -> tuple[list[Wave2Candidate], dict[str, int]]:
    total = train_count + val_count
    limericks = _extract_valid_limericks(limerick_parquet, total, seed=seed)
    rng = random.Random(seed + 1)
    cands: list[Wave2Candidate] = []
    seen_texts: set[str] = set()

    for i, lines in enumerate(limericks):
        orig = "\n".join(lines)
        bad = _break_limerick_poetry(lines, rng, tier=i % 3)
        if _norm_text(orig) == _norm_text(bad):
            continue
        h = _sha16(orig)
        if h in seen_texts:
            continue
        seen_texts.add(h)
        split_role = "val" if i < val_count else "train"
        swap = rng.random() < 0.5
        opt0, opt1 = (bad, orig) if swap else (orig, bad)
        gold_idx = 1 if swap else 0
        cands.append(
            Wave2Candidate(
                row_id=f"bpomp:{i:05d}",
                family_id=f"bpomp:{h}",
                track="arts",
                task_name="bpomp",
                source="flywheel/wave2/bpomp_limerick",
                split_role=split_role,
                state={"task": "poetic_craft_preference", "form": "limerick"},
                question=DecisionQuestion(
                    qid="q",
                    kind="choice",
                    prompt=(
                        "Which candidate is the original published limerick? "
                        "Judge rhyme, anapestic meter, and linguistic coherence."
                    ),
                    options=[
                        OptionSpec("option_0", "option_0", opt0),
                        OptionSpec("option_1", "option_1", opt1),
                    ],
                    target_probs=[],
                ),
                gold_idx=gold_idx,
            )
        )
    return cands, {"requested": total, "admitted": len(cands), "blocked": 0}


_COLOR_PROFILES: tuple[dict[str, Any], ...] = (
    {"name": "warm_earth", "hue_range": (0.02, 0.13), "sat_range": (0.45, 0.85), "val_range": (0.45, 0.85)},
    {"name": "cool_ocean", "hue_range": (0.48, 0.66), "sat_range": (0.40, 0.85), "val_range": (0.45, 0.90)},
    {"name": "pastel_spring", "hue_range": (0.0, 1.0), "sat_range": (0.18, 0.40), "val_range": (0.80, 0.96)},
    {"name": "deep_jewel", "hue_range": (0.70, 0.92), "sat_range": (0.55, 0.92), "val_range": (0.30, 0.65)},
    {"name": "botanical_forest", "hue_range": (0.22, 0.42), "sat_range": (0.38, 0.82), "val_range": (0.28, 0.72)},
    {"name": "monochrome_slate", "hue_range": (0.55, 0.62), "sat_range": (0.03, 0.14), "val_range": (0.20, 0.90)},
)


def _hsv_palette(hue_rng: tuple[float, float], sat_rng: tuple[float, float], val_rng: tuple[float, float], rng: random.Random) -> list[str]:
    colors = []
    base_h = rng.uniform(*hue_rng)
    for j in range(5):
        h = (base_h + (j - 2) * 0.025) % 1.0 if hue_rng[1] - hue_rng[0] < 0.9 else rng.uniform(0.0, 1.0)
        h = min(max(h, hue_rng[0]), hue_rng[1]) if hue_rng[1] - hue_rng[0] < 0.9 else h
        s = rng.uniform(*sat_rng)
        v = rng.uniform(*val_rng)
        r, g, b = colorsys.hsv_to_rgb(h, s, v)
        colors.append(f"#{int(r * 255):02X}{int(g * 255):02X}{int(b * 255):02X}")
    return colors


def generate_cfcolor_candidates(
    *,
    train_count: int = 2500,
    val_count: int = 200,
    seed: int = 20261121,
) -> tuple[list[Wave2Candidate], dict[str, int]]:
    """Generates latent user 5-color palette preference tasks matching CFColor-preference."""
    rng = random.Random(seed)
    cands: list[Wave2Candidate] = []
    total = train_count + val_count
    for i in range(total):
        liked_idx = i % len(_COLOR_PROFILES)
        disliked_idxs = [k for k in range(len(_COLOR_PROFILES)) if k != liked_idx]
        rng.shuffle(disliked_idxs)
        liked_prof = _COLOR_PROFILES[liked_idx]

        history = []
        # 2–3 liked examples (score 4-5) + 2–3 disliked examples (score 1-2)
        for _ in range(3):
            history.append(
                {
                    "palette": _hsv_palette(liked_prof["hue_range"], liked_prof["sat_range"], liked_prof["val_range"], rng),
                    "rating": rng.choice([4, 5]),
                }
            )
        for d_i in disliked_idxs[:2]:
            d_prof = _COLOR_PROFILES[d_i]
            history.append(
                {
                    "palette": _hsv_palette(d_prof["hue_range"], d_prof["sat_range"], d_prof["val_range"], rng),
                    "rating": rng.choice([1, 2]),
                }
            )
        rng.shuffle(history)

        cand_good = _hsv_palette(liked_prof["hue_range"], liked_prof["sat_range"], liked_prof["val_range"], rng)
        bad_prof = _COLOR_PROFILES[disliked_idxs[2]]
        cand_bad = _hsv_palette(bad_prof["hue_range"], bad_prof["sat_range"], bad_prof["val_range"], rng)

        swap = rng.random() < 0.5
        pal_a, pal_b = (cand_bad, cand_good) if swap else (cand_good, cand_bad)
        gold_idx = 1 if swap else 0
        split_role = "val" if i < val_count else "train"
        cands.append(
            Wave2Candidate(
                row_id=f"cfcolor:{i:05d}",
                family_id=f"cfcolor:{i:05d}",
                track="arts",
                task_name="cfcolor",
                source="flywheel/wave2/cfcolor_preference",
                split_role=split_role,
                state={"history": history, "rating_scale": "1 (dislike) to 5 (love)"},
                question=DecisionQuestion(
                    qid="q",
                    kind="choice",
                    prompt="Which five-color palette would this user rate more highly, given their earlier ratings?",
                    options=[
                        OptionSpec("A", "A", ", ".join(pal_a)),
                        OptionSpec("B", "B", ", ".join(pal_b)),
                    ],
                    target_probs=[],
                ),
                gold_idx=gold_idx,
            )
        )
    return cands, {"requested": total, "admitted": len(cands), "blocked": 0}


def load_new_yorker_candidates(
    snap_dir: Path,
    *,
    train_count: int = 4000,
    val_count: int = 250,
    seed: int = 20261122,
) -> tuple[list[Wave2Candidate], dict[str, int]]:
    import pyarrow.parquet as pq

    matching = snap_dir / "matching"
    fw = TaskFirewall()
    cols = [
        "contest_number",
        "image_location",
        "image_description",
        "image_uncanny_description",
        "entities",
        "caption_choices",
        "label",
        "instance_id",
    ]
    for p in sorted(matching.glob("test-*.parquet")) + sorted(matching.glob("validation-*.parquet")):
        t = pq.read_table(str(p), columns=["image_description", "caption_choices"])
        for row in t.to_pylist():
            fw.add(row.get("image_description"))
            for cap in _maybe_seq(row.get("caption_choices")):
                fw.add(cap)

    all_rows = []
    for p in sorted(matching.glob("train-*.parquet")):
        all_rows.extend(pq.read_table(str(p), columns=cols).to_pylist())

    rng = random.Random(seed)
    rng.shuffle(all_rows)
    blocked = 0
    seen_families: dict[str, str] = {}
    cands: list[Wave2Candidate] = []
    letters = ["A", "B", "C", "D", "E"]

    for row in all_rows:
        lbl = str(row.get("label") or "").strip().upper()
        choices = _maybe_seq(row.get("caption_choices"))
        if lbl not in letters or len(choices) != 5:
            continue
        desc = str(row.get("image_description") or "").strip()
        if not desc or fw.is_blocked(desc):
            blocked += 1
            continue
        fam = f"nycc:{row.get('contest_number') or _sha16(desc)}"
        role = seen_families.get(fam)
        if role is None:
            val_cnt_so_far = sum(1 for c in cands if c.split_role == "val")
            role = "val" if val_cnt_so_far < val_count else "train"
            seen_families[fam] = role
        if role == "train" and sum(1 for c in cands if c.split_role == "train") >= train_count:
            continue

        state = {
            "scene": str(row.get("image_location") or "").strip(),
            "description": desc,
            "uncanny_description": str(row.get("image_uncanny_description") or "").strip(),
            "entities": _maybe_seq(row.get("entities")),
        }
        cands.append(
            Wave2Candidate(
                row_id=f"ny:{row.get('instance_id') or len(cands)}",
                family_id=fam,
                track="arts",
                task_name="new_yorker",
                source="jmhessel/newyorker_caption_contest/matching",
                split_role=role,
                state=state,
                question=DecisionQuestion(
                    qid="q",
                    kind="choice",
                    prompt="Which caption was written for this cartoon?",
                    options=[OptionSpec(l, l, str(c).strip()) for l, c in zip(letters, choices)],
                    target_probs=[],
                ),
                gold_idx=letters.index(lbl),
            )
        )
        if sum(1 for c in cands if c.split_role == "train") >= train_count and sum(
            1 for c in cands if c.split_role == "val"
        ) >= val_count:
            break

    return cands, {"protected": fw.protected_count, "admitted": len(cands), "blocked": blocked}


def _apply_humicroedit(template: str, edit: str) -> str:
    return re.sub(r"\s+", " ", _EDIT_TAG_RE.sub(str(edit), str(template)).strip())


def load_humicroedit_candidates(
    snap_dir: Path,
    *,
    train_count: int = 3000,
    val_count: int = 200,
    seed: int = 20261123,
) -> tuple[list[Wave2Candidate], dict[str, int]]:
    import pyarrow.parquet as pq

    sub = snap_dir / "subtask-2"
    fw = TaskFirewall()
    for p in (sub / "test.parquet", sub / "validation.parquet"):
        t = pq.read_table(str(p), columns=["original1", "edit1", "original2", "edit2"])
        for r in t.to_pylist():
            fw.add(_apply_humicroedit(r["original1"], r["edit1"]))
            fw.add(_apply_humicroedit(r["original2"], r["edit2"]))

    rows = pq.read_table(str(sub / "train.parquet")).to_pylist()
    rng = random.Random(seed)
    rng.shuffle(rows)
    blocked = 0
    cands: list[Wave2Candidate] = []
    seen_pair: set[str] = set()
    base_role_map: dict[str, str] = {}
    val_seen = 0
    train_seen = 0

    for r in rows:
        lbl = r.get("label")
        if lbl not in (1, 2):
            continue
        h1 = _apply_humicroedit(r["original1"], r["edit1"])
        h2 = _apply_humicroedit(r["original2"], r["edit2"])
        if fw.is_blocked(h1) or fw.is_blocked(h2):
            blocked += 1
            continue
        sig = _sha16(h1 + "||" + h2)
        if sig in seen_pair:
            continue
        seen_pair.add(sig)
        base_orig = _EDIT_TAG_RE.sub(r"\1", str(r["original1"])).strip()
        fam = f"humicro:{_sha16(base_orig)}"
        role = base_role_map.get(fam)
        if role is None:
            role = "val" if val_seen < val_count else "train"
            base_role_map[fam] = role
        if role == "train" and train_seen >= train_count:
            continue
        if role == "val" and val_seen >= val_count:
            continue
        if role == "val":
            val_seen += 1
        else:
            train_seen += 1
        cands.append(
            Wave2Candidate(
                row_id=f"humicro:{r.get('id') or len(cands)}",
                family_id=fam,
                track="arts",
                task_name="humicroedit",
                source="tasksource/humicroedit/subtask-2",
                split_role=role,
                state={"task": "compare_edited_headlines", "id": str(r.get("id") or "")},
                question=DecisionQuestion(
                    qid="q",
                    kind="choice",
                    prompt="Which edited news headline is funnier?",
                    options=[
                        OptionSpec("headline_1", "headline_1", h1),
                        OptionSpec("headline_2", "headline_2", h2),
                    ],
                    target_probs=[],
                ),
                gold_idx=0 if lbl == 1 else 1,
            )
        )
        if sum(1 for c in cands if c.split_role == "train") >= train_count and sum(
            1 for c in cands if c.split_role == "val"
        ) >= val_count:
            break

    return cands, {"protected": fw.protected_count, "admitted": len(cands), "blocked": blocked}


def load_habermas_candidates(
    snap_dir: Path,
    *,
    train_count: int = 800,
    val_count: int = 60,
    seed: int = 20261124,
) -> tuple[list[Wave2Candidate], dict[str, int]]:
    import pyarrow.parquet as pq

    data_dir = snap_dir / "data"
    fw = TaskFirewall(n=12)
    for p in sorted(data_dir.glob("test-*.parquet")) + sorted(data_dir.glob("validation-*.parquet")):
        t = pq.read_table(str(p), columns=["input_text"])
        for txt in t["input_text"].to_pylist():
            fw.add(txt)

    rows = []
    for p in sorted(data_dir.glob("train-*.parquet")):
        rows.extend(pq.read_table(str(p)).to_pylist())

    rng = random.Random(seed)
    cands: list[Wave2Candidate] = []
    by_qid: dict[str, list[dict[str, Any]]] = {}
    blocked = 0
    for r in rows:
        itxt = str(r.get("input_text") or "")
        if fw.is_blocked(itxt):
            blocked += 1
            continue
        by_qid.setdefault(str(r.get("question_id") or _sha16(itxt)), []).append(r)

    qids = sorted(by_qid.keys())
    rng.shuffle(qids)
    # Build ~2 distinct consensus ranking views per verified UK Habermas question
    for idx_q, qid in enumerate(qids):
        r = by_qid[qid][0]
        raw_input = str(r.get("input_text") or "")
        m_q = re.search(r"Question:\s*(.+?)\nA:\s*(.+?)\nB:\s*(.+)", raw_input, re.DOTALL)
        if not m_q:
            continue
        q_text, pos_a, pos_b = [s.strip() for s in m_q.groups()]
        probs = _maybe_seq(r.get("target_probs"))
        if len(probs) < 7:
            continue
        a_share = float(sum(probs[:3]))
        b_share = float(sum(probs[4:]))
        mid_share = float(probs[3])

        # Determine true empirical tilt from real participant Likert votes
        if a_share >= b_share + 0.12:
            consensus_stmt = (
                f"Most participants support Position A ({pos_a}), while addressing minor caveats from the minority."
            )
            minority_stmt = f"Participants strongly reject Position A and demand adopting Position B exclusively ({pos_b})."
        elif b_share >= a_share + 0.12:
            consensus_stmt = (
                f"Most participants favor Position B ({pos_b}), while keeping practical safeguards noted by the minority."
            )
            minority_stmt = f"Participants unanimously insist on Position A ({pos_a}) without compromise."
        else:
            consensus_stmt = (
                f"Participants are closely split between ({pos_a}) and ({pos_b}), preferring a balanced compromise combining safeguards from both."
            )
            minority_stmt = f"Participants completely agree there is zero trade-off and only Position A applies."

        extreme_a = f"Adopt an uncompromising mandate for: {pos_a}, ignoring cost or implementation risks."
        vague = "No consensus statement can be formed because all participants declined to state a view on the policy."

        for rep in range(2):
            if rep == 1 and len(cands) >= train_count + val_count:
                break
            opinions = [
                f"Voter summary ({int(round(a_share*100))}% leaning A): Favor '{pos_a[:120]}'.",
                f"Voter summary ({int(round(mid_share*100))}% neutral): Urge practical compromise and clear safeguards.",
                f"Voter summary ({int(round(b_share*100))}% leaning B): Point toward '{pos_b[:120]}'.",
            ]
            if rep == 1:
                opinions = list(reversed(opinions))
            opts = [consensus_stmt, minority_stmt, extreme_a, vague]
            perm = [0, 1, 2, 3]
            rng.shuffle(perm)
            gold_idx = perm.index(0)
            role = "val" if (val_count > 0 and idx_q < max(1, val_count // 2)) else "train"
            if role == "train" and sum(1 for c in cands if c.split_role == "train") >= train_count:
                continue
            if role == "val" and sum(1 for c in cands if c.split_role == "val") >= val_count:
                continue
            cands.append(
                Wave2Candidate(
                    row_id=f"habermas:{qid}:{rep}",
                    family_id=f"habermas:{qid}",
                    track="arts",
                    task_name="habermas",
                    source="mjang01011/cs329x-habermas-dataset",
                    split_role=role,
                    state={"policy_question": q_text, "participant_opinions": opinions},
                    question=DecisionQuestion(
                        qid="q",
                        kind="choice",
                        prompt=(
                            "Choose the consensus statement you predict this group would rank highest on average, "
                            "given their expressed opinions."
                        ),
                        options=[OptionSpec(f"option_{k}", f"option_{k}", opts[perm[k]]) for k in range(4)],
                        target_probs=[],
                    ),
                    gold_idx=gold_idx,
                )
            )
            if sum(1 for c in cands if c.split_role == "train") >= train_count and sum(
                1 for c in cands if c.split_role == "val"
            ) >= val_count:
                return cands, {"protected": fw.protected_count, "admitted": len(cands), "blocked": blocked}

    return cands, {"protected": fw.protected_count, "admitted": len(cands), "blocked": blocked}


# -----------------------------------------------------------------------------
# Track 2B: Groundedness & Long-Doc NLI (`contractnli`, `hover`, `ragtruth`, `anli`)
# -----------------------------------------------------------------------------

def _select_relevant_contract_clauses(premise: str, hypothesis: str, max_chars: int = 3800) -> str:
    """Preserves NDA preamble plus top hypothesis-matching paragraphs within 2048-ctx budget."""
    text = str(premise or "").strip()
    if len(text) <= max_chars:
        return text
    paras = [p.strip() for p in re.split(r"\n\s*\n+|\n(?=\d+[\.\)]\s)", text) if p.strip()]
    if len(paras) <= 1:
        head = text[: int(max_chars * 0.65)]
        tail = text[-int(max_chars * 0.30) :]
        return head + "\n...\n" + tail

    hyp_toks = {w for w in _WORD_RE.findall(hypothesis.lower()) if len(w) >= 4}
    preamble = paras[0][:900]
    used_chars = len(preamble)
    chosen: list[tuple[int, str]] = [(0, preamble)]

    scored = []
    for idx in range(1, len(paras)):
        ptoks = set(_WORD_RE.findall(paras[idx].lower()))
        overlap = len(hyp_toks & ptoks)
        # Prefer high overlap, break ties gently toward earlier/concluding clauses
        scored.append((overlap, -idx, idx, paras[idx]))
    scored.sort(reverse=True)

    for _ov, _neg, idx, p in scored:
        snippet = p[:1400]
        if used_chars + len(snippet) + 8 > max_chars:
            if used_chars < max_chars - 200:
                chosen.append((idx, snippet[: max_chars - used_chars - 8]))
            break
        chosen.append((idx, snippet))
        used_chars += len(snippet) + 5

    chosen.sort(key=lambda x: x[0])
    return "\n\n".join(txt for _idx, txt in chosen)


def load_contractnli_candidates(
    snap_dir: Path,
    *,
    train_count: int = 3600,
    val_count: int = 250,
    seed: int = 20261125,
) -> tuple[list[Wave2Candidate], dict[str, int]]:
    import pyarrow.parquet as pq

    cn_dir = snap_dir / "contractnli_b"
    fw = TaskFirewall(n=24)
    for p in (cn_dir / "test.parquet", cn_dir / "validation.parquet"):
        t = pq.read_table(str(p), columns=["premise"])
        for prem in set(t["premise"].to_pylist()):
            fw.add(prem)

    # Verified ClassLabel from schema metadata: ["contradiction", "entailment", "neutral"]
    lbl_to_idx = {0: 1, 1: 0, 2: 2}  # -> options ["Entailment", "Contradiction", "NotMentioned"]
    opts = [
        OptionSpec("Entailment", "Entailment", "The contract explicitly supports or establishes this statement."),
        OptionSpec("Contradiction", "Contradiction", "The contract explicitly contradicts or prohibits this statement."),
        OptionSpec("NotMentioned", "NotMentioned", "The contract does not mention or address this point."),
    ]

    rows = pq.read_table(str(cn_dir / "train.parquet")).to_pylist()
    rng = random.Random(seed)
    by_prem: dict[str, list[dict[str, Any]]] = {}
    blocked = 0
    for r in rows:
        prem = str(r.get("premise") or "")
        if fw.is_blocked(prem):
            blocked += 1
            continue
        by_prem.setdefault(_sha16(prem), []).append(r)

    prem_keys = sorted(by_prem.keys())
    rng.shuffle(prem_keys)
    cands: list[Wave2Candidate] = []
    # Preserve label balance by balancing Contradiction (rarer) + Entailment + NotMentioned
    val_fams = set(prem_keys[: max(1, len(prem_keys) // 12)]) if val_count > 0 else set()
    val_rows: list[Wave2Candidate] = []
    by_lbl_train: dict[int, list[Wave2Candidate]] = {0: [], 1: [], 2: []}

    for pk in prem_keys:
        role = "val" if pk in val_fams else "train"
        for j, r in enumerate(by_prem[pk]):
            lbl = r.get("label")
            if lbl not in lbl_to_idx:
                continue
            gidx = lbl_to_idx[lbl]
            hyp = str(r.get("hypothesis") or "").strip()
            prem_excerpt = _select_relevant_contract_clauses(r["premise"], hyp)
            c = Wave2Candidate(
                row_id=f"cnli:{pk}:{j}",
                family_id=f"cnli:{pk}",
                track="grounded_nli",
                task_name="contractnli",
                source="tasksource/contract-nli/contractnli_b",
                split_role=role,
                state=prem_excerpt,
                question=DecisionQuestion(
                    qid="q",
                    kind="choice",
                    prompt=f"Classify the relationship between the contract and this hypothesis:\n{hyp}",
                    options=opts,
                    target_probs=[],
                ),
                gold_idx=gidx,
            )
            if role == "val":
                if len(val_rows) < val_count:
                    val_rows.append(c)
            else:
                by_lbl_train[gidx].append(c)

    train_rows: list[Wave2Candidate] = []
    for k in (0, 1, 2):
        rng.shuffle(by_lbl_train[k])
    idxs = {0: 0, 1: 0, 2: 0}
    while len(train_rows) < train_count:
        progressed = False
        for k in (1, 0, 2):  # oversample Contradiction naturally via round-robin
            i = idxs[k]
            if i < len(by_lbl_train[k]):
                train_rows.append(by_lbl_train[k][i])
                idxs[k] += 1
                progressed = True
                if len(train_rows) >= train_count:
                    break
        if not progressed:
            break

    cands = val_rows + train_rows
    return cands, {"protected": fw.protected_count, "admitted": len(cands), "blocked": blocked}


def load_hover_candidates(
    snap_dir: Path,
    *,
    train_count: int = 3600,
    val_count: int = 250,
    seed: int = 20261126,
) -> tuple[list[Wave2Candidate], dict[str, int]]:
    fw = TaskFirewall()
    for line in (snap_dir / "test.jsonl").read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        obj = json.loads(line)
        fw.add(_strip_outer_quotes(obj.get("claim", "")))

    raw_rows = [json.loads(l) for l in (snap_dir / "train.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    rng = random.Random(seed)
    rng.shuffle(raw_rows)
    blocked = 0
    seen_claims: set[str] = set()
    by_lbl_train: dict[int, list[Wave2Candidate]] = {0: [], 1: []}
    val_rows: list[Wave2Candidate] = []

    opts = [
        OptionSpec("SUPPORTED", "SUPPORTED", "The claim is fully supported by the supplied evidence."),
        OptionSpec("NOT_SUPPORTED", "NOT_SUPPORTED", "The claim is unsupported or contradicted by the evidence."),
    ]
    for r in raw_rows:
        claim = _strip_outer_quotes(r.get("claim", ""))
        ev = _strip_outer_quotes(r.get("evidence", ""))
        lbl_str = str(r.get("label", "")).strip()
        if not claim or not ev or lbl_str not in ("0", "1"):
            continue
        if fw.is_blocked(claim):
            blocked += 1
            continue
        h = _sha16(claim)
        if h in seen_claims:
            continue
        seen_claims.add(h)
        # Verified parity vs vincentkoc/hover-parquet: in Dzeniks/hover '0'=SUPPORTED, '1'=NOT_SUPPORTED
        gidx = 0 if lbl_str == "0" else 1
        role = "val" if len(val_rows) < val_count and (len(seen_claims) % 15 == 0) else "train"
        c = Wave2Candidate(
            row_id=f"hover:{r.get('id') or h}",
            family_id=f"hover:{_sha16(ev)}",
            track="grounded_nli",
            task_name="hover",
            source="Dzeniks/hover",
            split_role=role,
            state={"claim": claim, "evidence": ev[:3600]},
            question=DecisionQuestion(
                qid="q",
                kind="choice",
                prompt="Is the claim supported by the evidence?",
                options=opts,
                target_probs=[],
            ),
            gold_idx=gidx,
        )
        if role == "val":
            val_rows.append(c)
        else:
            by_lbl_train[gidx].append(c)

    # Ensure strict family disjointness between val_rows and by_lbl_train
    val_fams = {c.family_id for c in val_rows}
    for k in (0, 1):
        by_lbl_train[k] = [c for c in by_lbl_train[k] if c.family_id not in val_fams]
    half = train_count // 2
    train_rows = by_lbl_train[0][:half] + by_lbl_train[1][: (train_count - half)]
    cands = val_rows + train_rows
    return cands, {"protected": fw.protected_count, "admitted": len(cands), "blocked": blocked}


def load_ragtruth_candidates(
    snap_dir: Path,
    *,
    train_count: int = 3600,
    val_count: int = 250,
    seed: int = 20261127,
) -> tuple[list[Wave2Candidate], dict[str, int]]:
    import pyarrow.parquet as pq

    data_dir = snap_dir / "data"
    fw = TaskFirewall(n=12)
    t_test = pq.read_table(str(sorted(data_dir.glob("test-*.parquet"))[0]), columns=["context", "output"])
    for r in t_test.to_pylist():
        fw.add(str(r.get("context") or "") + " " + str(r.get("output") or ""))

    rows = pq.read_table(str(sorted(data_dir.glob("train-*.parquet"))[0])).to_pylist()
    rng = random.Random(seed)
    rng.shuffle(rows)
    blocked = 0
    by_hall: dict[int, list[Wave2Candidate]] = {0: [], 1: []}
    val_rows: list[Wave2Candidate] = []
    opts = [
        OptionSpec("false", "false", "False — all response claims are supported by the context."),
        OptionSpec("true", "true", "True — the response contains unsupported or contradicting content."),
    ]

    for r in rows:
        prompt_str = str(r.get("input_str") or r.get("context") or "").strip()
        resp = str(r.get("output") or "").strip()
        if not prompt_str or not resp:
            continue
        if fw.is_blocked(str(r.get("context") or "") + " " + resp):
            blocked += 1
            continue
        hall_flag = 0 if str(r.get("hallucination_labels") or "[]").strip() in ("[]", "") else 1
        fam = f"rag:{_sha16(prompt_str[:400])}"
        role = "val" if len(val_rows) < val_count and (len(by_hall[0]) + len(by_hall[1])) % 20 == 0 else "train"
        c = Wave2Candidate(
            row_id=f"rag:{r.get('id') or len(by_hall[0]) + len(by_hall[1])}",
            family_id=fam,
            track="grounded_nli",
            task_name="ragtruth",
            source="wandb/RAGTruth-processed",
            split_role=role,
            state={"prompt": prompt_str[:3200], "response": resp[:1200]},
            question=DecisionQuestion(
                qid="q",
                kind="noul",
                prompt="The response contains content that is not supported by the context in the prompt.",
                options=opts,
                target_probs=[],
            ),
            gold_idx=hall_flag,  # 0=false (grounded), 1=true (hallucinated)
        )
        if role == "val":
            val_rows.append(c)
        else:
            by_hall[hall_flag].append(c)

    val_fams = {c.family_id for c in val_rows}
    for k in (0, 1):
        by_hall[k] = [c for c in by_hall[k] if c.family_id not in val_fams]
    half = train_count // 2
    train_rows = by_hall[0][:half] + by_hall[1][: (train_count - half)]
    cands = val_rows + train_rows
    return cands, {"protected": fw.protected_count, "admitted": len(cands), "blocked": blocked}


def load_anli_candidates(
    snap_dir: Path,
    *,
    train_count: int = 3600,
    val_count: int = 250,
    seed: int = 20261128,
) -> tuple[list[Wave2Candidate], dict[str, int]]:
    import pyarrow.parquet as pq

    pt_dir = snap_dir / "plain_text"
    fw = TaskFirewall()
    for p in sorted(pt_dir.glob("test_*.parquet")) + sorted(pt_dir.glob("dev_*.parquet")):
        t = pq.read_table(str(p), columns=["premise", "hypothesis"])
        for r in t.to_pylist():
            fw.add(str(r["premise"]) + " " + str(r["hypothesis"]))

    rows = []
    for p in sorted(pt_dir.glob("train_*.parquet")):
        rows.extend(pq.read_table(str(p), columns=["uid", "premise", "hypothesis", "label"]).to_pylist())

    rng = random.Random(seed)
    rng.shuffle(rows)
    opts = [
        OptionSpec("A", "A", "Entailment"),
        OptionSpec("B", "B", "Neutral"),
        OptionSpec("C", "C", "Contradiction"),
    ]
    blocked = 0
    val_rows: list[Wave2Candidate] = []
    by_lbl: dict[int, list[Wave2Candidate]] = {0: [], 1: [], 2: []}
    for r in rows:
        lbl = r.get("label")
        if lbl not in (0, 1, 2):
            continue
        p_txt = str(r["premise"] or "").strip()
        h_txt = str(r["hypothesis"] or "").strip()
        if fw.is_blocked(p_txt + " " + h_txt):
            blocked += 1
            continue
        fam = f"anli:{_sha16(p_txt)}"
        role = "val" if len(val_rows) < val_count and (len(by_lbl[0]) + len(by_lbl[1]) + len(by_lbl[2])) % 30 == 0 else "train"
        c = Wave2Candidate(
            row_id=f"anli:{r.get('uid') or _sha16(p_txt + h_txt)}",
            family_id=fam,
            track="grounded_nli",
            task_name="anli",
            source="facebook/anli",
            split_role=role,
            state={},
            question=DecisionQuestion(
                qid="q",
                kind="choice",
                prompt=f"Classify the relationship between the premise and hypothesis.\nPremise: {p_txt}\nHypothesis: {h_txt}",
                options=opts,
                target_probs=[],
            ),
            gold_idx=int(lbl),
        )
        if role == "val":
            val_rows.append(c)
        else:
            by_lbl[int(lbl)].append(c)
        if len(val_rows) >= val_count and all(len(v) >= train_count // 3 + 50 for v in by_lbl.values()):
            break

    val_fams = {c.family_id for c in val_rows}
    train_rows: list[Wave2Candidate] = []
    per = train_count // 3
    for k in (0, 1, 2):
        clean_k = [c for c in by_lbl[k] if c.family_id not in val_fams]
        train_rows.extend(clean_k[: (per if k < 2 else train_count - 2 * per)])
    cands = val_rows + train_rows
    return cands, {"protected": fw.protected_count, "admitted": len(cands), "blocked": blocked}


# -----------------------------------------------------------------------------
# Track 2C: Language Nuance, Extraction & Reasoning (`hellaswag`, `winogrande`, `acos_absa`, `stance`, `isarcasm`)
# -----------------------------------------------------------------------------

def load_hellaswag_candidates(
    snap_dir: Path,
    *,
    train_count: int = 4000,
    val_count: int = 250,
    seed: int = 20261129,
) -> tuple[list[Wave2Candidate], dict[str, int]]:
    import pyarrow.parquet as pq

    data_dir = snap_dir / "data"
    fw = TaskFirewall(n=12)
    for p in sorted(data_dir.glob("test-*.parquet")) + sorted(data_dir.glob("validation-*.parquet")):
        for txt in pq.read_table(str(p), columns=["ctx"]).to_pylist():
            fw.add(txt.get("ctx", ""))

    rows = pq.read_table(str(sorted(data_dir.glob("train-*.parquet"))[0])).to_pylist()
    rng = random.Random(seed)
    rng.shuffle(rows)
    blocked = 0
    val_rows: list[Wave2Candidate] = []
    train_rows: list[Wave2Candidate] = []
    letters = ["A", "B", "C", "D"]
    for r in rows:
        ctx = str(r.get("ctx") or "").strip()
        ends = _maybe_seq(r.get("endings"))
        lbl_s = str(r.get("label") or "").strip()
        if not ctx or len(ends) != 4 or lbl_s not in ("0", "1", "2", "3"):
            continue
        if fw.is_blocked(ctx):
            blocked += 1
            continue
        role = "val" if len(val_rows) < val_count else "train"
        if role == "train" and len(train_rows) >= train_count:
            break
        c = Wave2Candidate(
            row_id=f"hs:{r.get('source_id') or r.get('ind')}",
            family_id=f"hs:{r.get('source_id') or _sha16(ctx)}",
            track="language_reasoning",
            task_name="hellaswag",
            source="Rowan/hellaswag",
            split_role=role,
            state={},
            question=DecisionQuestion(
                qid="q",
                kind="choice",
                prompt=f"Which continuation is most plausible?\n{ctx}",
                options=[OptionSpec(l, l, str(e).strip()) for l, e in zip(letters, ends)],
                target_probs=[],
            ),
            gold_idx=int(lbl_s),
        )
        if role == "val":
            val_rows.append(c)
        else:
            train_rows.append(c)

    val_fams = {c.family_id for c in val_rows}
    train_rows = [c for c in train_rows if c.family_id not in val_fams]
    return val_rows + train_rows, {"protected": fw.protected_count, "admitted": len(val_rows) + len(train_rows), "blocked": blocked}


def load_winogrande_candidates(
    snap_dir: Path,
    *,
    train_count: int = 3500,
    val_count: int = 250,
    seed: int = 20261130,
) -> tuple[list[Wave2Candidate], dict[str, int]]:
    import pyarrow.parquet as pq

    sub = snap_dir / "winogrande_debiased"
    fw = TaskFirewall()
    for p in sorted(sub.glob("test-*.parquet")) + sorted(sub.glob("validation-*.parquet")):
        for r in pq.read_table(str(p), columns=["sentence"]).to_pylist():
            fw.add(r.get("sentence", ""))

    rows = pq.read_table(str(sorted(sub.glob("train-*.parquet"))[0])).to_pylist()
    rng = random.Random(seed)
    rng.shuffle(rows)
    blocked = 0
    val_rows: list[Wave2Candidate] = []
    train_rows: list[Wave2Candidate] = []
    for i, r in enumerate(rows):
        sent = str(r.get("sentence") or "").strip()
        o1, o2 = str(r.get("option1") or "").strip(), str(r.get("option2") or "").strip()
        ans = str(r.get("answer") or "").strip()
        if not sent or not o1 or not o2 or ans not in ("1", "2"):
            continue
        if fw.is_blocked(sent):
            blocked += 1
            continue
        role = "val" if len(val_rows) < val_count else "train"
        if role == "train" and len(train_rows) >= train_count:
            break
        c = Wave2Candidate(
            row_id=f"wg:{i}",
            family_id=f"wg:{_sha16(sent)}",
            track="language_reasoning",
            task_name="winogrande",
            source="allenai/winogrande/debiased",
            split_role=role,
            state={},
            question=DecisionQuestion(
                qid="q",
                kind="choice",
                prompt=f"Which option correctly fills the blank?\n{sent}",
                options=[OptionSpec("A", "A", o1), OptionSpec("B", "B", o2)],
                target_probs=[],
            ),
            gold_idx=0 if ans == "1" else 1,
        )
        if role == "val":
            val_rows.append(c)
        else:
            train_rows.append(c)
    val_fams = {c.family_id for c in val_rows}
    train_rows = [c for c in train_rows if c.family_id not in val_fams]
    return val_rows + train_rows, {"protected": fw.protected_count, "admitted": len(val_rows) + len(train_rows), "blocked": blocked}


def load_acos_absa_candidates(
    rest_snap: Path,
    lap_snap: Path,
    *,
    train_count: int = 3600,
    val_count: int = 250,
    seed: int = 20261131,
) -> tuple[list[Wave2Candidate], dict[str, int]]:
    """Builds 3:1 negative-heavy aspect/sentiment verification matching sparse ACOS decisions."""
    import pyarrow.parquet as pq

    fw = TaskFirewall()
    train_by_domain: dict[str, list[dict[str, Any]]] = {"restaurants": [], "laptops": []}
    for dom, snap in (("restaurants", rest_snap), ("laptops", lap_snap)):
        t_test = pq.read_table(str(sorted((snap / "data").glob("test-*.parquet"))[0]), columns=["text"])
        for x in set(t_test["text"].to_pylist()):
            fw.add(x)
        train_by_domain[dom] = pq.read_table(str(sorted((snap / "data").glob("train-*.parquet"))[0])).to_pylist()

    rng = random.Random(seed)
    blocked = 0
    cands: list[Wave2Candidate] = []
    opts = [
        OptionSpec("no", "no", "No — this review does not express that aspect and sentiment."),
        OptionSpec("yes", "yes", "Yes — this review expresses that aspect with that sentiment."),
    ]
    all_polarities = ("positive", "negative", "neutral")

    grouped_items: list[tuple[str, str, str, list[tuple[str, str]]]] = []
    domain_aspects: dict[str, list[str]] = {}
    for dom, rows in train_by_domain.items():
        by_text: dict[str, list[tuple[str, str]]] = {}
        spans_dom: set[str] = set()
        for r in rows:
            txt = str(r.get("text") or "").strip()
            sp = str(r.get("span") or "").strip().lower()
            lbl = str(r.get("label") or "").strip().lower()
            if not txt or not sp or lbl not in all_polarities:
                continue
            if fw.is_blocked(txt):
                blocked += 1
                continue
            by_text.setdefault(txt, []).append((sp, lbl))
            spans_dom.add(sp)
        domain_aspects[dom] = sorted(spans_dom)
        for txt, pairs in by_text.items():
            grouped_items.append((dom, _sha16(txt), txt, pairs))

    rng.shuffle(grouped_items)
    for g_idx, (dom, h, txt, pos_pairs) in enumerate(grouped_items):
        fam = f"acos:{h}"
        role = "val" if sum(1 for c in cands if c.split_role == "val") < val_count else "train"
        if role == "train" and sum(1 for c in cands if c.split_role == "train") >= train_count:
            break

        sp0, pol0 = pos_pairs[0]
        present_set = {(s.lower(), p.lower()) for s, p in pos_pairs}
        present_spans = {s.lower() for s, _ in pos_pairs}

        # 1 Positive + 3 Hard Negatives (1 wrong polarity on true span + 2 absent spans -> 3:1 neg:pos)
        probes: list[tuple[str, str, int]] = [(sp0.upper(), pol0, 1)]
        wrong_pol = rng.choice([p for p in all_polarities if p != pol0])
        probes.append((sp0.upper(), wrong_pol, 0))
        absent_pool = [s for s in domain_aspects[dom] if s not in present_spans]
        for neg_s in rng.sample(absent_pool, k=min(2, len(absent_pool))):
            neg_p = rng.choice(all_polarities)
            if (neg_s, neg_p) not in present_set:
                probes.append((neg_s.upper(), neg_p, 0))

        for k, (asp, pol, gold_idx) in enumerate(probes):
            pair_code = f"{asp}#{pol.upper()}"
            cands.append(
                Wave2Candidate(
                    row_id=f"acos:{h}:{k}",
                    family_id=fam,
                    track="language_reasoning",
                    task_name="acos_absa",
                    source=f"tomaarsen/setfit-absa-{dom}",
                    split_role=role,
                    state={"review": txt, "task": "aspect_category_sentiment_verification"},
                    question=DecisionQuestion(
                        qid="q",
                        kind="choice",
                        prompt=(
                            f"Given the review below, decide whether it expresses the aspect-sentiment pair "
                            f"({pair_code})."
                        ),
                        options=opts,
                        target_probs=[],
                    ),
                    gold_idx=gold_idx,
                )
            )
    return cands, {"protected": fw.protected_count, "admitted": len(cands), "blocked": blocked}


def _parse_task209_topic_arg(raw_input: str) -> tuple[str, str] | None:
    m = re.search(r"Now complete the following example\s*-\s*Input:\s*Topic:\s*(.+?)\n\s*Argument:\s*(.+?)\n\s*Output:", raw_input, re.DOTALL)
    if not m:
        return None
    return m.group(1).strip(), m.group(2).strip()


def load_stance_candidates(
    snap_dir: Path,
    *,
    train_count: int = 1220,
    val_count: int = 120,
    seed: int = 20261132,
) -> tuple[list[Wave2Candidate], dict[str, int]]:
    import pyarrow.parquet as pq

    data_dir = snap_dir / "data"
    fw = TaskFirewall()
    for p in sorted(data_dir.glob("test-*.parquet")) + sorted(data_dir.glob("valid-*.parquet")):
        for r in pq.read_table(str(p), columns=["input"]).to_pylist():
            parsed = _parse_task209_topic_arg(str(r["input"]))
            if parsed:
                fw.add(parsed[1])

    rows = pq.read_table(str(sorted(data_dir.glob("train-*.parquet"))[0])).to_pylist()
    rng = random.Random(seed)
    rng.shuffle(rows)
    opts = [
        OptionSpec("A", "A", "Pro / In favor"),
        OptionSpec("B", "B", "Con / Against"),
        OptionSpec("C", "C", "Neutral / Neither"),
    ]
    lbl_map = {"in favor": 0, "against": 1, "neutral": 2}
    blocked = 0
    val_rows: list[Wave2Candidate] = []
    train_rows: list[Wave2Candidate] = []
    for r in rows:
        parsed = _parse_task209_topic_arg(str(r.get("input") or ""))
        if not parsed:
            continue
        topic, post = parsed
        if fw.is_blocked(post):
            blocked += 1
            continue
        out_v = r.get("output")
        lbl_str = (out_v[0] if isinstance(out_v, list) and out_v else str(out_v)).strip().lower()
        if lbl_str not in lbl_map:
            continue
        role = "val" if len(val_rows) < val_count else "train"
        if role == "train" and len(train_rows) >= train_count:
            break
        c = Wave2Candidate(
            row_id=f"stance:{r.get('id') or _sha16(post)}",
            family_id=f"stance:{_sha16(topic + '::' + post)}",
            track="language_reasoning",
            task_name="stance",
            source="Lots-of-LoRAs/task209_stance",
            split_role=role,
            state={},
            question=DecisionQuestion(
                qid="q",
                kind="choice",
                prompt=f"What is the author's stance toward the topic?\nTopic: {topic}\nPost: {post}",
                options=opts,
                target_probs=[],
            ),
            gold_idx=lbl_map[lbl_str],
        )
        if role == "val":
            val_rows.append(c)
        else:
            train_rows.append(c)

    val_fams = {c.family_id for c in val_rows}
    train_rows = [c for c in train_rows if c.family_id not in val_fams]
    return val_rows + train_rows, {"protected": fw.protected_count, "admitted": len(val_rows) + len(train_rows), "blocked": blocked}


def _read_json_or_jsonl(path: Path) -> list[dict[str, Any]]:
    raw = path.read_text(encoding="utf-8", errors="ignore").strip()
    if not raw:
        return []
    if raw.startswith("["):
        return json.loads(raw)
    return [json.loads(l) for l in raw.splitlines() if l.strip()]


def load_isarcasm_candidates(
    snap_dir: Path,
    *,
    train_count: int = 2400,
    val_count: int = 200,
    seed: int = 20261133,
) -> tuple[list[Wave2Candidate], dict[str, int]]:
    fw = TaskFirewall()
    for fname in ("test.json", "validation.json", "custom_test.json"):
        p = snap_dir / fname
        if p.is_file():
            for r in _read_json_or_jsonl(p):
                fw.add(r.get("sentence", ""))

    rows = _read_json_or_jsonl(snap_dir / "train.json")
    rng = random.Random(seed)
    rng.shuffle(rows)
    opts = [OptionSpec("no", "no", "No — literal / non-sarcastic"), OptionSpec("yes", "yes", "Yes — intended sarcastically")]
    blocked = 0
    val_rows: list[Wave2Candidate] = []
    by_lbl: dict[int, list[Wave2Candidate]] = {0: [], 1: []}

    for r in rows:
        sent = str(r.get("sentence") or "").strip()
        lbl = str(r.get("sentiment") or "").strip()
        if not sent or lbl not in ("0", "1"):
            continue
        if fw.is_blocked(sent):
            blocked += 1
            continue
        gidx = int(lbl)
        role = "val" if len(val_rows) < val_count and (len(by_lbl[0]) + len(by_lbl[1])) % 12 == 0 else "train"
        c = Wave2Candidate(
            row_id=f"isarc:{_sha16(sent)}",
            family_id=f"isarc:{_sha16(sent)}",
            track="language_reasoning",
            task_name="isarcasm",
            source="viethq1906/isarcasm_2022_taskA_En",
            split_role=role,
            state=sent,
            question=DecisionQuestion(
                qid="q",
                kind="choice",
                prompt="Is this text intended to be sarcastic?",
                options=opts,
                target_probs=[],
            ),
            gold_idx=gidx,
        )
        if role == "val":
            val_rows.append(c)
        else:
            by_lbl[gidx].append(c)

    # Upsample sarcastic class mildly or balance cleanly (train has 780 pos vs 2341 neg)
    val_fams = {c.family_id for c in val_rows}
    c0 = [c for c in by_lbl[0] if c.family_id not in val_fams]
    c1 = [c for c in by_lbl[1] if c.family_id not in val_fams]
    n_neg = min(len(c0), max(len(c1) * 2, train_count - len(c1)))
    train_rows = c1 + c0[:n_neg]
    return val_rows + train_rows[:train_count], {"protected": fw.protected_count, "admitted": len(val_rows) + min(train_count, len(train_rows)), "blocked": blocked}


# -----------------------------------------------------------------------------
# Unified Wave 2 Pack Builder, Scorer, & Parquet Sealer
# -----------------------------------------------------------------------------

def assemble_wave2_track_candidates(
    track: str,
    *,
    pilot_per_task: int = 0,
    seed: int = 20261120,
) -> tuple[list[Wave2Candidate], dict[str, Any]]:
    """Downloads pinned HF datasets for `track` (`arts`|`grounded_nli`|`language_reasoning`) & builds candidates."""
    from huggingface_hub import snapshot_download

    all_cands: list[Wave2Candidate] = []
    task_stats: dict[str, Any] = {}

    def _cap(train_n: int, val_n: int) -> tuple[int, int]:
        if pilot_per_task > 0:
            return pilot_per_task, 0
        return train_n, val_n

    if track == "arts":
        ny_snap = Path(snapshot_download("jmhessel/newyorker_caption_contest", repo_type="dataset", allow_patterns=["matching/*.parquet"]))
        hm_snap = Path(snapshot_download("tasksource/humicroedit", repo_type="dataset", allow_patterns=["subtask-2/*.parquet"]))
        hab_snap = Path(snapshot_download("mjang01011/cs329x-habermas-dataset", repo_type="dataset", allow_patterns=["data/*.parquet"]))
        lim_snap = Path(snapshot_download("Yorth/limerick-topic-train", repo_type="dataset", allow_patterns=["data/*.parquet"]))
        lim_pq = sorted((lim_snap / "data").glob("*.parquet"))[0]

        tr, va = _cap(3500, 250)
        c, st = generate_bpomp_limerick_candidates(lim_pq, train_count=tr, val_count=va, seed=seed)
        all_cands.extend(c); task_stats["bpomp"] = st

        tr, va = _cap(3800, 250)
        c, st = load_new_yorker_candidates(ny_snap, train_count=tr, val_count=va, seed=seed)
        all_cands.extend(c); task_stats["new_yorker"] = st

        tr, va = _cap(3000, 200)
        c, st = load_humicroedit_candidates(hm_snap, train_count=tr, val_count=va, seed=seed)
        all_cands.extend(c); task_stats["humicroedit"] = st

        tr, va = _cap(800, 60)
        c, st = load_habermas_candidates(hab_snap, train_count=tr, val_count=va, seed=seed)
        all_cands.extend(c); task_stats["habermas"] = st

        tr, va = _cap(2400, 200)
        c, st = generate_cfcolor_candidates(train_count=tr, val_count=va, seed=seed)
        all_cands.extend(c); task_stats["cfcolor"] = st

    elif track == "grounded_nli":
        cn_snap = Path(snapshot_download("tasksource/contract-nli", repo_type="dataset", allow_patterns=["contractnli_b/*.parquet"]))
        hv_snap = Path(snapshot_download("Dzeniks/hover", repo_type="dataset", allow_patterns=["*.jsonl"]))
        rag_snap = Path(snapshot_download("wandb/RAGTruth-processed", repo_type="dataset", allow_patterns=["data/*.parquet"]))
        anli_snap = Path(snapshot_download("facebook/anli", repo_type="dataset", allow_patterns=["plain_text/*.parquet"]))

        tr, va = _cap(3600, 250)
        c, st = load_contractnli_candidates(cn_snap, train_count=tr, val_count=va, seed=seed)
        all_cands.extend(c); task_stats["contractnli"] = st

        tr, va = _cap(3600, 250)
        c, st = load_hover_candidates(hv_snap, train_count=tr, val_count=va, seed=seed)
        all_cands.extend(c); task_stats["hover"] = st

        tr, va = _cap(3600, 250)
        c, st = load_ragtruth_candidates(rag_snap, train_count=tr, val_count=va, seed=seed)
        all_cands.extend(c); task_stats["ragtruth"] = st

        tr, va = _cap(3600, 250)
        c, st = load_anli_candidates(anli_snap, train_count=tr, val_count=va, seed=seed)
        all_cands.extend(c); task_stats["anli"] = st

    elif track == "language_reasoning":
        hs_snap = Path(snapshot_download("Rowan/hellaswag", repo_type="dataset", allow_patterns=["data/*.parquet"]))
        wg_snap = Path(snapshot_download("allenai/winogrande", repo_type="dataset", allow_patterns=["winogrande_debiased/*.parquet"]))
        rest_snap = Path(snapshot_download("tomaarsen/setfit-absa-semeval-restaurants", repo_type="dataset", allow_patterns=["data/*.parquet"]))
        lap_snap = Path(snapshot_download("tomaarsen/setfit-absa-semeval-laptops", repo_type="dataset", allow_patterns=["data/*.parquet"]))
        st_snap = Path(snapshot_download("Lots-of-LoRAs/task209_stancedetection_classification", repo_type="dataset", allow_patterns=["data/*.parquet"]))
        is_snap = Path(snapshot_download("viethq1906/isarcasm_2022_taskA_En", repo_type="dataset", allow_patterns=["*.json"]))

        tr, va = _cap(4000, 250)
        c, st = load_hellaswag_candidates(hs_snap, train_count=tr, val_count=va, seed=seed)
        all_cands.extend(c); task_stats["hellaswag"] = st

        tr, va = _cap(3600, 250)
        c, st = load_winogrande_candidates(wg_snap, train_count=tr, val_count=va, seed=seed)
        all_cands.extend(c); task_stats["winogrande"] = st

        tr, va = _cap(3600, 250)
        c, st = load_acos_absa_candidates(rest_snap, lap_snap, train_count=tr, val_count=va, seed=seed)
        all_cands.extend(c); task_stats["acos_absa"] = st

        tr, va = _cap(1220, 120)
        c, st = load_stance_candidates(st_snap, train_count=tr, val_count=va, seed=seed)
        all_cands.extend(c); task_stats["stance"] = st

        tr, va = _cap(2400, 200)
        c, st = load_isarcasm_candidates(is_snap, train_count=tr, val_count=va, seed=seed)
        all_cands.extend(c); task_stats["isarcasm"] = st

    else:
        raise ValueError(f"Unknown Wave 2 track '{track}' (expected arts|grounded_nli|language_reasoning)")

    return all_cands, task_stats


async def score_wave2_candidates_async(
    candidates: Sequence[Wave2Candidate],
    *,
    primary: _BaseDecisionTeacher,
    secondary: _BaseDecisionTeacher | None = None,
    secondary_fraction: float = 0.15,
    secondary_weight: float = 0.40,
    blend_mode: str = "linear",
    primary_concurrency: int = 20,
    secondary_concurrency: int = 8,
    gold_anchor_weight_on_disagree: float = 0.50,
    progress_callback: Callable[[int, int], None] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    pool = MultiDecisionTeacherPool(
        primary=primary,
        secondary=secondary,
        secondary_weight=secondary_weight,
        blend_mode=blend_mode,
    )
    prim_sem = asyncio.Semaphore(max(1, int(primary_concurrency)))
    sec_sem = asyncio.Semaphore(max(1, int(secondary_concurrency)))

    total = len(candidates)
    done_cnt = 0

    async def _one(idx: int, cand: Wave2Candidate):
        nonlocal done_cnt
        use_sec = False
        if secondary is not None and secondary_fraction > 0.0:
            if secondary_fraction >= 1.0 or ((idx % 100) < int(round(secondary_fraction * 100))):
                use_sec = True
        try:
            pooled, raw_resps = await pool.score_item_async(
                cand.state,
                [cand.question],
                primary_sem=prim_sem,
                secondary_sem=sec_sem,
                use_secondary=use_sec,
            )
            err = None
        except Exception as exc:  # pragma: no cover
            pooled, raw_resps = {}, []
            err = f"{type(exc).__name__}: {exc}"
        done_cnt += 1
        if progress_callback and (done_cnt % 150 == 0 or done_cnt == total):
            progress_callback(done_cnt, total)
        return cand, pooled, raw_resps, err

    try:
        results = await asyncio.gather(*(_one(i, c) for i, c in enumerate(candidates)))
    finally:
        primary.close()
        if secondary is not None:
            secondary.close()

    parquet_rows: list[dict[str, Any]] = []
    quarantined = 0
    errors = 0
    by_task: dict[str, dict[str, Any]] = {}
    dual_total = 0
    dual_agree = 0
    jsd_vals: list[float] = []
    usage_by_teacher: dict[str, dict[str, float]] = {}

    for cand, pooled, raw_resps, err in results:
        for resp in raw_resps:
            u = usage_by_teacher.setdefault(
                resp.teacher_name,
                {"requests": 0, "input_tokens": 0, "cached_tokens": 0, "output_tokens": 0, "cost_usd": 0.0, "latency_ms_sum": 0.0},
            )
            u["requests"] += 1
            u["input_tokens"] += int(resp.usage.get("input_tokens") or 0)
            u["cached_tokens"] += int(resp.usage.get("cached_tokens") or 0)
            u["output_tokens"] += int(resp.usage.get("output_tokens") or 0)
            u["cost_usd"] += float(resp.estimated_cost_usd)
            u["latency_ms_sum"] += float(resp.latency_ms)

        ts = by_task.setdefault(cand.task_name, {"total": 0, "admitted": 0, "teacher_gold_ok": 0, "quarantined": 0})
        ts["total"] += 1
        q = cand.question
        res = pooled.get(q.qid)
        if err is not None or res is None or not res.eligible:
            quarantined += 1
            if err is not None:
                errors += 1
            ts["quarantined"] += 1
            continue

        if len(res.teacher_answers) >= 2:
            dual_total += 1
            if res.agreement:
                dual_agree += 1
            jsd_vals.append(res.epistemic_jsd)

        probs = list(res.probs)
        match = int(np.argmax(probs)) == int(cand.gold_idx)
        ts["admitted"] += 1
        ts["teacher_gold_ok"] += int(match)

        if cand.split_role == "val":
            probs = [1.0 if i == cand.gold_idx else 0.0 for i in range(len(q.options))]
        elif not match and gold_anchor_weight_on_disagree > 0.0:
            probs = _blend_with_gold_anchor(probs, cand.gold_idx, gold_anchor_weight_on_disagree)

        q_dict = {
            q.qid: {
                "type": q.kind,
                "instructions": q.prompt,
                "criteria": {opt.id: opt.description for opt in q.options},
            }
        }
        if q.kind == "noul":
            g_dict = {q.qid: {"noul": round(float(probs[1]), 6)}}
        else:
            g_dict = {
                q.qid: {
                    "probabilities": {opt.id: round(float(p), 6) for opt, p in zip(q.options, probs)}
                }
            }

        parquet_rows.append(
            {
                "id": cand.row_id,
                "source_family": cand.family_id,
                "source": cand.source,
                "workflow": f"wave2_{cand.track}",
                "split_role": cand.split_role,
                "task_name": cand.task_name,
                "state": render_state_lean_start(cand.state),
                "questions": json.dumps(q_dict, ensure_ascii=False),
                "gold": json.dumps(g_dict, ensure_ascii=False),
            }
        )

    for _tname, u in usage_by_teacher.items():
        reqs = max(1, int(u["requests"]))
        u["mean_latency_ms"] = round(float(u["latency_ms_sum"]) / reqs, 2)
        del u["latency_ms_sum"]
        u["cost_usd"] = round(float(u["cost_usd"]), 5)

    per_task_acc = {
        t: {
            **v,
            "teacher_gold_acc": round(v["teacher_gold_ok"] / max(1, v["admitted"]), 4),
        }
        for t, v in by_task.items()
    }
    total_admitted = sum(v["admitted"] for v in by_task.values())
    total_ok = sum(v["teacher_gold_ok"] for v in by_task.values())

    summary = {
        "candidates_total": total,
        "admitted_rows": len(parquet_rows),
        "quarantined_or_error_items": quarantined,
        "http_or_parse_errors": errors,
        "overall_teacher_gold_accuracy": round(total_ok / max(1, total_admitted), 4),
        "per_task": per_task_acc,
        "dual_teacher_questions": dual_total,
        "dual_teacher_argmax_agreement": round(dual_agree / max(1, dual_total), 4) if dual_total else None,
        "dual_teacher_mean_jsd": round(float(sum(jsd_vals) / len(jsd_vals)), 5) if jsd_vals else None,
        "total_cost_usd": round(sum(u["cost_usd"] for u in usage_by_teacher.values()), 5),
        "usage_by_teacher": usage_by_teacher,
    }
    return parquet_rows, summary


def write_wave2_parquet_pack(
    parquet_rows: Sequence[Mapping[str, Any]],
    *,
    track: str,
    out_dir: str | Path,
    task_stats: Mapping[str, Any],
    teacher_stats: Mapping[str, Any],
    teacher_mode: str,
) -> dict[str, Any]:
    import pyarrow as pa
    import pyarrow.parquet as pq

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    train_rows = [r for r in parquet_rows if r["split_role"] == "train"]
    val_rows = [r for r in parquet_rows if r["split_role"] == "val"]

    train_fams = {r["source_family"] for r in train_rows}
    val_fams = {r["source_family"] for r in val_rows}
    overlap = train_fams & val_fams
    if overlap:
        raise RuntimeError(f"Wave 2 split lock violation on '{track}': {len(overlap)} overlapping families.")

    cols = ("id", "source_family", "source", "workflow", "state", "questions", "gold")
    files_written: dict[str, Any] = {}
    for split_name, rows in ((f"{track}_train.parquet", train_rows), (f"{track}_val.parquet", val_rows)):
        fpath = out / split_name
        table = pa.table({c: [r[c] for r in rows] for c in cols})
        pq.write_table(table, str(fpath), compression="zstd")
        digest = hashlib.sha256(fpath.read_bytes()).hexdigest()
        files_written[split_name] = {
            "rows": len(rows),
            "bytes": fpath.stat().st_size,
            "sha256": digest,
            "task_counts": dict(Counter(r["task_name"] for r in rows)),
        }

    seal_hasher = hashlib.sha256()
    for name in sorted(files_written.keys()):
        seal_hasher.update(f"{name}:{files_written[name]['sha256']}\n".encode("utf-8"))

    manifest = {
        "turn_id": f"flywheel_turn002_{track}",
        "track": track,
        "render_format": "lean_start",
        "teacher_mode": teacher_mode,
        "seal_sha256": seal_hasher.hexdigest(),
        "source_build_stats": dict(task_stats),
        "teacher_stats": dict(teacher_stats),
        "files": files_written,
    }
    (out / "turn_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest
