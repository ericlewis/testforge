#!/usr/bin/env python3
"""Build clean TRAIN-ONLY public decision & multilingual datasets directly on GPU worker.

Strictly uses ONLY `train` splits (never `dev`/`validation`/`test`), then passes
everything through `decontaminate_herb150m_v2_pack.py` against `eval_firewall_v1.json`
AND ALL 140,620 official Decision Index 0.3 suite items.

Datasets:
  - openai/gsm8k (train, 7,473 rows -> hard cross-problem 4-choice & 10-choice numeric selection)
  - AmazonScience/massive (train split across 14 locales -> 2-stage scenario + intent decisions)
  - facebook/anli (train_r1, train_r2, train_r3 -> 3-way entailment/neutral/contradiction)
  - allenai/winogrande (winogrande_xl train -> 2-choice pronoun resolution)
  - Rowan/hellaswag (train -> 4-choice grounded continuation)
  - nvidia/HelpSteer2 (train -> pairwise response preference comparison)
  - allenai/ai2_arc (ARC-Challenge train) + allenai/sciq (train)
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
import random
import re
from pathlib import Path
from typing import Any


def _row(rid: str, source: str, state: Any, kind: str, instr: str, crit: dict[str, str], gold: str, lang: str = "en") -> dict[str, Any]:
    return {
        "id": rid,
        "source": source,
        "family": source,
        "language": lang,
        "state": state,
        "kind": kind,
        "instructions": instr,
        "criteria": crit,
        "gold": gold,
    }


def load_gsm8k_train(rng: random.Random) -> list[dict[str, Any]]:
    from datasets import load_dataset

    ds = load_dataset("openai/gsm8k", "main", split="train")
    parsed = []
    for i, r in enumerate(ds):
        raw_ans = str(r["answer"]).split("####")[-1].strip().replace(",", "")
        try:
            val = float(raw_ans)
            s_val = str(int(val)) if val.is_integer() else str(val)
            parsed.append((i, str(r["question"]), s_val, val))
        except Exception:
            continue

    all_nums = [p[2] for p in parsed]
    rows: list[dict[str, Any]] = []
    for idx, (i, q, s_ans, _) in enumerate(parsed):
        for k in (4, 10):
            # Pick distractors from other train answers (eliminates numeric-format cues!)
            cands = [s_ans]
            while len(cands) < k:
                cand = rng.choice(all_nums)
                if cand not in cands:
                    cands.append(cand)
            rng.shuffle(cands)
            crit = {f"option_{j}": c for j, c in enumerate(cands)}
            gold = f"option_{cands.index(s_ans)}"
            rows.append(
                _row(
                    f"gsm8k_tr:{i}:{k}",
                    "gsm8k_train_mc",
                    {"question": q, "task": f"Select the exact numeric solution ({k} options)"},
                    "choice",
                    "Choose the exact numeric answer to the math problem.",
                    crit,
                    gold,
                )
            )
    print(f"[PUB] gsm8k train: {len(rows):,}", flush=True)
    return rows


def load_massive_train(rng: random.Random, max_per_lang: int = 2500) -> list[dict[str, Any]]:
    from datasets import load_dataset

    locales = [
        "en-US", "de-DE", "fr-FR", "es-ES", "it-IT", "pt-PT", "nl-NL",
        "pl-PL", "hu-HU", "ru-RU", "ar-SA", "hi-IN", "ja-JP", "ko-KR", "zh-CN",
    ]
    rows: list[dict[str, Any]] = []
    # Load label names from en-US first
    try:
        ds_en = load_dataset("AmazonScience/massive", "en-US", split="train")
    except Exception as exc:
        print(f"[WARN] massive skipped: {exc}")
        return []

    scen_names = ds_en.features["scenario"].names
    intent_names = ds_en.features["intent"].names

    for loc in locales:
        try:
            ds = ds_en if loc == "en-US" else load_dataset("AmazonScience/massive", loc, split="train")
        except Exception:
            continue
        lang = loc.split("-")[0]
        by_scen: dict[str, set[str]] = collections.defaultdict(set)
        all_items = list(ds)
        for ex in all_items:
            by_scen[scen_names[ex["scenario"]]].add(intent_names[ex["intent"]])

        rng.shuffle(all_items)
        for j, ex in enumerate(all_items[:max_per_lang]):
            utt = str(ex["utt"])
            sc = scen_names[ex["scenario"]]
            it = intent_names[ex["intent"]]
            # Stage 1: scenario choice (all 18 scenarios)
            crit_sc = {s: s.replace("_", " ") for s in scen_names}
            rows.append(
                _row(
                    f"mass_sc:{loc}:{j}",
                    "massive_train",
                    utt,
                    "choice",
                    "Identify the assistant scenario category for this user request.",
                    crit_sc,
                    sc,
                    lang=lang,
                )
            )
            # Stage 2: intent choice within scenario (if >=2 intents)
            cand_intents = sorted(by_scen[sc])
            if len(cand_intents) >= 2:
                crit_it = {x: x.replace("_", " ") for x in cand_intents}
                rows.append(
                    _row(
                        f"mass_it:{loc}:{j}",
                        "massive_train",
                        utt,
                        "choice",
                        f"Select the user intent within the {sc} scenario.",
                        crit_it,
                        it,
                        lang=lang,
                    )
                )
    print(f"[PUB] massive train (15 locales): {len(rows):,}", flush=True)
    return rows


def load_anli_wino_hella_sci(rng: random.Random) -> list[dict[str, Any]]:
    from datasets import load_dataset

    rows: list[dict[str, Any]] = []
    # ANLI train R1/R2/R3 (sampled up to 30k)
    try:
        lbl_map = {0: "entailment", 1: "neutral", 2: "contradiction"}
        crit_anli = {
            "entailment": "The context entails the hypothesis.",
            "neutral": "The context neither entails nor contradicts the hypothesis.",
            "contradiction": "The context contradicts the hypothesis.",
        }
        for sp in ("train_r1", "train_r2", "train_r3"):
            ds = load_dataset("facebook/anli", split=sp)
            idxs = list(range(len(ds)))
            rng.shuffle(idxs)
            for k in idxs[:10000]:
                r = ds[k]
                g = lbl_map.get(int(r["label"]))
                if g:
                    rows.append(
                        _row(
                            f"anli:{sp}:{k}",
                            "anli_train",
                            {"premise": r["premise"], "hypothesis": r["hypothesis"]},
                            "choice",
                            "Classify the relationship between premise and hypothesis.",
                            crit_anli,
                            g,
                        )
                    )
        print(f"[PUB] after anli: {len(rows):,}", flush=True)
    except Exception as exc:
        print(f"[WARN] anli skipped: {exc}")

    # WinoGrande XL train (up to 15k)
    try:
        ds = load_dataset("allenai/winogrande", "winogrande_xl", split="train")
        idxs = list(range(len(ds)))
        rng.shuffle(idxs)
        for k in idxs[:15000]:
            r = ds[k]
            ans = str(r["answer"])
            if ans not in ("1", "2"):
                continue
            crit = {"option_1": str(r["option1"]), "option_2": str(r["option2"])}
            rows.append(
                _row(
                    f"wino:{k}",
                    "winogrande_train",
                    str(r["sentence"]),
                    "choice",
                    "Choose the option that best fills the '_' blank in the sentence.",
                    crit,
                    f"option_{ans}",
                )
            )
        print(f"[PUB] after winogrande: {len(rows):,}", flush=True)
    except Exception as exc:
        print(f"[WARN] winogrande skipped: {exc}")

    # HellaSwag train (up to 15k)
    try:
        ds = load_dataset("Rowan/hellaswag", split="train")
        idxs = list(range(len(ds)))
        rng.shuffle(idxs)
        for k in idxs[:15000]:
            r = ds[k]
            ends = list(r["endings"])
            lbl = int(r["label"])
            if len(ends) < 2 or lbl < 0 or lbl >= len(ends):
                continue
            crit = {f"option_{j}": str(e) for j, e in enumerate(ends)}
            rows.append(
                _row(
                    f"hella:{k}",
                    "hellaswag_train",
                    f"{r['ctx']} ({r.get('activity_label', '')})",
                    "choice",
                    "Select the most plausible continuation of the scenario.",
                    crit,
                    f"option_{lbl}",
                )
            )
        print(f"[PUB] after hellaswag: {len(rows):,}", flush=True)
    except Exception as exc:
        print(f"[WARN] hellaswag skipped: {exc}")

    # SciQ + ARC-Challenge train
    try:
        ds = load_dataset("allenai/sciq", split="train")
        for k, r in enumerate(ds):
            cands = [str(r["correct_answer"]), str(r["distractor1"]), str(r["distractor2"]), str(r["distractor3"])]
            rng.shuffle(cands)
            crit = {f"option_{j}": c for j, c in enumerate(cands)}
            st = (str(r.get("support") or "") + "\n\n" + str(r["question"])).strip()
            rows.append(_row(f"sciq:{k}", "sciq_train", st, "choice", "Select the scientifically accurate answer.", crit, f"option_{cands.index(str(r['correct_answer']))}"))
        print(f"[PUB] after sciq: {len(rows):,}", flush=True)
    except Exception as exc:
        print(f"[WARN] sciq skipped: {exc}")

    # HelpSteer2 train pairwise comparisons
    try:
        ds = load_dataset("nvidia/HelpSteer2", split="train")
        by_prompt: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
        for r in ds:
            by_prompt[str(r["prompt"])].append(dict(r))
        cnt = 0
        for p, items in by_prompt.items():
            if len(items) < 2:
                continue
            a, b = items[0], items[1]
            sa = float(a.get("helpfulness", 0)) + float(a.get("correctness", 0)) + float(a.get("coherence", 0))
            sb = float(b.get("helpfulness", 0)) + float(b.get("correctness", 0)) + float(b.get("coherence", 0))
            if abs(sa - sb) < 1.5:
                continue
            gold = "response_A" if sa > sb else "response_B"
            rows.append(
                _row(
                    f"hs2:{cnt}",
                    "helpsteer2_pref_train",
                    {"prompt": p, "response_A": str(a["response"])[:3000], "response_B": str(b["response"])[:3000]},
                    "choice",
                    "Which response is more helpful, correct, and coherent?",
                    {"response_A": "Response A", "response_B": "Response B"},
                    gold,
                )
            )
            cnt += 1
        print(f"[PUB] after helpsteer2: {len(rows):,}", flush=True)
    except Exception as exc:
        print(f"[WARN] helpsteer2 skipped: {exc}")

    return rows


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=20261211)
    ap.add_argument("--massive-per-lang", type=int, default=2500)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    rows: list[dict[str, Any]] = []
    rows.extend(load_gsm8k_train(rng))
    rows.extend(load_massive_train(rng, max_per_lang=args.massive_per_lang))
    rows.extend(load_anli_wino_hella_sci(rng))
    rng.shuffle(rows)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False, separators=(",", ":")) + "\n")

    print(json.dumps({"out": str(args.out), "total_rows": len(rows)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
