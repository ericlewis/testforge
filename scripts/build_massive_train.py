#!/usr/bin/env python3
"""Build multilingual train-only decision rows from `mteb/amazon_massive_intent` Parquet."""

from __future__ import annotations

import argparse
import collections
import json
import random
from pathlib import Path
from typing import Any


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--max-per-lang", type=int, default=2200)
    ap.add_argument("--seed", type=int, default=20261211)
    args = ap.parse_args()

    from datasets import load_dataset

    rng = random.Random(args.seed)
    ds = load_dataset("mteb/amazon_massive_intent", split="train")
    target_langs = {"en", "de", "fr", "es", "it", "pt", "nl", "pl", "hu", "ru", "ar", "hi", "ja", "ko", "zh"}

    # Collect per-lang rows and intent label set
    by_lang: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    all_labels: set[str] = set()
    for r in ds:
        lang = str(r.get("lang") or r.get("locale") or "").split("-")[0].lower()
        lbl = str(r.get("label_text") or r.get("label"))
        all_labels.add(lbl)
        if lang in target_langs:
            by_lang[lang].append({"utt": str(r["text"]), "label": lbl, "lang": lang})

    labels_sorted = sorted(all_labels)
    rows: list[dict[str, Any]] = []
    for lang, items in sorted(by_lang.items()):
        rng.shuffle(items)
        for idx, ex in enumerate(items[: args.max_per_lang]):
            cands = [ex["label"]] + rng.sample([x for x in labels_sorted if x != ex["label"]], min(17, len(labels_sorted) - 1))
            rng.shuffle(cands)
            crit = {c: c.replace("_", " ") for c in cands}
            rows.append(
                {
                    "id": f"mass_pqt:{lang}:{idx}",
                    "source": "massive_intent_train",
                    "family": "massive_intent_train",
                    "language": lang,
                    "state": ex["utt"],
                    "kind": "choice",
                    "instructions": "Select the user's intent category for this assistant utterance.",
                    "criteria": crit,
                    "gold": ex["label"],
                }
            )

    rng.shuffle(rows)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False, separators=(",", ":")) + "\n")
    print(json.dumps({"out": str(args.out), "rows": len(rows), "langs": sorted(by_lang.keys())}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
