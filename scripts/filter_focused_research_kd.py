#!/usr/bin/env python3
"""Extract high-signal DI-aligned domains from `herb_380m_v3_research_kd.parquet` for Stage-4 polish."""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter
from pathlib import Path

import pyarrow.parquet as pq

TARGET_SUBSTRINGS_WEIGHTS: tuple[tuple[str, int], ...] = (
    ("apibank", 4),
    ("smart_home", 2),
    ("clinical_nli4ct", 2),
    ("bfcl", 1),
    ("tool-glaive", 1),
    ("toolret", 1),
    ("acos", 1),
    ("ragtruth", 1),
    ("email_hygiene", 1),
    ("esci", 1),
    ("winogrande", 1),
    ("hellaswag", 1),
    ("music_theory", 1),
    ("knowledge_reasoning", 1),
)


def main() -> int:
    ap = argparse.ArgumentParser(description="Filter high-signal DI families from research_kd parquet.")
    ap.add_argument(
        "--input",
        type=Path,
        default=Path("/root/data/bucket/data_packs/herb_380m_v3_pack/herb_380m_v3_research_kd.parquet"),
    )
    ap.add_argument(
        "--out",
        type=Path,
        default=Path("/root/data/bucket/data_packs/herb150m_v2_vela_pack/research_kd_focused.jsonl"),
    )
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    pf = pq.ParquetFile(str(args.input))
    rows: list[dict] = []
    counts: Counter[str] = Counter()
    for batch in pf.iter_batches(batch_size=8192):
        for r in batch.to_pylist():
            tag = f"{r.get('source_family') or ''}:{r.get('source') or ''}".lower()
            mult = 0
            matched_key = None
            for sub, w in TARGET_SUBSTRINGS_WEIGHTS:
                if sub in tag:
                    mult = max(mult, w)
                    matched_key = sub
                    break
            if mult <= 0:
                continue
            counts[str(matched_key)] += mult
            for _ in range(mult):
                rows.append(r)

    rng = random.Random(args.seed)
    rng.shuffle(rows)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False, separators=(",", ":")) + "\n")

    print(json.dumps({"out": str(args.out), "total_rows": len(rows), "family_counts": dict(counts)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
