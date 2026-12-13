#!/usr/bin/env python3
"""Build a stratified, family-balanced Stage-5 Core Karpo KD JSONL (~360k rows)
from `v11_1_stage1_kd`, `v11_1_stage2_kd`, `v26_knowledge_arts`, `v39`, `v41`, `v42`, and `v55`.

Ensures rare/high-leverage Decision Index families (`SGD`, `CLINC150`, `BANKING77`,
`ContractNLI`, `VAST`, `Humicroedit`, `New Yorker`, `BPoMP`, `BRIGHT`/`StackExchange`,
`FinEntity`, `ToolRet`, `BFCL`, `API-Bank`, `ACOS`, `NLI4CT`, `ANLI`, `Chess`,
`CLadder`, `MuSR`, `RAGTruth`, `HoVer`, `Habermas`, `Math`, `STEM`) are never
drowned out by giant generic pools. Preserves `teacher_probs` and `gold`.
"""

from __future__ import annotations

import argparse
import collections
import json
import random
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq


def _cap_for_family(sf: str, src: str) -> int:
    key = f"{sf} {src}".lower()
    if any(k in key for k in (
        "sgd", "clinc", "banking", "contract", "finentity", "humicroedit",
        "new_yorker", "bpomp", "vast", "hover", "nli4ct", "cladder", "musr",
        "pop909", "symbolic_chord", "music_theory", "cfcolor", "perceptual_color",
        "apibank", "bfcl", "toolret", "acos", "chess", "bright", "stackexchange",
        "scinli", "vitaminc", "doc-nli", "isarcasm", "sarcasm", "habermas",
        "deliberation", "deliberative", "ragtruth", "esci", "sciq", "arc-",
    )):
        return 12000
    if any(k in key for k in ("anli", "hellaswag", "winogrande", "mmlu", "bigbench", "bbh", "gsm8k", "math_mcq", "stem")):
        return 8000
    if any(k in key for k in ("bekko", "tsj_clean", "tsj_bench", "amber_broad")):
        return 12000
    return 7000


def main() -> int:
    ap = argparse.ArgumentParser(description="Build stratified Stage-5 Core Karpo KD JSONL.")
    ap.add_argument("--stage3-dir", type=Path, default=Path("/root/data/bucket/stage3_ready"))
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=2031)
    ap.add_argument("--max-total", type=int, default=380000)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    sources = [
        ("v11_1_stage2_kd.parquet", 1.0),
        ("v41_causal_clinical_sarcasm_musr_60k_karpo_kd.parquet", 1.0),
        ("v42_tools_retrieval_arts_60k_karpo_kd.parquet", 1.0),
        ("v39_arts_math_60k_karpo_kd.parquet", 1.0),
        ("v26_knowledge_arts_120k_karpo_kd.parquet", 0.7),
        ("v11_1_stage1_kd.parquet", 0.55),
        ("v55_gen4_v47_alltypes_allow380_500k.parquet", 0.45),
    ]

    by_bucket: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    seen_ids: set[str] = set()

    for fname, keep_prob in sources:
        p = args.stage3_dir / fname
        if not p.exists():
            print(f"[WARN] missing {p}", flush=True)
            continue
        pf = pq.ParquetFile(str(p))
        for batch in pf.iter_batches(batch_size=8192):
            for row in batch.to_pylist():
                rid = str(row.get("id") or "")
                if rid and rid in seen_ids:
                    continue
                if keep_prob < 1.0 and rng.random() > keep_prob:
                    continue
                sf = str(row.get("source_family") or "unknown")
                src = str(row.get("source") or "unknown")
                bucket = f"{sf}|{src[:40]}"
                cap = _cap_for_family(sf, src)
                if len(by_bucket[bucket]) < cap:
                    if rid:
                        seen_ids.add(rid)
                    by_bucket[bucket].append(row)

    all_rows: list[dict[str, Any]] = []
    # Keep proportional diversity while trimming slightly if over max_total
    for bucket, rows in by_bucket.items():
        all_rows.extend(rows)
    rng.shuffle(all_rows)
    if len(all_rows) > args.max_total:
        all_rows = all_rows[: args.max_total]

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as fh:
        for r in all_rows:
            fh.write(json.dumps(r, ensure_ascii=False, separators=(",", ":")) + "\n")

    fam_counts = collections.Counter(str(r.get("source_family") or "unknown") for r in all_rows)
    print(json.dumps({
        "out": str(args.out),
        "total_rows": len(all_rows),
        "unique_buckets": len(by_bucket),
        "top_25_families": fam_counts.most_common(25),
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
