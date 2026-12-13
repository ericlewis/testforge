#!/usr/bin/env python3
"""Build Stage-6 Resurrected Core & Deficit Pack (~230k rows) from Cluster-1 NVMe parquets.

Targeted at every benchmark accidentally wiped or under-weighted by Stage-5 instruction-hash decon:
  - API-Bank, CLadder, Habermas/Deliberation, New Yorker, Humicroedit, BPoMP, BFCL,
    ACOS, Chess, CFColor, POP909/Music, CLINC/BANKING/SGD/Tools, ContractNLI,
    GSM8K/Math, BBH/MuSR/NLI4CT, iSarcasm/Sarcasm, RAGTruth, Email/Phish.
"""

from __future__ import annotations

import argparse
import collections
import json
import random
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq

BUCKET_CAPS: list[tuple[str, tuple[str, ...], int]] = [
    ("apibank", ("apibank", "api-bank", "api_bank"), 18000),
    ("cladder", ("cladder",), 18000),
    ("habermas", ("deliberative_consensus", "deliberation_consensus", "habermas"), 25000),
    ("new_yorker", ("new_yorker",), 10000),
    ("humicroedit", ("humicroedit", "humor_editorial"), 18000),
    ("bpomp", ("bpomp",), 20000),
    ("bfcl", ("bfcl", "glaive"), 18000),
    ("acos", ("acos",), 16000),
    ("chess", ("chess",), 16000),
    ("cfcolor", ("cfcolor", "perceptual_color"), 12000),
    ("music_pop909", ("pop909", "symbolic_chord", "music_theory"), 15000),
    ("intent_sgd", ("clinc", "banking", "sgd", "retrieval_classification", "tool_schema_routing", "tools_api_code_intent"), 22000),
    ("contractnli", ("contract-nli", "contractnli", "legal_contract_nli"), 12000),
    ("math_gsm", ("gsm8k", "math_mcq", "math_logic"), 12000),
    ("reasoning_bbh", ("bbh", "musr", "nli4ct"), 15000),
    ("sarcasm", ("sarcasm", "isarcasm"), 6000),
    ("ragtruth", ("ragtruth",), 8000),
]


def _classify(sf: str, src: str) -> tuple[str, int] | None:
    s = f"{sf} {src}".lower()
    for name, kws, cap in BUCKET_CAPS:
        if any(k in s for k in kws):
            return name, cap
    return None


def main() -> int:
    ap = argparse.ArgumentParser(description="Build Stage-6 Resurrected Deficit Pack.")
    ap.add_argument("--stage3-dir", type=Path, default=Path("/root/data/bucket/stage3_ready"))
    ap.add_argument("--v3-research", type=Path, default=Path("/root/data/bucket/data_packs/herb_380m_v3_pack/herb_380m_v3_research_kd.parquet"))
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=2036)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    sources = [
        args.stage3_dir / "v11_1_stage2_kd.parquet",
        args.stage3_dir / "v41_causal_clinical_sarcasm_musr_60k_karpo_kd.parquet",
        args.stage3_dir / "v42_tools_retrieval_arts_60k_karpo_kd.parquet",
        args.stage3_dir / "v26_knowledge_arts_120k_karpo_kd.parquet",
        args.stage3_dir / "v11_1_stage1_kd.parquet",
        args.stage3_dir / "v55_gen4_v47_alltypes_allow380_500k.parquet",
        args.v3_research,
    ]

    by_bucket: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    seen_ids: set[str] = set()
    caps_map = {name: cap for name, _, cap in BUCKET_CAPS}

    for p in sources:
        if not p.exists():
            print(f"[WARN] missing {p}", flush=True)
            continue
        pf = pq.ParquetFile(str(p))
        for batch in pf.iter_batches(batch_size=8192):
            for row in batch.to_pylist():
                rid = str(row.get("id") or "")
                if rid and rid in seen_ids:
                    continue
                res = _classify(str(row.get("source_family") or ""), str(row.get("source") or ""))
                if res is None:
                    continue
                bname, cap = res
                if len(by_bucket[bname]) >= cap:
                    continue
                if rid:
                    seen_ids.add(rid)
                by_bucket[bname].append(row)

    all_rows: list[dict[str, Any]] = []
    counts = {}
    for bname, rows in sorted(by_bucket.items()):
        counts[bname] = len(rows)
        all_rows.extend(rows)
    rng.shuffle(all_rows)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as fh:
        for r in all_rows:
            fh.write(json.dumps(r, ensure_ascii=False, separators=(",", ":")) + "\n")

    print(json.dumps({"out": str(args.out), "total_rows": len(all_rows), "bucket_counts": counts}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
