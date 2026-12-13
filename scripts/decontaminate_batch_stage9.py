#!/usr/bin/env python3
"""Batch fail-closed decontamination building the eval index ONCE across multiple Stage-9 files."""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import sys
from pathlib import Path
from typing import Any

_SCRIPT_DIR = Path(__file__).resolve().parent
if str(_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPT_DIR))

from decontaminate_herb150m_v2_pack import DecontaminationIndex, _iter_input_rows

_SHARED_IDX: DecontaminationIndex | None = None


def _process_one(task: tuple[str, str, str]) -> dict[str, Any]:
    inp_s, out_s, rec_s = task
    inp = Path(inp_s)
    out_path = Path(out_s)
    receipt_path = Path(rec_s)
    idx = _SHARED_IDX
    assert idx is not None

    kept = 0
    dropped: dict[str, int] = {}
    no_tp = 0
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as out_f:
        for row in _iter_input_rows(inp):
            reason = idx.is_contaminated(row)
            if reason is not None:
                dropped[reason] = dropped.get(reason, 0) + 1
            else:
                if row.get("teacher_probs") is None:
                    no_tp += 1
                out_f.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
                kept += 1

    post_hits = 0
    with out_path.open("r", encoding="utf-8") as chk_f:
        for line in chk_f:
            if line.strip() and idx.is_contaminated(json.loads(line)) is not None:
                post_hits += 1
    if post_hits != 0:
        raise RuntimeError(f"{inp}: post-decontamination audit failed with {post_hits} hits")

    receipt = {
        "out_path": str(out_path),
        "input": str(inp),
        "kept_rows": kept,
        "missing_teacher_probs": no_tp,
        "dropped_counts": dropped,
        "post_audit_collisions": post_hits,
    }
    receipt_path.parent.mkdir(parents=True, exist_ok=True)
    receipt_path.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    return receipt


def main() -> int:
    global _SHARED_IDX
    ap = argparse.ArgumentParser(description="Shared-index fail-closed batch decontamination.")
    ap.add_argument("--inputs", nargs="+", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--firewall", type=Path, required=True)
    ap.add_argument("--eval-paths", nargs="+", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    idx = DecontaminationIndex()
    loaded: dict[str, int] = {}
    if args.firewall.exists():
        loaded[str(args.firewall)] = idx.load_eval_firewall_json(args.firewall)
    for ef in args.eval_paths:
        if ef.exists():
            if ef.is_dir():
                cnt = 0
                for sub in sorted(ef.rglob("*.jsonl*")):
                    cnt += idx.load_jsonl_suite(sub)
                loaded[str(ef)] = cnt
            else:
                loaded[str(ef)] = idx.load_jsonl_suite(ef)
    print(json.dumps({"loaded": loaded, "exact_hashes": len(idx.exact_hashes), "grams_13": len(idx.thirteen_grams)}), flush=True)

    _SHARED_IDX = idx
    tasks: list[tuple[str, str, str]] = []
    for inp in args.inputs:
        stem = inp.name
        for suf in (".parquet", ".jsonl.gz", ".jsonl"):
            if stem.endswith(suf):
                stem = stem[: -len(suf)]
                break
        tasks.append((str(inp), str(args.out_dir / f"{stem}_clean.jsonl"), str(args.out_dir / f"{stem}_decon.json")))

    ctx = __import__("multiprocessing").get_context("fork")
    with concurrent.futures.ProcessPoolExecutor(max_workers=min(args.workers, len(tasks)), mp_context=ctx) as ex:
        results = list(ex.map(_process_one, tasks))
    print(json.dumps({"summary": results}, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
