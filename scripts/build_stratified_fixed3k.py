#!/usr/bin/env python3
"""Build deterministic stratified `fixed-3k.jsonl.gz` across all 37 Decision Index 0.3 benchmarks."""

from __future__ import annotations

import argparse
import collections
import gzip
import hashlib
import json
import random
import sys
from pathlib import Path
from typing import Any


def main() -> int:
    ap = argparse.ArgumentParser(description="Build stratified ~3k eval panel from DI 0.3 canonical rows.")
    ap.add_argument("--suite-dir", type=Path, default=Path("/root/data/di03_suite"))
    ap.add_argument("--kit-dir", type=Path, default=Path("/root/decision-index"))
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--per-benchmark", type=int, default=81)
    ap.add_argument("--seed", type=int, default=20261213)
    args = ap.parse_args()

    if str(args.kit_dir) not in sys.path:
        sys.path.insert(0, str(args.kit_dir))
    from decision_index import editions  # type: ignore
    from decision_index.suite.io import Suite  # type: ignore

    iter_fn = getattr(editions, "iter_rows", None)
    rows_iter = iter_fn("0.3", args.suite_dir) if iter_fn is not None else Suite(args.suite_dir, edition="0.3").rows(apply_exclusions=False)

    # Extract exact 37 official catalog_ids from edition metadata if available
    ed_spec = getattr(editions, "EDITIONS", {}).get("0.3") or {}
    area_map = ed_spec.get("areas") or {}
    official_cids: set[int] = set()
    for v in area_map.values():
        if isinstance(v, (list, tuple, set)):
            official_cids.update(int(x) for x in v)

    by_cid: dict[int, dict[str, list[dict[str, Any]]]] = collections.defaultdict(lambda: collections.defaultdict(list))
    for r in rows_iter:
        ev = r.get("_evaluation") or {}
        cid = int(ev.get("catalog_id", -1))
        if official_cids and cid not in official_cids:
            continue
        gid = str(ev.get("group_id") or ev.get("run_id") or r.get("id") or "")
        by_cid[cid][gid].append(r)

    rng = random.Random(args.seed)
    selected: list[dict[str, Any]] = []
    counts: dict[int, int] = {}
    for cid in sorted(by_cid):
        gid_map = by_cid[cid]
        gids = sorted(gid_map.keys())
        rng.shuffle(gids)
        chosen: list[dict[str, Any]] = []
        for gid in gids:
            grp = gid_map[gid]
            grp.sort(key=lambda x: str((x.get("_evaluation") or {}).get("run_id") or x.get("id") or ""))
            if chosen and len(chosen) >= args.per_benchmark:
                break
            chosen.extend(grp)
        chosen.sort(key=lambda x: str((x.get("_evaluation") or {}).get("run_id") or x.get("id") or ""))
        counts[cid] = len(chosen)
        selected.extend(chosen)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("wb") as raw_fh:
        with gzip.GzipFile(fileobj=raw_fh, mode="wb", compresslevel=6, mtime=0) as gz:
            for r in selected:
                gz.write((json.dumps(r, ensure_ascii=False, separators=(",", ":")) + "\n").encode("utf-8"))

    h = hashlib.sha256(args.out.read_bytes()).hexdigest()
    print(json.dumps({"out": str(args.out), "benchmarks": len(counts), "total_rows": len(selected), "min_per_bm": min(counts.values()), "max_per_bm": max(counts.values()), "sha256": h}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
