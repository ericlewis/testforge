#!/usr/bin/env python3
"""Evaluate any `HerbV2DualEncoder` / `HerbRRecurrentEncoder` bundle on sealed `OOD-NewDomains-v1`."""

from __future__ import annotations

import argparse
import gzip
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT / "src"))

from testforge.eval.di_herb_v2_engine import HerbV2Engine, Unsupported


def main() -> int:
    ap = argparse.ArgumentParser(description="Evaluate bundle on OOD-NewDomains-v1.")
    ap.add_argument("--bundle", required=True)
    ap.add_argument("--ood-path", type=Path, default=Path("/root/data/ood_new_domains_v1.jsonl.gz"))
    ap.add_argument("--calib", type=str, default=None)
    ap.add_argument("--max-len", type=int, default=32768)
    ap.add_argument("--out-json", type=Path, default=None)
    args = ap.parse_args()

    engine = HerbV2Engine(run=args.bundle, max_len=args.max_len, calib=args.calib)
    t0 = time.perf_counter()
    opener = gzip.open if args.ood_path.suffix == ".gz" else open
    rows = [json.loads(l) for l in opener(args.ood_path, "rt", encoding="utf-8") if l.strip()]

    by_fam: dict[str, list[int]] = defaultdict(list)
    ece_bins = [[0, 0.0, 0.0] for _ in range(10)]
    total_n = 0
    total_ok = 0
    unsup = 0

    for row in rows:
        fam = str(row.get("source_family") or "unknown")
        gold = (row.get("gold") or {}).get("q")
        try:
            res, _ = engine(row["state"], row["questions"])
        except Unsupported:
            unsup += 1
            continue
        ans = res["answers"].get("q") or {}
        pred = ans.get("choice")
        probs = ans.get("probabilities") or {}
        ok = 1 if str(pred) == str(gold) else 0
        conf = float(probs.get(pred, 0.25))
        by_fam[fam].append(ok)
        bidx = min(9, int(conf * 10))
        ece_bins[bidx][0] += 1
        ece_bins[bidx][1] += conf
        ece_bins[bidx][2] += ok
        total_ok += ok
        total_n += 1

    engine.synchronize()
    dt = time.perf_counter() - t0
    ece = sum(abs(c - a) for n, c, a in ece_bins if n > 0) / max(1, total_n)
    per_fam = {f: round(sum(v) / len(v) * 100.0, 2) for f, v in sorted(by_fam.items())}
    report = {
        "bundle": args.bundle,
        "elapsed_s": round(dt, 2),
        "n_rows": len(rows),
        "unsup": unsup,
        "overall_acc": round(100.0 * total_ok / max(1, total_n), 2),
        "ece": round(ece, 4),
        "per_family_acc": per_fam,
    }
    if args.out_json:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
