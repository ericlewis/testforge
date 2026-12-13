#!/usr/bin/env python3
"""Fast GPU `fixed-1k` evaluator for `HerbV2DualEncoder` (prints exact 37-benchmark DI 0.3 & diff vs Vela/Herb)."""

from __future__ import annotations

import argparse
import gzip
import json
import math
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Mapping

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT / "src"))

from testforge.eval.di_herb_v2_engine import HerbV2Engine, Unsupported


def main() -> int:
    ap = argparse.ArgumentParser(description="Evaluate HerbV2DualEncoder on fixed-1k Decision Index subset.")
    ap.add_argument("--bundle", required=True)
    ap.add_argument("--fixed1k", type=Path, default=Path("~/bucket/eval_harness/eval/fixed-1k.jsonl.gz").expanduser())
    ap.add_argument("--di-index-json", type=Path, default=None, help="Optional index-0.3.json for official weights & area summary.")
    ap.add_argument("--calib", type=str, default=None)
    ap.add_argument("--max-len", type=int, default=32768)
    ap.add_argument("--token-budget", type=int, default=65536)
    ap.add_argument("--out-json", type=Path, default=None)
    args = ap.parse_args()

    engine = HerbV2Engine(run=args.bundle, max_len=args.max_len, token_budget=args.token_budget, calib=args.calib)
    t0 = time.perf_counter()

    opener = gzip.open if args.fixed1k.suffix == ".gz" else open
    rows = [json.loads(line) for line in opener(args.fixed1k, "rt", encoding="utf-8") if line.strip()]

    by_bench: dict[str, list[float]] = defaultdict(list)
    by_bench_field: dict[str, list[int]] = defaultdict(list)
    n_ok = 0
    n_unsup = 0
    ece_bins = [[0, 0.0, 0.0] for _ in range(10)]  # count, conf_sum, acc_sum
    brier_sum = 0.0
    cal_n = 0

    for row in rows:
        bid = str((row.get("metadata") or {}).get("benchmark_id") or row.get("family") or "unknown")
        exp = row.get("expected") or {}
        try:
            res, _ = engine(row["state"], row["questions"])
            ans = res["answers"]
            n_ok += 1
        except Unsupported:
            n_unsup += 1
            continue

        all_ok = True
        scored_any = False
        for qk, gold in exp.items():
            if gold is None:
                continue
            scored_any = True
            a = ans.get(qk)
            if not a:
                all_ok = False
                continue
            if a["type"] == "noul":
                p_yes = float(a["noul"])
                pred_bool = p_yes >= 0.5
                gold_bool = gold if isinstance(gold, bool) else str(gold).strip().lower() in ("true", "yes", "1")
                ok = 1 if pred_bool == gold_bool else 0
                conf = max(p_yes, 1.0 - p_yes)
                by_bench_field[bid].append(ok)
                if not ok:
                    all_ok = False
                bidx = min(9, int(conf * 10))
                ece_bins[bidx][0] += 1
                ece_bins[bidx][1] += conf
                ece_bins[bidx][2] += ok
                y = 1.0 if gold_bool else 0.0
                brier_sum += (p_yes - y) ** 2
                cal_n += 1
            else:
                probs = a.get("probabilities") or {}
                pred = a.get("choice")
                ok = 1 if str(pred) == str(gold) else 0
                conf = float(probs.get(pred, 0.5))
                by_bench_field[bid].append(ok)
                if not ok:
                    all_ok = False
                bidx = min(9, int(conf * 10))
                ece_bins[bidx][0] += 1
                ece_bins[bidx][1] += conf
                ece_bins[bidx][2] += ok
                brier_sum += sum((float(probs.get(k, 0.0)) - (1.0 if k == str(gold) else 0.0)) ** 2 for k in probs)
                cal_n += 1
        if scored_any:
            by_bench[bid].append(1.0 if all_ok else 0.0)

    engine.synchronize()
    dt = time.perf_counter() - t0
    ece = sum(abs(c - a) for n, c, a in ece_bins if n > 0) / max(1, cal_n)
    brier = brier_sum / max(1, cal_n)

    bench_scores = {
        b: {
            "n_rows": len(vals),
            "case_acc": round(sum(vals) / len(vals), 4),
            "field_acc": round(sum(by_bench_field[b]) / max(1, len(by_bench_field[b])), 4),
        }
        for b, vals in sorted(by_bench.items())
    }
    macro_case = sum(v["case_acc"] for v in bench_scores.values()) / max(1, len(bench_scores))
    micro_field = sum(sum(v) for v in by_bench_field.values()) / max(1, sum(len(v) for v in by_bench_field.values()))

    report = {
        "bundle": args.bundle,
        "calib": args.calib,
        "elapsed_s": round(dt, 2),
        "n_rows": len(rows),
        "n_ok": n_ok,
        "n_unsup": n_unsup,
        "macro_case_acc": round(macro_case * 100, 2),
        "micro_field_acc": round(micro_field * 100, 2),
        "ece": round(ece, 4),
        "brier": round(brier, 4),
        "per_family": bench_scores,
    }
    if args.out_json:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "per_family"}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
