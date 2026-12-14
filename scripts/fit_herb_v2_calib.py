#!/usr/bin/env python3
"""Fit post-hoc temperature + bias calibration JSON (`choice`, `yesno`, `noul`) on held-out validation."""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT / "src"))

from testforge.eval.di_herb_v2_engine import HerbV2Engine, Unsupported


def _optimize_choice_T(logits_list: list[np.ndarray], golds: list[int]) -> float:
    best_t = 1.0
    best_nll = 1e9
    for T in np.linspace(0.5, 3.0, 51):
        nll = 0.0
        for lg, g in zip(logits_list, golds):
            z = lg / float(T)
            z -= np.max(z)
            lsm = z[g] - math.log(np.sum(np.exp(z)))
            nll -= float(lsm)
        if nll < best_nll:
            best_nll = nll
            best_t = float(T)
    return round(best_t, 4)


def _optimize_binary_tb(margins: list[float], ys: list[float], *, zero_bias: bool = True) -> dict[str, float]:
    best = (1.0, 0.0)
    best_nll = 1e9
    b_grid = [0.0] if zero_bias else np.linspace(-0.4, 0.4, 33)
    for T in np.linspace(0.6, 2.8, 45):
        for b in b_grid:
            nll = 0.0
            for m, y in zip(margins, ys):
                z = m / float(T) + float(b)
                p = 1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, z))))
                nll -= y * math.log(max(p, 1e-12)) + (1.0 - y) * math.log(max(1.0 - p, 1e-12))
            if nll < best_nll:
                best_nll = nll
                best = (float(T), float(b))
    return {"T": round(best[0], 4), "b": round(best[1], 4)}


def _unpack_gold_label(g: Any) -> str | None:
    """Extract a scalar label string from `public_core_val.parquet` gold entries."""
    if isinstance(g, dict):
        if "decision" in g and isinstance(g["decision"], dict):
            g = g["decision"]
        for k in ("choice", "answer", "noul", "label", "gold"):
            if g.get(k) is not None:
                g = g[k]
                break
        else:
            probs = g.get("probabilities")
            if isinstance(probs, dict) and probs:
                return str(max(probs, key=lambda k: float(probs[k])))
            sc = g.get("score")
            if sc is not None:
                if isinstance(sc, float) and sc.is_integer():
                    return str(int(sc))
                return str(sc)
            return None
    if g is None:
        return None
    if isinstance(g, bool):
        return "yes" if g else "no"
    return str(g)


def main() -> int:
    ap = argparse.ArgumentParser(description="Fit HerbV2 calibration JSON on held-out val parquet.")
    ap.add_argument("--bundle", required=True)
    ap.add_argument("--val-parquet", type=Path, default=Path("~/bucket/eval_cal/public_core_val.parquet").expanduser())
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--limit", type=int, default=2000)
    ap.add_argument("--allow-bias", action="store_true", help="Allow non-zero binary log-odds bias (disabled by default to protect binary F1 thresholds like RAGTruth).")
    args = ap.parse_args()

    import pyarrow.parquet as pq

    engine = HerbV2Engine(run=args.bundle)
    rows = pq.read_table(str(args.val_parquet)).to_pylist()
    random.Random(42).shuffle(rows)
    rows = rows[: args.limit]

    choice_logits, choice_golds = [], []
    yn_margins, yn_ys = [], []
    noul_margins, noul_ys = [], []

    for r in rows:
        qs = r.get("questions") if isinstance(r.get("questions"), dict) else json.loads(r["questions"])
        gd = r.get("gold") if isinstance(r.get("gold"), dict) else json.loads(r["gold"])
        try:
            res, _ = engine(r["state"], qs)
        except Unsupported:
            continue
        for qk, raw_g in gd.items():
            a = res["answers"].get(qk)
            g = _unpack_gold_label(raw_g)
            if not a or g is None:
                continue
            if a["type"] == "noul":
                p = min(max(float(a["noul"]), 1e-12), 1.0 - 1e-12)
                noul_margins.append(math.log(p / (1.0 - p)))
                noul_ys.append(1.0 if g.lower() in ("yes", "true", "1") else 0.0)
            elif isinstance(a.get("probabilities"), dict):
                pr = a["probabilities"]
                if set(pr) == {"yes", "no"}:
                    py = max(float(pr["yes"]), 1e-12)
                    pn = max(float(pr["no"]), 1e-12)
                    yn_margins.append(math.log(py) - math.log(pn))
                    yn_ys.append(1.0 if g.lower() == "yes" else 0.0)
                else:
                    ks = list(pr.keys())
                    match_k = g if g in ks else next((k for k in ks if k.split(":", 1)[0].strip() == g), None)
                    if match_k is not None:
                        choice_logits.append(np.array([math.log(max(float(pr[k]), 1e-12)) for k in ks]))
                        choice_golds.append(ks.index(match_k))

    cal = {}
    if choice_logits:
        cal["choice"] = {"T": _optimize_choice_T(choice_logits, choice_golds)}
    if yn_margins:
        cal["yesno"] = _optimize_binary_tb(yn_margins, yn_ys, zero_bias=not args.allow_bias)
    if noul_margins:
        cal["noul"] = _optimize_binary_tb(noul_margins, noul_ys, zero_bias=not args.allow_bias)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(cal, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"out": str(args.out), "cal": cal, "counts": {"choice": len(choice_logits), "yesno": len(yn_margins), "noul": len(noul_margins)}}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
