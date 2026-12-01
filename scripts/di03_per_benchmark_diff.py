#!/usr/bin/env python3
"""Compare two official `apolinario/decision-index` runs per benchmark and area.

Reads `scores.json` and `benchmark-summary.json` from `--baseline-dir` and `--candidate-dir`,
computes exact per-benchmark score deltas (in percentage points) and area deltas, and emits
a crisp markdown or JSON report with a GO/NO-GO verdict (`candidate_di >= baseline_di`).
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class BenchmarkDelta:
    catalog_id: int
    dataset: str
    metric: str
    baseline_score: float
    candidate_score: float
    delta_pp: float


@dataclass(frozen=True)
class DiffReport:
    baseline_di: float
    candidate_di: float
    delta_di: float
    verdict: str
    area_deltas: list[dict[str, Any]]
    benchmark_deltas: list[BenchmarkDelta]


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def compute_di03_diff(baseline_dir: Path, candidate_dir: Path) -> DiffReport:
    """Compute exact per-area and per-benchmark deltas between two official DI 0.3 run dirs."""
    b_scores = _load_json(baseline_dir / "scores.json")
    c_scores = _load_json(candidate_dir / "scores.json")
    b_sum = _load_json(baseline_dir / "benchmark-summary.json")
    c_sum = _load_json(candidate_dir / "benchmark-summary.json")

    b_di = float(b_scores.get("decision_index", (b_scores.get("scores") or {}).get("balanced_skill", 0.0)))
    c_di = float(c_scores.get("decision_index", (c_scores.get("scores") or {}).get("balanced_skill", 0.0)))
    delta_di = round(c_di - b_di, 4)
    verdict = "GO" if c_di >= b_di else "NO-GO"

    b_areas = {a["id"]: float(a["skill"]) * 100.0 for a in (b_scores.get("areas") or [])}
    c_areas = {a["id"]: float(a["skill"]) * 100.0 for a in (c_scores.get("areas") or [])}
    area_deltas = []
    for aid in sorted(set(b_areas) | set(c_areas)):
        bv = b_areas.get(aid, 0.0)
        cv = c_areas.get(aid, 0.0)
        area_deltas.append({"area": aid, "baseline": round(bv, 2), "candidate": round(cv, 2), "delta": round(cv - bv, 2)})

    b_benches = {int(x["catalog_id"]): x for x in (b_sum.get("benchmarks") or [])}
    c_benches = {int(x["catalog_id"]): x for x in (c_sum.get("benchmarks") or [])}
    bench_deltas: list[BenchmarkDelta] = []
    for cid in sorted(set(b_benches) & set(c_benches)):
        bx = b_benches[cid]
        cx = c_benches[cid]
        bs = bx.get("score")
        cs = cx.get("score")
        if bs is None or cs is None:
            continue
        bench_deltas.append(
            BenchmarkDelta(
                catalog_id=cid,
                dataset=str(cx.get("dataset", bx.get("dataset", f"id_{cid}"))),
                metric=str(cx.get("metric", "")),
                baseline_score=float(bs),
                candidate_score=float(cs),
                delta_pp=(float(cs) - float(bs)) * 100.0,
            )
        )
    bench_deltas.sort(key=lambda d: d.delta_pp)
    return DiffReport(
        baseline_di=b_di,
        candidate_di=c_di,
        delta_di=delta_di,
        verdict=verdict,
        area_deltas=area_deltas,
        benchmark_deltas=bench_deltas,
    )


def format_markdown(report: DiffReport, *, top_k: int = 8) -> str:
    lines = [
        f"## DI 0.3 Diff Verdict: **{report.verdict}** (`{report.baseline_di:.2f} -> {report.candidate_di:.2f}`, `{report.delta_di:+.2f}`)",
        "",
        "### Area Deltas",
        "| Area | Baseline | Candidate | Δ |",
        "| :--- | :---: | :---: | :---: |",
    ]
    for a in report.area_deltas:
        lines.append(f"| `{a['area']}` | {a['baseline']:.2f} | {a['candidate']:.2f} | `{a['delta']:+.2f}` |")

    lines.extend(
        [
            "",
            f"### Top {top_k} Regressions (Target for Replay)",
            "| ID | Dataset | Baseline | Candidate | Δ (pp) |",
            "| :-: | :--- | :---: | :---: | :---: |",
        ]
    )
    for d in report.benchmark_deltas[:top_k]:
        lines.append(
            f"| `[{d.catalog_id}]` | {d.dataset} | {d.baseline_score*100:.2f}% | {d.candidate_score*100:.2f}% | `{d.delta_pp:+.2f}pp` |"
        )

    lines.extend(
        [
            "",
            f"### Top {top_k} Gains",
            "| ID | Dataset | Baseline | Candidate | Δ (pp) |",
            "| :-: | :--- | :---: | :---: | :---: |",
        ]
    )
    for d in reversed(report.benchmark_deltas[-top_k:]):
        lines.append(
            f"| `[{d.catalog_id}]` | {d.dataset} | {d.baseline_score*100:.2f}% | {d.candidate_score*100:.2f}% | `{d.delta_pp:+.2f}pp` |"
        )
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--baseline-dir", type=Path, required=True)
    p.add_argument("--candidate-dir", type=Path, required=True)
    p.add_argument("--top-k", type=int, default=8)
    p.add_argument("--json", action="store_true")
    args = p.parse_args(argv)

    rep = compute_di03_diff(args.baseline_dir, args.candidate_dir)
    if args.json:
        print(
            json.dumps(
                {
                    "baseline_di": rep.baseline_di,
                    "candidate_di": rep.candidate_di,
                    "delta_di": rep.delta_di,
                    "verdict": rep.verdict,
                    "area_deltas": rep.area_deltas,
                    "top_regressions": [d.__dict__ for d in rep.benchmark_deltas[: args.top_k]],
                    "top_gains": [d.__dict__ for d in reversed(rep.benchmark_deltas[-args.top_k :])],
                },
                indent=2,
            )
        )
    else:
        print(format_markdown(rep, top_k=args.top_k))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
