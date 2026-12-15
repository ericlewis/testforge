#!/usr/bin/env python3
"""Select the Cluster-B v1.1.5 winning checkpoint from `grade_v115_candidate.py` JSON outputs."""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping


@dataclass(frozen=True)
class RankedCandidate:
    score: float
    go: bool
    tag: str
    candidate_dir: str
    h2: float
    ent: float
    v11: float
    rt_other_fp: float


def _as_float(val: Any, default: float = 0.0) -> float:
    return float(val) if val is not None else float(default)


def extract_grade_record(data: Mapping[str, Any], tag: str) -> RankedCandidate:
    """Parse exact `grade_v115_candidate.py` JSON report fields cleanly."""
    gates = data.get("gates") or {}
    if "verdict" in gates:
        passed = str(gates.get("verdict") or "").upper() == "GO"
    else:
        passed = bool(data.get("passed") or data.get("verdict") == "GO" or gates.get("all_passed"))

    cm = data.get("candidate") or data.get("candidate_metrics") or data.get("metrics") or {}
    h2_block = cm.get("h2_probe") or cm.get("h2_knowledge") or cm.get("h2_holdout") or {}
    h2 = _as_float(h2_block.get("macro_acc"), 0.0)

    eo = cm.get("entity_other") or cm.get("entity_other_v1") or {}
    pt = eo.get("paired_transfer") or {}
    if pt.get("decisive_pair_rate") is not None:
        ent = _as_float(pt.get("decisive_pair_rate"), 0.0)
    elif eo.get("decisive_pair_acc") is not None:
        ent = _as_float(eo.get("decisive_pair_acc"), 0.0)
    elif (eo.get("overall") or {}).get("acc") is not None:
        ent = _as_float((eo.get("overall") or {}).get("acc"), 0.0)
    else:
        ent = _as_float(eo.get("overall_acc"), 0.0)

    rt = (eo.get("by_workflow") or {}).get("repair_triage") or {}
    rt_fp = _as_float(rt.get("other_fp_rate"), 0.0)

    v11 = _as_float((cm.get("v11_val") or {}).get("acc"), 0.0)
    fp_pen = max(0.0, rt_fp - 0.10) * 1.5
    score = (10.0 if passed else 0.0) + h2 + ent + 0.5 * v11 - fp_pen

    cand_dir = str(data.get("candidate_ref") or data.get("candidate_dir") or "")
    return RankedCandidate(
        score=score,
        go=passed,
        tag=tag,
        candidate_dir=cand_dir,
        h2=h2,
        ent=ent,
        v11=v11,
        rt_other_fp=rt_fp,
    )


def rank_grade_dir(
    grades_dir: Path,
    *,
    out_leaderboard: Path | None = None,
    fallback_dir: str = "/dev/shm/v115_8gpu/data/init_winner",
) -> tuple[str, list[dict[str, Any]]]:
    """Rank all `*.json` grade reports in `grades_dir`, write optional leaderboard, and return winner path."""
    records: list[RankedCandidate] = []
    if grades_dir.is_dir():
        for p in sorted(grades_dir.glob("*.json")):
            data = json.loads(p.read_text(encoding="utf-8"))
            records.append(extract_grade_record(data, p.stem))

    records.sort(key=lambda r: (r.score, r.go, r.h2, r.ent, r.v11, -r.rt_other_fp, r.tag), reverse=True)
    summary = [
        {
            "rank": i + 1,
            "score": round(r.score, 4),
            "go": r.go,
            "tag": r.tag,
            "dir": r.candidate_dir,
            "h2": round(r.h2, 4),
            "ent": round(r.ent, 4),
            "v11": round(r.v11, 4),
            "rt_other_fp": round(r.rt_other_fp, 4),
        }
        for i, r in enumerate(records)
    ]
    if out_leaderboard is not None:
        out_leaderboard.parent.mkdir(parents=True, exist_ok=True)
        out_leaderboard.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    winner = records[0].candidate_dir if (records and records[0].candidate_dir) else fallback_dir
    return winner, summary


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--grades-dir", type=Path, required=True)
    ap.add_argument("--out-leaderboard", type=Path, default=None)
    ap.add_argument("--fallback-dir", default="/dev/shm/v115_8gpu/data/init_winner")
    args = ap.parse_args()

    winner, _ = rank_grade_dir(
        args.grades_dir,
        out_leaderboard=args.out_leaderboard,
        fallback_dir=args.fallback_dir,
    )
    print(winner)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
