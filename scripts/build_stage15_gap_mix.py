#!/usr/bin/env python3
"""Build Stage-15 Dual-Specialist Convergence datasets (`part_a_spine`, `part_b_gap`, `merge`).

Modes:
  - part_a_spine: Sample 150k rows from `stage14_b2_superteacher.jsonl` keeping exact teacher_probs.
  - part_b_gap:   Sample ~165k rows from `s5_core`, `s5_research`, `s5_commercial`, plus targeted
                  gap slices (`cfcolor`, `acos`, `contract`, `ragtruth`, `habermas`, `clinc`,
                  `sarcasm`, `banking`, `bfcl`) from `stage7`/`stage6`.
  - merge:        Shuffle and merge Part A + Part B JSONLs while asserting zero toxic rows.
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Any

TOXIC_SOURCES = frozenset({"v41_causal_cladder", "stage13_cladder_prob"})
TOXIC_ID_PREFIXES = ("stage13_cladder", "v41_causal_cladder")

GAP_TARGETS: list[tuple[str, int | None]] = [
    ("cfcolor", None),
    ("acos", 8_000),
    ("contract", 6_000),
    ("ragtruth", 5_000),
    ("habermas", 5_000),
    ("clinc", 5_000),
    ("sarcasm", 4_000),
    ("banking", 3_000),
    ("bfcl", 5_000),
]


def _is_toxic(row: dict[str, Any]) -> bool:
    src = str(row.get("source") or "")
    sf = str(row.get("source_family") or "")
    rid = str(row.get("id") or "")
    return src in TOXIC_SOURCES or sf in TOXIC_SOURCES or rid.startswith(TOXIC_ID_PREFIXES)


def _has_nonempty_gold(row: dict[str, Any]) -> bool:
    for key in ("gold", "expected"):
        val = row.get(key)
        if val is None or val == "" or val == {} or val == []:
            continue
        if isinstance(val, dict):
            if any(v is not None and v != "" for v in val.values()):
                return True
        else:
            return True
    return False


def _has_nonempty_tp(row: dict[str, Any]) -> bool:
    tp = row.get("teacher_probs")
    return isinstance(tp, dict) and len(tp) > 0


def _reservoir_sample_jsonl(
    path: Path,
    cap: int | None,
    rng: random.Random,
) -> tuple[list[dict[str, Any]], int, int]:
    res: list[dict[str, Any]] = []
    seen = 0
    toxic = 0
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            row = json.loads(line)
            if _is_toxic(row):
                toxic += 1
                continue
            seen += 1
            if cap is None or len(res) < cap:
                res.append(row)
            else:
                j = rng.randrange(seen)
                if j < cap:
                    res[j] = row
    return res, seen, toxic


def _run_part_a_spine(args: argparse.Namespace) -> dict[str, Any]:
    rng = random.Random(args.seed)
    rows, seen, toxic = _reservoir_sample_jsonl(args.spine_src, args.spine_cap, rng)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as out_f:
        for row in rows:
            out_f.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
    return {
        "mode": "part_a_spine",
        "out": str(args.out),
        "eligible_seen": seen,
        "toxic_excluded": toxic,
        "kept": len(rows),
        "with_tp": sum(1 for r in rows if _has_nonempty_tp(r)),
    }


def _run_part_b_gap(args: argparse.Namespace) -> dict[str, Any]:
    pack_dir = args.pack_dir
    base_specs = [
        ("s5_core", pack_dir / "s5_core_karpo_kd_scored.jsonl", 65_000),
        ("s5_research", pack_dir / "s5_research_kd_full_scored.jsonl", 35_000),
        ("s5_commercial", pack_dir / "s5_commercial_scored.jsonl", 25_000),
    ]
    rows_all: list[dict[str, Any]] = []
    pack_stats: list[dict[str, Any]] = []

    for idx, (name, path, cap) in enumerate(base_specs):
        if not path.exists():
            raise FileNotFoundError(f"Missing Part-B pack: {path}")
        rng = random.Random(args.seed + 100 + idx * 31)
        rows, seen, toxic = _reservoir_sample_jsonl(path, cap, rng)
        rows_all.extend(rows)
        pack_stats.append({"name": name, "eligible": seen, "toxic_excluded": toxic, "kept": len(rows)})

    gap_buckets: dict[str, list[dict[str, Any]]] = {k: [] for k, _ in GAP_TARGETS}
    gap_seen: dict[str, int] = {k: 0 for k, _ in GAP_TARGETS}
    gap_caps = dict(GAP_TARGETS)
    gap_rngs = {k: random.Random(args.seed + 500 + idx * 17) for idx, (k, _) in enumerate(GAP_TARGETS)}

    gap_sources = [
        pack_dir / "stage7_arts_tools_scored.jsonl",
        pack_dir / "stage6_resurrected_scored.jsonl",
    ]
    gap_toxic = 0
    for src_path in gap_sources:
        if not src_path.exists():
            raise FileNotFoundError(f"Missing gap source pack: {src_path}")
        with src_path.open("r", encoding="utf-8") as fh:
            for line in fh:
                if not line.strip():
                    continue
                row = json.loads(line)
                if _is_toxic(row):
                    gap_toxic += 1
                    continue
                hay = (
                    str(row.get("source") or "")
                    + " "
                    + str(row.get("source_family") or "")
                    + " "
                    + str(row.get("id") or "")
                ).lower()
                for key, _ in GAP_TARGETS:
                    if key in hay:
                        gap_seen[key] += 1
                        cap = gap_caps[key]
                        bucket = gap_buckets[key]
                        if cap is None or len(bucket) < cap:
                            bucket.append(row)
                        else:
                            j = gap_rngs[key].randrange(gap_seen[key])
                            if j < cap:
                                bucket[j] = row
                        break

    gap_kept_counts: dict[str, int] = {}
    for key, _ in GAP_TARGETS:
        rows_all.extend(gap_buckets[key])
        gap_kept_counts[key] = len(gap_buckets[key])

    stripped_tp = 0
    kept_tp_no_gold = 0
    with_gold = 0
    if args.strip_prior_when_gold:
        for row in rows_all:
            if _has_nonempty_gold(row):
                with_gold += 1
                if row.pop("teacher_probs", None) is not None:
                    stripped_tp += 1
            elif _has_nonempty_tp(row):
                kept_tp_no_gold += 1
    else:
        for row in rows_all:
            if _has_nonempty_gold(row):
                with_gold += 1
            if _has_nonempty_tp(row):
                kept_tp_no_gold += 1

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as out_f:
        for row in rows_all:
            out_f.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")

    return {
        "mode": "part_b_gap",
        "out": str(args.out),
        "strip_prior_when_gold": args.strip_prior_when_gold,
        "total_rows": len(rows_all),
        "with_gold": with_gold,
        "stripped_tp": stripped_tp,
        "with_tp_remaining": sum(1 for r in rows_all if _has_nonempty_tp(r)),
        "kept_tp_no_gold": kept_tp_no_gold,
        "base_packs": pack_stats,
        "gap_toxic_excluded": gap_toxic,
        "gap_seen": gap_seen,
        "gap_kept": gap_kept_counts,
    }


def _run_merge(args: argparse.Namespace) -> dict[str, Any]:
    merged: list[dict[str, Any]] = []
    per_input: list[dict[str, Any]] = []
    for p in args.inputs:
        if not p.exists():
            raise FileNotFoundError(f"Missing merge input: {p}")
        cnt = 0
        with p.open("r", encoding="utf-8") as fh:
            for line in fh:
                if not line.strip():
                    continue
                row = json.loads(line)
                if _is_toxic(row):
                    raise RuntimeError(f"Toxic row detected during merge in {p}: {row.get('id')}")
                merged.append(row)
                cnt += 1
        per_input.append({"path": str(p), "rows": cnt})

    toxic_after = sum(1 for r in merged if _is_toxic(r))
    if toxic_after != 0:
        raise RuntimeError(f"Toxic check failed after merge: {toxic_after}")

    random.Random(args.seed).shuffle(merged)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as out_f:
        for row in merged:
            out_f.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")

    with_gold = sum(1 for r in merged if _has_nonempty_gold(r))
    with_tp = sum(1 for r in merged if _has_nonempty_tp(r))
    gold_only_rows = sum(1 for r in merged if _has_nonempty_gold(r) and not _has_nonempty_tp(r))
    return {
        "mode": "merge",
        "out": str(args.out),
        "total_rows": len(merged),
        "with_gold": with_gold,
        "with_tp": with_tp,
        "gold_only_rows": gold_only_rows,
        "toxic_after": toxic_after,
        "inputs": per_input,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Build Stage-15 dual-specialist gap & spine packs.")
    ap.add_argument("--mode", choices=["part_a_spine", "part_b_gap", "merge"], required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=1501)
    ap.add_argument(
        "--spine-src",
        type=Path,
        default=Path("/root/data/stage14_scored/stage14_b2_superteacher.jsonl"),
    )
    ap.add_argument("--spine-cap", type=int, default=150_000)
    ap.add_argument(
        "--pack-dir",
        type=Path,
        default=Path("/root/data/bucket/data_packs/herb150m_v2_vela_pack"),
    )
    ap.add_argument("--strip-prior-when-gold", action="store_true")
    ap.add_argument("--inputs", nargs="+", type=Path, default=[])
    args = ap.parse_args()

    if args.mode == "part_a_spine":
        summary = _run_part_a_spine(args)
    elif args.mode == "part_b_gap":
        summary = _run_part_b_gap(args)
    else:
        if not args.inputs:
            ap.error("--inputs required for --mode merge")
        summary = _run_merge(args)

    print(json.dumps(summary, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
