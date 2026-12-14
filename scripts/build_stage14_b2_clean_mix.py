#!/usr/bin/env python3
"""Assemble clean, zero-toxic Stage-14v2 Phase B2-Clean training mix on C2.

Excludes toxic `v41_causal_cladder` and `stage13_cladder_prob` rows globally, preserves
high-tier GLiDE-9B / vela3.1-fast priors for 50/50 blending with `vela3.1-pico-380m`,
and strips stale Karpo/empty priors so `vela3.1-pico-380m` (50.51 DI 0.3) rescores them 100%.
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Any

TOXIC_SOURCES = frozenset({"v41_causal_cladder", "stage13_cladder_prob"})
TOXIC_ID_PREFIXES = ("stage13_cladder", "v41_causal_cladder")

DEFAULT_PACKS: list[tuple[str, int | None, bool]] = [
    # (path, cap, strip_prior)
    ("/root/data/stage10_glide/stage10_mastery_slice_glide.jsonl", 80_000, False),
    ("/root/data/stage10_glide/stage10_public_train_glide.jsonl", 50_000, False),
    ("/root/data/stage13_scored/stage13_dual_teacher_kd.jsonl", 40_000, False),
    ("/root/data/stage14_scored/stage14_nonleak_cladder_vela.jsonl", None, False),
    ("/root/data/stage9_glide/v43_real_glide.jsonl", 15_000, False),
    ("/root/data/stage9_glide/v45_real_glide.jsonl", 15_000, False),
    ("/root/data/stage9_glide/v37_arts_glide.jsonl", 15_000, False),
    ("/root/data/stage9_glide/v36_code_glide.jsonl", 15_000, False),
    ("/root/data/bucket/data_packs/herb150m_v2_vela_pack/stage7_arts_tools_scored.jsonl", 65_000, True),
    ("/root/data/bucket/data_packs/herb150m_v2_vela_pack/stage6_resurrected_scored.jsonl", 55_000, True),
    ("/root/data/bucket/data_packs/herb150m_v2_vela_pack/stage6_home_pop_v3_scored.jsonl", 25_000, True),
    ("/root/data/stage9_clean/proc_cf_96k_raw_clean.jsonl", 30_000, True),
]


def _is_toxic(row: dict[str, Any]) -> bool:
    src = str(row.get("source") or "")
    sf = str(row.get("source_family") or "")
    rid = str(row.get("id") or "")
    return src in TOXIC_SOURCES or sf in TOXIC_SOURCES or rid.startswith(TOXIC_ID_PREFIXES)


def _sample_pack(
    path: Path,
    cap: int | None,
    strip_prior: bool,
    rng: random.Random,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    reservoir: list[dict[str, Any]] = []
    seen_eligible = 0
    toxic_excluded = 0
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            row = json.loads(line)
            if _is_toxic(row):
                toxic_excluded += 1
                continue
            if strip_prior:
                row.pop("teacher_probs", None)
            seen_eligible += 1
            if cap is None:
                reservoir.append(row)
            elif len(reservoir) < cap:
                reservoir.append(row)
            else:
                j = rng.randrange(seen_eligible)
                if j < cap:
                    reservoir[j] = row
    stats = {
        "path": str(path),
        "cap": cap,
        "strip_prior": strip_prior,
        "eligible_seen": seen_eligible,
        "toxic_excluded": toxic_excluded,
        "kept": len(reservoir),
    }
    return reservoir, stats


def main() -> int:
    ap = argparse.ArgumentParser(description="Build clean Stage-14v2 Phase B2 mix.")
    ap.add_argument(
        "--out",
        type=Path,
        default=Path("/root/data/stage14_clean/stage14_b2_clean_raw.jsonl"),
    )
    ap.add_argument("--seed", type=int, default=1420)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    merged: list[dict[str, Any]] = []
    pack_stats: list[dict[str, Any]] = []
    kept_prior_rows = 0
    stripped_prior_rows = 0

    for idx, (p_str, cap, strip_prior) in enumerate(DEFAULT_PACKS):
        p = Path(p_str)
        if not p.exists():
            raise FileNotFoundError(f"Required Stage-14 B2 pack missing: {p}")
        pack_rng = random.Random(args.seed + idx * 101)
        rows, st = _sample_pack(p, cap, strip_prior, pack_rng)
        merged.extend(rows)
        pack_stats.append(st)
        if strip_prior:
            stripped_prior_rows += len(rows)
        else:
            kept_prior_rows += len(rows)

    # Final verification: zero toxic rows allowed in merged output.
    toxic_after = sum(1 for r in merged if _is_toxic(r))
    if toxic_after != 0:
        raise RuntimeError(f"Toxic check failed: {toxic_after} rows matched exclusion rules")

    rng.shuffle(merged)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as out_f:
        for row in merged:
            out_f.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")

    summary = {
        "out": str(args.out),
        "total_rows": len(merged),
        "kept_prior_rows": kept_prior_rows,
        "stripped_prior_rows": stripped_prior_rows,
        "toxic_after": toxic_after,
        "packs": pack_stats,
    }
    print(json.dumps(summary, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
