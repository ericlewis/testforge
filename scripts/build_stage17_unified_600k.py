#!/usr/bin/env python3
"""Assemble unified ~658k Stage-17 All-37 pack identically on both C1 and C2.

Excludes toxic `v41_causal_cladder` and `stage13_cladder_prob` globally, preserves
high-tier `GLiDE-9B` / `vela3.1-fast` priors on Group 1, and strips stale Karpo/empty
priors on Group 2 so local 380M super-teachers (`vela3.1-fast` on C1 / `vela3.1-pico-380m`
on C2) rescore them with gold-gated fallback.
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Any

TOXIC_SOURCES = frozenset({"v41_causal_cladder", "stage13_cladder_prob"})
TOXIC_ID_PREFIXES = ("stage13_cladder", "v41_causal_cladder")

UNIFIED_PACKS: list[tuple[str, int | None, bool]] = [
    # Group 1: keep high-tier GLiDE-9B / vela3.1-fast teacher_probs (strip_prior=False)
    ("/root/data/stage10_glide/stage10_mastery_slice_glide.jsonl", 85_000, False),
    ("/root/data/stage10_glide/stage10_public_train_glide.jsonl", 75_000, False),
    ("/root/data/stage13_scored/stage13_dual_teacher_kd.jsonl", 55_000, False),
    ("/root/data/stage14_scored/stage14_nonleak_cladder_vela.jsonl", None, False),
    ("/root/data/stage9_glide/v43_real_glide.jsonl", 12_000, False),
    ("/root/data/stage9_glide/v45_real_glide.jsonl", 12_000, False),
    ("/root/data/stage9_glide/v37_arts_glide.jsonl", 12_000, False),
    ("/root/data/stage9_glide/v36_code_glide.jsonl", 12_000, False),
    # Group 2: strip stale Karpo/empty priors for 100% 380M super-teacher scoring
    ("/root/data/bucket/data_packs/herb150m_v2_vela_pack/research_kd_focused_clean.jsonl", None, True),
    ("/root/data/bucket/data_packs/herb150m_v2_vela_pack/s5_core_karpo_kd_scored.jsonl", 65_000, True),
    ("/root/data/bucket/data_packs/herb150m_v2_vela_pack/s5_research_kd_full_scored.jsonl", 35_000, True),
    ("/root/data/bucket/data_packs/herb150m_v2_vela_pack/s5_commercial_scored.jsonl", 30_000, True),
    ("/root/data/bucket/data_packs/herb150m_v2_vela_pack/stage6_resurrected_scored.jsonl", 40_000, True),
    ("/root/data/bucket/data_packs/herb150m_v2_vela_pack/stage7_arts_tools_scored.jsonl", 35_000, True),
    ("/root/data/bucket/data_packs/herb150m_v2_vela_pack/stage6_home_pop_v3_scored.jsonl", 20_000, True),
    ("/root/data/stage9_clean/proc_cf_96k_raw_clean.jsonl", 25_000, True),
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
            if strip_prior:
                row.pop("teacher_probs", None)
            seen += 1
            if cap is None or len(res) < cap:
                res.append(row)
            else:
                j = rng.randrange(seen)
                if j < cap:
                    res[j] = row
    return res, {
        "path": str(path),
        "cap": cap,
        "strip_prior": strip_prior,
        "eligible_seen": seen,
        "toxic_excluded": toxic,
        "kept": len(res),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Build unified Stage-17 ~658k mix.")
    ap.add_argument(
        "--out",
        type=Path,
        default=Path("/root/data/stage17_clean/stage17_unified_raw.jsonl"),
    )
    ap.add_argument("--seed", type=int, default=1701)
    args = ap.parse_args()

    merged: list[dict[str, Any]] = []
    pack_stats: list[dict[str, Any]] = []
    kept_prior_rows = 0
    stripped_prior_rows = 0

    for idx, (p_str, cap, strip_prior) in enumerate(UNIFIED_PACKS):
        p = Path(p_str)
        if not p.exists():
            raise FileNotFoundError(f"Missing Stage-17 source pack: {p}")
        rows, st = _sample_pack(p, cap, strip_prior, random.Random(args.seed + idx * 131))
        merged.extend(rows)
        pack_stats.append(st)
        if strip_prior:
            stripped_prior_rows += len(rows)
        else:
            kept_prior_rows += len(rows)

    toxic_after = sum(1 for r in merged if _is_toxic(r))
    if toxic_after != 0:
        raise RuntimeError(f"Toxic check failed: {toxic_after}")

    random.Random(args.seed).shuffle(merged)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as out_f:
        for row in merged:
            out_f.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")

    print(
        json.dumps(
            {
                "out": str(args.out),
                "total_rows": len(merged),
                "kept_prior_rows": kept_prior_rows,
                "stripped_prior_rows": stripped_prior_rows,
                "toxic_after": toxic_after,
                "packs": pack_stats,
            },
            indent=2,
        ),
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
