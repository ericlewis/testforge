#!/usr/bin/env python3
"""3-Donor Layer-Split TIES-DSBM Merge Driver for Herb-150M v1.1.5.

Fuses up to three orthogonal v1.1.5 specialist donors into the published v1.1.4 anchor
(`ericlewis/herb-150m@6bff1d3c`):
  - H1  (`--h1`):  Entity-Binding + Anti-'other' Sink donor (`buttercup` Pilot 1)
  - H2a (`--h2a`): Knowledge / Code (`v38_pyexec`) + Causal (`v41`/`v45`) donor (`bubbles`)
  - H2b (`--h2b`): Broad STEM / Coref / NLI / Arts (`v26`/`v42`/`v43`) donor (`banana`)

Uses pure-NumPy FP64 task-vector TIES sign-consensus trimming + DSBM lower-layer protection
(`testforge.training.lwf_lab.ties_dsbm_merge`), optionally refits `LogCardinalityTemperatureCalibrator`
on `v11_val_balanced.parquet`, and emits `merge_manifest.json` ready for `@vp-evals`'s
`scripts/grade_v115_candidate.py`.
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

from testforge.training.lwf_lab import fit_bundle_calibrator_on_val, ties_dsbm_merge


@dataclass(frozen=True)
class MergeRecipe:
    """One named TIES-DSBM merge recipe over active (H1, H2a, H2b) donors."""

    name: str
    w_h1: float
    w_h2a: float
    w_h2b: float
    split_layer: int
    lo_alpha: float = 0.0
    trim_density: float = 0.80
    sign_consensus: bool = True
    head_anchor_weight: float = 0.30
    rationale: str = ""


DEFAULT_3DONOR_GRID: tuple[MergeRecipe, ...] = (
    MergeRecipe(
        name="v115_ties3_bal_s6_d80",
        w_h1=0.35,
        w_h2a=0.22,
        w_h2b=0.23,
        split_layer=6,
        trim_density=0.80,
        head_anchor_weight=0.25,
        rationale="Balanced 3-donor TIES-DSBM preserving L0..5 anchor, fusing H1+H2a+H2b on L6..23+head.",
    ),
    MergeRecipe(
        name="v115_ties3_ent_s8_d80",
        w_h1=0.45,
        w_h2a=0.18,
        w_h2b=0.17,
        split_layer=8,
        trim_density=0.80,
        head_anchor_weight=0.25,
        rationale="Entity-binding/anti-sink heavy with L0..7 anchor lock for minimal DI 0.3 drift.",
    ),
    MergeRecipe(
        name="v115_ties3_know_s4_d85",
        w_h1=0.30,
        w_h2a=0.28,
        w_h2b=0.27,
        split_layer=4,
        trim_density=0.85,
        head_anchor_weight=0.20,
        rationale="Deeper L4..23 knowledge/code/syntax transfer for maximum CRUXEval/CLadder/WinoGrande lift.",
    ),
    MergeRecipe(
        name="v115_ties3_cons_s12_d75",
        w_h1=0.30,
        w_h2a=0.20,
        w_h2b=0.20,
        split_layer=12,
        trim_density=0.75,
        head_anchor_weight=0.35,
        rationale="Conservative classic s12 DSBM split (proven on Herb-150M Quad-DSBM v1.0).",
    ),
    MergeRecipe(
        name="v115_ties3_full_s0_d80",
        w_h1=0.32,
        w_h2a=0.22,
        w_h2b=0.21,
        split_layer=0,
        trim_density=0.80,
        head_anchor_weight=0.25,
        rationale="Full-depth TIES task-vector merge (s0) testing whether lower-layer syntax edits help CRUXEval.",
    ),
    MergeRecipe(
        name="v115_ties3_lowalpha_s6_d80",
        w_h1=0.35,
        w_h2a=0.22,
        w_h2b=0.23,
        split_layer=6,
        lo_alpha=0.15,
        trim_density=0.80,
        head_anchor_weight=0.25,
        rationale="Soft lower-layer blend (lo_alpha=0.15 on L0..5) + TIES on L6..23.",
    ),
)


def resolve_donor_weights(
    recipe: MergeRecipe,
    donor_paths: Mapping[str, Path | None],
) -> list[tuple[Path, float]]:
    """Resolves active `(path, weight)` pairs for present donors, preserving total donor budget <= 1.0."""
    raw_pairs: list[tuple[str, Path, float]] = []
    for key, w in (("h1", recipe.w_h1), ("h2a", recipe.w_h2a), ("h2b", recipe.w_h2b)):
        p = donor_paths.get(key)
        if p is not None and float(w) > 0.0:
            raw_pairs.append((key, Path(p), float(w)))

    if not raw_pairs:
        raise ValueError("No valid donor paths with positive weights were supplied.")

    requested_total = sum(w for _, _, w in raw_pairs)
    target_total = min(0.95, float(recipe.w_h1 + recipe.w_h2a + recipe.w_h2b))
    # If a subset of donors is supplied (e.g. only H1 + H2a), rescale proportionally up to target_total
    # capped at 0.80 so we never exceed anchor safety when running 1- or 2-donor partial merges.
    if len(raw_pairs) < 3 and requested_total > 0.0:
        cap = min(target_total, 0.75)
        scale = cap / requested_total if requested_total < cap else 1.0
    else:
        scale = 1.0 if requested_total <= 1.0 else (1.0 / requested_total)

    return [(p, round(w * scale, 6)) for _, p, w in raw_pairs]


def run_merge_grid(
    anchor_dir: Path,
    donor_paths: Mapping[str, Path | None],
    out_root: Path,
    *,
    recipes: Sequence[MergeRecipe] = DEFAULT_3DONOR_GRID,
    calibrate_val_pq: Path | None = None,
    device_spec: str = "cuda:0",
    dry_run: bool = False,
) -> dict[str, Any]:
    """Executes the TIES-DSBM recipe grid and writes `merge_manifest.json`."""
    t0 = time.perf_counter()
    entries: list[dict[str, Any]] = []

    if not dry_run:
        out_root.mkdir(parents=True, exist_ok=True)

    for rec in recipes:
        donors = resolve_donor_weights(rec, donor_paths)
        cand_dir = out_root / rec.name
        item: dict[str, Any] = {
            "name": rec.name,
            "out_dir": str(cand_dir),
            "recipe": asdict(rec),
            "resolved_donors": [{"path": str(p), "weight": w} for p, w in donors],
            "anchor_weight_upper": round(1.0 - sum(w for _, w in donors), 6),
            "dry_run": bool(dry_run),
        }
        if not dry_run:
            t_m = time.perf_counter()
            ties_dsbm_merge(
                anchor_dir,
                donors,
                split_layer=rec.split_layer,
                lo_alpha=rec.lo_alpha,
                trim_density=rec.trim_density,
                sign_consensus=rec.sign_consensus,
                head_anchor_weight=rec.head_anchor_weight,
                out_dir=cand_dir,
            )
            item["merge_elapsed_s"] = round(time.perf_counter() - t_m, 2)
            if calibrate_val_pq is not None:
                cal = fit_bundle_calibrator_on_val(cand_dir, calibrate_val_pq, device_spec=device_spec)
                item["cal_fit"] = {"cal_a": cal["cal_a"], "cal_b": cal["cal_b"]}
        entries.append(item)

    manifest = {
        "updated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "anchor_dir": str(anchor_dir),
        "donors": {k: (str(v) if v is not None else None) for k, v in donor_paths.items()},
        "dry_run": bool(dry_run),
        "candidates": entries,
    }
    if not dry_run:
        (out_root / "merge_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="3-Donor v1.1.5 TIES-DSBM Merge Driver")
    ap.add_argument(
        "--anchor",
        type=Path,
        default=Path.home() / "bucket/ablation_20261129/herb150m_v114_campaign_r2/release_v114_pack/bf16",
    )
    ap.add_argument("--h1", type=Path, default=None, help="H1 entity_other_v1 donor dir")
    ap.add_argument("--h2a", type=Path, default=None, help="H2a Code/Causal/Math donor dir (bubbles)")
    ap.add_argument("--h2b", type=Path, default=None, help="H2b Broad STEM/Coref/NLI donor dir (banana)")
    ap.add_argument("--out-root", type=Path, required=True)
    ap.add_argument("--only", type=str, default="", help="Comma-separated subset of recipe names")
    ap.add_argument("--calibrate-val", type=Path, default=None, help="Optional v11_val_balanced.parquet for cal refit")
    ap.add_argument("--device", type=str, default="cuda:0")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args(argv)

    donor_paths: dict[str, Path | None] = {"h1": args.h1, "h2a": args.h2a, "h2b": args.h2b}
    recipes = DEFAULT_3DONOR_GRID
    if args.only.strip():
        want = {x.strip() for x in args.only.split(",") if x.strip()}
        recipes = tuple(r for r in DEFAULT_3DONOR_GRID if r.name in want)
        if not recipes:
            raise SystemExit(f"No recipes matched --only={args.only!r}")

    manifest = run_merge_grid(
        args.anchor,
        donor_paths,
        args.out_root,
        recipes=recipes,
        calibrate_val_pq=args.calibrate_val,
        device_spec=args.device,
        dry_run=args.dry_run,
    )
    print(json.dumps(manifest, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
