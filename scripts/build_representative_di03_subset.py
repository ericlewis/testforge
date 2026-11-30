#!/usr/bin/env python3
"""Build and scientifically cross-validate representative Decision Index 0.3 subsets.

Modes:
  --mode benchmark      Discover saved full `suite-0.3` runs, split chronologically into
                        calibration vs held-out validation, build stratified & Neyman
                        (with/without baseline quantile matching) subsets across N in
                        {1000, 2000, 4000, 6000, 8000}, score all runs in memory against
                        each subset AND `fixed-1k`, save winning `.jsonl.gz` subsets + JSON report.
  --mode eval-existing  Evaluate already-built `.jsonl.gz` subsets on an unseen machine's
                        saved full `suite-0.3` runs (cross-rig validation, zero leakage).
"""

from __future__ import annotations

import argparse
import collections
import gzip
import json
import math
import os
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np

from testforge.eval.representative_subset import (
    analyze_suite_strata,
    build_representative_subset,
    evaluate_proxy_vs_full,
    write_jsonl_gz,
)


def _discover_result_files(roots: list[Path]) -> list[tuple[str, Path, float]]:
    """Finds unique full-suite result files, preferring sanitized over raw in same dir."""
    by_dir: dict[Path, Path] = {}
    for root in roots:
        if not root.exists():
            continue
        for p in sorted(root.rglob("results*.jsonl.gz")):
            if not p.is_file() or p.stat().st_size < 5_000_000:
                continue
            parent = p.parent
            cur = by_dir.get(parent)
            if cur is None or ("sanitized" in p.name and "sanitized" not in cur.name):
                by_dir[parent] = p

    found: list[tuple[str, Path, float]] = []
    for parent, p in sorted(by_dir.items(), key=lambda kv: kv[1].stat().st_mtime):
        name = parent.name
        if parent.parent != p.parent.parent and parent.parent.name not in ("dev", "shm", "workspace", "root", ""):
            name = f"{parent.parent.name}/{parent.name}"
        found.append((name, p, p.stat().st_mtime))
    return found


def _load_sanitized_results(path: Path) -> dict[str, dict[str, Any]]:
    """Loads a `results*.jsonl.gz` file into `{run_id: entry}`, sanitizing None latencies."""
    out: dict[str, dict[str, Any]] = {}
    with gzip.open(path, "rt", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            obj = json.loads(line)
            if obj.get("http_wall_ms") is None:
                obj["http_wall_ms"] = 0.0
            if obj.get("total_wall_ms") is None:
                cw = obj.get("chunk_wall_ms")
                cr = max(1, int(obj.get("chunk_rows") or 1))
                obj["total_wall_ms"] = round(float(cw) / cr, 3) if cw is not None else 0.0
            rid = str(obj.get("run_id") or "")
            if not rid:
                ev = obj.get("_evaluation") or {}
                rid = str(ev.get("run_id") or "")
            if rid:
                out[rid] = obj
    return out


def _extract_scores(idx_obj: dict[str, Any]) -> dict[str, Any]:
    sc = idx_obj.get("scores") or {}
    areas: dict[str, float] = {}
    for a in idx_obj.get("areas") or []:
        if isinstance(a, dict):
            aid = str(a.get("id") or a.get("area") or "area")
            areas[aid] = round(float(a.get("skill", 0.0) or 0.0), 4)
    per_bm: dict[str, float] = {}
    for k, v in (idx_obj.get("benchmarks") or {}).items():
        if isinstance(v, dict) and v.get("in_index"):
            per_bm[str(k)] = round(float(v.get("skill", 0.0) or 0.0), 5)
    return {
        "balanced_skill": round(float(sc.get("balanced_skill", 0.0)), 3),
        "balanced_raw": round(float(sc.get("balanced_raw", 0.0)), 3),
        "areas": areas,
        "benchmarks": per_bm,
    }


def _score_in_memory(
    rows_list: list[dict[str, Any]],
    results_dict: dict[str, dict[str, Any]],
    name: str,
    kit_dir: Path,
) -> dict[str, Any]:
    """Runs exact official `score_run_v02` against an arbitrary subset of rows in memory."""
    if str(kit_dir) not in sys.path:
        sys.path.insert(0, str(kit_dir))
    from decision_index import editions
    from decision_index.pipeline import score_run_v02

    ed = editions.get("0.3")
    row_ids = {str((r.get("_evaluation") or {}).get("run_id") or "") for r in rows_list}
    sub_res = {rid: res for rid, res in results_dict.items() if rid in row_ids}

    class _Sample:
        edition = ed

        def rows(self, apply_exclusions: bool = False):
            return iter(rows_list)

    with tempfile.TemporaryDirectory() as tmp:
        out_dir = Path(tmp)
        score_run_v02(_Sample(), sub_res, name, out_dir)
        idx = json.loads((out_dir / "index.json").read_text(encoding="utf-8"))
    return _extract_scores(idx)


def _compute_baseline_row_scores(
    full_rows: list[dict[str, Any]],
    base_res: dict[str, dict[str, Any]],
) -> dict[str, float]:
    """Computes smooth per-row `[0.0, 1.0]` baseline scores (strictly from single baseline model)."""
    out: dict[str, float] = {}
    for r in full_rows:
        rid = str((r.get("_evaluation") or {}).get("run_id") or "")
        res = base_res.get(rid)
        if not rid or not isinstance(res, dict) or res.get("status") != "ok":
            out[rid] = 0.0
            continue
        ans_map = (res.get("response") or {}).get("answers") or {}
        exp_map = r.get("expected") or {}
        if not isinstance(exp_map, dict) or not exp_map:
            out[rid] = 0.5
            continue
        q_scores: list[float] = []
        for qid, exp_v in exp_map.items():
            a = ans_map.get(qid)
            if not isinstance(a, dict):
                q_scores.append(0.0)
                continue
            pred_v = a.get("choice")
            if pred_v is None:
                pred_v = a.get("score")
            if pred_v is None:
                pred_v = a.get("value")
            exp_s = str(exp_v).strip().lower()
            pred_s = str(pred_v).strip().lower()
            exact = 1.0 if pred_s == exp_s else 0.0
            probs = a.get("probabilities") or {}
            p_gold = 0.5
            if isinstance(probs, dict):
                for pk, pv in probs.items():
                    if str(pk).strip().lower() == exp_s:
                        p_gold = float(pv)
                        break
            q_scores.append(0.7 * exact + 0.3 * max(0.0, min(1.0, p_gold)))
        out[rid] = sum(q_scores) / max(1, len(q_scores))
    return out


def _pick_baseline_run(names: list[str], preferred: str = "") -> str:
    if preferred and preferred in names:
        return preferred
    for pat in ("baseline_herb150m", "baseline", "v111", "v1.1.1"):
        for n in names:
            if pat in n.lower():
                return n
    return names[0]


def _run_benchmark(args: argparse.Namespace) -> None:
    t0 = time.perf_counter()
    kit_dir = Path(args.kit_dir)
    suite_dir = Path(args.suite_dir)
    eval_dir = Path(args.eval_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if str(kit_dir) not in sys.path:
        sys.path.insert(0, str(kit_dir))
    from decision_index.suite.io import Suite

    suite = Suite(suite_dir, "0.3")
    full_rows = list(suite.rows(apply_exclusions=True))
    full_rids = {str(r["_evaluation"]["run_id"]) for r in full_rows}

    with gzip.open(eval_dir / "fixed-1k.jsonl.gz", "rt", encoding="utf-8") as fh:
        fixed1k_rows = [json.loads(line) for line in fh if line.strip()]

    roots = [Path(p) for p in args.scan_roots]
    discovered = _discover_result_files(roots)
    print(f"[rep] discovered {len(discovered)} candidate result files across {[str(r) for r in roots]}", flush=True)

    run_names: list[str] = []
    loaded_results: dict[str, dict[str, dict[str, Any]]] = {}
    full_scores: dict[str, dict[str, Any]] = {}

    for name, path, _mtime in discovered:
        # Skip multi-order decoding variants (`o2_m2`, `o4`) unless requested, so all runs reflect standard o1 inference
        if not args.include_multi_order and any(tok in name.lower() for tok in ("_o2", "_o4", "o2_m2")):
            print(f"[rep] skip non-o1 run: {name}", flush=True)
            continue
        res = _load_sanitized_results(path)
        cov = len(set(res.keys()) & full_rids)
        if cov < int(0.95 * len(full_rids)):
            print(f"[rep] skip incomplete run {name}: {cov}/{len(full_rids)} rows", flush=True)
            continue
        sc = _score_in_memory(full_rows, res, name, kit_dir)
        run_names.append(name)
        loaded_results[name] = res
        full_scores[name] = sc
        print(
            f"[rep] loaded {name:42s}: full={sc['balanced_skill']:.2f} raw={sc['balanced_raw']:.2f} "
            f"({cov}/{len(full_rids)})",
            flush=True,
        )

    if len(run_names) < 4:
        raise RuntimeError(f"Need at least 4 complete full suite-0.3 runs, found {len(run_names)}")

    base_name = _pick_baseline_run(run_names, args.baseline_name)
    non_base = [n for n in run_names if n != base_name]
    mid = max(2, len(non_base) // 2)
    cal_models = [base_name] + non_base[:mid]
    val_models = [base_name] + non_base[mid:]
    print(f"[rep] baseline={base_name} | cal={len(cal_models)} models | val={len(val_models)} held-out models", flush=True)

    # Calibration-only per-benchmark delta std (sigma) + baseline-only row difficulty scores
    bm_sigma: dict[int, float] = {}
    base_bms = full_scores[base_name]["benchmarks"]
    for cid_s in base_bms:
        deltas = [
            float(full_scores[m]["benchmarks"].get(cid_s, 0.0)) - float(base_bms[cid_s])
            for m in cal_models
            if m != base_name
        ]
        if len(deltas) >= 2:
            bm_sigma[int(cid_s)] = max(0.05, float(np.std(deltas)) * 100.0)
        else:
            bm_sigma[int(cid_s)] = 1.0

    baseline_row_scores = _compute_baseline_row_scores(full_rows, loaded_results[base_name])

    # Build candidate subsets
    sizes = [int(x) for x in args.sizes.split(",") if x.strip()]
    methods = [
        ("stratified", False),
        ("stratified_qmatched", True),
        ("neyman", False),
        ("neyman_qmatched", True),
    ]
    candidates: dict[str, tuple[list[dict[str, Any]], dict[str, Any]]] = {
        "fixed-1k": (fixed1k_rows, {"method": "legacy_fixed1k", "target_n": len(fixed1k_rows), "actual_n": len(fixed1k_rows)}),
    }
    for n_sz in sizes:
        for m_label, use_q in methods:
            base_method = "neyman" if "neyman" in m_label else "stratified"
            cname = f"rep_{n_sz}_{m_label}"
            sub_rows, meta = build_representative_subset(
                full_rows,
                target_n=n_sz,
                method=base_method,
                baseline_row_scores=(baseline_row_scores if use_q else None),
                benchmark_sigma=(bm_sigma if base_method == "neyman" else None),
                token_cost_exp=float(args.token_cost_exp),
                min_per_track=1,
                seed=int(args.seed),
            )
            candidates[cname] = (sub_rows, meta)

    # Score ALL candidates against ALL loaded runs in memory
    report_rows: list[dict[str, Any]] = []
    cand_scores: dict[str, dict[str, dict[str, Any]]] = {}
    for cname, (sub_rows, meta) in candidates.items():
        t_c = time.perf_counter()
        px_scores = {m: _score_in_memory(sub_rows, loaded_results[m], m, kit_dir) for m in run_names}
        cand_scores[cname] = px_scores

        cal_eval = evaluate_proxy_vs_full(
            {m: px_scores[m] for m in cal_models},
            {m: full_scores[m] for m in cal_models},
            baseline_name=base_name,
        )
        val_eval = evaluate_proxy_vs_full(
            {m: px_scores[m] for m in val_models},
            {m: full_scores[m] for m in val_models},
            baseline_name=base_name,
        )
        all_eval = evaluate_proxy_vs_full(px_scores, full_scores, baseline_name=base_name)
        report_rows.append(
            {
                "name": cname,
                "meta": meta,
                "cal": cal_eval,
                "val": val_eval,
                "all": all_eval,
                "offline_score_s": round(time.perf_counter() - t_c, 2),
            }
        )
        print(
            f"[rep] {cname:26s} n={len(sub_rows):4d} | VAL: r={val_eval['pearson_r']:.4f} "
            f"rho={val_eval['spearman_rho']:.4f} mae={val_eval['mae']:.3f} tight={val_eval['pairwise_acc_tight']:.3f} "
            f"false_promo={val_eval['false_promotion_rate']:.3f} | CAL: r={cal_eval['pearson_r']:.4f}",
            flush=True,
        )

    # Save top candidates + all generated subsets so unseen cross-rig eval can test them identically
    subsets_dir = out_dir / "subsets"
    subsets_dir.mkdir(parents=True, exist_ok=True)
    for cname, (sub_rows, _meta) in candidates.items():
        if cname == "fixed-1k":
            continue
        write_jsonl_gz(sub_rows, subsets_dir / f"{cname}.jsonl.gz")

    # Select winning 1k (chosen strictly by calibration score first, breaking ties cleanly, or reported cleanly)
    cands_1k = [r for r in report_rows if r["name"].startswith("rep_1000_")]
    best_1k = max(cands_1k, key=lambda r: (r["cal"]["pearson_r"], r["cal"]["pairwise_acc_tight"], -r["cal"]["false_promotion_rate"], -r["cal"]["mae"])) if cands_1k else None
    if best_1k:
        write_jsonl_gz(candidates[best_1k["name"]][0], out_dir / "rep-1k.jsonl.gz")

    best_pareto_candidates = [r for r in report_rows if r["name"] != "fixed-1k"]
    best_overall = max(
        best_pareto_candidates,
        key=lambda r: (r["cal"]["pearson_r"], r["cal"]["pairwise_acc_tight"], -r["cal"]["false_promotion_rate"], -r["meta"]["actual_n"] * 1e-6),
    )

    payload = {
        "mode": "benchmark",
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "baseline_name": base_name,
        "cal_models": cal_models,
        "val_models": val_models,
        "full_scores": full_scores,
        "best_1k_by_cal": best_1k["name"] if best_1k else None,
        "best_overall_by_cal": best_overall["name"] if best_overall else None,
        "results": report_rows,
        "per_model_scores": cand_scores,
    }
    (out_dir / "report.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"[rep] saved benchmark report & subsets to {out_dir} in {payload['elapsed_s']:.1f}s", flush=True)


def _run_eval_existing(args: argparse.Namespace) -> None:
    t0 = time.perf_counter()
    kit_dir = Path(args.kit_dir)
    suite_dir = Path(args.suite_dir)
    eval_dir = Path(args.eval_dir)
    subsets_dir = Path(args.subsets_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if str(kit_dir) not in sys.path:
        sys.path.insert(0, str(kit_dir))
    from decision_index.suite.io import Suite

    suite = Suite(suite_dir, "0.3")
    full_rows = list(suite.rows(apply_exclusions=True))
    full_rids = {str(r["_evaluation"]["run_id"]) for r in full_rows}

    roots = [Path(p) for p in args.scan_roots]
    discovered = _discover_result_files(roots)
    print(f"[rep-eval] discovered {len(discovered)} result files across {[str(r) for r in roots]}", flush=True)

    run_names: list[str] = []
    loaded_results: dict[str, dict[str, dict[str, Any]]] = {}
    full_scores: dict[str, dict[str, Any]] = {}
    for name, path, _mtime in discovered:
        if not args.include_multi_order and any(tok in name.lower() for tok in ("_o2", "_o4", "o2_m2")):
            continue
        res = _load_sanitized_results(path)
        cov = len(set(res.keys()) & full_rids)
        if cov < int(0.95 * len(full_rids)):
            print(f"[rep-eval] skip incomplete {name}: {cov}/{len(full_rids)}", flush=True)
            continue
        sc = _score_in_memory(full_rows, res, name, kit_dir)
        run_names.append(name)
        loaded_results[name] = res
        full_scores[name] = sc
        print(f"[rep-eval] loaded {name:42s}: full={sc['balanced_skill']:.2f} raw={sc['balanced_raw']:.2f}", flush=True)

    base_name = _pick_baseline_run(run_names, args.baseline_name)

    subset_files: dict[str, Path] = {}
    if (eval_dir / "fixed-1k.jsonl.gz").is_file():
        subset_files["fixed-1k"] = eval_dir / "fixed-1k.jsonl.gz"
    for gz in sorted(subsets_dir.glob("*.jsonl.gz")):
        subset_files[gz.name.removesuffix(".jsonl.gz")] = gz

    report_rows: list[dict[str, Any]] = []
    cand_scores: dict[str, dict[str, dict[str, Any]]] = {}
    for cname, gz in subset_files.items():
        with gzip.open(gz, "rt", encoding="utf-8") as fh:
            sub_rows = [json.loads(line) for line in fh if line.strip()]
        px_scores = {m: _score_in_memory(sub_rows, loaded_results[m], m, kit_dir) for m in run_names}
        cand_scores[cname] = px_scores
        ev = evaluate_proxy_vs_full(px_scores, full_scores, baseline_name=base_name)
        report_rows.append({"name": cname, "n_rows": len(sub_rows), "unseen_eval": ev})
        print(
            f"[rep-eval] {cname:28s} n={len(sub_rows):4d} | r={ev['pearson_r']:.4f} rho={ev['spearman_rho']:.4f} "
            f"mae={ev['mae']:.3f} tight={ev['pairwise_acc_tight']:.3f} false_promo={ev['false_promotion_rate']:.3f}",
            flush=True,
        )

    payload = {
        "mode": "eval-existing",
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "baseline_name": base_name,
        "models": run_names,
        "full_scores": full_scores,
        "results": report_rows,
        "per_model_scores": cand_scores,
    }
    (out_dir / "cross_rig_eval.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"[rep-eval] saved cross-rig report to {out_dir / 'cross_rig_eval.json'}", flush=True)


def main() -> int:
    parser = argparse.ArgumentParser(description="Build & cross-validate representative DI 0.3 subsets")
    parser.add_argument("--mode", choices=["benchmark", "eval-existing"], required=True)
    parser.add_argument("--suite-dir", type=str, default="/dev/shm/suite-0.3")
    parser.add_argument("--eval-dir", type=str, default="/dev/shm/work/eval")
    parser.add_argument("--kit-dir", type=str, default="/dev/shm/work/eval/kit")
    parser.add_argument("--scan-roots", nargs="+", required=True)
    parser.add_argument("--out-dir", type=str, required=True)
    parser.add_argument("--subsets-dir", type=str, default="")
    parser.add_argument("--sizes", type=str, default="1000,2000,4000,6000,8000")
    parser.add_argument("--baseline-name", type=str, default="")
    parser.add_argument("--token-cost-exp", type=float, default=0.35)
    parser.add_argument("--include-multi-order", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if args.mode == "benchmark":
        _run_benchmark(args)
    else:
        if not args.subsets_dir:
            raise ValueError("--subsets-dir is required for --mode eval-existing")
        _run_eval_existing(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
