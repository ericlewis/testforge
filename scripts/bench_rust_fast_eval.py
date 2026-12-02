#!/usr/bin/env python3
"""Wave 7 Rust (`herb-serve`) Fast `di_fixed1k` & `grade_v115` Benchmark & Parity Certifier.

Drives a local Wave 7 `herb-serve` binary (`--enable-cuda-graph`, optional
`--enable-native-fp8`) through `testforge.eval.di_herb_rust_engine` across:
  1. Official Decision Index `fixed-1k.jsonl.gz` (`1,000` rows, `7,739` questions)
     scored via `decision_index.scoring.score_run` -> exact `balanced_skill`.
  2. `grade_v115` `entity_other_v1` (`n=502`, `orders=1` + `demo01 orders=2`) + `ex418`.
  3. Optional head-to-head PyTorch parity verification (`<= 0.01` score delta).
"""

from __future__ import annotations

import argparse
import concurrent.futures
import gzip
import json
import sys
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from testforge.eval.di_herb_engine import Unsupported
from testforge.eval.di_herb_rust_engine import ManagedHerbServe, RustHerbClient


def run_fixed1k_rust(
    client: RustHerbClient,
    fixture_path: Path,
    kit_dir: Path,
    out_dir: Path,
    *,
    orders: int = 1,
    max_workers: int = 8,
    engine_name: str = "herb-rs-wave7",
) -> dict[str, Any]:
    """Run all 1,000 rows of `fixed-1k.jsonl.gz` concurrently against `herb-serve` and score via `decision_index`."""
    if str(kit_dir) not in sys.path:
        sys.path.insert(0, str(kit_dir))
    from decision_index import editions, runner
    from decision_index.pipeline import score_run
    import decision_index.scoring.report as _di_report

    with gzip.open(fixture_path, "rt", encoding="utf-8") as fh:
        rows = [json.loads(line) for line in fh if line.strip()]

    out_dir.mkdir(parents=True, exist_ok=True)
    results_path = out_dir / "results.jsonl"
    scored_dir = out_dir / "scored"
    scored_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.monotonic()

    def _eval_row(row: dict[str, Any]) -> dict[str, Any]:
        ev = row["_evaluation"]
        qs = row["questions"]
        row_t0 = time.monotonic()
        try:
            resp = client.predict(row["state"], qs, orders=orders, calibrate=True)
            wall_ms = round((time.monotonic() - row_t0) * 1000.0, 3)
            out_resp = {"model": resp["model"], "answers": resp["answers"]}
            runner.validate(qs, out_resp)
            return {
                **ev,
                "engine": engine_name,
                "status": "ok",
                "total_wall_ms": wall_ms,
                "infer_ms": resp.get("infer_ms"),
                "response": out_resp,
            }
        except Unsupported as exc:
            wall_ms = round((time.monotonic() - row_t0) * 1000.0, 3)
            return {
                **ev,
                "engine": engine_name,
                "status": "unsupported",
                "total_wall_ms": wall_ms,
                "error": str(exc)[:300],
            }

    records: list[dict[str, Any] | None] = [None] * len(rows)
    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, int(max_workers))) as pool:
        fut_to_idx = {pool.submit(_eval_row, r): i for i, r in enumerate(rows)}
        for fut in concurrent.futures.as_completed(fut_to_idx):
            records[fut_to_idx[fut]] = fut.result()

    elapsed_s = max(1e-6, time.monotonic() - t0)
    counts = {"ok": 0, "unsupported": 0, "other": 0}
    with results_path.open("w", encoding="utf-8") as fh:
        for rec in records:
            assert rec is not None
            st = rec.get("status")
            if st == "ok":
                counts["ok"] += 1
            elif st == "unsupported":
                counts["unsupported"] += 1
            else:
                counts["other"] += 1
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")

    class _Sample:
        edition = editions.get("0.3")

        def rows(self, apply_exclusions: bool = False):
            return iter(rows)

    orig_pct = getattr(_di_report, "percentile", None)
    orig_stats = getattr(_di_report, "statistics", None)
    orig_med = getattr(orig_stats, "median", None) if orig_stats is not None else None
    if callable(orig_pct):
        _di_report.percentile = lambda values, q: (
            None if not [v for v in values if v is not None] else orig_pct([v for v in values if v is not None], q)
        )
    if orig_stats is not None and callable(orig_med):
        orig_stats.median = lambda values: (
            None if not [v for v in values if v is not None] else orig_med([v for v in values if v is not None])
        )
    try:
        score_run(_Sample(), results_path, engine_name, scored_dir)
    finally:
        if callable(orig_pct):
            _di_report.percentile = orig_pct
        if orig_stats is not None and callable(orig_med):
            orig_stats.median = orig_med

    idx = json.loads((scored_dir / "index.json").read_text(encoding="utf-8"))
    bms = idx.get("benchmarks", {})
    return {
        "rows": len(rows),
        "counts": counts,
        "orders": int(orders),
        "workers": int(max_workers),
        "elapsed_s": round(elapsed_s, 3),
        "throughput_rows_per_sec": round(len(rows) / elapsed_s, 2),
        "balanced_skill": round(float(idx["scores"]["balanced_skill"]), 4),
        "balanced_raw": round(float(idx["scores"]["balanced_raw"]), 4),
        "breadth_skill": round(float(idx["scores"]["breadth_skill"]), 4),
        "sgd": round(float(bms.get("10", {}).get("skill", 0.0)) * 100.0, 2),
        "sb": round(float(bms.get("34", {}).get("skill", 0.0)) * 100.0, 2),
        "arcC": round(float(bms.get("27", {}).get("skill", 0.0)) * 100.0, 2),
        "nli4ct": round(float(bms.get("42", {}).get("skill", 0.0)) * 100.0, 2),
        "router": round(float(bms.get("6", {}).get("skill", 0.0)) * 100.0, 2),
        "results_path": str(results_path),
    }


def run_grade_v115_rust(
    client: RustHerbClient,
    entity_other_path: Path,
) -> dict[str, Any]:
    """Run `grade_v115` Suite 1 (`entity_other_v1`, `n=502`) + Suite 2 (`ex418`) through `RustHerbClient`."""
    from scripts.grade_v115_candidate import (
        evaluate_entity_other_suite,
        evaluate_ex418_suite,
        load_dataset_rows,
    )

    rows = load_dataset_rows(entity_other_path)
    t0 = time.monotonic()
    entity_other = evaluate_entity_other_suite(client, rows, batch_size=64, calibrate=True)
    ex418 = evaluate_ex418_suite(client)
    elapsed_s = max(1e-6, time.monotonic() - t0)
    return {
        "elapsed_s": round(elapsed_s, 3),
        "entity_other_rows": len(rows),
        "entity_other": entity_other,
        "ex418": ex418,
    }


def compare_grade_v115_parity(
    rust_res: dict[str, Any],
    pt_res: dict[str, Any],
    *,
    tol: float = 0.01,
) -> dict[str, Any]:
    """Compare key `grade_v115` accuracy / probability metrics between Rust and PyTorch."""
    checks = {
        "entity_other_overall_acc": (
            float(rust_res["entity_other"]["overall"]["acc"]),
            float(pt_res["entity_other"]["overall"]["acc"]),
        ),
        "paired_transfer_rate": (
            float(rust_res["entity_other"]["paired_transfer"]["decisive_pair_rate"]),
            float(pt_res["entity_other"]["paired_transfer"]["decisive_pair_rate"]),
        ),
        "demo01_o1_acc": (
            float(rust_res["entity_other"]["other_sink_demo01_o1"]["acc"]),
            float(pt_res["entity_other"]["other_sink_demo01_o1"]["acc"]),
        ),
        "demo01_o2_acc": (
            float(rust_res["entity_other"]["other_sink_demo01_o2"]["acc"]),
            float(pt_res["entity_other"]["other_sink_demo01_o2"]["acc"]),
        ),
        "ex418_unpaid_p_true": (
            float(rust_res["ex418"]["unpaid_p_true"]),
            float(pt_res["ex418"]["unpaid_p_true"]),
        ),
    }
    deltas = {
        k: {
            "rust": round(rv, 6),
            "pytorch": round(pv, 6),
            "abs_diff": round(abs(rv - pv), 6),
            "pass": abs(rv - pv) <= tol,
        }
        for k, (rv, pv) in checks.items()
    }
    max_diff = max(v["abs_diff"] for v in deltas.values())
    return {
        "tolerance": tol,
        "max_abs_diff": round(max_diff, 6),
        "pass": max_diff <= tol,
        "metrics": deltas,
    }


def main() -> None:
    p = argparse.ArgumentParser(description="Wave 7 Rust fast DI fixed-1k & grade_v115 certifier")
    p.add_argument("--model-dir", required=True, help="Local model directory for herb-serve")
    p.add_argument("--binary", default=None, help="Path to herb-serve binary")
    p.add_argument("--url", default=None, help="Existing herb-serve base URL (skip spawning)")
    p.add_argument("--mode", choices=["fixed1k", "grade_v115", "both"], default="both")
    p.add_argument("--fixed1k-path", default="/tmp/fast_eval_data/fixed-1k.jsonl.gz")
    p.add_argument("--kit-dir", default="/tmp/fast_eval_data/kit")
    p.add_argument("--entity-other-path", default="/tmp/fast_eval_data/entity_other_eval_sealed.jsonl")
    p.add_argument("--out-dir", default="/tmp/wave7_rust_eval_out")
    p.add_argument("--out-json", default=None)
    p.add_argument("--orders", type=int, default=1)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--enable-cuda-graph", action="store_true", default=True)
    p.add_argument("--no-cuda-graph", dest="enable_cuda_graph", action="store_false")
    p.add_argument("--enable-native-fp8", action="store_true", default=False)
    p.add_argument("--compare-pytorch-grade", action="store_true", default=False)
    p.add_argument("--parity-tol", type=float, default=0.01)
    args = p.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    server: ManagedHerbServe | None = None
    if args.url:
        base_url = args.url.rstrip("/")
        health_info: dict[str, Any] = {}
    else:
        server = ManagedHerbServe(
            model_dir=args.model_dir,
            binary_path=args.binary,
            default_orders=args.orders,
            enable_cuda_graph=args.enable_cuda_graph,
            enable_native_fp8=args.enable_native_fp8,
            warmup=True,
            log_path=str(out_dir / "herb_serve.log"),
        )
        base_url = server.start()
        health_info = dict(server.health_info)

    report: dict[str, Any] = {
        "model_dir": str(args.model_dir),
        "base_url": base_url,
        "enable_cuda_graph": bool(args.enable_cuda_graph),
        "enable_native_fp8": bool(args.enable_native_fp8),
        "health": health_info,
    }

    try:
        with RustHerbClient(base_url, model_id="ericlewis/herb-150m", max_workers=args.workers) as client:
            if not health_info:
                report["health"] = client.health()
            if args.mode in ("fixed1k", "both"):
                report["fixed1k"] = run_fixed1k_rust(
                    client,
                    Path(args.fixed1k_path),
                    Path(args.kit_dir),
                    out_dir / "fixed1k_rust",
                    orders=args.orders,
                    max_workers=args.workers,
                )
            if args.mode in ("grade_v115", "both"):
                report["grade_v115_rust"] = run_grade_v115_rust(client, Path(args.entity_other_path))
    finally:
        if server is not None:
            server.stop()

    if args.compare_pytorch_grade and args.mode in ("grade_v115", "both"):
        from scripts.grade_v115_candidate import (
            evaluate_entity_other_suite,
            evaluate_ex418_suite,
            load_dataset_rows,
            load_herb_model,
        )

        rows = load_dataset_rows(Path(args.entity_other_path))
        pt_model = load_herb_model(args.model_dir, device="cuda")
        t0 = time.monotonic()
        pt_entity = evaluate_entity_other_suite(pt_model, rows, batch_size=64, calibrate=True)
        pt_ex418 = evaluate_ex418_suite(pt_model)
        pt_elapsed = max(1e-6, time.monotonic() - t0)
        report["grade_v115_pytorch"] = {
            "elapsed_s": round(pt_elapsed, 3),
            "entity_other": pt_entity,
            "ex418": pt_ex418,
        }
        report["grade_v115_parity"] = compare_grade_v115_parity(
            report["grade_v115_rust"],
            report["grade_v115_pytorch"],
            tol=args.parity_tol,
        )

    out_json = Path(args.out_json) if args.out_json else (out_dir / "bench_rust_fast_eval.json")
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k not in ("grade_v115_rust", "grade_v115_pytorch")}, indent=2))
    if "grade_v115_rust" in report:
        print(
            "grade_v115_rust_elapsed_s:",
            report["grade_v115_rust"]["elapsed_s"],
            "overall_acc:",
            report["grade_v115_rust"]["entity_other"]["overall"]["acc"],
        )


if __name__ == "__main__":
    main()
