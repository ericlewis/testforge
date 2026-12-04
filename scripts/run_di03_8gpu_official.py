#!/usr/bin/env python3
"""8-GPU sharded official `apolinario/decision-index` `--edition 0.3` runner & packager.

Splits the canonical 0.3 suite rows deterministically across `N` GPUs (default 8), runs
`python -m decision_index run --engine testforge.eval.di_herb_engine:HerbEngine` in parallel
per GPU, merges shard `results.jsonl` deterministically in canonical order into
`results.jsonl.gz`, runs official `decision_index score --edition 0.3`, and auto-invokes
`scripts/package_di_submission.py` (strictly local; zero external PRs/pushes).
"""

from __future__ import annotations

import argparse
import gzip
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any, Iterable

from scripts.package_di_submission import render_submission_files, validate_run_dir


def shard_jsonl_round_robin(
    rows: Iterable[dict[str, Any]],
    num_shards: int,
    shard_dir: Path,
) -> tuple[list[Path], list[str]]:
    """Deterministically interleave rows across `num_shards` gzipped JSONL files.

    Interleaving balances long-context benchmarks evenly across GPUs.
    Returns `(shard_paths, canonical_run_ids)`.
    """
    if num_shards < 1:
        raise ValueError(f"num_shards must be >= 1, got {num_shards}")
    shard_dir.mkdir(parents=True, exist_ok=True)
    shard_paths = [shard_dir / f"shard_{i:02d}.jsonl.gz" for i in range(num_shards)]
    canonical_ids: list[str] = []

    handles = [gzip.open(p, "wt", encoding="utf-8") for p in shard_paths]
    try:
        for idx, row in enumerate(rows):
            if "run_id" in row:
                rid = str(row["run_id"])
            else:
                rid = str(row["_evaluation"]["run_id"])
            canonical_ids.append(rid)
            handles[idx % num_shards].write(json.dumps(row, separators=(",", ":")) + "\n")
    finally:
        for h in handles:
            h.close()

    return shard_paths, canonical_ids


def merge_shard_results(
    shard_result_files: list[Path],
    canonical_run_ids: list[str],
    out_dir: Path,
) -> tuple[Path, Path, dict[str, int]]:
    """Deterministically merge shard `results.jsonl` files in canonical `run_id` order.

    Writes both `results.jsonl` and `results.jsonl.gz` in `out_dir`.
    Raises `RuntimeError` if any expected `run_id` is missing or duplicated.
    """
    by_id: dict[str, dict[str, Any]] = {}
    duplicates = 0
    for path in shard_result_files:
        if not path.is_file():
            raise FileNotFoundError(f"Missing shard result file: {path}")
        opener = gzip.open if path.suffix == ".gz" else open
        with opener(path, "rt", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                rid = str(rec["run_id"])
                if rid in by_id:
                    duplicates += 1
                by_id[rid] = rec

    missing = [rid for rid in canonical_run_ids if rid not in by_id]
    if missing:
        raise RuntimeError(f"Missing {len(missing)} run_ids after merge (first 3: {missing[:3]})")
    if duplicates:
        raise RuntimeError(f"Found {duplicates} duplicate run_ids across shards")

    out_dir.mkdir(parents=True, exist_ok=True)
    jsonl_path = out_dir / "results.jsonl"
    gz_path = out_dir / "results.jsonl.gz"
    counts: dict[str, int] = {"ok": 0, "unsupported": 0, "error": 0, "other": 0}

    with jsonl_path.open("w", encoding="utf-8") as raw_fh, gzip.open(gz_path, "wt", encoding="utf-8") as gz_fh:
        for rid in canonical_run_ids:
            rec = by_id[rid]
            st = rec.get("status")
            if st in counts:
                counts[st] += 1
            else:
                counts["other"] += 1
            encoded = json.dumps(rec, separators=(",", ":")) + "\n"
            raw_fh.write(encoded)
            gz_fh.write(encoded)

    return jsonl_path, gz_path, counts


def build_shard_command(
    *,
    python_exe: str,
    shard_rows_path: Path,
    shard_out_dir: Path,
    model: str,
    revision: str,
    max_seq_len: int,
    orders: int,
    engine: str = "testforge.eval.di_herb_engine:HerbEngine",
    batch_size: int | None = None,
    compact: bool = False,
) -> list[str]:
    """Build the exact `decision_index run --edition 0.3` CLI command for one GPU shard."""
    cmd = [
        python_exe,
        "-m",
        "decision_index",
        "run",
        "--edition",
        "0.3",
        "--rows",
        str(shard_rows_path),
        "--engine",
        engine,
        "--option",
        f"model={model}",
        "--option",
        f"revision={revision}",
        "--option",
        f"max_seq_len={max_seq_len}",
        "--option",
        f"orders={orders}",
    ]
    if batch_size is not None:
        cmd.extend(["--option", f"batch_size={int(batch_size)}"])
    if compact:
        cmd.append("--compact")
    cmd.extend(["--out", str(shard_out_dir)])
    return cmd


def _load_canonical_03_rows(suite_dir: Path, kit_dir: Path) -> Iterable[dict[str, Any]]:
    """Load canonical 0.3 rows using `decision_index` Suite/editions."""
    if str(kit_dir) not in sys.path:
        sys.path.insert(0, str(kit_dir))
    from decision_index import editions  # type: ignore

    iter_fn = getattr(editions, "iter_rows", None)
    if iter_fn is not None:
        return iter_fn("0.3", suite_dir)
    from decision_index.suite.io import Suite  # type: ignore

    return Suite(suite_dir, edition="0.3").rows(apply_exclusions=False)


def _run_chunk_worker(
    *,
    shard_path: Path,
    out_dir: Path,
    kit_dir: Path,
    engine_spec: str,
    model: str,
    revision: str,
    max_seq_len: int,
    orders: int,
    batch_size: int | None,
    chunk_rows: int,
    compact: bool,
) -> int:
    """Process one GPU shard in length-sorted cross-row chunks (`--chunk-rows > 1`)."""
    import time

    if str(kit_dir) not in sys.path:
        sys.path.insert(0, str(kit_dir))
    from decision_index.engines import Unsupported, load_engine, validate  # type: ignore
    from decision_index.suite.io import read_jsonl  # type: ignore

    out_dir.mkdir(parents=True, exist_ok=True)
    opts: dict[str, Any] = {
        "model": model,
        "revision": revision,
        "max_seq_len": max_seq_len,
        "orders": orders,
    }
    if batch_size is not None:
        opts["batch_size"] = int(batch_size)

    engine = load_engine(engine_spec, **opts)
    engine.synchronize()
    engine.warmup()
    engine.synchronize()

    has_batch = callable(getattr(engine, "evaluate_many", None))
    results_path = out_dir / "results.jsonl"
    ok_cnt = 0
    unsup_cnt = 0
    t_all = time.perf_counter()

    def _flush(buf: list[dict[str, Any]], out_fh: Any) -> None:
        nonlocal ok_cnt, unsup_cnt
        t0 = time.perf_counter()
        if has_batch:
            pair_list = [(r["state"], r["questions"]) for r in buf]
            outs = engine.evaluate_many(pair_list)
        else:
            outs = []
            for r in buf:
                try:
                    resp, _ = engine(r["state"], r["questions"])
                    outs.append((resp, None))
                except Unsupported as exc:
                    outs.append((None, str(exc)))

        elapsed_s = max(1e-9, time.perf_counter() - t0)
        amortized_ms = round((elapsed_s * 1000.0) / max(1, len(buf)), 2)
        timing_meta = {
            "timing_granularity": "chunk",
            "per_request_timing_available": False,
            "chunk_wall_ms": round(elapsed_s * 1000.0, 2),
            "chunk_rows": len(buf),
            "chunk_rows_per_sec": round(len(buf) / elapsed_s, 2),
            "total_wall_ms": amortized_ms,
            "model_request_wall_ms": amortized_ms,
        }
        for row, (resp, err) in zip(buf, outs):
            ev = row["_evaluation"]
            qs = row["questions"]
            if resp is not None:
                validate(qs, resp)
                rec: dict[str, Any] = {
                    **ev,
                    "engine": engine_spec,
                    "status": "ok",
                    **timing_meta,
                    "response": resp,
                }
                if not compact:
                    rec["payload"] = {"state": row["state"], "questions": qs}
                ok_cnt += 1
            else:
                rec = {
                    **ev,
                    "engine": engine_spec,
                    "status": "unsupported",
                    **timing_meta,
                    "error": err or "unsupported",
                }
                unsup_cnt += 1
            out_fh.write(json.dumps(rec, separators=(",", ":"), ensure_ascii=False) + "\n")
        out_fh.flush()

    with results_path.open("w", encoding="utf-8") as out_fh:
        buf: list[dict[str, Any]] = []
        for row in read_jsonl(shard_path):
            buf.append(row)
            if len(buf) >= chunk_rows:
                _flush(buf, out_fh)
                buf.clear()
                if (ok_cnt + unsup_cnt) % (chunk_rows * 2) == 0:
                    tot_s = max(1e-6, time.perf_counter() - t_all)
                    print(
                        json.dumps(
                            {
                                "event": "chunk_progress",
                                "shard": shard_path.name,
                                "completed": ok_cnt + unsup_cnt,
                                "ok": ok_cnt,
                                "unsupported": unsup_cnt,
                                "rows_per_sec": round((ok_cnt + unsup_cnt) / tot_s, 2),
                                "elapsed_s": round(tot_s, 1),
                            }
                        ),
                        flush=True,
                    )
        if buf:
            _flush(buf, out_fh)
            buf.clear()

    engine.close()
    tot_s = max(1e-6, time.perf_counter() - t_all)
    print(
        json.dumps(
            {
                "event": "chunk_done",
                "shard": shard_path.name,
                "completed": ok_cnt + unsup_cnt,
                "ok": ok_cnt,
                "unsupported": unsup_cnt,
                "rows_per_sec": round((ok_cnt + unsup_cnt) / tot_s, 2),
                "elapsed_s": round(tot_s, 1),
            }
        ),
        flush=True,
    )
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--suite-dir", type=Path, required=False, help="Path to staged suite-0.3/ directory")
    p.add_argument("--kit-dir", type=Path, required=True, help="Path to apolinario/decision-index clone")
    p.add_argument("--out-dir", type=Path, required=True, help="Output directory for merged run + packet")
    p.add_argument("--model", default="ericlewis/herb-150m")
    p.add_argument("--revision", required=True, help="Exact 40-char HF commit SHA")
    p.add_argument("--release-tag", default="v1.1.5")
    p.add_argument("--gpus", type=int, default=8)
    p.add_argument("--max-seq-len", type=int, default=32768)
    p.add_argument("--orders", type=int, default=1)
    p.add_argument("--engine", default="testforge.eval.di_herb_engine:HerbEngine")
    p.add_argument("--batch-size", type=int, default=None)
    p.add_argument("--chunk-rows", type=int, default=1)
    p.add_argument("--rows-file", type=Path, default=None, help="Optional subset rows JSONL(.gz) (e.g. fixed-1k.jsonl.gz screen)")
    p.add_argument("--compact", action="store_true")
    p.add_argument("--hardware", default="8x NVIDIA GPU (sharded 1 GPU/process)")
    p.add_argument("--kit-commit", default="<KIT_COMMIT_SHA>")
    p.add_argument("--dry-run", action="store_true", help="Shard rows and print worker commands without running")
    p.add_argument("--worker-shard", type=Path, default=None, help=argparse.SUPPRESS)
    args = p.parse_args(argv)

    if args.worker_shard is not None:
        return _run_chunk_worker(
            shard_path=args.worker_shard,
            out_dir=args.out_dir,
            kit_dir=args.kit_dir,
            engine_spec=args.engine,
            model=args.model,
            revision=args.revision,
            max_seq_len=args.max_seq_len,
            orders=args.orders,
            batch_size=args.batch_size,
            chunk_rows=max(1, int(args.chunk_rows)),
            compact=args.compact,
        )
    if args.suite_dir is None:
        p.error("--suite-dir is required")

    shard_dir = args.out_dir / "shards"
    screen_rows: list[dict[str, Any]] | None = None
    if args.rows_file is not None:
        if str(args.kit_dir) not in sys.path:
            sys.path.insert(0, str(args.kit_dir))
        from decision_index.suite.io import read_jsonl  # type: ignore

        screen_rows = list(read_jsonl(args.rows_file))
        rows: Iterable[dict[str, Any]] = iter(screen_rows)
    else:
        rows = _load_canonical_03_rows(args.suite_dir, args.kit_dir)
    shard_paths, canonical_ids = shard_jsonl_round_robin(rows, args.gpus, shard_dir)

    repo_src = str(Path(__file__).resolve().parents[1] / "src")
    base_env = dict(os.environ)
    base_env["PYTHONPATH"] = f"{repo_src}:{args.kit_dir}:{base_env.get('PYTHONPATH', '')}".rstrip(":")
    base_env["HERB_MAX_SEQ_LEN"] = str(args.max_seq_len)
    base_env["HERB_ON_OVERFLOW"] = "error"

    procs: list[tuple[int, subprocess.Popen[str]]] = []
    shard_result_files: list[Path] = []
    for gpu_idx, shard_path in enumerate(shard_paths):
        shard_out = shard_dir / f"out_{gpu_idx:02d}"
        shard_result_files.append(shard_out / "results.jsonl")
        if int(args.chunk_rows) > 1:
            cmd = [
                sys.executable,
                str(Path(__file__).resolve()),
                "--worker-shard",
                str(shard_path),
                "--kit-dir",
                str(args.kit_dir),
                "--out-dir",
                str(shard_out),
                "--model",
                str(args.model),
                "--revision",
                str(args.revision),
                "--max-seq-len",
                str(args.max_seq_len),
                "--orders",
                str(args.orders),
                "--engine",
                str(args.engine),
                "--chunk-rows",
                str(int(args.chunk_rows)),
            ]
            if args.batch_size is not None:
                cmd.extend(["--batch-size", str(int(args.batch_size))])
            if args.compact:
                cmd.append("--compact")
        else:
            cmd = build_shard_command(
                python_exe=sys.executable,
                shard_rows_path=shard_path,
                shard_out_dir=shard_out,
                model=args.model,
                revision=args.revision,
                max_seq_len=args.max_seq_len,
                orders=args.orders,
                engine=args.engine,
                batch_size=args.batch_size,
                compact=args.compact,
            )
        if args.dry_run:
            print(f"[DRY-RUN GPU {gpu_idx}] CUDA_VISIBLE_DEVICES={gpu_idx} " + " ".join(cmd))
            continue
        env = dict(base_env)
        env["CUDA_VISIBLE_DEVICES"] = str(gpu_idx)
        procs.append((gpu_idx, subprocess.Popen(cmd, env=env, text=True)))

    if args.dry_run:
        print(json.dumps({"dry_run": True, "total_rows": len(canonical_ids), "shards": args.gpus}))
        return 0

    failed = []
    for gpu_idx, proc in procs:
        rc = proc.wait()
        if rc != 0:
            failed.append((gpu_idx, rc))
    if failed:
        raise RuntimeError(f"Shard workers failed: {failed}")

    jsonl_path, _gz_path, counts = merge_shard_results(shard_result_files, canonical_ids, args.out_dir)

    # Write compliant environment.json metadata
    (args.out_dir / "environment.json").write_text(
        json.dumps(
            {
                "provenance": {
                    "kind": "in_process",
                    "repo": args.model,
                    "revision": args.revision,
                    "max_seq_len": args.max_seq_len,
                    "on_overflow": "error",
                    "orders": args.orders,
                    "num_gpus": args.gpus,
                }
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    # Run official decision_index score --edition 0.3
    is_screen = screen_rows is not None
    if is_screen:
        if str(args.kit_dir) not in sys.path:
            sys.path.insert(0, str(args.kit_dir))
        from decision_index import editions  # type: ignore
        from decision_index.pipeline import score_run  # type: ignore

        class _SampleSuite:
            edition = editions.get("0.3")

            def rows(self, apply_exclusions: bool = False):
                _ = apply_exclusions
                return iter(screen_rows or [])

        score_run(_SampleSuite(), jsonl_path, args.engine, args.out_dir)
    else:
        score_cmd = [
            sys.executable,
            "-m",
            "decision_index",
            "score",
            "--edition",
            "0.3",
            "--results",
            str(jsonl_path),
            "--suite-dir",
            str(args.suite_dir),
            "--engine",
            args.engine,
            "--out",
            str(args.out_dir),
        ]
        subprocess.run(score_cmd, env=base_env, check=True)

    # Validate & auto-render turnkey submission packet (strictly local)
    report = validate_run_dir(args.out_dir, model_revision=args.revision, require_complete=not is_screen)
    if not report.ok:
        raise RuntimeError(f"Validation failed: {report.errors}")
    if is_screen:
        print(
            json.dumps(
                {
                    "ok": True,
                    "screen": True,
                    "public_index": report.public_index,
                    "raw_score": report.raw_score,
                    "breadth_score": report.breadth_score,
                    "completed": report.completed,
                    "counts": counts,
                }
            )
        )
        return 0

    files = render_submission_files(
        report,
        model_name="Herb-150M",
        model_repo=args.model,
        model_revision=args.revision,
        release_tag=args.release_tag,
        results_dataset="ericlewis/herb-150m-decision-index-results",
        results_dataset_sha="<RESULTS_DATASET_COMMIT_SHA>",
        run_subdir=f"runs/herb-150m-{args.release_tag}",
        kit_commit=args.kit_commit,
        hardware_summary=args.hardware,
        orders=args.orders,
    )
    packet_dir = args.out_dir / "submission_packet"
    packet_dir.mkdir(parents=True, exist_ok=True)
    for name, content in files.items():
        (packet_dir / name).write_text(content, encoding="utf-8")

    print(
        json.dumps(
            {
                "ok": True,
                "public_index": report.public_index,
                "counts": counts,
                "packet_dir": str(packet_dir),
            }
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
