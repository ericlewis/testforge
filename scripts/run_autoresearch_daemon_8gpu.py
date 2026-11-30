#!/usr/bin/env python3
"""Continuous 8-GPU Autonomous Autoresearch Daemon (v2) for Herb-150M.

Runs a self-improving wave loop on 8 GPUs (designed for 8x RTX PRO 6000 Blackwell):
  1. Scores `split.read` (n=1,121) & `split.check` (n=901) and runs calibrated,
     multi-GPU sharded active mining (`mine_clean_hard_slices`) over
     `v20_stage2_260k_karpo_kd.parquet` (pre-filtering noisy/high-entropy labels,
     SixGramFirewall, pretokenize length limits, KL band [0.12, 1.25], and
     per-source/domain quotas in <60s).
  2. Triages misses via `JevFailureTriager` + `JevStrategySelector`, then fans out
     12 parallel `gpt-6.2-sol` (`ultrafast`) proposers using DI 0.3 area-deficit
     weighted briefs (`build_deficit_proposer_briefs`) -> `SixGramFirewall` ->
     `JevSliceAnswerer` -> Herb KL pre-filter.
  3. Trains 8 calibrated donor arms (`build_daemon_arm_specs`, `soup=0.0`)
     concurrently across `CUDA_VISIBLE_DEVICES=0..7`.
  4. Runs cross-domain, high-anchor Depth-Stratified Basin Merging
     (`generate_dsbm_sweep_specs` + `dsbm_merge` with FP32 accumulation,
     head-donor anchor preservation, and optional WiSE anchor interpolation).
  5. Two-Stage Promotion Gate:
     - Stage 1: `select_stage2_shortlist` (excludes narrow raw specialists and
       guarantees safe high-anchor DSBM coverage).
     - Stage 2: 8-GPU DI 0.3 `fixed-1k` gate (`passes_fixed1k_gate` with strict
       per-area floors + cumulative negative-area cap + `choose_stage2_winner`).
  6. Periodic 8-GPU FULL Official DI 0.3 (`suite-0.3`) + sealed `test` audit,
     tracking `best_full_checkpoint` with automatic rollback if `full_skill`
     ever drops below `best_full_skill - 0.05`.

Clean stop: `touch <persist_dir>/STOP`.
"""

from __future__ import annotations

import argparse
import gc
import gzip
import hashlib
import json
import os
import random
import shutil
import subprocess
import sys
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

# Load ~/.config/testforge/secrets.env without ever logging values
_SEC_PATH = Path("~/.config/testforge/secrets.env").expanduser()
if _SEC_PATH.is_file():
    for _line in _SEC_PATH.read_text(encoding="utf-8").splitlines():
        if "=" in _line and not _line.strip().startswith("#"):
            _k, _v = _line.split("=", 1)
            os.environ.setdefault(_k.strip(), _v.strip().strip("\"'"))

import torch

from testforge.data.firewall import SixGramFirewall
from testforge.eval.representative_subset import stage_proxy_eval_dir
from testforge.flywheel.active_mining import (
    ActiveMiningConfig,
    build_deficit_proposer_briefs,
    mine_clean_hard_slices,
)
from testforge.flywheel.autoresearch_data import (
    DataSlice,
    EvalItem,
    EvalSplit,
    JevFailureTriager,
    JevSliceAnswerer,
    JevStrategySelector,
    JsonDiskCache,
    OpenAIRealtimeResponsesProposer,
    WarmInProcessHerbBackend,
    build_eval_firewall,
    build_family_stratified_split,
    evaluate_predictions,
    load_eval_items,
    paired_family_bootstrap,
    rank_and_filter_slices_with_herb,
    to_slice_candidates,
)
from testforge.training.dsbm_tournament import (
    DAEMON_ARM_SPECS,  # noqa: F401
    build_daemon_arm_specs,
    choose_stage2_winner,
    dsbm_merge,
    generate_dsbm_sweep_specs,
    passes_fixed1k_gate,
    passes_full_di03_gate,
    select_stage2_shortlist,
)
from testforge.training.lwf_lab import (
    LwFTrainConfig,
    ties_dsbm_merge,
    train_lwf_arm,
)

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_autoresearch_8gpu import (  # noqa: E402
    _build_firewalled_replay,
    _deserialize_slices,
    _export_eval_items_jsonl,
    _serialize_slices,
)


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def _atomic_replace_dir(src_dir: Path, dst_dir: Path) -> None:
    dst_dir.parent.mkdir(parents=True, exist_ok=True)
    staging = dst_dir.with_name(f".{dst_dir.name}.staging.{os.getpid()}")
    backup = dst_dir.with_name(f".{dst_dir.name}.old.{os.getpid()}")
    if staging.exists():
        shutil.rmtree(staging)
    if backup.exists():
        shutil.rmtree(backup)
    shutil.copytree(src_dir, staging)
    if dst_dir.exists():
        os.replace(dst_dir, backup)
    os.replace(staging, dst_dir)
    if backup.exists():
        shutil.rmtree(backup, ignore_errors=True)


def _parse_di03_index(idx_path: Path, name: str, mode: str, elapsed_s: float = 0.0) -> dict[str, Any]:
    idx = json.loads(idx_path.read_text(encoding="utf-8"))
    sc = idx.get("scores") or {}
    areas: dict[str, float] = {}
    raw_areas = idx.get("areas") or []
    if isinstance(raw_areas, list):
        for a in raw_areas:
            if isinstance(a, dict):
                ak = str(a.get("id") or a.get("area") or a.get("name") or "area")
                areas[ak] = round(float(a.get("skill", a.get("balanced_skill", 0.0)) or 0.0), 3)
    elif isinstance(raw_areas, dict):
        for k, v in sorted(raw_areas.items()):
            areas[str(k)] = round(float(v.get("skill", 0.0) if isinstance(v, dict) else v), 3)
    return {
        "name": name,
        "mode": mode,
        "balanced_skill": round(float(sc.get("balanced_skill", 0.0)), 2),
        "balanced_raw": round(float(sc.get("balanced_raw", 0.0)), 2),
        "areas": areas,
        "elapsed_s": round(float(elapsed_s), 1),
    }


def _run_di03_eval_clean(
    model_dir: Path,
    name: str,
    run_dir: Path,
    out_json: Path,
    *,
    mode: str = "fixed1k",
    eval_dir: Path = Path("/dev/shm/work/eval"),
    suite_dir: Path = Path("/dev/shm/work/suite-0.3"),
    kit_dir: Path = Path("/dev/shm/work/eval/kit"),
    gpus: int = 8,
) -> dict[str, Any]:
    """Runs 8-GPU DI 0.3 eval while suppressing expected NoneType latency traceback noise."""
    run_dir.mkdir(parents=True, exist_ok=True)
    cmd = [
        sys.executable,
        "-m",
        "testforge.eval.native_di03_8gpu",
        "--mode",
        mode,
        "--model-dir",
        str(model_dir),
        "--name",
        name,
        "--out-dir",
        str(run_dir),
        "--eval-dir",
        str(eval_dir),
        "--kit-dir",
        str(kit_dir),
        "--gpus",
        str(gpus),
        "--attn-implementation",
        "sdpa",
        "--orders",
        "1",
        "--no-wandb",
    ]
    if mode == "full":
        cmd.extend(["--suite-dir", str(suite_dir)])

    t0 = time.perf_counter()
    raw_path = run_dir / ("results.jsonl.gz" if mode == "full" else "results.jsonl")
    log_path = run_dir / "native_di03.log"
    if not raw_path.is_file():
        print(f"[8gpu] running DI 0.3 {mode} ({gpus} GPUs) for {name}: {model_dir}", flush=True)
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        combined = (proc.stdout or "") + ("\n" + proc.stderr if proc.stderr else "")
        log_path.write_text(combined, encoding="utf-8")
        if not raw_path.is_file():
            tail = "\n".join(combined.strip().splitlines()[-20:])
            raise FileNotFoundError(
                f"DI 0.3 {mode} failed (rc={proc.returncode}) without {raw_path}:\n{tail}"
            )
    else:
        print(f"[8gpu] reusing existing {raw_path} for {name}", flush=True)

    # Sanitize None latency fields before scoring so decision_index metrics.py never hits NoneType TypeError
    san_path = run_dir / ("results_sanitized.jsonl.gz" if mode == "full" else "results_sanitized.jsonl")
    in_open = (lambda p: gzip.open(p, "rt", encoding="utf-8")) if mode == "full" else (lambda p: p.open("r", encoding="utf-8"))
    out_open = (lambda p: gzip.open(p, "wt", encoding="utf-8", compresslevel=3)) if mode == "full" else (lambda p: p.open("w", encoding="utf-8"))
    with in_open(raw_path) as fin, out_open(san_path) as fout:
        for line in fin:
            if not line.strip():
                continue
            obj = json.loads(line)
            if obj.get("http_wall_ms") is None:
                obj.pop("http_wall_ms", None)
            if obj.get("total_wall_ms") is None:
                cw = obj.get("chunk_wall_ms")
                cr = max(1, int(obj.get("chunk_rows") or 1))
                obj["total_wall_ms"] = round(float(cw) / cr, 3) if cw is not None else 0.0
            fout.write(json.dumps(obj, ensure_ascii=False) + "\n")

    if str(kit_dir) not in sys.path:
        sys.path.insert(0, str(kit_dir))
    from decision_index import editions
    from decision_index.pipeline import score_run
    from decision_index.suite.io import Suite

    if mode == "fixed1k":
        with gzip.open(eval_dir / "fixed-1k.jsonl.gz", "rt", encoding="utf-8") as fh:
            fixed_rows = [json.loads(line) for line in fh if line.strip()]

        class _Sample:
            edition = editions.get("0.3")

            def rows(self, apply_exclusions: bool = False):
                return iter(fixed_rows)

        sample_obj: Any = _Sample()
    else:
        sample_obj = Suite(suite_dir, "0.3")

    scored_dir = run_dir / "scored"
    scored_dir.mkdir(parents=True, exist_ok=True)
    score_run(sample_obj, san_path, name, scored_dir)
    idx_path = scored_dir / "index.json"
    out_json.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(idx_path, out_json)

    summary = _parse_di03_index(idx_path, name, mode, elapsed_s=time.perf_counter() - t0)
    print(
        f"[8gpu] DI 0.3 {mode:7s} {name:24s}: balanced_skill={summary['balanced_skill']:.2f} "
        f"balanced_raw={summary['balanced_raw']:.2f} areas={summary['areas']} ({summary['elapsed_s']:.1f}s)",
        flush=True,
    )
    return summary


def _sync_to_hf_bucket(persist_dir: Path, bucket_uri: str, tag: str) -> None:
    if not bucket_uri:
        return
    hf_bin = shutil.which("hf") or str(Path(sys.executable).parent / "hf")
    if not Path(hf_bin).is_file():
        print(f"[daemon] HF bucket sync skipped ({tag}): hf CLI not found", flush=True)
        return
    env = {**os.environ, "HF_XET_HIGH_PERFORMANCE": "1"}
    cmd = [
        hf_bin,
        "buckets",
        "sync",
        str(persist_dir),
        bucket_uri,
        "--exclude",
        "*.tmp.*",
        "--exclude",
        "*.old.*",
        "--exclude",
        "*.staging.*",
        "--exclude",
        "jev_openai_cache/*",
    ]
    try:
        t0 = time.perf_counter()
        proc = subprocess.run(cmd, env=env, capture_output=True, text=True, check=False)
        if proc.returncode == 0:
            print(f"[daemon] HF bucket synced ({tag}) -> {bucket_uri} in {time.perf_counter() - t0:.1f}s", flush=True)
        else:
            err = (proc.stderr or proc.stdout or "").strip().splitlines()[-3:]
            print(f"[daemon] WARN HF bucket sync failed ({tag}, rc={proc.returncode}): {' | '.join(err)}", flush=True)
    except Exception as exc:
        print(f"[daemon] WARN HF bucket sync error ({tag}): {exc}", flush=True)


def _check_gpu_headroom(min_free_gb: float) -> tuple[bool, list[float]]:
    try:
        proc = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            check=False,
            timeout=10,
        )
        if proc.returncode != 0:
            return True, []
        free_gbs = [round(float(line.strip()) / 1024.0, 1) for line in proc.stdout.splitlines() if line.strip()]
        if not free_gbs:
            return True, []
        return all(gb >= float(min_free_gb) for gb in free_gbs), free_gbs
    except Exception:
        return True, []


def _filter_daemon_subset(slices: list[DataSlice], subset: str) -> list[DataSlice]:
    if subset == "all":
        return list(slices)
    if subset == "jev_only":
        jev = [s for s in slices if not s.slice_id.startswith("mined_") and not s.name.startswith("mined_")]
        return jev if sum(len(s.rows) for s in jev) >= 8 else list(slices)
    if subset in ("arts_know", "lang_nli", "tools_retr"):
        matched = [
            s
            for s in slices
            if s.topic == subset or subset in s.name.lower() or subset in s.topic.lower()
        ]
        if sum(len(s.rows) for s in matched) >= 16:
            return matched
        extra = [s for s in slices if s.topic in ("general", subset) or s in matched]
        return extra if sum(len(s.rows) for s in extra) >= 16 else list(slices)
    return list(slices)


def _propose_wave_parallel(
    *,
    wave_idx: int,
    round_idx: int,
    proposer_model: str,
    max_workers: int,
    triage_brief: str,
    strategy_guidance: str,
    cache: JsonDiskCache,
    area_scores: dict[str, float] | None = None,
    prev_area_scores: dict[str, float] | None = None,
    episodes_per_slice: int = 10,
) -> dict[str, Any]:
    brief_objs = build_deficit_proposer_briefs(
        area_scores=area_scores,
        prev_area_scores=prev_area_scores,
        triage_brief=triage_brief,
        strategy_guidance=strategy_guidance,
        max_workers=max_workers,
        wave_idx=wave_idx,
        round_idx=round_idx,
        episodes_per_slice=episodes_per_slice,
    )
    area_alloc: dict[str, int] = {}
    for b in brief_objs:
        area_alloc[b.area] = area_alloc.get(b.area, 0) + 1

    service_tier = "ultrafast" if "sol" in proposer_model else None
    reasoning_effort = "low" if "sol" in proposer_model else "none"

    def _run_one(pair: tuple[int, str]) -> tuple[dict[str, Any] | None, str | None]:
        idx, prompt = pair
        try:
            prop = OpenAIRealtimeResponsesProposer(
                model=proposer_model,
                service_tier=service_tier,
                reasoning_effort=reasoning_effort,
                text_verbosity="low",
                store=False,
                use_delta_turns=False,
                max_output_tokens=7500,
                cache=cache,
            )
            with prop:
                return prop.propose(prompt, call_idx=wave_idx * 1000 + round_idx * 100 + idx, max_actions=1), None
        except Exception as exc:
            return None, f"w{idx}: {exc}"

    t0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        outcomes = list(pool.map(_run_one, [(b.worker_idx, b.prompt) for b in brief_objs]))
    dt = time.perf_counter() - t0

    actions: list[dict[str, Any]] = []
    errors: list[str] = []
    out_toks = 0
    in_toks = 0
    for res, err in outcomes:
        if err is not None:
            errors.append(err)
            continue
        assert res is not None
        actions.extend(list(res.get("actions") or [])[:1])
        u = res.get("usage") or {}
        out_toks += int(u.get("output_tokens", 0) or 0)
        in_toks += int(u.get("input_tokens", 0) or 0)
    return {
        "actions": actions,
        "errors": errors,
        "area_alloc": area_alloc,
        "elapsed_s": round(dt, 2),
        "in_tokens": in_toks,
        "out_tokens": out_toks,
        "tok_per_s": round(out_toks / max(0.01, dt), 1),
    }


def _run_worker_arm(args: argparse.Namespace) -> None:
    t0 = time.perf_counter()
    arm_idx = int(args.worker_arm)
    wave_dir = Path(args.wave_dir)
    meta = json.loads((wave_dir / "wave_payload.json").read_text(encoding="utf-8"))

    lr_scale = float(meta.get("lr_scale", 1.0))
    steps_scale = float(meta.get("steps_scale", 1.0))
    specs = build_daemon_arm_specs(lr_scale=lr_scale, steps_scale=steps_scale)
    spec = specs[arm_idx]

    arm_dir = wave_dir / f"arm_{arm_idx}_{spec['name']}"
    arm_dir.mkdir(parents=True, exist_ok=True)

    all_slices = _deserialize_slices(meta["slices"])
    arm_slices = _filter_daemon_subset(all_slices, spec["subset"])
    check_items, _ = load_eval_items(wave_dir / "check_split.jsonl", seed=0)

    if meta.get("use_lwf_lab"):
        import pyarrow.parquet as pq

        replay_rows = pq.read_table(meta["replay_parquet"]).to_pylist()
        target_rows = [r for s in arm_slices for r in s.rows]
        ckpt_dir = arm_dir / "ckpt"
        lwf_cfg = LwFTrainConfig(
            max_steps=int(spec["steps"]),
            batch_size=int(spec["batch_size"]),
            grad_accum=int(spec["grad_accum"]),
            max_seq_len=int(meta.get("lwf_max_seq_len", max(16384, int(spec["max_seq_len"])))),
            max_tokens_per_batch=int(meta.get("lwf_max_tokens_per_batch", 24576)),
            gradient_checkpointing=False,
            encoder_lr=float(spec["enc_lr"]),
            head_lr=float(spec["head_lr"]),
            llrd=float(spec["llrd"]),
            slice_upsample_ratio=float(spec["upsample"]),
            distill_mode="switch_dual_t",
            alpha_kd=0.70,
            tau=2.0,
            beta_lwf=float(meta.get("beta_lwf", 1.5)),
            tau_lwf=2.0,
            replay_kd_weight=float(meta.get("replay_kd_weight", 0.0)),
            ema_mode="polyak",
            polyak_decay=0.992,
            seed=int(meta["seed"]) + int(spec["seed_off"]) * 23,
        )
        train_lwf_arm(
            meta["parent_ckpt"],
            target_rows,
            replay_rows,
            lwf_cfg,
            ckpt_dir,
            attn_implementation="auto",
        )
        warm = WarmInProcessHerbBackend(
            base_backbone=str(ckpt_dir),
            batch_size=8,
            eval_max_seq_len=32768,
            attention_mode="flat",
            seed=lwf_cfg.seed,
        )
        with warm:
            preds = warm.score(check_items, model_ref=str(ckpt_dir))
            metrics = evaluate_predictions(check_items, preds)
    else:
        # Note: `build_daemon_arm_specs` already scales enc_lr/head_lr by `lr_scale`.
        warm = WarmInProcessHerbBackend(
            base_backbone=meta["parent_ckpt"],
            replay_parquets=[meta["replay_parquet"]],
            max_steps=int(spec["steps"]),
            batch_size=int(spec["batch_size"]),
            grad_accum=int(spec["grad_accum"]),
            max_seq_len=int(spec["max_seq_len"]),
            eval_max_seq_len=8192,
            encoder_lr=float(spec["enc_lr"]),
            head_lr=float(spec["head_lr"]),
            llrd=float(spec["llrd"]),
            slice_upsample_ratio=float(spec["upsample"]),
            anchor_soup_weight=float(spec["soup"]),
            preserve_base_calibration=True,
            seed=int(meta["seed"]) + int(spec["seed_off"]) * 23,
        )
        with warm:
            ref = warm.train(arm_slices, step_tag=f"{meta['tag']}_arm{arm_idx}_{spec['name']}")
            preds = warm.score(check_items, model_ref=ref)
            metrics = evaluate_predictions(check_items, preds)
            ckpt_dir = warm.save_checkpoint(ref, arm_dir / "ckpt")

    res = {
        "arm_idx": arm_idx,
        "name": spec["name"],
        "subset": spec["subset"],
        "spec": spec,
        "num_slices": len(arm_slices),
        "num_rows": sum(len(s.rows) for s in arm_slices),
        "ckpt_dir": str(ckpt_dir),
        "check_overall": metrics["overall"],
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
    (arm_dir / "result.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    ov = metrics["overall"]
    print(
        f"[daemon-arm {arm_idx} {spec['name']:26s}] rows={res['num_rows']:4d} "
        f"acc={ov['accuracy']:.4f} soft_nll={ov['soft_nll']:.4f} ece={ov['ece']:.4f} ({res['elapsed_s']:.1f}s)",
        flush=True,
    )


def _run_daemon(args: argparse.Namespace) -> None:
    t_daemon_start = time.perf_counter()
    base_work = Path(args.base_work_root)
    persist_dir = Path(args.persist_dir)
    persist_dir.mkdir(parents=True, exist_ok=True)
    scratch_root = Path(args.scratch_root)
    scratch_root.mkdir(parents=True, exist_ok=True)
    (persist_dir / "daemon.pid").write_text(str(os.getpid()), encoding="utf-8")

    repo_root = Path(args.repo_root) if getattr(args, "repo_root", "") else (base_work / "repo")
    base_model = Path(args.base_model) if getattr(args, "base_model", "") else (base_work / "models/herb-150m")
    eval_cal_dir = Path(args.eval_cal_dir) if getattr(args, "eval_cal_dir", "") else (repo_root / "data_packs/karpo_master_v20")
    eval_dir = Path(args.eval_dir)
    suite_dir = Path(args.suite_dir)
    kit_dir = Path(args.kit_dir)
    stage2_pq = Path(args.stage2_pq)

    proxy_jsonl_arg = str(getattr(args, "proxy_eval_jsonl", "") or "").strip()
    if proxy_jsonl_arg:
        proxy_path = Path(proxy_jsonl_arg).expanduser().resolve()
        if not proxy_path.is_file():
            raise FileNotFoundError(f"Proxy eval JSONL.gz not found: {proxy_path}")
        stem = "".join(c if c.isalnum() or c in "-_" else "_" for c in proxy_path.name.removesuffix(".jsonl.gz"))
        sha8 = hashlib.sha256(str(proxy_path).encode("utf-8")).hexdigest()[:8]
        stage2_eval_dir = stage_proxy_eval_dir(eval_dir, proxy_path, scratch_root / f"proxy_eval_{stem}_{sha8}")
        proxy_eval_label = str(proxy_path)
    else:
        stage2_eval_dir = eval_dir
        proxy_eval_label = ""
    replay_12k = base_work / "data/replay_12000.parquet"
    accepted_slices_path = persist_dir / "accepted_jev_slices.jsonl"
    ledger_path = persist_dir / "waves_ledger.jsonl"
    status_path = persist_dir / "status.json"
    stop_file = persist_dir / "STOP"
    hf_bucket_uri = str(getattr(args, "hf_bucket_uri", "") or "").strip()

    best_ckpt = persist_dir / "best_checkpoint"
    best_full_ckpt = persist_dir / "best_full_checkpoint"
    ckpts_archive = persist_dir / "checkpoints"
    ckpts_archive.mkdir(parents=True, exist_ok=True)
    cache = JsonDiskCache(persist_dir / "jev_openai_cache")

    # 1. Fixed firewalled split (read=1121, check=901, test=1042) & DI 0.3 6-gram firewall
    pack_specs = [
        (eval_cal_dir / "v11_val_balanced.parquet", 1200),
        (eval_cal_dir / "nli_144_confirmation.parquet", 144),
        (eval_cal_dir / "when2call_pref_val.parquet", 600),
        (repo_root / "data_packs/negation_noul_v1/eval_sealed.jsonl", 320),
        (repo_root / "data_packs/evidence_conflict_v1/train.jsonl", 800),
    ]
    all_eval: list[EvalItem] = []
    for p, cap in pack_specs:
        loaded, _q = load_eval_items(p, max_items=cap, seed=args.seed)
        all_eval.extend(loaded)
    split: EvalSplit = build_family_stratified_split(all_eval, read_frac=0.40, check_frac=0.30, seed=args.seed)
    t_fw = time.perf_counter()
    firewall: SixGramFirewall = build_eval_firewall(split)
    fw_extra = 0
    seen_fw_paths: set[Path] = set()
    if (suite_dir / "manifest.json").is_file() and kit_dir.is_dir():
        try:
            if str(kit_dir) not in sys.path:
                sys.path.insert(0, str(kit_dir))
            from decision_index.suite.io import Suite

            suite = Suite(suite_dir, "0.3")
            seen_suite_ids: set[str] = set()
            for row in suite.rows(apply_exclusions=True):
                rid = str((row.get("_evaluation") or {}).get("run_id") or row.get("id") or "")
                if rid and rid in seen_suite_ids:
                    continue
                if rid:
                    seen_suite_ids.add(rid)
                st = row.get("state")
                if st is not None:
                    s = st if isinstance(st, str) else json.dumps(st, ensure_ascii=False, sort_keys=True)
                    firewall.add_protected(s)
                    fw_extra += 1
        except Exception as exc:
            print(f"[daemon] WARN full Suite(0.3) firewall fallback ({exc})", flush=True)

    for gz_path in (eval_dir / "fixed-1k.jsonl.gz", stage2_eval_dir / "fixed-1k.jsonl.gz", suite_dir / "selected-rows.jsonl.gz"):
        rp = gz_path.resolve() if gz_path.exists() else gz_path
        if rp in seen_fw_paths:
            continue
        seen_fw_paths.add(rp)
        if gz_path.is_file():
            with gzip.open(gz_path, "rt", encoding="utf-8") as fin:
                for line in fin:
                    if not line.strip():
                        continue
                    obj = json.loads(line)
                    st = obj.get("state")
                    if st is not None:
                        s = st if isinstance(st, str) else json.dumps(st, ensure_ascii=False, sort_keys=True)
                        firewall.add_protected(s)
                        fw_extra += 1
    print(
        f"[daemon] startup split read={len(split.read)} check={len(split.check)} test={len(split.test)} | "
        f"SixGramFirewall indexed +{fw_extra:,} DI 0.3 states in {time.perf_counter() - t_fw:.1f}s",
        flush=True,
    )
    replay_src_pq = Path(args.replay_src_pq) if getattr(args, "replay_src_pq", "") else None
    if replay_src_pq is not None and replay_src_pq.is_file():
        from run_autoresearch_lab_8gpu import _build_stratified_clean_replay

        replay_12k = persist_dir / "replay_stratified_40000.parquet"
        _build_stratified_clean_replay(
            replay_src_pq,
            replay_12k,
            firewall,
            target_rows=40000,
            max_per_source=1400,
            max_chars=140000,
            longctx_min_chars=5000,
            longctx_reserve=4000,
            seed=args.seed,
        )
    else:
        _build_firewalled_replay(stage2_pq, replay_12k, firewall, target_rows=12000, seed=args.seed)

    if not best_ckpt.is_dir():
        _atomic_replace_dir(base_model, best_ckpt)
    if not best_full_ckpt.is_dir():
        _atomic_replace_dir(best_ckpt, best_full_ckpt)

    # 2. Load or run baselines for `fixed-1k` and `full suite-0.3`
    baseline_dir = persist_dir / "baselines"
    baseline_dir.mkdir(parents=True, exist_ok=True)
    explicit_base_model = bool(getattr(args, "base_model", ""))
    baseline_fixed1k_arg = Path(args.baseline_fixed1k_json) if getattr(args, "baseline_fixed1k_json", "") else None
    baseline_full_arg = Path(args.baseline_full_json) if getattr(args, "baseline_full_json", "") else None
    prior_fixed = Path("/dev/shm/autoresearch_1k_20261129/out/di03_fixed1k_baseline_herb150m.json")
    prior_full = Path("/dev/shm/autoresearch_1k_20261129/out/di03_full_baseline_herb150m.json")

    if proxy_eval_label:
        fixed_base_json = baseline_dir / f"proxy_baseline_{stem}_{sha8}.json"
        if not fixed_base_json.is_file() and baseline_fixed1k_arg is not None and baseline_fixed1k_arg.is_file():
            shutil.copy2(baseline_fixed1k_arg, fixed_base_json)
    else:
        fixed_base_json = baseline_dir / "fixed1k_baseline.json"
        if not fixed_base_json.is_file():
            if baseline_fixed1k_arg is not None and baseline_fixed1k_arg.is_file():
                shutil.copy2(baseline_fixed1k_arg, fixed_base_json)
            elif (not explicit_base_model) and prior_fixed.is_file():
                shutil.copy2(prior_fixed, fixed_base_json)
    if fixed_base_json.is_file():
        cur_fixed = _parse_di03_index(fixed_base_json, "herb150m_baseline", "fixed1k")
    else:
        cur_fixed = _run_di03_eval_clean(
            best_ckpt, "herb150m_baseline", scratch_root / "base_fixed1k", fixed_base_json,
            mode="fixed1k", eval_dir=stage2_eval_dir, suite_dir=suite_dir, kit_dir=kit_dir, gpus=8,
        )

    full_base_json = baseline_dir / "full_baseline.json"
    if not full_base_json.is_file():
        if baseline_full_arg is not None and baseline_full_arg.is_file():
            shutil.copy2(baseline_full_arg, full_base_json)
        elif (not explicit_base_model) and prior_full.is_file():
            shutil.copy2(prior_full, full_base_json)
    if full_base_json.is_file():
        best_full = _parse_di03_index(full_base_json, "herb150m_baseline", "full")
    else:
        best_full = _run_di03_eval_clean(
            best_full_ckpt, "herb150m_baseline", scratch_root / "base_full", full_base_json,
            mode="full", eval_dir=eval_dir, suite_dir=suite_dir, kit_dir=kit_dir, gpus=8,
        )

    print(
        f"[daemon] baseline fixed-1k={cur_fixed['balanced_skill']:.2f} {cur_fixed['areas']} | "
        f"full suite-0.3={best_full['balanced_skill']:.2f} {best_full['areas']}",
        flush=True,
    )

    # Restore resume state if ledger already exists
    promotions_total = 0
    full_evals_done = 0
    consecutive_rejects = 0
    recent_rejected_notes: list[str] = []
    best_full_fixed: dict[str, Any] = dict(cur_fixed)
    prev_fixed_areas: dict[str, float] | None = None
    start_wave = 1
    if ledger_path.is_file():
        lines = [json.loads(l) for l in ledger_path.read_text(encoding="utf-8").splitlines() if l.strip()]
        if lines:
            last = lines[-1]
            start_wave = int(last.get("wave", 0)) + 1
            promotions_total = sum(1 for r in lines if r.get("promoted"))
            full_evals_done = sum(1 for r in lines if r.get("full_audit") is not None)
            if str(last.get("proxy_eval_jsonl", "")) == proxy_eval_label:
                if isinstance(last.get("cur_fixed"), dict):
                    cur_fixed = last["cur_fixed"]
                if isinstance(last.get("best_full_fixed"), dict):
                    best_full_fixed = last["best_full_fixed"]
            if isinstance(last.get("best_full"), dict):
                best_full = last["best_full"]
            if len(lines) >= 2 and isinstance((lines[-2].get("cur_fixed") or {}).get("areas"), dict):
                prev_fixed_areas = dict(lines[-2]["cur_fixed"]["areas"])
            print(
                f"[daemon] resuming from wave={start_wave} (promotions={promotions_total}, "
                f"cur_fixed={cur_fixed['balanced_skill']:.2f}, best_full={best_full['balanced_skill']:.2f})",
                flush=True,
            )

    recent_mined_ids: set[str] = set()
    recent_mined_queue: list[str] = []
    last_ece_delta = 0.0
    last_mean_kl: float | None = None

    def _write_status(state: str, wave: int, extra: dict[str, Any] | None = None) -> None:
        payload = {
            "pid": os.getpid(),
            "version": "v2",
            "state": state,
            "wave": wave,
            "max_waves": int(args.max_waves),
            "elapsed_h": round((time.perf_counter() - t_daemon_start) / 3600.0, 3),
            "max_hours": float(args.max_hours),
            "promotions_total": promotions_total,
            "full_evals_done": full_evals_done,
            "consecutive_rejects": consecutive_rejects,
            "cur_fixed": cur_fixed,
            "best_full": best_full,
            "proxy_eval_jsonl": proxy_eval_label,
            "best_checkpoint": str(best_ckpt),
            "best_full_checkpoint": str(best_full_ckpt),
            "updated_utc": _utc_now(),
        }
        if extra:
            payload.update(extra)
        _atomic_write_json(status_path, payload)

    _write_status("initialized", start_wave - 1)
    _sync_to_hf_bucket(persist_dir, hf_bucket_uri, "init")

    lr_scale = float(getattr(args, "lr_scale", 1.0))
    steps_scale = float(getattr(args, "steps_scale", 1.0))
    min_gpu_free_gb = float(getattr(args, "min_gpu_free_gb", 35.0))
    strict_full_gate = bool(getattr(args, "strict_full_gate", False))
    arm_specs = build_daemon_arm_specs(lr_scale=lr_scale, steps_scale=steps_scale)

    def _run_full_and_sealed_audit(
        ckpt_path: Path,
        audit_name: str,
        wave_dir: Path,
        full_json: Path,
    ) -> dict[str, Any]:
        full_dir = wave_dir / "full_audit"
        full_sum = _run_di03_eval_clean(
            ckpt_path,
            audit_name,
            full_dir,
            full_json,
            mode="full",
            eval_dir=eval_dir,
            suite_dir=suite_dir,
            kit_dir=kit_dir,
            gpus=8,
        )
        t_scorer = WarmInProcessHerbBackend(base_backbone=str(ckpt_path), batch_size=16, eval_max_seq_len=8192, seed=args.seed)
        with t_scorer:
            base_t_preds = t_scorer.score(split.test, model_ref=str(base_model))
            new_t_preds = t_scorer.score(split.test, model_ref=str(ckpt_path))
        del t_scorer
        gc.collect()
        torch.cuda.empty_cache()

        new_t_met = evaluate_predictions(split.test, new_t_preds)
        boot_nll = paired_family_bootstrap(split.test, base_t_preds, new_t_preds, metric="soft_nll", n_boot=1000, seed=0)
        full_delta = round(float(full_sum["balanced_skill"]) - float(best_full["balanced_skill"]), 3)
        return {
            "full_di03": full_sum,
            "full_delta_vs_best": full_delta,
            "sealed_test_overall": new_t_met["overall"],
            "sealed_test_boot_nll": boot_nll,
        }

    for wave_idx in range(start_wave, int(args.max_waves) + 1):
        elapsed_h = (time.perf_counter() - t_daemon_start) / 3600.0
        if stop_file.exists():
            print(f"[daemon] STOP file detected before wave {wave_idx}; exiting cleanly.", flush=True)
            _write_status("stopped_by_flag", wave_idx - 1)
            break
        if elapsed_h >= float(args.max_hours):
            print(f"[daemon] max_hours ({args.max_hours:.2f}h) reached before wave {wave_idx}; exiting cleanly.", flush=True)
            _write_status("stopped_max_hours", wave_idx - 1)
            break

        if min_gpu_free_gb > 0:
            ok_mem, free_gbs = _check_gpu_headroom(min_gpu_free_gb)
            retries = 0
            while not ok_mem and retries < 3:
                if stop_file.exists() or ((time.perf_counter() - t_daemon_start) / 3600.0) >= float(args.max_hours):
                    break
                print(
                    f"[daemon] WARN GPU contention before wave {wave_idx}: free GBs={free_gbs} < {min_gpu_free_gb:.1f} GB; "
                    f"backing off 60s ({retries + 1}/3)",
                    flush=True,
                )
                _write_status("gpu_contention_backoff", wave_idx - 1, {"free_gpu_gb": free_gbs})
                time.sleep(60)
                retries += 1
                ok_mem, free_gbs = _check_gpu_headroom(min_gpu_free_gb)
            if not ok_mem:
                print(
                    f"[daemon] WARN GPU contention persisted for wave {wave_idx} (free GBs={free_gbs}); skipping wave launch.",
                    flush=True,
                )
                continue

        t_wave = time.perf_counter()
        wave_dir = scratch_root / f"wave_{wave_idx:03d}"
        if wave_dir.exists():
            shutil.rmtree(wave_dir, ignore_errors=True)
        wave_dir.mkdir(parents=True, exist_ok=True)
        _write_status("running_wave", wave_idx, {"phase": "mining_and_triage"})

        try:
            # --- Phase A: Score read/check + calibrated multi-GPU active mining + deficit-weighted Jev synth ---
            parent_snapshot = wave_dir / "parent_ckpt"
            shutil.copytree(best_ckpt, parent_snapshot)

            scorer = WarmInProcessHerbBackend(
                base_backbone=str(parent_snapshot),
                batch_size=16,
                eval_max_seq_len=8192,
                seed=args.seed + wave_idx,
            )
            with scorer:
                read_preds = scorer.score(split.read, model_ref=str(parent_snapshot))
                check_preds_base = scorer.score(split.check, model_ref=str(parent_snapshot))
                base_read_met = evaluate_predictions(split.read, read_preds)
                base_check_met = evaluate_predictions(split.check, check_preds_base)

                mine_cfg = ActiveMiningConfig(
                    candidate_pool_size=int(args.mine_pool),
                    top_k_rows=int(args.mine_top_k),
                    num_gpus=int(getattr(args, "mine_gpus", 8)),
                    gpu_batch_size=32,
                    max_seq_len=8192,
                    seed=int(args.seed),
                )
                mined_slices, mine_stats = mine_clean_hard_slices(
                    stage2_pq=stage2_pq,
                    firewall=firewall,
                    scorer=scorer,
                    model_ref=str(parent_snapshot),
                    wave_idx=wave_idx,
                    seed=args.seed,
                    recent_row_ids=recent_mined_ids,
                    config=mine_cfg,
                    area_scores=cur_fixed.get("areas"),
                )
                for mid in mine_stats.get("kept_ids", []):
                    if mid not in recent_mined_ids:
                        recent_mined_ids.add(mid)
                        recent_mined_queue.append(mid)
                while len(recent_mined_queue) > 15000:
                    old_id = recent_mined_queue.pop(0)
                    recent_mined_ids.discard(old_id)

                print(
                    f"[wave {wave_idx}] baseline read_nll={base_read_met['overall']['soft_nll']:.4f} "
                    f"check_nll={base_check_met['overall']['soft_nll']:.4f} check_acc={base_check_met['overall']['accuracy']:.4f} | "
                    f"mined {mine_stats['selected_rows']}/{mine_stats['pool_size']} rows "
                    f"(kl={mine_stats['mean_selected_kl']:.3f}, max_src={mine_stats.get('max_source_count', 0)}, "
                    f"noisy_drop={mine_stats.get('noisy_label_dropped', 0)}, out_drop={mine_stats.get('kl_outlier_dropped', 0)}, "
                    f"domains={mine_stats['domain_counts']}) in {mine_stats['elapsed_s']:.1f}s",
                    flush=True,
                )

                with JevFailureTriager(model="jev-latest", cache=cache, max_concurrency=8, top_k=48) as triager:
                    tri = triager.triage_misses(split.read, read_preds, top_k=48)

                strategy_guidance = ""
                if recent_rejected_notes:
                    with JevStrategySelector(model="jev-latest", cache=cache) as selector:
                        strat = selector.select(
                            recent_rejected_notes,
                            triage_brief=tri.get("brief", ""),
                            mean_herb_jev_kl=last_mean_kl,
                            ece_delta=last_ece_delta,
                        )
                        strategy_guidance = f"[{strat.action}] {strat.guidance}"
                        print(f"[wave {wave_idx}] JevStrategySelector -> {strategy_guidance}", flush=True)

                jev_synth_slices: list[DataSlice] = []
                fw_totals = {"episodes_clean": 0, "contaminated_dropped": 0, "quality_dropped": 0, "questions_admitted": 0, "questions_quarantined": 0}
                synth_rounds = int(args.synth_rounds)
                with JevSliceAnswerer(model="jev-latest", cache=cache, enable_quality_gate=True) as answerer:
                    for r_idx in range(synth_rounds):
                        p_res = _propose_wave_parallel(
                            wave_idx=wave_idx,
                            round_idx=r_idx,
                            proposer_model=args.proposer_model,
                            max_workers=int(args.proposer_workers),
                            triage_brief=tri.get("brief", ""),
                            strategy_guidance=strategy_guidance,
                            cache=cache,
                            area_scores=cur_fixed.get("areas"),
                            prev_area_scores=prev_fixed_areas,
                            episodes_per_slice=10,
                        )
                        cands, _ = to_slice_candidates(p_res["actions"], jev_synth_slices, f"w{wave_idx}r{r_idx}")
                        with ThreadPoolExecutor(max_workers=min(len(cands), 8) or 1) as cpool:
                            jres = list(cpool.map(lambda c: answerer.answer_candidate(c, firewall), cands))
                        round_valid: list[DataSlice] = []
                        for ds, st in jres:
                            for fk in fw_totals:
                                fw_totals[fk] += int(st.get(fk, 0))
                            if ds is not None:
                                round_valid.append(ds)
                        try:
                            kept_r, pf = rank_and_filter_slices_with_herb(
                                round_valid, scorer, str(parent_snapshot), min_mean_kl=0.02, min_row_kl=0.01
                            )
                        except ValueError as exc:
                            print(f"[wave {wave_idx}] WARN synth r{r_idx} prefilter fallback ({exc})", flush=True)
                            kept_r, pf = round_valid, {"mean_kl": 0.0}
                        jev_synth_slices.extend(kept_r)
                        last_mean_kl = float(pf.get("mean_kl", 0.0))
                        r_rows = sum(len(s.rows) for s in kept_r)
                        print(
                            f"[wave {wave_idx}] synth r{r_idx}: prop={p_res['elapsed_s']:.1f}s "
                            f"({p_res['tok_per_s']} tok/s, errs={len(p_res['errors'])}, areas={p_res['area_alloc']}) "
                            f"| +{r_rows} high-KL jev rows (mean_kl={last_mean_kl:.3f})",
                            flush=True,
                        )

            # Free GPU 0 scorer completely before spawning 8 GPU workers
            del scorer
            gc.collect()
            torch.cuda.empty_cache()

            if stop_file.exists():
                print(f"[daemon] STOP file detected mid-wave {wave_idx}; stopping cleanly.", flush=True)
                shutil.rmtree(wave_dir, ignore_errors=True)
                _write_status("stopped_by_flag", wave_idx - 1)
                break

            # Small replay of previously accepted Jev slices (if any, up to 160 rows) for cumulative diversity
            replayed_jev: list[DataSlice] = []
            if accepted_slices_path.is_file():
                hist = [json.loads(l) for l in accepted_slices_path.read_text(encoding="utf-8").splitlines() if l.strip()]
                if hist:
                    rng_h = random.Random(args.seed + wave_idx)
                    rng_h.shuffle(hist)
                    sampled_rows: list[dict[str, Any]] = []
                    for ds_raw in hist[:16]:
                        sampled_rows.extend((ds_raw.get("rows") or [])[:12])
                        if len(sampled_rows) >= 160:
                            break
                    if sampled_rows:
                        replayed_jev.append(
                            DataSlice(
                                slice_id=f"accepted_jev_replay_w{wave_idx}",
                                name="accepted_jev_replay",
                                topic="lang_nli",
                                rationale="Replay of validated accepted Jev long-context slices from prior promoted waves.",
                                rows=sampled_rows[:160],
                                stats={"source": "accepted_jev_replay"},
                            )
                        )

            wave_slices = jev_synth_slices + mined_slices + replayed_jev
            jev_rows_cnt = sum(len(s.rows) for s in jev_synth_slices)
            mined_rows_cnt = sum(len(s.rows) for s in mined_slices)
            total_wave_rows = sum(len(s.rows) for s in wave_slices)
            print(
                f"[wave {wave_idx}] wave training pool: total={total_wave_rows} "
                f"(jev_synth={jev_rows_cnt}, mined_real={mined_rows_cnt}, accepted_replay={sum(len(s.rows) for s in replayed_jev)})",
                flush=True,
            )

            # --- Phase B: Launch 8 concurrent GPU worker arms ---
            _write_status("running_wave", wave_idx, {"phase": "training_8_arms", "wave_rows": total_wave_rows})
            _export_eval_items_jsonl(split.check, wave_dir / "check_split.jsonl")
            (wave_dir / "wave_payload.json").write_text(
                json.dumps(
                    {
                        "tag": f"wave{wave_idx:03d}",
                        "parent_ckpt": str(parent_snapshot),
                        "replay_parquet": str(replay_12k),
                        "seed": int(args.seed) + wave_idx * 101,
                        "lr_scale": lr_scale,
                        "steps_scale": steps_scale,
                        "use_lwf_lab": bool(getattr(args, "use_lwf_lab", False)),
                        "replay_kd_weight": float(getattr(args, "replay_kd_weight", 0.0)),
                        "beta_lwf": float(getattr(args, "beta_lwf", 1.5)),
                        "lwf_max_seq_len": int(getattr(args, "lwf_max_seq_len", 16384)),
                        "lwf_max_tokens_per_batch": int(getattr(args, "lwf_max_tokens_per_batch", 24576)),
                        "slices": _serialize_slices(wave_slices),
                    }
                ),
                encoding="utf-8",
            )

            t_arms = time.perf_counter()

            def _launch_arm(arm_idx: int) -> dict[str, Any] | None:
                env = {
                    **os.environ,
                    "CUDA_VISIBLE_DEVICES": str(arm_idx),
                    "PYTHONPATH": str(repo_root / "src"),
                    "TOKENIZERS_PARALLELISM": "false",
                }
                cmd = [
                    sys.executable,
                    str(Path(__file__).resolve()),
                    "--worker-arm",
                    str(arm_idx),
                    "--wave-dir",
                    str(wave_dir),
                ]
                proc = subprocess.run(cmd, env=env, check=False)
                r_path = wave_dir / f"arm_{arm_idx}_{arm_specs[arm_idx]['name']}/result.json"
                if proc.returncode == 0 and r_path.is_file():
                    return json.loads(r_path.read_text(encoding="utf-8"))
                return None

            with ThreadPoolExecutor(max_workers=len(arm_specs)) as apool:
                arm_raw = list(apool.map(_launch_arm, range(len(arm_specs))))
            arm_results = [r for r in arm_raw if r is not None]
            print(f"[wave {wave_idx}] {len(arm_results)}/{len(arm_specs)} GPU arms finished in {time.perf_counter() - t_arms:.1f}s", flush=True)
            if not arm_results:
                raise RuntimeError(f"Wave {wave_idx}: 0/{len(arm_specs)} GPU arms produced valid checkpoints")

            # Rank raw arms by Stage-1 `check` soft_nll improvement
            base_nll = float(base_check_met["overall"]["soft_nll"])
            base_acc = float(base_check_met["overall"]["accuracy"])
            base_ece = float(base_check_met["overall"]["ece"])

            candidates: list[dict[str, Any]] = []
            for r in arm_results:
                ov = r["check_overall"]
                gain = round(base_nll - float(ov["soft_nll"]), 6)
                ece_delta = round(float(ov["ece"]) - base_ece, 6)
                acc_delta = round(float(ov["accuracy"]) - base_acc, 6)
                candidates.append(
                    {
                        "name": r["name"],
                        "kind": "raw_arm",
                        "subset": r.get("subset") or (r.get("spec") or {}).get("subset", ""),
                        "spec": r.get("spec"),
                        "ckpt_dir": r["ckpt_dir"],
                        "check_overall": ov,
                        "check_gain": gain,
                        "ece_delta": ece_delta,
                        "acc_delta": acc_delta,
                    }
                )

            # --- Phase C: Cross-domain, high-anchor DSBM merge sweep ---
            _write_status("running_wave", wave_idx, {"phase": "dsbm_merge_and_check"})
            dsbm_specs = generate_dsbm_sweep_specs(
                candidates,
                base_check_overall=base_check_met["overall"],
            )

            scorer = WarmInProcessHerbBackend(base_backbone=str(parent_snapshot), batch_size=16, eval_max_seq_len=8192, seed=args.seed)
            with scorer:
                for m_spec in dsbm_specs:
                    m_dir = wave_dir / m_spec.name / "ckpt"
                    dsbm_merge(
                        parent_snapshot,
                        m_spec.donors,
                        split_layer=m_spec.split_layer,
                        lo_alpha=m_spec.lo_alpha,
                        out_dir=m_dir,
                        head_donors=m_spec.head_donors,
                        wise_alpha=m_spec.wise_alpha,
                    )
                    m_preds = scorer.score(split.check, model_ref=str(m_dir))
                    m_met = evaluate_predictions(split.check, m_preds)
                    ov = m_met["overall"]
                    gain = round(base_nll - float(ov["soft_nll"]), 6)
                    ece_delta = round(float(ov["ece"]) - base_ece, 6)
                    acc_delta = round(float(ov["accuracy"]) - base_acc, 6)
                    candidates.append(
                        {
                            "name": m_spec.name,
                            "kind": "dsbm",
                            "strategy": m_spec.strategy,
                            "anchor_weight": m_spec.anchor_weight,
                            "head_anchor_weight": m_spec.head_anchor_weight,
                            "wise_alpha": m_spec.wise_alpha,
                            "ckpt_dir": str(m_dir),
                            "check_overall": ov,
                            "check_gain": gain,
                            "ece_delta": ece_delta,
                            "acc_delta": acc_delta,
                        }
                    )
                    print(
                        f"[wave {wave_idx}] DSBM {m_spec.name:32s}: acc={ov['accuracy']:.4f} ({acc_delta:+.4f}) "
                        f"soft_nll={ov['soft_nll']:.4f} ({gain:+.4f}) ece={ov['ece']:.4f} ({ece_delta:+.4f})",
                        flush=True,
                    )
                raw_top = sorted(
                    [c for c in candidates if c["kind"] == "raw_arm"],
                    key=lambda x: -x["check_gain"],
                )
                if len(raw_top) >= 3:
                    d0, d1, d2 = Path(raw_top[0]["ckpt_dir"]), Path(raw_top[1]["ckpt_dir"]), Path(raw_top[2]["ckpt_dir"])
                    ties_specs = [
                        ("ties_dsbm_top3_s12_anc60", [(d0, 0.15), (d1, 0.13), (d2, 0.12)], 12, 0.80, 0.70, 0.60),
                        ("ties_dsbm_top3_s14_anc50_d70", [(d0, 0.20), (d1, 0.16), (d2, 0.14)], 14, 0.70, 0.65, 0.50),
                    ]
                    for t_name, t_donors, t_split, t_trim, t_head_anc, t_anc in ties_specs:
                        t_dir = wave_dir / t_name / "ckpt"
                        ties_dsbm_merge(
                            parent_snapshot,
                            t_donors,
                            split_layer=t_split,
                            lo_alpha=0.0,
                            trim_density=t_trim,
                            sign_consensus=True,
                            head_anchor_weight=t_head_anc,
                            out_dir=t_dir,
                        )
                        m_preds = scorer.score(split.check, model_ref=str(t_dir))
                        m_met = evaluate_predictions(split.check, m_preds)
                        ov = m_met["overall"]
                        gain = round(base_nll - float(ov["soft_nll"]), 6)
                        ece_delta = round(float(ov["ece"]) - base_ece, 6)
                        acc_delta = round(float(ov["accuracy"]) - base_acc, 6)
                        candidates.append(
                            {
                                "name": t_name,
                                "kind": "ties_dsbm",
                                "strategy": "ties_dsbm",
                                "anchor_weight": t_anc,
                                "head_anchor_weight": t_head_anc,
                                "wise_alpha": 1.0 - t_anc,
                                "ckpt_dir": str(t_dir),
                                "check_overall": ov,
                                "check_gain": gain,
                                "ece_delta": ece_delta,
                                "acc_delta": acc_delta,
                            }
                        )
                        print(
                            f"[wave {wave_idx}] TIES {t_name:32s}: acc={ov['accuracy']:.4f} ({acc_delta:+.4f}) "
                            f"soft_nll={ov['soft_nll']:.4f} ({gain:+.4f}) ece={ov['ece']:.4f} ({ece_delta:+.4f})",
                            flush=True,
                        )
            del scorer
            gc.collect()
            torch.cuda.empty_cache()

            # Stage 1 shortlist (excludes narrow raw specialists; guarantees safe high-anchor DSBM coverage)
            shortlist = select_stage2_shortlist(candidates)
            if not shortlist and candidates:
                best_h = max(candidates, key=lambda x: x["check_gain"])
                last_ece_delta = best_h["ece_delta"]

            # --- Phase D: Stage 2 8-GPU DI 0.3 `fixed-1k` gate ---
            promoted = False
            promo_cand: dict[str, Any] | None = None
            promo_fixed: dict[str, Any] | None = None
            promo_msg = "Stage 1 check filter rejected all candidates"
            stage2_evals: list[dict[str, Any]] = []

            winner: dict[str, Any] | None = None
            winner_cand: dict[str, Any] | None = None
            winner_fixed: dict[str, Any] | None = None

            if shortlist:
                _write_status("running_wave", wave_idx, {"phase": "stage2_fixed1k_gate", "shortlist": [c["name"] for c in shortlist]})
                cand_by_name = {c["name"]: c for c in shortlist}
                for c in shortlist:
                    fx_dir = wave_dir / f"fixed1k_{c['name']}"
                    fx_json = fx_dir / "index.json"
                    fx_sum = _run_di03_eval_clean(
                        Path(c["ckpt_dir"]),
                        f"w{wave_idx}_{c['name']}",
                        fx_dir,
                        fx_json,
                        mode="fixed1k",
                        eval_dir=stage2_eval_dir,
                        suite_dir=suite_dir,
                        kit_dir=kit_dir,
                        gpus=8,
                    )
                    passed, sk_gain, a_deltas, msg = passes_fixed1k_gate(
                        fx_sum,
                        cur_fixed,
                        min_skill_gain=float(getattr(args, "min_skill_gain", 0.05)),
                        max_area_drop=float(getattr(args, "max_area_drop", 0.003)),
                        max_neg_area_sum=float(getattr(args, "max_neg_area_sum", 0.006)),
                    )
                    stage2_evals.append(
                        {
                            "name": c["name"],
                            "kind": c["kind"],
                            "check_gain": c["check_gain"],
                            "ece_delta": c["ece_delta"],
                            "fixed1k": fx_sum,
                            "passed": passed,
                            "skill_gain": sk_gain,
                            "area_deltas": a_deltas,
                            "msg": msg,
                        }
                    )
                    print(f"[wave {wave_idx}] Stage2 fixed-1k {c['name']:32s}: {'PASS' if passed else 'FAIL'} | {msg}", flush=True)

                winner = choose_stage2_winner(stage2_evals)
                if winner is not None:
                    winner_cand = cand_by_name[winner["name"]]
                    winner_fixed = winner["fixed1k"]
                    promo_msg = winner["msg"]
                else:
                    promo_msg = "; ".join(f"{e['name']}: {e['msg']}" for e in stage2_evals)

            full_audit: dict[str, Any] | None = None
            rolled_back = False

            def _commit_promotion(cand_info: dict[str, Any], fixed_info: dict[str, Any], msg: str) -> None:
                nonlocal promotions_total, consecutive_rejects, prev_fixed_areas, cur_fixed, last_ece_delta
                promotions_total += 1
                consecutive_rejects = 0
                recent_rejected_notes.clear()
                prev_fixed_areas = dict(cur_fixed.get("areas") or {})
                cur_fixed = fixed_info
                last_ece_delta = cand_info["ece_delta"]

                _atomic_replace_dir(Path(cand_info["ckpt_dir"]), best_ckpt)
                arch_dir = ckpts_archive / f"wave_{wave_idx:03d}_{cand_info['name']}"
                _atomic_replace_dir(best_ckpt, arch_dir)

                if jev_synth_slices:
                    with accepted_slices_path.open("a", encoding="utf-8") as afh:
                        for ds in jev_synth_slices:
                            afh.write(
                                json.dumps(
                                    {
                                        "wave": wave_idx,
                                        "slice_id": ds.slice_id,
                                        "topic": ds.topic,
                                        "rationale": ds.rationale,
                                        "rows": ds.rows,
                                    },
                                    ensure_ascii=False,
                                )
                                + "\n"
                            )

                print(
                    f"[wave {wave_idx}] PROMOTED #{promotions_total}: {cand_info['name']} -> "
                    f"fixed-1k={cur_fixed['balanced_skill']:.2f} ({msg})",
                    flush=True,
                )

            if strict_full_gate and winner_cand is not None and winner_fixed is not None:
                _write_status("running_wave", wave_idx, {"phase": "strict_full_suite_gate", "candidate": winner_cand["name"]})
                full_evals_done += 1
                full_json = ckpts_archive / f"wave_{wave_idx:03d}_full_suite.json"
                full_audit = _run_full_and_sealed_audit(
                    Path(winner_cand["ckpt_dir"]),
                    f"wave_{wave_idx:03d}_{winner_cand['name']}",
                    wave_dir,
                    full_json,
                )
                full_sum = full_audit["full_di03"]
                full_ok, _full_gain, full_area_deltas, full_gate_msg = passes_full_di03_gate(
                    full_sum,
                    best_full,
                    min_skill_gain=float(getattr(args, "full_min_gain", 0.01)),
                    max_area_drop=float(getattr(args, "full_max_area_drop", 0.005)),
                    max_neg_area_sum=float(getattr(args, "full_max_neg_area_sum", 0.010)),
                )
                full_audit["full_gate_passed"] = full_ok
                full_audit["full_gate_msg"] = full_gate_msg
                full_audit["full_area_deltas"] = full_area_deltas

                if full_ok:
                    promoted = True
                    promo_cand = winner_cand
                    promo_fixed = winner_fixed
                    promo_msg = f"{winner['msg']} | {full_gate_msg}"
                    _commit_promotion(promo_cand, promo_fixed, promo_msg)
                    best_full = full_sum
                    best_full_fixed = dict(cur_fixed)
                    _atomic_replace_dir(best_ckpt, best_full_ckpt)
                    print(
                        f"[wave {wave_idx}] NEW BEST FULL DI 0.3 (strict gate): {best_full['balanced_skill']:.2f} "
                        f"(+{full_audit['full_delta_vs_best']:.3f}) -> saved to {best_full_ckpt}",
                        flush=True,
                    )
                    _sync_to_hf_bucket(persist_dir, hf_bucket_uri, f"wave{wave_idx}_full_promo{promotions_total}")
                else:
                    promoted = False
                    rolled_back = True
                    consecutive_rejects += 1
                    promo_msg = f"full_gate_rejected: {full_gate_msg}"
                    last_ece_delta = winner_cand["ece_delta"]
                    note = (
                        f"wave={wave_idx} rejected ({winner_cand['name']} fixed1k={winner_fixed['balanced_skill']:.2f}, "
                        f"full={full_sum['balanced_skill']:.2f}): {promo_msg}"
                    )
                    recent_rejected_notes.append(note)
                    recent_rejected_notes = recent_rejected_notes[-8:]
                    print(f"[wave {wave_idx}] STRICT FULL GATE REJECTED (streak={consecutive_rejects}): {note}", flush=True)
                    _sync_to_hf_bucket(persist_dir, hf_bucket_uri, f"wave{wave_idx}_full_reject")
            elif winner_cand is not None and winner_fixed is not None:
                promoted = True
                promo_cand = winner_cand
                promo_fixed = winner_fixed
                promo_msg = winner["msg"]
                _commit_promotion(promo_cand, promo_fixed, promo_msg)
                _sync_to_hf_bucket(persist_dir, hf_bucket_uri, f"wave{wave_idx}_promo{promotions_total}")

                # --- Phase E: Periodic Full Official DI 0.3 (`suite-0.3`) + sealed `test` audit ---
                if promotions_total == 1 or (promotions_total % max(1, int(args.full_eval_every)) == 0):
                    _write_status("running_wave", wave_idx, {"phase": "full_suite_audit"})
                    full_evals_done += 1
                    full_json = ckpts_archive / f"wave_{wave_idx:03d}_full_suite.json"
                    full_audit = _run_full_and_sealed_audit(
                        best_ckpt,
                        f"wave_{wave_idx:03d}_{promo_cand['name']}",
                        wave_dir,
                        full_json,
                    )
                    full_sum = full_audit["full_di03"]
                    full_delta = full_audit["full_delta_vs_best"]
                    if float(full_sum["balanced_skill"]) > float(best_full["balanced_skill"]):
                        best_full = full_sum
                        best_full_fixed = dict(cur_fixed)
                        _atomic_replace_dir(best_ckpt, best_full_ckpt)
                        print(
                            f"[wave {wave_idx}] NEW BEST FULL DI 0.3: {best_full['balanced_skill']:.2f} "
                            f"(+{full_delta:.3f}) -> saved to {best_full_ckpt}",
                            flush=True,
                        )
                    elif float(full_sum["balanced_skill"]) < float(best_full["balanced_skill"]) - 0.05:
                        rolled_back = True
                        cur_fixed = dict(best_full_fixed)
                        prev_fixed_areas = dict(cur_fixed.get("areas") or {})
                        _atomic_replace_dir(best_full_ckpt, best_ckpt)
                        print(
                            f"[wave {wave_idx}] FULL DI 0.3 REGRESSED ({full_sum['balanced_skill']:.2f} < "
                            f"{best_full['balanced_skill']:.2f} - 0.05) -> AUTO-ROLLED BACK to {best_full_ckpt} "
                            f"(fixed-1k target reset to {cur_fixed['balanced_skill']:.2f})",
                            flush=True,
                        )
                    _sync_to_hf_bucket(persist_dir, hf_bucket_uri, f"wave{wave_idx}_full_audit")
            else:
                consecutive_rejects += 1
                best_raw_diag = max(candidates, key=lambda x: x["check_gain"])
                last_ece_delta = best_raw_diag["ece_delta"]
                note = f"wave={wave_idx} rejected ({best_raw_diag['name']} check_gain={best_raw_diag['check_gain']:+.4f}): {promo_msg}"
                recent_rejected_notes.append(note)
                recent_rejected_notes = recent_rejected_notes[-8:]
                print(f"[wave {wave_idx}] NO PROMOTION (streak={consecutive_rejects}): {note}", flush=True)

            wave_record = {
                "wave": wave_idx,
                "version": "v2",
                "finished_utc": _utc_now(),
                "elapsed_s": round(time.perf_counter() - t_wave, 1),
                "mine_stats": {k: v for k, v in mine_stats.items() if k != "kept_ids"},
                "jev_synth_rows": jev_rows_cnt,
                "mined_real_rows": mined_rows_cnt,
                "fw_totals": fw_totals,
                "top_check_candidates": [
                    {k: v for k, v in c.items() if k not in ("ckpt_dir", "spec")}
                    for c in sorted(candidates, key=lambda x: -x["check_gain"])[:5]
                ],
                "stage2_evals": stage2_evals,
                "promoted": promoted,
                "promoted_name": promo_cand["name"] if promo_cand else None,
                "promo_msg": promo_msg,
                "rolled_back": rolled_back,
                "full_audit": full_audit,
                "proxy_eval_jsonl": proxy_eval_label,
                "cur_fixed": cur_fixed,
                "best_full": best_full,
                "best_full_fixed": best_full_fixed,
            }
            with ledger_path.open("a", encoding="utf-8") as lfh:
                lfh.write(json.dumps(wave_record, ensure_ascii=False) + "\n")
            _write_status("idle_between_waves", wave_idx, {"last_wave_summary": wave_record})

        except Exception as exc:
            err_txt = f"{type(exc).__name__}: {exc}"
            tb_txt = traceback.format_exc(limit=12)
            print(f"[daemon] ERROR in wave {wave_idx}: {err_txt}\n{tb_txt}", flush=True)
            _write_status("wave_error_backoff", wave_idx, {"error": err_txt})
            time.sleep(15)
        finally:
            shutil.rmtree(wave_dir, ignore_errors=True)
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    _write_status("finished", wave_idx if "wave_idx" in locals() else start_wave - 1)
    _sync_to_hf_bucket(persist_dir, hf_bucket_uri, "final")
    print(f"[daemon] exited cleanly after {round((time.perf_counter() - t_daemon_start) / 3600.0, 2)}h", flush=True)


def main() -> int:
    parser = argparse.ArgumentParser(description="Continuous 8-GPU Herb-150M Autoresearch Daemon (v2)")
    parser.add_argument("--worker-arm", type=int, default=None, help="Subprocess worker GPU arm index (0..7)")
    parser.add_argument("--wave-dir", type=str, default=None, help="Wave scratch directory for worker mode")
    parser.add_argument("--base-work-root", type=str, default="/dev/shm/autoresearch_8gpu_20261129")
    parser.add_argument("--scratch-root", type=str, default="/dev/shm/autoresearch_daemon_scratch")
    parser.add_argument("--persist-dir", type=str, default="/workspace/herb150m_autoresearch_daemon")
    parser.add_argument("--base-model", type=str, default="")
    parser.add_argument("--repo-root", type=str, default="")
    parser.add_argument("--eval-cal-dir", type=str, default="")
    parser.add_argument("--eval-dir", type=str, default="/dev/shm/work/eval")
    parser.add_argument(
        "--proxy-eval-jsonl",
        type=str,
        default="",
        help="Optional custom .jsonl.gz representative DI 0.3 proxy subset for Stage-2 gate",
    )
    parser.add_argument("--suite-dir", type=str, default="/dev/shm/work/suite-0.3")
    parser.add_argument("--kit-dir", type=str, default="/dev/shm/work/eval/kit")
    parser.add_argument(
        "--stage2-pq",
        type=str,
        default="/dev/shm/work/hf_cache/hub/datasets--ericlewis--tern-decisions-master-v20/snapshots/78b1394ea287aa6d20bcf2466b730ce32bde3e60/stage2/v20_stage2_260k_karpo_kd.parquet",
    )
    parser.add_argument("--baseline-fixed1k-json", type=str, default="")
    parser.add_argument("--baseline-full-json", type=str, default="")
    parser.add_argument("--hf-bucket-uri", type=str, default="")
    parser.add_argument("--lr-scale", type=float, default=1.0)
    parser.add_argument("--steps-scale", type=float, default=1.0)
    parser.add_argument("--min-skill-gain", type=float, default=0.05)
    parser.add_argument("--max-area-drop", type=float, default=0.003)
    parser.add_argument("--max-neg-area-sum", type=float, default=0.006)
    parser.add_argument("--max-waves", type=int, default=20)
    parser.add_argument("--max-hours", type=float, default=8.0)
    parser.add_argument("--full-eval-every", type=int, default=1)
    parser.add_argument(
        "--strict-full-gate",
        action="store_true",
        help="Require full official DI 0.3 (suite-0.3) gain before promoting best_ckpt or advancing cur_fixed",
    )
    parser.add_argument("--full-min-gain", type=float, default=0.01)
    parser.add_argument("--full-max-area-drop", type=float, default=0.005)
    parser.add_argument("--full-max-neg-area-sum", type=float, default=0.010)
    parser.add_argument("--min-gpu-free-gb", type=float, default=35.0)
    parser.add_argument("--proposer-model", type=str, default="gpt-6.2-sol")
    parser.add_argument("--proposer-workers", type=int, default=12)
    parser.add_argument("--synth-rounds", type=int, default=3)
    parser.add_argument("--mine-pool", type=int, default=6000)
    parser.add_argument("--mine-top-k", type=int, default=600)
    parser.add_argument("--mine-gpus", type=int, default=8)
    parser.add_argument("--use-lwf-lab", action="store_true", help="Train daemon worker arms via native flat Pure-LwF up-to-32k trainer")
    parser.add_argument("--replay-kd-weight", type=float, default=0.0)
    parser.add_argument("--beta-lwf", type=float, default=1.5)
    parser.add_argument("--lwf-max-seq-len", type=int, default=16384)
    parser.add_argument("--lwf-max-tokens-per-batch", type=int, default=24576)
    parser.add_argument("--replay-src-pq", type=str, default="")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    if args.worker_arm is not None:
        _run_worker_arm(args)
    else:
        _run_daemon(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
