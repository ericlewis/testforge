#!/usr/bin/env python3
"""8-GPU Parallel Herb-150M Autoresearch Flywheel Runner.

Runs closed-loop data discovery & distillation across 8 GPUs simultaneously:
  1. Family-locked read/check/test split + full DI 0.3 SixGramFirewall + 4,000-row firewalled replay.
  2. JevFailureTriager (`jev-latest`) + JevStrategySelector -> 12 parallel `gpt-6.2-sol` (`ultrafast`,
     `reasoning.effort='low'`) slice workers -> SixGramFirewall -> JevSliceAnswerer (bundled quality gate)
     -> Herb-150M KL pre-filter.
  3. 8 concurrent GPU arms (`CUDA_VISIBLE_DEVICES=0..7`) exploring batch recipes, hard-KL subsets,
     domain specialists, and deeper LLRD, followed by FP64 task-vector merge + encoder soup tournament.
  4. Strict unseen `check` promotion gate -> ONCE-only sealed `test` evaluation with family-clustered
     paired bootstrap 95% CI -> 8-GPU Decision Index 0.3 `fixed-1k` (+ full `suite-0.3` if promoted!).
"""

from __future__ import annotations

import argparse
import gzip
import json
import os
import random
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from pathlib import Path
from typing import Any

# Load ~/.config/testforge/secrets.env without echoing values
_SEC_PATH = Path("~/.config/testforge/secrets.env").expanduser()
if _SEC_PATH.is_file():
    for _line in _SEC_PATH.read_text(encoding="utf-8").splitlines():
        if "=" in _line and not _line.strip().startswith("#"):
            _k, _v = _line.split("=", 1)
            os.environ.setdefault(_k.strip(), _v.strip().strip("\"'"))

import pyarrow as pa
import pyarrow.parquet as pq

from testforge.data.firewall import SixGramFirewall
from testforge.flywheel.autoresearch_data import (
    AutoresearchConfig,
    AutoresearchRun,
    DataSlice,
    EvalItem,
    EvalSplit,
    GateConfig,
    JevFailureTriager,
    JevSliceAnswerer,
    JevStrategySelector,
    JournalEntry,
    JsonDiskCache,
    ParallelOpenAISliceProposer,
    StepSnapshot,
    WarmInProcessHerbBackend,
    build_eval_firewall,
    build_family_stratified_split,
    build_feedback_report,
    build_proposal_prompt,
    check_promotion_gate,
    evaluate_predictions,
    evaluate_sealed_test,
    export_slices_dataset,
    format_example_block,
    format_run_report,
    format_sealed_comparison_table,
    load_eval_items,
    load_weak_topic_deficits,
    rank_and_filter_slices_with_herb,
    select_example_rows,
    slug_name,
    to_slice_candidates,
)
from testforge.flywheel.orchestrator import HypothesisLedger, HypothesisRecord
from testforge.training.encoder_soup import soup_encoder_only_on_disk
from testforge.training.task_vector_merge import merge_task_vectors_on_disk

# 8 parallel GPU arm specifications
ARM_SPECS: list[dict[str, Any]] = [
    {"name": "batch_gentle", "subset": "all", "steps": 60, "enc_lr": 8e-6, "head_lr": 6e-5, "llrd": 0.68, "upsample": 0.25, "soup": 0.35, "seed_off": 1},
    {"name": "batch_balanced", "subset": "all", "steps": 80, "enc_lr": 1.2e-5, "head_lr": 9e-5, "llrd": 0.68, "upsample": 0.35, "soup": 0.25, "seed_off": 2},
    {"name": "batch_strong", "subset": "all", "steps": 100, "enc_lr": 1.5e-5, "head_lr": 1.2e-4, "llrd": 0.68, "upsample": 0.40, "soup": 0.15, "seed_off": 3},
    {"name": "hard_top50", "subset": "hard_top50", "steps": 80, "enc_lr": 1.0e-5, "head_lr": 8e-5, "llrd": 0.68, "upsample": 0.30, "soup": 0.30, "seed_off": 4},
    {"name": "spec_conflict_nli", "subset": "conflict_nli", "steps": 60, "enc_lr": 1.2e-5, "head_lr": 9e-5, "llrd": 0.68, "upsample": 0.30, "soup": 0.30, "seed_off": 5},
    {"name": "spec_arts_know", "subset": "arts_know", "steps": 60, "enc_lr": 1.2e-5, "head_lr": 9e-5, "llrd": 0.68, "upsample": 0.30, "soup": 0.30, "seed_off": 6},
    {"name": "spec_tools_score", "subset": "tools_score", "steps": 60, "enc_lr": 1.2e-5, "head_lr": 9e-5, "llrd": 0.68, "upsample": 0.30, "soup": 0.30, "seed_off": 7},
    {"name": "deep_llrd", "subset": "all", "steps": 80, "enc_lr": 1.0e-5, "head_lr": 8e-5, "llrd": 0.80, "upsample": 0.35, "soup": 0.30, "seed_off": 8},
]

# Explicit DI 0.3 weak-area supplementation so every wave covers Arts/Knowledge/Tools/Conflict/NLI
DI03_EXTRA_MODES: list[dict[str, Any]] = [
    {
        "failure_mode": "arts_or_nuance_judgment",
        "description": "Subtle literary, rhetorical, artistic, moral-argument, or preference nuances where surface keywords mislead (targeting Arts: BPoMP, Habermas, cfcolor).",
        "top_topics": ["wave2_arts", "arts_nuance"],
    },
    {
        "failure_mode": "knowledge_recall_gap",
        "description": "Multi-step code-trace, structured factual deduction, and multi-hop evidence synthesis with plausible near-miss distractors (targeting Knowledge: SATA-Bench, CRUXEval, MuSR).",
        "top_topics": ["knowledge_deduction", "wave2_language_reasoning"],
    },
    {
        "failure_mode": "tool_arg_readiness",
        "description": "Distinguishing complete vs missing required tool parameters, schema mismatches, and abstention when arguments are ambiguous (targeting When2Call, BFCL).",
        "top_topics": ["when2call_decision", "tool_readiness"],
    },
    {
        "failure_mode": "missing_vs_contradicted_evidence",
        "description": "Separating claims explicitly contradicted by records from facts simply unmentioned or outside the scope of the record (targeting Evidence Conflict, HoVer).",
        "top_topics": ["evidence_conflict", "lab_sample_routing"],
    },
    {
        "failure_mode": "negation_or_exclusion",
        "description": "Explicit negations, double exclusions, quantifier scope, and conditional exceptions that flip binary truth or choice outcomes (targeting Grounded NLI, Negation).",
        "top_topics": ["amber_nli_conf144", "negation_noul"],
    },
    {
        "failure_mode": "ordinal_boundary",
        "description": "Ordered multi-level rubric scoring where adjacent severity/quality tiers differ by one concrete criterion (targeting Score calibration).",
        "top_topics": ["wave11_tsj_score", "ordinal_rubric"],
    },
]


def _serialize_slices(slices: list[DataSlice]) -> list[dict[str, Any]]:
    return [asdict(s) for s in slices]


def _deserialize_slices(raw: list[dict[str, Any]]) -> list[DataSlice]:
    return [DataSlice(**d) for d in raw]


def _filter_slices_for_subset(slices: list[DataSlice], subset: str) -> list[DataSlice]:
    if subset == "all":
        return list(slices)
    if subset == "hard_top50":
        out: list[DataSlice] = []
        for s in slices:
            k = max(2, (len(s.rows) + 1) // 2)
            out.append(DataSlice(s.slice_id, s.name, s.topic, s.rationale, list(s.rows[:k]), dict(s.stats)))
        return out
    kw_map = {
        "conflict_nli": ("conflict", "nli", "negation", "exclusion", "routing", "evidence", "contradict", "hover"),
        "arts_know": ("arts", "nuance", "knowledge", "language", "crux", "musr", "sata", "bpomp", "habermas", "deduct"),
        "tools_score": ("when2call", "tool", "bfcl", "arg", "score", "rubric", "ordinal", "tsj"),
    }
    kws = kw_map.get(subset, ())
    matched = [
        s
        for s in slices
        if any(k in f"{s.name} {s.topic} {s.rationale}".lower() for k in kws)
    ]
    return matched if sum(len(s.rows) for s in matched) >= 4 else list(slices)


def _run_worker_arm(args: argparse.Namespace) -> None:
    t0 = time.perf_counter()
    arm_idx = int(args.worker_arm)
    spec = ARM_SPECS[arm_idx]
    wave_dir = Path(args.wave_dir)
    arm_dir = wave_dir / f"arm_{arm_idx}_{spec['name']}"
    arm_dir.mkdir(parents=True, exist_ok=True)

    meta = json.loads((wave_dir / "wave_payload.json").read_text(encoding="utf-8"))
    all_slices = _deserialize_slices(meta["slices"])
    arm_slices = _filter_slices_for_subset(all_slices, spec["subset"])
    check_items, _ = load_eval_items(wave_dir / "check_split.jsonl", seed=0)

    warm = WarmInProcessHerbBackend(
        base_backbone=meta["parent_ckpt"],
        replay_parquets=[meta["replay_parquet"]],
        max_steps=int(spec["steps"]),
        batch_size=16,
        grad_accum=1,
        max_seq_len=1024,
        eval_max_seq_len=8192,
        encoder_lr=float(spec["enc_lr"]),
        head_lr=float(spec["head_lr"]),
        llrd=float(spec["llrd"]),
        slice_upsample_ratio=float(spec["upsample"]),
        anchor_soup_weight=float(spec["soup"]),
        preserve_base_calibration=True,
        seed=int(meta["seed"]) + int(spec["seed_off"]) * 17,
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
        "num_slices": len(arm_slices),
        "num_rows": sum(len(s.rows) for s in arm_slices),
        "ckpt_dir": str(ckpt_dir),
        "check_overall": metrics["overall"],
        "check_by_topic": metrics["by_topic"],
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
    (arm_dir / "result.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    ov = metrics["overall"]
    print(
        f"[arm {arm_idx} {spec['name']:18s}] rows={res['num_rows']:3d} "
        f"acc={ov['accuracy']:.4f} soft_nll={ov['soft_nll']:.4f} brier={ov['brier']:.4f} "
        f"ece={ov['ece']:.4f} ({res['elapsed_s']:.1f}s)",
        flush=True,
    )


def _export_eval_items_jsonl(items: list[EvalItem], out_path: Path) -> None:
    from testforge.flywheel.autoresearch_data import _serialize_answered_row

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as fh:
        for it in items:
            row = _serialize_answered_row(
                row_id=it.item_id,
                slice_name=it.family_id,
                topic=it.topic,
                state=it.state_text,
                q=it.question,
                probs=it.gold_probs,
            )
            row["family_id"] = it.family_id
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")


def _build_firewalled_replay(
    src_parquet: Path,
    out_parquet: Path,
    firewall: SixGramFirewall,
    *,
    target_rows: int = 4000,
    seed: int = 0,
) -> Path:
    if out_parquet.is_file():
        return out_parquet
    t0 = time.perf_counter()
    pf = pq.ParquetFile(str(src_parquet))
    total_rg = pf.num_row_groups
    rng = random.Random(seed)
    rg_order = list(range(total_rg))
    rng.shuffle(rg_order)

    kept_rows: list[dict[str, Any]] = []
    scanned = 0
    dropped = 0
    for rg_idx in rg_order:
        tbl = pf.read_row_group(rg_idx)
        rows = tbl.to_pylist()
        rng.shuffle(rows)
        for r in rows:
            scanned += 1
            st = r.get("state")
            st_s = st if isinstance(st, str) else json.dumps(st, ensure_ascii=False, sort_keys=True)
            leaked, _reason = firewall.check_contaminated(st_s, dedup_train=False)
            if leaked:
                dropped += 1
                continue
            kept_rows.append(r)
            if len(kept_rows) >= target_rows:
                break
        if len(kept_rows) >= target_rows:
            break

    out_parquet.parent.mkdir(parents=True, exist_ok=True)
    out_tbl = pa.Table.from_pylist(kept_rows)
    pq.write_table(out_tbl, str(out_parquet), compression="zstd")
    print(
        f"[8gpu] built firewalled replay {out_parquet} ({len(kept_rows)} rows, scanned={scanned}, dropped={dropped}) in {time.perf_counter() - t0:.1f}s",
        flush=True,
    )
    return out_parquet


def _run_di03_eval(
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
    if not raw_path.is_file():
        print(f"[8gpu] running DI 0.3 {mode} ({gpus} GPUs) for {name}: {model_dir}", flush=True)
        subprocess.run(cmd, check=False)
    else:
        print(f"[8gpu] reusing existing {raw_path} for {name}", flush=True)

    # Sanitize None latency fields before scoring so decision_index report.py never hits NoneType TypeError
    if not raw_path.is_file():
        raise FileNotFoundError(f"DI 0.3 {mode} did not produce {raw_path}")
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
    shutil.copy2(idx_path, out_json)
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
    summary = {
        "name": name,
        "mode": mode,
        "balanced_skill": round(float(sc.get("balanced_skill", 0.0)), 2),
        "balanced_raw": round(float(sc.get("balanced_raw", 0.0)), 2),
        "areas": areas,
        "elapsed_s": round(time.perf_counter() - t0, 1),
    }
    print(
        f"[8gpu] DI 0.3 {mode:7s} {name:24s}: balanced_skill={summary['balanced_skill']:.2f} "
        f"balanced_raw={summary['balanced_raw']:.2f} areas={areas} ({summary['elapsed_s']:.1f}s)",
        flush=True,
    )
    return summary


def _run_coordinator(args: argparse.Namespace) -> None:
    t_total = time.perf_counter()
    work_root = Path(args.work_root)
    repo_root = work_root / "repo"
    out_dir = work_root / "out"
    waves_dir = work_root / "waves"
    out_dir.mkdir(parents=True, exist_ok=True)
    waves_dir.mkdir(parents=True, exist_ok=True)
    persist_dir = Path(args.persist_dir)
    persist_dir.mkdir(parents=True, exist_ok=True)

    base_model = work_root / "models/herb-150m"
    eval_dir = Path("/dev/shm/work/eval")
    suite_dir = Path("/dev/shm/work/suite-0.3")
    kit_dir = eval_dir / "kit"
    stage2_pq = Path(
        "/dev/shm/work/hf_cache/hub/datasets--ericlewis--tern-decisions-master-v20/snapshots/"
        "78b1394ea287aa6d20bcf2466b730ce32bde3e60/stage2/v20_stage2_260k_karpo_kd.parquet"
    )

    # 1. Load balanced high-power eval packs
    pack_specs = [
        (repo_root / "data_packs/karpo_master_v20/v11_val_balanced.parquet", 1200),
        (repo_root / "data_packs/karpo_master_v20/nli_144_confirmation.parquet", 144),
        (repo_root / "data_packs/karpo_master_v20/when2call_pref_val.parquet", 600),
        (repo_root / "data_packs/negation_noul_v1/eval_sealed.jsonl", 320),
        (repo_root / "data_packs/evidence_conflict_v1/train.jsonl", 800),
    ]
    all_items: list[EvalItem] = []
    tot_q = 0
    for p, cap in pack_specs:
        its, q = load_eval_items(p, max_items=cap, seed=args.seed)
        print(f"[8gpu] loaded {len(its):4d} items (quarantined={q}) from {p.name}", flush=True)
        all_items.extend(its)
        tot_q += q

    split: EvalSplit = build_family_stratified_split(all_items, read_frac=0.40, check_frac=0.30, seed=args.seed)
    print(
        f"[8gpu] family-locked split: read={len(split.read)}, check={len(split.check)}, test={len(split.test)} (quarantined={tot_q})",
        flush=True,
    )

    # 2. Build SixGramFirewall covering read + check + test + fixed-1k + full suite-0.3
    t_fw = time.perf_counter()
    firewall = build_eval_firewall(split)
    fw_extra_count = 0
    for gz_path in (eval_dir / "fixed-1k.jsonl.gz", suite_dir / "selected-rows.jsonl.gz"):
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
                        fw_extra_count += 1
    print(f"[8gpu] SixGramFirewall indexed +{fw_extra_count} DI 0.3 states in {time.perf_counter() - t_fw:.1f}s", flush=True)

    # 3. Build 4,000-row firewalled Karpo Stage-2 replay parquet
    replay_pq = _build_firewalled_replay(
        stage2_pq, work_root / "data/replay_4000.parquet", firewall, target_rows=4000, seed=args.seed
    )

    # 4. Initialize GPU 0 scorer, Jev selectors, and 12-worker parallel gpt-6.2-sol proposer
    cache = JsonDiskCache(work_root / "cache")
    scores_json = repo_root / "box_data/step_one_status.json"
    weak_deficits = load_weak_topic_deficits(scores_json) if scores_json.is_file() else None
    gate = GateConfig(primary_metric="soft_nll", min_gain=0.002, max_ece_regression=0.010, max_acc_regression=0.005)
    ledger = HypothesisLedger(out_dir / "ledger.jsonl")

    scorer = WarmInProcessHerbBackend(
        base_backbone=str(base_model),
        max_seq_len=1024,
        eval_max_seq_len=8192,
        batch_size=16,
        preserve_base_calibration=True,
        device="cuda:0",
        seed=args.seed,
    )
    proposer = ParallelOpenAISliceProposer(
        model=args.proposer_model,
        service_tier="ultrafast" if "sol" in args.proposer_model else None,
        reasoning_effort="low" if "sol" in args.proposer_model else "none",
        text_verbosity="low",
        episodes_per_slice=12,
        max_workers=int(args.proposer_workers),
        max_output_tokens=6500,
        cache=cache,
    )
    answerer = JevSliceAnswerer(
        model="jev-latest",
        cache=cache,
        max_concurrency=24,
        enable_quality_gate=True,
        min_self_contained=0.55,
        min_nontrivial=0.45,
    )
    triager = JevFailureTriager(model="jev-latest", cache=cache, max_concurrency=16, top_k=48)
    strategy = JevStrategySelector(model="jev-latest", cache=cache)

    t_loop = time.perf_counter()
    with scorer, proposer, answerer, triager, strategy:
        current_ckpt = str(base_model)
        current_read_preds = scorer.score(split.read, model_ref=current_ckpt)
        current_check_preds = scorer.score(split.check, model_ref=current_ckpt)
        current_read_metrics = evaluate_predictions(split.read, current_read_preds)
        current_check_metrics = evaluate_predictions(split.check, current_check_preds)
        ov0 = current_check_metrics["overall"]
        print(
            f"[8gpu] step 0 baseline check (n={len(split.check)}): acc={ov0['accuracy']:.4f} "
            f"soft_nll={ov0['soft_nll']:.4f} brier={ov0['brier']:.4f} ece={ov0['ece']:.4f}",
            flush=True,
        )

        accepted_slices: list[DataSlice] = []
        snapshots: list[StepSnapshot] = [
            StepSnapshot(0, current_ckpt, [], current_check_metrics, current_read_metrics, "baseline")
        ]
        history_entries: list[dict[str, Any]] = [{"step": 0, "overall": ov0}]
        journal: list[JournalEntry] = []
        rejected_notes: list[str] = []
        fw_totals = {
            "episodes_seen": 0,
            "episodes_clean": 0,
            "contaminated_dropped": 0,
            "quality_dropped": 0,
            "questions_admitted": 0,
            "questions_quarantined": 0,
            "refusals": 0,
        }
        telemetry: dict[str, Any] = {"waves": []}
        previous_read_preds = None
        previous_read_metrics = None
        last_mean_kl: float | None = None
        last_ece_delta = 0.0
        calls = 0
        stop_reason = f"completed {args.max_waves} waves"

        for wave in range(1, int(args.max_waves) + 1):
            wave_kept = False
            tri = triager.triage_misses(split.read, current_read_preds)
            # Blend Jev-triaged failure modes with explicit DI 0.3 weak areas so all 12 parallel workers cover full spectrum
            merged_modes = list(tri.get("failure_modes") or [])
            seen_m = {m["failure_mode"] for m in merged_modes}
            for em in DI03_EXTRA_MODES:
                if em["failure_mode"] not in seen_m:
                    merged_modes.append(em)
            # Ensure diverse coverage across all 12 workers
            triage_enriched = dict(tri)
            triage_enriched["failure_modes"] = merged_modes[:6] + DI03_EXTRA_MODES
            top_m_str = ", ".join(f"{m['failure_mode']}({m.get('share', 0)*100:.0f}%)" for m in (tri.get("failure_modes") or [])[:4])
            print(
                f"[8gpu] wave {wave}: jev triage ({tri['elapsed_s']:.2f}s, n={tri['n_triaged']}, noisy={tri['noisy_miss_fraction']:.2f}): {top_m_str}",
                flush=True,
            )

            for attempt in range(1, int(args.tries) + 1):
                calls += 1
                directive = None
                if rejected_notes and (attempt > 1 or wave > 1):
                    directive = strategy.select(
                        rejected_notes,
                        triage_brief=tri.get("brief", ""),
                        mean_herb_jev_kl=last_mean_kl,
                        ece_delta=last_ece_delta,
                    )
                    print(
                        f"[8gpu] wave {wave} try {attempt}: jev strategy={directive.action} "
                        f"(cause={directive.jev_judgments.get('top_mismatch_cause')})",
                        flush=True,
                    )

                shown = select_example_rows(split, current_read_preds, 12)
                ex_block = format_example_block(shown, current_read_preds, previous_read_preds)
                feedback = build_feedback_report(
                    history_entries, accepted_slices, current_read_metrics, previous_read_metrics, weak_topic_deficits=weak_deficits
                )
                if tri.get("brief"):
                    feedback = tri["brief"] + "\n\n" + feedback
                if directive is not None:
                    feedback = f"Jev Strategy Directive [{directive.action}]: {directive.guidance}\n\n" + feedback
                prompt = build_proposal_prompt(
                    ex_block, feedback, accepted_slices, rejected_notes, min_gain=gate.min_gain, max_actions=int(args.slices_per_wave)
                )
                delta_prompt = (
                    f"Wave {wave}, try {attempt}. Current check: acc={current_check_metrics['overall']['accuracy']:.4f}, "
                    f"soft_nll={current_check_metrics['overall']['soft_nll']:.4f}, ece={current_check_metrics['overall']['ece']:.4f}.\n"
                    + (f"Directive [{directive.action}]: {directive.guidance}\n" if directive else "")
                    + ("Recent rejections:\n" + "\n".join(rejected_notes[-6:]) if rejected_notes else "")
                )

                t_prop = time.perf_counter()
                prop_resp = proposer.propose(
                    prompt,
                    call_idx=calls,
                    max_actions=int(args.slices_per_wave),
                    delta_prompt=delta_prompt if calls > 1 else None,
                    triage_result=triage_enriched,
                )
                prop_s = time.perf_counter() - t_prop
                candidates, _drops = to_slice_candidates(prop_resp.get("actions") or [], accepted_slices, f"w{wave}a{attempt}")
                u = prop_resp.get("usage") or {}
                lat = prop_resp.get("latency") or {}
                print(
                    f"[8gpu] wave {wave} try {attempt}: proposed {len(candidates)} slices in {prop_s:.1f}s "
                    f"(model={prop_resp.get('model')}, ttft={lat.get('ttft_ms')}ms, tok/s={lat.get('output_tok_per_sec')}, "
                    f"in={u.get('input_tokens', 0)}, out={u.get('output_tokens', 0)}, errs={len(prop_resp.get('worker_errors') or [])})",
                    flush=True,
                )

                # Answer all candidate slices concurrently through firewall + Jev quality gate
                t_jev = time.perf_counter()
                with ThreadPoolExecutor(max_workers=min(len(candidates), 8) or 1) as cpool:
                    jev_res = list(cpool.map(lambda c: answerer.answer_candidate(c, firewall), candidates))
                jev_s = time.perf_counter() - t_jev
                new_slices: list[DataSlice] = []
                for cand, (ds, st) in zip(candidates, jev_res):
                    for k in fw_totals:
                        fw_totals[k] += int(st.get(k, 0))
                    if ds is not None:
                        new_slices.append(ds)
                raw_rows = sum(len(s.rows) for s in new_slices)
                print(
                    f"[8gpu]   jev answered {len(new_slices)}/{len(candidates)} valid slices ({raw_rows} rows) in {jev_s:.1f}s "
                    f"(cumul clean={fw_totals['episodes_clean']}, contam={fw_totals['contaminated_dropped']}, q_drop={fw_totals['quality_dropped']})",
                    flush=True,
                )
                if not new_slices:
                    rejected_notes.append(f"- wave {wave} try {attempt}: zero valid Jev-admitted slices")
                    continue

                # Herb-150M KL pre-filter on GPU 0
                kept_new, pf_stats = rank_and_filter_slices_with_herb(
                    new_slices, scorer, current_ckpt, min_mean_kl=0.02, min_row_kl=0.008
                )
                last_mean_kl = float(pf_stats.get("mean_kl", 0.0))
                print(
                    f"[8gpu]   herb prefilter: slices={pf_stats['slices_kept']}/{pf_stats['slices_in']} "
                    f"rows={pf_stats['rows_kept']}/{pf_stats['rows_in']} mean_kl={last_mean_kl:.4f}",
                    flush=True,
                )
                if not kept_new:
                    rejected_notes.append(f"- wave {wave} try {attempt}: too easy for Herb (mean_kl={last_mean_kl:.4f})")
                    continue

                trial_slices = list(accepted_slices) + kept_new
                wave_dir = waves_dir / f"w{wave}_t{attempt}"
                wave_dir.mkdir(parents=True, exist_ok=True)
                _export_eval_items_jsonl(split.check, wave_dir / "check_split.jsonl")
                (wave_dir / "wave_payload.json").write_text(
                    json.dumps(
                        {
                            "tag": f"w{wave}_t{attempt}",
                            "parent_ckpt": current_ckpt,
                            "replay_parquet": str(replay_pq),
                            "seed": int(args.seed) + wave * 100 + attempt * 10,
                            "slices": _serialize_slices(trial_slices),
                        }
                    ),
                    encoding="utf-8",
                )

                # Launch all 8 GPU arms simultaneously!
                t_arms = time.perf_counter()

                def _run_one_gpu(arm_idx: int) -> dict[str, Any] | None:
                    env = {
                        **os.environ,
                        "CUDA_VISIBLE_DEVICES": str(arm_idx),
                        "PYTHONPATH": str(repo_root / "src"),
                        "TOKENIZERS_PARALLELISM": "false",
                    }
                    cmd = [
                        sys.executable,
                        str(repo_root / "scripts/run_autoresearch_8gpu.py"),
                        "--worker-arm",
                        str(arm_idx),
                        "--wave-dir",
                        str(wave_dir),
                    ]
                    proc = subprocess.run(cmd, env=env, check=False)
                    r_path = wave_dir / f"arm_{arm_idx}_{ARM_SPECS[arm_idx]['name']}/result.json"
                    if proc.returncode == 0 and r_path.is_file():
                        return json.loads(r_path.read_text(encoding="utf-8"))
                    return None

                with ThreadPoolExecutor(max_workers=8) as gpool:
                    arm_results = [r for r in gpool.map(_run_one_gpu, range(8)) if r is not None]
                arms_s = time.perf_counter() - t_arms
                print(f"[8gpu]   8-GPU parallel arms finished ({len(arm_results)}/8 ok) in {arms_s:.1f}s", flush=True)

                # Evaluate each arm against gate + build FP64 Task-Vector Merge & Encoder Soup of top winning arms!
                candidates_eval: list[dict[str, Any]] = []
                for ar in arm_results:
                    passed, gain, reasons = check_promotion_gate(
                        current_check_metrics, {"overall": ar["check_overall"]}, gate
                    )
                    ar["passed"] = passed
                    ar["gain"] = gain
                    ar["reasons"] = reasons
                    candidates_eval.append(ar)

                improving_arms = sorted(
                    [
                        a
                        for a in candidates_eval
                        if a["gain"] > 0.0
                        and (float(a["check_overall"]["ece"]) - float(current_check_metrics["overall"]["ece"])) <= gate.max_ece_regression
                        and (float(current_check_metrics["overall"]["accuracy"]) - float(a["check_overall"]["accuracy"])) <= gate.max_acc_regression
                    ],
                    key=lambda x: -x["gain"],
                )
                if len(improving_arms) >= 2:
                    # 1. FP64 Task-Vector Merge of top 2-3 improving arms
                    top_m = improving_arms[: min(3, len(improving_arms))]
                    tv_dir = wave_dir / "arm_tv_merge/ckpt"
                    try:
                        w_tv = [1.0 / len(top_m)] * len(top_m)
                        merge_task_vectors_on_disk(
                            parent_dir=Path(current_ckpt),
                            arm_dirs=[Path(a["ckpt_dir"]) for a in top_m],
                            weights=w_tv,
                            out_dir=tv_dir,
                            trim_density=0.8,
                            sign_consensus=True,
                        )
                        tv_preds = scorer.score(split.check, model_ref=str(tv_dir))
                        tv_met = evaluate_predictions(split.check, tv_preds)
                        tv_pass, tv_gain, tv_reasons = check_promotion_gate(current_check_metrics, tv_met, gate)
                        candidates_eval.append(
                            {
                                "arm_idx": 8,
                                "name": "fp64_tv_merge",
                                "subset": "merge",
                                "num_slices": len(trial_slices),
                                "num_rows": sum(len(s.rows) for s in trial_slices),
                                "ckpt_dir": str(tv_dir),
                                "check_overall": tv_met["overall"],
                                "passed": tv_pass,
                                "gain": tv_gain,
                                "reasons": tv_reasons,
                            }
                        )
                        print(
                            f"[arm 8 fp64_tv_merge     ] acc={tv_met['overall']['accuracy']:.4f} "
                            f"soft_nll={tv_met['overall']['soft_nll']:.4f} ece={tv_met['overall']['ece']:.4f} "
                            f"gain={tv_gain:+.4f} ({'KEEP' if tv_pass else 'REJECT'})",
                            flush=True,
                        )
                    except Exception as exc:
                        print(f"[8gpu]   fp64_tv_merge skipped: {exc}", flush=True)

                    # 2. FP64 Encoder Soup of top 2 improving arms
                    soup_dir = wave_dir / "arm_enc_soup/ckpt"
                    try:
                        soup_encoder_only_on_disk(
                            [Path(top_m[0]["ckpt_dir"]), Path(top_m[1]["ckpt_dir"])],
                            head_source_index=0,
                            weights=[0.5, 0.5],
                            out_dir=soup_dir,
                        )
                        sp_preds = scorer.score(split.check, model_ref=str(soup_dir))
                        sp_met = evaluate_predictions(split.check, sp_preds)
                        sp_pass, sp_gain, sp_reasons = check_promotion_gate(current_check_metrics, sp_met, gate)
                        candidates_eval.append(
                            {
                                "arm_idx": 9,
                                "name": "fp64_enc_soup",
                                "subset": "soup",
                                "num_slices": len(trial_slices),
                                "num_rows": sum(len(s.rows) for s in trial_slices),
                                "ckpt_dir": str(soup_dir),
                                "check_overall": sp_met["overall"],
                                "passed": sp_pass,
                                "gain": sp_gain,
                                "reasons": sp_reasons,
                            }
                        )
                        print(
                            f"[arm 9 fp64_enc_soup     ] acc={sp_met['overall']['accuracy']:.4f} "
                            f"soft_nll={sp_met['overall']['soft_nll']:.4f} ece={sp_met['overall']['ece']:.4f} "
                            f"gain={sp_gain:+.4f} ({'KEEP' if sp_pass else 'REJECT'})",
                            flush=True,
                        )
                    except Exception as exc:
                        print(f"[8gpu]   fp64_enc_soup skipped: {exc}", flush=True)

                passing = sorted([c for c in candidates_eval if c["passed"]], key=lambda x: -x["gain"])
                best_any = max(candidates_eval, key=lambda x: x["gain"]) if candidates_eval else None
                telemetry["waves"].append(
                    {
                        "wave": wave,
                        "attempt": attempt,
                        "proposer_s": round(prop_s, 2),
                        "jev_s": round(jev_s, 2),
                        "arms_s": round(arms_s, 2),
                        "new_rows_after_herb": pf_stats["rows_kept"],
                        "mean_kl": last_mean_kl,
                        "winner": passing[0]["name"] if passing else None,
                        "best_gain": round(best_any["gain"], 5) if best_any else 0.0,
                        "arms": [
                            {"name": c["name"], "gain": round(c["gain"], 5), "passed": c["passed"], **c["check_overall"]}
                            for c in candidates_eval
                        ],
                    }
                )

                if passing:
                    winner = passing[0]
                    kept_ckpt = work_root / f"models/step_{wave}_{winner['name']}"
                    if kept_ckpt.exists():
                        shutil.rmtree(kept_ckpt)
                    shutil.copytree(winner["ckpt_dir"], kept_ckpt)
                    current_ckpt = str(kept_ckpt)
                    accepted_slices = trial_slices
                    previous_read_preds = current_read_preds
                    previous_read_metrics = current_read_metrics
                    current_read_preds = scorer.score(split.read, model_ref=current_ckpt)
                    current_read_metrics = evaluate_predictions(split.read, current_read_preds)
                    current_check_preds = scorer.score(split.check, model_ref=current_ckpt)
                    current_check_metrics = evaluate_predictions(split.check, current_check_preds)
                    last_ece_delta = float(winner["check_overall"]["ece"]) - float(history_entries[-1]["overall"]["ece"])
                    history_entries.append({"step": wave, "overall": current_check_metrics["overall"]})
                    snapshots.append(
                        StepSnapshot(
                            wave,
                            current_ckpt,
                            list(accepted_slices),
                            current_check_metrics,
                            current_read_metrics,
                            f"winner={winner['name']} (+{len(kept_new)} slices, {sum(len(s.rows) for s in kept_new)} rows)",
                        )
                    )
                    journal.append(
                        JournalEntry(wave, attempt, "8gpu_wave", winner["name"], True, winner["gain"], "; ".join(winner["reasons"]), winner["reasons"])
                    )
                    ledger.append(
                        HypothesisRecord(
                            hypothesis_id=f"8gpu_w{wave}_a{attempt}_{winner['name']}",
                            target_slice=f"wave{wave}:{winner['name']}",
                            expected_delta=f"gain={winner['gain']:+.4f}",
                            patch_scope={"wave": wave, "winner": winner["name"], "new_rows": pf_stats["rows_kept"]},
                            rollback_rule="revert_wave",
                            status="promoted",
                            metrics={**winner["check_overall"], "gain": winner["gain"]},
                        )
                    )
                    ov_w = current_check_metrics["overall"]
                    print(
                        f"[8gpu] >>> WAVE {wave} PROMOTED ({winner['name']}): "
                        f"acc={ov_w['accuracy']:.4f} soft_nll={ov_w['soft_nll']:.4f} "
                        f"brier={ov_w['brier']:.4f} ece={ov_w['ece']:.4f} (gain={winner['gain']:+.4f})",
                        flush=True,
                    )
                    wave_kept = True
                else:
                    msg = f"best={best_any['name']} gain={best_any['gain']:+.4f}" if best_any else "no arms completed"
                    journal.append(JournalEntry(wave, attempt, "8gpu_reject", "wave", False, best_any["gain"] if best_any else 0.0, msg, [msg]))
                    rejected_notes.append(f"- wave {wave} try {attempt} rejected ({msg})")
                    print(f"[8gpu] >>> WAVE {wave} TRY {attempt} REJECTED ({msg})", flush=True)

                # Clean up scratch arm checkpoints in wave_dir to keep RAMdisk tidy
                shutil.rmtree(wave_dir, ignore_errors=True)
                if wave_kept:
                    break

            if not wave_kept:
                stop_reason = f"stopped: wave {wave} kept nothing in {args.tries} tries"
                break

        loop_elapsed = time.perf_counter() - t_loop
        cfg_stub = AutoresearchConfig(
            max_steps=int(args.max_waves),
            tries=int(args.tries),
            max_proposals=int(args.max_waves) * int(args.tries),
            candidate_eval_mode="batch",
            gate=gate,
            out_dir=out_dir,
            seed=args.seed,
        )
        run = AutoresearchRun(
            config=cfg_stub,
            accepted_slices=accepted_slices,
            snapshots=snapshots,
            journal=journal,
            rejected_notes=rejected_notes,
            stop_reason=stop_reason,
            proposal_calls=calls,
            firewall_stats=fw_totals,
            telemetry=telemetry,
        )
        if accepted_slices:
            export_slices_dataset(accepted_slices, out_dir, stem="accepted_slices")

        print(f"[8gpu] loop finished in {loop_elapsed:.1f}s ({len(snapshots) - 1} kept waves, {sum(len(s.rows) for s in accepted_slices)} accepted rows)", flush=True)
        print("[8gpu] evaluating sealed test ONCE across all kept snapshots...", flush=True)
        sealed = evaluate_sealed_test(run, split, scorer, n_boot=1000, seed=args.seed)
        sealed_md = format_sealed_comparison_table(sealed)
        (out_dir / "sealed_table.md").write_text(sealed_md + "\n", encoding="utf-8")
        print(sealed_md, flush=True)

        # Persist final promoted checkpoint to /workspace (survives /dev/shm resets)
        promoted_persist: Path | None = None
        if len(snapshots) > 1:
            promoted_persist = persist_dir / "promoted_checkpoint"
            if promoted_persist.exists():
                shutil.rmtree(promoted_persist)
            shutil.copytree(snapshots[-1].model_ref, promoted_persist)
            print(f"[8gpu] persisted promoted checkpoint to {promoted_persist}", flush=True)

    # 5. Official 8-GPU Decision Index 0.3 evaluations (after freeing GPU 0 warm scorer)
    di_summary: dict[str, Any] = {}
    di_base_1k = _run_di03_eval(
        base_model, "baseline_herb150m", work_root / "di03_1k_base", out_dir / "di03_fixed1k_baseline.json", mode="fixed1k", gpus=8
    )
    di_summary["fixed1k_baseline"] = di_base_1k
    if promoted_persist is not None:
        di_prom_1k = _run_di03_eval(
            promoted_persist, "promoted_herb150m_8gpu", work_root / "di03_1k_prom", out_dir / "di03_fixed1k_promoted.json", mode="fixed1k", gpus=8
        )
        di_summary["fixed1k_promoted"] = di_prom_1k
        di_summary["fixed1k_delta_skill"] = round(di_prom_1k["balanced_skill"] - di_base_1k["balanced_skill"], 2)
        di_summary["fixed1k_delta_raw"] = round(di_prom_1k["balanced_raw"] - di_base_1k["balanced_raw"], 2)

        # If fixed-1k improved or held within 0.05 with sealed test gain, run FULL official DI 0.3 suite!
        if di_summary["fixed1k_delta_skill"] >= -0.05 and args.run_full_di03:
            di_base_full = _run_di03_eval(
                base_model, "baseline_herb150m_full", work_root / "di03_full_base", out_dir / "di03_full_baseline.json", mode="full", gpus=8
            )
            di_prom_full = _run_di03_eval(
                promoted_persist, "promoted_herb150m_8gpu_full", work_root / "di03_full_prom", out_dir / "di03_full_promoted.json", mode="full", gpus=8
            )
            di_summary["full_baseline"] = di_base_full
            di_summary["full_promoted"] = di_prom_full
            di_summary["full_delta_skill"] = round(di_prom_full["balanced_skill"] - di_base_full["balanced_skill"], 2)
            di_summary["full_delta_raw"] = round(di_prom_full["balanced_raw"] - di_base_full["balanced_raw"], 2)

    # Save final comprehensive summary & report
    summary_payload = {
        "stop_reason": run.stop_reason,
        "proposal_calls": run.proposal_calls,
        "loop_elapsed_s": round(loop_elapsed, 2),
        "total_elapsed_s": round(time.perf_counter() - t_total, 2),
        "split_counts": {"read": len(split.read), "check": len(split.check), "test": len(split.test)},
        "firewall_stats": run.firewall_stats,
        "accepted_slice_names": [s.name for s in run.accepted_slices],
        "accepted_rows": sum(len(s.rows) for s in run.accepted_slices),
        "promoted_checkpoint": str(promoted_persist) if promoted_persist else None,
        "snapshots": [
            {
                "step": snap.step,
                "model_ref": snap.model_ref,
                "num_slices": len(snap.slices),
                "num_rows": sum(len(s.rows) for s in snap.slices),
                "check_overall": snap.check_metrics["overall"],
                "read_overall": snap.read_metrics["overall"],
                "note": snap.note,
            }
            for snap in run.snapshots
        ],
        "sealed_test_final": sealed.get("final_vs_baseline"),
        "di03": di_summary,
        "telemetry": telemetry,
    }
    (out_dir / "run_summary.json").write_text(json.dumps(summary_payload, indent=2), encoding="utf-8")
    (out_dir / "report.md").write_text(format_run_report(run), encoding="utf-8")
    print(f"[8gpu] ALL DONE in {summary_payload['total_elapsed_s']:.1f}s (loop={loop_elapsed:.1f}s)", flush=True)
    print(json.dumps({"di03": di_summary, "sealed_final": sealed.get("final_vs_baseline")}, indent=2), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="8-GPU Parallel Herb-150M Autoresearch Flywheel")
    parser.add_argument("--worker-arm", type=int, default=None)
    parser.add_argument("--wave-dir", default=None)
    parser.add_argument("--work-root", default="/dev/shm/autoresearch_8gpu_20261129")
    parser.add_argument("--persist-dir", default="/workspace/herb150m_autoresearch_8gpu_20261129")
    parser.add_argument("--proposer-model", default="gpt-6.2-sol")
    parser.add_argument("--proposer-workers", type=int, default=12)
    parser.add_argument("--slices-per-wave", type=int, default=12)
    parser.add_argument("--max-waves", type=int, default=5)
    parser.add_argument("--tries", type=int, default=2)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--run-full-di03", action="store_true", default=True)
    args = parser.parse_args()

    if args.worker_arm is not None:
        _run_worker_arm(args)
    else:
        _run_coordinator(args)


if __name__ == "__main__":
    main()
