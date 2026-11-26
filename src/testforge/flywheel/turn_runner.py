"""Flywheel operational runner: Step One diagnosis, Turn 1 build CLI, and Box registration."""

from __future__ import annotations

import asyncio
import json
import os
from pathlib import Path
from typing import Any, Mapping

from testforge.box.cases import CaseLibraryStore, ExperimentEntry
from testforge.distill.decision_teachers import OpenAIDecisionsTeacher, TypeSafeJevTeacher
from testforge.flywheel.orchestrator import HypothesisLedger, HypothesisRecord
from testforge.flywheel.when2call_turn import (
    build_when2call_candidates,
    score_candidates_with_teachers_async,
    write_turn_parquet_pack,
)

# Verified benchmark comparator reference: Amber 150M (`amber-150m`) on Decision Index 0.3
# Source: multimodalart/jev-decision-index rev `4ee57a1610e0547634ba0ec11990d10122672191` (`data/v03.json`, `data/index.json`).
AMBER_150M_AREA_SKILLS: dict[str, float] = {
    "knowledge": 13.75,
    "language": 43.47,
    "retrieval": 64.96,
    "tools": 61.29,
    "arts": 37.53,
}

AMBER_150M_BENCHMARK_SKILLS: dict[str, float] = {
    "1": 90.0,
    "2": 56.2,
    "3": 70.7,
    "4": 92.4,
    "5": 90.3,
    "9": 0.0,
    "11": 66.7,
    "12": 23.1,
    "20": 87.1,
    "21": 24.5,
    "22": 0.0,
    "23": 24.7,
    "25": 4.8,
    "28": 27.7,
    "29": 56.0,
    "30": 2.2,
    "31": 0.0,
    "32": 28.3,
    "33": 19.6,
    "36": 19.7,
    "37": 38.7,
    "38": 43.4,
    "39": 62.2,
    "40": 24.2,
    "41": 63.1,
    "42": 22.4,
    "43": 8.1,
    "44": 7.5,
    "45": 1.8,
    "50": 38.3,
    "56": 76.7,
    "57": 9.4,
    "58": 39.0,
    "59": 31.7,
    "61": 70.4,
    "62": 81.9,
    "64": 50.5,
}


def diagnose_decision_index_deficits(
    scores_payload: Mapping[str, Any],
    *,
    target_comparator_score: float = 42.75,
    top_n: int = 15,
) -> dict[str, Any]:
    """Ranks Decision Index 0.3 areas & benchmarks against Amber 150M (`42.75`) for flywheel targeting."""
    di = float(scores_payload.get("decision_index") or 0.0)
    raw = float(scores_payload.get("raw_index") or 0.0)

    area_rows = []
    for area in scores_payload.get("areas") or []:
        aid = str(area["id"])
        ours_skill = round(float(area.get("skill") or 0.0) * 100.0, 2)
        amber_skill = AMBER_150M_AREA_SKILLS.get(aid)
        area_rows.append(
            {
                "area_id": aid,
                "label": area.get("label", aid),
                "n_benchmarks": int(area.get("n") or 0),
                "ours_skill": ours_skill,
                "amber_150m_skill": amber_skill,
                "gap_to_amber": round(amber_skill - ours_skill, 2) if amber_skill is not None else None,
            }
        )
    area_rows.sort(key=lambda r: -(r["gap_to_amber"] or -999.0))

    bench_meta = scores_payload.get("benchmarks") or {}
    bench_rows = []
    for bid, info in (scores_payload.get("index_benchmarks") or {}).items():
        if not info.get("in_index"):
            continue
        ours_s = round(float(info.get("skill") or 0.0) * 100.0, 2)
        ours_r = round(float(info.get("raw") or 0.0) * 100.0, 2)
        rand_r = round(float(info.get("random") or 0.0) * 100.0, 2)
        amber_s = AMBER_150M_BENCHMARK_SKILLS.get(str(bid))
        dataset_name = (bench_meta.get(str(bid)) or {}).get("dataset") or str(bid)
        bench_rows.append(
            {
                "catalog_id": int(bid) if str(bid).isdigit() else str(bid),
                "dataset": dataset_name,
                "ours_skill": ours_s,
                "ours_raw": ours_r,
                "random": rand_r,
                "below_random_floor": ours_r < rand_r and rand_r > 0.0,
                "amber_150m_skill": amber_s,
                "gap_to_amber": round(amber_s - ours_s, 2) if amber_s is not None else None,
            }
        )
    bench_rows.sort(key=lambda r: -(r["gap_to_amber"] or -999.0))

    return {
        "decision_index": di,
        "raw_index": raw,
        "comparator_target": target_comparator_score,
        "gap_to_comparator": round(target_comparator_score - di, 2),
        "area_deficits": area_rows,
        "top_benchmark_deficits": bench_rows[: max(1, int(top_n))],
    }


def register_step_one_baselines_and_turn1(
    *,
    box_data_dir: str | Path = "box_data",
    ledger_path: str | Path = "box_data/flywheel_ledger.jsonl",
    turn1_manifest: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """
    Records verified real public 0.3 baselines (`breadth-500k`, `ordinary-192k`, `tool15-192k`)
    plus the registered Flywheel Turn 1 (`When2Call`) hypothesis into `HypothesisLedger` and
    `box_data/experiments/`.
    """
    store = CaseLibraryStore(box_data_dir)
    ledger = HypothesisLedger(ledger_path)
    existing_ids = {r.hypothesis_id for r in ledger.records}

    baselines = [
        ExperimentEntry(
            experiment_id="EXP-step1-500k",
            incumbent_release_id="herb-150m-v0.1",
            candidate_release_id="breadth-500k",
            hypothesis="Broad native lean_start training at 500k updates sets baseline general performance.",
            control_description="Complete 140,178-request Decision Index 0.3 reference baseline (rev 77985aba).",
            case_family_ids=["step1-public-0.3"],
            status="promoted",
            metrics_delta={"decision_index_0_3": 19.12, "raw_index": 38.26, "tools_skill": 17.51, "when2call_raw": 17.11},
            cost={"reviewer_hours": 0.0, "teacher_calls": 0, "gpu_hours": 0.0},
            verdict_note="Verified complete public DI 0.3 = 19.12 (1K smoke = 18.90). Tools 17.51; When2Call skill 0.0.",
        ),
        ExperimentEntry(
            experiment_id="EXP-step1-ordinary-192k",
            incumbent_release_id="breadth-500k",
            candidate_release_id="breadth-500k-ordinary-192k",
            hypothesis="Matched 192k ordinary continuation from breadth-500k measures control drift without targeted tools.",
            control_description="Equal-budget 500-update 4xH100 continuation on ordinary data (rev b17a0acd).",
            case_family_ids=["step1-public-0.3"],
            status="rejected",
            metrics_delta={"decision_index_0_3": 19.46, "raw_index": 38.14, "tools_skill": 15.19, "when2call_raw": 19.58},
            cost={"reviewer_hours": 0.0, "teacher_calls": 0, "gpu_hours": 2.0},
            verdict_note="Matched ordinary control (+0.34 DI vs parent; Tools dropped -2.32 to 15.19).",
        ),
        ExperimentEntry(
            experiment_id="EXP-step1-tool15-192k",
            incumbent_release_id="breadth-500k-ordinary-192k",
            candidate_release_id="breadth-500k-tool15-192k",
            hypothesis="Replacing 15% of ordinary continuation tokens with tool calls lifts Tools & overall DI 0.3.",
            control_description="Matched 192k continuation replacing 23,837 decisions (rev 38edb718 vs b17a0acd).",
            case_family_ids=["step1-public-0.3"],
            status="promoted",
            metrics_delta={
                "decision_index_0_3": 20.92,
                "raw_index": 39.83,
                "tools_skill": 26.98,
                "bfcl_delta_skill": "+19.44",
                "api_bank_delta_skill": "+13.64",
                "when2call_raw": 12.81,
                "when2call_delta_raw_vs_ordinary": -6.77,
            },
            cost={"reviewer_hours": 0.0, "teacher_calls": 0, "gpu_hours": 2.0},
            verdict_note=(
                "Complete public DI 0.3 jumped 19.12 -> 20.92 (+1.80) via BFCL/API-Bank, "
                "but When2Call MCQ raw dropped -6.77 pp vs ordinary (12.81% vs 25% chance)."
            ),
        ),
    ]

    turn1_metrics = {}
    turn1_cost = {"reviewer_hours": 0.25, "teacher_calls": 0.0, "gpu_hours": 0.0}
    if turn1_manifest:
        ts = turn1_manifest.get("teacher_stats") or {}
        turn1_metrics = {
            "admitted_rows": ts.get("admitted_rows", 0),
            "teacher_choice_gold_acc": ts.get("teacher_choice_gold_accuracy"),
            "teacher_mode_gold_acc": ts.get("teacher_mode_gold_accuracy"),
            "seal_sha256": str(turn1_manifest.get("seal_sha256") or "")[:16],
        }
        reqs = sum(int(u.get("requests") or 0) for u in (ts.get("usage_by_teacher") or {}).values())
        turn1_cost["teacher_calls"] = float(reqs)

    baselines.append(
        ExperimentEntry(
            experiment_id="EXP-flywheel-001",
            incumbent_release_id="breadth-500k-tool15-192k",
            candidate_release_id="turn1-when2call-pack",
            hypothesis=(
                "Adding firewalled balanced 4-mode When2Call soft targets (tool_call / request_for_info / "
                "cannot_answer / direct_answer) plus counterfactual families cures tool over-calling and lifts "
                "Benchmark 62 above 25% floor without regressing BFCL or API-Bank."
            ),
            control_description="Matched ordinary breadth+tool15 replay vs +When2Call Flywheel Turn 1 mix.",
            case_family_ids=["step1-when2call-turn1"],
            status="proposed",
            metrics_delta=turn1_metrics,
            cost=turn1_cost,
            verdict_note="Flywheel Turn 1 data pack registered; awaiting matched 150M UltraBERT training turn.",
        )
    )

    saved_ids: list[str] = []
    for exp in baselines:
        store.save_experiment(exp)
        saved_ids.append(exp.experiment_id)

    h1 = HypothesisRecord(
        hypothesis_id="HYP-FLYWHEEL-001",
        target_slice="tools/when2call_mcq_62",
        expected_delta="When2Call raw 12.81% -> >45% (>20 skill) while holding BFCL >=60 and overall DI > 22",
        patch_scope={
            "turn": "flywheel_turn001_when2call",
            "backbone": "ultrabert-150m",
            "teacher_mode": str((turn1_manifest or {}).get("teacher_mode") or "openai+typesafe"),
            "render_format": "lean_start",
        },
        rollback_rule="Reject if BFCL or API-Bank drops >2.0 pp or full DI regresses vs incumbent.",
        status="proposed",
        metrics={"baseline_di": 20.92, "baseline_when2call_raw": 12.81},
    )
    if h1.hypothesis_id not in existing_ids:
        ledger.append(h1)

    return {"saved_experiments": saved_ids, "ledger_path": str(ledger_path)}


def run_when2call_turn_build(
    *,
    out_dir: str | Path = "data_packs/flywheel_turn001_when2call",
    teacher_mode: str = "openai",
    pilot_rows: int = 0,
    pref_train_rows: int = 7500,
    pref_val_rows: int = 800,
    sft_train_rows: int = 3500,
    cf_families: int = 1250,
    cf_val_families: int = 150,
    secondary_fraction: float = 0.15,
    secondary_weight: float = 0.40,
    blend_mode: str = "linear",
    primary_concurrency: int = 16,
    secondary_concurrency: int = 8,
    filter_choice_disagreement: bool = False,
    gold_anchor_weight: float = 0.0,
    snapshot_dir: str | Path | None = None,
    register_box: bool = False,
    box_data_dir: str | Path = "box_data",
    seed: int = 20261120,
    verbose: bool = True,
) -> dict[str, Any]:
    """Executes the end-to-end Flywheel Turn 1 data build, teacher scoring, and Parquet seal."""
    if pilot_rows > 0:
        # Balanced small slice for live calibration pilot
        n_pref = max(4, (pilot_rows * 2) // 5)
        n_sft = max(2, pilot_rows // 5)
        n_cf_fams = max(2, (pilot_rows - n_pref - n_sft + 3) // 4)
        cands, build_stats = build_when2call_candidates(
            snapshot_dir=snapshot_dir,
            max_pref_train=n_pref,
            max_pref_val=0,
            max_sft_train=n_sft,
            cf_families=n_cf_fams,
            cf_val_families=0,
            seed=seed,
        )
        # Keep exact requested pilot count while preserving mix
        if len(cands) > pilot_rows:
            cands = cands[:pilot_rows]
    else:
        cands, build_stats = build_when2call_candidates(
            snapshot_dir=snapshot_dir,
            max_pref_train=pref_train_rows,
            max_pref_val=pref_val_rows,
            max_sft_train=sft_train_rows,
            cf_families=cf_families,
            cf_val_families=cf_val_families,
            seed=seed,
        )

    primary, secondary, sec_frac = _resolve_teacher_pair(
        teacher_mode,
        primary_concurrency=primary_concurrency,
        secondary_concurrency=secondary_concurrency,
        secondary_fraction=secondary_fraction,
        force_full_secondary=(pilot_rows > 0),
    )

    def _progress(done: int, tot: int) -> None:
        if verbose:
            print(f"[flywheel_turn001] scored {done}/{tot}", flush=True)

    bundle = asyncio.run(
        score_candidates_with_teachers_async(
            cands,
            primary=primary,
            secondary=secondary,
            secondary_fraction=sec_frac,
            secondary_weight=secondary_weight,
            blend_mode=blend_mode,
            primary_concurrency=primary_concurrency,
            secondary_concurrency=secondary_concurrency,
            filter_choice_disagreement_on_gold=filter_choice_disagreement,
            gold_anchor_weight_on_disagree=gold_anchor_weight,
            progress_callback=_progress if verbose else None,
        )
    )

    manifest = write_turn_parquet_pack(
        bundle,
        out_dir=out_dir,
        build_stats=build_stats,
        teacher_mode=teacher_mode,
    )
    if register_box:
        reg = register_step_one_baselines_and_turn1(
            box_data_dir=box_data_dir,
            turn1_manifest=manifest,
        )
        manifest["box_registration"] = reg
    return manifest


def _resolve_teacher_pair(
    teacher_mode: str,
    *,
    primary_concurrency: int,
    secondary_concurrency: int,
    secondary_fraction: float,
    force_full_secondary: bool = False,
):
    if teacher_mode == "openai":
        return OpenAIDecisionsTeacher(max_concurrency=primary_concurrency), None, 0.0
    if teacher_mode in ("typesafe", "both") and os.environ.get("TESTFORGE_ALLOW_TYPESAFE_TEACHER") != "1":
        raise PermissionError(
            "TypeSafe/Jev teacher output is disabled by default per TypeSafe MCA §2.3(b). "
            "Set TESTFORGE_ALLOW_TYPESAFE_TEACHER=1 only if you hold separate written permission."
        )
    if teacher_mode == "typesafe":
        return TypeSafeJevTeacher(max_concurrency=primary_concurrency), None, 0.0
    if teacher_mode == "both":
        return (
            OpenAIDecisionsTeacher(max_concurrency=primary_concurrency),
            TypeSafeJevTeacher(max_concurrency=secondary_concurrency),
            1.0 if force_full_secondary else float(secondary_fraction),
        )
    raise ValueError(f"Unsupported --teacher '{teacher_mode}' (expected openai|typesafe|both)")


_WAVE2_TRACK_DIRS: dict[str, str] = {
    "arts": "flywheel_turn002a_arts",
    "grounded_nli": "flywheel_turn002b_grounded_nli",
    "language_reasoning": "flywheel_turn002c_language_reasoning",
}


def register_wave2_experiment(
    *,
    track_manifests: Mapping[str, Mapping[str, Any]],
    box_data_dir: str | Path = "box_data",
    ledger_path: str | Path = "box_data/flywheel_ledger.jsonl",
) -> dict[str, Any]:
    """Registers `EXP-flywheel-002` & `HYP-FLYWHEEL-002` in `box_data/` and `flywheel_ledger.jsonl`."""
    store = CaseLibraryStore(box_data_dir)
    ledger = HypothesisLedger(ledger_path)
    existing_ids = {r.hypothesis_id for r in ledger.records}

    total_train = sum(
        int(m.get("files", {}).get(f"{t}_train.parquet", {}).get("rows", 0))
        for t, m in track_manifests.items()
    )
    total_val = sum(
        int(m.get("files", {}).get(f"{t}_val.parquet", {}).get("rows", 0))
        for t, m in track_manifests.items()
    )
    total_cost = round(sum(float(m.get("teacher_stats", {}).get("total_cost_usd", 0.0)) for m in track_manifests.values()), 5)
    total_reqs = sum(
        sum(int(u.get("requests", 0)) for u in (m.get("teacher_stats", {}).get("usage_by_teacher") or {}).values())
        for m in track_manifests.values()
    )

    exp = ExperimentEntry(
        experiment_id="EXP-flywheel-002",
        incumbent_release_id="breadth-500k-tool15-192k",
        candidate_release_id="wave2-superpack",
        hypothesis=(
            "Closing the ~14 missing skill families across Arts/Taste (BPoMP, NewYorker, Habermas, Humicroedit, CFColor), "
            "Groundedness/NLI (ContractNLI, HoVer, RAGTruth, ANLI), and Language/Reasoning (HellaSwag, WinoGrande, "
            "ACOS-ABSA, Stance, iSarcasm) via firewalled dual-teacher soft targets unlocks large multi-area DI 0.3 jumps."
        ),
        control_description="Matched breadth+tool15 replay vs Wave 2 modular task-vector tracks.",
        case_family_ids=[f"step1-wave2-{t}" for t in sorted(track_manifests.keys())],
        status="proposed",
        metrics_delta={
            "tracks": list(sorted(track_manifests.keys())),
            "total_train_rows": total_train,
            "total_val_rows": total_val,
            "cost_usd": total_cost,
        },
        cost={"reviewer_hours": 0.25, "teacher_calls": float(total_reqs), "gpu_hours": 0.0},
        verdict_note="Wave 2 Super-Pack built & sealed; staged on DGX Sparks for matched continuation + task-vector merge.",
    )
    store.save_experiment(exp)

    h2 = HypothesisRecord(
        hypothesis_id="HYP-FLYWHEEL-002",
        target_slice="arts+grounded_nli+language_reasoning",
        expected_delta="Arts 4.21 -> >18, Language 15.85 -> >26, Grounded/Knowledge > +6 DI points combined",
        patch_scope={"turn": "wave2_superpack", "tracks": list(sorted(track_manifests.keys())), "render_format": "lean_start"},
        rollback_rule="Reject track or downweight task vector if Retrieval or BFCL regresses >2.0 pp.",
        status="proposed",
        metrics={"baseline_di": 20.92, "total_train_rows": float(total_train), "cost_usd": total_cost},
    )
    if h2.hypothesis_id not in existing_ids:
        ledger.append(h2)
    return {"experiment_id": exp.experiment_id, "total_train_rows": total_train, "total_cost_usd": total_cost}


def run_wave2_superpack_build(
    *,
    track: str = "all",
    base_data_dir: str | Path = "data_packs",
    teacher_mode: str = "openai",
    pilot_per_task: int = 0,
    secondary_fraction: float = 0.15,
    secondary_weight: float = 0.40,
    blend_mode: str = "linear",
    primary_concurrency: int = 20,
    secondary_concurrency: int = 8,
    gold_anchor_weight: float = 0.50,
    register_box: bool = False,
    box_data_dir: str | Path = "box_data",
    seed: int = 20261120,
    verbose: bool = True,
) -> dict[str, Any]:
    """Builds and seals 1 or all 3 Wave 2 Multi-Deficit packs."""
    from testforge.flywheel.wave2_superpack import (
        assemble_wave2_track_candidates,
        score_wave2_candidates_async,
        write_wave2_parquet_pack,
    )

    tracks = ["arts", "grounded_nli", "language_reasoning"] if track == "all" else [track]
    manifests: dict[str, Any] = {}
    base = Path(base_data_dir)

    for tr in tracks:
        cands, task_stats = assemble_wave2_track_candidates(tr, pilot_per_task=pilot_per_task, seed=seed)
        primary, secondary, sec_frac = _resolve_teacher_pair(
            teacher_mode,
            primary_concurrency=primary_concurrency,
            secondary_concurrency=secondary_concurrency,
            secondary_fraction=secondary_fraction,
            force_full_secondary=(pilot_per_task > 0),
        )

        def _prog(done: int, tot: int, _t: str = tr) -> None:
            if verbose:
                print(f"[wave2:{_t}] scored {done}/{tot}", flush=True)

        rows, teacher_stats = asyncio.run(
            score_wave2_candidates_async(
                cands,
                primary=primary,
                secondary=secondary,
                secondary_fraction=sec_frac,
                secondary_weight=secondary_weight,
                blend_mode=blend_mode,
                primary_concurrency=primary_concurrency,
                secondary_concurrency=secondary_concurrency,
                gold_anchor_weight_on_disagree=gold_anchor_weight,
                progress_callback=_prog if verbose else None,
            )
        )
        folder = f"pilot_{_WAVE2_TRACK_DIRS[tr]}" if pilot_per_task > 0 else _WAVE2_TRACK_DIRS[tr]
        manifests[tr] = write_wave2_parquet_pack(
            rows,
            track=tr,
            out_dir=base / folder,
            task_stats=task_stats,
            teacher_stats=teacher_stats,
            teacher_mode=teacher_mode,
        )

    out: dict[str, Any] = {"tracks": manifests}
    if register_box and pilot_per_task == 0:
        out["box_registration"] = register_wave2_experiment(track_manifests=manifests, box_data_dir=box_data_dir)
    return out


def compute_disagreement_mining_scores(
    probs_a: Any,
    probs_b: Any,
    valid_mask: Any | None = None,
) -> dict[str, Any]:
    """
    Computes per-question Jensen-Shannon Divergence `JSD(p_a || p_b)` (in nats) and
    normalized entropy `H(0.5*(p_a + p_b)) / log(K_eff)` across two checkpoints for active mining.
    """
    import numpy as np

    pa = np.asarray(probs_a, dtype=np.float64)
    pb = np.asarray(probs_b, dtype=np.float64)
    if pa.ndim == 1:
        pa = pa[None, :]
        pb = pb[None, :]
    if pa.shape != pb.shape or pa.ndim != 2:
        raise ValueError(f"Mismatched probability shapes: {pa.shape} vs {pb.shape}")

    if valid_mask is None:
        mask = np.ones_like(pa, dtype=bool)
    else:
        mask = np.asarray(valid_mask, dtype=bool)
        if mask.ndim == 1:
            mask = mask[None, :]

    pa = np.where(mask, np.maximum(pa, 0.0), 0.0)
    pb = np.where(mask, np.maximum(pb, 0.0), 0.0)
    pa = pa / np.maximum(pa.sum(axis=-1, keepdims=True), 1e-12)
    pb = pb / np.maximum(pb.sum(axis=-1, keepdims=True), 1e-12)
    m = 0.5 * (pa + pb)

    eps = 1e-12
    m_safe = np.maximum(m, eps)
    kl_am = np.sum(np.where(mask & (pa > eps), pa * np.log(np.maximum(pa, eps) / m_safe), 0.0), axis=-1)
    kl_bm = np.sum(np.where(mask & (pb > eps), pb * np.log(np.maximum(pb, eps) / m_safe), 0.0), axis=-1)
    jsd = np.maximum(0.0, 0.5 * (kl_am + kl_bm))

    ent = -np.sum(np.where(mask & (m > eps), m * np.log(m_safe), 0.0), axis=-1)
    k_eff = np.maximum(mask.sum(axis=-1), 2).astype(np.float64)
    norm_ent = ent / np.log(k_eff)
    return {"jsd": jsd, "entropy": ent, "norm_entropy": norm_ent}


def run_mine_and_rescore(
    *,
    checkpoint_dir: str | Path,
    parquet_patterns: Sequence[str | Path],
    out_dir: str | Path = "data_packs/flywheel_mined_rescored",
    max_scan_rows: int = 50_000,
    max_hard_rows: int = 10_000,
    low_prob_threshold: float = 0.55,
    replay_frac: float = 0.25,
    max_seq_len: int = 2048,
    batch_size: int = 16,
    render_format: str = "lean_start",
    attention_mode: str = "tree",
    secondary_checkpoint_dir: str | Path | None = None,
    jsd_threshold: float = 0.04,
    entropy_ratio_threshold: float = 0.50,
    teacher_mode: str = "openai",
    secondary_fraction: float = 0.15,
    secondary_weight: float = 0.40,
    blend_mode: str = "linear",
    primary_concurrency: int = 20,
    secondary_concurrency: int = 8,
    gold_anchor_weight: float = 0.50,
    seed: int = 42,
    verbose: bool = True,
) -> dict[str, Any]:
    """Runs active low-probability (+ optional 2-seed JSD disagreement) mining and rescores hard-labeled rows."""
    import numpy as np
    from testforge.flywheel.active_miner import (
        rescore_hard_rows_async,
        score_parquet_with_checkpoint,
        select_mined_with_replay,
        write_mined_parquet_pack,
    )

    scored = score_parquet_with_checkpoint(
        checkpoint_dir=checkpoint_dir,
        parquet_patterns=parquet_patterns,
        max_rows=max_scan_rows,
        max_seq_len=max_seq_len,
        batch_size=batch_size,
        render_format=render_format,
        attention_mode=attention_mode,
        seed=seed,
    )
    disagreement_stats: dict[str, Any] = {}
    if secondary_checkpoint_dir is not None and scored:
        scored_b = score_parquet_with_checkpoint(
            checkpoint_dir=secondary_checkpoint_dir,
            parquet_patterns=parquet_patterns,
            max_rows=max_scan_rows,
            max_seq_len=max_seq_len,
            batch_size=batch_size,
            render_format=render_format,
            attention_mode=attention_mode,
            seed=seed,
        )
        b_by_id = {str(r["row_id"]): r for r in scored_b}
        matched_idx = [i for i, r in enumerate(scored) if str(r["row_id"]) in b_by_id]
        if matched_idx:
            max_k = max(len(scored[i]["student_probs"]) for i in matched_idx)
            pa = np.zeros((len(matched_idx), max_k), dtype=np.float64)
            pb = np.zeros((len(matched_idx), max_k), dtype=np.float64)
            vm = np.zeros((len(matched_idx), max_k), dtype=bool)
            for pos_m, i in enumerate(matched_idx):
                p1 = scored[i]["student_probs"]
                p2 = b_by_id[str(scored[i]["row_id"])]["student_probs"]
                k = min(len(p1), len(p2))
                pa[pos_m, :k] = p1[:k]
                pb[pos_m, :k] = p2[:k]
                vm[pos_m, :k] = True
            dm = compute_disagreement_mining_scores(pa, pb, vm)
            flagged_cnt = 0
            for pos_m, i in enumerate(matched_idx):
                jsd_v = float(dm["jsd"][pos_m])
                ne_v = float(dm["norm_entropy"][pos_m])
                scored[i]["epistemic_jsd"] = jsd_v
                scored[i]["mean_norm_entropy"] = ne_v
                flagged = bool(jsd_v > float(jsd_threshold) or ne_v > float(entropy_ratio_threshold))
                scored[i]["disagreement_flagged"] = flagged
                if flagged:
                    flagged_cnt += 1
                    scored[i]["priority_score"] = max(float(scored[i]["priority_score"]), jsd_v * 10.0 + ne_v)
            disagreement_stats = {
                "matched_rows": len(matched_idx),
                "disagreement_flagged": flagged_cnt,
                "mean_jsd": round(float(np.mean(dm["jsd"])), 6),
                "mean_norm_entropy": round(float(np.mean(dm["norm_entropy"])), 6),
            }

    selected, mstats = select_mined_with_replay(
        scored,
        max_hard_rows=max_hard_rows,
        low_prob_threshold=low_prob_threshold,
        replay_frac=replay_frac,
        seed=seed,
    )
    if disagreement_stats:
        mstats["disagreement"] = disagreement_stats
    primary, secondary, sec_frac = _resolve_teacher_pair(
        teacher_mode,
        primary_concurrency=primary_concurrency,
        secondary_concurrency=secondary_concurrency,
        secondary_fraction=secondary_fraction,
    )

    def _prog(done: int, tot: int) -> None:
        if verbose:
            print(f"[mine-rescore] rescored {done}/{tot}", flush=True)

    prows, rstats = asyncio.run(
        rescore_hard_rows_async(
            selected,
            primary=primary,
            secondary=secondary,
            secondary_fraction=sec_frac,
            secondary_weight=secondary_weight,
            blend_mode=blend_mode,
            primary_concurrency=primary_concurrency,
            secondary_concurrency=secondary_concurrency,
            gold_anchor_weight_on_disagree=gold_anchor_weight,
            progress_callback=_prog if verbose else None,
        )
    )
    return write_mined_parquet_pack(
        prows,
        out_dir=out_dir,
        mining_stats=mstats,
        rescore_stats=rstats,
    )


def build_calibration_3k(
    *,
    val_parquets: Sequence[str | Path] | None = None,
    base_data_dir: str | Path = "data_packs",
    out_dir: str | Path = "data_packs/flywheel_cal_3k",
    target_rows: int = 3000,
    teacher_mode: str = "openai",
    secondary_fraction: float = 0.25,
    secondary_weight: float = 0.40,
    blend_mode: str = "linear",
    primary_concurrency: int = 20,
    secondary_concurrency: int = 8,
    seed: int = 20261120,
    verbose: bool = True,
) -> dict[str, Any]:
    """
    Builds a stratified 3,000-row multi-domain calibration split strictly from held-out
    validation Parquets (zero overlap with sibling `*_train.parquet` families), soft-scored
    by `gpt-6-luna` + `jev-latest` for post-hoc `LogCardinalityTemperatureCalibrator` fitting.
    """
    import hashlib
    import random
    from collections import Counter
    import numpy as np
    import pyarrow as pa
    import pyarrow.parquet as pq

    from testforge.core.rendering import render_state_lean_start
    from testforge.core.types import DecisionQuestion, OptionSpec
    from testforge.distill.decision_teachers import MultiDecisionTeacherPool
    from testforge.training.train_from_scratch import parse_tern_parquet_row

    base = Path(base_data_dir)
    if val_parquets:
        val_paths = [Path(p) for p in val_parquets if Path(p).is_file()]
    else:
        candidates_p = [
            base / "flywheel_turn001_when2call/when2call_pref_val.parquet",
            base / "flywheel_turn001_when2call/when2call_cf_val.parquet",
            base / "flywheel_turn002a_arts/arts_val.parquet",
            base / "flywheel_turn002b_grounded_nli/grounded_nli_val.parquet",
            base / "flywheel_turn002c_language_reasoning/language_reasoning_val.parquet",
        ]
        val_paths = [p for p in candidates_p if p.is_file()]
    if not val_paths:
        raise FileNotFoundError(f"No held-out validation Parquets found under {base}")

    # Collect ALL sibling train families to hard-block any cross-split leakage
    train_families: set[str] = set()
    for vp in val_paths:
        for tr_p in sorted(vp.parent.glob("*_train.parquet")):
            t_tr = pq.read_table(str(tr_p), columns=["source_family"])
            train_families.update(str(x) for x in t_tr["source_family"].to_pylist())

    strata: dict[tuple[str, str, int], list[dict[str, Any]]] = {}
    blocked_train_overlap = 0
    seen_ids: set[str] = set()
    for vp in val_paths:
        rows = pq.read_table(str(vp)).to_pylist()
        for row in rows:
            fam = str(row.get("source_family") or "")
            if fam in train_families:
                blocked_train_overlap += 1
                continue
            admitted, _q = parse_tern_parquet_row(row, render_format="lean_start")
            for ex in admitted:
                rid = str(ex["row_id"])
                if rid in seen_ids:
                    continue
                seen_ids.add(rid)
                dq: DecisionQuestion = ex["question"]
                key = (vp.stem, dq.kind, len(dq.options))
                strata.setdefault(key, []).append(
                    {
                        "row_id": rid,
                        "source_family": fam,
                        "source": str(ex.get("source") or vp.stem),
                        "workflow": str(row.get("workflow") or "cal_3k"),
                        "raw_state": row.get("state"),
                        "question": dq,
                        "ref_probs": list(dq.target_probs),
                        "stratum": f"{vp.stem}:{dq.kind}:K{len(dq.options)}",
                    }
                )

    rng = random.Random(seed)
    keys = sorted(strata.keys())
    for k in keys:
        rng.shuffle(strata[k])

    # Stratified round-robin sampling up to target_rows
    picked: list[dict[str, Any]] = []
    pos = {k: 0 for k in keys}
    while len(picked) < target_rows:
        added = False
        for k in keys:
            i = pos[k]
            if i < len(strata[k]):
                picked.append(strata[k][i])
                pos[k] += 1
                added = True
                if len(picked) >= target_rows:
                    break
        if not added:
            break

    primary, secondary, sec_frac = _resolve_teacher_pair(
        teacher_mode,
        primary_concurrency=primary_concurrency,
        secondary_concurrency=secondary_concurrency,
        secondary_fraction=secondary_fraction,
    )
    pool = MultiDecisionTeacherPool(
        primary=primary,
        secondary=secondary,
        secondary_weight=secondary_weight,
        blend_mode=blend_mode,
    )

    async def _score_all() -> list[tuple[dict[str, Any], dict[str, Any], list[Any], str | None]]:
        p_sem = asyncio.Semaphore(max(1, int(primary_concurrency)))
        s_sem = asyncio.Semaphore(max(1, int(secondary_concurrency)))
        done = 0

        async def _one(idx: int, item: dict[str, Any]):
            nonlocal done
            st = item["raw_state"]
            if isinstance(st, str) and st.strip().startswith("{"):
                try:
                    st = json.loads(st)
                except json.JSONDecodeError:
                    pass
            dq = DecisionQuestion(
                qid=item["question"].qid,
                kind=item["question"].kind,
                prompt=item["question"].prompt,
                options=list(item["question"].options),
                target_probs=[],
            )
            use_sec = secondary is not None and sec_frac > 0.0 and (sec_frac >= 1.0 or (idx % 100) < int(round(sec_frac * 100)))
            try:
                pooled, resps = await pool.score_item_async(
                    st,
                    [dq],
                    primary_sem=p_sem,
                    secondary_sem=s_sem,
                    use_secondary=use_sec,
                )
                err = None
            except Exception as exc:  # pragma: no cover
                pooled, resps = {}, []
                err = f"{type(exc).__name__}: {exc}"
            done += 1
            if verbose and (done % 150 == 0 or done == len(picked)):
                print(f"[cal3k] scored {done}/{len(picked)}", flush=True)
            return item, pooled, resps, err

        try:
            return await asyncio.gather(*(_one(i, it) for i, it in enumerate(picked)))
        finally:
            primary.close()
            if secondary is not None:
                secondary.close()

    results = asyncio.run(_score_all())
    out_rows: list[dict[str, Any]] = []
    quarantined = 0
    teacher_ref_ok = 0
    stratum_counts: Counter[str] = Counter()
    usage_by_teacher: dict[str, dict[str, float]] = {}

    for item, pooled, resps, err in results:
        for resp in resps:
            u = usage_by_teacher.setdefault(
                resp.teacher_name,
                {"requests": 0, "input_tokens": 0, "cached_tokens": 0, "output_tokens": 0, "cost_usd": 0.0},
            )
            u["requests"] += 1
            u["input_tokens"] += int(resp.usage.get("input_tokens") or 0)
            u["cached_tokens"] += int(resp.usage.get("cached_tokens") or 0)
            u["output_tokens"] += int(resp.usage.get("output_tokens") or 0)
            u["cost_usd"] += float(resp.estimated_cost_usd)

        dq: DecisionQuestion = item["question"]
        res = pooled.get(dq.qid)
        if err is not None or res is None or not res.eligible:
            quarantined += 1
            continue
        probs = list(res.probs)
        ref = item["ref_probs"]
        if len(ref) == len(probs) and int(np.argmax(probs)) == int(np.argmax(ref)):
            teacher_ref_ok += 1

        q_dict = {
            "q": {
                "type": dq.kind,
                "instructions": dq.prompt,
                "criteria": {opt.id: (opt.description or opt.label) for opt in dq.options},
            }
        }
        g_dict = (
            {"q": {"noul": round(float(probs[1]), 6)}}
            if dq.kind == "noul"
            else {"q": {"probabilities": {opt.id: round(float(p), 6) for opt, p in zip(dq.options, probs)}}}
        )
        stratum_counts[item["stratum"]] += 1
        out_rows.append(
            {
                "id": item["row_id"],
                "source_family": item["source_family"],
                "source": item["source"],
                "workflow": item["workflow"],
                "state": render_state_lean_start(item["raw_state"]),
                "questions": json.dumps(q_dict, ensure_ascii=False),
                "gold": json.dumps(g_dict, ensure_ascii=False),
            }
        )

    out_p = Path(out_dir)
    out_p.mkdir(parents=True, exist_ok=True)
    fpath = out_p / "cal_3k.parquet"
    cols = ("id", "source_family", "source", "workflow", "state", "questions", "gold")
    pq.write_table(pa.table({c: [r[c] for r in out_rows] for c in cols}), str(fpath), compression="zstd")
    digest = hashlib.sha256(fpath.read_bytes()).hexdigest()

    manifest = {
        "turn_id": "flywheel_cal_3k",
        "render_format": "lean_start",
        "seal_sha256": digest,
        "rows": len(out_rows),
        "bytes": fpath.stat().st_size,
        "source_val_parquets": [str(p) for p in val_paths],
        "blocked_train_family_overlap": blocked_train_overlap,
        "quarantined_or_error_items": quarantined,
        "teacher_gold_agreement": round(teacher_ref_ok / max(1, len(out_rows)), 4),
        "total_cost_usd": round(sum(u["cost_usd"] for u in usage_by_teacher.values()), 5),
        "usage_by_teacher": usage_by_teacher,
        "stratum_counts": dict(sorted(stratum_counts.items())),
    }
    (out_p / "cal_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def register_wave3_experiment(
    *,
    manifest: Mapping[str, Any],
    box_data_dir: str | Path = "box_data",
    ledger_path: str | Path = "box_data/flywheel_ledger.jsonl",
) -> dict[str, Any]:
    """Registers `EXP-flywheel-003` & `HYP-FLYWHEEL-003` in `box_data/` and `flywheel_ledger.jsonl`."""
    store = CaseLibraryStore(box_data_dir)
    ledger = HypothesisLedger(ledger_path)
    existing_ids = {r.hypothesis_id for r in ledger.records}

    files = manifest.get("files") or {}
    train_meta = files.get("wave3_train.parquet") or {}
    val_meta = files.get("wave3_val.parquet") or {}
    t_stats = manifest.get("teacher_stats") or {}
    g_usage = manifest.get("generator_usage") or {}
    total_cost = float(manifest.get("total_cost_usd", 0.0))
    total_reqs = int(g_usage.get("requests", 0)) + sum(
        int(u.get("requests", 0)) for u in (t_stats.get("usage_by_teacher") or {}).values()
    )

    exp = ExperimentEntry(
        experiment_id="EXP-flywheel-003",
        incumbent_release_id="breadth-500k-tool15-192k",
        candidate_release_id="wave3-reasoning-synth",
        hypothesis=(
            "Synthesizing decontaminated episodes with a strong reasoning generator and filtering through a blind "
            "dual-teacher agreement gate closes the 6 largest uncovered DI 0.3 deficits (ToolRet, BRIGHT, SATA-Bench, "
            "BBH, PhishNChips, NLI4CT)."
        ),
        control_description="Wave 2 replay vs Wave 2 + Wave 3 reasoning-synthesized pack & task-vector merge.",
        case_family_ids=[f"step1-wave3-{t}" for t in sorted((t_stats.get("per_task") or {}).keys())],
        status="proposed",
        metrics_delta={
            "train_rows": int(train_meta.get("rows", 0)),
            "train_questions": int(train_meta.get("questions", 0)),
            "val_rows": int(val_meta.get("rows", 0)),
            "val_questions": int(val_meta.get("questions", 0)),
            "agreement_rate": float(t_stats.get("overall_teacher_generator_agreement", 0.0)),
            "cost_usd": round(total_cost, 5),
        },
        cost={"reviewer_hours": 0.25, "teacher_calls": float(total_reqs), "gpu_hours": 0.0},
        verdict_note="Wave 3 reasoning-synthesized pack built, agreement-gated, and staged on DGX Sparks.",
    )
    store.save_experiment(exp)

    h3 = HypothesisRecord(
        hypothesis_id="HYP-FLYWHEEL-003",
        target_slice="toolret+bright+sata+bbh+phishnchips+nli4ct",
        expected_delta="ToolRet + BRIGHT + SATA + BBH + PhishNChips + NLI4CT gain > +5 DI 0.3 points combined",
        patch_scope={"turn": "wave3_reasoning_synth", "generator_model": str(g_usage.get("model", "gpt-5.4")), "render_format": "lean_start"},
        rollback_rule="Downweight Wave 3 task vector if BFCL, ToolRet, or CEFR MAE regresses > 1.5 pp.",
        status="proposed",
        metrics={"baseline_di": 20.92, "train_questions": float(train_meta.get("questions", 0)), "cost_usd": round(total_cost, 5)},
    )
    if h3.hypothesis_id not in existing_ids:
        ledger.append(h3)
    return {
        "experiment_id": exp.experiment_id,
        "train_rows": int(train_meta.get("rows", 0)),
        "train_questions": int(train_meta.get("questions", 0)),
        "total_cost_usd": round(total_cost, 5),
    }


def run_wave3_synth_build(
    *,
    tasks: Sequence[str] | None = None,
    episodes_per_task: Mapping[str, int] | None = None,
    generator_model: str = "gpt-5.4",
    reasoning_effort: str = "medium",
    bbh_verifier_model: str | None = "gpt-6-sol",
    teacher_mode: str = "openai",
    secondary_fraction: float = 0.20,
    gold_anchor_weight: float = 0.25,
    max_cost_usd: float = 10.0,
    concurrency: int = 8,
    pilot: bool = False,
    base_data_dir: str | Path = "data_packs",
    out_dir: str | Path | None = None,
    register_box: bool = False,
    box_data_dir: str | Path = "box_data",
    seed: int = 20261120,
    verbose: bool = True,
) -> dict[str, Any]:
    """Builds and seals the Wave 3 reasoning-synthesized multi-deficit pack."""
    from testforge.flywheel.wave3_reasoning_synth import (
        WAVE3_TASKS,
        build_wave3_reasoning_synth_pack,
    )

    base = Path(base_data_dir)
    target_dir = Path(out_dir) if out_dir is not None else (
        base / ("flywheel_turn003_pilot" if pilot else "flywheel_turn003_reasoning_synth")
    )
    protected = sorted(
        list(base.glob("flywheel_turn001_*/*_val.parquet"))
        + list(base.glob("flywheel_turn002*/*_val.parquet"))
        + list(base.glob("flywheel_cal_3k/cal_3k.parquet"))
    )
    manifest = build_wave3_reasoning_synth_pack(
        tasks=tuple(tasks) if tasks else WAVE3_TASKS,
        episodes_per_task=episodes_per_task,
        generator_model=generator_model,
        reasoning_effort=reasoning_effort,
        bbh_verifier_model=bbh_verifier_model,
        teacher_mode=teacher_mode,
        secondary_fraction=secondary_fraction,
        gold_anchor_weight=gold_anchor_weight,
        max_cost_usd=max_cost_usd,
        gen_concurrency=concurrency,
        pilot=pilot,
        protected_paths=protected,
        out_dir=target_dir,
        seed=seed,
        verbose=verbose,
    )
    out: dict[str, Any] = {"manifest": manifest}
    if register_box and not pilot:
        out["box_registration"] = register_wave3_experiment(manifest=manifest, box_data_dir=box_data_dir)
    return out
