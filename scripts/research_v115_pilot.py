#!/usr/bin/env python3
"""Zero-Vast-Cost Spark Pilot 1: Herb-150M v1.1.5 Entity-Binding + Anti-'other' Sink + 332k Knowledge Uplift.

Tests three scientific hypotheses on NVIDIA GB10 (DGX Spark) starting from published v1.1.4 BF16:
  - Arm A (h1_entity_other): Replay-only LwF + perm-consistency on `entity_other_v1/train.jsonl`
    + `replay_longctx_48000.parquet` + `negation_noul_v1` train anchor.
  - Arm B (h2_know332k): Deeper-unfrozen (`freeze_below_layer=4`) Knowledge/Code/Causal donor
    on the 332k newly promoted `~/bucket/stage3_ready/` Karpo-KD parquets (excluding held-out probe IDs).
  - Arm C (h12_joint): Joint Entity-Binding/Anti-Sink + 332k Knowledge/Code/Causal continual update.
  - DSBM / TIES-DSBM / WiSE-FT merge sweep + FP64 calibration refit on `v11_val_balanced.parquet`.
  - Full independent evaluation on:
      1. `entity_other_v1/eval_sealed.jsonl` (n=502: repair_triage, invoice_matching, other_sink_demo01_sealed)
      2. Demo01 6-sample canary (o1 & o2) + `ex418` + `negation_noul_v1` sealed (n=320)
      3. Disjoint Knowledge/Zero-Skill Probe (n=1,200 across pyexec, math/arts, causal/musr, stem/halluc)
      4. `v11_val_balanced.parquet` & `when2call_pref_val.parquet` non-regression
      5. Official 160-family sealed confirmation suite (`certify_herb_release.py` gates) on baseline & top winner(s)
"""

from __future__ import annotations

import argparse
import gc
import json
import random
import shutil
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pyarrow.parquet as pq
import torch

# On DGX Sparks without python3.12-dev headers, PyTorch 2.14's Triton _native op overrides & flex_attention fail to JIT driver.c.
if hasattr(torch, "_native") and hasattr(torch._native, "registry") and hasattr(torch._native.registry, "deregister_op_overrides"):
    torch._native.registry.deregister_op_overrides(disable_dsl_names=["triton"])
import testforge.modeling.decision_model as _dm
_dm._has_flex_attn = lambda: False

from testforge.flywheel.negation_noul_pack import (
    generate_negation_noul_eval_suite,
    generate_negation_noul_train_pack,
    write_pack_jsonl,
)
from testforge.training.lwf_lab import (
    LwFTrainConfig,
    fit_bundle_calibrator_on_val,
    ties_dsbm_merge,
    train_lwf_arm,
)

# Import official canary & sealed confirmation helpers from certify_herb_release.py
SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from certify_herb_release import (  # noqa: E402
    HerbAutoModelEngineAdapter,
    build_sealed_confirmation_suite,
    eval_parquet_calibration,
    run_canary_probes,
)
from testforge.box.cases import CaseLibraryStore  # noqa: E402
from testforge.box.releases import evaluate_four_claims  # noqa: E402
from testforge.box.sealed_eval import (  # noqa: E402
    check_promotion_gates,
    freeze_predictions,
    score_sealed_predictions,
)
from testforge.box.workflows import load_workflow_dir  # noqa: E402


STAGE3_KNOWLEDGE_FILES = [
    ("v38_pyexec", "v38_pyexec_32k_karpo_kd.parquet"),
    ("v39_arts_math", "v39_arts_math_60k_karpo_kd.parquet"),
    ("v41_causal_musr", "v41_causal_clinical_sarcasm_musr_60k_karpo_kd.parquet"),
    ("v45_real_know", "v45_real_causal_halluc_math_irony_pref_60k_karpo_kd.parquet"),
]


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            s = line.strip()
            if s:
                rows.append(json.loads(s))
    return rows


def _load_model_bf16(ckpt_dir: Path, device: str = "cuda:0") -> Any:
    from transformers import AutoModelForMultipleChoice

    return (
        AutoModelForMultipleChoice.from_pretrained(
            str(ckpt_dir),
            trust_remote_code=True,
            dtype=torch.bfloat16,
        )
        .to(device)
        .eval()
    )


def _unload(model: Any) -> None:
    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _eval_jsonl_pack(
    model: Any,
    rows: Sequence[Mapping[str, Any]],
    *,
    orders: int = 1,
    batch_size: int = 32,
    calibrate: bool = True,
    group_key: str = "workflow",
) -> dict[str, Any]:
    """Evaluates standard flywheel JSONL/parquet rows (noul/choice/score) with per-group breakdown."""
    reqs: list[dict[str, Any]] = []
    golds: list[tuple[str, Any]] = []
    groups: list[str] = []

    for r in rows:
        qmap = json.loads(r["questions"]) if isinstance(r["questions"], str) else r["questions"]
        gmap = json.loads(r["gold"]) if isinstance(r["gold"], str) else r["gold"]
        if not isinstance(qmap, Mapping) or not isinstance(gmap, Mapping):
            continue
        grp = str(r.get(group_key) or r.get("source_family") or r.get("source") or "all")
        for qid, qv in qmap.items():
            if qid not in gmap:
                continue
            gv = gmap[qid]
            qtype = str(qv.get("type", "choice")).strip().lower()
            instr = qv.get("instructions", qv.get("question", ""))
            if qtype == "noul":
                opts = qv.get("criteria", qv.get("options"))
                if isinstance(gv, Mapping) and "noul" in gv:
                    g_val = float(gv["noul"])
                elif isinstance(gv, (int, float, bool)):
                    g_val = float(gv)
                else:
                    continue
                reqs.append({"state": r["state"], "question": instr, "options": opts, "kind": "noul"})
                golds.append(("noul", g_val))
                groups.append(grp)
            elif qtype in ("choice", "score"):
                opts = qv.get("criteria", qv.get("options", qv.get("levels")))
                if isinstance(opts, list):
                    opts = {str(i): v for i, v in enumerate(opts)}
                if not isinstance(opts, Mapping) or len(opts) < 2:
                    continue
                gold_key = None
                if isinstance(gv, Mapping):
                    if "choice" in gv:
                        gold_key = str(gv["choice"])
                    elif "score" in gv:
                        gold_key = str(gv["score"])
                    elif "probabilities" in gv and isinstance(gv["probabilities"], Mapping):
                        gold_key = max(gv["probabilities"].items(), key=lambda kv: float(kv[1]))[0]
                elif isinstance(gv, (str, int)):
                    gold_key = str(gv)
                if gold_key is None or gold_key not in opts:
                    continue
                reqs.append({"state": r["state"], "question": instr, "options": dict(opts), "kind": qtype})
                golds.append((qtype, gold_key))
                groups.append(grp)

    if not reqs:
        return {"n": 0, "acc": 0.0, "brier": 1.0, "by_group": {}}

    with torch.inference_mode():
        outs = model.decide_batch(reqs, orders=orders, batch_size=batch_size, calibrate=calibrate)

    ok_flags: list[int] = []
    briers: list[float] = []
    for out, (qtype, gval) in zip(outs, golds):
        if qtype == "noul":
            p_true = float(out["noul"]) if "noul" in out else float(out["probabilities"]["true"])
            ok_flags.append(int((p_true >= 0.5) == (float(gval) >= 0.5)))
            briers.append((p_true - float(gval)) ** 2 + ((1.0 - p_true) - (1.0 - float(gval))) ** 2)
        else:
            pmap = out["probabilities"]
            pred_key = max(pmap.items(), key=lambda kv: float(kv[1]))[0]
            ok_flags.append(int(str(pred_key) == str(gval)))
            briers.append(sum((float(p) - (1.0 if str(k) == str(gval) else 0.0)) ** 2 for k, p in pmap.items()))

    by_grp_idx: dict[str, list[int]] = defaultdict(list)
    for i, g in enumerate(groups):
        by_grp_idx[g].append(i)

    by_group = {
        g: {
            "n": len(idxs),
            "acc": round(float(np.mean([ok_flags[i] for i in idxs])), 5),
            "brier": round(float(np.mean([briers[i] for i in idxs])), 5),
        }
        for g, idxs in sorted(by_grp_idx.items())
    }
    return {
        "n": len(ok_flags),
        "acc": round(float(np.mean(ok_flags)), 5),
        "brier": round(float(np.mean(briers)), 5),
        "by_group": by_group,
    }


def _evaluate_candidate(
    ckpt_dir: Path,
    name: str,
    *,
    entity_eval_rows: Sequence[Mapping[str, Any]],
    know_probe_rows: Sequence[Mapping[str, Any]],
    neg_eval_path: Path,
    v11_val_pq: Path,
    when2call_pq: Path,
    val_max_rows: int = 1500,
    run_full_val: bool = False,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    model = _load_model_bf16(ckpt_dir)
    try:
        canaries = run_canary_probes(model, neg_eval_path)
        ent_o1 = _eval_jsonl_pack(model, entity_eval_rows, orders=1, calibrate=True, group_key="workflow")
        ent_o2 = _eval_jsonl_pack(model, entity_eval_rows, orders=2, calibrate=True, group_key="workflow")
        know_o1 = _eval_jsonl_pack(model, know_probe_rows, orders=1, calibrate=True, group_key="probe_bucket")
        max_r = 0 if run_full_val else val_max_rows
        v11_cal = eval_parquet_calibration(model, v11_val_pq, calibrate=True, max_rows=max_r)
        w2c_cal = eval_parquet_calibration(model, when2call_pq, calibrate=True, max_rows=max_r)
    finally:
        _unload(model)

    return {
        "name": name,
        "ckpt_dir": str(ckpt_dir),
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "entity_eval_o1": ent_o1,
        "entity_eval_o2": ent_o2,
        "know_probe_o1": know_o1,
        "demo01_o1_hits": canaries["demo01_o1"]["team_hits"],
        "demo01_o2_hits": canaries["demo01_o2"]["team_hits"],
        "ex418_unpaid_p": canaries["ex418_cal_True"]["unpaid_p_true"],
        "ex418_method": canaries["ex418_cal_True"]["method_choice"],
        "negation_sealed_acc": canaries["negation_noul_sealed"]["acc"],
        "negation_sealed_brier": canaries["negation_noul_sealed"]["brier"],
        "v11_val_acc": round(float(v11_cal["overall"]["accuracy"]), 5),
        "v11_val_nll": round(float(v11_cal["overall"]["soft_nll"]), 5),
        "v11_val_ece": round(float(v11_cal["overall"]["debiased_ece"]), 5),
        "w2c_val_acc": round(float(w2c_cal["overall"]["accuracy"]), 5),
        "w2c_val_nll": round(float(w2c_cal["overall"]["soft_nll"]), 5),
        "canaries": canaries,
    }


def _run_sealed_160_confirmation(
    cand_dir: Path,
    cand_id: str,
    incumbent_dir: Path,
    repo_root: Path,
    work_dir: Path,
) -> dict[str, Any]:
    """Runs the exact 160-family sealed confirmation + permanent sentinel regression suite."""
    t0 = time.perf_counter()
    wf_root = repo_root / "workflows"
    rt_wf = load_workflow_dir(wf_root / "repair_triage")
    inv_wf = load_workflow_dir(wf_root / "invoice_matching")
    workflows = {rt_wf.workflow_id: rt_wf, inv_wf.workflow_id: inv_wf}

    cases, answer_key, _conf_variants = build_sealed_confirmation_suite()
    store = CaseLibraryStore(repo_root / "box_data")
    sentinel_cases = [v for fam in store.list_case_families() for v in fam.get("variants", [])]

    work_dir.mkdir(parents=True, exist_ok=True)
    key_path = work_dir / "sealed_key.jsonl"
    key_path.write_text("\n".join(json.dumps(r, sort_keys=True) for r in answer_key) + "\n", encoding="utf-8")

    inc_engine = HerbAutoModelEngineAdapter("herb-150m-v1.1.4", str(incumbent_dir), orders=1, calibrate=True)
    inc_preds = work_dir / "preds_incumbent.jsonl"
    try:
        freeze_predictions(inc_engine, workflows, cases, inc_preds)
    finally:
        inc_engine.unload()

    cand_engine = HerbAutoModelEngineAdapter(cand_id, str(cand_dir), orders=1, calibrate=True)
    cand_preds = work_dir / f"preds_{cand_id}.jsonl"
    try:
        freeze_predictions(cand_engine, workflows, cases, cand_preds)
        sentinel_4c = evaluate_four_claims(cand_engine, workflows, sentinel_cases, tolerated_error_rate=0.05)
    finally:
        cand_engine.unload()

    scorecard = score_sealed_predictions(
        cand_preds,
        key_path,
        split_role="confirmation",
        scoring_revision="score-v1.1",
        comparator_predictions_jsonl=inc_preds,
        tolerated_auto_error_rate=0.02,
    )
    gates = check_promotion_gates(scorecard, is_simulation=False, enforce=False)
    perm_details = sentinel_4c.get("permanent_regression_details", [])
    perm_passed = sum(1 for d in perm_details if d.get("passed"))
    return {
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "gates": gates,
        "behavior_receipt": scorecard["behavior_receipt"],
        "use_receipt": scorecard["use_receipt"],
        "sentinel_permanent_passed": f"{perm_passed}/{len(perm_details)}",
        "sentinel_permanent_details": perm_details,
    }


def _load_stage3_splits(
    stage3_dir: Path,
    *,
    probe_per_file: int = 300,
    train_per_file: int = 6000,
    seed: int = 9115,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Deterministically splits each stage3_ready parquet into disjoint held-out probe + train rows."""
    rng = random.Random(seed)
    probe_rows: list[dict[str, Any]] = []
    train_rows: list[dict[str, Any]] = []

    for bucket_name, fname in STAGE3_KNOWLEDGE_FILES:
        p = stage3_dir / fname
        if not p.is_file():
            raise FileNotFoundError(f"Missing stage3_ready parquet: {p}")
        tbl = pq.read_table(str(p))
        n = tbl.num_rows
        idxs = list(range(n))
        rng.shuffle(idxs)
        p_idxs = idxs[:probe_per_file]
        t_idxs = idxs[probe_per_file : probe_per_file + train_per_file]

        p_sub = tbl.take(p_idxs).to_pylist()
        seen_probe_ids = set()
        for r in p_sub:
            r["probe_bucket"] = bucket_name
            rid = str(r.get("id") or "")
            if rid:
                seen_probe_ids.add(rid)
            probe_rows.append(r)

        t_sub = tbl.take(t_idxs).to_pylist()
        for r in t_sub:
            rid = str(r.get("id") or "")
            if rid and rid in seen_probe_ids:
                continue
            train_rows.append(r)

    return train_rows, probe_rows


def _print_row(res: Mapping[str, Any]) -> None:
    ent1 = res["entity_eval_o1"]
    ent2 = res["entity_eval_o2"]
    kn = res["know_probe_o1"]
    rt = ent1["by_group"].get("repair_triage", {}).get("acc", 0.0)
    inv = ent1["by_group"].get("invoice_matching", {}).get("acc", 0.0)
    sink = ent1["by_group"].get("other_sink_demo01_sealed", {}).get("acc", 0.0)
    pyex = kn["by_group"].get("v38_pyexec", {}).get("acc", 0.0)
    math_a = kn["by_group"].get("v39_arts_math", {}).get("acc", 0.0)
    caus = kn["by_group"].get("v41_causal_musr", {}).get("acc", 0.0)
    real_k = kn["by_group"].get("v45_real_know", {}).get("acc", 0.0)
    print(
        f"[EVAL] {res['name']:24s} | ent_o1={ent1['acc']:.4f} (rt={rt:.3f} inv={inv:.3f} sink={sink:.3f}) "
        f"ent_o2={ent2['acc']:.4f} | demo01={res['demo01_o1_hits']}/6(o1) {res['demo01_o2_hits']}/6(o2) | "
        f"ex418={res['ex418_unpaid_p']:.4f} neg={res['negation_sealed_acc']:.4f} | "
        f"v11={res['v11_val_acc']:.4f} w2c={res['w2c_val_acc']:.4f} | "
        f"know={kn['acc']:.4f} (py={pyex:.3f} ma={math_a:.3f} ca={caus:.3f} rk={real_k:.3f})",
        flush=True,
    )


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--anchor-dir",
        type=Path,
        default=Path.home() / "bucket/ablation_20261129/herb150m_v114_campaign_r2/release_v114_pack/bf16",
    )
    ap.add_argument("--work-dir", type=Path, default=Path.home() / "vp_research_work/v115_pilot")
    ap.add_argument("--archive-dir", type=Path, default=Path.home() / "bucket/research/v115_pilot_20261201")
    ap.add_argument("--repo-root", type=Path, default=Path.home() / "vp_research_work/testforge")
    ap.add_argument("--arms", type=str, default="a,c", help="Comma-separated arms to run from {a,b,c}")
    ap.add_argument("--seed", type=int, default=1150)
    args = ap.parse_args()
    run_arms = {x.strip().lower() for x in args.arms.split(",") if x.strip()}

    t_start = time.perf_counter()
    args.work_dir.mkdir(parents=True, exist_ok=True)
    args.archive_dir.mkdir(parents=True, exist_ok=True)

    bucket = Path.home() / "bucket"
    entity_train_path = bucket / "data_packs/entity_other_v1/train.jsonl"
    entity_eval_path = bucket / "data_packs/entity_other_v1/eval_sealed.jsonl"
    replay_pq = bucket / "ablation_20261129/herb150m_v114_campaign_r2/goal_artifacts/replay_longctx_48000.parquet"
    stage3_dir = bucket / "stage3_ready"
    v11_val_pq = bucket / "eval_cal/v11_val_balanced.parquet"
    when2call_pq = bucket / "eval_cal/when2call_pref_val.parquet"

    # Copy anchor locally to ext4 so training/merging never reads FUSE repeatedly
    local_anchor = args.work_dir / "anchor_v114_bf16"
    if not (local_anchor / "model.safetensors").exists():
        if local_anchor.exists():
            shutil.rmtree(local_anchor)
        shutil.copytree(args.anchor_dir, local_anchor)
    print(f"[Pilot1] Anchor staged locally at {local_anchor}", flush=True)

    # Generate deterministic sealed negation eval (320 rows) + negation train anchor (1,000 rows)
    neg_eval_rows = generate_negation_noul_eval_suite(n_families_per_spec=2, seed=7909)
    neg_eval_path = args.work_dir / "negation_eval_sealed.jsonl"
    write_pack_jsonl(neg_eval_rows, neg_eval_path)
    neg_train_all = generate_negation_noul_train_pack(n_families_per_spec=24, seed=7101)
    rng = random.Random(args.seed)
    rng.shuffle(neg_train_all)
    neg_train_anchor = neg_train_all[:1000]

    # Load entity_other_v1 train + sealed eval
    entity_train_rows = _read_jsonl(entity_train_path)
    entity_eval_rows = _read_jsonl(entity_eval_path)

    # Load disjoint knowledge train + held-out probe from stage3_ready
    know_train_rows, know_probe_rows = _load_stage3_splits(
        stage3_dir, probe_per_file=300, train_per_file=6000, seed=9115
    )

    # Sample 12,000 replay rows from replay_longctx_48000.parquet
    rep_tbl = pq.read_table(str(replay_pq))
    rep_idxs = list(range(rep_tbl.num_rows))
    rng.shuffle(rep_idxs)
    replay_12k = rep_tbl.take(rep_idxs[:12000]).to_pylist()
    replay_with_neg = replay_12k + neg_train_anchor

    print(
        f"[Pilot1] Data ready: entity_train={len(entity_train_rows)}, entity_eval={len(entity_eval_rows)}, "
        f"know_train={len(know_train_rows)}, know_probe={len(know_probe_rows)}, "
        f"replay={len(replay_with_neg)}, neg_eval={len(neg_eval_rows)}",
        flush=True,
    )

    results: list[dict[str, Any]] = []

    # 0. Baseline evaluation (v1.1.4)
    base_res = _evaluate_candidate(
        local_anchor,
        "baseline_v114",
        entity_eval_rows=entity_eval_rows,
        know_probe_rows=know_probe_rows,
        neg_eval_path=neg_eval_path,
        v11_val_pq=v11_val_pq,
        when2call_pq=when2call_pq,
    )
    _print_row(base_res)
    results.append(base_res)

    # 1. Arm A: H1 Entity-Binding + Anti-'other' Sink (replay-only LwF + perm-consistency)
    arm_a_dir = args.work_dir / "arm_a_entity_other"
    if "a" in run_arms:
        cfg_a = LwFTrainConfig(
            max_steps=240,
            batch_size=16,
            grad_accum=2,
            max_seq_len=2048,
            max_tokens_per_batch=16384,
            encoder_lr=6.0e-6,
            head_lr=4.0e-5,
            llrd=0.80,
            slice_upsample_ratio=0.32,
            distill_mode="switch_dual_t",
            alpha_kd=0.75,
            tau=1.8,
            beta_lwf=1.2,
            tau_lwf=2.0,
            replay_kd_weight=0.5,
            freeze_below_layer=8,
            ema_mode="polyak",
            polyak_decay=0.990,
            perm_consistency_weight=0.35,
            perm_consistency_frac=0.50,
            perm_consistency_temp=1.0,
            anchor_kl_on_all=False,
            seed=args.seed + 1,
        )
        print("\n[Pilot1] Training Arm A (h1_entity_other_lwf)...", flush=True)
        tr_a = train_lwf_arm(local_anchor, entity_train_rows, replay_with_neg, cfg_a, arm_a_dir, attn_implementation="sdpa")
        print(f"[Pilot1] Arm A train done: {tr_a}", flush=True)
        res_a = _evaluate_candidate(
            arm_a_dir,
            "arm_a_entity_other",
            entity_eval_rows=entity_eval_rows,
            know_probe_rows=know_probe_rows,
            neg_eval_path=neg_eval_path,
            v11_val_pq=v11_val_pq,
            when2call_pq=when2call_pq,
        )
        res_a["train_stats"] = tr_a
        _print_row(res_a)
        results.append(res_a)

    # 2. Arm B: H2 Deeper-Unfrozen Knowledge/Code/Causal Donor (332k stage3_ready)
    arm_b_dir = args.work_dir / "arm_b_know332k"
    if "b" in run_arms:
        cfg_b = LwFTrainConfig(
            max_steps=320,
            batch_size=16,
            grad_accum=2,
            max_seq_len=2048,
            max_tokens_per_batch=16384,
            encoder_lr=1.0e-5,
            head_lr=5.0e-5,
            llrd=0.84,
            slice_upsample_ratio=0.45,
            distill_mode="switch_dual_t",
            alpha_kd=0.78,
            tau=1.8,
            beta_lwf=0.8,
            tau_lwf=2.0,
            replay_kd_weight=0.4,
            freeze_below_layer=4,
            ema_mode="polyak",
            polyak_decay=0.990,
            perm_consistency_weight=0.25,
            perm_consistency_frac=0.35,
            perm_consistency_temp=1.0,
            anchor_kl_on_all=False,
            seed=args.seed + 2,
        )
        print("\n[Pilot1] Training Arm B (h2_know332k_unfrozen)...", flush=True)
        tr_b = train_lwf_arm(local_anchor, know_train_rows, replay_with_neg, cfg_b, arm_b_dir, attn_implementation="sdpa")
        print(f"[Pilot1] Arm B train done: {tr_b}", flush=True)
        res_b = _evaluate_candidate(
            arm_b_dir,
            "arm_b_know332k",
            entity_eval_rows=entity_eval_rows,
            know_probe_rows=know_probe_rows,
            neg_eval_path=neg_eval_path,
            v11_val_pq=v11_val_pq,
            when2call_pq=when2call_pq,
        )
        res_b["train_stats"] = tr_b
        _print_row(res_b)
        results.append(res_b)

    # 3. Arm C: Joint Entity-Binding + 332k Knowledge
    arm_c_dir = args.work_dir / "arm_c_joint"
    if "c" in run_arms:
        joint_target = list(entity_train_rows) + list(entity_train_rows) + know_train_rows[:16000]
        rng.shuffle(joint_target)
        cfg_c = LwFTrainConfig(
            max_steps=320,
            batch_size=16,
            grad_accum=2,
            max_seq_len=2048,
            max_tokens_per_batch=16384,
            encoder_lr=8.0e-6,
            head_lr=4.5e-5,
            llrd=0.82,
            slice_upsample_ratio=0.42,
            distill_mode="switch_dual_t",
            alpha_kd=0.78,
            tau=1.8,
            beta_lwf=1.0,
            tau_lwf=2.0,
            replay_kd_weight=0.4,
            freeze_below_layer=6,
            ema_mode="polyak",
            polyak_decay=0.990,
            perm_consistency_weight=0.35,
            perm_consistency_frac=0.45,
            perm_consistency_temp=1.0,
            anchor_kl_on_all=False,
            seed=args.seed + 3,
        )
        print("\n[Pilot1] Training Arm C (h12_joint_entity_know)...", flush=True)
        tr_c = train_lwf_arm(local_anchor, joint_target, replay_with_neg, cfg_c, arm_c_dir, attn_implementation="sdpa")
        print(f"[Pilot1] Arm C train done: {tr_c}", flush=True)
        res_c = _evaluate_candidate(
            arm_c_dir,
            "arm_c_joint",
            entity_eval_rows=entity_eval_rows,
            know_probe_rows=know_probe_rows,
            neg_eval_path=neg_eval_path,
            v11_val_pq=v11_val_pq,
            when2call_pq=when2call_pq,
        )
        res_c["train_stats"] = tr_c
        _print_row(res_c)
        results.append(res_c)

    # 4. DSBM / TIES-DSBM Merge Sweep
    merge_specs: list[tuple[str, list[tuple[Path, float]], int, float]] = []
    if "a" in run_arms:
        merge_specs.extend([
            ("merge_a_wise60", [(arm_a_dir, 0.60)], 0, 0.40),
            ("merge_a_dsbm8_w70", [(arm_a_dir, 0.70)], 8, 0.30),
        ])
    if "a" in run_arms and "b" in run_arms:
        merge_specs.extend([
            ("merge_ab_ties_s4", [(arm_a_dir, 0.40), (arm_b_dir, 0.35)], 4, 0.30),
            ("merge_ab_ties_s8", [(arm_a_dir, 0.45), (arm_b_dir, 0.30)], 8, 0.30),
        ])
    if "c" in run_arms:
        merge_specs.extend([
            ("merge_c_wise65", [(arm_c_dir, 0.65)], 0, 0.35),
            ("merge_c_dsbm6_w75", [(arm_c_dir, 0.75)], 6, 0.25),
        ])
    if "a" in run_arms and "c" in run_arms:
        merge_specs.append(("merge_ac_ties_s6", [(arm_a_dir, 0.45), (arm_c_dir, 0.35)], 6, 0.25))
    for m_name, donors, sp, haw in merge_specs:
        m_dir = args.work_dir / m_name
        ties_dsbm_merge(
            local_anchor,
            donors,
            split_layer=sp,
            lo_alpha=0.0,
            trim_density=0.80,
            sign_consensus=True,
            head_anchor_weight=haw,
            out_dir=m_dir,
        )
        m_res = _evaluate_candidate(
            m_dir,
            m_name,
            entity_eval_rows=entity_eval_rows,
            know_probe_rows=know_probe_rows,
            neg_eval_path=neg_eval_path,
            v11_val_pq=v11_val_pq,
            when2call_pq=when2call_pq,
        )
        _print_row(m_res)
        results.append(m_res)

    # 5. Select Top Candidate (weighted composite respecting non-regression floors)
    def _rank_key(r: Mapping[str, Any]) -> tuple[int, float]:
        if r["name"] == "baseline_v114":
            return (-1, -1.0)
        ok_floors = int(
            r["ex418_unpaid_p"] <= 0.25
            and r["negation_sealed_acc"] >= 0.9875
            and r["v11_val_acc"] >= base_res["v11_val_acc"] - 0.008
        )
        score = (
            0.45 * r["entity_eval_o1"]["acc"]
            + 0.25 * r["know_probe_o1"]["acc"]
            + 0.15 * (r["demo01_o1_hits"] / 6.0)
            + 0.15 * r["v11_val_acc"]
        )
        return (ok_floors, score)

    winner = max(results, key=_rank_key)
    print(f"\n[Pilot1] Selected winner: {winner['name']} -> refitting calibration & running FULL eval + 160-family sealed confirmation...", flush=True)

    winner_cal_dir = args.work_dir / f"{winner['name']}_cal"
    if winner_cal_dir.exists():
        shutil.rmtree(winner_cal_dir)
    shutil.copytree(Path(winner["ckpt_dir"]), winner_cal_dir)
    cal_fit = fit_bundle_calibrator_on_val(winner_cal_dir, v11_val_pq, device_spec="cuda:0")
    print(f"[Pilot1] Calibration fit: cal_a={cal_fit['cal_a']} cal_b={cal_fit['cal_b']}", flush=True)

    winner_full = _evaluate_candidate(
        winner_cal_dir,
        f"{winner['name']}_cal_full",
        entity_eval_rows=entity_eval_rows,
        know_probe_rows=know_probe_rows,
        neg_eval_path=neg_eval_path,
        v11_val_pq=v11_val_pq,
        when2call_pq=when2call_pq,
        run_full_val=True,
    )
    _print_row(winner_full)

    sealed_160 = _run_sealed_160_confirmation(
        winner_cal_dir,
        f"v115-pilot-{winner['name']}",
        local_anchor,
        args.repo_root,
        args.work_dir / "sealed_160",
    )
    print(
        f"[Pilot1] 160-family Sealed Confirmation: gates_passed={sealed_160['gates']['passed']} "
        f"both_sides_correct={sealed_160['behavior_receipt']['both_sides_correct_rate']} "
        f"paired_delta={sealed_160['behavior_receipt']['paired_vs_comparator']['delta']} "
        f"auto_fam={sealed_160['use_receipt']['independent_auto_families']} "
        f"auto_err={sealed_160['use_receipt']['auto_errors_count']} "
        f"ucb={sealed_160['use_receipt']['exact_binomial_95_risk_ucb']} "
        f"sentinel={sealed_160['sentinel_permanent_passed']}",
        flush=True,
    )

    report = {
        "updated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "elapsed_s": round(time.perf_counter() - t_start, 2),
        "anchor_dir": str(args.anchor_dir),
        "results": results,
        "winner_name": winner["name"],
        "winner_cal_fit": cal_fit,
        "winner_full_eval": winner_full,
        "winner_sealed_160": sealed_160,
    }
    report_path = args.work_dir / "pilot1_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    # Archive report + winning checkpoint to ~/bucket/research/v115_pilot_20261201/
    shutil.copy2(report_path, args.archive_dir / "pilot1_report.json")
    arch_ckpt = args.archive_dir / "winner_cal_ckpt"
    if arch_ckpt.exists():
        shutil.rmtree(arch_ckpt)
    shutil.copytree(winner_cal_dir, arch_ckpt)
    print(f"[Pilot1] ALL DONE in {report['elapsed_s']}s -> archived to {args.archive_dir}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
