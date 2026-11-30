#!/usr/bin/env python3
"""Scaled ~1,000-Row High-KL Autoresearch Wave + Full Official DI 0.3 Proof.

Compares three checkpoints side-by-side with zero eval leakage:
  1. `baseline_herb150m` (`ericlewis/herb-150m`)
  2. `pilot_v2_promoted` (`codex-bliss` 22-row gentle winner)
  3. `scaled_1k_winner` (~1,000 firewalled Jev high-KL rows trained across 8 gentle-LLRD
     + strong anchor-soup Blackwell arms & FP64 merges, selected strictly by `check` gate)

Evaluated on:
  - Sealed `test` split (`n=1,042`) with family-clustered paired bootstrap 95% CI
  - 8-GPU Decision Index 0.3 `fixed-1k`
  - 8-GPU FULL Official Decision Index 0.3 (`suite-0.3`, all benchmarks & areas)
"""

from __future__ import annotations

import argparse
import gzip
import json
import os
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

# Load ~/.config/testforge/secrets.env without echoing values
_SEC_PATH = Path("~/.config/testforge/secrets.env").expanduser()
if _SEC_PATH.is_file():
    for _line in _SEC_PATH.read_text(encoding="utf-8").splitlines():
        if "=" in _line and not _line.strip().startswith("#"):
            _k, _v = _line.split("=", 1)
            os.environ.setdefault(_k.strip(), _v.strip().strip("\"'"))

from testforge.data.firewall import SixGramFirewall
from testforge.flywheel.autoresearch_data import (
    DataSlice,
    EvalItem,
    EvalSplit,
    GateConfig,
    JevFailureTriager,
    JevSliceAnswerer,
    JsonDiskCache,
    OpenAIRealtimeResponsesProposer,
    WarmInProcessHerbBackend,
    build_eval_firewall,
    build_family_stratified_split,
    check_promotion_gate,
    evaluate_predictions,
    export_slices_dataset,
    load_eval_items,
    paired_family_bootstrap,
    rank_and_filter_slices_with_herb,
    to_slice_candidates,
)
from testforge.training.encoder_soup import soup_encoder_only_on_disk
from testforge.training.task_vector_merge import merge_task_vectors_on_disk

# Reuse helpers from run_autoresearch_8gpu.py
sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_autoresearch_8gpu import (  # noqa: E402
    _build_firewalled_replay,
    _deserialize_slices,
    _export_eval_items_jsonl,
    _filter_slices_for_subset,
    _run_di03_eval,
    _serialize_slices,
)

# Gentle-LLRD (0.60-0.70) + strong anchor-soup (0.35-0.60) 8-GPU tournament specs
ARM_SPECS_1K: list[dict[str, Any]] = [
    {"name": "gentle_s100_soup50", "subset": "all", "steps": 100, "enc_lr": 8e-6, "head_lr": 6e-5, "llrd": 0.68, "upsample": 0.25, "soup": 0.50, "seed_off": 1},
    {"name": "gentle_s120_soup40", "subset": "all", "steps": 120, "enc_lr": 1.0e-5, "head_lr": 7.5e-5, "llrd": 0.68, "upsample": 0.30, "soup": 0.40, "seed_off": 2},
    {"name": "gentle_s120_soup60", "subset": "all", "steps": 120, "enc_lr": 1.0e-5, "head_lr": 7.5e-5, "llrd": 0.68, "upsample": 0.30, "soup": 0.60, "seed_off": 3},
    {"name": "steep_llrd60_s140", "subset": "all", "steps": 140, "enc_lr": 1.2e-5, "head_lr": 9e-5, "llrd": 0.60, "upsample": 0.30, "soup": 0.45, "seed_off": 4},
    {"name": "balanced_s160_soup45", "subset": "all", "steps": 160, "enc_lr": 8e-6, "head_lr": 7e-5, "llrd": 0.68, "upsample": 0.35, "soup": 0.45, "seed_off": 5},
    {"name": "head_heavy_s120_soup60", "subset": "all", "steps": 120, "enc_lr": 5e-6, "head_lr": 1.0e-4, "llrd": 0.65, "upsample": 0.30, "soup": 0.60, "seed_off": 6},
    {"name": "hard_top60_s120_soup45", "subset": "hard_top60", "steps": 120, "enc_lr": 9e-6, "head_lr": 7e-5, "llrd": 0.68, "upsample": 0.30, "soup": 0.45, "seed_off": 7},
    {"name": "moderate_s180_soup35", "subset": "all", "steps": 180, "enc_lr": 1.0e-5, "head_lr": 8e-5, "llrd": 0.70, "upsample": 0.35, "soup": 0.35, "seed_off": 8},
]

THEMES: list[str] = [
    "editorial and literary critique essays with competing stylistic interpretations",
    "civic and municipal policy committee debates with nuanced conditional proposals",
    "software debugging logs, state traces, and unit test execution outputs",
    "experimental methodology reviews in chemistry, ecology, or materials labs",
    "financial audit ledgers, procurement invoices, and reconciliation memos",
    "clinical triage scheduling and regional supply-chain cold-storage logistics",
    "API tool orchestration specs with optional vs mandatory schema fields",
    "architecture, industrial design, and museum exhibition curatorial notes",
    "commercial contract clauses with carve-outs, exceptions, and effective dates",
    "customer escalation tickets and SLA warranty eligibility assessments",
    "comparative historical archival notes and primary-source attribution",
    "distributed systems post-mortems, alert timelines, and failover logs",
]

TARGETS: list[tuple[str, str, str]] = [
    (
        "wave2_arts",
        "arts_or_nuance_judgment",
        "Subtle tone, rhetorical framing, aesthetic/value trade-offs, and competing plausible interpretations (choice & score).",
    ),
    (
        "knowledge_deduction",
        "knowledge_recall_gap",
        "Multi-step state deduction, execution/trace tracking, and conditional reasoning with near-miss distractors (choice & noul).",
    ),
    (
        "amber_nli_conf144",
        "negation_or_exclusion",
        "Explicit negation, double exclusions, quantifier scope, and narrowly scoped exception clauses (noul & choice).",
    ),
    (
        "evidence_conflict",
        "missing_vs_contradicted_evidence",
        "Separating claims explicitly contradicted by the state from claims merely unmentioned or outside the record (noul & choice).",
    ),
    (
        "when2call_decision",
        "tool_arg_readiness",
        "Deciding call vs clarify vs abstain when required arguments are missing vs optional details are present (choice & noul).",
    ),
    (
        "wave11_tsj_score",
        "ordinal_boundary",
        "Ordered 3-4 level severity/readiness score rubrics where adjacent levels hinge on one crisp criterion (score).",
    ),
]


def _run_worker_arm(args: argparse.Namespace) -> None:
    t0 = time.perf_counter()
    arm_idx = int(args.worker_arm)
    spec = ARM_SPECS_1K[arm_idx]
    wave_dir = Path(args.wave_dir)
    arm_dir = wave_dir / f"arm_{arm_idx}_{spec['name']}"
    arm_dir.mkdir(parents=True, exist_ok=True)

    meta = json.loads((wave_dir / "wave_payload.json").read_text(encoding="utf-8"))
    all_slices = _deserialize_slices(meta["slices"])
    if spec["subset"] == "hard_top60":
        arm_slices = []
        for s in all_slices:
            k = max(2, int(round(len(s.rows) * 0.60)))
            arm_slices.append(DataSlice(s.slice_id, s.name, s.topic, s.rationale, list(s.rows[:k]), dict(s.stats)))
    else:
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
        seed=int(meta["seed"]) + int(spec["seed_off"]) * 19,
    )
    with warm:
        ref = warm.train(arm_slices, step_tag=f"1k_arm{arm_idx}_{spec['name']}")
        preds = warm.score(check_items, model_ref=ref)
        metrics = evaluate_predictions(check_items, preds)
        ckpt_dir = warm.save_checkpoint(ref, arm_dir / "ckpt")

    res = {
        "arm_idx": arm_idx,
        "name": spec["name"],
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
        f"[1k-arm {arm_idx} {spec['name']:22s}] rows={res['num_rows']:4d} "
        f"acc={ov['accuracy']:.4f} soft_nll={ov['soft_nll']:.4f} brier={ov['brier']:.4f} "
        f"ece={ov['ece']:.4f} ({res['elapsed_s']:.1f}s)",
        flush=True,
    )


def _propose_round_parallel(
    *,
    round_idx: int,
    proposer_model: str,
    max_workers: int,
    triage_brief: str,
    cache: JsonDiskCache,
    episodes_per_slice: int = 12,
) -> dict[str, Any]:
    briefs: list[str] = []
    for w_idx in range(max_workers):
        topic, mode_name, mode_desc = TARGETS[(round_idx * 3 + w_idx) % len(TARGETS)]
        theme = THEMES[(round_idx * 5 + w_idx) % len(THEMES)]
        briefs.append(
            f"Generate EXACTLY 1 high-contrast training slice (`op='add'`, `target=''`, `topic='{topic}'`) "
            f"targeting failure mode `{mode_name}`: {mode_desc}\n"
            f"Domain/setting theme: {theme}.\n"
            f"Invent {episodes_per_slice} diverse, self-contained benign scenarios with brand-new entities, "
            f"numbers, and wording (zero overlap with any benchmark). Include plausible near-miss distractors "
            f"and clear questions (`choice`, `score`, `noul`) whose ground truth is 100% settled by the state. "
            f"For `noul` questions you may set `options: []`. Keep `rationale` to 1 concise sentence. "
            f"Unique shard seed: round={round_idx}, worker={w_idx}."
        )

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
                max_output_tokens=6500,
                cache=cache,
            )
            with prop:
                return prop.propose(prompt, call_idx=round_idx * 100 + idx, max_actions=1), None
        except Exception as exc:
            return None, f"w{idx}: {exc}"

    t0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        outcomes = list(pool.map(_run_one, enumerate(briefs)))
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
        "elapsed_s": round(dt, 2),
        "in_tokens": in_toks,
        "out_tokens": out_toks,
        "tok_per_s": round(out_toks / max(0.01, dt), 1),
    }


def _run_coordinator(args: argparse.Namespace) -> None:
    t_total = time.perf_counter()
    base_work = Path(args.base_work_root)
    work_root = Path(args.work_root)
    persist_dir = Path(args.persist_dir)
    out_dir = work_root / "out"
    wave_dir = work_root / "wave_1k"
    out_dir.mkdir(parents=True, exist_ok=True)
    wave_dir.mkdir(parents=True, exist_ok=True)
    persist_dir.mkdir(parents=True, exist_ok=True)

    repo_root = base_work / "repo"
    base_model = base_work / "models/herb-150m"
    pilot_v2_model = base_work / "models/pilot_v2_promoted"
    eval_dir = Path("/dev/shm/work/eval")
    suite_dir = Path("/dev/shm/work/suite-0.3")
    stage2_pq = Path(
        "/dev/shm/work/hf_cache/hub/datasets--ericlewis--tern-decisions-master-v20/snapshots/"
        "78b1394ea287aa6d20bcf2466b730ce32bde3e60/stage2/v20_stage2_260k_karpo_kd.parquet"
    )
    replay_pq = base_work / "data/replay_4000.parquet"

    # 1. Exact same high-power split
    pack_specs = [
        (repo_root / "data_packs/karpo_master_v20/v11_val_balanced.parquet", 1200),
        (repo_root / "data_packs/karpo_master_v20/nli_144_confirmation.parquet", 144),
        (repo_root / "data_packs/karpo_master_v20/when2call_pref_val.parquet", 600),
        (repo_root / "data_packs/negation_noul_v1/eval_sealed.jsonl", 320),
        (repo_root / "data_packs/evidence_conflict_v1/train.jsonl", 800),
    ]
    all_items: list[EvalItem] = []
    for p, cap in pack_specs:
        its, _q = load_eval_items(p, max_items=cap, seed=args.seed)
        all_items.extend(its)
    split: EvalSplit = build_family_stratified_split(all_items, read_frac=0.40, check_frac=0.30, seed=args.seed)
    print(f"[1k-proof] split: read={len(split.read)}, check={len(split.check)}, test={len(split.test)}", flush=True)

    # 2. Full DI 0.3 SixGramFirewall (read + check + test + fixed-1k + suite-0.3)
    t_fw = time.perf_counter()
    firewall = build_eval_firewall(split)
    fw_extra = 0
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
                        fw_extra += 1
    print(f"[1k-proof] SixGramFirewall indexed +{fw_extra} DI 0.3 states in {time.perf_counter() - t_fw:.1f}s", flush=True)

    if not replay_pq.is_file():
        _build_firewalled_replay(stage2_pq, replay_pq, firewall, target_rows=4000, seed=args.seed)

    # 3. Synthesize ~1,000 diverse, Jev-filtered high-KL rows across themed rounds
    cache = JsonDiskCache(work_root / "cache")
    scorer = WarmInProcessHerbBackend(
        base_backbone=str(base_model),
        max_seq_len=1024,
        eval_max_seq_len=8192,
        batch_size=16,
        preserve_base_calibration=True,
        device="cuda:0",
        seed=args.seed,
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

    accumulated_slices: list[DataSlice] = []
    accumulated_rows = 0
    synth_log: list[dict[str, Any]] = []
    fw_totals = {"episodes_clean": 0, "contaminated_dropped": 0, "quality_dropped": 0, "questions_admitted": 0, "questions_quarantined": 0}
    t_synth = time.perf_counter()

    with scorer, answerer, triager:
        base_read_preds = scorer.score(split.read, model_ref=str(base_model))
        base_check_preds = scorer.score(split.check, model_ref=str(base_model))
        base_check_metrics = evaluate_predictions(split.check, base_check_preds)
        tri = triager.triage_misses(split.read, base_read_preds)
        print(
            f"[1k-proof] baseline check (n={len(split.check)}): acc={base_check_metrics['overall']['accuracy']:.4f} "
            f"soft_nll={base_check_metrics['overall']['soft_nll']:.4f} ece={base_check_metrics['overall']['ece']:.4f} | jev triage {tri['elapsed_s']}s",
            flush=True,
        )

        for r_idx in range(int(args.max_rounds)):
            if accumulated_rows >= int(args.target_rows):
                break
            p_res = _propose_round_parallel(
                round_idx=r_idx,
                proposer_model=args.proposer_model,
                max_workers=int(args.proposer_workers),
                triage_brief=tri.get("brief", ""),
                cache=cache,
                episodes_per_slice=12,
            )
            cands, _ = to_slice_candidates(p_res["actions"], accumulated_slices, f"r{r_idx}")
            t_jev = time.perf_counter()
            with ThreadPoolExecutor(max_workers=min(len(cands), 8) or 1) as cpool:
                jres = list(cpool.map(lambda c: answerer.answer_candidate(c, firewall), cands))
            jev_s = time.perf_counter() - t_jev
            round_valid: list[DataSlice] = []
            for ds, st in jres:
                for k in fw_totals:
                    fw_totals[k] += int(st.get(k, 0))
                if ds is not None:
                    round_valid.append(ds)
            kept_r, pf = rank_and_filter_slices_with_herb(
                round_valid, scorer, str(base_model), min_mean_kl=0.02, min_row_kl=0.01
            )
            for ds in kept_r:
                accumulated_slices.append(ds)
            round_rows = sum(len(s.rows) for s in kept_r)
            accumulated_rows += round_rows
            synth_log.append(
                {
                    "round": r_idx,
                    "prop_s": p_res["elapsed_s"],
                    "prop_tok_s": p_res["tok_per_s"],
                    "prop_errs": len(p_res["errors"]),
                    "jev_s": round(jev_s, 2),
                    "kept_slices": len(kept_r),
                    "kept_rows": round_rows,
                    "cumul_rows": accumulated_rows,
                    "mean_kl": pf.get("mean_kl", 0.0),
                }
            )
            print(
                f"[1k-proof] round {r_idx:2d}: prop={p_res['elapsed_s']:.1f}s ({p_res['tok_per_s']} tok/s, errs={len(p_res['errors'])}) "
                f"| jev={jev_s:.1f}s | +{round_rows} high-KL rows (mean_kl={pf.get('mean_kl', 0):.3f}) -> total={accumulated_rows}/{args.target_rows}",
                flush=True,
            )

        ds_info = export_slices_dataset(accumulated_slices, out_dir, stem="jev_high_kl_1k")
        print(
            f"[1k-proof] synthesis complete in {time.perf_counter() - t_synth:.1f}s: "
            f"{len(accumulated_slices)} slices, {accumulated_rows} rows (contam_dropped={fw_totals['contaminated_dropped']}, "
            f"q_dropped={fw_totals['quality_dropped']}, quarantined={fw_totals['questions_quarantined']})",
            flush=True,
        )

        # 4. Launch 8 gentle-LLRD + strong anchor-soup Blackwell arms on the ~1,000-row wave
        _export_eval_items_jsonl(split.check, wave_dir / "check_split.jsonl")
        (wave_dir / "wave_payload.json").write_text(
            json.dumps(
                {
                    "tag": "1k_wave",
                    "parent_ckpt": str(base_model),
                    "replay_parquet": str(replay_pq),
                    "seed": int(args.seed),
                    "slices": _serialize_slices(accumulated_slices),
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
            r_path = wave_dir / f"arm_{arm_idx}_{ARM_SPECS_1K[arm_idx]['name']}/result.json"
            if proc.returncode == 0 and r_path.is_file():
                return json.loads(r_path.read_text(encoding="utf-8"))
            return None

        with ThreadPoolExecutor(max_workers=8) as gpool:
            arm_results = [r for r in gpool.map(_launch_arm, range(8)) if r is not None]
        print(f"[1k-proof] 8-GPU tournament finished ({len(arm_results)}/8 ok) in {time.perf_counter() - t_arms:.1f}s", flush=True)

        gate = GateConfig(primary_metric="soft_nll", min_gain=0.002, max_ece_regression=0.008, max_acc_regression=0.005)
        evals: list[dict[str, Any]] = []
        for ar in arm_results:
            passed, gain, reasons = check_promotion_gate(base_check_metrics, {"overall": ar["check_overall"]}, gate)
            ar["passed"] = passed
            ar["gain"] = gain
            ar["reasons"] = reasons
            evals.append(ar)

        improving = sorted(
            [
                a
                for a in evals
                if a["gain"] > 0.0
                and (float(a["check_overall"]["ece"]) - float(base_check_metrics["overall"]["ece"])) <= gate.max_ece_regression
                and (float(base_check_metrics["overall"]["accuracy"]) - float(a["check_overall"]["accuracy"])) <= gate.max_acc_regression
            ],
            key=lambda x: -x["gain"],
        )
        if len(improving) >= 2:
            top_m = improving[: min(3, len(improving))]
            tv_dir = wave_dir / "arm_tv_merge/ckpt"
            merge_task_vectors_on_disk(
                parent_dir=base_model,
                arm_dirs=[Path(a["ckpt_dir"]) for a in top_m],
                weights=[1.0 / len(top_m)] * len(top_m),
                out_dir=tv_dir,
                trim_density=0.8,
                sign_consensus=True,
            )
            tv_met = evaluate_predictions(split.check, scorer.score(split.check, model_ref=str(tv_dir)))
            tv_p, tv_g, tv_r = check_promotion_gate(base_check_metrics, tv_met, gate)
            evals.append({"arm_idx": 8, "name": "fp64_tv_merge", "ckpt_dir": str(tv_dir), "check_overall": tv_met["overall"], "passed": tv_p, "gain": tv_g, "reasons": tv_r})
            print(f"[1k-arm 8 fp64_tv_merge       ] acc={tv_met['overall']['accuracy']:.4f} soft_nll={tv_met['overall']['soft_nll']:.4f} ece={tv_met['overall']['ece']:.4f} gain={tv_g:+.4f}", flush=True)

            sp_dir = wave_dir / "arm_enc_soup/ckpt"
            soup_encoder_only_on_disk([Path(top_m[0]["ckpt_dir"]), Path(top_m[1]["ckpt_dir"])], head_source_index=0, weights=[0.5, 0.5], out_dir=sp_dir)
            sp_met = evaluate_predictions(split.check, scorer.score(split.check, model_ref=str(sp_dir)))
            sp_p, sp_g, sp_r = check_promotion_gate(base_check_metrics, sp_met, gate)
            evals.append({"arm_idx": 9, "name": "fp64_enc_soup", "ckpt_dir": str(sp_dir), "check_overall": sp_met["overall"], "passed": sp_p, "gain": sp_g, "reasons": sp_r})
            print(f"[1k-arm 9 fp64_enc_soup       ] acc={sp_met['overall']['accuracy']:.4f} soft_nll={sp_met['overall']['soft_nll']:.4f} ece={sp_met['overall']['ece']:.4f} gain={sp_g:+.4f}", flush=True)

        passing = sorted([e for e in evals if e["passed"]], key=lambda x: -x["gain"])
        best_any = max(evals, key=lambda x: x["gain"])
        winner = passing[0] if passing else best_any
        promoted = bool(passing)
        winner_persist = persist_dir / ("promoted_checkpoint" if promoted else "best_unpromoted_diagnostic")
        if winner_persist.exists():
            shutil.rmtree(winner_persist)
        shutil.copytree(winner["ckpt_dir"], winner_persist)
        print(
            f"[1k-proof] check winner ({'PROMOTED' if promoted else 'UNPROMOTED DIAGNOSTIC'}): {winner['name']} "
            f"(gain={winner['gain']:+.4f}) -> saved to {winner_persist}",
            flush=True,
        )

        # 5. Sealed `test` ONCE (n=1,042) for Baseline vs Pilot v2 vs Scaled 1k Winner
        base_test_preds = scorer.score(split.test, model_ref=str(base_model))
        v2_test_preds = scorer.score(split.test, model_ref=str(pilot_v2_model)) if pilot_v2_model.is_dir() else None
        w_test_preds = scorer.score(split.test, model_ref=str(winner_persist))
        base_test_met = evaluate_predictions(split.test, base_test_preds)
        w_test_met = evaluate_predictions(split.test, w_test_preds)
        w_test_boot_nll = paired_family_bootstrap(split.test, base_test_preds, w_test_preds, metric="soft_nll", n_boot=1000, seed=0)
        w_test_boot_acc = paired_family_bootstrap(split.test, base_test_preds, w_test_preds, metric="accuracy", n_boot=1000, seed=0)
        sealed_cmp: dict[str, Any] = {
            "n_test": len(split.test),
            "baseline": base_test_met["overall"],
            "scaled_1k_winner": {
                "name": winner["name"],
                "promoted": promoted,
                "overall": w_test_met["overall"],
                "boot_soft_nll": w_test_boot_nll,
                "boot_accuracy": w_test_boot_acc,
            },
        }
        if v2_test_preds is not None:
            v2_test_met = evaluate_predictions(split.test, v2_test_preds)
            sealed_cmp["pilot_v2_promoted"] = {
                "overall": v2_test_met["overall"],
                "boot_soft_nll": paired_family_bootstrap(split.test, base_test_preds, v2_test_preds, metric="soft_nll", n_boot=1000, seed=0),
                "boot_accuracy": paired_family_bootstrap(split.test, base_test_preds, v2_test_preds, metric="accuracy", n_boot=1000, seed=0),
            }
        print("[1k-proof] SEALED TEST COMPARISON:", json.dumps(sealed_cmp, indent=2), flush=True)

    # Free GPU 0 scorer before 8-GPU DI 0.3 runs
    # Clean scratch arm checkpoints before DI 0.3
    shutil.rmtree(wave_dir, ignore_errors=True)

    # 6. Official 8-GPU Decision Index 0.3: fixed-1k AND FULL suite-0.3 on Baseline vs Pilot v2 vs Scaled 1k Winner
    di03_results: dict[str, Any] = {}
    models_to_eval: list[tuple[str, Path]] = [("baseline_herb150m", base_model)]
    if pilot_v2_model.is_dir():
        models_to_eval.append(("pilot_v2_promoted", pilot_v2_model))
    models_to_eval.append((f"scaled_1k_{winner['name']}", winner_persist))

    for mode in ("fixed1k", "full"):
        di03_results[mode] = {}
        for label, mdir in models_to_eval:
            run_d = work_root / f"di03_{mode}_{label}"
            out_j = out_dir / f"di03_{mode}_{label}.json"
            di03_results[mode][label] = _run_di03_eval(mdir, f"{label}_{mode}", run_d, out_j, mode=mode, gpus=8)

    # Compute full suite benchmark-level deltas (baseline vs winner & baseline vs pilot_v2)
    def _bench_map(idx_path: Path) -> dict[str, float]:
        d = json.loads(idx_path.read_text(encoding="utf-8"))
        out: dict[str, float] = {}
        for bname, bobj in (d.get("benchmarks") or {}).items():
            if isinstance(bobj, dict) and "skill" in bobj:
                out[str(bname)] = float(bobj["skill"])
            elif isinstance(bobj, dict) and "score" in bobj:
                out[str(bname)] = float(bobj["score"])
        return out

    full_bench_deltas: dict[str, Any] = {}
    base_full_j = out_dir / "di03_full_baseline_herb150m.json"
    win_full_j = out_dir / f"di03_full_scaled_1k_{winner['name']}.json"
    if base_full_j.is_file() and win_full_j.is_file():
        bm_base = _bench_map(base_full_j)
        bm_win = _bench_map(win_full_j)
        diffs = {k: round(bm_win[k] - bm_base[k], 4) for k in bm_base if k in bm_win}
        top_gains = sorted(diffs.items(), key=lambda kv: -kv[1])[:8]
        top_drops = sorted(diffs.items(), key=lambda kv: kv[1])[:8]
        full_bench_deltas = {"top_gains": top_gains, "top_drops": top_drops}

    final_summary = {
        "total_elapsed_s": round(time.perf_counter() - t_total, 2),
        "synthesis": {
            "slices": len(accumulated_slices),
            "rows": accumulated_rows,
            "firewall": fw_totals,
            "rounds": synth_log,
            "dataset_jsonl": ds_info.get("jsonl_path"),
        },
        "check_baseline": base_check_metrics["overall"],
        "check_arms": [
            {"name": e["name"], "gain": round(e["gain"], 5), "passed": e["passed"], **e["check_overall"]}
            for e in evals
        ],
        "winner": {"name": winner["name"], "promoted": promoted, "path": str(winner_persist), "check_gain": round(winner["gain"], 5)},
        "sealed_test": sealed_cmp,
        "di03": di03_results,
        "full_suite_benchmark_deltas": full_bench_deltas,
    }
    (out_dir / "proof_summary.json").write_text(json.dumps(final_summary, indent=2), encoding="utf-8")
    print("[1k-proof] FINAL PROOF SUMMARY:", json.dumps(
        {
            "total_elapsed_s": final_summary["total_elapsed_s"],
            "synth_rows": accumulated_rows,
            "winner": final_summary["winner"],
            "di03": di03_results,
            "full_bench_deltas": full_bench_deltas,
        },
        indent=2,
    ), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Scaled ~1,000-Row Wave + Full Official DI 0.3 Proof")
    parser.add_argument("--worker-arm", type=int, default=None)
    parser.add_argument("--wave-dir", default=None)
    parser.add_argument("--base-work-root", default="/dev/shm/autoresearch_8gpu_20261129")
    parser.add_argument("--work-root", default="/dev/shm/autoresearch_1k_20261129")
    parser.add_argument("--persist-dir", default="/workspace/herb150m_autoresearch_1k_20261129")
    parser.add_argument("--proposer-model", default="gpt-6.2-sol")
    parser.add_argument("--proposer-workers", type=int, default=12)
    parser.add_argument("--max-rounds", type=int, default=12)
    parser.add_argument("--target-rows", type=int, default=960)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    if args.worker_arm is not None:
        _run_worker_arm(args)
    else:
        _run_coordinator(args)


if __name__ == "__main__":
    main()
