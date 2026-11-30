"""Unified TestForge CLI — HF Model Forge + TypeSafe-in-a-Box Workbench, Workflows, Shadow Mode & Demo."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from testforge.box.cases import CaseLibraryStore
from testforge.box.demo_seed import get_historical_step_one_status, seed_section7_demo
from testforge.box.engines import build_default_engine_registry
from testforge.box.releases import ShadowModeRunner, compute_company_metrics
from testforge.box.spark_monitor import query_spark_fleet_status
from testforge.box.workbench import WorkbenchApp, create_workbench_server
from testforge.box.workflows import list_workflows, load_workflow_dir, run_workflow
from testforge.distill.wclip_distill import estimate_cot_sc_budget
from testforge.modeling.registry import list_supported_families, resolve_backbone_spec
from testforge.schemalab.engine import run_smoke_test


def _default_repo_root() -> Path:
    return Path.cwd()


def _ensure_seeded(workflows_dir: Path, box_data_dir: Path) -> None:
    releases_dir = box_data_dir / "releases"
    if not (releases_dir / "herb-150m-v0.2.json").exists() and not (releases_dir / "tern-150m-v0.2.json").exists():
        seed_section7_demo(workflows_dir, box_data_dir)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="testforge", description="TestForge — Universal HF Forge & TypeSafe-in-a-Box CLI")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_ins = sub.add_parser("inspect-model", help="Inspect TestForge BackboneSpec for any supported HF architecture")
    p_ins.add_argument("--arch", required=True, help="HF model_type or alias (e.g. ultrabert, modernbert, qwen3, deberta-v2)")

    sub.add_parser("list-models", help="List all built-in Hugging Face backbone adapters")

    p_sl = sub.add_parser("schemalab", help="Closed-loop SchemaLab commands")
    p_sl_sub = p_sl.add_subparsers(dest="sl_cmd", required=True)
    p_sl_sub.add_parser("smoke-test", help="Run zero-dependency offline SchemaLab smoke test")
    p_gen = p_sl_sub.add_parser("generate-workflows", help="Emit offline oracle-labeled workflow JSONL")
    p_gen.add_argument("--seed", type=int, default=3407)
    p_gen.add_argument("--families-per-cell", type=int, default=1)

    p_bud = sub.add_parser("distill-budget", help="Estimate wall-clock hours for Gate 3 M-sample CoT-SC distillation")
    p_bud.add_argument("--rows", type=int, default=50_000)
    p_bud.add_argument("--rollouts", type=int, default=8)
    p_bud.add_argument("--avg-tokens", type=int, default=192)
    p_bud.add_argument("--tok-per-sec", type=float, default=12_000.0)
    p_bud.add_argument("--max-hours", type=float, default=3.0)

    p_seed = sub.add_parser("seed-demo", help="Seed Git-tracked box_data/ with the Section 7 Repair + Invoice demo")
    p_seed.add_argument("--workflows-dir", default="workflows")
    p_seed.add_argument("--box-data-dir", default="box_data")

    p_demo = sub.add_parser("demo", help="Run the full Section 7 Repair + Invoice-Transfer CLI demonstration")
    p_demo.add_argument("--workflows-dir", default="workflows")
    p_demo.add_argument("--box-data-dir", default="box_data")

    p_srv = sub.add_parser("serve", help="Launch the 5-View local TypeSafe-in-a-Box Workbench HTTP server")
    p_srv.add_argument("--host", default="127.0.0.1")
    p_srv.add_argument("--port", type=int, default=8765)
    p_srv.add_argument("--workflows-dir", default="workflows")
    p_srv.add_argument("--box-data-dir", default="box_data")

    p_shd = sub.add_parser("shadow", help="Run incumbent vs candidate shadow mode with stratified audit sampling")
    p_shd.add_argument("--workflow", default="repair_triage")
    p_shd.add_argument("--incumbent", default="herb-150m-v0.1")
    p_shd.add_argument("--candidate", default="herb-150m-v0.2")
    p_shd.add_argument("--workflows-dir", default="workflows")
    p_shd.add_argument("--box-data-dir", default="box_data")

    p_idx = sub.add_parser("index", help="Rebuild local SQLite lineage index from Git-tracked box_data/")
    p_idx.add_argument("--box-data-dir", default="box_data")

    p_spk = sub.add_parser("spark-status", help="Read-only live GPU/RAM/disk/telemetry status across DGX Spark fleet")
    p_spk.add_argument("--fleet-config", default="configs/dgx_spark_fleet.json")
    p_spk.add_argument("--hosts", nargs="*", default=None)
    p_spk.add_argument("--run-dir", default=None, help="Optional remote run directory with telemetry.jsonl / summary.json")

    p_fw = sub.add_parser("flywheel", help="Closed-loop Step One Flywheel (diagnose, synthesize, register)")
    p_fw_sub = p_fw.add_subparsers(dest="fw_cmd", required=True)

    p_fw_diag = p_fw_sub.add_parser("diagnose", help="Rank Decision Index 0.3 deficits vs Amber 150M (42.75)")
    p_fw_diag.add_argument("--scores-json", required=True, help="Path to decision-index-0.3.json / scores.json")
    p_fw_diag.add_argument("--top-n", type=int, default=15)

    p_fw_w2c = p_fw_sub.add_parser("build-when2call", help="Build firewalled Turn 1 (When2Call) teacher-scored pack")
    p_fw_w2c.add_argument("--out-dir", default="data_packs/flywheel_turn001_when2call")
    p_fw_w2c.add_argument("--teacher", choices=["openai", "typesafe", "both"], default="openai")
    p_fw_w2c.add_argument("--pilot-rows", type=int, default=0)
    p_fw_w2c.add_argument("--pref-train-rows", type=int, default=7500)
    p_fw_w2c.add_argument("--pref-val-rows", type=int, default=800)
    p_fw_w2c.add_argument("--sft-train-rows", type=int, default=3500)
    p_fw_w2c.add_argument("--cf-families", type=int, default=1250)
    p_fw_w2c.add_argument("--cf-val-families", type=int, default=150)
    p_fw_w2c.add_argument("--secondary-fraction", type=float, default=0.15)
    p_fw_w2c.add_argument("--secondary-weight", type=float, default=0.40)
    p_fw_w2c.add_argument("--blend-mode", choices=["linear", "log_linear"], default="linear")
    p_fw_w2c.add_argument("--primary-concurrency", type=int, default=16)
    p_fw_w2c.add_argument("--secondary-concurrency", type=int, default=8)
    p_fw_w2c.add_argument("--filter-disagree", action="store_true")
    p_fw_w2c.add_argument("--gold-anchor", type=float, default=0.0)
    p_fw_w2c.add_argument("--snapshot-dir", default=None)
    p_fw_w2c.add_argument("--register-box", action="store_true")
    p_fw_w2c.add_argument("--box-data-dir", default="box_data")

    p_fw_reg = p_fw_sub.add_parser("register-baseline", help="Record verified Step One baselines & Turn 1 in Box")
    p_fw_reg.add_argument("--box-data-dir", default="box_data")
    p_fw_reg.add_argument("--ledger-path", default="box_data/flywheel_ledger.jsonl")
    p_fw_reg.add_argument("--manifest", default=None, help="Optional turn_manifest.json from Turn 1 build")

    p_fw_w2 = p_fw_sub.add_parser("build-wave2", help="Build Wave 2 Multi-Deficit Super-Pack (Arts, NLI/RAG, Lang)")
    p_fw_w2.add_argument("--track", choices=["arts", "grounded_nli", "language_reasoning", "all"], default="all")
    p_fw_w2.add_argument("--base-data-dir", default="data_packs")
    p_fw_w2.add_argument("--teacher", choices=["openai", "typesafe", "both"], default="openai")
    p_fw_w2.add_argument("--pilot-per-task", type=int, default=0)
    p_fw_w2.add_argument("--secondary-fraction", type=float, default=0.15)
    p_fw_w2.add_argument("--secondary-weight", type=float, default=0.40)
    p_fw_w2.add_argument("--blend-mode", choices=["linear", "log_linear"], default="linear")
    p_fw_w2.add_argument("--primary-concurrency", type=int, default=20)
    p_fw_w2.add_argument("--secondary-concurrency", type=int, default=8)
    p_fw_w2.add_argument("--gold-anchor", type=float, default=0.50)
    p_fw_w2.add_argument("--register-box", action="store_true")
    p_fw_w2.add_argument("--box-data-dir", default="box_data")

    p_fw_mine = p_fw_sub.add_parser("mine-and-rescore", help="Mine low-prob rows via checkpoint and rescore hard labels")
    p_fw_mine.add_argument("--checkpoint", required=True)
    p_fw_mine.add_argument("--parquets", nargs="+", required=True)
    p_fw_mine.add_argument("--out-dir", default="data_packs/flywheel_mined_rescored")
    p_fw_mine.add_argument("--max-scan-rows", type=int, default=50000)
    p_fw_mine.add_argument("--max-hard-rows", type=int, default=10000)
    p_fw_mine.add_argument("--low-prob-threshold", type=float, default=0.55)
    p_fw_mine.add_argument("--replay-frac", type=float, default=0.25)
    p_fw_mine.add_argument("--max-seq-len", type=int, default=2048)
    p_fw_mine.add_argument("--batch-size", type=int, default=16)
    p_fw_mine.add_argument("--attention-mode", choices=["tree", "flat"], default="tree")
    p_fw_mine.add_argument("--teacher", choices=["openai", "typesafe", "both"], default="openai")
    p_fw_mine.add_argument("--secondary-fraction", type=float, default=0.15)
    p_fw_mine.add_argument("--gold-anchor", type=float, default=0.50)

    p_fw_cal = p_fw_sub.add_parser("build-cal3k", help="Build stratified 3K teacher calibration split from val pools")
    p_fw_cal.add_argument("--base-data-dir", default="data_packs")
    p_fw_cal.add_argument("--out-dir", default="data_packs/flywheel_cal_3k")
    p_fw_cal.add_argument("--target-rows", type=int, default=3000)
    p_fw_cal.add_argument("--teacher", choices=["openai", "typesafe", "both"], default="openai")
    p_fw_cal.add_argument("--secondary-fraction", type=float, default=0.25)
    p_fw_cal.add_argument("--val-parquets", nargs="*", default=None)

    p_fw_w3 = p_fw_sub.add_parser("build-wave3-synth", help="Generate & double-verify Wave 3 reasoning-synthesized pack")
    p_fw_w3.add_argument("--tasks", nargs="+", default=None, help="Subset of Wave 3 tasks (default: all 6)")
    p_fw_w3.add_argument("--generator-model", default="gpt-5.4")
    p_fw_w3.add_argument("--reasoning-effort", choices=["low", "medium", "high"], default="medium")
    p_fw_w3.add_argument("--bbh-verifier-model", default="gpt-6-sol", help="Blind reasoning verifier model for BBH (pass 'none' to disable)")
    p_fw_w3.add_argument("--teacher", choices=["openai", "typesafe", "both"], default="both")
    p_fw_w3.add_argument("--secondary-fraction", type=float, default=0.20)
    p_fw_w3.add_argument("--gold-anchor", type=float, default=0.25)
    p_fw_w3.add_argument("--max-cost-usd", type=float, default=10.0)
    p_fw_w3.add_argument("--episodes-per-task", default=None, help="Integer for all tasks or task=N,task2=N2")
    p_fw_w3.add_argument("--pilot", action="store_true")
    p_fw_w3.add_argument("--out-dir", default=None)
    p_fw_w3.add_argument("--concurrency", type=int, default=8)
    p_fw_w3.add_argument("--register-box", action="store_true")
    p_fw_w3.add_argument("--box-data-dir", default="box_data")

    p_fw_ws = p_fw_sub.add_parser("worker-status", help="Show FlywheelWorker queue, lock & live fleet GPU eligibility")
    p_fw_ws.add_argument("--box-data-dir", default="box_data")
    p_fw_ws.add_argument("--worker-dir", default=None)
    p_fw_ws.add_argument("--fleet-config", default="configs/dgx_spark_fleet.json")
    p_fw_ws.add_argument("--allowed-hosts", nargs="+", default=None)
    p_fw_ws.add_argument("--skip-fleet-probe", action="store_true")

    p_fw_we = p_fw_sub.add_parser("worker-enqueue", help="Sync HypothesisLedger or import Tern backlog into worker queue")
    p_fw_we.add_argument("--box-data-dir", default="box_data")
    p_fw_we.add_argument("--worker-dir", default=None)
    p_fw_we.add_argument("--sync-ledger", action="store_true")
    p_fw_we.add_argument("--from-tern-backlog", default=None)
    p_fw_we.add_argument("--adapter", default="spark_testforge_train")
    p_fw_we.add_argument("--eval-adapter", default="tern_di_eval")
    p_fw_we.add_argument("--parent-checkpoint", default=None)
    p_fw_we.add_argument("--train-parquets", nargs="+", default=None)

    p_fw_wr = p_fw_sub.add_parser("worker-run", help="Run unattended FlywheelWorker tick or watch loop")
    p_fw_wr.add_argument("--once", action="store_true")
    p_fw_wr.add_argument("--watch", action="store_true")
    p_fw_wr.add_argument("--interval-sec", type=float, default=60.0)
    p_fw_wr.add_argument("--max-ticks", type=int, default=None)
    p_fw_wr.add_argument("--dry-run", action="store_true")
    p_fw_wr.add_argument("--allowed-hosts", nargs="+", default=None)
    p_fw_wr.add_argument("--auto-promote", action="store_true")
    p_fw_wr.add_argument("--max-concurrent-jobs", type=int, default=1)
    p_fw_wr.add_argument("--box-data-dir", default="box_data")
    p_fw_wr.add_argument("--worker-dir", default=None)
    p_fw_wr.add_argument("--fleet-config", default="configs/dgx_spark_fleet.json")

    p_fw_amb = p_fw_sub.add_parser("audit-amber-nli", help="Run zero-training Amber vs 3-teacher audit & cache NLI logits")
    p_fw_amb.add_argument("--amber-dir", default="data_packs/cache/amber-150m")
    p_fw_amb.add_argument("--train-records", default=None)
    p_fw_amb.add_argument("--calibrated-targets", default=None)
    p_fw_amb.add_argument("--teacher-question", default=None)
    p_fw_amb.add_argument("--diagnostic-dir", default="/Users/ericlewis/Developer/Tern/experiments/three_way_nli_diagnostic_20261120")
    p_fw_amb.add_argument("--out-dir", default="data_packs/flywheel_nli_6912_amber_logits")
    p_fw_amb.add_argument("--device", default="auto")
    p_fw_amb.add_argument("--dtype", default="auto")
    p_fw_amb.add_argument("--orders", type=int, default=2)
    p_fw_amb.add_argument("--token-budget", type=int, default=None)

    p_fw_trb = p_fw_sub.add_parser("build-toolret-hardneg", help="Build fictional hard-negative ToolRet train & 32-cand dev/confirm packs")
    p_fw_trb.add_argument("--out-dir", default="data_packs/flywheel_toolret_hardneg")
    p_fw_trb.add_argument("--train-queries", type=int, default=1200)
    p_fw_trb.add_argument("--train-candidates", type=int, default=8)
    p_fw_trb.add_argument("--dev-queries", type=int, default=300)
    p_fw_trb.add_argument("--confirm-queries", type=int, default=300)
    p_fw_trb.add_argument("--eval-candidates", type=int, default=32)
    p_fw_trb.add_argument("--below10-frac", type=float, default=0.30)
    p_fw_trb.add_argument("--seed", type=int, default=20261120)

    p_fw_tre = p_fw_sub.add_parser("eval-toolret-hardneg", help="Evaluate checkpoint vs BM25 on 32-candidate ToolRet split")
    p_fw_tre.add_argument("--checkpoint", required=True)
    p_fw_tre.add_argument("--parquet", required=True)
    p_fw_tre.add_argument("--records", required=True)
    p_fw_tre.add_argument("--layout", default=None, choices=["state_first", "qo_first", "q_state_o"])
    p_fw_tre.add_argument("--render-format", default="lean_start", choices=["compact", "lean_start"])
    p_fw_tre.add_argument("--max-seq-len", type=int, default=2048)
    p_fw_tre.add_argument("--max-questions-per-seq", type=int, default=8)
    p_fw_tre.add_argument("--batch-size", type=int, default=4)
    p_fw_tre.add_argument("--cpu", action="store_true")

    p_fw_ar = p_fw_sub.add_parser(
        "autoresearch",
        help="Run Herb-150M autoresearch data-discovery & Jev distillation flywheel",
    )
    p_fw_ar.add_argument(
        "--eval-packs",
        nargs="+",
        default=[
            "data_packs/negation_noul_v1/eval_sealed.jsonl",
            "data_packs/evidence_conflict_v1/train.jsonl",
        ],
    )
    p_fw_ar.add_argument("--read-pack", default=None)
    p_fw_ar.add_argument("--check-pack", default=None)
    p_fw_ar.add_argument("--test-pack", default=None)
    p_fw_ar.add_argument("--scores-json", default=None)
    p_fw_ar.add_argument("--backbone", default="ericlewis/herb-150m")
    p_fw_ar.add_argument("--herb-backend", choices=["local", "endpoint", "offline-demo"], default="local")
    p_fw_ar.add_argument("--herb-endpoint", default=None)
    p_fw_ar.add_argument("--herb-orders", type=int, default=1)
    p_fw_ar.add_argument("--proposer", default="gpt-6.2-sol")
    p_fw_ar.add_argument("--proposer-base-url", default=None)
    p_fw_ar.add_argument(
        "--proposer-transport",
        choices=["auto", "responses-ws", "openai_parallel", "responses-http", "chat-compat"],
        default="auto",
    )
    p_fw_ar.add_argument("--service-tier", default="ultrafast")
    p_fw_ar.add_argument("--reasoning-effort", default=None)
    p_fw_ar.add_argument("--text-verbosity", default="low")
    p_fw_ar.add_argument("--jev-model", default="jev-latest")
    p_fw_ar.add_argument("--use-jev-triage", action="store_true")
    p_fw_ar.add_argument("--use-jev-quality-gate", action="store_true")
    p_fw_ar.add_argument("--use-jev-strategy", action="store_true")
    p_fw_ar.add_argument("--herb-prefilter-min-kl", type=float, default=None)
    p_fw_ar.add_argument("--warm-gpu-trainer", action="store_true")
    p_fw_ar.add_argument("--replay-parquet", nargs="*", default=[])
    p_fw_ar.add_argument("--cal-parquet", default=None)
    p_fw_ar.add_argument("--out-dir", default="runs/autoresearch_flywheel")
    p_fw_ar.add_argument("--max-steps", type=int, default=5)
    p_fw_ar.add_argument("--tries", type=int, default=3)
    p_fw_ar.add_argument("--max-proposals", type=int, default=12)
    p_fw_ar.add_argument("--examples", type=int, default=12)
    p_fw_ar.add_argument("--min-gain", type=float, default=0.005)
    p_fw_ar.add_argument(
        "--metric",
        choices=["soft_nll", "brier", "ece", "accuracy", "mean_p_gold"],
        default="soft_nll",
    )
    p_fw_ar.add_argument("--candidate-eval-mode", choices=["per_action", "batch"], default="per_action")
    p_fw_ar.add_argument("--ledger-path", default=None)
    p_fw_ar.add_argument("--train-max-steps", type=int, default=400)
    p_fw_ar.add_argument("--encoder-lr", type=float, default=2e-5)
    p_fw_ar.add_argument("--head-lr", type=float, default=1.5e-4)
    p_fw_ar.add_argument("--llrd", type=float, default=0.68)
    p_fw_ar.add_argument("--slice-upsample-ratio", type=float, default=0.45)
    p_fw_ar.add_argument("--proposer-max-cost", type=float, default=50.0)
    p_fw_ar.add_argument("--seed", type=int, default=0)
    p_fw_ar.add_argument("--run-sealed-test", action="store_true")

    p_mtv = sub.add_parser("merge-task-vectors", help="FP64 227-tensor task-vector merge from shared parent")
    p_mtv.add_argument("--parent", required=True, help="Parent HF checkpoint directory")
    p_mtv.add_argument("--arms", nargs="+", required=True, help="Two or more specialist checkpoint directories")
    p_mtv.add_argument("--weights", nargs="+", type=float, required=True, help="Per-arm task-vector weights")
    p_mtv.add_argument("--out-dir", required=True)
    p_mtv.add_argument("--trim-density", type=float, default=1.0)
    p_mtv.add_argument("--sign-consensus", action="store_true")

    p_soup = sub.add_parser("soup-encoders", help="FP64 encoder-only weight soup preserving a chosen head untouched")
    p_soup.add_argument("--checkpoints", nargs="+", required=True, help="Two or more HF checkpoint directories")
    p_soup.add_argument("--weights", nargs="*", type=float, default=None, help="Optional weights (default: uniform)")
    p_soup.add_argument("--head-source-index", type=int, default=0, help="Index of checkpoint supplying the head")
    p_soup.add_argument("--out-dir", required=True)

    args = parser.parse_args(argv)

    if args.cmd == "inspect-model":
        spec = resolve_backbone_spec(args.arch)
        print(json.dumps(spec.to_dict(), indent=2))
        return

    if args.cmd == "list-models":
        rows = [
            {
                "model_type": s.model_type,
                "family": s.family.value,
                "sequence": s.default_sequence_mode,
                "head": s.default_head_type,
                "local_window": s.local_window_radius,
                "fp32_master": s.require_fp32_master_weights,
                "enc_lr": s.recommended_enc_lr,
            }
            for s in list_supported_families()
        ]
        print(json.dumps(rows, indent=2))
        return

    if args.cmd == "schemalab" and args.sl_cmd == "smoke-test":
        print(json.dumps(run_smoke_test(), indent=2))
        return

    if args.cmd == "schemalab" and args.sl_cmd == "generate-workflows":
        from testforge.schemalab.workflow_generator import generate_workflows

        if args.families_per_cell < 1:
            p_gen.error("--families-per-cell must be positive")
        for record in generate_workflows(seed=args.seed, families_per_cell=args.families_per_cell):
            print(record.to_json())
        return

    if args.cmd == "distill-budget":
        est = estimate_cot_sc_budget(
            n_rows=args.rows,
            rollouts_per_row=args.rollouts,
            avg_output_tokens=args.avg_tokens,
            aggregate_tok_per_sec=args.tok_per_sec,
            target_max_hours=args.max_hours,
        )
        print(json.dumps(est.to_dict(), indent=2))
        return

    if args.cmd == "seed-demo":
        res = seed_section7_demo(args.workflows_dir, args.box_data_dir)
        print(json.dumps({"seeded": res["seeded"], "releases": res["releases"]}, indent=2))
        return

    if args.cmd == "index":
        store = CaseLibraryStore(args.box_data_dir)
        print(json.dumps({"rebuilt": store.rebuild_index()}, indent=2))
        return

    if args.cmd == "spark-status":
        out = query_spark_fleet_status(args.fleet_config, hosts=args.hosts, run_dir=args.run_dir)
        print(json.dumps(out, indent=2))
        return

    if args.cmd == "flywheel":
        from testforge.flywheel.turn_runner import (
            diagnose_decision_index_deficits,
            register_step_one_baselines_and_turn1,
            run_when2call_turn_build,
        )

        if args.fw_cmd == "diagnose":
            payload = json.loads(Path(args.scores_json).read_text(encoding="utf-8"))
            print(json.dumps(diagnose_decision_index_deficits(payload, top_n=args.top_n), indent=2))
            return

        if args.fw_cmd == "build-when2call":
            manifest = run_when2call_turn_build(
                out_dir=args.out_dir,
                teacher_mode=args.teacher,
                pilot_rows=args.pilot_rows,
                pref_train_rows=args.pref_train_rows,
                pref_val_rows=args.pref_val_rows,
                sft_train_rows=args.sft_train_rows,
                cf_families=args.cf_families,
                cf_val_families=args.cf_val_families,
                secondary_fraction=args.secondary_fraction,
                secondary_weight=args.secondary_weight,
                blend_mode=args.blend_mode,
                primary_concurrency=args.primary_concurrency,
                secondary_concurrency=args.secondary_concurrency,
                filter_choice_disagreement=args.filter_disagree,
                gold_anchor_weight=args.gold_anchor,
                snapshot_dir=args.snapshot_dir,
                register_box=args.register_box,
                box_data_dir=args.box_data_dir,
            )
            print(json.dumps(manifest, indent=2))
            return

        if args.fw_cmd == "register-baseline":
            manifest = json.loads(Path(args.manifest).read_text(encoding="utf-8")) if args.manifest else None
            out = register_step_one_baselines_and_turn1(
                box_data_dir=args.box_data_dir,
                ledger_path=args.ledger_path,
                turn1_manifest=manifest,
            )
            print(json.dumps(out, indent=2))
            return

        if args.fw_cmd == "build-wave2":
            from testforge.flywheel.turn_runner import run_wave2_superpack_build

            out = run_wave2_superpack_build(
                track=args.track,
                base_data_dir=args.base_data_dir,
                teacher_mode=args.teacher,
                pilot_per_task=args.pilot_per_task,
                secondary_fraction=args.secondary_fraction,
                secondary_weight=args.secondary_weight,
                blend_mode=args.blend_mode,
                primary_concurrency=args.primary_concurrency,
                secondary_concurrency=args.secondary_concurrency,
                gold_anchor_weight=args.gold_anchor,
                register_box=args.register_box,
                box_data_dir=args.box_data_dir,
            )
            print(json.dumps(out, indent=2))
            return

        if args.fw_cmd == "mine-and-rescore":
            from testforge.flywheel.turn_runner import run_mine_and_rescore

            out = run_mine_and_rescore(
                checkpoint_dir=args.checkpoint,
                parquet_patterns=args.parquets,
                out_dir=args.out_dir,
                max_scan_rows=args.max_scan_rows,
                max_hard_rows=args.max_hard_rows,
                low_prob_threshold=args.low_prob_threshold,
                replay_frac=args.replay_frac,
                max_seq_len=args.max_seq_len,
                batch_size=args.batch_size,
                attention_mode=args.attention_mode,
                teacher_mode=args.teacher,
                secondary_fraction=args.secondary_fraction,
                gold_anchor_weight=args.gold_anchor,
            )
            print(json.dumps(out, indent=2))
            return

        if args.fw_cmd == "build-cal3k":
            from testforge.flywheel.turn_runner import build_calibration_3k

            out = build_calibration_3k(
                val_parquets=args.val_parquets,
                base_data_dir=args.base_data_dir,
                out_dir=args.out_dir,
                target_rows=args.target_rows,
                teacher_mode=args.teacher,
                secondary_fraction=args.secondary_fraction,
            )
            print(json.dumps(out, indent=2))
            return

        if args.fw_cmd == "build-wave3-synth":
            from testforge.flywheel.turn_runner import run_wave3_synth_build
            from testforge.flywheel.wave3_reasoning_synth import WAVE3_TASKS

            selected = list(args.tasks) if args.tasks else list(WAVE3_TASKS)
            ep_map = None
            if args.episodes_per_task:
                raw_ep = str(args.episodes_per_task).strip()
                if raw_ep.isdigit():
                    ep_map = {t: int(raw_ep) for t in selected}
                else:
                    ep_map = {}
                    for part in raw_ep.split(","):
                        if "=" in part:
                            k, v = part.split("=", 1)
                            ep_map[k.strip()] = int(v.strip())
            ver_m = None if str(args.bbh_verifier_model).lower() == "none" else args.bbh_verifier_model
            out = run_wave3_synth_build(
                tasks=selected,
                episodes_per_task=ep_map,
                generator_model=args.generator_model,
                reasoning_effort=args.reasoning_effort,
                bbh_verifier_model=ver_m,
                teacher_mode=args.teacher,
                secondary_fraction=args.secondary_fraction,
                gold_anchor_weight=args.gold_anchor,
                max_cost_usd=args.max_cost_usd,
                concurrency=args.concurrency,
                pilot=args.pilot,
                out_dir=args.out_dir,
                register_box=args.register_box,
                box_data_dir=args.box_data_dir,
            )
            print(json.dumps(out, indent=2))
            return

        if args.fw_cmd == "worker-status":
            from testforge.flywheel.worker import FlywheelWorker

            worker = FlywheelWorker(
                box_data_dir=args.box_data_dir,
                worker_dir=args.worker_dir,
                fleet_config_path=args.fleet_config,
                allowed_hosts=args.allowed_hosts,
            )
            print(json.dumps(worker.get_status(probe_fleet=not args.skip_fleet_probe), indent=2))
            return

        if args.fw_cmd == "worker-enqueue":
            from testforge.flywheel.worker import FlywheelWorker

            worker = FlywheelWorker(
                box_data_dir=args.box_data_dir,
                worker_dir=args.worker_dir,
            )
            out: dict[str, Any] = {}
            if args.sync_ledger or not args.from_tern_backlog:
                out["synced_job_ids"] = worker.sync_queue_from_ledger()
            if args.from_tern_backlog:
                extra: dict[str, Any] = {
                    "train_adapter": args.adapter,
                    "eval_adapter": args.eval_adapter,
                }
                if args.parent_checkpoint:
                    extra["backbone"] = args.parent_checkpoint
                if args.train_parquets:
                    extra["train_parquets"] = list(args.train_parquets)
                job = worker.import_tern_backlog(args.from_tern_backlog, extra_job_spec=extra)
                out["imported_job"] = job.to_dict()
            print(json.dumps(out, indent=2))
            return

        if args.fw_cmd == "worker-run":
            from testforge.flywheel.worker import FlywheelWorker

            worker = FlywheelWorker(
                box_data_dir=args.box_data_dir,
                worker_dir=args.worker_dir,
                fleet_config_path=args.fleet_config,
                allowed_hosts=args.allowed_hosts,
                auto_promote=args.auto_promote,
                max_concurrent_jobs=args.max_concurrent_jobs,
            )
            if args.watch and not args.once:
                hist = worker.run_watch(
                    interval_sec=args.interval_sec,
                    max_ticks=args.max_ticks,
                    dry_run=args.dry_run,
                )
                print(json.dumps({"ticks": len(hist), "last": hist[-1] if hist else None}, indent=2))
            else:
                print(json.dumps(worker.tick(dry_run=args.dry_run), indent=2))
            return

        if args.fw_cmd == "audit-amber-nli":
            from testforge.distill.amber_logit_distill import run_amber_nli_audit_and_build_pack

            out = run_amber_nli_audit_and_build_pack(
                amber_dir=args.amber_dir,
                train_records=args.train_records,
                calibrated_targets=args.calibrated_targets,
                teacher_question=args.teacher_question,
                diag_dir=args.diagnostic_dir,
                out_dir=args.out_dir,
                device=args.device,
                dtype=args.dtype,
                orders=args.orders,
                token_budget=args.token_budget,
            )
            print(json.dumps(out, indent=2))
            return

        if args.fw_cmd == "build-toolret-hardneg":
            from testforge.flywheel.toolret_hard_negatives import build_toolret_hardneg_pack

            out = build_toolret_hardneg_pack(
                out_dir=args.out_dir,
                train_queries=args.train_queries,
                train_candidates=args.train_candidates,
                dev_queries=args.dev_queries,
                confirm_queries=args.confirm_queries,
                eval_candidates=args.eval_candidates,
                below10_frac=args.below10_frac,
                seed=args.seed,
            )
            print(json.dumps(out, indent=2))
            return

        if args.fw_cmd == "eval-toolret-hardneg":
            from testforge.flywheel.toolret_hard_negatives import evaluate_toolret_checkpoint

            out = evaluate_toolret_checkpoint(
                checkpoint_dir=args.checkpoint,
                parquet_path=args.parquet,
                records_jsonl=args.records,
                layout=args.layout,
                render_format=args.render_format,
                max_seq_len=args.max_seq_len,
                max_questions_per_seq=args.max_questions_per_seq,
                batch_size=args.batch_size,
                use_cpu=args.cpu,
            )
            out.pop("_cache", None)
            print(json.dumps(out, indent=2))
            return

        if args.fw_cmd == "autoresearch":
            from testforge.flywheel.autoresearch_data import (
                AnthropicSliceProposer,
                AutoresearchConfig,
                GateConfig,
                HerbEndpointScorer,
                JevFailureTriager,
                JevSliceAnswerer,
                JevStrategySelector,
                JsonDiskCache,
                LocalHerbCheckpointScorer,
                LocalTrainFromScratchTrainer,
                OpenAICompatibleChatProposer,
                OpenAIRealtimeResponsesProposer,
                OpenAISliceProposer,
                ParallelOpenAISliceProposer,
                WarmInProcessHerbBackend,
                build_family_stratified_split,
                build_offline_demo_backends,
                build_presplit_eval,
                evaluate_sealed_test,
                load_eval_items,
                load_weak_topic_deficits,
                run_autoresearch_loop,
            )

            if args.read_pack and args.check_pack and args.test_pack:
                r_items, r_q = load_eval_items(args.read_pack, seed=args.seed)
                c_items, c_q = load_eval_items(args.check_pack, seed=args.seed)
                t_items, t_q = load_eval_items(args.test_pack, seed=args.seed)
                split = build_presplit_eval(r_items, c_items, t_items)
                quarantined_eval = r_q + c_q + t_q
            else:
                all_items, quarantined_eval = load_eval_items(args.eval_packs, seed=args.seed)
                split = build_family_stratified_split(all_items, seed=args.seed)

            weak_deficits = load_weak_topic_deficits(args.scores_json) if args.scores_json else None
            out_dir = Path(args.out_dir)
            out_dir.mkdir(parents=True, exist_ok=True)
            cache = JsonDiskCache(out_dir / "cache")

            cfg = AutoresearchConfig(
                max_steps=args.max_steps,
                tries=args.tries,
                max_proposals=args.max_proposals,
                examples=args.examples,
                candidate_eval_mode=args.candidate_eval_mode,
                gate=GateConfig(primary_metric=args.metric, min_gain=args.min_gain),
                ledger_path=args.ledger_path,
                out_dir=out_dir,
                seed=args.seed,
                herb_prefilter_min_kl=args.herb_prefilter_min_kl,
            )

            triager = None
            strategy_selector = None
            warm_backend = None
            if args.herb_backend == "offline-demo":
                proposer, answerer, trainer, scorer = build_offline_demo_backends(split, seed=args.seed)
                baseline_ref = "offline_demo_baseline"
            else:
                transport = str(args.proposer_transport)
                is_luna = "luna" in str(args.proposer).lower()
                eff_tier = None if (is_luna or not args.service_tier or args.service_tier == "none") else args.service_tier
                eff_reason = args.reasoning_effort if args.reasoning_effort is not None else ("none" if is_luna else "low")
                if transport == "chat-compat" or (transport == "auto" and args.proposer_base_url):
                    if not args.proposer_base_url:
                        raise ValueError("--proposer-base-url is required for --proposer-transport=chat-compat")
                    proposer = OpenAICompatibleChatProposer(
                        model=args.proposer,
                        base_url=args.proposer_base_url,
                        cache=cache,
                    )
                elif transport == "openai_parallel":
                    proposer = ParallelOpenAISliceProposer(
                        model=args.proposer,
                        service_tier=eff_tier,
                        reasoning_effort=eff_reason,
                        text_verbosity=args.text_verbosity,
                        cache=cache,
                    )
                elif str(args.proposer).lower().startswith("claude"):
                    proposer = AnthropicSliceProposer(model=args.proposer, cache=cache)
                elif transport == "responses-ws" or (
                    transport == "auto" and str(args.proposer).lower().startswith("gpt-6")
                ):
                    proposer = OpenAIRealtimeResponsesProposer(
                        model=args.proposer,
                        service_tier=eff_tier,
                        reasoning_effort=eff_reason,
                        text_verbosity=args.text_verbosity,
                        cache=cache,
                    )
                else:
                    proposer = OpenAISliceProposer(
                        model=args.proposer,
                        max_cost_usd=args.proposer_max_cost,
                        cache=cache,
                    )
                answerer = JevSliceAnswerer(
                    model=args.jev_model,
                    cache=cache,
                    enable_quality_gate=bool(args.use_jev_quality_gate),
                )
                if args.use_jev_triage:
                    triager = JevFailureTriager(model=args.jev_model, cache=cache)
                if args.use_jev_strategy:
                    strategy_selector = JevStrategySelector(model=args.jev_model, cache=cache)
                if args.warm_gpu_trainer and args.herb_backend == "local":
                    warm_backend = WarmInProcessHerbBackend(
                        base_backbone=args.backbone,
                        replay_parquets=args.replay_parquet,
                        max_steps=args.train_max_steps,
                        encoder_lr=args.encoder_lr,
                        head_lr=args.head_lr,
                        llrd=args.llrd,
                        slice_upsample_ratio=args.slice_upsample_ratio,
                        seed=args.seed,
                    )
                    trainer = warm_backend
                    scorer = warm_backend
                else:
                    trainer = LocalTrainFromScratchTrainer(
                        base_backbone=args.backbone,
                        work_dir=out_dir / "train_runs",
                        val_items=split.check,
                        replay_parquets=args.replay_parquet,
                        cal_parquet=args.cal_parquet,
                        max_steps=args.train_max_steps,
                        encoder_lr=args.encoder_lr,
                        head_lr=args.head_lr,
                        llrd=args.llrd,
                        slice_upsample_ratio=args.slice_upsample_ratio,
                    )
                    if args.herb_backend == "endpoint":
                        if not args.herb_endpoint:
                            raise ValueError("--herb-endpoint is required when --herb-backend=endpoint")
                        scorer = HerbEndpointScorer(
                            args.herb_endpoint,
                            orders=args.herb_orders,
                            cache=cache,
                        )
                    else:
                        scorer = LocalHerbCheckpointScorer(
                            args.backbone,
                            orders=args.herb_orders,
                            cache=cache,
                        )
                baseline_ref = args.backbone

            try:
                with proposer, answerer:
                    run = run_autoresearch_loop(
                        split,
                        proposer=proposer,
                        answerer=answerer,
                        trainer=trainer,
                        scorer=scorer,
                        config=cfg,
                        baseline_model_ref=baseline_ref,
                        weak_topic_deficits=weak_deficits,
                        triager=triager,
                        strategy_selector=strategy_selector,
                    )
                    sealed = (
                        evaluate_sealed_test(run, split, scorer, seed=args.seed)
                        if args.run_sealed_test
                        else None
                    )
            finally:
                if triager is not None:
                    triager.close()
                if strategy_selector is not None:
                    strategy_selector.close()
                if warm_backend is not None:
                    warm_backend.close()

            payload = {
                "backend": args.herb_backend,
                "split_counts": {
                    "read": len(split.read),
                    "check": len(split.check),
                    "test": len(split.test),
                    "quarantined_eval": quarantined_eval,
                },
                "stop_reason": run.stop_reason,
                "proposal_calls": run.proposal_calls,
                "kept_steps": len(run.snapshots) - 1,
                "accepted_slices": [s.name for s in run.accepted_slices],
                "firewall_stats": run.firewall_stats,
                "baseline_check": run.snapshots[0].check_metrics["overall"],
                "final_check": run.snapshots[-1].check_metrics["overall"],
                "sealed_test": sealed,
                "out_dir": str(out_dir),
            }
            print(json.dumps(payload, indent=2))
            return

    if args.cmd == "merge-task-vectors":
        from testforge.training.task_vector_merge import merge_task_vectors_on_disk

        out = merge_task_vectors_on_disk(
            parent_dir=args.parent,
            arm_dirs=args.arms,
            weights=args.weights,
            out_dir=args.out_dir,
            trim_density=args.trim_density,
            sign_consensus=args.sign_consensus,
        )
        print(json.dumps(out, indent=2))
        return

    if args.cmd == "soup-encoders":
        from testforge.training.encoder_soup import soup_encoder_only_on_disk

        out = soup_encoder_only_on_disk(
            checkpoint_dirs=args.checkpoints,
            weights=args.weights,
            head_source_index=args.head_source_index,
            out_dir=args.out_dir,
        )
        print(json.dumps(out, indent=2))
        return

    if args.cmd == "shadow":
        wf_dir = Path(args.workflows_dir)
        bd_dir = Path(args.box_data_dir)
        _ensure_seeded(wf_dir, bd_dir)
        wf = load_workflow_dir(wf_dir / args.workflow)
        engines = build_default_engine_registry()
        store = CaseLibraryStore(bd_dir)
        runner = ShadowModeRunner(wf, engines.get(args.incumbent), engines.get(args.candidate), store=store)
        out = runner.run_batch([e["state"] for e in wf.examples], persist=False)
        print(json.dumps(out, indent=2))
        return

    if args.cmd == "demo":
        wf_dir = Path(args.workflows_dir)
        bd_dir = Path(args.box_data_dir)
        _ensure_seeded(wf_dir, bd_dir)
        app = WorkbenchApp(wf_dir, bd_dir)
        repair_wf = app.workflows["repair_triage"]
        inv_wf = app.workflows["invoice_matching"]

        summary = {
            "1_linguistic_incident_loaner_passed": {
                "v0_1_action": run_workflow(repair_wf, app.engines.get("herb-150m-v0.1"), repair_wf.examples[0]["state"]).outcome.action,
                "v0_2_action": run_workflow(repair_wf, app.engines.get("herb-150m-v0.2"), repair_wf.examples[0]["state"]).outcome.action,
            },
            "2_decisive_linguistic_flip_original_passed": {
                "v0_2_action": run_workflow(repair_wf, app.engines.get("herb-150m-v0.2"), repair_wf.examples[1]["state"]).outcome.action,
                "v0_2_remedy_preserved": run_workflow(repair_wf, app.engines.get("herb-150m-v0.2"), repair_wf.examples[1]["state"]).judgments["requested_remedy"]["top_id"],
            },
            "3_ambiguous_it_passed_escalation": {
                "v0_2_outcome": run_workflow(repair_wf, app.engines.get("herb-150m-v0.2"), repair_wf.examples[2]["state"]).outcome.to_dict(),
            },
            "4_cheaper_rival_deterministic_literal_serial": {
                "v0_2_outcome": run_workflow(repair_wf, app.engines.get("herb-150m-v0.2"), repair_wf.examples[3]["state"]).outcome.to_dict(),
            },
            "5_omitted_third_device_review": {
                "v0_2_outcome": run_workflow(repair_wf, app.engines.get("herb-150m-v0.2"), repair_wf.examples[4]["state"]).outcome.to_dict(),
            },
            "6_turn2_independent_transfer_invoice_matching": {
                "mismatch_v0_1": run_workflow(inv_wf, app.engines.get("herb-150m-v0.1"), inv_wf.examples[0]["state"]).outcome.action,
                "mismatch_v0_2": run_workflow(inv_wf, app.engines.get("herb-150m-v0.2"), inv_wf.examples[0]["state"]).outcome.action,
                "match_v0_2": run_workflow(inv_wf, app.engines.get("herb-150m-v0.2"), inv_wf.examples[1]["state"]).outcome.action,
            },
            "7_honest_remaining_failure_multihop_reswap": {
                "expected": "propose_verification_present",
                "v0_2_actual": run_workflow(repair_wf, app.engines.get("herb-150m-v0.2"), repair_wf.examples[5]["state"]).outcome.action,
            },
            "8_traceable_lineage_ids": {
                "incident": "INC-repair-001",
                "case_families": [f["case_family_id"] for f in app.store.query_lineage("INC-repair-001")["case_families"]],
                "experiments": [e["experiment_id"] for e in app.store.query_lineage("INC-repair-001")["experiments"]],
                "releases": [r["release_id"] for r in app.store.query_lineage("INC-repair-001")["releases"]],
            },
            "9_company_metrics": compute_company_metrics(app.store),
            "10_step_one_benchmark_milestone": {
                "status": get_historical_step_one_status()["status"],
                "candidate": get_historical_step_one_status()["candidate"]["release_id"],
                "score": get_historical_step_one_status()["candidate"]["score"],
                "comparator": get_historical_step_one_status()["comparator"]["name"],
                "comparator_score": get_historical_step_one_status()["comparator"]["score"],
                "gap": get_historical_step_one_status()["candidate"]["gap_to_comparator"],
                "note": "Offline CLI demo exercises pipeline plumbing only; Step One stays OPEN until a frozen Herb-150M beats 42.75 on all 140,178 public Decision Index 0.3 requests.",
            },
        }
        print(json.dumps(summary, indent=2))
        return

    if args.cmd == "serve":
        wf_dir = Path(args.workflows_dir)
        bd_dir = Path(args.box_data_dir)
        _ensure_seeded(wf_dir, bd_dir)
        app = WorkbenchApp(wf_dir, bd_dir)
        server = create_workbench_server(app, host=args.host, port=args.port)
        print(f"TestForge TypeSafe-in-a-Box Workbench running at http://{args.host}:{args.port}")
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            server.shutdown()


if __name__ == "__main__":
    main()
