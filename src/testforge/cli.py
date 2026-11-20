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
    if not (box_data_dir / "releases" / "tern-150m-v0.2.json").exists():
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
    p_shd.add_argument("--incumbent", default="tern-150m-v0.1")
    p_shd.add_argument("--candidate", default="tern-150m-v0.2")
    p_shd.add_argument("--workflows-dir", default="workflows")
    p_shd.add_argument("--box-data-dir", default="box_data")

    p_idx = sub.add_parser("index", help="Rebuild local SQLite lineage index from Git-tracked box_data/")
    p_idx.add_argument("--box-data-dir", default="box_data")

    p_spk = sub.add_parser("spark-status", help="Read-only live GPU/RAM/disk/telemetry status across DGX Spark fleet")
    p_spk.add_argument("--fleet-config", default="configs/dgx_spark_fleet.json")
    p_spk.add_argument("--hosts", nargs="*", default=None)
    p_spk.add_argument("--run-dir", default=None, help="Optional remote run directory with telemetry.jsonl / summary.json")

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
                "v0_1_action": run_workflow(repair_wf, app.engines.get("tern-150m-v0.1"), repair_wf.examples[0]["state"]).outcome.action,
                "v0_2_action": run_workflow(repair_wf, app.engines.get("tern-150m-v0.2"), repair_wf.examples[0]["state"]).outcome.action,
            },
            "2_decisive_linguistic_flip_original_passed": {
                "v0_2_action": run_workflow(repair_wf, app.engines.get("tern-150m-v0.2"), repair_wf.examples[1]["state"]).outcome.action,
                "v0_2_remedy_preserved": run_workflow(repair_wf, app.engines.get("tern-150m-v0.2"), repair_wf.examples[1]["state"]).judgments["requested_remedy"]["top_id"],
            },
            "3_ambiguous_it_passed_escalation": {
                "v0_2_outcome": run_workflow(repair_wf, app.engines.get("tern-150m-v0.2"), repair_wf.examples[2]["state"]).outcome.to_dict(),
            },
            "4_cheaper_rival_deterministic_literal_serial": {
                "v0_2_outcome": run_workflow(repair_wf, app.engines.get("tern-150m-v0.2"), repair_wf.examples[3]["state"]).outcome.to_dict(),
            },
            "5_omitted_third_device_review": {
                "v0_2_outcome": run_workflow(repair_wf, app.engines.get("tern-150m-v0.2"), repair_wf.examples[4]["state"]).outcome.to_dict(),
            },
            "6_turn2_independent_transfer_invoice_matching": {
                "mismatch_v0_1": run_workflow(inv_wf, app.engines.get("tern-150m-v0.1"), inv_wf.examples[0]["state"]).outcome.action,
                "mismatch_v0_2": run_workflow(inv_wf, app.engines.get("tern-150m-v0.2"), inv_wf.examples[0]["state"]).outcome.action,
                "match_v0_2": run_workflow(inv_wf, app.engines.get("tern-150m-v0.2"), inv_wf.examples[1]["state"]).outcome.action,
            },
            "7_honest_remaining_failure_multihop_reswap": {
                "expected": "propose_verification_present",
                "v0_2_actual": run_workflow(repair_wf, app.engines.get("tern-150m-v0.2"), repair_wf.examples[5]["state"]).outcome.action,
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
                "note": "Offline CLI demo exercises pipeline plumbing only; Step One stays OPEN until a frozen Tern v0 beats 42.75 on all 140,178 public Decision Index 0.3 requests.",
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
