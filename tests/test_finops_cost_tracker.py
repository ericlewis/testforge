"""Unit and contract tests for `scripts/finops_cost_tracker.py`."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import scripts.finops_cost_tracker as finops  # noqa: E402
from scripts.finops_cost_tracker import (  # noqa: E402
    GIB_BYTES,
    StorageObject,
    attribute_bucket_storage,
    build_finops_report,
    collect_bucket_storage,
    collect_provider_rates,
    evaluate_campaigns,
    extract_receipt_metrics,
    main as finops_main,
    parse_bucket_objects_from_file,
    render_markdown,
)


class FinOpsProviderRatesTests(unittest.TestCase):
    def test_separates_observed_zero_vast_and_live_hf_from_quoted_steady_state(self) -> None:
        rates = collect_provider_rates(
            vast_fn=lambda: [
                # External prod run must be ignored cleanly.
                {
                    "id": "kfih4amf4z50hf",
                    "label": "external-prod-h100",
                    "actual_status": "running",
                    "gpu_name": "H100",
                    "num_gpus": 8,
                    "dph_total": 99.99,
                }
            ],
            hf_endpoints_fn=lambda: [
                {"name": "herb-150m-rs", "status": "running", "model": "ericlewis/herb-150m", "instance_type": "nvidia-l4", "min_replica": 1, "max_replica": 5, "ready_replica": 1},
                {"name": "herb-omni", "status": "paused", "model": "ericlewis/herb-omni-fp8", "instance_type": "nvidia-l4", "min_replica": 1, "max_replica": 5, "ready_replica": 0},
                {"name": "herb-380m-rs", "status": "running", "model": "ericlewis/herb-380m", "instance_type": "nvidia-l4", "min_replica": 1, "max_replica": 5, "ready_replica": 1},
                {"name": "herb-omni-v3-rs", "status": "running", "model": "ericlewis/herb-omni-v3", "instance_type": "nvidia-l4", "min_replica": 1, "max_replica": 5, "ready_replica": 1},
            ],
            ops_claims_fn=lambda: [
                {"node": "bolt-1", "owner": "teammate", "note": "secret"},
                {"node": "buttercup", "owner": "model-science", "note": "diag " + "hf_" + "TestFakePlaceholderToken12"},
            ],
        )

        obs = rates["observed"]
        quoted = rates["quoted_steady_state"]
        self.assertEqual(obs["status"], "observed")
        self.assertEqual(obs["providers"]["vast"]["observed_dph"], 0.0)
        self.assertEqual(obs["providers"]["vast"]["active_instances"], 0)
        self.assertEqual(obs["providers"]["vast"]["rate_kind"], "observed_provider_api")

        self.assertEqual(obs["providers"]["hf_endpoints"]["observed_dph"], 2.40)
        self.assertEqual(obs["providers"]["hf_endpoints"]["running_count"], 3)
        self.assertEqual(obs["providers"]["hf_endpoints"]["paused_count"], 1)
        self.assertEqual(obs["providers"]["hf_endpoints"]["rate_kind"], "observed_replicas_catalog_dph")

        self.assertEqual(obs["providers"]["dgx_sparks"]["observed_dph"], 0.0)
        spark_nodes = [c["node"] for c in obs["providers"]["dgx_sparks"]["claims"]]
        self.assertEqual(spark_nodes, ["buttercup"])
        self.assertNotIn("TestFakePlaceholderToken12", obs["providers"]["dgx_sparks"]["claims"][0]["note"])

        self.assertEqual(obs["providers"]["gcp_hub"]["status"], "not_directly_polled")
        self.assertIsNone(obs["providers"]["gcp_hub"]["observed_dph"])
        self.assertEqual(obs["providers"]["gcp_hub"]["quoted_reference_dph"], 0.07)

        self.assertEqual(obs["direct_observed_compute"]["dph_usd"], 2.40)
        self.assertTrue(obs["effective_run_rate"]["includes_quoted_gcp_hub"])
        self.assertEqual(obs["effective_run_rate"]["dph_usd"], 2.47)
        self.assertEqual(obs["effective_run_rate"]["daily_usd"], 59.28)
        self.assertEqual(obs["effective_run_rate"]["monthly_30d_usd"], 1778.40)

        self.assertEqual(quoted["dph_usd"], 2.47)
        self.assertEqual(quoted["daily_usd"], 59.28)
        self.assertEqual(quoted["monthly_30d_usd"], 1778.40)
        self.assertEqual(rates["comparison"]["delta_effective_minus_quoted_dph"], 0.0)

    def test_burst_vast_cluster_legacy_hint_and_rate_limit_fallback(self) -> None:
        burst_rates = collect_provider_rates(
            vast_fn=lambda: [
                {"id": "99887766", "label": "pretrain-380m", "actual_status": "running", "gpu_name": "RTX PRO 6000 S", "num_gpus": 8, "dph_total": 12.80},
            ],
            hf_endpoints_fn=lambda: [
                {"name": "herb-omni", "status": "running", "instance_type": "nvidia-l4", "min_replica": 1, "ready_replica": 1},
                {"name": "herb-omni-v3-rs", "status": "running", "instance_type": "nvidia-l4", "min_replica": 1, "ready_replica": 1},
                {"name": "herb-150m-rs", "status": "running", "instance_type": "nvidia-l4", "min_replica": 1, "ready_replica": 1},
                {"name": "herb-380m-rs", "status": "running", "instance_type": "nvidia-l4", "min_replica": 1, "ready_replica": 1},
            ],
            ops_claims_fn=lambda: [],
        )
        self.assertEqual(burst_rates["observed"]["direct_observed_compute"]["dph_usd"], 16.00)
        self.assertEqual(burst_rates["observed"]["effective_run_rate"]["dph_usd"], 16.07)
        self.assertEqual(burst_rates["comparison"]["delta_effective_minus_quoted_dph"], 13.60)
        self.assertEqual(len(burst_rates["observed"]["optimization_hints"]), 1)
        self.assertEqual(burst_rates["observed"]["optimization_hints"][0]["savings_dph"], 0.80)

        # Simulate HF 429 rate limit: must report partial/rate_limited instead of $0.00!
        def _raise_429() -> list[dict[str, object]]:
            raise RuntimeError("429 Too Many Requests: Rate limited")

        err_rates = collect_provider_rates(
            vast_fn=lambda: [],
            hf_endpoints_fn=_raise_429,
            ops_claims_fn=lambda: [],
        )
        self.assertEqual(err_rates["observed"]["status"], "partial")
        self.assertEqual(err_rates["observed"]["providers"]["hf_endpoints"]["status"], "rate_limited")
        self.assertIsNone(err_rates["observed"]["providers"]["hf_endpoints"]["observed_dph"])
        self.assertIsNone(err_rates["observed"]["direct_observed_compute"]["dph_usd"])
        self.assertEqual(err_rates["quoted_steady_state"]["dph_usd"], 2.47)

    def test_stalled_ops_claims_fuse_mount_does_not_block_provider_rates(self) -> None:
        import time

        def _slow_ops_fuse() -> list[dict[str, object]]:
            time.sleep(2.0)
            return []

        rates = collect_provider_rates(
            vast_fn=lambda: [],
            hf_endpoints_fn=lambda: [],
            ops_claims_fn=_slow_ops_fuse,
            ops_timeout_s=0.1,
        )
        sparks = rates["observed"]["providers"]["dgx_sparks"]
        self.assertEqual(sparks["status"], "observed_rate_only")
        self.assertEqual(sparks["observed_dph"], 0.0)
        self.assertIn("timeout", sparks["claims_error"])


class FinOpsReceiptAndUnitEconomicsTests(unittest.TestCase):
    def test_extract_receipt_metrics_across_real_bucket_schemas(self) -> None:
        span_metrics = extract_receipt_metrics(
            {
                "overall": {"exact_span": {"f1": 0.91228}},
                "gates": {
                    "verdict": "GO",
                    "checks": [
                        {"gate": "g1", "passed": True},
                        {"gate": "g2", "passed": True},
                        {"gate": "g3", "passed": False},
                    ],
                },
            },
            metric_path="overall.exact_span.f1",
            baseline_score=0.70,
            metric_unit="fraction",
        )
        self.assertEqual(span_metrics["cert_gates_passed"], 2)
        self.assertEqual(span_metrics["cert_gates_total"], 3)
        self.assertAlmostEqual(span_metrics["capability_delta_pp"], 21.228, places=3)

        di_summary = extract_receipt_metrics(
            {
                "di03_o1_winner": {
                    "balanced_skill": 47.92,
                    "elapsed_s": 260.4,
                    "counts": {"ok": 140603},
                }
            },
            metric_path="di03_o1_winner.balanced_skill",
            baseline_score=42.94,
            metric_unit="pp",
        )
        self.assertEqual(di_summary["cert_gates_passed"], 1)
        self.assertEqual(di_summary["elapsed_s"], 260.4)
        self.assertAlmostEqual(di_summary["capability_delta_pp"], 4.98, places=2)

        pilot_metrics = extract_receipt_metrics(
            {
                "sealed_160": {
                    "elapsed_s": 17.23,
                    "gates": {"behavior_gate_passed": True},
                    "behavior_receipt": {"paired_vs_comparator": {"delta": 0.125}},
                }
            }
        )
        self.assertEqual(pilot_metrics["cert_gates_passed"], 1)
        self.assertAlmostEqual(pilot_metrics["capability_delta_pp"], 12.5, places=3)
        self.assertEqual(pilot_metrics["elapsed_s"], 17.23)

        box_metrics = extract_receipt_metrics(
            {
                "arms": {
                    "arm_r1": {
                        "elapsed_s": 40.3,
                        "sealed_box_150": {"acc50": 0.70},
                    }
                }
            },
            arm_key="arm_r1",
            baseline_score=0.0083,
            metric_unit="fraction",
        )
        self.assertEqual(box_metrics["cert_gates_passed"], 1)
        self.assertAlmostEqual(box_metrics["capability_delta_pp"], 69.17, places=2)

    def test_cost_per_cert_gate_and_pp_separates_settled_estimated_spark_and_partial(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            bdir = Path(tmp)
            receipt_dir = bdir / "eval_harness"
            receipt_dir.mkdir(parents=True)
            (receipt_dir / "span_grade.json").write_text(
                json.dumps(
                    {
                        "overall": {"exact_span": {"f1": 0.90}},
                        "gates": {
                            "verdict": "GO",
                            "checks": [{"gate": f"g{i}", "passed": True} for i in range(6)],
                        },
                    }
                ),
                encoding="utf-8",
            )
            (receipt_dir / "di03_winner.json").write_text(
                json.dumps(
                    {
                        "balanced_skill": 48.0,
                        "completed": 140603,
                        "complete": True,
                        "elapsed_s": 3600.0,
                    }
                ),
                encoding="utf-8",
            )

            campaigns = [
                # 1. Settled Vast invoice
                {
                    "campaign_id": "settled_span_campaign",
                    "label": "Settled Cloud Run",
                    "bucket_prefixes": ["eval_harness/span_grade.json"],
                    "receipts": [
                        {
                            "path": "eval_harness/span_grade.json",
                            "baseline_score": 0.70,
                            "metric_unit": "fraction",
                        }
                    ],
                    "runs": [
                        {
                            "run_id": "vast_settled_1",
                            "provider": "vast",
                            "settled_cost_usd": 120.0,
                            "invoice_ref": "inv-2026-12-001",
                            "duration_hours": 10.0,
                            "num_gpus": 8,
                        }
                    ],
                },
                # 2. Estimated hourly_rate * receipt elapsed_s
                {
                    "campaign_id": "estimated_di_eval",
                    "label": "Estimated Cloud Eval",
                    "bucket_prefixes": ["eval_harness/di03_winner.json"],
                    "receipts": [
                        {
                            "path": "eval_harness/di03_winner.json",
                            "baseline_score": 43.0,
                            "metric_unit": "pp",
                        }
                    ],
                    "runs": [
                        {
                            "run_id": "vast_est_1",
                            "provider": "vast",
                            "hourly_rate_usd": 12.80,
                            "num_gpus": 8,
                            # duration omitted -> falls back to receipt elapsed_s = 3600s = 1.0h!
                        }
                    ],
                },
                # 3. $0/hr DGX Spark campaign
                {
                    "campaign_id": "spark_free_track1a",
                    "label": "Spark Track 1A",
                    "receipts": [
                        {
                            "data": {"balanced_skill": 48.15, "completed": 140603, "complete": True, "elapsed_s": 2199.0},
                            "baseline_score": 47.92,
                            "metric_unit": "pp",
                        }
                    ],
                    "runs": [
                        {"run_id": "spark_1", "provider": "spark", "hardware": "4x GB10 Spark", "num_gpus": 4}
                    ],
                },
                # 4. Mixed settled + estimated with NEGATIVE delta_pp (must yield cost_per_pp_usd=None)
                {
                    "campaign_id": "mixed_regression",
                    "label": "Mixed Regression Run",
                    "receipts": [
                        {
                            "data": {"balanced_skill": 42.80, "completed": 140178, "complete": True},
                            "baseline_score": 42.94,
                            "metric_unit": "pp",
                        }
                    ],
                    "runs": [
                        {"run_id": "r1", "provider": "vast", "settled_cost_usd": 50.0},
                        {"run_id": "r2", "provider": "vast", "estimated_cost_usd": 25.0},
                    ],
                },
                # 5. Partially unattributed (1 settled run + 1 unattributed training run)
                {
                    "campaign_id": "partial_unknown",
                    "label": "Partial Unknown Cost",
                    "cert_gates_passed": 2,
                    "cert_gates_total": 2,
                    "capability_delta_pp": 10.0,
                    "runs": [
                        {"run_id": "eval_settled", "provider": "vast", "settled_cost_usd": 40.0},
                        {"run_id": "train_missing_invoice", "provider": "vast"},
                    ],
                },
            ]

            res = evaluate_campaigns(campaigns, bucket_dir=bdir)
            by_id = {c["campaign_id"]: c for c in res["campaigns"]}

            c1 = by_id["settled_span_campaign"]
            self.assertEqual(c1["cost_basis"], "settled_invoice")
            self.assertEqual(c1["settled_cost_usd"], 120.0)
            self.assertEqual(c1["estimated_cost_usd"], 0.0)
            self.assertEqual(c1["cost_per_cert_gate_usd"], 20.0)  # 120 / 6
            self.assertEqual(c1["cost_per_pp_usd"], 6.0)  # 120 / 20.0pp
            self.assertEqual(c1["settled_only_cost_per_cert_gate_usd"], 20.0)

            c2 = by_id["estimated_di_eval"]
            self.assertEqual(c2["cost_basis"], "estimated_only")
            self.assertEqual(c2["settled_cost_usd"], 0.0)
            self.assertEqual(c2["estimated_cost_usd"], 12.80)
            self.assertEqual(c2["cost_per_cert_gate_usd"], 12.80)
            self.assertAlmostEqual(c2["cost_per_pp_usd"], 2.56, places=2)  # 12.80 / 5.0pp
            self.assertIsNone(c2["settled_only_cost_per_cert_gate_usd"])

            c3 = by_id["spark_free_track1a"]
            self.assertEqual(c3["cost_basis"], "zero_marginal_spark")
            self.assertEqual(c3["total_cost_usd"], 0.0)
            self.assertEqual(c3["cost_per_cert_gate_usd"], 0.0)
            self.assertEqual(c3["cost_per_pp_usd"], 0.0)

            c4 = by_id["mixed_regression"]
            self.assertEqual(c4["cost_basis"], "mixed_settled_and_estimated")
            self.assertEqual(c4["total_cost_usd"], 75.0)
            self.assertEqual(c4["cost_per_cert_gate_usd"], 75.0)
            self.assertIsNone(c4["cost_per_pp_usd"])  # never divide by negative delta_pp!

            c5 = by_id["partial_unknown"]
            self.assertEqual(c5["cost_basis"], "partially_unattributed")
            self.assertIsNone(c5["cost_per_cert_gate_usd"])
            self.assertIsNone(c5["cost_per_pp_usd"])

            summary = res["summary"]
            # Blended sums strictly complete-attribution campaigns (c1+c2+c3+c4):
            # settled: 120 + 0 + 0 + 50 = 170; estimated: 0 + 12.8 + 0 + 25 = 37.8; total = 207.8
            self.assertEqual(summary["settled_cost_usd"], 170.0)
            self.assertEqual(summary["settled_only_complete_cost_usd"], 120.0)
            self.assertEqual(summary["estimated_cost_usd"], 37.8)
            self.assertEqual(summary["total_accounted_cost_usd"], 207.8)
            self.assertEqual(summary["spark_zero_marginal_campaigns"], 1)
            self.assertEqual(summary["unattributed_campaigns"], 1)
            # Gates passed (c1..c4): 6 + 1 + 1 + 1 = 9
            self.assertEqual(summary["total_cert_gates_passed"], 9)
            self.assertAlmostEqual(summary["blended_cost_per_cert_gate_usd"], round(207.8 / 9.0, 4), places=4)
            # Strict settled-only complete campaigns (c1 + c3): $120 / (6+1 gates) and $120 / (20 + 0.23pp)
            self.assertAlmostEqual(summary["settled_only_cost_per_cert_gate_usd"], round(120.0 / 7.0, 4), places=4)
            self.assertAlmostEqual(summary["settled_only_cost_per_pp_usd"], round(120.0 / 20.23, 4), places=4)


class FinOpsBucketStorageTests(unittest.TestCase):
    def test_gib_attribution_reconciles_and_longest_prefix_wins(self) -> None:
        objs = [
            StorageObject("research/herb_380m_v3_campaign/model.safetensors", 2 * GIB_BYTES),
            StorageObject("research/herb_380m_v3_campaign/founder_422_summary.json", 512 * 1024**2),
            StorageObject("research/v115_pilot_20261201/ckpt.safetensors", 1 * GIB_BYTES),
            StorageObject("pretrain_shards/fineweb_000.parquet", 4 * GIB_BYTES),
            StorageObject("ops/_internal_scratch.tmp", 999_999),  # skipped
            StorageObject(".git/objects/abc", 999_999),  # skipped
        ]
        campaigns = [
            {
                "campaign_id": "herb_380m_v3_campaign",
                "label": "Herb-380M v3",
                "bucket_prefixes": ["research/herb_380m_v3_campaign/"],
            },
            {
                "campaign_id": "research_catchall",
                "label": "Other Research",
                "bucket_prefixes": ["research/"],
            },
        ]
        stor = attribute_bucket_storage(
            objs,
            campaigns_spec=campaigns,
            storage_rate_per_gib_month_usd=0.02,
        )
        self.assertEqual(stor["total_objects"], 4)
        self.assertAlmostEqual(stor["total_gib"], 7.5, places=4)
        self.assertAlmostEqual(stor["unattributed_gib"], 4.0, places=4)
        self.assertAlmostEqual(stor["estimated_monthly_storage_usd"], 0.15, places=4)

        by_c = {c["campaign_id"]: c for c in stor["by_campaign"]}
        self.assertAlmostEqual(by_c["herb_380m_v3_campaign"]["retained_gib"], 2.5, places=4)
        self.assertAlmostEqual(by_c["research_catchall"]["retained_gib"], 1.0, places=4)
        self.assertEqual(
            stor["total_bytes"],
            sum(c["total_bytes"] for c in stor["by_campaign"]) + stor["unattributed_bytes"],
        )

    def test_parse_hf_list_text_json_and_429_rate_limit_fast_abort(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            p_txt = Path(tmp) / "bucket_list.txt"
            p_txt.write_text(
                "1073741824  2026-12-01  12:00:00  research/span_lora_v1/adapter.safetensors\n"
                "536870912   2026-12-01  12:00:00  stage1/v19.parquet\n",
                encoding="utf-8",
            )
            parsed_txt = parse_bucket_objects_from_file(p_txt)
            self.assertEqual(len(parsed_txt), 2)
            self.assertEqual(parsed_txt[0].path, "research/span_lora_v1/adapter.safetensors")
            self.assertEqual(parsed_txt[0].size_bytes, GIB_BYTES)

            p_json = Path(tmp) / "MANIFEST.json"
            p_json.write_text(
                json.dumps({"files": [{"path": "eval_cal/val.parquet", "bytes": 1024}]}),
                encoding="utf-8",
            )
            parsed_json = parse_bucket_objects_from_file(p_json)
            self.assertEqual(len(parsed_json), 1)
            self.assertEqual(parsed_json[0].size_bytes, 1024)

        fake_429 = subprocess.CompletedProcess(
            args=["hf"],
            returncode=1,
            stdout="",
            stderr="HTTP Error 429 thrown... Rate limited. Waiting 186.0s",
        )
        with mock.patch("scripts.finops_cost_tracker.subprocess.run", return_value=fake_429):
            st = collect_bucket_storage(storage_source="hf-cli")
        self.assertEqual(st["status"], "rate_limited")
        self.assertEqual(st["total_objects"], 0)


class FinOpsCliEndToEndTests(unittest.TestCase):
    def test_cli_end_to_end_json_markdown_and_fuse_walk(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            bucket = root / "bucket"
            cdir = bucket / "research" / "v115_pilot_20261201"
            cdir.mkdir(parents=True)
            receipt_file = cdir / "merge_c_dsbm6_w75_cal_receipt.json"
            receipt_file.write_text(
                json.dumps(
                    {
                        "sealed_160": {
                            "elapsed_s": 18.0,
                            "gates": {"behavior_gate_passed": True},
                            "behavior_receipt": {"paired_vs_comparator": {"delta": 0.125}},
                        }
                    }
                ),
                encoding="utf-8",
            )
            # 1 MiB dummy blob inside campaign dir
            (cdir / "model_blob.bin").write_bytes(b"x" * (1024 * 1024))

            ledger_path = root / "ledger.json"
            ledger_path.write_text(
                json.dumps(
                    {
                        "campaigns": [
                            {
                                "campaign_id": "v115_pilot_20261201",
                                "label": "Herb-150M v1.1.5 Pilot",
                                "bucket_prefixes": ["research/v115_pilot_20261201/"],
                                "receipts": [{"path": "research/v115_pilot_20261201/merge_c_dsbm6_w75_cal_receipt.json"}],
                                "runs": [
                                    {"run_id": "pilot_vast", "provider": "vast", "hourly_rate_usd": 12.80, "duration_hours": 0.5}
                                ],
                            }
                        ]
                    }
                ),
                encoding="utf-8",
            )

            json_out = root / "out" / "finops.json"
            md_out = root / "out" / "finops.md"
            rc = finops_main(
                [
                    "--ledger",
                    str(ledger_path),
                    "--bucket-dir",
                    str(bucket),
                    "--storage-source",
                    "fuse",
                    "--no-live",
                    "--format",
                    "markdown",
                    "--json-out",
                    str(json_out),
                    "--md-out",
                    str(md_out),
                ]
            )
            self.assertEqual(rc, 0)
            self.assertTrue(json_out.is_file())
            self.assertTrue(md_out.is_file())

            report = json.loads(json_out.read_text(encoding="utf-8"))
            self.assertEqual(report["schema_version"], "finops_ledger_v1")
            self.assertEqual(report["provider_rates"]["quoted_steady_state"]["dph_usd"], 2.47)
            self.assertEqual(report["provider_rates"]["quoted_steady_state"]["daily_usd"], 59.28)
            self.assertEqual(report["provider_rates"]["quoted_steady_state"]["monthly_30d_usd"], 1778.40)

            camp = report["campaign_efficiency"]["campaigns"][0]
            self.assertEqual(camp["cost_basis"], "estimated_only")
            self.assertEqual(camp["estimated_cost_usd"], 6.40)
            self.assertEqual(camp["cost_per_cert_gate_usd"], 6.40)
            self.assertAlmostEqual(camp["cost_per_pp_usd"], round(6.40 / 12.5, 4), places=4)
            self.assertGreater(camp["retained_gib"], 0.0)

            md_text = md_out.read_text(encoding="utf-8")
            self.assertIn("$2.47", md_text)
            self.assertIn("$59.28", md_text)
            self.assertIn("$1,778.40", md_text)
            self.assertIn("$/cert-gate", md_text)
            self.assertIn("$/pp", md_text)
            self.assertIn("GiB", md_text)
            self.assertIn("ESTIMATED", md_text)

    def test_build_finops_report_never_leaks_inline_secrets_and_renders_clean_markdown(self) -> None:
        fake_lin = "lin_" + "api_" + "DummyFixtureToken1234567890"
        fake_vast = "VAST_API_KEY=" + "dummy_secret_value_xyz"

        def _failing_vast() -> list[dict[str, object]]:
            raise RuntimeError(f"CLI error while using {fake_vast} and {fake_lin}")

        report = build_finops_report(
            ledger_spec=[],
            storage_source="none",
            vast_fn=_failing_vast,
            hf_endpoints_fn=lambda: [],
            ops_claims_fn=lambda: [
                {"node": "bunny", "owner": "ops", "note": f"{fake_vast} {fake_lin}"}
            ],
        )
        serialized = json.dumps(report)
        md = render_markdown(report)
        self.assertNotIn("dummy_secret_value_xyz", serialized)
        self.assertNotIn("DummyFixtureToken1234567890", serialized)
        self.assertNotIn("dummy_secret_value_xyz", md)
        self.assertNotIn("DummyFixtureToken1234567890", md)
        self.assertIn("[REDACTED]", md)

        report_zero = build_finops_report(
            ledger_spec=[],
            storage_source="none",
            vast_fn=lambda: [],
            hf_endpoints_fn=lambda: [],
            ops_claims_fn=lambda: [],
        )
        self.assertIn("-$2.40/hr", render_markdown(report_zero))


if __name__ == "__main__":
    unittest.main()
