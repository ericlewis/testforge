"""Unit, CLI, and stealth-hygiene tests for deploy/enterprise_kit/roi_calculator.py."""

from __future__ import annotations

import contextlib
import io
import json
import re
import subprocess
import sys
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
ENTERPRISE_KIT_DIR = REPO_ROOT / "deploy" / "enterprise_kit"
ROI_SCRIPT_PATH = ENTERPRISE_KIT_DIR / "roi_calculator.py"

if str(ENTERPRISE_KIT_DIR) not in sys.path:
    sys.path.insert(0, str(ENTERPRISE_KIT_DIR))

import roi_calculator as rc  # noqa: E402


FORBIDDEN_EXTERNAL_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("embeddinggemma", re.compile(r"embedding[-_]?gemma", re.IGNORECASE)),
    ("eg2", re.compile(r"(?<![a-z0-9_])eg[-_]?2(?![a-z0-9_])", re.IGNORECASE)),
    ("744m", re.compile(r"\b744\s*m\b", re.IGNORECASE)),
    ("hermes", re.compile(r"(?<![a-z0-9_])hermes(?![a-z0-9_])", re.IGNORECASE)),
    ("internal_her_ticket", re.compile(r"\bHER-\d+\b", re.IGNORECASE)),
    ("internal_infra_host", re.compile(r"\b(?:testforge-hub|codex-bolt|bolt-1|banana|blossom|bubbles)\b", re.IGNORECASE)),
    ("internal_watermark", re.compile(r"INTERNAL\s*/\s*DEV-ONLY|DO NOT SHARE EXTERNALLY", re.IGNORECASE)),
)


class EnterpriseRoiCalculatorTests(unittest.TestCase):
    def test_exact_tco_and_break_even_math_sonnet4(self) -> None:
        report = rc.calculate_roi(
            requests_per_day=1_000_000,
            avg_input_tokens=512,
            avg_output_tokens=150,
            frontier_model="claude-sonnet-4",
            avoidance_rate=0.708,
            fleet_profile="full-3-endpoint",
        )
        fb = report["frontier_baseline"]
        hf = report["production_herb_fleet"]
        refs = hf["reference_tiers"]

        # 512 * $3/1M + 150 * $15/1M = $0.001536 + $0.002250 = $0.003786 / req
        self.assertAlmostEqual(fb["cost_per_request_usd"], 0.003786, places=6)
        self.assertAlmostEqual(fb["monthly_usd"], 113_580.0, places=2)
        self.assertAlmostEqual(fb["annual_usd"], 1_362_960.0, places=2)

        # Full 3-endpoint L4 base = 3 * $576/mo = $1,728/mo; residual 29.2% API = $33,165.36
        self.assertEqual(hf["total_l4_gpus"], 3)
        self.assertEqual(hf["gpu_monthly_usd"], 1_728.0)
        self.assertAlmostEqual(hf["escalated_api_monthly_usd"], 33_165.36, places=2)
        self.assertAlmostEqual(hf["hybrid_monthly_usd"], 34_893.36, places=2)
        self.assertAlmostEqual(hf["net_monthly_savings_usd"], 78_686.64, places=2)
        self.assertAlmostEqual(hf["net_annual_savings_usd"], 944_239.68, places=2)
        self.assertAlmostEqual(hf["net_savings_pct"], 69.28, places=2)

        # Break-even: 576 / (30 * 0.708 * 0.003786) = 7162.88 -> 7163; 3x = 21489
        self.assertEqual(refs["single_endpoint_baseline"]["break_even_daily_requests"], 7_163)
        self.assertEqual(hf["break_even_daily_requests"], 21_489)

        # Latency metrics
        self.assertEqual(hf["resolved_hot_path_p95_ms"], 5.54)
        self.assertGreater(hf["hot_path_p95_reduction_pct"], 99.5)
        self.assertAlmostEqual(hf["blended_latency_ms"], 5.54 + 0.292 * 1400.0, places=2)
        self.assertEqual(hf["global_hybrid_p95_ms"], 1400.0)

    def test_custom_pricing_and_high_avoidance_global_p95(self) -> None:
        report = rc.calculate_roi(
            requests_per_day=500_000,
            avg_input_tokens=400,
            avg_output_tokens=100,
            frontier_model="custom",
            frontier_input_per_m=2.0,
            frontier_output_per_m=8.0,
            frontier_p95_ms=1000.0,
            avoidance_rate=0.96,
            fleet_profile="single-endpoint",
            herb_slo_ms=3.75,
        )
        fb = report["frontier_baseline"]
        hf = report["production_herb_fleet"]
        self.assertEqual(fb["provider"], "Custom")
        # 400*2/1e6 + 100*8/1e6 = 0.0016 -> 15M/mo * 0.0016 = $24,000/mo
        self.assertAlmostEqual(fb["monthly_usd"], 24_000.0, places=2)
        self.assertEqual(hf["gpu_monthly_usd"], 576.0)
        self.assertAlmostEqual(hf["escalated_api_monthly_usd"], 960.0, places=2)
        self.assertAlmostEqual(hf["hybrid_monthly_usd"], 1_536.0, places=2)
        self.assertAlmostEqual(hf["net_monthly_savings_usd"], 22_464.0, places=2)
        # Since 96% >= 95%, global p95 itself shifts down to Herb SLO.
        self.assertEqual(hf["global_hybrid_p95_ms"], 3.75)

    def test_replica_autosizing_and_manual_override(self) -> None:
        # 10,000,000 req/day = 115.74 avg QPS, 347.22 peak QPS at 3x;
        # capacity/L4 = (1000 / 5.54) * 0.70 = 126.35 QPS -> ceil(347.22 / 126.35) = 3 replicas/ep.
        auto_rep = rc.calculate_roi(
            requests_per_day=10_000_000,
            fleet_profile="full-3-endpoint",
        )
        self.assertEqual(auto_rep["assumptions"]["replica_sizing_mode"], "auto")
        self.assertEqual(auto_rep["assumptions"]["auto_sized_replicas_per_endpoint"], 3)
        self.assertEqual(auto_rep["production_herb_fleet"]["total_l4_gpus"], 9)
        self.assertEqual(auto_rep["production_herb_fleet"]["gpu_monthly_usd"], 9 * 576.0)

        manual_rep = rc.calculate_roi(
            requests_per_day=10_000_000,
            fleet_profile="full-3-endpoint",
            replicas=5,
        )
        self.assertEqual(manual_rep["assumptions"]["replica_sizing_mode"], "manual")
        self.assertEqual(manual_rep["production_herb_fleet"]["total_l4_gpus"], 15)
        self.assertEqual(manual_rep["production_herb_fleet"]["gpu_monthly_usd"], 15 * 576.0)

    def test_zero_division_and_validation_edge_cases(self) -> None:
        # Zero traffic must not divide by zero.
        zero_traffic = rc.calculate_roi(requests_per_day=0)
        self.assertIsNone(zero_traffic["production_herb_fleet"]["effective_cost_per_1m_requests_usd"])
        self.assertEqual(zero_traffic["production_herb_fleet"]["net_savings_pct"], 0.0)
        self.assertEqual(zero_traffic["production_herb_fleet"]["net_monthly_savings_usd"], -1_728.0)

        # Zero avoidance rate -> break-even undefined (None), renders "N/A".
        zero_avoid = rc.calculate_roi(requests_per_day=100_000, avoidance_rate=0.0)
        self.assertIsNone(zero_avoid["production_herb_fleet"]["break_even_daily_requests"])
        md_zero = rc.render_markdown(zero_avoid)
        self.assertIn("N/A", md_zero)

        # Zero tokens -> break-even undefined (None), no crash.
        zero_toks = rc.calculate_roi(avg_input_tokens=0, avg_output_tokens=0)
        self.assertEqual(zero_toks["frontier_baseline"]["monthly_usd"], 0.0)
        self.assertIsNone(zero_toks["production_herb_fleet"]["break_even_daily_requests"])

        # Validation errors.
        with self.assertRaises(ValueError):
            rc.calculate_roi(requests_per_day=-1)
        with self.assertRaises(ValueError):
            rc.calculate_roi(avoidance_rate=1.01)
        with self.assertRaises(ValueError):
            rc.calculate_roi(replicas=0)
        with self.assertRaises(ValueError):
            rc.calculate_roi(frontier_model="custom")
        with self.assertRaises(ValueError):
            rc.calculate_roi(frontier_model="nonexistent-model")

    def test_sensitivity_band_monotonicity(self) -> None:
        report = rc.calculate_roi(frontier_model="gpt-4o", avoidance_rate=0.708)
        band = report["sensitivity_band"]
        rates = [row["avoidance_rate"] for row in band]
        self.assertEqual(rates, [0.0, 0.60, 0.708, 0.73])
        self.assertEqual(band[0]["net_monthly_savings_usd"], -1_728.0)
        self.assertIsNone(band[0]["break_even_daily_requests"])
        savings = [row["net_monthly_savings_usd"] for row in band]
        self.assertEqual(savings, sorted(savings))
        latencies = [row["blended_latency_ms"] for row in band]
        self.assertEqual(latencies, sorted(latencies, reverse=True))

        downside = report["zero_avoidance_downside_case"]
        self.assertEqual(downside["avoidance_rate"], 0.0)
        self.assertEqual(downside["single_endpoint"]["net_monthly_savings_usd"], -576.0)
        self.assertEqual(downside["full_3_endpoint"]["net_monthly_savings_usd"], -1_728.0)

    def test_illustrative_framing_zero_savings_downside_and_pilot_caveat(self) -> None:
        report = rc.calculate_roi(
            requests_per_day=1_000_000,
            avg_input_tokens=512,
            avg_output_tokens=150,
            frontier_model="claude-sonnet-4",
            avoidance_rate=0.708,
            fleet_profile="full-3-endpoint",
        )
        self.assertEqual(report["scenario_status"], "Illustrative Scenario (not measured savings)")
        caveats = report["methodology_caveats"]
        self.assertEqual(caveats["framing"], "Illustrative Scenario (not measured savings)")
        self.assertEqual(caveats["zero_savings_downside_range_monthly_usd"], [-1728.0, -576.0])
        self.assertIn(
            "only once wrong actions and cost per correctly completed workflow are measured at comparable error/coverage",
            caveats["pilot_linking_gate"].lower(),
        )
        self.assertIn("wrong-action cost", caveats["cost_scope"])
        self.assertIn("non-GPU ops overhead", caveats["cost_scope"])

        md = rc.render_markdown(report)
        for required_snippet in (
            "Illustrative Scenario (not measured savings)",
            "1,000,000 req/day, 512 in / 150 out, 70.8% assumed avoidance",
            "GPU compute only",
            "wrong-action cost",
            "non-GPU ops overhead",
            "Zero-Savings / Negative-Savings Case",
            "-$576.00/mo",
            "-$1,728.00/mo",
            "only once wrong actions and cost per correctly completed workflow are measured at comparable error/coverage",
        ):
            self.assertIn(required_snippet, md)

    def test_strict_stealth_hygiene_default_external_vs_internal_watermark(self) -> None:
        # 1. Source script itself must not contain leaked stealth codenames or ticket strings.
        script_src = ROI_SCRIPT_PATH.read_text(encoding="utf-8")
        for label, pat in FORBIDDEN_EXTERNAL_PATTERNS[:-1]:  # watermark intentionally lives inside --include-internal-roadmap branch
            self.assertIsNone(
                pat.search(script_src),
                f"Forbidden stealth/internal pattern {label!r} found in {ROI_SCRIPT_PATH}",
            )

        # 2. Default external outputs across all presets & formats must pass ALL forbidden rules.
        for model in sorted(rc.FRONTIER_PRESETS):
            report = rc.calculate_roi(frontier_model=model, include_internal_roadmap=False)
            self.assertEqual(report["audience"], "external_customer_safe")
            self.assertNotIn("internal_roadmap", report)
            rendered_json = rc.render_json(report)
            rendered_md = rc.render_markdown(report)
            for fmt_name, text in (("json", rendered_json), ("markdown", rendered_md)):
                for label, pat in FORBIDDEN_EXTERNAL_PATTERNS:
                    self.assertIsNone(
                        pat.search(text),
                        f"External {fmt_name} output for {model} leaked {label!r}",
                    )

        # 3. Internal mode adds explicit watermark and single-L4 -67% GPU COGS projection.
        internal_report = rc.calculate_roi(include_internal_roadmap=True)
        self.assertEqual(internal_report["audience"], "internal_dev_only")
        roadmap = internal_report["internal_roadmap"]
        self.assertEqual(roadmap["watermark"], "INTERNAL / DEV-ONLY — DO NOT SHARE EXTERNALLY")
        self.assertEqual(roadmap["gpu_hourly_usd"], 0.80)
        self.assertEqual(roadmap["gpu_monthly_usd"], 576.0)
        self.assertEqual(roadmap["gpu_cogs_reduction_vs_full_fleet_pct"], 66.7)
        md_internal = rc.render_markdown(internal_report)
        self.assertIn("INTERNAL / DEV-ONLY — DO NOT SHARE EXTERNALLY", md_internal)
        self.assertIn("-67%", md_internal)

    def test_cli_outputs_json_markdown_both_and_error_exit(self) -> None:
        stdout_buf = io.StringIO()
        with contextlib.redirect_stdout(stdout_buf):
            code = rc.main(["--frontier-model", "gpt-4o", "--format", "json"])
        self.assertEqual(code, 0)
        parsed = json.loads(stdout_buf.getvalue())
        self.assertEqual(parsed["frontier_baseline"]["model"], "gpt-4o")
        self.assertNotIn("internal_roadmap", parsed)

        proc = subprocess.run(
            [
                sys.executable,
                str(ROI_SCRIPT_PATH),
                "--requests-per-day",
                "250000",
                "--frontier-model",
                "gpt-4o-mini",
                "--format",
                "both",
            ],
            check=False,
            capture_output=True,
            text=True,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("# Herb System One Enterprise ROI & TCO Analysis", proc.stdout)
        self.assertIn('"schema_version": "herb-enterprise-roi-v1"', proc.stdout)
        self.assertNotIn("INTERNAL / DEV-ONLY", proc.stdout)

        err_proc = subprocess.run(
            [sys.executable, str(ROI_SCRIPT_PATH), "--avoidance-rate", "1.5"],
            check=False,
            capture_output=True,
            text=True,
        )
        self.assertEqual(err_proc.returncode, 2)
        self.assertIn("avoidance_rate must be between 0.0 and 1.0", err_proc.stderr)

        internal_proc = subprocess.run(
            [sys.executable, str(ROI_SCRIPT_PATH), "--include-internal-roadmap", "--format", "json"],
            check=False,
            capture_output=True,
            text=True,
        )
        self.assertEqual(internal_proc.returncode, 0, internal_proc.stderr)
        internal_json = json.loads(internal_proc.stdout)
        self.assertEqual(internal_json["audience"], "internal_dev_only")
        self.assertEqual(
            internal_json["internal_roadmap"]["watermark"],
            "INTERNAL / DEV-ONLY — DO NOT SHARE EXTERNALLY",
        )


if __name__ == "__main__":
    unittest.main()
