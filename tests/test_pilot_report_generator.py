"""Offline unit, CLI, compliance, and stealth-hygiene tests for pilot_report_generator & SECURITY_AND_COMPLIANCE_FAQ."""

from __future__ import annotations

import json
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
ENTERPRISE_KIT_DIR = REPO_ROOT / "deploy" / "enterprise_kit"
SCRIPT_PATH = ENTERPRISE_KIT_DIR / "pilot_report_generator.py"
FAQ_PATH = ENTERPRISE_KIT_DIR / "SECURITY_AND_COMPLIANCE_FAQ.md"

if str(ENTERPRISE_KIT_DIR) not in sys.path:
    sys.path.insert(0, str(ENTERPRISE_KIT_DIR))

import pilot_report_generator as prg  # noqa: E402


STEALTH_FORBIDDEN_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("embeddinggemma", re.compile(r"embedding[-_]?gemma", re.IGNORECASE)),
    ("eg2", re.compile(r"(?<![a-z0-9_])eg[-_]?2(?![a-z0-9_])", re.IGNORECASE)),
    ("744m", re.compile(r"\b744\s*m\b", re.IGNORECASE)),
    ("hermes", re.compile(r"(?<![a-z0-9_])hermes(?![a-z0-9_])", re.IGNORECASE)),
    ("internal_her_ticket", re.compile(r"\bHER-\d+\b", re.IGNORECASE)),
    (
        "internal_cluster_host",
        re.compile(r"\b(?:testforge-hub|codex-bolt|bolt-1|banana|bliss|blossom|bubbles|breeze|bunny|buttercup)\b", re.IGNORECASE),
    ),
)


def _write_jsonl(path: Path, rows: list[dict]) -> Path:
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    return path


class PilotReportGeneratorTests(unittest.TestCase):
    def test_mock_end_to_end_cli_json_markdown_both_and_strict(self) -> None:
        json_proc = subprocess.run(
            [sys.executable, str(SCRIPT_PATH), "--mock", "--format", "json", "--strict"],
            check=False,
            capture_output=True,
            text=True,
        )
        self.assertEqual(json_proc.returncode, 0, json_proc.stderr)
        report = json.loads(json_proc.stdout)
        self.assertEqual(report["schema_version"], "herb-pilot-readout-v1")
        self.assertEqual(report["audience"], "external_customer_safe")
        self.assertEqual(report["verdict"]["decision"], "GO")
        self.assertTrue(report["verdict"]["compliance_passed"])

        rel = report["reliability_and_latency"]
        self.assertEqual(rel["total_requests"], 50)
        self.assertEqual(rel["http_2xx_rate"], 1.0)
        self.assertTrue(rel["zero_retention_compliant"])
        self.assertLess(rel["latency_p95_ms"], 10.0)

        q = report["quality"]
        self.assertTrue(q["labeled"])
        self.assertAlmostEqual(q["overall_accuracy"], 0.94, places=4)
        self.assertAlmostEqual(q["decisive_accuracy"], 47 / 48, places=4)
        self.assertEqual(q["abstention_count"], 2)
        self.assertAlmostEqual(q["abstention_rate"], 0.04, places=4)
        self.assertEqual(q["confusion_matrix"]["approve"], {"approve": 31, "deny": 1, "<abstain>": 2})
        self.assertEqual(q["confusion_matrix"]["deny"], {"approve": 0, "deny": 16, "<abstain>": 0})
        self.assertEqual(q["disagreement_slices"], {"approve -> <abstain>": 2, "approve -> deny": 1})

        eco = report["economics"]
        self.assertAlmostEqual(eco["observed_avoidance_rate"], 0.72, places=4)
        self.assertGreater(eco["net_monthly_savings_usd"], 80_000.0)

        both_proc = subprocess.run(
            [sys.executable, str(SCRIPT_PATH), "--mock", "--format", "both", "--partner", "Acme FinOps"],
            check=False,
            capture_output=True,
            text=True,
        )
        self.assertEqual(both_proc.returncode, 0, both_proc.stderr)
        self.assertIn("# Executive Shadow-Pilot Readout — Acme FinOps", both_proc.stdout)
        self.assertIn("`approve -> deny`: 1", both_proc.stdout)

    def test_labeled_multiclass_confusion_and_unlabeled_graceful_degradation(self) -> None:
        labeled_rows = [
            {
                "request_id": "r1",
                "endpoint": "herb-380m-rs",
                "latency_ms": 4.2,
                "http_status": 200,
                "no_store_verified": True,
                "routed_to_frontier": False,
                "predicted_label": "low",
                "ground_truth_label": "low",
            },
            {
                "request_id": "r2",
                "endpoint": "herb-380m-rs",
                "latency_ms": 4.8,
                "http_status": 200,
                "no_store_verified": True,
                "routed_to_frontier": False,
                "predicted_label": "med",
                "ground_truth_label": "low",
            },
            {
                "request_id": "r3",
                "endpoint": "herb-380m-rs",
                "latency_ms": 5.1,
                "http_status": 200,
                "no_store_verified": True,
                "routed_to_frontier": False,
                "predicted_label": "high",
                "ground_truth_label": "high",
            },
            {
                "request_id": "r4",
                "endpoint": "herb-150m-rs",
                "latency_ms": 3.1,
                "http_status": 200,
                "no_store_verified": True,
                "routed_to_frontier": True,
                "predicted_label": None,
                "ground_truth_label": "med",
            },
        ]
        rep_labeled = prg.generate_pilot_report(labeled_rows, min_accuracy=0.4)
        q = rep_labeled["quality"]
        self.assertTrue(q["labeled"])
        self.assertIsNone(q["binary_metrics"])  # 3 classes: high, low, med
        self.assertAlmostEqual(q["overall_accuracy"], 0.5, places=4)
        self.assertAlmostEqual(q["decisive_accuracy"], 2 / 3, places=4)
        self.assertEqual(q["per_class_metrics"]["low"]["precision"], 1.0)
        self.assertEqual(q["per_class_metrics"]["low"]["recall"], 0.5)
        self.assertEqual(q["per_class_metrics"]["high"]["precision"], 1.0)
        self.assertEqual(q["per_class_metrics"]["high"]["recall"], 1.0)
        self.assertEqual(q["per_class_metrics"]["med"]["precision"], 0.0)
        self.assertEqual(q["per_class_metrics"]["med"]["recall"], 0.0)
        self.assertAlmostEqual(q["macro_precision"], 2 / 3, places=4)
        self.assertAlmostEqual(q["macro_recall"], 0.5, places=4)

        # Unlabeled variant: omit ground_truth_label entirely -> graceful degradation
        unlabeled_rows = [{k: v for k, v in r.items() if k != "ground_truth_label"} for r in labeled_rows]
        with tempfile.TemporaryDirectory() as tmp:
            jsonl_path = _write_jsonl(Path(tmp) / "unlabeled.jsonl", unlabeled_rows)
            loaded = prg.load_pilot_jsonl(jsonl_path)
        rep_unlabeled = prg.generate_pilot_report(loaded)
        self.assertFalse(rep_unlabeled["quality"]["labeled"])
        self.assertEqual(rep_unlabeled["quality"]["abstention_count"], 1)
        self.assertEqual(rep_unlabeled["verdict"]["decision"], "GO")
        md_unlabeled = prg.render_markdown(rep_unlabeled)
        self.assertIn("No ground_truth_label annotations present", md_unlabeled)
        self.assertNotIn("Actual \\ Predicted", md_unlabeled)

    def test_no_store_verified_false_fails_compliance_and_strict_exit(self) -> None:
        rows = prg.build_mock_pilot_records()
        rows[7]["no_store_verified"] = False

        with tempfile.TemporaryDirectory() as tmp:
            jsonl_path = _write_jsonl(Path(tmp) / "bad_nostore.jsonl", rows)
            strict_proc = subprocess.run(
                [sys.executable, str(SCRIPT_PATH), "--input", str(jsonl_path), "--format", "json", "--strict"],
                check=False,
                capture_output=True,
                text=True,
            )
            self.assertEqual(strict_proc.returncode, 1)
            rep = json.loads(strict_proc.stdout)
            self.assertEqual(rep["verdict"]["decision"], "NO-GO")
            self.assertFalse(rep["verdict"]["compliance_passed"])
            self.assertIn("zero_retention_100pct", rep["verdict"]["failed_gates"])
            self.assertFalse(rep["reliability_and_latency"]["zero_retention_compliant"])
            self.assertEqual(rep["reliability_and_latency"]["no_store_failed_request_ids"], ["pilot-req-0008"])
            self.assertIn("FAIL (no_store gap)", prg.render_markdown(rep))

    def test_zero_record_and_malformed_jsonl_handling(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            empty_file = Path(tmp) / "empty.jsonl"
            empty_file.write_text("\n  \n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "zero records"):
                prg.load_pilot_jsonl(empty_file)

            cli_empty = subprocess.run(
                [sys.executable, str(SCRIPT_PATH), "--input", str(empty_file)],
                check=False,
                capture_output=True,
                text=True,
            )
            self.assertEqual(cli_empty.returncode, 2)
            self.assertIn("zero records", cli_empty.stderr)

            bad_json = Path(tmp) / "malformed.jsonl"
            bad_json.write_text('{"request_id": "ok"}\n{not valid json\n', encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Line 2: malformed JSON"):
                prg.load_pilot_jsonl(bad_json)

            missing_field = _write_jsonl(Path(tmp) / "missing.jsonl", [{"request_id": "x1"}])
            with self.assertRaisesRegex(ValueError, "missing required field"):
                prg.load_pilot_jsonl(missing_field)

            bad_type = _write_jsonl(
                Path(tmp) / "badtype.jsonl",
                [
                    {
                        "request_id": "x2",
                        "endpoint": "herb-150m-rs",
                        "latency_ms": -3.0,
                        "http_status": 200,
                        "no_store_verified": True,
                        "routed_to_frontier": False,
                        "predicted_label": "ok",
                    }
                ],
            )
            with self.assertRaisesRegex(ValueError, "latency_ms"):
                prg.load_pilot_jsonl(bad_type)

    def test_strict_stealth_hygiene_reports_and_security_faq(self) -> None:
        self.assertTrue(FAQ_PATH.is_file())
        faq_text = FAQ_PATH.read_text(encoding="utf-8")
        for required_sec in (
            "Cache-Control: no-store",
            "no_store=True",
            "HF_HUB_OFFLINE=1",
            "HERB_API_KEY",
            "X-Herb-Truncated",
            "Server-Timing",
            "min_replica >= 1",
        ):
            self.assertIn(required_sec, faq_text)
        self.assertNotIn("output_tokens", faq_text)

        mock_report = prg.generate_pilot_report(prg.build_mock_pilot_records())
        texts_to_audit = {
            "pilot_report_generator.py": SCRIPT_PATH.read_text(encoding="utf-8"),
            "SECURITY_AND_COMPLIANCE_FAQ.md": faq_text,
            "mock_report.md": prg.render_markdown(mock_report),
            "mock_report.json": prg.render_json(mock_report),
        }
        for artifact_name, content in texts_to_audit.items():
            for rule_name, pattern in STEALTH_FORBIDDEN_PATTERNS:
                self.assertIsNone(
                    pattern.search(content),
                    f"Forbidden stealth/internal string ({rule_name}) detected in {artifact_name}",
                )


if __name__ == "__main__":
    unittest.main()
