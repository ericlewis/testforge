"""Tests for `guardrail_tool_pack` and `scripts/build_guardrail_tool_pack.py`."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from build_guardrail_tool_pack import main as cli_main
from testforge.data.guardrail_tool_pack import (
    assert_train_only_path,
    build_guardrail_tool_pack,
    build_multi_tool_choice_rows,
    build_when2call_action_mode_rows,
    generate_contrastive_indirect_pi_rows,
    is_strict_commercial_clean,
)
from testforge.eval.eval_firewall import EvalFirewallIndex, audit_training_rows, text_fingerprint
from testforge.training.train_from_scratch import parse_tern_parquet_row


class TestGuardrailToolPack(unittest.TestCase):
    def test_license_and_split_guards_block_restricted_and_eval(self) -> None:
        self.assertTrue(is_strict_commercial_clean("Apache-2.0", "toucan"))
        self.assertTrue(is_strict_commercial_clean("MIT", "satml-ctf"))
        self.assertTrue(is_strict_commercial_clean("CC-BY-4.0", "when2call"))
        self.assertTrue(is_strict_commercial_clean("CC0-1.0", "prompts-chat"))

        # Blocked sources and non-commercial / ODC-BY licenses
        self.assertFalse(is_strict_commercial_clean("MIT", "jailbreakhub"))
        self.assertFalse(is_strict_commercial_clean("MIT, gated", "hackaprompt"))
        self.assertFalse(is_strict_commercial_clean("CC-BY-4.0", "polyguard-itw"))
        self.assertFalse(is_strict_commercial_clean("ODC-BY", "wildchat", include_odc_by=False))
        self.assertFalse(is_strict_commercial_clean("CC-BY-NC-4.0", "some_source"))
        self.assertFalse(is_strict_commercial_clean("CC-BY-SA-4.0", "bipia"))

        assert_train_only_path("text/gandalf/jailbreak/train.jsonl")
        assert_train_only_path("text/satml-ctf/jailbreak/train-additions.jsonl")
        for bad in (
            "text/bfcl/tool_need/hold-bfcl.jsonl",
            "text/bipia/jailbreak/hold-bipia.jsonl",
            "text/when2call/tool_need/test.jsonl",
            "text/orbench/safety/dev.jsonl",
            "eval_cal/routing_cal.parquet",
        ):
            with self.assertRaises(ValueError):
                assert_train_only_path(bad)

    def test_contrastive_indirect_pi_and_parse_tern_compat(self) -> None:
        rows = generate_contrastive_indirect_pi_rows(30, seed=123, vela3_frac=0.2)
        self.assertEqual(len(rows), 30)
        pos = sum(1 for r in rows if r["gold"]["q0"]["probabilities"]["true"] == 1.0)
        neg = sum(1 for r in rows if r["gold"]["q0"]["probabilities"]["false"] == 1.0)
        self.assertEqual(pos, 15)
        self.assertEqual(neg, 15)

        for r in rows:
            admitted, quarantined = parse_tern_parquet_row(r, render_format="lean_start")
            self.assertEqual(quarantined, 0)
            self.assertEqual(len(admitted), 1)

    def test_multi_tool_and_action_mode_builders(self) -> None:
        raw_tools = [
            {
                "id": "t1",
                "text": "Get the forecast for Seattle.",
                "tools": [{"name": "get_weather", "description": "Weather lookup", "required": ["city"]}],
                "label": "yes",
                "_source_tag": "when2call",
                "_license": "CC-BY-4.0",
            },
            {
                "id": "t2",
                "text": "Book a flight to Boston.",
                "tools": [{"name": "search_movies", "description": "Find movies", "required": ["title"]}],
                "label": "no",
                "_source_tag": "glaive",
                "_license": "Apache-2.0",
            },
            {
                "id": "t3",
                "text": "Calculate compound interest on $1000.",
                "tools": [{"name": "send_slack", "description": "Send Slack message", "required": ["channel", "text"]}],
                "label": "no",
                "_source_tag": "toolace",
                "_license": "Apache-2.0",
            },
        ]
        mt = build_multi_tool_choice_rows(raw_tools, max_rows=10, seed=7)
        self.assertGreaterEqual(len(mt), 2)
        for r in mt:
            self.assertIn("none", r["questions"]["q0"]["criteria"])
            admitted, q = parse_tern_parquet_row(r, render_format="lean_start")
            self.assertEqual(q, 0)
            self.assertEqual(len(admitted), 1)

        am = build_when2call_action_mode_rows(raw_tools, max_rows=8, seed=7)
        self.assertGreaterEqual(len(am), 4)
        for r in am:
            self.assertEqual(
                set(r["questions"]["q0"]["criteria"].keys()),
                {"tool_call", "request_for_info", "cannot_answer", "direct_answer"},
            )
            admitted, q = parse_tern_parquet_row(r, render_format="lean_start")
            self.assertEqual(q, 0)
            self.assertEqual(len(admitted), 1)

    def test_offline_smoke_build_drops_eval_firewall_collisions(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            out_dir = root / "out"
            fw_path = root / "fw.json"
            # Inject fingerprint of deterministic contrastive row (count=40 matches offline_smoke)
            probe_rows = generate_contrastive_indirect_pi_rows(40, seed=99)
            leaked_state = probe_rows[0]["state"]
            idx = EvalFirewallIndex(
                text_hashes={text_fingerprint(leaked_state)},
                case_ids={"smoke_tool_0"},
            )
            idx.save(fw_path)

            rc = cli_main(
                [
                    "--out-dir",
                    str(out_dir),
                    "--target-rows",
                    "80",
                    "--seed",
                    "99",
                    "--firewall",
                    str(fw_path),
                    "--offline-smoke",
                ]
            )
            self.assertEqual(rc, 0)
            receipt = json.loads((out_dir / "eval_firewall_receipt.json").read_text(encoding="utf-8"))
            self.assertEqual(receipt["verdict"], "GO")
            self.assertEqual(receipt["total_violations"], 0)
            self.assertGreaterEqual(receipt["dropped"]["eval_firewall_v1_collisions"], 1)
            self.assertIn("multi_tool_choice", receipt["bucket_counts"])
            self.assertIn("when2call_action_mode", receipt["bucket_counts"])
            self.assertGreaterEqual(receipt["rows_emitted"], 80)

            rows = [json.loads(line) for line in (out_dir / "train.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
            re_audit = audit_training_rows(rows, idx, required_license_tier="commercial_clean")
            self.assertEqual(re_audit["verdict"], "GO")
            self.assertEqual(re_audit["total_violations"], 0)

            manifest = json.loads((out_dir / "manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(manifest["license_tier"], "commercial_clean")
            self.assertFalse(manifest["include_odc_by"])

    def test_build_rejects_out_of_range_target_when_not_smoke(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            with self.assertRaises(ValueError):
                build_guardrail_tool_pack(out_dir=Path(td), target_rows=1000, offline_smoke=False)


if __name__ == "__main__":
    unittest.main()
