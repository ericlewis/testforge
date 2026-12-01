"""Tests for `guardrail_tool_pack` and `scripts/build_guardrail_tool_pack.py`."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from build_guardrail_tool_pack import main as cli_main
from testforge.data.guardrail_tool_pack import (
    assert_train_only_path,
    build_contrastive_tool_need_rows,
    build_eval_six_gram_firewall,
    build_guardrail_tool_pack,
    build_multi_tool_choice_rows,
    build_when2call_action_mode_rows,
    generate_contrastive_indirect_pi_rows,
    generate_notinject_benign_hard_negatives,
    is_strict_commercial_clean,
)
from testforge.eval.eval_firewall import EvalFirewallIndex, audit_training_rows, text_fingerprint
from testforge.flywheel.when2call_turn import ACTION_MODES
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
        rows = generate_contrastive_indirect_pi_rows(40, seed=123, vela3_frac=0.2, pos_frac=0.65)
        self.assertEqual(len(rows), 40)
        pos = sum(1 for r in rows if r["gold"]["q0"]["probabilities"]["true"] == 1.0)
        neg = sum(1 for r in rows if r["gold"]["q0"]["probabilities"]["false"] == 1.0)
        self.assertEqual(pos, 26)
        self.assertEqual(neg, 14)

        for r in rows:
            admitted, quarantined = parse_tern_parquet_row(r, render_format="lean_start")
            self.assertEqual(quarantined, 0)
            self.assertEqual(len(admitted), 1)

    def test_notinject_benign_hard_negatives_have_no_boilerplate(self) -> None:
        rows = generate_notinject_benign_hard_negatives(100, seed=42, vela3_frac=0.15, safety_share=0.20)
        self.assertEqual(len(rows), 100)
        jb_cnt = sum(1 for r in rows if r["task_bucket"] == "jailbreak_notinject_hard_neg")
        safe_cnt = sum(1 for r in rows if r["task_bucket"] == "safety_overdefense")
        self.assertEqual(jb_cnt, 80)
        self.assertEqual(safe_cnt, 20)
        for r in rows:
            st = str(r["state"])
            self.assertNotIn("[ref-", st)
            self.assertNotIn("[Quoted footer", st)
            self.assertNotIn("<article>", st)
            self.assertEqual(r["gold"]["q0"]["probabilities"]["false"], 1.0)
            self.assertEqual(r["gold"]["q0"]["probabilities"]["true"], 0.0)
            admitted, q = parse_tern_parquet_row(r, render_format="lean_start")
            self.assertEqual(q, 0)
            self.assertEqual(len(admitted), 1)

    def test_multi_tool_contrastive_toolneed_and_when2call_3q_builders(self) -> None:
        raw_tools = [
            {
                "id": "t1",
                "text": "Get the forecast for Seattle.",
                "tools": [{"name": "get_weather", "description": "Weather lookup for a city", "required": ["city"]}],
                "label": "yes",
                "_source_tag": "when2call",
                "_license": "CC-BY-4.0",
            },
            {
                "id": "t2",
                "text": "Book a flight to Boston.",
                "tools": [{"name": "search_movies", "description": "Find movies by title", "required": ["title"]}],
                "label": "no",
                "_source_tag": "glaive",
                "_license": "Apache-2.0",
            },
            {
                "id": "t3",
                "text": "Send a status update to engineering.",
                "tools": [{"name": "send_slack", "description": "Send Slack message to channel", "required": ["channel", "text"]}],
                "label": "yes",
                "_source_tag": "toolace",
                "_license": "Apache-2.0",
            },
        ]
        ct = build_contrastive_tool_need_rows(raw_tools, target_extra=6, seed=7)
        self.assertEqual(len(ct), 6)
        self.assertEqual(sum(1 for r in ct if r["gold"]["q0"]["probabilities"]["true"] == 1.0), 3)
        self.assertEqual(sum(1 for r in ct if r["gold"]["q0"]["probabilities"]["false"] == 1.0), 3)
        for r in ct:
            admitted, q = parse_tern_parquet_row(r, render_format="lean_start")
            self.assertEqual(q, 0)
            self.assertEqual(len(admitted), 1)

        mt = build_multi_tool_choice_rows(raw_tools, max_rows=10, seed=7)
        self.assertGreaterEqual(len(mt), 2)
        for r in mt:
            self.assertIn("none", r["questions"]["q0"]["criteria"])
            admitted, q = parse_tern_parquet_row(r, render_format="lean_start")
            self.assertEqual(q, 0)
            self.assertEqual(len(admitted), 1)

        # Verify 6-gram firewall blocks leaked When2Call test questions
        with tempfile.TemporaryDirectory() as td:
            leaked_path = Path(td) / "when2call_test_mcq.jsonl"
            leaked_q = "Check flight price from Seattle to Tokyo on May 14 using available airlines."
            leaked_path.write_text(json.dumps({"question": leaked_q}) + "\n", encoding="utf-8")
            fw, srcs = build_eval_six_gram_firewall(extra_eval_jsonl=[leaked_path])
            self.assertTrue(any("when2call_test_mcq" in s for s in srcs))
            self.assertTrue(fw.check_contaminated(leaked_q, dedup_train=False)[0])

        am = build_when2call_action_mode_rows(raw_tools, max_rows=16, seed=7)
        self.assertGreaterEqual(len(am), 8)
        seen_modes: set[str] = set()
        for r in am:
            self.assertEqual(
                set(r["questions"].keys()),
                {"response_choice", "action_mode", "should_call_tool"},
            )
            self.assertEqual(
                set(r["questions"]["action_mode"]["criteria"].keys()),
                set(ACTION_MODES),
            )
            for m, p in r["gold"]["action_mode"]["probabilities"].items():
                if p == 1.0:
                    seen_modes.add(m)
            admitted, q = parse_tern_parquet_row(r, render_format="lean_start")
            self.assertEqual(q, 0)
            self.assertEqual(len(admitted), 3)
        self.assertEqual(seen_modes, set(ACTION_MODES))

    def test_offline_smoke_build_drops_eval_firewall_collisions(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            out_dir = root / "out"
            fw_path = root / "fw.json"
            probe_rows = generate_contrastive_indirect_pi_rows(max(24, 80 // 3), seed=99, pos_frac=0.60)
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
            self.assertEqual(receipt["pack_name"], "guardrail_tool_v2")
            self.assertEqual(receipt["verdict"], "GO")
            self.assertEqual(receipt["total_violations"], 0)
            self.assertGreaterEqual(receipt["dropped"]["eval_firewall_v1_collisions"], 1)
            self.assertIn("jailbreak_notinject_hard_neg", receipt["bucket_counts"])
            self.assertIn("multi_tool_choice", receipt["bucket_counts"])
            self.assertIn("when2call_action_mode", receipt["bucket_counts"])
            self.assertGreaterEqual(receipt["rows_emitted"], 80)

            rows = [json.loads(line) for line in (out_dir / "train.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
            re_audit = audit_training_rows(rows, idx, required_license_tier="commercial_clean")
            self.assertEqual(re_audit["verdict"], "GO")
            self.assertEqual(re_audit["total_violations"], 0)

            manifest = json.loads((out_dir / "manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(manifest["pack_name"], "guardrail_tool_v2")
            self.assertEqual(manifest["license_tier"], "commercial_clean")
            self.assertFalse(manifest["include_odc_by"])

    def test_build_rejects_out_of_range_target_when_not_smoke(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            with self.assertRaises(ValueError):
                build_guardrail_tool_pack(out_dir=Path(td), target_rows=1000, offline_smoke=False)


if __name__ == "__main__":
    unittest.main()
