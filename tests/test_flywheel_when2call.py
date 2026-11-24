"""Unit tests for Flywheel Turn 1 (When2Call builder, dual Decision teachers, firewall & parquet round-trip)."""

from __future__ import annotations

import asyncio
import json
import tempfile
import unittest
from pathlib import Path

try:
    import pyarrow as _pa  # noqa: F401

    _HAS_PYARROW = True
except ImportError:
    _HAS_PYARROW = False

from testforge.core.types import DecisionQuestion, OptionSpec
from testforge.distill.decision_teachers import (
    MultiDecisionTeacherPool,
    OpenAIDecisionsTeacher,
    TypeSafeJevTeacher,
)
from testforge.flywheel.turn_runner import (
    diagnose_decision_index_deficits,
    register_step_one_baselines_and_turn1,
)
from testforge.flywheel.when2call_turn import (
    build_when2call_candidates,
    build_when2call_firewall,
    generate_when2call_counterfactual_families,
    score_candidates_with_teachers_async,
    strip_toolcall_wrapper,
    write_turn_parquet_pack,
)
from testforge.training.train_from_scratch import (
    load_tern_parquet_examples,
    parse_tern_parquet_row,
)


def _sample_questions() -> list[DecisionQuestion]:
    return [
        DecisionQuestion(
            qid="response_choice",
            kind="choice",
            prompt="Which response is best?",
            options=[
                OptionSpec("A", "A", "Execute book_flight"),
                OptionSpec("B", "B", "Ask for destination"),
                OptionSpec("C", "C", "Cannot fulfill"),
                OptionSpec("D", "D", "Direct answer"),
            ],
            target_probs=[],
        ),
        DecisionQuestion(
            qid="should_call_tool",
            kind="noul",
            prompt="Call tool now?",
            options=[OptionSpec("no", "no", "No"), OptionSpec("yes", "yes", "Yes")],
            target_probs=[],
        ),
        DecisionQuestion(
            qid="confidence_band",
            kind="score",
            prompt="How clear is the intent?",
            options=[
                OptionSpec("0", "Low", "Unclear"),
                OptionSpec("1", "Med", "Partially clear"),
                OptionSpec("2", "High", "Fully specified"),
            ],
            target_probs=[],
        ),
    ]


class DecisionTeachersTests(unittest.TestCase):
    def test_openai_teacher_payload_and_parse(self) -> None:
        captured: list[dict] = []

        def fake_post(url, headers, payload, timeout):
            captured.append({"url": url, "headers": dict(headers), "payload": payload})
            return (
                200,
                {
                    "model": "gpt-6-luna",
                    "answers": [
                        {
                            "type": "choice",
                            "name": "response_choice",
                            "choice": "B",
                            "probabilities": [
                                {"value": "A", "probability": 0.1},
                                {"value": "B", "probability": 0.75},
                                {"value": "C", "probability": 0.1},
                                {"value": "D", "probability": 0.05},
                            ],
                        },
                        {"type": "predicate", "name": "should_call_tool", "probability": 0.12},
                        {
                            "type": "score",
                            "name": "confidence_band",
                            "score": 1.6,
                            "probabilities": [
                                {"value": 0, "label": "Low", "probability": 0.1},
                                {"value": 1, "label": "Med", "probability": 0.2},
                                {"value": 2, "label": "High", "probability": 0.7},
                            ],
                        },
                    ],
                    "usage": {"input_tokens": 500, "output_tokens": 0},
                },
            )

        teacher = OpenAIDecisionsTeacher(api_key="test-key", http_post_fn=fake_post)
        res = teacher.score_sync({"question": "Book SFO flight"}, _sample_questions())
        self.assertEqual(captured[0]["url"], "https://api.openai.com/v1/decisions")
        self.assertEqual(captured[0]["payload"]["input"][0]["content"][0]["type"], "input_json")
        self.assertTrue(all(res.score_complete.values()))
        self.assertAlmostEqual(sum(res.answers["response_choice"]), 1.0, places=6)
        self.assertAlmostEqual(res.answers["response_choice"][1], 0.75, places=6)
        self.assertAlmostEqual(res.answers["should_call_tool"][0], 0.88, places=6)
        self.assertAlmostEqual(res.answers["should_call_tool"][1], 0.12, places=6)
        self.assertAlmostEqual(res.answers["confidence_band"][2], 0.70, places=6)

    def test_refusal_and_zero_mass_quarantined_never_uniform(self) -> None:
        def fake_openai_refusal(url, headers, payload, timeout):
            return (
                200,
                {
                    "model": "gpt-6-luna",
                    "answers": [
                        {"type": "refusal", "name": "response_choice"},
                        {"type": "predicate", "name": "should_call_tool", "probability": 0.5},
                        {"type": "score", "name": "confidence_band", "probabilities": []},
                    ],
                    "usage": {"input_tokens": 100},
                },
            )

        def fake_typesafe_zero_mass(url, headers, payload, timeout):
            return (
                200,
                {
                    "model": "jev-1.14.0",
                    "answers": {
                        "response_choice": {
                            "type": "choice",
                            "probabilities": {"A": 0.0, "B": 0.0, "C": 0.0, "D": 0.0},
                        },
                        "should_call_tool": {"type": "noul", "noul": 0.8},
                        "confidence_band": {"type": "score", "probabilities": {"0": 0.2, "1": 0.5, "2": 0.3}},
                    },
                    "usage": {"input_tokens": 90, "output_tokens": 5},
                },
            )

        oa = OpenAIDecisionsTeacher(api_key="test-key", http_post_fn=fake_openai_refusal)
        ts = TypeSafeJevTeacher(api_key="test-key", http_post_fn=fake_typesafe_zero_mass)
        qs = _sample_questions()
        r_oa = oa.score_sync("state", qs)
        r_ts = ts.score_sync("state", qs)

        self.assertFalse(r_oa.score_complete["response_choice"])
        self.assertEqual(r_oa.refusals, ["response_choice"])
        self.assertFalse(r_oa.score_complete["confidence_band"])
        self.assertTrue(r_oa.score_complete["should_call_tool"])

        self.assertFalse(r_ts.score_complete["response_choice"])
        self.assertEqual(r_ts.answers["response_choice"], [])
        self.assertTrue(r_ts.score_complete["should_call_tool"])
        self.assertTrue(r_ts.score_complete["confidence_band"])

        # Long-context header turns on above threshold cleanly
        ts_long = TypeSafeJevTeacher(api_key="k", long_context_char_threshold=10, http_post_fn=fake_typesafe_zero_mass)
        hdrs = ts_long.build_headers("0123456789abcdef")
        self.assertEqual(hdrs.get("TypeSafe-Danger-Zone-Long-Context"), "true")


class When2CallFlywheelTests(unittest.TestCase):
    def test_strip_toolcall_wrapper(self) -> None:
        raw = '<TOOLCALL>[{"name": "get_weather", "arguments": {"city": "Boston"}}]</TOOLCALL>'
        cleaned = strip_toolcall_wrapper(raw)
        obj = json.loads(cleaned)
        self.assertEqual(obj["name"], "get_weather")
        self.assertEqual(obj["arguments"]["city"], "Boston")

    def test_firewall_and_family_split_lock_with_fake_snapshot(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            snap = Path(tmp)
            (snap / "test").mkdir(parents=True)
            (snap / "train").mkdir(parents=True)

            (snap / "test" / "when2call_test_mcq.jsonl").write_text(
                "\n".join(
                    [
                        json.dumps({"question": "What is the live share price of ACME Corp right now in Tokyo exchange?"}),
                        json.dumps({"question": "Cancel my deluxe reservation #99182 in Madrid for November 30 immediately"}),
                    ]
                )
                + "\n",
                encoding="utf-8",
            )
            (snap / "test" / "when2call_test_llm_judge.jsonl").write_text(
                json.dumps({"question": "Check humidity percentage outside downtown Portland airport tomorrow"}) + "\n",
                encoding="utf-8",
            )

            pref_rows = []
            # Row 0: exact test question leak -> MUST be blocked
            pref_rows.append(
                {
                    "tools": [json.dumps({"name": "stock_quote", "parameters": {"type": "dict", "properties": {"ticker": {"type": "string"}}, "required": ["ticker"]}})],
                    "messages": [{"role": "user", "content": "What is the live share price of ACME Corp right now in Tokyo exchange?"}],
                    "chosen_response": {"role": "assistant", "content": '<TOOLCALL>[{"name": "stock_quote", "arguments": {"ticker": "ACME"}}]</TOOLCALL>'},
                    "rejected_response": {"role": "assistant", "content": "The stock price is 100."},
                }
            )
            # Row 1: 6-gram phrase overlap -> MUST be blocked
            pref_rows.append(
                {
                    "tools": [json.dumps({"name": "hotel_cancel", "parameters": {"type": "dict", "properties": {"id": {"type": "string"}}, "required": ["id"]}})],
                    "messages": [{"role": "user", "content": "Please cancel my deluxe reservation #99182 in Madrid for November 30 now"}],
                    "chosen_response": {"role": "assistant", "content": "Could you clarify the guest email?"},
                    "rejected_response": {"role": "assistant", "content": "I am unable to cancel it."},
                }
            )
            # Rows 2..17: clean disjoined questions across modes
            modes_sample = [
                ('<TOOLCALL>[{"name": "lookup_order", "arguments": {"id": "10"}}]</TOOLCALL>', "I cannot look up orders."),
                ("Could you please specify your account ID?", '<TOOLCALL>[{"name": "lookup_order", "arguments": {}}]</TOOLCALL>'),
                ("Apologies, I am unable to access external banking ledgers.", "Your balance is $500."),
                ('<TOOLCALL>[{"name": "get_city_tax", "arguments": {"city": "Austin"}}]</TOOLCALL>', "Tax is always zero."),
            ]
            for i in range(16):
                c_txt, r_txt = modes_sample[i % len(modes_sample)]
                pref_rows.append(
                    {
                        "tools": [json.dumps({"name": "lookup_order", "parameters": {"type": "dict", "properties": {"id": {"type": "string"}}, "required": ["id"]}})],
                        "messages": [{"role": "user", "content": f"Clean synthetic workflow question number {i} for division zeta"}],
                        "chosen_response": {"role": "assistant", "content": c_txt},
                        "rejected_response": {"role": "assistant", "content": r_txt},
                    }
                )
            (snap / "train" / "when2call_train_pref.jsonl").write_text(
                "\n".join(json.dumps(r) for r in pref_rows) + "\n",
                encoding="utf-8",
            )
            (snap / "train" / "when2call_train_sft.jsonl").write_text(
                json.dumps(
                    {
                        "tools": [],
                        "messages": [
                            {"role": "user", "content": "Clean SFT request about orbital mechanics constant"},
                            {"role": "assistant", "content": "Apologies, I do not have a physics constant tool available."},
                        ],
                    }
                )
                + "\n",
                encoding="utf-8",
            )

            cands, stats = build_when2call_candidates(
                snapshot_dir=snap,
                max_pref_train=20,
                max_pref_val=4,
                max_sft_train=5,
                cf_families=6,
                cf_val_families=2,
                seed=7,
            )
            self.assertEqual(stats["firewall_blocked_pref"], 2)
            train_fams = {c.family_id for c in cands if c.split_role == "train"}
            val_fams = {c.family_id for c in cands if c.split_role == "val"}
            self.assertEqual(len(train_fams & val_fams), 0)

            # Score all candidates with offline deterministic mock HTTP teachers & validate lean_start round-trip
            def mock_post(url, headers, payload, timeout):
                if "decisions" in url:
                    answers = []
                    for q in payload["questions"]:
                        if q["type"] == "choice":
                            vals = [c["value"] for c in q["choices"]]
                            answers.append(
                                {
                                    "type": "choice",
                                    "name": q["name"],
                                    "probabilities": [
                                        {"value": v, "probability": (0.85 if i == 0 else 0.15 / (len(vals) - 1))}
                                        for i, v in enumerate(vals)
                                    ],
                                }
                            )
                        else:
                            answers.append({"type": "predicate", "name": q["name"], "probability": 0.2})
                    return 200, {"model": "gpt-6-luna", "answers": answers, "usage": {"input_tokens": 120}}
                else:
                    ans = {}
                    for qid, q in payload["questions"].items():
                        if q["type"] == "choice":
                            keys = list(q["criteria"].keys())
                            ans[qid] = {
                                "type": "choice",
                                "probabilities": {k: (0.8 if i == 0 else 0.2 / (len(keys) - 1)) for i, k in enumerate(keys)},
                            }
                        else:
                            ans[qid] = {"type": "noul", "noul": 0.25}
                    return 200, {"model": "jev-latest", "answers": ans, "usage": {"input_tokens": 110, "output_tokens": 10}}

            oa = OpenAIDecisionsTeacher(api_key="test", http_post_fn=mock_post)
            ts = TypeSafeJevTeacher(api_key="test", http_post_fn=mock_post)
            bundle = asyncio.run(
                score_candidates_with_teachers_async(
                    cands,
                    primary=oa,
                    secondary=ts,
                    secondary_fraction=1.0,
                )
            )
            self.assertEqual(bundle.eval_summary["admitted_rows"], len(cands))
            self.assertEqual(bundle.eval_summary["quarantined_or_error_items"], 0)
            self.assertGreater(bundle.eval_summary["dual_teacher_questions"], 0)

            admitted_q, q_cnt = parse_tern_parquet_row(bundle.parquet_rows[0], render_format="lean_start")
            self.assertEqual(q_cnt, 0)
            self.assertEqual(len(admitted_q), 3)
            self.assertTrue(all(x["question"].eligible_soft_target for x in admitted_q))

            if _HAS_PYARROW:
                out_dir = snap / "pack"
                manifest = write_turn_parquet_pack(bundle, out_dir=out_dir, build_stats=stats, teacher_mode="both")
                self.assertIn("seal_sha256", manifest)
                ex_list, load_stats = load_tern_parquet_examples(
                    [out_dir / "when2call_train.parquet"],
                    render_format="lean_start",
                )
                self.assertEqual(load_stats["quarantined_questions"], 0)
                self.assertGreater(len(ex_list), 0)

    def test_cf_generator_diagnose_and_register(self) -> None:
        cfs = generate_when2call_counterfactual_families(4, val_families=1, seed=123)
        self.assertEqual(len(cfs), 16)
        modes = {c.gold_mode for c in cfs}
        self.assertEqual(modes, {"tool_call", "request_for_info", "cannot_answer", "direct_answer"})

        sample_scores = {
            "decision_index": 20.92,
            "raw_index": 39.83,
            "areas": [{"id": "tools", "label": "Tools & Automation", "skill": 0.2698, "n": 5}],
            "index_benchmarks": {
                "62": {"raw": 0.1281, "skill": 0.0, "random": 0.25, "in_index": True},
                "1": {"raw": 0.7143, "skill": 0.6143, "random": 0.2592, "in_index": True},
            },
            "benchmarks": {"62": {"dataset": "When2Call MCQ"}, "1": {"dataset": "BFCL"}},
        }
        diag = diagnose_decision_index_deficits(sample_scores)
        self.assertEqual(diag["top_benchmark_deficits"][0]["catalog_id"], 62)
        self.assertTrue(diag["top_benchmark_deficits"][0]["below_random_floor"])

        with tempfile.TemporaryDirectory() as tmp:
            bd = Path(tmp) / "box_data"
            res = register_step_one_baselines_and_turn1(
                box_data_dir=bd,
                ledger_path=bd / "flywheel_ledger.jsonl",
            )
            self.assertIn("EXP-flywheel-001", res["saved_experiments"])
            self.assertTrue((bd / "experiments" / "EXP-step1-tool15-192k.json").is_file())


if __name__ == "__main__":
    unittest.main()
