"""Unit and mock-HTTP contract tests for HER-61 SideQuestions SDK, Noul adapter, quickstart, and benchmark."""

from __future__ import annotations

import http.server
import importlib.util
import json
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
SDK_DIR = REPO_ROOT / "deploy" / "enterprise_kit" / "sdk"
EXAMPLES_DIR = REPO_ROOT / "deploy" / "enterprise_kit" / "examples"
SCRIPTS_DIR = REPO_ROOT / "scripts"
DOCS_INDEX_PATH = REPO_ROOT / "docs" / "INDEX.md"
KIT_DOC_PATH = REPO_ROOT / "docs" / "HERB_SIDE_QUESTIONS_KIT.md"

for _p in (str(SDK_DIR), str(EXAMPLES_DIR), str(SCRIPTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import bench_side_questions as bench_mod  # noqa: E402
import herb_side_questions as hsq  # noqa: E402
import replay_side_questions_dev as replay_mod  # noqa: E402
import side_questions_quickstart as qs_mod  # noqa: E402


class _MockSideQuestionsHandler(http.server.BaseHTTPRequestHandler):
    recorded_requests: list[dict[str, Any]] = []
    recorded_headers: list[dict[str, str]] = []

    def log_message(self, fmt: str, *args: Any) -> None:
        return

    def do_POST(self) -> None:  # noqa: N802
        if self.path != "/v1/systemone":
            self.send_response(404)
            self.end_headers()
            return
        length = int(self.headers.get("Content-Length", "0"))
        req = json.loads(self.rfile.read(length).decode("utf-8"))
        type(self).recorded_requests.append(req)
        type(self).recorded_headers.append({k.lower(): v for k, v in self.headers.items()})

        state_str = json.dumps(req.get("state"), sort_keys=True)
        is_pos = ("label=pos" in state_str) or ("deceptive" in state_str)
        noisy_main = "ambiguous" in state_str
        include_span = bool(req.get("include_evidence_span"))
        answers: dict[str, Any] = {}
        for idx, (qid, qspec) in enumerate(req.get("questions", {}).items()):
            if qid == "main":
                p = (0.35 if is_pos else 0.65) if noisy_main else (0.85 if is_pos else 0.15)
            elif idx == 2:
                p = 0.12 if is_pos else 0.88  # deliberately inverted informative signal
            else:
                p = 0.90 if is_pos else 0.10
            ans: dict[str, Any] = {"type": "noul", "noul": p}
            if include_span or qspec.get("include_evidence_span"):
                ans["evidence_span"] = {
                    "mode": "evidence",
                    "target": str(qspec.get("evidence_target") or "review"),
                    "target_char_len": 24,
                    "present_prob": 0.95,
                    "spans": [
                        {
                            "text": "sample evidence",
                            "start": 0,
                            "end": 15,
                            "utf16_start": 0,
                            "utf16_end": 15,
                            "label": "evidence",
                            "confidence": 0.93,
                        }
                    ],
                }
            answers[qid] = ans

        k = len(req.get("questions", {}))
        body = json.dumps(
            {
                "model": str(req.get("model") or "herb-150m"),
                "answers": answers,
                "usage": {"input_tokens": 80 + 6 * k},
            }
        ).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Server-Timing", f"infer;dur={2.4 + 0.2 * max(0, k - 1):.2f}, total;dur={2.8 + 0.2 * max(0, k - 1):.2f}")
        self.send_header("X-Herb-Truncated", "false")
        self.end_headers()
        self.wfile.write(body)


class SideQuestionsKitTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _MockSideQuestionsHandler)
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()
        host, port = cls.server.server_address
        cls.base_url = f"http://{host}:{port}"

    @classmethod
    def tearDownClass(cls) -> None:
        cls.server.shutdown()
        cls.server.server_close()

    def setUp(self) -> None:
        _MockSideQuestionsHandler.recorded_requests.clear()
        _MockSideQuestionsHandler.recorded_headers.clear()

    def test_single_pass_batch_glass_box_and_evidence_span_linkage(self) -> None:
        side_qs = [f"Forensic cue {i}?" for i in range(1, 11)]
        runner = hsq.HerbSideQuestionsRunner(
            "Is this review deceptive?",
            side_qs,
            base_url=self.base_url,
            model="herb-150m",
        )
        train_states = [
            {"review": f"label=pos ambiguous case {i}"} if i % 2 == 0 else {"review": f"label=neg ambiguous case {i}"}
            for i in range(12)
        ]
        train_labels = [(i % 2 == 0) for i in range(12)]
        fit_summary = runner.fit_combiner(train_states, train_labels)

        self.assertEqual(len(_MockSideQuestionsHandler.recorded_requests), 12)
        self.assertEqual(fit_summary["train_accuracy"], 1.0)
        # Backward compatibility: include_evidence_span omitted by default
        self.assertNotIn("include_evidence_span", _MockSideQuestionsHandler.recorded_requests[0])
        self.assertEqual(_MockSideQuestionsHandler.recorded_headers[0].get("cache-control"), "no-store")
        # Inverted sq_2 should carry negative weight while positive sq_1 carries positive weight
        self.assertGreater(runner.combiner.weights["sq_1"], 0.0)
        self.assertLess(runner.combiner.weights["sq_2"], 0.0)

        # Evaluate single test state with include_evidence_span=True (state sent once with 1+10 questions)
        before_calls = len(_MockSideQuestionsHandler.recorded_requests)
        res = runner.run(
            {"review": "label=pos ambiguous deceptive stay"},
            include_evidence_span=True,
            evidence_target="review",
        )
        self.assertEqual(len(_MockSideQuestionsHandler.recorded_requests) - before_calls, 1)
        last_req = _MockSideQuestionsHandler.recorded_requests[-1]
        self.assertEqual(list(last_req["questions"].keys()), ["main"] + [f"sq_{i}" for i in range(1, 11)])
        self.assertTrue(last_req.get("include_evidence_span"))
        self.assertEqual(last_req["questions"]["main"]["evidence_target"], "review")

        self.assertTrue(res.prediction)
        self.assertGreater(res.probability, 0.90)
        # Exact arithmetic attribution audit: sum(w_i * p_i) + intercept == raw_linear_score
        reconstructed = res.intercept + sum(c.contribution for c in res.contributions.values())
        self.assertAlmostEqual(res.raw_linear_score, reconstructed, places=9)
        self.assertIn("sq_1", res.evidence_spans)
        self.assertIsNotNone(res.contributions["sq_1"].evidence_span)

    def test_linear_combiner_fit_roundtrip_serialization(self) -> None:
        comb = hsq.SideQuestionCombiner(mode="linear", l2_reg=1e-3, threshold=0.5)
        rows = [
            {"main": 0.4, "sq_1": 0.9, "sq_2": 0.1},
            {"main": 0.6, "sq_1": 0.1, "sq_2": 0.9},
            {"main": 0.8, "sq_1": 0.85, "sq_2": 0.15},
            {"main": 0.2, "sq_1": 0.15, "sq_2": 0.85},
        ]
        summary = comb.fit(rows, [True, False, True, False])
        self.assertEqual(summary["train_accuracy"], 1.0)
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "combiner.json"
            comb.save(p)
            reloaded = hsq.SideQuestionCombiner.load(p)
        prob, pred, raw, contribs = reloaded.score({"main": 0.4, "sq_1": 0.9, "sq_2": 0.1})
        self.assertTrue(pred)
        self.assertGreater(prob, 0.7)
        self.assertAlmostEqual(raw, reloaded.intercept + sum(c.contribution for c in contribs.values()), places=9)

    def test_dspy_noul_adapter_forward_and_call(self) -> None:
        clf = hsq.Noul(
            question="Is claim deceptive?",
            side_questions=["Cue A?", "Cue B?"],
            base_url=self.base_url,
            model="herb-150m",
        )
        clf.fit(
            [{"review": "label=pos ambiguous"}, {"review": "label=neg ambiguous"}],
            [True, False],
        )
        pred = clf({"review": "label=pos ambiguous"})
        self.assertTrue(pred.prediction)
        self.assertTrue(pred.answer)
        self.assertGreater(pred.probability, 0.5)
        self.assertEqual(pred["probability"], pred.probability)
        self.assertIn("sq_1", pred.question_probabilities)

    def test_bench_side_questions_harness_mock_server_and_jsonl(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out_json = Path(tmp) / "report.json"
            rc = bench_mod.main(
                [
                    "--mock-server",
                    "--preset",
                    "deceptive_hotel",
                    "--num-train",
                    "12",
                    "--num-test",
                    "16",
                    "--warmup",
                    "1",
                    "--output-json",
                    str(out_json),
                ]
            )
            self.assertEqual(rc, 0)
            rep = json.loads(out_json.read_text(encoding="utf-8"))
        self.assertEqual(rep["schema_version"], "herb.side_questions_benchmark.v1")
        self.assertEqual(rep["config"]["total_questions_per_batch"], 11)
        self.assertGreater(rep["side_questions"]["accuracy_lift_pp"], 0.0)
        self.assertEqual(rep["side_questions"]["metrics_combined"]["accuracy"], 1.0)
        self.assertIn("server_total_p50_pct", rep["latency_overhead_pct"])
        self.assertIn("estimated_cost_per_1k_usd_p50", rep["1q_baseline"]["latency"])
        self.assertIn("estimated_cost_per_1k_usd_p50", rep["side_questions"]["latency"])
        self.assertGreater(len(rep["combiner_fit"]["ranked_weights"]), 1)

    def test_quickstart_mock_and_docs_index_coverage(self) -> None:
        self.assertEqual(qs_mod.main(["--mock", "--include-evidence-span"]), 0)
        self.assertTrue(KIT_DOC_PATH.is_file())
        self.assertIn("HERB_SIDE_QUESTIONS_KIT.md", DOCS_INDEX_PATH.read_text(encoding="utf-8"))
        self.assertTrue((SDK_DIR / "herb_side_questions.mjs").is_file())
        self.assertTrue((SDK_DIR / "herb_side_questions.d.ts").is_file())


class TestSideQuestionsDevReplayHelpers(unittest.TestCase):
    def _make_runner(self) -> hsq.HerbSideQuestionsRunner:
        suite = replay_mod.REPLAY_QUESTION_SUITES["when2call_tool"]
        return hsq.HerbSideQuestionsRunner(
            main_question=suite["main"],
            side_questions=suite["side_questions"],
            base_url="http://127.0.0.1:9",
            model="herb-150m",
        )

    def test_packing_perturbation_question_builders_preserve_ids(self) -> None:
        runner = self._make_runner()
        distractor = replay_mod.REPLAY_QUESTION_SUITES["when2call_tool"]["distractor"]

        canon = replay_mod.build_bundle_questions_variant(runner, variant="canonical")
        self.assertEqual(list(canon.keys()), ["main", "sq_1", "sq_2", "sq_3", "sq_4"])

        rev = replay_mod.build_bundle_questions_variant(runner, variant="reverse_siblings")
        self.assertEqual(list(rev.keys()), ["main", "sq_4", "sq_3", "sq_2", "sq_1"])

        moved = replay_mod.build_bundle_questions_variant(runner, variant="move_main_to_end")
        self.assertEqual(list(moved.keys()), ["sq_1", "sq_2", "sq_3", "sq_4", "main"])

        dist = replay_mod.build_bundle_questions_variant(
            runner, variant="add_distractor", distractor_question=distractor
        )
        self.assertEqual(list(dist.keys()), ["main", "sq_1", "sq_2", "sq_3", "sq_4", "sq_distractor"])
        self.assertEqual(dist["main"], canon["main"])

        sep = replay_mod.build_separate_question_payloads(runner)
        self.assertEqual([k for k, _ in sep], ["main", "sq_1", "sq_2", "sq_3", "sq_4"])
        for k, payload in sep:
            self.assertEqual(list(payload.keys()), [k])

    def test_selective_risk_and_drift_metrics(self) -> None:
        probs = [0.95, 0.05, 0.85, 0.15, 0.65, 0.35, 0.55, 0.45, 0.52, 0.48]
        labels = [True, False, True, False, True, False, False, True, False, True]
        sel = replay_mod.compute_selective_risk_at_coverage(probs, labels)
        cov = sel["at_coverage"]
        self.assertEqual(set(cov.keys()), {"50%", "70%", "80%", "90%", "100%"})
        self.assertEqual(cov["50%"]["risk_error_rate"], 0.0)
        self.assertEqual(cov["70%"]["count"], 7)
        self.assertAlmostEqual(cov["100%"]["risk_error_rate"], 0.4, places=6)
        self.assertGreater(sel["aurc"], 0.0)

        drift = replay_mod.summarize_prob_drift(
            [0.9, 0.2, 0.51, 0.49],
            [0.9, 0.25, 0.49, 0.52],
            example_ids=["a", "b", "c", "d"],
        )
        self.assertEqual(drift["flip_count"], 2)
        self.assertEqual(drift["flip_ids"], ["c", "d"])
        self.assertAlmostEqual(drift["max_abs_delta"], 0.05, places=6)

    def test_parse_herb_serve_pass_trace_log(self) -> None:
        sample_log = "\n".join(
            [
                "\x1b[2m2026-12-04T13:00:00Z\x1b[0m \x1b[34mDEBUG\x1b[0m \x1b[2mherb_serve::pass_trace\x1b[0m: "
                "score_batch_completed batch_id=12 batch_size=5 max_seq_len=140 sum_seq_len=680 is_varlen=true calibrate=true gpu_ms=4.25",
                "2026-12-04T13:00:00Z DEBUG herb_serve::pass_trace: "
                "keyed_eval_completed endpoint=\"/v1/systemone\" model=herb-150m questions=5 passes_submitted=5 encoder_batch_calls=1 "
                "batch_ids=[12] prefix_kv=false input_tokens=680 parse_ms=0.12 queue_ms=0.05 infer_ms=4.25 total_ms=4.42",
            ]
        )
        parsed = replay_mod.parse_herb_serve_pass_trace_log(sample_log)
        self.assertEqual(parsed["http_requests_logged"], 1)
        self.assertEqual(parsed["score_batch_kernel_calls_logged"], 1)
        self.assertEqual(parsed["total_passes_submitted_logged"], 5)
        self.assertEqual(parsed["total_sequence_passes_scored_logged"], 5)
        self.assertEqual(parsed["batch_events"][0]["batch_id"], 12)
        self.assertEqual(parsed["request_events"][0]["batch_ids"], [12])

    def test_sealed_dataset_path_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            replay_mod.load_when2call_disjoint_dev_split(Path("/tmp/sealed_eval.parquet"))


if __name__ == "__main__":
    unittest.main()
