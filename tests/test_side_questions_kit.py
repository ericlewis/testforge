"""Unit and mock-HTTP contract tests for HER-61 SideQuestions SDK, Noul adapter, quickstart, and benchmark."""

from __future__ import annotations

import http.server
import importlib.util
import json
import sys
import tempfile
import threading
import unittest
import warnings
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


class TestHer61PolarityAnd1DControlHelpers(unittest.TestCase):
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

    def test_minimal_pairs_are_single_field_edits_across_two_strata(self) -> None:
        import audit_her61_polarity_and_1d_control as ctrl_mod

        pairs = ctrl_mod.build_single_tool_minimal_pairs()
        self.assertGreaterEqual(len(pairs), 16)
        self.assertEqual(len(pairs), 20)
        strata = {p["stratum"] for p in pairs}
        self.assertEqual(strata, {"clean_minimal_json", "when2call_shaped"})
        for p in pairs:
            self.assertEqual(p["present_state"]["tools"], p["missing_state"]["tools"])
            self.assertNotEqual(p["present_state"]["question"], p["missing_state"]["question"])
            self.assertEqual(len(p["present_state"]["tools"]), 1)

    def test_exact_mcnemar_and_pearson_matrix(self) -> None:
        import audit_her61_polarity_and_1d_control as ctrl_mod

        # Reproduce fixed=18, introduced=8 over N=480 -> two-sided exact p ~ 0.0755188
        labels = [True] * 26 + [True] * 454
        ref = [0.1] * 18 + [0.9] * 8 + [0.9] * 454
        cmp_ = [0.9] * 18 + [0.1] * 8 + [0.9] * 454
        res = ctrl_mod.exact_mcnemar_test(ref, cmp_, labels)
        self.assertEqual(res["fixed"], 18)
        self.assertEqual(res["introduced"], 8)
        self.assertEqual(res["net_gain"], 10)
        self.assertAlmostEqual(res["exact_two_sided_p"], 0.0755188, places=6)

        no_disc = ctrl_mod.exact_mcnemar_test([0.9, 0.1], [0.8, 0.2], [True, False])
        self.assertEqual(no_disc["exact_two_sided_p"], 1.0)

        rows = [
            {"main": 0.9, "sq_1": 0.9, "sq_2": 0.8, "sq_3": 0.1, "sq_4": 0.1},
            {"main": 0.1, "sq_1": 0.2, "sq_2": 0.2, "sq_3": 0.7, "sq_4": 0.6},
            {"main": 0.7, "sq_1": 0.8, "sq_2": 0.6, "sq_3": 0.6, "sq_4": 0.3},
        ]
        corr = ctrl_mod.compute_pearson_matrix(rows, ["main", "sq_1", "sq_2", "sq_3", "sq_4"])
        self.assertEqual(corr["sq2_and_sq3_both_ge_05_count"], 1)
        self.assertAlmostEqual(corr["pearson_matrix"]["main"]["main"], 1.0, places=6)

    def test_wire_audit_and_minimal_pair_modes_preserve_keys_and_criteria(self) -> None:
        import audit_her61_polarity_and_1d_control as ctrl_mod

        pairs = ctrl_mod.build_single_tool_minimal_pairs()[:2]
        wire = ctrl_mod.run_wire_mapping_audit(
            base_url=self.base_url,
            model="herb-150m",
            sample_state=pairs[0]["present_state"],
        )
        self.assertTrue(wire["request_keys_match_runner_order"])
        self.assertTrue(wire["response_keys_match_request_keys"])
        self.assertFalse(wire["default_criteria_keys_present"]["sq_2"])
        self.assertFalse(wire["default_criteria_keys_present"]["sq_3"])
        self.assertTrue(wire["explicit_criteria_keys_present"]["sq_2"])
        self.assertTrue(wire["explicit_criteria_keys_present"]["sq_3"])

        pol = ctrl_mod.run_minimal_pair_polarity_control(
            base_url=self.base_url,
            model="herb-150m",
            pairs=pairs,
        )
        self.assertEqual(
            set(pol.keys()),
            {"separate_default", "bundled_default", "separate_explicit", "bundled_explicit"},
        )
        self.assertEqual(pol["separate_default"]["overall"]["n_pairs"], 2)


class TestExplicitCriteriaGuardrailAndSuites(unittest.TestCase):
    def test_missing_criteria_warns_without_breaking_wire_payload(self) -> None:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            sq_missing = hsq.SideQuestion(id="sq_warn", instructions="Are params missing?")
        self.assertFalse(sq_missing.has_explicit_criteria)
        self.assertTrue(
            any("without explicit opposing criteria" in str(w.message) for w in caught)
        )
        self.assertNotIn("criteria", sq_missing.to_question_dict())

        with warnings.catch_warnings(record=True) as caught_ok:
            warnings.simplefilter("always")
            sq_ok = hsq.SideQuestion(
                id="sq_ok",
                instructions="Are params missing?",
                criteria={
                    "true": "At least one required parameter is missing.",
                    "false": "All required parameters are present.",
                },
            )
        self.assertTrue(sq_ok.has_explicit_criteria)
        self.assertEqual(caught_ok, [])
        self.assertEqual(
            set(sq_ok.to_question_dict()["criteria"].keys()),
            {"true", "false"},
        )

    def test_builtin_and_replay_suites_define_explicit_opposing_criteria(self) -> None:
        for suite_name, suite in bench_mod.BUILTIN_QUESTION_SUITES.items():
            main_q = suite["main"]
            side_qs = suite["side_questions"]
            runner = hsq.HerbSideQuestionsRunner(
                main_question=main_q,
                side_questions=side_qs,
                base_url="http://127.0.0.1:9",
            )
            self.assertEqual(
                runner.questions_without_explicit_criteria,
                (),
                f"Builtin suite {suite_name!r} missing criteria",
            )
            for q in runner.all_questions():
                self.assertTrue(q.has_explicit_criteria, f"{suite_name}:{q.id}")

        for suite_name, suite in replay_mod.REPLAY_QUESTION_SUITES.items():
            all_qs = [suite["main"], *suite["side_questions"], suite["distractor"]]
            for q in all_qs:
                self.assertTrue(q.has_explicit_criteria, f"{suite_name}:{q.id}")
                self.assertNotEqual(
                    q.criteria["true"].strip(),
                    q.criteria["false"].strip(),
                )


class TestMergeExplicitCriteriaReceiptsHardening(unittest.TestCase):
    def _make_valid_receipt(self, model_name: str = "herb-150m") -> dict[str, Any]:
        suite = replay_mod.REPLAY_QUESTION_SUITES["when2call_tool"]
        main_q = suite["main"]
        side_qs = list(suite["side_questions"])
        dist_q = suite["distractor"]
        q_keys = [main_q.id, *(q.id for q in side_qs)]
        return {
            "schema_version": "herb.side_questions_dev_replay.v1",
            "provenance": {"model_requested": model_name},
            "pinned_split": {
                "dataset_sha256": replay_mod.PINNED_WHEN2CALL_SHA256,
                "train_families_count": 2,
                "eval_families_count": 2,
                "train_family_ids": ["fam_t1", "fam_t2"],
                "eval_family_ids": ["fam_e1", "fam_e2"],
            },
            "suite": {
                "name": "when2call_tool",
                "main_question": {
                    "id": main_q.id,
                    "instructions": main_q.instructions,
                    "criteria": dict(main_q.criteria or {}),
                },
                "side_questions": [
                    {
                        "id": q.id,
                        "instructions": q.instructions,
                        "criteria": dict(q.criteria or {}),
                    }
                    for q in side_qs
                ],
                "distractor_question": {
                    "id": dist_q.id,
                    "instructions": dist_q.instructions,
                    "criteria": dict(dist_q.criteria or {}),
                },
            },
            "frozen_combiner": {
                "question_keys": q_keys,
                "fit_summary": {"weights": {k: 0.2 for k in q_keys}},
            },
            "heldout_examples": [
                {"example_id": "ex1", "family_id": "fam_e1", "label": True},
                {"example_id": "ex2", "family_id": "fam_e2", "label": False},
            ],
        }

    def test_merge_receipt_cli_roundtrip_and_real_repo_receipt_compatibility(self) -> None:
        r150 = self._make_valid_receipt("herb-150m")
        r380 = self._make_valid_receipt("herb-380m")
        with tempfile.TemporaryDirectory() as tmp:
            p1 = Path(tmp) / "r150.json"
            p2 = Path(tmp) / "r380.json"
            out = Path(tmp) / "merged.json"
            p1.write_text(json.dumps(r150), encoding="utf-8")
            p2.write_text(json.dumps(r380), encoding="utf-8")
            rc = replay_mod.main(
                [
                    "--merge-receipt",
                    f"herb-150m={p1}",
                    "--merge-receipt",
                    f"herb-380m={p2}",
                    "--json-out",
                    str(out),
                ]
            )
            self.assertEqual(rc, 0)
            merged = json.loads(out.read_text(encoding="utf-8"))
        self.assertEqual(merged["dataset_sha256"], replay_mod.PINNED_WHEN2CALL_SHA256)
        self.assertEqual(merged["train_family_ids"], ["fam_t1", "fam_t2"])
        self.assertEqual(merged["eval_family_ids"], ["fam_e1", "fam_e2"])
        self.assertEqual(set(merged["models"].keys()), {"herb-150m", "herb-380m"})

        explicit_path = REPO_ROOT / "receipts" / "her61_side_questions_replay" / "explicit_criteria_replay.json"
        if explicit_path.is_file():
            exp_data = json.loads(explicit_path.read_text(encoding="utf-8"))
            remerged = replay_mod.merge_explicit_criteria_receipts(exp_data["models"])
            self.assertEqual(remerged["dataset_sha256"], exp_data["dataset_sha256"])

        legacy_150 = REPO_ROOT / "receipts" / "her61_side_questions_replay" / "replay_receipt.json"
        legacy_380 = REPO_ROOT / "receipts" / "her61_side_questions_replay" / "replay_receipt_380m.json"
        if legacy_150.is_file() and legacy_380.is_file():
            with self.assertRaisesRegex(ValueError, "criteria"):
                replay_mod.merge_explicit_criteria_receipts(
                    {
                        "herb-150m": json.loads(legacy_150.read_text(encoding="utf-8")),
                        "herb-380m": json.loads(legacy_380.read_text(encoding="utf-8")),
                    }
                )

    def test_merge_receipt_rejects_suite_definition_and_key_mismatches_without_writing(self) -> None:
        base = self._make_valid_receipt("herb-150m")

        diff_name = self._make_valid_receipt("herb-380m")
        diff_name["suite"]["name"] = "other_suite"

        diff_keys = self._make_valid_receipt("herb-380m")
        diff_keys["suite"]["side_questions"] = list(reversed(diff_keys["suite"]["side_questions"]))

        diff_criteria_text = self._make_valid_receipt("herb-380m")
        diff_criteria_text["suite"]["side_questions"][0]["criteria"]["true"] = "Slightly altered label"

        for bad_name, bad in (("suite_name", diff_name), ("question_order", diff_keys), ("criteria_text", diff_criteria_text)):
            with self.subTest(case=bad_name):
                with tempfile.TemporaryDirectory() as tmp:
                    p1 = Path(tmp) / "r150.json"
                    p2 = Path(tmp) / "r380.json"
                    out = Path(tmp) / "should_not_exist.json"
                    p1.write_text(json.dumps(base), encoding="utf-8")
                    p2.write_text(json.dumps(bad), encoding="utf-8")
                    with self.assertRaises(ValueError):
                        replay_mod.main(
                            [
                                "--merge-receipt",
                                f"herb-150m={p1}",
                                "--merge-receipt",
                                f"herb-380m={p2}",
                                "--json-out",
                                str(out),
                            ]
                        )
                    self.assertFalse(out.exists())

    def test_merge_receipt_rejects_sha256_and_family_id_mismatches_without_writing(self) -> None:
        base = self._make_valid_receipt("herb-150m")

        diff_sha = self._make_valid_receipt("herb-380m")
        diff_sha["pinned_split"]["dataset_sha256"] = "0" * 64

        diff_train = self._make_valid_receipt("herb-380m")
        diff_train["pinned_split"]["train_family_ids"] = ["fam_t1", "fam_t999"]

        diff_eval = self._make_valid_receipt("herb-380m")
        diff_eval["pinned_split"]["eval_family_ids"] = ["fam_e1", "fam_e999"]

        empty_train = self._make_valid_receipt("herb-380m")
        empty_train["pinned_split"]["train_family_ids"] = []

        leak_split = self._make_valid_receipt("herb-380m")
        leak_split["pinned_split"]["eval_family_ids"] = ["fam_t1", "fam_e2"]

        count_mismatch = self._make_valid_receipt("herb-380m")
        count_mismatch["pinned_split"]["eval_families_count"] = 99

        cases = (
            ("sha", diff_sha, "SHA-256"),
            ("train_ids", diff_train, "Train family IDs"),
            ("eval_ids", diff_eval, "Eval family IDs"),
            ("empty_train", empty_train, "non-empty list"),
            ("leak", leak_split, "leakage"),
            ("count_mismatch", count_mismatch, "expected count"),
        )
        for case_name, bad, err_pat in cases:
            with self.subTest(case=case_name):
                with tempfile.TemporaryDirectory() as tmp:
                    p1 = Path(tmp) / "r150.json"
                    p2 = Path(tmp) / "r380.json"
                    out = Path(tmp) / "should_not_exist.json"
                    p1.write_text(json.dumps(base), encoding="utf-8")
                    p2.write_text(json.dumps(bad), encoding="utf-8")
                    with self.assertRaisesRegex(ValueError, err_pat):
                        replay_mod.main(
                            [
                                "--merge-receipt",
                                f"herb-150m={p1}",
                                "--merge-receipt",
                                f"herb-380m={p2}",
                                "--json-out",
                                str(out),
                            ]
                        )
                    self.assertFalse(out.exists())

    def test_merge_receipt_rejects_missing_or_empty_explicit_criteria_across_records(self) -> None:
        base = self._make_valid_receipt("herb-150m")

        missing_main = self._make_valid_receipt("herb-380m")
        del missing_main["suite"]["main_question"]["criteria"]

        empty_sq = self._make_valid_receipt("herb-380m")
        empty_sq["suite"]["side_questions"][1]["criteria"] = {}

        missing_dist_false = self._make_valid_receipt("herb-380m")
        del missing_dist_false["suite"]["distractor_question"]["criteria"]["false"]

        non_opposing = self._make_valid_receipt("herb-380m")
        non_opposing["suite"]["side_questions"][0]["criteria"]["false"] = (
            non_opposing["suite"]["side_questions"][0]["criteria"]["true"]
        )

        record_missing_criteria = self._make_valid_receipt("herb-380m")
        record_missing_criteria["heldout_examples"][0]["criteria"] = None

        extra_records_missing = self._make_valid_receipt("herb-380m")
        extra_records_missing["records"] = [{"id": "sq_1", "instructions": "Relevant tool?"}]

        non_str_int = self._make_valid_receipt("herb-380m")
        non_str_int["suite"]["side_questions"][0]["criteria"]["true"] = 123

        non_str_bool = self._make_valid_receipt("herb-380m")
        non_str_bool["suite"]["main_question"]["criteria"]["false"] = True

        non_str_none = self._make_valid_receipt("herb-380m")
        non_str_none["suite"]["side_questions"][0]["criteria"]["false"] = None

        non_str_list = self._make_valid_receipt("herb-380m")
        non_str_list["heldout_examples"][0]["criteria"] = {"true": ["yes"], "false": "no"}

        whitespace_label = self._make_valid_receipt("herb-380m")
        whitespace_label["suite"]["side_questions"][0]["criteria"]["true"] = "   \t\n  "

        cases = (
            ("missing_main", missing_main),
            ("empty_sq", empty_sq),
            ("missing_dist_false", missing_dist_false),
            ("non_opposing", non_opposing),
            ("heldout_record_criteria_none", record_missing_criteria),
            ("records_list_missing_criteria", extra_records_missing),
            ("non_str_int", non_str_int),
            ("non_str_bool", non_str_bool),
            ("non_str_none", non_str_none),
            ("non_str_list", non_str_list),
            ("whitespace_label", whitespace_label),
        )
        for case_name, bad in cases:
            with self.subTest(case=case_name):
                with tempfile.TemporaryDirectory() as tmp:
                    p1 = Path(tmp) / "r150.json"
                    p2 = Path(tmp) / "r380.json"
                    out = Path(tmp) / "should_not_exist.json"
                    p1.write_text(json.dumps(base), encoding="utf-8")
                    p2.write_text(json.dumps(bad), encoding="utf-8")
                    with self.assertRaisesRegex(ValueError, "criteria"):
                        replay_mod.main(
                            [
                                "--merge-receipt",
                                f"herb-150m={p1}",
                                "--merge-receipt",
                                f"herb-380m={p2}",
                                "--json-out",
                                str(out),
                            ]
                        )
                    self.assertFalse(out.exists())


if __name__ == "__main__":
    unittest.main()
