from __future__ import annotations

import contextlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = REPO_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import eval_eg2_api_parity as parity  # noqa: E402

BASELINE_URLS = {
    "herb-150m": "http://mock-herb-150m",
    "herb-380m": "http://mock-herb-380m",
    "herb-omni-v3": "http://mock-herb-omni-v3",
}


class EvalEg2ApiParityTests(unittest.TestCase):
    def _run_with_behavior(self, cand_behavior: parity.MockEndpointBehavior) -> tuple[parity.ParityReport, parity.MockEndpointBehavior]:
        http_fn, cand, base = parity.build_mock_http(candidate_behavior=cand_behavior)
        report = parity.run_parity_evaluation(
            eg2_url="http://mock-eg2",
            baseline_urls=BASELINE_URLS,
            http_fn=http_fn,
            mode="mock",
        )
        # Ensure every call sent Cache-Control: no-store.
        for rec in cand.seen_requests + base.seen_requests:
            self.assertEqual(rec["headers"].get("cache-control"), "no-store")
        return report, cand

    def test_a_clean_unified_candidate_passes_go(self) -> None:
        report, _ = self._run_with_behavior(parity.MockEndpointBehavior())
        self.assertEqual(report.verdict, "GO")
        self.assertEqual(report.rollout_readiness, "FULL_3_TO_1_READY")
        self.assertEqual(report.exit_code(strict=True), 0)
        self.assertEqual(report.metrics["noul"]["inversion_count"], 0)
        self.assertEqual(report.metrics["choice_score"]["choice_agree_rate"], 1.0)
        self.assertTrue(report.metrics["choice_score"]["score_key_order_ok"])
        self.assertEqual(report.metrics["box"]["raw_acc50"], 1.0)
        self.assertEqual(report.metrics["box"]["gated_acc50"], 1.0)
        self.assertEqual(report.metrics["box"]["pos_abstain_rate"], 0.0)
        self.assertEqual(report.metrics["box"]["absent_fp_count"], "0/4")
        self.assertLessEqual(report.metrics["latency_ms"]["cand_infer_p95_ms"], 40.0)

    def test_b_r1_noul_polarity_inversion_fails_nogo(self) -> None:
        report, _ = self._run_with_behavior(parity.MockEndpointBehavior(invert_noul=True))
        self.assertEqual(report.verdict, "NO-GO")
        self.assertEqual(report.rollout_readiness, "BLOCKED")
        self.assertEqual(report.exit_code(), 1)
        codes = {c.code for c in report.errors}
        self.assertIn("NOUL_POLARITY_INVERSION", codes)
        self.assertGreater(report.metrics["noul"]["inversion_count"], 0)

    def test_c_r3_arm2_hidden_abstention_trap_fails_nogo(self) -> None:
        # 6 present boxes (5 IoU>=0.50 -> 83.33% raw_acc50, 1 miss) with all conf < 0.50 -> 100% pos_abstain.
        report, _ = self._run_with_behavior(parity.MockEndpointBehavior(box_hidden_abstention=True))
        self.assertEqual(report.verdict, "NO-GO")
        self.assertEqual(report.exit_code(), 1)
        self.assertIn("BOX_HIDDEN_ABSTENTION_TRAP", {c.code for c in report.errors})
        self.assertEqual(report.metrics["box"]["gated_acc50"], 0.0)
        self.assertEqual(report.metrics["box"]["pos_abstain_rate"], 1.0)
        self.assertEqual(report.metrics["box"]["absent_fp_rate"], 0.0)

        # Explicit 83.33% raw_acc50 (5/6) + 100% abstain verification using custom 6-pos/6-neg probe.
        gt = {"top": 0.1, "left": 0.1, "bottom": 0.6, "right": 0.6}
        miss = {"top": 0.8, "left": 0.8, "bottom": 0.95, "right": 0.95}
        probes = [
            parity.ParityProbe(
                probe_id="arm2_6x6_probe",
                baseline_role="herb-omni-v3",
                category="box",
                payload={
                    "model": "herb-omni-v3",
                    "state": "check",
                    "questions": {f"p{i}": {"type": "box", "instructions": f"find {i}"} for i in range(6)}
                    | {f"n{i}": {"type": "box", "instructions": f"absent {i}"} for i in range(6)},
                },
                box_expectations={
                    f"p{i}": {"present": True, "gt_box": gt} for i in range(6)
                }
                | {f"n{i}": {"present": False, "gt_box": None} for i in range(6)},
            )
        ]

        def _arm2_http(method: str, url: str, headers: dict[str, str], body: bytes | None, timeout: float):
            if method == "GET":
                return 200, {"content-type": "application/json"}, json.dumps(
                    {
                        "status": "ok",
                        "device": "cuda:0",
                        "backend": "rust-candle",
                        "model": "herb-eg2-omni",
                        "prefix_kv": False,
                        "prefix_kv_supported": False,
                        "capabilities": {"span": True, "router": True, "guardrail_tool": True},
                    }
                ).encode("utf-8")
            ans = {}
            for i in range(6):
                ans[f"p{i}"] = {
                    "type": "box",
                    "box": miss if i == 5 else gt,
                    "confidence": 0.43,
                }
                ans[f"n{i}"] = {"type": "box", "box": gt, "confidence": 0.14}
            return (
                200,
                {
                    "content-type": "application/json",
                    "server-timing": "parse;dur=0.01, decode;dur=0.01, media_pre;dur=0.01, media_enc;dur=0.10, queue;dur=0.01, infer;dur=4.00, total;dur=4.14",
                },
                json.dumps({"model": "herb-eg2-omni", "answers": ans, "usage": {"input_tokens": 50}}).encode("utf-8"),
            )

        arm2_rep = parity.run_parity_evaluation(
            eg2_url="http://mock-eg2",
            baseline_urls=BASELINE_URLS,
            probes=probes,
            http_fn=_arm2_http,
            mode="mock",
        )
        self.assertAlmostEqual(arm2_rep.metrics["box"]["raw_acc50"], 5 / 6, places=4)
        self.assertEqual(arm2_rep.metrics["box"]["gated_acc50"], 0.0)
        self.assertEqual(arm2_rep.metrics["box"]["pos_abstain_rate"], 1.0)
        self.assertEqual(arm2_rep.metrics["box"]["absent_fp_count"], "0/6")
        self.assertIn("BOX_HIDDEN_ABSTENTION_TRAP", {c.code for c in arm2_rep.errors})

    def test_d_r3_arm3_100pct_absent_fp_fails_nogo(self) -> None:
        report, _ = self._run_with_behavior(parity.MockEndpointBehavior(box_absent_fp_all=True))
        self.assertEqual(report.verdict, "NO-GO")
        self.assertEqual(report.exit_code(), 1)
        self.assertIn("BOX_ABSENT_FP_EXCEEDED", {c.code for c in report.errors})
        self.assertEqual(report.metrics["box"]["absent_fp_rate"], 1.0)
        self.assertEqual(report.metrics["box"]["absent_fp_count"], "4/4")

    def test_e_r2_stage1_only_vs_full_parity(self) -> None:
        report, _ = self._run_with_behavior(parity.MockEndpointBehavior(stage1_only=True))
        self.assertEqual(report.verdict, "STAGE_1_ONLY")
        self.assertEqual(report.rollout_readiness, "STAGE_1_ONLY")
        self.assertEqual(report.errors, [])
        self.assertIn("STAGE_1_ONLY_RETENTION_REQUIRED", {c.code for c in report.warnings})
        # Fails default full 3->1 check and strict mode, passes when --allow-stage1-only is supplied.
        self.assertEqual(report.exit_code(strict=False, allow_stage1_only=False), 1)
        self.assertEqual(report.exit_code(strict=True, allow_stage1_only=True), 1)
        self.assertEqual(report.exit_code(strict=False, allow_stage1_only=True), 0)

    def test_f_schema_and_telemetry_violations_rejected(self) -> None:
        rep_out, _ = self._run_with_behavior(parity.MockEndpointBehavior(emit_output_tokens=True))
        self.assertEqual(rep_out.verdict, "NO-GO")
        self.assertIn("OUTPUT_TOKENS_VIOLATION", {c.code for c in rep_out.errors})

        rep_pkv, _ = self._run_with_behavior(parity.MockEndpointBehavior(prefix_kv_supported=True))
        self.assertEqual(rep_pkv.verdict, "NO-GO")
        self.assertIn("PREFIX_KV_SUPPORTED_VIOLATION", {c.code for c in rep_pkv.errors})

        rep_ord, _ = self._run_with_behavior(parity.MockEndpointBehavior(score_lex_order_bug=True))
        self.assertEqual(rep_ord.verdict, "NO-GO")
        self.assertIn("SCORE_KEY_ORDER_DRIFT", {c.code for c in rep_ord.errors})

        rep_lat, _ = self._run_with_behavior(parity.MockEndpointBehavior(infer_ms=52.5))
        self.assertEqual(rep_lat.verdict, "NO-GO")
        self.assertIn("LATENCY_SLA_EXCEEDED", {c.code for c in rep_lat.errors})

    def test_g_cli_mock_format_both_and_file_outputs(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            out_json = tmp / "parity.json"
            out_md = tmp / "parity.md"
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = parity.main(
                    [
                        "--mock",
                        "--format",
                        "both",
                        "--strict",
                        "--out-json",
                        str(out_json),
                        "--out-md",
                        str(out_md),
                    ]
                )
            self.assertEqual(rc, 0)
            out_text = buf.getvalue()
            self.assertIn("# EG2 Shadow Parity & Cutover Gate Report (GO)", out_text)
            self.assertIn('"rollout_readiness": "FULL_3_TO_1_READY"', out_text)
            self.assertTrue(out_json.is_file())
            self.assertTrue(out_md.is_file())
            loaded = json.loads(out_json.read_text(encoding="utf-8"))
            self.assertEqual(loaded["verdict"], "GO")
            self.assertEqual(loaded["mode"], "mock")


if __name__ == "__main__":
    unittest.main()
