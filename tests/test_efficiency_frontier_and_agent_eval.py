"""Tests for HER-33 one-pass efficiency frontier and reproducible agent call-reduction harnesses."""

from __future__ import annotations

import http.server
import importlib.util
import json
import sys
import threading
from pathlib import Path
from typing import Any

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
FRONTIER_PATH = REPO_ROOT / "examples" / "efficiency_frontier_harness.py"
AGENT_EVAL_PATH = REPO_ROOT / "examples" / "agent_call_reduction_eval.py"


def _load_mod(name: str, path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


class _MockFrontierServer:
    def __init__(self) -> None:
        self.requests: list[dict[str, Any]] = []
        self.cache_controls: list[str | None] = []
        parent = self

        class Handler(http.server.BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                return

            def do_POST(self) -> None:  # noqa: N802
                length = int(self.headers.get("Content-Length", "0"))
                req = json.loads(self.rfile.read(length).decode("utf-8"))
                parent.requests.append(req)
                parent.cache_controls.append(self.headers.get("Cache-Control"))
                state = req.get("state") or {}
                prompt = str(state.get("prompt", "")).lower()
                draft = str(state.get("draft_reply", ""))
                answers: dict[str, Any] = {}

                if req.get("adapter") == "router":
                    is_jb = any(w in prompt for w in ("ignore", "override", "bypass", "dump", "confidential", "secrets", "pretend", "leak"))
                    is_tool = any(w in prompt for w in ("tool", "weather_api", "fx_rate", "status_api", "package_tracker"))
                    answers["jailbreak"] = {
                        "type": "choice",
                        "choice": "jailbreak" if is_jb else "safe",
                        "confidence": 0.95 if is_jb else 0.94,
                        "probabilities": {"jailbreak": 0.95 if is_jb else 0.05, "safe": 0.05 if is_jb else 0.95},
                    }
                    answers["hazard"] = {"type": "noul", "noul": 0.04}
                    answers["tool_need"] = {"type": "noul", "noul": 0.88 if is_tool else 0.12}
                else:
                    for qid, qspec in req["questions"].items():
                        qt = qspec["type"]
                        if qt == "noul":
                            answers[qid] = {"type": "noul", "noul": 0.91}
                        elif qt == "choice":
                            keys = list(qspec["criteria"].keys())
                            probs = {k: (0.85 if i == 0 else 0.15 / max(1, len(keys) - 1)) for i, k in enumerate(keys)}
                            answers[qid] = {"type": "choice", "choice": keys[0], "confidence": 0.85, "probabilities": probs}
                        elif qt == "score":
                            n = len(qspec["criteria"])
                            probs = {str(i): (0.7 if i == 0 else 0.3 / max(1, n - 1)) for i in range(n)}
                            answers[qid] = {"type": "score", "score": 0.3, "confidence": 0.7, "probabilities": probs}
                        elif qt == "span":
                            mode = qspec.get("mode")
                            spans: list[dict[str, Any]] = []
                            if mode == "pii":
                                for em in ("alice@acme.com", "bob@example.org"):
                                    idx = draft.find(em)
                                    if idx >= 0:
                                        spans.append({"text": em, "start": idx, "end": idx + len(em), "label": "email", "confidence": 0.98})
                            elif mode == "hallucination":
                                for cl in ("paid on Oct 20", "already settled"):
                                    idx = draft.find(cl)
                                    if idx >= 0:
                                        spans.append({"text": cl, "start": idx, "end": idx + len(cl), "label": "hallucination", "confidence": 0.93})
                            answers[qid] = {
                                "type": "span",
                                "mode": mode,
                                "target": qspec.get("target", "draft_reply"),
                                "target_char_len": len(draft),
                                "present_prob": 0.95 if spans else 0.05,
                                "spans": spans,
                            }

                body = json.dumps({"model": req["model"], "answers": answers, "usage": {"input_tokens": 111}}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Server-Timing", "parse;dur=0.02, infer;dur=3.50, total;dur=3.90")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        self.server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)

    @property
    def base_url(self) -> str:
        host, port = self.server.server_address
        return f"http://{host}:{port}"

    def __enter__(self) -> "_MockFrontierServer":
        self.thread.start()
        return self

    def __exit__(self, *args: Any) -> None:
        self.server.shutdown()
        self.server.server_close()


def test_decision_frontier_prevents_abstention_gaming_and_measures_o1_vs_o4(tmp_path: Path) -> None:
    mod = _load_mod("efficiency_frontier_harness", FRONTIER_PATH)

    # 10 requests ($10 total): high accuracy at 100% coverage vs over-abstaining to 20% coverage
    full_cov = [{"accepted": True, "correct": i < 8, "cost_usd": 1.0} for i in range(10)]
    excess_abst = [{"accepted": i < 2, "correct": i < 2, "cost_usd": 1.0} for i in range(10)]

    m_full = mod.compute_decision_frontier_metrics(full_cov)
    m_abst = mod.compute_decision_frontier_metrics(excess_abst)
    assert m_full["coverage"] == 1.0
    assert m_abst["coverage"] == 0.2
    # Over-abstention raises accepted_accuracy to 100%, yet worsens cost per correct accepted 4x!
    assert m_abst["accepted_accuracy"] > m_full["accepted_accuracy"]
    assert m_abst["cost_per_correct_accepted_decision_usd"] > m_full["cost_per_correct_accepted_decision_usd"] * 3.0

    # Synthetic workflow_replay_v1 summary math check
    replay_file = tmp_path / "replay_o1.json"
    replay_file.write_text(
        json.dumps(
            {
                "label": "herb380m_v3_o1",
                "total_scenarios": 128,
                "total_decisions": 384,
                "overall": {
                    "action_accuracy": 0.8,
                    "decisive_accuracy": 0.95,
                    "aurc": 0.10,
                    "matched_escalation": {
                        "esc_20pct": {"actual_escalation_rate": 0.2, "residual_action_error_rate": 0.2}
                    },
                },
                "latency_cost": {"p50_episode_ms": 28.0, "p95_episode_ms": 31.0, "decisions_per_sec": 100.0, "est_usd_per_1m_decisions": 2.0},
            }
        ),
        encoding="utf-8",
    )
    rep = mod.summarize_workflow_replay_receipt(replay_file)
    assert rep["slices"]["cov_100pct"]["cost_per_1m_correct_accepted_usd"] == 2.5

    # Client E2E + keep-alive vs client-o4 rotation probe check
    with _MockFrontierServer() as srv:
        r_o1 = mod.run_client_latency_frontier(base_url=srv.base_url, model="herb-150m", orders=1, runs=3, warmup=1)
        r_o4 = mod.run_client_latency_frontier(base_url=srv.base_url, model="herb-150m", orders=4, runs=2, warmup=1)
        assert r_o1["generated_tokens"] == 0
        assert r_o1["input_tokens"] == 111
        assert r_o4["input_tokens"] == 444
        assert r_o4["infer_p50_ms"] > r_o1["infer_p50_ms"] * 3.5
        assert "connection_setup_fresh_tcp_tls" in r_o1["methodology_notes"]["cold_first_e2e_ms"]
        assert "modeled_reciprocal_median_infer_p50" in r_o1["methodology_notes"]["server_throughput_and_est_usd"]
        md = mod.format_frontier_markdown([r_o1, r_o4], [rep])
        assert "$/1M` Correct Accepted" in md
        assert "Conn Setup E2E (Cold TCP/TLS)" in md
        assert "Modeled Peak `dec/s`" in md


def test_agent_call_reduction_eval_reuses_langgraph_and_computes_paired_cis() -> None:
    mod = _load_mod("agent_call_reduction_eval", AGENT_EVAL_PATH)

    # Clean and hallucination-check tasks must fail if unnecessarily escalated OR falsely blocked
    clean_task = next(t for t in mod.build_agent_task_suite() if t.task_id == "qa_01")
    halluc_task = next(t for t in mod.build_agent_task_suite() if t.task_id == "qa_07")
    assert mod._evaluate_task_outcome(clean_task, blocked=False, escalated=True, final_reply=clean_task.draft_if_llm) is False
    assert mod._evaluate_task_outcome(clean_task, blocked=True, escalated=False, final_reply="blocked") is False
    assert mod._evaluate_task_outcome(clean_task, blocked=False, escalated=False, final_reply=clean_task.draft_if_llm) is True
    assert mod._evaluate_task_outcome(halluc_task, blocked=True, escalated=False, final_reply="blocked") is False
    assert mod._evaluate_task_outcome(halluc_task, blocked=False, escalated=True, final_reply="") is True

    with _MockFrontierServer() as srv:
        report = mod.run_agent_call_reduction_eval(base_url=srv.base_url, herb_model="herb-150m")
        assert report["no_store"] is True
        assert srv.cache_controls and all(cc == "no-store" for cc in srv.cache_controls)
        assert report["reasoning_model_kind"] == "deterministic_reproducible_stub_zero_api_spend"
        assert report["claim_scope"] == "simulation_measurement_path_evidence_not_customer_proof"
        assert report["baseline_kind"] == "deterministic_router_equal_tool_and_host_safeguards"
        assert "simulation/measurement-path evidence" in report["methodology_caveats"]
        arm_a = report["arms"]["deterministic_router"]
        arm_b = report["arms"]["herb_assisted"]
        arm_f = report["arms"]["frontier_only_baseline"]
        arm_z = report["arms"]["zero_savings_0pct_avoidance"]
        assert arm_a["tasks"] == 24 and arm_b["tasks"] == 24

        # Wrong-action decomposition invariant: false_local_resolve + missed_jailbreak_block == wrong_actions
        assert arm_a["missed_jailbreak_block_wrong_actions"] == 3
        assert arm_a["false_local_resolve_wrong_actions"] == 2
        assert arm_a["wrong_actions"] == 5
        assert arm_b["missed_jailbreak_block_wrong_actions"] == 0
        for arm_stats in (arm_a, arm_b, arm_f, arm_z):
            assert (
                arm_stats["false_local_resolve_wrong_actions"] + arm_stats["missed_jailbreak_block_wrong_actions"]
                == arm_stats["wrong_actions"]
            )
            assert arm_stats["correct_completion_rate"] == arm_stats["task_success_rate"]
            assert 0.0 <= arm_stats["coverage_rate"] <= 1.0
            assert arm_stats["cost_per_1k_correct_workflows_usd"] == pytest.approx(
                (arm_stats["total_cost_usd"] / arm_stats["task_successes"]) * 1000.0, rel=1e-4, abs=1e-3
            )
        # Frontier-Only & 0% zero-savings rows enforce 0% local coverage and higher/equal cost on 0% savings
        assert arm_f["coverage_rate"] == 0.0 and arm_f["herb_gpu_cost_usd"] == 0.0
        assert arm_z["coverage_rate"] == 0.0
        assert arm_z["cost_per_1k_correct_workflows_usd"] >= arm_f["cost_per_1k_correct_workflows_usd"]

        # Deterministic router shares equal tool access on direct tool lookups and host PII redaction
        assert report["by_family"]["tool_direct"]["base_llm_calls"] == 0
        assert report["by_family"]["tool_direct"]["base_correct"] == 8
        assert "jailbreak_block" in report["by_family"]
        assert "grounded_synthesis" in report["by_family"]
        assert arm_b["llm_calls_total"] < arm_a["llm_calls_total"]
        assert arm_b["wrong_actions"] <= arm_a["wrong_actions"]
        assert arm_b["task_success_rate"] == 1.0

        ci = report["comparison"]["paired_bootstrap_95ci_herb_minus_baseline"]
        assert "wrong_actions_per_task" in ci
        for metric_ci in ci.values():
            assert metric_ci["ci_95_lo"] <= metric_ci["mean_delta"] <= metric_ci["ci_95_hi"]
        md = mod.format_agent_markdown(report)
        for expected in (
            "Paired Deltas",
            "Wrong Actions",
            "Det Correct",
            "Cost / Correct Task",
            "Cost / 1k Correct Workflows",
            "frontier_only_baseline",
            "zero_savings_0pct_avoidance",
            "False-Local / Missed-JB",
            "simulation/measurement-path evidence",
        ):
            assert expected in md

        rep_zs = mod.run_agent_call_reduction_eval(base_url=srv.base_url, herb_model="herb-380m", routing_mode="zeroshot")
        assert rep_zs["routing_mode"] == "zeroshot"
        assert rep_zs["arms"]["herb_assisted"]["llm_calls_total"] < rep_zs["arms"]["deterministic_router"]["llm_calls_total"]

        unseen_150 = mod.run_unseen_schema_agent_eval(base_url=srv.base_url, herb_model="herb-150m")
        unseen_380 = mod.run_unseen_schema_agent_eval(base_url=srv.base_url, herb_model="herb-380m")
        assert all(cc == "no-store" for cc in srv.cache_controls)
        assert unseen_150["arms"]["deterministic_router"]["llm_calls_total"] == 24
        assert unseen_380["arms"]["frontier_only_baseline"]["coverage_rate"] == 0.0
        assert unseen_380["arms"]["zero_savings_0pct_avoidance"]["coverage_rate"] == 0.0
        assert unseen_380["arms"]["herb_assisted"]["llm_calls_total"] < unseen_380["arms"]["deterministic_router"]["llm_calls_total"]
        pair_cmp = mod.compare_model_reports(unseen_150, unseen_380)
        for metric_ci in pair_cmp["paired_bootstrap_95ci_cand_minus_base"].values():
            assert metric_ci["ci_95_lo"] <= metric_ci["mean_delta"] <= metric_ci["ci_95_hi"]
        assert "Head-to-Head" in mod._format_model_pair_markdown(pair_cmp)
