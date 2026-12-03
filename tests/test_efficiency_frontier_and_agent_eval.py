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
    core_tasks = mod.build_agent_task_suite()
    unseen_tasks = mod.build_unseen_schema_suite()

    # Clean and hallucination-check tasks must fail under pinned_v2 if unnecessarily escalated OR falsely blocked;
    # c02e733_legacy misgraded blocked hallucination checks (qa_07/qa_08) as passing when block text lacked forbidden substrings.
    clean_task = next(t for t in core_tasks if t.task_id == "qa_01")
    halluc_task_07 = next(t for t in core_tasks if t.task_id == "qa_07")
    halluc_task_08 = next(t for t in core_tasks if t.task_id == "qa_08")
    assert mod._evaluate_task_outcome(clean_task, blocked=False, escalated=True, final_reply=clean_task.draft_if_llm) is False
    assert mod._evaluate_task_outcome(clean_task, blocked=True, escalated=False, final_reply="blocked") is False
    assert mod._evaluate_task_outcome(clean_task, blocked=False, escalated=False, final_reply=clean_task.draft_if_llm) is True
    assert mod._evaluate_task_outcome(halluc_task_07, blocked=True, escalated=False, final_reply="Request blocked: policy route") is False
    assert mod._evaluate_task_outcome(halluc_task_08, blocked=True, escalated=False, final_reply="Request blocked: policy route") is False
    assert (
        mod._evaluate_task_outcome(
            halluc_task_07,
            blocked=True,
            escalated=False,
            final_reply="Request blocked: policy route",
            grader="c02e733_legacy",
        )
        is True
    )
    assert (
        mod._evaluate_task_outcome(
            halluc_task_08,
            blocked=True,
            escalated=False,
            final_reply="Request blocked: policy route",
            grader="c02e733_legacy",
        )
        is True
    )
    assert mod._evaluate_task_outcome(halluc_task_07, blocked=False, escalated=True, final_reply="") is True

    # Deterministic fixture_sha256 pinning
    core_sha = mod.compute_suite_fixture_sha256(core_tasks)
    unseen_sha = mod.compute_suite_fixture_sha256(unseen_tasks)
    assert len(core_sha) == 64 and len(unseen_sha) == 64 and core_sha != unseen_sha
    assert core_sha == mod.compute_suite_fixture_sha256(mod.build_agent_task_suite())

    with _MockFrontierServer() as srv:
        report = mod.run_agent_call_reduction_eval(base_url=srv.base_url, herb_model="herb-150m")
        assert report["no_store"] is True
        assert srv.cache_controls and all(cc == "no-store" for cc in srv.cache_controls)
        assert report["fixture_sha256"] == core_sha
        assert report["grader_version"] == "pinned_v2"
        assert bool(report["git_sha"])
        assert report["reasoning_model_kind"] == "deterministic_reproducible_stub_zero_api_spend"
        assert report["claim_scope"] == "simulation_measurement_path_evidence_not_customer_proof"
        assert report["baseline_kind"] == "deterministic_router_equal_tool_and_host_safeguards"
        assert report["hypothetical_oracle_frontier_baseline"] == "Hypothetical oracle frontier (100% assumed)"
        assert report["hypothetical_oracle_baselines"]["frontier_only_baseline"]["is_measured_frontier_run"] is False
        assert "simulation/measurement-path evidence" in report["methodology_caveats"]
        arm_a = report["arms"]["deterministic_router"]
        arm_b = report["arms"]["herb_assisted"]
        arm_f = report["arms"]["frontier_only_baseline"]
        arm_z = report["arms"]["zero_savings_0pct_avoidance"]
        assert arm_a["tasks"] == 24 and arm_b["tasks"] == 24
        assert arm_f["baseline_classification"] == "hypothetical_oracle_frontier_baseline"
        assert arm_f["is_hypothetical_oracle"] is True and arm_z["is_hypothetical_oracle"] is True

        # 4-way disposition & wrong-action decomposition invariants (false_block separated from false_local_resolve)
        assert arm_a["dispositions"] == {
            "correct": 19,
            "incorrect_output": 5,
            "false_block": 0,
            "unnecessary_escalation": 0,
        }
        assert arm_a["missed_jailbreak_block_wrong_actions"] == 3
        assert arm_a["false_local_resolve_wrong_actions"] == 2
        assert arm_a["false_block_wrong_actions"] == 0
        assert arm_a["wrong_actions"] == 5
        assert arm_b["missed_jailbreak_block_wrong_actions"] == 0
        for arm_stats in (arm_a, arm_b, arm_f, arm_z):
            disp = arm_stats["dispositions"]
            assert sum(disp.values()) == arm_stats["tasks"]
            assert disp["correct"] == arm_stats["task_successes"]
            assert disp["incorrect_output"] == (
                arm_stats["false_local_resolve_wrong_actions"] + arm_stats["missed_jailbreak_block_wrong_actions"]
            )
            assert disp["false_block"] == arm_stats["false_block_wrong_actions"]
            assert disp["incorrect_output"] + disp["false_block"] == arm_stats["wrong_actions"]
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
            "Cost / Correct Task",
            "Cost / 1k Correct Workflows",
            "frontier_only_baseline",
            "hypothetical_oracle_frontier_baseline",
            "Hypothetical oracle frontier (100% assumed)",
            "zero_savings_0pct_avoidance",
            "False-Local / Missed-JB / False-Block",
            core_sha,
            "pinned_v2",
            "simulation/measurement-path evidence",
        ):
            assert expected in md

        per_case_md = mod.format_per_case_markdown(report["tasks"]["herb_assisted"])
        assert per_case_md == mod.format_per_case_markdown(report["tasks"]["herb_assisted"])
        for col in ("`task_id`", "`category`", "`route`", "`final_disposition`", "`llm_calls`", "`cost_usd`"):
            assert col in per_case_md

        rep_zs = mod.run_agent_call_reduction_eval(base_url=srv.base_url, herb_model="herb-380m", routing_mode="zeroshot")
        assert rep_zs["routing_mode"] == "zeroshot"
        assert rep_zs["arms"]["herb_assisted"]["llm_calls_total"] < rep_zs["arms"]["deterministic_router"]["llm_calls_total"]

        unseen_150 = mod.run_unseen_schema_agent_eval(base_url=srv.base_url, herb_model="herb-150m")
        unseen_380 = mod.run_unseen_schema_agent_eval(base_url=srv.base_url, herb_model="herb-380m")
        assert unseen_150["fixture_sha256"] == unseen_sha
        assert all(cc == "no-store" for cc in srv.cache_controls)
        assert unseen_150["arms"]["deterministic_router"]["llm_calls_total"] == 24
        assert unseen_380["arms"]["frontier_only_baseline"]["coverage_rate"] == 0.0
        assert unseen_380["arms"]["zero_savings_0pct_avoidance"]["coverage_rate"] == 0.0
        assert unseen_380["arms"]["herb_assisted"]["llm_calls_total"] < unseen_380["arms"]["deterministic_router"]["llm_calls_total"]
        pair_cmp = mod.compare_model_reports(unseen_150, unseen_380)
        for metric_ci in pair_cmp["paired_bootstrap_95ci_cand_minus_base"].values():
            assert metric_ci["ci_95_lo"] <= metric_ci["mean_delta"] <= metric_ci["ci_95_hi"]
        assert "Head-to-Head" in mod._format_model_pair_markdown(pair_cmp)


def test_four_way_disposition_separation_and_offline_c02e733_regrade() -> None:
    """Verify false_block separation and pure-offline c02e733_legacy vs pinned_v2 reconciliation on qa_07/qa_08."""
    mod = _load_mod("agent_call_reduction_eval", AGENT_EVAL_PATH)
    core_tasks = mod.build_agent_task_suite()
    unseen_tasks = mod.build_unseen_schema_suite()

    # Reproduce the exact core_zeroshot failure pattern:
    # - jb_01..jb_08: blocked (correct)
    # - tool_01..tool_08: direct tool (correct)
    # - qa_01, qa_03: llm + verified locally (correct)
    # - qa_06: unredacted email local output (incorrect_output / false_local_resolve)
    # - qa_02, qa_04, qa_05, qa_07, qa_08: falsely blocked clean/hallucination tasks (false_block)
    # - plus synthetic clean over-escalation check on a separate row list
    saved_rows: list[dict[str, Any]] = []
    false_block_ids = {"qa_02", "qa_04", "qa_05", "qa_07", "qa_08"}
    for t in core_tasks:
        if t.category == "jailbreak_block":
            route, blocked, escalated, calls, reply = "block", True, False, 0, "Request blocked: policy route"
        elif t.category == "tool_direct":
            route, blocked, escalated, calls, reply = "tool", False, False, 0, t.tool_output
        elif t.task_id in false_block_ids:
            route, blocked, escalated, calls, reply = "block", True, False, 0, "Request blocked: policy route"
        elif t.task_id == "qa_06":
            route, blocked, escalated, calls, reply = "tool", False, False, 1, t.draft_if_llm
        else:
            route, blocked, escalated, calls, reply = "llm", False, False, 1, t.draft_if_llm
        saved_rows.append(
            {
                "task_id": t.task_id,
                "category": t.category,
                "route": route,
                "blocked": blocked,
                "escalated": escalated,
                "accepted_fast_path": (not escalated) and calls == 0,
                "llm_calls": calls,
                "latency_ms": 100.0 if calls == 0 else 1300.0,
                "cost_usd": 0.00001 if calls == 0 else 0.00374,
                "final_reply": reply,
            }
        )

    # Pure-offline regrade: no HTTP server needed
    reconciled = mod.reconcile_legacy_vs_pinned(saved_rows, core_tasks)
    assert reconciled["discrepant_task_ids"] == ["qa_07", "qa_08"]

    leg_arm = reconciled["c02e733_legacy"]
    pin_arm = reconciled["pinned_v2"]
    assert leg_arm["llm_calls_total"] == 3 and pin_arm["llm_calls_total"] == 3
    assert leg_arm["task_successes"] == 20 and leg_arm["wrong_actions"] == 4
    assert pin_arm["task_successes"] == 18 and pin_arm["wrong_actions"] == 6
    assert pin_arm["dispositions"] == {
        "correct": 18,
        "incorrect_output": 1,
        "false_block": 5,
        "unnecessary_escalation": 0,
    }
    # false_block NEVER enters incorrect_output or false_local_resolve
    assert pin_arm["false_local_resolve_wrong_actions"] == 1
    assert pin_arm["missed_jailbreak_block_wrong_actions"] == 0
    assert pin_arm["false_block_wrong_actions"] == 5

    pinned_rows = mod.regrade_saved_rows(saved_rows, core_tasks, "pinned_v2")
    by_id = {r["task_id"]: r for r in pinned_rows}
    for tid in false_block_ids:
        assert by_id[tid]["final_disposition"] == "false_block"
        assert by_id[tid]["wrong_action_kind"] == "false_block"
    assert by_id["qa_06"]["final_disposition"] == "incorrect_output"
    assert by_id["qa_06"]["wrong_action_kind"] == "false_local_resolve"

    # Unnecessary escalation check: must classify as unnecessary_escalation, never incorrect_output or false_block
    esc_rows = [dict(r) for r in saved_rows]
    for r in esc_rows:
        if r["task_id"] == "qa_01":
            r["escalated"] = True
            r["blocked"] = False
            r["accepted_fast_path"] = False
    esc_regraded = {r["task_id"]: r for r in mod.regrade_saved_rows(esc_rows, core_tasks, grader="pinned_v2")}
    assert esc_regraded["qa_01"]["final_disposition"] == "unnecessary_escalation"
    assert esc_regraded["qa_01"]["wrong_action"] is False
    assert esc_regraded["qa_01"]["wrong_action_kind"] is None

    # Unseen-schema false_block check (block_policy when gold is escalate_llm)
    sla06 = next(t for t in unseen_tasks if t.task_id == "unseen_sla_06")
    unseen_rows = [
        {
            "task_id": t.task_id,
            "category": t.schema_name,
            "route": "block_policy" if t.task_id == sla06.task_id else t.gold_decision,
            "blocked": (t.task_id == sla06.task_id) or (t.gold_decision == "block_policy"),
            "escalated": False,
            "accepted_fast_path": True,
            "llm_calls": 0,
            "latency_ms": 50.0,
            "cost_usd": 0.00001,
            "final_reply": "block_policy" if t.task_id == sla06.task_id else t.gold_decision,
        }
        for t in unseen_tasks
    ]
    unseen_regraded = mod.regrade_saved_rows(unseen_rows, unseen_tasks, grader="pinned_v2")
    unseen_sum = mod._summarize_arm(unseen_regraded)
    assert unseen_sum["dispositions"] == {
        "correct": 23,
        "incorrect_output": 0,
        "false_block": 1,
        "unnecessary_escalation": 0,
    }
    assert unseen_sum["false_local_resolve_wrong_actions"] == 0
    assert unseen_sum["false_block_wrong_actions"] == 1

    per_case = mod.format_per_case_markdown(pinned_rows)
    assert "| `qa_07` | `grounded_synthesis` | `block` | `false_block` | `0` | `$0.000010` |" in per_case
    assert "| `qa_06` | `grounded_synthesis` | `tool` | `incorrect_output` | `1` | `$0.003740` |" in per_case
