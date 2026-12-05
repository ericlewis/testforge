"""Unit tests for `scripts/hive_status_server.py` (dashboard static routes, Bearer auth, secret scrubbing, status & SSE)."""

from __future__ import annotations

import inspect
import json
import os
import sys
import tempfile
import threading
import time
import unittest
import urllib.error
import urllib.request
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest import mock

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import scripts.finops_cost_tracker as finops
import scripts.hive_status_server as hs
from scripts.hive_status_server import (
    DiagnosticsCache,
    FinOpsCache,
    HiveStatusCollector,
    HiveStatusServer,
    SparkGpuCache,
    _collect_diagnostics,
    sanitize_payload,
    scrub_text,
)


def _start_test_server(
    collector: HiveStatusCollector,
    *,
    token: str = "test-hive-bearer-secret",
    poll_interval_s: float = 0.05,
    heartbeat_interval_s: float = 0.1,
    max_stream_events: int | None = 3,
    dashboard_dir: Path | None = None,
    finops_cache: FinOpsCache | None = None,
    slo_receipt_path: Path | str | None = None,
    slo_stale_after_s: float = hs.SLO_STALE_AFTER_S,
) -> tuple[HiveStatusServer, threading.Thread, str]:
    server = HiveStatusServer(
        ("127.0.0.1", 0),
        collector=collector,
        bearer_token=token,
        poll_interval_s=poll_interval_s,
        heartbeat_interval_s=heartbeat_interval_s,
        max_stream_events=max_stream_events,
        dashboard_dir=dashboard_dir,
        finops_cache=finops_cache,
        slo_receipt_path=slo_receipt_path,
        slo_stale_after_s=slo_stale_after_s,
    )
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    host, port = server.server_address
    return server, thread, f"http://{host}:{port}"


class HiveStatusServerTests(unittest.TestCase):
    def test_fail_closed_requires_token_unless_dev_override(self) -> None:
        with self.assertRaises(ValueError):
            HiveStatusServer(
                ("127.0.0.1", 0),
                collector=HiveStatusCollector(
                    edge_health_fn=lambda: [],
                    spark_gpu_fn=lambda: {},
                    diagnostics_fn=lambda: {},
                ),
                bearer_token=None,
                allow_insecure_no_auth=False,
            )

    def test_spark_gpu_cache_excludes_bolt_nodes(self) -> None:
        cache = SparkGpuCache()
        node, entry = cache._probe_one("bolt-1")
        self.assertEqual(node, "bolt-1")
        self.assertEqual(entry["gpu_probe_status"], "excluded")
        self.assertIsNone(entry["gpu_util_pct"])

    def test_collect_diagnostics_reads_invariance_brier_v1_arms(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            arm_dir = root / "research" / "invariance_brier_v1" / "herb150m_arm0" / "arm0_ce_brier_05"
            arm_dir.mkdir(parents=True, exist_ok=True)
            (arm_dir / "invariance_o4_report.json").write_text(
                json.dumps(
                    {
                        "schema_version": "herb_invariance_o4_distill_report_v1",
                        "ablation_arm": "arm0_ce_brier_05",
                        "train_mode": "lora",
                        "model_path": "/tmp/herb-150m-v114",
                        "val_before": {"brier": 0.38, "ece": 0.11, "acc": 0.75},
                        "val_after": {"brier": 0.24, "ece": 0.04, "acc": 0.77},
                        "elapsed_s": 142.5,
                    }
                ),
                encoding="utf-8",
            )
            diag = _collect_diagnostics(bucket_root=root)
            d1 = diag["diagnostic_1"]
            self.assertEqual(d1["metrics"]["invariance_brier_arms_completed"], 1)
            self.assertEqual(d1["metrics"]["latest_brier"], 0.24)
            self.assertEqual(len(d1["invariance_brier_v1"]), 1)
            self.assertEqual(d1["invariance_brier_v1"][0]["arm"], "arm0_ce_brier_05")
            self.assertEqual(d1["invariance_brier_v1"][0]["model"], "herb-150m-v114")

    def test_sanitize_payload_scrubs_keys_and_inline_tokens(self) -> None:
        dirty = {
            "api_key": "super-secret",
            "hf_token": "hf_AbCdEfGhIjKlMnOpQrSt",
            "nested": {
                "authorization": "Bearer abcdefghijklmnop",
                "headline": "Exported HF_TOKEN=hf_1234567890abcdef and sk-proj-1234567890abcdef1234",
            },
        }
        clean = sanitize_payload(dirty)
        self.assertEqual(clean["api_key"], "[REDACTED]")
        self.assertEqual(clean["hf_token"], "[REDACTED]")
        self.assertEqual(clean["nested"]["authorization"], "[REDACTED]")
        self.assertNotIn("hf_1234567890abcdef", clean["nested"]["headline"])
        self.assertNotIn("sk-proj-1234567890abcdef1234", clean["nested"]["headline"])
        self.assertIn("[REDACTED]", clean["nested"]["headline"])
        self.assertEqual(scrub_text("Bearer mySecretToken12345"), "[REDACTED]")

    def test_static_dashboard_routes_csp_and_no_data_leak(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            dash_dir = Path(tmpdir)
            (dash_dir / "index.html").write_text(
                "<!doctype html><html><body><h1>TestForge Ops</h1></body></html>",
                encoding="utf-8",
            )
            (dash_dir / "styles.css").write_text("body { margin: 0; }", encoding="utf-8")

            collector = HiveStatusCollector(
                git_fn=lambda: {"branch": "main", "head": "abc1234def", "short_head": "abc1234", "subject": "ok"},
                vast_fn=lambda: [{"id": "63599999", "label": "secret-cluster-name", "status": "running", "gpu_name": "RTX", "num_gpus": 8, "dph_total": 12.5}],
                hf_fn=lambda: [],
                ops_fn=lambda: ([], []),
                edge_health_fn=lambda: [],
                spark_gpu_fn=lambda: {},
                diagnostics_fn=lambda: {},
            )
            server, thread, base = _start_test_server(collector, dashboard_dir=dash_dir)
            try:
                for route in ("/", "/ops"):
                    with urllib.request.urlopen(f"{base}{route}", timeout=3.0) as resp:
                        self.assertEqual(resp.status, 200)
                        self.assertIn("default-src 'self'", resp.headers.get("Content-Security-Policy", ""))
                        self.assertEqual(resp.headers.get("X-Content-Type-Options"), "nosniff")
                        self.assertEqual(resp.headers.get("Cache-Control"), "no-store")
                        html = resp.read().decode("utf-8")
                        self.assertIn("TestForge Ops", html)
                        self.assertNotIn("secret-cluster-name", html)
                        self.assertNotIn("test-hive-bearer-secret", html)

                with urllib.request.urlopen(f"{base}/ops/assets/styles.css", timeout=3.0) as resp:
                    self.assertEqual(resp.status, 200)
                    self.assertIn("text/css", resp.headers.get("Content-Type", ""))
                    self.assertEqual(resp.headers.get("X-Content-Type-Options"), "nosniff")

                with self.assertRaises(urllib.error.HTTPError) as ctx_trav:
                    urllib.request.urlopen(f"{base}/ops/assets/../secrets.env", timeout=3.0)
                self.assertEqual(ctx_trav.exception.code, 404)
            finally:
                server.shutdown_event.set()
                server.shutdown()
                server.server_close()
                thread.join(timeout=2.0)

    def test_bearer_auth_and_enriched_status_snapshot(self) -> None:
        collector = HiveStatusCollector(
            git_fn=lambda: {"branch": "main", "head": "abc1234def", "short_head": "abc1234", "subject": "ok"},
            vast_fn=lambda: [
                {
                    "id": "63599999",
                    "label": "cluster-z",
                    "status": "running",
                    "gpu_name": "RTX PRO 6000 S",
                    "num_gpus": 8,
                    "dph_total": 12.5,
                },
                {
                    "id": "kfih4amf4z50hf",
                    "label": "reserved-prod",
                    "status": "running",
                    "gpu_name": "H100",
                    "num_gpus": 8,
                    "dph_total": 25.0,
                },
            ],
            hf_fn=lambda: [
                {
                    "name": "herb-150m-rs",
                    "status": "running",
                    "model": "ericlewis/herb-150m",
                    "accelerator": "gpu",
                    "instance_type": "nvidia-l4",
                    "instance_size": "x1",
                    "min_replica": 1,
                    "max_replica": 5,
                    "ready_replica": 1,
                    "est_dph": 0.80,
                },
                {
                    "name": "herb-omni",
                    "status": "running",
                    "model": "ericlewis/herb-omni-fp8",
                    "accelerator": "gpu",
                    "instance_type": "nvidia-l4",
                    "instance_size": "x1",
                    "min_replica": 1,
                    "max_replica": 5,
                    "ready_replica": 1,
                    "est_dph": 0.80,
                },
                {
                    "name": "herb-omni-v3-rs",
                    "status": "running",
                    "model": "ericlewis/herb-omni-v3",
                    "accelerator": "gpu",
                    "instance_type": "nvidia-l4",
                    "instance_size": "x1",
                    "min_replica": 1,
                    "max_replica": 5,
                    "ready_replica": 1,
                    "est_dph": 0.80,
                },
            ],
            ops_fn=lambda: (
                [
                    {"node": "banana", "owner": "vp-perf", "note": "bench", "claimed_at": "2026-12-02T20:00:00Z"},
                    {"node": "bolt-1", "owner": "reserved", "note": "secret", "claimed_at": "2026-12-02T20:00:00Z"},
                ],
                [{"timestamp": "2026-12-02T20:50:00Z", "from": "coordinator", "to": "all", "headline": "All green hf_secretToken123456"}],
            ),
            edge_health_fn=lambda: [
                {"model": "herb-150m", "status": "ok", "http_status": 200, "rtt_ms": 41.2, "backend": "rust-candle", "checked_at": "2026-12-02T21:30:00Z"}
            ],
            spark_gpu_fn=lambda: {
                "banana": {
                    "gpu_util_pct": 97,
                    "vram_used_mb": 42100,
                    "vram_total_mb": 122880,
                    "gpu_checked_at": "2026-12-02T21:52:00Z",
                    "gpu_probe_status": "ok",
                }
            },
            diagnostics_fn=lambda: {
                "diagnostic_1": {"name": "Diagnostic 1", "status": "active", "owner": "vp-evals", "metrics": {}},
                "diagnostic_2": {"name": "Diagnostic 2", "status": "active", "owner": "vp-perf", "metrics": {"max_seq_len": 16384}},
            },
        )
        server, thread, base = _start_test_server(collector)
        try:
            with urllib.request.urlopen(f"{base}/health", timeout=3.0) as resp:
                self.assertEqual(resp.status, 200)
                self.assertEqual(json.loads(resp.read().decode("utf-8"))["status"], "ok")

            with self.assertRaises(urllib.error.HTTPError) as ctx:
                urllib.request.urlopen(f"{base}/v1/hive/status", timeout=3.0)
            self.assertEqual(ctx.exception.code, 401)

            bad_req = urllib.request.Request(
                f"{base}/v1/hive/status",
                headers={"Authorization": "Bearer wrong-token"},
            )
            with self.assertRaises(urllib.error.HTTPError) as ctx_bad:
                urllib.request.urlopen(bad_req, timeout=3.0)
            self.assertEqual(ctx_bad.exception.code, 401)

            good_req = urllib.request.Request(
                f"{base}/v1/hive/status",
                headers={"Authorization": "Bearer test-hive-bearer-secret"},
            )
            with urllib.request.urlopen(good_req, timeout=3.0) as resp:
                self.assertEqual(resp.status, 200)
                data = json.loads(resp.read().decode("utf-8"))

            self.assertEqual(data["schema_version"], "hive_status_v1")
            self.assertEqual(data["git"]["short_head"], "abc1234")
            self.assertEqual(data["fleet_spend"]["vast_dph"], 12.5)
            self.assertEqual(data["fleet_spend"]["hf_endpoints_dph"], 2.4)
            self.assertEqual(data["spend"]["gcp_hub_dph"], 0.07)
            self.assertEqual(data["spend"]["sparks_dph"], 0.0)
            self.assertEqual(data["spend"]["steady_state_dph"], 2.47)
            self.assertEqual(data["spend"]["total_dph"], 14.97)
            self.assertEqual(data["spend"]["vast_guardrails"]["max_total_dph"], 45.0)
            self.assertEqual(len(data["spend"]["optimization_hints"]), 1)
            self.assertEqual(data["sparks"]["active_claims"], 1)
            roster_by_node = {r["node"]: r for r in data["sparks"]["roster"]}
            self.assertEqual(len(roster_by_node), 8)
            self.assertEqual(roster_by_node["banana"]["status"], "claimed")
            self.assertEqual(roster_by_node["banana"]["gpu_util_pct"], 97)
            self.assertEqual(roster_by_node["banana"]["vram_used_mb"], 42100)
            self.assertEqual(roster_by_node["banana"]["gpu_probe_status"], "ok")
            self.assertEqual(roster_by_node["breeze"]["status"], "resident")
            self.assertNotIn("bolt-1", roster_by_node)
            self.assertEqual(data["edge_health"][0]["model"], "herb-150m")
            self.assertEqual(data["diagnostics"]["diagnostic_2"]["metrics"]["max_seq_len"], 16384)
            self.assertGreaterEqual(len(data["pod_activity"]), 2)
            self.assertGreaterEqual(len(data["benchmarks"]), 3)
            raw_json = json.dumps(data)
            self.assertNotIn("hf_secretToken123456", raw_json)
            self.assertNotIn("kfih4amf4z50hf", raw_json)
            self.assertNotIn("bolt-1", raw_json)
            self.assertIn("[REDACTED]", data["board_headlines"][0]["headline"])
        finally:
            server.shutdown_event.set()
            server.shutdown()
            server.server_close()
            thread.join(timeout=2.0)

    def test_sse_stream_emits_snapshot_delta_and_heartbeat(self) -> None:
        state = {"dph": 10.0, "calls": 0}

        def vast_fn() -> list[dict[str, object]]:
            state["calls"] += 1
            if state["calls"] >= 2:
                state["dph"] = 0.0
            return [
                {
                    "id": "63599999",
                    "label": "cluster-z",
                    "status": "running" if state["dph"] > 0 else "exited",
                    "gpu_name": "RTX PRO 6000 S",
                    "num_gpus": 8,
                    "dph_total": state["dph"],
                }
            ]

        collector = HiveStatusCollector(
            git_fn=lambda: {"branch": "main", "head": "abc1234", "short_head": "abc1234", "subject": "ok"},
            vast_fn=vast_fn,
            hf_fn=lambda: [],
            ops_fn=lambda: ([], []),
            edge_health_fn=lambda: [],
            spark_gpu_fn=lambda: {},
            diagnostics_fn=lambda: {},
        )
        server, thread, base = _start_test_server(
            collector,
            poll_interval_s=0.05,
            heartbeat_interval_s=0.06,
            max_stream_events=3,
        )
        try:
            req = urllib.request.Request(
                f"{base}/v1/hive/stream",
                headers={"Authorization": "Bearer test-hive-bearer-secret"},
            )
            with urllib.request.urlopen(req, timeout=5.0) as resp:
                self.assertEqual(resp.status, 200)
                self.assertIn("text/event-stream", resp.headers.get("Content-Type", ""))
                lines: list[str] = []
                while True:
                    line = resp.readline().decode("utf-8")
                    if not line:
                        break
                    lines.append(line)
                    joined = "".join(lines)
                    if (
                        "event: snapshot\n" in joined
                        and "event: delta\n" in joined
                        and "event: heartbeat\n" in joined
                    ):
                        break
                body = "".join(lines)

            self.assertIn("event: snapshot\n", body)
            self.assertIn("event: delta\n", body)
            self.assertIn("event: heartbeat\n", body)
        finally:
            server.shutdown_event.set()
            server.shutdown()
            server.server_close()
            thread.join(timeout=2.0)



    def test_collect_ops_board_reads_real_ops_board_layout(self) -> None:
        import os
        import tempfile
        import scripts.ops_board as ops_board

        with tempfile.TemporaryDirectory() as td:
            ops_dir = Path(td)
            ops_board.claim_node(ops_dir, node="banana", owner="vp-perf", note="Diag 2")
            (ops_dir / "claims" / "bolt-1.json").write_text(json.dumps({"node": "bolt-1", "owner": "teammate", "note": "secret"}), encoding="utf-8")
            ops_board.post_message(ops_dir, sender="coordinator", recipient="all", msg="hello hive")
            old_env = os.environ.get("TESTFORGE_OPS_DIR")
            os.environ["TESTFORGE_OPS_DIR"] = str(ops_dir)
            try:
                claims, headlines = hs._collect_ops_board(limit=5)
            finally:
                if old_env is None:
                    os.environ.pop("TESTFORGE_OPS_DIR", None)
                else:
                    os.environ["TESTFORGE_OPS_DIR"] = old_env
        self.assertEqual([c["node"] for c in claims], ["banana"])
        self.assertEqual(claims[0]["owner"], "vp-perf")
        self.assertTrue(claims[0]["claimed_at"])
        self.assertEqual(len(headlines), 1)
        self.assertEqual(headlines[0]["headline"], "hello hive")

    def test_api_finops_auth_60s_nonblocking_cache_and_schema(self) -> None:
        import time

        calls = {"n": 0}
        gate_release = threading.Event()

        def finops_fn() -> dict[str, object]:
            calls["n"] += 1
            if calls["n"] >= 2:
                # Simulate slow refresh that must not block stale callers.
                gate_release.wait(timeout=2.0)
            return finops.build_finops_report(
                ledger_spec=[
                    {
                        "campaign_id": "span_v5",
                        "label": "Span Evidence v5",
                        "cert_gates_passed": 6,
                        "cert_gates_total": 6,
                        "capability_delta_pp": 21.23,
                        "bucket_prefixes": ["research/span_lora_v1/"],
                        "runs": [
                            {"run_id": "vast_1", "provider": "vast", "settled_cost_usd": 60.0}
                        ],
                    }
                ],
                storage_source="none",
                vast_fn=lambda: [],
                hf_endpoints_fn=lambda: [
                    {"name": "herb-150m-rs", "status": "running", "instance_type": "nvidia-l4", "min_replica": 1, "ready_replica": 1}
                ],
                ops_claims_fn=lambda: [],
                bucket_objects_fn=lambda: [finops.StorageObject("research/span_lora_v1/adapter.safetensors", finops.GIB_BYTES)],
            )

        collector = HiveStatusCollector(
            git_fn=lambda: {"branch": "main", "head": "abc1234", "short_head": "abc1234", "subject": "ok"},
            vast_fn=lambda: [],
            hf_fn=lambda: [],
            ops_fn=lambda: ([], []),
            edge_health_fn=lambda: [],
            spark_gpu_fn=lambda: {},
            diagnostics_fn=lambda: {},
        )
        cache = FinOpsCache(finops_fn=finops_fn, ttl_s=0.08, initial_wait_s=2.0)
        server, thread, base = _start_test_server(collector, finops_cache=cache)
        try:
            with self.assertRaises(urllib.error.HTTPError) as ctx:
                urllib.request.urlopen(f"{base}/api/finops", timeout=3.0)
            self.assertEqual(ctx.exception.code, 401)

            req = urllib.request.Request(
                f"{base}/api/finops",
                headers={"Authorization": "Bearer test-hive-bearer-secret"},
            )
            with urllib.request.urlopen(req, timeout=3.0) as r1:
                self.assertEqual(r1.status, 200)
                d1 = json.loads(r1.read().decode("utf-8"))
            self.assertEqual(d1["schema_version"], "finops_ledger_v1")
            self.assertEqual(d1["cache"]["status"], "miss")
            self.assertFalse(d1["cache"]["cached"])
            self.assertEqual(d1["cache"]["ttl_s"], 0.08)
            self.assertEqual(calls["n"], 1)
            self.assertEqual(d1["provider_rates"]["quoted_steady_state"]["dph_usd"], 2.47)
            self.assertEqual(d1["campaign_efficiency"]["summary"]["blended_cost_per_cert_gate_usd"], 10.0)
            self.assertEqual(d1["bucket_storage"]["total_gib"], 1.0)

            with urllib.request.urlopen(req, timeout=3.0) as r2:
                d2 = json.loads(r2.read().decode("utf-8"))
            self.assertEqual(d2["cache"]["status"], "hit")
            self.assertTrue(d2["cache"]["cached"])
            self.assertEqual(calls["n"], 1)

            time.sleep(0.10)
            t0 = time.monotonic()
            with urllib.request.urlopen(req, timeout=3.0) as r3:
                d3 = json.loads(r3.read().decode("utf-8"))
            elapsed_ms = (time.monotonic() - t0) * 1000.0
            self.assertLess(elapsed_ms, 200.0)
            self.assertEqual(d3["cache"]["status"], "stale_refreshing")
            self.assertTrue(d3["cache"]["refreshing"])
            gate_release.set()
        finally:
            gate_release.set()
            server.shutdown_event.set()
            server.shutdown()
            server.server_close()
            thread.join(timeout=2.0)

    def test_api_finops_rate_limited_never_fabricates_zero_and_scrubs_secrets(self) -> None:
        fake_lin = "lin_" + "api_" + "FinOpsDummyToken1234567890"
        fake_hf = "hf_" + "FinOpsDummyTokenSecret987654"
        fake_vast_kv = "VAST_API_KEY=" + "dummy_vast_secret_xyz"

        def _rate_limited_report() -> dict[str, object]:
            return finops.build_finops_report(
                ledger_spec=[],
                storage_source="none",
                vast_fn=lambda: [],
                hf_endpoints_fn=lambda: (_ for _ in ()).throw(
                    RuntimeError(f"429 Too Many Requests {fake_hf}")
                ),
                ops_claims_fn=lambda: [
                    {"node": "bunny", "owner": "ops", "note": f"{fake_lin} {fake_vast_kv}"}
                ],
            )

        collector = HiveStatusCollector(
            git_fn=lambda: {"branch": "main", "head": "abc", "short_head": "abc", "subject": "ok"},
            vast_fn=lambda: [],
            hf_fn=lambda: [],
            ops_fn=lambda: ([], []),
            edge_health_fn=lambda: [],
            spark_gpu_fn=lambda: {},
            diagnostics_fn=lambda: {},
        )
        cache_partial = FinOpsCache(finops_fn=_rate_limited_report, ttl_s=60.0)
        server, thread, base = _start_test_server(collector, finops_cache=cache_partial)
        try:
            req = urllib.request.Request(
                f"{base}/api/finops",
                headers={"Authorization": "Bearer test-hive-bearer-secret"},
            )
            with urllib.request.urlopen(req, timeout=3.0) as resp:
                data = json.loads(resp.read().decode("utf-8"))

            obs = data["provider_rates"]["observed"]
            self.assertEqual(obs["status"], "partial")
            self.assertEqual(obs["providers"]["hf_endpoints"]["status"], "rate_limited")
            self.assertIsNone(obs["providers"]["hf_endpoints"]["observed_dph"])
            self.assertIsNone(obs["direct_observed_compute"]["dph_usd"])
            self.assertEqual(data["provider_rates"]["quoted_steady_state"]["dph_usd"], 2.47)

            raw_text = json.dumps(data)
            self.assertNotIn("FinOpsDummyToken1234567890", raw_text)
            self.assertNotIn("FinOpsDummyTokenSecret987654", raw_text)
            self.assertNotIn("dummy_vast_secret_xyz", raw_text)
            self.assertIn("[REDACTED]", raw_text)
        finally:
            server.shutdown_event.set()
            server.shutdown()
            server.server_close()
            thread.join(timeout=2.0)

        def _hard_exception_fn() -> dict[str, object]:
            raise RuntimeError(f"429 Too Many Requests with {fake_hf}")

        collector2 = HiveStatusCollector(
            git_fn=lambda: {"branch": "main", "head": "abc", "short_head": "abc", "subject": "ok"},
            vast_fn=lambda: [],
            hf_fn=lambda: [],
            ops_fn=lambda: ([], []),
            edge_health_fn=lambda: [],
            spark_gpu_fn=lambda: {},
            diagnostics_fn=lambda: {},
        )
        cache_err = FinOpsCache(finops_fn=_hard_exception_fn, ttl_s=60.0)
        server2, thread2, base2 = _start_test_server(collector2, finops_cache=cache_err)
        try:
            req2 = urllib.request.Request(
                f"{base2}/api/finops",
                headers={"Authorization": "Bearer test-hive-bearer-secret"},
            )
            with urllib.request.urlopen(req2, timeout=3.0) as resp2:
                d_err = json.loads(resp2.read().decode("utf-8"))
            self.assertEqual(d_err["provider_rates"]["observed"]["status"], "rate_limited")
            self.assertIsNone(d_err["provider_rates"]["observed"]["providers"]["vast"]["observed_dph"])
            self.assertIsNone(d_err["provider_rates"]["observed"]["providers"]["hf_endpoints"]["observed_dph"])
            self.assertIsNone(d_err["provider_rates"]["observed"]["direct_observed_compute"]["dph_usd"])
            self.assertNotIn("FinOpsDummyTokenSecret987654", json.dumps(d_err))
        finally:
            server2.shutdown_event.set()
            server2.shutdown()
            server2.server_close()
            thread2.join(timeout=2.0)

    def test_real_ops_dashboard_static_shell_exposes_finops_panel_with_zero_leaks(self) -> None:
        collector = HiveStatusCollector(
            git_fn=lambda: {"branch": "main", "head": "abc", "short_head": "abc", "subject": "ok"},
            vast_fn=lambda: [],
            hf_fn=lambda: [],
            ops_fn=lambda: ([], []),
            edge_health_fn=lambda: [],
            spark_gpu_fn=lambda: {},
            diagnostics_fn=lambda: {},
        )
        server, thread, base = _start_test_server(
            collector,
            finops_cache=FinOpsCache(finops_fn=lambda: finops.build_finops_report(ledger_spec=[], storage_source="none", allow_live=False)),
        )
        try:
            with urllib.request.urlopen(f"{base}/ops", timeout=3.0) as resp:
                html = resp.read().decode("utf-8")
            self.assertIn("finops-efficiency-panel", html)
            self.assertIn("finops-campaigns-body", html)
            self.assertIn("slo-pill", html)
            self.assertIn("slo-summary-row", html)
            self.assertNotIn("test-hive-bearer-secret", html)

            with urllib.request.urlopen(f"{base}/ops/assets/app.js", timeout=3.0) as resp_js:
                js_text = resp_js.read().decode("utf-8")
            self.assertIn("/api/finops", js_text)
            self.assertIn("/api/slo", js_text)
            self.assertIn("renderSloSummary", js_text)

            with urllib.request.urlopen(f"{base}/ops/assets/styles.css", timeout=3.0) as resp_css:
                css_text = resp_css.read().decode("utf-8")
            self.assertIn(".slo-strip", css_text)
        finally:
            server.shutdown_event.set()
            server.shutdown()
            server.server_close()
            thread.join(timeout=2.0)

    def _minimal_collector(self) -> HiveStatusCollector:
        return HiveStatusCollector(
            git_fn=lambda: {"branch": "main", "head": "abc", "short_head": "abc", "subject": "ok"},
            vast_fn=lambda: [],
            hf_fn=lambda: [],
            ops_fn=lambda: ([], []),
            edge_health_fn=lambda: [],
            spark_gpu_fn=lambda: {},
            diagnostics_fn=lambda: {},
        )

    def test_slo_endpoint_requires_bearer_auth(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            missing_receipt = Path(td) / "missing_slo.json"
            server, thread, base = _start_test_server(
                self._minimal_collector(),
                slo_receipt_path=missing_receipt,
            )
            try:
                with self.assertRaises(urllib.error.HTTPError) as ctx:
                    urllib.request.urlopen(f"{base}/api/slo", timeout=3.0)
                self.assertEqual(ctx.exception.code, 401)
                self.assertIn("Bearer", ctx.exception.headers.get("WWW-Authenticate", ""))
            finally:
                server.shutdown_event.set()
                server.shutdown()
                server.server_close()
                thread.join(timeout=2.0)

    def test_slo_endpoint_unconfigured_when_receipt_missing(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            missing_receipt = Path(td) / "fleet_slo_latest.json"
            server, thread, base = _start_test_server(
                self._minimal_collector(),
                slo_receipt_path=missing_receipt,
            )
            try:
                req = urllib.request.Request(
                    f"{base}/api/slo",
                    headers={"Authorization": "Bearer test-hive-bearer-secret"},
                )
                with urllib.request.urlopen(req, timeout=3.0) as resp:
                    self.assertEqual(resp.status, 200)
                    data = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(data["status"], "unconfigured")
                self.assertIsNone(data["ok"])
                self.assertFalse(data["stale"])
                self.assertIsNone(data["summary"])
                self.assertEqual(data["checks"], [])
                self.assertEqual(data["receipt_file"], "fleet_slo_latest.json")
            finally:
                server.shutdown_event.set()
                server.shutdown()
                server.server_close()
                thread.join(timeout=2.0)

    def test_slo_endpoint_fresh_receipt_and_zero_secret_leaks(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            receipt = Path(td) / "fleet_slo_latest.json"
            now_iso = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
            receipt.write_text(
                json.dumps(
                    {
                        "schema_version": "fleet_slo_report_v1",
                        "generated_at_utc": now_iso,
                        "ok": True,
                        "no_store": True,
                        "secret_env": "sk-FakeOpenAIKeyShouldNotLeak123456",
                        "summary": {"total": 2, "passed": 2, "failed": 0},
                        "checks": [
                            {
                                "name": "herb-150m",
                                "service": "herb-embed",
                                "model": "herb-150m",
                                "passed": True,
                                "status_code": 200,
                                "wall_ms": 14.2,
                                "infer_dur_ms": 3.75,
                                "slo_infer_ms": 20.0,
                                "detail": "ok hf_FakeSloTokenShouldScrub1234567890",
                                "failures": ["Authorization: Bearer FakeSloBearerSecret987654"],
                            },
                            {
                                "name": "linear-agents-health",
                                "service": "linear-agents",
                                "model": None,
                                "passed": True,
                                "status_code": 200,
                                "wall_ms": 9.1,
                                "detail": '{"ok":true}',
                                "failures": [],
                            },
                        ],
                    }
                ),
                encoding="utf-8",
            )
            server, thread, base = _start_test_server(
                self._minimal_collector(),
                slo_receipt_path=receipt,
            )
            try:
                req = urllib.request.Request(
                    f"{base}/api/slo",
                    headers={"Authorization": "Bearer test-hive-bearer-secret"},
                )
                with urllib.request.urlopen(req, timeout=3.0) as resp:
                    self.assertEqual(resp.status, 200)
                    raw_body = resp.read().decode("utf-8")
                    data = json.loads(raw_body)
                self.assertEqual(data["status"], "ok")
                self.assertTrue(data["ok"])
                self.assertTrue(data["receipt_ok"])
                self.assertFalse(data["stale"])
                self.assertEqual(data["summary"], {"total": 2, "passed": 2, "failed": 0})
                self.assertEqual(len(data["checks"]), 2)
                self.assertNotIn("hf_FakeSloTokenShouldScrub1234567890", raw_body)
                self.assertNotIn("FakeSloBearerSecret987654", raw_body)
                self.assertNotIn("sk-FakeOpenAIKeyShouldNotLeak123456", raw_body)
                self.assertNotIn("test-hive-bearer-secret", raw_body)
                self.assertNotIn(td, raw_body)
            finally:
                server.shutdown_event.set()
                server.shutdown()
                server.server_close()
                thread.join(timeout=2.0)

    def test_slo_endpoint_stale_over_30m_degraded_and_env_override(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            receipt = Path(td) / "slo_env_receipt.json"
            stale_iso = (datetime.now(timezone.utc) - timedelta(minutes=31)).strftime("%Y-%m-%dT%H:%M:%SZ")
            receipt.write_text(
                json.dumps(
                    {
                        "schema_version": "fleet_slo_report_v1",
                        "generated_at_utc": stale_iso,
                        "ok": True,
                        "summary": {"total": 1, "passed": 1, "failed": 0},
                        "checks": [
                            {
                                "name": "herb-380m",
                                "service": "herb-embed",
                                "model": "herb-380m",
                                "passed": True,
                                "status_code": 200,
                                "infer_dur_ms": 5.54,
                            }
                        ],
                    }
                ),
                encoding="utf-8",
            )
            with mock.patch.dict(os.environ, {hs.SLO_PATH_ENV_VAR: str(receipt)}, clear=False):
                server, thread, base = _start_test_server(self._minimal_collector())
                try:
                    req = urllib.request.Request(
                        f"{base}/api/slo",
                        headers={"Authorization": "Bearer test-hive-bearer-secret"},
                    )
                    with urllib.request.urlopen(req, timeout=3.0) as resp:
                        data = json.loads(resp.read().decode("utf-8"))
                    self.assertEqual(data["status"], "stale")
                    self.assertTrue(data["stale"])
                    self.assertFalse(data["ok"])
                    self.assertTrue(data["receipt_ok"])
                    self.assertGreater(data["age_s"], 1800.0)
                    self.assertEqual(data["summary"], {"total": 1, "passed": 1, "failed": 0})

                    # Fresh degraded receipt flips to degraded status.
                    fresh_iso = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
                    receipt.write_text(
                        json.dumps(
                            {
                                "schema_version": "fleet_slo_report_v1",
                                "generated_at_utc": fresh_iso,
                                "ok": False,
                                "summary": {"total": 1, "passed": 0, "failed": 1},
                                "checks": [{"name": "drive", "service": "drive", "passed": False, "status_code": 502}],
                            }
                        ),
                        encoding="utf-8",
                    )
                    with urllib.request.urlopen(req, timeout=3.0) as resp_deg:
                        deg = json.loads(resp_deg.read().decode("utf-8"))
                    self.assertEqual(deg["status"], "degraded")
                    self.assertFalse(deg["stale"])
                    self.assertFalse(deg["ok"])
                    self.assertFalse(deg["receipt_ok"])

                    # Corrupt JSON returns error safely without crashing handler.
                    receipt.write_text("{not-json", encoding="utf-8")
                    with urllib.request.urlopen(req, timeout=3.0) as resp_err:
                        err = json.loads(resp_err.read().decode("utf-8"))
                    self.assertEqual(err["status"], "error")
                    self.assertFalse(err["ok"])
                    self.assertIn("invalid_receipt", err["error"])
                finally:
                    server.shutdown_event.set()
                    server.shutdown()
                    server.server_close()
                    thread.join(timeout=2.0)

    def test_invariance_brier_scan_bounded_skips_heavy_dirs_and_handles_blocking_io_error(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            arm1 = root / "research" / "invariance_brier_v1" / "herb150m_arm1"
            arm2 = root / "research" / "invariance_brier_v1" / "herb150m_arm0" / "arm0_ce_only"
            skipped_export = arm1 / "hf_export"
            skipped_wise = arm1 / "wise_a50"
            too_deep = root / "research" / "invariance_brier_v1" / "a" / "b" / "c"
            for d in (arm1, arm2, skipped_export, skipped_wise, too_deep):
                d.mkdir(parents=True, exist_ok=True)
            for p, name in (
                (arm1 / "invariance_o4_report.json", "depth1"),
                (arm2 / "invariance_o4_report.json", "depth2"),
                (skipped_export / "invariance_o4_report.json", "skip_export"),
                (skipped_wise / "invariance_o4_report.json", "skip_wise"),
                (too_deep / "invariance_o4_report.json", "too_deep"),
            ):
                p.write_text(json.dumps({"ablation_arm": name, "model_path": "/tmp/m"}), encoding="utf-8")

            diag = _collect_diagnostics(bucket_root=root)
            arm_names = {a["arm"] for a in diag["diagnostic_1"]["invariance_brier_v1"]}
            self.assertEqual(arm_names, {"depth1", "depth2"})

            with mock.patch("scripts.hive_status_server.os.scandir", side_effect=BlockingIOError(11, "Resource temporarily unavailable")):
                degraded = _collect_diagnostics(bucket_root=root)
            self.assertEqual(degraded["diagnostic_1"]["invariance_brier_v1"], [])
            self.assertIn("diagnostic_2", degraded)

    def test_diagnostics_cache_nonblocking_and_preserves_last_good_on_error(self) -> None:
        allow_finish = threading.Event()
        calls = 0

        def _fake_diag() -> dict[str, object]:
            nonlocal calls
            calls += 1
            if calls == 1:
                allow_finish.wait(timeout=2.0)
                return {
                    "diagnostic_1": {"name": "D1", "status": "complete", "metrics": {"arms": 2}, "invariance_brier_v1": []},
                    "diagnostic_2": {"name": "D2", "status": "active", "metrics": {}},
                }
            raise BlockingIOError(11, "Resource temporarily unavailable")

        cache = DiagnosticsCache(diagnostics_fn=_fake_diag, ttl_s=0.05)
        t0 = time.monotonic()
        initial = cache.get()
        self.assertLess(time.monotonic() - t0, 0.25)
        self.assertEqual(initial["diagnostic_1"]["status"], "active")

        allow_finish.set()
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline:
            cur = cache.get()
            if cur["diagnostic_1"]["status"] == "complete":
                break
            time.sleep(0.02)
        self.assertEqual(cache.get()["diagnostic_1"]["status"], "complete")

        # Trigger a stale refresh that raises BlockingIOError; last good snapshot must be kept.
        time.sleep(0.08)
        _ = cache.get()
        time.sleep(0.05)
        after_err = cache.get()
        self.assertEqual(after_err["diagnostic_1"]["status"], "complete")
        self.assertEqual(after_err["diagnostic_1"]["metrics"]["arms"], 2)

    def test_default_build_finops_report_passes_only_supported_kwargs(self) -> None:
        captured_kwargs: dict[str, object] = {}
        sig_params = set(inspect.signature(finops.build_finops_report).parameters.keys())

        def _fake_build_finops_report(**kwargs: object) -> dict[str, object]:
            captured_kwargs.update(kwargs)
            unknown = set(kwargs.keys()) - sig_params
            if unknown:
                raise TypeError(f"Unexpected kwargs: {sorted(unknown)}")
            return {"schema_version": "finops_ledger_v1"}

        with mock.patch("scripts.finops_cost_tracker.build_finops_report", side_effect=_fake_build_finops_report):
            res = hs._default_build_finops_report()
        self.assertEqual(res["schema_version"], "finops_ledger_v1")
        self.assertTrue(set(captured_kwargs.keys()).issubset(sig_params))

    def test_sse_stream_survives_transient_collector_blocking_io_error(self) -> None:
        calls = 0

        def _flaky_diag() -> dict[str, object]:
            nonlocal calls
            calls += 1
            if calls == 2:
                raise BlockingIOError(11, "Resource temporarily unavailable")
            return {"diagnostic_1": {"call": calls}, "diagnostic_2": {}}

        collector = HiveStatusCollector(
            git_fn=lambda: {"branch": "main", "head": "abc", "short_head": "abc", "subject": "ok"},
            vast_fn=lambda: [],
            hf_fn=lambda: [],
            ops_fn=lambda: ([], []),
            edge_health_fn=lambda: [],
            spark_gpu_fn=lambda: {},
            diagnostics_fn=_flaky_diag,
        )
        server, thread, base = _start_test_server(
            collector,
            poll_interval_s=0.05,
            heartbeat_interval_s=0.06,
            max_stream_events=4,
        )
        try:
            req = urllib.request.Request(
                f"{base}/v1/hive/stream",
                headers={"Authorization": "Bearer test-hive-bearer-secret"},
            )
            lines: list[str] = []
            with urllib.request.urlopen(req, timeout=4.0) as resp:
                self.assertEqual(resp.status, 200)
                while True:
                    line = resp.readline().decode("utf-8")
                    if not line:
                        break
                    lines.append(line)
                    joined = "".join(lines)
                    if "event: snapshot\n" in joined and "event: delta\n" in joined:
                        break
            joined = "".join(lines)
            self.assertIn("event: snapshot\n", joined)
            self.assertIn("event: delta\n", joined)
            self.assertGreaterEqual(calls, 3)
        finally:
            server.shutdown_event.set()
            server.shutdown()
            server.server_close()
            thread.join(timeout=2.0)

    def test_default_monitoring_targets_exclude_delisted_herb_380m(self) -> None:
        self.assertNotIn("herb-380m-rs", hs.DEFAULT_HF_ENDPOINT_NAMES)
        self.assertEqual(hs.DEFAULT_HF_ENDPOINT_NAMES, ("herb-150m-rs", "herb-omni", "herb-omni-v3-rs"))
        self.assertNotIn("herb-380m", hs.EDGE_HEALTH_MODELS)
        self.assertEqual(hs.EDGE_HEALTH_MODELS, ("herb-150m", "herb-omni-v3", "herb-omni"))

    def test_finops_collect_bucket_storage_list_file_timeout_and_blocking_io(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            manifest = Path(td) / "MANIFEST.json"
            manifest.write_text("[]", encoding="utf-8")

            def _slow_parse(_path: Path) -> list[object]:
                time.sleep(1.5)
                return []

            t0 = time.monotonic()
            with mock.patch("scripts.finops_cost_tracker.parse_bucket_objects_from_file", side_effect=_slow_parse):
                res_timeout = finops.collect_bucket_storage(
                    storage_source="list-file",
                    bucket_list_file=manifest,
                    fuse_timeout_s=0.1,
                )
            elapsed = time.monotonic() - t0
            self.assertLess(elapsed, 0.6)
            self.assertEqual(res_timeout["status"], "unavailable")
            self.assertIn("Timed out", res_timeout.get("error") or "")

            with mock.patch(
                "scripts.finops_cost_tracker.parse_bucket_objects_from_file",
                side_effect=BlockingIOError(11, "Resource temporarily unavailable"),
            ):
                res_err = finops.collect_bucket_storage(
                    storage_source="list-file",
                    bucket_list_file=manifest,
                    fuse_timeout_s=0.5,
                )
            self.assertEqual(res_err["status"], "unavailable")
            self.assertIn("BlockingIOError", res_err.get("error") or "")


if __name__ == "__main__":
    unittest.main()
