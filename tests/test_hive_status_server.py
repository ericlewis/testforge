"""Unit tests for `scripts/hive_status_server.py` (dashboard static routes, Bearer auth, secret scrubbing, status & SSE)."""

from __future__ import annotations

import json
import sys
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import scripts.hive_status_server as hs
from scripts.hive_status_server import (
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
) -> tuple[HiveStatusServer, threading.Thread, str]:
    server = HiveStatusServer(
        ("127.0.0.1", 0),
        collector=collector,
        bearer_token=token,
        poll_interval_s=poll_interval_s,
        heartbeat_interval_s=heartbeat_interval_s,
        max_stream_events=max_stream_events,
        dashboard_dir=dashboard_dir,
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


if __name__ == "__main__":
    unittest.main()
