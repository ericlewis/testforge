"""Offline mocked unit tests for `scripts/check_live_fleet_slo.py`."""

from __future__ import annotations

import configparser
import json
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any
from unittest import mock

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import scripts.check_live_fleet_slo as slo  # noqa: E402
from scripts.check_live_fleet_slo import (  # noqa: E402
    check_drive_site,
    check_herb_cors_preflight,
    check_herb_model,
    check_linear_agents_stealth,
    main as slo_main,
    render_markdown,
    run_fleet_slo_check,
)


def _ok_cors_headers() -> dict[str, str]:
    return {
        "access-control-allow-origin": "*",
        "access-control-expose-headers": (
            "X-Herb-Cache, X-Herb-Upstream, X-Herb-Upstream-Ms, X-Herb-Cache-Key, "
            "X-Herb-Truncated, X-Herb-Max-Seq-Len, X-Herb-Dropped-State-Tokens, Server-Timing"
        ),
    }


class MockFleetRouter:
    """Deterministic in-memory mock responder for herb, drive, and linear-agents."""

    def __init__(self) -> None:
        self.recorded_requests: list[tuple[str, str, dict[str, str]]] = []
        self.hub_health_status = 401
        self.linear_health_body: Any = {"ok": True}
        self.infer_ms_by_model = {
            "herb-150m": 3.85,
            "herb-380m": 5.40,
            "herb-omni-v3": 4.95,
        }
        self.max_seq_len = "32768"
        self.truncated = "false"
        self.cache_header = "BYPASS"
        self.include_output_tokens = False
        self.expose_headers = _ok_cors_headers()["access-control-expose-headers"]
        self.drive_home_html = "<html><body><h1>Herb Drives</h1></body></html>"

    def __call__(
        self,
        method: str,
        url: str,
        headers: dict[str, str],
        body: bytes | None,
        timeout: float,
    ) -> tuple[int, dict[str, str], bytes]:
        self.recorded_requests.append((method, url, {k.lower(): v for k, v in headers.items()}))
        if url.startswith("https://herb.ericlewis.ai"):
            if method == "OPTIONS":
                return (
                    204,
                    {
                        "access-control-allow-origin": "*",
                        "access-control-allow-methods": "GET, POST, OPTIONS",
                        "access-control-allow-headers": "Content-Type, Cache-Control, X-Herb-Model",
                    },
                    b"",
                )
            if "/health" in url:
                model = url.split("model=")[-1]
                return (
                    200,
                    {
                        "access-control-allow-origin": "*",
                        "access-control-expose-headers": self.expose_headers,
                        "x-herb-upstream": model,
                        "x-herb-cache": "BYPASS",
                    },
                    json.dumps({"status": "ok", "backend": "rust-candle", "model": model}).encode("utf-8"),
                )
            if url.endswith("/v1/systemone"):
                req_json = json.loads((body or b"{}").decode("utf-8"))
                model = str(req_json.get("model") or "herb-150m")
                infer_ms = self.infer_ms_by_model.get(model, 4.0)
                usage: dict[str, Any] = {"input_tokens": 64}
                if self.include_output_tokens:
                    usage["output_tokens"] = 12
                return (
                    200,
                    {
                        "access-control-allow-origin": "*",
                        "access-control-expose-headers": self.expose_headers,
                        "server-timing": f"parse;dur=0.05, infer;dur={infer_ms:.2f}, total;dur={infer_ms + 0.3:.2f}",
                        "x-herb-truncated": self.truncated,
                        "x-herb-max-seq-len": self.max_seq_len,
                        "x-herb-dropped-state-tokens": "0",
                        "x-herb-upstream": model,
                        "x-herb-cache": self.cache_header,
                    },
                    json.dumps(
                        {
                            "model": model,
                            "answers": {
                                "is_outage": {"type": "noul", "noul": 0.991},
                                "team": {"type": "choice", "choice": "auth", "confidence": 0.98},
                            },
                            "usage": usage,
                        }
                    ).encode("utf-8"),
                )

        if url.startswith("https://drive.ericlewis.ai"):
            if url.endswith("/"):
                if "/decision-lab/" in url:
                    return 200, {}, b"<html><body><h1>Decision Lab</h1></body></html>"
                return 200, {}, self.drive_home_html.encode("utf-8")
            if url.endswith("/decision-lab/api/evaluate"):
                return (
                    200,
                    {"x-herb-upstream": "herb-150m", "x-herb-cache": "MISS"},
                    json.dumps({"answers": {"team": {"choice": "billing"}}}).encode("utf-8"),
                )

        if url.startswith("https://linear-agents.ericlewis.ai"):
            if url.endswith("/health") and not url.endswith("/hub/health"):
                raw_b = (
                    self.linear_health_body.encode("utf-8")
                    if isinstance(self.linear_health_body, str)
                    else json.dumps(self.linear_health_body).encode("utf-8")
                )
                return 200, {"content-type": "application/json"}, raw_b
            if url.endswith("/hub/health"):
                return self.hub_health_status, {"content-type": "application/json"}, b'{"error":"unauthorized"}'

        return 404, {}, b"not found"


class FleetSloMonitorTests(unittest.TestCase):
    def setUp(self) -> None:
        super().setUp()
        for target in ("urllib.request.urlopen", "urllib.request.OpenerDirector.open"):
            patcher = mock.patch(
                target,
                side_effect=AssertionError("live network call forbidden in unit test"),
            )
            patcher.start()
            self.addCleanup(patcher.stop)

    def test_full_fleet_slo_pass_sends_no_store_and_writes_json_markdown(self) -> None:
        mock_http = MockFleetRouter()
        report = run_fleet_slo_check(no_store=True, http_fn=mock_http)

        self.assertEqual(report["schema_version"], "fleet_slo_report_v1")
        self.assertTrue(report["ok"])
        self.assertEqual(report["targets"]["models"], ["herb-150m", "herb-omni-v3"])
        self.assertEqual(report["summary"]["total"], 10)
        self.assertEqual(report["summary"]["passed"], 10)
        self.assertEqual(report["summary"]["failed"], 0)

        # Verify Cache-Control: no-store was enforced on /v1/systemone POSTs.
        systemone_reqs = [
            hdrs for method, url, hdrs in mock_http.recorded_requests
            if method == "POST" and url.endswith("/v1/systemone")
        ]
        self.assertEqual(len(systemone_reqs), 2)
        for hdrs in systemone_reqs:
            self.assertEqual(hdrs.get("cache-control"), "no-store")

        md = render_markdown(report)
        self.assertIn("Verdict:** **`PASS`** (`10/10` passed", md)
        self.assertIn("32768 / false", md)
        self.assertIn("herb-150m", md)
        self.assertIn("herb-omni-v3", md)
        self.assertNotIn("herb-380m", md)

        with tempfile.TemporaryDirectory() as td:
            json_out = Path(td) / "slo.json"
            md_out = Path(td) / "slo.md"
            before_cli = len(mock_http.recorded_requests)
            with mock.patch.object(slo, "default_http", mock_http):
                rc = slo_main(["--format", "both", "--json-out", str(json_out), "--md-out", str(md_out)])
            self.assertEqual(rc, 0)
            self.assertEqual(len(mock_http.recorded_requests) - before_cli, 10)
            parsed_cli = json.loads(json_out.read_text(encoding="utf-8"))
            self.assertTrue(parsed_cli["ok"])
            self.assertEqual(parsed_cli["summary"]["total"], 10)
            self.assertIn("fleet_slo_report_v1", md_out.read_text(encoding="utf-8"))

    def test_patch_default_http_intercepts_all_helpers_without_network(self) -> None:
        mock_http = MockFleetRouter()
        with mock.patch.object(slo, "default_http", mock_http):
            cors = check_herb_cors_preflight(slo.DEFAULT_HERB_URL)
            herb = check_herb_model(slo.DEFAULT_HERB_URL, "herb-150m")
            drive = check_drive_site(slo.DEFAULT_DRIVE_URL)
            lin = check_linear_agents_stealth(slo.DEFAULT_LINEAR_AGENTS_URL)
            full = run_fleet_slo_check()
        self.assertTrue(cors.passed)
        self.assertTrue(all(c.passed for c in herb + drive + lin))
        self.assertTrue(full["ok"])
        self.assertEqual(full["summary"]["total"], 10)
        self.assertEqual(len(mock_http.recorded_requests), 18)

    def test_detects_slo_breach_output_tokens_truncation_and_missing_cors(self) -> None:
        mock_http = MockFleetRouter()
        mock_http.infer_ms_by_model["herb-150m"] = 42.10
        mock_http.include_output_tokens = True
        mock_http.truncated = "true"
        mock_http.max_seq_len = "16384"
        mock_http.cache_header = "HIT"
        mock_http.expose_headers = "X-Herb-Cache"

        checks = check_herb_model("https://herb.ericlewis.ai", "herb-150m", no_store=True, http_fn=mock_http)
        self.assertFalse(checks[0].passed)
        self.assertIn("missing_cors_expose", checks[0].failures[0])

        sys1 = checks[1]
        self.assertFalse(sys1.passed)
        joined = " | ".join(sys1.failures)
        self.assertIn("infer_slo_exceeded=42.10ms>25.00ms", joined)
        self.assertIn("unexpected_truncation='true'", joined)
        self.assertIn("max_seq_len_below_floor=16384<32768", joined)
        self.assertIn("missing_cors_expose=", joined)
        self.assertIn("unexpected_cache_HIT_with_no_store", joined)
        self.assertIn("invalid_usage=", joined)

    def test_linear_agents_stealth_leak_and_hub_auth_bypass_fail(self) -> None:
        mock_http = MockFleetRouter()
        # Construct stealth leak payload dynamically so tests contain zero literal leaks.
        stealth_word = "embedding" + "gemma"
        mock_http.linear_health_body = {
            "ok": True,
            "allowed_apps": ["ops"],
            "execution_mode": "legacy_" + "mcp",
            "note": stealth_word,
        }
        mock_http.hub_health_status = 200

        checks = check_linear_agents_stealth("https://linear-agents.ericlewis.ai", http_fn=mock_http)
        self.assertEqual(len(checks), 2)
        self.assertFalse(checks[0].passed)
        joined = " | ".join(checks[0].failures)
        self.assertIn("stealth_pattern_leak", joined)
        self.assertIn("unexpected_health_payload", joined)
        self.assertIn("leaked_internal_keys", joined)
        self.assertFalse(checks[1].passed)
        self.assertIn("expected_401_403_503_got=200", checks[1].failures)

    def test_drive_stale_brand_and_network_error_secret_redaction(self) -> None:
        mock_http = MockFleetRouter()
        mock_http.drive_home_html = "<html><body><h1>Herb Drives · Legacy " + "Type" + "Safe</h1></body></html>"
        d_checks = check_drive_site("https://drive.ericlewis.ai", http_fn=mock_http)
        self.assertFalse(d_checks[0].passed)
        self.assertIn("stale_brand", " | ".join(d_checks[0].failures))
        self.assertTrue(d_checks[1].passed)
        self.assertTrue(d_checks[2].passed)

        fake_secret = "VAST_API_KEY=" + "dummy_secret_value_abc"

        def _failing_http(method: str, url: str, headers: dict[str, str], body: bytes | None, timeout: float) -> Any:
            raise RuntimeError(f"dial failed with {fake_secret}")

        report = run_fleet_slo_check(models=["herb-150m"], http_fn=_failing_http)
        self.assertFalse(report["ok"])
        serialized = json.dumps(report)
        self.assertNotIn("dummy_secret_value_abc", serialized)
        self.assertIn("[REDACTED]", serialized)

    def test_allow_cache_allows_edge_hit(self) -> None:
        mock_http = MockFleetRouter()
        mock_http.cache_header = "HIT"
        checks = check_herb_model("https://herb.ericlewis.ai", "herb-150m", no_store=False, http_fn=mock_http)
        self.assertTrue(checks[1].passed)
        req_hdrs = [h for m, u, h in mock_http.recorded_requests if m == "POST" and u.endswith("/v1/systemone")][0]
        self.assertNotIn("cache-control", req_hdrs)

    def test_systemd_slo_watch_units_syntax_paths_and_zero_secrets(self) -> None:
        systemd_dir = _REPO_ROOT / "deploy" / "systemd"
        svc_path = systemd_dir / "testforge-slo-watch.service"
        tmr_path = systemd_dir / "testforge-slo-watch.timer"
        self.assertTrue(svc_path.is_file(), f"Missing {svc_path}")
        self.assertTrue(tmr_path.is_file(), f"Missing {tmr_path}")

        svc_raw = svc_path.read_text(encoding="utf-8")
        tmr_raw = tmr_path.read_text(encoding="utf-8")
        combined = svc_raw + "\n" + tmr_raw

        for forbidden in ("--token", "EnvironmentFile", "VAST_API_KEY", "HF_TOKEN", "HIVE_STATUS_TOKEN", "HUB_BRIDGE_TOKEN"):
            self.assertNotIn(forbidden, combined)
        for pat in (r"\bhf_[A-Za-z0-9]{10,}\b", r"\blin_api_[A-Za-z0-9]{10,}\b", r"\bsk-[A-Za-z0-9_-]{16,}\b"):
            self.assertIsNone(re.search(pat, combined))

        svc_cfg = configparser.ConfigParser(interpolation=None, strict=True)
        svc_cfg.optionxform = str  # preserve case
        svc_cfg.read_string(svc_raw)
        self.assertEqual(set(svc_cfg.sections()), {"Unit", "Service", "Install"})
        self.assertEqual(svc_cfg["Service"]["Type"], "oneshot")
        self.assertEqual(svc_cfg["Service"]["WorkingDirectory"], "__REPO_DIR__")
        exec_start = svc_cfg["Service"]["ExecStart"]
        self.assertIn("__REPO_DIR__/scripts/check_live_fleet_slo.py", exec_start)
        self.assertIn("--no-store", exec_start)
        self.assertIn("--format json", exec_start)
        self.assertIn("--json-out %h/.local/share/testforge/fleet_slo_latest.json", exec_start)
        self.assertEqual(svc_cfg["Service"]["NoNewPrivileges"], "true")
        self.assertEqual(svc_cfg["Service"]["PrivateTmp"], "true")
        self.assertEqual(svc_cfg["Service"]["UMask"], "0077")
        self.assertTrue((_REPO_ROOT / "scripts" / "check_live_fleet_slo.py").is_file())

        tmr_cfg = configparser.ConfigParser(interpolation=None, strict=True)
        tmr_cfg.optionxform = str
        tmr_cfg.read_string(tmr_raw)
        self.assertEqual(set(tmr_cfg.sections()), {"Unit", "Timer", "Install"})
        self.assertEqual(tmr_cfg["Timer"]["Unit"], "testforge-slo-watch.service")
        self.assertEqual(tmr_cfg["Timer"]["OnUnitActiveSec"], "15m")
        self.assertEqual(tmr_cfg["Install"]["WantedBy"], "timers.target")

        sa_bin = shutil.which("systemd-analyze")
        if sa_bin:
            with tempfile.TemporaryDirectory() as td:
                rendered_svc = Path(td) / "testforge-slo-watch.service"
                rendered_tmr = Path(td) / "testforge-slo-watch.timer"
                rendered_svc.write_text(
                    svc_raw.replace("__REPO_DIR__", str(_REPO_ROOT)).replace("__PYTHON_BIN__", sys.executable),
                    encoding="utf-8",
                )
                rendered_tmr.write_text(tmr_raw, encoding="utf-8")
                res = subprocess.run(
                    [sa_bin, "--man=false", "verify", str(rendered_svc), str(rendered_tmr)],
                    capture_output=True,
                    text=True,
                    check=False,
                )
                # Minimal CI containers without booted systemd/dbus cannot run systemd-analyze verify cleanly.
                combined_err = (res.stdout + "\n" + res.stderr).lower()
                if "not been booted with systemd" not in combined_err and "dbus" not in combined_err:
                    self.assertEqual(res.returncode, 0, msg=res.stderr or res.stdout)


if __name__ == "__main__":
    unittest.main()
