"""Offline unit and mock-server E2E tests for deploy/herb_serve_rs/scripts/bench_perf.py."""

from __future__ import annotations

import http.server
import importlib.util
import json
import os
import stat
import sys
import threading
import time
from pathlib import Path
from typing import Any

import pytest

SCRIPT_PATH = Path(__file__).resolve().parent.parent / "deploy" / "herb_serve_rs" / "scripts" / "bench_perf.py"


def _load_bench_perf():
    spec = importlib.util.spec_from_file_location("bench_perf", SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["bench_perf"] = mod
    spec.loader.exec_module(mod)
    return mod


bp = _load_bench_perf()


# ---------------------------------------------------------------------------
# 1. Server-Timing & header parsing
# ---------------------------------------------------------------------------


def test_parse_server_timing_standard_herb_header() -> None:
    hdr = "parse;dur=0.42, decode;dur=0.05, media_pre;dur=0.00, media_enc;dur=0.00, infer;dur=6.78, total;dur=7.31"
    parsed = bp.parse_server_timing(hdr)
    assert parsed == {
        "parse": pytest.approx(0.42),
        "decode": pytest.approx(0.05),
        "media_pre": pytest.approx(0.0),
        "media_enc": pytest.approx(0.0),
        "infer": pytest.approx(6.78),
        "total": pytest.approx(7.31),
    }


def test_parse_server_timing_quoted_desc_and_multi_headers() -> None:
    headers = [
        'parse;desc="body, json";dur=25.5, decode;dur=0.10',
        'infer;desc="gpu batch";dur=4.20, total;dur=30.0',
        "malformed_no_dur, bad;dur=notanumber, nan_val;dur=nan",
    ]
    parsed = bp.parse_server_timing(headers)
    assert parsed["parse"] == pytest.approx(25.5)
    assert parsed["decode"] == pytest.approx(0.10)
    assert parsed["infer"] == pytest.approx(4.20)
    assert parsed["total"] == pytest.approx(30.0)
    assert "malformed_no_dur" not in parsed
    assert "bad" not in parsed
    assert "nan_val" not in parsed


def test_parse_server_timing_empty_and_none() -> None:
    assert bp.parse_server_timing(None) == {}
    assert bp.parse_server_timing("") == {}
    assert bp.parse_server_timing([]) == {}


def test_parse_float_header() -> None:
    assert bp.parse_float_header("12.34") == pytest.approx(12.34)
    assert bp.parse_float_header("  7 ") == pytest.approx(7.0)
    assert bp.parse_float_header(None) is None
    assert bp.parse_float_header("abc") is None
    assert bp.parse_float_header("inf") is None


# ---------------------------------------------------------------------------
# 2. Percentile math & aggregation
# ---------------------------------------------------------------------------


def test_percentile_math() -> None:
    assert bp.percentile([], 50) is None
    assert bp.percentile([42.0], 50) == pytest.approx(42.0)
    assert bp.percentile([42.0], 99) == pytest.approx(42.0)

    vals = [10.0, 20.0, 30.0, 40.0, 50.0]
    assert bp.percentile(vals, 0) == pytest.approx(10.0)
    assert bp.percentile(vals, 50) == pytest.approx(30.0)
    assert bp.percentile(vals, 75) == pytest.approx(40.0)
    assert bp.percentile(vals, 95) == pytest.approx(48.0)
    assert bp.percentile(vals, 100) == pytest.approx(50.0)

    summary = bp.summarize_ms(vals, include_p99=True)
    assert summary is not None
    assert summary["p50"] == pytest.approx(30.0)
    assert summary["p95"] == pytest.approx(48.0)
    assert summary["p99"] == pytest.approx(49.6)
    assert summary["min"] == pytest.approx(10.0)
    assert summary["max"] == pytest.approx(50.0)
    assert summary["mean"] == pytest.approx(30.0)


def test_aggregate_samples_parse_spike_rate() -> None:
    case = bp.build_suite_cases(["short"], model="herb-150m")[0]
    samples = [
        bp.SampleResult(ok=True, status=200, e2e_ms=10.0, upstream_ms=8.0, server_timing={"parse": 0.5, "infer": 5.0, "total": 6.0}),
        bp.SampleResult(ok=True, status=200, e2e_ms=12.0, upstream_ms=9.0, server_timing={"parse": 1.0, "infer": 6.0, "total": 7.5}),
        bp.SampleResult(ok=True, status=200, e2e_ms=48.0, upstream_ms=45.0, server_timing={"parse": 40.2, "infer": 5.5, "total": 46.0}),
        bp.SampleResult(ok=True, status=200, e2e_ms=11.0, upstream_ms=8.5, server_timing={"parse": 20.0, "infer": 5.0, "total": 25.5}),
        bp.SampleResult(ok=False, status=500, e2e_ms=5.0, error="HTTP 500: boom"),
    ]
    agg = bp.aggregate_samples(case, samples, wall_elapsed_s=0.5, concurrency=1, warmup=1)
    assert agg["ok_count"] == 4
    assert agg["error_count"] == 1
    assert agg["qps"] == pytest.approx(8.0)
    assert agg["x_herb_upstream_ms"]["min"] == pytest.approx(8.0)
    # Only strictly > 20.0ms counts as a parse spike (40.2 yes, 20.0 no) -> 1/4 = 0.25
    assert agg["server_timing"]["parse_spike_count"] == 1
    assert agg["server_timing"]["parse_spike_rate"] == pytest.approx(0.25)
    assert agg["server_timing"]["parse"]["max"] == pytest.approx(40.2)


# ---------------------------------------------------------------------------
# 3. Payload schemas across all built-in suites
# ---------------------------------------------------------------------------


def test_all_suites_payload_schemas() -> None:
    cases = bp.build_suite_cases(["all"], model="herb-omni-340m")
    names = [c.name for c in cases]
    assert names == [
        "short_1q_noul",
        "short_3q_mixed",
        "multi_q_10q_short",
        "multi_q_10q_med",
        "long_ctx_1q_1500",
        "long_ctx_1q_4000",
        "orders_ab_high_margin_o1",
        "orders_ab_high_margin_o2",
        "orders_ab_low_margin_o1",
        "orders_ab_low_margin_o2",
        "burst_c4",
        "burst_c8",
        "burst_c16",
    ]

    for c in cases:
        p = c.payload
        assert p["model"] == "herb-omni-340m"
        assert isinstance(p["state"], str) and len(p["state"]) > 10
        assert isinstance(p["questions"], dict) and len(p["questions"]) >= 1
        for qid, q in p["questions"].items():
            assert isinstance(qid, str) and qid
            qtype = q["type"]
            assert qtype in ("noul", "choice", "score")
            if qtype == "choice":
                assert isinstance(q["criteria"], dict) and len(q["criteria"]) >= 2
            elif qtype == "score":
                assert isinstance(q["criteria"], list) and len(q["criteria"]) >= 2

    by_name = {c.name: c for c in cases}
    # short_3q_mixed has noul + choice + score
    qtypes = {q["type"] for q in by_name["short_3q_mixed"].payload["questions"].values()}
    assert qtypes == {"noul", "choice", "score"}

    # multi_q has 10 questions each
    assert len(by_name["multi_q_10q_short"].payload["questions"]) == 10
    assert len(by_name["multi_q_10q_med"].payload["questions"]) == 10
    assert len(by_name["multi_q_10q_med"].payload["state"].split()) > 1800

    # long_ctx headers & lengths
    assert by_name["long_ctx_1q_1500"].headers.get("TypeSafe-Danger-Zone-Long-Context") == "true"
    assert by_name["long_ctx_1q_4000"].headers.get("TypeSafe-Danger-Zone-Long-Context") == "true"
    assert len(by_name["long_ctx_1q_4000"].payload["state"].split()) > len(
        by_name["long_ctx_1q_1500"].payload["state"].split()
    )

    # orders_ab
    assert by_name["orders_ab_high_margin_o1"].payload["orders"] == 1
    assert by_name["orders_ab_high_margin_o2"].payload["orders"] == 2
    assert by_name["orders_ab_low_margin_o1"].payload["orders"] == 1
    assert by_name["orders_ab_low_margin_o2"].payload["orders"] == 2

    # burst concurrencies
    assert by_name["burst_c4"].concurrency_override == 4
    assert by_name["burst_c8"].concurrency_override == 8
    assert by_name["burst_c16"].concurrency_override == 16


def test_unknown_suite_raises() -> None:
    with pytest.raises(ValueError, match="Unknown suite"):
        bp.build_suite_cases(["nonexistent"], model="herb-150m")


# ---------------------------------------------------------------------------
# 4. Mock HTTP server E2E (live mode + local binary mode)
# ---------------------------------------------------------------------------


class _MockHerbState:
    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.request_count = 0
        self.seen_headers: list[dict[str, str]] = []
        self.fail_every: int = 0


def _start_mock_server(state: _MockHerbState) -> tuple[http.server.ThreadingHTTPServer, threading.Thread, str]:
    class Handler(http.server.BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def do_GET(self) -> None:
            if self.path == "/health":
                body = b'{"status":"ok"}'
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            self.send_response(404)
            self.send_header("Content-Length", "0")
            self.end_headers()

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length)
            payload = json.loads(raw.decode("utf-8"))
            with state.lock:
                state.request_count += 1
                idx = state.request_count
                state.seen_headers.append({k.lower(): v for k, v in self.headers.items()})

            if state.fail_every and idx % state.fail_every == 0:
                err_body = b'{"detail":"simulated failure"}'
                self.send_response(500)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(err_body)))
                self.end_headers()
                self.wfile.write(err_body)
                return

            orders = payload.get("orders", 1)
            parse_ms = 25.0 if (idx % 4 == 0) else 0.4
            infer_ms = 2.0 * orders
            total_ms = parse_ms + infer_ms + 0.1

            answers: dict[str, Any] = {}
            for qid, q in payload.get("questions", {}).items():
                qt = q["type"]
                if qt == "noul":
                    answers[qid] = {"type": "noul", "noul": 0.91}
                elif qt == "choice":
                    first_key = next(iter(q["criteria"].keys()))
                    answers[qid] = {
                        "type": "choice",
                        "choice": first_key,
                        "confidence": 0.94 if orders == 2 else 0.89,
                        "probabilities": {first_key: 0.94},
                    }
                else:
                    answers[qid] = {"type": "score", "score": 0.75, "confidence": 0.85, "legend": [], "probabilities": []}

            resp_bytes = json.dumps(
                {
                    "model": payload.get("model", "herb-150m"),
                    "answers": answers,
                    "usage": {"input_tokens": 64, "output_tokens": 0},
                }
            ).encode("utf-8")

            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(resp_bytes)))
            self.send_header("X-Herb-Upstream-Ms", f"{total_ms + 0.5:.2f}")
            self.send_header(
                "Server-Timing",
                f"parse;dur={parse_ms:.2f}, decode;dur=0.05, media_pre;dur=0.00, media_enc;dur=0.00, infer;dur={infer_ms:.2f}, total;dur={total_ms:.2f}",
            )
            self.end_headers()
            self.wfile.write(resp_bytes)

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, thread, f"http://127.0.0.1:{port}/v1/systemone"


def test_live_mode_e2e_with_mock_server(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    state = _MockHerbState()
    server, thread, url = _start_mock_server(state)
    out_file = tmp_path / "receipt.json"
    secret_token = "sk-test-never-leak-12345"
    try:
        rc = bp.main(
            [
                "--url",
                url,
                "--model",
                "herb-150m",
                "--suite",
                "short,orders_ab,burst",
                "--burst-concurrencies",
                "2,4",
                "--no-store",
                "--requests",
                "4",
                "--warmup",
                "1",
                "--api-key",
                secret_token,
                "--out",
                str(out_file),
            ]
        )
        assert rc == 0
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2.0)

    stdout = capsys.readouterr().out
    assert secret_token not in stdout
    receipt_text = out_file.read_text(encoding="utf-8")
    assert secret_token not in receipt_text

    receipt = json.loads(receipt_text)
    assert receipt["meta"]["mode"] == "live"
    assert receipt["meta"]["no_store"] is True
    assert len(receipt["results"]) == 8  # 2 short + 4 orders_ab + 2 burst

    # Verify headers reached mock server
    assert all(h.get("cache-control") == "no-store" for h in state.seen_headers)
    assert all(h.get("authorization") == f"Bearer {secret_token}" for h in state.seen_headers)

    # Verify Server-Timing & X-Herb-Upstream-Ms parsed and markdown rendered
    assert "### Latency & Throughput" in stdout
    assert "### Server-Timing Breakdown" in stdout
    assert "### Orders A/B" in stdout
    for r in receipt["results"]:
        assert r["error_count"] == 0
        assert r["qps"] > 0
        assert r["e2e_ms"]["p50"] >= 0
        assert r["x_herb_upstream_ms"]["p50"] > 0
        assert "infer" in r["server_timing"]
        assert r["server_timing"]["parse_spike_rate"] is not None


def test_local_binary_mode_e2e(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    """Spawn a tiny stdlib Python fake herb-serve script via --binary and verify lifecycle + cold_start_ms."""
    fake_bin = tmp_path / "fake_herb_serve.py"
    fake_bin.write_text(
        """#!/usr/bin/env python3
import argparse, http.server, json, sys

p = argparse.ArgumentParser()
p.add_argument("--host", default="127.0.0.1")
p.add_argument("--port", type=int, required=True)
p.add_argument("--model-dir", default="")
p.add_argument("--default-orders", type=int, default=1)
p.add_argument("--orders-margin", type=float, default=0.0)
args, _ = p.parse_known_args()

class H(http.server.BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    def log_message(self, *a): return
    def do_GET(self):
        if self.path == "/health":
            b = b'{"status":"ok"}'
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(b)))
            self.end_headers()
            self.wfile.write(b)
            return
        self.send_response(404); self.end_headers()
    def do_POST(self):
        n = int(self.headers.get("Content-Length", "0"))
        body = json.loads(self.rfile.read(n).decode())
        ans = {k: {"type": "noul", "noul": 0.8} for k in body.get("questions", {})}
        b = json.dumps({"model": body.get("model", "herb-150m"), "answers": ans, "usage": {"input_tokens": 16, "output_tokens": 0}}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(b)))
        self.send_header("Server-Timing", "parse;dur=0.20, decode;dur=0.01, media_pre;dur=0.00, media_enc;dur=0.00, infer;dur=1.50, total;dur=1.80")
        self.end_headers()
        self.wfile.write(b)

srv = http.server.ThreadingHTTPServer((args.host, args.port), H)
srv.serve_forever()
""",
        encoding="utf-8",
    )
    fake_bin.chmod(fake_bin.stat().st_mode | stat.S_IXUSR)

    # Mock nvidia-smi collection to be deterministic offline
    monkeypatch.setattr(
        bp,
        "collect_gpu_vram",
        lambda pid=None: {
            "gpus": [{"name": "Mock GPU", "memory_used_mib": 1024, "memory_total_mib": 16384}],
            "process_vram_mib": 512,
        },
    )

    out_file = tmp_path / "local_receipt.json"
    rc = bp.main(
        [
            "--binary",
            str(fake_bin),
            "--model-dir",
            "/tmp/fake-model",
            "--default-orders",
            "2",
            "--orders-margin",
            "2.0",
            "--suite",
            "short",
            "--requests",
            "3",
            "--warmup",
            "1",
            "--startup-timeout",
            "15",
            "--out",
            str(out_file),
        ]
    )
    assert rc == 0
    stdout = capsys.readouterr().out
    assert "Cold Start" in stdout
    assert "Mock GPU" in stdout

    receipt = json.loads(out_file.read_text(encoding="utf-8"))
    assert receipt["meta"]["mode"] == "local_binary"
    assert receipt["meta"]["cold_start_ms"] > 0
    assert receipt["meta"]["gpu_vram"]["process_vram_mib"] == 512
    assert len(receipt["results"]) == 2
    assert all(r["error_count"] == 0 for r in receipt["results"])


# ---------------------------------------------------------------------------
# 5. --compare diff output
# ---------------------------------------------------------------------------


def test_compare_mode_diff_math_and_markdown(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    baseline = {
        "schema_version": "1.0",
        "meta": {"model": "herb-150m", "url": "https://herb.ericlewis.ai/v1/systemone", "timestamp_utc": "2026-12-01T00:00:00Z"},
        "results": [
            {
                "suite": "short",
                "name": "short_1q_noul",
                "qps": 50.0,
                "e2e_ms": {"p50": 20.0, "p95": 40.0, "p99": 50.0, "min": 15.0, "max": 55.0},
            },
            {
                "suite": "burst",
                "name": "burst_c8",
                "qps": 200.0,
                "e2e_ms": {"p50": 40.0, "p95": 80.0, "p99": 100.0, "min": 20.0, "max": 120.0},
            },
        ],
    }
    candidate = {
        "schema_version": "1.0",
        "meta": {"model": "herb-150m", "url": "https://herb.ericlewis.ai/v1/systemone", "timestamp_utc": "2026-12-01T01:00:00Z"},
        "results": [
            {
                "suite": "short",
                "name": "short_1q_noul",
                "qps": 100.0,
                "e2e_ms": {"p50": 10.0, "p95": 20.0, "p99": 25.0, "min": 8.0, "max": 28.0},
            },
            {
                "suite": "burst",
                "name": "burst_c8",
                "qps": 300.0,
                "e2e_ms": {"p50": 25.0, "p95": 50.0, "p99": 60.0, "min": 15.0, "max": 70.0},
            },
        ],
    }
    b_path = tmp_path / "base.json"
    c_path = tmp_path / "cand.json"
    out_diff = tmp_path / "diff.json"
    b_path.write_text(json.dumps(baseline), encoding="utf-8")
    c_path.write_text(json.dumps(candidate), encoding="utf-8")

    rc = bp.main(["--compare", str(b_path), str(c_path), "--out", str(out_diff)])
    assert rc == 0
    stdout = capsys.readouterr().out
    assert "## Benchmark Comparison (Baseline vs Candidate)" in stdout
    assert "speedup_x" in stdout
    assert "delta_ms" in stdout
    assert "delta_pct" in stdout
    assert "2.00x" in stdout
    assert "-10.00" in stdout
    assert "-50.0%" in stdout

    diff = json.loads(out_diff.read_text(encoding="utf-8"))
    row0 = diff["comparisons"][0]
    assert row0["name"] == "short_1q_noul"
    assert row0["e2e_p50"]["delta_ms"] == pytest.approx(-10.0)
    assert row0["e2e_p50"]["delta_pct"] == pytest.approx(-50.0)
    assert row0["e2e_p50"]["speedup_x"] == pytest.approx(2.0)
    assert row0["qps"]["speedup_x"] == pytest.approx(2.0)


# ---------------------------------------------------------------------------
# 6. Skewed-option, CUDA BF16 suite, & queue+coalesce vs gpu_infer breakdown
# ---------------------------------------------------------------------------


def test_skewed_and_cuda_bf16_suites_schemas() -> None:
    skewed = bp.build_suite_cases(["skewed"], model="herb-omni-340m")
    assert [c.name for c in skewed] == ["skewed_options_200_3"]
    crit = skewed[0].payload["questions"]["policy_match"]["criteria"]
    word_counts = sorted(len(v.split()) for v in crit.values())
    assert word_counts[:3] == [3, 3, 3]
    assert word_counts[3] >= 140

    bf16_cases = bp.build_suite_cases(["cuda_bf16"], model="herb-omni-340m")
    assert [c.name for c in bf16_cases] == [
        "short_1q_noul",
        "mixed_32pass",
        "skewed_options_200_3",
        "multi_box_2q",
    ]
    by_name = {c.name: c for c in bf16_cases}
    assert len(by_name["mixed_32pass"].payload["questions"]) == 32
    box_case = by_name["multi_box_2q"]
    assert box_case.headers.get("TypeSafe-Danger-Zone-Images") == "true"
    assert list(box_case.payload["questions"].keys()) == ["box_primary", "box_secondary"]
    assert all(q["type"] == "box" for q in box_case.payload["questions"].values())
    assert box_case.payload["assets"]["img"]["format"] == "png"


def test_server_timing_queue_coalesce_vs_gpu_infer() -> None:
    case = bp.build_suite_cases(["skewed"], model="herb-omni-340m")[0]
    samples = [
        bp.SampleResult(
            ok=True,
            status=200,
            e2e_ms=6.5,
            server_timing=bp.parse_server_timing(
                "parse;dur=0.20, decode;dur=0.05, queue;dur=0.80, coalesce;dur=0.40, infer;dur=4.20, total;dur=5.65"
            ),
        ),
        bp.SampleResult(
            ok=True,
            status=200,
            e2e_ms=8.0,
            server_timing=bp.parse_server_timing(
                "parse;dur=0.25, decode;dur=0.05, queue;dur=1.20, coalesce;dur=0.60, infer;dur=5.00, total;dur=7.10"
            ),
        ),
    ]
    agg = bp.aggregate_samples(case, samples, wall_elapsed_s=0.1, concurrency=4, warmup=0)
    st = agg["server_timing"]
    assert st["queue_coalesce"]["p50"] == pytest.approx(1.5)
    assert st["gpu_infer"]["p50"] == pytest.approx(3.1)
    md = bp.format_report_markdown({"meta": {"mode": "local_binary", "model": "herb-omni"}, "results": [agg]})
    assert "queue+coalesce" in md
    assert "gpu_infer" in md


def test_cuda_bf16_rejects_parity_fixture_and_forwards_flags(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    fixture_dir = tmp_path / "fixture"
    fixture_dir.mkdir()
    (fixture_dir / "config.json").write_text(json.dumps({"num_hidden_layers": 4, "hidden_size": 64}), encoding="utf-8")
    with pytest.raises(ValueError, match="parity fixture"):
        bp.main(["--binary", "/bin/true", "--model-dir", str(fixture_dir), "--cuda-bf16"])

    prod_dir = tmp_path / "prod_ckpt"
    prod_dir.mkdir()
    (prod_dir / "config.json").write_text(json.dumps({"num_hidden_layers": 24, "hidden_size": 1024}), encoding="utf-8")

    fake_bin = tmp_path / "fake_cuda_serve.py"
    args_log = tmp_path / "args.json"
    fake_bin.write_text(
        f"""#!/usr/bin/env python3
import argparse, http.server, json, sys
Path = __import__("pathlib").Path
Path({str(args_log)!r}).write_text(json.dumps(sys.argv[1:]))
p = argparse.ArgumentParser()
p.add_argument("--host", default="127.0.0.1")
p.add_argument("--port", type=int, required=True)
args, _ = p.parse_known_args()
class H(http.server.BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    def log_message(self, *a): return
    def do_GET(self):
        b = b'{{"status":"ok"}}'
        self.send_response(200); self.send_header("Content-Length", str(len(b))); self.end_headers(); self.wfile.write(b)
    def do_POST(self):
        n = int(self.headers.get("Content-Length", "0"))
        body = json.loads(self.rfile.read(n).decode())
        ans = {{}}
        for k, q in body.get("questions", {{}}).items():
            qt = q["type"]
            if qt == "box":
                ans[k] = {{"type": "box", "box": {{"top": 0.1, "bottom": 0.9, "left": 0.1, "right": 0.9}}, "confidence": 0.9}}
            elif qt == "choice":
                first = next(iter(q["criteria"].keys()))
                ans[k] = {{"type": "choice", "choice": first, "confidence": 0.9, "probabilities": {{first: 0.9}}}}
            else:
                ans[k] = {{"type": "noul", "noul": 0.8}}
        b = json.dumps({{"model": body.get("model", "herb-omni"), "answers": ans, "usage": {{"input_tokens": 32, "output_tokens": 0}}}}).encode()
        self.send_response(200)
        self.send_header("Content-Length", str(len(b)))
        self.send_header("Server-Timing", "parse;dur=0.10, decode;dur=0.05, media_pre;dur=0.20, media_enc;dur=0.50, queue;dur=0.30, coalesce;dur=0.20, infer;dur=2.50, total;dur=3.35")
        self.end_headers(); self.wfile.write(b)
http.server.ThreadingHTTPServer((args.host, args.port), H).serve_forever()
""",
        encoding="utf-8",
    )
    fake_bin.chmod(fake_bin.stat().st_mode | stat.S_IXUSR)
    monkeypatch.setattr(bp, "collect_gpu_vram", lambda pid=None: None)

    out_file = tmp_path / "bf16_receipt.json"
    rc = bp.main(
        [
            "--binary",
            str(fake_bin),
            "--model-dir",
            str(prod_dir),
            "--cuda-bf16",
            "--requests",
            "2",
            "--warmup",
            "0",
            "--out",
            str(out_file),
        ]
    )
    assert rc == 0
    cli_args = json.loads(args_log.read_text(encoding="utf-8"))
    assert "--device" in cli_args and cli_args[cli_args.index("--device") + 1] == "cuda"
    assert "--dtype" in cli_args and cli_args[cli_args.index("--dtype") + 1] == "bf16"

    receipt = json.loads(out_file.read_text(encoding="utf-8"))
    assert receipt["meta"]["cuda_bf16"] is True
    assert receipt["meta"]["device"] == "cuda"
    assert receipt["meta"]["dtype"] == "bf16"
    assert [r["name"] for r in receipt["results"]] == [
        "short_1q_noul",
        "mixed_32pass",
        "skewed_options_200_3",
        "multi_box_2q",
    ]
    assert all(r["error_count"] == 0 for r in receipt["results"])
