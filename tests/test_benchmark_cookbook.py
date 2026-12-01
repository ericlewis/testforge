"""Tests for the zero-dependency live latency & foil benchmark cookbook."""

from __future__ import annotations

import http.server
import importlib.util
import json
import sys
import threading
import unittest
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
BENCH_PATH = REPO_ROOT / "examples" / "benchmark_systemone_latency.py"
OPENAPI_PATH = REPO_ROOT / "docs" / "openapi_systemone.json"


def _load_bench_mod():
    spec = importlib.util.spec_from_file_location("benchmark_systemone_latency", BENCH_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["benchmark_systemone_latency"] = mod
    spec.loader.exec_module(mod)
    return mod


class _MockBenchServer:
    def __init__(self, emit_stale_output_tokens: bool = False) -> None:
        self.emit_stale = emit_stale_output_tokens
        parent = self

        class Handler(http.server.BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                return

            def do_POST(self) -> None:  # noqa: N802
                length = int(self.headers.get("Content-Length", "0"))
                payload = json.loads(self.rfile.read(length).decode("utf-8"))
                usage: dict[str, Any] = {"input_tokens": 55}
                if parent.emit_stale:
                    usage["output_tokens"] = 0
                resp = json.dumps(
                    {
                        "model": payload["model"],
                        "answers": {},
                        "usage": usage,
                    }
                ).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header(
                    "Server-Timing",
                    "parse;dur=0.02, decode;dur=0.00, media_pre;dur=0.00, "
                    "media_enc;dur=0.00, queue;dur=0.03, infer;dur=3.97, total;dur=4.19",
                )
                self.send_header("X-Herb-Upstream", "herb-150m")
                self.send_header("X-Herb-Cache", "BYPASS")
                self.send_header("Content-Length", str(len(resp)))
                self.end_headers()
                self.wfile.write(resp)

        self.server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)

    @property
    def base_url(self) -> str:
        host, port = self.server.server_address
        return f"http://{host}:{port}"

    def __enter__(self) -> "_MockBenchServer":
        self.thread.start()
        return self

    def __exit__(self, *args: Any) -> None:
        self.server.shutdown()
        self.server.server_close()


class BenchmarkCookbookTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.mod = _load_bench_mod()

    def test_benchmark_payloads_match_openapi_schema(self) -> None:
        import jsonschema
        from referencing import Registry, Resource
        from referencing.jsonschema import DRAFT202012

        spec = json.loads(OPENAPI_PATH.read_text(encoding="utf-8"))
        root_uri = "https://herb.ericlewis.ai/docs/openapi.json"
        registry = Registry().with_resource(
            root_uri, Resource.from_contents(spec, default_specification=DRAFT202012)
        )
        req_val = jsonschema.Draft202012Validator(
            {"$ref": f"{root_uri}#/components/schemas/SystemOneRequest"}, registry=registry
        )
        cases = self.mod.build_benchmark_cases("herb-150m")
        self.assertEqual(set(cases.keys()), {"router_1q", "span_pii", "span_ner", "span_hallucination"})
        for case_id, payload in cases.items():
            with self.subTest(case=case_id):
                req_val.validate(payload)

    def test_run_benchmark_and_markdown_table(self) -> None:
        with _MockBenchServer() as srv:
            report = self.mod.run_benchmark(base_url=srv.base_url, runs=3, warmup=1)
            self.assertEqual(report["model"], "herb-150m")
            self.assertEqual(report["cases"]["router_1q"]["infer_p50_ms"], 3.97)
            self.assertEqual(report["cases"]["span_pii"]["generated_tokens"], 0)
            self.assertGreater(report["cases"]["span_pii"]["speedup_vs_9b"], 5000.0)
            md = self.mod.format_markdown_table(report)
            self.assertIn("3.97 ms", md)
            self.assertIn("clairic-flash", md)

    def test_rejects_stale_output_tokens_in_response(self) -> None:
        with _MockBenchServer(emit_stale_output_tokens=True) as srv:
            with self.assertRaises(AssertionError):
                self.mod.run_benchmark(base_url=srv.base_url, runs=1, warmup=0)


if __name__ == "__main__":
    unittest.main()
