"""Unit tests for 1,500-pair exact repeatability test harness."""

from __future__ import annotations

import json
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

import eval_repeatability_1500 as rep  # noqa: E402


def test_generate_repeatability_cases_balanced_kinds() -> None:
    cases = rep.generate_repeatability_cases(1500, seed=20261202)
    assert len(cases) == 1500
    counts = {"noul": 0, "choice": 0, "score": 0}
    for c in cases:
        counts[c["kind"]] += 1
    assert counts == {"noul": 500, "choice": 500, "score": 500}


def test_run_model_repeatability_detects_zero_and_nonzero_flips() -> None:
    call_counter = {"n": 0}
    lock = threading.Lock()

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:  # noqa: N802
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            qspec = body["questions"]["q"]
            qtype = qspec["type"]
            with lock:
                call_counter["n"] += 1
                idx = call_counter["n"]

            if body["model"] == "herb-flaky" and qtype == "noul":
                p_true = 0.55 if idx % 2 == 1 else 0.45
                ans = {"type": "noul", "noul": p_true}
            elif qtype == "noul":
                ans = {"type": "noul", "noul": 0.91}
            elif qtype == "choice":
                ans = {
                    "type": "choice",
                    "choice": "infra",
                    "probabilities": {"infra": 0.8, "billing": 0.1, "security": 0.05, "other": 0.05},
                }
            else:
                ans = {
                    "type": "score",
                    "probabilities": {"0": 0.05, "1": 0.1, "2": 0.15, "3": 0.6, "4": 0.1},
                }

            resp = json.dumps({"answers": {"q": ans}}).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(resp)))
            self.end_headers()
            self.wfile.write(resp)

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        url = f"http://127.0.0.1:{port}/v1/systemone"
        cases = rep.generate_repeatability_cases(9)
        clean = rep.run_model_repeatability(url, "herb-150m", cases, workers=2)
        assert clean["flips"] == 0
        assert clean["max_abs_prob_diff"] == pytest.approx(0.0)

        flaky = rep.run_model_repeatability(url, "herb-flaky", cases, workers=1)
        assert flaky["flips"] == 3
        assert flaky["flip_rate"] == pytest.approx(3 / 9, abs=1e-5)
    finally:
        server.shutdown()
        server.server_close()
