"""Unit tests for `testforge.eval.di_herb_rust_engine`."""

from __future__ import annotations

import http.server
import json
import threading
from typing import Any

import pytest

from testforge.eval.di_herb_engine import DEFAULT_MAX_SEQ_LEN, Unsupported
from testforge.eval.di_herb_rust_engine import (
    RustHerbClient,
    RustHerbEngine,
    format_systemone_question,
    parse_server_timing_infer_ms,
)


class _MockHerbServer:
    """Tiny stdlib HTTP server simulating Wave 7 `herb-serve` `/health` + `/v1/systemone`."""

    def __init__(self) -> None:
        self.requests: list[dict[str, Any]] = []
        self.paths: list[str] = []
        self.next_error: tuple[int, str] | None = None
        parent = self

        class _Handler(http.server.BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                return

            def do_GET(self) -> None:
                if self.path == "/health":
                    body = json.dumps(
                        {
                            "status": "ok",
                            "backend": "candle-cuda",
                            "cuda_graph": True,
                            "native_fp8": True,
                            "device": "cuda:0",
                        }
                    ).encode("utf-8")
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
                payload = json.loads(self.rfile.read(length).decode("utf-8"))
                parent.paths.append(self.path)
                parent.requests.append(payload)

                if parent.next_error is not None:
                    status, detail = parent.next_error
                    parent.next_error = None
                    body = json.dumps({"detail": detail}).encode("utf-8")
                    self.send_response(status)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    return

                answers: dict[str, Any] = {}
                for qid, q in payload["questions"].items():
                    qtype = q["type"]
                    if qtype == "noul":
                        answers[qid] = {"type": "noul", "noul": 0.91}
                    elif qtype == "choice":
                        keys = list(q["criteria"].keys())
                        probs = {k: (0.75 if i == 0 else 0.25 / max(1, len(keys) - 1)) for i, k in enumerate(keys)}
                        answers[qid] = {"type": "choice", "choice": keys[0], "probabilities": probs}
                    elif qtype == "score":
                        n_lvl = len(q["criteria"])
                        probs = {str(i): (0.6 if i == 1 else 0.4 / max(1, n_lvl - 1)) for i in range(n_lvl)}
                        answers[qid] = {"type": "score", "score": 1.0, "probabilities": probs}

                body = json.dumps(
                    {
                        "model": payload.get("model", "ericlewis/herb-150m"),
                        "answers": answers,
                        "usage": {"input_tokens": 64},
                    }
                ).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Server-Timing", "parse;dur=0.05, infer;dur=1.94, total;dur=2.10")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        self._httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        self.url = f"http://127.0.0.1:{self._httpd.server_address[1]}"
        self._thread = threading.Thread(target=self._httpd.serve_forever, daemon=True)
        self._thread.start()

    def close(self) -> None:
        self._httpd.shutdown()
        self._httpd.server_close()


def test_format_systemone_question_normalizes_all_types():
    noul, remap = format_systemone_question({"kind": "verify", "question": "Is paid?"})
    assert noul == {"type": "noul", "instructions": "Is paid?"}
    assert remap is None

    choice, remap = format_systemone_question(
        {"type": "choice", "instructions": "Pick", "options": ["alpha", "beta"]}
    )
    assert choice == {
        "type": "choice",
        "instructions": "Pick",
        "criteria": {"alpha": "alpha", "beta": "beta"},
    }
    assert remap is None

    score, remap = format_systemone_question(
        {"type": "score", "instructions": "Rate", "levels": {"low": "Weak", "high": "Strong"}}
    )
    assert score == {"type": "score", "instructions": "Rate", "criteria": ["Weak", "Strong"]}
    assert remap == ["low", "high"]

    # Structured dict/list instructions (e.g. ToolRet-retrieval / BRIGHT-retrieval) must be preserved
    # as JSON objects rather than stringified with Python str(dict) single quotes.
    struct_q, remap = format_systemone_question(
        {"type": "choice", "instructions": {"candidate": "doc"}, "criteria": {"yes": "Y", "no": "N"}}
    )
    assert struct_q["instructions"] == {"candidate": "doc"}
    assert remap is None

    with pytest.raises(Unsupported, match="255"):
        format_systemone_question({"type": "choice", "options": [f"k{i}" for i in range(256)]})


def test_parse_server_timing_infer_ms():
    assert parse_server_timing_infer_ms("parse;dur=0.1, infer;dur=1.96, total;dur=2.12") == pytest.approx(1.96)
    assert parse_server_timing_infer_ms(None) is None
    assert parse_server_timing_infer_ms("total;dur=2.12") is None


def test_rust_herb_engine_end_to_end_and_overflow_mapping():
    srv = _MockHerbServer()
    try:
        with RustHerbEngine(url=srv.url, orders=2, calibrate=False) as engine:
            assert engine.max_seq_len == DEFAULT_MAX_SEQ_LEN == 32768
            assert engine.on_overflow == "error"
            assert engine.provenance["cuda_graph"] is True
            assert engine.provenance["native_fp8"] is True

            resp, raw = engine(
                "Invoice #418 was paid.",
                {
                    "q_noul": {"kind": "verify", "instructions": "Paid?"},
                    "q_choice": {"type": "choice", "instructions": "Cat?", "criteria": {"a": "A", "b": "B"}},
                    "q_score": {"type": "score", "instructions": "Conf?", "levels": {"low": "Low", "high": "High"}},
                },
            )
            assert raw is None
            assert resp["answers"]["q_noul"]["noul"] == pytest.approx(0.91)
            assert resp["answers"]["q_choice"]["choice"] == "a"
            assert set(resp["answers"]["q_score"]["probabilities"].keys()) == {"low", "high"}
            assert srv.requests[0]["orders"] == 2
            assert srv.requests[0]["calibrate"] is False
            assert srv.paths[0] == "/v1/predict"
            assert engine.client.last_infer_ms == pytest.approx(1.94)

            # Overflow error maps cleanly to Decision Index `Unsupported`
            srv.next_error = (422, "Input (40000 tokens) exceeds max_seq_len=32768")
            with pytest.raises(Unsupported, match="exceeds max_seq_len=32768"):
                engine("huge", {"q1": {"type": "noul", "instructions": "ok?"}})

            # Non-capacity 500 raises RuntimeError
            srv.next_error = (500, "internal cuda fault")
            with pytest.raises(RuntimeError, match="HTTP 500"):
                engine("bad", {"q1": {"type": "noul", "instructions": "ok?"}})
    finally:
        srv.close()


def test_rust_herb_client_decide_batch_groups_shared_state():
    srv = _MockHerbServer()
    try:
        with RustHerbClient(srv.url, max_workers=4, max_questions_per_req=8) as client:
            reqs = [
                {"state": "shared state", "question": "Q1?", "options": None, "kind": "noul"},
                {"state": "shared state", "question": "Q2?", "options": {"a": "A", "b": "B"}, "kind": "choice"},
                {"state": "other state", "question": "Q3?", "options": ["0", "1", "2"], "kind": "score"},
            ]
            outs = client.decide_batch(reqs, orders=1, batch_size=64, calibrate=True)
            assert len(outs) == 3
            assert outs[0]["noul"] == pytest.approx(0.91)
            assert outs[1]["choice"] == "a"
            assert outs[2]["score"] == pytest.approx(1.0)
            # 3 questions across 2 distinct states -> only 2 HTTP calls on canonical /v1/systemone!
            assert len(srv.requests) == 2
            assert srv.paths == ["/v1/systemone", "/v1/systemone"]
            assert client.total_requests == 2
            assert client.total_infer_ms == pytest.approx(3.88)
    finally:
        srv.close()


def test_compare_grade_v115_parity_gate():
    from scripts.bench_rust_fast_eval import compare_grade_v115_parity

    pt = {
        "entity_other": {
            "overall": {"acc": 0.9000},
            "paired_transfer": {"decisive_pair_rate": 0.9500},
            "other_sink_demo01_o1": {"acc": 0.8500},
            "other_sink_demo01_o2": {"acc": 0.8800},
        },
        "ex418": {"unpaid_p_true": 0.1200},
    }
    rs_ok = {
        "entity_other": {
            "overall": {"acc": 0.9040},
            "paired_transfer": {"decisive_pair_rate": 0.9500},
            "other_sink_demo01_o1": {"acc": 0.8500},
            "other_sink_demo01_o2": {"acc": 0.8800},
        },
        "ex418": {"unpaid_p_true": 0.1250},
    }
    res_ok = compare_grade_v115_parity(rs_ok, pt, tol=0.01)
    assert res_ok["pass"] is True
    assert res_ok["max_abs_diff"] == pytest.approx(0.005)

    rs_bad = {
        "entity_other": {
            "overall": {"acc": 0.8500},
            "paired_transfer": {"decisive_pair_rate": 0.9500},
            "other_sink_demo01_o1": {"acc": 0.8500},
            "other_sink_demo01_o2": {"acc": 0.8800},
        },
        "ex418": {"unpaid_p_true": 0.1200},
    }
    res_bad = compare_grade_v115_parity(rs_bad, pt, tol=0.01)
    assert res_bad["pass"] is False
    assert res_bad["max_abs_diff"] == pytest.approx(0.05)
