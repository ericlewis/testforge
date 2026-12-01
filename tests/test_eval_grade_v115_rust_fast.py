"""Unit tests for Wave 7 Rust-backed fast grade_v115 harness."""

from __future__ import annotations

import json
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

import eval_grade_v115_rust_fast as rust_fast  # noqa: E402
import grade_v115_candidate as g115  # noqa: E402


class _MockSystemOneState:
    def __init__(self) -> None:
        self.requests: list[dict[str, Any]] = []
        self.lock = threading.Lock()


def _start_mock_server() -> tuple[ThreadingHTTPServer, _MockSystemOneState, str]:
    state = _MockSystemOneState()

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:  # noqa: N802
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            with state.lock:
                state.requests.append(body)

            answers: dict[str, Any] = {}
            for qid, qspec in body["questions"].items():
                qtype = qspec["type"]
                if qtype == "noul":
                    instr = qspec["instructions"].lower()
                    p_true = 0.92 if "is the invoice paid" in instr else 0.08
                    answers[qid] = {"type": "noul", "noul": p_true}
                elif qtype == "choice":
                    opts = list(qspec["options"].keys())
                    # Deterministically prefer first option ("0" or "A")
                    probs = {k: (0.85 if i == 0 else 0.15 / max(1, len(opts) - 1)) for i, k in enumerate(opts)}
                    answers[qid] = {"type": "choice", "probabilities": probs}
                else:
                    answers[qid] = {"type": "score", "probabilities": {"low": 0.2, "high": 0.8}}

            resp = json.dumps({"answers": answers}).encode("utf-8")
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
    return server, state, f"http://127.0.0.1:{port}/v1/systemone"


def test_normalize_question_spec_and_state_grouping() -> None:
    reqs = [
        {"state": "S1", "question": "Q1", "options": None, "kind": "noul"},
        {"state": "S1", "question": "Q2", "options": ["alpha", "beta"], "kind": "choice"},
        {"state": "S2", "question": "Q3", "options": {"x": "1", "y": "2"}, "kind": "choice"},
        {"state": "S1", "question": "Q4", "options": ["low", "high"], "kind": "score"},
    ]
    groups = rust_fast.group_requests_by_state(reqs, max_questions_per_req=2)
    assert [[idx for idx, _ in g] for g in groups] == [[0, 1], [3], [2]]

    payload, qids = rust_fast.build_systemone_payload(
        [reqs[1]], model_name="herb-380m", orders=2, calibrate=True, adapter="router"
    )
    assert qids == ["q0"]
    assert payload["orders"] == 2
    assert payload["calibrate"] is True
    assert payload["adapter"] == "router"
    assert payload["questions"]["q0"]["options"] == {"0": "alpha", "1": "beta"}


def test_rust_systemone_batch_model_and_grade_single_model(tmp_path: Path) -> None:
    server, mock_state, url = _start_mock_server()
    try:
        sealed_path = tmp_path / "entity_other_sealed.jsonl"
        records = [
            {
                "id": "r1",
                "workflow": "repair_triage",
                "family_id": "fam1",
                "variant": "direct",
                "state": "Compressor leaked refrigerant.",
                "questions": {"q": {"type": "choice", "instructions": "Route?", "options": {"hvac": "HVAC", "other": "Other"}}},
                "gold": {"q": {"choice": "hvac", "probabilities": {"hvac": 1.0, "other": 0.0}}},
            },
            {
                "id": "r2",
                "workflow": "other_sink_demo01_sealed",
                "state": "Disk full on node-3.",
                "questions": {"q": {"type": "choice", "instructions": "Category?", "options": ["infra", "other"]}},
                "gold": {"q": {"choice": "0", "probabilities": {"0": 1.0, "1": 0.0}}},
            },
        ]
        sealed_path.write_text("\n".join(json.dumps(r) for r in records) + "\n", encoding="utf-8")

        entity_rows = g115.load_dataset_rows(sealed_path)
        rust_model = rust_fast.RustSystemOneBatchModel(url, model_name="herb-380m", workers=4)

        metrics = g115.grade_single_model(
            rust_model,
            entity_other_rows=entity_rows,
            stage3_ready_dir=None,
            h2_files=(),
            h2_holdout_seed=9115,
            h2_holdout_per_file=10,
            skip_h2=True,
            v11_val_path=None,
            negation_noul_path=None,
            batch_size=32,
        )
        assert metrics["ex418"]["all_4_correct"] is True
        assert metrics["ex418"]["unpaid_p_true"] == pytest.approx(0.08, abs=1e-6)
        assert metrics["entity_other"]["overall"]["acc"] == pytest.approx(1.0)
        assert metrics["entity_other"]["other_sink_demo01_o2"]["acc"] == pytest.approx(1.0)
        # ex418 (2x decide_batch, 4 questions grouped into 1 req each) + entity_other (2) + demo01_o2 (1) = 5
        assert rust_model.total_http_requests == 5
        assert any(r["orders"] == 2 for r in mock_state.requests)
    finally:
        server.shutdown()
        server.server_close()


def test_check_score_parity_threshold() -> None:
    server, _, url = _start_mock_server()
    try:
        rust_model = rust_fast.RustSystemOneBatchModel(url, model_name="herb-380m", workers=2)
        rows = [
            g115.ParsedQuestionRow(
                row_id="1",
                workflow="ex418",
                family_id=None,
                variant=None,
                eval_split=None,
                qid="q",
                kind="noul",
                state=g115.EX418_STATE,
                question="Is the invoice paid?",
                options=None,
                option_keys=("false", "true"),
                gold_probs=(0.0, 1.0),
                gold_label="true",
            )
        ]

        class _FakePyTorch:
            def __init__(self, p_true: float) -> None:
                self.p_true = p_true

            def decide_batch(self, flat_reqs: Any, **_: Any) -> list[dict[str, Any]]:
                return [{"noul": self.p_true} for _ in flat_reqs]

        ok = rust_fast.check_score_parity(rust_model, _FakePyTorch(0.915), rows, tol=0.01)
        assert ok["passed"] is True
        assert ok["max_abs_diff"] == pytest.approx(0.005, abs=1e-6)

        bad = rust_fast.check_score_parity(rust_model, _FakePyTorch(0.85), rows, tol=0.01)
        assert bad["passed"] is False
        assert bad["max_abs_diff"] == pytest.approx(0.07, abs=1e-6)
    finally:
        server.shutdown()
        server.server_close()
