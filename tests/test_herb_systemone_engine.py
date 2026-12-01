"""Tests for canonical Herb /v1/systemone Workbench engine adapter and /api/herb/* endpoints."""

from __future__ import annotations

import json
import threading
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

import pytest

from testforge.box.engines import HERB_SYSTEMONE_URL, HerbSystemOneEngineAdapter
from testforge.box.workbench import WorkbenchApp, create_workbench_server
from testforge.box.workflows import WorkflowQuestionSpec
from testforge.core.types import OptionSpec


def _http_json(
    base_url: str, path: str, *, method: str = "GET", payload: dict[str, Any] | None = None
) -> tuple[int, dict[str, Any]]:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json"} if data is not None else {}
    req = urllib.request.Request(f"{base_url}{path}", data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=5.0) as resp:
            return int(resp.status), json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        return int(exc.code), json.loads(exc.read().decode("utf-8"))


def test_herb_systemone_adapter_builds_canonical_payload_and_parses_all_primitives() -> None:
    captured: dict[str, Any] = {}

    def fake_transport(url: str, headers: dict[str, str], body: bytes, timeout: float) -> tuple[int, dict[str, str], bytes]:
        captured["url"] = url
        captured["headers"] = dict(headers)
        captured["body"] = json.loads(body.decode("utf-8"))
        resp = {
            "model": "herb-omni-340m",
            "answers": {
                "is_urgent": {"type": "noul", "noul": 0.85},
                "route_team": {
                    "type": "choice",
                    "choice": "billing",
                    "confidence": 0.9,
                    "probabilities": {"billing": 0.9, "technical": 0.1},
                },
                "severity": {
                    "type": "score",
                    "score": 1.8,
                    "confidence": 0.8,
                    "probabilities": {"0": 0.05, "1": 0.15, "2": 0.80},
                },
            },
            "usage": {"input_tokens": 120, "output_tokens": 0},
        }
        return (
            200,
            {
                "x-herb-upstream": "herb-omni",
                "x-herb-upstream-ms": "19",
                "x-herb-cache": "MISS",
                "server-timing": "infer;dur=4.8, total;dur=5.4",
            },
            json.dumps(resp).encode("utf-8"),
        )

    questions = [
        WorkflowQuestionSpec(
            qid="is_urgent",
            kind="noul",
            prompt="Is this ticket urgent?",
            target_semantics="calibrated_belief",
            options=[OptionSpec("false", "No"), OptionSpec("true", "Yes")],
        ),
        WorkflowQuestionSpec(
            qid="route_team",
            kind="choice",
            prompt="Which team owns this?",
            target_semantics="calibrated_belief",
            options=[OptionSpec("billing", "Billing", "Invoices and refunds"), OptionSpec("technical", "Tech", "Bugs")],
        ),
        WorkflowQuestionSpec(
            qid="severity",
            kind="score",
            prompt="How severe is this?",
            target_semantics="calibrated_belief",
            options=[OptionSpec("0", "Low", "Minor"), OptionSpec("1", "Med", "Moderate"), OptionSpec("2", "High", "Outage")],
        ),
    ]

    adapter = HerbSystemOneEngineAdapter(
        model="herb-omni",
        orders=2,
        no_store=True,
        transport=fake_transport,
    )
    out = adapter.predict_workflow(
        state={"ticket": "Double charged on invoice INV-42"},
        state_text="Double charged on invoice INV-42",
        questions=questions,
    )

    assert captured["url"] == HERB_SYSTEMONE_URL
    assert captured["headers"]["X-Herb-Model"] == "herb-omni"
    assert captured["headers"]["Cache-Control"] == "no-store"
    assert captured["body"]["model"] == "herb-omni"
    assert captured["body"]["orders"] == 2
    assert captured["body"]["questions"]["is_urgent"]["type"] == "noul"
    assert set(captured["body"]["questions"]["route_team"]["criteria"].keys()) == {"billing", "technical"}
    assert captured["body"]["questions"]["severity"]["criteria"] == ["Minor", "Moderate", "Outage"]

    # false-first noul option order maps [1 - 0.85, 0.85]
    assert out["is_urgent"]["probs"] == pytest.approx([0.15, 0.85])
    assert out["route_team"]["probs"] == pytest.approx([0.9, 0.1])
    assert out["severity"]["probs"] == pytest.approx([0.05, 0.15, 0.80])
    assert adapter.last_telemetry["upstream"] == "herb-omni"
    assert adapter.last_telemetry["upstream_ms"] == 19.0
    assert "infer;dur=4.8" in (adapter.last_telemetry["server_timing"] or "")


def test_herb_systemone_adapter_rejects_unknown_model() -> None:
    with pytest.raises(ValueError, match="Unsupported Herb model"):
        HerbSystemOneEngineAdapter(model="not-a-real-model")


def test_workbench_herb_models_and_live_endpoint(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    repo_root = Path(__file__).resolve().parent.parent
    app = WorkbenchApp(repo_root / "workflows", tmp_path / "box")
    wf_id = next(iter(app.workflows.keys()))
    wf = app.workflows[wf_id]
    sample_state = wf.examples[0]["state"]

    # Build a valid synthetic /v1/systemone response matching wf.questions
    synth_answers: dict[str, Any] = {}
    for q in wf.questions:
        if q.kind == "noul":
            synth_answers[q.qid] = {"type": "noul", "noul": 0.9}
        elif q.kind == "choice":
            n = len(q.options)
            probs = {opt.id: (0.8 if i == 0 else 0.2 / max(1, n - 1)) for i, opt in enumerate(q.options)}
            synth_answers[q.qid] = {"type": "choice", "choice": q.options[0].id, "confidence": 0.8, "probabilities": probs}
        else:
            n = len(q.options)
            probs = {str(i): (0.8 if i == 0 else 0.2 / max(1, n - 1)) for i in range(n)}
            synth_answers[q.qid] = {"type": "score", "score": 0.2, "confidence": 0.8, "probabilities": probs}

    def fake_default_transport(
        self: HerbSystemOneEngineAdapter, url: str, headers: dict[str, str], body: bytes, timeout: float
    ) -> tuple[int, dict[str, str], bytes]:
        assert url == HERB_SYSTEMONE_URL
        return (
            200,
            {"x-herb-upstream": "herb-150m", "x-herb-upstream-ms": "15", "x-herb-cache": "HIT"},
            json.dumps({"model": "herb-150m", "answers": synth_answers, "usage": {"input_tokens": 200, "output_tokens": 0}}).encode("utf-8"),
        )

    monkeypatch.setattr(HerbSystemOneEngineAdapter, "_default_transport", fake_default_transport)

    server = create_workbench_server(app, host="127.0.0.1", port=0)
    port = server.server_address[1]
    base_url = f"http://127.0.0.1:{port}"
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    try:
        status, models = _http_json(base_url, "/api/herb/models")
        assert status == 200
        assert models["endpoint"] == HERB_SYSTEMONE_URL
        assert "herb-omni" in models["allowed_models"]

        status, res = _http_json(
            base_url,
            "/api/herb/live",
            method="POST",
            payload={"workflow_id": wf_id, "state": sample_state, "model": "herb-latest"},
        )
        assert status == 200
        assert res["endpoint"] == HERB_SYSTEMONE_URL
        assert res["model"] == "herb-latest"
        assert res["telemetry"]["upstream"] == "herb-150m"
        assert res["trace"]["workflow_id"] == wf_id

        status, bad = _http_json(
            base_url,
            "/api/herb/live",
            method="POST",
            payload={"workflow_id": wf_id, "state": sample_state, "model": "bad-model"},
        )
        assert status == 400
        assert "Unsupported Herb model" in bad["error"]
    finally:
        server.shutdown()
        server.server_close()
