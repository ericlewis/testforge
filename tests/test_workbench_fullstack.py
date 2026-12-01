"""Full-stack HTML <-> REST API contract parity tests across all 6 TestForge Workbench views."""

from __future__ import annotations

import json
import re
import shutil
import subprocess
import tempfile
import threading
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

import pytest

from testforge.box.engines import HERB_SYSTEMONE_URL, HerbSystemOneEngineAdapter
from testforge.box.swarm_hq import SwarmHQService, WebhookConfig
from testforge.box.ui_template import WORKBENCH_HTML
from testforge.box.workbench import WorkbenchApp, create_workbench_server

_API_PATH_RE = re.compile(r"/api/[a-zA-Z0-9_/-]+")
_SCRIPT_RE = re.compile(r"<script[^>]*>(.*?)</script>", re.DOTALL | re.IGNORECASE)


def _http_req(
    base_url: str,
    path: str,
    *,
    method: str = "GET",
    payload: dict[str, Any] | None = None,
) -> tuple[int, dict[str, str], bytes]:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json"} if data is not None else {}
    req = urllib.request.Request(f"{base_url}{path}", data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=10.0) as resp:
            return int(resp.status), {k.lower(): v for k, v in resp.headers.items()}, resp.read()
    except urllib.error.HTTPError as exc:
        return int(exc.code), {k.lower(): v for k, v in exc.headers.items()} if exc.headers else {}, exc.read()


def test_every_ui_api_route_is_implemented_in_workbench_server() -> None:
    repo_root = Path(__file__).resolve().parent.parent
    wb_src = (repo_root / "src" / "testforge" / "box" / "workbench.py").read_text(encoding="utf-8")
    ui_apis = set(_API_PATH_RE.findall(WORKBENCH_HTML))
    server_apis = set(_API_PATH_RE.findall(wb_src))

    assert len(ui_apis) >= 25
    missing = sorted(ui_apis - server_apis)
    assert not missing, f"UI references unimplemented Workbench API routes: {missing}"


def test_workbench_html_contains_all_six_views_and_valid_inline_js() -> None:
    for view_id in ("view-hq", "view-lab", "view-cases", "view-releases", "view-fleet", "view-swarm"):
        assert f'id="{view_id}"' in WORKBENCH_HTML, f"Missing view container: {view_id}"

    node_bin = shutil.which("node")
    if node_bin:
        scripts = _SCRIPT_RE.findall(WORKBENCH_HTML)
        assert scripts, "Expected inline script in WORKBENCH_HTML"
        with tempfile.NamedTemporaryFile("w", suffix=".js", encoding="utf-8", delete=True) as fh:
            fh.write("\n".join(scripts))
            fh.flush()
            proc = subprocess.run([node_bin, "--check", fh.name], capture_output=True, text=True, check=False)
            assert proc.returncode == 0, f"Inline JS syntax error:\n{proc.stderr}"


def test_workbench_six_view_fullstack_http_contract_parity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo_root = Path(__file__).resolve().parent.parent
    ops_dir = tmp_path / "ops"
    (ops_dir / "claims").mkdir(parents=True)
    (ops_dir / "messages").mkdir(parents=True)
    (ops_dir / "claims" / "buttercup.json").write_text(
        json.dumps({"node": "buttercup", "owner": "vp-research", "note": "Pilot 1", "updated_at": "2026-12-01T00:50:00Z"}),
        encoding="utf-8",
    )
    (ops_dir / "messages" / "20261201T005500Z_1_abcd_ceo.json").write_text(
        json.dumps(
            {
                "timestamp": "2026-12-01T00:55:00Z",
                "from": "ceo",
                "to": "all",
                "msg": "Destroyed R3 (-$14.98/hr). Active Vast burn now $13.89/hr.",
            }
        ),
        encoding="utf-8",
    )

    inbox_path = tmp_path / "founder_inbox.jsonl"
    svc = SwarmHQService(
        tmp_path / "box",
        ops_dir=ops_dir,
        inbox_path=inbox_path,
        webhook_config=WebhookConfig(
            slack_url="https://hooks.slack.com/services/T1/B1/SECRETVALUE",
            ntfy_url="https://ntfy.sh/testforge-secret-topic",
        ),
        transport=lambda url, hdrs, body, timeout: (200, "ok"),
    )
    app = WorkbenchApp(repo_root / "workflows", tmp_path / "box", swarm_hq=svc)
    wf_id = next(iter(app.workflows.keys()))
    wf = app.workflows[wf_id]

    synth_answers: dict[str, Any] = {}
    for q in wf.questions:
        if q.kind == "noul":
            synth_answers[q.qid] = {"type": "noul", "noul": 0.91}
        elif q.kind == "choice":
            n = len(q.options)
            probs = {opt.id: (0.85 if i == 0 else 0.15 / max(1, n - 1)) for i, opt in enumerate(q.options)}
            synth_answers[q.qid] = {"type": "choice", "choice": q.options[0].id, "confidence": 0.85, "probabilities": probs}
        else:
            n = len(q.options)
            probs = {str(i): (0.85 if i == 0 else 0.15 / max(1, n - 1)) for i in range(n)}
            synth_answers[q.qid] = {"type": "score", "score": 0.15, "confidence": 0.85, "probabilities": probs}

    def fake_herb_transport(
        self: HerbSystemOneEngineAdapter, url: str, headers: dict[str, str], body: bytes, timeout: float
    ) -> tuple[int, dict[str, str], bytes]:
        assert url == HERB_SYSTEMONE_URL
        return (
            200,
            {"x-herb-upstream": "herb-150m", "x-herb-upstream-ms": "17", "x-herb-cache": "MISS"},
            json.dumps({"model": "herb-150m", "answers": synth_answers, "usage": {"input_tokens": 220, "output_tokens": 0}}).encode("utf-8"),
        )

    monkeypatch.setattr(HerbSystemOneEngineAdapter, "_default_transport", fake_herb_transport)

    server = create_workbench_server(app, host="127.0.0.1", port=0)
    base_url = f"http://127.0.0.1:{server.server_address[1]}"
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    try:
        # Root HTML & security headers
        code, hdrs, raw_html = _http_req(base_url, "/")
        assert code == 200
        assert hdrs.get("x-frame-options") == "DENY"
        assert hdrs.get("x-content-type-options") == "nosniff"
        assert hdrs.get("cache-control") == "no-store"
        html_str = raw_html.decode("utf-8")
        assert "view-swarm" in html_str and "view-lab" in html_str

        # Views 1-5 core GET endpoints
        for ep, required_keys in (
            ("/api/state", ("workflows", "releases", "installed_release_id", "available_engines", "company_metrics")),
            ("/api/company", ("autopilot", "worker_summary", "merged_ledger", "company_metrics")),
            ("/api/leaderboard", ("best_150m", "deficit_diagnosis")),
        ):
            code, _, body = _http_req(base_url, ep)
            assert code == 200, f"{ep} returned {code}"
            parsed = json.loads(body.decode("utf-8"))
            for key in required_keys:
                assert key in parsed, f"{ep} missing {key!r}"

        # View 2 Live Herb APIs: /api/herb/models, /api/herb/presets, /api/herb/live
        code, _, body = _http_req(base_url, "/api/herb/models")
        assert code == 200
        models = json.loads(body.decode("utf-8"))
        assert models["endpoint"] == HERB_SYSTEMONE_URL
        assert any(m["id"] == "herb-omni" for m in models["models"])

        code, _, body = _http_req(base_url, "/api/herb/presets")
        assert code == 200
        presets = json.loads(body.decode("utf-8"))
        assert presets["endpoint"] == HERB_SYSTEMONE_URL
        assert presets["count"] >= 5
        for p in presets["presets"]:
            assert {"id", "title", "badge", "description", "model", "payload", "snippets"} <= set(p.keys())
            assert {"curl", "python", "javascript"} <= set(p["snippets"].keys())

        code, _, body = _http_req(
            base_url,
            "/api/herb/live",
            method="POST",
            payload={"workflow_id": wf_id, "state": wf.examples[0]["state"], "model": "herb-latest", "orders": 2, "no_store": True},
        )
        assert code == 200
        live = json.loads(body.decode("utf-8"))
        assert live["endpoint"] == HERB_SYSTEMONE_URL
        assert live["telemetry"]["upstream"] == "herb-150m"
        assert live["telemetry"]["orders"] == 2
        assert live["trace"]["outcome"]["action"]

        # View 6 Swarm HQ full round-trip: events + inbox + ack + test-alert + state
        code, _, body = _http_req(
            base_url,
            "/api/swarm/events",
            method="POST",
            payload={"agent": "vp-product", "text": "@svp-eng [done] Full-stack parity verified", "focus": "QA"},
        )
        assert code == 201

        code, _, body = _http_req(
            base_url,
            "/api/swarm/inbox",
            method="POST",
            payload={"to": "svp-eng", "priority": "normal", "message": "Ship View 6 War Room", "tags": ["launch"]},
        )
        assert code == 201
        entry_id = json.loads(body.decode("utf-8"))["entry"]["id"]
        assert inbox_path.is_file() and entry_id in inbox_path.read_text(encoding="utf-8")

        code, _, body = _http_req(
            base_url,
            "/api/swarm/inbox/ack",
            method="POST",
            payload={"id": entry_id, "status": "resolved", "actor": "svp-eng", "note": "Shipped"},
        )
        assert code == 200
        assert json.loads(body.decode("utf-8"))["entry"]["status"] == "resolved"

        code, _, body = _http_req(base_url, "/api/swarm/test-alert", method="POST", payload={"dry_run": True})
        assert code == 200
        assert len(json.loads(body.decode("utf-8"))["deliveries"]) == 4

        code, _, body = _http_req(base_url, "/api/swarm/state")
        assert code == 200
        swarm_text = body.decode("utf-8")
        assert "SECRETVALUE" not in swarm_text
        assert "testforge-secret-topic" not in swarm_text
        swarm = json.loads(swarm_text)
        assert swarm["summary"]["roster_total"] >= 10
        assert swarm["summary"]["estimated_burn_usd_hr"] == pytest.approx(13.89)
        assert swarm["summary"]["pending_inbox_count"] == 0
        assert len(swarm["webhooks"]) == 4
        assert any(m["agent"] == "vp-product" and m["is_done"] for m in swarm["messages"])
    finally:
        server.shutdown()
        server.server_close()
