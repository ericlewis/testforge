"""Tests for Live Swarm HQ backend, multi-channel Webhook Alerter, Founder Inbox bridge, and Workbench routes."""

from __future__ import annotations

import json
import threading
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

import pytest

from testforge.box.swarm_hq import (
    FounderInbox,
    SwarmHQService,
    WebhookAlerter,
    WebhookConfig,
    classify_message_severity,
    extract_mentions,
    mask_url,
    validate_webhook_url,
)
from testforge.box.workbench import WorkbenchApp, create_workbench_server


def _http_json(
    base_url: str,
    path: str,
    *,
    method: str = "GET",
    payload: dict[str, Any] | None = None,
    extra_headers: dict[str, str] | None = None,
) -> tuple[int, dict[str, Any]]:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = dict(extra_headers or {})
    if data is not None:
        headers.setdefault("Content-Type", "application/json")
    req = urllib.request.Request(f"{base_url}{path}", data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=5.0) as resp:
            return int(resp.status), json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        return int(exc.code), json.loads(exc.read().decode("utf-8"))


def test_webhook_url_validation_and_secret_masking() -> None:
    assert validate_webhook_url("https://hooks.slack.com/services/T000/B000/SECRET123").startswith("https://")
    masked = mask_url("https://hooks.slack.com/services/T000/B000/SECRET123")
    assert "SECRET123" not in masked
    assert "B000" not in masked
    assert masked == "https://hooks.slack.com/services/•••"

    with pytest.raises(ValueError):
        validate_webhook_url("file:///etc/passwd")
    with pytest.raises(ValueError):
        validate_webhook_url("http://169.254.169.254/latest/meta-data/")
    with pytest.raises(ValueError):
        validate_webhook_url("http://127.0.0.1:9999/hook")
    assert validate_webhook_url("http://127.0.0.1:9999/hook", allow_local=True) == "http://127.0.0.1:9999/hook"


def test_classify_message_severity_and_mentions() -> None:
    assert extract_mentions("@vp-design @coordinator ping @vp-design") == ["vp-design", "coordinator"]
    assert classify_message_severity("@coordinator [done] Track 1 COMPLETE") == ("done", True)
    assert classify_message_severity("@coordinator BLOCKER: OOM on vast node") == ("alert", False)
    assert classify_message_severity("@vp-serving please check headers") == ("handoff", False)
    assert classify_message_severity("routine telemetry note") == ("info", False)


def test_founder_inbox_append_filter_and_acknowledge(tmp_path: Path) -> None:
    inbox_file = tmp_path / "founder_inbox.jsonl"
    inbox = FounderInbox(inbox_file)

    r1 = inbox.append("Prioritize Swarm HQ and Omni Studio polish", to="vp-product", priority="high", tags=["sprint-3"])
    r2 = inbox.append("Destroy idle Vast node after backup", to="coordinator", priority="urgent")
    assert inbox.pending_count() == 2
    assert r1["status"] == "pending"
    assert r1["id"].startswith("fdr-")
    assert len(inbox.list_messages(to="vp-product")) == 1
    assert len(inbox.list_messages(status="pending")) == 2

    acked = inbox.acknowledge(r1["id"], status="acknowledged", actor="vp-product", note="Started implementation")
    assert acked["status"] == "acknowledged"
    assert acked["ack_by"] == "vp-product"
    assert inbox.pending_count() == 1

    resolved = inbox.acknowledge(r2["id"], status="resolved", actor="coordinator", note="Destroyed cleanly")
    assert resolved["status"] == "resolved"
    assert inbox.pending_count() == 0

    with pytest.raises(KeyError):
        inbox.acknowledge("fdr-does-not-exist")
    with pytest.raises(ValueError):
        inbox.append("   ")


def test_webhook_alerter_all_four_channels_and_dedup(tmp_path: Path) -> None:
    sent: list[tuple[str, dict[str, str], bytes]] = []
    fake_now = [100.0]

    def fake_transport(url: str, headers: dict[str, str], body: bytes, timeout: float) -> tuple[int, str]:
        sent.append((url, dict(headers), body))
        return 200, "ok"

    cfg = WebhookConfig(
        slack_url="https://hooks.slack.com/services/T1/B1/SUPERSECRET",
        discord_url="https://discord.com/api/webhooks/123456/DISCORDSECRET",
        telegram_bot_token="999999:TG_SECRET_TOKEN",
        telegram_chat_id="-1001234567890",
        ntfy_url="https://ntfy.sh/testforge-ops-secret",
        ntfy_token="tk_ntfy_secret",
        dedup_window_s=60.0,
    )
    alerter = WebhookAlerter(
        cfg,
        alerts_log_path=tmp_path / "alerts.jsonl",
        transport=fake_transport,
        clock=lambda: fake_now[0],
    )

    # Status must NEVER expose any raw secret or token
    status_json = json.dumps(alerter.channel_status())
    for secret in ("SUPERSECRET", "DISCORDSECRET", "TG_SECRET_TOKEN", "tk_ntfy_secret", "testforge-ops-secret"):
        assert secret not in status_json

    receipt = alerter.dispatch(
        title="Herb v1.1.4 Live",
        message="Cutover verified on herb.ericlewis.ai",
        severity="done",
        agent="vp-serving",
        tags=["release", "v1.1.4"],
    )
    assert receipt["deduplicated"] is False
    assert len(receipt["deliveries"]) == 4
    assert all(d["ok"] and d["status_code"] == 200 for d in receipt["deliveries"])
    assert len(sent) == 4

    # Verify channel-specific formatting
    slack_body = json.loads(sent[0][2].decode("utf-8"))
    assert "blocks" in slack_body and "Herb v1.1.4 Live" in slack_body["text"]
    discord_body = json.loads(sent[1][2].decode("utf-8"))
    assert discord_body["embeds"][0]["color"] == 0x3CD08C
    tg_body = json.loads(sent[2][2].decode("utf-8"))
    assert tg_body["chat_id"] == "-1001234567890" and tg_body["parse_mode"] == "HTML"
    assert sent[3][1]["Authorization"] == "Bearer tk_ntfy_secret"
    assert "Herb v1.1.4 Live" in sent[3][1]["Title"]

    # Dedup within 60s window blocks duplicate dispatch
    dup = alerter.dispatch(
        title="Herb v1.1.4 Live",
        message="Cutover verified on herb.ericlewis.ai",
        severity="done",
        agent="vp-serving",
        tags=["release", "v1.1.4"],
    )
    assert dup["deduplicated"] is True
    assert len(sent) == 4

    # After window expires, dispatch goes through again
    fake_now[0] += 61.0
    after = alerter.dispatch(
        title="Herb v1.1.4 Live",
        message="Cutover verified on herb.ericlewis.ai",
        severity="done",
        agent="vp-serving",
    )
    assert after["deduplicated"] is False
    assert len(sent) == 8


def test_swarm_hq_reads_ops_board_excludes_forbidden_bolt_and_builds_roster(tmp_path: Path) -> None:
    ops_dir = tmp_path / "ops"
    (ops_dir / "claims").mkdir(parents=True)
    (ops_dir / "messages").mkdir(parents=True)

    # Normal claims + a forbidden bolt claim that MUST be filtered out
    (ops_dir / "claims" / "banana.json").write_text(
        json.dumps({"node": "banana", "owner": "vp-training", "note": "MM calibration", "updated_at": "2026-12-01T00:13:27Z"}),
        encoding="utf-8",
    )
    (ops_dir / "claims" / "vast_63106434.json").write_text(
        json.dumps({"node": "vast_63106434", "owner": "f682d898", "note": "R5 8-GPU", "updated_at": "2026-11-30T23:32:15Z"}),
        encoding="utf-8",
    )
    (ops_dir / "claims" / "bolt-1.json").write_text(
        json.dumps({"node": "bolt-1", "owner": "reserved", "note": "Hands off", "updated_at": "2026-12-01T00:00:00Z"}),
        encoding="utf-8",
    )
    (ops_dir / "messages" / "20261201T000556Z_1_aaaa_ceo.json").write_text(
        json.dumps(
            {
                "timestamp": "2026-12-01T00:05:56Z",
                "from": "ceo",
                "to": "all",
                "msg": "Destroyed idle Vast R3 (-$14.98/hr). Active Vast burn now $13.89/hr (R5 63106434 only).",
            }
        ),
        encoding="utf-8",
    )

    svc = SwarmHQService(tmp_path / "box", ops_dir=ops_dir, webhook_config=WebhookConfig())
    svc.record_event("vp-product", "@coordinator [done] Swarm HQ backend ready", focus="Swarm HQ", notify_webhooks=False)
    svc.record_event("vp-design", "@vp-product Pass 1 Herb Botanical Precision started", focus="Pass 1", notify_webhooks=False)

    snap = svc.snapshot()
    assert snap["head_seq"] == 2
    assert len(snap["roster"]) >= 8
    claim_nodes = [c["node"] for c in snap["ops_board"]["claims"]]
    assert "banana" in claim_nodes
    assert "vast_63106434" in claim_nodes
    assert all("bolt" not in n.lower() for n in claim_nodes)

    by_agent = {r["agent"]: r for r in snap["roster"]}
    assert by_agent["vp-training"]["claimed_nodes"] == ["banana"]
    assert by_agent["vp-training"]["state"] == "working"
    assert by_agent["vp-product"]["done_count"] == 1
    assert by_agent["vp-product"]["state"] == "waiting"
    assert by_agent["vp-design"]["state"] == "working"
    assert snap["summary"]["estimated_burn_usd_hr"] == pytest.approx(13.89)

    # Incremental polling with since=1 & agent filter
    delta = svc.snapshot(since=1)
    assert [m["seq"] for m in delta["messages"]] == [2]
    filtered = svc.snapshot(agent="vp-design")
    assert len(filtered["messages"]) == 1 and filtered["messages"][0]["agent"] == "vp-design"


def test_workbench_http_swarm_endpoints_end_to_end(tmp_path: Path) -> None:
    sent: list[tuple[str, dict[str, str], bytes]] = []

    def fake_transport(url: str, headers: dict[str, str], body: bytes, timeout: float) -> tuple[int, str]:
        sent.append((url, dict(headers), body))
        return 200, "ok"

    ops_dir = tmp_path / "ops"
    (ops_dir / "claims").mkdir(parents=True)
    (ops_dir / "messages").mkdir(parents=True)

    svc = SwarmHQService(
        tmp_path / "box",
        ops_dir=ops_dir,
        inbox_path=tmp_path / "founder_inbox.jsonl",
        webhook_config=WebhookConfig(ntfy_url="https://ntfy.sh/testforge-alerts"),
        transport=fake_transport,
    )
    repo_root = Path(__file__).resolve().parent.parent
    app = WorkbenchApp(repo_root / "workflows", tmp_path / "box", swarm_hq=svc)
    server = create_workbench_server(app, host="127.0.0.1", port=0)
    port = server.server_address[1]
    base_url = f"http://127.0.0.1:{port}"
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    try:
        # 1. GET /api/swarm/state returns full View 6 schema
        status, state = _http_json(base_url, "/api/swarm/state")
        assert status == 200
        for key in ("roster", "messages", "alerts", "webhooks", "inbox", "ops_board", "summary", "updated_at"):
            assert key in state
        assert any(w["channel"] == "ntfy" and w["configured"] for w in state["webhooks"])

        # 2. POST /api/swarm/inbox creates directive and dispatches alert for high priority
        status, posted = _http_json(
            base_url,
            "/api/swarm/inbox",
            method="POST",
            payload={"to": "coordinator", "priority": "high", "message": "Ship Swarm HQ View 6 today", "tags": ["p0"]},
        )
        assert status == 201
        entry_id = posted["entry"]["id"]
        assert posted["pending_count"] == 1
        assert posted["alert"] is not None
        assert len(sent) == 1

        # 3. GET /api/swarm/inbox lists pending directive
        status, inbox_data = _http_json(base_url, "/api/swarm/inbox?status=pending")
        assert status == 200
        assert len(inbox_data["inbox"]) == 1
        assert inbox_data["inbox"][0]["id"] == entry_id

        # 4. POST /api/swarm/inbox/ack acknowledges it
        status, acked = _http_json(
            base_url,
            "/api/swarm/inbox/ack",
            method="POST",
            payload={"id": entry_id, "status": "acknowledged", "actor": "coordinator", "note": "On it"},
        )
        assert status == 200
        assert acked["entry"]["status"] == "acknowledged"
        assert acked["pending_count"] == 0

        # 5. POST /api/swarm/events ingests a board event + auto-alerts on BLOCKER
        status, ev = _http_json(
            base_url,
            "/api/swarm/events",
            method="POST",
            payload={"agent": "vp-serving", "text": "@coordinator BLOCKER: HF image pull rate limit", "focus": "CI watch"},
        )
        assert status == 201
        assert ev["event"]["severity"] == "alert"
        assert ev["alert"] is not None
        assert len(sent) == 2

        # 6. POST /api/swarm/test-alert supports dry_run preview & live test
        status, dry = _http_json(
            base_url,
            "/api/swarm/test-alert",
            method="POST",
            payload={"dry_run": True, "channels": ["slack", "discord", "telegram", "ntfy"]},
        )
        assert status == 200
        assert dry["dry_run"] is True
        assert len(dry["deliveries"]) == 4

        status, live_test = _http_json(
            base_url,
            "/api/swarm/test-alert",
            method="POST",
            payload={"dry_run": False, "channels": ["ntfy"], "message": "Ping check"},
        )
        assert status == 200
        assert live_test["deliveries"][0]["ok"] is True
        assert len(sent) == 3

        # 7. Cross-origin POST is rejected by existing Workbench CSRF guard
        status, err = _http_json(
            base_url,
            "/api/swarm/inbox",
            method="POST",
            payload={"message": "evil cross-site"},
            extra_headers={"Origin": "https://evil.example.com"},
        )
        assert status == 403
        assert "cross-origin" in err["error"]
    finally:
        server.shutdown()
        server.server_close()


def test_swarm_hq_cli_roundtrip_and_3tier_roster(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    import importlib.util

    cli_path = Path(__file__).resolve().parent.parent / "scripts" / "swarm_hq_cli.py"
    spec = importlib.util.spec_from_file_location("swarm_hq_cli", cli_path)
    assert spec and spec.loader
    cli = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cli)

    box = str(tmp_path / "box")
    ops = str(tmp_path / "ops")
    inbox = str(tmp_path / "founder_inbox.jsonl")

    assert cli.main(["--box-dir", box, "--ops-dir", ops, "--inbox", inbox, "inbox-add", "--to", "svp-eng", "--priority", "high", "--msg", "Ship View 6"]) == 0
    added = json.loads(capsys.readouterr().out)
    assert added["to"] == "svp-eng"

    assert cli.main(["--box-dir", box, "--ops-dir", ops, "--inbox", inbox, "inbox-ack", "--id", added["id"], "--actor", "svp-eng", "--status", "resolved"]) == 0
    acked = json.loads(capsys.readouterr().out)
    assert acked["status"] == "resolved"

    assert cli.main(["--box-dir", box, "--ops-dir", ops, "--inbox", inbox, "alert", "--title", "Dry Test", "--msg", "Hello", "--dry-run"]) == 0
    al = json.loads(capsys.readouterr().out)
    assert al["dry_run"] is True and len(al["deliveries"]) == 4

    assert cli.main(["--box-dir", box, "--ops-dir", ops, "--inbox", inbox, "status"]) == 0
    st = json.loads(capsys.readouterr().out)
    agents = {r["agent"] for r in st["roster"]}
    assert {"coordinator", "svp-ai", "svp-eng", "vp-product", "vp-design"}.issubset(agents)

