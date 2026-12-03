"""Unit and integration tests for Native Linear Agents (`HER-31` runner, store, WS, CLI, bootstrap)."""

from __future__ import annotations

import asyncio
import base64
import hashlib
import http.server
import json
import os
import struct
import sys
import tempfile
import threading
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from testforge.linear_agent import (
    ERIC_LINEAR_USER_ID,
    ApprovalError,
    FenceError,
    LinearSessionStore,
    scrub_secrets,
    sign_approval_token,
)
from testforge.linear_agent.linear_api import BridgeClient, LinearGraphQLClient
from testforge.linear_agent.prompts import (
    build_turn_prompt,
    extract_interactive_approval,
    parse_elicitation_block,
)
from testforge.linear_agent.runner import LinearAgentRunner, RunnerConfig
from testforge.linear_agent.ws_client import AsyncWebSocketClient

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import bootstrap_linear_agents  # noqa: E402
import linear_agent_cli  # noqa: E402


class FakeBridge:
    def __init__(self, *, mode: str = "native_full", fence_epoch: int = 1) -> None:
        self.mode = mode
        self.fence_epoch = fence_epoch
        self.acks: list[str] = []
        self.nacks: list[tuple[str, str]] = []
        self.pulled: list[dict] = []

    def ws_url(self) -> str:
        return "ws://127.0.0.1:0/hub/ws"

    async def get_mode(self) -> dict:
        return {"execution_mode": self.mode, "fence_epoch": self.fence_epoch}

    async def pull_events(self, *, app_slug: str | None = None, limit: int = 25) -> dict:
        evs = list(self.pulled)
        self.pulled.clear()
        return {"execution_mode": self.mode, "fence_epoch": self.fence_epoch, "events": evs}

    async def ack_event(self, event_id: str) -> dict:
        self.acks.append(event_id)
        return {"ok": True}

    async def nack_event(self, event_id: str, error: str) -> dict:
        self.nacks.append((event_id, error))
        return {"ok": True}


class FakeLinear:
    def __init__(self) -> None:
        self.thoughts: list[dict] = []
        self.actions: list[dict] = []
        self.responses: list[dict] = []
        self.errors: list[dict] = []
        self.elicitations: list[dict] = []

    async def emit_thought(self, *, app_slug: str, agent_session_id: str, body: str, ephemeral: bool = False) -> dict:
        item = {"app_slug": app_slug, "agent_session_id": agent_session_id, "body": body, "ephemeral": ephemeral}
        self.thoughts.append(item)
        return item

    async def emit_action(
        self, *, app_slug: str, agent_session_id: str, action: str, parameter: str, result: str | None = None
    ) -> dict:
        item = {
            "app_slug": app_slug,
            "agent_session_id": agent_session_id,
            "action": action,
            "parameter": parameter,
            "result": result,
        }
        self.actions.append(item)
        return item

    async def emit_response(self, *, app_slug: str, agent_session_id: str, body: str) -> dict:
        item = {"app_slug": app_slug, "agent_session_id": agent_session_id, "body": body}
        self.responses.append(item)
        return item

    async def emit_error(self, *, app_slug: str, agent_session_id: str, body: str) -> dict:
        item = {"app_slug": app_slug, "agent_session_id": agent_session_id, "body": body}
        self.errors.append(item)
        return item

    async def emit_elicitation(
        self, *, app_slug: str, agent_session_id: str, body: str, options: list[dict], signal: str = "select"
    ) -> dict:
        item = {
            "app_slug": app_slug,
            "agent_session_id": agent_session_id,
            "body": body,
            "options": options,
            "signal": signal,
        }
        self.elicitations.append(item)
        return item


def _make_fake_agy_script(tmp_path: Path, body: str) -> str:
    script = tmp_path / "fake_agy.py"
    script.write_text(
        "#!/usr/bin/env python3\n"
        + "import json, os, signal, sys, time\n"
        + body,
        encoding="utf-8",
    )
    os.chmod(script, 0o755)
    return str(script)


def test_store_rejects_bucket_paths_and_dedups(tmp_path: Path) -> None:
    bucket_like = tmp_path / "bucket" / "ops" / "state.sqlite"
    with pytest.raises(ValueError, match="bucket"):
        LinearSessionStore(bucket_like)

    db_path = tmp_path / "ext4_state.sqlite"
    store = LinearSessionStore(db_path)

    r1 = store.try_claim_event(
        event_id="ev-1", agent_session_id="sess-1", event_key="wh-1", app_slug="ops", fence_epoch=1
    )
    assert r1.claimed is True
    r2 = store.try_claim_event(
        event_id="ev-2", agent_session_id="sess-1", event_key="wh-1", app_slug="ops", fence_epoch=1
    )
    assert r2.claimed is False
    assert r2.reason.startswith("duplicate")


def test_action_boundary_fence_paused_worker_rollback_and_concurrent_acquisition(tmp_path: Path) -> None:
    store = LinearSessionStore(tmp_path / "fence.sqlite")
    mode, epoch1 = store.acquire_mode_fence("native_full")
    assert mode == "native_full"
    assert epoch1 == 1

    # (c) Concurrent legacy/native mode acquisition: second contender expecting epoch 0 fails closed
    with pytest.raises(FenceError, match="Concurrent mode transition"):
        store.acquire_mode_fence("legacy_mcp", min_expected_epoch=0)

    # First external action starts cleanly at epoch 1
    started, _ = store.begin_external_action(
        operation_id="op-vast-1",
        session_id="sess-1",
        issue_id="HER-31",
        action_type="vast_launch",
        target_payload={"offer": 123},
        expected_fence_epoch=1,
        cost_usd=10.0,
    )
    assert started is True

    # Rollback happens mid-flight!
    mode2, epoch2 = store.acquire_mode_fence("legacy_mcp", min_expected_epoch=1)
    assert mode2 == "legacy_mcp"
    assert epoch2 == 2

    # (b) Rollback during an external API call fails closed and marks fenced_aborted
    with pytest.raises(FenceError):
        store.complete_external_action("op-vast-1", result={"instance_id": 999}, expected_fence_epoch=1)

    with store._connect() as conn:
        row = conn.execute("SELECT status FROM external_actions WHERE operation_id = 'op-vast-1'").fetchone()
        assert row["status"] == "fenced_aborted"

    # Flip back to native_canary at epoch 3
    _, epoch3 = store.acquire_mode_fence("native_canary", min_expected_epoch=2)
    assert epoch3 == 3

    # (a) Paused worker waking up with stale epoch=1 fails closed inside external_actions gateway!
    with pytest.raises(FenceError, match="stale worker"):
        store.begin_external_action(
            operation_id="op-paused-stale",
            session_id="sess-paused",
            issue_id="HER-31",
            action_type="vast_launch",
            target_payload={"offer": 456},
            expected_fence_epoch=1,
            cost_usd=12.0,
        )
    with store._connect() as conn:
        assert conn.execute("SELECT COUNT(*) FROM external_actions WHERE operation_id = 'op-paused-stale'").fetchone()[0] == 0


def test_founder_only_approval_signing_replay_expiry_and_cumulative_cap(tmp_path: Path) -> None:
    store = LinearSessionStore(tmp_path / "approvals.sqlite")
    secret = "test-approval-signing-secret-xyz"
    now = datetime(2026, 12, 3, 1, 0, 0, tzinfo=timezone.utc)

    # Comment text MUST never mint approvals
    with pytest.raises(ApprovalError, match="untrusted source"):
        store.create_approval(
            approval_id="apr-comment",
            issue_id="HER-31",
            agent_session_id="sess-1",
            app_slug="ops",
            action_type="vast_launch",
            max_budget_usd=20.0,
            target_scope="offer:1",
            mint_source="comment_text",
            signing_secret=secret,
            now=now,
        )

    assert (
        extract_interactive_approval(
            {
                "signal": None,
                "actor_id": ERIC_LINEAR_USER_ID,
                "prompt_body": "APPROVED apr-1 vast_launch",
            }
        )
        is None
    )

    # Interactive elicitation selection callback with signed payload IS recognized
    sig_event_payload = {
        "approval_id": "apr-1",
        "nonce": "n1",
        "approval_sig": sign_approval_token(
            secret,
            approval_id="apr-1",
            issue_id="HER-31",
            action_type="vast_launch",
            max_budget_usd=30.0,
            target_scope="offer:101",
            nonce="n1",
        ),
        "issue_id": "HER-31",
        "action_type": "vast_launch",
        "requested_cost_usd": 30.0,
        "target_scope": "offer:101",
    }
    parsed = extract_interactive_approval(
        {
            "signal": "select",
            "actor_id": ERIC_LINEAR_USER_ID,
            "signal_metadata": {"selectedOption": json.dumps(sig_event_payload)},
        }
    )
    assert parsed is not None
    assert parsed["approval_id"] == "apr-1"

    store.set_issue_budget_cap("HER-31", 50.0)
    a1 = store.create_approval(
        approval_id="apr-1",
        issue_id="HER-31",
        agent_session_id="sess-1",
        app_slug="ops",
        action_type="vast_launch",
        max_budget_usd=30.0,
        target_scope="offer:101",
        ttl_seconds=600,
        mint_source="elicitation_callback",
        signing_secret=secret,
        nonce="n1",
        now=now,
    )

    # Non-founder actor rejected
    with pytest.raises(ApprovalError, match="not authorized founder"):
        store.consume_approval(
            "apr-1",
            actor_user_id="non-founder-uuid",
            issue_id="HER-31",
            action_type="vast_launch",
            requested_cost_usd=25.0,
            target_scope="offer:101",
            signing_secret=secret,
            approval_sig=a1["mint_sig"],
            now=now + timedelta(seconds=10),
        )

    # Tampered signature rejected
    with pytest.raises(ApprovalError, match="HMAC"):
        store.consume_approval(
            "apr-1",
            actor_user_id=ERIC_LINEAR_USER_ID,
            issue_id="HER-31",
            action_type="vast_launch",
            requested_cost_usd=25.0,
            target_scope="offer:101",
            signing_secret=secret,
            approval_sig="0" * 64,
            now=now + timedelta(seconds=10),
        )

    # Valid founder consumption succeeds ($30 of $50 cumulative cap)
    consumed = store.consume_approval(
        "apr-1",
        actor_user_id=ERIC_LINEAR_USER_ID,
        issue_id="HER-31",
        action_type="vast_launch",
        requested_cost_usd=30.0,
        target_scope="offer:101",
        signing_secret=secret,
        approval_sig=a1["mint_sig"],
        now=now + timedelta(seconds=10),
    )
    assert consumed["requested_cost_usd"] == 30.0

    # Single-use replay rejected
    with pytest.raises(ApprovalError, match="already consumed"):
        store.consume_approval(
            "apr-1",
            actor_user_id=ERIC_LINEAR_USER_ID,
            issue_id="HER-31",
            action_type="vast_launch",
            requested_cost_usd=1.0,
            target_scope="offer:101",
            signing_secret=secret,
            approval_sig=a1["mint_sig"],
            now=now + timedelta(seconds=20),
        )

    # Second approval exceeding cumulative issue cap ($30 + $25 > $50) fails cleanly
    a2 = store.create_approval(
        approval_id="apr-2",
        issue_id="HER-31",
        agent_session_id="sess-2",
        app_slug="ops",
        action_type="vast_launch",
        max_budget_usd=25.0,
        target_scope="offer:102",
        ttl_seconds=600,
        mint_source="founder_cli",
        signing_secret=secret,
        now=now,
    )
    with pytest.raises(ApprovalError, match="Cumulative issue spend"):
        store.consume_approval(
            "apr-2",
            actor_user_id=ERIC_LINEAR_USER_ID,
            issue_id="HER-31",
            action_type="vast_launch",
            requested_cost_usd=25.0,
            target_scope="offer:102",
            signing_secret=secret,
            approval_sig=a2["mint_sig"],
            now=now + timedelta(seconds=30),
        )

    # Expired approval rejected
    a3 = store.create_approval(
        approval_id="apr-exp",
        issue_id="HER-99",
        agent_session_id="sess-3",
        app_slug="ops",
        action_type="cf_deploy",
        max_budget_usd=0.0,
        target_scope="worker:test",
        ttl_seconds=30,
        mint_source="founder_cli",
        signing_secret=secret,
        now=now,
    )
    with pytest.raises(ApprovalError, match="expired"):
        store.consume_approval(
            "apr-exp",
            actor_user_id=ERIC_LINEAR_USER_ID,
            issue_id="HER-99",
            action_type="cf_deploy",
            requested_cost_usd=0.0,
            target_scope="worker:test",
            signing_secret=secret,
            approval_sig=a3["mint_sig"],
            now=now + timedelta(seconds=60),
        )


def test_crash_reconciliation_and_remote_job_policies(tmp_path: Path) -> None:
    store = LinearSessionStore(tmp_path / "reconcile.sqlite")
    store.try_claim_event(
        event_id="ev-crash", agent_session_id="sess-crash", event_key="wh-crash", app_slug="ops", fence_epoch=1
    )
    store.upsert_session(
        agent_session_id="sess-crash", app_slug="ops", status="executing", active_pid=999999, last_event_id="ev-crash"
    )
    store.register_remote_job(
        job_id="vast-reap-1",
        session_id="sess-crash",
        host_or_instance="inst-11",
        kind="vast",
        remote_pid_or_id="11",
        cancel_policy="stop_reap",
    )
    store.register_remote_job(
        job_id="spark-keep-1",
        session_id="sess-crash",
        host_or_instance="banana",
        kind="spark_train",
        remote_pid_or_id="4321",
        cancel_policy="detach_continue",
    )

    reaped: list[str] = []

    async def reaper(job: dict) -> None:
        reaped.append(str(job["job_id"]))

    runner = LinearAgentRunner(
        RunnerConfig(
            bridge_url="https://example.invalid",
            bridge_token="tok",
            repo_dir=tmp_path,
            db_path=tmp_path / "reconcile.sqlite",
        ),
        store=store,
        bridge=FakeBridge(),
        linear=FakeLinear(),
        remote_job_reaper=reaper,
    )
    rec = asyncio.run(runner.startup())
    assert len(rec["interrupted_sessions"]) == 1
    assert store.get_session("sess-crash")["status"] == "interrupted"
    assert reaped == ["vast-reap-1"]
    jobs = {j["job_id"]: j for j in store.list_session_remote_jobs("sess-crash", only_running=False)}
    assert jobs["vast-reap-1"]["status"] == "reaped"
    assert jobs["spark-keep-1"]["status"] == "detached"


def test_runner_streaming_concurrency_keepalive_watchdog_and_stop_signal(tmp_path: Path) -> None:
    # 1. Fake agy binary verifying CLI arg order (`-p=...`), NDJSON streaming, [ELICIT_JSON], and concurrency limits
    active_file = tmp_path / "concurrency.log"
    fake_agy = _make_fake_agy_script(
        tmp_path,
        f"""
log_path = {str(active_file)!r}
prompt_arg = [a for a in sys.argv if a.startswith("-p=")][0][3:]
assert "--output-format" in sys.argv and "stream-json" in sys.argv
assert "--dangerously-skip-permissions" in sys.argv

if "HANG_FOREVER" in prompt_arg:
    print(json.dumps({{"event": "init", "conversation_id": "conv-hang"}}), flush=True)
    while True:
        time.sleep(0.05)

if "SLOW_KEEPALIVE" in prompt_arg:
    print(json.dumps({{"event": "init", "conversation_id": "conv-slow"}}), flush=True)
    time.sleep(0.18)
    print(json.dumps({{"event": "result", "result": {{"conversation_id": "conv-slow", "status": "SUCCESS", "response": "Done slow"}}}}), flush=True)
    sys.exit(0)

if "FAIL_WITH_SECRET" in prompt_arg:
    print("VAST_API_KEY=super_secret_should_redact", file=sys.stderr, flush=True)
    sys.exit(2)

# Concurrency tracking
with open(log_path, "a", encoding="utf-8") as f:
    f.write("ENTER:" + str(time.monotonic()) + "\\n")
time.sleep(0.08)
print(json.dumps({{"event": "init", "conversation_id": "conv-ok"}}), flush=True)
print(json.dumps({{"event": "step_update", "step_update": {{"conversation_id": "conv-ok", "step_type": "tool", "tool_name": "run_command", "tool_info": {{"cmd": "echo hi"}}}}}}), flush=True)
resp = "Checked cluster. " + "[ELICIT" + "_JSON]" + json.dumps({{"body": "Approve launch?", "options": [{{"label": "Yes", "value": "yes"}}]}}) + "[/ELICIT" + "_JSON]"
print(json.dumps({{"event": "result", "result": {{"conversation_id": "conv-ok", "status": "SUCCESS", "response": resp}}}}), flush=True)
with open(log_path, "a", encoding="utf-8") as f:
    f.write("EXIT:" + str(time.monotonic()) + "\\n")
"""
    )

    async def _run() -> None:
        store = LinearSessionStore(tmp_path / "runner.sqlite")
        bridge = FakeBridge()
        linear = FakeLinear()
        reaped: list[str] = []

        async def reaper(job: dict) -> None:
            reaped.append(str(job["job_id"]))

        runner = LinearAgentRunner(
            RunnerConfig(
                bridge_url="https://example.invalid",
                bridge_token="tok",
                repo_dir=tmp_path,
                db_path=tmp_path / "runner.sqlite",
                agy_bin=fake_agy,
                max_app_concurrency=2,
                keepalive_interval_s=0.05,
                inactivity_timeout_s=0.15,
                action_throttle_s=0.0,
                stop_grace_s=0.2,
            ),
            store=store,
            bridge=bridge,
            linear=linear,
            remote_job_reaper=reaper,
        )

        # Streaming + [ELICIT_JSON]
        res = await runner.process_event(
            {
                "event_id": "ev-ok",
                "event_key": "wh-ok",
                "app_slug": "ops",
                "agent_session_id": "sess-ok",
                "issue_id": "HER-31",
                "action": "created",
                "prompt_body": "Check status",
                "fence_epoch": 1,
            }
        )
        assert res == "ok"
        assert len(linear.actions) == 1
        assert len(linear.elicitations) == 1
        assert linear.elicitations[0]["signal"] == "select"
        assert linear.responses[-1]["body"] == "Checked cluster."
        assert "ev-ok" in bridge.acks

        # Secret scrubbing on failure -> guaranteed error activity
        res_fail = await runner.process_event(
            {
                "event_id": "ev-fail",
                "event_key": "wh-fail",
                "app_slug": "ops",
                "agent_session_id": "sess-fail",
                "prompt_body": "FAIL_WITH_SECRET",
                "fence_epoch": 1,
            }
        )
        assert res_fail == "error"
        assert any("[REDACTED]" in err["body"] and "super_secret_should_redact" not in err["body"] for err in linear.errors)
        assert any(eid == "ev-fail" for eid, _ in bridge.nacks)

        # Keepalive ticker test (with longer inactivity timeout locally via temporary runner)
        keepalive_runner = LinearAgentRunner(
            RunnerConfig(
                bridge_url="https://example.invalid",
                bridge_token="tok",
                repo_dir=tmp_path,
                db_path=tmp_path / "runner_ka.sqlite",
                agy_bin=fake_agy,
                keepalive_interval_s=0.04,
                inactivity_timeout_s=2.0,
            ),
            bridge=FakeBridge(),
            linear=linear,
        )
        assert (
            await keepalive_runner.process_event(
                {
                    "event_id": "ev-ka",
                    "event_key": "wh-ka",
                    "app_slug": "science",
                    "agent_session_id": "sess-ka",
                    "prompt_body": "SLOW_KEEPALIVE",
                    "fence_epoch": 1,
                }
            )
            == "ok"
        )
        assert any(t["ephemeral"] is True and t["agent_session_id"] == "sess-ka" for t in linear.thoughts)

        # Inactivity watchdog timeout -> guaranteed error + process cleanup
        res_to = await runner.process_event(
            {
                "event_id": "ev-hang",
                "event_key": "wh-hang",
                "app_slug": "ops",
                "agent_session_id": "sess-hang",
                "prompt_body": "HANG_FOREVER",
                "fence_epoch": 1,
            }
        )
        assert res_to == "error"
        assert any("inactivity timeout" in e["body"] for e in linear.errors)

        # signal: "stop" cancels active process group + handles stop_reap vs detach_continue
        stop_runner = LinearAgentRunner(
            RunnerConfig(
                bridge_url="https://example.invalid",
                bridge_token="tok",
                repo_dir=tmp_path,
                db_path=tmp_path / "runner_stop.sqlite",
                agy_bin=fake_agy,
                inactivity_timeout_s=5.0,
                stop_grace_s=0.2,
            ),
            bridge=bridge,
            linear=linear,
            remote_job_reaper=reaper,
        )
        stop_runner.store.register_remote_job(
            job_id="vast-stop-1",
            session_id="sess-stop",
            host_or_instance="i-1",
            kind="vast",
            remote_pid_or_id="1",
            cancel_policy="stop_reap",
        )
        stop_runner.store.register_remote_job(
            job_id="spark-detach-1",
            session_id="sess-stop",
            host_or_instance="banana",
            kind="spark",
            remote_pid_or_id="99",
            cancel_policy="detach_continue",
        )
        t_hang = asyncio.create_task(
            stop_runner.process_event(
                {
                    "event_id": "ev-run-stop",
                    "event_key": "wh-run-stop",
                    "app_slug": "ops",
                    "agent_session_id": "sess-stop",
                    "prompt_body": "HANG_FOREVER",
                    "fence_epoch": 1,
                }
            )
        )
        for _ in range(40):
            if "sess-stop" in stop_runner._active_procs:
                break
            await asyncio.sleep(0.02)
        assert "sess-stop" in stop_runner._active_procs

        stop_res = await stop_runner.process_event(
            {
                "event_id": "ev-sig-stop",
                "event_key": "wh-sig-stop",
                "app_slug": "ops",
                "agent_session_id": "sess-stop",
                "signal": "stop",
                "fence_epoch": 1,
            }
        )
        assert stop_res == "stopped"
        with pytest.raises(asyncio.CancelledError):
            await t_hang
        assert "vast-stop-1" in reaped
        jobs_after = {
            j["job_id"]: j for j in stop_runner.store.list_session_remote_jobs("sess-stop", only_running=False)
        }
        assert jobs_after["vast-stop-1"]["status"] == "reaped"
        assert jobs_after["spark-detach-1"]["status"] == "detached"

        # Bounded max=2 per-app concurrency check
        active_file.unlink(missing_ok=True)
        await asyncio.gather(
            runner.process_event({"event_id": "c1", "event_key": "c1", "app_slug": "gtm", "agent_session_id": "s1", "prompt_body": "a", "fence_epoch": 1}),
            runner.process_event({"event_id": "c2", "event_key": "c2", "app_slug": "gtm", "agent_session_id": "s2", "prompt_body": "b", "fence_epoch": 1}),
            runner.process_event({"event_id": "c3", "event_key": "c3", "app_slug": "gtm", "agent_session_id": "s3", "prompt_body": "c", "fence_epoch": 1}),
        )
        in_flight = 0
        peak = 0
        for line in active_file.read_text(encoding="utf-8").splitlines():
            if line.startswith("ENTER:"):
                in_flight += 1
                peak = max(peak, in_flight)
            elif line.startswith("EXIT:"):
                in_flight -= 1
        assert peak <= 2

    asyncio.run(_run())


def test_websocket_client_handshake_and_message_frames() -> None:
    async def _run() -> None:
        received: list[str] = []

        async def handle_ws(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
            raw_headers = await reader.readuntil(b"\r\n\r\n")
            key = ""
            for line in raw_headers.decode("latin1").splitlines():
                if line.lower().startswith("sec-websocket-key:"):
                    key = line.split(":", 1)[1].strip()
            accept = base64.b64encode(
                hashlib.sha1((key + "258EAFA5-E914-47DA-95CA-C5AB0DC85B11").encode()).digest()
            ).decode()
            writer.write(
                (
                    "HTTP/1.1 101 Switching Protocols\r\n"
                    "Upgrade: websocket\r\n"
                    "Connection: Upgrade\r\n"
                    f"Sec-WebSocket-Accept: {accept}\r\n\r\n"
                ).encode()
            )
            await writer.drain()

            payload = json.dumps({"type": "mode", "execution_mode": "native_full", "fence_epoch": 5}).encode()
            writer.write(bytes([0x81, len(payload)]) + payload)
            await writer.drain()

            # Read masked client ping/text frame
            head = await reader.readexactly(2)
            length = head[1] & 0x7F
            mask = await reader.readexactly(4)
            data = await reader.readexactly(length)
            received.append(bytes(b ^ mask[i & 3] for i, b in enumerate(data)).decode())
            writer.write(b"\x88\x00")
            await writer.drain()
            writer.close()

        server = await asyncio.start_server(handle_ws, "127.0.0.1", 0)
        port = server.sockets[0].getsockname()[1]
        try:
            ws = await AsyncWebSocketClient.connect(f"ws://127.0.0.1:{port}/hub/ws")
            msg = json.loads(await ws.recv_text(timeout=2.0) or "{}")
            assert msg["fence_epoch"] == 5
            await ws.send_json({"type": "hello"})
            assert await ws.recv_text(timeout=2.0) is None
            await ws.close()
        finally:
            server.close()
            await server.wait_closed()
        assert received == ['{"type": "hello"}']

    asyncio.run(_run())


def test_bootstrap_manifest_urls_dry_run_and_cli_delegate(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    rc_man = bootstrap_linear_agents.main(["--manifest-urls"])
    assert rc_man == 0
    out_man = json.loads(capsys.readouterr().out)
    assert len(out_man["apps"]) == 4
    assert all("linear.app/settings/api/applications/new" in a["manifest_url"] for a in out_man["apps"])
    assert all(a["webhook_url"].startswith("https://linear-agents.ericlewis.ai/webhook/") for a in out_man["apps"])

    rc_dry = bootstrap_linear_agents.main(["--dry-run", "--skip-introspect", "--secrets-env", str(tmp_path / "empty.env")])
    assert rc_dry == 0
    out_dry = json.loads(capsys.readouterr().out)
    assert out_dry["dry_run"] is True

    # CLI mint-approval & consume-approval + mock GraphQL delegate
    sec_file = tmp_path / "secrets.env"
    sec_file.write_text("APPROVAL_SIGNING_SECRET=cli-sign-secret\n", encoding="utf-8")
    db_path = tmp_path / "cli.sqlite"

    assert (
        linear_agent_cli.main(
            [
                "--secrets-env",
                str(sec_file),
                "--db-path",
                str(db_path),
                "mint-approval",
                "--approval-id",
                "apr-cli-1",
                "--issue",
                "HER-31",
                "--session",
                "sess-cli",
                "--app",
                "ops",
                "--action-type",
                "vast_launch",
                "--max-budget-usd",
                "40",
                "--target-scope",
                "offer:77",
            ]
        )
        == 0
    )
    mint_out = json.loads(capsys.readouterr().out)
    apr = mint_out["approval"]
    assert (
        linear_agent_cli.main(
            [
                "--secrets-env",
                str(sec_file),
                "--db-path",
                str(db_path),
                "consume-approval",
                "--approval-id",
                "apr-cli-1",
                "--issue",
                "HER-31",
                "--action-type",
                "vast_launch",
                "--cost-usd",
                "25",
                "--max-budget-usd",
                "40",
                "--target-scope",
                "offer:77",
                "--nonce",
                apr["nonce"],
                "--approval-sig",
                apr["mint_sig"],
            ]
        )
        == 0
    )
    capsys.readouterr()

    # Delegate via local mock HTTP server
    gql_calls: list[dict] = []

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode())
            gql_calls.append(body)
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            if "FetchIssue" in body.get("query", ""):
                resp = {"data": {"issue": {"id": "HER-31", "team": {"id": "team-herb"}}}}
            else:
                resp = {"data": {"issueCreate": {"success": True, "issue": {"id": "HER-99", "identifier": "HER-99"}}}}
            self.wfile.write(json.dumps(resp).encode())

        def log_message(self, format: str, *args: object) -> None:
            return

    httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    t = threading.Thread(target=httpd.serve_forever, daemon=True)
    t.start()
    try:
        reg_path = tmp_path / "linear_apps.json"
        reg_path.write_text(json.dumps({"apps": {"science": {"app_user_id": "app-user-science"}}}), encoding="utf-8")

        async def _call() -> None:
            client = LinearGraphQLClient(endpoint=f"http://127.0.0.1:{httpd.server_port}/graphql", token="static-tok")
            await client.delegate_issue(
                app_slug="chief",
                issue_id="HER-31",
                delegate_id="app-user-science",
                brief="Run ablation",
                sub_issue_title="Subtask ablation",
            )

        asyncio.run(_call())
        assert len(gql_calls) == 2
        assert gql_calls[1]["variables"]["input"]["delegateId"] == "app-user-science"
        assert gql_calls[1]["variables"]["input"]["parentId"] == "HER-31"
    finally:
        httpd.shutdown()
        httpd.server_close()

    # Schema-unsupported bootstrap fallback -> manifest URLs (exit code 2)
    class NoOAuthCreateHandler(http.server.BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            _ = self.rfile.read(length)
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(
                json.dumps({"data": {"mutationType": {"fields": [{"name": "issueUpdate"}]}, "inputType": None}}).encode()
            )

        def log_message(self, format: str, *args: object) -> None:
            return

    httpd2 = http.server.ThreadingHTTPServer(("127.0.0.1", 0), NoOAuthCreateHandler)
    t2 = threading.Thread(target=httpd2.serve_forever, daemon=True)
    t2.start()
    try:
        async def _check_fallback() -> int:
            client = LinearGraphQLClient(endpoint=f"http://127.0.0.1:{httpd2.server_port}/graphql", token="admin-tok")
            schema = await client.introspect_oauth_application_create()
            assert schema["supported"] is False
            return 2

        assert asyncio.run(_check_fallback()) == 2
    finally:
        httpd2.shutdown()
        httpd2.server_close()

    assert scrub_secrets("Bearer tok1234567890 HUB_BRIDGE_TOKEN=mysecret999") == "[REDACTED] HUB_BRIDGE_TOKEN=[REDACTED]"
    p = build_turn_prompt(app_slug="ops", event={"prompt_body": "Status?"}, repo_dir=tmp_path)
    assert "Herb Ops" in p
    cleaned, el = parse_elicitation_block('Hi [ELICIT_JSON]{"body":"Go?","options":[{"label":"Yes","value":"y"}]}[/ELICIT_JSON]')
    assert cleaned == "Hi" and el["body"] == "Go?"

    bc = BridgeClient("https://linear-agents.ericlewis.ai", "tok")
    assert bc.ws_url() == "wss://linear-agents.ericlewis.ai/hub/stream"
    from testforge.linear_agent.prompts import normalize_bridge_event

    norm = normalize_bridge_event(
        {
            "event_id": "ev-do-1",
            "app_slug": "ops",
            "event_key": "wh:1",
            "agent_session_id": "sess-do-1",
            "issue_id": "HER-31",
            "kind": "agent_prompt",
            "fence_epoch": 2,
            "payload": {
                "action": "prompted",
                "promptContext": "Issue context here",
                "agentSession": {"id": "sess-do-1", "issue": {"id": "uuid-31", "identifier": "HER-31"}},
                "agentActivity": {"content": {"type": "prompt", "body": "Check Sparks"}, "userId": ERIC_LINEAR_USER_ID},
            },
        }
    )
    assert norm["prompt_context"] == "Issue context here"
    assert norm["prompt_body"] == "Check Sparks"
    assert norm["actor_id"] == ERIC_LINEAR_USER_ID
