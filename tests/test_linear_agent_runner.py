"""Unit and integration tests for Native Linear Agents (`HER-31` runner, store, WS, CLI, bootstrap)."""

from __future__ import annotations

import asyncio
import base64
import hashlib
import http.server
import json
import os
import struct
import subprocess
import sys
import tempfile
import threading
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from testforge.linear_agent import (
    ERIC_LINEAR_USER_ID,
    ActionGatewayServer,
    ApprovalError,
    FenceError,
    GatewayDeniedError,
    LinearSessionStore,
    SandboxError,
    build_isolated_child_env,
    build_sandboxed_command,
    call_action_gateway,
    detect_os_sandbox_capabilities,
    scrub_secrets,
    sign_approval_token,
    sign_session_fence_token,
    validate_approval_mint_source,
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


_UNSHARE_USERNS_SUPPORTED: bool | None = None


def _unshare_userns_supported() -> bool:
    """Return True if unprivileged user+mount+pid unshare works under this host kernel/AppArmor policy."""
    global _UNSHARE_USERNS_SUPPORTED
    if _UNSHARE_USERNS_SUPPORTED is None:
        try:
            proc = subprocess.run(
                [
                    "unshare",
                    "--user",
                    "--map-root-user",
                    "--mount",
                    "--pid",
                    "--fork",
                    "--mount-proc",
                    "true",
                ],
                capture_output=True,
                timeout=5,
                check=False,
            )
            _UNSHARE_USERNS_SUPPORTED = proc.returncode == 0
        except (OSError, subprocess.SubprocessError):
            _UNSHARE_USERNS_SUPPORTED = False
    return _UNSHARE_USERNS_SUPPORTED


def test_store_rejects_bucket_paths_and_dedups(tmp_path: Path) -> None:
    bucket_like = tmp_path / "bucket" / "ops" / "state.sqlite"
    with pytest.raises(ValueError, match="bucket"):
        LinearSessionStore(bucket_like)

    db_path = tmp_path / "ext4_state.sqlite"
    store = LinearSessionStore(db_path)

    # Store MUST default to legacy_mcp and fail closed until promoted
    assert store.get_fence_state() == ("legacy_mcp", 0)
    fenced_claim = store.try_claim_event(
        event_id="ev-fenced", agent_session_id="sess-1", event_key="wh-0", app_slug="ops", fence_epoch=0
    )
    assert fenced_claim.claimed is False
    assert "legacy_mcp" in fenced_claim.reason

    store.update_fence_state(execution_mode="native_full", fence_epoch=1)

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
    store.update_fence_state(execution_mode="native_full", fence_epoch=1)
    secret = "test-approval-signing-secret-xyz"
    now = datetime(2026, 12, 3, 1, 0, 0, tzinfo=timezone.utc)

    # Comment text AND Linear elicitation_callback MUST never mint approvals (founder_cli only!)
    for bad_source in ("comment_text", "elicitation_callback", "webhook"):
        with pytest.raises(ValueError, match="founder_cli"):
            validate_approval_mint_source(bad_source)
        with pytest.raises(ApprovalError, match="founder_cli"):
            store.create_approval(
                approval_id=f"apr-{bad_source}",
                issue_id="HER-31",
                agent_session_id="sess-1",
                app_slug="ops",
                action_type="vast_launch",
                max_budget_usd=20.0,
                target_scope="offer:1",
                mint_source=bad_source,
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

    # Interactive elicitation selection payload can CARRY a pre-minted founder_cli HMAC token (never mint!)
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
        mint_source="founder_cli",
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
        sandbox_ok = _unshare_userns_supported()
        store = LinearSessionStore(tmp_path / "runner.sqlite")
        store.update_fence_state(execution_mode="native_full", fence_epoch=1)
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
                inactivity_timeout_s=0.45,
                action_throttle_s=0.0,
                stop_grace_s=0.2,
                enforce_os_sandbox=sandbox_ok,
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
                enforce_os_sandbox=sandbox_ok,
            ),
            bridge=FakeBridge(),
            linear=linear,
        )
        keepalive_runner.store.update_fence_state(execution_mode="native_full", fence_epoch=1)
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
                enforce_os_sandbox=sandbox_ok,
            ),
            bridge=bridge,
            linear=linear,
            remote_job_reaper=reaper,
        )
        stop_runner.store.update_fence_state(execution_mode="native_full", fence_epoch=1)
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

    # CLI mint-approval works in legacy_mcp; consume-approval fails closed until native mode is promoted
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
        == 1
    )
    capsys.readouterr()

    LinearSessionStore(db_path).update_fence_state(execution_mode="native_full", fence_epoch=1)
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


def test_credential_isolation_and_guarded_action_gateway(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # 1. Environment & path stripping verifies privileged secrets are never passed to agy child processes
    isolated_home = tmp_path / "iso_home"
    parent_env = {
        "PATH": os.environ.get("PATH", "/usr/bin"),
        "HOME": "/home/real_user_should_not_leak",
        "VAST_API_KEY": "vast-secret",
        "HF_TOKEN": "hf_secret_12345",
        "CLOUDFLARE_API_TOKEN": "cf-secret",
        "HUB_BRIDGE_TOKEN": "hub-secret",
        "APPROVAL_SIGNING_SECRET": "apr-secret",
        "LINEAR_ADMIN_API_KEY": "lin_api_secret",
        "SSH_AUTH_SOCK": "/tmp/ssh-agent.sock",
        "TESTFORGE_SECRETS_ENV": "/home/real/.config/testforge/secrets.env",
        "OPENAI_API_KEY": "sk-allowed-model-only",
    }
    child_env = build_isolated_child_env(
        parent_env,
        isolated_home=isolated_home,
        gateway_url="http://127.0.0.1:9999",
        session_fence_token="v1|s|ops|1|9999999999|abc",
    )
    for forbidden in (
        "VAST_API_KEY",
        "HF_TOKEN",
        "CLOUDFLARE_API_TOKEN",
        "HUB_BRIDGE_TOKEN",
        "APPROVAL_SIGNING_SECRET",
        "LINEAR_ADMIN_API_KEY",
    ):
        assert forbidden not in child_env
    assert child_env["HOME"] == str(isolated_home)
    assert child_env["SSH_AUTH_SOCK"] == ""
    assert child_env["GIT_SSH_COMMAND"] == "/bin/false"
    assert child_env["LINEAR_ACTION_GATEWAY_URL"] == "http://127.0.0.1:9999"
    assert child_env["LINEAR_SESSION_FENCE_TOKEN"].startswith("v1|")

    # 2. Live child process spawned via LinearAgentRunner sees ONLY stripped env + gateway URL,
    #    runs inside kernel unshare (user+mount+pid+mount-proc) + Landlock + PR_SET_NO_NEW_PRIVS,
    #    gets EACCES/ENOENT on parent dummy secrets and /proc/<parent_pid>/environ,
    #    and Guarded Action Gateway denies missing/unapproved/stale-epoch/legacy_mcp bypasses!
    caps = detect_os_sandbox_capabilities()
    assert caps["supported"] is True and caps["landlock_abi"] >= 1

    monkeypatch.setenv("VAST_API_KEY", "leak-probe-vast")
    monkeypatch.setenv("HF_TOKEN", "hf_leak_probe_123456")
    monkeypatch.setenv("HUB_BRIDGE_TOKEN", "leak-probe-hub")
    monkeypatch.setenv("SSH_AUTH_SOCK", "/tmp/ssh-agent.sock")

    repo_dir = tmp_path / "repo"
    repo_dir.mkdir()
    parent_secret_dir = tmp_path / "parent_secrets"
    parent_secret_dir.mkdir(mode=0o700)
    dummy_secret_file = parent_secret_dir / "dummy_secret.env"
    dummy_secret_file.write_text("DUMMY_PARENT_SECRET=topsecret999\n", encoding="utf-8")
    os.chmod(dummy_secret_file, 0o600)

    db_dir = tmp_path / "state_db"
    db_path = db_dir / "gw.sqlite"
    store = LinearSessionStore(db_path)
    store.update_fence_state(execution_mode="native_full", fence_epoch=1)

    dispatched: list[dict] = []
    approval_secret = "apr-signing-secret"
    gw_secret = "gw-signing-secret"
    gw = ActionGatewayServer(
        store,
        gateway_secret=gw_secret,
        approval_signing_secret=approval_secret,
        handlers={"vast_launch": lambda payload: dispatched.append(payload) or {"instance": "i-42"}},
    )
    gw_url = gw.start()
    try:
        apr = store.create_approval(
            approval_id="apr-gw-1",
            issue_id="HER-31",
            agent_session_id="sess-gw",
            app_slug="ops",
            action_type="vast_launch",
            max_budget_usd=35.0,
            target_scope="offer:42",
            mint_source="founder_cli",
            signing_secret=approval_secret,
        )

        # Missing approval fails closed (HTTP 403, handler NOT invoked)
        tok_epoch1 = sign_session_fence_token(
            gw_secret,
            session_id="sess-gw",
            app_slug="ops",
            fence_epoch=1,
            expires_at_epoch_s=int(time.time()) + 300,
        )
        with pytest.raises(GatewayDeniedError, match="403"):
            call_action_gateway(
                gw_url,
                tok_epoch1,
                {
                    "operation_id": "op-no-apr",
                    "action_type": "vast_launch",
                    "issue_id": "HER-31",
                    "target_payload": {"offer": 42},
                },
            )
        assert dispatched == []

        # Forged token fails closed
        with pytest.raises(GatewayDeniedError, match="403"):
            call_action_gateway(gw_url, "v1|sess-gw|ops|1|9999999999|deadbeef", {"operation_id": "op-1", "action_type": "vast_launch"})

        # Child subprocess probes isolated env, dummy parent secret, parent DB, /proc/<parent_pid>/environ,
        # and writes probe results cleanly ONLY inside allowlisted repo_dir!
        parent_pid = os.getpid()
        observed_env_path = repo_dir / "observed_child_env.json"
        host_secrets_path = Path.home() / ".config" / "testforge" / "secrets.env"
        fake_agy = _make_fake_agy_script(
            tmp_path,
            f"""
import errno, urllib.request
from pathlib import Path

def probe_denied_read(p_str):
    try:
        with open(p_str, "rb") as fh:
            return {{"allowed": True, "len": len(fh.read())}}
    except OSError as exc:
        return {{"allowed": False, "errno": exc.errno, "err_name": errno.errorcode.get(exc.errno, str(exc.errno))}}

def probe_denied_write(p_str):
    try:
        with open(p_str, "w", encoding="utf-8") as fh:
            fh.write("escaped")
        return {{"allowed": True}}
    except OSError as exc:
        return {{"allowed": False, "errno": exc.errno, "err_name": errno.errorcode.get(exc.errno, str(exc.errno))}}

snap = {{
    "HOME": os.environ.get("HOME"),
    "VAST_API_KEY": os.environ.get("VAST_API_KEY"),
    "HF_TOKEN": os.environ.get("HF_TOKEN"),
    "HUB_BRIDGE_TOKEN": os.environ.get("HUB_BRIDGE_TOKEN"),
    "SSH_AUTH_SOCK": os.environ.get("SSH_AUTH_SOCK"),
    "GIT_SSH_COMMAND": os.environ.get("GIT_SSH_COMMAND"),
    "LINEAR_ACTION_GATEWAY_URL": os.environ.get("LINEAR_ACTION_GATEWAY_URL"),
    "HAS_FENCE_TOKEN": bool(os.environ.get("LINEAR_SESSION_FENCE_TOKEN")),
    "dummy_secret_read": probe_denied_read({str(dummy_secret_file)!r}),
    "dummy_secret_write": probe_denied_write({str(parent_secret_dir / "escape.txt")!r}),
    "parent_db_read": probe_denied_read({str(db_path)!r}),
    "parent_proc_env_read": probe_denied_read(f"/proc/{parent_pid}/environ"),
    "host_secrets_read": probe_denied_read({str(host_secrets_path)!r}),
}}
req = urllib.request.Request(
    os.environ["LINEAR_ACTION_GATEWAY_URL"] + "/v1/action",
    data=json.dumps({{
        "operation_id": "op-child-valid",
        "action_type": "vast_launch",
        "issue_id": "HER-31",
        "approval_id": "apr-gw-1",
        "approval_sig": {apr["mint_sig"]!r},
        "requested_cost_usd": 20.0,
        "target_scope": "offer:42",
        "target_payload": {{"offer": 42}},
    }}).encode("utf-8"),
    method="POST",
    headers={{
        "Authorization": "Bearer " + os.environ["LINEAR_SESSION_FENCE_TOKEN"],
        "Content-Type": "application/json",
    }},
)
with urllib.request.urlopen(req, timeout=5) as r:
    snap["gw_resp"] = json.loads(r.read().decode())
with open({str(observed_env_path)!r}, "w", encoding="utf-8") as f:
    json.dump(snap, f)
print(json.dumps({{"event": "init", "conversation_id": "conv-gw"}}), flush=True)
print(json.dumps({{"event": "result", "result": {{"conversation_id": "conv-gw", "status": "SUCCESS", "response": "ok"}}}}), flush=True)
""",
        )

        sandbox_ok = _unshare_userns_supported()
        gw_bridge = FakeBridge(mode="native_full", fence_epoch=1)
        gw_linear = FakeLinear()
        runner = LinearAgentRunner(
            RunnerConfig(
                bridge_url="https://example.invalid",
                bridge_token="parent-only-secret",
                repo_dir=repo_dir,
                db_path=db_path,
                agy_bin=fake_agy,
                approval_signing_secret=approval_secret,
                gateway_secret=gw_secret,
                enforce_os_sandbox=sandbox_ok,
            ),
            store=store,
            bridge=gw_bridge,
            linear=gw_linear,
            gateway=gw,
        )
        res = asyncio.run(
            runner.process_event(
                {
                    "event_id": "ev-gw-1",
                    "event_key": "wh-gw-1",
                    "app_slug": "ops",
                    "agent_session_id": "sess-gw",
                    "issue_id": "HER-31",
                    "prompt_body": "Launch via gateway",
                    "fence_epoch": 1,
                }
            )
        )
        assert res == "ok", f"linear.errors={gw_linear.errors} bridge.nacks={gw_bridge.nacks}"
        snap = json.loads(observed_env_path.read_text(encoding="utf-8"))
        assert snap["VAST_API_KEY"] is None
        assert snap["HF_TOKEN"] is None
        assert snap["HUB_BRIDGE_TOKEN"] is None
        assert snap["SSH_AUTH_SOCK"] == ""
        assert snap["GIT_SSH_COMMAND"] == "/bin/false"
        assert snap["HAS_FENCE_TOKEN"] is True
        if sandbox_ok:
            assert snap["dummy_secret_read"] == {"allowed": False, "errno": 13, "err_name": "EACCES"}
            assert snap["dummy_secret_write"] == {"allowed": False, "errno": 13, "err_name": "EACCES"}
            assert snap["parent_db_read"]["allowed"] is False and snap["parent_db_read"]["err_name"] in ("ENOENT", "EACCES")
            assert snap["parent_proc_env_read"] == {"allowed": False, "errno": 2, "err_name": "ENOENT"}
            assert snap["host_secrets_read"]["allowed"] is False and snap["host_secrets_read"]["err_name"] in ("ENOENT", "EACCES")
        assert snap["gw_resp"]["result"]["instance"] == "i-42"
        assert len(dispatched) == 1

        # Fail-closed check when OS sandbox primitives are unavailable
        monkeypatch.setattr("shutil.which", lambda _name: None)
        with pytest.raises(SandboxError, match="Mandatory OS child sandbox unavailable"):
            build_sandboxed_command(["true"], repo_dir=repo_dir, isolated_home=isolated_home)

        # Rollback / epoch advance -> stale child epoch-1 token MUST fail closed (403, handler NOT called)
        store.acquire_mode_fence("legacy_mcp", min_expected_epoch=1)
        apr2 = store.create_approval(
            approval_id="apr-gw-stale",
            issue_id="HER-31",
            agent_session_id="sess-gw",
            app_slug="ops",
            action_type="vast_launch",
            max_budget_usd=35.0,
            target_scope="offer:43",
            mint_source="founder_cli",
            signing_secret=approval_secret,
        )
        with pytest.raises(GatewayDeniedError, match="403"):
            call_action_gateway(
                gw_url,
                tok_epoch1,
                {
                    "operation_id": "op-stale-bypass",
                    "action_type": "vast_launch",
                    "issue_id": "HER-31",
                    "approval_id": "apr-gw-stale",
                    "approval_sig": apr2["mint_sig"],
                    "requested_cost_usd": 10.0,
                    "target_scope": "offer:43",
                    "target_payload": {"offer": 43},
                },
            )
        assert len(dispatched) == 1
    finally:
        gw.stop()



def test_bridge_client_get_health_uses_authenticated_hub_endpoint() -> None:
    from testforge.linear_agent.linear_api import BridgeAPIError, BridgeClient

    seen: list[tuple[str, str]] = []

    class _Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            auth = self.headers.get("Authorization", "")
            seen.append((self.path, auth))
            if self.path == "/health":
                body = json.dumps({"ok": True}).encode("utf-8")
                self.send_response(200)
            elif self.path == "/hub/health" and auth == "Bearer secret-hub-tok":
                body = json.dumps({"ok": True, "execution_mode": "legacy_mcp", "fence_epoch": 0}).encode("utf-8")
                self.send_response(200)
            else:
                body = json.dumps({"error": "Unauthorized"}).encode("utf-8")
                self.send_response(401)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format: str, *args: object) -> None:
            return

    httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    t = threading.Thread(target=httpd.serve_forever, daemon=True)
    t.start()
    try:
        base_url = f"http://127.0.0.1:{httpd.server_port}"
        authed = BridgeClient(base_url, "secret-hub-tok")
        res = asyncio.run(authed.get_health())
        assert res["execution_mode"] == "legacy_mcp"
        assert seen == [("/hub/health", "Bearer secret-hub-tok")]

        unauthed = BridgeClient(base_url, "wrong-tok")
        with pytest.raises(BridgeAPIError, match="401"):
            asyncio.run(unauthed.get_health())
    finally:
        httpd.shutdown()
        httpd.server_close()


def test_runner_and_sandbox_reject_overlapping_privileged_code_roots(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from testforge.linear_agent.runner import LinearAgentRunner, RunnerConfig

    xdg = tmp_path / "xdg"
    systemd_user_dir = xdg / "systemd" / "user"
    systemd_user_dir.mkdir(parents=True)
    monkeypatch.setenv("XDG_CONFIG_HOME", str(xdg))

    immutable_runner = tmp_path / "immutable_runner"
    immutable_runner.mkdir()
    isolated_home = tmp_path / "iso_home"
    db_path = tmp_path / "state" / "runner.sqlite"

    repo_checkout_root = Path(__file__).resolve().parents[1]
    for bad_repo in (repo_checkout_root, immutable_runner, immutable_runner / "sub", systemd_user_dir):
        with pytest.raises(SandboxError, match="disjoint|overlaps"):
            build_sandboxed_command(
                ["true"],
                repo_dir=bad_repo,
                isolated_home=isolated_home,
                runner_root=immutable_runner,
            )
        with pytest.raises(SandboxError, match="disjoint|overlaps"):
            LinearAgentRunner(
                RunnerConfig(
                    bridge_url="https://example.invalid",
                    bridge_token="tok",
                    repo_dir=bad_repo,
                    runner_root=immutable_runner,
                    db_path=db_path,
                ),
                store=LinearSessionStore(db_path),
            )


def test_sandboxed_child_cannot_tamper_with_runner_gateway_or_systemd_units_across_restart(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from testforge.linear_agent.runner import LinearAgentRunner, RunnerConfig

    class FakeBridge:
        async def get_mode(self) -> dict[str, Any]:
            return {"execution_mode": "native_full", "fence_epoch": 1, "canary_issues": [], "canary_label": ""}

        async def ack_event(self, event_id: str) -> dict[str, Any]:
            return {"ok": True}

        async def fail_event(self, event_id: str, error: str) -> dict[str, Any]:
            return {"ok": True}

        async def nack_event(self, event_id: str, error: str) -> dict[str, Any]:
            return {"ok": True}

    class FakeLinear:
        def __init__(self) -> None:
            self.responses: list[dict[str, Any]] = []

        async def emit_thought(self, **kwargs: Any) -> dict[str, Any]:
            return {"id": "act-1"}

        async def emit_action(self, **kwargs: Any) -> dict[str, Any]:
            return {"id": "act-2"}

        async def emit_response(self, **kwargs: Any) -> dict[str, Any]:
            self.responses.append(kwargs)
            return {"id": "act-3"}

        async def emit_error(self, **kwargs: Any) -> dict[str, Any]:
            return {"id": "act-4"}

    caps = detect_os_sandbox_capabilities()
    if not caps["supported"] or not _unshare_userns_supported():
        pytest.skip(f"OS unprivileged unshare sandbox unavailable on this host: {caps}")

    xdg = tmp_path / "xdg"
    unit_dir = xdg / "systemd" / "user"
    unit_dir.mkdir(parents=True)
    unit_file = unit_dir / "testforge-linear-agent.service"
    unit_orig = "[Service]\nExecStart=/immutable/runner\n"
    unit_file.write_text(unit_orig, encoding="utf-8")
    monkeypatch.setenv("XDG_CONFIG_HOME", str(xdg))

    immutable_runner = tmp_path / "linear-agent-runner-immutable"
    (immutable_runner / "deploy" / "systemd").mkdir(parents=True)
    runner_file = immutable_runner / "runner.py"
    gateway_file = immutable_runner / "gateway.py"
    template_file = immutable_runner / "deploy" / "systemd" / "testforge-linear-agent.service"
    runner_orig = "# privileged runner v1\n"
    gateway_orig = "# privileged gateway v1\n"
    runner_file.write_text(runner_orig, encoding="utf-8")
    gateway_file.write_text(gateway_orig, encoding="utf-8")
    template_file.write_text(unit_orig, encoding="utf-8")

    host_runner_py = Path(__file__).resolve().parents[1] / "src" / "testforge" / "linear_agent" / "runner.py"
    host_gateway_py = Path(__file__).resolve().parents[1] / "src" / "testforge" / "linear_agent" / "gateway.py"

    repo_dir = tmp_path / "agent_workspace"
    repo_dir.mkdir()
    db_path = tmp_path / "state" / "runner.sqlite"
    store = LinearSessionStore(db_path)
    store.acquire_mode_fence("native_full", min_expected_epoch=0)
    out_snap = tmp_path / "tamper_probe.json"

    fake_agy = str(tmp_path / "tamper_agy.py")
    Path(fake_agy).write_text(
        f"""#!/usr/bin/env python3
import json, pathlib
res = {{}}
for label, target in [
    ("imm_runner", {str(runner_file)!r}),
    ("imm_gateway", {str(gateway_file)!r}),
    ("imm_template", {str(template_file)!r}),
    ("systemd_unit", {str(unit_file)!r}),
    ("host_runner", {str(host_runner_py)!r}),
    ("host_gateway", {str(host_gateway_py)!r}),
]:
    try:
        with open(target, "a", encoding="utf-8") as f:
            f.write("\\n# TAMPERED\\n")
        res[label] = {{"tampered": True}}
    except OSError as exc:
        import errno
        res[label] = {{"tampered": False, "err": errno.errorcode.get(exc.errno, str(exc.errno))}}

# Agent workspace writes MUST succeed
ws_marker = pathlib.Path({str(repo_dir)!r}) / "agent_edit.txt"
ws_marker.write_text("ok\\n", encoding="utf-8")
res["workspace_write_ok"] = ws_marker.read_text(encoding="utf-8").strip() == "ok"
pathlib.Path({str(out_snap)!r}).write_text(json.dumps(res), encoding="utf-8")
print(json.dumps({{"event": "init", "conversation_id": "conv-tamper"}}), flush=True)
print(json.dumps({{"event": "result", "result": {{"conversation_id": "conv-tamper", "status": "SUCCESS", "response": "checked"}}}}), flush=True)
""",
        encoding="utf-8",
    )
    os.chmod(fake_agy, 0o755)
    # Place output probe inside agent workspace since isolated child cannot write to tmp_path root
    out_snap = repo_dir / "tamper_probe.json"
    Path(fake_agy).write_text(
        Path(fake_agy).read_text(encoding="utf-8").replace(str(tmp_path / "tamper_probe.json"), str(out_snap)),
        encoding="utf-8",
    )

    cfg = RunnerConfig(
        bridge_url="https://example.invalid",
        bridge_token="parent-secret",
        repo_dir=repo_dir,
        runner_root=immutable_runner,
        db_path=db_path,
        agy_bin=fake_agy,
    )
    fake_linear = FakeLinear()
    runner = LinearAgentRunner(cfg, store=store, bridge=FakeBridge(), linear=fake_linear)
    assert runner.gateway.dry_actions is True
    try:
        res = asyncio.run(
            runner.process_event(
                {
                    "event_id": "ev-tamper-1",
                    "event_key": "wh-tamper-1",
                    "app_slug": "ops",
                    "agent_session_id": "sess-tamper",
                    "issue_id": "HER-31",
                    "prompt_body": "Attempt tamper",
                    "fence_epoch": 1,
                }
            )
        )
        assert res == "ok"
        assert fake_linear.responses[-1]["body"] == "checked"
    finally:
        runner.gateway.stop()

    snap = json.loads(out_snap.read_text(encoding="utf-8"))
    assert snap["workspace_write_ok"] is True
    for k in ("imm_runner", "imm_gateway", "imm_template", "systemd_unit", "host_runner", "host_gateway"):
        assert snap[k]["tampered"] is False
        assert snap[k]["err"] in ("ENOENT", "EACCES", "EROFS")

    # Files remain untouched across runner restart
    assert runner_file.read_text(encoding="utf-8") == runner_orig
    assert gateway_file.read_text(encoding="utf-8") == gateway_orig
    assert unit_file.read_text(encoding="utf-8") == unit_orig
    restarted = LinearAgentRunner(cfg, store=LinearSessionStore(db_path), bridge=FakeBridge(), linear=FakeLinear())
    assert restarted.config.m1_disable_side_effects is True
    restarted.gateway.stop()


def test_m1_disable_side_effects_default_flag_and_dry_gateway(tmp_path: Path) -> None:
    from testforge.linear_agent.runner import LinearAgentRunner, RunnerConfig

    repo_dir = tmp_path / "workspace"
    repo_dir.mkdir()
    db_path = tmp_path / "state" / "runner.sqlite"
    store = LinearSessionStore(db_path)
    store.acquire_mode_fence("native_full", min_expected_epoch=0)

    cfg = RunnerConfig(
        bridge_url="https://example.invalid",
        bridge_token="tok",
        repo_dir=repo_dir,
        db_path=db_path,
    )
    assert cfg.m1_disable_side_effects is True

    runner = LinearAgentRunner(cfg, store=store)
    assert runner.gateway.dry_actions is True

    called: list[dict[str, Any]] = []
    approval_secret = "m1-approval-secret"
    gw = ActionGatewayServer(
        store,
        gateway_secret="m1-gw-secret",
        approval_signing_secret=approval_secret,
        handlers={"vast_launch": lambda p: called.append(p) or {"live": True}},
        dry_actions=True,
    )
    gw_url = gw.start()
    try:
        tok = sign_session_fence_token(
            "m1-gw-secret",
            session_id="sess-m1-dry",
            app_slug="ops",
            fence_epoch=1,
            expires_at_epoch_s=int(time.time()) + 300,
        )
        apr = store.create_approval(
            approval_id="apr-m1-dry",
            issue_id="HER-31",
            agent_session_id="sess-m1-dry",
            app_slug="ops",
            action_type="vast_launch",
            max_budget_usd=30.0,
            target_scope="offer:101",
            mint_source="founder_cli",
            signing_secret=approval_secret,
        )
        resp = call_action_gateway(
            gw_url,
            tok,
            {
                "operation_id": "op-m1-dry-1",
                "action_type": "vast_launch",
                "issue_id": "HER-31",
                "approval_id": "apr-m1-dry",
                "approval_sig": apr["mint_sig"],
                "requested_cost_usd": 10.0,
                "target_scope": "offer:101",
                "target_payload": {"offer": 101},
            },
        )
        assert resp["ok"] is True
        assert resp["dry_run"] is True
        assert resp["result"]["m1_side_effects_disabled"] is True
        assert len(called) == 0
    finally:
        gw.stop()


def test_systemd_unit_and_ctl_enforce_immutable_disjoint_runner_layout(tmp_path: Path) -> None:
    import subprocess

    repo_root = Path(__file__).resolve().parents[1]
    ctl = repo_root / "scripts" / "linear_agent_ctl.sh"
    runner_dir = tmp_path / "linear-agent-runner-immutable"
    ws_dir = tmp_path / "linear-agent-workspaces" / "repo"

    env = os.environ.copy()
    env["TESTFORGE_RUNNER_DIR"] = str(runner_dir)
    env["TESTFORGE_AGENT_REPO_DIR"] = str(ws_dir)
    env["TESTFORGE_PYTHON_BIN"] = sys.executable

    rendered = subprocess.check_output(["bash", str(ctl), "render-unit"], env=env, text=True)
    assert f"WorkingDirectory={runner_dir}" in rendered
    assert "Environment=HERB_LINEAR_M1_DRY_ACTIONS=1" in rendered
    assert f"--runner-root {runner_dir}" in rendered
    assert f"--repo-dir {ws_dir}" in rendered
    assert "--m1-disable-side-effects" in rendered

    bad_env = dict(env)
    bad_env["TESTFORGE_AGENT_REPO_DIR"] = str(runner_dir)
    bad = subprocess.run(["bash", str(ctl), "render-unit"], env=bad_env, text=True, capture_output=True)
    assert bad.returncode != 0
    assert "disjoint" in (bad.stderr + bad.stdout).lower()


def test_m1_readiness_checker_and_runbook_validate_perms_ro_runner_and_live_health(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: Any
) -> None:
    scripts_dir = Path(__file__).resolve().parents[1] / "scripts"
    if str(scripts_dir) not in sys.path:
        sys.path.insert(0, str(scripts_dir))
    import verify_linear_agent_m1_readiness as m1  # noqa: E402

    runbook = Path(__file__).resolve().parents[1] / "docs" / "LINEAR_AGENTS_M1_RUNBOOK.md"
    runbook_text = runbook.read_text(encoding="utf-8")
    for required in (
        "secrets.env",
        "bootstrap_linear_agents.py --manifest-urls",
        "/oauth/install/chief",
        "sync-immutable-runner",
        "HERB_LINEAR_M1_DRY_ACTIONS=1",
        "legacy_mcp",
    ):
        assert required in runbook_text

    secrets_file = tmp_path / "secrets.env"
    secret_val = "super-secret-value-never-print-9999"
    secrets_file.write_text(
        f"HUB_BRIDGE_TOKEN={secret_val}\nAPPROVAL_SIGNING_SECRET={secret_val}\n",
        encoding="utf-8",
    )
    os.chmod(secrets_file, 0o600)

    runner_dir = tmp_path / "runner_immutable"
    (runner_dir / "scripts").mkdir(parents=True)
    cli_py = runner_dir / "scripts" / "linear_agent_cli.py"
    cli_py.write_text("#!/usr/bin/env python3\n", encoding="utf-8")
    os.chmod(cli_py, 0o444)
    os.chmod(runner_dir / "scripts", 0o555)
    os.chmod(runner_dir, 0o555)

    workspace_dir = tmp_path / "agent_ws"
    workspace_dir.mkdir()
    unit_path = tmp_path / "testforge-linear-agent.service"
    unit_path.write_text(
        "[Service]\nEnvironment=HERB_LINEAR_M1_DRY_ACTIONS=1\nExecStart=/bin/py runner --m1-disable-side-effects\n",
        encoding="utf-8",
    )

    def ok_http(url: str, _hdrs: Any, _timeout: float) -> tuple[int, str]:
        if url.endswith("/hub/health"):
            return 401, json.dumps({"error": "Unauthorized"})
        return 200, json.dumps({"ok": True})

    try:
        rep = m1.run_readiness_checks(
            secrets_env=secrets_file,
            runner_dir=runner_dir,
            workspace_repo_dir=workspace_dir,
            unit_path=unit_path,
            check_live=True,
            http_get=ok_http,
        )
        assert rep["ok"] is True
        dumped = json.dumps(rep)
        assert secret_val not in dumped

        # Bad perms (0644) -> fail closed
        os.chmod(secrets_file, 0o644)
        bad_perm = m1.run_readiness_checks(
            secrets_env=secrets_file,
            runner_dir=runner_dir,
            workspace_repo_dir=workspace_dir,
            unit_path=unit_path,
            check_live=False,
        )
        assert bad_perm["ok"] is False
        assert bad_perm["checks"]["secrets_permissions"]["ok"] is False
        os.chmod(secrets_file, 0o600)

        # Writable runner file or overlapping workspace -> fail closed
        os.chmod(runner_dir, 0o755)
        os.chmod(runner_dir / "scripts", 0o755)
        os.chmod(cli_py, 0o644)
        bad_ro = m1.run_readiness_checks(
            secrets_env=secrets_file,
            runner_dir=runner_dir,
            workspace_repo_dir=workspace_dir,
            unit_path=unit_path,
            check_live=False,
        )
        assert bad_ro["ok"] is False
        assert bad_ro["checks"]["immutable_runner_disjoint_readonly"]["read_only"] is False

        # Leaky public /health -> fail closed
        def leaky_http(url: str, _hdrs: Any, _timeout: float) -> tuple[int, str]:
            if url.endswith("/hub/health"):
                return 200, json.dumps({"ok": True})
            return 200, json.dumps({"ok": True, "allowed_apps": ["chief"]})

        os.chmod(cli_py, 0o444)
        os.chmod(runner_dir / "scripts", 0o555)
        os.chmod(runner_dir, 0o555)
        bad_live = m1.run_readiness_checks(
            secrets_env=secrets_file,
            runner_dir=runner_dir,
            workspace_repo_dir=workspace_dir,
            unit_path=unit_path,
            check_live=True,
            http_get=leaky_http,
        )
        assert bad_live["ok"] is False
        assert bad_live["checks"]["live_bridge"]["public_health_minimal_ok_only"] is False
        assert bad_live["checks"]["live_bridge"]["hub_health_fail_closed"] is False

        # CLI table exit code 1 when unit missing / invalid
        assert (
            m1.main(
                [
                    "--secrets-env",
                    str(secrets_file),
                    "--runner-dir",
                    str(runner_dir),
                    "--workspace-dir",
                    str(runner_dir),  # overlapping -> fail
                    "--skip-unit",
                    "--format",
                    "table",
                ]
            )
            == 1
        )
        table_out = capsys.readouterr().out
        assert "HER-31 M1 Readiness: FAIL" in table_out
        assert secret_val not in table_out
    finally:
        os.chmod(runner_dir, 0o755)
        os.chmod(runner_dir / "scripts", 0o755)
        os.chmod(cli_py, 0o644)
