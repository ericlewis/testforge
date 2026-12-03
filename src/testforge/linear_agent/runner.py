"""Persistent Native Linear Agent (`actor=app`) runner daemon for `testforge-hub`."""

from __future__ import annotations

import asyncio
import json
import os
import secrets
import signal
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Awaitable, Callable

from testforge.linear_agent.gateway import ActionGatewayServer
from testforge.linear_agent.linear_api import BridgeClient, LinearGraphQLClient
from testforge.linear_agent.prompts import (
    build_turn_prompt,
    extract_interactive_approval,
    normalize_bridge_event,
    parse_elicitation_block,
)
from testforge.linear_agent.sandbox import (
    assert_disjoint_code_roots,
    build_sandboxed_command,
    detect_os_sandbox_capabilities,
)
from testforge.linear_agent.security import (
    build_isolated_child_env,
    scrub_secrets,
    sign_session_fence_token,
)
from testforge.linear_agent.store import FenceError, LinearSessionStore
from testforge.linear_agent.ws_client import AsyncWebSocketClient

RemoteJobReaper = Callable[[dict[str, Any]], Awaitable[None]]


@dataclass
class RunnerConfig:
    bridge_url: str
    bridge_token: str
    repo_dir: Path
    db_path: Path
    agy_bin: str = "/home/ericlewis777_gmail_com/.local/bin/agy"
    allowed_apps: tuple[str, ...] = ("chief", "science", "ops", "gtm")
    max_app_concurrency: int = 2
    print_timeout_s: int = 1800
    inactivity_timeout_s: float = 1800.0
    keepalive_interval_s: float = 600.0
    heartbeat_interval_s: float = 30.0
    pull_interval_s: float = 20.0
    action_throttle_s: float = 2.5
    stop_grace_s: float = 5.0
    approval_signing_secret: str | None = None
    gateway_secret: str = ""
    isolated_runtime_root: Path | None = None
    runner_root: Path | None = None
    enforce_os_sandbox: bool = True
    m1_disable_side_effects: bool = True
    extra_env: dict[str, str] = field(default_factory=dict)


@dataclass
class _ActiveProcess:
    process: asyncio.subprocess.Process
    pgid: int
    cancel_requested: asyncio.Event = field(default_factory=asyncio.Event)


class LinearAgentRunner:
    """Async hub supervisor draining Cloudflare Bridge DO events into `agy` sessions."""

    def __init__(
        self,
        config: RunnerConfig,
        *,
        store: LinearSessionStore | None = None,
        bridge: BridgeClient | None = None,
        linear: LinearGraphQLClient | None = None,
        remote_job_reaper: RemoteJobReaper | None = None,
        gateway: ActionGatewayServer | None = None,
    ) -> None:
        self.config = config
        assert_disjoint_code_roots(config.repo_dir, runner_root=config.runner_root)
        self.store = store or LinearSessionStore(config.db_path)
        self.bridge = bridge or BridgeClient(config.bridge_url, config.bridge_token)
        self.linear = linear or LinearGraphQLClient(bridge_client=self.bridge)
        self.remote_job_reaper = remote_job_reaper
        self._gateway_secret = config.gateway_secret or secrets.token_hex(32)
        self.gateway = gateway or ActionGatewayServer(
            self.store,
            gateway_secret=self._gateway_secret,
            approval_signing_secret=config.approval_signing_secret,
            dry_actions=bool(config.m1_disable_side_effects),
        )

        self._session_locks: dict[str, asyncio.Lock] = {}
        self._app_semaphores: dict[str, asyncio.Semaphore] = {
            slug: asyncio.Semaphore(max(1, int(config.max_app_concurrency)))
            for slug in config.allowed_apps
        }
        self._active_procs: dict[str, _ActiveProcess] = {}
        self._inflight_tasks: set[asyncio.Task[Any]] = set()
        self._stop_event = asyncio.Event()
        self._ws_connected = False
        self.startup_reconciliation: dict[str, Any] = {}

    def _session_lock(self, session_id: str) -> asyncio.Lock:
        lock = self._session_locks.get(session_id)
        if lock is None:
            lock = asyncio.Lock()
            self._session_locks[session_id] = lock
        return lock

    def _app_semaphore(self, app_slug: str) -> asyncio.Semaphore:
        sem = self._app_semaphores.get(app_slug)
        if sem is None:
            sem = asyncio.Semaphore(max(1, int(self.config.max_app_concurrency)))
            self._app_semaphores[app_slug] = sem
        return sem

    def stop(self) -> None:
        self._stop_event.set()

    async def startup(self) -> dict[str, Any]:
        """Reconcile interrupted local turns & sync bridge execution_mode/fence_epoch."""
        rec = self.store.reconcile_interrupted_sessions()
        self.startup_reconciliation = rec

        for job in rec.get("orphaned_remote_jobs", []):
            policy = str(job.get("cancel_policy") or "stop_reap")
            if policy == "stop_reap":
                await self._reap_remote_job(job)
                self.store.update_remote_job_status(str(job["job_id"]), "reaped")
            else:
                self.store.update_remote_job_status(str(job["job_id"]), "detached")

        try:
            mode_info = await self.bridge.get_mode()
            self.store.update_fence_state(
                execution_mode=str(mode_info.get("execution_mode") or "legacy_mcp"),
                fence_epoch=int(mode_info.get("fence_epoch") or 0),
            )
        except Exception:
            pass
        rec["os_sandbox"] = detect_os_sandbox_capabilities()
        self.startup_reconciliation = rec
        self.gateway.start()
        return rec

    async def _reap_remote_job(self, job: dict[str, Any]) -> None:
        if self.remote_job_reaper is not None:
            await self.remote_job_reaper(job)

    async def handle_bridge_message(self, msg: dict[str, Any]) -> None:
        """Process a pushed WebSocket control/event frame from `LinearAgentBridgeDO`."""
        mtype = str(msg.get("type") or "")
        if mtype in ("mode", "mode_update", "hello"):
            if "execution_mode" in msg and "fence_epoch" in msg:
                self.store.update_fence_state(
                    execution_mode=str(msg.get("execution_mode") or "legacy_mcp"),
                    fence_epoch=int(msg.get("fence_epoch") or 0),
                )
            return
        if mtype == "event" and isinstance(msg.get("event"), dict):
            self._spawn_event_task(msg["event"])

    def _spawn_event_task(self, event: dict[str, Any]) -> asyncio.Task[Any]:
        task = asyncio.create_task(self.process_event(event))
        self._inflight_tasks.add(task)
        task.add_done_callback(self._inflight_tasks.discard)
        return task

    async def pull_once(self) -> int:
        """Pull queued/ready events from Bridge DO over HTTP fallback."""
        data = await self.bridge.pull_events(limit=20)
        if "execution_mode" in data and "fence_epoch" in data:
            self.store.update_fence_state(
                execution_mode=str(data["execution_mode"]),
                fence_epoch=int(data["fence_epoch"]),
            )
        events = list(data.get("events") or [])
        tasks = [self._spawn_event_task(ev) for ev in events if isinstance(ev, dict)]
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
        return len(tasks)

    async def run_forever(self) -> None:
        """Main supervisor loop: startup reconciliation, WS live stream, heartbeat & HTTP pull fallback."""
        await self.startup()
        backoff_s = 1.0
        try:
            while not self._stop_event.is_set():
                ws_task = asyncio.create_task(self._ws_loop())
                pull_task = asyncio.create_task(self._pull_loop())
                done, pending = await asyncio.wait(
                    {ws_task, pull_task}, return_when=asyncio.FIRST_COMPLETED
                )
                for p in pending:
                    p.cancel()
                await asyncio.gather(*pending, return_exceptions=True)
                for d in done:
                    _ = d.exception()
                if self._stop_event.is_set():
                    break
                await asyncio.sleep(backoff_s)
                backoff_s = min(30.0, backoff_s * 1.5)

            if self._inflight_tasks:
                await asyncio.gather(*list(self._inflight_tasks), return_exceptions=True)
        finally:
            self.gateway.stop()

    async def _pull_loop(self) -> None:
        while not self._stop_event.is_set():
            try:
                await self.pull_once()
            except Exception:
                pass
            try:
                await asyncio.wait_for(self._stop_event.wait(), timeout=self.config.pull_interval_s)
            except asyncio.TimeoutError:
                continue

    async def _ws_loop(self) -> None:
        ws = await AsyncWebSocketClient.connect(
            self.bridge.ws_url(),
            headers={"Authorization": f"Bearer {self.config.bridge_token}"},
        )
        self._ws_connected = True
        hb_task = asyncio.create_task(self._ws_heartbeat(ws))
        try:
            while not self._stop_event.is_set() and not ws.closed:
                raw = await ws.recv_text(timeout=self.config.heartbeat_interval_s * 2.5)
                if raw is None:
                    break
                try:
                    msg = json.loads(raw)
                except Exception:
                    continue
                if isinstance(msg, dict):
                    await self.handle_bridge_message(msg)
        finally:
            self._ws_connected = False
            hb_task.cancel()
            await asyncio.gather(hb_task, return_exceptions=True)
            await ws.close()

    async def _ws_heartbeat(self, ws: AsyncWebSocketClient) -> None:
        while not self._stop_event.is_set() and not ws.closed:
            await asyncio.sleep(self.config.heartbeat_interval_s)
            if ws.closed or self._stop_event.is_set():
                return
            try:
                await ws.send_json({"type": "heartbeat", "active_sessions": len(self._active_procs)})
            except Exception:
                return

    async def process_event(self, raw_event: dict[str, Any]) -> str:
        """Process a single bridge event with fencing, dedup, stop-signal propagation, and SLA guarantees."""
        event = normalize_bridge_event(raw_event)
        event_id = str(event.get("event_id") or "").strip()
        event_key = str(event.get("event_key") or event_id).strip()
        app_slug = str(event.get("app_slug") or "chief").strip()
        agent_session_id = str(event.get("agent_session_id") or "").strip()
        action = str(event.get("action") or "prompted").strip()
        kind = str(event.get("kind") or "").strip()
        signal_name = str(event.get("signal") or "").strip().lower()
        event_epoch = int(event.get("fence_epoch") or 0)

        cur_mode, cur_epoch = self.store.get_fence_state()
        if cur_mode == "legacy_mcp" or event_epoch < cur_epoch:
            if event_id:
                try:
                    await self.bridge.nack_event(event_id, f"fenced(mode={cur_mode},epoch={cur_epoch})")
                except Exception:
                    pass
            return "fenced"

        if signal_name == "stop":
            claim = self.store.try_claim_event(
                event_id=event_id,
                agent_session_id=agent_session_id,
                event_key=event_key,
                app_slug=app_slug,
                fence_epoch=event_epoch,
            )
            if not claim.claimed:
                if claim.reason.startswith("duplicate") and event_id:
                    await self.bridge.ack_event(event_id)
                return claim.reason
            await self._handle_stop_signal(
                event_id=event_id, app_slug=app_slug, agent_session_id=agent_session_id
            )
            return "stopped"

        if action == "cron_check" or kind == "cron_check":
            claim = self.store.try_claim_event(
                event_id=event_id,
                agent_session_id=agent_session_id or f"cron:{app_slug}",
                event_key=event_key,
                app_slug=app_slug,
                fence_epoch=event_epoch,
            )
            if claim.claimed:
                self.store.mark_event_finished(event_id, "done")
                await self.bridge.ack_event(event_id)
            return "cron_ok"

        claim = self.store.try_claim_event(
            event_id=event_id,
            agent_session_id=agent_session_id,
            event_key=event_key,
            app_slug=app_slug,
            fence_epoch=event_epoch,
        )
        if not claim.claimed:
            if claim.reason.startswith("duplicate") and event_id:
                await self.bridge.ack_event(event_id)
            return claim.reason

        session_lock = self._session_lock(agent_session_id)
        app_sem = self._app_semaphore(app_slug)
        async with session_lock:
            async with app_sem:
                return await self._execute_claimed_event(event, expected_fence_epoch=event_epoch)

    async def _handle_stop_signal(
        self, *, event_id: str, app_slug: str, agent_session_id: str
    ) -> None:
        active = self._active_procs.get(agent_session_id)
        if active is not None:
            active.cancel_requested.set()
            await self._terminate_process_group(active.process, active.pgid)

        jobs = self.store.list_session_remote_jobs(agent_session_id, only_running=True)
        reaped: list[str] = []
        detached: list[str] = []
        for job in jobs:
            policy = str(job.get("cancel_policy") or "stop_reap")
            job_id = str(job["job_id"])
            if policy == "stop_reap":
                await self._reap_remote_job(job)
                self.store.update_remote_job_status(job_id, "reaped")
                reaped.append(job_id)
            else:
                self.store.update_remote_job_status(job_id, "detached")
                detached.append(job_id)

        self.store.upsert_session(
            agent_session_id=agent_session_id,
            app_slug=app_slug,
            status="stopped",
            active_pid=None,
            last_event_id=event_id,
        )
        self.store.mark_event_finished(event_id, "stopped")

        if agent_session_id and not agent_session_id.startswith("cron:"):
            summary = f"Session `{agent_session_id}` stopped per user signal."
            if reaped:
                summary += f" Reaped jobs (`stop_reap`): {', '.join(reaped)}."
            if detached:
                summary += f" Preserved running jobs (`detach_continue`): {', '.join(detached)}."
            try:
                await self.linear.emit_response(
                    app_slug=app_slug, agent_session_id=agent_session_id, body=summary
                )
            except Exception:
                pass
        if event_id:
            await self.bridge.ack_event(event_id)

    async def _terminate_process_group(
        self, proc: asyncio.subprocess.Process, pgid: int
    ) -> None:
        if proc.returncode is not None:
            return
        try:
            os.killpg(pgid, signal.SIGTERM)
        except ProcessLookupError:
            return
        try:
            await asyncio.wait_for(proc.wait(), timeout=self.config.stop_grace_s)
        except asyncio.TimeoutError:
            try:
                os.killpg(pgid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            await proc.wait()

    async def _execute_claimed_event(
        self, event: dict[str, Any], *, expected_fence_epoch: int
    ) -> str:
        event_id = str(event.get("event_id") or "")
        app_slug = str(event.get("app_slug") or "chief")
        agent_session_id = str(event.get("agent_session_id") or "")
        issue_id = event.get("issue_id")
        try:
            self.store.assert_fence_active(expected_fence_epoch)
        except FenceError as exc:
            self.store.mark_event_finished(event_id, "fenced", str(exc))
            if event_id:
                await self.bridge.nack_event(event_id, str(exc))
            return "fenced"

        existing_session = self.store.get_session(agent_session_id)
        conv_id = str(existing_session["agy_conversation_id"]) if existing_session and existing_session.get("agy_conversation_id") else None

        approval_info = extract_interactive_approval(event)
        approval_prefix = ""
        if approval_info is not None:
            try:
                consumed = self.store.consume_approval(
                    approval_info["approval_id"],
                    actor_user_id=approval_info["actor_user_id"],
                    issue_id=approval_info["issue_id"],
                    action_type=approval_info["action_type"],
                    requested_cost_usd=approval_info["requested_cost_usd"],
                    target_scope=approval_info["target_scope"],
                    signing_secret=self.config.approval_signing_secret,
                    approval_sig=approval_info["approval_sig"],
                    expected_fence_epoch=expected_fence_epoch,
                )
                approval_prefix = (
                    f"[FOUNDER_APPROVAL_VERIFIED id={consumed['approval_id']} "
                    f"action={consumed['action_type']} budget_usd={consumed['max_budget_usd']:.2f} "
                    f"target={consumed['target_scope']}]\n\n"
                )
            except Exception as exc:
                msg = scrub_secrets(f"Founder approval rejected: {exc}")
                self.store.mark_event_finished(event_id, "failed", msg)
                await self.linear.emit_error(
                    app_slug=app_slug, agent_session_id=agent_session_id, body=msg
                )
                if event_id:
                    await self.bridge.ack_event(event_id)
                return "approval_rejected"

        prompt = approval_prefix + build_turn_prompt(
            app_slug=app_slug,
            event=event,
            repo_dir=self.config.repo_dir,
            session_id=agent_session_id,
        )

        self.store.upsert_session(
            agent_session_id=agent_session_id,
            agy_conversation_id=conv_id,
            issue_id=str(issue_id) if issue_id else None,
            app_slug=app_slug,
            status="executing",
            active_pid=None,
            last_event_id=event_id,
            fence_epoch=expected_fence_epoch,
        )

        try:
            result_conv_id, response_text = await self._run_agy_subprocess(
                app_slug=app_slug,
                agent_session_id=agent_session_id,
                prompt=prompt,
                conv_id=conv_id,
                issue_id=str(issue_id) if issue_id else None,
                event_id=event_id,
                expected_fence_epoch=expected_fence_epoch,
            )
            cleaned_text, elicit = parse_elicitation_block(response_text)
            if elicit is not None:
                await self.linear.emit_elicitation(
                    app_slug=app_slug,
                    agent_session_id=agent_session_id,
                    body=str(elicit["body"]),
                    options=list(elicit["options"]),
                )
            if cleaned_text or elicit is None:
                await self.linear.emit_response(
                    app_slug=app_slug,
                    agent_session_id=agent_session_id,
                    body=cleaned_text or "Completed turn cleanly.",
                )
            self.store.upsert_session(
                agent_session_id=agent_session_id,
                agy_conversation_id=result_conv_id or conv_id,
                issue_id=str(issue_id) if issue_id else None,
                app_slug=app_slug,
                status="idle",
                active_pid=None,
                last_event_id=event_id,
                fence_epoch=expected_fence_epoch,
            )
            self.store.mark_event_finished(event_id, "done")
            if event_id:
                await self.bridge.ack_event(event_id)
            return "ok"
        except asyncio.CancelledError:
            self.store.mark_event_finished(event_id, "stopped")
            raise
        except Exception as exc:
            err_msg = scrub_secrets(str(exc) or exc.__class__.__name__)
            self.store.upsert_session(
                agent_session_id=agent_session_id,
                agy_conversation_id=conv_id,
                issue_id=str(issue_id) if issue_id else None,
                app_slug=app_slug,
                status="error",
                active_pid=None,
                last_event_id=event_id,
                fence_epoch=expected_fence_epoch,
            )
            self.store.mark_event_finished(event_id, "failed", err_msg[:500])
            try:
                await self.linear.emit_error(
                    app_slug=app_slug,
                    agent_session_id=agent_session_id,
                    body=f"Agent runner failed cleanly: {err_msg}",
                )
            except Exception:
                pass
            if event_id:
                await self.bridge.nack_event(event_id, err_msg)
            return "error"

    async def _keepalive_loop(self, *, app_slug: str, agent_session_id: str) -> None:
        while True:
            await asyncio.sleep(self.config.keepalive_interval_s)
            try:
                await self.linear.emit_thought(
                    app_slug=app_slug,
                    agent_session_id=agent_session_id,
                    body=f"[{app_slug}] Still running turn on testforge-hub...",
                    ephemeral=True,
                )
            except Exception:
                pass

    async def _run_agy_subprocess(
        self,
        *,
        app_slug: str,
        agent_session_id: str,
        prompt: str,
        conv_id: str | None,
        issue_id: str | None,
        event_id: str,
        expected_fence_epoch: int,
    ) -> tuple[str | None, str]:
        cmd = [
            self.config.agy_bin,
            "--output-format",
            "stream-json",
            "--dangerously-skip-permissions",
            f"--print-timeout={int(self.config.print_timeout_s)}s",
        ]
        if conv_id:
            cmd.append(f"--conversation={conv_id}")
        cmd.append(f"-p={prompt}")

        gateway_url = self.gateway.start()
        session_fence_token = sign_session_fence_token(
            self._gateway_secret,
            session_id=agent_session_id,
            app_slug=app_slug,
            fence_epoch=expected_fence_epoch,
            expires_at_epoch_s=int(time.time()) + int(self.config.print_timeout_s) + 120,
        )
        runtime_root = self.config.isolated_runtime_root or (self.config.db_path.parent / "agy_isolated_homes")
        safe_session = "".join(c if c.isalnum() or c in ("-", "_") else "_" for c in agent_session_id)[:64] or "session"
        isolated_home = runtime_root / f"{app_slug}_{safe_session}"
        parent_env = os.environ.copy()
        env = build_isolated_child_env(
            parent_env,
            isolated_home=isolated_home,
            gateway_url=gateway_url,
            session_fence_token=session_fence_token,
        )
        launch_cmd = (
            build_sandboxed_command(
                cmd,
                repo_dir=self.config.repo_dir,
                isolated_home=isolated_home,
                db_dir=self.config.db_path.parent,
                runner_root=self.config.runner_root,
            )
            if self.config.enforce_os_sandbox
            else cmd
        )

        proc = await asyncio.create_subprocess_exec(
            *launch_cmd,
            cwd=str(self.config.repo_dir),
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            start_new_session=True,
            env=env,
        )
        pgid = os.getpgid(proc.pid)
        active = _ActiveProcess(process=proc, pgid=pgid)
        self._active_procs[agent_session_id] = active
        self.store.upsert_session(
            agent_session_id=agent_session_id,
            agy_conversation_id=conv_id,
            issue_id=issue_id,
            app_slug=app_slug,
            status="executing",
            active_pid=proc.pid,
            last_event_id=event_id,
            fence_epoch=expected_fence_epoch,
        )

        keepalive_task = asyncio.create_task(
            self._keepalive_loop(app_slug=app_slug, agent_session_id=agent_session_id)
        )
        last_action_emit = 0.0
        observed_conv_id = conv_id
        result_text = ""
        stderr_chunks: list[str] = []

        async def _drain_stderr() -> None:
            assert proc.stderr is not None
            while True:
                line = await proc.stderr.readline()
                if not line:
                    break
                if len(stderr_chunks) < 50:
                    stderr_chunks.append(line.decode("utf-8", errors="replace").rstrip())

        stderr_task = asyncio.create_task(_drain_stderr())

        try:
            assert proc.stdout is not None
            while True:
                if active.cancel_requested.is_set():
                    raise asyncio.CancelledError("stop signal received")
                try:
                    raw_line = await asyncio.wait_for(
                        proc.stdout.readline(), timeout=self.config.inactivity_timeout_s
                    )
                except asyncio.TimeoutError as exc:
                    await self._terminate_process_group(proc, pgid)
                    raise TimeoutError(
                        f"agy subprocess exceeded inactivity timeout ({self.config.inactivity_timeout_s}s)"
                    ) from exc

                if not raw_line:
                    break
                text_line = raw_line.decode("utf-8", errors="replace").strip()
                if not text_line:
                    continue
                try:
                    payload = json.loads(text_line)
                except Exception:
                    continue
                if isinstance(payload.get("conversation_id"), str) and payload["conversation_id"]:
                    observed_conv_id = payload["conversation_id"]
                ev_name = payload.get("event")
                if ev_name == "step_update":
                    su = payload.get("step_update") or {}
                    if isinstance(su.get("conversation_id"), str) and su["conversation_id"]:
                        observed_conv_id = su["conversation_id"]
                    if su.get("step_type") == "tool" and su.get("tool_name"):
                        now_m = time.monotonic()
                        if now_m - last_action_emit >= self.config.action_throttle_s:
                            last_action_emit = now_m
                            param = json.dumps(su.get("tool_info") or {}, sort_keys=True)[:300]
                            try:
                                await self.linear.emit_action(
                                    app_slug=app_slug,
                                    agent_session_id=agent_session_id,
                                    action=str(su["tool_name"]),
                                    parameter=param,
                                )
                            except Exception:
                                pass
                elif ev_name == "result":
                    res = payload.get("result") or {}
                    if isinstance(res.get("conversation_id"), str) and res["conversation_id"]:
                        observed_conv_id = res["conversation_id"]
                    if res.get("response"):
                        result_text = str(res["response"])
                    status = str(res.get("status") or "SUCCESS").upper()
                    if status not in ("SUCCESS", "OK"):
                        raise RuntimeError(f"agy result status={status}: {result_text[:400]}")

            rc = await proc.wait()
            await stderr_task
            if active.cancel_requested.is_set():
                raise asyncio.CancelledError("stop signal received")
            if rc != 0:
                stderr_tail = " | ".join(stderr_chunks[-5:])
                raise RuntimeError(f"agy exited with code {rc}: {scrub_secrets(stderr_tail)}")
            return observed_conv_id, result_text
        finally:
            keepalive_task.cancel()
            await asyncio.gather(keepalive_task, return_exceptions=True)
            if not stderr_task.done():
                stderr_task.cancel()
                await asyncio.gather(stderr_task, return_exceptions=True)
            self._active_procs.pop(agent_session_id, None)
