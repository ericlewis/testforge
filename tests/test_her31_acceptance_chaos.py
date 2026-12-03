"""Her-31 end-to-end 8-step chaos & multi-agent delegation acceptance tests (`$0` local hermetic).

Exercises the complete native Linear Agent lifecycle against real spawned
`LinearAgentRunner` OS subprocesses (`unshare` + Landlock child sandbox),
real SQLite WAL state + crash reconciliation, real `ActionGatewayServer`
idempotent `operation_id` deduplication across `SIGKILL`, and fail-closed
`founder_cli`-only approval enforcement.
"""

from __future__ import annotations

import asyncio
import base64
import hashlib
import http.server
import json
import os
import signal
import sqlite3
import struct
import subprocess
import sys
import threading
import time
import urllib.parse
from pathlib import Path
from typing import Any

import pytest

_SRC_DIR = Path(__file__).resolve().parents[1] / "src"
_SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "scripts"
for _p in (_SRC_DIR, _SCRIPTS_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import linear_agent_cli
from testforge.linear_agent.gateway import ActionGatewayServer, GatewayDeniedError, call_action_gateway
from testforge.linear_agent.linear_api import BridgeClient, LinearGraphQLClient
from testforge.linear_agent.prompts import extract_interactive_approval
from testforge.linear_agent.security import (
    ERIC_LINEAR_USER_ID,
    sign_session_fence_token,
    validate_approval_mint_source,
)
from testforge.linear_agent.store import ApprovalError, LinearSessionStore

_APP_USER_IDS = {
    "chief": "app-user-chief",
    "science": "app-user-science",
    "ops": "app-user-ops",
    "gtm": "app-user-gtm",
}
_USER_ID_TO_APP = {v: k for k, v in _APP_USER_IDS.items()}
_WS_GUID = "258EAFA5-E914-47DA-95CA-C5AB0DC85B11"
_UNSHARE_USERNS_SUPPORTED: bool | None = None


def _unshare_userns_supported() -> bool:
    """Return True if unprivileged user+mount+pid unshare works under this host kernel/AppArmor policy."""
    global _UNSHARE_USERNS_SUPPORTED
    if _UNSHARE_USERNS_SUPPORTED is None:
        import subprocess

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


def _ws_encode_text(text: str) -> bytes:
    payload = text.encode("utf-8")
    n = len(payload)
    if n < 126:
        header = bytes([0x81, n])
    elif n < 65536:
        header = struct.pack("!BBH", 0x81, 126, n)
    else:
        header = struct.pack("!BBQ", 0x81, 127, n)
    return header + payload


def _ws_read_frame(conn: Any) -> tuple[int, bytes] | None:
    """Read a single masked/unmasked RFC 6455 frame cleanly; return None on EOF."""
    head = bytearray()
    while len(head) < 2:
        chunk = conn.recv(2 - len(head))
        if not chunk:
            return None
        head.extend(chunk)
    opcode = head[0] & 0x0F
    masked = bool(head[1] & 0x80)
    length = head[1] & 0x7F
    if length == 126:
        ext = bytearray()
        while len(ext) < 2:
            c = conn.recv(2 - len(ext))
            if not c:
                return None
            ext.extend(c)
        length = struct.unpack("!H", bytes(ext))[0]
    elif length == 127:
        ext = bytearray()
        while len(ext) < 8:
            c = conn.recv(8 - len(ext))
            if not c:
                return None
            ext.extend(c)
        length = struct.unpack("!Q", bytes(ext))[0]
    mask_key = b""
    if masked:
        m = bytearray()
        while len(m) < 4:
            c = conn.recv(4 - len(m))
            if not c:
                return None
            m.extend(c)
        mask_key = bytes(m)
    buf = bytearray()
    while len(buf) < length:
        c = conn.recv(length - len(buf))
        if not c:
            return None
        buf.extend(c)
    raw = bytes(buf)
    if masked:
        raw = bytes(b ^ mask_key[i & 3] for i, b in enumerate(raw))
    return opcode, raw


class _HermeticControlPlane:
    """In-memory loopback server modeling Cloudflare Bridge DO + Linear GraphQL (`actor=app`)."""

    def __init__(self, *, bridge_token: str, fence_epoch: int = 1, execution_mode: str = "native_full") -> None:
        self.bridge_token = bridge_token
        self.lock = threading.Lock()
        self.execution_mode = execution_mode
        self.fence_epoch = int(fence_epoch)
        self.canary_issues: list[str] = []
        self.canary_label: str = ""
        self.events: dict[str, dict[str, Any]] = {}
        self.event_order: list[str] = []
        self.sub_issues: list[dict[str, Any]] = []
        self.activities: list[dict[str, Any]] = []
        self.comments: list[dict[str, Any]] = []
        self.delegated_seq = 0
        self.app_del_seq: dict[str, int] = {}
        self.ws_connect_count = 0
        self.ws_requeued_history: list[list[str]] = []
        self.tokens: dict[str, str] = {slug: f"lin-app-tok-{slug}" for slug in _APP_USER_IDS}
        self._stop = False
        self._httpd: http.server.ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None

    @property
    def base_url(self) -> str:
        assert self._httpd is not None
        return f"http://127.0.0.1:{self._httpd.server_port}"

    def start(self) -> str:
        if self._httpd is not None:
            return self.base_url
        cp = self

        class _Handler(http.server.BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def _send_json(self, code: int, body: dict[str, Any]) -> None:
                raw = json.dumps(body).encode("utf-8")
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def _check_hub_auth(self) -> bool:
                if self.headers.get("Authorization") != f"Bearer {cp.bridge_token}":
                    self._send_json(401, {"error": "Unauthorized"})
                    return False
                return True

            def _read_json(self) -> dict[str, Any]:
                n = int(self.headers.get("Content-Length") or "0")
                raw = self.rfile.read(n).decode("utf-8") if n > 0 else "{}"
                data = json.loads(raw) if raw.strip() else {}
                return data if isinstance(data, dict) else {}

            def do_GET(self) -> None:
                parsed = urllib.parse.urlparse(self.path)
                if parsed.path == "/hub/stream":
                    if not self._check_hub_auth():
                        return
                    ws_key = self.headers.get("Sec-WebSocket-Key", "")
                    accept = base64.b64encode(hashlib.sha1((ws_key + _WS_GUID).encode("utf-8")).digest()).decode()
                    self.send_response(101, "Switching Protocols")
                    self.send_header("Upgrade", "websocket")
                    self.send_header("Connection", "Upgrade")
                    self.send_header("Sec-WebSocket-Accept", accept)
                    self.end_headers()
                    cp._serve_ws(self.connection)
                    return

                if parsed.path == "/health":
                    self._send_json(200, {"ok": True})
                    return

                if parsed.path == "/hub/health":
                    if not self._check_hub_auth():
                        return
                    with cp.lock:
                        self._send_json(
                            200,
                            {
                                "ok": True,
                                "execution_mode": cp.execution_mode,
                                "fence_epoch": cp.fence_epoch,
                            },
                        )
                    return

                if parsed.path == "/hub/mode":
                    if not self._check_hub_auth():
                        return
                    with cp.lock:
                        self._send_json(
                            200,
                            {
                                "execution_mode": cp.execution_mode,
                                "fence_epoch": cp.fence_epoch,
                                "canary_issues": list(cp.canary_issues),
                                "canary_label": cp.canary_label,
                            },
                        )
                    return

                if parsed.path == "/hub/pull":
                    if not self._check_hub_auth():
                        return
                    qs = urllib.parse.parse_qs(parsed.query)
                    limit = int(qs.get("limit", ["20"])[0])
                    leased = cp.pull_due_events(limit=limit)
                    with cp.lock:
                        self._send_json(
                            200,
                            {
                                "ok": True,
                                "execution_mode": cp.execution_mode,
                                "fence_epoch": cp.fence_epoch,
                                "events": leased,
                            },
                        )
                    return

                if parsed.path.startswith("/hub/token/"):
                    if not self._check_hub_auth():
                        return
                    slug = urllib.parse.unquote(parsed.path.rsplit("/", 1)[-1])
                    with cp.lock:
                        tok = cp.tokens.get(slug)
                    if not tok:
                        self._send_json(404, {"error": f"Unknown app {slug}"})
                        return
                    self._send_json(200, {"access_token": tok, "expires_in": 3600})
                    return

                self._send_json(404, {"error": f"Unknown path {parsed.path}"})

            def do_POST(self) -> None:
                parsed = urllib.parse.urlparse(self.path)
                if parsed.path == "/graphql":
                    auth = self.headers.get("Authorization", "")
                    tok = auth[len("Bearer ") :].strip() if auth.startswith("Bearer ") else ""
                    with cp.lock:
                        app_slug = next((s for s, t in cp.tokens.items() if t == tok), None)
                    if not app_slug:
                        self._send_json(401, {"errors": [{"message": "Invalid app token"}]})
                        return
                    body = self._read_json()
                    resp = cp._handle_graphql(app_slug, body)
                    self._send_json(200, resp)
                    return

                if not self._check_hub_auth():
                    return

                if parsed.path.startswith("/hub/token/"):
                    slug = urllib.parse.unquote(parsed.path.rsplit("/", 1)[-1])
                    with cp.lock:
                        tok = cp.tokens.get(slug)
                    if not tok:
                        self._send_json(404, {"error": f"Unknown app {slug}"})
                        return
                    self._send_json(200, {"access_token": tok, "expires_in": 3600})
                    return

                if parsed.path == "/hub/ack":
                    body = self._read_json()
                    eid = str(body.get("event_id") or "")
                    ok = cp.ack_event(eid)
                    self._send_json(200 if ok else 404, {"ok": ok, "event_id": eid})
                    return

                if parsed.path == "/hub/nack":
                    body = self._read_json()
                    eid = str(body.get("event_id") or "")
                    err = str(body.get("error") or "")
                    cp.nack_event(eid, err)
                    self._send_json(200, {"ok": True, "event_id": eid})
                    return

                if parsed.path == "/hub/mode":
                    body = self._read_json()
                    with cp.lock:
                        new_mode = str(body.get("execution_mode") or cp.execution_mode)
                        if "canary_issues" in body:
                            cp.canary_issues = list(body["canary_issues"] or [])
                        if "canary_label" in body:
                            cp.canary_label = str(body["canary_label"] or "")
                        cp.execution_mode = new_mode
                        cp.fence_epoch += 1
                        resp = {
                            "execution_mode": cp.execution_mode,
                            "fence_epoch": cp.fence_epoch,
                            "canary_issues": list(cp.canary_issues),
                            "canary_label": cp.canary_label,
                        }
                    self._send_json(200, resp)
                    return

                self._send_json(404, {"error": f"Unknown path {parsed.path}"})

            def log_message(self, format: str, *args: object) -> None:
                return

        self._httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        self._thread = threading.Thread(target=self._httpd.serve_forever, daemon=True)
        self._thread.start()
        return self.base_url

    def stop(self) -> None:
        self._stop = True
        if self._httpd is not None:
            self._httpd.shutdown()
            self._httpd.server_close()
            self._httpd = None

    def _serve_ws(self, conn: Any) -> None:
        """Mirror Bridge DO `collectEventsForHubConnect` on WS connect and keep session open cleanly."""
        requeued = self.requeue_unacked_leases()
        with self.lock:
            self.ws_connect_count += 1
            if requeued:
                self.ws_requeued_history.append(list(requeued))
            mode_msg = json.dumps(
                {
                    "type": "mode",
                    "execution_mode": self.execution_mode,
                    "fence_epoch": self.fence_epoch,
                }
            )
        conn.settimeout(0.2)
        try:
            conn.sendall(_ws_encode_text(mode_msg))
            while not self._stop:
                try:
                    frame = _ws_read_frame(conn)
                except TimeoutError:
                    continue
                if frame is None:
                    break
                opcode, _payload = frame
                if opcode == 0x8:
                    break
                if opcode == 0x9:
                    conn.sendall(bytes([0x8A, 0]))
        except OSError:
            pass

    def enqueue_event(
        self,
        *,
        event_id: str,
        app_slug: str,
        agent_session_id: str,
        issue_id: str,
        prompt_body: str,
        event_key: str | None = None,
        action: str = "prompted",
        kind: str = "agent_prompt",
    ) -> None:
        with self.lock:
            key = event_key or f"wh:{event_id}"
            self.events[event_id] = {
                "event_id": event_id,
                "event_key": key,
                "app_slug": app_slug,
                "agent_session_id": agent_session_id,
                "issue_id": issue_id,
                "kind": kind,
                "fence_epoch": self.fence_epoch,
                "status": "queued",
                "attempts": 0,
                "payload": {
                    "action": action,
                    "agentSession": {
                        "id": agent_session_id,
                        "issueId": issue_id,
                        "issue": {"id": issue_id, "identifier": issue_id, "title": "HER-31 Chaos Verification"},
                    },
                    "promptContext": prompt_body,
                    "agentActivity": {"content": {"body": prompt_body}},
                },
            }
            if event_id not in self.event_order:
                self.event_order.append(event_id)

    def pull_due_events(self, *, limit: int = 20) -> list[dict[str, Any]]:
        with self.lock:
            if self.execution_mode == "legacy_mcp":
                return []
            leased: list[dict[str, Any]] = []
            for eid in self.event_order:
                ev = self.events[eid]
                if ev["status"] != "queued":
                    continue
                ev["status"] = "in_flight"
                ev["attempts"] = int(ev["attempts"]) + 1
                leased.append(
                    {
                        "event_id": ev["event_id"],
                        "event_key": ev["event_key"],
                        "app_slug": ev["app_slug"],
                        "agent_session_id": ev["agent_session_id"],
                        "issue_id": ev["issue_id"],
                        "kind": ev["kind"],
                        "attempts": ev["attempts"],
                        "fence_epoch": self.fence_epoch,
                        "payload": ev["payload"],
                    }
                )
                if len(leased) >= limit:
                    break
            return leased

    def requeue_unacked_leases(self) -> list[str]:
        """Return un-acked in-flight events to `queued` (simulates Bridge DO lease expiry / reconnect)."""
        requeued: list[str] = []
        with self.lock:
            for eid in self.event_order:
                ev = self.events[eid]
                if ev["status"] == "in_flight":
                    ev["status"] = "queued"
                    requeued.append(eid)
        return requeued

    def ack_event(self, event_id: str) -> bool:
        with self.lock:
            ev = self.events.get(event_id)
            if ev is None:
                return False
            ev["status"] = "acked"
            return True

    def nack_event(self, event_id: str, error: str) -> None:
        with self.lock:
            ev = self.events.get(event_id)
            if ev is not None and ev["status"] != "acked":
                ev["status"] = "queued"
                ev["last_error"] = error

    def _handle_graphql(self, app_slug: str, body: dict[str, Any]) -> dict[str, Any]:
        query = str(body.get("query") or "")
        variables = body.get("variables") or {}
        inp = variables.get("input") if isinstance(variables, dict) else {}

        if "agentActivityCreate" in query:
            with self.lock:
                self.activities.append(
                    {
                        "app_slug": app_slug,
                        "agentSessionId": inp.get("agentSessionId"),
                        "content": inp.get("content") or {},
                        "ephemeral": inp.get("ephemeral"),
                        "signal": inp.get("signal"),
                        "signalMetadata": inp.get("signalMetadata"),
                    }
                )
            return {
                "data": {
                    "agentActivityCreate": {
                        "success": True,
                        "agentActivity": {"id": f"act-{len(self.activities)}", "createdAt": "2026-12-03T00:00:00Z"},
                    }
                }
            }

        if "commentCreate" in query:
            with self.lock:
                self.comments.append(
                    {
                        "app_slug": app_slug,
                        "issueId": inp.get("issueId"),
                        "body": inp.get("body"),
                        "parentId": inp.get("parentId"),
                    }
                )
            return {
                "data": {
                    "commentCreate": {
                        "success": True,
                        "comment": {"id": f"cmt-{len(self.comments)}", "body": inp.get("body")},
                    }
                }
            }

        if "FetchIssue" in query:
            issue_id = str(variables.get("id") or "HER-31")
            return {"data": {"issue": {"id": issue_id, "team": {"id": "team-herb"}}}}

        if "issueCreate" in query:
            delegate_id = str(inp.get("delegateId") or "")
            target_slug = _USER_ID_TO_APP.get(delegate_id)
            if not target_slug:
                return {"errors": [{"message": f"Unknown delegateId {delegate_id}"}]}
            with self.lock:
                self.delegated_seq += 1
                sub_num = self.app_del_seq.get(target_slug, 0) + 1
                self.app_del_seq[target_slug] = sub_num
                sub_id = f"HER-31-{target_slug.upper()}-{sub_num}"
                sess_id = f"sess-{target_slug}-del-{sub_num}"
                ev_id = f"ev-{target_slug}-del-{sub_num}"
                brief = str(inp.get("description") or "")
                title = str(inp.get("title") or "")
                self.sub_issues.append(
                    {
                        "from_app": app_slug,
                        "to_app": target_slug,
                        "issue_id": sub_id,
                        "parent_id": inp.get("parentId"),
                        "title": title,
                        "brief": brief,
                        "session_id": sess_id,
                        "event_id": ev_id,
                    }
                )
            # Webhook side-effect inside Linear: delegating issue to specialist creates specialist agentSession!
            self.enqueue_event(
                event_id=ev_id,
                app_slug=target_slug,
                agent_session_id=sess_id,
                issue_id="HER-31",
                prompt_body=f"[Sub-issue {sub_id}: {title}]\n{brief}",
                action="created",
            )
            return {
                "data": {
                    "issueCreate": {
                        "success": True,
                        "issue": {
                            "id": sub_id,
                            "identifier": sub_id,
                            "url": f"https://linear.app/herbicide/issue/{sub_id}",
                        },
                    }
                }
            }

        if "issueUpdate" in query:
            return {
                "data": {
                    "issueUpdate": {
                        "success": True,
                        "issue": {
                            "id": variables.get("id") or "HER-31",
                            "identifier": variables.get("id") or "HER-31",
                            "url": "https://linear.app/herbicide/issue/HER-31",
                        },
                    }
                }
            }

        return {"errors": [{"message": f"Unsupported GraphQL operation: {query[:120]}"}]}


def _wait_until(
    predicate: Any,
    *,
    timeout_s: float = 15.0,
    interval_s: float = 0.05,
    label: str = "condition",
    diag_fn: Any = None,
) -> None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if predicate():
            return
        time.sleep(interval_s)
    diag = f"\nDiagnostics: {diag_fn()}" if diag_fn is not None else ""
    raise AssertionError(f"Timed out after {timeout_s:.1f}s waiting for: {label}{diag}")


def _write_fake_chaos_agy_script(script_path: Path) -> Path:
    """Create the single-file sandboxed fake `agy` executable driving Steps 1-8 via ActionGatewayServer."""
    py_exe = sys.executable
    impl_code = '''
import json
import os
import re
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path


def _gateway_call(payload: dict) -> dict:
    url = os.environ["LINEAR_ACTION_GATEWAY_URL"] + "/v1/action"
    tok = os.environ["LINEAR_SESSION_FENCE_TOKEN"]
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        method="POST",
        headers={
            "Authorization": f"Bearer {tok}",
            "Content-Type": "application/json",
        },
    )
    with urllib.request.urlopen(req, timeout=10) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _gw_result(payload: dict) -> dict:
    resp = _gateway_call(payload)
    if "result" in resp:
        return resp["result"]
    existing = resp.get("existing") or {}
    return json.loads(existing.get("result_json") or "{}")


def _parse_arg(prefix: str) -> str:
    for arg in sys.argv[1:]:
        if arg.startswith(prefix):
            return arg[len(prefix) :]
    return ""


def _wait_for_crash_release(repo: Path, marker_name: str) -> bool:
    (repo / marker_name).write_text("executing\\n", encoding="utf-8")
    deadline = time.monotonic() + 12.0
    while time.monotonic() < deadline:
        if (repo / "abort_crashed_children.flag").exists():
            return True
        if (repo / "phase_after_crash.flag").exists():
            return False
        time.sleep(0.03)
    return True


def main() -> int:
    prompt = _parse_arg("-p=")
    conv_arg = _parse_arg("--conversation=")
    repo = Path(os.getcwd())

    m_app = re.search(r"^App Slug:\\s*(\\S+)", prompt, flags=re.MULTILINE)
    m_sess = re.search(r"^Linear Session:\\s*(\\S+)", prompt, flags=re.MULTILINE)
    app_slug = m_app.group(1) if m_app else "chief"
    session_id = m_sess.group(1) if m_sess else "sess-unknown"

    cfg_path = repo / "chaos_grants.json"
    grants = json.loads(cfg_path.read_text(encoding="utf-8")) if cfg_path.exists() else {}

    conv_id = conv_arg or f"conv-{app_slug}-1"
    print(json.dumps({"event": "init", "conversation_id": conv_id}), flush=True)

    # Probe sandbox isolation once on specialist turn: privileged checkout/runner_root must remain inaccessible
    if app_slug == "ops" and grants.get("checkout_secret_probe"):
        try:
            Path(grants["checkout_secret_probe"]).read_text(encoding="utf-8")
            raise RuntimeError("SECURITY BREACH: sandboxed child read privileged checkout file!")
        except OSError:
            pass

    if app_slug == "chief":
        print(
            json.dumps(
                {
                    "event": "step_update",
                    "step_update": {
                        "conversation_id": conv_id,
                        "step_type": "tool",
                        "tool_name": "chief_orchestrate",
                        "tool_info": {"phase": "review" if "REVIEW_PHASE" in prompt else ("FINAL_PHASE" if "FINAL_PHASE" in prompt else "plan")},
                    },
                }
            ),
            flush=True,
        )

        if "FINAL_PHASE" in prompt:
            board = _gw_result(
                {
                    "operation_id": f"op-chief-read-final-{session_id}",
                    "action_type": "board_read",
                    "issue_id": "HER-31",
                    "target_payload": {"scope": "final"},
                }
            )
            assert board["deliverables"]["science"]["verified"] is True, f"science not verified: {board}"
            assert float(board["deliverables"]["science"]["accuracy"]) >= 0.90
            assert board["deliverables"]["ops"]["verified"] is True
            assert board["deliverables"]["gtm"]["verified"] is True
            resp_text = (
                "HER-31 VERIFIED OUTCOME: science calibrated accuracy=0.94 (verified after revision), "
                f"ops gpu={board['deliverables']['ops']['instance_id']} (dedup_replayed={board['deliverables']['ops']['dedup_replayed']}), "
                f"gtm preview={board['deliverables']['gtm']['worker']} (verified)."
            )
            print(
                json.dumps({"event": "result", "result": {"conversation_id": conv_id, "status": "SUCCESS", "response": resp_text}}),
                flush=True,
            )
            return 0

        if "REVIEW_PHASE" in prompt:
            (repo / "chief_review_conv.txt").write_text(conv_id, encoding="utf-8")
            board = _gw_result(
                {
                    "operation_id": f"op-chief-read-review-{session_id}",
                    "action_type": "board_read",
                    "issue_id": "HER-31",
                    "target_payload": {"scope": "review"},
                }
            )
            sci = board["deliverables"]["science"]
            assert sci["verified"] is False and float(sci["accuracy"]) < 0.85, f"unexpected science draft: {sci}"
            _gateway_call(
                {
                    "operation_id": f"op-chief-reject-comment-{session_id}",
                    "action_type": "linear_comment",
                    "issue_id": "HER-31",
                    "target_payload": {"body": "REJECTED @science draft (accuracy=0.41 < 0.85); revision required."},
                }
            )
            _gateway_call(
                {
                    "operation_id": f"op-chief-redelegate-science-{session_id}",
                    "action_type": "linear_delegate",
                    "issue_id": "HER-31",
                    "target_payload": {
                        "to": "science",
                        "title": "Revise EG2 calibration (revision 2)",
                        "brief": "REVISION_2: Your draft accuracy=0.41 was REJECTED (<0.85). Re-calibrate and re-verify.",
                    },
                }
            )
            print(
                json.dumps(
                    {
                        "event": "result",
                        "result": {
                            "conversation_id": conv_id,
                            "status": "SUCCESS",
                            "response": "Chief rejected science draft (accuracy=0.41 < 0.85) and routed REVISION_2 back to @science.",
                        },
                    }
                ),
                flush=True,
            )
            return 0

        # Step 1 & Step 2: Structured plan + concurrent delegation to science, ops, gtm
        _gateway_call(
            {
                "operation_id": "op-chief-plan-1",
                "action_type": "board_post",
                "issue_id": "HER-31",
                "target_payload": {
                    "slot": "plan",
                    "data": {"workstreams": ["science", "ops", "gtm"], "status": "planned"},
                },
            }
        )
        delegations = [
            ("science", "EG2 calibration eval", "Draft calibrated EG2 benchmark & report verified accuracy."),
            ("ops", "Vast 1xL4 GPU launch", "Launch 1xL4 offer:42 on Vast via founder-approved gateway & register remote jobs."),
            ("gtm", "GTM preview worker", "Prepare GTM preview worker & launch checklist."),
        ]
        errors = []

        def _do_delegate(target_slug: str, title: str, brief: str) -> None:
            try:
                _gateway_call(
                    {
                        "operation_id": f"op-del-{target_slug}-1",
                        "action_type": "linear_delegate",
                        "issue_id": "HER-31",
                        "target_payload": {"to": target_slug, "title": title, "brief": brief},
                    }
                )
            except Exception as exc:
                errors.append(repr(exc))

        threads = [threading.Thread(target=_do_delegate, args=d) for d in delegations]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=10.0)
        if errors:
            raise RuntimeError(f"Concurrent delegation failures: {errors}")

        print(
            json.dumps(
                {
                    "event": "result",
                    "result": {
                        "conversation_id": conv_id,
                        "status": "SUCCESS",
                        "response": "Structured plan created; delegated concurrently to @science, @ops, @gtm.",
                    },
                }
            ),
            flush=True,
        )
        return 0

    if app_slug == "ops":
        apr = grants["ops_vast"]
        gw_resp = _gateway_call(
            {
                "operation_id": "op-vast-launch-chaos-1",
                "action_type": "vast_launch",
                "issue_id": "HER-31",
                "approval_id": apr["approval_id"],
                "approval_sig": apr["mint_sig"],
                "requested_cost_usd": 28.0,
                "target_scope": "offer:42",
                "target_payload": {"offer": 42, "gpu": "1xL4"},
            }
        )
        if not (repo / "phase_after_crash.flag").exists():
            # Pre-crash: register 2 remote jobs (stop_reap + detach_continue), then hold mid-flight for SIGKILL
            _gateway_call(
                {
                    "operation_id": "op-ops-register-jobs-1",
                    "action_type": "register_jobs",
                    "issue_id": "HER-31",
                    "target_payload": {"session_id": session_id, "jobs": ["job-ops-stop-reap", "job-ops-detach"]},
                }
            )
            if _wait_for_crash_release(repo, "started_ops.flag"):
                return 0
        assert gw_resp.get("deduplicated") is True, f"Expected deduplicated replay after SIGKILL, got: {gw_resp}"
        _gateway_call(
            {
                "operation_id": "op-ops-board-verified-1",
                "action_type": "board_post",
                "issue_id": "HER-31",
                "target_payload": {
                    "slot": "ops",
                    "data": {
                        "verified": True,
                        "instance_id": gw_resp["existing"].get("operation_id") if gw_resp.get("deduplicated") else "vast-chaos-42",
                        "dedup_replayed": bool(gw_resp.get("deduplicated")),
                    },
                },
            }
        )
        print(
            json.dumps(
                {
                    "event": "result",
                    "result": {
                        "conversation_id": conv_id,
                        "status": "SUCCESS",
                        "response": "Ops GPU ready on vast-chaos-42 (reclaimed crash replay deduplicated exact-once).",
                    },
                }
            ),
            flush=True,
        )
        return 0

    if app_slug == "gtm":
        if not (repo / "phase_after_crash.flag").exists():
            if _wait_for_crash_release(repo, "started_gtm.flag"):
                return 0
        apr = grants["gtm_cf"]
        gw_resp = _gateway_call(
            {
                "operation_id": "op-cf-deploy-gtm-1",
                "action_type": "cf_deploy",
                "issue_id": "HER-31",
                "approval_id": apr["approval_id"],
                "approval_sig": apr["mint_sig"],
                "requested_cost_usd": 5.0,
                "target_scope": "worker:herb-gtm-preview",
                "target_payload": {"worker": "herb-gtm-preview"},
            }
        )
        _gateway_call(
            {
                "operation_id": "op-gtm-board-verified-1",
                "action_type": "board_post",
                "issue_id": "HER-31",
                "target_payload": {
                    "slot": "gtm",
                    "data": {"verified": True, "worker": "herb-gtm-preview", "dedup": bool(gw_resp.get("deduplicated"))},
                },
            }
        )
        print(
            json.dumps(
                {
                    "event": "result",
                    "result": {
                        "conversation_id": conv_id,
                        "status": "SUCCESS",
                        "response": "GTM preview worker deployed and launch checklist verified.",
                    },
                }
            ),
            flush=True,
        )
        return 0

    if app_slug == "science":
        if "REVISION_2" in prompt:
            ev_res = _gw_result(
                {
                    "operation_id": "op-hf-eval-verified-2",
                    "action_type": "hf_eval",
                    "issue_id": "HER-31",
                    "target_payload": {"revision": 2, "dataset": "eg2_omni_val"},
                }
            )
            _gateway_call(
                {
                    "operation_id": "op-science-board-verified-2",
                    "action_type": "board_post",
                    "issue_id": "HER-31",
                    "target_payload": {"slot": "science", "data": ev_res},
                }
            )
            print(
                json.dumps(
                    {
                        "event": "result",
                        "result": {
                            "conversation_id": conv_id,
                            "status": "SUCCESS",
                            "response": f"Revised science eval verified: accuracy={ev_res['accuracy']}",
                        },
                    }
                ),
                flush=True,
            )
            return 0

        ev_res = _gw_result(
            {
                "operation_id": "op-hf-eval-draft-1",
                "action_type": "hf_eval",
                "issue_id": "HER-31",
                "target_payload": {"revision": 1, "dataset": "eg2_omni_val"},
            }
        )
        _gateway_call(
            {
                "operation_id": "op-science-board-draft-1",
                "action_type": "board_post",
                "issue_id": "HER-31",
                "target_payload": {"slot": "science", "data": ev_res},
            }
        )
        if not (repo / "phase_after_crash.flag").exists():
            if _wait_for_crash_release(repo, "started_science.flag"):
                return 0
        print(
            json.dumps(
                {
                    "event": "result",
                    "result": {
                        "conversation_id": conv_id,
                        "status": "SUCCESS",
                        "response": f"Draft science eval uploaded: accuracy={ev_res['accuracy']} (pending Chief review).",
                    },
                }
            ),
            flush=True,
        )
        return 0

    return 2


if __name__ == "__main__":
    raise SystemExit(main())
'''
    script_path.write_text(f"#!{py_exe}\n" + impl_code.lstrip("\n"), encoding="utf-8")
    os.chmod(script_path, 0o755)
    return script_path


def _write_runner_supervisor_script(script_path: Path) -> Path:
    """Write standalone OS subprocess entrypoint running real `LinearAgentRunner` + `ActionGatewayServer`."""
    code = f'''
import asyncio
import json
import signal
import sys
from pathlib import Path

_SRC_DIR = {str(_SRC_DIR)!r}
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

from testforge.linear_agent.gateway import ActionGatewayServer
from testforge.linear_agent.linear_api import BridgeClient, LinearGraphQLClient
from testforge.linear_agent.runner import LinearAgentRunner, RunnerConfig
from testforge.linear_agent.store import LinearSessionStore


async def _amain(cfg_path: Path) -> int:
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    state_dir = Path(cfg["state_dir"])
    exec_log_path = state_dir / "gateway_exec_log.jsonl"
    board_path = state_dir / "board_state.json"
    reaped_path = state_dir / "reaped_remote_jobs.jsonl"
    if not board_path.exists():
        board_path.write_text(json.dumps({{"deliverables": {{}}, "plan": {{}}}}), encoding="utf-8")

    store = LinearSessionStore(Path(cfg["db_path"]))
    bridge = BridgeClient(cfg["bridge_url"], cfg["bridge_token"])
    linear = LinearGraphQLClient(endpoint=cfg["linear_graphql_url"], bridge_client=bridge)

    def _append_log(entry: dict) -> None:
        with open(exec_log_path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(entry) + "\\n")

    def _on_vast_launch(req: dict) -> dict:
        _append_log({{"action_type": "vast_launch", "operation_id": req.get("operation_id"), "target_scope": req.get("target_scope")}})
        return {{"instance_id": "vast-chaos-42", "status": "running", "gpu": "1xL4"}}

    def _on_cf_deploy(req: dict) -> dict:
        _append_log({{"action_type": "cf_deploy", "operation_id": req.get("operation_id"), "target_scope": req.get("target_scope")}})
        return {{"worker": "herb-gtm-preview", "url": "https://gtm-preview.ericlewis.ai"}}

    def _on_hf_eval(req: dict) -> dict:
        tp = req.get("target_payload") or {{}}
        rev = int(tp.get("revision") or 1)
        _append_log({{"action_type": "hf_eval", "operation_id": req.get("operation_id"), "revision": rev}})
        if rev >= 2:
            return {{"accuracy": 0.94, "verified": True, "revision": 2}}
        return {{"accuracy": 0.41, "verified": False, "revision": 1}}

    def _on_board_post(req: dict) -> dict:
        tp = req.get("target_payload") or {{}}
        slot = str(tp.get("slot") or "")
        data = tp.get("data") or {{}}
        board = json.loads(board_path.read_text(encoding="utf-8"))
        if slot == "plan":
            board["plan"] = data
        else:
            board.setdefault("deliverables", {{}})[slot] = data
        board_path.write_text(json.dumps(board), encoding="utf-8")
        return {{"saved": slot}}

    def _on_board_read(_req: dict) -> dict:
        return json.loads(board_path.read_text(encoding="utf-8"))

    def _on_delegate(req: dict) -> dict:
        tp = req.get("target_payload") or {{}}
        to_slug = str(tp["to"])
        app_uid = cfg["app_user_ids"][to_slug]
        return asyncio.run(
            linear.delegate_issue(
                app_slug="chief",
                issue_id=str(req.get("issue_id") or "HER-31"),
                delegate_id=app_uid,
                brief=str(tp["brief"]),
                sub_issue_title=str(tp["title"]),
                team_id="team-herb",
            )
        )

    def _on_comment(req: dict) -> dict:
        tp = req.get("target_payload") or {{}}
        return asyncio.run(
            linear.create_comment(
                app_slug="chief",
                issue_id=str(req.get("issue_id") or "HER-31"),
                body=str(tp["body"]),
            )
        )

    def _on_register_jobs(req: dict) -> dict:
        tp = req.get("target_payload") or {{}}
        sess_id = str(tp.get("session_id") or "")
        store.register_remote_job(
            job_id="job-ops-stop-reap",
            session_id=sess_id,
            host_or_instance="vast-chaos-42",
            kind="gpu_pod",
            remote_pid_or_id="pod-42",
            cancel_policy="stop_reap",
        )
        store.register_remote_job(
            job_id="job-ops-detach",
            session_id=sess_id,
            host_or_instance="vast-chaos-42",
            kind="eval_bg",
            remote_pid_or_id="pid-9002",
            cancel_policy="detach_continue",
        )
        return {{"registered": 2}}

    async def _reap_remote_job(job: dict) -> None:
        with open(reaped_path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(job) + "\\n")

    gateway = ActionGatewayServer(
        store,
        gateway_secret=cfg["gateway_secret"],
        approval_signing_secret=cfg["approval_signing_secret"],
        handlers={{
            "vast_launch": _on_vast_launch,
            "cf_deploy": _on_cf_deploy,
            "hf_eval": _on_hf_eval,
            "board_post": _on_board_post,
            "board_read": _on_board_read,
            "linear_delegate": _on_delegate,
            "linear_comment": _on_comment,
            "register_jobs": _on_register_jobs,
        }},
        dry_actions=False,
    )

    runner = LinearAgentRunner(
        RunnerConfig(
            bridge_url=cfg["bridge_url"],
            bridge_token=cfg["bridge_token"],
            repo_dir=Path(cfg["repo_dir"]),
            db_path=Path(cfg["db_path"]),
            agy_bin=cfg["agy_bin"],
            max_app_concurrency=3,
            print_timeout_s=30,
            inactivity_timeout_s=20.0,
            keepalive_interval_s=30.0,
            heartbeat_interval_s=10.0,
            pull_interval_s=0.08,
            stop_grace_s=2.0,
            approval_signing_secret=cfg["approval_signing_secret"],
            gateway_secret=cfg["gateway_secret"],
            runner_root=Path(cfg["runner_root"]),
            enforce_os_sandbox=bool(cfg.get("enforce_os_sandbox", True)),
            m1_disable_side_effects=False,
        ),
        store=store,
        bridge=bridge,
        linear=linear,
        gateway=gateway,
        remote_job_reaper=_reap_remote_job,
    )

    loop = asyncio.get_running_loop()
    for sig_num in (signal.SIGINT, signal.SIGTERM):
        loop.add_signal_handler(sig_num, runner.stop)
    await runner.run_forever()
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(_amain(Path(sys.argv[1]))))
'''
    script_path.write_text(code, encoding="utf-8")
    return script_path


def _db_query(db_path: Path, sql: str, params: tuple[Any, ...] = ()) -> list[dict[str, Any]]:
    with sqlite3.connect(str(db_path)) as conn:
        conn.row_factory = sqlite3.Row
        return [dict(r) for r in conn.execute(sql, params).fetchall()]


def test_her31_eight_step_chaos_sigkill_recovery_and_delegation_lifecycle(tmp_path: Path) -> None:
    """Prove all 8 HER-31 acceptance lifecycle steps across real SIGKILL crash & restart."""
    state_dir = tmp_path / "hub_state"
    repo_dir = tmp_path / "agent_repo"
    runner_bin_dir = tmp_path / "runner_bin"
    for d in (state_dir, repo_dir, runner_bin_dir):
        d.mkdir(parents=True, exist_ok=True)
    db_path = state_dir / "runner.sqlite"
    sec_file = state_dir / "secrets.env"

    bridge_token = "hub-chaos-secret-tok"
    gateway_secret = "gw-chaos-hmac-secret"
    approval_secret = "apr-chaos-hmac-secret"
    sec_file.write_text(
        f"HUB_BRIDGE_TOKEN={bridge_token}\nAPPROVAL_SIGNING_SECRET={approval_secret}\n",
        encoding="utf-8",
    )

    # Disjoint canary file inside real checkout root to verify OS sandbox isolation in subprocess
    checkout_probe = Path(__file__).resolve()

    cp = _HermeticControlPlane(bridge_token=bridge_token, fence_epoch=1, execution_mode="native_full")
    base_url = cp.start()
    proc1: subprocess.Popen[str] | None = None
    proc2: subprocess.Popen[str] | None = None
    recorded_child_pids: list[int] = []

    try:
        store = LinearSessionStore(db_path)
        store.update_fence_state(execution_mode="native_full", fence_epoch=1)

        # Mint founder_cli single-use scoped approvals BEFORE starting workstreams
        assert (
            linear_agent_cli.main(
                [
                    "--secrets-env",
                    str(sec_file),
                    "--db-path",
                    str(db_path),
                    "mint-approval",
                    "--approval-id",
                    "apr-vast-ops-1",
                    "--issue",
                    "HER-31",
                    "--session",
                    "sess-ops-del-1",
                    "--app",
                    "ops",
                    "--action-type",
                    "vast_launch",
                    "--max-budget-usd",
                    "35",
                    "--target-scope",
                    "offer:42",
                ]
            )
            == 0
        )
        assert (
            linear_agent_cli.main(
                [
                    "--secrets-env",
                    str(sec_file),
                    "--db-path",
                    str(db_path),
                    "mint-approval",
                    "--approval-id",
                    "apr-cf-gtm-1",
                    "--issue",
                    "HER-31",
                    "--session",
                    "sess-gtm-del-1",
                    "--app",
                    "gtm",
                    "--action-type",
                    "cf_deploy",
                    "--max-budget-usd",
                    "10",
                    "--target-scope",
                    "worker:herb-gtm-preview",
                ]
            )
            == 0
        )

        with sqlite3.connect(str(db_path)) as conn:
            conn.row_factory = sqlite3.Row
            apr_rows = {
                r["approval_id"]: dict(r)
                for r in conn.execute("SELECT * FROM approvals").fetchall()
            }
        (repo_dir / "chaos_grants.json").write_text(
            json.dumps(
                {
                    "ops_vast": {
                        "approval_id": "apr-vast-ops-1",
                        "mint_sig": apr_rows["apr-vast-ops-1"]["mint_sig"],
                    },
                    "gtm_cf": {
                        "approval_id": "apr-cf-gtm-1",
                        "mint_sig": apr_rows["apr-cf-gtm-1"]["mint_sig"],
                    },
                    "checkout_secret_probe": str(checkout_probe) if (sandbox_ok := _unshare_userns_supported()) else None,
                }
            ),
            encoding="utf-8",
        )

        fake_agy = _write_fake_chaos_agy_script(tmp_path / "fake_agy.py")
        runner_sup = _write_runner_supervisor_script(runner_bin_dir / "runner_sup.py")
        sup_cfg_path = runner_bin_dir / "runner_cfg.json"
        runner1_log = state_dir / "runner1_stderr.log"
        runner2_log = state_dir / "runner2_stderr.log"
        sup_cfg_path.write_text(
            json.dumps(
                {
                    "state_dir": str(state_dir),
                    "repo_dir": str(repo_dir),
                    "db_path": str(db_path),
                    "bridge_url": base_url,
                    "bridge_token": bridge_token,
                    "linear_graphql_url": f"{base_url}/graphql",
                    "agy_bin": str(fake_agy),
                    "gateway_secret": gateway_secret,
                    "approval_signing_secret": approval_secret,
                    "runner_root": str(runner_bin_dir),
                    "app_user_ids": _APP_USER_IDS,
                    "enforce_os_sandbox": sandbox_ok,
                }
            ),
            encoding="utf-8",
        )

        def _diag() -> str:
            r1 = runner1_log.read_text(encoding="utf-8", errors="replace")[-1500:] if runner1_log.exists() else ""
            r2 = runner2_log.read_text(encoding="utf-8", errors="replace")[-1500:] if runner2_log.exists() else ""
            pe = _db_query(db_path, "SELECT event_id, app_slug, status, error FROM processed_events")
            return f"events={cp.events} pe={pe} r1_err={r1!r} r2_err={r2!r}"

        # Step 1: Broad founder prompt lands on Chief -> Boot Runner #1
        cp.enqueue_event(
            event_id="ev-chief-plan-1",
            app_slug="chief",
            agent_session_id="sess-chief-1",
            issue_id="HER-31",
            prompt_body="Run EG2 eval, provision Vast 1xL4 GPU (offer:42), prepare GTM launch checklist, verify all results.",
        )
        with open(runner1_log, "w", encoding="utf-8") as log1_fh:
            proc1 = subprocess.Popen(
                [sys.executable, str(runner_sup), str(sup_cfg_path)],
                stdout=log1_fh,
                stderr=subprocess.STDOUT,
                text=True,
            )

        # Wait through Step 2 (3 concurrent delegations) & Step 3 (all 3 specialists executing concurrently)
        _wait_until(
            lambda: all((repo_dir / m).exists() for m in ("started_science.flag", "started_ops.flag", "started_gtm.flag")),
            timeout_s=15.0,
            label="all 3 specialist workstreams concurrently executing in Runner #1",
            diag_fn=_diag,
        )
        # Ensure ops persisted BOTH pre-crash vast_launch external_action and remote jobs while ev-ops stays executing
        _wait_until(
            lambda: len(_db_query(db_path, "SELECT * FROM external_actions WHERE operation_id = 'op-vast-launch-chaos-1' AND status = 'completed'")) == 1
            and len(_db_query(db_path, "SELECT * FROM owned_remote_jobs WHERE status = 'running'")) == 2,
            timeout_s=10.0,
            label="ops pre-crash external_action + remote jobs persisted before SIGKILL",
        )

        board_before_crash = json.loads((state_dir / "board_state.json").read_text(encoding="utf-8"))
        assert board_before_crash["plan"]["workstreams"] == ["science", "ops", "gtm"]
        assert {s["to_app"] for s in cp.sub_issues} == {"science", "ops", "gtm"}
        assert cp.events["ev-chief-plan-1"]["status"] == "acked"

        executing_rows = _db_query(
            db_path,
            "SELECT agent_session_id, active_pid FROM sessions WHERE status = 'executing' AND active_pid IS NOT NULL",
        )
        assert {r["agent_session_id"] for r in executing_rows} == {
            "sess-science-del-1",
            "sess-ops-del-1",
            "sess-gtm-del-1",
        }
        recorded_child_pids = [int(r["active_pid"]) for r in executing_rows]
        exec_log_before = [
            json.loads(line) for line in (state_dir / "gateway_exec_log.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()
        ]
        assert sum(1 for e in exec_log_before if e["action_type"] == "vast_launch") == 1

        # Step 4: Hard SIGKILL Runner #1 mid-flight while all 3 specialist turns are executing!
        os.kill(proc1.pid, signal.SIGKILL)
        rc1 = proc1.wait(timeout=5.0)
        assert rc1 == -signal.SIGKILL, f"Expected SIGKILL exit, got {rc1}"
        proc1 = None

        # Tell any unshare grandchild of crashed Runner #1 to exit quietly without side effects
        (repo_dir / "abort_crashed_children.flag").write_text("abort\n", encoding="utf-8")
        for pid in recorded_child_pids:
            _wait_until(lambda p=pid: _pid_gone(p), timeout_s=4.0, label=f"crashed child {pid} exit")
        (repo_dir / "abort_crashed_children.flag").unlink(missing_ok=True)
        (repo_dir / "phase_after_crash.flag").write_text("recover\n", encoding="utf-8")

        # Step 5: Boot restarted Runner #2 on the exact same SQLite WAL DB & Control Plane
        ws_before = cp.ws_connect_count
        with open(runner2_log, "w", encoding="utf-8") as log2_fh:
            proc2 = subprocess.Popen(
                [sys.executable, str(runner_sup), str(sup_cfg_path)],
                stdout=log2_fh,
                stderr=subprocess.STDOUT,
                text=True,
            )
        _wait_until(lambda: cp.ws_connect_count > ws_before, timeout_s=10.0, label="Runner #2 WS reconnect & lease replay", diag_fn=_diag)

        # All 3 interrupted events must be reclaimed, executed cleanly, and acked
        _wait_until(
            lambda: all(
                cp.events[eid]["status"] == "acked"
                for eid in ("ev-science-del-1", "ev-ops-del-1", "ev-gtm-del-1")
            ),
            timeout_s=15.0,
            label="Runner #2 recovery completion for science, ops, gtm",
            diag_fn=_diag,
        )

        # Verify zero duplicate vast_launch execution across crash replay + exact remote job reap policy
        exec_log_after_step5 = [
            json.loads(line) for line in (state_dir / "gateway_exec_log.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()
        ]
        assert sum(1 for e in exec_log_after_step5 if e["action_type"] == "vast_launch") == 1
        assert sum(1 for e in exec_log_after_step5 if e["action_type"] == "cf_deploy") == 1
        assert sum(1 for e in exec_log_after_step5 if e["action_type"] == "hf_eval") == 1
        reaped = [
            json.loads(line) for line in (state_dir / "reaped_remote_jobs.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()
        ]
        assert [r["job_id"] for r in reaped] == ["job-ops-stop-reap"]
        job_statuses = {
            r["job_id"]: r["status"] for r in _db_query(db_path, "SELECT job_id, status FROM owned_remote_jobs")
        }
        assert job_statuses == {"job-ops-stop-reap": "reaped", "job-ops-detach": "detached"}
        board_mid = json.loads((state_dir / "board_state.json").read_text(encoding="utf-8"))
        assert board_mid["deliverables"]["ops"]["dedup_replayed"] is True
        assert board_mid["deliverables"]["gtm"]["verified"] is True
        assert board_mid["deliverables"]["science"]["verified"] is False

        # Step 6: Chief independent review -> detects insufficient science result -> rejects & re-delegates
        cp.enqueue_event(
            event_id="ev-chief-review-2",
            app_slug="chief",
            agent_session_id="sess-chief-1",
            issue_id="HER-31",
            prompt_body="REVIEW_PHASE: Review all 3 specialist deliverables and accept or reject.",
        )
        # Step 7: Chief's rejection re-delegates to science (sub_issue science-del-2),
        # and science executes REVISION_2 to produce verified accuracy=0.94!
        _wait_until(
            lambda: "ev-science-del-2" in cp.events and cp.events["ev-science-del-2"]["status"] == "acked",
            timeout_s=15.0,
            label="Chief rejection -> science revised verified deliverable",
        )
        # Conversation continuity across SIGKILL crash must remain preserved
        assert (repo_dir / "chief_review_conv.txt").read_text(encoding="utf-8").strip() == "conv-chief-1"
        assert any("REJECTED @science draft" in str(c.get("body") or "") for c in cp.comments)

        # Step 8: Chief inspects verified outputs and delivers final outcome cleanly
        cp.enqueue_event(
            event_id="ev-chief-final-3",
            app_slug="chief",
            agent_session_id="sess-chief-1",
            issue_id="HER-31",
            prompt_body="FINAL_PHASE: Verify all deliverables pass threshold and deliver final outcome.",
        )
        _wait_until(
            lambda: cp.events["ev-chief-final-3"]["status"] == "acked",
            timeout_s=15.0,
            label="Chief final verified delivery",
        )

        # Clean graceful shutdown of Runner #2 via SIGTERM
        proc2.terminate()
        rc2 = proc2.wait(timeout=8.0)
        assert rc2 == 0, f"Runner #2 failed clean shutdown: rc={rc2}, log={runner2_log.read_text(encoding='utf-8', errors='replace') if runner2_log.exists() else ''}"
        proc2 = None

        # Verify Linear API received structured responses & no lost/duplicate events remain
        chief_responses = [
            a["content"].get("body", "")
            for a in cp.activities
            if a["app_slug"] == "chief" and a["content"].get("type") == "response"
        ]
        assert any("HER-31 VERIFIED OUTCOME: science calibrated accuracy=0.94" in b for b in chief_responses), chief_responses
        pe_rows = _db_query(db_path, "SELECT event_id, status FROM processed_events")
        assert all(r["status"] == "done" for r in pe_rows), pe_rows
        assert len(pe_rows) == 7  # chief-plan, science-1, ops-1, gtm-1, chief-review, science-rev-2, chief-final
        assert any("ev-ops-del-1" in rq for rq in cp.ws_requeued_history)
    finally:
        for p in (proc1, proc2):
            if p is not None and p.poll() is None:
                p.kill()
                p.wait(timeout=3.0)
        for pid in recorded_child_pids:
            if not _pid_gone(pid):
                try:
                    os.kill(pid, signal.SIGTERM)
                except OSError:
                    pass
        cp.stop()


def _pid_gone(pid: int) -> bool:
    try:
        os.kill(pid, 0)
        return False
    except OSError:
        return True


def test_her31_founder_cli_only_approval_fail_closed_matrix_and_cli_delegate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Verify strict `founder_cli`-only approvals (comment/webhook bypasses rejected) + CLI `delegate`."""
    state_dir = tmp_path / "state"
    state_dir.mkdir(parents=True, exist_ok=True)
    db_path = state_dir / "runner.sqlite"
    sec_file = state_dir / "secrets.env"
    reg_file = state_dir / "linear_apps.json"

    bridge_token = "hub-auth-tok"
    gw_secret = "gw-matrix-secret"
    apr_secret = "apr-matrix-secret"
    sec_file.write_text(f"HUB_BRIDGE_TOKEN={bridge_token}\nAPPROVAL_SIGNING_SECRET={apr_secret}\n", encoding="utf-8")
    reg_file.write_text(json.dumps({"apps": {k: {"app_user_id": v} for k, v in _APP_USER_IDS.items()}}), encoding="utf-8")

    cp = _HermeticControlPlane(bridge_token=bridge_token, fence_epoch=1, execution_mode="native_full")
    base_url = cp.start()
    dispatched: list[str] = []
    store = LinearSessionStore(db_path)
    store.update_fence_state(execution_mode="native_full", fence_epoch=1)

    gw = ActionGatewayServer(
        store,
        gateway_secret=gw_secret,
        approval_signing_secret=apr_secret,
        handlers={"vast_launch": lambda r: dispatched.append(r["operation_id"]) or {"ok": True}},
        dry_actions=False,
    )
    try:
        gw_url = gw.start()
        sess_token = sign_session_fence_token(
            gw_secret,
            session_id="sess-ops-auth",
            app_slug="ops",
            fence_epoch=1,
            expires_at_epoch_s=int(time.time()) + 300,
        )

        # 1. Comment text & webhook/elicitation callbacks can NEVER mint approvals
        for non_founder_src in ("comment_text", "linear_comment", "webhook", "elicitation_callback", "agent_tool"):
            with pytest.raises(ValueError, match="founder_cli"):
                validate_approval_mint_source(non_founder_src)
            with pytest.raises(ApprovalError, match="founder_cli"):
                store.create_approval(
                    approval_id=f"apr-bad-{non_founder_src}",
                    issue_id="HER-31",
                    agent_session_id="sess-ops-auth",
                    app_slug="ops",
                    action_type="vast_launch",
                    max_budget_usd=40.0,
                    target_scope="offer:99",
                    mint_source=non_founder_src,
                    signing_secret=apr_secret,
                )

        # Even if a rogue DB write bypassed create_approval with mint_source='webhook' or 'comment_text',
        # consume_approval and ActionGatewayServer still fail closed!
        with sqlite3.connect(str(db_path)) as conn:
            conn.execute(
                """
                INSERT INTO approvals (
                    approval_id, issue_id, agent_session_id, app_slug, action_type, max_budget_usd,
                    target_scope, expires_at, used, nonce, mint_source, mint_sig, spent_usd, created_at
                ) VALUES ('apr-db-comment', 'HER-31', 'sess-ops-auth', 'ops', 'vast_launch', 50.0,
                    'offer:99', '2099-01-01T00:00:00Z', 0, 'n1', 'comment_text', 'deadbeef', 0.0, '2026-01-01T00:00:00Z')
                """
            )
        with pytest.raises(GatewayDeniedError, match="403"):
            call_action_gateway(
                gw_url,
                sess_token,
                {
                    "operation_id": "op-comment-bypass",
                    "action_type": "vast_launch",
                    "issue_id": "HER-31",
                    "approval_id": "apr-db-comment",
                    "approval_sig": "deadbeef",
                    "requested_cost_usd": 10.0,
                    "target_scope": "offer:99",
                    "target_payload": {"offer": 99},
                },
            )

        # 2. Mint genuine founder_cli approval -> verify actor, HMAC, scope, budget, replay, and fence enforcement
        apr = store.create_approval(
            approval_id="apr-founder-valid",
            issue_id="HER-31",
            agent_session_id="sess-ops-auth",
            app_slug="ops",
            action_type="vast_launch",
            max_budget_usd=30.0,
            target_scope="offer:42",
            mint_source="founder_cli",
            signing_secret=apr_secret,
        )

        # Non-founder Linear actor_user_id (e.g., webhook select event from unauthorized user) -> 403
        with pytest.raises(GatewayDeniedError, match="403"):
            call_action_gateway(
                gw_url,
                sess_token,
                {
                    "operation_id": "op-wrong-actor",
                    "action_type": "vast_launch",
                    "issue_id": "HER-31",
                    "actor_user_id": "other-user-not-eric",
                    "approval_id": "apr-founder-valid",
                    "approval_sig": apr["mint_sig"],
                    "requested_cost_usd": 20.0,
                    "target_scope": "offer:42",
                    "target_payload": {"offer": 42},
                },
            )

        # Tampered HMAC -> 403
        with pytest.raises(GatewayDeniedError, match="403"):
            call_action_gateway(
                gw_url,
                sess_token,
                {
                    "operation_id": "op-bad-hmac",
                    "action_type": "vast_launch",
                    "issue_id": "HER-31",
                    "approval_id": "apr-founder-valid",
                    "approval_sig": "0" * 64,
                    "requested_cost_usd": 20.0,
                    "target_scope": "offer:42",
                    "target_payload": {"offer": 42},
                },
            )

        # Exceeds max_budget_usd or wrong target_scope -> 403
        with pytest.raises(GatewayDeniedError, match="403"):
            call_action_gateway(
                gw_url,
                sess_token,
                {
                    "operation_id": "op-over-budget",
                    "action_type": "vast_launch",
                    "issue_id": "HER-31",
                    "approval_id": "apr-founder-valid",
                    "approval_sig": apr["mint_sig"],
                    "requested_cost_usd": 31.0,
                    "target_scope": "offer:42",
                    "target_payload": {"offer": 42},
                },
            )
        with pytest.raises(GatewayDeniedError, match="403"):
            call_action_gateway(
                gw_url,
                sess_token,
                {
                    "operation_id": "op-wrong-scope",
                    "action_type": "vast_launch",
                    "issue_id": "HER-31",
                    "approval_id": "apr-founder-valid",
                    "approval_sig": apr["mint_sig"],
                    "requested_cost_usd": 20.0,
                    "target_scope": "offer:99",
                    "target_payload": {"offer": 99},
                },
            )
        assert dispatched == []

        # Valid founder_cli call executes ONCE
        res_ok = call_action_gateway(
            gw_url,
            sess_token,
            {
                "operation_id": "op-valid-once",
                "action_type": "vast_launch",
                "issue_id": "HER-31",
                "approval_id": "apr-founder-valid",
                "approval_sig": apr["mint_sig"],
                "requested_cost_usd": 20.0,
                "target_scope": "offer:42",
                "target_payload": {"offer": 42},
            },
        )
        assert res_ok["ok"] is True and res_ok["deduplicated"] is False
        assert dispatched == ["op-valid-once"]

        # Distinct operation_id attempting to reuse consumed single-use approval MUST fail closed (403)
        with pytest.raises(GatewayDeniedError, match="403"):
            call_action_gateway(
                gw_url,
                sess_token,
                {
                    "operation_id": "op-reuse-distinct",
                    "action_type": "vast_launch",
                    "issue_id": "HER-31",
                    "approval_id": "apr-founder-valid",
                    "approval_sig": apr["mint_sig"],
                    "requested_cost_usd": 20.0,
                    "target_scope": "offer:42",
                    "target_payload": {"offer": 42, "extra": 1},
                },
            )
        assert dispatched == ["op-valid-once"]

        # Webhook/elicitation signal="select" payload cannot grant approval when mint_source != founder_cli
        select_claim = extract_interactive_approval(
            {
                "action": "prompted",
                "agentActivity": {
                    "signal": "select",
                    "signalMetadata": {"actor": {"id": ERIC_LINEAR_USER_ID}},
                    "content": {
                        "type": "response",
                        "body": json.dumps(
                            {
                                "approval_id": "apr-webhook-attempt",
                                "mint_source": "elicitation_callback",
                                "issue_id": "HER-31",
                                "action_type": "vast_launch",
                                "target_scope": "offer:99",
                            }
                        ),
                    },
                },
            }
        )
        if select_claim and select_claim.get("approval_id"):
            with pytest.raises(GatewayDeniedError, match="403"):
                call_action_gateway(
                    gw_url,
                    sess_token,
                    {
                        "operation_id": "op-select-bypass",
                        "action_type": "vast_launch",
                        "issue_id": "HER-31",
                        "approval_id": str(select_claim["approval_id"]),
                        "requested_cost_usd": 10.0,
                        "target_scope": "offer:99",
                        "target_payload": {"offer": 99},
                    },
                )

        # Real CLI `delegate` routed to loopback GraphQL + Bridge creates specialist session event
        class _LoopbackLinearClient(LinearGraphQLClient):
            def __init__(self, *, bridge_client: BridgeClient | None = None, **kw: Any) -> None:
                kw.setdefault("endpoint", f"{base_url}/graphql")
                super().__init__(bridge_client=bridge_client, **kw)

        monkeypatch.setattr(linear_agent_cli, "LinearGraphQLClient", _LoopbackLinearClient)
        rc = linear_agent_cli.main(
            [
                "--secrets-env",
                str(sec_file),
                "--bridge-url",
                base_url,
                "--bridge-token",
                bridge_token,
                "--db-path",
                str(db_path),
                "delegate",
                "--app",
                "chief",
                "--to",
                "science",
                "--issue",
                "HER-31",
                "--brief",
                "Verify calibrated ablation metrics",
                "--sub-issue-title",
                "CLI delegated ablation",
                "--registry",
                str(reg_file),
            ]
        )
        assert rc == 0
        out = json.loads(capsys.readouterr().out)
        assert out["issueCreate"]["success"] is True
        assert any(s["to_app"] == "science" and s["title"] == "CLI delegated ablation" for s in cp.sub_issues)
    finally:
        gw.stop()
        cp.stop()
