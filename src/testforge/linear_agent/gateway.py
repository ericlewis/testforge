"""Guarded local HTTP action gateway enforcing fence_epoch & founder_cli approvals before external side effects."""

from __future__ import annotations

import http.server
import json
import threading
import urllib.error
import urllib.request
from typing import Any, Callable

from testforge.linear_agent.security import ERIC_LINEAR_USER_ID, scrub_secrets, verify_session_fence_token
from testforge.linear_agent.store import ApprovalError, FenceError, LinearSessionStore

ActionHandler = Callable[[dict[str, Any]], Any]


class GatewayDeniedError(PermissionError):
    """Raised when the guarded action gateway denies an action (HTTP 403)."""


class ActionGatewayServer:
    """In-process loopback HTTP gateway inside trusted Hub runner isolating host credentials from `agy` children."""

    def __init__(
        self,
        store: LinearSessionStore,
        *,
        gateway_secret: str,
        approval_signing_secret: str | None = None,
        handlers: dict[str, ActionHandler] | None = None,
        require_approval_for: frozenset[str] = frozenset({"vast_launch", "cf_deploy", "hf_deploy", "spark_claim"}),
        dry_actions: bool = False,
    ) -> None:
        self.store = store
        self.gateway_secret = gateway_secret
        self.approval_signing_secret = approval_signing_secret
        self.handlers: dict[str, ActionHandler] = dict(handlers or {})
        self.require_approval_for = require_approval_for
        self.dry_actions = bool(dry_actions)
        self._httpd: http.server.ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None

    @property
    def url(self) -> str:
        if self._httpd is None:
            raise RuntimeError("ActionGatewayServer is not started")
        return f"http://127.0.0.1:{self._httpd.server_port}"

    def start(self) -> str:
        if self._httpd is not None:
            return self.url
        gateway = self

        class _Handler(http.server.BaseHTTPRequestHandler):
            def do_POST(self) -> None:
                if self.path != "/v1/action":
                    self._reply(404, {"error": "Not found"})
                    return
                auth = self.headers.get("Authorization", "")
                token = auth[7:].strip() if auth.lower().startswith("bearer ") else ""
                length = int(self.headers.get("Content-Length", "0"))
                try:
                    body = json.loads(self.rfile.read(length).decode("utf-8"))
                    if not isinstance(body, dict):
                        raise ValueError("JSON body must be an object")
                except Exception as exc:
                    self._reply(400, {"error": f"Invalid JSON: {exc}"})
                    return

                status, resp = gateway.execute_request(token=token, payload=body)
                self._reply(status, resp)

            def _reply(self, status: int, data: dict[str, Any]) -> None:
                raw = json.dumps(data).encode("utf-8")
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def log_message(self, format: str, *args: object) -> None:
                return

        self._httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        self._thread = threading.Thread(target=self._httpd.serve_forever, daemon=True)
        self._thread.start()
        return self.url

    def stop(self) -> None:
        if self._httpd is not None:
            self._httpd.shutdown()
            self._httpd.server_close()
            self._httpd = None
        self._thread = None

    def execute_request(self, *, token: str, payload: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        """Validate fence token + live DB fence_epoch + founder_cli approval before running side effect."""
        try:
            claims = verify_session_fence_token(self.gateway_secret, token)
        except Exception as exc:
            return 403, {"ok": False, "denied": True, "reason": f"invalid_fence_token: {exc}"}

        session_id = str(claims["session_id"])
        expected_epoch = int(claims["fence_epoch"])
        action_type = str(payload.get("action_type") or "").strip()
        operation_id = str(payload.get("operation_id") or "").strip()
        issue_id = str(payload.get("issue_id") or "").strip()
        target_payload = payload.get("target_payload")

        if not action_type or not operation_id:
            return 400, {"ok": False, "error": "operation_id and action_type are required"}

        try:
            self.store.assert_fence_active(expected_epoch)
        except FenceError as exc:
            return 403, {"ok": False, "denied": True, "reason": scrub_secrets(str(exc))}

        needs_approval = bool(action_type in self.require_approval_for or payload.get("approval_id"))
        approval_id = str(payload.get("approval_id") or "").strip()
        if needs_approval and not approval_id:
            return 403, {
                "ok": False,
                "denied": True,
                "reason": f"founder_cli approval_id required for {action_type}",
            }

        existing_prior = self.store.lookup_external_action(
            operation_id=operation_id,
            session_id=session_id,
            action_type=action_type,
            target_payload=target_payload,
        )
        if (
            existing_prior is not None
            and existing_prior.get("status") in ("started", "completed", "dry_run")
            and (existing_prior.get("issue_id") or "") == issue_id
            and str(existing_prior.get("session_id") or "") == session_id
            and str(existing_prior.get("action_type") or "") == action_type
        ):
            if needs_approval:
                try:
                    self.store.verify_consumed_replay_approval(
                        approval_id,
                        actor_user_id=str(payload.get("actor_user_id") or ERIC_LINEAR_USER_ID),
                        issue_id=issue_id,
                        action_type=action_type,
                        requested_cost_usd=float(payload.get("requested_cost_usd") or 0.0),
                        target_scope=str(payload.get("target_scope") or ""),
                        signing_secret=self.approval_signing_secret,
                        approval_sig=payload.get("approval_sig"),
                    )
                except ApprovalError as exc:
                    return 403, {"ok": False, "denied": True, "reason": scrub_secrets(str(exc))}
            return 200, {"ok": True, "deduplicated": True, "existing": existing_prior}

        if needs_approval:
            try:
                self.store.consume_approval(
                    approval_id,
                    actor_user_id=str(payload.get("actor_user_id") or ERIC_LINEAR_USER_ID),
                    issue_id=issue_id,
                    action_type=action_type,
                    requested_cost_usd=float(payload.get("requested_cost_usd") or 0.0),
                    target_scope=str(payload.get("target_scope") or ""),
                    signing_secret=self.approval_signing_secret,
                    approval_sig=payload.get("approval_sig"),
                    expected_fence_epoch=expected_epoch,
                )
            except (ApprovalError, FenceError) as exc:
                return 403, {"ok": False, "denied": True, "reason": scrub_secrets(str(exc))}

        try:
            started, existing = self.store.begin_external_action(
                operation_id=operation_id,
                session_id=session_id,
                issue_id=issue_id or None,
                action_type=action_type,
                target_payload=target_payload,
                expected_fence_epoch=expected_epoch,
                cost_usd=float(payload.get("requested_cost_usd") or 0.0),
            )
        except FenceError as exc:
            return 403, {"ok": False, "denied": True, "reason": scrub_secrets(str(exc))}

        if not started:
            return 200, {"ok": True, "deduplicated": True, "existing": existing}

        if self.dry_actions:
            dry_result = {
                "dry_run": True,
                "m1_side_effects_disabled": True,
                "action_type": action_type,
                "operation_id": operation_id,
                "issue_id": issue_id,
            }
            self.store.complete_external_action(
                operation_id,
                status="dry_run",
                result=dry_result,
                expected_fence_epoch=expected_epoch,
            )
            return 200, {"ok": True, "dry_run": True, "deduplicated": False, "result": dry_result}

        handler = self.handlers.get(action_type)
        if handler is None:
            self.store.complete_external_action(
                operation_id,
                status="denied_unregistered",
                result={"error": f"No handler registered for {action_type}"},
            )
            return 403, {"ok": False, "denied": True, "reason": f"No registered handler for {action_type}"}

        try:
            result = handler(payload)
            self.store.complete_external_action(
                operation_id, status="completed", result=result, expected_fence_epoch=expected_epoch
            )
            return 200, {"ok": True, "deduplicated": False, "result": result}
        except FenceError as exc:
            return 403, {"ok": False, "denied": True, "reason": scrub_secrets(str(exc))}
        except Exception as exc:
            err = scrub_secrets(str(exc))
            self.store.complete_external_action(operation_id, status="failed", result={"error": err})
            return 500, {"ok": False, "error": err}


def call_action_gateway(gateway_url: str, session_fence_token: str, payload: dict[str, Any]) -> dict[str, Any]:
    """Client helper invoked inside isolated child sessions to traverse the guarded action gateway."""
    req = urllib.request.Request(
        f"{gateway_url.rstrip('/')}/v1/action",
        data=json.dumps(payload).encode("utf-8"),
        method="POST",
        headers={
            "Authorization": f"Bearer {session_fence_token}",
            "Content-Type": "application/json",
            "User-Agent": "testforge-linear-agent/0.1",
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=30.0) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        raw = exc.read().decode("utf-8", errors="replace") if exc.fp else str(exc)
        raise GatewayDeniedError(f"Gateway HTTP {exc.code}: {scrub_secrets(raw)}") from exc
