#!/usr/bin/env python3
"""Secret-safe real-time Hive Status & SSE API for iOS (`GET /v1/hive/status`, `GET /v1/hive/stream`)."""

from __future__ import annotations

import argparse
import hashlib
import hmac
import json
import os
import re
import subprocess
import sys
import threading
import time
from datetime import datetime, timezone
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Callable
from urllib.parse import urlparse

_REPO_ROOT = Path(__file__).resolve().parent.parent
_SRC_DIR = _REPO_ROOT / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

_SECRET_KEY_RE = re.compile(
    r"(?:^|_)(?:token|secret|password|passwd|api_key|apikey|authorization|auth|credential|private_key|ssh_key|cookie|env)(?:$|_)",
    re.IGNORECASE,
)
_INLINE_SECRET_PATTERNS = (
    re.compile(r"\bhf_[A-Za-z0-9]{10,}\b"),
    re.compile(r"\bsk-[A-Za-z0-9_-]{16,}\b"),
    re.compile(r"\bghp_[A-Za-z0-9]{20,}\b"),
    re.compile(r"\bgithub_pat_[A-Za-z0-9_]{20,}\b"),
    re.compile(r"\bBearer\s+[A-Za-z0-9._~+/=-]{8,}\b", re.IGNORECASE),
    re.compile(r"(?:VAST_API_KEY|HF_TOKEN|HIVE_STATUS_TOKEN)\s*=\s*\S+", re.IGNORECASE),
)

_HF_INSTANCE_DPH: dict[str, float] = {
    "nvidia-l4": 0.80,
    "nvidia-l40s": 1.80,
    "nvidia-a10g": 1.00,
    "nvidia-a100": 2.50,
    "nvidia-h100": 4.50,
}

DEFAULT_HF_ENDPOINT_NAMES = ("herb-150m-rs", "herb-omni", "herb-380m-rs", "herb-omni-v3-rs")


def utc_now_iso() -> str:
    """Return current UTC timestamp in ISO-8601 seconds format."""
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def scrub_text(text: str, max_len: int = 240) -> str:
    """Scrub inline secret-like substrings from a string and bound its length."""
    cleaned = text
    for pat in _INLINE_SECRET_PATTERNS:
        cleaned = pat.sub("[REDACTED]", cleaned)
    cleaned = " ".join(cleaned.split())
    if len(cleaned) > max_len:
        return cleaned[: max_len - 1].rstrip() + "…"
    return cleaned


def sanitize_payload(obj: Any) -> Any:
    """Recursively sanitize dicts/lists/strings so secrets or raw env dumps never leak."""
    if isinstance(obj, dict):
        out: dict[str, Any] = {}
        for k, v in obj.items():
            key_str = str(k)
            if _SECRET_KEY_RE.search(key_str):
                out[key_str] = "[REDACTED]"
            else:
                out[key_str] = sanitize_payload(v)
        return out
    if isinstance(obj, list):
        return [sanitize_payload(item) for item in obj]
    if isinstance(obj, str):
        return scrub_text(obj, max_len=512)
    return obj


def _collect_git_head(repo_root: Path = _REPO_ROOT) -> dict[str, str]:
    """Collect current git branch, HEAD SHA, and commit subject."""
    def _git(*args: str) -> str:
        try:
            proc = subprocess.run(
                ["git", *args],
                cwd=str(repo_root),
                capture_output=True,
                text=True,
                timeout=3.0,
                check=True,
            )
            return proc.stdout.strip()
        except Exception:
            return ""

    head = _git("rev-parse", "HEAD")
    branch = _git("branch", "--show-current") or "detached"
    subject = _git("log", "-1", "--pretty=%s")
    return {
        "branch": branch,
        "head": head,
        "short_head": head[:7] if head else "",
        "subject": scrub_text(subject, max_len=140),
    }


def _collect_vast_fleet() -> list[dict[str, Any]]:
    """Best-effort sanitized Vast GPU fleet summary."""
    try:
        from testforge.box.vast_fleet import list_instances

        raw = list_instances()
    except Exception:
        return []

    clusters: list[dict[str, Any]] = []
    for inst in raw:
        if not isinstance(inst, dict):
            continue
        clusters.append(
            {
                "id": str(inst.get("id", "")),
                "label": scrub_text(str(inst.get("label") or ""), max_len=64),
                "status": str(inst.get("actual_status") or "unknown"),
                "gpu_name": str(inst.get("gpu_name") or ""),
                "num_gpus": int(inst.get("num_gpus") or 0),
                "dph_total": round(float(inst.get("dph_total") or 0.0), 4),
            }
        )
    return clusters


def _collect_hf_endpoints(
    endpoint_names: tuple[str, ...] = DEFAULT_HF_ENDPOINT_NAMES,
    namespace: str = "ericlewis",
) -> list[dict[str, Any]]:
    """Best-effort sanitized HF Inference Endpoint summary (explicit namespace)."""
    try:
        from huggingface_hub import get_inference_endpoint
    except Exception:
        return []

    endpoints: list[dict[str, Any]] = []
    for name in endpoint_names:
        try:
            ep = get_inference_endpoint(name=name, namespace=namespace)
            raw = getattr(ep, "raw", {}) or {}
            compute = raw.get("compute", {}) if isinstance(raw, dict) else {}
            scaling = compute.get("scaling", {}) if isinstance(compute, dict) else {}
            model = raw.get("model", {}) if isinstance(raw, dict) else {}
            status_obj = raw.get("status", {}) if isinstance(raw, dict) else {}
            accel = str(compute.get("accelerator") or "")
            inst_type = str(compute.get("instanceType") or "")
            inst_size = str(compute.get("instanceSize") or "")
            min_rep = int(scaling.get("minReplica") or 0)
            max_rep = int(scaling.get("maxReplica") or 0)
            ready_rep = int(status_obj.get("readyReplica") or 0)
            state = str(status_obj.get("state") or getattr(ep, "status", "unknown"))
            unit_dph = _HF_INSTANCE_DPH.get(inst_type, 0.0)
            active_reps = ready_rep if ready_rep > 0 else (min_rep if state == "running" else 0)
            endpoints.append(
                {
                    "name": name,
                    "status": state,
                    "model": scrub_text(str(model.get("repository") or ""), max_len=96),
                    "accelerator": accel,
                    "instance_type": inst_type,
                    "instance_size": inst_size,
                    "min_replica": min_rep,
                    "max_replica": max_rep,
                    "ready_replica": ready_rep,
                    "est_dph": round(unit_dph * active_reps, 4),
                }
            )
        except Exception:
            continue
    return endpoints


def _collect_ops_board(limit: int = 8) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Read Spark claims and recent board headlines from ops_board."""
    try:
        import scripts.ops_board as ops_board

        ops_dir = ops_board.resolve_ops_dir()
        claims_raw, msgs_raw = ops_board.read_status(ops_dir)
    except Exception:
        return [], []

    claims: list[dict[str, Any]] = []
    for c in claims_raw:
        node = str(c.get("node") or "")
        if not node or "bolt" in node.lower():
            continue
        claims.append(
            {
                "node": node,
                "owner": scrub_text(str(c.get("owner") or ""), max_len=48),
                "note": scrub_text(str(c.get("note") or ""), max_len=140),
                "claimed_at": str(c.get("claimed_at") or ""),
            }
        )

    headlines: list[dict[str, Any]] = []
    for m in msgs_raw[-limit:]:
        headlines.append(
            {
                "timestamp": str(m.get("timestamp") or ""),
                "from": scrub_text(str(m.get("from") or ""), max_len=48),
                "to": scrub_text(str(m.get("to") or "all"), max_len=48),
                "headline": scrub_text(str(m.get("msg") or ""), max_len=180),
            }
        )
    headlines.reverse()
    return claims, headlines


class HiveStatusCollector:
    """Collects sanitized fleet spend, training runs, Spark claims, git HEAD, and board headlines."""

    def __init__(
        self,
        *,
        git_fn: Callable[[], dict[str, str]] | None = None,
        vast_fn: Callable[[], list[dict[str, Any]]] | None = None,
        hf_fn: Callable[[], list[dict[str, Any]]] | None = None,
        ops_fn: Callable[[], tuple[list[dict[str, Any]], list[dict[str, Any]]]] | None = None,
    ) -> None:
        self._git_fn = git_fn or _collect_git_head
        self._vast_fn = vast_fn or _collect_vast_fleet
        self._hf_fn = hf_fn or _collect_hf_endpoints
        self._ops_fn = ops_fn or _collect_ops_board

    def collect(self) -> dict[str, Any]:
        """Collect and sanitize a full Hive status snapshot."""
        git_info = self._git_fn()
        vast_clusters = [
            c
            for c in self._vast_fn()
            if "kfih4amf4z50hf" not in str(c.get("id", "")).lower()
            and "kfih4amf4z50hf" not in str(c.get("label", "")).lower()
        ]
        hf_endpoints = self._hf_fn()
        raw_claims, headlines = self._ops_fn()
        claims = [c for c in raw_claims if "bolt" not in str(c.get("node", "")).lower()]

        active_vast_statuses = {"running", "loading", "created", "starting"}
        vast_dph = sum(
            float(c.get("dph_total") or 0.0)
            for c in vast_clusters
            if str(c.get("status") or "").lower() in active_vast_statuses
        )
        hf_dph = sum(float(e.get("est_dph") or 0.0) for e in hf_endpoints)

        active_training_runs: list[dict[str, Any]] = []
        for c in vast_clusters:
            if str(c.get("status") or "").lower() in active_vast_statuses:
                active_training_runs.append(
                    {
                        "source": "vast",
                        "id": str(c.get("id") or ""),
                        "name": str(c.get("label") or f"vast-{c.get('id', '')}"),
                        "status": str(c.get("status") or "running"),
                        "hardware": f"{c.get('num_gpus', 0)}x {c.get('gpu_name', '')}".strip(),
                        "dph": round(float(c.get("dph_total") or 0.0), 4),
                    }
                )
        for claim in claims:
            active_training_runs.append(
                {
                    "source": "spark",
                    "id": str(claim.get("node") or ""),
                    "name": str(claim.get("note") or claim.get("node") or ""),
                    "owner": str(claim.get("owner") or ""),
                    "status": "claimed",
                    "hardware": "DGX Spark GB10",
                    "dph": 0.0,
                }
            )

        payload = {
            "schema_version": "hive_status_v1",
            "timestamp": utc_now_iso(),
            "git": git_info,
            "fleet_spend": {
                "vast_dph": round(vast_dph, 4),
                "hf_endpoints_dph": round(hf_dph, 4),
                "total_dph": round(vast_dph + hf_dph, 4),
                "vast_clusters": vast_clusters,
                "hf_endpoints": hf_endpoints,
            },
            "sparks": {
                "active_claims": len(claims),
                "claims": claims,
            },
            "active_training_runs": active_training_runs,
            "board_headlines": headlines,
        }
        return sanitize_payload(payload)


def snapshot_digest(snapshot: dict[str, Any]) -> str:
    """Compute a stable SHA-256 digest ignoring the volatile top-level timestamp."""
    comparable = {k: v for k, v in snapshot.items() if k != "timestamp"}
    encoded = json.dumps(comparable, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def format_sse_event(event: str, data: dict[str, Any], event_id: int | None = None) -> bytes:
    """Format a Server-Sent Events frame compatible with iOS URLSession.AsyncBytes."""
    lines: list[str] = []
    if event_id is not None:
        lines.append(f"id: {event_id}")
    lines.append(f"event: {event}")
    lines.append(f"data: {json.dumps(sanitize_payload(data), separators=(',', ':'))}")
    return ("\n".join(lines) + "\n\n").encode("utf-8")


class HiveStatusServer(ThreadingHTTPServer):
    """Threaded HTTP server carrying collector, bearer token, and SSE cadence settings."""

    allow_reuse_address = True
    daemon_threads = True

    def __init__(
        self,
        server_address: tuple[str, int],
        *,
        collector: HiveStatusCollector,
        bearer_token: str | None,
        allow_insecure_no_auth: bool = False,
        poll_interval_s: float = 5.0,
        heartbeat_interval_s: float = 15.0,
        max_stream_events: int | None = None,
    ) -> None:
        if not bearer_token and not allow_insecure_no_auth:
            raise ValueError(
                "HIVE_STATUS_TOKEN (or --token) is required unless --allow-insecure-local-dev is set."
            )
        self.collector = collector
        self.bearer_token = bearer_token
        self.allow_insecure_no_auth = allow_insecure_no_auth
        self.poll_interval_s = max(0.05, float(poll_interval_s))
        self.heartbeat_interval_s = max(0.05, float(heartbeat_interval_s))
        self.max_stream_events = max_stream_events
        self.shutdown_event = threading.Event()
        super().__init__(server_address, HiveStatusHandler)


class HiveStatusHandler(BaseHTTPRequestHandler):
    """HTTP handler for `/health`, `/v1/hive/status`, and `/v1/hive/stream`."""

    protocol_version = "HTTP/1.1"
    server: HiveStatusServer

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        """Suppress default stderr access logs that could echo sensitive paths/headers."""
        return

    def _is_authorized(self) -> bool:
        if self.server.allow_insecure_no_auth and not self.server.bearer_token:
            return True
        expected = self.server.bearer_token or ""
        header = self.headers.get("Authorization", "")
        if not header.startswith("Bearer "):
            return False
        provided = header[len("Bearer ") :].strip()
        if not provided or not expected:
            return False
        return hmac.compare_digest(provided.encode("utf-8"), expected.encode("utf-8"))

    def _send_json(self, status: int, body: dict[str, Any], extra_headers: dict[str, str] | None = None) -> None:
        raw = json.dumps(sanitize_payload(body), indent=2).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.send_header("Cache-Control", "no-store")
        if extra_headers:
            for k, v in extra_headers.items():
                self.send_header(k, v)
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self) -> None:  # noqa: N802
        path = urlparse(self.path).path
        if path == "/health":
            self._send_json(HTTPStatus.OK, {"status": "ok", "service": "hive-status"})
            return

        if not self._is_authorized():
            self._send_json(
                HTTPStatus.UNAUTHORIZED,
                {"error": "unauthorized", "detail": "Valid Bearer token required."},
                extra_headers={"WWW-Authenticate": 'Bearer realm="hive-status"'},
            )
            return

        if path == "/v1/hive/status":
            snapshot = self.server.collector.collect()
            self._send_json(HTTPStatus.OK, snapshot)
            return

        if path == "/v1/hive/stream":
            self._handle_sse_stream()
            return

        self._send_json(HTTPStatus.NOT_FOUND, {"error": "not_found"})

    def _handle_sse_stream(self) -> None:
        self.close_connection = True
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "keep-alive")
        self.send_header("X-Accel-Buffering", "no")
        self.end_headers()

        seq = 1
        sent = 0
        last_digest = ""
        last_heartbeat = time.monotonic()

        try:
            snap = self.server.collector.collect()
            last_digest = snapshot_digest(snap)
            self.wfile.write(format_sse_event("snapshot", snap, event_id=seq))
            self.wfile.flush()
            seq += 1
            sent += 1

            while not self.server.shutdown_event.is_set():
                if self.server.max_stream_events is not None and sent >= self.server.max_stream_events:
                    break
                if self.server.shutdown_event.wait(timeout=self.server.poll_interval_s):
                    break

                now = time.monotonic()
                snap = self.server.collector.collect()
                digest = snapshot_digest(snap)
                if digest != last_digest:
                    last_digest = digest
                    self.wfile.write(format_sse_event("delta", snap, event_id=seq))
                    self.wfile.flush()
                    seq += 1
                    sent += 1
                    last_heartbeat = now
                elif now - last_heartbeat >= self.server.heartbeat_interval_s:
                    self.wfile.write(
                        format_sse_event("heartbeat", {"timestamp": utc_now_iso()}, event_id=seq)
                    )
                    self.wfile.flush()
                    seq += 1
                    sent += 1
                    last_heartbeat = now
        except (BrokenPipeError, ConnectionResetError, OSError):
            return


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Serve real-time secret-safe Hive Status & SSE API.")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8787)
    ap.add_argument("--token", default="", help="Bearer token (defaults to HIVE_STATUS_TOKEN env var).")
    ap.add_argument(
        "--allow-insecure-local-dev",
        action="store_true",
        help="Allow running without Bearer auth (for local loopback dev only).",
    )
    ap.add_argument("--poll-interval", type=float, default=5.0)
    ap.add_argument("--heartbeat-interval", type=float, default=15.0)
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    token = args.token.strip() or os.environ.get("HIVE_STATUS_TOKEN", "").strip()
    server = HiveStatusServer(
        (args.host, args.port),
        collector=HiveStatusCollector(),
        bearer_token=token or None,
        allow_insecure_no_auth=args.allow_insecure_local_dev,
        poll_interval_s=args.poll_interval,
        heartbeat_interval_s=args.heartbeat_interval,
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.shutdown_event.set()
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
