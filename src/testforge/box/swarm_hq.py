"""Live Swarm HQ backend: 7-VP Roster/Board aggregator, Multi-Channel Webhook Alerter, and Founder Inbox bridge.

Powers View 6 (Swarm HQ) in TestForge Workbench without external dependencies:
- Aggregates live Swarm board events (`swarm_board.jsonl`) + shared Ops Board (`~/bucket/ops/claims/*.json` & `messages/*.json`).
- Derives live 7-VP + Coordinator roster state (monogram, role, model, working/waiting/idle state, claimed nodes, last post age).
- Manages an atomic, lock-safe `founder_inbox.jsonl` directive bridge (append, list, acknowledge/resolve).
- Dispatches deduplicated alerts to Slack, Discord, Telegram, and ntfy with strict SSRF/secret-masking guardrails.
"""

from __future__ import annotations

import fcntl
import hashlib
import html
import ipaddress
import json
import os
import re
import secrets
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable
from urllib.parse import urlparse


# Canonical 3-tier executive team roster metadata (CEO -> 2 SVPs -> 7 VPs; augmented dynamically by observed agents/ICs).
DEFAULT_ROSTER_CATALOG: tuple[dict[str, str], ...] = (
    {"agent": "coordinator", "role": "CEO / Ops HQ", "monogram": "CO", "accent": "emerald", "tier": "ceo"},
    {"agent": "svp-ai", "role": "SVP AI & Science", "monogram": "SA", "accent": "violet", "tier": "svp"},
    {"agent": "svp-eng", "role": "SVP Systems, Product & Design", "monogram": "SE", "accent": "emerald", "tier": "svp"},
    {"agent": "vp-training", "role": "VP Training & Runs", "monogram": "TR", "accent": "amber", "tier": "vp"},
    {"agent": "vp-evals", "role": "VP Evals & QA", "monogram": "EV", "accent": "sky", "tier": "vp"},
    {"agent": "vp-serving", "role": "VP Serving & Infra", "monogram": "SV", "accent": "emerald", "tier": "vp"},
    {"agent": "vp-product", "role": "VP Product & Playgrounds", "monogram": "PR", "accent": "coral", "tier": "vp"},
    {"agent": "vp-research", "role": "VP Research & R&D", "monogram": "RS", "accent": "violet", "tier": "vp"},
    {"agent": "vp-perf", "role": "VP Performance & Kernels", "monogram": "PF", "accent": "amber", "tier": "vp"},
    {"agent": "vp-design", "role": "VP Design & Identity", "monogram": "DS", "accent": "coral", "tier": "vp"},
)

VALID_INBOX_PRIORITIES = frozenset({"low", "normal", "high", "urgent"})
VALID_INBOX_STATUSES = frozenset({"pending", "acknowledged", "resolved"})
VALID_ALERT_SEVERITIES = frozenset({"info", "done", "handoff", "warning", "alert", "critical"})

_MENTION_RE = re.compile(r"@([a-z0-9][a-z0-9_-]{1,31})", re.IGNORECASE)
_ALERT_KEYWORDS_RE = re.compile(
    r"\b(BLOCKER|CRITICAL|FATAL|FAILED|ERROR|CLEAR TO DESTROY|ALERT|EMERGENCY|ESCALAT\w*|ROLLBACK)\b",
    re.IGNORECASE,
)
_DONE_KEYWORDS_RE = re.compile(r"(\[done\]|\bCOMPLETE\b|\bCERTIFIED\b|\bLIVE VERIFIED\b|\bPASSED GREEN\b)", re.IGNORECASE)
_VAST_BURN_RE = re.compile(r"(?<![-\u2212])\$([0-9]+(?:\.[0-9]+)?)\s*/\s*hr", re.IGNORECASE)

TransportFn = Callable[[str, dict[str, str], bytes, float], tuple[int, str]]


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def parse_iso_timestamp(value: str | None) -> float | None:
    if not value or not isinstance(value, str):
        return None
    raw = value.strip()
    if not raw:
        return None
    for fmt in ("%Y-%m-%dT%H:%M:%SZ", "%Y-%m-%d %H:%M:%S", "%Y-%m-%dT%H:%M:%S.%fZ"):
        try:
            dt = datetime.strptime(raw, fmt).replace(tzinfo=timezone.utc)
            return dt.timestamp()
        except ValueError:
            continue
    try:
        dt = datetime.fromisoformat(raw.replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.timestamp()
    except ValueError:
        return None


def _is_forbidden_node(node: str) -> bool:
    """Enforce AGENTS.md strict hands-off rule for reserved bolt nodes."""
    return "bolt" in str(node or "").strip().lower()


def extract_mentions(text: str) -> list[str]:
    seen: list[str] = []
    for m in _MENTION_RE.finditer(text or ""):
        name = m.group(1).lower()
        if name not in seen:
            seen.append(name)
    return seen


def classify_message_severity(text: str, explicit: str | None = None) -> tuple[str, bool]:
    """Classify a swarm/ops message into (severity, is_done)."""
    body = str(text or "")
    is_done = bool(_DONE_KEYWORDS_RE.search(body))
    if explicit and explicit.strip().lower() in VALID_ALERT_SEVERITIES:
        sev = explicit.strip().lower()
        return sev, is_done or sev == "done"
    if _ALERT_KEYWORDS_RE.search(body):
        return "alert", is_done
    if is_done:
        return "done", True
    if extract_mentions(body):
        return "handoff", False
    return "info", False


def mask_url(url: str) -> str:
    """Return a display-safe masked URL that never reveals webhook secrets or tokens."""
    if not url:
        return ""
    try:
        parsed = urlparse(url)
        host = parsed.hostname or ""
        scheme = parsed.scheme or "https"
        port = f":{parsed.port}" if parsed.port else ""
        parts = [p for p in (parsed.path or "").split("/") if p]
        if not parts:
            return f"{scheme}://{host}{port}"
        if len(parts) == 1:
            return f"{scheme}://{host}{port}/{parts[0][:4]}•••"
        return f"{scheme}://{host}{port}/{parts[0]}/•••"
    except Exception:
        return "configured (masked)"


def mask_chat_id(chat_id: str) -> str:
    raw = str(chat_id or "").strip()
    if len(raw) <= 4:
        return "•••" if raw else ""
    return f"•••{raw[-4:]}"


def validate_webhook_url(url: str, *, allow_local: bool = False) -> str:
    """Validate webhook URL scheme and block metadata/SSRF targets."""
    cleaned = str(url or "").strip()
    if not cleaned:
        raise ValueError("Webhook URL is empty")
    parsed = urlparse(cleaned)
    if parsed.scheme not in ("http", "https"):
        raise ValueError(f"Unsupported webhook URL scheme: {parsed.scheme!r}")
    host = (parsed.hostname or "").strip().lower()
    if not host:
        raise ValueError("Webhook URL missing hostname")
    if host in ("metadata.google.internal", "metadata"):
        raise ValueError("Refusing cloud metadata webhook host")
    try:
        ip = ipaddress.ip_address(host)
        if ip.is_link_local or ip.is_multicast or ip.is_unspecified:
            raise ValueError(f"Refusing restricted webhook IP: {host}")
        if ip.is_loopback and not allow_local:
            raise ValueError("Loopback webhook targets require allow_local=True")
    except ValueError as exc:
        if "Refusing" in str(exc) or "Loopback" in str(exc):
            raise
        if host in ("localhost", "localhost.localdomain") and not allow_local:
            raise ValueError("Loopback webhook targets require allow_local=True")
    return cleaned


def _default_http_transport(url: str, headers: dict[str, str], body: bytes, timeout: float) -> tuple[int, str]:
    req = urllib.request.Request(url, data=body, headers=headers, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            status = int(getattr(resp, "status", 200))
            txt = resp.read(512).decode("utf-8", errors="replace")
            return status, txt
    except urllib.error.HTTPError as exc:
        err_txt = exc.read(512).decode("utf-8", errors="replace") if exc.fp else str(exc)
        return int(exc.code), err_txt


def _append_jsonl_locked(path: Path, record: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(record, ensure_ascii=False) + "\n"
    with path.open("a+", encoding="utf-8") as fh:
        fcntl.flock(fh.fileno(), fcntl.LOCK_EX)
        try:
            fh.seek(0, os.SEEK_END)
            fh.write(line)
            fh.flush()
            os.fsync(fh.fileno())
        finally:
            fcntl.flock(fh.fileno(), fcntl.LOCK_UN)


def _read_jsonl_safe(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    out: list[dict[str, Any]] = []
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return []
    for raw in text.splitlines():
        line = raw.strip()
        if not line:
            continue
        try:
            item = json.loads(line)
            if isinstance(item, dict):
                out.append(item)
        except json.JSONDecodeError:
            continue
    return out


def _rewrite_jsonl_atomic(path: Path, records: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lock_path = path.with_name(f".{path.name}.lock")
    with lock_path.open("a+", encoding="utf-8") as lock_fh:
        fcntl.flock(lock_fh.fileno(), fcntl.LOCK_EX)
        try:
            tmp = path.with_name(f".{path.name}.{os.getpid()}.{secrets.token_hex(3)}.tmp")
            payload = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records)
            tmp.write_text(payload, encoding="utf-8")
            tmp.replace(path)
        finally:
            fcntl.flock(lock_fh.fileno(), fcntl.LOCK_UN)


def resolve_ops_dir(explicit: str | Path | None = None) -> Path:
    if explicit is not None:
        return Path(explicit).expanduser()
    override = os.environ.get("TESTFORGE_OPS_DIR", "").strip()
    if override:
        return Path(override).expanduser()
    bucket_root = Path.home() / "bucket"
    if (bucket_root / "ops").is_dir():
        return bucket_root / "ops"
    return Path.home() / ".local" / "share" / "testforge" / "ops"


class FounderInbox:
    """Atomic, lock-safe JSONL directive bridge between the Founder and Swarm Coordinator/VPs."""

    def __init__(self, path: str | Path):
        self.path = Path(path)

    def append(
        self,
        message: str,
        *,
        to: str = "coordinator",
        priority: str = "normal",
        sender: str = "founder",
        tags: list[str] | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        body = str(message or "").strip()
        if not body:
            raise ValueError("Directive message cannot be empty.")
        if len(body) > 4000:
            raise ValueError("Directive message exceeds 4,000 characters.")
        prio = str(priority or "normal").strip().lower()
        if prio not in VALID_INBOX_PRIORITIES:
            raise ValueError(f"Unsupported priority {priority!r}; expected one of {sorted(VALID_INBOX_PRIORITIES)}.")
        target = str(to or "coordinator").strip().lower() or "coordinator"
        clean_tags = [str(t).strip() for t in (tags or []) if str(t).strip()][:12]
        rec = {
            "id": f"fdr-{datetime.now(timezone.utc).strftime('%Y%m%d%H%M%S')}-{secrets.token_hex(3)}",
            "created_at": utc_now_iso(),
            "from": str(sender or "founder").strip() or "founder",
            "to": target,
            "priority": prio,
            "message": body,
            "tags": clean_tags,
            "mentions": extract_mentions(body),
            "status": "pending",
            "ack_by": None,
            "ack_at": None,
            "ack_note": "",
            "metadata": dict(metadata) if isinstance(metadata, dict) else {},
        }
        _append_jsonl_locked(self.path, rec)
        return rec

    def list_messages(
        self,
        *,
        status: str | None = None,
        to: str | None = None,
        limit: int = 100,
    ) -> list[dict[str, Any]]:
        rows = _read_jsonl_safe(self.path)
        if status:
            st = status.strip().lower()
            rows = [r for r in rows if str(r.get("status", "pending")).lower() == st]
        if to:
            target = to.strip().lower()
            rows = [r for r in rows if str(r.get("to", "")).lower() in (target, "all")]
        if limit > 0:
            rows = rows[-limit:]
        return rows

    def acknowledge(
        self,
        msg_id: str,
        *,
        status: str = "acknowledged",
        actor: str = "coordinator",
        note: str = "",
    ) -> dict[str, Any]:
        target_id = str(msg_id or "").strip()
        if not target_id:
            raise ValueError("Missing inbox message id.")
        new_status = str(status or "acknowledged").strip().lower()
        if new_status not in VALID_INBOX_STATUSES:
            raise ValueError(f"Invalid inbox status {status!r}; expected one of {sorted(VALID_INBOX_STATUSES)}.")
        rows = _read_jsonl_safe(self.path)
        updated: dict[str, Any] | None = None
        for row in rows:
            if row.get("id") == target_id:
                row["status"] = new_status
                row["ack_by"] = str(actor or "coordinator").strip()
                row["ack_at"] = utc_now_iso()
                row["ack_note"] = str(note or "").strip()[:500]
                updated = dict(row)
                break
        if updated is None:
            raise KeyError(f"Founder inbox message not found: {target_id}")
        _rewrite_jsonl_atomic(self.path, rows)
        return updated

    def pending_count(self) -> int:
        return sum(1 for r in _read_jsonl_safe(self.path) if str(r.get("status", "pending")).lower() == "pending")


@dataclass
class WebhookConfig:
    slack_url: str = ""
    discord_url: str = ""
    telegram_bot_token: str = ""
    telegram_chat_id: str = ""
    ntfy_url: str = ""
    ntfy_topic: str = ""
    ntfy_token: str = ""
    allow_local: bool = False
    timeout_s: float = 5.0
    dedup_window_s: float = 60.0

    @classmethod
    def from_env(cls, env: dict[str, str] | None = None) -> "WebhookConfig":
        src = env if env is not None else os.environ
        ntfy_url = (src.get("TESTFORGE_NTFY_URL") or "").strip()
        ntfy_topic = (src.get("TESTFORGE_NTFY_TOPIC") or "").strip()
        if not ntfy_url and ntfy_topic:
            ntfy_url = f"https://ntfy.sh/{ntfy_topic.lstrip('/')}"
        return cls(
            slack_url=(src.get("TESTFORGE_WEBHOOK_SLACK_URL") or src.get("SLACK_WEBHOOK_URL") or "").strip(),
            discord_url=(src.get("TESTFORGE_WEBHOOK_DISCORD_URL") or src.get("DISCORD_WEBHOOK_URL") or "").strip(),
            telegram_bot_token=(src.get("TESTFORGE_TELEGRAM_BOT_TOKEN") or src.get("TELEGRAM_BOT_TOKEN") or "").strip(),
            telegram_chat_id=(src.get("TESTFORGE_TELEGRAM_CHAT_ID") or src.get("TELEGRAM_CHAT_ID") or "").strip(),
            ntfy_url=ntfy_url,
            ntfy_topic=ntfy_topic,
            ntfy_token=(src.get("TESTFORGE_NTFY_TOKEN") or "").strip(),
            allow_local=(src.get("TESTFORGE_WEBHOOK_ALLOW_LOCAL") or "").strip().lower() in ("1", "true", "yes"),
        )


def format_slack_payload(title: str, message: str, *, severity: str, agent: str, tags: list[str]) -> dict[str, Any]:
    icon = {"critical": ":rotating_light:", "alert": ":warning:", "done": ":white_check_mark:", "handoff": ":handshake:"}.get(
        severity, ":satellite:"
    )
    tag_str = f"  `{'` `'.join(tags)}`" if tags else ""
    summary = f"{icon} *[{severity.upper()}] {title}* ({agent}){tag_str}\n{message}"
    return {
        "text": summary,
        "blocks": [
            {"type": "header", "text": {"type": "plain_text", "text": f"[{severity.upper()}] {title}"[:150]}},
            {
                "type": "section",
                "text": {"type": "mrkdwn", "text": f"*Agent:* `{agent}`{tag_str}\n{message[:2600]}"},
            },
            {
                "type": "context",
                "elements": [{"type": "mrkdwn", "text": f"TestForge Swarm HQ · {utc_now_iso()}"}],
            },
        ],
    }


def format_discord_payload(title: str, message: str, *, severity: str, agent: str, tags: list[str]) -> dict[str, Any]:
    color_map = {
        "critical": 0xEF4444,
        "alert": 0xF26A41,
        "warning": 0xF59E0B,
        "done": 0x3CD08C,
        "handoff": 0x5AC8FA,
        "info": 0x2A7B5F,
    }
    embed: dict[str, Any] = {
        "title": f"[{severity.upper()}] {title}"[:250],
        "description": message[:3500],
        "color": color_map.get(severity, 0x2A7B5F),
        "timestamp": utc_now_iso(),
        "fields": [{"name": "Agent", "value": f"`{agent}`", "inline": True}],
        "footer": {"text": "TestForge Swarm HQ"},
    }
    if tags:
        embed["fields"].append({"name": "Tags", "value": ", ".join(tags)[:256], "inline": True})
    return {"content": f"**{title}** (`{agent}`)", "embeds": [embed]}


def format_telegram_payload(
    chat_id: str, title: str, message: str, *, severity: str, agent: str, tags: list[str]
) -> dict[str, Any]:
    safe_title = html.escape(title)
    safe_agent = html.escape(agent)
    safe_msg = html.escape(message[:3200])
    tag_line = f"\n<i>Tags: {html.escape(', '.join(tags))}</i>" if tags else ""
    text = f"<b>[{severity.upper()}] {safe_title}</b>\n<code>{safe_agent}</code>{tag_line}\n\n{safe_msg}"
    return {
        "chat_id": chat_id,
        "text": text,
        "parse_mode": "HTML",
        "disable_web_page_preview": True,
    }


def format_ntfy_request(title: str, message: str, *, severity: str, agent: str, tags: list[str]) -> tuple[dict[str, str], bytes]:
    prio = {"critical": "urgent", "alert": "high", "warning": "high", "done": "default", "handoff": "default"}.get(
        severity, "low"
    )
    ntfy_tags = [t.replace(",", "").strip() for t in ([severity, agent] + list(tags)) if t.strip()][:8]
    headers = {
        "Content-Type": "text/plain; charset=utf-8",
        "Title": f"[{severity.upper()}] {title} ({agent})"[:200],
        "Priority": prio,
        "Tags": ",".join(ntfy_tags),
    }
    return headers, message[:3800].encode("utf-8")


class WebhookAlerter:
    """Multi-channel webhook alerter (Slack, Discord, Telegram, ntfy) with secret masking & deduplication."""

    CHANNELS = ("slack", "discord", "telegram", "ntfy")

    def __init__(
        self,
        config: WebhookConfig | None = None,
        *,
        alerts_log_path: str | Path | None = None,
        transport: TransportFn | None = None,
        clock: Callable[[], float] | None = None,
    ):
        self.config = config or WebhookConfig.from_env()
        self.alerts_log_path = Path(alerts_log_path) if alerts_log_path else None
        self._transport = transport or _default_http_transport
        self._clock = clock or time.monotonic
        self._lock = threading.Lock()
        self._dedup_seen: dict[str, float] = {}
        self._channel_state: dict[str, dict[str, Any]] = {
            ch: {"last_status": None, "last_sent_at": None, "last_error": None, "sent_count": 0}
            for ch in self.CHANNELS
        }
        self._recent_alerts: list[dict[str, Any]] = []
        if self.alerts_log_path and self.alerts_log_path.is_file():
            self._recent_alerts = _read_jsonl_safe(self.alerts_log_path)[-100:]

    def channel_status(self) -> list[dict[str, Any]]:
        cfg = self.config
        specs = {
            "slack": (bool(cfg.slack_url), mask_url(cfg.slack_url)),
            "discord": (bool(cfg.discord_url), mask_url(cfg.discord_url)),
            "telegram": (
                bool(cfg.telegram_bot_token and cfg.telegram_chat_id),
                f"telegram:chat={mask_chat_id(cfg.telegram_chat_id)}" if cfg.telegram_bot_token and cfg.telegram_chat_id else "",
            ),
            "ntfy": (bool(cfg.ntfy_url), mask_url(cfg.ntfy_url)),
        }
        out: list[dict[str, Any]] = []
        with self._lock:
            for ch in self.CHANNELS:
                configured, masked = specs[ch]
                st = self._channel_state[ch]
                out.append(
                    {
                        "channel": ch,
                        "configured": configured,
                        "masked_target": masked,
                        "last_status": st["last_status"],
                        "last_sent_at": st["last_sent_at"],
                        "last_error": st["last_error"],
                        "sent_count": st["sent_count"],
                    }
                )
        return out

    def recent_alerts(self, limit: int = 50) -> list[dict[str, Any]]:
        with self._lock:
            return list(self._recent_alerts[-limit:]) if limit > 0 else list(self._recent_alerts)

    def _is_duplicate(self, dedup_key: str) -> bool:
        if not dedup_key or self.config.dedup_window_s <= 0:
            return False
        now = self._clock()
        with self._lock:
            # Prune expired entries
            cutoff = now - self.config.dedup_window_s
            self._dedup_seen = {k: ts for k, ts in self._dedup_seen.items() if ts >= cutoff}
            if dedup_key in self._dedup_seen:
                return True
            self._dedup_seen[dedup_key] = now
            return False

    def _record_receipt(self, receipt: dict[str, Any]) -> None:
        with self._lock:
            self._recent_alerts.append(receipt)
            if len(self._recent_alerts) > 200:
                self._recent_alerts = self._recent_alerts[-200:]
        if self.alerts_log_path is not None:
            try:
                _append_jsonl_locked(self.alerts_log_path, receipt)
            except OSError:
                pass

    def _build_channel_request(
        self,
        channel: str,
        title: str,
        message: str,
        *,
        severity: str,
        agent: str,
        tags: list[str],
    ) -> tuple[str, dict[str, str], bytes, dict[str, Any]]:
        cfg = self.config
        if channel == "slack":
            payload = format_slack_payload(title, message, severity=severity, agent=agent, tags=tags)
            url = validate_webhook_url(cfg.slack_url, allow_local=cfg.allow_local) if cfg.slack_url else ""
            return url, {"Content-Type": "application/json; charset=utf-8"}, json.dumps(payload).encode("utf-8"), payload
        if channel == "discord":
            payload = format_discord_payload(title, message, severity=severity, agent=agent, tags=tags)
            url = validate_webhook_url(cfg.discord_url, allow_local=cfg.allow_local) if cfg.discord_url else ""
            return url, {"Content-Type": "application/json; charset=utf-8"}, json.dumps(payload).encode("utf-8"), payload
        if channel == "telegram":
            payload = format_telegram_payload(
                cfg.telegram_chat_id or "<chat_id>", title, message, severity=severity, agent=agent, tags=tags
            )
            url = (
                validate_webhook_url(
                    f"https://api.telegram.org/bot{cfg.telegram_bot_token}/sendMessage",
                    allow_local=cfg.allow_local,
                )
                if (cfg.telegram_bot_token and cfg.telegram_chat_id)
                else ""
            )
            return url, {"Content-Type": "application/json; charset=utf-8"}, json.dumps(payload).encode("utf-8"), payload
        if channel == "ntfy":
            headers, body = format_ntfy_request(title, message, severity=severity, agent=agent, tags=tags)
            if cfg.ntfy_token:
                headers["Authorization"] = f"Bearer {cfg.ntfy_token}"
            url = validate_webhook_url(cfg.ntfy_url, allow_local=cfg.allow_local) if cfg.ntfy_url else ""
            preview = {"headers": {k: v for k, v in headers.items() if k.lower() != "authorization"}, "body": message[:400]}
            return url, headers, body, preview
        raise ValueError(f"Unknown webhook channel: {channel!r}")

    def dispatch(
        self,
        title: str,
        message: str,
        *,
        severity: str = "info",
        agent: str = "coordinator",
        tags: list[str] | None = None,
        channels: list[str] | None = None,
        dry_run: bool = False,
        dedup_key: str | None = None,
    ) -> dict[str, Any]:
        sev = str(severity or "info").strip().lower()
        if sev not in VALID_ALERT_SEVERITIES:
            sev = "info"
        clean_tags = [str(t).strip() for t in (tags or []) if str(t).strip()][:8]
        target_channels = [c.strip().lower() for c in (channels or self.CHANNELS) if c.strip()]
        invalid = [c for c in target_channels if c not in self.CHANNELS]
        if invalid:
            raise ValueError(f"Unsupported webhook channels: {invalid}")

        key = dedup_key if dedup_key is not None else hashlib.sha256(f"{sev}:{agent}:{title}:{message[:160]}".encode()).hexdigest()[:16]
        if not dry_run and self._is_duplicate(key):
            return {
                "alert_id": f"alrt-{secrets.token_hex(4)}",
                "timestamp": utc_now_iso(),
                "deduplicated": True,
                "dry_run": False,
                "severity": sev,
                "title": title,
                "agent": agent,
                "deliveries": [],
            }

        alert_id = f"alrt-{secrets.token_hex(4)}"
        ts = utc_now_iso()
        deliveries: list[dict[str, Any]] = []
        for ch in target_channels:
            try:
                url, headers, body, preview = self._build_channel_request(
                    ch, title, message, severity=sev, agent=agent, tags=clean_tags
                )
            except ValueError as exc:
                deliveries.append(
                    {
                        "channel": ch,
                        "configured": True,
                        "ok": False,
                        "dry_run": dry_run,
                        "status_code": None,
                        "error": str(exc),
                    }
                )
                continue

            if not url:
                if dry_run:
                    deliveries.append(
                        {
                            "channel": ch,
                            "configured": False,
                            "ok": True,
                            "dry_run": True,
                            "status_code": None,
                            "preview": preview,
                            "error": None,
                        }
                    )
                continue

            if dry_run:
                deliveries.append(
                    {
                        "channel": ch,
                        "configured": True,
                        "ok": True,
                        "dry_run": True,
                        "status_code": None,
                        "preview": preview,
                        "error": None,
                    }
                )
                continue

            ok = False
            status_code: int | None = None
            err_msg: str | None = None
            try:
                status_code, resp_txt = self._transport(url, headers, body, self.config.timeout_s)
                ok = 200 <= status_code < 300
                if not ok:
                    err_msg = f"HTTP {status_code}: {resp_txt[:160]}"
            except Exception as exc:
                err_msg = str(exc)[:200]

            with self._lock:
                st = self._channel_state[ch]
                st["last_status"] = status_code
                st["last_sent_at"] = ts
                st["last_error"] = err_msg
                if ok:
                    st["sent_count"] += 1

            deliveries.append(
                {
                    "channel": ch,
                    "configured": True,
                    "ok": ok,
                    "dry_run": False,
                    "status_code": status_code,
                    "error": err_msg,
                }
            )

        receipt = {
            "alert_id": alert_id,
            "timestamp": ts,
            "deduplicated": False,
            "dry_run": dry_run,
            "severity": sev,
            "title": title[:180],
            "message": message[:320],
            "agent": agent,
            "tags": clean_tags,
            "deliveries": deliveries,
        }
        self._record_receipt(receipt)
        return receipt


class SwarmHQService:
    """Unified Swarm HQ state, Ops Board reader, Founder Inbox bridge, and Webhook Alerter."""

    def __init__(
        self,
        box_data_dir: str | Path,
        *,
        ops_dir: str | Path | None = None,
        board_path: str | Path | None = None,
        inbox_path: str | Path | None = None,
        alerts_log_path: str | Path | None = None,
        webhook_config: WebhookConfig | None = None,
        transport: TransportFn | None = None,
    ):
        self.box_data_dir = Path(box_data_dir)
        self.ops_dir = resolve_ops_dir(ops_dir)

        env_board = os.environ.get("TESTFORGE_SWARM_BOARD_PATH", "").strip()
        if board_path is not None:
            self.board_path = Path(board_path)
        elif env_board:
            self.board_path = Path(env_board).expanduser()
        else:
            self.board_path = self.box_data_dir / "swarm_board.jsonl"

        env_inbox = os.environ.get("TESTFORGE_FOUNDER_INBOX", "").strip()
        if inbox_path is not None:
            resolved_inbox = Path(inbox_path)
        elif env_inbox:
            resolved_inbox = Path(env_inbox).expanduser()
        elif self.ops_dir.is_dir() and os.access(self.ops_dir, os.W_OK):
            resolved_inbox = self.ops_dir / "founder_inbox.jsonl"
        else:
            resolved_inbox = self.box_data_dir / "founder_inbox.jsonl"

        self.inbox = FounderInbox(resolved_inbox)
        self.alerter = WebhookAlerter(
            webhook_config or WebhookConfig.from_env(),
            alerts_log_path=alerts_log_path or (self.box_data_dir / "swarm_alerts.jsonl"),
            transport=transport,
        )
        self._lock = threading.Lock()

    def _read_ops_claims(self) -> list[dict[str, Any]]:
        claims_dir = self.ops_dir / "claims"
        if not claims_dir.is_dir():
            return []
        claims: list[dict[str, Any]] = []
        for path in sorted(claims_dir.glob("*.json")):
            if path.name.startswith(".") or _is_forbidden_node(path.stem):
                continue
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
                if not isinstance(data, dict):
                    continue
                if _is_forbidden_node(data.get("node", "")):
                    continue
                claims.append(data)
            except Exception:
                continue
        return claims

    def _read_ops_messages(self, limit: int = 50) -> list[dict[str, Any]]:
        msg_dir = self.ops_dir / "messages"
        if not msg_dir.is_dir():
            return []
        items: list[dict[str, Any]] = []
        for path in sorted(msg_dir.glob("*.json")):
            if path.name.startswith("."):
                continue
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
                if isinstance(data, dict):
                    items.append(data)
            except Exception:
                continue
        return items[-limit:] if limit > 0 else items

    def record_event(
        self,
        agent: str,
        text: str,
        *,
        seq: int | None = None,
        timestamp: str | None = None,
        state: str | None = None,
        model: str | None = None,
        focus: str | None = None,
        severity: str | None = None,
        tags: list[str] | None = None,
        notify_webhooks: bool = True,
    ) -> dict[str, Any]:
        who = str(agent or "").strip().lower()
        body = str(text or "").strip()
        if not who:
            raise ValueError("Event agent cannot be empty.")
        if not body:
            raise ValueError("Event text cannot be empty.")

        with self._lock:
            existing = _read_jsonl_safe(self.board_path)
            max_seq = max((int(r.get("seq", 0)) for r in existing if isinstance(r.get("seq"), int)), default=0)
            assigned_seq = int(seq) if isinstance(seq, int) and seq > 0 else (max_seq + 1)
            sev, is_done = classify_message_severity(body, explicit=severity)
            mentions = extract_mentions(body)
            event = {
                "seq": assigned_seq,
                "agent": who,
                "text": body,
                "timestamp": timestamp or utc_now_iso(),
                "state": str(state or ("waiting" if is_done else "working")).strip().lower(),
                "model": str(model or "").strip(),
                "focus": str(focus or "").strip()[:200],
                "severity": sev,
                "is_done": is_done,
                "mentions": mentions,
                "tags": [str(t).strip() for t in (tags or []) if str(t).strip()][:8],
                "source": "swarm",
            }
            _append_jsonl_locked(self.board_path, event)

        alert_receipt = None
        if notify_webhooks and sev in ("alert", "critical", "done"):
            alert_receipt = self.alerter.dispatch(
                title=f"Swarm {sev.upper()} from @{who}",
                message=body[:600],
                severity=sev,
                agent=who,
                tags=event["tags"] or [sev],
                dedup_key=f"swarm-event-{assigned_seq}-{who}-{sev}",
            )
        return {"event": event, "alert": alert_receipt}

    def _collect_messages(self, *, since: int = 0, agent: str | None = None, limit: int = 100) -> list[dict[str, Any]]:
        swarm_rows = _read_jsonl_safe(self.board_path)
        normalized: list[dict[str, Any]] = []
        max_swarm_seq = 0

        for idx, row in enumerate(swarm_rows, start=1):
            seq = int(row.get("seq") or idx)
            max_swarm_seq = max(max_swarm_seq, seq)
            text = str(row.get("text") or row.get("msg") or "")
            sev, is_done = classify_message_severity(text, explicit=row.get("severity"))
            normalized.append(
                {
                    "seq": seq,
                    "agent": str(row.get("agent") or row.get("from") or "unknown").strip().lower(),
                    "text": text,
                    "timestamp": str(row.get("timestamp") or row.get("time") or ""),
                    "severity": sev,
                    "is_done": bool(row.get("is_done", is_done)),
                    "mentions": row.get("mentions") if isinstance(row.get("mentions"), list) else extract_mentions(text),
                    "tags": row.get("tags") if isinstance(row.get("tags"), list) else [],
                    "state": str(row.get("state") or ""),
                    "model": str(row.get("model") or ""),
                    "focus": str(row.get("focus") or ""),
                    "source": str(row.get("source") or "swarm"),
                }
            )

        # Include Ops Board messages with negative/offset synthetic seq only when swarm_board is empty,
        # or attach them in ops_board so seq numbering stays strictly monotonic for polling clients.
        if not normalized:
            for idx, msg in enumerate(self._read_ops_messages(limit=limit), start=1):
                text = str(msg.get("msg") or "")
                sev, is_done = classify_message_severity(text)
                sender = str(msg.get("from") or "ops-hq").strip().lower()
                recipient = str(msg.get("to") or "all").strip().lower()
                normalized.append(
                    {
                        "seq": idx,
                        "agent": sender,
                        "text": f"@{recipient} {text}" if recipient and recipient != "all" else text,
                        "timestamp": str(msg.get("timestamp") or ""),
                        "severity": sev,
                        "is_done": is_done,
                        "mentions": extract_mentions(text) or ([recipient] if recipient else []),
                        "tags": ["ops-board"],
                        "state": "working",
                        "model": "",
                        "focus": "",
                        "source": "ops_board",
                    }
                )

        if since > 0:
            normalized = [m for m in normalized if int(m.get("seq", 0)) > since]
        if agent:
            filt = agent.strip().lower()
            normalized = [
                m
                for m in normalized
                if m.get("agent") == filt or filt in (m.get("mentions") or [])
            ]
        if limit > 0:
            normalized = normalized[-limit:]
        return normalized

    def _build_roster(
        self,
        all_messages: list[dict[str, Any]],
        claims: list[dict[str, Any]],
        now_ts: float,
    ) -> list[dict[str, Any]]:
        roster_map: dict[str, dict[str, Any]] = {}
        for spec in DEFAULT_ROSTER_CATALOG:
            roster_map[spec["agent"]] = {
                "agent": spec["agent"],
                "role": spec["role"],
                "tier": spec.get("tier", "vp"),
                "monogram": spec["monogram"],
                "accent": spec["accent"],
                "model": "claude-opus-4-6" if spec["agent"] == "coordinator" else "gemini-4-neon-high",
                "state": "idle",
                "focus": "",
                "claimed_nodes": [],
                "last_post_seq": 0,
                "last_post_at": None,
                "last_post_age_s": None,
                "last_summary": "",
                "done_count": 0,
                "post_count": 0,
            }

        # Fold in node claims
        for claim in claims:
            owner = str(claim.get("owner") or "").strip().lower()
            node = str(claim.get("node") or "").strip()
            note = str(claim.get("note") or "").strip()
            if not owner or not node:
                continue
            if owner not in roster_map:
                # Only promote vp-* or coordinator into roster; non-VP owners stay visible in ops_board.claims
                if owner.startswith("vp-") or owner in ("coordinator", "ceo", "ops-hq"):
                    roster_map[owner] = {
                        "agent": owner,
                        "role": owner,
                        "monogram": owner[:2].upper(),
                        "accent": "sky",
                        "model": "",
                        "state": "working",
                        "focus": note[:140],
                        "claimed_nodes": [],
                        "last_post_seq": 0,
                        "last_post_at": claim.get("updated_at"),
                        "last_post_age_s": None,
                        "last_summary": note[:160],
                        "done_count": 0,
                        "post_count": 0,
                    }
                else:
                    continue
            entry = roster_map[owner]
            if node not in entry["claimed_nodes"]:
                entry["claimed_nodes"].append(node)
            if not entry["focus"] and note:
                entry["focus"] = note[:140]
            entry["state"] = "working"

        # Fold in board messages
        for msg in all_messages:
            who = str(msg.get("agent") or "").strip().lower()
            if who in ("ceo", "ops-hq"):
                who = "coordinator"
            if not who:
                continue
            if who not in roster_map:
                roster_map[who] = {
                    "agent": who,
                    "role": who,
                    "monogram": who[:2].upper(),
                    "accent": "emerald",
                    "model": str(msg.get("model") or ""),
                    "state": "working",
                    "focus": "",
                    "claimed_nodes": [],
                    "last_post_seq": 0,
                    "last_post_at": None,
                    "last_post_age_s": None,
                    "last_summary": "",
                    "done_count": 0,
                    "post_count": 0,
                }
            entry = roster_map[who]
            entry["post_count"] += 1
            if msg.get("is_done"):
                entry["done_count"] += 1
            seq = int(msg.get("seq") or 0)
            if seq >= entry["last_post_seq"]:
                entry["last_post_seq"] = seq
                entry["last_post_at"] = msg.get("timestamp") or entry["last_post_at"]
                if msg.get("model"):
                    entry["model"] = str(msg["model"])
                if msg.get("focus"):
                    entry["focus"] = str(msg["focus"])[:140]
                first_line = str(msg.get("text") or "").splitlines()[0].strip() if msg.get("text") else ""
                entry["last_summary"] = first_line[:180]
                if msg.get("state") in ("working", "waiting", "idle", "stopped"):
                    entry["state"] = msg["state"]
                else:
                    entry["state"] = "waiting" if msg.get("is_done") else "working"

        # Compute freshness age
        for entry in roster_map.values():
            ts = parse_iso_timestamp(entry.get("last_post_at"))
            if ts is not None:
                age = max(0, int(round(now_ts - ts)))
                entry["last_post_age_s"] = age
                if entry["state"] == "working" and age > 1800 and not entry["claimed_nodes"]:
                    entry["state"] = "idle"

        return list(roster_map.values())

    def _estimate_vast_burn(self, ops_messages: list[dict[str, Any]], claims: list[dict[str, Any]]) -> dict[str, Any]:
        vast_claims = [c for c in claims if str(c.get("node") or "").lower().startswith("vast_")]
        burn_usd_hr: float | None = None
        for msg in reversed(ops_messages):
            matches = list(_VAST_BURN_RE.finditer(str(msg.get("msg") or "")))
            if matches:
                try:
                    burn_usd_hr = float(matches[-1].group(1))
                    break
                except ValueError:
                    pass
        return {
            "active_vast_claims": len(vast_claims),
            "active_spark_claims": len([c for c in claims if not str(c.get("node") or "").lower().startswith("vast_")]),
            "estimated_burn_usd_hr": burn_usd_hr,
        }

    def snapshot(
        self,
        *,
        since: int = 0,
        agent: str | None = None,
        limit: int = 100,
    ) -> dict[str, Any]:
        now_ts = time.time()
        claims = self._read_ops_claims()
        ops_messages = self._read_ops_messages(limit=30)
        all_messages = self._collect_messages(since=0, agent=None, limit=250)
        filtered_messages = self._collect_messages(since=since, agent=agent, limit=limit)
        roster = self._build_roster(all_messages, claims, now_ts)
        inbox_rows = self.inbox.list_messages(limit=50)
        pending_inbox = sum(1 for r in inbox_rows if str(r.get("status", "pending")).lower() == "pending")
        head_seq = max((int(m.get("seq", 0)) for m in all_messages), default=0)
        spend = self._estimate_vast_burn(ops_messages, claims)

        return {
            "updated_at": utc_now_iso(),
            "head_seq": head_seq,
            "roster": roster,
            "messages": filtered_messages,
            "alerts": self.alerter.recent_alerts(limit=40),
            "webhooks": self.alerter.channel_status(),
            "inbox": inbox_rows,
            "ops_board": {
                "ops_dir": str(self.ops_dir),
                "claims": claims,
                "messages": ops_messages[-20:],
            },
            "summary": {
                "roster_total": len(roster),
                "working_count": sum(1 for r in roster if r["state"] == "working"),
                "waiting_count": sum(1 for r in roster if r["state"] == "waiting"),
                "pending_inbox_count": pending_inbox,
                "configured_webhooks": sum(1 for w in self.alerter.channel_status() if w["configured"]),
                "active_claims_count": len(claims),
                **spend,
            },
        }
