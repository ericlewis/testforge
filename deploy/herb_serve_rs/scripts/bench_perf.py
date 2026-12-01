#!/usr/bin/env python3
"""Zero-dependency latency, throughput, Server-Timing, and orders=1/2 benchmark harness for herb-serve.

Supports:
  1. Live endpoint mode (--url https://herb.ericlewis.ai/v1/systemone)
  2. Local binary mode (--binary /path/to/herb-serve --model-dir ...)
  3. Receipt comparison mode (--compare baseline.json candidate.json)

Uses Python 3.11+ standard library only.
"""

from __future__ import annotations

import argparse
import base64
import concurrent.futures
import dataclasses
import datetime
import http.client
import json
import math
import os
import re
import socket
import ssl
import struct
import subprocess
import sys
import threading
import time
import urllib.parse
import zlib
from pathlib import Path
from typing import Any, Callable, Sequence

DEFAULT_URL = "https://herb.ericlewis.ai/v1/systemone"
DEFAULT_MODEL = "herb-150m"
PARSE_SPIKE_THRESHOLD_MS = 20.0
SERVER_TIMING_COMPONENTS = (
    "parse",
    "decode",
    "media_pre",
    "media_enc",
    "queue",
    "coalesce",
    "queue_coalesce",
    "gpu_infer",
    "infer",
    "total",
)
ALL_SUITES = ("short", "multi_q", "long_ctx", "orders_ab", "burst")
EXTRA_SUITES = ("skewed", "cuda_bf16")
VALID_SUITES = ALL_SUITES + EXTRA_SUITES
SCHEMA_VERSION = "1.0"

_ST_TOKEN_RE = re.compile(r"^\s*([A-Za-z0-9_.\-]+)")
_ST_DUR_RE = re.compile(r";\s*dur\s*=\s*([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)", re.IGNORECASE)


# ---------------------------------------------------------------------------
# Math & parsing helpers
# ---------------------------------------------------------------------------


def percentile(values: Sequence[float], pct: float) -> float | None:
    """Compute linear-interpolated percentile (0..100) for a sequence of floats."""
    if not values:
        return None
    ordered = sorted(float(v) for v in values)
    n = len(ordered)
    if n == 1:
        return ordered[0]
    p = max(0.0, min(100.0, float(pct)))
    rank = (p / 100.0) * (n - 1)
    lo = math.floor(rank)
    hi = math.ceil(rank)
    if lo == hi:
        return ordered[lo]
    return ordered[lo] + (ordered[hi] - ordered[lo]) * (rank - lo)


def summarize_ms(values: Sequence[float], include_p99: bool = True) -> dict[str, float] | None:
    """Summarize millisecond samples into p50/p95/(p99)/min/max/mean."""
    if not values:
        return None
    out: dict[str, float] = {
        "p50": round(percentile(values, 50.0) or 0.0, 3),
        "p95": round(percentile(values, 95.0) or 0.0, 3),
    }
    if include_p99:
        out["p99"] = round(percentile(values, 99.0) or 0.0, 3)
    out["min"] = round(min(values), 3)
    out["max"] = round(max(values), 3)
    out["mean"] = round(sum(values) / len(values), 3)
    return out


def parse_server_timing(header_value: str | Sequence[str] | None) -> dict[str, float]:
    """Parse W3C Server-Timing header(s) into {metric_name: dur_ms}.

    Handles comma-separated metrics, optional ;desc="..." parameters (including
    commas inside quoted descriptions), and repeated Server-Timing headers.
    """
    if not header_value:
        return {}
    raw_list = [header_value] if isinstance(header_value, str) else list(header_value)
    result: dict[str, float] = {}
    for raw in raw_list:
        if not raw:
            continue
        for entry in _split_server_timing_entries(raw):
            m_name = _ST_TOKEN_RE.match(entry)
            if not m_name:
                continue
            name = m_name.group(1).strip().lower()
            m_dur = _ST_DUR_RE.search(entry)
            if not m_dur:
                continue
            try:
                dur = float(m_dur.group(1))
            except ValueError:
                continue
            if math.isfinite(dur):
                result[name] = dur
    return result


def _split_server_timing_entries(raw: str) -> list[str]:
    """Split a Server-Timing header on commas outside double quotes."""
    parts: list[str] = []
    buf: list[str] = []
    in_quotes = False
    escaped = False
    for ch in raw:
        if escaped:
            buf.append(ch)
            escaped = False
            continue
        if ch == "\\" and in_quotes:
            buf.append(ch)
            escaped = True
            continue
        if ch == '"':
            in_quotes = not in_quotes
            buf.append(ch)
            continue
        if ch == "," and not in_quotes:
            part = "".join(buf).strip()
            if part:
                parts.append(part)
            buf = []
            continue
        buf.append(ch)
    tail = "".join(buf).strip()
    if tail:
        parts.append(tail)
    return parts


def parse_float_header(value: str | None) -> float | None:
    """Parse a numeric HTTP header value (e.g. X-Herb-Upstream-Ms) into a finite float."""
    if value is None:
        return None
    try:
        val = float(value.strip())
    except ValueError:
        return None
    return val if math.isfinite(val) else None


# ---------------------------------------------------------------------------
# Workload definitions & deterministic text generator
# ---------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class WorkloadCase:
    suite: str
    name: str
    payload: dict[str, Any]
    headers: dict[str, str] = dataclasses.field(default_factory=dict)
    concurrency_override: int | None = None
    approx_tokens: int = 0
    tags: dict[str, Any] = dataclasses.field(default_factory=dict)


def _make_filler_text(target_tokens: int, seed_topic: str) -> str:
    """Deterministically build realistic prose of approximately `target_tokens` tokens.

    Uses ~1.3 tokens per word as a stable approximation for BPE/WordPiece tokenizers.
    """
    target_words = max(10, int(round(target_tokens / 1.3)))
    sentences = [
        f"Customer ticket summary regarding {seed_topic}: the account administrator reviewed the monthly invoice and verified seat counts across active engineering teams.",
        "Telemetry logs from the east cluster indicate steady p50 latency under normal load, while periodic batch imports briefly elevate queue depth.",
        "Support notes confirm that automated webhook retries succeeded on the second attempt after a transient gateway timeout during regional failover.",
        "Billing reconciliation showed prorated credits applied for two decommissioned workspaces, leaving the net balance aligned with the annual enterprise agreement.",
        "Product specialists recommended enabling structured audit exports and configuring alerting thresholds before the upcoming quarterly traffic spike.",
        "Engineering documented the rollout checklist, verifying schema compatibility, rollback procedures, and cache invalidation rules across staging environments.",
    ]
    words: list[str] = []
    idx = 0
    while len(words) < target_words:
        sent = sentences[idx % len(sentences)]
        words.extend(sent.split())
        idx += 1
    return " ".join(words[:target_words])


def _build_mixed_questions(count: int) -> dict[str, dict[str, Any]]:
    """Build `count` valid /v1/systemone questions mixing noul, choice, and score."""
    templates: list[tuple[str, dict[str, Any]]] = [
        (
            "is_billing",
            {
                "type": "noul",
                "instructions": "Does the text mention billing, invoices, or prorated credits?",
                "criteria": {"true": None, "false": "No billing or invoice topic is present."},
            },
        ),
        (
            "primary_topic",
            {
                "type": "choice",
                "instructions": "Select the primary operational domain discussed.",
                "criteria": {
                    "billing": "Invoices, credits, or account charges",
                    "reliability": "Latency, failover, or gateway timeouts",
                    "onboarding": "New user setup or training",
                    "security": "Authentication or access control",
                },
            },
        ),
        (
            "urgency",
            {
                "type": "score",
                "instructions": "Rate the operational urgency of this report.",
                "criteria": ["routine informational update", "moderate follow-up needed", "critical incident"],
            },
        ),
        (
            "needs_escalation",
            {
                "type": "noul",
                "instructions": "Does this report require immediate engineering escalation?",
                "criteria": {"true": "Active outage or data loss", "false": None},
            },
        ),
        (
            "sentiment",
            {
                "type": "choice",
                "instructions": "Classify the overall tone of the customer communication.",
                "criteria": {
                    "neutral": "Factual and procedural",
                    "positive": "Appreciative or satisfied",
                    "frustrated": "Dissatisfied or impatient",
                },
            },
        ),
        (
            "clarity",
            {
                "type": "score",
                "instructions": "Rate how actionable the technical details are.",
                "criteria": ["vague", "partially actionable", "clear and actionable"],
            },
        ),
        (
            "mentions_webhooks",
            {
                "type": "noul",
                "instructions": "Are webhook retries or delivery callbacks referenced?",
                "criteria": {"true": None, "false": "No mention of webhooks"},
            },
        ),
        (
            "owner_team",
            {
                "type": "choice",
                "instructions": "Which internal team should own the next action?",
                "criteria": {
                    "finance": "Billing and invoicing",
                    "sre": "Infrastructure and latency",
                    "support": "Customer communication",
                    "product": "Roadmap and feature requests",
                },
            },
        ),
        (
            "risk_level",
            {
                "type": "score",
                "instructions": "Rate the customer churn or SLA risk.",
                "criteria": ["low risk", "medium risk", "high risk"],
            },
        ),
        (
            "has_rollback_plan",
            {
                "type": "noul",
                "instructions": "Does the text mention rollback procedures or staging verification?",
                "criteria": {"true": None, "false": "No rollback plan discussed"},
            },
        ),
    ]
    out: dict[str, dict[str, Any]] = {}
    for i in range(count):
        base_name, spec = templates[i % len(templates)]
        qid = base_name if i < len(templates) else f"{base_name}_{i + 1}"
        out[qid] = spec
    return out


def _make_minimal_png_b64(width: int = 64, height: int = 64) -> str:
    """Deterministically build a valid RGB PNG image encoded as base64 using stdlib only."""
    def _chunk(tag: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    row = b"\x00" + (b"\x20\x60\xc0" * width)
    idat = zlib.compress(row * height, level=6)
    png_bytes = b"\x89PNG\r\n\x1a\n" + _chunk(b"IHDR", ihdr) + _chunk(b"IDAT", idat) + _chunk(b"IEND", b"")
    return base64.b64encode(png_bytes).decode("ascii")


def _build_skewed_options_case(model: str, suite: str = "skewed") -> WorkloadCase:
    """Build a choice case with 1 ~200-token option alongside 3 ~3-token options."""
    long_opt = _make_filler_text(200, "extended enterprise SLA and multi-region failover terms")
    return WorkloadCase(
        suite=suite,
        name="skewed_options_200_3",
        approx_tokens=280,
        tags={"option_tokens": [200, 3, 3, 3]},
        payload={
            "model": model,
            "state": (
                "Customer asks whether their enterprise agreement covers automatic multi-region "
                "failover credits after a 45-minute regional outage."
            ),
            "questions": {
                "policy_match": {
                    "type": "choice",
                    "instructions": "Select the best matching policy resolution.",
                    "criteria": {
                        "full_enterprise_sla": long_opt,
                        "approve_now": "Approve credit now.",
                        "deny_claim": "Deny claim now.",
                        "escalate_sre": "Escalate to SRE.",
                    },
                }
            },
        },
    )


def _build_short_1q_case(model: str, suite: str = "short") -> WorkloadCase:
    return WorkloadCase(
        suite=suite,
        name="short_1q_noul",
        approx_tokens=40,
        payload={
            "model": model,
            "state": "Hi team, I was double-charged $49 on my October invoice and need a refund to my card.",
            "questions": {
                "is_billing": {
                    "type": "noul",
                    "instructions": "Is the customer asking about a billing or refund issue?",
                    "criteria": {"true": None, "false": "Not about billing"},
                }
            },
        },
    )


def build_suite_cases(
    suites: Sequence[str],
    model: str,
    burst_concurrencies: Sequence[int] = (4, 8, 16),
) -> list[WorkloadCase]:
    """Construct WorkloadCase objects for the requested suite names."""
    cases: list[WorkloadCase] = []
    expanded: list[str] = []
    for s in suites:
        if s == "all":
            for item in ALL_SUITES:
                if item not in expanded:
                    expanded.append(item)
        elif s in VALID_SUITES:
            if s not in expanded:
                expanded.append(s)
        else:
            raise ValueError(f"Unknown suite {s!r}. Valid suites: {', '.join(('all',) + VALID_SUITES)}")

    if "short" in expanded:
        cases.append(_build_short_1q_case(model, suite="short"))
        cases.append(
            WorkloadCase(
                suite="short",
                name="short_3q_mixed",
                approx_tokens=85,
                payload={
                    "model": model,
                    "state": (
                        "Our checkout API started returning 502 errors ten minutes ago and two enterprise "
                        "customers were billed twice during retry. Please investigate immediately."
                    ),
                    "questions": {
                        "billing": {
                            "type": "noul",
                            "instructions": "Does this involve duplicate charges or billing?",
                            "criteria": {"true": None, "false": "No billing impact"},
                        },
                        "tone": {
                            "type": "choice",
                            "instructions": "Classify the tone of the message.",
                            "criteria": {
                                "urgent": "Demands immediate attention for an active outage",
                                "calm": "Routine informational note",
                                "angry": "Hostile or abusive language",
                            },
                        },
                        "urgency": {
                            "type": "score",
                            "instructions": "Score the operational urgency.",
                            "criteria": ["low priority", "medium priority", "critical outage"],
                        },
                    },
                },
            )
        )

    if "multi_q" in expanded:
        cases.append(
            WorkloadCase(
                suite="multi_q",
                name="multi_q_10q_short",
                approx_tokens=400,
                payload={
                    "model": model,
                    "state": _make_filler_text(280, "Q4 billing and webhook reliability"),
                    "questions": _build_mixed_questions(10),
                },
            )
        )
        cases.append(
            WorkloadCase(
                suite="multi_q",
                name="multi_q_10q_med",
                approx_tokens=3000,
                headers={"TypeSafe-Danger-Zone-Long-Context": "true"},
                payload={
                    "model": model,
                    "state": _make_filler_text(2850, "enterprise cluster failover and invoice audit"),
                    "questions": _build_mixed_questions(10),
                },
            )
        )

    if "long_ctx" in expanded:
        cases.append(
            WorkloadCase(
                suite="long_ctx",
                name="long_ctx_1q_1500",
                approx_tokens=1500,
                headers={"TypeSafe-Danger-Zone-Long-Context": "true"},
                payload={
                    "model": model,
                    "state": _make_filler_text(1460, "regional latency telemetry and billing credits"),
                    "questions": {
                        "has_failover": {
                            "type": "noul",
                            "instructions": "Does the report mention regional failover or gateway timeouts?",
                            "criteria": {"true": None, "false": "No failover or timeout mentioned"},
                        }
                    },
                },
            )
        )
        cases.append(
            WorkloadCase(
                suite="long_ctx",
                name="long_ctx_1q_4000",
                approx_tokens=4000,
                headers={"TypeSafe-Danger-Zone-Long-Context": "true"},
                payload={
                    "model": model,
                    "state": _make_filler_text(3960, "quarterly capacity planning and staging rollback"),
                    "questions": {
                        "has_rollback": {
                            "type": "noul",
                            "instructions": "Does the document describe rollback procedures or cache invalidation?",
                            "criteria": {"true": None, "false": "No rollback procedures described"},
                        }
                    },
                },
            )
        )

    if "orders_ab" in expanded:
        high_margin_state = (
            "URGENT: Please refund the duplicate $299.00 credit card charge on invoice #INV-88412 "
            "immediately. My accounting department confirmed the same subscription was billed twice."
        )
        high_margin_q = {
            "route": {
                "type": "choice",
                "instructions": "Route this customer ticket to the single best department.",
                "criteria": {
                    "billing_refund": "Duplicate charges, invoices, refunds, or payment disputes",
                    "hardware_shipping": "Physical package delivery, tracking numbers, or warehouse stock",
                    "mobile_crash": "iOS or Android application crashes on startup",
                    "careers_hr": "Job applications, recruiting, or employee benefits",
                },
            }
        }
        low_margin_state = (
            "We noticed the new analytics export took a bit longer than expected and our finance lead "
            "asked whether the extra API calls count toward our monthly overage tier or if we should "
            "wait for the v2 batch endpoint before changing our plan."
        )
        low_margin_q = {
            "route": {
                "type": "choice",
                "instructions": "Route this inquiry to the single most appropriate team.",
                "criteria": {
                    "billing_usage": "Questions about plan tiers, overages, and usage metering",
                    "product_roadmap": "Questions about upcoming v2 features and release timelines",
                    "api_performance": "Questions about export latency and endpoint throughput",
                    "account_advisory": "General guidance on plan changes and customer best practices",
                },
            }
        }
        for margin_kind, state_text, q_map in (
            ("high_margin", high_margin_state, high_margin_q),
            ("low_margin", low_margin_state, low_margin_q),
        ):
            for orders_val in (1, 2):
                cases.append(
                    WorkloadCase(
                        suite="orders_ab",
                        name=f"orders_ab_{margin_kind}_o{orders_val}",
                        approx_tokens=90,
                        tags={"margin_kind": margin_kind, "orders": orders_val},
                        payload={
                            "model": model,
                            "state": state_text,
                            "questions": q_map,
                            "orders": orders_val,
                        },
                    )
                )

    if "burst" in expanded:
        burst_payload = {
            "model": model,
            "state": (
                "Customer reports intermittent 504 timeouts on webhook delivery since 14:00 UTC "
                "and asks whether retry queues are backed up."
            ),
            "questions": {
                "is_incident": {
                    "type": "noul",
                    "instructions": "Is the customer reporting an active reliability or timeout issue?",
                    "criteria": {"true": None, "false": "Not a reliability issue"},
                },
                "severity": {
                    "type": "score",
                    "instructions": "Rate the severity of this issue.",
                    "criteria": ["low", "medium", "high"],
                },
            },
        }
        for c in burst_concurrencies:
            cases.append(
                WorkloadCase(
                    suite="burst",
                    name=f"burst_c{c}",
                    approx_tokens=70,
                    concurrency_override=int(c),
                    tags={"concurrency": int(c)},
                    payload=burst_payload,
                )
            )

    if "skewed" in expanded:
        cases.append(_build_skewed_options_case(model, suite="skewed"))

    if "cuda_bf16" in expanded:
        cases.append(_build_short_1q_case(model, suite="cuda_bf16"))
        cases.append(
            WorkloadCase(
                suite="cuda_bf16",
                name="mixed_32pass",
                approx_tokens=320,
                tags={"passes": 32, "batch_kind": "mixed_32pass"},
                payload={
                    "model": model,
                    "state": _make_filler_text(280, "Q4 billing, webhook reliability, and SLA failover"),
                    "questions": _build_mixed_questions(32),
                },
            )
        )
        cases.append(_build_skewed_options_case(model, suite="cuda_bf16"))
        png_b64 = _make_minimal_png_b64(64, 64)
        cases.append(
            WorkloadCase(
                suite="cuda_bf16",
                name="multi_box_2q",
                approx_tokens=160,
                headers={"TypeSafe-Danger-Zone-Images": "true"},
                tags={"box_questions": 2, "multimodal": True},
                payload={
                    "model": model,
                    "state": "Inspect the attached warehouse shelf image `img`.",
                    "assets": {"img": {"type": "image", "format": "png", "data_base64": png_b64}},
                    "questions": {
                        "box_primary": {"type": "box", "instructions": "Locate the blue square in `img`."},
                        "box_secondary": {"type": "box", "instructions": "Locate the center region in `img`."},
                    },
                },
            )
        )

    return cases


# ---------------------------------------------------------------------------
# HTTP client (stdlib http.client with thread-local keep-alive)
# ---------------------------------------------------------------------------


@dataclasses.dataclass
class SampleResult:
    ok: bool
    status: int | None
    e2e_ms: float
    upstream_ms: float | None = None
    server_timing: dict[str, float] = dataclasses.field(default_factory=dict)
    error: str | None = None
    choice_label: str | None = None
    choice_confidence: float | None = None


class ThreadLocalHttpClient:
    """Thread-safe HTTP/HTTPS JSON POST client using stdlib http.client with keep-alive."""

    def __init__(
        self,
        url: str,
        timeout: float = 60.0,
        keep_alive: bool = True,
        default_headers: dict[str, str] | None = None,
    ) -> None:
        parsed = urllib.parse.urlsplit(url)
        if parsed.scheme not in ("http", "https"):
            raise ValueError(f"Unsupported URL scheme: {parsed.scheme!r}")
        if not parsed.hostname:
            raise ValueError(f"Invalid URL (missing hostname): {url!r}")
        self.url = url
        self.scheme = parsed.scheme
        self.host = parsed.hostname
        self.port = parsed.port or (443 if self.scheme == "https" else 80)
        path = parsed.path or "/"
        if parsed.query:
            path = f"{path}?{parsed.query}"
        self.path = path
        self.timeout = timeout
        self.keep_alive = keep_alive
        self.default_headers = dict(default_headers or {})
        self._ssl_ctx = ssl.create_default_context() if self.scheme == "https" else None
        self._local = threading.local()
        self._lock = threading.Lock()
        self._conns: list[http.client.HTTPConnection] = []

    def _new_conn(self) -> http.client.HTTPConnection:
        if self.scheme == "https":
            conn: http.client.HTTPConnection = http.client.HTTPSConnection(
                self.host, self.port, timeout=self.timeout, context=self._ssl_ctx
            )
        else:
            conn = http.client.HTTPConnection(self.host, self.port, timeout=self.timeout)
        with self._lock:
            self._conns.append(conn)
        return conn

    def _get_conn(self) -> http.client.HTTPConnection:
        conn = getattr(self._local, "conn", None)
        if conn is None or not self.keep_alive:
            conn = self._new_conn()
            if self.keep_alive:
                self._local.conn = conn
        return conn

    def _reset_local_conn(self) -> None:
        conn = getattr(self._local, "conn", None)
        if conn is not None:
            try:
                conn.close()
            except Exception:
                pass
            self._local.conn = None

    def close(self) -> None:
        with self._lock:
            conns = list(self._conns)
            self._conns.clear()
        for conn in conns:
            try:
                conn.close()
            except Exception:
                pass

    def post_json(self, body_bytes: bytes, extra_headers: dict[str, str] | None = None) -> SampleResult:
        headers = {
            "Content-Type": "application/json",
            "Accept": "application/json",
            "Connection": "keep-alive" if self.keep_alive else "close",
        }
        headers.update(self.default_headers)
        if extra_headers:
            headers.update(extra_headers)

        t0 = time.perf_counter()
        attempts = 2 if self.keep_alive else 1
        last_err: str | None = None
        for attempt in range(attempts):
            conn = self._get_conn()
            try:
                conn.request("POST", self.path, body=body_bytes, headers=headers)
                resp = conn.getresponse()
                raw_body = resp.read()
                e2e_ms = (time.perf_counter() - t0) * 1000.0
                status = resp.status
                st_headers = resp.headers.get_all("Server-Timing") or []
                server_timing = parse_server_timing(st_headers)
                upstream_ms = parse_float_header(resp.getheader("X-Herb-Upstream-Ms"))
                if not self.keep_alive:
                    try:
                        conn.close()
                    except Exception:
                        pass
                if 200 <= status < 300:
                    choice_label, choice_conf = _extract_first_choice(raw_body)
                    return SampleResult(
                        ok=True,
                        status=status,
                        e2e_ms=e2e_ms,
                        upstream_ms=upstream_ms,
                        server_timing=server_timing,
                        choice_label=choice_label,
                        choice_confidence=choice_conf,
                    )
                snippet = raw_body.decode("utf-8", errors="replace")[:200]
                return SampleResult(
                    ok=False,
                    status=status,
                    e2e_ms=e2e_ms,
                    upstream_ms=upstream_ms,
                    server_timing=server_timing,
                    error=f"HTTP {status}: {snippet}",
                )
            except (http.client.RemoteDisconnected, http.client.BadStatusLine, BrokenPipeError, ConnectionResetError) as exc:
                self._reset_local_conn()
                last_err = f"{type(exc).__name__}: {exc}"
                if attempt + 1 < attempts:
                    t0 = time.perf_counter()
                    continue
            except Exception as exc:
                self._reset_local_conn()
                last_err = f"{type(exc).__name__}: {exc}"
                break

        e2e_ms = (time.perf_counter() - t0) * 1000.0
        return SampleResult(ok=False, status=None, e2e_ms=e2e_ms, error=last_err or "unknown error")


def _extract_first_choice(raw_body: bytes) -> tuple[str | None, float | None]:
    """Best-effort extraction of top choice label + confidence for orders_ab diagnostics."""
    try:
        data = json.loads(raw_body)
    except Exception:
        return None, None
    answers = data.get("answers")
    if not isinstance(answers, dict):
        return None, None
    for ans in answers.values():
        if isinstance(ans, dict) and ans.get("type") == "choice":
            label = ans.get("choice")
            conf = ans.get("confidence")
            return (
                str(label) if label is not None else None,
                float(conf) if isinstance(conf, (int, float)) else None,
            )
    return None, None


# ---------------------------------------------------------------------------
# Local binary lifecycle & GPU VRAM collection
# ---------------------------------------------------------------------------


def pick_ephemeral_port(host: str = "127.0.0.1") -> int:
    """Bind an ephemeral TCP port and return its number."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind((host, 0))
        return int(sock.getsockname()[1])


def collect_gpu_vram(pid: int | None = None) -> dict[str, Any] | None:
    """Collect GPU VRAM stats via nvidia-smi if available, else return None."""
    try:
        proc = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.used,memory.total",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=5.0,
            check=False,
        )
    except (FileNotFoundError, subprocess.SubprocessError, OSError):
        return None
    if proc.returncode != 0 or not proc.stdout.strip():
        return None

    gpus: list[dict[str, Any]] = []
    for line in proc.stdout.strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) >= 3:
            try:
                gpus.append(
                    {
                        "name": parts[0],
                        "memory_used_mib": int(float(parts[1])),
                        "memory_total_mib": int(float(parts[2])),
                    }
                )
            except ValueError:
                continue
    if not gpus:
        return None

    info: dict[str, Any] = {"gpus": gpus}
    if pid is not None:
        try:
            p2 = subprocess.run(
                [
                    "nvidia-smi",
                    "--query-compute-apps=pid,used_memory",
                    "--format=csv,noheader,nounits",
                ],
                capture_output=True,
                text=True,
                timeout=5.0,
                check=False,
            )
            if p2.returncode == 0 and p2.stdout.strip():
                for line in p2.stdout.strip().splitlines():
                    parts = [p.strip() for p in line.split(",")]
                    if len(parts) >= 2 and parts[0].isdigit() and int(parts[0]) == pid:
                        info["process_vram_mib"] = int(float(parts[1]))
                        break
        except (FileNotFoundError, subprocess.SubprocessError, OSError):
            pass
    return info


class LocalHerbServer:
    """Context manager that spawns a local herb-serve binary on an ephemeral port."""

    def __init__(
        self,
        binary: str,
        model_dir: str | None = None,
        host: str = "127.0.0.1",
        port: int | None = None,
        startup_timeout: float = 120.0,
        extra_args: Sequence[str] = (),
        env_overrides: dict[str, str] | None = None,
    ) -> None:
        self.binary = binary
        self.model_dir = model_dir
        self.host = host
        self.port = port or pick_ephemeral_port(host)
        self.startup_timeout = startup_timeout
        self.extra_args = list(extra_args)
        self.env_overrides = dict(env_overrides or {})
        self.proc: subprocess.Popen[str] | None = None
        self.cold_start_ms: float | None = None

    @property
    def base_url(self) -> str:
        return f"http://{self.host}:{self.port}"

    @property
    def systemone_url(self) -> str:
        return f"{self.base_url}/v1/systemone"

    def start(self) -> float:
        cmd = [self.binary, "--host", self.host, "--port", str(self.port)]
        if self.model_dir:
            cmd.extend(["--model-dir", self.model_dir])
        cmd.extend(self.extra_args)

        env = os.environ.copy()
        env.update(self.env_overrides)

        t0 = time.perf_counter()
        self.proc = subprocess.Popen(
            cmd,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            text=True,
            env=env,
        )

        deadline = t0 + self.startup_timeout
        health_url = f"{self.base_url}/health"
        last_err = ""
        while time.perf_counter() < deadline:
            if self.proc.poll() is not None:
                stderr_tail = ""
                if self.proc.stderr is not None:
                    try:
                        stderr_tail = self.proc.stderr.read()[-1000:]
                    except Exception:
                        pass
                raise RuntimeError(
                    f"herb-serve exited early with code {self.proc.returncode}. stderr:\n{stderr_tail}"
                )
            try:
                conn = http.client.HTTPConnection(self.host, self.port, timeout=1.0)
                try:
                    conn.request("GET", "/health")
                    resp = conn.getresponse()
                    resp.read()
                    if resp.status == 200:
                        self.cold_start_ms = round((time.perf_counter() - t0) * 1000.0, 3)
                        return self.cold_start_ms
                    last_err = f"HTTP {resp.status}"
                finally:
                    conn.close()
            except OSError as exc:
                last_err = str(exc)
            time.sleep(0.05)

        self.stop()
        raise TimeoutError(
            f"Timed out waiting {self.startup_timeout}s for {health_url} to return 200 (last error: {last_err})"
        )

    def stop(self) -> None:
        if self.proc is None:
            return
        proc = self.proc
        self.proc = None
        if proc.poll() is None:
            try:
                proc.terminate()
                proc.wait(timeout=5.0)
            except subprocess.TimeoutExpired:
                proc.kill()
                try:
                    proc.wait(timeout=3.0)
                except subprocess.TimeoutExpired:
                    pass
        if proc.stderr is not None:
            try:
                proc.stderr.close()
            except Exception:
                pass

    def __enter__(self) -> LocalHerbServer:
        self.start()
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.stop()


# ---------------------------------------------------------------------------
# Suite runner & aggregation
# ---------------------------------------------------------------------------


def aggregate_samples(
    case: WorkloadCase,
    samples: Sequence[SampleResult],
    wall_elapsed_s: float,
    concurrency: int,
    warmup: int,
) -> dict[str, Any]:
    """Aggregate raw SampleResult list into a structured per-case metrics dict."""
    ok_samples = [s for s in samples if s.ok]
    err_samples = [s for s in samples if not s.ok]

    e2e_values = [s.e2e_ms for s in ok_samples]
    upstream_values = [s.upstream_ms for s in ok_samples if s.upstream_ms is not None]

    st_by_comp: dict[str, list[float]] = {comp: [] for comp in SERVER_TIMING_COMPONENTS}
    qc_vals: list[float] = []
    gpu_infer_vals: list[float] = []
    for s in ok_samples:
        for comp in SERVER_TIMING_COMPONENTS:
            if comp in s.server_timing:
                st_by_comp[comp].append(s.server_timing[comp])
        qc: float | None = None
        if "queue_coalesce" in s.server_timing:
            qc = s.server_timing["queue_coalesce"]
        elif "queue" in s.server_timing or "coalesce" in s.server_timing:
            qc = s.server_timing.get("queue", 0.0) + s.server_timing.get("coalesce", 0.0)
        if qc is not None:
            qc_vals.append(qc)
        if "gpu_infer" in s.server_timing:
            gpu_infer_vals.append(s.server_timing["gpu_infer"])
        elif "infer" in s.server_timing and qc is not None:
            gpu_infer_vals.append(max(0.0, s.server_timing["infer"] - qc))

    server_timing_summary: dict[str, Any] = {}
    for comp, vals in st_by_comp.items():
        if vals:
            server_timing_summary[comp] = {
                "p50": round(percentile(vals, 50.0) or 0.0, 3),
                "p95": round(percentile(vals, 95.0) or 0.0, 3),
                "max": round(max(vals), 3),
            }
    if qc_vals and "queue_coalesce" not in server_timing_summary:
        server_timing_summary["queue_coalesce"] = {
            "p50": round(percentile(qc_vals, 50.0) or 0.0, 3),
            "p95": round(percentile(qc_vals, 95.0) or 0.0, 3),
            "max": round(max(qc_vals), 3),
        }
    if gpu_infer_vals and "gpu_infer" not in server_timing_summary:
        server_timing_summary["gpu_infer"] = {
            "p50": round(percentile(gpu_infer_vals, 50.0) or 0.0, 3),
            "p95": round(percentile(gpu_infer_vals, 95.0) or 0.0, 3),
            "max": round(max(gpu_infer_vals), 3),
        }
    parse_vals = st_by_comp["parse"]
    if parse_vals:
        spike_count = sum(1 for v in parse_vals if v > PARSE_SPIKE_THRESHOLD_MS)
        server_timing_summary["parse_spike_count"] = spike_count
        server_timing_summary["parse_spike_rate"] = round(spike_count / len(parse_vals), 4)
    else:
        server_timing_summary["parse_spike_count"] = 0
        server_timing_summary["parse_spike_rate"] = None

    upstream_summary: dict[str, float] | None = None
    if upstream_values:
        upstream_summary = {
            "p50": round(percentile(upstream_values, 50.0) or 0.0, 3),
            "p95": round(percentile(upstream_values, 95.0) or 0.0, 3),
            "min": round(min(upstream_values), 3),
        }

    qps = round(len(ok_samples) / wall_elapsed_s, 3) if wall_elapsed_s > 0 else 0.0

    choice_labels = [s.choice_label for s in ok_samples if s.choice_label is not None]
    choice_confs = [s.choice_confidence for s in ok_samples if s.choice_confidence is not None]

    out: dict[str, Any] = {
        "suite": case.suite,
        "name": case.name,
        "concurrency": concurrency,
        "requests": len(samples),
        "ok_count": len(ok_samples),
        "error_count": len(err_samples),
        "warmup": warmup,
        "approx_tokens": case.approx_tokens,
        "wall_elapsed_s": round(wall_elapsed_s, 4),
        "qps": qps,
        "e2e_ms": summarize_ms(e2e_values, include_p99=True),
        "x_herb_upstream_ms": upstream_summary,
        "server_timing": server_timing_summary,
        "tags": dict(case.tags),
    }
    if err_samples:
        out["sample_errors"] = [e.error for e in err_samples[:3] if e.error]
    if choice_labels:
        out["choice_label"] = choice_labels[0]
        if choice_confs:
            out["choice_confidence_p50"] = round(percentile(choice_confs, 50.0) or 0.0, 4)
    return out


def run_case(
    client: ThreadLocalHttpClient,
    case: WorkloadCase,
    requests: int,
    warmup: int,
    default_concurrency: int,
) -> dict[str, Any]:
    """Execute warmup + measured requests for a single WorkloadCase."""
    concurrency = max(1, case.concurrency_override or default_concurrency)
    body_bytes = json.dumps(case.payload, separators=(",", ":")).encode("utf-8")
    extra_headers = dict(case.headers)

    # Warmup phase (sequential or light concurrent, discarded from stats)
    if warmup > 0:
        if concurrency == 1:
            for _ in range(warmup):
                client.post_json(body_bytes, extra_headers)
        else:
            with concurrent.futures.ThreadPoolExecutor(max_workers=min(concurrency, warmup)) as pool:
                futs = [pool.submit(client.post_json, body_bytes, extra_headers) for _ in range(warmup)]
                for f in futs:
                    f.result()

    # Measured phase
    t_wall_start = time.perf_counter()
    samples: list[SampleResult] = []
    if concurrency == 1:
        for _ in range(requests):
            samples.append(client.post_json(body_bytes, extra_headers))
    else:
        with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as pool:
            futs = [pool.submit(client.post_json, body_bytes, extra_headers) for _ in range(requests)]
            for f in concurrent.futures.as_completed(futs):
                samples.append(f.result())
    wall_elapsed_s = time.perf_counter() - t_wall_start
    return aggregate_samples(case, samples, wall_elapsed_s, concurrency=concurrency, warmup=warmup)


# ---------------------------------------------------------------------------
# Formatting (Markdown tables & --compare diff)
# ---------------------------------------------------------------------------


def _fmt_num(val: float | None, decimals: int = 2, suffix: str = "") -> str:
    if val is None:
        return "-"
    return f"{val:.{decimals}f}{suffix}"


def _fmt_pct(val: float | None, decimals: int = 1) -> str:
    if val is None:
        return "-"
    return f"{val * 100.0:.{decimals}f}%"


def format_report_markdown(receipt: dict[str, Any]) -> str:
    """Render a crisp GitHub-flavored markdown report from a benchmark receipt."""
    lines: list[str] = []
    meta = receipt.get("meta", {})
    lines.append(f"## Herb Performance Benchmark ({meta.get('mode', 'live')})")
    lines.append("")
    lines.append(f"- **Endpoint:** `{meta.get('url', '-')}`")
    device_str = f" | **Device:** `{meta['device']}`" if meta.get("device") else ""
    dtype_str = f" | **DType:** `{meta['dtype']}`" if meta.get("dtype") else ""
    lines.append(f"- **Model:** `{meta.get('model', '-')}`{device_str}{dtype_str} | **No-Store:** `{meta.get('no_store', False)}`")
    if meta.get("cold_start_ms") is not None:
        lines.append(f"- **Cold Start (`/health` 200):** `{meta['cold_start_ms']:.1f} ms`")
    gpu_vram = meta.get("gpu_vram")
    if isinstance(gpu_vram, dict) and gpu_vram.get("gpus"):
        gpu_strs = [
            f"{g['name']} ({g['memory_used_mib']}/{g['memory_total_mib']} MiB)"
            for g in gpu_vram["gpus"]
        ]
        if gpu_vram.get("process_vram_mib") is not None:
            gpu_strs.append(f"proc={gpu_vram['process_vram_mib']} MiB")
        lines.append(f"- **GPU VRAM:** {', '.join(gpu_strs)}")
    lines.append("")

    results: list[dict[str, Any]] = receipt.get("results", [])
    has_upstream = any(r.get("x_herb_upstream_ms") for r in results)

    # Table 1: End-to-end latency & throughput
    lines.append("### Latency & Throughput")
    lines.append("")
    if has_upstream:
        lines.append(
            "| Suite | Case | C | N | Err | QPS | E2E p50 (ms) | E2E p95 (ms) | E2E p99 (ms) | E2E min/max (ms) | Up p50 (ms) | Up p95 (ms) | Up min (ms) |"
        )
        lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    else:
        lines.append(
            "| Suite | Case | C | N | Err | QPS | E2E p50 (ms) | E2E p95 (ms) | E2E p99 (ms) | E2E min/max (ms) |"
        )
        lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|")

    for r in results:
        e2e = r.get("e2e_ms") or {}
        minmax = (
            f"{e2e['min']:.2f}/{e2e['max']:.2f}"
            if "min" in e2e and "max" in e2e
            else "-"
        )
        row = [
            r["suite"],
            r["name"],
            str(r["concurrency"]),
            str(r["requests"]),
            str(r["error_count"]),
            _fmt_num(r.get("qps"), 2),
            _fmt_num(e2e.get("p50"), 2),
            _fmt_num(e2e.get("p95"), 2),
            _fmt_num(e2e.get("p99"), 2),
            minmax,
        ]
        if has_upstream:
            up = r.get("x_herb_upstream_ms") or {}
            row.extend(
                [
                    _fmt_num(up.get("p50"), 2),
                    _fmt_num(up.get("p95"), 2),
                    _fmt_num(up.get("min"), 2),
                ]
            )
        lines.append("| " + " | ".join(row) + " |")

    # Table 2: Server-Timing breakdown
    has_st = any(
        any(comp in (r.get("server_timing") or {}) for comp in SERVER_TIMING_COMPONENTS)
        for r in results
    )
    if has_st:
        has_qc = any(
            "queue_coalesce" in (r.get("server_timing") or {}) or "gpu_infer" in (r.get("server_timing") or {})
            for r in results
        )
        lines.append("")
        lines.append("### Server-Timing Breakdown (p50 / p95 / max ms)")
        lines.append("")
        if has_qc:
            lines.append(
                "| Case | parse (p50/p95/max) | parse>20ms | decode (p50/p95/max) | media_pre | media_enc | queue+coalesce | gpu_infer | infer (p50/p95/max) | total (p50/p95/max) |"
            )
            lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        else:
            lines.append(
                "| Case | parse (p50/p95/max) | parse>20ms | decode (p50/p95/max) | media_pre | media_enc | infer (p50/p95/max) | total (p50/p95/max) |"
            )
            lines.append("|---|---:|---:|---:|---:|---:|---:|---:|")
        for r in results:
            st = r.get("server_timing") or {}

            def _tri(comp: str) -> str:
                c = st.get(comp)
                if not isinstance(c, dict):
                    return "-"
                return f"{c['p50']:.2f}/{c['p95']:.2f}/{c['max']:.2f}"

            spike = _fmt_pct(st.get("parse_spike_rate"), 1)
            cols = [
                r["name"],
                _tri("parse"),
                spike,
                _tri("decode"),
                _tri("media_pre"),
                _tri("media_enc"),
            ]
            if has_qc:
                cols.extend([_tri("queue_coalesce"), _tri("gpu_infer")])
            cols.extend([_tri("infer"), _tri("total")])
            lines.append("| " + " | ".join(cols) + " |")

    # Table 3: orders_ab crossover summary (when present)
    ab_map = {r["name"]: r for r in results if r.get("suite") == "orders_ab"}
    if ab_map:
        lines.append("")
        lines.append("### Orders A/B (`orders=1` vs `orders=2` Crossover)")
        lines.append("")
        lines.append("| Prompt Margin | o1 p50 (ms) | o2 p50 (ms) | o2/o1 Ratio | o1 Choice (conf) | o2 Choice (conf) |")
        lines.append("|---|---:|---:|---:|---|---|")
        for kind in ("high_margin", "low_margin"):
            r1 = ab_map.get(f"orders_ab_{kind}_o1")
            r2 = ab_map.get(f"orders_ab_{kind}_o2")
            if not r1 or not r2:
                continue
            p1 = (r1.get("e2e_ms") or {}).get("p50")
            p2 = (r2.get("e2e_ms") or {}).get("p50")
            ratio = (p2 / p1) if (p1 and p2 and p1 > 0) else None
            c1 = (
                f"{r1.get('choice_label', '-')} ({_fmt_num(r1.get('choice_confidence_p50'), 3)})"
                if r1.get("choice_label")
                else "-"
            )
            c2 = (
                f"{r2.get('choice_label', '-')} ({_fmt_num(r2.get('choice_confidence_p50'), 3)})"
                if r2.get("choice_label")
                else "-"
            )
            lines.append(
                f"| {kind} | {_fmt_num(p1, 2)} | {_fmt_num(p2, 2)} | {_fmt_num(ratio, 2, 'x')} | {c1} | {c2} |"
            )

    return "\n".join(lines)


def compare_receipts(baseline: dict[str, Any], candidate: dict[str, Any]) -> dict[str, Any]:
    """Compute structured before/after deltas between two benchmark receipts."""
    base_by_name = {r["name"]: r for r in baseline.get("results", [])}
    cand_by_name = {r["name"]: r for r in candidate.get("results", [])}
    ordered_names: list[str] = []
    for name in list(base_by_name.keys()) + list(cand_by_name.keys()):
        if name not in ordered_names:
            ordered_names.append(name)

    rows: list[dict[str, Any]] = []
    for name in ordered_names:
        b = base_by_name.get(name)
        c = cand_by_name.get(name)
        if not b or not c:
            continue
        b_p50 = (b.get("e2e_ms") or {}).get("p50")
        c_p50 = (c.get("e2e_ms") or {}).get("p50")
        b_p95 = (b.get("e2e_ms") or {}).get("p95")
        c_p95 = (c.get("e2e_ms") or {}).get("p95")
        b_qps = b.get("qps")
        c_qps = c.get("qps")

        def _lat_delta(bv: float | None, cv: float | None) -> dict[str, float | None]:
            if bv is None or cv is None or bv <= 0 or cv <= 0:
                return {"baseline_ms": bv, "candidate_ms": cv, "delta_ms": None, "delta_pct": None, "speedup_x": None}
            delta_ms = cv - bv
            delta_pct = (delta_ms / bv) * 100.0
            speedup_x = bv / cv
            return {
                "baseline_ms": round(bv, 3),
                "candidate_ms": round(cv, 3),
                "delta_ms": round(delta_ms, 3),
                "delta_pct": round(delta_pct, 2),
                "speedup_x": round(speedup_x, 3),
            }

        qps_speedup = round(c_qps / b_qps, 3) if (b_qps and c_qps and b_qps > 0) else None
        rows.append(
            {
                "suite": c.get("suite", b.get("suite", "")),
                "name": name,
                "e2e_p50": _lat_delta(b_p50, c_p50),
                "e2e_p95": _lat_delta(b_p95, c_p95),
                "qps": {
                    "baseline": b_qps,
                    "candidate": c_qps,
                    "speedup_x": qps_speedup,
                },
            }
        )

    return {
        "baseline_meta": baseline.get("meta", {}),
        "candidate_meta": candidate.get("meta", {}),
        "comparisons": rows,
    }


def format_compare_markdown(diff: dict[str, Any]) -> str:
    """Format a before/after delta markdown table from compare_receipts() output."""
    lines: list[str] = []
    b_meta = diff.get("baseline_meta", {})
    c_meta = diff.get("candidate_meta", {})
    lines.append("## Benchmark Comparison (Baseline vs Candidate)")
    lines.append("")
    lines.append(f"- **Baseline:** `{b_meta.get('model', '-')}` @ `{b_meta.get('url', '-')}` ({b_meta.get('timestamp_utc', '-')})")
    lines.append(f"- **Candidate:** `{c_meta.get('model', '-')}` @ `{c_meta.get('url', '-')}` ({c_meta.get('timestamp_utc', '-')})")
    lines.append("")
    lines.append(
        "| Case | Base p50 (ms) | Cand p50 (ms) | delta_ms | delta_pct | speedup_x | Base p95 (ms) | Cand p95 (ms) | p95 speedup_x | QPS (base -> cand) |"
    )
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")

    for row in diff.get("comparisons", []):
        p50 = row["e2e_p50"]
        p95 = row["e2e_p95"]
        qps = row["qps"]
        delta_ms_s = f"{p50['delta_ms']:+.2f}" if p50["delta_ms"] is not None else "-"
        delta_pct_s = f"{p50['delta_pct']:+.1f}%" if p50["delta_pct"] is not None else "-"
        speedup_s = f"{p50['speedup_x']:.2f}x" if p50["speedup_x"] is not None else "-"
        p95_sp_s = f"{p95['speedup_x']:.2f}x" if p95["speedup_x"] is not None else "-"
        qps_s = (
            f"{qps['baseline']:.1f} -> {qps['candidate']:.1f} ({qps['speedup_x']:.2f}x)"
            if qps.get("baseline") is not None and qps.get("candidate") is not None and qps.get("speedup_x") is not None
            else "-"
        )
        lines.append(
            "| "
            + " | ".join(
                [
                    row["name"],
                    _fmt_num(p50["baseline_ms"], 2),
                    _fmt_num(p50["candidate_ms"], 2),
                    delta_ms_s,
                    delta_pct_s,
                    speedup_s,
                    _fmt_num(p95["baseline_ms"], 2),
                    _fmt_num(p95["candidate_ms"], 2),
                    p95_sp_s,
                    qps_s,
                ]
            )
            + " |"
        )
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# CLI entrypoint
# ---------------------------------------------------------------------------


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Zero-dependency latency, throughput, Server-Timing, and orders=1/2 benchmark harness for herb-serve."
    )
    parser.add_argument(
        "--compare",
        nargs=2,
        metavar=("BASELINE_JSON", "CANDIDATE_JSON"),
        help="Compare two benchmark JSON receipts and print a before/after markdown delta table.",
    )
    parser.add_argument("--url", default=DEFAULT_URL, help=f"Target /v1/systemone URL (default: {DEFAULT_URL}).")
    parser.add_argument("--model", default=DEFAULT_MODEL, help=f"Model name (default: {DEFAULT_MODEL}).")
    parser.add_argument(
        "--suite",
        default=None,
        help="Workload suite(s): all|short|multi_q|long_ctx|orders_ab|burst|skewed|cuda_bf16 (comma-separated allowed).",
    )
    parser.add_argument(
        "--cuda-bf16",
        action="store_true",
        help="Production CUDA BF16 trace preset (sets --device cuda --dtype bf16 and defaults --suite to cuda_bf16).",
    )
    parser.add_argument("--device", default=None, help="Forward --device (e.g. cuda, cpu) to local herb-serve.")
    parser.add_argument("--dtype", default=None, help="Forward --dtype (e.g. bf16, fp16, fp32, auto) to local herb-serve.")
    parser.add_argument(
        "--allow-fixture",
        action="store_true",
        help="Allow --cuda-bf16 with small synthetic parity fixtures (off by default).",
    )
    parser.add_argument("--no-store", action="store_true", help="Send Cache-Control: no-store to bypass edge cache.")
    parser.add_argument("--concurrency", type=int, default=1, help="Default client concurrency (default: 1).")
    parser.add_argument("--requests", type=int, default=20, help="Measured requests per case (default: 20).")
    parser.add_argument("--warmup", type=int, default=3, help="Warmup requests per case (default: 3).")
    parser.add_argument("--timeout", type=float, default=60.0, help="Per-request HTTP timeout in seconds (default: 60).")
    parser.add_argument(
        "--burst-concurrencies",
        default="4,8,16",
        help="Comma-separated concurrency levels for burst suite (default: 4,8,16).",
    )
    parser.add_argument("--no-keep-alive", action="store_true", help="Disable HTTP/1.1 connection reuse.")
    parser.add_argument(
        "--api-key",
        default=None,
        help="Optional Bearer API key (falls back to HERB_API_KEY env var; never logged or saved).",
    )
    parser.add_argument("--out", default=None, help="Optional path to write JSON receipt.")

    # Local binary mode
    parser.add_argument("--binary", default=None, help="Path to local herb-serve binary to spawn on an ephemeral port.")
    parser.add_argument("--model-dir", default=None, help="Model directory or HF repo passed to --binary.")
    parser.add_argument("--startup-timeout", type=float, default=120.0, help="Seconds to wait for local /health 200.")
    parser.add_argument("--default-orders", type=int, default=None, help="Forward --default-orders to local herb-serve.")
    parser.add_argument("--orders-margin", type=float, default=None, help="Forward --orders-margin to local herb-serve.")
    parser.add_argument(
        "--server-arg",
        action="append",
        default=[],
        help="Extra raw CLI argument forwarded to local herb-serve (repeatable).",
    )
    return parser.parse_args(argv)


def _validate_production_checkpoint(model_dir: str | None, allow_fixture: bool) -> None:
    """Reject verify_parity.py's tiny 4-layer FP32 test fixture when --cuda-bf16 is active."""
    if allow_fixture or not model_dir:
        return
    cfg_path = Path(model_dir) / "config.json"
    if not cfg_path.is_file():
        return
    try:
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    except Exception:
        return
    n_layers = cfg.get("num_hidden_layers")
    hidden_size = cfg.get("hidden_size")
    if isinstance(n_layers, int) and isinstance(hidden_size, int) and n_layers <= 4 and hidden_size <= 128:
        raise ValueError(
            f"Refusing --cuda-bf16 against synthetic parity fixture ({cfg_path}: "
            f"num_hidden_layers={n_layers}, hidden_size={hidden_size}). "
            "Pass a real CUDA BF16 checkpoint or --allow-fixture to override."
        )


def run_benchmark(args: argparse.Namespace) -> dict[str, Any]:
    """Execute the configured benchmark suites and return the JSON receipt dict."""
    cuda_bf16 = bool(getattr(args, "cuda_bf16", False))
    suite_spec = args.suite if args.suite is not None else ("cuda_bf16" if cuda_bf16 else "short")
    device_arg = args.device if getattr(args, "device", None) is not None else ("cuda" if cuda_bf16 else None)
    dtype_arg = args.dtype if getattr(args, "dtype", None) is not None else ("bf16" if cuda_bf16 else None)
    if cuda_bf16:
        _validate_production_checkpoint(args.model_dir, bool(getattr(args, "allow_fixture", False)))

    suites = [s.strip() for s in suite_spec.split(",") if s.strip()]
    burst_concs = [int(x.strip()) for x in args.burst_concurrencies.split(",") if x.strip()]
    cases = build_suite_cases(suites, model=args.model, burst_concurrencies=burst_concs)

    default_headers: dict[str, str] = {}
    if args.no_store:
        default_headers["Cache-Control"] = "no-store"
    api_key = args.api_key or os.environ.get("HERB_API_KEY")
    if api_key:
        default_headers["Authorization"] = f"Bearer {api_key}"

    server: LocalHerbServer | None = None
    cold_start_ms: float | None = None
    gpu_vram: dict[str, Any] | None = None
    target_url = args.url
    mode = "local_binary" if args.binary else "live"

    try:
        if args.binary:
            extra_args = list(args.server_arg or [])
            if device_arg is not None:
                extra_args.extend(["--device", str(device_arg)])
            if dtype_arg is not None:
                extra_args.extend(["--dtype", str(dtype_arg)])
            if args.default_orders is not None:
                extra_args.extend(["--default-orders", str(args.default_orders)])
            if args.orders_margin is not None:
                extra_args.extend(["--orders-margin", str(args.orders_margin)])
            server = LocalHerbServer(
                binary=args.binary,
                model_dir=args.model_dir,
                startup_timeout=args.startup_timeout,
                extra_args=extra_args,
            )
            cold_start_ms = server.start()
            target_url = server.systemone_url

        client = ThreadLocalHttpClient(
            url=target_url,
            timeout=args.timeout,
            keep_alive=not args.no_keep_alive,
            default_headers=default_headers,
        )
        try:
            results = [
                run_case(
                    client=client,
                    case=case,
                    requests=args.requests,
                    warmup=args.warmup,
                    default_concurrency=args.concurrency,
                )
                for case in cases
            ]
        finally:
            client.close()

        if server is not None:
            pid = server.proc.pid if server.proc is not None else None
            gpu_vram = collect_gpu_vram(pid=pid)
    finally:
        if server is not None:
            server.stop()

    receipt: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "meta": {
            "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
            "mode": mode,
            "url": target_url,
            "model": args.model,
            "suites": suites,
            "cuda_bf16": cuda_bf16,
            "device": device_arg,
            "dtype": dtype_arg,
            "no_store": bool(args.no_store),
            "concurrency": args.concurrency,
            "requests": args.requests,
            "warmup": args.warmup,
            "keep_alive": not args.no_keep_alive,
            "cold_start_ms": cold_start_ms,
            "gpu_vram": gpu_vram,
        },
        "results": results,
    }
    return receipt


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    if args.compare:
        base_path, cand_path = Path(args.compare[0]), Path(args.compare[1])
        baseline = json.loads(base_path.read_text(encoding="utf-8"))
        candidate = json.loads(cand_path.read_text(encoding="utf-8"))
        diff = compare_receipts(baseline, candidate)
        print(format_compare_markdown(diff))
        if args.out:
            out_path = Path(args.out)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(json.dumps(diff, indent=2) + "\n", encoding="utf-8")
        return 0

    receipt = run_benchmark(args)
    print(format_report_markdown(receipt))
    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
