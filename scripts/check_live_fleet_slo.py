#!/usr/bin/env python3
"""Read-only live fleet SLO, CORS/truncation header, and stealth health monitor (`fleet_slo_report_v1`).

Probes:
1. `https://herb.ericlewis.ai` (`herb-150m`, `herb-omni-v3` with `no_store=True` /
   `Cache-Control: no-store`): HTTP 200, `Server-Timing` `infer;dur`, `X-Herb-Truncated`,
   `X-Herb-Max-Seq-Len`, CORS exposed headers, and zero `output_tokens`.
2. `https://drive.ericlewis.ai`: landing + Decision Lab page HTTP 200 & live `/decision-lab/api/evaluate`.
3. `https://linear-agents.ericlewis.ai/health`: strictly `{"ok": true}` (stealth OPSEC check) and
   fail-closed unauthenticated `/hub/health` (`401`/`403`/`503`).

Strictly read-only (zero mutations, zero secrets emitted).
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
import urllib.error
import urllib.request
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

_REPO_ROOT = Path(__file__).resolve().parent.parent
for _p in (str(_REPO_ROOT), str(_REPO_ROOT / "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

try:
    from examples.clients.herb_client import parse_server_timing
except ImportError:  # pragma: no cover - standalone fallback
    _TIMING_FALLBACK_RE = re.compile(r"([a-zA-Z0-9_]+)\s*;\s*dur=([0-9]+(?:\.[0-9]+)?)")

    def parse_server_timing(header_value: str | None) -> dict[str, float]:
        if not header_value:
            return {}
        return {name: float(dur) for name, dur in _TIMING_FALLBACK_RE.findall(header_value)}


DEFAULT_HERB_URL = "https://herb.ericlewis.ai"
DEFAULT_DRIVE_URL = "https://drive.ericlewis.ai"
DEFAULT_LINEAR_AGENTS_URL = "https://linear-agents.ericlewis.ai"
DEFAULT_HERB_MODELS: tuple[str, ...] = ("herb-150m", "herb-omni-v3")

DEFAULT_MODEL_INFER_SLO_MS: dict[str, float] = {
    "herb-150m": 25.0,
    "herb-omni-v3": 35.0,
}

REQUIRED_CORS_EXPOSE_TOKENS: tuple[str, ...] = (
    "x-herb-truncated",
    "x-herb-max-seq-len",
    "server-timing",
)

_FORBIDDEN_STEALTH_KEYS: frozenset[str] = frozenset(
    {
        "allowed_apps",
        "apps_configured",
        "authorized_apps",
        "execution_mode",
        "canary_issues",
        "cron_checks_total",
        "fence_epoch",
        "queue_depth",
    }
)

_FORBIDDEN_STEALTH_PATTERN = re.compile(
    r"\b(?:embedding[-_]?gemma|eg[-_]?2|hermes|herb-linear-agents|testforge-hub|bolt-1|codex-bolt|legacy_mcp|native_canary|native_full)\b",
    re.IGNORECASE,
)

_SECRET_SCRUB_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\bhf_[A-Za-z0-9]{10,}\b"),
    re.compile(r"\blin_api_[A-Za-z0-9]{10,}\b"),
    re.compile(r"\bsk-(?:ant-|proj-)?[A-Za-z0-9_-]{16,}\b"),
    re.compile(r"\bBearer\s+[A-Za-z0-9._~+/=-]{8,}\b", re.IGNORECASE),
    re.compile(r"(?:VAST_API_KEY|HF_TOKEN|HUB_BRIDGE_TOKEN|HIVE_STATUS_TOKEN)\s*=\s*\S+", re.IGNORECASE),
)

_STALE_DRIVE_BRAND_RE = re.compile(r"\b(?:TypeSafe|Jev)\b", re.IGNORECASE)
_HTML_TAG_RE = re.compile(r"<[^>]+>")

HttpFn = Callable[[str, str, dict[str, str], bytes | None, float], tuple[int, dict[str, str], bytes]]


@dataclass(frozen=True)
class ProbeCheck:
    """Single read-only SLO or stealth health check result."""

    name: str
    service: str
    model: str | None
    passed: bool
    status_code: int | None
    wall_ms: float
    infer_dur_ms: float | None = None
    slo_infer_ms: float | None = None
    max_seq_len: int | None = None
    truncated: str | None = None
    cache_status: str | None = None
    cors_expose_ok: bool | None = None
    detail: str = ""
    failures: list[str] = field(default_factory=list)


def utc_now_iso() -> str:
    """Return current UTC timestamp in ISO-8601 seconds format."""
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _scrub(text: str, max_len: int = 240) -> str:
    out = text
    for pat in _SECRET_SCRUB_PATTERNS:
        out = pat.sub("[REDACTED]", out)
    out = " ".join(out.split())
    if len(out) > max_len:
        return out[: max_len - 1].rstrip() + "..."
    return out


def default_http(
    method: str,
    url: str,
    headers: dict[str, str],
    body: bytes | None,
    timeout: float,
) -> tuple[int, dict[str, str], bytes]:
    """Perform a non-redirecting stdlib HTTP call returning `(status, lower_headers, body_bytes)`."""

    class _NoRedirect(urllib.request.HTTPRedirectHandler):
        def redirect_request(self, req: Any, fp: Any, code: int, msg: str, hdrs: Any, newurl: str) -> Any:
            return None

    opener = urllib.request.build_opener(_NoRedirect)
    req_headers = {"User-Agent": "TestForge-Fleet-SLO-Monitor/1.0", **headers}
    req = urllib.request.Request(url, data=body, headers=req_headers, method=method)
    try:
        with opener.open(req, timeout=timeout) as resp:
            hdrs = {k.lower(): v for k, v in resp.headers.items()}
            return int(getattr(resp, "status", 200)), hdrs, resp.read()
    except urllib.error.HTTPError as exc:
        hdrs = {k.lower(): v for k, v in exc.headers.items()} if exc.headers else {}
        data = exc.read() if exc.fp else b""
        return int(exc.code), hdrs, data


def _has_cors_expose_headers(headers: Mapping[str, str]) -> tuple[bool, list[str]]:
    raw = str(headers.get("access-control-expose-headers") or "")
    tokens = {part.strip().lower() for part in raw.split(",") if part.strip()}
    missing = [req for req in REQUIRED_CORS_EXPOSE_TOKENS if req not in tokens]
    return len(missing) == 0, missing


def _timed_http(
    http_fn: HttpFn | None,
    method: str,
    url: str,
    headers: dict[str, str],
    body: bytes | None,
    timeout: float,
) -> tuple[int | None, dict[str, str], bytes, float, str | None]:
    fn = default_http if http_fn is None else http_fn
    t0 = time.perf_counter()
    try:
        code, hdrs, raw = fn(method, url, headers, body, timeout)
        wall_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return code, {k.lower(): v for k, v in hdrs.items()}, raw, wall_ms, None
    except Exception as exc:
        wall_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return None, {}, b"", wall_ms, _scrub(str(exc))


def check_herb_model(
    base_url: str,
    model: str,
    *,
    no_store: bool = True,
    max_infer_ms: float | None = None,
    min_max_seq_len: int = 32768,
    http_fn: HttpFn | None = None,
    timeout: float = 15.0,
) -> list[ProbeCheck]:
    """Check `/health?model=...` and `POST /v1/systemone` (`no_store`) SLOs + truncation/CORS headers."""
    base = base_url.rstrip("/")
    slo_ms = float(max_infer_ms if max_infer_ms is not None else DEFAULT_MODEL_INFER_SLO_MS.get(model, 30.0))
    checks: list[ProbeCheck] = []

    # 1. GET /health?model=<model>
    h_headers: dict[str, str] = {"Accept": "application/json", "X-Herb-Model": model}
    if no_store:
        h_headers["Cache-Control"] = "no-store"
    code, hdrs, raw, wall_ms, err = _timed_http(
        http_fn,
        "GET",
        f"{base}/health?model={model}",
        h_headers,
        None,
        timeout,
    )
    h_failures: list[str] = []
    cors_ok, missing_cors = _has_cors_expose_headers(hdrs)
    if err:
        h_failures.append(f"request_error={err}")
    if code != 200:
        h_failures.append(f"http_status={code}")
    if not cors_ok:
        h_failures.append(f"missing_cors_expose={missing_cors}")
    backend = ""
    if raw:
        try:
            body_json = json.loads(raw.decode("utf-8"))
            if body_json.get("status") != "ok":
                h_failures.append(f"health_status={body_json.get('status')!r}")
            backend = str(body_json.get("backend") or "")
        except Exception as exc:
            h_failures.append(f"invalid_json={exc}")
    else:
        h_failures.append("empty_body")

    checks.append(
        ProbeCheck(
            name=f"herb_health_{model}",
            service="herb-proxy",
            model=model,
            passed=len(h_failures) == 0,
            status_code=code,
            wall_ms=wall_ms,
            cache_status=hdrs.get("x-herb-cache"),
            cors_expose_ok=cors_ok,
            detail=f"backend={backend!r}, upstream={hdrs.get('x-herb-upstream')!r}",
            failures=h_failures,
        )
    )

    # 2. POST /v1/systemone with Cache-Control: no-store
    req_payload = {
        "model": model,
        "state": {
            "ticket": "SSO login returns HTTP 500 for enterprise users after SAML certificate rotation.",
        },
        "questions": {
            "is_outage": {
                "type": "noul",
                "instructions": "Does this ticket describe a login or authentication failure?",
            },
            "team": {
                "type": "choice",
                "instructions": "Which team owns this ticket?",
                "criteria": {
                    "auth": "Authentication, SSO, SAML, or login issues",
                    "billing": "Invoices, refunds, or payments",
                    "infra": "DNS, network, or hardware incidents",
                },
            },
        },
    }
    p_headers: dict[str, str] = {
        "Content-Type": "application/json",
        "Accept": "application/json",
        "X-Herb-Model": model,
    }
    if no_store:
        p_headers["Cache-Control"] = "no-store"

    p_code, p_hdrs, p_raw, p_wall_ms, p_err = _timed_http(
        http_fn,
        "POST",
        f"{base}/v1/systemone",
        p_headers,
        json.dumps(req_payload).encode("utf-8"),
        timeout,
    )
    p_failures: list[str] = []
    if p_err:
        p_failures.append(f"request_error={p_err}")
    if p_code != 200:
        p_failures.append(f"http_status={p_code}")

    timing = parse_server_timing(p_hdrs.get("server-timing"))
    infer_ms = timing.get("infer")
    if infer_ms is None:
        p_failures.append("missing_server_timing_infer")
    elif infer_ms > slo_ms:
        p_failures.append(f"infer_slo_exceeded={infer_ms:.2f}ms>{slo_ms:.2f}ms")

    truncated_hdr = p_hdrs.get("x-herb-truncated")
    if truncated_hdr not in ("false", "true"):
        p_failures.append(f"invalid_x_herb_truncated={truncated_hdr!r}")
    elif truncated_hdr != "false":
        p_failures.append(f"unexpected_truncation={truncated_hdr!r}")

    max_seq_raw = p_hdrs.get("x-herb-max-seq-len")
    max_seq_val: int | None = None
    if max_seq_raw is None or not max_seq_raw.strip().isdigit():
        p_failures.append(f"missing_x_herb_max_seq_len={max_seq_raw!r}")
    else:
        max_seq_val = int(max_seq_raw.strip())
        if max_seq_val < min_max_seq_len:
            p_failures.append(f"max_seq_len_below_floor={max_seq_val}<{min_max_seq_len}")

    p_cors_ok, p_missing_cors = _has_cors_expose_headers(p_hdrs)
    if not p_cors_ok:
        p_failures.append(f"missing_cors_expose={p_missing_cors}")

    if no_store and p_hdrs.get("x-herb-cache") == "HIT":
        p_failures.append("unexpected_cache_HIT_with_no_store")

    noul_prob: float | None = None
    choice_team: str | None = None
    if p_raw:
        try:
            p_json = json.loads(p_raw.decode("utf-8"))
            usage = p_json.get("usage") or {}
            if "output_tokens" in usage or not isinstance(usage.get("input_tokens"), int):
                p_failures.append(f"invalid_usage={usage!r}")
            answers = p_json.get("answers") or {}
            noul_val = (answers.get("is_outage") or {}).get("noul")
            team_val = (answers.get("team") or {}).get("choice")
            noul_prob = float(noul_val) if isinstance(noul_val, (int, float)) else None
            choice_team = str(team_val) if team_val is not None else None
            if noul_prob is None or noul_prob < 0.5:
                p_failures.append(f"unexpected_noul={noul_prob!r}")
            if choice_team != "auth":
                p_failures.append(f"unexpected_choice={choice_team!r}")
        except Exception as exc:
            p_failures.append(f"invalid_json={exc}")
    else:
        p_failures.append("empty_body")

    checks.append(
        ProbeCheck(
            name=f"herb_systemone_{model}",
            service="herb-proxy",
            model=model,
            passed=len(p_failures) == 0,
            status_code=p_code,
            wall_ms=p_wall_ms,
            infer_dur_ms=infer_ms,
            slo_infer_ms=slo_ms,
            max_seq_len=max_seq_val,
            truncated=truncated_hdr,
            cache_status=p_hdrs.get("x-herb-cache"),
            cors_expose_ok=p_cors_ok,
            detail=f"upstream={p_hdrs.get('x-herb-upstream')!r}, noul={noul_prob}, team={choice_team!r}",
            failures=p_failures,
        )
    )
    return checks


def check_herb_cors_preflight(
    base_url: str,
    *,
    http_fn: HttpFn | None = None,
    timeout: float = 15.0,
) -> ProbeCheck:
    """Verify CORS OPTIONS preflight exposes/allows Herb headers cleanly."""
    base = base_url.rstrip("/")
    code, hdrs, _raw, wall_ms, err = _timed_http(
        http_fn,
        "OPTIONS",
        f"{base}/v1/systemone",
        {
            "Origin": "https://drive.ericlewis.ai",
            "Access-Control-Request-Method": "POST",
            "Access-Control-Request-Headers": "Content-Type, Cache-Control, X-Herb-Model",
        },
        None,
        timeout,
    )
    failures: list[str] = []
    if err:
        failures.append(f"request_error={err}")
    if code != 204:
        failures.append(f"http_status={code}")
    if hdrs.get("access-control-allow-origin") != "*":
        failures.append(f"acao={hdrs.get('access-control-allow-origin')!r}")
    allow_hdrs = hdrs.get("access-control-allow-headers", "").lower()
    for needed in ("x-herb-model", "cache-control"):
        if needed not in allow_hdrs:
            failures.append(f"missing_allow_header={needed}")
    return ProbeCheck(
        name="herb_cors_options",
        service="herb-proxy",
        model=None,
        passed=len(failures) == 0,
        status_code=code,
        wall_ms=wall_ms,
        detail=f"allow_headers={hdrs.get('access-control-allow-headers', '')}",
        failures=failures,
    )


def check_drive_site(
    base_url: str,
    *,
    no_store: bool = True,
    http_fn: HttpFn | None = None,
    timeout: float = 15.0,
) -> list[ProbeCheck]:
    """Read-only checks against `https://drive.ericlewis.ai` pages and `/decision-lab/api/evaluate`."""
    base = base_url.rstrip("/")
    checks: list[ProbeCheck] = []

    for name, path, expected in (
        ("drive_home", "/", "Herb Drives"),
        ("drive_decision_lab", "/decision-lab/", "Decision Lab"),
    ):
        hdr_req = {"Accept": "text/html"}
        if no_store:
            hdr_req["Cache-Control"] = "no-store"
        code, _hdrs, raw, wall_ms, err = _timed_http(http_fn, "GET", f"{base}{path}", hdr_req, None, timeout)
        failures: list[str] = []
        if err:
            failures.append(f"request_error={err}")
        if code != 200:
            failures.append(f"http_status={code}")
        html = raw.decode("utf-8", errors="replace")
        if expected not in html:
            failures.append(f"missing_marker={expected!r}")
        stale = _STALE_DRIVE_BRAND_RE.search(_HTML_TAG_RE.sub(" ", html))
        if stale:
            failures.append(f"stale_brand={stale.group(0)!r}")
        checks.append(
            ProbeCheck(
                name=name,
                service="herb-drive",
                model=None,
                passed=len(failures) == 0,
                status_code=code,
                wall_ms=wall_ms,
                detail=f"bytes={len(raw)}",
                failures=failures,
            )
        )

    eval_headers = {"Content-Type": "application/json", "X-Herb-Model": "herb-latest"}
    if no_store:
        eval_headers["Cache-Control"] = "no-store"
    eval_body = json.dumps(
        {
            "model": "herb-latest",
            "message": "I was double charged $49 on my invoice, please refund.",
            "plan": "Pro",
            "serviceStatus": "unknown",
        }
    ).encode("utf-8")
    e_code, e_hdrs, e_raw, e_wall_ms, e_err = _timed_http(
        http_fn,
        "POST",
        f"{base}/decision-lab/api/evaluate",
        eval_headers,
        eval_body,
        timeout,
    )
    e_failures: list[str] = []
    team_choice: str | None = None
    if e_err:
        e_failures.append(f"request_error={e_err}")
    if e_code != 200:
        e_failures.append(f"http_status={e_code}")
    if e_raw:
        try:
            ej = json.loads(e_raw.decode("utf-8"))
            team_choice = (ej.get("answers") or {}).get("team", {}).get("choice")
            if not team_choice:
                e_failures.append("missing_answers.team.choice")
        except Exception as exc:
            e_failures.append(f"invalid_json={exc}")
    else:
        e_failures.append("empty_body")

    checks.append(
        ProbeCheck(
            name="drive_decision_lab_eval",
            service="herb-drive",
            model="herb-latest",
            passed=len(e_failures) == 0,
            status_code=e_code,
            wall_ms=e_wall_ms,
            cache_status=e_hdrs.get("x-herb-cache"),
            detail=f"team={team_choice!r}, upstream={e_hdrs.get('x-herb-upstream')!r}",
            failures=e_failures,
        )
    )
    return checks


def check_linear_agents_stealth(
    base_url: str,
    *,
    http_fn: HttpFn | None = None,
    timeout: float = 10.0,
) -> list[ProbeCheck]:
    """Verify public `/health` returns strictly `{\"ok\": true}` and `/hub/health` fails closed."""
    base = base_url.rstrip("/")
    checks: list[ProbeCheck] = []

    code, hdrs, raw, wall_ms, err = _timed_http(
        http_fn,
        "GET",
        f"{base}/health",
        {"Accept": "application/json", "Cache-Control": "no-store"},
        None,
        timeout,
    )
    failures: list[str] = []
    if err:
        failures.append(f"request_error={err}")
    if code != 200:
        failures.append(f"http_status={code}")
    body_text = raw.decode("utf-8", errors="replace") if raw else ""
    header_blob = "\n".join(f"{k}: {v}" for k, v in sorted(hdrs.items()))
    combined = f"{header_blob}\n{body_text}"
    if _FORBIDDEN_STEALTH_PATTERN.search(combined):
        failures.append("stealth_pattern_leak")
    for pat in _SECRET_SCRUB_PATTERNS:
        if pat.search(combined):
            failures.append("secret_pattern_leak")

    try:
        parsed = json.loads(body_text) if body_text else None
        if parsed != {"ok": True}:
            keys = sorted(parsed.keys()) if isinstance(parsed, dict) else type(parsed).__name__
            failures.append(f"unexpected_health_payload={keys}")
            if isinstance(parsed, dict):
                bad_keys = sorted(k for k in parsed if k in _FORBIDDEN_STEALTH_KEYS)
                if bad_keys:
                    failures.append(f"leaked_internal_keys={bad_keys}")
    except Exception as exc:
        failures.append(f"invalid_json={exc}")

    checks.append(
        ProbeCheck(
            name="linear_agents_public_health_stealth",
            service="linear-agents",
            model=None,
            passed=len(failures) == 0,
            status_code=code,
            wall_ms=wall_ms,
            detail=f"body={_scrub(body_text, max_len=80)}",
            failures=failures,
        )
    )

    h_code, _h_hdrs, _h_raw, h_wall_ms, h_err = _timed_http(
        http_fn,
        "GET",
        f"{base}/hub/health",
        {"Accept": "application/json", "Cache-Control": "no-store"},
        None,
        timeout,
    )
    h_failures: list[str] = []
    if h_err:
        h_failures.append(f"request_error={h_err}")
    if h_code not in (401, 403, 503):
        h_failures.append(f"expected_401_403_503_got={h_code}")
    checks.append(
        ProbeCheck(
            name="linear_agents_hub_health_auth_gate",
            service="linear-agents",
            model=None,
            passed=len(h_failures) == 0,
            status_code=h_code,
            wall_ms=h_wall_ms,
            detail=f"unauthenticated_status={h_code}",
            failures=h_failures,
        )
    )
    return checks


def run_fleet_slo_check(
    *,
    herb_url: str = DEFAULT_HERB_URL,
    drive_url: str = DEFAULT_DRIVE_URL,
    linear_agents_url: str = DEFAULT_LINEAR_AGENTS_URL,
    models: Sequence[str] = DEFAULT_HERB_MODELS,
    no_store: bool = True,
    infer_slo_overrides: Mapping[str, float] | None = None,
    min_max_seq_len: int = 32768,
    http_fn: HttpFn | None = None,
    timeout: float = 15.0,
) -> dict[str, Any]:
    """Execute read-only live fleet SLO & stealth health checks across all public edge surfaces."""
    fn = default_http if http_fn is None else http_fn
    checks: list[ProbeCheck] = [check_herb_cors_preflight(herb_url, http_fn=fn, timeout=timeout)]
    for m in models:
        max_ms = (infer_slo_overrides or {}).get(m)
        checks.extend(
            check_herb_model(
                herb_url,
                m,
                no_store=no_store,
                max_infer_ms=max_ms,
                min_max_seq_len=min_max_seq_len,
                http_fn=fn,
                timeout=timeout,
            )
        )
    checks.extend(check_drive_site(drive_url, no_store=no_store, http_fn=fn, timeout=timeout))
    checks.extend(check_linear_agents_stealth(linear_agents_url, http_fn=fn, timeout=timeout))

    passed_count = sum(1 for c in checks if c.passed)
    failed_count = len(checks) - passed_count
    return {
        "schema_version": "fleet_slo_report_v1",
        "generated_at_utc": utc_now_iso(),
        "ok": failed_count == 0,
        "no_store": no_store,
        "targets": {
            "herb_url": herb_url.rstrip("/"),
            "drive_url": drive_url.rstrip("/"),
            "linear_agents_url": linear_agents_url.rstrip("/"),
            "models": list(models),
        },
        "summary": {
            "total": len(checks),
            "passed": passed_count,
            "failed": failed_count,
        },
        "checks": [asdict(c) for c in checks],
    }


def render_markdown(report: Mapping[str, Any]) -> str:
    """Render a GFM SLO & stealth health receipt ready for Linear Control Tower or PRs."""
    summary = report["summary"]
    status_word = "PASS" if report.get("ok") else "FAIL"
    lines: list[str] = [
        f"# Live Fleet SLO & Stealth Health Receipt (`{report.get('schema_version', 'fleet_slo_report_v1')}`)",
        "",
        (
            f"> **Verdict:** **`{status_word}`** (`{summary['passed']}/{summary['total']}` passed, "
            f"`{summary['failed']}` failed) · **Generated:** `{report.get('generated_at_utc', '')}` · "
            f"**Cache Bypass (`no_store`):** `{report.get('no_store')}`"
        ),
        "",
        "| Check | Service | Model | HTTP | `infer;dur` (`ms`) | SLO (`ms`) | Wall (`ms`) | `Max-Seq-Len` / `Trunc` | CORS Expose | Cache | Verdict |",
        "| :--- | :--- | :--- | :---: | ---: | ---: | ---: | :---: | :---: | :---: | :---: |",
    ]
    for c in report["checks"]:
        infer_str = f"{c['infer_dur_ms']:.2f}" if c.get("infer_dur_ms") is not None else "—"
        slo_str = f"<= {c['slo_infer_ms']:.1f}" if c.get("slo_infer_ms") is not None else "—"
        seq_str = (
            f"{c['max_seq_len']} / {c['truncated']}"
            if c.get("max_seq_len") is not None or c.get("truncated") is not None
            else "—"
        )
        cors_str = "OK" if c.get("cors_expose_ok") is True else ("FAIL" if c.get("cors_expose_ok") is False else "—")
        cache_str = f"`{c['cache_status']}`" if c.get("cache_status") else "—"
        verdict = "PASS" if c.get("passed") else "FAIL"
        lines.append(
            f"| `{c['name']}` | `{c['service']}` | `{c.get('model') or '—'}` | "
            f"`{c.get('status_code')}` | {infer_str} | {slo_str} | {c['wall_ms']:.1f} | "
            f"{seq_str} | {cors_str} | {cache_str} | **{verdict}** |"
        )
        if c.get("failures"):
            lines.append(f"| ↳ *failures* | `{c['name']}` | — | — | — | — | — | — | — | — | `{'; '.join(c['failures'])}` |")

    return "\n".join(lines) + "\n"


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Read-only live fleet SLO, header parity & stealth health monitor.")
    p.add_argument("--herb-url", default=DEFAULT_HERB_URL)
    p.add_argument("--drive-url", default=DEFAULT_DRIVE_URL)
    p.add_argument("--linear-agents-url", default=DEFAULT_LINEAR_AGENTS_URL)
    p.add_argument("--models", nargs="+", default=list(DEFAULT_HERB_MODELS))
    p.add_argument("--no-store", dest="no_store", action="store_true", default=True, help="Send Cache-Control: no-store (default: enabled)")
    p.add_argument("--allow-cache", dest="no_store", action="store_false", help="Allow edge cache HITs")
    p.add_argument("--max-infer-ms-150m", type=float, default=DEFAULT_MODEL_INFER_SLO_MS["herb-150m"])
    p.add_argument("--max-infer-ms-380m", type=float, default=25.0)
    p.add_argument("--max-infer-ms-omni-v3", type=float, default=DEFAULT_MODEL_INFER_SLO_MS["herb-omni-v3"])
    p.add_argument("--min-max-seq-len", type=int, default=32768)
    p.add_argument("--timeout", type=float, default=15.0)
    p.add_argument("--format", choices=("json", "markdown", "both"), default="markdown")
    p.add_argument("--json-out", type=Path, default=None)
    p.add_argument("--md-out", type=Path, default=None)
    return p


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    overrides = {
        "herb-150m": args.max_infer_ms_150m,
        "herb-380m": args.max_infer_ms_380m,
        "herb-omni-v3": args.max_infer_ms_omni_v3,
    }
    report = run_fleet_slo_check(
        herb_url=args.herb_url,
        drive_url=args.drive_url,
        linear_agents_url=args.linear_agents_url,
        models=args.models,
        no_store=bool(args.no_store),
        infer_slo_overrides=overrides,
        min_max_seq_len=args.min_max_seq_len,
        timeout=args.timeout,
    )
    json_text = json.dumps(report, indent=2) + "\n"
    md_text = render_markdown(report)

    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json_text, encoding="utf-8")
    if args.md_out is not None:
        args.md_out.parent.mkdir(parents=True, exist_ok=True)
        args.md_out.write_text(md_text, encoding="utf-8")

    if args.format == "json":
        print(json_text, end="")
    elif args.format == "markdown":
        print(md_text, end="")
    else:
        print(md_text)
        print("```json")
        print(json_text, end="")
        print("```")
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
