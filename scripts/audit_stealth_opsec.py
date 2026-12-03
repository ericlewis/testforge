#!/usr/bin/env python3
"""Zero-spend stealth & OpSec boundary auditor for public configs, playgrounds, and live Worker /health endpoints."""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import urllib.error
import urllib.request
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable

SKIP_DIR_NAMES = frozenset({".git", "node_modules", ".next", "__pycache__", ".venv", ".pytest_cache", ".wrangler"})
SKIP_FILE_NAMES = frozenset({"pnpm-lock.yaml", "package-lock.json", "yarn.lock", "Cargo.lock"})
TEXT_EXTENSIONS = frozenset(
    {
        ".js",
        ".mjs",
        ".cjs",
        ".ts",
        ".tsx",
        ".jsx",
        ".json",
        ".jsonc",
        ".toml",
        ".yaml",
        ".yml",
        ".py",
        ".sh",
        ".md",
        ".txt",
        ".html",
        ".css",
        ".env",
        ".example",
        "",
    }
)

STEALTH_MODEL_RULES: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("stealth_embeddinggemma", re.compile(r"\bembedding[-_]?gemma\b|embeddinggemma", re.IGNORECASE)),
    ("stealth_eg2", re.compile(r"(?<![a-z0-9_])eg[-_]?2(?![a-z0-9_])", re.IGNORECASE)),
    ("stealth_hermes", re.compile(r"(?<![a-z0-9_])hermes(?![a-z0-9_])", re.IGNORECASE)),
)

INTERNAL_OPS_ROSTER_RULES: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("internal_worker_name", re.compile(r"\bherb-linear-agents\b", re.IGNORECASE)),
    (
        "internal_ops_telemetry_key",
        re.compile(
            r"\b(?:allowed_apps|apps_configured|authorized_apps|execution_mode|canary_issues|cron_checks_total|fence_epoch|queue_depth)\b"
        ),
    ),
    ("internal_app_roster", re.compile(r"chief\s*,\s*science\s*,\s*ops\s*,\s*gtm", re.IGNORECASE)),
    ("internal_mode_state", re.compile(r"\b(?:legacy_mcp|native_canary|native_full)\b")),
    ("internal_host_name", re.compile(r"\b(?:testforge-hub|bolt-1|codex-bolt)\b", re.IGNORECASE)),
)

SECRET_RULES: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("secret_github_pat", re.compile(r"(?<![\[A-Za-z0-9])(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{24,}")),
    ("secret_hf_token", re.compile(r"(?<![\[A-Za-z0-9])hf_[A-Za-z0-9]{20,}")),
    ("secret_linear_api_key", re.compile(r"(?<![\[A-Za-z0-9])lin_api_[A-Za-z0-9]{20,}")),
    ("secret_sk_key", re.compile(r"(?<![\[A-Za-z0-9])sk-(?:ant-|proj-)?[A-Za-z0-9_-]{24,}")),
    ("secret_aws_key", re.compile(r"(?<![\[A-Za-z0-9])AKIA[0-9A-Z]{16}(?![0-9A-Z])")),
    ("secret_private_key_pem", re.compile(r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----")),
)

INLINE_SECRET_RULE: tuple[str, re.Pattern[str]] = (
    "secret_inline_env",
    re.compile(
        r"(?i)\b(?:VAST_API_KEY|HF_TOKEN|HUB_BRIDGE_TOKEN|APPROVAL_SIGNING_SECRET|LINEAR_WEBHOOK_SECRET_[A-Z0-9_]+|LINEAR_CLIENT_SECRET_[A-Z0-9_]+)\s*[:=]\s*[\"']?(?P<val>[A-Za-z0-9._/+=-]{14,})[\"']?"
    ),
)
_PLACEHOLDER_TOKEN_RE = re.compile(r"(?:dummy|test|fake|example|mock|placeholder|sample|changeme|your_|xyz)", re.IGNORECASE)

DEFAULT_PLAYGROUND_DIR = Path.home() / "playgrounds" / "ericlewis-typesafe-playground"
DEFAULT_LIVE_ENDPOINTS: tuple[tuple[str, str], ...] = (
    ("https://linear-agents.ericlewis.ai/health", "strict_ok_only"),
    ("https://linear-agents.ericlewis.ai/hub/health", "auth_required"),
    ("https://herb.ericlewis.ai/health", "public_proxy_health"),
)

HttpGetFn = Callable[[str, float], tuple[int, dict[str, str], str]]


@dataclass(frozen=True)
class AuditFinding:
    surface: str
    location: str
    rule: str
    detail: str


def _is_test_file(path: Path) -> bool:
    name = path.name.lower()
    return (
        name.endswith(".test.mjs")
        or name.endswith(".test.ts")
        or name.endswith(".test.js")
        or name.startswith("test_")
        or "tests" in path.parts
    )


def _should_scan_file(path: Path) -> bool:
    if not path.is_file():
        return False
    if path.name in SKIP_FILE_NAMES:
        return False
    if any(part in SKIP_DIR_NAMES for part in path.parts):
        return False
    if path.suffix.lower() not in TEXT_EXTENSIONS:
        return False
    return True


def _audit_bridge_public_health_source(path: Path, text: str) -> list[AuditFinding]:
    """Ensure cf_linear_agent public GET /health returns only `{ ok: true }` without telemetry leakage."""
    findings: list[AuditFinding] = []
    match = re.search(r'if\s*\(\s*method\s*===\s*"GET"\s*&&\s*path\s*===\s*"/health"\s*\)\s*\{(?P<body>.*?)\n\s*\}', text, re.DOTALL)
    if match is None:
        return findings
    block = match.group("body")
    for forbidden in (
        "allowed_apps",
        "apps_configured",
        "authorized_apps",
        "execution_mode",
        "queue_depth",
        "canary_issues",
        "cron_checks_total",
        "fence_epoch",
        "getHealth",
    ):
        if forbidden in block:
            findings.append(
                AuditFinding(
                    surface="bridge_worker",
                    location=str(path),
                    rule="public_health_telemetry_leak",
                    detail=f"Public GET /health handler references forbidden telemetry field {forbidden!r}",
                )
            )
    return findings


def scan_directory(base_dir: Path, *, surface: str) -> tuple[list[AuditFinding], int]:
    """Scan a directory tree for stealth codenames, internal ops leakage, and hardcoded secrets."""
    if not base_dir.exists():
        return [], 0

    findings: list[AuditFinding] = []
    files_scanned = 0
    for path in sorted(base_dir.rglob("*")):
        rel = path.relative_to(base_dir)
        if any(part in SKIP_DIR_NAMES for part in rel.parts):
            continue
        if not _should_scan_file(path):
            continue
        try:
            text = path.read_text(encoding="utf-8")
        except (UnicodeDecodeError, OSError):
            continue

        files_scanned += 1
        is_test = _is_test_file(rel)

        # Stealth model strings must never appear in public surfaces or cf_linear_agent configs/sources.
        rules: list[tuple[str, re.Pattern[str]]] = list(SECRET_RULES)
        if not is_test:
            rules.extend(STEALTH_MODEL_RULES)
            if surface in ("public_edge", "public_repo"):
                rules.extend(INTERNAL_OPS_ROSTER_RULES)

        for lineno, line in enumerate(text.splitlines(), 1):
            for rule_name, pattern in rules:
                if pattern.search(line):
                    findings.append(
                        AuditFinding(
                            surface=surface,
                            location=f"{path}:{lineno}",
                            rule=rule_name,
                            detail=f"Matched {rule_name}",
                        )
                    )
            m_inline = INLINE_SECRET_RULE[1].search(line)
            if m_inline:
                val = m_inline.group("val")
                if not _PLACEHOLDER_TOKEN_RE.search(val):
                    findings.append(
                        AuditFinding(
                            surface=surface,
                            location=f"{path}:{lineno}",
                            rule=INLINE_SECRET_RULE[0],
                            detail=f"Matched {INLINE_SECRET_RULE[0]}",
                        )
                    )

        if surface == "bridge_worker" and path.name == "bridge_core.js":
            findings.extend(_audit_bridge_public_health_source(path, text))

    return findings, files_scanned


def default_http_get(url: str, timeout: float = 8.0) -> tuple[int, dict[str, str], str]:
    req = urllib.request.Request(
        url,
        method="GET",
        headers={"Accept": "application/json", "User-Agent": "testforge-opsec-audit/0.1"},
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            headers = {k.lower(): v for k, v in resp.headers.items()}
            body = resp.read().decode("utf-8", errors="replace")
            return int(resp.status), headers, body
    except urllib.error.HTTPError as exc:
        headers = {k.lower(): v for k, v in (exc.headers.items() if exc.headers else [])}
        body = exc.read().decode("utf-8", errors="replace") if exc.fp else ""
        return int(exc.code), headers, body


def audit_live_endpoint(
    url: str,
    mode: str,
    *,
    http_get: HttpGetFn = default_http_get,
    timeout: float = 8.0,
) -> list[AuditFinding]:
    """Audit one live public Worker endpoint for stealth/ops leakage."""
    findings: list[AuditFinding] = []
    try:
        status, headers, body = http_get(url, timeout)
    except Exception as exc:
        findings.append(
            AuditFinding(
                surface="live_http",
                location=url,
                rule="live_probe_error",
                detail=f"Failed fetching {url}: {exc}",
            )
        )
        return findings

    header_blob = "\n".join(f"{k}: {v}" for k, v in sorted(headers.items()))
    combined_non_auth = f"{header_blob}\n{body}"

    for rule_name, pattern in STEALTH_MODEL_RULES + SECRET_RULES + (INLINE_SECRET_RULE,):
        if pattern.search(combined_non_auth):
            findings.append(
                AuditFinding(
                    surface="live_http",
                    location=url,
                    rule=f"live_{rule_name}",
                    detail=f"Live response from {url} matched {rule_name}",
                )
            )

    if mode == "strict_ok_only":
        if status != 200:
            findings.append(
                AuditFinding(
                    surface="live_http",
                    location=url,
                    rule="live_unexpected_status",
                    detail=f"Expected HTTP 200 from {url}, got {status}",
                )
            )
            return findings
        try:
            parsed = json.loads(body)
        except Exception as exc:
            findings.append(
                AuditFinding(
                    surface="live_http",
                    location=url,
                    rule="live_invalid_json",
                    detail=f"Non-JSON response from {url}: {exc}",
                )
            )
            return findings
        if parsed != {"ok": True}:
            findings.append(
                AuditFinding(
                    surface="live_http",
                    location=url,
                    rule="live_public_health_extra_keys",
                    detail=f"Public {url} MUST return strictly {{\"ok\": true}}, got keys={sorted(parsed.keys()) if isinstance(parsed, dict) else type(parsed).__name__}",
                )
            )
        return findings

    if mode == "auth_required":
        if status not in (401, 403, 503):
            findings.append(
                AuditFinding(
                    surface="live_http",
                    location=url,
                    rule="live_unauthenticated_hub_access",
                    detail=f"Unauthenticated {url} MUST fail closed (401/403/503), got {status}",
                )
            )
        for rule_name, pattern in INTERNAL_OPS_ROSTER_RULES:
            if pattern.search(combined_non_auth):
                findings.append(
                    AuditFinding(
                        surface="live_http",
                        location=url,
                        rule=f"live_{rule_name}",
                        detail=f"Unauthenticated {url} leaked {rule_name}",
                    )
                )
        return findings

    if mode == "public_proxy_health":
        if status != 200:
            findings.append(
                AuditFinding(
                    surface="live_http",
                    location=url,
                    rule="live_unexpected_status",
                    detail=f"Expected HTTP 200 from {url}, got {status}",
                )
            )
        for rule_name, pattern in INTERNAL_OPS_ROSTER_RULES:
            if pattern.search(combined_non_auth):
                findings.append(
                    AuditFinding(
                        surface="live_http",
                        location=url,
                        rule=f"live_{rule_name}",
                        detail=f"Public {url} leaked {rule_name}",
                    )
                )
        return findings

    raise ValueError(f"Unknown live audit mode: {mode!r}")


def run_audit(
    *,
    repo_root: Path,
    playground_dirs: list[Path] | None = None,
    check_live: bool = False,
    live_endpoints: tuple[tuple[str, str], ...] = DEFAULT_LIVE_ENDPOINTS,
    http_get: HttpGetFn = default_http_get,
) -> dict[str, Any]:
    """Run static public-surface scans and optional live Worker /health checks."""
    all_findings: list[AuditFinding] = []
    scanned_targets: list[dict[str, Any]] = []

    targets: list[tuple[Path, str]] = [
        (repo_root / "deploy" / "cf_proxy", "public_edge"),
        (repo_root / "deploy" / "cf_linear_agent", "bridge_worker"),
    ]
    for pg in playground_dirs or []:
        targets.append((pg, "public_repo"))

    total_files = 0
    for directory, surface in targets:
        if not directory.exists():
            scanned_targets.append({"path": str(directory), "surface": surface, "exists": False, "files_scanned": 0})
            continue
        f_list, count = scan_directory(directory, surface=surface)
        all_findings.extend(f_list)
        total_files += count
        scanned_targets.append({"path": str(directory), "surface": surface, "exists": True, "files_scanned": count})

    live_checked: list[dict[str, Any]] = []
    if check_live:
        for url, mode in live_endpoints:
            live_findings = audit_live_endpoint(url, mode, http_get=http_get)
            all_findings.extend(live_findings)
            live_checked.append({"url": url, "mode": mode, "ok": len(live_findings) == 0})

    return {
        "ok": len(all_findings) == 0,
        "files_scanned": total_files,
        "targets": scanned_targets,
        "live_checked": live_checked,
        "finding_count": len(all_findings),
        "findings": [asdict(f) for f in all_findings],
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Audit public surfaces and live Worker /health endpoints for stealth & OpSec leaks.")
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=Path(__file__).resolve().parents[1],
        help="Repository root containing deploy/cf_proxy and deploy/cf_linear_agent",
    )
    parser.add_argument(
        "--playground-dir",
        action="append",
        default=[],
        help="Optional public playground directory to scan (can be repeated)",
    )
    parser.add_argument(
        "--include-default-playground",
        action="store_true",
        help=f"Also scan {DEFAULT_PLAYGROUND_DIR} if present on disk",
    )
    parser.add_argument(
        "--check-live",
        action="store_true",
        help="Probe live public Worker /health endpoints and verify zero metadata leaks",
    )
    parser.add_argument("--live-linear-health-url", default="https://linear-agents.ericlewis.ai/health")
    parser.add_argument("--live-linear-hub-health-url", default="https://linear-agents.ericlewis.ai/hub/health")
    parser.add_argument("--live-proxy-health-url", default="https://herb.ericlewis.ai/health")
    parser.add_argument("--json", action="store_true", help="Emit structured JSON report")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    pg_dirs = [Path(p).expanduser() for p in args.playground_dir]
    if args.include_default_playground and DEFAULT_PLAYGROUND_DIR.exists():
        if DEFAULT_PLAYGROUND_DIR not in pg_dirs:
            pg_dirs.append(DEFAULT_PLAYGROUND_DIR)

    live_eps = (
        (args.live_linear_health_url, "strict_ok_only"),
        (args.live_linear_hub_health_url, "auth_required"),
        (args.live_proxy_health_url, "public_proxy_health"),
    )
    report = run_audit(
        repo_root=args.repo_root.expanduser().resolve(),
        playground_dirs=pg_dirs,
        check_live=bool(args.check_live),
        live_endpoints=live_eps,
    )
    if args.json:
        print(json.dumps(report, indent=2))
    else:
        status_word = "PASS" if report["ok"] else "FAIL"
        print(
            f"[audit_stealth_opsec] {status_word}: files_scanned={report['files_scanned']}, "
            f"live_checked={len(report['live_checked'])}, findings={report['finding_count']}"
        )
        for item in report["findings"]:
            print(f"  - [{item['surface']}] {item['rule']} @ {item['location']}: {item['detail']}")
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
