#!/usr/bin/env python3
"""Read-only M1 readiness checker for `herb-linear-agents` Worker & immutable Hub Runner (HER-31).

Never prints secret values. Verifies:
1. Local secrets.env exists, has strict 0600 permissions, and defines required key names.
2. Privileged runner dir is strictly disjoint from workspace repo_dir and read-only (no write bits).
3. Kernel OS sandbox primitives (`unshare` + Landlock ABI >= 1) are available.
4. Optional live checks: public `GET /health` == `{"ok": true}` (zero metadata leak) and
   unauthenticated `GET /hub/health` fails closed (401/403/503).
"""

from __future__ import annotations

import argparse
import json
import os
import stat
import sys
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Callable

_SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if _SRC_DIR.is_dir() and str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from testforge.linear_agent.sandbox import SandboxError, assert_disjoint_code_roots, detect_os_sandbox_capabilities
from testforge.linear_agent.security import parse_env_file

DEFAULT_BRIDGE_URL = "https://linear-agents.ericlewis.ai"
DEFAULT_SECRETS_ENV = Path.home() / ".config" / "testforge" / "secrets.env"
DEFAULT_RUNNER_DIR = Path.home() / "linear-agent-runner-immutable"
DEFAULT_WORKSPACE_DIR = Path.home() / "linear-agent-workspaces" / "repo"
DEFAULT_UNIT_PATH = Path.home() / ".config" / "systemd" / "user" / "testforge-linear-agent.service"
REQUIRED_SECRET_KEYS = ("HUB_BRIDGE_TOKEN", "APPROVAL_SIGNING_SECRET")

HttpGetFn = Callable[[str, dict[str, str] | None, float], tuple[int, str]]


def default_http_get(url: str, headers: dict[str, str] | None = None, timeout: float = 8.0) -> tuple[int, str]:
    req_headers = {"Accept": "application/json", "User-Agent": "testforge-m1-readiness/0.1"}
    if headers:
        req_headers.update(headers)
    req = urllib.request.Request(url, method="GET", headers=req_headers)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return int(resp.status), resp.read().decode("utf-8", errors="replace")
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace") if exc.fp else ""
        return int(exc.code), body


def check_secrets_file(secrets_env: Path) -> dict[str, Any]:
    if not secrets_env.exists() or not secrets_env.is_file():
        return {"ok": False, "exists": False, "path": str(secrets_env), "error": "secrets.env missing"}
    mode = stat.S_IMODE(secrets_env.stat().st_mode)
    strict_perms = (mode & 0o077) == 0 and (mode & 0o600) == 0o600
    parsed = parse_env_file(secrets_env)
    keys_present = {k: bool(parsed.get(k, "").strip()) for k in REQUIRED_SECRET_KEYS}
    ok = bool(strict_perms and all(keys_present.values()))
    return {
        "ok": ok,
        "exists": True,
        "path": str(secrets_env),
        "mode_octal": oct(mode),
        "strict_0600": strict_perms,
        "required_keys_present": keys_present,
    }


def check_immutable_runner_layout(runner_dir: Path, workspace_repo_dir: Path) -> dict[str, Any]:
    try:
        assert_disjoint_code_roots(workspace_repo_dir, runner_root=runner_dir)
        disjoint_ok = True
        disjoint_error = ""
    except SandboxError as exc:
        disjoint_ok = False
        disjoint_error = str(exc)

    if not runner_dir.exists() or not runner_dir.is_dir():
        return {
            "ok": False,
            "disjoint": disjoint_ok,
            "disjoint_error": disjoint_error,
            "installed": False,
            "read_only": False,
            "runner_dir": str(runner_dir),
            "workspace_repo_dir": str(workspace_repo_dir),
        }

    cli_entry = runner_dir / "scripts" / "linear_agent_cli.py"
    writable_paths: list[str] = []
    if (runner_dir.stat().st_mode & 0o222) != 0:
        writable_paths.append(str(runner_dir))
    for item in runner_dir.rglob("*"):
        try:
            mode = item.lstat().st_mode
        except OSError:
            continue
        if (mode & 0o222) != 0:
            writable_paths.append(str(item))
            if len(writable_paths) >= 10:
                break

    read_only_ok = len(writable_paths) == 0
    cli_present = cli_entry.is_file()
    return {
        "ok": bool(disjoint_ok and cli_present and read_only_ok),
        "disjoint": disjoint_ok,
        "disjoint_error": disjoint_error,
        "installed": True,
        "cli_present": cli_present,
        "read_only": read_only_ok,
        "writable_sample": writable_paths,
        "runner_dir": str(runner_dir),
        "workspace_repo_dir": str(workspace_repo_dir),
    }


def check_unit_dry_default(unit_path: Path) -> dict[str, Any]:
    if not unit_path.is_file():
        return {"ok": False, "installed": False, "path": str(unit_path)}
    text = unit_path.read_text(encoding="utf-8", errors="replace")
    has_dry_env = "HERB_LINEAR_M1_DRY_ACTIONS=1" in text
    has_dry_flag = "--m1-disable-side-effects" in text
    return {
        "ok": bool(has_dry_env and has_dry_flag),
        "installed": True,
        "path": str(unit_path),
        "has_m1_dry_env": has_dry_env,
        "has_m1_dry_flag": has_dry_flag,
    }


def check_live_bridge(
    bridge_url: str,
    *,
    http_get: HttpGetFn = default_http_get,
    bridge_token: str = "",
) -> dict[str, Any]:
    base = bridge_url.rstrip("/")
    pub_status, pub_body = http_get(f"{base}/health", None, 8.0)
    try:
        pub_json = json.loads(pub_body)
    except Exception:
        pub_json = None
    pub_ok = pub_status == 200 and pub_json == {"ok": True}

    unauth_status, _ = http_get(f"{base}/hub/health", None, 8.0)
    unauth_fail_closed = unauth_status in (401, 403, 503)

    authed_probe: dict[str, Any] | None = None
    if bridge_token.strip():
        auth_status, auth_body = http_get(
            f"{base}/hub/health",
            {"Authorization": f"Bearer {bridge_token.strip()}"},
            8.0,
        )
        mode = None
        epoch = None
        if auth_status == 200:
            try:
                parsed = json.loads(auth_body)
                mode = parsed.get("execution_mode")
                epoch = parsed.get("fence_epoch")
            except Exception:
                pass
        authed_probe = {
            "status": auth_status,
            "execution_mode": mode,
            "fence_epoch": epoch,
        }

    return {
        "ok": bool(pub_ok and unauth_fail_closed),
        "public_health_status": pub_status,
        "public_health_minimal_ok_only": pub_ok,
        "hub_health_unauth_status": unauth_status,
        "hub_health_fail_closed": unauth_fail_closed,
        "authed_hub_probe": authed_probe,
    }


def run_readiness_checks(
    *,
    secrets_env: Path = DEFAULT_SECRETS_ENV,
    runner_dir: Path = DEFAULT_RUNNER_DIR,
    workspace_repo_dir: Path = DEFAULT_WORKSPACE_DIR,
    unit_path: Path = DEFAULT_UNIT_PATH,
    bridge_url: str = DEFAULT_BRIDGE_URL,
    check_live: bool = False,
    check_unit: bool = True,
    check_authed_hub: bool = False,
    http_get: HttpGetFn = default_http_get,
) -> dict[str, Any]:
    checks: dict[str, Any] = {
        "secrets_permissions": check_secrets_file(secrets_env),
        "immutable_runner_disjoint_readonly": check_immutable_runner_layout(runner_dir, workspace_repo_dir),
        "os_sandbox": detect_os_sandbox_capabilities(),
    }
    checks["os_sandbox"]["ok"] = bool(checks["os_sandbox"].get("supported"))
    if check_unit:
        checks["systemd_unit_m1_dry_default"] = check_unit_dry_default(unit_path)

    if check_live:
        tok = ""
        if check_authed_hub and secrets_env.is_file():
            tok = parse_env_file(secrets_env).get("HUB_BRIDGE_TOKEN", "")
        checks["live_bridge"] = check_live_bridge(bridge_url, http_get=http_get, bridge_token=tok)

    overall_ok = all(bool(section.get("ok")) for section in checks.values())
    return {
        "ok": overall_ok,
        "bridge_url": bridge_url,
        "checks": checks,
    }


def render_table(report: dict[str, Any]) -> str:
    lines = [
        f"HER-31 M1 Readiness: {'PASS' if report['ok'] else 'FAIL'} ({report['bridge_url']})",
        "| Check | Status | Summary |",
        "| :--- | :--- | :--- |",
    ]
    for name, sec in report["checks"].items():
        status = "PASS" if sec.get("ok") else "FAIL"
        summary_bits = [f"{k}={v}" for k, v in sec.items() if k not in ("ok", "writable_sample")]
        lines.append(f"| `{name}` | {status} | {', '.join(summary_bits)[:120]} |")
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Verify HER-31 M1 Linear Agent readiness (read-only, zero secrets printed)")
    p.add_argument("--secrets-env", type=Path, default=DEFAULT_SECRETS_ENV)
    p.add_argument("--runner-dir", type=Path, default=DEFAULT_RUNNER_DIR)
    p.add_argument("--workspace-dir", type=Path, default=DEFAULT_WORKSPACE_DIR)
    p.add_argument("--unit-path", type=Path, default=DEFAULT_UNIT_PATH)
    p.add_argument("--bridge-url", default=DEFAULT_BRIDGE_URL)
    p.add_argument("--check-live", action="store_true")
    p.add_argument("--check-authed-hub", action="store_true")
    p.add_argument("--skip-unit", action="store_true")
    p.add_argument("--format", choices=["json", "table"], default="json")
    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    report = run_readiness_checks(
        secrets_env=args.secrets_env,
        runner_dir=args.runner_dir,
        workspace_repo_dir=args.workspace_dir,
        unit_path=args.unit_path,
        bridge_url=args.bridge_url,
        check_live=bool(args.check_live),
        check_unit=not bool(args.skip_unit),
        check_authed_hub=bool(args.check_authed_hub),
    )
    if args.format == "table":
        print(render_table(report))
    else:
        print(json.dumps(report, indent=2))
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
