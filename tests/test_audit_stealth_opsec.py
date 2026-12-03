"""Unit tests for scripts/audit_stealth_opsec.py (public surfaces, secrets, and live Worker /health checks)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

SCRIPTS_DIR = Path(__file__).resolve().parent.parent / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import audit_stealth_opsec  # noqa: E402


def _make_clean_public_tree(root: Path) -> tuple[Path, Path]:
    cf_proxy = root / "deploy" / "cf_proxy" / "src"
    cf_proxy.mkdir(parents=True)
    (cf_proxy / "worker.js").write_text('export default { fetch() { return new Response("ok"); } };\n', encoding="utf-8")

    cf_linear = root / "deploy" / "cf_linear_agent" / "src"
    cf_linear.mkdir(parents=True)
    (cf_linear / "bridge_core.js").write_text(
        'export async function handleWorkerFetch(req) {\n  if (method === "GET" && path === "/health") {\n    return jsonResponse({ ok: true });\n  }\n}\n',
        encoding="utf-8",
    )

    pg = root / "playground"
    pg.mkdir(parents=True)
    (pg / "README.md").write_text("# TypeSafe Public Playground\n", encoding="utf-8")
    return root, pg


def test_clean_public_surfaces_and_clean_live_health_pass(tmp_path: Path) -> None:
    repo_root, pg = _make_clean_public_tree(tmp_path)

    def fake_get(url: str, _timeout: float) -> tuple[int, dict[str, str], str]:
        if url.endswith("/hub/health"):
            return 401, {"content-type": "application/json"}, json.dumps({"error": "Unauthorized"})
        if "linear-agents" in url:
            return 200, {"content-type": "application/json"}, json.dumps({"ok": True})
        return 200, {"content-type": "application/json"}, json.dumps({"model": "herb-150m", "status": "ok"})

    report = audit_stealth_opsec.run_audit(
        repo_root=repo_root,
        playground_dirs=[pg],
        check_live=True,
        http_get=fake_get,
    )
    assert report["ok"] is True
    assert report["finding_count"] == 0
    assert report["files_scanned"] == 3
    assert len(report["live_checked"]) == 3


@pytest.mark.parametrize(
    ("rel_path", "bad_line", "expected_rule"),
    [
        ("deploy/cf_proxy/src/worker.js", 'const MODEL = "embeddinggemma-2";', "stealth_embeddinggemma"),
        ("deploy/cf_proxy/src/worker.js", 'const tag = "eg2-prod";', "stealth_eg2"),
        ("deploy/cf_proxy/README.md", "Powered by hermes router", "stealth_hermes"),
        ("deploy/cf_proxy/src/worker.js", 'const target = "herb-linear-agents";', "internal_worker_name"),
        ("deploy/cf_linear_agent/src/worker.js", 'const token = "hf_abcdefghijklmnopqrstuvwxyz1234";', "secret_hf_token"),
        ("deploy/cf_linear_agent/src/worker.js", 'const gh = "ghp_abcdefghijklmnopqrstuvwxyz1234";', "secret_github_pat"),
        ("playground/config.ts", 'export const APP_ROSTER = "chief,science,ops,gtm";', "internal_app_roster"),
        ("playground/server.py", 'LINEAR_KEY = "lin_api_abcdefghijklmnopqrstuvwxyz1234"', "secret_linear_api_key"),
        ("deploy/cf_linear_agent/src/worker.js", 'const tok = "HUB_BRIDGE_TOKEN=real_secret_token_9876543210";', "secret_inline_env"),
    ],
)
def test_catches_stealth_strings_internal_roster_and_secrets_on_public_surfaces(
    tmp_path: Path,
    rel_path: str,
    bad_line: str,
    expected_rule: str,
) -> None:
    repo_root, pg = _make_clean_public_tree(tmp_path)
    target = repo_root / rel_path
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(bad_line + "\n", encoding="utf-8")

    report = audit_stealth_opsec.run_audit(repo_root=repo_root, playground_dirs=[pg], check_live=False)
    assert report["ok"] is False
    rules = {f["rule"] for f in report["findings"]}
    assert expected_rule in rules


def test_real_worker_inline_env_secret_fails(tmp_path: Path) -> None:
    repo_root, _ = _make_clean_public_tree(tmp_path)
    (repo_root / "deploy" / "cf_linear_agent" / "src" / "worker.js").write_text(
        'const env = { HUB_BRIDGE_TOKEN: "prod_live_token_9876543210" };\n',
        encoding="utf-8",
    )
    report = audit_stealth_opsec.run_audit(repo_root=repo_root, check_live=False)
    assert report["ok"] is False
    assert any(f["rule"] == "secret_inline_env" for f in report["findings"])


def test_catches_bridge_public_health_source_telemetry_leak(tmp_path: Path) -> None:
    repo_root, _ = _make_clean_public_tree(tmp_path)
    bridge_core = repo_root / "deploy" / "cf_linear_agent" / "src" / "bridge_core.js"
    bridge_core.write_text(
        'export async function handleWorkerFetch() {\n  if (method === "GET" && path === "/health") {\n    return jsonResponse({ ok: true, allowed_apps: ["chief"] });\n  }\n}\n',
        encoding="utf-8",
    )

    report = audit_stealth_opsec.run_audit(repo_root=repo_root, check_live=False)
    assert report["ok"] is False
    assert any(f["rule"] == "public_health_telemetry_leak" for f in report["findings"])


def test_live_audit_rejects_public_health_metadata_unauth_hub_200_and_header_leaks() -> None:
    def leaky_get(url: str, _timeout: float) -> tuple[int, dict[str, str], str]:
        if url.endswith("/hub/health"):
            return 200, {"content-type": "application/json"}, json.dumps({"ok": True, "execution_mode": "legacy_mcp"})
        if "linear-agents" in url:
            return (
                200,
                {"content-type": "application/json"},
                json.dumps({"ok": True, "allowed_apps": ["chief", "science", "ops", "gtm"], "queue_depth": 0}),
            )
        return (
            200,
            {"content-type": "application/json", "x-debug-model": "eg2-canary"},
            json.dumps({"status": "ok"}),
        )

    f1 = audit_stealth_opsec.audit_live_endpoint("https://linear-agents.ericlewis.ai/health", "strict_ok_only", http_get=leaky_get)
    assert any(f.rule == "live_public_health_extra_keys" for f in f1)

    f2 = audit_stealth_opsec.audit_live_endpoint("https://linear-agents.ericlewis.ai/hub/health", "auth_required", http_get=leaky_get)
    assert any(f.rule == "live_unauthenticated_hub_access" for f in f2)
    assert any(f.rule == "live_internal_ops_telemetry_key" for f in f2)

    f3 = audit_stealth_opsec.audit_live_endpoint("https://herb.ericlewis.ai/health", "public_proxy_health", http_get=leaky_get)
    assert any(f.rule == "live_stealth_eg2" for f in f3)


def test_real_repo_and_playground_pass_offline_cli(tmp_path: Path) -> None:
    repo_root = Path(__file__).resolve().parent.parent
    pg_dirs = [audit_stealth_opsec.DEFAULT_PLAYGROUND_DIR] if audit_stealth_opsec.DEFAULT_PLAYGROUND_DIR.exists() else []
    report = audit_stealth_opsec.run_audit(repo_root=repo_root, playground_dirs=pg_dirs, check_live=False)
    assert report["ok"] is True, report["findings"]
