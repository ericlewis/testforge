#!/usr/bin/env python3
"""CLI for Herb Native Linear Agents (`actor=app`): activities, delegation, approvals, mode fence, and runner daemon."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import signal
import sys
import uuid
from pathlib import Path
from typing import Any

_SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from testforge.linear_agent.linear_api import BridgeClient, LinearGraphQLClient
from testforge.linear_agent.runner import LinearAgentRunner, RunnerConfig
from testforge.linear_agent.security import (
    ERIC_LINEAR_USER_ID,
    parse_env_file,
    scrub_secrets,
    sign_approval_token,
)
from testforge.linear_agent.store import DEFAULT_DB_PATH, LinearSessionStore

DEFAULT_SECRETS_ENV = Path.home() / ".config" / "testforge" / "secrets.env"
DEFAULT_BRIDGE_URL = "https://linear-agents.ericlewis.ai"
DEFAULT_APPS_REGISTRY = Path.home() / ".config" / "testforge" / "linear_apps.json"


def _load_runtime_env(secrets_env: Path) -> dict[str, str]:
    merged = parse_env_file(secrets_env)
    for key, val in os.environ.items():
        if val:
            merged[key] = val
    return merged


def _resolve_bridge(args: argparse.Namespace, env: dict[str, str]) -> BridgeClient:
    bridge_url = args.bridge_url or env.get("LINEAR_BRIDGE_URL") or DEFAULT_BRIDGE_URL
    bridge_token = args.bridge_token or env.get("HUB_BRIDGE_TOKEN") or ""
    if not bridge_token:
        raise SystemExit("HUB_BRIDGE_TOKEN missing (set env or run scripts/linear_agent_ctl.sh ensure-secrets)")
    return BridgeClient(bridge_url, bridge_token)


def _resolve_delegate_user_id(target_slug: str, registry_path: Path) -> str:
    if registry_path.is_file():
        data = json.loads(registry_path.read_text(encoding="utf-8"))
        apps = data.get("apps") if isinstance(data, dict) else None
        if isinstance(apps, dict) and isinstance(apps.get(target_slug), dict):
            app_user_id = apps[target_slug].get("app_user_id") or apps[target_slug].get("delegate_id")
            if app_user_id:
                return str(app_user_id)
    raise SystemExit(
        f"No app_user_id/delegate_id found for {target_slug!r} in {registry_path}; "
        "complete OAuth install (/oauth/install/<slug>) or pass --delegate-id."
    )


async def _cmd_activity(args: argparse.Namespace, env: dict[str, str]) -> int:
    bridge = _resolve_bridge(args, env)
    linear = LinearGraphQLClient(bridge_client=bridge)
    if args.command == "thought":
        res = await linear.emit_thought(
            app_slug=args.app,
            agent_session_id=args.session,
            body=args.body,
            ephemeral=args.ephemeral,
        )
    elif args.command == "action":
        res = await linear.emit_action(
            app_slug=args.app,
            agent_session_id=args.session,
            action=args.action_name,
            parameter=args.parameter,
            result=args.result,
        )
    elif args.command == "response":
        res = await linear.emit_response(
            app_slug=args.app,
            agent_session_id=args.session,
            body=args.body,
        )
    elif args.command == "elicit":
        options = json.loads(args.options_json)
        if not isinstance(options, list):
            raise SystemExit("--options-json must decode to a JSON list of {label, value} dicts")
        res = await linear.emit_elicitation(
            app_slug=args.app,
            agent_session_id=args.session,
            body=args.body,
            options=options,
            signal=args.signal,
        )
    elif args.command == "comment":
        res = await linear.create_comment(
            app_slug=args.app,
            issue_id=args.issue,
            body=args.body,
            parent_id=args.parent_id,
        )
    elif args.command == "delegate":
        delegate_id = args.delegate_id or _resolve_delegate_user_id(args.to, Path(args.registry))
        res = await linear.delegate_issue(
            app_slug=args.app,
            issue_id=args.issue,
            delegate_id=delegate_id,
            brief=args.brief,
            sub_issue_title=args.sub_issue_title,
            team_id=args.team_id,
        )
    else:
        raise SystemExit(f"Unsupported command: {args.command}")
    print(json.dumps(res, indent=2))
    return 0


def _cmd_mint_approval(args: argparse.Namespace, env: dict[str, str]) -> int:
    signing_secret = args.signing_secret or env.get("APPROVAL_SIGNING_SECRET") or ""
    if not signing_secret:
        raise SystemExit("APPROVAL_SIGNING_SECRET missing; cannot mint signed founder approval")
    store = LinearSessionStore(args.db_path)
    approval_id = args.approval_id or f"apr-{uuid.uuid4().hex[:12]}"
    created = store.create_approval(
        approval_id=approval_id,
        issue_id=args.issue,
        agent_session_id=args.session,
        app_slug=args.app,
        action_type=args.action_type,
        max_budget_usd=args.max_budget_usd,
        target_scope=args.target_scope,
        ttl_seconds=args.ttl_seconds,
        mint_source=args.mint_source,
        signing_secret=signing_secret,
    )
    select_option_value = json.dumps(
        {
            "approval_id": created["approval_id"],
            "nonce": created["nonce"],
            "approval_sig": created["mint_sig"],
            "issue_id": created["issue_id"],
            "action_type": created["action_type"],
            "requested_cost_usd": created["max_budget_usd"],
            "target_scope": created["target_scope"],
        },
        separators=(",", ":"),
    )
    print(
        json.dumps(
            {
                "approval": created,
                "elicitation_option": {
                    "label": f"Approve {created['action_type']} (<= ${created['max_budget_usd']:.2f})",
                    "value": select_option_value,
                },
            },
            indent=2,
        )
    )
    return 0


def _cmd_consume_approval(args: argparse.Namespace, env: dict[str, str]) -> int:
    signing_secret = args.signing_secret or env.get("APPROVAL_SIGNING_SECRET") or ""
    store = LinearSessionStore(args.db_path)
    sig = args.approval_sig
    if not sig and signing_secret and args.nonce:
        sig = sign_approval_token(
            signing_secret,
            approval_id=args.approval_id,
            issue_id=args.issue,
            action_type=args.action_type,
            max_budget_usd=args.max_budget_usd if args.max_budget_usd is not None else args.cost_usd,
            target_scope=args.target_scope,
            nonce=args.nonce,
        )
    consumed = store.consume_approval(
        args.approval_id,
        actor_user_id=args.actor_user_id,
        issue_id=args.issue,
        action_type=args.action_type,
        requested_cost_usd=args.cost_usd,
        target_scope=args.target_scope,
        signing_secret=signing_secret or None,
        approval_sig=sig,
        cumulative_cap_usd=args.cumulative_cap_usd,
    )
    print(json.dumps(consumed, indent=2))
    return 0


async def _cmd_mode(args: argparse.Namespace, env: dict[str, str]) -> int:
    bridge = _resolve_bridge(args, env)
    if args.mode_action == "get":
        res = await bridge.get_mode()
    else:
        issues = [i.strip() for i in args.canary_issues.split(",") if i.strip()] if args.canary_issues else None
        label = args.canary_label.strip() or None
        res = await bridge.set_mode(args.execution_mode, canary_issues=issues, canary_label=label)
    print(json.dumps(res, indent=2))
    return 0


async def _cmd_run(args: argparse.Namespace, env: dict[str, str]) -> int:
    bridge_url = args.bridge_url or env.get("LINEAR_BRIDGE_URL") or DEFAULT_BRIDGE_URL
    bridge_token = args.bridge_token or env.get("HUB_BRIDGE_TOKEN") or ""
    if not bridge_token:
        raise SystemExit("HUB_BRIDGE_TOKEN missing; cannot connect to Cloudflare Bridge DO")

    dry_env = env.get("HERB_LINEAR_M1_DRY_ACTIONS", "1").strip().lower() not in {"0", "false", "no", "off"}
    m1_dry = dry_env if args.m1_disable_side_effects is None else bool(args.m1_disable_side_effects)

    cfg = RunnerConfig(
        bridge_url=bridge_url,
        bridge_token=bridge_token,
        repo_dir=Path(args.repo_dir).resolve(),
        runner_root=Path(args.runner_root).resolve() if args.runner_root else None,
        db_path=Path(args.db_path),
        agy_bin=args.agy_bin,
        max_app_concurrency=args.max_app_concurrency,
        print_timeout_s=args.print_timeout,
        inactivity_timeout_s=args.inactivity_timeout,
        keepalive_interval_s=args.keepalive_interval,
        heartbeat_interval_s=args.heartbeat_interval,
        pull_interval_s=args.pull_interval,
        approval_signing_secret=env.get("APPROVAL_SIGNING_SECRET") or None,
        m1_disable_side_effects=m1_dry,
    )
    runner = LinearAgentRunner(cfg)

    loop = asyncio.get_running_loop()
    for sig_num in (signal.SIGINT, signal.SIGTERM):
        try:
            loop.add_signal_handler(sig_num, runner.stop)
        except NotImplementedError:
            pass

    await runner.run_forever()
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="TestForge Native Linear Agents CLI")
    parser.add_argument("--secrets-env", type=Path, default=DEFAULT_SECRETS_ENV)
    parser.add_argument("--bridge-url", default="")
    parser.add_argument("--bridge-token", default="")
    parser.add_argument("--db-path", type=Path, default=DEFAULT_DB_PATH)
    sub = parser.add_subparsers(dest="command", required=True)

    p_th = sub.add_parser("thought", help="Emit agent thought activity")
    p_th.add_argument("--app", required=True)
    p_th.add_argument("--session", required=True)
    p_th.add_argument("--body", required=True)
    p_th.add_argument("--ephemeral", action="store_true")

    p_act = sub.add_parser("action", help="Emit agent action activity")
    p_act.add_argument("--app", required=True)
    p_act.add_argument("--session", required=True)
    p_act.add_argument("--action", dest="action_name", required=True)
    p_act.add_argument("--parameter", required=True)
    p_act.add_argument("--result", default=None)

    p_resp = sub.add_parser("response", help="Emit final agent response activity")
    p_resp.add_argument("--app", required=True)
    p_resp.add_argument("--session", required=True)
    p_resp.add_argument("--body", required=True)

    p_el = sub.add_parser("elicit", help="Emit interactive founder selection elicitation")
    p_el.add_argument("--app", required=True)
    p_el.add_argument("--session", required=True)
    p_el.add_argument("--body", required=True)
    p_el.add_argument("--options-json", required=True)
    p_el.add_argument("--signal", default="select")

    p_com = sub.add_parser("comment", help="Post Linear issue comment as app actor")
    p_com.add_argument("--app", required=True)
    p_com.add_argument("--issue", required=True)
    p_com.add_argument("--body", required=True)
    p_com.add_argument("--parent-id", default=None)

    p_del = sub.add_parser("delegate", help="Delegate an issue or spawn a delegated sub-issue")
    p_del.add_argument("--app", required=True, help="Caller app slug")
    p_del.add_argument("--to", required=True, help="Target app slug (chief/science/ops/gtm)")
    p_del.add_argument("--issue", required=True)
    p_del.add_argument("--brief", required=True)
    p_del.add_argument("--sub-issue-title", default=None)
    p_del.add_argument("--team-id", default=None)
    p_del.add_argument("--delegate-id", default=None)
    p_del.add_argument("--registry", type=Path, default=DEFAULT_APPS_REGISTRY)

    p_mint = sub.add_parser("mint-approval", help="Founder CLI-only signed approval minting")
    p_mint.add_argument("--approval-id", default="")
    p_mint.add_argument("--issue", required=True)
    p_mint.add_argument("--session", required=True)
    p_mint.add_argument("--app", required=True)
    p_mint.add_argument("--action-type", required=True)
    p_mint.add_argument("--max-budget-usd", type=float, required=True)
    p_mint.add_argument("--target-scope", required=True)
    p_mint.add_argument("--ttl-seconds", type=int, default=1800)
    p_mint.add_argument("--mint-source", default="founder_cli", choices=["founder_cli"])
    p_mint.add_argument("--signing-secret", default="")

    p_con = sub.add_parser("consume-approval", help="Consume a founder-signed single-use approval")
    p_con.add_argument("--approval-id", required=True)
    p_con.add_argument("--actor-user-id", default=ERIC_LINEAR_USER_ID)
    p_con.add_argument("--issue", required=True)
    p_con.add_argument("--action-type", required=True)
    p_con.add_argument("--cost-usd", type=float, required=True)
    p_con.add_argument("--max-budget-usd", type=float, default=None)
    p_con.add_argument("--target-scope", required=True)
    p_con.add_argument("--nonce", default="")
    p_con.add_argument("--approval-sig", default=None)
    p_con.add_argument("--cumulative-cap-usd", type=float, default=None)
    p_con.add_argument("--signing-secret", default="")

    p_mode = sub.add_parser("mode", help="Inspect or switch bridge execution_mode fence")
    p_mode.add_argument("mode_action", choices=["get", "set"])
    p_mode.add_argument("--execution-mode", choices=["legacy_mcp", "native_canary", "native_full"], default="native_full")
    p_mode.add_argument("--canary-issues", default="")
    p_mode.add_argument("--canary-label", default="")

    p_run = sub.add_parser("run", help="Run the persistent Hub Linear Agent daemon")
    p_run.add_argument(
        "--repo-dir",
        type=Path,
        default=Path.home() / "linear-agent-workspaces" / "repo",
        help="Agent-writable workspace checkout (must be disjoint from privileged runner checkout)",
    )
    p_run.add_argument(
        "--runner-root",
        type=Path,
        default=Path(__file__).resolve().parents[1],
        help="Immutable privileged runner checkout root",
    )
    p_run.add_argument(
        "--m1-disable-side-effects",
        dest="m1_disable_side_effects",
        action="store_true",
        default=None,
        help="Disable real external side effects in M1 canary (default-safe; dummy gateway responses only)",
    )
    p_run.add_argument(
        "--m1-enable-side-effects",
        dest="m1_disable_side_effects",
        action="store_false",
        help="Explicitly enable live external side-effect handlers after M1 gate approval",
    )
    p_run.add_argument("--agy-bin", default="/home/ericlewis777_gmail_com/.local/bin/agy")
    p_run.add_argument("--max-app-concurrency", type=int, default=2)
    p_run.add_argument("--print-timeout", type=int, default=1800)
    p_run.add_argument("--inactivity-timeout", type=float, default=1800.0)
    p_run.add_argument("--keepalive-interval", type=float, default=600.0)
    p_run.add_argument("--heartbeat-interval", type=float, default=30.0)
    p_run.add_argument("--pull-interval", type=float, default=20.0)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    env = _load_runtime_env(args.secrets_env)
    try:
        if args.command == "mint-approval":
            return _cmd_mint_approval(args, env)
        if args.command == "consume-approval":
            return _cmd_consume_approval(args, env)
        if args.command == "mode":
            return asyncio.run(_cmd_mode(args, env))
        if args.command == "run":
            return asyncio.run(_cmd_run(args, env))
        return asyncio.run(_cmd_activity(args, env))
    except Exception as exc:
        print(f"error: {scrub_secrets(str(exc))}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
