#!/usr/bin/env python3
"""Live Telemetry & Alert Bridge for TestForge Swarm HQ.

Tails:
  1. Shared Ops Board (`~/bucket/ops/claims/*.json` & `messages/*.json`) — strictly filtering
     hands-off `bolt*` nodes and external `kfih4amf4z50hf` per AGENTS.md.
  2. Founder Inbox (`founder_inbox.jsonl`) — surfaces new pending Founder directives.
  3. GitHub Actions CI runs (optional via `gh run list --json`) — surfaces completed/failed runs
     for TestForge & Herb Playground.
  4. Spend/Node threshold guardrails — flags active Vast burn rate if above `--burn-alert-usd-hr`.

Emits deduplicated delta events via `POST /api/swarm/events` (or directly into `SwarmHQService`
when `--local-box-dir` is used), persisting seen watermarks in `--state-file` so `--once` or
recurring `--interval` polls never spam duplicate alerts.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Callable

from testforge.box.swarm_hq import (
    FounderInbox,
    SwarmHQService,
    resolve_ops_dir,
    utc_now_iso,
)

FORBIDDEN_TOKENS = ("bolt", "kfih4amf4z50hf")
_VAST_BURN_RE = re.compile(r"(?<![-\u2212])\$([0-9]+(?:\.[0-9]+)?)\s*/\s*hr", re.IGNORECASE)
_SECRET_LIKE_RE = re.compile(
    r"(?:hf_[A-Za-z0-9]{10,}|ghp_[A-Za-z0-9]{10,}|xox[baprs]-[A-Za-z0-9-]{10,}|Bearer\s+[A-Za-z0-9._-]{10,})",
    re.IGNORECASE,
)

DEFAULT_CI_WATCHES: tuple[tuple[str, str], ...] = (
    ("ericlewis/typesafe-playground", "Checks"),
    ("ericlewis/typesafe-playground", "Build & Push Herb Playground Image"),
)

CiRunnerFn = Callable[[str, int], list[dict[str, Any]]]
PostEventFn = Callable[[dict[str, Any]], dict[str, Any]]


def is_forbidden_text(value: str) -> bool:
    low = str(value or "").strip().lower()
    return any(tok in low for tok in FORBIDDEN_TOKENS)


def redact_secrets(text: str) -> str:
    return _SECRET_LIKE_RE.sub("[REDACTED]", str(text or ""))


def _load_state(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {"seen_ops_messages": [], "known_claims": {}, "seen_inbox_ids": [], "seen_ci_runs": {}, "last_burn_alert": None}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            return {
                "seen_ops_messages": list(data.get("seen_ops_messages") or []),
                "known_claims": dict(data.get("known_claims") or {}),
                "seen_inbox_ids": list(data.get("seen_inbox_ids") or []),
                "seen_ci_runs": dict(data.get("seen_ci_runs") or {}),
                "last_burn_alert": data.get("last_burn_alert"),
            }
    except Exception:
        pass
    return {"seen_ops_messages": [], "known_claims": {}, "seen_inbox_ids": [], "seen_ci_runs": {}, "last_burn_alert": None}


def _save_state_atomic(path: Path, state: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    # Cap seen lists so state file stays bounded
    state["seen_ops_messages"] = list(state.get("seen_ops_messages") or [])[-500:]
    state["seen_inbox_ids"] = list(state.get("seen_inbox_ids") or [])[-500:]
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(state, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    tmp.replace(path)


def default_gh_ci_runner(repo: str, limit: int = 5) -> list[dict[str, Any]]:
    cmd = [
        "gh",
        "run",
        "list",
        "--repo",
        repo,
        "--limit",
        str(limit),
        "--json",
        "databaseId,workflowName,status,conclusion,headBranch,displayTitle,updatedAt",
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=12, check=False)
    if proc.returncode != 0 or not proc.stdout.strip():
        return []
    try:
        rows = json.loads(proc.stdout)
        return rows if isinstance(rows, list) else []
    except json.JSONDecodeError:
        return []


def post_event_http(workbench_url: str, event_payload: dict[str, Any], timeout: float = 8.0) -> dict[str, Any]:
    base = workbench_url.rstrip("/")
    req = urllib.request.Request(
        f"{base}/api/swarm/events",
        data=json.dumps(event_payload, ensure_ascii=False).encode("utf-8"),
        headers={"Content-Type": "application/json", "Accept": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def collect_delta_events(
    *,
    ops_dir: Path,
    inbox_path: Path,
    state: dict[str, Any],
    ci_repos: list[str] | None = None,
    ci_runner: CiRunnerFn | None = None,
    burn_alert_usd_hr: float = 25.0,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Scan ops_dir, founder_inbox.jsonl, and CI runs; return (new_events, updated_state)."""
    events: list[dict[str, Any]] = []
    seen_msgs = set(state.get("seen_ops_messages") or [])
    known_claims: dict[str, dict[str, str]] = dict(state.get("known_claims") or {})
    seen_inbox = set(state.get("seen_inbox_ids") or [])
    seen_ci: dict[str, str] = dict(state.get("seen_ci_runs") or {})
    last_burn_alert = state.get("last_burn_alert")

    # 1. Ops Board claims delta (strictly filtering bolt* & kfih4amf4z50hf)
    claims_dir = ops_dir / "claims"
    current_claims: dict[str, dict[str, str]] = {}
    if claims_dir.is_dir():
        for p in sorted(claims_dir.glob("*.json")):
            if p.name.startswith(".") or is_forbidden_text(p.stem):
                continue
            try:
                c = json.loads(p.read_text(encoding="utf-8"))
            except Exception:
                continue
            if not isinstance(c, dict):
                continue
            node = str(c.get("node") or p.stem).strip()
            owner = str(c.get("owner") or "unknown").strip()
            note = redact_secrets(str(c.get("note") or "").strip())
            if not node or is_forbidden_text(node) or is_forbidden_text(note):
                continue
            current_claims[node] = {"owner": owner, "note": note, "updated_at": str(c.get("updated_at") or "")}

    for node, meta in sorted(current_claims.items()):
        prev = known_claims.get(node)
        if prev is None or prev.get("owner") != meta["owner"] or prev.get("note") != meta["note"]:
            events.append(
                {
                    "agent": meta["owner"].lower() if meta["owner"].lower().startswith(("vp-", "svp-")) else "coordinator",
                    "text": f"Ops claim `{node}` -> `{meta['owner']}`: {meta['note'] or 'active'}",
                    "focus": f"Node {node}",
                    "severity": "info",
                    "tags": ["ops-claim", node],
                    "notify_webhooks": False,
                }
            )
    for node, prev in sorted(known_claims.items()):
        if node not in current_claims:
            events.append(
                {
                    "agent": prev.get("owner", "coordinator").lower()
                    if str(prev.get("owner", "")).lower().startswith(("vp-", "svp-"))
                    else "coordinator",
                    "text": f"Ops node `{node}` RELEASED (was `{prev.get('owner', 'unknown')}`).",
                    "focus": f"Released {node}",
                    "severity": "info",
                    "tags": ["ops-release", node],
                    "notify_webhooks": False,
                }
            )
    known_claims = current_claims

    # 2. Ops Board messages + Vast burn threshold guardrail
    msg_dir = ops_dir / "messages"
    latest_burn: float | None = None
    if msg_dir.is_dir():
        for p in sorted(msg_dir.glob("*.json")):
            if p.name.startswith("."):
                continue
            try:
                m = json.loads(p.read_text(encoding="utf-8"))
            except Exception:
                continue
            if not isinstance(m, dict):
                continue
            raw_msg = redact_secrets(str(m.get("msg") or "").strip())
            matches = list(_VAST_BURN_RE.finditer(raw_msg))
            if matches:
                try:
                    latest_burn = float(matches[-1].group(1))
                except ValueError:
                    pass
            if p.name in seen_msgs or not raw_msg:
                continue
            seen_msgs.add(p.name)
            sender = str(m.get("from") or "ops-hq").strip().lower()
            agent = "coordinator" if sender in ("ceo", "ops-hq") else sender
            events.append(
                {
                    "agent": agent,
                    "text": raw_msg,
                    "timestamp": str(m.get("timestamp") or utc_now_iso()),
                    "tags": ["ops-board"],
                    "notify_webhooks": True,
                }
            )

    if latest_burn is not None and latest_burn >= burn_alert_usd_hr and last_burn_alert != latest_burn:
        last_burn_alert = latest_burn
        events.append(
            {
                "agent": "coordinator",
                "text": f"ALERT: Active Vast GPU burn rate `${latest_burn:.2f}/hr` exceeds threshold `${burn_alert_usd_hr:.2f}/hr`.",
                "severity": "alert",
                "tags": ["spend-guardrail", "vast"],
                "notify_webhooks": True,
            }
        )

    # 3. Founder Inbox pending directives delta
    if inbox_path.is_file():
        inbox = FounderInbox(inbox_path)
        for item in inbox.list_messages(status="pending", limit=100):
            mid = str(item.get("id") or "")
            if not mid or mid in seen_inbox:
                continue
            seen_inbox.add(mid)
            prio = str(item.get("priority") or "normal").lower()
            target = str(item.get("to") or "coordinator")
            msg_txt = redact_secrets(str(item.get("message") or ""))
            events.append(
                {
                    "agent": "founder",
                    "text": f"@{target} [founder:{prio}] {msg_txt}",
                    "severity": "critical" if prio == "urgent" else ("alert" if prio == "high" else "handoff"),
                    "tags": ["founder-inbox", prio],
                    "notify_webhooks": prio in ("high", "urgent"),
                }
            )

    # 4. GitHub Actions CI run completion / failure delta
    if ci_repos and ci_runner is not None:
        for repo in ci_repos:
            for run in ci_runner(repo, 6):
                run_id = str(run.get("databaseId") or "")
                status = str(run.get("status") or "").lower()
                conclusion = str(run.get("conclusion") or "").lower()
                wf = str(run.get("workflowName") or "CI")
                title = redact_secrets(str(run.get("displayTitle") or ""))
                if not run_id or status != "completed":
                    continue
                sig = f"{status}:{conclusion}"
                if seen_ci.get(run_id) == sig:
                    continue
                seen_ci[run_id] = sig
                sev = "alert" if conclusion in ("failure", "timed_out") else ("done" if conclusion == "success" else "info")
                events.append(
                    {
                        "agent": "vp-product" if "playground" in repo else "vp-serving",
                        "text": f"CI `{repo}` / `{wf}` (`{run_id}`) {conclusion.upper()}: {title}",
                        "severity": sev,
                        "tags": ["ci", conclusion or status],
                        "notify_webhooks": conclusion in ("failure", "timed_out", "success"),
                    }
                )

    next_state = {
        "seen_ops_messages": sorted(seen_msgs),
        "known_claims": known_claims,
        "seen_inbox_ids": sorted(seen_inbox),
        "seen_ci_runs": seen_ci,
        "last_burn_alert": last_burn_alert,
    }
    return events, next_state


def run_bridge_once(
    *,
    ops_dir: Path,
    inbox_path: Path,
    state_file: Path,
    post_fn: PostEventFn | None = None,
    ci_repos: list[str] | None = None,
    ci_runner: CiRunnerFn | None = None,
    burn_alert_usd_hr: float = 25.0,
    dry_run: bool = False,
) -> dict[str, Any]:
    prev_state = _load_state(state_file)
    events, next_state = collect_delta_events(
        ops_dir=ops_dir,
        inbox_path=inbox_path,
        state=prev_state,
        ci_repos=ci_repos,
        ci_runner=ci_runner,
        burn_alert_usd_hr=burn_alert_usd_hr,
    )
    dispatched: list[dict[str, Any]] = []
    errors: list[str] = []
    if not dry_run and post_fn is not None:
        for ev in events:
            try:
                dispatched.append(post_fn(ev))
            except Exception as exc:
                errors.append(str(exc)[:200])
        if not errors:
            _save_state_atomic(state_file, next_state)
    return {
        "timestamp": utc_now_iso(),
        "dry_run": dry_run,
        "delta_count": len(events),
        "dispatched_count": len(dispatched),
        "error_count": len(errors),
        "errors": errors,
        "events": events,
    }


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Swarm HQ Live Telemetry & Alert Bridge")
    p.add_argument("--ops-dir", default=None, help="Override ~/bucket/ops directory")
    p.add_argument("--inbox", default=None, help="Override founder_inbox.jsonl path")
    p.add_argument("--state-file", default=".testforge_box/swarm_bridge_state.json", help="Watermark state file")
    p.add_argument("--workbench-url", default="http://127.0.0.1:8765", help="Workbench base URL for POST /api/swarm/events")
    p.add_argument("--local-box-dir", default=None, help="Write directly to local SwarmHQService instead of HTTP")
    p.add_argument("--ci-repo", action="append", default=[], help="GitHub repo(s) to watch via gh CLI (repeatable)")
    p.add_argument("--skip-ci", action="store_true", help="Disable GitHub Actions CI polling")
    p.add_argument("--burn-alert-usd-hr", type=float, default=25.0, help="Alert threshold for active Vast $/hr")
    p.add_argument("--once", action="store_true", help="Run one sync cycle and exit")
    p.add_argument("--interval", type=float, default=15.0, help="Poll interval seconds in daemon mode")
    p.add_argument("--dry-run", action="store_true", help="Print delta events without posting or updating state")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    ops_dir = resolve_ops_dir(args.ops_dir)
    inbox_path = Path(args.inbox).expanduser() if args.inbox else (ops_dir / "founder_inbox.jsonl")
    state_file = Path(args.state_file).expanduser()
    ci_repos = [] if args.skip_ci else (args.ci_repo or ["ericlewis/typesafe-playground"])
    ci_runner = None if args.skip_ci else default_gh_ci_runner

    if args.local_box_dir:
        svc = SwarmHQService(Path(args.local_box_dir), ops_dir=ops_dir, inbox_path=inbox_path)
        post_fn: PostEventFn = lambda ev: svc.record_event(
            agent=str(ev["agent"]),
            text=str(ev["text"]),
            timestamp=ev.get("timestamp"),
            focus=ev.get("focus"),
            severity=ev.get("severity"),
            tags=ev.get("tags"),
            notify_webhooks=bool(ev.get("notify_webhooks", True)),
        )
    else:
        post_fn = lambda ev: post_event_http(args.workbench_url, ev)

    while True:
        report = run_bridge_once(
            ops_dir=ops_dir,
            inbox_path=inbox_path,
            state_file=state_file,
            post_fn=post_fn,
            ci_repos=ci_repos,
            ci_runner=ci_runner,
            burn_alert_usd_hr=args.burn_alert_usd_hr,
            dry_run=args.dry_run,
        )
        print(json.dumps(report, indent=2, ensure_ascii=False))
        if args.once:
            return 1 if report["error_count"] > 0 else 0
        time.sleep(max(2.0, args.interval))


if __name__ == "__main__":
    raise SystemExit(main())
