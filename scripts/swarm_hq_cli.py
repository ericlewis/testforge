#!/usr/bin/env python3
"""CLI bridge for TestForge Swarm HQ: live roster status, founder_inbox.jsonl directives, and webhook alerts."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from testforge.box.swarm_hq import SwarmHQService


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="TestForge Swarm HQ CLI (status, founder inbox, webhook alerts)")
    p.add_argument("--box-dir", default=".testforge_box", help="Workbench box data directory")
    p.add_argument("--ops-dir", default=None, help="Override ~/bucket/ops directory")
    p.add_argument("--inbox", default=None, help="Override founder_inbox.jsonl path")
    p.add_argument("--board", default=None, help="Override swarm_board.jsonl path")
    sub = p.add_subparsers(dest="cmd", required=True)

    s_status = sub.add_parser("status", help="Print live Swarm HQ snapshot JSON")
    s_status.add_argument("--since", type=int, default=0)
    s_status.add_argument("--agent", default=None)
    s_status.add_argument("--limit", type=int, default=50)

    s_in_list = sub.add_parser("inbox-list", help="List founder_inbox.jsonl directives")
    s_in_list.add_argument("--status", default=None, choices=["pending", "acknowledged", "resolved"])
    s_in_list.add_argument("--to", default=None)
    s_in_list.add_argument("--limit", type=int, default=50)

    s_in_add = sub.add_parser("inbox-add", help="Append a Founder directive to founder_inbox.jsonl")
    s_in_add.add_argument("--to", default="coordinator")
    s_in_add.add_argument("--priority", default="normal", choices=["low", "normal", "high", "urgent"])
    s_in_add.add_argument("--from", dest="sender", default="founder")
    s_in_add.add_argument("--tag", action="append", default=[])
    s_in_add.add_argument("--msg", required=True)

    s_in_ack = sub.add_parser("inbox-ack", help="Acknowledge or resolve a Founder inbox directive")
    s_in_ack.add_argument("--id", required=True)
    s_in_ack.add_argument("--status", default="acknowledged", choices=["pending", "acknowledged", "resolved"])
    s_in_ack.add_argument("--actor", default="coordinator")
    s_in_ack.add_argument("--note", default="")

    s_ev = sub.add_parser("event", help="Record a swarm board event into swarm_board.jsonl")
    s_ev.add_argument("--agent", required=True)
    s_ev.add_argument("--text", required=True)
    s_ev.add_argument("--focus", default="")
    s_ev.add_argument("--state", default="")
    s_ev.add_argument("--no-notify", action="store_true")

    s_al = sub.add_parser("alert", help="Dispatch a Slack/Discord/Telegram/ntfy webhook alert")
    s_al.add_argument("--title", required=True)
    s_al.add_argument("--msg", required=True)
    s_al.add_argument("--severity", default="info", choices=["info", "done", "handoff", "warning", "alert", "critical"])
    s_al.add_argument("--agent", default="coordinator")
    s_al.add_argument("--channels", default="", help="Comma-separated subset of slack,discord,telegram,ntfy")
    s_al.add_argument("--dry-run", action="store_true")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    svc = SwarmHQService(
        Path(args.box_dir),
        ops_dir=args.ops_dir,
        board_path=args.board,
        inbox_path=args.inbox,
    )
    if args.cmd == "status":
        out = svc.snapshot(since=args.since, agent=args.agent, limit=args.limit)
    elif args.cmd == "inbox-list":
        out = {
            "inbox": svc.inbox.list_messages(status=args.status, to=args.to, limit=args.limit),
            "pending_count": svc.inbox.pending_count(),
            "inbox_path": str(svc.inbox.path),
        }
    elif args.cmd == "inbox-add":
        out = svc.inbox.append(args.msg, to=args.to, priority=args.priority, sender=args.sender, tags=args.tag)
    elif args.cmd == "inbox-ack":
        out = svc.inbox.acknowledge(args.id, status=args.status, actor=args.actor, note=args.note)
    elif args.cmd == "event":
        out = svc.record_event(
            args.agent,
            args.text,
            focus=args.focus or None,
            state=args.state or None,
            notify_webhooks=not args.no_notify,
        )
    elif args.cmd == "alert":
        ch = [c.strip() for c in args.channels.split(",") if c.strip()] or None
        out = svc.alerter.dispatch(
            args.title,
            args.msg,
            severity=args.severity,
            agent=args.agent,
            channels=ch,
            dry_run=args.dry_run,
            dedup_key="",
        )
    else:
        raise ValueError(f"Unknown command: {args.cmd}")
    print(json.dumps(out, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
