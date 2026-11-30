#!/usr/bin/env python3
"""Lightweight cross-fleet Ops & Message Board backed by ~/bucket/ops/."""

from __future__ import annotations

import argparse
import json
import os
import re
import secrets
import socket
import sys
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def utc_now_iso() -> str:
    """Return current UTC timestamp in ISO-8601 seconds format."""
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def utc_stamp_compact() -> str:
    """Return compact UTC timestamp suitable for sortable filenames."""
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def resolve_ops_dir() -> Path:
    """Resolve the Ops Board directory (env override -> mounted ~/bucket/ops -> local fallback)."""
    override = os.environ.get("TESTFORGE_OPS_DIR", "").strip()
    if override:
        return Path(override).expanduser()
    bucket_root = Path.home() / "bucket"
    if os.path.ismount(bucket_root):
        return bucket_root / "ops"
    return Path.home() / ".local" / "share" / "testforge" / "ops"


def is_forbidden_node(node: str) -> bool:
    """Return True if a node name touches the strictly hands-off bolt host."""
    return "bolt" in node.strip().lower()


def _sanitize_name(value: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", value.strip())
    cleaned = cleaned.strip("._-")
    if not cleaned:
        raise ValueError("Identifier cannot be empty")
    return cleaned


def _validate_node(node: str) -> str:
    if is_forbidden_node(node):
        raise ValueError(f"Refusing to touch forbidden hands-off node: {node!r}")
    return _sanitize_name(node)


def _default_thread() -> str:
    cid = os.environ.get("ANTIGRAVITY_CONVERSATION_ID", "").strip()
    return cid[:8] if cid else "manual"


def _ensure_layout(ops_dir: Path) -> tuple[Path, Path]:
    claims_dir = ops_dir / "claims"
    messages_dir = ops_dir / "messages"
    claims_dir.mkdir(parents=True, exist_ok=True)
    messages_dir.mkdir(parents=True, exist_ok=True)
    return claims_dir, messages_dir


def _write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    tmp.replace(path)


def _read_json_dir(directory: Path) -> list[dict[str, Any]]:
    if not directory.is_dir():
        return []
    items: list[dict[str, Any]] = []
    for path in sorted(directory.glob("*.json")):
        if path.name.startswith("."):
            continue
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                items.append(data)
        except Exception:
            continue
    return items


def claim_node(
    ops_dir: Path,
    node: str,
    owner: str,
    note: str = "",
    thread: str = "",
) -> dict[str, Any]:
    """Create or update a claim JSON for a fleet node."""
    safe_node = _validate_node(node)
    claims_dir, _ = _ensure_layout(ops_dir)
    payload = {
        "node": node.strip(),
        "owner": owner.strip(),
        "thread": (thread or _default_thread()).strip(),
        "note": note.strip(),
        "host": socket.gethostname(),
        "updated_at": utc_now_iso(),
    }
    _write_json_atomic(claims_dir / f"{safe_node}.json", payload)
    render_board(ops_dir)
    return payload


def release_node(ops_dir: Path, node: str) -> bool:
    """Remove a claim JSON for a fleet node. Returns True if a claim existed."""
    safe_node = _validate_node(node)
    claims_dir, _ = _ensure_layout(ops_dir)
    target = claims_dir / f"{safe_node}.json"
    existed = target.exists()
    if existed:
        target.unlink()
    render_board(ops_dir)
    return existed


def post_message(
    ops_dir: Path,
    sender: str,
    msg: str,
    recipient: str = "all",
    thread: str = "",
) -> dict[str, Any]:
    """Append a message JSON file under <ops_dir>/messages/."""
    safe_sender = _sanitize_name(sender)
    _, messages_dir = _ensure_layout(ops_dir)
    stamp = utc_stamp_compact()
    rand4 = secrets.token_hex(2)
    payload = {
        "timestamp": utc_now_iso(),
        "from": sender.strip(),
        "to": recipient.strip() or "all",
        "thread": (thread or _default_thread()).strip(),
        "host": socket.gethostname(),
        "msg": msg.strip(),
    }
    filename = f"{stamp}_{os.getpid()}_{rand4}_{safe_sender}.json"
    _write_json_atomic(messages_dir / filename, payload)
    render_board(ops_dir)
    return payload


def read_inbox(
    ops_dir: Path,
    limit: int = 20,
    recipient: str = "",
) -> list[dict[str, Any]]:
    """Return the most recent messages, optionally filtered by recipient."""
    _, messages_dir = _ensure_layout(ops_dir)
    msgs = _read_json_dir(messages_dir)
    if recipient:
        rec = recipient.strip().lower()
        msgs = [m for m in msgs if str(m.get("to", "")).lower() == rec]
    if limit > 0:
        msgs = msgs[-limit:]
    return msgs


def _fetch_active_threads() -> list[dict[str, str]]:
    """Best-effort lookup of active testforge Antigravity threads via ConversationService."""
    ls_addr = os.environ.get("ANTIGRAVITY_LS_ADDRESS", "").strip()
    csrf = os.environ.get("ANTIGRAVITY_CSRF_TOKEN", "").strip()
    proj_id = os.environ.get("ANTIGRAVITY_PROJECT_ID", "").strip()
    if not ls_addr or not csrf:
        return []
    body: dict[str, Any] = {"pageSize": 25, "includeArchived": False}
    if proj_id:
        body["projectId"] = proj_id
    req = urllib.request.Request(
        f"http://{ls_addr}/product.v1.ConversationService/ListConversations",
        data=json.dumps(body).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "Connect-Protocol-Version": "1",
            "x-antigravity-csrf-token": csrf,
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=3.0) as resp:
            data = json.loads(resp.read().decode("utf-8"))
    except Exception:
        return []

    threads: list[dict[str, str]] = []
    for conv in data.get("conversations", []):
        ann = conv.get("annotations", {})
        st = conv.get("state", {})
        title = str(ann.get("title") or st.get("summary") or "(untitled)")
        run_state = str(st.get("runState") or "").replace("RUN_STATE_", "")
        updated = str(st.get("updateTime") or "")[:19]
        pinned = "yes" if ann.get("pinned") else "no"
        threads.append(
            {
                "id": str(conv.get("id", ""))[:8],
                "title": title,
                "state": run_state,
                "pinned": pinned,
                "updated": updated,
            }
        )
    return threads


def _md_cell(value: Any) -> str:
    return str(value).replace("|", "\\|").replace("\n", " ").strip()


def render_board(ops_dir: Path) -> Path:
    """Render <ops_dir>/BOARD.md from claims, recent messages, and active threads."""
    claims_dir, _ = _ensure_layout(ops_dir)
    claims = _read_json_dir(claims_dir)
    messages = read_inbox(ops_dir, limit=20)
    threads = _fetch_active_threads()

    lines: list[str] = [
        "# TestForge Fleet Ops & Message Board",
        "",
        f"- **Updated:** `{utc_now_iso()}`",
        f"- **Ops Dir:** `{ops_dir}`",
        "",
        "## Active Node Claims",
        "",
    ]
    if claims:
        lines.append("| Node | Owner | Thread | Note | Updated (UTC) |")
        lines.append("| :--- | :--- | :--- | :--- | :--- |")
        for c in claims:
            lines.append(
                f"| `{_md_cell(c.get('node', ''))}` "
                f"| {_md_cell(c.get('owner', ''))} "
                f"| `{_md_cell(c.get('thread', ''))}` "
                f"| {_md_cell(c.get('note', ''))} "
                f"| `{_md_cell(c.get('updated_at', ''))}` |"
            )
    else:
        lines.append("_No active node claims._")

    lines.extend(["", "## Recent Messages (last 20)", ""])
    if messages:
        for m in messages:
            ts = _md_cell(m.get("timestamp", ""))
            sender = _md_cell(m.get("from", ""))
            to = _md_cell(m.get("to", "all"))
            thread = _md_cell(m.get("thread", ""))
            text = str(m.get("msg", "")).replace("\n", " ").strip()
            lines.append(f"- `{ts}` **{sender}** (`{thread}`) -> **{to}**: {text}")
    else:
        lines.append("_No messages yet._")

    lines.extend(["", "## Active TestForge Antigravity Threads", ""])
    if threads:
        lines.append("| ID | State | Pinned | Updated (UTC) | Title |")
        lines.append("| :--- | :--- | :--- | :--- | :--- |")
        for t in threads[:15]:
            lines.append(
                f"| `{_md_cell(t['id'])}` "
                f"| {_md_cell(t['state'])} "
                f"| {_md_cell(t['pinned'])} "
                f"| `{_md_cell(t['updated'])}` "
                f"| {_md_cell(t['title'])} |"
            )
    else:
        lines.append("_ConversationService unavailable in current shell context._")

    lines.append("")
    board_path = ops_dir / "BOARD.md"
    tmp_board = ops_dir / f".BOARD.md.{os.getpid()}.tmp"
    tmp_board.write_text("\n".join(lines), encoding="utf-8")
    tmp_board.replace(board_path)
    return board_path


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="TestForge cross-fleet Ops & Message Board CLI")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_claim = sub.add_parser("claim", help="Claim a fleet node")
    p_claim.add_argument("node")
    p_claim.add_argument("--owner", required=True)
    p_claim.add_argument("--note", default="")
    p_claim.add_argument("--thread", default="")

    p_rel = sub.add_parser("release", help="Release a node claim")
    p_rel.add_argument("node")

    p_post = sub.add_parser("post", help="Post a message to the board")
    p_post.add_argument("--from", dest="sender", required=True)
    p_post.add_argument("--to", dest="recipient", default="all")
    p_post.add_argument("--msg", required=True)
    p_post.add_argument("--thread", default="")

    p_inbox = sub.add_parser("inbox", help="Show recent messages")
    p_inbox.add_argument("--limit", type=int, default=20)
    p_inbox.add_argument("--to", dest="recipient", default="")

    sub.add_parser("render", help="Render BOARD.md")

    p_status = sub.add_parser("status", help="Render (unless --no-render) and print BOARD.md")
    p_status.add_argument("--no-render", action="store_true")

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    ops_dir = resolve_ops_dir()

    try:
        if args.cmd == "claim":
            res = claim_node(ops_dir, args.node, args.owner, note=args.note, thread=args.thread)
            print(json.dumps(res))
        elif args.cmd == "release":
            existed = release_node(ops_dir, args.node)
            print(f"released {args.node} (existed={existed})")
        elif args.cmd == "post":
            res = post_message(ops_dir, args.sender, args.msg, recipient=args.recipient, thread=args.thread)
            print(json.dumps(res))
        elif args.cmd == "inbox":
            msgs = read_inbox(ops_dir, limit=args.limit, recipient=args.recipient)
            if not msgs:
                print("(inbox empty)")
            for m in msgs:
                ts = m.get("timestamp", "")
                sender = m.get("from", "")
                to = m.get("to", "all")
                thread = m.get("thread", "")
                text = m.get("msg", "")
                print(f"[{ts}] {sender} ({thread}) -> {to}: {text}")
        elif args.cmd == "render":
            board = render_board(ops_dir)
            print(str(board))
        elif args.cmd == "status":
            board = ops_dir / "BOARD.md"
            if not args.no_render or not board.exists():
                board = render_board(ops_dir)
            print(board.read_text(encoding="utf-8"), end="")
    except ValueError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
