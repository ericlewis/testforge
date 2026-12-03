#!/usr/bin/env python3
"""Hub-local transactional SQLite fleet lease manager + read-only ~/bucket/ops/BOARD.md snapshot."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import secrets
import socket
import sys
import tempfile
import threading
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

_SRC_DIR = Path(__file__).resolve().parent.parent / "src"
if _SRC_DIR.is_dir() and str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from testforge.ops.leases import (
    DEFAULT_TTL_SECONDS,
    HubLeaseClient,
    HubLeaseServer,
    HubLeaseStore,
    LeaseConflictError,
    LeaseError,
    LeaseOwnershipError,
    LeasePartitionError,
    StaleLeaseError,
    resolve_bucket_ops_dir,
)

_MSG_SEQ_LOCK = threading.Lock()
_LAST_MSG_NS = 0
_MSG_SEQ = 0


def utc_now_iso() -> str:
    """Return current UTC timestamp in ISO-8601 seconds format."""
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def utc_stamp_compact() -> str:
    """Return compact UTC timestamp suitable for sortable filenames."""
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def resolve_ops_dir(*, allow_unmounted: bool = False) -> Path:
    """Resolve the Ops Board directory (env override -> mounted ~/bucket/ops -> fail closed)."""
    allow_env = os.environ.get("TESTFORGE_OPS_ALLOW_UNMOUNTED", "").strip().lower() in {
        "1",
        "true",
        "yes",
    }
    return resolve_bucket_ops_dir(allow_unmounted=allow_unmounted or allow_env)


def _resolve_lease_db(ops_dir: Path | None = None, lease_db: Path | str | None = None) -> Path:
    """Resolve authoritative hub-local ext4 SQLite DB path (never inside ~/bucket)."""
    if lease_db is not None and str(lease_db).strip():
        return Path(lease_db).expanduser()
    env_db = os.environ.get("TESTFORGE_LEASE_DB", "").strip()
    if env_db:
        return Path(env_db).expanduser()
    if ops_dir is not None:
        hub_bucket_ops = (Path.home() / "bucket" / "ops").resolve()
        if ops_dir.expanduser().resolve() != hub_bucket_ops:
            digest = hashlib.sha256(str(ops_dir.expanduser().resolve()).encode("utf-8")).hexdigest()[:16]
            return Path(tempfile.gettempdir()) / "testforge_ops_leases" / f"{digest}.sqlite"
    return Path.home() / ".local" / "share" / "testforge" / "fleet_leases.sqlite"


def _resolve_authority(
    ops_dir: Path | None = None,
    *,
    lease_db: Path | str | None = None,
    hub_url: str | None = None,
    auth_token: str | None = None,
) -> tuple[HubLeaseStore | None, HubLeaseClient | None]:
    resolved_hub = (hub_url if hub_url is not None else os.environ.get("TESTFORGE_LEASE_HUB_URL", "")).strip()
    resolved_token = (
        auth_token if auth_token is not None else os.environ.get("TESTFORGE_LEASE_AUTH_TOKEN", "")
    ).strip()
    if resolved_hub:
        return None, HubLeaseClient(resolved_hub, auth_token=resolved_token)
    return HubLeaseStore(_resolve_lease_db(ops_dir, lease_db=lease_db)), None


def _lease_to_claim_dict(row: dict[str, Any]) -> dict[str, Any]:
    return {
        "node": row["node"],
        "owner": row["owner"],
        "host": row.get("host", ""),
        "thread": row.get("thread", "manual"),
        "note": row.get("note", ""),
        "lease_id": row["lease_id"],
        "group_id": row.get("group_id", ""),
        "fence_token": int(row["fence_token"]),
        "claimed_at": row.get("acquired_at") or row.get("claimed_at") or "",
        "expires_at": row.get("expires_at", ""),
        "updated_at": row.get("updated_at") or row.get("acquired_at") or "",
    }


def _sync_claims_snapshot(ops_dir: Path, leases: list[dict[str, Any]]) -> None:
    """Mirror authoritative SQLite leases into read-only claims/*.json snapshot files."""
    claims_dir, _ = _ensure_layout(ops_dir)
    active_files: set[str] = set()
    for row in leases:
        payload = _lease_to_claim_dict(row)
        safe_node = _validate_node(str(row["node"]))
        fname = f"{safe_node}.json"
        active_files.add(fname)
        _write_json_atomic(claims_dir / fname, payload)
    for existing in claims_dir.glob("*.json"):
        if existing.name.startswith("."):
            continue
        if existing.name not in active_files:
            existing.unlink(missing_ok=True)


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
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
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


def claim_group(
    ops_dir: Path | None,
    nodes: list[str] | tuple[str, ...] | str,
    owner: str,
    note: str = "",
    thread: str = "",
    *,
    ttl_seconds: int = DEFAULT_TTL_SECONDS,
    host: str | None = None,
    lease_db: Path | str | None = None,
    hub_url: str | None = None,
    auth_token: str | None = None,
) -> dict[str, Any]:
    """Atomically lease 1..N fleet nodes via hub-local SQLite authority (zero partial claims)."""
    node_list = [nodes] if isinstance(nodes, str) else list(nodes)
    for n in node_list:
        _validate_node(n)
    clean_owner = owner.strip()
    clean_thread = (thread or _default_thread()).strip()
    clean_host = (host or socket.gethostname()).strip()
    store, client = _resolve_authority(ops_dir, lease_db=lease_db, hub_url=hub_url, auth_token=auth_token)
    if client is not None:
        grant = client.claim_group(
            node_list,
            owner=clean_owner,
            host=clean_host,
            note=note.strip(),
            thread=clean_thread,
            ttl_seconds=ttl_seconds,
        )
        leases = client.list_active_leases()
    else:
        assert store is not None
        grant = store.claim_group(
            node_list,
            owner=clean_owner,
            note=note.strip(),
            thread=clean_thread,
            host=clean_host,
            ttl_seconds=ttl_seconds,
        )
        leases = store.list_active_leases()

    if ops_dir is not None:
        _sync_claims_snapshot(ops_dir, leases)
        render_board(ops_dir, store=store, leases=leases)
    return grant.to_dict()


def claim_node(
    ops_dir: Path,
    node: str,
    owner: str,
    note: str = "",
    thread: str = "",
    *,
    ttl_seconds: int = DEFAULT_TTL_SECONDS,
    host: str | None = None,
    lease_db: Path | str | None = None,
    hub_url: str | None = None,
    auth_token: str | None = None,
    strict_conflict: bool = False,
) -> dict[str, Any]:
    """Acquire (or renew when same owner+host holds lease and strict_conflict=False) a node lease."""
    safe_node = _validate_node(node)
    clean_owner = owner.strip()
    clean_thread = (thread or _default_thread()).strip()
    clean_host = (host or socket.gethostname()).strip()
    store, client = _resolve_authority(ops_dir, lease_db=lease_db, hub_url=hub_url, auth_token=auth_token)

    if client is not None:
        grant = client.claim_group(
            [node.strip()],
            owner=clean_owner,
            host=clean_host,
            note=note.strip(),
            thread=clean_thread,
            ttl_seconds=ttl_seconds,
        )
        leases = client.list_active_leases()
        if ops_dir is not None:
            _sync_claims_snapshot(ops_dir, leases)
            render_board(ops_dir, leases=leases)
        row = next((r for r in leases if r["node"] == safe_node), grant.to_dict())
        return _lease_to_claim_dict({**grant.to_dict(), **row, "node": node.strip()})

    assert store is not None
    try:
        store.claim_group(
            [node.strip()],
            owner=clean_owner,
            note=note.strip(),
            thread=clean_thread,
            host=clean_host,
            ttl_seconds=ttl_seconds,
        )
    except LeaseConflictError:
        if strict_conflict:
            raise
        active = {r["node"]: r for r in store.list_active_leases()}
        existing = active.get(safe_node)
        if existing is None or existing["owner"] != clean_owner or existing["host"] != clean_host:
            raise
        store.renew(
            [safe_node],
            owner=clean_owner,
            lease_id=existing["lease_id"],
            fence_token=int(existing["fence_token"]),
            ttl_seconds=ttl_seconds,
            note=note.strip(),
        )

    leases = store.list_active_leases()
    _sync_claims_snapshot(ops_dir, leases)
    render_board(ops_dir, store=store, leases=leases)
    active_row = next(r for r in leases if r["node"] == safe_node)
    payload = _lease_to_claim_dict(active_row)
    payload["node"] = node.strip()
    return payload


def renew_lease(
    ops_dir: Path | None,
    nodes: list[str] | tuple[str, ...] | str,
    *,
    owner: str,
    lease_id: str,
    fence_token: int,
    ttl_seconds: int = DEFAULT_TTL_SECONDS,
    note: str | None = None,
    lease_db: Path | str | None = None,
    hub_url: str | None = None,
    auth_token: str | None = None,
) -> dict[str, Any]:
    """Extend TTL on 1..N nodes only for matching `(owner, lease_id, fence_token)`."""
    node_list = [nodes] if isinstance(nodes, str) else list(nodes)
    for n in node_list:
        _validate_node(n)
    store, client = _resolve_authority(ops_dir, lease_db=lease_db, hub_url=hub_url, auth_token=auth_token)
    if client is not None:
        res = client.renew(
            node_list,
            owner=owner.strip(),
            lease_id=lease_id,
            fence_token=fence_token,
            ttl_seconds=ttl_seconds,
            note=note,
        )
        leases = client.list_active_leases()
    else:
        assert store is not None
        res = store.renew(
            node_list,
            owner=owner.strip(),
            lease_id=lease_id,
            fence_token=fence_token,
            ttl_seconds=ttl_seconds,
            note=note,
        )
        leases = store.list_active_leases()

    if ops_dir is not None:
        _sync_claims_snapshot(ops_dir, leases)
        render_board(ops_dir, store=store, leases=leases)
    return res


def release_group(
    ops_dir: Path | None,
    nodes: list[str] | tuple[str, ...] | str,
    *,
    owner: str,
    lease_id: str,
    fence_token: int | None = None,
    lease_db: Path | str | None = None,
    hub_url: str | None = None,
    auth_token: str | None = None,
) -> list[str]:
    """Release 1..N leases atomically only for matching `(owner, lease_id[, fence_token])`."""
    node_list = [nodes] if isinstance(nodes, str) else list(nodes)
    for n in node_list:
        _validate_node(n)
    store, client = _resolve_authority(ops_dir, lease_db=lease_db, hub_url=hub_url, auth_token=auth_token)
    if client is not None:
        released = client.release(
            node_list,
            owner=owner.strip(),
            lease_id=lease_id,
            fence_token=fence_token,
        )
        leases = client.list_active_leases()
    else:
        assert store is not None
        released = store.release(
            node_list,
            owner=owner.strip(),
            lease_id=lease_id,
            fence_token=fence_token,
        )
        leases = store.list_active_leases()

    if ops_dir is not None:
        _sync_claims_snapshot(ops_dir, leases)
        render_board(ops_dir, store=store, leases=leases)
    return released


def release_node(
    ops_dir: Path,
    node: str,
    *,
    owner: str | None = None,
    lease_id: str | None = None,
    fence_token: int | None = None,
    lease_db: Path | str | None = None,
    hub_url: str | None = None,
    auth_token: str | None = None,
) -> bool:
    """Release a fleet node lease. Enforces ownership when `(owner, lease_id)` is provided."""
    safe_node = _validate_node(node)
    store, client = _resolve_authority(ops_dir, lease_db=lease_db, hub_url=hub_url, auth_token=auth_token)
    if owner is not None or lease_id is not None:
        if not owner or not lease_id:
            raise LeaseOwnershipError("Explicit release requires both owner and lease_id")
        if client is not None:
            client.release([safe_node], owner=owner.strip(), lease_id=lease_id, fence_token=fence_token)
            leases = client.list_active_leases()
        else:
            assert store is not None
            store.release([safe_node], owner=owner.strip(), lease_id=lease_id, fence_token=fence_token)
            leases = store.list_active_leases()
        _sync_claims_snapshot(ops_dir, leases)
        render_board(ops_dir, store=store, leases=leases)
        return True

    if client is not None:
        leases = client.list_active_leases()
        existing = next((r for r in leases if r["node"] == safe_node), None)
        if existing is None:
            return False
        client.release(
            [safe_node],
            owner=existing["owner"],
            lease_id=existing["lease_id"],
            fence_token=int(existing["fence_token"]),
        )
        leases = client.list_active_leases()
        _sync_claims_snapshot(ops_dir, leases)
        render_board(ops_dir, leases=leases)
        return True

    assert store is not None
    claims_dir, _ = _ensure_layout(ops_dir)
    leases = store.list_active_leases()
    existing = next((r for r in leases if r["node"] == safe_node), None)
    if existing is None:
        target = claims_dir / f"{safe_node}.json"
        existed = target.exists()
        if existed:
            target.unlink()
        render_board(ops_dir, store=store, leases=leases)
        return existed

    store.release(
        [safe_node],
        owner=existing["owner"],
        lease_id=existing["lease_id"],
        fence_token=int(existing["fence_token"]),
    )
    leases = store.list_active_leases()
    _sync_claims_snapshot(ops_dir, leases)
    render_board(ops_dir, store=store, leases=leases)
    return True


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
    global _LAST_MSG_NS, _MSG_SEQ
    stamp = utc_stamp_compact()
    with _MSG_SEQ_LOCK:
        ts_ns = time.time_ns()
        if ts_ns <= _LAST_MSG_NS:
            _MSG_SEQ += 1
            ts_ns = _LAST_MSG_NS
        else:
            _LAST_MSG_NS = ts_ns
            _MSG_SEQ = 0
        seq = _MSG_SEQ
    rand4 = secrets.token_hex(2)
    payload = {
        "timestamp": utc_now_iso(),
        "from": sender.strip(),
        "to": recipient.strip() or "all",
        "thread": (thread or _default_thread()).strip(),
        "host": socket.gethostname(),
        "msg": msg.strip(),
    }
    filename = f"{stamp}_{ts_ns:020d}_{seq:06d}_{os.getpid()}_{rand4}_{safe_sender}.json"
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


def render_board(
    ops_dir: Path,
    *,
    store: HubLeaseStore | None = None,
    leases: list[dict[str, Any]] | None = None,
    lease_db: Path | str | None = None,
    hub_url: str | None = None,
    auth_token: str | None = None,
) -> Path:
    """Render <ops_dir>/BOARD.md strictly as a read-only view from SQLite leases, inbox, and active threads."""
    claims_dir, _ = _ensure_layout(ops_dir)
    if leases is not None:
        claims = [_lease_to_claim_dict(r) for r in leases]
    elif store is not None:
        active = store.list_active_leases()
        _sync_claims_snapshot(ops_dir, active)
        claims = [_lease_to_claim_dict(r) for r in active]
    elif (hub_url and hub_url.strip()) or os.environ.get("TESTFORGE_LEASE_HUB_URL", "").strip():
        _, client = _resolve_authority(ops_dir, hub_url=hub_url, auth_token=auth_token)
        assert client is not None
        active = client.list_active_leases()
        _sync_claims_snapshot(ops_dir, active)
        claims = [_lease_to_claim_dict(r) for r in active]
    else:
        db_path = _resolve_lease_db(ops_dir, lease_db=lease_db)
        if db_path.exists():
            local_store = HubLeaseStore(db_path)
            active = local_store.list_active_leases()
            _sync_claims_snapshot(ops_dir, active)
            claims = [_lease_to_claim_dict(r) for r in active]
        else:
            claims = _read_json_dir(claims_dir)

    messages = read_inbox(ops_dir, limit=20)
    threads = _fetch_active_threads()

    lines: list[str] = [
        "# TestForge Fleet Ops & Message Board (Read-Only Snapshot)",
        "",
        "> **Read-Only Snapshot:** Authoritative node claims are stored in hub-local ext4 SQLite (`HubLeaseStore`). Never lock on `~/bucket/ops/`.",
        "",
        f"- **Updated:** `{utc_now_iso()}`",
        f"- **Ops Dir:** `{ops_dir}`",
        "",
        "## Active Node Claims",
        "",
    ]
    if claims:
        lines.append("| Node | Owner | Host | Lease ID | Fence | Thread | Expires (UTC) | Note | Updated (UTC) |")
        lines.append("| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |")
        for c in claims:
            lines.append(
                f"| `{_md_cell(c.get('node', ''))}` "
                f"| {_md_cell(c.get('owner', ''))} "
                f"| `{_md_cell(c.get('host', ''))}` "
                f"| `{_md_cell(c.get('lease_id', ''))}` "
                f"| `{_md_cell(c.get('fence_token', ''))}` "
                f"| `{_md_cell(c.get('thread', ''))}` "
                f"| `{_md_cell(c.get('expires_at', ''))}` "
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
    tmp_board = ops_dir / f".BOARD.md.{os.getpid()}.{threading.get_ident()}.tmp"
    tmp_board.write_text("\n".join(lines), encoding="utf-8")
    tmp_board.replace(board_path)
    return board_path


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="TestForge cross-fleet Ops & Transactional SQLite Lease CLI")
    parser.add_argument("--ops-dir", default="", help="Override bucket ops snapshot dir")
    parser.add_argument("--lease-db", default="", help="Local ext4 SQLite lease DB path")
    parser.add_argument("--hub-url", default="", help="Remote HubLeaseServer HTTP URL")
    parser.add_argument("--auth-token", default="", help="Bearer token for HubLeaseServer")
    parser.add_argument("--allow-unmounted", action="store_true", help="Allow local snapshot fallback if ~/bucket unmounted")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_claim = sub.add_parser("claim", help="Atomically claim a single fleet node")
    p_claim.add_argument("node")
    p_claim.add_argument("--owner", required=True)
    p_claim.add_argument("--note", default="")
    p_claim.add_argument("--thread", default="")
    p_claim.add_argument("--host", default="")
    p_claim.add_argument("--ttl", type=int, default=DEFAULT_TTL_SECONDS)

    p_cg = sub.add_parser("claim-group", help="Atomically claim 1..N fleet nodes all-or-nothing")
    p_cg.add_argument("nodes", nargs="+")
    p_cg.add_argument("--owner", required=True)
    p_cg.add_argument("--note", default="")
    p_cg.add_argument("--thread", default="")
    p_cg.add_argument("--host", default="")
    p_cg.add_argument("--ttl", type=int, default=DEFAULT_TTL_SECONDS)

    p_renew = sub.add_parser("renew", help="Renew lease TTL for owner + lease_id + fence_token")
    p_renew.add_argument("nodes", nargs="+")
    p_renew.add_argument("--owner", required=True)
    p_renew.add_argument("--lease-id", required=True)
    p_renew.add_argument("--fence-token", type=int, required=True)
    p_renew.add_argument("--ttl", type=int, default=DEFAULT_TTL_SECONDS)
    p_renew.add_argument("--note", default=None)

    p_rel = sub.add_parser("release", help="Release 1..N node leases")
    p_rel.add_argument("nodes", nargs="+")
    p_rel.add_argument("--owner", default="")
    p_rel.add_argument("--lease-id", default="")
    p_rel.add_argument("--fence-token", type=int, default=None)

    p_val = sub.add_parser("validate", help="Validate active lease + fence token")
    p_val.add_argument("node")
    p_val.add_argument("--owner", required=True)
    p_val.add_argument("--lease-id", required=True)
    p_val.add_argument("--fence-token", type=int, required=True)

    sub.add_parser("leases", help="List active leases as JSON")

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

    p_srv = sub.add_parser("serve", help="Run hub-local HTTP lease server backed by ext4 SQLite")
    p_srv.add_argument("--host", default="127.0.0.1")
    p_srv.add_argument("--port", type=int, default=8791)

    return parser


def _cli_ops_dir(args: argparse.Namespace) -> Path:
    if getattr(args, "ops_dir", "").strip():
        return Path(args.ops_dir).expanduser()
    return resolve_ops_dir(allow_unmounted=bool(getattr(args, "allow_unmounted", False)))


def _optional_ops_dir(args: argparse.Namespace) -> Path | None:
    if getattr(args, "ops_dir", "").strip():
        return Path(args.ops_dir).expanduser()
    if getattr(args, "hub_url", "").strip() or os.environ.get("TESTFORGE_LEASE_HUB_URL", "").strip():
        try:
            return resolve_ops_dir(allow_unmounted=bool(getattr(args, "allow_unmounted", False)))
        except LeasePartitionError:
            return None
    return resolve_ops_dir(allow_unmounted=bool(getattr(args, "allow_unmounted", False)))


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    lease_db = args.lease_db.strip() or None
    hub_url = args.hub_url.strip() or None
    auth_token = args.auth_token.strip() or None

    try:
        if args.cmd == "claim":
            _validate_node(args.node)
            ops_dir = _optional_ops_dir(args)
            res = claim_group(
                ops_dir,
                [args.node],
                args.owner,
                note=args.note,
                thread=args.thread,
                ttl_seconds=args.ttl,
                host=args.host.strip() or None,
                lease_db=lease_db,
                hub_url=hub_url,
                auth_token=auth_token,
            )
            print(json.dumps(res))
        elif args.cmd == "claim-group":
            for n in args.nodes:
                _validate_node(n)
            ops_dir = _optional_ops_dir(args)
            res = claim_group(
                ops_dir,
                args.nodes,
                args.owner,
                note=args.note,
                thread=args.thread,
                ttl_seconds=args.ttl,
                host=args.host.strip() or None,
                lease_db=lease_db,
                hub_url=hub_url,
                auth_token=auth_token,
            )
            print(json.dumps(res))
        elif args.cmd == "renew":
            for n in args.nodes:
                _validate_node(n)
            ops_dir = _optional_ops_dir(args)
            res = renew_lease(
                ops_dir,
                args.nodes,
                owner=args.owner,
                lease_id=args.lease_id,
                fence_token=args.fence_token,
                ttl_seconds=args.ttl,
                note=args.note,
                lease_db=lease_db,
                hub_url=hub_url,
                auth_token=auth_token,
            )
            print(json.dumps(res))
        elif args.cmd == "release":
            for n in args.nodes:
                _validate_node(n)
            ops_dir = _optional_ops_dir(args)
            owner = args.owner.strip() or None
            lease_id = args.lease_id.strip() or None
            if len(args.nodes) == 1 and owner is None and lease_id is None and ops_dir is not None:
                existed = release_node(
                    ops_dir,
                    args.nodes[0],
                    lease_db=lease_db,
                    hub_url=hub_url,
                    auth_token=auth_token,
                )
                print(json.dumps({"ok": True, "node": args.nodes[0], "existed": existed}))
            else:
                if not owner or not lease_id:
                    raise LeaseOwnershipError("release requires --owner and --lease-id (or single-node compatibility release with mounted ops_dir)")
                released = release_group(
                    ops_dir,
                    args.nodes,
                    owner=owner,
                    lease_id=lease_id,
                    fence_token=args.fence_token,
                    lease_db=lease_db,
                    hub_url=hub_url,
                    auth_token=auth_token,
                )
                print(json.dumps({"ok": True, "released": released}))
        elif args.cmd == "validate":
            _validate_node(args.node)
            ops_dir = _optional_ops_dir(args)
            store, client = _resolve_authority(ops_dir, lease_db=lease_db, hub_url=hub_url, auth_token=auth_token)
            if client is not None:
                row = client.validate_fence(args.node, owner=args.owner, lease_id=args.lease_id, fence_token=args.fence_token)
            else:
                assert store is not None
                row = store.validate_fence(args.node, owner=args.owner, lease_id=args.lease_id, fence_token=args.fence_token)
            print(json.dumps({"ok": True, "lease": row}))
        elif args.cmd == "leases":
            ops_dir = _optional_ops_dir(args)
            store, client = _resolve_authority(ops_dir, lease_db=lease_db, hub_url=hub_url, auth_token=auth_token)
            leases = client.list_active_leases() if client is not None else store.list_active_leases()  # type: ignore[union-attr]
            print(json.dumps({"ok": True, "leases": leases}))
        elif args.cmd == "post":
            ops_dir = _cli_ops_dir(args)
            res = post_message(ops_dir, args.sender, args.msg, recipient=args.recipient, thread=args.thread)
            print(json.dumps(res))
        elif args.cmd == "inbox":
            ops_dir = _cli_ops_dir(args)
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
            ops_dir = _cli_ops_dir(args)
            board = render_board(ops_dir, lease_db=lease_db, hub_url=hub_url, auth_token=auth_token)
            print(str(board))
        elif args.cmd == "status":
            ops_dir = _cli_ops_dir(args)
            board = ops_dir / "BOARD.md"
            if not args.no_render or not board.exists():
                board = render_board(ops_dir, lease_db=lease_db, hub_url=hub_url, auth_token=auth_token)
            print(board.read_text(encoding="utf-8"), end="")
        elif args.cmd == "serve":
            db_path = _resolve_lease_db(None, lease_db=lease_db)
            store = HubLeaseStore(db_path)
            srv = HubLeaseServer(store, auth_token=auth_token or "", host=args.host, port=args.port)
            url = srv.start()
            print(json.dumps({"ok": True, "url": url, "db_path": str(db_path)}), flush=True)
            try:
                while True:
                    time.sleep(3600)
            except KeyboardInterrupt:
                srv.stop()
    except (ValueError, LeaseError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
