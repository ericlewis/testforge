"""Single-writer hub-local transactional SQLite fleet leases (`testforge-hub` ext4 + read-only BOARD.md snapshot)."""

from __future__ import annotations

import http.server
import json
import os
import re
import secrets
import socket
import sqlite3
import threading
import urllib.error
import urllib.request
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Iterator

DEFAULT_LEASE_DB_PATH = Path.home() / ".local" / "share" / "testforge" / "fleet_leases.sqlite"
DEFAULT_TTL_SECONDS = 900
MAX_TTL_SECONDS = 86_400


class LeaseError(RuntimeError):
    """Base error for transactional fleet lease failures."""


class LeaseConflictError(LeaseError):
    """Raised when one or more requested nodes are already leased by another active owner/session."""


class LeaseOwnershipError(LeaseError):
    """Raised when renew/release is attempted by an unmatching owner or lease_id."""


class StaleLeaseError(LeaseError):
    """Raised when a lease has expired or presents an outdated fence_token."""


class LeasePartitionError(LeaseError):
    """Raised when hub lease authority or mounted bucket snapshot target is unreachable (fail closed)."""


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


def utc_iso(dt: datetime | None = None) -> str:
    return (dt or utc_now()).strftime("%Y-%m-%dT%H:%M:%SZ")


def parse_iso(ts: str) -> datetime:
    cleaned = str(ts or "").strip()
    if cleaned.endswith("Z"):
        cleaned = cleaned[:-1] + "+00:00"
    dt = datetime.fromisoformat(cleaned)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def is_forbidden_node(node: str) -> bool:
    """Strict hands-off protection for reserved `bolt*` host(s)."""
    return "bolt" in str(node or "").strip().lower()


def normalize_node_name(node: str) -> str:
    raw = str(node or "").strip()
    if is_forbidden_node(raw):
        raise ValueError(f"Refusing to touch forbidden hands-off node: {node!r}")
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", raw).strip("._-")
    if not cleaned:
        raise ValueError(f"Invalid empty node identifier: {node!r}")
    return cleaned


def assert_local_ext4_db_path(db_path: Path) -> None:
    """Never allow live SQLite WAL files inside ~/bucket (fuse/nfs eventual consistency corrupts WAL)."""
    resolved = db_path.expanduser().resolve()
    bucket_home = (Path.home() / "bucket").resolve()
    if resolved == bucket_home or bucket_home in resolved.parents:
        raise ValueError(f"Refusing to store SQLite WAL lease DB inside bucket mount ({resolved}); use ext4")
    for part in resolved.parts:
        if part == "bucket":
            raise ValueError(f"Refusing to store SQLite WAL lease DB under bucket path ({resolved}); use ext4")


def resolve_bucket_ops_dir(*, allow_unmounted: bool = False) -> Path:
    """Fail-closed bucket ops resolver (no silent fallback to shadow local dirs unless allow_unmounted=True)."""
    override = os.environ.get("TESTFORGE_OPS_DIR", "").strip()
    if override:
        return Path(override).expanduser()
    bucket_root = Path.home() / "bucket"
    if os.path.ismount(bucket_root):
        return bucket_root / "ops"
    if allow_unmounted:
        return Path.home() / ".local" / "share" / "testforge" / "ops"
    raise LeasePartitionError(
        f"Shared bucket mount missing at {bucket_root}; refusing unsafe shadow local fallback (fail closed)."
    )


@dataclass(frozen=True)
class LeaseGrant:
    lease_id: str
    group_id: str
    nodes: tuple[str, ...]
    owner: str
    host: str
    thread: str
    note: str
    fence_token: int
    acquired_at: str
    expires_at: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "lease_id": self.lease_id,
            "group_id": self.group_id,
            "nodes": list(self.nodes),
            "owner": self.owner,
            "host": self.host,
            "thread": self.thread,
            "note": self.note,
            "fence_token": self.fence_token,
            "acquired_at": self.acquired_at,
            "expires_at": self.expires_at,
        }


class HubLeaseStore:
    """Single-writer transactional SQLite fleet lease store on `testforge-hub` local ext4."""

    def __init__(self, db_path: Path | str = DEFAULT_LEASE_DB_PATH) -> None:
        self.db_path = Path(db_path).expanduser()
        assert_local_ext4_db_path(self.db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=15.0, isolation_level=None)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA synchronous=NORMAL")
        conn.execute("PRAGMA busy_timeout=5000")
        return conn

    @contextmanager
    def _tx(self, *, write: bool = True) -> Iterator[sqlite3.Connection]:
        conn = self._connect()
        try:
            if write:
                conn.execute("BEGIN IMMEDIATE")
            yield conn
            if conn.in_transaction:
                conn.execute("COMMIT")
        except Exception:
            if conn.in_transaction:
                conn.execute("ROLLBACK")
            raise
        finally:
            conn.close()

    def _init_schema(self) -> None:
        conn = self._connect()
        try:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS node_leases (
                    node TEXT PRIMARY KEY,
                    lease_id TEXT NOT NULL,
                    group_id TEXT NOT NULL,
                    owner TEXT NOT NULL,
                    host TEXT NOT NULL,
                    thread TEXT NOT NULL,
                    note TEXT NOT NULL,
                    fence_token INTEGER NOT NULL,
                    acquired_at TEXT NOT NULL,
                    expires_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS lease_meta (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS lease_audit (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    ts TEXT NOT NULL,
                    action TEXT NOT NULL,
                    node TEXT NOT NULL,
                    lease_id TEXT,
                    owner TEXT,
                    fence_token INTEGER,
                    detail TEXT
                );
                """
            )
        finally:
            conn.close()

    @staticmethod
    def _next_fence_token(conn: sqlite3.Connection) -> int:
        row = conn.execute("SELECT value FROM lease_meta WHERE key = 'next_fence_token'").fetchone()
        token = int(row["value"]) if row is not None else 1
        conn.execute(
            "INSERT INTO lease_meta (key, value) VALUES ('next_fence_token', ?) ON CONFLICT(key) DO UPDATE SET value = excluded.value",
            (str(token + 1),),
        )
        return token

    @staticmethod
    def _expire_stale_conn(conn: sqlite3.Connection, now_dt: datetime) -> list[dict[str, Any]]:
        expired: list[dict[str, Any]] = []
        rows = conn.execute("SELECT * FROM node_leases").fetchall()
        now_s = utc_iso(now_dt)
        for row in rows:
            if parse_iso(row["expires_at"]) <= now_dt:
                expired.append(dict(row))
        for item in expired:
            conn.execute("DELETE FROM node_leases WHERE node = ? AND lease_id = ?", (item["node"], item["lease_id"]))
            conn.execute(
                "INSERT INTO lease_audit (ts, action, node, lease_id, owner, fence_token, detail) VALUES (?, 'expired', ?, ?, ?, ?, 'ttl elapsed')",
                (now_s, item["node"], item["lease_id"], item["owner"], int(item["fence_token"])),
            )
        return expired

    @staticmethod
    def _normalize_nodes(nodes: list[str] | tuple[str, ...] | str) -> list[str]:
        raw_list = [nodes] if isinstance(nodes, str) else list(nodes)
        normalized: list[str] = []
        seen: set[str] = set()
        for n in raw_list:
            clean = normalize_node_name(n)
            if clean not in seen:
                seen.add(clean)
                normalized.append(clean)
        if not normalized:
            raise ValueError("At least one node is required for lease operation")
        return normalized

    def claim_group(
        self,
        nodes: list[str] | tuple[str, ...] | str,
        *,
        owner: str,
        note: str = "",
        thread: str = "manual",
        host: str | None = None,
        ttl_seconds: int = DEFAULT_TTL_SECONDS,
        now: datetime | None = None,
    ) -> LeaseGrant:
        """Atomically acquire an all-or-nothing transactional lease over 1..N nodes."""
        clean_nodes = self._normalize_nodes(nodes)
        clean_owner = str(owner or "").strip()
        if not clean_owner:
            raise ValueError("owner is required")
        ttl = max(1, min(MAX_TTL_SECONDS, int(ttl_seconds)))
        cur = now or utc_now()
        exp_dt = cur + timedelta(seconds=ttl)
        now_s = utc_iso(cur)
        exp_s = utc_iso(exp_dt)
        clean_host = str(host or socket.gethostname()).strip()
        clean_thread = str(thread or "manual").strip()
        clean_note = str(note or "").strip()
        lease_id = f"lease-{secrets.token_hex(12)}"
        group_id = lease_id if len(clean_nodes) > 1 else f"single-{secrets.token_hex(8)}"

        with self._tx(write=True) as conn:
            self._expire_stale_conn(conn, cur)
            placeholders = ",".join("?" for _ in clean_nodes)
            conflicts = conn.execute(
                f"SELECT node, owner, host, lease_id, fence_token, expires_at FROM node_leases WHERE node IN ({placeholders})",
                clean_nodes,
            ).fetchall()
            if conflicts:
                summary = ", ".join(
                    f"{r['node']}(owner={r['owner']}@{r['host']},lease={r['lease_id']},exp={r['expires_at']})"
                    for r in conflicts
                )
                raise LeaseConflictError(f"Atomic group claim aborted (partial claims prevented): {summary}")

            fence_token = self._next_fence_token(conn)
            for n in clean_nodes:
                conn.execute(
                    """
                    INSERT INTO node_leases (
                        node, lease_id, group_id, owner, host, thread, note,
                        fence_token, acquired_at, expires_at, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        n,
                        lease_id,
                        group_id,
                        clean_owner,
                        clean_host,
                        clean_thread,
                        clean_note,
                        fence_token,
                        now_s,
                        exp_s,
                        now_s,
                    ),
                )
                conn.execute(
                    "INSERT INTO lease_audit (ts, action, node, lease_id, owner, fence_token, detail) VALUES (?, 'claim', ?, ?, ?, ?, ?)",
                    (now_s, n, lease_id, clean_owner, fence_token, clean_note),
                )
            return LeaseGrant(
                lease_id=lease_id,
                group_id=group_id,
                nodes=tuple(clean_nodes),
                owner=clean_owner,
                host=clean_host,
                thread=clean_thread,
                note=clean_note,
                fence_token=fence_token,
                acquired_at=now_s,
                expires_at=exp_s,
            )

    def renew(
        self,
        nodes: list[str] | tuple[str, ...] | str,
        *,
        owner: str,
        lease_id: str,
        fence_token: int,
        ttl_seconds: int = DEFAULT_TTL_SECONDS,
        note: str | None = None,
        now: datetime | None = None,
    ) -> dict[str, Any]:
        """Extend lease TTL only if ALL requested nodes match active `(owner, lease_id, fence_token)`."""
        clean_nodes = self._normalize_nodes(nodes)
        clean_owner = str(owner or "").strip()
        ttl = max(1, min(MAX_TTL_SECONDS, int(ttl_seconds)))
        cur = now or utc_now()
        now_s = utc_iso(cur)
        exp_s = utc_iso(cur + timedelta(seconds=ttl))

        with self._tx(write=True) as conn:
            self._expire_stale_conn(conn, cur)
            for n in clean_nodes:
                row = conn.execute("SELECT * FROM node_leases WHERE node = ?", (n,)).fetchone()
                if row is None:
                    raise StaleLeaseError(f"Cannot renew {n!r}: lease missing or already expired")
                if row["owner"] != clean_owner or row["lease_id"] != lease_id:
                    raise LeaseOwnershipError(
                        f"Renew denied for {n!r}: owned by {row['owner']!r} ({row['lease_id']}), got {clean_owner!r} ({lease_id})"
                    )
                if int(row["fence_token"]) != int(fence_token):
                    raise StaleLeaseError(
                        f"Renew denied for {n!r}: stale fence_token={fence_token}, active={row['fence_token']}"
                    )
            for n in clean_nodes:
                if note is not None:
                    conn.execute(
                        "UPDATE node_leases SET expires_at = ?, updated_at = ?, note = ? WHERE node = ? AND lease_id = ?",
                        (exp_s, now_s, str(note).strip(), n, lease_id),
                    )
                else:
                    conn.execute(
                        "UPDATE node_leases SET expires_at = ?, updated_at = ? WHERE node = ? AND lease_id = ?",
                        (exp_s, now_s, n, lease_id),
                    )
                conn.execute(
                    "INSERT INTO lease_audit (ts, action, node, lease_id, owner, fence_token, detail) VALUES (?, 'renew', ?, ?, ?, ?, ?)",
                    (now_s, n, lease_id, clean_owner, int(fence_token), f"expires_at={exp_s}"),
                )
            return {
                "ok": True,
                "nodes": clean_nodes,
                "owner": clean_owner,
                "lease_id": lease_id,
                "fence_token": int(fence_token),
                "expires_at": exp_s,
            }

    def release(
        self,
        nodes: list[str] | tuple[str, ...] | str,
        *,
        owner: str,
        lease_id: str,
        fence_token: int | None = None,
        now: datetime | None = None,
    ) -> list[str]:
        """Release leases ONLY when active rows match `(owner, lease_id[, fence_token])`."""
        clean_nodes = self._normalize_nodes(nodes)
        clean_owner = str(owner or "").strip()
        cur = now or utc_now()
        now_s = utc_iso(cur)

        with self._tx(write=True) as conn:
            self._expire_stale_conn(conn, cur)
            for n in clean_nodes:
                row = conn.execute("SELECT * FROM node_leases WHERE node = ?", (n,)).fetchone()
                if row is None:
                    raise StaleLeaseError(f"Release denied for {n!r}: no active lease found")
                if row["owner"] != clean_owner or row["lease_id"] != lease_id:
                    raise LeaseOwnershipError(
                        f"Release denied for {n!r}: owned by {row['owner']!r} ({row['lease_id']}), got {clean_owner!r} ({lease_id})"
                    )
                if fence_token is not None and int(row["fence_token"]) != int(fence_token):
                    raise StaleLeaseError(
                        f"Release denied for {n!r}: stale fence_token={fence_token}, active={row['fence_token']}"
                    )
            for n in clean_nodes:
                conn.execute("DELETE FROM node_leases WHERE node = ? AND lease_id = ?", (n, lease_id))
                conn.execute(
                    "INSERT INTO lease_audit (ts, action, node, lease_id, owner, fence_token, detail) VALUES (?, 'release', ?, ?, ?, ?, 'owner released')",
                    (now_s, n, lease_id, clean_owner, fence_token),
                )
            return clean_nodes

    def validate_fence(
        self,
        node: str,
        *,
        owner: str,
        lease_id: str,
        fence_token: int,
        now: datetime | None = None,
    ) -> dict[str, Any]:
        """Verify caller still holds an unexpired lease + exact fencing token before running workload step."""
        clean_node = normalize_node_name(node)
        cur = now or utc_now()
        with self._tx(write=True) as conn:
            self._expire_stale_conn(conn, cur)
            row = conn.execute("SELECT * FROM node_leases WHERE node = ?", (clean_node,)).fetchone()
            if row is None:
                raise StaleLeaseError(f"Lease missing or expired for {clean_node!r}")
            if row["owner"] != owner or row["lease_id"] != lease_id:
                raise LeaseOwnershipError(f"Lease owner mismatch for {clean_node!r}")
            if int(row["fence_token"]) != int(fence_token):
                raise StaleLeaseError(
                    f"Stale fence_token={fence_token} for {clean_node!r}; active={row['fence_token']}"
                )
            return dict(row)

    def list_active_leases(self, *, now: datetime | None = None) -> list[dict[str, Any]]:
        cur = now or utc_now()
        with self._tx(write=True) as conn:
            self._expire_stale_conn(conn, cur)
            rows = conn.execute("SELECT * FROM node_leases ORDER BY node ASC").fetchall()
            return [dict(r) for r in rows]


class HubLeaseServer:
    """Loopback/Tailscale HTTP lease authority wrapping `HubLeaseStore` on `testforge-hub`."""

    def __init__(self, store: HubLeaseStore, *, auth_token: str = "", host: str = "127.0.0.1", port: int = 0) -> None:
        self.store = store
        self.auth_token = auth_token
        self.host = host
        self.port = port
        self._httpd: http.server.ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None

    @property
    def url(self) -> str:
        if self._httpd is None:
            raise RuntimeError("HubLeaseServer not started")
        return f"http://{self.host}:{self._httpd.server_port}"

    def start(self) -> str:
        if self._httpd is not None:
            return self.url
        srv = self

        class _Handler(http.server.BaseHTTPRequestHandler):
            def _authorized(self) -> bool:
                if not srv.auth_token:
                    return True
                hdr = self.headers.get("Authorization", "")
                return hdr == f"Bearer {srv.auth_token}"

            def do_GET(self) -> None:
                if not self._authorized():
                    self._reply(401, {"ok": False, "error": "Unauthorized"})
                    return
                if self.path == "/v1/leases":
                    self._reply(200, {"ok": True, "leases": srv.store.list_active_leases()})
                    return
                self._reply(404, {"ok": False, "error": "Not found"})

            def do_POST(self) -> None:
                if not self._authorized():
                    self._reply(401, {"ok": False, "error": "Unauthorized"})
                    return
                length = int(self.headers.get("Content-Length", "0"))
                try:
                    body = json.loads(self.rfile.read(length).decode("utf-8"))
                    if not isinstance(body, dict):
                        raise ValueError("JSON body must be an object")
                except Exception as exc:
                    self._reply(400, {"ok": False, "error": f"Invalid JSON: {exc}"})
                    return

                try:
                    if self.path == "/v1/claim":
                        grant = srv.store.claim_group(
                            body["nodes"],
                            owner=body["owner"],
                            note=body.get("note", ""),
                            thread=body.get("thread", "manual"),
                            host=body.get("host"),
                            ttl_seconds=int(body.get("ttl_seconds", DEFAULT_TTL_SECONDS)),
                        )
                        self._reply(200, {"ok": True, "lease": grant.to_dict()})
                    elif self.path == "/v1/renew":
                        res = srv.store.renew(
                            body["nodes"],
                            owner=body["owner"],
                            lease_id=body["lease_id"],
                            fence_token=int(body["fence_token"]),
                            ttl_seconds=int(body.get("ttl_seconds", DEFAULT_TTL_SECONDS)),
                            note=body.get("note"),
                        )
                        self._reply(200, res)
                    elif self.path == "/v1/release":
                        released = srv.store.release(
                            body["nodes"],
                            owner=body["owner"],
                            lease_id=body["lease_id"],
                            fence_token=body.get("fence_token"),
                        )
                        self._reply(200, {"ok": True, "released": released})
                    elif self.path == "/v1/validate":
                        row = srv.store.validate_fence(
                            body["node"],
                            owner=body["owner"],
                            lease_id=body["lease_id"],
                            fence_token=int(body["fence_token"]),
                        )
                        self._reply(200, {"ok": True, "lease": row})
                    else:
                        self._reply(404, {"ok": False, "error": "Not found"})
                except LeaseConflictError as exc:
                    self._reply(409, {"ok": False, "error_type": "conflict", "error": str(exc)})
                except LeaseOwnershipError as exc:
                    self._reply(403, {"ok": False, "error_type": "ownership", "error": str(exc)})
                except StaleLeaseError as exc:
                    self._reply(409, {"ok": False, "error_type": "stale", "error": str(exc)})
                except (ValueError, KeyError) as exc:
                    self._reply(400, {"ok": False, "error_type": "bad_request", "error": str(exc)})

            def _reply(self, code: int, data: dict[str, Any]) -> None:
                raw = json.dumps(data).encode("utf-8")
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def log_message(self, format: str, *args: object) -> None:
                return

        self._httpd = http.server.ThreadingHTTPServer((self.host, self.port), _Handler)
        self._thread = threading.Thread(target=self._httpd.serve_forever, daemon=True)
        self._thread.start()
        return self.url

    def stop(self) -> None:
        if self._httpd is not None:
            self._httpd.shutdown()
            self._httpd.server_close()
            self._httpd = None
        self._thread = None


class HubLeaseClient:
    """Fail-closed remote host client talking to `HubLeaseServer` on `testforge-hub`."""

    def __init__(self, hub_url: str, *, auth_token: str = "", timeout: float = 5.0) -> None:
        self.hub_url = hub_url.rstrip("/")
        self.auth_token = auth_token
        self.timeout = timeout

    def _call(self, path: str, payload: dict[str, Any] | None = None) -> dict[str, Any]:
        headers = {"Accept": "application/json", "User-Agent": "testforge-lease-client/0.1"}
        data: bytes | None = None
        method = "GET"
        if payload is not None:
            method = "POST"
            headers["Content-Type"] = "application/json"
            data = json.dumps(payload).encode("utf-8")
        if self.auth_token:
            headers["Authorization"] = f"Bearer {self.auth_token}"
        req = urllib.request.Request(f"{self.hub_url}{path}", data=data, headers=headers, method=method)
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            raw = exc.read().decode("utf-8", errors="replace") if exc.fp else str(exc)
            try:
                err_obj = json.loads(raw)
            except Exception:
                err_obj = {"error": raw}
            etype = err_obj.get("error_type")
            msg = str(err_obj.get("error") or raw)
            if etype == "conflict" or exc.code == 409 and "partial" in msg:
                raise LeaseConflictError(msg) from exc
            if etype == "ownership" or exc.code == 403:
                raise LeaseOwnershipError(msg) from exc
            if etype == "stale":
                raise StaleLeaseError(msg) from exc
            if exc.code >= 500:
                raise LeasePartitionError(f"Hub lease authority HTTP {exc.code}: {msg}") from exc
            raise ValueError(msg) from exc
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            raise LeasePartitionError(f"Hub lease authority unreachable (fail closed): {exc}") from exc

    def claim_group(
        self,
        nodes: list[str] | str,
        *,
        owner: str,
        host: str,
        note: str = "",
        thread: str = "manual",
        ttl_seconds: int = DEFAULT_TTL_SECONDS,
    ) -> LeaseGrant:
        res = self._call(
            "/v1/claim",
            {
                "nodes": [nodes] if isinstance(nodes, str) else list(nodes),
                "owner": owner,
                "host": host,
                "note": note,
                "thread": thread,
                "ttl_seconds": ttl_seconds,
            },
        )
        d = res["lease"]
        return LeaseGrant(
            lease_id=d["lease_id"],
            group_id=d["group_id"],
            nodes=tuple(d["nodes"]),
            owner=d["owner"],
            host=d["host"],
            thread=d["thread"],
            note=d["note"],
            fence_token=int(d["fence_token"]),
            acquired_at=d["acquired_at"],
            expires_at=d["expires_at"],
        )

    def renew(
        self,
        nodes: list[str] | str,
        *,
        owner: str,
        lease_id: str,
        fence_token: int,
        ttl_seconds: int = DEFAULT_TTL_SECONDS,
        note: str | None = None,
    ) -> dict[str, Any]:
        return self._call(
            "/v1/renew",
            {
                "nodes": [nodes] if isinstance(nodes, str) else list(nodes),
                "owner": owner,
                "lease_id": lease_id,
                "fence_token": int(fence_token),
                "ttl_seconds": ttl_seconds,
                "note": note,
            },
        )

    def release(
        self,
        nodes: list[str] | str,
        *,
        owner: str,
        lease_id: str,
        fence_token: int | None = None,
    ) -> list[str]:
        res = self._call(
            "/v1/release",
            {
                "nodes": [nodes] if isinstance(nodes, str) else list(nodes),
                "owner": owner,
                "lease_id": lease_id,
                "fence_token": fence_token,
            },
        )
        return list(res["released"])

    def list_active_leases(self) -> list[dict[str, Any]]:
        return list(self._call("/v1/leases")["leases"])

    def validate_fence(self, node: str, *, owner: str, lease_id: str, fence_token: int) -> dict[str, Any]:
        return self._call(
            "/v1/validate",
            {
                "node": node,
                "owner": owner,
                "lease_id": lease_id,
                "fence_token": int(fence_token),
            },
        )["lease"]


def _md_cell(value: Any) -> str:
    return str(value).replace("|", "\\|").replace("\n", " ").strip()


def render_lease_board_snapshot(ops_dir: Path, store: HubLeaseStore, *, messages: list[dict[str, Any]] | None = None) -> Path:
    """Render ~/bucket/ops/BOARD.md strictly as a read-only snapshot from hub-local SQLite leases."""
    ops_dir.mkdir(parents=True, exist_ok=True)
    leases = store.list_active_leases()
    lines: list[str] = [
        "# TestForge Fleet Ops & Message Board (Read-Only Snapshot)",
        "",
        "> **Authoritative Lease Store:** hub-local ext4 SQLite (`HubLeaseStore`). This file in `~/bucket/ops/` is a rendered read-only view only.",
        "",
        f"- **Updated:** `{utc_iso()}`",
        f"- **Ops Snapshot Dir:** `{ops_dir}`",
        "",
        "## Active Node Claims (Transactional Leases)",
        "",
    ]
    if leases:
        lines.append("| Node | Owner | Host | Lease ID | Fence | Thread | Expires (UTC) | Note |")
        lines.append("| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |")
        for l in leases:
            lines.append(
                f"| `{_md_cell(l['node'])}` "
                f"| {_md_cell(l['owner'])} "
                f"| `{_md_cell(l['host'])}` "
                f"| `{_md_cell(l['lease_id'])}` "
                f"| `{_md_cell(l['fence_token'])}` "
                f"| `{_md_cell(l['thread'])}` "
                f"| `{_md_cell(l['expires_at'])}` "
                f"| {_md_cell(l['note'])} |"
            )
    else:
        lines.append("_No active node leases._")

    lines.extend(["", "## Recent Messages (last 20)", ""])
    if messages:
        for m in messages[-20:]:
            ts = _md_cell(m.get("timestamp", ""))
            sender = _md_cell(m.get("from", ""))
            to = _md_cell(m.get("to", "all"))
            thread = _md_cell(m.get("thread", ""))
            text = str(m.get("msg", "")).replace("\n", " ").strip()
            lines.append(f"- `{ts}` **{sender}** (`{thread}`) -> **{to}**: {text}")
    else:
        lines.append("_No messages yet._")

    lines.append("")
    board_path = ops_dir / "BOARD.md"
    tmp_board = ops_dir / f".BOARD.md.{os.getpid()}.{threading.get_ident()}.tmp"
    tmp_board.write_text("\n".join(lines), encoding="utf-8")
    tmp_board.replace(board_path)
    return board_path
