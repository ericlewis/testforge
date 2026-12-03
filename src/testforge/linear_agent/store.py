"""Local ext4 SQLite state store for Native Linear Agents (dedup, approvals, remote jobs, fence)."""

from __future__ import annotations

import hashlib
import json
import sqlite3
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from testforge.linear_agent.security import (
    ERIC_LINEAR_USER_ID,
    generate_nonce,
    sign_approval_token,
    verify_approval_token,
)

DEFAULT_DB_PATH = Path.home() / ".local" / "share" / "testforge" / "linear_agent_sessions.sqlite"
VALID_CANCEL_POLICIES = frozenset({"detach_continue", "stop_reap"})
VALID_EXECUTION_MODES = frozenset({"legacy_mcp", "native_canary", "native_full"})
VALID_APPROVAL_MINT_SOURCES = frozenset({"founder_cli"})


class ApprovalError(ValueError):
    """Raised when a scoped founder approval check fails validation or replay/expiry rules."""


class FenceError(RuntimeError):
    """Raised when a stale worker/operation runs behind an execution_mode or fence_epoch barrier."""


@dataclass(frozen=True)
class ClaimResult:
    """Result of attempting to durably claim a bridge event for execution."""

    claimed: bool
    reason: str = "ok"


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _utc_iso(dt: datetime | None = None) -> str:
    return (dt or _utc_now()).strftime("%Y-%m-%dT%H:%M:%SZ")


def _parse_iso(ts: str) -> datetime:
    cleaned = str(ts or "").strip()
    if cleaned.endswith("Z"):
        cleaned = cleaned[:-1] + "+00:00"
    dt = datetime.fromisoformat(cleaned)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def _assert_not_bucket_path(db_path: Path) -> None:
    resolved = db_path.expanduser().resolve()
    bucket_home = (Path.home() / "bucket").resolve()
    if resolved == bucket_home or bucket_home in resolved.parents:
        raise ValueError(
            f"Refusing to place live SQLite WAL database inside HF Bucket mount ({resolved}); use local ext4."
        )
    for part in resolved.parts:
        if part == "bucket":
            raise ValueError(
                f"Refusing to place live SQLite WAL database under bucket path ({resolved}); use local ext4."
            )


class LinearSessionStore:
    """Thread-safe local ext4 SQLite persistence for sessions, dedup, approvals, actions, and remote jobs."""

    def __init__(self, db_path: Path | str = DEFAULT_DB_PATH) -> None:
        self.db_path = Path(db_path).expanduser()
        _assert_not_bucket_path(self.db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=10.0, isolation_level=None)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA synchronous=NORMAL")
        conn.execute("PRAGMA busy_timeout=5000")
        return conn

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS sessions (
                    agent_session_id TEXT PRIMARY KEY,
                    agy_conversation_id TEXT,
                    issue_id TEXT,
                    app_slug TEXT NOT NULL,
                    status TEXT NOT NULL,
                    active_pid INTEGER,
                    last_event_id TEXT,
                    fence_epoch INTEGER NOT NULL DEFAULT 0,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS processed_events (
                    event_id TEXT PRIMARY KEY,
                    agent_session_id TEXT NOT NULL,
                    event_key TEXT NOT NULL,
                    app_slug TEXT NOT NULL,
                    fence_epoch INTEGER NOT NULL DEFAULT 0,
                    status TEXT NOT NULL,
                    error TEXT,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    UNIQUE(app_slug, event_key)
                );

                CREATE TABLE IF NOT EXISTS approvals (
                    approval_id TEXT PRIMARY KEY,
                    issue_id TEXT NOT NULL,
                    agent_session_id TEXT NOT NULL,
                    app_slug TEXT NOT NULL,
                    action_type TEXT NOT NULL,
                    max_budget_usd REAL NOT NULL,
                    target_scope TEXT NOT NULL,
                    expires_at TEXT NOT NULL,
                    used INTEGER NOT NULL DEFAULT 0,
                    used_at TEXT,
                    approved_by_user_id TEXT,
                    spent_usd REAL NOT NULL DEFAULT 0.0,
                    nonce TEXT,
                    mint_source TEXT NOT NULL DEFAULT 'founder_cli',
                    mint_sig TEXT,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS issue_budget_caps (
                    issue_id TEXT PRIMARY KEY,
                    max_cumulative_usd REAL NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS external_actions (
                    operation_id TEXT PRIMARY KEY,
                    session_id TEXT NOT NULL,
                    issue_id TEXT,
                    action_type TEXT NOT NULL,
                    target_hash TEXT NOT NULL,
                    fence_epoch INTEGER NOT NULL DEFAULT 0,
                    cost_usd REAL NOT NULL DEFAULT 0.0,
                    status TEXT NOT NULL,
                    result_json TEXT,
                    updated_at TEXT NOT NULL,
                    UNIQUE(action_type, target_hash, session_id)
                );

                CREATE TABLE IF NOT EXISTS owned_remote_jobs (
                    job_id TEXT PRIMARY KEY,
                    session_id TEXT NOT NULL,
                    host_or_instance TEXT NOT NULL,
                    kind TEXT NOT NULL,
                    remote_pid_or_id TEXT NOT NULL,
                    cancel_policy TEXT NOT NULL,
                    status TEXT NOT NULL,
                    metadata_json TEXT,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS bridge_meta (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL
                );
                """
            )
            self._ensure_column(conn, "approvals", "spent_usd", "REAL NOT NULL DEFAULT 0.0")
            self._ensure_column(conn, "approvals", "nonce", "TEXT")
            self._ensure_column(conn, "approvals", "mint_source", "TEXT NOT NULL DEFAULT 'founder_cli'")
            self._ensure_column(conn, "approvals", "mint_sig", "TEXT")
            self._ensure_column(conn, "external_actions", "fence_epoch", "INTEGER NOT NULL DEFAULT 0")
            self._ensure_column(conn, "external_actions", "cost_usd", "REAL NOT NULL DEFAULT 0.0")

    @staticmethod
    def _ensure_column(conn: sqlite3.Connection, table: str, column: str, ddl: str) -> None:
        cols = {str(r["name"]) for r in conn.execute(f"PRAGMA table_info({table})").fetchall()}
        if column not in cols:
            conn.execute(f"ALTER TABLE {table} ADD COLUMN {column} {ddl}")

    def _get_meta(self, conn: sqlite3.Connection, key: str, default: str = "") -> str:
        row = conn.execute("SELECT value FROM bridge_meta WHERE key = ?", (key,)).fetchone()
        return str(row["value"]) if row is not None else default

    def _set_meta(self, conn: sqlite3.Connection, key: str, value: str) -> None:
        conn.execute(
            "INSERT INTO bridge_meta (key, value) VALUES (?, ?) ON CONFLICT(key) DO UPDATE SET value = excluded.value",
            (key, str(value)),
        )

    def get_fence_state(self) -> tuple[str, int]:
        with self._connect() as conn:
            mode = self._get_meta(conn, "execution_mode", "legacy_mcp")
            epoch = int(self._get_meta(conn, "fence_epoch", "0") or 0)
            return mode, epoch

    def update_fence_state(self, *, execution_mode: str, fence_epoch: int) -> None:
        mode = str(execution_mode or "legacy_mcp").strip()
        if mode not in VALID_EXECUTION_MODES:
            raise ValueError(f"Unsupported execution_mode: {mode!r}")
        with self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            cur_epoch = int(self._get_meta(conn, "fence_epoch", "0") or 0)
            if int(fence_epoch) >= cur_epoch:
                self._set_meta(conn, "execution_mode", mode)
                self._set_meta(conn, "fence_epoch", str(int(fence_epoch)))
            conn.execute("COMMIT")

    def acquire_mode_fence(self, execution_mode: str, *, min_expected_epoch: int | None = None) -> tuple[str, int]:
        """Atomically acquire a monotonic execution-mode fence (prevents concurrent legacy/native split-brain)."""
        mode = str(execution_mode or "").strip()
        if mode not in VALID_EXECUTION_MODES:
            raise ValueError(f"Unsupported execution_mode: {mode!r}")
        with self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            cur_epoch = int(self._get_meta(conn, "fence_epoch", "0") or 0)
            if min_expected_epoch is not None and cur_epoch != int(min_expected_epoch):
                cur_mode = self._get_meta(conn, "execution_mode", "legacy_mcp")
                conn.execute("ROLLBACK")
                raise FenceError(
                    f"Concurrent mode transition conflict: expected epoch {min_expected_epoch}, saw {cur_epoch} ({cur_mode})"
                )
            next_epoch = cur_epoch + 1
            self._set_meta(conn, "execution_mode", mode)
            self._set_meta(conn, "fence_epoch", str(next_epoch))
            conn.execute("COMMIT")
            return mode, next_epoch

    def assert_fence_active(self, expected_fence_epoch: int | None = None) -> tuple[str, int]:
        """Fail closed unless execution_mode allows native work and fence_epoch has not advanced."""
        with self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            cur_mode, cur_epoch = self._check_fence_conn(conn, expected_fence_epoch)
            conn.execute("COMMIT")
            return cur_mode, cur_epoch

    def _check_fence_conn(
        self, conn: sqlite3.Connection, expected_fence_epoch: int | None = None
    ) -> tuple[str, int]:
        cur_mode = self._get_meta(conn, "execution_mode", "legacy_mcp")
        cur_epoch = int(self._get_meta(conn, "fence_epoch", "0") or 0)
        if cur_mode == "legacy_mcp":
            raise FenceError(f"Operation fenced: execution_mode={cur_mode} at epoch={cur_epoch}")
        if expected_fence_epoch is not None and int(expected_fence_epoch) < cur_epoch:
            raise FenceError(
                f"Operation fenced: stale worker fence_epoch={expected_fence_epoch} < current={cur_epoch} (mode={cur_mode})"
            )
        return cur_mode, cur_epoch

    def try_claim_event(
        self,
        *,
        event_id: str,
        agent_session_id: str,
        event_key: str,
        app_slug: str,
        fence_epoch: int = 0,
    ) -> ClaimResult:
        now = _utc_iso()
        with self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            try:
                cur_mode = self._get_meta(conn, "execution_mode", "legacy_mcp")
                cur_epoch = int(self._get_meta(conn, "fence_epoch", "0") or 0)
                if cur_mode == "legacy_mcp" or int(fence_epoch) < cur_epoch:
                    conn.execute("ROLLBACK")
                    return ClaimResult(False, reason=f"fenced(mode={cur_mode},epoch={cur_epoch})")

                dup = conn.execute(
                    "SELECT event_id, status FROM processed_events WHERE event_id = ? OR (app_slug = ? AND event_key = ?)",
                    (event_id, app_slug, event_key),
                ).fetchone()
                if dup is not None:
                    if str(dup["status"]) == "interrupted":
                        cur = conn.execute(
                            """
                            UPDATE processed_events
                            SET event_id = ?, agent_session_id = ?, fence_epoch = ?, status = 'executing', error = NULL, updated_at = ?
                            WHERE event_id = ? AND status = 'interrupted'
                            """,
                            (event_id, agent_session_id, int(fence_epoch), now, str(dup["event_id"])),
                        )
                        if cur.rowcount == 1:
                            conn.execute("COMMIT")
                            return ClaimResult(True, reason="reclaimed_interrupted")
                    conn.execute("ROLLBACK")
                    return ClaimResult(False, reason=f"duplicate({dup['status']})")

                conn.execute(
                    """
                    INSERT INTO processed_events (
                        event_id, agent_session_id, event_key, app_slug, fence_epoch, status, error, created_at, updated_at
                    ) VALUES (?, ?, ?, ?, ?, 'executing', NULL, ?, ?)
                    """,
                    (event_id, agent_session_id, event_key, app_slug, int(fence_epoch), now, now),
                )
                conn.execute("COMMIT")
                return ClaimResult(True, reason="ok")
            except sqlite3.IntegrityError:
                conn.execute("ROLLBACK")
                return ClaimResult(False, reason="duplicate(integrity)")

    def mark_event_finished(self, event_id: str, status: str, error: str | None = None) -> None:
        now = _utc_iso()
        with self._connect() as conn:
            conn.execute(
                "UPDATE processed_events SET status = ?, error = ?, updated_at = ? WHERE event_id = ?",
                (status, error, now, event_id),
            )

    def get_session(self, agent_session_id: str) -> dict[str, Any] | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM sessions WHERE agent_session_id = ?", (agent_session_id,)
            ).fetchone()
            return dict(row) if row is not None else None

    def upsert_session(
        self,
        *,
        agent_session_id: str,
        app_slug: str,
        status: str,
        agy_conversation_id: str | None = None,
        issue_id: str | None = None,
        active_pid: int | None = None,
        last_event_id: str | None = None,
        fence_epoch: int = 0,
    ) -> dict[str, Any]:
        now = _utc_iso()
        with self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            conn.execute(
                """
                INSERT INTO sessions (
                    agent_session_id, agy_conversation_id, issue_id, app_slug,
                    status, active_pid, last_event_id, fence_epoch, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(agent_session_id) DO UPDATE SET
                    agy_conversation_id = COALESCE(excluded.agy_conversation_id, sessions.agy_conversation_id),
                    issue_id = COALESCE(excluded.issue_id, sessions.issue_id),
                    app_slug = excluded.app_slug,
                    status = excluded.status,
                    active_pid = excluded.active_pid,
                    last_event_id = COALESCE(excluded.last_event_id, sessions.last_event_id),
                    fence_epoch = MAX(sessions.fence_epoch, excluded.fence_epoch),
                    updated_at = excluded.updated_at
                """,
                (
                    agent_session_id,
                    agy_conversation_id,
                    issue_id,
                    app_slug,
                    status,
                    active_pid,
                    last_event_id,
                    int(fence_epoch),
                    now,
                ),
            )
            row = conn.execute(
                "SELECT * FROM sessions WHERE agent_session_id = ?", (agent_session_id,)
            ).fetchone()
            conn.execute("COMMIT")
            return dict(row)

    def set_issue_budget_cap(self, issue_id: str, max_cumulative_usd: float) -> None:
        cap = float(max_cumulative_usd)
        if cap < 0:
            raise ValueError(f"Negative issue budget cap: {cap}")
        now_s = _utc_iso()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO issue_budget_caps (issue_id, max_cumulative_usd, updated_at)
                VALUES (?, ?, ?)
                ON CONFLICT(issue_id) DO UPDATE SET
                    max_cumulative_usd = excluded.max_cumulative_usd,
                    updated_at = excluded.updated_at
                """,
                (issue_id, cap, now_s),
            )

    def get_issue_cumulative_spend(self, issue_id: str) -> float:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT COALESCE(SUM(spent_usd), 0.0) AS total FROM approvals WHERE issue_id = ? AND used = 1",
                (issue_id,),
            ).fetchone()
            return float(row["total"]) if row is not None else 0.0

    def create_approval(
        self,
        *,
        approval_id: str,
        issue_id: str,
        agent_session_id: str,
        app_slug: str,
        action_type: str,
        max_budget_usd: float,
        target_scope: str,
        ttl_seconds: int = 1800,
        mint_source: str = "founder_cli",
        signing_secret: str | None = None,
        nonce: str | None = None,
        mint_sig: str | None = None,
        now: datetime | None = None,
    ) -> dict[str, Any]:
        source = str(mint_source or "").strip()
        if source not in VALID_APPROVAL_MINT_SOURCES:
            raise ApprovalError(
                f"Approvals cannot be minted from untrusted source {source!r}; require explicit founder_cli channel only"
            )
        cur_nonce = str(nonce or generate_nonce()).strip()
        sig = str(mint_sig or "").strip() or None
        if signing_secret:
            expected_sig = sign_approval_token(
                signing_secret,
                approval_id=approval_id,
                issue_id=issue_id,
                action_type=action_type,
                max_budget_usd=float(max_budget_usd),
                target_scope=target_scope,
                nonce=cur_nonce,
            )
            if sig is not None and not verify_approval_token(
                signing_secret,
                sig,
                approval_id=approval_id,
                issue_id=issue_id,
                action_type=action_type,
                max_budget_usd=float(max_budget_usd),
                target_scope=target_scope,
                nonce=cur_nonce,
            ):
                raise ApprovalError("Provided approval mint_sig does not match founder signing secret")
            sig = expected_sig
        cur = now or _utc_now()
        exp = cur + timedelta(seconds=max(30, int(ttl_seconds)))
        now_s = _utc_iso(cur)
        exp_s = _utc_iso(exp)
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO approvals (
                    approval_id, issue_id, agent_session_id, app_slug, action_type,
                    max_budget_usd, target_scope, expires_at, used, used_at,
                    approved_by_user_id, spent_usd, nonce, mint_source, mint_sig, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, 0, NULL, NULL, 0.0, ?, ?, ?, ?)
                """,
                (
                    approval_id,
                    issue_id,
                    agent_session_id,
                    app_slug,
                    action_type,
                    float(max_budget_usd),
                    target_scope,
                    exp_s,
                    cur_nonce,
                    source,
                    sig,
                    now_s,
                ),
            )
        return {
            "approval_id": approval_id,
            "issue_id": issue_id,
            "agent_session_id": agent_session_id,
            "app_slug": app_slug,
            "action_type": action_type,
            "max_budget_usd": float(max_budget_usd),
            "target_scope": target_scope,
            "expires_at": exp_s,
            "nonce": cur_nonce,
            "mint_source": source,
            "mint_sig": sig,
            "used": False,
        }

    def _validate_approval_row(
        self,
        row: sqlite3.Row | None,
        *,
        approval_id: str,
        actor_user_id: str,
        issue_id: str,
        action_type: str,
        requested_cost_usd: float,
        target_scope: str,
        founder_user_id: str,
        signing_secret: str | None,
        approval_sig: str | None,
        allow_consumed: bool,
        cur_time: datetime,
    ) -> float:
        """Validate founder actor, mint source, single-use state, scope, cost, expiry, and HMAC."""
        if str(actor_user_id or "").strip() != founder_user_id:
            raise ApprovalError(
                f"Approval rejected: actor {actor_user_id!r} is not authorized founder {founder_user_id!r}"
            )
        req_cost = float(requested_cost_usd)
        if req_cost < 0:
            raise ApprovalError(f"Negative requested_cost_usd: {req_cost}")
        if row is None:
            raise ApprovalError(f"Unknown approval_id: {approval_id!r}")
        if str(row["mint_source"] or "") not in VALID_APPROVAL_MINT_SOURCES:
            raise ApprovalError(f"Approval {approval_id!r} minted from disallowed source {row['mint_source']!r}")
        if not allow_consumed and int(row["used"]) != 0:
            raise ApprovalError(f"Approval {approval_id!r} already consumed (single-use)")
        if _parse_iso(row["expires_at"]) <= cur_time:
            raise ApprovalError(f"Approval {approval_id!r} expired at {row['expires_at']}")
        if row["issue_id"] != issue_id:
            raise ApprovalError(
                f"Approval scope mismatch: bound to issue {row['issue_id']!r}, got {issue_id!r}"
            )
        if row["action_type"] != action_type:
            raise ApprovalError(
                f"Approval action mismatch: bound to {row['action_type']!r}, got {action_type!r}"
            )
        if row["target_scope"] != target_scope:
            raise ApprovalError(
                f"Approval target mismatch: bound to {row['target_scope']!r}, got {target_scope!r}"
            )
        if req_cost > float(row["max_budget_usd"]):
            raise ApprovalError(
                f"Requested spend ${req_cost:.2f} exceeds approved cap ${float(row['max_budget_usd']):.2f}"
            )

        sig_to_check = approval_sig or row["mint_sig"]
        if signing_secret or row["mint_sig"] is not None or approval_sig is not None:
            if not signing_secret or not sig_to_check or not row["nonce"]:
                raise ApprovalError(f"Approval {approval_id!r} missing valid founder HMAC signature")
            if not verify_approval_token(
                signing_secret,
                str(sig_to_check),
                approval_id=approval_id,
                issue_id=issue_id,
                action_type=action_type,
                max_budget_usd=float(row["max_budget_usd"]),
                target_scope=target_scope,
                nonce=str(row["nonce"]),
            ):
                raise ApprovalError(f"Approval {approval_id!r} failed founder HMAC signature verification")
        return req_cost

    def verify_consumed_replay_approval(
        self,
        approval_id: str,
        *,
        actor_user_id: str,
        issue_id: str,
        action_type: str,
        requested_cost_usd: float,
        target_scope: str,
        founder_user_id: str = ERIC_LINEAR_USER_ID,
        signing_secret: str | None = None,
        approval_sig: str | None = None,
        now: datetime | None = None,
    ) -> None:
        """Re-verify approval scope/actor/HMAC on crash replay of an already-recorded external_action."""
        cur = now or _utc_now()
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM approvals WHERE approval_id = ?", (approval_id,)
            ).fetchone()
            self._validate_approval_row(
                row,
                approval_id=approval_id,
                actor_user_id=actor_user_id,
                issue_id=issue_id,
                action_type=action_type,
                requested_cost_usd=requested_cost_usd,
                target_scope=target_scope,
                founder_user_id=founder_user_id,
                signing_secret=signing_secret,
                approval_sig=approval_sig,
                allow_consumed=True,
                cur_time=cur,
            )

    def consume_approval(
        self,
        approval_id: str,
        *,
        actor_user_id: str,
        issue_id: str,
        action_type: str,
        requested_cost_usd: float,
        target_scope: str,
        founder_user_id: str = ERIC_LINEAR_USER_ID,
        signing_secret: str | None = None,
        approval_sig: str | None = None,
        cumulative_cap_usd: float | None = None,
        expected_fence_epoch: int | None = None,
        now: datetime | None = None,
    ) -> dict[str, Any]:
        """Atomically verify & consume a single-use founder-authorized scoped approval."""
        cur = now or _utc_now()
        now_s = _utc_iso(cur)
        with self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            try:
                self._check_fence_conn(conn, expected_fence_epoch)
                row = conn.execute(
                    "SELECT * FROM approvals WHERE approval_id = ?", (approval_id,)
                ).fetchone()
                req_cost = self._validate_approval_row(
                    row,
                    approval_id=approval_id,
                    actor_user_id=actor_user_id,
                    issue_id=issue_id,
                    action_type=action_type,
                    requested_cost_usd=requested_cost_usd,
                    target_scope=target_scope,
                    founder_user_id=founder_user_id,
                    signing_secret=signing_secret,
                    approval_sig=approval_sig,
                    allow_consumed=False,
                    cur_time=cur,
                )
            except (ApprovalError, FenceError):
                conn.execute("ROLLBACK")
                raise

            cap_row = conn.execute(
                "SELECT max_cumulative_usd FROM issue_budget_caps WHERE issue_id = ?",
                (issue_id,),
            ).fetchone()
            effective_cap = cumulative_cap_usd
            if cap_row is not None:
                db_cap = float(cap_row["max_cumulative_usd"])
                effective_cap = db_cap if effective_cap is None else min(float(effective_cap), db_cap)
            if effective_cap is not None:
                spent_row = conn.execute(
                    "SELECT COALESCE(SUM(spent_usd), 0.0) AS total FROM approvals WHERE issue_id = ? AND used = 1",
                    (issue_id,),
                ).fetchone()
                spent_so_far = float(spent_row["total"]) if spent_row is not None else 0.0
                if spent_so_far + req_cost > float(effective_cap) + 1e-9:
                    conn.execute("ROLLBACK")
                    raise ApprovalError(
                        f"Cumulative issue spend ${spent_so_far + req_cost:.2f} exceeds issue cap ${float(effective_cap):.2f}"
                    )

            conn.execute(
                """
                UPDATE approvals
                SET used = 1, used_at = ?, approved_by_user_id = ?, spent_usd = ?
                WHERE approval_id = ? AND used = 0
                """,
                (now_s, actor_user_id, req_cost, approval_id),
            )
            conn.execute("COMMIT")
            return {
                "approval_id": approval_id,
                "issue_id": issue_id,
                "action_type": action_type,
                "max_budget_usd": float(row["max_budget_usd"]),
                "requested_cost_usd": req_cost,
                "target_scope": target_scope,
                "approved_by_user_id": actor_user_id,
                "used_at": now_s,
            }

    @staticmethod
    def hash_target(target_payload: Any) -> str:
        raw = json.dumps(target_payload, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:32]

    def lookup_external_action(
        self,
        *,
        operation_id: str,
        session_id: str,
        action_type: str,
        target_payload: Any,
    ) -> dict[str, Any] | None:
        """Return matching recorded external_action row if operation_id or (action_type, target_hash, session_id) exists."""
        target_hash = self.hash_target(target_payload)
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM external_actions WHERE operation_id = ? OR (action_type = ? AND target_hash = ? AND session_id = ?)",
                (operation_id, action_type, target_hash, session_id),
            ).fetchone()
            return dict(row) if row is not None else None

    def begin_external_action(
        self,
        *,
        operation_id: str,
        session_id: str,
        issue_id: str | None,
        action_type: str,
        target_payload: Any,
        expected_fence_epoch: int | None = None,
        cost_usd: float = 0.0,
    ) -> tuple[bool, dict[str, Any] | None]:
        """Fence-checked idempotency guard for consequential external actions (Vast, HF, CF, Spark claims)."""
        target_hash = self.hash_target(target_payload)
        now = _utc_iso()
        with self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            try:
                _, cur_epoch = self._check_fence_conn(conn, expected_fence_epoch)
            except FenceError:
                conn.execute("ROLLBACK")
                raise
            existing = conn.execute(
                "SELECT * FROM external_actions WHERE operation_id = ? OR (action_type = ? AND target_hash = ? AND session_id = ?)",
                (operation_id, action_type, target_hash, session_id),
            ).fetchone()
            if existing is not None:
                conn.execute("ROLLBACK")
                return False, dict(existing)
            conn.execute(
                """
                INSERT INTO external_actions (
                    operation_id, session_id, issue_id, action_type, target_hash,
                    fence_epoch, cost_usd, status, result_json, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, 'started', NULL, ?)
                """,
                (
                    operation_id,
                    session_id,
                    issue_id,
                    action_type,
                    target_hash,
                    int(expected_fence_epoch if expected_fence_epoch is not None else cur_epoch),
                    float(cost_usd),
                    now,
                ),
            )
            conn.execute("COMMIT")
            return True, None

    def complete_external_action(
        self,
        operation_id: str,
        *,
        status: str = "completed",
        result: Any = None,
        expected_fence_epoch: int | None = None,
    ) -> None:
        now = _utc_iso()
        res_json = json.dumps(result) if result is not None else None
        with self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            if expected_fence_epoch is not None:
                try:
                    self._check_fence_conn(conn, expected_fence_epoch)
                except FenceError:
                    conn.execute(
                        "UPDATE external_actions SET status = 'fenced_aborted', result_json = ?, updated_at = ? WHERE operation_id = ?",
                        (res_json, now, operation_id),
                    )
                    conn.execute("COMMIT")
                    raise
            conn.execute(
                "UPDATE external_actions SET status = ?, result_json = ?, updated_at = ? WHERE operation_id = ?",
                (status, res_json, now, operation_id),
            )
            conn.execute("COMMIT")

    def register_remote_job(
        self,
        *,
        job_id: str,
        session_id: str,
        host_or_instance: str,
        kind: str,
        remote_pid_or_id: str,
        cancel_policy: str = "stop_reap",
        metadata: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        if cancel_policy not in VALID_CANCEL_POLICIES:
            raise ValueError(f"Invalid cancel_policy: {cancel_policy!r}")
        now = _utc_iso()
        meta_json = json.dumps(metadata or {})
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO owned_remote_jobs (
                    job_id, session_id, host_or_instance, kind, remote_pid_or_id, cancel_policy, status, metadata_json, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, 'running', ?, ?)
                ON CONFLICT(job_id) DO UPDATE SET
                    host_or_instance = excluded.host_or_instance,
                    remote_pid_or_id = excluded.remote_pid_or_id,
                    cancel_policy = excluded.cancel_policy,
                    status = 'running',
                    metadata_json = excluded.metadata_json,
                    updated_at = excluded.updated_at
                """,
                (job_id, session_id, host_or_instance, kind, remote_pid_or_id, cancel_policy, meta_json, now),
            )
            row = conn.execute("SELECT * FROM owned_remote_jobs WHERE job_id = ?", (job_id,)).fetchone()
            return dict(row)

    def list_session_remote_jobs(self, session_id: str, *, only_running: bool = True) -> list[dict[str, Any]]:
        with self._connect() as conn:
            if only_running:
                rows = conn.execute(
                    "SELECT * FROM owned_remote_jobs WHERE session_id = ? AND status = 'running'",
                    (session_id,),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM owned_remote_jobs WHERE session_id = ?",
                    (session_id,),
                ).fetchall()
            return [dict(r) for r in rows]

    def update_remote_job_status(self, job_id: str, status: str) -> None:
        now = _utc_iso()
        with self._connect() as conn:
            conn.execute(
                "UPDATE owned_remote_jobs SET status = ?, updated_at = ? WHERE job_id = ?",
                (status, now, job_id),
            )

    def reconcile_interrupted_sessions(self) -> dict[str, Any]:
        """Reconcile any crashed `executing` sessions/events and running remote jobs on startup."""
        now = _utc_iso()
        with self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            crashed_sessions = [
                dict(r)
                for r in conn.execute("SELECT * FROM sessions WHERE status = 'executing'").fetchall()
            ]
            crashed_events = [
                dict(r)
                for r in conn.execute("SELECT * FROM processed_events WHERE status = 'executing'").fetchall()
            ]
            orphaned_jobs = [
                dict(r)
                for r in conn.execute("SELECT * FROM owned_remote_jobs WHERE status = 'running'").fetchall()
            ]
            if crashed_sessions:
                conn.execute(
                    "UPDATE sessions SET status = 'interrupted', active_pid = NULL, updated_at = ? WHERE status = 'executing'",
                    (now,),
                )
            if crashed_events:
                conn.execute(
                    "UPDATE processed_events SET status = 'interrupted', error = 'hub runner restarted mid-turn', updated_at = ? WHERE status = 'executing'",
                    (now,),
                )
            conn.execute("COMMIT")
            return {
                "interrupted_sessions": crashed_sessions,
                "interrupted_events": crashed_events,
                "orphaned_remote_jobs": orphaned_jobs,
            }
