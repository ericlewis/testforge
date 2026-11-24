"""Git-Tracked Canonical Case Library + Rebuildable Local SQLite Lineage Index.

Source of truth: human-diffable JSON/JSONL files under `box_data/`:
  - `incidents/*.json`       (Workbench flags with mandatory triage disposition)
  - `case_families/*.json`   (5-artifact families + 4 canonical IDs + provenance + permanent regressions)
  - `experiments/*.json`     (Research Desk falsifiable hypotheses, matched controls, cost & verdicts)
  - `releases/*.json`        (Portable Release Bundles with 4-claim scorecards, lineage & known failures)
  - `shadow_receipts/*.jsonl`(Opt-in version-attributed shadow & review records)

Rebuildable local index: `box_data/.index.sqlite` for instant cross-view lineage queries:
  `incident_id -> disposition -> case_family_id -> experiment_id -> release_id`.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import sqlite3
import threading
import time
import uuid
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterator, Literal, Sequence

from testforge.box.identities import (
    VALID_EVIDENCE_SOURCES,
    VALID_TARGET_SEMANTICS,
    VALID_TRIAGE_DISPOSITIONS,
    EvidenceSource,
    TargetSemantics,
    TriageDisposition,
    compute_decision_id,
    compute_question_schema_id,
    compute_source_family_id,
    compute_visible_state_id,
)


try:  # POSIX advisory lock so a CLI run and the workbench server cannot interleave writes
    import fcntl
except ImportError:  # pragma: no cover - non-POSIX platforms fall back to the in-process lock only
    fcntl = None  # type: ignore[assignment]

_RECORD_ID_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}")
_UNSET: Any = object()


class ReleaseConflictError(RuntimeError):
    """Compare-and-swap promotion was based on a stale view of the active release."""


def validate_record_id(value: Any, kind: str = "id") -> str:
    """IDs double as file names, so they must be a single safe path component."""
    if not isinstance(value, str) or not _RECORD_ID_RE.fullmatch(value) or ".." in value:
        raise ValueError(
            f"Invalid {kind} {value!r}: use 1-128 characters from A-Z a-z 0-9 . _ - "
            "(starting with a letter or digit, no '..')."
        )
    return value


def _atomic_write_bytes(path: Path, data: bytes) -> None:
    """Write-to-temp, fsync, then rename, so readers never observe a torn file."""
    tmp = path.with_name(f".{path.name}.{uuid.uuid4().hex[:8]}.tmp")
    try:
        with open(tmp, "wb") as fh:
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def _dump_record(obj: dict[str, Any]) -> bytes:
    return json.dumps(obj, indent=2, ensure_ascii=False).encode("utf-8")


def compute_bundle_digest(release: dict[str, Any]) -> tuple[str, bytes]:
    """SHA-256 over the canonical bundle. `installed` is excluded because promotion itself flips it."""
    body = {k: v for k, v in release.items() if k != "installed"}
    raw = json.dumps(body, indent=2, sort_keys=True, ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(raw).hexdigest(), raw


PermissionScope = Literal["private_local", "consented_public_transfer", "revoked"]
VALID_PERMISSION_SCOPES: tuple[str, ...] = ("private_local", "consented_public_transfer", "revoked")


@dataclass
class IncidentRecord:
    incident_id: str
    workflow_id: str
    release_id: str
    state: dict[str, Any]
    visible_state_id: str
    flagged_qid: str
    observed_top_id: str
    observed_probs: list[float]
    expected_option_id: str
    supporting_visible_fact: str
    reasonable_disagreement_possible: bool
    downstream_impact: str
    visibility_truncated: bool = False
    disposition: TriageDisposition = "open"
    disposition_note: str = ""
    owner: str = "operator"
    linked_case_family_id: str | None = None
    # Permissioned idempotent capture fields (SPEC.md & IMPLEMENTATION.md)
    event_key: str = ""
    permission_scope: PermissionScope = "private_local"
    authority: str = "domain_reviewer"
    intended_use: str = "local_evaluation_and_training"
    reviewer_minutes: float = 0.0
    revocation_note: str = ""
    created_ts: float = field(default_factory=time.time)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class CaseVariant:
    variant_id: str
    role: str  # "minimal_repro" | "decisive_edit" | "irrelevant_edit" | "ambiguous_case" | "independent_transfer"
    workflow_id: str
    state: dict[str, Any]
    qid: str
    kind: str
    prompt: str
    option_ids: list[str]
    option_labels: list[str]
    target_probs: list[float] | None  # None when evidence_source == "teacher_timeout"
    target_semantics: TargetSemantics
    evidence_source: EvidenceSource
    expected_policy_action: str
    rationale: str
    source_family_id: str
    visible_state_id: str = ""
    question_schema_id: str = ""
    decision_id: str = ""
    permanent_regression: bool = False

    def __post_init__(self) -> None:
        if self.target_semantics not in VALID_TARGET_SEMANTICS:
            raise ValueError(f"Invalid target_semantics: {self.target_semantics}")
        if self.evidence_source not in VALID_EVIDENCE_SOURCES:
            raise ValueError(f"Invalid evidence_source: {self.evidence_source}")
        if not self.visible_state_id:
            self.visible_state_id = compute_visible_state_id(self.state)
        if not self.question_schema_id:
            self.question_schema_id = compute_question_schema_id(
                self.kind, self.prompt, self.option_labels, self.target_semantics
            )
        if not self.decision_id:
            self.decision_id = compute_decision_id(
                self.visible_state_id, self.question_schema_id, self.target_semantics
            )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class CaseFamily:
    case_family_id: str
    source_family_id: str
    skill_name: str
    origin_incident_id: str | None
    split: str  # "train" | "sentinel" | "heldout_transfer" (reserved BEFORE generating variants!)
    generator_summary: str
    variants: list[CaseVariant]
    created_ts: float = field(default_factory=time.time)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["variants"] = [v.to_dict() for v in self.variants]
        return d

    @classmethod
    def from_dict(cls, obj: dict[str, Any]) -> "CaseFamily":
        variants = [CaseVariant(**v) for v in obj.get("variants", [])]
        cp = dict(obj)
        cp["variants"] = variants
        return cls(**cp)


@dataclass
class ExperimentEntry:
    experiment_id: str
    incumbent_release_id: str
    candidate_release_id: str | None
    hypothesis: str
    control_description: str
    case_family_ids: list[str]
    status: str  # "proposed" | "promoted" | "rejected"
    metrics_delta: dict[str, Any]
    cost: dict[str, float]  # {"reviewer_hours": ..., "teacher_calls": ..., "gpu_hours": ...}
    verdict_note: str
    created_ts: float = field(default_factory=time.time)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


_INDEX_SCHEMA: tuple[str, ...] = (
    """
    DROP TABLE IF EXISTS incidents
    """,
    """
    DROP TABLE IF EXISTS case_families
    """,
    """
    DROP TABLE IF EXISTS case_variants
    """,
    """
    DROP TABLE IF EXISTS experiments
    """,
    """
    DROP TABLE IF EXISTS releases
    """,
    """
    CREATE TABLE incidents (
        incident_id TEXT PRIMARY KEY,
        workflow_id TEXT,
        release_id TEXT,
        visible_state_id TEXT,
        flagged_qid TEXT,
        disposition TEXT,
        linked_case_family_id TEXT,
        created_ts REAL,
        raw_json TEXT
    )
    """,
    """
    CREATE TABLE case_families (
        case_family_id TEXT PRIMARY KEY,
        source_family_id TEXT,
        skill_name TEXT,
        origin_incident_id TEXT,
        split TEXT,
        created_ts REAL,
        raw_json TEXT
    )
    """,
    """
    CREATE TABLE case_variants (
        variant_id TEXT PRIMARY KEY,
        case_family_id TEXT,
        source_family_id TEXT,
        visible_state_id TEXT,
        question_schema_id TEXT,
        decision_id TEXT,
        role TEXT,
        workflow_id TEXT,
        target_semantics TEXT,
        evidence_source TEXT,
        permanent_regression INTEGER,
        raw_json TEXT
    )
    """,
    """
    CREATE TABLE experiments (
        experiment_id TEXT PRIMARY KEY,
        incumbent_release_id TEXT,
        candidate_release_id TEXT,
        status TEXT,
        created_ts REAL,
        raw_json TEXT
    )
    """,
    """
    CREATE TABLE releases (
        release_id TEXT PRIMARY KEY,
        rollback_target TEXT,
        installed INTEGER,
        created_ts REAL,
        raw_json TEXT
    )
    """,
)


class CaseLibraryStore:
    """Git-backed canonical store + rebuildable SQLite index for TypeSafe-in-a-Box."""

    def __init__(self, box_data_dir: str | Path):
        self.root = Path(box_data_dir).resolve()
        for sub in ("incidents", "case_families", "experiments", "releases", "shadow_receipts"):
            (self.root / sub).mkdir(parents=True, exist_ok=True)
        self.db_path = self.root / ".index.sqlite"
        self._lock = threading.RLock()
        self._lock_depth = 0
        self.rebuild_index()

    @contextmanager
    def _write_lock(self) -> Iterator[None]:
        """Serialises every write and index rebuild: re-entrant in-process, advisory file lock across processes."""
        with self._lock:
            if self._lock_depth or fcntl is None:
                self._lock_depth += 1
                try:
                    yield
                finally:
                    self._lock_depth -= 1
                return
            with open(self.root / ".store.lock", "a", encoding="utf-8") as fh:
                fcntl.flock(fh, fcntl.LOCK_EX)
                self._lock_depth += 1
                try:
                    yield
                finally:
                    self._lock_depth -= 1
                    fcntl.flock(fh, fcntl.LOCK_UN)

    def _record_path(self, sub: str, record_id: Any, kind: str, suffix: str = ".json") -> Path:
        return self.root / sub / f"{validate_record_id(record_id, kind)}{suffix}"

    def _write_record(self, sub: str, record_id: Any, kind: str, obj: dict[str, Any]) -> None:
        """Writes one canonical record and re-indexes; a record the index rejects is rolled back off disk."""
        path = self._record_path(sub, record_id, kind)
        with self._write_lock():
            previous = path.read_bytes() if path.exists() else None
            _atomic_write_bytes(path, _dump_record(obj))
            try:
                self.rebuild_index()
            except BaseException:
                if previous is None:
                    path.unlink(missing_ok=True)
                else:
                    _atomic_write_bytes(path, previous)
                raise

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        with self._lock:
            conn = sqlite3.connect(self.db_path)
            conn.row_factory = sqlite3.Row
            try:
                with conn:
                    yield conn
            finally:
                conn.close()

    def rebuild_index(self) -> dict[str, int]:
        """
        Rebuilds the local SQLite index deterministically from Git-tracked JSON files.

        The whole rebuild is one transaction: readers keep seeing the previous index until it
        commits, and a rebuild that fails (malformed or conflicting record) leaves it untouched.
        """
        with self._write_lock():
            return self._rebuild_index_locked()

    def _rebuild_index_locked(self) -> dict[str, int]:
        with self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            for stmt in _INDEX_SCHEMA:
                conn.execute(stmt)
            counts = {"incidents": 0, "case_families": 0, "case_variants": 0, "experiments": 0, "releases": 0}

            for p in sorted((self.root / "incidents").glob("*.json")):
                obj = json.loads(p.read_text(encoding="utf-8"))
                conn.execute(
                    "INSERT INTO incidents VALUES (?,?,?,?,?,?,?,?,?)",
                    (
                        obj["incident_id"],
                        obj["workflow_id"],
                        obj["release_id"],
                        obj["visible_state_id"],
                        obj["flagged_qid"],
                        obj["disposition"],
                        obj.get("linked_case_family_id"),
                        obj.get("created_ts", 0.0),
                        json.dumps(obj),
                    ),
                )
                counts["incidents"] += 1

            for p in sorted((self.root / "case_families").glob("*.json")):
                obj = json.loads(p.read_text(encoding="utf-8"))
                conn.execute(
                    "INSERT INTO case_families VALUES (?,?,?,?,?,?,?)",
                    (
                        obj["case_family_id"],
                        obj["source_family_id"],
                        obj["skill_name"],
                        obj.get("origin_incident_id"),
                        obj["split"],
                        obj.get("created_ts", 0.0),
                        json.dumps(obj),
                    ),
                )
                counts["case_families"] += 1
                for v in obj.get("variants", []):
                    conn.execute(
                        "INSERT INTO case_variants VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
                        (
                            v["variant_id"],
                            obj["case_family_id"],
                            v["source_family_id"],
                            v["visible_state_id"],
                            v["question_schema_id"],
                            v["decision_id"],
                            v["role"],
                            v["workflow_id"],
                            v["target_semantics"],
                            v["evidence_source"],
                            1 if v.get("permanent_regression") else 0,
                            json.dumps(v),
                        ),
                    )
                    counts["case_variants"] += 1

            for p in sorted((self.root / "experiments").glob("*.json")):
                obj = json.loads(p.read_text(encoding="utf-8"))
                conn.execute(
                    "INSERT INTO experiments VALUES (?,?,?,?,?,?)",
                    (
                        obj["experiment_id"],
                        obj["incumbent_release_id"],
                        obj.get("candidate_release_id"),
                        obj["status"],
                        obj.get("created_ts", 0.0),
                        json.dumps(obj),
                    ),
                )
                counts["experiments"] += 1

            release_objs = [
                json.loads(p.read_text(encoding="utf-8")) for p in sorted((self.root / "releases").glob("*.json"))
            ]
            # `active_release.json` is the source of truth; per-file `installed` flags are a derived
            # convenience and may be stale if a promotion was interrupted after the pointer swap.
            pointer = self.read_active_pointer()
            active_id = pointer.get("active_release_id") if pointer else None
            if any(obj["release_id"] == active_id for obj in release_objs):
                for obj in release_objs:
                    obj["installed"] = obj["release_id"] == active_id
            for obj in release_objs:
                conn.execute(
                    "INSERT INTO releases VALUES (?,?,?,?,?)",
                    (
                        obj["release_id"],
                        obj.get("rollback_target"),
                        1 if obj.get("installed") else 0,
                        obj.get("created_ts", 0.0),
                        json.dumps(obj),
                    ),
                )
                counts["releases"] += 1

        return counts

    # --- Write Operations (Canonical Git JSON + Immediate Index Sync) ---

    def save_incident(self, inc: IncidentRecord, *, create_only: bool = False) -> IncidentRecord:
        if inc.disposition not in VALID_TRIAGE_DISPOSITIONS:
            raise ValueError(f"Invalid disposition '{inc.disposition}'")
        if inc.permission_scope not in VALID_PERMISSION_SCOPES:
            raise ValueError(f"Invalid permission_scope '{inc.permission_scope}'")

        validate_record_id(inc.incident_id, "incident_id")

        with self._write_lock():
            # Idempotent event_key check: repeated submission returns existing record without duplicating
            if inc.event_key:
                for existing in self.list_incidents():
                    if existing.get("event_key") == inc.event_key and existing["incident_id"] != inc.incident_id:
                        return IncidentRecord(**existing)
            if create_only:
                existing_same_id = self.get_incident(inc.incident_id)
                if existing_same_id is not None:
                    if inc.event_key and existing_same_id.get("event_key") == inc.event_key:
                        return IncidentRecord(**existing_same_id)
                    raise FileExistsError(f"Incident '{inc.incident_id}' already exists")
            self._write_record("incidents", inc.incident_id, "incident_id", inc.to_dict())
        return inc

    def get_incident(self, incident_id: str) -> dict[str, Any] | None:
        path = self._record_path("incidents", incident_id, "incident_id")
        return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None

    def revoke_incident(self, incident_id: str, reason: str = "operator_revoked") -> dict[str, Any]:
        """
        Revokes permission for future exports and flags every downstream release in lineage
        for human review (honestly noting that revocation cannot erase influence from existing weights).
        """
        path = self._record_path("incidents", incident_id, "incident_id")
        if not path.exists():
            raise FileNotFoundError(f"Incident '{incident_id}' not found")
        obj = json.loads(path.read_text(encoding="utf-8"))
        obj["permission_scope"] = "revoked"
        obj["revocation_note"] = reason
        self.save_incident(IncidentRecord(**obj))
        lineage = self.query_lineage(incident_id)
        affected_releases = [r["release_id"] for r in lineage["releases"]]
        return {
            "incident_id": incident_id,
            "permission_scope": "revoked",
            "future_export_blocked": True,
            "affected_releases_flagged_for_review": affected_releases,
            "notice": "Future exports are blocked; deleting or revoking a record does not erase its influence from already-trained weights.",
        }

    def triage_incident(
        self,
        incident_id: str,
        disposition: TriageDisposition,
        note: str = "",
        owner: str | None = None,
        linked_case_family_id: str | None = None,
    ) -> IncidentRecord:
        if disposition not in VALID_TRIAGE_DISPOSITIONS:
            raise ValueError(f"Invalid disposition '{disposition}'")
        path = self._record_path("incidents", incident_id, "incident_id")
        if not path.exists():
            raise FileNotFoundError(f"Incident '{incident_id}' not found")
        obj = json.loads(path.read_text(encoding="utf-8"))
        obj["disposition"] = disposition
        if note:
            obj["disposition_note"] = note
        if owner:
            obj["owner"] = owner
        if linked_case_family_id is not None:
            obj["linked_case_family_id"] = linked_case_family_id
        inc = IncidentRecord(**obj)
        return self.save_incident(inc)

    def save_case_family(self, fam: CaseFamily) -> CaseFamily:
        self._write_record("case_families", fam.case_family_id, "case_family_id", fam.to_dict())
        return fam

    def save_experiment(self, exp: ExperimentEntry) -> ExperimentEntry:
        self._write_record("experiments", exp.experiment_id, "experiment_id", exp.to_dict())
        return exp

    def save_release(self, release_dict: dict[str, Any]) -> dict[str, Any]:
        self._write_record("releases", release_dict["release_id"], "release_id", release_dict)
        return release_dict

    def install_release(
        self,
        release_id: str,
        *,
        expected_current_release_id: str | None = _UNSET,
    ) -> dict[str, Any]:
        """
        Switches the active installed release. Pass `expected_current_release_id` (what the caller
        last saw as active) to make the switch conditional; omit it for an unconditional switch.
        """
        with self._write_lock():
            expected = (
                self.get_installed_release_id() if expected_current_release_id is _UNSET else expected_current_release_id
            )
            return self.stage_and_promote_release(
                release_id=release_id,
                expected_current_release_id=expected,
                approver="operator",
            )

    def _pointer_path(self) -> Path:
        return self.root / "active_release.json"

    def read_active_pointer(self) -> dict[str, Any] | None:
        p = self._pointer_path()
        if not p.exists():
            return None
        return json.loads(p.read_text(encoding="utf-8"))

    def _read_release_file(self, release_id: str) -> dict[str, Any]:
        path = self._record_path("releases", release_id, "release_id")
        if not path.exists():
            raise FileNotFoundError(f"Release '{release_id}' not found")
        obj = json.loads(path.read_text(encoding="utf-8"))
        if obj.get("release_id") != release_id:
            raise ValueError(
                f"Release file '{path.name}' declares release_id {obj.get('release_id')!r}, not '{release_id}'."
            )
        return obj

    def _sync_installed_flags(self, active_id: str) -> None:
        """Brings per-file `installed` flags in line with the pointer, rewriting only files that differ."""
        for path in sorted((self.root / "releases").glob("*.json")):
            obj = json.loads(path.read_text(encoding="utf-8"))
            want = obj.get("release_id") == active_id
            if bool(obj.get("installed")) != want or not isinstance(obj.get("installed"), bool):
                obj["installed"] = want
                _atomic_write_bytes(path, _dump_record(obj))

    def stage_and_promote_release(
        self,
        release_id: str,
        *,
        expected_current_release_id: str | None,
        approver: str = "operator",
        preflight_fn: Callable[[dict[str, Any]], tuple[bool, str]] | None = None,
    ) -> dict[str, Any]:
        """
        Release promotion with Compare-And-Swap (CAS), serialised by the store write lock:
          1. Validates the release id and bundle, then verifies `expected_current_release_id` matches
             the active release (rejects a promotion based on a stale view).
          2. Stages the canonical bundle in `staging/` and runs optional fixed preflight probes.
          3. Atomically writes `active_release.json` via temp-file + fsync + `os.replace()`.
        Nothing is modified unless every check passes. Re-promoting the active release is a no-op
        that keeps the recorded rollback target.
        """
        validate_record_id(release_id, "release_id")
        with self._write_lock():
            current_id = self.get_installed_release_id()
            if current_id != expected_current_release_id:
                raise ReleaseConflictError(
                    f"CAS promotion rejected: expected current release '{expected_current_release_id}', "
                    f"but active release is '{current_id}'."
                )
            candidate = self._read_release_file(release_id)
            digest, canonical_bytes = compute_bundle_digest(candidate)

            pointer = self.read_active_pointer()
            if pointer and pointer.get("active_release_id") == release_id == current_id:
                self._sync_installed_flags(release_id)
                self.rebuild_index()
                return self._read_release_file(release_id)

            # Stage outside active pointer before verifying
            staging_dir = self.root / "staging"
            staging_dir.mkdir(parents=True, exist_ok=True)
            _atomic_write_bytes(staging_dir / f"{release_id}.staged.json", canonical_bytes)

            if preflight_fn is not None:
                ok, reason = preflight_fn(candidate)
                if not ok:
                    raise RuntimeError(f"Preflight failed for '{release_id}': {reason}")

            new_pointer = {
                "active_release_id": release_id,
                "previous_release_id": current_id if current_id != release_id else None,
                "bundle_sha256": digest,
                "approved_by": approver,
                "promoted_ts": time.time(),
            }
            _atomic_write_bytes(self._pointer_path(), json.dumps(new_pointer, indent=2).encode("utf-8"))

            # The pointer is now authoritative; the per-file flags and index are derived from it.
            self._sync_installed_flags(release_id)
            self.rebuild_index()
            return self._read_release_file(release_id)

    def verify_active_release(self) -> tuple[bool, str]:
        """Checks that the active pointer names a real bundle whose content still matches `bundle_sha256`."""
        pointer = self.read_active_pointer()
        if not pointer:
            return False, "no active_release.json pointer"
        release_id = pointer.get("active_release_id")
        try:
            bundle = self._read_release_file(release_id)
        except (ValueError, FileNotFoundError) as exc:
            return False, f"active release bundle unavailable: {exc}"
        digest, _ = compute_bundle_digest(bundle)
        if digest != pointer.get("bundle_sha256"):
            return False, (
                f"bundle digest mismatch for '{release_id}': pointer records {pointer.get('bundle_sha256')}, "
                f"bundle on disk hashes to {digest}"
            )
        return True, "ok"

    def rollback_release(self, approver: str = "operator") -> dict[str, Any]:
        """Atomically restores the previous release recorded in `active_release.json` or `rollback_target`."""
        with self._write_lock():
            cur = self.get_installed_release_id()
            ptr = self.read_active_pointer()
            target = ptr.get("previous_release_id") if ptr else None
            if (not target or target == cur) and cur:
                target = self._read_release_file(cur).get("rollback_target")
            if not target or target == cur:
                raise RuntimeError("No rollback target available for active release.")
            return self.stage_and_promote_release(
                release_id=str(target),
                expected_current_release_id=cur,
                approver=f"{approver}:rollback",
            )

    def append_shadow_receipt(self, receipt: dict[str, Any]) -> None:
        p = self._record_path("shadow_receipts", str(receipt.get("workflow_id", "default")), "workflow_id", ".jsonl")
        with self._write_lock():
            with p.open("a", encoding="utf-8") as f:
                f.write(json.dumps(receipt, ensure_ascii=False) + "\n")

    # --- Indexed Queries & Full Traceable Lineage ---

    def list_incidents(self) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute("SELECT raw_json FROM incidents ORDER BY created_ts DESC").fetchall()
        return [json.loads(r["raw_json"]) for r in rows]

    def list_case_families(self) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute("SELECT raw_json FROM case_families ORDER BY created_ts DESC").fetchall()
        return [json.loads(r["raw_json"]) for r in rows]

    def list_experiments(self) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute("SELECT raw_json FROM experiments ORDER BY created_ts DESC").fetchall()
        return [json.loads(r["raw_json"]) for r in rows]

    def list_releases(self) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute("SELECT raw_json FROM releases ORDER BY created_ts ASC").fetchall()
        return [json.loads(r["raw_json"]) for r in rows]

    def get_installed_release_id(self) -> str | None:
        """The active release: the pointer if it names an existing bundle, else the indexed `installed` flag."""
        pointer = self.read_active_pointer()
        active_id = pointer.get("active_release_id") if pointer else None
        if isinstance(active_id, str) and _RECORD_ID_RE.fullmatch(active_id) and ".." not in active_id:
            if (self.root / "releases" / f"{active_id}.json").exists():
                return active_id
        with self._connect() as conn:
            row = conn.execute("SELECT release_id FROM releases WHERE installed = 1 LIMIT 1").fetchone()
        return str(row["release_id"]) if row else None

    def query_lineage(self, incident_id: str) -> dict[str, Any]:
        """Traces one incident end-to-end: Incident -> CaseFamily -> Experiments -> Releases."""
        with self._connect() as conn:
            inc_row = conn.execute("SELECT raw_json FROM incidents WHERE incident_id = ?", (incident_id,)).fetchone()
            if inc_row is None:
                raise KeyError(f"Incident '{incident_id}' not found")
            inc = json.loads(inc_row["raw_json"])

            fams = [
                json.loads(r["raw_json"])
                for r in conn.execute(
                    "SELECT raw_json FROM case_families WHERE origin_incident_id = ? OR case_family_id = ?",
                    (incident_id, inc.get("linked_case_family_id") or ""),
                ).fetchall()
            ]
            fam_ids = {f["case_family_id"] for f in fams}

            all_exps = [json.loads(r["raw_json"]) for r in conn.execute("SELECT raw_json FROM experiments").fetchall()]
            linked_exps = [e for e in all_exps if fam_ids.intersection(e.get("case_family_ids", []))]
            exp_ids = {e["experiment_id"] for e in linked_exps}

            all_rels = [json.loads(r["raw_json"]) for r in conn.execute("SELECT raw_json FROM releases").fetchall()]
            linked_rels = [
                rel
                for rel in all_rels
                if incident_id in rel.get("lineage", {}).get("incident_ids", [])
                or fam_ids.intersection(rel.get("lineage", {}).get("case_family_ids", []))
                or exp_ids.intersection(rel.get("lineage", {}).get("experiment_ids", []))
            ]

        return {
            "incident": inc,
            "case_families": fams,
            "experiments": linked_exps,
            "releases": linked_rels,
        }


def make_incident_id(workflow_id: str) -> str:
    return f"INC-{workflow_id.split('_')[0]}-{uuid.uuid4().hex[:6]}"


class SealAdmissionValidator:
    """
    Package 2 Exit-Test Gatekeeper:
      1. Rejects any intentionally crossed `source_family_id` across splits.
      2. Quarantines & rejects zero-mass, non-finite, or incomplete soft targets.
      3. Blocks exporting `private_local` or `revoked` cases into a `public_release` seal.
      4. Produces deterministic SHA-256 content digests (identical inputs -> identical seals).
    """

    @staticmethod
    def validate_and_seal(
        records: Sequence[dict[str, Any]],
        *,
        export_target: Literal["private_local", "public_release"] = "private_local",
    ) -> dict[str, Any]:
        family_to_split: dict[str, str] = {}
        admitted: list[dict[str, Any]] = []
        quarantined: list[dict[str, Any]] = []
        errors: list[str] = []

        for idx, rec in enumerate(records):
            fam_id = str(rec.get("source_family_id") or "")
            split = str(rec.get("split") or "train")
            perm = str(rec.get("permission_scope") or "private_local")

            # 1. Permission gate
            if perm == "revoked":
                errors.append(f"Row {idx} ({rec.get('variant_id', '')}): revoked record cannot be exported.")
                continue
            if export_target == "public_release" and perm != "consented_public_transfer":
                errors.append(
                    f"Row {idx} ({rec.get('variant_id', '')}): permission_scope='{perm}' prohibited in public_release export."
                )
                continue

            # 2. Family split-crossing check
            if fam_id:
                prev_split = family_to_split.get(fam_id)
                if prev_split is not None and prev_split != split:
                    errors.append(
                        f"Crossed source_family_id '{fam_id}' assigned to both '{prev_split}' and '{split}'."
                    )
                    continue
                family_to_split[fam_id] = split

            # 3. Zero-mass / incomplete soft-target quarantine
            tgt = rec.get("target_probs")
            score_complete = rec.get("score_complete", True)
            if not score_complete or not tgt or any(not math.isfinite(float(x)) for x in tgt):
                quarantined.append({"index": idx, "variant_id": rec.get("variant_id"), "reason": "incomplete_or_non_finite_target"})
                continue
            tot = sum(max(0.0, float(x)) for x in tgt)
            if tot <= 1e-12:
                quarantined.append({"index": idx, "variant_id": rec.get("variant_id"), "reason": "all_zero_mass"})
                continue

            admitted.append(rec)

        passed = len(errors) == 0 and len(quarantined) == 0
        canonical = json.dumps(
            sorted(admitted, key=lambda r: str(r.get("decision_id") or r.get("variant_id") or "")),
            sort_keys=True,
            ensure_ascii=False,
        )
        seal_sha256 = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
        return {
            "passed": passed,
            "export_target": export_target,
            "admitted_count": len(admitted),
            "quarantined_count": len(quarantined),
            "error_count": len(errors),
            "errors": errors,
            "quarantined": quarantined,
            "seal_sha256": seal_sha256,
            "distinct_families": len(family_to_split),
        }
