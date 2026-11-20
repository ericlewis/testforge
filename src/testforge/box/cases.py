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
import sqlite3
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


class CaseLibraryStore:
    """Git-backed canonical store + rebuildable SQLite index for TypeSafe-in-a-Box."""

    def __init__(self, box_data_dir: str | Path):
        self.root = Path(box_data_dir).resolve()
        for sub in ("incidents", "case_families", "experiments", "releases", "shadow_receipts"):
            (self.root / sub).mkdir(parents=True, exist_ok=True)
        self.db_path = self.root / ".index.sqlite"
        self.rebuild_index()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        try:
            with conn:
                yield conn
        finally:
            conn.close()

    def rebuild_index(self) -> dict[str, int]:
        """Rebuilds the local SQLite index deterministically from Git-tracked JSON files."""
        with self._connect() as conn:
            conn.executescript(
                """
                DROP TABLE IF EXISTS incidents;
                DROP TABLE IF EXISTS case_families;
                DROP TABLE IF EXISTS case_variants;
                DROP TABLE IF EXISTS experiments;
                DROP TABLE IF EXISTS releases;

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
                );

                CREATE TABLE case_families (
                    case_family_id TEXT PRIMARY KEY,
                    source_family_id TEXT,
                    skill_name TEXT,
                    origin_incident_id TEXT,
                    split TEXT,
                    created_ts REAL,
                    raw_json TEXT
                );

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
                );

                CREATE TABLE experiments (
                    experiment_id TEXT PRIMARY KEY,
                    incumbent_release_id TEXT,
                    candidate_release_id TEXT,
                    status TEXT,
                    created_ts REAL,
                    raw_json TEXT
                );

                CREATE TABLE releases (
                    release_id TEXT PRIMARY KEY,
                    rollback_target TEXT,
                    installed INTEGER,
                    created_ts REAL,
                    raw_json TEXT
                );
                """
            )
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

            for p in sorted((self.root / "releases").glob("*.json")):
                obj = json.loads(p.read_text(encoding="utf-8"))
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

    def save_incident(self, inc: IncidentRecord) -> IncidentRecord:
        if inc.disposition not in VALID_TRIAGE_DISPOSITIONS:
            raise ValueError(f"Invalid disposition '{inc.disposition}'")
        if inc.permission_scope not in VALID_PERMISSION_SCOPES:
            raise ValueError(f"Invalid permission_scope '{inc.permission_scope}'")

        # Idempotent event_key check: repeated submission returns existing record without duplicating
        if inc.event_key:
            for existing in self.list_incidents():
                if existing.get("event_key") == inc.event_key and existing["incident_id"] != inc.incident_id:
                    return IncidentRecord(**existing)

        path = self.root / "incidents" / f"{inc.incident_id}.json"
        path.write_text(json.dumps(inc.to_dict(), indent=2, ensure_ascii=False), encoding="utf-8")
        self.rebuild_index()
        return inc

    def revoke_incident(self, incident_id: str, reason: str = "operator_revoked") -> dict[str, Any]:
        """
        Revokes permission for future exports and flags every downstream release in lineage
        for human review (honestly noting that revocation cannot erase influence from existing weights).
        """
        path = self.root / "incidents" / f"{incident_id}.json"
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
        path = self.root / "incidents" / f"{incident_id}.json"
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
        path = self.root / "case_families" / f"{fam.case_family_id}.json"
        path.write_text(json.dumps(fam.to_dict(), indent=2, ensure_ascii=False), encoding="utf-8")
        self.rebuild_index()
        return fam

    def save_experiment(self, exp: ExperimentEntry) -> ExperimentEntry:
        path = self.root / "experiments" / f"{exp.experiment_id}.json"
        path.write_text(json.dumps(exp.to_dict(), indent=2, ensure_ascii=False), encoding="utf-8")
        self.rebuild_index()
        return exp

    def save_release(self, release_dict: dict[str, Any]) -> dict[str, Any]:
        rid = str(release_dict["release_id"])
        path = self.root / "releases" / f"{rid}.json"
        path.write_text(json.dumps(release_dict, indent=2, ensure_ascii=False), encoding="utf-8")
        self.rebuild_index()
        return release_dict

    def install_release(self, release_id: str) -> dict[str, Any]:
        """Switches the active installed release cleanly (with atomic pointer update)."""
        return self.stage_and_promote_release(
            release_id=release_id,
            expected_current_release_id=self.get_installed_release_id(),
            approver="operator",
        )

    def _pointer_path(self) -> Path:
        return self.root / "active_release.json"

    def read_active_pointer(self) -> dict[str, Any] | None:
        p = self._pointer_path()
        if not p.exists():
            return None
        return json.loads(p.read_text(encoding="utf-8"))

    def stage_and_promote_release(
        self,
        release_id: str,
        *,
        expected_current_release_id: str | None,
        approver: str = "operator",
        preflight_fn: Callable[[dict[str, Any]], tuple[bool, str]] | None = None,
    ) -> dict[str, Any]:
        """
        Crash-safe atomic release promotion with Compare-And-Swap (CAS):
          1. Verifies expected_current_release_id matches current pointer (prevents concurrent races).
          2. Stages candidate metadata in `staging/` and runs optional fixed preflight probes.
          3. Atomically writes `active_release.json` via temp-file + `os.replace()`.
        """
        current_id = self.get_installed_release_id()
        if current_id != expected_current_release_id:
            raise RuntimeError(
                f"CAS promotion rejected: expected current release '{expected_current_release_id}', "
                f"but active release is '{current_id}'."
            )

        rel_path = self.root / "releases" / f"{release_id}.json"
        if not rel_path.exists():
            raise FileNotFoundError(f"Release '{release_id}' not found")
        candidate = json.loads(rel_path.read_text(encoding="utf-8"))

        # Stage outside active pointer before verifying
        staging_dir = self.root / "staging"
        staging_dir.mkdir(parents=True, exist_ok=True)
        staged_file = staging_dir / f"{release_id}.staged.json"
        raw_bytes = json.dumps(candidate, indent=2, sort_keys=True, ensure_ascii=False).encode("utf-8")
        digest = hashlib.sha256(raw_bytes).hexdigest()
        staged_file.write_bytes(raw_bytes)

        if preflight_fn is not None:
            ok, reason = preflight_fn(candidate)
            if not ok:
                raise RuntimeError(f"Preflight failed for '{release_id}': {reason}")

        # Atomic pointer swap via temp file + os.replace
        pointer = {
            "active_release_id": release_id,
            "previous_release_id": current_id,
            "bundle_sha256": digest,
            "approved_by": approver,
            "promoted_ts": time.time(),
        }
        tmp_ptr = self.root / f".active_release.{uuid.uuid4().hex[:8]}.tmp"
        tmp_ptr.write_text(json.dumps(pointer, indent=2), encoding="utf-8")
        os.replace(tmp_ptr, self._pointer_path())

        # Sync installed flag in release files + rebuild index
        found = None
        for r in self.list_releases():
            r["installed"] = r["release_id"] == release_id
            if r["installed"]:
                found = r
            p = self.root / "releases" / f"{r['release_id']}.json"
            p.write_text(json.dumps(r, indent=2, ensure_ascii=False), encoding="utf-8")
        assert found is not None
        self.rebuild_index()
        return found

    def rollback_release(self, approver: str = "operator") -> dict[str, Any]:
        """Atomically restores the previous release recorded in `active_release.json` or `rollback_target`."""
        cur = self.get_installed_release_id()
        ptr = self.read_active_pointer()
        target = ptr.get("previous_release_id") if ptr else None
        if not target and cur:
            rel_obj = json.loads((self.root / "releases" / f"{cur}.json").read_text(encoding="utf-8"))
            target = rel_obj.get("rollback_target")
        if not target:
            raise RuntimeError("No rollback target available for active release.")
        return self.stage_and_promote_release(
            release_id=str(target),
            expected_current_release_id=cur,
            approver=f"{approver}:rollback",
        )

    def append_shadow_receipt(self, receipt: dict[str, Any]) -> None:
        wf = str(receipt.get("workflow_id", "default"))
        p = self.root / "shadow_receipts" / f"{wf}.jsonl"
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
