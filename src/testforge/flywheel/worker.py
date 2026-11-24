"""Crash-safe unattended Flywheel Worker owning queue, GPU scheduling, and verdicts.

Bridges `HypothesisLedger`, `CaseLibraryStore`, `ReadOnlyEvalBoundary`,
`FreeGPUScheduler`, and pluggable execution/eval adapters under a non-blocking
single-instance lock (`<worker_dir>/.worker.lock`) and atomic JSON job state
files (`tmp + os.replace()`).
"""

from __future__ import annotations

import fcntl
import json
import os
import time
import uuid
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Iterator, Mapping, Sequence

from testforge.box.cases import CaseLibraryStore, ExperimentEntry
from testforge.flywheel.adapters import (
    FreeGPUScheduler,
    RunHandle,
    SealedEvalOutcome,
    SparkTestForgeTrainAdapter,
    SubprocessCommandAdapter,
    TernDecisionIndexEvalAdapter,
    TernLocalCycleAdapter,
)
from testforge.flywheel.orchestrator import (
    FlywheelOrchestrator,
    HypothesisLedger,
    HypothesisRecord,
    MultiMetricPromotionGate,
    ReadOnlyEvalBoundary,
)


class WorkerLockContentionError(RuntimeError):
    """Raised when another FlywheelWorker instance already holds `.worker.lock`."""


TERMINAL_STATES: frozenset[str] = frozenset({"verdict_recorded", "failed", "aborted"})
ACTIVE_STATES: frozenset[str] = frozenset({"running_train", "running_eval"})
PENDING_STATES: frozenset[str] = frozenset({"queued", "preflight_blocked"})


def _atomic_write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f".{path.name}.{uuid.uuid4().hex[:8]}.tmp"
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, path)


@dataclass
class FlywheelJobRecord:
    job_id: str
    hypothesis_id: str
    hypothesis: dict[str, Any]
    experiment_id: str = ""
    state: str = "queued"
    train_adapter: str = "spark_testforge_train"
    eval_adapter: str = "tern_di_eval"
    job_spec: dict[str, Any] = field(default_factory=dict)
    train_handle: dict[str, Any] | None = None
    eval_handle: dict[str, Any] | None = None
    retries: int = 0
    max_retries: int = 1
    gpu_hours: float = 0.0
    last_message: str = ""
    preflight_reasons: list[dict[str, Any]] = field(default_factory=list)
    verdict: dict[str, Any] | None = None
    created_ts: float = field(default_factory=time.time)
    updated_ts: float = field(default_factory=time.time)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, obj: Mapping[str, Any]) -> "FlywheelJobRecord":
        return cls(
            job_id=str(obj["job_id"]),
            hypothesis_id=str(obj["hypothesis_id"]),
            hypothesis=dict(obj["hypothesis"]),
            experiment_id=str(obj.get("experiment_id") or ""),
            state=str(obj.get("state") or "queued"),
            train_adapter=str(obj.get("train_adapter") or "spark_testforge_train"),
            eval_adapter=str(obj.get("eval_adapter") or "tern_di_eval"),
            job_spec=dict(obj.get("job_spec") or {}),
            train_handle=dict(obj["train_handle"]) if isinstance(obj.get("train_handle"), Mapping) else None,
            eval_handle=dict(obj["eval_handle"]) if isinstance(obj.get("eval_handle"), Mapping) else None,
            retries=int(obj.get("retries") or 0),
            max_retries=int(obj.get("max_retries") or 1),
            gpu_hours=float(obj.get("gpu_hours") or 0.0),
            last_message=str(obj.get("last_message") or ""),
            preflight_reasons=list(obj.get("preflight_reasons") or []),
            verdict=dict(obj["verdict"]) if isinstance(obj.get("verdict"), Mapping) else None,
            created_ts=float(obj.get("created_ts") or 0.0),
            updated_ts=float(obj.get("updated_ts") or 0.0),
        )


class FlywheelWorker:
    """Persistent crash-safe flywheel loop connecting TestForge Box/Ledger & Spark/Tern runners."""

    def __init__(
        self,
        *,
        box_data_dir: str | Path = "box_data",
        worker_dir: str | Path | None = None,
        eval_root: str | Path = "workflows",
        fleet_config_path: str | Path = "configs/dgx_spark_fleet.json",
        allowed_hosts: Sequence[str] | None = None,
        scheduler: FreeGPUScheduler | None = None,
        gate: MultiMetricPromotionGate | None = None,
        train_adapters: Mapping[str, Any] | None = None,
        eval_adapters: Mapping[str, Any] | None = None,
        auto_promote: bool = False,
        require_complete_index_for_promote: bool = True,
        max_concurrent_jobs: int = 1,
    ):
        self.box_data_dir = Path(box_data_dir)
        self.worker_dir = Path(worker_dir) if worker_dir is not None else (self.box_data_dir / "worker")
        self.jobs_dir = self.worker_dir / "jobs"
        self.events_path = self.worker_dir / "events.jsonl"
        self.lock_path = self.worker_dir / ".worker.lock"
        self.jobs_dir.mkdir(parents=True, exist_ok=True)

        self.store = CaseLibraryStore(self.box_data_dir)
        self.ledger = HypothesisLedger(self.box_data_dir / "flywheel_ledger.jsonl")
        self.boundary = ReadOnlyEvalBoundary(eval_root=eval_root)
        self.orchestrator = FlywheelOrchestrator(
            boundary=self.boundary,
            ledger=self.ledger,
            gate=gate or MultiMetricPromotionGate(),
        )
        self.scheduler = scheduler or FreeGPUScheduler(
            fleet_config_path=fleet_config_path,
            allowed_hosts=allowed_hosts,
        )
        self.train_adapters: dict[str, Any] = {
            SparkTestForgeTrainAdapter.name: SparkTestForgeTrainAdapter(),
            SubprocessCommandAdapter.name: SubprocessCommandAdapter(),
        }
        if train_adapters:
            self.train_adapters.update(dict(train_adapters))

        self.eval_adapters: dict[str, Any] = {
            TernDecisionIndexEvalAdapter.name: TernDecisionIndexEvalAdapter(),
        }
        if eval_adapters:
            self.eval_adapters.update(dict(eval_adapters))

        self.auto_promote = bool(auto_promote)
        self.require_complete_index_for_promote = bool(require_complete_index_for_promote)
        self.max_concurrent_jobs = max(1, int(max_concurrent_jobs))

    @contextmanager
    def _tick_lock(self) -> Iterator[None]:
        self.worker_dir.mkdir(parents=True, exist_ok=True)
        with self.lock_path.open("a+", encoding="utf-8") as lock_fh:
            try:
                fcntl.flock(lock_fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as exc:
                raise WorkerLockContentionError(
                    f"Another FlywheelWorker holds '{self.lock_path}'"
                ) from exc
            try:
                lock_fh.seek(0)
                lock_fh.truncate()
                lock_fh.write(f"pid={os.getpid()} ts={time.time():.3f}\n")
                lock_fh.flush()
                yield
            finally:
                fcntl.flock(lock_fh.fileno(), fcntl.LOCK_UN)

    def _is_locked_now(self) -> bool:
        if not self.lock_path.exists():
            return False
        with self.lock_path.open("a+", encoding="utf-8") as lock_fh:
            try:
                fcntl.flock(lock_fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                return True
            else:
                fcntl.flock(lock_fh.fileno(), fcntl.LOCK_UN)
                return False

    def _append_event(self, event_type: str, job_id: str, detail: Mapping[str, Any] | None = None) -> None:
        self.events_path.parent.mkdir(parents=True, exist_ok=True)
        row = {
            "ts": time.time(),
            "event": event_type,
            "job_id": job_id,
            "detail": dict(detail or {}),
        }
        with self.events_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")

    def _job_path(self, job_id: str) -> Path:
        return self.jobs_dir / f"{job_id}.json"

    def _save_job(self, job: FlywheelJobRecord) -> FlywheelJobRecord:
        job.updated_ts = time.time()
        _atomic_write_json(self._job_path(job.job_id), job.to_dict())
        return job

    def list_jobs(self) -> list[FlywheelJobRecord]:
        jobs = [
            FlywheelJobRecord.from_dict(json.loads(p.read_text(encoding="utf-8")))
            for p in sorted(self.jobs_dir.glob("*.json"))
        ]
        jobs.sort(key=lambda j: (j.created_ts, j.job_id))
        return jobs

    def _reload_ledger(self) -> None:
        self.ledger = HypothesisLedger(self.box_data_dir / "flywheel_ledger.jsonl")
        self.orchestrator = FlywheelOrchestrator(
            boundary=self.boundary,
            ledger=self.ledger,
            gate=self.orchestrator.gate,
        )

    def _datasets_for_spec(self, job_spec: Mapping[str, Any]) -> list[str]:
        ds = [str(x) for x in (job_spec.get("datasets_used") or [])]
        for key in ("train_parquets", "val_parquets", "cal_parquets", "control_train_parquets"):
            ds.extend(str(x) for x in (job_spec.get(key) or []))
        return ds

    def enqueue_hypothesis(
        self,
        hypothesis: HypothesisRecord,
        *,
        job_spec: Mapping[str, Any],
        experiment_id: str | None = None,
        incumbent_release_id: str = "breadth-500k-tool15-192k",
        candidate_release_id: str | None = None,
        train_adapter: str = "spark_testforge_train",
        eval_adapter: str = "tern_di_eval",
        max_retries: int = 1,
        job_id: str | None = None,
    ) -> FlywheelJobRecord:
        """Validates against `FlywheelOrchestrator` & atomically persists a queued worker job."""
        self._reload_ledger()
        files_to_modify = [str(x) for x in (job_spec.get("files_to_modify") or [])]
        datasets_used = self._datasets_for_spec(job_spec)

        ok, msg = self.orchestrator.register_and_validate(
            hypothesis,
            files_to_modify=files_to_modify,
            datasets_used=datasets_used,
        )
        if not ok:
            raise ValueError(msg)

        exp_id = str(experiment_id or f"EXP-{hypothesis.hypothesis_id}")
        exp_path = self.box_data_dir / "experiments" / f"{exp_id}.json"
        if not exp_path.exists():
            exp = ExperimentEntry(
                experiment_id=exp_id,
                incumbent_release_id=str(job_spec.get("incumbent_release_id") or incumbent_release_id),
                candidate_release_id=candidate_release_id or job_spec.get("candidate_release_id") or hypothesis.hypothesis_id.lower(),
                hypothesis=hypothesis.expected_delta,
                control_description=str(job_spec.get("control_description") or hypothesis.rollback_rule),
                case_family_ids=[hypothesis.target_slice],
                status="proposed",
                metrics_delta=dict(hypothesis.metrics),
                cost={"reviewer_hours": 0.0, "teacher_calls": float(job_spec.get("teacher_calls") or 0.0), "gpu_hours": 0.0},
                verdict_note="Queued in TestForge FlywheelWorker.",
            )
            self.store.save_experiment(exp)

        jid = str(job_id or f"job-{hypothesis.hypothesis_id.lower()}-{hypothesis.fingerprint[:8]}")
        spec_copy = dict(job_spec)
        spec_copy.setdefault("candidate_release_id", candidate_release_id or hypothesis.hypothesis_id.lower())
        spec_copy.setdefault("incumbent_release_id", incumbent_release_id)
        job = FlywheelJobRecord(
            job_id=jid,
            hypothesis_id=hypothesis.hypothesis_id,
            hypothesis=asdict(hypothesis),
            experiment_id=exp_id,
            state="queued",
            train_adapter=str(spec_copy.get("train_adapter") or train_adapter),
            eval_adapter=str(spec_copy.get("eval_adapter") or eval_adapter),
            job_spec=spec_copy,
            max_retries=int(max_retries),
            last_message="queued",
        )
        self._save_job(job)
        self._append_event("enqueued", jid, {"hypothesis_id": hypothesis.hypothesis_id, "experiment_id": exp_id})
        return job

    def import_tern_backlog(
        self,
        backlog_path: str | Path,
        *,
        extra_job_spec: Mapping[str, Any] | None = None,
        experiment_id: str | None = None,
    ) -> FlywheelJobRecord:
        """Imports a Tern `backlog.json` entry (read-only) and enqueues it in TestForge."""
        hyp, spec = TernLocalCycleAdapter.import_tern_backlog_to_hypothesis(backlog_path)
        if extra_job_spec:
            spec.update(dict(extra_job_spec))
        return self.enqueue_hypothesis(
            hyp,
            job_spec=spec,
            experiment_id=experiment_id or f"EXP-TERN-{hyp.patch_scope.get('source_backlog_id', 'item').upper()}",
            incumbent_release_id=str(spec.get("incumbent_release_id") or "20.92"),
            candidate_release_id=str(spec.get("candidate_release_id") or hyp.hypothesis_id.lower()),
        )

    def sync_queue_from_ledger(self, *, persist: bool = True) -> list[str]:
        """Ingests open `proposed` ledger hypotheses that do not yet have a worker job."""
        self._reload_ledger()
        latest_by_hyp: dict[str, HypothesisRecord] = {}
        for rec in self.ledger.records:
            latest_by_hyp[rec.hypothesis_id] = rec

        existing_hyp_ids = {j.hypothesis_id for j in self.list_jobs()}
        exps = {e["experiment_id"]: e for e in self.store.list_experiments()}
        ingested: list[str] = []

        for hid, rec in latest_by_hyp.items():
            if rec.status != "proposed" or hid in existing_hyp_ids:
                continue

            # Match existing experiment entry by patch turn/id suffix if available
            matched_exp_id = ""
            turn_name = str(rec.patch_scope.get("turn") or "")
            for eid, eobj in sorted(exps.items()):
                if hid.endswith(eid.split("-")[-1]) or (turn_name and turn_name in json.dumps(eobj)):
                    matched_exp_id = eid
                    break

            spec: dict[str, Any] = {
                "datasets_used": [turn_name] if turn_name else [],
                "candidate_release_id": exps[matched_exp_id]["candidate_release_id"] if matched_exp_id else hid.lower(),
                "incumbent_release_id": exps[matched_exp_id]["incumbent_release_id"] if matched_exp_id else "breadth-500k-tool15-192k",
                "baseline_metrics": {
                    "decision_index": float(rec.metrics.get("baseline_di", 0.0)),
                    "s_sentinel": float(rec.metrics.get("baseline_di", 0.0)) / 100.0,
                }
                if "baseline_di" in rec.metrics
                else {},
            }
            if turn_name:
                spec["train_parquets"] = [f"/data/{turn_name}/*_train.parquet"]
                spec["val_parquets"] = [f"/data/{turn_name}/*_val.parquet"]

            blocked_reason = ""
            if self.ledger.is_duplicate_dead(rec):
                blocked_reason = f"Duplicate dead hypothesis '{rec.fingerprint}'"
            else:
                ok_ds, msg_ds = self.boundary.check_walled_not_accessed(self._datasets_for_spec(spec))
                if not ok_ds:
                    blocked_reason = msg_ds

            jid = f"job-{hid.lower()}-{rec.fingerprint[:8]}"
            job = FlywheelJobRecord(
                job_id=jid,
                hypothesis_id=hid,
                hypothesis=asdict(rec),
                experiment_id=matched_exp_id,
                state="aborted" if blocked_reason else "queued",
                job_spec=spec,
                last_message=blocked_reason or "synced from HypothesisLedger",
            )
            if persist:
                self._save_job(job)
                self._append_event("synced_from_ledger", jid, {"hypothesis_id": hid, "state": job.state})
            ingested.append(jid)
        return ingested

    def _update_experiment_record(
        self,
        job: FlywheelJobRecord,
        *,
        status: str,
        metrics_delta: Mapping[str, Any],
        verdict_note: str,
    ) -> None:
        if not job.experiment_id:
            return
        exp_path = self.box_data_dir / "experiments" / f"{job.experiment_id}.json"
        if exp_path.exists():
            raw = json.loads(exp_path.read_text(encoding="utf-8"))
            cost = dict(raw.get("cost") or {})
            cost["gpu_hours"] = round(float(cost.get("gpu_hours") or 0.0) + float(job.gpu_hours), 4)
            entry = ExperimentEntry(
                experiment_id=raw["experiment_id"],
                incumbent_release_id=raw["incumbent_release_id"],
                candidate_release_id=raw.get("candidate_release_id"),
                hypothesis=raw["hypothesis"],
                control_description=raw["control_description"],
                case_family_ids=list(raw.get("case_family_ids") or []),
                status=status,
                metrics_delta=dict(metrics_delta),
                cost=cost,
                verdict_note=verdict_note,
                created_ts=float(raw.get("created_ts") or time.time()),
            )
            self.store.save_experiment(entry)

    def _abort_job(self, job: FlywheelJobRecord, reason: str) -> None:
        hyp = HypothesisRecord(**job.hypothesis)
        aborted_rec = HypothesisRecord(
            hypothesis_id=hyp.hypothesis_id,
            target_slice=hyp.target_slice,
            expected_delta=hyp.expected_delta,
            patch_scope=hyp.patch_scope,
            rollback_rule=hyp.rollback_rule,
            status="aborted",
            metrics=dict(hyp.metrics),
            fingerprint=hyp.fingerprint,
        )
        self.ledger.append(aborted_rec)
        self._update_experiment_record(
            job,
            status="rejected",
            metrics_delta={"error": reason},
            verdict_note=f"Worker aborted '{job.job_id}': {reason}",
        )
        job.state = "failed"
        job.last_message = reason
        self._save_job(job)
        self._append_event("job_failed", job.job_id, {"reason": reason})

    def _record_verdict(self, job: FlywheelJobRecord, outcome: SealedEvalOutcome) -> dict[str, Any]:
        hyp = HypothesisRecord(**job.hypothesis)
        decision = self.orchestrator.finalize_run(
            hyp,
            outcome.baseline_metrics,
            outcome.candidate_metrics,
        )
        promoted_release = False
        promo_note = "no auto-promote"
        cand_rel = str(job.job_spec.get("candidate_release_id") or "")

        if decision.promote and self.auto_promote:
            if self.require_complete_index_for_promote and not outcome.complete_public_index:
                promo_note = "promotion blocked: Step One requires complete 140,178-request Decision Index 0.3"
            elif cand_rel and any(r["release_id"] == cand_rel for r in self.store.list_releases()):
                cur_rel = self.store.get_installed_release_id()
                self.store.stage_and_promote_release(
                    release_id=cand_rel,
                    expected_current_release_id=cur_rel,
                    approver="flywheel-worker",
                )
                promoted_release = True
                promo_note = f"CAS-promoted release '{cand_rel}' over '{cur_rel}'"
            else:
                promo_note = f"release bundle '{cand_rel}' not yet packaged in releases/"

        verdict_obj = {
            "promote": bool(decision.promote),
            "reasons": list(decision.reasons),
            "require_human_heldout_audit": bool(decision.require_human_heldout_audit),
            "complete_public_index": bool(outcome.complete_public_index),
            "predictions_sha256": outcome.predictions_sha256,
            "promoted_release": promoted_release,
            "promotion_note": promo_note,
            "candidate_metrics": dict(outcome.candidate_metrics),
        }
        status_str = "promoted" if decision.promote else "rejected"
        self._update_experiment_record(
            job,
            status=status_str,
            metrics_delta={
                **outcome.candidate_metrics,
                "reasons": list(decision.reasons),
                "complete_public_index": outcome.complete_public_index,
                "predictions_sha256": outcome.predictions_sha256,
            },
            verdict_note="; ".join(decision.reasons) + f" ({promo_note})",
        )
        job.verdict = verdict_obj
        job.state = "verdict_recorded"
        job.last_message = f"{status_str}: {'; '.join(decision.reasons)}"
        self._save_job(job)
        self._append_event("verdict_recorded", job.job_id, verdict_obj)
        return verdict_obj

    def _active_leased_hosts(self, jobs: Sequence[FlywheelJobRecord]) -> list[str]:
        leased: list[str] = []
        for j in jobs:
            if j.state in ACTIVE_STATES:
                for hd in (j.train_handle, j.eval_handle):
                    if isinstance(hd, Mapping) and hd.get("host") and hd.get("host") != "local":
                        leased.append(str(hd["host"]))
        return leased

    def tick(self, *, dry_run: bool = False) -> dict[str, Any]:
        """Runs one crash-safe scheduling & verification pass under `.worker.lock`."""
        with self._tick_lock():
            synced = self.sync_queue_from_ledger(persist=not dry_run)
            jobs = self.list_jobs()
            actions: list[dict[str, Any]] = []

            if dry_run:
                leased = self._active_leased_hosts(jobs)
                pending = [j for j in jobs if j.state in PENDING_STATES]
                alloc, statuses = self.scheduler.allocate_free_gpu(leased_hosts=leased)
                active_cnt = sum(1 for j in jobs if j.state in ACTIVE_STATES)
                preview_target = pending[0].job_id if (pending and active_cnt < self.max_concurrent_jobs) else None
                return {
                    "dry_run": True,
                    "synced_hypotheses": synced,
                    "active_jobs": [j.job_id for j in jobs if j.state in ACTIVE_STATES],
                    "pending_jobs": [j.job_id for j in pending],
                    "would_launch_job_id": preview_target if alloc is not None else None,
                    "allocated_host": alloc.host if alloc is not None else None,
                    "fleet_statuses": statuses,
                }

            # 1. Poll active eval jobs -> verify seals -> record final verdicts
            for job in jobs:
                if job.state != "running_eval" or not job.eval_handle:
                    continue
                ev_adapter = self.eval_adapters.get(job.eval_adapter)
                if ev_adapter is None:
                    self._abort_job(job, f"Unknown eval adapter '{job.eval_adapter}'")
                    continue
                ev_handle = RunHandle.from_dict(job.eval_handle)
                ev_state, outcome = ev_adapter.poll_and_verify(ev_handle, job_spec=job.job_spec)
                if ev_state == "running":
                    actions.append({"job_id": job.job_id, "action": "eval_running"})
                    continue
                if ev_state == "completed" and outcome is not None and outcome.passed_seal:
                    verdict = self._record_verdict(job, outcome)
                    actions.append({"job_id": job.job_id, "action": "verdict_recorded", **verdict})
                else:
                    reason = outcome.seal_reason if outcome else "Sealed evaluation failed"
                    self._abort_job(job, reason)
                    actions.append({"job_id": job.job_id, "action": "eval_failed", "reason": reason})

            # 2. Poll active train jobs -> advance to eval (or retry/fail)
            jobs = self.list_jobs()
            for job in jobs:
                if job.state != "running_train" or not job.train_handle:
                    continue
                tr_adapter = self.train_adapters.get(job.train_adapter)
                if tr_adapter is None:
                    self._abort_job(job, f"Unknown train adapter '{job.train_adapter}'")
                    continue
                tr_handle = RunHandle.from_dict(job.train_handle)
                poll_res = tr_adapter.poll(tr_handle)
                job.gpu_hours = max(job.gpu_hours, float(poll_res.gpu_hours))

                if poll_res.state == "running":
                    job.last_message = poll_res.detail
                    self._save_job(job)
                    actions.append({"job_id": job.job_id, "action": "train_running", "host": tr_handle.host})
                elif poll_res.state == "completed":
                    ev_adapter = self.eval_adapters.get(job.eval_adapter)
                    if ev_adapter is None:
                        self._abort_job(job, f"Unknown eval adapter '{job.eval_adapter}'")
                        continue
                    ev_handle = ev_adapter.launch(tr_handle, job.job_spec, dry_run=False)
                    job.eval_handle = ev_handle.to_dict()
                    job.state = "running_eval"
                    job.last_message = "training completed; launched sealed eval"
                    self._save_job(job)
                    self._append_event("eval_started", job.job_id, {"eval_dir": ev_handle.remote_run_dir})
                    actions.append({"job_id": job.job_id, "action": "eval_started", "eval_dir": ev_handle.remote_run_dir})
                else:
                    # Failed or vanished container
                    if job.retries < job.max_retries:
                        job.retries += 1
                        job.train_handle = None
                        job.state = "queued"
                        job.last_message = f"retrying ({job.retries}/{job.max_retries}): {poll_res.detail}"
                        self._save_job(job)
                        self._append_event("train_retry", job.job_id, {"retries": job.retries, "detail": poll_res.detail})
                        actions.append({"job_id": job.job_id, "action": "train_retry", "retries": job.retries})
                    else:
                        self._abort_job(job, poll_res.detail or f"train_{poll_res.state}")
                        actions.append({"job_id": job.job_id, "action": "train_failed", "reason": poll_res.detail})

            # 3. Launch pending queued/preflight_blocked jobs if capacity & free GPU exist
            jobs = self.list_jobs()
            active_cnt = sum(1 for j in jobs if j.state in ACTIVE_STATES)
            leased = self._active_leased_hosts(jobs)
            pending = [j for j in jobs if j.state in PENDING_STATES]

            for job in pending:
                if active_cnt >= self.max_concurrent_jobs:
                    break
                hyp = HypothesisRecord(**job.hypothesis)
                if self.ledger.is_duplicate_dead(hyp):
                    self._abort_job(job, f"Duplicate dead hypothesis '{hyp.fingerprint}'")
                    actions.append({"job_id": job.job_id, "action": "aborted_duplicate_dead"})
                    continue
                ok_ds, msg_ds = self.boundary.check_walled_not_accessed(self._datasets_for_spec(job.job_spec))
                if not ok_ds:
                    self._abort_job(job, msg_ds)
                    actions.append({"job_id": job.job_id, "action": "aborted_boundary"})
                    continue
                if self.ledger.promoted_count_since_last_audit() >= self.orchestrator.gate.audit_every_n_promotions:
                    job.state = "preflight_blocked"
                    job.last_message = "Paused: mandatory human mix_heldout audit required before further promotions."
                    self._save_job(job)
                    actions.append({"job_id": job.job_id, "action": "preflight_blocked_audit"})
                    continue

                alloc, statuses = self.scheduler.allocate_free_gpu(leased_hosts=leased)
                if alloc is None:
                    job.state = "preflight_blocked"
                    job.preflight_reasons = statuses
                    job.last_message = "no eligible free Spark GPU passes safety preflight"
                    self._save_job(job)
                    self._append_event("preflight_blocked", job.job_id, {"nodes": statuses})
                    actions.append({"job_id": job.job_id, "action": "preflight_blocked", "nodes": statuses})
                    break

                tr_adapter = self.train_adapters.get(job.train_adapter)
                if tr_adapter is None:
                    self._abort_job(job, f"Unknown train adapter '{job.train_adapter}'")
                    continue

                tr_handle = tr_adapter.launch(job.job_spec, alloc, job_id=job.job_id, dry_run=False)
                job.train_handle = tr_handle.to_dict()
                job.state = "running_train"
                job.preflight_reasons = []
                job.last_message = f"launched on {alloc.host} ({tr_handle.container_name or tr_handle.remote_run_dir})"
                self._save_job(job)
                self._append_event("train_started", job.job_id, {"host": alloc.host, "container": tr_handle.container_name})
                actions.append({"job_id": job.job_id, "action": "train_started", "host": alloc.host})
                leased.append(alloc.host)
                active_cnt += 1

            return {
                "dry_run": False,
                "synced_hypotheses": synced,
                "actions": actions,
                "counts_by_state": self._count_states(self.list_jobs()),
            }

    @staticmethod
    def _count_states(jobs: Sequence[FlywheelJobRecord]) -> dict[str, int]:
        counts: dict[str, int] = {}
        for j in jobs:
            counts[j.state] = counts.get(j.state, 0) + 1
        return counts

    def run_watch(
        self,
        *,
        interval_sec: float = 60.0,
        max_ticks: int | None = None,
        dry_run: bool = False,
        verbose: bool = True,
    ) -> list[dict[str, Any]]:
        """Runs unattended tick loop releasing `.worker.lock` between intervals."""
        history: list[dict[str, Any]] = []
        tick_num = 0
        try:
            while max_ticks is None or tick_num < max_ticks:
                tick_num += 1
                res = self.tick(dry_run=dry_run)
                history.append(res)
                if verbose:
                    print(f"[worker:tick {tick_num}] {json.dumps(res)}", flush=True)
                if max_ticks is not None and tick_num >= max_ticks:
                    break
                time.sleep(max(0.1, float(interval_sec)))
        except KeyboardInterrupt:
            pass
        return history

    def get_status(self, *, probe_fleet: bool = True) -> dict[str, Any]:
        """Returns unified queue, lock, ledger audit, and optional live fleet eligibility state."""
        self._reload_ledger()
        jobs = self.list_jobs()
        leased = self._active_leased_hosts(jobs)
        fleet_info: dict[str, Any] | None = None
        if probe_fleet:
            eligible, statuses = self.scheduler.evaluate_fleet(leased_hosts=leased)
            fleet_info = {
                "eligible_hosts": [a.to_dict() for a in eligible],
                "nodes": statuses,
            }
        return {
            "box_data_dir": str(self.box_data_dir),
            "worker_dir": str(self.worker_dir),
            "lock_active": self._is_locked_now(),
            "promoted_since_last_audit": self.ledger.promoted_count_since_last_audit(),
            "audit_every_n_promotions": self.orchestrator.gate.audit_every_n_promotions,
            "ledger_total_records": len(self.ledger.records),
            "counts_by_state": self._count_states(jobs),
            "jobs": [
                {
                    "job_id": j.job_id,
                    "hypothesis_id": j.hypothesis_id,
                    "experiment_id": j.experiment_id,
                    "state": j.state,
                    "retries": j.retries,
                    "gpu_hours": round(j.gpu_hours, 4),
                    "last_message": j.last_message,
                }
                for j in jobs
            ],
            "fleet": fleet_info,
        }
