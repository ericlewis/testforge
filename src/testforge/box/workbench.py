"""Zero-Build Python Local Server & Autonomous TypeSafe-in-a-Box Control Plane.

Exposes the self-driving TypeSafe-in-a-Box company loop, auto-workflow builder,
7-probe Intervention Bench, Git + SQLite lineage, sealed evaluation receipts,
official DI 0.3 leaderboard, and live 16-GPU cluster telemetry across 5 views:
  1. Company HQ               — autonomous 6-stage loop, north-star pillars, live traffic & feed
  2. Auto-Onboard & Workbench — zero-config raw text -> workflow, 1-click mutations, 7-probe bench
  3. Case Factory & Lineage   — interactive Incident -> Family -> Experiment -> Release graph & ledger
  4. Releases, Receipts & SDK — Step One gate, 4 claims, sealed receipts, thermometer, shadow & CAS
  5. Compute Fleet & DI 0.3   — 8x RTX PRO 6000 + 8x DGX Spark telemetry, worker & DI 0.3 leaderboard
"""

from __future__ import annotations

import fcntl
import json
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Iterable
from urllib.parse import parse_qs, urlparse, urlsplit

from testforge.box.autopilot import (
    CompanyAutopilot,
    auto_build_workflow_from_raw_input,
    auto_diagnose_state,
    save_auto_workflow_dir,
)
from testforge.box.cases import (
    CaseLibraryStore,
    IncidentRecord,
    ReleaseConflictError,
    make_incident_id,
    validate_record_id,
)
from testforge.box.demo_seed import get_historical_step_one_status
from testforge.box.engines import (
    ALLOWED_HERB_MODELS,
    HERB_SYSTEMONE_URL,
    EngineRegistry,
    EntityBindingDemoEngine,
    HerbSystemOneEngineAdapter,
    build_default_engine_registry,
)
from testforge.box.identities import compute_visible_state_id
from testforge.box.interventions import InterventionBench
from testforge.box.live_telemetry import LiveClusterPoller, scan_official_di03_leaderboard
from testforge.box.presets import build_herb_presets
from testforge.box.releases import ShadowModeRunner, compute_company_metrics
from testforge.box.scorecard import build_benchmarks_scorecard
from testforge.box.sealed_eval import check_promotion_gates
from testforge.box.swarm_hq import SwarmHQService
from testforge.box.ui_template import WORKBENCH_HTML
from testforge.box.workflows import WorkflowPackage, list_workflows, run_workflow
from testforge.flywheel.orchestrator import HypothesisLedger
from testforge.flywheel.turn_runner import diagnose_decision_index_deficits
from testforge.flywheel.worker import FlywheelJobRecord, FlywheelWorker

_WORKBENCH_HTML = WORKBENCH_HTML


class WorkbenchApp:
    """Host-owned stateful service controller (owns all metric arithmetic, budgets & release gates)."""

    def __init__(
        self,
        workflows_dir: str | Path,
        box_data_dir: str | Path,
        engine_registry: EngineRegistry | None = None,
        runs_dir: str | Path | None = None,
        swarm_hq: SwarmHQService | None = None,
    ):
        self.workflows_dir = Path(workflows_dir).resolve()
        self.runs_dir = Path(runs_dir).resolve() if runs_dir else (self.workflows_dir.parent / "runs").resolve()
        self.store = CaseLibraryStore(box_data_dir)
        self.engines = engine_registry or build_default_engine_registry()
        for v3_slug in ("herb-150m-v0.3", "tern-150m-v0.3"):
            if (self.store.root / "releases" / f"{v3_slug}.json").is_file() and v3_slug not in self.engines.list_ids():
                self.engines.register(EntityBindingDemoEngine(v3_slug, mode="candidate_v0_3"))
        self.poller = LiveClusterPoller(ttl_seconds=15.0, runs_dir=self.runs_dir)
        self.workflows: dict[str, WorkflowPackage] = {
            w.workflow_id: w for w in list_workflows(self.workflows_dir)
        }
        auto_wf_root = self.store.root / "autopilot" / "workflows"
        if auto_wf_root.is_dir():
            for w in list_workflows(auto_wf_root):
                self.workflows[w.workflow_id] = w
        self.autopilot = CompanyAutopilot(self)
        self.swarm_hq = swarm_hq or SwarmHQService(self.store.root)

    def _load_step_one_status(self) -> dict[str, Any]:
        custom = self.store.root / "step_one_status.json"
        if custom.is_file():
            try:
                return json.loads(custom.read_text(encoding="utf-8"))
            except Exception:
                pass
        return get_historical_step_one_status()

    def get_leaderboard(self) -> dict[str, Any]:
        lb = scan_official_di03_leaderboard(self.runs_dir)
        deficit_diag = None
        best_150 = lb.get("best_150m")
        if best_150 and best_150.get("source_relpath") and self.runs_dir.is_dir():
            scores_p = self.runs_dir / str(best_150["source_relpath"])
            if scores_p.is_file():
                try:
                    deficit_diag = diagnose_decision_index_deficits(
                        json.loads(scores_p.read_text(encoding="utf-8")),
                        top_n=10,
                    )
                except Exception:
                    deficit_diag = None
        lb["deficit_diagnosis"] = deficit_diag
        return lb

    def get_live_telemetry(self, *, force: bool = False) -> dict[str, Any]:
        return self.poller.poll(force=force)

    def _read_worker_summary_readonly(self) -> dict[str, Any]:
        worker_dir = self.store.root / "worker"
        jobs_dir = worker_dir / "jobs"
        lock_path = worker_dir / ".worker.lock"
        ledger_path = self.store.root / "flywheel_ledger.jsonl"

        ledger = HypothesisLedger(ledger_path) if ledger_path.is_file() else None
        ledger_recs = ledger.records if ledger is not None else []
        promoted_since_audit = ledger.promoted_count_since_last_audit() if ledger is not None else 0

        lock_active = False
        if lock_path.is_file():
            try:
                with lock_path.open("a+", encoding="utf-8") as fh:
                    try:
                        fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                    except BlockingIOError:
                        lock_active = True
                    else:
                        fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
            except Exception:
                lock_active = False

        jobs: list[FlywheelJobRecord] = []
        if jobs_dir.is_dir():
            for p in sorted(jobs_dir.glob("*.json")):
                try:
                    jobs.append(FlywheelJobRecord.from_dict(json.loads(p.read_text(encoding="utf-8"))))
                except Exception:
                    continue
            jobs.sort(key=lambda j: (j.created_ts, j.job_id))

        counts_by_state: dict[str, int] = {}
        for j in jobs:
            counts_by_state[j.state] = counts_by_state.get(j.state, 0) + 1

        return {
            "box_data_dir": str(self.store.root),
            "worker_dir": str(worker_dir),
            "lock_active": lock_active,
            "promoted_since_last_audit": promoted_since_audit,
            "audit_every_n_promotions": 12,
            "ledger_total_records": len(ledger_recs),
            "counts_by_state": counts_by_state,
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
            "fleet": None,
        }

    def get_company_snapshot(self) -> dict[str, Any]:
        fw_ledger_p = self.store.root / "flywheel_ledger.jsonl"
        fw_recs = HypothesisLedger(fw_ledger_p).records if fw_ledger_p.is_file() else []
        ap_recs = HypothesisLedger(self.autopilot.ledger_path).records if self.autopilot.ledger_path.is_file() else []
        merged_ledger = [
            {
                "hypothesis_id": r.hypothesis_id,
                "target_slice": r.target_slice,
                "expected_delta": r.expected_delta,
                "status": r.status,
                "created_ts": r.created_ts,
                "source": "flywheel",
            }
            for r in fw_recs
        ] + [
            {
                "hypothesis_id": r.hypothesis_id,
                "target_slice": r.target_slice,
                "expected_delta": r.expected_delta,
                "status": r.status,
                "created_ts": r.created_ts,
                "source": "autopilot",
            }
            for r in ap_recs
        ]
        merged_ledger.sort(key=lambda x: float(x.get("created_ts") or 0.0), reverse=True)
        return {
            "autopilot": self.autopilot.snapshot(),
            "worker_summary": self._read_worker_summary_readonly(),
            "merged_ledger": merged_ledger,
            "sealed_eval_latest": self.autopilot.get_latest_sealed_eval(),
            "company_metrics": compute_company_metrics(self.store),
            "installed_release_id": self.store.get_installed_release_id(),
            "active_pointer": self.store.read_active_pointer(),
            "step_one_status": self._load_step_one_status(),
        }

    def snapshot_state(self) -> dict[str, Any]:
        return {
            "workflows": [w.to_manifest_dict() for w in self.workflows.values()],
            "releases": self.store.list_releases(),
            "installed_release_id": self.store.get_installed_release_id(),
            "active_pointer": self.store.read_active_pointer(),
            "available_engines": self.engines.list_ids(),
            "incidents": self.store.list_incidents(),
            "case_families": self.store.list_case_families(),
            "experiments": self.store.list_experiments(),
            "company_metrics": compute_company_metrics(self.store),
            "step_one_status": self._load_step_one_status(),
        }

    def compare_releases(
        self,
        workflow_id: str,
        state: dict[str, Any],
        release_a: str,
        release_b: str,
    ) -> dict[str, Any]:
        wf = self.workflows[workflow_id]
        trace_a = run_workflow(wf, self.engines.get(release_a), state)
        trace_b = run_workflow(wf, self.engines.get(release_b), state)
        return {
            "workflow_id": workflow_id,
            "release_a": trace_a.to_dict(),
            "release_b": trace_b.to_dict(),
            "action_changed": trace_a.outcome.action != trace_b.outcome.action,
        }

    def auto_diagnose(
        self,
        workflow_id: str,
        release_id: str,
        state: dict[str, Any],
        *,
        edited_state: dict[str, Any] | None = None,
        expected_action: str | None = None,
    ) -> dict[str, Any]:
        return auto_diagnose_state(
            self.workflows[workflow_id],
            self.engines.get(release_id),
            state,
            edited_state=edited_state,
            expected_action=expected_action,
        )

    def auto_onboard_workflow(
        self,
        raw_text: str,
        *,
        title: str | None = None,
        register: bool = True,
    ) -> dict[str, Any]:
        wf = auto_build_workflow_from_raw_input(raw_text, title=title)
        if register:
            save_auto_workflow_dir(wf, self.store.root / "autopilot" / "workflows")
            self.workflows[wf.workflow_id] = wf
            self.autopilot._push_event(
                "Workflow Factory",
                f"Auto-built & registered workflow '{wf.title}' ({wf.workflow_id}).",
                "ok",
                wf.workflow_id,
            )
        engines = self.engines.list_ids()
        rel_a = engines[0]
        rel_b = engines[-1]
        first_state = wf.examples[0]["state"]
        trace_a = run_workflow(wf, self.engines.get(rel_a), first_state)
        trace_b = run_workflow(wf, self.engines.get(rel_b), first_state)
        installed_id = self.store.get_installed_release_id()
        diag_rel = installed_id if installed_id in engines else rel_b
        diag = auto_diagnose_state(wf, self.engines.get(diag_rel), first_state)
        return {
            "workflow": wf.to_manifest_dict(),
            "registered": bool(register),
            "comparison": {
                "workflow_id": wf.workflow_id,
                "release_a": trace_a.to_dict(),
                "release_b": trace_b.to_dict(),
                "action_changed": trace_a.outcome.action != trace_b.outcome.action,
            },
            "diagnosis": diag,
        }

    def run_intervention(
        self,
        workflow_id: str,
        release_id: str,
        probe: str,
        state: dict[str, Any],
        *,
        edited_state: dict[str, Any] | None = None,
        field_name: str | None = None,
        remove_substring: str | None = None,
        qid: str | None = None,
    ) -> dict[str, Any]:
        bench = InterventionBench(self.workflows[workflow_id], self.engines.get(release_id))
        if probe == "menu_rotation":
            return bench.probe_menu_rotation(state, qid=qid)
        if probe == "one_fact_edit":
            return bench.probe_one_fact_edit(state, edited_state or state)
        if probe == "evidence_removal":
            return bench.probe_evidence_removal(state, field_name or "technician_notes", remove_substring)
        if probe == "wording_swap":
            return bench.probe_wording_swap(state)
        if probe == "entity_grouping":
            return bench.probe_entity_grouping(state)
        if probe == "cross_request_independence":
            unrelated = [e["state"] for e in self.workflows[workflow_id].examples[:3]]
            return bench.probe_cross_request_independence(state, unrelated)
        if probe == "geometric_rotation_pooling":
            return bench.probe_geometric_rotation_pooling(state, qid=qid)
        raise ValueError(f"Unknown probe: {probe}")

    def flag_incident(self, payload: dict[str, Any]) -> dict[str, Any]:
        wf_id = str(payload["workflow_id"])
        rel_id = str(payload["release_id"])
        state = dict(payload["state"])
        qid = str(payload["flagged_qid"])
        # A caller-chosen id may name a new incident but never replace a recorded one
        # (a replay carrying the same event_key gets the recorded incident back).
        supplied_id = payload.get("incident_id")
        incident_id = validate_record_id(supplied_id, "incident_id") if supplied_id else make_incident_id(wf_id)
        trace = run_workflow(self.workflows[wf_id], self.engines.get(rel_id), state)
        j = trace.judgments[qid]
        inc = IncidentRecord(
            incident_id=incident_id,
            workflow_id=wf_id,
            release_id=rel_id,
            state=state,
            visible_state_id=compute_visible_state_id(state),
            flagged_qid=qid,
            observed_top_id=j["top_id"],
            observed_probs=j["probs"],
            expected_option_id=str(payload["expected_option_id"]),
            supporting_visible_fact=str(payload.get("supporting_visible_fact", "")),
            reasonable_disagreement_possible=bool(payload.get("reasonable_disagreement_possible", False)),
            downstream_impact=str(payload.get("downstream_impact", "")),
            visibility_truncated=trace.visibility.any_truncated,
            disposition=payload.get("disposition", "open"),
            disposition_note=str(payload.get("disposition_note", "")),
            owner=str(payload.get("owner", "operator")),
            event_key=str(payload.get("event_key", "")),
        )
        saved = self.store.save_incident(inc, create_only=True)
        return saved.to_dict()

    def run_shadow(self, workflow_id: str, incumbent_id: str, candidate_id: str) -> dict[str, Any]:
        wf = self.workflows[workflow_id]
        states = [ex["state"] for ex in wf.examples]
        runner = ShadowModeRunner(
            workflow=wf,
            incumbent=self.engines.get(incumbent_id),
            candidate=self.engines.get(candidate_id),
            store=self.store,
        )
        return runner.run_batch(states, persist=False)

    def get_swarm_state(self, *, since: int = 0, agent: str | None = None, limit: int = 100) -> dict[str, Any]:
        return self.swarm_hq.snapshot(since=since, agent=agent, limit=limit)

    def get_swarm_inbox(
        self, *, status: str | None = None, to: str | None = None, limit: int = 50
    ) -> dict[str, Any]:
        items = self.swarm_hq.inbox.list_messages(status=status, to=to, limit=limit)
        return {
            "inbox": items,
            "pending_count": self.swarm_hq.inbox.pending_count(),
            "inbox_path": str(self.swarm_hq.inbox.path),
        }

    def post_swarm_inbox(self, payload: dict[str, Any]) -> dict[str, Any]:
        rec = self.swarm_hq.inbox.append(
            str(payload.get("message", "")),
            to=str(payload.get("to", "coordinator")),
            priority=str(payload.get("priority", "normal")),
            sender=str(payload.get("from", "founder")),
            tags=payload.get("tags") if isinstance(payload.get("tags"), list) else None,
            metadata=payload.get("metadata") if isinstance(payload.get("metadata"), dict) else None,
        )
        alert = None
        should_notify = bool(payload.get("notify", False)) or rec["priority"] in ("high", "urgent")
        if should_notify:
            sev = "critical" if rec["priority"] == "urgent" else "alert"
            alert = self.swarm_hq.alerter.dispatch(
                title=f"Founder Directive -> @{rec['to']}",
                message=rec["message"],
                severity=sev,
                agent=rec["from"],
                tags=["founder-inbox", rec["priority"]] + rec["tags"],
                dedup_key=f"founder-inbox-{rec['id']}",
            )
        return {"entry": rec, "alert": alert, "pending_count": self.swarm_hq.inbox.pending_count()}

    def ack_swarm_inbox(self, payload: dict[str, Any]) -> dict[str, Any]:
        updated = self.swarm_hq.inbox.acknowledge(
            str(payload.get("id", "")),
            status=str(payload.get("status", "acknowledged")),
            actor=str(payload.get("actor", "coordinator")),
            note=str(payload.get("note", "")),
        )
        return {"entry": updated, "pending_count": self.swarm_hq.inbox.pending_count()}

    def record_swarm_event(self, payload: dict[str, Any]) -> dict[str, Any]:
        return self.swarm_hq.record_event(
            agent=str(payload.get("agent", "")),
            text=str(payload.get("text", "")),
            seq=payload.get("seq") if isinstance(payload.get("seq"), int) else None,
            timestamp=str(payload["timestamp"]) if payload.get("timestamp") else None,
            state=str(payload["state"]) if payload.get("state") else None,
            model=str(payload["model"]) if payload.get("model") else None,
            focus=str(payload["focus"]) if payload.get("focus") else None,
            severity=str(payload["severity"]) if payload.get("severity") else None,
            tags=payload.get("tags") if isinstance(payload.get("tags"), list) else None,
            notify_webhooks=bool(payload.get("notify_webhooks", True)),
        )

    def test_swarm_alert(self, payload: dict[str, Any]) -> dict[str, Any]:
        configured_any = any(w["configured"] for w in self.swarm_hq.alerter.channel_status())
        raw_dry = payload.get("dry_run")
        dry_run = (not configured_any) if raw_dry is None else bool(raw_dry)
        channels = payload.get("channels") if isinstance(payload.get("channels"), list) else None
        return self.swarm_hq.alerter.dispatch(
            title=str(payload.get("title") or "TestForge Swarm HQ Test Alert"),
            message=str(payload.get("message") or "Live webhook health check from TestForge Swarm HQ."),
            severity=str(payload.get("severity") or "info"),
            agent=str(payload.get("agent") or "vp-product"),
            tags=["test-alert"],
            channels=channels,
            dry_run=dry_run,
            dedup_key="",
        )

    def list_live_herb_models(self) -> dict[str, Any]:
        return {
            "endpoint": HERB_SYSTEMONE_URL,
            "default_model": "herb-latest",
            "models": [
                {"id": "herb-latest", "label": "herb-latest (150M)"},
                {"id": "herb-150m", "label": "herb-150m"},
                {"id": "herb-omni", "label": "herb-omni (340M)"},
                {"id": "herb-omni-340m", "label": "herb-omni-340m"},
            ],
            "allowed_models": list(ALLOWED_HERB_MODELS),
        }

    def run_live_herb(
        self,
        workflow_id: str,
        state: dict[str, Any],
        *,
        model: str = "herb-latest",
        orders: int = 1,
        no_store: bool = False,
        endpoint_url: str = HERB_SYSTEMONE_URL,
        transport: Any = None,
    ) -> dict[str, Any]:
        wf = self.workflows[workflow_id]
        adapter = HerbSystemOneEngineAdapter(
            release_id=model,
            model=model,
            endpoint_url=endpoint_url,
            orders=orders,
            no_store=no_store,
            transport=transport,
        )
        trace = run_workflow(wf, adapter, state)
        return {
            "workflow_id": workflow_id,
            "model": adapter.model,
            "endpoint": adapter.endpoint_url,
            "trace": trace.to_dict(),
            "telemetry": adapter.last_telemetry,
        }


MAX_BODY_BYTES = 1024 * 1024
_LOOPBACK_HOSTS = frozenset({"localhost", "127.0.0.1", "::1"})
_WILDCARD_BINDS = frozenset({"", "0.0.0.0", "::"})


class _RequestRejected(Exception):
    def __init__(self, status: int, message: str):
        super().__init__(message)
        self.status = status


def _hostname(netloc: str) -> str | None:
    """Host part of a `Host` header value (port and IPv6 brackets stripped), lower-cased."""
    try:
        return urlsplit("//" + netloc).hostname
    except ValueError:
        return None


def create_workbench_server(
    app: WorkbenchApp,
    host: str = "127.0.0.1",
    port: int = 8765,
    allowed_hosts: Iterable[str] | None = None,
) -> ThreadingHTTPServer:
    """
    Creates a local stdlib ThreadingHTTPServer exposing the Autonomous Company + 5-View Workbench & REST API.

    The API has no authentication, so it only answers requests addressed to an allowed host name
    (loopback names plus `host` by default; blocks DNS rebinding) and only accepts state-changing
    requests that are same-origin JSON (blocks cross-site form posts and fetches). Binding a wildcard
    address disables the host-name allowlist unless `allowed_hosts` is given.
    """
    if allowed_hosts is not None:
        host_allowlist: frozenset[str] | None = frozenset(h.lower() for h in allowed_hosts)
    elif host in _WILDCARD_BINDS:
        host_allowlist = None
    else:
        host_allowlist = _LOOPBACK_HOSTS | {host.lower().strip("[]")}

    if port != 0:
        app.poller.start_background(interval_seconds=10.0)
        app.autopilot.start_background(interval_seconds=2.5)

    class Handler(BaseHTTPRequestHandler):
        timeout = 30  # seconds; a stalled client cannot pin a handler thread forever

        def _send(self, raw: bytes, content_type: str, status: int) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("X-Frame-Options", "DENY")
            self.send_header("Referrer-Policy", "no-referrer")
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(raw)

        def _send_json(self, obj: Any, status: int = HTTPStatus.OK) -> None:
            self._send(json.dumps(obj, ensure_ascii=False).encode("utf-8"), "application/json; charset=utf-8", status)

        def _send_html(self, html: str) -> None:
            self._send(html.encode("utf-8"), "text/html; charset=utf-8", HTTPStatus.OK)

        def _reject(self, exc: _RequestRejected) -> None:
            self.close_connection = True  # the request body may be unread
            self._send_json({"error": str(exc)}, status=exc.status)

        def _check_host(self) -> None:
            if host_allowlist is None:
                return
            if _hostname(self.headers.get("Host", "")) not in host_allowlist:
                raise _RequestRejected(HTTPStatus.FORBIDDEN, "Host header is not an allowed name for this workbench")

        def _check_same_origin(self) -> None:
            site = self.headers.get("Sec-Fetch-Site")
            if site is not None and site.strip().lower() not in ("same-origin", "none"):
                raise _RequestRejected(HTTPStatus.FORBIDDEN, "cross-site request refused")
            origin = self.headers.get("Origin")
            if origin is not None:
                try:
                    origin_netloc = urlsplit(origin).netloc.lower()
                except ValueError:
                    origin_netloc = ""
                if not origin_netloc or origin_netloc != self.headers.get("Host", "").strip().lower():
                    raise _RequestRejected(HTTPStatus.FORBIDDEN, "cross-origin request refused")

        def _read_json(self) -> dict[str, Any]:
            if self.headers.get_content_type() != "application/json":
                raise _RequestRejected(HTTPStatus.UNSUPPORTED_MEDIA_TYPE, "Content-Type must be application/json")
            try:
                n = int(self.headers.get("Content-Length", "0"))
            except ValueError:
                raise _RequestRejected(HTTPStatus.BAD_REQUEST, "invalid Content-Length") from None
            if n < 0:
                raise _RequestRejected(HTTPStatus.BAD_REQUEST, "invalid Content-Length")
            if n > MAX_BODY_BYTES:
                raise _RequestRejected(
                    HTTPStatus.REQUEST_ENTITY_TOO_LARGE, f"request body exceeds {MAX_BODY_BYTES} bytes"
                )
            body = json.loads(self.rfile.read(n).decode("utf-8")) if n > 0 else {}
            if not isinstance(body, dict):
                raise ValueError("request body must be a JSON object")
            return body

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def do_GET(self) -> None:
            try:
                self._check_host()
            except _RequestRejected as exc:
                self._reject(exc)
                return
            parsed = urlparse(self.path)
            if parsed.path in ("/", "/index.html"):
                self._send_html(_WORKBENCH_HTML)
                return
            if parsed.path == "/api/state":
                self._send_json(app.snapshot_state())
                return
            if parsed.path == "/api/company":
                self._send_json(app.get_company_snapshot())
                return
            if parsed.path == "/api/leaderboard":
                self._send_json(app.get_leaderboard())
                return
            if parsed.path == "/api/benchmarks/scorecard":
                self._send_json(build_benchmarks_scorecard())
                return
            if parsed.path == "/api/live":
                qs = parse_qs(parsed.query)
                force = qs.get("refresh", ["0"])[0] in ("1", "true", "yes")
                self._send_json(app.get_live_telemetry(force=force))
                return
            if parsed.path == "/api/swarm/state":
                qs = parse_qs(parsed.query)
                try:
                    since = max(0, int(qs.get("since", ["0"])[0]))
                    limit = max(1, min(500, int(qs.get("limit", ["100"])[0])))
                except ValueError:
                    self._send_json({"error": "invalid since or limit parameter"}, status=HTTPStatus.BAD_REQUEST)
                    return
                agent_filter = qs.get("agent", [""])[0].strip() or None
                self._send_json(app.get_swarm_state(since=since, agent=agent_filter, limit=limit))
                return
            if parsed.path == "/api/herb/models":
                self._send_json(app.list_live_herb_models())
                return
            if parsed.path == "/api/herb/presets":
                self._send_json(build_herb_presets())
                return
            if parsed.path == "/api/swarm/inbox":
                qs = parse_qs(parsed.query)
                try:
                    limit = max(1, min(200, int(qs.get("limit", ["50"])[0])))
                except ValueError:
                    self._send_json({"error": "invalid limit parameter"}, status=HTTPStatus.BAD_REQUEST)
                    return
                status_filter = qs.get("status", [""])[0].strip() or None
                to_filter = qs.get("to", [""])[0].strip() or None
                self._send_json(app.get_swarm_inbox(status=status_filter, to=to_filter, limit=limit))
                return
            if parsed.path.startswith("/api/lineage/"):
                inc_id = parsed.path.split("/api/lineage/", 1)[1]
                try:
                    self._send_json(app.store.query_lineage(inc_id))
                except KeyError as exc:
                    self._send_json({"error": str(exc)}, status=HTTPStatus.NOT_FOUND)
                return
            self._send_json({"error": "not found"}, status=HTTPStatus.NOT_FOUND)

        def do_POST(self) -> None:
            parsed = urlparse(self.path)
            try:
                self._check_host()
                self._check_same_origin()
                body = self._read_json()
                if parsed.path == "/api/compare":
                    res = app.compare_releases(
                        body["workflow_id"], body["state"], body["release_a"], body["release_b"]
                    )
                    self._send_json(res)
                    return
                if parsed.path == "/api/auto-diagnose":
                    res = app.auto_diagnose(
                        body["workflow_id"],
                        body["release_id"],
                        body["state"],
                        edited_state=body.get("edited_state"),
                        expected_action=body.get("expected_action"),
                    )
                    self._send_json(res)
                    return
                if parsed.path == "/api/auto-workflow":
                    res = app.auto_onboard_workflow(
                        body["raw_text"],
                        title=body.get("title"),
                        register=bool(body.get("register", True)),
                    )
                    self._send_json(res)
                    return
                if parsed.path == "/api/autopilot/mode":
                    self._send_json(app.autopilot.set_mode(str(body["mode"])))
                    return
                if parsed.path == "/api/autopilot/step":
                    stage_res = app.autopilot.advance_stage()
                    app.autopilot.step_traffic()
                    self._send_json({"stage_result": stage_res, "autopilot": app.autopilot.snapshot()})
                    return
                if parsed.path == "/api/autopilot/run-turn":
                    self._send_json(app.autopilot.run_full_turn_sync())
                    return
                if parsed.path == "/api/autopilot/remediate":
                    self._send_json(app.autopilot.remediate_incident_auto(body), status=HTTPStatus.CREATED)
                    return
                if parsed.path == "/api/autopilot/reset":
                    self._send_json(app.autopilot.reset_to_baseline(replay=bool(body.get("replay", False))))
                    return
                if parsed.path == "/api/intervene":
                    res = app.run_intervention(
                        body["workflow_id"],
                        body["release_id"],
                        body["probe"],
                        body["state"],
                        edited_state=body.get("edited_state"),
                        field_name=body.get("field_name"),
                        remove_substring=body.get("remove_substring"),
                        qid=body.get("qid"),
                    )
                    self._send_json(res)
                    return
                if parsed.path == "/api/flag":
                    self._send_json(app.flag_incident(body), status=HTTPStatus.CREATED)
                    return
                if parsed.path == "/api/triage":
                    inc = app.store.triage_incident(
                        body["incident_id"],
                        body["disposition"],
                        note=body.get("disposition_note", ""),
                        owner=body.get("owner"),
                        linked_case_family_id=body.get("linked_case_family_id"),
                    )
                    self._send_json(inc.to_dict())
                    return
                if parsed.path == "/api/revoke":
                    res = app.store.revoke_incident(
                        str(body["incident_id"]),
                        reason=str(body.get("reason", "operator_revoked")),
                    )
                    self._send_json(res)
                    return
                if parsed.path == "/api/shadow":
                    res = app.run_shadow(body["workflow_id"], body["incumbent_id"], body["candidate_id"])
                    self._send_json(res)
                    return
                if parsed.path == "/api/install":
                    rel_id = body["release_id"]
                    if body.get("scorecard") is not None:
                        rel_meta = next((r for r in app.store.list_releases() if r.get("release_id") == rel_id), {})
                        check_promotion_gates(
                            body["scorecard"],
                            is_simulation=bool(rel_meta.get("is_simulation", False)),
                            enforce=True,
                        )
                    install_kwargs: dict[str, Any] = {}
                    if "expected_current_release_id" in body:
                        install_kwargs["expected_current_release_id"] = body["expected_current_release_id"]
                    rel = app.store.install_release(rel_id, **install_kwargs)
                    app.autopilot._sync_stage_state_from_store()
                    self._send_json(rel)
                    return
                if parsed.path == "/api/rollback":
                    rel = app.store.rollback_release(approver=str(body.get("approver", "operator")))
                    app.autopilot._sync_stage_state_from_store()
                    self._send_json(rel)
                    return
                if parsed.path == "/api/worker/sync":
                    with app.store._lock:
                        worker = FlywheelWorker(box_data_dir=app.store.root, eval_root=app.workflows_dir)
                        synced = worker.sync_queue_from_ledger(persist=True)
                    self._send_json({"synced_job_ids": synced, "worker_summary": app._read_worker_summary_readonly()})
                    return
                if parsed.path == "/api/swarm/inbox":
                    self._send_json(app.post_swarm_inbox(body), status=HTTPStatus.CREATED)
                    return
                if parsed.path == "/api/swarm/inbox/ack":
                    try:
                        self._send_json(app.ack_swarm_inbox(body))
                    except KeyError as exc:
                        self._send_json({"error": str(exc)}, status=HTTPStatus.NOT_FOUND)
                    return
                if parsed.path == "/api/swarm/events":
                    self._send_json(app.record_swarm_event(body), status=HTTPStatus.CREATED)
                    return
                if parsed.path == "/api/herb/live":
                    res = app.run_live_herb(
                        str(body["workflow_id"]),
                        dict(body["state"]),
                        model=str(body.get("model") or "herb-latest"),
                        orders=int(body.get("orders", 1)),
                        no_store=bool(body.get("no_store", False)),
                    )
                    self._send_json(res)
                    return
                if parsed.path == "/api/swarm/test-alert":
                    self._send_json(app.test_swarm_alert(body))
                    return
                self._send_json({"error": "not found"}, status=HTTPStatus.NOT_FOUND)
            except _RequestRejected as exc:
                self._reject(exc)
            except (ReleaseConflictError, FileExistsError) as exc:
                self._send_json({"error": str(exc)}, status=HTTPStatus.CONFLICT)
            except Exception as exc:
                self._send_json({"error": str(exc)}, status=HTTPStatus.BAD_REQUEST)

    return ThreadingHTTPServer((host, port), Handler)
