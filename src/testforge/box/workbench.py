"""Zero-Build Python Local Server & 5-View Workbench UI for TypeSafe-in-a-Box.

Exposes all five visible views over one repository + rebuildable SQLite index:
  1. Workbench       — side-by-side release comparison, "Change One Fact", Visibility Accounting,
                       7-probe Intervention Bench, and Flag Mistake w/ mandatory triage disposition
  2. Case Library    — skills, 5-artifact case families, 4 canonical IDs, provenance, permanent regressions
  3. Research Desk   — falsifiable hypotheses, matched controls, failed experiments & cost ledger
  4. Release Shelf   — Step One benchmark status banner, 4 separate release claims, calibration thermometer,
                       known failures, install & atomic CAS rollback (`/api/rollback`)
  5. Runtime & SDK   — Python SDK snippet, live Shadow Mode stratified audit queue, 3 company metrics
"""

from __future__ import annotations

import json
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from testforge.box.cases import CaseLibraryStore, IncidentRecord, make_incident_id
from testforge.box.demo_seed import get_historical_step_one_status
from testforge.box.engines import EngineRegistry, build_default_engine_registry
from testforge.box.identities import compute_visible_state_id
from testforge.box.interventions import InterventionBench
from testforge.box.releases import ShadowModeRunner, compute_company_metrics
from testforge.box.workflows import WorkflowPackage, list_workflows, run_workflow


class WorkbenchApp:
    """Host-owned stateful service controller (owns all metric arithmetic, budgets & release gates)."""

    def __init__(
        self,
        workflows_dir: str | Path,
        box_data_dir: str | Path,
        engine_registry: EngineRegistry | None = None,
    ):
        self.workflows_dir = Path(workflows_dir).resolve()
        self.store = CaseLibraryStore(box_data_dir)
        self.engines = engine_registry or build_default_engine_registry()
        self.workflows: dict[str, WorkflowPackage] = {
            w.workflow_id: w for w in list_workflows(self.workflows_dir)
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
            "step_one_status": get_historical_step_one_status(),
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
        trace = run_workflow(self.workflows[wf_id], self.engines.get(rel_id), state)
        j = trace.judgments[qid]
        inc = IncidentRecord(
            incident_id=str(payload.get("incident_id") or make_incident_id(wf_id)),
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
        )
        self.store.save_incident(inc)
        return inc.to_dict()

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


_WORKBENCH_HTML = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>TestForge — TypeSafe-in-a-Box Decision Lab</title>
<style>
  :root { --bg:#0f172a; --panel:#1e293b; --border:#334155; --fg:#f1f5f9; --muted:#94a3b8; --accent:#38bdf8; --ok:#22c55e; --warn:#f59e0b; --bad:#ef4444; }
  * { box-sizing:border-box; }
  body { margin:0; font-family:-apple-system,BlinkMacSystemFont,Segoe UI,Roboto,sans-serif; background:var(--bg); color:var(--fg); }
  header { display:flex; align-items:center; justify-content:space-between; padding:12px 20px; border-bottom:1px solid var(--border); background:#0b1220; }
  header h1 { margin:0; font-size:17px; letter-spacing:0.3px; }
  nav { display:flex; gap:8px; flex-wrap:wrap; }
  nav button { background:var(--panel); color:var(--fg); border:1px solid var(--border); padding:7px 13px; border-radius:6px; cursor:pointer; font-size:13px; }
  nav button.active { background:var(--accent); color:#0b1220; font-weight:600; border-color:var(--accent); }
  main { padding:18px 20px; max-width:1360px; margin:0 auto; }
  .view { display:none; } .view.active { display:block; }
  .grid { display:grid; grid-template-columns:repeat(auto-fit,minmax(320px,1fr)); gap:14px; }
  .card { background:var(--panel); border:1px solid var(--border); border-radius:8px; padding:14px; }
  .card h3 { margin:0 0 10px 0; font-size:14px; color:var(--accent); text-transform:uppercase; letter-spacing:0.5px; }
  label { display:block; font-size:12px; color:var(--muted); margin:6px 0 3px; }
  select, input, textarea { width:100%; background:#0b1220; color:var(--fg); border:1px solid var(--border); border-radius:6px; padding:8px; font-family:inherit; font-size:13px; }
  textarea { min-height:92px; font-family:ui-monospace,SFMono-Regular,Menlo,monospace; }
  button.primary { background:var(--accent); color:#0b1220; border:none; border-radius:6px; padding:8px 14px; font-weight:600; cursor:pointer; margin-top:8px; }
  button.secondary { background:#334155; color:var(--fg); border:none; border-radius:6px; padding:6px 10px; cursor:pointer; font-size:12px; margin:4px 4px 0 0; }
  .pill { display:inline-block; padding:2px 8px; border-radius:999px; font-size:11px; font-weight:600; }
  .pill.ok { background:rgba(34,197,94,.2); color:#86efac; }
  .pill.warn { background:rgba(245,158,11,.2); color:#fde68a; }
  .pill.bad { background:rgba(239,68,68,.2); color:#fca5a5; }
  .bar-wrap { background:#0b1220; border-radius:4px; height:8px; overflow:hidden; margin-top:2px; }
  .bar { background:var(--accent); height:100%; }
  pre { background:#0b1220; border:1px solid var(--border); border-radius:6px; padding:10px; overflow:auto; font-size:12px; }
  table { width:100%; border-collapse:collapse; font-size:12px; }
  th, td { border-bottom:1px solid var(--border); padding:6px 8px; text-align:left; }
  th { color:var(--muted); font-weight:600; }
</style>
</head>
<body>
<header>
  <h1>TestForge &mdash; TypeSafe-in-a-Box Decision Lab</h1>
  <nav id="nav">
    <button data-view="workbench" class="active">1. Workbench</button>
    <button data-view="cases">2. Case Library</button>
    <button data-view="research">3. Research Desk</button>
    <button data-view="releases">4. Release Shelf</button>
    <button data-view="runtime">5. Runtime &amp; SDK</button>
  </nav>
</header>
<main>
  <section id="view-workbench" class="view active">
    <div class="grid">
      <div class="card">
        <h3>Workflow &amp; One-Fact Editor</h3>
        <label>Workflow</label>
        <select id="wf-select"></select>
        <label>Example Preset (try serial flip, missing serial, or honest remaining failure)</label>
        <select id="ex-select"></select>
        <div class="grid" style="grid-template-columns:1fr 1fr; gap:8px;">
          <div><label>Release A (Incumbent)</label><select id="rel-a"></select></div>
          <div><label>Release B (Candidate)</label><select id="rel-b"></select></div>
        </div>
        <label>Visible State JSON (edit one fact live!)</label>
        <textarea id="state-json"></textarea>
        <button class="primary" id="btn-compare">Compare Releases</button>
        <div style="margin-top:10px;">
          <strong style="font-size:12px;color:var(--muted);">Intervention Bench (on Release A):</strong><br/>
          <button class="secondary" onclick="runProbe('menu_rotation')">Menu Rotation</button>
          <button class="secondary" onclick="runProbe('evidence_removal')">Remove Evidence</button>
          <button class="secondary" onclick="runProbe('wording_swap')">Drop Label Names</button>
          <button class="secondary" onclick="runProbe('entity_grouping')">Single vs Grouped</button>
          <button class="secondary" onclick="runProbe('cross_request_independence')">Cross-Request Independence</button>
          <button class="secondary" onclick="runProbe('geometric_rotation_pooling')">Geo Rotation Pool (Choice)</button>
        </div>
      </div>
      <div class="card">
        <h3>Side-by-Side Judgments &amp; Policy Outcome</h3>
        <div id="compare-out">Loading...</div>
      </div>
    </div>
    <div class="grid" style="margin-top:14px;">
      <div class="card">
        <h3>Intervention Bench Diagnosis</h3>
        <pre id="probe-out">Click any intervention probe above before opening a training hypothesis.</pre>
      </div>
      <div class="card">
        <h3>Flag Mistake &rarr; Triage Disposition</h3>
        <label>Flagged Question ID</label><input id="flag-qid" value="customer_unit_verified" />
        <label>Expected Option ID</label><input id="flag-exp" value="no" />
        <label>Supporting Visible Fact</label><input id="flag-fact" placeholder="Which visible fact supports expected answer?" />
        <label>Downstream Application Impact</label><input id="flag-impact" placeholder="e.g. Erroneously released replacement device" />
        <label>Mandatory Triage Disposition</label>
        <select id="flag-disp">
          <option value="capability_gap">capability_gap (build 5-artifact case family)</option>
          <option value="missing_evidence">missing_evidence (fix app input / escalation)</option>
          <option value="ambiguous_question">ambiguous_question (clarify workflow prompt)</option>
          <option value="renderer_issue">renderer_issue (fix truncation / visibility)</option>
          <option value="threshold_issue">threshold_issue (adjust policy thresholds/costs)</option>
          <option value="deterministic_code_fix">deterministic_code_fix (move rule to policy.py)</option>
        </select>
        <button class="primary" id="btn-flag">Record Incident to Git + SQLite</button>
        <div id="flag-status" style="margin-top:6px;font-size:12px;color:var(--ok);"></div>
      </div>
    </div>
  </section>

  <section id="view-cases" class="view"><div class="card"><h3>Case Library &amp; Traceable Lineage</h3><div id="cases-out"></div></div></section>
  <section id="view-research" class="view"><div class="card"><h3>Research Desk &mdash; Hypotheses, Controls &amp; Failures</h3><div id="research-out"></div></div></section>
  <section id="view-releases" class="view"><div class="card"><h3>Release Shelf &mdash; 4 Separate Claims &amp; Known Failures</h3><div id="releases-out"></div></div></section>
  <section id="view-runtime" class="view">
    <div class="grid">
      <div class="card"><h3>3 Compounding Company Metrics</h3><pre id="company-metrics"></pre></div>
      <div class="card"><h3>Live Shadow Mode (Stratified Audit Queue)</h3><button class="primary" id="btn-shadow">Run Shadow Comparison</button><pre id="shadow-out">Click to compare incumbent vs candidate across workflow examples.</pre></div>
    </div>
  </section>
</main>
<script>
let STATE = null;
async function api(path, body) {
  const res = await fetch(path, body ? {method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify(body)} : {});
  return res.json();
}
document.querySelectorAll('#nav button').forEach(btn => btn.onclick = () => {
  document.querySelectorAll('#nav button').forEach(b => b.classList.remove('active'));
  document.querySelectorAll('.view').forEach(v => v.classList.remove('active'));
  btn.classList.add('active');
  document.getElementById('view-' + btn.dataset.view).classList.add('active');
});
function renderProbBlock(trace) {
  const o = trace.outcome;
  const vis = trace.visibility;
  const badge = o.insufficient_evidence ? '<span class="pill warn">INSUFFICIENT EVIDENCE</span>' : (o.automated ? '<span class="pill ok">AUTOMATED</span>' : '<span class="pill warn">ESCALATED</span>');
  const trunc = vis.any_truncated ? '<span class="pill bad">TRUNCATED</span>' : '<span class="pill ok">100% VISIBLE</span>';
  let html = `<div style="margin-bottom:8px;"><strong>${trace.release_id}</strong> &rarr; <code>${o.action}</code> ${badge} ${trunc}<br/><small style="color:var(--muted)">${o.reason} (${trace.latency_ms} ms)</small></div>`;
  for (const [qid, j] of Object.entries(trace.judgments)) {
    html += `<div style="margin:6px 0;padding:6px;background:#0b1220;border-radius:6px;">
      <div style="display:flex;justify-content:space-between;font-size:12px;"><strong>${qid}</strong><span style="color:var(--muted)">${j.kind} &middot; ${j.target_semantics}</span></div>`;
    j.option_ids.forEach((oid, idx) => {
      const pct = (j.probs[idx] * 100).toFixed(1);
      html += `<div style="font-size:11px;margin-top:3px;">${j.option_labels[idx]}: <strong>${pct}%</strong><div class="bar-wrap"><div class="bar" style="width:${pct}%"></div></div></div>`;
    });
    html += `</div>`;
  }
  return html;
}
async function doCompare() {
  const wf = document.getElementById('wf-select').value;
  const relA = document.getElementById('rel-a').value;
  const relB = document.getElementById('rel-b').value;
  const st = JSON.parse(document.getElementById('state-json').value);
  const res = await api('/api/compare', {workflow_id: wf, state: st, release_a: relA, release_b: relB});
  document.getElementById('compare-out').innerHTML = `<div class="grid" style="grid-template-columns:1fr 1fr;"><div>${renderProbBlock(res.release_a)}</div><div>${renderProbBlock(res.release_b)}</div></div>`;
}
async function runProbe(probe) {
  const wf = document.getElementById('wf-select').value;
  const relA = document.getElementById('rel-a').value;
  const st = JSON.parse(document.getElementById('state-json').value);
  const notes = st.technician_notes || '';
  const substr = notes.includes('Your original') ? 'Your original'
    : (notes.includes('The loaner') ? 'The loaner'
    : (st.customer_serial && notes.includes(st.customer_serial) ? st.customer_serial
    : (st.loaner_serial && notes.includes(st.loaner_serial) ? st.loaner_serial : null)));
  const res = await api('/api/intervene', {workflow_id: wf, release_id: relA, probe, state: st, field_name: 'technician_notes', remove_substring: substr});
  document.getElementById('probe-out').textContent = JSON.stringify(res, null, 2);
}
async function installRelease(rid) {
  await api('/api/install', {release_id: rid});
  await boot();
}
async function rollbackRelease() {
  await api('/api/rollback', {});
  await boot();
}
async function boot() {
  STATE = await api('/api/state');
  const wfSel = document.getElementById('wf-select');
  wfSel.innerHTML = STATE.workflows.map(w => `<option value="${w.workflow_id}">${w.title} (v${w.version})</option>`).join('');
  const relA = document.getElementById('rel-a');
  const relB = document.getElementById('rel-b');
  relA.innerHTML = STATE.available_engines.map(r => `<option value="${r}">${r}</option>`).join('');
  relB.innerHTML = STATE.available_engines.map(r => `<option value="${r}">${r}</option>`).join('');
  if (STATE.available_engines.length > 1) relB.selectedIndex = 1;

  function loadExamples() {
    const wf = STATE.workflows.find(w => w.workflow_id === wfSel.value);
    const exSel = document.getElementById('ex-select');
    exSel.innerHTML = wf.examples.map((e, i) => `<option value="${i}">${e.title}</option>`).join('');
    document.getElementById('state-json').value = JSON.stringify(wf.examples[0].state, null, 2);
    doCompare();
  }
  wfSel.onchange = loadExamples;
  document.getElementById('ex-select').onchange = () => {
    const wf = STATE.workflows.find(w => w.workflow_id === wfSel.value);
    const ex = wf.examples[Number(document.getElementById('ex-select').value)];
    document.getElementById('state-json').value = JSON.stringify(ex.state, null, 2);
    doCompare();
  };
  document.getElementById('btn-compare').onclick = doCompare;
  document.getElementById('btn-flag').onclick = async () => {
    const inc = await api('/api/flag', {
      workflow_id: wfSel.value, release_id: relA.value, state: JSON.parse(document.getElementById('state-json').value),
      flagged_qid: document.getElementById('flag-qid').value, expected_option_id: document.getElementById('flag-exp').value,
      supporting_visible_fact: document.getElementById('flag-fact').value, downstream_impact: document.getElementById('flag-impact').value,
      disposition: document.getElementById('flag-disp').value
    });
    document.getElementById('flag-status').textContent = `Saved ${inc.incident_id} (${inc.disposition}) to Git + SQLite.`;
    boot();
  };
  document.getElementById('btn-shadow').onclick = async () => {
    const res = await api('/api/shadow', {workflow_id: wfSel.value, incumbent_id: relA.value, candidate_id: relB.value});
    document.getElementById('shadow-out').textContent = JSON.stringify(res, null, 2);
  };

  document.getElementById('cases-out').innerHTML = `<h4>Incidents (${STATE.incidents.length})</h4><pre>${JSON.stringify(STATE.incidents, null, 2)}</pre><h4>5-Artifact Case Families (${STATE.case_families.length})</h4><pre>${JSON.stringify(STATE.case_families, null, 2)}</pre>`;
  document.getElementById('research-out').innerHTML = `<pre>${JSON.stringify(STATE.experiments, null, 2)}</pre>`;
  const s1 = STATE.step_one_status;
  const s1Banner = `<div style="margin-bottom:14px;padding:12px;background:#0b1220;border-radius:6px;border:1px solid var(--warn);">
    <div style="display:flex;justify-content:space-between;align-items:center;">
      <strong>Step One Benchmark Milestone &mdash; ${s1.benchmark_edition}</strong>
      <span class="pill ${s1.step_one_passed ? 'ok' : 'warn'}">${s1.status} (${s1.candidate.score} vs ${s1.comparator.name} ${s1.comparator.score}, gap ${s1.candidate.gap_to_comparator})</span>
    </div>
    <p style="font-size:12px;color:var(--muted);margin:6px 0 0 0;">Offline workflow rehearsals below exercise pipeline plumbing only; Step One stays OPEN until a frozen general-purpose Tern v0 exceeds ${s1.comparator.score} on all ${s1.comparator.expected_eligible_requests.toLocaleString()} public requests.</p>
  </div>`;
  document.getElementById('releases-out').innerHTML = s1Banner + `<div style="margin-bottom:10px;"><button class="secondary" onclick="rollbackRelease()">Atomic Rollback Active Release</button></div>` + STATE.releases.map(r => `
    <div style="margin-bottom:14px;padding:12px;background:#0b1220;border-radius:6px;border:1px solid var(--border);">
      <div style="display:flex;justify-content:space-between;align-items:center;">
        <strong>${r.release_id} ${r.installed ? '<span class="pill ok">INSTALLED</span>' : ''}</strong>
        <button class="secondary" onclick="installRelease('${r.release_id}')">${r.installed ? 'Active' : 'Install / Switch'}</button>
      </div>
      <p style="font-size:12px;color:var(--muted)">Objective: ${r.objective_policy} | Rollback: ${r.rollback_target || 'none'}</p>
      <pre>${JSON.stringify({four_claims: r.four_claims, lineage: r.lineage, known_remaining_failures: r.known_remaining_failures}, null, 2)}</pre>
    </div>`).join('');
  document.getElementById('company-metrics').textContent = JSON.stringify(STATE.company_metrics, null, 2);
  loadExamples();
}
boot();
</script>
</body>
</html>
"""


def create_workbench_server(
    app: WorkbenchApp,
    host: str = "127.0.0.1",
    port: int = 8765,
) -> ThreadingHTTPServer:
    """Creates a local stdlib ThreadingHTTPServer exposing the 5-View Workbench & REST API."""

    class Handler(BaseHTTPRequestHandler):
        def _send_json(self, obj: Any, status: int = HTTPStatus.OK) -> None:
            raw = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def _send_html(self, html: str) -> None:
            raw = html.encode("utf-8")
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def _read_json(self) -> dict[str, Any]:
            n = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(n) if n > 0 else b"{}"
            return json.loads(raw.decode("utf-8"))

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def do_GET(self) -> None:
            parsed = urlparse(self.path)
            if parsed.path in ("/", "/index.html"):
                self._send_html(_WORKBENCH_HTML)
                return
            if parsed.path == "/api/state":
                self._send_json(app.snapshot_state())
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
                body = self._read_json()
                if parsed.path == "/api/compare":
                    res = app.compare_releases(
                        body["workflow_id"], body["state"], body["release_a"], body["release_b"]
                    )
                    self._send_json(res)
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
                if parsed.path == "/api/shadow":
                    res = app.run_shadow(body["workflow_id"], body["incumbent_id"], body["candidate_id"])
                    self._send_json(res)
                    return
                if parsed.path == "/api/install":
                    rel = app.store.install_release(body["release_id"])
                    self._send_json(rel)
                    return
                if parsed.path == "/api/rollback":
                    rel = app.store.rollback_release(approver=str(body.get("approver", "operator")))
                    self._send_json(rel)
                    return
                self._send_json({"error": "not found"}, status=HTTPStatus.NOT_FOUND)
            except Exception as exc:
                self._send_json({"error": str(exc)}, status=HTTPStatus.BAD_REQUEST)

    return ThreadingHTTPServer((host, port), Handler)
