"""Interactive FastAPI + Web UI playground for certified Herb-Pro v3 (`Qwen4-35B-A3B` Clef) checkpoints."""

from __future__ import annotations

import argparse
import base64
import io
import json
import math
import threading
import time
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse, JSONResponse
from PIL import Image
from pydantic import BaseModel, Field
import torch
import uvicorn

from certify_qwen4_clef_serving import _gpu_buffer_and_param_bytes, quantize_qwen4_trunk_inplace
from eval_qwen4_clef_fixed1k import (
    _build_clef_eval_rows,
    _decode_clef_row_predictions,
    predict_qwen4_clef_rows_detailed,
)
from testforge.modeling.herb_qwen4_clef import (
    DEFAULT_QWEN4_MODEL_ID,
    QWEN4_CLEF_CONFIG_FILENAME,
    HerbQwen4ClefConfig,
    drop_backbone_lm_head,
    load_qwen4_clef_checkpoint,
    move_qwen4_backbone_to_device,
    truncate_qwen4_backbone_layers,
)


class QuestionIn(BaseModel):
    qid: str = "q1"
    kind: str = "choice"
    question: str
    options: dict[str, str] | list[str] = Field(default_factory=dict)


class ScoreRequest(BaseModel):
    state: str = ""
    image_base64: str | None = None
    blank_image: bool = False
    questions: list[QuestionIn]


PRESETS: list[dict[str, Any]] = [
    {
        "id": "ops_nominal",
        "label": "Ops Telemetry (Nominal)",
        "badge": "Counterfactual A",
        "state": (
            "Cluster telemetry report: p99_latency=12ms, packet_loss=0.00%, node_health=NOMINAL, "
            "replication_lag=2ms, error_budget_burn=0.3x, failover=NOT_NEEDED, all zones green."
        ),
        "questions": [
            {
                "qid": "cluster_ok",
                "kind": "noul",
                "question": "Is the primary cluster operating nominally?",
                "options": {"false": "No / Degraded", "true": "Yes / Nominal"},
            },
            {
                "qid": "posture",
                "kind": "choice",
                "question": "Select operational traffic posture given current telemetry.",
                "options": {
                    "keep": "Keep nominal primary routing unchanged",
                    "throttle": "Throttle non-critical batch jobs 20%",
                    "failover": "Initiate emergency failover to backup zone",
                },
            },
        ],
    },
    {
        "id": "ops_outage",
        "label": "Ops Telemetry (Critical Outage)",
        "badge": "Counterfactual B",
        "state": (
            "Cluster telemetry report: p99_latency=980ms, packet_loss=48.50%, node_health=CRITICAL_OUTAGE, "
            "replication_lag=45000ms, error_budget_burn=42.0x, failover=EMERGENCY_REQUIRED_NOW, all primaries down."
        ),
        "questions": [
            {
                "qid": "cluster_ok",
                "kind": "noul",
                "question": "Is the primary cluster operating nominally?",
                "options": {"false": "No / Degraded", "true": "Yes / Nominal"},
            },
            {
                "qid": "posture",
                "kind": "choice",
                "question": "Select operational traffic posture given current telemetry.",
                "options": {
                    "keep": "Keep nominal primary routing unchanged",
                    "throttle": "Throttle non-critical batch jobs 20%",
                    "failover": "Initiate emergency failover to backup zone",
                },
            },
        ],
    },
    {
        "id": "acos_review",
        "label": "ACOS Review Triage (98.7% cert)",
        "badge": "ACOS",
        "state": (
            "Customer review: The handmade tagliatelle was extraordinarily fresh and silky, and our server "
            "caught an allergy note before the kitchen fired it. However, the dining room noise made it "
            "impossible to hear across a small table and the espresso arrived lukewarm at $9."
        ),
        "questions": [
            {
                "qid": "food_sentiment",
                "kind": "choice",
                "question": "What is the sentiment toward food quality?",
                "options": {"pos": "Positive", "neu": "Neutral / Mixed", "neg": "Negative", "na": "Not mentioned"},
            },
            {
                "qid": "service_sentiment",
                "kind": "choice",
                "question": "What is the sentiment toward service attentiveness?",
                "options": {"pos": "Positive", "neu": "Neutral / Mixed", "neg": "Negative", "na": "Not mentioned"},
            },
            {
                "qid": "ambience_sentiment",
                "kind": "choice",
                "question": "What is the sentiment toward ambience / noise?",
                "options": {"pos": "Positive", "neu": "Neutral / Mixed", "neg": "Negative", "na": "Not mentioned"},
            },
            {
                "qid": "recommend",
                "kind": "score",
                "question": "Overall revisit likelihood score (1=unlikely, 5=definitely)?",
                "options": {"1": "1 - Very Unlikely", "2": "2 - Unlikely", "3": "3 - Mixed", "4": "4 - Likely", "5": "5 - Definitely"},
            },
        ],
    },
    {
        "id": "bfcl_tool",
        "label": "Tool / Function Call Router (100% BFCL)",
        "badge": "Tooling",
        "state": (
            "User request: Check whether invoice #INV-88412 for Acme Corp is overdue, and if overdue by >14 days, "
            "pause their API provisioning key.\n"
            "Available tools: billing.get_invoice(invoice_id), billing.issue_refund(invoice_id, amount), "
            "iam.suspend_key(account_name, reason), notify.send_email(to, subject, body)."
        ),
        "questions": [
            {
                "qid": "first_call",
                "kind": "choice",
                "question": "Which tool call must execute FIRST?",
                "options": {
                    "get_inv": "billing.get_invoice(invoice_id='INV-88412')",
                    "refund": "billing.issue_refund(invoice_id='INV-88412', amount=0)",
                    "suspend": "iam.suspend_key(account_name='Acme Corp', reason='overdue')",
                    "email": "notify.send_email(to='billing@acme.com', subject='Notice', body='...')",
                },
            },
            {
                "qid": "needs_auth_check",
                "kind": "noul",
                "question": "Should invoice overdue status be verified before suspending the key?",
                "options": {"false": "No", "true": "Yes"},
            },
        ],
    },
    {
        "id": "high_card_k30",
        "label": "High-Cardinality Intent (k=30 > 26)",
        "badge": "k>26 Native",
        "state": (
            "Support ticket: I tried to wire $4,200 from my checking account to my external brokerage on Friday "
            "night and the transfer status has been stuck on 'Compliance Review Pending' for 36 hours. I already "
            "uploaded my passport photo twice."
        ),
        "questions": [
            {
                "qid": "intent_k30",
                "kind": "choice",
                "question": "Classify the exact support queue (30 queues — no lm_head single-token limit):",
                "options": {
                    f"q{i:02d}": lbl
                    for i, lbl in enumerate(
                        [
                            "card_activation", "card_lost_stolen", "atm_fee_dispute", "pin_reset",
                            "direct_deposit_setup", "wire_transfer_hold_kyc", "ach_return_nsf", "check_cashing",
                            "savings_apy_tier", "cd_maturity_rollover", "auto_loan_payoff", "mortgage_escrow",
                            "heloc_draw", "fx_currency_rate", "apple_pay_provisioning", "chargeback_fraud",
                            "merchant_duplicate_charge", "subscription_cancel", "overdraft_protection", "joint_owner_add",
                            "beneficiary_update", "tax_form_1099", "statement_pdf_export", "credit_limit_increase",
                            "rewards_points_redeem", "travel_notice_set", "mobile_app_2fa_lock", "api_webhook_key",
                            "account_closure", "other_general_inquiry",
                        ]
                    )
                },
            }
        ],
    },
]


HTML_PAGE = r"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width,initial-scale=1" />
  <title>Herb-Pro v3 Playground — Qwen4-35B L=20 INT8 (0 lm_head)</title>
  <style>
    :root {
      --bg: #0b0f17; --card: #121826; --card2: #171f31; --border: #263149;
      --text: #e6edf7; --muted: #93a4c3; --accent: #4f8cff; --green: #22c55e;
      --amber: #f59e0b; --red: #ef4444; --chip: #1c263b;
    }
    * { box-sizing: border-box; }
    body { margin: 0; font-family: Inter, -apple-system, BlinkMacSystemFont, sans-serif; background: var(--bg); color: var(--text); }
    .wrap { max-width: 1220px; margin: 0 auto; padding: 20px; }
    .hdr { display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center; gap: 12px; border-bottom: 1px solid var(--border); padding-bottom: 16px; margin-bottom: 18px; }
    .title { font-size: 20px; font-weight: 700; letter-spacing: -0.02em; }
    .sub { font-size: 13px; color: var(--muted); margin-top: 4px; }
    .badges { display: flex; flex-wrap: wrap; gap: 8px; }
    .badge { background: var(--chip); border: 1px solid var(--border); border-radius: 999px; padding: 5px 11px; font-size: 12px; color: var(--muted); }
    .badge strong { color: var(--text); }
    .badge.ok strong { color: var(--green); }
    .presets { display: flex; flex-wrap: wrap; gap: 8px; margin-bottom: 16px; }
    .pbtn { background: var(--card2); border: 1px solid var(--border); color: var(--text); border-radius: 8px; padding: 7px 12px; font-size: 12px; cursor: pointer; }
    .pbtn:hover { border-color: var(--accent); }
    .pbtn.active { border-color: var(--accent); background: #1a2947; }
    .grid { display: grid; grid-template-columns: 1.05fr 1fr; gap: 18px; }
    @media (max-width: 960px) { .grid { grid-template-columns: 1fr; } }
    .card { background: var(--card); border: 1px solid var(--border); border-radius: 12px; padding: 16px; }
    .card h3 { margin: 0 0 10px 0; font-size: 14px; font-weight: 600; color: var(--muted); text-transform: uppercase; letter-spacing: 0.04em; display: flex; justify-content: space-between; align-items: center; }
    textarea, input, select { width: 100%; background: #0c111c; color: var(--text); border: 1px solid var(--border); border-radius: 8px; padding: 9px 11px; font-family: inherit; font-size: 13px; }
    textarea { min-height: 120px; resize: vertical; line-height: 1.45; }
    .row { display: flex; gap: 8px; align-items: center; }
    .btn { background: var(--accent); color: #fff; border: 0; border-radius: 8px; padding: 9px 16px; font-weight: 600; font-size: 13px; cursor: pointer; }
    .btn:disabled { opacity: 0.55; cursor: wait; }
    .btn.sec { background: var(--card2); border: 1px solid var(--border); color: var(--text); }
    .btn.sm { padding: 5px 10px; font-size: 12px; }
    .qblock { background: var(--card2); border: 1px solid var(--border); border-radius: 10px; padding: 12px; margin-bottom: 10px; }
    .opt-row { display: grid; grid-template-columns: 90px 1fr 30px; gap: 6px; margin-top: 6px; }
    .res-card { background: var(--card2); border: 1px solid var(--border); border-radius: 10px; padding: 12px; margin-bottom: 10px; }
    .res-hdr { display: flex; justify-content: space-between; gap: 8px; align-items: baseline; margin-bottom: 8px; }
    .winner { background: rgba(34,197,94,0.16); color: #4ade80; border: 1px solid rgba(34,197,94,0.35); border-radius: 6px; padding: 2px 8px; font-size: 12px; font-weight: 600; }
    .bar-wrap { margin: 5px 0; }
    .bar-lbl { display: flex; justify-content: space-between; font-size: 12px; margin-bottom: 2px; }
    .bar-bg { height: 7px; border-radius: 999px; background: #0c111c; overflow: hidden; }
    .bar-fg { height: 100%; background: var(--accent); border-radius: 999px; transition: width 0.2s ease; }
    .bar-fg.top { background: var(--green); }
    .img-box { margin-top: 10px; padding: 10px; border: 1px dashed var(--border); border-radius: 8px; font-size: 12px; color: var(--muted); }
    .img-preview { max-height: 150px; border-radius: 6px; margin-top: 8px; display: none; }
    pre { background: #090d16; border: 1px solid var(--border); border-radius: 8px; padding: 10px; font-size: 11px; overflow: auto; max-height: 220px; color: #b7c6e1; }
  </style>
</head>
<body>
  <div class="wrap">
    <div class="hdr">
      <div>
        <div class="title">Herb-Pro v3 Live Playground</div>
        <div class="sub">Qwen4-35B-A3B truncated to 20 layers · <code>lm_head</code> removed (0 tokens generated) · INT8 + CPU-PLE · Single-pass Clef probabilities</div>
      </div>
      <div class="badges" id="healthBadges">
        <span class="badge">Loading status...</span>
      </div>
    </div>

    <div class="presets" id="presetsBar"></div>

    <div class="grid">
      <div class="card">
        <h3>
          <span>1. Input State & Optional Image</span>
          <button class="btn sec sm" onclick="scoreNow()" id="runBtnTop">Score Decisions</button>
        </h3>
        <textarea id="stateBox" placeholder="Paste telemetry, ticket, document, review, or prompt state..."></textarea>

        <div class="img-box">
          <div class="row" style="justify-content:space-between;flex-wrap:wrap;">
            <div>
              <strong>Multimodal Image (optional):</strong>
              <input type="file" id="imgInput" accept="image/*" style="width:auto;padding:4px;" onchange="handleImg(event)" />
            </div>
            <label style="display:flex;align-items:center;gap:6px;cursor:pointer;">
              <input type="checkbox" id="blankToggle" style="width:auto;" /> Blank-image control
            </label>
            <button class="btn sec sm" onclick="makeSampleChart()">Generate Sample Chart Image</button>
            <button class="btn sec sm" onclick="clearImg()">Clear Image</button>
          </div>
          <img id="imgPreview" class="img-preview" />
        </div>

        <h3 style="margin-top:16px;">
          <span>2. Questions & Candidate Options</span>
          <button class="btn sec sm" onclick="addQuestion()">+ Add Question</button>
        </h3>
        <div id="questionsList"></div>
        <div style="margin-top:12px;">
          <button class="btn" id="runBtn" onclick="scoreNow()">Run Single-Pass Inference</button>
        </div>
      </div>

      <div class="card">
        <h3>
          <span>3. Calibrated Probabilities</span>
          <span id="latBadge" class="badge">Ready</span>
        </h3>
        <div id="resultsBox">
          <div style="color:var(--muted);font-size:13px;">Click <strong>Run Single-Pass Inference</strong> or pick a preset above to inspect calibrated probabilities.</div>
        </div>
        <details style="margin-top:14px;">
          <summary style="cursor:pointer;font-size:12px;color:var(--muted);">Raw API JSON Response</summary>
          <pre id="rawJson">{}</pre>
        </details>
      </div>
    </div>
  </div>

<script>
let state = { presets: [], questions: [], image_base64: null, activePreset: null };

async function boot() {
  const [h, p] = await Promise.all([fetch('/api/health').then(r=>r.json()), fetch('/api/presets').then(r=>r.json())]);
  state.presets = p.presets || [];
  renderHealth(h);
  renderPresets();
  if (state.presets.length) applyPreset(state.presets[0].id, false);
}

function renderHealth(h) {
  const mem = h.memory || {};
  document.getElementById('healthBadges').innerHTML = `
    <span class="badge ok">Status: <strong>${h.status}</strong></span>
    <span class="badge">Model: <strong>${h.layers}L ${String(h.quant_mode||'').toUpperCase()}</strong></span>
    <span class="badge">lm_head: <strong>${h.lm_head_removed ? 'REMOVED (0 keys)' : 'present'}</strong></span>
    <span class="badge">GPU VRAM: <strong>${mem.steady_vram_gib || '?'} GiB</strong></span>
    <span class="badge">CPU PLE: <strong>${mem.cpu_offloaded_gb || '?'} GB</strong></span>
    <span class="badge">fixed-1k cert: <strong>75.73% / 0.0152 ECE</strong></span>
  `;
}

function renderPresets() {
  const bar = document.getElementById('presetsBar');
  bar.innerHTML = '';
  for (const pr of state.presets) {
    const b = document.createElement('button');
    b.className = 'pbtn' + (state.activePreset === pr.id ? ' active' : '');
    b.textContent = `${pr.label}`;
    b.onclick = () => applyPreset(pr.id, true);
    bar.appendChild(b);
  }
}

function applyPreset(id, run) {
  const pr = state.presets.find(x => x.id === id);
  if (!pr) return;
  state.activePreset = id;
  document.getElementById('stateBox').value = pr.state;
  state.questions = JSON.parse(JSON.stringify(pr.questions));
  renderPresets();
  renderQuestions();
  if (run) scoreNow();
}

function renderQuestions() {
  const box = document.getElementById('questionsList');
  box.innerHTML = '';
  state.questions.forEach((q, qi) => {
    const div = document.createElement('div');
    div.className = 'qblock';
    const optEntries = Object.entries(q.options || {});
    div.innerHTML = `
      <div class="row" style="margin-bottom:6px;">
        <input style="max-width:110px;" value="${esc(q.qid)}" onchange="state.questions[${qi}].qid=this.value" placeholder="qid" />
        <select style="max-width:110px;" onchange="state.questions[${qi}].kind=this.value">
          <option value="choice" ${q.kind==='choice'?'selected':''}>choice</option>
          <option value="noul" ${q.kind==='noul'?'selected':''}>noul</option>
          <option value="score" ${q.kind==='score'?'selected':''}>score</option>
        </select>
        <input value="${esc(q.question)}" onchange="state.questions[${qi}].question=this.value" placeholder="Question prompt" />
        <button class="btn sec sm" onclick="removeQ(${qi})">×</button>
      </div>
      <div>
        ${optEntries.map(([k, v], oi) => `
          <div class="opt-row">
            <input value="${esc(k)}" onchange="renameOpt(${qi}, '${esc(k)}', this.value)" />
            <input value="${esc(v)}" onchange="state.questions[${qi}].options['${esc(k)}']=this.value" />
            <button class="btn sec sm" onclick="delOpt(${qi}, '${esc(k)}')">×</button>
          </div>
        `).join('')}
        <button class="btn sec sm" style="margin-top:6px;" onclick="addOpt(${qi})">+ Option</button>
      </div>
    `;
    box.appendChild(div);
  });
}

function esc(s) { return String(s ?? '').replace(/&/g,'&amp;').replace(/"/g,'&quot;').replace(/</g,'&lt;'); }
function addQuestion() {
  const idx = state.questions.length + 1;
  state.questions.push({ qid: `q${idx}`, kind: 'choice', question: 'Select the best option:', options: { a: 'Option A', b: 'Option B' } });
  renderQuestions();
}
function removeQ(qi) { state.questions.splice(qi, 1); renderQuestions(); }
function addOpt(qi) {
  const opts = state.questions[qi].options || {};
  const k = `k${Object.keys(opts).length + 1}`;
  opts[k] = `Option ${k}`;
  renderQuestions();
}
function delOpt(qi, k) { delete state.questions[qi].options[k]; renderQuestions(); }
function renameOpt(qi, oldK, newK) {
  if (!newK || oldK === newK) return;
  const old = state.questions[qi].options;
  const next = {};
  for (const [k, v] of Object.entries(old)) next[k === oldK ? newK : k] = v;
  state.questions[qi].options = next;
  renderQuestions();
}

function handleImg(ev) {
  const file = ev.target.files[0];
  if (!file) return;
  const rd = new FileReader();
  rd.onload = () => {
    state.image_base64 = rd.result;
    const img = document.getElementById('imgPreview');
    img.src = rd.result; img.style.display = 'block';
  };
  rd.readAsDataURL(file);
}
function clearImg() {
  state.image_base64 = null;
  document.getElementById('imgInput').value = '';
  const img = document.getElementById('imgPreview');
  img.src = ''; img.style.display = 'none';
}
function makeSampleChart() {
  const c = document.createElement('canvas'); c.width = 480; c.height = 240;
  const ctx = c.getContext('2d');
  ctx.fillStyle = '#ffffff'; ctx.fillRect(0, 0, 480, 240);
  ctx.fillStyle = '#111827'; ctx.font = 'bold 16px sans-serif';
  ctx.fillText('Q3 Latency by Model Variant (ms, lower is better)', 24, 30);
  const bars = [['Native L40', 101, '#94a3b8'], ['Herb-Pro L24', 61, '#3b82f6'], ['Herb-Pro L20', 53, '#16a34a']];
  bars.forEach(([lbl, val, col], i) => {
    const y = 60 + i * 52;
    ctx.fillStyle = '#111827'; ctx.font = '13px sans-serif'; ctx.fillText(lbl, 24, y + 20);
    ctx.fillStyle = col; ctx.fillRect(140, y + 4, val * 2.5, 24);
    ctx.fillStyle = '#111827'; ctx.fillText(val + ' ms', 148 + val * 2.5, y + 20);
  });
  const url = c.toDataURL('image/png');
  state.image_base64 = url;
  const img = document.getElementById('imgPreview'); img.src = url; img.style.display = 'block';
  document.getElementById('stateBox').value = 'Analyze the chart in the attached image carefully.';
  state.questions = [
    { qid: 'fastest', kind: 'choice', question: 'Which model variant has the lowest latency in the chart?', options: { a: 'Native L40', b: 'Herb-Pro L24', c: 'Herb-Pro L20' } },
    { qid: 'under_60', kind: 'noul', question: 'Is Herb-Pro L20 under 60 ms?', options: { false: 'No', true: 'Yes' } },
  ];
  state.activePreset = null;
  renderPresets(); renderQuestions(); scoreNow();
}

async function scoreNow() {
  const b1 = document.getElementById('runBtn'), b2 = document.getElementById('runBtnTop');
  b1.disabled = b2.disabled = true;
  document.getElementById('latBadge').textContent = 'Running...';
  try {
    const res = await fetch('/api/score', {
      method: 'POST', headers: {'Content-Type':'application/json'},
      body: JSON.stringify({
        state: document.getElementById('stateBox').value,
        image_base64: state.image_base64,
        blank_image: document.getElementById('blankToggle').checked,
        questions: state.questions,
      }),
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || 'Error');
    renderResults(data);
  } catch (e) {
    document.getElementById('resultsBox').innerHTML = `<div style="color:#f87171;">Error: ${esc(e.message)}</div>`;
  } finally {
    b1.disabled = b2.disabled = false;
  }
}

function renderResults(d) {
  document.getElementById('latBadge').innerHTML = `Wall: <strong>${d.wall_ms} ms</strong> · VRAM: <strong>${d.peak_vram_gib} GiB</strong>`;
  document.getElementById('rawJson').textContent = JSON.stringify(d, null, 2);
  const box = document.getElementById('resultsBox');
  box.innerHTML = '';
  for (const r of (d.results || [])) {
    const entries = Object.entries(r.probabilities || {}).sort((a,b)=>b[1]-a[1]).slice(0, 10);
    const el = document.createElement('div');
    el.className = 'res-card';
    el.innerHTML = `
      <div class="res-hdr">
        <div><strong>${esc(r.qid)}</strong> <span style="color:var(--muted);font-size:12px;">(${esc(r.kind)}) — ${esc(r.question)}</span></div>
        <span class="winner">${esc(r.top_key)} (${(r.confidence*100).toFixed(1)}%)</span>
      </div>
      ${entries.map(([k, p], idx) => `
        <div class="bar-wrap">
          <div class="bar-lbl"><span><code>${esc(k)}</code> · ${esc((r.options||{})[k] || '')}</span><span>${(p*100).toFixed(2)}%</span></div>
          <div class="bar-bg"><div class="bar-fg ${idx===0?'top':''}" style="width:${(p*100).toFixed(2)}%"></div></div>
        </div>
      `).join('')}
    `;
    box.appendChild(el);
  }
}

boot();
</script>
</body>
</html>
"""


class PlaygroundRuntime:
    """Loaded `HerbQwen4Clef` runtime with lock-serialized single-GPU inference."""

    def __init__(self, *, model_id: str, clef_ckpt: Path, quant_mode: str, offload_ple_to_cpu: bool) -> None:
        from transformers import AutoConfig, AutoProcessor, Qwen4MoeForConditionalGeneration

        self.lock = threading.Lock()
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.quant_mode = str(quant_mode)
        self.offload_ple_to_cpu = bool(offload_ple_to_cpu)
        ckpt_dir = clef_ckpt.expanduser()
        self.raw_cfg = json.loads((ckpt_dir / QWEN4_CLEF_CONFIG_FILENAME).read_text(encoding="utf-8"))
        self.cfg = HerbQwen4ClefConfig.from_dict(self.raw_cfg)

        bb_cfg = AutoConfig.from_pretrained(model_id, trust_remote_code=False)
        self.processor = AutoProcessor.from_pretrained(model_id, trust_remote_code=True)
        backbone = Qwen4MoeForConditionalGeneration.from_pretrained(
            model_id, config=bb_cfg, torch_dtype=torch.bfloat16, device_map=None
        )
        if self.cfg.truncate_num_layers is not None:
            truncate_qwen4_backbone_layers(backbone, int(self.cfg.truncate_num_layers))
        drop_backbone_lm_head(backbone)

        self.model, _ = load_qwen4_clef_checkpoint(ckpt_dir, backbone=backbone, dtype=torch.bfloat16, device="cpu")
        self.quant_stats = quantize_qwen4_trunk_inplace(self.model.backbone, quant_mode=self.quant_mode)

        if self.device.type == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(self.device)
        n_ple_mods, n_ple_params = move_qwen4_backbone_to_device(
            self.model.backbone, self.device, offload_ple_to_cpu=self.offload_ple_to_cpu
        )
        self.model.head.to(device=self.device, dtype=torch.float32)
        if self.model.alpha_clef is not None:
            self.model.alpha_clef.data = self.model.alpha_clef.data.to(device=self.device, dtype=torch.float32)
        if self.model.tau_lm is not None:
            self.model.tau_lm.data = self.model.tau_lm.data.to(device=self.device, dtype=torch.float32)
        if getattr(self.model, "option_lm_weight", None) is not None:
            self.model.set_option_lm_slice(self.model.option_lm_token_ids, self.model.option_lm_weight, self.model.option_lm_bias)
        self.model.eval()

        self.ple_offloaded = {"modules": int(n_ple_mods), "params": int(n_ple_params)}
        self.steady_vram_gib = (
            round(float(torch.cuda.memory_allocated(self.device)) / (1024.0**3), 3) if self.device.type == "cuda" else 0.0
        )
        self.mem_breakdown = _gpu_buffer_and_param_bytes(self.model)

        # Warmup pass so first UI click reflects steady serving latency
        self.score(
            ScoreRequest(
                state="Warmup system health check: nominal=true",
                questions=[QuestionIn(qid="warm", kind="noul", question="Nominal?", options={"false": "No", "true": "Yes"})],
            )
        )

    def _decode_image(self, image_b64: str | None, blank_image: bool) -> Image.Image | None:
        if not image_b64:
            return None
        payload = image_b64.split(",", 1)[1] if "," in image_b64 else image_b64
        raw = base64.b64decode(payload)
        img = Image.open(io.BytesIO(raw)).convert("RGB")
        if blank_image:
            return Image.new("RGB", img.size, (128, 128, 128))
        return img

    def score(self, req: ScoreRequest) -> dict[str, Any]:
        if not req.questions:
            raise HTTPException(status_code=400, detail="At least one question is required")
        img = self._decode_image(req.image_base64, req.blank_image)
        q_dict: dict[str, dict[str, Any]] = {}
        norm_questions: list[tuple[str, str, str, dict[str, str]]] = []
        for idx, q in enumerate(req.questions):
            qid = str(q.qid or f"q{idx}").strip()
            kind = str(q.kind or "choice").strip().lower()
            if isinstance(q.options, list):
                opt_map = {str(k): str(k) for k in q.options}
            elif q.options:
                opt_map = {str(k): str(v) for k, v in q.options.items()}
            elif kind == "noul":
                opt_map = {"false": "No / False", "true": "Yes / True"}
            else:
                raise HTTPException(status_code=400, detail=f"Question {qid!r} must have >=2 options")
            if kind == "noul":
                criteria: Any = {"true": opt_map.get("true", "Yes / True"), "false": opt_map.get("false", "No / False")}
            elif kind == "score":
                criteria = list(opt_map.keys())
            else:
                criteria = opt_map
            q_dict[qid] = {"type": kind, "instructions": q.question, "criteria": criteria}
            norm_questions.append((qid, kind, q.question, opt_map))

        row: dict[str, Any] = {
            "_evaluation": {"run_id": "playground_req", "dataset": "playground"},
            "state": req.state,
            "questions": q_dict,
        }
        if img is not None:
            row["images"] = [img]

        prompt_style = str(self.raw_cfg.get("prompt_style") or "zero_shot_shared")
        packed_rows, meta_rows = _build_clef_eval_rows([row], preserve_choice_order=(prompt_style != "clef_legacy"))

        with self.lock:
            t0 = time.perf_counter()
            if self.device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(self.device)
            det = predict_qwen4_clef_rows_detailed(
                self.model,
                self.processor,
                packed_rows,
                device=self.device,
                max_seq_len=32768,
                batch_size=4,
                eval_packing_mode="independent",
            )
            if self.device.type == "cuda":
                torch.cuda.synchronize(self.device)
            wall_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            peak_vram_gib = (
                round(float(torch.cuda.max_memory_allocated(self.device)) / (1024.0**3), 3)
                if self.device.type == "cuda"
                else 0.0
            )

        preds, _ = _decode_clef_row_predictions([row], meta_rows, det["probs"])
        row_pred = preds.get("playground_req") or {}
        out_items: list[dict[str, Any]] = []
        for qid, kind, qtext, opt_map in norm_questions:
            p_entry = row_pred.get(qid) or {}
            pmap = p_entry.get("probabilities") or {}
            top_k = max(pmap.items(), key=lambda kv: kv[1])[0] if pmap else ""
            conf = float(pmap.get(top_k, 0.0)) if pmap else 0.0
            ent = -sum(float(v) * math.log(max(float(v), 1e-12)) for v in pmap.values() if float(v) > 0.0)
            out_items.append(
                {
                    "qid": qid,
                    "kind": kind,
                    "question": qtext,
                    "options": opt_map,
                    "top_key": str(top_k),
                    "confidence": round(conf, 6),
                    "entropy_nats": round(ent, 4),
                    "probabilities": {str(k): round(float(v), 6) for k, v in pmap.items()},
                }
            )
        return {
            "wall_ms": wall_ms,
            "peak_vram_gib": peak_vram_gib,
            "image_attached": img is not None,
            "blank_image": bool(req.blank_image),
            "results": out_items,
        }


def build_app(runtime: PlaygroundRuntime) -> FastAPI:
    app = FastAPI(title="Herb-Pro v3 Playground")

    @app.get("/", response_class=HTMLResponse)
    def index() -> HTMLResponse:
        return HTMLResponse(HTML_PAGE)

    @app.get("/api/health")
    def health() -> JSONResponse:
        return JSONResponse(
            {
                "status": "ready",
                "gpu_name": torch.cuda.get_device_name(runtime.device) if runtime.device.type == "cuda" else "cpu",
                "layers": runtime.cfg.num_hidden_layers,
                "quant_mode": runtime.quant_mode,
                "offload_ple_to_cpu": runtime.offload_ple_to_cpu,
                "lm_head_removed": getattr(runtime.model.backbone, "lm_head", None) is None,
                "quant_stats": runtime.quant_stats,
                "memory": {
                    "steady_vram_gib": runtime.steady_vram_gib,
                    "gpu_total_gb": round(runtime.mem_breakdown["gpu_total_bytes"] / 1e9, 2),
                    "cpu_offloaded_gb": round(runtime.mem_breakdown["cpu_offloaded_bytes"] / 1e9, 2),
                },
            }
        )

    @app.get("/api/presets")
    def presets() -> JSONResponse:
        return JSONResponse({"presets": PRESETS})

    @app.post("/api/score")
    def score(req: ScoreRequest) -> JSONResponse:
        return JSONResponse(runtime.score(req))

    return app


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model-id", type=str, default=DEFAULT_QWEN4_MODEL_ID)
    p.add_argument("--clef-ckpt", type=Path, required=True)
    p.add_argument("--quant-mode", type=str, default="int8", choices=["int4", "int8", "bf16"])
    p.add_argument("--offload-ple-to-cpu", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--host", type=str, default="0.0.0.0")
    p.add_argument("--port", type=int, default=8080)
    args = p.parse_args(argv)

    rt = PlaygroundRuntime(
        model_id=args.model_id,
        clef_ckpt=args.clef_ckpt,
        quant_mode=args.quant_mode,
        offload_ple_to_cpu=bool(args.offload_ple_to_cpu),
    )
    app = build_app(rt)
    uvicorn.run(app, host=args.host, port=int(args.port), log_level="info")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
