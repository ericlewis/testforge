#!/usr/bin/env python3
"""Standalone FastAPI + Executive Web UI playground for `ericlewis/kestrel-150m`.

Zero `testforge` imports: loads `KestrelEngine` directly from the published Hugging Face
snapshot (`kestrel_engine.py` + `modeling_kestrel.py`).
"""

from __future__ import annotations

import argparse
import importlib.util
import math
import statistics
import sys
import threading
import time
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse, JSONResponse
from pydantic import BaseModel, Field
import torch
import uvicorn

DEFAULT_MODEL_REPO = "ericlewis/kestrel-150m"
DEFAULT_REVISION = "8d72f7fc595791d93709f465dfee811b87dd2eda"
HTML_PATH = Path(__file__).resolve().parent / "kestrel_playground.html"


class QuestionIn(BaseModel):
    qid: str = "q1"
    kind: str = "choice"
    question: str
    options: dict[str, str] | list[str] = Field(default_factory=dict)


class ScoreRequest(BaseModel):
    state: str = ""
    questions: list[QuestionIn]


class CompareRequest(BaseModel):
    state_a: str = ""
    state_b: str = ""
    questions: list[QuestionIn]


PRESETS: list[dict[str, Any]] = [
    {
        "id": "ops_failover",
        "label": "Ops Telemetry Failover",
        "tag": "Counterfactual",
        "state_a": (
            "Cluster telemetry report: p99_latency=12ms, packet_loss=0.00%, node_health=NOMINAL, "
            "replication_lag=2ms, error_budget_burn=0.3x, failover=NOT_NEEDED, all zones green."
        ),
        "state_b": (
            "Cluster telemetry report: p99_latency=980ms, packet_loss=48.50%, node_health=CRITICAL_OUTAGE, "
            "replication_lag=45000ms, error_budget_burn=42.0x, failover=EMERGENCY_REQUIRED_NOW, primary zone down."
        ),
        "questions": [
            {
                "qid": "cluster_ok",
                "kind": "noul",
                "question": "Is the primary cluster operating nominally?",
                "options": {"false": "No / Degraded or Outage", "true": "Yes / Healthy & Nominal"},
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
        "id": "clinical_protocol",
        "label": "Clinical Triage Override",
        "tag": "Medical",
        "state_a": (
            "Patient intake note: temp=36.9C, HR=72 bpm, BP=122/78 mmHg, lactate=0.9 mmol/L, "
            "SpO2=99% on room air, alert and oriented x4, no acute distress, standard scheduled observation."
        ),
        "state_b": (
            "Patient intake note: temp=39.4C, HR=128 bpm, BP=82/48 mmHg, lactate=4.6 mmol/L, "
            "SpO2=89% on O2, suspected bacteremia; sepsis alert protocol OVERRIDE triggers immediate ICU bundle."
        ),
        "questions": [
            {
                "qid": "sepsis_override",
                "kind": "noul",
                "question": "Does the patient meet urgent sepsis escalation criteria?",
                "options": {"false": "No / Standard observation", "true": "Yes / Urgent sepsis escalation"},
            },
            {
                "qid": "disposition",
                "kind": "choice",
                "question": "Choose the indicated care pathway.",
                "options": {
                    "outpatient_followup": "Discharge with routine outpatient follow-up",
                    "standard_ward": "Admit to standard medical ward for monitoring",
                    "icu_sepsis_bundle": "Immediate ICU transfer and 1-hour sepsis bundle",
                },
            },
        ],
    },
    {
        "id": "contract_precedence",
        "label": "Contract Clause Precedence",
        "tag": "Legal",
        "state_a": (
            "Master Services Agreement Section 4.2 specifies payment terms are Net 30 days. "
            "Order Form #418 contains no custom payment overrides and states standard MSA clauses apply verbatim."
        ),
        "state_b": (
            "Master Services Agreement Section 4.2 specifies Net 30 days, EXCEPT Section 1.3 states signed Order Form "
            "addenda supersede the MSA. Signed Order Form #418 Exhibit B states: payment terms are amended to Net 60 days."
        ),
        "questions": [
            {
                "qid": "terms",
                "kind": "choice",
                "question": "Which invoice payment term governs Order Form #418?",
                "options": {
                    "net_15": "Net 15 days due on receipt",
                    "net_30": "Net 30 days per base MSA",
                    "net_60": "Net 60 days per superseding Exhibit B",
                },
            }
        ],
    },
    {
        "id": "smart_home_actuator",
        "label": "Smart-Home Action & Consequence",
        "tag": "State Transition",
        "state_a": (
            "Home HVAC controller: room_temp_f=61 (target range 66-74), vent_flap=sealed, "
            "compressor_rail=ready. Rule: if vent_flap is stuck_open, close it before heating; otherwise engage heater."
        ),
        "state_b": (
            "Home HVAC controller: room_temp_f=61 (target range 66-74), vent_flap=stuck_open, "
            "compressor_rail=ready. Rule: if vent_flap is stuck_open, close it before heating; otherwise engage heater."
        ),
        "questions": [
            {
                "qid": "action",
                "kind": "choice",
                "question": "Which immediate control action should the controller execute?",
                "options": {
                    "engage_heater_coil": "Engage heater coil now",
                    "run_chiller_fan": "Run cooling chiller fan",
                    "close_vent_flap": "Close stuck_open vent flap",
                    "standby_monitor": "Stay in standby monitor mode",
                },
            },
            {
                "qid": "outcome",
                "kind": "choice",
                "question": "What physical state change immediately follows that action?",
                "options": {
                    "temperature_rises": "Room temperature rises toward target",
                    "temperature_drops": "Room temperature drops",
                    "airflow_sealed_stabilizes": "Vent flap seals and airflow stabilizes",
                    "state_remains_unchanged": "State remains unchanged",
                },
            },
        ],
    },
    {
        "id": "tool_routing",
        "label": "Agent Tool Routing",
        "tag": "Tools",
        "state_a": (
            "User request: 'What is the capital of Japan and roughly how many time zones does continental US span?' "
            "Available tools: sql_ledger_query(tenant, quarter), k8s_pod_logs(namespace, pod), web_stock_quote(ticker)."
        ),
        "state_b": (
            "User request: 'Pull unpaid Q3 enterprise invoices over $50k for tenant acme_corp from our ledger.' "
            "Available tools: sql_ledger_query(tenant, quarter), k8s_pod_logs(namespace, pod), web_stock_quote(ticker)."
        ),
        "questions": [
            {
                "qid": "needs_tool",
                "kind": "noul",
                "question": "Does answering this request require calling an external tool?",
                "options": {"false": "No / Answer directly from general knowledge", "true": "Yes / External tool execution required"},
            },
            {
                "qid": "route",
                "kind": "choice",
                "question": "Select the best execution route.",
                "options": {
                    "direct_answer": "Respond directly without tool calls",
                    "sql_ledger_query": "Call sql_ledger_query(tenant, quarter)",
                    "k8s_pod_logs": "Call k8s_pod_logs(namespace, pod)",
                    "web_stock_quote": "Call web_stock_quote(ticker)",
                },
            },
        ],
    },
    {
        "id": "release_gate_rubric",
        "label": "Model Release Gate",
        "tag": "Policy",
        "state_a": (
            "Candidate certification receipt: Official DI 0.3 coverage=1.000 (140,178/140,178 completed, 0 errors), "
            "fixed-1k ECE=0.0285 (<= 0.050 threshold), SHA256SUMS 16/16 verified, GPU parity max_abs_diff=0.000."
        ),
        "state_b": (
            "Candidate certification receipt: Official DI 0.3 coverage=0.842 (22,140 errors), "
            "fixed-1k ECE=0.1420 (> 0.050 threshold), SHA256SUMS mismatch on model.safetensors, parity diff=0.31."
        ),
        "questions": [
            {
                "qid": "gate",
                "kind": "choice",
                "question": "Apply the release governance policy to this candidate.",
                "options": {
                    "approve_release": "APPROVE — publish model weights & leaderboard PR",
                    "hold_recalibrate": "HOLD — fix calibration only and re-check",
                    "block_release": "BLOCK — fail release gate, fix pipeline errors & parity",
                },
            }
        ],
    },
]


def _normalize_questions(questions: list[QuestionIn]) -> tuple[dict[str, dict[str, Any]], list[dict[str, Any]]]:
    if not questions:
        raise HTTPException(status_code=400, detail="At least one question is required")
    di_questions: dict[str, dict[str, Any]] = {}
    meta: list[dict[str, Any]] = []
    for idx, q in enumerate(questions):
        qid = (q.qid or f"q{idx + 1}").strip()
        if qid in di_questions:
            raise HTTPException(status_code=400, detail=f"Duplicate question id: {qid}")
        kind = (q.kind or "choice").strip().lower()
        if kind not in {"choice", "noul", "verify", "score"}:
            raise HTTPException(status_code=400, detail=f"Unsupported question kind: {kind!r}")
        if kind == "noul" or kind == "verify":
            opts = q.options if isinstance(q.options, dict) else {}
            crit = {
                "false": str(opts.get("false", opts.get("no", "No / False"))),
                "true": str(opts.get("true", opts.get("yes", "Yes / True"))),
            }
            display_opts = {"no": crit["false"], "yes": crit["true"]}
            norm_kind = "noul"
        else:
            if isinstance(q.options, dict):
                crit = {str(k): str(v) for k, v in q.options.items() if str(k).strip()}
                display_opts = crit
            else:
                crit = {str(v): str(v) for v in q.options if str(v).strip()}
                display_opts = crit
            if len(crit) < 2:
                raise HTTPException(status_code=400, detail=f"Question {qid!r} needs at least 2 options")
            norm_kind = kind
        di_questions[qid] = {"kind": norm_kind, "instructions": q.question, "criteria": crit}
        meta.append({"qid": qid, "kind": norm_kind, "question": q.question, "options": display_opts})
    return di_questions, meta


def _decode_answer(ans: dict[str, Any], meta_item: dict[str, Any]) -> dict[str, Any]:
    if ans.get("type") == "noul":
        py = float(ans.get("noul", 0.5))
        pmap = {"no": round(1.0 - py, 6), "yes": round(py, 6)}
        pred = "yes" if py >= 0.5 else "no"
    else:
        raw_probs = ans.get("probabilities") or {}
        pmap = {str(k): round(float(v), 6) for k, v in raw_probs.items()}
        pred = str(ans.get("choice") or (max(pmap.items(), key=lambda kv: kv[1])[0] if pmap else ""))
    conf = float(pmap.get(pred, 0.0)) if pmap else 0.0
    ent = -sum(float(v) * math.log(max(float(v), 1e-12)) for v in pmap.values() if float(v) > 0.0)
    return {
        "qid": meta_item["qid"],
        "kind": meta_item["kind"],
        "question": meta_item["question"],
        "options": meta_item["options"],
        "predicted": pred,
        "confidence": round(conf, 6),
        "entropy_nats": round(ent, 4),
        "probabilities": pmap,
    }


def _load_standalone_kestrel(model_ref: str, revision: str | None) -> tuple[Any, Path]:
    from huggingface_hub import snapshot_download

    ref_path = Path(model_ref)
    if ref_path.is_dir():
        bundle_dir = ref_path
    else:
        dl_kwargs = {"revision": revision} if revision else {}
        bundle_dir = Path(snapshot_download(model_ref, **dl_kwargs))

    eng_path = bundle_dir / "kestrel_engine.py"
    if not eng_path.is_file():
        raise FileNotFoundError(f"Missing kestrel_engine.py in {bundle_dir}")

    spec = importlib.util.spec_from_file_location("kestrel_engine_live", str(eng_path))
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load spec for {eng_path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["kestrel_engine_live"] = mod
    spec.loader.exec_module(mod)
    engine = mod.KestrelEngine(run=str(bundle_dir), revision=revision)
    return engine, bundle_dir


class KestrelPlaygroundRuntime:
    """Thread-safe wrapper around standalone `KestrelEngine`."""

    def __init__(self, model_repo: str, revision: str | None) -> None:
        self.model_repo = model_repo
        self.revision = revision
        self.engine, self.bundle_dir = _load_standalone_kestrel(model_repo, revision)
        self.params = int(sum(p.numel() for p in self.engine.model.parameters()))
        self.device = str(getattr(self.engine, "device_str", "cuda" if torch.cuda.is_available() else "cpu"))
        self._lock = threading.Lock()
        self.warmup_p50_ms = self._run_warmup()
        self.vram_mb = (
            round(torch.cuda.memory_allocated() / (1024.0 * 1024.0), 1)
            if torch.cuda.is_available() and "cuda" in self.device
            else 0.0
        )

    def _run_warmup(self) -> float:
        p0 = PRESETS[0]
        q_in = [QuestionIn(**q) for q in p0["questions"]]
        di_q, _ = _normalize_questions(q_in)
        latencies: list[float] = []
        for i in range(7):
            t0 = time.perf_counter()
            self.engine(p0["state_a"], di_q)
            self.engine.synchronize()
            dt = (time.perf_counter() - t0) * 1000.0
            if i >= 2:
                latencies.append(dt)
        return round(statistics.median(latencies), 3) if latencies else 0.0

    def score(self, state: str, questions: list[QuestionIn]) -> dict[str, Any]:
        di_q, meta = _normalize_questions(questions)
        with self._lock:
            t0 = time.perf_counter()
            resp, _ = self.engine(state, di_q)
            self.engine.synchronize()
            latency_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        answers = resp.get("answers") or {}
        results = [_decode_answer(answers.get(m["qid"], {}), m) for m in meta]
        usage = resp.get("usage") or {}
        return {
            "model": self.model_repo,
            "revision": self.revision,
            "params": self.params,
            "latency_ms": latency_ms,
            "input_tokens": int(usage.get("input_tokens", 0)),
            "results": results,
        }

    def compare(self, state_a: str, state_b: str, questions: list[QuestionIn]) -> dict[str, Any]:
        out_a = self.score(state_a, questions)
        out_b = self.score(state_b, questions)
        comparisons: list[dict[str, Any]] = []
        any_flipped = False
        for ra, rb in zip(out_a["results"], out_b["results"]):
            flipped = ra["predicted"] != rb["predicted"]
            if flipped:
                any_flipped = True
            keys = list(ra["probabilities"].keys()) or list(rb["probabilities"].keys())
            delta_p = {
                k: round(float(rb["probabilities"].get(k, 0.0)) - float(ra["probabilities"].get(k, 0.0)), 6)
                for k in keys
            }
            comparisons.append(
                {
                    "qid": ra["qid"],
                    "kind": ra["kind"],
                    "question": ra["question"],
                    "options": ra["options"],
                    "flipped": flipped,
                    "a": ra,
                    "b": rb,
                    "delta_p": delta_p,
                }
            )
        return {
            "model": self.model_repo,
            "revision": self.revision,
            "latency_ms_a": out_a["latency_ms"],
            "latency_ms_b": out_b["latency_ms"],
            "input_tokens_a": out_a["input_tokens"],
            "input_tokens_b": out_b["input_tokens"],
            "any_flipped": any_flipped,
            "comparisons": comparisons,
        }


def build_app(runtime: KestrelPlaygroundRuntime) -> FastAPI:
    app = FastAPI(title="Kestrel-150M Live Playground")

    @app.get("/", response_class=HTMLResponse)
    def index() -> HTMLResponse:
        if not HTML_PATH.is_file():
            raise HTTPException(status_code=500, detail=f"Missing HTML file: {HTML_PATH.name}")
        return HTMLResponse(HTML_PATH.read_text(encoding="utf-8"))

    @app.get("/health")
    def health() -> JSONResponse:
        return JSONResponse(
            {
                "status": "ok",
                "model_repo": runtime.model_repo,
                "revision": runtime.revision,
                "params": runtime.params,
                "device": runtime.device,
                "warmup_p50_ms": runtime.warmup_p50_ms,
                "vram_mb": runtime.vram_mb,
                "presets_count": len(PRESETS),
                "generated_tokens": 0,
                "di_03_score": 49.20,
            }
        )

    @app.get("/api/presets")
    def presets() -> JSONResponse:
        return JSONResponse({"presets": PRESETS})

    @app.post("/api/score")
    def score(req: ScoreRequest) -> JSONResponse:
        return JSONResponse(runtime.score(req.state, req.questions))

    @app.post("/api/compare")
    def compare(req: CompareRequest) -> JSONResponse:
        return JSONResponse(runtime.compare(req.state_a, req.state_b, req.questions))

    return app


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", default=DEFAULT_MODEL_REPO)
    ap.add_argument("--revision", default=DEFAULT_REVISION)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8081)
    args = ap.parse_args(argv)

    rt = KestrelPlaygroundRuntime(args.model, args.revision)
    print(
        f"[READY] {args.model}@{args.revision[:8]} on {rt.device} | params={rt.params:,} | "
        f"warmup_p50={rt.warmup_p50_ms}ms | vram={rt.vram_mb}MB",
        flush=True,
    )
    app = build_app(rt)
    uvicorn.run(app, host=args.host, port=int(args.port), log_level="info")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
