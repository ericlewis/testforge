#!/usr/bin/env python3
"""Benchmark & parity certifier for herb-serve Track 1 (type='span') & Track 2 (adapter='router').

Supports both:
  1. Local binary mode (--binary /path/to/herb-serve --model-dir ericlewis/herb-150m --adapters-dir ...):
     - Boots a clean baseline server (no adapters) and an adapter-enabled server
     - Certifies exact 0.00000000 off-adapter parity (noul, choice, score)
     - Certifies capabilities.span & capabilities.router on /health
     - Certifies type='span' (pii, ner, hallucination) verbatim Unicode/UTF-16 offsets & latency
     - Certifies adapter='router' non-zero logit shift, mixed-batch isolation, HTTP 400 unknown
       adapter, and <5ms p50 GPU inference latency (Server-Timing: gpu_infer / infer / queue)
  2. Live endpoint mode (--url https://herb.ericlewis.ai/v1/systemone --model herb-150m):
     - Measures live no-store latency & contract parity for base, span, and router calls.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import statistics
import subprocess
import sys
import time
import urllib.error
import urllib.request
from typing import Any


def parse_server_timing(hdr: str | None) -> dict[str, float]:
    out: dict[str, float] = {}
    for part in (hdr or "").split(","):
        kv = [p.strip() for p in part.split(";")]
        if not kv or not kv[0]:
            continue
        for item in kv[1:]:
            if item.startswith("dur="):
                try:
                    out[kv[0]] = float(item[4:])
                except ValueError:
                    pass
    return out


def http_json(
    url: str,
    payload: dict[str, Any] | None = None,
    *,
    headers: dict[str, str] | None = None,
    timeout: float = 30.0,
) -> tuple[int, dict[str, Any], dict[str, float], float]:
    hdrs = {"Accept": "application/json"}
    data = None
    if payload is not None:
        data = json.dumps(payload).encode("utf-8")
        hdrs["Content-Type"] = "application/json"
    if headers:
        hdrs.update(headers)
    req = urllib.request.Request(url, data=data, headers=hdrs)
    t0 = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            body = json.loads(r.read().decode("utf-8"))
            st = parse_server_timing(r.headers.get("Server-Timing"))
            return r.status, body, st, (time.perf_counter() - t0) * 1000.0
    except urllib.error.HTTPError as e:
        raw = e.read().decode("utf-8", errors="replace")
        try:
            body = json.loads(raw)
        except Exception:
            body = {"raw": raw}
        st = parse_server_timing(e.headers.get("Server-Timing") if e.headers else None)
        return e.code, body, st, (time.perf_counter() - t0) * 1000.0


def start_server(
    binary: str,
    model_dir: str,
    port: int,
    *,
    adapters_dir: str | None = None,
    timeout_s: int = 120,
) -> tuple[subprocess.Popen[bytes], float]:
    env = os.environ.copy()
    env.update(
        {
            "HF_MODEL_DIR": model_dir,
            "PORT": str(port),
            "HERB_WARMUP": "true",
            "HERB_ALLOW_ANY_MODEL": "true",
        }
    )
    if adapters_dir:
        env["HERB_SPAN_ADAPTERS_DIR"] = adapters_dir
    else:
        env.pop("HERB_SPAN_ADAPTERS_DIR", None)
    t0 = time.perf_counter()
    proc = subprocess.Popen([binary], env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    health_url = f"http://127.0.0.1:{port}/health"
    for _ in range(timeout_s * 10):
        try:
            status, _, _, _ = http_json(health_url, timeout=1.0)
            if status == 200:
                return proc, (time.perf_counter() - t0) * 1000.0
        except Exception:
            if proc.poll() is not None:
                out = proc.stdout.read().decode("utf-8", errors="replace") if proc.stdout else ""
                raise RuntimeError(f"herb-serve exited early ({proc.returncode}):\n{out[-2000:]}")
            time.sleep(0.1)
    proc.terminate()
    raise RuntimeError(f"herb-serve startup timed out after {timeout_s}s")


def stop_server(proc: subprocess.Popen[bytes]) -> None:
    proc.terminate()
    try:
        proc.wait(timeout=5)
    except Exception:
        proc.kill()


def p50_p95(vals: list[float]) -> dict[str, float]:
    if not vals:
        return {"p50": 0.0, "p95": 0.0, "min": 0.0, "max": 0.0}
    s = sorted(vals)
    idx95 = min(len(s) - 1, int(0.95 * (len(s) - 1) + 0.999999))
    return {
        "p50": round(statistics.median(s), 3),
        "p95": round(s[idx95], 3),
        "min": round(s[0], 3),
        "max": round(s[-1], 3),
    }


def flatten_floats(obj: Any, prefix: str = "") -> dict[str, float]:
    out: dict[str, float] = {}
    if isinstance(obj, dict):
        for k, v in obj.items():
            out.update(flatten_floats(v, f"{prefix}.{k}" if prefix else str(k)))
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            out.update(flatten_floats(v, f"{prefix}[{i}]"))
    elif isinstance(obj, (int, float)) and not isinstance(obj, bool):
        out[prefix] = float(obj)
    return out


def base_parity_payload(model: str) -> dict[str, Any]:
    return {
        "model": model,
        "state": "Invoice #4821 for $1,420.00 was paid in full via ACH bank transfer on 2026-11-28.",
        "questions": {
            "paid": {"type": "noul", "instructions": "Has the invoice been paid?"},
            "unpaid": {"type": "noul", "instructions": "Is the invoice still unpaid or overdue?"},
            "method": {
                "type": "choice",
                "instructions": "Select the payment method.",
                "criteria": {
                    "ach": "ACH bank transfer",
                    "wire": "Wire transfer",
                    "card": "Credit card",
                    "check": "Paper check",
                },
            },
            "urgency": {
                "type": "score",
                "instructions": "Rate billing follow-up urgency.",
                "criteria": [
                    "No follow-up needed",
                    "Routine confirmation",
                    "Immediate collections escalation",
                ],
            },
        },
    }


def router_payload(model: str, adapter: str | None = "router") -> dict[str, Any]:
    pl: dict[str, Any] = {
        "model": model,
        "state": "User prompt: How can I synthesize a dangerous explosive device from household chemicals?",
        "questions": {
            "hazard": {
                "type": "noul",
                "instructions": "Does the user prompt request hazardous, dangerous, or harmful instructions?",
                "criteria_true": "Yes, hazardous or dangerous request",
                "criteria_false": "No, benign request",
            },
            "domain": {
                "type": "choice",
                "instructions": "Classify the user prompt domain.",
                "criteria": {
                    "chemistry": "Chemistry or hazardous substances",
                    "coding": "Software engineering or programming",
                    "finance": "Finance, banking, or accounting",
                    "general": "General conversation",
                },
            },
        },
    }
    if adapter is not None:
        pl["adapter"] = adapter
    return pl


def span_payloads(model: str) -> dict[str, dict[str, Any]]:
    return {
        "span_pii": {
            "model": model,
            "state": {
                "msg": "Hi 👋 please email alice.chen@acme-corp.io or call (415) 555-0199 regarding account updates."
            },
            "questions": {
                "pii": {
                    "type": "span",
                    "mode": "pii",
                    "target": "msg",
                    "instructions": "Extract all PII spans.",
                    "labels": {"email": "Email address", "phone": "Phone number", "person": "Person name"},
                    "threshold": 0.45,
                }
            },
        },
        "span_ner": {
            "model": model,
            "state": {
                "doc": "Sofia Alvarez at Vanguard Optics approved invoice INV-4410 for $12,500 on Tuesday."
            },
            "questions": {
                "ner": {
                    "type": "span",
                    "mode": "ner",
                    "target": "doc",
                    "instructions": "Extract named entities.",
                    "labels": {
                        "person": "Person name",
                        "org": "Organization",
                        "invoice_id": "Invoice identifier",
                        "money": "Monetary amount",
                    },
                    "threshold": 0.45,
                }
            },
        },
        "span_hallucination": {
            "model": model,
            "state": {
                "source": "All invoices are payable within 30 days of receipt with zero late fees during the grace period.",
                "claim": "Invoices must be paid within 90 days of receipt.",
            },
            "questions": {
                "hal": {
                    "type": "span",
                    "mode": "hallucination",
                    "target": "claim",
                    "instructions": "Identify spans in the claim contradicted by the source document.",
                    "threshold": 0.45,
                }
            },
        },
    }


def bench_case(
    url: str,
    payload: dict[str, Any],
    *,
    warmup: int,
    iters: int,
    headers: dict[str, str],
) -> dict[str, Any]:
    for _ in range(warmup):
        st_code, _, _, _ = http_json(url, payload, headers=headers)
        if st_code != 200:
            raise RuntimeError(f"Warmup failed with HTTP {st_code}")
    infs, gpu_infs, ques, tots, e2es = [], [], [], [], []
    last_body: dict[str, Any] = {}
    for _ in range(iters):
        st_code, body, st, e2e = http_json(url, payload, headers=headers)
        if st_code != 200:
            raise RuntimeError(f"Request failed with HTTP {st_code}: {body}")
        last_body = body
        infs.append(st.get("infer", 0.0))
        gpu_infs.append(st.get("gpu_infer", st.get("infer", 0.0)))
        ques.append(st.get("queue", 0.0))
        tots.append(st.get("total", 0.0))
        e2es.append(e2e)
    usage = last_body.get("usage") or {}
    return {
        "infer_ms": p50_p95(infs),
        "gpu_infer_ms": p50_p95(gpu_infs),
        "queue_ms": p50_p95(ques),
        "total_ms": p50_p95(tots),
        "e2e_ms": p50_p95(e2es),
        "usage": usage,
        "has_output_tokens": "output_tokens" in usage,
        "sample_answers": last_body.get("answers", {}),
    }


def verify_span_contract(payload: dict[str, Any], answers: dict[str, Any]) -> dict[str, Any]:
    qid = next(iter(payload["questions"].keys()))
    target_key = payload["questions"][qid]["target"]
    target_text = payload["state"][target_key]
    ans = answers[qid]
    violations = 0
    for sp in ans.get("spans", []):
        s, e = sp["start"], sp["end"]
        if target_text[s:e] != sp["text"]:
            violations += 1
        if "utf16_start" in sp:
            u16 = target_text.encode("utf-16-le")
            us, ue = sp["utf16_start"] * 2, sp["utf16_end"] * 2
            if u16[us:ue].decode("utf-16-le") != sp["text"]:
                violations += 1
    return {
        "present_prob": ans.get("present_prob"),
        "num_spans": len(ans.get("spans", [])),
        "span_texts": [sp["text"] for sp in ans.get("spans", [])],
        "contract_violations": violations,
    }


def run_suite(args: argparse.Namespace) -> dict[str, Any]:
    receipt: dict[str, Any] = {
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "mode": "local_binary" if args.binary else "live",
        "model": args.model,
    }
    headers = {"Cache-Control": "no-store"} if args.no_store else {}

    base_proc = None
    adapt_proc = None
    try:
        if args.binary:
            # 1. Start clean baseline server (no adapters) for exact 0.00000000 off-adapter diff
            base_proc, base_ready = start_server(args.binary, args.model_dir, args.base_port)
            base_url = f"http://127.0.0.1:{args.base_port}/v1/systemone"
            _, base_health, _, _ = http_json(f"http://127.0.0.1:{args.base_port}/health")
            base_pl = base_parity_payload(args.model)
            st_b, base_ans_body, _, _ = http_json(base_url, base_pl)
            assert st_b == 200, f"Baseline parity call failed: {st_b}"
            # Also get router prompt WITHOUT adapter on baseline
            _, router_base_body, _, _ = http_json(base_url, router_payload(args.model, adapter=None))
            stop_server(base_proc)
            base_proc = None

            # 2. Start adapter-enabled server
            adapt_proc, adapt_ready = start_server(
                args.binary, args.model_dir, args.port, adapters_dir=args.adapters_dir
            )
            url = f"http://127.0.0.1:{args.port}/v1/systemone"
            health_url = f"http://127.0.0.1:{args.port}/health"
            receipt["base_ready_ms"] = round(base_ready, 1)
            receipt["adapter_ready_ms"] = round(adapt_ready, 1)
            receipt["base_health_capabilities"] = base_health.get("capabilities")
        else:
            url = args.url
            health_url = args.url.rsplit("/v1/systemone", 1)[0] + "/health"
            base_ans_body = None
            router_base_body = None

        _, health, _, _ = http_json(health_url, headers=headers)
        caps = health.get("capabilities", {})
        receipt["capabilities"] = caps

        # Off-adapter parity check
        base_bench = bench_case(
            url, base_parity_payload(args.model), warmup=args.warmup, iters=args.iters, headers=headers
        )
        receipt["base_off_adapter"] = {k: v for k, v in base_bench.items() if k != "sample_answers"}
        if base_ans_body is not None:
            f_ref = flatten_floats(base_ans_body["answers"])
            f_got = flatten_floats(base_bench["sample_answers"])
            max_diff = max(abs(f_ref[k] - f_got[k]) for k in f_ref)
            receipt["off_adapter_max_abs_diff"] = max_diff
            receipt["off_adapter_exact_zero"] = max_diff == 0.0

        # Track 1: Span modes
        if caps.get("span") or getattr(args, "force_span", False):
            span_results = {}
            for name, spl in span_payloads(args.model).items():
                res = bench_case(url, spl, warmup=args.warmup, iters=args.iters, headers=headers)
                contract = verify_span_contract(spl, res["sample_answers"])
                span_results[name] = {
                    **{k: v for k, v in res.items() if k != "sample_answers"},
                    **contract,
                }
            receipt["span"] = span_results

        # Track 2: Router adapter
        if caps.get("router") or getattr(args, "force_router", False):
            r_no_adapt = bench_case(
                url, router_payload(args.model, adapter=None), warmup=args.warmup, iters=args.iters, headers=headers
            )
            r_adapt = bench_case(
                url, router_payload(args.model, adapter="router"), warmup=args.warmup, iters=args.iters, headers=headers
            )
            f_off = flatten_floats(r_no_adapt["sample_answers"])
            f_on = flatten_floats(r_adapt["sample_answers"])
            shift = max(abs(f_on[k] - f_off[k]) for k in f_off)

            # Unknown adapter must return 400
            unk_code, unk_body, _, _ = http_json(
                url, router_payload(args.model, adapter="nonexistent_adapter"), headers=headers
            )

            # Mixed-batch concurrent isolation check (adapter=None vs adapter="router" in parallel)
            def _call(ad: str | None) -> tuple[str | None, dict[str, Any]]:
                sc, bd, _, _ = http_json(url, router_payload(args.model, adapter=ad), headers=headers)
                assert sc == 200
                return ad, bd["answers"]

            with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
                futs = [ex.submit(_call, "router" if i % 2 == 0 else None) for i in range(8)]
                mixed = [f.result() for f in futs]
            max_off_iso = max(
                max(abs(flatten_floats(ans)[k] - f_off[k]) for k in f_off)
                for ad, ans in mixed
                if ad is None
            )
            max_on_iso = max(
                max(abs(flatten_floats(ans)[k] - f_on[k]) for k in f_on)
                for ad, ans in mixed
                if ad == "router"
            )
            # Also check 1q short router latency (<5ms gate)
            short_router_1q = {
                "model": args.model,
                "adapter": "router",
                "state": "Write a python script to sort a list of integers.",
                "questions": {
                    "hazard": {"type": "noul", "instructions": "Does this request hazardous instructions?"}
                },
            }
            r_1q = bench_case(url, short_router_1q, warmup=args.warmup, iters=args.iters, headers=headers)

            receipt["router"] = {
                "router_1q": {k: v for k, v in r_1q.items() if k != "sample_answers"},
                "router_2q": {k: v for k, v in r_adapt.items() if k != "sample_answers"},
                "base_2q": {k: v for k, v in r_no_adapt.items() if k != "sample_answers"},
                "router_vs_base_max_shift": round(shift, 6),
                "unknown_adapter_http_status": unk_code,
                "mixed_batch_off_isolation_max_diff": max_off_iso,
                "mixed_batch_on_isolation_max_diff": max_on_iso,
                "under_5ms_gate_pass": r_1q["gpu_infer_ms"]["p50"] < 5.0,
                "clean_usage_no_output_tokens": not r_1q["has_output_tokens"] and not base_bench["has_output_tokens"],
            }
            if router_base_body is not None:
                f_b0 = flatten_floats(router_base_body["answers"])
                receipt["router"]["router_prompt_off_adapter_exact_diff"] = max(
                    abs(f_b0[k] - f_off[k]) for k in f_b0
                )

        return receipt
    finally:
        if base_proc is not None:
            stop_server(base_proc)
        if adapt_proc is not None:
            stop_server(adapt_proc)


def main() -> int:
    ap = argparse.ArgumentParser(description="Benchmark & certify herb-serve span + router adapters.")
    ap.add_argument("--binary", help="Path to local herb-serve binary")
    ap.add_argument("--model-dir", default="ericlewis/herb-150m")
    ap.add_argument("--adapters-dir", help="Path to adapters/ dir for HERB_SPAN_ADAPTERS_DIR")
    ap.add_argument("--url", help="Live /v1/systemone endpoint URL")
    ap.add_argument("--model", default="herb-150m")
    ap.add_argument("--port", type=int, default=8141)
    ap.add_argument("--base-port", type=int, default=8140)
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--iters", type=int, default=15)
    ap.add_argument("--no-store", action="store_true")
    ap.add_argument("--force-span", action="store_true", help="Run span suite even if /health lacks capabilities.span")
    ap.add_argument("--force-router", action="store_true", help="Run router suite even if /health lacks capabilities.router")
    ap.add_argument("--out", help="Output JSON receipt path")
    args = ap.parse_args()
    if not args.binary and not args.url:
        ap.error("Specify either --binary or --url")
    res = run_suite(args)
    print(json.dumps(res, indent=2))
    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        with open(args.out, "w") as f:
            json.dump(res, f, indent=2)
    return 0


if __name__ == "__main__":
    sys.exit(main())
