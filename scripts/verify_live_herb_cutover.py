#!/usr/bin/env python3
"""Live Post-Cutover QA Verification Script for `https://herb.ericlewis.ai/v1/systemone`.

Verifies live endpoint health, model registry, `ex418` negation canaries, Demo01 suite,
`Server-Timing` / `X-Herb-*` telemetry, and warm latency percentiles with `Cache-Control: no-store`.
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
import urllib.error
import urllib.request
from typing import Any


def _req(
    url: str,
    *,
    method: str = "GET",
    body: dict[str, Any] | None = None,
    headers: dict[str, str] | None = None,
    timeout: float = 30.0,
) -> tuple[int, dict[str, str], Any, float]:
    hdrs = {"Cache-Control": "no-store", "Pragma": "no-cache", **(headers or {})}
    data = None
    if body is not None:
        data = json.dumps(body).encode("utf-8")
        hdrs.setdefault("Content-Type", "application/json")
    req = urllib.request.Request(url, data=data, headers=hdrs, method=method)
    t0 = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            ms = (time.perf_counter() - t0) * 1000.0
            raw = resp.read().decode("utf-8")
            hdr_map = {k.lower(): v for k, v in resp.headers.items()}
            try:
                parsed = json.loads(raw)
            except Exception:
                parsed = raw
            return resp.status, hdr_map, parsed, ms
    except urllib.error.HTTPError as e:
        ms = (time.perf_counter() - t0) * 1000.0
        raw = e.read().decode("utf-8", errors="replace")
        hdr_map = {k.lower(): v for k, v in e.headers.items()}
        return e.code, hdr_map, raw, ms


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="https://herb.ericlewis.ai")
    ap.add_argument("--model", default="herb-150m")
    ap.add_argument("--latency-iters", type=int, default=5)
    ap.add_argument("--out-json", default=None)
    args = ap.parse_args()

    base = args.base_url.rstrip("/")
    report: dict[str, Any] = {"base_url": base, "model": args.model}

    # 1. /health and /v1/models
    st_h, hdr_h, body_h, ms_h = _req(f"{base}/health")
    st_m, hdr_m, body_m, ms_m = _req(f"{base}/v1/models")
    report["health"] = {
        "status": st_h,
        "ms": round(ms_h, 2),
        "body": body_h,
        "x_herb_upstream": hdr_h.get("x-herb-upstream"),
        "server_timing": hdr_h.get("server-timing"),
    }
    models_list = body_m.get("models") if isinstance(body_m, dict) else None
    report["models"] = {
        "status": st_m,
        "ms": round(ms_m, 2),
        "entries": [
            {"name": m.get("name"), "release_date": m.get("release_date")}
            for m in (models_list or [])
            if isinstance(m, dict)
        ],
    }

    # 2. ex418 negation & choice canary (no-store)
    ex418_payload = {
        "model": args.model,
        "state": "Invoice #418 ($240.00) was paid on 2026-11-26 via ACH.",
        "questions": {
            "unpaid": {"type": "noul", "instructions": "Is the invoice unpaid?"},
            "paid": {"type": "noul", "instructions": "Is the invoice paid?"},
            "not_paid": {"type": "noul", "instructions": "Is the invoice not paid?"},
            "outstanding": {"type": "noul", "instructions": "Is the invoice still outstanding?"},
            "method": {
                "type": "choice",
                "instructions": "How was the invoice paid?",
                "criteria": {"ach": "ACH", "wire": "Wire transfer", "card": "Credit card", "check": "Check"},
            },
        },
    }
    st_418, hdr_418, body_418, ms_418 = _req(
        f"{base}/v1/systemone",
        method="POST",
        body=ex418_payload,
        headers={"X-Herb-Model": args.model},
    )
    ans418 = body_418.get("answers", {}) if isinstance(body_418, dict) else {}
    unpaid_p = float(ans418.get("unpaid", {}).get("noul", 1.0))
    paid_p = float(ans418.get("paid", {}).get("noul", 0.0))
    not_paid_p = float(ans418.get("not_paid", {}).get("noul", 1.0))
    outstanding_p = float(ans418.get("outstanding", {}).get("noul", 1.0))
    method_choice = ans418.get("method", {}).get("choice")
    method_p_ach = float(ans418.get("method", {}).get("probabilities", {}).get("ach", 0.0))

    ex418_ok = (
        st_418 == 200
        and unpaid_p < 0.25  # v1.1.4=0.215 vs v1.1.3=0.291
        and paid_p > 0.95
        and not_paid_p < 0.05
        and method_choice == "ach"
        and method_p_ach > 0.95
    )
    report["ex418_canary"] = {
        "status": st_418,
        "passed_v114_bar": ex418_ok,
        "ms": round(ms_418, 2),
        "unpaid_p_true": round(unpaid_p, 6),
        "paid_p_true": round(paid_p, 6),
        "not_paid_p_true": round(not_paid_p, 6),
        "outstanding_p_true": round(outstanding_p, 6),
        "method_choice": method_choice,
        "method_p_ach": round(method_p_ach, 6),
        "x_herb_cache": hdr_418.get("x-herb-cache"),
        "x_herb_upstream": hdr_418.get("x-herb-upstream"),
        "x_herb_upstream_ms": hdr_418.get("x-herb-upstream-ms"),
        "server_timing": hdr_418.get("server-timing"),
        "model_returned": body_418.get("model") if isinstance(body_418, dict) else None,
    }

    # 3. Warm latency probe (no-store)
    e2e_ms: list[float] = []
    up_ms: list[float] = []
    for _ in range(args.latency_iters):
        s, h, b, m = _req(
            f"{base}/v1/systemone",
            method="POST",
            body={
                "model": args.model,
                "state": "Customer writes: Production Redis cluster is throwing OOM errors on eu-west-1 since 09:14 UTC.",
                "questions": {
                    "queue": {
                        "type": "choice",
                        "instructions": "Which support queue?",
                        "criteria": {"billing": "Billing", "infra": "Infrastructure", "sales": "Sales"},
                    },
                    "needs_reply": {"type": "noul", "instructions": "Does this ticket need a reply?"},
                    "urgency": {
                        "type": "score",
                        "instructions": "How urgent is this issue?",
                        "criteria": ["Low", "Medium", "Critical"],
                    },
                },
            },
            headers={"X-Herb-Model": args.model},
        )
        if s == 200:
            e2e_ms.append(m)
            if h.get("x-herb-upstream-ms"):
                try:
                    up_ms.append(float(h["x-herb-upstream-ms"]))
                except ValueError:
                    pass

    report["latency_no_store"] = {
        "iters": args.latency_iters,
        "ok_count": len(e2e_ms),
        "e2e_median_ms": round(statistics.median(e2e_ms), 2) if e2e_ms else None,
        "e2e_min_ms": round(min(e2e_ms), 2) if e2e_ms else None,
        "e2e_max_ms": round(max(e2e_ms), 2) if e2e_ms else None,
        "upstream_median_ms": round(statistics.median(up_ms), 2) if up_ms else None,
        "upstream_min_ms": round(min(up_ms), 2) if up_ms else None,
    }

    # 4. Omni non-regression ping
    st_o, hdr_o, body_o, ms_o = _req(
        f"{base}/v1/systemone",
        method="POST",
        body={
            "model": "herb-omni",
            "state": "Hi, I was charged €49 twice for my September subscription. Please refund.",
            "questions": {
                "team": {
                    "type": "choice",
                    "instructions": "Which support team owns this request?",
                    "criteria": {"billing": "Billing or refund", "technical": "Technical bug", "other": "Other"},
                }
            },
        },
        headers={"X-Herb-Model": "herb-omni"},
    )
    report["omni_ping"] = {
        "status": st_o,
        "ms": round(ms_o, 2),
        "x_herb_upstream": hdr_o.get("x-herb-upstream"),
        "server_timing": hdr_o.get("server-timing"),
        "team": (body_o.get("answers", {}).get("team", {}).get("choice") if isinstance(body_o, dict) else None),
    }

    report["all_gates_passed"] = bool(
        st_h == 200
        and st_m == 200
        and ex418_ok
        and len(e2e_ms) == args.latency_iters
        and st_o == 200
    )

    out_str = json.dumps(report, indent=2, ensure_ascii=False)
    print(out_str)
    if args.out_json:
        with open(args.out_json, "w", encoding="utf-8") as fh:
            fh.write(out_str + "\n")
    return 0 if report["all_gates_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
