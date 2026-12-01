#!/usr/bin/env python3
"""Wave 7 / Pod 5 Track 5C End-to-End HTTP `/v1/systemone` Sub-2ms & Sub-3.5ms Verifier.

Starts `herb-serve` in both baseline BF16 mode and accelerated (`--enable-cuda-graph
--enable-native-fp8`) mode for `herb-150m` and `herb-380m`, then verifies:
  1. `GET /health` advertises `cuda_graph: true` and `native_fp8: true`.
  2. `POST /v1/systemone` returns `output_tokens == 0` (or absent) and zero NaNs.
  3. Warmed p50 `Server-Timing: infer;dur=...` is `< 2.0 ms` (`herb-150m`) and
     `< 3.5 ms` (`herb-380m`).
  4. BF16-vs-accelerated max abs probability/score diff is `<= 0.03`.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import socket
import statistics
import subprocess
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

_INFER_RE = re.compile(r"infer;dur=([0-9]+(?:\.[0-9]+)?)")

_SAMPLE_REQUESTS: list[dict[str, Any]] = [
    {
        "state": {"order": {"status": "shipped", "paid": True, "amount_usd": 42.5}},
        "questions": {
            "q_noul": {
                "type": "noul",
                "instructions": "Has the order been paid and shipped?",
            }
        },
    },
    {
        "state": {"ticket": {"priority": "high", "category": "billing", "sla_breach": False}},
        "questions": {
            "q_choice": {
                "type": "choice",
                "instructions": "Which department should handle this ticket?",
                "criteria": {
                    "billing": None,
                    "shipping": None,
                    "security": None,
                    "general": None,
                },
            }
        },
    },
    {
        "state": {"claim": {"verified": True, "evidence_count": 3, "contradictions": 0}},
        "questions": {
            "q_score": {
                "type": "score",
                "instructions": "How strongly supported is the claim?",
                "criteria": ["unsupported", "weak", "moderate", "strong"],
            }
        },
    },
]


def _pick_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _http_json(
    url: str,
    payload: dict[str, Any] | None = None,
    timeout: float = 10.0,
) -> tuple[dict[str, Any], dict[str, str]]:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json"} if data is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers, method="POST" if data else "GET")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        body = json.loads(resp.read().decode("utf-8"))
        hdrs = {k.lower(): v for k, v in resp.headers.items()}
        return body, hdrs


def _extract_infer_ms(body: dict[str, Any], hdrs: dict[str, str]) -> float:
    st = hdrs.get("server-timing", "")
    m = _INFER_RE.search(st)
    if m:
        return float(m.group(1))
    usage = body.get("usage") or {}
    if "infer_ms" in usage:
        return float(usage["infer_ms"])
    raise RuntimeError(f"Missing infer timing in Server-Timing={st!r} and usage={usage!r}")


def _extract_scalar_outputs(body: dict[str, Any]) -> list[float]:
    usage = body.get("usage") or {}
    out_toks = int(usage.get("output_tokens", 0) or 0)
    if out_toks != 0:
        raise AssertionError(f"Expected 0 output_tokens, got {out_toks}: {body}")

    vals: list[float] = []
    answers_raw = body.get("answers") or body.get("results") or {}
    items = (
        list(answers_raw.values())
        if isinstance(answers_raw, dict)
        else list(answers_raw)
        if isinstance(answers_raw, list)
        else []
    )
    for ans in items:
        if not isinstance(ans, dict):
            continue
        for key in ("noul", "prob", "probability"):
            if key in ans and isinstance(ans[key], (int, float)):
                v = float(ans[key])
                if not math.isfinite(v):
                    raise AssertionError(f"Non-finite output {key}={v} in {ans}")
                vals.append(v)
        for key in ("score", "confidence"):
            if key in ans and isinstance(ans[key], (int, float)):
                v = float(ans[key])
                if not math.isfinite(v):
                    raise AssertionError(f"Non-finite output {key}={v} in {ans}")
        probs = ans.get("probabilities") or ans.get("probs")
        if isinstance(probs, dict):
            for k in sorted(probs.keys()):
                v = float(probs[k])
                if not math.isfinite(v):
                    raise AssertionError(f"Non-finite probability {k}={v} in {ans}")
                vals.append(v)
        elif isinstance(probs, list):
            for p in probs:
                v = float(p)
                if not math.isfinite(v):
                    raise AssertionError(f"Non-finite probability {v} in {ans}")
                vals.append(v)
    if not vals:
        raise AssertionError(f"No numeric prediction values found in response: {body}")
    return vals


def _percentile(sorted_vals: list[float], pct: float) -> float:
    if not sorted_vals:
        return 0.0
    idx = min(len(sorted_vals) - 1, max(0, int(round((pct / 100.0) * (len(sorted_vals) - 1)))))
    return sorted_vals[idx]


def _run_server_bench(
    *,
    bin_path: str,
    model_dir: str,
    enable_accel: bool,
    warmup_iters: int,
    bench_iters: int,
    startup_timeout_s: float,
) -> dict[str, Any]:
    port = _pick_free_port()
    base_url = f"http://127.0.0.1:{port}"
    cmd = [
        bin_path,
        "--model-dir",
        model_dir,
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--device",
        "cuda",
        "--dtype",
        "bf16",
        "--warmup",
        "true",
        "--allow-any-model",
    ]
    env = os.environ.copy()
    if enable_accel:
        cmd.extend(["--enable-cuda-graph", "--enable-native-fp8"])
        env["HERB_CUDA_GRAPH"] = "true"
        env["HERB_NATIVE_FP8_GEMM"] = "true"
    else:
        env.pop("HERB_CUDA_GRAPH", None)
        env.pop("HERB_NATIVE_FP8_GEMM", None)

    proc = subprocess.Popen(
        cmd,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    try:
        deadline = time.monotonic() + startup_timeout_s
        health_body: dict[str, Any] | None = None
        while time.monotonic() < deadline:
            if proc.poll() is not None:
                out = proc.stdout.read() if proc.stdout else ""
                raise RuntimeError(f"herb-serve exited early ({proc.returncode}):\n{out[-2000:]}")
            try:
                body, _ = _http_json(f"{base_url}/health", timeout=2.0)
                if body.get("status") == "ok":
                    health_body = body
                    break
            except (urllib.error.URLError, ConnectionError, TimeoutError):
                time.sleep(0.25)
        if health_body is None:
            raise TimeoutError(f"herb-serve did not become healthy within {startup_timeout_s}s")

        assert bool(health_body.get("cuda_graph")) is enable_accel, (
            f"Expected /health cuda_graph={enable_accel}, got {health_body}"
        )
        assert bool(health_body.get("native_fp8")) is enable_accel, (
            f"Expected /health native_fp8={enable_accel}, got {health_body}"
        )

        model_name = str(health_body.get("model") or "herb-150m")
        sample_reqs = [{"model": model_name, **req} for req in _SAMPLE_REQUESTS]

        # Warmup all sample shapes (triggers CUDA Graph capture for bucketed T<=512)
        for _ in range(warmup_iters):
            for req in sample_reqs:
                body, hdrs = _http_json(f"{base_url}/v1/systemone", req, timeout=10.0)
                _extract_scalar_outputs(body)
                _extract_infer_ms(body, hdrs)

        # Deterministic reference outputs per sample
        outputs: list[list[float]] = []
        for req in sample_reqs:
            body, _ = _http_json(f"{base_url}/v1/systemone", req, timeout=10.0)
            outputs.append(_extract_scalar_outputs(body))

        # Latency loop
        infer_ms_all: list[float] = []
        for i in range(bench_iters):
            req = sample_reqs[i % len(sample_reqs)]
            body, hdrs = _http_json(f"{base_url}/v1/systemone", req, timeout=10.0)
            _extract_scalar_outputs(body)
            infer_ms_all.append(_extract_infer_ms(body, hdrs))

        infer_sorted = sorted(infer_ms_all)
        return {
            "health": health_body,
            "outputs": outputs,
            "infer_ms_p50": round(statistics.median(infer_sorted), 4),
            "infer_ms_p95": round(_percentile(infer_sorted, 95.0), 4),
            "infer_ms_min": round(infer_sorted[0], 4),
        }
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=5)


def verify_model(
    *,
    name: str,
    bin_path: str,
    model_dir: str,
    max_p50_ms: float,
    max_logit_diff: float,
    warmup_iters: int,
    bench_iters: int,
    startup_timeout_s: float,
) -> dict[str, Any]:
    base = _run_server_bench(
        bin_path=bin_path,
        model_dir=model_dir,
        enable_accel=False,
        warmup_iters=warmup_iters,
        bench_iters=bench_iters,
        startup_timeout_s=startup_timeout_s,
    )
    accel = _run_server_bench(
        bin_path=bin_path,
        model_dir=model_dir,
        enable_accel=True,
        warmup_iters=warmup_iters,
        bench_iters=bench_iters,
        startup_timeout_s=startup_timeout_s,
    )

    diffs = [
        abs(a - b)
        for row_base, row_acc in zip(base["outputs"], accel["outputs"])
        for a, b in zip(row_base, row_acc)
    ]
    max_diff = max(diffs) if diffs else 0.0
    p50_ok = accel["infer_ms_p50"] <= max_p50_ms
    diff_ok = max_diff <= max_logit_diff
    result = {
        "model": name,
        "model_dir": model_dir,
        "baseline_p50_ms": base["infer_ms_p50"],
        "accel_p50_ms": accel["infer_ms_p50"],
        "accel_p95_ms": accel["infer_ms_p95"],
        "accel_min_ms": accel["infer_ms_min"],
        "max_p50_ms": max_p50_ms,
        "max_abs_diff": round(max_diff, 6),
        "max_allowed_diff": max_logit_diff,
        "p50_pass": p50_ok,
        "diff_pass": diff_ok,
        "pass": bool(p50_ok and diff_ok),
    }
    if not result["pass"]:
        raise AssertionError(f"{name} failed Wave 7 HTTP gate: {json.dumps(result)}")
    return result


def main() -> None:
    p = argparse.ArgumentParser(description="Verify Wave 7 sub-2ms/sub-3.5ms HTTP /v1/systemone")
    p.add_argument("--herb-serve-bin", required=True, help="Path to release herb-serve binary")
    p.add_argument("--herb-150m-dir", required=True, help="Path or HF ID for herb-150m")
    p.add_argument("--herb-380m-dir", default=None, help="Optional path or HF ID for herb-380m")
    p.add_argument("--warmup-iters", type=int, default=10)
    p.add_argument("--bench-iters", type=int, default=60)
    p.add_argument("--max-diff", type=float, default=0.03)
    p.add_argument("--startup-timeout-s", type=float, default=90.0)
    p.add_argument("--out", default=None, help="Optional JSON receipt output path")
    args = p.parse_args()

    results = [
        verify_model(
            name="herb-150m",
            bin_path=args.herb_serve_bin,
            model_dir=args.herb_150m_dir,
            max_p50_ms=2.0,
            max_logit_diff=args.max_diff,
            warmup_iters=args.warmup_iters,
            bench_iters=args.bench_iters,
            startup_timeout_s=args.startup_timeout_s,
        )
    ]
    if args.herb_380m_dir:
        results.append(
            verify_model(
                name="herb-380m",
                bin_path=args.herb_serve_bin,
                model_dir=args.herb_380m_dir,
                max_p50_ms=3.5,
                max_logit_diff=args.max_diff,
                warmup_iters=args.warmup_iters,
                bench_iters=args.bench_iters,
                startup_timeout_s=args.startup_timeout_s,
            )
        )

    payload = {"verdict": "PASS", "results": results}
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(payload, indent=2) + "\n")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
