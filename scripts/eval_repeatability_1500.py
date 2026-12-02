#!/usr/bin/env python3
"""1,500-Pair Exact Repeatability Test on Live `POST /v1/systemone` (Jev 23/1,500 Study).

Sends `n_pairs` (default 1,500) diverse `(state, question)` cases across `noul`,
`choice`, and `score` twice identically (`orders=1`, `calibrate=true`, `store=false`)
to a live `/v1/systemone` endpoint for one or more models (e.g. `herb-150m`, `herb-380m`)
and measures exact decision flip rate, max/mean probability drift, and per-primitive
determinism.
"""

from __future__ import annotations

import argparse
import http.client
import json
import random
import ssl
import threading
import time
import urllib.parse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Mapping, Sequence


DEFAULT_ENDPOINT = "https://herb.ericlewis.ai/v1/systemone"
DEFAULT_MODELS = ("herb-150m", "herb-380m")


def generate_repeatability_cases(n_pairs: int = 1500, *, seed: int = 20261202) -> list[dict[str, Any]]:
    """Generate `n_pairs` deterministic diverse cases across `noul`, `choice`, `score`."""
    rng = random.Random(seed)
    services = ["auth-gw", "billing-api", "ingest-worker", "search-idx", "cache-proxy", "edge-waf"]
    regions = ["us-east-1", "us-west-2", "eu-central-1", "ap-northeast-1"]
    statuses = ["HTTP 200 OK", "HTTP 429 Too Many Requests", "HTTP 503 Service Unavailable", "Timeout after 3000ms"]
    priorities = ["p0", "p1", "p2", "p3"]

    cases: list[dict[str, Any]] = []
    for i in range(n_pairs):
        svc = services[i % len(services)]
        reg = regions[(i * 3) % len(regions)]
        st = statuses[(i * 7) % len(statuses)]
        lat = rng.randint(12, 4800)
        err_rate = round(rng.uniform(0.0, 18.5), 2)
        state = (
            f"Ticket #{10000 + i}: service={svc} region={reg} status=\"{st}\" "
            f"p99_latency_ms={lat} error_rate_pct={err_rate} owner_team=platform-{(i % 5) + 1}."
        )
        kind_idx = i % 3
        if kind_idx == 0:
            q_text = (
                "Is this incident currently customer-impacting and above SLO?"
                if i % 2 == 0
                else "Does this telemetry indicate healthy nominal operation?"
            )
            q_spec: dict[str, Any] = {"type": "noul", "instructions": q_text}
            kind = "noul"
        elif kind_idx == 1:
            q_spec = {
                "type": "choice",
                "instructions": "Select the primary escalation queue for this ticket.",
                "criteria": {
                    "infra": "Infrastructure and networking team",
                    "billing": "Payments and invoicing team",
                    "security": "Security and abuse response",
                    "other": "Other or uncategorized queue",
                },
            }
            kind = "choice"
        else:
            q_spec = {
                "type": "score",
                "instructions": "Rate the operational urgency of this event.",
                "criteria": [
                    "0: Informational",
                    "1: Low urgency",
                    "2: Moderate urgency",
                    "3: High urgency",
                    "4: Critical outage",
                ],
            }
            kind = "score"

        cases.append(
            {
                "case_id": f"rep_{i:04d}",
                "kind": kind,
                "state": state,
                "question": q_spec,
                "priority_hint": priorities[i % len(priorities)],
            }
        )
    return cases


def extract_decision_and_probs(ans: Mapping[str, Any], kind: str) -> tuple[str, list[float]]:
    """Extract canonical discrete decision label and probability vector from `/v1/systemone`."""
    if kind == "noul":
        p_true = float(ans["noul"])
        label = "true" if p_true >= 0.5 else "false"
        return label, [1.0 - p_true, p_true]

    if "probabilities" in ans and isinstance(ans["probabilities"], Mapping):
        pmap = ans["probabilities"]
        keys = sorted(pmap.keys())
        probs = [float(pmap[k]) for k in keys]
        if kind == "choice" and "choice" in ans:
            label = str(ans["choice"])
        else:
            best_i = max(range(len(probs)), key=lambda idx: probs[idx])
            label = str(keys[best_i])
        return label, probs

    if kind == "score" and "score" in ans:
        val = float(ans["score"])
        return f"{round(val, 4)}", [val]

    raise KeyError(f"Unsupported answer shape for kind={kind}: {ans}")


class _KeepAliveClient:
    """Thread-local HTTP/HTTPS keep-alive client for `/v1/systemone`."""

    def __init__(self, endpoint: str, *, timeout_sec: float = 30.0) -> None:
        parsed = urllib.parse.urlparse(endpoint)
        if parsed.scheme not in ("http", "https") or not parsed.netloc:
            raise ValueError(f"Invalid endpoint URL: {endpoint!r}")
        self.scheme = parsed.scheme
        self.host = parsed.hostname or "127.0.0.1"
        self.port = parsed.port or (443 if self.scheme == "https" else 80)
        self.path = parsed.path or "/v1/systemone"
        if parsed.query:
            self.path = f"{self.path}?{parsed.query}"
        self.timeout_sec = float(timeout_sec)
        self._local = threading.local()
        self._ssl_ctx = ssl.create_default_context() if self.scheme == "https" else None

    def _conn(self) -> http.client.HTTPConnection:
        c = getattr(self._local, "conn", None)
        if c is None:
            if self.scheme == "https":
                c = http.client.HTTPSConnection(
                    self.host, self.port, timeout=self.timeout_sec, context=self._ssl_ctx
                )
            else:
                c = http.client.HTTPConnection(self.host, self.port, timeout=self.timeout_sec)
            self._local.conn = c
        return c

    def post_systemone(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        headers = {"Content-Type": "application/json", "Connection": "keep-alive"}
        last_exc: Exception | None = None
        for attempt in range(3):
            conn = self._conn()
            try:
                conn.request("POST", self.path, body=body, headers=headers)
                resp = conn.getresponse()
                raw = resp.read()
                if resp.status >= 400:
                    raise RuntimeError(f"HTTP {resp.status}: {raw.decode('utf-8', 'replace')[:300]}")
                return json.loads(raw.decode("utf-8"))
            except (http.client.HTTPException, OSError, BrokenPipeError, TimeoutError) as exc:
                last_exc = exc
                try:
                    conn.close()
                except Exception:
                    pass
                self._local.conn = None
                if attempt == 2:
                    raise
                time.sleep(0.1 * (attempt + 1))
        raise RuntimeError(f"Request failed: {last_exc}")


def run_model_repeatability(
    endpoint: str,
    model_name: str,
    cases: Sequence[Mapping[str, Any]],
    *,
    workers: int = 16,
    orders: int = 1,
    calibrate: bool = True,
) -> dict[str, Any]:
    """Run paired identical requests for every case in `cases` and summarize drift."""
    client = _KeepAliveClient(endpoint)
    t0 = time.perf_counter()

    def _eval_pair(case: Mapping[str, Any]) -> dict[str, Any]:
        payload = {
            "model": model_name,
            "state": case["state"],
            "questions": {"q": case["question"]},
            "store": False,
        }
        if int(orders) != 1:
            payload["orders"] = int(orders)
        if not bool(calibrate):
            payload["calibrate"] = False
        r1 = client.post_systemone(payload)
        r2 = client.post_systemone(payload)
        kind = str(case["kind"])
        d1, p1 = extract_decision_and_probs(r1["answers"]["q"], kind)
        d2, p2 = extract_decision_and_probs(r2["answers"]["q"], kind)
        max_diff = max(abs(a - b) for a, b in zip(p1, p2)) if p1 and p2 else 0.0
        return {
            "case_id": case["case_id"],
            "kind": kind,
            "flipped": d1 != d2,
            "d1": d1,
            "d2": d2,
            "max_abs_prob_diff": max_diff,
        }

    with ThreadPoolExecutor(max_workers=max(1, int(workers))) as pool:
        rows = list(pool.map(_eval_pair, cases))

    elapsed_sec = round(time.perf_counter() - t0, 2)
    n = len(rows)
    flips = [r for r in rows if r["flipped"]]
    diffs = [r["max_abs_prob_diff"] for r in rows]
    nonzero_diffs = [d for d in diffs if d > 0.0]

    by_kind: dict[str, Any] = {}
    for kind in ("noul", "choice", "score"):
        sub = [r for r in rows if r["kind"] == kind]
        if not sub:
            continue
        k_flips = sum(1 for r in sub if r["flipped"])
        k_diffs = [r["max_abs_prob_diff"] for r in sub]
        by_kind[kind] = {
            "n_pairs": len(sub),
            "flips": k_flips,
            "flip_rate": round(k_flips / len(sub), 6),
            "max_abs_prob_diff": round(max(k_diffs), 8),
            "mean_abs_prob_diff": round(sum(k_diffs) / len(k_diffs), 8),
        }

    return {
        "model": model_name,
        "endpoint": endpoint,
        "orders": int(orders),
        "calibrate": bool(calibrate),
        "n_pairs": n,
        "total_requests": n * 2,
        "elapsed_sec": elapsed_sec,
        "flips": len(flips),
        "flip_rate": round(len(flips) / n, 6) if n else 0.0,
        "nonzero_prob_drift_pairs": len(nonzero_diffs),
        "max_abs_prob_diff": round(max(diffs), 8) if diffs else 0.0,
        "mean_abs_prob_diff": round(sum(diffs) / n, 8) if n else 0.0,
        "by_kind": by_kind,
        "sample_flips": flips[:10],
    }


def render_markdown_summary(results: Sequence[Mapping[str, Any]]) -> str:
    """Render concise Markdown repeatability scorecard."""
    lines = [
        "# Live 1,500-Pair Exact Repeatability Audit (`/v1/systemone`)",
        "",
        "| Model | Pairs | Orders | Flips | Flip Rate | Nonzero Prob Drift Pairs | Max Prob Diff | Mean Prob Diff | Elapsed |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in results:
        lines.append(
            f"| `{r['model']}` | {r['n_pairs']} | {r['orders']} | {r['flips']} | "
            f"{r['flip_rate'] * 100:.2f}% | {r['nonzero_prob_drift_pairs']} | "
            f"{r['max_abs_prob_diff']:.6g} | {r['mean_abs_prob_diff']:.6g} | {r['elapsed_sec']}s |"
        )
    lines.append("")
    return "\n".join(lines)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="1,500-pair exact repeatability test on live /v1/systemone.")
    ap.add_argument("--endpoint", default=DEFAULT_ENDPOINT)
    ap.add_argument("--models", default=",".join(DEFAULT_MODELS))
    ap.add_argument("--n-pairs", type=int, default=1500)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--orders", type=int, default=1)
    ap.add_argument("--seed", type=int, default=20261202)
    ap.add_argument("--output-json", type=Path)
    ap.add_argument("--output-md", type=Path)
    return ap.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    cases = generate_repeatability_cases(args.n_pairs, seed=args.seed)
    models = [m.strip() for m in args.models.split(",") if m.strip()]
    results = [
        run_model_repeatability(args.endpoint, m, cases, workers=args.workers, orders=args.orders)
        for m in models
    ]
    md = render_markdown_summary(results)
    payload = {"endpoint": args.endpoint, "n_pairs": args.n_pairs, "seed": args.seed, "results": results}

    if args.output_json:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    if args.output_md:
        args.output_md.parent.mkdir(parents=True, exist_ok=True)
        args.output_md.write_text(md, encoding="utf-8")

    print(md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
