#!/usr/bin/env python3
"""One-Pass (`o1`) Efficiency Frontier & CPU/Client E2E Latency Harness (`HER-33`).

Reuses `benchmark_systemone_latency.py` helpers (`parse_server_timing`, `percentile`, `post_systemone`)
to measure and report:
  1. Honest one-pass (`o1`) vs. `o4` product frontier from sealed workflow replay receipts:
     - `coverage` (accepted share)
     - `accepted_accuracy`
     - `cost_per_accepted_decision_usd` / `cost_per_1m_accepted_usd`
     - `cost_per_correct_accepted_decision_usd` / `cost_per_1m_correct_accepted_usd`
     Reporting all three together prevents gaming via excess abstention.
  2. Client end-to-end latency breakdown (cold-connection vs. warm HTTP keep-alive `p50`/`p95`,
     server `total`, GPU/CPU `infer`, and transport/host overhead) for both GPU endpoints and
     self-hosted `Dockerfile.cpu` (`--profile cpu` at `http://127.0.0.1:8003`).
"""

from __future__ import annotations

import argparse
import http.client
import json
import os
import sys
import time
import urllib.parse
from pathlib import Path
from typing import Any, Mapping, Sequence

EXAMPLES_DIR = Path(__file__).resolve().parent
if str(EXAMPLES_DIR) not in sys.path:
    sys.path.insert(0, str(EXAMPLES_DIR))

from benchmark_systemone_latency import (  # noqa: E402
    DEFAULT_BASE_URL,
    parse_server_timing,
    percentile,
    post_systemone,
)

DEFAULT_GPU_HOURLY_USD = 0.68


def compute_decision_frontier_metrics(
    outcomes: Sequence[Mapping[str, Any]],
    *,
    total_cost_usd: float | None = None,
) -> dict[str, Any]:
    """Compute coverage, accepted accuracy, cost/accepted, and cost/correct-accepted together.

    Each outcome mapping expects:
      - `accepted`: bool (False if escalated/abstained)
      - `correct`: bool (whether the automated/accepted action matched gold)
      - optional `cost_usd`: float (used if `total_cost_usd` is omitted)
    """
    n_total = len(outcomes)
    if n_total == 0:
        raise ValueError("Cannot compute frontier metrics on empty outcomes sequence.")

    accepted = [o for o in outcomes if bool(o.get("accepted"))]
    n_accepted = len(accepted)
    n_correct_accepted = sum(1 for o in accepted if bool(o.get("correct")))
    cost_sum = float(total_cost_usd) if total_cost_usd is not None else sum(float(o.get("cost_usd", 0.0)) for o in outcomes)

    coverage = n_accepted / n_total
    accepted_acc = (n_correct_accepted / n_accepted) if n_accepted > 0 else 0.0
    cost_per_accepted = (cost_sum / n_accepted) if n_accepted > 0 else None
    cost_per_correct_accepted = (cost_sum / n_correct_accepted) if n_correct_accepted > 0 else None

    return {
        "total_decisions": n_total,
        "accepted_decisions": n_accepted,
        "correct_accepted_decisions": n_correct_accepted,
        "coverage": round(coverage, 4),
        "accepted_accuracy": round(accepted_acc, 4),
        "overall_correct_accepted_rate": round(n_correct_accepted / n_total, 4),
        "total_cost_usd": round(cost_sum, 8),
        "cost_per_accepted_decision_usd": round(cost_per_accepted, 10) if cost_per_accepted is not None else None,
        "cost_per_correct_accepted_decision_usd": (
            round(cost_per_correct_accepted, 10) if cost_per_correct_accepted is not None else None
        ),
        "cost_per_1m_accepted_usd": round(cost_per_accepted * 1_000_000.0, 2) if cost_per_accepted is not None else None,
        "cost_per_1m_correct_accepted_usd": (
            round(cost_per_correct_accepted * 1_000_000.0, 2) if cost_per_correct_accepted is not None else None
        ),
    }


def summarize_workflow_replay_receipt(receipt_path: str | Path) -> dict[str, Any]:
    """Summarize canonical o1/o4 workflow_replay_v1 JSON receipt with anti-gaming cost/coverage slices."""
    path = Path(receipt_path)
    data = json.loads(path.read_text(encoding="utf-8"))
    overall = data["overall"]
    lat_cost = data["latency_cost"]
    base_usd_per_1m = float(lat_cost["est_usd_per_1m_decisions"])

    # Compute full-coverage (100% accepted) + matched escalation slices cleanly
    action_acc = float(overall["action_accuracy"])
    slices: dict[str, dict[str, Any]] = {
        "cov_100pct": {
            "coverage": 1.0,
            "accepted_accuracy": round(action_acc, 4),
            "correct_accepted_share": round(action_acc, 4),
            "cost_per_1m_accepted_usd": round(base_usd_per_1m, 2),
            "cost_per_1m_correct_accepted_usd": round(base_usd_per_1m / action_acc, 2) if action_acc > 0 else None,
        }
    }
    for key, esc in sorted((overall.get("matched_escalation") or {}).items()):
        cov = max(0.0, 1.0 - float(esc["actual_escalation_rate"]))
        acc = max(0.0, 1.0 - float(esc["residual_action_error_rate"]))
        correct_share = cov * acc
        slices[key] = {
            "coverage": round(cov, 4),
            "accepted_accuracy": round(acc, 4),
            "correct_accepted_share": round(correct_share, 4),
            "cost_per_1m_accepted_usd": round(base_usd_per_1m / cov, 2) if cov > 0 else None,
            "cost_per_1m_correct_accepted_usd": round(base_usd_per_1m / correct_share, 2) if correct_share > 0 else None,
        }

    return {
        "label": str(data.get("label") or path.stem),
        "source_file": str(path),
        "total_scenarios": int(data["total_scenarios"]),
        "total_decisions": int(data["total_decisions"]),
        "action_accuracy": round(action_acc, 4),
        "decisive_accuracy": round(float(overall["decisive_accuracy"]), 4),
        "aurc": round(float(overall["aurc"]), 4),
        "calibration": (data.get("probability_calibration") or {}).get("overall", {}),
        "p50_episode_ms": round(float(lat_cost["p50_episode_ms"]), 2),
        "p95_episode_ms": round(float(lat_cost["p95_episode_ms"]), 2),
        "decisions_per_sec": round(float(lat_cost["decisions_per_sec"]), 2),
        "est_usd_per_1m_decisions": round(base_usd_per_1m, 2),
        "slices": slices,
    }


def build_workflow_probe_payload(
    model: str = "herb-150m",
    *,
    choice_rotation: int = 0,
) -> dict[str, Any]:
    """Canonical 3-question repair/invoice typed workflow payload matching OpenAPI 3.1 (`orders=1`)."""
    base_criteria = [
        ("customer_unit", "Passing test refers to the customer's own original device."),
        ("loaner", "Passing test refers to the temporary loaner device."),
        ("other", "Passing test refers to a third device."),
        ("unresolved", "Visible evidence omits or leaves the tested device ambiguous."),
    ]
    shift = choice_rotation % len(base_criteria)
    rotated = base_criteria[shift:] + base_criteria[:shift]
    return {
        "model": model,
        "state": {
            "ticket_id": "RMA-20418-FRONTIER",
            "customer_serial": "SN-CU-9901",
            "loaner_serial": "SN-LN-4410",
            "warranty_active": True,
            "technician_notes": "Your original passed verification bench test. We still need to test the loaner.",
        },
        "questions": {
            "tested_device_ref": {
                "type": "choice",
                "instructions": "Which device does the technician's passing verification test refer to?",
                "criteria": {k: v for k, v in rotated},
            },
            "customer_unit_verified": {
                "type": "noul",
                "instructions": "Does the visible evidence establish that the customer's own unit passed verification?",
            },
            "operational_impact": {
                "type": "score",
                "instructions": "Rate operational disruption severity.",
                "criteria": [
                    "Minor cosmetic issue",
                    "Degraded with workaround",
                    "Blocked primary workflow",
                    "Full outage",
                ],
            },
        },
    }


class KeepAliveSystemOneClient:
    """Persistent HTTP/HTTPS keep-alive client measuring warm client E2E vs. server Server-Timing."""

    def __init__(self, base_url: str, *, api_key: str = "", timeout: float = 30.0) -> None:
        parsed = urllib.parse.urlparse(base_url.rstrip("/"))
        if parsed.scheme not in ("http", "https") or not parsed.netloc:
            raise ValueError(f"Unsupported base_url: {base_url!r}")
        self._scheme = parsed.scheme
        self._host = parsed.hostname or "127.0.0.1"
        self._port = parsed.port or (443 if parsed.scheme == "https" else 80)
        self._prefix = parsed.path.rstrip("/")
        self._api_key = api_key
        self._timeout = float(timeout)
        self._conn: http.client.HTTPConnection | None = None

    def _ensure_conn(self) -> http.client.HTTPConnection:
        if self._conn is None:
            if self._scheme == "https":
                self._conn = http.client.HTTPSConnection(self._host, self._port, timeout=self._timeout)
            else:
                self._conn = http.client.HTTPConnection(self._host, self._port, timeout=self._timeout)
        return self._conn

    def post(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        headers = {
            "Content-Type": "application/json",
            "Accept": "application/json",
            "Cache-Control": "no-store",
            "Connection": "keep-alive",
            "X-Herb-Model": str(payload["model"]),
        }
        if self._api_key:
            headers["Authorization"] = f"Bearer {self._api_key}"
        body_bytes = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        path = f"{self._prefix}/v1/systemone"

        conn = self._ensure_conn()
        t0 = time.perf_counter()
        conn.request("POST", path, body=body_bytes, headers=headers)
        resp = conn.getresponse()
        raw = resp.read().decode("utf-8")
        e2e_ms = (time.perf_counter() - t0) * 1000.0
        if resp.status < 200 or resp.status >= 300:
            raise RuntimeError(f"KeepAlive HTTP {resp.status}: {raw[:200]}")

        parsed = json.loads(raw)
        usage = parsed.get("usage") or {}
        if "output_tokens" in usage:
            raise AssertionError(f"Wire contract violation: unexpected output_tokens in usage: {usage}")
        timing = parse_server_timing(resp.getheader("Server-Timing"))
        return {
            "body": parsed,
            "server_timing_ms": timing,
            "e2e_ms": e2e_ms,
            "upstream": resp.getheader("X-Herb-Upstream"),
        }

    def close(self) -> None:
        if self._conn is not None:
            self._conn.close()
            self._conn = None


def run_client_latency_frontier(
    *,
    base_url: str = DEFAULT_BASE_URL,
    model: str = "herb-150m",
    orders: int = 1,
    runs: int = 10,
    warmup: int = 1,
    api_key: str = "",
    device_label: str = "aws-l4",
    hourly_cost_usd: float = DEFAULT_GPU_HOURLY_USD,
) -> dict[str, Any]:
    """Benchmark cold first-episode vs. warm keep-alive vs. fresh-TCP client E2E + server overhead.

    Public `/v1/systemone` runs strict single-pass (`o1`), so `orders > 1` executes `orders` distinct
    rotated choice permutations sequentially to measure true client-side multi-order runtime/token tax.
    """
    n_orders = max(1, int(orders))
    payloads = [build_workflow_probe_payload(model=model, choice_rotation=r) for r in range(n_orders)]
    n_questions = len(payloads[0]["questions"])

    def _run_fresh_episode() -> tuple[float, float, float, int]:
        ep_e2e = 0.0
        ep_srv = 0.0
        ep_inf = 0.0
        ep_tok = 0
        for pl in payloads:
            rec = post_systemone(base_url, pl, api_key=api_key)
            st = rec["server_timing_ms"]
            s_tot = float(st.get("total", rec["e2e_ms"]))
            s_inf = float(st.get("infer", s_tot))
            ep_e2e += float(rec["e2e_ms"])
            ep_srv += s_tot
            ep_inf += s_inf
            ep_tok += int(rec["body"]["usage"]["input_tokens"])
        return ep_e2e, ep_srv, ep_inf, ep_tok

    # 1. Cold first episode (fresh TCP + TLS handshake per request)
    cold_e2e, cold_server_total, cold_infer, input_tokens = _run_fresh_episode()

    # 2. Warm HTTP keep-alive loop
    client = KeepAliveSystemOneClient(base_url, api_key=api_key)
    warm_e2e: list[float] = []
    warm_server_total: list[float] = []
    warm_infer: list[float] = []
    warm_overhead: list[float] = []
    try:
        for _ in range(max(0, warmup)):
            for pl in payloads:
                client.post(pl)
        for _ in range(max(1, runs)):
            ep_e2e = 0.0
            ep_srv = 0.0
            ep_inf = 0.0
            ep_tok = 0
            for pl in payloads:
                rec = client.post(pl)
                st = rec["server_timing_ms"]
                s_tot = float(st.get("total", rec["e2e_ms"]))
                s_inf = float(st.get("infer", s_tot))
                ep_e2e += float(rec["e2e_ms"])
                ep_srv += s_tot
                ep_inf += s_inf
                ep_tok += int(rec["body"]["usage"]["input_tokens"])
            warm_e2e.append(ep_e2e)
            warm_server_total.append(ep_srv)
            warm_infer.append(ep_inf)
            warm_overhead.append(max(0.0, ep_e2e - ep_srv))
            input_tokens = ep_tok
    finally:
        client.close()

    # 3. Fresh-TCP-per-call loop (to explicitly expose TLS/TCP setup overhead vs keep-alive)
    fresh_runs = min(3, max(1, runs))
    fresh_e2e = [_run_fresh_episode()[0] for _ in range(fresh_runs)]

    warm_e2e_p50 = percentile(warm_e2e, 50)
    warm_infer_p50 = percentile(warm_infer, 50)
    server_rps = 1000.0 / max(warm_infer_p50, 1e-6)
    client_rps = 1000.0 / max(warm_e2e_p50, 1e-6)
    cost_per_1m_req_server = (hourly_cost_usd / (server_rps * 3600.0)) * 1_000_000.0
    cost_per_1m_dec_server = cost_per_1m_req_server / max(1, n_questions)

    return {
        "device_label": device_label,
        "base_url": base_url,
        "model": model,
        "orders": n_orders,
        "questions_per_request": n_questions,
        "input_tokens": input_tokens,
        "generated_tokens": 0,
        "runs_warm": len(warm_e2e),
        "cold_first_e2e_ms": round(cold_e2e, 2),
        "cold_first_server_total_ms": round(cold_server_total, 2),
        "cold_first_infer_ms": round(cold_infer, 2),
        "warm_e2e_p50_ms": round(warm_e2e_p50, 2),
        "warm_e2e_p95_ms": round(percentile(warm_e2e, 95), 2),
        "fresh_tcp_e2e_p50_ms": round(percentile(fresh_e2e, 50), 2),
        "server_total_p50_ms": round(percentile(warm_server_total, 50), 2),
        "infer_p50_ms": round(warm_infer_p50, 2),
        "infer_p95_ms": round(percentile(warm_infer, 95), 2),
        "transport_overhead_p50_ms": round(percentile(warm_overhead, 50), 2),
        "server_req_per_sec": round(server_rps, 2),
        "server_dec_per_sec": round(server_rps * n_questions, 2),
        "warm_client_req_per_sec": round(client_rps, 2),
        "est_usd_per_1m_req_at_hourly_ref": round(cost_per_1m_req_server, 2),
        "est_usd_per_1m_dec_at_hourly_ref": round(cost_per_1m_dec_server, 2),
        "hourly_cost_usd_ref": hourly_cost_usd,
        "methodology_notes": {
            "cold_first_e2e_ms": "connection_setup_fresh_tcp_tls_not_autoscale_cold_start_or_realized_cost",
            "server_throughput_and_est_usd": "modeled_reciprocal_median_infer_p50_idealized_ceiling_not_realized_cost",
        },
    }


def format_frontier_markdown(
    live_rows: Sequence[Mapping[str, Any]],
    replay_rows: Sequence[Mapping[str, Any]],
) -> str:
    lines: list[str] = []
    if live_rows:
        lines.extend(
            [
                "### Client E2E Latency & Host/Transport Overhead (`o1` Canonical vs. `o4`)",
                "",
                "> **Measurement Note:** `Conn Setup E2E` measures fresh TCP+TLS connection setup (not container autoscale/cold start or realized infra cost); `Modeled Peak dec/s` uses `1000 / infer_p50_ms * questions` as a modeled throughput assumption.",
                "",
                "| Model & Orders | Device | Conn Setup E2E (Cold TCP/TLS) | Warm Keep-Alive E2E `p50/p95` | Fresh-TCP E2E `p50` | Server `total` `p50` | `infer` `p50/p95` | Transport Overhead `p50` | Modeled Peak `dec/s` |",
                "| :--- | :--- | ---: | :---: | ---: | ---: | :---: | ---: | ---: |",
            ]
        )
        for r in live_rows:
            lines.append(
                f"| `{r['model']}` (`o{r['orders']}`, `3Q`) | `{r['device_label']}` | "
                f"`{r['cold_first_e2e_ms']:.1f} ms` | `{r['warm_e2e_p50_ms']:.2f} / {r['warm_e2e_p95_ms']:.2f} ms` | "
                f"`{r['fresh_tcp_e2e_p50_ms']:.1f} ms` | `{r['server_total_p50_ms']:.2f} ms` | "
                f"**`{r['infer_p50_ms']:.2f} / {r['infer_p95_ms']:.2f} ms`** | "
                f"`{r['transport_overhead_p50_ms']:.2f} ms` | `{r['server_dec_per_sec']:.1f}` |"
            )
        lines.append("")

    if replay_rows:
        lines.extend(
            [
                "### Sealed Workflow Replay Frontier (`o1` Canonical vs. `o4`) — Coverage + Cost/Accepted + Cost/Correct-Accepted",
                "",
                "| Run (`n=128` Scenarios / `384` Dec) | Action Acc | `AURC` | `p50/p95` Episode | Esc Slice | Coverage | Accepted Acc | `$/1M` Accepted | `$/1M` Correct Accepted |",
                "| :--- | ---: | ---: | :---: | :--- | ---: | ---: | ---: | ---: |",
            ]
        )
        for rep in replay_rows:
            for slice_name in ("cov_100pct", "esc_20pct"):
                if slice_name not in rep["slices"]:
                    continue
                sl = rep["slices"][slice_name]
                c_acc = f"${sl['cost_per_1m_accepted_usd']:.2f}" if sl["cost_per_1m_accepted_usd"] is not None else "—"
                c_corr = (
                    f"**${sl['cost_per_1m_correct_accepted_usd']:.2f}**"
                    if sl["cost_per_1m_correct_accepted_usd"] is not None
                    else "—"
                )
                lines.append(
                    f"| `{rep['label']}` | `{rep['action_accuracy']:.2%}` | `{rep['aurc']:.4f}` | "
                    f"`{rep['p50_episode_ms']:.1f} / {rep['p95_episode_ms']:.1f} ms` | `{slice_name}` | "
                    f"`{sl['coverage']:.1%}` | `{sl['accepted_accuracy']:.1%}` | {c_acc} | {c_corr} |"
                )
        lines.append("")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark one-pass efficiency frontier, client E2E, and cost/correct-accepted.")
    parser.add_argument("--base-url", default=os.environ.get("HERB_BASE_URL", DEFAULT_BASE_URL))
    parser.add_argument("--models", nargs="+", default=["herb-150m", "herb-380m"])
    parser.add_argument("--runs", type=int, default=8)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--compare-orders4", action="store_true", help="Also probe orders=4 to quantify runtime/cost tax.")
    parser.add_argument("--skip-live", action="store_true", help="Only summarize sealed workflow_replay_v1 files.")
    parser.add_argument("--device-label", default="aws-l4")
    parser.add_argument("--hourly-cost-usd", type=float, default=DEFAULT_GPU_HOURLY_USD)
    parser.add_argument(
        "--replay-files",
        nargs="*",
        default=[],
        help="Optional workflow_replay_v1 JSON files to summarize.",
    )
    parser.add_argument("--json", action="store_true", dest="as_json")
    args = parser.parse_args()

    api_key = os.environ.get("HERB_API_KEY", "")
    live_rows: list[dict[str, Any]] = []
    if not args.skip_live:
        for m in args.models:
            live_rows.append(
                run_client_latency_frontier(
                    base_url=args.base_url,
                    model=m,
                    orders=1,
                    runs=args.runs,
                    warmup=args.warmup,
                    api_key=api_key,
                    device_label=args.device_label,
                    hourly_cost_usd=args.hourly_cost_usd,
                )
            )
            if args.compare_orders4:
                live_rows.append(
                    run_client_latency_frontier(
                        base_url=args.base_url,
                        model=m,
                        orders=4,
                        runs=max(3, args.runs // 2),
                        warmup=args.warmup,
                        api_key=api_key,
                        device_label=args.device_label,
                        hourly_cost_usd=args.hourly_cost_usd,
                    )
                )

    replay_paths = list(args.replay_files)
    if not replay_paths:
        default_dir = Path.home() / "bucket" / "eval_harness" / "workflow_replay_v1"
        for fname in ("herb150m_v114_o1.json", "herb380m_v3_o1.json", "herb380m_v3_o4.json"):
            cand = default_dir / fname
            if cand.exists():
                replay_paths.append(str(cand))

    replay_rows = [summarize_workflow_replay_receipt(p) for p in replay_paths]
    payload = {"live_client_frontier": live_rows, "workflow_replay_frontier": replay_rows}
    if args.as_json:
        print(json.dumps(payload, indent=2))
    else:
        print(format_frontier_markdown(live_rows, replay_rows))


if __name__ == "__main__":
    main()
