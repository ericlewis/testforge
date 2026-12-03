#!/usr/bin/env python3
"""Enterprise ROI & TCO Calculator for Herb System One vs Frontier LLM APIs.

Zero-dependency standard-library CLI and library comparing:
  1. Frontier LLM-Only API spend and latency.
  2. Production Herb System-1 Fleet (``herb-150m-rs`` / ``herb-380m-rs`` /
     ``herb-omni-v3-rs`` on NVIDIA L4 at ``$0.80/hr`` = ``$576/mo`` per active
     endpoint, ``$1,728/mo`` for a full 3-endpoint fleet) acting as an inline
     ``3.75–5.54 ms`` router, guardrail, and extraction front-end.
  3. Optional internal projection column (strictly gated behind
     ``--include-internal-roadmap``) estimating future single-L4 consolidation.

External outputs default to ``include_internal_roadmap=False`` and omit all
internal roadmap codenames, ticket IDs, and unreleased engineering targets.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

HOURS_PER_MONTH = 720  # 30 days * 24 hr/day
SECONDS_PER_DAY = 86_400
DAYS_PER_MONTH = 30
MONTHS_PER_YEAR = 12

L4_HOURLY_USD = 0.80
L4_MONTHLY_USD = L4_HOURLY_USD * HOURS_PER_MONTH  # $576.00 / mo per replica
FULL_FLEET_ENDPOINTS = 3
FULL_FLEET_BASE_MONTHLY_USD = L4_MONTHLY_USD * FULL_FLEET_ENDPOINTS  # $1,728.00 / mo

DEFAULT_AVOIDANCE_RATE = 0.708
AVOIDANCE_SENSITIVITY_BAND: tuple[float, ...] = (0.0, 0.60, 0.708, 0.73)
PILOT_LINKING_CAVEAT = (
    "An illustrative TCO scenario links to a pilot receipt only once wrong actions "
    "and cost per correctly completed workflow are measured at comparable error/coverage."
)
MODEL_SCOPE_CAVEAT = (
    "GPU compute rent ($0.80/hr L4 = $576/mo single endpoint, $1,728/mo 3-endpoint fleet) "
    "+ residual frontier API tokens only; excludes matched correctness / wrong-action cost "
    "and non-GPU ops overhead."
)

HERB_NOMINAL_P50_MS = 3.75
HERB_SLO_CEILING_MS = 5.54
TARGET_UTILIZATION = 0.70
DEFAULT_PEAK_TO_AVG_RATIO = 3.0


@dataclass(frozen=True)
class FrontierModelPreset:
    """Published API token pricing (USD per 1M tokens) and reference p95 latency."""

    name: str
    provider: str
    input_per_1m_usd: float
    output_per_1m_usd: float
    p95_latency_ms: float


FRONTIER_PRESETS: dict[str, FrontierModelPreset] = {
    "claude-sonnet-4": FrontierModelPreset(
        name="claude-sonnet-4",
        provider="Anthropic",
        input_per_1m_usd=3.00,
        output_per_1m_usd=15.00,
        p95_latency_ms=1400.0,
    ),
    "claude-sonnet-4.5": FrontierModelPreset(
        name="claude-sonnet-4.5",
        provider="Anthropic",
        input_per_1m_usd=3.00,
        output_per_1m_usd=15.00,
        p95_latency_ms=1400.0,
    ),
    "gpt-4o": FrontierModelPreset(
        name="gpt-4o",
        provider="OpenAI",
        input_per_1m_usd=2.50,
        output_per_1m_usd=10.00,
        p95_latency_ms=1200.0,
    ),
    "gpt-4o-mini": FrontierModelPreset(
        name="gpt-4o-mini",
        provider="OpenAI",
        input_per_1m_usd=0.15,
        output_per_1m_usd=0.60,
        p95_latency_ms=750.0,
    ),
    "gpt-5": FrontierModelPreset(
        name="gpt-5",
        provider="OpenAI",
        input_per_1m_usd=1.25,
        output_per_1m_usd=10.00,
        p95_latency_ms=1500.0,
    ),
    "gpt-5-mini": FrontierModelPreset(
        name="gpt-5-mini",
        provider="OpenAI",
        input_per_1m_usd=0.25,
        output_per_1m_usd=2.00,
        p95_latency_ms=900.0,
    ),
    "gpt-5-nano": FrontierModelPreset(
        name="gpt-5-nano",
        provider="OpenAI",
        input_per_1m_usd=0.05,
        output_per_1m_usd=0.40,
        p95_latency_ms=650.0,
    ),
    "gemini-2.5-pro": FrontierModelPreset(
        name="gemini-2.5-pro",
        provider="Google",
        input_per_1m_usd=1.25,
        output_per_1m_usd=10.00,
        p95_latency_ms=1500.0,
    ),
    "gemini-2.5-flash": FrontierModelPreset(
        name="gemini-2.5-flash",
        provider="Google",
        input_per_1m_usd=0.30,
        output_per_1m_usd=2.50,
        p95_latency_ms=800.0,
    ),
}

FLEET_PROFILES: dict[str, dict[str, Any]] = {
    "single-endpoint": {
        "label": "Single Active Endpoint (herb-150m-rs or herb-380m-rs)",
        "endpoints": 1,
        "models": ["herb-150m-rs"],
    },
    "full-3-endpoint": {
        "label": "Full 3-Endpoint Production Fleet (150M + 380M + Omni v3)",
        "endpoints": FULL_FLEET_ENDPOINTS,
        "models": ["herb-150m-rs", "herb-380m-rs", "herb-omni-v3-rs"],
    },
}


def _resolve_frontier_pricing(
    frontier_model: str,
    *,
    frontier_input_per_m: float | None = None,
    frontier_output_per_m: float | None = None,
    frontier_p95_ms: float | None = None,
) -> tuple[str, str, float, float, float]:
    """Resolve frontier token pricing and p95 latency with optional overrides."""
    if frontier_model == "custom":
        if frontier_input_per_m is None or frontier_output_per_m is None:
            raise ValueError(
                "--frontier-input-per-m and --frontier-output-per-m are required when --frontier-model=custom"
            )
        provider = "Custom"
        in_price = float(frontier_input_per_m)
        out_price = float(frontier_output_per_m)
        p95_ms = float(frontier_p95_ms) if frontier_p95_ms is not None else 1200.0
    elif frontier_model in FRONTIER_PRESETS:
        preset = FRONTIER_PRESETS[frontier_model]
        provider = preset.provider
        in_price = float(frontier_input_per_m) if frontier_input_per_m is not None else preset.input_per_1m_usd
        out_price = float(frontier_output_per_m) if frontier_output_per_m is not None else preset.output_per_1m_usd
        p95_ms = float(frontier_p95_ms) if frontier_p95_ms is not None else preset.p95_latency_ms
    else:
        available = ", ".join([*sorted(FRONTIER_PRESETS), "custom"])
        raise ValueError(f"Unknown frontier model {frontier_model!r}. Choose from: {available}")

    if not math.isfinite(in_price) or in_price < 0.0:
        raise ValueError(f"frontier_input_per_m must be finite and >= 0, got {in_price!r}")
    if not math.isfinite(out_price) or out_price < 0.0:
        raise ValueError(f"frontier_output_per_m must be finite and >= 0, got {out_price!r}")
    if not math.isfinite(p95_ms) or p95_ms <= 0.0:
        raise ValueError(f"frontier_p95_ms must be finite and > 0, got {p95_ms!r}")
    return frontier_model, provider, in_price, out_price, p95_ms


def _compute_break_even_daily_requests(
    gpu_monthly_usd: float,
    avoidance_rate: float,
    cost_per_request_usd: float,
) -> int | None:
    """Return minimum daily requests needed for avoided API spend to cover GPU rent."""
    monthly_savings_per_daily_req = DAYS_PER_MONTH * avoidance_rate * cost_per_request_usd
    if monthly_savings_per_daily_req <= 0.0:
        return None
    return int(math.ceil(gpu_monthly_usd / monthly_savings_per_daily_req))


def _evaluate_deployment_scenario(
    *,
    requests_per_day: float,
    frontier_only_monthly_usd: float,
    frontier_cost_per_req_usd: float,
    avoidance_rate: float,
    endpoints: int,
    replicas_per_endpoint: int,
    herb_slo_ms: float,
    frontier_p95_ms: float,
) -> dict[str, Any]:
    """Compute monthly/annual TCO, net savings, break-even, and latency for one fleet topology."""
    total_gpus = endpoints * replicas_per_endpoint
    gpu_monthly_usd = total_gpus * L4_MONTHLY_USD
    gpu_annual_usd = gpu_monthly_usd * MONTHS_PER_YEAR

    escalated_api_monthly_usd = (1.0 - avoidance_rate) * frontier_only_monthly_usd
    hybrid_monthly_usd = gpu_monthly_usd + escalated_api_monthly_usd
    hybrid_annual_usd = hybrid_monthly_usd * MONTHS_PER_YEAR

    frontier_annual_usd = frontier_only_monthly_usd * MONTHS_PER_YEAR
    gross_api_savings_monthly_usd = avoidance_rate * frontier_only_monthly_usd
    net_monthly_savings_usd = frontier_only_monthly_usd - hybrid_monthly_usd
    net_annual_savings_usd = frontier_annual_usd - hybrid_annual_usd
    net_savings_pct = (
        (net_monthly_savings_usd / frontier_only_monthly_usd) * 100.0
        if frontier_only_monthly_usd > 0.0
        else 0.0
    )

    monthly_requests = requests_per_day * DAYS_PER_MONTH
    effective_cost_per_1m_usd = (
        (hybrid_monthly_usd / monthly_requests) * 1_000_000.0 if monthly_requests > 0.0 else None
    )

    hot_path_p95_reduction_pct = ((frontier_p95_ms - herb_slo_ms) / frontier_p95_ms) * 100.0
    hot_path_speedup_x = frontier_p95_ms / herb_slo_ms
    blended_latency_ms = herb_slo_ms + (1.0 - avoidance_rate) * frontier_p95_ms
    blended_latency_reduction_pct = ((frontier_p95_ms - blended_latency_ms) / frontier_p95_ms) * 100.0
    # When avoidance >= 95%, even the global 95th percentile of requests never hits the frontier API.
    global_hybrid_p95_ms = herb_slo_ms if avoidance_rate >= 0.95 else frontier_p95_ms

    return {
        "active_endpoints": endpoints,
        "replicas_per_endpoint": replicas_per_endpoint,
        "total_l4_gpus": total_gpus,
        "gpu_hourly_usd": round(total_gpus * L4_HOURLY_USD, 2),
        "gpu_monthly_usd": round(gpu_monthly_usd, 2),
        "gpu_annual_usd": round(gpu_annual_usd, 2),
        "escalated_api_monthly_usd": round(escalated_api_monthly_usd, 2),
        "hybrid_monthly_usd": round(hybrid_monthly_usd, 2),
        "hybrid_annual_usd": round(hybrid_annual_usd, 2),
        "gross_api_savings_monthly_usd": round(gross_api_savings_monthly_usd, 2),
        "net_monthly_savings_usd": round(net_monthly_savings_usd, 2),
        "net_annual_savings_usd": round(net_annual_savings_usd, 2),
        "net_savings_pct": round(net_savings_pct, 2),
        "effective_cost_per_1m_requests_usd": (
            round(effective_cost_per_1m_usd, 2) if effective_cost_per_1m_usd is not None else None
        ),
        "break_even_daily_requests": _compute_break_even_daily_requests(
            gpu_monthly_usd, avoidance_rate, frontier_cost_per_req_usd
        ),
        "resolved_hot_path_share_pct": round(avoidance_rate * 100.0, 1),
        "resolved_hot_path_p95_ms": round(herb_slo_ms, 2),
        "hot_path_p95_reduction_pct": round(hot_path_p95_reduction_pct, 2),
        "hot_path_speedup_x": round(hot_path_speedup_x, 1),
        "blended_latency_ms": round(blended_latency_ms, 2),
        "blended_latency_reduction_pct": round(blended_latency_reduction_pct, 2),
        "global_hybrid_p95_ms": round(global_hybrid_p95_ms, 2),
    }


def calculate_roi(
    *,
    requests_per_day: float = 1_000_000,
    avg_input_tokens: float = 512,
    avg_output_tokens: float = 150,
    frontier_model: str = "claude-sonnet-4",
    frontier_input_per_m: float | None = None,
    frontier_output_per_m: float | None = None,
    frontier_p95_ms: float | None = None,
    avoidance_rate: float = DEFAULT_AVOIDANCE_RATE,
    replicas: int | None = None,
    fleet_profile: str = "full-3-endpoint",
    peak_to_avg_ratio: float = DEFAULT_PEAK_TO_AVG_RATIO,
    herb_slo_ms: float = HERB_SLO_CEILING_MS,
    include_internal_roadmap: bool = False,
) -> dict[str, Any]:
    """Calculate enterprise TCO, break-even volume, sensitivity band, and latency gains.

    When ``include_internal_roadmap`` is ``False`` (the strict external default),
    all internal consolidation estimates and watermarks are omitted completely.
    """
    req_day = float(requests_per_day)
    in_tok = float(avg_input_tokens)
    out_tok = float(avg_output_tokens)
    avoid = float(avoidance_rate)
    peak_ratio = float(peak_to_avg_ratio)
    slo_ms = float(herb_slo_ms)

    if not math.isfinite(req_day) or req_day < 0.0:
        raise ValueError(f"requests_per_day must be finite and >= 0, got {requests_per_day!r}")
    if not math.isfinite(in_tok) or in_tok < 0.0:
        raise ValueError(f"avg_input_tokens must be finite and >= 0, got {avg_input_tokens!r}")
    if not math.isfinite(out_tok) or out_tok < 0.0:
        raise ValueError(f"avg_output_tokens must be finite and >= 0, got {avg_output_tokens!r}")
    if not math.isfinite(avoid) or not (0.0 <= avoid <= 1.0):
        raise ValueError(f"avoidance_rate must be between 0.0 and 1.0, got {avoidance_rate!r}")
    if not math.isfinite(peak_ratio) or peak_ratio < 1.0:
        raise ValueError(f"peak_to_avg_ratio must be finite and >= 1.0, got {peak_to_avg_ratio!r}")
    if not math.isfinite(slo_ms) or slo_ms <= 0.0:
        raise ValueError(f"herb_slo_ms must be finite and > 0, got {herb_slo_ms!r}")
    if fleet_profile not in FLEET_PROFILES:
        raise ValueError(f"Unknown fleet_profile {fleet_profile!r}. Choose from: {', '.join(FLEET_PROFILES)}")
    if replicas is not None:
        if isinstance(replicas, bool) or int(replicas) != replicas or int(replicas) < 1:
            raise ValueError(f"replicas must be an integer >= 1, got {replicas!r}")
        replicas = int(replicas)

    model_name, provider, in_price, out_price, f_p95_ms = _resolve_frontier_pricing(
        frontier_model,
        frontier_input_per_m=frontier_input_per_m,
        frontier_output_per_m=frontier_output_per_m,
        frontier_p95_ms=frontier_p95_ms,
    )

    avg_qps = req_day / SECONDS_PER_DAY
    peak_qps = avg_qps * peak_ratio
    single_l4_sustained_qps = (1000.0 / slo_ms) * TARGET_UTILIZATION
    auto_replicas = max(1, math.ceil(peak_qps / single_l4_sustained_qps)) if peak_qps > 0.0 else 1
    chosen_replicas = replicas if replicas is not None else auto_replicas
    replica_sizing_mode = "manual" if replicas is not None else "auto"

    frontier_cost_per_req = (in_tok / 1_000_000.0) * in_price + (out_tok / 1_000_000.0) * out_price
    frontier_monthly_usd = req_day * DAYS_PER_MONTH * frontier_cost_per_req
    frontier_annual_usd = frontier_monthly_usd * MONTHS_PER_YEAR
    frontier_cost_per_1m_usd = frontier_cost_per_req * 1_000_000.0

    profile_spec = FLEET_PROFILES[fleet_profile]
    primary = _evaluate_deployment_scenario(
        requests_per_day=req_day,
        frontier_only_monthly_usd=frontier_monthly_usd,
        frontier_cost_per_req_usd=frontier_cost_per_req,
        avoidance_rate=avoid,
        endpoints=int(profile_spec["endpoints"]),
        replicas_per_endpoint=chosen_replicas,
        herb_slo_ms=slo_ms,
        frontier_p95_ms=f_p95_ms,
    )
    single_endpoint_ref = _evaluate_deployment_scenario(
        requests_per_day=req_day,
        frontier_only_monthly_usd=frontier_monthly_usd,
        frontier_cost_per_req_usd=frontier_cost_per_req,
        avoidance_rate=avoid,
        endpoints=1,
        replicas_per_endpoint=chosen_replicas,
        herb_slo_ms=slo_ms,
        frontier_p95_ms=f_p95_ms,
    )
    full_fleet_ref = _evaluate_deployment_scenario(
        requests_per_day=req_day,
        frontier_only_monthly_usd=frontier_monthly_usd,
        frontier_cost_per_req_usd=frontier_cost_per_req,
        avoidance_rate=avoid,
        endpoints=FULL_FLEET_ENDPOINTS,
        replicas_per_endpoint=chosen_replicas,
        herb_slo_ms=slo_ms,
        frontier_p95_ms=f_p95_ms,
    )

    band_rates = sorted({round(r, 4) for r in (*AVOIDANCE_SENSITIVITY_BAND, avoid)})
    sensitivity_band = []
    for rate in band_rates:
        band_eval = _evaluate_deployment_scenario(
            requests_per_day=req_day,
            frontier_only_monthly_usd=frontier_monthly_usd,
            frontier_cost_per_req_usd=frontier_cost_per_req,
            avoidance_rate=rate,
            endpoints=int(profile_spec["endpoints"]),
            replicas_per_endpoint=chosen_replicas,
            herb_slo_ms=slo_ms,
            frontier_p95_ms=f_p95_ms,
        )
        sensitivity_band.append(
            {
                "avoidance_rate": rate,
                "hybrid_monthly_usd": band_eval["hybrid_monthly_usd"],
                "net_monthly_savings_usd": band_eval["net_monthly_savings_usd"],
                "net_annual_savings_usd": band_eval["net_annual_savings_usd"],
                "net_savings_pct": band_eval["net_savings_pct"],
                "break_even_daily_requests": band_eval["break_even_daily_requests"],
                "blended_latency_ms": band_eval["blended_latency_ms"],
            }
        )

    zero_avoid_single_ref = _evaluate_deployment_scenario(
        requests_per_day=req_day,
        frontier_only_monthly_usd=frontier_monthly_usd,
        frontier_cost_per_req_usd=frontier_cost_per_req,
        avoidance_rate=0.0,
        endpoints=1,
        replicas_per_endpoint=chosen_replicas,
        herb_slo_ms=slo_ms,
        frontier_p95_ms=f_p95_ms,
    )
    zero_avoid_selected_ref = _evaluate_deployment_scenario(
        requests_per_day=req_day,
        frontier_only_monthly_usd=frontier_monthly_usd,
        frontier_cost_per_req_usd=frontier_cost_per_req,
        avoidance_rate=0.0,
        endpoints=int(profile_spec["endpoints"]),
        replicas_per_endpoint=chosen_replicas,
        herb_slo_ms=slo_ms,
        frontier_p95_ms=f_p95_ms,
    )
    zero_avoid_full_ref = _evaluate_deployment_scenario(
        requests_per_day=req_day,
        frontier_only_monthly_usd=frontier_monthly_usd,
        frontier_cost_per_req_usd=frontier_cost_per_req,
        avoidance_rate=0.0,
        endpoints=FULL_FLEET_ENDPOINTS,
        replicas_per_endpoint=chosen_replicas,
        herb_slo_ms=slo_ms,
        frontier_p95_ms=f_p95_ms,
    )

    report: dict[str, Any] = {
        "schema_version": "herb-enterprise-roi-v1",
        "audience": "internal_dev_only" if include_internal_roadmap else "external_customer_safe",
        "scenario_status": "Illustrative Scenario (not measured savings)",
        "methodology_caveats": {
            "framing": "Illustrative Scenario (not measured savings)",
            "cost_scope": MODEL_SCOPE_CAVEAT,
            "pilot_linking_gate": PILOT_LINKING_CAVEAT,
            "zero_savings_downside_range_monthly_usd": [
                zero_avoid_full_ref["net_monthly_savings_usd"],
                zero_avoid_single_ref["net_monthly_savings_usd"],
            ],
        },
        "assumptions": {
            "requests_per_day": req_day,
            "monthly_requests": round(req_day * DAYS_PER_MONTH, 2),
            "avg_input_tokens": in_tok,
            "avg_output_tokens": out_tok,
            "avg_qps": round(avg_qps, 3),
            "peak_qps": round(peak_qps, 3),
            "peak_to_avg_ratio": peak_ratio,
            "avoidance_rate": avoid,
            "avoidance_benchmark_band": [0.60, 0.73],
            "herb_nominal_p50_ms": HERB_NOMINAL_P50_MS,
            "herb_slo_ms": slo_ms,
            "single_l4_sustained_qps_capacity": round(single_l4_sustained_qps, 2),
            "replica_sizing_mode": replica_sizing_mode,
            "auto_sized_replicas_per_endpoint": auto_replicas,
            "selected_replicas_per_endpoint": chosen_replicas,
            "l4_hourly_usd": L4_HOURLY_USD,
            "l4_monthly_usd": L4_MONTHLY_USD,
            "full_fleet_base_monthly_usd": FULL_FLEET_BASE_MONTHLY_USD,
            "billing_normalization": "30-day / 720-hour month; annual = 12 * monthly",
        },
        "frontier_baseline": {
            "model": model_name,
            "provider": provider,
            "input_per_1m_usd": in_price,
            "output_per_1m_usd": out_price,
            "p95_latency_ms": f_p95_ms,
            "cost_per_request_usd": round(frontier_cost_per_req, 8),
            "cost_per_1m_requests_usd": round(frontier_cost_per_1m_usd, 2),
            "monthly_usd": round(frontier_monthly_usd, 2),
            "annual_usd": round(frontier_annual_usd, 2),
        },
        "production_herb_fleet": {
            "fleet_profile": fleet_profile,
            "fleet_label": profile_spec["label"],
            "active_service_names": list(profile_spec["models"]),
            **primary,
            "reference_tiers": {
                "single_endpoint_baseline": single_endpoint_ref,
                "full_3_endpoint_baseline": full_fleet_ref,
            },
        },
        "zero_avoidance_downside_case": {
            "avoidance_rate": 0.0,
            "selected_profile": zero_avoid_selected_ref,
            "single_endpoint": zero_avoid_single_ref,
            "full_3_endpoint": zero_avoid_full_ref,
        },
        "sensitivity_band": sensitivity_band,
    }

    if include_internal_roadmap:
        unified = _evaluate_deployment_scenario(
            requests_per_day=req_day,
            frontier_only_monthly_usd=frontier_monthly_usd,
            frontier_cost_per_req_usd=frontier_cost_per_req,
            avoidance_rate=avoid,
            endpoints=1,
            replicas_per_endpoint=chosen_replicas,
            herb_slo_ms=slo_ms,
            frontier_p95_ms=f_p95_ms,
        )
        gpu_cogs_reduction_pct = (
            ((full_fleet_ref["gpu_monthly_usd"] - unified["gpu_monthly_usd"]) / full_fleet_ref["gpu_monthly_usd"])
            * 100.0
            if full_fleet_ref["gpu_monthly_usd"] > 0.0
            else 0.0
        )
        report["internal_roadmap"] = {
            "watermark": "INTERNAL / DEV-ONLY — DO NOT SHARE EXTERNALLY",
            "target_topology": (
                "Hypothetical single-replica compute upper bound: Single-L4 Unification "
                "($0.80/hr per replica, -67% GPU COGS vs 3-L4 fleet; pending HA min_replica & concurrency gates)"
            ),
            "gpu_cogs_reduction_vs_full_fleet_pct": round(gpu_cogs_reduction_pct, 1),
            "gpu_savings_vs_full_fleet_monthly_usd": round(
                full_fleet_ref["gpu_monthly_usd"] - unified["gpu_monthly_usd"], 2
            ),
            **unified,
        }

    return report


def _fmt_usd(val: float) -> str:
    return f"-${abs(val):,.2f}" if val < 0.0 else f"${val:,.2f}"


def _fmt_int_or_na(val: int | None) -> str:
    return f"{val:,} req/day" if val is not None else "N/A"


def render_markdown(report: Mapping[str, Any]) -> str:
    """Render ROI calculation as an executive Markdown report."""
    a = report["assumptions"]
    f = report["frontier_baseline"]
    h = report["production_herb_fleet"]
    refs = h["reference_tiers"]
    single_ref = refs["single_endpoint_baseline"]
    full_ref = refs["full_3_endpoint_baseline"]
    downside = report["zero_avoidance_downside_case"]
    zero_single = downside["single_endpoint"]
    zero_full = downside["full_3_endpoint"]
    internal = report.get("internal_roadmap")

    assumption_tag = (
        f"{int(a['requests_per_day']):,} req/day, {int(a['avg_input_tokens']):,} in / "
        f"{int(a['avg_output_tokens']):,} out, {a['avoidance_rate'] * 100:.1f}% assumed avoidance, "
        "GPU compute only — excludes matched correctness / wrong-action cost / non-GPU ops overhead"
    )

    lines: list[str] = [
        "# Herb System One Enterprise ROI & TCO Analysis — Illustrative Scenario (not measured savings)",
        "",
    ]
    if internal is not None:
        lines.extend([f"> **Watermark:** **{internal['watermark']}**", ""])
    lines.extend(
        [
            f"> **Illustrative Scenario (not measured savings):** Assumes {assumption_tag}.",
            f"> **Pilot Receipt Gate:** {PILOT_LINKING_CAVEAT}",
            "",
        ]
    )

    lines.extend(
        [
            "## Workload & Pricing Inputs",
            "",
            (
                f"- **Daily Volume:** `{int(a['requests_per_day']):,}` req/day "
                f"(`{a['avg_qps']:.2f}` avg QPS, `{a['peak_qps']:.2f}` peak QPS at `{a['peak_to_avg_ratio']:.1f}×` burst)"
            ),
            (
                f"- **Token Shape:** `{int(a['avg_input_tokens']):,}` avg input + "
                f"`{int(a['avg_output_tokens']):,}` avg output tokens (`0` output tokens on Herb)"
            ),
            (
                f"- **Frontier Baseline:** `{f['model']}` ({f['provider']}: "
                f"`${f['input_per_1m_usd']:.2f}` / 1M in, `${f['output_per_1m_usd']:.2f}` / 1M out, "
                f"`{f['p95_latency_ms']:.0f} ms` p95)"
            ),
            (
                f"- **Assumed Escalation Avoidance Rate:** `{a['avoidance_rate'] * 100:.1f}%` "
                f"(sensitivity band `{a['avoidance_benchmark_band'][0] * 100:.0f}%–{a['avoidance_benchmark_band'][1] * 100:.0f}%`; "
                f"zero-savings downside `{_fmt_usd(zero_single['net_monthly_savings_usd'])}/mo` to `{_fmt_usd(zero_full['net_monthly_savings_usd'])}/mo`)"
            ),
            (
                f"- **Herb Fleet Sizing ({a['replica_sizing_mode']}):** `{h['replicas_per_endpoint']}` L4 replica(s) / active endpoint "
                f"(`{h['total_l4_gpus']}` total L4 GPUs @ `${L4_HOURLY_USD:.2f}/hr`, `{a['herb_slo_ms']:.2f} ms` SLO ceiling, "
                f"`{HERB_NOMINAL_P50_MS:.2f}–{HERB_SLO_CEILING_MS:.2f} ms` envelope)"
            ),
            "",
            f"## Illustrative Scenario (not measured savings): TCO & Latency Comparison (`{assumption_tag}`)",
            "",
        ]
    )

    if internal is not None:
        lines.extend(
            [
                (
                    f"| Metric (Illustrative GPU Compute Only) | Frontier LLM-Only (`{f['model']}`) | Prod Herb Hybrid (`{h['active_endpoints']}×` L4 Profile) | "
                    f"Single-L4 Unification ({internal['watermark']}) |"
                ),
                "| :--- | ---: | ---: | ---: |",
                (
                    f"| **L4 GPU Footprint** | `0` GPUs (API only) | "
                    f"`{h['total_l4_gpus']}` GPUs (`{_fmt_usd(h['gpu_monthly_usd'])}/mo`) | "
                    f"`{internal['total_l4_gpus']}` GPU(s) (`{_fmt_usd(internal['gpu_monthly_usd'])}/mo`, "
                    f"`-{internal['gpu_cogs_reduction_vs_full_fleet_pct']:.0f}%` hypothetical single-replica compute upper bound vs 3-L4) |"
                ),
                (
                    f"| **Illustrative Monthly TCO** | `{_fmt_usd(f['monthly_usd'])}` | "
                    f"`{_fmt_usd(h['hybrid_monthly_usd'])}` | `{_fmt_usd(internal['hybrid_monthly_usd'])}` |"
                ),
                (
                    f"| **Illustrative Annual TCO (`12 × 30d`)** | `{_fmt_usd(f['annual_usd'])}` | "
                    f"`{_fmt_usd(h['hybrid_annual_usd'])}` | `{_fmt_usd(internal['hybrid_annual_usd'])}` |"
                ),
                (
                    f"| **Illustrative Net Monthly Savings (not measured)** | `—` | "
                    f"`{_fmt_usd(h['net_monthly_savings_usd'])}` (`{h['net_savings_pct']:.1f}%`) | "
                    f"`{_fmt_usd(internal['net_monthly_savings_usd'])}` (`{internal['net_savings_pct']:.1f}%`) |"
                ),
                (
                    f"| **Illustrative Net Annual Savings (not measured)** | `—` | "
                    f"`{_fmt_usd(h['net_annual_savings_usd'])}` | `{_fmt_usd(internal['net_annual_savings_usd'])}` |"
                ),
                (
                    f"| **Illustrative Break-Even Volume** | `—` | "
                    f"`{_fmt_int_or_na(h['break_even_daily_requests'])}` | "
                    f"`{_fmt_int_or_na(internal['break_even_daily_requests'])}` |"
                ),
                (
                    f"| **Hot-Path p95 / Blended Latency** | `{f['p95_latency_ms']:.0f} ms` | "
                    f"`{h['resolved_hot_path_p95_ms']:.2f} ms` (`-{h['hot_path_p95_reduction_pct']:.2f}%`) / `{h['blended_latency_ms']:.1f} ms` | "
                    f"`{internal['resolved_hot_path_p95_ms']:.2f} ms` (`-{internal['hot_path_p95_reduction_pct']:.2f}%`) / `{internal['blended_latency_ms']:.1f} ms` |"
                ),
            ]
        )
    else:
        lines.extend(
            [
                f"| Metric (Illustrative GPU Compute Only) | Frontier LLM-Only (`{f['model']}`) | Production Herb System-1 + Frontier Hybrid |",
                "| :--- | ---: | ---: |",
                (
                    f"| **Active L4 Endpoints** | `0` (`API-only`) | "
                    f"`{h['total_l4_gpus']}` L4 GPU(s) (`{_fmt_usd(h['gpu_monthly_usd'])}/mo` GPU; "
                    f"`$576/mo` per 1-replica endpoint, `$1,728/mo` 3-endpoint fleet) |"
                ),
                f"| **Illustrative Monthly TCO** | `{_fmt_usd(f['monthly_usd'])}` | `{_fmt_usd(h['hybrid_monthly_usd'])}` |",
                f"| **Illustrative Annual TCO (`12 × 30d`)** | `{_fmt_usd(f['annual_usd'])}` | `{_fmt_usd(h['hybrid_annual_usd'])}` |",
                (
                    f"| **Illustrative Net Monthly Savings (not measured)** | `—` | "
                    f"`{_fmt_usd(h['net_monthly_savings_usd'])}` (`{h['net_savings_pct']:.1f}%`) |"
                ),
                f"| **Illustrative Net Annual Savings (not measured)** | `—` | `{_fmt_usd(h['net_annual_savings_usd'])}` |",
                (
                    f"| **Illustrative Break-Even Volume (`1` / `3` Endpoints)** | `—` | "
                    f"`{_fmt_int_or_na(single_ref['break_even_daily_requests'])}` / `{_fmt_int_or_na(full_ref['break_even_daily_requests'])}` |"
                ),
                (
                    f"| **Zero-Savings / Negative-Savings Case (`0%` avoidance)** | `{_fmt_usd(f['monthly_usd'])}` (`0` savings) | "
                    f"`{_fmt_usd(zero_single['net_monthly_savings_usd'])}/mo` (`1`-endpoint) to `{_fmt_usd(zero_full['net_monthly_savings_usd'])}/mo` (`3`-endpoint net GPU spend) |"
                ),
                (
                    f"| **Resolved Hot-Path p95 (`{h['resolved_hot_path_share_pct']:.1f}%` traffic)** | "
                    f"`{f['p95_latency_ms']:.0f} ms` | "
                    f"`{h['resolved_hot_path_p95_ms']:.2f} ms` (`-{h['hot_path_p95_reduction_pct']:.2f}%`, `{h['hot_path_speedup_x']:.1f}×` faster) |"
                ),
                (
                    f"| **Blended Avg Latency (All Traffic)** | `{f['p95_latency_ms']:.0f} ms` | "
                    f"`{h['blended_latency_ms']:.1f} ms` (`-{h['blended_latency_reduction_pct']:.1f}%`) |"
                ),
            ]
        )

    lines.extend(
        [
            "",
            "## Zero-Savings Case & Avoidance-Rate Sensitivity Band (`0%`, `60%–73%` — Illustrative Scenario)",
            "",
            (
                f"- **Zero-Savings / Negative-Savings Case (`0%` avoidance):** "
                f"`{_fmt_usd(zero_single['net_monthly_savings_usd'])}/mo` (`1`-endpoint) to "
                f"`{_fmt_usd(zero_full['net_monthly_savings_usd'])}/mo` (`3`-endpoint) net GPU spend with `N/A` break-even."
            ),
            f"- **Scope & Pilot Caveat:** GPU compute only (`{MODEL_SCOPE_CAVEAT}`) {PILOT_LINKING_CAVEAT}",
            "",
            "| Avoidance Rate | Hybrid Monthly TCO | Illustrative Net Monthly Savings | Net Savings % | Break-Even Volume | Blended Latency |",
            "| ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for row in report["sensitivity_band"]:
        lines.append(
            f"| `{row['avoidance_rate'] * 100:.1f}%` | `{_fmt_usd(row['hybrid_monthly_usd'])}` | "
            f"`{_fmt_usd(row['net_monthly_savings_usd'])}` | `{row['net_savings_pct']:.1f}%` | "
            f"`{_fmt_int_or_na(row['break_even_daily_requests'])}` | `{row['blended_latency_ms']:.1f} ms` |"
        )
    return "\n".join(lines) + "\n"


def render_json(report: Mapping[str, Any]) -> str:
    """Serialize ROI report deterministically as pretty-printed JSON."""
    return json.dumps(report, indent=2, sort_keys=False) + "\n"


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Enterprise ROI & TCO Calculator: Frontier LLM-Only vs Production Herb System-1 Fleet",
    )
    parser.add_argument("--requests-per-day", type=float, default=1_000_000, help="Daily request volume (default: 1,000,000)")
    parser.add_argument("--avg-input-tokens", type=float, default=512, help="Average input tokens per request (default: 512)")
    parser.add_argument("--avg-output-tokens", type=float, default=150, help="Average frontier output tokens per request (default: 150)")
    parser.add_argument(
        "--frontier-model",
        default="claude-sonnet-4",
        choices=[*sorted(FRONTIER_PRESETS), "custom"],
        help="Frontier API pricing preset or 'custom' (default: claude-sonnet-4)",
    )
    parser.add_argument("--frontier-input-per-m", type=float, default=None, help="Override frontier input USD per 1M tokens")
    parser.add_argument("--frontier-output-per-m", type=float, default=None, help="Override frontier output USD per 1M tokens")
    parser.add_argument("--frontier-p95-ms", type=float, default=None, help="Override frontier API p95 latency in ms")
    parser.add_argument(
        "--avoidance-rate",
        type=float,
        default=DEFAULT_AVOIDANCE_RATE,
        help="Fraction of frontier calls resolved directly by Herb (default: 0.708; band: 0.60-0.73)",
    )
    parser.add_argument(
        "--fleet-profile",
        default="full-3-endpoint",
        choices=sorted(FLEET_PROFILES),
        help="Production Herb L4 endpoint profile (default: full-3-endpoint)",
    )
    parser.add_argument(
        "--replicas",
        type=int,
        default=None,
        help="Manual L4 replicas per active endpoint (omit to auto-size from peak QPS & 5.54 ms SLO)",
    )
    parser.add_argument("--peak-to-avg-ratio", type=float, default=DEFAULT_PEAK_TO_AVG_RATIO, help="Peak-to-average QPS ratio (default: 3.0)")
    parser.add_argument("--herb-slo-ms", type=float, default=HERB_SLO_CEILING_MS, help="Herb L4 latency SLO ceiling in ms (default: 5.54)")
    parser.add_argument(
        "--format",
        dest="output_format",
        choices=["markdown", "json", "both"],
        default="markdown",
        help="Output format (default: markdown)",
    )
    parser.add_argument(
        "--include-internal-roadmap",
        action="store_true",
        default=False,
        help="Include INTERNAL / DEV-ONLY single-L4 consolidation projection column (do not share externally)",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    try:
        report = calculate_roi(
            requests_per_day=args.requests_per_day,
            avg_input_tokens=args.avg_input_tokens,
            avg_output_tokens=args.avg_output_tokens,
            frontier_model=args.frontier_model,
            frontier_input_per_m=args.frontier_input_per_m,
            frontier_output_per_m=args.frontier_output_per_m,
            frontier_p95_ms=args.frontier_p95_ms,
            avoidance_rate=args.avoidance_rate,
            replicas=args.replicas,
            fleet_profile=args.fleet_profile,
            peak_to_avg_ratio=args.peak_to_avg_ratio,
            herb_slo_ms=args.herb_slo_ms,
            include_internal_roadmap=args.include_internal_roadmap,
        )
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    if args.output_format == "json":
        sys.stdout.write(render_json(report))
    elif args.output_format == "markdown":
        sys.stdout.write(render_markdown(report))
    else:
        sys.stdout.write(render_markdown(report))
        sys.stdout.write("\n---\n\n```json\n")
        sys.stdout.write(render_json(report))
        sys.stdout.write("```\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
