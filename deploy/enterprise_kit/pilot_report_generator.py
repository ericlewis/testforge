#!/usr/bin/env python3
"""Turnkey Enterprise Shadow-Pilot Executive Readout Generator.

Zero-dependency standard-library CLI & library consuming a partner's shadow-pilot
JSONL log and rendering a 1-page board-ready executive readout in Markdown,
JSON, or both.

All outputs are strictly external-safe and omit internal roadmap codenames,
ticket identifiers, and internal cluster hostnames.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

HOURS_PER_MONTH = 720
DAYS_PER_MONTH = 30
MONTHS_PER_YEAR = 12
L4_HOURLY_USD = 0.80
L4_MONTHLY_USD = L4_HOURLY_USD * HOURS_PER_MONTH  # $576.00 / mo
FULL_FLEET_ENDPOINTS = 3

ABSTAIN_TOKENS = frozenset({"", "abstain"})
BLOCK_OR_UNSAFE_LABELS = frozenset(
    {
        "deny",
        "block",
        "blocked",
        "reject",
        "rejected",
        "jailbreak",
        "unsafe",
        "flag",
        "flagged",
        "escalate",
        "escalated",
        "critical",
        "high",
        "true",
    }
)
ESCALATE_LABELS = frozenset({"escalate", "escalated", "defer", "deferred", "handoff"})

PROJECTION_STATUS_LABEL = "Illustrative Projection (from observed pilot avoidance; GPU compute only)"


@dataclass(frozen=True)
class FrontierPreset:
    """Published API token pricing (USD per 1M tokens) matching roi_calculator.py."""

    name: str
    provider: str
    input_per_1m_usd: float
    output_per_1m_usd: float
    p95_latency_ms: float


FRONTIER_PRESETS: dict[str, FrontierPreset] = {
    "claude-sonnet-4": FrontierPreset("claude-sonnet-4", "Anthropic", 3.00, 15.00, 1400.0),
    "claude-sonnet-4.5": FrontierPreset("claude-sonnet-4.5", "Anthropic", 3.00, 15.00, 1400.0),
    "gpt-4o": FrontierPreset("gpt-4o", "OpenAI", 2.50, 10.00, 1200.0),
    "gpt-4o-mini": FrontierPreset("gpt-4o-mini", "OpenAI", 0.15, 0.60, 750.0),
    "gpt-5": FrontierPreset("gpt-5", "OpenAI", 1.25, 10.00, 1500.0),
    "gpt-5-mini": FrontierPreset("gpt-5-mini", "OpenAI", 0.25, 2.00, 900.0),
    "gpt-5-nano": FrontierPreset("gpt-5-nano", "OpenAI", 0.05, 0.40, 650.0),
    "gemini-2.5-pro": FrontierPreset("gemini-2.5-pro", "Google", 1.25, 10.00, 1500.0),
    "gemini-2.5-flash": FrontierPreset("gemini-2.5-flash", "Google", 0.30, 2.50, 800.0),
}

FLEET_ENDPOINT_COUNTS: dict[str, int] = {
    "single-endpoint": 1,
    "full-3-endpoint": FULL_FLEET_ENDPOINTS,
}


def build_mock_pilot_records() -> list[dict[str, Any]]:
    """Return a deterministic, labeled, zero-PII shadow-pilot log (50 requests)."""
    records: list[dict[str, Any]] = []
    specs = [
        # 24 approve resolved locally (23 accurate, 1 conservative deny disagreement)
        ("herb-380m-rs", 4.12, False, "approve", "approve", 480, 0),
        ("herb-380m-rs", 4.35, False, "approve", "approve", 510, 0),
        ("herb-150m-rs", 2.48, False, "approve", "approve", 390, 0),
        ("herb-380m-rs", 4.61, False, "deny", "approve", 540, 0),
    ]
    for i in range(1, 51):
        if i <= 24:
            ep, lat, routed, pred, gt, in_tok, out_tok = specs[(i - 1) % 4]
            # Keep exact single false-negative mismatch on i == 20 for realistic confusion matrix
            if i != 20 and pred != gt:
                pred = gt
        elif i <= 36:
            # 12 deny resolved locally cleanly (Router + Guardrail / 380M)
            ep = "herb-150m-rs" if i % 2 == 0 else "herb-380m-rs"
            lat = 3.74 + (i % 5) * 0.22
            routed = False
            pred = "deny"
            gt = "deny"
            in_tok = 520 + (i % 4) * 25
            out_tok = 0
        else:
            # 14 boundary/complex cases escalated to Frontier LLM (72% avoidance = 36 / 50)
            ep = "herb-380m-rs"
            lat = 5.10 + (i % 4) * 0.28
            routed = True
            gt = "deny" if i % 3 == 0 else "approve"
            # Last 2 abstained cleanly before escalation
            pred = "abstain" if i >= 49 else gt
            in_tok = 610 + (i % 3) * 40
            out_tok = 165
        records.append(
            {
                "request_id": f"pilot-req-{i:04d}",
                "endpoint": ep,
                "latency_ms": round(lat, 2),
                "http_status": 200,
                "no_store_verified": True,
                "routed_to_frontier": routed,
                "predicted_label": pred,
                "ground_truth_label": gt,
                "input_tokens": in_tok,
                "output_tokens": out_tok,
            }
        )
    return records


def _percentile(values: Sequence[float], pct: float) -> float:
    """Linear-interpolated percentile on non-empty finite float sequence."""
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    rank = (pct / 100.0) * (len(ordered) - 1)
    lo = int(math.floor(rank))
    hi = min(len(ordered) - 1, lo + 1)
    frac = rank - lo
    return ordered[lo] * (1.0 - frac) + ordered[hi] * frac


def _is_abstained(predicted_label: Any) -> bool:
    if predicted_label is None:
        return True
    return str(predicted_label).strip().lower() in ABSTAIN_TOKENS


def validate_pilot_records(raw_records: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Validate required fields and types on parsed pilot JSONL records."""
    if not raw_records:
        raise ValueError("Pilot log contains zero records.")

    required = (
        "request_id",
        "endpoint",
        "latency_ms",
        "http_status",
        "no_store_verified",
        "routed_to_frontier",
        "predicted_label",
    )
    cleaned: list[dict[str, Any]] = []
    for idx, row in enumerate(raw_records, start=1):
        if not isinstance(row, Mapping):
            raise ValueError(f"Record {idx}: expected JSON object, got {type(row).__name__}.")
        for field_name in required:
            if field_name not in row:
                raise ValueError(f"Record {idx}: missing required field {field_name!r}.")

        req_id = row["request_id"]
        if not isinstance(req_id, str) or not req_id.strip():
            raise ValueError(f"Record {idx}: 'request_id' must be a non-empty string.")

        endpoint = row["endpoint"]
        if not isinstance(endpoint, str) or not endpoint.strip():
            raise ValueError(f"Record {idx}: 'endpoint' must be a non-empty string.")

        lat = row["latency_ms"]
        if isinstance(lat, bool) or not isinstance(lat, (int, float)) or not math.isfinite(float(lat)) or float(lat) < 0.0:
            raise ValueError(f"Record {idx}: 'latency_ms' must be finite and >= 0, got {lat!r}.")

        status = row["http_status"]
        if isinstance(status, bool) or not isinstance(status, int) or status < 100 or status > 599:
            raise ValueError(f"Record {idx}: 'http_status' must be an HTTP status integer in 100..599, got {status!r}.")

        no_store = row["no_store_verified"]
        if not isinstance(no_store, bool):
            raise ValueError(f"Record {idx}: 'no_store_verified' must be boolean, got {no_store!r}.")

        routed = row["routed_to_frontier"]
        if not isinstance(routed, bool):
            raise ValueError(f"Record {idx}: 'routed_to_frontier' must be boolean, got {routed!r}.")

        pred = row["predicted_label"]
        if pred is not None and not isinstance(pred, str):
            raise ValueError(f"Record {idx}: 'predicted_label' must be string or null, got {pred!r}.")

        gt = row.get("ground_truth_label")
        if gt is not None and not isinstance(gt, str):
            raise ValueError(f"Record {idx}: 'ground_truth_label' must be string or null, got {gt!r}.")
        gt_norm = gt.strip() if isinstance(gt, str) and gt.strip() else None

        in_tok = row.get("input_tokens")
        if in_tok is not None:
            if isinstance(in_tok, bool) or not isinstance(in_tok, (int, float)) or float(in_tok) < 0.0:
                raise ValueError(f"Record {idx}: 'input_tokens' must be >= 0, got {in_tok!r}.")

        out_tok = row.get("output_tokens")
        if out_tok is not None:
            if isinstance(out_tok, bool) or not isinstance(out_tok, (int, float)) or float(out_tok) < 0.0:
                raise ValueError(f"Record {idx}: 'output_tokens' must be >= 0, got {out_tok!r}.")

        cleaned.append(
            {
                "request_id": req_id.strip(),
                "endpoint": endpoint.strip(),
                "latency_ms": float(lat),
                "http_status": status,
                "no_store_verified": no_store,
                "routed_to_frontier": routed,
                "predicted_label": pred.strip() if isinstance(pred, str) else None,
                "ground_truth_label": gt_norm,
                "input_tokens": float(in_tok) if in_tok is not None else None,
                "output_tokens": float(out_tok) if out_tok is not None else None,
            }
        )
    return cleaned


def load_pilot_jsonl(path: str | Path) -> list[dict[str, Any]]:
    """Load and validate a partner shadow-pilot JSONL file."""
    file_path = Path(path)
    if not file_path.is_file():
        raise ValueError(f"Pilot JSONL file does not exist: {file_path}")

    parsed: list[Mapping[str, Any]] = []
    for lineno, raw_line in enumerate(file_path.read_text(encoding="utf-8").splitlines(), start=1):
        stripped = raw_line.strip()
        if not stripped:
            continue
        try:
            obj = json.loads(stripped)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Line {lineno}: malformed JSON ({exc.msg}).") from exc
        if not isinstance(obj, Mapping):
            raise ValueError(f"Line {lineno}: JSONL line must be a JSON object.")
        parsed.append(obj)
    return validate_pilot_records(parsed)


def _compute_quality_section(records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    total = len(records)
    abstentions = sum(1 for r in records if _is_abstained(r["predicted_label"]))
    pred_counts = Counter(
        "<abstain>" if _is_abstained(r["predicted_label"]) else str(r["predicted_label"]) for r in records
    )

    labeled = [r for r in records if r["ground_truth_label"] is not None]
    if not labeled:
        return {
            "labeled": False,
            "labeled_requests": 0,
            "correct_completion_count": None,
            "correct_completion_rate": None,
            "wrong_action_count": None,
            "wrong_action_rate": None,
            "wrong_action_breakdown": None,
            "escalated_abstention_count": None,
            "abstention_count": abstentions,
            "abstention_rate": round(abstentions / total, 4),
            "predicted_distribution": dict(sorted(pred_counts.items())),
            "note": "No ground_truth_label annotations present; confusion matrix, accuracy, and wrong-action breakdown omitted.",
        }

    classes = sorted(
        {str(r["ground_truth_label"]) for r in labeled}
        | {str(r["predicted_label"]) for r in labeled if not _is_abstained(r["predicted_label"])}
    )
    matrix: dict[str, dict[str, int]] = {
        gt: {**{pred: 0 for pred in classes}, "<abstain>": 0} for gt in classes
    }

    exact_matches = 0
    decisive_total = 0
    decisive_matches = 0
    false_local_resolve_count = 0
    missed_block_count = 0
    missed_escalation_count = 0
    escalated_abstention_count = 0
    disagreement_pairs: Counter[str] = Counter()
    disagreement_samples: list[dict[str, str]] = []

    for r in labeled:
        gt = str(r["ground_truth_label"])
        gt_low = gt.lower()
        abstained = _is_abstained(r["predicted_label"])
        routed = bool(r["routed_to_frontier"])
        pred_key = "<abstain>" if abstained else str(r["predicted_label"])
        matrix[gt][pred_key] += 1

        if not abstained:
            decisive_total += 1
            if pred_key == gt:
                exact_matches += 1
                decisive_matches += 1
            else:
                if gt_low in ESCALATE_LABELS and not routed:
                    missed_escalation_count += 1
                elif gt_low in BLOCK_OR_UNSAFE_LABELS and pred_key.lower() not in BLOCK_OR_UNSAFE_LABELS:
                    missed_block_count += 1
                else:
                    false_local_resolve_count += 1

                pair_key = f"{gt} -> {pred_key}"
                disagreement_pairs[pair_key] += 1
                if len(disagreement_samples) < 5:
                    disagreement_samples.append(
                        {"request_id": str(r["request_id"]), "ground_truth": gt, "predicted": pred_key}
                    )
        else:
            if routed:
                escalated_abstention_count += 1
            else:
                missed_escalation_count += 1
            disagreement_pairs[f"{gt} -> <abstain>"] += 1
            if len(disagreement_samples) < 5:
                disagreement_samples.append(
                    {"request_id": str(r["request_id"]), "ground_truth": gt, "predicted": "<abstain>"}
                )

    wrong_action_count = false_local_resolve_count + missed_block_count + missed_escalation_count
    n_labeled = len(labeled)

    per_class: dict[str, dict[str, Any]] = {}
    precisions: list[float] = []
    recalls: list[float] = []
    f1s: list[float] = []
    for cls in classes:
        tp = matrix[cls][cls]
        fp = sum(matrix[other][cls] for other in classes if other != cls)
        fn = sum(cnt for pred_k, cnt in matrix[cls].items() if pred_k != cls)
        support = sum(matrix[cls].values())
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        per_class[cls] = {
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1": round(f1, 4),
            "support": support,
        }
        precisions.append(prec)
        recalls.append(rec)
        f1s.append(f1)

    macro_prec = sum(precisions) / len(classes) if classes else 0.0
    macro_rec = sum(recalls) / len(classes) if classes else 0.0
    macro_f1 = sum(f1s) / len(classes) if classes else 0.0

    binary_summary: dict[str, Any] | None = None
    if len(classes) == 2:
        pos_cls = "deny" if "deny" in classes else classes[0]
        binary_summary = {
            "positive_class": pos_cls,
            **per_class[pos_cls],
        }

    correct_completion_rate = exact_matches / n_labeled
    wrong_action_rate = wrong_action_count / n_labeled

    return {
        "labeled": True,
        "labeled_requests": n_labeled,
        "correct_completion_count": exact_matches,
        "correct_completion_rate": round(correct_completion_rate, 4),
        "overall_accuracy": round(correct_completion_rate, 4),
        "decisive_requests": decisive_total,
        "decisive_accuracy": round(decisive_matches / decisive_total, 4) if decisive_total > 0 else 0.0,
        "wrong_action_count": wrong_action_count,
        "wrong_action_rate": round(wrong_action_rate, 4),
        "wrong_action_breakdown": {
            "false_local_resolve": {
                "count": false_local_resolve_count,
                "rate": round(false_local_resolve_count / n_labeled, 4),
            },
            "missed_block": {
                "count": missed_block_count,
                "rate": round(missed_block_count / n_labeled, 4),
            },
            "missed_escalation": {
                "count": missed_escalation_count,
                "rate": round(missed_escalation_count / n_labeled, 4),
            },
        },
        "escalated_abstention_count": escalated_abstention_count,
        "abstention_count": abstentions,
        "abstention_rate": round(abstentions / total, 4),
        "macro_precision": round(macro_prec, 4),
        "macro_recall": round(macro_rec, 4),
        "macro_f1": round(macro_f1, 4),
        "binary_metrics": binary_summary,
        "per_class_metrics": per_class,
        "confusion_matrix": matrix,
        "disagreement_slices": dict(disagreement_pairs.most_common()),
        "disagreement_samples": disagreement_samples,
        "predicted_distribution": dict(sorted(pred_counts.items())),
    }


def generate_pilot_report(
    records: Sequence[Mapping[str, Any]],
    *,
    partner_name: str = "Enterprise Design Partner",
    requests_per_day: float = 1_000_000,
    frontier_model: str = "claude-sonnet-4",
    frontier_input_per_m: float | None = None,
    frontier_output_per_m: float | None = None,
    default_input_tokens: float = 512,
    default_output_tokens: float = 150,
    fleet_profile: str = "full-3-endpoint",
    replicas: int = 1,
    min_2xx_rate: float = 0.99,
    max_p95_ms: float = 25.0,
    min_accuracy: float = 0.85,
) -> dict[str, Any]:
    """Analyze a validated shadow-pilot record list into a board-ready report dict."""
    cleaned = validate_pilot_records(records)
    if requests_per_day < 0.0 or not math.isfinite(float(requests_per_day)):
        raise ValueError(f"requests_per_day must be finite and >= 0, got {requests_per_day!r}")
    if fleet_profile not in FLEET_ENDPOINT_COUNTS:
        raise ValueError(f"Unknown fleet_profile {fleet_profile!r}")
    if isinstance(replicas, bool) or int(replicas) < 1:
        raise ValueError(f"replicas must be an integer >= 1, got {replicas!r}")

    if frontier_model == "custom":
        if frontier_input_per_m is None or frontier_output_per_m is None:
            raise ValueError("--frontier-input-per-m and --frontier-output-per-m required for custom frontier model")
        provider = "Custom"
        in_price = float(frontier_input_per_m)
        out_price = float(frontier_output_per_m)
        f_p95_ms = 1200.0
    elif frontier_model in FRONTIER_PRESETS:
        p = FRONTIER_PRESETS[frontier_model]
        provider = p.provider
        in_price = float(frontier_input_per_m) if frontier_input_per_m is not None else p.input_per_1m_usd
        out_price = float(frontier_output_per_m) if frontier_output_per_m is not None else p.output_per_1m_usd
        f_p95_ms = p.p95_latency_ms
    else:
        raise ValueError(f"Unknown frontier_model {frontier_model!r}")

    total = len(cleaned)
    ok_2xx = sum(1 for r in cleaned if 200 <= r["http_status"] < 300)
    http_2xx_rate = ok_2xx / total

    latencies = [r["latency_ms"] for r in cleaned]
    local_latencies = [r["latency_ms"] for r in cleaned if not r["routed_to_frontier"]]
    no_store_ok = sum(1 for r in cleaned if r["no_store_verified"])
    no_store_failed_ids = [r["request_id"] for r in cleaned if not r["no_store_verified"]]
    zero_retention_compliant = no_store_ok == total

    endpoint_counts = Counter(r["endpoint"] for r in cleaned)

    quality = _compute_quality_section(cleaned)

    avoided_count = sum(1 for r in cleaned if not r["routed_to_frontier"])
    escalated_count = total - avoided_count
    avoidance_rate = avoided_count / total

    in_tokens_list = [
        r["input_tokens"] if r["input_tokens"] is not None else float(default_input_tokens) for r in cleaned
    ]
    avg_in_tokens = sum(in_tokens_list) / total

    escalated_out_vals = [
        r["output_tokens"]
        for r in cleaned
        if r["routed_to_frontier"] and r["output_tokens"] is not None and r["output_tokens"] > 0.0
    ]
    baseline_out_tokens = (
        sum(escalated_out_vals) / len(escalated_out_vals) if escalated_out_vals else float(default_output_tokens)
    )

    frontier_cost_per_req = (avg_in_tokens / 1_000_000.0) * in_price + (baseline_out_tokens / 1_000_000.0) * out_price
    frontier_only_monthly = float(requests_per_day) * DAYS_PER_MONTH * frontier_cost_per_req
    frontier_only_annual = frontier_only_monthly * MONTHS_PER_YEAR

    endpoints = FLEET_ENDPOINT_COUNTS[fleet_profile]
    total_gpus = endpoints * int(replicas)
    herb_gpu_monthly = total_gpus * L4_MONTHLY_USD
    escalated_api_monthly = (1.0 - avoidance_rate) * frontier_only_monthly
    hybrid_monthly = herb_gpu_monthly + escalated_api_monthly
    net_monthly_savings = frontier_only_monthly - hybrid_monthly
    net_annual_savings = net_monthly_savings * MONTHS_PER_YEAR
    net_savings_pct = (net_monthly_savings / frontier_only_monthly) * 100.0 if frontier_only_monthly > 0.0 else 0.0

    # Zero-savings (0% avoidance) negative-savings baseline: full frontier API spend + fixed GPU rent.
    zero_avoid_hybrid_monthly = herb_gpu_monthly + frontier_only_monthly
    zero_avoid_net_monthly = frontier_only_monthly - zero_avoid_hybrid_monthly  # -herb_gpu_monthly
    zero_avoid_net_annual = zero_avoid_net_monthly * MONTHS_PER_YEAR
    zero_avoid_net_pct = (
        (zero_avoid_net_monthly / frontier_only_monthly) * 100.0 if frontier_only_monthly > 0.0 else 0.0
    )

    monthly_requests = float(requests_per_day) * DAYS_PER_MONTH
    correct_rate = quality["correct_completion_rate"] if quality["labeled"] else None
    if monthly_requests > 0.0:
        frontier_cost_per_1k_requests = (frontier_only_monthly / monthly_requests) * 1000.0
        hybrid_cost_per_1k_requests = (hybrid_monthly / monthly_requests) * 1000.0
        zero_avoid_cost_per_1k_requests = (zero_avoid_hybrid_monthly / monthly_requests) * 1000.0
    else:
        frontier_cost_per_1k_requests = None
        hybrid_cost_per_1k_requests = None
        zero_avoid_cost_per_1k_requests = None

    if monthly_requests > 0.0 and correct_rate is not None and correct_rate > 0.0:
        hybrid_cost_per_1k_correct = hybrid_cost_per_1k_requests / correct_rate
        zero_avoid_cost_per_1k_correct = zero_avoid_cost_per_1k_requests / correct_rate
    else:
        hybrid_cost_per_1k_correct = None
        zero_avoid_cost_per_1k_correct = None

    projection_assumptions = {
        "status": PROJECTION_STATUS_LABEL,
        "requests_per_day": float(requests_per_day),
        "days_per_month": DAYS_PER_MONTH,
        "l4_gpu_hourly_usd": L4_HOURLY_USD,
        "l4_gpu_monthly_usd": L4_MONTHLY_USD,
        "fleet_profile": fleet_profile,
        "endpoints": endpoints,
        "replicas_per_endpoint": int(replicas),
        "total_l4_gpus": total_gpus,
        "frontier_model": frontier_model,
        "frontier_input_per_1m_usd": in_price,
        "frontier_output_per_1m_usd": out_price,
        "avg_input_tokens_observed": round(avg_in_tokens, 1),
        "comparable_frontier_output_tokens": round(baseline_out_tokens, 1),
        "cost_scope": (
            "GPU compute rent ($0.80/hr L4 = $576/mo per GPU) + residual frontier API tokens only; "
            "excludes non-GPU infrastructure/ops overhead."
        ),
    }

    # Gate checks
    p95_eval_ms = _percentile(local_latencies, 95) if local_latencies else _percentile(latencies, 95)
    gates = {
        "zero_retention_100pct": zero_retention_compliant,
        "http_2xx_slo": http_2xx_rate >= min_2xx_rate,
        "latency_p95_slo": p95_eval_ms <= max_p95_ms,
        "positive_net_savings": net_monthly_savings > 0.0,
        "quality_accuracy_gate": (
            (quality["overall_accuracy"] >= min_accuracy) if quality["labeled"] else True
        ),
    }
    passed = all(gates.values())
    failed_reasons = [name for name, ok in gates.items() if not ok]

    return {
        "schema_version": "herb-pilot-readout-v1",
        "audience": "external_customer_safe",
        "projection_status": PROJECTION_STATUS_LABEL,
        "partner": partner_name,
        "verdict": {
            "decision": "GO" if passed else "NO-GO",
            "compliance_passed": zero_retention_compliant,
            "failed_gates": failed_reasons,
            "gates": gates,
        },
        "reliability_and_latency": {
            "total_requests": total,
            "http_2xx_count": ok_2xx,
            "http_2xx_rate": round(http_2xx_rate, 4),
            "latency_p50_ms": round(_percentile(latencies, 50), 2),
            "latency_p95_ms": round(_percentile(latencies, 95), 2),
            "latency_p99_ms": round(_percentile(latencies, 99), 2),
            "latency_mean_ms": round(sum(latencies) / total, 2),
            "no_store_verified_count": no_store_ok,
            "no_store_compliance_rate": round(no_store_ok / total, 4),
            "zero_retention_compliant": zero_retention_compliant,
            "no_store_failed_request_ids": no_store_failed_ids[:10],
            "endpoint_breakdown": dict(sorted(endpoint_counts.items())),
        },
        "quality": quality,
        "economics": {
            "projection_status": PROJECTION_STATUS_LABEL,
            "projection_assumptions": projection_assumptions,
            "frontier_model": frontier_model,
            "frontier_provider": provider,
            "frontier_input_per_1m_usd": in_price,
            "frontier_output_per_1m_usd": out_price,
            "frontier_p95_ms": f_p95_ms,
            "requests_per_day_projected": float(requests_per_day),
            "observed_avoidance_count": avoided_count,
            "observed_escalated_count": escalated_count,
            "observed_avoidance_rate": round(avoidance_rate, 4),
            "avg_input_tokens_observed": round(avg_in_tokens, 1),
            "comparable_frontier_output_tokens": round(baseline_out_tokens, 1),
            "fleet_profile": fleet_profile,
            "total_l4_gpus": total_gpus,
            "herb_gpu_monthly_usd": round(herb_gpu_monthly, 2),
            "frontier_only_monthly_usd": round(frontier_only_monthly, 2),
            "frontier_only_cost_per_1k_requests_usd": (
                round(frontier_cost_per_1k_requests, 4) if frontier_cost_per_1k_requests is not None else None
            ),
            "hybrid_monthly_usd": round(hybrid_monthly, 2),
            "cost_per_1k_requests_usd": (
                round(hybrid_cost_per_1k_requests, 4) if hybrid_cost_per_1k_requests is not None else None
            ),
            "cost_per_1k_correct_workflows_usd": (
                round(hybrid_cost_per_1k_correct, 4) if hybrid_cost_per_1k_correct is not None else None
            ),
            "net_monthly_savings_usd": round(net_monthly_savings, 2),
            "net_annual_savings_usd": round(net_annual_savings, 2),
            "net_savings_pct": round(net_savings_pct, 2),
            "zero_savings_baseline": {
                "label": "0% Avoidance (Zero-Savings / Negative-Savings Baseline)",
                "avoidance_rate": 0.0,
                "hybrid_monthly_usd": round(zero_avoid_hybrid_monthly, 2),
                "net_monthly_savings_usd": round(zero_avoid_net_monthly, 2),
                "net_annual_savings_usd": round(zero_avoid_net_annual, 2),
                "net_savings_pct": round(zero_avoid_net_pct, 2),
                "cost_per_1k_requests_usd": (
                    round(zero_avoid_cost_per_1k_requests, 4)
                    if zero_avoid_cost_per_1k_requests is not None
                    else None
                ),
                "cost_per_1k_correct_workflows_usd": (
                    round(zero_avoid_cost_per_1k_correct, 4)
                    if zero_avoid_cost_per_1k_correct is not None
                    else None
                ),
            },
        },
    }


def _fmt_usd(val: float | None, *, digits: int = 2, suffix: str = "") -> str:
    if val is None:
        return "N/A"
    sign = "-" if val < 0.0 else ""
    return f"{sign}${abs(val):,.{digits}f}{suffix}"


def render_markdown(report: Mapping[str, Any]) -> str:
    """Render a crisp 1-page Board-Ready Executive Pilot Readout in Markdown."""
    v = report["verdict"]
    rel = report["reliability_and_latency"]
    q = report["quality"]
    eco = report["economics"]
    zero = eco["zero_savings_baseline"]
    assump = eco["projection_assumptions"]

    compliance_badge = "PASS (100% no_store verified)" if rel["zero_retention_compliant"] else "FAIL (no_store gap)"
    lines = [
        f"# Executive Shadow-Pilot Readout — {report['partner']}",
        "",
        (
            f"**Pilot Verdict:** **`{v['decision']}`** · "
            f"**Zero-Retention Gate:** **{compliance_badge}** · "
            f"**Sample Size:** `{rel['total_requests']:,}` shadow requests"
        ),
        "",
        "## 1. Reliability, Latency & Zero-Retention Compliance",
        "",
        "| Metric | Observed Shadow Pilot | Target SLO |",
        "| :--- | ---: | ---: |",
        f"| **Total Requests / HTTP 2xx Rate** | `{rel['total_requests']:,}` (`{rel['http_2xx_rate'] * 100:.2f}%` 2xx) | `>= 99.0%` |",
        f"| **Latency (`p50` / `p95` / `p99`)** | `{rel['latency_p50_ms']:.2f}` / `{rel['latency_p95_ms']:.2f}` / `{rel['latency_p99_ms']:.2f} ms` | `p95 <= 25.0 ms` |",
        f"| **`no_store_verified` Compliance** | `{rel['no_store_verified_count']}/{rel['total_requests']}` (`{rel['no_store_compliance_rate'] * 100:.2f}%`) | `100.00%` |",
        "",
        "## 2. Decision Quality, Wrong-Action Breakdown & Confusion Summary",
        "",
    ]

    if q["labeled"]:
        wab = q["wrong_action_breakdown"]
        lines.extend(
            [
                (
                    f"- **Labeled Volume:** `{q['labeled_requests']:,}` annotated requests · "
                    f"**Correct Completion Rate:** `{q['correct_completion_rate'] * 100:.2f}%` (`{q['correct_completion_count']}/{q['labeled_requests']}`) · "
                    f"**Overall Accuracy:** `{q['overall_accuracy'] * 100:.2f}%` · "
                    f"**Decisive Accuracy:** `{q['decisive_accuracy'] * 100:.2f}%` · "
                    f"**Abstention Rate:** `{q['abstention_rate'] * 100:.2f}%` (`{q['abstention_count']}` req)"
                ),
                (
                    f"- **Wrong-Action Rate:** `{q['wrong_action_rate'] * 100:.2f}%` (`{q['wrong_action_count']}/{q['labeled_requests']}`) — "
                    f"`false_local_resolve`: `{wab['false_local_resolve']['count']}` (`{wab['false_local_resolve']['rate'] * 100:.2f}%`), "
                    f"`missed_block`: `{wab['missed_block']['count']}` (`{wab['missed_block']['rate'] * 100:.2f}%`), "
                    f"`missed_escalation`: `{wab['missed_escalation']['count']}` (`{wab['missed_escalation']['rate'] * 100:.2f}%`); "
                    f"frontier-escalated abstentions: `{q['escalated_abstention_count']}`"
                ),
                (
                    f"- **Macro P / R / F1:** `{q['macro_precision']:.4f}` / `{q['macro_recall']:.4f}` / `{q['macro_f1']:.4f}`"
                ),
                "",
                "| Actual \\ Predicted | " + " | ".join(list(next(iter(q["confusion_matrix"].values())).keys())) + " |",
                "| :--- | " + " | ".join("---:" for _ in next(iter(q["confusion_matrix"].values()))) + " |",
            ]
        )
        for gt_lbl, preds in q["confusion_matrix"].items():
            lines.append("| `" + gt_lbl + "` | " + " | ".join(f"`{cnt}`" for cnt in preds.values()) + " |")

        if q["disagreement_slices"]:
            slices_str = ", ".join(f"`{k}`: {cnt}" for k, cnt in q["disagreement_slices"].items())
            lines.extend(["", f"- **Disagreement Slices:** {slices_str}"])
        else:
            lines.extend(["", "- **Disagreement Slices:** None (`0` mismatches or abstentions)."])
    else:
        lines.extend(
            [
                f"- **Quality Status:** {q['note']}",
                f"- **Abstention Rate:** `{q['abstention_rate'] * 100:.2f}%` (`{q['abstention_count']}` req)",
            ]
        )

    lines.extend(
        [
            "",
            f"## 3. {eco['projection_status']}",
            "",
            (
                f"> **Inline Projection Assumptions:** `{int(assump['requests_per_day']):,}` req/day "
                f"(`{assump['days_per_month']}` days/mo), frontier `{assump['frontier_model']}` "
                f"(`${assump['frontier_input_per_1m_usd']:.2f}`/`${assump['frontier_output_per_1m_usd']:.2f}` per 1M in/out tokens, "
                f"observed `{assump['avg_input_tokens_observed']}` in / `{assump['comparable_frontier_output_tokens']}` out tok), "
                f"fleet `{assump['fleet_profile']}` (`{assump['total_l4_gpus']}`× L4 @ `${assump['l4_gpu_hourly_usd']:.2f}/hr` = "
                f"`${eco['herb_gpu_monthly_usd']:,.2f}/mo` GPU compute only; excludes non-GPU ops overhead)."
            ),
            "",
            "| Avoidance / Baseline Scenario | Local Avoidance | Monthly TCO | Projected Net Monthly / Annual Savings | Cost / 1k Req | Cost / 1k Correct Workflows |",
            "| :--- | ---: | ---: | ---: | ---: | ---: |",
            (
                f"| **Frontier-Only Baseline (`{eco['frontier_model']}`)** | `0.0%` (`0/{rel['total_requests']}`) | "
                f"`{_fmt_usd(eco['frontier_only_monthly_usd'], suffix='/mo')}` | `$0.00/mo` (`0.0%`) · `$0.00/yr` | "
                f"`{_fmt_usd(eco['frontier_only_cost_per_1k_requests_usd'], digits=4)}` | `N/A (ref baseline)` |"
            ),
            (
                f"| **`0%` Avoidance Downside (Zero-Savings Baseline)** | `0.0%` (`0/{rel['total_requests']}`) | "
                f"`{_fmt_usd(zero['hybrid_monthly_usd'], suffix='/mo')}` | "
                f"**`{_fmt_usd(zero['net_monthly_savings_usd'], suffix='/mo')}`** (`{zero['net_savings_pct']:.1f}%`) · "
                f"**`{_fmt_usd(zero['net_annual_savings_usd'], suffix='/yr')}`** | "
                f"`{_fmt_usd(zero['cost_per_1k_requests_usd'], digits=4)}` | "
                f"`{_fmt_usd(zero['cost_per_1k_correct_workflows_usd'], digits=4)}`"
                f"{' *(unlabeled)*' if zero['cost_per_1k_correct_workflows_usd'] is None else ''} |"
            ),
            (
                f"| **Observed Hybrid Avoidance (`{eco['total_l4_gpus']}`× L4)** | "
                f"`{eco['observed_avoidance_rate'] * 100:.1f}%` (`{eco['observed_avoidance_count']}/{rel['total_requests']}`) | "
                f"`{_fmt_usd(eco['hybrid_monthly_usd'], suffix='/mo')}` (`{_fmt_usd(eco['herb_gpu_monthly_usd'])}` GPU + escalated API) | "
                f"**`{_fmt_usd(eco['net_monthly_savings_usd'], suffix='/mo')}`** (`{eco['net_savings_pct']:.1f}%`) · "
                f"**`{_fmt_usd(eco['net_annual_savings_usd'], suffix='/yr')}`** | "
                f"`{_fmt_usd(eco['cost_per_1k_requests_usd'], digits=4)}` | "
                f"**`{_fmt_usd(eco['cost_per_1k_correct_workflows_usd'], digits=4)}`**"
                f"{' *(requires labels)*' if eco['cost_per_1k_correct_workflows_usd'] is None else ''} |"
            ),
        ]
    )

    if v["failed_gates"]:
        lines.extend(["", f"- **Failed Pilot Gates:** `{', '.join(v['failed_gates'])}`"])

    return "\n".join(lines) + "\n"


def render_json(report: Mapping[str, Any]) -> str:
    return json.dumps(report, indent=2, sort_keys=False) + "\n"


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Turnkey Enterprise Shadow-Pilot Executive Readout Generator")
    src_group = parser.add_mutually_exclusive_group(required=True)
    src_group.add_argument("--input", help="Path to partner shadow-pilot JSONL log")
    src_group.add_argument("--mock", action="store_true", help="Run built-in deterministic shadow-pilot demo log")
    parser.add_argument("--partner", default="Enterprise Design Partner", help="Partner display name")
    parser.add_argument("--requests-per-day", type=float, default=1_000_000, help="Projected partner daily request volume")
    parser.add_argument(
        "--frontier-model",
        default="claude-sonnet-4",
        choices=[*sorted(FRONTIER_PRESETS), "custom"],
        help="Frontier baseline pricing preset (default: claude-sonnet-4)",
    )
    parser.add_argument("--frontier-input-per-m", type=float, default=None, help="Override frontier input USD per 1M tokens")
    parser.add_argument("--frontier-output-per-m", type=float, default=None, help="Override frontier output USD per 1M tokens")
    parser.add_argument("--fleet-profile", default="full-3-endpoint", choices=sorted(FLEET_ENDPOINT_COUNTS))
    parser.add_argument("--replicas", type=int, default=1, help="L4 replicas per endpoint (default: 1)")
    parser.add_argument("--format", dest="output_format", choices=["markdown", "json", "both"], default="markdown")
    parser.add_argument("--strict", action="store_true", help="Exit non-zero if any pilot gate or no_store check fails")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    try:
        records = build_mock_pilot_records() if args.mock else load_pilot_jsonl(args.input)
        report = generate_pilot_report(
            records,
            partner_name=args.partner,
            requests_per_day=args.requests_per_day,
            frontier_model=args.frontier_model,
            frontier_input_per_m=args.frontier_input_per_m,
            frontier_output_per_m=args.frontier_output_per_m,
            fleet_profile=args.fleet_profile,
            replicas=args.replicas,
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

    if args.strict and report["verdict"]["decision"] != "GO":
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
