#!/usr/bin/env python3
"""Render a Markdown + JSON comparison card: `Cloudflare/clairic-flash` (9B) vs Herb System One.

Reads `@vp-evals`'s `clairic_flash_foil_20261201.json` (autoregressive `xgrammar` extractor)
alongside `Herb-150M` and `Herb-Omni` JSON receipts, normalizing them into a single
schema (`schema_version: "1.0.0"`) for scorecards, `papers/`, and `@vp-devrel` DevEx guides.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

SCHEMA_VERSION = "1.0.0"
DEFAULT_CLAIRIC_PARAMS_M = 9000.0
DEFAULT_HERB_150M_PARAMS_M = 150.0
DEFAULT_HERB_OMNI_PARAMS_M = 340.0
DEFAULT_GPU_HOURLY_USD = 0.80  # Reference single-GPU L4/A10G hourly rate for 1M-req estimates.


@dataclass(frozen=True)
class ComparisonRow:
    """Normalized comparison row shared between JSON output and Markdown table rendering."""

    model_id: str
    display_name: str
    paradigm: str
    params_millions: float | None
    params_label: str
    params_ratio_vs_foil: str
    accuracy: float | None
    accuracy_metric: str
    di03_score: float | None
    p50_ms: float | None
    p95_ms: float | None
    output_tokens: float | int | None
    cost_per_1m_reqs_usd: float | None
    cost_source: str
    source_receipt: str
    status: str


def _load_json(path: Path | None) -> dict[str, Any] | None:
    if path is None or not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _first_float(*vals: Any) -> float | None:
    for v in vals:
        if isinstance(v, (int, float)) and not isinstance(v, bool):
            return float(v)
    return None


def _normalize_accuracy(val: float | None) -> float | None:
    """Accept either [0, 1] fraction or [0, 100] percentage, returning [0, 1] fraction."""
    if val is None:
        return None
    return val / 100.0 if val > 1.0 else val


def _format_params_label(params_m: float | None) -> str:
    if params_m is None:
        return "—"
    if params_m >= 1000.0:
        b = params_m / 1000.0
        return f"{b:.0f}B" if abs(b - round(b)) < 0.05 else f"{b:.1f}B"
    return f"{params_m:.0f}M" if abs(params_m - round(params_m)) < 0.05 else f"{params_m:.1f}M"


def _format_params_ratio(params_m: float | None, foil_params_m: float | None) -> str:
    if params_m is None or foil_params_m is None or params_m <= 0:
        return "—"
    ratio = foil_params_m / params_m
    if abs(ratio - 1.0) < 0.05:
        return "1.0x"
    if ratio > 1.0:
        return f"{ratio:.0f}x smaller" if abs(ratio - round(ratio)) < 0.05 else f"{ratio:.1f}x smaller"
    return f"{1.0 / ratio:.1f}x larger"


def _estimate_cost_per_1m(
    explicit_cost: float | None,
    p50_ms: float | None,
    qps: float | None,
    gpu_hourly_usd: float,
) -> tuple[float | None, str]:
    if explicit_cost is not None:
        return round(explicit_cost, 4), "receipt"
    if qps is not None and qps > 0:
        cost = (1_000_000.0 / (qps * 3600.0)) * gpu_hourly_usd
        return round(cost, 4), "estimated_from_qps"
    if p50_ms is not None and p50_ms > 0:
        cost = (p50_ms / 3_600_000.0) * 1_000_000.0 * gpu_hourly_usd
        return round(cost, 4), "estimated_from_p50"
    return None, "missing"


def _extract_clairic_section(data: dict[str, Any]) -> dict[str, Any]:
    for key in ("clairic_flash", "clairic", "foil", "model_result"):
        sub = data.get(key)
        if isinstance(sub, dict):
            return sub
    models = data.get("models")
    if isinstance(models, dict):
        for k, v in models.items():
            if "clairic" in k.lower() and isinstance(v, dict):
                return v
    return data


def _mean_or_none(vals: list[float]) -> float | None:
    return (sum(vals) / len(vals)) if vals else None


def _extract_clairic_v1_metrics(data: dict[str, Any]) -> tuple[float | None, float | None, float | None, float | None]:
    """Extract (accuracy, p50_ms, p95_ms, output_tokens) from `clairic_flash_foil_v1`."""
    span_sec = data.get("span_eval_sealed_v1")
    if isinstance(span_sec, dict) and span_sec:
        f1s: list[float] = []
        p50s: list[float] = []
        p95s: list[float] = []
        toks: list[float] = []
        for task_val in span_sec.values():
            if not isinstance(task_val, dict):
                continue
            f1 = _first_float(task_val.get("exact_text_f1"), task_val.get("accuracy"))
            p50 = _first_float(task_val.get("median_ms"), task_val.get("p50_ms"))
            p95 = _first_float(task_val.get("p95_ms"))
            tok = _first_float(task_val.get("mean_output_tokens"), task_val.get("output_tokens"))
            if f1 is not None:
                f1s.append(_normalize_accuracy(f1) or 0.0)
            if p50 is not None:
                p50s.append(p50)
            if p95 is not None:
                p95s.append(p95)
            if tok is not None:
                toks.append(tok)
        if f1s or p50s or toks:
            return _mean_or_none(f1s), _mean_or_none(p50s), _mean_or_none(p95s), _mean_or_none(toks)

    demo = data.get("demo_ner_1to1")
    if isinstance(demo, dict):
        usage = demo.get("usage") if isinstance(demo.get("usage"), dict) else {}
        return (
            None,
            _first_float(demo.get("median_ms"), demo.get("p50_ms")),
            _first_float(demo.get("p95_ms")),
            _first_float(usage.get("output_tokens"), demo.get("output_tokens")),
        )
    return None, None, None, None


def _extract_latency(sec: dict[str, Any]) -> tuple[float | None, float | None, float | None]:
    """Extract (p50_ms, p95_ms, qps) from common receipt layouts."""
    lat = sec.get("latency_ms") or sec.get("e2e_ms") or sec.get("infer_ms") or sec.get("total_ms") or {}
    if not isinstance(lat, dict):
        lat = {}
    base_off = sec.get("base_off_adapter") if isinstance(sec.get("base_off_adapter"), dict) else {}
    span_sec = sec.get("span") if isinstance(sec.get("span"), dict) else {}
    span_pii = span_sec.get("span_pii") if isinstance(span_sec.get("span_pii"), dict) else {}
    rv = sec.get("realworld_vision_demo") if isinstance(sec.get("realworld_vision_demo"), dict) else {}
    p50 = _first_float(
        sec.get("p50_ms"),
        sec.get("median_ms"),
        sec.get("latency_p50_ms"),
        lat.get("p50"),
        rv.get("median_ms"),
        (span_pii.get("infer_ms") or {}).get("p50") if isinstance(span_pii.get("infer_ms"), dict) else None,
        (base_off.get("e2e_ms") or {}).get("p50") if isinstance(base_off.get("e2e_ms"), dict) else None,
        (base_off.get("infer_ms") or {}).get("p50") if isinstance(base_off.get("infer_ms"), dict) else None,
    )
    p95 = _first_float(
        sec.get("p95_ms"),
        sec.get("latency_p95_ms"),
        lat.get("p95"),
        rv.get("p95_ms"),
        (span_pii.get("infer_ms") or {}).get("p95") if isinstance(span_pii.get("infer_ms"), dict) else None,
        (base_off.get("e2e_ms") or {}).get("p95") if isinstance(base_off.get("e2e_ms"), dict) else None,
        (base_off.get("infer_ms") or {}).get("p95") if isinstance(base_off.get("infer_ms"), dict) else None,
    )
    qps = _first_float(sec.get("qps"), sec.get("throughput_rps"), lat.get("qps"))
    return p50, p95, qps


def _extract_accuracy(sec: dict[str, Any]) -> float | None:
    overall = sec.get("overall") or sec.get("entity_other_v1_overall") or {}
    if not isinstance(overall, dict):
        overall = {}
    cand = sec.get("candidate") if isinstance(sec.get("candidate"), dict) else {}
    rv = sec.get("realworld_vision_demo") if isinstance(sec.get("realworld_vision_demo"), dict) else {}
    raw = _first_float(
        sec.get("accuracy"),
        sec.get("acc"),
        sec.get("exact_match"),
        sec.get("exact_text_f1"),
        sec.get("schema_accuracy"),
        sec.get("real_acc"),
        cand.get("real_acc"),
        rv.get("real_acc"),
        overall.get("accuracy"),
    )
    return _normalize_accuracy(raw)


def _extract_di03_score(data: dict[str, Any] | None) -> float | None:
    if not isinstance(data, dict):
        return None
    raw = _first_float(
        data.get("decision_index"),
        (data.get("scores") or {}).get("balanced_skill") if isinstance(data.get("scores"), dict) else None,
    )
    return round(raw, 2) if raw is not None else None


def _extract_herb_span_f1(span_data: list[dict[str, Any]] | dict[str, Any] | None) -> float | None:
    """Extract mean 3-mode sealed span exact_f1 from `span_lora_v1` report(s)."""
    if not span_data:
        return None
    if isinstance(span_data, dict):
        reports = [span_data]
    else:
        reports = [r for r in span_data if isinstance(r, dict)]

    f1s: list[float] = []
    for rep in reports:
        sealed = rep.get("sealed_eval")
        if isinstance(sealed, dict) and sealed:
            direct_f1 = _first_float(sealed.get("exact_f1"), sealed.get("exact_text_f1"))
            if direct_f1 is not None:
                f1s.append(_normalize_accuracy(direct_f1) or 0.0)
                continue
            mode = rep.get("mode")
            if isinstance(mode, str) and isinstance(sealed.get(mode), dict):
                f1 = _first_float(sealed[mode].get("exact_f1"), sealed[mode].get("exact_text_f1"))
                if f1 is not None:
                    f1s.append(_normalize_accuracy(f1) or 0.0)
                continue
            adapter_path = str(rep.get("adapter_path") or "")
            matched = False
            for m in ("pii", "ner", "hallucination"):
                if f"span_{m}" in adapter_path and isinstance(sealed.get(m), dict):
                    f1 = _first_float(sealed[m].get("exact_f1"), sealed[m].get("exact_text_f1"))
                    if f1 is not None:
                        f1s.append(_normalize_accuracy(f1) or 0.0)
                    matched = True
                    break
            if matched:
                continue
            for val in sealed.values():
                if isinstance(val, dict):
                    f1 = _first_float(val.get("exact_f1"), val.get("exact_text_f1"))
                    if f1 is not None:
                        f1s.append(_normalize_accuracy(f1) or 0.0)
            continue

        for val in rep.values():
            if isinstance(val, dict):
                f1 = _first_float(val.get("exact_f1"), val.get("exact_text_f1"))
                if f1 is not None:
                    f1s.append(_normalize_accuracy(f1) or 0.0)

    return _mean_or_none(f1s)


def _build_clairic_row(
    clairic_data: dict[str, Any] | None,
    source_name: str,
    gpu_hourly_usd: float,
) -> ComparisonRow:
    if clairic_data is None:
        return ComparisonRow(
            model_id="Cloudflare/clairic-flash",
            display_name="`Cloudflare/clairic-flash` (9B `xgrammar`)",
            paradigm="Autoregressive (`xgrammar`)",
            params_millions=DEFAULT_CLAIRIC_PARAMS_M,
            params_label="9B",
            params_ratio_vs_foil="1.0x",
            accuracy=None,
            accuracy_metric="3-Mode Span F1",
            di03_score=None,
            p50_ms=None,
            p95_ms=None,
            output_tokens=None,
            cost_per_1m_reqs_usd=None,
            cost_source="pending",
            source_receipt=source_name,
            status="pending",
        )

    sec = _extract_clairic_section(clairic_data)
    params_m = _first_float(
        sec.get("params_millions"),
        sec.get("params_m"),
        clairic_data.get("params_millions"),
    )
    if params_m is None:
        params_b = _first_float(sec.get("params_b"), clairic_data.get("params_b"))
        params_m = params_b * 1000.0 if params_b is not None else DEFAULT_CLAIRIC_PARAMS_M

    v1_acc, v1_p50, v1_p95, v1_toks = _extract_clairic_v1_metrics(clairic_data)

    acc = _first_float(v1_acc, _extract_accuracy(sec), _extract_accuracy(clairic_data))

    p50, p95, qps = _extract_latency(sec)
    if p50 is None and p95 is None:
        p50, p95, qps = _extract_latency(clairic_data)
    p50 = _first_float(v1_p50, p50)
    p95 = _first_float(v1_p95, p95)

    usage = sec.get("usage") if isinstance(sec.get("usage"), dict) else {}
    out_toks = _first_float(
        v1_toks,
        sec.get("output_tokens"),
        sec.get("mean_output_tokens"),
        sec.get("avg_output_tokens"),
        usage.get("output_tokens"),
        clairic_data.get("output_tokens"),
        clairic_data.get("mean_output_tokens"),
    )

    explicit_cost = _first_float(
        sec.get("cost_per_1m_reqs_usd"),
        sec.get("cost_per_1m_usd"),
        sec.get("cost_per_1m"),
        clairic_data.get("cost_per_1m_reqs_usd"),
    )
    cost, cost_src = _estimate_cost_per_1m(explicit_cost, p50, qps, gpu_hourly_usd)

    return ComparisonRow(
        model_id=str(sec.get("model_id") or clairic_data.get("model") or "Cloudflare/clairic-flash"),
        display_name="`Cloudflare/clairic-flash` (9B `xgrammar`)",
        paradigm="Autoregressive (`xgrammar`)",
        params_millions=params_m,
        params_label=_format_params_label(params_m),
        params_ratio_vs_foil="1.0x",
        accuracy=acc,
        accuracy_metric="3-Mode Span F1" if v1_acc is not None else "Accuracy",
        di03_score=None,
        p50_ms=p50,
        p95_ms=p95,
        output_tokens=round(out_toks, 1) if out_toks is not None else None,
        cost_per_1m_reqs_usd=cost,
        cost_source=cost_src,
        source_receipt=source_name,
        status="ready",
    )


def _select_herb_latency(
    perf_data: dict[str, Any] | None,
    receipt_data: dict[str, Any] | None,
) -> tuple[float | None, float | None, float | None]:
    """Select (p50_ms, p95_ms, qps) from a single consistent receipt (never mix p50/p95 sources)."""
    p_p50, p_p95, p_qps = _extract_latency(perf_data) if isinstance(perf_data, dict) else (None, None, None)
    r_p50, r_p95, r_qps = _extract_latency(receipt_data) if isinstance(receipt_data, dict) else (None, None, None)
    if p_p50 is not None and p_p95 is not None:
        return p_p50, p_p95, p_qps
    if r_p50 is not None and r_p95 is not None:
        return r_p50, r_p95, r_qps
    if p_p50 is not None or p_p95 is not None:
        return p_p50, p_p95, p_qps
    return r_p50, r_p95, r_qps


def _build_herb_row(
    *,
    model_id: str,
    display_name: str,
    default_params_m: float,
    foil_params_m: float,
    receipt_data: dict[str, Any] | None,
    perf_data: dict[str, Any] | None,
    span_data: list[dict[str, Any]] | dict[str, Any] | None = None,
    di03_data: dict[str, Any] | None = None,
    default_accuracy_metric: str = "3-Mode Span F1",
    source_name: str,
    gpu_hourly_usd: float,
) -> ComparisonRow:
    merged: dict[str, Any] = {}
    if isinstance(di03_data, dict):
        merged.update(di03_data)
    if isinstance(perf_data, dict):
        merged.update(perf_data)
    if isinstance(receipt_data, dict):
        merged.update(receipt_data)

    span_acc = _extract_herb_span_f1(span_data)
    di03_score = _extract_di03_score(di03_data or receipt_data)

    if not merged and span_acc is None:
        return ComparisonRow(
            model_id=model_id,
            display_name=display_name,
            paradigm="System One (0-tok)",
            params_millions=default_params_m,
            params_label=_format_params_label(default_params_m),
            params_ratio_vs_foil=_format_params_ratio(default_params_m, foil_params_m),
            accuracy=None,
            accuracy_metric=default_accuracy_metric,
            di03_score=di03_score,
            p50_ms=None,
            p95_ms=None,
            output_tokens=0,
            cost_per_1m_reqs_usd=None,
            cost_source="pending",
            source_receipt=source_name,
            status="pending",
        )

    params_m = _first_float(merged.get("params_millions"), merged.get("params_m")) or default_params_m
    acc = span_acc if span_acc is not None else (_extract_accuracy(receipt_data) if isinstance(receipt_data, dict) else None)
    if acc is None and span_acc is None:
        acc = _extract_accuracy(merged)
    accuracy_metric = "3-Mode Span F1" if span_acc is not None else default_accuracy_metric

    p50, p95, qps = _select_herb_latency(perf_data, receipt_data)

    explicit_cost = _first_float(
        merged.get("cost_per_1m_reqs_usd"),
        merged.get("cost_per_1m_usd"),
        merged.get("cost_per_1m"),
    )
    cost, cost_src = _estimate_cost_per_1m(explicit_cost, p50, qps, gpu_hourly_usd)

    return ComparisonRow(
        model_id=model_id,
        display_name=display_name,
        paradigm="System One (0-tok)",
        params_millions=params_m,
        params_label=_format_params_label(params_m),
        params_ratio_vs_foil=_format_params_ratio(params_m, foil_params_m),
        accuracy=acc,
        accuracy_metric=accuracy_metric,
        di03_score=di03_score,
        p50_ms=p50,
        p95_ms=p95,
        output_tokens=0,  # System One endpoints never emit autoregressive output tokens.
        cost_per_1m_reqs_usd=cost,
        cost_source=cost_src,
        source_receipt=source_name,
        status="ready",
    )


def build_comparison_card(
    *,
    clairic_data: dict[str, Any] | None,
    herb150m_data: dict[str, Any] | None = None,
    herb_omni_data: dict[str, Any] | None = None,
    herb150m_perf_data: dict[str, Any] | None = None,
    herb_omni_perf_data: dict[str, Any] | None = None,
    herb150m_span_data: list[dict[str, Any]] | dict[str, Any] | None = None,
    herb150m_di03_data: dict[str, Any] | None = None,
    clairic_source: str = "clairic_flash_foil_20261201.json",
    herb150m_source: str = "herb150m_receipt.json",
    herb_omni_source: str = "herb_omni_receipt.json",
    clairic_gpu_hourly_usd: float = DEFAULT_GPU_HOURLY_USD,
    herb_gpu_hourly_usd: float = DEFAULT_GPU_HOURLY_USD,
) -> dict[str, Any]:
    """Build the normalized JSON comparison payload for `clairic-flash` vs Herb models."""
    clairic_row = _build_clairic_row(clairic_data, clairic_source, clairic_gpu_hourly_usd)
    foil_params = clairic_row.params_millions or DEFAULT_CLAIRIC_PARAMS_M

    herb150m_row = _build_herb_row(
        model_id="ericlewis/herb-150m",
        display_name="**`Herb-150M`** (System One)",
        default_params_m=DEFAULT_HERB_150M_PARAMS_M,
        foil_params_m=foil_params,
        receipt_data=herb150m_data,
        perf_data=herb150m_perf_data,
        span_data=herb150m_span_data,
        di03_data=herb150m_di03_data,
        default_accuracy_metric="3-Mode Span F1",
        source_name=herb150m_source,
        gpu_hourly_usd=herb_gpu_hourly_usd,
    )
    herb_omni_row = _build_herb_row(
        model_id="ericlewis/herb-omni",
        display_name="**`Herb-Omni`** (System One)",
        default_params_m=DEFAULT_HERB_OMNI_PARAMS_M,
        foil_params_m=foil_params,
        receipt_data=herb_omni_data,
        perf_data=herb_omni_perf_data,
        default_accuracy_metric="Real-World Vision Acc",
        source_name=herb_omni_source,
        gpu_hourly_usd=herb_gpu_hourly_usd,
    )

    rows = [clairic_row, herb150m_row, herb_omni_row]

    p50_speedup: str | None = None
    if clairic_row.p50_ms and herb150m_row.p50_ms and herb150m_row.p50_ms > 0:
        p50_speedup = f"{clairic_row.p50_ms / herb150m_row.p50_ms:.1f}x"

    cost_reduction: str | None = None
    if (
        clairic_row.cost_per_1m_reqs_usd
        and herb150m_row.cost_per_1m_reqs_usd
        and herb150m_row.cost_per_1m_reqs_usd > 0
    ):
        cost_reduction = f"{clairic_row.cost_per_1m_reqs_usd / herb150m_row.cost_per_1m_reqs_usd:.1f}x"

    span_f1_delta_pp: float | None = None
    if (
        clairic_row.accuracy is not None
        and herb150m_row.accuracy is not None
        and clairic_row.accuracy_metric == "3-Mode Span F1"
        and herb150m_row.accuracy_metric == "3-Mode Span F1"
    ):
        span_f1_delta_pp = round((herb150m_row.accuracy - clairic_row.accuracy) * 100.0, 2)

    return {
        "schema_version": SCHEMA_VERSION,
        "title": "System One vs Autoregressive Extractor: Herb vs Cloudflare/clairic-flash (9B)",
        "foil_model": clairic_row.model_id,
        "rows": [asdict(r) for r in rows],
        "summary": {
            "herb150m_params_reduction": herb150m_row.params_ratio_vs_foil,
            "herb_omni_params_reduction": herb_omni_row.params_ratio_vs_foil,
            "herb150m_p50_speedup": p50_speedup,
            "herb150m_cost_reduction": cost_reduction,
            "herb150m_span_f1_delta_pp": span_f1_delta_pp,
            "herb150m_di03_score": herb150m_row.di03_score,
            "herb_output_tokens": 0,
            "clairic_output_tokens": clairic_row.output_tokens,
        },
    }


def _fmt_pct(val: float | None) -> str:
    return "—" if val is None else f"{val * 100.0:.2f}%"


def _fmt_ms(val: float | None) -> str:
    return "—" if val is None else f"{val:.2f}"


def _fmt_cost(val: float | None) -> str:
    return "—" if val is None else f"${val:.2f}"


def _fmt_toks(val: float | int | None) -> str:
    if val is None:
        return "—"
    if isinstance(val, int) or abs(float(val) - round(float(val))) < 0.05:
        return f"`{int(round(float(val)))}`"
    return f"`{float(val):.1f}`"


def render_markdown(card: dict[str, Any]) -> str:
    """Render the normalized comparison payload into a clean Markdown card."""
    lines = [
        f"# {card['title']}",
        "",
        "| Model | Paradigm | Params | 3-Mode Span F1 | DI 0.3 | p50 (ms) | p95 (ms) | Output Tokens | Cost / 1M Reqs | Source |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |",
    ]
    for r in card.get("rows") or []:
        params_cell = f"`{r['params_label']}` (`{r['params_ratio_vs_foil']}`)" if r.get("params_label") != "—" else "—"
        acc_str = _fmt_pct(r.get("accuracy"))
        if r.get("accuracy") is not None and r.get("accuracy_metric") == "Real-World Vision Acc":
            acc_str = f"{acc_str} (Vision)"
        di03_val = r.get("di03_score")
        di03_str = f"{float(di03_val):.2f}" if di03_val is not None else "—"
        lines.append(
            f"| {r['display_name']} | {r['paradigm']} | {params_cell} | {acc_str} | {di03_str} | "
            f"{_fmt_ms(r.get('p50_ms'))} | {_fmt_ms(r.get('p95_ms'))} | {_fmt_toks(r.get('output_tokens'))} | "
            f"{_fmt_cost(r.get('cost_per_1m_reqs_usd'))} | `{r['source_receipt']}` |"
        )
    summary = card.get("summary") or {}
    highlights = []
    if summary.get("herb150m_params_reduction"):
        highlights.append(f"**Params:** `{summary['herb150m_params_reduction']}`")
    if summary.get("herb150m_span_f1_delta_pp") is not None:
        highlights.append(f"**3-Mode Span F1 Δ:** `{summary['herb150m_span_f1_delta_pp']:+.2f} pp`")
    if summary.get("herb150m_di03_score") is not None:
        highlights.append(f"**Official DI 0.3:** `{float(summary['herb150m_di03_score']):.2f}`")
    if summary.get("herb150m_p50_speedup"):
        highlights.append(f"**p50 Speedup:** `{summary['herb150m_p50_speedup']}`")
    if summary.get("herb150m_cost_reduction"):
        highlights.append(f"**Cost Reduction:** `{summary['herb150m_cost_reduction']}`")
    highlights.append("**Herb `output_tokens`:** `0` (vs autoregressive `N`)")
    lines.extend(["", "> " + " · ".join(highlights), ""])
    return "\n".join(lines)


def _resolve_default_paths(
    bucket_dir: Path,
) -> tuple[Path, Path | None, Path | None, Path | None, Path | None, list[Path], Path | None]:
    clairic = bucket_dir / "eval_harness" / "clairic_flash_foil_20261201.json"
    herb150m = bucket_dir / "eval_harness" / "herb150m_clairic_foil_20261201.json"
    if not herb150m.is_file():
        herb150m = None
    herb_omni = bucket_dir / "eval_harness" / "herb_omni_clairic_foil_20261201.json"
    herb150m_perf = bucket_dir / "perf" / "live_adapters_20261201" / "live_l4_wave5_sub5ms_span_and_router_herb_sha_5909b25.json"
    if not herb150m_perf.is_file():
        herb150m_perf = bucket_dir / "perf" / "live_adapters_20261201" / "live_l4_track2_router_and_span_herb_sha_1f3163d.json"
    if not herb150m_perf.is_file():
        herb150m_perf = bucket_dir / "perf" / "track2_router_lora_20261201" / "blossom_router_and_span_premerged_receipt.json"
    herb_omni_perf = bucket_dir / "perf" / "live_post_wave1_20261201" / "omni_v211_summary.json"
    span_dir = bucket_dir / "research" / "span_lora_v1"
    span_reports = [span_dir / f"span_{m}_report.json" for m in ("pii", "ner", "hallucination") if (span_dir / f"span_{m}_report.json").is_file()]
    di03_scores = bucket_dir / "decision_index_submissions" / "herb150m_v114" / "scores.json"
    return clairic, herb150m, herb_omni, herb150m_perf, herb_omni_perf, span_reports, di03_scores


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--bucket-dir", type=Path, default=Path.home() / "bucket")
    p.add_argument("--clairic-json", type=Path, default=None)
    p.add_argument("--herb150m-json", type=Path, default=None)
    p.add_argument("--herb-omni-json", type=Path, default=None)
    p.add_argument("--herb150m-perf-json", type=Path, default=None)
    p.add_argument("--herb-omni-perf-json", type=Path, default=None)
    p.add_argument("--herb150m-span-json", type=Path, nargs="*", default=None)
    p.add_argument("--herb150m-di03-json", type=Path, default=None)
    p.add_argument("--out-md", type=Path, default=Path("docs/CLAIRIC_VS_HERB_CARD.md"))
    p.add_argument("--out-json", type=Path, default=Path("docs/CLAIRIC_VS_HERB_CARD.json"))
    p.add_argument("--clairic-gpu-usd-hr", type=float, default=DEFAULT_GPU_HOURLY_USD)
    p.add_argument("--herb-gpu-usd-hr", type=float, default=DEFAULT_GPU_HOURLY_USD)
    p.add_argument("--allow-pending", action="store_true", help="Render pending placeholders if clairic JSON is missing.")
    args = p.parse_args(argv)

    def_c, def_h150, def_homni, def_h150_perf, def_homni_perf, def_span_reports, def_di03 = _resolve_default_paths(
        args.bucket_dir
    )
    c_path = args.clairic_json or def_c
    if not c_path.is_file() and not args.allow_pending:
        raise FileNotFoundError(f"Missing clairic foil receipt: {c_path} (pass --allow-pending to render placeholder)")

    h150_path = args.herb150m_json or def_h150
    homni_path = args.herb_omni_json or def_homni
    h150_perf_path = args.herb150m_perf_json or def_h150_perf
    homni_perf_path = args.herb_omni_perf_json or def_homni_perf
    span_paths = args.herb150m_span_json if args.herb150m_span_json is not None else def_span_reports
    span_data = [d for p_item in span_paths if (d := _load_json(p_item)) is not None]
    di03_path = args.herb150m_di03_json or def_di03

    h150_sources: list[str] = []
    if span_data:
        h150_sources.append("span_lora_v1 (pii/ner/hallucination)")
    if h150_path and h150_path.is_file():
        h150_sources.append(h150_path.name)
    if h150_perf_path and h150_perf_path.is_file():
        h150_sources.append(h150_perf_path.name)

    card = build_comparison_card(
        clairic_data=_load_json(c_path),
        herb150m_data=_load_json(h150_path),
        herb_omni_data=_load_json(homni_path),
        herb150m_perf_data=_load_json(h150_perf_path),
        herb_omni_perf_data=_load_json(homni_perf_path),
        herb150m_span_data=span_data or None,
        herb150m_di03_data=_load_json(di03_path),
        clairic_source=c_path.name,
        herb150m_source=" + ".join(h150_sources) if h150_sources else "herb150m_receipt.json",
        herb_omni_source=homni_path.name if homni_path else "herb_omni_receipt.json",
        clairic_gpu_hourly_usd=args.clairic_gpu_usd_hr,
        herb_gpu_hourly_usd=args.herb_gpu_usd_hr,
    )
    md = render_markdown(card)

    args.out_md.parent.mkdir(parents=True, exist_ok=True)
    args.out_md.write_text(md, encoding="utf-8")
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(card, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {args.out_md} ({len(md)} bytes) and {args.out_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
