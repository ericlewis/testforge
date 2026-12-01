"""Live Benchmark & Wave 1 Latency Scorecard aggregator for TestForge Workbench (`GET /api/benchmarks/scorecard`).

Reads real archived evaluation and live serving receipts from `~/bucket/` (or an injected
`bucket_root` for offline tests) with safe missing-file fallbacks:
  - `perf/live_post_wave1_20261201/*.json` (`latency_wave1`)
  - `eval_harness/router_signal_suite_v114.json` (`router_suite`)
  - `research/multi_image_box_pilot_20261201/pilot2_report.json` (`multi_image_box`)
  - `calibration/mm_v21_evals_crosscheck_20261201/mm_v211_ood_crossgrade.json` (`mm_v211_cal`)
"""

from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _load_json_safe(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except Exception:
        return None


def resolve_bucket_root(explicit: str | Path | None = None) -> Path:
    if explicit is not None:
        return Path(explicit).expanduser()
    override = os.environ.get("TESTFORGE_BUCKET_ROOT", "").strip()
    if override:
        return Path(override).expanduser()
    return Path.home() / "bucket"


def _summarize_perf_file(data: dict[str, Any]) -> dict[str, Any]:
    rows = data.get("results") if isinstance(data.get("results"), list) else []
    suites: list[dict[str, Any]] = []
    by_name: dict[str, dict[str, Any]] = {}
    for row in rows:
        if not isinstance(row, dict):
            continue
        name = str(row.get("name") or row.get("suite") or "unknown")
        e2e = row.get("e2e_ms") or {}
        up = row.get("x_herb_upstream_ms") or {}
        st = row.get("server_timing") or {}
        entry = {
            "name": name,
            "suite": str(row.get("suite") or ""),
            "requests": int(row.get("requests") or 0),
            "ok_count": int(row.get("ok_count") or 0),
            "error_count": int(row.get("error_count") or 0),
            "qps": row.get("qps"),
            "e2e_p50_ms": e2e.get("p50"),
            "e2e_p95_ms": e2e.get("p95"),
            "upstream_p50_ms": up.get("p50"),
            "upstream_min_ms": up.get("min"),
            "parse_p50_ms": (st.get("parse") or {}).get("p50"),
            "parse_max_ms": (st.get("parse") or {}).get("max"),
            "parse_spike_rate": row.get("parse_spike_rate", 0.0),
            "infer_p50_ms": (st.get("infer") or {}).get("p50"),
            "total_p50_ms": (st.get("total") or {}).get("p50"),
        }
        suites.append(entry)
        by_name[name] = entry

    s1 = by_name.get("short_1q_noul") or (suites[0] if suites else {})
    s3 = by_name.get("short_3q_mixed") or (suites[1] if len(suites) > 1 else {})
    return {
        "meta": data.get("meta") if isinstance(data.get("meta"), dict) else {},
        "short_1q_e2e_p50_ms": s1.get("e2e_p50_ms"),
        "short_1q_e2e_p95_ms": s1.get("e2e_p95_ms"),
        "short_3q_e2e_p50_ms": s3.get("e2e_p50_ms"),
        "parse_p50_ms": s1.get("parse_p50_ms"),
        "parse_spike_rate": s1.get("parse_spike_rate", 0.0),
        "infer_p50_ms": s1.get("infer_p50_ms"),
        "upstream_p50_ms": s1.get("upstream_p50_ms"),
        "suites": suites,
    }


def _load_latency_wave1(bucket_root: Path) -> dict[str, Any]:
    perf_dir = bucket_root / "perf" / "live_post_wave1_20261201"
    endpoints: dict[str, Any] = {}
    for slug, fname in (
        ("herb-150m", "herb150m_live_post_wave1.json"),
        ("herb-omni", "omni_live_post_wave1.json"),
    ):
        raw = _load_json_safe(perf_dir / fname)
        if raw is not None:
            endpoints[slug] = _summarize_perf_file(raw)
    return {
        "available": bool(endpoints),
        "source_dir": str(perf_dir),
        "endpoints": endpoints,
    }


def _load_router_suite(bucket_root: Path) -> dict[str, Any]:
    path = bucket_root / "eval_harness" / "router_signal_suite_v114.json"
    raw = _load_json_safe(path)
    if raw is None:
        return {"available": False, "source_path": str(path), "rows": [], "highlights": []}

    results = raw.get("results") if isinstance(raw.get("results"), list) else []
    compact_rows: list[dict[str, Any]] = []
    highlights: list[dict[str, Any]] = []
    total_rows = 0
    for r in results:
        if not isinstance(r, dict):
            continue
        n = int(r.get("n") or 0)
        total_rows += n
        herb_score = r.get("herb_score")
        comps = r.get("competitors") if isinstance(r.get("competitors"), dict) else {}
        comp_scores: dict[str, float | None] = {}
        best_delta: float | None = None
        best_vs: str | None = None
        for cname, cdata in comps.items():
            if not isinstance(cdata, dict):
                continue
            sc = cdata.get("score")
            comp_scores[cname] = round(float(sc), 4) if isinstance(sc, (int, float)) else None
            if isinstance(herb_score, (int, float)) and isinstance(sc, (int, float)):
                delta = float(herb_score) - float(sc)
                if best_delta is None or delta > best_delta:
                    best_delta = delta
                    best_vs = cname
        row_obj = {
            "signal": str(r.get("signal") or ""),
            "split": str(r.get("split") or ""),
            "n": n,
            "metric": str(r.get("metric") or ""),
            "herb_score": round(float(herb_score), 4) if isinstance(herb_score, (int, float)) else None,
            "competitors": comp_scores,
            "best_delta": round(best_delta, 4) if best_delta is not None else None,
            "best_vs": best_vs,
        }
        compact_rows.append(row_obj)
        if best_delta is not None and best_delta >= 0.02:
            highlights.append(row_obj)

    highlights.sort(key=lambda x: float(x.get("best_delta") or 0.0), reverse=True)
    return {
        "available": True,
        "source_path": str(path),
        "model": raw.get("model"),
        "revision": raw.get("revision"),
        "splits_evaluated": len(compact_rows),
        "total_rows": total_rows,
        "signals": raw.get("signals") if isinstance(raw.get("signals"), list) else [],
        "wins_count": len(highlights),
        "highlights": highlights[:12],
        "rows": compact_rows,
    }


def _extract_box_metrics(obj: Any) -> dict[str, Any] | None:
    if not isinstance(obj, dict):
        return None
    metrics = obj.get("sealed_v1_metrics") if isinstance(obj.get("sealed_v1_metrics"), dict) else obj.get("metrics")
    src = metrics if isinstance(metrics, dict) else obj
    if "acc50" not in src and "miou" not in src and "point_acc" not in src:
        return None
    return {
        "acc50": src.get("acc50"),
        "acc75": src.get("acc75"),
        "point_acc": src.get("point_acc"),
        "miou": src.get("miou"),
        "distractor_confusion_rate": src.get("distractor_confusion_rate"),
        "absent_fp_rate": src.get("absent_fp_rate"),
        "conf_mae": src.get("conf_mae"),
        "trainable_params": obj.get("trainable_params"),
    }


def _load_multi_image_box(bucket_root: Path) -> dict[str, Any]:
    path = bucket_root / "research" / "multi_image_box_pilot_20261201" / "pilot2_report.json"
    raw = _load_json_safe(path)
    if raw is None:
        return {"available": False, "source_path": str(path), "arms": {}}

    arms: dict[str, Any] = {}
    zs = raw.get("experiment_1_zeroshot")
    if isinstance(zs, dict):
        for k, v in zs.items():
            parsed = _extract_box_metrics(v)
            if parsed is not None:
                arms[k] = parsed
    v25 = raw.get("experiment_2_v25_pilot")
    canary = None
    if isinstance(v25, dict):
        canary = v25.get("single_image_chart_canary")
        for k in ("v25_cross_ref_rust_spec", "v25_full_adapter"):
            parsed = _extract_box_metrics(v25.get(k))
            if parsed is not None:
                arms[k] = parsed
    return {
        "available": bool(arms),
        "source_path": str(path),
        "arms": arms,
        "single_image_canary": canary,
        "gui_zoom": raw.get("experiment_3_gui_zoom"),
    }


def _load_mm_v211_cal(bucket_root: Path) -> dict[str, Any]:
    path = bucket_root / "calibration" / "mm_v21_evals_crosscheck_20261201" / "mm_v211_ood_crossgrade.json"
    raw = _load_json_safe(path)
    if raw is None:
        return {"available": False, "source_path": str(path), "models": {}}

    models_in = raw.get("models") if isinstance(raw.get("models"), dict) else {}
    models_out: dict[str, Any] = {}
    for mkey, mval in models_in.items():
        if not isinstance(mval, dict):
            continue
        evals_in = mval.get("evals") if isinstance(mval.get("evals"), dict) else {}
        evals_out: dict[str, Any] = {}
        for ename, eval_data in evals_in.items():
            if not isinstance(eval_data, dict):
                continue
            v21 = eval_data.get("v21_prod_inherited_text") or eval_data.get("uncalibrated") or {}
            v211 = eval_data.get("v211_staged") or {}
            evals_out[ename] = {
                "n": v211.get("n") or v21.get("n"),
                "v21_nll": v21.get("nll"),
                "v211_nll": v211.get("nll"),
                "v21_ece": v21.get("ece"),
                "v211_ece": v211.get("ece"),
                "v21_brier": v21.get("brier"),
                "v211_brier": v211.get("brier"),
            }
        models_out[mkey] = {
            "repo": mval.get("repo"),
            "evals": evals_out,
        }
    return {
        "available": bool(models_out),
        "source_path": str(path),
        "timestamp_utc": raw.get("timestamp_utc"),
        "models": models_out,
    }


def build_benchmarks_scorecard(bucket_root: str | Path | None = None) -> dict[str, Any]:
    """Assemble live Wave 1 latency + external benchmark receipts for Workbench View 3."""
    root = resolve_bucket_root(bucket_root)
    return {
        "updated_at": _utc_now_iso(),
        "bucket_root": str(root),
        "latency_wave1": _load_latency_wave1(root),
        "router_suite": _load_router_suite(root),
        "multi_image_box": _load_multi_image_box(root),
        "mm_v211_cal": _load_mm_v211_cal(root),
    }
