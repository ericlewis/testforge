#!/usr/bin/env python3
"""Read-only FinOps & Research Efficiency Ledger (`finops_ledger_v1`).

Tracks:
1. Observed live provider rates (Vast.ai GPU clusters, HF Inference Endpoints,
   DGX Sparks) strictly separated from quoted steady-state infrastructure rates
   (`$2.47/hr` = `$59.28/day` / `$1,778.40/30d`).
2. Cost per Certified Capability Improvement (`$/cert-gate` and `$/pp`) computed
   from verified HF Bucket JSON receipts and recorded run durations/rates,
   explicitly distinguishing settled invoices, `$0/hr` Spark runs, and estimates.
3. Retained HF Bucket storage (`GiB`) per research campaign / bucket area.

Outputs machine-readable JSON (`finops_ledger_v1`) and Markdown tables ready for
Linear Control Tower or Ops Dashboard reporting.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import threading
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence

_REPO_ROOT = Path(__file__).resolve().parent.parent
_SRC_DIR = _REPO_ROOT / "src"
for _p in (str(_REPO_ROOT), str(_SRC_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

GIB_BYTES = 1024**3
HOURS_PER_DAY = 24.0
DAYS_PER_MONTH = 30.0

DEFAULT_HF_BUCKET = "ericlewis/tern-decisions-master-v20-bucket"
DEFAULT_HF_NAMESPACE = "ericlewis"
DEFAULT_HF_ENDPOINT_NAMES: tuple[str, ...] = (
    "herb-150m-rs",
    "herb-omni",
    "herb-380m-rs",
    "herb-omni-v3-rs",
)

# Strictly hands-off fleet boundaries (see AGENTS.md).
HANDS_OFF_VAST_TOKENS: tuple[str, ...] = ("kfih4amf4z50hf",)
HANDS_OFF_HOST_SUBSTRINGS: tuple[str, ...] = ("bolt",)
ACTIVE_VAST_STATUSES: frozenset[str] = frozenset({"running", "loading", "created", "starting"})

HF_INSTANCE_DPH: dict[str, float] = {
    "nvidia-t4": 0.50,
    "nvidia-l4": 0.80,
    "nvidia-l40s": 1.80,
    "nvidia-a10g": 1.00,
    "nvidia-a100": 2.50,
    "nvidia-h100": 4.50,
}

DEFAULT_QUOTED_STEADY_STATE: dict[str, dict[str, Any]] = {
    "hf_endpoints": {
        "label": "HF Inference Endpoints (3x nvidia-l4 always-on: herb-150m-rs, herb-380m-rs, herb-omni-v3-rs; herb-omni paused)",
        "dph": 2.40,
        "basis": "quoted_catalog_dph",
        "details": {
            "active_replicas": 3,
            "unit_dph": 0.80,
            "paused_endpoints": ["herb-omni"],
        },
    },
    "gcp_hub": {
        "label": "GCP Control Hub (testforge-hub e2-standard-2)",
        "dph": 0.07,
        "basis": "quoted_fixed_infra",
        "details": {"machine_type": "e2-standard-2", "region": "us-east4-b"},
    },
    "vast_clusters": {
        "label": "Vast.ai Temporary Training Clusters",
        "dph": 0.00,
        "basis": "quoted_idle",
        "details": {"always_on_clusters": 0},
    },
    "dgx_sparks": {
        "label": "DGX Spark GB10 Fleet (7 non-reserved owned nodes)",
        "dph": 0.00,
        "basis": "owned_zero_marginal",
        "details": {"marginal_cloud_rate": 0.0},
    },
}

DEFAULT_VAST_GUARDRAILS: dict[str, Any] = {
    "max_cluster_dph": 18.0,
    "max_fleet_dph": 45.0,
    "max_clusters": 4,
}

_GROUPED_SUBDIR_PREFIXES: frozenset[str] = frozenset(
    {
        "research",
        "ablation_20261129",
        "releases",
        "decision_index_submissions",
        "perf",
        "r1_vl_archive_20261130",
        "r3_omni_archive_20261130",
    }
)

_SKIP_BUCKET_PREFIXES: tuple[str, ...] = (".git/", "ops/_")

_SECRET_REDACT_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\bhf_[A-Za-z0-9]{10,}\b"),
    re.compile(r"\blin_api_[A-Za-z0-9]{10,}\b"),
    re.compile(r"\bsk-(?:ant-|proj-)?[A-Za-z0-9_-]{16,}\b"),
    re.compile(r"\b(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{20,}\b"),
    re.compile(r"\bBearer\s+[A-Za-z0-9._~+/=-]{8,}\b", re.IGNORECASE),
    re.compile(r"(?:VAST_API_KEY|HF_TOKEN|HUB_BRIDGE_TOKEN|HIVE_STATUS_TOKEN)\s*=\s*\S+", re.IGNORECASE),
)

VastListFn = Callable[[], list[dict[str, Any]]]
HfEndpointsFn = Callable[[], list[dict[str, Any]]]
OpsClaimsFn = Callable[[], list[dict[str, Any]]]
BucketObjectsFn = Callable[[], list["StorageObject"]]


@dataclass(frozen=True)
class StorageObject:
    """Single object entry in an HF Bucket or local storage snapshot."""

    path: str
    size_bytes: int


def utc_now_iso() -> str:
    """Return current UTC timestamp in ISO-8601 seconds format."""
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _scrub(text: str, max_len: int = 240) -> str:
    cleaned = text
    for pat in _SECRET_REDACT_PATTERNS:
        cleaned = pat.sub("[REDACTED]", cleaned)
    cleaned = " ".join(cleaned.split())
    if len(cleaned) > max_len:
        return cleaned[: max_len - 1].rstrip() + "..."
    return cleaned


def _safe_float(val: Any) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    try:
        return float(val)
    except (TypeError, ValueError):
        return None


def _safe_int(val: Any) -> int | None:
    if val is None or isinstance(val, bool):
        return None
    try:
        return int(val)
    except (TypeError, ValueError):
        return None


def annualize_dph(dph: float | None) -> dict[str, float | None]:
    """Convert an hourly USD rate into `{dph_usd, daily_usd, monthly_30d_usd}`."""
    if dph is None:
        return {"dph_usd": None, "daily_usd": None, "monthly_30d_usd": None}
    hourly = float(dph)
    return {
        "dph_usd": round(hourly, 4),
        "daily_usd": round(hourly * HOURS_PER_DAY, 2),
        "monthly_30d_usd": round(hourly * HOURS_PER_DAY * DAYS_PER_MONTH, 2),
    }


def _is_hands_off_vast(inst: Mapping[str, Any]) -> bool:
    haystack = f"{inst.get('id', '')} {inst.get('label', '')}".lower()
    return any(tok in haystack for tok in HANDS_OFF_VAST_TOKENS)


def _is_hands_off_host(name: str) -> bool:
    low = name.strip().lower()
    return any(sub in low for sub in HANDS_OFF_HOST_SUBSTRINGS)


def build_quoted_steady_state(override: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Build the canonical quoted steady-state FinOps breakdown (never conflated with live polls)."""
    source = override if override is not None else DEFAULT_QUOTED_STEADY_STATE
    components_src = source.get("components", source) if "components" in source else source
    components: dict[str, dict[str, Any]] = {}
    total_dph = 0.0
    for key, raw in components_src.items():
        if not isinstance(raw, Mapping):
            continue
        dph = float(raw.get("dph", raw.get("dph_usd", 0.0)) or 0.0)
        total_dph += dph
        rates = annualize_dph(dph)
        components[str(key)] = {
            "label": str(raw.get("label") or key),
            "basis": str(raw.get("basis") or "quoted"),
            "rate_kind": "quoted_steady_state",
            **rates,
            "details": dict(raw.get("details") or {}),
        }
    totals = annualize_dph(total_dph)
    return {
        "rate_kind": "quoted_steady_state",
        "basis": str(source.get("basis") or "quoted_reference_catalog"),
        **totals,
        "components": components,
    }


def _default_list_vast() -> list[dict[str, Any]]:
    from testforge.box.vast_fleet import list_instances

    return list_instances()


def _default_list_hf_endpoints(
    endpoint_names: Sequence[str] = DEFAULT_HF_ENDPOINT_NAMES,
    namespace: str = DEFAULT_HF_NAMESPACE,
) -> list[dict[str, Any]]:
    from huggingface_hub import get_inference_endpoint
    from huggingface_hub.errors import HfHubHTTPError

    out: list[dict[str, Any]] = []
    for name in endpoint_names:
        try:
            ep = get_inference_endpoint(name=name, namespace=namespace)
        except HfHubHTTPError as exc:
            status_code = getattr(getattr(exc, "response", None), "status_code", None)
            if status_code == 404:
                out.append({"name": name, "status": "not_found", "instance_type": "", "min_replica": 0, "max_replica": 0, "ready_replica": 0})
                continue
            raise
        raw = getattr(ep, "raw", {}) or {}
        compute = raw.get("compute", {}) if isinstance(raw, dict) else {}
        scaling = compute.get("scaling", {}) if isinstance(compute, dict) else {}
        model = raw.get("model", {}) if isinstance(raw, dict) else {}
        status_obj = raw.get("status", {}) if isinstance(raw, dict) else {}
        out.append(
            {
                "name": name,
                "status": str(status_obj.get("state") or getattr(ep, "status", "unknown")),
                "model": str(model.get("repository") or ""),
                "instance_type": str(compute.get("instanceType") or ""),
                "instance_size": str(compute.get("instanceSize") or ""),
                "min_replica": int(scaling.get("minReplica") or 0),
                "max_replica": int(scaling.get("maxReplica") or 0),
                "ready_replica": int(status_obj.get("readyReplica") or 0),
            }
        )
    return out


def _default_read_ops_claims() -> list[dict[str, Any]]:
    import scripts.ops_board as ops_board

    ops_dir = ops_board.resolve_ops_dir()
    claims_dir, _ = ops_board._ensure_layout(ops_dir)
    return ops_board._read_json_dir(claims_dir)


def _observe_vast(vast_fn: VastListFn | None, *, allow_live: bool) -> dict[str, Any]:
    if vast_fn is None and not allow_live:
        return {
            "provider": "vast",
            "status": "skipped",
            "rate_kind": "observed_provider_api",
            "observed_dph": None,
            "active_instances": 0,
            "total_instances": 0,
            "instances": [],
            "guardrails": dict(DEFAULT_VAST_GUARDRAILS),
            "error": "live queries disabled (--no-live)",
        }
    try:
        fn = vast_fn or _default_list_vast
        raw_instances = fn()
    except Exception as exc:
        return {
            "provider": "vast",
            "status": "unavailable",
            "rate_kind": "observed_provider_api",
            "observed_dph": None,
            "active_instances": 0,
            "total_instances": 0,
            "instances": [],
            "guardrails": dict(DEFAULT_VAST_GUARDRAILS),
            "error": _scrub(str(exc)),
        }

    filtered: list[dict[str, Any]] = []
    active_dph = 0.0
    active_count = 0
    for inst in raw_instances:
        if not isinstance(inst, Mapping) or _is_hands_off_vast(inst):
            continue
        status = str(inst.get("actual_status") or inst.get("status") or "unknown").lower()
        dph = float(_safe_float(inst.get("dph_total")) or 0.0)
        is_active = status in ACTIVE_VAST_STATUSES
        if is_active:
            active_dph += dph
            active_count += 1
        filtered.append(
            {
                "id": str(inst.get("id") or ""),
                "label": _scrub(str(inst.get("label") or ""), max_len=64),
                "status": status,
                "active": is_active,
                "gpu_name": str(inst.get("gpu_name") or ""),
                "num_gpus": int(_safe_int(inst.get("num_gpus")) or 0),
                "dph_total": round(dph, 4),
            }
        )

    guardrails = dict(DEFAULT_VAST_GUARDRAILS)
    try:
        from testforge.box.vast_fleet import GuardrailConfig

        cfg = GuardrailConfig.from_env()
        guardrails = {
            "max_cluster_dph": cfg.max_dph,
            "max_fleet_dph": cfg.max_fleet_dph,
            "max_clusters": cfg.max_clusters,
        }
    except Exception:
        pass

    return {
        "provider": "vast",
        "status": "observed",
        "rate_kind": "observed_provider_api",
        **annualize_dph(active_dph),
        "observed_dph": round(active_dph, 4),
        "active_instances": active_count,
        "total_instances": len(filtered),
        "instances": filtered,
        "guardrails": guardrails,
        "note": f"{active_count} active Vast instances observed (${active_dph:.2f}/hr).",
    }


def _observe_hf_endpoints(
    hf_fn: HfEndpointsFn | None,
    *,
    allow_live: bool,
    endpoint_names: Sequence[str],
    namespace: str,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    if hf_fn is None and not allow_live:
        return (
            {
                "provider": "hf_endpoints",
                "status": "skipped",
                "rate_kind": "observed_replicas_catalog_dph",
                "observed_dph": None,
                "running_count": 0,
                "paused_count": 0,
                "endpoints": [],
                "error": "live queries disabled (--no-live)",
            },
            [],
        )
    try:
        fn = hf_fn or (lambda: _default_list_hf_endpoints(endpoint_names=endpoint_names, namespace=namespace))
        raw_endpoints = fn()
    except Exception as exc:
        msg = _scrub(str(exc))
        status = "rate_limited" if "429" in msg or "rate limit" in msg.lower() else "unavailable"
        return (
            {
                "provider": "hf_endpoints",
                "status": status,
                "rate_kind": "observed_replicas_catalog_dph",
                "observed_dph": None,
                "running_count": 0,
                "paused_count": 0,
                "endpoints": [],
                "error": msg,
            },
            [],
        )

    endpoints: list[dict[str, Any]] = []
    total_dph = 0.0
    running_count = 0
    paused_count = 0
    for ep in raw_endpoints:
        if not isinstance(ep, Mapping):
            continue
        name = str(ep.get("name") or "")
        state = str(ep.get("status") or "unknown").lower()
        inst_type = str(ep.get("instance_type") or "")
        min_rep = int(_safe_int(ep.get("min_replica")) or 0)
        ready_rep = int(_safe_int(ep.get("ready_replica")) or 0)
        active_reps = ready_rep if ready_rep > 0 else (min_rep if state == "running" else 0)
        unit_dph = HF_INSTANCE_DPH.get(inst_type, 0.0)
        explicit_est = _safe_float(ep.get("est_dph"))
        est_dph = explicit_est if explicit_est is not None else round(unit_dph * active_reps, 4)
        if state == "running" or active_reps > 0:
            running_count += 1
        elif state in ("paused", "scaledtozero", "scaled_to_zero"):
            paused_count += 1
        total_dph += est_dph
        endpoints.append(
            {
                "name": name,
                "status": state,
                "model": _scrub(str(ep.get("model") or ""), max_len=96),
                "instance_type": inst_type,
                "instance_size": str(ep.get("instance_size") or ""),
                "min_replica": min_rep,
                "max_replica": int(_safe_int(ep.get("max_replica")) or 0),
                "ready_replica": ready_rep,
                "unit_catalog_dph": unit_dph,
                "observed_dph": round(est_dph, 4),
            }
        )

    hints: list[dict[str, Any]] = []
    ep_map = {e["name"]: e for e in endpoints}
    if ep_map.get("herb-omni", {}).get("status") == "running" and ep_map.get("herb-omni-v3-rs", {}).get("status") == "running":
        sav = float(ep_map["herb-omni"].get("observed_dph") or 0.80)
        hints.append(
            {
                "id": "retire-legacy-herb-omni",
                "savings_dph": round(sav, 2),
                "savings_monthly_30d_usd": round(sav * HOURS_PER_DAY * DAYS_PER_MONTH, 2),
                "detail": "herb-omni-v3-rs is active; pausing/retiring legacy herb-omni saves $0.80/hr.",
            }
        )

    return (
        {
            "provider": "hf_endpoints",
            "status": "observed",
            "rate_kind": "observed_replicas_catalog_dph",
            **annualize_dph(total_dph),
            "observed_dph": round(total_dph, 4),
            "running_count": running_count,
            "paused_count": paused_count,
            "endpoints": endpoints,
            "note": (
                f"{running_count} running, {paused_count} paused; hourly cost multiplies "
                "live readyReplica x HF GPU catalog rate."
            ),
        },
        hints,
    )


def _run_bounded(
    fn: Callable[[], Any],
    *,
    timeout_s: float,
    thread_name: str = "finops-bounded",
    stop_evt: threading.Event | None = None,
) -> tuple[str, Any, str | None]:
    """Run a blocking FUSE/API call in a daemon thread bounded by `timeout_s`."""
    state: dict[str, Any] = {"value": None, "error": None}

    def _worker() -> None:
        try:
            state["value"] = fn()
        except Exception as exc:
            state["error"] = _scrub(str(exc))

    t = threading.Thread(target=_worker, name=thread_name, daemon=True)
    t.start()
    t.join(timeout=max(0.05, float(timeout_s)))
    if t.is_alive():
        if stop_evt is not None:
            stop_evt.set()
        return "timeout", None, f"{thread_name} exceeded {timeout_s:.1f}s timeout"
    if state["error"] is not None:
        return "error", None, str(state["error"])
    return "ok", state["value"], None


def _observe_sparks(
    ops_claims_fn: OpsClaimsFn | None,
    *,
    allow_live: bool,
    ops_timeout_s: float = 2.5,
) -> dict[str, Any]:
    claims_list: list[dict[str, Any]] = []
    status = "observed"
    error: str | None = None
    if ops_claims_fn is not None or allow_live:
        fn = ops_claims_fn or _default_read_ops_claims
        run_status, raw_claims, run_err = _run_bounded(
            fn,
            timeout_s=ops_timeout_s,
            thread_name="finops-ops-claims",
        )
        if run_status == "ok":
            for c in raw_claims or []:
                node = str(c.get("node") or "")
                if not node or _is_hands_off_host(node):
                    continue
                claims_list.append(
                    {
                        "node": node,
                        "owner": _scrub(str(c.get("owner") or ""), max_len=48),
                        "note": _scrub(str(c.get("note") or ""), max_len=120),
                    }
                )
        else:
            status = "observed_rate_only"
            error = run_err

    out: dict[str, Any] = {
        "provider": "dgx_sparks",
        "status": status,
        "rate_kind": "owned_zero_marginal",
        **annualize_dph(0.0),
        "observed_dph": 0.0,
        "active_claims": len(claims_list),
        "claims": claims_list,
        "note": "Owned GB10 hardware (`bolt*` strictly excluded); $0.00/hr marginal cloud spend.",
    }
    if error:
        out["claims_error"] = error
    return out


def collect_provider_rates(
    *,
    vast_fn: VastListFn | None = None,
    hf_endpoints_fn: HfEndpointsFn | None = None,
    ops_claims_fn: OpsClaimsFn | None = None,
    allow_live: bool = True,
    endpoint_names: Sequence[str] = DEFAULT_HF_ENDPOINT_NAMES,
    namespace: str = DEFAULT_HF_NAMESPACE,
    steady_state_override: Mapping[str, Any] | None = None,
    observed_gcp_dph: float | None = None,
    ops_timeout_s: float = 2.5,
) -> dict[str, Any]:
    """Collect live provider rates while keeping quoted steady-state rates strictly separate."""
    quoted = build_quoted_steady_state(steady_state_override)
    vast_obs = _observe_vast(vast_fn, allow_live=allow_live)
    hf_obs, hints = _observe_hf_endpoints(
        hf_endpoints_fn,
        allow_live=allow_live,
        endpoint_names=endpoint_names,
        namespace=namespace,
    )
    sparks_obs = _observe_sparks(ops_claims_fn, allow_live=allow_live, ops_timeout_s=ops_timeout_s)

    quoted_gcp_dph = float(
        (quoted["components"].get("gcp_hub") or {}).get("dph_usd") or 0.07
    )
    if observed_gcp_dph is not None:
        gcp_obs: dict[str, Any] = {
            "provider": "gcp_hub",
            "status": "observed",
            "rate_kind": "observed_billing_export",
            **annualize_dph(observed_gcp_dph),
            "observed_dph": round(float(observed_gcp_dph), 4),
            "quoted_reference_dph": quoted_gcp_dph,
        }
    else:
        gcp_obs = {
            "provider": "gcp_hub",
            "status": "not_directly_polled",
            "rate_kind": "unpolled_quoted_reference",
            **annualize_dph(None),
            "observed_dph": None,
            "quoted_reference_dph": quoted_gcp_dph,
            "note": f"GCP Billing API not polled; quoted steady-state uses ${quoted_gcp_dph:.2f}/hr.",
        }

    direct_parts: list[float] = []
    if vast_obs["observed_dph"] is not None:
        direct_parts.append(float(vast_obs["observed_dph"]))
    if hf_obs["observed_dph"] is not None:
        direct_parts.append(float(hf_obs["observed_dph"]))
    if sparks_obs["observed_dph"] is not None:
        direct_parts.append(float(sparks_obs["observed_dph"]))
    if gcp_obs["observed_dph"] is not None:
        direct_parts.append(float(gcp_obs["observed_dph"]))

    fully_observed_compute = (vast_obs["observed_dph"] is not None) and (hf_obs["observed_dph"] is not None)
    observed_direct_dph = round(sum(direct_parts), 4) if fully_observed_compute else None

    effective_dph: float | None = None
    includes_quoted_gcp = False
    if observed_direct_dph is not None:
        if gcp_obs["observed_dph"] is not None:
            effective_dph = observed_direct_dph
        else:
            effective_dph = round(observed_direct_dph + quoted_gcp_dph, 4)
            includes_quoted_gcp = True

    quoted_total_dph = float(quoted["dph_usd"] or 0.0)
    delta_vs_quoted = round(effective_dph - quoted_total_dph, 4) if effective_dph is not None else None

    return {
        "observed": {
            "status": "observed" if fully_observed_compute else "partial",
            "direct_observed_compute": annualize_dph(observed_direct_dph),
            "effective_run_rate": {
                **annualize_dph(effective_dph),
                "includes_quoted_gcp_hub": includes_quoted_gcp,
                "rate_kind": (
                    "observed_plus_quoted_gcp_hub" if includes_quoted_gcp else "fully_observed"
                ),
            },
            "providers": {
                "vast": vast_obs,
                "hf_endpoints": hf_obs,
                "dgx_sparks": sparks_obs,
                "gcp_hub": gcp_obs,
            },
            "optimization_hints": hints,
        },
        "quoted_steady_state": quoted,
        "comparison": {
            "delta_effective_minus_quoted_dph": delta_vs_quoted,
            "vast_guardrails": vast_obs["guardrails"],
        },
    }


def _lookup_dotted(data: Mapping[str, Any], path: str) -> Any:
    cur: Any = data
    for part in path.split("."):
        if not isinstance(cur, Mapping) or part not in cur:
            return None
        cur = cur[part]
    return cur


def _normalize_to_pp(val: float | None, *, unit: str | None) -> float | None:
    if val is None:
        return None
    if unit == "pp":
        return float(val)
    if unit == "fraction":
        return float(val) * 100.0
    # Heuristic fallback only when unit is unspecified: accuracies in [0, 1] convert to percentage points.
    return float(val) * 100.0 if 0.0 <= abs(val) <= 1.0 else float(val)


def extract_receipt_metrics(
    receipt: Mapping[str, Any],
    *,
    arm_key: str | None = None,
    metric_path: str | None = None,
    metric_unit: str | None = None,
    baseline_score: float | None = None,
) -> dict[str, Any]:
    """Extract certification gates, elapsed time, and score/delta metrics from an HF Bucket JSON receipt."""
    passed: int | None = None
    total: int | None = None
    verdict: str | None = None
    elapsed_s: float | None = _safe_float(receipt.get("elapsed_s") or receipt.get("elapsed_sec"))
    gpu_seconds: float | None = _safe_float(receipt.get("sum_gpu_seconds") or receipt.get("gpu_seconds"))
    metric_name: str | None = None
    achieved_raw: float | None = None
    inferred_unit = metric_unit
    delta_pp: float | None = _safe_float(receipt.get("delta_pp"))

    if metric_path:
        achieved_raw = _safe_float(_lookup_dotted(receipt, metric_path))
        metric_name = metric_path

    # 1. Span grade receipts (`span_evidence_v5_sealed_grade_*.json`, `span_*_report.json`)
    if isinstance(receipt.get("gates"), Mapping):
        gates = receipt["gates"]
        checks = gates.get("checks")
        if isinstance(checks, list) and checks:
            passed = sum(1 for c in checks if isinstance(c, Mapping) and c.get("passed") is True)
            total = len(checks)
            verdict = str(gates.get("verdict") or ("GO" if passed == total else "NO-GO"))
        elif "passed" in gates and isinstance(gates.get("passed"), bool):
            passed = 1 if gates.get("passed") else 0
            total = 1
            verdict = "GO" if passed else "NO-GO"
        if achieved_raw is None and isinstance(receipt.get("overall"), Mapping):
            exact_f1 = _lookup_dotted(receipt, "overall.exact_span.f1")
            if exact_f1 is not None:
                achieved_raw = _safe_float(exact_f1)
                metric_name = "exact_span.f1"
                inferred_unit = inferred_unit or "fraction"

    # 2. Sealed 160 / v115 pilot receipt (`merge_c_dsbm6_w75_cal_receipt.json`)
    if isinstance(receipt.get("sealed_160"), Mapping):
        s160 = receipt["sealed_160"]
        elapsed_s = elapsed_s if elapsed_s is not None else _safe_float(s160.get("elapsed_s"))
        s160_gates = s160.get("gates") if isinstance(s160.get("gates"), Mapping) else {}
        beh_ok = bool(s160_gates.get("behavior_gate_passed"))
        if passed is None:
            passed = 1 if beh_ok else 0
            total = 1
            verdict = "BEHAVIOR_GO" if beh_ok else "NO-GO"
        paired_delta = _lookup_dotted(s160, "behavior_receipt.paired_vs_comparator.delta")
        if paired_delta is not None and delta_pp is None:
            delta_pp = float(paired_delta) * 100.0
            metric_name = metric_name or "sealed_160.paired_delta"

    # 3. Track 1A sealed_gate matrix (`track1a_model_science_cert_*.json`)
    if isinstance(receipt.get("sealed_gate"), Mapping):
        sg = receipt["sealed_gate"]
        arm = sg.get(arm_key) if arm_key and isinstance(sg.get(arm_key), Mapping) else None
        if arm is None and sg:
            first_key = next(iter(sg))
            if isinstance(sg[first_key], Mapping):
                arm = sg[first_key]
        if arm is not None:
            passed = _safe_int(arm.get("passed"))
            total = _safe_int(arm.get("total"))
            verdict = str(arm.get("verdict") or "")
            if achieved_raw is None:
                achieved_raw = _safe_float(arm.get("acc_o1"))
                metric_name = metric_name or "sealed_gate.acc_o1"
                inferred_unit = inferred_unit or "fraction"

    # 4. Box QA certification (`box_adaptive_51c1318_qa_cert_*.json`)
    if isinstance(receipt.get("arms"), Mapping) and not metric_path:
        arms = receipt["arms"]
        arm = arms.get(arm_key) if arm_key and isinstance(arms.get(arm_key), Mapping) else None
        if arm is None and arms:
            first_key = next(iter(arms))
            if isinstance(arms[first_key], Mapping):
                arm = arms[first_key]
        if arm is not None:
            elapsed_s = elapsed_s if elapsed_s is not None else _safe_float(arm.get("elapsed_s"))
            acc50 = _lookup_dotted(arm, "sealed_box_150.acc50")
            if acc50 is not None and achieved_raw is None:
                achieved_raw = _safe_float(acc50)
                metric_name = "sealed_box_150.acc50"
                inferred_unit = inferred_unit or "fraction"
            if passed is None and achieved_raw is not None:
                passed = 1 if float(achieved_raw) >= 0.50 else 0
                total = 1
                verdict = "GO" if passed else "NO-GO"

    # 5. Omni v3 RC1 Rust Parity (`herb_omni_v3_rc1_rust_parity_*.json`)
    if "sealed_box_150_rust" in receipt and "vision_realworld_demo" in receipt:
        errs = receipt.get("contract_errors")
        if passed is None and isinstance(errs, list):
            ok_contract = len(errs) == 0
            passed = 1 if ok_contract else 0
            total = 1
            verdict = "GO" if ok_contract else "NO-GO"
        if achieved_raw is None:
            acc50 = _lookup_dotted(receipt, "sealed_box_150_rust.metrics.acc50")
            if acc50 is not None:
                achieved_raw = _safe_float(acc50)
                metric_name = "sealed_box_150_rust.acc50"
                inferred_unit = inferred_unit or "fraction"

    # 6. Official DI 0.3 `scores.json` or `founder_422_summary.json`
    if "balanced_skill" in receipt or "decision_index" in receipt:
        val = _safe_float(receipt.get("balanced_skill"))
        if val is None:
            val = _safe_float(receipt.get("decision_index"))
        if achieved_raw is None and val is not None:
            achieved_raw = val
            metric_name = "di03_balanced_skill"
            inferred_unit = inferred_unit or "pp"
        completed = _safe_int(receipt.get("completed")) or _safe_int(_lookup_dotted(receipt, "counts.ok")) or 0
        if passed is None:
            is_complete = receipt.get("complete") is not False and completed >= 140_000
            passed = 1 if is_complete else 0
            total = 1
            verdict = "COMPLETE" if is_complete else "INCOMPLETE"
    elif isinstance(receipt.get("di03_o1_winner"), Mapping):
        w = receipt["di03_o1_winner"]
        elapsed_s = elapsed_s if elapsed_s is not None else _safe_float(w.get("elapsed_s"))
        if achieved_raw is None:
            achieved_raw = _safe_float(w.get("balanced_skill"))
            metric_name = "di03_o1_balanced_skill"
            inferred_unit = inferred_unit or "pp"
        ok_cnt = _safe_int(_lookup_dotted(w, "counts.ok")) or 0
        if passed is None:
            passed = 1 if ok_cnt >= 140_000 else 0
            total = 1
            verdict = "COMPLETE" if passed else "INCOMPLETE"

    # 7. KD Corpus Verification Summary (`v20_score_summary.json`)
    if isinstance(receipt.get("verification"), Mapping) and passed is None:
        cov = _safe_float(receipt["verification"].get("coverage_pct"))
        agree = _safe_float(receipt["verification"].get("agree_pct"))
        ok_cov = cov is not None and cov >= 100.0 and (_safe_int(receipt["verification"].get("nan_or_inf")) or 0) == 0
        passed = 1 if ok_cov else 0
        total = 1
        verdict = "VERIFIED" if ok_cov else "FAILED"
        if achieved_raw is None and agree is not None:
            achieved_raw = agree
            metric_name = "karpo_agree_pct"
            inferred_unit = inferred_unit or "pp"

    # 8. Generic gate fallback
    if passed is None:
        p_explicit = _safe_int(receipt.get("cert_gates_passed") or receipt.get("gates_passed") or receipt.get("passed"))
        t_explicit = _safe_int(receipt.get("cert_gates_total") or receipt.get("gates_total") or receipt.get("total"))
        if p_explicit is not None:
            passed = p_explicit
            total = t_explicit if t_explicit is not None else p_explicit
        elif str(receipt.get("verdict") or "").upper() in ("GO", "PASS", "PASSED", "COMPLETE"):
            passed = 1
            total = 1
            verdict = str(receipt.get("verdict")).upper()

    achieved_pp = _normalize_to_pp(achieved_raw, unit=inferred_unit)
    base_pp = _normalize_to_pp(baseline_score, unit=inferred_unit)
    if delta_pp is None and achieved_pp is not None and base_pp is not None:
        delta_pp = round(achieved_pp - base_pp, 4)

    return {
        "cert_gates_passed": passed or 0,
        "cert_gates_total": total if total is not None else (passed or 0),
        "verdict": verdict,
        "elapsed_s": elapsed_s,
        "gpu_seconds": gpu_seconds,
        "metric_name": metric_name,
        "metric_unit": inferred_unit or "pp",
        "baseline_score": round(base_pp, 4) if base_pp is not None else None,
        "achieved_score": round(achieved_pp, 4) if achieved_pp is not None else None,
        "capability_delta_pp": round(delta_pp, 4) if delta_pp is not None else None,
    }


def _resolve_duration_hours(
    run: Mapping[str, Any],
    *,
    receipt_elapsed_s: float | None = None,
) -> float | None:
    dur_h = _safe_float(run.get("duration_hours"))
    if dur_h is not None:
        return dur_h
    dur_s = _safe_float(run.get("duration_s") or run.get("elapsed_s"))
    if dur_s is not None:
        return dur_s / 3600.0
    gpu_s = _safe_float(run.get("gpu_seconds") or run.get("sum_gpu_seconds"))
    if gpu_s is not None:
        gpus = max(1, int(_safe_int(run.get("num_gpus")) or 1))
        return (gpu_s / gpus) / 3600.0
    if receipt_elapsed_s is not None:
        return receipt_elapsed_s / 3600.0
    return None


def compute_run_cost(
    run: Mapping[str, Any],
    *,
    receipt_elapsed_s: float | None = None,
) -> dict[str, Any]:
    """Compute one run's cost while strictly labeling settled invoice vs estimated vs $0 Spark."""
    provider = str(run.get("provider") or "unknown").strip().lower()
    hardware = str(run.get("hardware") or "")
    duration_h = _resolve_duration_hours(run, receipt_elapsed_s=receipt_elapsed_s)
    num_gpus = _safe_int(run.get("num_gpus"))
    gpu_hours = (duration_h * num_gpus) if (duration_h is not None and num_gpus) else None

    settled = _safe_float(run.get("settled_cost_usd"))
    rate = _safe_float(run.get("hourly_rate_usd") or run.get("dph_usd"))
    est_declared = _safe_float(run.get("estimated_cost_usd"))
    is_spark = provider in {"spark", "dgx_spark", "gb10"} or bool(run.get("owned_hardware"))

    if settled is not None:
        cost_basis = "settled_invoice"
        settled_usd: float | None = round(settled, 4)
        estimated_usd: float | None = 0.0
        total_usd: float | None = settled_usd
    elif is_spark or (rate == 0.0 and "spark" in hardware.lower()):
        cost_basis = "zero_marginal_spark"
        settled_usd = 0.0
        estimated_usd = 0.0
        total_usd = 0.0
    elif rate is not None and duration_h is not None:
        cost_basis = "estimated_rate_x_duration"
        settled_usd = 0.0
        estimated_usd = round(rate * duration_h, 4)
        total_usd = estimated_usd
    elif est_declared is not None:
        cost_basis = "estimated_declared"
        settled_usd = 0.0
        estimated_usd = round(est_declared, 4)
        total_usd = estimated_usd
    else:
        cost_basis = "unattributed"
        settled_usd = None
        estimated_usd = None
        total_usd = None

    return {
        "run_id": str(run.get("run_id") or run.get("id") or "run"),
        "provider": provider,
        "hardware": hardware,
        "cost_basis": cost_basis,
        "invoice_ref": str(run.get("invoice_ref") or ""),
        "hourly_rate_usd": round(rate, 4) if rate is not None else None,
        "duration_hours": round(duration_h, 4) if duration_h is not None else None,
        "gpu_hours": round(gpu_hours, 4) if gpu_hours is not None else None,
        "settled_cost_usd": settled_usd,
        "estimated_cost_usd": estimated_usd,
        "total_cost_usd": total_usd,
    }


def _campaign_cost_basis(run_bases: Sequence[str], *, settled_sum: float, estimated_sum: float) -> str:
    if not run_bases:
        return "unattributed"
    base_set = set(run_bases)
    if base_set == {"unattributed"}:
        return "unattributed"
    if "unattributed" in base_set:
        return "partially_unattributed"
    if base_set == {"zero_marginal_spark"}:
        return "zero_marginal_spark"
    if settled_sum > 0 and estimated_sum > 0:
        return "mixed_settled_and_estimated"
    if base_set <= {"settled_invoice", "zero_marginal_spark"}:
        return "settled_invoice"
    if estimated_sum > 0 and settled_sum == 0:
        return "estimated_only"
    return "settled_invoice"


def _compute_unit_cost(cost_usd: float | None, denom: float | None) -> float | None:
    if cost_usd is None or denom is None or denom <= 0:
        return None
    return round(cost_usd / denom, 4)


def _load_receipt_json(path_str: str, *, bucket_dir: Path | None) -> tuple[str, dict[str, Any] | None]:
    p = Path(path_str).expanduser()
    resolved = p if (p.is_absolute() or bucket_dir is None) else (bucket_dir / path_str)
    if not resolved.is_file():
        return str(resolved), None
    try:
        data = json.loads(resolved.read_text(encoding="utf-8"))
        return str(resolved), data if isinstance(data, dict) else None
    except Exception:
        return str(resolved), None


def build_default_campaigns_from_bucket(bucket_dir: Path) -> list[dict[str, Any]]:
    """Discover curated verified receipt entries present in `bucket_dir` without inventing Vast spend."""
    candidates: tuple[dict[str, Any], ...] = (
        {
            "campaign_id": "track1a_h380_di03",
            "label": "Track 1A Herb-380M arm1/a70 DI 0.3",
            "bucket_prefixes": ["eval_harness/track1a_di03_140k_h380_arm1_a70_o1/"],
            "receipts": [
                {
                    "path": "eval_harness/track1a_di03_140k_h380_arm1_a70_o1/summary.json",
                    "baseline_score": 47.92,
                    "metric_unit": "pp",
                }
            ],
            "runs": [{"run_id": "track1a_spark_eval", "provider": "spark", "hardware": "4x GB10 Spark", "duration_s": 2199.0, "num_gpus": 4}],
        },
        {
            "campaign_id": "herb_380m_v3_campaign",
            "label": "Herb-380M v3 Cluster L DI 0.3",
            "bucket_prefixes": ["research/herb_380m_v3_campaign/"],
            "receipts": [
                {
                    "path": "research/herb_380m_v3_campaign/founder_422_summary.json",
                    "metric_path": "di03_o1_winner.balanced_skill",
                    "baseline_score": 42.94,
                    "metric_unit": "pp",
                }
            ],
            # Training invoice/rate is intentionally unattributed unless supplied via --ledger.
            "runs": [],
        },
        {
            "campaign_id": "span_lora_v1",
            "label": "Track 4 Span Evidence LoRA v5",
            "bucket_prefixes": ["research/span_lora_v1/", "eval_harness/span_evidence_v5_sealed_grade_20261201.json"],
            "receipts": [
                {
                    "path": "eval_harness/span_evidence_v5_sealed_grade_20261201.json",
                    "metric_path": "overall.exact_span.f1",
                    "baseline_score": 0.70,
                    "metric_unit": "fraction",
                }
            ],
            "runs": [{"run_id": "buttercup_span_lora", "provider": "spark", "hardware": "1x GB10 Spark"}],
        },
        {
            "campaign_id": "v115_pilot_20261201",
            "label": "Herb-150M v1.1.5 Pilot 1",
            "bucket_prefixes": ["research/v115_pilot_20261201/"],
            "receipts": [
                {
                    "path": "research/v115_pilot_20261201/merge_c_dsbm6_w75_cal_receipt.json",
                }
            ],
            "runs": [{"run_id": "buttercup_v115_pilot", "provider": "spark", "hardware": "1x GB10 Spark"}],
        },
        {
            "campaign_id": "box_adaptive_v3",
            "label": "SpatialBoxHeadV3 + box_lora QA",
            "bucket_prefixes": ["eval_harness/box_adaptive_51c1318_qa_cert_20261202.json"],
            "receipts": [
                {
                    "path": "eval_harness/box_adaptive_51c1318_qa_cert_20261202.json",
                    "arm_key": "arm_bliss_from_buttercup_unclamped_r1",
                    "baseline_score": 0.0083,
                    "metric_unit": "fraction",
                }
            ],
            "runs": [],
        },
    )
    found: list[dict[str, Any]] = []
    for item in candidates:
        first_rel = item["receipts"][0]["path"]
        if (bucket_dir / first_rel).is_file():
            found.append(item)
    return found


def evaluate_campaigns(
    campaigns_spec: Sequence[Mapping[str, Any]],
    *,
    bucket_dir: Path | None = None,
    storage_by_campaign: Mapping[str, Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    """Compute per-campaign and blended `$/cert-gate` and `$/pp` from receipts and run costs."""
    evaluated: list[dict[str, Any]] = []
    tot_settled = 0.0
    tot_estimated = 0.0
    tot_gates_passed = 0
    tot_gates_total = 0
    tot_delta_pp = 0.0
    settled_only_cost_strict = 0.0
    settled_only_gates = 0
    settled_only_delta_pp = 0.0
    spark_zero_count = 0
    unattributed_count = 0

    for spec in campaigns_spec:
        cid = str(spec.get("campaign_id") or spec.get("id") or "campaign")
        label = str(spec.get("label") or cid)
        receipt_entries = spec.get("receipts") or []
        receipt_paths: list[str] = []
        gates_passed = 0
        gates_total = 0
        receipt_elapsed_sum = 0.0
        has_receipt_elapsed = False
        chosen_metric: dict[str, Any] = {}

        for rref in receipt_entries:
            if isinstance(rref, Mapping):
                inline_data = rref.get("data") if isinstance(rref.get("data"), Mapping) else None
                path_hint = str(rref.get("path") or "")
                arm_key = rref.get("arm_key")
                metric_path = rref.get("metric_path")
                metric_unit = rref.get("metric_unit")
                baseline_score = _safe_float(rref.get("baseline_score"))
                resolved_path = path_hint
                rdata = dict(inline_data) if inline_data is not None else None
                if rdata is None and path_hint:
                    resolved_path, rdata = _load_receipt_json(path_hint, bucket_dir=bucket_dir)
            else:
                path_hint = str(rref)
                arm_key = None
                metric_path = None
                metric_unit = None
                baseline_score = None
                resolved_path, rdata = _load_receipt_json(path_hint, bucket_dir=bucket_dir)

            if path_hint:
                receipt_paths.append(resolved_path or path_hint)
            if rdata is None:
                continue

            extracted = extract_receipt_metrics(
                rdata,
                arm_key=str(arm_key) if arm_key else None,
                metric_path=str(metric_path) if metric_path else None,
                metric_unit=str(metric_unit) if metric_unit else None,
                baseline_score=baseline_score,
            )
            gates_passed += int(extracted["cert_gates_passed"])
            gates_total += int(extracted["cert_gates_total"])
            if extracted["elapsed_s"] is not None:
                receipt_elapsed_sum += float(extracted["elapsed_s"])
                has_receipt_elapsed = True
            if not chosen_metric or extracted["capability_delta_pp"] is not None:
                chosen_metric = extracted

        # Allow explicit spec overrides/supplements when no receipt elapsed/gates are attached.
        if "cert_gates_passed" in spec:
            gates_passed = int(spec["cert_gates_passed"])
        if "cert_gates_total" in spec:
            gates_total = int(spec["cert_gates_total"])
        delta_pp = _safe_float(spec.get("capability_delta_pp"))
        if delta_pp is None:
            delta_pp = chosen_metric.get("capability_delta_pp")
        metric_name = str(spec.get("capability_metric") or chosen_metric.get("metric_name") or "")
        spec_unit = str(spec.get("metric_unit")) if spec.get("metric_unit") else None
        baseline_sc = _safe_float(spec.get("baseline_score"))
        if baseline_sc is not None and spec_unit:
            baseline_sc = _normalize_to_pp(baseline_sc, unit=spec_unit)
        if baseline_sc is None:
            baseline_sc = chosen_metric.get("baseline_score")
        achieved_sc = _safe_float(spec.get("achieved_score"))
        if achieved_sc is not None and spec_unit:
            achieved_sc = _normalize_to_pp(achieved_sc, unit=spec_unit)
        if achieved_sc is None:
            achieved_sc = chosen_metric.get("achieved_score")
        if delta_pp is None and achieved_sc is not None and baseline_sc is not None:
            delta_pp = round(achieved_sc - baseline_sc, 4)

        raw_runs = spec.get("runs") or []
        computed_runs: list[dict[str, Any]] = []
        settled_vals: list[float] = []
        est_vals: list[float] = []
        dur_sum = 0.0
        has_dur = False
        gpu_h_sum = 0.0
        has_gpu_h = False
        for idx, run in enumerate(raw_runs):
            fallback_elapsed = (
                receipt_elapsed_sum
                if (has_receipt_elapsed and len(raw_runs) == 1 and idx == 0)
                else None
            )
            rc = compute_run_cost(run, receipt_elapsed_s=fallback_elapsed)
            computed_runs.append(rc)
            if rc["settled_cost_usd"] is not None:
                settled_vals.append(float(rc["settled_cost_usd"]))
            if rc["estimated_cost_usd"] is not None:
                est_vals.append(float(rc["estimated_cost_usd"]))
            if rc["duration_hours"] is not None:
                dur_sum += float(rc["duration_hours"])
                has_dur = True
            if rc["gpu_hours"] is not None:
                gpu_h_sum += float(rc["gpu_hours"])
                has_gpu_h = True

        run_bases = [r["cost_basis"] for r in computed_runs]
        settled_cost = round(sum(settled_vals), 4) if settled_vals else 0.0
        estimated_cost = round(sum(est_vals), 4) if est_vals else 0.0
        cost_basis = _campaign_cost_basis(
            run_bases,
            settled_sum=settled_cost,
            estimated_sum=estimated_cost,
        )

        if cost_basis == "unattributed":
            campaign_settled_usd: float | None = None
            campaign_est_usd: float | None = None
            campaign_total_usd: float | None = None
            unit_cost_denom_usd: float | None = None
            unattributed_count += 1
        elif cost_basis == "partially_unattributed":
            campaign_settled_usd = settled_cost if settled_cost > 0 else None
            campaign_est_usd = estimated_cost if estimated_cost > 0 else None
            campaign_total_usd = round(settled_cost + estimated_cost, 4)
            unit_cost_denom_usd = None  # Never understate $/cert-gate or $/pp from partial spend.
            unattributed_count += 1
        else:
            campaign_settled_usd = settled_cost
            campaign_est_usd = estimated_cost
            campaign_total_usd = round(settled_cost + estimated_cost, 4)
            unit_cost_denom_usd = campaign_total_usd
            if cost_basis == "zero_marginal_spark":
                spark_zero_count += 1

        if unit_cost_denom_usd is not None:
            tot_settled += float(campaign_settled_usd or 0.0)
            tot_estimated += float(campaign_est_usd or 0.0)
            tot_gates_passed += gates_passed
            tot_gates_total += gates_total
            if delta_pp is not None and delta_pp > 0:
                tot_delta_pp += float(delta_pp)
            if cost_basis in ("settled_invoice", "zero_marginal_spark"):
                settled_only_cost_strict += float(campaign_settled_usd or 0.0)
                settled_only_gates += gates_passed
                if delta_pp is not None and delta_pp > 0:
                    settled_only_delta_pp += float(delta_pp)

        stor_entry = (storage_by_campaign or {}).get(cid)
        retained_gib = stor_entry["retained_gib"] if stor_entry else None

        settled_only_cpg = (
            _compute_unit_cost(campaign_settled_usd, float(gates_passed))
            if cost_basis in ("settled_invoice", "zero_marginal_spark")
            else None
        )
        settled_only_cpp = (
            _compute_unit_cost(campaign_settled_usd, delta_pp)
            if cost_basis in ("settled_invoice", "zero_marginal_spark")
            else None
        )

        evaluated.append(
            {
                "campaign_id": cid,
                "label": label,
                "bucket_prefixes": list(spec.get("bucket_prefixes") or []),
                "cost_basis": cost_basis,
                "settled_cost_usd": campaign_settled_usd,
                "estimated_cost_usd": campaign_est_usd,
                "total_cost_usd": campaign_total_usd,
                "duration_hours": round(dur_sum, 4) if has_dur else None,
                "gpu_hours": round(gpu_h_sum, 4) if has_gpu_h else None,
                "cert_gates_passed": gates_passed,
                "cert_gates_total": gates_total,
                "capability_metric": metric_name,
                "baseline_score": round(baseline_sc, 4) if baseline_sc is not None else None,
                "achieved_score": round(achieved_sc, 4) if achieved_sc is not None else None,
                "capability_delta_pp": round(delta_pp, 4) if delta_pp is not None else None,
                "cost_per_cert_gate_usd": _compute_unit_cost(unit_cost_denom_usd, float(gates_passed)),
                "cost_per_pp_usd": _compute_unit_cost(unit_cost_denom_usd, delta_pp),
                "settled_only_cost_per_cert_gate_usd": settled_only_cpg,
                "settled_only_cost_per_pp_usd": settled_only_cpp,
                "retained_gib": retained_gib,
                "receipt_paths": receipt_paths,
                "runs": computed_runs,
            }
        )

    tot_settled_r = round(tot_settled, 4)
    tot_settled_strict_r = round(settled_only_cost_strict, 4)
    tot_estimated_r = round(tot_estimated, 4)
    tot_accounted_r = round(tot_settled + tot_estimated, 4)
    return {
        "summary": {
            "campaigns_count": len(evaluated),
            "settled_cost_usd": tot_settled_r,
            "settled_only_complete_cost_usd": tot_settled_strict_r,
            "estimated_cost_usd": tot_estimated_r,
            "total_accounted_cost_usd": tot_accounted_r,
            "spark_zero_marginal_campaigns": spark_zero_count,
            "unattributed_campaigns": unattributed_count,
            "total_cert_gates_passed": tot_gates_passed,
            "total_cert_gates_total": tot_gates_total,
            "total_positive_delta_pp": round(tot_delta_pp, 4),
            "blended_cost_per_cert_gate_usd": _compute_unit_cost(tot_accounted_r, float(tot_gates_passed)),
            "blended_cost_per_pp_usd": _compute_unit_cost(tot_accounted_r, tot_delta_pp),
            "settled_only_cost_per_cert_gate_usd": _compute_unit_cost(tot_settled_strict_r, float(settled_only_gates)),
            "settled_only_cost_per_pp_usd": _compute_unit_cost(tot_settled_strict_r, settled_only_delta_pp),
        },
        "campaigns": evaluated,
    }


def parse_bucket_objects_from_file(path: Path) -> list[StorageObject]:
    """Parse HF bucket objects from JSON (`files`/`objects`/list) or `hf buckets list --recursive` text."""
    text = path.read_text(encoding="utf-8")
    stripped = text.lstrip()
    if stripped.startswith("{") or stripped.startswith("["):
        parsed = json.loads(text)
        raw_items = (
            parsed
            if isinstance(parsed, list)
            else (parsed.get("objects") or parsed.get("files") or [])
        )
        objs: list[StorageObject] = []
        for item in raw_items:
            if not isinstance(item, Mapping):
                continue
            key = str(item.get("path") or item.get("key") or "").lstrip("/")
            size = _safe_int(item.get("size_bytes") or item.get("bytes") or item.get("size"))
            if not key or size is None:
                continue
            objs.append(StorageObject(path=key, size_bytes=size))
        return objs

    try:
        from scripts.sync_bucket_to_r2 import parse_hf_bucket_list

        return [StorageObject(path=o.key, size_bytes=o.size) for o in parse_hf_bucket_list(text)]
    except ImportError:
        objs = []
        for raw in text.splitlines():
            parts = raw.strip().split(None, 3)
            if len(parts) < 4:
                continue
            size = _safe_int(parts[0])
            key = parts[3].strip().lstrip("/")
            if size is not None and key and not key.endswith("/"):
                objs.append(StorageObject(path=key, size_bytes=size))
        return objs


def _walk_fuse_dir_bounded(bucket_dir: Path, timeout_s: float) -> tuple[str, list[StorageObject], str | None]:
    """Walk `bucket_dir` under a deadline so rate-limited FUSE mounts cannot wedge the process."""
    stop_evt = threading.Event()

    def _walk() -> list[StorageObject]:
        collected: list[StorageObject] = []
        for root, dirs, files in os.walk(bucket_dir):
            if stop_evt.is_set():
                return collected
            dirs[:] = sorted(d for d in dirs if d != ".git" and not d.startswith("."))
            root_path = Path(root)
            rel_dir = root_path.relative_to(bucket_dir)
            for fname in sorted(files):
                if stop_evt.is_set():
                    return collected
                if fname.startswith("."):
                    continue
                rel_file = str((rel_dir / fname).as_posix()) if str(rel_dir) != "." else fname
                if any(rel_file.startswith(p) for p in _SKIP_BUCKET_PREFIXES):
                    continue
                fpath = root_path / fname
                try:
                    size = fpath.stat().st_size
                except OSError:
                    continue
                collected.append(StorageObject(path=rel_file, size_bytes=int(size)))
        return collected

    run_status, value, run_err = _run_bounded(
        _walk,
        timeout_s=max(0.2, float(timeout_s)),
        thread_name="finops-fuse-walk",
        stop_evt=stop_evt,
    )
    if run_status == "timeout":
        return "timeout", [], run_err
    if run_status != "ok":
        return "unavailable", [], run_err
    return "observed_fuse", list(value or []), None


def _query_hf_bucket_cli(hf_bucket: str, timeout_s: float) -> tuple[str, list[StorageObject], str | None]:
    cmd = ["hf", "buckets", "list", hf_bucket, "--recursive"]
    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=max(1.0, float(timeout_s)),
            check=False,
        )
    except subprocess.TimeoutExpired:
        return "timeout", [], f"`hf buckets list` timed out after {timeout_s:.1f}s"
    except OSError as exc:
        return "unavailable", [], _scrub(str(exc))

    combined = f"{proc.stderr}\n{proc.stdout}"
    if "429" in combined or "rate limit" in combined.lower():
        return "rate_limited", [], "HF Hub API returned 429 Too Many Requests"
    if proc.returncode != 0:
        return "unavailable", [], _scrub(combined.strip() or f"exit {proc.returncode}")

    from scripts.sync_bucket_to_r2 import parse_hf_bucket_list

    return "observed_hf_cli", [StorageObject(path=o.key, size_bytes=o.size) for o in parse_hf_bucket_list(proc.stdout)], None


def _default_bucket_group(rel_path: str) -> str:
    clean = rel_path.lstrip("/")
    parts = [p for p in clean.split("/") if p]
    if len(parts) <= 1:
        return "(root)"
    top = parts[0]
    if top in _GROUPED_SUBDIR_PREFIXES and len(parts) >= 3:
        return f"{top}/{parts[1]}"
    return f"{top}/"


def attribute_bucket_storage(
    objects: Iterable[StorageObject],
    *,
    campaigns_spec: Sequence[Mapping[str, Any]] = (),
    storage_rate_per_gib_month_usd: float = 0.0,
    hf_bucket: str = DEFAULT_HF_BUCKET,
    source: str = "objects",
    status: str = "observed",
    error: str | None = None,
) -> dict[str, Any]:
    """Attribute HF Bucket object bytes (`GiB`) to research campaigns via longest prefix match."""
    prefix_pairs: list[tuple[str, str]] = []
    campaign_labels: dict[str, str] = {}
    for spec in campaigns_spec:
        cid = str(spec.get("campaign_id") or spec.get("id") or "")
        if not cid:
            continue
        campaign_labels[cid] = str(spec.get("label") or cid)
        for pfx in spec.get("bucket_prefixes") or []:
            norm = str(pfx).lstrip("/")
            if norm:
                prefix_pairs.append((norm, cid))
    # Longest prefix wins so specific sub-campaign paths are never masked by parent prefixes.
    prefix_pairs.sort(key=lambda pair: len(pair[0]), reverse=True)

    campaign_agg: dict[str, dict[str, Any]] = {}
    top_agg: dict[str, dict[str, Any]] = {}
    unattributed_bytes = 0
    unattributed_objects = 0
    total_bytes = 0
    total_objects = 0

    for obj in objects:
        clean_path = obj.path.lstrip("/")
        if not clean_path or any(clean_path.startswith(p) for p in _SKIP_BUCKET_PREFIXES):
            continue
        size = max(0, int(obj.size_bytes))
        total_bytes += size
        total_objects += 1

        top_key = _default_bucket_group(clean_path)
        t_slot = top_agg.setdefault(
            top_key,
            {"group": top_key, "object_count": 0, "total_bytes": 0},
        )
        t_slot["object_count"] += 1
        t_slot["total_bytes"] += size

        matched_cid: str | None = None
        for pfx, cid in prefix_pairs:
            if clean_path == pfx or clean_path.startswith(pfx):
                matched_cid = cid
                break
        if matched_cid is None:
            # Auto-group under subfolder name when under research/ or ablation dirs without explicit ledger mapping.
            parts = [p for p in clean_path.split("/") if p]
            if len(parts) >= 3 and parts[0] in ("research", "ablation_20261129", "releases"):
                matched_cid = parts[1]
                campaign_labels.setdefault(matched_cid, parts[1])

        if matched_cid is not None:
            c_slot = campaign_agg.setdefault(
                matched_cid,
                {
                    "campaign_id": matched_cid,
                    "label": campaign_labels.get(matched_cid, matched_cid),
                    "object_count": 0,
                    "total_bytes": 0,
                },
            )
            c_slot["object_count"] += 1
            c_slot["total_bytes"] += size
        else:
            unattributed_bytes += size
            unattributed_objects += 1

    rate = float(storage_rate_per_gib_month_usd or 0.0)

    def _finalize(slot: dict[str, Any]) -> dict[str, Any]:
        b = int(slot["total_bytes"])
        gib = b / float(GIB_BYTES)
        out = dict(slot)
        out["retained_gib"] = round(gib, 4)
        out["share_pct"] = round((100.0 * b / total_bytes), 2) if total_bytes > 0 else 0.0
        out["estimated_monthly_storage_usd"] = round(gib * rate, 4)
        return out

    by_campaign = sorted(
        (_finalize(s) for s in campaign_agg.values()),
        key=lambda x: (-x["total_bytes"], x["campaign_id"]),
    )
    by_top_prefix = sorted(
        (_finalize(s) for s in top_agg.values()),
        key=lambda x: (-x["total_bytes"], x["group"]),
    )
    total_gib = total_bytes / float(GIB_BYTES)

    out_dict: dict[str, Any] = {
        "bucket_name": hf_bucket,
        "source": source,
        "status": status,
        "total_objects": total_objects,
        "total_bytes": total_bytes,
        "total_gib": round(total_gib, 4),
        "storage_rate_per_gib_month_usd": round(rate, 6),
        "estimated_monthly_storage_usd": round(total_gib * rate, 4),
        "unattributed_objects": unattributed_objects,
        "unattributed_bytes": unattributed_bytes,
        "unattributed_gib": round(unattributed_bytes / float(GIB_BYTES), 4),
        "by_campaign": by_campaign,
        "by_top_prefix": by_top_prefix,
    }
    if error:
        out_dict["error"] = error
    return out_dict


def _read_bucket_objects_file_bounded(
    bucket_list_file: Path,
    *,
    timeout_s: float,
) -> tuple[str, list[BucketObject], str | None]:
    """Read and parse a bucket manifest file on a daemon thread with a hard join timeout."""
    result: dict[str, Any] = {"objs": None, "err": None}

    def _worker() -> None:
        try:
            result["objs"] = parse_bucket_objects_from_file(bucket_list_file)
        except Exception as exc:  # pragma: no cover - defensive across FUSE/JSON errors
            result["err"] = f"{type(exc).__name__}: {exc}"

    t = threading.Thread(target=_worker, name="finops-manifest-read", daemon=True)
    t.start()
    limit = max(0.1, float(timeout_s))
    t.join(timeout=limit)
    if t.is_alive():
        return "unavailable", [], f"Timed out reading bucket list file after {limit:.1f}s"
    if result["err"] is not None:
        return "unavailable", [], str(result["err"])
    return "observed", list(result["objs"] or []), None


def collect_bucket_storage(
    *,
    campaigns_spec: Sequence[Mapping[str, Any]] = (),
    storage_source: str = "auto",
    bucket_list_file: Path | None = None,
    bucket_dir: Path | None = None,
    hf_bucket: str = DEFAULT_HF_BUCKET,
    storage_rate_per_gib_month_usd: float = 0.0,
    fuse_timeout_s: float = 8.0,
    bucket_timeout_s: float = 12.0,
    bucket_objects_fn: BucketObjectsFn | None = None,
) -> dict[str, Any]:
    """Collect and attribute retained HF Bucket storage across configured backends."""
    if bucket_objects_fn is not None:
        objs = bucket_objects_fn()
        return attribute_bucket_storage(
            objs,
            campaigns_spec=campaigns_spec,
            storage_rate_per_gib_month_usd=storage_rate_per_gib_month_usd,
            hf_bucket=hf_bucket,
            source="injected",
            status="observed",
        )

    if storage_source == "none":
        return attribute_bucket_storage(
            [],
            campaigns_spec=campaigns_spec,
            storage_rate_per_gib_month_usd=storage_rate_per_gib_month_usd,
            hf_bucket=hf_bucket,
            source="none",
            status="skipped",
        )

    if bucket_list_file is not None or storage_source in ("list-file", "manifest"):
        try:
            list_exists = bucket_list_file is not None and bucket_list_file.is_file()
        except OSError as exc:
            return attribute_bucket_storage(
                [],
                campaigns_spec=campaigns_spec,
                storage_rate_per_gib_month_usd=storage_rate_per_gib_month_usd,
                hf_bucket=hf_bucket,
                source="list_file",
                status="unavailable",
                error=f"{type(exc).__name__}: {exc}",
            )
        if not list_exists or bucket_list_file is None:
            return attribute_bucket_storage(
                [],
                campaigns_spec=campaigns_spec,
                storage_rate_per_gib_month_usd=storage_rate_per_gib_month_usd,
                hf_bucket=hf_bucket,
                source="list_file",
                status="unavailable",
                error=f"bucket list file not found: {bucket_list_file}",
            )
        st, objs, err = _read_bucket_objects_file_bounded(bucket_list_file, timeout_s=fuse_timeout_s)
        return attribute_bucket_storage(
            objs,
            campaigns_spec=campaigns_spec,
            storage_rate_per_gib_month_usd=storage_rate_per_gib_month_usd,
            hf_bucket=hf_bucket,
            source="list_file",
            status=st,
            error=err,
        )

    if storage_source == "hf-cli":
        st, objs, err = _query_hf_bucket_cli(hf_bucket, timeout_s=bucket_timeout_s)
        return attribute_bucket_storage(
            objs,
            campaigns_spec=campaigns_spec,
            storage_rate_per_gib_month_usd=storage_rate_per_gib_month_usd,
            hf_bucket=hf_bucket,
            source="hf_cli",
            status=st,
            error=err,
        )

    bucket_dir_ok = False
    if bucket_dir is not None:
        try:
            bucket_dir_ok = bucket_dir.is_dir()
        except OSError as exc:
            return attribute_bucket_storage(
                [],
                campaigns_spec=campaigns_spec,
                storage_rate_per_gib_month_usd=storage_rate_per_gib_month_usd,
                hf_bucket=hf_bucket,
                source="fuse_dir",
                status="unavailable",
                error=f"{type(exc).__name__}: {exc}",
            )
    if bucket_dir is not None and bucket_dir_ok:
        st, objs, err = _walk_fuse_dir_bounded(bucket_dir, timeout_s=fuse_timeout_s)
        return attribute_bucket_storage(
            objs,
            campaigns_spec=campaigns_spec,
            storage_rate_per_gib_month_usd=storage_rate_per_gib_month_usd,
            hf_bucket=hf_bucket,
            source="fuse_dir",
            status=st,
            error=err,
        )

    return attribute_bucket_storage(
        [],
        campaigns_spec=campaigns_spec,
        storage_rate_per_gib_month_usd=storage_rate_per_gib_month_usd,
        hf_bucket=hf_bucket,
        source="none",
        status="unavailable",
        error="No bucket_list_file, reachable bucket_dir, or hf-cli source supplied.",
    )


def build_finops_report(
    *,
    ledger_spec: Sequence[Mapping[str, Any]] | None = None,
    bucket_dir: Path | None = None,
    bucket_list_file: Path | None = None,
    storage_source: str = "auto",
    hf_bucket: str = DEFAULT_HF_BUCKET,
    storage_rate_per_gib_month_usd: float = 0.0,
    allow_live: bool = True,
    fuse_timeout_s: float = 8.0,
    bucket_timeout_s: float = 12.0,
    vast_fn: VastListFn | None = None,
    hf_endpoints_fn: HfEndpointsFn | None = None,
    ops_claims_fn: OpsClaimsFn | None = None,
    bucket_objects_fn: BucketObjectsFn | None = None,
    steady_state_override: Mapping[str, Any] | None = None,
    observed_gcp_dph: float | None = None,
) -> dict[str, Any]:
    """Build the complete `finops_ledger_v1` JSON report."""
    provider_rates = collect_provider_rates(
        vast_fn=vast_fn,
        hf_endpoints_fn=hf_endpoints_fn,
        ops_claims_fn=ops_claims_fn,
        allow_live=allow_live,
        steady_state_override=steady_state_override,
        observed_gcp_dph=observed_gcp_dph,
    )

    if ledger_spec is not None:
        campaigns = list(ledger_spec)
    else:
        bucket_dir_ok = False
        if bucket_dir is not None:
            try:
                bucket_dir_ok = bucket_dir.is_dir()
            except OSError:
                bucket_dir_ok = False
        campaigns = build_default_campaigns_from_bucket(bucket_dir) if bucket_dir is not None and bucket_dir_ok else []
    bucket_storage = collect_bucket_storage(
        campaigns_spec=campaigns,
        storage_source=storage_source,
        bucket_list_file=bucket_list_file,
        bucket_dir=bucket_dir,
        hf_bucket=hf_bucket,
        storage_rate_per_gib_month_usd=storage_rate_per_gib_month_usd,
        fuse_timeout_s=fuse_timeout_s,
        bucket_timeout_s=bucket_timeout_s,
        bucket_objects_fn=bucket_objects_fn,
    )
    storage_by_campaign = {c["campaign_id"]: c for c in bucket_storage["by_campaign"]}
    campaign_efficiency = evaluate_campaigns(
        campaigns,
        bucket_dir=bucket_dir,
        storage_by_campaign=storage_by_campaign,
    )

    return {
        "schema_version": "finops_ledger_v1",
        "generated_at_utc": utc_now_iso(),
        "provider_rates": provider_rates,
        "campaign_efficiency": campaign_efficiency,
        "bucket_storage": bucket_storage,
    }


def _fmt_usd(val: float | None, *, digits: int = 2, signed: bool = False) -> str:
    if val is None:
        return "—"
    v = float(val)
    if v < 0:
        return f"-${abs(v):,.{digits}f}"
    if signed and v > 0:
        return f"+${v:,.{digits}f}"
    return f"${v:,.{digits}f}"


def _fmt_num(val: float | None, suffix: str = "", digits: int = 2) -> str:
    if val is None:
        return "—"
    return f"{val:,.{digits}f}{suffix}"


def _basis_badge(basis: str) -> str:
    mapping = {
        "settled_invoice": "SETTLED",
        "zero_marginal_spark": "$0 SPARK",
        "estimated_only": "ESTIMATED",
        "estimated_rate_x_duration": "ESTIMATED",
        "estimated_declared": "ESTIMATED",
        "mixed_settled_and_estimated": "MIXED (SETTLED+EST)",
        "partially_unattributed": "PARTIAL (UNATTR)",
        "unattributed": "UNATTRIBUTED",
    }
    return mapping.get(basis, basis.upper())


def render_markdown(report: Mapping[str, Any]) -> str:
    """Render clean GFM tables ready for Linear Control Tower or Ops Dashboard."""
    pr = report["provider_rates"]
    obs = pr["observed"]
    quoted = pr["quoted_steady_state"]
    comp = pr["comparison"]
    eff = report["campaign_efficiency"]
    eff_sum = eff["summary"]
    stor = report["bucket_storage"]

    lines: list[str] = [
        f"# TestForge FinOps & Research Efficiency Ledger (`{report.get('schema_version', 'finops_ledger_v1')}`)",
        "",
        f"> **Generated:** `{report.get('generated_at_utc', '')}` · **Policy:** Observed provider rates vs. quoted steady-state rates and settled invoices vs. estimated compute costs are strictly separated.",
        "",
        "## 1. Observed Provider Rates vs. Quoted Steady-State Baseline",
        "",
        f"- **Observed Live Compute (`direct`):** `{_fmt_usd(obs['direct_observed_compute']['dph_usd'])}/hr` (`status={obs['status']}`, Vast `{obs['providers']['vast']['active_instances']}` active = `{_fmt_usd(obs['providers']['vast']['observed_dph'])}/hr`, HF Endpoints `{obs['providers']['hf_endpoints']['running_count']}` running / `{obs['providers']['hf_endpoints']['paused_count']}` paused = `{_fmt_usd(obs['providers']['hf_endpoints']['observed_dph'])}/hr`, Sparks = `$0.00/hr`)",
        f"- **Effective Run-Rate (`{obs['effective_run_rate']['rate_kind']}`):** `{_fmt_usd(obs['effective_run_rate']['dph_usd'])}/hr` = `{_fmt_usd(obs['effective_run_rate']['daily_usd'])}/day` / `{_fmt_usd(obs['effective_run_rate']['monthly_30d_usd'])}/30d`",
        f"- **Quoted Steady-State Baseline:** **`{_fmt_usd(quoted['dph_usd'])}/hr`** = **`{_fmt_usd(quoted['daily_usd'])}/day`** / **`{_fmt_usd(quoted['monthly_30d_usd'])}/30d`** (Delta vs. Quoted: `{_fmt_usd(comp['delta_effective_minus_quoted_dph'], signed=True)}/hr`)",
        "",
        "| Surface / Provider | Rate Class | Status | Observed `$/hr` | Quoted Steady `$/hr` | Quoted `$/day` | Quoted `$/30d` | Notes |",
        "| :--- | :--- | :--- | ---: | ---: | ---: | ---: | :--- |",
    ]

    prov = obs["providers"]
    q_comp = quoted["components"]
    rows_info = [
        ("Vast.ai GPU Fleet", prov["vast"], q_comp.get("vast_clusters", {})),
        ("HF Inference Endpoints", prov["hf_endpoints"], q_comp.get("hf_endpoints", {})),
        ("DGX Spark GB10 Fleet", prov["dgx_sparks"], q_comp.get("dgx_sparks", {})),
        ("GCP Control Hub", prov["gcp_hub"], q_comp.get("gcp_hub", {})),
    ]
    for title, p_obj, q_obj in rows_info:
        note = p_obj.get("note") or p_obj.get("error") or ""
        lines.append(
            f"| **{title}** | `{p_obj.get('rate_kind', '')}` | `{p_obj.get('status', '')}` | "
            f"{_fmt_usd(p_obj.get('observed_dph'))} | {_fmt_usd(q_obj.get('dph_usd'))} | "
            f"{_fmt_usd(q_obj.get('daily_usd'))} | {_fmt_usd(q_obj.get('monthly_30d_usd'))} | {note} |"
        )
    lines.append(
        f"| **Total Steady-State Baseline** | `quoted_steady_state` | `reference` | "
        f"{_fmt_usd(obs['effective_run_rate']['dph_usd'])} | **{_fmt_usd(quoted['dph_usd'])}** | "
        f"**{_fmt_usd(quoted['daily_usd'])}** | **{_fmt_usd(quoted['monthly_30d_usd'])}** | "
        f"`includes_quoted_gcp={obs['effective_run_rate']['includes_quoted_gcp_hub']}` |"
    )

    if obs.get("optimization_hints"):
        lines.append("")
        for hint in obs["optimization_hints"]:
            lines.append(
                f"> **Optimization Hint (`{hint['id']}`):** {hint['detail']} (Est. savings: `${hint['savings_dph']:.2f}/hr` / `${hint['savings_monthly_30d_usd']:,.2f}/30d`)"
            )

    lines.extend(
        [
            "",
            "## 2. Cost per Certified Capability Improvement (`$/cert-gate` & `$/pp`)",
            "",
            (
                f"- **Blended Accounted Spend:** `{_fmt_usd(eff_sum['total_accounted_cost_usd'])}` "
                f"(Settled: `{_fmt_usd(eff_sum['settled_cost_usd'])}`, Estimated: `{_fmt_usd(eff_sum['estimated_cost_usd'])}`, "
                f"`$0/hr` Spark campaigns: `{eff_sum['spark_zero_marginal_campaigns']}`, Unattributed: `{eff_sum['unattributed_campaigns']}`)"
            ),
            (
                f"- **Blended Unit Economics:** `{_fmt_usd(eff_sum['blended_cost_per_cert_gate_usd'])}/cert-gate` "
                f"(`{eff_sum['total_cert_gates_passed']}/{eff_sum['total_cert_gates_total']}` gates) · "
                f"`{_fmt_usd(eff_sum['blended_cost_per_pp_usd'])}/pp` (`+{eff_sum['total_positive_delta_pp']:.2f}pp` gain) · "
                f"**Settled-Only:** `{_fmt_usd(eff_sum['settled_only_cost_per_cert_gate_usd'])}/cert-gate`, "
                f"`{_fmt_usd(eff_sum['settled_only_cost_per_pp_usd'])}/pp`"
            ),
            "",
            "| Campaign | Cost Basis | Settled USD | Estimated USD | Total USD | Gates (`pass/tot`) | Gain (`pp`) | `$/cert-gate` | `$/pp` | Retained `GiB` |",
            "| :--- | :--- | ---: | ---: | ---: | :---: | ---: | ---: | ---: | ---: |",
        ]
    )

    if not eff["campaigns"]:
        lines.append("| *(none)* | `—` | — | — | — | — | — | — | — | — |")
    else:
        for c in eff["campaigns"]:
            delta_str = (
                f"{c['capability_delta_pp']:+.2f}pp"
                if c["capability_delta_pp"] is not None
                else "—"
            )
            lines.append(
                f"| **{c['label']}** (`{c['campaign_id']}`) | `{_basis_badge(c['cost_basis'])}` | "
                f"{_fmt_usd(c['settled_cost_usd'])} | {_fmt_usd(c['estimated_cost_usd'])} | "
                f"{_fmt_usd(c['total_cost_usd'])} | `{c['cert_gates_passed']}/{c['cert_gates_total']}` | "
                f"{delta_str} | {_fmt_usd(c['cost_per_cert_gate_usd'])} | {_fmt_usd(c['cost_per_pp_usd'])} | "
                f"{_fmt_num(c['retained_gib'], ' GiB', digits=3)} |"
            )

    lines.extend(
        [
            "",
            f"## 3. Retained HF Bucket Storage (`{stor['bucket_name']}`)",
            "",
            (
                f"- **Bucket Status:** `status={stor['status']}`, `source={stor['source']}` · "
                f"**Total:** `{stor['total_objects']:,}` objects · **`{stor['total_gib']:,.4f} GiB`** "
                f"(`{stor['total_bytes']:,}` B) · **Shared/Unattributed:** `{stor['unattributed_gib']:,.4f} GiB`"
            ),
            "",
            "| Campaign / Storage Group | Objects | Retained (`GiB`) | Share (`%`) | Est. Monthly USD |",
            "| :--- | ---: | ---: | ---: | ---: |",
        ]
    )

    storage_rows = stor["by_campaign"] or stor["by_top_prefix"]
    if not storage_rows:
        err_note = stor.get("error") or "none"
        lines.append(f"| *(unavailable: {err_note})* | 0 | 0.0000 GiB | 0.00% | $0.00 |")
    else:
        for row in storage_rows[:25]:
            name = row.get("label") or row.get("campaign_id") or row.get("group")
            lines.append(
                f"| `{name}` | {row['object_count']:,} | {row['retained_gib']:,.4f} GiB | "
                f"{row['share_pct']:.2f}% | {_fmt_usd(row['estimated_monthly_storage_usd'])} |"
            )

    return "\n".join(lines) + "\n"


def _load_json_file(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Read-only TestForge FinOps & Research Efficiency Ledger")
    p.add_argument("--ledger", type=Path, default=None, help="Optional JSON campaign cost & receipt ledger path")
    p.add_argument("--bucket-dir", type=Path, default=None, help="Local/FUSE HF Bucket mount path (e.g. ~/bucket)")
    p.add_argument("--bucket-list-file", type=Path, default=None, help="Offline `hf buckets list --recursive` text or JSON inventory")
    p.add_argument(
        "--storage-source",
        choices=("auto", "list-file", "manifest", "fuse", "hf-cli", "none"),
        default="auto",
        help="Backend for HF Bucket storage attribution",
    )
    p.add_argument("--hf-bucket", default=DEFAULT_HF_BUCKET, help="HF Bucket URI identifier")
    p.add_argument("--storage-rate-per-gib-month", type=float, default=0.0, help="Optional $/GiB-month estimate rate")
    p.add_argument("--steady-state-config", type=Path, default=None, help="Optional JSON overriding quoted steady-state rates")
    p.add_argument("--observed-gcp-dph", type=float, default=None, help="Optional directly observed GCP hub $/hr from billing export")
    p.add_argument("--no-live", action="store_true", help="Disable live Vast/HF/Ops-Board network calls")
    p.add_argument("--fuse-timeout-s", type=float, default=8.0, help="Timeout seconds for FUSE directory walk")
    p.add_argument("--bucket-timeout-s", type=float, default=12.0, help="Timeout seconds for `hf buckets list` subprocess")
    p.add_argument("--format", choices=("json", "markdown", "both"), default="markdown")
    p.add_argument("--json-out", type=Path, default=None, help="Optional output path for `finops_ledger_v1` JSON")
    p.add_argument("--md-out", type=Path, default=None, help="Optional output path for Markdown tables")
    return p


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    ledger_spec: list[dict[str, Any]] | None = None
    if args.ledger is not None:
        raw_ledger = _load_json_file(args.ledger.expanduser())
        if isinstance(raw_ledger, Mapping):
            ledger_spec = list(raw_ledger.get("campaigns") or [])
        elif isinstance(raw_ledger, list):
            ledger_spec = list(raw_ledger)
        else:
            raise ValueError(f"Unsupported ledger JSON root type in {args.ledger}")

    steady_override = (
        _load_json_file(args.steady_state_config.expanduser())
        if args.steady_state_config is not None
        else None
    )

    bucket_dir = args.bucket_dir.expanduser() if args.bucket_dir is not None else None
    bucket_list_file = args.bucket_list_file.expanduser() if args.bucket_list_file is not None else None

    report = build_finops_report(
        ledger_spec=ledger_spec,
        bucket_dir=bucket_dir,
        bucket_list_file=bucket_list_file,
        storage_source=args.storage_source,
        hf_bucket=args.hf_bucket,
        storage_rate_per_gib_month_usd=args.storage_rate_per_gib_month,
        allow_live=not bool(args.no_live),
        fuse_timeout_s=args.fuse_timeout_s,
        bucket_timeout_s=args.bucket_timeout_s,
        steady_state_override=steady_override,
        observed_gcp_dph=args.observed_gcp_dph,
    )

    json_text = json.dumps(report, indent=2) + "\n"
    md_text = render_markdown(report)

    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json_text, encoding="utf-8")
    if args.md_out is not None:
        args.md_out.parent.mkdir(parents=True, exist_ok=True)
        args.md_out.write_text(md_text, encoding="utf-8")

    if args.format == "json":
        print(json_text, end="")
    elif args.format == "markdown":
        print(md_text, end="")
    else:
        print(md_text)
        print("```json")
        print(json_text, end="")
        print("```")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
