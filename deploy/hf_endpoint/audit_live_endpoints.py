#!/usr/bin/env python3
"""Read-only HF Inference Endpoint Config & Cost Drift Auditor.

Strictly read-only (never updates, pauses, resumes, scales, or creates any
endpoint, and never prints/logs secret values, credentials, or raw tokens).

Compares live Hugging Face Inference Endpoint configurations against canonical
``deploy/hf_endpoint/deploy.py`` presets:
- Production always-on L4 endpoints: ``herb-150m-rs``, ``herb-380m-rs``,
  ``herb-omni-v3-rs`` (1/1 running replicas, pinned container SHA tags,
  expected model repo & revision, ``HERB_MAX_SEQ_LEN=32768``, ``HERB_PREFIX_KV``
  disabled by default).
- Retired legacy endpoint: ``herb-omni`` (paused with 0 active replicas, $0.00/hr).
- Aggregate HF compute cost guardrail (default ceiling: ``$2.40/hr``).

Emits clean JSON and/or Markdown drift receipts.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import re
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Sequence

HERE = Path(__file__).resolve().parent

DEFAULT_NAMESPACE = "ericlewis"
DEFAULT_MAX_HF_DPH = 2.40
LEGACY_PAUSED_ENDPOINTS: tuple[str, ...] = ("herb-omni",)

HF_INSTANCE_DPH: dict[str, float] = {
    "nvidia-l4": 0.80,
    "nvidia-l40s": 1.80,
    "nvidia-a10g": 1.00,
    "nvidia-a100": 2.50,
    "nvidia-h100": 4.50,
}

_ACTIVE_STATES = frozenset({"running", "updating", "pending", "scaling", "initializing"})
_OFF_VALUES = frozenset({"", "0", "false", "off", "no"})
_SAFE_ENV_ALLOWLIST = frozenset(
    {
        "HERB_MAX_SEQ_LEN",
        "HERB_PREFIX_KV",
        "HERB_WARMUP",
        "HERB_CUDA_GRAPH",
        "HERB_NATIVE_FP8_GEMM",
        "HERB_MODEL_ID",
        "HERB_MODEL_NAME",
        "HERB_MODEL_REVISION",
        "HERB_MODEL_RELEASE_DATE",
        "HERB_SPAN_ADAPTERS_DIR",
        "HERB_BATCH_WAIT_US",
        "HERB_DEVICE",
        "HERB_DTYPE",
    }
)
_INLINE_SECRET_RE = re.compile(
    r"(?:hf_[A-Za-z0-9]{10,}|ghp_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,}"
    r"|sk-[A-Za-z0-9_-]{16,}|Bearer\s+[A-Za-z0-9._~+/=-]{8,})",
    re.IGNORECASE,
)


def utc_now_iso() -> str:
    """Return current UTC timestamp formatted as ISO-8601 with trailing Z."""
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _scrub_text(value: str, *, max_len: int = 240) -> str:
    cleaned = _INLINE_SECRET_RE.sub("<redacted>", str(value))
    cleaned = cleaned.replace("\n", " ").strip()
    if len(cleaned) > max_len:
        return cleaned[: max_len - 3] + "..."
    return cleaned


def _load_deploy_module() -> Any:
    """Load sibling ``deploy/hf_endpoint/deploy.py`` without package assumptions."""
    mod_name = "testforge_hf_deploy_presets"
    cached = sys.modules.get(mod_name)
    if cached is not None:
        return cached
    spec = importlib.util.spec_from_file_location(mod_name, str(HERE / "deploy.py"))
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Unable to load deploy presets from {HERE / 'deploy.py'}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = module
    spec.loader.exec_module(module)
    return module


def _parse_instance_multiplier(instance_size: str) -> int:
    match = re.fullmatch(r"x(\d+)", str(instance_size or "").strip().lower())
    return max(1, int(match.group(1))) if match else 1


def _estimate_endpoint_dph(
    *,
    instance_type: str,
    instance_size: str,
    state: str,
    ready_replica: int,
    min_replica: int,
) -> tuple[float, int]:
    unit_dph = HF_INSTANCE_DPH.get(str(instance_type or "").strip().lower(), 0.0)
    mult = _parse_instance_multiplier(instance_size)
    state_norm = str(state or "").strip().lower()
    if ready_replica > 0:
        active = ready_replica
    elif state_norm in _ACTIVE_STATES:
        active = max(1, min_replica)
    else:
        active = 0
    return round(unit_dph * mult * active, 4), active


def build_expected_specs(
    *,
    include_legacy: bool = True,
) -> dict[str, dict[str, Any]]:
    """Construct canonical endpoint expectations directly from ``deploy.py`` ``DEPLOY_PRESETS``."""
    deploy_mod = _load_deploy_module()
    specs: dict[str, dict[str, Any]] = {}

    for name, preset in deploy_mod.DEPLOY_PRESETS.items():
        preset_env = deploy_mod._parse_kv_entries(preset.get("env"))
        specs[name] = {
            "name": name,
            "role": "production",
            "expected_state": "running",
            "expected_repo": str(preset.get("repo") or ""),
            "expected_revision": str(preset.get("revision") or ""),
            "expected_image_url": str(preset.get("image_url") or ""),
            "expected_instance_type": str(preset.get("instance_type") or "nvidia-l4"),
            "expected_instance_size": str(preset.get("instance_size") or "x1"),
            "expected_min_replica": int(preset.get("min_replica", 1)),
            "expected_ready_replica": 1,
            "expected_max_replica": int(preset.get("max_replica", 5)),
            "expected_max_seq_len": str(preset_env.get("HERB_MAX_SEQ_LEN", "32768")),
            "expected_prefix_kv_off": True,
        }

    if include_legacy:
        for legacy_name in LEGACY_PAUSED_ENDPOINTS:
            specs[legacy_name] = {
                "name": legacy_name,
                "role": "legacy_paused",
                "expected_state": "paused",
                "expected_repo": None,
                "expected_revision": None,
                "expected_image_url": None,
                "expected_instance_type": "nvidia-l4",
                "expected_instance_size": "x1",
                "expected_min_replica": 0,
                "expected_ready_replica": 0,
                "expected_max_replica": None,
                "expected_max_seq_len": None,
                "expected_prefix_kv_off": True,
            }
    return specs


def _default_fetch_endpoint(name: str, namespace: str) -> dict[str, Any]:
    """Read raw endpoint metadata via ``huggingface_hub.get_inference_endpoint``."""
    from huggingface_hub import get_inference_endpoint

    ep = get_inference_endpoint(name=name, namespace=namespace)
    raw = getattr(ep, "raw", None)
    if isinstance(raw, dict) and raw:
        return dict(raw)
    return {
        "name": getattr(ep, "name", name),
        "namespace": getattr(ep, "namespace", namespace),
        "status": {"state": getattr(ep, "status", "unknown")},
    }


def _extract_image_url(raw: dict[str, Any]) -> str:
    model = raw.get("model") if isinstance(raw.get("model"), dict) else {}
    image = model.get("image") if isinstance(model.get("image"), dict) else {}
    custom = image.get("custom") if isinstance(image.get("custom"), dict) else {}
    return str(custom.get("url") or image.get("url") or "").strip()


def _safe_env_subset(raw: dict[str, Any]) -> dict[str, str]:
    """Extract only safe non-secret allowlisted env vars, never logging credentials."""
    deploy_mod = _load_deploy_module()
    raw_env = deploy_mod._extract_existing_env(raw)
    redacted = deploy_mod._redact_env_for_display(raw_env)
    return {
        k: _scrub_text(v, max_len=160)
        for k, v in redacted.items()
        if k in _SAFE_ENV_ALLOWLIST
    }


def _audit_single_endpoint(
    spec: dict[str, Any],
    *,
    namespace: str,
    fetch_fn: Callable[[str, str], dict[str, Any]],
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    name = spec["name"]
    findings: list[dict[str, Any]] = []

    try:
        raw = fetch_fn(name, namespace)
    except Exception as exc:
        err_msg = _scrub_text(f"{type(exc).__name__}: {exc}")
        finding = {
            "endpoint": name,
            "code": "endpoint_fetch_error",
            "severity": "error",
            "message": f"Failed to fetch {namespace}/{name}: {err_msg}",
        }
        findings.append(finding)
        return (
            {
                "name": name,
                "namespace": namespace,
                "role": spec["role"],
                "reachable": False,
                "ok": False,
                "state": "unreachable",
                "repository": None,
                "revision": None,
                "image_url": None,
                "instance_type": None,
                "instance_size": None,
                "min_replica": 0,
                "max_replica": 0,
                "ready_replica": 0,
                "target_replica": 0,
                "active_replicas": 0,
                "est_dph": 0.0,
                "env": {},
                "drift_codes": ["endpoint_fetch_error"],
                "error": err_msg,
            },
            findings,
        )

    compute = raw.get("compute") if isinstance(raw.get("compute"), dict) else {}
    scaling = compute.get("scaling") if isinstance(compute.get("scaling"), dict) else {}
    model = raw.get("model") if isinstance(raw.get("model"), dict) else {}
    status_obj = raw.get("status") if isinstance(raw.get("status"), dict) else {}

    state = str(status_obj.get("state") or "unknown").strip().lower()
    ready_rep = int(status_obj.get("readyReplica") or 0)
    target_rep = int(status_obj.get("targetReplica") or 0)
    min_rep = int(scaling.get("minReplica") or 0)
    max_rep = int(scaling.get("maxReplica") or 0)
    inst_type = str(compute.get("instanceType") or "").strip()
    inst_size = str(compute.get("instanceSize") or "").strip()
    repo = str(model.get("repository") or "").strip()
    revision = str(model.get("revision") or "").strip()
    image_url = _extract_image_url(raw)

    deploy_mod = _load_deploy_module()
    raw_env = deploy_mod._extract_existing_env(raw)
    safe_env = _safe_env_subset(raw)

    est_dph, active_reps = _estimate_endpoint_dph(
        instance_type=inst_type,
        instance_size=inst_size,
        state=state,
        ready_replica=ready_rep,
        min_replica=min_rep,
    )

    def _add_finding(code: str, msg: str, *, severity: str = "error") -> None:
        findings.append(
            {
                "endpoint": name,
                "code": code,
                "severity": severity,
                "message": _scrub_text(msg),
            }
        )

    if state != spec["expected_state"]:
        _add_finding(
            "state_drift",
            f"Expected state '{spec['expected_state']}', observed '{state}'.",
        )

    if spec["role"] == "production":
        if ready_rep != spec["expected_ready_replica"] or min_rep != spec["expected_min_replica"]:
            _add_finding(
                "replica_bounds_drift",
                f"Expected min=1/ready=1 replicas, observed min={min_rep}, ready={ready_rep}, max={max_rep}.",
            )
        if max_rep > int(spec["expected_max_replica"]) or max_rep < min_rep:
            _add_finding(
                "max_replica_drift",
                f"Expected maxReplica in [{min_rep}, {spec['expected_max_replica']}], observed {max_rep}.",
            )
        if spec["expected_image_url"] and image_url != spec["expected_image_url"]:
            _add_finding(
                "image_pin_drift",
                f"Expected image '{spec['expected_image_url']}', observed '{image_url or '<none>'}'.",
            )
        if spec["expected_repo"] and repo != spec["expected_repo"]:
            _add_finding(
                "repo_drift",
                f"Expected repo '{spec['expected_repo']}', observed '{repo or '<none>'}'.",
            )
        if spec["expected_revision"] and revision != spec["expected_revision"]:
            _add_finding(
                "revision_drift",
                f"Expected revision '{spec['expected_revision']}', observed '{revision or '<none>'}'.",
            )
        if inst_type != spec["expected_instance_type"] or inst_size != spec["expected_instance_size"]:
            _add_finding(
                "instance_drift",
                f"Expected {spec['expected_instance_type']} {spec['expected_instance_size']}, "
                f"observed {inst_type or '?'} {inst_size or '?'}.",
            )
        obs_max_seq = str(raw_env.get("HERB_MAX_SEQ_LEN") or "").strip()
        if obs_max_seq != spec["expected_max_seq_len"]:
            _add_finding(
                "max_seq_len_drift",
                f"Expected HERB_MAX_SEQ_LEN={spec['expected_max_seq_len']}, observed '{obs_max_seq or '<unset>'}'.",
            )
    else:
        if ready_rep != 0 or active_reps != 0:
            _add_finding(
                "legacy_replica_active_drift",
                f"Legacy endpoint '{name}' must have 0 active/ready replicas (min={min_rep}, ready={ready_rep}, active={active_reps}).",
            )
        elif min_rep != 0:
            _add_finding(
                "legacy_dormant_min_replica",
                f"Legacy paused endpoint '{name}' has ready=0 ($0.00/hr) with dormant minReplica={min_rep} if unpaused.",
                severity="warning",
            )

    if spec.get("expected_prefix_kv_off", True) and "HERB_PREFIX_KV" in raw_env:
        kv_val = str(raw_env.get("HERB_PREFIX_KV") or "").strip().lower()
        if kv_val not in _OFF_VALUES:
            _add_finding(
                "prefix_kv_enabled_drift",
                f"Expected HERB_PREFIX_KV OFF by default, observed '{raw_env.get('HERB_PREFIX_KV')}'.",
            )

    errors = [f for f in findings if f["severity"] == "error"]
    drift_codes = [f["code"] for f in errors]
    warning_codes = [f["code"] for f in findings if f["severity"] == "warning"]
    record = {
        "name": name,
        "namespace": namespace,
        "role": spec["role"],
        "reachable": True,
        "ok": len(errors) == 0,
        "state": state,
        "repository": repo or None,
        "revision": revision or None,
        "image_url": image_url or None,
        "instance_type": inst_type or None,
        "instance_size": inst_size or None,
        "min_replica": min_rep,
        "max_replica": max_rep,
        "ready_replica": ready_rep,
        "target_replica": target_rep,
        "active_replicas": active_reps,
        "est_dph": est_dph,
        "env": safe_env,
        "drift_codes": drift_codes,
        "warning_codes": warning_codes,
        "error": None,
    }
    return record, findings


def audit_live_endpoints(
    *,
    namespace: str = DEFAULT_NAMESPACE,
    max_hf_dph: float = DEFAULT_MAX_HF_DPH,
    include_legacy: bool = True,
    fetch_fn: Callable[[str, str], dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Compare live HF Inference Endpoints against ``deploy.py`` presets and cost cap."""
    fetcher = fetch_fn or _default_fetch_endpoint
    specs = build_expected_specs(include_legacy=include_legacy)

    endpoints: list[dict[str, Any]] = []
    findings: list[dict[str, Any]] = []
    for name, spec in specs.items():
        rec, ep_findings = _audit_single_endpoint(
            spec,
            namespace=namespace,
            fetch_fn=fetcher,
        )
        endpoints.append(rec)
        findings.extend(ep_findings)

    total_hf_dph = round(sum(float(ep["est_dph"]) for ep in endpoints), 4)
    ceiling = round(float(max_hf_dph), 4)
    cost_ok = total_hf_dph <= ceiling
    if not cost_ok:
        findings.append(
            {
                "endpoint": "*",
                "code": "cost_guardrail_exceeded",
                "severity": "error",
                "message": (
                    f"Aggregate HF compute burn ${total_hf_dph:.2f}/hr exceeds "
                    f"guardrail ceiling ${ceiling:.2f}/hr."
                ),
            }
        )

    errors = [f for f in findings if f["severity"] == "error"]
    warnings = [f for f in findings if f["severity"] == "warning"]
    ok = len(errors) == 0 and cost_ok
    return {
        "schema_version": "hf_endpoint_drift_audit_v1",
        "generated_at_utc": utc_now_iso(),
        "read_only": True,
        "namespace": namespace,
        "ok": ok,
        "cost": {
            "total_hf_dph": total_hf_dph,
            "max_hf_dph": ceiling,
            "cost_ok": cost_ok,
            "headroom_dph": round(ceiling - total_hf_dph, 4),
        },
        "summary": {
            "endpoint_count": len(endpoints),
            "compliant_count": sum(1 for ep in endpoints if ep["ok"]),
            "drifted_count": sum(1 for ep in endpoints if not ep["ok"]),
            "finding_count": len(errors),
            "warning_count": len(warnings),
            "active_prod_replicas": sum(
                ep["active_replicas"] for ep in endpoints if ep["role"] == "production"
            ),
            "legacy_active_replicas": sum(
                ep["active_replicas"] for ep in endpoints if ep["role"] == "legacy_paused"
            ),
        },
        "findings": findings,
        "endpoints": endpoints,
    }


def render_markdown(report: dict[str, Any]) -> str:
    """Render an HF Inference Endpoint drift audit receipt into Markdown tables."""
    cost = report["cost"]
    s = report["summary"]
    lines: list[str] = [
        "# TestForge HF Inference Endpoint Drift & Cost Guardrail Audit",
        "",
        f"- **Generated (UTC):** `{report['generated_at_utc']}`",
        f"- **Namespace:** `{report['namespace']}`",
        f"- **Overall Gate:** `{'PASS' if report['ok'] else 'FAIL'}` ({s['compliant_count']}/{s['endpoint_count']} compliant, {s['finding_count']} findings)",
        f"- **HF Compute Burn:** `${cost['total_hf_dph']:.2f}/hr` (guardrail ceiling `${cost['max_hf_dph']:.2f}/hr`, `{'WITHIN CAP' if cost['cost_ok'] else 'EXCEEDED'}`)",
        "",
        "## Endpoints vs Canonical `deploy/hf_endpoint/deploy.py` Presets",
        "",
        "| Endpoint | Role | State | Replicas (ready/min/max) | GPU | Image | `HERB_MAX_SEQ_LEN` | `HERB_PREFIX_KV` | Burn ($/hr) | Drift |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | ---: | --- |",
    ]

    for ep in report["endpoints"]:
        env = ep.get("env") or {}
        img = ep.get("image_url") or "—"
        max_seq = env.get("HERB_MAX_SEQ_LEN", "—")
        prefix_kv = env.get("HERB_PREFIX_KV", "off (unset)")
        rep_str = f"{ep['ready_replica']}/{ep['min_replica']}/{ep['max_replica']}"
        gpu_str = f"{ep['instance_type'] or '—'} {ep['instance_size'] or ''}".strip()
        drift_str = "OK" if ep["ok"] else ", ".join(ep["drift_codes"])
        lines.append(
            f"| `{ep['name']}` | `{ep['role']}` | `{ep['state']}` | `{rep_str}` | `{gpu_str}` | "
            f"`{img}` | `{max_seq}` | `{prefix_kv}` | ${ep['est_dph']:.2f} | `{drift_str}` |"
        )

    lines.extend(["", "## Findings", ""])
    if report["findings"]:
        for f in report["findings"]:
            lines.append(f"- **[{f['code']}]** (`{f['endpoint']}`): {f['message']}")
    else:
        lines.append(
            "- `0` config, image-pin, replica, env-var, or HF compute cost drift findings detected."
        )
    lines.append("")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Read-only HF Inference Endpoint config & cost drift auditor."
    )
    parser.add_argument("--namespace", default=DEFAULT_NAMESPACE)
    parser.add_argument(
        "--max-dph",
        type=float,
        default=DEFAULT_MAX_HF_DPH,
        help=f"HF compute hourly spend ceiling in USD (default: {DEFAULT_MAX_HF_DPH:.2f}).",
    )
    parser.add_argument(
        "--no-legacy",
        action="store_true",
        help="Skip legacy paused endpoint checks (e.g. herb-omni).",
    )
    parser.add_argument(
        "--format",
        choices=("markdown", "json", "both"),
        default="markdown",
        help="Output format for stdout (default: markdown).",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Shortcut for --format json.",
    )
    parser.add_argument("--json-out", type=Path, default=None)
    parser.add_argument("--markdown-out", type=Path, default=None)
    args = parser.parse_args(argv)

    report = audit_live_endpoints(
        namespace=args.namespace,
        max_hf_dph=args.max_dph,
        include_legacy=not args.no_legacy,
    )
    md_text = render_markdown(report)
    json_text = json.dumps(report, indent=2)

    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json_text + "\n", encoding="utf-8")
    if args.markdown_out is not None:
        args.markdown_out.parent.mkdir(parents=True, exist_ok=True)
        args.markdown_out.write_text(md_text + "\n", encoding="utf-8")

    fmt = "json" if args.json else args.format
    if fmt == "json":
        print(json_text)
    elif fmt == "both":
        print(md_text)
        print("\n--- JSON ---\n")
        print(json_text)
    else:
        print(md_text)

    return 0 if report["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
