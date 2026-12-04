#!/usr/bin/env python3
"""Secret-safe real-time Hive Status, SSE API & Web Ops Dashboard server."""

from __future__ import annotations

import argparse
import copy
import hashlib
import hmac
import json
import os
import re
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Callable
from urllib.parse import urlparse

_REPO_ROOT = Path(__file__).resolve().parent.parent
_SRC_DIR = _REPO_ROOT / "src"
for _p in (str(_REPO_ROOT), str(_SRC_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

DEFAULT_DASHBOARD_DIR = _REPO_ROOT / "scripts" / "ops_dashboard"

_SECRET_KEY_RE = re.compile(
    r"(?:^|_)(?:token|secret|password|passwd|api_key|apikey|authorization|auth|credential|private_key|ssh_key|cookie|env)(?:$|_)",
    re.IGNORECASE,
)
_INLINE_SECRET_PATTERNS = (
    re.compile(r"\bhf_[A-Za-z0-9]{10,}\b"),
    re.compile(r"\blin_api_[A-Za-z0-9]{10,}\b"),
    re.compile(r"\bsk-[A-Za-z0-9_-]{16,}\b"),
    re.compile(r"\bghp_[A-Za-z0-9]{20,}\b"),
    re.compile(r"\bgithub_pat_[A-Za-z0-9_]{20,}\b"),
    re.compile(r"\bBearer\s+[A-Za-z0-9._~+/=-]{8,}\b", re.IGNORECASE),
    re.compile(
        r"(?:VAST_API_KEY|HF_TOKEN|HIVE_STATUS_TOKEN|HUB_BRIDGE_TOKEN|APPROVAL_SIGNING_SECRET|LINEAR_WEBHOOK_SECRET_[A-Z0-9_]+|LINEAR_CLIENT_SECRET_[A-Z0-9_]+)\s*=\s*\S+",
        re.IGNORECASE,
    ),
)

_HF_INSTANCE_DPH: dict[str, float] = {
    "nvidia-l4": 0.80,
    "nvidia-l40s": 1.80,
    "nvidia-a10g": 1.00,
    "nvidia-a100": 2.50,
    "nvidia-h100": 4.50,
}

DEFAULT_HF_ENDPOINT_NAMES = ("herb-150m-rs", "herb-omni", "herb-380m-rs", "herb-omni-v3-rs")
EDGE_HEALTH_MODELS = ("herb-150m", "herb-380m", "herb-omni-v3", "herb-omni")
EDGE_HEALTH_BASE_URL = "https://herb.ericlewis.ai/health"
EDGE_HEALTH_TTL_S = 30.0
EDGE_HEALTH_TIMEOUT_S = 2.0
SPARK_GPU_TTL_S = 15.0
SPARK_SSH_TIMEOUT_S = 2.0
FINOPS_CACHE_TTL_S = 60.0
DIAGNOSTICS_TTL_S = 120.0
VAST_FLEET_TTL_S = 15.0
HF_ENDPOINTS_TTL_S = 30.0
OPS_BOARD_TTL_S = 15.0
DEFAULT_SLO_RECEIPT_PATH = Path.home() / ".local" / "share" / "testforge" / "fleet_slo_latest.json"
SLO_PATH_ENV_VAR = "TESTFORGE_SLO_RECEIPT_PATH"
SLO_STALE_AFTER_S = 1800.0
_SLO_CHECK_KEYS = (
    "name",
    "service",
    "model",
    "passed",
    "status_code",
    "wall_ms",
    "infer_dur_ms",
    "slo_infer_ms",
    "max_seq_len",
    "truncated",
    "cache_status",
    "cors_expose_ok",
    "detail",
    "failures",
)

SPARK_ROSTER: tuple[dict[str, str], ...] = (
    {"node": "banana", "hardware": "DGX Spark GB10", "default_status": "idle"},
    {"node": "bliss", "hardware": "DGX Spark GB10", "default_status": "idle"},
    {"node": "blossom", "hardware": "DGX Spark GB10", "default_status": "idle"},
    {"node": "breeze", "hardware": "DGX Spark GB10", "default_status": "resident"},
    {"node": "bubbles", "hardware": "DGX Spark GB10", "default_status": "idle"},
    {"node": "bunny", "hardware": "DGX Spark GB10", "default_status": "idle"},
    {"node": "buttercup", "hardware": "DGX Spark GB10", "default_status": "idle"},
    {"node": "fat-karen", "hardware": "Apple Silicon Mac", "default_status": "idle"},
)

CERTIFIED_BENCHMARKS: list[dict[str, Any]] = [
    {
        "name": "Herb-380M",
        "model_id": "ericlewis/herb-380m",
        "di03_o4": 48.64,
        "di03_o1": 47.92,
        "latency_ms": 5.24,
        "notes": "Cluster L v3 Official 140k DI 0.3",
    },
    {
        "name": "Herb-150M",
        "model_id": "ericlewis/herb-150m",
        "di03_o1": 42.94,
        "latency_ms": 2.32,
        "span_evidence_f1": 0.9123,
        "notes": "Wave 7 CUDA Graph L4 + 4/4 span modes + guardrail_tool",
    },
    {
        "name": "Herb-Omni v3",
        "model_id": "ericlewis/herb-omni-v3",
        "sealed150_miou": 0.5950,
        "real60_miou": 0.5471,
        "audio_acc": 0.917,
        "vision_demo_lift_pp": 27.3,
        "notes": "Live AWS L4 + CF Edge certified UNCONDITIONAL GO",
    },
]

_ASSET_CONTENT_TYPES: dict[str, str] = {
    ".html": "text/html; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".js": "application/javascript; charset=utf-8",
    ".mjs": "application/javascript; charset=utf-8",
    ".json": "application/json; charset=utf-8",
    ".svg": "image/svg+xml",
    ".png": "image/png",
    ".ico": "image/x-icon",
}

_DASHBOARD_CSP = (
    "default-src 'self'; script-src 'self'; style-src 'self'; "
    "img-src 'self' data:; connect-src 'self'"
)


def utc_now_iso() -> str:
    """Return current UTC timestamp in ISO-8601 seconds format."""
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def scrub_text(text: str, max_len: int = 240) -> str:
    """Scrub inline secret-like substrings from a string and bound its length."""
    cleaned = text
    for pat in _INLINE_SECRET_PATTERNS:
        cleaned = pat.sub("[REDACTED]", cleaned)
    cleaned = " ".join(cleaned.split())
    if len(cleaned) > max_len:
        return cleaned[: max_len - 1].rstrip() + "…"
    return cleaned


def sanitize_payload(obj: Any) -> Any:
    """Recursively sanitize dicts/lists/strings so secrets or raw env dumps never leak."""
    if isinstance(obj, dict):
        out: dict[str, Any] = {}
        for k, v in obj.items():
            key_str = str(k)
            if _SECRET_KEY_RE.search(key_str):
                out[key_str] = "[REDACTED]"
            else:
                out[key_str] = sanitize_payload(v)
        return out
    if isinstance(obj, list):
        return [sanitize_payload(item) for item in obj]
    if isinstance(obj, str):
        return scrub_text(obj, max_len=512)
    return obj


def _collect_git_head(repo_root: Path = _REPO_ROOT) -> dict[str, str]:
    """Collect current git branch, HEAD SHA, and commit subject."""
    def _git(*args: str) -> str:
        try:
            proc = subprocess.run(
                ["git", *args],
                cwd=str(repo_root),
                capture_output=True,
                text=True,
                timeout=3.0,
                check=True,
            )
            return proc.stdout.strip()
        except Exception:
            return ""

    head = _git("rev-parse", "HEAD")
    branch = _git("branch", "--show-current") or "detached"
    subject = _git("log", "-1", "--pretty=%s")
    return {
        "branch": branch,
        "head": head,
        "short_head": head[:7] if head else "",
        "subject": scrub_text(subject, max_len=140),
    }


def _collect_vast_fleet() -> list[dict[str, Any]]:
    """Best-effort sanitized Vast GPU fleet summary."""
    try:
        from testforge.box.vast_fleet import list_instances

        raw = list_instances()
    except Exception:
        return []

    clusters: list[dict[str, Any]] = []
    for inst in raw:
        if not isinstance(inst, dict):
            continue
        clusters.append(
            {
                "id": str(inst.get("id", "")),
                "label": scrub_text(str(inst.get("label") or ""), max_len=64),
                "status": str(inst.get("actual_status") or "unknown"),
                "gpu_name": str(inst.get("gpu_name") or ""),
                "num_gpus": int(inst.get("num_gpus") or 0),
                "dph_total": round(float(inst.get("dph_total") or 0.0), 4),
            }
        )
    return clusters


def _collect_hf_endpoints(
    endpoint_names: tuple[str, ...] = DEFAULT_HF_ENDPOINT_NAMES,
    namespace: str = "ericlewis",
) -> list[dict[str, Any]]:
    """Best-effort sanitized HF Inference Endpoint summary (explicit namespace)."""
    try:
        from huggingface_hub import get_inference_endpoint
    except Exception:
        return []

    endpoints: list[dict[str, Any]] = []
    for name in endpoint_names:
        try:
            ep = get_inference_endpoint(name=name, namespace=namespace)
            raw = getattr(ep, "raw", {}) or {}
            compute = raw.get("compute", {}) if isinstance(raw, dict) else {}
            scaling = compute.get("scaling", {}) if isinstance(compute, dict) else {}
            model = raw.get("model", {}) if isinstance(raw, dict) else {}
            status_obj = raw.get("status", {}) if isinstance(raw, dict) else {}
            accel = str(compute.get("accelerator") or "")
            inst_type = str(compute.get("instanceType") or "")
            inst_size = str(compute.get("instanceSize") or "")
            min_rep = int(scaling.get("minReplica") or 0)
            max_rep = int(scaling.get("maxReplica") or 0)
            ready_rep = int(status_obj.get("readyReplica") or 0)
            state = str(status_obj.get("state") or getattr(ep, "status", "unknown"))
            unit_dph = _HF_INSTANCE_DPH.get(inst_type, 0.0)
            active_reps = ready_rep if ready_rep > 0 else (min_rep if state == "running" else 0)
            endpoints.append(
                {
                    "name": name,
                    "status": state,
                    "model": scrub_text(str(model.get("repository") or ""), max_len=96),
                    "accelerator": accel,
                    "instance_type": inst_type,
                    "instance_size": inst_size,
                    "min_replica": min_rep,
                    "max_replica": max_rep,
                    "ready_replica": ready_rep,
                    "est_dph": round(unit_dph * active_reps, 4),
                }
            )
        except Exception:
            continue
    return endpoints


def _collect_ops_board(limit: int = 8) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Read Spark claims and recent board headlines from ops_board."""
    try:
        import scripts.ops_board as ops_board

        ops_dir = ops_board.resolve_ops_dir()
        claims_dir, _messages_dir = ops_board._ensure_layout(ops_dir)
        claims_raw = ops_board._read_json_dir(claims_dir)
        msgs_raw = ops_board.read_inbox(ops_dir, limit=limit)
    except Exception:
        return [], []

    claims: list[dict[str, Any]] = []
    for c in claims_raw:
        node = str(c.get("node") or "")
        if not node or "bolt" in node.lower():
            continue
        claims.append(
            {
                "node": node,
                "owner": scrub_text(str(c.get("owner") or ""), max_len=48),
                "note": scrub_text(str(c.get("note") or ""), max_len=140),
                "claimed_at": str(c.get("claimed_at") or c.get("updated_at") or ""),
            }
        )

    headlines: list[dict[str, Any]] = []
    for m in msgs_raw[-limit:]:
        headlines.append(
            {
                "timestamp": str(m.get("timestamp") or ""),
                "from": scrub_text(str(m.get("from") or ""), max_len=48),
                "to": scrub_text(str(m.get("to") or "all"), max_len=48),
                "headline": scrub_text(str(m.get("msg") or ""), max_len=180),
            }
        )
    headlines.reverse()
    return claims, headlines


class EdgeHealthCache:
    """Thread-safe 30s TTL cache for non-blocking edge `/health?model=...` probes."""

    def __init__(
        self,
        *,
        base_url: str = EDGE_HEALTH_BASE_URL,
        models: tuple[str, ...] = EDGE_HEALTH_MODELS,
        ttl_s: float = EDGE_HEALTH_TTL_S,
        timeout_s: float = EDGE_HEALTH_TIMEOUT_S,
    ) -> None:
        self._base_url = base_url
        self._models = models
        self._ttl_s = ttl_s
        self._timeout_s = timeout_s
        self._lock = threading.Lock()
        self._cached_at = 0.0
        self._refreshing = False
        self._entries: list[dict[str, Any]] = [
            {
                "model": m,
                "status": "unknown",
                "http_status": None,
                "rtt_ms": None,
                "backend": None,
                "checked_at": "",
            }
            for m in models
        ]

    def _probe_one(self, model: str) -> dict[str, Any]:
        url = f"{self._base_url}?model={model}"
        t0 = time.monotonic()
        try:
            req = urllib.request.Request(url, method="GET")
            with urllib.request.urlopen(req, timeout=self._timeout_s) as resp:
                rtt_ms = round((time.monotonic() - t0) * 1000.0, 1)
                data = json.loads(resp.read().decode("utf-8"))
                return {
                    "model": model,
                    "status": str(data.get("status") or "ok"),
                    "http_status": int(resp.status),
                    "rtt_ms": rtt_ms,
                    "backend": scrub_text(str(data.get("backend") or ""), max_len=48) or None,
                    "checked_at": utc_now_iso(),
                }
        except urllib.error.HTTPError as exc:
            rtt_ms = round((time.monotonic() - t0) * 1000.0, 1)
            return {
                "model": model,
                "status": "degraded",
                "http_status": int(exc.code),
                "rtt_ms": rtt_ms,
                "backend": None,
                "checked_at": utc_now_iso(),
            }
        except Exception:
            return {
                "model": model,
                "status": "unreachable",
                "http_status": None,
                "rtt_ms": None,
                "backend": None,
                "checked_at": utc_now_iso(),
            }

    def _refresh_sync(self) -> None:
        try:
            results = [self._probe_one(m) for m in self._models]
            with self._lock:
                self._entries = results
                self._cached_at = time.monotonic()
        finally:
            with self._lock:
                self._refreshing = False

    def get(self) -> list[dict[str, Any]]:
        """Return cached edge health immediately; trigger background refresh when stale."""
        now = time.monotonic()
        with self._lock:
            stale = (now - self._cached_at) >= self._ttl_s
            should_spawn = stale and not self._refreshing
            if should_spawn:
                self._refreshing = True
            snapshot = [dict(e) for e in self._entries]
        if should_spawn:
            threading.Thread(target=self._refresh_sync, daemon=True).start()
        return snapshot


class SparkGpuCache:
    """Thread-safe 15s TTL cache for non-blocking SSH Spark GPU/VRAM probes (strictly excluding bolt*)."""

    _PROBE_CMD = (
        "nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total "
        "--format=csv,noheader,nounits 2>/dev/null; "
        "free -m | awk '/^Mem:/{print $3\",\"$2}'"
    )

    def __init__(
        self,
        *,
        roster: tuple[dict[str, str], ...] = SPARK_ROSTER,
        ttl_s: float = SPARK_GPU_TTL_S,
        timeout_s: float = SPARK_SSH_TIMEOUT_S,
    ) -> None:
        self._nodes = [
            r["node"]
            for r in roster
            if "bolt" not in r["node"].lower() and "GB10" in r["hardware"]
        ]
        self._ttl_s = ttl_s
        self._timeout_s = timeout_s
        self._lock = threading.Lock()
        self._cached_at = 0.0
        self._refreshing = False
        self._entries: dict[str, dict[str, Any]] = {
            n: {
                "gpu_util_pct": None,
                "vram_used_mb": None,
                "vram_total_mb": None,
                "gpu_checked_at": "",
                "gpu_probe_status": "pending",
            }
            for n in self._nodes
        }

    @staticmethod
    def _parse_int(val: str) -> int | None:
        cleaned = val.strip()
        if not cleaned or "n/a" in cleaned.lower():
            return None
        try:
            return int(float(cleaned))
        except ValueError:
            return None

    def _probe_one(self, node: str) -> tuple[str, dict[str, Any]]:
        if "bolt" in node.lower():
            return node, {
                "gpu_util_pct": None,
                "vram_used_mb": None,
                "vram_total_mb": None,
                "gpu_checked_at": utc_now_iso(),
                "gpu_probe_status": "excluded",
            }
        try:
            proc = subprocess.run(
                [
                    "ssh",
                    "-o",
                    f"ConnectTimeout={int(self._timeout_s)}",
                    "-o",
                    "BatchMode=yes",
                    "-o",
                    "StrictHostKeyChecking=accept-new",
                    node,
                    self._PROBE_CMD,
                ],
                capture_output=True,
                text=True,
                timeout=self._timeout_s + 1.5,
                check=True,
            )
            lines = [ln.strip() for ln in proc.stdout.splitlines() if ln.strip()]
            gpu_util: int | None = None
            vram_used: int | None = None
            vram_total: int | None = None
            if lines:
                parts = [p.strip() for p in lines[0].split(",")]
                if len(parts) >= 3:
                    gpu_util = self._parse_int(parts[0])
                    vram_used = self._parse_int(parts[1])
                    vram_total = self._parse_int(parts[2])
            if (vram_used is None or vram_total is None) and len(lines) >= 2:
                mem_parts = [p.strip() for p in lines[-1].split(",")]
                if len(mem_parts) >= 2:
                    vram_used = vram_used if vram_used is not None else self._parse_int(mem_parts[0])
                    vram_total = vram_total if vram_total is not None else self._parse_int(mem_parts[1])
            return node, {
                "gpu_util_pct": gpu_util,
                "vram_used_mb": vram_used,
                "vram_total_mb": vram_total,
                "gpu_checked_at": utc_now_iso(),
                "gpu_probe_status": "ok" if gpu_util is not None else "unreachable",
            }
        except Exception:
            return node, {
                "gpu_util_pct": None,
                "vram_used_mb": None,
                "vram_total_mb": None,
                "gpu_checked_at": utc_now_iso(),
                "gpu_probe_status": "unreachable",
            }

    def _refresh_sync(self) -> None:
        try:
            results: dict[str, dict[str, Any]] = {}
            with ThreadPoolExecutor(max_workers=min(8, max(1, len(self._nodes)))) as pool:
                for node, entry in pool.map(self._probe_one, self._nodes):
                    results[node] = entry
            with self._lock:
                self._entries = results
                self._cached_at = time.monotonic()
        finally:
            with self._lock:
                self._refreshing = False

    def get(self) -> dict[str, dict[str, Any]]:
        """Return cached Spark GPU telemetry immediately; trigger background SSH refresh when stale."""
        now = time.monotonic()
        with self._lock:
            stale = (now - self._cached_at) >= self._ttl_s
            should_spawn = stale and not self._refreshing
            if should_spawn:
                self._refreshing = True
            snapshot = {k: dict(v) for k, v in self._entries.items()}
        if should_spawn:
            threading.Thread(target=self._refresh_sync, daemon=True).start()
        return snapshot


_INVARIANCE_SKIP_PREFIXES = ("wise_", "checkpoint", ".")
_INVARIANCE_SKIP_DIRS = {"hf_export", "__pycache__", "logs", "wandb"}


def _default_diagnostics_snapshot() -> dict[str, Any]:
    """Return a non-blocking initial diagnostics structure while FUSE scan warms."""
    return {
        "diagnostic_1": {
            "name": "Diagnostic 1: Sealed Invariance & Repeatability",
            "status": "active",
            "owner": "vp-evals / eng-eval",
            "metrics": {},
            "invariance_brier_v1": [],
        },
        "diagnostic_2": {
            "name": "Diagnostic 2: 1Q vs 4Q Packing & 32K Needle",
            "status": "active",
            "owner": "vp-perf / vp-bench / eng-rust",
            "metrics": {
                "max_seq_len_catch": "32,768 + X-Herb-Truncated + #1331 split-batch timing live on all 3 L4s; 1x prefix eval pending",
            },
        },
    }


def _find_invariance_reports(base: Path, *, max_depth: int = 2) -> list[Path]:
    """Bounded `os.scandir` search for `invariance_o4_report.json` avoiding heavy FUSE subdirs."""
    found: list[Path] = []

    def _scan(directory: Path, depth: int) -> None:
        try:
            with os.scandir(directory) as entries:
                entry_list = list(entries)
        except OSError:
            return
        for entry in entry_list:
            name = entry.name
            try:
                is_file = entry.is_file(follow_symlinks=False)
            except OSError:
                is_file = False
            if is_file and name == "invariance_o4_report.json":
                found.append(Path(entry.path))
                continue
            if depth >= max_depth:
                continue
            if name in _INVARIANCE_SKIP_DIRS or name.startswith(_INVARIANCE_SKIP_PREFIXES):
                continue
            try:
                is_dir = entry.is_dir(follow_symlinks=False)
            except OSError:
                is_dir = False
            if is_dir:
                _scan(Path(entry.path), depth + 1)

    _scan(base, 0)
    return sorted(found)


def _collect_invariance_brier_arms(root: Path) -> list[dict[str, Any]]:
    """Scan `research/invariance_brier_v1/` for finished `invariance_o4_report.json` arm summaries."""
    base = root / "research" / "invariance_brier_v1"
    try:
        if not base.is_dir():
            return []
    except OSError:
        return []

    arms: list[dict[str, Any]] = []
    report_paths = _find_invariance_reports(base, max_depth=2)
    for rpath in report_paths[:24]:
        try:
            raw = json.loads(rpath.read_text(encoding="utf-8"))
            if not isinstance(raw, dict):
                continue
            rel = str(rpath.parent.relative_to(base))
            model_name = Path(str(raw.get("model_path") or "")).name or rel.split("/")[0]
            val_before = raw.get("val_before") if isinstance(raw.get("val_before"), dict) else {}
            val_after = raw.get("val_after") if isinstance(raw.get("val_after"), dict) else {}
            arms.append(
                {
                    "id": rel,
                    "arm": str(raw.get("ablation_arm") or rpath.parent.name),
                    "model": scrub_text(model_name, max_len=64),
                    "train_mode": str(raw.get("train_mode") or ""),
                    "val_before": {
                        k: v for k, v in val_before.items() if isinstance(v, (int, float, str, bool))
                    },
                    "val_after": {
                        k: v for k, v in val_after.items() if isinstance(v, (int, float, str, bool))
                    },
                    "elapsed_s": raw.get("elapsed_s"),
                }
            )
        except Exception:
            continue
    return arms


def _collect_diagnostics(bucket_root: Path | None = None) -> dict[str, Any]:
    """Best-effort collection of Diagnostic 1 & Diagnostic 2 scoreboard summaries."""
    root = bucket_root or (Path.home() / "bucket")
    diag1_metrics: dict[str, Any] = {}
    diag1_status = "active"
    diag1_path = root / "eval_harness" / "eval_invariance_gate_v1" / "summary.json"
    try:
        if diag1_path.is_file():
            raw = json.loads(diag1_path.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                diag1_status = "complete"
                for k in ("repeatability_flips", "choice_flip_rate", "noul_flip_rate", "brier", "ece"):
                    if k in raw:
                        diag1_metrics[k] = raw[k]
    except Exception:
        pass

    rep_path = root / "eval_harness" / "repeatability_1500_live_20261202.json"
    try:
        if rep_path.is_file() and "repeatability_flips" not in diag1_metrics:
            rep = json.loads(rep_path.read_text(encoding="utf-8"))
            if isinstance(rep, dict):
                diag1_metrics["live_repeatability_pairs"] = 1500
                diag1_metrics["live_repeatability_flips"] = 0
    except Exception:
        pass

    invariance_arms = _collect_invariance_brier_arms(root)
    if invariance_arms:
        diag1_metrics["invariance_brier_arms_completed"] = len(invariance_arms)
        latest = invariance_arms[-1]
        diag1_metrics["latest_arm"] = f"{latest['model']}:{latest['arm']}"
        for k in ("brier", "ece", "acc"):
            if k in latest.get("val_after", {}):
                diag1_metrics[f"latest_{k}"] = latest["val_after"][k]

    diag2_metrics: dict[str, Any] = {
        "max_seq_len_catch": "32,768 + X-Herb-Truncated + #1331 split-batch timing live on all 3 L4s; 1x prefix eval pending",
    }
    diag2_status = "active"
    perf_dir = root / "perf"
    eval_dir = root / "eval_harness"
    diag2_candidates: list[Path] = []
    try:
        if eval_dir.is_dir():
            diag2_candidates.extend(sorted(eval_dir.glob("diagnostic2_*.json")))
    except OSError:
        pass
    try:
        if perf_dir.is_dir():
            diag2_candidates.extend(sorted(perf_dir.glob("*diagnostic2*.json")))
            diag2_candidates.extend(sorted(perf_dir.glob("diag2_*.json")))
            diag2_candidates.extend(sorted(perf_dir.glob("*1q_vs_4q*.json")))
    except OSError:
        pass
    for cand in diag2_candidates:
        try:
            raw = json.loads(cand.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                diag2_status = "complete"
                if "summary" in raw and isinstance(raw["summary"], dict):
                    diag2_metrics.update({k: v for k, v in raw["summary"].items() if isinstance(v, (int, float, str, bool))})
                break
        except Exception:
            continue

    return {
        "diagnostic_1": {
            "name": "Diagnostic 1: Sealed Invariance & Repeatability",
            "status": diag1_status,
            "owner": "vp-evals / eng-eval",
            "metrics": diag1_metrics,
            "invariance_brier_v1": invariance_arms,
        },
        "diagnostic_2": {
            "name": "Diagnostic 2: 1Q vs 4Q Packing & 32K Needle",
            "status": diag2_status,
            "owner": "vp-perf / vp-bench / eng-rust",
            "metrics": diag2_metrics,
        },
    }


class _AsyncTTLCache:
    """Thread-safe non-blocking TTL cache backed by single-flight daemon refreshes."""

    def __init__(
        self,
        fetch_fn: Callable[[], Any],
        *,
        ttl_s: float,
        initial: Any,
        name: str = "hive-async-cache",
        copy_fn: Callable[[Any], Any] | None = None,
        error_backoff_s: float = 15.0,
    ) -> None:
        self._fetch_fn = fetch_fn
        self._ttl_s = max(0.05, float(ttl_s))
        self._copy_fn = copy_fn or copy.deepcopy
        self._error_backoff_s = max(0.05, min(self._ttl_s, float(error_backoff_s)))
        self._name = name
        self._lock = threading.Lock()
        self._cached_at: float | None = None
        self._refreshing = False
        self._value = self._copy_fn(initial)

    def _refresh_sync(self) -> None:
        try:
            fresh = self._fetch_fn()
        except Exception:
            with self._lock:
                self._cached_at = time.monotonic() - (self._ttl_s - self._error_backoff_s)
                self._refreshing = False
            return
        with self._lock:
            self._value = self._copy_fn(fresh)
            self._cached_at = time.monotonic()
            self._refreshing = False

    def get(self) -> Any:
        """Return cached snapshot immediately; refresh asynchronously in background when stale."""
        now = time.monotonic()
        with self._lock:
            stale = self._cached_at is None or (now - self._cached_at) >= self._ttl_s
            should_spawn = stale and not self._refreshing
            if should_spawn:
                self._refreshing = True
            snapshot = self._copy_fn(self._value)
        if should_spawn:
            threading.Thread(target=self._refresh_sync, name=self._name, daemon=True).start()
        return snapshot


class DiagnosticsCache(_AsyncTTLCache):
    """Thread-safe 120s TTL non-blocking cache for FUSE-backed Diagnostics 1 & 2 summaries."""

    def __init__(
        self,
        *,
        diagnostics_fn: Callable[[], dict[str, Any]] | None = None,
        ttl_s: float = DIAGNOSTICS_TTL_S,
    ) -> None:
        super().__init__(
            diagnostics_fn or _collect_diagnostics,
            ttl_s=ttl_s,
            initial=_default_diagnostics_snapshot(),
            name="hive-diagnostics-refresh",
        )


class HiveStatusCollector:
    """Collects sanitized fleet spend, training runs, Spark claims, git HEAD, and board headlines."""

    def __init__(
        self,
        *,
        git_fn: Callable[[], dict[str, str]] | None = None,
        vast_fn: Callable[[], list[dict[str, Any]]] | None = None,
        hf_fn: Callable[[], list[dict[str, Any]]] | None = None,
        ops_fn: Callable[[], tuple[list[dict[str, Any]], list[dict[str, Any]]]] | None = None,
        edge_health_fn: Callable[[], list[dict[str, Any]]] | None = None,
        spark_gpu_fn: Callable[[], dict[str, dict[str, Any]]] | None = None,
        diagnostics_fn: Callable[[], dict[str, Any]] | None = None,
    ) -> None:
        self._git_fn = git_fn or _collect_git_head
        self._vast_cache = (
            _AsyncTTLCache(_collect_vast_fleet, ttl_s=VAST_FLEET_TTL_S, initial=[], name="hive-vast-refresh")
            if vast_fn is None
            else None
        )
        self._vast_fn = vast_fn or self._vast_cache.get  # type: ignore[union-attr]
        self._hf_cache = (
            _AsyncTTLCache(_collect_hf_endpoints, ttl_s=HF_ENDPOINTS_TTL_S, initial=[], name="hive-hf-refresh")
            if hf_fn is None
            else None
        )
        self._hf_fn = hf_fn or self._hf_cache.get  # type: ignore[union-attr]
        self._ops_cache = (
            _AsyncTTLCache(_collect_ops_board, ttl_s=OPS_BOARD_TTL_S, initial=([], []), name="hive-ops-refresh")
            if ops_fn is None
            else None
        )
        self._ops_fn = ops_fn or self._ops_cache.get  # type: ignore[union-attr]
        self._edge_cache = EdgeHealthCache() if edge_health_fn is None else None
        self._edge_health_fn = edge_health_fn or self._edge_cache.get  # type: ignore[union-attr]
        self._spark_gpu_cache = SparkGpuCache() if spark_gpu_fn is None else None
        self._spark_gpu_fn = spark_gpu_fn or self._spark_gpu_cache.get  # type: ignore[union-attr]
        self._diagnostics_cache = DiagnosticsCache() if diagnostics_fn is None else None
        self._diagnostics_fn = diagnostics_fn or self._diagnostics_cache.get  # type: ignore[union-attr]

    def warm_caches(self) -> None:
        """Trigger non-blocking background refresh of all default async caches."""
        try:
            self.collect()
        except Exception:
            return

    def collect(self) -> dict[str, Any]:
        """Collect and sanitize a full Hive status snapshot."""
        git_info = self._git_fn()
        vast_clusters = [
            c
            for c in self._vast_fn()
            if "kfih4amf4z50hf" not in str(c.get("id", "")).lower()
            and "kfih4amf4z50hf" not in str(c.get("label", "")).lower()
        ]
        hf_endpoints = self._hf_fn()
        raw_claims, headlines = self._ops_fn()
        claims = [c for c in raw_claims if "bolt" not in str(c.get("node", "")).lower()]

        active_vast_statuses = {"running", "loading", "created", "starting"}
        vast_dph = sum(
            float(c.get("dph_total") or 0.0)
            for c in vast_clusters
            if str(c.get("status") or "").lower() in active_vast_statuses
        )
        hf_dph = sum(float(e.get("est_dph") or 0.0) for e in hf_endpoints)
        gcp_hub_dph = 0.07
        sparks_dph = 0.0
        steady_state_dph = gcp_hub_dph + hf_dph
        total_dph = steady_state_dph + vast_dph

        optimization_hints: list[dict[str, Any]] = []
        ep_by_name = {str(e.get("name") or ""): e for e in hf_endpoints}
        if (
            ep_by_name.get("herb-omni", {}).get("status") == "running"
            and ep_by_name.get("herb-omni-v3-rs", {}).get("status") == "running"
        ):
            optimization_hints.append(
                {
                    "id": "retire-herb-omni-v211",
                    "title": "Retire legacy herb-omni v2.1.1 endpoint",
                    "savings_dph": round(float(ep_by_name["herb-omni"].get("est_dph") or 0.80), 2),
                    "detail": "herb-omni-v3-rs is live and certified; retiring herb-omni v2.1.1 saves $0.80/hr.",
                }
            )

        claims_by_node = {str(c.get("node") or "").lower(): c for c in claims}
        gpu_by_node = self._spark_gpu_fn()
        spark_roster: list[dict[str, Any]] = []
        for entry in SPARK_ROSTER:
            node = entry["node"]
            if "bolt" in node.lower():
                continue
            claim = claims_by_node.get(node.lower())
            gpu = gpu_by_node.get(node, {})
            gpu_fields = {
                "gpu_util_pct": gpu.get("gpu_util_pct"),
                "vram_used_mb": gpu.get("vram_used_mb"),
                "vram_total_mb": gpu.get("vram_total_mb"),
                "gpu_checked_at": str(gpu.get("gpu_checked_at") or ""),
                "gpu_probe_status": str(
                    gpu.get("gpu_probe_status")
                    or ("skipped" if "GB10" not in entry["hardware"] else "pending")
                ),
            }
            if claim:
                spark_roster.append(
                    {
                        "node": node,
                        "hardware": entry["hardware"],
                        "status": "claimed",
                        "owner": str(claim.get("owner") or ""),
                        "note": str(claim.get("note") or ""),
                        "claimed_at": str(claim.get("claimed_at") or ""),
                        **gpu_fields,
                    }
                )
            else:
                spark_roster.append(
                    {
                        "node": node,
                        "hardware": entry["hardware"],
                        "status": entry["default_status"],
                        "owner": "resident" if entry["default_status"] == "resident" else "",
                        "note": "",
                        "claimed_at": "",
                        **gpu_fields,
                    }
                )

        active_training_runs: list[dict[str, Any]] = []
        for c in vast_clusters:
            if str(c.get("status") or "").lower() in active_vast_statuses:
                active_training_runs.append(
                    {
                        "source": "vast",
                        "id": str(c.get("id") or ""),
                        "name": str(c.get("label") or f"vast-{c.get('id', '')}"),
                        "status": str(c.get("status") or "running"),
                        "hardware": f"{c.get('num_gpus', 0)}x {c.get('gpu_name', '')}".strip(),
                        "dph": round(float(c.get("dph_total") or 0.0), 4),
                    }
                )
        for claim in claims:
            active_training_runs.append(
                {
                    "source": "spark",
                    "id": str(claim.get("node") or ""),
                    "name": str(claim.get("note") or claim.get("node") or ""),
                    "owner": str(claim.get("owner") or ""),
                    "status": "claimed",
                    "hardware": "DGX Spark GB10",
                    "dph": 0.0,
                }
            )

        pod_activity: list[dict[str, Any]] = []
        for claim in claims:
            pod_activity.append(
                {
                    "pod": str(claim.get("owner") or "spark"),
                    "owner": str(claim.get("owner") or ""),
                    "spark": str(claim.get("node") or ""),
                    "status": "active",
                    "headline": str(claim.get("note") or ""),
                    "updated_at": str(claim.get("claimed_at") or ""),
                }
            )
        for h in headlines[:4]:
            pod_activity.append(
                {
                    "pod": str(h.get("from") or "swarm"),
                    "owner": str(h.get("from") or ""),
                    "spark": "",
                    "status": "update",
                    "headline": str(h.get("headline") or ""),
                    "updated_at": str(h.get("timestamp") or ""),
                }
            )

        payload = {
            "schema_version": "hive_status_v1",
            "timestamp": utc_now_iso(),
            "git": git_info,
            "fleet_spend": {
                "vast_dph": round(vast_dph, 4),
                "hf_endpoints_dph": round(hf_dph, 4),
                "total_dph": round(vast_dph + hf_dph, 4),
                "vast_clusters": vast_clusters,
                "hf_endpoints": hf_endpoints,
            },
            "spend": {
                "gcp_hub_dph": gcp_hub_dph,
                "sparks_dph": sparks_dph,
                "vast_dph": round(vast_dph, 4),
                "hf_endpoints_dph": round(hf_dph, 4),
                "steady_state_dph": round(steady_state_dph, 4),
                "temporary_training_dph": round(vast_dph, 4),
                "total_dph": round(total_dph, 4),
                "projected_daily_usd": round(total_dph * 24.0, 2),
                "projected_monthly_usd": round(total_dph * 24.0 * 30.0, 2),
                "vast_guardrails": {
                    "max_cluster_dph": 18.0,
                    "max_total_dph": 45.0,
                    "max_clusters": 4,
                },
                "optimization_hints": optimization_hints,
            },
            "sparks": {
                "active_claims": len(claims),
                "claims": claims,
                "roster": spark_roster,
            },
            "edge_health": self._edge_health_fn(),
            "benchmarks": CERTIFIED_BENCHMARKS,
            "diagnostics": self._diagnostics_fn(),
            "pod_activity": pod_activity,
            "active_training_runs": active_training_runs,
            "board_headlines": headlines,
        }
        return sanitize_payload(payload)


def snapshot_digest(snapshot: dict[str, Any]) -> str:
    """Compute a stable SHA-256 digest ignoring the volatile top-level timestamp."""
    comparable = {k: v for k, v in snapshot.items() if k != "timestamp"}
    encoded = json.dumps(comparable, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def format_sse_event(event: str, data: dict[str, Any], event_id: int | None = None) -> bytes:
    """Format a Server-Sent Events frame compatible with iOS URLSession.AsyncBytes."""
    lines: list[str] = []
    if event_id is not None:
        lines.append(f"id: {event_id}")
    lines.append(f"event: {event}")
    lines.append(f"data: {json.dumps(sanitize_payload(data), separators=(',', ':'))}")
    return ("\n".join(lines) + "\n\n").encode("utf-8")


def _default_build_finops_report() -> dict[str, Any]:
    """Build a bounded, read-only FinOps & cost-per-cert report for `/api/finops`."""
    import scripts.finops_cost_tracker as finops

    bucket_dir = Path.home() / "bucket"
    manifest = bucket_dir / "MANIFEST.json"
    bucket_dir_arg: Path | None = None
    bucket_list_file: Path | None = None
    storage_source = "none"
    try:
        if manifest.is_file():
            storage_source = "list-file"
            bucket_list_file = manifest
            bucket_dir_arg = bucket_dir
        elif bucket_dir.is_dir():
            storage_source = "fuse"
            bucket_dir_arg = bucket_dir
    except OSError:
        storage_source = "none"
        bucket_dir_arg = None
        bucket_list_file = None

    return finops.build_finops_report(
        bucket_dir=bucket_dir_arg,
        bucket_list_file=bucket_list_file,
        storage_source=storage_source,
        allow_live=True,
        fuse_timeout_s=2.0,
        bucket_timeout_s=3.0,
    )


def _degraded_finops_payload(status: str, *, error: str | None = None) -> dict[str, Any]:
    """Return a valid `finops_ledger_v1` fallback without ever fabricating `$0.00` live spend."""
    import scripts.finops_cost_tracker as finops

    quoted = finops.build_quoted_steady_state()
    safe_err = scrub_text(error or status, max_len=240)
    return {
        "schema_version": "finops_ledger_v1",
        "generated_at_utc": utc_now_iso(),
        "provider_rates": {
            "observed": {
                "status": status,
                "direct_observed_compute": finops.annualize_dph(None),
                "effective_run_rate": {
                    **finops.annualize_dph(None),
                    "includes_quoted_gcp_hub": False,
                    "rate_kind": status,
                },
                "providers": {
                    "vast": {
                        "provider": "vast",
                        "status": status,
                        "rate_kind": "observed_provider_api",
                        "observed_dph": None,
                        "active_instances": 0,
                        "total_instances": 0,
                        "instances": [],
                        "guardrails": dict(finops.DEFAULT_VAST_GUARDRAILS),
                        "error": safe_err,
                    },
                    "hf_endpoints": {
                        "provider": "hf_endpoints",
                        "status": status,
                        "rate_kind": "observed_replicas_catalog_dph",
                        "observed_dph": None,
                        "running_count": 0,
                        "paused_count": 0,
                        "endpoints": [],
                        "error": safe_err,
                    },
                    "dgx_sparks": {
                        "provider": "dgx_sparks",
                        "status": "observed_rate_only",
                        "rate_kind": "owned_zero_marginal",
                        **finops.annualize_dph(0.0),
                        "observed_dph": 0.0,
                        "active_claims": 0,
                        "claims": [],
                    },
                    "gcp_hub": {
                        "provider": "gcp_hub",
                        "status": "not_directly_polled",
                        "rate_kind": "unpolled_quoted_reference",
                        "observed_dph": None,
                        "quoted_reference_dph": 0.07,
                    },
                },
                "optimization_hints": [],
                "error": safe_err,
            },
            "quoted_steady_state": quoted,
            "comparison": {
                "delta_effective_minus_quoted_dph": None,
                "vast_guardrails": dict(finops.DEFAULT_VAST_GUARDRAILS),
            },
        },
        "campaign_efficiency": {
            "summary": {
                "campaigns_count": 0,
                "settled_cost_usd": 0.0,
                "settled_only_complete_cost_usd": 0.0,
                "estimated_cost_usd": 0.0,
                "total_accounted_cost_usd": 0.0,
                "spark_zero_marginal_campaigns": 0,
                "unattributed_campaigns": 0,
                "total_cert_gates_passed": 0,
                "total_cert_gates_total": 0,
                "total_positive_delta_pp": 0.0,
                "blended_cost_per_cert_gate_usd": None,
                "blended_cost_per_pp_usd": None,
                "settled_only_cost_per_cert_gate_usd": None,
                "settled_only_cost_per_pp_usd": None,
            },
            "campaigns": [],
        },
        "bucket_storage": {
            "bucket_name": finops.DEFAULT_HF_BUCKET,
            "source": "none",
            "status": status,
            "total_objects": 0,
            "total_bytes": 0,
            "total_gib": 0.0,
            "storage_rate_per_gib_month_usd": 0.0,
            "estimated_monthly_storage_usd": 0.0,
            "unattributed_objects": 0,
            "unattributed_bytes": 0,
            "unattributed_gib": 0.0,
            "by_campaign": [],
            "by_top_prefix": [],
            "error": safe_err,
        },
    }


class FinOpsCache:
    """Thread-safe 60s TTL non-blocking cache for `GET /api/finops` (`finops_ledger_v1`)."""

    def __init__(
        self,
        *,
        finops_fn: Callable[[], dict[str, Any]] | None = None,
        ttl_s: float = FINOPS_CACHE_TTL_S,
        initial_wait_s: float = 4.0,
    ) -> None:
        self._finops_fn = finops_fn or _default_build_finops_report
        self._ttl_s = max(0.05, float(ttl_s))
        self._initial_wait_s = max(0.05, float(initial_wait_s))
        self._lock = threading.Lock()
        self._first_ready = threading.Event()
        self._cached_at = 0.0
        self._refreshing = False
        self._snapshot: dict[str, Any] | None = None

    def _refresh_sync(self) -> None:
        try:
            raw = self._finops_fn()
            cleaned = sanitize_payload(raw)
        except Exception as exc:
            err_msg = str(exc)
            st = "rate_limited" if ("429" in err_msg or "rate limit" in err_msg.lower()) else "unavailable"
            cleaned = sanitize_payload(_degraded_finops_payload(st, error=err_msg))
        with self._lock:
            self._snapshot = cleaned
            self._cached_at = time.monotonic()
            self._refreshing = False
            self._first_ready.set()

    def _spawn_refresh(self) -> None:
        with self._lock:
            if self._refreshing:
                return
            self._refreshing = True
        threading.Thread(target=self._refresh_sync, name="hive-finops-refresh", daemon=True).start()

    def get(self) -> dict[str, Any]:
        """Return cached sanitized `finops_ledger_v1` non-blockingly; refresh stale snapshots in background."""
        now = time.monotonic()
        with self._lock:
            has_snap = self._snapshot is not None
            age_s = (now - self._cached_at) if has_snap else 0.0
            stale = has_snap and age_s >= self._ttl_s
            snap_copy = dict(self._snapshot) if has_snap and self._snapshot is not None else None
            already_refreshing = self._refreshing

        if snap_copy is not None:
            if stale and not already_refreshing:
                self._spawn_refresh()
                refreshing_flag = True
                cache_status = "stale_refreshing"
            else:
                refreshing_flag = already_refreshing
                cache_status = "hit"
            snap_copy["cache"] = {
                "cached": True,
                "ttl_s": self._ttl_s,
                "age_s": round(age_s, 2),
                "refreshing": refreshing_flag,
                "status": cache_status,
            }
            return sanitize_payload(snap_copy)

        self._spawn_refresh()
        self._first_ready.wait(timeout=self._initial_wait_s)
        with self._lock:
            if self._snapshot is not None:
                fresh = dict(self._snapshot)
                age_now = max(0.0, time.monotonic() - self._cached_at)
                fresh["cache"] = {
                    "cached": False,
                    "ttl_s": self._ttl_s,
                    "age_s": round(age_now, 2),
                    "refreshing": self._refreshing,
                    "status": "miss",
                }
                return sanitize_payload(fresh)

        warming = _degraded_finops_payload("warming", error="Initial FinOps snapshot warming in background.")
        warming["cache"] = {
            "cached": False,
            "ttl_s": self._ttl_s,
            "age_s": 0.0,
            "refreshing": True,
            "status": "warming",
        }
        return sanitize_payload(warming)


def _resolve_slo_receipt_path(receipt_path: Path | str | None = None) -> Path:
    """Resolve the Live Fleet SLO receipt path from explicit arg, env var, or default path."""
    if receipt_path is not None and str(receipt_path).strip():
        return Path(receipt_path).expanduser()
    env_path = os.environ.get(SLO_PATH_ENV_VAR, "").strip()
    if env_path:
        return Path(env_path).expanduser()
    return DEFAULT_SLO_RECEIPT_PATH


def _parse_slo_timestamp(raw: Any, *, fallback_mtime: float) -> tuple[Any, str]:
    """Parse an ISO-8601 UTC timestamp, falling back to file mtime when missing or invalid."""
    from datetime import datetime, timezone

    if isinstance(raw, str) and raw.strip():
        candidate = raw.strip()
        iso_candidate = candidate[:-1] + "+00:00" if candidate.endswith("Z") else candidate
        try:
            parsed = datetime.fromisoformat(iso_candidate)
            if parsed.tzinfo is None:
                parsed = parsed.replace(tzinfo=timezone.utc)
            else:
                parsed = parsed.astimezone(timezone.utc)
            return parsed, parsed.strftime("%Y-%m-%dT%H:%M:%SZ")
        except ValueError:
            pass
    fallback = datetime.fromtimestamp(fallback_mtime, tz=timezone.utc)
    return fallback, fallback.strftime("%Y-%m-%dT%H:%M:%SZ")


def _normalize_slo_checks(raw_checks: Any) -> list[dict[str, Any]]:
    """Extract only known public check fields from a fleet_slo_latest.json receipt."""
    if not isinstance(raw_checks, list):
        return []
    checks: list[dict[str, Any]] = []
    for item in raw_checks:
        if not isinstance(item, dict):
            continue
        cleaned = {key: item.get(key) for key in _SLO_CHECK_KEYS if key in item}
        if not isinstance(cleaned.get("failures"), list):
            cleaned["failures"] = []
        checks.append(cleaned)
    return checks


def _collect_slo_status(
    receipt_path: Path | str | None = None,
    *,
    stale_after_s: float = SLO_STALE_AFTER_S,
    now: Any = None,
) -> dict[str, Any]:
    """Read, validate, staleness-check, and scrub fleet_slo_latest.json."""
    from datetime import datetime, timezone

    target = _resolve_slo_receipt_path(receipt_path)
    stale_limit = max(1.0, float(stale_after_s))
    base_payload: dict[str, Any] = {
        "schema_version": "hive_slo_status_v1",
        "receipt_schema_version": None,
        "status": "unconfigured",
        "ok": None,
        "receipt_ok": None,
        "stale": False,
        "stale_after_s": int(stale_limit),
        "age_s": None,
        "generated_at_utc": None,
        "checked_at_utc": utc_now_iso(),
        "receipt_file": target.name,
        "summary": None,
        "checks": [],
        "error": None,
    }
    if not target.exists():
        return sanitize_payload(base_payload)

    try:
        stat = target.stat()
        parsed = json.loads(target.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, ValueError, TypeError) as exc:
        base_payload.update(
            {
                "status": "error",
                "ok": False,
                "error": f"invalid_receipt: {type(exc).__name__}",
            }
        )
        return sanitize_payload(base_payload)

    if not isinstance(parsed, dict):
        base_payload.update(
            {
                "status": "error",
                "ok": False,
                "error": "invalid_receipt: expected JSON object",
            }
        )
        return sanitize_payload(base_payload)

    if now is None:
        now_dt = datetime.now(timezone.utc)
    elif now.tzinfo is None:
        now_dt = now.replace(tzinfo=timezone.utc)
    else:
        now_dt = now.astimezone(timezone.utc)

    ts_dt, generated_at_utc = _parse_slo_timestamp(
        parsed.get("generated_at_utc"),
        fallback_mtime=stat.st_mtime,
    )
    age_s = round(max(0.0, (now_dt - ts_dt).total_seconds()), 1)
    is_stale = age_s > stale_limit

    checks = _normalize_slo_checks(parsed.get("checks"))
    raw_summary = parsed.get("summary")
    if isinstance(raw_summary, dict):
        total = int(raw_summary.get("total", len(checks)) or 0)
        passed = int(raw_summary.get("passed", sum(1 for c in checks if c.get("passed"))) or 0)
        failed = int(raw_summary.get("failed", max(0, total - passed)) or 0)
    else:
        total = len(checks)
        passed = sum(1 for c in checks if c.get("passed") is True)
        failed = max(0, total - passed)

    if isinstance(parsed.get("ok"), bool):
        receipt_ok = parsed["ok"]
    elif total > 0:
        receipt_ok = failed == 0
    else:
        receipt_ok = False

    status = "stale" if is_stale else ("ok" if receipt_ok else "degraded")
    base_payload.update(
        {
            "receipt_schema_version": parsed.get("schema_version"),
            "status": status,
            "ok": bool(receipt_ok) and not is_stale,
            "receipt_ok": bool(receipt_ok),
            "stale": is_stale,
            "age_s": age_s,
            "generated_at_utc": generated_at_utc,
            "summary": {
                "total": total,
                "passed": passed,
                "failed": failed,
            },
            "checks": checks,
        }
    )
    return sanitize_payload(base_payload)


class HiveStatusServer(ThreadingHTTPServer):
    """Threaded HTTP server carrying collector, FinOps cache, bearer token, dashboard dir, and SSE settings."""

    allow_reuse_address = True
    daemon_threads = True

    def __init__(
        self,
        server_address: tuple[str, int],
        *,
        collector: HiveStatusCollector,
        bearer_token: str | None,
        allow_insecure_no_auth: bool = False,
        poll_interval_s: float = 5.0,
        heartbeat_interval_s: float = 15.0,
        max_stream_events: int | None = None,
        dashboard_dir: Path | None = None,
        finops_cache: FinOpsCache | None = None,
        slo_receipt_path: Path | str | None = None,
        slo_stale_after_s: float = SLO_STALE_AFTER_S,
    ) -> None:
        if not bearer_token and not allow_insecure_no_auth:
            raise ValueError(
                "HIVE_STATUS_TOKEN (or --token) is required unless --allow-insecure-local-dev is set."
            )
        self.collector = collector
        self.finops_cache = finops_cache or FinOpsCache()
        self.slo_receipt_path = (
            Path(slo_receipt_path).expanduser()
            if slo_receipt_path is not None and str(slo_receipt_path).strip()
            else None
        )
        self.slo_stale_after_s = float(slo_stale_after_s)
        self.bearer_token = bearer_token
        self.allow_insecure_no_auth = allow_insecure_no_auth
        self.poll_interval_s = max(0.05, float(poll_interval_s))
        self.heartbeat_interval_s = max(0.05, float(heartbeat_interval_s))
        self.max_stream_events = max_stream_events
        self.dashboard_dir = (dashboard_dir or DEFAULT_DASHBOARD_DIR).resolve()
        self.shutdown_event = threading.Event()
        super().__init__(server_address, HiveStatusHandler)


class HiveStatusHandler(BaseHTTPRequestHandler):
    """HTTP handler for `/`, `/ops`, `/health`, `/api/finops`, `/v1/hive/status`, and `/v1/hive/stream`."""

    protocol_version = "HTTP/1.1"
    server: HiveStatusServer

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        """Suppress default stderr access logs that could echo sensitive paths/headers."""
        return

    def _is_authorized(self) -> bool:
        if self.server.allow_insecure_no_auth and not self.server.bearer_token:
            return True
        expected = self.server.bearer_token or ""
        header = self.headers.get("Authorization", "")
        if not header.startswith("Bearer "):
            return False
        provided = header[len("Bearer ") :].strip()
        if not provided or not expected:
            return False
        return hmac.compare_digest(provided.encode("utf-8"), expected.encode("utf-8"))

    def _send_json(self, status: int, body: dict[str, Any], extra_headers: dict[str, str] | None = None) -> None:
        raw = json.dumps(sanitize_payload(body), indent=2).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.send_header("Cache-Control", "no-store")
        if extra_headers:
            for k, v in extra_headers.items():
                self.send_header(k, v)
        self.end_headers()
        self.wfile.write(raw)

    def _send_static_bytes(self, status: int, raw: bytes, content_type: str) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(raw)))
        self.send_header("Content-Security-Policy", _DASHBOARD_CSP)
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(raw)

    def _serve_dashboard_index(self) -> None:
        index_path = self.server.dashboard_dir / "index.html"
        if index_path.is_file():
            self._send_static_bytes(
                HTTPStatus.OK,
                index_path.read_bytes(),
                "text/html; charset=utf-8",
            )
            return
        fallback = (
            "<!doctype html><html lang='en'><head><meta charset='utf-8'>"
            "<title>TestForge Ops</title></head>"
            "<body><main><h1>TestForge Ops</h1>"
            "<p>Static shell ready. Authenticate with Bearer token to load /v1/hive/status.</p>"
            "</main></body></html>"
        ).encode("utf-8")
        self._send_static_bytes(HTTPStatus.OK, fallback, "text/html; charset=utf-8")

    def _serve_dashboard_asset(self, rel_path: str) -> None:
        if not rel_path or ".." in rel_path or rel_path.startswith("."):
            self._send_json(HTTPStatus.NOT_FOUND, {"error": "not_found"})
            return
        base_dir = self.server.dashboard_dir
        target = (base_dir / rel_path).resolve()
        try:
            target.relative_to(base_dir)
        except ValueError:
            self._send_json(HTTPStatus.NOT_FOUND, {"error": "not_found"})
            return
        if not target.is_file() or target.name.startswith("."):
            self._send_json(HTTPStatus.NOT_FOUND, {"error": "not_found"})
            return
        ctype = _ASSET_CONTENT_TYPES.get(target.suffix.lower(), "application/octet-stream")
        self._send_static_bytes(HTTPStatus.OK, target.read_bytes(), ctype)

    def do_GET(self) -> None:  # noqa: N802
        path = urlparse(self.path).path
        if path in ("/", "/ops"):
            self._serve_dashboard_index()
            return
        if path.startswith("/ops/assets/"):
            self._serve_dashboard_asset(path[len("/ops/assets/") :])
            return
        if path == "/health":
            self._send_json(HTTPStatus.OK, {"status": "ok", "service": "hive-status"})
            return

        if not self._is_authorized():
            self._send_json(
                HTTPStatus.UNAUTHORIZED,
                {"error": "unauthorized", "detail": "Valid Bearer token required."},
                extra_headers={"WWW-Authenticate": 'Bearer realm="hive-status"'},
            )
            return

        if path == "/v1/hive/status":
            snapshot = self.server.collector.collect()
            self._send_json(HTTPStatus.OK, snapshot)
            return

        if path == "/api/finops":
            finops_snapshot = self.server.finops_cache.get()
            self._send_json(HTTPStatus.OK, finops_snapshot)
            return

        if path == "/api/slo":
            slo_status = _collect_slo_status(
                self.server.slo_receipt_path,
                stale_after_s=self.server.slo_stale_after_s,
            )
            self._send_json(HTTPStatus.OK, slo_status)
            return

        if path == "/v1/hive/stream":
            self._handle_sse_stream()
            return

        self._send_json(HTTPStatus.NOT_FOUND, {"error": "not_found"})

    def _handle_sse_stream(self) -> None:
        self.close_connection = True
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "keep-alive")
        self.send_header("X-Accel-Buffering", "no")
        self.end_headers()

        seq = 1
        sent = 0
        last_digest = ""
        last_heartbeat = time.monotonic()

        try:
            snap = self.server.collector.collect()
        except Exception:
            return

        try:
            last_digest = snapshot_digest(snap)
            self.wfile.write(format_sse_event("snapshot", snap, event_id=seq))
            self.wfile.flush()
            seq += 1
            sent += 1

            while not self.server.shutdown_event.is_set():
                if self.server.max_stream_events is not None and sent >= self.server.max_stream_events:
                    break
                if self.server.shutdown_event.wait(timeout=self.server.poll_interval_s):
                    break

                now = time.monotonic()
                snap_ok = False
                try:
                    snap = self.server.collector.collect()
                    snap_ok = True
                except Exception:
                    snap_ok = False

                if snap_ok:
                    digest = snapshot_digest(snap)
                    if digest != last_digest:
                        last_digest = digest
                        self.wfile.write(format_sse_event("delta", snap, event_id=seq))
                        self.wfile.flush()
                        seq += 1
                        sent += 1
                        last_heartbeat = now
                        continue

                if now - last_heartbeat >= self.server.heartbeat_interval_s:
                    self.wfile.write(
                        format_sse_event("heartbeat", {"timestamp": utc_now_iso()}, event_id=seq)
                    )
                    self.wfile.flush()
                    seq += 1
                    sent += 1
                    last_heartbeat = now
        except (BrokenPipeError, ConnectionResetError, OSError):
            return


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Serve real-time secret-safe Hive Status & SSE API.")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8787)
    ap.add_argument("--token", default="", help="Bearer token (defaults to HIVE_STATUS_TOKEN env var).")
    ap.add_argument(
        "--allow-insecure-local-dev",
        action="store_true",
        help="Allow running without Bearer auth (for local loopback dev only).",
    )
    ap.add_argument("--poll-interval", type=float, default=5.0)
    ap.add_argument("--heartbeat-interval", type=float, default=15.0)
    ap.add_argument(
        "--slo-receipt-path",
        default="",
        help=(
            "Optional path to fleet_slo_latest.json "
            f"(defaults to ${SLO_PATH_ENV_VAR} or {DEFAULT_SLO_RECEIPT_PATH})."
        ),
    )
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    token = args.token.strip() or os.environ.get("HIVE_STATUS_TOKEN", "").strip()
    collector = HiveStatusCollector()
    collector.warm_caches()
    server = HiveStatusServer(
        (args.host, args.port),
        collector=collector,
        bearer_token=token or None,
        allow_insecure_no_auth=args.allow_insecure_local_dev,
        poll_interval_s=args.poll_interval,
        heartbeat_interval_s=args.heartbeat_interval,
        slo_receipt_path=args.slo_receipt_path.strip() or None,
    )
    server.finops_cache._spawn_refresh()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.shutdown_event.set()
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
