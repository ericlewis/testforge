#!/usr/bin/env python3
"""Read-only Stage 0 DGX Spark GB10 & 2x400Gbps Switched-Fabric Auditor (HER-30).

Strictly read-only and non-disruptive:
- Never modifies files or stops/displaces active workloads.
- Hard-blocks reserved/forbidden hosts (`bolt*`, `breeze`, `fat-karen`).
- Records measured negotiated link bandwidth & RoCE/NIC affinity as continuous diagnostics
  (no arbitrary >=100Gbps hard gate).
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import re
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

DEFAULT_RESEARCH_NODES: tuple[str, ...] = (
    "banana",
    "bliss",
    "blossom",
    "bubbles",
    "bunny",
    "buttercup",
)
EXCLUDED_SERVICE_HOSTS: frozenset[str] = frozenset({"breeze", "codex-breeze", "fat-karen"})
_VALID_HOST_RE = re.compile(r"^[A-Za-z0-9._-]+$")
_SECTION_RE = re.compile(r"^@@SECTION:([A-Z0-9_]+)@@$")

REMOTE_STAGE0_SCRIPT = r"""
set +e
echo "@@SECTION:SYS@@"
hostname
uname -m
echo "@@SECTION:HOLD@@"
if [ -f ~/spark-hold.json ]; then
  cat ~/spark-hold.json
fi
echo "@@SECTION:DISK@@"
df -Pk ~
echo "@@SECTION:GPU@@"
if command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi --query-gpu=name,driver_version,memory.total,memory.used,utilization.gpu --format=csv,noheader,nounits 2>/dev/null
  echo "---COMPUTE_APPS---"
  nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader,nounits 2>/dev/null
  echo "---SMI_VER---"
  nvidia-smi --version 2>/dev/null | head -n 4
fi
echo "@@SECTION:CUDA_PY@@"
if command -v nvcc >/dev/null 2>&1; then
  nvcc --version 2>/dev/null | tail -n 2
fi
PY_BIN=""
for cand in "$HOME/testforge/.venv/bin/python" "$HOME/.venv/bin/python" "$(command -v python3 2>/dev/null)"; do
  if [ -n "$cand" ] && [ -x "$cand" ]; then
    PY_BIN="$cand"
    break
  fi
done
echo "PY_BIN=${PY_BIN}"
echo "GCC_BIN=$(command -v gcc 2>/dev/null || command -v cc 2>/dev/null || true)"
if [ -n "$PY_BIN" ]; then
  "$PY_BIN" - <<'PY' 2>/dev/null
import json, os, sys, sysconfig
inc = sysconfig.get_path("include") or ""
info = {
    "python_version": sys.version.split()[0],
    "include_dir": inc,
    "python_h_path": os.path.join(inc, "Python.h") if inc else "",
    "python_h_exists": bool(inc and os.path.isfile(os.path.join(inc, "Python.h"))) or os.path.isfile("/usr/include/python3.12/Python.h"),
    "torch_version": None,
    "torch_cuda": None,
    "cuda_available": None,
    "nccl_version": None,
}
try:
    import torch
    info["torch_version"] = getattr(torch, "__version__", None)
    info["torch_cuda"] = getattr(getattr(torch, "version", None), "cuda", None)
    info["cuda_available"] = bool(torch.cuda.is_available())
    if info["cuda_available"] and hasattr(torch.cuda, "nccl"):
        try:
            info["nccl_version"] = list(torch.cuda.nccl.version())
        except Exception:
            info["nccl_version"] = None
except Exception as exc:
    info["torch_error"] = str(exc)
print(json.dumps(info))
PY
fi
echo "@@SECTION:IBV@@"
if command -v ibv_devinfo >/dev/null 2>&1; then
  ibv_devinfo -v 2>/dev/null || ibv_devinfo 2>/dev/null
fi
echo "@@SECTION:RDMA@@"
if command -v rdma >/dev/null 2>&1; then
  rdma link show 2>/dev/null
fi
echo "@@SECTION:LINKS@@"
ip -br link show 2>/dev/null
echo "---SYSFS_NET---"
for d in /sys/class/net/*; do
  [ -e "$d" ] || continue
  n=$(basename "$d")
  [ "$n" = "lo" ] && continue
  sp=$(cat "$d/speed" 2>/dev/null || echo "")
  op=$(cat "$d/operstate" 2>/dev/null || echo "")
  du=$(cat "$d/duplex" 2>/dev/null || echo "")
  printf "%s\tspeed=%s\toperstate=%s\tduplex=%s\n" "$n" "$sp" "$op" "$du"
done
echo "@@SECTION:TOPO@@"
if command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi topo -m 2>/dev/null | head -n 30
fi
""".strip()

SshRunnerFn = Callable[[str, str, int], tuple[int, str, str]]


def is_forbidden_node(name: str) -> bool:
    """Strictly reject `bolt*` (reserved teammate node) and non-research/service nodes (`breeze`, `fat-karen`)."""
    lowered = str(name or "").strip().lower()
    if not lowered:
        return True
    if "bolt" in lowered:
        return True
    if lowered in EXCLUDED_SERVICE_HOSTS:
        return True
    return False


def normalize_ssh_host(raw: str) -> str:
    cleaned = str(raw or "").strip()
    if not cleaned or not _VALID_HOST_RE.fullmatch(cleaned):
        raise ValueError(f"Invalid SSH host identifier: {raw!r}")
    if is_forbidden_node(cleaned):
        raise ValueError(f"Refusing forbidden/reserved host (hands-off safety rail): {cleaned!r}")
    return cleaned


def resolve_target_nodes(
    requested_nodes: list[str] | None = None,
    *,
    fleet_config_path: Path | None = None,
) -> tuple[list[str], list[str]]:
    """Resolve safe research Spark targets plus list of skipped hands-off nodes."""
    if requested_nodes:
        targets: list[str] = []
        seen: set[str] = set()
        for raw in requested_nodes:
            host = normalize_ssh_host(raw)
            if host not in seen:
                seen.add(host)
                targets.append(host)
        return targets, []

    skipped: list[str] = ["bolt*", "breeze"]
    discovered: list[str] = list(DEFAULT_RESEARCH_NODES)
    if fleet_config_path is not None and fleet_config_path.exists():
        cfg = json.loads(fleet_config_path.read_text(encoding="utf-8"))
        for n in cfg.get("nodes", []):
            raw_host = str(n.get("ssh_host") or "").strip()
            alias = raw_host.removeprefix("codex-")
            if not raw_host:
                continue
            if is_forbidden_node(raw_host) or is_forbidden_node(alias):
                if raw_host not in skipped:
                    skipped.append(raw_host)
                continue
            # Prefer short Tailscale SSH hostnames (`banana`, `bunny`, ...) used on testforge-hub
            cand = alias if alias in DEFAULT_RESEARCH_NODES else raw_host
            if cand not in discovered and _VALID_HOST_RE.fullmatch(cand):
                discovered.append(cand)
    return discovered, skipped


def split_sections(stdout: str) -> dict[str, str]:
    sections: dict[str, list[str]] = {}
    current = "_PREAMBLE"
    sections[current] = []
    for line in stdout.splitlines():
        m = _SECTION_RE.match(line.strip())
        if m:
            current = m.group(1)
            sections.setdefault(current, [])
        else:
            sections.setdefault(current, []).append(line)
    return {k: "\n".join(v).strip() for k, v in sections.items()}


def parse_df_posix(text: str) -> dict[str, float | None]:
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    if len(lines) < 2:
        return {"total_gib": None, "avail_gib": None, "used_pct": None}
    parts = lines[-1].split()
    if len(parts) < 5:
        return {"total_gib": None, "avail_gib": None, "used_pct": None}
    try:
        total_kb = float(parts[1])
        avail_kb = float(parts[3])
        pct_str = parts[4].rstrip("%")
        used_pct = float(pct_str) if pct_str else None
        return {
            "total_gib": round(total_kb / (1024.0 * 1024.0), 2),
            "avail_gib": round(avail_kb / (1024.0 * 1024.0), 2),
            "used_pct": used_pct,
        }
    except ValueError:
        return {"total_gib": None, "avail_gib": None, "used_pct": None}


def parse_ibv_devinfo(text: str) -> list[dict[str, Any]]:
    devices: list[dict[str, Any]] = []
    cur: dict[str, Any] | None = None
    cur_port: dict[str, Any] | None = None
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if line.startswith("hca_id:"):
            if cur is not None:
                devices.append(cur)
            cur = {"hca_id": line.split(":", 1)[1].strip(), "transport": None, "ports": []}
            cur_port = None
        elif cur is not None and line.startswith("transport:"):
            cur["transport"] = line.split(":", 1)[1].strip()
        elif cur is not None and line.startswith("port:"):
            cur_port = {"port": int(line.split(":", 1)[1].strip()), "state": None, "active_speed_gbps": None, "link_layer": None}
            cur["ports"].append(cur_port)
        elif cur_port is not None and ":" in line:
            k, v = [p.strip() for p in line.split(":", 1)]
            if k == "state":
                cur_port["state"] = v
            elif k == "link_layer":
                cur_port["link_layer"] = v
            elif k == "active_width":
                cur_port["active_width"] = v
            elif k == "active_speed":
                cur_port["active_speed"] = v
                m = re.search(r"([0-9]+(?:\.[0-9]+)?)\s*Gbps", v, re.IGNORECASE)
                if m:
                    cur_port["active_speed_gbps"] = float(m.group(1))
    if cur is not None:
        devices.append(cur)
    return devices


def parse_rdma_links(text: str) -> list[dict[str, Any]]:
    links: list[dict[str, Any]] = []
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line.startswith("link "):
            continue
        m_dev = re.search(r"^link\s+(\S+)", line)
        m_state = re.search(r"\bstate\s+(\S+)", line)
        m_phys = re.search(r"\bphysical_state\s+(\S+)", line)
        m_net = re.search(r"\bnetdev\s+(\S+)", line)
        links.append(
            {
                "link": m_dev.group(1) if m_dev else "",
                "state": m_state.group(1) if m_state else "",
                "physical_state": m_phys.group(1) if m_phys else "",
                "netdev": m_net.group(1) if m_net else "",
            }
        )
    return links


def parse_links_section(text: str) -> list[dict[str, Any]]:
    ip_map: dict[str, str] = {}
    sysfs_rows: list[dict[str, Any]] = []
    mode = "ip"
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if line == "---SYSFS_NET---":
            mode = "sysfs"
            continue
        if mode == "ip":
            parts = line.split()
            if len(parts) >= 2:
                iface = parts[0].split("@", 1)[0]
                ip_map[iface] = parts[1]
        else:
            cols = line.split("\t")
            iface = cols[0]
            kv = {}
            for col in cols[1:]:
                if "=" in col:
                    k, v = col.split("=", 1)
                    kv[k] = v
            raw_sp = kv.get("speed", "")
            speed_mbps: int | None = None
            if raw_sp and raw_sp.lstrip("-").isdigit():
                val = int(raw_sp)
                if val > 0:
                    speed_mbps = val
            op = kv.get("operstate") or ip_map.get(iface, "").lower()
            sysfs_rows.append(
                {
                    "iface": iface,
                    "operstate": op,
                    "speed_mbps": speed_mbps,
                    "speed_gbps": round(speed_mbps / 1000.0, 1) if speed_mbps is not None else None,
                    "duplex": kv.get("duplex", ""),
                }
            )
    if not sysfs_rows and ip_map:
        for iface, state in ip_map.items():
            sysfs_rows.append({"iface": iface, "operstate": state.lower(), "speed_mbps": None, "speed_gbps": None, "duplex": ""})
    return sysfs_rows


def parse_gpu_section(text: str) -> dict[str, Any]:
    parts = text.split("---COMPUTE_APPS---", 1)
    gpu_block = parts[0].strip()
    rest = parts[1] if len(parts) > 1 else ""
    apps_block, ver_block = (rest.split("---SMI_VER---", 1) + [""])[:2]

    gpu_info: dict[str, Any] = {
        "gpu_name": None,
        "driver_version": None,
        "cuda_driver_version": None,
        "memory_total_mb": None,
        "memory_used_mb": None,
        "gpu_util_pct": None,
        "compute_apps": [],
    }
    first_gpu = next((ln.strip() for ln in gpu_block.splitlines() if ln.strip()), "")
    if first_gpu:
        cols = [c.strip() for c in first_gpu.split(",")]
        if len(cols) >= 5:
            gpu_info["gpu_name"] = cols[0]
            gpu_info["driver_version"] = cols[1]
            for key, raw in (("memory_total_mb", cols[2]), ("memory_used_mb", cols[3]), ("gpu_util_pct", cols[4])):
                try:
                    gpu_info[key] = float(raw)
                except ValueError:
                    gpu_info[key] = None
    for ln in apps_block.splitlines():
        s = ln.strip()
        if not s or "No running processes" in s:
            continue
        gpu_info["compute_apps"].append(s)
    m_cuda = re.search(r"CUDA Version\s*:\s*([0-9]+\.[0-9]+)", ver_block)
    if m_cuda:
        gpu_info["cuda_driver_version"] = m_cuda.group(1)
    return gpu_info


def evaluate_node_payload(
    host: str,
    stdout: str,
    *,
    min_disk_gib: float = 50.0,
) -> dict[str, Any]:
    sections = split_sections(stdout)
    sys_lines = [ln.strip() for ln in sections.get("SYS", "").splitlines() if ln.strip()]
    reported_host = sys_lines[0] if len(sys_lines) >= 1 else host
    arch = sys_lines[1] if len(sys_lines) >= 2 else ""

    hold_raw = sections.get("HOLD", "").strip()
    hold_json: Any = None
    if hold_raw:
        try:
            hold_json = json.loads(hold_raw)
        except json.JSONDecodeError:
            hold_json = hold_raw

    disk = parse_df_posix(sections.get("DISK", ""))
    gpu = parse_gpu_section(sections.get("GPU", ""))

    cuda_py_raw = sections.get("CUDA_PY", "")
    py_json: dict[str, Any] = {}
    nvcc_version: str | None = None
    gcc_bin = ""
    py_bin = ""
    for ln in cuda_py_raw.splitlines():
        s = ln.strip()
        if s.startswith("PY_BIN="):
            py_bin = s.split("=", 1)[1].strip()
        elif s.startswith("GCC_BIN="):
            gcc_bin = s.split("=", 1)[1].strip()
        elif "release " in s:
            m_nvcc = re.search(r"release\s+([0-9]+\.[0-9]+)", s)
            if m_nvcc:
                nvcc_version = m_nvcc.group(1)
        elif s.startswith("{") and s.endswith("}"):
            try:
                py_json = json.loads(s)
            except json.JSONDecodeError:
                pass

    ibv_devices = parse_ibv_devinfo(sections.get("IBV", ""))
    rdma_links = parse_rdma_links(sections.get("RDMA", ""))
    net_links = parse_links_section(sections.get("LINKS", ""))
    topo_text = sections.get("TOPO", "")

    active_rdma = [l for l in rdma_links if l["state"].upper() == "ACTIVE"]
    active_ibv_speeds = [
        p["active_speed_gbps"]
        for d in ibv_devices
        for p in d["ports"]
        if str(p.get("state") or "").startswith("PORT_ACTIVE") and p.get("active_speed_gbps") is not None
    ]
    up_net_speeds = [
        l["speed_gbps"]
        for l in net_links
        if str(l.get("operstate") or "").lower() == "up" and l.get("speed_gbps") is not None
    ]
    max_link_gbps = max(active_ibv_speeds + up_net_speeds, default=0.0)
    roce_layers = sorted(
        {
            str(p.get("link_layer") or "")
            for d in ibv_devices
            for p in d["ports"]
            if str(p.get("state") or "").startswith("PORT_ACTIVE") and p.get("link_layer")
        }
    )

    busy_workload = bool(
        hold_raw
        or len(gpu["compute_apps"]) > 0
        or (gpu["gpu_util_pct"] is not None and gpu["gpu_util_pct"] > 15.0)
        or (gpu["memory_used_mb"] is not None and gpu["memory_used_mb"] > 4096.0)
    )
    python_h_exists = bool(py_json.get("python_h_exists"))
    triton_jit_ready = bool(python_h_exists and gcc_bin)
    disk_ok = disk["avail_gib"] is not None and disk["avail_gib"] >= float(min_disk_gib)
    torch_ok = bool(py_json.get("torch_version")) and bool(py_json.get("cuda_available"))

    warnings: list[str] = []
    if busy_workload:
        warnings.append("active_workload_or_hold_present")
    if not disk_ok:
        warnings.append(f"low_disk_avail_gib={disk['avail_gib']}")
    if not triton_jit_ready:
        warnings.append("missing_python_h_or_gcc_for_triton_jit")
    if not torch_ok:
        warnings.append("torch_cuda_unavailable_or_missing")
    if (not active_rdma and rdma_links) or (not active_rdma and not active_ibv_speeds):
        warnings.append("no_active_rdma_or_ib_port")
    if max_link_gbps > 0 and max_link_gbps <= 10.0:
        warnings.append(f"low_negotiated_speed_gbps={max_link_gbps}")

    stage0_ready = bool(disk_ok and triton_jit_ready and torch_ok and max_link_gbps > 0)

    return {
        "ssh_host": host,
        "reported_host": reported_host,
        "reachable": True,
        "arch": arch,
        "busy_active_workload": busy_workload,
        "hold_present": bool(hold_raw),
        "hold": hold_json,
        "disk": disk,
        "gpu": gpu,
        "cuda_python": {
            "python_bin": py_bin,
            "python_version": py_json.get("python_version"),
            "python_h_exists": python_h_exists,
            "python_h_path": py_json.get("python_h_path"),
            "gcc_bin": gcc_bin,
            "triton_jit_ready": triton_jit_ready,
            "nvcc_version": nvcc_version,
            "torch_version": py_json.get("torch_version"),
            "torch_cuda": py_json.get("torch_cuda"),
            "cuda_available": py_json.get("cuda_available"),
            "nccl_version": py_json.get("nccl_version"),
        },
        "fabric": {
            "ibv_devices": ibv_devices,
            "rdma_links": rdma_links,
            "active_rdma_count": len(active_rdma),
            "net_links": net_links,
            "roce_link_layers": roce_layers,
            "max_negotiated_gbps": max_link_gbps,
            "has_nic_topo": bool(topo_text.strip()),
        },
        "warnings": warnings,
        "stage0_ready": stage0_ready,
    }


def default_ssh_runner(host: str, script: str, timeout_s: int) -> tuple[int, str, str]:
    proc = subprocess.run(
        [
            "ssh",
            "-o",
            "BatchMode=yes",
            "-o",
            f"ConnectTimeout={timeout_s}",
            host,
            script,
        ],
        capture_output=True,
        text=True,
        timeout=timeout_s + 8,
        check=False,
    )
    return int(proc.returncode), proc.stdout, proc.stderr


def run_stage0_audit(
    *,
    requested_nodes: list[str] | None = None,
    fleet_config_path: Path | None = None,
    timeout_s: int = 8,
    min_disk_gib: float = 50.0,
    ssh_runner: SshRunnerFn = default_ssh_runner,
) -> dict[str, Any]:
    """Run read-only Stage 0 hardware/fabric diagnostics across non-reserved research Sparks."""
    targets, skipped = resolve_target_nodes(requested_nodes, fleet_config_path=fleet_config_path)

    def _audit_one(host: str) -> dict[str, Any]:
        try:
            rc, out, err = ssh_runner(host, REMOTE_STAGE0_SCRIPT, timeout_s)
        except Exception as exc:
            return {
                "ssh_host": host,
                "reachable": False,
                "error": str(exc),
                "busy_active_workload": False,
                "stage0_ready": False,
                "warnings": ["ssh_unreachable"],
            }
        if rc != 0:
            return {
                "ssh_host": host,
                "reachable": False,
                "error": (err or out).strip()[:240],
                "busy_active_workload": False,
                "stage0_ready": False,
                "warnings": ["ssh_nonzero_exit"],
            }
        return evaluate_node_payload(host, out, min_disk_gib=min_disk_gib)

    results: list[dict[str, Any]] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, len(targets))) as pool:
        futs = {pool.submit(_audit_one, h): h for h in targets}
        by_host: dict[str, dict[str, Any]] = {}
        for fut, host in futs.items():
            by_host[host] = fut.result()
        results = [by_host[h] for h in targets]

    reachable = [r for r in results if r.get("reachable")]
    ready = [r for r in results if r.get("stage0_ready")]
    busy = [r["ssh_host"] for r in results if r.get("busy_active_workload")]
    speeds = [float(r["fabric"]["max_negotiated_gbps"]) for r in reachable if r.get("fabric", {}).get("max_negotiated_gbps", 0.0) > 0]
    roce_ready = all(r.get("fabric", {}).get("active_rdma_count", 0) > 0 for r in reachable) if reachable else False

    return {
        "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "read_only": True,
        "skipped_hands_off_nodes": skipped,
        "target_nodes": targets,
        "summary": {
            "total_targets": len(targets),
            "reachable_count": len(reachable),
            "stage0_ready_count": len(ready),
            "busy_nodes": busy,
            "drain_required_before_collectives": len(busy) > 0,
            "min_observed_gbps": min(speeds) if speeds else 0.0,
            "max_observed_gbps": max(speeds) if speeds else 0.0,
            "all_reachable_rdma_active": roce_ready,
            "stage0_checklist": {
                "negotiated_speeds_measured": bool(speeds),
                "roce_rdma_active_all_reachable": roce_ready,
                "nic_gpu_topo_captured": all(r.get("fabric", {}).get("has_nic_topo") for r in reachable) if reachable else False,
                "cross_switch_2x400g_nccl_pending_drain": True,
            },
        },
        "nodes": results,
    }


def render_markdown_report(report: dict[str, Any]) -> str:
    s = report["summary"]
    lines = [
        "# HER-30 Stage 0 Read-Only DGX Spark Fleet & Switched-Fabric Report",
        "",
        f"- **Generated:** `{report['generated_at']}` (read-only probe; zero active workloads displaced)",
        f"- **Skipped Hands-Off Nodes:** `{', '.join(report['skipped_hands_off_nodes']) or 'none'}`",
        f"- **Reachable:** `{s['reachable_count']}/{s['total_targets']}` | **Stage 0 Ready:** `{s['stage0_ready_count']}/{s['total_targets']}`",
        f"- **Busy / Hold Nodes (wait for drain before Stage 1 NCCL):** `{', '.join(s['busy_nodes']) or 'none'}`",
        f"- **Observed Link Bandwidth Range:** `{s['min_observed_gbps']} - {s['max_observed_gbps']} Gbps` (continuous diagnostic; no hard BW gate)",
        "",
        "| Node | Reachable | Arch | Avail Disk (GiB) | Triton JIT (`Python.h`+`gcc`) | PyTorch / CUDA | Max Link (Gbps) | Active RDMA | Busy | Warnings |",
        "| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |",
    ]
    for n in report["nodes"]:
        if not n.get("reachable"):
            lines.append(f"| `{n['ssh_host']}` | no | - | - | - | - | - | - | - | {n.get('error', 'unreachable')} |")
            continue
        cp = n["cuda_python"]
        fb = n["fabric"]
        torch_str = f"{cp.get('torch_version') or '-'} (cu {cp.get('torch_cuda') or '-'})"
        warn_str = ", ".join(n["warnings"]) or "none"
        lines.append(
            f"| `{n['ssh_host']}` "
            f"| yes "
            f"| `{n['arch']}` "
            f"| {n['disk'].get('avail_gib')} "
            f"| {'yes' if cp['triton_jit_ready'] else 'no'} "
            f"| `{torch_str}` "
            f"| {fb['max_negotiated_gbps']} "
            f"| {fb['active_rdma_count']} "
            f"| {'YES' if n['busy_active_workload'] else 'no'} "
            f"| {warn_str} |"
        )
    lines.append("")
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Read-only Stage 0 DGX Spark & 2x400Gbps fabric auditor")
    parser.add_argument("--nodes", nargs="+", default=None, help="Explicit research nodes (bolt*/breeze strictly rejected)")
    parser.add_argument(
        "--fleet-config",
        type=Path,
        default=Path(__file__).resolve().parent.parent / "configs" / "dgx_spark_fleet.json",
    )
    parser.add_argument("--timeout", type=int, default=8, help="SSH ConnectTimeout seconds")
    parser.add_argument("--min-disk-gib", type=float, default=50.0, help="Minimum free ~ GiB threshold")
    parser.add_argument("--json-out", type=Path, default=None, help="Optional path to write JSON report")
    parser.add_argument("--md-out", type=Path, default=None, help="Optional path to write Markdown report")
    parser.add_argument("--format", choices=["markdown", "json"], default="markdown")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        report = run_stage0_audit(
            requested_nodes=args.nodes,
            fleet_config_path=args.fleet_config,
            timeout_s=args.timeout,
            min_disk_gib=args.min_disk_gib,
        )
    except ValueError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2

    md = render_markdown_report(report)
    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    if args.md_out is not None:
        args.md_out.parent.mkdir(parents=True, exist_ok=True)
        args.md_out.write_text(md, encoding="utf-8")

    if args.format == "json":
        print(json.dumps(report, indent=2))
    else:
        print(md, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
