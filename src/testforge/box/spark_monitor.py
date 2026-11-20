"""Read-only DGX Spark Fleet & Live Telemetry Monitor (`configs/dgx_spark_fleet.json`)."""

from __future__ import annotations

import concurrent.futures
import json
import shlex
import subprocess
from pathlib import Path
from typing import Any


def _probe_single_node(
    node: dict[str, Any],
    *,
    run_dir: str | None = None,
    timeout_sec: int = 6,
) -> dict[str, Any]:
    host = str(node["ssh_host"])
    telem_cmd = ""
    if run_dir:
        q_dir = shlex.quote(run_dir)
        telem_cmd = (
            f"if [ -f {q_dir}/telemetry.jsonl ]; then "
            f"echo 'TELEM:'$(tail -n 1 {q_dir}/telemetry.jsonl); "
            f"echo 'TELEM_LINES:'$(wc -l < {q_dir}/telemetry.jsonl | tr -d ' '); "
            "fi; "
            f"if [ -f {q_dir}/summary.json ]; then echo 'HAS_SUMMARY:1'; fi;"
        )

    remote_script = (
        "gpu=$(nvidia-smi --query-gpu=utilization.gpu,temperature.gpu --format=csv,noheader 2>/dev/null | head -n 1); "
        "mem=$(free -h | awk '/^Mem:/{print $7\" avail / \"$2}'); "
        "disk=$(df -h ~ | awk 'NR==2{print $4\" free / \"$2}'); "
        "ctrs=$(docker ps --format '{{.Names}}:{{.Status}}' 2>/dev/null | tr '\\n' ';'); "
        "echo \"GPU:$gpu\"; echo \"MEM:$mem\"; echo \"DISK:$disk\"; echo \"CTRS:$ctrs\"; "
        + telem_cmd
    )

    try:
        proc = subprocess.run(
            ["ssh", "-o", "BatchMode=yes", "-o", f"ConnectTimeout={timeout_sec}", host, remote_script],
            capture_output=True,
            text=True,
            timeout=timeout_sec + 3,
            check=False,
        )
    except Exception as exc:
        return {"ssh_host": host, "reachable": False, "error": str(exc)}

    if proc.returncode != 0:
        return {
            "ssh_host": host,
            "reachable": False,
            "error": (proc.stderr or proc.stdout).strip()[:200],
        }

    out: dict[str, Any] = {
        "ssh_host": host,
        "reachable": True,
        "configured_status": node.get("status"),
        "containers": [],
    }
    for line in proc.stdout.splitlines():
        if line.startswith("GPU:"):
            out["gpu"] = line.split("GPU:", 1)[1].strip()
        elif line.startswith("MEM:"):
            out["memory"] = line.split("MEM:", 1)[1].strip()
        elif line.startswith("DISK:"):
            out["disk"] = line.split("DISK:", 1)[1].strip()
        elif line.startswith("CTRS:"):
            raw_c = line.split("CTRS:", 1)[1].strip()
            out["containers"] = [c for c in raw_c.split(";") if c]
        elif line.startswith("TELEM:"):
            raw_t = line.split("TELEM:", 1)[1].strip()
            try:
                out["latest_telemetry"] = json.loads(raw_t)
            except json.JSONDecodeError:
                out["latest_telemetry"] = raw_t
        elif line.startswith("TELEM_LINES:"):
            out["telemetry_lines"] = int(line.split("TELEM_LINES:", 1)[1].strip() or 0)
        elif line.startswith("HAS_SUMMARY:1"):
            out["summary_ready"] = True
    return out


def query_spark_fleet_status(
    fleet_config_path: str | Path = "configs/dgx_spark_fleet.json",
    *,
    hosts: list[str] | None = None,
    run_dir: str | None = None,
    timeout_sec: int = 6,
) -> dict[str, Any]:
    """Queries configured DGX Spark hosts in parallel (strictly read-only)."""
    cfg = json.loads(Path(fleet_config_path).read_text(encoding="utf-8"))
    nodes = list(cfg.get("nodes", []))
    if hosts:
        wanted = set(hosts)
        nodes = [n for n in nodes if n["ssh_host"] in wanted]

    results: list[dict[str, Any]] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, len(nodes))) as pool:
        futs = [pool.submit(_probe_single_node, n, run_dir=run_dir, timeout_sec=timeout_sec) for n in nodes]
        for f in futs:
            results.append(f.result())

    by_host = {r["ssh_host"]: r for r in results}
    ordered = [by_host[n["ssh_host"]] for n in nodes if n["ssh_host"] in by_host]
    return {
        "fleet_name": cfg.get("fleet_name", "dgx_spark_fleet"),
        "run_dir": run_dir,
        "nodes": ordered,
    }
