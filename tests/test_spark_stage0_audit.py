"""Unit tests for scripts/spark_stage0_audit.py (HER-30 read-only Stage 0 & 2x400Gbps fabric checks)."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import pytest

SCRIPTS_DIR = Path(__file__).resolve().parent.parent / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import spark_stage0_audit as s0  # noqa: E402


def _sample_node_stdout(
    host: str,
    *,
    avail_kb: int = 210_000_000,
    python_h: bool = True,
    gcc: str = "/usr/bin/gcc",
    ibv_speed: str = "400 Gbps (4X NDR)",
    net_speed: int = 400000,
    rdma_state: str = "ACTIVE",
    hold_json: str = "",
    compute_apps: str = "",
    gpu_util: str = "0",
    mem_used: str = "512",
) -> str:
    py_info = {
        "python_version": "3.12.8",
        "include_dir": "/usr/include/python3.12",
        "python_h_path": "/usr/include/python3.12/Python.h",
        "python_h_exists": python_h,
        "torch_version": "2.10.0+cu128",
        "torch_cuda": "12.8",
        "cuda_available": True,
        "nccl_version": [2, 26, 2],
    }
    return f"""@@SECTION:SYS@@
{host}
aarch64
@@SECTION:HOLD@@
{hold_json}
@@SECTION:DISK@@
Filesystem     1024-blocks      Used Available Capacity Mounted on
/dev/nvme0n1p2   976762584 712000000 {avail_kb}      78% /home/ericlewis777_gmail_com
@@SECTION:GPU@@
NVIDIA GB10, 570.124.06, 122880, {mem_used}, {gpu_util}
---COMPUTE_APPS---
{compute_apps}
---SMI_VER---
NVIDIA-SMI version  : 570.124.06
CUDA Version        : 12.8
@@SECTION:CUDA_PY@@
Cuda compilation tools, release 12.8, V12.8.61
PY_BIN=/home/ericlewis777_gmail_com/testforge/.venv/bin/python
GCC_BIN={gcc}
{json.dumps(py_info)}
@@SECTION:IBV@@
hca_id: rocep1s0f0
        transport:                      InfiniBand (0)
        port:   1
                state:                  PORT_ACTIVE (4)
                active_width:           4X (2)
                active_speed:           {ibv_speed}
                link_layer:             Ethernet
@@SECTION:RDMA@@
link rocep1s0f0/1 state {rdma_state} physical_state LINK_UP netdev enp1s0f0np0
@@SECTION:LINKS@@
lo               UNKNOWN        00:00:00:00:00:00 <LOOPBACK,UP>
enp1s0f0np0      UP             02:00:00:00:00:01 <BROADCAST,MULTICAST,UP,LOWER_UP>
---SYSFS_NET---
enp1s0f0np0\tspeed={net_speed}\toperstate=up\tduplex=full
@@SECTION:TOPO@@
\tGPU0\tNIC0
GPU0\t X \tNODE
NIC0\tNODE\t X
"""


@pytest.mark.parametrize("bad_host", ["bolt", "bolt-1", "codex-bolt", "BOLT", "breeze", "codex-breeze", "fat-karen"])
def test_strictly_rejects_forbidden_bolt_and_service_hosts(bad_host: str) -> None:
    with pytest.raises(ValueError, match="forbidden|reserved"):
        s0.normalize_ssh_host(bad_host)
    assert s0.main(["--nodes", bad_host]) == 2


def test_default_resolution_discovers_only_6_research_nodes_and_skips_bolt_and_breeze() -> None:
    cfg_path = Path(__file__).resolve().parent.parent / "configs" / "dgx_spark_fleet.json"
    targets, skipped = s0.resolve_target_nodes(None, fleet_config_path=cfg_path)
    assert targets == ["banana", "bliss", "blossom", "bubbles", "bunny", "buttercup"]
    assert all("bolt" not in t.lower() and "breeze" not in t.lower() for t in targets)
    assert any("bolt" in s.lower() for s in skipped)
    assert any("breeze" in s.lower() for s in skipped)


def test_stage0_audit_evaluates_fabric_disk_triton_hold_and_no_100g_hard_gate(tmp_path: Path) -> None:
    seen_hosts: list[str] = []

    def fake_ssh(host: str, script: str, _timeout: int) -> tuple[int, str, str]:
        assert "ibv_devinfo" in script and "rdma link show" in script
        seen_hosts.append(host)
        if host == "blossom":
            # Busy workload + lower 50Gbps valid link -> busy flagged, NOT black-holed by an arbitrary >=100G gate!
            return (
                0,
                _sample_node_stdout(
                    host,
                    avail_kb=20_000_000,
                    python_h=False,
                    ibv_speed="50 Gbps (2X PAM4)",
                    net_speed=50000,
                    hold_json=json.dumps({"owner": "science", "pid": 4242}),
                    compute_apps="4242, python3, 45000",
                    gpu_util="98",
                    mem_used="45000",
                ),
                "",
            )
        if host == "bubbles":
            return 255, "", "ssh: connect to host bubbles port 22: Operation timed out"
        return 0, _sample_node_stdout(host), ""

    json_out = tmp_path / "stage0.json"
    md_out = tmp_path / "stage0.md"
    report = s0.run_stage0_audit(ssh_runner=fake_ssh, min_disk_gib=50.0)
    md = s0.render_markdown_report(report)
    json_out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    md_out.write_text(md, encoding="utf-8")

    assert sorted(seen_hosts) == ["banana", "bliss", "blossom", "bubbles", "bunny", "buttercup"]
    summary = report["summary"]
    assert summary["total_targets"] == 6
    assert summary["reachable_count"] == 5
    assert summary["stage0_ready_count"] == 4
    assert summary["busy_nodes"] == ["blossom"]
    assert summary["drain_required_before_collectives"] is True
    assert summary["min_observed_gbps"] == 50.0
    assert summary["max_observed_gbps"] == 400.0
    assert summary["all_reachable_rdma_active"] is True

    by_host = {n["ssh_host"]: n for n in report["nodes"]}
    assert by_host["banana"]["cuda_python"]["triton_jit_ready"] is True
    assert by_host["banana"]["arch"] == "aarch64"
    assert by_host["banana"]["fabric"]["max_negotiated_gbps"] == 400.0
    assert by_host["blossom"]["busy_active_workload"] is True
    assert by_host["blossom"]["hold"] == {"owner": "science", "pid": 4242}
    assert by_host["blossom"]["stage0_ready"] is False
    assert "missing_python_h_or_gcc_for_triton_jit" in by_host["blossom"]["warnings"]
    assert any(w.startswith("low_disk_avail_gib=") for w in by_host["blossom"]["warnings"])
    assert not any(">=100" in w for w in by_host["blossom"]["warnings"])
    assert by_host["bubbles"]["reachable"] is False
    assert "Operation timed out" in by_host["bubbles"]["error"]
    assert "Observed Link Bandwidth Range" in md
    assert "`banana`" in md and "`blossom`" in md and "`bubbles`" in md


def test_evaluate_node_treats_200g_and_400g_uniformly_and_flags_10g_or_down_rdma() -> None:
    ok_200 = s0.evaluate_node_payload("bunny", _sample_node_stdout("bunny", ibv_speed="200 Gbps (4X HDR)", net_speed=200000))
    assert ok_200["stage0_ready"] is True
    assert ok_200["fabric"]["max_negotiated_gbps"] == 200.0
    assert ok_200["warnings"] == []

    degraded = s0.evaluate_node_payload(
        "bunny",
        _sample_node_stdout("bunny", ibv_speed="10 Gbps", net_speed=10000, rdma_state="DOWN"),
    )
    assert "low_negotiated_speed_gbps=10.0" in degraded["warnings"]
    assert "no_active_rdma_or_ib_port" in degraded["warnings"]
