import json
import subprocess
from pathlib import Path

import pytest

from testforge.box import live_telemetry, vast_fleet


def test_resolve_vast_api_key_precedence(tmp_path: Path, monkeypatch) -> None:
    sec_file = tmp_path / "secrets.env"
    sec_file.write_text('OTHER=1\nVAST_API_KEY="from_secrets_env"\n', encoding="utf-8")
    vast_file = tmp_path / "vast_api_key"
    vast_file.write_text("from_vast_file\n", encoding="utf-8")

    monkeypatch.setenv("VAST_API_KEY", "from_env")
    assert vast_fleet.resolve_vast_api_key(sec_file, [vast_file]) == "from_env"

    monkeypatch.delenv("VAST_API_KEY", raising=False)
    assert vast_fleet.resolve_vast_api_key(sec_file, [vast_file]) == "from_secrets_env"

    sec_file.write_text("OTHER=1\n", encoding="utf-8")
    assert vast_fleet.resolve_vast_api_key(sec_file, [vast_file]) == "from_vast_file"


def test_normalize_instance_and_telemetry_clusters() -> None:
    raw_items = [
        {
            "id": 101,
            "label": "r1-pro6k",
            "actual_status": "running",
            "gpu_name": "RTX PRO 6000",
            "num_gpus": 8,
            "dph_total": 12.345,
            "ssh_host": "ssh5.vast.ai",
            "ssh_port": 31222,
            "disk_space": 300,
        },
        {
            "id": 102,
            "label": "fallback-ports",
            "actual_status": "running",
            "gpu_name": "H100 SXM",
            "num_gpus": 8,
            "dph_total": 16.0,
            "public_ipaddr": "1.2.3.4",
            "ports": {"22/tcp": [{"HostPort": "40999"}]},
        },
        {
            "id": 103,
            "label": "stopped",
            "actual_status": "exited",
            "gpu_name": "RTX PRO 6000",
            "num_gpus": 8,
            "dph_total": 11.0,
            "ssh_host": "ssh5.vast.ai",
            "ssh_port": 31223,
        },
    ]
    norm = [vast_fleet.normalize_instance(x) for x in raw_items]
    assert norm[1]["ssh_host"] == "1.2.3.4"
    assert norm[1]["ssh_port"] == 40999

    clusters = vast_fleet.instances_to_telemetry_clusters(norm)
    assert len(clusters) == 2
    assert clusters[0] == {
        "id": "vast_101",
        "label": "r1-pro6k",
        "tier": "8×PRO6K",
        "target": "root@ssh5.vast.ai",
        "port": "31222",
        "gpus_expected": 8,
        "dph_total": 12.345,
        "vast_id": 101,
    }
    assert clusters[1]["tier"] == "8×H100"
    assert clusters[1]["target"] == "root@1.2.3.4"


def test_build_offer_query_and_guardrails() -> None:
    cfg = vast_fleet.GuardrailConfig(
        max_dph=15.0,
        max_clusters=2,
        max_fleet_dph=25.0,
        verified_only=True,
        min_reliability=0.98,
        min_inet_down=600.0,
        min_disk_gb=250,
    )
    q = vast_fleet.build_offer_query(gpu_name="RTX PRO 6000", num_gpus=8, cfg=cfg, extra_query="geolocation=US")
    assert "gpu_name=RTX_PRO_6000" in q
    assert "num_gpus=8" in q
    assert "dph_total<=15.0" in q
    assert "verified=true" in q
    assert "geolocation=US" in q

    active = [{"id": 1, "actual_status": "running", "dph_total": 11.0}]
    vast_fleet.check_launch_guardrails({"id": 9, "dph_total": 14.0, "verified": True}, active, cfg)

    with pytest.raises(vast_fleet.FleetGuardrailError, match="max_dph"):
        vast_fleet.check_launch_guardrails({"id": 9, "dph_total": 15.5, "verified": True}, active, cfg)

    with pytest.raises(vast_fleet.FleetGuardrailError, match="unverified"):
        vast_fleet.check_launch_guardrails({"id": 9, "dph_total": 10.0, "verified": False}, active, cfg)

    with pytest.raises(vast_fleet.FleetGuardrailError, match="max_fleet_dph"):
        vast_fleet.check_launch_guardrails({"id": 9, "dph_total": 14.5, "verified": True}, active, cfg)

    two_active = active + [{"id": 2, "actual_status": "loading", "dph_total": 5.0}]
    with pytest.raises(vast_fleet.FleetGuardrailError, match="max_clusters"):
        vast_fleet.check_launch_guardrails({"id": 9, "dph_total": 5.0, "verified": True}, two_active, cfg)


def test_build_launch_args_and_redaction() -> None:
    exec_args, disp_args = vast_fleet.build_launch_args(
        987654,
        label="wave-v114",
        fast_cache_archives="real_box_grounding_v1.tar.zst,audio_decision_v1.tar.zst",
        ssh_pubkey="ssh-ed25519 AAAA test@hub",
        hf_token="hf_supersecret123",
        docker_login="ghcr.io user ghp_supersecretlogin",
    )
    assert exec_args[:3] == ["create", "instance", "987654"]
    assert vast_fleet.DEFAULT_IMAGE in exec_args
    assert "--ssh" in exec_args and "--direct" in exec_args
    assert "--label" in exec_args and "wave-v114" in exec_args
    assert "--login" in exec_args and "ghcr.io user ghp_supersecretlogin" in exec_args
    assert "--login" in disp_args and "ghp_supersecretlogin" not in " ".join(disp_args)

    exec_env = exec_args[exec_args.index("--env") + 1]
    disp_env = disp_args[disp_args.index("--env") + 1]
    assert "hf_supersecret123" in exec_env
    assert "hf_supersecret123" not in disp_env
    assert "<REDACTED>" in disp_env
    assert "HF_BUCKET=ericlewis/tern-decisions-master-v20-bucket" in disp_env
    assert "HF_FAST_CACHE_ARCHIVES=real_box_grounding_v1.tar.zst,audio_decision_v1.tar.zst" in disp_env
    assert vast_fleet.DEFAULT_HF_BUCKET == "ericlewis/tern-decisions-master-v20-bucket"
    assert "SYNC_SSH_PUBKEY='ssh-ed25519 AAAA test@hub'" in disp_env


def test_launch_offer_lookup_falls_back_to_ask_contract_id(monkeypatch) -> None:
    monkeypatch.setattr(vast_fleet, "resolve_vastai_bin", lambda: "vastai")
    monkeypatch.setattr(vast_fleet, "_has_default_vast_key_file", lambda *_: True)

    seen_queries: list[str] = []

    def fake_runner(cmd, **kwargs):
        if cmd[:3] == ["vastai", "show", "instances"]:
            return subprocess.CompletedProcess(cmd, 0, stdout="[]", stderr="")
        if cmd[:3] == ["vastai", "search", "offers"]:
            q = cmd[3]
            seen_queries.append(q)
            if q.startswith("id="):
                return subprocess.CompletedProcess(cmd, 0, stdout="[]", stderr="")
            return subprocess.CompletedProcess(
                cmd,
                0,
                stdout=json.dumps([{"id": 61711632, "dph_total": 12.8, "verified": True, "gpu_name": "RTX PRO 6000 S", "num_gpus": 8}]),
                stderr="",
            )
        raise AssertionError(f"Unexpected cmd: {cmd}")

    plan = vast_fleet.launch_instance(61711632, execute=False, runner=fake_runner)
    assert plan["offer_id"] == 61711632
    assert plan["gpu_name"] == "RTX PRO 6000 S"
    assert any(q.startswith("id=61711632") for q in seen_queries)
    assert any(q.startswith("ask_contract_id=61711632") for q in seen_queries)


def test_launch_and_destroy_dry_run_and_execute(monkeypatch) -> None:
    monkeypatch.setattr(vast_fleet, "resolve_vastai_bin", lambda: "vastai")
    monkeypatch.setattr(vast_fleet, "_has_default_vast_key_file", lambda *_: True)

    calls: list[list[str]] = []

    def fake_runner(cmd, **kwargs):
        calls.append(list(cmd))
        if cmd[:3] == ["vastai", "show", "instances"]:
            return subprocess.CompletedProcess(
                cmd,
                0,
                stdout=json.dumps([
                    {
                        "id": 77,
                        "actual_status": "running",
                        "dph_total": 10.0,
                        "ssh_host": "ssh9.vast.ai",
                        "ssh_port": 22022,
                    }
                ]),
                stderr="",
            )
        return subprocess.CompletedProcess(cmd, 0, stdout=json.dumps({"success": True, "new_contract": 88}), stderr="")

    dry = vast_fleet.launch_instance(
        555,
        execute=False,
        offer={"id": 555, "dph_total": 12.0, "verified": True, "gpu_name": "RTX PRO 6000", "num_gpus": 8},
        ssh_pubkey="ssh-ed25519 AAAA test",
        hf_token="hf_secret999",
        runner=fake_runner,
    )
    assert dry["executed"] is False
    assert "hf_secret999" not in json.dumps(dry)
    assert len(calls) == 1  # only show instances, no create

    live = vast_fleet.launch_instance(
        555,
        execute=True,
        offer={"id": 555, "dph_total": 12.0, "verified": True, "gpu_name": "RTX PRO 6000", "num_gpus": 8},
        ssh_pubkey="ssh-ed25519 AAAA test",
        runner=fake_runner,
    )
    assert live["executed"] is True
    assert live["result"]["new_contract"] == 88
    assert calls[-1][:4] == ["vastai", "create", "instance", "555"]

    d_dry = vast_fleet.destroy_instance(
        77,
        execute=False,
        sync_bucket="ericlewis/tern-forge",
        remote_paths=["/dev/shm/runs/v114"],
        ssh_key="/tmp/k",
        runner=fake_runner,
    )
    assert d_dry["executed"] is False
    assert len(d_dry["sync_commands"]) == 1
    assert "hf://buckets/ericlewis/tern-forge/v114" in d_dry["sync_commands"][0][-1]
    assert d_dry["destroy_command"] == ["vastai", "destroy", "instance", "77", "--yes", "--raw"]


def test_live_telemetry_resolve_rtx_clusters(tmp_path: Path, monkeypatch) -> None:
    custom_file = tmp_path / "clusters.json"
    custom_file.write_text(
        json.dumps([{"id": "c1", "label": "Custom", "tier": "8×PRO6K", "target": "root@1.1.1.1", "port": "2222", "gpus_expected": 8}]),
        encoding="utf-8",
    )
    monkeypatch.setenv("TESTFORGE_CLUSTERS_JSON", str(custom_file))
    got = live_telemetry.resolve_rtx_clusters(force_discovery=True)
    assert len(got) == 1 and got[0]["id"] == "c1"

    monkeypatch.delenv("TESTFORGE_CLUSTERS_JSON", raising=False)
    monkeypatch.setenv("TESTFORGE_VAST_DISCOVERY", "1")
    monkeypatch.setattr(vast_fleet, "resolve_vast_api_key", lambda: "vast_key_dummy")
    monkeypatch.setattr(
        vast_fleet,
        "list_instances",
        lambda **kwargs: [
            {
                "id": 901,
                "label": "auto-r1",
                "actual_status": "running",
                "gpu_name": "RTX PRO 6000",
                "num_gpus": 8,
                "dph_total": 13.0,
                "ssh_host": "ssh3.vast.ai",
                "ssh_port": 30022,
            }
        ],
    )
    discovered = live_telemetry.resolve_rtx_clusters(force_discovery=True)
    assert len(discovered) == 1 and discovered[0]["id"] == "vast_901"

    monkeypatch.setenv("TESTFORGE_VAST_DISCOVERY", "0")
    fallback = live_telemetry.resolve_rtx_clusters(force_discovery=True)
    assert fallback == live_telemetry.RTX_CLUSTERS
