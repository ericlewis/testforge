"""Offline unit tests for scripts/rex_fleet.py."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = REPO_ROOT / "scripts"
REX_FLEET_SCRIPT = SCRIPTS_DIR / "rex_fleet.py"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import rex_fleet  # noqa: E402


@pytest.mark.parametrize(
    "bad_host",
    [
        "bolt",
        "BOLT",
        "bolt-1",
        "codex-bolt",
        "breeze",
        "BREEZE",
        "codex-breeze",
        "ssh://bolt-1",
        "ssh://codex-bolt",
        "ssh://breeze",
        "ssh://user@bolt-1:22",
        "bolt.tail6b82b4.ts.net",
        "breeze.tail6b82b4.ts.net",
    ],
)
def test_forbidden_hosts_unconditionally_rejected(bad_host: str) -> None:
    assert rex_fleet.is_forbidden_host(bad_host) is True
    with pytest.raises(ValueError, match="forbidden"):
        rex_fleet.build_run_argv(["echo", "hi"], host=bad_host)
    with pytest.raises(ValueError, match="forbidden"):
        rex_fleet.build_capture_argv(block="b1", host=bad_host)
    with pytest.raises(ValueError, match="forbidden"):
        rex_fleet.build_wait_argv(target="b1", host=bad_host)
    with pytest.raises(ValueError, match="forbidden"):
        rex_fleet.build_status_argvs(host=bad_host)
    with pytest.raises(ValueError, match="forbidden"):
        rex_fleet.build_hosts_argv("check", targets=[bad_host])


def test_unknown_host_rejected() -> None:
    with pytest.raises(ValueError, match="Unsupported Rex fleet host"):
        rex_fleet.build_run_argv(["echo", "ok"], host="fat-karen")


@pytest.mark.parametrize(
    "secret_spec,secret_val",
    [
        ("HF_TOKEN=hf_super_secret_123", "hf_super_secret_123"),
        ("VAST_API_KEY=vast_key_999", "vast_key_999"),
        ("HERB_API_KEY", ""),
        ("AUTH_SECRET", ""),
        ("MY_PASSWORD=pw123", "pw123"),
        ("CLOUD_CREDENTIAL=cred_xyz", "cred_xyz"),
        ("bearer_token=tok_lower", "tok_lower"),
        ("GITHUB_AUTH=gh_val", "gh_val"),
    ],
)
def test_secret_env_variables_unconditionally_rejected_without_leaking_values(
    secret_spec: str, secret_val: str
) -> None:
    with pytest.raises(ValueError, match="Refusing secret-like --env") as exc_info:
        rex_fleet.build_run_argv(["python3", "train.py"], env=[secret_spec])
    if secret_val:
        assert secret_val not in str(exc_info.value)


@pytest.mark.parametrize(
    "safe_spec",
    [
        "PYTHONPATH=src",
        "CUDA_VISIBLE_DEVICES=0",
        "HF_XET_HIGH_PERFORMANCE=1",
        "RUSTFLAGS=-C target-feature=+fp16",
        "OMP_NUM_THREADS",
    ],
)
def test_harmless_env_variables_allowed(safe_spec: str) -> None:
    argv = rex_fleet.build_run_argv(["pytest", "-q"], env=[safe_spec])
    assert argv == [
        "rex",
        "run",
        "--focus=false",
        "--env",
        safe_spec,
        "--",
        "pytest",
        "-q",
    ]


def test_run_argv_construction_local_hub_vs_remote_spark_and_flags() -> None:
    # Local hub defaults to `--focus=false` without `-S`.
    local_argv = rex_fleet.build_run_argv(
        ["--", ".venv/bin/python", "-m", "pytest", "-q"],
        host="hub",
        session="testforge",
        label="eval-smoke",
        cwd="/dev/shm",
        keep_open=True,
        wait=True,
        env=["CUDA_VISIBLE_DEVICES=0"],
    )
    assert local_argv == [
        "rex",
        "run",
        "-s",
        "testforge",
        "--label",
        "eval-smoke",
        "--cwd",
        "/dev/shm",
        "--wait",
        "--keep-open",
        "--focus=false",
        "--env",
        "CUDA_VISIBLE_DEVICES=0",
        "--",
        ".venv/bin/python",
        "-m",
        "pytest",
        "-q",
    ]

    # Remote Spark uses `-S <host>` and normalizes `codex-` / `ssh://`.
    remote_argv = rex_fleet.build_run_argv(
        ["nvidia-smi"],
        host="banana",
        session="testforge",
        label="gpu-check",
        keep_open=True,
    )
    assert remote_argv == [
        "rex",
        "-S",
        "banana",
        "run",
        "-s",
        "testforge",
        "--label",
        "gpu-check",
        "--keep-open",
        "--focus=false",
        "--",
        "nvidia-smi",
    ]
    assert rex_fleet.build_run_argv(["echo", "hi"], host="ssh://codex-banana")[:4] == [
        "rex",
        "-S",
        "banana",
        "run",
    ]

    # Explicit `--focus` replaces `--focus=false`.
    focused = rex_fleet.build_run_argv(["bash"], focus=True)
    assert "--focus" in focused
    assert "--focus=false" not in focused


def test_status_hosts_capture_wait_argv_builders() -> None:
    assert rex_fleet.build_status_argvs() == [
        ["rex", "server", "status"],
        ["rex", "ls"],
        ["rex", "hosts", "list"],
    ]
    assert rex_fleet.build_status_argvs(host="bunny") == [
        ["rex", "-S", "bunny", "server", "status"],
        ["rex", "-S", "bunny", "ls"],
        ["rex", "hosts", "list"],
    ]
    assert rex_fleet.build_hosts_argv() == ["rex", "hosts", "list"]
    assert rex_fleet.build_hosts_argv("check", targets=["banana", "blossom"], json_output=True) == [
        "rex",
        "hosts",
        "check",
        "--json",
        "banana",
        "blossom",
    ]
    assert rex_fleet.build_capture_argv(block="b42", host="blossom", trim=True) == [
        "rex",
        "-S",
        "blossom",
        "capture",
        "--block",
        "b42",
        "--trim",
    ]
    assert rex_fleet.build_wait_argv(target="b42", host="banana", for_duration="5m", json_output=True) == [
        "rex",
        "-S",
        "banana",
        "wait",
        "b42",
        "--for",
        "5m",
        "--json",
    ]


def test_main_dry_run_never_invokes_subprocess(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    called = False

    def _boom(*args, **kwargs):
        nonlocal called
        called = True
        raise AssertionError("subprocess.run must not be called on --dry-run or validation error")

    monkeypatch.setattr(rex_fleet.subprocess, "run", _boom)

    rc = rex_fleet.main(
        [
            "run",
            "--host",
            "banana",
            "--session",
            "testforge",
            "--label",
            "rust-build",
            "--cwd",
            "/tmp/build",
            "--keep-open",
            "--wait",
            "--env",
            "PYTHONPATH=src",
            "--dry-run",
            "--",
            "cargo",
            "test",
            "--lib",
        ]
    )
    assert rc == 0
    assert called is False
    parsed = json.loads(capsys.readouterr().out)
    assert parsed == [
        "rex",
        "-S",
        "banana",
        "run",
        "-s",
        "testforge",
        "--label",
        "rust-build",
        "--cwd",
        "/tmp/build",
        "--wait",
        "--keep-open",
        "--focus=false",
        "--env",
        "PYTHONPATH=src",
        "--",
        "cargo",
        "test",
        "--lib",
    ]

    assert rex_fleet.main(["status", "--dry-run"]) == 0
    status_argvs = json.loads(capsys.readouterr().out)
    assert status_argvs == [
        ["rex", "server", "status"],
        ["rex", "ls"],
        ["rex", "hosts", "list"],
    ]

    assert rex_fleet.main(["run", "--host", "codex-bolt", "--", "echo", "nope"]) == 2
    assert "forbidden" in capsys.readouterr().err
    assert called is False


def test_cli_entrypoint_dry_run_and_validation_errors() -> None:
    cli_ok = subprocess.run(
        [
            sys.executable,
            str(REX_FLEET_SCRIPT),
            "run",
            "--host",
            "banana",
            "--label",
            "smoke",
            "--dry-run",
            "--",
            "echo",
            "ok",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    assert json.loads(cli_ok.stdout)[:4] == ["rex", "-S", "banana", "run"]

    cli_bolt = subprocess.run(
        [sys.executable, str(REX_FLEET_SCRIPT), "run", "--host", "ssh://bolt-1", "--", "echo", "nope"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert cli_bolt.returncode == 2
    assert "forbidden" in cli_bolt.stderr

    cli_secret = subprocess.run(
        [
            sys.executable,
            str(REX_FLEET_SCRIPT),
            "run",
            "--host",
            "hub",
            "--env",
            "HF_TOKEN=hf_do_not_leak",
            "--",
            "echo",
            "nope",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert cli_secret.returncode == 2
    assert "Refusing secret-like" in cli_secret.stderr
    assert "hf_do_not_leak" not in cli_secret.stderr
