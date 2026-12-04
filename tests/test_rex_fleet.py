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
        "ssh://user:password@bolt",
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


def test_diagnostics_omit_raw_uri_and_userinfo() -> None:
    with pytest.raises(ValueError) as exc_bolt:
        rex_fleet.resolve_server_target("ssh://user:password@bolt")
    msg_bolt = str(exc_bolt.value)
    assert "'bolt'" in msg_bolt
    assert "user" not in msg_bolt
    assert "password" not in msg_bolt
    assert "ssh://" not in msg_bolt

    with pytest.raises(ValueError) as exc_unknown:
        rex_fleet.resolve_server_target("ssh://user:password@unknown")
    msg_unknown = str(exc_unknown.value)
    assert "'unknown'" in msg_unknown
    assert "user" not in msg_unknown
    assert "password" not in msg_unknown
    assert "ssh://" not in msg_unknown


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
        "PS1=build> ",
        "PADDED=  leading and trailing  ",
        "EMPTY=",
        "OMP_NUM_THREADS",
    ],
)
def test_harmless_env_variables_allowed_and_preserve_whitespace(
    monkeypatch: pytest.MonkeyPatch, safe_spec: str
) -> None:
    monkeypatch.setenv("XDG_RUNTIME_DIR", "/tmp/rex-rt-safe")
    argv = rex_fleet.build_run_argv(["pytest", "-q"], env=[safe_spec])
    assert argv == [
        "rex",
        "-S",
        "unix:///tmp/rex-rt-safe/rex/server.sock",
        "run",
        "--focus=false",
        "--env",
        safe_spec,
        "--",
        "pytest",
        "-q",
    ]


def test_run_argv_construction_local_hub_vs_remote_spark_and_flags(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("XDG_RUNTIME_DIR", "/tmp/rex-rt-1000")
    local_sock = "unix:///tmp/rex-rt-1000/rex/server.sock"

    # Local hub pins explicit `-S unix://.../rex/server.sock` and defaults to `--focus=false`.
    local_argv = rex_fleet.build_run_argv(
        ["--", ".venv/bin/python", "-m", "pytest", "-q"],
        host="hub",
        session="testforge",
        label="eval-smoke",
        cwd="/dev/shm",
        keep_open=True,
        wait=True,
        env=["CUDA_VISIBLE_DEVICES=0", "PS1=build> "],
    )
    assert local_argv == [
        "rex",
        "-S",
        local_sock,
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
        "--env",
        "PS1=build> ",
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


def test_status_hosts_capture_wait_argv_builders(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("XDG_RUNTIME_DIR", "/tmp/rex-rt-builders")
    local_sock = "unix:///tmp/rex-rt-builders/rex/server.sock"

    assert rex_fleet.build_status_argvs() == [
        ["rex", "-S", local_sock, "server", "status"],
        ["rex", "-S", local_sock, "ls"],
        ["rex", "hosts", "list"],
    ]
    assert rex_fleet.build_status_argvs(host="bunny") == [
        ["rex", "-S", "bunny", "server", "status"],
        ["rex", "-S", "bunny", "ls"],
        ["rex", "hosts", "list"],
    ]
    assert rex_fleet.build_hosts_argv() == ["rex", "hosts", "list"]
    with pytest.raises(ValueError, match="requires explicit"):
        rex_fleet.build_hosts_argv("check")
    assert rex_fleet.build_hosts_argv("check", targets=["banana", "blossom"], json_output=True) == [
        "rex",
        "hosts",
        "check",
        "--json",
        "banana",
        "blossom",
    ]
    assert rex_fleet.build_capture_argv(block="b42", host="hub", trim=True) == [
        "rex",
        "-S",
        local_sock,
        "capture",
        "--block",
        "b42",
        "--trim",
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


def test_stubbed_transport_pins_hub_socket_scrubs_rex_server_and_refuses_bad_requests(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("REX_SERVER", "ssh://bolt-1")
    monkeypatch.setenv("XDG_RUNTIME_DIR", "/tmp/rex-rt-stub")
    expected_sock = "unix:///tmp/rex-rt-stub/rex/server.sock"

    recorded: list[tuple[list[str], dict[str, str]]] = []

    class _FakeCompleted:
        def __init__(self, returncode: int = 0) -> None:
            self.returncode = returncode

    def _fake_run(cmd, **kwargs):
        recorded.append((list(cmd), dict(kwargs.get("env") or {})))
        return _FakeCompleted(0)

    monkeypatch.setattr(rex_fleet.subprocess, "run", _fake_run)

    # All rejected inputs must fail closed with ZERO transport/subprocess calls and no secret/userinfo leak.
    rejected_cases = [
        (["run", "--host", "bolt", "--", "echo", "hi"], "forbidden", ()),
        (["run", "--host", "breeze", "--", "echo", "hi"], "forbidden", ()),
        (["run", "--host", "ssh://user:pw_secret@bolt", "--", "echo", "hi"], "forbidden", ("pw_secret", "user", "ssh://")),
        (["run", "--host", "ssh://user:pw_secret@unknown", "--", "echo", "hi"], "Unsupported Rex fleet host", ("pw_secret", "user", "ssh://")),
        (["hosts", "check"], "requires explicit", ()),
        (["hosts", "--check"], "requires explicit", ()),
        (["run", "--host", "hub", "--env", "HF_TOKEN=tok_hidden", "--", "echo", "hi"], "Refusing secret-like", ("tok_hidden",)),
    ]
    for cli_args, err_substr, forbidden_leaks in rejected_cases:
        rc = rex_fleet.main(cli_args)
        assert rc == 2
        err = capsys.readouterr().err
        assert err_substr in err
        for leak in forbidden_leaks:
            assert leak not in err
    assert recorded == []

    # Valid hub commands pin `-S unix:///.../rex/server.sock` and scrub `REX_SERVER` from child env.
    assert rex_fleet.main(["status", "--host", "hub"]) == 0
    assert rex_fleet.main(["run", "--host", "hub", "--session", "testforge", "--label", "build", "--env", "PS1=build> ", "--", "echo", "ok"]) == 0
    assert rex_fleet.main(["capture", "--block", "b99", "--host", "hub", "--trim"]) == 0
    assert rex_fleet.main(["wait", "--target", "b99", "--host", "hub"]) == 0
    assert rex_fleet.main(["run", "--host", "banana", "--", "nvidia-smi"]) == 0
    assert rex_fleet.main(["hosts", "--check", "banana"]) == 0

    expected_argvs = [
        ["rex", "-S", expected_sock, "server", "status"],
        ["rex", "-S", expected_sock, "ls"],
        ["rex", "hosts", "list"],
        ["rex", "-S", expected_sock, "run", "-s", "testforge", "--label", "build", "--focus=false", "--env", "PS1=build> ", "--", "echo", "ok"],
        ["rex", "-S", expected_sock, "capture", "--block", "b99", "--trim"],
        ["rex", "-S", expected_sock, "wait", "b99"],
        ["rex", "-S", "banana", "run", "--focus=false", "--", "nvidia-smi"],
        ["rex", "hosts", "check", "banana"],
    ]
    assert [argv for argv, _ in recorded] == expected_argvs
    for _, child_env in recorded:
        assert "REX_SERVER" not in child_env


def test_main_dry_run_never_invokes_subprocess(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("XDG_RUNTIME_DIR", "/tmp/rex-rt-dry")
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
            "--env",
            "PS1=build> ",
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
        "--env",
        "PS1=build> ",
        "--",
        "cargo",
        "test",
        "--lib",
    ]

    assert rex_fleet.main(["status", "--dry-run"]) == 0
    status_argvs = json.loads(capsys.readouterr().out)
    assert status_argvs == [
        ["rex", "-S", "unix:///tmp/rex-rt-dry/rex/server.sock", "server", "status"],
        ["rex", "-S", "unix:///tmp/rex-rt-dry/rex/server.sock", "ls"],
        ["rex", "hosts", "list"],
    ]

    assert rex_fleet.main(["hosts", "--check", "banana", "--dry-run"]) == 0
    hosts_flag_argv = json.loads(capsys.readouterr().out)
    assert rex_fleet.main(["hosts", "check", "banana", "--dry-run"]) == 0
    hosts_pos_argv = json.loads(capsys.readouterr().out)
    assert hosts_flag_argv == hosts_pos_argv == ["rex", "hosts", "check", "banana"]

    assert rex_fleet.main(["hosts", "check", "--json", "banana", "--dry-run"]) == 0
    assert json.loads(capsys.readouterr().out) == ["rex", "hosts", "check", "--json", "banana"]
    assert rex_fleet.main(["hosts", "--check", "--json", "banana", "--dry-run"]) == 0
    assert json.loads(capsys.readouterr().out) == ["rex", "hosts", "check", "--json", "banana"]

    assert rex_fleet.main(["hosts", "check"]) == 2
    assert "requires explicit" in capsys.readouterr().err
    assert rex_fleet.main(["hosts", "--check"]) == 2
    assert "requires explicit" in capsys.readouterr().err
    assert rex_fleet.main(["run", "--host", "codex-bolt", "--", "echo", "nope"]) == 2
    assert "forbidden" in capsys.readouterr().err
    assert called is False


def test_cli_entrypoint_dry_run_and_validation_errors() -> None:
    cli_hosts_flag = subprocess.run(
        [sys.executable, str(REX_FLEET_SCRIPT), "hosts", "--check", "banana", "--dry-run"],
        capture_output=True,
        text=True,
        check=True,
    )
    assert json.loads(cli_hosts_flag.stdout) == ["rex", "hosts", "check", "banana"]

    cli_hosts_interleaved = subprocess.run(
        [sys.executable, str(REX_FLEET_SCRIPT), "hosts", "check", "--json", "banana", "--dry-run"],
        capture_output=True,
        text=True,
        check=True,
    )
    assert json.loads(cli_hosts_interleaved.stdout) == ["rex", "hosts", "check", "--json", "banana"]

    cli_hosts_empty = subprocess.run(
        [sys.executable, str(REX_FLEET_SCRIPT), "hosts", "--check"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert cli_hosts_empty.returncode == 2
    assert "requires explicit" in cli_hosts_empty.stderr

    cli_hosts_pos_empty = subprocess.run(
        [sys.executable, str(REX_FLEET_SCRIPT), "hosts", "check", "--json"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert cli_hosts_pos_empty.returncode == 2
    assert "requires explicit" in cli_hosts_pos_empty.stderr

    cli_hosts_uri_creds = subprocess.run(
        [sys.executable, str(REX_FLEET_SCRIPT), "hosts", "ssh://user:password@bolt"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert cli_hosts_uri_creds.returncode == 2
    assert "forbidden" in cli_hosts_uri_creds.stderr
    assert "password" not in cli_hosts_uri_creds.stderr
    assert "user" not in cli_hosts_uri_creds.stderr
    assert "ssh://" not in cli_hosts_uri_creds.stderr

    cli_argparse_uri_creds = subprocess.run(
        [sys.executable, str(REX_FLEET_SCRIPT), "hosts", "--bogus=ssh://user:password@bolt"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert cli_argparse_uri_creds.returncode == 2
    assert "password" not in cli_argparse_uri_creds.stderr
    assert "user" not in cli_argparse_uri_creds.stderr
    assert "ssh://" not in cli_argparse_uri_creds.stderr

    cli_bad_subcmd_creds = subprocess.run(
        [sys.executable, str(REX_FLEET_SCRIPT), "ssh://user:password@bolt"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert cli_bad_subcmd_creds.returncode == 2
    assert "password" not in cli_bad_subcmd_creds.stderr
    assert "user" not in cli_bad_subcmd_creds.stderr
    assert "ssh://" not in cli_bad_subcmd_creds.stderr

    cli_ok = subprocess.run(
        [
            sys.executable,
            str(REX_FLEET_SCRIPT),
            "run",
            "--host",
            "banana",
            "--label",
            "smoke",
            "--env",
            "PS1=build> ",
            "--dry-run",
            "--",
            "echo",
            "ok",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    parsed_cli = json.loads(cli_ok.stdout)
    assert parsed_cli[:4] == ["rex", "-S", "banana", "run"]
    assert "PS1=build> " in parsed_cli

    cli_bolt = subprocess.run(
        [
            sys.executable,
            str(REX_FLEET_SCRIPT),
            "run",
            "--host",
            "ssh://user:password@bolt",
            "--",
            "echo",
            "nope",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert cli_bolt.returncode == 2
    assert "forbidden" in cli_bolt.stderr
    assert "password" not in cli_bolt.stderr
    assert "ssh://" not in cli_bolt.stderr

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


def test_cli_redacts_whole_value_spaces_and_quotes_on_stderr(capsys: pytest.CaptureFixture[str]) -> None:
    # Direct diagnostic scrubber handles spaces, outer quotes, and quoted URI credentials.
    for raw_diag, forbidden_substrings in [
        ("unrecognized arguments: TOKEN=alpha beta", ("alpha", "beta")),
        ('unrecognized arguments: TOKEN="alpha beta"', ("alpha", "beta")),
        ("invalid choice: 'secret=foo bar' (choose from 'status', 'hosts')", ("foo", "bar")),
        ("unrecognized arguments: 'ssh://user:my secret@bolt'", ("user", "my", "secret", "ssh://")),
        ('unrecognized arguments: "--bogus=ssh://user:pass word@bolt"', ("user", "pass", "word", "ssh://")),
    ]:
        scrubbed = rex_fleet._scrub_diagnostic_secrets(raw_diag)
        assert "<redacted>" in scrubbed
        for needle in forbidden_substrings:
            assert needle not in scrubbed, f"leaked {needle!r} in {scrubbed!r}"

    # Parser & action error paths via main() and subprocess CLI never leak trailing words or quotes.
    for bad_argv, leaked_tokens, expect_marker in [
        (["status", "--bogus", "TOKEN=alpha beta"], ("alpha", "beta"), True),
        (["status", "--bogus", "TOKEN=alpha", "beta"], ("alpha", "beta"), True),
        (["status", "--bogus", 'TOKEN="alpha beta"'], ("alpha", "beta"), True),
        (["hosts", "--bogus=TOKEN=alpha beta"], ("alpha", "beta"), True),
        (["hosts", '--bogus=TOKEN="alpha beta"'], ("alpha", "beta"), True),
        (["hosts", "--bogus", "TOKEN=alpha beta"], ("alpha", "beta"), False),
        (["secret=foo bar"], ("foo", "bar"), True),
        (["hosts", "secret=foo bar"], ("foo", "bar"), True),
        (["status", "--bogus", "ssh://user:my secret@bolt"], ("user", "my", "secret", "ssh://"), True),
        (["hosts", '--bogus="ssh://user:pass word@bolt"'], ("user", "pass", "word", "ssh://"), True),
        (['ssh://user:pass "word"@bolt'], ("user", "pass", "word", "ssh://"), True),
    ]:
        try:
            rc = rex_fleet.main(bad_argv)
        except SystemExit as exc:
            rc = exc.code
        assert rc == 2
        captured = capsys.readouterr()
        if expect_marker:
            assert "<redacted>" in captured.err
        for needle in leaked_tokens:
            assert needle not in captured.err, f"argv={bad_argv!r} leaked {needle!r}: {captured.err!r}"

    for bad_argv, leaked_tokens in [
        (["status", "--bogus", 'TOKEN="alpha beta"'], ("alpha", "beta")),
        (["hosts", '--bogus=TOKEN="alpha beta"'], ("alpha", "beta")),
        (["secret=foo bar"], ("foo", "bar")),
        (["status", "--bogus", "ssh://user:my secret@bolt"], ("user", "my", "secret", "ssh://")),
    ]:
        proc = subprocess.run(
            [sys.executable, str(REX_FLEET_SCRIPT), *bad_argv],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 2
        assert "<redacted>" in proc.stderr
        for needle in leaked_tokens:
            assert needle not in proc.stderr, f"subprocess {bad_argv!r} leaked {needle!r}: {proc.stderr!r}"
