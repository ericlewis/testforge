"""Offline unit tests for scripts/rex_worker_policy_canary.py and AGENTS.md §6 rollout gate."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = REPO_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import rex_worker_policy_canary as canary  # noqa: E402

ALLOWED_CANARY_TARGETS = ("banana", "banana.tail6b82b4.ts.net")

DENIED_RESERVED_AND_UNKNOWN_TARGETS = (
    "bolt",
    "bolt-1",
    "codex-bolt",
    "breeze",
    "codex-breeze",
    "breeze-1.tail6b82b4.ts.net",
    "bolt.tail6b82b4.ts.net",
    "blossom",
    "unknown-host",
    "100.64.0.99",
)


@pytest.mark.parametrize("principal", [canary.WORKER_TAG, canary.WORKER_SSH_PRINCIPAL])
@pytest.mark.parametrize("host", ALLOWED_CANARY_TARGETS)
def test_worker_allowed_only_on_banana_canary(principal: str, host: str) -> None:
    policy = canary.build_canary_policy()
    res = canary.evaluate_worker_access(principal, host, policy)
    assert res["decision"] == "ALLOW"
    assert res["reason"] == "scoped_worker_canary_allow"
    assert res["host_tag"] == canary.ALLOWED_HOST_TAG


@pytest.mark.parametrize("principal", [canary.WORKER_TAG, canary.WORKER_SSH_PRINCIPAL, "untrusted-agent"])
@pytest.mark.parametrize("host", DENIED_RESERVED_AND_UNKNOWN_TARGETS)
def test_worker_denied_on_reserved_and_unknown_hosts(principal: str, host: str) -> None:
    policy = canary.build_canary_policy()
    res = canary.evaluate_worker_access(principal, host, policy)
    assert res["decision"] == "DENY"


def test_tailscale_acl_isolates_human_and_scopes_worker_strictly() -> None:
    policy = canary.build_canary_policy()
    acl = policy["tailscale_acl"]
    assert acl["default_policy"] == "deny"

    worker_rules = [r for r in acl["acls"] if canary.WORKER_TAG in r.get("src", ())]
    assert len(worker_rules) == 1
    assert worker_rules[0]["dst"] == [
        f"{canary.ALLOWED_HOST_TAG}:22",
        f"{canary.ALLOWED_HOST_TAG}:443",
    ]
    for r in worker_rules:
        assert all(canary.RESERVED_HOST_TAG not in d and "*:*" != d for d in r["dst"])

    worker_ssh_rules = [r for r in acl["ssh"] if canary.WORKER_TAG in r.get("src", ())]
    assert len(worker_ssh_rules) == 1
    assert worker_ssh_rules[0]["dst"] == [canary.ALLOWED_HOST_TAG]
    assert worker_ssh_rules[0]["users"] == [canary.WORKER_SSH_PRINCIPAL]

    # Human operator rule remains completely separate and untouched.
    human_res = canary.evaluate_worker_access(canary.HUMAN_PRINCIPAL, "banana", policy)
    assert human_res["decision"] == "ALLOW"
    assert human_res["reason"] == "human_principal_isolated_untouched"
    assert canary.HUMAN_PRINCIPAL not in str(policy["worker_ssh_config"])


def test_worker_ssh_config_pure_python_and_openssh_parse(tmp_path: Path) -> None:
    dummy_key = tmp_path / "rex_worker_canary_ed25519"
    dummy_key.write_text("DUMMY-TEST-KEY-MATERIAL\n", encoding="utf-8")
    cfg_text = canary.render_worker_ssh_config(identity_file=str(dummy_key))

    assert "IdentitiesOnly yes" in cfg_text
    assert f"IdentityFile {dummy_key}" in cfg_text
    assert "ProxyCommand false" in cfg_text
    assert "HostName 0.0.0.0" in cfg_text

    # Pure-Python first-match-wins parser check
    for host in ALLOWED_CANARY_TARGETS:
        res = canary.evaluate_ssh_config(host, cfg_text)
        assert res["decision"] == "ALLOW"
        assert res["options"]["identitiesonly"] == "yes"
        assert res["options"]["user"] == canary.WORKER_SSH_PRINCIPAL
        assert res["options"]["proxycommand"].lower() == "none"

    for bad_host in DENIED_RESERVED_AND_UNKNOWN_TARGETS:
        res = canary.evaluate_ssh_config(bad_host, cfg_text)
        assert res["decision"] == "DENY"
        assert res["options"]["hostname"] == "0.0.0.0"
        assert res["options"]["proxycommand"].lower() == "false"

    # Real OpenSSH offline config parser (`ssh -G -F`), zero network calls.
    ssh_bin = shutil.which("ssh")
    if ssh_bin is not None:
        cfg_file = tmp_path / "worker_ssh_config"
        cfg_file.write_text(cfg_text, encoding="utf-8")

        allow_proc = subprocess.run(
            [ssh_bin, "-G", "-F", str(cfg_file), "banana"],
            capture_output=True,
            text=True,
            check=True,
        )
        allow_opts = dict(
            line.split(None, 1)
            for line in allow_proc.stdout.splitlines()
            if " " in line
        )
        assert allow_opts["hostname"] == "banana.tail6b82b4.ts.net"
        assert allow_opts["user"] == canary.WORKER_SSH_PRINCIPAL
        assert allow_opts["identitiesonly"] == "yes"
        assert allow_opts.get("proxycommand", "").lower() in ("", "none")

        for bad_host in DENIED_RESERVED_AND_UNKNOWN_TARGETS:
            deny_proc = subprocess.run(
                [ssh_bin, "-G", "-F", str(cfg_file), bad_host],
                capture_output=True,
                text=True,
                check=True,
            )
            deny_opts = dict(
                line.split(None, 1)
                for line in deny_proc.stdout.splitlines()
                if " " in line
            )
            assert deny_opts["hostname"] == "0.0.0.0"
            assert deny_opts.get("proxycommand") == "false"


def test_cli_dump_and_evaluate() -> None:
    cli_dump = subprocess.run(
        [sys.executable, str(SCRIPTS_DIR / "rex_worker_policy_canary.py"), "dump", "--format", "json"],
        capture_output=True,
        text=True,
        check=True,
    )
    parsed = json.loads(cli_dump.stdout)
    assert parsed["live_mutations"] is False
    assert parsed["worker_principal"] == canary.WORKER_TAG

    cli_allow = subprocess.run(
        [
            sys.executable,
            str(SCRIPTS_DIR / "rex_worker_policy_canary.py"),
            "evaluate",
            "--principal",
            canary.WORKER_TAG,
            "--host",
            "banana",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert cli_allow.returncode == 0
    assert json.loads(cli_allow.stdout)["decision"] == "ALLOW"

    cli_deny = subprocess.run(
        [
            sys.executable,
            str(SCRIPTS_DIR / "rex_worker_policy_canary.py"),
            "evaluate",
            "--principal",
            canary.WORKER_TAG,
            "--host",
            "breeze-1.tail6b82b4.ts.net",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert cli_deny.returncode == 2
    assert json.loads(cli_deny.stdout)["decision"] == "DENY"


def test_agents_md_documents_scoped_worker_rollout_gate() -> None:
    agents_text = (REPO_ROOT / "AGENTS.md").read_text(encoding="utf-8")
    assert "scripts/rex_worker_policy_canary.py" in agents_text
    assert "gated" in agents_text.lower()
