from pathlib import Path

from testforge.box import live_telemetry


def test_resolve_ssh_key_path_defaults_to_home(monkeypatch) -> None:
    monkeypatch.delenv("TESTFORGE_SSH_KEY", raising=False)
    expected = str(Path.home() / ".ssh" / "id_ed25519")
    assert live_telemetry.resolve_ssh_key_path() == expected
    assert live_telemetry.SSH_KEY_PATH == expected


def test_resolve_ssh_key_path_honors_env_and_expanduser(monkeypatch) -> None:
    monkeypatch.setenv("TESTFORGE_SSH_KEY", "~/custom_deploy_key")
    assert live_telemetry.resolve_ssh_key_path() == str(Path.home() / "custom_deploy_key")
    monkeypatch.setenv("TESTFORGE_SSH_KEY", "   ")
    assert live_telemetry.resolve_ssh_key_path() == str(Path.home() / ".ssh" / "id_ed25519")
