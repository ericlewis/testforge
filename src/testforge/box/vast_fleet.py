"""Guarded Vast.ai GPU fleet manager and telemetry discovery helpers."""

from __future__ import annotations

import json
import os
import shlex
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

DEFAULT_IMAGE = "ghcr.io/ericlewis/testforge-train:cu132"
HERB_TRAIN_IMAGE = "ghcr.io/ericlewis/herb-train:latest"
PUBLIC_BASE_IMAGE = "vastai/pytorch:2.14.1-cu132-cuda-13.2-mini-py312-2026-11-20"
DEFAULT_ONSTART_CMD = "/usr/local/bin/testforge-onstart.sh"
DEFAULT_HF_BUCKET = "ericlewis/tern-decisions-master-v20-bucket"
DEFAULT_GIT_REPO = "https://github.com/ericlewis/testforge.git"
DEFAULT_SECRETS_PATH = Path("~/.config/testforge/secrets.env")
DEFAULT_VAST_KEY_PATHS: tuple[Path, ...] = (
    Path("~/.config/vastai/vast_api_key"),
    Path("~/.vast_api_key"),
)


class FleetGuardrailError(RuntimeError):
    """Raised when a Vast.ai launch violates spend, cluster count, or host quality guardrails."""


class VastCLIError(RuntimeError):
    """Raised when the `vastai` CLI fails or returns unparseable output."""


@dataclass(frozen=True)
class GuardrailConfig:
    """Spend and quality guardrails for automated Vast.ai fleet operations."""

    max_dph: float = 18.0
    max_clusters: int = 4
    max_fleet_dph: float = 45.0
    verified_only: bool = True
    min_reliability: float = 0.97
    min_inet_down: float = 500.0
    min_disk_gb: int = 200

    @classmethod
    def from_env(cls) -> "GuardrailConfig":
        """Loads guardrail overrides from `TESTFORGE_VAST_*` environment variables."""

        def _f(name: str, default: float) -> float:
            raw = os.environ.get(name, "").strip()
            return float(raw) if raw else default

        def _i(name: str, default: int) -> int:
            raw = os.environ.get(name, "").strip()
            return int(raw) if raw else default

        def _b(name: str, default: bool) -> bool:
            raw = os.environ.get(name, "").strip().lower()
            if not raw:
                return default
            return raw not in ("0", "false", "no", "off")

        return cls(
            max_dph=_f("TESTFORGE_VAST_MAX_DPH", cls.max_dph),
            max_clusters=_i("TESTFORGE_VAST_MAX_CLUSTERS", cls.max_clusters),
            max_fleet_dph=_f("TESTFORGE_VAST_MAX_FLEET_DPH", cls.max_fleet_dph),
            verified_only=_b("TESTFORGE_VAST_VERIFIED_ONLY", cls.verified_only),
            min_reliability=_f("TESTFORGE_VAST_MIN_RELIABILITY", cls.min_reliability),
            min_inet_down=_f("TESTFORGE_VAST_MIN_INET_DOWN", cls.min_inet_down),
            min_disk_gb=_i("TESTFORGE_VAST_MIN_DISK_GB", cls.min_disk_gb),
        )


def _read_secret_from_env_file(key: str, path: Path | None = None) -> str | None:
    target = (path or DEFAULT_SECRETS_PATH).expanduser()
    if not target.is_file():
        return None
    try:
        lines = target.read_text(encoding="utf-8").splitlines()
    except OSError:
        return None
    for line in lines:
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or "=" not in stripped:
            continue
        k, v = stripped.split("=", 1)
        if k.strip() == key:
            val = v.strip().strip("\"'")
            if val:
                return val
    return None


def resolve_vast_api_key(
    secrets_path: Path | None = None,
    vast_key_paths: Sequence[Path] | None = None,
) -> str | None:
    """Resolves a Vast.ai API key from env, `secrets.env`, or `vastai` key files."""
    env_val = os.environ.get("VAST_API_KEY", "").strip()
    if env_val:
        return env_val

    sec_val = _read_secret_from_env_file("VAST_API_KEY", secrets_path)
    if sec_val:
        return sec_val

    for p in vast_key_paths or DEFAULT_VAST_KEY_PATHS:
        expanded = Path(p).expanduser()
        if expanded.is_file():
            try:
                content = expanded.read_text(encoding="utf-8").strip()
            except OSError:
                continue
            if content:
                return content
    return None


def resolve_hf_token(secrets_path: Path | None = None) -> str | None:
    """Resolves `HF_TOKEN` from environment or `secrets.env` without exposing it."""
    env_val = os.environ.get("HF_TOKEN", "").strip()
    if env_val:
        return env_val
    return _read_secret_from_env_file("HF_TOKEN", secrets_path)


def resolve_vastai_bin() -> str:
    """Finds the `vastai` executable on PATH or `~/.local/bin/vastai`."""
    found = shutil.which("vastai")
    if found:
        return found
    local_bin = Path.home() / ".local" / "bin" / "vastai"
    if local_bin.is_file():
        return str(local_bin)
    raise VastCLIError("`vastai` CLI not found on PATH or ~/.local/bin/vastai")


def _redact_text(text: str, secrets: Sequence[str | None]) -> str:
    out = text
    for s in secrets:
        if s and len(s) >= 4:
            out = out.replace(s, "<REDACTED>")
    return out


def _has_default_vast_key_file(vast_key_paths: Sequence[Path] | None = None) -> bool:
    for p in vast_key_paths or DEFAULT_VAST_KEY_PATHS:
        expanded = Path(p).expanduser()
        if expanded.is_file():
            try:
                if expanded.read_text(encoding="utf-8").strip():
                    return True
            except OSError:
                continue
    return False


def run_vastai_json(
    args: Sequence[str],
    *,
    api_key: str | None = None,
    timeout: float = 30.0,
    runner: Callable[..., Any] | None = None,
    secrets_path: Path | None = None,
    vast_key_paths: Sequence[Path] | None = None,
) -> Any:
    """Invokes `vastai <args> --raw` and parses its JSON payload."""
    bin_path = resolve_vastai_bin()
    cmd = [bin_path, *args, "--raw"]

    explicit_key = api_key.strip() if isinstance(api_key, str) and api_key.strip() else None
    resolved_key = explicit_key
    if resolved_key is None and not _has_default_vast_key_file(vast_key_paths):
        resolved_key = resolve_vast_api_key(secrets_path=secrets_path, vast_key_paths=vast_key_paths)

    if resolved_key:
        cmd.extend(["--api-key", resolved_key])

    exec_fn = runner or subprocess.run
    try:
        proc = exec_fn(
            cmd,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
    except Exception as exc:
        raise VastCLIError(_redact_text(f"vastai invocation failed: {exc}", [resolved_key])) from exc

    if proc.returncode != 0:
        err = _redact_text((proc.stderr or proc.stdout or "").strip(), [resolved_key])
        raise VastCLIError(f"vastai exited {proc.returncode}: {err}")

    raw_out = (proc.stdout or "").strip()
    if not raw_out:
        return None
    try:
        return json.loads(raw_out)
    except json.JSONDecodeError as exc:
        preview = _redact_text(raw_out[:240], [resolved_key])
        raise VastCLIError(f"vastai returned invalid JSON: {exc}: {preview}") from exc


def _extract_ssh_host_port(raw: Mapping[str, Any]) -> tuple[str | None, int | None]:
    ssh_host = raw.get("ssh_host")
    ssh_port = raw.get("ssh_port")
    if ssh_host and ssh_port is not None:
        try:
            return str(ssh_host).strip(), int(ssh_port)
        except (TypeError, ValueError):
            pass

    pub_ip = raw.get("public_ipaddr")
    ports = raw.get("ports")
    if pub_ip and isinstance(ports, Mapping):
        mapped = ports.get("22/tcp")
        if isinstance(mapped, Sequence) and mapped and isinstance(mapped[0], Mapping):
            hp = mapped[0].get("HostPort")
            if hp is not None:
                try:
                    return str(pub_ip).strip(), int(hp)
                except (TypeError, ValueError):
                    pass
    return (str(ssh_host).strip() if ssh_host else None), None


def normalize_instance(raw: Mapping[str, Any]) -> dict[str, Any]:
    """Normalizes a raw Vast.ai instance JSON object into a stable dict."""
    ssh_host, ssh_port = _extract_ssh_host_port(raw)
    status = raw.get("actual_status")
    if status is None:
        status = raw.get("cur_state") or "unknown"
    try:
        dph = float(raw.get("dph_total") or 0.0)
    except (TypeError, ValueError):
        dph = 0.0
    try:
        num_gpus = int(raw.get("num_gpus") or 0)
    except (TypeError, ValueError):
        num_gpus = 0
    return {
        "id": int(raw["id"]) if raw.get("id") is not None else None,
        "label": str(raw.get("label") or "").strip(),
        "actual_status": str(status).strip().lower(),
        "gpu_name": str(raw.get("gpu_name") or "").strip(),
        "num_gpus": num_gpus,
        "dph_total": round(dph, 4),
        "ssh_host": ssh_host,
        "ssh_port": ssh_port,
        "disk_space": float(raw.get("disk_space") or 0.0),
        "gpu_ram": float(raw.get("gpu_ram") or 0.0),
    }


def list_instances(
    *,
    running_only: bool = False,
    api_key: str | None = None,
    runner: Callable[..., Any] | None = None,
) -> list[dict[str, Any]]:
    """Lists Vast.ai instances as normalized dicts."""
    raw = run_vastai_json(["show", "instances"], api_key=api_key, runner=runner)
    if not isinstance(raw, list):
        return []
    out = [normalize_instance(item) for item in raw if isinstance(item, Mapping)]
    if running_only:
        out = [item for item in out if item.get("actual_status") == "running"]
    return out


def _short_gpu_tier(num_gpus: int, gpu_name: str) -> str:
    upper = gpu_name.upper()
    if "PRO 6000" in upper or "PRO_6000" in upper:
        short = "PRO6K"
    elif "H100" in upper:
        short = "H100"
    elif "H200" in upper:
        short = "H200"
    elif "B200" in upper:
        short = "B200"
    elif "A100" in upper:
        short = "A100"
    else:
        short = (gpu_name.replace("NVIDIA", "").strip() or "GPU")[:10]
    return f"{num_gpus}×{short}" if num_gpus > 0 else short


def instances_to_telemetry_clusters(instances: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Converts running Vast.ai instances into `live_telemetry.RTX_CLUSTERS` entries."""
    clusters: list[dict[str, Any]] = []
    for inst in instances:
        status = str(inst.get("actual_status") or "").lower()
        host = inst.get("ssh_host")
        port = inst.get("ssh_port")
        if status != "running" or not host or port is None:
            continue
        vid = inst.get("id")
        label = str(inst.get("label") or "").strip() or f"vast-{vid}"
        num_gpus = int(inst.get("num_gpus") or 0)
        gpu_name = str(inst.get("gpu_name") or "")
        clusters.append(
            {
                "id": f"vast_{vid}" if vid is not None else label,
                "label": label,
                "tier": _short_gpu_tier(num_gpus, gpu_name),
                "target": f"root@{host}",
                "port": str(port),
                "gpus_expected": max(1, num_gpus),
                "dph_total": float(inst.get("dph_total") or 0.0),
                "vast_id": vid,
            }
        )
    return clusters


def build_offer_query(
    *,
    gpu_name: str = "RTX_PRO_6000",
    num_gpus: int = 8,
    cfg: GuardrailConfig | None = None,
    extra_query: str = "",
) -> str:
    """Builds a `vastai search offers` query string bounded by guardrails."""
    g = cfg or GuardrailConfig.from_env()
    norm_gpu = gpu_name.strip().replace(" ", "_")
    parts = [
        "rentable=true",
        f"num_gpus={int(num_gpus)}",
        f"gpu_name={norm_gpu}",
        f"dph_total<={g.max_dph}",
        f"reliability>={g.min_reliability}",
        f"inet_down>={g.min_inet_down}",
        f"disk_space>={int(g.min_disk_gb)}",
    ]
    if g.verified_only:
        parts.append("verified=true")
    if extra_query.strip():
        parts.append(extra_query.strip())
    return " ".join(parts)


def search_offers(
    *,
    gpu_name: str = "RTX_PRO_6000",
    num_gpus: int = 8,
    cfg: GuardrailConfig | None = None,
    extra_query: str = "",
    order: str = "dph_total",
    limit: int = 15,
    api_key: str | None = None,
    runner: Callable[..., Any] | None = None,
) -> list[dict[str, Any]]:
    """Searches Vast.ai offers matching the hardware and guardrail constraints."""
    query = build_offer_query(gpu_name=gpu_name, num_gpus=num_gpus, cfg=cfg, extra_query=extra_query)
    raw = run_vastai_json(
        ["search", "offers", query, "-o", order],
        api_key=api_key,
        runner=runner,
    )
    if not isinstance(raw, list):
        return []
    return list(raw[: max(1, int(limit))])


def check_launch_guardrails(
    offer: Mapping[str, Any],
    active_instances: Sequence[Mapping[str, Any]],
    cfg: GuardrailConfig,
) -> None:
    """Raises `FleetGuardrailError` if launching `offer` breaches configured fleet guardrails."""
    offer_dph = float(offer.get("dph_total") or 0.0)
    if offer_dph > cfg.max_dph:
        raise FleetGuardrailError(
            f"Offer $/hr ({offer_dph:.2f}) exceeds max_dph guardrail ({cfg.max_dph:.2f})."
        )
    if cfg.verified_only and offer.get("verified") is False:
        raise FleetGuardrailError("Offer host is unverified and verified_only=True.")

    running = [
        inst
        for inst in active_instances
        if str(inst.get("actual_status") or "").lower() in ("running", "loading", "created", "starting")
    ]
    if len(running) >= cfg.max_clusters:
        raise FleetGuardrailError(
            f"Active cluster count ({len(running)}) already at max_clusters guardrail ({cfg.max_clusters})."
        )

    active_dph = sum(float(inst.get("dph_total") or 0.0) for inst in running)
    projected_dph = active_dph + offer_dph
    if projected_dph > cfg.max_fleet_dph:
        raise FleetGuardrailError(
            f"Projected fleet $/hr ({projected_dph:.2f}) exceeds max_fleet_dph guardrail ({cfg.max_fleet_dph:.2f})."
        )


def _read_default_ssh_pubkey() -> str | None:
    pub = Path.home() / ".ssh" / "id_ed25519.pub"
    if pub.is_file():
        try:
            txt = pub.read_text(encoding="utf-8").strip()
            return txt or None
        except OSError:
            return None
    return None


def _format_env_flag(env_pairs: Sequence[tuple[str, str]]) -> str:
    return " ".join(f"-e {k}={shlex.quote(v)}" for k, v in env_pairs if v)


def build_launch_args(
    offer_id: int,
    *,
    image: str = DEFAULT_IMAGE,
    disk_gb: int = 200,
    label: str = "",
    onstart_cmd: str = DEFAULT_ONSTART_CMD,
    hf_bucket: str = DEFAULT_HF_BUCKET,
    fast_cache_archives: str = "",
    git_repo: str = DEFAULT_GIT_REPO,
    git_ref: str = "main",
    ssh_pubkey: str | None = None,
    hf_token: str | None = None,
    docker_login: str | None = None,
) -> tuple[list[str], list[str]]:
    """Builds `(exec_args, redacted_display_args)` for `vastai create instance`."""
    resolved_pubkey = ssh_pubkey if ssh_pubkey is not None else _read_default_ssh_pubkey()

    base_env: list[tuple[str, str]] = [
        ("HF_BUCKET", hf_bucket),
        ("HF_FAST_CACHE_ARCHIVES", fast_cache_archives),
        ("TESTFORGE_GIT_REPO", git_repo),
        ("TESTFORGE_GIT_REF", git_ref),
    ]
    if resolved_pubkey:
        base_env.append(("SYNC_SSH_PUBKEY", resolved_pubkey))

    exec_env = list(base_env)
    display_env = list(base_env)
    if hf_token:
        exec_env.append(("HF_TOKEN", hf_token))
        display_env.append(("HF_TOKEN", "<REDACTED>"))

    def _assemble(pairs: Sequence[tuple[str, str]], login_val: str | None) -> list[str]:
        args = [
            "create",
            "instance",
            str(int(offer_id)),
            "--image",
            image,
            "--disk",
            str(int(disk_gb)),
            "--ssh",
            "--direct",
            "--onstart-cmd",
            onstart_cmd,
            "--env",
            _format_env_flag(pairs),
        ]
        if login_val:
            args.extend(["--login", login_val])
        if label.strip():
            args.extend(["--label", label.strip()])
        return args

    redacted_login = "<REDACTED>" if docker_login else None
    return _assemble(exec_env, docker_login), _assemble(display_env, redacted_login)


def resolve_docker_login(secrets_path: Path = DEFAULT_SECRETS_PATH) -> str | None:
    """Resolves optional Vast Docker registry login (`registry user pass`) from env or secrets file."""
    for var in ("VAST_DOCKER_LOGIN", "GHCR_PULL_AUTH"):
        val = (os.environ.get(var) or "").strip()
        if val:
            return val
    for var in ("VAST_DOCKER_LOGIN", "GHCR_PULL_AUTH"):
        val = _read_secret_from_env_file(var, secrets_path)
        if val:
            return val
    return None


def launch_instance(
    offer_id: int,
    *,
    execute: bool = False,
    offer: Mapping[str, Any] | None = None,
    cfg: GuardrailConfig | None = None,
    image: str = DEFAULT_IMAGE,
    disk_gb: int = 200,
    label: str = "",
    onstart_cmd: str = DEFAULT_ONSTART_CMD,
    hf_bucket: str = DEFAULT_HF_BUCKET,
    fast_cache_archives: str = "",
    git_repo: str = DEFAULT_GIT_REPO,
    git_ref: str = "main",
    ssh_pubkey: str | None = None,
    hf_token: str | None = None,
    docker_login: str | None = None,
    api_key: str | None = None,
    runner: Callable[..., Any] | None = None,
) -> dict[str, Any]:
    """Validates guardrails and either returns a dry-run launch plan or creates the Vast instance."""
    g = cfg or GuardrailConfig.from_env()
    active_instances = list_instances(api_key=api_key, runner=runner)

    target_offer = dict(offer) if offer is not None else None
    if target_offer is None:
        raw_offers: Any = []
        for q in (f"id={int(offer_id)}", f"ask_contract_id={int(offer_id)}"):
            raw_offers = run_vastai_json(
                ["search", "offers", q, "-o", "dph_total"],
                api_key=api_key,
                runner=runner,
            )
            if isinstance(raw_offers, list) and raw_offers:
                break
        if not isinstance(raw_offers, list) or not raw_offers:
            raise VastCLIError(f"Offer {offer_id} was not found or is no longer rentable.")
        target_offer = dict(raw_offers[0])

    check_launch_guardrails(target_offer, active_instances, g)
    exec_args, display_args = build_launch_args(
        offer_id,
        image=image,
        disk_gb=disk_gb,
        label=label,
        onstart_cmd=onstart_cmd,
        hf_bucket=hf_bucket,
        fast_cache_archives=fast_cache_archives,
        git_repo=git_repo,
        git_ref=git_ref,
        ssh_pubkey=ssh_pubkey,
        hf_token=hf_token,
        docker_login=docker_login,
    )

    plan: dict[str, Any] = {
        "executed": execute,
        "offer_id": int(offer_id),
        "offer_dph_total": float(target_offer.get("dph_total") or 0.0),
        "gpu_name": str(target_offer.get("gpu_name") or ""),
        "num_gpus": int(target_offer.get("num_gpus") or 0),
        "display_command": ["vastai", *display_args, "--raw"],
    }
    if not execute:
        return plan

    result = run_vastai_json(exec_args, api_key=api_key, runner=runner)
    plan["result"] = result
    return plan


def destroy_instance(
    instance_id: int,
    *,
    execute: bool = False,
    sync_bucket: str | None = None,
    remote_paths: Sequence[str] = (),
    ssh_key: str | None = None,
    api_key: str | None = None,
    runner: Callable[..., Any] | None = None,
) -> dict[str, Any]:
    """Optionally syncs `/dev/shm` artifacts to an HF Storage Bucket, then destroys a Vast instance."""
    bucket = (sync_bucket or "").strip().rstrip("/")
    if bucket and not bucket.startswith("hf://buckets/"):
        bucket = f"hf://buckets/{bucket.removeprefix('hf://')}"

    sync_commands: list[list[str]] = []
    if bucket and remote_paths:
        instances = list_instances(api_key=api_key, runner=runner)
        match = next((inst for inst in instances if inst.get("id") == int(instance_id)), None)
        if match is None or not match.get("ssh_host") or match.get("ssh_port") is None:
            raise VastCLIError(f"Cannot sync before destroy: SSH host/port unavailable for instance {instance_id}.")
        key_path = ssh_key or str(Path.home() / ".ssh" / "id_ed25519")
        for rpath in remote_paths:
            clean_path = rpath.rstrip("/")
            leaf = Path(clean_path).name or "artifact"
            remote_cmd = (
                f"/venv/main/bin/hf buckets sync {shlex.quote(clean_path)} "
                f"{shlex.quote(f'{bucket}/{leaf}')}"
            )
            sync_commands.append(
                [
                    "ssh",
                    "-o",
                    "BatchMode=yes",
                    "-o",
                    "ConnectTimeout=10",
                    "-o",
                    "StrictHostKeyChecking=no",
                    "-i",
                    key_path,
                    "-p",
                    str(match["ssh_port"]),
                    f"root@{match['ssh_host']}",
                    remote_cmd,
                ]
            )

    plan: dict[str, Any] = {
        "executed": execute,
        "instance_id": int(instance_id),
        "sync_commands": sync_commands,
        "destroy_command": ["vastai", "destroy", "instance", str(int(instance_id)), "--yes", "--raw"],
    }
    if not execute:
        return plan

    exec_fn = runner or subprocess.run
    for scmd in sync_commands:
        proc = exec_fn(scmd, capture_output=True, text=True, timeout=600, check=False)
        if proc.returncode != 0:
            raise VastCLIError(f"Pre-destroy HF bucket sync failed: {(proc.stderr or proc.stdout).strip()}")

    plan["result"] = run_vastai_json(["destroy", "instance", str(int(instance_id)), "--yes"], api_key=api_key, runner=runner)
    return plan
