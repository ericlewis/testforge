"""Secret redaction, founder verification constants, and chmod-600 env file helpers."""

from __future__ import annotations

import hashlib
import hmac
import os
import re
import secrets
from pathlib import Path

ERIC_LINEAR_USER_ID = "df5cc6e6-946d-462a-8c52-cc25cb56c1a0"

_SECRET_PATTERNS = (
    re.compile(r"\bhf_[A-Za-z0-9]{10,}\b"),
    re.compile(r"\bsk-[A-Za-z0-9_-]{16,}\b"),
    re.compile(r"\bghp_[A-Za-z0-9]{20,}\b"),
    re.compile(r"\bgithub_pat_[A-Za-z0-9_]{20,}\b"),
    re.compile(r"\blin_(?:api|oauth)_[A-Za-z0-9_-]{12,}\b"),
    re.compile(r"\bBearer\s+[A-Za-z0-9._~+/=-]{8,}\b", re.IGNORECASE),
    re.compile(
        r"((?:VAST_API_KEY|HF_TOKEN|HIVE_STATUS_TOKEN|HUB_BRIDGE_TOKEN|APPROVAL_SIGNING_SECRET|LINEAR_ADMIN_API_KEY|LINEAR_API_KEY|CLOUDFLARE_API_TOKEN|CLIENT_SECRET|WEBHOOK_SECRET)\s*=\s*)\S+",
        re.IGNORECASE,
    ),
)


def _approval_canonical_payload(
    *,
    approval_id: str,
    issue_id: str,
    action_type: str,
    max_budget_usd: float,
    target_scope: str,
    nonce: str,
) -> bytes:
    payload = "|".join(
        [
            str(approval_id).strip(),
            str(issue_id).strip(),
            str(action_type).strip(),
            f"{float(max_budget_usd):.4f}",
            str(target_scope).strip(),
            str(nonce).strip(),
        ]
    )
    return payload.encode("utf-8")


def sign_approval_token(
    secret: str,
    *,
    approval_id: str,
    issue_id: str,
    action_type: str,
    max_budget_usd: float,
    target_scope: str,
    nonce: str,
) -> str:
    """Create a hex HMAC-SHA256 signature binding an interactive founder approval to its scope."""
    key = str(secret or "").encode("utf-8")
    if not key:
        raise ValueError("APPROVAL_SIGNING_SECRET must be non-empty to mint approval signatures")
    if not str(nonce or "").strip():
        raise ValueError("nonce must be non-empty")
    msg = _approval_canonical_payload(
        approval_id=approval_id,
        issue_id=issue_id,
        action_type=action_type,
        max_budget_usd=max_budget_usd,
        target_scope=target_scope,
        nonce=nonce,
    )
    return hmac.new(key, msg, hashlib.sha256).hexdigest()


def verify_approval_token(
    secret: str,
    token: str,
    *,
    approval_id: str,
    issue_id: str,
    action_type: str,
    max_budget_usd: float,
    target_scope: str,
    nonce: str,
) -> bool:
    """Constant-time verification of a founder-minted approval HMAC signature."""
    if not secret or not token or not nonce:
        return False
    expected = sign_approval_token(
        secret,
        approval_id=approval_id,
        issue_id=issue_id,
        action_type=action_type,
        max_budget_usd=max_budget_usd,
        target_scope=target_scope,
        nonce=nonce,
    )
    return hmac.compare_digest(expected, str(token).strip())


def generate_nonce() -> str:
    return secrets.token_hex(16)


def scrub_secrets(text: str) -> str:
    """Redact credentials, bearer headers, and API keys before logging or posting to Linear."""
    out = str(text or "")
    for pat in _SECRET_PATTERNS:
        if pat.groups >= 1:
            out = pat.sub(r"\1[REDACTED]", out)
        else:
            out = pat.sub("[REDACTED]", out)
    return out


def parse_env_file(path: Path) -> dict[str, str]:
    """Read key=value entries from a dotenv-style secrets file without printing values."""
    if not path.is_file():
        return {}
    env: dict[str, str] = {}
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[7:].strip()
        if "=" not in line:
            continue
        k, v = line.split("=", 1)
        key = k.strip()
        val = v.strip()
        if len(val) >= 2 and val[0] == val[-1] and val[0] in ("'", '"'):
            val = val[1:-1]
        if key:
            env[key] = val
    return env


def upsert_env_vars(path: Path, updates: dict[str, str]) -> None:
    """Atomically upsert secrets into `path` with mode `0600` (dir `0700`)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    os.chmod(path.parent, 0o700)
    lines = path.read_text(encoding="utf-8").splitlines() if path.is_file() else []
    remaining = dict(updates)
    new_lines: list[str] = []
    for raw_line in lines:
        stripped = raw_line.strip()
        check = stripped[7:].strip() if stripped.startswith("export ") else stripped
        if check and not check.startswith("#") and "=" in check:
            key = check.split("=", 1)[0].strip()
            if key in remaining:
                new_lines.append(f"{key}={remaining.pop(key)}")
                continue
        new_lines.append(raw_line)
    for key, val in remaining.items():
        new_lines.append(f"{key}={val}")

    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    fd = os.open(str(tmp), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    try:
        os.write(fd, ("\n".join(new_lines) + "\n").encode("utf-8"))
    finally:
        os.close(fd)
    os.chmod(tmp, 0o600)
    os.replace(tmp, path)
    os.chmod(path, 0o600)


PRIVILEGED_ENV_KEYS = frozenset(
    {
        "VAST_API_KEY",
        "HF_TOKEN",
        "HUGGING_FACE_HUB_TOKEN",
        "HIVE_STATUS_TOKEN",
        "HUB_BRIDGE_TOKEN",
        "APPROVAL_SIGNING_SECRET",
        "LINEAR_ADMIN_API_KEY",
        "LINEAR_API_KEY",
        "CLOUDFLARE_API_TOKEN",
        "TYPESAFE_API_KEY",
        "SSH_AUTH_SOCK",
        "SSH_AGENT_PID",
        "TESTFORGE_SECRETS_ENV",
        "AWS_ACCESS_KEY_ID",
        "AWS_SECRET_ACCESS_KEY",
        "AWS_SESSION_TOKEN",
        "GOOGLE_APPLICATION_CREDENTIALS",
        "GH_TOKEN",
        "GITHUB_TOKEN",
    }
)

PRIVILEGED_ENV_PREFIXES = ("CF_", "AWS_", "VAST_", "HF_", "LINEAR_", "GCP_", "SSH_")
SAFE_CHILD_PASSTHROUGH_KEYS = ("PATH", "LANG", "LC_ALL", "TERM", "USER", "LOGNAME", "TMPDIR", "PYTHONUNBUFFERED", "OPENAI_API_KEY")


def validate_approval_mint_source(source: str) -> str:
    """Allow ONLY `founder_cli` to mint single-use approvals (never Linear callbacks or comment text)."""
    cleaned = str(source or "").strip()
    if cleaned != "founder_cli":
        raise ValueError(
            f"Approvals may ONLY be minted via explicit local `founder_cli` channel, got {cleaned!r}"
        )
    return cleaned


def sign_session_fence_token(
    secret: str,
    *,
    session_id: str,
    app_slug: str,
    fence_epoch: int,
    expires_at_epoch_s: int,
) -> str:
    """Mint a short-lived HMAC token binding an `agy` child turn to `(session_id, app_slug, fence_epoch)`."""
    key = str(secret or "").encode("utf-8")
    if not key:
        raise ValueError("Gateway signing secret must be non-empty")
    body = f"v1|{session_id}|{app_slug}|{int(fence_epoch)}|{int(expires_at_epoch_s)}"
    sig = hmac.new(key, body.encode("utf-8"), hashlib.sha256).hexdigest()
    return f"{body}|{sig}"


def verify_session_fence_token(
    secret: str,
    token: str,
    *,
    now_epoch_s: int | None = None,
) -> dict[str, Any]:
    """Verify a short-lived child session fence token against HMAC + expiry."""
    import time

    parts = str(token or "").strip().split("|")
    if len(parts) != 6 or parts[0] != "v1":
        raise ValueError("Malformed session fence token")
    _, session_id, app_slug, epoch_s, exp_s, provided_sig = parts
    try:
        fence_epoch = int(epoch_s)
        expires_at = int(exp_s)
    except ValueError as exc:
        raise ValueError("Invalid numeric fields in session fence token") from exc
    cur_s = int(now_epoch_s if now_epoch_s is not None else time.time())
    if expires_at < cur_s:
        raise ValueError("Session fence token expired")
    expected = sign_session_fence_token(
        secret,
        session_id=session_id,
        app_slug=app_slug,
        fence_epoch=fence_epoch,
        expires_at_epoch_s=expires_at,
    ).rsplit("|", 1)[1]
    if not hmac.compare_digest(expected, provided_sig):
        raise ValueError("Session fence token HMAC mismatch")
    return {
        "session_id": session_id,
        "app_slug": app_slug,
        "fence_epoch": fence_epoch,
        "expires_at_epoch_s": expires_at,
    }


def build_isolated_child_env(
    parent_env: dict[str, str],
    *,
    isolated_home: Path,
    gateway_url: str,
    session_fence_token: str,
) -> dict[str, str]:
    """Build a credential-stripped environment for `--dangerously-skip-permissions` `agy` child processes.

    Strips SSH sockets, host secret paths (`HOME`, `XDG_CONFIG_HOME`, `HF_HOME`, `VAST_CONFIG_DIR`),
    and all Vast/HF/CF/Linear/SSH tokens so privileged side effects can ONLY pass through
    `LINEAR_ACTION_GATEWAY_URL` + `LINEAR_SESSION_FENCE_TOKEN`.
    """
    isolated_home.mkdir(parents=True, exist_ok=True)
    os.chmod(isolated_home, 0o700)
    cfg_dir = isolated_home / ".config"
    cache_dir = isolated_home / ".cache"
    tmp_dir = isolated_home / "tmp"
    cfg_dir.mkdir(parents=True, exist_ok=True)
    cache_dir.mkdir(parents=True, exist_ok=True)
    tmp_dir.mkdir(parents=True, exist_ok=True)

    env: dict[str, str] = {}
    for key in SAFE_CHILD_PASSTHROUGH_KEYS:
        val = parent_env.get(key)
        if val:
            env[key] = val

    # Defense-in-depth scrub if any key slipped in
    for key in list(env.keys()):
        if key in PRIVILEGED_ENV_KEYS or key.startswith(PRIVILEGED_ENV_PREFIXES):
            env.pop(key, None)

    env["HOME"] = str(isolated_home)
    env["TMPDIR"] = str(tmp_dir)
    env["TMP"] = str(tmp_dir)
    env["TEMP"] = str(tmp_dir)
    env["XDG_CONFIG_HOME"] = str(cfg_dir)
    env["XDG_CACHE_HOME"] = str(cache_dir)
    env["HF_HOME"] = str(cache_dir / "huggingface")
    env["HF_TOKEN_PATH"] = str(isolated_home / "disabled_hf_token")
    env["VAST_CONFIG_DIR"] = str(cfg_dir / "vastai")
    env["CLOUDFLARE_HOME"] = str(cfg_dir / "cloudflare")
    env["GIT_SSH_COMMAND"] = "/bin/false"
    env["SSH_AUTH_SOCK"] = ""
    env["TESTFORGE_SECRETS_ENV"] = str(isolated_home / "disabled_secrets.env")
    env["LINEAR_ACTION_GATEWAY_URL"] = gateway_url
    env["LINEAR_SESSION_FENCE_TOKEN"] = session_fence_token
    return env
