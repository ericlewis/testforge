#!/usr/bin/env python3
"""Guarded Superlogical Rex fleet CLI wrapper (`status`, `hosts`, `run`, `capture`, `wait`)."""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

ALLOWED_REMOTE_HOSTS: tuple[str, ...] = (
    "banana",
    "bliss",
    "blossom",
    "bubbles",
    "bunny",
    "buttercup",
)

LOCAL_HUB_ALIASES: frozenset[str] = frozenset(
    {
        "hub",
        "local",
        "localhost",
        "testforge-hub",
        "testforge-hub-rex",
    }
)

FORBIDDEN_HOST_TOKENS: tuple[str, ...] = ("bolt", "breeze")

_ENV_KEY_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_SECRET_ENV_KEY_RE = re.compile(
    r"(TOKEN|KEY|SECRET|PASS|AUTH|CREDENTIAL)",
    re.IGNORECASE,
)


def _strip_host_decorators(host: str) -> str:
    """Lowercase and strip URI scheme, credentials, port, tailnet suffix, and codex- prefix."""
    text = host.strip().lower()
    if "://" in text:
        text = text.split("://", 1)[1]
    if "@" in text:
        text = text.rsplit("@", 1)[1]
    text = text.split("/", 1)[0]
    text = text.split(":", 1)[0]
    if text.endswith(".tail6b82b4.ts.net"):
        text = text[: -len(".tail6b82b4.ts.net")]
    if text.startswith("codex-"):
        text = text[len("codex-") :]
    return text.strip()


def _sanitize_host_for_error(host: str) -> str:
    """Return a safe hostname token for diagnostics without echoing URI schemes or userinfo."""
    text = host.strip()
    if "://" in text:
        text = text.split("://", 1)[1]
    if "@" in text:
        text = text.rsplit("@", 1)[1]
    text = text.split("?", 1)[0].split("#", 1)[0].split("/", 1)[0]
    text = text.split(":", 1)[0]
    return text or "<empty>"


_URI_QUOTED_SINGLE_CREDS_RE = re.compile(r"('[^'\r\n]*?)[A-Za-z][A-Za-z0-9+.-]*://[^\r\n/']+?@")
_URI_QUOTED_DOUBLE_CREDS_RE = re.compile(r'("[^"\r\n]*?)[A-Za-z][A-Za-z0-9+.-]*://[^\r\n/"]+?@')
_URI_CREDENTIALS_RE = re.compile(r"[A-Za-z][A-Za-z0-9+.-]*://[^\s/@'\"]+@")
_RAW_USERINFO_RE = re.compile(r"(?<![A-Za-z0-9._-])[^\s:@/'\"]+:[^\s@/'\"]+@")

_SECRET_KEY_PART = r"[A-Za-z0-9_]*(?:TOKEN|KEY|SECRET|PASS|AUTH|CREDENTIAL)[A-Za-z0-9_]*"
_ENV_OUTER_SINGLE_SECRET_RE = re.compile(
    rf"('[^'\r\n]*?(?<![A-Za-z0-9_]){_SECRET_KEY_PART})=[^\r\n']*'",
    re.IGNORECASE,
)
_ENV_OUTER_DOUBLE_SECRET_RE = re.compile(
    rf'("[^"\r\n]*?(?<![A-Za-z0-9_]){_SECRET_KEY_PART})=[^\r\n"]*"',
    re.IGNORECASE,
)
_ENV_QUOTED_VAL_SECRET_RE = re.compile(
    rf'({_SECRET_KEY_PART})=(?:"[^"\r\n]*"|\'[^\'\r\n]*\')',
    re.IGNORECASE,
)
_ENV_UNQUOTED_SECRET_RE = re.compile(
    rf"({_SECRET_KEY_PART})=[^\r\n'\"]*?(?=(?:\s+--?[A-Za-z0-9_-]+|\s+\(choose from|\s*;\s*expected|\s*$))",
    re.IGNORECASE,
)
_ARG_SECRET_ASSIGN_RE = re.compile(
    rf"(?<![A-Za-z0-9_])({_SECRET_KEY_PART})=.*",
    re.IGNORECASE | re.DOTALL,
)


def _scrub_single_cli_arg(arg: str) -> str | None:
    """Redact URI credentials or secret-like `KEY=VALUE` assignments across a whole raw CLI arg."""
    scrubbed = arg
    changed = False
    if "://" in scrubbed and "@" in scrubbed:
        next_val = re.sub(r"[A-Za-z][A-Za-z0-9+.-]*://[^/\r\n@]+@", "<redacted>@", scrubbed)
        if next_val != scrubbed:
            scrubbed = next_val
            changed = True
    if not changed and "@" in scrubbed and ":" in scrubbed.split("@", 1)[0]:
        prefix, _, rest = scrubbed.partition("@")
        if "=" in prefix and "://" not in prefix:
            opt_lhs, eq, _ = prefix.partition("=")
            scrubbed = f"{opt_lhs}{eq}<redacted>@{rest}"
        else:
            scrubbed = f"<redacted>@{rest}"
        changed = True
    next_val = _ARG_SECRET_ASSIGN_RE.sub(r"\1=<redacted>", scrubbed)
    if next_val != scrubbed:
        scrubbed = next_val
        changed = True
    return scrubbed if changed else None


def _scrub_diagnostic_secrets(message: str) -> str:
    """Scrub URI credentials and whole-value secret assignments (incl. spaces/quotes)."""
    scrubbed = _URI_QUOTED_SINGLE_CREDS_RE.sub(r"\1<redacted>@", message)
    scrubbed = _URI_QUOTED_DOUBLE_CREDS_RE.sub(r'\1<redacted>@', scrubbed)
    scrubbed = _URI_CREDENTIALS_RE.sub("<redacted>@", scrubbed)
    scrubbed = _RAW_USERINFO_RE.sub("<redacted>@", scrubbed)
    scrubbed = _ENV_OUTER_SINGLE_SECRET_RE.sub(r"\1=<redacted>'", scrubbed)
    scrubbed = _ENV_OUTER_DOUBLE_SECRET_RE.sub(r'\1=<redacted>"', scrubbed)
    scrubbed = _ENV_QUOTED_VAL_SECRET_RE.sub(r"\1=<redacted>", scrubbed)
    return _ENV_UNQUOTED_SECRET_RE.sub(r"\1=<redacted>", scrubbed)


class _SafeArgumentParser(argparse.ArgumentParser):
    """ArgumentParser that scrubs URI credentials and multi-word/quoted secrets from CLI errors."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._raw_argv: list[str] = []

    def parse_known_args(self, args: Sequence[str] | None = None, namespace: Any = None) -> Any:
        self._raw_argv = [str(a) for a in (sys.argv[1:] if args is None else args)]
        return super().parse_known_args(args=args, namespace=namespace)

    def parse_known_intermixed_args(
        self, args: Sequence[str] | None = None, namespace: Any = None
    ) -> Any:
        self._raw_argv = [str(a) for a in (sys.argv[1:] if args is None else args)]
        return super().parse_known_intermixed_args(args=args, namespace=namespace)

    def error(self, message: str) -> None:  # pragma: no cover - exercised via CLI tests
        scrubbed = message
        for raw_tok in sorted(set(self._raw_argv), key=len, reverse=True):
            replacement = _scrub_single_cli_arg(raw_tok)
            if replacement is None:
                continue
            scrubbed = scrubbed.replace(raw_tok, replacement)
            repr_inner = repr(raw_tok)[1:-1]
            if repr_inner and repr_inner != raw_tok:
                scrubbed = scrubbed.replace(repr_inner, replacement)
        scrubbed = _scrub_diagnostic_secrets(scrubbed)
        self.print_usage(sys.stderr)
        args = {"prog": self.prog, "message": scrubbed}
        self.exit(2, "%(prog)s: error: %(message)s\n" % args)


def is_forbidden_host(host: str) -> bool:
    """Return True if host touches hands-off nodes (`bolt*`, `breeze*`)."""
    raw = host.strip().lower()
    norm = _strip_host_decorators(host)
    return any(tok in raw or tok in norm for tok in FORBIDDEN_HOST_TOKENS)


def resolve_local_hub_endpoint(environ: Mapping[str, str] | None = None) -> str:
    """Return pinned `unix://<runtime>/rex/server.sock` endpoint for local `hub`."""
    env_map = os.environ if environ is None else environ
    runtime_dir = env_map.get("XDG_RUNTIME_DIR", "").strip()
    if not runtime_dir:
        runtime_dir = f"/run/user/{os.getuid()}"
    socket_path = Path(runtime_dir) / "rex" / "server.sock"
    endpoint = f"unix://{socket_path}"
    if is_forbidden_host(endpoint):
        raise ValueError(
            f"Refusing forbidden runtime Rex endpoint directory: {_sanitize_host_for_error(runtime_dir)!r}"
        )
    return endpoint


def build_subprocess_env(environ: Mapping[str, str] | None = None) -> dict[str, str]:
    """Return child env with `REX_SERVER` scrubbed so inherited overrides cannot hijack targets."""
    env_map = os.environ if environ is None else environ
    return {k: v for k, v in env_map.items() if k != "REX_SERVER"}


def resolve_server_target(host: str) -> str | None:
    """Validate host against blocklist/allowlist; return `-S` label or None for local hub."""
    if not host or not host.strip():
        raise ValueError("Host cannot be empty")
    safe_host = _sanitize_host_for_error(host)
    if is_forbidden_host(host):
        raise ValueError(f"Refusing to touch forbidden hands-off host: {safe_host!r}")
    norm = _strip_host_decorators(host)
    if norm in LOCAL_HUB_ALIASES:
        return None
    if norm in ALLOWED_REMOTE_HOSTS:
        return norm
    allowed = ", ".join(("hub", *ALLOWED_REMOTE_HOSTS))
    raise ValueError(f"Unsupported Rex fleet host {safe_host!r}; expected one of: {allowed}")


def validate_env_spec(spec: str) -> str:
    """Validate `--env` NAME or NAME=VALUE, preserving VALUE whitespace verbatim."""
    if "=" in spec:
        key_raw, sep, val = spec.partition("=")
        key = key_raw.strip()
    else:
        key = spec.strip()
        sep = ""
        val = ""
    if not key or not _ENV_KEY_RE.match(key):
        raise ValueError(f"Invalid --env identifier: {key!r}")
    if _SECRET_ENV_KEY_RE.search(key):
        raise ValueError(
            f"Refusing secret-like --env variable {key!r} "
            "(Rex persists --env with the terminal block; source secrets inside the shell instead)"
        )
    return f"{key}{sep}{val}"


def _rex_prefix(host: str) -> list[str]:
    server = resolve_server_target(host)
    endpoint = resolve_local_hub_endpoint() if server is None else server
    return ["rex", "-S", endpoint]


def build_status_argvs(host: str = "hub") -> list[list[str]]:
    """Build `rex` argv lists for `status` (`server status`, `ls`, `hosts list`)."""
    prefix = _rex_prefix(host)
    return [
        [*prefix, "server", "status"],
        [*prefix, "ls"],
        ["rex", "hosts", "list"],
    ]


def build_hosts_argv(
    action: str = "list",
    *,
    targets: Sequence[str] = (),
    json_output: bool = False,
) -> list[str]:
    """Build `rex hosts` argv list (`list` or `check`); fail closed on empty `hosts check`."""
    if action not in ("list", "check"):
        raise ValueError(f"Unsupported hosts action: {action!r}")
    if targets and action != "check":
        raise ValueError("Host targets are only supported with `hosts check`")
    if action == "check" and not targets:
        raise ValueError(
            "`hosts check` requires explicit allowed host target(s) "
            "(refusing targetless probe of all Rex hosts)"
        )
    argv = ["rex", "hosts", action]
    if json_output:
        argv.append("--json")
    for target in targets:
        server = resolve_server_target(target)
        if server is None:
            raise ValueError("`hosts check` targets remote Spark labels, not local `hub`")
        argv.append(server)
    return argv


def build_run_argv(
    command: Sequence[str],
    *,
    host: str = "hub",
    session: str | None = None,
    label: str | None = None,
    cwd: str | None = None,
    wait: bool = False,
    keep_open: bool = False,
    focus: bool = False,
    env: Sequence[str] = (),
    json_output: bool = False,
) -> list[str]:
    """Build guarded `rex run` argv list (`--focus=false` default, blocklist + secret guard)."""
    cmd = list(command)
    if cmd and cmd[0] == "--":
        cmd = cmd[1:]
    if not cmd:
        raise ValueError("Missing command after '--' for `rex run`")

    validated_envs = [validate_env_spec(item) for item in env]
    argv = [*_rex_prefix(host), "run"]
    if session:
        argv.extend(["-s", session])
    if label:
        argv.extend(["--label", label])
    if cwd:
        argv.extend(["--cwd", cwd])
    if wait:
        argv.append("--wait")
    if keep_open:
        argv.append("--keep-open")
    argv.append("--focus" if focus else "--focus=false")
    if json_output:
        argv.append("--json")
    for env_spec in validated_envs:
        argv.extend(["--env", env_spec])
    argv.append("--")
    argv.extend(cmd)
    return argv


def build_capture_argv(
    *,
    block: str,
    host: str = "hub",
    session: str | None = None,
    window: str | None = None,
    fmt: str | None = None,
    trim: bool = False,
    unwrap: bool = False,
) -> list[str]:
    """Build guarded `rex capture` argv list."""
    if not block or not block.strip():
        raise ValueError("--block cannot be empty")
    argv = [*_rex_prefix(host), "capture", "--block", block.strip()]
    if session:
        argv.extend(["-s", session])
    if window:
        argv.extend(["-w", window])
    if fmt:
        if fmt not in ("text", "html", "vt"):
            raise ValueError(f"Unsupported capture format: {fmt!r}")
        argv.extend(["--format", fmt])
    if trim:
        argv.append("--trim")
    if unwrap:
        argv.append("--unwrap")
    return argv


def build_wait_argv(
    *,
    target: str,
    host: str = "hub",
    session: str | None = None,
    window: str | None = None,
    for_duration: str | None = None,
    json_output: bool = False,
) -> list[str]:
    """Build guarded `rex wait` argv list."""
    if not target or not target.strip():
        raise ValueError("--target cannot be empty")
    argv = [*_rex_prefix(host), "wait", target.strip()]
    if session:
        argv.extend(["-s", session])
    if window:
        argv.extend(["-w", window])
    if for_duration:
        argv.extend(["--for", for_duration])
    if json_output:
        argv.append("--json")
    return argv


def _configure_hosts_parser(p_hosts: argparse.ArgumentParser) -> None:
    p_hosts.add_argument("--check", action="store_true", help="Alias for `hosts check`.")
    p_hosts.add_argument("--json", action="store_true", help="Output hosts as JSON.")
    p_hosts.add_argument("--dry-run", action="store_true", help="Print exact rex argv list without running.")
    p_hosts.add_argument(
        "items",
        nargs="*",
        help="Sub-action (`list` or `check`) followed by explicit Spark target(s) for `check`.",
    )


def _build_hosts_parser() -> argparse.ArgumentParser:
    parser = _SafeArgumentParser(
        prog=f"{Path(sys.argv[0]).name} hosts",
        description="Run `rex hosts list` or `rex hosts check <host>...`.",
    )
    _configure_hosts_parser(parser)
    return parser


def _build_parser() -> argparse.ArgumentParser:
    parser = _SafeArgumentParser(
        description="Guarded Superlogical Rex fleet wrapper (hub + 6 non-reserved DGX Sparks)."
    )
    sub = parser.add_subparsers(dest="subcommand", required=True, parser_class=_SafeArgumentParser)

    p_status = sub.add_parser("status", help="Show `rex server status`, `rex ls`, and `rex hosts list`.")
    p_status.add_argument("--host", default="hub", help="Target host (default: hub).")
    p_status.add_argument("--dry-run", action="store_true", help="Print exact rex argv lists without running.")

    p_hosts = sub.add_parser("hosts", help="Run `rex hosts list` or `rex hosts check <host>...`.")
    _configure_hosts_parser(p_hosts)

    p_run = sub.add_parser("run", help="Launch a guarded command in a Rex pane.")
    p_run.add_argument("--host", default="hub", help="Target host (hub or Spark name).")
    p_run.add_argument("-s", "--session", default=None, help="Target Rex session label or ID.")
    p_run.add_argument("--label", default=None, help="Block label for the new Rex pane.")
    p_run.add_argument("-c", "--cwd", default=None, help="Working directory inside the Rex pane.")
    p_run.add_argument("--wait", action="store_true", help="Wait for child command exit status.")
    p_run.add_argument("--keep-open", action="store_true", help="Keep pane open after command exits.")
    p_run.add_argument(
        "--focus",
        action="store_true",
        help="Focus the new pane (default is --focus=false so background work never steals focus).",
    )
    p_run.add_argument(
        "--env",
        action="append",
        default=[],
        help="Non-secret NAME or NAME=VALUE to pass via `rex --env` (secrets rejected).",
    )
    p_run.add_argument("--json", action="store_true", help="Request JSON creation output from rex.")
    p_run.add_argument("--dry-run", action="store_true", help="Print exact rex argv list without running.")
    p_run.add_argument(
        "command",
        nargs=argparse.REMAINDER,
        help="Command to execute inside Rex (pass after `--`).",
    )

    p_cap = sub.add_parser("capture", help="Capture terminal output from a Rex block.")
    p_cap.add_argument("-b", "--block", required=True, help="Block ID or label.")
    p_cap.add_argument("--host", default="hub", help="Target host (default: hub).")
    p_cap.add_argument("-s", "--session", default=None, help="Target Rex session.")
    p_cap.add_argument("-w", "--window", default=None, help="Target Rex window.")
    p_cap.add_argument("--format", dest="fmt", choices=("text", "html", "vt"), default=None)
    p_cap.add_argument("--trim", action="store_true", help="Trim trailing blank lines.")
    p_cap.add_argument("--unwrap", action="store_true", help="Join soft-wrapped lines.")
    p_cap.add_argument("--dry-run", action="store_true", help="Print exact rex argv list without running.")

    p_wait = sub.add_parser("wait", help="Wait for a Rex block, window, or session to finish.")
    p_wait.add_argument("-t", "--target", required=True, help="Block, window, or session ID/label.")
    p_wait.add_argument("--host", default="hub", help="Target host (default: hub).")
    p_wait.add_argument("-s", "--session", default=None, help="Target Rex session.")
    p_wait.add_argument("-w", "--window", default=None, help="Target Rex window.")
    p_wait.add_argument("--for", dest="for_duration", default=None, help="Max duration (e.g. 10m).")
    p_wait.add_argument("--json", action="store_true", help="Output termination payload as JSON.")
    p_wait.add_argument("--dry-run", action="store_true", help="Print exact rex argv list without running.")

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    if raw_argv and raw_argv[0] == "hosts":
        hosts_parser = _build_hosts_parser()
        args = hosts_parser.parse_intermixed_args(raw_argv[1:])
        args.subcommand = "hosts"
    else:
        parser = _build_parser()
        args = parser.parse_args(raw_argv)

    try:
        if args.subcommand == "status":
            cmd_list = build_status_argvs(args.host)
            if args.dry_run:
                print(json.dumps(cmd_list))
                return 0
            child_env = build_subprocess_env()
            rc = 0
            for cmd in cmd_list:
                res = subprocess.run(cmd, env=child_env, check=False)
                if res.returncode != 0 and rc == 0:
                    rc = res.returncode
            return rc

        if args.subcommand == "hosts":
            items = list(args.items)
            if args.check:
                action = "check"
                targets = items[1:] if items and items[0] == "check" else items
            elif items and items[0] in ("list", "check"):
                action = items[0]
                targets = items[1:]
            elif items:
                redacted = _scrub_single_cli_arg(items[0])
                safe_item = redacted if redacted is not None else _sanitize_host_for_error(items[0])
                if is_forbidden_host(items[0]):
                    raise ValueError(
                        f"Refusing to touch forbidden hands-off target {safe_item!r}; "
                        "expected `list` or `check <host>...`"
                    )
                raise ValueError(
                    f"Unsupported `hosts` action {safe_item!r}; expected `list` or `check <host>...`"
                )
            else:
                action = "list"
                targets = []
            cmd = build_hosts_argv(action, targets=targets, json_output=args.json)
        elif args.subcommand == "run":
            cmd = build_run_argv(
                args.command,
                host=args.host,
                session=args.session,
                label=args.label,
                cwd=args.cwd,
                wait=args.wait,
                keep_open=args.keep_open,
                focus=args.focus,
                env=args.env,
                json_output=args.json,
            )
        elif args.subcommand == "capture":
            cmd = build_capture_argv(
                block=args.block,
                host=args.host,
                session=args.session,
                window=args.window,
                fmt=args.fmt,
                trim=args.trim,
                unwrap=args.unwrap,
            )
        elif args.subcommand == "wait":
            cmd = build_wait_argv(
                target=args.target,
                host=args.host,
                session=args.session,
                window=args.window,
                for_duration=args.for_duration,
                json_output=args.json,
            )
        else:  # pragma: no cover
            raise ValueError(f"Unknown subcommand: {args.subcommand}")
    except ValueError as exc:
        print(f"error: {_scrub_diagnostic_secrets(str(exc))}", file=sys.stderr)
        return 2

    if args.dry_run:
        print(json.dumps(cmd))
        return 0

    return subprocess.run(cmd, env=build_subprocess_env(), check=False).returncode


if __name__ == "__main__":
    raise SystemExit(main())
