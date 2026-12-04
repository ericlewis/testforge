#!/usr/bin/env python3
"""Offline dry-canary worker identity & transport policy generator + evaluator.

Models the smallest enforceable dry canary (ZERO live Tailscale ACL, SSH config,
key, or Rex server mutations):
- Scoped worker principal (`tag:rex-worker` / `rex-worker`), isolated from human
  `ericlewis777@gmail.com` access.
- Tailscale ACL default-deny canary granting `tag:rex-worker` access ONLY to
  `tag:rex-spark-allowed` (`banana`), while tagging `bolt*` and `breeze*` as
  `tag:reserved-hands-off`.
- Strict OpenSSH worker config (`IdentitiesOnly yes`, dedicated worker
  `IdentityFile`, explicit deny stanzas for reserved targets, explicit `banana`
  allow stanza, and wildcard `Host *` fail-closed `ProxyCommand false` /
  `HostName 0.0.0.0`).
"""

from __future__ import annotations

import argparse
import fnmatch
import json
import re
import sys
from collections.abc import Mapping, Sequence
from typing import Any

WORKER_TAG = "tag:rex-worker"
WORKER_SSH_PRINCIPAL = "rex-worker"
HUMAN_PRINCIPAL = "ericlewis777@gmail.com"
ALLOWED_HOST_TAG = "tag:rex-spark-allowed"
RESERVED_HOST_TAG = "tag:reserved-hands-off"

DEFAULT_WORKER_IDENTITY_FILE = "~/.ssh/rex_worker_canary_ed25519"
DEFAULT_WORKER_KNOWN_HOSTS_FILE = "~/.ssh/rex_worker_known_hosts"
DEFAULT_SSH_PORT = 22

CANARY_ALLOWED_HOSTS: tuple[str, ...] = (
    "banana",
    "banana.tail6b82b4.ts.net",
)

RESERVED_HANDS_OFF_TARGETS: tuple[str, ...] = (
    "bolt",
    "bolt-1",
    "codex-bolt",
    "breeze",
    "codex-breeze",
    "breeze-1.tail6b82b4.ts.net",
)

_RESERVED_PATTERN = re.compile(r"(?:^|[^a-z0-9])(?:bolt|breeze)(?:$|[^a-z0-9])|bolt|breeze")


def _split_host_and_port(host: str) -> tuple[str, int | None, bool]:
    """Extract normalized target host and optional port without leaking userinfo."""
    text = host.strip().lower()
    if "://" in text:
        text = text.split("://", 1)[1]
    if "@" in text:
        text = text.rsplit("@", 1)[1]
    text = text.split("?", 1)[0].split("#", 1)[0].split("/", 1)[0].strip()
    if not text:
        return "", None, False

    port_str: str | None = None
    if text.startswith("["):
        if "]:" in text:
            host_part, port_str = text[1:].split("]:", 1)
        elif text.endswith("]"):
            host_part = text[1:-1]
        else:
            return "", None, False
    elif text.count(":") == 1:
        host_part, port_str = text.split(":", 1)
    else:
        host_part = text

    host_part = host_part.strip()
    if not host_part:
        return "", None, False

    if port_str is not None:
        if not port_str.isdigit():
            return host_part, None, False
        port_num = int(port_str)
        if not (1 <= port_num <= 65535):
            return host_part, None, False
        return host_part, port_num, True

    return host_part, None, True


def _normalize_target_host(host: str) -> str:
    """Strip scheme, userinfo, port, path, query, and lowercase without leaking secrets."""
    norm_host, _, _ = _split_host_and_port(host)
    return norm_host


def _is_reserved_target(norm_host: str) -> bool:
    return bool(_RESERVED_PATTERN.search(norm_host))


def build_tailscale_acl_canary() -> dict[str, Any]:
    """Return default-deny Tailscale ACL dry-canary policy for `tag:rex-worker`."""
    return {
        "canary_mode": "dry_run_only",
        "default_policy": "deny",
        "tagOwners": {
            WORKER_TAG: ["autogroup:admin"],
            ALLOWED_HOST_TAG: ["autogroup:admin"],
            RESERVED_HOST_TAG: ["autogroup:admin"],
        },
        "acls": [
            {
                "action": "accept",
                "comment": "Human operator access stays separate and untouched.",
                "src": [HUMAN_PRINCIPAL],
                "dst": ["*:*"],
            },
            {
                "action": "accept",
                "comment": "Dry canary: scoped Rex worker reaches ONLY tag:rex-spark-allowed (banana).",
                "src": [WORKER_TAG],
                "dst": [f"{ALLOWED_HOST_TAG}:22", f"{ALLOWED_HOST_TAG}:443"],
            },
        ],
        "ssh": [
            {
                "action": "accept",
                "comment": "Human SSH access remains isolated from worker canary.",
                "src": [HUMAN_PRINCIPAL],
                "dst": ["autogroup:self", ALLOWED_HOST_TAG],
                "users": ["autogroup:nonroot"],
            },
            {
                "action": "accept",
                "comment": "Scoped worker SSH principal restricted to banana canary host.",
                "src": [WORKER_TAG],
                "dst": [ALLOWED_HOST_TAG],
                "users": [WORKER_SSH_PRINCIPAL],
            },
        ],
    }


def render_worker_ssh_config(
    *,
    identity_file: str = DEFAULT_WORKER_IDENTITY_FILE,
    user_known_hosts_file: str = DEFAULT_WORKER_KNOWN_HOSTS_FILE,
    worker_user: str = WORKER_SSH_PRINCIPAL,
) -> str:
    """Render fail-closed worker ssh_config independent of scripts/rex_fleet.py."""
    lines = [
        "# Offline dry-canary worker ssh_config (scoped rex-worker identity, fail-closed).",
        "# First matching option wins in OpenSSH; explicit reserved denies precede banana.",
        "",
        "Host bolt bolt-* bolt.* codex-bolt codex-bolt-* breeze breeze-* breeze.* codex-breeze codex-breeze-*",
        "    HostName 0.0.0.0",
        "    ProxyCommand false",
        f"    User {worker_user}",
        "    IdentitiesOnly yes",
        f"    IdentityFile {identity_file}",
        "    BatchMode yes",
        "",
        "Host banana banana.tail6b82b4.ts.net",
        "    HostName banana.tail6b82b4.ts.net",
        "    ProxyCommand none",
        f"    User {worker_user}",
        "    IdentitiesOnly yes",
        f"    IdentityFile {identity_file}",
        f"    UserKnownHostsFile {user_known_hosts_file}",
        "    StrictHostKeyChecking yes",
        "    BatchMode yes",
        "    ConnectTimeout 10",
        "",
        "Host *",
        "    HostName 0.0.0.0",
        "    ProxyCommand false",
        f"    User {worker_user}",
        "    IdentitiesOnly yes",
        f"    IdentityFile {identity_file}",
        "    BatchMode yes",
        "    UserKnownHostsFile /dev/null",
        "    StrictHostKeyChecking yes",
        "",
    ]
    return "\n".join(lines)


def build_canary_policy(
    *,
    identity_file: str = DEFAULT_WORKER_IDENTITY_FILE,
    user_known_hosts_file: str = DEFAULT_WORKER_KNOWN_HOSTS_FILE,
) -> dict[str, Any]:
    """Build combined dry-canary policy bundle (Tailscale ACL + ssh_config + node tags)."""
    return {
        "canary_version": 1,
        "live_mutations": False,
        "worker_principal": WORKER_TAG,
        "worker_ssh_user": WORKER_SSH_PRINCIPAL,
        "human_principal": HUMAN_PRINCIPAL,
        "canary_inventory": {
            host: ALLOWED_HOST_TAG for host in CANARY_ALLOWED_HOSTS
        }
        | {host: RESERVED_HOST_TAG for host in RESERVED_HANDS_OFF_TARGETS},
        "tailscale_acl": build_tailscale_acl_canary(),
        "worker_ssh_config": render_worker_ssh_config(
            identity_file=identity_file,
            user_known_hosts_file=user_known_hosts_file,
        ),
    }


def _port_matches_spec(port: int, port_spec: str) -> bool:
    """Match an integer TCP port against Tailscale ACL destination port specs."""
    spec = port_spec.strip()
    if spec == "*":
        return True
    for part in spec.split(","):
        token = part.strip()
        if not token:
            continue
        if "-" in token:
            bounds = token.split("-", 1)
            if bounds[0].isdigit() and bounds[1].isdigit():
                low, high = int(bounds[0]), int(bounds[1])
                if low <= port <= high:
                    return True
        elif token.isdigit() and int(token) == port:
            return True
    return False


def _acl_rule_matches_target_port(acl_rule: Mapping[str, Any], host_tag: str, port: int) -> bool:
    """Return True iff the Tailscale ACL rule allows `(host_tag, port)`."""
    norm_tag = host_tag.strip().lower()
    for dst in acl_rule.get("dst", ()):
        if not isinstance(dst, str) or ":" not in dst:
            continue
        target, port_spec = dst.rsplit(":", 1)
        norm_target = target.strip().lower()
        if norm_target not in ("*", norm_tag):
            continue
        if _port_matches_spec(port, port_spec):
            return True
    return False


def _matches_ssh_host_patterns(norm_host: str, patterns: Sequence[str]) -> bool:
    """OpenSSH Host pattern semantics: >=1 positive match AND 0 negated `!pattern` vetoes."""
    matched_positive = False
    for pat in patterns:
        raw = pat.strip().lower()
        if not raw:
            continue
        if raw.startswith("!"):
            neg_pat = raw[1:]
            if neg_pat and fnmatch.fnmatchcase(norm_host, neg_pat):
                return False
        elif fnmatch.fnmatchcase(norm_host, raw):
            matched_positive = True
    return matched_positive


def evaluate_ssh_config(host: str, ssh_config_text: str) -> dict[str, Any]:
    """Pure-Python first-match-wins evaluator matching OpenSSH ssh_config Host patterns."""
    norm = _normalize_target_host(host)
    if not norm:
        return {"decision": "DENY", "reason": "empty_host", "options": {}}

    options: dict[str, str] = {}
    in_matching_block = False
    for raw_line in ssh_config_text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split(None, 1)
        if len(parts) != 2:
            continue
        key, val = parts[0].lower(), parts[1].strip()
        if key == "host":
            patterns = val.split()
            in_matching_block = _matches_ssh_host_patterns(norm, patterns)
        elif in_matching_block and key not in options:
            options[key] = val

    hostname = options.get("hostname", "")
    proxy_cmd = options.get("proxycommand", "").lower()
    if not options or hostname == "0.0.0.0" or proxy_cmd == "false":
        return {
            "decision": "DENY",
            "reason": "ssh_config_fail_closed_deny",
            "host": norm,
            "options": options,
        }
    return {
        "decision": "ALLOW",
        "reason": "ssh_config_explicit_banana_allow",
        "host": norm,
        "options": options,
    }


def evaluate_worker_access(
    principal: str,
    host: str,
    policy: Mapping[str, Any] | None = None,
    *,
    port: int | None = None,
) -> dict[str, Any]:
    """Evaluate `(principal, host[, port])` against Tailscale ACL + transport ssh_config canary policy."""
    pol = build_canary_policy() if policy is None else policy
    norm_principal = principal.strip().lower()
    norm_host, host_port, host_port_valid = _split_host_and_port(host)
    if not norm_principal or not norm_host:
        return {"decision": "DENY", "reason": "empty_principal_or_host"}

    if not host_port_valid:
        return {
            "decision": "DENY",
            "reason": "invalid_target_port",
            "principal": norm_principal,
            "host": norm_host,
        }

    if port is not None:
        if isinstance(port, bool) or not isinstance(port, int) or not (1 <= port <= 65535):
            return {
                "decision": "DENY",
                "reason": "invalid_target_port",
                "principal": norm_principal,
                "host": norm_host,
            }
        if host_port is not None and port != host_port:
            return {
                "decision": "DENY",
                "reason": "conflicting_target_port",
                "principal": norm_principal,
                "host": norm_host,
            }

    if norm_principal == HUMAN_PRINCIPAL.lower():
        acls = pol.get("tailscale_acl", {}).get("acls", ())
        for rule in acls:
            if rule.get("action") == "accept" and HUMAN_PRINCIPAL.lower() in [
                s.lower() for s in rule.get("src", ())
            ]:
                return {
                    "decision": "ALLOW",
                    "reason": "human_principal_isolated_untouched",
                    "principal": HUMAN_PRINCIPAL,
                    "host": norm_host,
                }
        return {"decision": "DENY", "reason": "human_acl_missing", "host": norm_host}

    if norm_principal not in (WORKER_TAG, WORKER_SSH_PRINCIPAL):
        return {
            "decision": "DENY",
            "reason": "default_deny_unknown_principal",
            "principal": norm_principal,
            "host": norm_host,
        }

    inventory: Mapping[str, str] = pol.get("canary_inventory", {})
    host_tag = inventory.get(norm_host)
    if host_tag == RESERVED_HOST_TAG or _is_reserved_target(norm_host):
        return {
            "decision": "DENY",
            "reason": "explicit_reserved_hands_off_deny",
            "principal": WORKER_TAG,
            "host": norm_host,
        }

    if not host_tag:
        return {
            "decision": "DENY",
            "reason": "default_deny_unlisted_host",
            "principal": WORKER_TAG,
            "host": norm_host,
        }

    ssh_res = evaluate_ssh_config(norm_host, str(pol.get("worker_ssh_config", "")))
    if ssh_res["decision"] != "ALLOW":
        return {
            "decision": "DENY",
            "reason": f"transport_layer_{ssh_res['reason']}",
            "principal": WORKER_TAG,
            "host": norm_host,
        }

    effective_port = port if port is not None else host_port
    if effective_port is None:
        cfg_port_raw = ssh_res["options"].get("port")
        if cfg_port_raw is not None:
            if not cfg_port_raw.isdigit() or not (1 <= int(cfg_port_raw) <= 65535):
                return {
                    "decision": "DENY",
                    "reason": "invalid_ssh_config_port",
                    "principal": WORKER_TAG,
                    "host": norm_host,
                }
            effective_port = int(cfg_port_raw)
        else:
            effective_port = DEFAULT_SSH_PORT

    acl_allowed = any(
        rule.get("action") == "accept"
        and WORKER_TAG in rule.get("src", ())
        and _acl_rule_matches_target_port(rule, host_tag, effective_port)
        for rule in pol.get("tailscale_acl", {}).get("acls", ())
    )

    ssh_allowed = any(
        rule.get("action") == "accept"
        and WORKER_TAG in rule.get("src", ())
        and host_tag in rule.get("dst", ())
        and WORKER_SSH_PRINCIPAL in rule.get("users", ())
        for rule in pol.get("tailscale_acl", {}).get("ssh", ())
    )

    if not (acl_allowed and ssh_allowed):
        return {
            "decision": "DENY",
            "reason": "default_deny_acl_rejects_tag_or_port",
            "principal": WORKER_TAG,
            "host": norm_host,
            "port": effective_port,
        }

    return {
        "decision": "ALLOW",
        "reason": "scoped_worker_canary_allow",
        "principal": WORKER_TAG,
        "host": norm_host,
        "port": effective_port,
        "host_tag": host_tag,
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Offline dry-canary worker identity & transport policy generator/evaluator."
    )
    sub = parser.add_subparsers(dest="subcommand", required=True)

    p_dump = sub.add_parser("dump", help="Emit Tailscale ACL JSON, ssh_config, or full canary JSON.")
    p_dump.add_argument(
        "--format",
        dest="fmt",
        choices=("json", "acl", "ssh-config"),
        default="json",
        help="Output representation (default: json).",
    )

    p_eval = sub.add_parser("evaluate", help="Evaluate (principal, host) against dry-canary policy.")
    p_eval.add_argument("--principal", default=WORKER_TAG, help=f"Principal (default: {WORKER_TAG}).")
    p_eval.add_argument("--host", required=True, help="Target host to evaluate.")
    p_eval.add_argument("--port", type=int, default=None, help="Optional explicit TCP port (default: SSH config Port or 22).")

    args = parser.parse_args(list(argv) if argv is not None else None)
    policy = build_canary_policy()

    if args.subcommand == "dump":
        if args.fmt == "ssh-config":
            print(policy["worker_ssh_config"], end="")
        elif args.fmt == "acl":
            print(json.dumps(policy["tailscale_acl"], indent=2))
        else:
            print(json.dumps(policy, indent=2))
        return 0

    result = evaluate_worker_access(args.principal, args.host, policy, port=args.port)
    print(json.dumps(result, indent=2))
    return 0 if result["decision"] == "ALLOW" else 2


if __name__ == "__main__":
    raise SystemExit(main())
