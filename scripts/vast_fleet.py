#!/usr/bin/env python3
"""Guarded Vast.ai GPU fleet CLI (`status`, `search`, `launch`, `destroy`, `ssh-check`)."""

from __future__ import annotations

import argparse
import json
import shlex
import subprocess
import sys
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parent.parent
_SRC_DIR = _REPO_ROOT / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from testforge.box.live_telemetry import resolve_ssh_key_path  # noqa: E402
from testforge.box.vast_fleet import (  # noqa: E402
    DEFAULT_GIT_REPO,
    DEFAULT_HF_BUCKET,
    DEFAULT_IMAGE,
    DEFAULT_ONSTART_CMD,
    GuardrailConfig,
    destroy_instance,
    launch_instance,
    list_instances,
    resolve_docker_login,
    resolve_hf_token,
    search_offers,
)


def _cmd_status(args: argparse.Namespace) -> int:
    cfg = GuardrailConfig.from_env()
    instances = list_instances()
    active_dph = sum(
        float(i.get("dph_total") or 0.0)
        for i in instances
        if i.get("actual_status") in ("running", "loading", "created", "starting")
    )
    if args.json:
        print(
            json.dumps(
                {
                    "instances": instances,
                    "active_dph_total": round(active_dph, 4),
                    "guardrails": {
                        "max_dph": cfg.max_dph,
                        "max_clusters": cfg.max_clusters,
                        "max_fleet_dph": cfg.max_fleet_dph,
                    },
                },
                indent=2,
            )
        )
        return 0

    if not instances:
        print("No Vast.ai instances found.")
    else:
        print(f"{'ID':>10}  {'LABEL':<16}  {'STATUS':<9}  {'GPU':<18}  {'$/HR':>6}  SSH")
        for inst in instances:
            ssh_str = f"root@{inst['ssh_host']}:{inst['ssh_port']}" if inst.get("ssh_host") and inst.get("ssh_port") else "-"
            gpu_str = f"{inst['num_gpus']}x {inst['gpu_name']}" if inst.get("num_gpus") else inst.get("gpu_name", "-")
            print(
                f"{str(inst['id']):>10}  {inst['label'][:16]:<16}  {inst['actual_status']:<9}  "
                f"{gpu_str[:18]:<18}  ${inst['dph_total']:>5.2f}  {ssh_str}"
            )
    print(
        f"\nActive spend: ${active_dph:.2f}/hr  "
        f"(Guardrails: <= ${cfg.max_dph:.2f}/hr per cluster, <= {cfg.max_clusters} clusters, <= ${cfg.max_fleet_dph:.2f}/hr total)"
    )
    return 0


def _cmd_search(args: argparse.Namespace) -> int:
    cfg = GuardrailConfig(
        max_dph=args.max_dph,
        max_clusters=GuardrailConfig.from_env().max_clusters,
        max_fleet_dph=GuardrailConfig.from_env().max_fleet_dph,
        verified_only=not args.unverified,
        min_reliability=args.min_reliability,
        min_inet_down=args.min_inet,
        min_disk_gb=args.min_disk,
    )
    offers = search_offers(
        gpu_name=args.gpu,
        num_gpus=args.num_gpus,
        cfg=cfg,
        extra_query=args.extra,
        order=args.order,
        limit=args.limit,
    )
    if args.json:
        print(json.dumps(offers, indent=2))
        return 0
    if not offers:
        print("No matching Vast.ai offers found under current filters/guardrails.")
        return 0

    print(f"{'OFFER_ID':>10}  {'GPU':<18}  {'$/HR':>6}  {'REL':>5}  {'NET_MB':>7}  {'DISK_GB':>7}  {'LOC'}")
    for o in offers:
        gpu_str = f"{int(o.get('num_gpus') or 0)}x {o.get('gpu_name', '')}"
        rel = float(o.get("reliability") or o.get("reliability2") or 0.0)
        net = float(o.get("inet_down") or 0.0)
        disk = float(o.get("disk_space") or 0.0)
        loc = str(o.get("geolocation") or "")
        print(
            f"{str(o.get('id')):>10}  {gpu_str[:18]:<18}  ${float(o.get('dph_total') or 0.0):>5.2f}  "
            f"{rel:>5.3f}  {net:>7.0f}  {disk:>7.0f}  {loc}"
        )
    return 0


def _cmd_launch(args: argparse.Namespace) -> int:
    base_cfg = GuardrailConfig.from_env()
    cfg = GuardrailConfig(
        max_dph=args.max_dph if args.max_dph is not None else base_cfg.max_dph,
        max_clusters=args.max_clusters if args.max_clusters is not None else base_cfg.max_clusters,
        max_fleet_dph=args.max_fleet_dph if args.max_fleet_dph is not None else base_cfg.max_fleet_dph,
        verified_only=base_cfg.verified_only,
        min_reliability=base_cfg.min_reliability,
        min_inet_down=base_cfg.min_inet_down,
        min_disk_gb=args.disk,
    )
    selected_offer: dict[str, Any] | None = None
    offer_id = args.offer_id
    if args.auto_pick:
        offers = search_offers(gpu_name=args.gpu, num_gpus=args.num_gpus, cfg=cfg, limit=5)
        if not offers:
            print("No matching offers found for --auto-pick under current guardrails.", file=sys.stderr)
            return 2
        selected_offer = offers[0]
        offer_id = int(selected_offer["id"])
    elif offer_id is None:
        print("Specify --offer-id ID or --auto-pick.", file=sys.stderr)
        return 2

    hf_token = None if args.no_hf_token else resolve_hf_token()
    docker_login = None if args.no_docker_login else (args.docker_login or resolve_docker_login())
    res = launch_instance(
        offer_id,
        execute=args.execute,
        offer=selected_offer,
        cfg=cfg,
        image=args.image,
        disk_gb=args.disk,
        label=args.label,
        onstart_cmd=args.onstart_cmd,
        hf_bucket=args.hf_bucket,
        fast_cache_archives=args.fast_cache,
        git_repo=args.git_repo,
        git_ref=args.git_ref,
        hf_token=hf_token,
        docker_login=docker_login,
    )
    print(json.dumps(res, indent=2))
    if not args.execute:
        print("\nDry-run only. Re-run with --execute to provision this instance.")
    return 0


def _cmd_destroy(args: argparse.Namespace) -> int:
    res = destroy_instance(
        args.instance_id,
        execute=args.execute,
        sync_bucket=args.sync_bucket,
        remote_paths=args.remote_path or (),
        ssh_key=resolve_ssh_key_path(),
    )
    print(json.dumps(res, indent=2))
    if not args.execute:
        print("\nDry-run only. Re-run with --execute to sync (if set) and destroy this instance.")
    return 0


def _cmd_ssh_check(args: argparse.Namespace) -> int:
    instances = list_instances(running_only=True)
    if not instances:
        print("No running Vast.ai instances to probe.")
        return 0
    key_path = resolve_ssh_key_path()
    failures = 0
    for inst in instances:
        host, port = inst.get("ssh_host"), inst.get("ssh_port")
        if not host or port is None:
            print(f"[SKIP] id={inst['id']} label={inst['label']} (no ssh host/port)")
            continue
        cmd = [
            "ssh",
            "-o",
            "BatchMode=yes",
            "-o",
            f"ConnectTimeout={int(args.timeout)}",
            "-o",
            "StrictHostKeyChecking=no",
            "-o",
            "IdentitiesOnly=yes",
            "-i",
            key_path,
            "-p",
            str(port),
            f"root@{host}",
            "nvidia-smi --query-gpu=name,utilization.gpu --format=csv,noheader",
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=int(args.timeout) + 5, check=False)
        if proc.returncode == 0:
            gpus = [ln.strip() for ln in proc.stdout.splitlines() if ln.strip()]
            print(f"[OK]   id={inst['id']} root@{host}:{port} -> {len(gpus)} GPUs ({gpus[0] if gpus else 'ok'})")
        else:
            failures += 1
            err = (proc.stderr or proc.stdout or "").strip().splitlines()
            print(f"[FAIL] id={inst['id']} root@{host}:{port} -> {err[-1] if err else f'exit {proc.returncode}'}")
    return 1 if failures else 0


def build_parser() -> argparse.ArgumentParser:
    base = GuardrailConfig.from_env()
    p = argparse.ArgumentParser(description="TestForge guarded Vast.ai GPU fleet CLI")
    sub = p.add_subparsers(dest="command", required=True)

    sp_status = sub.add_parser("status", help="List Vast.ai instances and fleet spend")
    sp_status.add_argument("--json", action="store_true")
    sp_status.set_defaults(func=_cmd_status)

    sp_search = sub.add_parser("search", help="Search Vast.ai GPU offers under guardrails")
    sp_search.add_argument("--gpu", default="RTX_PRO_6000")
    sp_search.add_argument("--num-gpus", type=int, default=8)
    sp_search.add_argument("--max-dph", type=float, default=base.max_dph)
    sp_search.add_argument("--min-disk", type=int, default=base.min_disk_gb)
    sp_search.add_argument("--min-inet", type=float, default=base.min_inet_down)
    sp_search.add_argument("--min-reliability", type=float, default=base.min_reliability)
    sp_search.add_argument("--unverified", action="store_true")
    sp_search.add_argument("--extra", default="")
    sp_search.add_argument("--order", default="dph_total")
    sp_search.add_argument("--limit", type=int, default=10)
    sp_search.add_argument("--json", action="store_true")
    sp_search.set_defaults(func=_cmd_search)

    sp_launch = sub.add_parser("launch", help="Launch a Vast.ai GPU cluster (dry-run by default)")
    sp_launch.add_argument("--offer-id", type=int, default=None)
    sp_launch.add_argument("--auto-pick", action="store_true")
    sp_launch.add_argument("--gpu", default="RTX_PRO_6000")
    sp_launch.add_argument("--num-gpus", type=int, default=8)
    sp_launch.add_argument("--max-dph", type=float, default=None)
    sp_launch.add_argument("--max-clusters", type=int, default=None)
    sp_launch.add_argument("--max-fleet-dph", type=float, default=None)
    sp_launch.add_argument("--disk", type=int, default=base.min_disk_gb)
    sp_launch.add_argument("--label", default="")
    sp_launch.add_argument("--image", default=DEFAULT_IMAGE)
    sp_launch.add_argument("--onstart-cmd", default=DEFAULT_ONSTART_CMD)
    sp_launch.add_argument("--hf-bucket", default=DEFAULT_HF_BUCKET)
    sp_launch.add_argument("--fast-cache", default="")
    sp_launch.add_argument("--git-repo", default=DEFAULT_GIT_REPO)
    sp_launch.add_argument("--git-ref", default="main")
    sp_launch.add_argument("--docker-login", default=None)
    sp_launch.add_argument("--no-docker-login", action="store_true")
    sp_launch.add_argument("--no-hf-token", action="store_true")
    sp_launch.add_argument("--execute", action="store_true")
    sp_launch.set_defaults(func=_cmd_launch)

    sp_destroy = sub.add_parser("destroy", help="Sync optional artifacts and destroy a Vast.ai instance (dry-run by default)")
    sp_destroy.add_argument("instance_id", type=int)
    sp_destroy.add_argument("--sync-bucket", default=None)
    sp_destroy.add_argument("--remote-path", action="append", default=[])
    sp_destroy.add_argument("--execute", action="store_true")
    sp_destroy.set_defaults(func=_cmd_destroy)

    sp_ssh = sub.add_parser("ssh-check", help="Check BatchMode SSH + nvidia-smi on running Vast instances")
    sp_ssh.add_argument("--timeout", type=int, default=5)
    sp_ssh.set_defaults(func=_cmd_ssh_check)

    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
