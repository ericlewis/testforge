#!/usr/bin/env python3
"""Incremental, zero-Cloud-NAT mirror from HF Bucket (or local dir) to Cloudflare R2.

Intended to run directly from a DGX Spark (e.g. `bunny`) or GPU host so bulk
artifacts move directly over public fiber rather than through `testforge-hub`.
"""

from __future__ import annotations

import argparse
import fnmatch
import json
import os
import shlex
import subprocess
import sys
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence


DEFAULT_ENV_FILE = Path.home() / ".config" / "testforge" / "r2.env"
DEFAULT_HF_BUCKET = "ericlewis/tern-decisions-master-v20-bucket"
DEFAULT_EXCLUDES = ("ops/_*", "*.lock", ".git/*")


@dataclass(frozen=True)
class RemoteObject:
    key: str
    size: int


@dataclass(frozen=True)
class R2Config:
    account_id: str
    bucket: str
    endpoint_url: str
    access_key_id: str
    secret_access_key: str


def parse_env_file(path: Path) -> dict[str, str]:
    """Parse simple KEY=VALUE lines from an env file without mutating os.environ."""
    if not path.exists():
        return {}
    out: dict[str, str] = {}
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        k = k.strip()
        v = v.strip().strip('"').strip("'")
        if k:
            out[k] = v
    return out


def load_r2_config(
    env_file: Path | None = DEFAULT_ENV_FILE,
    env: Mapping[str, str] | None = None,
    *,
    bucket_override: str | None = None,
) -> R2Config:
    """Resolve R2 endpoint and S3 credentials from env + optional chmod-600 env file."""
    merged: dict[str, str] = {}
    if env_file is not None:
        merged.update(parse_env_file(env_file))
    merged.update(os.environ if env is None else env)

    account_id = merged.get("R2_ACCOUNT_ID", "").strip()
    bucket = (bucket_override or merged.get("R2_BUCKET", "")).strip()
    endpoint = merged.get("R2_ENDPOINT", "").strip()
    if not endpoint and account_id:
        endpoint = f"https://{account_id}.r2.cloudflarestorage.com"
    access_key_id = merged.get("R2_ACCESS_KEY_ID", "").strip()
    secret_access_key = merged.get("R2_SECRET_ACCESS_KEY", "").strip()

    missing = [
        name
        for name, val in (
            ("R2_BUCKET", bucket),
            ("R2_ENDPOINT", endpoint),
            ("R2_ACCESS_KEY_ID", access_key_id),
            ("R2_SECRET_ACCESS_KEY", secret_access_key),
        )
        if not val
    ]
    if missing:
        raise ValueError(
            f"Missing required R2 configuration: {', '.join(missing)} "
            f"(checked env and {env_file})"
        )
    return R2Config(
        account_id=account_id,
        bucket=bucket,
        endpoint_url=endpoint,
        access_key_id=access_key_id,
        secret_access_key=secret_access_key,
    )


def parse_hf_bucket_list(output: str) -> list[RemoteObject]:
    """Parse `hf buckets list <bucket> --recursive` tabular output into RemoteObjects."""
    objs: list[RemoteObject] = []
    for raw in output.splitlines():
        line = raw.strip()
        if not line:
            continue
        parts = line.split(None, 3)
        if len(parts) < 4:
            continue
        try:
            size = int(parts[0])
        except ValueError:
            continue
        key = parts[3].strip()
        if not key or key.endswith("/"):
            continue
        objs.append(RemoteObject(key=key, size=size))
    return objs


def _matches_any(key: str, patterns: Sequence[str]) -> bool:
    return any(fnmatch.fnmatch(key, pat) for pat in patterns)


def compute_sync_diff(
    source_objects: Sequence[RemoteObject],
    existing_dest: Mapping[str, int],
    *,
    prefix: str = "",
    excludes: Sequence[str] = DEFAULT_EXCLUDES,
) -> tuple[list[RemoteObject], list[RemoteObject]]:
    """Return `(to_upload, skipped_exact)` honoring prefix, excludes, and exact byte size."""
    norm_prefix = prefix.lstrip("/")
    to_upload: list[RemoteObject] = []
    skipped: list[RemoteObject] = []
    for obj in source_objects:
        if norm_prefix and not obj.key.startswith(norm_prefix):
            continue
        if _matches_any(obj.key, excludes):
            continue
        dest_size = existing_dest.get(obj.key)
        if dest_size is not None and int(dest_size) == int(obj.size):
            skipped.append(obj)
        else:
            to_upload.append(obj)
    return to_upload, skipped


def list_r2_objects(s3_client: Any, bucket: str, *, prefix: str = "") -> dict[str, int]:
    """List existing object sizes in an R2 bucket using pagination."""
    existing: dict[str, int] = {}
    paginator = s3_client.get_paginator("list_objects_v2")
    kwargs: dict[str, Any] = {"Bucket": bucket}
    if prefix:
        kwargs["Prefix"] = prefix.lstrip("/")
    for page in paginator.paginate(**kwargs):
        for item in page.get("Contents", []) or []:
            key = item.get("Key")
            size = item.get("Size")
            if key is not None and size is not None:
                existing[str(key)] = int(size)
    return existing


def _build_s3_client(cfg: R2Config) -> tuple[Any, Any]:
    import boto3
    from boto3.s3.transfer import TransferConfig
    from botocore.config import Config

    s3 = boto3.client(
        "s3",
        endpoint_url=cfg.endpoint_url,
        aws_access_key_id=cfg.access_key_id,
        aws_secret_access_key=cfg.secret_access_key,
        region_name="auto",
        config=Config(
            signature_version="s3v4",
            retries={"max_attempts": 5, "mode": "standard"},
            max_pool_connections=32,
        ),
    )
    transfer_cfg = TransferConfig(
        multipart_threshold=64 * 1024 * 1024,
        multipart_chunksize=64 * 1024 * 1024,
        max_concurrency=4,
    )
    return s3, transfer_cfg


def sync_hf_to_r2(
    *,
    cfg: R2Config,
    hf_bucket: str = DEFAULT_HF_BUCKET,
    hf_bin: str = "hf",
    prefix: str = "",
    excludes: Sequence[str] = DEFAULT_EXCLUDES,
    workers: int = 6,
    tmp_dir: Path | None = None,
    dry_run: bool = False,
    s3_client: Any = None,
    transfer_config: Any = None,
    list_hf_fn: Callable[[str, str], list[RemoteObject]] | None = None,
    download_hf_fn: Callable[[str, str, str, Path], None] | None = None,
    upload_r2_fn: Callable[[Any, str, Path, str, Any], None] | None = None,
    progress_every: int = 50,
) -> dict[str, Any]:
    """Mirror objects from an HF Bucket into Cloudflare R2 with zero permanent local staging."""
    t0 = time.time()
    if s3_client is None:
        s3_client, transfer_config = _build_s3_client(cfg)

    def _default_list_hf(hf_cmd: str, bucket_id: str) -> list[RemoteObject]:
        proc = subprocess.run(
            [hf_cmd, "buckets", "list", bucket_id, "--recursive"],
            check=True,
            capture_output=True,
            text=True,
        )
        return parse_hf_bucket_list(proc.stdout)

    def _default_download_hf(hf_cmd: str, bucket_id: str, key: str, dst: Path) -> None:
        dst.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(
            [hf_cmd, "buckets", "cp", f"hf://buckets/{bucket_id}/{key}", str(dst)],
            check=True,
            capture_output=True,
            text=True,
        )

    def _default_upload_r2(client: Any, bucket: str, src: Path, key: str, tcfg: Any) -> None:
        extra: dict[str, Any] = {}
        if tcfg is not None:
            extra["Config"] = tcfg
        client.upload_file(str(src), bucket, key, **extra)

    list_fn = list_hf_fn or _default_list_hf
    dl_fn = download_hf_fn or _default_download_hf
    ul_fn = upload_r2_fn or _default_upload_r2

    src_objs = list_fn(hf_bin, hf_bucket)
    existing = list_r2_objects(s3_client, cfg.bucket, prefix=prefix)
    to_upload, skipped = compute_sync_diff(
        src_objs, existing, prefix=prefix, excludes=excludes
    )
    total_upload_bytes = sum(o.size for o in to_upload)
    total_skipped_bytes = sum(o.size for o in skipped)

    if dry_run:
        return {
            "status": "dry_run",
            "hf_bucket": hf_bucket,
            "r2_bucket": cfg.bucket,
            "prefix": prefix,
            "source_files": len(src_objs),
            "skipped_exact": len(skipped),
            "skipped_bytes": total_skipped_bytes,
            "to_upload": len(to_upload),
            "to_upload_bytes": total_upload_bytes,
            "uploaded": 0,
            "uploaded_bytes": 0,
            "errors": [],
            "duration_s": round(time.time() - t0, 2),
        }

    stage_root = tmp_dir or Path(tempfile.gettempdir()) / "hf_to_r2_stage"
    stage_root.mkdir(parents=True, exist_ok=True)

    lock = threading.Lock()
    uploaded = 0
    uploaded_bytes = 0
    errors: list[dict[str, str]] = []

    def _transfer_one(idx: int, obj: RemoteObject) -> None:
        nonlocal uploaded, uploaded_bytes
        safe_name = f"worker_{threading.get_ident()}_{idx}_{Path(obj.key).name}"
        tmp_path = stage_root / safe_name
        try:
            dl_fn(hf_bin, hf_bucket, obj.key, tmp_path)
            ul_fn(s3_client, cfg.bucket, tmp_path, obj.key, transfer_config)
            with lock:
                uploaded += 1
                uploaded_bytes += obj.size
                if progress_every > 0 and (uploaded % progress_every == 0 or uploaded == len(to_upload)):
                    elapsed = max(time.time() - t0, 1e-6)
                    mbps = (uploaded_bytes / (1024 * 1024)) / elapsed
                    print(
                        f"[r2-sync] {uploaded}/{len(to_upload)} files "
                        f"({uploaded_bytes / 1e9:.2f}/{total_upload_bytes / 1e9:.2f} GB, "
                        f"{mbps:.1f} MiB/s)",
                        flush=True,
                    )
        except Exception as exc:
            with lock:
                errors.append({"key": obj.key, "error": str(exc)})
        finally:
            try:
                tmp_path.unlink(missing_ok=True)
            except OSError:
                pass

    with ThreadPoolExecutor(max_workers=max(1, int(workers))) as pool:
        futs = [pool.submit(_transfer_one, i, obj) for i, obj in enumerate(to_upload)]
        for fut in as_completed(futs):
            fut.result()

    return {
        "status": "ok" if not errors else "partial_errors",
        "hf_bucket": hf_bucket,
        "r2_bucket": cfg.bucket,
        "prefix": prefix,
        "source_files": len(src_objs),
        "skipped_exact": len(skipped),
        "skipped_bytes": total_skipped_bytes,
        "to_upload": len(to_upload),
        "to_upload_bytes": total_upload_bytes,
        "uploaded": uploaded,
        "uploaded_bytes": uploaded_bytes,
        "error_count": len(errors),
        "errors": errors[:50],
        "duration_s": round(time.time() - t0, 2),
    }


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Incremental HF Bucket -> Cloudflare R2 mirror")
    ap.add_argument("--hf-bucket", default=DEFAULT_HF_BUCKET)
    ap.add_argument("--hf-bin", default="hf")
    ap.add_argument("--r2-bucket", default=None, help="Override R2_BUCKET from env/file")
    ap.add_argument("--env-file", type=Path, default=DEFAULT_ENV_FILE)
    ap.add_argument("--prefix", default="", help="Only sync keys starting with prefix")
    ap.add_argument("--exclude", action="append", default=[], help="Extra fnmatch glob to exclude")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--tmp-dir", type=Path, default=None)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--receipt-out", type=Path, default=None)
    args = ap.parse_args(argv)

    cfg = load_r2_config(args.env_file, bucket_override=args.r2_bucket)
    excludes = tuple(DEFAULT_EXCLUDES) + tuple(args.exclude or ())
    summary = sync_hf_to_r2(
        cfg=cfg,
        hf_bucket=args.hf_bucket,
        hf_bin=args.hf_bin,
        prefix=args.prefix,
        excludes=excludes,
        workers=args.workers,
        tmp_dir=args.tmp_dir,
        dry_run=args.dry_run,
    )
    rendered = json.dumps(summary, indent=2)
    print(rendered)
    if args.receipt_out is not None:
        args.receipt_out.parent.mkdir(parents=True, exist_ok=True)
        args.receipt_out.write_text(rendered + "\n", encoding="utf-8")
    return 1 if summary.get("error_count", 0) else 0


if __name__ == "__main__":
    raise SystemExit(main())
