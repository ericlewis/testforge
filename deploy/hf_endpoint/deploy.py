"""Upload custom HF handler/server files, provision/update a Dedicated Inference Endpoint, and smoke-test it."""

from __future__ import annotations

import argparse
import base64
import io
import json
import math
import statistics
import struct
import sys
import time
import urllib.error
import urllib.request
import uuid
import wave
import zlib
from pathlib import Path
from typing import Any

from huggingface_hub import (
    CommitOperationAdd,
    HfApi,
    create_inference_endpoint,
    get_inference_endpoint,
    get_token,
)
from huggingface_hub.errors import HfHubHTTPError

HERE = Path(__file__).resolve().parent

DEFAULT_MIN_REPLICA = 1
DEFAULT_MAX_REPLICA = 5
DEFAULT_SCALE_TO_ZERO_TIMEOUT = 15
PLAYGROUND_PROTECTED_ENDPOINTS = frozenset({"herb-150m-rs"})
PRODUCTION_ALWAYS_ON_ENDPOINTS = frozenset({"herb-150m-rs", "herb-omni", "herb-380m-rs", "herb-omni-v3-rs"})

DEPLOY_PRESETS: dict[str, dict[str, Any]] = {
    "herb-150m-rs": {
        "repo": "ericlewis/herb-150m",
        "revision": "33590c4daff703b2774b86b01f0047e78827613f",
        "name": "herb-150m-rs",
        "namespace": "ericlewis",
        "vendor": "aws",
        "region": "us-east-1",
        "instance_type": "nvidia-l4",
        "instance_size": "x1",
        "min_replica": 1,
        "max_replica": 5,
        "endpoint_type": "public",
        "runtime": "playground",
        "image_url": "ghcr.io/ericlewis/typesafe-playground:herb-sha-d045139",
        "port": 8000,
        "health_route": "/health",
        "env": [
            "HERB_WARMUP=true",
            "HERB_MAX_SEQ_LEN=32768",
            "HERB_CUDA_GRAPH=true",
            "HERB_NATIVE_FP8_GEMM=false",
            "HERB_SPAN_ADAPTERS_DIR=/repository/adapters",
            "HERB_MODEL_RELEASE_DATE=2026-12-01",
            "HERB_MODEL_REVISION=33590c4",
        ],
    },
    "herb-380m-rs": {
        "repo": "ericlewis/herb-380m",
        "revision": "a59854484a1d7f177e36792590c6d6297f6fdb7e",
        "name": "herb-380m-rs",
        "namespace": "ericlewis",
        "vendor": "aws",
        "region": "us-east-1",
        "instance_type": "nvidia-l4",
        "instance_size": "x1",
        "min_replica": 1,
        "max_replica": 5,
        "endpoint_type": "public",
        "runtime": "rust",
        "image_url": "ghcr.io/ericlewis/herb-serve:rust-sha-b016597",
        "port": 8000,
        "health_route": "/health",
        "env": [
            "HERB_WARMUP=true",
            "HERB_MAX_SEQ_LEN=32768",
            "HERB_CUDA_GRAPH=true",
            "HERB_NATIVE_FP8_GEMM=false",
            "HERB_MODEL_RELEASE_DATE=2026-12-01",
            "HERB_MODEL_REVISION=a598544",
        ],
    },
    "herb-omni-v3-rs": {
        "repo": "ericlewis/herb-omni-v3",
        "revision": "ec64f901f268a95f843722988b20495b0fee47ea",
        "name": "herb-omni-v3-rs",
        "namespace": "ericlewis",
        "vendor": "aws",
        "region": "us-east-1",
        "instance_type": "nvidia-l4",
        "instance_size": "x1",
        "min_replica": 1,
        "max_replica": 5,
        "endpoint_type": "public",
        "runtime": "rust",
        "image_url": "ghcr.io/ericlewis/herb-serve:rust-sha-b016597",
        "port": 8000,
        "health_route": "/health",
        "env": [
            "HERB_WARMUP=true",
            "HERB_MAX_SEQ_LEN=32768",
            "HERB_MODEL_ID=herb-omni-v3",
            "HERB_MODEL_NAME=herb-omni-v3",
            "HERB_MODEL_ALIASES=herb-omni-v3,herb-omni-v3-latest,ericlewis/herb-omni-v3,herb-omni,herb-omni-latest,herb-omni-340m,herb-omni-340M",
            "HERB_MODEL_DESCRIPTION=Herb-Omni v3 (EarlyInline + SpatialBoxHeadV3 Mask-Adaptive FWHM + W3.5 Vision + Audio v1 + 0.0 text drift)",
            "HERB_MODEL_RELEASE_DATE=2026-12-02",
            "HERB_MODEL_REVISION=ec64f90",
        ],
    },
}


def upload_handler_files(api: HfApi, repo_id: str) -> tuple[str | None, str]:
    """Uploads `handler.py`, `server.py`, and `requirements.txt` to the Hub repo in one commit."""
    ops = [
        CommitOperationAdd(path_in_repo="handler.py", path_or_fileobj=str(HERE / "handler.py")),
        CommitOperationAdd(path_in_repo="server.py", path_or_fileobj=str(HERE / "server.py")),
        CommitOperationAdd(path_in_repo="requirements.txt", path_or_fileobj=str(HERE / "requirements.txt")),
    ]
    commit_info = api.create_commit(
        repo_id=repo_id,
        repo_type="model",
        operations=ops,
        commit_message="Update custom FastAPI server + EndpointHandler for HF Dedicated Inference",
    )
    oid = getattr(commit_info, "oid", None)
    url = str(getattr(commit_info, "commit_url", oid))
    return oid, url


def fetch_endpoint_logs(namespace: str, name: str, token: str | None) -> str:
    """Fetches recent container logs from HF Inference Endpoints API."""
    url = f"https://api.endpoints.huggingface.cloud/v2/endpoint/{namespace}/{name}/logs"
    headers = {"User-Agent": "testforge-hf-deploy"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    req = urllib.request.Request(url, headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=20) as resp:
            return resp.read().decode("utf-8", errors="replace")
    except Exception as exc:
        return f"<unable to fetch logs: {exc}>"


def _parse_kv_entries(items: list[str] | tuple[str, ...] | None) -> dict[str, str]:
    """Parse `KEY=VAL` environment variable entries."""
    parsed: dict[str, str] = {}
    for item in items or []:
        if "=" not in item:
            raise ValueError(f"Invalid --env entry {item!r}; expected KEY=VAL.")
        k, v = item.split("=", 1)
        parsed[k.strip()] = v
    return parsed


def _redact_env_for_display(env_vars: dict[str, str]) -> dict[str, str]:
    """Return a copy of `env_vars` with secret-named values redacted for logs/dry-run plans."""
    return {
        k: ("<redacted>" if any(s in k.upper() for s in ("TOKEN", "KEY", "SECRET", "PASS")) else v)
        for k, v in env_vars.items()
    }


def _extract_existing_env(existing_raw: dict[str, Any] | None) -> dict[str, str]:
    """Extract live container env vars from `endpoint.raw['model']['env']`."""
    if not isinstance(existing_raw, dict):
        return {}
    raw_env = (existing_raw.get("model") or {}).get("env")
    if not isinstance(raw_env, dict):
        return {}
    return {
        str(k).strip(): str(v)
        for k, v in raw_env.items()
        if k is not None and v is not None and str(k).strip()
    }


def _parse_env_vars(
    args: argparse.Namespace,
    existing_raw: dict[str, Any] | None = None,
) -> dict[str, str]:
    """Resolve container env with precedence: runtime defaults < preset < live endpoint env < CLI flags."""
    env_vars: dict[str, str] = {}
    runtime = getattr(args, "runtime", "python")
    if runtime in ("rust", "playground"):
        env_vars["HF_MODEL_DIR"] = "/repository"
        env_vars["HERB_DEVICE"] = "cuda"
        env_vars["HERB_DTYPE"] = "auto"
        env_vars["HERB_BATCH_WAIT_US"] = "500"
    elif getattr(args, "compile", False):
        env_vars["HERB_COMPILE"] = "1"
        env_vars["HERB_COMPILE_MODE"] = args.compile_mode

    preset_items = list(getattr(args, "_preset_env", []) or [])
    all_env_items = list(getattr(args, "env", []) or [])
    if preset_items and all_env_items[: len(preset_items)] == preset_items:
        cli_items = all_env_items[len(preset_items) :]
    else:
        cli_items = all_env_items

    env_vars.update(_parse_kv_entries(preset_items))
    env_vars.update(_extract_existing_env(existing_raw))

    if getattr(args, "max_seq_len", None) is not None:
        env_vars["HERB_MAX_SEQ_LEN"] = str(args.max_seq_len)
    env_vars.update(_parse_kv_entries(cli_items))
    return env_vars


def validate_deploy_safety(args: argparse.Namespace) -> None:
    """Prevent accidental UI wipes (e.g., deploying bare herb-serve onto herb-150m-rs)."""
    if getattr(args, "allow_unsafe_overwrite", False):
        return
    runtime = getattr(args, "runtime", "python")
    image_url = str(getattr(args, "image_url", "") or "")
    name = str(getattr(args, "name", "") or "")
    if name in PLAYGROUND_PROTECTED_ENDPOINTS:
        if runtime != "playground" or "typesafe-playground" not in image_url:
            raise ValueError(
                f"Refusing to deploy non-playground config (runtime={runtime!r}, image_url={image_url!r}) "
                f"to protected endpoint {name!r}, which serves both /v1/systemone and the live Playground UI. "
                "Use --runtime playground with ghcr.io/ericlewis/typesafe-playground:herb-sha-<sha> "
                "(or pass --allow-unsafe-overwrite to override)."
            )
    if runtime == "playground" and "typesafe-playground" not in image_url:
        raise ValueError(
            f"Runtime 'playground' requires a typesafe-playground image, got {image_url!r} "
            "(pass --allow-unsafe-overwrite to override)."
        )
    min_replica = getattr(args, "min_replica", None)
    if name in PRODUCTION_ALWAYS_ON_ENDPOINTS and min_replica is not None and int(min_replica) < 1:
        raise ValueError(
            f"Refusing to set min_replica={min_replica} on always-on production endpoint {name!r} "
            "(scale-to-zero causes HTTP 503 on idle routes). Keep --min-replica >= 1 "
            "(or pass --allow-unsafe-overwrite to override)."
        )


def _resolve_scaling(args: argparse.Namespace, existing_raw: dict[str, Any] | None = None) -> tuple[int, int, int | None]:
    """Resolve scaling parameters, preserving existing live values on update when flags are omitted.

    HF Dedicated Inference Endpoints rejects `scaleToZeroTimeout` whenever `minReplica > 0`,
    so `scale_to_zero_timeout` is returned as `None` for always-on (`min_r >= 1`) configs.
    """
    existing_scaling = (existing_raw or {}).get("compute", {}).get("scaling", {}) if existing_raw else {}
    min_r = (
        args.min_replica
        if args.min_replica is not None
        else int(existing_scaling.get("minReplica", DEFAULT_MIN_REPLICA))
    )
    max_r = (
        args.max_replica
        if args.max_replica is not None
        else int(existing_scaling.get("maxReplica", DEFAULT_MAX_REPLICA))
    )
    s2z: int | None
    if min_r > 0:
        s2z = None
    else:
        s2z = (
            args.scale_to_zero_timeout
            if args.scale_to_zero_timeout is not None
            else int(existing_scaling.get("scaleToZeroTimeout", DEFAULT_SCALE_TO_ZERO_TIMEOUT))
        )
    return min_r, max_r, s2z


def _custom_container_spec(args: argparse.Namespace) -> tuple[dict[str, Any], list[str], list[str]]:
    custom_image: dict[str, Any] = {
        "url": args.image_url,
        "port": int(args.port),
        "health_route": args.health_route,
    }
    if args.registry_username:
        creds: dict[str, str] = {"username": args.registry_username}
        if args.registry_password:
            creds["password"] = args.registry_password
        custom_image["credentials"] = creds

    runtime = getattr(args, "runtime", "python")
    if runtime == "playground":
        # Preserve typesafe-playground's native entrypoint (nginx :8000 -> Next.js :3042 + herb-serve-bin :8001).
        container_command: list[str] = []
        container_args: list[str] = []
    elif runtime == "rust":
        container_command = ["/usr/local/bin/herb-serve"]
        container_args = ["--host", "0.0.0.0", "--port", str(int(args.port))]
    elif args.prebuilt:
        container_command = ["uvicorn", "--app-dir", "/app", "server:app", "--host", "0.0.0.0", "--port", str(int(args.port))]
        container_args = []
    else:
        container_command = ["/bin/bash", "-c"]
        container_args = [
            "pip install --break-system-packages --no-cache-dir -q -r /repository/requirements.txt && "
            f"exec uvicorn --app-dir /repository server:app --host 0.0.0.0 --port {int(args.port)}"
        ]
    return custom_image, container_command, container_args


def build_deploy_plan(
    args: argparse.Namespace,
    *,
    revision: str | None = None,
    existing_raw: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build a JSON-serializable deploy plan (with secrets redacted) for --dry-run inspection."""
    validate_deploy_safety(args)
    custom_image, container_command, container_args = _custom_container_spec(args)
    redacted_image = dict(custom_image)
    if "credentials" in redacted_image:
        creds = dict(redacted_image["credentials"])
        if "password" in creds:
            creds["password"] = "<redacted>"
        redacted_image["credentials"] = creds
    env_vars = _redact_env_for_display(_parse_env_vars(args, existing_raw=existing_raw))
    min_r, max_r, s2z = _resolve_scaling(args, existing_raw)
    return {
        "dry_run": bool(getattr(args, "dry_run", False)),
        "namespace": args.namespace,
        "name": args.name,
        "repository": args.repo,
        "revision": revision or "main",
        "runtime": args.runtime,
        "custom_image": redacted_image,
        "container_command": container_command,
        "container_args": container_args,
        "env": env_vars,
        "scaling": {
            "min_replica": min_r,
            "max_replica": max_r,
            "scale_to_zero_timeout": s2z,
        },
    }


def ensure_endpoint(api: HfApi, args: argparse.Namespace, *, revision: str | None = None) -> Any:
    """Updates an existing endpoint (via `api.update_inference_endpoint` so `env` is sent) or creates a new one."""
    validate_deploy_safety(args)
    custom_image, container_command, container_args = _custom_container_spec(args)
    target_rev = revision or "main"

    try:
        ep = get_inference_endpoint(name=args.name, namespace=args.namespace)
        existing_raw = getattr(ep, "raw", None)
        env_vars = _parse_env_vars(args, existing_raw=existing_raw)
        min_r, max_r, s2z = _resolve_scaling(args, existing_raw)
        print(f"Found existing endpoint {args.namespace}/{args.name} (status={ep.status}, url={ep.url})")
        print(
            f"Updating endpoint to custom_image={args.image_url} runtime={args.runtime} prebuilt={args.prebuilt} "
            f"port={args.port} health_route={args.health_route} revision={target_rev} "
            f"replicas={min_r}..{max_r} scale_to_zero={s2z}m env={_redact_env_for_display(env_vars)}..."
        )
        update_custom_image = {("healthRoute" if k == "health_route" else k): v for k, v in custom_image.items()}
        try:
            ep = api.update_inference_endpoint(
                name=args.name,
                namespace=args.namespace,
                repository=args.repo,
                revision=target_rev,
                framework="custom",
                task="custom",
                custom_image=update_custom_image,
                env=env_vars,
                min_replica=min_r,
                max_replica=max_r,
                scale_to_zero_timeout=s2z,
            )
        except HfHubHTTPError as exc:
            if exc.response is not None and exc.response.status_code in (400, 422):
                print(f"Retrying update with framework='pytorch' after validation error: {exc}")
                ep = api.update_inference_endpoint(
                    name=args.name,
                    namespace=args.namespace,
                    repository=args.repo,
                    revision=target_rev,
                    framework="pytorch",
                    task="custom",
                    custom_image=update_custom_image,
                    env=env_vars,
                    min_replica=min_r,
                    max_replica=max_r,
                    scale_to_zero_timeout=s2z,
                )
            else:
                raise
        if ep.status == "paused":
            print("Resuming paused endpoint...")
            ep.resume()
        return ep
    except HfHubHTTPError as exc:
        if exc.response is None or exc.response.status_code != 404:
            raise

    env_vars = _parse_env_vars(args)
    min_r, max_r, s2z = _resolve_scaling(args, None)
    print(
        f"Creating endpoint {args.namespace}/{args.name} for {args.repo} ({target_rev}) on "
        f"{args.vendor}/{args.region} {args.instance_type} ({args.instance_size}), "
        f"image={args.image_url}, runtime={args.runtime}, prebuilt={args.prebuilt}, env={_redact_env_for_display(env_vars)}, "
        f"replicas={min_r}..{max_r}, scale_to_zero={s2z}m, "
        f"type={args.endpoint_type}..."
    )
    create_kwargs: dict[str, Any] = dict(
        name=args.name,
        repository=args.repo,
        revision=target_rev,
        namespace=args.namespace,
        accelerator="gpu",
        instance_size=args.instance_size,
        instance_type=args.instance_type,
        region=args.region,
        vendor=args.vendor,
        min_replica=min_r,
        max_replica=max_r,
        scale_to_zero_timeout=s2z,
        task="custom",
        custom_image=custom_image,
        env=env_vars,
        type=args.endpoint_type,
    )
    try:
        return create_inference_endpoint(framework="custom", **create_kwargs)
    except HfHubHTTPError as exc:
        if exc.response is not None and exc.response.status_code in (400, 422):
            print(f"Retrying create with framework='pytorch' after validation error: {exc}")
            return create_inference_endpoint(framework="pytorch", **create_kwargs)
        raise


def wait_until_running(
    ep: Any,
    *,
    namespace: str,
    name: str,
    token: str | None,
    health_route: str = "/health",
    timeout_s: int = 600,
) -> Any:
    """Polls endpoint status until `running` (waking `scaledToZero` replicas) or raises on `failed`/timeout."""
    deadline = time.monotonic() + timeout_s
    last_status = None
    last_wake_ts = 0.0
    while time.monotonic() < deadline:
        ep.fetch()
        if ep.status != last_status:
            print(f"[{time.strftime('%H:%M:%S')}] status={ep.status} url={ep.url}")
            last_status = ep.status
        if ep.status == "running":
            return ep
        if ep.status in ("failed", "updateFailed"):
            logs = fetch_endpoint_logs(namespace, name, token)
            raise RuntimeError(
                f"Endpoint {namespace}/{name} entered status={ep.status}.\n--- Container logs ---\n{logs}"
            )
        if ep.status == "scaledToZero" and ep.url and (time.monotonic() - last_wake_ts) >= 30.0:
            last_wake_ts = time.monotonic()
            h_path = health_route if health_route.startswith("/") else f"/{health_route}"
            wake_url = f"{ep.url.rstrip('/')}{h_path}"
            print(f"[{time.strftime('%H:%M:%S')}] Waking scaledToZero endpoint via GET {wake_url}...")
            try:
                _get_json(wake_url, timeout_s=120)
            except Exception as exc:
                print(f"[{time.strftime('%H:%M:%S')}] Wake-up request returned ({exc}); continuing poll...")
            continue
        time.sleep(10)
    logs = fetch_endpoint_logs(namespace, name, token)
    raise TimeoutError(
        f"Timed out after {timeout_s}s waiting for {namespace}/{name} (last status={ep.status}).\n"
        f"--- Container logs ---\n{logs}"
    )


def _get_json(url: str, *, timeout_s: int = 300) -> tuple[int, Any, float]:
    req = urllib.request.Request(
        url,
        method="GET",
        headers={
            "X-Scale-Up-Timeout": "300",
            "User-Agent": "testforge-hf-smoke",
        },
    )
    t0 = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            parsed = json.loads(resp.read().decode("utf-8"))
            return resp.status, parsed, elapsed_ms
    except urllib.error.HTTPError as err:
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        detail = err.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"GET {url} -> HTTP {err.code} after {elapsed_ms:.1f}ms: {detail}") from err


def _post_json(url: str, payload: dict[str, Any], *, timeout_s: int = 300) -> tuple[int, Any, float]:
    body = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=body,
        method="POST",
        headers={
            "Content-Type": "application/json",
            "X-Scale-Up-Timeout": "300",
            "User-Agent": "testforge-hf-smoke",
        },
    )
    t0 = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            parsed = json.loads(resp.read().decode("utf-8"))
            return resp.status, parsed, elapsed_ms
    except urllib.error.HTTPError as err:
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        detail = err.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"HTTP {err.code} after {elapsed_ms:.1f}ms: {detail}") from err


def _assert_probs_sum(probs: dict[str, float]) -> None:
    tot = sum(float(v) for v in probs.values())
    if not (0.99 <= tot <= 1.01):
        raise AssertionError(f"Expected probabilities to sum to ~1.0, got {tot} ({probs})")


def _make_test_png_bytes(width: int = 32, height: int = 32) -> bytes:
    """Generate a minimal valid RGB PNG in pure stdlib."""
    raw_rows = b"".join(b"\x00" + (b"\x20\x80\xe0" * width) for _ in range(height))

    def _chunk(tag: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(tag + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", crc)

    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    idat = zlib.compress(raw_rows)
    return b"\x89PNG\r\n\x1a\n" + _chunk(b"IHDR", ihdr) + _chunk(b"IDAT", idat) + _chunk(b"IEND", b"")


def _make_test_wav_bytes(duration_s: float = 0.25, sample_rate: int = 16000) -> bytes:
    """Generate a minimal valid mono 16-bit PCM WAV tone in pure stdlib."""
    n_samples = max(1, int(round(duration_s * sample_rate)))
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        samples = [
            int(12000 * math.sin(2.0 * math.pi * 440.0 * i / sample_rate))
            for i in range(n_samples)
        ]
        wf.writeframes(struct.pack(f"<{n_samples}h", *samples))
    return buf.getvalue()


def _post_multipart(
    url: str,
    fields: dict[str, tuple[str | None, bytes, str]],
    *,
    timeout_s: int = 300,
) -> tuple[int, Any, float]:
    boundary = f"----HerbSmoke{uuid.uuid4().hex}"
    chunks: list[bytes] = []
    for name, (filename, content, content_type) in fields.items():
        chunks.append(f"--{boundary}\r\n".encode("utf-8"))
        if filename is not None:
            chunks.append(
                f'Content-Disposition: form-data; name="{name}"; filename="{filename}"\r\n'.encode("utf-8")
            )
        else:
            chunks.append(f'Content-Disposition: form-data; name="{name}"\r\n'.encode("utf-8"))
        chunks.append(f"Content-Type: {content_type}\r\n\r\n".encode("utf-8"))
        chunks.append(content)
        chunks.append(b"\r\n")
    chunks.append(f"--{boundary}--\r\n".encode("utf-8"))
    body = b"".join(chunks)

    req = urllib.request.Request(
        url,
        data=body,
        method="POST",
        headers={
            "Content-Type": f"multipart/form-data; boundary={boundary}",
            "X-Scale-Up-Timeout": "300",
            "User-Agent": "testforge-hf-smoke",
        },
    )
    t0 = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            parsed = json.loads(resp.read().decode("utf-8"))
            return resp.status, parsed, elapsed_ms
    except urllib.error.HTTPError as err:
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        detail = err.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"HTTP {err.code} after {elapsed_ms:.1f}ms: {detail}") from err


def run_smoke_tests(
    endpoint_url: str,
    *,
    health_route: str = "/health",
    runtime: str = "python",
) -> list[dict[str, Any]]:
    """Runs unauthenticated public /health, optional playground /api/health, POST checks, and a 5-call warm latency loop."""
    if not endpoint_url:
        raise ValueError("Endpoint URL is empty.")

    base = endpoint_url.rstrip("/")
    health_url = f"{base}{health_route if health_route.startswith('/') else '/' + health_route}"
    h_status, h_body, h_ms = _get_json(health_url)
    assert h_status == 200 and h_body.get("status") == "ok", f"health check failed: {h_status} {h_body}"
    print(f"[PASS] {'health':18s} ({h_ms:6.1f} ms) -> {json.dumps(h_body)}")

    if runtime == "playground":
        ui_status, ui_body, ui_ms = _get_json(f"{base}/api/health")
        assert ui_status == 200 and isinstance(ui_body, dict), f"playground /api/health failed: {ui_status} {ui_body}"
        print(f"[PASS] {'playground_ui':18s} ({ui_ms:6.1f} ms) -> {json.dumps(ui_body)[:220]}")

    m_status, m_body, m_ms = _get_json(f"{base}/v1/models")
    models_list = m_body.get("models") if isinstance(m_body, dict) else None
    assert m_status == 200 and isinstance(models_list, list) and models_list, f"models check failed: {m_status} {m_body}"
    for entry in models_list:
        assert isinstance(entry, dict) and {"name", "description", "release_date"} <= set(entry.keys()), (
            f"invalid model metadata entry: {entry}"
        )
    smoke_model = str(models_list[0]["name"])
    print(f"[PASS] {'models':18s} ({m_ms:6.1f} ms) -> {json.dumps(m_body)[:220]}")

    cases: list[tuple[str, dict[str, Any]]] = [
        (
            "choose_orders1",
            {
                "state": {
                    "user_tier": "enterprise",
                    "action": "refund",
                    "amount_cents": 65000,
                    "limit_cents": 50000,
                },
                "question": "Select policy-compliant next action.",
                "options": {
                    "approve_full": "Approve full refund immediately",
                    "escalate_billing": "Escalate over-limit refund to billing review",
                },
                "orders": 1,
            },
        ),
        (
            "choose_orders4",
            {
                "state": "Customer reports duplicate charge after timeout; invoice #418 paid twice.",
                "question": "Which tool should handle this ticket?",
                "options": {
                    "issue_refund": "Reverse duplicate payment",
                    "reset_password": "Send password reset email",
                    "close_ticket": "Close ticket with no action",
                },
                "orders": 4,
            },
        ),
        (
            "verify_hf_envelope",
            {
                "inputs": {
                    "state": "Invoice #418 ($240.00) was paid on 2026-11-26 via ACH.",
                    "question": "The invoice is unpaid.",
                },
                "parameters": {"kind": "noul"},
            },
        ),
        (
            "score",
            {
                "state": "Answer is concise, accurate, and cites the exact clause from the contract.",
                "question": "Rate response quality.",
                "kind": "score",
                "levels": ["poor", "fair", "good", "excellent"],
            },
        ),
        (
            "ask_many",
            {
                "state": "Invoice #418 ($240.00) was paid on 2026-11-26 via ACH.",
                "questions": [
                    "Is the invoice unpaid?",
                    {
                        "question": "How was it paid?",
                        "options": {"ach": "ACH bank transfer", "card": "Credit card"},
                    },
                ],
            },
        ),
        (
            "decide_batch",
            {
                "requests": [
                    {
                        "state": "Server returned 503 during health check.",
                        "question": "Is the service healthy?",
                    },
                    {
                        "state": "User asked to schedule a meeting tomorrow at 2pm.",
                        "question": "Which tool should run?",
                        "options": {
                            "calendar_create": "Create calendar event",
                            "send_email": "Send an email",
                        },
                    },
                ]
            },
        ),
        (
            "predict_systemone",
            {
                "state": "The customer asks for a refund of a duplicate payment.",
                "questions": {
                    "refund": {"type": "noul", "instructions": "Does the customer request a refund?"},
                    "urgency": {"type": "score", "criteria": ["Can wait", "This week", "Today", "Now"]},
                },
            },
        ),
        (
            "systemone",
            {
                "model": smoke_model,
                "state": "The customer asks for a refund of a duplicate payment.",
                "questions": {
                    "refund": {"type": "noul", "instructions": "Does the customer request a refund?"},
                    "rail": {
                        "type": "choice",
                        "instructions": "Which rail?",
                        "criteria": {"ach": "ACH bank transfer", "card": "Credit card"},
                    },
                    "urgency": {"type": "score", "criteria": ["Can wait", "This week", "Today", "Now"]},
                },
            },
        ),
    ]

    results: list[dict[str, Any]] = [
        {"case": "health", "latency_ms": round(h_ms, 2), "response": h_body},
        {"case": "models", "latency_ms": round(m_ms, 2), "response": m_body},
    ]
    for label, payload in cases:
        if label == "predict_systemone":
            target = f"{base}/v1/predict"
        elif label == "systemone":
            target = f"{base}/v1/systemone"
        else:
            target = base
        status, body, ms = _post_json(target, payload)
        assert status == 200, f"{label}: expected 200, got {status}"

        if label.startswith("choose"):
            assert body.get("type") == "choice" and "choice" in body, f"{label}: unexpected body {body}"
            _assert_probs_sum(body["probabilities"])
        elif label == "verify_hf_envelope":
            assert body.get("type") == "noul" and isinstance(body.get("value"), bool), f"{label}: {body}"
            _assert_probs_sum(body["probabilities"])
        elif label == "score":
            assert body.get("type") == "score" and "score" in body and "expected" in body, f"{label}: {body}"
            _assert_probs_sum(body["probabilities"])
        elif label in ("ask_many", "decide_batch"):
            assert isinstance(body, list) and len(body) == 2, f"{label}: expected list[2], got {body}"
            for item in body:
                _assert_probs_sum(item["probabilities"])
        elif label == "predict_systemone":
            answers = body.get("answers")
            assert isinstance(answers, dict), f"{label}: expected answers dict, got {body}"
            ref = answers["refund"]
            urg = answers["urgency"]
            assert ref.get("type") == "noul" and isinstance(ref.get("noul"), (int, float)), f"{label}: {ref}"
            assert (
                urg.get("type") == "score"
                and isinstance(urg.get("score"), (int, float))
                and not isinstance(urg.get("score"), bool)
                and "confidence" in urg
            ), f"{label}: {urg}"
            _assert_probs_sum(ref["probabilities"])
            _assert_probs_sum(urg["probabilities"])
        elif label == "systemone":
            assert set(body.keys()) == {"model", "answers", "usage"}, f"{label}: unexpected top-level keys {body}"
            usage = body["usage"]
            assert isinstance(usage.get("input_tokens"), int) and "output_tokens" not in usage, (
                f"{label}: invalid usage {usage}"
            )
            answers = body["answers"]
            ref = answers["refund"]
            rail = answers["rail"]
            urg = answers["urgency"]
            assert set(ref.keys()) == {"type", "noul"} and isinstance(ref["noul"], (int, float)), f"{label}: {ref}"
            assert set(rail.keys()) == {"type", "choice", "confidence", "probabilities"}, f"{label}: {rail}"
            assert (
                set(urg.keys()) == {"type", "score", "confidence", "legend", "probabilities"}
                and isinstance(urg["score"], (int, float))
                and not isinstance(urg["score"], bool)
            ), f"{label}: {urg}"
            _assert_probs_sum(rail["probabilities"])
            _assert_probs_sum(urg["probabilities"])

        print(f"[PASS] {label:18s} ({ms:6.1f} ms) -> {json.dumps(body)[:220]}")
        results.append({"case": label, "latency_ms": round(ms, 2), "response": body})

    caps = h_body.get("capabilities") if isinstance(h_body.get("capabilities"), dict) else {}
    supports_vision = bool(caps.get("vision"))
    supports_audio = bool(caps.get("audio"))
    supports_box = bool(caps.get("box"))

    if supports_vision:
        png_bytes = _make_test_png_bytes()
        png_b64 = base64.b64encode(png_bytes).decode("ascii")

        st, body, ms = _post_json(
            f"{base}/v1/systemone",
            {
                "model": smoke_model,
                "state": "Inspect the attached sample image.",
                "assets": {"img": {"type": "image", "format": "png", "data_base64": png_b64}},
                "questions": {
                    "has_blue": {"type": "noul", "instructions": "Does the image contain blue tones?"},
                },
            },
        )
        assert st == 200 and "has_blue" in body.get("answers", {}), f"systemone_image failed: {body}"
        print(f"[PASS] {'systemone_image':18s} ({ms:6.1f} ms) -> {json.dumps(body)[:220]}")
        results.append({"case": "systemone_image", "latency_ms": round(ms, 2), "response": body})

        mp_req = json.dumps(
            {
                "model": smoke_model,
                "state": "Inspect the uploaded multipart image.",
                "assets": {"img": {"type": "image", "format": "png", "part": "img"}},
                "questions": {
                    "has_blue": {"type": "noul", "instructions": "Does the image contain blue tones?"},
                },
            }
        ).encode("utf-8")
        st, body, ms = _post_multipart(
            f"{base}/v1/systemone",
            {
                "request": (None, mp_req, "application/json"),
                "img": ("sample.png", png_bytes, "image/png"),
            },
        )
        assert st == 200 and "has_blue" in body.get("answers", {}), f"systemone_multipart failed: {body}"
        print(f"[PASS] {'systemone_multipart':18s} ({ms:6.1f} ms) -> {json.dumps(body)[:220]}")
        results.append({"case": "systemone_multipart", "latency_ms": round(ms, 2), "response": body})

        st, body, ms = _post_json(
            f"{base}/v1/predict",
            {
                "state": "Direct predict image check.",
                "images": [png_b64],
                "questions": {"has_blue": {"type": "noul", "instructions": "Is the image predominantly blue?"}},
            },
        )
        assert st == 200 and "has_blue" in body.get("answers", {}), f"predict_image failed: {body}"
        print(f"[PASS] {'predict_image':18s} ({ms:6.1f} ms) -> {json.dumps(body)[:220]}")
        results.append({"case": "predict_image", "latency_ms": round(ms, 2), "response": body})

        if supports_box:
            st, body, ms = _post_json(
                f"{base}/v1/systemone",
                {
                    "model": smoke_model,
                    "state": "Inspect the attached sample image.",
                    "assets": {"img": {"type": "image", "format": "png", "data_base64": png_b64}},
                    "questions": {
                        "box_target": {"type": "box", "instructions": "Locate the blue square."},
                    },
                },
            )
            box_ans = (body.get("answers") or {}).get("box_target") if isinstance(body, dict) else None
            box_coords = box_ans.get("box") if isinstance(box_ans, dict) else None
            box_conf = box_ans.get("confidence") if isinstance(box_ans, dict) else None
            assert (
                st == 200
                and isinstance(box_ans, dict)
                and set(box_ans.keys()) == {"type", "box", "confidence"}
                and box_ans.get("type") == "box"
                and isinstance(box_coords, dict)
                and set(box_coords.keys()) == {"top", "left", "bottom", "right"}
                and all(
                    isinstance(box_coords.get(k), (int, float))
                    and not isinstance(box_coords.get(k), bool)
                    and 0.0 <= float(box_coords[k]) <= 1.0
                    for k in ("top", "left", "bottom", "right")
                )
                and (
                    box_conf is None
                    or (isinstance(box_conf, (int, float)) and not isinstance(box_conf, bool) and 0.0 <= float(box_conf) <= 1.0)
                )
            ), f"systemone_box failed: {body}"
            print(f"[PASS] {'systemone_box':18s} ({ms:6.1f} ms) -> {json.dumps(body)[:220]}")
            results.append({"case": "systemone_box", "latency_ms": round(ms, 2), "response": body})

    if supports_audio:
        wav_bytes = _make_test_wav_bytes()
        wav_b64 = base64.b64encode(wav_bytes).decode("ascii")

        st, body, ms = _post_json(
            f"{base}/v1/systemone",
            {
                "model": smoke_model,
                "state": "Inspect the attached audio clip.",
                "assets": {"clip": {"type": "audio", "format": "wav", "data_base64": wav_b64}},
                "questions": {
                    "has_tone": {"type": "noul", "instructions": "Does the audio contain a steady tone?"},
                },
            },
        )
        assert st == 200 and "has_tone" in body.get("answers", {}), f"systemone_audio failed: {body}"
        print(f"[PASS] {'systemone_audio':18s} ({ms:6.1f} ms) -> {json.dumps(body)[:220]}")
        results.append({"case": "systemone_audio", "latency_ms": round(ms, 2), "response": body})

        if supports_vision:
            png_bytes = _make_test_png_bytes()
            png_b64 = base64.b64encode(png_bytes).decode("ascii")
            st, body, ms = _post_json(
                f"{base}/v1/systemone",
                {
                    "model": smoke_model,
                    "state": "Cross-modal image and audio check.",
                    "assets": {
                        "img": {"type": "image", "format": "png", "data_base64": png_b64},
                        "clip": {"type": "audio", "format": "wav", "data_base64": wav_b64},
                    },
                    "questions": {
                        "joint": {"type": "noul", "instructions": "Are both media inputs valid?"},
                    },
                },
            )
            assert st == 200 and "joint" in body.get("answers", {}), f"systemone_av failed: {body}"
            print(f"[PASS] {'systemone_av':18s} ({ms:6.1f} ms) -> {json.dumps(body)[:220]}")
            results.append({"case": "systemone_av", "latency_ms": round(ms, 2), "response": body})

    warm_payload = {
        "state": "Invoice #418 ($240.00) was paid on 2026-11-26 via ACH.",
        "question": "The invoice is unpaid.",
        "kind": "noul",
    }
    warm_latencies: list[float] = []
    for _ in range(5):
        w_status, w_body, w_ms = _post_json(base, warm_payload)
        assert w_status == 200 and w_body.get("type") == "noul"
        warm_latencies.append(w_ms)
    print(
        f"[WARM] verify x5 (e2e HTTPS): min={min(warm_latencies):.1f} ms, "
        f"median={statistics.median(warm_latencies):.1f} ms, max={max(warm_latencies):.1f} ms"
    )
    return results


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Deploy Herb models to Hugging Face Dedicated Inference Endpoints.")
    p.add_argument(
        "--preset",
        default=None,
        choices=sorted(DEPLOY_PRESETS.keys()),
        help="Optional turnkey deployment preset (explicit CLI flags override preset values).",
    )
    p.add_argument("--repo", default="ericlewis/herb-150m")
    p.add_argument("--name", default="herb-150m")
    p.add_argument("--namespace", default="ericlewis")
    p.add_argument("--revision", default=None, help="HF repo revision (branch/tag/SHA); defaults to commit OID or 'main'.")
    p.add_argument("--vendor", default="aws", choices=["aws", "gcp"])
    p.add_argument("--region", default="us-east-1")
    p.add_argument("--instance-type", default="nvidia-l4")
    p.add_argument("--instance-size", default="x1")
    p.add_argument("--min-replica", type=int, default=None, help="Min replicas (preserves live value on update; default 1 on create).")
    p.add_argument("--max-replica", type=int, default=None, help="Max replicas (preserves live value on update; default 5 on create).")
    p.add_argument("--scale-to-zero-timeout", type=int, default=None, help="Idle minutes before scale-to-zero (preserves live value on update; default 15 on create).")
    p.add_argument("--endpoint-type", default="public", choices=["public", "protected", "private"])
    p.add_argument(
        "--runtime",
        default="python",
        choices=["python", "rust", "playground"],
        help="Serving container runtime ('playground' preserves typesafe-playground UI+nginx+herb-serve entrypoint).",
    )
    p.add_argument("--image-url", default="pytorch/pytorch:2.14.1-cuda12.6-cudnn9-runtime")
    p.add_argument("--prebuilt", action="store_true", help="Image already contains server.py + requirements; skip pip install.")
    p.add_argument("--compile", action="store_true", help="Enable HERB_COMPILE=1 on the endpoint.")
    p.add_argument("--compile-mode", default="reduce-overhead")
    p.add_argument("--max-seq-len", type=int, default=None, help="Set HERB_MAX_SEQ_LEN (e.g. 32768) on the endpoint.")
    p.add_argument("--env", action="append", default=[], help="Extra KEY=VAL container environment variable.")
    p.add_argument("--registry-username", default=None)
    p.add_argument("--registry-password", default=None)
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--health-route", default="/health")
    p.add_argument("--wait-timeout", type=int, default=600)
    p.add_argument("--skip-upload", action="store_true")
    p.add_argument("--skip-create", action="store_true")
    p.add_argument("--skip-smoke", action="store_true")
    p.add_argument("--dry-run", action="store_true", help="Validate guardrails and print redacted deploy plan JSON without mutating HF Hub or Endpoints.")
    p.add_argument(
        "--allow-unsafe-overwrite",
        action="store_true",
        help="Override playground endpoint protection (allows replacing herb-150m-rs with a non-playground image).",
    )
    args = p.parse_args(argv)
    cli_env = list(args.env or [])
    args._preset_env = []
    if args.preset:
        preset_cfg = DEPLOY_PRESETS[args.preset]
        raw_argv = list(sys.argv[1:] if argv is None else argv)
        explicit_flags = {tok.split("=", 1)[0] for tok in raw_argv if tok.startswith("--")}
        for field, val in preset_cfg.items():
            if field == "env":
                args._preset_env = list(val)
                args.env = list(val) + cli_env
                continue
            flag = "--" + field.replace("_", "-")
            if flag not in explicit_flags:
                setattr(args, field, val)
    return args


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    validate_deploy_safety(args)

    if args.dry_run:
        plan = build_deploy_plan(args, revision=args.revision)
        print(json.dumps(plan, indent=2))
        return 0

    api = HfApi()
    token = get_token()

    commit_oid: str | None = None
    if not args.skip_upload and args.runtime not in ("rust", "playground"):
        commit_oid, commit_url = upload_handler_files(api, args.repo)
        print(f"Uploaded handler.py + server.py + requirements.txt to {args.repo}: {commit_url}")

    if args.skip_create:
        ep = get_inference_endpoint(name=args.name, namespace=args.namespace)
    else:
        ep = ensure_endpoint(api, args, revision=(args.revision or commit_oid))

    ep = wait_until_running(
        ep,
        namespace=args.namespace,
        name=args.name,
        token=token,
        health_route=args.health_route,
        timeout_s=args.wait_timeout,
    )
    print(f"Endpoint ready: {ep.url}")

    if not args.skip_smoke:
        run_smoke_tests(ep.url, health_route=args.health_route, runtime=args.runtime)

    return 0


if __name__ == "__main__":
    sys.exit(main())
