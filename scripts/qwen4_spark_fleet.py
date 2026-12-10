#!/usr/bin/env python3
"""Manage and benchmark the `$0/hr` multi-Spark Qwen4-35B-A3B (`llama-server`) teacher fleet.

Strict Safety Rails:
  - Hard-blocks `bolt` / `bolt-1` / `codex-bolt` in code (teammate node).
  - Never touches busy GPUs (`util > 20%` when Qwen4 llama-server isn't already running) or low-RAM hosts.
  - Binds `llama-server` on the node's Tailscale IP (`--host <tailscale_ip>`) or loopback (`127.0.0.1`),
    never opening unauthenticated public interfaces (`0.0.0.0` is avoided unless requested).
"""

from __future__ import annotations

import argparse
import concurrent.futures
import gzip
import json
import math
import re
import statistics
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Mapping, Sequence


def post_chat_completion(
    base_url: str,
    payload: Mapping[str, Any],
    *,
    timeout: float = 180.0,
) -> tuple[float, dict[str, Any]]:
    """POST a chat completion request to local OpenAI-compatible `llama-server`."""
    url = f"{base_url.rstrip('/')}/v1/chat/completions"
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        body = json.loads(resp.read().decode("utf-8"))
    return (time.perf_counter() - t0) * 1000.0, body


class _EndpointBalancer:
    """Thread-safe least-in-flight load balancer with single-retry failover across teacher URLs."""

    def __init__(self, urls: Sequence[str]) -> None:
        cleaned = [str(u).strip().rstrip("/") for u in urls if str(u).strip()]
        if not cleaned:
            cleaned = ["http://127.0.0.1:8096"]
        self.urls: list[str] = cleaned
        self._lock = threading.Lock()
        self._rr_cursor = 0
        self._in_flight: dict[str, int] = {u: 0 for u in self.urls}
        self._requests: dict[str, int] = {u: 0 for u in self.urls}
        self._errors: dict[str, int] = {u: 0 for u in self.urls}
        self._lat_ms_sum: dict[str, float] = {u: 0.0 for u in self.urls}

    def acquire(self, *, exclude: set[str] | None = None) -> str:
        with self._lock:
            candidates = [u for u in self.urls if not exclude or u not in exclude]
            if not candidates:
                candidates = list(self.urls)
            n = len(self.urls)
            ordered = [
                self.urls[(self._rr_cursor + i) % n]
                for i in range(n)
                if self.urls[(self._rr_cursor + i) % n] in candidates
            ]
            best = min(ordered, key=lambda u: (self._in_flight[u], self._errors[u]))
            self._rr_cursor = (self.urls.index(best) + 1) % n
            self._in_flight[best] += 1
            self._requests[best] += 1
            return best

    def release(self, url: str, *, ok: bool, latency_ms: float = 0.0) -> None:
        with self._lock:
            self._in_flight[url] = max(0, self._in_flight[url] - 1)
            if ok:
                self._lat_ms_sum[url] += float(latency_ms)
            else:
                self._errors[url] += 1

    def stats(self) -> dict[str, dict[str, Any]]:
        with self._lock:
            out: dict[str, dict[str, Any]] = {}
            for u in self.urls:
                req = self._requests[u]
                err = self._errors[u]
                ok = max(0, req - err)
                out[u] = {
                    "requests": req,
                    "errors": err,
                    "ok": ok,
                    "mean_wall_ms": round(self._lat_ms_sum[u] / ok, 2) if ok > 0 else 0.0,
                }
            return out

FORBIDDEN_NODES: frozenset[str] = frozenset({"bolt", "bolt-1", "codex-bolt"})
DEFAULT_FLEET_NODES: tuple[str, ...] = ("bliss", "blossom", "bubbles", "buttercup", "banana")
DEFAULT_LLAMA_SERVER_BIN = "/home/ericlewis/models/llama-cpp-b12966/llama-server"
DEFAULT_MODEL_PATH = "/home/ericlewis/models/qwen4-35b-a3b-gguf/UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf"
DEFAULT_PLE_PATH = "/home/ericlewis/models/qwen4-35b-a3b-gguf/engram/Qwen4-35B-A3B-engram-IQ4_NL.gguf_file"
DEFAULT_MMPROJ_PATH = "/home/ericlewis/models/qwen4-35b-a3b-gguf/mmproj-BF16.gguf"


def validate_spark_node_name(node: str) -> str:
    """Validate Spark SSH host name and enforce the reserved-node exclusion list."""
    clean = str(node).strip()
    if not clean:
        raise ValueError("Empty Spark node name.")
    norm = clean.lower().removeprefix("codex-")
    if clean.lower() in FORBIDDEN_NODES or norm in FORBIDDEN_NODES or "bolt" in norm.split("-"):
        raise PermissionError(f"Refusing to access reserved node {node!r} (bolt/codex-bolt is strictly hands-off).")
    if not re.fullmatch(r"[a-z0-9._-]+", clean, flags=re.IGNORECASE):
        raise ValueError(f"Invalid Spark node name: {node!r}")
    return clean


def parse_nodes_arg(nodes_arg: str | Sequence[str] | None) -> list[str]:
    """Parse and validate a comma-separated node list."""
    if not nodes_arg:
        raw = list(DEFAULT_FLEET_NODES)
    elif isinstance(nodes_arg, str):
        raw = [x.strip() for x in nodes_arg.split(",") if x.strip()]
    else:
        raw = [str(x).strip() for x in nodes_arg if str(x).strip()]
    return [validate_spark_node_name(n) for n in raw]


def _ssh(node: str, cmd: str, *, timeout: float = 20.0) -> subprocess.CompletedProcess[str]:
    validate_spark_node_name(node)
    return subprocess.run(
        ["ssh", "-o", "ConnectTimeout=5", "-o", "BatchMode=yes", node, cmd],
        capture_output=True,
        text=True,
        timeout=timeout,
        check=False,
    )


def inspect_spark_node(node: str, *, port: int = 8096) -> dict[str, Any]:
    """Return GPU util, available RAM (GiB), Tailscale IP, and live Qwen4 server status."""
    node = validate_spark_node_name(node)
    py_probe = (
        "import json, os, shutil, subprocess\n"
        "def run(cmd): return subprocess.run(cmd, capture_output=True, text=True).stdout.strip()\n"
        "gpu = run(['nvidia-smi', '--query-gpu=utilization.gpu', '--format=csv,noheader,nounits']).splitlines()\n"
        "gpu_val = int(gpu[0]) if gpu and gpu[0].strip().isdigit() else 999\n"
        "mem = run(['free', '-g']).splitlines()\n"
        "ram_val = int(mem[1].split()[6]) if len(mem) > 1 and mem[1].split()[6].isdigit() else 0\n"
        "ts_ip = run(['tailscale', 'ip', '-4']).splitlines()[0].strip() if shutil.which('tailscale') else ''\n"
        f"has_gguf = os.path.isfile({DEFAULT_MODEL_PATH!r})\n"
        f"has_bin = os.path.isfile({DEFAULT_LLAMA_SERVER_BIN!r}) and os.access({DEFAULT_LLAMA_SERVER_BIN!r}, os.X_OK)\n"
        "pg = run(['pgrep', '-f', 'llama-server.*qwen4-35b-a3b-gguf']).splitlines()\n"
        "pid = int(pg[0]) if pg and pg[0].isdigit() else None\n"
        "cmd = run(['ps', '-p', str(pid), '-o', 'args=']) if pid else ''\n"
        "print(json.dumps({'gpu_util': gpu_val, 'ram_avail_gib': ram_val, 'tailscale_ip': ts_ip, 'has_gguf': has_gguf, 'has_bin': has_bin, 'server_pid': pid, 'server_cmd': cmd}))\n"
    )
    cp = subprocess.run(
        ["ssh", "-o", "ConnectTimeout=5", "-o", "BatchMode=yes", node, "python3", "-"],
        input=py_probe,
        capture_output=True,
        text=True,
        timeout=20.0,
        check=False,
    )
    if cp.returncode != 0:
        return {"node": node, "reachable": False, "error": cp.stderr.strip() or f"exit={cp.returncode}"}
    info = json.loads(cp.stdout.strip().splitlines()[-1])
    cmd = info.get("server_cmd", "")
    ts_ip = info.get("tailscale_ip", "")
    pid = info.get("server_pid")
    listen_ip = "127.0.0.1" if "--host 127.0.0.1" in cmd else (ts_ip or "127.0.0.1")
    return {
        "node": node,
        "reachable": True,
        **info,
        "url": f"http://{listen_ip}:{port}" if pid else None,
    }


def start_spark_server(
    node: str,
    *,
    port: int = 8096,
    parallel_slots: int = 4,
    ctx_size: int = 32768,
    min_ram_gib: int = 50,
    restart: bool = False,
) -> dict[str, Any]:
    """Start multi-slot continuous-batch Qwen4 `llama-server` on an idle Spark node."""
    info = inspect_spark_node(node, port=port)
    if not info.get("reachable"):
        return {**info, "started": False, "reason": "unreachable"}
    if not info.get("has_gguf") or not info.get("has_bin"):
        return {**info, "started": False, "reason": "missing_qwen4_gguf_or_llama_bin"}
    if info.get("server_pid") and not restart:
        return {**info, "started": False, "reason": "already_running"}
    if not info.get("server_pid"):
        if info["gpu_util"] > 20:
            return {**info, "started": False, "reason": f"gpu_busy:{info['gpu_util']}%"}
        if info["ram_avail_gib"] < min_ram_gib:
            return {**info, "started": False, "reason": f"low_ram:{info['ram_avail_gib']}GiB"}
    ts_ip = info["tailscale_ip"] or "127.0.0.1"
    kill_step = "pkill -f '[l]lama-server.*qwen4-35b-a3b-gguf' || true; sleep 2; " if info.get("server_pid") and restart else ""
    launch_cmd = (
        f"{kill_step}"
        f"nohup {DEFAULT_LLAMA_SERVER_BIN} "
        f"-m {DEFAULT_MODEL_PATH} "
        f"--ple {DEFAULT_PLE_PATH} "
        f"--mmproj {DEFAULT_MMPROJ_PATH} "
        f"-ngl 999 -fa on -ctk q8_0 -ctv q8_0 --jinja "
        f"-c {int(ctx_size)} -np {int(parallel_slots)} -cb --cache-reuse 256 "
        f"-ot per_layer_token_embd=CPU --host {ts_ip} --port {int(port)} "
        f"> /tmp/qwen4_llama_{int(port)}.log 2>&1 < /dev/null &"
    )
    cp = _ssh(node, launch_cmd, timeout=30.0)
    if cp.returncode != 0:
        return {**info, "started": False, "reason": f"ssh_launch_failed:{cp.stderr.strip()}"}

    url = f"http://{ts_ip}:{int(port)}"
    deadline = time.time() + 90.0
    healthy = False
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(f"{url}/health", timeout=2.0) as r:
                body = json.loads(r.read().decode("utf-8"))
                if body.get("status") == "ok":
                    healthy = True
                    break
        except (urllib.error.URLError, TimeoutError, OSError, ValueError):
            time.sleep(2.0)
    return {"node": node, "url": url, "started": True, "healthy": healthy, "parallel_slots": parallel_slots, "ctx_size": ctx_size}


def stop_spark_server(node: str) -> dict[str, Any]:
    """Stop Qwen4 `llama-server` cleanly on `node` without disturbing other processes."""
    validate_spark_node_name(node)
    cp = _ssh(node, "pkill -f '[l]lama-server.*qwen4-35b-a3b-gguf' || true; sleep 1; pgrep -f '[l]lama-server.*qwen4-35b-a3b-gguf' || echo stopped")
    return {"node": node, "result": cp.stdout.strip().splitlines()[-1] if cp.stdout.strip() else "stopped"}


def load_fixed_bench_questions(fixed1k_path: Path, limit: int = 200) -> list[dict[str, Any]]:
    """Extract deterministic 1-tok logprob choice/noul questions from `fixed-1k.jsonl.gz`."""
    qs: list[dict[str, Any]] = []
    opener = gzip.open if fixed1k_path.name.endswith(".gz") else open
    with opener(fixed1k_path, "rt", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            row = json.loads(line)
            state = json.dumps(row.get("state"), ensure_ascii=False, separators=(",", ":")) if row.get("state") else ""
            rid = str(row.get("id", ""))
            for k, q in (row.get("questions") or {}).items():
                qt = str(q.get("type", "choice")).lower()
                crit = q.get("criteria") or {}
                if qt == "noul":
                    opts = ["A", "B"]
                    lines = ["A) TRUE", "B) FALSE"]
                elif qt == "choice" and isinstance(crit, dict) and 2 <= len(crit) <= 20:
                    keys = list(crit.keys())
                    opts = [chr(65 + i) for i in range(len(keys))]
                    lines = [f"{opts[i]}) {crit[k2]}" for i, k2 in enumerate(keys)]
                else:
                    continue
                instr = str(q.get("instructions", ""))
                prefix = f"State:\n{state[:2400]}\n\n" if state else ""
                prompt = prefix + f"Question: {instr}\n" + "\n".join(lines) + "\nReply with ONE option letter only."
                qs.append({"id": f"{rid}:{k}", "prompt": prompt, "opts": opts})
                if len(qs) >= int(limit):
                    return qs
    return qs


def run_fleet_benchmark(
    urls: Sequence[str],
    questions: Sequence[Mapping[str, Any]],
    *,
    workers: int = 20,
    model_name: str = "qwen4",
) -> dict[str, Any]:
    """Run concurrent 1-tok logprob teacher requests across `urls` via `_EndpointBalancer`."""
    balancer = _EndpointBalancer(urls)
    for u in balancer.urls:
        post_chat_completion(
            u,
            {
                "model": model_name,
                "messages": [{"role": "user", "content": questions[0]["prompt"]}],
                "temperature": 0.0,
                "max_tokens": 1,
                "logprobs": True,
                "top_logprobs": 20,
                "cache_prompt": False,
                "chat_template_kwargs": {"enable_thinking": False},
            },
        )

    def _one(item: Mapping[str, Any]) -> tuple[float, float, int, int]:
        payload = {
            "model": model_name,
            "messages": [{"role": "user", "content": item["prompt"]}],
            "temperature": 0.0,
            "max_tokens": 1,
            "logprobs": True,
            "top_logprobs": 20,
            "cache_prompt": False,
            "chat_template_kwargs": {"enable_thinking": False},
        }
        tried: set[str] = set()
        last_exc: Exception | None = None
        body: dict[str, Any] = {}
        dt = 0.0
        for _ in range(max(1, len(balancer.urls))):
            u = balancer.acquire(exclude=tried)
            tried.add(u)
            try:
                dt, body = post_chat_completion(u, payload)
                balancer.release(u, ok=True, latency_ms=dt)
                break
            except Exception as exc:
                balancer.release(u, ok=False)
                last_exc = exc
        else:
            assert last_exc is not None
            raise last_exc
        ch = body["choices"][0]
        msg = ch.get("message") or {}
        leak = int(bool(msg.get("reasoning_content")) or "<think>" in str(msg.get("content", "")))
        lp = (ch.get("logprobs") or {}).get("content") or [{}]
        top = (lp[0].get("top_logprobs") or []) if lp else []
        mass = sum(math.exp(float(x["logprob"])) for x in top if str(x.get("token", "")).strip().upper() in item["opts"])
        tm = body.get("timings") or {}
        ptok = int(tm.get("prompt_n") or (body.get("usage") or {}).get("prompt_tokens") or 0)
        return dt, mass, leak, ptok

    t0 = time.perf_counter()
    if int(workers) <= 1:
        results = [_one(q) for q in questions]
    else:
        with concurrent.futures.ThreadPoolExecutor(max_workers=int(workers)) as ex:
            results = list(ex.map(_one, questions))
    elapsed = max(1e-6, time.perf_counter() - t0)
    lats = sorted(r[0] for r in results)
    masses = [r[1] for r in results]
    leaks = sum(r[2] for r in results)
    ptoks = sum(r[3] for r in results)
    return {
        "urls": balancer.urls,
        "workers": int(workers),
        "n_questions": len(results),
        "elapsed_s": round(elapsed, 3),
        "qps": round(len(results) / elapsed, 3),
        "prompt_tokens_total": ptoks,
        "prompt_tok_per_s": round(ptoks / elapsed, 1),
        "p50_ms": round(statistics.median(lats), 2),
        "p95_ms": round(lats[min(len(lats) - 1, max(0, math.ceil(len(lats) * 0.95) - 1))], 2),
        "valid_mass_mean": round(statistics.mean(masses), 5),
        "reasoning_leaks": leaks,
        "endpoint_stats": balancer.stats(),
    }


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Manage and benchmark multi-Spark Qwen4 teacher fleet.")
    sub = ap.add_subparsers(dest="cmd", required=True)

    for name in ("status", "start", "stop"):
        sp = sub.add_parser(name)
        sp.add_argument("--nodes", default=",".join(DEFAULT_FLEET_NODES))
        sp.add_argument("--port", type=int, default=8096)
        if name == "start":
            sp.add_argument("--parallel-slots", type=int, default=4)
            sp.add_argument("--ctx-size", type=int, default=32768)
            sp.add_argument("--restart", action="store_true")

    bp = sub.add_parser("bench")
    bp.add_argument("--urls", required=True, help="Comma-separated teacher base URLs.")
    bp.add_argument("--fixed1k", type=Path, default=Path("~/bucket/eval_harness/eval/fixed-1k.jsonl.gz").expanduser())
    bp.add_argument("--limit", type=int, default=200)
    bp.add_argument("--workers", type=int, default=20)
    bp.add_argument("--out", type=Path, default=None)

    args = ap.parse_args(argv)
    if args.cmd == "status":
        nodes = parse_nodes_arg(args.nodes)
        rows = [inspect_spark_node(n, port=args.port) for n in nodes]
        print(json.dumps(rows, indent=2))
        return 0
    if args.cmd == "start":
        nodes = parse_nodes_arg(args.nodes)
        with concurrent.futures.ThreadPoolExecutor(max_workers=len(nodes)) as ex:
            rows = list(
                ex.map(
                    lambda n: start_spark_server(
                        n, port=args.port, parallel_slots=args.parallel_slots, ctx_size=args.ctx_size, restart=args.restart
                    ),
                    nodes,
                )
            )
        print(json.dumps(rows, indent=2))
        return 0
    if args.cmd == "stop":
        nodes = parse_nodes_arg(args.nodes)
        rows = [stop_spark_server(n) for n in nodes]
        print(json.dumps(rows, indent=2))
        return 0
    if args.cmd == "bench":
        urls = [u.strip() for u in args.urls.split(",") if u.strip()]
        qs = load_fixed_bench_questions(args.fixed1k, limit=args.limit)
        res = run_fleet_benchmark(urls, qs, workers=args.workers)
        if args.out is not None:
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(res, indent=2))
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
