"""Wave 7 Rust (`herb-serve`) Decision Index engine & concurrent HTTP client.

Provides:
- `RustHerbClient`: Zero-dependency persistent HTTP keep-alive client for
  `POST /v1/systemone`, implementing both `predict(state, questions, ...)` and
  `decide_batch(reqs, ...)` so `grade_v115_candidate.py` and fast eval harnesses
  can run directly against a local Wave 7 `herb-serve` process.
- `ManagedHerbServe`: Lifecycle manager that spawns a local `herb-serve` binary
  on an ephemeral localhost port (`--enable-cuda-graph`, optional
  `--enable-native-fp8`, `--max-seq-len 32768`, `--on-overflow error`) and
  waits for `GET /health`.
- `RustHerbEngine`: Drop-in `apolinario/decision-index` engine
  (`--engine testforge.eval.di_herb_rust_engine:RustHerbEngine`) enforcing
  Decision Index compliance (`max_seq_len=32768`, `on_overflow="error"` ->
  `Unsupported`).
"""

from __future__ import annotations

import atexit
import concurrent.futures
import http.client
import json
import os
import re
import socket
import subprocess
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence
from urllib.parse import urlparse

from testforge.eval.di_herb_engine import (
    DEFAULT_MAX_SEQ_LEN,
    DEFAULT_MODEL_ID,
    Unsupported,
    _BaseEngine,
)

DEFAULT_BINARY_CANDIDATES = (
    "/tmp/herb_serve_w7_eval/target/release/herb-serve",
    "/tmp/herb_serve_fast/herb-serve",
    "herb-serve",
)

_SERVER_TIMING_INFER_RE = re.compile(r"infer\s*;\s*dur\s*=\s*([0-9]+(?:\.[0-9]+)?)")

_OVERFLOW_MARKERS = (
    "exceeds max_seq_len",
    "exceed max_seq_len",
    "maximum context length",
    "context window",
    "too many tokens",
    "token limit",
    "options per choice",
    "at most 255 items",
    "at most 10 items",
    "too_long",
    "payload too large",
    "overflow",
)


def _as_bool(value: Any, default: bool = False) -> bool:
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    s = str(value).strip().lower()
    if s in ("1", "true", "yes", "y", "on"):
        return True
    if s in ("0", "false", "no", "n", "off"):
        return False
    return default


def _is_overflow_http_error(status: int, body_text: str) -> bool:
    if status == 413:
        return True
    if status in (400, 422):
        lower = body_text.lower()
        return any(marker in lower for marker in _OVERFLOW_MARKERS)
    return False


def parse_server_timing_infer_ms(header_val: str | None) -> float | None:
    if not header_val:
        return None
    m = _SERVER_TIMING_INFER_RE.search(header_val)
    if not m:
        return None
    try:
        return float(m.group(1))
    except ValueError:
        return None


def format_systemone_question(
    spec: Mapping[str, Any],
) -> tuple[dict[str, Any], list[str] | None]:
    """Convert a Decision Index or `grade_v115` question spec into `/v1/systemone` schema.

    Returns `(question_payload, score_key_remap)`.
    When a `score` question supplies a dict of `{label: description}` with non-numeric
    keys, `score_key_remap` preserves the original key ordering so returned `"0"`, `"1"`,
    ... probability keys are mapped back losslessly.
    """
    raw_kind = spec.get("type", spec.get("kind", "choice"))
    kind = str(raw_kind).strip().lower() if raw_kind is not None else "choice"
    if kind == "verify":
        kind = "noul"

    instructions = spec.get("instructions")
    if instructions is None:
        instructions = spec.get("question")
    if instructions is None:
        instructions = ""
    elif not isinstance(instructions, (str, dict, list)):
        instructions = str(instructions)

    if kind == "noul":
        payload: dict[str, Any] = {"type": "noul", "instructions": instructions}
        crit = spec.get("criteria")
        if isinstance(crit, Mapping):
            payload["criteria"] = dict(crit)
        return payload, None

    if kind == "choice":
        raw_opts = spec.get("criteria")
        if raw_opts is None:
            raw_opts = spec.get("options")
        if isinstance(raw_opts, Mapping):
            criteria_map = {str(k): v for k, v in raw_opts.items()}
        elif isinstance(raw_opts, (list, tuple)):
            criteria_map = {str(k): str(k) for k in raw_opts}
        else:
            raise ValueError(f"choice question missing dict/list criteria/options: {spec!r}")
        if not criteria_map:
            raise ValueError("choice question criteria/options must be non-empty")
        if len(criteria_map) > 255:
            raise Unsupported(f"choice question has {len(criteria_map)} options (>255 limit)")
        return {
            "type": "choice",
            "instructions": instructions,
            "criteria": criteria_map,
        }, None

    if kind == "score":
        raw_levels = spec.get("criteria")
        if raw_levels is None:
            raw_levels = spec.get("levels")
        if raw_levels is None:
            raw_levels = spec.get("options")
        remap: list[str] | None = None
        if isinstance(raw_levels, (list, tuple)):
            levels_list = list(raw_levels)
        elif isinstance(raw_levels, Mapping):
            keys = [str(k) for k in raw_levels.keys()]
            levels_list = [raw_levels[k] if raw_levels[k] is not None else k for k in raw_levels.keys()]
            if keys != [str(i) for i in range(len(keys))]:
                remap = keys
        else:
            raise ValueError(f"score question missing list/dict criteria/levels: {spec!r}")
        if not levels_list:
            raise ValueError("score question criteria/levels must be non-empty")
        if len(levels_list) > 10:
            raise Unsupported(f"score question has {len(levels_list)} levels (>10 limit)")
        return {
            "type": "score",
            "instructions": instructions,
            "criteria": levels_list,
        }, remap

    raise Unsupported(f"Unsupported Decision Index question type for herb-serve: {kind!r}")


def _remap_answer(answer: Any, score_remap: list[str] | None) -> Any:
    if not isinstance(answer, Mapping):
        return answer
    out = dict(answer)
    if out.get("type") == "noul" and "noul" not in out:
        probs = out.get("probabilities")
        if isinstance(probs, Mapping) and "true" in probs:
            out["noul"] = float(probs["true"])
    if score_remap is not None and isinstance(out.get("probabilities"), Mapping):
        raw_probs = out["probabilities"]
        remapped: dict[str, float] = {}
        for idx, orig_key in enumerate(score_remap):
            idx_key = str(idx)
            if idx_key in raw_probs:
                remapped[orig_key] = float(raw_probs[idx_key])
            elif orig_key in raw_probs:
                remapped[orig_key] = float(raw_probs[orig_key])
        if remapped:
            out["probabilities"] = remapped
    return out


class RustHerbClient:
    """Thread-safe persistent HTTP keep-alive client for Wave 7 `herb-serve`."""

    def __init__(
        self,
        base_url: str,
        *,
        model_id: str = DEFAULT_MODEL_ID,
        timeout_s: float = 120.0,
        max_workers: int = 8,
        max_questions_per_req: int = 16,
    ) -> None:
        parsed = urlparse(base_url.rstrip("/"))
        if parsed.scheme not in ("http", "https") or not parsed.hostname:
            raise ValueError(f"Invalid herb-serve base_url: {base_url!r}")
        self.base_url = base_url.rstrip("/")
        self.scheme = parsed.scheme
        self.host = parsed.hostname
        self.port = parsed.port or (443 if self.scheme == "https" else 80)
        self.prefix = parsed.path.rstrip("/")
        self.model_id = model_id
        self.timeout_s = float(timeout_s)
        self.max_workers = max(1, int(max_workers))
        self.max_questions_per_req = max(1, int(max_questions_per_req))
        self._tls = threading.local()
        self._conns_lock = threading.Lock()
        self._all_conns: list[http.client.HTTPConnection] = []
        self._stats_lock = threading.Lock()
        self.total_requests = 0
        self.total_infer_ms = 0.0
        self.last_infer_ms: float | None = None

    def _get_conn(self) -> http.client.HTTPConnection:
        conn: http.client.HTTPConnection | None = getattr(self._tls, "conn", None)
        if conn is None:
            if self.scheme == "https":
                conn = http.client.HTTPSConnection(self.host, self.port, timeout=self.timeout_s)
            else:
                conn = http.client.HTTPConnection(self.host, self.port, timeout=self.timeout_s)
            self._tls.conn = conn
            with self._conns_lock:
                self._all_conns.append(conn)
        return conn

    def _reset_conn(self) -> None:
        conn: http.client.HTTPConnection | None = getattr(self._tls, "conn", None)
        if conn is not None:
            try:
                conn.close()
            except Exception:
                pass
            self._tls.conn = None

    def _request_json(
        self,
        method: str,
        path: str,
        payload: Mapping[str, Any] | None = None,
    ) -> tuple[int, dict[str, Any] | str, float | None]:
        full_path = f"{self.prefix}{path}"
        body_bytes = (
            json.dumps(payload, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
            if payload is not None
            else None
        )
        headers = {"Connection": "keep-alive"}
        if body_bytes is not None:
            headers["Content-Type"] = "application/json"

        last_exc: Exception | None = None
        for attempt in range(2):
            conn = self._get_conn()
            try:
                conn.request(method, full_path, body=body_bytes, headers=headers)
                resp = conn.getresponse()
                raw = resp.read()
                infer_ms = parse_server_timing_infer_ms(resp.getheader("Server-Timing"))
                text = raw.decode("utf-8", errors="replace")
                if resp.status >= 400:
                    return resp.status, text, infer_ms
                return resp.status, json.loads(text), infer_ms
            except (http.client.HTTPException, OSError) as exc:
                last_exc = exc
                self._reset_conn()
                if attempt == 0:
                    continue
                raise RuntimeError(f"HTTP {method} {self.base_url}{path} failed: {exc}") from exc
        raise RuntimeError(f"HTTP {method} {self.base_url}{path} failed: {last_exc}")

    def health(self) -> dict[str, Any]:
        status, data, _ = self._request_json("GET", "/health")
        if status != 200 or not isinstance(data, dict):
            raise RuntimeError(f"GET /health failed (HTTP {status}): {data}")
        return data

    def predict(
        self,
        state: Any,
        questions: Mapping[str, Mapping[str, Any]],
        *,
        orders: int = 1,
        calibrate: bool = True,
        adapter: str | None = None,
    ) -> dict[str, Any]:
        formatted: dict[str, dict[str, Any]] = {}
        remaps: dict[str, list[str] | None] = {}
        for qid, qspec in questions.items():
            qkey = str(qid)
            q_payload, remap = format_systemone_question(qspec)
            formatted[qkey] = q_payload
            remaps[qkey] = remap

        norm_orders = max(1, int(orders))
        norm_calibrate = bool(calibrate)
        body: dict[str, Any] = {
            "model": self.model_id,
            "state": state,
            "questions": formatted,
            "orders": norm_orders,
            "calibrate": norm_calibrate,
        }
        if adapter:
            body["adapter"] = adapter

        # `/v1/systemone` is strict and ignores per-request `orders`/`calibrate` overrides;
        # route offline eval overrides (`orders != 1` or `calibrate=False`) to local `/v1/predict`.
        route = "/v1/systemone" if (norm_orders == 1 and norm_calibrate) else "/v1/predict"
        status, data, infer_ms = self._request_json("POST", route, body)
        if status != 200:
            body_text = data if isinstance(data, str) else json.dumps(data)
            if _is_overflow_http_error(status, body_text):
                raise Unsupported(f"herb-serve capacity overflow (HTTP {status}): {body_text[:300]}")
            raise RuntimeError(f"POST {route} failed (HTTP {status}): {body_text[:400]}")

        assert isinstance(data, dict)
        with self._stats_lock:
            self.total_requests += 1
            if infer_ms is not None:
                self.total_infer_ms += infer_ms
                self.last_infer_ms = infer_ms

        raw_answers = data.get("answers", {})
        answers: dict[str, Any] = {}
        for qkey in formatted:
            if qkey not in raw_answers:
                raise RuntimeError(f"herb-serve response missing answer key {qkey!r}")
            answers[qkey] = _remap_answer(raw_answers[qkey], remaps[qkey])
        return {
            "model": data.get("model", self.model_id),
            "answers": answers,
            "usage": data.get("usage"),
            "infer_ms": infer_ms,
        }

    def decide_batch(
        self,
        flat_reqs: Sequence[Mapping[str, Any]],
        *,
        orders: int = 1,
        batch_size: int = 64,
        calibrate: bool = True,
        adapter: str | None = None,
        max_workers: int | None = None,
    ) -> list[dict[str, Any]]:
        """Drop-in replacement for `HerbForDecisions.decide_batch` backed by `/v1/systemone`."""
        del batch_size  # Server-side dynamic batching + thread concurrency govern throughput.
        n = len(flat_reqs)
        if n == 0:
            return []

        # Group identical string states into multi-question requests (up to max_questions_per_req)
        # so multi-question states share a single HTTP roundtrip and server dispatch.
        groups: list[tuple[Any, list[tuple[int, Mapping[str, Any]]]]] = []
        state_bucket: dict[str, list[tuple[int, Mapping[str, Any]]]] = {}
        for idx, req in enumerate(flat_reqs):
            st = req.get("state", "")
            if isinstance(st, str):
                bucket = state_bucket.get(st)
                if bucket is None or len(bucket) >= self.max_questions_per_req:
                    bucket = []
                    state_bucket[st] = bucket
                    groups.append((st, bucket))
                bucket.append((idx, req))
            else:
                groups.append((st, [(idx, req)]))

        results: list[dict[str, Any] | None] = [None] * n

        def _run_group(group: tuple[Any, list[tuple[int, Mapping[str, Any]]]]) -> None:
            st, items = group
            qmap: dict[str, Mapping[str, Any]] = {}
            for local_i, (_, req) in enumerate(items):
                qmap[f"q{local_i}"] = req
            resp = self.predict(st, qmap, orders=orders, calibrate=calibrate, adapter=adapter)
            answers = resp["answers"]
            for local_i, (orig_idx, _) in enumerate(items):
                results[orig_idx] = answers[f"q{local_i}"]

        workers = min(
            max(1, int(max_workers if max_workers is not None else self.max_workers)),
            len(groups),
        )
        if workers <= 1:
            for grp in groups:
                _run_group(grp)
        else:
            with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
                futs = [pool.submit(_run_group, grp) for grp in groups]
                for fut in futs:
                    fut.result()

        return [r for r in results if r is not None]

    def close(self) -> None:
        with self._conns_lock:
            conns = list(self._all_conns)
            self._all_conns.clear()
        for conn in conns:
            try:
                conn.close()
            except Exception:
                pass

    def __enter__(self) -> "RustHerbClient":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()


def _pick_free_port(host: str = "127.0.0.1") -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind((host, 0))
        return int(s.getsockname()[1])


def resolve_herb_serve_binary(explicit: str | None = None) -> str:
    candidates: list[str] = []
    if explicit:
        candidates.append(explicit)
    env_bin = (os.environ.get("HERB_SERVE_BIN") or "").strip()
    if env_bin:
        candidates.append(env_bin)
    candidates.extend(DEFAULT_BINARY_CANDIDATES)
    for cand in candidates:
        p = Path(cand).expanduser()
        if p.is_file() and os.access(p, os.X_OK):
            return str(p)
    raise FileNotFoundError(
        f"Could not locate executable `herb-serve` binary (checked: {candidates}). "
        "Pass `binary_path=...` or set `HERB_SERVE_BIN`."
    )


@dataclass
class ManagedHerbServe:
    """Manages a local Wave 7 `herb-serve` subprocess for fast offline evaluation."""

    model_dir: str
    binary_path: str | None = None
    host: str = "127.0.0.1"
    port: int | None = None
    max_seq_len: int = DEFAULT_MAX_SEQ_LEN
    on_overflow: str = "error"
    default_orders: int = 1
    enable_cuda_graph: bool = True
    enable_native_fp8: bool = False
    warmup: bool = True
    startup_timeout_s: float = 180.0
    log_path: str | None = None

    def __post_init__(self) -> None:
        self._proc: subprocess.Popen[bytes] | None = None
        self._log_fh: Any | None = None
        self.base_url: str = ""
        self.health_info: dict[str, Any] = {}

    def start(self) -> str:
        if self._proc is not None:
            return self.base_url
        bin_path = resolve_herb_serve_binary(self.binary_path)
        port = self.port or _pick_free_port(self.host)
        self.port = port
        self.base_url = f"http://{self.host}:{port}"

        cmd = [
            bin_path,
            "--model-dir",
            str(Path(self.model_dir).expanduser()),
            "--host",
            self.host,
            "--port",
            str(port),
            "--max-seq-len",
            str(self.max_seq_len),
            "--on-overflow",
            str(self.on_overflow),
            "--default-orders",
            str(max(1, int(self.default_orders))),
            "--allow-any-model",
            "--batch-wait-us",
            "200",
        ]
        if self.enable_cuda_graph:
            cmd.append("--enable-cuda-graph")
        if self.enable_native_fp8:
            cmd.append("--enable-native-fp8")
        env = os.environ.copy()
        env["HERB_CUDA_GRAPH"] = "true" if self.enable_cuda_graph else "false"
        env["HERB_NATIVE_FP8_GEMM"] = "true" if self.enable_native_fp8 else "false"
        env["HERB_WARMUP"] = "true" if self.warmup else "false"
        env.setdefault("RUST_LOG", "warn,herb_serve=info")

        if self.log_path:
            Path(self.log_path).parent.mkdir(parents=True, exist_ok=True)
            self._log_fh = open(self.log_path, "wb")
            stdout_dst: Any = self._log_fh
            stderr_dst: Any = subprocess.STDOUT
        else:
            stdout_dst = subprocess.DEVNULL
            stderr_dst = subprocess.PIPE

        self._proc = subprocess.Popen(cmd, env=env, stdout=stdout_dst, stderr=stderr_dst)
        atexit.register(self.stop)

        deadline = time.monotonic() + float(self.startup_timeout_s)
        client = RustHerbClient(self.base_url, timeout_s=5.0)
        try:
            while time.monotonic() < deadline:
                rc = self._proc.poll()
                if rc is not None:
                    err_tail = ""
                    if self._proc.stderr is not None:
                        err_tail = self._proc.stderr.read().decode("utf-8", errors="replace")[-1200:]
                    elif self.log_path and Path(self.log_path).is_file():
                        err_tail = Path(self.log_path).read_text(errors="replace")[-1200:]
                    raise RuntimeError(
                        f"herb-serve exited early with code {rc} (cmd={cmd}):\n{err_tail}"
                    )
                try:
                    info = client.health()
                    if info.get("status") == "ok":
                        self.health_info = info
                        return self.base_url
                except Exception:
                    pass
                time.sleep(0.25)
            self.stop()
            raise TimeoutError(
                f"Timed out after {self.startup_timeout_s:.1f}s waiting for herb-serve at {self.base_url}/health"
            )
        finally:
            client.close()

    def stop(self) -> None:
        proc = self._proc
        self._proc = None
        if proc is not None and proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=10.0)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=5.0)
        if self._log_fh is not None:
            try:
                self._log_fh.close()
            except Exception:
                pass
            self._log_fh = None

    def __enter__(self) -> "ManagedHerbServe":
        self.start()
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.stop()


class RustHerbEngine(_BaseEngine):
    """Decision Index engine backed by Wave 7 Rust `herb-serve` (`/v1/systemone`)."""

    name = "herb-rs"
    latency = "Local Wave 7 Rust herb-serve /v1/systemone wall time (CUDA Graph + optional FP8)."

    def __init__(
        self,
        url: str | None = None,
        model: str = DEFAULT_MODEL_ID,
        binary_path: str | None = None,
        max_seq_len: int | None = None,
        orders: int = 1,
        calibrate: Any = True,
        enable_cuda_graph: Any = True,
        enable_native_fp8: Any = False,
        warmup: Any = True,
        timeout_s: float = 120.0,
        _client: RustHerbClient | None = None,
        **options: Any,
    ) -> None:
        super().__init__(**options)
        self.model_id = str(model)
        self.orders = max(1, int(orders))
        self.calibrate = _as_bool(calibrate, default=True)
        env_max_len = (os.environ.get("HERB_MAX_SEQ_LEN") or "").strip()
        self.max_seq_len = (
            int(max_seq_len)
            if max_seq_len is not None
            else (int(env_max_len) if env_max_len else DEFAULT_MAX_SEQ_LEN)
        )
        self.on_overflow = "error"
        self._server: ManagedHerbServe | None = None

        if _client is not None:
            self.client = _client
            health_info: dict[str, Any] = {}
        else:
            target_url = (url or os.environ.get("HERB_SERVE_URL") or "").strip()
            if not target_url:
                self._server = ManagedHerbServe(
                    model_dir=self.model_id,
                    binary_path=binary_path,
                    max_seq_len=self.max_seq_len,
                    on_overflow=self.on_overflow,
                    default_orders=self.orders,
                    enable_cuda_graph=_as_bool(enable_cuda_graph, default=True),
                    enable_native_fp8=_as_bool(enable_native_fp8, default=False),
                    warmup=_as_bool(warmup, default=True),
                )
                target_url = self._server.start()
                health_info = dict(self._server.health_info)
            else:
                self.client = RustHerbClient(
                    target_url,
                    model_id=self.model_id,
                    timeout_s=float(timeout_s),
                )
                health_info = self.client.health()
            if not hasattr(self, "client"):
                self.client = RustHerbClient(
                    target_url,
                    model_id=self.model_id,
                    timeout_s=float(timeout_s),
                )

        self.provenance = {
            "kind": "rust_herb_serve",
            "repo": self.model_id,
            "base_url": self.client.base_url,
            "max_seq_len": self.max_seq_len,
            "on_overflow": self.on_overflow,
            "orders": self.orders,
            "calibrate": self.calibrate,
            "cuda_graph": health_info.get("cuda_graph"),
            "native_fp8": health_info.get("native_fp8"),
            "device": health_info.get("device"),
        }

    def __call__(
        self,
        state: Any,
        questions: Mapping[str, Mapping[str, Any]],
    ) -> tuple[dict[str, Any], None]:
        resp = self.client.predict(
            state,
            questions,
            orders=self.orders,
            calibrate=self.calibrate,
        )
        return {"model": self.model_id, "answers": resp["answers"]}, None

    def close(self) -> None:
        self.client.close()
        if self._server is not None:
            self._server.stop()

    def __enter__(self) -> "RustHerbEngine":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()
