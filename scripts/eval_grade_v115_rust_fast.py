#!/usr/bin/env python3
"""Wave 7 Rust-backed Fast `grade_v115` Release-Gate Harness.

Drives `herb-serve` (`POST /v1/systemone`, Wave 7 CUDA Graph) as a drop-in
`decide_batch`-compatible backend for `scripts/grade_v115_candidate.py` so all
four `grade_v115` suites (`entity_other_v1` n=502, `ex418` 4-phrasing negation,
disjoint `H2` probe, and optional `--v11-val` / `--negation-noul`) execute in
seconds with `<= 0.01` score parity against PyTorch.

Usage:
  1. Against a running Wave 7 `herb-serve` endpoint:
     python scripts/eval_grade_v115_rust_fast.py \
       --url http://127.0.0.1:8090/v1/systemone \
       --model-name herb-380m --workers 8 --output-json /tmp/grade_fast.json
  2. Auto-spawning `herb-serve` locally (e.g. on `banana` / GPU node):
     python scripts/eval_grade_v115_rust_fast.py \
       --herb-serve-bin ./target/release/herb-serve \
       --candidate /path/to/herb-380m-v3 \
       --cuda-graph --workers 8 --output-json /tmp/grade_fast.json
"""

from __future__ import annotations

import argparse
import http.client
import json
import os
import socket
import subprocess
import sys
import threading
import time
import urllib.parse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Mapping, Sequence

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

import grade_v115_candidate as g115  # noqa: E402


DEFAULT_PARITY_TOL = 0.01


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _normalize_question_spec(req: Mapping[str, Any]) -> dict[str, Any]:
    """Convert a `decide_batch` flat-dict request into `/v1/systemone` question spec."""
    kind = str(req.get("kind", "choice")).lower()
    instructions = str(req.get("question", ""))
    options = req.get("options")

    if kind == "noul":
        return {"type": "noul", "instructions": instructions}

    if kind == "score":
        if isinstance(options, Mapping):
            # Preserve level ordering when provided as dict; API accepts list or map.
            return {"type": "score", "instructions": instructions, "criteria": options}
        return {"type": "score", "instructions": instructions, "criteria": list(options or [])}

    # "choice" in /v1/systemone requires a JSON object for `criteria`/`options`.
    if isinstance(options, Mapping):
        criteria = {str(k): v for k, v in options.items()}
    elif isinstance(options, (list, tuple)):
        criteria = {str(i): v for i, v in enumerate(options)}
    else:
        criteria = {}
    return {"type": "choice", "instructions": instructions, "options": criteria}


def build_systemone_payload(
    reqs: Sequence[Mapping[str, Any]],
    *,
    model_name: str,
    orders: int = 1,
    calibrate: bool = True,
    adapter: str | None = None,
) -> tuple[dict[str, Any], list[str]]:
    """Build one `/v1/systemone` payload for requests that share the same `state`."""
    if not reqs:
        raise ValueError("reqs must be non-empty")
    qids = [f"q{i}" for i in range(len(reqs))]
    questions = {qid: _normalize_question_spec(req) for qid, req in zip(qids, reqs)}
    payload: dict[str, Any] = {
        "model": model_name,
        "state": reqs[0].get("state"),
        "questions": questions,
        "orders": int(orders),
        "calibrate": bool(calibrate),
        "store": False,
    }
    if adapter:
        payload["adapter"] = adapter
    return payload, qids


def group_requests_by_state(
    flat_reqs: Sequence[Mapping[str, Any]],
    *,
    max_questions_per_req: int = 32,
) -> list[list[tuple[int, Mapping[str, Any]]]]:
    """Group requests with identical serialized `state` into multi-question batches."""
    buckets: dict[str, list[tuple[int, Mapping[str, Any]]]] = {}
    order_keys: list[str] = []
    for idx, req in enumerate(flat_reqs):
        state_key = json.dumps(req.get("state"), sort_keys=True, ensure_ascii=False)
        if state_key not in buckets:
            buckets[state_key] = []
            order_keys.append(state_key)
        buckets[state_key].append((idx, req))

    groups: list[list[tuple[int, Mapping[str, Any]]]] = []
    cap = max(1, int(max_questions_per_req))
    for key in order_keys:
        items = buckets[key]
        for start in range(0, len(items), cap):
            groups.append(items[start : start + cap])
    return groups


def _extract_answer_dict(ans: Mapping[str, Any], kind: str) -> dict[str, Any]:
    """Normalize `/v1/systemone` answer dict to `grade_v115_candidate.extract_pred_probs` shape."""
    if kind == "noul":
        if "noul" in ans:
            return {"noul": float(ans["noul"])}
        if isinstance(ans.get("probabilities"), Mapping) and "true" in ans["probabilities"]:
            return {"noul": float(ans["probabilities"]["true"])}
        raise KeyError(f"Missing 'noul' in systemone answer: {ans}")

    if isinstance(ans.get("probabilities"), Mapping):
        return {"probabilities": {str(k): float(v) for k, v in ans["probabilities"].items()}}
    raise KeyError(f"Missing 'probabilities' in systemone answer: {ans}")


class RustSystemOneBatchModel:
    """Drop-in `decide_batch`-compatible client backed by Wave 7 `herb-serve` `/v1/systemone`."""

    def __init__(
        self,
        url: str,
        *,
        model_name: str = "herb-150m",
        workers: int = 8,
        timeout_sec: float = 60.0,
        max_questions_per_req: int = 32,
        adapter: str | None = None,
    ) -> None:
        self.url = url.rstrip("/")
        parsed = urllib.parse.urlparse(self.url)
        if parsed.scheme not in ("http", "https") or not parsed.netloc:
            raise ValueError(f"Invalid /v1/systemone URL: {url!r}")
        self._scheme = parsed.scheme
        self._host = parsed.hostname or "127.0.0.1"
        self._port = parsed.port or (443 if self._scheme == "https" else 80)
        self._path = parsed.path or "/v1/systemone"
        if parsed.query:
            self._path = f"{self._path}?{parsed.query}"

        self.model_name = model_name
        self.workers = max(1, int(workers))
        self.timeout_sec = float(timeout_sec)
        self.max_questions_per_req = max(1, int(max_questions_per_req))
        self.adapter = adapter
        self._local = threading.local()
        self.total_http_requests = 0
        self.total_server_infer_ms = 0.0

    def _get_conn(self) -> http.client.HTTPConnection:
        conn = getattr(self._local, "conn", None)
        if conn is None:
            cls = http.client.HTTPSConnection if self._scheme == "https" else http.client.HTTPConnection
            conn = cls(self._host, self._port, timeout=self.timeout_sec)
            self._local.conn = conn
        return conn

    def _post_json(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        headers = {"Content-Type": "application/json", "Connection": "keep-alive"}
        last_err: Exception | None = None
        for attempt in range(2):
            conn = self._get_conn()
            try:
                conn.request("POST", self._path, body=body, headers=headers)
                resp = conn.getresponse()
                raw = resp.read()
                if resp.status >= 400:
                    raise RuntimeError(f"HTTP {resp.status} from {self.url}: {raw.decode('utf-8', 'replace')[:400]}")
                return json.loads(raw.decode("utf-8"))
            except (http.client.HTTPException, OSError, BrokenPipeError) as exc:
                last_err = exc
                try:
                    conn.close()
                except Exception:
                    pass
                self._local.conn = None
                if attempt == 1:
                    raise
        raise RuntimeError(f"Failed POST {self.url}: {last_err}")

    def _run_group(
        self,
        group: list[tuple[int, Mapping[str, Any]]],
        *,
        orders: int,
        calibrate: bool,
    ) -> list[tuple[int, dict[str, Any]]]:
        reqs = [req for _, req in group]
        payload, qids = build_systemone_payload(
            reqs,
            model_name=self.model_name,
            orders=orders,
            calibrate=calibrate,
            adapter=self.adapter,
        )
        data = self._post_json(payload)
        answers = data.get("answers")
        if not isinstance(answers, Mapping):
            raise RuntimeError(f"Missing 'answers' in /v1/systemone response: {data}")
        out: list[tuple[int, dict[str, Any]]] = []
        for (orig_idx, req), qid in zip(group, qids):
            if qid not in answers:
                raise RuntimeError(f"Missing answer {qid!r} in response")
            kind = str(req.get("kind", "choice")).lower()
            out.append((orig_idx, _extract_answer_dict(answers[qid], kind)))
        return out

    def decide_batch(
        self,
        flat_reqs: Sequence[Mapping[str, Any]],
        *,
        orders: int = 1,
        batch_size: int = 64,  # kept for signature parity with modeling_herb.py
        calibrate: bool = True,
    ) -> list[dict[str, Any]]:
        """Score `flat_reqs` concurrently via `/v1/systemone` and preserve input order."""
        del batch_size
        if not flat_reqs:
            return []

        groups = group_requests_by_state(flat_reqs, max_questions_per_req=self.max_questions_per_req)
        self.total_http_requests += len(groups)
        results: list[dict[str, Any] | None] = [None] * len(flat_reqs)

        if self.workers == 1 or len(groups) == 1:
            for grp in groups:
                for orig_idx, ans in self._run_group(grp, orders=orders, calibrate=calibrate):
                    results[orig_idx] = ans
        else:
            with ThreadPoolExecutor(max_workers=min(self.workers, len(groups))) as pool:
                futures = [
                    pool.submit(self._run_group, grp, orders=orders, calibrate=calibrate)
                    for grp in groups
                ]
                for fut in futures:
                    for orig_idx, ans in fut.result():
                        results[orig_idx] = ans

        if any(r is None for r in results):
            raise RuntimeError("Incomplete results from RustSystemOneBatchModel.decide_batch")
        return [r for r in results if r is not None]


def start_herb_serve(
    binary: Path,
    model_dir: Path,
    *,
    port: int,
    device: str = "cuda:0",
    dtype: str = "bf16",
    cuda_graph: bool = True,
    native_fp8: bool = False,
    warmup: bool = True,
    timeout_sec: float = 120.0,
) -> tuple[subprocess.Popen[str], float]:
    """Spawn `herb-serve` with Wave 7 flags and wait for `/health` == 200."""
    env = os.environ.copy()
    env["HERB_CUDA_GRAPH"] = "true" if cuda_graph else "false"
    env["HERB_NATIVE_FP8_GEMM"] = "true" if native_fp8 else "false"
    env["HERB_WARMUP"] = "true" if warmup else "false"
    cmd = [
        str(binary),
        "--model-dir",
        str(model_dir),
        "--device",
        device,
        "--dtype",
        dtype,
        "--port",
        str(port),
    ]
    t0 = time.perf_counter()
    proc = subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    deadline = t0 + timeout_sec
    while time.perf_counter() < deadline:
        if proc.poll() is not None:
            out = proc.stdout.read() if proc.stdout else ""
            raise RuntimeError(f"herb-serve exited early ({proc.returncode}): {out[-800:]}")
        try:
            conn = http.client.HTTPConnection("127.0.0.1", port, timeout=2.0)
            conn.request("GET", "/health")
            resp = conn.getresponse()
            body = resp.read()
            conn.close()
            if resp.status == 200 and b'"ok"' in body:
                return proc, round((time.perf_counter() - t0) * 1000.0, 2)
        except Exception:
            pass
        time.sleep(0.25)
    proc.terminate()
    raise TimeoutError(f"Timed out waiting for herb-serve /health on port {port}")


def check_score_parity(
    rust_model: RustSystemOneBatchModel,
    pytorch_model: Any,
    rows: Sequence[g115.ParsedQuestionRow],
    *,
    orders: int = 1,
    tol: float = DEFAULT_PARITY_TOL,
) -> dict[str, Any]:
    """Compare normalized probability vectors between Wave 7 Rust and PyTorch."""
    if not rows:
        return {"n_rows": 0, "max_abs_diff": 0.0, "tol": tol, "passed": True}
    rust_probs = g115.predict_rows(rust_model, rows, orders=orders, calibrate=True)
    pt_probs = g115.predict_rows(pytorch_model, rows, orders=orders, calibrate=True)
    max_diff = 0.0
    for rp, pp in zip(rust_probs, pt_probs):
        for a, b in zip(rp, pp):
            max_diff = max(max_diff, abs(float(a) - float(b)))
    return {
        "n_rows": len(rows),
        "max_abs_diff": round(max_diff, 6),
        "tol": float(tol),
        "passed": max_diff <= float(tol),
    }


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Wave 7 Rust-backed fast grade_v115 runner.")
    ap.add_argument("--url", help="Existing /v1/systemone URL (skips spawning herb-serve).")
    ap.add_argument("--herb-serve-bin", type=Path, help="Path to Wave 7 herb-serve binary.")
    ap.add_argument("--candidate", help="Model directory or HF repo for herb-serve / parity.")
    ap.add_argument("--model-name", default="herb-380m", help="Model name field for /v1/systemone.")
    ap.add_argument("--adapter", help="Optional adapter name to pass in /v1/systemone.")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--dtype", default="bf16", choices=("bf16", "fp16", "fp32"))
    ap.add_argument("--cuda-graph", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--native-fp8", action=argparse.BooleanOptionalAction, default=False)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--max-questions-per-req", type=int, default=32)
    ap.add_argument("--entity-other-sealed", type=Path, default=Path(g115.DEFAULT_ENTITY_OTHER_SEALED).expanduser())
    ap.add_argument("--stage3-ready-dir", type=Path, default=Path(g115.DEFAULT_STAGE3_READY_DIR).expanduser())
    ap.add_argument("--h2-files", default=g115.DEFAULT_H2_FILES)
    ap.add_argument("--h2-holdout-seed", type=int, default=9115)
    ap.add_argument("--h2-holdout-per-file", type=int, default=300)
    ap.add_argument("--skip-h2", action="store_true")
    ap.add_argument("--v11-val", type=Path)
    ap.add_argument("--negation-noul", type=Path)
    ap.add_argument("--incumbent-json", type=Path, help="Optional incumbent metrics JSON for gate diff.")
    ap.add_argument("--parity-pytorch", action="store_true", help="Also run PyTorch parity check on first 24 rows.")
    ap.add_argument("--parity-rows", type=int, default=24)
    ap.add_argument("--parity-tol", type=float, default=DEFAULT_PARITY_TOL)
    ap.add_argument("--output-json", type=Path)
    return ap.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    proc: subprocess.Popen[str] | None = None
    cold_ms: float | None = None
    url = args.url

    try:
        if not url:
            if not args.herb_serve_bin or not args.candidate:
                raise ValueError("Provide either --url or both --herb-serve-bin and --candidate")
            port = _free_port()
            proc, cold_ms = start_herb_serve(
                args.herb_serve_bin,
                Path(args.candidate).expanduser(),
                port=port,
                device=args.device,
                dtype=args.dtype,
                cuda_graph=args.cuda_graph,
                native_fp8=args.native_fp8,
            )
            url = f"http://127.0.0.1:{port}/v1/systemone"

        rust_model = RustSystemOneBatchModel(
            url,
            model_name=args.model_name,
            workers=args.workers,
            max_questions_per_req=args.max_questions_per_req,
            adapter=args.adapter,
        )

        entity_rows = (
            g115.load_dataset_rows(args.entity_other_sealed)
            if args.entity_other_sealed.exists()
            else None
        )
        h2_files = [f.strip() for f in args.h2_files.split(",") if f.strip()]

        t0 = time.perf_counter()
        candidate_metrics = g115.grade_single_model(
            rust_model,
            entity_other_rows=entity_rows,
            stage3_ready_dir=args.stage3_ready_dir,
            h2_files=h2_files,
            h2_holdout_seed=args.h2_holdout_seed,
            h2_holdout_per_file=args.h2_holdout_per_file,
            skip_h2=args.skip_h2,
            v11_val_path=args.v11_val,
            negation_noul_path=args.negation_noul,
            batch_size=args.max_questions_per_req,
        )
        elapsed_sec = round(time.perf_counter() - t0, 2)

        parity_report: dict[str, Any] | None = None
        if args.parity_pytorch:
            if not args.candidate:
                raise ValueError("--parity-pytorch requires --candidate")
            pt_model = g115.load_herb_model(args.candidate, device="cuda")
            try:
                slice_rows = (entity_rows or [])[: args.parity_rows]
                parity_report = check_score_parity(
                    rust_model, pt_model, slice_rows, orders=1, tol=args.parity_tol
                )
            finally:
                g115.unload_herb_model(pt_model)

        incumbent_metrics = None
        if args.incumbent_json and args.incumbent_json.exists():
            incumbent_metrics = json.loads(args.incumbent_json.read_text(encoding="utf-8"))

        gate_summary = g115.evaluate_v115_gates(candidate_metrics, incumbent_metrics)
        out_payload = {
            "backend": "wave7_rust_systemone",
            "url": url,
            "model_name": args.model_name,
            "cold_start_ms": cold_ms,
            "elapsed_sec": elapsed_sec,
            "http_requests": rust_model.total_http_requests,
            "candidate_metrics": candidate_metrics,
            "gate_summary": gate_summary,
            "parity": parity_report,
        }

        if args.output_json:
            args.output_json.parent.mkdir(parents=True, exist_ok=True)
            args.output_json.write_text(json.dumps(out_payload, indent=2) + "\n", encoding="utf-8")

        print(
            json.dumps(
                {
                    "elapsed_sec": elapsed_sec,
                    "http_requests": rust_model.total_http_requests,
                    "ex418_unpaid": candidate_metrics["ex418"]["unpaid_p_true"],
                    "gate_verdict": gate_summary.get("verdict"),
                    "parity": parity_report,
                },
                indent=2,
            )
        )
        if parity_report is not None and not parity_report["passed"]:
            return 2
        return 0
    finally:
        if proc is not None:
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()


if __name__ == "__main__":
    raise SystemExit(main())
