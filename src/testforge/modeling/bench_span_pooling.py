"""3-way GB10 / CUDA / CPU benchmark for Dense Mask vs `cumsum` vs Direct Span-Only pooling."""

from __future__ import annotations

import argparse
import gc
import json
import statistics
import time
from dataclasses import dataclass
from typing import Any

import torch

from testforge.modeling.heads import _pool_spans


@dataclass(frozen=True)
class SpanPoolWorkload:
    name: str
    batch_size: int
    seq_len: int
    num_questions: int
    num_options: int
    hidden_size: int
    span_len: int


DEFAULT_WORKLOADS: tuple[SpanPoolWorkload, ...] = (
    SpanPoolWorkload("short_q1", batch_size=16, seq_len=512, num_questions=1, num_options=4, hidden_size=768, span_len=12),
    SpanPoolWorkload("short_q16", batch_size=4, seq_len=1024, num_questions=16, num_options=4, hidden_size=768, span_len=12),
    SpanPoolWorkload("long32k_q1", batch_size=1, seq_len=32768, num_questions=1, num_options=8, hidden_size=768, span_len=24),
    SpanPoolWorkload("long32k_toolret32", batch_size=1, seq_len=32768, num_questions=32, num_options=2, hidden_size=768, span_len=120),
    SpanPoolWorkload("med8k_q32", batch_size=2, seq_len=8192, num_questions=32, num_options=4, hidden_size=768, span_len=24),
)


def make_synthetic_spans(wl: SpanPoolWorkload, device: torch.device) -> torch.Tensor:
    """Places disjoint `[start, end)` spans across the tail of `[B, L]` with last slot padded `(0, 0)` on Q>1."""
    b_sz, seq_len, n_q, n_o, s_len = wl.batch_size, wl.seq_len, wl.num_questions, wl.num_options, wl.span_len
    n_slots = 1 + n_o
    spans = torch.zeros((b_sz, n_q, n_slots, 2), dtype=torch.long)
    total_needed = n_q * n_slots * s_len
    offset = max(0, seq_len - total_needed)
    cur = offset
    for q in range(n_q):
        for m in range(n_slots):
            # Leave final option slot empty on multi-question menus to exercise empty-span masking
            if n_q > 1 and m == n_slots - 1 and q == n_q - 1:
                continue
            if cur + s_len <= seq_len:
                spans[:, q, m, 0] = cur
                spans[:, q, m, 1] = cur + s_len
                cur += s_len
    return spans.to(device)


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps":
        torch.mps.synchronize()


def _bench_one_mode(
    wl: SpanPoolWorkload,
    mode: str,
    base_h: torch.Tensor,
    spans: torch.Tensor,
    g_out: torch.Tensor,
    *,
    warmup: int = 3,
    iters: int = 10,
) -> dict[str, Any]:
    device = base_h.device
    fwd_ms: list[float] = []
    bwd_ms: list[float] = []
    last_out: torch.Tensor | None = None
    last_grad: torch.Tensor | None = None

    try:
        for _ in range(warmup):
            h = base_h.detach().clone().requires_grad_(True)
            out = _pool_spans(h, spans, mode=mode)
            loss = (out * g_out).sum()
            loss.backward()
            _sync(device)

        if device.type == "cuda":
            gc.collect()
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(device)
            base_alloc = torch.cuda.memory_allocated(device)
        else:
            base_alloc = 0

        peak_bytes = 0
        for _ in range(iters):
            h = base_h.detach().clone().requires_grad_(True)
            _sync(device)
            t0 = time.perf_counter()
            out = _pool_spans(h, spans, mode=mode)
            _sync(device)
            t1 = time.perf_counter()

            loss = (out * g_out).sum()
            _sync(device)
            t2 = time.perf_counter()
            loss.backward()
            _sync(device)
            t3 = time.perf_counter()

            fwd_ms.append((t1 - t0) * 1000.0)
            bwd_ms.append((t3 - t2) * 1000.0)
            last_out = out.detach()
            last_grad = h.grad.detach() if h.grad is not None else None
            if device.type == "cuda":
                peak_bytes = max(peak_bytes, int(torch.cuda.max_memory_allocated(device)))

        return {
            "status": "ok",
            "mode": mode,
            "fwd_median_ms": round(float(statistics.median(fwd_ms)), 4),
            "bwd_median_ms": round(float(statistics.median(bwd_ms)), 4),
            "total_median_ms": round(float(statistics.median([f + b for f, b in zip(fwd_ms, bwd_ms)])), 4),
            "peak_alloc_mb": round(peak_bytes / (1024.0 * 1024.0), 2),
            "delta_peak_mb": round(max(0, peak_bytes - base_alloc) / (1024.0 * 1024.0), 2),
            "_out": last_out,
            "_grad": last_grad,
        }
    except RuntimeError as exc:
        if "out of memory" in str(exc).lower():
            if device.type == "cuda":
                torch.cuda.empty_cache()
            return {"status": "oom", "mode": mode, "error": str(exc)[:200]}
        raise


def run_span_pooling_benchmark(
    *,
    device_str: str = "auto",
    dtype_str: str = "auto",
    warmup: int = 3,
    iters: int = 10,
    workloads: tuple[SpanPoolWorkload, ...] = DEFAULT_WORKLOADS,
) -> dict[str, Any]:
    if device_str == "auto":
        if torch.cuda.is_available():
            device = torch.device("cuda")
        elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            device = torch.device("mps")
        else:
            device = torch.device("cpu")
    else:
        device = torch.device(device_str)

    if dtype_str == "auto":
        dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    else:
        dtype = getattr(torch, dtype_str)

    torch.manual_seed(42)
    results: list[dict[str, Any]] = []

    for wl in workloads:
        base_h = torch.randn((wl.batch_size, wl.seq_len, wl.hidden_size), device=device, dtype=dtype)
        spans = make_synthetic_spans(wl, device)
        active_tok = int((spans[..., 1] - spans[..., 0]).clamp_min(0).sum().item())
        total_tok = wl.batch_size * wl.seq_len
        g_out = torch.randn(
            (wl.batch_size, wl.num_questions, 1 + wl.num_options, wl.hidden_size),
            device=device,
            dtype=torch.float32,
        )

        ref = _bench_one_mode(wl, "dense", base_h, spans, g_out, warmup=warmup, iters=iters)
        ref_out = ref.pop("_out", None)
        ref_grad = ref.pop("_grad", None)

        mode_rows: dict[str, Any] = {"dense": ref}
        for mode in ("cumsum", "direct"):
            res = _bench_one_mode(wl, mode, base_h, spans, g_out, warmup=warmup, iters=iters)
            out_t = res.pop("_out", None)
            grad_t = res.pop("_grad", None)
            if ref.get("status") == "ok" and res.get("status") == "ok" and out_t is not None and ref_out is not None:
                res["max_abs_fwd_diff_vs_dense"] = float((out_t.float() - ref_out.float()).abs().max().item())
                if grad_t is not None and ref_grad is not None:
                    res["max_abs_grad_diff_vs_dense"] = float((grad_t.float() - ref_grad.float()).abs().max().item())
            mode_rows[mode] = res

        del base_h, spans, g_out, ref_out, ref_grad
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

        results.append(
            {
                "workload": wl.name,
                "shape": {
                    "B": wl.batch_size,
                    "L": wl.seq_len,
                    "Q": wl.num_questions,
                    "O": wl.num_options,
                    "H": wl.hidden_size,
                    "span_len": wl.span_len,
                    "active_span_tokens": active_tok,
                    "active_frac": round(active_tok / max(1, total_tok), 5),
                },
                "modes": mode_rows,
            }
        )

    return {
        "device": str(device),
        "device_name": torch.cuda.get_device_name(device) if device.type == "cuda" else str(device),
        "hidden_dtype": str(dtype),
        "workloads": results,
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="3-Way Span Pooling Benchmark (Dense vs Cumsum vs Direct)")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--dtype", default="auto")
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--iters", type=int, default=10)
    args = parser.parse_args(argv)
    report = run_span_pooling_benchmark(
        device_str=args.device,
        dtype_str=args.dtype,
        warmup=args.warmup,
        iters=args.iters,
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
