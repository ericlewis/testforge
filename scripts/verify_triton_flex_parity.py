#!/usr/bin/env python3
"""Reusable Triton / FlexAttention vs Eager SDPA parity & kernel-trace verification harness (HER-30 Stage 1C).

Verifies:
1. Runtime JIT readiness (`Python.h`, `gcc`, `TRITON_CACHE_DIR`, `TORCHINDUCTOR_CACHE_DIR`).
2. Forward + backward/gradient + AdamW optimizer-step parity between eager SDPA and
   `FlexAttention` with bidirectional sliding-window + packed-boundary masks.
3. Pure FP32 baseline vs BF16 autocast with FP32 master-state precision comparison.
4. PyTorch profiler kernel-name trace confirming sparse FlexAttention/Triton kernels vs dense SDPA.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import sysconfig
from contextlib import nullcontext
from pathlib import Path
from typing import Any

import numpy as np

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    _HAS_TORCH = True
except ImportError:  # pragma: no cover - CPU hub / non-GPU CI runners
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]
    F = None  # type: ignore[assignment]
    _HAS_TORCH = False


def check_triton_jit_environment() -> dict[str, Any]:
    """Verify `Python.h`, C compiler, and persistent Triton/Inductor cache dirs."""
    inc = sysconfig.get_path("include") or ""
    py_h_candidates = [Path(inc) / "Python.h"] if inc else []
    py_h_candidates.append(Path(f"/usr/include/python{sys.version_info.major}.{sys.version_info.minor}/Python.h"))
    py_h_path = next((str(p) for p in py_h_candidates if p.is_file()), None)
    gcc_path = shutil.which("gcc") or shutil.which("cc")
    return {
        "python_version": sys.version.split()[0],
        "include_dir": inc,
        "python_h_exists": py_h_path is not None,
        "python_h_path": py_h_path,
        "gcc_path": gcc_path,
        "triton_cache_dir": os.environ.get("TRITON_CACHE_DIR", ""),
        "torchinductor_cache_dir": os.environ.get("TORCHINDUCTOR_CACHE_DIR", ""),
        "jit_ready": bool(py_h_path and gcc_path),
    }


def build_bidirectional_window_mask_np(
    valid_mask: np.ndarray,
    doc_ids: np.ndarray,
    window_radius: int,
) -> np.ndarray:
    """Build exact `(B, L, L)` boolean bidirectional sliding-window + packed-boundary attention mask.

    Contract (mirrors `TypedDecisionModel._make_flex_local_mod` + packed sequence boundaries):
    - A valid query `q` attends to valid key `k` iff `doc_ids[b, q] == doc_ids[b, k]` AND `|q - k| <= window_radius`.
    - An invalid/padding query (`~valid_mask[b, q]`) attends strictly to self (`q == k`) so softmax rows stay finite.
    """
    valid = np.asarray(valid_mask, dtype=bool)
    docs = np.asarray(doc_ids, dtype=np.int64)
    if valid.shape != docs.shape or valid.ndim != 2:
        raise ValueError(f"Expected matching 2D (B, L) shapes, got {valid.shape} vs {docs.shape}")
    rad = int(window_radius)
    if rad < 0:
        raise ValueError(f"window_radius must be >= 0, got {window_radius}")

    b_sz, seq_len = valid.shape
    idx = np.arange(seq_len, dtype=np.int64)
    dist_ok = np.abs(idx[None, :, None] - idx[None, None, :]) <= rad
    same_doc = docs[:, :, None] == docs[:, None, :]
    valid_pairs = valid[:, :, None] & valid[:, None, :]
    self_eye = np.eye(seq_len, dtype=bool)[None, :, :]
    pad_self = (~valid[:, :, None]) & self_eye
    return (valid_pairs & same_doc & dist_ok) | pad_self


def compare_arrays(name: str, a: np.ndarray, b: np.ndarray) -> dict[str, float | str]:
    """Compute max-abs and relative-L2 numerical divergence metrics between two tensors."""
    arr_a = np.asarray(a, dtype=np.float64)
    arr_b = np.asarray(b, dtype=np.float64)
    if arr_a.shape != arr_b.shape:
        raise ValueError(f"{name} shape mismatch: {arr_a.shape} vs {arr_b.shape}")
    diff = arr_a - arr_b
    max_abs = float(np.max(np.abs(diff))) if diff.size else 0.0
    l2_diff = float(np.linalg.norm(diff))
    l2_ref = float(np.linalg.norm(arr_a))
    rel_l2 = l2_diff / max(l2_ref, 1e-12)
    return {"name": name, "max_abs_diff": max_abs, "rel_l2": rel_l2}


def _softmax_np(x: np.ndarray, axis: int = -1) -> np.ndarray:
    m = np.max(x, axis=axis, keepdims=True)
    e = np.exp(x - m)
    return e / np.sum(e, axis=axis, keepdims=True)


def run_numpy_bidirectional_step(
    x: np.ndarray,
    wq: np.ndarray,
    wk: np.ndarray,
    wv: np.ndarray,
    wo: np.ndarray,
    mask: np.ndarray,
    *,
    num_heads: int = 2,
    lr: float = 1e-2,
    bf16_autocast_sim: bool = False,
) -> dict[str, Any]:
    """Deterministic NumPy reference forward+backward+SGD/AdamW-style update for CPU parity checks."""
    b_sz, seq_len, hidden = x.shape
    head_dim = hidden // num_heads

    def _round_bf16(arr: np.ndarray) -> np.ndarray:
        if not bf16_autocast_sim:
            return arr.astype(np.float32)
        # Simulate IEEE-like bfloat16 mantissa truncation (upper 16 bits of float32)
        u32 = arr.astype(np.float32).view(np.uint32)
        rounded = (u32 & np.uint32(0xFFFF0000)).view(np.float32)
        return rounded.astype(np.float32)

    xf = _round_bf16(x)
    wqf, wkf, wvf, wof = (_round_bf16(w) for w in (wq, wk, wv, wo))

    q = (xf @ wqf).reshape(b_sz, seq_len, num_heads, head_dim).transpose(0, 2, 1, 3)
    k = (xf @ wkf).reshape(b_sz, seq_len, num_heads, head_dim).transpose(0, 2, 1, 3)
    v = (xf @ wvf).reshape(b_sz, seq_len, num_heads, head_dim).transpose(0, 2, 1, 3)

    scale = 1.0 / np.sqrt(float(head_dim))
    scores = np.matmul(q, np.swapaxes(k, -1, -2)) * scale
    scores = np.where(mask[:, None, :, :], scores, np.float32(-1e9))
    probs = _softmax_np(scores.astype(np.float32), axis=-1)
    if bf16_autocast_sim:
        probs = _round_bf16(probs)

    ctx = np.matmul(probs, v).transpose(0, 2, 1, 3).reshape(b_sz, seq_len, hidden)
    out = ctx @ wof
    loss = float(0.5 * np.mean(out.astype(np.float64) ** 2))

    # Exact backward in float32 master precision
    d_out = out.astype(np.float32) / float(out.size)
    d_wo = ctx.reshape(-1, hidden).T @ d_out.reshape(-1, hidden)
    d_ctx = (d_out @ wof.T).reshape(b_sz, seq_len, num_heads, head_dim).transpose(0, 2, 1, 3)

    d_v = np.matmul(np.swapaxes(probs, -1, -2), d_ctx)
    d_probs = np.matmul(d_ctx, np.swapaxes(v, -1, -2))
    dot = np.sum(d_probs * probs, axis=-1, keepdims=True)
    d_scores = probs * (d_probs - dot)
    d_scores = np.where(mask[:, None, :, :], d_scores, np.float32(0.0)) * scale

    d_q = np.matmul(d_scores, k)
    d_k = np.matmul(np.swapaxes(d_scores, -1, -2), q)

    d_wq = xf.reshape(-1, hidden).T @ d_q.transpose(0, 2, 1, 3).reshape(-1, hidden)
    d_wk = xf.reshape(-1, hidden).T @ d_k.transpose(0, 2, 1, 3).reshape(-1, hidden)
    d_wv = xf.reshape(-1, hidden).T @ d_v.transpose(0, 2, 1, 3).reshape(-1, hidden)

    updated = {
        "wq": (wq.astype(np.float32) - lr * d_wq),
        "wk": (wk.astype(np.float32) - lr * d_wk),
        "wv": (wv.astype(np.float32) - lr * d_wv),
        "wo": (wo.astype(np.float32) - lr * d_wo),
    }
    return {
        "loss": loss,
        "output": out.astype(np.float32),
        "grads": {"wq": d_wq, "wk": d_wk, "wv": d_wv, "wo": d_wo},
        "updated_weights": updated,
    }


def analyze_profiler_trace(kernel_names: list[str]) -> dict[str, Any]:
    """Inspect PyTorch profiler operator/kernel names to distinguish sparse FlexAttention vs dense SDPA."""
    cleaned = [str(k) for k in kernel_names if str(k).strip()]
    sparse_hits = sorted(
        {
            k
            for k in cleaned
            if any(tok in k.lower() for tok in ("flex_attention", "triton", "block_mask", "inductor"))
        }
    )
    dense_hits = sorted(
        {
            k
            for k in cleaned
            if any(
                tok in k.lower()
                for tok in (
                    "scaled_dot_product_attention",
                    "flash_fwd",
                    "flash_bwd",
                    "fmha",
                    "mem_efficient_attention",
                    "sdpa",
                )
            )
        }
    )
    eager_matmul_hits = sorted({k for k in cleaned if any(tok in k.lower() for tok in ("aten::bmm", "aten::matmul", "gemm"))})
    return {
        "total_events": len(cleaned),
        "sparse_flex_kernels": sparse_hits,
        "dense_sdpa_kernels": dense_hits,
        "eager_matmul_kernels": eager_matmul_hits,
        "has_sparse_execution": len(sparse_hits) > 0,
        "has_dense_execution": len(dense_hits) > 0 or len(eager_matmul_hits) > 0,
        "distinct_sparse_vs_dense": set(sparse_hits) != set(dense_hits) and len(sparse_hits) > 0,
    }


def run_torch_parity_suite(
    *,
    device_str: str = "auto",
    seq_len: int = 256,
    batch_size: int = 2,
    hidden_size: int = 128,
    num_heads: int = 4,
    window_radius: int = 32,
    steps: int = 3,
    tol_eager_vs_flex_out: float = 2e-4,
    tol_eager_vs_flex_grad: float = 5e-4,
    tol_bf16_vs_fp32_weight: float = 5e-3,
) -> dict[str, Any]:
    """Execute live PyTorch forward/backward/optimizer parity, FP32 vs BF16+FP32 master, and profiler trace."""
    if not _HAS_TORCH:
        raise RuntimeError("PyTorch is not installed in this Python environment.")

    if device_str == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(device_str)

    torch.manual_seed(42)
    head_dim = hidden_size // num_heads

    class _TinyBidirectionalAttn(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.q_proj = nn.Linear(hidden_size, hidden_size, bias=False)
            self.k_proj = nn.Linear(hidden_size, hidden_size, bias=False)
            self.v_proj = nn.Linear(hidden_size, hidden_size, bias=False)
            self.o_proj = nn.Linear(hidden_size, hidden_size, bias=False)

        def forward_eager(self, x: torch.Tensor, bool_mask: torch.Tensor) -> torch.Tensor:
            b, l, _ = x.shape
            q = self.q_proj(x).view(b, l, num_heads, head_dim).transpose(1, 2)
            k = self.k_proj(x).view(b, l, num_heads, head_dim).transpose(1, 2)
            v = self.v_proj(x).view(b, l, num_heads, head_dim).transpose(1, 2)
            attn_bias = torch.zeros((b, 1, l, l), device=x.device, dtype=q.dtype)
            attn_bias = attn_bias.masked_fill(~bool_mask[:, None, :, :], float("-inf"))
            out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_bias, is_causal=False)
            return self.o_proj(out.transpose(1, 2).contiguous().view(b, l, hidden_size))

        def forward_flex(self, x: torch.Tensor, block_mask: Any) -> torch.Tensor:
            from torch.nn.attention.flex_attention import flex_attention

            b, l, _ = x.shape
            q = self.q_proj(x).view(b, l, num_heads, head_dim).transpose(1, 2)
            k = self.k_proj(x).view(b, l, num_heads, head_dim).transpose(1, 2)
            v = self.v_proj(x).view(b, l, num_heads, head_dim).transpose(1, 2)
            out = flex_attention(q, k, v, block_mask=block_mask)
            return self.o_proj(out.transpose(1, 2).contiguous().view(b, l, hidden_size))

    # Construct packed sequences with padding tail + boundary inside batch
    valid_np = np.ones((batch_size, seq_len), dtype=bool)
    docs_np = np.zeros((batch_size, seq_len), dtype=np.int64)
    split = max(8, seq_len // 2)
    docs_np[:, split:] = 1
    if seq_len >= 16:
        valid_np[0, -8:] = False
        valid_np[1, split - 4 : split] = False

    mask_np = build_bidirectional_window_mask_np(valid_np, docs_np, window_radius)
    bool_mask = torch.from_numpy(mask_np).to(device)
    valid_t = torch.from_numpy(valid_np).to(device)
    docs_t = torch.from_numpy(docs_np).to(device)

    from torch.nn.attention.flex_attention import create_block_mask

    def _packed_local_mod(b: torch.Tensor, _h: torch.Tensor, q_idx: torch.Tensor, kv_idx: torch.Tensor) -> torch.Tensor:
        return (
            valid_t[b, q_idx]
            & valid_t[b, kv_idx]
            & (docs_t[b, q_idx] == docs_t[b, kv_idx])
            & ((q_idx - kv_idx).abs() <= window_radius)
        ) | ((~valid_t[b, q_idx]) & (q_idx == kv_idx))

    block_mask = create_block_mask(
        _packed_local_mod,
        B=batch_size,
        H=None,
        Q_LEN=seq_len,
        KV_LEN=seq_len,
        device=device,
    )

    x_in = torch.randn(batch_size, seq_len, hidden_size, device=device, dtype=torch.float32)
    target = torch.randn(batch_size, seq_len, hidden_size, device=device, dtype=torch.float32)

    # 1. Eager SDPA vs FlexAttention: forward + backward + AdamW optimizer update parity (FP32)
    m_eager = _TinyBidirectionalAttn().to(device)
    m_flex = _TinyBidirectionalAttn().to(device)
    m_flex.load_state_dict(m_eager.state_dict())

    opt_eager = torch.optim.AdamW(m_eager.parameters(), lr=1e-3, weight_decay=0.01)
    opt_flex = torch.optim.AdamW(m_flex.parameters(), lr=1e-3, weight_decay=0.01)

    out_e = m_eager.forward_eager(x_in, bool_mask)
    loss_e = F.mse_loss(out_e * valid_t.unsqueeze(-1), target * valid_t.unsqueeze(-1))
    opt_eager.zero_grad()
    loss_e.backward()

    out_f = m_flex.forward_flex(x_in, block_mask)
    loss_f = F.mse_loss(out_f * valid_t.unsqueeze(-1), target * valid_t.unsqueeze(-1))
    opt_flex.zero_grad()
    loss_f.backward()

    fwd_diff = compare_arrays("eager_vs_flex_output", out_e.detach().cpu().numpy(), out_f.detach().cpu().numpy())
    grad_diffs = [
        compare_arrays(f"grad.{n}", p_e.grad.detach().cpu().numpy(), p_f.grad.detach().cpu().numpy())
        for (n, p_e), (_, p_f) in zip(m_eager.named_parameters(), m_flex.named_parameters())
    ]

    opt_eager.step()
    opt_flex.step()
    weight_diffs = [
        compare_arrays(f"updated.{n}", p_e.detach().cpu().numpy(), p_f.detach().cpu().numpy())
        for (n, p_e), (_, p_f) in zip(m_eager.named_parameters(), m_flex.named_parameters())
    ]

    # 2. Pure FP32 baseline vs BF16 autocast + FP32 master parameters/optimizer state
    m_fp32 = _TinyBidirectionalAttn().to(device)
    m_bf16 = _TinyBidirectionalAttn().to(device)
    m_bf16.load_state_dict(m_fp32.state_dict())
    opt_fp32 = torch.optim.AdamW(m_fp32.parameters(), lr=1e-3)
    opt_bf16 = torch.optim.AdamW(m_bf16.parameters(), lr=1e-3)  # FP32 master weights + FP32 moments

    amp_ctx = (
        torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16)
        if device.type == "cuda"
        else torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16)
    )
    for step_idx in range(steps):
        torch.manual_seed(100 + step_idx)
        sx = torch.randn(batch_size, seq_len, hidden_size, device=device, dtype=torch.float32)
        st = torch.randn(batch_size, seq_len, hidden_size, device=device, dtype=torch.float32)

        opt_fp32.zero_grad()
        l32 = F.mse_loss(m_fp32.forward_eager(sx, bool_mask), st)
        l32.backward()
        opt_fp32.step()

        opt_bf16.zero_grad()
        with amp_ctx:
            o16 = m_bf16.forward_flex(sx, block_mask)
            l16 = F.mse_loss(o16.float(), st)
        l16.backward()
        opt_bf16.step()

    bf16_weight_diffs = [
        compare_arrays(f"fp32_vs_bf16.{n}", p32.detach().cpu().numpy(), p16.detach().cpu().numpy())
        for (n, p32), (_, p16) in zip(m_fp32.named_parameters(), m_bf16.named_parameters())
    ]

    # 3. PyTorch profiler kernel trace: eager dense SDPA vs compiled FlexAttention
    activities = [torch.profiler.ProfilerActivity.CPU]
    if device.type == "cuda":
        activities.append(torch.profiler.ProfilerActivity.CUDA)

    compiled_flex = torch.compile(m_flex.forward_flex) if device.type == "cuda" else m_flex.forward_flex
    with torch.profiler.profile(activities=activities) as prof_dense:
        out_d = m_eager.forward_eager(x_in, bool_mask)
        out_d.sum().backward()
    dense_events = [evt.key for evt in prof_dense.key_averages()]

    with torch.profiler.profile(activities=activities) as prof_sparse:
        out_s = compiled_flex(x_in, block_mask)
        out_s.sum().backward()
    sparse_events = [evt.key for evt in prof_sparse.key_averages()]

    dense_trace = analyze_profiler_trace(dense_events)
    sparse_trace = analyze_profiler_trace(sparse_events)

    max_out = float(fwd_diff["max_abs_diff"])
    max_grad = max(float(g["max_abs_diff"]) for g in grad_diffs)
    max_upd = max(float(w["max_abs_diff"]) for w in weight_diffs)
    max_bf16_w = max(float(w["max_abs_diff"]) for w in bf16_weight_diffs)

    passed = (
        max_out <= tol_eager_vs_flex_out
        and max_grad <= tol_eager_vs_flex_grad
        and max_upd <= tol_eager_vs_flex_grad
        and max_bf16_w <= tol_bf16_vs_fp32_weight
        and sparse_trace["has_sparse_execution"]
    )
    return {
        "ok": bool(passed),
        "device": str(device),
        "jit": check_triton_jit_environment(),
        "eager_vs_flex": {
            "forward": fwd_diff,
            "grads": grad_diffs,
            "updated_weights": weight_diffs,
            "max_out_diff": max_out,
            "max_grad_diff": max_grad,
            "max_updated_weight_diff": max_upd,
        },
        "fp32_vs_bf16_master": {
            "steps": steps,
            "weights": bf16_weight_diffs,
            "max_weight_diff": max_bf16_w,
        },
        "profiler_traces": {
            "dense": dense_trace,
            "sparse": sparse_trace,
        },
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Verify Triton FlexAttention vs Eager SDPA training parity (HER-30)")
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--seq-len", type=int, default=256)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--hidden-size", type=int, default=128)
    parser.add_argument("--num-heads", type=int, default=4)
    parser.add_argument("--window-radius", type=int, default=32)
    parser.add_argument("--steps", type=int, default=3)
    parser.add_argument("--check-env-only", action="store_true", help="Only inspect Python.h/gcc/Triton cache readiness")
    parser.add_argument("--json-out", type=Path, default=None)
    args = parser.parse_args(argv)

    if args.check_env_only:
        report = {"ok": True, "jit": check_triton_jit_environment(), "has_torch": _HAS_TORCH}
    else:
        report = run_torch_parity_suite(
            device_str=args.device,
            seq_len=args.seq_len,
            batch_size=args.batch_size,
            hidden_size=args.hidden_size,
            num_heads=args.num_heads,
            window_radius=args.window_radius,
            steps=args.steps,
        )

    raw = json.dumps(report, indent=2)
    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(raw + "\n", encoding="utf-8")
    print(raw)
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
