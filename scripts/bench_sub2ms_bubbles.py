#!/usr/bin/env python3
"""Sub-2ms Herb-150M & Sub-3.5ms Herb-380M Empirical Profiler & Prototype on NVIDIA GB10/L4.

Profiles exact host-launch vs GPU-compute breakdown across:
  1. Eager BF16 (24-layer UltraBERT: separate Q/K/V/O + Gate/Up/Down, SDPA, RoPE, RMSNorm)
  2. CUDA Graph Captured BF16 (collapses ~500 kernel launches -> 1 cuGraphLaunch)
  3. CUDA Graph + Fused QKV / Gate+Up BF16 (7 GEMMs/layer -> 4 GEMMs/layer)
  4. CUDA Graph + Native FP8 E4M3FN Tensor Core GEMM (`torch._scaled_mm` / cuBLASLt)
  5. CUDA Graph + Native FP8 + Fused QKV / Gate+Up (1-byte weight bandwidth + 4 GEMMs/layer)

Supports both Herb-150M (L=24, H=768, I=2048, nh=12, hd=64) and Herb-380M
(L=24, H=1024, I=3072, nh=8, hd=128), loading real weights from `--model-dir` when provided.
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass(frozen=True)
class ModelSpec:
    name: str
    num_layers: int
    hidden_size: int
    intermediate_size: int
    num_heads: int
    head_dim: int
    vocab_size: int = 49152

    @property
    def linear_params(self) -> int:
        h, i = self.hidden_size, self.intermediate_size
        return self.num_layers * (4 * h * h + 3 * h * i)

    @property
    def bf16_linear_mb(self) -> float:
        return (self.linear_params * 2) / 1e6

    @property
    def fp8_linear_mb(self) -> float:
        return (self.linear_params * 1) / 1e6


SPECS: dict[str, ModelSpec] = {
    "herb-150m": ModelSpec("herb-150m", 24, 768, 2048, 12, 64),
    "herb-380m": ModelSpec("herb-380m", 24, 1024, 3072, 8, 128),
}


def _rms_norm(x: torch.Tensor, w: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    return F.rms_norm(x, (x.shape[-1],), w, eps)


def _apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    # x: [B, nh, T, hd], cos/sin: [1, 1, T, hd//2]
    half = x.shape[-1] // 2
    x1 = x[..., :half]
    x2 = x[..., half:]
    return torch.cat((x1 * cos - x2 * sin, x2 * cos + x1 * sin), dim=-1)


def _quantize_fp8_per_tensor_or_row(w_bf16: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-output-channel FP8 E4M3FN weight quantization matching export_quants.py."""
    wf = w_bf16.detach().float()
    scale = (wf.abs().amax(dim=1) / 448.0).clamp(min=1e-12).to(torch.float32)
    wq = (wf / scale.unsqueeze(1)).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    return wq.contiguous(), scale.contiguous()


def _quantize_fp8_tensor_scalar(w_bf16: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-tensor FP8 E4M3FN quantization (scalar scale for rowwise/tensorwise _scaled_mm fallback)."""
    wf = w_bf16.detach().float()
    scale = (wf.abs().amax() / 448.0).clamp(min=1e-12).to(torch.float32)
    wq = (wf / scale).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    return wq.contiguous(), scale.reshape(1).contiguous()


class FP8Linear(nn.Module):
    """Native cuBLASLt FP8 E4M3FN Tensor Core linear layer via `torch._scaled_mm`."""

    def __init__(self, w_bf16: torch.Tensor, rowwise: bool = True):
        super().__init__()
        self.rowwise = rowwise
        if rowwise:
            wq, scale = _quantize_fp8_per_tensor_or_row(w_bf16)
            # _scaled_mm expects B col-major: [K, N] = wq.t() with col-major strides (1, K)
            self.register_buffer("w_q_t", wq.t())  # [K, N], col-major!
            self.register_buffer("w_scale", scale.reshape(1, -1))  # [1, N]
        else:
            wq, scale = _quantize_fp8_tensor_scalar(w_bf16)
            self.register_buffer("w_q_t", wq.t())
            self.register_buffer("w_scale", scale)

    def forward(self, x_2d: torch.Tensor) -> torch.Tensor:
        # x_2d: [M, K] BF16 -> dynamic FP8 quantization
        if self.rowwise:
            x_scale = (x_2d.abs().amax(dim=1, keepdim=True).float() / 448.0).clamp(min=1e-12)
            x_q = (x_2d.float() / x_scale).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
            return torch._scaled_mm(
                x_q,
                self.w_q_t,
                scale_a=x_scale,
                scale_b=self.w_scale,
                out_dtype=torch.bfloat16,
            )
        else:
            x_scale = (x_2d.abs().amax().float() / 448.0).clamp(min=1e-12).reshape(1)
            x_q = (x_2d.float() / x_scale).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
            return torch._scaled_mm(
                x_q,
                self.w_q_t,
                scale_a=x_scale,
                scale_b=self.w_scale,
                out_dtype=torch.bfloat16,
            )


class UltraBertLayerBench(nn.Module):
    def __init__(
        self,
        spec: ModelSpec,
        weights: dict[str, torch.Tensor],
        *,
        fused: bool = False,
        fp8: bool = False,
        rowwise_fp8: bool = True,
    ):
        super().__init__()
        self.nh = spec.num_heads
        self.hd = spec.head_dim
        self.h = spec.hidden_size
        self.inter = spec.intermediate_size
        self.fused = fused
        self.fp8 = fp8

        self.register_buffer("in_norm", weights["input_layernorm"])
        self.register_buffer("post_norm", weights["post_attention_layernorm"])

        def _make_lin(w: torch.Tensor) -> nn.Module:
            if fp8:
                return FP8Linear(w, rowwise=rowwise_fp8)
            lin = nn.Linear(w.shape[1], w.shape[0], bias=False, dtype=torch.bfloat16, device=w.device)
            lin.weight.data.copy_(w)
            return lin

        if fused:
            w_qkv = torch.cat([weights["q_proj"], weights["k_proj"], weights["v_proj"]], dim=0).contiguous()
            w_gu = torch.cat([weights["gate_proj"], weights["up_proj"]], dim=0).contiguous()
            self.qkv_proj = _make_lin(w_qkv)
            self.o_proj = _make_lin(weights["o_proj"])
            self.gu_proj = _make_lin(w_gu)
            self.down_proj = _make_lin(weights["down_proj"])
        else:
            self.q_proj = _make_lin(weights["q_proj"])
            self.k_proj = _make_lin(weights["k_proj"])
            self.v_proj = _make_lin(weights["v_proj"])
            self.o_proj = _make_lin(weights["o_proj"])
            self.gate_proj = _make_lin(weights["gate_proj"])
            self.up_proj = _make_lin(weights["up_proj"])
            self.down_proj = _make_lin(weights["down_proj"])

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        b, t, h = x.shape
        normed = _rms_norm(x, self.in_norm).reshape(b * t, h)
        if self.fused:
            qkv = self.qkv_proj(normed).reshape(b, t, 3, self.nh, self.hd)
            q = qkv[:, :, 0].transpose(1, 2)
            k = qkv[:, :, 1].transpose(1, 2)
            v = qkv[:, :, 2].transpose(1, 2)
        else:
            q = self.q_proj(normed).reshape(b, t, self.nh, self.hd).transpose(1, 2)
            k = self.k_proj(normed).reshape(b, t, self.nh, self.hd).transpose(1, 2)
            v = self.v_proj(normed).reshape(b, t, self.nh, self.hd).transpose(1, 2)

        q = _apply_rope(q, cos, sin)
        k = _apply_rope(k, cos, sin)
        attn = F.scaled_dot_product_attention(q, k, v, is_causal=False)
        attn = attn.transpose(1, 2).reshape(b * t, h)
        x = x + self.o_proj(attn).reshape(b, t, h)

        normed2 = _rms_norm(x, self.post_norm).reshape(b * t, h)
        if self.fused:
            gu = self.gu_proj(normed2)
            gate, up = gu.split(self.inter, dim=-1)
            mlp = self.down_proj(F.silu(gate) * up).reshape(b, t, h)
        else:
            mlp = self.down_proj(F.silu(self.gate_proj(normed2)) * self.up_proj(normed2)).reshape(b, t, h)
        return x + mlp


class UltraBertBench(nn.Module):
    def __init__(
        self,
        spec: ModelSpec,
        layer_weights: list[dict[str, torch.Tensor]],
        final_norm: torch.Tensor,
        *,
        fused: bool = False,
        fp8: bool = False,
        rowwise_fp8: bool = True,
    ):
        super().__init__()
        self.spec = spec
        self.layers = nn.ModuleList(
            [
                UltraBertLayerBench(spec, lw, fused=fused, fp8=fp8, rowwise_fp8=rowwise_fp8)
                for lw in layer_weights
            ]
        )
        self.register_buffer("final_norm", final_norm)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        for layer in self.layers:
            x = layer(x, cos, sin)
        return _rms_norm(x, self.final_norm)


def _load_or_init_weights(spec: ModelSpec, model_dir: Path | None, device: torch.device):
    layer_weights: list[dict[str, torch.Tensor]] = []
    if model_dir is not None and (model_dir / "model.safetensors").is_file():
        from safetensors.torch import load_file

        cfg_path = model_dir / "config.json"
        if cfg_path.is_file():
            cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
            nh = int(cfg.get("num_attention_heads", spec.num_heads))
            h = int(cfg.get("hidden_size", spec.hidden_size))
            hd = int(cfg.get("head_dim", h // nh))
            spec = ModelSpec(
                name=spec.name,
                num_layers=int(cfg.get("num_hidden_layers", spec.num_layers)),
                hidden_size=h,
                intermediate_size=int(cfg.get("intermediate_size", spec.intermediate_size)),
                num_heads=nh,
                head_dim=hd,
                vocab_size=int(cfg.get("vocab_size", spec.vocab_size)),
            )
        sd = load_file(str(model_dir / "model.safetensors"), device=str(device))
        for i in range(spec.num_layers):
            p = f"layers.{i}"
            layer_weights.append(
                {
                    "input_layernorm": sd[f"{p}.input_layernorm.weight"].to(torch.bfloat16).contiguous(),
                    "post_attention_layernorm": sd[f"{p}.post_attention_layernorm.weight"].to(torch.bfloat16).contiguous(),
                    "q_proj": sd[f"{p}.self_attn.q_proj.weight"].to(torch.bfloat16).contiguous(),
                    "k_proj": sd[f"{p}.self_attn.k_proj.weight"].to(torch.bfloat16).contiguous(),
                    "v_proj": sd[f"{p}.self_attn.v_proj.weight"].to(torch.bfloat16).contiguous(),
                    "o_proj": sd[f"{p}.self_attn.o_proj.weight"].to(torch.bfloat16).contiguous(),
                    "gate_proj": sd[f"{p}.mlp.gate_proj.weight"].to(torch.bfloat16).contiguous(),
                    "up_proj": sd[f"{p}.mlp.up_proj.weight"].to(torch.bfloat16).contiguous(),
                    "down_proj": sd[f"{p}.mlp.down_proj.weight"].to(torch.bfloat16).contiguous(),
                }
            )
        final_norm = sd["norm.weight"].to(torch.bfloat16).contiguous()
        source = str(model_dir)
    else:
        gen = torch.Generator(device=device).manual_seed(42)
        h, inter = spec.hidden_size, spec.intermediate_size
        for _ in range(spec.num_layers):
            layer_weights.append(
                {
                    "input_layernorm": torch.ones(h, device=device, dtype=torch.bfloat16),
                    "post_attention_layernorm": torch.ones(h, device=device, dtype=torch.bfloat16),
                    "q_proj": torch.randn((h, h), generator=gen, device=device, dtype=torch.bfloat16) * 0.02,
                    "k_proj": torch.randn((h, h), generator=gen, device=device, dtype=torch.bfloat16) * 0.02,
                    "v_proj": torch.randn((h, h), generator=gen, device=device, dtype=torch.bfloat16) * 0.02,
                    "o_proj": torch.randn((h, h), generator=gen, device=device, dtype=torch.bfloat16) * 0.02,
                    "gate_proj": torch.randn((inter, h), generator=gen, device=device, dtype=torch.bfloat16) * 0.02,
                    "up_proj": torch.randn((inter, h), generator=gen, device=device, dtype=torch.bfloat16) * 0.02,
                    "down_proj": torch.randn((h, inter), generator=gen, device=device, dtype=torch.bfloat16) * 0.02,
                }
            )
        final_norm = torch.ones(h, device=device, dtype=torch.bfloat16)
        source = "synthetic_exact_geometry"
    return spec, layer_weights, final_norm, source


def _detect_rowwise_fp8(device: torch.device) -> bool:
    try:
        a = torch.randn((64, 128), device=device, dtype=torch.bfloat16)
        b = torch.randn((128, 128), device=device, dtype=torch.bfloat16)
        lin = FP8Linear(b, rowwise=True).to(device)
        out = lin(a)
        torch.cuda.synchronize()
        return out.shape == (64, 128) and torch.isfinite(out).all().item()
    except Exception:
        return False


def _bench_mode(
    model: nn.Module,
    x_in: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    *,
    use_graph: bool,
    warmup: int = 15,
    iters: int = 50,
) -> tuple[dict[str, float], torch.Tensor]:
    with torch.inference_mode():
        if not use_graph:
            for _ in range(warmup):
                y = model(x_in, cos, sin)
            torch.cuda.synchronize()

            gpu_times: list[float] = []
            wall_times: list[float] = []
            for _ in range(iters):
                s = torch.cuda.Event(enable_timing=True)
                e = torch.cuda.Event(enable_timing=True)
                t0 = time.perf_counter()
                s.record()
                y = model(x_in, cos, sin)
                e.record()
                torch.cuda.synchronize()
                t1 = time.perf_counter()
                gpu_times.append(s.elapsed_time(e))
                wall_times.append((t1 - t0) * 1000.0)
            y_out = y.clone()
        else:
            static_x = x_in.clone()
            static_cos = cos.clone()
            static_sin = sin.clone()
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                for _ in range(5):
                    static_y = model(static_x, static_cos, static_sin)
            torch.cuda.current_stream().wait_stream(stream)

            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g, stream=stream):
                static_y = model(static_x, static_cos, static_sin)
            torch.cuda.synchronize()

            for _ in range(warmup):
                static_x.copy_(x_in)
                g.replay()
            torch.cuda.synchronize()

            gpu_times = []
            wall_times = []
            for _ in range(iters):
                s = torch.cuda.Event(enable_timing=True)
                e = torch.cuda.Event(enable_timing=True)
                t0 = time.perf_counter()
                s.record()
                static_x.copy_(x_in)
                g.replay()
                e.record()
                torch.cuda.synchronize()
                t1 = time.perf_counter()
                gpu_times.append(s.elapsed_time(e))
                wall_times.append((t1 - t0) * 1000.0)
            y_out = static_y.clone()

    gpu_sorted = sorted(gpu_times)
    wall_sorted = sorted(wall_times)
    p95_idx = int(0.95 * (len(gpu_sorted) - 1))
    return (
        {
            "gpu_p50_ms": round(statistics.median(gpu_sorted), 3),
            "gpu_p95_ms": round(gpu_sorted[p95_idx], 3),
            "wall_p50_ms": round(statistics.median(wall_sorted), 3),
            "wall_p95_ms": round(wall_sorted[p95_idx], 3),
        },
        y_out,
    )


def main() -> int:
    ap = argparse.ArgumentParser(description="Sub-2ms Herb-150M / Sub-3.5ms Herb-380M CUDA Graph + FP8 profiler")
    ap.add_argument("--spec", choices=sorted(SPECS.keys()), default="herb-150m")
    ap.add_argument("--model-dir", type=Path, default=None)
    ap.add_argument("--seq-lens", default="48,64,128,256,512")
    ap.add_argument("--batch-size", type=int, default=1)
    ap.add_argument("--iters", type=int, default=50)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    device = torch.device("cuda:0")
    spec = SPECS[args.spec]
    rowwise_fp8 = _detect_rowwise_fp8(device)
    spec, layer_weights, final_norm, source = _load_or_init_weights(spec, args.model_dir, device)

    models = {
        "eager_bf16": UltraBertBench(spec, layer_weights, final_norm, fused=False, fp8=False).to(device).eval(),
        "graph_bf16": UltraBertBench(spec, layer_weights, final_norm, fused=False, fp8=False).to(device).eval(),
        "graph_bf16_fused": UltraBertBench(spec, layer_weights, final_norm, fused=True, fp8=False).to(device).eval(),
        "graph_fp8": UltraBertBench(
            spec, layer_weights, final_norm, fused=False, fp8=True, rowwise_fp8=rowwise_fp8
        )
        .to(device)
        .eval(),
        "graph_fp8_fused": UltraBertBench(
            spec, layer_weights, final_norm, fused=True, fp8=True, rowwise_fp8=rowwise_fp8
        )
        .to(device)
        .eval(),
    }

    seq_lens = [int(x.strip()) for x in args.seq_lens.split(",") if x.strip()]
    results: dict[str, Any] = {
        "device": torch.cuda.get_device_name(0),
        "compute_cap": ".".join(map(str, torch.cuda.get_device_capability(0))),
        "torch_version": torch.__version__,
        "spec": spec.name,
        "source": source,
        "linear_params_m": round(spec.linear_params / 1e6, 2),
        "bf16_linear_mb": round(spec.bf16_linear_mb, 2),
        "fp8_linear_mb": round(spec.fp8_linear_mb, 2),
        "rowwise_fp8_supported": rowwise_fp8,
        "batch_size": args.batch_size,
        "cases": {},
    }

    gen = torch.Generator(device=device).manual_seed(123)
    for t in seq_lens:
        # _scaled_mm requires M divisible by 16 on some kernels; note actual padded bucket M
        x = torch.randn((args.batch_size, t, spec.hidden_size), generator=gen, device=device, dtype=torch.bfloat16) * 0.5
        cos = torch.ones((1, 1, t, spec.head_dim // 2), device=device, dtype=torch.bfloat16)
        sin = torch.zeros((1, 1, t, spec.head_dim // 2), device=device, dtype=torch.bfloat16)

        case_res: dict[str, Any] = {}
        ref_y = None
        for mode, mod in models.items():
            use_graph = mode != "eager_bf16"
            metrics, y_out = _bench_mode(mod, x, cos, sin, use_graph=use_graph, iters=args.iters)
            if ref_y is None:
                ref_y = y_out
                metrics["max_abs_diff"] = 0.0
                metrics["rel_l2_err"] = 0.0
            else:
                diff = (y_out.float() - ref_y.float()).abs()
                metrics["max_abs_diff"] = round(float(diff.max().item()), 6)
                rel = float(diff.pow(2).sum().sqrt().item() / max(float(ref_y.float().pow(2).sum().sqrt().item()), 1e-12))
                metrics["rel_l2_err"] = round(rel, 6)
            case_res[mode] = metrics

        # Compute speedups vs eager_bf16
        base_ms = case_res["eager_bf16"]["wall_p50_ms"]
        for mode in models:
            case_res[mode]["speedup_vs_eager"] = round(base_ms / max(case_res[mode]["wall_p50_ms"], 1e-6), 2)
        results["cases"][f"B{args.batch_size}_T{t}"] = case_res

    txt = json.dumps(results, indent=2)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(txt + "\n", encoding="utf-8")
    print(txt)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
