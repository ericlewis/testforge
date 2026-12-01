#!/usr/bin/env python3
"""DGX Spark (GB10) throughput, memory headroom, WSD, Muon-vs-AdamW, and FP8 stability benchmark.

Benchmarks the 4 Division 4 foundation tiers (`herb_50m_proxy`, `herb_150m`, `herb_380m`, `herb_500m`)
matching `configs/herb_foundation_tiers.json` on unified-memory NVIDIA GB10 without requiring
external downloads or Rust edits. Writes a structured JSON receipt (`--out`).
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import platform
import statistics
import sys
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from testforge.training.herb_optim import (
    HERB_PRETRAIN_ZERO_WD_PATTERNS,
    MuonAdamWHybrid,
    WSDScheduleConfig,
    apply_block_activation_checkpointing,
    apply_wsd_lr_schedule,
    build_herb_pretrain_param_groups,
    measure_fp8_quant_snr,
    summarize_param_groups,
    swap_encoder_linears_to_fp8,
)
from testforge.training.losses import audit_zero_wd_names

TIER_SPECS: dict[str, dict[str, Any]] = {
    "herb_50m_proxy": {
        "vocab_size": 49152,
        "hidden_size": 512,
        "intermediate_size": 1024,
        "num_hidden_layers": 12,
        "num_attention_heads": 4,
        "num_key_value_heads": 4,
        "head_dim": 128,
        "head_width": 256,
        "sab_heads": 4,
        "sab_ffn": 512,
        "peak_muon_lr": 2.0e-3,
        "peak_adamw_lr": 6.0e-4,
    },
    "herb_150m": {
        "vocab_size": 49152,
        "hidden_size": 768,
        "intermediate_size": 1024,
        "num_hidden_layers": 24,
        "num_attention_heads": 6,
        "num_key_value_heads": 6,
        "head_dim": 128,
        "head_width": 384,
        "sab_heads": 6,
        "sab_ffn": 768,
        "peak_muon_lr": 1.5e-3,
        "peak_adamw_lr": 4.0e-4,
    },
    "herb_380m": {
        "vocab_size": 49152,
        "hidden_size": 1024,
        "intermediate_size": 3072,
        "num_hidden_layers": 24,
        "num_attention_heads": 8,
        "num_key_value_heads": 8,
        "head_dim": 128,
        "head_width": 512,
        "sab_heads": 8,
        "sab_ffn": 1024,
        "peak_muon_lr": 1.0e-3,
        "peak_adamw_lr": 3.0e-4,
    },
    "herb_500m": {
        "vocab_size": 49152,
        "hidden_size": 1280,
        "intermediate_size": 3456,
        "num_hidden_layers": 24,
        "num_attention_heads": 10,
        "num_key_value_heads": 5,
        "head_dim": 128,
        "head_width": 512,
        "sab_heads": 8,
        "sab_ffn": 1024,
        "peak_muon_lr": 8.0e-4,
        "peak_adamw_lr": 2.5e-4,
    },
}


def read_host_meminfo_gib() -> dict[str, float]:
    """Reads `/proc/meminfo` on Linux and returns total/available/used GiB."""
    info: dict[str, int] = {}
    meminfo = Path("/proc/meminfo")
    if meminfo.is_file():
        for line in meminfo.read_text(encoding="utf-8").splitlines():
            parts = line.split()
            if len(parts) >= 2:
                key = parts[0].rstrip(":")
                try:
                    info[key] = int(parts[1])
                except ValueError:
                    pass
    total_gib = info.get("MemTotal", 0) / (1024.0**2)
    avail_gib = info.get("MemAvailable", 0) / (1024.0**2)
    return {
        "sys_mem_total_gib": round(total_gib, 3),
        "sys_mem_avail_gib": round(avail_gib, 3),
        "sys_mem_used_gib": round(max(0.0, total_gib - avail_gib), 3),
    }


def _apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    # x: [B, H, L, D], cos/sin: [1, 1, L, D//2]
    half = x.size(-1) // 2
    x1 = x[..., :half]
    x2 = x[..., half:]
    out1 = x1 * cos - x2 * sin
    out2 = x2 * cos + x1 * sin
    return torch.cat((out1, out2), dim=-1)


def _chunked_window_sdpa(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    window: int = 128,
    chunk_size: int = 256,
) -> torch.Tensor:
    """Exact bidirectional sliding-window attention without materializing O(L^2) masks."""
    _, _, seq_len, _ = q.shape
    if seq_len <= window * 2 + 1:
        return F.scaled_dot_product_attention(q, k, v, is_causal=False)
    outs: list[torch.Tensor] = []
    for start in range(0, seq_len, chunk_size):
        end = min(seq_len, start + chunk_size)
        k_start = max(0, start - window)
        k_end = min(seq_len, end + window)
        q_pos = torch.arange(start, end, device=q.device)[:, None]
        k_pos = torch.arange(k_start, k_end, device=q.device)[None, :]
        mask = (q_pos - k_pos).abs() <= window
        outs.append(
            F.scaled_dot_product_attention(
                q[:, :, start:end, :],
                k[:, :, k_start:k_end, :],
                v[:, :, k_start:k_end, :],
                attn_mask=mask,
            )
        )
    return torch.cat(outs, dim=2)


class BenchHerbBlock(nn.Module):
    """Rust-parity UltraBERT bidirectional layer (`RMSNorm`, GQA `RoPE`, `SwiGLU`, 2:1 window)."""

    def __init__(self, spec: dict[str, Any], layer_idx: int) -> None:
        super().__init__()
        h = int(spec["hidden_size"])
        inter = int(spec["intermediate_size"])
        n_heads = int(spec["num_attention_heads"])
        n_kv = int(spec["num_key_value_heads"])
        d_head = int(spec["head_dim"])
        self.n_heads = n_heads
        self.n_kv = n_kv
        self.d_head = d_head
        self.window = None if (layer_idx % 3 == 2) else 128
        self.rope_theta = 2560000.0 if (layer_idx % 3 == 2) else 10000.0

        self.input_layernorm = nn.RMSNorm(h, eps=1e-6)
        self.self_attn = nn.Module()
        self.self_attn.q_proj = nn.Linear(h, n_heads * d_head, bias=False)
        self.self_attn.k_proj = nn.Linear(h, n_kv * d_head, bias=False)
        self.self_attn.v_proj = nn.Linear(h, n_kv * d_head, bias=False)
        self.self_attn.o_proj = nn.Linear(n_heads * d_head, h, bias=False)

        self.post_attention_layernorm = nn.RMSNorm(h, eps=1e-6)
        self.mlp = nn.Module()
        self.mlp.gate_proj = nn.Linear(h, inter, bias=False)
        self.mlp.up_proj = nn.Linear(h, inter, bias=False)
        self.mlp.down_proj = nn.Linear(inter, h, bias=False)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        b, l, _ = x.shape
        h = self.input_layernorm(x)
        q = self.self_attn.q_proj(h).view(b, l, self.n_heads, self.d_head).transpose(1, 2)
        k = self.self_attn.k_proj(h).view(b, l, self.n_kv, self.d_head).transpose(1, 2)
        v = self.self_attn.v_proj(h).view(b, l, self.n_kv, self.d_head).transpose(1, 2)

        q = _apply_rope(q, cos, sin)
        k = _apply_rope(k, cos, sin)
        if self.n_kv != self.n_heads:
            rep = self.n_heads // self.n_kv
            k = k.repeat_interleave(rep, dim=1)
            v = v.repeat_interleave(rep, dim=1)

        if self.window is None:
            attn = F.scaled_dot_product_attention(q, k, v, is_causal=False)
        else:
            attn = _chunked_window_sdpa(q, k, v, window=self.window, chunk_size=256)

        attn = attn.transpose(1, 2).contiguous().view(b, l, self.n_heads * self.d_head)
        x = x + self.self_attn.o_proj(attn)

        m = self.post_attention_layernorm(x)
        x = x + self.mlp.down_proj(F.silu(self.mlp.gate_proj(m)) * self.mlp.up_proj(m))
        return x


class BenchHerbDecisionHead(nn.Module):
    """FP32 System One head proxy matching `PortableHybridSetAttentionHead` param types/shapes."""

    def __init__(self, hidden_size: int, width: int, num_layers: int) -> None:
        super().__init__()
        self.layer_logits = nn.Parameter(torch.zeros(num_layers))
        self.gamma = nn.Parameter(torch.ones(1))
        self.q_proj = nn.Linear(hidden_size, width)
        self.o_proj = nn.Linear(hidden_size, width)
        self.log_scale = nn.Parameter(torch.tensor(math.log(12.0)))
        self.rank_gate = nn.Parameter(torch.tensor(0.25))

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        with torch.amp.autocast(device_type=hidden.device.type, enabled=False):
            hf = hidden.float()
            q_vec = self.q_proj(hf[:, 0, :])
            o_vecs = self.o_proj(hf[:, 1:5, :])
            qn = F.normalize(q_vec, dim=-1).unsqueeze(1)
            on = F.normalize(o_vecs, dim=-1)
            logits = (qn * on).sum(dim=-1) * self.log_scale.exp()
            return logits + 0.0 * self.rank_gate + 0.0 * self.gamma.sum() + 0.0 * self.layer_logits.sum()


class BenchHerbModel(nn.Module):
    """Exact-parameter foundation model matching `configs/herb_foundation_tiers.json`."""

    def __init__(self, spec: dict[str, Any]) -> None:
        super().__init__()
        vocab = int(spec["vocab_size"])
        h = int(spec["hidden_size"])
        n_layers = int(spec["num_hidden_layers"])
        self.d_head = int(spec["head_dim"])

        self.embed_tokens = nn.Embedding(vocab, h)
        self.layers = nn.ModuleList([BenchHerbBlock(spec, i) for i in range(n_layers)])
        self.norm = nn.RMSNorm(h, eps=1e-6)
        self.lm_head = nn.Linear(h, vocab, bias=False)
        self.head = BenchHerbDecisionHead(h, int(spec["head_width"]), n_layers)

        self._rope_cache: dict[tuple[float, int, str, torch.dtype], tuple[torch.Tensor, torch.Tensor]] = {}

    def _get_rope(self, theta: float, seq_len: int, device: torch.device, dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor]:
        key = (theta, seq_len, str(device), dtype)
        if key not in self._rope_cache:
            half = self.d_head // 2
            inv = 1.0 / (theta ** (torch.arange(0, half, device=device, dtype=torch.float32) / half))
            pos = torch.arange(seq_len, device=device, dtype=torch.float32)
            freqs = torch.outer(pos, inv)
            cos = freqs.cos().to(dtype=dtype)[None, None, :, :]
            sin = freqs.sin().to(dtype=dtype)[None, None, :, :]
            self._rope_cache[key] = (cos, sin)
        return self._rope_cache[key]

    def forward(self, input_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        _, seq_len = input_ids.shape
        x = self.embed_tokens(input_ids)
        rope_local = self._get_rope(10000.0, seq_len, x.device, x.dtype)
        rope_global = self._get_rope(2560000.0, seq_len, x.device, x.dtype)
        for idx, layer in enumerate(self.layers):
            cos, sin = rope_global if (idx % 3 == 2) else rope_local
            x = layer(x, cos, sin)
        x = self.norm(x)
        # Compute loss over a masked slice to keep vocab softmax memory realistic without OOMing 49k*8192 logits
        lm_logits = self.lm_head(x[:, ::8, :])
        dec_logits = self.head(x)
        return lm_logits, dec_logits


def build_model_and_optimizer(
    tier: str,
    *,
    optimizer_mode: str,
    precision_mode: str,
    act_ckpt_mode: str,
    device: torch.device,
) -> tuple[BenchHerbModel, MuonAdamWHybrid, dict[str, Any]]:
    spec = TIER_SPECS[tier]
    model = BenchHerbModel(spec).to(device=device, dtype=torch.float32)
    # Keep FP32 master weights on encoder & FP32 head; swap FP8 wrappers if requested
    if precision_mode in ("fp8_qat", "fp8_scaled_mm"):
        swap_encoder_linears_to_fp8(model, mode=precision_mode)
    if act_ckpt_mode != "none":
        apply_block_activation_checkpointing(model.layers, mode=act_ckpt_mode)

    groups = build_herb_pretrain_param_groups(
        model,
        optimizer_mode=optimizer_mode,
        muon_lr=float(spec["peak_muon_lr"]),
        adamw_lr=float(spec["peak_adamw_lr"]),
        head_lr=float(spec["peak_adamw_lr"]),
    )
    violations = audit_zero_wd_names(groups, patterns=HERB_PRETRAIN_ZERO_WD_PATTERNS)
    if violations:
        raise RuntimeError(f"Zero-WD audit failed: {violations}")
    opt = MuonAdamWHybrid(groups)
    summary = summarize_param_groups(groups)
    summary["zero_wd_violations"] = len(violations)
    summary["head_all_fp32"] = all(p.dtype == torch.float32 for p in model.head.parameters())
    return model, opt, summary


def run_throughput_case(
    tier: str,
    *,
    seq_len: int,
    batch_size: int,
    optimizer_mode: str,
    precision_mode: str,
    act_ckpt_mode: str,
    warmup_steps: int = 2,
    bench_steps: int = 5,
    device: torch.device,
) -> dict[str, Any]:
    torch.manual_seed(42)
    model, opt, summary = build_model_and_optimizer(
        tier,
        optimizer_mode=optimizer_mode,
        precision_mode=precision_mode,
        act_ckpt_mode=act_ckpt_mode,
        device=device,
    )
    vocab = int(TIER_SPECS[tier]["vocab_size"])
    tokens_per_step = batch_size * seq_len

    def _step(step_idx: int) -> tuple[float, float]:
        x_ids = torch.randint(0, vocab, (batch_size, seq_len), device=device)
        lm_tgt = torch.randint(0, vocab, (batch_size, seq_len // 8), device=device)
        dec_tgt = torch.randint(0, 4, (batch_size,), device=device)
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            lm_logits, dec_logits = model(x_ids)
        loss_lm = F.cross_entropy(lm_logits.float().reshape(-1, vocab), lm_tgt.reshape(-1))
        loss_dec = F.cross_entropy(dec_logits.float(), dec_tgt)
        loss = loss_lm + 0.1 * loss_dec
        loss.backward()
        gnorm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0).item())
        opt.step()
        return float(loss.item()), gnorm

    for s in range(warmup_steps):
        _step(s)
    if device.type == "cuda":
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats(device)

    step_times_ms: list[float] = []
    grad_norms: list[float] = []
    losses: list[float] = []
    nan_inf = 0
    for s in range(bench_steps):
        t0 = time.perf_counter()
        loss_val, gnorm = _step(s + warmup_steps)
        if device.type == "cuda":
            torch.cuda.synchronize()
        dt_ms = (time.perf_counter() - t0) * 1000.0
        step_times_ms.append(dt_ms)
        grad_norms.append(gnorm)
        losses.append(loss_val)
        if not math.isfinite(loss_val) or not math.isfinite(gnorm):
            nan_inf += 1

    mean_ms = statistics.mean(step_times_ms)
    std_ms = statistics.stdev(step_times_ms) if len(step_times_ms) > 1 else 0.0
    tok_per_sec = tokens_per_step / (mean_ms / 1000.0)
    peak_alloc = torch.cuda.max_memory_allocated(device) / (1024.0**3) if device.type == "cuda" else 0.0
    peak_res = torch.cuda.max_memory_reserved(device) / (1024.0**3) if device.type == "cuda" else 0.0
    meminfo = read_host_meminfo_gib()

    del model, opt
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    return {
        "tier": tier,
        "seq_len": seq_len,
        "batch_size": batch_size,
        "tokens_per_step": tokens_per_step,
        "optimizer": optimizer_mode,
        "precision": precision_mode,
        "act_ckpt": act_ckpt_mode,
        "backbone_params_m": round((summary["total_params"] - TIER_SPECS[tier]["vocab_size"] * TIER_SPECS[tier]["hidden_size"]) / 1e6, 2),
        "total_params_m": round(summary["total_params"] / 1e6, 2),
        "muon_params_m": round(summary["muon_params"] / 1e6, 2),
        "zero_wd_violations": summary["zero_wd_violations"],
        "head_all_fp32": summary["head_all_fp32"],
        "mean_step_ms": round(mean_ms, 2),
        "std_step_ms": round(std_ms, 2),
        "tok_per_sec": round(tok_per_sec, 1),
        "peak_cuda_alloc_gib": round(peak_alloc, 3),
        "peak_cuda_reserved_gib": round(peak_res, 3),
        "mean_grad_norm": round(statistics.mean(grad_norms), 4),
        "nan_inf_steps": nan_inf,
        **meminfo,
    }


def run_stability_study(
    tier: str,
    *,
    steps: int,
    seq_len: int,
    batch_size: int,
    optimizer_mode: str,
    schedule_type: str,
    precision_mode: str,
    device: torch.device,
) -> dict[str, Any]:
    torch.manual_seed(123)
    model, opt, summary = build_model_and_optimizer(
        tier,
        optimizer_mode=optimizer_mode,
        precision_mode=precision_mode,
        act_ckpt_mode="none",
        device=device,
    )
    sched = WSDScheduleConfig(schedule_type=schedule_type, warmup_frac=0.10, stable_frac=0.65, min_lr_ratio=0.05)
    vocab = int(TIER_SPECS[tier]["vocab_size"])

    # Structured repeatable token patterns so optimizer convergence differences appear cleanly
    gen = torch.Generator(device=device).manual_seed(777)
    base_tokens = torch.randint(0, 2048, (8, batch_size, seq_len), generator=gen, device=device)

    losses: list[float] = []
    gnorms: list[float] = []
    nan_inf = 0
    t0 = time.perf_counter()

    for step in range(steps):
        apply_wsd_lr_schedule(opt, step, steps, sched)
        batch_ids = base_tokens[step % 8]
        lm_tgt = (batch_ids[:, ::8] * 3 + 7) % vocab
        dec_tgt = (batch_ids[:, 0] % 4).long()
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            lm_logits, dec_logits = model(batch_ids)
        loss = F.cross_entropy(lm_logits.float().reshape(-1, vocab), lm_tgt.reshape(-1)) + 0.1 * F.cross_entropy(
            dec_logits.float(), dec_tgt
        )
        loss.backward()
        gn = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0).item())
        opt.step()
        lv = float(loss.item())
        losses.append(lv)
        gnorms.append(gn)
        if not math.isfinite(lv) or not math.isfinite(gn):
            nan_inf += 1

    if device.type == "cuda":
        torch.cuda.synchronize()
    elapsed_s = time.perf_counter() - t0
    fp8_snr = measure_fp8_quant_snr(model)

    del model, opt
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    return {
        "tier": tier,
        "steps": steps,
        "seq_len": seq_len,
        "batch_size": batch_size,
        "optimizer": optimizer_mode,
        "schedule": schedule_type,
        "precision": precision_mode,
        "zero_wd_violations": summary["zero_wd_violations"],
        "head_all_fp32": summary["head_all_fp32"],
        "loss_init": round(losses[0], 4),
        "loss_mid_stable": round(losses[int(steps * 0.70)], 4),
        "loss_final": round(statistics.mean(losses[-5:]), 4),
        "mean_grad_norm": round(statistics.mean(gnorms), 4),
        "max_grad_norm": round(max(gnorms), 4),
        "nan_inf_steps": nan_inf,
        "elapsed_s": round(elapsed_s, 2),
        "fp8_post_quant_snr": fp8_snr,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark Herb Foundation optimizers, WSD, FP8, and act-ckpt on DGX Spark.")
    parser.add_argument("--out", default="", help="Output JSON receipt path.")
    parser.add_argument("--quick", action="store_true", help="Short step counts for fast smoke verification.")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu"
    cap = torch.cuda.get_device_capability(0) if device.type == "cuda" else (0, 0)
    warmup = 1 if args.quick else 2
    bench = 2 if args.quick else 5
    stab_steps_50m = 16 if args.quick else 80
    stab_steps_380m = 10 if args.quick else 30

    throughput_matrix_spec = [
        # 4-tier scaling at seq_len=2048 (8192 tokens/step)
        ("herb_50m_proxy", 2048, 4, "adamw", "bf16", "none"),
        ("herb_50m_proxy", 2048, 4, "muon_adamw_hybrid", "bf16", "none"),
        ("herb_50m_proxy", 2048, 4, "muon_adamw_hybrid", "fp8_scaled_mm", "none"),
        ("herb_150m", 2048, 4, "adamw", "bf16", "none"),
        ("herb_150m", 2048, 4, "muon_adamw_hybrid", "bf16", "none"),
        ("herb_150m", 2048, 4, "muon_adamw_hybrid", "bf16", "full"),
        ("herb_150m", 2048, 4, "muon_adamw_hybrid", "fp8_scaled_mm", "none"),
        # Primary flagship herb_380m across seq_len 2048/4096/8192 + act_ckpt + FP8
        ("herb_380m", 2048, 4, "adamw", "bf16", "none"),
        ("herb_380m", 2048, 4, "muon_adamw_hybrid", "bf16", "none"),
        ("herb_380m", 2048, 4, "muon_adamw_hybrid", "bf16", "selective"),
        ("herb_380m", 2048, 4, "muon_adamw_hybrid", "bf16", "full"),
        ("herb_380m", 2048, 4, "muon_adamw_hybrid", "fp8_qat", "none"),
        ("herb_380m", 2048, 4, "muon_adamw_hybrid", "fp8_scaled_mm", "none"),
        ("herb_380m", 2048, 4, "muon_adamw_hybrid", "fp8_scaled_mm", "full"),
        ("herb_380m", 4096, 2, "muon_adamw_hybrid", "bf16", "none"),
        ("herb_380m", 4096, 2, "muon_adamw_hybrid", "bf16", "full"),
        ("herb_380m", 4096, 2, "muon_adamw_hybrid", "fp8_scaled_mm", "full"),
        ("herb_380m", 8192, 1, "muon_adamw_hybrid", "bf16", "none"),
        ("herb_380m", 8192, 1, "muon_adamw_hybrid", "bf16", "full"),
        ("herb_380m", 8192, 1, "muon_adamw_hybrid", "fp8_scaled_mm", "full"),
        # Stretch herb_500m
        ("herb_500m", 2048, 4, "adamw", "bf16", "none"),
        ("herb_500m", 2048, 4, "muon_adamw_hybrid", "bf16", "none"),
        ("herb_500m", 2048, 4, "muon_adamw_hybrid", "bf16", "full"),
        ("herb_500m", 2048, 4, "muon_adamw_hybrid", "fp8_scaled_mm", "full"),
        ("herb_500m", 4096, 2, "muon_adamw_hybrid", "bf16", "full"),
        ("herb_500m", 8192, 1, "muon_adamw_hybrid", "bf16", "full"),
    ]

    throughput_results: list[dict[str, Any]] = []
    for tier, seq_len, bs, opt_m, prec_m, ckpt_m in throughput_matrix_spec:
        print(f"[throughput] {tier} seq={seq_len} bs={bs} opt={opt_m} prec={prec_m} ckpt={ckpt_m}", flush=True)
        res = run_throughput_case(
            tier,
            seq_len=seq_len,
            batch_size=bs,
            optimizer_mode=opt_m,
            precision_mode=prec_m,
            act_ckpt_mode=ckpt_m,
            warmup_steps=warmup,
            bench_steps=bench,
            device=device,
        )
        print(
            f"  -> {res['tok_per_sec']} tok/s | {res['mean_step_ms']} ms/step | "
            f"CUDA peak={res['peak_cuda_alloc_gib']:.2f}GiB | sys_avail={res['sys_mem_avail_gib']:.2f}GiB",
            flush=True,
        )
        throughput_results.append(res)

    stability_specs = [
        ("herb_50m_proxy", stab_steps_50m, 1024, 4, "adamw", "wsd_1sqrt", "bf16"),
        ("herb_50m_proxy", stab_steps_50m, 1024, 4, "muon_adamw_hybrid", "wsd_1sqrt", "bf16"),
        ("herb_50m_proxy", stab_steps_50m, 1024, 4, "muon_adamw_hybrid", "wsd_cosine", "bf16"),
        ("herb_50m_proxy", stab_steps_50m, 1024, 4, "muon_adamw_hybrid", "cosine", "bf16"),
        ("herb_50m_proxy", stab_steps_50m, 1024, 4, "muon_adamw_hybrid", "wsd_1sqrt", "fp8_qat"),
        ("herb_50m_proxy", stab_steps_50m, 1024, 4, "muon_adamw_hybrid", "wsd_1sqrt", "fp8_scaled_mm"),
        ("herb_380m", stab_steps_380m, 2048, 2, "adamw", "wsd_1sqrt", "bf16"),
        ("herb_380m", stab_steps_380m, 2048, 2, "muon_adamw_hybrid", "wsd_1sqrt", "bf16"),
        ("herb_380m", stab_steps_380m, 2048, 2, "muon_adamw_hybrid", "wsd_1sqrt", "fp8_scaled_mm"),
    ]
    stability_results: list[dict[str, Any]] = []
    for tier, n_steps, seq_len, bs, opt_m, sched_m, prec_m in stability_specs:
        print(f"[stability] {tier} steps={n_steps} opt={opt_m} sched={sched_m} prec={prec_m}", flush=True)
        res = run_stability_study(
            tier,
            steps=n_steps,
            seq_len=seq_len,
            batch_size=bs,
            optimizer_mode=opt_m,
            schedule_type=sched_m,
            precision_mode=prec_m,
            device=device,
        )
        print(
            f"  -> loss {res['loss_init']}->{res['loss_final']} | gnorm={res['mean_grad_norm']} "
            f"| fp8_snr={res['fp8_post_quant_snr']['mean_snr_db']}dB crest={res['fp8_post_quant_snr']['max_crest_factor']}",
            flush=True,
        )
        stability_results.append(res)

    payload = {
        "benchmark": "herb_foundation_optim_spark_v1",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "host": platform.node(),
        "arch": platform.machine(),
        "torch_version": torch.__version__,
        "gpu_name": gpu_name,
        "compute_capability": f"{cap[0]}.{cap[1]}",
        "baseline_meminfo": read_host_meminfo_gib(),
        "throughput_matrix": throughput_results,
        "stability_study": stability_results,
    }
    if args.out:
        out_path = Path(args.out).expanduser()
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        print(f"WROTE_RECEIPT: {out_path}", flush=True)


if __name__ == "__main__":
    main()
