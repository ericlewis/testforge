"""Scaling laws, FSDP2/DDP distributed compute planning, checkpoint streaming, and proxy eval bridges.

Provides deterministic, receipt-grounded modeling for Division 4's from-scratch
System One encoder program (`50M -> 150M -> 380M -> 500M` tiers matching
Candle Rust `herb_serve_rs` invariants):

1. Exact parameter & per-token FLOPs accounting for hybrid `[128, 128, null]`
   sliding-window/global RoPE SwiGLU encoders + `PortableHybridSetAttentionHead`.
2. Chinchilla compute-optimal (`~20x N`) vs inference-amortized overtrained
   (`100x–300x N`) scaling law & IsoFLOP allocation solver.
3. Per-GPU memory, communication overhead, and MFU estimator comparing
   pure DDP vs PyTorch FSDP2 (`fully_shard`, ZeRO-2/ZeRO-3) across PCIe and NVLink.
4. `Vast <-> HF Bucket` + Cloudflare R2 `/dev/shm` streaming budget planner
   (enforcing zero `testforge-hub` NAT relay).
5. Pure-NumPy power-law fitter & `$0/hr` DGX Spark proxy-to-DI-0.3 calibration ladder.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any, Mapping, Sequence

import numpy as np

from testforge.eval.representative_subset import _kendall_tau_b, _pearson, _spearman


@dataclass(frozen=True)
class ModelTierSpec:
    """Architecture specification for a System One encoder tier."""

    name: str
    num_layers: int
    hidden_size: int
    intermediate_size: int
    num_attention_heads: int
    num_key_value_heads: int
    head_dim: int = 128
    vocab_size: int = 49152
    head_width: int = 384
    sab_heads: int = 6
    sliding_window: int = 128
    global_every_n_layers: int = 3
    rust_servable_day_zero: bool = True

    def parameter_counts(self) -> dict[str, int]:
        """Return exact embedding, non-embedding, backbone, head, and total parameter counts."""
        h = int(self.hidden_size)
        i_dim = int(self.intermediate_size)
        nh = int(self.num_attention_heads)
        nkv = int(self.num_key_value_heads)
        hd = int(self.head_dim)
        layers = int(self.num_layers)
        vocab = int(self.vocab_size)

        embed_params = vocab * h
        attn_per_layer = 2 * h * (nh * hd) + 2 * h * (nkv * hd)
        mlp_per_layer = 3 * h * i_dim  # SwiGLU: gate, up, down (no bias)
        norm_per_layer = 2 * h
        layer_params = attn_per_layer + mlp_per_layer + norm_per_layer
        final_norm = h

        non_embed_backbone = layers * layer_params + final_norm
        backbone_total = embed_params + non_embed_backbone

        # Approximate PortableHybridSetAttentionHead size (stride=4 scalar mix + proj + 1L SAB + score)
        n_taps = max(1, layers // 4)
        hw = int(self.head_width)
        head_params = (
            3 * n_taps  # per_type_scalar_mix logits
            + 3 * (h * hw)  # attentive span pool + q/o projections
            + 4 * (hw * hw) + 3 * (hw * (hw * 2))  # 1L SAB + FFN
            + 2 * hw  # score + rank gates
        )
        return {
            "embed_params": embed_params,
            "non_embed_backbone_params": non_embed_backbone,
            "backbone_params": backbone_total,
            "decision_head_params": head_params,
            "total_params": backbone_total + head_params,
        }

    def training_flops_per_token(
        self,
        *,
        seq_len: int = 4096,
        activation_checkpointing: bool = False,
        mask_ratio: float = 0.25,
    ) -> float:
        """Compute exact training FLOPs per token (`forward + backward [+ recompute]`).

        Accounts for:
        - `2 * N_non_embed` forward linear FLOPs (plus masked MLM vocab projection).
        - Exact hybrid attention FLOPs (`2/3` layers capped at `2 * w` window,
          `1/3` layers full bidirectional `seq_len`).
        - Multiplier `3.0` (standard fwd+bwd) or `4.0` (full activation checkpointing).
        """
        counts = self.parameter_counts()
        non_emb = counts["non_embed_backbone_params"]
        h = float(self.hidden_size)
        layers = int(self.num_layers)
        n_global = layers // max(1, int(self.global_every_n_layers))
        n_local = layers - n_global

        eff_local_ctx = min(int(seq_len), 2 * int(self.sliding_window) + 1)
        # Bidirectional attention QK^T + AV: 4 * n_heads * head_dim * ctx = 4 * H * ctx per layer
        attn_flops_per_tok = 4.0 * h * (n_local * eff_local_ctx + n_global * int(seq_len))
        mlm_head_flops = 2.0 * float(self.vocab_size) * h * float(mask_ratio)
        fwd_flops = 2.0 * float(non_emb) + attn_flops_per_tok + mlm_head_flops
        bwd_mult = 4.0 if activation_checkpointing else 3.0
        return fwd_flops * bwd_mult


HERB_FOUNDATION_TIERS: dict[str, ModelTierSpec] = {
    "herb_50m_proxy": ModelTierSpec(
        name="herb_50m_proxy",
        num_layers=12,
        hidden_size=512,
        intermediate_size=1024,
        num_attention_heads=4,
        num_key_value_heads=4,
        head_dim=128,
        head_width=256,
        sab_heads=4,
    ),
    "herb_150m": ModelTierSpec(
        name="herb_150m",
        num_layers=24,
        hidden_size=768,
        intermediate_size=1024,
        num_attention_heads=6,
        num_key_value_heads=6,
        head_dim=128,
        head_width=384,
        sab_heads=6,
    ),
    "herb_380m": ModelTierSpec(
        name="herb_380m",
        num_layers=24,
        hidden_size=1024,
        intermediate_size=3072,
        num_attention_heads=8,
        num_key_value_heads=8,
        head_dim=128,
        head_width=512,
        sab_heads=8,
    ),
    "herb_500m": ModelTierSpec(
        name="herb_500m",
        num_layers=24,
        hidden_size=1280,
        intermediate_size=3456,
        num_attention_heads=10,
        num_key_value_heads=5,  # 2:1 GQA
        head_dim=128,
        head_width=512,
        sab_heads=8,
    ),
}


@dataclass(frozen=True)
class GPUProfile:
    """Hardware profile for throughput, memory, and topology planning."""

    name: str
    vast_gpu_name: str
    vram_gb: float
    bf16_tflops: float
    mem_bw_gbps: float
    interconnect: str  # "nvlink" | "pcie5" | "pcie4" | "unified"
    allreduce_bw_gbps: float
    expected_mfu_ddp: float
    expected_mfu_fsdp2: float
    is_free_local: bool = False


HARDWARE_PROFILES: dict[str, GPUProfile] = {
    "dgx_spark_gb10": GPUProfile(
        name="DGX Spark GB10",
        vast_gpu_name="LOCAL_GB10",
        vram_gb=121.0,
        bf16_tflops=100.0,  # Effective dense BF16 training roofline on GB10 unified SoC
        mem_bw_gbps=273.0,
        interconnect="unified",
        allreduce_bw_gbps=0.0,
        expected_mfu_ddp=0.34,
        expected_mfu_fsdp2=0.30,
        is_free_local=True,
    ),
    "rtx_pro_6000_8x": GPUProfile(
        name="8x RTX PRO 6000 Blackwell",
        vast_gpu_name="RTX_PRO_6000_S",
        vram_gb=96.0,
        bf16_tflops=504.0,
        mem_bw_gbps=1792.0,
        interconnect="pcie5",
        allreduce_bw_gbps=50.0,
        expected_mfu_ddp=0.44,
        expected_mfu_fsdp2=0.37,
    ),
    "h100_sxm_8x": GPUProfile(
        name="8x H100 SXM5",
        vast_gpu_name="H100_SXM",
        vram_gb=80.0,
        bf16_tflops=989.0,
        mem_bw_gbps=3350.0,
        interconnect="nvlink",
        allreduce_bw_gbps=450.0,
        expected_mfu_ddp=0.48,
        expected_mfu_fsdp2=0.45,
    ),
    "h200_sxm_8x": GPUProfile(
        name="8x H200 SXM",
        vast_gpu_name="H200",
        vram_gb=141.0,
        bf16_tflops=989.0,
        mem_bw_gbps=4800.0,
        interconnect="nvlink",
        allreduce_bw_gbps=450.0,
        expected_mfu_ddp=0.49,
        expected_mfu_fsdp2=0.46,
    ),
    "l40s_8x": GPUProfile(
        name="8x L40S PCIe",
        vast_gpu_name="L40S",
        vram_gb=48.0,
        bf16_tflops=362.0,
        mem_bw_gbps=864.0,
        interconnect="pcie4",
        allreduce_bw_gbps=22.0,
        expected_mfu_ddp=0.40,
        expected_mfu_fsdp2=0.31,
    ),
}


@dataclass(frozen=True)
class ChinchillaPowerLaw:
    """Hoffmann-style scaling law `L(N, D) = irreducible + a / N^alpha + b / D^beta`."""

    irreducible: float = 1.69
    a_coef: float = 406.4
    alpha: float = 0.34
    b_coef: float = 410.7
    beta: float = 0.28

    def predict_loss(self, params: float, tokens: float) -> float:
        """Predict pretraining loss at `(params, tokens)`."""
        if params <= 0 or tokens <= 0:
            raise ValueError("params and tokens must be positive")
        return float(
            self.irreducible
            + self.a_coef / (float(params) ** self.alpha)
            + self.b_coef / (float(tokens) ** self.beta)
        )

    def chinchilla_optimal_allocation(self, compute_flops: float) -> dict[str, float]:
        """Solve analytical compute-optimal `(N*, D*)` minimizing `L(N, D)` s.t. `C = 6 N D`."""
        if compute_flops <= 0:
            raise ValueError("compute_flops must be positive")
        g_coef = ((self.alpha * self.a_coef) / (self.beta * self.b_coef)) ** (
            1.0 / (self.alpha + self.beta)
        )
        exponent_a = self.beta / (self.alpha + self.beta)
        exponent_b = self.alpha / (self.alpha + self.beta)
        c6 = float(compute_flops) / 6.0
        n_opt = g_coef * (c6 ** exponent_a)
        d_opt = (1.0 / g_coef) * (c6 ** exponent_b)
        return {
            "compute_flops": float(compute_flops),
            "optimal_params": n_opt,
            "optimal_tokens": d_opt,
            "tokens_per_param": d_opt / max(1.0, n_opt),
            "predicted_loss": self.predict_loss(n_opt, d_opt),
        }


def fit_chinchilla_power_law(
    observations: Sequence[tuple[float, float, float]],
    *,
    irreducible_grid: Sequence[float] | None = None,
) -> ChinchillaPowerLaw:
    """Fit `(E, A, alpha, B, beta)` from `(params, tokens, loss)` proxy observations.

    Uses a deterministic grid search over `E` + `alpha`/`beta` coupled with exact
    non-negative linear least squares for `(A, B)`, avoiding fragile external optimizers.
    """
    if len(observations) < 3:
        raise ValueError("Need at least 3 (params, tokens, loss) observations to fit scaling law")

    ns = np.asarray([float(o[0]) for o in observations], dtype=np.float64)
    ds = np.asarray([float(o[1]) for o in observations], dtype=np.float64)
    losses = np.asarray([float(o[2]) for o in observations], dtype=np.float64)
    if np.any(ns <= 0) or np.any(ds <= 0):
        raise ValueError("All params and tokens must be positive")

    min_loss = float(np.min(losses))
    e_candidates = (
        list(irreducible_grid)
        if irreducible_grid is not None
        else list(np.linspace(max(0.05, min_loss * 0.25), max(0.06, min_loss * 0.96), 24))
    )
    alpha_grid = (0.24, 0.28, 0.32, 0.34, 0.38, 0.42)
    beta_grid = (0.20, 0.24, 0.28, 0.32, 0.36)

    best_err = float("inf")
    best_law: ChinchillaPowerLaw | None = None

    for e_val in e_candidates:
        y = losses - float(e_val)
        if np.any(y <= 0.0):
            continue
        for alpha in alpha_grid:
            x_n = ns ** (-alpha)
            for beta in beta_grid:
                x_d = ds ** (-beta)
                design = np.column_stack([x_n, x_d])
                coef, _, _, _ = np.linalg.lstsq(design, y, rcond=None)
                a_val, b_val = float(coef[0]), float(coef[1])
                if a_val <= 0.0 or b_val <= 0.0:
                    continue
                pred = float(e_val) + a_val * x_n + b_val * x_d
                mse = float(np.mean((pred - losses) ** 2))
                if mse < best_err:
                    best_err = mse
                    best_law = ChinchillaPowerLaw(
                        irreducible=float(e_val),
                        a_coef=a_val,
                        alpha=float(alpha),
                        b_coef=b_val,
                        beta=float(beta),
                    )

    if best_law is None:
        raise ValueError("Could not fit valid positive power-law coefficients from observations")
    return best_law


def compare_chinchilla_vs_overtrained(
    tier: ModelTierSpec,
    *,
    overtrain_multipliers: Sequence[float] = (20.0, 50.0, 100.0, 200.0, 300.0),
    law: ChinchillaPowerLaw | None = None,
    use_non_embed_params: bool = True,
    daily_requests: int = 5_000_000,
    tokens_per_request: int = 512,
    serving_cost_per_1m_req_usd: float = 0.37,
) -> list[dict[str, Any]]:
    """Compare Chinchilla `20x N` against inference-amortized overtraining for a System One tier."""
    active_law = law or ChinchillaPowerLaw()
    counts = tier.parameter_counts()
    n_eff = float(counts["non_embed_backbone_params"] if use_non_embed_params else counts["backbone_params"])
    annual_requests = float(daily_requests) * 365.0
    annual_serving_usd = (annual_requests / 1_000_000.0) * float(serving_cost_per_1m_req_usd)

    rows: list[dict[str, Any]] = []
    for mult in overtrain_multipliers:
        tokens = n_eff * float(mult)
        flops_per_tok = tier.training_flops_per_token(seq_len=4096, activation_checkpointing=False)
        total_flops = tokens * flops_per_tok
        pred_loss = active_law.predict_loss(n_eff, tokens)
        rows.append(
            {
                "tier": tier.name,
                "n_effective": int(n_eff),
                "tokens_per_param": float(mult),
                "total_tokens_b": round(tokens / 1e9, 3),
                "total_flops_e18": round(total_flops / 1e18, 3),
                "predicted_loss": round(pred_loss, 4),
                "regime": "chinchilla_optimal" if mult <= 25.0 else "inference_amortized_overtrained",
                "annual_serving_usd_at_scale": round(annual_serving_usd, 2),
                "annual_infer_tokens_b": round((annual_requests * float(tokens_per_request)) / 1e9, 1),
            }
        )
    return rows


def plan_distributed_topology(
    tier: ModelTierSpec,
    gpu: GPUProfile,
    *,
    num_gpus: int = 8,
    seq_len: int = 4096,
    micro_batch_seqs: int = 8,
    global_batch_tokens: int = 524_288,
    optimizer: str = "muon_adamw",
    activation_checkpointing: bool = False,
    strategy: str = "auto",
) -> dict[str, Any]:
    """Estimate memory breakdown, comm overhead, tok/s, and DDP vs FSDP2 recommendation."""
    if num_gpus <= 0 or micro_batch_seqs <= 0 or seq_len <= 0:
        raise ValueError("num_gpus, micro_batch_seqs, and seq_len must be positive")

    counts = tier.parameter_counts()
    n_total = float(counts["total_params"])
    n_non_emb = float(counts["non_embed_backbone_params"])

    # Static bytes per parameter:
    # - BF16 weights: 2B
    # - FP32 master weights: 4B
    # - BF16 gradients: 2B
    # - Optimizer state: AdamW uses 8B (m+v FP32); MuonAdamW hybrid uses ~4.5B average
    opt_bytes_per_param = 4.5 if optimizer == "muon_adamw" else 8.0

    # Activation memory per GPU (bytes):
    # With selective/full checkpointing only layer inputs (2*B*S*H) + saved flash states remain;
    # without checkpointing ~ (10 * H + 4 * I) * B * S * L bytes in BF16.
    toks_per_micro = micro_batch_seqs * seq_len
    if activation_checkpointing:
        act_bytes = float(tier.num_layers) * float(toks_per_micro) * float(tier.hidden_size) * 4.0
    else:
        act_bytes = (
            float(tier.num_layers)
            * float(toks_per_micro)
            * (10.0 * float(tier.hidden_size) + 4.0 * float(tier.intermediate_size))
            * 2.0
        )

    def _mem_gb(mode: str) -> dict[str, float]:
        if mode == "ddp":
            static_bytes = n_total * (2.0 + 4.0 + 2.0 + opt_bytes_per_param)
        elif mode == "fsdp2_zero2":
            # Shards optimizer states + grads across num_gpus; keeps unsharded BF16 params during step
            sharded = n_total * (4.0 + 2.0 + opt_bytes_per_param) / float(num_gpus)
            static_bytes = n_total * 2.0 + sharded
        else:
            # fsdp2_zero3: shards params + grads + opt states; keeps 1 layer buffer unsharded
            layer_p = n_non_emb / max(1, tier.num_layers)
            static_bytes = (
                n_total * (2.0 + 4.0 + 2.0 + opt_bytes_per_param) / float(num_gpus)
                + layer_p * 4.0
            )
        total_gb = (static_bytes + act_bytes) / (1024.0 ** 3)
        return {
            "static_gb": round(static_bytes / (1024.0 ** 3), 2),
            "activation_gb": round(act_bytes / (1024.0 ** 3), 2),
            "total_gb": round(total_gb, 2),
            "headroom_gb": round(gpu.vram_gb - total_gb, 2),
        }

    ddp_mem = _mem_gb("ddp")
    fsdp2_mem = _mem_gb("fsdp2_zero2")

    # Communication time vs compute time per global step
    grad_accum = max(1, math.ceil(float(global_batch_tokens) / float(toks_per_micro * num_gpus)))
    actual_global_tokens = grad_accum * toks_per_micro * num_gpus

    flops_per_tok = tier.training_flops_per_token(
        seq_len=seq_len, activation_checkpointing=activation_checkpointing
    )
    step_flops = float(actual_global_tokens) * flops_per_tok

    if strategy == "auto":
        # Prefer DDP when fits with >= 18% VRAM headroom (especially on PCIe); use FSDP2 otherwise.
        chosen = "ddp" if ddp_mem["headroom_gb"] >= 0.18 * gpu.vram_gb else "fsdp2_zero2"
    else:
        chosen = strategy

    active_mem = ddp_mem if chosen == "ddp" else fsdp2_mem
    raw_mfu = gpu.expected_mfu_ddp if chosen == "ddp" else gpu.expected_mfu_fsdp2
    # Small PCIe penalty when FSDP2 runs per-layer collective ops without NVLink
    if chosen.startswith("fsdp2") and gpu.interconnect.startswith("pcie"):
        raw_mfu *= 0.92

    achieved_flops_per_s = float(num_gpus) * float(gpu.bf16_tflops) * 1e12 * raw_mfu
    # Add un-overlapped comm estimate for DDP allreduce or FSDP2 per-layer scatter/gather
    if num_gpus > 1 and gpu.allreduce_bw_gbps > 0:
        ring_bytes = 2.0 * n_total * 2.0  # 2 * model_bf16_bytes
        if chosen == "ddp":
            comm_s = (ring_bytes / 1e9) / gpu.allreduce_bw_gbps
            overlap_exposed_s = 0.25 * comm_s  # bucketed backward overlap
        else:
            # FSDP2 gathers params + reduces grads per block
            comm_s = (2.0 * ring_bytes / 1e9) / gpu.allreduce_bw_gbps
            overlap_exposed_s = 0.45 * comm_s
    else:
        overlap_exposed_s = 0.0

    compute_s = step_flops / max(1.0, achieved_flops_per_s)
    step_s = compute_s + overlap_exposed_s
    effective_mfu = raw_mfu * (compute_s / max(1e-9, step_s))
    tok_per_sec = float(actual_global_tokens) / max(1e-9, step_s)

    return {
        "tier": tier.name,
        "gpu": gpu.name,
        "num_gpus": int(num_gpus),
        "seq_len": int(seq_len),
        "micro_batch_seqs": int(micro_batch_seqs),
        "grad_accum": grad_accum,
        "actual_global_batch_tokens": actual_global_tokens,
        "optimizer": optimizer,
        "activation_checkpointing": activation_checkpointing,
        "recommended_strategy": chosen,
        "ddp_memory": ddp_mem,
        "fsdp2_memory": fsdp2_mem,
        "selected_memory": active_mem,
        "fits_in_vram": active_mem["headroom_gb"] > 2.0,
        "step_seconds": round(step_s, 3),
        "comm_exposed_fraction": round(overlap_exposed_s / max(1e-9, step_s), 4),
        "effective_mfu": round(effective_mfu, 4),
        "tokens_per_sec": round(tok_per_sec, 1),
        "tokens_per_hour_m": round((tok_per_sec * 3600.0) / 1e6, 2),
    }


def plan_checkpoint_streaming(
    tier: ModelTierSpec,
    *,
    dph_usd: float,
    tokens_per_sec: float,
    checkpoint_interval_steps: int = 1000,
    global_batch_tokens: int = 524_288,
    keep_last_k_hot: int = 3,
    shm_budget_gb: float = 128.0,
    dataset_stage_gb: float = 48.0,
    hf_upload_mbps: float = 400.0,
) -> dict[str, Any]:
    """Model `/dev/shm` dataset + checkpoint streaming (`Vast <-> HF Bucket -> R2`) with 0 Hub NAT."""
    counts = tier.parameter_counts()
    n_total = float(counts["total_params"])
    # Export bundle (BF16 safetensors ~2B/param) + resume checkpoint (FP32 weights+opt ~10.5B/param)
    export_gb = (n_total * 2.0) / (1024.0 ** 3)
    resume_ckpt_gb = (n_total * 10.5) / (1024.0 ** 3)

    step_tokens = float(global_batch_tokens)
    seconds_per_step = step_tokens / max(1.0, float(tokens_per_sec))
    interval_seconds = float(checkpoint_interval_steps) * seconds_per_step

    upload_mb = resume_ckpt_gb * 1024.0
    # hf_upload_mbps is megabytes/sec when HF_XET_HIGH_PERFORMANCE=1
    upload_seconds = upload_mb / max(1.0, float(hf_upload_mbps))
    async_overhead_pct = min(100.0, 100.0 * upload_seconds / max(1.0, interval_seconds))

    hot_ckpt_footprint_gb = float(keep_last_k_hot) * resume_ckpt_gb
    total_shm_used_gb = float(dataset_stage_gb) + hot_ckpt_footprint_gb

    return {
        "tier": tier.name,
        "relay_via_testforge_hub": False,  # Strict AGENTS.md Sec 2/3 rule ($0.045/GiB NAT avoidance)
        "hot_dataset_stage_path": "/dev/shm/pretrain_data",
        "hot_ckpt_stage_path": "/dev/shm/pretrain_ckpts",
        "primary_bucket_uri": "hf://buckets/ericlewis/tern-decisions-master-v20-bucket/pretrain_runs/",
        "r2_mirror_cmd": ".venv/bin/python scripts/sync_bucket_to_r2.py --prefix pretrain_runs/ --workers 8",
        "export_bundle_gb": round(export_gb, 2),
        "resume_checkpoint_gb": round(resume_ckpt_gb, 2),
        "checkpoint_interval_steps": int(checkpoint_interval_steps),
        "checkpoint_interval_minutes": round(interval_seconds / 60.0, 2),
        "async_upload_seconds": round(upload_seconds, 1),
        "upload_duty_pct": round(async_overhead_pct, 2),
        "shm_dataset_gb": round(dataset_stage_gb, 2),
        "shm_hot_ckpts_gb": round(hot_ckpt_footprint_gb, 2),
        "shm_total_used_gb": round(total_shm_used_gb, 2),
        "shm_fits": total_shm_used_gb <= float(shm_budget_gb) * 0.85,
        "cost_per_checkpoint_interval_usd": round((interval_seconds / 3600.0) * float(dph_usd), 3),
    }


def plan_budget_tier_allocation(
    budget_usd: float,
    *,
    tier: ModelTierSpec,
    gpu: GPUProfile,
    dph_usd: float,
    num_gpus: int = 8,
    seq_len: int = 4096,
    micro_batch_seqs: int = 8,
    global_batch_tokens: int = 524_288,
    reserve_eval_fraction: float = 0.08,
    law: ChinchillaPowerLaw | None = None,
) -> dict[str, Any]:
    """Translate a dollar budget (`$250`, `$1,000`, `$5,000`) into GPU-hours, tokens, and loss."""
    if budget_usd <= 0 or dph_usd <= 0:
        raise ValueError("budget_usd and dph_usd must be positive")
    topo = plan_distributed_topology(
        tier,
        gpu,
        num_gpus=num_gpus,
        seq_len=seq_len,
        micro_batch_seqs=micro_batch_seqs,
        global_batch_tokens=global_batch_tokens,
    )
    train_budget_usd = float(budget_usd) * (1.0 - float(reserve_eval_fraction))
    eval_reserve_usd = float(budget_usd) * float(reserve_eval_fraction)
    train_hours = train_budget_usd / float(dph_usd)
    total_tokens = float(topo["tokens_per_sec"]) * train_hours * 3600.0

    counts = tier.parameter_counts()
    n_non_emb = float(counts["non_embed_backbone_params"])
    active_law = law or ChinchillaPowerLaw()
    pred_loss = active_law.predict_loss(n_non_emb, total_tokens)

    return {
        "budget_usd": round(float(budget_usd), 2),
        "train_budget_usd": round(train_budget_usd, 2),
        "eval_and_ckpt_reserve_usd": round(eval_reserve_usd, 2),
        "tier": tier.name,
        "gpu": gpu.name,
        "dph_usd": round(float(dph_usd), 2),
        "train_hours": round(train_hours, 2),
        "gpu_hours": round(train_hours * float(num_gpus), 1),
        "tokens_per_sec": topo["tokens_per_sec"],
        "total_tokens_b": round(total_tokens / 1e9, 2),
        "tokens_per_non_embed_param": round(total_tokens / max(1.0, n_non_emb), 1),
        "tokens_per_backbone_param": round(total_tokens / max(1.0, float(counts["backbone_params"])), 1),
        "predicted_pretrain_loss": round(pred_loss, 4),
        "recommended_strategy": topo["recommended_strategy"],
        "effective_mfu": topo["effective_mfu"],
    }


def fit_loss_to_di03_bridge(
    calibration_points: Sequence[tuple[float, float]],
) -> dict[str, Any]:
    """Fit a linear + logistic-bounded bridge predicting DI 0.3 skill from proxy loss/probe score.

    Accepts pairs `(proxy_loss, di03_skill)` from Spark `$0/hr` probe runs or saved
    ablation checkpoints, returning slope, intercept, R^2, MAE, and rank correlations.
    """
    if len(calibration_points) < 3:
        raise ValueError("Need at least 3 (proxy_loss, di03_skill) points to calibrate bridge")
    xs = np.asarray([float(p[0]) for p in calibration_points], dtype=np.float64)
    ys = np.asarray([float(p[1]) for p in calibration_points], dtype=np.float64)

    design = np.column_stack([xs, np.ones_like(xs)])
    coef, _, _, _ = np.linalg.lstsq(design, ys, rcond=None)
    slope, intercept = float(coef[0]), float(coef[1])
    preds = slope * xs + intercept

    ss_res = float(np.sum((ys - preds) ** 2))
    ss_tot = float(np.sum((ys - np.mean(ys)) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 1e-12 else 0.0
    mae = float(np.mean(np.abs(ys - preds)))

    return {
        "n_points": len(calibration_points),
        "slope": round(slope, 4),
        "intercept": round(intercept, 4),
        "r2": round(r2, 4),
        "mae": round(mae, 3),
        "pearson_r": round(_pearson(xs.tolist(), ys.tolist()), 4),
        "spearman_rho": round(_spearman(xs.tolist(), ys.tolist()), 4),
        "kendall_tau": round(_kendall_tau_b(xs.tolist(), ys.tolist()), 4),
    }


def predict_di03_from_proxy(bridge: Mapping[str, Any], proxy_loss: float) -> float:
    """Predict clamped DI 0.3 `[0, 100]` score from a calibrated proxy loss bridge."""
    raw = float(bridge["slope"]) * float(proxy_loss) + float(bridge["intercept"])
    return round(max(0.0, min(100.0, raw)), 2)


def build_spark_proxy_ladder_spec() -> list[dict[str, Any]]:
    """Return the 4-rung `$0/hr` DGX Spark proxy evaluation ladder predicting final DI 0.3."""
    return [
        {
            "rung": 1,
            "name": "mlm_and_lean_start_loss",
            "cost_usd_hr": 0.0,
            "target_dataset": "configs/from_scratch_mixture_v1.json (heldout 2k packed)",
            "wall_budget_spark_min": 2.0,
            "gates": ["finite_bf16_loss", "isoflop_monotone_drop"],
        },
        {
            "rung": 2,
            "name": "di_rep2k_plus_fixed1k",
            "cost_usd_hr": 0.0,
            "target_dataset": "~/bucket/ablation_20261129/herb150m_rep_eval/rep-2k.jsonl.gz + fixed-1k.jsonl.gz",
            "wall_budget_spark_min": 4.0,
            "gates": ["rep2k_tracks_full_di03_spearman>=0.90", "no_option_order_collapse"],
        },
        {
            "rung": 3,
            "name": "entity_negation_calibration_probe",
            "cost_usd_hr": 0.0,
            "target_dataset": "entity_other_v1/eval_sealed.jsonl + v11_val_balanced.parquet + negation_noul_v1",
            "wall_budget_spark_min": 3.0,
            "gates": ["decisive_entity_pair_acc>=0.85", "other_fp<=0.10", "ece<=0.03"],
        },
        {
            "rung": 4,
            "name": "adapter_and_span_canary",
            "cost_usd_hr": 0.0,
            "target_dataset": "span_eval_sealed_v1/manifest_sealed_v1.jsonl + router_lora_v2",
            "wall_budget_spark_min": 3.0,
            "gates": ["off_adapter_max_abs_diff==0.0", "scalar_rank_gate_0d_fp32"],
        },
    ]


def summarize_tier_table() -> list[dict[str, Any]]:
    """Build a summary table across all 4 locked System One foundation model tiers."""
    rows: list[dict[str, Any]] = []
    for key in ("herb_50m_proxy", "herb_150m", "herb_380m", "herb_500m"):
        spec = HERB_FOUNDATION_TIERS[key]
        counts = spec.parameter_counts()
        chinchilla_tokens = counts["non_embed_backbone_params"] * 20
        overtrain_150x_tokens = counts["non_embed_backbone_params"] * 150
        rows.append(
            {
                "tier": spec.name,
                "layers": spec.num_layers,
                "hidden_size": spec.hidden_size,
                "intermediate_size": spec.intermediate_size,
                "heads_kv": f"{spec.num_attention_heads}/{spec.num_key_value_heads}",
                "backbone_params_m": round(counts["backbone_params"] / 1e6, 2),
                "non_embed_params_m": round(counts["non_embed_backbone_params"] / 1e6, 2),
                "total_params_m": round(counts["total_params"] / 1e6, 2),
                "chinchilla_20x_tokens_b": round(chinchilla_tokens / 1e9, 2),
                "overtrain_150x_tokens_b": round(overtrain_150x_tokens / 1e9, 2),
                "rust_servable_day_zero": spec.rust_servable_day_zero,
            }
        )
    return rows


def to_json_summary() -> dict[str, Any]:
    """Return a full JSON-serializable scaling & topology summary across tiers."""
    tiers = summarize_tier_table()
    budget_matrix = {
        f"${int(b)}": [
            plan_budget_tier_allocation(
                b,
                tier=HERB_FOUNDATION_TIERS[t],
                gpu=HARDWARE_PROFILES["rtx_pro_6000_8x"],
                dph_usd=12.80,
            )
            for t in ("herb_150m", "herb_380m", "herb_500m")
        ]
        for b in (250.0, 1000.0, 5000.0)
    }
    return {
        "tiers": tiers,
        "spark_proxy_ladder": build_spark_proxy_ladder_spec(),
        "sample_8x_rtx_pro_6000_budget_matrix": budget_matrix,
        "tier_specs": {k: asdict(v) for k, v in HERB_FOUNDATION_TIERS.items()},
    }
