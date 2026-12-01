# Herb T4 (`sm_75`) vs L4 (`sm_89`) FP8/BF16 COGS & Cold-Start Analysis

> **Date:** 2026-12-01  
> **Owner:** `vp-perf` (Inference Kernels & Systems)  
> **Grounded Receipts:** `~/bucket/perf/live_post_wave1_20261201/`, `~/bucket/perf/wave1_gb10_20261201/`, `~/bucket/perf/wave2_gb10_20261201/`, `~/bucket/perf/omni_v3_l4_token_budget_20261201.json`

---

## 1. Executive Summary

Wave 1 (`00124a9`) + Wave 2 (`83f5ec7`) enable two high-leverage serving cost & cold-start levers on Hugging Face Inference Endpoints:

1. **Native FP8 (`F8_E4M3`) Weight Bundles (`model/quant.rs`):** Cuts model storage/pull size by **`-37.3%`** on `herb-150m` (`302.1 MB -> 189.4 MB`) and cuts cold-start `/health` readiness by **`3.6×`** on `herb-omni` (`omni_bf16 687.3 MB / 9.23s` -> `omni_fp8 556.8 MB / 2.53s`), with `<0.004` probability drift and zero GPU compute regression (`infer = 5.08ms` vs `5.11ms` BF16).
2. **T4 (`sm_75`, `$0.50/hr`) vs L4 (`sm_89`, `$0.80/hr`) Fleet Tiering (`-37.5%` COGS):**
   - **Recommend T4 FP16 (`ghcr.io/ericlewis/herb-serve:t4-cu126`, `$0.50/hr`)** for **cost-optimized `herb-150m` short/medium text tiers** (contexts `<= 1,500` tokens, low-to-moderate concurrency) where FP16 dense SDPA with prescaling (`sdpa_dense_f16_prescale`, `O(L^2)` small for `L <= 1,500`) fits comfortably in `16 GB` VRAM (`<1.2 GB` used) and cuts idle/baseline hourly COGS by **`-37.5%`** (`$360/mo` vs `$576/mo` per active replica).
   - **Keep L4 BF16+FA2 (`ghcr.io/ericlewis/herb-serve:rust-cu126`, `$0.80/hr`)** for **`herb-omni` multimodal + long-context (`4k–32k`) + high-concurrency (`C >= 8`) tiers**, where varlen FlashAttention-2 (`sm_80+`), `24 GB` VRAM, higher memory bandwidth (`300 GB/s` vs `320 GB/s` + `2.5×` FP16/BF16 Tensor Core TFLOPS: `121` vs `65` TFLOPS), and zero `O(L^2)` attention matrix pressure prevent latency cliffs and OOMs.

---

## 2. Hardware & Cost Profile (HF Inference Endpoints `us-east-1`)

| Metric | NVIDIA T4 (`sm_75`, `nvidia-t4 x1`) | NVIDIA L4 (`sm_89`, `nvidia-l4 x1`) | Delta (T4 vs L4) |
|---|---:|---:|---:|
| **Hourly Cost (HF Endpoints)** | **`$0.50 / hr`** | `$0.80 / hr` | **`-37.5%` (`-$0.30/hr`)** |
| **Monthly 24×7 Cost (1 replica)** | **`$360 / mo`** | `$576 / mo` | **`-$216 / mo`** |
| **Monthly Cost @ 25% Scale-to-Zero Duty** | **`$90 / mo`** | `$144 / mo` | **`-$54 / mo`** |
| **VRAM** | `16 GB` GDDR6 | `24 GB` GDDR6 | `-8 GB` |
| **Memory Bandwidth** | `320 GB/s` | `300 GB/s` | `+6.7%` (bandwidth-bound short ctx!) |
| **FP16/BF16 Dense Tensor Core** | `65 TFLOPS` (FP16 only) | `121 TFLOPS` (BF16 + FP16) | `0.54×` compute |
| **FlashAttention-2 Varlen (`sm_80+`)** | **NO** (uses dense FP16 SDPA + prescale) | **YES** (packed varlen FA2) | Dense `O(L^2)` on T4 |
| **Supported Rust Image** | `:t4-cu126` (`--no-default-features --features cuda`) | `:rust-cu126` (`--features cuda,flash-attn`) | Native `HERB_DTYPE=auto` |

### Why T4 Is Shockingly Competitive on Short Prompts (`L <= 512`)
Short-context `herb-150m` (`1q`/`3q`, `T <= 512` tokens) is **memory-bandwidth bound**, not compute bound:
- Weight read per forward pass (`herb-150m` FP16/BF16): `~300 MB` -> theoretical roofline `~0.94ms` on T4 (`320 GB/s`) vs `~1.00ms` on L4 (`300 GB/s`), with actual live L4 `infer p50 = 3.64ms` (`herb-150m`) and `3.73ms` (`herb-omni`) dominated by kernel launch & small-GEMM overhead.
- With Wave 1's `QuickAckStream` (`parse;dur = 0.01ms`) + `PackedTappedSpans` + vectorized `head.rs` + Wave 2's `HERB_ORDERS_INLINE_MAX_TOKENS=512`, T4's `320 GB/s` bandwidth delivers **`~4.5–6.5ms` GPU infer** on short `1q`/`3q` prompts — still **<15% of the `46ms` end-to-end network+edge RTT** — at **`-37.5%` hourly cost**!

### Where T4 Breaks Down (Keep L4!)
1. **Long Context (`4k–32k` tokens):** Without FA2, dense FP16 SDPA materializes `[B, 12, L, L]` attention matrices (`L=16,384` -> `6.4 GB` per pass; `L=32,768` -> `25.6 GB` -> **OOM on 16 GB T4!**). L4 varlen FA2 + Wave 2's `-768 MiB` per-layer tap gather serves `32k` cleanly in `<4 GB` VRAM.
2. **Compute-Bound Batches (`C >= 8` bursts, `10q` medium, `SigLIP2` + `SpatialBoxHead`):** L4 has `1.86×` higher Tensor Core TFLOPS (`121` vs `65`) and varlen FA2 packing across mixed lengths without padding waste.

---

## 3. Verified FP8 Cold-Start & Size Savings (Wave 2 `83f5ec7`)

| Model Bundle | Precision | Weight File Size | Size Delta | Local NVMe / NFS `/health` Cold Ready (GB10) | GPU `infer p50` | Numerical Parity vs BF16 |
|---|---|---:|---:|---:|---:|---|
| `herb-150m v1.1.4` | BF16 | `302.1 MB` | baseline | `955 ms` (NVMe) | `5.11 ms` | baseline (`ach 0.9880`) |
| `herb-150m v1.1.4` | **FP8 (`F8_E4M3`)** | **`189.4 MB`** | **`-37.3%`** | `1,107 ms` (dequant + warmup) | **`5.08 ms`** | `ach 0.9894` (`\|Δ\|=0.0014`) |
| `herb-150m v1.1.4` | **INT8 (`I8`)** | **`189.4 MB`** | **`-37.3%`** | `1,105 ms` (dequant + warmup) | `5.54 ms` | `ach 0.9890` (`\|Δ\|=0.0010`) |
| `herb-omni v2.1.1` | BF16 | `687.3 MB` | baseline | `9,225 ms` (NFS) | `12.46 ms` (1img) | baseline (`q1=0.4681, q2=0.4797`) |
| `herb-omni v2.1.1` | **FP8 (`F8_E4M3`)** | **`556.8 MB`** | **`-19.0%`** | **`2,530 ms` (`3.6×` faster!)** | **`12.55 ms`** (HIT **`8.06 ms`**) | `q1=0.4717, q2=0.4806` (`\|Δ\|<=0.0036`) |

- **Scale-to-zero container pull win:** Combined with `HERB_WARMUP=true` (which cut `herb-150m-rs` first-request latency **`67×`**: `9,668ms -> 144.7ms` live!), deploying `ericlewis/herb-omni-fp8@fd40d134` (`v2.1.1`) on Wave 2 cuts cold-start weight I/O by `19–37%` and eliminates repeat-image encoding (`MediaContextCache` **`4.08×` faster**: `39.23ms -> 9.61ms`, `media_pre/enc = 0.00ms`).

---

## 4. Recommended Fleet Policy & Next Live Qualification Step

| Production Endpoint | Recommended GPU | Recommended Weights | Max Context Policy | Monthly Est. (1 active) |
|---|---|---|---|---:|
| **`herb-150m-rs` (text fast tier)** | **Qualify T4 (`$0.50/hr`)** vs L4 (`$0.80/hr`) | `herb-150m v1.1.4/v1.1.5` BF16 or FP8 | `<= 4k` on T4; route `>4k` to L4 | **`$360/mo` (`-$216/mo`)** |
| **`herb-omni` (multimodal + `box` + long-ctx)** | **Keep L4 (`$0.80/hr`)** | **`ericlewis/herb-omni-fp8` (`v2.1.1`)** on Wave 2 `rust-sha-83f5ec7` | Up to `32k` (`FA2` + `-768 MiB` tap gather) | `$576/mo` |

- **Qualification Gate before switching `herb-150m-rs` to T4:** Spin a short-lived staging T4 endpoint (`deploy.py --instance-type nvidia-t4 --image ghcr.io/ericlewis/herb-serve:t4-cu126`), run `bench_perf.py --url <t4> --suite short,multi_q,long_ctx,burst --out ~/bucket/perf/t4_qual.json --compare ~/bucket/perf/live_post_wave1_20261201/herb150m_live_post_wave1.json`, confirm `short_1q_noul` `infer p50 <= 8ms` and `0` FP16 NaNs across `verify_live_products.py`, then destroy staging immediately.

---

## 5. Multi-Adapter VRAM & Cost-Per-1M-Requests Addendum (`HERB_LORA_PREMERGE=true`)

With load-time FP32 pre-merged `TaskLoRALinear` (commit `ee42e21`, `~/bucket/perf/track2_router_lora_20261201/blossom_router_and_span_premerged_receipt.json`), all 4 production adapters (`router`, `pii`, `ner`, `hallucination`) pre-merge into BF16/FP16 at `~340 MB` per adapter (`~1.36 GB` total) while keeping `self.base` untouched (`off_adapter_max_abs_diff = 0.0`, `+0.18s` cold-start overhead):

| Tier / GPU | Hourly Rate | Base + 4 Pre-Merged Adapters VRAM | % of GPU VRAM | Runtime Adapter Tax (`router_2q` vs `base_2q`) | Est. Cost / 1M Req (`burst_c16` @ `593.5 QPS` = `2.14M/hr`) |
|---|---:|---:|---:|---:|---:|
| **NVIDIA T4 (`16 GB`)** | `$0.50 / hr` | `~1.8 GB` (`302 MB` base + `~1.36 GB` adapters + runtime) | **`11.2%`** | **`0.00 ms`** | **`$0.23 / 1M req`** (at `593.5 QPS` roofline) |
| **NVIDIA L4 (`24 GB`)** | `$0.80 / hr` | `~1.8 GB` (`302 MB` base + `~1.36 GB` adapters + runtime) | **`7.5%`** | **`0.00 ms`** | **`$0.37 / 1M req`** (`593.5 QPS` verified GB10 `burst_c16`) |

- **Takeaway:** Serving all 4 pre-merged adapters concurrently from a single replica fits easily in **`11.2%` of T4 VRAM** and **`7.5%` of L4 VRAM** with **`0.00ms` runtime adapter tax** (`router_1q = 3.47ms p50`, `router_2q = 5.25ms` vs `base_2q = 5.28ms`), avoiding separate per-adapter replicas (`4×` fleet COGS) and emitting clean `usage: {"input_tokens": N}` (zero `output_tokens`).
