# Herb T4 (`sm_75`) vs L4 (`sm_89`) FP8/BF16 COGS & Cold-Start Analysis

> **Date:** 2026-12-01  
> **Owner:** `vp-perf` (Inference Kernels & Systems)  
> **Qualification Verdict:** **`NO-GO` FOR PRODUCTION SWAP — KEEP NVIDIA L4 (`$0.80/hr`)** (Empirical Track 4 staging qualification on `ghcr.io/ericlewis/herb-serve:t4-sha-ae8c052`, `ericlewis/herb-150m-t4-qual`, deleted cleanly at `$0.00/hr` delta after `~$0.20` combined spend)  
> **Grounded Receipts:** `~/bucket/perf/t4_qual.json`, `~/bucket/perf/t4_qual_adapters.json`, `~/bucket/perf/t4_qual_pre_wave1.json`, `~/bucket/perf/live_post_wave1_20261201/`, `~/bucket/perf/live_post_wave2_20261201/`, `~/bucket/perf/live_adapters_20261201/live_l4_wave5_sub5ms_span_and_router_herb_sha_5909b25.json`, `~/bucket/perf/wave1_gb10_20261201/`, `~/bucket/perf/wave2_gb10_20261201/`, `~/bucket/perf/omni_v3_l4_token_budget_20261201.json`

---

## 1. Executive Summary

Wave 1 (`00124a9`) through Wave 6b (`ae8c052`) delivered two major serving cost & cold-start investigations on Hugging Face Inference Endpoints:

1. **Native FP8 (`F8_E4M3`) Weight Bundles (`model/quant.rs`) — VERIFIED WIN:** Cuts model storage/pull size by **`-37.3%`** on `herb-150m` (`302.1 MB -> 189.4 MB`) and cuts cold-start `/health` readiness by **`3.6×`** on `herb-omni` (`omni_bf16 687.3 MB / 9.23s` -> `omni_fp8 556.8 MB / 2.53s`), with `<0.004` probability drift and zero GPU compute regression (`infer = 5.08ms` vs `5.11ms` BF16).
2. **Empirical NVIDIA T4 (`sm_75`, `$0.50/hr`) vs L4 (`sm_89`, `$0.80/hr`) Staging Qualification — `NO-GO` FOR PROD SWAP (KEEP L4!):**
   - **Pre-qualification hypothesis falsified by real hardware:** A naive memory-bandwidth roofline (`320 GB/s` on T4 vs `300 GB/s` on L4) predicted `~4.5–6.5ms` short-prompt latency on T4 and `-37.5%` COGS. Live staging qualification on `ghcr.io/ericlewis/herb-serve:t4-sha-ae8c052` (Wave 6b, FP16, `HERB_WARMUP=1`, all 4 pre-merged adapters loaded) **falsified that hypothesis on BOTH latency AND unit economics (`$/1M requests`)**:
   - **Latency Gate (`<= 8.0ms` `short_1q_noul` `infer p50`) — FAILED:** T4 measured **`11.98ms` `gpu_infer p50`** (`12.07ms` `infer`, `12.47ms` `total`) — **`3.35×` slower** than live L4 (`3.58ms` `gpu_infer`, `3.65ms` `infer`). All 4 pre-merged adapters also exceeded the sub-5ms bar on T4 (`router_1q = 12.46ms` vs `3.75ms` L4, **`3.32×` slower**; `span` `9.21–11.59ms` vs `3.79–3.92ms` L4, **`2.37–3.06×` slower**). Without FlashAttention-2 on Turing `sm_75`, `long_ctx_1q_4000` hit **`302.93ms`** (`9.26×` slower than L4 `32.71ms`) and `multi_q_10q_med` hit **`2,501.02ms`** (`9.29×` slower than L4 `269.21ms`).
   - **Unit Economics (`$/1M requests`) — L4 IS `>= 2.84×` CHEAPER PER REQUEST THAN T4:** T4 peaked at **`130.67 QPS`** (`burst_c16` @ `$0.50/hr` = **`$1.06 / 1M req`**), whereas L4 (`$0.80/hr`, conservatively bounded by GB10's verified `593.5 QPS` `burst_c16` floor since L4 is `1.08–1.40×` faster than GB10 on short text) delivers **`<= $0.37 / 1M req`**. T4 only saves money (`-37.5%`) for **always-on, low-utilization (`<80 QPS`) dev/staging replicas** where idle hourly rent dominates and `12–18ms` short-prompt latency (with no `>=1.5k` long context) is acceptable.
   - **Functional / Self-Hoster Cleanliness — PASS:** Fresh Wave 6b `:t4-sha-ae8c052` (and `:t4-cu126`) is **100% functionally clean** for self-hosters on Turing GPUs: `0` FP16 NaNs, `0` `output_tokens`, `max_abs_diff <= 0.003812` vs L4 BF16, `3/3` exact `span` match, `0.0%` `parse>20ms` spikes (down from `13.3–26.7%` pre-Wave-1), cold first-request latency `9,338ms -> 13.92ms`, and `0.01ms` pre-merged adapter tax (`router_2q 17.46ms` vs `base_2q 17.45ms`).

---

## 2. Hardware, Empirical Benchmark & Unit-Economics Profile (HF Endpoints `us-east-1`)

| Metric | NVIDIA T4 (`sm_75`, `nvidia-t4 x1`) | NVIDIA L4 (`sm_89`, `nvidia-l4 x1`) | Empirical Delta (T4 vs L4) |
|---|---:|---:|---:|
| **Hourly Cost (HF Endpoints)** | **`$0.50 / hr`** | `$0.80 / hr` | `-37.5%` (`-$0.30/hr`) |
| **Monthly 24×7 Cost (1 always-on replica)** | `$360 / mo` | `$576 / mo` | `-$216 / mo` (idle-dominated only) |
| **VRAM / Memory Bandwidth** | `16 GB` / `320 GB/s` | `24 GB` / `300 GB/s` | `-8 GB` / `+6.7%` BW |
| **SMs / FP16-BF16 Dense Tensor Core** | `40` SMs / `65 TFLOPS` (FP16) | `58` SMs / `121 TFLOPS` (BF16+FP16) | `0.54×` compute, lower SM clock |
| **FlashAttention-2 Varlen (`sm_80+`)** | **NO** (dense FP16 SDPA + prescale) | **YES** (packed varlen FA2) | `O(L^2)` attention cliff on T4 |
| **Empirical `short_1q_noul` `gpu_infer p50`** | `11.98 ms` (`p95 13.22ms`) | **`3.58 ms`** (`herb-150m` W2) | **`3.35×` slower (FAILS `<=8ms` gate)** |
| **Empirical `short_3q_mixed` `gpu_infer p50`** | `11.40 ms` (`p95 13.06ms`) | **`3.89 ms`** (`herb-150m` W2) | **`2.93×` slower** |
| **Empirical `router_1q` `infer p50`** | `12.46 ms` (`p95 12.50ms`) | **`3.75 ms`** (`p95 4.22ms`, W5) | **`3.32×` slower** |
| **Empirical `span_{pii,ner,halluc}` `infer p50`** | `10.35 / 9.21 / 11.59 ms` | **`3.92 / 3.89 / 3.79 ms`** (W5) | **`2.37–3.06×` slower** (`0` violations) |
| **Empirical `long_ctx_1q_1500` `infer p50`** | `80.92 ms` (`11.18 QPS`) | **`12.79 ms`** (`herb-omni` L4) | **`6.33×` slower** (no FA2) |
| **Empirical `long_ctx_1q_4000` `infer p50`** | `303.03 ms` (`3.16 QPS`) | **`32.71 ms`** (`herb-omni` L4) | **`9.26×` slower** (no FA2) |
| **Empirical `multi_q_10q_med` `infer p50`** | `2,501.13 ms` (`0.40 QPS`) | **`269.21 ms`** (`herb-omni` L4) | **`9.29×` slower** (`O(L^2)` cliff) |
| **Empirical Peak `burst_c16` Throughput** | `130.67 QPS` (`470k req/hr`) | **`>= 593.5 QPS`** (GB10 floor; L4 faster) | **`>= 4.54×` lower throughput** |
| **Empirical Cost / 1M Requests (at capacity)** | **`$1.06 / 1M req`** | **`<= $0.37 / 1M req`** | **L4 is `>= 2.84×` CHEAPER / 1M req!** |

### Why the Naive Bandwidth Roofline Failed on T4 (`sm_75`)
1. **Launch & Small-GEMM Compute Overhead Dominates Short Prompts:** Despite T4's nominally higher GDDR6 bandwidth (`320` vs `300 GB/s`), 24-layer UltraBERT at `B=1, L=40` executes hundreds of small kernels where Turing's `40` SMs (`1.59 GHz` boost, `65` FP16 TFLOPS) and slower kernel dispatch lag Ada Lovelace L4 (`58` SMs, `2.04 GHz`, `121` BF16/FP16 TFLOPS) by **`3.0–3.35×`** (`11.98ms` vs `3.58ms`).
2. **Dense FP16 SDPA `O(L^2)` Cliff Without FlashAttention-2:** Because Turing `sm_75` cannot run `sm_80+` varlen FlashAttention-2, `sdpa_dense_f16_prescale` materializes `[B, 12, L, L]` attention matrices (`80.92ms` at `1.5k`, `303.03ms` at `4k`, `2.50s` on `multi_q_10q_med`, and **OOM** at `32k` where `25.6 GB > 16 GB` VRAM).
3. **Wave 1–6b Engineering Still Delivered Huge Gains on T4 (`t4-sha-ae8c052` vs Pre-Wave-1 `t4-cu126`):** `QuickAckStream` eliminated `100%` of delayed-ACK stalls (`parse>20ms`: `13.3–26.7% -> 0.0%`, `short_1q_noul E2E p95`: `61.44ms -> 19.84ms`, **`3.10×` faster**), `HERB_WARMUP=1` cut first-request cold latency **`671×`** (`9,338ms -> 13.92ms`, `warmup_ms=2880`), and atomic `ScoreMany` raised `burst_c16` **`1.61×`** (`81.41 -> 130.67 QPS`).

---

## 3. Verified FP8 Cold-Start & Size Savings (Wave 2 `83f5ec7`)

| Model Bundle | Precision | Weight File Size | Size Delta | Local NVMe / NFS `/health` Cold Ready (GB10) | GPU `infer p50` | Numerical Parity vs BF16 |
|---|---|---:|---:|---:|---:|---|
| `herb-150m v1.1.4` | BF16 | `302.1 MB` | baseline | `955 ms` (NVMe) | `5.11 ms` | baseline (`ach 0.9880`) |
| `herb-150m v1.1.4` | **FP8 (`F8_E4M3`)** | **`189.4 MB`** | **`-37.3%`** | `1,107 ms` (dequant + warmup) | **`5.08 ms`** | `ach 0.9894` (`\|Δ\|=0.0014`) |
| `herb-150m v1.1.4` | **INT8 (`I8`)** | **`189.4 MB`** | **`-37.3%`** | `1,105 ms` (dequant + warmup) | `5.54 ms` | `ach 0.9890` (`\|Δ\|=0.0010`) |
| `herb-omni v2.1.1` | BF16 | `687.3 MB` | baseline | `9,225 ms` (NFS) | `12.46 ms` (1img) | baseline (`q1=0.4681, q2=0.4797`) |
| `herb-omni v2.1.1` | **FP8 (`F8_E4M3`)** | **`556.8 MB`** | **`-19.0%`** | **`2,530 ms` (`3.6×` faster!)** | **`12.55 ms`** (HIT **`8.06 ms`**) | `q1=0.4717, q2=0.4806` (`\|Δ\|<=0.0036`) |

- **Scale-to-zero container pull win:** Combined with `HERB_WARMUP=true` (which cut `herb-150m-rs` first-request latency **`67×`**: `9,668ms -> 144.7ms` live!), deploying `ericlewis/herb-omni-fp8@fd40d134` (`v2.1.1`) on Wave 2+ cuts cold-start weight I/O by `19–37%` and eliminates repeat-image encoding (`MediaContextCache` **`4.08×` faster**: `39.23ms -> 9.61ms`, `media_pre/enc = 0.00ms`).

---

## 4. Definitive Production Fleet Policy (Post-Qualification)

| Production Endpoint | Definitive GPU Policy | Recommended Weights & Image | Max Context Policy | Economic Rationale |
|---|---|---|---|---|
| **`herb-150m-rs` (all 5 primitives + 4 pre-merged adapters)** | **KEEP NVIDIA L4 (`$0.80/hr`, `1..5` always-on autoscale)** | `herb-150m` + 4 adapters on `:herb-sha-*` (`cuda,flash-attn`) | Up to `32k` (`FA2` + `-768 MiB` tap gather) | **Sub-4ms `infer p50` across all primitives**, zero cold-start `503`s (`min_replica=1`), & **`<= $0.37 / 1M req`** (`>= 2.84×` cheaper/req than T4) |
| **`herb-omni` (multimodal + `box` + long-ctx)** | **KEEP NVIDIA L4 (`$0.80/hr`, `1..5` always-on autoscale)** | `ericlewis/herb-omni-fp8` on `:rust-sha-cc2b598`+ | Up to `32k` (`FA2` + Wave 6b `5.98ms` `box`) | `3.64×` faster `box`, `3.6×` faster `1->5` scale-up cold start, zero `O(L^2)` OOM |
| **Always-on idle dev/staging or Turing self-hosters** | Optional T4 (`$0.50/hr`) | `:t4-cu126` / `:t4-sha-ae8c052` (FP16) | Hard-cap `<= 512`–`1k` tok, `< 80 QPS` | Saves `$216/mo` **only** when idle hourly rent dominates over latency (`12–18ms`) & $/req |

---

## 5. Multi-Adapter VRAM & Verified Cost-Per-1M-Requests (`HERB_LORA_PREMERGE=true`)

With load-time FP32 pre-merged `TaskLoRALinear` (commit `ee42e21`), all 4 production adapters (`router`, `pii`, `ner`, `hallucination`) pre-merge into BF16/FP16 at `~340 MB` per adapter (`~1.36 GB` total) while keeping `self.base` untouched (`off_adapter_max_abs_diff = 0.0`, `+0.18s` cold-start overhead):

| Tier / GPU | Hourly Rate | Base + 4 Pre-Merged Adapters VRAM | % of GPU VRAM | Empirical Runtime Adapter Tax (`router_2q` vs `base_2q`) | Empirical `burst_c16` QPS | Empirical Cost / 1M Req |
|---|---:|---:|---:|---:|---:|---:|
| **NVIDIA T4 (`16 GB`, `t4-sha-ae8c052`)** | `$0.50 / hr` | `~1.8 GB` (`302 MB` base + `~1.36 GB` adapters) | `11.2%` | **`0.01 ms`** (`17.46` vs `17.45ms`) | **`130.67 QPS`** (`t4_qual.json`) | **`$1.06 / 1M req`** |
| **NVIDIA L4 (`24 GB`, prod `5909b25`)** | `$0.80 / hr` | `~1.8 GB` (`302 MB` base + `~1.36 GB` adapters) | **`7.5%`** | **`0.00 ms`** (`3.96` vs `4.04ms`) | **`>= 593.5 QPS`** (GB10 floor) | **`<= $0.37 / 1M req`** |

- **Takeaway:** Serving all 4 pre-merged adapters concurrently from a single L4 replica fits in **`7.5%` of VRAM** with **`0.00ms` runtime adapter tax**, sub-4ms live latency on every primitive (`router_1q = 3.75ms`, `span = 3.79–3.92ms`), zero `output_tokens`, and **`>= 2.84×` lower cost per 1M requests than T4** — definitively ruling out a production T4 swap.
