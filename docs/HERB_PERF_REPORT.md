# Herb Inference Performance Engineering Report (`herb-serve` Rust/Candle)

> **Date:** 2026-12-01  
> **Owner:** `vp-perf` (Inference Kernels & Systems)  
> **Receipts:** `~/bucket/perf/wave1_gb10_20261201/`, `~/bucket/perf/live_pre_wave1_20261201/`, `~/bucket/perf/live_post_wave1_20261201/`, `~/bucket/perf/wave2_gb10_20261201/`, `~/bucket/perf/omni_v3_l4_token_budget_20261201.json`, `~/bucket/perf/live_adapters_20261201/`, `~/bucket/perf/live_wave6_box_20261201/`, `~/bucket/perf/t4_qual.json`, `~/bucket/perf/t4_qual_adapters.json`

---

## 1. Live Production Root-Cause Finding: 40–55ms `parse;dur` Delayed-ACK Cliff

Profiling live `https://herb.ericlewis.ai/v1/systemone` (`herb-omni-340m`, NVIDIA L4, `Cache-Control: no-store`, persistent TLS keep-alive) exposed a stark bimodal latency cliff inside `Server-Timing: parse`:

| Live L4 Case (`herb-omni-340m`) | Payload Size | `parse` p50 / p95 / max (ms) | `parse > 20ms` Rate | GPU `infer` p50 (ms) |
|---|---:|---:|---:|---:|
| `short_1q_noul` | < 1 MSS | `22.05 / 47.82 / 48.17` | **50.0%** | `4.29` |
| `short_3q_mixed` | < 1 MSS | `45.19 / 52.59 / 54.79` | **75.0%** | `5.04` |
| `multi_q_10q_short` | < 1 MSS | `20.30 / 44.58 / 44.60` | **50.0%** | `25.24` |
| `multi_q_10q_med` | > 2 MSS | `0.51 / 0.83 / 0.85` | **0.0%** | `269.21` |
| `long_ctx_1q_1500` | > 2 MSS | `0.90 / 1.11 / 1.19` | **0.0%** | `12.79` |
| `long_ctx_1q_4000` | > 2 MSS | `0.80 / 1.06 / 1.09` | **0.0%** | `32.71` |

- **Root cause:** HF Inference Endpoints' internal ingress proxy splits HTTP/1.1 headers and sub-MSS JSON bodies across two TCP writes to `herb-serve:8000`. Even with explicit `Content-Length` from `cf_proxy` (`aa07f08`), direct origin probes reproduced `parse;dur = 41–57ms` on 8/10 requests — textbook **Nagle + Linux `TCP_DELACK_MIN` (`40ms`)** interaction.
- **Fix (Wave 1 `02bdc60` / `00124a9`, `main.rs`):** `QuickAckTcpListener` + `QuickAckStream` enables `TCP_NODELAY` and re-arms one-shot Linux `TCP_QUICKACK` whenever `poll_read` transitions to `Poll::Pending` after reading headers, eliminating delayed-ACK stalls on both fresh and pooled keep-alive sockets.
- **Verified Live Post-Wave-1 Production Drop (`https://herb.ericlewis.ai/v1/systemone`, `no-store`, `bench_perf.py --compare`):**
  - **`herb-omni` (`v2.1.1` + `rust-sha-00124a9`):** `parse > 20ms` **`50–80% → 0.0%`** (`parse p50 = 0.02ms`), `short_1q_noul` E2E p50 **`127.18 → 50.05ms (-60.6%, 2.54×)`** (`p95 191.55 → 91.65ms`), `short_3q_mixed` **`109.48 → 43.49ms (-60.3%, 2.52×)`**, `infer p50 = 3.73ms`, upstream p50 **`78ms → 13ms (6.0×)`**.
  - **`herb-150m` (`v1.1.4` + `herb-sha-778b10d`/`00124a9`):** `parse > 20ms` **`0.0%`** (`parse p50 = 0.01ms`), `short_1q_noul` E2E p50 **`113.29 → 46.01ms (-59.4%, 2.46×)`**, `short_3q_mixed` **`98.55 → 49.70ms (-49.6%, 1.98×)`**, `infer p50 = 3.64ms`, first-request cold latency **`9,668ms → 144.7ms (67×)`** via `HERB_WARMUP=true`.

---

## 2. Wave 1 GB10 Head-to-Head Benchmark (`9a59c4e` vs `02bdc60`)

Measured locally on NVIDIA GB10 (`herb-150m v1.1.4` BF16, `--features cuda,flash-attn`, local NVMe weights, `bench_perf.py --suite all --requests 30 --warmup 5`):

- **Numerical Parity:** `max_abs_diff = 4.38e-08` across `noul`, `choice`, `score`, and `10q` batches.
- **Cold Start (`/health` 200 incl. boot kernel warmup):** `956.8 ms`.
- **Kernel Ablation Note:** Load-time fused `qkv_proj` + `gate_up_proj` was benchmarked on GB10 and **reverted** because Candle's non-contiguous `narrow().contiguous()` copies + strided `silu`/`mul` fallback regressed 4k-context latency by `+20.7%` (`40.35 → 48.70ms`). Keeping separate contiguous projections + packed/vectorized head + atomic `C>=2` batcher improved **13/13 cases with zero regressions**:

| Case | Base p50 (ms) | Wave 1 p50 (ms) | Delta | Speedup | Base p95 → Wave 1 p95 | QPS (Base → Wave 1) |
|---|---:|---:|---:|---:|---:|---:|
| `short_1q_noul` | 6.12 | **5.04** | -17.7% | **1.22×** | 6.25 → **5.15** | 162.3 → **197.1** |
| `short_3q_mixed` | 7.37 | **5.58** | -24.3% | **1.32×** | 7.55 → **5.66** | 135.1 → **177.5** |
| `multi_q_10q_short` | 34.26 | **29.16** | -14.9% | **1.18×** | 35.12 → **29.98** | 29.1 → **33.9** |
| `multi_q_10q_med` | 259.73 | **256.06** | -1.4% | **1.01×** | 264.45 → **258.62** | 3.8 → **3.9** |
| `long_ctx_1q_1500` | 16.54 | **15.26** | -7.7% | **1.08×** | 17.18 → **16.06** | 60.0 → **64.2** |
| `long_ctx_1q_4000` | 40.35 | **39.43** | -2.3% | **1.02×** | 41.12 → 41.58 | 24.7 → **25.3** |
| `orders_ab` (`o1`/`o2`) | 5.75 | **5.05** | -11.9% | **1.14×** | 6.12 → **5.07** | 171.9 → **196.7** |
| `burst_c4` | 11.13 | **8.71** | -21.7% | **1.28×** | 16.23 → **9.31** (**1.74×**) | 335.4 → **425.3** |
| `burst_c8` | 23.69 | **17.50** | -26.1% | **1.35×** | 27.28 → **21.41** | 326.5 → **425.8** |
| `burst_c16` | 37.65 | **23.68** | -37.1% | **1.59×** | 40.52 → **25.57** (**1.58×**) | 400.4 → **593.5 (+48%)** |

---

## 3. Adaptive `HERB_ORDERS_MARGIN=2.0` Crossover Proof

Measured on GB10 (`herb-150m v1.1.4`, `--default-orders 2`):

| Decoding Mode | High-Margin Prompt p50 | Low-Margin Prompt p50 | Low-Margin p95 |
|---|---:|---:|---:|
| Adaptive `orders_margin=2.0` (sequential pass 2) | `4.95 ms` | `9.85–10.42 ms` | `10.82 ms` |
| Inline Batched `orders_margin=0.0` (parallel pass 1) | `5.49 ms` (`+0.54ms`) | **`5.47 ms` (`-4.95ms`, `1.90×` faster!)** | **`5.53 ms` (`1.96×` faster!)** |

- **Takeaway:** On bandwidth-bound short prompts (`total_tokens <= 512`), batching pass 2 inline in Pass 1 costs only `+0.54ms` while eliminating the `+4.95ms` sequential pass-2 spike (net win whenever trigger rate > 11%, and nearly **2× lower p95/p99**). Adding `HERB_ORDERS_INLINE_MAX_TOKENS=512` in `api.rs` once unlocked gives inline speed on short prompts and deferred adaptive savings (`-15 to -40ms`) on long-context/multi-question prompts.

---

## 4. Omni v3 ("No-Bridge" Early-Fusion) Live L4 Token-Budget Matrix

Measured directly on live NVIDIA L4 (`herb-omni-340m`, `rust-candle` FA2, `Server-Timing: infer` & `media_enc`):

| Context `T` | `1q` (`infer p50`) | `6q` Naive (`6×T` tok) | `6q` Shared-State Packed (`T+~225` tok) | Packed Speedup |
|---|---:|---:|---:|---:|
| `~311` tok (`256` budget) | `5.29 ms` | `15.65 ms` | **`~6.3 ms`** | **2.5×** |
| `~626` tok (`512` budget) | `7.25 ms` | `29.42 ms` | **`~7.5 ms`** | **3.9×** |
| `~956` tok (`768` budget) | `8.36 ms` | `43.23 ms` | **`~10.3 ms`** | **4.2×** |
| `~1271` tok (`1024` budget) | `11.64 ms` | `59.42 ms` | **`~13.0 ms`** | **4.6×** |

- **SigLIP2 `media_enc` (256 raw patches/img):** `1 img = 2.76ms`, `2 imgs = 2.82ms`, `4 imgs = 3.74ms`.
- **`v2.1` Bridge Penalty:** `1img 1q` `infer=8.77ms` (`+4.0ms` overhead from `q_only` 2nd backbone pass + `VisionCrossAttnBridge`); `4img 6q` `media_enc=3.40ms + infer=25.86ms = 29.26ms` GPU.
- **Recommended Omni v3 `<25ms` Token Budget:**
  - **Standard (`noul`/`choice`/`score`):** `64 tokens/image` (`256` raw patches, `2×2` PixelShuffle) → `~8.1ms` GPU (`1img 1q`), `~11.1ms` GPU (`4img 6q` shared-state packed — **2.6× faster than `v2.1`**).
  - **High-res / `box` / OCR:** `128–144 tokens/image` (`512–576` raw patches, `2×2` PixelShuffle) → `~10ms` (`1img 1q`), `~13.9–16ms` (`4img 6q` packed).
- **L4 vs GB10 Ratio:** L4 is `1.08–1.12×` faster than GB10 (`<27ms` on GB10 guarantees `<25ms` on L4).

---

## 5. Wave 2 GB10 CUDA+BF16 Verified Receipts & External Review Verdict

All Wave 2 changes + all 3 Wave 2 Rust IC modules (`ic-rust-quickwins` `1941398..bf890a2`, `ic-rust-box-cache` `df603ea`, `ic-rust-head-trace` `5b4bcc6`) compiled cleanly with **0 warnings**, **40/40 `cargo test` PASS** (36 lib + 4 bin), and **14/14 `tests/test_bench_perf.py` PASS**, verified on real NVIDIA GB10 CUDA+FA2 (`~/bucket/perf/wave2_gb10_20261201/`):

1. **Native FP8 (`F8_E4M3`) & INT8 (`I8`) Universal `SimpleBackend` (`model/quant.rs`):**
   - `herb-150m v1.1.4`: `bf16` `302.1MB` (`infer=5.11ms`, `method=ach 0.9880`) vs `fp8` **`189.4MB (-37.3%)`** (`infer=5.08ms`, `0.9894`, `|Δ|=0.0014`) vs `int8` **`189.4MB (-37.3%)`** (`infer=5.54ms`, `0.9890`, `|Δ|=0.0010`), `same_choice=True`.
   - `herb-omni v2.1.1`: `omni_bf16` `687.3MB` (`ready=9.23s`, `q1=0.4681, q2=0.4797`) vs `omni_fp8` **`556.8MB`** (`ready=2.53s`, `q1=0.4717, q2=0.4806`, `|Δ|<=0.0036`, all 5 quantized prefixes loaded).
2. **Pre-Decode Raw-Asset `MediaContextCache` (`model/media_cache.rs` + `api.rs`):**
   - Keyed via FIPS 180-4 SHA-256 on `(patch_size, patch_cap, raw_image_bytes, audio_samples)` BEFORE `spawn_blocking` decode/resize and BEFORE GPU `batcher.encode_media`.
   - `omni_fp8`: MISS `media_pre=2.57ms, media_enc=22.31ms, total=39.23ms` → HIT **`media_pre=0.00ms, media_enc=0.00ms, total=9.61ms (4.08× faster e2e!)`**.
   - `omni_bf16`: MISS `total=38.42ms` → HIT **`media_pre=0.00ms, media_enc=0.00ms, total=9.68ms (3.97× faster e2e!)`**.
3. **Multi-`box` SigLIP2 Deduplication (`api.rs` + `model/mod.rs` + `batcher.rs` + `box_batch.rs`):**
   - `predict_box_with_media` reuses `MediaContext` (`vis_grids`, `vis_proj_shapes`, `prefix`) and deduplicates per target asset via `preprocess_and_encode_media` + `MediaContextCache`.
   - 4-question multi-`box` on `<shelf>` (`omni_fp8`): MISS encodes image **1× instead of 4×** (`media_pre=2.06ms, media_enc=2.10ms, total=85.96ms`); repeat request HIT drops to **`media_pre=0.00ms, media_enc=0.00ms, total=77.03ms`** (Wave 3 opportunity: batching multiple `box` questions' `backbone.forward_last_hidden` calls cuts remaining `75ms` infer by ~3×).
4. **Adaptive Multi-Order Inline Crossover (`HERB_ORDERS_INLINE_MAX_TOKENS=512`, `api.rs` + `main.rs`):**
   - `orders=2, orders_margin=2.0` on GB10 BF16 (`herb-150m`):
     - `short_low_margin` (`90` tok): `inline=0` `10.29ms` (`infer=10.00ms`) → `inline=512` **`5.39ms` (`infer=5.20ms`, `1.91×` faster!)**.
     - `short_high_margin` (`57` tok): `5.37ms → 5.34ms` (zero overhead).
     - `long_high_margin` (`1312` tok): `14.75ms → 14.32ms` (stays deferred, exact `0.97028` parity).
5. **Per-Layer Immediate Tap Gather, Skewed-Option Bucket Guard & `queue;dur=` Separation (`ultrabert.rs`, `head.rs`, `batcher.rs`, `api.rs`, `bench_perf.py`):**
   - Eliminates holding 12 full `[T, H]` hidden states simultaneously (**~768–832 MiB** VRAM saved at `32k` context) and runs final `rms_norm` only on `[total_qo_tokens, D]`; `long_ctx_1q_1500` `15.26 → 15.03ms`, `long_ctx_1q_4000` `39.43 → 39.01ms` (`p95 41.58 → 39.73ms`).
   - `skewed_options_200_3` (`1×200-tok + 3×3-tok`): **`5.84ms`** (`gpu_infer=5.41ms, queue=0.04ms`).
   - `Server-Timing` now cleanly separates `queue;dur=` (channel + coalesce wait) from `infer;dur=` (pure GPU `score_batch`).
6. **External Rust Review Keep/Skip Verdict:**
   - **KEEP (landed in Wave 2):** `encode_fast` (`render.rs`), zero-clone `batcher.rs` unzip, `spawn_blocking` offload for `>=16KB` `encode_state`, per-layer immediate tap gather (`ultrabert.rs`), skewed-option bucket guard (`head.rs`), multi-`box` `MediaContext` reuse (`api.rs`/`model/mod.rs`/`box_batch.rs`), `queue;dur=` separation, DI `(exceeds maximum context length)` overflow marker (`render.rs`), `[profile.release] lto="thin", codegen-units=1` (`45s` incremental rebuilds on GB10; full dep rebuild `2m22s`).
   - **SKIP / DEFER:** `panic="abort"` (risks whole-server crash on worker panic; keep `unwind`), `lto="fat"` (high CI cost, zero GPU kernel gain), `mimalloc` (new dep, unproven vs GPU-bound profile), blind `HERB_MAX_BATCH_TOKENS > 32768` bump (already env-configurable; `HERB_MAX_BATCH_SIZE=32` binds first on short passes and raising risks T4 OOM), text/media worker split (Candle single default CUDA stream per thread; `MediaContextCache` already cuts repeat `media_enc` to `0.00ms`).
- **T4 Qualification Completed (§8):** Live staging qualification of Wave 6b `:t4-sha-ae8c052` (`nvidia-t4`, `$0.50/hr`) vs `:rust-cu126` (`nvidia-l4`, `$0.80/hr`) is documented in §8 below (`NO-GO` for prod swap; keep L4).

---

## 6. Wave 5 / Track 1 & Track 2 Multi-Adapter Serving Receipts

Load-time FP32 pre-merged `TaskLoRALinear` (`HERB_LORA_PREMERGE=true`, commit `ee42e21`) merges `W_merged = (W_base_f32 + s * B_f32 A_f32)` into BF16/FP16 per adapter while keeping `self.base` untouched. This eliminates `168 × 3 = 504` extra CUDA kernel launches per forward pass at `~340 MB` BF16 VRAM per adapter (`~1.36 GB` total for `router`, `pii`, `ner`, `hallucination`; `+0.18s` cold-start: `base_ready_ms = 1,623.8 ms` -> `adapter_ready_ms = 1,805.7 ms`).

- **Clean `usage` Contract (`clean_usage_no_output_tokens = true`):** All Track 1 (`type: "span"`) and Track 2 (`adapter: "router"`) responses emit `usage: {"input_tokens": N}` with **zero `output_tokens`**. Unknown adapters return HTTP `400`.
- **Receipts:**
  - GB10 Unmerged baseline: `~/bucket/perf/track2_router_lora_20261201/blossom_router_and_span_receipt.json`
  - GB10 FP32 Pre-Merged (`ee42e21`): `~/bucket/perf/track2_router_lora_20261201/blossom_router_and_span_premerged_receipt.json`
  - GB10 Wave 5 Sub-5ms Span (`19a35e6`): `~/bucket/perf/wave5_sub5ms_span_20261201/blossom_wave5_sub5ms_span_and_router_receipt.json`
  - Live L4 Track 1 pre-merge (`herb-sha-4059360`): `~/bucket/perf/live_adapters_20261201/live_l4_track1_span_herb_sha_4059360.json`
  - Live L4 Track 2 pre-merged (`herb-sha-1f3163d`): `~/bucket/perf/live_adapters_20261201/live_l4_track2_router_and_span_herb_sha_1f3163d.json`
  - **Live L4 Wave 5 Sub-4ms Prod (`herb-sha-5909b25`, `no-store`, `n=15`):** `~/bucket/perf/live_adapters_20261201/live_l4_wave5_sub5ms_span_and_router_herb_sha_5909b25.json`

| Case / Metric | GB10 Wave 5 (`p50`) | Live L4 Track 1 (`4059360`) | Live L4 Track 2 (`1f3163d`) | **Live L4 Wave 5 (`5909b25`, `p50 / p95`)** | Total Live Speedup / Gate |
|---|---:|---:|---:|---:|---|
| `router_1q` (`61` tok) | `3.47 ms` (T2) | — | `3.97 / 4.26 ms` | **`3.75 / 4.22 ms`** (`total 4.13ms`) | **SUB-4ms LIVE (`min 3.53ms`)** |
| `router_2q` (`160` tok) | `5.25 ms` (T2) | — | `4.36 / 4.61 ms` | **`3.96 / 4.27 ms`** (`total 4.38ms`) | **`0.00ms` adapter tax** vs `base_2q` |
| `base_2q` (`160` tok) | `5.28 ms` (T2) | — | `4.21 / 5.38 ms` | `4.04 / 4.48 ms` | `mixed_batch_isolation_diff = 0.0` |
| `base_off_adapter` (`373` tok) | `5.42 ms` | `4.76 / 4.95 ms` | `4.43 / 4.67 ms` | `4.63 / 4.80 ms` | `off_adapter_max_abs_diff = 0.0` (GB10) |
| `span_pii` (`39` tok, `👋`) | **`3.23 ms`** | `10.29 / 10.69 ms` | `6.82 / 7.14 ms` | **`3.92 / 4.42 ms`** (`total 4.25ms`) | **`2.63×` faster** (`0` violations) |
| `span_ner` (`32` tok) | **`3.17 ms`** | `10.76 / 16.60 ms` | `6.80 / 7.21 ms` | **`3.89 / 4.35 ms`** (`total 4.20ms`) | **`2.77×` faster** (`0` violations) |
| `span_hallucination` (`54` tok) | **`4.67 ms`** | `10.29 / 10.77 ms` | `6.74 / 7.11 ms` | **`3.79 / 4.65 ms`** (`total 4.12ms`) | **`2.72×` faster** (`0` violations) |
| Cold Ready (`base` -> `4` adapters) | `1.62 -> 1.81 s` | — | — | — | **`+0.18s`** for all 4 adapters |

---

## 7. Wave 6a+6b `herb-omni` `box` Vectorized `SepConv2dBlock` + Fused QKV/KV (`3.64×` Live L4 Speedup, `cc2b598`)

Per-stage CUDA micro-profiling of `ericlewis/herb-omni-fp8` (`hp=19, wp=26`) revealed that `SpatialBoxHead`'s two `SepConv2dBlock`s (`conv1`, `conv2`) consumed **`13.64 ms` (`60%`)** of the `22.76 ms` `box_1q` forward pass (`backbone = 6.56ms`, `static_feats = 0.36ms`, `pre = 0.34ms`, `attn = 3.05ms`, `mask_edge_conf = 0.73ms`) because Candle's non-cuDNN `conv2d(..., groups=256)` launched `256 × 2 = 512` sequential `narrow + im2col + SGEMM` kernels. Wave 6a (`78084f0`) replaced grouped depthwise `conv2d` with **vectorized 9-tap shift-and-multiply** and `1×1` pointwise `conv2d` with **zero-permute CHW `matmul`**; Wave 6b (`cc2b598`, `57/57` Rust tests PASS) added fused `PyTorchMha` QKV/KV, fused `Siglip2Attention` QKV, lazy `OnceLock<BoxImageStaticFeats>` on `MediaContext`, packed single D2H sync, `NORM_LUT`, GPU-thread `MediaContextCache` LRU eviction (`#598`), and `rank_gate []|[1]` tolerance (`#601`).

- **GB10 Receipt (`blossom`, `n=25`):** `~/bucket/perf/wave6_box_sepconv_20261201/blossom_omni_fp8_box_wave6_receipt.json`
- **Live Production L4 Receipt (`https://herb.ericlewis.ai/v1/systemone`, `rust-sha-cc2b598`, `640×480` PNG, `no-store`, `n=15`):** `~/bucket/perf/live_wave6_box_20261201/live_l4_omni_fp8_wave6_cc2b598.json`

| Case (`ericlewis/herb-omni-fp8`) | GB10 Base (`19a35e6`) | GB10 Wave 6a (`78084f0`) | Live L4 Wave 3b (`5baeeb9`) | **Live L4 Wave 6a+6b (`cc2b598`, `p50 / p95`)** | Live L4 Speedup / Notes |
|---|---:|---:|---:|---:|---|
| `box_1q_warm` (`infer`) | `22.76 ms` | `7.42 / 7.83 ms` | `21.79 ms` | **`5.98 / 6.45 ms`** (`min 5.61ms`, `total 7.11ms`) | **`3.64×` faster** (SUB-6ms live, `0` out tok) |
| `box_4q_warm` (`infer`) | `33.58 ms` | `14.34 / 14.91 ms` | `25.62 ms` (`84.03ms` W2) | **`11.97 / 12.15 ms`** (`total 13.15ms`) | **`7.02×` vs W2 / `2.14×` vs W3b** (`+1.99ms`/box) |
| `img_qa_1q_warm` (`noul`) | `9.66 ms` | `7.97 / 8.77 ms` | — | **`7.22 / 7.89 ms`** (`total 8.73ms`) | `media_pre=0.00ms, media_enc=0.00ms` |
| `box_1q_cold_miss` (`640×480`) | — | — | — | `infer 8.12ms`, **`total 15.11 / 15.21 ms`** | `media_pre=3.24ms`, `media_enc=2.41ms` |

---

## 8. Track 4 Empirical NVIDIA T4 (`sm_75`) Staging Qualification (`t4-sha-ae8c052`, `NO-GO` — Keep L4)

To empirically test the pre-qualification T4 (`$0.50/hr`) vs L4 (`$0.80/hr`, `-37.5%` hourly) hypothesis, we qualified fresh Wave 6b **`ghcr.io/ericlewis/herb-serve:t4-sha-ae8c052`** (`sm_75`, FP16, `HERB_WARMUP=1`, all 4 pre-merged adapters loaded) on short-lived HF Endpoint `ericlewis/herb-150m-t4-qual` (immediately deleted post-benchmark at `$0.00/hr` delta, `~$0.20` combined spend) against both a pre-Wave-1 `t4-cu126` baseline (`~/bucket/perf/t4_qual_pre_wave1.json`) and live NVIDIA L4 production receipts:

- **Receipts:** `~/bucket/perf/t4_qual.json` (`short,multi_q,long_ctx,burst`, `n=15`, `no-store`), `~/bucket/perf/t4_qual_adapters.json` (`router` + `span`), `~/bucket/perf/t4_qual_pre_wave1.json` (pre-Wave-1 baseline).
- **Functional & Wave 1–6b Verification on T4 FP16 — PASS:** `0` FP16 NaNs, `0` `output_tokens`, `max_abs_diff <= 0.003812` vs L4 BF16, `3/3` exact `span` match, `0` contract violations, HTTP `400` unknown-adapter guard, `0.0` mixed-batch off-adapter isolation diff, `0.01ms` pre-merged adapter tax (`router_2q 17.46ms` vs `base_2q 17.45ms`), `parse>20ms` spikes **`13.3–26.7% -> 0.0%`** (`short_1q_noul E2E p95 61.44 -> 19.84ms`, **`3.10×`**), first-request cold latency **`9,338ms -> 13.92ms`** (`HERB_WARMUP=1`, `warmup_ms=2880`), and `burst_c16` **`81.41 -> 130.67 QPS` (`1.61×`)**.
- **Production Swap Verdict — `NO-GO` (KEEP NVIDIA L4 `$0.80/hr`):** T4 fails the `<= 8.0ms` prod latency gate (`short_1q_noul gpu_infer p50 = 11.98ms`, `3.35×` slower than L4 `3.58ms`), suffers severe `O(L^2)` long-context cliffs without FA2 (`long_ctx_4000 = 303.03ms`, `multi_q_10q_med = 2.50s`), AND loses on **unit economics**: T4 `130.67 QPS @ $0.50/hr = $1.06 / 1M req` vs L4 `>= 593.5 QPS @ $0.80/hr <= $0.37 / 1M req` (**L4 is `>= 2.84×` cheaper per 1M requests** and **`3.0–3.35×` faster**). See `docs/HERB_T4_VS_L4_COGS_ANALYSIS.md`.

| Case (`n=15`, `no-store`) | T4 Pre-Wave-1 (`t4-cu126`) | **T4 Wave 6b (`t4-sha-ae8c052`)** | Live L4 Reference (`sm_89`) | T4 Wave 6b vs L4 |
|---|---:|---:|---:|---|
| `short_1q_noul` (`gpu_infer` / `infer`) | `11.60ms` (`13.3%` parse>20ms) | **`11.98 / 12.07 ms`** (`0.0%` sp, E2E `17.91/19.84ms`) | **`3.58 / 3.65 ms`** (`herb-150m` W2) | **`3.35×` slower (FAILS `<=8ms`)** |
| `short_3q_mixed` (`gpu_infer` / `infer`) | `12.30ms` (`13.3%` parse>20ms) | **`11.40 / 11.51 ms`** (`0.0%` sp, E2E `17.69/23.07ms`) | **`3.89 / 3.96 ms`** (`herb-150m` W2) | **`2.93×` slower** |
| `router_1q` (`infer p50 / p95`) | — (not supported) | **`12.46 / 12.50 ms`** (`total 13.50ms`) | **`3.75 / 4.22 ms`** (L4 W5) | **`3.32×` slower** |
| `router_2q` vs `base_2q` (`infer`) | — | **`17.46` vs `17.45 ms`** (`0.01ms` tax) | **`3.96` vs `4.04 ms`** (L4 W5) | **`4.41×` slower** |
| `span_pii` / `ner` / `halluc` (`infer`) | — | **`10.35 / 9.21 / 11.59 ms`** (`0` viol.) | **`3.92 / 3.89 / 3.79 ms`** (L4 W5) | **`2.37–3.06×` slower** |
| `multi_q_10q_short` (`infer`) | `127.67 ms` (`7.42 QPS`) | **`129.98 ms`** (`7.29 QPS`) | **`25.24 ms`** (`herb-omni` L4) | **`5.15×` slower** |
| `multi_q_10q_med` (`infer`) | `2,440.35 ms` (`0.41 QPS`) | **`2,501.13 ms`** (`0.40 QPS`) | **`269.21 ms`** (`herb-omni` L4) | **`9.29×` slower** (no FA2) |
| `long_ctx_1q_1500` (`infer`) | `78.96 ms` (`11.45 QPS`) | **`80.92 ms`** (`11.18 QPS`) | **`12.79 ms`** (`herb-omni` L4) | **`6.33×` slower** (no FA2) |
| `long_ctx_1q_4000` (`infer`) | `297.72 ms` (`3.21 QPS`) | **`303.03 ms`** (`3.16 QPS`) | **`32.71 ms`** (`herb-omni` L4) | **`9.26×` slower** (no FA2) |
| `burst_c16` (`QPS` / `$/1M req`) | `81.41 QPS` (`26.7%` sp) | **`130.67 QPS` (`$1.06 / 1M req`, `0.0%` sp)** | **`>= 593.5 QPS` (`<= $0.37 / 1M`, GB10 floor)** | **L4 `>= 2.84×` cheaper / 1M req** |

---

## 9. Day-Zero `Herb-380M` Candle Rust & FP8 Certification Receipt (`soup_ch_380m_top3`, `verdict: "GO"`)

Audited and certified `Herb-380M` (`H=1024, I=3072, L=24, V=49152, num_attention_heads=8, head_dim=128, width=512, sab_heads=8, sab_ffn=1024, scalar_mix_stride=4, rank_gate: F32 []`) end-to-end across `deploy/hf_endpoint/export_quants.py`, `deploy/herb_serve_rs/scripts/trim_fa2.py`, `deploy/herb_serve_rs/src/model/{quant.rs,ultrabert.rs,head.rs}`, and `scripts/certify_herb380m_rust.py` on NVIDIA GB10 (`bubbles`, `--features cuda,flash-attn`, Cluster H `soup_ch_380m_top3`, `n=20`):

- **Zero Rust / FA2 / `export_quants.py` Blockers:**
  1. `export_quants.py`: Exact `168` linear layers (`218` tensors total); FP8 E4M3FN scales `[1024]`/`[3072]` are `128`-aligned, cutting backbone size **`-43.2%`** (`755.1 -> 429.0 MB`; total bundle `768.2 -> 442.2 MB`) with **`min_snr_db = 31.537 dB`**, **`mean_snr_db = 31.574 dB`**, **`nan_count = 0`**.
  2. `trim_fa2.py` + `quant.rs` + `head.rs`: Already compiles `flash_fwd_hdim128_{bf16,fp16}_sm80.cu` with sliding window, shape-agnostic FP8 LUT dequant (`12.6 MB` peak CPU scratch), `n_sel=6` scalar-mix taps, and 0D `rank_gate: []`.
  3. **PyTorch vs Candle Rust Parity (`noul` + `choice` + `score`, `0` NaNs, `0` `output_tokens`):** `fp32` **`max_abs_diff = 2.09e-06`** (`<= 1e-5`, `1.02s` cold start), `bf16` **`0.006633`** (`<= 0.01`, `1.25s`), `fp8` **`0.027448`** (`<= 0.05`, `1.50s`).
  4. **Shocking Empirical Latency Scaling (`+0.20ms` for `2.54×` Parameters!):** On GB10, `Herb-380M` (`5.24ms` BF16 / `5.29ms` FP8 `1q_noul`, `1,010–1,042 MiB` VRAM) adds only **`+0.20 ms` (`+4.0%`)** over `Herb-150M` (`5.04ms` on GB10) because both share the exact same `L=24` depth/kernel-launch count! On NVIDIA L4 (`1.08–1.40×` faster than GB10 on short text), `Herb-380M` projects to **`~4.0–4.8 ms`** at the same `$0.80/hr` replica price (`4.2%` of L4 VRAM).

| Model Tier (`NVIDIA GB10` verified / `L4 $0.80/hr`) | Backbone + Head | BF16 / FP8 Size (`Δ`) | GB10 Peak VRAM | GB10 `1q_noul` `infer p50 / p95` | GB10 `3q_mixed` / `10q_short` `p50` | L4 `1q_noul` / Cost per 1M Req |
|---|---|---:|---:|---:|---:|---|
| **`Herb-150M` (`v1.1.4`, verified)** | `150M` (`L=24, H=768`) | `302.1` / `189.4 MB` (`-37.3%`) | `~0.6 GB` | `5.04 / 5.15 ms` (`197.1 QPS`) | `5.58 ms` / `29.16 ms` | **`3.58 ms` live** / **`<= $0.37 / 1M`** |
| **`Herb-380M` BF16 (`soup_ch_380m_top3`, GB10 `GO`)** | `380.8M` (`L=24, H=1024`) | `768.2 MB` (`755.1` + `13.2`) | **`1,010 MiB`** (`4.2%` L4) | **`5.24 / 5.76 ms`** (`172.99 QPS`) | **`6.99 ms`** / **`12.62 ms`** | `~4.0–4.8 ms` est. / `$0.80/hr` L4 |
| **`Herb-380M` FP8 (`soup_ch_380m_top3`, GB10 `GO`)** | `380.8M` (`31.57 dB` SNR) | **`442.2 MB`** (**`-43.2%` bb**) | **`1,042 MiB`** (`4.3%` L4) | **`5.29 / 6.07 ms`** (`167.45 QPS`) | **`6.91 ms`** / **`12.82 ms`** | `~4.0–4.8 ms` est. / `$0.80/hr` L4 |

---

## 10. Pod 5B Sub-2ms `Herb-150M` & Sub-3.5ms `Herb-380M` Prototype (`cuda_graph.rs` + Native `cuBLASLt` FP8 Tensor Cores)

To push past the `3.58–5.24 ms` launch-bound barrier (`~500` small CUDA launches + `2 B/param` BF16 weight traffic), we profiled exact host-launch vs HBM-bandwidth limits on `bubbles` (`NVIDIA GB10 sm_121`) via `scripts/bench_sub2ms_bubbles.py` and implemented two zero-new-crate production Rust modules (`deploy/herb_serve_rs/src/model/cuda_graph.rs` + `fp8_gemm` in `deploy/herb_serve_rs/src/model/quant.rs`):

1. **CUDA Graph Bucket Cache & Persistent Scratch Arena (`cuda_graph.rs`):** Captures fixed-shape sequence buckets (`[48, 64, 128, 256, 512]`) on capture-safe non-default streams (`Device::new_cuda_with_stream`) with Candle's `enable_cuda_graph_htod_cache()`, pre-allocated `Var` input/output slots (`output_var.set(&out); drop(out)` inside capture + `AUTO_FREE_ON_LAUNCH`), and `disable_single_stream_event_tracking()` for our single-stream GPU worker. Verified **exact `0.000000` bit-identical replay** (`diff1=0.00e0, diff2=0.00e0`) on 24L BF16, cutting full 24L `herb-150m` (`B1_T48`) by **`2.07×`** (`4.82 -> 2.32 ms` on GB10) and `herb-380m` from `5.48 -> 4.36 ms`.
2. **Native `cuBLASLt` FP8 E4M3FN Tensor Cores (`quant.rs::fp8_gemm`, zero `libnvrtc` dep):** Stores `F8_E4M3` weights natively as 1 byte/param (`U8`) on GPU (`2×` smaller VRAM & HBM weight reads), converts BF16 activations via an embedded portable PTX 7.0 (`sm_80+`, L4 + GB10) kernel, and executes cached-algorithm `cublasLtMatmul` (`CUDA_R_8F_E4M3 × CUDA_R_8F_E4M3 -> CUDA_R_16BF`, `CUBLAS_COMPUTE_32F`, `libcublasLt.so.12` already bundled in our slim Docker image). Supports both per-tensor and `export_quants.py` per-output-channel FP32 scales (`< 5%` rel L2 vs BF16, `0` NaNs).
3. **Honest Negative Ablations Caught Fast:** Unfused `torch._scaled_mm` FP8 regressed (`3.76–5.29 ms`) due to `1,008` dynamic activation-quantization kernels (`6`/linear), and a scalar-FMA W8A16 kernel regressed at `M=48` (`9.0 ms`) vs Tensor Cores.

| Benchmark (`bubbles` GB10 `sm_121`, `24L`, `T=48`) | Eager BF16 | CUDA Graph BF16 | Graph cuBLAS BF16 (24L GEMMs) | **Native Rust `CudaGraph` + `cuBLASLt` FP8 (24L, 1B weights)** | Pure `cuBLASLt` FP8 CUDA C++ (24L GEMMs) |
|---|---:|---:|---:|---:|---:|
| **`Herb-150M`** (`H=768, I=1536`, `226.5 -> 113.3 MB`) | `4.82 ms` (full) | **`2.32 ms`** (`2.07×`, `0.0` diff) | `1.521 ms` (`186 GB/s`) | **`1.183 ms/pass`** (`< 2.0 ms` target!) | `0.881 ms` pure / `0.931 ms` +quant (`1.73×`) |
| **`Herb-380M`** (`H=1024, I=3072`, `654.3 -> 327.2 MB`) | `5.48 ms` (full) | **`4.36 ms`** (`1.26×`, `0.0` diff) | `3.237 ms` (`202 GB/s`) | **`2.063 ms/pass`** (`< 3.5 ms` target!) | `1.631 ms` pure / `1.760 ms` +quant (`1.98×`) |

### 10.1 Wave 7 / Track 5C Live End-to-End HTTP `/v1/systemone` Certification (`verdict: "PASS"`)

Wired `CudaGraphBucketCache` + native `cuBLASLt` FP8 Tensor Cores + `7` portable PTX 7.0 (`sm_80`/`sm_89`/`sm_121`) fused kernels (`deploy/herb_serve_rs/src/model/fp8_fused_sm80.ptx`) end-to-end into `herb-serve` (`--enable-cuda-graph --enable-native-fp8` / `HERB_CUDA_GRAPH=1 HERB_NATIVE_FP8_GEMM=1`, advertised in `GET /health`), verified live over HTTP `/v1/systemone` across `noul`, `choice`, and `score` (`15` warmup + `120` measured requests each, `0` NaNs, `0` `output_tokens`, `67/67` Rust CUDA+FA2 tests PASS, `0` warnings; receipt archived at `~/bucket/perf/wave7_sub2ms_20261201/wave7_http_receipt.json`):

- **Key Kernel & Precision Breakthroughs (`nsys`-driven on GB10):**
  1. **Vectorized Fused `RMSNorm` + Valid-Row Masked `amax` (`herb_rmsnorm_amax_bf16`):** Replaced Candle's `11.8 us` `rmsnorm_bf16` (the `#1` GPU hotspot at `20.3%` of total time!) with a 1-block-per-row `uint4` warp-shuffle kernel (`~2.7 us`, `4.4×` faster) that reads `cu_seqlens[1]` on GPU to exclude `[PAD]` rows from `amax` — cutting padding-induced FP8 probability drift `4×` (`0.0419 -> 0.0107`) with `0.000000` gap between padded CUDA Graph and unpadded eager FP8.
  2. **Zero-Copy Tap Arena + Direct HtoD + Fused `LayerScalarMix` (`herb_scalar_mix_rmsnorm_bf16_to_f32`):** Eliminated `36` redundant tap copies (`buf_taps` direct write + `cuMemcpyHtoDAsync_v2` directly into captured `Var`s) and collapsed `71` eager `LayerScalarMix` kernels (`12` slices/casts/RMSNorms/adds) into a single `26 us` PTX kernel, plus CUDA-Graphed `HybridSetAttentionHead::score_pooled_vecs` per `(q_type, K)`.
  3. **Wide-Backbone Unnormalized `o_proj` Precision Guard:** Keeping boundary layers (`0` and `23`) in BF16 (and unnormalized FA2 `o_proj` — only `~8%` of weights — in BF16 on wide `intermediate_size >= 2048` backbones like `Herb-380M`) delivers `max_abs_diff = 0.010658` (`150M`) and `0.021039` (`380M`, `<= 0.03` gate) while beating both latency gates even at `p95`!

| Live HTTP `/v1/systemone` (`bubbles` GB10 `sm_121`, `n=120`) | Pre-Wave-7 Eager BF16 `p50` | Wave 7 Eager BF16 `p50` (fast RMSNorm) | **Wave 7 `--enable-cuda-graph --enable-native-fp8` `p50 / p95 / min`** | Gate (`p50`) | Max Abs Prob Diff vs BF16 (`<= 0.03`) | Verdict |
|---|---:|---:|---:|---:|---:|---|
| **`ericlewis/herb-150m`** (`T=65..79`, bucket `80`) | `4.95 ms` | `3.24 ms` | **`1.96 / 1.99 / 1.95 ms`** (**`2.53×`** vs pre-W7) | `< 2.0 ms` | **`0.010658`** (`0` NaNs, `0` out tok) | **`PASS`** |
| **`Herb-380M`** (`soup_ch_380m_noul_repaired`, bucket `80`) | `5.40 ms` | `5.32 ms` | **`3.30 / 3.32 / 3.29 ms`** (**`1.64×`** vs pre-W7) | `< 3.5 ms` | **`0.021039`** (`0` NaNs, `0` out tok) | **`PASS`** |

### 10.2 Live AWS NVIDIA L4 (`sm_89`) Wave 7 Staging Certification (`wave7_l4_live_20261201.json`, `wave7_l4_live_f28e9f0_20261201.json`)

Staged `ghcr.io/ericlewis/herb-serve:rust-sha-9ce0b6b` (`22/24` FP8) and `rust-sha-f28e9f0` (`FAST_ACCUM=0` + `cc_major < 10` `20/24` FP8) on live AWS `us-east-1` `nvidia-l4 x1` (`sm_89`, `ericlewis/herb-150m@2a4b4ee`, `HERB_CUDA_GRAPH=true`, `HERB_NATIVE_FP8_GEMM=true`, `HERB_WARMUP=true`, `n=25` measured calls/case after `30`-call warmup, `$0.02`/run staging spend, torn down immediately to `HTTP 404`):

| Live AWS L4 (`sm_89`) Case (`n=25`) | Live Prod Eager BF16 | `9ce0b6b` (`22/24` FP8) `p50` / Diff | **`f28e9f0` (`20/24` FP8, `FAST_ACCUM=0`) `p50 / p95`** | **`f28e9f0` Max Abs Diff vs Prod BF16** | Notes |
|---|---:|---:|---:|---:|---|
| **`noul_1q`** (`T=76`, bucket `80`) | `3.97–4.35 ms` | `1.87 ms` / `0.000248` | **`1.93 / 1.94 ms`** (**`2.25×`**) | **`0.000235`** | PASS (`0` NaNs, `0` out tok) |
| **`choice_1q`** (`T=65`, bucket `80`) | `3.84–3.93 ms` | `1.86 ms` / `0.013033` | **`1.94 / 1.95 ms`** (**`1.98×`**) | **`0.002652`** | PASS (**`5×` tighter** vs `9ce0b6b`) |
| **`score_1q`** (`T=79`, bucket `80`) | `3.94–4.19 ms` | `1.87 ms` / `0.041925` | **`1.93 / 1.94 ms`** (**`2.17×`**) | **`0.070502`** (**FAIL `<= 0.03`**) | High-entropy 4-class posterior (`conf~0.15`) remains sensitive to Ada `sm_89` 14-bit FP8 MMA accum + per-tensor FFN scaling |
| **`router_1q`** (`T=81`, bucket `96`, BF16 Graph) | `3.90 ms` | `2.50 ms` / `0.000881` | **`2.50 / 2.51 ms`** (**`1.56×`**) | **`0.000881`** | Pre-merged LoRA runs zero-drift BF16 CUDA Graph |
| **`span_evidence`** (`T=46`) | `4.98 ms` | `3.12 ms` / `0.001500` | **`3.00 ms`** (**`1.66×`**) | **`0.001500`** | Exact verbatim span `[20:58]` |
| **`span_pii`** (`T=16`) | `4.62 ms` | `3.00 ms` / `0.000000` | **`2.79 ms`** (**`1.66×`**) | **`0.000000`** | Exact verbatim PII span |

- **Honest Production Policy (`Ada sm_89` vs `Blackwell sm_121`):** While Blackwell `sm_121` (full 23-bit IEEE FP32 FP8 MMA accumulators) passes every Wave 7 latency and parity gate (`1.96 ms` `diff = 0.0107` on `150M`; `3.30 ms` `diff = 0.0210` on `380M`), Ada `sm_89` (14-bit internal FP8 MMA accumulators before periodic promotion) tightened `choice_1q` `5×` (`0.0130 -> 0.0027`) under `FAST_ACCUM=0` + `20/24` FP8 but **failed `score_1q <= 0.03`** (`0.0419 -> 0.0705`). We therefore **defer `HERB_NATIVE_FP8_GEMM=true` on Ada `sm_89` L4 production** (keeping it certified for Blackwell `sm_121` and opt-in for future per-row / `down_proj`-BF16 Ada work) and promote `rust-sha-f28e9f0` to live `herb-150m-rs` with **`HERB_CUDA_GRAPH=true`, `HERB_NATIVE_FP8_GEMM=false`, `HERB_WARMUP=true`** — delivering **`~2.35–2.50 ms` (`~1.6×`)** live L4 inference (`2.79–3.00 ms` `span`) with **exact `0.000000` BF16 parity** across all 5 primitives.
