# Herb Inference Performance Engineering Report (`herb-serve` Rust/Candle)

> **Date:** 2026-12-01  
> **Owner:** `vp-perf` (Inference Kernels & Systems)  
> **Receipts:** `~/bucket/perf/wave1_gb10_20261201/`, `~/bucket/perf/live_pre_wave1_20261201/`, `~/bucket/perf/live_post_wave1_20261201/`, `~/bucket/perf/wave2_gb10_20261201/`, `~/bucket/perf/omni_v3_l4_token_budget_20261201.json`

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
- **Next Qualification:** Run `bench_perf.py --suite all` against `ghcr.io/ericlewis/herb-serve:t4-cu126` (T4 `sm_75` FP16 `$0.50/hr`) vs `:rust-cu126` (L4 `sm_89` BF16 `$0.80/hr`, `-37.5%` COGS) once Wave 2 `sm_89`/`sm_75` images publish.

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
