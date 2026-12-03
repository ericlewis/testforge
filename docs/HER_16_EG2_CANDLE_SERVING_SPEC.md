# HER-16: Herb-EmbeddingGemma2 (`embeddinggemma2_omni_v1`) Candle Rust Serving Specification

> **Issue / Epic:** `HER-16` — Unified Multimodal Candle Rust Serving Spec (`google/embeddinggemma-2` -> `deploy/herb_serve_rs`)  
> **Status Gate:** **`DEV-ONLY / NO PRODUCTION ROLLOUT`** — Specification, tensor-contract fixture, and phased Rust plan only. Live AWS L4 production endpoints (`herb-150m-rs`, `herb-380m-rs`, `herb-omni-v3-rs`) MUST NOT be modified until M1–M4 parity, calibration/invariance gates, and single-L4 soak checks pass.  
> **Ground-Truth Artifacts:**  
> - Checkpoint Header Fixture: [`tests/fixtures/eg2_omni_v1_tensor_headers.json`](../tests/fixtures/eg2_omni_v1_tensor_headers.json) (extracted header-only from `~/bucket/research/embeddinggemma2_omni_v1/full_unified/checkpoint/`)  
> - Tensor Contract Test Suite: [`tests/test_eg2_candle_tensor_contract.py`](../tests/test_eg2_candle_tensor_contract.py)  
> - Python Reference Architecture: [`src/testforge/modeling/herb_embeddinggemma2.py`](../src/testforge/modeling/herb_embeddinggemma2.py)  
> - Rust Serving Target: [`deploy/herb_serve_rs/`](../deploy/herb_serve_rs/Cargo.toml) (`candle-core 0.11.1`, `candle-nn 0.11.1`, `candle-flash-attn 0.11.1`, `safetensors 0.8.0`)

> **Cross-Division Reference:** Incorporates [`HER-23`](../src/testforge/modeling/herb_embeddinggemma2.py) API parity audit findings (`R1` `noul` polarity key resolution, `R2` `SpanHead`/`router`/`guardrail_tool` LoRA 2-stage rollout gate, `R4` `(eff_img_keys, eff_aud_keys)` batch grouping, `R5` `prefix_kv_supported: false`, `R6` `H=512` pre-projection layer tap).

---

## 1. Executive Summary & COGS Rationale

`HerbEmbeddingGemma2` consolidates text, vision, audio, decision heads (`noul` / `boolean`, `choice`, `score`), 768-d dense embeddings, and bridge-free spatial grounding (`box`) into a single `748.58M`-element checkpoint backed by Hugging Face `EmbeddingGemma2Model` (`google/embeddinggemma-2`, Transformers `5.24.1`). Note (**R2**): the audited `full_unified/checkpoint/` (`120` head tensors) does **not** yet include `SpanHead` (`span` extraction) or `router` / `guardrail_tool` `TaskLoRA` adapters (`HER-28`), creating two clean rollout stages.

Serving `HerbEmbeddingGemma2` inside native Rust [`herb-serve`](../deploy/herb_serve_rs/Cargo.toml) eliminates the Python FastAPI/PyTorch serving tier while preserving `/v1/systemone`, `/v1/models`, and `/health` wire contracts with `Server-Timing` instrumentation and zero generative output tokens. On Hugging Face Dedicated Inference (`us-east-1` NVIDIA L4 `24 GiB` at `$0.80/hr` per replica), the consolidation figures below (`HER-16` / `HER-23` / `HER-28`) are **hypothetical upper-bound run-rate estimates** until one unified configuration is measured at matched service demand (mixed text + vision + audio + adapters under burst and concurrency, real p95 queue + end-to-end latency, peak resident VRAM under concurrency, and fault/recovery behavior vs the current 3-endpoint service) — strictly gated on untouched model certification first:

- **Current 3-Endpoint L4 Baseline:** `herb-150m-rs` (`$0.80/hr`) + `herb-380m-rs` (`$0.80/hr`) + `herb-omni-v3-rs` (`$0.80/hr`) = **`$2.40/hr`** (`$57.60/day`, `$1,728/30d`).
- **Stage 1 Hypothetical Target (Pre-`HER-28` — Retire `380m` + `omni-v3`, `1 × EG2` + `1 × 150m`):** Consolidate `choice`/`score`/`noul`/`box`/multimodal onto `1 × EG2 L4` while keeping `herb-150m-rs` for `span` + `router`/`guardrail_tool` LoRAs = **`$1.60/hr`** (`-33.3%`, `-$0.80/hr`; or higher if HA triggers in Section 5.3 require `min_replica=2` on EG2).
- **Stage 2 Hypothetical Target (Post-`HER-28` Full Consolidation — Topology Gated on HA Triggers):** `1 × nvidia-l4 x1` (`$0.80/hr`, `$19.20/day`, `$576/30d`, `-66.7%` vs `$2.40/hr`) if single-replica HA/burst SLAs hold, or **`min_replica=2` HA (`$1.60/hr`, `-33.3%` vs `$2.40/hr`)** when Section 5.3 HA/isolation triggers apply, using only **`1.40 GiB` BF16 weights (`~5.8%` of `24 GiB` L4 VRAM)** (`~0.86 GiB` with `sm_89` FP8 linear quantization).

> **Deployment Safety Rule:** Production endpoints remain pinned in [`deploy/hf_endpoint/deploy.py`](../deploy/hf_endpoint/deploy.py) until every milestone gate in Section 6 completes on staging/DGX Spark dev nodes.

---

## 2. Verified Checkpoint Tensor Map (`full_unified/checkpoint`)

Header-only inspection of `~/bucket/research/embeddinggemma2_omni_v1/full_unified/checkpoint/` confirms **1,496 tensors** (`748,584,268` stored `F32` elements = `748,583,788` trainable/registered tensor elements excluding `480` scalar `ClippedLinear` min/max buffers, matching `eval_summary.json` `748,583,764` within scalar tie/buffer accounting):

### 2.1 Subsystem Size & Precision Map

| Archive | Tensor Prefix / Subsystem | Tensors | Parameters / Elements | Stored `F32` Size | Runtime `BF16` Weights | Runtime `F32` Heads / Norms | Notes |
|---|---|---:|---:|---:|---:|---:|---|
| `backbone/model.safetensors` | `language_model.embed_tokens` | 1 | `134,217,728` (`134.22M`) | `512.00 MiB` | `256.00 MiB` | — | Vocab `262,144 × 512` |
| `backbone/model.safetensors` | `language_model.ple` | 2 | `6,291,968` (`6.29M`) | `24.00 MiB` | `12.00 MiB` | `<0.01 MiB` | `per_layer_model_projection [12288, 512]` + norm `[512]` |
| `backbone/model.safetensors` | `language_model.layers.0..23` (`20` sliding + `4` full) | 408 | `130,099,224` (`130.10M`) | `496.29 MiB` | `248.14 MiB` | `24` scalar floats | Heterogeneous `5:1` sliding/full attention + PLE |
| `backbone/model.safetensors` | `language_model.norm` + `embedding_projection` | 2 | `393,728` (`0.39M`) | `1.50 MiB` | `0.75 MiB` | — | Final `512 -> 768` normalized embedding head |
| `backbone/model.safetensors` | `vision_tower` + `embed_vision` | 211 | `167,757,824` (`167.76M`) | `639.95 MiB` | `319.97 MiB` | — | `gemma4_vision` `16L`, `768`-d, `2D` table + `512×768` proj |
| `backbone/model.safetensors` | `audio_tower` + `embed_audio` | 752 | `305,611,520` (`305.61M`) | `1,165.81 MiB` | `582.91 MiB` | `480` scalar bounds | `gemma4_audio` `12L` Conformer + `480` `ClippedLinear` scalars |
| **Backbone Subtotal** | **`backbone/model.safetensors`** | **1,376** | **`744,371,992` (`744.37M`)** | **`2,839.55 MiB` (`2.77 GiB`)** | **`1,419.77 MiB` (`1.39 GiB`)** | — | Stored in `F32`; cast to `BF16` / `FP8` for L4 inference |
| `herb_eg2_heads.safetensors` | `head.*` + `logit_scale` | 40 | `1,656,280` (`1.66M`) | `6.32 MiB` | — | **`6.32 MiB`** | `HybridSetAttentionHead` kept in `F32` |
| `herb_eg2_heads.safetensors` | `box_head.*` | 80 | `2,555,996` (`2.56M`) | `9.75 MiB` | — | **`9.75 MiB`** | `SpatialBoxHeadV3` kept in `F32` |
| **Heads Subtotal** | **`herb_eg2_heads.safetensors`** | **120** | **`4,212,276` (`4.21M`)** | **`16.07 MiB`** | — | **`16.07 MiB`** | Exact 1:1 match with `head.rs` & `omni_v3.rs` |
| **Combined Checkpoint** | **All Subsystems** | **1,496** | **`748,584,268` (`748.58M`)** | **`2,855.62 MiB` (`2.79 GiB`)** | **`1,419.77 MiB`** | **`16.07 MiB`** | **Total L4 `BF16+F32` Weights = `1,435.84 MiB` (`1.40 GiB`)** |

### 2.2 Exact Layer-Group Architectural Contracts

#### Text Trunk (`embeddinggemma2_text`, `24` Layers, `H=512`, `FNN=2048`, `gelu_pytorch_tanh`)
- **Per-Layer Heterogeneity (`5:1` ratio):**
  - **20 Sliding Layers (`i % 6 != 5`: `0..4, 6..10, 12..16, 18..22`):** `17` tensors/layer — `num_heads=4`, `num_kv_heads=2`, `head_dim=256`, `sliding_window=512`, `rope_theta=10,000.0`; `q_proj [1024, 512]`, `k_proj [512, 512]`, `v_proj [512, 512]`, `o_proj [512, 1024]`, `q_norm/k_norm [256]`.
  - **4 Full-Attention Layers (`i in {5, 11, 17, 23}`):** `17` tensors/layer — `num_heads=4`, **`num_kv_heads=1` (MQA)**, **`head_dim=512`**, `max_position_embeddings=262,144`, `rope_theta=1,000,000.0`; `q_proj [2048, 512]`, `k_proj [512, 512]`, `v_proj [512, 512]`, `o_proj [512, 2048]`, `q_norm/k_norm [512]`.
- **4-Norm + Scalar + PLE Block (`17` tensors per layer):**
  - Norms: `input_layernorm`, `post_attention_layernorm`, `pre_feedforward_layernorm`, `post_feedforward_layernorm` (`[512]`).
  - Layer output scale: `layer_scalar [1]`.
  - Per-Layer Embedding (PLE) residual gate: `ple_block.per_layer_input_gate [512, 512]`, `ple_block.per_layer_projection [512, 512]`, `ple_block.post_per_layer_input_norm [512]`.
- **Special Token IDs:** `pad=0`, `eos=1`, `bos=2`, `boi=255999`, `boa=256000`, `image=258880`, `audio=258881`, `eoi=258882`, `eoa=258883`, `video=258884`.

#### Vision Encoder (`gemma4_vision`, `16` Layers, `H=768`, `FFN=3072`)
- **Patch Embedder:** `vision_tower.patch_embedder.input_proj.weight [768, 768]` + `position_embedding_table [2, 10240, 768]` (`patch_size=16`, `standardize=false`).
- **Transformer Blocks (`13` tensors/layer × `16` = `208` tensors):** `num_heads=12`, `num_kv_heads=12`, `head_dim=64`, `gelu_pytorch_tanh`, **axial 2D RoPE (`rope_theta=100.0`, `rope_type="axial"`)**, `q_norm/k_norm [64]`, 4 RMSNorms `[768]`, bias-free `.linear.weight` modules.
- **Spatial Pooling & Inline Projection:** `3×3` grid pooling (`pooling_kernel_size=3`, default `<= 280` visual tokens per image) -> `embed_vision.embedding_projection.weight [512, 768]`.

#### Audio Encoder (`gemma4_audio`, `12` Layers, `H=1024`, `FFN=4096`, `SiLU`)
- **Convolutional Subsampling Front-End (`5` tensors):** `layer0.conv [128, 1, 3, 3]` + `layer0.norm [128]`, `layer1.conv [32, 128, 3, 3]` + `layer1.norm [32]`, `input_proj_linear [1024, 1024]`.
- **Macaron Conformer Stack (`62` tensors/layer × `12` = `744` tensors):**
  - Half-step FFNs (`feed_forward1`, `feed_forward2`, `residual_weight=0.5`, `1024 -> 4096 -> 1024`, SiLU).
  - Depthwise convolution block (`lconv1d`): `pre_layer_norm [1024]`, `linear_start [2048, 1024]`, `depthwise_conv1d [1024, 1, 5]`, `conv_norm [1024]`, `linear_end [1024, 1024]`.
  - Chunked local relative attention: `8` heads (`head_dim=128`), `attention_chunk_size=12`, `attention_context_left=13`, `attention_context_right=0`, `attention_logit_cap=50.0`, `per_dim_scale [128]`, `relative_k_proj [1024, 1024]`.
  - `ClippedLinear` buffers (`40` scalars/layer = `480` total): `input_min/max` & `output_min/max` (`F32 []`) across all linear submodules inside `audio_tower.layers.*`.
- **Output & Inline Projection:** `audio_tower.output_proj [1536, 1024]` + `bias [1536]` -> `embed_audio.embedding_projection [512, 1536]`.

#### Unified Decision & Spatial Heads (`herb_eg2_heads.safetensors`, `120` Tensors)
- **Decision Head (`head.*`, `39` tensors + `logit_scale`):** Stride-2 `scalar_mix` (`layer_logits [12]`, `norms.0..11.weight [512]`, `gamma [1]`), `span_pool.{q_query,o_query} [512]`, `q_proj`/`o_proj [384, 512]`, `sab` (`6` heads, `width=384`, `ffn=768`), `lin_norm`/`lin_readout`, `rank_mlp`/`rank_gate`, per-primitive (`choice`/`score`/`noul`) `lin_gate [3]`, `log_scale [3]`, `card_slope [3]`. Calibration parameters `cal_a [3]` and `cal_b [3]` live in `herb_eg2_config.json`.
- **Spatial Localization Head (`box_head.*`, `80` tensors):** Full `SpatialBoxHeadV3` (`vis_dim=768`, `text_dim=512`, `hidden_dim=256`, UNet/FPN separable convs, `mask_head`, `mask_to_x_edges`/`mask_to_y_edges`, `x_head`/`y_head`/`conf_head`, and `cross_ref_{fpn,mask,conf}_proj`).

---

## 3. Candle Rust Serving Gap Audit (`deploy/herb_serve_rs/`)

Audited against [`deploy/herb_serve_rs/Cargo.toml`](../deploy/herb_serve_rs/Cargo.toml) (`candle-core 0.11.1`, `candle-nn 0.11.1`, `candle-flash-attn 0.11.1`) and all modules under `deploy/herb_serve_rs/src/`:

| Component | Current `herb-serve-rs` Support | Exact EG2 Gap / Blocker | Required Action |
|---|---|---|---|
| **Config & Bundle Loader** ([`src/config.rs`](../deploy/herb_serve_rs/src/config.rs), [`src/model/quant.rs`](../deploy/herb_serve_rs/src/model/quant.rs)) | Expects flat `config.json`, `model.safetensors`, `tokenizer.json`, `joint_head*` or `model_type="herb_multimodal"`. Native `F8_E4M3` / `I8` LUT & `sm_89` FP8 GEMM ready. | EG2 uses `herb_eg2_config.json` + `herb_eg2_heads.safetensors` + nested `backbone/` (`F32`, no bundled `tokenizer.json`). | Add EG2 bundle detection in `ModelFiles::resolve` + an export script converting backbone `F32 -> BF16/FP8` (keeping `layer_scalar`, `ClippedLinear` scalars & heads `F32`) and bundling SentencePiece `tokenizer.json`. |
| **Prompt & Span Pipeline** ([`src/render.rs`](../deploy/herb_serve_rs/src/render.rs), [`src/api.rs`](../deploy/herb_serve_rs/src/api.rs)) | `render.rs:580-583` builds `noul` pairs `["true", "false"]` (`probs[0] = p_true`); `api.rs:1934` groups non-box items by `(eff_img_keys, eff_aud_keys)`. | **R1 Polarity Trap (`1 - p`):** `herb_embeddinggemma2.py:99-103` emits `["false", "true"]` (`probs[1] = p_true`). Positional `probs[0]` readout would invert probabilities! Also **R4:** mixing `audio` and `audio=None` in one EG2 batch errors (`herb_embeddinggemma2.py:394`). | Add `Eg2PromptRenderer` resolving `noul` `p_true` **strictly by option key `"true"`** (preserving `["false", "true"]` order), keep `api.rs:1934` `(eff_img_keys, eff_aud_keys)` batch grouping, and map SentencePiece offsets. |
| **Text Attention (`5:1` Heterogeneous)** ([`src/model/ultrabert.rs`](../deploy/herb_serve_rs/src/model/ultrabert.rs)) | Supports per-layer `local_window`, dual `RopeCache` (`10K`/`1M`), `flash_attn_varlen_windowed`, `ops::rms_norm`, and `B=1` CUDA Graphs. | **3 blockers:** (1) Full layers (`05,11,17,23`) use **`head_dim=512` + `kv=1` MQA** (`candle-flash-attn 0.11.1` only compiles `head_dim <= 256`!); (2) No **`q_norm`/`k_norm`**; (3) Naive dense SDPA at `32K` would require `16 GiB` `[4, 32K, 32K]` scores. | Keep `flash_attn_varlen_windowed` on the 20 sliding layers (`head_dim=256`); implement **online tiled BF16->FP32 SDPA** (chunked `64×256` query/KV tiles, `O(L)` VRAM) for the 4 MQA full layers; add per-head `q_norm`/`k_norm`. |
| **Text Block Norms, PLE & MLP** ([`src/model/ultrabert.rs`](../deploy/herb_serve_rs/src/model/ultrabert.rs)) | 2-norm SiLU/SwiGLU block, uniform taps `[total_qo_tokens, H]` + fused `LayerScalarMix`. | Missing 4-norm structure (`pre/post_feedforward_layernorm`), `layer_scalar`, `gelu_pytorch_tanh`, **PLE** (`per_layer_model_projection [12288, 512]` + per-layer `ple_block`), and final `embedding_projection [768, 512]`. **R6:** decision/box heads MUST tap `language_model.layers[*]` (`H=512`), NEVER post-`embedding_projection` (`768`). | Implement `Eg2TextBackbone` tapping pre-projection `512`-d layer states for heads and `768`-d only for retrieval embeddings, after M1 layer-by-layer `transformers==5.24.1` parity verification (locking RMSNorm offset, embed scale, and PLE gate math). |
| **Vision Encoder & Media Preproc** ([`src/model/vision.rs`](../deploy/herb_serve_rs/src/model/vision.rs), [`src/media.rs`](../deploy/herb_serve_rs/src/media.rs)) | `Siglip2VisionEncoder` uses biased Linears, `LayerNorm`, `2×2` PixelShuffle MLP, bilinear pos-embed; `head_dim=64` already dispatches to `flash_attn`. | Needs `gemma4_vision`: **4 RMSNorms + `q_norm`/`k_norm`**, **`2D` axial RoPE** (`rope_theta=100.0`), `position_embedding_table [2, 10240, 768]`, **`3×3` spatial grid pool**, `embed_vision [512, 768]`, and EG2 image preprocessor (`standardize=false`, `k=3` divisible grids). | Add `Gemma4VisionEncoder` reusing `flash_attn` / `flash_attn_varlen` (`head_dim=64`); verify exact pixel rescale & `2D` RoPE pairing against `Gemma4VisionProcessor`. |
| **Audio Encoder & Mel Front-End** ([`src/model/audio.rs`](../deploy/herb_serve_rs/src/model/audio.rs), [`src/media.rs`](../deploy/herb_serve_rs/src/media.rs)) | `DashengAudioEncoder` is a plain ViT (`gelu_erf`, 64-mel STFT via `rustfft`, `symphonia` 16k PCM). | Largest gap (`305.61M` params): **`gemma4_audio` Conformer** — `2D` conv subsampling, Macaron dual SiLU FFNs (`0.5×`), depthwise `lconv1d` (GLU + `k=5`), **`ClippedLinear` min/max clamps**, **`per_dim_scale`**, **`relative_k_proj`**, and **chunked causal-left attention** (`chunk=12, left=13, cap=50.0`). | Implement `Gemma4AudioEncoder` cleanly using chunked `[n_chunks, 8, 12, 25]` matmuls (small dense tiles, `<2 MiB` VRAM, no FA2 hack needed) + verify exact audio mel filterbank against EG2 feature extractor. |
| **Decision & Calibration Heads** ([`src/model/head.rs`](../deploy/herb_serve_rs/src/model/head.rs), [`src/model/mod.rs`](../deploy/herb_serve_rs/src/model/mod.rs)) | `HybridSetAttentionHead` (`stride=2`, `width=384`, `sab_heads=6`, `sab_ffn=768`, `per_type=false`) + `apply_calibrator` (`cal_a[3]`, `cal_b[3]`). | **ZERO `head.*` tensor schema gap!** Every `head.*` tensor in `herb_eg2_heads.safetensors` matches `head.rs` 1:1. **R2 Gap:** `SpanHead` (`span_*`) and `router`/`guardrail_tool` `TaskLoRA` adapters are absent (`HER-28`). | Reuse `HybridSetAttentionHead::load` + `apply_calibrator` with `512`-d pre-projection layer taps; handle optional scalar `logit_scale`; gate full `herb-150m-rs` retirement behind `HER-28` (`SpanHead` + adapters). |
| **Spatial Localization (`box`)** ([`src/model/omni_v3.rs`](../deploy/herb_serve_rs/src/model/omni_v3.rs)) | `SpatialBoxHeadV3` (`vis_dim=768, text_dim=512, hidden_dim=256`, UNet/FPN, `mask_to_{x,y}_edges`, `cross_ref_*`) + `#175` `FullBidirectionalBox` guard. | **ZERO tensor schema gap!** All `80` `box_head.*` tensors match `SpatialBoxHeadV3::load` 1:1. Minor updates: parameterize `pooling_kernel_size=3` (`extract_image_grid_shapes`) and feed pre-projection `512`-d `[boi+1:eoi]` layer-23 states (`R6`). | Reuse `SpatialBoxHeadV3::load` and `#175` `FullBidirectionalBox` directly; parameterize `pooling_kernel_size=3`. |

### 3.1 Mandatory Candle API & Parity Contracts (`HER-23` Alignment)

1. **`R1` — Key-Based `noul` Polarity Resolution (Critical Anti-Inversion Guard):** `deploy/herb_serve_rs/src/render.rs:580-583` currently formats `noul` pairs as `["true", "false"]` (`probs[0] = p_true`), whereas `src/testforge/modeling/herb_embeddinggemma2.py:99-103` (`ordered_option_pairs`) formats `["false", "true"]` (`probs[1] = p_true`). The Candle EG2 serving path MUST resolve `p_true` **strictly by matching option key `"true"`** (never hardcoded `probs[0]`) and MUST keep EG2 option emission aligned with `ordered_option_pairs` so trained `rank_mlp` position weights match 1:1 without `1 - p` inversion.
2. **`R4` — `(eff_img_keys, eff_aud_keys)` Heterogeneous Batch Grouping:** `herb_embeddinggemma2.py:394` rejects batches mixing `audio` and `audio=None`. Candle EG2 MUST preserve [`api.rs:1934`](../deploy/herb_serve_rs/src/api.rs#L1934) (`grouped: IndexMap<(Vec<String>, Vec<String>), Vec<String>>`) so audio-bearing and text/vision-only sub-batches execute cleanly without mixed-modality processor/encoder crashes.
3. **`R5` — Bidirectional Attention & `HERB_PREFIX_KV=false` Default:** Because EG2 trains with full-bidirectional attention, `/health` MUST report `"prefix_kv_supported": false` ([`api.rs:1337`](../deploy/herb_serve_rs/src/api.rs#L1337)) and `HERB_PREFIX_KV` MUST remain disabled unless prefix-isolated KV training parity is explicitly certified.
4. **`R6` — Mandatory Pre-Projection `H=512` Tap:** Decision (`head.*`) and spatial (`box_head.*`) modules MUST read hooked pre-projection `language_model.layers[*]` (`H=512`), NEVER post-`language_model.embedding_projection` (`768`-d). Post-projection `768`-d outputs serve retrieval embeddings only.
5. **`R2` — Feature Completeness Gate (`SpanHead` + Adapters):** `herb_eg2_heads.safetensors` contains `head.*` and `box_head.*` only (zero `span_head.*` or `router`/`guardrail_tool` `TaskLoRA` weights). Stage 1 rollout retires `herb-380m-rs` + `herb-omni-v3-rs` (`-$0.80/hr`), while Stage 2 retirement of `herb-150m-rs` (`-$1.60/hr` total) waits on `HER-28` parity.

---

## 4. `HERB_PREFIX_KV` Implications for Unified Omni Serving

Current `herb-serve-rs` implements opt-in shared-state prefix KV caching (`HERB_PREFIX_KV=0` **OFF by default**, exposed in `/health` and gated by `StatePrefixKv` + `#175` `FullBidirectionalBox` in [`src/api.rs`](../deploy/herb_serve_rs/src/api.rs) and [`src/model/mod.rs`](../deploy/herb_serve_rs/src/model/mod.rs)). Enabling `HERB_PREFIX_KV=1` on EG2 introduces three concrete architectural properties:

1. **Compact 5:1 KV Memory Footprint (vs Standard MHA):**
   - **4 Full MQA Layers (`kv=1, hd=512`):** `4 × 1 × 512 × 2 (K/V) × 2 B = 8 KiB/token` (`16.00 MiB` @ 2K, **`256.00 MiB` @ 32K**).
   - **20 Sliding-512 Layers (`kv=2, hd=256`):** `20 × 2 × 256 × 2 × 2 B = 40 KiB/token` -> full uncapped prefix = `80.00 MiB` @ 2K (`1,280 MiB` @ 32K); sliding-window tail cap (`<= 512` tokens) = **`20.00 MiB` constant** (`36.00 MiB` total @ 2K, **`276.00 MiB` total @ 32K**, a **`5.6×` KV cache reduction** at `32K`).
2. **PLE Compatibility:** `language_model.ple` (`per_layer_model_projection`) and `ple_block` are strictly **tokenwise** (no cross-token attention), so cached `StatePrefixKv` layers never store extra PLE activations — suffix queries compute PLE locally for suffix tokens only.
3. **Strict Safety Guards (`HERB_PREFIX_KV` MUST remain `false` by default — `R5`):**
   - **Full-Bidirectional Attention Incompatibility (`R5`):** EG2 is trained strictly under full-bidirectional attention without prefix-isolated KV training. Consequently `supports_prefix_kv()` MUST return `false` (`"prefix_kv_supported": false` on `/health`) until an explicit prefix-isolated KV training/fine-tuning + invariance gate (`max_abs_prob_diff <= 0.005`) passes.
   - **Preserve `#175` `FullBidirectionalBox` Guard:** `type: "box"` requests MUST bypass `StatePrefixKv` isolation so target visual tokens `[boi+1:eoi]` attend directly to the localization question tokens (`omni_v3.rs:589`).
   - **Media Pre-Encoding Orthogonal Win:** Even with `HERB_PREFIX_KV=0`, `MediaContextCache` (`0.27 MiB` per `280×512` BF16 visual span) skips re-running vision/audio encoders on repeated requests over the same image/clip.

---

## 5. Single-L4 (`24 GiB` VRAM) Memory & Latency Budget

### 5.1 Observed PyTorch Eager Reference (`eval_summary.json`, `full_unified`)

| Benchmark Bucket (`B=1`, PyTorch `autocast(bf16)`) | Actual Seq Tokens | Median Latency (`ms`) | Min Latency (`ms`) | Peak VRAM (`MiB`) |
|---|---:|---:|---:|---:|
| `text_256` | `224` | `38.74` | `36.42` | `2,964.1` |
| `text_2048` | `1,568` | `36.29` | `32.28` | `3,124.6` |
| `img1_2048` | `1,827` | `67.54` | `63.26` | `3,164.4` |
| `aud1_2048` | `1,621` | `78.66` | `77.94` | `3,131.2` |
| `text_8192` | `6,176` | `87.77` | `87.43` | `3,676.6` |
| `img1_8192` | `6,435` | `120.62` | `115.53` | `3,741.9` |
| `aud1_8192` | `6,229` | `126.09` | `123.38` | `3,688.3` |

### 5.2 Target Single-L4 (`24,576 MiB`) Rust Candle Budget

| Memory Pool | BF16 Backbone + F32 Heads (`MiB`) | `sm_89` FP8 Linears + BF16 Emb/Norms (`MiB`) | Sizing Basis |
|---|---:|---:|---|
| **Model Weights (`748.58M`)** | `1,435.84` | `~880.00` | Header-verified (`1,419.77` backbone + `16.07` heads `F32`) |
| **CUDA Context + cuBLASLt + Graphs** | `650.00` | `700.00` | CUDA runtime, cuBLASLt FP8 workspace, `B=1` capture pools |
| **Activation Scratch (`L <= 32,768`, tiled MQA SDPA + packed Q/O taps)** | `900.00` | `900.00` | Online tiled SDPA on 4 full layers (`<8 MiB` scores vs `16 GiB` untiled!) + `24 MiB` packed `Q/O` taps |
| **Vision/Audio Transient + `MediaContextCache` (64 LRU)** | `512.00` | `512.00` | `<120 MiB` vision (`FA2`), `<100 MiB` chunked audio, cached `[280,512]` spans & pre-pool box feats |
| **`PrefixKvCache` Budget (when `HERB_PREFIX_KV=1`: `4×32K` or `16×2K` windowed)** | `1,104.00` | `1,104.00` | `276 MiB` per `32K` prefix (`4` MQA layers + `512`-win sliding) |
| **Total Peak Resident Footprint** | **`4,601.84 MiB` (`4.49 GiB`)** | **`~4,096.00 MiB` (`4.00 GiB`)** | **`19.5–20.0 GiB` (`81%`) free VRAM** on `24 GiB` L4 |

**Projected Single-L4 Candle Latency Targets (Pending M1–M4 Verification at Matched Demand):**  
Eliminating Python/HF eager overhead, applying `flash_attn_varlen_windowed` to the `20` sliding layers (`head_dim=256`), `flash_attn` (`head_dim=64`) to `gemma4_vision`, packed Q/O span taps (`head.rs`), and CUDA Graphs targets **`<= 6–10 ms` (`text_256`)**, **`<= 18–25 ms` (`text_2048` / cached `img1_2048`)**, and **`<= 50–70 ms` (`8K` multimodal)** — providing a *hypothetical* upper-bound fleet burn reduction from **`$2.40/hr` -> `$0.80/hr` (`1 × L4`, `-66.7%`)** or **`$1.60/hr` (`min_replica=2` HA, `-33.3%`)** once verified against the matched mixed-workload soak and HA triggers below.

### 5.3 2nd-Replica / HA Retention Triggers (`min_replica=2` @ `$1.60/hr`, `-33.3%` vs `$2.40/hr`)

Fitting weights + `32K` activations in `4.49 GiB` (`~81%` free L4 VRAM) establishes single-GPU **memory feasibility**, not single-replica production sufficiency. Independent of VRAM headroom, production cutover MUST retain **`min_replica=2` (`$1.60/hr`, still `-33.3%` below the `$2.40/hr` 3-endpoint baseline)** whenever any of the following triggers hold:

1. **Zero-Downtime Rolling Deploys & Single-Instance Fault Tolerance:** `min_replica=1` exposes HF endpoint rollouts, model cold loads, L4 instance pre-emptions, and healthcheck restarts to active traffic brownouts/5xx windows; `min_replica=2` maintains uninterrupted availability across rolling updates and single-node failures.
2. **Burst Queueing Beyond p95 SLA (`32K` / Vision / Audio Concurrency):** Single-GPU VRAM does not avoid compute serialization when concurrent `32K` prefills, `gemma4_vision` (`2,520`-patch), and `gemma4_audio` frames arrive together; whenever mixed-workload burst tests show p95 queue wait + execution approaching endpoint SLA, a second replica is mandatory.
3. **Tail-Latency Isolation (`<= 8 ms` Text Routing vs Heavy Multimodal):** Low-latency text decision/routing calls (`<= 8 ms` target) incur severe head-of-line blocking behind multi-megabyte vision/audio/`32K` requests on a single worker; retaining `min_replica=2` (or lane-separated replicas) prevents heavy multimodal requests from blowing up interactive routing p95/p99.

**Pre-Consolidation Measurement Gate:** Before retiring any legacy replica (`3->1` or `3->2`), staging benchmarks must compare the consolidated configuration against the live 3-endpoint baseline at **matched service demand** across (i) mixed concurrent text + vision + audio + `TaskLoRA`/head adapters, (ii) burst p95 queue wait and end-to-end latency, (iii) peak VRAM under concurrency, and (iv) failure/rolling-restart recovery — gated on untouched model certification (`Diag 1`, invariance Brier, `SEALED150`) first.

---

## 6. Phased Rust Implementation Plan (Dev-Only Until Gate Pass)

| Milestone | Scope | Concrete Acceptance Gate | Target Effort |
|---|---|---|---|
| **M0 (Complete — This PR)** | Header-only checkpoint audit, Candle gap matrix, L4 budget, and locked JSON/pytest tensor contract ([`tests/test_eg2_candle_tensor_contract.py`](../tests/test_eg2_candle_tensor_contract.py)). | `pytest` tensor contract pass (`1,496` tensors); `verify_docs_drift.py --strict` pass; zero prod touches. | Done |
| **M1: Text Backbone Parity (`src/model/eg2.rs`)** | `ModelFiles` EG2 detection + `BF16` exporter + SentencePiece `Eg2PromptRenderer`; `Eg2TextBackbone` (`5:1` sliding FA2 + tiled `head_dim=512` MQA SDPA + QK-norm + 4-norm + `layer_scalar` + `ple_block` + `embedding_projection`). | Layer-by-layer parity harness vs `transformers==5.24.1` `EmbeddingGemma2Model` on CPU/Spark (`max_abs_diff <= 1e-3` in F32, `<= 1e-2` in BF16 across layers `0, 5, 11, 23` and `768`-d pooled embedding). | ~4–5 days |
| **M2: Heads, Calibration & `/v1/systemone` E2E Text** | Wire `HybridSetAttentionHead::load` + `apply_calibrator` + pre-proj `512`-d taps (`stride=2`, **R6**) into `HerbEngine` for `noul`/`boolean`, `choice`, `score`; implement key-based `"true"` resolution (`R1`) and `(eff_img_keys, eff_aud_keys)` grouping (`R4`); report `prefix_kv_supported: false` (`R5`). | Bitwise shape match on `herb_eg2_heads.safetensors` (`120` tensors); `<0.005` probability diff vs `predict_eg2_probs` (zero `noul` `1 - p` inversion!); Rust unit + `/v1/systemone` HTTP parity (`0` generative output tokens). | ~2 days |
| **M3: `gemma4_vision`, `gemma4_audio` & `SpatialBoxHeadV3`** | Implement `Gemma4VisionEncoder` (axial 2D RoPE + `3×3` pool + `FA2`) and `Gemma4AudioEncoder` (conv subsampling + Macaron `ClippedLinear` + chunked relative attn); parameterize `SpatialBoxHeadV3` for `k=3`; align Rust media preprocessors (`media.rs`). | Vision parity (`<= 1e-2` patch diff) + audio parity (`<= 1e-2`) + `box` IoU diff `<= 0.002` against `predict_eg2_probs` / `forward_box` on `REAL60` & `SEALED150` dev subset on Spark GB10. | ~5–7 days |
| **M4: Matched-Demand Staging Soak, FP8 & HA-Gated Rollout** | Optional `sm_89` FP8 quantization pass (`export_eg2_for_rust.py`), `HERB_PREFIX_KV` `prefix_kv_supported: false` verification (`R5`), isolated L4 staging soak at **matched service demand** (mixed text + `32K` + `box` + vision + audio + adapters under burst/concurrency + fault/rolling-restart recovery); **2-stage rollout (`R2` + Section 5.3 HA gate):** retire `380m`+`omni-v3` first (`$1.60/hr` baseline or HA pair), retire `150m` only after `HER-28` adds `SpanHead` + LoRAs, retaining `min_replica=2` (`$1.60/hr`, `-33.3%`) if Section 5.3 triggers apply. | Untouched model certification (`Diag 1`, invariance Brier, `SEALED150`) passed FIRST; `0` OOMs through `32,768` tokens under concurrent burst; p95 queue wait, tail latency (`<= 8 ms` text routing isolation), peak VRAM, and failover recovery verified vs 3-endpoint baseline (zero live cutover without Founder GO). | ~2–3 days |
