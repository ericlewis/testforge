# Herb-Omni v3 ("No-Bridge" Early-Fusion) Architecture & Serving Specification

- **Status:** Implemented (`src/testforge/modeling/herb_omni_v3.py`, `tests/test_herb_omni_v3.py`) — ready for `@vp-serving` Candle co-review and `@vp-training` `$0` DGX Spark 2-stage pilot.
- **Charter & Pins:** Founder Charter `#132`, Candle Serving Co-Design Pins `#136`, Live L4/GB10 Token-Budget Sweep `#143`, Coordinator Budget Lock `#146`.
- **Canonical Endpoint:** `https://herb.ericlewis.ai/v1/systemone`
- **Reference Text Backbone:** `UltraBERT-150M` (`v1.1.4` `6bff1d3c`, `num_hidden_layers=24` `L0..23`, `hidden_size=768`, `intermediate_size=1024`, `num_attention_heads=6`, `head_dim=128`, sliding window `128` on 2 of 3 layers + full global attention on every 3rd layer `L2, L5, L8, L11, L14, L17, L20, L23`). All layer loops in `herb_omni_v3.py` resolve depth dynamically from `config.num_hidden_layers` / `len(backbone.layers)`.

---

## 1. Executive Summary: Why Drop the Bridges?

In Herb-Omni `v2.1`, external cross-attention bridges (`VisionCrossAttnBridge` and `AudioCrossAttnBridge`) plus a secondary `q_only` backbone pass add **+4.0 ms GPU overhead** on single-image L4 requests (`8.77 ms` vs `~4.8 ms` bridge-free) and require bespoke cross-image adapters whenever an instruction references one image inside another (e.g., TypeSafe Payload 2: `state="<shelf_liquids>"`, `instructions="Where is <water_molecule>?"`, projecting onto `<jev_ph>`).

**Herb-Omni v3 ("No-Bridge" Early-Fusion)** removes both bridges completely and fuses all modalities natively inside `UltraBERT-150M`'s bidirectional transformer layers:

1. **Zero Cross-Attention Bridges:** Drops `VisionCrossAttnBridge` and `AudioCrossAttnBridge` (`"fusion_mode": "early_inline"`, `"has_vision_fusion": false`, `"has_audio_fusion": false`, `"box_head_version": 3`). Reuses frozen/warm-started `UltraBERT-150M`, `SigLIP2-NaFlex` + `NaFlexPixelShuffleProjector`, and `Dasheng` + `DashengAudioProjector`.
2. **Inline `<asset>` Span Injection:** Splices projected boundary-wrapped media spans directly into `UltraBERT` `inputs_embeds` at `<asset_key>` placeholder locations (with prefix fallback when no placeholder appears in text), so all `N` bidirectional layers attend directly across `image_1 <-> image_2 <-> audio <-> JSON state <-> question <-> options`.
3. **ContextVar-Gated Flat Modality LoRA:** Guarantees **exact `0.000000` max abs diff** on text-only calls (`active=False`), stores flat Candle-ready `.lora_A` / `.lora_B` keys, and supports load-time merging (`HERB_MERGE_MODALITY_LORA=1`) for **`0.00 ms` runtime overhead** on multimodal-only replicas.
4. **Bridge-Free `SpatialBoxHeadV3`:** Reads last-layer `UltraBERT` contextualized visual patch hidden states at the exact spliced target-scene span `[content_start : content_end]` fused with a lightweight pre-shuffle `SigLIP2` 2-level UNet/FPN high-res skip — zero cross-attention blocks and zero bespoke multi-image adapters.
5. **Shared-State Block-Diagonal Multi-Question Packing:** Encodes `[media + JSON state]` **once** for multi-question payloads (`6q` TypeSafe Payload 2) with strict sibling question isolation (`q_k` never attends to `q_j`), cutting 4-image `6q` GPU latency from `29.26 ms` (`v2.1`) down to **`~11.1 ms` (`2.6x` faster)** at `64 tok/img` and **`~13.9–16.0 ms`** at `144 tok/img`.

---

## 2. Backward-Compatible `config.json` Schema (`#136` Pin 1)

Legacy `v2.1` / `v2.2` checkpoints omit `"fusion_mode"`. Both Python (`resolve_fusion_mode()`) and Rust (`deploy/herb_serve_rs/src/config.rs`) MUST default `"fusion_mode"` to `"bridge"` when absent so existing checkpoints remain 100% unaffected.

```json
{
  "model_type": "herb_multimodal",
  "architectures": ["HerbOmniV3ForDecisions"],
  "fusion_mode": "early_inline",
  "has_vision": true,
  "has_audio": true,
  "has_box_head": true,
  "has_vision_fusion": false,
  "has_audio_fusion": false,
  "box_head_version": 3,
  "box_head_dim": 256,
  "num_hidden_layers": 24,
  "hidden_size": 768,
  "vision_type": "siglip2_naflex",
  "vision_hidden_size": 768,
  "vision_projector_hidden_size": 768,
  "vision_pixel_shuffle_factor": 2,
  "default_image_tokens": 64,
  "highres_box_tokens": 144,
  "vision_max_num_patches": 256,
  "audio_type": "dasheng",
  "audio_hidden_size": 768,
  "audio_projector_hidden_size": 768,
  "audio_pool_stride": 4,
  "modality_lora": {
    "rank": 32,
    "alpha": 32.0,
    "targets": [
      "q_proj",
      "k_proj",
      "v_proj",
      "o_proj",
      "gate_proj",
      "up_proj",
      "down_proj"
    ]
  },
  "shared_state_dense_sdpa_max_len": 1024
}
```

### Invariants Enforced by `HerbOmniV3Config`
- When `fusion_mode == "early_inline"`, `has_vision_fusion` and `has_audio_fusion` MUST both be `false`.
- `default_image_tokens = 64` (`256` raw SigLIP2 patches + `2x2` PixelShuffle) for `choice` / `score` / `noul` requests.
- `highres_box_tokens = 144` (`576` raw SigLIP2 patches + `2x2` PixelShuffle) for `box` / dense OCR requests.
- `NaFlexPixelShuffleProjector` also supports configurable `scale` and `max_tokens` adaptive 2D grid pooling so token budgets `64 / 100 / 144` can be switched at runtime without retraining or changing shapes.

---

## 3. Inline `<asset>` Span Injection into `UltraBERT` `inputs_embeds` (`#136` Pin 2)

### 3.1 Boundary-Wrapped Media Tensor Contract
Every encoded media item is wrapped with learned boundary embeddings **before** splicing:
- **Image span (`MediaSpan`):** `[<img_start>, projected_patches[0..hg*wg], <img_end>]` of shape `[hg * wg + 2, H]`
- **Audio span (`MediaSpan`):** `[<aud_start>, projected_frames[0..T_aud], <aud_end>]` of shape `[T_aud + 2, H]`

Because boundary tokens live inside each media span tensor, Candle's `ultrabert.rs` needs only a single generic splice primitive:

```rust
// Matches SplicedSequence.inline_spans_candle in herb_omni_v3.py
inline_spans: Vec<(usize, Tensor)> // (output_start_offset, boundary_wrapped_media_tensor)
```

This layout works identically on both FA2 `varlen` and dense SDPA / T4 paths.

### 3.2 Multi-Image Cross-Reference & Prefix Fallback
`splice_inline_media_embeds(text_embeds, placeholder_spans, media_spans, prefix_insert_pos=0)` supports both patterns transparently:

```text
Multi-image inline cross-ref (TypeSafe Payload 2):
  text:   state = "Inspect <shelf_liquids>"  |  Q = "Where is <water_molecule>?"
  splice: [Inspect] [<img_start>, shelf_patches (hg*wg), <img_end>]
          [Where is] [<img_start>, water_patches (hg*wg), <img_end>] [?]

Prefix fallback (no <asset> placeholder in text):
  text:   state = "{...}" | Q = "Is the spill hazardous?"
  splice: [<img_start>, img_patches, <img_end>] [<aud_start>, aud_frames, <aud_end>]
          [state_tokens...] [question_tokens...]
```

- **Partial inline + fallback:** Any asset referenced by `<asset_key>` is spliced in place; any unreferenced asset in `media_spans` is inserted at `prefix_insert_pos` (`0` or `1` after BOS) in input order with `was_inline=False`.
- **Exact Coordinate Tracking (`SplicedMediaCoord`):** For every spliced span, Python records `(key, modality, start, end, content_start, content_end, hp, wp, hg, wg, was_inline)` where `content_start = start + 1`, `content_end = end - 1`, and `content_end - content_start == hg * wg` for images.
- **Span Remapping:** `SplicedSequence.remap_span(orig_start, orig_end)` maps pre-splice `state` / `question` / `option` token spans into exact post-splice indices for `HybridSetAttentionHead` pooling.

---

## 4. ContextVar-Gated Modality LoRA (`0.000000` Text Parity + Candle Mergeable, `#136` Pin 3)

### 4.1 Safetensors Key Layout (Zero Remapping)
`ModalityLoRALinear` keeps base `nn.Linear` parameter names (`weight`, `bias`) unchanged and registers `lora_A` (`[r, in]`) and `lora_B` (`[out, r]`, zero-initialized) directly on the wrapped module. Across all `i in 0..num_hidden_layers` (`0..23` for `UltraBERT-150M`):

```text
backbone.layers.{i}.self_attn.q_proj.weight   # [768, 768]   (untouched UltraBERT v1.1.4)
backbone.layers.{i}.self_attn.q_proj.lora_A   # [32, 768]    (Kaiming uniform)
backbone.layers.{i}.self_attn.q_proj.lora_B   # [768, 32]    (zero-initialized)
backbone.layers.{i}.self_attn.k_proj.lora_{A,B}
backbone.layers.{i}.self_attn.v_proj.lora_{A,B}
backbone.layers.{i}.self_attn.o_proj.lora_{A,B}
backbone.layers.{i}.mlp.gate_proj.lora_A      # [32, 768]
backbone.layers.{i}.mlp.gate_proj.lora_B      # [1024, 32]
backbone.layers.{i}.mlp.up_proj.lora_{A,B}
backbone.layers.{i}.mlp.down_proj.lora_A      # [32, 1024]
backbone.layers.{i}.mlp.down_proj.lora_B      # [768, 32]
```

Total LoRA parameter budget at `rank=32`, `24` layers, `hidden=768`, `intermediate=1024`:
- Self-attention (`4 × 2 × 32 × 768`): `196,608` params/layer
- MLP (`3 × 32 × (768 + 1024)`): `172,032` params/layer
- Total across 24 layers: **`8,847,360` params (~8.85M, ~17.7 MB in BF16)**.

### 4.2 Dual Serving Modes
1. **Runtime-Gated Mode (Unified Text + Omni Replica, default):**
   - `modality_lora_context(active=False)` on text-only calls (`images=None, audio=None`) executes `F.linear(x, self.weight, self.bias)` directly -> **bit-identical `0.000000` max abs diff** vs untouched `UltraBERT-150M` (`v1.1.4`).
   - `modality_lora_context(active=True)` (or per-sample tensor mask `[B]` for mixed training batches) adds `(alpha / r) * x @ lora_A^T @ lora_B^T` in FP32 and casts back to backbone dtype.
2. **Load-Time Merged Mode (`HERB_MERGE_MODALITY_LORA=1`, Multimodal-Only Replica):**
   - Calls `merge_modality_lora()` once at model load: `W <- W + (alpha / r) * lora_B @ lora_A` (optionally replacing `ModalityLoRALinear` with plain `nn.Linear`).
   - Runtime overhead is **`0.00 ms`** and outputs match gated `active=True` within `< 1e-5` (FP32).

---

## 5. Bridge-Free `SpatialBoxHeadV3`

`SpatialBoxHeadV3` eliminates all 3 multi-head attention blocks (`xattn1`, `v_sattn`, `xattn2`) from `v2` (`spatial_box_head.py`) and needs **zero bespoke cross-image adapters**:

```mermaid
flowchart LR
    UB["UltraBERT Last Layer\nlast_hidden[content_start:content_end]\n[hg*wg, 768]"] --> L1["Level 1 Coarse\nLN+Linear + 2D Coords\nSepConv2d(d=1) -> [D, hg, wg]"]
    L1 --> UP["Bilinear Upsample\n-> [D, hp, wp]"]
    SIG["Pre-Shuffle SigLIP2 Skip\n[hp*wp, 768]"] --> L2["Level 2 High-Res Skip\nLN+Linear + RawContrast\n+ LogMag + 2D Coords -> [D, hp, wp]"]
    UP --> FPN["2-Level UNet/FPN Fusion\nConcat [2D] -> 1x1 Conv+GN+GELU\nSepConv2d(d=1) -> SepConv2d(d=2)"]
    L2 --> FPN
    FPN --> MASK["Dense 2D Mask Head\n[hp, wp] mask_logits / mask_prob"]
    FPN --> EDGE["Mask-Gated 1D Marginals\ny_head [hp,4], x_head [wp,4]\n-> (top, left, bottom, right)"]
    MASK --> EDGE
    EDGE --> CONF["Soft Inside-Box Pool +\n10 Sharpness/Mask Stats\n-> Calibrated confidence"]
```

### Why Multi-Image Cross-Reference Works Out of the Box
In Payload 2 (`state="<shelf_liquids>"`, `instructions="Where is <water_molecule>?"`), both `<shelf_liquids>` and `<water_molecule>` are spliced into `UltraBERT`. Across all 24 bidirectional layers, every visual patch token in `<shelf_liquids>` directly attends to `<water_molecule>`, `<ghs02>`, `<jev_ph>`, audio, JSON state, and instructions. To localize onto `<shelf_liquids>` (or `<jev_ph>`), `SpatialBoxHeadV3.forward_from_sequence()` simply slices `last_hidden_state[coord.content_start : coord.content_end]` for the requested target image key and fuses it with that image's pre-shuffle SigLIP2 patch grid.

> **CRITICAL Attention Guardrail (`#175` / `#180` — Full-Bidirectional `box` Dispatch):** Because `SpatialBoxHeadV3` reads contextualized target-scene visual tokens located inside the `[media + state]` prefix, every `type: "box"` question MUST execute under **full-bidirectional** attention (NEVER inside a prefix-isolated block-diagonal mask where `Prefix` is blocked from attending to `q_k`, which would make `SpatialBoxHeadV3` question-blind!). In multi-question payloads that mix `noul`/`choice`/`score` with `box`, pack all `noul`/`choice`/`score` questions into the prefix-isolated shared-state pass (§6) and dispatch each `type: "box"` question in its own **full-bidirectional** pass reusing `MediaContextCache` (`media_enc ~0.05 ms`).

### Box & Confidence Guarantees
- Differentiable edge order invariants: `0.0 <= top <= bottom <= 1.0` and `0.0 <= left <= right <= 1.0`.
- Bounded sub-patch refinement (`±0.5 / hp`, `±0.5 / wp` via `tanh`) around soft-argmax marginal edge expectations.
- `confidence = sigmoid(conf_logit)` calibrated from inside-box pooled features, coarse context summary, edge distribution entropy/peak sharpness, and mask activation.

---

## 6. Shared-State Block-Diagonal Multi-Question Packing & Candle Serving Strategy (`#136` Pin 4, `#175`)

### 6.1 Exact `[total_len, total_len]` Attention Mask & Shared RoPE Positions (`noul`/`choice`/`score` Only)
Given a shared media+state prefix of length `P = prefix_len` and `K` sibling `noul`/`choice`/`score` questions of lengths `[q_0, q_1, ..., q_{K-1}]` (`total_len = P + sum(q_k)`):

| Query Rows | Keys `[0 : P)` (Media+State) | Keys `q_k` (Self) | Keys `q_j` (`j != k`, Siblings) |
|---|:---:|:---:|:---:|
| Prefix `[0 : P)` | **Allow (Bidirectional)** | **Mask (0)** | **Mask (0)** |
| Question `q_k` | **Allow (Bidirectional)** | **Allow (Bidirectional)** | **Mask (0)** |

- **Zero prefix leakage:** Prefix tokens never attend to question tokens, so shared state representations are invariant to which or how many sibling questions are packed (`HybridSetAttentionHead` pools strictly over `q_k` tokens, which attend to all of `Prefix`).
- **Strict sibling isolation:** `q_k` and `q_j` (`k != j`) have exact zero attention weight between them (`0.000000` cross-question drift).
- **Shared logical RoPE positions (`build_shared_state_position_ids`):** Prefix tokens take positions `[0, 1, ..., P-1]`; EVERY question `q_k` starts at `[P, P+1, ..., P+q_k-1]`. Under both global layers and `local_window=128` sliding-window layers (`apply_sliding_window_to_mask`), a packed `Kq` pass is **mathematically identical** to `K` independent **prefix-isolated** `1q` passes `[prefix, q_k]` (note: exact `Kq == K × 1q` equivalence assumes prefix-isolated `1q` masking where `Prefix` does not attend to `q_0`, which MUST be matched between Stage 1/2 training and serving for `noul`/`choice`/`score`).
- **Mandatory `type: "box"` exclusion (`#175` / `#180`):** NEVER place `type: "box"` questions inside the prefix-isolated mask; always dispatch `box` questions with a **full-bidirectional** pass (reusing `MediaContextCache`, `media_enc ~0.05 ms`) so target-scene visual patches attend directly to the box query and visual exemplars.

### 6.2 Candle / Rust Execution Routing (`#136` Pin 4 & `#175`)
Because `candle_flash_attn::flash_attn_varlen` takes `cu_seqlens` (disjoint sequences) and does not accept arbitrary 2D prefix-shared masks, `herb-serve` selects the optimal kernel per request (`select_serving_attention_path`):

1. **Fast-Path (`noul`/`choice`/`score` with `total_len <= 1024`) — Dense SDPA Packed (`dense_sdpa_packed`):**
   - Encodes `[inline media + JSON state]` **ONCE** in a single `UltraBERT` forward pass with the 2D prefix-isolated block-diagonal additive mask (`float32` / `bf16` `[1, 1, L, L]`, `<= 1024 × 1024` = **~2–4 MB per head**, ~17 MB total across 6 heads).
   - Used for all standard `1q`–`6q` multimodal `choice`/`score`/`noul` requests including TypeSafe Payload 2 (`4 imgs × 64 tok + state + 6q ≈ 600–850 tok <= 1024`!).
2. **`type: "box"` Full-Bidirectional Path (`full_bidirectional_box`):**
   - Reuses projected media spans from `MediaContextCache` (`media_enc ~0.05 ms`) and dispatches each `box` question through a **full-bidirectional** pass (FA2 `varlen` or dense SDPA with zero prefix masking) so `SpatialBoxHeadV3` reads fully query-conditioned target-scene patch states.
3. **Long-Context Fallback (`noul`/`choice`/`score` with `total_len > 1024`) — `MediaContextCache` + Batched FA2 `varlen` (`media_cache_varlen`):**
   - Caches projected SigLIP2 / Dasheng media spans in `MediaContextCache` and dispatches each question sequence through `candle_flash_attn::flash_attn_varlen_windowed` using `inline_spans: Vec<(usize, Tensor)>` so peak attention memory stays `O(L)` even at `16k` context.

---

## 7. Locked Token-Budget & Live Latency Matrix (`@vp-perf` `#143` / `#146`)

Live measurements on NVIDIA L4 (`Server-Timing: infer` + `media_enc`, receipt `~/bucket/perf/omni_v3_l4_token_budget_20261201.json`) and GB10 ratio (`L4` is `1.08–1.12x` faster than `GB10`, so `< 27 ms` on DGX Spark GB10 guarantees `< 25 ms` on L4):

### 7.1 `UltraBERT-150M` Context Scaling (`1q` vs `6q` Naive vs `6q` Shared-State Packed)

| Context Budget `T` | `1q` L4 `infer p50` | `6q` Naive (`6×T` tok) | `6q` Packed (`T + ~225` tok) | Packed Speedup | GB10 Est. (`1.10×` L4) |
|---|---:|---:|---:|---:|---:|
| `~311` tok (`256` budget) | **`5.29 ms`** | `15.65 ms` (`1896` tok) | **`~6.3 ms`** (`536` tok) | **`2.5×`** | `~6.9 ms` |
| `~626` tok (`512` budget) | **`7.25 ms`** | `29.42 ms` (`3786` tok) | **`~7.5 ms`** (`851` tok) | **`3.9×`** | `~8.3 ms` |
| `~956` tok (`768` budget) | **`8.36 ms`** | `43.23 ms` (`5766` tok) | **`~10.3 ms`** (`1181` tok) | **`4.2×`** | `~11.3 ms` |
| `~1271` tok (`1024` budget) | **`11.64 ms`** | `59.42 ms` (`7656` tok) | **`~13.0 ms`** (`1496` tok) | **`4.6×`** | `~14.3 ms` |

### 7.2 Per-Image Token-Budget Table (`64 / 100 / 144` Patches/Image, `2×2` PixelShuffle)

SigLIP2 `media_enc` on L4: `1 img = 2.76 ms` | `2 imgs = 2.82 ms` | `4 imgs = 3.74 ms` (varlen FA2 batches 4 images in `< 1 ms` incremental cost).

| Profile | Raw Patches | Projected Tokens / Img (+2 bounds) | 1-Img `1q` Total GPU (L4) | 4-Img `6q` Packed Tokens (`120` state + `225` `6q`) | 4-Img `6q` Packed GPU (L4) | Serving Path |
|---|---:|---:|---:|---:|---:|---|
| **Default (`choice`/`score`/`noul`)** | `256` (`16×16`) | **`64`** (`66`) | **`~8.1 ms`** | **`609` tok** | **`~11.1 ms`** (`2.6×` faster vs `v2.1` `29.26 ms`) | `dense_sdpa_packed` (`<= 1024`) |
| **Mid / Balanced** | `400` (`20×20`) | **`100`** (`102`) | **`~9.0 ms`** | **`753` tok** | **`~12.5 ms`** | `dense_sdpa_packed` (`<= 1024`) |
| **High-Res (`box` / Dense OCR)** | `576` (`24×24`) | **`144`** (`146`) | **`~10.0 ms`** | **`929` tok** | **`~13.9–16.0 ms`** (`< 25 ms` SLA) | `dense_sdpa_packed` (`<= 1024`) |

> **Locked Production Defaults (`#146`):** `default_image_tokens = 64`, `highres_box_tokens = 144`, `shared_state_dense_sdpa_max_len = 1024`. All three budgets (`64 / 100 / 144`) fit a 4-image `6q` Payload 2 request inside `<= 1024` tokens, keeping the entire request on the dense SDPA packed fast-path well under the `< 25 ms` GPU SLA!

---

## 8. 2-Stage `$0` DGX Spark Pilot Integration (`@vp-training`)

`HerbOmniV3.configure_training_stage(stage)` directly implements the `#132` Spark pilot freeze schedule:

| Stage | Trainable Parameters | Frozen Parameters | Objective / Notes |
|---|---|---|---|
| `stage1_projector` | `vision_projector`, `audio_projector`, `img_start/end_embed`, `aud_start/end_embed`, `box_head` | `backbone` (`UltraBERT-150M`), `vision_encoder`, `audio_encoder`, `decision_head` | Align projected inline media tokens into `UltraBERT`'s embedding manifold without moving text weights (`0.000000` text diff). |
| `stage2_lora` (**Arm A**) | Flat `backbone.layers.*.lora_{A,B}` (`r=32, alpha=32.0`, all `N` layers) + projectors + boundary embeds + `box_head` | Base `backbone` weights, `vision_encoder`, `audio_encoder`, `decision_head` | Guaranteed **`0.000000` text-only regression** via `modality_lora_context(active=False)`; mergeable via `HERB_MERGE_MODALITY_LORA=1`. |
| `stage2_full` (**Arm B**) | Full `backbone` weights + projectors + boundary embeds + `box_head` | `vision_encoder`, `audio_encoder`, `lora_{A,B}` | Trained with 40% `stage3_ready/` text replay + LwF anchor; compared head-to-head against Arm A & `v2.1` bridge on `@vp-evals` harness. |
| `stage2_ultravbert_lora` (**Arm C**) | Flat `backbone.layers.*.lora_{A,B}` (SVD-warm-started from `UltraVBERT` DoRA delta) + `UltraVBertConnector` (`9.44M` warm-started) + `DashengAudioProjector` + boundary embeds + `box_head` | Base `Herb-150M v1.1.4` `backbone` weights (`0.000000` text diff), warm-started `SigLIP2-B/16-512` `vision_encoder`, `Dasheng` `audio_encoder`, `HybridSetAttentionHead` | Drop-in **MIT warm-start ablation arm** leveraging `athrael-soju/UltraVBERT`'s `9.26B`-token multimodal pretraining while preserving exact `0.000000` text parity & `Dasheng` audio (§9). |

---

## 9. `UltraVBERT` (MIT) Warm-Start Arm (Arm C)

Full forensic dissection: [VELA3_ULTRAVBERT_AUDIT.md](file:///home/ericlewis777_gmail_com/.gemini/antigravity/worktrees/1ceca40b-5c73-4db3-8cc0-29196328a97b/swarm-ic-vela-audit-53b4a483/docs/VELA3_ULTRAVBERT_AUDIT.md) (Part A).

`athrael-soju/UltraVBERT` (**MIT**; base components `UltraBERT-150M` + `SigLIP2-B/16-512` Apache-2.0) is a `247M`-parameter early-fusion encoder pretrained on **`9.26B` tokens** of Docmatix, FineVision (OCR/docs, screenshot-to-code, charts, tables, captioning, math, VQA), The Cauldron, and rendered RLHN-680K pages. Its text encoder has the **exact same `UltraBERT-150M` layer geometry** (`24L`, `H=768`, `I=1024`, `6` heads, `d=128`, `sw=128` 2:1 local/global) as `Herb-150M v1.1.4` (`6bff1d3c`), making it a drop-in warm-start ablation arm (**Arm C**) alongside Arm A (`stage2_lora`) and Arm B (`stage2_full`) for `@vp-training`.

### 9.1 Exact Weight-Loading & Key-Mapping Bridge (`athrael-soju/UltraVBERT` -> `HerbOmniV3ForDecisions`)

| `athrael-soju/UltraVBERT` Tensor (strip `model.` if from `ForMaskedLM`) | Source Shape | `HerbOmniV3` / Candle Target Key | Conversion & Load Contract |
|---|---|---|---|
| `vision_model.embeddings.patch_embedding.weight` | `[768, 3, 16, 16]` (`Conv2d`, **CHW**) | `vision_encoder.embeddings.patch_embedding.weight` | **MANDATORY `CHW -> HWC` permute:** `w.permute(0, 2, 3, 1).reshape(768, 768)` to match Candle's `[hp, wp, 16, 16, 3]` HWC patchify order (`deploy/herb_serve_rs/src/media.rs:181`). Direct `.reshape(768, 768)` scrambles RGB channels! |
| `vision_model.embeddings.patch_embedding.bias` | `[768]` | `vision_encoder.embeddings.patch_embedding.bias` | Direct 1:1 copy (`[768]`). |
| `vision_model.embeddings.position_embedding.weight` | `[1024, 768]` (`32×32` grid) | `vision_encoder.embeddings.position_embedding.weight` | Direct 1:1 copy (`[1024, 768]`); set `vision_config.num_patches = 1024`. Candle `Siglip2VisionEncoder::load` computes `grid_size = 32` and `resize_pos_embed(hp, wp)` works natively! |
| `vision_model.encoder.layers.{0..11}.*` & `post_layernorm.*` | `12L`, `H=768`, `I=3072`, `12h` | `vision_encoder.encoder.layers.{0..11}.*` & `post_layernorm.*` | Direct 1:1 copy (`86,433,024` params total; drop `vision_model.head.*` per `_keys_to_ignore_on_load_unexpected`). |
| `connector.modality_projection.proj.weight` | `[768, 12288]` (`4×4` shuffle, bias-free) | `vision_projector.proj.weight` | Direct 1:1 copy when `vision_projector_type: "ultravbert_connector"` and `vision_pixel_shuffle_factor: 4`. Unit-test `4×4` pixel-shuffle channel layout parity against `ModernVBertConnector.pixel_shuffle` on a random `[1, 1024, 768]` tensor before Stage 1/2 launch. |
| `connector.norm.weight` | `[768]` (`UltrabertRMSNorm`, `eps=1e-6`) | `vision_projector.norm.weight` | Direct 1:1 copy (`9,437,952` connector params total — preserves RMS normalization into unnormalized `UltraBERT` L0 embeddings). |
| `text_model.embed_tokens.weight` | `[49280, 768]` | **DO NOT overwrite `backbone.embed_tokens.weight` (`[49152, 768]`)** | Keep `Herb-150M v1.1.4` embeddings untouched (`vocab_size = 49152`). Optionally initialize `img_start_embed` / `img_end_embed` (`[1, 768]`) from UltraVBERT's learned `<fake_token_around_image>` / `<image>` (`id=49191`) vectors. |
| `text_model.layers.{0..23}.{self_attn,mlp}.{q,k,v,o,gate,up,down}_proj.weight` | `168` linears (`H=768`, `I=1024`) | `backbone.layers.{0..23}.*.lora_{A,B}` (**SVD warm-start**) | Compute `ΔW = W_UltraVBERT_text - W_UltraBERT_150M_base` in FP32, take truncated SVD `U S V^T` of rank `r` (`32` or `64`), and initialize `lora_B = U * sqrt(S) / sqrt(alpha/r)`, `lora_A = sqrt(S) * V^T / sqrt(alpha/r)` while keeping **`Herb-150M v1.1.4` base weights 100% frozen**. |

**Arm C `config.json` delta keys (zero breakage to Arm A/B or legacy `v2.1`):**
```json
{
  "fusion_mode": "early_inline",
  "vision_type": "siglip2_512_patch16",
  "vision_projector_type": "ultravbert_connector",
  "vision_pixel_shuffle_factor": 4,
  "vision_max_num_patches": 1024,
  "default_image_tokens": 64,
  "highres_box_tokens": 320,
  "vision_tile_mode": "none_default_or_2x2_global_box"
}
```
*(When `vision_projector_type` is omitted, Python and Candle default to `"naflex_mlp"` with `vision_pixel_shuffle_factor = 2`, keeping Arm A/B unchanged.)*

### 9.2 Token-Budget & Latency Trade-Off Under `@vp-perf`'s `<= 1024` L4 Budget

Comparing `UltraVBERT`'s `4×4` PixelShuffle @ `512px` / `1024px` (`2×2` tile + global) directly against our locked `SigLIP2-NaFlex` `2×2` PixelShuffle budgets (§7.2):

| Vision Profile | Raw Patches / Img | Shuffle | Projected Tokens / Img (+2 bounds) | 1-Img `1q` `box` Tokens (`+40` text) | 4-Img `6q` Packed Tokens (`120` state + `225` `6q`) | Fits `<= 1024` `dense_sdpa_packed`? | SigLIP2 Passes / Img |
|---|---:|---:|---:|---:|---:|:---:|---:|
| **Arm A/B Default (`NaFlex 64`)** | `256` (`16×16`) | `2×2` | **`64`** (`66`) | `106` tok | **`609` tok** (`~11.1 ms` L4) | **YES** (1-img & 4-img `6q`) | `1` |
| **Arm A/B High-Res (`NaFlex 144`)** | `576` (`24×24`) | `2×2` | **`144`** (`146`) | `186` tok | **`929` tok** (`~13.9–16.0 ms` L4) | **YES** (1-img & 4-img `6q`) | `1` |
| **Arm C Default (`UltraVBERT 512px`, no tiling)** | `1,024` (`32×32`) | `4×4` | **`64`** (`66`) | `106` tok (`32×32` high-res skip for `SpatialBoxHeadV3`!) | **`609` tok** (`~11.1 ms` backbone; slightly higher SigLIP2 `1024`-patch enc) | **YES** (1-img & 4-img `6q`) | `1` |
| **Arm C Optional Tiled (`UltraVBERT 1024px`, `2×2` + global)** | `5 × 1,024` (`5,120`) | `4×4` | **`320`** (`322`+) | **`~362` tok** (1-img `box`/OCR) | **`1,633` tok** (`> 1024`!) | **1–2 imgs ONLY** (4-img `6q` falls back to `media_cache_varlen`) | **`5`** (`5×` ViT cost) |

- **Key Engineering Advantage of Arm C @ `512px` (`64` tok/img):** Every single image feeds **`1,024` (`32×32`) raw SigLIP2 patches** into `SpatialBoxHeadV3`'s Level 2 pre-shuffle UNet/FPN high-res skip (vs `256` / `576` in NaFlex) while emitting only **`64` tokens/image** into `UltraBERT` — keeping 4-image `6q` Payload 2 at **`609` tokens (`<= 1024` `dense_sdpa_packed`)**!
- **When to enable optional `2×2` + global (`320` tok/img):** Restrict `2×2` tiling strictly to **single-image dense OCR / small-text `box` (`screenspot_zs`)** where `~362` total tokens stay well under `1024` and run in the dedicated **full-bidirectional `box` pass** (§5/§6.2). For multi-image `choice`/`score`/`noul` (TypeSafe Payload 2, 2–4 images), ALWAYS keep Arm C at `512px` (`64` tok/img) or compare directly against NaFlex `144` tok/img so 4-image `6q` never spills out of `<= 1024` `dense_sdpa_packed`!

### 9.3 Preserving `0.000000` Text Parity & `Dasheng` Audio (What `UltraVBERT` / `vela3-fast-vision` Lack)

Both `athrael-soju/UltraVBERT` and `vllm-sr/vela3-fast-vision` suffer from two structural omissions that Arm C explicitly avoids:
1. **Single-Backbone ContextVar Modality LoRA (`0.000000` Text-Only Diff):**
   - `vela3-fast-vision` resorts to shipping **3 separate `254M` UltraVBERT backbones + 1 text encoder (`1.48B` / `5.72 GB`)** because full multimodal fine-tuning degrades text decisions (`37.5` DI 0.3 vs our `43.03 o1`).
   - Arm C keeps **`Herb-150M v1.1.4` (`6bff1d3c`) base weights + `HybridSetAttentionHead` 100% frozen**, injecting `UltraVBERT`'s multimodal adaptation solely through flat `ModalityLoRALinear` (`lora_A`, `lora_B`, warm-started via truncated SVD of `W_UltraVBERT_text - W_UltraBERT_150M_base`). On any text-only call (`modality_lora_context(active=False)`), Arm C executes raw `F.linear(x, weight, bias)` -> **bit-identical `0.000000` max abs diff** against `Herb-150M v1.1.4` (`43.03 o1`), while still supporting `HERB_MERGE_MODALITY_LORA=1` (`0.00 ms` overhead) on multimodal-only replicas.
2. **Native `Dasheng` Audio Path Preserved Unchanged:**
   - Neither `UltraVBERT` nor `vela3-fast-vision` supports audio.
   - Arm C instantiates the exact same **`Dasheng` + `DashengAudioProjector` (`pool_stride=4`) + `aud_start_embed` / `aud_end_embed`** (`herb_omni_v3.py:1736-1747`) and splices `[<aud_start>, frames, <aud_end>]` spans inline via `splice_inline_media_embeds` alongside `UltraVBERT`-projected visual spans. During Arm C training (`stage1_projector` -> `stage2_ultravbert_lora`), `DashengAudioProjector`, `UltraVBertConnector`, `SpatialBoxHeadV3`, boundary embeds, and flat Modality LoRA train jointly on our vision + audio + multi-image box + text-replay mixture.

### 9.4 Drop-In 3-Arm Ablation Matrix (`@vp-training` `$0` DGX Spark Pilot)

| Arm | Vision + Projector Init | Backbone Strategy | Text-Only DI 0.3 Parity | Audio Support | Key Hypothesis Tested |
|---|---|---|---|---|---|
| **Arm A (`stage2_lora`)** | `SigLIP2-NaFlex` + `NaFlexPixelShuffleProjector` (`2×2`, `64/144` tok) | Frozen `Herb-150M v1.1.4` + random-init `ModalityLoRA` (`r=32`) | **Exact `0.000000` diff (`43.03`)** | Native `Dasheng` | Cleanest NaFlex no-bridge baseline w/ guaranteed zero text drift |
| **Arm B (`stage2_full`)** | `SigLIP2-NaFlex` + `NaFlexPixelShuffleProjector` (`2×2`, `64/144` tok) | Unfrozen `Herb-150M v1.1.4` + 40% `stage3_ready/` replay + LwF | Bounded by LwF (must pass DI 0.3 gate) | Native `Dasheng` | Upper-bound multimodal plasticity when full 24L weights adapt |
| **Arm C (`stage2_ultravbert_lora`, MIT Warm-Start)** | **`UltraVBERT` `SigLIP2-B/16-512` (`HWC`-converted) + `9.44M` `UltraVBertConnector` (`4×4`, `64` tok @ `512px`, `32×32` skip)** | Frozen `Herb-150M v1.1.4` + **SVD-warm-started `ModalityLoRA` (`r=32` or `64`)** from `UltraVBERT` DoRA delta | **Exact `0.000000` diff (`43.03`)** | Native `Dasheng` | Does `UltraVBERT`'s `9.26B`-token OCR/doc/chart/VQA pretraining + `32×32` high-res skip leapfrog Arm A on VL/OCR/Box at `$0` extra pretraining cost? |

