# Herb-150M + EG2 Modal Encoders Graft (`herb_150m_ge2_graft`) Architecture & Serving Specification

- **Status:** **`Dev-Only / Architecture & Rust Config Lock (HER-69)`** — Specification and Rust `config.rs` contract lock only. Live production endpoints (`bunny:8090`, `herb-150m-rs`, `herb-omni-v3-rs`) MUST NOT be modified until every System One invariant and multimodal acceptance gate in Section 5 passes.
- **Canonical Endpoint Wire Contract:** `/v1/systemone`, `/v1/models`, `/health` (`input_tokens`-only, zero `output_tokens`, `Server-Timing`).
- **Companion References:**
  - [Herb-Omni v3 ("No-Bridge") Spec](HERB_OMNI_V3_NO_BRIDGE_SPEC.md)
  - [HER-16 EG2 Candle Serving Spec](HER_16_EG2_CANDLE_SERVING_SPEC.md)
  - Rust Config & Inventory Validator: [`deploy/herb_serve_rs/src/config.rs`](../deploy/herb_serve_rs/src/config.rs)
  - Rust Runtime-Gated Modality LoRA: [`deploy/herb_serve_rs/src/model/lora.rs`](../deploy/herb_serve_rs/src/model/lora.rs)
  - Companion Python Modeling Target (staged separately): `src/testforge/modeling/herb_150m_ge2_graft.py`

---

## 1. Executive Summary & Single-Endpoint Consolidation Rationale

Today's production serving tier splits workloads across two NVIDIA L4 (`24 GiB`, `$0.80/hr` each) endpoints: **`herb-150m-rs`** (`Herb-150M v1.1.4`, `43.03` Official Decision Index `0.3`, `~3–5 ms` pure-text latency, `span` / `router` / `guardrail_tool` adapters) and **`herb-omni-v3-rs`** (multimodal vision/audio/`box`).

The **`Herb-150M + GE2` Graft (`herb_150m_ge2_graft`)** grafts `EmbeddingGemma-2`'s pretrained multimodal encoders (`gemma4_vision` + `gemma4_audio`) directly onto the production `Herb-150M v1.1.4` (`UltraBERT` `24L`, `H=768`) text trunk inside **one unified single-checkpoint safetensors release** with runtime-toggleable `ModalityLoRALinear`:

- **Zero Pure-Text Degradation:** When a request carries no media (`has_media=false`, `modality_lora=false`), both Rust and Python skip `gemma4_vision`, `gemma4_audio`, `vision_proj`, and `audio_proj` completely and execute unmodified `Herb-150M` base linear projections — guaranteeing **exact `0.000000` max abs diff** against `Herb-150M v1.1.4` (`43.03` Official DI) at full `~3–5 ms` L4 throughput.
- **`-50%` Single-Endpoint Consolidation:** Once all promotion gates pass, one unified L4 endpoint serves pure-text (`noul`, `choice`, `score`, `span`, `router`, `guardrail_tool`) and multimodal (`vision`, `audio`, `box`) traffic, retiring the 2-L4 `herb-150m-rs` + `herb-omni-v3-rs` split (`$1.60/hr -> $0.80/hr` per active replica tier).

---

## 2. Single-Checkpoint Component Architecture (`herb_150m_ge2_graft`)

All trainable and calibrated weights are packed into **one** safetensors release (`model.safetensors` or sharded `model.safetensors.index.json`, paired with `config.json` and `tokenizer.json`, without requiring separate `joint_head_config.json` / `joint_head.safetensors` files):

| Subsystem | Tensor Prefix(es) | Source / Shape Contract | Role & Runtime Behavior |
|---|---|---|---|
| **Text Backbone** | `ultrabase.*` or `backbone.*` | `Herb-150M v1.1.4` `UltraBERT` (`24L`, `H=768`, `intermediate=1024`, `6` heads, `head_dim=128`, 2:1 sliding `128` + global on every 3rd layer) | Canonical pure-text & early-fusion bidirectional trunk. |
| **EG2 Vision Encoder** | `gemma4_vision.*` | `EmbeddingGemma-2` `gemma4_vision` (`167.76M`, `16L`, `H=768`, `intermediate=3072`, `12` heads, axial 2D RoPE `theta=100.0`, `3x3` spatial pooler -> `<= 280` tokens) | Skipped completely when `has_media=false`; produces pooled tokens + pre-pool high-res patch grid for `SpatialBoxHeadV3`. |
| **EG2 Audio Encoder** | `gemma4_audio.*` | `EmbeddingGemma-2` `gemma4_audio` (`305.61M`, `12L` Conformer, `H=1024`, `8` heads, `ClippedLinear` bounds, `output_proj_dims=1536`) | Skipped completely when no audio is present; emits `1536`-d acoustic embeddings. |
| **Modal Projectors** | `vision_proj.*`, `audio_proj.*` | `vision_proj`: `768 -> 768`; `audio_proj`: `1536 -> 768` | Align EG2 vision and audio token embeddings to `Herb-150M` `H=768` inline `<asset>` spans. |
| **Toggleable Modality LoRA** | `{ultrabase\|backbone}.layers.{i}.*.lora_{A,B}` | `ModalityLoRALinear` (`rank=32`, `alpha=32.0`, targeting `q/k/v/o/gate/up/down_proj`) | Bypassed when `has_media=false`; enabled on `has_media=true` (or merged at load time via `HERB_MERGE_MODALITY_LORA=1` on multimodal-only workers). |
| **Decision Head** | `head.*` | `HybridSetAttentionHead` (`hidden_size=768`, `num_layers=24`, `width=384`, `sab_heads=6`, `sab_ffn=768`, stride-2 scalar mix) | Scores `noul`, `choice`, `score` (+ optional `span` head) over isolated question/option spans. |
| **Spatial Localization Head** | `box_head.*` | `SpatialBoxHeadV3` (`box_head_version=3`, `box_head_dim=256`) | Bridge-free UNet/FPN localization driven by spliced target-scene hidden states + pre-pool `gemma4_vision` skip features. |
| **Modality Calibrators** | `modality_cal.*` + `config.json` | Length-3 vectors: text (`cal_a`/`cal_b`), `vision_cal_{a,b}`, `audio_cal_{a,b}`, `omni_cal_{a,b}` | Regime-specific temperature & cardinality calibration (`cal_a[1] >= 0.0` non-sharpening). |

---

## 3. Pure-Text Bit-Invariance Contract (`has_media=false`)

To preserve `Herb-150M v1.1.4` (`43.03` Official DI `0.3`) without any regression or drift:

1. **Modal Encoder Bypass:** Requests with zero visual and zero audio assets (`has_media=false`) MUST NOT invoke `gemma4_vision`, `gemma4_audio`, `vision_proj`, or `audio_proj`, and MUST pass raw text token embeddings directly to the `UltraBERT` trunk.
2. **ModalityLoRA Bypass (`modality_lora=false`):** `ModalityLoRALinear::forward(&x, has_media=false)` executes `base.forward(&x)` untouched (no `(alpha/rank) * (x @ A^T) @ B^T` addition, no cast drift), producing exact **`0.000000` max abs diff** vs standalone `Herb-150M v1.1.4` across every layer and output logit.
3. **Calibration Regime Separation:** Pure-text calls apply only text `(cal_a, cal_b)` from `decision_config` matching `Herb-150M v1.1.4`; `vision_cal`, `audio_cal`, and `omni_cal` activate strictly when image, audio, or joint audio+vision inputs are present (`has_media=true`).
4. **Latency Parity:** On NVIDIA L4 (`sm_89`), skipping the modal encoders and LoRA branch preserves `~3–5 ms` pure-text p50/p95 inference speed.

---

## 4. Two-Stage Training Plan

| Stage | Trainable Modules | Frozen Modules (`requires_grad=False`) | Objective & Data Focus |
|---|---|---|---|
| **Stage 1: Modal Projection & Box Warmup** | `vision_proj`, `audio_proj`, `box_head` (`SpatialBoxHeadV3`) | `Herb-150M v1.1.4` text trunk (`W_base`), `HybridSetAttentionHead` (`head`), pure-text `ScalarMix`, pure-text `cal_a`/`cal_b`, `ModalityLoRA` zero-locked | Align `gemma4_vision` (`768`-d pooled) and `gemma4_audio` (`1536`-d) into `Herb-150M` embedding space; learn photo & multi-image cross-reference grounding (`SpatialBoxHeadV3`). |
| **Stage 2: Joint Multimodal Instruction & Calibration** | `vision_proj`, `audio_proj`, gated `ModalityLoRALinear` (`q/k/v/o/gate/up/down_proj`), `box_head`, optional separate gated media residual, `vision_cal` / `audio_cal` / `omni_cal` | **`Herb-150M v1.1.4` base linear weights (`W_base`), `HybridSetAttentionHead` (`head`), pure-text `ScalarMix`, and pure-text `cal_a`/`cal_b` (100% frozen, `requires_grad=False`)** | Joint training on single/multi-image VQA, Audio Sealed decisions, `box` grounding, and `realworld_vqa` distillation; fit `vision_cal`, `audio_cal`, `omni_cal` on held-out calibration splits so pure-text logits can NEVER drift (`0.000000` diff). |

---

## 5. System One Invariant & Acceptance Gates

Every candidate `herb_150m_ge2_graft` checkpoint MUST clear all **6 mandatory gates** before replacing `herb-150m-rs` or `herb-omni-v3-rs`:

1. **Pure-Text Bit-Invariance Gate:** Max absolute logit/probability difference vs `Herb-150M v1.1.4` (`43.03` Official DI `0.3`) MUST equal **`0.000000`** with `has_media=false` (`modality_lora=false`).
2. **Shared-State & Polarity Isolation Gate:**
   - Adding or reordering sibling questions or `SideQuestions` preserves shared-state prefix lengths, character spans, and per-question logits within strict BF16 kernel tolerance (`< 5e-3` packed vs standalone).
   - `noul` `criteria` key order (`{"true": ..., "false": ...}` vs `{"false": ..., "true": ...}`) is output-invariant.
3. **Photo Box Gate:** `>= 85.0%` localization accuracy on Photo Box evaluation.
4. **Multi-Image Gate:** `>= 95.0%` accuracy on Multi-Image cross-reference evaluation.
5. **Audio Sealed Gate:** `>= 88.0%` accuracy on Audio Sealed evaluation.
6. **Paired `realworld_vqa` Lift Gate:** Statistically positive paired lift on `realworld_vqa` relative to the incumbent `herb-omni-v3` production baseline with zero text regression.

---

## 6. Rust Serving & `config.rs` Contract (`deploy/herb_serve_rs/src/config.rs`)

### 6.1 Canonical `config.json` Schema

```json
{
  "model_type": "herb_150m_ge2_graft",
  "architectures": ["Herb150mGe2GraftForDecisions"],
  "text_pure_bit_invariant": true,
  "has_vision": true,
  "has_audio": true,
  "has_box_head": true,
  "box_head_version": 3,
  "box_head_dim": 256,
  "vision_projector_in_dim": 768,
  "vision_projector_out_dim": 768,
  "audio_projector_in_dim": 1536,
  "audio_projector_out_dim": 768,
  "default_image_tokens": 280,
  "text_config": {
    "vocab_size": 50368,
    "hidden_size": 768,
    "intermediate_size": 1024,
    "num_hidden_layers": 24,
    "num_attention_heads": 6,
    "head_dim": 128
  },
  "vision_config": {
    "hidden_size": 768,
    "intermediate_size": 3072,
    "num_hidden_layers": 16,
    "num_attention_heads": 12,
    "num_key_value_heads": 12,
    "head_dim": 64,
    "pooling_kernel_size": 3,
    "default_output_length": 280,
    "patch_size": 16,
    "position_embedding_size": 10240
  },
  "audio_config": {
    "hidden_size": 1024,
    "num_hidden_layers": 12,
    "num_attention_heads": 8,
    "output_proj_dims": 1536,
    "conv_kernel_size": 5,
    "attention_chunk_size": 12,
    "attention_context_left": 13,
    "attention_context_right": 0,
    "attention_logit_cap": 50.0,
    "use_clipped_linears": true
  },
  "head_config": {
    "kind": "hybrid_sab",
    "hidden_size": 768,
    "num_layers": 24,
    "width": 384,
    "sab_heads": 6,
    "sab_ffn": 768,
    "scalar_mix_stride": 2
  },
  "decision_config": {
    "backbone_id": "ericlewis/herb-150m",
    "release_date": "2026-12-05",
    "cal_a": [0.0, 0.0, 0.0],
    "cal_b": [0.0, 0.0, 0.0]
  },
  "modality_lora": {
    "rank": 32,
    "alpha": 32.0
  },
  "vision_cal_a": [0.0, 0.0, 0.0],
  "vision_cal_b": [0.0, 0.0, 0.0],
  "audio_cal_a": [0.0, 0.0, 0.0],
  "audio_cal_b": [0.0, 0.0, 0.0],
  "omni_cal_a": [0.0, 0.0, 0.0],
  "omni_cal_b": [0.0, 0.0, 0.0]
}
```

### 6.2 Required Safetensors Prefix Inventory & Validation

`validate_graft_tensor_inventory()` in [`deploy/herb_serve_rs/src/config.rs`](../deploy/herb_serve_rs/src/config.rs) fails closed if any of the 7 mandatory subsystem prefix groups is absent from the single-checkpoint `model.safetensors` (or sharded `model.safetensors.index.json`) header map:

1. `ultrabase` or `backbone` (text trunk)
2. `gemma4_vision`
3. `gemma4_audio`
4. `vision_proj`
5. `audio_proj`
6. `box_head`
7. `modality_cal`

`ModelFiles::resolve()` recognizes `"model_type": "herb_150m_ge2_graft"` as `ModelFamily::Herb150mGe2Graft` (`is_multimodal = true`, single unified archive without separate `joint_head.*` files).

### 6.3 Model Catalog Resolution (`herb-omni-graft` & `herb-omni-next`)

`ModelCatalog::from_config_and_env_with_caps()` accepts unified omni aliases `herb-omni-graft`, `herb-omni-graft-latest`, `ericlewis/herb-omni-graft`, `herb-omni-next`, `ericlewis/herb-omni-next`, `herb-omni-v4`, `herb-omni-v3`, `herb-omni`, and `herb-150m` on `/v1/systemone`, while strictly rejecting delisted `herb-380m`.
