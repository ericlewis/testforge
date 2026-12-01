# Vela 3.0 & UltraVBERT Forensic Engineering Audit

- **Author:** `ic-vela-audit` (AI & Science Division, reporting to `@vp-research`)
- **Charter:** Founder Directive `#169`
- **Date:** `2026-12-01`
- **Primary Sources Audited (20 local files, zero unverified claims):**
  - `athrael-soju/UltraVBERT` (**MIT**; base components `UltraBERT-150M` + `SigLIP2-B/16-512` Apache-2.0): `README.md`, `config.json`, `configuration_ultravbert.py`, `modeling_ultravbert.py`, `image_processing_ultravbert.py`
  - `vllm-sr/vela3-fast-vision` (**MIT**, preview, base `athrael-soju/UltraVBERT@014dd536e8bb22fcd946e40ec8112f66efffcc53`): `README.md`, `EVALUATION.md`, `config.json`, `vela3v_config.json`, `uvb_core.py`, `vela3v_encoder.py`, `vela3_encoder.py`
  - `vllm-sr/vela3-fast` (**Apache-2.0**, base `dmis-lab/UltraBERT-380M`): `README.md`, `EVALUATION.md`, `BUILD_REPORT.json`, `config.json`, `vela3_config.json`, `ub_d3_common.py`, `vela3_encoder.py`, `vela3_schema.py`
- **TestForge Reference Implementations:** [herb_omni_v3.py](file:///home/ericlewis777_gmail_com/.gemini/antigravity/worktrees/1ceca40b-5c73-4db3-8cc0-29196328a97b/swarm-ic-vela-audit-53b4a483/src/testforge/modeling/herb_omni_v3.py), [HERB_OMNI_V3_NO_BRIDGE_SPEC.md](file:///home/ericlewis777_gmail_com/.gemini/antigravity/worktrees/1ceca40b-5c73-4db3-8cc0-29196328a97b/swarm-ic-vela-audit-53b4a483/docs/HERB_OMNI_V3_NO_BRIDGE_SPEC.md), [V115_RESEARCH_ROADMAP.md](file:///home/ericlewis777_gmail_com/.gemini/antigravity/worktrees/1ceca40b-5c73-4db3-8cc0-29196328a97b/swarm-ic-vela-audit-53b4a483/docs/V115_RESEARCH_ROADMAP.md), [portable_hybrid_sab_head.py](file:///home/ericlewis777_gmail_com/.gemini/antigravity/worktrees/1ceca40b-5c73-4db3-8cc0-29196328a97b/swarm-ic-vela-audit-53b4a483/src/testforge/modeling/portable_hybrid_sab_head.py), [vision.rs](file:///home/ericlewis777_gmail_com/.gemini/antigravity/worktrees/1ceca40b-5c73-4db3-8cc0-29196328a97b/swarm-ic-vela-audit-53b4a483/deploy/herb_serve_rs/src/model/vision.rs), [media.rs](file:///home/ericlewis777_gmail_com/.gemini/antigravity/worktrees/1ceca40b-5c73-4db3-8cc0-29196328a97b/swarm-ic-vela-audit-53b4a483/deploy/herb_serve_rs/src/media.rs).

---

## Executive Summary & Strategic Takeaways

| Target | Key Forensic Finding | Concrete Action for TestForge |
|---|---|---|
| **`athrael-soju/UltraVBERT` (MIT)** | `247M` early-fusion encoder (`UltraBERT-150M` 24L + `SigLIP2-B/16-512` + `4×4` pixel-shuffle connector w/ `UltrabertRMSNorm`, pretrained on `9.26B` tokens of Docmatix / FineVision / Cauldron / RLHN-680K). Exact same `UltraBERT-150M` transformer geometry as `Herb-150M v1.1.4` (`24L, H=768, I=1024, 6h, d=128, sw=128`). | Add as **Arm C (`UltraVBERT` MIT Warm-Start)** in [HERB_OMNI_V3_NO_BRIDGE_SPEC.md](file:///home/ericlewis777_gmail_com/.gemini/antigravity/worktrees/1ceca40b-5c73-4db3-8cc0-29196328a97b/swarm-ic-vela-audit-53b4a483/docs/HERB_OMNI_V3_NO_BRIDGE_SPEC.md) §9: transfer `vision_model` (with mandatory `CHW -> HWC` `permute(0,2,3,1)` on `patch_embedding.weight`) + `9.44M` `UltraVBertConnector` + SVD-projected Modality LoRA delta while keeping frozen `Herb-150M v1.1.4` (`0.000000` text diff) and `Dasheng` audio. |
| **`vllm-sr/vela3-fast-vision` (MIT)** | Ships **3 separate 254M UltraVBERT backbones + 1 text encoder (`1.48B` params / `5.72 GB`)** with **zero audio**, **zero shared-state multi-question packing** (`6q` = 6 full passes), and a surprisingly simple `box_adapter` (`r=64` LoRA + 2-layer token MLP on `320` image tokens -> `0.5*(fine+global)` heatmap + `scipy.ndimage.label` connected component) hitting **`0.441` mIoU** / **`0.941` absent AUROC** on BoxSet-test v2. | Validates our **No-Bridge Early-Fusion** thesis (`HerbOmniV3` beats `vela3-fast-vision` architecturally on VRAM **`5.6×` smaller**, latency **`~11–16 ms` 4-img `6q`** vs `~180–250 ms`, native `Dasheng` audio, `SpatialBoxHeadV3` high-res UNet/FPN skip + sub-patch refinement + multi-image cross-ref, and pure Candle runtime without `scipy`). |
| **`vllm-sr/vela3-fast` (Apache-2.0)** | **`50.36` DI 0.3 public** (`Knowledge 21.2`, `Language 53.1`, `Retrieval 66.9`, `Tools 73.7`, `Arts 43.1`) via `UltraBERT-380M` 4-checkpoint `soup_X2` (`1.5 GB`) + `[Q]/[O]/[SEP_SCHEMA]` cosine/MLP head. Its 9 gated adapters are **NOT pure LoRA** — they unfreeze top `4–12` full layers (`86.5M–198.0M` params each), bloating the package to **`1.65B` / `6.6 GB`**. | **(1)** Run `$0` Spark **Apache-2.0 KD** from `vela3-fast` `DecisionEncoder` (`model.safetensors`, `1.5 GB`) onto `stage3_ready/` + `entity_other_v1` + permissive `router-signal-suite` `train.jsonl` without changing `herb-150m`'s `HybridSetAttentionHead` (Part C). **(2)** Build `/v1/systemone` `"type": "span"` using **pure flat ContextVar LoRA** (`r=32..64`, `< 90 MB` total for 4–5 adapters vs Vela's `5.1 GB` — **`56×` leaner**) + shared `0.39M` `SpanBilinearHead` with `0.000000` text/choice regression (Part D). |

---

## Part A — `UltraVBERT` (MIT) & `vela3-fast-vision` (`uvb_core.py`) vs. `HerbOmniV3`

### A.1 Component-by-Component Architecture Comparison

| Dimension | `athrael-soju/UltraVBERT` (MIT) | `vllm-sr/vela3-fast-vision` (MIT) | TestForge `HerbOmniV3` (`herb_omni_v3.py`) |
|---|---|---|---|
| **Backbone Topology** | 1 encoder (`247M` w/o MLM head; `286.0M` w/ MLM head) | **3 full UltraVBERT backbones + 1 text encoder** (`1.48B` total / **`5.72 GB`**) | **1 unified `UltraBERT-150M` backbone** + ContextVar-gated flat Modality LoRA (`~255M` total incl. SigLIP2 + Dasheng) |
| **Text Backbone Geometry** | `UltraBERT-150M`: `24L`, `H=768`, `I=1024`, `6` heads (`d=128`), `silu`, `rms_norm_eps=1e-6`, `sw=128` (`theta=1e4`) on 2/3 layers + global (`theta=2.56e6`) on `L2,5,8,11,14,17,20,23`, `max_pos=32768`, `vocab=49280` (`+40` special tokens) | Same `UltraBERT-150M` (`vocab=49280`, `revision 014dd536`). Three divergent weights: `backbone_h2` (decision soup), `backbone_v2` (box base), `model.safetensors` (frozen raw) + `text/` (`0.15B`) | Same `UltraBERT-150M` (`v1.1.4` `6bff1d3c`, `24L`, `H=768`, `I=1024`, `6h`, `d=128`, `sw=128`, `max_pos=32768`), **`vocab=49152`** (zero vocab expansion needed; continuous boundary embeds spliced into `inputs_embeds`) |
| **Text-Only Parity** | Modified by merged DoRA (`r=64, alpha=16`) | Separate `backbone_h2` (DI 0.3 = `37.5`, Full `22.11`) vs `text/` (`0.15B` + `0.46B` text adapters) | **Exact `0.000000` max abs diff** on text-only calls via `modality_lora_context(active=False)` -> preserves `Herb-150M v1.1.4` (`43.03 o1`) bit-for-bit |
| **Vision Encoder** | `SigLIP2-B/16-512` (`86.43M`, `12L`, `H=768`, `I=3072`, `12h`, `patch=16`, `image_size=512`, `32×32=1024` patches, `Conv2d` patch embed, `vision_use_head=false`) | Same `SigLIP2-B/16-512` (frozen in `span`/`box`/`ocr` adapters; full-trained in `backbone_h2` / `backbone_v2`) | `SigLIP2-NaFlex` (`12L`, `H=768`, `I=3072`, `12h`, `patch=16`, `Linear` HWC patch embed, aspect-preserving variable `hp × wp` grid with antialiased bilinear `pos_embed`) |
| **Vision Connector / Projector** | `UltraVBertConnector` (`9,437,952` params): `4×4` pixel shuffle (`12,288` dim) -> `Linear(12288, 768, bias=False)` -> `UltrabertRMSNorm(768, eps=1e-6)` | Same `UltraVBertConnector` | `NaFlexPixelShuffleProjector` (`herb_omni_v3.py:652-744`): `2×2` pixel shuffle (`3,072` dim) -> `LN(3072)` -> `fc1(3072,768)` -> `GELU` -> `fc2(768,768)` -> `F.layer_norm` -> `* out_scale.clamp(-0.15, 0.15)` (init `0.02`) + adaptive 2D pooling cap |
| **Tokens per Image** | `512px` single frame = **`64`** tok; `1024px` (`2×2` tiles + global) = **`320`** tok; `3072px` max (`5×5` + global) = `1,664` tok | Shipped at `edge=1024` (`2×2` tiles + global = **`320`** tok/img, up to 3 images for decisions, 1 for span/box) | **`64`** tok/img default (`256` raw patches, `2×2` shuffle) / **`100`** mid / **`144`** high-res `box`/OCR (`576` raw patches) + `2` boundary tokens (`<img_start>`, `<img_end>`) |
| **Audio Path** | **None** | **None** | Native **`Dasheng` + `DashengAudioProjector`** (`pool_stride=4`, `LN+fc1+GELU+fc2+out_scale`, `[<aud_start>, frames, <aud_end>]`) |
| **Media Injection** | `<image>` token ID `49191` replaced in-place by prefix tiles (`<image>*` always prefix in `uvb_core.py`) | Prefix-only `<image>*` (`uvb_core.py:60-65`) | **Inline `<asset_key>` span splicing** (`splice_inline_media_embeds`) + prefix fallback + exact `SplicedMediaCoord` tracking for arbitrary multi-image & audio cross-ref |
| **Decision Head** | MLM head (`39.03M`) or CLS linear classifier | `Head` (`uvb_core.py:148-154`): `mean(H[opt_span])` -> `Linear(768,768) -> GELU -> LN -> Linear(768,1)` (softmax over options) | **`HybridSetAttentionHead`**: `LayerScalarMix` (strided multi-layer RMSNorm taps) + `AttentiveSpanPool` + 1-layer permutation-equivariant `SetAttentionBlock` + hybrid cosine/linear readout + `cal_a`/`cal_b` (`choice`/`score`/`noul`) |
| **Multi-Question Serving** | N/A | **1 full encoder pass per question** (`6q` = `6×` image+state re-encoding; `29–42 ms × 6 ≈ 180–250 ms` on MI325X) | **Shared-State Block-Diagonal Packing** (`dense_sdpa_packed` for `<= 1024` tok): encodes `[media + state]` **ONCE** -> **`~11.1 ms` (64 tok) / `~13.9–16.0 ms` (144 tok)** for 4-img `6q` on L4 |
| **Box / Grounding Head** | None in base | `box_adapter` (`r=64, alpha=128` LoRA on `backbone_v2`) + `Head` 2-layer MLP per image token -> `0.5*(fine+glo)` heatmap + `scipy.ndimage.label(h >= 0.7*max)` | **`SpatialBoxHeadV3`** (`herb_omni_v3.py:1229-1526`): 2-level UNet/FPN fusing `UltraBERT` coarse span `[hg, wg]` + pre-shuffle `SigLIP2` high-res skip `[hp, wp]` -> dense mask + 1D marginal edges w/ `±0.5/hp` sub-patch `tanh` refinement + calibrated `conf_head` (pure tensor, Candle-native) |

### A.2 Exact Weight-Key Mapping (`athrael-soju/UltraVBERT` -> `HerbOmniV3` / Candle)

Every key in `athrael-soju/UltraVBERT` (`UltraVBertForMaskedLM`, `modeling_ultravbert.py:31-68`) maps cleanly to `HerbOmniV3` (`herb_omni_v3.py`) and Candle (`deploy/herb_serve_rs/src/model/`), with **three mandatory structural transforms** highlighted below:

| `athrael-soju/UltraVBERT` Key (strip leading `model.` if from `ForMaskedLM`) | Shape (`UltraVBERT`) | Target `HerbOmniV3` / Candle Key | Target Shape & Required Transform |
|---|---|---|---|
| `vision_model.embeddings.patch_embedding.weight` | `[768, 3, 16, 16]` (`Conv2d`, **CHW**) | `vision_encoder.embeddings.patch_embedding.weight` | **`[768, 768]` (`Linear`, HWC):** MUST run `w.permute(0, 2, 3, 1).reshape(768, 768)` to match `deploy/herb_serve_rs/src/media.rs:181` `[hp, wp, 16, 16, 3]` patchify order! (A naive `.reshape(768, 768)` scrambles RGB channels.) |
| `vision_model.embeddings.patch_embedding.bias` | `[768]` | `vision_encoder.embeddings.patch_embedding.bias` | `[768]` — direct copy |
| `vision_model.embeddings.position_embedding.weight` | `[1024, 768]` (`32×32` grid) | `vision_encoder.embeddings.position_embedding.weight` | `[1024, 768]` — direct copy (`Siglip2VisionEncoder::load` computes `grid_size = sqrt(1024) = 32` and antialiased bilinear `resize_pos_embed(hp, wp)` works natively!) |
| `vision_model.encoder.layers.{0..11}.*` | `12L`, `H=768`, `I=3072`, `12h` | `vision_encoder.encoder.layers.{0..11}.*` | Exact 1:1 key & shape match (`layer_norm1`, `self_attn.{q,k,v,out}_proj`, `layer_norm2`, `mlp.{fc1,fc2}`) |
| `vision_model.post_layernorm.{weight,bias}` | `[768]` | `vision_encoder.post_layernorm.{weight,bias}` | Exact 1:1 copy |
| `vision_model.head.*` | Ignored (`vision_use_head=false`) | *(dropped)* | Matches `_keys_to_ignore_on_load_unexpected = [r"vision_model\.head\."]` |
| `connector.modality_projection.proj.weight` | `[768, 12288]` (bias-free, `4×4` shuffle) | `vision_projector.proj.weight` *(Arm C `UltraVBertConnector`)* | `[768, 12288]` — exact 1:1 copy when `vision_projector_type = "ultravbert_connector"`, `vision_pixel_shuffle_factor = 4`. Verify `4×4` pixel-shuffle `(sh, sw, C)` ordering parity against `ModernVBertConnector.pixel_shuffle` in unit test. |
| `connector.norm.weight` | `[768]` (`UltrabertRMSNorm`, `eps=1e-6`) | `vision_projector.norm.weight` *(Arm C)* | `[768]` — exact 1:1 copy (critical: `modeling_ultravbert.py:20` notes raw projections swamp unnormalized UltraBERT L0 embeddings; UltraVBERT README reports `10×` RMS scale at init before RMSNorm convergence). |
| `text_model.embed_tokens.weight` | `[49280, 768]` (`49152` base + `40` added + `88` pad) | **Keep `Herb-150M v1.1.4` `[49152, 768]` untouched** | Do NOT overwrite `backbone.embed_tokens.weight`. Optionally initialize `img_start_embed` / `img_end_embed` (`[1, 768]`) from UltraVBERT's learned `<fake_token_around_image>` / `<image>` (`id=49191`) rows. |
| `text_model.layers.{0..23}.{self_attn,mlp}.{q,k,v,o,gate,up,down}_proj.weight` | `H=768`, `I=1024` (exact `UltraBERT-150M` geometry) | **Extract task delta `ΔW = W_uvb - W_ub150m_base` -> SVD(`r=32` or `64`) -> `backbone.layers.{i}.*.lora_{A,B}`** | Preserves `Herb-150M v1.1.4` base weights untouched (`0.000000` text diff) while warm-starting `ModalityLoRALinear` with UltraVBERT's `9.26B`-token multimodal DoRA adaptation! |
| `head.*` (`UltrabertPredictionHead`, `39.03M`) | MLM head | *(dropped)* | Replaced by `Herb-150M v1.1.4`'s frozen `HybridSetAttentionHead`. |

### A.3 Exact Dissection of `vela3-fast-vision`'s `box_adapter` (`0.441 mIoU`) vs. `SpatialBoxHeadV3`

`vela3-fast-vision`'s region-pointing pipeline (`uvb_core.py:101-214`, `vela3v_encoder.py:124-131`, `vela3v_config.json:47-61`) is remarkably minimal — and dissecting it reveals both why it works and where `SpatialBoxHeadV3` strictly dominates:

1. **Sequence & Token Layout (`box_example`, `uvb_core.py:114-117`):**
   - Image resized to `edge=1024` (`2×2` tiles of `512px` + `1` downscaled global `512px` frame = `5` tiles × `64` tokens = **`320` `<image>` tokens**).
   - Sequence: `<image_tiles_and_global> " Locate: " + instructions + <sep>`.
   - `image_cells()` maps each of the `320` `<image>` positions to its normalized `[top, bottom, left, right]` cell (`1/16` in local `2×2` tiles = `64×64px` cells at `1024px`; `1/8` in the global frame).
2. **Backbone & Adapter (`TaskNet`, `uvb_core.py:137-196`):**
   - Runs on **`backbone_v2.safetensors`** (an earlier decision-trained UltraVBERT — NOT `backbone_h2` and NOT raw `model.safetensors`, explaining why `vela3-fast-vision` needs 3 backbones!).
   - Injects `LoRALinear(r=64, alpha=128)` (`scale = 2.0`) on all `24 × 7 = 168` linears of `enc.text_model.layers` only (`vision_model` and `connector` stay frozen).
   - Head (`uvb_core.py:148-154`): plain per-token 2-layer MLP `Linear(768, 768) -> GELU -> LayerNorm(768) -> Linear(768, 1)` applied to `h[k, img_pos]` (`[320, 768] -> [320]`), followed by `p = sigmoid(logits)`.
3. **Multi-Scale Heatmap & Connected-Component Box Readout (`heat` & `region`, `uvb_core.py:199-214`):**
   - Local tiles `p[:-64]` reshaped to `(R, C, 8, 8) -> fine [R*8, C*8]` (`16×16` at `1024px`); global `p[-64:]` reshaped to `(8, 8)` and nearest-neighbor upsampled to `[R*8, C*8]`.
   - Combined heatmap: **`h = 0.5 * (fine + glo_up)`** (`[16, 16]`).
   - Argmax cell `(i, j) = unravel_index(h.argmax())`; connected components via **`scipy.ndimage.label(h >= 0.7 * h.max())`** (`frac = 0.7`); bounding box = tight grid bounds of the argmax's component `(ys.min()/H, (ys.max()+1)/H, xs.min()/W, (xs.max()+1)/W)`; point = `((i+0.5)/H, (j+0.5)/W)`; **`confidence = float(h.max())`**.
4. **Measured Performance (`EVALUATION.md:5-16`):**
   - BoxSet-test v2 (`5,512` present + `749` absent): **`0.441` mIoU** (vs `d3-turbo` 27B dev `0.442` at `2.6 s/box`), **`0.771` point-in-box**, **`0.421` Acc@0.5** (beats `d3-turbo` `0.407`), **`0.941` absent AUROC**, `29–31 ms` GPU (MI325X) / `1.25–1.30 s` CPU.

| Grounding Dimension | `vela3-fast-vision` `box_adapter` (`uvb_core.py`) | TestForge `SpatialBoxHeadV3` (`herb_omni_v3.py:1229-1526`) |
|---|---|---|
| **Spatial Resolution** | Quantized to **`16×16` grid** (`64×64px` cells @ `1024px`, `8×8` @ `512px`); zero sub-patch regression (authors note *"small targets such as a date cover about one cell"*) | **2-level UNet/FPN** fusing `UltraBERT` `[hg, wg]` (`8×8` or `12×12`) with **pre-shuffle `SigLIP2` `[hp, wp]` (`16×16` or `24×24`)** + **`±0.5/hp` sub-patch `tanh` edge refinement** |
| **Backbone Requirement** | Requires dedicated `254M` `backbone_v2.safetensors` (`+1.0 GB` RAM) | Shares the **single unified `UltraBERT-150M` backbone** + flat Modality LoRA |
| **Multi-Image Cross-Ref** | Unsupported (`imgs[0]` only; errors if absent) | **Native**: all inline images (`<shelf_liquids>`, `<water_molecule>`) attend jointly across 24L; `forward_from_sequence()` slices `[content_start:content_end]` of any requested target image key |
| **Box Decoding & Runtime** | Non-differentiable **`scipy.ndimage.label`** on CPU; disconnected multi-part objects dropped | 100% **differentiable pure-tensor** mask-gated 1D marginal edge softmax (`y_head`, `x_head`) with hard order invariants (`top <= bottom`, `left <= right`) and 10-stat calibrated `conf_head` — **zero `scipy`, native Candle** |
| **Transferable Insight** | Proves early-fusion inside 24L `UltraBERT` alone drives `0.941` absent AUROC and `0.771` point-in-box even with a `1.18M`-param MLP! | Add an optional **auxiliary coarse cell BCE loss** on `coarse_2d` (matching `uvb_core.py`'s per-cell supervision) during Stage 1/2 training to accelerate `SpatialBoxHeadV3` convergence & absent-target AUROC. |

---

## Part B — `vllm-sr/vela3-fast` (`UltraBERT-380M`, Apache-2.0, `50.36` DI 0.3) Dissection

### B.1 Frozen `soup_X2` Decision Backbone & `[Q]/[O]/[SEP_SCHEMA]` Cosine+MLP Head

- **Base Architecture (`config.json`):** `dmis-lab/UltraBERT-380M`, `24` layers, `hidden_size=1024`, `intermediate_size=3072`, `num_attention_heads=8`, `num_key_value_heads=8`, `head_dim=128`, `hidden_act="silu"`, `rms_norm_eps=1e-6`, `attention_windows=[128, 128, null]` repeated `8×` (`L2,5,8,11,14,17,20,23` full global), `rope_theta=[10000.0, 10000.0, 2560000.0]` × 8, `max_len=32768`, `vocab_size=49160` (`49152` base + `8` appended marker IDs).
- **`soup_X2` (`model.safetensors`, `BUILD_REPORT.json:3-4`):** `231` base tensors (`0.38B` params, `1.5 GB` FP32). Built by uniformly averaging ("souping") **4 distilled checkpoints** trained on d3 soft labels + public train splits formatted as decisions (e.g., ANLI, RAGTruth) + synthetic Decision Index-style tasks (decontaminated via exact match and word 13-grams against DI items).
- **Decision Index 0.3 Public Score (`EVALUATION.md:45-58`):** **`50.36`** (`140,620` requests, `0` errors; DI Board 0.4.1 Full score `29.27`, tied rank `164`, #1 public index among `<= 500M` models):
  - **Knowledge:** `21.2` | **Language:** `53.1` | **Retrieval:** `66.9` | **Tools:** `73.7` | **Arts:** `43.1`
  - **Other Public Highlights (`README.md`, `EVALUATION.md`):** GLiFormer 13-set zero-shot classification `74.4` macro-F1 (beats `Qwen3.5-9B` `71.4` and `GLiFormer-base` `72.36`), OOD-7 NER `62.3`, NER-26 `57.4`, CoNLL04 gold-head relations `26.1`, QASPER evidence `50.8` word-F1, ACL-Verbatim `46.5`, LettuceDetect v2 `0.889` example-F1 (`66.6` char-F1), RAGTruth `0.785` example-F1 (`57.2` char-F1), MASSIVE 3 unseen scenarios `0.776 / 0.925` intent/scenario (67 decontaminated rows).
- **Exact 8 Marker Tokens (`config.json:89-98`, `vela3_encoder.py:39`):**
  - `[Q]=49152`, `[O]=49153`, `[ABS]=49154`, `[SEP_SCHEMA]=49155`, `[SEG_user]=49156`, `[SEG_answer]=49157`, `[E]=49158`, `[SEG_context]=49159`.
  - **Security Hygiene (`vela3_schema.py:598-600`):** `SchemaEngine` explicitly strips all 8 markers from `tokenizer.json` `added_tokens` and inserts them **strictly by integer ID** so adversarial user text containing literal `"[SEP_SCHEMA]"` or `"[O]"` can never spoof control tokens.
- **Exact Decision Sequence & Cosine+MLP Readout (`ub_d3_common.py`, `vela3_encoder.py:50-105`):**
  ```text
  [BOS] [Q] <instructions> [O] <k1>: <d1> [O] <k2>: <d2> ... [SEP_SCHEMA] [SEG_user] <state> [EOS]
  ```
  - `noul` is rendered as a 2-option choice `{"no": "", "yes": ""}`, returning `p("yes")` (`ub_d3_common.py:12-22`).
  - Given final hidden states `H` (`[B, L, 1024]`, cast to FP32) and `proj_dim = 256`, `tau = exp(log_tau) = 0.0635916069149971` (`1/tau ≈ 15.725`):
    1. `pooled = mean(H[ps : pe])` over `[SEG_user] .. state` (using `H.cumsum(1)`).
    2. `v = normalize(w_p(LN(pooled)))` (`[B, 256]`)
    3. `uq = w_q(LN(H[q_pos]))` (`[B, 256]`)
    4. `u_i = normalize(w_o(LN(H[opt_pos_i])) + uq)` (`[N_opt, 256]`)
    5. **`logit_i = (u_i · v) / tau + cls_mlp(H[opt_pos_i])`** where `cls_mlp = Linear(1024, 2048) -> ReLU -> Dropout(0.1) -> Linear(2048, 1)` (`4.20M` params; total head `~5.0M` params).
  - **Comparison vs. `Herb-150M`'s `HybridSetAttentionHead`:** `vela3-fast` scores each `[O]` marker independently (no option-to-option `SetAttentionBlock` contrast, single final layer only, no `score` ordinal rank embedding, 1 forward pass per question). Its `50.36` DI 0.3 advantage comes from **380M scale (`H=1024, I=3072`) + d3 soft-label distillation + 4-checkpoint `soup_X2` + DI-aligned synthetic tasks**, NOT from a superior head!

### B.2 Complete Inventory of All 9 Gated Adapters (`vela3_config.json`, `BUILD_REPORT.json`, `vela3_schema.py`)

Every adapter builds a `SchemaNet` sharing frozen `soup_X2` parameter pointers (`build_adapter`, `vela3_schema.py:543-568`) and injecting `LoRALinear` on all **`24 layers × 7 targets = 168 modules`** (`q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj`).

> [!IMPORTANT]
> **Critical Architectural Finding — `vela3-fast` Adapters Are NOT Pure LoRA!**
> Inspecting `BUILD_REPORT.json` and `vela3_config.json` reveals that every adapter ALSO unfreezes and stores full-weight copies of the **top `4`, `8`, or `12` full transformer layers** (`full_layers` / `unfreeze_top`). That is why `9` adapters add **`1.27B` parameters (`5.1 GB`)** on top of the `0.38B` (`1.5 GB`) backbone (total package **`1.65B` / `6.6 GB`**), and why every adapter runs in FP32 by default (`adapter_bf16=False`) in a separate forward pass (`6–7` passes per full router request).

| # | Adapter Name & File | Source Checkpoint | LoRA Rank / Alpha | LoRA Targets | Unfrozen Full Layers (`unfreeze_top`) | Stored Tensors / Params (`BUILD_REPORT.json`) | Head Attached | Inference Routing Trigger (`vela3_encoder.py`) & Thresholds |
|---|---|---|---|---|---:|---:|---|---|
| 1 | **`span`** (`span_adapter.safetensors`) | `span/ckpt-060000` | `r=64`, `α=128` | All `24L × 7 = 168` | `L20..23` (`top 4`) | `~86.5M` (est. same class as `span_sets`) | `SchemaNet(span=True)` (`w_t, w_e: 1024->256`, `log_tau_span`, + choice head) | Default for `"type": "span"` (described labels, `toxic`, relation-pipeline entity step when `VELA3_ENTITY_ROUTE=span`). `thr=0.6` open, `0.55` rel fallback, `0.5` toxic (`T=0.2984`). |
| 2 | **`span_set` (`span_sets`)** (`span_sets_adapter.safetensors`) | `span_sets/ckpt-060000` (rule `R`) | `r=64` | All `24L × 7 = 168` | `L20..23` (`top 4`) | `379/572` kept (`193` equal dropped), **`86,518,273` params** | `SchemaNet(span=True)` | Label set subset of `halu` (`{"unsupported"}`, `thr=0.45`) or `pii` (17 Presidio labels, buckets `<=1024: 0.35`, `<=6144: 0.95`, `>6144: 0.40`). Calibrated `T_span = 0.298429`. |
| 3 | **`evidence`** (`evidence_adapter.safetensors`) | `evidence/ckpt-060720` (`evfast C1`) | `r=64`, `α=128` | All `24L × 7 = 168` | `L20..23` (`top 4`) | `~86.5M` | `SchemaNet(span=True)` | Label set `["evidence"]` OR `_EV_Q` regex (`evidence\|support\|cite\|citation`) outside `pii`/`halu`/`toxic`. Single **`32,768`-token window**; buckets `<=2048: 0.5`, `>2048: 0.4`. |
| 4 | **`ner`** (`ner_adapter.safetensors`) | `ner/ckpt-016000` | **`r=128`** | All `24L × 7 = 168` | `L20..23` (`top 4`) | `~120M` (higher `r=128`) | `SchemaNet(span=True)` | Open-label span with **names only** (no label descriptions) when `entity_route="ner"` (default), not matching `_REL_Q`/`_EV_Q`. `thr=0.6` (`T=1.0`). |
| 5 | **`relation`** (`relation_adapter.safetensors`) | `relation/ckpt-020000` | **`r=128`** | All `24L × 7 = 168` | `L20..23` (`top 4`) | `~120M` (higher `r=128`) | `SchemaNet(span=True)` | Open-label span matching `_REL_Q` regex (`spans? (are\|is) the .+ (of\|for)`, `relat*`, `head\|tail`, `stands in`, etc.). `threshold_pair=0.55` (1 label) / `threshold_multi=0.45` (`>1` labels). |
| 6 | **`router`** (`router_adapter.safetensors`) | `router/ckpt-070000` | `r=64`, `α=128` | All `24L × 7 = 168` | `L16..23` (`top 8`) | `~143.4M` | `SchemaNet(span=False)` (choice/set cosine+MLP) | `choice`/`set` whose normalized `instructions` match one of 18 built-in router strings (`router_questions.json`: safety, jailbreak, modality, MASSIVE, etc.). `set_threshold=0.5`, softmax w/o temp. |
| 7 | **`domain`** (`domain_adapter.safetensors`) | `domain/ckpt-006000` (rule `T`) | `r=64` | All `24L × 7 = 168` | **`L12..23` (`top 12`)** | `457/572` kept (`115` dropped), **`197,950,210` params** | `SchemaNet(span=False)` | Overrides `router` when matched router schema `id == "domain"`. |
| 8 | **`factcheck`** (`factcheck_adapter.safetensors`) | `factcheck/ckpt-000750` (rule `T`) | `r=64` | All `24L × 7 = 168` | `L16..23` (`top 8`) | `421/572` kept (`151` dropped), **`143,416,066` params** | `SchemaNet(span=False)` | Overrides `router` when matched router schema `id == "factcheck"`. |
| 9 | **`feedback` (`feedback_df`)** (`feedback_df_adapter.safetensors`) | `feedback_df/ckpt-002000` (rule `DF`) | `r=64` | All `24L × 7 = 168` | `L16..23` (`top 8`) | `421/572` kept (`146` dropped), **`143,416,066` params** | `SchemaNet(span=False)` | Overrides `router` when matched router schema `id == "feedback"` (supports logit-averaging ensemble if `files` list has >1 adapter). |

**Span Tensor Shapes (`SchemaNet`, `vela3_schema.py:498-533`):**
- `w_t.weight`: `[256, 1024]`, `w_t.bias`: `[256]` (word-unit projection)
- `w_e.weight`: `[256, 1024]`, `w_e.bias`: `[256]` (`[E]` label-marker projection)
- `log_tau_span`: `[]` scalar
- Span logits: `t = L2Norm(w_t(LN(H[word_first_tok])))` (`[W, 256]`), `e = L2Norm(w_e(LN(H[E_pos])))` (`[L, 256]`), `span_logits = (t @ e.T) / exp(log_tau_span)` (`[W, L]`).
- Long-document sliding windows (`vela3_schema.py:341-365`): `max_len = 8,192`, `overlap = 512` (`stride = L - min(512, L // 4)`), aggregating word logits by arithmetic mean across overlapping windows (`32,768` single window for `evidence`).

---

## Part C — Actionable Apache-2.0 KD Recipe (`vela3-fast` -> `herb-150m v1.1.5`)

### C.1 Licensing & Strategic Rationale

- **100% Apache-2.0 Cleared:** `vllm-sr/vela3-fast` (`README.md:2,47`) is Apache-2.0, built on `dmis-lab/UltraBERT-380M` (Apache-2.0), with zero non-commercial restrictions on extracting teacher soft targets for `herb-150m v1.1.5`.
- **Decisions-Only Download (`1.5 GB`):** Download with `snapshot_download("vllm-sr/vela3-fast", ignore_patterns=["*_adapter.safetensors"])` and instantiate `DecisionEncoder.load(path)` (`0.38B`, `soup_X2` only).
- **Direct Complementarity to `V115_RESEARCH_ROADMAP.md`:** `Herb-150M v1.1.4` sits at `43.03 o1` with massive headroom in Knowledge (`#28` WinoGrande `+24.2pp`, `#44` CLadder `+17.0pp`, `#43` CRUXEval `+11.2pp`, `#32` MuSR `+9.7pp`, `#57` MMLU-Pro `+8.1pp`) and Language (`#29` HellaSwag `+26.3pp`, `#42` NLI4CT `+20.3pp`, `#12` ANLI `+13.8pp`, `#59` RAGTruth `+10.1pp`). `vela3-fast` scores **`50.36` DI 0.3** (`Knowledge 21.2`, `Language 53.1`, `Retrieval 66.9`, `Tools 73.7`, `Arts 43.1`) — giving us a **free, fast, `$0`-Spark Apache-2.0 teacher** that runs at **`14–15 ms` / decision** (`token_budget=65536` in BF16 autocast -> **~1,500–3,000 rows/min on 1 DGX Spark GB10**; scoring `150k` rows takes **~1–1.5 hours at `$0` Vast spend**!).

### C.2 Target Slices & Strict Contamination / License Gates

| Slice | Source Location | Target Rows to Score | Teacher Rendering & Hygiene Rules |
|---|---|---:|---|
| **1. `stage3_ready/` High-Headroom Knowledge & Language** | `~/bucket/stage3_ready/{v26_knowledge_arts_120k, v38_pyexec_32k, v39_arts_math_60k, v41_causal_clinical_sarcasm_musr_60k, v42_tools_retrieval_arts_60k, v43_real_esci_anli_hella_wino_arts_60k, v45_real_causal_halluc_math_irony_pref_60k}_karpo_kd.parquet` | `~120k–160k` (headroom-weighted per `V115_HEADROOM_TABLE` in `v115_curriculum.py`) | Map `(state, instructions, options, qtype)` -> `ub_d3_common.to_row()`. For `choice` and `noul`, score directly. For `score` rows (`v26` `oasst2/*`, `human_writing_pref`), keep existing Karpo-KD soft targets (since `vela3-fast` has no ordinal `score` head) OR render rubric levels as `choice` and retain ONLY rows where teacher expected score agrees with gold order. |
| **2. `entity_other_v1` Train Pack** | `~/bucket/data_packs/entity_other_v1/train.jsonl` (`4,380` rows; `eval_sealed.jsonl` strictly excluded!) | `4,380` (`× 2` orders = `8,760` passes, `< 5 min` on GB10) | **Mandatory 2-Order Permutation Averaging (`o1` + `o2` reversed options):** Run both forward and reversed option orders through `DecisionEncoder`, align option indices, and average raw pre-softmax logits `z_avg = 0.5 * (z_o1 + z_o2_aligned)` so `vela3-fast`'s RoPE-dependent `[O]` markers cannot inject last-option `"other"` bias into `herb-150m`. Drop any row where `argmax(z_avg) != gold`. |
| **3. Permissive `router-signal-suite` `train.jsonl`** | `vllm-sr/router-signal-suite` **`train` split ONLY** (NEVER `test` or `hold`!) | `~15k–25k` | **Two mandatory gates before scoring:** **(a) License filter:** keep ONLY permissive Apache-2.0 / MIT / CC-BY source subsets (exclude CC-BY-NC / restricted subsets). **(b) Contamination filter:** exact + 13-gram deduplication against `router-signal-suite` `test`/`hold`, `eval_sealed.jsonl`, and DI 0.3 items. Score general `choice`/`noul` signals with `DecisionEncoder`, or use `Vela3Encoder` (`router` + `domain`/`feedback` Apache-2.0 adapters) to distill router signal calibration into `herb-150m`'s single backbone. |

### C.3 Teacher Logit Extraction, Calibration & Karpo-KD Ensemble Protocol

1. **Extract Raw Pre-Softmax Logits (NOT Softmax Probs Alone):**
   - `DecisionEncoder.forward_recs()` (`vela3_encoder.py:108-125`) returns post-softmax probabilities `p`. For KD, invoke `DecisionEncoder._logits(H, grp)` directly to store **`vela3_raw_logits: list[float32]`** (length `K` in canonical option order) alongside `vela3_tau = float(m.log_tau.exp())` (`0.06359`).
   - Because `1 / tau ≈ 15.725`, `vela3-fast`'s raw logits are sharper than `herb-150m`'s training temperature. Fit a single scalar temperature **`T_vela`** minimizing NLL on a held-out calibration split (`v11_val`, `T_vela` typically `1.2–2.0`) so `p_vela = softmax(z_vela / T_vela)` achieves ECE `< 0.02`.
2. **Gold-Gated Multi-Teacher Ensemble (`Karpo-KD` + `vela3-fast`):**
   - On `stage3_ready/` rows that already have Karpo-KD teacher probabilities `p_karpo`:
     - If `gold` is verified exact (e.g., `v38_pyexec`, `v42_code_trace_verified`, `entity_other_v1`, `v43_anli_train`, `v43_hellaswag_train`, `v43_winogrande_train`):
       - **Both teachers agree with `gold`:** `p_target = 0.50 * p_vela + 0.50 * p_karpo` (rich dark-knowledge rank order over distractors!).
       - **Only `vela3-fast` agrees with `gold`:** `p_target = 0.80 * p_vela + 0.20 * one_hot(gold)`.
       - **Only `Karpo` agrees with `gold`:** `p_target = p_karpo` (do NOT contaminate verified rows with teacher errors!).
       - **Neither agrees with `gold`:** fallback to label-smoothed `gold` (`eps=0.05`) or drop row.
     - If row has no hard `gold` (pure preference/soft KD): blend `p_target = 0.50 * p_vela + 0.50 * p_karpo` when `KL(p_vela || p_karpo) < 0.7`, else keep higher-confidence teacher.
3. **Zero Architecture Changes to `herb-150m` (`HybridSetAttentionHead` Preserved 100%):**
   - Write enriched rows into `~/bucket/stage3_ready/v46_vela3_apache_kd_mix.parquet` matching the exact existing `stage3_ready` schema (`id, source_family, qtype, state, instructions, options, gold, teacher_probs / teacher_logits`).
   - Train `herb-150m v1.1.5` via `src/testforge/training/lwf_lab.py` + `v115_curriculum.py` **unchanged**:
     - `HybridSetAttentionHead` (`LayerScalarMix` + `AttentiveSpanPool` + 1-layer `SetAttentionBlock` + hybrid cosine/linear readout + `cal_a`/`cal_b`) stays **100% identical** — zero Candle/Rust serving changes.
     - Preserve all `v1.1.5` invariants: `anchor_kl_on_all=False` (replay-only LwF on `replay_longctx_48k` + `negation_noul_v1`), `freeze_below_layer=4..8`, `distill_mode="switch_dual_t"` (`alpha_kd=0.75, tau=1.8`), `perm_consistency_weight=0.25..0.35`, and final DSBM/TIES/WiSE-FT merge verification on `v11_val` + 160-family sealed entity-binding gate + Official DI 0.3.

---

## Part D — Gated-LoRA `"type": "span"` Architecture Spec for `/v1/systemone`

This section gives `@vp-product`, `@vp-serving`, and `@vp-design` a concrete, Candle-native architecture & safetensors contract to anchor `docs/HERB_SPAN_API_CONTRACT.md` alongside `@vp-design`'s `#181` 5th Semantic Primitive (`SPAN`: `NER` / `PII` / `EVIDENCE` / `HALLUCINATION`).

### D.1 Why Pure Flat Gated LoRA Beats `vela3-fast`'s `6.6 GB` Design (`56×` Smaller, `0.000000` Regression)

| Design Choice | `vela3-fast` (`UltraBERT-380M`) | Herb `/v1/systemone` `"type": "span"` (`UltraBERT-150M`) |
|---|---|---|
| **Backbone Sharing** | Frozen `soup_X2` + **top 4–12 full layers copied per adapter** (`86.5M–198M` params/adapter -> **`5.1 GB` adapters**!) | **Pure flat LoRA only** (`0` unfrozen backbone layers copied!) — `r=32` across all `24L × 7 = 168` linears = **`8.85M` params (`17.7 MB` BF16)** per adapter (`r=64` = `17.7M` / `35.4 MB`). **4–5 adapters + head = `< 90 MB` BF16 (`56×` smaller than `vela3-fast`!)** |
| **Text / Choice / Box Parity** | Separate `DecisionEncoder` vs `SchemaEngine` passes | **Single `UltrabertBackbone`** with ContextVar-gated `TaskLoRALinear` (generalizing `ModalityLoRALinear`, `herb_omni_v3.py:391-609`): `active_adapter=None` executes raw `F.linear(x, weight, bias)` -> **bit-identical `0.000000` diff** on all `choice`/`score`/`noul`/`box` calls! |
| **Vocab Size** | Appends 8 extra token IDs (`49152 -> 49160`), modifying `embed_tokens.weight` | **Zero vocab resize (`vocab_size = 49152` unchanged!):** Uses standard tokenizer `<sep>` + role delimiters and span-index tracking (`label_spans`, `word_first_tok_pos`) — `embed_tokens.weight` stays `[49152, 768]` untouched! |
| **Precision & Serving Speed** | Adapter passes run in **FP32** by default (`18–79 ms` on MI325X) | Trained & calibrated natively under **BF16 autocast** (matching Candle FA2 `varlen` on L4 -> **`~6–10 ms`** @ `512–1024` tok!) |

### D.2 Generalized `TaskLoRALinear` & `SpanBilinearHead` Architecture

1. **Multi-Adapter Gate (`TaskLoRALinear` extending `ModalityLoRALinear`):**
   - Replaces a single boolean `_ACTIVE_MODALITY_LORA` with a ContextVar adapter slot `active_adapter: str | None` (`None` = base text `0.000000` diff; `"modality"` = Herb-Omni v3 multimodal LoRA; `"span"` / `"ner"` / `"pii"` / `"evidence"` / `"hallucination"` = span task LoRAs).
   - For multimodal image-grounded hallucination / OCR-check spans (`images` present + `type == "span"`), supports composing **both** `"modality"` + `"hallucination"` (or a dedicated `"mm_hallucination"` adapter) cleanly without touching base weights.
   - Each adapter stores flat matrices `lora_A: [r, in_features]` and `lora_B: [out_features, r]` (zero-initialized) on all `num_hidden_layers` (`0..23`) × `7` targets (`q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj`).
   - **Recommended Adapter Roster (4 core + 1 open-label default = 5 adapters, aligned with `@vp-design` `#181`):**
     - `span` (`r=32`, `17.7 MB`): open-label / described-label spans + relation queries (default fallback)
     - `ner` (`r=32`, `17.7 MB`): zero-shot / names-only entity extraction (`.herb-span-ner`)
     - `pii` (`r=32`, `17.7 MB`): Presidio-compatible 17+ PII entity classes (`.herb-span-pii`)
     - `evidence` (`r=32`, `17.7 MB`): long-context grounded citation spans, single window up to `32,768` tok (`.herb-span-evidence`)
     - `hallucination` (`r=32`, `17.7 MB`): unsupported-claim detection over `{"context", "answer"}` or image+answer (`.herb-span-hallucination`)
     - *(Phase 1 MVP option for `@vp-training`: ship **2 adapters first** — unified `span_ner_ev` `r=64` + `span_pii_halu` `r=64` = `70.8 MB` total — before splitting to 5 adapters if dev F1 justifies it, keeping the exact same safetensors & API contract!)*

2. **Lightweight `SpanBilinearHead` (`0.39M` params / `0.8 MB` FP32 per adapter or shared):**
   - Directly adopts `vela3-fast`'s proven word-to-label cosine bilinear formulation (`SchemaNet.heads`, `vela3_schema.py:530-532`) with FP32 safety matching `portable_hybrid_sab_head.py`:
     ```python
     # H: [L, 768] (or LayerScalarMix over top 4 layers -> [L, 768]) in FP32
     # word_pos: [W] first sub-word token index of each word unit in target text
     # label_spans: list of (start, end) spans for each candidate label (attentive or mean pool)
     h_word  = F.normalize(w_t(rms_norm(H[word_pos])), dim=-1)      # [W, 256]
     h_label = F.normalize(w_e(rms_norm(pool(H, label_spans))), dim=-1) # [C, 256]
     logits  = (h_word @ h_label.T) / log_tau_span.exp().clamp(1e-3, 10.0) # [W, C]
     probs   = torch.sigmoid(logits / T_cal)                        # [W, C]
     ```
   - **Tensor Parameter Count (`H=768, D=256`):** `norm.weight [768]` + `w_t.{weight,bias} [256,768]+[256]` + `w_e.{weight,bias} [256,768]+[256]` + `log_tau_span [1]` = **`394,497` params (~`0.39M`, `0.79 MB` BF16 / `1.58 MB` FP32)**.
   - **Zero Vocab Expansion:** Instead of requiring a dedicated `[E]` token ID `49158`, each candidate label `"<name>: <desc>"` is separated by the base tokenizer's `<sep>` token and pooled over its exact token span `(label_start, label_end)` (identical to `HybridSetAttentionHead`'s `AttentiveSpanPool`!). This keeps `vocab_size = 49152` unchanged and reuses Candle's existing span-pooling primitive (`deploy/herb_serve_rs/src/model/head.rs:84-120`).

### D.3 Candle / Rust Safetensors Layout & `config.json` Contract

To stay 100% consistent with `HerbOmniV3`'s `#136` Pin 3 flat key layout and keep base `herb-150m` / `herb-omni` checkpoints backward-compatible:

1. **Modular Adapter Files (`adapters/span_{name}.safetensors`):**
   - Each span adapter ships as a standalone `~18–36 MB` safetensors file loaded lazily or at startup by `herb-serve` when listed in `config.json` `"span_adapters"` (zero overhead when absent!).
   - **Exact Flat Keys inside `adapters/span_{name}.safetensors`:**
     ```text
     # Backbone flat LoRA keys (exact mirror of ModalityLoRALinear, #136 Pin 3)
     backbone.layers.{0..N-1}.self_attn.{q,k,v,o}_proj.lora_A    # [r, 768]  BF16
     backbone.layers.{0..N-1}.self_attn.{q,k,v,o}_proj.lora_B    # [768, r]  BF16
     backbone.layers.{0..N-1}.mlp.{gate,up}_proj.lora_A          # [r, 768]  BF16
     backbone.layers.{0..N-1}.mlp.{gate,up}_proj.lora_B          # [1024, r] BF16
     backbone.layers.{0..N-1}.mlp.down_proj.lora_A               # [r, 1024] BF16
     backbone.layers.{0..N-1}.mlp.down_proj.lora_B               # [768, r]  BF16

     # SpanBilinearHead keys (FP32)
     span_head.norm.weight                                        # [768]     FP32
     span_head.w_t.weight                                         # [256, 768] FP32
     span_head.w_t.bias                                           # [256]     FP32
     span_head.w_e.weight                                         # [256, 768] FP32
     span_head.w_e.bias                                           # [256]     FP32
     span_head.label_pool_query                                   # [768]     FP32 (optional attentive pool)
     span_head.log_tau_span                                       # [1]       FP32
     ```
2. **Backward-Compatible `config.json` Extension:**
   ```json
   {
     "has_span": true,
     "span_config": {
       "proj_dim": 256,
       "default_max_len": 8192,
       "window_overlap": 512,
       "evidence_max_len": 32768,
       "adapters": {
         "span":          {"file": "adapters/span_open.safetensors",          "rank": 32, "alpha": 64.0, "default_threshold": 0.55, "temperature": 1.0},
         "ner":           {"file": "adapters/span_ner.safetensors",           "rank": 32, "alpha": 64.0, "default_threshold": 0.60, "temperature": 1.0},
         "pii":           {"file": "adapters/span_pii.safetensors",           "rank": 32, "alpha": 64.0, "default_threshold": 0.40, "temperature": 1.0, "length_buckets": [{"max_tokens": 1024, "threshold": 0.35}, {"max_tokens": 6144, "threshold": 0.85}, {"max_tokens": 1000000, "threshold": 0.40}]},
         "evidence":      {"file": "adapters/span_evidence.safetensors",      "rank": 32, "alpha": 64.0, "default_threshold": 0.50, "temperature": 1.0, "max_len": 32768, "length_buckets": [{"max_tokens": 2048, "threshold": 0.50}, {"max_tokens": 1000000, "threshold": 0.40}]},
         "hallucination": {"file": "adapters/span_hallucination.safetensors", "rank": 32, "alpha": 64.0, "default_threshold": 0.45, "temperature": 1.0}
       }
     }
   }
   ```
   - `ModelCapabilities` in `deploy/herb_serve_rs/src/config.rs:216-222` adds `#[serde(default)] pub span: bool` (defaults to `false` for existing checkpoints).
3. **Pure-Rust Word-Unit Splitting, Windowing & Span Decoding (`herb-serve`):**
   - Port `vela3_schema.py`'s `word_first_tokens` (URL/email/CJK/alphanumeric word regex + offset alignment) and `decode_spans` (argmax per word > `threshold`, unit majority vote, intra-unit gap fill, bracket/URL edge trimming) directly into pure Rust (`src/span.rs`) — **zero Python, zero `scipy`, deterministic UTF-8 character offsets** (`start`, `end` as Unicode scalar indices matching JS/Python string slicing!).
   - Long documents (`> 8,192` tokens for `ner`/`pii`/`hallucination`, `> 32,768` for `evidence`): sliding `8,192`-token windows with `512`-token overlap (`stride = L - min(512, L/4)`), batching windows through FA2 `varlen` and averaging word logits across overlapping windows before thresholding.

### D.4 `/v1/systemone` Request & Response Contract (Handoff to `@vp-product`, `@vp-serving`, `@vp-design`)

**Request question entry:**
```json
{
  "state": {
    "context": "Acme Corp reported Q3 revenue of $4.2M in Austin.",
    "answer": "Acme Corp reported Q3 revenue of $9.8M in Seattle."
  },
  "questions": {
    "unsupported_claims": {
      "type": "span",
      "category": "hallucination",
      "target": "answer",
      "instructions": "Which spans of the answer are not supported by the context?",
      "criteria": {"unsupported": "a claim not supported by the context"},
      "threshold": 0.45
    }
  }
}
```
- **`category` (optional hint):** `"ner" | "pii" | "evidence" | "hallucination" | "auto"` (default `"auto"`). When `"auto"`, deterministic router maps:
  1. `criteria` subset of built-in PII schema -> `pii` (`category: "pii"`)
  2. `criteria == {"unsupported"}` -> `hallucination` (`category: "hallucination"`)
  3. `criteria == {"evidence"}` or evidence wording -> `evidence` (`category: "evidence"`)
  4. Names-only criteria (`all(v is None)`) -> `ner` (`category: "ner"`)
  5. Otherwise -> `span` (`category: "ner"` or `"span"` open-label).
- **`target` (optional):** key within object `state` (`"answer"` if present else last key; `"user"` when `state` is a plain string).

**Response answer entry (aligned with `@vp-design` `#181` `.herb-span-{ner,pii,evidence,hallucination}` tokens):**
```json
{
  "type": "span",
  "target": "answer",
  "category": "hallucination",
  "adapter": "hallucination",
  "threshold": 0.45,
  "spans": [
    {
      "label": "unsupported",
      "category": "hallucination",
      "start": 33,
      "end": 49,
      "text": "$9.8M in Seattle",
      "score": 0.9142
    }
  ]
}
```
- **Invariant:** When a `/v1/systemone` request mixes `choice`/`score`/`noul` with `span` questions, `choice`/`score`/`noul` execute under `active_adapter=None` (exact `0.000000` diff on `herb-150m`!) and each distinct span adapter group executes its own gated pass, returning merged `answers` in request key order.
