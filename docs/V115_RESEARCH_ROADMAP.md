# Herb-150M v1.1.5 & Frontier Multimodal Research Roadmap

**Owner:** `vp-research` (AI & Science Division)  
**Date:** `2026-12-01`  
**Live Baselines:** `ericlewis/herb-150m` `v1.1.4` (`6bff1d3c`, DI 0.3 `43.03 o1 / 43.33 o2`), `ericlewis/herb-omni` `v2.1` (`c9a286e3`, DI `42.29 o1`, Box `65.07%` RefCOCO / `93.08%` Synth / `0.9%` ScreenSpot-ZS)

---

## 1. Forensic DI 0.3 Ceiling Analysis: Forgetting vs. Single-Pass Depth Walls

Comparing **Herb-150M `v1.1.4`** (`43.03 o1`) against **Herb-150M-EmbedDonor (`v17_emb`, same 150M scale)** and **Herb-380M (`44.83 o1`, same single-pass zero-CoT encoder architecture)** from `paper/generated/tab_per_benchmark.tex` separates **hard zero-CoT walls** from **high-headroom, data-backed uplift targets**:

### A. Single-Pass Zero-CoT Walls (Do NOT burn 8-GPU budget upsampling)
| Catalog ID | Benchmark | Area | `v1.1.4` Skill | 150M `EmbedDonor` | `Herb-380M` | Diagnosis |
|---:|---|---|---:|---:|---:|---|
| `#45` | **HLE** | Knowledge | `0.00%` | `0.00%` | **`0.00%`** | PhD-level multi-step wall; unreachable by single-pass 150M–380M encoder |
| `#30` | **GSM8K** | Knowledge | `0.68%` | `0.82%` | **`3.59%`** | Multi-step arithmetic depth ceiling (`~+2–3pp` max without scratchpad) |

### B. Proven High-Headroom Targets Backed by 452,000 Free `~/bucket/stage3_ready/` Karpo-KD Rows
| Catalog ID | Benchmark | Area (`wt`) | `v1.1.4` Skill | Proven Ceiling | Headroom | Free `stage3_ready/` Backing Rows |
|---:|---|---|---:|---:|---:|---|
| `#29` | **HellaSwag** | Language (`25.8%`) | `55.91%` | `82.23%` (`380M`) | **`+26.32pp`** | `v43_hellaswag_train` (`10,000`) |
| `#28` | **WinoGrande** | Knowledge (`25.8%`) | `35.12%` | `59.28%` (`380M`) | **`+24.16pp`** | `v26` `coref_commonsense` (`15,000`) + `v43_winogrande_train` (`8,000`) + `commonsense_qa` (`1,809`) |
| `#20` | **BPoMP / Arts** | Arts (`10.0%`) | `59.74%` | `80.59%` (`380M`) | **`+20.85pp`** | `v26` `deliberative_consensus_pref` (`20,000`) + `human_writing_pref` (`10,000`) + `oasst2/*` (`12,000`) *(includes `noul`/`score` primitives!)* |
| `#42` | **NLI4CT** | Language (`25.8%`) | `19.67%` | `39.96%` (`380M`) | **`+20.29pp`** | `v41_clinical_nli4ct` (`15,000`, `max_p=0.985`) |
| `#44` | **CLadder** | Knowledge (`25.8%`) | `9.92%` | `26.88%` (`380M`) | **`+16.96pp`** | `v41_causal_cladder` (`18,000`) + `v45_narrative_causal_social` (`12,630`) + `v26` `corr2cause` (`1,764`) |
| `#12` | **ANLI** | Language (`25.8%`) | `26.30%` | `40.11%` (`380M`) | **`+13.81pp`** | `v43_anli_train` (`10,000`) |
| `#43` | **CRUXEval** | Knowledge (`25.8%`) | `0.00%` | **`11.21%` (150M `Emb`!)** | **`+11.21pp`** | `v38_pyexec` (`32,000`, `0.902`) + `v42_code_trace_verified` (`6,000`, `0.971`) |
| `#59` | **RAGTruth** | Language (`25.8%`) | `30.96%` | `41.03%` (`380M`) | **`+10.07pp`** | `v41_ragtruth_hallucination` (`6,000`) + `v45_halluc_fact_verify` (`10,000`) |
| `#32` | **MuSR** | Knowledge (`25.8%`) | `24.74%` | `34.47%` (`380M`) | **`+9.73pp`** | `v41_musr_deduction` (`6,000`) + `narrative_deduction_v37` (`8,000`) + `v26` `reclor`/`logiqa` (`3,279`) |
| `#57` | **MMLU-Pro** | Knowledge (`25.8%`) | `10.18%` | `18.28%` (`380M`) | **`+8.10pp`** | `v26` `hard_stem_multiopt` (`20,000`) + `knowledge_reasoning` (`6,000`) + `stem_10opt_v37` (`8,000`) + `v45_multihop_stem` (`9,370`) |

**Why `v1.1.4` Stage 3 failed to move `#43`/`#44`/`#30`:**
1. Froze layers `L0..15` (`freeze_below_layer=14..16`), locking the lexical/syntax/variable-binding layers needed for code tracing and causal binding.
2. Applied heavy `beta_lwf=2.0–2.5` while pulling target slices back toward `v1.1.4`'s own zero-skill logits.
3. Trained only `200` steps on `3.5k` rows at `lr=4.5e-6`, never touching the 332k `stage3_ready/` packs.

**`v1.1.5` Training Invariants (implemented in `src/testforge/training/v115_curriculum.py`):**
- **Replay-Only LwF (`anchor_kl_on_all=False`):** Never regularize target slices toward `v1.1.4`'s defective entity-binding, `"other"`-sink, or zero-skill logits; apply LwF strictly on `replay_longctx_48000` + `negation_noul_v1` anchor rows.
- **Deeper Layer Unfreezing (`freeze_below_layer=4..8`) + Permutation Consistency (`perm_consistency_weight=0.25..0.35`)**: Eliminates last-option `"other"` position bias (`Demo01` `3/6 -> >=5/6 o1, 6/6 o2`) and restores variable-binding circuits.
- **Projected `v1.1.5` 8-GPU DI 0.3 Uplift:** Capturing `30–40%` of the proven headroom above adds `+1.2–1.6` DI pts from Knowledge + `+0.9–1.3` DI pts from Language -> **`44.5–45.5 o1`** at 150M scale while simultaneously passing the `SPEC.md` 160-family entity-binding promotion gate (`>=+5pp`, `0` auto-errors, `UCB <= 0.02`).

---

## 2. Multi-Image Cross-Reference `box` Grounding (`SpatialBoxHead v2.5`)

### Root-Cause Diagnosis (Two Distinct Defects)
1. **Serving Canvas-Drop Bug (`deploy/herb_serve_rs/src/api.rs:1318-1345`, fixed by `@vp-serving` in `aa07f08`/`2731659`):**
   - Given `state: "<shelf_liquids>"`, `instructions: "Where is <water_molecule>?"`, old code selected `water_molecule` from `instructions` as `target_key`, dropping `shelf_liquids` completely (live baseline verified by `@vp-evals` `#63`: `IoU = 0.0241`).
   - **New Serving Contract:** `select_box_target_and_exemplars` preserves `state`'s image (`shelf_liquids`) as the target coordinate canvas (unless `instructions` explicitly names a canvas via `in/inside/within/on/onto/across <asset>`) and extracts all distinct referenced images (`water_molecule`, `ghs02`) as visual query exemplars.
2. **Model Single-Image Limitation (`deploy/herb_serve_rs/src/model/mod.rs:882`, `box_head.rs:333`, `modeling_herb_mm.py:1434`):**
   - `predict_box_preprocessed` encodes only ONE image; exemplar image tokens never enter UltraBERT or `SpatialBoxHead`.

### `SpatialBoxHead v2.5` Architecture Spec (Zero Regression on Single-Image / Text / VL / Audio)
- **Backbone / Encoders Frozen:** `vision_encoder`, `audio_encoder`, `backbone`, and `joint_head` remain 100% frozen -> **`0.0` diff** on text DI 0.3, VL, and Audio.
- **Single-Image Identity Passthrough:** When `exemplar_images` is empty, forward executes the exact `SpatialBoxHead v2` path (`0.0` single-image RefCOCO/Synth regression).
- **Multi-Image Cross-Reference Path:**
  1. Encode target scene (`vis_scene: [Hp*Wp, 768]`) and exemplar(s) (`vis_ref: [Hr*Wr, 768]`) with SigLIP2-NaFlex.
  2. Feed multi-image prefix `[IMG_START] scene_proj [IMG_END] [IMG_START] ref_proj [IMG_END] text_ids` into UltraBERT (reusing `encode_preprocessed_media`), yielding contextualized `ctx_scene` and `ctx_ref` tokens.
  3. Compute dense **SigLIP2 cross-image patch cosine similarity** `S = norm(vis_scene) @ norm(vis_ref).T` (`[Hp*Wp, Hr*Wr]`) and extract 4 spatial maps reshaped to `[4, Hp, Wp]`:
     - `sim_max`: patchwise max cosine similarity over exemplar patches
     - `sim_top3`: mean of top-3 exemplar patch matches (robust to partial occlusion / scale)
     - `sim_mean`: global exemplar similarity
     - `sim_z`: per-scene z-scored `sim_max` (peak prominence for absent-target rejection)
  4. Fuse `[ctx_ref; ctx_q_text]` into `SpatialBoxHead` cross-attention `q_tokens` AND project the 4-channel similarity maps via a lightweight zero-initialized residual adapter into `align_logits` + `mask_head` + `conf_head` (so `conf_head` sees peak similarity + prominence z-score for accurate `absent_fp_rate` calibration).
- **Rust (`herb-serve`) Wiring Plan (`@vp-serving`):** Extend `predict_box_preprocessed` to accept `exemplars: &[PreprocessedImage]`, concatenate their wrapped projections into the UltraBERT prefix, compute the 4-channel `[4, Hp, Wp]` cosine map in pure Candle matmul (`<0.3ms` on L4), and load optional `cross_ref_*` adapter tensors if present in safetensors.

---

## 3. Zero-Shot GUI Grounding (`screenspot_zs`) & Next-Gen Architecture

- **GUI Grounding (`0.9%` Acc@50 vs `84.6%` `synth_ui_box`):** Two compounding bottlenecks:
  1. **Patch-Resolution Starvation:** At `max_patches=512`, a 1920x1080 desktop screenshot maps to `~30x17` patches (`~64x64px`/patch), making `24px` toolbar icons and 10pt menu labels sub-patch.
  2. **Domain Gap:** Zero real OS/web/mobile GUI annotations in `v2.1` box training (`box_v21_omni.log` trained on RefCOCO/+/g + flat synthetic UI).
  - **Action:** `ic-box-pilot` (`bliss`) is benchmarking `max_patches=512` vs `1024` vs **2-stage coarse-to-fine zoom crop** right now; next multimodal campaign (`v2.2`) should add open real GUI grounding corpora (ShowUI / WaveUI / OS-Atlas subsets) + multi-image exemplar-in-scene pairs.
- **Next-Gen (`minimind-3o` vs Born-Again Reranker R5):**
  - `minimind-3o` ablations (`ablation_causal_tree` `58.3%` val / `7.4` DI vs `ablation_bidir_flat` `57.3%` / `7.2` DI) confirm causal-tree beats flat bidirectional on causal pretraining, but remains far below `UltraBERT-150M` (`86.0%` / `43.03`). Hold further `minimind-3o` compute until Vast R5 `ub_rerank_born_again_r5` reports Official DI 0.3.

---

## 4. Live Zero-Vast Spark Pilot Receipts (Updated as Pilots Land)

- **Pilot 1 (`buttercup`, `scripts/research_v115_pilot.py`):** Running `v1.1.4` baseline -> Arm A (`entity_other_v1`) -> Arm C (`joint`) -> DSBM/TIES merges -> 160-family sealed confirmation (`~/bucket/research/v115_pilot_20261201/`).
- **H2 Parallel Track (`bubbles`, `@vp-training`):** Running deep-unfrozen Knowledge/Code/Causal donor (`freeze_below_layer=4`, 600 steps, `v38/v39/v41/v45`, `seed=9115` holdout -> `~/bucket/research/v115_h2_know_donor/`).
- **Pilot 2 (`bliss`, `ic-box-pilot`):** Running multi-image `box` zero-shot probes + frozen-backbone `SpatialBoxHead v2.5` + `screenspot_zs` zoom diagnostic graded on `multi_image_box_sealed_v1` (`~/bucket/research/multi_image_box_pilot_20261201/`).
