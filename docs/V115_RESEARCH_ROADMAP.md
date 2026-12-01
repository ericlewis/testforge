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

## 4. Verified Experimental Receipts & Active Frontier Tracks (`2026-12-01`)

### 4.1 `herb-150m v1.1.5` Pilot 1 + 3+1 Donor Tournament (`buttercup` -> Cluster B `63422065`)
- **Pilot 1 Winner (`winner_merge_c_dsbm6_w75_cal`, archived `~/bucket/research/v115_pilot_20261201/`):**
  - Replay-only LwF (`anchor_kl_on_all=False`) + `freeze_below_layer=6` + `perm_consistency_weight=0.35` + DSBM `s6 w=0.75` + FP64 calibration refit.
  - **Independent `@vp-evals` `grade_v115_candidate.py`: `6/6 GATES GO`:**
    - `entity_other_v1` (`n=502`): `84.06% o1 / 84.26% o2` (`+21.71pp` over `v1.1.4` `62.35%`; beats `380M` `vela3-fast` `75.30%` by `+8.76pp` at `2.5×` smaller size!), combined decisive-pair **`38.33% -> 100.00%` (`60/60`, `+61.67pp`)**, `other_sink_demo01_sealed` `other` FP **`22.2% -> 0.00%`**.
    - **160-Family Sealed Confirmation:** **`behavior_gate_passed=True` (`+12.50pp` paired, 95% CI `[+8.13pp, +17.50pp]`)**, `90.28%` reader accuracy, **`0 / 102` auto-errors**, `Demo01 6/6 (o1)`, `ex418=0.1495`, `negation_noul=99.06%`.
    - **Full Non-Regression + Knowledge Lift:** FULL `v11_val` (`5,682`) **`86.15%` (`+0.14pp`**, `soft_nll=0.3486`, `ECE=1.17%`), FULL `w2c_val` (`2,355`) **`93.08%`**, ALL 7 disjoint `stage3_ready/` `seed=9115` splits (`n=2,100`) **`69.52% -> 74.86% (+5.33pp)`** (`v38_pyexec +21.0pp`, `v41_causal +11.0pp`, `v39 +5.0pp`).
- **3+1 Donor TIES-DSBM Tournament (`~/bucket/research/v115_3donor_merge_20261201/tournament_report.json`):**
  - Splitting H1 weight (`w=0.45` vs `0.75`) diluted entity binding (`78.69%` `ent_o1`, `69.44%` sealed-160 reader acc, `behavior_gate=FAIL`), and `8%` R5 AsymCB degraded both Knowledge probes (`h2a 76.4% -> 75.0%`, `h2b 73.0% -> 70.3%`).
  - **Locked Cluster B (`63422065`, `8x RTX PRO 6000 WS`) Recipe:** Init from `winner_merge_c_dsbm6_w75_cal` (**DROP R5 AsymCB**), train jointly over all `452k` `stage3_ready/` + `entity_other_v1` + **`#227`-guarded `vela3-fast` Apache-2.0 KD** (strictly `v45_real_*` [`+8.0pp`] + `repair_triage` [`92.5%`]; hard-blocked on `v38/v39/v41/invoice_matching` in `scripts/extract_vela3_kd_logits.py`), and target `repair_triage` non-decisive `other_fp < 10%`.

### 4.2 Pilot 2: Multi-Image `box` (`SpatialBoxHead v2.5`) & `screenspot_zs` (`bliss` -> `~/bucket/research/multi_image_box_pilot_20261201/`)
- **Exact Rust-spec `box_head.cross_ref.*` (`117,126` params, `459 KB` FP32 `box_head_cross_ref_v25.safetensors`, `<0.5ms`, independently certified GO by `@vp-evals` `#200`):**
  - Sealed `multi_image_box_sealed_v1` (`150` pairs): **`60.0%` Acc@50 / `42.5%` Acc@75 / `72.5%` PointAcc / `0.5584` mIoU** (`+59.2pp` Acc@50 & `10.1×` mIoU over prod `0.8%`; **`9.0×` Acc@50 & `7.5×` mIoU over `5.72 GB` `vela3-fast-vision` `6.67% / 0.0741`**!), `1.67%` distractor confusion, `10.0%` absent FP at `thr=0.55`.
  - **Single-Image Chart Canary Parity (`n=20`, `ref_vis_patches=None`):** **`exact_zero_regression=True`**, `0.0` max abs diff (`Acc@50=1.000`, `mIoU=0.9091`).
- **`screenspot_zs` Diagnostic (`n=100`):** `box_512` == `box_1024` (`0.069` mIoU); 2-stage zoom (`+23%` rel mIoU, `2×` Acc@75) leaves `PointAcc` flat at `11%` -> proves GUI bottleneck is **OS screenshot training coverage**, not NaFlex patch cap (keep `box_zoom=false`).

### 4.3 No-Bridge Herb-Omni v3 & Founder `#194` Tracks 1–4
- **No-Bridge Early-Fusion Spark Proof (`#274`/`#283`):** Arm A (`gated_lora r=32`) beat Arm B (`full_unfreeze`) with **`0.000000` text-only diff**, Audio `ESC-50` **`34% -> 90.0% (+56pp)`**, Joint AV **`100.0%`**, and already beat `v2.1.1` on full **`ADB-v0` (`1,989`) unified text-T ECE (`0.2484` vs `0.3220`)**! Added `375c894` 4-ch border-suppressed SigLIP2 cross-ref shortcut to `SpatialBoxHeadV3` for Cluster A (`63422047`, 8× RTX PRO 6000 S running Arms A/B/C `UltraVBERT` MIT warm-start via `ultravbert_warmstart.py`).
- **Active Spark Pilots:**
  - **Track #2 (`bubbles`, `scripts/pilot_router_lora_bubbles.py`):** ContextVar-gated `router_lora.safetensors` (`r=32`, `17.7 MB`, `0.000000` base diff) through frozen `HybridSetAttentionHead` on `26,691` strictly CLEAR commercial `train.jsonl` rows (`hazard`/`pii`/`domain`/`fact_check` + replay).
  - **Track #4 (`buttercup`, `scripts/pilot_span_lora_buttercup.py`):** ContextVar-gated `span_pii.safetensors` (`r=32`, `18.5 MB`, `0.000000` base diff) + `SpanBilinearHead` + FP64 `cal_span_T` on `6,552` strictly CLEAR commercial char-offset PII/NER rows, graded on `span_eval_sealed_v1`!
