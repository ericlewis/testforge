# Herb Model Family Provenance

Complete provenance graph for all models in the **Herb** family—from upstream pretrained foundations and the pre-rebrand **Tern** waves (`W4–W35`), through **Herb-380M**, the **Herb-150M** DSBM and continual-update releases (`v1.0` → `v1.1.4`), quantized/ONNX companions, the multimodal **Herb-240M-VL** and **Herb-Omni** (`v1.0` → `v2.1`) lines, and active next-gen research branches.

> **Edge legend:** Solid arrows (`-->`) denote weight inheritance, continual training, merging/souping, or quantization export; dashed arrows (`-.->`) denote offline knowledge distillation (KD) or teacher supervision.

```mermaid
flowchart TB
    %% ── 1. UPSTREAM PRETRAINED FOUNDATIONS & OFFLINE TEACHERS ──
    subgraph FOUND["1. Upstream Pretrained Foundations & Offline Teachers"]
        UB150["dmis-lab/UltraBERT-150M\n24L x 768H · 151M · 32K ctx · Apache-2.0"]
        UBEMB["dmis-lab/UltraBERT-Embed-150M\n151M Retrieval-Pretrained Encoder"]
        UB380["dmis-lab/UltraBERT-380M\n380M Encoder · Apache-2.0"]
        SIG384["google/siglip2-base-patch16-384\nVision Encoder (v1.0)"]
        SIGNAF["google/siglip2-base-patch16-naflex\nNative Aspect-Ratio Vision (v2.0)"]
        WHISP["openai/whisper-base\nAudio Encoder (v1.0)"]
        DASH["mispeech/dasheng-base\n6.25 Hz Streaming Audio (v2.0)"]
        T_EXT["External System-2 Teachers\nQwen3 Ensembles · Karpo-31B · Jev"]
    end

    %% ── 2. HERB-380M SCALE & TEACHER LINE ──
    subgraph LINE380["2. Herb-380M Scale & Teacher Line (tern-ultrabert-380m-decisions)"]
        T380_10["v6b -> v7 -> v8.1 -> v10_380m_sab\nDI: 32.17 -> 36.17 -> 40.42 -> 43.22 o1\nHF main: tern-ultrabert-380m-decisions"]
        H380["Herb-380M (v11_1_380m_anchor_5050)\nDI: 44.83 o1 (57.84 raw)\n380M scale ref & binary/factual teacher"]
        UB380 --> T380_10 --> H380
    end

    %% ── 3. PRE-REBRAND TERN -> HERB-150M GENESIS (W4-W35) ──
    subgraph GENESIS["3. Herb-150M Genesis: Tern Era W4-W35 (tern-ultrabert-150m-decisions-17m)"]
        W4["W4 -> W6a (+HybridSetAttnHead)\nDI: 25.82 -> 28.36 o1"]
        W14["W6b -> W7..W11 -> W14 3-Way Soup\nDI: 29.33 -> 38.38 -> 38.62 o1"]
        W15_NEG["Negative Controls (W15)\nKLM-1.6 99M: 18.91 DI\nSpark RLCD v14: 38.38 (-0.24)"]
        W31["W16-W31 Karpo-31B KD & Soups\nz1 40.97 -> v28c 41.83 -> v31a 41.99"]
        Z23A["Herb-150M-AsymSoup (z23a)\nDI: 42.02 o1 / 42.34 o4"]
        Z30C["Herb-150M-FullSoup (z30c)\nDI: 42.12 o1 / 42.26 o4\nRebranded Tern -> ericlewis/herb-150m"]
        V17EMB["Herb-150M-EmbedDonor (v17_emb)\nDI: 37.66 o1 · 44.0% CRUX · 89.5 Phish"]

        UB150 --> W4 --> W14 --> W31 --> Z23A --> Z30C
        W14 --> W15_NEG
        UBEMB --> V17EMB
        T380_10 -.->|"W6b-W11 KD"| W14
        T_EXT -.->|"W14 Qwen3 KD"| W14
        T_EXT -.->|"W16-W35 Karpo-31B KD"| W31
        T_EXT -.->|"Karpo-31B KD"| V17EMB
    end

    %% ── 4. HERB-150M EARLY-PEAK, CROSS-BASIN & HEAD-SOUP ERA (W36-W50) ──
    subgraph MIDWAVES["4. Herb-150M Early-Peak & Cross-Basin Era W36-W50 (ericlewis/herb-150m)"]
        W36["W36 Early-Peak s600\nDI: 42.33 o1 / 42.53 o4\n(+0.45 vs 1-epoch 41.88)"]
        CB8["CrossBasin-5%/-8% (z37c/z37d)\n92% W36 + 8% EmbedDonor\nDI: 42.54 o1 / 42.68 o4"]
        W37BC["W37b s600 & W37c s900\nDI: 42.47 / 42.44 o1"]
        Z37M["GrandSoup (z37m)\n45% W37b + 45% W37c + 10% Emb\nDI: 42.66 o1 / 42.83 o4"]
        W39["W39-PermKL (v39a s600)\nDI: 42.60 o1 / 42.77 o4"]
        Z37AF["AsymCB (z37r) -> AsymMeta (z37af)\n12% Emb enc + GrandSoup head\nDI: 42.69 o1 / 42.84 o4"]
        Z38C["W38 (z38c)\n50% W38-B (v26) + 50% GrandSoup\nDI: 42.58 o1 / 42.95 o4"]
        Z41B["W41-HeadSoup (z41b) -> z43d/z50a\nAsymMeta enc + 3-head soup\nDI: 42.70-42.72 o1 · W41c-Frozen 42.89 o4"]

        Z30C --> W36
        W36 --> CB8
        V17EMB -->|"8% donor"| CB8
        W36 --> W37BC --> Z37M
        V17EMB -->|"10% donor"| Z37M
        Z37M --> W39
        Z37M --> Z37AF
        V17EMB -->|"12% enc / 6% head"| Z37AF
        Z37M --> Z38C
        Z37AF --> Z41B
        Z38C -->|"30% head"| Z41B
    end

    %% ── 5. HERB-150M DSBM BREAKTHROUGH (W51-W55) ──
    subgraph DSBM["5. Herb-150M Trust-Region, Steep-LLRD & DSBM W51-W55"]
        W51B["W51b (Allowlisted TR-KD)\nDI: 42.87 o1 / 43.07 o4\nFirst standalone 150M > Amber 42.75"]
        W53["W53a Gen-2 -> W53c-Enc / W53c-LW\nW53c-Enc: 42.93 o1 (DSBM lo0..s-1 anchor)\nW53c-LW: 42.99 o1 / 43.14 o4 (38.83 Br)"]
        W54S["Steep-LLRD Specialists (0.60-0.72)\nW54b 42.91 · W54c 42.90 · Gen-4 W55b 42.89"]
        TRI["Tri-DSBM (z54b s14, 3-way)\nDI: 43.00 o1 / 43.12 o4 · 2.3 ms med"]
        QUAD["Herb-150M v1.0 / v1.1 / v1.1.1\nQuad-DSBM (z54c s12, 5 Gen-2/3 basins)\nDI: 43.01 o1 / 43.14 o4 (Step One PASSED)\nv1.1: O(L*w) SDPA · v1.1.1: compile/TRT/ONNX"]

        Z38C --> W51B
        H380 -.->|"Allowlisted binary/factual KD"| W51B
        Z38C -.->|"o4 tools/retrieval KD"| W51B
        W51B --> W53
        W53 --> W54S
        W53 -->|"Anchor L0..s-1"| TRI
        W54S -->|"Merge Ls..23 + head"| TRI
        W53 -->|"Anchor L0..11"| QUAD
        W54S -->|"5-basin s12 DSBM"| QUAD
    end

    %% ── 6. HERB-150M CONTINUAL RELEASES & QUANTIZED EXPORTS ──
    subgraph RELEASES["6. Herb-150M Continual Releases & Quantized/Edge Companions"]
        V112["Herb-150M v1.1.2 (465d909f)\nLwF + negation_noul_v1 + a=0.50 WiSE-FT\nDI: 42.71 o1 · 99.06% sealed neg · pipeline('decision')"]
        V113["Herb-150M v1.1.3 (999b8f30)\n16K switch_dual_t + a=0.50 WiSE-FT w/ v1.1.1\nDI: 42.92 o1 / 43.21 o2 (m=2.0) / 43.18 o4"]
        V114["Herb-150M v1.1.4 (6bff1d3c · HF main)\no4->o1 self-KD + LwF 15% + 32K ctx + cal_a/cal_b\nDI: 43.03 o1 / 43.33 o2 (m=2.0 SDPA) / 43.28 flex\n99.06% sealed neg · 0/20x6 flips · 302 MiB BF16"]
        FP8_150["ericlewis/herb-150m-fp8 (public · d93e47ff)\n168-layer W8A16 FP8 + FP32 head (189.4 MiB)\nv1.1.4 tag pushed (val parity 85.0% / 99.0% argmax)"]
        INT8_150["ericlewis/herb-150m-int8 (public · aa0eb9ce)\n168-layer W8A16 INT8 + FP32 head (189.4 MiB)\nv1.1.4 tag pushed (99.67% argmax) + CPU ONNX INT8/INT4"]

        QUAD -->|"LwF + WiSE-FT 0.50"| V112
        QUAD -->|"16K switch_dual_t + WiSE-FT 0.50"| V113
        V113 -->|"Stage 1 o4->o1 self-KD + LwF"| V114
        V114 -->|"Per-channel FP8 export"| FP8_150
        V114 -->|"Per-channel INT8 export"| INT8_150
    end

    %% ── 7. MULTIMODAL HERB FAMILY ──
    subgraph MULTIMODAL["7. Multimodal Herb Family (HerbMultimodalForDecisions, Private HF)"]
        VL1["ericlewis/herb-240m-vl v1.0 (da29c188)\n245.3M · Frozen Herb-150M + SigLIP2-384\n+ 2x2 PixelShuffle + r=12 vision_lora\n0.0 text diff · 67.68% vl_eval"]
        VL1_FP8["ericlewis/herb-240m-vl-fp8 v1.0\n67.44% vl_eval · 0.65 GiB VRAM"]
        OMNI1["ericlewis/herb-omni v1.0 (2ed38a12)\n270.2M · Herb-240M-VL v1.0 + Whisper-Base\n+ AvgPool1d(16) + r=12 audio_lora\n0.0 text/vis diff · 90.45% Audio · 33.58% ADB-v0"]
        OMNI1_FP8["ericlewis/herb-omni-fp8 v1.0\n90.73% Audio · 0.69 GiB VRAM"]

        VL2["ericlewis/herb-240m-vl v2.0 (34ef7516)\n244.6M · Zero-LoRA · SigLIP2-NaFlex\n+ VisionCrossAttnBridge (348k multimodal)\nDI: 42.86 o1 · Zero-Shortcut Vis: 48.71% @256 / 49.39% @512"]
        VL21["ericlewis/herb-240m-vl v2.1 (7a7707ff · main)\n251.5M · Herb-150M v1.1.3 + SigLIP2-NaFlex + SpatialBoxHead v2\nDI: 42.94 o1 · VL@256: 53.61% (+17.90pp) · Box: 62.93% ref / 91.22% synth"]
        VL21_FP8["ericlewis/herb-240m-vl-fp8 v2.1 (b1a5ab2b)\nW8A16 FP8 · 53.37% VL@256 (-0.24pp) · 0.72 GiB VRAM"]
        OMNI2["ericlewis/herb-omni v2.0 (0f61ec95)\n331.8M · Zero-LoRA · SigLIP2-NaFlex + Dasheng-Base\nDI: 42.21 o1 · 93.05% Aud · 54.92% Vis@512 · 80.27% Joint AV"]
        OMNI21["ericlewis/herb-omni v2.1 (c9a286e3 · main · live L4)\n343.4M · + SpatialBoxHead v2 + Co-Adapt Soup\nDI: 42.29 o1 · 92.21% Aud · 39.32% ADB-v0 · 80.53% True AV\nVL@256: 55.85% (+18.12pp) · Box: 65.07% ref / 93.08% synth"]
        OMNI21_FP8["ericlewis/herb-omni-fp8 v2.1 (560e03ad)\nW8A16 FP8 · 92.09% Aud (-0.12pp) · 0.84 GiB VRAM"]

        QUAD -->|"Frozen v1.1.1"| VL1
        SIG384 --> VL1
        VL1 --> VL1_FP8
        VL1 --> OMNI1
        WHISP --> OMNI1
        OMNI1 --> OMNI1_FP8

        QUAD -->|"Init from v1.1.1"| VL2
        SIGNAF --> VL2
        V113 -->|"v1.1.3 backbone + box v2"| VL21
        VL2 --> VL21
        VL21 --> VL21_FP8

        QUAD -->|"Init from v1.1.1"| OMNI2
        SIGNAF --> OMNI2
        DASH --> OMNI2
        OMNI2 --> OMNI21
        OMNI21 --> OMNI21_FP8
    end

    %% ── 8. NEXT-GEN RESEARCH BRANCHES (NOV 29-30) ──
    subgraph NEXTGEN["8. Active Next-Gen Research Branches (Nov 29-30)"]
        UBRER["ericlewis/ultrabert-150m-reranker-lr3e-05\nNov 21 Full-Epoch Cross-Encoder"]
        PHB["Phase B Reranker Bases (R5)\npb_ub_rerank_lr3e5_s2: 40.09 Full o1\npb_ettin150m_rerank_s2: 37.26 Full o1"]
        S3B["Stage 3b & Born-Again Reranker (R3/R5)\nStage 3b R5: 41.42 o1 / 41.95 o4\nBorn-Again R3 step3_s3b_warm: 41.33 o1 / 41.63 o4 (NO-GO)\nBorn-Again R5 (63106434): active 8-GPU training"]
        AUTO["Autoresearch Lab (pilot_v2 / scaled_1k / goal)\nJev high-KL slices from v1.1.1\nDI: 42.76-42.98 full (fed v1.1.4 campaign)"]
        MM3O["MiniMind-3o Decision Ablations (Nov 30)\nbidir_flat / causal_tree / frozen500\nfixed1k DI: 7.19-7.42 (early research NO-GO)"]

        UB150 --> UBRER --> PHB --> S3B
        T_EXT -.->|"Karpo-31B KD"| PHB
        QUAD --> AUTO
        T_EXT -.->|"Jev high-KL KD"| AUTO
    end

    %% ── STYLING ──
    classDef base fill:#eef2ff,stroke:#4f46e5,color:#111,stroke-width:1.5px;
    classDef teacher fill:#fef3c7,stroke:#d97706,color:#111,stroke-width:1.5px;
    classDef tern fill:#f3f4f6,stroke:#6b7280,color:#111,stroke-width:1.2px;
    classDef herb fill:#dbeafe,stroke:#1d4ed8,color:#111,stroke-width:1.5px;
    classDef hero fill:#dcfce7,stroke:#15803d,color:#111,stroke-width:2.5px;
    classDef quant fill:#e0f2fe,stroke:#0284c7,color:#111,stroke-width:1.3px;
    classDef mm fill:#f3e8ff,stroke:#7e22ce,color:#111,stroke-width:1.8px;
    classDef mmv1 fill:#faf5ff,stroke:#a855f7,color:#111,stroke-width:1.2px;
    classDef exp fill:#fff7ed,stroke:#ea580c,color:#111,stroke-width:1.3px,stroke-dasharray:4 2;

    class UB150,UBEMB,UB380,SIG384,SIGNAF,WHISP,DASH base;
    class T_EXT,H380,T380_10 teacher;
    class W4,W14,W15_NEG,W31,Z23A,Z30C,V17EMB tern;
    class W36,CB8,W37BC,Z37M,W39,Z37AF,Z38C,Z41B,W51B,W53,W54S,TRI,V112 herb;
    class QUAD,V113,V114 hero;
    class FP8_150,INT8_150,VL1_FP8,OMNI1_FP8,VL21_FP8,OMNI21_FP8 quant;
    class VL2,VL21,OMNI2,OMNI21 mm;
    class VL1,OMNI1 mmv1;
    class UBRER,PHB,S3B,AUTO,MM3O exp;
```

---

## Published & Staged Herb Model Registry (Snapshot as of 2026-12-01)

| Model / HF Repo | Visibility | Latest Rev / Tag | Params | Direct Weight Parent(s) | Key Verified Metrics |
| :--- | :--- | :--- | ---: | :--- | :--- |
| `ericlewis/herb-150m` | Public | `v1.1.4` (`6bff1d3c` · `main`) | 152.9M | `ericlewis/herb-150m@999b8f30` (`v1.1.3`) + Stage 1 `o4->o1` self-KD (`s1_o4_all_pk0_lwf15_32k`) + `cal_a`/`cal_b` | **43.03** DI `o1` / **43.33** `o2 (m=2.0 SDPA)` / **43.28** `o2 (flex)`; **99.06%** sealed neg (`-29%` Brier); `0` 20x6 flips; `302.1 MiB` BF16 + `32K` ctx (`v1.1.3` `999b8f30`: `42.92 o1 / 43.21 o2`) |
| `ericlewis/herb-150m-fp8` | Public | `v1.1.4` (`d93e47ff` · `main`) | 152.9M | `ericlewis/herb-150m@6bff1d3c` (168-layer W8A16 FP8 + FP32 head) | `v1.1.4`: `189.4 MiB`, `99.0%` argmax parity vs FP32 (`v1.1` DI: `42.78 o1 / 42.97 o4`) |
| `ericlewis/herb-150m-int8` | Public | `v1.1.4` (`aa0eb9ce` · `main`) | 152.9M | `ericlewis/herb-150m@6bff1d3c` (168-layer W8A16 INT8 + FP32 head + ONNX INT8/INT4) | `v1.1.4`: `189.4 MiB`, `99.67%` argmax parity vs FP32; retains `v1.1.3` `onnx/herb_backbone_{int8,int4}.onnx` |
| `ericlewis/herb-240m-vl` | Private | `v2.1.1` (`f72575f0` · `main`, weights `7a7707ff`) | 251.5M | `herb-240m-vl v2.1` (`7a7707ff`) + OOD-certified modality calibration (`vision_cal_a=[0.8905, 0.4135, 0.7030]`, `mm_v211_ood_crossgrade.json`) | **42.94** DI `o1`; VL **53.61% @256** (`+17.90pp` vs blank); unseen `MMStar` ECE **`0.0930 -> 0.0505`**; `MME` `noul` ECE `0.0622`; Box **62.93%** RefCOCO / **91.22%** Synth (`1.3%` zero-shot ScreenSpot — NO-GO GUI) |
| `ericlewis/herb-240m-vl-fp8` | Private | `v2.1.1` (`bf13182a` · `main`, weights `b1a5ab2b`) | 251.5M | `ericlewis/herb-240m-vl@f72575f0` (`v2.1.1`, W8A16 FP8) | **53.37% @256** VL (`-0.24pp` vs BF16); unseen `MMStar` ECE **`0.0951 -> 0.0585`**; `0.72 GiB` peak VRAM |
| `ericlewis/herb-omni` | Private | `v2.1.1` (`239a25d6` · `main`, weights `c9a286e3`) | 343.4M | `herb-omni v2.1` (`c9a286e3`) + OOD-certified modality calibration (`audio_cal_a=[1.2948, 0.4637, 0.0]`, `vision_cal_a=[0.8779, 0.4637, 0.7222]`, `omni_cal_a=[0.0, 0.4637, 1.3494]`) | **42.29** DI `o1`; **92.21%** Audio; full `ADB-v0` (`n=1,989`) ECE **`0.3220 -> 0.1604` (2× cut)**; unseen `MMStar` ECE **`0.1224 -> 0.0800`**; True AV **80.53%**; VL **55.85% @256**; Box **65.07%** RefCOCO / **93.08%** Synth |
| `ericlewis/herb-omni-fp8` | Private | `v2.1.1` (`fd40d134` · `main`, weights `560e03ad`) | 343.4M | `ericlewis/herb-omni@239a25d6` (`v2.1.1`, W8A16 FP8) | **92.09%** Audio (`-0.12pp` vs BF16); full `ADB-v0` ECE **`0.3126 -> 0.1524`**; unseen `MMStar` ECE **`0.1224 -> 0.0842`**; `0.84 GiB` peak VRAM |
| `Herb-380M` *(legacy scale ref)* | Private / local | `v11_1_380m_anchor_5050` | ~380M | `dmis-lab/UltraBERT-380M` (`ericlewis/tern-ultrabert-380m-decisions` `v10`: `43.22`) | **44.83** DI `o1` (scale ref & allowlisted binary/factual teacher for `W51b`) |

> **Eval-Panel Versioning Note:** `v2.1` multimodal vision metrics (`53.61%` VL / `55.85%` Omni `@256`) are scored on the expanded **4,270-row** zero-shortcut vision panel (`verify_vl_v21_release.json` / `verify_omni_v21_release.json`, with blank-image delta controls) and are not directly apples-to-apples with the smaller `v2.0` (`48.71%`) or `v1.0` (`67.68%`) eval splits.

## Archived & Active Research Lineages (Non-Production)

| Branch / Run | Bucket / Local Archive | Direct Parent | Verified Metrics & Gate Status |
| :--- | :--- | :--- | :--- |
| UltraBERT Reranker Phase B (`pb_ub_rerank_lr3e5_s2`) | `~/bucket/ablation_20261129/phase_b_full_r5/pb_ub_rerank_lr3e5_s2` | `ericlewis/ultrabert-150m-reranker-lr3e-05` | DI 0.3 `40.09 o1` (`54.63 raw`) — Research base |
| Ettin-150M Reranker Phase B (`pb_ettin150m_rerank_s2`) | `~/bucket/ablation_20261129/phase_b_full_r5/pb_ettin150m_rerank_s2` | Ettin-150M reranker | DI 0.3 `37.26 o1` (`52.63 raw`, 320 unsupported) — NO-GO |
| UltraBERT Reranker Stage 3b (`ub_rerank_stage3b_r5` & DSBM) | `~/bucket/ablation_20261129/ub_rerank_stage3b_r5`, `ub_rerank_stage3b_dsbm_r5` | Phase B `pb_ub_rerank_lr3e5_s2` | Stage 3b: `41.42 o1 / 41.95 o4`; DSBM: `41.47 o1 / 41.64 o4` — NO-GO vs `herb-150m` |
| Born-Again Reranker R3 (`step3_s3b_warm`) | `~/bucket/ablation_20261129/ub_rerank_born_again_r5/step3_s3b_warm` | Stage 3b R5 warm start | DI 0.3 `41.33 o1 / 41.63 o4` (`sgd=0.0`, `sb=0.0`, `router=15.94`) — **NO-GO** |
| Born-Again Reranker R5 (`ub_rerank_born_again_r5`) | `~/bucket/ablation_20261129/ub_rerank_born_again_r5/` *(Vast `63106434` cleared for teardown)* | Phase B / Stage 3b | DI 0.3 `fixed1k o1 = 41.81`; **full `o1 = 40.80` (`raw 55.22`) / `o4 = 41.01` (`raw 55.38`, `arcC 39.12`, `nli4ct 24.20`)** — **NO-GO standalone** vs `v1.1.4` (`43.03 o1`); `model.safetensors` `218/218` shape-compatible for AsymCB encoder-only ablation |
| MiniMind-3o Decision Ablations | `runs/minimind_3o_decision_20261130/text/` | MiniMind-3o | `fixed1k` DI 0.3 `7.19–7.42` (`bidir_flat`, `causal_tree`, `frozen500`) — **NO-GO** (early research) |

## Verified Data Packs & Sealed Release Gates (2026-12-01)

| Artifact | Location (`~/bucket/...`) | Rows / Pairs | QA Integrity & Verification Notes |
| :--- | :--- | ---: | :--- |
| Stage 3 Ready Knowledge/Code/Causal Promotions | `stage3_ready/{v38,v39,v41,v42,v43,v45}_*_karpo_kd.parquet` | 332,000 | Promoted from `stage3_chunks/` with `null=0`, `empty_teacher_probs=0`, `bad=0`, SHA-256 + `.done` markers |
| Stage 3 Ready `v26_knowledge_arts_120k` | `stage3_ready/v26_knowledge_arts_120k_karpo_kd.parquet` | 120,000 | `120/120` chunks merged (`zstd`, `65.3 MB`, `sha256=a2a7f9cb...`), `0` overlap vs `v28_clean_hard_*`; `v40` & `v44` (`60k`+`60k`) verified `100%` already represented in `v49_super380m_part2` / `v50_super380m_v44real` / `v51_tr_o4_part1` |
| `v1.1.5` Flywheel `entity_other_v1` Pack | `data_packs/entity_other_v1/{train,eval_sealed}.jsonl` | 4,380 / 502 | 7 disjoint train workflows; 3 sealed eval workflows (`repair_triage`, `invoice_matching`, `other_sink_demo01_sealed`); `v1.1.4` (`6bff1d3c`) reference baseline archived in `baseline_v114_receipt.json` (combined decisive-pair `38.33%`, H2 `seed=9115` macro `66.58%`) |
| Multi-Image Cross-Reference `box` Sealed Bench | `eval_harness/multi_image_box_sealed_v1/manifest_sealed_v1.jsonl` | 150 pairs | `120` present (`easy`/`hard_distractor`/`small_scale`) + `30` target-absent controls (`seed=20261201`), SHA-256 frozen; graded by `src/testforge/eval/multi_image_box_bench.py` |
| TypeSafe `/v1/systemone` Live Parity Suite | `scripts/verify_typesafe_parity.py` | 5 checks | Verified `5/5` HTTP `200` on `herb-proxy` (`aa07f08`): `jev-latest` alias + nested `criteria` + multimodal auto-routing (`herb-latest`/`jev-latest` -> `herb-omni`) |

## Primary Provenance Sources

- [tab_provenance.tex](../paper/generated/tab_provenance.tex)
- [build_assets.py](../paper/build_assets.py)
- [step_one_status.json](../box_data/step_one_status.json)
- [BENCH_SUBMISSION.md](../paper/BENCH_SUBMISSION.md)
- [MISSION.md](MISSION.md)
- [cf_proxy/README.md](../deploy/cf_proxy/README.md)
- [report.md](../runs/spark_nandi_minilm_ablation_20261129/report.md)
- `~/bucket/ablation_20261129/herb150m_v114_campaign_r2/v114_campaign/stage4_v114_release_report.json`
- `~/bucket/ablation_20261129/herb150m_v114_campaign_r2/qa_certification_v114/certification_report.json`
- `~/bucket/r1_vl_archive_20261130/verify_vl_v21_release.json`
- `~/bucket/r3_omni_archive_20261130/verify_omni_v21_release.json`
- `ericlewis/herb-*` and `ericlewis/tern-*` Hugging Face Hub model cards and commit logs
