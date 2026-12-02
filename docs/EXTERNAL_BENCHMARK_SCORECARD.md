# External Benchmark Scorecard (Auto-Rendered)

> **Reproducible Artifact:** Generated automatically by `scripts/render_benchmark_scorecard.py` directly from verified `~/bucket/` JSON receipts. Do not hand-edit.

## 1. Multi-Image Cross-Reference `box` (`multi_image_box_sealed_v1`, 150 pairs)

| Model / Variant | Params / Size | Acc@50 | Acc@75 | PointAcc | mIoU | Absent FP (30 absent) | Source Receipt |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **Herb-Omni v3 RC1 Live Rust HTTP (`044bdd2`, `SEALED150`, `GO`)** | `herb-serve` Rust (`0.0019–0.0027` text diff) | **70.00%** | — | — | **0.5976** | **0.00%** | `herb_omni_v3_rc1_rust_parity_044bdd2_20261202.json` |
| **Herb-Omni v3 RC1 Live Rust HTTP (`044bdd2`, blind `REAL200`, `GO`)** | `herb-serve` Rust (Vision `+27.3pp`, Audio `87.5% @ 12.4ms`) | **64.00%** | — | — | **0.5484** | **10.00%** | `herb_omni_v3_rc1_rust_parity_044bdd2_20261202.json` |
| **Herb `SpatialBoxHeadV3` + `box_lora` (`51c1318`, `SEALED150`, `GO`)** | `14.8 MB` LoRA (`0.0` drift) | **70.00%** | — | **91.67%** | **0.5915** | **6.67%** | `box_adaptive_51c1318_qa_cert_20261202.json` |
| **Herb `SpatialBoxHeadV3` + `box_lora` (`51c1318`, blind `REAL200`, `GO`)** | `14.8 MB` LoRA (`0.0` drift) | **66.67%** (`16.7×`) | **30.00%** | — | **0.5582** (`3.03×`) | **10.00%** | `box_adaptive_51c1318_qa_cert_20261202.json` |
| **Herb `SpatialBoxHead v2.5` (Rust-spec)** | `117K` (`459 KB`) | **—** | **—** | **—** | **—** | — | `pilot2_report.json` |
| Herb `SpatialBoxHead v2.5` (full adapter) | adapter | — | — | — | — | — | `pilot2_report.json` |
| Herb-Omni v2.1 prod baseline (`zs_a_prod_single`) | `343.4M` | 0.83% | 0.83% | 3.33% | 0.0548 | 3.33% | `pilot2_report.json` |
| `vllm-sr/vela3-fast-vision` (competitor) | `1.48B` (`5.72 GB`) | 6.67% | — | 15.83% | 0.0741 | 93.33% | `vela3_head_to_head_20261201.json` |

## 2. Text Decision Head-to-Head (`entity_other_v1` `n=502` & `H2a seed=9115` `n=1,200`)

| Model | Params | `entity_other_v1` Overall | `invoice_matching` | `repair_triage` | `other_sink` | `H2a seed=9115` Macro | Source Receipt |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `vllm-sr/vela3-fast` (competitor) | `380M` | 75.30% | 56.67% | 92.50% | 90.91% | 51.83% | `vela3_head_to_head_20261201.json` |

## 3. Official Decision Index 0.3 Kit Receipts (`apolinario/decision-index`)

| Model / Revision | Complete | Public DI 0.3 | Raw | Breadth | Completed Rows | Source Receipt |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| `ericlewis/herb-150m` (`v1.1.4` `6bff1d3c`, `o1`) | `True` | **42.94** | 57.20 | 38.56 | `140,178` | `decision_index_submissions/herb150m_v114/scores.json` |
| `v1.1.5 wise_a50` (`o1`, Cluster C) | `True` | **42.75** | 57.05 | 38.52 | `140,178` | `omni_v3_wave2_8gpu_campaign/di03_full_o1_wise_a50/scored/scores.json` |
| `Cluster D ba_wisea50_f0_s1000` (`o1`) | `True` | **42.50** | 56.81 | 38.22 | `140,178` | `herb150m_cross_basin_kd_campaign/di03_full_o1_winner/scored/scores.json` |
| `Cluster D ba_wisea50_f0_s1000` (`o4`) | `True` | **42.81** | 57.00 | 38.59 | `140,178` | `herb150m_cross_basin_kd_campaign/di03_full_o4_winner/scored/scores.json` |
| `Cluster E di435 winner` (`o1`) | `True` | **42.80** | 57.07 | 38.36 | `140,178` | `herb150m_cluster_e_di435_campaign/di03_full_o1_winner/scored/scores.json` |
| `Cluster E di435 winner` (`o4`) | `True` | **43.06** | 57.24 | 38.82 | `140,178` | `herb150m_cluster_e_di435_campaign/di03_full_o4_winner/scored/scores.json` |
| **`Herb-380M Cluster H` (`soup_ch_380m_noul_repaired`, `o1`)** | `True` | **45.45** | 58.94 | 42.14 | `140,178` | `eval_harness/herb380m_cluster_h_repaired_di03_o1/scores.json` |
| **`Herb-380M v3 Cluster L` (`soup_h380_v3_top3_wise95`, `o1`)** | `True` | **47.92** | 61.26 | 44.48 | `140,603` | `research/herb_380m_v3_campaign/di03_full_o1_winner/summary.json` |
| **`Herb-380M v3 Cluster L` (`soup_h380_v3_top3_wise95`, `o4`)** | `True` | **48.64** | 61.77 | 45.17 | `140,603` | `research/herb_380m_v3_campaign/di03_full_o4_winner/summary.json` |
| `Herb-150M <- 380M v3 KD` (`wise_hid20_w35`, `o1`, archived) | `True` | **42.67** | 56.94 | 38.41 | `140,603` | `research/herb_150m_from_380m_v3_kd_warm_campaign/di03_full_o1_winner/summary.json` |
| `Herb-150M <- 380M v3 KD` (`wise_hid20_w35`, `o4`, archived) | `True` | **42.81** | 57.04 | 38.67 | `140,603` | `research/herb_150m_from_380m_v3_kd_warm_campaign/di03_full_o4_winner/summary.json` |

## 4. `vllm-sr/router-signal-suite` Zero-Shot Holdout Receipts (`41` `hold-*` splits, `herb-150m v1.1.4`)

| Signal | Splits | Herb-150M Zero-Shot | `+ router_lora` (16.9 MB) | Decision-1.0-Route-0.6B | Vela 2.0 | Zero-Shot Wins vs 0.6B |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `domain` | 5 | 0.4904 | **0.6018** | 0.6515 | 0.6350 | 0/5 |
| `fact_check` | 4 | 0.8095 | **0.9280** | 0.9123 | 0.8644 | 0/4 |
| `feedback` | 1 | 0.5020 | **0.2134** | 0.3520 | 0.3100 | 1/1 |
| `hallucination` | 4 | 0.7332 | **0.7723** | 0.7436 | 0.7132 | 2/4 |
| `hazard` | 4 | 0.6445 | **0.8169** | 0.9021 | 0.8520 | 0/4 |
| `jailbreak` | 6 | 0.8412 | **0.8264** | 0.8215 | 0.8167 | 3/6 |
| `modality` | 5 | 0.8497 | **0.9404** | 0.9408 | 0.6503 | 1/5 |
| `pii` | 3 | 0.8710 | **0.9505** | 0.9360 | 0.8920 | 1/3 |
| `safety` | 7 | 0.8208 | **0.8472** | 0.8415 | 0.8367 | 2/7 |
| `tool_need` | 2 | 0.9377 | **0.9245** | 0.9046 | — | 2/2 |

## 5. Multimodal `v2.1.1` OOD Calibration Cross-Grade (`mm_v211_ood_crossgrade.json`)

| Model | Benchmark | `v2.1` Prod ECE | `v2.1.1` Staged ECE | ECE Reduction |
| :--- | :--- | :---: | :---: | :---: |
| `vl_bf16` | `mmstar_ood_vision_choice` | 0.0930 | **0.0505** | **1.84x** |
| `vl_fp8` | `mmstar_ood_vision_choice` | 0.0951 | **0.0585** | **1.62x** |
| `omni_bf16` | `mmstar_ood_vision_choice` | 0.1224 | **0.0800** | **1.53x** |
| `omni_bf16` | `adb_v0_full_audio` | 0.3220 | **0.1604** | **2.01x** |
| `omni_fp8` | `mmstar_ood_vision_choice` | 0.1224 | **0.0842** | **1.45x** |
| `omni_fp8` | `adb_v0_full_audio` | 0.3126 | **0.1524** | **2.05x** |

## 6. `Herb-150M v1.1.5` Pilot (`merge_c_dsbm6_w75_cal_receipt.json`)

| Candidate | `v11_val` Acc | `w2c_val` Acc | `sealed_160` Paired Δ | 95% CI | Behavior Gate | Sentinel Gate |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `merge_c_dsbm6_w75_cal` | 86.15% | 93.08% | **+12.50pp** | [+8.12pp, +17.50pp] | `True` | `3/7` |

## 7. Cluster E Post-Run DI 0.3 Per-Benchmark Diff (`o1` vs `v1.1.4`)

## DI 0.3 Diff Verdict: **NO-GO** (`42.94 -> 42.80`, `-0.14`)

### Area Deltas
| Area | Baseline | Candidate | Δ |
| :--- | :---: | :---: | :---: |
| `arts` | 31.31 | 31.20 | `-0.11` |
| `knowledge` | 14.18 | 13.89 | `-0.29` |
| `language` | 45.41 | 45.37 | `-0.04` |
| `retrieval` | 65.55 | 65.61 | `+0.06` |
| `tools` | 61.71 | 61.41 | `-0.30` |

### Top 8 Regressions (Target for Replay)
| ID | Dataset | Baseline | Candidate | Δ (pp) |
| :-: | :--- | :---: | :---: | :---: |
| `[25]` | GPQA Diamond | 31.12% | 28.06% | `-3.06pp` |
| `[3]` | API-Bank | 70.28% | 67.32% | `-2.95pp` |
| `[22]` | POP909-CL | 18.10% | 16.75% | `-1.35pp` |
| `[43]` | CRUXEval | 33.51% | 32.46% | `-1.05pp` |
| `[59]` | RAGTruth response-level hallucination | 66.54% | 65.70% | `-0.85pp` |
| `[62]` | When2Call MCQ | 82.75% | 82.06% | `-0.68pp` |
| `[30]` | GSM8K | 18.01% | 17.55% | `-0.45pp` |
| `[64]` | New Yorker caption matching | 59.66% | 59.28% | `-0.38pp` |

### Top 8 Gains
| ID | Dataset | Baseline | Candidate | Δ (pp) |
| :-: | :--- | :---: | :---: | :---: |
| `[9]` | Home appliance simulator | 15.91% | 18.18% | `+2.27pp` |
| `[10]` | SGD/SGD-X | 36.23% | 38.34% | `+2.11pp` |
| `[50]` | Habermas Machine | 42.78% | 43.68% | `+0.89pp` |
| `[45]` | HLE | 14.97% | 15.77% | `+0.80pp` |
| `[12]` | ANLI | 50.56% | 50.83% | `+0.28pp` |
| `[32]` | MuSR | 52.39% | 52.66% | `+0.27pp` |
| `[1]` | BFCL | 89.85% | 90.08% | `+0.24pp` |
| `[24]` | MMLU | 38.54% | 38.75% | `+0.21pp` |

### Cluster E (`o4`) vs `v1.1.4`

## DI 0.3 Diff Verdict: **GO** (`42.94 -> 43.06`, `+0.12`)

### Area Deltas
| Area | Baseline | Candidate | Δ |
| :--- | :---: | :---: | :---: |
| `arts` | 31.31 | 31.26 | `-0.05` |
| `knowledge` | 14.18 | 14.75 | `+0.57` |
| `language` | 45.41 | 45.26 | `-0.15` |
| `retrieval` | 65.55 | 65.63 | `+0.08` |
| `tools` | 61.71 | 61.73 | `+0.02` |

### Top 8 Regressions (Target for Replay)
| ID | Dataset | Baseline | Candidate | Δ (pp) |
| :-: | :--- | :---: | :---: | :---: |
| `[3]` | API-Bank | 70.28% | 68.11% | `-2.17pp` |
| `[22]` | POP909-CL | 18.10% | 16.10% | `-2.00pp` |
| `[43]` | CRUXEval | 33.51% | 31.58% | `-1.93pp` |
| `[59]` | RAGTruth response-level hallucination | 66.54% | 65.70% | `-0.85pp` |
| `[21]` | Humicroedit | 65.49% | 64.69% | `-0.80pp` |
| `[39]` | FinEntity | 77.30% | 76.58% | `-0.71pp` |
| `[5]` | CLINC150+OOS | 89.60% | 89.34% | `-0.26pp` |
| `[38]` | ACOS | 48.84% | 48.72% | `-0.13pp` |

### Top 8 Gains
| ID | Dataset | Baseline | Candidate | Δ (pp) |
| :-: | :--- | :---: | :---: | :---: |
| `[9]` | Home appliance simulator | 15.91% | 18.18% | `+2.27pp` |
| `[10]` | SGD/SGD-X | 36.23% | 38.08% | `+1.84pp` |
| `[32]` | MuSR | 52.39% | 53.72% | `+1.33pp` |
| `[64]` | New Yorker caption matching | 59.66% | 60.80% | `+1.14pp` |
| `[26]` | ARC-Easy | 67.13% | 68.06% | `+0.93pp` |
| `[29]` | HellaSwag | 66.88% | 67.53% | `+0.65pp` |
| `[58]` | BBH fixed-option tasks | 56.80% | 57.44% | `+0.64pp` |
| `[27]` | ARC-Challenge | 50.68% | 51.28% | `+0.60pp` |

## 8. `Cloudflare/clairic-flash` (9B) vs Herb System One


| Model | Paradigm | Params | 3-Mode Span F1 | DI 0.3 | p50 (ms) | p95 (ms) | Output Tokens | Cost / 1M Reqs | Source |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `Cloudflare/clairic-flash` (9B `xgrammar`) | Autoregressive (`xgrammar`) | `9B` (`1.0x`) | 65.89% | — | 16796.62 | 17235.03 | `214.8` | $3732.58 | `clairic_flash_foil_20261201.json` |
| **`Herb-150M`** (System One) | System One (0-tok) | `150M` (`60x smaller`) | 88.35% | 42.94 | 3.92 | 4.42 | `0` | $0.87 | `span_lora_v1 (pii/ner/hallucination) + live_l4_wave5_sub5ms_span_and_router_herb_sha_5909b25.json` |
| **`Herb-Omni`** (System One) | System One (0-tok) | `340M` (`26.5x smaller`) | 54.55% (Vision) | — | — | — | `0` | — | `w25_lora_r64_ince1200_hi256/realworld_demo_card.json` |

> **Params:** `60x smaller` · **3-Mode Span F1 Δ:** `+22.46 pp` · **Official DI 0.3:** `42.94` · **p50 Speedup:** `4284.9x` · **Cost Reduction:** `4284.9x` · **Herb `output_tokens`:** `0` (vs autoregressive `N`)

## 9. Phase 5B `Herb-380M` Cluster G Diagnostics (`di_fixed1k`, `n=1,000`)

| Candidate / Regime | `di_fixed1k` | Finding |
| :--- | :---: | :--- |
| Run 1 Single Broad Karpo KD (`lr=1.5e-5`) | **41.21** | Broad single-shard baseline (reference) |
| `h380_full_lr20_p25_s1` (`58`-shard `sqrt(N)`) | **36.19** | `sqrt(N)` micro-shard dilution vs `41.21` |
| `h380_stage1_head_only` (frozen `soup_X2`) | 34.58 | Stage-1 head-only floor (`arcC 18.50%`) |
| `h380_comm_*` + `soup_H380_comm` (`6` narrow shards) | 11.33–12.23 | Narrow `commercial_clean` collapse (`arcC 0.00%`) |

## 10. Cluster H `Herb-380M` (`soup_ch_380m_noul_repaired`) DI 0.3 Per-Benchmark Diff (`o1` vs `v1.1.4`)

## DI 0.3 Diff Verdict: **GO** (`42.94 -> 45.45`, `+2.51`)

### Area Deltas
| Area | Baseline | Candidate | Δ |
| :--- | :---: | :---: | :---: |
| `arts` | 31.31 | 35.46 | `+4.15` |
| `knowledge` | 14.18 | 19.92 | `+5.74` |
| `language` | 45.41 | 44.81 | `-0.60` |
| `retrieval` | 65.55 | 64.56 | `-0.99` |
| `tools` | 61.71 | 66.96 | `+5.25` |

### Top 8 Regressions (Target for Replay)
| ID | Dataset | Baseline | Candidate | Δ (pp) |
| :-: | :--- | :---: | :---: | :---: |
| `[59]` | RAGTruth response-level hallucination | 66.54% | 29.86% | `-36.68pp` |
| `[3]` | API-Bank | 70.28% | 60.04% | `-10.24pp` |
| `[10]` | SGD/SGD-X | 36.23% | 26.72% | `-9.51pp` |
| `[62]` | When2Call MCQ | 82.75% | 75.88% | `-6.87pp` |
| `[31]` | ChessBench | 22.42% | 16.74% | `-5.68pp` |
| `[23]` | cfcolor | 58.64% | 53.12% | `-5.52pp` |
| `[1]` | BFCL | 89.85% | 84.47% | `-5.37pp` |
| `[56]` | PhishNChips phishing decisions | 92.65% | 87.35% | `-5.30pp` |

### Top 8 Gains
| ID | Dataset | Baseline | Candidate | Δ (pp) |
| :-: | :--- | :---: | :---: | :---: |
| `[9]` | Home appliance simulator | 15.91% | 72.73% | `+56.82pp` |
| `[22]` | POP909-CL | 18.10% | 32.80% | `+14.70pp` |
| `[44]` | CLadder | 55.06% | 69.18% | `+14.12pp` |
| `[30]` | GSM8K | 18.01% | 30.82% | `+12.81pp` |
| `[20]` | BPoMP | 79.14% | 89.82% | `+10.68pp` |
| `[39]` | FinEntity | 77.30% | 86.67% | `+9.37pp` |
| `[33]` | SATA-Bench | 12.06% | 19.45% | `+7.39pp` |
| `[42]` | NLI4CT | 58.68% | 65.99% | `+7.31pp` |

## 11. Live Certified `span_evidence_v5` (`ericlewis/herb-150m@2a4b4ee`, `span_eval_sealed_v1` `n=40`)

| Adapter Mode | Exact Span F1 | Soft IoU@50 F1 | Abstention AUROC | Absent FP Rate | Contract Violations | Source Receipt |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **`span_evidence` (`v5`, live L4 `3.51–3.68 ms`)** | **0.9123** | **0.9123** | **1.0000** | **0.00%** | `0` | `eval_harness/span_evidence_v5_sealed_grade_20261201.json` |
