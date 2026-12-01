# External Benchmark Scorecard (Auto-Rendered)

> **Reproducible Artifact:** Generated automatically by `scripts/render_benchmark_scorecard.py` directly from verified `~/bucket/` JSON receipts. Do not hand-edit.

## 1. Multi-Image Cross-Reference `box` (`multi_image_box_sealed_v1`, 150 pairs)

| Model / Variant | Params / Size | Acc@50 | Acc@75 | PointAcc | mIoU | Absent FP (30 absent) | Source Receipt |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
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

- *Pending `ablation_20261129/herb150m_cluster_e_di435_campaign/di03_full_o1_winner/scored/`*

## 8. `Cloudflare/clairic-flash` (9B) vs Herb System One


| Model | Paradigm | Params | Accuracy | p50 (ms) | p95 (ms) | Output Tokens | Cost / 1M Reqs | Source |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `Cloudflare/clairic-flash` (9B `xgrammar`) | Autoregressive (`xgrammar`) | `9B` (`1.0x`) | 65.89% | 16796.62 | 17235.03 | `214.8` | $3732.58 | `clairic_flash_foil_20261201.json` |
| **`Herb-150M`** (System One) | System One (0-tok) | `150M` (`60x smaller`) | 42.94% | 8.54 | 134.10 | `0` | $1.90 | `herb150m_v114/scores.json + blossom_router_and_span_premerged_receipt.json` |
| **`Herb-Omni`** (System One) | System One (0-tok) | `340M` (`26.5x smaller`) | 36.36% | — | — | `0` | — | `live_realworld_demo_pre_wave25.json` |

> **Params:** `60x smaller` · **p50 Speedup:** `1966.8x` · **Cost Reduction:** `1966.8x` · **Herb `output_tokens`:** `0` (vs autoregressive `N`)
