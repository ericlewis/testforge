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
| `ericlewis/herb-150m` (`v1.1.4` `6bff1d3c`) | *running on `bliss`* | *pending* | — | — | — | `decision_index_submissions/herb150m_v114/scores.json` |

## 4. `vllm-sr/router-signal-suite` Zero-Shot Holdout Receipts

- *Pending `eval_harness/router_signal_suite_v114.json` (currently executing on `bubbles`).*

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
