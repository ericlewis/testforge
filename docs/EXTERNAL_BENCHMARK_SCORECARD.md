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
