# Cert Suite v2 Baseline — `text_head_a15_aud_20` (`/dev/shm/eg2_eval/track1_c1_v4_final_12648/soups/text_head_a15_aud_20`)

- **Timestamp:** `2026-12-04T00:42:00Z` | **Frozen `dev_cal_v2` Platt (`seed=20261209`, `120+30`):** `a=1.3831`, `b=1.5908`, `tau_dev_0fp=2.23448`, `tau_platt_p05=-1.15018`
- **`real_box_cert_v2` (`160+320`):**
  - Geometry-only: Raw Acc@50 `85.62%` (95% CI `[79.3%, 90.2%]`), Acc@75 `61.88%`, PointAcc `93.13%`, mIoU `0.7440`, AUROC `0.99911`, Absent FP@0.50 raw `14/320` (`CP95 UB=6.75%`)
  - Disjoint-dev frozen `tau_dev_0fp` (`0/30` dev FP): **gated_acc50 `85.00%`**, gated_point_acc `92.50%`, **absent_fp `5/320` (`1.56%`, `CP95 UB=3.26%`)**, pos_abstain `0.63%`
  - Disjoint-dev frozen `platt_p05`: gated_acc50 `85.00%`, absent_fp `17/320` (`5.31%`, `CP95 UB=7.86%`), ECE `0.02835 -> 0.03925`, Brier `0.02175 -> 0.03323`
- **`multi_image_box_cert_v2` (`200+200`):** Raw Acc@50 `97.50%`, PointAcc `97.50%`, mIoU `0.7752`, AUROC `0.99023`, Absent FP@0.50 raw `8/200` | `tau_dev_0fp` gated_acc50 `40.50%`, absent_fp `0/200` (`CP95 UB=1.49%`) | `platt_p05` gated_acc50 `93.00%`, absent_fp `9/200`
- **Combined Box (`360+520`):** Absent FP@0.50 raw `22/520` (`CP95 UB=5.99%`) | `tau_dev_0fp` gated_acc50 `60.28%`, absent_fp `5/520` (`0.96%`, `CP95 UB=2.01%`), pos_abstain `33.33%` | `platt_p05` gated_acc50 `89.44%`, absent_fp `26/520` (`CP95 UB=6.87%`)
- **`realworld_multimodal_v2` (`160` paired):** Real `61.88%` (95% CI `[54.1%, 69.0%]`) vs Blank `31.87%` (Lift `+30.00pp`, Flip `56.2%`) vs Swap `31.87%` (Lift `+30.01pp`, SwapFlip `64.4%`)

| Source Benchmark | N | Real Acc (95% CI) | Blank Acc | Lift (pp) | Flip Rate |
|---|---:|---:|---:|---:|---:|
| `chartqa_val` | 40 | 60.0% `[44.6,73.7]` | 32.5% | +27.5pp | 50.0% |
| `mme_tail` | 40 | 77.5% `[62.5,87.7]` | 42.5% | +35.0pp | 65.0% |
| `mmstar_tail` | 40 | 42.5% `[28.5,57.8]` | 17.5% | +25.0pp | 60.0% |
| `textvqa_val` | 40 | 67.5% `[52.0,79.9]` | 35.0% | +32.5pp | 50.0% |

## Apples-to-Apples Comparison: Live `herb-omni-v3` vs EG2 Phase 1 Arm 2 (`full_unified`)

| Panel & Metric | Live `herb-omni-v3` | EG2 Phase 1 Arm 2 (`full_unified`) | Delta (EG2 - Prod) |
|---|---:|---:|---:|
| `real_box_cert_v2` Raw Acc@50 (`160`) | 73.12% | 85.62% | +12.50pp |
| `real_box_cert_v2` PointAcc / mIoU | 90.00% / 0.6117 | 93.13% / 0.7440 | +3.13pp / +0.1323 |
| `real_box_cert_v2` AUROC | 0.97623 | 0.99911 | +0.02288 |
| `real_box_cert_v2` Absent FP@0.50 Raw (`k/320`) | 54/320 (16.88%) | 14/320 (4.38%) | -12.50pp |
| `real_box_cert_v2` `tau_dev_0fp` Gated Acc@50 | 71.88% | 85.00% | +13.12pp |
| `real_box_cert_v2` `tau_dev_0fp` Absent FP (`k/320`, UB) | 55/320 (17.19%) | 5/320 (1.56%, UB 3.26%) | -15.63pp |
| `multi_image_box_cert_v2` Raw Acc@50 (`200`) | 72.50% | 97.50% | +25.00pp |
| `multi_image_box_cert_v2` AUROC | 0.93188 | 0.99023 | +0.05835 |
| `multi_image_box_cert_v2` `tau_dev_0fp` Gated Acc@50 / FP | 59.50% / 16/200 | 40.50% / 0/200 | -19.00pp |
| Combined Box (`360+520`) `tau_dev_0fp` Gated Acc@50 / FP | 65.00% / 71/520 (13.65%) | 60.28% / 5/520 (0.96%, UB 2.01%) | -4.72pp |
| `realworld_multimodal_v2` Real / Blank (`160`) | 45.62% / 46.25% (-0.63pp) | 61.88% / 31.87% (+30.00pp) | +16.26pp |
| `realworld_multimodal_v2` Blank Flip Rate | 36.2% | 56.2% | +20.0pp |
