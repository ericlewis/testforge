# Cert Suite v2 Baseline — `text_head_a20_aud_20` (`/dev/shm/eg2_eval/track1_c1_v4_final_12648/soups/text_head_a20_aud_20`)

- **Timestamp:** `2026-12-04T00:53:53Z` | **Frozen `dev_cal_v2` Platt (`seed=20261209`, `120+30`):** `a=1.3666`, `b=1.5996`, `tau_dev_0fp=2.23448`, `tau_platt_p05=-1.17050`
- **`real_box_cert_v2` (`160+320`):**
  - Geometry-only: Raw Acc@50 `85.62%` (95% CI `[79.3%, 90.2%]`), Acc@75 `65.00%`, PointAcc `93.13%`, mIoU `0.7527`, AUROC `0.99939`, Absent FP@0.50 raw `10/320` (`CP95 UB=5.24%`)
  - Disjoint-dev frozen `tau_dev_0fp` (`0/30` dev FP): **gated_acc50 `85.00%`**, gated_point_acc `92.50%`, **absent_fp `6/320` (`1.87%`, `CP95 UB=3.67%`)**, pos_abstain `0.63%`
  - Disjoint-dev frozen `platt_p05`: gated_acc50 `85.00%`, absent_fp `16/320` (`5.00%`, `CP95 UB=7.50%`), ECE `0.02395 -> 0.03151`, Brier `0.01821 -> 0.02710`
- **`multi_image_box_cert_v2` (`200+200`):** Raw Acc@50 `97.50%`, PointAcc `97.50%`, mIoU `0.7759`, AUROC `0.99067`, Absent FP@0.50 raw `8/200` | `tau_dev_0fp` gated_acc50 `41.50%`, absent_fp `0/200` (`CP95 UB=1.49%`) | `platt_p05` gated_acc50 `92.50%`, absent_fp `9/200`
- **Combined Box (`360+520`):** Absent FP@0.50 raw `18/520` (`CP95 UB=5.09%`) | `tau_dev_0fp` gated_acc50 `60.83%`, absent_fp `6/520` (`1.15%`, `CP95 UB=2.27%`), pos_abstain `32.78%` | `platt_p05` gated_acc50 `89.17%`, absent_fp `25/520` (`CP95 UB=6.65%`)
- **`realworld_multimodal_v2` (`160` paired):** Real `61.88%` (95% CI `[54.1%, 69.0%]`) vs Blank `33.75%` (Lift `+28.12pp`, Flip `55.0%`) vs Swap `31.25%` (Lift `+30.63pp`, SwapFlip `64.4%`)

| Source Benchmark | N | Real Acc (95% CI) | Blank Acc | Lift (pp) | Flip Rate |
|---|---:|---:|---:|---:|---:|
| `chartqa_val` | 40 | 60.0% `[44.6,73.7]` | 35.0% | +25.0pp | 47.5% |
| `mme_tail` | 40 | 75.0% `[59.8,85.8]` | 42.5% | +32.5pp | 62.5% |
| `mmstar_tail` | 40 | 40.0% `[26.4,55.4]` | 22.5% | +17.5pp | 57.5% |
| `textvqa_val` | 40 | 72.5% `[57.2,83.9]` | 35.0% | +37.5pp | 52.5% |

## Apples-to-Apples Comparison: Live `herb-omni-v3` vs EG2 Phase 1 Arm 2 (`full_unified`)

| Panel & Metric | Live `herb-omni-v3` | EG2 Phase 1 Arm 2 (`full_unified`) | Delta (EG2 - Prod) |
|---|---:|---:|---:|
| `real_box_cert_v2` Raw Acc@50 (`160`) | 73.12% | 85.62% | +12.50pp |
| `real_box_cert_v2` PointAcc / mIoU | 90.00% / 0.6117 | 93.13% / 0.7527 | +3.13pp / +0.1410 |
| `real_box_cert_v2` AUROC | 0.97623 | 0.99939 | +0.02316 |
| `real_box_cert_v2` Absent FP@0.50 Raw (`k/320`) | 54/320 (16.88%) | 10/320 (3.12%) | -13.75pp |
| `real_box_cert_v2` `tau_dev_0fp` Gated Acc@50 | 71.88% | 85.00% | +13.12pp |
| `real_box_cert_v2` `tau_dev_0fp` Absent FP (`k/320`, UB) | 55/320 (17.19%) | 6/320 (1.87%, UB 3.67%) | -15.32pp |
| `multi_image_box_cert_v2` Raw Acc@50 (`200`) | 72.50% | 97.50% | +25.00pp |
| `multi_image_box_cert_v2` AUROC | 0.93188 | 0.99067 | +0.05879 |
| `multi_image_box_cert_v2` `tau_dev_0fp` Gated Acc@50 / FP | 59.50% / 16/200 | 41.50% / 0/200 | -18.00pp |
| Combined Box (`360+520`) `tau_dev_0fp` Gated Acc@50 / FP | 65.00% / 71/520 (13.65%) | 60.83% / 6/520 (1.15%, UB 2.27%) | -4.17pp |
| `realworld_multimodal_v2` Real / Blank (`160`) | 45.62% / 46.25% (-0.63pp) | 61.88% / 33.75% (+28.12pp) | +16.26pp |
| `realworld_multimodal_v2` Blank Flip Rate | 36.2% | 55.0% | +18.8pp |
