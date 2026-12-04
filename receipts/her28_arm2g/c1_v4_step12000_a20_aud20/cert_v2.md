# Cert Suite v2 Baseline — `text_head_a20_aud_20` (`/dev/shm/eg2_eval/track1_c1_v4_step12000/soups/text_head_a20_aud_20`)

- **Timestamp:** `2026-12-04T00:41:48Z` | **Frozen `dev_cal_v2` Platt (`seed=20261209`, `120+30`):** `a=1.3709`, `b=1.5862`, `tau_dev_0fp=2.25010`, `tau_platt_p05=-1.15708`
- **`real_box_cert_v2` (`160+320`):**
  - Geometry-only: Raw Acc@50 `85.62%` (95% CI `[79.3%, 90.2%]`), Acc@75 `64.38%`, PointAcc `93.13%`, mIoU `0.7527`, AUROC `0.99944`, Absent FP@0.50 raw `10/320` (`CP95 UB=5.24%`)
  - Disjoint-dev frozen `tau_dev_0fp` (`0/30` dev FP): **gated_acc50 `85.00%`**, gated_point_acc `92.50%`, **absent_fp `6/320` (`1.87%`, `CP95 UB=3.67%`)**, pos_abstain `0.63%`
  - Disjoint-dev frozen `platt_p05`: gated_acc50 `85.00%`, absent_fp `15/320` (`4.69%`, `CP95 UB=7.13%`), ECE `0.02219 -> 0.03047`, Brier `0.01786 -> 0.02600`
- **`multi_image_box_cert_v2` (`200+200`):** Raw Acc@50 `97.50%`, PointAcc `97.50%`, mIoU `0.7759`, AUROC `0.99070`, Absent FP@0.50 raw `8/200` | `tau_dev_0fp` gated_acc50 `38.50%`, absent_fp `0/200` (`CP95 UB=1.49%`) | `platt_p05` gated_acc50 `92.50%`, absent_fp `9/200`
- **Combined Box (`360+520`):** Absent FP@0.50 raw `18/520` (`CP95 UB=5.09%`) | `tau_dev_0fp` gated_acc50 `59.17%`, absent_fp `6/520` (`1.15%`, `CP95 UB=2.27%`), pos_abstain `34.44%` | `platt_p05` gated_acc50 `89.17%`, absent_fp `24/520` (`CP95 UB=6.43%`)
- **`realworld_multimodal_v2` (`160` paired):** Real `61.88%` (95% CI `[54.1%, 69.0%]`) vs Blank `33.75%` (Lift `+28.12pp`, Flip `55.6%`) vs Swap `31.87%` (Lift `+30.01pp`, SwapFlip `64.4%`)

| Source Benchmark | N | Real Acc (95% CI) | Blank Acc | Lift (pp) | Flip Rate |
|---|---:|---:|---:|---:|---:|
| `chartqa_val` | 40 | 62.5% `[47.0,75.8]` | 32.5% | +30.0pp | 47.5% |
| `mme_tail` | 40 | 75.0% `[59.8,85.8]` | 42.5% | +32.5pp | 62.5% |
| `mmstar_tail` | 40 | 40.0% `[26.4,55.4]` | 25.0% | +15.0pp | 60.0% |
| `textvqa_val` | 40 | 70.0% `[54.6,81.9]` | 35.0% | +35.0pp | 52.5% |

## Apples-to-Apples Comparison: Live `herb-omni-v3` vs EG2 Phase 1 Arm 2 (`full_unified`)

| Panel & Metric | Live `herb-omni-v3` | EG2 Phase 1 Arm 2 (`full_unified`) | Delta (EG2 - Prod) |
|---|---:|---:|---:|
| `real_box_cert_v2` Raw Acc@50 (`160`) | 73.12% | 85.62% | +12.50pp |
| `real_box_cert_v2` PointAcc / mIoU | 90.00% / 0.6117 | 93.13% / 0.7527 | +3.13pp / +0.1410 |
| `real_box_cert_v2` AUROC | 0.97623 | 0.99944 | +0.02321 |
| `real_box_cert_v2` Absent FP@0.50 Raw (`k/320`) | 54/320 (16.88%) | 10/320 (3.12%) | -13.75pp |
| `real_box_cert_v2` `tau_dev_0fp` Gated Acc@50 | 71.88% | 85.00% | +13.12pp |
| `real_box_cert_v2` `tau_dev_0fp` Absent FP (`k/320`, UB) | 55/320 (17.19%) | 6/320 (1.87%, UB 3.67%) | -15.32pp |
| `multi_image_box_cert_v2` Raw Acc@50 (`200`) | 72.50% | 97.50% | +25.00pp |
| `multi_image_box_cert_v2` AUROC | 0.93188 | 0.99070 | +0.05882 |
| `multi_image_box_cert_v2` `tau_dev_0fp` Gated Acc@50 / FP | 59.50% / 16/200 | 38.50% / 0/200 | -21.00pp |
| Combined Box (`360+520`) `tau_dev_0fp` Gated Acc@50 / FP | 65.00% / 71/520 (13.65%) | 59.17% / 6/520 (1.15%, UB 2.27%) | -5.83pp |
| `realworld_multimodal_v2` Real / Blank (`160`) | 45.62% / 46.25% (-0.63pp) | 61.88% / 33.75% (+28.12pp) | +16.26pp |
| `realworld_multimodal_v2` Blank Flip Rate | 36.2% | 55.6% | +19.4pp |
