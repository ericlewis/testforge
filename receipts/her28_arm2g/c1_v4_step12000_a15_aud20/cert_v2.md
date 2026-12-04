# Cert Suite v2 Baseline — `text_head_a15_aud_20` (`/dev/shm/eg2_eval/track1_c1_v4_step12000/soups/text_head_a15_aud_20`)

- **Timestamp:** `2026-12-04T00:30:17Z` | **Frozen `dev_cal_v2` Platt (`seed=20261209`, `120+30`):** `a=1.3785`, `b=1.6030`, `tau_dev_0fp=2.23448`, `tau_platt_p05=-1.16287`
- **`real_box_cert_v2` (`160+320`):**
  - Geometry-only: Raw Acc@50 `85.62%` (95% CI `[79.3%, 90.2%]`), Acc@75 `62.50%`, PointAcc `93.13%`, mIoU `0.7434`, AUROC `0.99914`, Absent FP@0.50 raw `14/320` (`CP95 UB=6.75%`)
  - Disjoint-dev frozen `tau_dev_0fp` (`0/30` dev FP): **gated_acc50 `85.00%`**, gated_point_acc `92.50%`, **absent_fp `5/320` (`1.56%`, `CP95 UB=3.26%`)**, pos_abstain `0.63%`
  - Disjoint-dev frozen `platt_p05`: gated_acc50 `85.00%`, absent_fp `17/320` (`5.31%`, `CP95 UB=7.86%`), ECE `0.02762 -> 0.03912`, Brier `0.02132 -> 0.03311`
- **`multi_image_box_cert_v2` (`200+200`):** Raw Acc@50 `97.50%`, PointAcc `97.50%`, mIoU `0.7750`, AUROC `0.98989`, Absent FP@0.50 raw `8/200` | `tau_dev_0fp` gated_acc50 `40.00%`, absent_fp `0/200` (`CP95 UB=1.49%`) | `platt_p05` gated_acc50 `93.00%`, absent_fp `9/200`
- **Combined Box (`360+520`):** Absent FP@0.50 raw `22/520` (`CP95 UB=5.99%`) | `tau_dev_0fp` gated_acc50 `60.00%`, absent_fp `5/520` (`0.96%`, `CP95 UB=2.01%`), pos_abstain `33.61%` | `platt_p05` gated_acc50 `89.44%`, absent_fp `26/520` (`CP95 UB=6.87%`)
- **`realworld_multimodal_v2` (`160` paired):** Real `61.25%` (95% CI `[53.5%, 68.5%]`) vs Blank `32.50%` (Lift `+28.75pp`, Flip `56.9%`) vs Swap `30.00%` (Lift `+31.25pp`, SwapFlip `65.0%`)

| Source Benchmark | N | Real Acc (95% CI) | Blank Acc | Lift (pp) | Flip Rate |
|---|---:|---:|---:|---:|---:|
| `chartqa_val` | 40 | 60.0% `[44.6,73.7]` | 32.5% | +27.5pp | 50.0% |
| `mme_tail` | 40 | 75.0% `[59.8,85.8]` | 42.5% | +32.5pp | 62.5% |
| `mmstar_tail` | 40 | 40.0% `[26.4,55.4]` | 20.0% | +20.0pp | 62.5% |
| `textvqa_val` | 40 | 70.0% `[54.6,81.9]` | 35.0% | +35.0pp | 52.5% |

## Apples-to-Apples Comparison: Live `herb-omni-v3` vs EG2 Phase 1 Arm 2 (`full_unified`)

| Panel & Metric | Live `herb-omni-v3` | EG2 Phase 1 Arm 2 (`full_unified`) | Delta (EG2 - Prod) |
|---|---:|---:|---:|
| `real_box_cert_v2` Raw Acc@50 (`160`) | 73.12% | 85.62% | +12.50pp |
| `real_box_cert_v2` PointAcc / mIoU | 90.00% / 0.6117 | 93.13% / 0.7434 | +3.13pp / +0.1317 |
| `real_box_cert_v2` AUROC | 0.97623 | 0.99914 | +0.02291 |
| `real_box_cert_v2` Absent FP@0.50 Raw (`k/320`) | 54/320 (16.88%) | 14/320 (4.38%) | -12.50pp |
| `real_box_cert_v2` `tau_dev_0fp` Gated Acc@50 | 71.88% | 85.00% | +13.12pp |
| `real_box_cert_v2` `tau_dev_0fp` Absent FP (`k/320`, UB) | 55/320 (17.19%) | 5/320 (1.56%, UB 3.26%) | -15.63pp |
| `multi_image_box_cert_v2` Raw Acc@50 (`200`) | 72.50% | 97.50% | +25.00pp |
| `multi_image_box_cert_v2` AUROC | 0.93188 | 0.98989 | +0.05801 |
| `multi_image_box_cert_v2` `tau_dev_0fp` Gated Acc@50 / FP | 59.50% / 16/200 | 40.00% / 0/200 | -19.50pp |
| Combined Box (`360+520`) `tau_dev_0fp` Gated Acc@50 / FP | 65.00% / 71/520 (13.65%) | 60.00% / 5/520 (0.96%, UB 2.01%) | -5.00pp |
| `realworld_multimodal_v2` Real / Blank (`160`) | 45.62% / 46.25% (-0.63pp) | 61.25% / 32.50% (+28.75pp) | +15.63pp |
| `realworld_multimodal_v2` Blank Flip Rate | 36.2% | 56.9% | +20.6pp |
