# Cert Suite v2 Baseline — `traj3_a15_aud20` (`/dev/shm/eg2_eval/arm_2g_traj_eval/soups/traj3_a15_aud20`)

- **Timestamp:** `2026-12-04T00:34:10Z` | **Frozen `dev_cal_v2` Platt (`seed=20261209`, `120+30`):** `a=1.3837`, `b=1.6016`, `tau_dev_0fp=2.21885`, `tau_platt_p05=-1.15749`
- **`real_box_cert_v2` (`160+320`):**
  - Geometry-only: Raw Acc@50 `86.25%` (95% CI `[80.1%, 90.7%]`), Acc@75 `61.25%`, PointAcc `92.50%`, mIoU `0.7421`, AUROC `0.99916`, Absent FP@0.50 raw `14/320` (`CP95 UB=6.75%`)
  - Disjoint-dev frozen `tau_dev_0fp` (`0/30` dev FP): **gated_acc50 `85.62%`**, gated_point_acc `91.87%`, **absent_fp `5/320` (`1.56%`, `CP95 UB=3.26%`)**, pos_abstain `0.63%`
  - Disjoint-dev frozen `platt_p05`: gated_acc50 `85.62%`, absent_fp `17/320` (`5.31%`, `CP95 UB=7.86%`), ECE `0.02758 -> 0.03807`, Brier `0.02130 -> 0.03287`
- **`multi_image_box_cert_v2` (`200+200`):** Raw Acc@50 `97.50%`, PointAcc `97.50%`, mIoU `0.7747`, AUROC `0.98979`, Absent FP@0.50 raw `8/200` | `tau_dev_0fp` gated_acc50 `43.00%`, absent_fp `0/200` (`CP95 UB=1.49%`) | `platt_p05` gated_acc50 `92.50%`, absent_fp `9/200`
- **Combined Box (`360+520`):** Absent FP@0.50 raw `22/520` (`CP95 UB=5.99%`) | `tau_dev_0fp` gated_acc50 `61.94%`, absent_fp `5/520` (`0.96%`, `CP95 UB=2.01%`), pos_abstain `31.94%` | `platt_p05` gated_acc50 `89.44%`, absent_fp `26/520` (`CP95 UB=6.87%`)
- **`realworld_multimodal_v2` (`160` paired):** Real `62.50%` (95% CI `[54.8%, 69.6%]`) vs Blank `32.50%` (Lift `+30.00pp`, Flip `56.2%`) vs Swap `31.87%` (Lift `+30.63pp`, SwapFlip `63.1%`)

| Source Benchmark | N | Real Acc (95% CI) | Blank Acc | Lift (pp) | Flip Rate |
|---|---:|---:|---:|---:|---:|
| `chartqa_val` | 40 | 62.5% `[47.0,75.8]` | 32.5% | +30.0pp | 50.0% |
| `mme_tail` | 40 | 75.0% `[59.8,85.8]` | 42.5% | +32.5pp | 62.5% |
| `mmstar_tail` | 40 | 42.5% `[28.5,57.8]` | 20.0% | +22.5pp | 60.0% |
| `textvqa_val` | 40 | 70.0% `[54.6,81.9]` | 35.0% | +35.0pp | 52.5% |

## Apples-to-Apples Comparison: Live `herb-omni-v3` vs EG2 Phase 1 Arm 2 (`full_unified`)

| Panel & Metric | Live `herb-omni-v3` | EG2 Phase 1 Arm 2 (`full_unified`) | Delta (EG2 - Prod) |
|---|---:|---:|---:|
| `real_box_cert_v2` Raw Acc@50 (`160`) | 73.12% | 86.25% | +13.13pp |
| `real_box_cert_v2` PointAcc / mIoU | 90.00% / 0.6117 | 92.50% / 0.7421 | +2.50pp / +0.1304 |
| `real_box_cert_v2` AUROC | 0.97623 | 0.99916 | +0.02293 |
| `real_box_cert_v2` Absent FP@0.50 Raw (`k/320`) | 54/320 (16.88%) | 14/320 (4.38%) | -12.50pp |
| `real_box_cert_v2` `tau_dev_0fp` Gated Acc@50 | 71.88% | 85.62% | +13.74pp |
| `real_box_cert_v2` `tau_dev_0fp` Absent FP (`k/320`, UB) | 55/320 (17.19%) | 5/320 (1.56%, UB 3.26%) | -15.63pp |
| `multi_image_box_cert_v2` Raw Acc@50 (`200`) | 72.50% | 97.50% | +25.00pp |
| `multi_image_box_cert_v2` AUROC | 0.93188 | 0.98979 | +0.05791 |
| `multi_image_box_cert_v2` `tau_dev_0fp` Gated Acc@50 / FP | 59.50% / 16/200 | 43.00% / 0/200 | -16.50pp |
| Combined Box (`360+520`) `tau_dev_0fp` Gated Acc@50 / FP | 65.00% / 71/520 (13.65%) | 61.94% / 5/520 (0.96%, UB 2.01%) | -3.06pp |
| `realworld_multimodal_v2` Real / Blank (`160`) | 45.62% / 46.25% (-0.63pp) | 62.50% / 32.50% (+30.00pp) | +16.88pp |
| `realworld_multimodal_v2` Blank Flip Rate | 36.2% | 56.2% | +20.0pp |
