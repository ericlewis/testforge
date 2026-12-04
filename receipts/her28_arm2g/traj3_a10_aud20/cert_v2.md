# Cert Suite v2 Baseline — `traj3_a10_aud20` (`/dev/shm/eg2_eval/arm_2g_traj_eval/soups/traj3_a10_aud20`)

- **Timestamp:** `2026-12-04T00:57:10Z` | **Frozen `dev_cal_v2` Platt (`seed=20261209`, `120+30`):** `a=1.3417`, `b=1.6864`, `tau_dev_0fp=2.21885`, `tau_platt_p05=-1.25684`
- **`real_box_cert_v2` (`160+320`):**
  - Geometry-only: Raw Acc@50 `84.38%` (95% CI `[78.0%, 89.2%]`), Acc@75 `58.13%`, PointAcc `92.50%`, mIoU `0.7305`, AUROC `0.99893`, Absent FP@0.50 raw `15/320` (`CP95 UB=7.13%`)
  - Disjoint-dev frozen `tau_dev_0fp` (`0/30` dev FP): **gated_acc50 `83.75%`**, gated_point_acc `91.87%`, **absent_fp `5/320` (`1.56%`, `CP95 UB=3.26%`)**, pos_abstain `0.63%`
  - Disjoint-dev frozen `platt_p05`: gated_acc50 `83.75%`, absent_fp `19/320` (`5.94%`, `CP95 UB=8.59%`), ECE `0.02973 -> 0.04014`, Brier `0.02411 -> 0.03538`
- **`multi_image_box_cert_v2` (`200+200`):** Raw Acc@50 `97.00%`, PointAcc `97.50%`, mIoU `0.7725`, AUROC `0.98926`, Absent FP@0.50 raw `8/200` | `tau_dev_0fp` gated_acc50 `42.00%`, absent_fp `0/200` (`CP95 UB=1.49%`) | `platt_p05` gated_acc50 `92.50%`, absent_fp `10/200`
- **Combined Box (`360+520`):** Absent FP@0.50 raw `23/520` (`CP95 UB=6.21%`) | `tau_dev_0fp` gated_acc50 `60.56%`, absent_fp `5/520` (`0.96%`, `CP95 UB=2.01%`), pos_abstain `32.50%` | `platt_p05` gated_acc50 `88.61%`, absent_fp `29/520` (`CP95 UB=7.53%`)
- **`realworld_multimodal_v2` (`160` paired):** Real `63.12%` (95% CI `[55.4%, 70.2%]`) vs Blank `32.50%` (Lift `+30.62pp`, Flip `56.2%`) vs Swap `33.75%` (Lift `+29.37pp`, SwapFlip `61.9%`)

| Source Benchmark | N | Real Acc (95% CI) | Blank Acc | Lift (pp) | Flip Rate |
|---|---:|---:|---:|---:|---:|
| `chartqa_val` | 40 | 62.5% `[47.0,75.8]` | 32.5% | +30.0pp | 45.0% |
| `mme_tail` | 40 | 77.5% `[62.5,87.7]` | 42.5% | +35.0pp | 65.0% |
| `mmstar_tail` | 40 | 42.5% `[28.5,57.8]` | 20.0% | +22.5pp | 62.5% |
| `textvqa_val` | 40 | 70.0% `[54.6,81.9]` | 35.0% | +35.0pp | 52.5% |

## Apples-to-Apples Comparison: Live `herb-omni-v3` vs EG2 Phase 1 Arm 2 (`full_unified`)

| Panel & Metric | Live `herb-omni-v3` | EG2 Phase 1 Arm 2 (`full_unified`) | Delta (EG2 - Prod) |
|---|---:|---:|---:|
| `real_box_cert_v2` Raw Acc@50 (`160`) | 73.12% | 84.38% | +11.26pp |
| `real_box_cert_v2` PointAcc / mIoU | 90.00% / 0.6117 | 92.50% / 0.7305 | +2.50pp / +0.1188 |
| `real_box_cert_v2` AUROC | 0.97623 | 0.99893 | +0.02270 |
| `real_box_cert_v2` Absent FP@0.50 Raw (`k/320`) | 54/320 (16.88%) | 15/320 (4.69%) | -12.19pp |
| `real_box_cert_v2` `tau_dev_0fp` Gated Acc@50 | 71.88% | 83.75% | +11.87pp |
| `real_box_cert_v2` `tau_dev_0fp` Absent FP (`k/320`, UB) | 55/320 (17.19%) | 5/320 (1.56%, UB 3.26%) | -15.63pp |
| `multi_image_box_cert_v2` Raw Acc@50 (`200`) | 72.50% | 97.00% | +24.50pp |
| `multi_image_box_cert_v2` AUROC | 0.93188 | 0.98926 | +0.05738 |
| `multi_image_box_cert_v2` `tau_dev_0fp` Gated Acc@50 / FP | 59.50% / 16/200 | 42.00% / 0/200 | -17.50pp |
| Combined Box (`360+520`) `tau_dev_0fp` Gated Acc@50 / FP | 65.00% / 71/520 (13.65%) | 60.56% / 5/520 (0.96%, UB 2.01%) | -4.44pp |
| `realworld_multimodal_v2` Real / Blank (`160`) | 45.62% / 46.25% (-0.63pp) | 63.12% / 32.50% (+30.62pp) | +17.50pp |
| `realworld_multimodal_v2` Blank Flip Rate | 36.2% | 56.2% | +20.0pp |
