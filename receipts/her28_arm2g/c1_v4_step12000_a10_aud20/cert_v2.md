# Cert Suite v2 Baseline — `text_head_a10_aud_20` (`/dev/shm/eg2_eval/track1_c1_v4_step12000/soups/text_head_a10_aud_20`)

- **Timestamp:** `2026-12-04T00:18:49Z` | **Frozen `dev_cal_v2` Platt (`seed=20261209`, `120+30`):** `a=1.3427`, `b=1.6553`, `tau_dev_0fp=2.21885`, `tau_platt_p05=-1.23287`
- **`real_box_cert_v2` (`160+320`):**
  - Geometry-only: Raw Acc@50 `83.75%` (95% CI `[77.2%, 88.7%]`), Acc@75 `58.75%`, PointAcc `92.50%`, mIoU `0.7297`, AUROC `0.99892`, Absent FP@0.50 raw `16/320` (`CP95 UB=7.50%`)
  - Disjoint-dev frozen `tau_dev_0fp` (`0/30` dev FP): **gated_acc50 `83.13%`**, gated_point_acc `91.87%`, **absent_fp `6/320` (`1.87%`, `CP95 UB=3.67%`)**, pos_abstain `0.63%`
  - Disjoint-dev frozen `platt_p05`: gated_acc50 `83.13%`, absent_fp `20/320` (`6.25%`, `CP95 UB=8.95%`), ECE `0.03175 -> 0.04241`, Brier `0.02581 -> 0.03749`
- **`multi_image_box_cert_v2` (`200+200`):** Raw Acc@50 `97.00%`, PointAcc `97.50%`, mIoU `0.7726`, AUROC `0.98960`, Absent FP@0.50 raw `8/200` | `tau_dev_0fp` gated_acc50 `42.00%`, absent_fp `0/200` (`CP95 UB=1.49%`) | `platt_p05` gated_acc50 `92.50%`, absent_fp `10/200`
- **Combined Box (`360+520`):** Absent FP@0.50 raw `24/520` (`CP95 UB=6.43%`) | `tau_dev_0fp` gated_acc50 `60.28%`, absent_fp `6/520` (`1.15%`, `CP95 UB=2.27%`), pos_abstain `32.50%` | `platt_p05` gated_acc50 `88.33%`, absent_fp `30/520` (`CP95 UB=7.74%`)
- **`realworld_multimodal_v2` (`160` paired):** Real `63.12%` (95% CI `[55.4%, 70.2%]`) vs Blank `32.50%` (Lift `+30.62pp`, Flip `56.9%`) vs Swap `32.50%` (Lift `+30.62pp`, SwapFlip `61.9%`)

| Source Benchmark | N | Real Acc (95% CI) | Blank Acc | Lift (pp) | Flip Rate |
|---|---:|---:|---:|---:|---:|
| `chartqa_val` | 40 | 62.5% `[47.0,75.8]` | 32.5% | +30.0pp | 50.0% |
| `mme_tail` | 40 | 77.5% `[62.5,87.7]` | 42.5% | +35.0pp | 65.0% |
| `mmstar_tail` | 40 | 42.5% `[28.5,57.8]` | 20.0% | +22.5pp | 60.0% |
| `textvqa_val` | 40 | 70.0% `[54.6,81.9]` | 35.0% | +35.0pp | 52.5% |

## Apples-to-Apples Comparison: Live `herb-omni-v3` vs EG2 Phase 1 Arm 2 (`full_unified`)

| Panel & Metric | Live `herb-omni-v3` | EG2 Phase 1 Arm 2 (`full_unified`) | Delta (EG2 - Prod) |
|---|---:|---:|---:|
| `real_box_cert_v2` Raw Acc@50 (`160`) | 73.12% | 83.75% | +10.63pp |
| `real_box_cert_v2` PointAcc / mIoU | 90.00% / 0.6117 | 92.50% / 0.7297 | +2.50pp / +0.1180 |
| `real_box_cert_v2` AUROC | 0.97623 | 0.99892 | +0.02269 |
| `real_box_cert_v2` Absent FP@0.50 Raw (`k/320`) | 54/320 (16.88%) | 16/320 (5.00%) | -11.88pp |
| `real_box_cert_v2` `tau_dev_0fp` Gated Acc@50 | 71.88% | 83.13% | +11.25pp |
| `real_box_cert_v2` `tau_dev_0fp` Absent FP (`k/320`, UB) | 55/320 (17.19%) | 6/320 (1.87%, UB 3.67%) | -15.32pp |
| `multi_image_box_cert_v2` Raw Acc@50 (`200`) | 72.50% | 97.00% | +24.50pp |
| `multi_image_box_cert_v2` AUROC | 0.93188 | 0.98960 | +0.05772 |
| `multi_image_box_cert_v2` `tau_dev_0fp` Gated Acc@50 / FP | 59.50% / 16/200 | 42.00% / 0/200 | -17.50pp |
| Combined Box (`360+520`) `tau_dev_0fp` Gated Acc@50 / FP | 65.00% / 71/520 (13.65%) | 60.28% / 6/520 (1.15%, UB 2.27%) | -4.72pp |
| `realworld_multimodal_v2` Real / Blank (`160`) | 45.62% / 46.25% (-0.63pp) | 63.12% / 32.50% (+30.62pp) | +17.50pp |
| `realworld_multimodal_v2` Blank Flip Rate | 36.2% | 56.9% | +20.6pp |
