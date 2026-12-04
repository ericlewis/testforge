# Cert Suite v2 Baseline — `c1_v4_final_12648_raw` (`/dev/shm/eg2_eval/ckpts/c1_v4_final_12648`)

- **Timestamp:** `2026-12-04T01:05:25Z` | **Frozen `dev_cal_v2` Platt (`seed=20261209`, `120+30`):** `a=3.0653`, `b=4.9151`, `tau_dev_0fp=-1.05459`, `tau_platt_p05=-1.60350`
- **`real_box_cert_v2` (`160+320`):**
  - Geometry-only: Raw Acc@50 `78.75%` (95% CI `[71.8%, 84.4%]`), Acc@75 `51.25%`, PointAcc `93.13%`, mIoU `0.6898`, AUROC `0.99630`, Absent FP@0.50 raw `16/320` (`CP95 UB=7.50%`)
  - Disjoint-dev frozen `tau_dev_0fp` (`0/30` dev FP): **gated_acc50 `77.50%`**, gated_point_acc `91.25%`, **absent_fp `25/320` (`7.81%`, `CP95 UB=10.74%`)**, pos_abstain `1.87%`
  - Disjoint-dev frozen `platt_p05`: gated_acc50 `77.50%`, absent_fp `28/320` (`8.75%`, `CP95 UB=11.80%`), ECE `0.02860 -> 0.05867`, Brier `0.03132 -> 0.05713`
- **`multi_image_box_cert_v2` (`200+200`):** Raw Acc@50 `91.00%`, PointAcc `94.50%`, mIoU `0.6864`, AUROC `0.95801`, Absent FP@0.50 raw `5/200` | `tau_dev_0fp` gated_acc50 `85.50%`, absent_fp `20/200` (`CP95 UB=14.20%`) | `platt_p05` gated_acc50 `86.50%`, absent_fp `31/200`
- **Combined Box (`360+520`):** Absent FP@0.50 raw `21/520` (`CP95 UB=5.76%`) | `tau_dev_0fp` gated_acc50 `81.94%`, absent_fp `45/520` (`8.65%`, `CP95 UB=10.96%`), pos_abstain `5.56%` | `platt_p05` gated_acc50 `82.50%`, absent_fp `59/520` (`CP95 UB=13.90%`)
- **`realworld_multimodal_v2` (`160` paired):** Real `60.00%` (95% CI `[52.3%, 67.3%]`) vs Blank `32.50%` (Lift `+27.50pp`, Flip `53.1%`) vs Swap `31.87%` (Lift `+28.12pp`, SwapFlip `59.4%`)

| Source Benchmark | N | Real Acc (95% CI) | Blank Acc | Lift (pp) | Flip Rate |
|---|---:|---:|---:|---:|---:|
| `chartqa_val` | 40 | 55.0% `[39.8,69.3]` | 30.0% | +25.0pp | 45.0% |
| `mme_tail` | 40 | 75.0% `[59.8,85.8]` | 40.0% | +35.0pp | 55.0% |
| `mmstar_tail` | 40 | 37.5% `[24.2,53.0]` | 25.0% | +12.5pp | 57.5% |
| `textvqa_val` | 40 | 72.5% `[57.2,83.9]` | 35.0% | +37.5pp | 55.0% |

## Apples-to-Apples Comparison: Live `herb-omni-v3` vs EG2 Phase 1 Arm 2 (`full_unified`)

| Panel & Metric | Live `herb-omni-v3` | EG2 Phase 1 Arm 2 (`full_unified`) | Delta (EG2 - Prod) |
|---|---:|---:|---:|
| `real_box_cert_v2` Raw Acc@50 (`160`) | 73.12% | 78.75% | +5.63pp |
| `real_box_cert_v2` PointAcc / mIoU | 90.00% / 0.6117 | 93.13% / 0.6898 | +3.13pp / +0.0781 |
| `real_box_cert_v2` AUROC | 0.97623 | 0.99630 | +0.02007 |
| `real_box_cert_v2` Absent FP@0.50 Raw (`k/320`) | 54/320 (16.88%) | 16/320 (5.00%) | -11.88pp |
| `real_box_cert_v2` `tau_dev_0fp` Gated Acc@50 | 71.88% | 77.50% | +5.62pp |
| `real_box_cert_v2` `tau_dev_0fp` Absent FP (`k/320`, UB) | 55/320 (17.19%) | 25/320 (7.81%, UB 10.74%) | -9.38pp |
| `multi_image_box_cert_v2` Raw Acc@50 (`200`) | 72.50% | 91.00% | +18.50pp |
| `multi_image_box_cert_v2` AUROC | 0.93188 | 0.95801 | +0.02613 |
| `multi_image_box_cert_v2` `tau_dev_0fp` Gated Acc@50 / FP | 59.50% / 16/200 | 85.50% / 20/200 | +26.00pp |
| Combined Box (`360+520`) `tau_dev_0fp` Gated Acc@50 / FP | 65.00% / 71/520 (13.65%) | 81.94% / 45/520 (8.65%, UB 10.96%) | +16.94pp |
| `realworld_multimodal_v2` Real / Blank (`160`) | 45.62% / 46.25% (-0.63pp) | 60.00% / 32.50% (+27.50pp) | +14.38pp |
| `realworld_multimodal_v2` Blank Flip Rate | 36.2% | 53.1% | +16.9pp |
