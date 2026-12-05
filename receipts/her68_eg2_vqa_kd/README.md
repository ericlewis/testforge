# EG2-Omni Wave 1 Qwen4-35B-A3B 25K VQA KD vs Same-Source Gold-Only Comparator

Paired controlled comparison starting from raw `arm_2g_modulewise` (`vision/audio/omni_cal_a/b = [0, 0, 0]`) across **3 matched snapshots**:
- **Base (`arm_2g_modulewise`):** Untrained initialization baseline (before Wave 1 VQA pass).
- **Arm A (`Gold-Only Comparator`):** `stage2_1_pcgrad_contrastive`, `--kd-beta 0.0 --no-wclip`, `600` matched steps (`seed=20261205`).
- **Arm B (`Bundled Qwen4-35B-A3B KD + W-Clip`):** Identical matched CLI with `--kd-beta 0.70 --kd-tau 1.6 --wclip`, `600` matched steps (`seed=20261205`).

> [!IMPORTANT]
> **Methodological & Scope Disclosures:**
> - **Bundled Intervention Framing:** Arm B bundles Born-Again Qwen4-35B-A3B KL distillation (`--kd-beta 0.70 --kd-tau 1.6`) together with `--wclip`; W-Clip and teacher soft targets are **not** isolated separately in this 2-arm comparison.
> - **`cert_suite_v2_confirm` Untouched:** Never downloaded, inspected, or scored. Only non-confirm eval splits + `eval_firewall` preflight (`gate_pass: true`, `24,999 / 24,999` Qwen4 VQA rows admitted with `0` holdout collisions) and disjoint `eval_cal` calibration (`0 / 8,757` overlap) were touched.
> - **`fixed-1k` Incomplete Screen Tag (`panel_scope: incomplete_screen_not_official_di`):** All Decision Index 0.3 figures come from the matched `1,000`-row `fixed-1k.jsonl.gz` screen (`7,739` fields, `6,619` eligible calibration subquestions).
> - **Disjoint Text Calibration Verdict (`calibrate_eg2.py`):** On both Arm A and Arm B (`n=2,445` fit / `24,890` OOD val across 6 text OOD splits), `calibrate_eg2.py` triggered strict `REJECTED_KEEP_RAW` / `REJECTED_KEEP_RAW` (`split_regressions: ['public_core_val']` / `['public_core_val']`), so `herb_eg2_config.json` retained inherited `arm_2g_modulewise` `cal_a/b` for `calibrate=True` scoring (`fixed1k_calibrated`), while `fixed1k_raw` reports strictly `[0,0,0]` uncalibrated probabilities (when evaluated).

## 1. Held-Out Vision QA: `realworld_multimodal_v2` (`n = 160`)

| Metric | Base (`arm_2g_modulewise`) | Arm A (`Gold-Only`) | Arm B (`Bundled KD+W-Clip`) | Δ (`Arm A -> Arm B`) |
| --- | ---: | ---: | ---: | ---: |
| **Real Image Acc** | 0.6250 | 0.5500 | 0.6000 | **+5.00 pp** |
| Blank / Swap Acc | 0.3125 / 0.3125 | 0.3563 / 0.3875 | 0.3750 / 0.4000 | +1.87 pp / +1.25 pp |
| Real − Blank Lift (pp) | 31.25 | 19.38 | 22.50 | +3.12 |
| Real − Swap Lift (pp) | 31.25 | 16.25 | 20.00 | +3.75 |
| Blank / Swap Flip Rate | 0.5813 / 0.6438 | 0.5188 / 0.4938 | 0.5188 / 0.5625 | +0.0000 / +0.0687 |
| `ECE` | 0.10616 | 0.20948 | 0.19528 | -0.01420 |
| `Brier` | 0.52172 | 0.57952 | 0.56311 | -0.01641 |
| `NLL` | 0.94281 | 1.07112 | 1.15089 | +0.07977 |

### 1.1 Per-Benchmark `realworld_multimodal_v2` Breakdown (`n = 40` each)

| Benchmark | Base Acc (Brier / NLL) | Arm A Acc (Brier / NLL) | Arm B Acc (Brier / NLL) | Δ Acc (`Arm A -> Arm B`) |
| --- | ---: | ---: | ---: | ---: |
| `chartqa_val` | 0.6000 (0.512 / 0.963) | 0.6250 (0.476 / 0.839) | 0.6750 (0.382 / 0.654) | +5.00 pp |
| `mme_tail` | 0.7750 (0.380 / 0.616) | 0.6500 (0.585 / 1.021) | 0.7000 (0.531 / 1.090) | +5.00 pp |
| `mmstar_tail` | 0.4250 (0.773 / 1.399) | 0.2750 (0.774 / 1.406) | 0.3500 (0.836 / 1.701) | +7.50 pp |
| `textvqa_val` | 0.7000 (0.422 / 0.793) | 0.6500 (0.483 / 1.019) | 0.6750 (0.503 / 1.158) | +2.50 pp |

## 2. Held-Out Box Grounding & Audio Regression Check

### 2.1 `Photo Box` (`real_box_cert_v2`, `160` present + `320` absent) & `Multi-Image Box` (`multi_image_box_cert_v2`, `200 + 200`)

| Benchmark / Metric | Base (`arm_2g`) | Arm A (`Gold-Only`) | Arm B (`Bundled KD+W-Clip`) | Δ (`Arm A -> Arm B`) |
| --- | ---: | ---: | ---: | ---: |
| **Photo Box Raw `Acc@50`** | 0.8562 | 0.9000 | 0.8875 | -1.25 pp |
| Photo Box Raw `Point Acc` / `mIoU` | 0.9250 / 0.7412 | 0.9500 / 0.7824 | 0.9563 / 0.7845 | +0.63 pp / +0.0021 |
| Photo Box `AUROC` / Raw Absent FP | 0.9991 / 0.0406 | 0.9996 / 0.0156 | 0.9997 / 0.0312 | +0.0001 / +1.56 pp |
| Photo Box `tau_dev_0fp_frozen` Gated `Acc@50` (FP / CP95 UB) | 0.8500 (5/320, 0.03257) | 0.8688 (0/320, 0.00932) | 0.8875 (3/320, 0.02405) | +1.87 pp |
| **Multi-Image Box Raw `Acc@50`** | 0.9750 | 0.9700 | 0.9850 | +1.50 pp |
| Multi-Image Box Raw `Point Acc` / `mIoU` | 0.9750 / 0.7750 | 0.9750 / 0.7680 | 0.9900 / 0.7871 | +1.50 pp / +0.0191 |
| Multi-Image Box `AUROC` / Raw Absent FP | 0.9901 / 0.0400 | 0.9745 / 0.0600 | 0.9687 / 0.0700 | -0.0058 / +1.00 pp |
| Multi-Image Box `tau_dev_0fp_frozen` Gated `Acc@50` (FP / CP95 UB) | 0.3900 (0/200, 0.01487) | 0.5250 (2/200, 0.03114) | 0.5100 (7/200, 0.06473) | -1.50 pp |

### 2.2 `audio_decision_sealed_v1` (`n = 240`, `--freeze-box-and-audio`)

| Metric | Base (`arm_2g`) | Arm A (`Gold-Only`) | Arm B (`Bundled KD+W-Clip`) | Δ (`Arm A -> Arm B`) |
| --- | ---: | ---: | ---: | ---: |
| **Real Audio Acc** | 0.88333 | 0.87917 | 0.88750 | **+0.83 pp** |
| Silence Acc / Lift (pp) | 0.3875 / 49.58 | 0.4042 / 47.50 | 0.4042 / 48.33 | +0.00 pp / +0.83 |
| `ECE` / `NLL` | 0.04807 / 0.30390 | 0.11170 / 0.66250 | 0.09448 / 0.51026 | -0.01722 / -0.15224 |

### 2.3 Audio Family Breakdown (`audio_decision_sealed_v1`)

| Audio Family | Base (`arm_2g`) | Arm A (`Gold-Only`) | Arm B (`Bundled KD+W-Clip`) | Δ (`Arm A -> Arm B`) |
| --- | ---: | ---: | ---: | ---: |
| `acoustic_signal` | 0.8333 | 0.9500 | 0.9000 | -5.00 pp |
| `av_congruence` | 0.7667 | 0.6167 | 0.6667 | +5.00 pp |
| `prosody_intent` | 0.9333 | 1.0000 | 0.9833 | -1.67 pp |
| `temporal_order` | 1.0000 | 0.9500 | 1.0000 | +5.00 pp |

## 3. Text `fixed-1k` (`1,000` Rows / `7,739` Fields) & Disjoint `eval_cal` OOD Calibration

| Metric (`calibrate=True`, inherited `cal_a/b`) | Base (`arm_2g`) | Arm A (`Gold-Only`) | Arm B (`Bundled KD+W-Clip`) | Δ (`Arm A -> Arm B`) |
| --- | ---: | ---: | ---: | ---: |
| **`decision_index` (`incomplete_screen`)** | 15.54 | 9.65 | 10.73 | +1.08 |
| `raw_index` / `breadth_skill` | 24.70 / 14.28 | 20.82 / 9.07 | 21.56 / 9.60 | +0.74 / +0.53 |
| English Weighted Skill % (`1k` screen) | 23.10% | 16.29% | 16.81% | +0.52 pp |
| `micro_field_accuracy` / `macro_row_score` | 0.7263 / 0.4477 | 0.7056 / 0.4038 | 0.7116 / 0.4020 | +0.60 pp / -0.18 pp |
| **Non-ACOS Micro / Macro (`3,149` fields)** | 0.3414 / 0.4281 | 0.3036 / 0.3913 | 0.3033 / 0.3764 | -0.03 pp / -1.49 pp |
| ACOS Micro / Macro (`4,590` fields) | 0.9904 / 0.6795 | 0.9815 / 0.5513 | 0.9917 / 0.7051 | +1.02 pp / +15.38 pp |
| Primitive: `choice` (`n=7,613`) | 0.73598 | 0.71444 | 0.72022 | +0.58 pp |
| Primitive: `noul` (`n=126`) | 0.13492 | 0.16667 | 0.18254 | +1.59 pp |
| Subquestion `ECE` / `Brier` / `NLL` (`n=6,619`) | 0.02442 / 0.18619 / 0.36682 | 0.03374 / 0.21499 / 0.42246 | 0.03654 / 0.20518 / 0.40986 | +0.00280 / -0.00981 / -0.01260 |

### 3.1 Headline Text Benchmarks (`fixed-1k`)

| Benchmark | Base (`arm_2g`) | Arm A (`Gold-Only`) | Arm B (`Bundled KD+W-Clip`) | Δ (`Arm A -> Arm B`) |
| --- | ---: | ---: | ---: | ---: |
| `BFCL` (case_exact_accuracy) | 0.4737 | 0.4211 | 0.4211 | +0.00 pp |
| `GSM8K` (accuracy) | 0.1667 | 0.1944 | 0.1944 | +0.00 pp |
| `HomeAppliance` (case_exact_accuracy) | 0.0000 | 0.0000 | 0.0000 | +0.00 pp |
| `MMLU-Pro` (accuracy) | 0.0556 | 0.1111 | 0.1111 | +0.00 pp |
| `RouterBench` (router_quality) | 0.5987 | 0.4474 | 0.5395 | +9.21 pp |
| `When2Call` (accuracy) | 0.7222 | 0.3333 | 0.5000 | +16.67 pp |

### 3.2 Strictly Uncalibrated `fixed-1k` (`calibrate=False`, `[0,0,0]`)

- **Subquestion `ECE` / `Brier` / `NLL`:** Base `0.04895 / 0.19770 / 0.40358` vs Arm A `0.03617 / 0.21864 / 0.44707` vs Arm B `0.04655 / 0.21232 / 0.44653` (DI `15.54` vs `9.65` vs `10.73`).

### 3.3 Disjoint `eval_cal` OOD Summary (`n = 24,890`, `0 / 8,757` Blocked Overlap)

- **Arm A (`REJECTED_KEEP_RAW`, split regression `['public_core_val']`):** Raw OOD `acc=0.53041`, `NLL=1.07864`, `Brier=0.53984`, `ECE=0.11588`.
- **Arm B (`REJECTED_KEEP_RAW`, split regression `['public_core_val']`):** Raw OOD `acc=0.54705`, `NLL=1.06864`, `Brier=0.52818`, `ECE=0.10743`.

## 4. Training Config, Vast Spend Ledger & Provenance

- **Matched Steps & Samples/Arm:** `600` optimizer steps (`grad_accum=1`, `--batch-text 4 --batch-vision 4`, `2,400` text + `2,400` vision Qwen4 examples per arm, `seed=20261205`, `--freeze-box-and-audio --grad-checkpoint --pcgrad`). Arm A wall time: `3910.97s`; Arm B wall time: `3887.63s`.
- **Broken Startup Contract (`64223299`):** Immediately aborted (`ghcr.io` unauthorized image pull) and destroyed; Vast invoice storage charge `$0.002` (pre-campaign `$39.41` -> `$39.40`).
- **Compute Contract (`64223884`):** `1x A100-SXM4-40GB` (`$0.7267/hr` incl. `120 GB` disk), started `2026-12-05T10:14:26Z`, destroyed `2026-12-05T13:36:28Z` (`3.3672 hr`, `8m32s` ahead of `2026-12-05T13:45:00Z` hard reaper). Vast invoice lines for `64223884`: GPU `$2.309` + storage `$0.112` + download `$0.020` + upload `$0.013` = **`$2.454`**. Total campaign invoice (`64223299` + `64223884`) = **`$2.456`** (strictly under `$3.00` cap).
- **Post-Destroy Fleet Check:** `vast_fleet.py status` = **`$0.00/hr`** (`No Vast.ai instances found`; concurrent sibling runs `64231613 (destroyed 13:23Z), 64231390, 64239522` also completed/destroyed).
- **Account-Wide `vastai show user` Credit Delta (incl. `+$200.00` top-up at `11:01Z`):** Adjusted baseline `$239.4058` (`$39.4058 + $200.00`) -> post-destroy `$215.7475` (`account_delta = $23.6583` shared concurrently across `64223884` and sibling H100/B200/A100 instances).

## 5. Honest Decision & Regression Assessment

- **Causal `Arm A -> Arm B` Bundled `KD + W-Clip` Lift:** Relative to matched Gold-Only `Arm A`, `Arm B` gains **`+5.00 pp`** on `realworld_multimodal_v2` (`0.6000` vs `0.5500`; gains across all 4 splits: `chartqa_val +5.00 pp`, `mme_tail +5.00 pp`, `mmstar_tail +7.50 pp`, `textvqa_val +2.50 pp`), **`+1.08 DI`** on `fixed-1k` (`10.73` vs `9.65`), **`+0.83 pp`** on `audio_decision_sealed_v1` (`0.88750` vs `0.87917`), and **`+1.50 pp`** on Multi-Image Box raw `Acc@50` (`0.9850` vs `0.9700`).
- **Honest Regressions vs `Base arm_2g_modulewise` (Hold Promotion):** Relative to untrained `Base arm_2g_modulewise`, both 600-step VQA-stage runs improve `chartqa_val` (`0.6000 -> 0.6750` Arm B), `Photo Box` (`0.8562 -> 0.8875` Arm B / `0.9000` Arm A), `Audio Sealed` (`0.88333 -> 0.88750` Arm B), and `fixed-1k noul` (`0.13492 -> 0.18254` Arm B), **but regress** overall `fixed-1k` DI (`15.54 -> 10.73` Arm B / `9.65` Arm A; `non-ACOS` micro `0.3414 -> 0.3033 / 0.3036`), overall `realworld_multimodal_v2` (`0.6250 -> 0.6000 / 0.5500`; RW-V2 NLL `0.9428 -> 1.1509 / 1.0711`), `Audio Sealed` ECE (`0.04807 -> 0.09448 / 0.11170`), and `Multi-Image Box` frozen `tau_dev_0fp` absent FP (`0/200 -> 7/200` Arm B / `2/200` Arm A). Do **not** promote raw 600-step checkpoints without higher text/replay weight or WiSE-FT souping against `arm_2g_modulewise`.
