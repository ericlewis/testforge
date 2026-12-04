# HER-28 (`arm_2g_modulewise`) Scorecard, Matched 2×2 Controls & Pre-Release Caveats

> [!IMPORTANT]
> **Candidate Role (`Omni` Candidate Only — NOT a `herb-150m` Replacement):** `arm_2g_modulewise` (`21.54` on the `1,000`-row `fixed-1k` text screen vs matched `herb-150m` `42.61`) is evaluated strictly as a **multimodal Omni candidate**, **NOT** a replacement for `herb-150m`. All `fixed-1k` DI numbers below have `panel_scope: incomplete_screen_not_official_di` (`completed=1000 / 109759` scoreable rows) and are **screen summaries, not official DI 0.3 scores**.

## 1. Matched `herb-150m` Baseline on Exact `suite-0.3` `fixed-1k` Screen (`incomplete_screen_not_official_di`)
- **Model:** `ericlewis/herb-150m` (`33590c4daff703b2774b86b01f0047e78827613f`) | **`fixed-1k` Screen DI:** **`42.61`** (`raw=54.41`, `completed=1000`, `complete=false`, English weighted skill `41.17%` across `42` benchmarks, median latency `105.0 ms`).

## 2. Evangeline 2×2 Matched Paired Table (`step12000` vs `final_12648`, Raw vs `text_head_a15_aud_20`) & Trajectory Winner
| Arm | `fixed-1k` Screen DI (`incomplete_screen_not_official_di`) | En Skill | Photo Raw50 | Photo @0.0 (FP/320) | Photo @2.1876 (FP/320) | MIB Raw50 | MIB @0.0 (FP/200) | MIB @2.1876 (FP/200) | RW Real (Blank/Swap Lift) | Audio Real (Lift) | Sealed o1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| c1_v4_step12000 (raw) | 22.73 | 23.51% | 79.37% | 78.12% (16/320) | 75.00% (5/320) | 91.00% | 71.00% (5/200) | 0.00% (0/200) | 60.00% (+28.1/+26.9pp) | 86.25% (+43.3pp) | 60.00% |
| c1_v4_step12000 + a15_aud20 | 21.64 | 22.89% | 85.62% | 85.00% (14/320) | 85.00% (5/320) | 97.50% | 90.50% (8/200) | 47.00% (0/200) | 61.25% (+28.8/+31.2pp) | 88.75% (+50.0pp) | 55.60% |
| c1_v4_step12000 + a10_aud20 | 22.29 | 23.65% | 83.75% | 83.12% (16/320) | 83.12% (6/320) | 97.00% | 90.50% (8/200) | 46.00% (0/200) | 63.12% (+30.6/+30.6pp) | 87.08% (+46.7pp) | 56.00% |
| c1_v4_final_12648 (raw) | 22.75 | 23.28% | 78.75% | 77.50% (16/320) | 74.38% (5/320) | 91.00% | 70.50% (5/200) | 0.00% (0/200) | 60.00% (+27.5/+28.1pp) | 86.25% (+44.2pp) | 60.00% |
| c1_v4_final_12648 + a15_aud20 | 21.78 | 23.03% | 85.62% | 85.00% (14/320) | 85.00% (5/320) | 97.50% | 91.00% (8/200) | 47.50% (0/200) | 61.88% (+30.0/+30.0pp) | 89.17% (+49.2pp) | 54.80% |
| c1_v4_final_12648 + a10_aud20 | 21.77 | 23.16% | 83.75% | 83.12% (15/320) | 83.12% (5/320) | 97.00% | 90.50% (8/200) | 46.00% (0/200) | 61.88% (+29.4/+29.4pp) | 87.50% (+47.1pp) | 58.40% |
| c1_v4_final_12648 + a20_aud20 | 22.03 | 22.90% | 85.62% | 85.00% (10/320) | 85.00% (6/320) | 97.50% | 91.50% (8/200) | 47.50% (0/200) | 61.88% (+28.1/+30.6pp) | 90.00% (+49.6pp) | 57.20% |
| traj3_a10_aud20 (pre-cal) | 21.63 | 22.87% | 84.38% | 83.75% (15/320) | 83.75% (5/320) | 97.00% | 90.50% (8/200) | 46.00% (0/200) | 63.12% (+30.6/+29.4pp) | 87.08% (+46.7pp) | 58.80% |
| traj3_a15_aud20 (pre-cal winner) | 21.54 | 22.56% | 86.25% | 85.62% (14/320) | 85.62% (5/320) | 97.50% | 91.00% (8/200) | 47.50% (0/200) | 62.50% (+30.0/+30.6pp) | 88.33% (+49.6pp) | 55.60% |
| traj3_a20_aud20 (pre-cal) | 21.08 | 22.41% | 85.62% | 85.00% (10/320) | 85.00% (6/320) | 97.50% | 91.50% (8/200) | 47.00% (0/200) | 61.88% (+28.1/+30.6pp) | 90.42% (+50.0pp) | 57.20% |
| arm_2g_modulewise_postcal (screen cal) | 21.54 | 22.56% | 86.25% | 85.62% (14/320) | 85.62% (5/320) | 97.50% | 91.00% (8/200) | 47.50% (0/200) | 62.50% (+30.0/+30.6pp) | 88.33% (+49.6pp) | 55.60% |

## 3. Cert Suite v2 Box Grounding Operating Point (`@tau_dev_0fp = 2.21885`, Disjoint `dev_cal_v2` Frozen)
> [!WARNING]
> **Not a Certified `<= 1%` FP Claim:** Although the combined point estimate is `5/520 = 0.96%`, its one-sided 95% Clopper-Pearson upper bound (`2.01%`) exceeds `1%`, `real_box_cert_v2` standalone absent FP is `5/320 (1.56%, CP95 UB = 3.26%)`, and achieving `0/200` on `multi_image_box_cert_v2` trades gated recall down from `97.50%` raw to `43.00%` `@tau_dev_0fp`.

- **Combined Box (`360+520`) `@tau_dev_0fp`:** absent FP **`5/520 = 0.96%` with `2.01%` 95% Clopper-Pearson upper bound** (`gated_acc50 = 61.94%`, `pos_abstain = 31.94%`).
- **Photo (`real_box_cert_v2`, `160+320`) `@tau_dev_0fp`:** absent FP **`5/320` (`1.56%`)**, `CP95 UB = 3.26%`, `gated_acc50 = 85.62%` (raw `Acc@50 = 86.25%`).
- **Multi-Image (`multi_image_box_cert_v2`, `200+200`) `@tau_dev_0fp`:** **`43.0%` gated recall (`Acc@50 = 43.00%`)** with `0/200` absent FP (`CP95 UB = 1.49%`; raw `Acc@50 = 97.50%`).

## 4. Calibration Screen Status, Audio Calibration Regression & CPU Overlap Audit
- **Aggregate Text OOD Calibration (`24,890` text rows across `6` splits; `fit_n=2,445`):** `soft_nll: 0.9537 -> 0.8902`, `brier: 0.4666 -> 0.4489`, `ece: 0.0853 -> 0.0167`.
- **Audio Calibration Regression (`audio_sealed`, `n=240`):** **`audio_sealed.ece: 0.05213 -> 0.17158`** (`+0.11945` regression), **`nll: 0.30468 -> 0.40517`** (`+0.10049` regression), at identical `88.33%` (`0.88333`) real accuracy and `+49.58pp` lift vs silence (`--allow-hf-mm` was disabled, leaving calibration text-only).
- **Raw vs Modality-Specific Calibration Policy:** Because text-only calibration regressed `audio_sealed` ECE/NLL while improving aggregate text OOD NLL/ECE, the PR #6 postcal screen metrics above were superseded by the disjoint modality-aware evaluation in [`arm_2g_modality_aware_cal/README.md`](arm_2g_modality_aware_cal/README.md), which selects **`text_cal_keep_mm_unscaled`** purely on disjoint dev/OOD + conditioning diagnostics (`text OOD ECE 0.08539 -> 0.01642`, eliminating the `audio_sealed` regression `0.17159 -> 0.05213`, while preserving `Realworld V2 62.50%`, Photo Box `85.62% @ 1.56% FP`, and Multi-Image Box `97.50%` raw).
- **CPU-Only Overlap Audit ([`calibration_overlap_audit.json`](arm_2g_modulewise_postcal/calibration_overlap_audit.json)):** Audited all `27,335` recovered `eval_cal` items (`2,445` fit + `24,890` OOD val) against `sealed_gate`, `cert_suite_v2`, `cert_suite_v2_confirm`, and `audio_decision_sealed_v1`: **`0` collisions** on covered canonical `(state, question)`, normalized `(state, question)`, state-only, question-only, IDs, and needle filler/runtime prompts. Multimodal RGB/PCM/ID coverage across all `13` fit/OOD pools vs `10` blocked panels is recorded in [`arm_2g_modality_aware_cal/calibration_overlap_audit.json`](arm_2g_modality_aware_cal/calibration_overlap_audit.json) under verdict **`PARTIAL_COVERAGE_ZERO_OBSERVED_OVERLAP_CONFIRMATION_CLOSED`** (`0` observed collisions on covered identities). Coverage is partial because (a) confirmation `real_box` lacks decoded RGB hashes (`image_rgb_sha256=0`), (b) confirmation `multi_image` lacks image identities (`image_raw_sha256=0`, `image_rgb_sha256=0`, `coco_ids=0`), and (c) generator-spec `cert_suite_v2/needle_32k_cert_v2_manifest.jsonl` lacks materialized text hashes (`canonical_sq=0`; `240` panel-native case fps audited separately). Note: prior runtime `--blocked-manifest` only passed `sealed_gate.jsonl`.

## 5. Confirmation Panel Gate (`cert_suite_v2_confirm`)
- **`cert_suite_v2_confirm` Remains CLOSED / UNTOUCHED:** Confirmation remains closed pending active shared identity coverage across confirmation panels (`real_box` decoded RGB hashes, `multi_image` image identities, and materialized `needle_32k` text hashes), source-image-group disjoint fit/OOD splits, per-row audio/AV serving parity, and archived candidate checkpoint, config, and threshold SHA-256 digests prior to any confirmation scoring.
