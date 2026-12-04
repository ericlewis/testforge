# HER-28 Disjoint Modality-Aware Calibration & Panel-Comparable Overlap Audit (`arm_2g_modulewise`)

> [!IMPORTANT]
> **Baseline & Firewall Scope:** Starts strictly from `arm_2g_modulewise` raw weights (`herb_eg2_config.json.raw_bak`, SHA-256 `85513e552c5dc7f77b8a5dc2d891d386e9a932c60a5059333cfb4b819792f9d8`, `cal_a=[0,0,0], cal_b=[0,0,0]`) via [`scripts/eval_her28_modality_cal_and_overlap.py`](../../../scripts/eval_her28_modality_cal_and_overlap.py). **`cert_suite_v2_confirm` was NEVER scored or downloaded beyond manifest metadata/hash lists.**

## 1. Winner Regime Selected Purely on Disjoint Dev Data (`text_cal_keep_mm_unscaled`)
- **Winning Config Artifact:** [`herb_eg2_config.modality_aware.json`](herb_eg2_config.modality_aware.json)
  - `cal_a = [0.504546, 0.393943, 1.346073]`, `cal_b = [-0.028907, 0.0, 0.0]`
  - `vision_cal_a = [0.0, 0.0, 0.0]`, `vision_cal_b = [0.0, 0.0, 0.0]`
  - `audio_cal_a = [0.0, 0.0, 0.0]`, `audio_cal_b = [0.0, 0.0, 0.0]`
  - `omni_cal_a = [0.0, 0.0, 0.0]`, `omni_cal_b = [0.0, 0.0, 0.0]`
- **Why Per-Modality MM Scaling Was Rejected Without Peeking at Sealed Sets:**
  - `audio_fit` (`AudioDecisionBench-v0 + esc50`, `n=600`, disjoint OOD accuracy `40.33%`) and `omni_av_fit` (`n=400`, OOD accuracy `48.00%`) saturated the optimizer log-scale upper bound (`cal_a[2] = 2.5000`, `T = 12.1825×`), while `vision_fit` (`POPE + A-OKVQA + AI2D`, `n=550`) shifted binary logits by `vision_cal_b[0] = -0.808248`.
  - Under [`select_her28_recommended_regime`](../../../scripts/eval_her28_modality_cal_and_overlap.py), all three HF MM overrides failed the disjoint support/conditioning bounds (`n_fit >= 1000`, `max(|a|) < 2.45`, `max(|b|) < 0.5`), deterministically selecting `text_cal_keep_mm_unscaled` (`cal_a/b` for text; explicit `[0,0,0]` overrides preventing text bleed into vision/audio/omni).

## 2. Six-Regime Calibration Comparison (`modality_aware_calibration_report.json`)

| Regime | Text OOD ECE (`n=24,890`) | Text OOD Soft NLL | Audio Sealed ECE (`n=240`) | Audio Sealed NLL | Audio Sealed Acc (`Mean Conf`) | RW V2 Acc (`n=160`) | RW V2 ECE (`NLL`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `raw_uncalibrated` | `0.08539` | `0.95366` | **`0.05213`** | **`0.30468`** | `88.33%` (`0.90444`) | `62.50%` | `0.11974` (`0.94547`) |
| `text_only_legacy` (global text `cal_a/b` bleed) | `0.01642` | `0.89015` | `0.17159` | `0.40519` | `88.33%` (`0.73660`) | `62.50%` | `0.09964` (`0.88697`) |
| **`text_cal_keep_mm_unscaled` (winner)** | **`0.01642`** | **`0.89015`** | **`0.05213`** | **`0.30468`** | `88.33%` (`0.90444`) | **`62.50%`** | **`0.11974`** (`0.94547`) |
| `modality_aware_keep_audio_unscaled` (fit `vision_cal`) | `0.01642` | `0.89015` | `0.05213` | `0.30468` | `88.33%` (`0.90444`) | `62.50%` | `0.13549` (`0.91683`) |
| `modality_aware_per_modality_nonsharp` | `0.01642` | `0.89015` | `0.29504` | `0.61375` | `88.33%` (`0.58829`) | `62.50%` | `0.13549` (`0.91683`) |
| `modality_aware_per_modality_unconstrained` | `0.01642` | `0.89015` | `0.29504` | `0.61375` | `88.33%` (`0.58829`) | `62.50%` | `0.13549` (`0.91683`) |

- **Audio Sealed Regression Eliminated:** Keeping audio explicitly unscaled (`audio_cal_a=[0,0,0]`, `audio_cal_b=[0,0,0]`) restores exact baseline calibration on `audio_decision_sealed_v1` (`ECE 0.17159 -> 0.05213`, `NLL 0.40519 -> 0.30468`, `Real - Silence lift = +49.583 pp`, `88.33%` acc), whereas fitting `audio_cal` on domain-shifted `AudioDecisionBench-v0 + esc50` (`40.33%` acc -> `T = 12.18×`) degraded `audio_sealed` ECE even further to `0.29504`.
- **Vision Realworld & Box Preservation (`text_cal_keep_mm_unscaled`):**
  - `realworld_multimodal_v2` (`n=160`, live verified with winner config): **`62.50%`** real accuracy (`+30.00 pp` vs blank `32.50%`, `+30.63 pp` vs swap `31.87%` live), preserving raw `ECE = 0.11974` (vs `0.13549` under `vision_cal`).
  - **Box Panels (strictly invariant to decision calibration):** `real_box_cert_v2` **`85.62%`** gated Acc@50 at **`5/320 = 1.56%`** absent FP (`CP95 UB = 3.26%`, `@tau_dev_0fp_frozen = 2.21885`, raw `86.25%`, AUROC `0.99916`); `multi_image_box_cert_v2` **`97.50%`** raw Acc@50 (`AUROC 0.98979`, `43.00%` gated `@0/200` FP at `@tau_dev_0fp_frozen`).

## 3. Panel-Comparable Identity Overlap Audit ([`calibration_overlap_audit.json`](calibration_overlap_audit.json))
- **Verdict:** **`PARTIAL_COVERAGE_ZERO_OBSERVED_OVERLAP_CONFIRMATION_CLOSED`** — **`0`** pre-filter collisions and **`0`** post-filter overlap on covered comparable identities across all `13` calibration fit/OOD pools (`text_fit`: `2,445`, `text_ood`: `24,890`, `vision_fit/ood`: `550`/`550`, `audio_fit/ood`: `600`/`600`, `omni_av_fit/ood`: `400`/`400`) vs all `10` blocked evaluation & confirmation panels (`sealed_gate`, all `4` `cert_suite_v2` panels, all `4` `cert_suite_v2_confirm` metadata manifests, and `audio_decision_sealed_v1`).
- **Partial Identity Coverage & Closed Confirmation Gate:** Coverage is partial because (a) confirmation `real_box` lacks decoded RGB hashes (`image_rgb_sha256=0`), (b) confirmation `multi_image` lacks image identities (`image_raw_sha256=0`, `image_rgb_sha256=0`, `coco_ids=0`), and (c) generator-spec `needle_32k` lacks materialized text hashes (`canonical_sq=0`). Accordingly, `cert_suite_v2_confirm` remains **CLOSED** pending active shared identity coverage across confirmation panels, source-image-group disjoint fit/OOD splits, and per-row audio/AV serving parity.
