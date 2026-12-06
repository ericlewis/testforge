# Diagnostic 1: Sealed Invariance, Repeatability & Counterfactual Report (`NO-GO`)

- **Model:** `/workspace/runs/her67_25k/arm_b_qwen4_kd_25k/donor_raw`
- **Manifest:** `/dev/shm/bucket/eval_harness/eval_invariance_gate_v1/sealed_gate.jsonl` (`250` families / `2250` rows, elapsed `57.32s`)
- **Preregistered Gates:** `3/10` PASS

## Overall Summary (`o1` vs offline `o4`)

| Metric | Value |
|---|---:|
| Exact Repeatability (Flip Rate / Max TV / Max Diff) | `0.00%` / `0.000000` / `0.000000` |
| Choice-Order Flip Rate (4 perms) / Max TV (mean/p95) / Max JS | **10.00%** / `0.0900` (`0.4231`) / `0.0254b` |
| Accuracy (`o1` 4-perm mean -> offline `o4`) | `74.20%` -> `75.60%` (**`+1.40pp`**) |
| Option Rename Flip Rate / Mean TV / Max Drift (mean/p95) | **3.60%** / `0.0399` / `0.0396` (`0.1965`) |
| UUID + Neutral Distractor Flip Rate / Mean TV / Max Drift | **11.60%** / `0.1025` / `0.0985` (`0.3091`) |
| Paraphrase Flip Rate / Mean TV / Max Drift | **15.20%** / `0.0959` / `0.0956` |
| Counterfactual Any-Flip / Target Acc / Both-OK (Δp) | `68.40%` / `81.20%` / **59.20%** (`+0.4716`) |
| Calibration (Acc / Norm Skill / Brier / Brier Skill / ECE / NLL) | `74.89%` / `0.641` / `0.3899` / `0.443` / `0.1187` / `0.6528` |
| Operational Risk AURC (`o1` vs `o4`) | `0.15286` vs `0.13935` |

## Operational Risk at Matched Coverage / Escalation (`o1` vs `o4`)

| Coverage (Escalation) | `o1` Risk (Error) | `o4` Risk (Error) | `o1` Selective Acc | `o4` Selective Acc |
|---|---:|---:|---:|---:|
| `100%` (esc `0%`) | `26.00%` | `24.40%` | `74.00%` | `75.60%` |
| `90%` (esc `10%`) | `23.11%` | `20.00%` | `76.89%` | `80.00%` |
| `80%` (esc `20%`) | `21.50%` | `20.50%` | `78.50%` | `79.50%` |
| `70%` (esc `30%`) | `22.29%` | `22.86%` | `77.71%` | `77.14%` |
| `50%` (esc `50%`) | `20.80%` | `24.00%` | `79.20%` | `76.00%` |

## Breakdown by Typed Mode (`choice` / `noul` / `score`)

| Mode | Fams | Order Flip | Rename Flip | UUID Flip | Para Flip | CF Both-OK | `o1->o4` Acc | Norm Skill | Brier | ECE |
|---|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|
| `choice` | 150 | 16.7% | 1.3% | 7.3% | 5.3% | 58.0% | 69.7%->72.0% (+2.3pp) | 0.627 | 0.4278 | 0.1379 |
| `noul` | 50 | 0.0% | 4.0% | 20.0% | 46.0% | 56.0% | 78.0%->78.0% (+0.0pp) | 0.511 | 0.3970 | 0.1412 |
| `score` | 50 | 0.0% | 10.0% | 16.0% | 14.0% | 66.0% | 84.0%->84.0% (+0.0pp) | 0.772 | 0.2690 | 0.2209 |

## Breakdown by Failure Area

| Area | Mode | Fams | Order Flip | Rename Flip | UUID Flip | Para Flip | CF Both-OK | `o1->o4` Acc | Norm Skill | Brier | ECE |
|---|---|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|
| `ambiguous_abstention` | `choice` | 50 | 32.0% | 0.0% | 10.0% | 10.0% | 60.0% | 69.5%->70.0% (+0.5pp) | 0.627 | 0.3745 | 0.1775 |
| `evidence_grounding` | `choice` | 50 | 2.0% | 0.0% | 0.0% | 0.0% | 24.0% | 47.0%->48.0% (+1.0pp) | 0.342 | 0.8138 | 0.4290 |
| `negation` | `noul` | 50 | 0.0% | 4.0% | 20.0% | 46.0% | 56.0% | 78.0%->78.0% (+0.0pp) | 0.511 | 0.3970 | 0.1412 |
| `ordinal_scoring` | `score` | 50 | 0.0% | 10.0% | 16.0% | 14.0% | 66.0% | 84.0%->84.0% (+0.0pp) | 0.772 | 0.2690 | 0.2209 |
| `routing` | `choice` | 50 | 16.0% | 4.0% | 12.0% | 6.0% | 90.0% | 92.5%->98.0% (+5.5pp) | 0.911 | 0.0950 | 0.0724 |
