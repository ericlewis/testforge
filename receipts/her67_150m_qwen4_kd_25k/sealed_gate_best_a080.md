# Diagnostic 1: Sealed Invariance, Repeatability & Counterfactual Report (`NO-GO`)

- **Model:** `/workspace/runs/her67_25k/arm_b_qwen4_kd_25k/wise_a080`
- **Manifest:** `/dev/shm/bucket/eval_harness/eval_invariance_gate_v1/sealed_gate.jsonl` (`250` families / `2250` rows, elapsed `57.4s`)
- **Preregistered Gates:** `3/10` PASS

## Overall Summary (`o1` vs offline `o4`)

| Metric | Value |
|---|---:|
| Exact Repeatability (Flip Rate / Max TV / Max Diff) | `0.00%` / `0.000000` / `0.000000` |
| Choice-Order Flip Rate (4 perms) / Max TV (mean/p95) / Max JS | **9.60%** / `0.0882` (`0.4132`) / `0.0244b` |
| Accuracy (`o1` 4-perm mean -> offline `o4`) | `74.70%` -> `76.00%` (**`+1.30pp`**) |
| Option Rename Flip Rate / Mean TV / Max Drift (mean/p95) | **4.00%** / `0.0401` / `0.0398` (`0.1977`) |
| UUID + Neutral Distractor Flip Rate / Mean TV / Max Drift | **11.60%** / `0.1037` / `0.1001` (`0.3138`) |
| Paraphrase Flip Rate / Mean TV / Max Drift | **15.20%** / `0.0948` / `0.0944` |
| Counterfactual Any-Flip / Target Acc / Both-OK (Δp) | `69.60%` / `81.20%` / **59.60%** (`+0.4722`) |
| Calibration (Acc / Norm Skill / Brier / Brier Skill / ECE / NLL) | `75.16%` / `0.645` / `0.3876` / `0.446` / `0.1279` / `0.6471` |
| Operational Risk AURC (`o1` vs `o4`) | `0.15212` vs `0.13715` |

## Operational Risk at Matched Coverage / Escalation (`o1` vs `o4`)

| Coverage (Escalation) | `o1` Risk (Error) | `o4` Risk (Error) | `o1` Selective Acc | `o4` Selective Acc |
|---|---:|---:|---:|---:|
| `100%` (esc `0%`) | `25.60%` | `24.00%` | `74.40%` | `76.00%` |
| `90%` (esc `10%`) | `22.67%` | `19.56%` | `77.33%` | `80.44%` |
| `80%` (esc `20%`) | `22.00%` | `20.50%` | `78.00%` | `79.50%` |
| `70%` (esc `30%`) | `21.71%` | `22.86%` | `78.29%` | `77.14%` |
| `50%` (esc `50%`) | `19.20%` | `24.00%` | `80.80%` | `76.00%` |

## Breakdown by Typed Mode (`choice` / `noul` / `score`)

| Mode | Fams | Order Flip | Rename Flip | UUID Flip | Para Flip | CF Both-OK | `o1->o4` Acc | Norm Skill | Brier | ECE |
|---|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|
| `choice` | 150 | 16.0% | 1.3% | 6.0% | 6.0% | 58.7% | 70.5%->72.7% (+2.2pp) | 0.635 | 0.4234 | 0.1460 |
| `noul` | 50 | 0.0% | 4.0% | 20.0% | 44.0% | 56.0% | 78.0%->78.0% (+0.0pp) | 0.516 | 0.3994 | 0.1436 |
| `score` | 50 | 0.0% | 12.0% | 20.0% | 14.0% | 66.0% | 84.0%->84.0% (+0.0pp) | 0.763 | 0.2682 | 0.2263 |

## Breakdown by Failure Area

| Area | Mode | Fams | Order Flip | Rename Flip | UUID Flip | Para Flip | CF Both-OK | `o1->o4` Acc | Norm Skill | Brier | ECE |
|---|---|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|
| `ambiguous_abstention` | `choice` | 50 | 32.0% | 0.0% | 10.0% | 14.0% | 60.0% | 70.0%->70.0% (+0.0pp) | 0.624 | 0.3727 | 0.1708 |
| `evidence_grounding` | `choice` | 50 | 2.0% | 0.0% | 0.0% | 0.0% | 24.0% | 47.5%->48.0% (+0.5pp) | 0.345 | 0.8084 | 0.4256 |
| `negation` | `noul` | 50 | 0.0% | 4.0% | 20.0% | 44.0% | 56.0% | 78.0%->78.0% (+0.0pp) | 0.516 | 0.3994 | 0.1436 |
| `ordinal_scoring` | `score` | 50 | 0.0% | 12.0% | 20.0% | 14.0% | 66.0% | 84.0%->84.0% (+0.0pp) | 0.763 | 0.2682 | 0.2263 |
| `routing` | `choice` | 50 | 14.0% | 4.0% | 8.0% | 4.0% | 92.0% | 94.0%->100.0% (+6.0pp) | 0.935 | 0.0891 | 0.0876 |
