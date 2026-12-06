# Diagnostic 1: Sealed Invariance, Repeatability & Counterfactual Report (`NO-GO`)

- **Model:** `/dev/shm/models/herb-150m`
- **Manifest:** `/dev/shm/bucket/eval_harness/eval_invariance_gate_v1/sealed_gate.jsonl` (`250` families / `2250` rows, elapsed `63.2s`)
- **Preregistered Gates:** `5/10` PASS

## Overall Summary (`o1` vs offline `o4`)

| Metric | Value |
|---|---:|
| Exact Repeatability (Flip Rate / Max TV / Max Diff) | `0.00%` / `0.000000` / `0.000000` |
| Choice-Order Flip Rate (4 perms) / Max TV (mean/p95) / Max JS | **6.40%** / `0.0785` (`0.3431`) / `0.0194b` |
| Accuracy (`o1` 4-perm mean -> offline `o4`) | `76.10%` -> `76.80%` (**`+0.70pp`**) |
| Option Rename Flip Rate / Mean TV / Max Drift (mean/p95) | **4.00%** / `0.0390` / `0.0386` (`0.2132`) |
| UUID + Neutral Distractor Flip Rate / Mean TV / Max Drift | **14.00%** / `0.1035` / `0.1001` (`0.3275`) |
| Paraphrase Flip Rate / Mean TV / Max Drift | **14.40%** / `0.0898` / `0.0893` |
| Counterfactual Any-Flip / Target Acc / Both-OK (Δp) | `68.00%` / `82.00%` / **60.40%** (`+0.4746`) |
| Calibration (Acc / Norm Skill / Brier / Brier Skill / ECE / NLL) | `75.42%` / `0.649` / `0.3806` / `0.456` / `0.1143` / `0.6282` |
| Operational Risk AURC (`o1` vs `o4`) | `0.14574` vs `0.12934` |

## Operational Risk at Matched Coverage / Escalation (`o1` vs `o4`)

| Coverage (Escalation) | `o1` Risk (Error) | `o4` Risk (Error) | `o1` Selective Acc | `o4` Selective Acc |
|---|---:|---:|---:|---:|
| `100%` (esc `0%`) | `25.60%` | `23.20%` | `74.40%` | `76.80%` |
| `90%` (esc `10%`) | `24.44%` | `19.11%` | `75.56%` | `80.89%` |
| `80%` (esc `20%`) | `22.50%` | `20.50%` | `77.50%` | `79.50%` |
| `70%` (esc `30%`) | `20.00%` | `21.71%` | `80.00%` | `78.29%` |
| `50%` (esc `50%`) | `16.00%` | `24.00%` | `84.00%` | `76.00%` |

## Breakdown by Typed Mode (`choice` / `noul` / `score`)

| Mode | Fams | Order Flip | Rename Flip | UUID Flip | Para Flip | CF Both-OK | `o1->o4` Acc | Norm Skill | Brier | ECE |
|---|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|
| `choice` | 150 | 10.7% | 0.7% | 5.3% | 7.3% | 59.3% | 73.5%->74.7% (+1.2pp) | 0.652 | 0.4101 | 0.1513 |
| `noul` | 50 | 0.0% | 4.0% | 28.0% | 34.0% | 42.0% | 70.0%->70.0% (+0.0pp) | 0.382 | 0.4089 | 0.1292 |
| `score` | 50 | 0.0% | 14.0% | 26.0% | 16.0% | 82.0% | 90.0%->90.0% (+0.0pp) | 0.816 | 0.2637 | 0.2339 |

## Breakdown by Failure Area

| Area | Mode | Fams | Order Flip | Rename Flip | UUID Flip | Para Flip | CF Both-OK | `o1->o4` Acc | Norm Skill | Brier | ECE |
|---|---|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|
| `ambiguous_abstention` | `choice` | 50 | 26.0% | 0.0% | 10.0% | 20.0% | 60.0% | 75.0%->76.0% (+1.0pp) | 0.644 | 0.3727 | 0.1305 |
| `evidence_grounding` | `choice` | 50 | 0.0% | 0.0% | 0.0% | 0.0% | 24.0% | 48.0%->48.0% (+0.0pp) | 0.348 | 0.7845 | 0.4114 |
| `negation` | `noul` | 50 | 0.0% | 4.0% | 28.0% | 34.0% | 42.0% | 70.0%->70.0% (+0.0pp) | 0.382 | 0.4089 | 0.1292 |
| `ordinal_scoring` | `score` | 50 | 0.0% | 14.0% | 26.0% | 16.0% | 82.0% | 90.0%->90.0% (+0.0pp) | 0.816 | 0.2637 | 0.2339 |
| `routing` | `choice` | 50 | 6.0% | 2.0% | 6.0% | 2.0% | 94.0% | 97.5%->100.0% (+2.5pp) | 0.964 | 0.0730 | 0.1040 |
