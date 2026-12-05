# Herb-Pro v2 (`Qwen4-35B-A3B`) Bounded B200 Run 1 Receipt

> **Date:** 2026-12-05  
> **Evaluated Checkpoint:** `hf://buckets/ericlewis/tern-decisions-master-v20-bucket/checkpoints/herb_pro_v2_run1/ckpt_step_100` (`0 / 174` non-finite tensors, `65 / 65` non-zero `lora_B` tensors, `alpha_clef = -0.012391`, `tau_lm = 0.974896`, `backbone_base_trainable = 0`, `backbone_lora_trainable = 7,127,040`, `head_trainable = 8,209,355`).  
> **Canonical Serving Mode Evaluated:** **`independent` (batched `1q` isolation)**. **`forward_batched_prefix_fork` remains quarantined (`experimental_non_exact_bf16_deltanet_quarantined`)**.  
> **Panel Scope:** `fixed-1k` (`1,000 / 109,759` rows = **`incomplete_screen_not_official_di`**). `RW-V2 (160)` and standalone `independent` near-tie row sweeps are **UNMEASURED** (no extra GPU jobs launched; `RW-V2` image files were absent from the bucket manifest directory).

---

## 1. Provenance, Training Objective & Honest Divergence Disclosure

- **Code Revision:** Exact `origin/main` SHA `a355a817f5a56f9ba43079febbca73761b536203` deployed cleanly via `git archive origin/main` (`sha256` verified byte-for-byte on `scripts/train_qwen4_clef.py` and `src/testforge/modeling/herb_qwen4_clef.py`; zero uncommitted diff).
- **Pre-Training Verification Gates on `64239522` (`1× B200`):**
  - `--preflight-audit` (`preflight_audit.json`): STRICT Parquet-only (`ZERO --data-root`), **`35,717 / 35,717` admitted rows (`0` dropped)** across `qwen4_35b_a3b_text_10k_snap.parquet` (`bded5c44bad55a313f7bbd4efae98a7d9a838f731db27fdaf013b9bee16ad48a`) and `qwen4_35b_a3b_vqa_25k.parquet` (`94e18b481ca698a8cb0f7fe840c060d55d830b16da9af221756ced2f4b86dd3f`), audited against `4/4` holdout registries (`eval_firewall`, `fixed1k`, `sealed_gate`, `cert_manifest_0`).
  - `--no-training-gate` (`no_training_gate.json`): **`149 / 149` `k <= 26` Step-0 parity (`max_prob_diff = 1.3e-07`, `4` `k > 26` multi-token questions skipped)**.
- **Exact Training `argv` (Verbatim):**
  ```text
  scripts/train_qwen4_clef.py --kd-parquet "/dev/shm/kd_50k/*.parquet" --steps 250 --warmup-steps 20 --grad-accum 2 --short-bs 1 --med-bs 1 --long-bs 1 --max-batch-tokens 4096 --max-fwd-tokens 4096 --max-seq-len 4096 --use-lm-head-residual --alpha-clef-init 0.0 --tau-lm-init 1.0 --hook-layer-scope all_upper --use-lora --lora-r 16 --lora-alpha 32.0 --lora-lr 1.5e-4 --lr-head 5e-4 --lwf-weight 0.35 --tau-lwf 1.5 --perm-kl-weight 0.35 --noul-flip-weight 0.25 --noul-flip-pairs 1 --brier-weight 0.50 --rps-weight 0.25 --js-weight 0.0 --js-pairs 1 --save-every 100 --log-every 10 --max-wall-seconds 720 --out-dir /workspace/runs/herb_pro_v2_run1/train --bucket-uri hf://buckets/ericlewis/tern-decisions-master-v20-bucket/checkpoints/herb_pro_v2_run1
  ```
- **PR #59 Split Branch & Objective Caveat:**
  - In the main training loop, `--short-bs 1 --med-bs 1 --long-bs 1` ensured every main microbatch had `bsz = 1`, so the `bsz > 1` padding-split branch added in PR #59 (`a355a81`) triggered **`0` times** in `compute_qwen4_clef_step_loss`, and `kd_frac = 1.00` held on all logged finite steps `1..120` (every Parquet row carried soft teacher targets or smoothed CoT fallback). Meanwhile `_forward_qwen4_items` ran unpadded `bs = 1` passes for `perm_kl` and `noul_flip`.
  - **Training Stability Disclosure:** Steps `1..120` were finite and healthy (`step 100`: `psr=0.0479`, `kd=0.1206`, `lwf=0.0025`, `pkl=0.0002`, `nflip=0.2007`; `step 120`: `psr=0.2761`, `kd=1.2246`, `lwf=0.0004`, `pkl=0.8607`). Between steps `121..130`, training diverged to `NaN` (`ckpt_step_200` had `174 / 174` NaN tensors; `final` stopped at step `245` / `722.65s`). **`ckpt_step_200` and `final` were discarded (not evaluated and not synced to HF Bucket)**. Only verified finite **`ckpt_step_100`** (`0 / 174` NaN tensors) was evaluated and uploaded.
  - Because `ckpt_step_100` represents 100 steps under the combined objective actually run (`PSR + KD + LwF + perm_kl + noul_flip`), these results must be read as an end-to-end checkpoint check under that exact run configuration rather than an isolated ablation between KD and structural losses. Follow-up engineering (offline PR): isolate unpadded forwards without rescaling mixed-coverage loss weights, add a mixed-coverage loss equivalence test, and add a non-finite gradient step-skip guard.

---

## 2. Matched `fixed-1k` (`1,000` Rows) `Before` vs `After` (`ckpt_step_100`, `independent`)

### 2.1 Overall & `Decision Index` Screen Summary (`before_scores.json` vs `after_scores.json`)

| Metric (`1,000 / 109,759`, `incomplete_screen_not_official_di`) | `Before` (Native `Qwen4-35B-A3B`) | `After` (`ckpt_step_100`, `independent`) | Delta |
| --- | ---: | ---: | ---: |
| `decision_index` (`balanced_skill`) | `32.19` | **`33.73`** | **`+1.54`** |
| `raw_index` | `37.14` | **`38.45`** | **`+1.31`** |
| `breadth_skill` | `30.39` | **`31.96`** | **`+1.57`** |
| Knowledge & Reasoning (`skill` / `raw`) | `0.2204` / `0.2694` | **`0.2545`** / **`0.3120`** | `+0.0341` / `+0.0426` |
| Retrieval & Classification (`skill` / `raw`) | `0.4047` / `0.4734` | **`0.4435`** / **`0.4954`** | `+0.0388` / `+0.0220` |
| Language Understanding (`skill` / `raw`) | `0.4184` / `0.4912` | `0.4176` / `0.4886` | `-0.0008` / `-0.0026` |
| Tools & Automation (`skill` / `raw`) | `0.3677` / `0.3818` | `0.3619` / `0.3726` | `-0.0058` / `-0.0092` |
| Arts & Human Taste (`skill` / `raw`) | `0.0857` / `0.1018` | `0.0857` / `0.1018` | `0.0000` |

### 2.2 Isolated `k <= 26` vs `k > 26` Denominators (`fixed1k_breakdown.json`)

`build_option_token_ids_tensor` maps single-token option letters `A..Z` only, so **no native `lm_head` residual parity is claimed on `k > 26`** (`86` rows containing `86` `k > 26` multi-token `AA..` questions across `API-Bank`, `BANKING77`, `CLINC150+OOS`, `POP909-CL`, `ChessBench`):

| Slice | Rows | Sub-Questions | `macro_row_score` (`Before -> After`) | `micro_field_accuracy` (`Before -> After`) | Sub-Q `accuracy` | Sub-Q `brier` | Sub-Q `ece` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Full `fixed-1k`** | `1,000` | `6,619` | `0.5773 ->` **`0.5930`** (`+1.57%`) | `0.6962 -> 0.6684` (`-2.78%`) | `0.8235 -> 0.7929` | `0.2778 -> 0.3350` | `0.1168 -> 0.1433` |
| **`k <= 26` only** | `914` | `6,533` | `0.5758 ->` **`0.5908`** (`+1.50%`) | `0.6974 -> 0.6690` (`-2.84%`) | `0.8266 -> 0.7952` | `0.2736 -> 0.3320` | `0.1152 -> 0.1428` |
| **`k > 26` only** *(no `lm_head` parity claimed)* | `86` | `86` | `0.5930 ->` **`0.6163`** (`+2.33%`) | `0.5930 ->` **`0.6163`** (`+2.33%`) | `0.5930 ->` **`0.6163`** | `0.5936 ->` **`0.5622`** | `0.2509 ->` **`0.2006`** |

Selected per-dataset `fixed-1k` score shifts (`fixed1k_breakdown.json`):
- **Gains:** `HLE` `0.0000 -> 0.2222` (`n=18`), `MMLU-Pro` `0.5000 -> 0.6111` (`n=18`), `CLadder` `0.3333 -> 0.4444` (`n=18`), `MuSR` `0.6667 -> 0.7778` (`n=18`), `cfcolor` `0.6316 -> 0.7368` (`n=19`), `GSM8K` `0.4167 -> 0.5000` (`n=36`), `BFCL` `0.9474 -> 1.0000` (`n=19`), `When2Call MCQ` `0.7778 -> 0.8333` (`n=18`), `CLINC150+OOS` `0.8421 -> 0.8947` (`n=19`), `BPoMP` `0.8873 -> 0.9085` (`n=142`), `BRIGHT` `0.0365 -> 0.0382` (`n=18`), `HoVer` `0.6667 -> 0.7222` (`n=18`), `NLI4CT` `0.7222 -> 0.7778` (`n=18`), `POP909-CL` `0.2105 -> 0.2632` (`n=19`), `VAST` `0.5556 -> 0.6111` (`n=18`), `ContractNLI` `0.7523 -> 0.7585` (`n=19`).
- **Unchanged:** `RouterBench` `0.6711 -> 0.6711` (`n=38`).
- **Regressions:** `ACOS` `0.0128 -> 0.0000` (`n=78`, `4,590` fields driving `micro_field_accuracy` & `brier`/`ece` regressions at step 100), `Home appliance simulator` `0.2105 -> 0.1053` (`n=19`), `iSarcasmEval` `0.5926 -> 0.5093` (`n=18`), `MMLU` `0.8889 -> 0.8333` (`n=18`), `FinEntity` `0.8333 -> 0.7778` (`n=18`), `BANKING77` `0.6842 -> 0.6316` (`n=19`), `SGD/SGD-X` `0.5789 -> 0.5263` (`n=19`), `Habermas Machine` `0.5000 -> 0.4444` (`n=18`).

---

## 3. Serving Latency (`independent`, Separate from Accuracy) & Trained Fork Parity (`trained_diag.json`)

Measured directly on B200 `64239522` loading `ckpt_step_100` (`batch_size=8`, `reps=8` after `2` warmup calls, reference PyTorch `GatedDeltaNet` fallback without `flash-linear-attention` / `causal-conv1d`):

| Workload | `p50` (ms) | `p95` (ms) | Notes |
| --- | ---: | ---: | --- |
| Canonical `independent` `1q` | **`329.25`** | **`332.43`** | Measured via `predict_qwen4_clef_rows_detailed(..., eval_packing_mode="independent")` |
| Canonical `independent` `2q` | **`346.89`** | **`354.15`** | `1.05×` of `1q` (`2` isolated `1q` sequences batched) |
| Canonical `independent` `4q` | **`561.81`** | **`562.23`** | `1.71×` of `1q` (`4` isolated `1q` sequences batched) |
| `1+9q` (`clef_1p9q_shared_state_isolated`) | **UNMEASURED** | **UNMEASURED** | `measure_b200_clef_latency` OOM'd at `create_compression_mask` (`77.47 GiB` alloc attempt) |
| Standalone `independent` near-tie sweep | **UNMEASURED** | **UNMEASURED** | Not run (`trained_diag.json` counterfactual probes below cover `ckpt_step_100` flip invariance) |

**Trained Checkpoint (`ckpt_step_100`) `evaluate_trained_fork_parity` (`trained_diag.json`):**
- `alpha_clef = -0.012391`, `tau_lm = 0.974896`, `has_trainable_or_loaded_lora = true`.
- `top1_all_match = true`, `counterfactual_state_delta = 16.6969` (`counterfactual_delta_ok = true`), `paired_counterfactual_flips`: `q_health` (`true -> false`) and `q_action` (`a -> b`) match canonical `independent`.
- Quarantined `batched_prefix_fork` still drifts in BF16 (`max_abs_norm_logit_diff_active = 3.658791`, `mean = 0.674`, `max_abs_prob_diff_active = 0.065461`, `mean = 0.006634`), confirming canonical `independent` remains the only exact serving path.

---

## 4. Infrastructure Teardown & Cumulative B200 Spend (`$0.00/hr`)

- **Run 1 Instance `64239522` (`1× B200`):** Launched `2026-12-05T12:36:37Z` (`$7.501/hr`, `$7.59/hr` w/ disk), destroyed cleanly at **`2026-12-05T13:35:28Z`** (`0` B200 instances remaining, `$0.00/hr` owned).
- **Cumulative B200 Invoiced Spend Across ALL IDs (`vastai show invoices`):**
  - `64233418` (failed creation): `$0.004` (`0.039 hrs` storage)
  - `64233670` (Pre-training Gate B200): `$7.137` (`$6.795` GPU + `$0.088` storage + `$0.251` download + `$0.003` upload)
  - `64239522` (Run 1 B200): `$7.645` (`$7.309` GPU + `$0.089` storage + `$0.247` download)
  - **Total B200 Spend:** **`$14.786`** (well inside `$35.00` cap; Vast credit snapshots `$238.84 -> $228.693 -> $227.130 -> $215.758`, noting concurrent fleet A100/H100 jobs share the account).
