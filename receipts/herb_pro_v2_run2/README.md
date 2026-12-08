# Herb-Pro v2 (`Qwen4-35B-A3B`) Track 2 Converged B200 Run 2 Receipt

> **Date:** 2026-12-06  
> **Code Commit Deployed:** `fdf1fd1b1880002c38666c6603722f0bf29e3c5b` (`origin/main`, containing PRs `#68`, `#71`, and `#73`; zero uncommitted code diff on the B200 trainer/evaluator).  
> **Evaluated Checkpoint:** `hf://buckets/ericlewis/tern-decisions-master-v20-bucket/checkpoints/herb_pro_v2_run2/final` (`step 900`, `0 / 174` non-finite tensors, `65 / 65` active `lora_B` tensors, `alpha_clef = -0.030377`, `tau_lm = 0.911930`, `backbone_base_trainable = 0`, `backbone_lora_trainable = 7,127,040`, `head_trainable = 8,209,355`, `head_bytes = 61,367,124`).  
> **Canonical Serving Mode Evaluated:** **`independent` (batched `1q` isolation)**. **`forward_batched_prefix_fork` remains quarantined (`experimental_non_exact_bf16_deltanet_quarantined`)**.  
> **Panel Scope:** `fixed-1k` (`1,000 / 109,759` rows = **`incomplete_screen_not_official_di`**). `RW-V2 (160)` was **UNMEASURED** (`missing_image_files: .../realworld_multimodal_v2/images/rwv2_chartqa_val_0315.png` absent in HF Bucket manifest directory).  
> **Overall Verdict:** Converged `900`-step training (`0 / 174` NaNs across `ckpt_step_200/400/600/800/final`), fixed Run 1's catastrophic `ACOS` & `HomeAppliance` regressions (`ACOS` field acc `0.0000 -> 0.7906`, `HomeAppliance` `0.2105 -> 0.3684`), and lifted `Knowledge & Reasoning` `+4.70 pp` (`0.2204 -> 0.2674`), `CRUXEval` `+22.22 pp`, `MuSR` `+16.67 pp`, `BFCL` `1.0000`, `MMLU-Pro` `0.6111`, and `GSM8K` `0.5000`. **However, overall `fixed-1k` `decision_index` finished at `31.53` (`-0.66` vs `Before` `32.19`) and `paired_control_vs_trained` finished at `65.28%` vs `66.71%` (`-1.43 pp` across `7,739` questions) due to regressions on high-cardinality `k > 26` / `Retrieval` (`CLINC150+OOS`, `API-Bank`, `POP909-CL`, `SGD`) and sub-question calibration (`ECE 0.1661` vs `0.1168`).**

---

## 1. Provenance, Preflight, Gate 1 & Training Trajectory

### 1.1 Dual-Stream Preflight Audit (`preflight_summary.json`)
- Verified SHA-256 on both KD packs (`qwen4_35b_a3b_text_25k.parquet`: `812c3fcb0125c4308c3b4e2a3b058dcda9a257bde2a75cfb3f4b39cb4d52ce1d`; `qwen4_35b_a3b_vqa_25k.parquet`: `94e18b481ca698a8cb0f7fe840c060d55d830b16da9af221756ced2f4b86dd3f`).
- Audited all 4 streams (`text_25k`, `vqa_25k`, `replay_combined_40000.parquet`, `replay_longctx_48000.parquet`) against 6 holdout registries (`eval_firewall_v1.json`, `fixed-1k.jsonl.gz`, `sealed_gate.jsonl`, and 3 `cert_suite_v2` manifests):
  - **`gate_pass: true`**, `0` failures, **`134,208` admitted rows** (`48,764` KD + `85,444` replay), **`1,924` holdout exclusions** (`holdout_probe: 1924`, `sq_id_firewall: 0`, `0` leaks).

### 1.2 Pre-Training `--no-training-gate` (`gate1_parity_breakout.json`)
- Executed `--no-training-gate` (`--max-rows 100`, yielding `92` rows with `1,047` `k <= 26` questions and `8` `k > 26` questions skipped for native `lm_head` parity):
  - **`same_path_zero_residual` (`comparison_kind: "input_parity"`, `is_paired_score_delta: false`):** **`1,047 / 1,047` PASS** (`0` rendered, delimiter, special-token, truncation, or token-ID mismatches).
  - **Native `Before` vs zero-residual Clef (`alpha_clef = 0.0`, `independent`):** On the **`1,040 / 1,047` token-identical questions**, **`max_prob_diff = 1.497e-07`** (`0` questions `> 1e-4`). The `max_rows=100` gate exited `3` (`1,042 / 1,047` top-1 match) solely because `7` questions differed in prompt formatting (`row 50` `5× noul` default criteria `"Yes / True"` vs `"True — supported / condition holds"`; `row 66` option leading-space `.strip()`; `row 69` option trailing-newline `.strip()`), which `prompt_comparator_pin` caught and surfaced explicitly.
  - **`gate2_batched_prefix_fork_diagnostic`:** `top1_all_match = true`, `counterfactual_state_delta = 16.886` (`counterfactual_delta_ok = true`).

### 1.3 Converged Training (`train_leg1_manifest.json` + `train_r2_manifest.json`)
- **Leg 1 (`steps 1..247`):** Run with `--lora-lr 5e-5 --lr-head 2e-4 --warmup-steps 80 --lwf-weight 0.50 --max-grad-norm 1.0 --skip-nonfinite --max-nonfinite-skips 10 --max-consecutive-nonfinite 3 --save-every 200`. Every loss value was finite and `consecutive_nonfinite_steps` never exceeded `1` (`consec=1` isolated BF16 `GatedDeltaNet`/`QSA` `LoRA` backward gradient skips on `~4%` of microbatches; Clef `head.*`, `alpha_clef`, and `tau_lm` gradients stayed `100%` finite). At step `247`, `total_skipped = 10` hit `--max-nonfinite-skips 10`, triggering clean abort (`exit 4`) while preserving verified finite **`ckpt_step_200`** (`0 / 174` non-finite tensors, `alpha_clef = -0.009610`, `tau_lm = 0.978835`; archived at `checkpoints/herb_pro_v2_run2_leg1`).
- **Leg 2 (`--init-clef-ckpt ckpt_step_200 --start-step 200 --steps 900`):** Resumed cleanly with `--max-consecutive-nonfinite 3 --max-nonfinite-skips 50` (keeping divergence fail-closed at `3` consecutive non-finite steps while permitting `~4%` isolated BF16 backbone backward skips). Completed **`900 / 900` steps** (`1,579.87s`, `aborted_nonfinite = false`, `38` isolated `consec=1` skips, `0` consecutive skips `>= 2`):
  - `ckpt_step_400`: `0 / 174` non-finite, `65 / 65` active `lora_B`, `alpha_clef = -0.021085`, `tau_lm = 0.952235`
  - `ckpt_step_600`: `0 / 174` non-finite, `65 / 65` active `lora_B`, `alpha_clef = -0.025995`, `tau_lm = 0.929319`
  - `ckpt_step_800`: `0 / 174` non-finite, `65 / 65` active `lora_B`, `alpha_clef = -0.029808`, `tau_lm = 0.914280`
  - `final` (`step 900`): `0 / 174` non-finite, `65 / 65` active `lora_B`, `alpha_clef = -0.030377`, `tau_lm = 0.911930`

---

## 2. Comparator Classification & Paired Unadapted Control vs Trained Clef (`fixed1k_run2_summary.json`)

| Comparison | `comparison_kind` | `is_paired_score_delta` | Result (`1,000` rows / `7,739` questions) |
| --- | --- | --- | --- |
| **Input Parity (`same_path_zero_residual`)** | `input_parity` | `false` | **`7,739 / 7,739` PASS** (`0` rendered, delimiter, special-token, truncation, or token-ID mismatches) |
| **Unadapted Clef Control (`alpha=0, LoRA off`) vs `final` (`step 900`)** | `paired_unadapted_control_vs_trained_clef` | **`true`** | **Overall:** `0.667140 -> 0.652798` (`-1.43 pp`; `147` improved, `258` regressed, `7,334` tied)<br>**`k <= 26` (`7,653` q):** `0.674245 -> 0.655429` (`-1.88 pp`; `112` improved, `256` regressed, `7,285` tied)<br>**`k > 26` (`86` q, no `lm_head` parity claimed):** `0.034884 ->` **`0.418605`** (**`+38.37 pp`**; `35` improved, `2` regressed, `49` tied) |
| **Native `Before` vs `After` (`zero_shot_shared`)** | `pipeline_comparison` | `false` | Different system prompt (`zero_shot_shared` vs `native_zero_shot`), explicitly tracked as structural `pipeline_comparison` rather than identical-token comparison (`exact_token_identity = false`, `structural_diffs = [delimiter_diff, special_token_diff, system_message_diff, token_id_diff]`). |

Full per-question paired scores (`7,739` records with `run_id`, `qid`, `denominator_bucket`, `control_score`, `trained_score`, `delta_score`, `control_prob_gold`, `trained_prob_gold`) are archived in HF Bucket at `hf://buckets/ericlewis/tern-decisions-master-v20-bucket/receipts/herb_pro_v2_run2/eval/after_scorecard.json`.

---

## 3. Matched `fixed-1k` (`1,000` Rows) `Before` vs Run 1 (`ckpt_step_100`) vs Run 2 (`final`, Step `900`)

### 3.1 `Decision Index 0.3` Incomplete Screen Summary

| Metric (`1,000 / 109,759`, `incomplete_screen_not_official_di`) | `Before` (Native `Qwen4`) | Run 1 (`ckpt_step_100`) | Run 2 (`final`, Step `900`) | Run 2 Delta vs `Before` |
| --- | ---: | ---: | ---: | ---: |
| `decision_index` (`balanced_skill`) | `32.19` | `33.73` | `31.53` | `-0.66` |
| `raw_index` | `37.14` | `38.45` | `36.43` | `-0.71` |
| `breadth_skill` | `30.39` | `31.96` | `30.01` | `-0.38` |
| Knowledge & Reasoning (`skill` / `raw`) | `0.2204` / `0.2694` | `0.2545` / `0.3120` | **`0.2674` / `0.3148`** | **`+0.0470` / `+0.0454`** |
| Language Understanding (`skill` / `raw`) | `0.4184` / `0.4912` | `0.4176` / `0.4886` | **`0.4196` / `0.4928`** | **`+0.0012` / `+0.0016`** |
| Retrieval & Classification (`skill` / `raw`) | `0.4047` / `0.4734` | `0.4435` / `0.4954` | `0.3195` / `0.3888` | `-0.0852` / `-0.0846` |
| Tools & Automation (`skill` / `raw`) | `0.3677` / `0.3818` | `0.3619` / `0.3726` | `0.3629` / `0.3746` | `-0.0048` / `-0.0072` |
| Arts & Human Taste (`skill` / `raw`) | `0.0857` / `0.1018` | `0.0857` / `0.1018` | `0.0741` / `0.0926` | `-0.0116` / `-0.0092` |

### 3.2 Isolated `k <= 26` vs `k > 26` Denominators & Selected Benchmarks (`fixed1k_run2_summary.json`)

| Slice | Rows | Sub-Questions | `macro_row_score` (`Before -> Run 2`) | `micro_field_accuracy` (`Before -> Run 2`) | Sub-Q `accuracy` | Sub-Q `brier` | Sub-Q `ece` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Full `fixed-1k`** | `1,000` | `6,619` scored (`7,739` total q) | `0.5773 ->` **`0.5788`** (`+0.15%`) | `0.6962 -> 0.6528` (`-4.34%`) | `0.8235 -> 0.7729` | `0.2778 -> 0.3717` | `0.1168 -> 0.1661` |
| **`k <= 26` only** | `914` | `6,533` scored (`7,653` total q) | `0.5758 ->` **`0.5938`** (**`+1.80%`**) | `0.6974 -> 0.6554` (`-4.20%`) | `0.8266 -> 0.7776` | `0.2736 -> 0.3636` | `0.1152 -> 0.1628` |
| **`k > 26` only** *(no `lm_head` parity claimed)* | `86` | `86` | `0.5930 -> 0.4186` (`-17.44%`) | `0.5930 -> 0.4186` (`-17.44%`) | `0.5930 -> 0.4186` | `0.5936 -> 0.9912` | `0.2509 -> 0.4279` |

Selected per-benchmark `Before -> Run 2` shifts (`DI 0.3` `benchmark-summary.json`):
- **Top Gains:** `CRUXEval` `0.3889 -> 0.6111` (`+22.22 pp`), `MuSR` `0.6667 -> 0.8333` (`+16.67 pp`), `Home appliance simulator` `0.2105 -> 0.3684` (`+15.79 pp`, `field_accuracy 0.9157 -> 0.9331`), `MMLU-Pro` `0.5000 -> 0.6111` (`+11.11 pp`), `SATA-Bench` `0.1667 -> 0.2778` (`+11.11 pp`), `HLE` `0.0000 -> 0.1111` (`+11.11 pp`), `cfcolor` `0.6316 -> 0.7368` (`+10.53 pp`), `GSM8K` `0.4167 -> 0.5000` (`+8.33 pp`), `When2Call MCQ` `0.7778 -> 0.8333`, `HellaSwag` `0.9444 -> 1.0000`, `WinoGrande` `0.9444 -> 1.0000`, `BFCL` `0.9474 -> 1.0000` (`field 1.0000`), `BPoMP` `0.8873 -> 0.9155`.
- **`ACOS` (`n=78`, `4,590` fields):** `0.8662` field acc (`Before`) / `0.0000` (Run 1) -> **`0.7906`** field acc (`0.0978` per-review F1 vs `0.1192` `Before`).
- **Key Regressions (`k > 26` & `Retrieval`):** `CLINC150+OOS` `0.8000 -> 0.3857` (`-41.43 pp`), `SGD/SGD-X` `0.5463 -> 0.2292` (`-31.71 pp`), `POP909-CL` `0.2105 -> 0.0000` (`-21.05 pp`), `API-Bank` `0.8947 -> 0.6842` (`-21.05 pp`), `Habermas Machine` `0.5000 -> 0.3333` (`-16.67 pp`), `BANKING77` `0.5072 -> 0.4565` (`-5.07 pp`).

---

## 4. B200 Latency (`independent`, Separate from Accuracy) & Fork Parity Diagnostic

Measured on `64342996` (`1× B200`, `final` step `900`, PyTorch reference `GatedDeltaNet` fallback without `flash-linear-attention` / `causal-conv1d`):

| Workload | `p50` (ms) | `p95` (ms) | Peak VRAM (MB) | Notes |
| --- | ---: | ---: | ---: | --- |
| Canonical `independent` `1q` | **`329.03`** | **`329.22`** | `107,578.6` | `batch_size=8` |
| Canonical `independent` `2q` | **`341.79`** | **`342.01`** | `108,322.4` | `1.04×` of `1q` |
| Canonical `independent` `4q` | **`561.79`** | **`562.00`** | `109,810.2` | `1.71×` of `1q` |
| `1+9q` (`clef_1p9q_shared_state_isolated`) | `oom_skipped` | `oom_skipped` | — | Caught cleanly by `OutOfMemoryError` guard (`77.47 GiB` alloc in `create_compression_mask`) |
| `clef_1q` (`batch_size=1`, `1,867` tok) | `320.06` | `321.53` | `107,570.3` | vs native `before_zeroshot_1q` `326.16 ms` (`p50`) |

- **`trained_fork_parity_diagnostic` (`final`):** `alpha_clef = -0.030377`, `tau_lm = 0.911930`, `top1_all_match = true`, `counterfactual_state_delta = 14.3658` (`counterfactual_delta_ok = true`, `q_health: true -> false`, `q_action: a -> b`). Quarantined `batched_prefix_fork` continues to drift in BF16 (`max_abs_norm_logit_diff_active = 4.168944`, `max_abs_prob_diff_active = 0.132138`).

---

## 5. Infrastructure Teardown & Settled B200 Spend (`$0.00/hr`)

- **Initial launch attempt `64342579`:** `ghcr.io/ericlewis/testforge-train:cu132` failed pull (`unauthorized`), immediately destroyed at **`$0.006`** invoiced storage.
- **Run 2 instance `64342996` (`1× NVIDIA B200`, offer `51575937`, Oregon US, `cuda_max_good=13.0`, `$7.5651/hr` w/ `250 GB` disk):** Launched `2026-12-06T04:19:18Z` (`06:49:01Z` hard reaper armed), synced all checkpoints (`checkpoints/herb_pro_v2_run2`, `checkpoints/herb_pro_v2_run2_leg1`) and receipts (`receipts/herb_pro_v2_run2`) directly **B200 -> HF Bucket**, and destroyed cleanly at **`2026-12-06T06:38:43Z`** (`0` B200 instances remaining, `$0.00/hr` B200 spend).
- **Settled Vast B200 Invoices (`vastai show invoices`):**
  - `64342579`: `$0.006` storage
  - `64342996`: `$17.314` GPU + `$0.151` storage + `$0.249` download + `$0.002` upload = **`$17.716`**
  - **Total Track 2 Run 2 B200 Spend:** **`$17.722`** (within the `$24.00` all-in cap; Vast account credit moved `$214.9803 -> $193.7650`, reflecting concurrent shared-account fleet activity).

---

## Forensic Oversight Addendum (2026-12-06, $0)

Machine-verifiable `$0.00` forensic audit archived in [forensic_oversight_audit.json](./forensic_oversight_audit.json) (`promotion_decision: HOLD_DO_NOT_PROMOTE`, `paid_gpu_spend_usd: 0.0`, `separate_native_pipeline_labeled: true`).

### A. Matched `Before` vs `After` Sub-Question Calibration (`noul=None` Guard Fixed)
Previously `compute_subquestion_calibration_metrics` silently coerced `90` `PhishNChips phishing decisions` `noul` questions with `expected[key] = None` into `gold = False` (`6,619` rows). Guarding `gold is None` leaves **`6,529`** matched questions (`84.36%` of `7,739`; `id_set_identical = true`, exclusions: `choice_null_gold: 1,120` [`582` ToolRet + `538` BRIGHT], `noul_null_gold: 90` [`90` PhishNChips], `imputation_counts: {}`):

| Slice | `n` | `Before` (`acc` / `brier` / `ece` / `soft_nll` / `mean_conf`) | `After` (`acc` / `brier` / `ece` / `soft_nll` / `mean_conf`) |
| --- | ---: | --- | --- |
| `legacy_6619` *(prior `noul=None->False`)* | `6,619` | `0.82354 / 0.27779 / 0.11680 / 0.66720 / 0.94032` | `0.77293 / 0.37174 / 0.16610 / 0.88457 / 0.92952` |
| `clean_all` *(matched intersection)* | `6,529` | `0.82509 / 0.27439 / 0.11502 / 0.65877 / 0.94009` | `0.77363 / 0.36988 / 0.16536 / 0.88058 / 0.92934` |
| `acos_only` | `4,590` | `0.86623 / 0.20396 / 0.08591 / 0.34614 / 0.95121` | `0.79063 / 0.33786 / 0.15667 / 0.63944 / 0.94723` |
| `non_acos` | `1,939` | `0.72769 / 0.44112 / 0.18614 / 1.39884 / 0.91375` | `0.73337 / 0.44567 / 0.18609 / 1.45141 / 0.88699` |
| `k_le_26` | `6,443` | `0.82819 / 0.27013 / 0.11338 / 0.63194 / 0.94156` | `0.77836 / 0.36158 / 0.16204 / 0.83725 / 0.94040` |
| `k_le_26_non_acos` | `1,853` | `0.73394 / 0.43405 / 0.18372 / 1.33988 / 0.91767` | `0.74798 / 0.42035 / 0.17551 / 1.32724 / 0.92348` |
| `k_gt_26` | `86` | `0.59302 / 0.59359 / 0.25089 / 2.66913 / 0.82928` | `0.41860 / 0.99121 / 0.42793 / 4.12693 / 0.10065` |

### B. Independent Qwen4 Tokenizer Replay (`k > 26` Uniform `1/k` Control Retraction)
- **Verified Independent Replay ([qwen4_tokenizer_coverage_replay.json](./qwen4_tokenizer_coverage_replay.json)):** Loaded exact **`Qwen/Qwen4-35B-A3B`** tokenizer (`commit c93e56b88723044caa5fb44d752795e41f7a0cc8`, `subfolder="tokenizer-compat"`, `tokenizer.json` SHA-256 `acfb8b5f1aefe5b6705cb33f4bd82e0525efcd6c26658f26a15397696983262e`, `tiktoken.model` SHA-256 `0962a705e31bbe4a227efd28017240ad97378a5aeb16ea0fa0b818048dda7315`, `vocab_size = 248,077`). Across all `7,739` questions, `7,662` are single-token covered and exactly **`77`** (`k > 26`, missing codes `BQ`/`BZ`/etc.) are multi-token uncovered — **100% by-ID match (`77 / 77`, `0` discrepancies)** with the `control_prob_gold == 1/k` rows (`19` API-Bank `k=53`, `19` BANKING77 `k=77`, `19` CLINC150+OOS `k=151`, `19` POP909-CL `k=129`, `1` ChessBench `k=46` `31:ChessBench-legal-move:ChessBench:test:7d94393530c280a2f1e52bf814d4a259f77bb76a8fb61b04fa8bc01d84e03d81`), while `control_full_vector_available: False` is explicitly tracked separately from coverage because `after_scorecard.json` archives `control_prob_gold` only.
- On those **`77`** uncovered questions under unadapted `alpha_clef = 0.0`, control scored **`2/77`** vs trained **`34/77`**; on the remaining **`9`** single-token covered `ChessBench` rows, control scored **`1/9`** vs trained **`2/9`**. Any claim of large-option training gain over that degenerate `alpha = 0` control is **explicitly retracted**.

### C. Three-Arm Field Accuracy Decomposition (`Native Before` [separate `native_zero_shot` pipeline] vs `Unadapted Clef Control` vs `Run 2 Trained`)
- **`ACOS` (`4,590` fields, `78` reviews):** Native **`3,976`** (`86.62%`, `1/78` exact; `yes 14/20`, `no 3,962/4,570`) -> Unadapted Control **`3,778`** (`82.31%`, `0/78` exact; `yes 17/20`, `no 3,761/4,570`; `-198` fields = **`57.1%` pipeline gap**) -> Run 2 Trained **`3,629`** (`79.06%`, `0/78` exact; `yes 17/20`, `no 3,612/4,570`; `-149` fields = **`42.9%` training shift**).
- **Pooled Non-ACOS (`1,939` valid gold fields):** Under consistent DI `scoring.accepted` (`_score_row_and_fields_detail`, `canonical_score_normalization_impact: 0 score Qs / 0 changed`), Native **`1,412`** (`72.82%`) -> Control **`1,385`** (`71.43%`) -> Trained **`1,423`** (`73.39%`, `+11` vs Native, `+38` vs Control); under strict `pred == expected[key]` (excluding `Habermas Machine` row `50:Habermas-consensus:Habermas-consensus:c9b633fa2b7a034de1b58f46616fad8f` where all 3 arms predicted `"option_2"` inside `accepted=["option_1","option_2"]`), Native **`1,411`** (`72.77%`) -> Control **`1,384`** (`71.38%`) -> Trained **`1,422`** (`73.34%`).
- **Dataset-Balanced Macro (`43` gold datasets / `42` ex-ACOS):** Unified `scoring.accepted`: `43` datasets **`64.77% -> 60.68% -> 63.61%`** (`ex-ACOS 42`: **`64.25% -> 60.16% -> 63.24%`**); strict `expected[key]`: `43` datasets **`64.64% -> 60.55% -> 63.48%`** (`ex-ACOS 42`: **`64.11% -> 60.03% -> 63.11%`**).

### D. Sensitivity Checks *(Not Replacement Baselines)* & Qualification of `+3.08 pp` Non-ACOS Macro Lift
- **Broad `+3.08 pp` (`60.16% -> 63.24%`) Non-ACOS Macro Lift Withdrawn / Qualified:** Because `+3.08 pp` depended on the `77` uncovered `k > 26` rows defaulting to uniform `1/k` under `alpha_clef = 0.0` (`2/77 -> 34/77`), broad claims of a `+3.08 pp` non-ACOS macro gain vs. unadapted Clef are withdrawn.
- **Excluding the `4` wholly flagged `k > 26` datasets (`API-Bank`, `BANKING77`, `CLINC150+OOS`, `POP909-CL`):** `38`-dataset non-ACOS macro vs. unadapted Clef is **`66.22% -> 65.19%` (`-1.03 pp`)**; also excluding `ChessBench` (`37` datasets): **`67.41% -> 66.50%` (`-0.91 pp`)**.
- **Removing only the `77` tagged rows (`1,862` valid non-ACOS fields):** Unadapted Clef **`1,383`** (`74.28%`) -> Run 2 Trained **`1,389`** (`74.60%`, **`+6` fields** vs. `+38` unfiltered).

