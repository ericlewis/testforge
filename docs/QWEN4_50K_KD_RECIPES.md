# Qwen4-35B-A3B 50K Offline KD Compatibility Audit & Wave 1 Recipes

> **Status:** **Validated Offline Prep (`$0`)** · **Machine Spec:** [`configs/recipes/qwen4_50k_kd_wave1.yaml`](../configs/recipes/qwen4_50k_kd_wave1.yaml)  
> **Scope:** Exact code-level compatibility audit and offline recipe wiring consuming `~/bucket/kd_packs/qwen4_35b_a3b_50k/` ([`scripts/generate_qwen4_kd_pack.py`](../scripts/generate_qwen4_kd_pack.py)) into `herb-150m` and `EG2-Omni` (`arm_2g_modulewise`).

---

## 1. Code Compatibility Audit (`origin/main` -> Validated Bridges)

| Interface / Pipeline | Audited Behavior on `origin/main` | Compatibility Finding & Fix Applied |
| :--- | :--- | :--- |
| **`generate_qwen4_kd_pack.py` (`QWEN4_KD_PARQUET_SCHEMA`)** | Emits 25-column zstd Parquet with canonical JSON strings for `state`, `questions`, `gold`, `teacher_probs`, optional `teacher_logits` (`None` when `brief_cot` uses smoothed/hard fallback), `kd_mode`, `valid_mass`, `cot_trace`, `teacher_agrees_with_gold`, `image_bytes`, and `infonce_caption`. Single-letter prompting (`OPTION_ALPHABET`) caps `num_options <= 26`. | Preserved generator schema intact. High-K coverage above 26 options (`27..120+` options) is mixed cleanly via protected High-K replay alongside `qwen4_35b_a3b_50k`. |
| **`herb-150m` Text Loader (`parse_tern_parquet_row` + `losses.py`)** | `parse_tern_parquet_row` (`train_from_scratch.py`) parses nested `questions`/`gold`/`teacher_probs`/`teacher_logits` cleanly, canonicalizes `noul` (`false`/`true`), and `_resolve_teacher_logits_and_probs` handles mixed per-row `has_teacher_logits` + `W-Clip`. However, no standalone offline parquet runner targeted `herb-150m` without an online teacher. | Added shared [`src/testforge/training/qwen4_kd_recipe.py`](../src/testforge/training/qwen4_kd_recipe.py) + [`scripts/train_herb150m_qwen4_kd.py`](../scripts/train_herb150m_qwen4_kd.py) (`--plan-only` / offline `train_lwf_arm`, `WiSE-FT`, `fit_bundle_calibrator_on_val`, `fixed-1k` parity gate vs `42.61` / `43.03`). |
| **`EG2-Omni` Vision Loader (`scripts/train_omni_v3_wave2.py`)** | `normalize_wave2_record()` previously looked only for flat `question` + `options`/`options_json` and returned `None` on every nested Tern/Qwen4 Parquet row (`questions` + `gold`), silently dropping 100% of `qwen4_35b_a3b_50k` VQA rows and discarding `teacher_probs`/`teacher_logits`. | Updated `normalize_wave2_record()` to delegate `QWEN4_KD_PARQUET_SCHEMA` rows cleanly to `qwen4_kd_row_to_vision_record()` while supporting multi-image `image_paths`/`image_bytes_list` and preserving `teacher_probs`/`teacher_logits`. |
| **`EG2-Omni` Trainer (`scripts/train_embeddinggemma2_omni.py`)** | `_compute_decision_batch_loss()` previously evaluated only one-hot `typed_proper_scoring_loss()` with no teacher KL; `_open_vision_image()` opened 1 image; `_compute_contrastive_vision_loss()` sliced `images[0]` even on multi-image inputs. | Added `load_qwen4_vqa_vision_items()`, `load_qwen4_text_kd_items()`, `_open_vision_images()`, multi-image-safe contrastive controls, `--kd-beta`/`--kd-tau`/`--wclip` routing through `logit_distillation_loss`, `--freeze-box-and-audio`, and `--dry-run-config`. |
| **`EG2-Omni` Text Leg (`scripts/train_eg2_text_kd.py`)** | `load_english_text_kd_corpus()` read only fixed legacy paths under `--data-root`; `parsed_example_to_eg2_item()` dropped raw `teacher_logits` and `compute_text_kd_step_loss()` skipped W-Clip protection. | Preserved `teacher_logits_map` in `parsed_example_to_eg2_item()`, integrated `--kd-parquet`, reused `_resolve_teacher_logits_and_probs` (`W-Clip` + logit `tau`), and added `--dry-run-config`. |

### Guardrails Enforced Across Both Waves

1. **`cot_trace` Isolation:** `herb-150m` and `EG2-Omni` are zero-output-token encoders that never receive teacher `cot_trace` text at inference time. Both loaders keep `cot_trace` strictly audit-only (`cot_traces_withheld_from_student_prompt`) and withhold it from student `state` and `question` prompts.
2. **Calibration & `tau` Handling:** When `teacher_logits` is present (`1tok_logprob` or soft `brief_cot`), temperature scaling divides raw logits by `tau`; when `teacher_logits` is `None` (`brief_cot` label fallback), losses automatically use `log(teacher_probs)` while `W-Clip` protects rows where `teacher_agrees_with_gold` is `False`. Post-training calibration on `EG2-Omni` retains [`text_cal_keep_mm_unscaled`](../receipts/her28_arm2g/arm_2g_modality_aware_cal/README.md) (`vision_cal_*`, `audio_cal_*`, and `omni_cal_*` locked to `[0, 0, 0]`).

---

## 2. Track A & Track B Recipes and Baseline Gates

| Track | Runner / Scripts | Anchored Baselines | Key Wave 1 Hyperparameters | Promotion / Parity Gate |
| :--- | :--- | :--- | :--- | :--- |
| **`herb-150m` Text High-K / Reasoning** | [`scripts/train_herb150m_qwen4_kd.py`](../scripts/train_herb150m_qwen4_kd.py) | Official DI `0.3` **`43.03`** (`43.33` `o2`), matched `fixed-1k` **`42.61`**, `negation_noul_v1` `99.06%` | `temp_kl` (`alpha_kd=0.75`, `tau=1.6`, `W-Clip`), `beta_lwf=0.50` (`tau_lwf=2.0`), `steps=2400`, `max_seq_len=16384`, High-K replay (`<=120+` opts), `WiSE-FT` `[0.25, 0.40, 0.60, 1.0]`, `fit_bundle_calibrator_on_val` | Matched `fixed-1k` `incomplete_screen_not_official_di` **`>= 42.61`** + `val_balanced` non-regression before Official `140,178`-row DI run |
| **`EG2-Omni` (`arm_2g_modulewise`) VQA + Multi-Image** | [`scripts/train_eg2_text_kd.py`](../scripts/train_eg2_text_kd.py) + [`scripts/train_embeddinggemma2_omni.py`](../scripts/train_embeddinggemma2_omni.py) + [`scripts/soup_eg2_modulewise.py`](../scripts/soup_eg2_modulewise.py) | Photo Box **`85.62%`** (`5/320` FP), Audio Sealed **`88.33%`** (`0.05213` ECE), Multi-Image Raw **`97.50%`** (`43.00%` `@0/200`), `realworld_vqa` **`62.50%`** | Text leg `beta_kd=0.55`, `tau_kd=1.5`, `W-Clip`, `steps=3000`; VQA/Multi-Image leg `stage2_1_pcgrad_contrastive`, `kd_beta=0.70`, `kd_tau=1.6`, `W-Clip`, `steps=900`, modulewise graft + `text_cal_keep_mm_unscaled` | [`scripts/eval_cert_v2_eg2.py`](../scripts/eval_cert_v2_eg2.py): preserve `85.62%` Photo Box / `88.33%` Audio / `97.50%` Multi-Image + lift `realworld_vqa > 62.50%` |

---

## 3. Single-GPU Vast Time & Cost Estimates (From Read-Only `2026-12-04T22:42Z` Quotes)

Estimates anchor EG2 throughput to [`receipts/c1_v4_full_kd/train_summary.json`](../receipts/c1_v4_full_kd/train_summary.json) (`12,648` steps in `10,201 s` at `19.2K tok/GPU/step`) and verified read-only `vast_fleet.py search` single-GPU quotes:

| Run | Recommended Single-GPU Offer | Hourly Rate | Est. Wall Time | Est. Total Cost | Budget Alternative |
| :--- | :--- | ---: | ---: | ---: | :--- |
| **`herb-150m` Text High-K / Reasoning** (`2,400` steps + `WiSE-FT` + `cal` + `fixed-1k`) | `1x RTX 5090` (`31.8 GiB`, CA, `#63139427`) | `$0.47/hr` | `0.62 hr` | **`$0.29`** | `1x L40S` (`#58081963`, `$0.57/hr`) -> `~$0.35` |
| **`EG2-Omni` (`arm_2g_modulewise`) Text + VQA/Multi-Image + Graft/Cert** (`3,000` + `900` steps) | `1x H200` (`140.4 GiB`, US, `#55289464`) | `$5.26/hr` | `1.51 hr` | **`$7.94`** | `1x L40S` (`#58081963`, `$0.57/hr`, `--grad-checkpoint`) -> `1.66 hr` (**`$0.95`**) |

---

## 4. Dry-Run Verification Commands (`$0`)

```bash
.venv/bin/python scripts/train_herb150m_qwen4_kd.py --plan-only
.venv/bin/python -m pytest tests/test_qwen4_50k_kd_recipes.py tests/test_herb_compression_recipe.py tests/test_eg2_text_kd_and_wiseft.py tests/test_omni_v3_wave2_trainer.py
.venv/bin/python scripts/verify_docs_drift.py --strict
.venv/bin/python scripts/verify_docs_orphans.py --strict
.venv/bin/python scripts/audit_stealth_opsec.py --include-default-playground
```

---

## 5. `10k_snap` Causal KD vs. Gold-Only Comparator Receipt (`2026-12-05`)

- **Matched `fixed-1k` (`1× A100 SXM4`, `2,400` steps):** See [`receipts/her67_150m_qwen4_kd/README.md`](../receipts/her67_150m_qwen4_kd/README.md) — **PR #46 `--preflight-audit`** passed (`34,718` admitted, `1,924` excluded); **Arm B (`Qwen4-CoT` KD + W-Clip, `alpha=1.00`)** scored **`43.05`** (`+0.44` vs `42.61` gate, **`+0.59` DI** vs best Gold-Only `Arm A` `alpha=0.25` `42.46`, **`+1.14` DI** vs `Arm A` `alpha=1.00` `41.91`, parity `-0.03` vs matched `v1.1.4` `43.08`; `breadth_skill=39.75`, `non-ACOS` `0.5548` row / `0.4274` field, `ECE=0.02641`). Full `text_25k` promotion remains gated on completing the remaining `text_25k` shard + `Official 140K DI 0.3` + `sealed_gate`.

---

## 7. Full `text_25k` (`23,765` Rows) + Knowledge-Preserving Replay Receipt (`2026-12-06`)

- **Matched `fixed-1k` + `sealed_gate` (`1× A100 SXM4`, `2,600` steps, `$0.837` settled):** See [`receipts/her67_150m_qwen4_kd_25k/README.md`](../receipts/her67_150m_qwen4_kd_25k/README.md) — **PR #46 `--preflight-audit`** passed (`55,765` admitted across `text_25k` + `8,000` High-K + `24,000` Knowledge/Arts/Statemachine replay mix, `1,105` excluded, `0` leaks). Best `WiSE-FT` blend (`alpha=0.80`) clears `42.61` (**`42.91`**, `+0.30`), lifts `Language Understanding` (`40.08 -> 41.93`) and `sealed_gate` `negation` (`noul` `70.0% -> 78.0%`), and restores `Home appliance simulator` (`0.1579`), **but misses matched `v1.1.4` (`43.08`, `-0.17` DI) and regresses on `sealed_gate` (`3/10` PASS vs `v1.1.4` `5/10` PASS; `Order Flip` `6.40% -> 9.60%`)**. Verdict: **`HOLD_DO_NOT_PROMOTE`** (skipped `Official 140K DI 0.3`; keep `v1.1.4` in production pending permutation-KL invariance + `API-Bank`/`SGD` replay protection).

---

## 6. `EG2-Omni` Wave 1 `Qwen4-25K` VQA KD vs. Gold-Only Comparator Receipt (`2026-12-05`)

- **Matched 2-Arm Ablation (`1× A100 SXM4`, `600` steps from `arm_2g_modulewise`):** See [`receipts/her68_eg2_vqa_kd/README.md`](../receipts/her68_eg2_vqa_kd/README.md) — **PR #46 `--preflight-audit`** passed (`gate_pass: true`, `24,999 / 24,999` Qwen4 VQA rows admitted, `0` excluded). Relative to matched **Gold-Only `Arm A`** (`--kd-beta 0.0 --no-wclip`), bundled **Qwen4 KD + W-Clip `Arm B`** (`--kd-beta 0.70 --kd-tau 1.6 --wclip`) gains **`+5.00 pp`** on `realworld_multimodal_v2` (`0.6000` vs `0.5500`; gains across all 4 splits including `chartqa_val` `0.6250 -> 0.6750`), **`+1.08 DI`** on `fixed-1k` (`10.73` vs `9.65`), **`+0.83 pp`** on `audio_decision_sealed_v1` (`0.88750` vs `0.87917`), and **`+1.50 pp`** on Multi-Image Box raw `Acc@50` (`0.9850` vs `0.9700`). However, both 600-step runs regress vs untrained `Base arm_2g_modulewise` (`RW-V2` `0.6250`, `fixed-1k` DI `15.54`, `MIB Box` frozen `tau_dev_0fp` FP `0/200 -> 7/200`); hold promotion pending replay/text rebalancing or WiSE-FT souping.
