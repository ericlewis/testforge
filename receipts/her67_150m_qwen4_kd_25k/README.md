# `Herb-150M` (`v1.1.5` Candidate) Full `text_25k` `Qwen4-CoT` KD + Knowledge-Preserving Replay Receipt (`2026-12-06`)

> **Compute Provenance (`$0` Hub Relay):** Vast.ai instance `64342733` (`her67-150m-qwen4-25k`, offer `31632908`, `1× NVIDIA A100 SXM4 40GB`, `$0.6667/hr` compute / `$0.6944/hr` `dph_total`), `origin/main@fdf1fd1`, started `2026-12-06T04:16:29Z` -> destroyed **`2026-12-06T05:29:13Z`** (`72m44s` wall / `1.203 hr` billed compute, **settled invoice `$0.837`** = `$0.802` GPU + `$0.034` storage + `$0.001` download vs `$4.00` cap and `2h17m` before `07:46:29Z` reaper; instance spend **`$0.00/hr`** post-destroy; shared account credit `$214.98 -> $202.53` also reflects concurrent peer B200 runs `64342976` `$2.605` and `64342996` `$8.998`).
> **HF Bucket Archive:** `hf://buckets/ericlewis/tern-decisions-master-v20-bucket/research/her67_150m_qwen4_kd_25k/` (`65/65` files synced cleanly, including `winning_checkpoint/` `wise_a080` + full scorecards/logs).
> **Honest Gate & Promotion Verdict:** **`HOLD_DO_NOT_PROMOTE` (Keep `Herb-150M v1.1.4` in Production).** Using the full `23,765`-row `qwen4_35b_a3b_text_25k.parquet` pack plus a `24,000`-row Knowledge/Arts/Statemachine-preserving replay mix and `8,000`-row High-K replay (`55,765` total admitted rows), the best `WiSE-FT` blend (`alpha=0.80`) **clears the legacy `42.61` `fixed-1k` screen (`42.91`, `+0.30`)**, **restores `Home appliance simulator` (`0.1053 -> 0.1579`) and boosts `Language Understanding` (`40.08 -> 41.93`, `+1.85 pp`) + `sealed_gate` `negation` (`noul`) accuracy (`70.0% -> 78.0%`, `+8.0 pp`)**, and reduces `UUID` flip rate (`14.00% -> 11.60%`). However, it **misses the matched `v1.1.4` `fixed-1k` baseline (`42.91` vs `43.08`, `-0.17 pp`; `breadth_skill` `39.77` vs `40.05`)** and **regresses on `sealed_gate` (`3/10` PASS vs `v1.1.4` `5/10` PASS; `Order Flip` `6.40% -> 9.60%`, `o4-o1` gap `0.70 -> 1.30 pp`, `ECE` `0.1143 -> 0.1279`)**. Per pre-registered stop rules, `Official 140K DI 0.3` was skipped (`CLEARS_V114=0`).

---

## 1. PR #46 `--preflight-audit` (`preflight_audit.json`) & Knowledge-Preserving Replay Mix

- **Base Checkpoint:** `ericlewis/herb-150m` (`v1.1.4` via `fast_cache/herb_150m_v114_weights.tar.zst`, `SHA256SUMS` verified).
- **Preflight Gate:** **`gate_pass: true`** (`0` failure reasons) across all 4 mandatory holdout registries (`eval_firewall` `eb26b906...`, `fixed1k` `387109a2...`, `sealed_gate` `4d49fc98...`, `cert_manifest_0` `a6c531ac...`):
  - **`kd`** (`qwen4_35b_a3b_text_25k.parquet`, `sha256: 812c3fcb0125c4308c3b4e2a3b058dcda9a257bde2a75cfb3f4b39cb4d52ce1d`): **`23,765`** admitted (`0` dropped; `95.06%` generation yield: `18,490` `brief_cot` @ `0.9642` teacher-gold agreement + `5,275` `1tok_logprob` @ `0.8326`, `valid_mass_mean=0.9997`).
  - **`high_k_replay`** (`replay_longctx_48000.parquet`, `sha256: f4fd521598678c3dd0c5c8b3425c51bec139a24fea173724aa2b4ba6cb5c0bff`): `47,146` clean -> **`8,000`** sampled (`854` scrubbed: `602 blocked_eval_hash`, `252 blocked_source`).
  - **`replay`** (`replay_knowledge_mix.parquet`, `28,000` deterministic `seed=20261204` rows, `sha256: 3cffb090fb2bc193803d7bc28599139754264063716822826693a19423273906` mixing `10,000` `replay_combined_40000` across `518` sources + `10,000` `v26_knowledge_arts_120k_karpo_kd` across `12` Knowledge/Arts sources + `6,000` `v39_arts_math_60k_karpo_kd` incl. `375` `synthetic_music_v37` / `synthetic_color_v37` / `synthetic_narrative_v37` / `synthetic_stem_v37` + `2,000` `v36_universal_statemachine_96k` across `12` domains): `27,749` clean -> **`24,000`** sampled (`251` scrubbed: `104 blocked_eval_hash`, `147 blocked_source`).
  - **Total Admitted:** **`55,765`** rows (`98,660` before cap, `1,105` blocked rows scrubbed; `0` leaks).
- **Training Schedule (`scripts/train_herb150m_qwen4_kd.py`):** `max_steps=2600`, `batch_size=16`, `grad_accum=2`, `max_seq_len=16384`, `max_tokens_per_batch=16384`, `encoder_lr=1.0e-5`, `head_lr=4.0e-5`, `llrd=0.85`, `freeze_below_layer=4`, `distill_mode=temp_kl`, `alpha_kd=0.75`, `tau=1.6`, `beta_lwf=0.50`, `tau_lwf=2.0`, `disagreement_policy=wclip`, `min_valid_mass=0.95`, `seed=20261204`, `WiSE-FT=[0.25, 0.40, 0.60, 0.80, 1.0]`, plus `fit_bundle_calibrator_on_val` on `eval_cal/v11_val_balanced.parquet` (`sha256: 876c2e04...`). Training & eval ran in `2,060.42s` (`target_pretok=31,765`, `replay_pretok=55,627`, `pretok_s=138.69`, `mean_kd_loss=0.51564`, `mean_lwf_loss=0.06295`, `mean_perm_loss=0.0`) with `USE_HUB_KERNELS=NO HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1`.

---

## 2. Matched `fixed-1k` Sweep (`DI 0.3`, `incomplete_screen_not_official_di`, `o1`, `n=1,000` / `7,739` fields / `6,619` cal sub-Qs)

| Configuration | `WiSE-FT` `alpha` | `balanced_skill` (`DI`) | `balanced_raw` | `breadth_skill` | `non-ACOS` Row / Field (`922` / `3,149`) | `ACOS` Row / Field (`78` / `4,590`) | Sub-Q `ECE` | Sub-Q `Brier` | `42.61` Gate | `> 43.08` Gate |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | :---: |
| **`v1.1.4` Legacy Screen Ref** | — | `42.61` | `54.41` | — | — | — | — | — | Anchor | — |
| **`v1.1.4` Matched Baseline** (`flex_attention`, `o1`) | — | **`43.08`** | **`54.73`** | **`40.05`** | **`0.5568`** / **`0.4274`** | **`0.7179`** / `0.9924` | **`0.02424`** | **`0.13502`** | — | Baseline |
| **`25K` `Qwen4-CoT` KD + Knowledge Mix** | `0.25` | `42.34` | `54.30` | `39.19` | `0.5536` / `0.4268` | `0.7179` / `0.9924` | `0.02503` | `0.13544` | `FAIL` | `FAIL` |
| **`25K` `Qwen4-CoT` KD + Knowledge Mix** | `0.40` | `42.17` | `54.04` | `39.02` | `0.5504` / `0.4262` | `0.7179` / `0.9926` | `0.02528` | `0.13595` | `FAIL` | `FAIL` |
| **`25K` `Qwen4-CoT` KD + Knowledge Mix** | `0.60` | `41.92` | `53.69` | `38.76` | `0.5460` / `0.4252` | `0.7051` / `0.9924` | `0.02630` | `0.13646` | `FAIL` | `FAIL` |
| **`25K` `Qwen4-CoT` KD + Knowledge Mix** | **`0.80` *(Best)*** | **`42.91`** | **`54.19`** | **`39.77`** | `0.5492` / `0.4258` | `0.7051` / `0.9924` | `0.02611` | `0.13701` | **`PASS`** | **`FAIL (-0.17)`** |
| **`25K` `Qwen4-CoT` KD + Knowledge Mix** | `1.00` (`donor_raw`) | `42.43` | `53.75` | `38.97` | `0.5459` / `0.4249` | `0.7051` / `0.9924` | `0.02678` | `0.13748` | `FAIL` | `FAIL (-0.65)` |

### Area Breakdown & Slice Comparison (`best alpha=0.80` & `alpha=1.00` vs. Matched `v1.1.4`)

- **Area `skill` (`v1.1.4` -> `25K alpha=0.80` / `alpha=1.00`):** `knowledge` `19.11 -> 18.18 / 16.65`, `language` `40.08 ->` **`41.93 / 41.89`** (`+1.85 pp`), `retrieval` `63.61 -> 63.37 / 63.38`, `tools` `61.33 -> 60.23 / 60.26`, `arts` `38.34 -> 36.76 / 35.89`.
- **Where Knowledge/Arts replay helped vs. `10k_snap` (`43.05` raw, `MMLU-Pro 0.1667`, `POP909-CL 0.1579`, `Home appliance 0.1053`):**
  - Restored `Home appliance simulator` to exact `v1.1.4` parity (`0.1579` on both `a080` and `a100`), recovered `POP909-CL` to `0.2632` at `a100` (`0.2105` at `a080`), recovered `MMLU-Pro` halfway (`0.1667 -> 0.2222` at `a080`), lifted `ARC-Easy` (`0.4444 -> 0.5000` at `a100`), `ANLI` (`0.6316 -> 0.6842`), `Habermas Machine` (`0.3889 -> 0.4444`, bench skill `30.89 -> 43.46`, `+12.57 pp`), `WinoGrande` (`0.8889 -> 0.9444` at `a100`), and `iSarcasmEval` (`0.7315 -> 0.7407`), while holding `BFCL` (`0.8421`), `BANKING77` (`0.7895`), `MMLU` (`0.4444`), and `CRUXEval` (`0.2222`).
- **Regressions keeping `a080` below `v1.1.4` (`42.91` vs `43.08`, `-0.17 pp`):** `API-Bank` (`0.7368 -> 0.6842`), `SGD/SGD-X` (`0.2632 -> 0.2105` at `a080`, `0.1579` at `a100`), `GPQA Diamond` (`0.1667 -> 0.1111` at `a080`), `FinEntity` (`0.8056 -> 0.7500`), `CLadder` (`0.4444 -> 0.3889`), `cfcolor` (`0.7368 -> 0.6842`), `GSM8K` (`0.2222 -> 0.1944`), and `ACOS` (`0.7179 -> 0.7051`, `-1` of `78` rows).

---

## 3. Matched `sealed_gate` Diagnostic (`250` Families / `2,250` Rows, `scripts/eval_invariance_stress_v1.py`)

| Checkpoint | Gates Passed | Exact Repeat Flip | Choice-Order Flip (`<=8%`) | Option Rename Flip (`<=5%`) | UUID Flip (`<=3%`) | Paraphrase Flip (`<=8%`) | CF Both-OK (`>=85%`) | `o1 -> o4` Acc (`\|gap\| <= 1.0pp`) | `negation` (`noul`) Acc | Overall Norm Skill | Overall `Brier` | Overall `ECE` (`<=0.06`) |
| --- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`v1.1.4` Baseline** | **`5/10`** (`NO-GO`) | `0.00%` (`PASS`) | **`6.40%`** (`PASS`) | `4.00%` (`PASS`) | `14.00%` (`FAIL`) | **`14.40%`** (`FAIL`) | **`60.40%`** (`FAIL`) | `76.10% -> 76.80%` (`0.70pp`, `PASS`) | `70.0%` | **`0.649`** | **`0.3806`** | **`0.1143`** (`FAIL`) |
| **`25K wise_a080` *(Best `fixed-1k`)*** | `3/10` (`NO-GO`) | `0.00%` (`PASS`) | `9.60%` (`FAIL`) | `4.00%` (`PASS`) | **`11.60%`** (`FAIL`) | `15.20%` (`FAIL`) | `59.60%` (`FAIL`) | `74.70% -> 76.00%` (`1.30pp`, `FAIL`) | **`78.0%`** | `0.645` | `0.3876` | `0.1279` (`FAIL`) |
| **`25K donor_raw` (`a100`)** | `3/10` (`NO-GO`) | `0.00%` (`PASS`) | `10.00%` (`FAIL`) | **`3.60%`** (`PASS`) | **`11.60%`** (`FAIL`) | `15.20%` (`FAIL`) | `59.20%` (`FAIL`) | `74.20% -> 75.60%` (`1.40pp`, `FAIL`) | **`78.0%`** | `0.641` | `0.3899` | `0.1187` (`FAIL`) |

- **Root Cause & Next Iteration Guidance:** `train_herb150m_qwen4_kd.py` ran single-order (`mean_perm_loss=0.0`, `perm_pairs_seen=0`) without counterfactual or choice-order permutation KL invariance regularization; consequently, single-order KD lifted `negation` (`+8.0 pp`) and `Language Understanding` (`+1.85 pp`) while widening `Choice-Order Flip` (`6.40% -> 9.60%`) and `o4 - o1` gap (`0.70 -> 1.30 pp`). Future `v1.1.5` candidates should pair full `text_25k` KD with multi-order permutation-KL (`perm_pairs`) plus targeted `API-Bank` / `SGD` / `ACOS` replay protection before running `Official 140K DI 0.3`.

---

## 4. Staged HF Bucket Checkpoint & Committed Receipts

- **HF Bucket Checkpoint (`wise_a080`):** `hf://buckets/ericlewis/tern-decisions-master-v20-bucket/research/her67_150m_qwen4_kd_25k/winning_checkpoint/` (`model.safetensors` `sha256: 76a45bca823049eed567a230951130bc090202828736ac637828151d5c053fee`, `joint_head.safetensors` `sha256: 63e3ef09c1e14d1465be6071b8bfdca64d63f8badbf65279dcac8cc55178b6f8`, `cal_a=[0.307522192465439, -0.1183023475109485, 0.40452608800641315]`, `cal_b=[-0.027331011762408, 0.32599111350612053, 0.0]`).
- [`her67_25k_comparison_scorecard.json`](her67_25k_comparison_scorecard.json) — full matched `v1.1.4` + 5-point `WiSE-FT` (`0.25, 0.40, 0.60, 0.80, 1.00`) `fixed-1k` scorecards, `non-ACOS` / `ACOS` splits, and `subquestion_calibration` metrics
- [`preflight_audit.json`](preflight_audit.json) — PR #46 fail-closed holdout firewall audit (`55,765` admitted, `1,105` excluded, `0` leaks)
- [`sealed_gate_v114_baseline.md`](sealed_gate_v114_baseline.md) / [`sealed_gate_v114_baseline.json`](sealed_gate_v114_baseline.json) — matched `v1.1.4` `sealed_gate` (`5/10` PASS)
- [`sealed_gate_best_a080.md`](sealed_gate_best_a080.md) / [`sealed_gate_best_a080.json`](sealed_gate_best_a080.json) — `25K` `wise_a080` `sealed_gate` (`3/10` PASS)
- [`sealed_gate_runner_a100.md`](sealed_gate_runner_a100.md) / [`sealed_gate_runner_a100.json`](sealed_gate_runner_a100.json) — `25K` `donor_raw` (`a100`) `sealed_gate` (`3/10` PASS)
- [`winning_checkpoint_meta.json`](winning_checkpoint_meta.json) & [`winning_checkpoint_SHA256SUMS`](winning_checkpoint_SHA256SUMS) — checkpoint metadata & SHA-256 verification ledger
- [`SHA256SUMS`](SHA256SUMS) — SHA-256 verification ledger for all local receipt artifacts
