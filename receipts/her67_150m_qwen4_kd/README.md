# `Herb-150M` (`v1.1.5` Candidate) `Qwen4-CoT` Offline KD vs. Matched Gold-Only Comparator (`2026-12-05`)

> **Compute Provenance (`$0` Hub Relay):** Vast.ai instance `64231613` (`her67-150m-kd`, offer `64076193`, `1× NVIDIA A100 SXM4 40GB`, `$0.5347/hr` compute / `$0.57/hr` `dph_total`), `origin/main@8693ebb`, started `2026-12-05T11:22:54Z` -> destroyed **`2026-12-05T13:23:39Z`** (`2.0125 hr` / `120.75 min`, **`~$1.15` estimated node cost** within `$4.00` cap & `21m21s` before `13:45:00Z` deadline; Cluster 4 spend verified **`$0.00/hr`** post-destroy; account-wide Vast credit `$238.59 -> $217.91` shared concurrently across 3 unrelated peer instances `64223884`, `64231390`, `64239522`).
> **HF Bucket Archive:** `hf://buckets/ericlewis/tern-decisions-master-v20-bucket/research/her67_150m_qwen4_kd/` (`67/67` files, `652 MB`, including `winning_checkpoint/` + full scorecards/logs).
> **Honest Gate & Promotion Verdict:** **`Arm B` (`Qwen4-CoT` KD + W-Clip, `alpha=1.00`) clears the `42.61` `fixed-1k` screen gate (`43.05`, `+0.44` vs `42.61`) and decisively beats the matched Gold-Only Comparator (`Arm A`: `0/4` survived `42.61`, `+0.59` vs best `Arm A` `alpha=0.25` `42.46`, `+1.14` vs `Arm A` `alpha=1.00` `41.91`)**. However, against the **matched `native_di03_8gpu` `v1.1.4` run (`43.08`, `breadth_skill=40.05`, `ECE=0.02424`)**, the `10.7K`-row partial-pack `Arm B` (`alpha=1.00`) achieves parity (`43.05`, `-0.03` DI, `breadth_skill=39.75`, `non-ACOS` field accuracy `0.4274` vs `0.4274`, `ECE=0.02641`) rather than a strict net upgrade over `v1.1.4`. **Status:** Staged as the **`10k_snap` causal KD ablation proof (`v1.1.5` candidate)**; hold production promotion until full `text_25k` training + `Official 140K DI 0.3` + `sealed_gate`.

---

## 1. PR #46 `--preflight-audit` (`preflight_audit.json`) & Shared Setup

- **Base Checkpoint:** `ericlewis/herb-150m` (`v1.1.4`, Hub SHA `33590c4daff703b2774b86b01f0047e78827613f`, BF16 `model.safetensors` `13591ff9f1fe83d20800290d1f8493df8ea8144579a081a260cd06625731c272`, `joint_head.safetensors` `347b7cdd9f9d061e4d7022a62531d15d6f38199ac17fe6e71f80d11c4f4748fc`).
- **Preflight Gate:** **`gate_pass: true`** (`0` failure reasons) across all 4 mandatory holdout registries (`eval_firewall` `eb26b906...`, `fixed1k` `387109a2...`, `sealed_gate` `4d49fc98...`, `cert_manifest_0` `a6c531ac...`):
  - **`kd`** (`qwen4_35b_a3b_text_10k_snap.parquet`, `sha256: bded5c44bad55a313f7bbd4efae98a7d9a838f731db27fdaf013b9bee16ad48a`): `10,718` admitted (`0` dropped).
  - **`high_k_replay`** (`replay_longctx_48000.parquet`): `47,146` passed -> **`8,000`** sampled (`854` dropped: `602 blocked_eval_hash`, `252 blocked_source`).
  - **`replay`** (`replay_combined_40000.parquet`): `38,930` passed -> **`16,000`** sampled (`1,070` dropped: `648 blocked_eval_hash`, `422 blocked_source`).
  - **Total Admitted:** **`34,718`** (`1,924` blocked rows stripped).
- **Matched Training Schedule (`scripts/train_herb150m_qwen4_kd.py`):** `max_steps=2400`, `batch_size=16`, `grad_accum=2`, `max_seq_len=16384`, `max_tokens_per_batch=16384`, `encoder_lr=1.0e-5`, `head_lr=4.0e-5`, `llrd=0.85`, `freeze_below_layer=4`, `distill_mode=temp_kl`, `beta_lwf=0.50`, `tau_lwf=2.0`, `disagreement_policy=wclip`, `min_valid_mass=0.95`, `seed=20261204`, `WiSE-FT=[0.25, 0.40, 0.60, 1.0]`, plus `fit_bundle_calibrator_on_val` on `eval_cal/v11_val_balanced.parquet` (`3,475` rows). Note: training ran with `USE_HUB_KERNELS=NO HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1` to avoid `transformers` Hub `kernels-community/rotary` rate-limit errors.

---

## 2. Matched Two-Arm `fixed-1k` (`DI 0.3`, `incomplete_screen_not_official_di`, `o1`, `n=1,000` / `7,739` fields / `6,619` cal sub-Qs)

| Configuration | `WiSE-FT` `alpha` | `balanced_skill` (`DI`) | `balanced_raw` | `breadth_skill` | `non-ACOS` Row / Field (`922` / `3,149`) | `ACOS` Row / Field (`78` / `4,590`) | Sub-Q `ECE` | Sub-Q `Brier` | `42.61` Gate |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| **`v1.1.4` Legacy Screen Ref** | — | `42.61` | `54.41` | — | — | — | — | — | Anchor |
| **`v1.1.4` Matched Baseline** (`flex_attention`, `o1`) | — | **`43.08`** | `54.73` | **`40.05`** | `0.5568` / **`0.4274`** | `0.7179` / `0.9924` | **`0.02424`** | **`0.13502`** | — |
| **Arm A: Gold-Only** (`--alpha-kd 0.0`) | **`0.25`** *(best A)* | `42.46` | `54.17` | `39.55` | `0.5524` / `0.4258` | `0.7179` / `0.9924` | `0.02681` | `0.13598` | `FAIL` |
| **Arm A: Gold-Only** (`--alpha-kd 0.0`) | `0.40` | `42.26` | `54.11` | `39.26` | `0.5522` / `0.4249` | `0.7179` / `0.9926` | `0.02800` | `0.13674` | `FAIL` |
| **Arm A: Gold-Only** (`--alpha-kd 0.0`) | `0.60` | `41.94` | `53.83` | `39.08` | `0.5527` / `0.4262` | `0.7179` / `0.9926` | `0.02959` | `0.13776` | `FAIL` |
| **Arm A: Gold-Only** (`--alpha-kd 0.0`) | `1.00` | `41.91` | `53.70` | `38.97` | `0.5482` / `0.4233` | `0.7308` / `0.9935` | `0.03225` | `0.14041` | `FAIL` |
| **Arm B: `Qwen4-CoT` KD + W-Clip** (`--alpha-kd 0.75 --tau 1.6`) | `0.25` | `42.38` | `54.07` | `39.34` | `0.5527` / `0.4265` | `0.7179` / `0.9924` | `0.02552` | `0.13569` | `FAIL` |
| **Arm B: `Qwen4-CoT` KD + W-Clip** (`--alpha-kd 0.75 --tau 1.6`) | `0.40` | `42.50` | `54.14` | `39.36` | `0.5529` / `0.4271` | `0.7179` / `0.9924` | `0.02561` | `0.13617` | `FAIL` |
| **Arm B: `Qwen4-CoT` KD + W-Clip** (`--alpha-kd 0.75 --tau 1.6`) | `0.60` | `42.20` | `54.18` | `39.06` | `0.5549` / `0.4271` | `0.7179` / `0.9928` | `0.02561` | `0.13684` | `FAIL` |
| **Arm B: `Qwen4-CoT` KD + W-Clip** (`--alpha-kd 0.75 --tau 1.6`) | **`1.00` *(Winner)*** | **`43.05`** | **`54.45`** | **`39.75`** | **`0.5548` / `0.4274`** | `0.7179` / `0.9928` | **`0.02641`** | `0.13876` | **`PASS`** |

### Key Matched Deltas (`Arm B alpha=1.00` vs. Best `Arm A alpha=0.25` & Matched `v1.1.4`)

- **Causal KD Lift (`Arm B alpha=1.00` minus Best `Arm A alpha=0.25`):** **`+0.59` DI** (`43.05` vs `42.46`; **`+1.14` DI** vs `Arm A alpha=1.00` `41.91`), **`+0.20` `breadth_skill`** (`39.75` vs `39.55`), **`+0.0024`** `non-ACOS` macro row score / **`+0.0016`** `non-ACOS` field accuracy, and **`-0.00040` better `ECE`** (`0.02641` vs `0.02681`; `-0.00584` vs `Arm A alpha=1.00`).
- **Slice Drivers (`Arm B alpha=1.00` vs. Matched `v1.1.4` / Best `Arm A`):**
  - Gains: `Language Understanding` area **`40.08 -> 42.29`**, `BFCL` (`0.8421 -> 0.8947`), `BANKING77` (`0.7895 -> 0.8421`), `WinoGrande` (`0.8889 -> 0.9444`), `iSarcasmEval` (`0.7315 -> 0.8056`), `CRUXEval` (`0.2222 -> 0.2778`), `ANLI` (`0.6316 -> 0.6842`), `MMLU` (`0.4444 -> 0.5000`).
  - Regressions holding total `DI` at `43.05` (`-0.03` vs matched `v1.1.4`): `Knowledge & Reasoning` area `19.11 -> 17.86`, `MMLU-Pro` (`0.2778 -> 0.1667`), `POP909-CL` (`0.2632 -> 0.1579`), `Home appliance simulator` (`0.1579 -> 0.1053`), `GSM8K` (`0.2222 -> 0.1944`).

---

## 3. Winning Checkpoint & Committed Receipts

- **HF Bucket Checkpoint:** `hf://buckets/ericlewis/tern-decisions-master-v20-bucket/research/her67_150m_qwen4_kd/winning_checkpoint/` (`model.safetensors` `sha256: 3838649852a29e92a9d2354b78bb860d5bc8354f8e97c98206b08a7e87cf3211`, `joint_head.safetensors` `sha256: 092757e154df3f101154476cc8ebbd6dcc4ab7271fe075c1b12cdfdf6acdd777`, `cal_a=[0.35387060421426647, -0.05913381720007968, 0.42680862897060917]`, `cal_b=[-0.01647682689718013, 0.337701405502846, 0.0]`).
- [`her67_comparison_scorecard.json`](her67_comparison_scorecard.json) — full matched `v1.1.4` + `Arm A` (4 alphas) + `Arm B` (4 alphas) `fixed-1k` scorecards, `non-ACOS` decomposition, and `subquestion_calibration` metrics
- [`preflight_audit.json`](preflight_audit.json) — PR #46 fail-closed holdout firewall audit (`34,718` admitted, `1,924` excluded)
- [`winning_checkpoint_meta.json`](winning_checkpoint_meta.json) & [`winning_checkpoint_SHA256SUMS`](winning_checkpoint_SHA256SUMS) — winning checkpoint pointer & SHA-256 verification ledger
- [`SHA256SUMS`](SHA256SUMS) — SHA-256 verification ledger for all local receipt artifacts
