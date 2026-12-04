# Qwen4-35B-A3B + Clef `HybridSetAttentionHead` Before → After Experiment (`HER-63`)

Controlled Before → After experiment pairing frozen BF16 `Qwen/Qwen4-35B-A3B` (`55,964,637,040` frozen params, `0` trainable backbone params) with a trainable FP32 `HybridSetAttentionHead` (`8,188,843` params, `~31.2 MiB` safetensors) tapping the 10 QSA `full_attention` layers `[3, 7, 11, 15, 19, 23, 27, 31, 35, 39]` (`hc_count=4` folded to `H=2048`, `lm_head` completely bypassed).

> [!IMPORTANT]
> **Warm-Restart & Scope Disclosures:**
> - **Incomplete Screen Tag (`panel_scope: incomplete_screen_not_official_di`):** All Decision Index 0.3 figures come from the matched `1,000`-row `fixed-1k.jsonl.gz` screen (`1,000 / 109,759` rows) evaluated against the full `DI 0.3` English catalog metadata (`42` benchmarks / `136,914` English rows + `3,264` non-English rows = `140,178` scoreable suite rows) and are **not** official full-panel Decision Index 0.3 runs.
> - **Warm Restart Disposition (`After` = step `3,423`):** An uninterrupted run from step `0` (`e22b503`, `--max-seq-len 8192`) halted past step `1,775` with `ValueError: Input length 12012 exceeds max_seq_len=8192`. Training **warm-restarted** from `ckpt_step_1000` on `b4f9e24` with `--init-clef-ckpt`, `--start-step 1000`, `--max-seq-len 16384`, and `--max-wall-seconds 3600`, reaching **step `3,423 / 3,500`** (`0` singleton overflow skips, final LR `5.29e-05`). Both `step 1,000` (initial segment) and `step 3,423` (warm-restart final) are reported alongside `Before`.
> - **RW-V2 Tokenizer Audit Qualification:** Under the unpinned local `/workspace/Qwen4-35B-A3B` tokenizer snapshot present on `64114688` at run time (`0 / 160` multi-token or shared first-token option codes), **no immutable HF repository commit SHA or tokenizer file digest was recorded in the committed artifacts or logs before teardown**; accordingly, the `0 / 160` option-prefix audit is **not reproducibly pinned to an immutable `Qwen/Qwen4-35B-A3B` tokenizer commit SHA or file hash**.

---

## 1. Before → After Matched Scorecard (`fixed-1k` `1,000` rows + `RW-V2` `160` images)

### 1.1 `fixed-1k` (`DI 0.3` Incomplete Screen — Exact Matched `1,000` Rows / `7,739` Subquestions)

| Metric | Before (Zero-Shot Logprob) | After (`ckpt_step_1000`, Init) | After (`final` Step `3,423`, Warm Restart) | Δ (Before → Final) |
| --- | ---: | ---: | ---: | ---: |
| `decision_index` (`incomplete_screen`) | **34.26** | 28.37 | 29.19 | -5.07 |
| `raw_index` / `breadth_skill` | 38.93 / 32.16 | 35.06 / 26.77 | 35.80 / 27.16 | -3.13 / -5.00 |
| English Breakout Mean Raw % (`1,000`-row screen, `42`-BM catalog) | 62.02% | 54.54% | 53.58% | -8.44 pp |
| English Breakout Weighted Skill % (`1,000`-row screen) | 52.55% | 42.02% | 41.20% | -11.35 pp |
| `macro_row_score` (`1,000` rows) | 0.5938 | 0.5475 | 0.5410 | -0.0528 |
| `micro_field_accuracy` (`7,739` fields) | 0.7013 | 0.5355 | 0.5242 | -0.1771 |
| **DI Area: Tools & Automation (`skill`)** | 0.3539 | 0.3969 | **0.4049** | **+0.0510** |
| **DI Area: Arts & Human Taste (`skill`)** | 0.0625 | **0.0741** | **0.0741** | **+0.0116** |
| Subquestion Acc (`n=6,619` eligible) | 0.82943 | 0.63454 | 0.62064 | -0.20879 |
| Subquestion `ECE` (`n=6,619` eligible; Acc/Brier/NLL worse) | 0.11283 | 0.01305 | 0.11803 | +0.00520 |
| Subquestion `Brier` (`n=6,619` eligible) | 0.27070 | 0.44834 | 0.48738 | +0.21668 |
| Subquestion `soft_nll` (`n=6,619` eligible) | 0.65935 | 0.69988 | 0.77935 | +0.12000 |

### 1.2 Target Headline & Notable `fixed-1k` Benchmarks

| Benchmark | Rows / Fields | Before | After (`step 1,000`) | After (`step 3,423`) | Δ (Before → Final) |
| --- | --- | ---: | ---: | ---: | ---: |
| **Home Appliance Simulator** (`case_exact`) | 19 / 344 | 0.2105 | 0.3684 | **0.4211** | **+21.06 pp** (`field 0.9099 -> 0.9535`) |
| **GSM8K** (`GSM8K-10` / `GSM8K-4`) | 36 / 36 | 0.5000 (`0.4444`/`0.5556`) | 0.6389 (`0.5556`/`0.7222`) | **0.6667** (`0.6111`/`0.7222`) | **+16.67 pp** |
| **Amazon ESCI** | 18 / 18 | 0.4444 | **0.6111** | **0.6111** | **+16.67 pp** |
| **MMLU-Pro** | 18 / 18 | 0.5556 | **0.7222** | 0.6667 | **+11.11 pp** |
| **CRUXEval** | 18 / 18 | 0.3889 | 0.3333 | **0.5000** | **+11.11 pp** |
| **iSarcasmEval** | 18 / 68 | 0.6296 | **0.7500** | 0.7407 | **+11.11 pp** |
| **cfcolor** | 19 / 19 | 0.6316 | **0.7895** | 0.7368 | **+10.52 pp** |
| **API-Bank** | 19 / 19 | 0.8947 | 0.8947 | **0.9474** | **+5.27 pp** |
| **MMLU** | 18 / 18 | 0.8889 | 0.8889 | **0.9444** | **+5.55 pp** |
| **HellaSwag** | 18 / 18 | 0.9444 | 0.9444 | **1.0000** | **+5.56 pp** |
| **NLI4CT** | 18 / 18 | 0.7222 | **0.7778** | **0.7778** | **+5.56 pp** |
| **When2Call MCQ** | 18 / 18 | 0.7222 | **0.7778** | 0.7222 | `0.00 pp` |
| **RouterBench** (`router_quality`) | 38 / 76 | 0.6711 | 0.6711 | 0.6711 | `0.00 pp` |
| **BFCL** (`3q/row` multi-q) | 19 / 56 | **1.0000** | 0.6316 | 0.6316 | **-36.84 pp** (`field 1.0000 -> 0.8571`) |
| **ContractNLI** (`17q/row` multi-q) | 19 / 323 | **0.7461** | 0.4149 | 0.4272 | **-31.89 pp** |
| **ACOS** (`~59q/row` multi-q field acc) | 78 / 4,590 | **0.8706** | 0.6288 | 0.6115 | **-25.91 pp** (`86.79%` of net field loss) |

### 1.3 Zero-Shot Multimodal Transfer: `realworld_multimodal_v2` (`160` Images — Zero Training Images Seen)

| Metric | Before (Zero-Shot Logprob) | After (`step 1,000`) | After (`final` Step `3,423`) | Δ (Before → Final) |
| --- | ---: | ---: | ---: | ---: |
| **Real Image Accuracy (`n=160`)** | 0.83125 | **0.83750** | **0.83750** | **+0.625 pp** |
| `chartqa_val` (`n=40`) | **0.925** | 0.850 | 0.875 | -5.0 pp |
| `mme_tail` (`n=40`) | 0.800 | **0.825** | 0.800 | 0.0 pp |
| **`mmstar_tail` (`n=40`)** | 0.625 | **0.725** | **0.725** | **+10.0 pp** |
| `textvqa_val` (`n=40`) | **0.975** | 0.950 | 0.950 | -2.5 pp |
| Blank / Swap Accuracy | 0.47500 / 0.38125 | 0.46875 / **0.40625** | **0.50000** / 0.38125 | +2.50 pp / 0.00 pp |
| Real − Blank / Real − Swap Lift | +35.62 pp / +45.00 pp | **+36.88 pp** / +43.12 pp | +33.75 pp / **+45.62 pp** | -1.87 pp / **+0.62 pp** |
| **`RW-V2` `ECE`** | 0.11418 | 0.10714 | **0.03556** | **-0.07862 (-68.9%)** |
| **`RW-V2` `NLL`** | 0.62890 | 0.47985 | **0.42338** | **-0.20552 (-32.7%)** |
| **`RW-V2` `Brier`** | 0.24672 | 0.25595 | **0.22946** | **-0.01726 (-7.0%)** |

---

## 2. Single-Pass B200 Latency (Measured Clef `1 -> 10q` vs Zero-Shot `1q` Baseline)

Measured strictly separately on `1× NVIDIA B200` (`183,359 MiB` HBM3e, warmup-excluded, `lm_head` bypassed in Clef). The headline measured result is Clef's **`130.76 -> 132.01 ms` p50 (`131.54 -> 132.97 ms` p95)** across **`1 -> 10` questions** (`+1.25 ms` / `+1.0%` p50 marginal cost for 9 additional questions):

| Mode | Status | Prompt Tokens | Questions / Pass | p50 (`ms`) | p95 (`ms`) | Peak VRAM (`MB`) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| **Clef `1q` Single-Pass** (`After`) | Measured | 1,867 | 1 | 130.76 | 131.54 | 107,363.6 |
| **Clef `1+9q` Single-Pass** (`After`) | Measured | 2,212 | 10 | **132.01** (`13.20 ms/q`) | 132.97 | 107,466.3 |
| Zero-Shot `1q` Prefix-Prefill (`Before`) | Measured | — | 1 | 126.28 | 126.88 | — |
| Zero-Shot `1+9q` Sequential (`10 × 1q`) | **Unmeasured analytical extrapolation** | — | 10 | *1,262.80 (est.)* | *1,268.80 (est.)* | — |

Relative to the measured zero-shot `1q` baseline (`126.28 ms` p50), comparing Clef `1+9q` (`132.01 ms` p50) against `10 ×` sequential zero-shot `1q` prefill gives an **unmeasured analytical extrapolation** of `9.57×` (`1,262.80 ms` vs `132.01 ms`), not a directly measured `10q` zero-shot baseline.

---

## 3. Matched Denominators, Field-Loss Decomposition, Calibration & Provenance Audits

- **Matched `fixed-1k` Denominators (`matched_denominators_audit.json`):** `expected_rows = 1,000` (`expected_row_ids_sha256 = 078c086435fdc17cc2e6dfcbb4bc9c0cd12f82577b2c8660a5c82b1906ea9a02`); `before_rows = 1,000` (`ok=1,000`, `exact_id_match=true`), `after_step1000_rows = 1,000` (`exact_id_match=true`), `after_final_rows = 1,000` (`ok=1,000`, `exact_id_match=true`). Out of `7,739` total subquestions, `0` lacked `expected`, `1,120` `ACOS` choice targets were non-dict expected lists outside `criteria` keys, yielding **`n_subquestions = 6,619`** eligible for `subquestion_calibration` in all runs.
- **English Breakout Denominator Reconciliation (`scripts/summarize_di03_english_split.py`):** `build_english_breakout_report()` loads full `DI 0.3` catalog metadata (`140,178` scoreable suite rows = `136,914` English rows + `3,264` non-English rows across `42` benchmarks) to obtain full-suite category weights (`by_cid`) and chance baselines while scoring each benchmark strictly from the answered rows present in the `1,000`-row `fixed-1k` `results.jsonl` (`panel_scope: incomplete_screen_not_official_di`).
- **Field-Loss Decomposition (`ACOS` vs Non-`ACOS` & Single-Question Regressions, `Before -> After` step `3,423`):**
  - Reconstructed from committed `before_scorecard.json` and `after_scorecard.json` per-dataset `field_accuracy × n_fields`, total estimated field hits dropped from `5,427.06 -> 4,056.73` across `7,739` fields (**`1,370.34`** net field hits lost; `micro_field_accuracy` `0.7013 -> 0.5242`, `-17.71 pp`).
  - **`ACOS` share of net field losses:** `4,590 / 7,739` fields (`59.31%` of fields) dropped `0.8706 -> 0.6115` (`3,996.05 -> 2,806.79` estimated field hits, **`1,189.27`** net hits lost), accounting for **`86.79%` (`~87%`)** of total net field losses.
  - **Non-`ACOS` field accuracy drop:** across the remaining `3,149` fields, field accuracy fell **`45.44% -> 39.69%`** (`1,431.01 -> 1,249.94` estimated field hits, `-5.75 pp`, **`181.07`** net hits lost = `13.21%` of net field losses).
  - **Single-question (`f/r = 1.0`) regressions:** regressions are not limited to multi-question evaluations; single-question slices that dropped include `Humicroedit` (`0.7368 -> 0.3158`, `-42.10 pp`), `MuSR` (`0.7778 -> 0.4444`, `-33.34 pp`), `WinoGrande` (`1.0000 -> 0.7222`, `-27.78 pp`), `Habermas Machine` (`0.5556 -> 0.2778`, `-27.78 pp`), `SGD/SGD-X` (`0.5789 -> 0.3158`, `-26.31 pp`), `GPQA Diamond` (`0.6667 -> 0.5000`, `-16.67 pp`), `VAST` (`0.6111 -> 0.4444`, `-16.67 pp`), `POP909-CL` (`0.2105 -> 0.1053`, `-10.52 pp`), `BPoMP` (`0.8662 -> 0.7887`, `-7.75 pp`), `ARC-Challenge` (`1.0000 -> 0.9444`, `-5.56 pp`), `HoVer` (`0.6667 -> 0.6111`, `-5.56 pp`), `ARC-Easy` (`0.9444 -> 0.8889`, `-5.55 pp`), `ChessBench` (`0.1111 -> 0.0556`, `-5.55 pp`), `HLE` (`0.1111 -> 0.0556`, `-5.55 pp`), `RAGTruth` (`0.9444 -> 0.8889`, `-5.55 pp`), `CLINC150+OOS` (`0.9474 -> 0.8947`, `-5.27 pp`), and `BANKING77` (`0.6842 -> 0.6316`, `-5.26 pp`). Multi-question causal packing mismatch (`1q` train vs `17–64q` eval) is therefore strictly an **unisolated hypothesis**, not isolated causality.
- **Step `1,000` Subquestion Calibration Note (`n = 6,619`):** Although `step 1,000` subquestion `ECE` dropped (`0.11283 -> 0.01305`), **accuracy (`0.82943 -> 0.63454`), `Brier` (`0.27070 -> 0.44834`), and `soft_nll` (`0.65935 -> 0.69988`) all worsened**; `step 1,000` probabilities are **not** better overall than `Before`.
- **Matched `RW-V2` Denominators:** `n_items = 160` (`40 × {chartqa_val, mme_tail, mmstar_tail, textvqa_val}`, `item_ids_sha256 = 0465d163098e3c01f0e8e18b3aebf7ed2d6b5cea4e21ec6a57a4ff03637b55d2`).
- **Unpinned `Qwen4` Tokenizer Option Audit (`provenance_and_firewall_audit.json`):**
  - `RW-V2` (`160` items): `multi_token_code_rows = 0`, `shared_first_token_prefix_rows = 0`, `affected_rows_total = 0` as evaluated against the locally cached `/workspace/Qwen4-35B-A3B` files on `64114688`; **qualified as not reproducibly pinned to an immutable `Qwen/Qwen4-35B-A3B` repo commit SHA or tokenizer file digest**, because no immutable tokenizer commit SHA or file hash was recorded in the committed artifacts or logs before Vast `64114688` teardown.
  - `fixed-1k` (`7,739` subquestions): `86` questions had `>26` options (`BANKING77`, `CLINC150`, `BRIGHT`, etc.), `77` had multi-token codes, `76` shared first-token prefixes — all scored via batched exact prefix-continuation conditional logprobs (`valid_mass_mean = 0.9987`).
- **Blocked Manifests & Offline Overlap Cross-Check (`208,631` retained training items, `0` skipped):**
  - `fixed-1k.jsonl.gz` (`sha256: 387109a29e695a5dc7ac1169dd4acc739712f5cdb0ee4c8775e7e1b35e9a45f5`): `1,000` rows, fields `["_evaluation.run_id", "id"]`, `2,000` unique recognized IDs, `0` unrecognized rows.
  - `sealed_gate.jsonl` (`sha256: 4d49fc98987bd3502ef29145c445568a806a3ea2793db45d9068f6f95c85f20c`): `2,250` rows, fields `["family_id", "id"]`, `2,250` unique recognized IDs, `0` unrecognized rows, `250` unique `family_id` values.
  - `entity_other_v1/eval_sealed.jsonl` (`sha256: 5d2a4b463659d5719c1c80df766709f7f1473804b8a7c934ef4cda844086f69b`): `502` rows, fields `["family_id", "id"]`, `502` unique recognized IDs, `0` unrecognized rows, `82` unique `family_id` values.
  - Offline cross-check across all `208,631` retained items against all recognized + omitted fields (`family_id` etc.): `firewall_dropped_count = 0`, `offline_omitted_field_overlap_hits = 0`.

---

## 4. Warm-Restart Provenance & Vast Billing Teardown

- **Initial Run (`e22b503`):** Started `2026-12-04T18:48:47Z` with `--max-seq-len 8192`; halted past step `1,775` (`Input length 12012 exceeds max_seq_len=8192`). Saved `ckpt_step_1000` (`herb_qwen4_clef_head.safetensors` SHA-256 `8871a1a5e66b212a26170b44a6d3bf8cbc8c64ec01e5e02881702a4a650ab4ed`).
- **Warm Restart (`b4f9e24`):** Started `2026-12-04T19:25:54Z` loading `ckpt_step_1000`, first resumed step `1,001` at `lr = 4.00e-04`, ended cleanly at `--max-wall-seconds 3600` (`2026-12-04T20:28:32Z`, `elapsed_sec = 3601.05`, **`final_step = 3,423`**, `final_lr = 5.29e-05`, `0` overflow skips). Full `argv` and SHA-256s in [`warm_restart_provenance.json`](warm_restart_provenance.json).
- **HF Bucket Archive (`hf://buckets/ericlewis/tern-decisions-master-v20-bucket/research/qwen4_35b_a3b_clef_v1/`):** `ckpt_step_1000/`, `ckpt_step_2000/`, `ckpt_step_3000/`, `final/`, `receipts/`.
- **Vast Teardown & Actual Provider Charge:** Instance `64114688` (`1× B200`, `$7.5911/hr`) destroyed at **`2026-12-04T20:35:22Z`** (`vast_fleet.py status` = `No Vast.ai instances found`, **`$0.00/hr` active**). Provider invoice: **`$18.841`** (`2.449h` GPU `$18.367` + storage `$0.226` + net `$0.248`) + **`$0.011`** (`64113720` failed container pull) = **`$18.852` total** vs `$30.00` hard cap.

## 5. Key Takeaways for Follow-Up (`HER-63`)

1. **Frozen `35B` QSA taps carry strong domain transfer & flat multi-question Clef scaling (`130.76 -> 132.01 ms` p50 across `1 -> 10` questions on `1× B200` at `~31 MiB` head size; `+21.1 pp` HomeAppliance, `+16.7 pp` GSM8K, `+10.0 pp` zero-shot MMStar, `-68.9%` RW-V2 ECE):** Note that `9.57×` (`1,262.80 ms`) vs sequential zero-shot `1q` is an unmeasured analytical extrapolation rather than a measured `10q` zero-shot baseline, and the `0 / 160` `RW-V2` option-prefix audit is not reproducibly pinned to an immutable `Qwen4` tokenizer commit SHA or file digest.
2. **Loss decomposition & open hypotheses for the `DI 0.3` gap (`34.26 -> 29.19`):** `ACOS` (`4,590` fields) drives **`86.79%`** (`1,189.27 / 1,370.34`) of net field losses, while non-`ACOS` field accuracy also declined **`45.44% -> 39.69%`** (including substantial single-question `f/r = 1.0` regressions such as `Humicroedit`, `MuSR`, `WinoGrande`, `Habermas Machine`, and `SGD/SGD-X`). Packing multi-question (`1+Kq`) training rows into `train_qwen4_clef.py` (`100%` `1q` training vs `17–64q/row` on `ContractNLI`/`ACOS`/`BFCL`) is a leading **unisolated hypothesis** (not proven isolated causality), alongside frozen-backbone co-adaptation affecting single-question tasks and uncalibrated `cal_a=cal_b=0` logits (where `step 1,000` lowered `ECE` `0.11283 -> 0.01305` only while accuracy `0.82943 -> 0.63454`, `Brier` `0.27070 -> 0.44834`, and `soft_nll` `0.65935 -> 0.69988` all degraded — not better probabilities overall).
