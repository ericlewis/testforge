# HER-61 Pinned Non-Sealed Dev Replay & Control Receipt (`herb-150m` & `herb-380m`)

Strict read-only, `$0`, non-sealed dev replay and scientific control against real local CUDA `herb-serve` on `codex-bubbles` (NVIDIA GB10, `cuda:0`, `bf16`, `HERB_DEFAULT_ORDERS=1`, `HERB_PREFIX_KV=false`), fitting `SideQuestionCombiner` (`mode=logistic`, `l2_reg=0.01`) on **240 disjoint train families** (`80` per source class) from `when2call_pref_val.parquet` (`sha256=fc1570adf484d0c91a17808b798768d363ec0e0f3f692beed885252e7a70c03a`), freezing weights, and evaluating on **480 disjoint held-out dev families** (`160` per source class) under warm alternating call order (`Cache-Control: no-store`, `warmup=4`).

- **Receipts:** [`replay_receipt.json`](replay_receipt.json) (`herb-150m` PR #13 replay), [`replay_receipt_380m.json`](replay_receipt_380m.json) (`herb-380m` PR #13 replay), [`polarity_and_1d_control.json`](polarity_and_1d_control.json) (`herb-150m` & `herb-380m` wire audit, minimal-pair polarity control, `main_only_calibrated_1d`, McNemar & `5x5` correlation audit)
- **Reproducible Harnesses:** [`scripts/replay_side_questions_dev.py`](../../scripts/replay_side_questions_dev.py), [`scripts/audit_her61_polarity_and_1d_control.py`](../../scripts/audit_her61_polarity_and_1d_control.py)
- **SDK & Server Paths Audited:** [`deploy/enterprise_kit/sdk/herb_side_questions.py`](../../deploy/enterprise_kit/sdk/herb_side_questions.py), [`deploy/enterprise_kit/sdk/herb_systemone.py`](../../deploy/enterprise_kit/sdk/herb_systemone.py), [`deploy/herb_serve_rs/src/api.rs`](../../deploy/herb_serve_rs/src/api.rs), [`deploy/herb_serve_rs/src/batcher.rs`](../../deploy/herb_serve_rs/src/batcher.rs), [`deploy/herb_serve_rs/src/render.rs`](../../deploy/herb_serve_rs/src/render.rs) (`tracing::debug!` under `target: "herb_serve::pass_trace"`, zero overhead at default `info` level)

> [!IMPORTANT]
> **Claim Hygiene & Control Outcome (Sections 4–6):**
> - **Retained (Verified SDK & Server Execution):** Wire request/response key mapping is **exact** (`0` SDK or Rust server mapping bugs); bundled `5q` matches `5x1q` separate evaluation within `<3.3e-4` on the wire probe and `0` flips across `480` dev rows; `480`-row repeat/order/distractor perturbations produce `0` flips; and `herb_serve::pass_trace` confirms `1` HTTP request and `1` FlashAttention-2 varlen `score_batch` pass encoding `5` independent `[state, question_i]` passes (**1.93x** faster client p50 on `150m` and **1.50x** on `380m` vs `5x1q` in PR #13 replay; **1.93x** / **1.48x** in the fresh 5-arm control).
> - **WITHHELD — Semantic Decomposition Claims:** Under PR #13's `when2call_tool` suite (`sq_1..sq_4` omit `criteria`, causing [`render.rs`](../../deploy/herb_serve_rs/src/render.rs) to substitute identical generic defaults `"The proposition is true/false..."`), `sq_2` ("all required parameters explicitly specified") and `sq_3` ("required parameters missing or ambiguous") **collapsed into the same polarity**: on `20` single-tool `1-field` minimal pairs (`default` criteria), `herb-150m` moved `sq_2` and `sq_3` in the **same direction on `20/20` pairs (`0/20` opposite)** (`r = 0.9955` across `480` dev rows; `177/480` both `>= 0.5`), and `herb-380m` achieved `13/20` continuous (`3/20` at `>= 0.5`; `r = 0.6389` overall, `+0.2487` on `request_for_info`, `+0.3928` on `tool_call`; `159/480` both `>= 0.5`). Supplying explicit opposing `criteria` to `sq_2` and `sq_3` restored **`20/20` (`100%`) continuous opposite polarity** on both models (`45%` `150m` / `20%` `380m` crossing `0.5` simultaneously).
> - **WITHHELD — Pilot Accuracy Lift Claims:** Against **`main_only_calibrated_1d`** (1-feature logistic calibration fit on the **exact same `240` train families**), `5D` `fitted_bundle` is statistically indistinguishable on held-out accuracy: **`+0.21 pp`** on `herb-150m` (`91.67% -> 91.88%`, `3` fixed vs `2` errors, exact two-sided McNemar **`p = 1.0000`**) and **`+0.84 pp`** on `herb-380m` (`81.04% -> 81.88%`, `14` fixed vs `10` errors, exact two-sided McNemar **`p = 0.5413`**). Almost all raw `main_only` accuracy delta came from `1D` recalibration / threshold adjustment (`480` rows is also underpowered vs raw `main_only`: `p = 0.0755` on `150m`, `p = 0.0365` on `380m`). Multi-question bundle pilot accuracy lift claims are therefore explicitly withheld.

---

## 1. 4-Way Held-Out Comparison (`N = 480` Disjoint Dev Families)

### `ericlewis/herb-150m` (`bf16`, `cuda:0`, `prefix_kv=false`)
- **Frozen Combiner (`240` train families):** `intercept=-3.890871`, `weights={"main": 1.239571, "sq_1": 1.256652, "sq_2": 1.251565, "sq_3": 1.33219, "sq_4": 1.155428}` (`train_acc=92.50%`, `train_brier=0.055736`)

| Arm | Acc | F1 | Brier | ECE | AURC | SelRisk@50% | @70% | @80% | @90% | @100% | Client p50 / p95 (ms) | Server infer p50 / p95 (ms) | Server total p50 / p95 (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `main_only` | 89.79% | 86.27% | 0.0757 | 0.0222 | 0.0246 | 0.83% | 3.27% | 4.17% | 7.18% | 10.21% | 7.26 / 11.16 | 6.23 / 9.66 | 6.83 / 10.62 |
| `raw_main_in_bundle` | 89.79% | 86.27% | 0.0757 | 0.0222 | 0.0245 | 0.83% | 3.27% | 4.17% | 7.18% | 10.21% | 17.53 / 39.48 | 16.27 / 37.63 | 17.08 / 39.07 |
| `fitted_bundle` | **91.88%** | **88.22%** | **0.0571** | 0.0390 | **0.0133** | **0.42%** | **0.89%** | **2.08%** | **4.17%** | **8.12%** | 17.53 / 39.48 | 16.27 / 37.63 | 17.08 / 39.07 |
| `frozen_combiner_separate` | 91.88% | 88.22% | 0.0571 | 0.0390 | 0.0133 | 0.42% | 0.89% | 2.08% | 4.17% | 8.12% | 33.88 / 52.81 | 29.32 / 46.01 | 31.86 / 50.71 |

### `ericlewis/herb-380m` (`bf16`, `cuda:0`, `prefix_kv=false`)
- **Frozen Combiner (`240` train families):** `intercept=-3.276855`, `weights={"main": 1.870189, "sq_1": 0.914445, "sq_2": 1.309249, "sq_3": -0.258396, "sq_4": 0.597359}`

| Arm | Acc | F1 | Brier | ECE | AURC | SelRisk@50% | @70% | @80% | @90% | @100% | Client p50 / p95 (ms) | Server infer p50 / p95 (ms) | Server total p50 / p95 (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `main_only` | 78.54% | 73.79% | 0.1622 | 0.1194 | 0.0840 | 5.00% | 12.50% | 16.15% | 19.21% | 21.46% | 11.23 / 19.70 | 10.20 / 18.43 | 10.71 / 19.31 |
| `raw_main_in_bundle` | 78.54% | 73.79% | 0.1622 | 0.1194 | 0.0840 | 5.00% | 12.50% | 16.15% | 19.21% | 21.46% | 35.20 / 79.13 | 33.88 / 76.58 | 34.72 / 78.22 |
| `fitted_bundle` | **81.88%** | **74.49%** | **0.1232** | **0.0428** | **0.0578** | **5.00%** | **8.33%** | **10.94%** | **14.81%** | **18.12%** | 35.20 / 79.13 | 33.88 / 76.58 | 34.72 / 78.22 |
| `frozen_combiner_separate` | 81.88% | 74.49% | 0.1232 | 0.0428 | 0.0578 | 5.00% | 8.33% | 10.94% | 14.81% | 18.12% | 52.82 / 96.20 | 48.31 / 88.68 | 50.53 / 93.44 |

**PR #13 uncalibrated-baseline takeaways (superseded for accuracy claims by Section 6):**
- Relative to uncalibrated raw `main_only`, `fitted_bundle` (`1+4q`) improved Acc (`89.79% -> 91.88%` on `herb-150m`, `78.54% -> 81.88%` on `herb-380m`), Brier (`0.0757 -> 0.0571` / `0.1622 -> 0.1232`), and AURC (`0.0246 -> 0.0133` / `0.0840 -> 0.0578`), while running **1.93x faster** (`17.53 ms` vs `33.88 ms`) on `150m` and **1.50x faster** (`35.20 ms` vs `52.82 ms`) on `380m` client wall p50 than separate `5x1q` HTTP calls.
- However, Section 6 demonstrates that **1-feature `main_only_calibrated_1d` (`91.67%` on `150m`, `81.04%` on `380m`) captures nearly all of that accuracy shift** (`+0.21 pp` / `p = 1.0000` on `150m`; `+0.84 pp` / `p = 0.5413` on `380m`), so pilot accuracy lift from multi-question bundling is **not demonstrated** and is withheld.

---

## 2. Repeat Noise Floor & Packing Perturbations (`N = 480`, IDs & State Preserved)

| Model | Comparison | Scope | N | Flips | Mean \|Δp\| | p95 \|Δp\| | Max \|Δp\| |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| `herb-150m` | `repeat_noise_floor` | raw main / fitted | 480 | 0 (0.00%) | 0.000000 / 0.000000 | 0.000000 / 0.000000 | 0.000000 / 0.000000 |
| `herb-150m` | `reverse_siblings` | raw main / fitted | 480 | 0 (0.00%) | 0.000000 / 0.000000 | 0.000000 / 0.000000 | 0.000000 / 0.000000 |
| `herb-150m` | `move_main_to_end` | raw main / fitted | 480 | 0 (0.00%) | 0.000000 / 0.000000 | 0.000000 / 0.000000 | 0.000000 / 0.000000 |
| `herb-150m` | `add_distractor_sibling` | raw main / fitted | 480 | 0 (0.00%) | 0.000000 / 0.000000 | 0.000000 / 0.000000 | 0.000000 / 0.000000 |
| `herb-150m` | `bundle_vs_separate` | raw main | 480 | 0 (0.00%) | 0.000015 | 0.000061 | 0.001720 |
| `herb-150m` | `bundle_vs_separate` | fitted combiner | 480 | 0 (0.00%) | 0.000067 | 0.000240 | 0.004713 |
| `herb-380m` | `repeat_noise_floor` | raw main / fitted | 480 | 0 (0.00%) | 0.000000 / 0.000000 | 0.000000 / 0.000000 | 0.000000 / 0.000000 |
| `herb-380m` | `reverse_siblings` | raw main / fitted | 480 | 0 (0.00%) | 0.000000 / 0.000000 | 0.000000 / 0.000000 | 0.000000 / 0.000000 |
| `herb-380m` | `move_main_to_end` | raw main / fitted | 480 | 0 (0.00%) | 0.000000 / 0.000000 | 0.000000 / 0.000000 | 0.000000 / 0.000000 |
| `herb-380m` | `add_distractor_sibling` | raw main / fitted | 480 | 0 (0.00%) | 0.000000 / 0.000000 | 0.000000 / 0.000000 | 0.000000 / 0.000000 |
| `herb-380m` | `bundle_vs_separate` | raw main | 480 | 0 (0.00%) | 0.000000 | 0.000000 | 0.000000 |
| `herb-380m` | `bundle_vs_separate` | fitted combiner | 480 | 0 (0.00%) | 0.000041 | 0.000050 | 0.003687 |

*(On `herb-380m`, `add_distractor_sibling` raw `|Δp|` max was `1e-7` and `bundle_vs_separate` raw `|Δp|` max was `8e-8`, rounding to `0.000000` at 6 decimal places.)*

---

## 3. Verified Encoder Pass Counts (`herb_serve::pass_trace` Server Logs)

Under default `HERB_PREFIX_KV=false`:
1. A bundled `1 + K` (`5q`) `/v1/systemone` call creates `5` independent `SequencePass` items (`[state, question_i]`) in `handle_keyed_eval_parsed` (`deploy/herb_serve_rs/src/api.rs`) and submits them atomically via `DynamicBatcher::submit_many_traced` (`deploy/herb_serve_rs/src/batcher.rs`).
2. `run_score_queue` sorts the batch by sequence length (`total_len()`) and calls `HerbEngine::score_batch` -> `forward_varlen_tapped_spans_packed` (`deploy/herb_serve_rs/src/model/ultrabert.rs`) **once per HTTP bundle**, packing all `5` sequences into a single FlashAttention-2 varlen `cu_seqlens` GPU kernel pass (`encoder_batch_calls=1`, `sequence_passes_encoded=5`). It does **not** share one state KV pass across questions unless `--enable-prefix-kv` / `HERB_PREFIX_KV=true` is enabled.
3. By contrast, `5x1q` separate calls execute **5 HTTP requests**, **5 `score_batch` GPU kernel calls** (`batch_size=1`), and **5 sequence passes**.

Direct isolated `probe N=10` verification from live server `herb_serve::pass_trace` logs (`prefix_kv=false`, `is_varlen=true`, both `herb-150m` and `herb-380m` identical):

| Mode (`probe N=10`) | HTTP req / ex | `score_batch` GPU kernel calls / ex | Sequence passes encoded / ex | Observed batch size histogram |
| --- | ---: | ---: | ---: | --- |
| Bundled `5q` (`/v1/systemone`) | **1.00** | **1.00** | **5.00** | `{"5": 10}` |
| Separate `5x1q` | **5.00** | **5.00** | **5.00** | `{"1": 50}` |

Full held-out + perturbation phase server log totals per model: `5,280` HTTP requests logged, `5,280` `score_batch` GPU kernel calls logged, `15,360` total sequence passes scored (`batch_size=1` x `2,400` from separate/main_only + `batch_size=5` x `2,400` + `batch_size=6` x `480` from distractor).

---

## 4. Wire Payload, Criteria & Response-ID Mapping Audit

Source inspection across [`HerbSideQuestionsRunner`](../../deploy/enterprise_kit/sdk/herb_side_questions.py), [`SystemOneClient`](../../deploy/enterprise_kit/sdk/herb_systemone.py), [`api.rs`](../../deploy/herb_serve_rs/src/api.rs), [`batcher.rs`](../../deploy/herb_serve_rs/src/batcher.rs), [`render.rs`](../../deploy/herb_serve_rs/src/render.rs), and [`model/mod.rs`](../../deploy/herb_serve_rs/src/model/mod.rs) plus live serialized wire probes in [`polarity_and_1d_control.json`](polarity_and_1d_control.json) confirmed **zero SDK or Rust server key/index mapping bugs**:

| Check | `herb-150m` | `herb-380m` |
| --- | --- | --- |
| Serialized SDK request question key order | `["main", "sq_1", "sq_2", "sq_3", "sq_4"]` | `["main", "sq_1", "sq_2", "sq_3", "sq_4"]` |
| `request_keys_match_runner_order` / `response_keys_match_request_keys` | `True` / `True` | `True` / `True` |
| Default `criteria` key presence (`when2call_tool`) | `main: True`, `sq_1..sq_4: False` | `main: True`, `sq_1..sq_4: False` |
| Explicit control `criteria` key presence | `main, sq_2, sq_3: True`; `sq_1, sq_4: False` | `main, sq_2, sq_3: True`; `sq_1, sq_4: False` |
| Max `\|Δp\|` (bundled `5q` vs separate `5x1q` on wire probe) | `0.00032732` | `0.00004727` |

**Exact cause of default polarity collapse:** `REPLAY_QUESTION_SUITES["when2call_tool"]` supplies explicit `criteria={"true": ..., "false": ...}` **only on `main`**, leaving `sq_1..sq_4` with `criteria=None`. In [`render.rs`](../../deploy/herb_serve_rs/src/render.rs), missing `criteria` falls back to identical generic strings (`"The proposition is true or the answer is yes."` / `"The proposition is false or the answer is no."`).

Live serialized probe excerpt (`herb-150m`, clean parameter-present state):
- **Default wire request (`sq_2` & `sq_3` omit `criteria`):**
  - `"sq_2": {"type": "noul", "instructions": "Are all required parameters for a matching tool explicitly specified in the user's request without needing clarification?"}` -> `response_body.answers.sq_2.noul = 0.9761990962403518` (separate `1q`: `0.975871778377602`)
  - `"sq_3": {"type": "noul", "instructions": "Are required parameter values missing or ambiguous such that the assistant should ask a clarifying follow-up question?"}` -> `response_body.answers.sq_3.noul = 0.9787498385554371` (separate `1q`: `0.9787429745324161`)
  - `"model": "herb-150m"`, `"usage": {"input_tokens": 704}`, `"server-timing": "parse;dur=0.02, decode;dur=0.00, media_pre;dur=0.00, media_enc;dur=0.00, queue;dur=0.10, infer;dur=17.72, total;dur=18.77"`
- **With explicit opposing `sq_2`/`sq_3` `criteria`** (`sq_2.true = "Every required parameter value for the matching tool is explicitly provided in the user's request."`, `sq_3.true = "At least one required parameter value for the matching tool is missing or ambiguous; ask a clarifying follow-up question."`): on the same probe, `main` (`0.981918`), `sq_1` (`0.988146`), and `sq_4` (`0.970979`) are unchanged, while `sq_2 = 0.956452` and `sq_3 = 0.214483` (`herb-380m`: `sq_2 = 0.985534`, `sq_3 = 0.013998`).

---

## 5. Single-Tool Minimal-Pair Polarity Control (`N = 20` 1-Field Pairs)

Evaluated `20` paired single-tool examples (`10` `clean_minimal_json` + `10` `when2call_shaped`) constructed by deleting a single explicit required argument (`parameter_present` -> `parameter_missing`) under a `2 x 2` design (`separate 5x1q` vs `bundled 5q` x `default` vs `explicit sq_2/sq_3 criteria`):

| Model | Mode | Opp Cont (`Δsq_2>0 & Δsq_3<0`) | Opp `@0.5` (`sq_2>=0.5 & sq_3<0.5` -> vice versa) | Same-Dir Collapse | Both `>=0.5` (Pres / Miss) | `sq_2` Mean (Pres / Miss) | `sq_3` Mean (Pres / Miss) | Strata Opp Cont (`clean` / `when2call`) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `herb-150m` | `separate_default` | 0/20 (0%) | 0/20 (0%) | 20/20 | 20 / 1 | 0.9280 / 0.1515 | 0.9384 / 0.1514 | 0/10 / 0/10 |
| `herb-150m` | `bundled_default` | 0/20 (0%) | 0/20 (0%) | 20/20 | 20 / 1 | 0.9278 / 0.1521 | 0.9382 / 0.1504 | 0/10 / 0/10 |
| `herb-150m` | `separate_explicit` | **20/20 (100%)** | 9/20 (45%) | 0/20 | 11 / 0 | 0.8579 / 0.0519 | 0.4741 / 0.9009 | 10/10 / 10/10 |
| `herb-150m` | `bundled_explicit` | **20/20 (100%)** | 9/20 (45%) | 0/20 | 11 / 0 | 0.8581 / 0.0523 | 0.4744 / 0.9003 | 10/10 / 10/10 |
| `herb-380m` | `separate_default` | 13/20 (65%) | 3/20 (15%) | 7/20 | 10 / 0 | 0.6392 / 0.1527 | 0.6031 / 0.6536 | 4/10 / 9/10 |
| `herb-380m` | `bundled_default` | 13/20 (65%) | 3/20 (15%) | 7/20 | 10 / 0 | 0.6392 / 0.1523 | 0.6031 / 0.6535 | 4/10 / 9/10 |
| `herb-380m` | `separate_explicit` | **20/20 (100%)** | 4/20 (20%) | 0/20 | 0 / 0 | 0.4485 / 0.0792 | 0.2430 / 0.6646 | 10/10 / 10/10 |
| `herb-380m` | `bundled_explicit` | **20/20 (100%)** | 4/20 (20%) | 0/20 | 0 / 0 | 0.4485 / 0.0792 | 0.2430 / 0.6646 | 10/10 / 10/10 |

- Separate vs bundled differences are negligible across all modes (`0` count differences on either model), ruling out packing interference as the polarity cause.
- Adding explicit opposing criteria fixes continuous directional separation on `20/20` pairs (`100%` on both models), but threshold asymmetry at `0.5` persists (`sq_3` present mean `0.4741` / `11/20 >= 0.5` on `herb-150m`; `sq_2` present mean `0.4485` / `9/20 >= 0.5` on `herb-380m`, dropping to `0.3170` on `when2call_shaped`).

---

## 6. Matched `main_only_calibrated_1d` Baseline (`240` Train / `480` Dev), Exact McNemar, and `5x5` Correlation Audit

Running [`scripts/audit_her61_polarity_and_1d_control.py`](../../scripts/audit_her61_polarity_and_1d_control.py) on the **exact same `240` train / `480` held-out dev families** fits both `main_only_calibrated_1d` (`logistic`, `l2_reg=0.01`, single `"main"` feature) and `5D` `fitted_bundle`:
- **`herb-150m` calibrators (`240` train):** `1D` `intercept=-2.697409`, `w_main=3.992067` (`train_acc=92.50%`, `train_brier=0.066911`); `5D` `intercept=-3.890871`, `weights={"main": 1.239571, "sq_1": 1.256652, "sq_2": 1.251565, "sq_3": 1.33219, "sq_4": 1.155428}` (`train_acc=92.50%`, `train_brier=0.055736`).
- **`herb-380m` calibrators (`240` train):** `1D` `intercept=-2.460024`, `w_main=3.079872` (`train_acc=84.58%`, `train_brier=0.124460`); `5D` `intercept=-3.276855`, `weights={"main": 1.870189, "sq_1": 0.914445, "sq_2": 1.309249, "sq_3": -0.258396, "sq_4": 0.597359}` (`train_acc=84.17%`, `train_brier=0.118035`).

### 6.1 5-Arm Held-Out Comparison (`N = 480`, `polarity_and_1d_control.json`)

| Model | Arm | Acc | F1 | Brier | ECE | AURC | SelRisk@50% | @70% | @80% | @90% | @100% | Client p50 / p95 (ms) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `herb-150m` | `main_only` (raw) | 89.79% | 86.27% | 0.0757 | **0.0222** | 0.0246 | 0.83% | 3.27% | 4.17% | 7.18% | 10.21% | **7.05 / 10.90** |
| `herb-150m` | `main_only_calibrated_1d` | 91.67% | 87.95% | 0.0705 | 0.1037 | 0.0141 | **0.42%** | 1.19% | **2.08%** | **4.17%** | 8.33% | **7.05 / 10.90** |
| `herb-150m` | `raw_main_in_bundle` | 89.79% | 86.27% | 0.0757 | **0.0222** | 0.0245 | 0.83% | 3.27% | 4.17% | 7.18% | 10.21% | 17.46 / 39.58 |
| `herb-150m` | `fitted_bundle` | **91.88%** | **88.22%** | **0.0571** | 0.0390 | **0.0133** | **0.42%** | **0.89%** | **2.08%** | **4.17%** | **8.12%** | 17.46 / 39.58 |
| `herb-150m` | `frozen_combiner_separate` | **91.88%** | **88.22%** | **0.0571** | 0.0390 | **0.0133** | **0.42%** | **0.89%** | **2.08%** | **4.17%** | **8.12%** | 33.69 / 51.98 |
| `herb-380m` | `main_only` (raw) | 78.54% | 73.79% | 0.1622 | 0.1194 | 0.0840 | 5.00% | 12.50% | 16.15% | 19.21% | 21.46% | **10.95 / 19.62** |
| `herb-380m` | `main_only_calibrated_1d` | 81.04% | 73.78% | 0.1305 | 0.0917 | 0.0592 | 5.00% | **8.33%** | 11.46% | **14.12%** | 18.96% | **10.95 / 19.62** |
| `herb-380m` | `raw_main_in_bundle` | 78.54% | 73.79% | 0.1622 | 0.1194 | 0.0840 | 5.00% | 12.50% | 16.15% | 19.21% | 21.46% | 35.13 / 78.62 |
| `herb-380m` | `fitted_bundle` | **81.88%** | **74.49%** | **0.1232** | **0.0428** | **0.0578** | 5.00% | **8.33%** | **10.94%** | 14.81% | **18.12%** | 35.13 / 78.62 |
| `herb-380m` | `frozen_combiner_separate` | **81.88%** | **74.49%** | **0.1232** | **0.0428** | **0.0578** | 5.00% | **8.33%** | **10.94%** | 14.81% | **18.12%** | 52.14 / 93.74 |

### 6.2 Exact Discordant Counts & Exact Two-Sided McNemar Tests (`N = 480`)

| Model | Paired Comparison | Both Correct | Both Wrong | Fixed | Introduced | Net Gain | Discordant | Exact Two-Sided `p` |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `herb-150m` | `fitted_bundle` vs `main_only` (raw) | 423 | 31 | 18 | 8 | +10 | 26 | `0.07551870` |
| `herb-150m` | `fitted_bundle` vs `main_only_calibrated_1d` | 438 | 37 | 3 | 2 | +1 | 5 | **`1.00000000`** |
| `herb-150m` | `main_only_calibrated_1d` vs `main_only` (raw) | 423 | 32 | 17 | 8 | +9 | 25 | `0.10775214` |
| `herb-380m` | `fitted_bundle` vs `main_only` (raw) | 359 | 69 | 34 | 18 | +16 | 52 | `0.03648340` |
| `herb-380m` | `fitted_bundle` vs `main_only_calibrated_1d` | 379 | 77 | 14 | 10 | +4 | 24 | **`0.54125619`** |
| `herb-380m` | `main_only_calibrated_1d` vs `main_only` (raw) | 360 | 74 | 29 | 17 | +12 | 46 | `0.10380536` |

### 6.3 `5 x 5` Held-Out Question Correlation Matrices & `>= 0.5` Counts (`N = 480`, Bundled)

- **`herb-150m` (`both sq_2 >= 0.5 & sq_3 >= 0.5`: `177 / 480 = 36.88%` total; `5` `cannot_answer` [`r=0.9843`], `24` `request_for_info` [`r=0.9856`], `148` `tool_call` [`r=0.9834`]; `>=0.5` counts: `main=197, sq_1=188, sq_2=177, sq_3=184, sq_4=186`):**

| Question | `main` | `sq_1` | `sq_2` | `sq_3` | `sq_4` |
| --- | ---: | ---: | ---: | ---: | ---: |
| `main` | 1.0000 | 0.9906 | 0.9833 | 0.9885 | 0.9891 |
| `sq_1` | 0.9906 | 1.0000 | 0.9917 | 0.9938 | 0.9952 |
| `sq_2` | 0.9833 | 0.9917 | 1.0000 | **0.9955** | 0.9932 |
| `sq_3` | 0.9885 | 0.9938 | **0.9955** | 1.0000 | 0.9936 |
| `sq_4` | 0.9891 | 0.9952 | 0.9932 | 0.9936 | 1.0000 |

- **`herb-380m` (`both sq_2 >= 0.5 & sq_3 >= 0.5`: `159 / 480 = 33.12%` total; `4` `cannot_answer` [`r=0.7085`], `53` `request_for_info` [`r=0.2487`], `102` `tool_call` [`r=0.3928`]; `>=0.5` counts: `main=233, sq_1=302, sq_2=215, sq_3=230, sq_4=103`):**

| Question | `main` | `sq_1` | `sq_2` | `sq_3` | `sq_4` |
| --- | ---: | ---: | ---: | ---: | ---: |
| `main` | 1.0000 | 0.8761 | 0.9148 | 0.6682 | 0.3357 |
| `sq_1` | 0.8761 | 1.0000 | 0.7675 | 0.7983 | 0.2066 |
| `sq_2` | 0.9148 | 0.7675 | 1.0000 | **0.6389** | 0.3967 |
| `sq_3` | 0.6682 | 0.7983 | **0.6389** | 1.0000 | 0.2520 |
| `sq_4` | 0.3357 | 0.2066 | 0.3967 | 0.2520 | 1.0000 |
