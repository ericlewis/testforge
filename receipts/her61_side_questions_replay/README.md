# HER-61 Pinned Non-Sealed Dev Replay Receipt (`herb-150m` & `herb-380m`)

Strict read-only, `$0`, non-sealed dev replay against real local CUDA `herb-serve` on `codex-bubbles` (NVIDIA GB10, `cuda:0`, `bf16`, `HERB_DEFAULT_ORDERS=1`, `HERB_PREFIX_KV=false`), fitting `SideQuestionCombiner` (`mode=logistic`, `l2_reg=0.01`) on **240 disjoint train families** (`80` per source class) from `when2call_pref_val.parquet` (`sha256=fc1570adf484d0c91a17808b798768d363ec0e0f3f692beed885252e7a70c03a`), freezing weights, and evaluating on **480 disjoint held-out dev families** (`160` per source class) under warm alternating 3-arm call order (`cyclic_3arm_idx_mod_3`, `Cache-Control: no-store`, `warmup=4`).

- **Receipts:** [`replay_receipt.json`](replay_receipt.json) (`herb-150m`), [`replay_receipt_380m.json`](replay_receipt_380m.json) (`herb-380m`)
- **Reproducible Harness:** [`scripts/replay_side_questions_dev.py`](../../scripts/replay_side_questions_dev.py)
- **Instrumentation:** [`deploy/herb_serve_rs/src/batcher.rs`](../../deploy/herb_serve_rs/src/batcher.rs) & [`deploy/herb_serve_rs/src/api.rs`](../../deploy/herb_serve_rs/src/api.rs) (`tracing::debug!` under `target: "herb_serve::pass_trace"`, zero overhead at default `info` level)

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

**Observed takeaways (both models):**
- On `herb-150m`, `fitted_bundle` (`1+4q`) beats `main_only` by **+2.09 pp Acc** (`89.79% -> 91.88%`), **+1.95 pp F1**, **-24.6% Brier** (`0.0757 -> 0.0571`), **-45.9% AURC** (`0.0246 -> 0.0133`), and roughly halves selective error at `70/80/90%` coverage (`3.27% -> 0.89%`, `4.17% -> 2.08%`, `7.18% -> 4.17%`), while shifting ECE slightly (`0.0222 -> 0.0390`). Bundled `5q` is **1.93x faster** p50 client wall (`17.53 ms` vs `33.88 ms`) than separate `5x1q` HTTP calls.
- On `herb-380m`, `fitted_bundle` (`1+4q`) beats `main_only` by **+3.34 pp Acc** (`78.54% -> 81.88%`), **-24.0% Brier** (`0.1622 -> 0.1232`), **-64.2% ECE** (`0.1194 -> 0.0428`), and **-31.2% AURC** (`0.0840 -> 0.0578`), and is **1.50x faster** p50 client wall (`35.20 ms` vs `52.82 ms`) than separate `5x1q` HTTP calls.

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
