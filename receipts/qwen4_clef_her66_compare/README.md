# Qwen4-35B-A3B Clef Packing Control Receipt (`independent` vs `packed` & `shared_prefix_fork`)

**Target Model / Checkpoint:** `Qwen/Qwen4-35B-A3B` + `final` Clef head (`8,192,163` trainable params; `herb_qwen4_clef_head.safetensors` SHA-256 `82c4546ab3c2172f3821a01a75423ad594fce2d6609ac003ed446fb70064dba1`)  
**Evaluation Code Commit:** `46539e39f88549063e7cbbdfc83f0c74ff197ec9` (`origin/main`)  
**Dataset:** `fixed-1k` (`1,000` rows, `7,739` questions across `42` Decision Index 0.3 benchmarks; SHA-256 `387109a29e695a5dc7ac1169dd4acc739712f5cdb0ee4c8775e7e1b35e9a45f5`)  
**HF Bucket Mirror:** `hf://buckets/ericlewis/tern-decisions-master-v20-bucket/research/qwen4_clef_her66_compare/`

---

## 1. Executive Conclusion

1. **Descriptive Comparison of `final` `independent` vs Previously Evaluated `packed` (`ACOS`, `ContractNLI`, `BFCL`, `iSarcasmEval`) & Subquestion Calibration:**
   - Evaluating the `final` checkpoint in `independent` mode (`0` cross-question causal attention, `batch_size=4`, `fla 0.6.1`) on all `1,000` `fixed-1k` rows produced higher scores than the previously evaluated `packed` result (`PR #27`). **These are descriptive comparisons, not a matched packing ablation**, because the matched full `1,000`-row `packed` rerun timed out at `130 s` (`23:25:52Z`) and the `12`-row controls show material batch-size and kernel-backend sensitivity:
     - **`macro_row_score`:** `0.5410` (prior `packed`) → **`0.6106`** (`independent`, **`+6.96 pp`** vs prior `packed`, vs `before` `0.5938`)
     - **`micro_field_accuracy`:** `0.5242` (prior `packed`) → **`0.7695`** (`independent`, **`+24.53 pp`** vs prior `packed`, vs `before` `0.7013`)
     - **`ACOS` vs non-`ACOS` field decomposition (`7,739` total fields):** `ACOS` (`cid=38`) comprises **`4,590 / 7,739` fields** (`61.15% → 99.41%` field acc) and accounts for **`~92.5%` (`92.52%`)** of the net field-correctness gain, whereas **outside `ACOS` (`3,149` fields)** prior `packed` → `independent` moved from **`~39.7%` (`39.69%`) → `~44.2%` (`44.21%`)** (vs `52.4%` → `77.0%` overall). **All future serving comparisons will explicitly preserve non-`ACOS` and modality/task slices.**
     - **Subquestion calibration (`6,619` questions):** accuracy `0.62064` → **`0.91011`** (`+28.95 pp`), Brier `0.48738` → **`0.12995`**, ECE `0.11803` → **`0.01759`**
     - **Multi-Q datasets:**
       - `ACOS` (`cid=38`, `78` rows, `4,590` fields): diagnostic `case_exact_accuracy` `0.0000` (prior `packed`, `0.6115` field acc) → **`0.7308`** (`independent`, **`0.9941` field acc**), vs `before` `0.0128`; note its DI 0.3 indexed `per-review F1` is **`0.2418`** (`index_skill = 0.2175`), distinct from the `0.7308` diagnostic case-exact score.
       - `BFCL` (`19` rows, `56` fields): `0.6316` (prior `packed`) → **`1.0000`** (`independent`, vs `before` `1.0000`)
       - `ContractNLI` (`19` rows, `323` fields): `0.4272` (prior `packed`) → **`0.7307`** (`independent`, vs `before` `0.7461`)
       - `iSarcasmEval` (`cid=40`, `18` rows, `68` fields): `0.7407` (prior `packed`) → **`0.8796`** (`independent`, vs `before` `0.6296`)
2. **Decision Index 0.3 `balanced_skill` (`30.76` vs `29.19` previously evaluated `packed` / `34.26` `before`) & `breadth_skill` (`28.59` vs `27.16` / `32.16`):**
   - On `DI 0.3` `balanced_skill`, **the independent rerun scored `+1.57` above the previously evaluated `packed` result (`30.76` vs `29.19`); the contribution of packing alone is not identified**, because the matched full `1,000`-row `packed` rerun timed out at `130 s` (`23:25:52Z`) and the `12`-row controls (`smoke12` / `smoke12_bs1` / `smoke12_fla` / `smoke12_warm`) show material batch-size (`bs=8` vs `bs=1`) and kernel-backend (`PyTorch ref` vs `fla 0.6.1`) sensitivity.
   - Note also the distinction between **`balanced_skill`** (`decision_index`: `34.26` `before` / `29.19` `packed` / `30.76` `independent`) and **`breadth_skill`** (`32.16` `before` / `27.16` `packed` / `28.59` `independent`), and how `DI 0.3` (`index02.spec("0.3")`) computes **`balanced_skill`** using fixed area weights (`Knowledge & Reasoning` **`25.8494%`**, `Language Understanding` **`25.8494%`**, `Retrieval & Classification` **`20.0229%`**, `Tools & Automation` **`18.2783%`**, `Arts & Human Taste` **`10.0000%`**) and fixed intra-area gold-benchmark weighting (**`1.2×`** on the `12` gold benchmarks `{1, 3, 4, 5, 12, 25, 28, 29, 36, 45, 57, 58}` vs **`1.0×`** on the `25` non-gold indexed benchmarks; `6` `not_in_index` benchmarks have `0.0` weight). Consequently, `ACOS` (`cid=38`, non-gold inside `Language Understanding`; `cid=40` is `iSarcasmEval`) carries `~2.75%` weight in `balanced_skill` rather than being weighted by its `4,590` subquestions.
   - Across `DI 0.3` areas (`independent` vs `before`), `Language Understanding` (`0.3633` prior `packed` → **`0.4331`** `independent`) sits **`-0.0123` BELOW** the `before` baseline **`0.4454`**; `Tools & Automation` (`0.3854` vs `0.3539` `before`) and `Arts & Human Taste` (`0.0741` vs `0.0625` `before`) exceeded `before`, while larger deficits relative to `before` sit in single-Q / low-packing **`Knowledge & Reasoning` (`0.1844` vs `0.2699` `before`) and `Retrieval & Classification` (`0.3503` vs `0.4331` `before`)** (e.g., `MuSR` `0.7778 → 0.4444`, `SGD/SGD-X` `0.5789 → 0.3158`, `WinoGrande` `1.0000 → 0.7778`, `Humicroedit` `0.7368 → 0.3158`, `VAST` `0.6111 → 0.4444`, `BANKING77` `0.6842 → 0.5263`, `BPoMP` `0.8662 → 0.7606`).
3. **12-Row `compare` Controls (`independent` vs `shared_prefix_fork` vs `packed`) — Padding & DeltaNet Cache Findings:**
   - **Batch padding sensitivity (`batch_size=8` vs `batch_size=1`):** At `batch_size=8` (`smoke12.json`), `1q` rows (`single_q_only`, `6` rows) showed `max_abs_logit_diff = 1.1119` (`SGD` flipped `0.0 → 1.0` from `packed` to `independent`) because `batch_size=8` pads neighbors together while `shared_prefix_fork` evaluates `1q` rows at `batch_size=1`. Setting `batch_size=1` (`smoke12_bs1.json`, `smoke12_fla.json`, `smoke12_warm.json`) reduced `single_q_only` parity diff to **`0.0000` (`all_close_1e4: True`)**.
   - **Qwen4 DeltaNet prefix-fork divergence (`fork_only`, `6` multi-Q rows / `74` questions):** Even at `batch_size=1` without fallback (`cache_fallback_rows = 0`), cached prefix prefill + serial suffix continuation diverged from full uncached `independent` by `max_abs_logit_diff = 1.4785` (`mean = 0.2626`) in PyTorch reference mode (`smoke12_bs1.json`) and `max_abs_logit_diff = 1.0712` (`mean = 0.2509`) with `fla 0.6.1` (`smoke12_warm.json`). Layer-by-layer hook checks on `RouterBench` (`l_prefix = 1826`, `l_suf = 202`) showed `1`-shot `use_cache=False` vs `use_cache=True` matched to `0.00000`, whereas `2`-step `prefix + suffix` introduced `max=0.0195` (`mean=0.000065`) difference already at Layer `0` (DeltaNet non-chunk-boundary split in `bfloat16`), amplifying across the 40-layer hyper-connected backbone.

---

## 2. Full `fixed-1k` (`1,000` Rows) Results

| Configuration | `balanced_skill` (DI 0.3 `screen`) | `balanced_raw` (`raw_index`) | `breadth_skill` | Macro Row Score | Micro Field Acc | Sub-Q Acc (`6,619`) | Brier | ECE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `before` (generative baseline, PR #27) | `34.26` | `38.93` | `32.16` | `0.5938` | `0.7013` | `0.82943` | `0.27070` | `0.11283` |
| `final` Clef `packed` (previously evaluated, PR #27) | `29.19` | `35.80` | `27.16` | `0.5410` | `0.5242` | `0.62064` | `0.48738` | `0.11803` |
| **`final` Clef `independent` (B200, `bs=4`, `fla 0.6.1`)** | **`30.76`** | **`36.56`** | **`28.59`** | **`0.6106`** | **`0.7695`** | **`0.91011`** | **`0.12995`** | **`0.01759`** |

**DI 0.3 Area Skill Comparison:**

| Area | `before` | `final` `packed` | `final` `independent` | `ind - packed` | `ind - before` |
|---|---:|---:|---:|---:|---:|
| Knowledge & Reasoning | `0.2699` | `0.1686` | `0.1844` | `+0.0158` | `-0.0855` |
| Language Understanding | `0.4454` | `0.3633` | `0.4331` | `+0.0698` | `-0.0123` |
| Retrieval & Classification | `0.4331` | `0.3647` | `0.3503` | `-0.0144` | `-0.0828` |
| Tools & Automation | `0.3539` | `0.4049` | `0.3854` | `-0.0195` | `+0.0315` |
| Arts & Human Taste | `0.0625` | `0.0741` | `0.0741` | `+0.0000` | `+0.0116` |

**`final` `independent` (`1,000` rows, `7,739` questions, `--batch-size 4`, `fla 0.6.1`, total wall `727 s`):** amortized per-row latency (`sum` over a row's `M` questions of `batch_dt_ms / sub_batch_size`, with dynamic sub-batch splitting when `B * T > 24576`) was **`p50 = 58.53 ms/row`**, **`p95 = 1773.03 ms/row`** (`bs <= 4` amortized). **Do not compare this `bs=4` amortized latency directly against `bs=1` unbatched serial `shared_prefix_fork` latency as equivalent single-request latency** — use the matched `bs=1` table below for single-request latency comparisons.

---

## 3. Separated `fork_only` vs `single_q` vs `fallback` Controls (`12` Rows, `80` Questions)

### 3.1 Latency Reporting Policy
- **Actual `batch_size` & exact unit per path:**
  - `packed`: `ms/row` (batch-amortized: `batch_dt_ms / len(sub_batch)` for `len(sub_batch) <= batch_size`, dynamically split if `B * T > 24576`).
  - `independent`: `ms/row` (sum across row's `M` questions of batch-amortized `ms/question = batch_dt_ms / len(sub_batch)`).
  - `fork_serial_suffix_actual`: `ms/row` (unbatched `bs=1`: `1x` `[STATE]` prefix prefill + `M` serial suffix branch forwards).
  - `single_q`: `ms/row` (unbatched `bs=1` single-question pass inside `shared_prefix_fork`).
  - `fallback_independent`: unmeasured (`0` rows / `0` questions triggered cache fallback across all 4 runs) — **excluded from numeric latency summaries (`N/A`, never reported as `0.0 ms`)**.
- **No cross-batch-size single-request equivalence:** `smoke12.json` ran `packed` and `independent` at `bs=8` (amortized) vs `shared_prefix_fork` at `bs=1` (unbatched). Matched single-request (`bs=1` across all paths) comparisons are `smoke12_bs1.json`, `smoke12_fla.json`, and `smoke12_warm.json`.

### 3.2 Accuracy & Parity (`fork_only` = `6` rows / `74` q; `single_q_only` = `6` rows / `6` q; `fallback_only` = `0` rows)

| Run (`--max-rows 12`) | Config (`bs` / kernel) | `fork_only` (`6` rows / `74` q) `packed` / `ind` / `fork` | `single_q_only` (`6` rows / `6` q) `packed` / `ind` / `fork` | `fork_only` max \|logit diff\| (`ind` vs `fork`) | `single_q_only` max \|logit diff\| |
|---|---|---:|---:|---:|---:|
| `smoke12.json` | `bs=8`, PyTorch ref | `0.7503` / `0.8143` / `0.8045` | `0.6667` / `0.8333` / `0.8333` | `0.8953` | `1.1119` |
| `smoke12_bs1.json` | `bs=1`, PyTorch ref | `0.5836` / `0.8143` / `0.8045` | `0.8333` / `0.8333` / `0.8333` | `1.4785` | **`0.0000`** |
| `smoke12_fla.json` | `bs=1`, `fla 0.6.1` cold JIT | `0.7457` / `0.6477` / `0.8045` | `0.8333` / `0.8333` / `0.8333` | `1.0712` | **`0.0000`** |
| `smoke12_warm.json` | `bs=1`, `fla 0.6.1` warm | `0.7457` / `0.6477` / `0.8045` | `0.8333` / `0.8333` / `0.8333` | `1.0712` | **`0.0000`** |

### 3.3 Per-Path Latency (`p50` / `p95`, `ms/row`; `fallback_independent` excluded with `0` rows)

| Run | `packed` (`ms/row`) | `independent` (`ms/row`) | `fork_serial_suffix_actual` (`bs=1`, `ms/row`) | `single_q` (`bs=1`, `ms/row`) | `fallback_independent` |
|---|---:|---:|---:|---:|---|
| `smoke12.json` (`packed`/`ind` `bs=8` amortized!) | `197.19` / `1182.32` | `188.45` / `31281.32` | `1264.34` / `5836.67` | `219.36` / `824.01` | `N/A (0 rows)` |
| `smoke12_bs1.json` (matched `bs=1`, PyTorch ref) | `313.82` / `1150.65` | `586.57` / `29589.70` | `669.33` / `5439.43` | `176.29` / `794.94` | `N/A (0 rows)` |
| `smoke12_fla.json` (matched `bs=1`, `fla` cold JIT) | `189.45` / `83488.01` | `302.19` / `4546.85` | `2401.99` / `85998.38` | `110.54` / `367.50` | `N/A (0 rows)` |
| `smoke12_warm.json` (matched `bs=1`, `fla` warm) | `173.36` / `1452.18` | `302.34` / `4551.74` | `543.90` / `34737.79` | `107.76` / `367.10` | `N/A (0 rows)` |

*Note:* `shared_prefix_fork` executes `M` suffix branches serially after `1x` `[STATE]` prefill and never inherits packed Clef `~132 ms` single-pass latency.

---

## 4. Compute Spend, Wall-Clock Overrun vs Budget Cap & Teardown Verification

- **Vast.ai Instance:** `64148452` (`qwen4-clef-her66-cmp`, `1× NVIDIA B200`, `183,359 MiB` VRAM, `$6.867/hr`).
- **Wall-Clock Target vs Hard Cap:** Started at `2026-12-04T22:40:07Z`, destroyed at `2026-12-04T23:28:36Z` (`2899.5s` / **`48.33 min` pre-destroy**; `48.48 min` until destroy confirmation). This **exceeded the `<= 35 min` initial time target (`+13.33 min` overrun)** while remaining **strictly under the `$6.00` hard spend cap** (`~$5.53` estimated pre-destroy cost at `$6.867/hr`; post-destroy `vastai show user` settled `balance: $0`, `credit: $39.6253` vs `$39.8531` mid-destroy; pre-launch credit was not queried before provisioning).
- **Scope limits (`ckpt_step_1000` & full-1k `compare`):** Because PyTorch-reference `shared_prefix_fork` and Triton-autotuned `fla` multi-Q suffix evaluation would exceed the `$6.00` cap / `23:28:00Z` teardown deadline, we prioritized full `1,000`-row `final` `independent` (`DI 30.76`, `727s`) + the four 12-row `compare` controls; `ckpt_step_1000` (`packed` `DI = 28.37` in `receipts/qwen4_35b_a3b_clef_v1/after_step1000_scorecard.json`) was not re-evaluated in `independent` or `compare` mode before teardown. (A bounded `130s` `final` `packed` rerun hit timeout at `23:25:52Z`.)
- **Verified Teardown:** Destroyed at **`2026-12-04T23:28:36Z`** via `vast_fleet.py destroy 64148452 --execute` (`vastai destroy instance 64148452 --yes --raw`); provider state confirmed removed (`vastai show instance 64148452 --raw` returned `instances: null`) and `vast_fleet.py status` verified `No Vast.ai instances found. Active spend: $0.00/hr`.
