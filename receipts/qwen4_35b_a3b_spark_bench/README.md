# Qwen4-35B-A3B (`UD-Q4_K_XL` + Engram `IQ4_NL` + `mmproj-BF16`) GB10 Spark Benchmark

- **Timestamp (UTC):** `2026-12-04T17:29:45Z`
- **Server Binary:** `unslothai/llama.cpp b12966-mix-e49c75f (cuda13-portable arm64)` (`http://127.0.0.1:8096`)
- **Fixed-1k Stratified Slice:** `200` rows / `600` sub-questions (100% of 6 target suites = 148 rows + 52 stratified aux rows)

## 1. GB10 Prompt & Generation Throughput

| Prompt Tokens (mean) | Output Tokens (mean) | Prompt Eval (tok/s) | Generation (tok/s) | E2E Median (ms) |
| ---: | ---: | ---: | ---: | ---: |
| 1273 | 128 | 1652.92 | 52.97 | 3180.31 |
| 5716 | 128 | 1922.89 | 51.89 | 5533.79 |
| 23180 | 128 | 1913.91 | 47.03 | 14890.08 |

## 2. Stratified 200-Row `fixed-1k` (`DI 0.3`) Teacher Quality vs `herb-380m` & `herb-150m`

- **Overall 200-Row Macro Row Score:** `Qwen4-35B-A3B (1-tok logprob)` = **0.6375** vs `herb-380m` = **0.5850** vs `herb-150m` = **0.4975**
- **Micro Field Accuracy (600 sub-questions):** `Qwen4` = **0.7600** vs `herb-380m` = **0.7717** vs `herb-150m` = **0.7117**

| Dataset | Rows | Metric | Qwen4 (1-tok LP) | Qwen4 (Brief CoT) | `herb-380m` | `herb-150m` |
| :--- | ---: | :--- | ---: | ---: | ---: | ---: |
| `MMLU-Pro` | 18 | `accuracy` | 0.6111 | 0.8333 | 0.2222 | 0.2222 |
| `GSM8K` | 36 | `accuracy` | 0.4722 (4ch 0.611 / 10ch 0.333) | 1.0000 (4ch 1.000 / 10ch 1.000) | 0.4444 (4ch 0.667 / 10ch 0.222) | 0.2500 (4ch 0.444 / 10ch 0.056) |
| `Home appliance simulator` | 19 | `case_exact_accuracy` | 0.2105 (field 0.9186) | — | 0.7368 (field 0.9738) | 0.1579 (field 0.8983) |
| `RouterBench` | 38 | `router_quality` | 0.6711 | — | 0.6053 | 0.6184 |
| `When2Call MCQ` | 18 | `accuracy` | 0.7778 | — | 0.7778 | 0.8889 |
| `BFCL` | 19 | `case_exact_accuracy` | 1.0000 (field 1.0000) | — | 0.8421 (field 0.9464) | 0.8421 (field 0.9464) |
| `ANLI` | 4 | `accuracy` | 1.0000 | — | 0.7500 | 0.7500 |
| `ARC-Challenge` | 4 | `accuracy` | 1.0000 | — | 0.2500 | 0.5000 |
| `ARC-Easy` | 4 | `accuracy` | 1.0000 | — | 0.7500 | 0.2500 |
| `Amazon ESCI` | 4 | `accuracy` | 0.2500 | — | 0.5000 | 0.2500 |
| `CLadder` | 4 | `accuracy` | 0.5000 | — | 0.5000 | 0.5000 |
| `GPQA Diamond` | 4 | `accuracy` | 0.7500 | 1.0000 | 0.5000 | 0.0000 |
| `HellaSwag` | 4 | `accuracy` | 0.7500 | — | 1.0000 | 0.7500 |
| `HoVer claim verification` | 4 | `accuracy` | 0.7500 | — | 1.0000 | 1.0000 |
| `MMLU` | 4 | `accuracy` | 0.5000 | — | 0.0000 | 0.2500 |
| `MuSR` | 4 | `accuracy` | 0.7500 | — | 0.7500 | 0.7500 |
| `RAGTruth response-level hallucination` | 4 | `accuracy` | 1.0000 | — | 0.5000 | 1.0000 |
| `SimpleBench` | 4 | `accuracy` | 0.2500 | 0.7500 | 0.0000 | 0.0000 |
| `WinoGrande` | 4 | `accuracy` | 0.7500 | — | 1.0000 | 1.0000 |

## 3. Matched 40-Item `realworld_multimodal_v2` VQA Slice (Real vs Blank Control)

- **Overall (`n=40`):** Qwen4 Real = **0.8000** (Blank = `0.4750`, Lift = **`+32.50 pp`**, Flip = `0.4250`) vs `herb-omni-v3` = **0.4750** vs `arm_2g_modulewise` = **0.5250**

| Benchmark | N | Qwen4 Real | Qwen4 Blank | Lift (pp) | `herb-omni-v3` Real | `arm_2g_modulewise` Real |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `chartqa_val` | 10 | 0.8000 | 0.6000 | +20.00 | 0.5000 | 0.5000 |
| `mme_tail` | 10 | 0.8000 | 0.3000 | +50.00 | 0.8000 | 0.8000 |
| `mmstar_tail` | 10 | 0.6000 | 0.1000 | +50.00 | 0.1000 | 0.3000 |
| `textvqa_val` | 10 | 1.0000 | 0.9000 | +10.00 | 0.5000 | 0.5000 |

## 4. GB10 Footprint, Logprob-KD Telemetry & `herb-380m v3` Verdict

- **Server Footprint (`codex-bliss` 123 GiB):** `llama-server` PID `3269088` uses `25,570 MiB` GPU compute memory and `21,917,056 kB` (`~20.9 GiB`) RSS alongside `unsloth studio` (`:8888`, `245 MiB`) and `playground.py` (`:7860`, `1,006 MiB`), leaving **`61,331 MiB` (`~60 GiB`) RAM available** (`0 B` swap). Server remains healthy on `http://127.0.0.1:8096`.
- **Logprob Soft-Label KD Telemetry (`600` sub-questions):** `logprob_valid_mass_mean = 0.9968` (`p10 = 1.0000`), `mean_entropy_nats = 0.2125`, `reasoning_leaks = 0`, `subquestion_wall_ms_p50 = 344.88 ms` (`prompt_tok_s_median = 1,524.96 tok/s`).
- **Brief Non-Thinking CoT (`62` hard reasoning rows, `max_tokens=512`):** **`0.9355`** (`58/62`, `GSM8K 1.0000`, `MMLU-Pro 0.8333`, `GPQA Diamond 1.0000`, `SimpleBench 0.7500`) vs `Qwen4 (1-tok LP) = 0.5161` vs `herb-380m = 0.3548` vs `herb-150m = 0.2097`, with `cot_wall_ms_p50 = 1,621.38 ms`, `cot_gen_tok_s_median = 53.74 tok/s`, and `cot_parse_failures = 0`.
- **VQA Latency (`40` real images):** `real_vqa_wall_ms_p50 = 627.82 ms`, `p95 = 1,147.12 ms`, `vqa_prompt_tok_s_median = 1,038.18 tok/s`.
- **Verdict (`GO` for `$0/hr` Teacher KD Packs):** Use `1-tok logprob` soft targets for fast direct classification/routing/tool/VQA (`BFCL 1.00`, `RouterBench 0.6711`, `RAGTruth 1.00`, `VQA 0.80` / `+32.50 pp` blank lift at `0.34–0.63 s/item`), and use brief non-thinking CoT -> final option for multi-step math/knowledge reasoning (`0.9355` at `1.62 s/item`); exclude `Home appliance simulator` 1-tok zero-CoT labels where `herb-380m` (`0.7368` case-exact) already beats zero-CoT Qwen4 (`0.2105`).
