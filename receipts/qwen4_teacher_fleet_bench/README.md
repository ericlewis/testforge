# Qwen4-35B-A3B `$0/hr` Multi-Spark Continuous-Batch Teacher Fleet Benchmark

> **Date:** `2026-12-09`
> **Model:** `unsloth/Qwen4-35B-A3B-GGUF` (`UD-Q4_K_XL` `23.02 GiB` + Engram `IQ4_NL` `10.73 GiB` CPU-offloaded + `mmproj-BF16` `0.84 GiB`) via `llama-server` (`b12966`)
> **Fleet (`$0.00/hr` Owned NVIDIA GB10 Sparks):** `bliss` (`100.78.93.117`), `blossom` (`100.89.124.121`), `bubbles` (`100.103.147.67`), `buttercup` (`100.68.244.94`), `banana` (`100.111.83.87`) — **`bolt` untouched**
> **Benchmark Slice:** First `200` `choice`/`noul` questions (`98,382` prompt tokens) from `fixed-1k.jsonl.gz` (`1-tok` logprob KD mode, `enable_thinking=false`)

## Verified Throughput Scaling (`200` Matched Questions, `0` Errors, `0` Reasoning Leaks)

| Configuration | Slots / Workers | Elapsed (s) | Throughput (`q/s`) | Speedup vs `w=1` | Prompt Tok/s | `p50` / `p95` Wall (ms) | `valid_mass_mean` | Hourly Spend |
| :--- | :---: | ---: | ---: | :---: | ---: | ---: | ---: | ---: |
| **1 Spark (`bliss`, `-np 4`)** | `4` / `1` | `86.629` | `2.309` | `1.00×` | `1,135.7` | `335.1 / 864.9` | `0.96773` | `$0.00/hr` |
| **1 Spark (`bliss`, `-np 4`)** | `4` / `4` | `69.407` | `2.882` | `1.25×` | `1,417.5` | `1,279.5 / 2,756.4` | `0.96941` | `$0.00/hr` |
| **5 Sparks (`-np 4 × 5`, balanced)** | `20` / `20` | **`14.331`** | **`13.956`** | **`6.04×`** (`4.84×` vs `1×4`) | **`6,865.2`** | `1,356.0 / 2,906.0` | **`0.97098`** | **`$0.00/hr`** |

*Baseline reference on `bliss` `-np 1` (`100`-question slice before restart): `2.577 q/s`, `362.81 ms` p50, `0.93734` valid mass.*

## Per-Node Distribution (`5-Spark`, `workers=20`)

- Dispatch uses least-in-flight `_EndpointBalancer` (`scripts/generate_qwen4_kd_pack.py --server-urls ...`, `scripts/qwen4_spark_fleet.py`):
  - `bliss` (`100.78.93.117:8096`): `40` ok (`1,418.7 ms` mean), `0` errors
  - `blossom` (`100.89.124.121:8096`): `40` ok (`1,384.2 ms` mean), `0` errors
  - `bubbles` (`100.103.147.67:8096`): `32` ok (`1,732.7 ms` mean), `0` errors
  - `buttercup` (`100.68.244.94:8096`): `48` ok (`1,155.9 ms` mean), `0` errors
  - `banana` (`100.111.83.87:8096`): `40` ok (`1,387.9 ms` mean), `0` errors
- **Projected 50k KD pack time at `$0.00/hr`:** `50,000 / 13.956 / 3600` = **`0.995 hours`** (`~6.0 hours` -> **`< 1 hour`**).

## Artifacts

- [`five_spark_np4_w20.json`](five_spark_np4_w20.json)
- [`single_spark_np4_w4.json`](single_spark_np4_w4.json)
- [`single_spark_np4_w1.json`](single_spark_np4_w1.json)
