# Herb-Pro v3 (`Qwen4-35B-A3B` Clef) Master Certification & Receipts

> **Dates:** `2026-12-09` – `2026-12-10`
> **Worktree / Branch:** `/tmp/wt_herb_pro_v3` (`feat/herb-pro-v3` from `origin/main@8f8993f`)
> **Durable HF Bucket Archive:** `hf://buckets/ericlewis/tern-decisions-master-v20-bucket/research/herb_pro_v3/`
> **Final Cloud Spend State:** `$0.00/hr` (all Vast.ai instances destroyed; `0` active Spark Ops Board claims; `bolt`/`breeze`/`bunny` untouched)

---

## 1. Track A — `$0/hr` 5-Spark Continuous-Batch Teacher Fleet

- **Config:** `unsloth/Qwen4-35B-A3B-GGUF` (`UD-Q4_K_XL` `23.02 GiB` + Engram `IQ4_NL` `10.73 GiB` CPU-offloaded + `mmproj-BF16` `0.84 GiB`) via `llama-server` (`b12966`) balanced across 5 owned NVIDIA GB10 Sparks (`bliss`, `blossom`, `bubbles`, `buttercup`, `banana`) with `_EndpointBalancer` ([`scripts/generate_qwen4_kd_pack.py`](../../scripts/generate_qwen4_kd_pack.py), [`scripts/qwen4_spark_fleet.py`](../../scripts/qwen4_spark_fleet.py)).
- **Measured (`200` `fixed-1k` questions / `98,382` prompt tokens, `0` errors, `0` reasoning leaks):**
  - `1 Spark (np=4, w=1)`: `2.309 q/s`, `1,135.7 tok/s`, `$0.00/hr`
  - **`5 Sparks (np=4 × 5, w=20)`:** **`13.956 q/s` (`6.04×` speedup)**, **`6,865.2 tok/s`**, `valid_mass_mean = 0.97098`, **`$0.00/hr`** (< 1 hr per 50k KD pack).
- See [`../qwen4_teacher_fleet_bench/README.md`](../qwen4_teacher_fleet_bench/README.md).

---

## 2. Track B Gate 0 — Real `Qwen4-35B-A3B` Architecture, CPU-PLE Offload & Prefix-Fork Probe

Receipts: [`gate0_lm_head_and_latency.json`](gate0_lm_head_and_latency.json), [`gate0_prefix_fork_abc.json`](gate0_prefix_fork_abc.json), [`gate0_layer_probe.json`](gate0_layer_probe.json)

- **Parameter Breakdown:** `55,964,637,040` total = **`508,559,360`** `lm_head` + **`20,480,458,752`** `ple_ngram_embedding` (`40.96 GB` BF16 at `ple_layer_ids=[2]`, natively CPU-offloadable via `--offload-ple-to-cpu`) + `34.98B` transformer trunk.
- **`option_slice` vs full `lm_head` Parity (`backbone.lm_head = None`):** `noul_max_prob_diff = 0.0`, `choice_max_prob_diff = 4.44e-08`.
- **Gate 0 Unquantized H200 Latency & Peak VRAM (with `lm_head` removed):**
  - `L40_option_slice`: `101.13 ms` (`1q`), `220.21 ms` / `22.02 ms/q` (`10q` fork), `111.75 GB`
  - `L40_none`: `101.38 ms` (`1q`), `221.33 ms` / `22.13 ms/q` (`10q` fork), `111.31 GB`
  - `L24_none`: **`61.08 ms`** (`1q`), `131.35 ms` / `13.13 ms/q` (`10q` fork), `82.59 GB` (`21.38B` GPU params sans PLE)
  - `L20_none`: **`52.91 ms`** (`1q`), `112.62 ms` / `11.26 ms/q` (`10q` fork), `75.22 GB` (`17.98B` GPU params sans PLE)
- **Prefix-Fork Root Cause Pinned:** `all_cache_immutable = true`, `all_top1_match = true`, `A vs B = 7.6e-6`, `A vs C = 3.25..5.51` logits (`0.048..0.058` prob) even with `fp32_deltanet_state=True`. Layer probe (`gate0_layer_probe.json`) shows BF16 split divergence starts at **Layer 0** (`0.0078..0.0156`) and compounds to `6.19..13.34` by Layer 39. Canonical eval & serving remain on exact `independent` mode.

---

## 3. Track B H200 (`BF16` + CPU-PLE, `500` Steps Each) — Full `fixed-1k` (`1,000` Rows) & `RW-V2` (`160` Images)

All arms trained cleanly (`500/500` steps, `0` OOM, `0` skipped, zero `lm_head` keys verified in safetensors for Arms 1, 3a, 3b).

| Arm | `lm_head` | GPU Params (sans PLE) | `fixed-1k` Micro Acc | `fixed-1k` Macro | **ACOS Field / Exact (`78` rows)** | Non-ACOS Micro / Macro | **Calib Acc (`n=6,529`)** | **ECE ↓** | **Brier ↓** | **`k > 26` (`n=86`)** | **`RW-V2` (`160` img / blank lift)** | H200 `1q` / `10q` p50 (ms) | H200 VRAM (GiB) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Native Qwen4 (ref)** | Full (`508M`) | `35.49B` | `~69.6%` | — | `86.62%` / — | — | — | `0.1168` | `0.2778` | — | — | — | — |
| **Run 2 (ref)** | Full (`508M`) | `35.49B` | `~65.3%` | — | `79.06%` / `0/78` | — | — | `0.1661` | `0.3717` | — | — | — | — |
| **Arm 1 (`L=40`, none)** | **0 keys** | `34.98B` | `68.77%` | `0.5094` | `86.95%` / `4/78` (`5.13%`) | `42.27%` / `0.5385` | `81.51%` | `0.0813` | `0.2832` | `53.49%` | `83.13%` (`+37.5 pp`) | `145.52` / `168.28` | `65.9` |
| **Arm 2 (`L=40`, slice)** | `0.5 MB` slice | `34.98B` | `64.93%` | **`0.5543`** | `78.85%` / `0/78` (`0.0%`) | **`44.65%`** / `0.5551` | `76.95%` | `0.1589` | `0.3786` | `8.14%` | **`87.50%`** (`+33.1 pp`) | `144.50` / `166.93` | `65.9` |
| **Arm 3a (`L=24`, none)** | **0 keys** | `21.38B` | `74.73%` | `0.5534` | `95.69%` / `15/78` (`19.23%`) | `44.17%` / **`0.5890`** | `88.57%` | `0.0227` | `0.1643` | **`56.98%`** | `79.38%` (`+35.0 pp`) | **`89.54`** / **`104.11`** | `40.4` |
| **Arm 3b (`L=20`, none)** | **0 keys** | **`17.98B`** | **`75.51%`** | `0.5354` | **`98.24%`** / **`39/78`** (`50.0%`) | `42.40%` / `0.5367` | **`89.51%`** | **`0.0186`** | **`0.1499`** | `52.33%` | `77.50%` (`+38.8 pp`) | `104.43` / `108.55` | **`34.0`** |

*Headline Slice Highlights (H200 BF16):*
- `BFCL` case-exact: **`100.0%`** on Arm 2, Arm 3a, Arm 3b (vs `10.53%` Arm 1).
- `GSM8K`: **`66.67%`** on Arm 1 (`L=40`), `52.78%` Arm 2, `33.33%` Arm 3a, `41.67%` Arm 3b.
- `HomeAppliance`: **`42.11%`** case / `95.64%` field on Arm 3a (`L=24`).
- `When2Call`: **`83.33%`** Arm 2, `55.56%` Arm 3a, `44.44%` Arm 1, `22.22%` Arm 3b.
- `RW-V2 TextVQA`: **`100.0%`** Arm 2, `95.0%` Arm 1, `92.5%` Arm 3a, `90.0%` Arm 3b.
- Calibration exclusions identical across all matched evals (`n_excluded=1,210`, `imputation_counts={}`).

Receipts: [`arm1_nolmhead_l40_eval.json`](arm1_nolmhead_l40_eval.json), [`arm2_slice_l40_eval_compact.json`](arm2_slice_l40_eval_compact.json), [`arm3a_trunc_l24_eval.json`](arm3a_trunc_l24_eval.json), [`arm3b_trunc_l20_eval.json`](arm3b_trunc_l20_eval.json).

---

## 4. Track B `1× L40S 48 GB` Quantized (`INT8` / `INT4`) + CPU-PLE Serving Certification

Verified on `NVIDIA L40S` (`46,068 MiB` VRAM, `$0.77/hr`) with [`scripts/certify_qwen4_clef_serving.py`](../../scripts/certify_qwen4_clef_serving.py) (`--offload-ple-to-cpu --max-seq-len 32768 --batch-size 4`, full `1,000`-row `fixed-1k` + `160`-image `RW-V2`). Weights reside quantized on GPU (`11.27–20.57 GB`) while `40.96 GB` PLE stays in host CPU RAM.

| Certified Build | `steady` / `1q` Peak VRAM | Eval `batch=4` Peak | L4 `24 GB` Serving (`<=22.5 GiB`) | L40S `48 GB` | `1q` p50 (PyTorch dequant)* | L40S / L4 `$/1M` (`1q`)* | `fixed-1k` Micro Acc | `fixed-1k` Macro | **ACOS Field / Exact** | **Calib Acc / ECE** | **`RW-V2`** (`p50 ms`) |
| :--- | ---: | ---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`arm3b_l20_int8`** (`L=20 INT8`) | `17.88` / **`18.03 GiB`** | `31.03 GiB` | **YES** | **YES** | **`657.17 ms`** | **`$140.56`** / **`$82.15`** | **`75.73%`** (`+0.22 pp`) | `0.5414` | **`98.69%`** / `44/78` | **`89.77%`** / **`0.0152`** | **`80.00%`** (`305.6 ms`) |
| **`arm3b_l20_int4`** (`L=20 INT4`) | **`10.50`** / **`10.72 GiB`** | `23.65 GiB` | **YES** | **YES** | `1,086.33 ms` | `$232.35` / `$135.79` | `75.45%` (`-0.06 pp`) | `0.5323` | **`98.69%`** / **`47/78`** | `89.43%` / `0.0247` | `76.88%` (`454.8 ms`) |
| **`arm3a_l24_int4`** (`L=24 INT4`) | `12.23` / `12.45 GiB` | `25.53 GiB` | **YES** | **YES** | `1,230.82 ms` | `$263.26` / `$153.85` | `74.39%` (`-0.34 pp`) | **`0.5426`** | `95.71%` / `13/78` | `88.18%` / `0.0244` | `78.13%` (`504.0 ms`) |
| **`arm1_l40_int4`** (`L=40 INT4`) | `19.16` / `19.42 GiB` | `34.47 GiB` | **YES** | **YES** | `2,113.71 ms` | `$452.10` / `$264.21` | `70.67%` (`+1.90 pp`) | `0.5149` | `90.39%` / `3/78` | `83.77%` / `0.0886` | **`82.50%`** (`912.1 ms`) |

*\*Note: Latency in `certify_qwen4_clef_serving.py` uses pure PyTorch per-expert on-the-fly dequant (`QuantizedQwen4MoeTextExperts`) to certify exact quantized accuracy and VRAM. Notice `INT8` skips 4-bit bit-unpacking and therefore ran `1.65×` faster than pure-PyTorch `INT4`; production serving should swap in fused W4A16/W8A16 MoE kernels.*

Receipts: [`l40s_arm3b_l20_int8.json`](l40s_arm3b_l20_int8.json), [`l40s_arm3b_l20_int4.json`](l40s_arm3b_l20_int4.json), [`l40s_arm3a_l24_int4.json`](l40s_arm3a_l24_int4.json), [`l40s_arm1_l40_int4.json`](l40s_arm1_l40_int4.json).

---

## 5. Cloud Spend & Checkpoint Registry

- **Vast.ai `1× H200` (`64972522`, `$4.68/hr`):** `2026-12-09T18:23:14Z` → `2026-12-09T21:33:45Z` (`3h 10.5m` ≈ **`$14.86`**, under `$40` cap) — Destroyed (`$0.00/hr`).
- **Vast.ai `1× L40S` (`64994935`, `$0.734–$0.77/hr`):** `2026-12-09T21:34:22Z` → `2026-12-10T12:10:45Z` (`14h 36.4m` including idle overnight gap + 4 full 1,000-row + 160-image certifications ≈ **`$11.15`**) — Destroyed (`$0.00/hr`).
- **Total Vast.ai Spend:** **`~$26.01`** (current spend: **`$0.00/hr`**).
- **HF Bucket Checkpoints (`~44 MB` each):**
  - **Best overall calibration / micro-accuracy (`L=20`, `INT8` L4-eligible `18.03 GiB`):** `hf://buckets/ericlewis/tern-decisions-master-v20-bucket/research/herb_pro_v3/arm3b_trunc_l20/final`
  - **Smallest / best generalist (`L=24`, `INT4` L4-eligible `12.45 GiB`):** `hf://buckets/ericlewis/tern-decisions-master-v20-bucket/research/herb_pro_v3/arm3a_trunc_l24/final`
  - **Full `L=40` zero-`lm_head` (`INT4` `19.42 GiB`, `RW-V2 82.5%`, `GSM8K 66.7%`):** `hf://buckets/ericlewis/tern-decisions-master-v20-bucket/research/herb_pro_v3/arm1_nolmhead_l40/final`
  - **Full `L=40` `option_slice` (`RW-V2 87.5%`, `BFCL 100%`):** `hf://buckets/ericlewis/tern-decisions-master-v20-bucket/research/herb_pro_v3/arm2_slice_l40/final`

## 6. Quick Start — How to Test Locally on a Single GPU

```bash
# 1. Sync a certified checkpoint (~44 MB) and eval panel
hf buckets sync hf://buckets/ericlewis/tern-decisions-master-v20-bucket/research/herb_pro_v3/arm3b_trunc_l20/final ./ckpt_l20
hf buckets sync hf://buckets/ericlewis/tern-decisions-master-v20-bucket/eval_harness/eval ./eval_panel

# 2. Run quantized + CPU-PLE evaluation (e.g. L4 24 GB or L40S 48 GB)
PYTHONPATH=src:scripts python scripts/certify_qwen4_clef_serving.py \
  --model-id Qwen/Qwen4-35B-A3B \
  --clef-ckpt ./ckpt_l20 \
  --quant-mode int8 \
  --offload-ple-to-cpu \
  --fixed1k ./eval_panel/fixed-1k.jsonl.gz \
  --max-rows 50 \
  --max-seq-len 32768 \
  --out-dir ./smoke_l20_int8 \
  --out-json ./smoke_l20_int8.json
```
