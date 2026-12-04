# `Qwen/Qwen4-35B-A3B` Spark Readiness Audit (`codex-bliss`)

- **Audit Date (UTC):** `2026-12-04`
- **Target Node:** `codex-bliss` (`NVIDIA GB10`, `sm_121` / compute capability `12.1`, `aarch64`, Driver `580.178.04`, CUDA `13.0` / `nvcc`)
- **Node Headroom Observed:** `123 GiB` total unified RAM, **`108 GiB` available** alongside live `unsloth studio` (`:8888`, `PID 3774622`, `1.6%` mem) and `playground.py` (`:7860`, `PID 3638023`, `1.7%` mem); **`719 GB` NVMe free** (`/`).
- **Overall Verdict:** **READY via Unsloth GGUF + preinstalled `llama.cpp b12827` (`GO` for `$0/hr` local `1M`-context multimodal teacher once checkpoint download is approved); NOT yet ready for HF `safetensors` FP8/NVFP4 without installing SGLang/vLLM or upgrading `transformers`.**

---

## 1. Upstream Model & Quant Artifacts (Hugging Face API)

From `Qwen/Qwen4-35B-A3B` (`config.json`, `preprocessor_config.json`, `README.md`):
- **Architecture:** `Qwen4MoeForConditionalGeneration` (`model_type: qwen4_moe`, Apache 2.0, `image-text-to-text`, native `max_position_embeddings = 1,048,576`).
- **Parameters:** `35B` total / `3B` active (`40` layers: `10 × (3 × GatedDeltaNet linear_attention + 1 × Qwen Sparse Attention (QSA))`, `256` experts with `8` routed + `1` shared, `hidden_size = 2048`), **plus** a `20B` hashed n-gram Engram/PLE embedding table (`10,000,000` base vocab at layer `2`, `128 × 160,003,584`) and `2B` 1-layer `mtp` speculative head.
- **Vision Tower:** `27`-layer ViT (`hidden_size = 1152`, `out_hidden_size = 2048`, `patch_size = 16`, `spatial_merge_size = 2`, `temporal_patch_size = 2`); `mmproj-BF16.gguf` (`447M`, `0.84 GiB`) advertises `clip.projector_type = qwen3vl_merger`.

| Repository | Variant | Total Download Size | Format / Recipe | Notes |
| :--- | :--- | ---: | :--- | :--- |
| `Qwen/Qwen4-35B-A3B` | BF16 (`33` shards) | `113.68 GB` (`~105.9 GiB`) | Transformers BF16 | Requires `transformers >= 5.26.0.dev0` |
| `Qwen/Qwen4-35B-A3B-FP8` | FP8 (`33` shards) | `60.20 GB` (`~56.1 GiB`) | Transformers FP8 | FP8 MoE/attn/Engram, BF16 vision/MTP |
| `RadixArk/Qwen4-35B-A3B-NVFP4` | NVFP4 (`11` shards) | `46.92 GB` (`~43.7 GiB`) | ModelOpt `v0.48.0` (NVFP4 experts + FP8 PLE) | Targets SGLang |
| `unsloth/Qwen4-35B-A3B-GGUF` | `UD-Q4_K_M` + `mmproj-BF16` | `33.61 GiB` (`36.08 GB`) | `22.04 GiB` model + `10.73 GiB` `IQ4_NL` Engram + `0.84 GiB` vision | Modular 2-file split (`qwen4exp`) |
| `unsloth/Qwen4-35B-A3B-GGUF` | `UD-Q4_K_XL` + `mmproj-BF16` | `34.59 GiB` (`37.14 GB`) | `23.02 GiB` model + `10.73 GiB` `IQ4_NL` Engram + `0.84 GiB` vision | Recommended accuracy/memory balance |
| `unsloth/Qwen4-35B-A3B-GGUF` | `UD-Q5_K_M` + `mmproj-BF16` | `40.31 GiB` (`43.28 GB`) | `25.16 GiB` model + `14.31 GiB` `Q5_1` Engram + `0.84 GiB` vision | Higher-precision Engram (`0.0377` RMSE) |
| `unsloth/Qwen4-35B-A3B-GGUF` | `UD-Q6_K_XL` + `mmproj-BF16` | `49.47 GiB` (`53.11 GB`) | `28.36 GiB` model + `20.27 GiB` `Q8_0` Engram + `0.84 GiB` vision | Near-lossless (`0.0053` Engram RMSE) |
| `unsloth/Qwen4-35B-A3B-GGUF` | `UD-Q8_K_XL` + `mmproj-BF16` | `58.85 GiB` (`63.19 GB`) | `37.75 GiB` model + `20.27 GiB` `Q8_0` Engram + `0.84 GiB` vision | Fits `108 GiB` only cleanly with `-ctk q8_0` |
| `bartowski/Qwen4-35B-A3B-GGUF` | `Q4_K_M` + `mmproj-bf16` | `35.59 GiB` (`38.21 GB`) | `34.75 GiB` GGUF + `0.84 GiB` vision | Standard imatrix GGUF (`qwen4exp`) |

---

## 2. Local Runtime Verification on `codex-bliss`

1. **`llama.cpp` (`/home/ericlewis/.unsloth/llama.cpp/llama-server`):**
   - **Version:** `1.1.0-dev` (`b12827-mix-034de92`, commit `27ded53d0`, `cuda13-portable`, built for `sm_90,100,103,120,121` — includes native **`sm_121` GB10**!).
   - **CUDA 13 Runtime Libraries:** `libcudart.so.13`, `libcublas.so.13`, `libcublasLt.so.13` present under `/usr/local/cuda/lib64`.
   - **Architecture Support Verified in Local Source (`src/` & `tools/mtmd/`):**
     - `src/llama-arch.cpp` / `src/models/qwen4exp.cpp`: implements `LLM_ARCH_QWEN4EXP` (`"qwen4exp"`), matching the `general.architecture: qwen4exp` header verified in both `unsloth/Qwen4-35B-A3B-GGUF` and `bartowski/Qwen4-35B-A3B-GGUF`.
     - `tools/mtmd/mtmd-impl.h`: implements `PROJECTOR_TYPE_QWEN3VL` (`"qwen3vl_merger"`), matching `clip.projector_type: qwen3vl_merger` verified in `unsloth/Qwen4-35B-A3B-GGUF/mmproj-BF16.gguf` (`--mmproj`, `-fa`, `-ctk`, `-ctv`, `--mmap` flags confirmed via `llama-server --help`).
2. **Python Environments (`unsloth_studio`, `herb-venv`, `karpo_work`):**
   - `unsloth_studio`: `torch 2.13.0+cu130`, `transformers 5.5.4`, `unsloth 2026.11.12` (`vllm` and `llama_cpp` absent; `qwen4_moe` absent from `CONFIG_MAPPING`).
   - `herb-venv`: `torch 2.14.1+cu130`, `transformers 5.24.1` (`qwen4_exp` preview present, `qwen4_moe` absent; official safetensors target `5.26.0.dev0`).
   - `vLLM` / `SGLang`: not installed in any active runtime venv (only archived Oct/Nov source trees exist under `~/deployments/` and `~/spark-ds41f-*`).

---

## 3. Single-Spark (`108 GiB` Avail) Memory & `1M`-Context Budget

Only `10` of `40` layers use full KV attention (`num_key_value_heads = 2`, `head_dim = 256`), while `30` GatedDeltaNet layers hold constant `O(1)` recurrent state:
- **Full-attention K+V (`10` layers, `FP16`/`BF16`):** `10 × 2 × (2 × 256) × 2 B = 20,480 B/tok` (`20.0 KiB/tok` -> `20.0 GiB` at `1,048,576` tokens), plus `10 × 1 × 128 × 2 B = 2.5 KiB/tok` uncompressed QSA indexer keys (`~2.5 GiB` at `1M`, smaller with `4×` compression) = **`~21–23 GiB` KV at `1M`** (`~11–12 GiB` with `Q8_0` KV via `-ctk q8_0 -ctv q8_0`).
- **Fit Matrix (`codex-bliss` `108 GiB` available RAM):**
  - `Qwen/Qwen4-35B-A3B` (`113.68 GB` BF16): **DOES NOT FIT** alongside Studio/Playground + context KV.
  - `Qwen/Qwen4-35B-A3B-FP8` (`60.20 GB`) / `RadixArk/Qwen4-35B-A3B-NVFP4` (`46.92 GB`): fits in RAM, **NOT READY** locally without installing SGLang/`vLLM` or upgrading `transformers >= 5.26.0.dev0`.
  - **`unsloth/Qwen4-35B-A3B-GGUF` (`UD-Q4_K_XL` `34.59 GiB` incl. `mmproj`):** **READY & RECOMMENDED (`~49 GiB` total with `Q8_0` `1M` KV + `~3–4 GiB` compute scratch, leaving `~59 GiB` free RAM)**. Even `UD-Q6_K_XL` (`49.47 GiB`, `~64 GiB` total w/ `Q8_0` `1M` KV) fits within `108 GiB` while leaving `~44 GiB` margin, and the `10.73–20.27 GiB` Engram shard can additionally stay mmap'd on NVMe if tighter memory headroom is needed.
- **Next Action (when `$0` download is greenlit):** Fetch `UD-Q4_K_XL` (`23.02 + 10.73 GiB`) + `mmproj-BF16.gguf` (`0.84 GiB`) cleanly (~`34.59 GiB` total, well within `719 GB` disk free) and run a smoke generation + image test against `llama-server b12827` (`LD_LIBRARY_PATH=/usr/local/cuda/lib64`) to confirm runtime parity.
