# Herb-Pro v2 (`Qwen4-35B-A3B`) Quantized Serving Architecture, Latency & Phased B200 Budget Spec

> **Date:** 2026-12-05  
> **Scope:** Companion serving, quantization, batching, and validation-budget architecture for `Herb-Pro v2` (`Qwen/Qwen4-35B-A3B`, `~55.96B` total / `~3B` active MoE parameters per token), complementing [`src/testforge/modeling/herb_qwen4_clef.py`](../src/testforge/modeling/herb_qwen4_clef.py) (`#50`, `04207f7`), the [`receipts/herb_pro_v2_gate/README.md`](../receipts/herb_pro_v2_gate/README.md) B200 gate receipt, and the [`receipts/herb_pro_v2_run1/README.md`](../receipts/herb_pro_v2_run1/README.md) Run 1 training/eval receipt.
> **Canonical Serving Status:** **`independent` (batched `1q` isolation)** is **canonical exact serving** (`0.000000` cross-question leakage, `1.3e-07` step-0 probability parity on `149/149` `k<=26` questions). **`forward_batched_prefix_fork` (`chunk_size=64`) is quarantined as `EXPERIMENTAL / NON-EXACT ON BF16 GATED-DELTANET`** after B200 verification showed native BF16 `Qwen4Moe` Layer-1 chunk-vs-state splits introduce `~0.897–0.899` mean (`3.75–3.84` max) normalized logit drift (`~0.011–0.012` mean, `0.077–0.086` max probability shift).

---

## 1. Executive Summary & Architectural Bridge (`Clef v1` -> `Herb-Pro v2`)

Prior `1× B200` (`#27` / `#42`, [`receipts/qwen4_35b_a3b_clef_v1/README.md`](../receipts/qwen4_35b_a3b_clef_v1/README.md), [`receipts/qwen4_clef_her66_compare/README.md`](../receipts/qwen4_clef_her66_compare/README.md)) and `$0/hr` GB10 Spark ([`receipts/qwen4_35b_a3b_spark_bench/README.md`](../receipts/qwen4_35b_a3b_spark_bench/README.md)) experiments established four concrete engineering constraints for `Qwen4-35B-A3B` typed decision serving:

1. **Frozen `35B-A3B` QSA representations transfer strongly, but bypassing `lm_head` dropped single-question priors:** `Clef v1` bypassed the `248,320`-vocab `lm_head` completely (`8.19M` FP32 `HybridSetAttentionHead` only), achieving strong `RW-V2` zero-shot VQA (`83.75%`, `-68.9%` ECE) and `Tools & Automation` gains while dropping `Knowledge & Reasoning` (`0.2699 -> 0.1844`) and `Retrieval & Classification` (`0.4331 -> 0.3503`) relative to zero-shot `1-tok logprob`. `Herb-Pro v2` restores zero-shot parity at step `0` via a **zero-initialized `lm_head` residual** paired with Clef, **upper-layer all-type `ScalarMix`**, **targeted upper-layer LoRA**, and **invariance regularizers**.
2. **4D masks alone do NOT isolate `30/40` `GatedDeltaNet` layers (`#50`):** `forward_shared_state_isolated` (`04207f7`) cleanly blocks cross-question attention in the `10` Qwen Sparse Attention (QSA) `full_attention` layers `[3, 7, 11, 15, 19, 23, 27, 31, 35, 39]`, **but the `30` `GatedDeltaNet` + `causal_conv1d` linear-attention layers consume only a 1D validity mask** (`exact_isolation_guaranteed = False`).
3. **Unaligned `L_prefix` splits + serial suffix branching stalled `forward_shared_prefix_fork` (`#42`):** On `smoke12_warm.json` (`1× B200`, `bs=1`, `fla 0.6.1`), splitting `[STATE]` at non-`64`-multiple token boundaries introduced Layer-0 DeltaNet divergence (`max_abs_logit_diff = 1.07–1.48` vs uncached `1q`), and running `M` suffix branches sequentially yielded **`543.90 ms` p50** (`34,737.79 ms` p95) rather than batched speedup.
4. **Quantization + Engram CPU offload cuts serving footprint from `~107 GB` (`1× B200`) to `~20–42 GB` (`1× L40S` / `1× H100` / `1× 24 GB` text-only):** Keeping the `20.48B`-entry per-layer n-gram Engram table (`per_layer_token_embd.weight`) in host CPU RAM reduces GPU HBM weight demand by `11.52–40.96 GB`, making `1× L40S 48 GB` (`~$0.42–$0.80/hr` Vast) and `1× H100 80 GB` (`~$1.74–$2.16/hr` Vast) practical serving targets under `forward_batched_prefix_fork`.

---

## 2. `Qwen4-35B-A3B` Checkpoint & `Herb-Pro v2` Memory Anatomy

### 2.1 Measured Parameter & Artifact Breakdown

From [`train_manifest.json`](../receipts/qwen4_35b_a3b_clef_v1/train_manifest.json), [`after_scorecard.json`](../receipts/qwen4_35b_a3b_clef_v1/after_scorecard.json), `codex-bliss` GGUF artifacts (`llama-server` `/v1/models` + `engram/README.md`), and [`herb_qwen4_clef.py`](../src/testforge/modeling/herb_qwen4_clef.py):

| Component | Exact Measured Count / Shape | BF16 Footprint | Quantized / CPU-Offloaded Option | Serving Notes |
| --- | --- | ---: | --- | --- |
| **Full HF Backbone** | `55,964,637,040` params (`~55.96B`; GGUF `56,376,690,560`) | `~111.9 GB` dec (`~104.2 GiB`) | `~36.0–37.0 GB` (FP8 trunk + CPU Engram) / `~20–24 GB` (INT4 trunk + CPU Engram) | Only `~3B` MoE params active per forward token |
| **Per-Layer Engram (`per_layer_token_embd`)** | `128 × 160,003,584` (`20.48B` values) | `40.96 GB` dec (`38.15 GiB`) | **`11.52 GB`** (`IQ4_NL`) · `15.36 GB` (`Q5_1`) · `21.76 GB` (`Q8_0`) | Offloadable to host RAM (`-ot per_layer_token_embd=CPU` / `--ple`), costing `0` VRAM |
| **Core MoE + Hybrid Attention Trunk (`40` layers)** | `30` `GatedDeltaNet`/`conv1d` + `10` QSA layers (`H=2048`, `hc_count=4`) | `~69.0 GB` dec | `~34.5 GB` (`F8_E4M3`) · `~18.5–23.0 GiB` (AWQ / `UD-Q4_K_XL`) | `codex-bliss` `UD-Q4_K_XL` `-00001-of-00002.gguf` = `24,719,106,144` B (`23.02 GiB`) |
| **Vision Projector + ViT (`mmproj`)** | `vision_hidden_size=1152` | `902,822,144` B (`0.84 GiB`) | Kept BF16/FP16 (`0.90 GB`) or FP8 (`~0.45 GB`) | Omit entirely (`0 GB`) for text-only workers |
| **Zero-Init `lm_head` Residual** | `248,320 × 2048` (`~508.6M` params) | `~1.02 GB` (`~0.95 GiB`) | `~0.51 GB` (`FP8`) or `< 5 MB` (option-token row gather) | Evaluated strictly at final option-prefix positions (`O(M)` rows) |
| **Clef Readout (`HybridSetAttentionHead`)** | `8,188,843`–`8,192,163` params (FP32) | **`~31.2 MiB`** | `~31.2 MiB` (always FP32-safe) | `head_width=768`, `sab_heads=8`, `sab_ffn=1536`, upper-layer all-type `ScalarMix` |
| **Targeted Upper-Layer LoRA + Invariant State** | Rank `16–32` on upper QSA/MLP projections | `~0.05–0.15 GB` | **`0 MB` extra** if pre-merged prior to FP8/INT4 export | Or `<0.2 GB` unmerged hot adapter (`HERB_LORA_PREMERGE=true` pattern) |

### 2.2 Why `30/40` `GatedDeltaNet` Cuts KV Cache `4×` — and How Cache Memory Scales

- **Linear-in-`L` KV cache applies ONLY to the `10` QSA `full_attention` layers** (`[3, 7, 11, 15, 19, 23, 27, 31, 35, 39]`), giving `4×` lower sequence KV growth than a 40-layer dense attention model.
- **Constant `O(1)`-in-`L` recurrent state applies to the `30` `GatedDeltaNet` + `causal_conv1d` layers:** Every independent sequence slot (or forked suffix branch in batch `[M, L_suf]`) stores fixed-size recurrent matrix + conv buffers independent of context length `L`.
- **Measured Empirical Anchors (vs Analytical Inference Projections):**
  - **Measured `1× B200` BF16 (`after_scorecard.json`):** `107,363.6 MB` (`clef_1q`, `1,867` tok) -> `107,466.3 MB` (`clef_1p9q_single_pass`, `2,212` tok; `+102.7 MB` delta for `+345` tokens + `10`-question Clef pooling).
  - **Measured `codex-bliss` GB10 `llama-server b12966` (`bench_receipt.json`):** `UD-Q4_K_XL` (`24.72 GB`) + `mmproj-BF16` (`0.90 GB`) + `-c 65536 -ctk q8_0 -ctv q8_0 -ot per_layer_token_embd=CPU` consumed **`25,570 MiB` (`24.97 GiB`)** GPU compute memory + **`20.9 GiB` host RSS** (housing the `11.52 GB` `IQ4_NL` Engram table + runtime), with prompt-cache slots logging `~321–387 MiB` per resident prompt entry.
  - **Important transparency note on exact micro-head KV sizing:** `Qwen/Qwen4-35B-A3B` exact `num_key_value_heads × head_dim` and `GatedDeltaNet` head counts live in upstream `config.json` (not emitted by `llama-server` `/props`), so batch-`M` cache sizing below combines measured single-slot `codex-bliss` (`64K` `q8_0`) / `B200` (`2K` BF16) memory footprints with standard per-layer scaling (`10` QSA KV layers + `30` recurrent snapshots) and is marked **[Projection]** where unmeasured at `M >= 16`.

### 2.3 Quantized Precision & Hardware Placement Matrix (`Herb-Pro v2`)

| Precision Tier | Engram (`per_layer_token_embd`) Placement | GPU Weights (`Trunk + mmproj + lm_head/Clef/LoRA`) | KV + `GatedDeltaNet` + Workspace Cache Budget | Total GPU VRAM Alloc | Host RAM Needed | Eligible Single/Multi-GPU Targets |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| **BF16 (Full HF, `B200` Measured Baseline)** | GPU HBM (`40.96 GB` BF16) | `~104.2 GiB` (`~111.9 GB` dec) | `~3–15 GB` (`107.4–107.5 GB` measured @ `2K`, `B=1`) | **`~107–125 GB`** | `~16–32 GB` | **`1× B200 (180 GB / 179.1 GiB)`** · **`2× H100 (TP=2, 160 GB)`** |
| **BF16 (CPU-Offloaded Engram)** | Host RAM (`40.96 GB` BF16 or `21.76 GB` Q8_0) | `~70–72 GB` (`~66–68 GiB`) | `~2–8 GB` (`B=1..8`, `4K–16K`) | **`~72–80 GB`** | `48–64 GB+` | **`2× H100`** (safe) · `1× B200` · *(`1× H100 80 GB` only at tight `<8 GB` KV cap)* |
| **FP8 (`F8_E4M3` + Pre-Merged LoRA)** | **Host RAM** (`21.76 GB` Q8_0 / `11.52 GB` IQ4_NL) | **`~36.0–37.0 GB`** (`~34.5` trunk + `~0.9` `mmproj` + `~0.5` `lm_head` + `0.03` Clef) | **`~2–6 GB`** (`L40S`, `M<=16`, `4–16K` FP8 KV) / **`~8–25 GB`** (`H100`, `M<=64`, `32K`) | **`~38–43 GB`** (`L40S`) / **`~45–62 GB`** (`H100`) | `32–48 GB+` | **`1× L40S (48 GB / 45.0 GiB usable)`** · **`1× H100 (80 GB / 79.6 GiB)`** |
| **FP8 (GPU-Resident `Q8_0`/`IQ4_NL` Engram)** | GPU HBM (`11.5–21.8 GB`) | `~48–58 GB` | `~8–16 GB` (`4–32K`, `B<=32`) | **`~56–74 GB`** | `~16 GB` | **`1× H100 (80 GB / 79.6 GiB usable)`** |
| **INT4 / `UD-Q4_K_XL` (Multimodal, CPU Engram)** | **Host RAM** (`11.52 GB` `IQ4_NL`) | **`~24.0–25.6 GB`** (`24.72` Q4 + `0.90` `mmproj` + `~0.5` `lm_head`/`0.03` Clef) | `~1.0–12 GB` (**`25.0 GiB`** measured @ `64K` `q8_0` on GB10) | **`~25.0–37 GB`** | `32 GB+` | **`1× L40S (48 GB)`** (high batch concurrency `M=16..64`!) · `1× GB10` (`$0/hr` owned) |
| **INT4 / AWQ (Text-Only or Quantized Vision, CPU Engram)** **[Projection]** | **Host RAM** (`11.52 GB` `IQ4_NL`) | **`~19.0–21.5 GB`** (`AWQ/IQ4_XS` text + option-gather `lm_head` + Clef) | `~1.0–2.5 GB` (`q8_0`/FP8 KV, `4K–8K`, `B=1..4`) | **`~20–24 GB`** | `24–32 GB+` | **`1× RTX 4090 (24.0 GB)`** · **`1× L4 (24 GB / 22.5 GiB usable)`** *(tight: omit `mmproj-BF16`)* |

> [!IMPORTANT]
> **`24 GB` VRAM Boundary Guardrail:** Measured `UD-Q4_K_XL` (`23.02 GiB`) + `mmproj-BF16` (`0.84 GiB`) totals `23.86 GiB` before KV/DeltaNet buffers (`24.97 GiB` measured GPU compute at `64K` on `codex-bliss`). Consequently, **full multimodal `UD-Q4_K_XL + mmproj-BF16` will NOT fit inside `22.5 GiB` usable on `nvidia-l4` or `24.0 GiB` on `RTX 4090`**; `24 GB` single-GPU deployments require **text-only AWQ / `IQ4_XS` (`~19–21 GB`) + host-RAM Engram** with short/moderate contexts (`<= 8K`, `B <= 4`), while **`1× L40S (48 GB)`** is the minimum comfortable high-concurrency single-GPU tier for multimodal INT4/FP8 serving.

---

## 3. `forward_batched_prefix_fork` [EXPERIMENTAL / QUARANTINED] vs Canonical `independent` Serving

> [!WARNING]
> **Serving Quarantine Notice (`2026-12-05` B200 Verified, [`receipts/herb_pro_v2_gate/README.md`](../receipts/herb_pro_v2_gate/README.md)):**
> `forward_batched_prefix_fork` is **quarantined as `EXPERIMENTAL / NON-EXACT ON BF16 GATED-DELTANET`** and **MUST NOT** be used where `< 1e-4` parity against `1q independent` is required. On real `Qwen/Qwen4-35B-A3B` (`transformers==5.26.0`, BF16), `broadcast_qwen4_cache(1)` matches an uncopied HF cache at `0.0`, but vanilla HF `Qwen4Moe` itself diverges by `0.00781` at Layer 1 (`GatedDeltaNet`) across any BF16 prefix/suffix split (`2.38e-6` in FP32), compounding to **`3.75–3.84` max (`0.897–0.899` mean) active-slot normalized logit diff** (`0.077–0.086` max / `0.011–0.012` mean probability diff), though `100%` of paired counterfactual flips remain intact. **`independent` (`forward_independent`, batched `1q` isolation)** is canonical exact serving (`0.000000` cross-question leakage, `1.3e-07` step-0 probability parity with `_format_qwen4_state_text`).

### 3.1 Resolving `#50` Parity Drift & Serial Suffix Bottlenecks

In [`src/testforge/modeling/herb_qwen4_clef.py`](../src/testforge/modeling/herb_qwen4_clef.py):
- `forward_shared_prefix_fork` prefilled `[STATE]` once (`B=1`), cloned `prefix_cache` `M` times, and ran a Python `for qi in range(q_count):` loop of `B=1` suffix forwards -> `M` kernel-launch cycles (`543.90 ms` p50 on `smoke12_warm.json`) plus Layer-0 `GatedDeltaNet` numerical drift (`max_abs_logit_diff = 1.07–1.48`) whenever `L_prefix` fell mid-chunk (`L_prefix % 64 != 0`).
- `forward_shared_state_isolated` packed all `M` branches in one `B=1` tensor with a 4D QSA mask, which leaked across the `30` `GatedDeltaNet` layers (`exact_isolation_guaranteed = False`).

By design intent (prior to quarantine on BF16 `GatedDeltaNet`), `forward_batched_prefix_fork` sought to combine shared-state isolation and batched GPU parallelism in three steps:

1. **Chunk-Aligned Shared `[STATE]` Prefill (`B = 1`, `chunk_size = 64`):**
   - Pad or align the common `[STATE]` (+ optional multimodal `pixel_values`) prefix to `L_pref_aligned = ceil(L_prefix / 64) * 64` (left-padding with `attention_mask = 0` inside `[0 .. pad_len)` or aligning split point to `GatedDeltaNet` `chunk_gated_delta_rule` `64`-token chunk boundary) so every `GatedDeltaNet` + `causal_conv1d` layer completes exact integer chunks before snapshotting state.
   - Run **one `B = 1` trunk forward** (`lm_head` NOT computed over prefix tokens), producing `prefix_cache = (qsa_kv[10], gdn_recurrent[30], gdn_conv[30])` and `rope_delta`.
2. **Batched Cache Fork Expansion (`1 -> M`):**
   - **QSA (`10` layers):** Logical broadcast / shared-prefix read (`PagedAttention` prefix block table in inference engines, or `.expand(M, ...)` + concatenated branch KV `[M, ...]` during Eager suffix attention) — **`0` duplicated prefix KV memory** when using shared prefix attention!
   - **`GatedDeltaNet` (`30` layers):** Clone/expand the `O(1)` recurrent & `conv1d` state tensors from `[1, ...]` to `[M, ...]` so each branch `i in 0..M-1` mutates its own isolated recurrent state in parallel during the batched suffix pass (designed for branch-level state isolation; quarantined on BF16 `GatedDeltaNet` due to Layer-1 chunk-vs-state numerical divergence — see canonical `independent` serving above).
3. **Single Batched `[M, L_suf_max]` Suffix Forward + Zero-Init `lm_head` Residual + Clef:**
   - Right-pad the `M` question suffixes (`L_suf_i ~ 30–120` tokens) to `[M, L_suf_max]` with per-branch `position_ids = L_pref_aligned + rope_delta + arange(L_suf_i)` and prefix+suffix `attention_mask`.
   - Execute **one batched trunk forward** (`M × ~3B` active MoE tokens processed together, turning `M` serial GEMV-bound small forwards into a single compute-friendly GEMM/MoE step!), gather final/span tokens **only**, compute the zero-init `lm_head` option-logprob residual (`O(M)` rows) + upper-layer all-type `ScalarMix` + `HybridSetAttentionHead` in FP32.

### 3.2 Future Shared-State Recurrence Backend Qualification Gate (A/B/C Offline Spec)

Canonical serving remains **`independent` (`forward_independent`)** until any future shared-state recurrence backend (e.g., FlashInfer indexed GDN or paged partial-tail recurrence) passes the following offline A/B/C qualification suite:

1. **Three-Way Parity Triplet (`A` vs `B` vs `C`):**
   - **A (Full `1q` Independent Baseline):** Uncached single-question sequence `[STATE + Q_i]`.
   - **B (Suffix Resumed Alone):** Shared `[STATE]` prefill snapshot resumed for `Q_i` alone with identical token IDs and `position_ids`.
   - **C (Suffix Resumed Beside Short & Long Siblings):** Shared `[STATE]` prefill snapshot resumed in a single batched pass alongside short and long sibling suffixes (`Q_0..Q_{M-1}`).
2. **Required Boundary & Dtype Sweep:**
   - Pin model, input, and cache dtypes separately in **both `FP32` and `BF16`** (noting external Qwen3.5 linear-attention dtype reports such as `transformers#46190` are cited strictly as a diagnostic analogy, not proof for `Qwen4-35B-A3B`).
   - Test prefix boundary lengths **`63`, `64`, and `65`** tokens under **both padded and unpadded** batches.
   - Verify **unchanged `[STATE]` prefix cache tensors** after suffix execution, explicit **`causal_conv1d` state isolation**, **PLE / Engram table isolation**, and **QSA KV isolation** (`< 1e-4` active-slot logit diff and `0` top-1 flips across all `A/B/C` triplets).

---

## 4. Throughput, Latency & Unit-Economics Model (`$/1M` Workflows)

> [!NOTE]
> **Measured vs. Projected Separation:** Tables below explicitly separate **directly measured receipts** (`herb-150m` on live `L4`, `Qwen4-35B-A3B` on `codex-bliss` GB10, `Qwen4-Clef` on `1× B200`) from **[Projection]** estimates for `forward_batched_prefix_fork` on `1× L40S` and `1× H100` (which have **not** yet been benchmarked live).

### 4.1 Directly Measured Latency & Unit-Economics Anchors

| Model / Mode | Measured Hardware & Rate | Workload | Latency (`p50` / `p95`) | Measured Throughput / Cost | Source Receipt |
| --- | --- | --- | ---: | ---: | --- |
| **`herb-150m` (BF16/FP8 + 4 Pre-Merged LoRAs)** | `1× L4` HF Endpoints (`$0.80/hr`; Vast `$0.27–$0.34/hr`) | `short_1q_noul` / `router_1q` | **`3.58–3.75 ms`** (`2.32 ms` W7 graph) | **`>= 593.5 QPS`**, **`<= $0.37 / 1M req`** | [`HERB_T4_VS_L4_COGS_ANALYSIS.md`](HERB_T4_VS_L4_COGS_ANALYSIS.md) |
| **`Qwen4-35B-A3B` `UD-Q4_K_XL` + Engram `IQ4_NL`** | `codex-bliss` GB10 (`$0.00/hr` owned) | `fixed-1k` 200-row 1-tok LP (`~1.3K–1.5K` tok/q) | **`344.88 ms / q`** (`1,116 ms` p95) | **`1,525–1,923 tok/s`** prompt (`~2.9 q/s`) | [`receipts/qwen4_35b_a3b_spark_bench/README.md`](../receipts/qwen4_35b_a3b_spark_bench/README.md) |
| **`Qwen4-35B-A3B` `UD-Q4_K_XL` (Multimodal VQA)** | `codex-bliss` GB10 (`$0.00/hr` owned) | `40` `RW-V2` real images (1-tok LP) | **`627.82 ms / item`** (`1,147 ms` p95) | `1,038.2 tok/s` prompt (`~1.6 img/s`) | [`receipts/qwen4_35b_a3b_spark_bench/README.md`](../receipts/qwen4_35b_a3b_spark_bench/README.md) |
| **`Qwen4-Clef` `final` (`independent`, `bs=4`)** | `1× B200` (`#64148452`, `$6.867/hr`, `fla 0.6.1`) | `fixed-1k` (`1,000` rows, `7,739` q, `~7.7 q/row`) | **`58.53 ms / row`** (`1,773 ms` p95, `bs<=4` amortized) | `727 s` total (`~10.6 q/s`, **`~$1.90 / 10K q`** @ `$6.87/hr`) | [`receipts/qwen4_clef_her66_compare/README.md`](../receipts/qwen4_clef_her66_compare/README.md) |
| **`Qwen4-Clef` `smoke12_warm` (`bs=1` matched)** | `1× B200` (`fla 0.6.1` warm) | `6` multi-Q rows (`~12.3 q/row`) / `6` `1q` rows | `single_q: 107.76 ms` · `ind: 302.34 ms/row` · `fork_serial: 543.90 ms/row` | Serial suffix Python loop degrades `fork` vs single-pass | [`receipts/qwen4_clef_her66_compare/README.md`](../receipts/qwen4_clef_her66_compare/README.md) |
| **`Qwen4-Clef` `1q` vs `1+9q` (`after_scorecard`)** | `1× B200` (`#64114688`, BF16) | `1,867` tok (`1q`) vs `2,212` tok (`1+9q` non-isolated) | `130.76 ms` (`1q`) -> **`132.01 ms`** (`13.20 ms/q`) | Demonstrates single-pass `1+9q` ceiling when prefix is shared | [`receipts/qwen4_35b_a3b_clef_v1/README.md`](../receipts/qwen4_35b_a3b_clef_v1/README.md) |

### 4.2 `Herb-Pro v2` (`forward_batched_prefix_fork`) Projected Latency & Cost (`10-Question` Shared-State Workflow)

**Modeling Basis `[Projection]`:** Standard `10`-question shared-state enterprise workflow (`M = 10`, shared `L_prefix = 1,536` tokens `chunk_size=64` aligned, `L_suf = 64` tokens/branch -> `640` batched suffix tokens vs `16,000` tokens across `10` independent forwards). Hardware rates reflect verified `2026-12-05` Vast.ai read-only quotes (`1× L40S`: `$0.42–$0.73/hr` `#57316443`/`#24964771`/`#54418457` and `$0.57/hr` `#58081963`; `1× H100_SXM`: `$1.74/hr` `#61121094`–`$2.16/hr`) alongside managed HF Endpoints rates (`L4`: `$0.80/hr`, `L40S`: `$1.80/hr`, `H100`: `$4.50/hr` per [`scripts/finops_cost_tracker.py`](../scripts/finops_cost_tracker.py)). Assumes `~65%` sustained serving utilization factor for throughput-normalized `$/1M` workflow COGS (`cost_per_1m_workflows = hourly_rate / (0.65 * peak_rows_per_sec * 3600) * 1e6`):

| Evaluation Strategy / Hardware Tier | Precision | `[Projection]` `ms / row` (`M=10`) | `[Projection]` `ms / question` | `[Projection]` Sustained Rows/s (at 65% util) | GPU Hourly Rate Range | `[Projection]` `$ / 1M` Workflows (`10q` each) | `[Projection]` `$ / 1M` Questions |
| --- | --- | ---: | ---: | ---: | --- | ---: | ---: |
| **`1q` Independent (Serial/Unshared)** on `1× L40S` | FP8 / INT4 | `~550–950 ms` | `~55–95 ms` | `~0.7–1.2 rows/s` | `$0.57–$0.80/hr` (Vast) | `~$130–$320` | `~$13–$32` |
| **Serial `shared_prefix_fork` (`#50`)** on `1× L40S` | FP8 / INT4 | `~320–580 ms` | `~32–58 ms` | `~1.1–2.0 rows/s` | `$0.57–$0.80/hr` (Vast) | `~$80–$200` | `~$8–$20` |
| **`forward_batched_prefix_fork` (`Herb-Pro v2`) on `1× L40S`** | **INT4 / FP8** | **`~45–90 ms`** | **`~4.5–9.0 ms`** | **`~7.2–14.4 rows/s`** | **`$0.57–$0.80/hr` (Vast)** / `$1.80/hr` (HF) | **`~$11–$31`** *(Vast)* / `~$35–$69` *(HF)* | **`~$1.1–$3.1`** *(Vast)* |
| **`forward_batched_prefix_fork` (`Herb-Pro v2`) on `1× H100 SXM`** | **FP8** | **`~20–40 ms`** | **`~2.0–4.0 ms`** | **`~16.2–32.5 rows/s`** | **`~$1.80/hr` (Vast)** / `$4.50/hr` (HF) | **`~$15–$31`** *(Vast)* / `~$38–$77` *(HF)* | **`~$1.5–$3.1`** *(Vast)* |
| **Baseline `herb-150m-rs` (Measured Reference Tier)** on `1× L4` | BF16/FP8 | `~18–39 ms` *(10× `3.6ms` or packed)* | **`3.58–3.89 ms`** *(measured)* | `>= 59.4 rows/s` (`593.5 QPS / 10`) | `$0.80/hr` (HF) | `<= $3.70` (`10q`) | **`<= $0.37`** *(measured cap)* |

### 4.3 Production Cascade Recommendation (`herb-150m` + `Herb-Pro v2`)

1. **Default High-QPS Route (`~80–90%` traffic):** Keep **`herb-150m-rs` on `1× L4` (`$0.80/hr`, `<= $0.37 / 1M req`, `3.6 ms`)** and **`herb-omni-v3-rs`** for standard text/audio/spatial-box workloads.
2. **Frontier / Escalation Tier (`~10–20%` traffic):** Deploy **`Herb-Pro v2` FP8 or `UD-Q4_K_XL` (CPU-offloaded Engram) on `1× L40S 48 GB`** (`~$0.57–$0.80/hr` Vast / `$1.80/hr` HF) or **`1× H100 80 GB` FP8** (`~$1.80/hr` Vast) via `forward_batched_prefix_fork` (`chunk_size=64`) specifically for borderline low-confidence `herb-150m` escalations (`0.20 < p < 0.80`), hard multi-step/tool reasoning, and high-value `M`-question batch workflows where `10–20×` prefix amortization keeps per-workflow cost at `~$0.01–$0.03` per `1,000` multi-Q workflows (`~$11–$31 / 1M` workflows).

---

## 5. Phased `Herb-Pro v2` B200 Validation Budget Proposal (Requires Explicit Founder Sign-Off)

> [!WARNING]
> **STRICT APPROVAL GATE — `$0` SPENT TODAY:** Do **NOT** launch any Vast.ai `B200` instance until BOTH prerequisites complete AND the Founder gives explicit written `"GO"` with the dollar/UTC cap below.

### 5.1 Entry Prerequisites (`$0` / Already Running)

1. **Code PR Merged (`origin/main`):** `Staff ML Systems`'s `Herb-Pro v2` PR (zero-init `lm_head` residual + Clef, upper-layer all-type `ScalarMix`, targeted LoRA + invariance regularizers, and `forward_batched_prefix_fork` `chunk_size=64`) passes `5/5` hosted `PR CI`.
2. **`HER-67` `25K` Text KD Pack Ready:** `codex-bliss` (`$0/hr`) completes `qwen4_35b_a3b_text_25k.parquet`, uploads directly to `hf://buckets/ericlewis/tern-decisions-master-v20-bucket/kd_packs/qwen4_35b_a3b_50k/`, and passes zero-GPU PR #46 `--preflight-audit` (`gate_pass: true`, `4/4` pinned holdout `registry_digests`).

### 5.2 Itemized Phase Budget (`1× NVIDIA B200`, `179.1 GiB` HBM3e, Vast Anchor `~$7.50/hr`)

Verified Vast.ai `1× B200` baseline quote: **`$7.501/hr`** (`#51577289` / `#51575937`, OR US, `179.1 GiB`, `22.9–71.0 Gbps`, `2,380+ GB` disk; historical `B200` runs `#64148452` `$6.867/hr`, `#64114688` `$7.591/hr`).

| Phase | Action & Scope | Est. Wall Time | Est. GPU + Storage Cost (`@ $7.50/hr`) | Fail-Closed Abort / Gate Criteria |
| --- | --- | ---: | ---: | --- |
| **Phase 0: Launch, Stage & `fork` Parity Preflight** | Provision `1× B200`; `hf buckets sync` weights, `fixed-1k`/`RW-V2`/`sealed_gate`, & `HER-67` packs into `/dev/shm`; pin immutable `Qwen4` tokenizer SHA-256 + `4/4` firewall digests; verify **`forward_batched_prefix_fork` (`chunk_size=64`) parity (`max_abs_logit_diff <= 1e-3`) vs `1q` independent** + measure `1q` vs `1+9q` baseline latency/VRAM | `15 min` | `$1.88` | **ABORT & DESTROY IMMEDIATELY** if `chunk_size=64` parity exceeds `1e-3`, firewall leaks `> 0`, or container/HF pull exceeds `20 min` |
| **Phase 1: Arm A (`Herb-Pro v2` Core Baseline)** | Train zero-init `lm_head` residual + upper-layer all-type `ScalarMix` (`~1,500–2,000` steps, `--max-wall-seconds 1800`); eval `smoke12` + `RW-V2` + `fixed-1k` slice (`bs=1` / `batched_prefix_fork`) | `30 min` | `$3.75` | Confirm `step 0` reproduces `before` baseline (`DI ~34.26` screen) and improves monotonically without `Knowledge` / `Retrieval` collapse |
| **Phase 2: Arm B (`Herb-Pro v2` Full + LoRA + Invariants + Cal)** | Train Arm A + targeted upper-layer LoRA + permutation/prefix invariance loss on `HER-67` Text/VQA (`~2,500–3,000` steps, `--max-wall-seconds 2400`); fit non-sharpening validation calibrator (`cal_a[1] >= 0.0`) | `40 min` | `$5.00` | Auto-halt cleanly at `--max-wall-seconds 2400` or NaN/divergence guard |
| **Phase 3: Full Matched Invariance, `fixed-1k`, `RW-V2` & Latency Receipt** | Evaluate `1,000`-row `fixed-1k` (preserving `ACOS` vs non-`ACOS` decomposition), `160`-row `RW-V2` (`real/blank/swap`), permutation/add-Q invariance (`0` cross-branch leakage), and `forward_batched_prefix_fork` `p50`/`p95` + peak VRAM | `25 min` | `$3.13` | Record immutable tokenizer SHA, `matched_denominators_audit.json`, and `B200` throughput/VRAM metrics |
| **Phase 4: Direct Bucket Archive & Verified Destroy** | Push checkpoints, receipts, and `preflight_audit.json` directly `Vast -> HF Bucket`; run `vast_fleet.py destroy <id> --execute`; verify `No Vast.ai instances found ($0.00/hr)` | `10 min` | `$1.25` *(+ `~$0.50` disk/net)* | Mandatory post-destroy `vastai show user` & `vast_fleet.py status` zero-burn verification |
| **Total Proposal** | **Phases 0–4 End-to-End** | **`120 min` (`2.00 hr`)** | **`~$15.51` expected** | **HARD DOLLAR CAP: `$20.00`** · **HARD WALL-CLOCK CAP: `+150 min` (`2h 30m` UTC)** |

### 5.3 Hard Stop-Loss & Teardown Protocol

1. **Mandatory `launch --dry-run` first:** Verify `vast_fleet.py` `dph_total <= $8.50/hr` (below `$18.00/hr` per-cluster guardrail) and record exact **launch UTC timestamp** + **hard destroy deadline (`launch + 150 min UTC`)**.
2. **Pre-authorized auto-abort triggers (no human wait):**
   - Phase 0 `chunk_size=64` parity fails (`max_abs_logit_diff > 1e-3`) or firewall audit fails (`gate_pass: false`) -> destroy within `5 min` (`<= $2.50` spent).
   - Wall clock reaches `+150 min` UTC OR estimated Vast spend reaches `$20.00` -> sync latest checkpoint/receipts to HF Bucket and immediately execute `vast_fleet.py destroy <id> --execute`.
3. **Post-run follow-up (separate Founder gate if Arm B clears `DI >= 38+` & non-regression):** Optional `$0.50–$1.50` `1× L40S` FP8 / `UD-Q4_K_XL` serving qualification pass to measure real `forward_batched_prefix_fork` `L40S` `p50/p95` vs Section 4.2 projections.
