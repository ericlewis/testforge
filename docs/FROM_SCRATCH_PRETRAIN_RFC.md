# From-Scratch System One Foundation Model — Pretraining RFC (Division 4)

- **Author / Owner:** `@svp-pretrain` (Division 4: `@vp-data`, `@vp-pretrain`, `@vp-scaling`, `@eng-data-audit`, `@eng-data-synth`, `@eng-arch`, `@eng-optim`, `@eng-scale`, `@eng-proxy`)
- **Cross-Division Sign-Offs:** `@vp-evals` (`eval_firewall_v1` `UNCONDITIONAL GO`), `@vp-research` & `@svp-ai` (empirical `Herb-150M` / `Herb-380M` / `Omni v3` lessons)
- **Date:** `2026-12-01`
- **Status:** **RFC Ready — Execution Gated on Coordinator / Founder Spend Sign-Off** (`$0.00/hr` active Vast spend, `0` Sparks held)

> **Executive Summary:** Train TestForge's own **from-scratch System One bidirectional foundation encoder** (`Herb-380M` primary flagship, `Herb-500M` GQA stretch tier, `Herb-150M` Phase 5C distilled edge tier, `Herb-50M` `$0/hr` Spark proxy) natively for single-pass `[STATE]/[Q]/[O]` inference (`0` generated output tokens) with **zero-edit Candle Rust `herb-serve` parity**. By baking native `lean_start` shared-state packing into Stage-2 Mid-Training (`4k -> 32k`), enforcing `eval_firewall_v1` (`0.00%` collision tolerance), applying a **Two-Tier Hierarchical Mixture Law** (`0.72` broad multi-domain core / `0.28` specialist & protected replay), and optimizing with **Muon + AdamW (`WSD 1-sqrt`)**, we eliminate the `-15.8 pt` format-transfer tax observed when retargeting `vllm-sr/vela3-fast` to `lean_start` while preserving commercial-clean and research-KD release tracks.

---

## 1. Empirical Lessons Absorbed (`Herb-150M`, `Herb-380M`, `Omni v3`, `router/span`)

This blueprint bakes in seven empirical laws established across Division 1 (`Herb-150M`, `Herb-380M`, `Omni v3`) and Division 4 (`bench_herb_optim_spark.py`, `bench_pretrain_proxy_spark.py`):

1. **`380M` Primary Flagship + `380M -> 150M` Distillation (`#588`, `#679`, `#680`):**
   - `Herb-150M` (`24L, H=768`) saturated near `~43.1` Official DI `0.3` in Cluster E even under `50.36` `vela3-fast` 2-order KD.
   - `UltraBERT-380M` (`24L, H=1024, I=3072, 8h, V=49152`) already runs **Day-Zero in Candle Rust `herb-serve`** at **`5.14 ms` (`1q`) / `1.02 GiB` VRAM** (`7.85e-8` FP32 parity) with zero Rust changes. We therefore train `380M` as primary flagship (plus `500M` GQA stretch) and distill `380M -> 150M` via 3-level `SameFamilySuperTeacherKD` (`src/testforge/training/herb_380m_kd.py`).
2. **Eliminate the Foreign-Format Transfer Tax via Native `lean_start` Mid-Training (`#662`, `#681`):**
   - In Cluster G Phase 5B v2, `vllm-sr/vela3-fast` (`soup_X2`, `50.36` DI `0.3`) dropped to **`34.58` `di_fixed1k`** (`50.07` raw) under a `600`-step frozen-backbone probe because `vela3-fast` had never seen Herb's `lean_start` `[STATE]/[Q]/[O]` JSON layout (having been trained with `8` appended marker tokens `49152..49159`).
   - Baking native `lean_start` over canonical `vocab_size = 49152` (`bos=0, pad=0, sep=15, mask=16`, zero added control tokens) directly into **Stage-2 Mid-Training (`4k -> 32k`)** eliminates this cold-start tax from step 0.
3. **Two-Tier Hierarchical Mixture Law — Never Flat `sqrt(N)` Over 50+ Micro-Shards (`#681`, `#685`):**
   - Cluster G Phase 5B v2 proved that naive `sqrt(N)` sampling across `58` shards drowned broad `v19_stage1_820k` + `v20_stage2_260k` coverage under ~50 narrow auxiliary shards (`36.19` vs Run 1's `41.21` on a single broad Karpo shard).
   - `configs/from_scratch_mixture_v1.json` locks **hierarchical bucket quotas** (`0.72` Broad Multi-Domain Core / `0.28` Specialist & Protected Replay) before `alpha = 0.40` within-bucket sampling.
4. **Broad Multi-Domain `commercial_clean` Grounding (`#681`, `#697`):**
   - The `6` on-disk `commercial_clean` text shards alone (`entity_other_v1`, `negation_noul_v1`, `v55_gen4`, etc.) collapsed `34.58 -> 11.33–12.23` (`arcC = 0.00`) in Cluster G due to narrow template overfitting (and `high_k_intent` has `0` on-disk `commercial_clean` shards).
   - Our `commercial_clean` track mandates broad Apache-2.0/MIT/CC-BY multi-domain QA, NLI, science, code, and math (`FineWeb-Edu`, `DCLM`, `Stack-Edu`, `FineMath`, `SciQ`, `ARC`, `HellaSwag`, `WinoGrande`, `ANLI`, `BoolQ`, `Cloudflare/clairic`) converted to `lean_start` alongside `state_machine_16k` and `entity_other_v1`/`negation_noul_v1`.
5. **No-Bridge Early-Fusion Vision + Backbone-Through InfoNCE (`#622`, `#634`, `#679`):**
   - **Never** run frozen-backbone Stage-1 projector warmup (causes `4.4×–13.3×` visual contrast collapse) and **never** add cross-attention bridges (`+4 ms` serving tax).
   - Use **ContextVar-gated `ModalityLoRALinear` (`0.000000` off-adapter text diff, `0.00 ms` FP32 pre-merged runtime tax)** + **Backbone-Through Symmetric InfoNCE** (`src/testforge/modeling/omniv3_infonce.py`, positive captions only) at `hi256` resolution, which delivered `+10.70 pp` mean OOD real-vs-blank lift across `5/5` vision gates (`ChartQA-Hard +17.8 pp`, `100%` defect demo) in Cluster F.
6. **Decoupled Stage-3b `SpatialBoxHeadV3` + `box_lora` (`#634`):**
   - Training `box` inside Stage-2 VQA LoRA starved localization (`mIoU = 0.085`). Freezing VQA `ModalityLoRA` and training `box_head` + a dedicated `17 MB` `box_lora` (`#634` proved `4.4×` `mIoU` `0.0839 -> 0.3688`, `absent_fp_rate 100% -> 13.3% / 3.3%`, and `0.000000` text/VQA drift) isolates spatial localization cleanly.
7. **Zero-WD, Scalar `rank_gate ()`, and Perm/Negation Invariants (`#601`):**
   - Enforce `audit_zero_wd_names == []` (zero weight decay on `embed_tokens`, norms, biases, queries, scales, slopes, `rank_gate`), `normalize_portable_head_state_dict` (0-D FP32 `rank_gate ()`, rejecting `[1]`), `allow_state_to_single_q=False` (`0.0%` option-order flip rate), and 2-order option permutation consistency (`perm_weight = 0.30`).

---

## 2. Deliverable & Branch Inventory (Division 4 Rollup)

All implementation modules, configs, benchmarks, and unit tests are cleanly isolated across Division 4 branches atop `origin/main` (`e05d776`) with **zero `deploy/herb_serve_rs/` edits**, **zero `paper/` (singular) edits**, and **zero file overlap**:

| Owner | Branch (`commit`) | Artifacts Delivered | Verification Receipt |
| :--- | :--- | :--- | :--- |
| `@svp-pretrain` | `swarm-svp-pretrain-rfc` | `docs/FROM_SCRATCH_PRETRAIN_RFC.md`, `docs/INDEX.md` | `scripts/verify_docs_drift.py --strict` |
| `@vp-data` (`@eng-data-audit`, `@eng-data-synth`) | `swarm-vp-data-69912ad1` (`3c0f4e0`) | `configs/from_scratch_mixture_v1.json`, `src/testforge/data/from_scratch_mix.py`, `scripts/audit_from_scratch_corpus.py`, `tests/test_from_scratch_{mixture,firewall}.py` | `29 passed` (VP-Data) + `20/20 PASS` independent `UNCONDITIONAL GO` (`@vp-evals` `#701`) |
| `@vp-pretrain` (`@eng-arch`, `@eng-optim`) | `swarm-vp-pretrain-75b008c4` (`ee12856`) | `configs/herb_foundation_tiers.json`, `src/testforge/modeling/herb_foundation.py`, `src/testforge/training/herb_optim.py`, `scripts/bench_herb_optim_spark.py`, `tests/test_herb_foundation_{arch,optim}.py` | `40 passed, 1 skipped` (`flash_attn` absent in `tern_rlcd/.venv`) + `INTEGRATED_E2E_OK` on `bunny`; `~/bucket/research/herb_optim_spark_20261201.json` on `buttercup` |
| `@vp-scaling` (`@eng-scale`, `@eng-proxy`) | `swarm-vp-scaling-7a1ab027` (`bd991f2`), `swarm-eng-scale-02580dfe` (`93cb040`), `swarm-eng-proxy-50b74998` (`51b6196`) | `src/testforge/training/pretrain_scaling.py`, `configs/pretrain_vast_tiers_v1.json`, `scripts/plan_pretrain_vast_tiers.py`, `src/testforge/eval/pretrain_proxy_suite.py`, `scripts/bench_pretrain_proxy_spark.py`, `tests/test_{pretrain_scaling,pretrain_proxy_suite}.py` | `9/9 PASS` scaling; `--check --live` Vast planner PASS; `6/6 PASS` proxy on `banana` (`~/bucket/research/pretrain_proxy_spark_20261201.json`) |

---

## 3. Model Architecture & Zero-Edit Rust `herb-serve` Parity

Defined in `configs/herb_foundation_tiers.json` and implemented in `src/testforge/modeling/herb_foundation.py`, every tier matches Candle Rust's `UltrabertConfig` and `UltrabertBackbone::load` (`deploy/herb_serve_rs/src/model/ultrabert.rs`) **with zero Rust code changes**.

### 3.1 Four-Tier Capacity Matrix

All tiers lock `vocab_size = 49152` (`bos=0, pad=0, eos=0, im_start=1, im_end=2, sep=15, mask=16`), `head_dim = 128`, bias-free `SwiGLU` MLP, FP32-variance Pre-RMSNorm (`eps = 1e-6`), untied `lm_head`, and 2:1 local/global attention (`attention_windows = [128, 128, null]*k`, `rope_theta = [10000.0, 10000.0, 2560000.0]*k`, `max_position_embeddings = 32768`, all dimensions multiples of `128`).

| Tier | Role | `L / H / I / nh / nkv` | Exact Backbone Params | Non-Embed Params | Head Params | Exact Total Params | Rust Parity Target |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | :--- |
| **`herb_50m_proxy`** | `$0/hr` Spark IsoFLOP & mixture proxy | `12 / 512 / 1024 / 4 / 4` | `56,635,904` (`56.64M`) | `31,470,080` | `824,991` | `57,460,895` (`57.46M`) | Dynamic `UltrabertConfig` |
| **`herb_150m`** | Edge serving & Phase 5C KD student | `24 / 768 / 1024 / 6 / 6` | `151,032,576` (`151.03M`) | `113,283,840` | `1,856,497` | `152,889,073` (`152.89M`) | `herb-150m-rs` |
| **`herb_380m`** | **Primary Flagship** & super-teacher | `24 / 1024 / 3072 / 8 / 8` | `377,537,536` (`377.54M`) | `327,205,888` | `3,288,351` | `380,825,887` (`380.83M`) | `herb-380m-rs` (`5.14ms` / `1.02 GiB`) |
| **`herb_500m`** | Stretch 2:1 GQA flagship | `24 / 1280 / 3456 / 10 / 5` | `499,447,040` (`499.45M`) | `436,532,480` | `3,552,543` | `502,999,583` (`503.00M`) | Dynamic `UltrabertConfig` GQA |

### 3.2 Dual Attention Backend, Native System One Heads & Bundle Contract

- **Dual Attention Backend (`HerbBidirectionalAttention`):**
  1. *Packed FlashAttention-2 (`flash_attn_varlen_func`):* Uses `cu_seqlens`, `causal=False`, and `window_size=(128, 128)` / `(-1, -1)` for zero-padding-waste packed pretraining (`Stage 1` and multi-doc `Stage 2`).
  2. *Prefix-Tree Shared Logical RoPE 4D SDPA (`forward_tree_sequence` / `forward_packed_decisions`):* Shares `[STATE]` prefix KV/RoPE across `[Q]`/`[O]` branches with `allow_state_to_single_q=False`, verified at **`0.0%` option-order flip rate** and **`< 1e-5`** tap parity vs dense reference.
- **Heads & Modularity (`HerbFoundationForMaskedLM` / `HerbFoundationForDecisions`):**
  - `PortableHybridSetAttentionHead` (`LayerScalarMix` stride `2` for `50M/150M` and stride `4` for `380M/500M`, FP32 `AttentiveSpanPool`, 1-layer permutation-equivariant `SetAttentionBlock`, ordinal `score` head, and strict **0-D FP32 `rank_gate ()`** enforced by `normalize_portable_head_state_dict`).
  - `SpanBilinearHead` (`proj_dim=192`, `max_span_tokens=64`, `cal_span_t=1.0`, `label_scale=10.0`) + ContextVar-gated `TaskLoRALinear` (`r=32`, `alpha=64`) and `ModalityLoRALinear` (`0.000000` verified off-adapter diff).
  - `export_herb_bundle()` emits `config.json`, `model.safetensors` (BF16 or per-output-channel `float8_e4m3fn` + `*_scale` FP32), `joint_head.safetensors`, `joint_head_config.json`, `decision_config.json`, and `adapters/span_{mode}.safetensors`.

---

## 4. Firewall-Cleared Dataset Mixture & 3-Stage Curriculum

Defined in `configs/from_scratch_mixture_v1.json` and enforced by `src/testforge/data/from_scratch_mix.py` and `scripts/audit_from_scratch_corpus.py`.

### 4.1 Verified `~/bucket/` Inventory & Zero-Leakage Firewall (`eval_firewall_v1`)

Audited against `~/bucket/data_packs/typed_decisions_master_v1/manifest.json` (`91` shards, `validate_master_manifest=True`) and `~/bucket/eval_harness/eval_firewall_v1.json` (`37,651` BLAKE2b text hashes, `20,053` case IDs across 10 sealed suites):

- **Train-Cleared Inventory (`79` shards: `61` text+routing + `18` multimodal, `7,907,850` rows, `7,174,342,990` B, est. `~18.41B` chars / `~5.11B` tokens @ `3.6 chars/tok`):**
  - **`commercial_clean` (`27` shards, `583,899` rows, `1,620,666,303` B):** `6` on-disk text (`388,380` rows), `18` multimodal (`30,000` `omniv3_vision_wave2` across 14 shards + `165,519` `mm_v2` across 3 shards + 1 procedural `box` spec), and `3` external HF routing/span sources (`router-signal-suite` strict-CLEAR, `RAGTruth` MIT, `QuAC/DuoRC/QASPER/CUAD-QA` CLEAR).
  - **`research_kd` (`52` shards, `7,323,951` rows):** `Karpo-31B-KD` text waves (`stage1`, `stage2_ready`, `stage3_ready`).
  - **Auxiliary Verified Assets:** `entity_other_v1/train.jsonl` (`4,380` rows), `negation_noul_v1` (`5,280` train rows / `22` specs), `router_lora_v2` (`28,990` rows, `10` signals, `16.91 MB`), `span_lora_v1` (`pii`/`ner`/`hallucination` + `Cloudflare/clairic` verbatim UTF-16 target for `span_evidence`).
- **Sealed Eval (`12` `eval_only` shards, `25,448` rows):** Strictly quarantined (`eval_cal/`, `entity_other_v1/eval_sealed.jsonl`, `mm_v2/*eval*`, `multi_image_box_sealed_v1`, `span_eval_sealed_v1`).
- **Firewall Hygiene & Explicit Blocklist (`@vp-evals` `#701` `UNCONDITIONAL GO`):**
  - All `23` on-disk `commercial_clean` shards + `entity_other_v1` + `negation_noul_v1`: **`0.00%` eval collisions (`0` zero-mass rows)**.
  - **Row-Level `research_kd` Filter (`row_level_firewall_filter_required_for_kd: true`):** Audit of `7,500` sampled `research_kd` rows caught `w9_hs:wikihow~8146` (`bff770...`) in `p1_stage1_v19_820k`, `w9_hs:wikihow~2874` (`3e5ebe...`) in `v11_1_stage1_kd`, and `3` limerick boilerplate hashes (`5effc7...`, `baffce...`, `5a82b1...`). `filter_admitted_rows_with_firewall()` strips all hash/ID/zero-mass matches at admission time (`@vp-evals` adversarial spoofed-path `400`-row `vela3` test confirmed **`0` post-filter violations**).
  - **Unconditionally Blocked Paths:** `data_packs/vela3_gold_gated_32k_cluster_e.parquet` (`27,982` rows, **`330` `eval_firewall_v1` collisions** incl. `6` genuine `ContractNLI` NDA leaks + `188/619` 6-gram hits + missing license), `stage2/` (`v20_stage2_260k` exact SHA-256 duplicate + superseded drafts), `stage3_pending/` (`21` files, `1.34M` rows), `stage3_unscored/` (`1` file, `60k` rows), and all `eval_only` shards.

### 4.2 Three-Stage Curriculum, Histograms & Native `lean_start` Packing Receipts

| Stage | Objective & Sequence Regime | Length Histogram (`<=4k / 4k-8k / 8k-16k / 16k-32k`) | Track Mixture (`commercial_clean` / `all`) |
| :--- | :--- | :--- | :--- |
| **Stage 1: Pretrain** | Bidirectional MLM + span corruption (`4k/8k` multi-doc packed, `pad_multiple=128`) | `0.75 / 0.25 / 0.00 / 0.00` | Web-Edu/DCLM (`0.44`/`0.42`), Stack-Edu/v2 (`0.22`/`0.21`), FineMath/OWM (`0.16`/`0.15`), Open QA/NLI + `clairic` (`0.10`/`0.14`, `+v19_820k` in `all`), Synthetic State-Machine Prose (`0.08`). *(Note: upstream `ODC-BY` pretraining corpora require permissive-license review separate from local `classify_license_tier`.)* |
| **Stage 2: Mid-Train** | `4k -> 8k -> 16k -> 32k` RoPE extension (`global_rope_theta`: `160k -> 640k -> 1.28M -> 2.56M`, phase token fracs `0.25/0.30/0.25/0.20`) + **native `lean_start` `[STATE]/[Q]/[O]` shared-state packing** (`max_questions_per_seq=8`) | `0.40 / 0.28 / 0.20 / 0.12` | Long-Doc Web/Code (`0.30`/`0.22`), State-Machine Simulators (`0.28`/`0.20`), `lean_start` Broad QA Bridge (`0.24`/`0.30`), Span/Router Long-Ctx (`0.18`/`0.14`), Karpo Anchor (`0.00`/`0.14`). |
| **Stage 3: System One Post-Train** | All 6 primitives (`choice 0.38, noul 0.22, score 0.14, span 0.10, router 0.08, box 0.08`) + **Two-Tier Law (`0.72` Broad Core / `0.28` Specialist+Replay)** + Gate 2A (`alpha=0.40`, caps) + `#343` floors (`tool>=0.04, high_k>=0.05, cal>=0.03, sm16k>=0.06`) + decoupled Stage-3b `box` | `0.62 / 0.20 / 0.11 / 0.07` | Broad Multi-Domain Decision (`0.36`/`0.40`, incl. `v39`/`v41` headroom & broad Apache-2.0/MIT QA + `clairic`), LongCtx State Machine (`0.14`/`0.12`), Protected Replay (`0.18`/`0.18`), Negation/Entity (`0.10`/`0.08`, `perm=0.30`), Span/Router (`0.12`/`0.12`), Multimodal Vision/AV/Box (`0.10`/`0.10`). |

**Measured Real-Row `lean_start` Packing Throughput (`from_scratch_mix.py`, `896` rows, `W=8, G=2` `LPTTokenBalancedStepBatches`):**
- `4k`: `1,538.1 rows/s`, **`456,615.0 tok/s`**, **`99.763%`** efficiency, **`0.00%`** DDP idle bubble.
- `8k`: `1,461.9 rows/s`, **`604,051.5 tok/s`**, **`99.875%`** efficiency, **`2.40%`** DDP idle bubble.
- `32k`: `976.6 rows/s`, **`572,205.8 tok/s`**, **`99.912%`** efficiency, **`6.03%`** DDP idle bubble (`>32k` overflow `= 0`).

---

## 5. Optimization, Precision & `$0/hr` DGX Spark Throughput Receipts

Implemented in `src/testforge/training/herb_optim.py` and benchmarked live on NVIDIA GB10 (`buttercup`, `119.63 GiB` unified memory, `PyTorch 2.14.1+cu130`, receipt `~/bucket/research/herb_optim_spark_20261201.json`):

- **`MuonAdamWHybrid` + Zero-WD Audit:**
  - `newton_schulz_5` (5-step quintic orthogonalization, `momentum=0.95`, `nesterov=True`, `0.2 * sqrt(max(rows, cols))` RMS scaling, `weight_decay=0.05`) applied strictly to 2D hidden encoder matrices (`q/k/v/o/gate/up/down`).
  - Decoupled FP32-state AdamW (`betas=(0.9, 0.95)`) on `embed_tokens`, norms, `lm_head`, and FP32 System One heads; `audit_zero_wd_names(param_groups) == []` enforced at startup.
- **WSD Schedule & Dual EDM2 EMA:** `WSDScheduleConfig` (`warmup=0.02`, `stable=0.78`, `cooldown=0.20`, `1-sqrt` or `cosine` to `min_lr_ratio=0.05`, `max_grad_norm=1.0`, Dual EDM2 `gammas=[16.97, 6.94]`).

### 5.1 Live NVIDIA GB10 (`buttercup`) Throughput, Memory & Convergence Receipts

| Tier (`seq=2048, bs=4, BF16`) | AdamW `tok/s` (Alloc GiB) | Muon+AdamW `tok/s` (Alloc GiB) | Muon + Selective Ckpt | Muon + Full Ckpt | Muon `fp8_scaled_mm` |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **`herb_50m_proxy`** | `31,972.4` (`3.92`) | `22,037.2` (`3.80`) | — | — | `12,310.5` (`4.46`) |
| **`herb_150m`** | `11,583.2` (`8.91`) | `8,811.5` (`8.48`) | — | `7,587.3` (`3.14`) | `4,624.3` (`9.63`) |
| **`herb_380m`** | `6,929.7` (`16.32`) | **`5,921.5`** (`15.10`) | `5,436.3` (`10.15`) | `4,987.4` (**`5.73`**) | `2,803.0` (`18.81`) |
| **`herb_500m` (`2:1 GQA`)** | `5,493.3` (`20.01`) | `4,606.3` (`18.38`) | — | `3,903.6` (`7.45`) | — |

- **Long-Context Scaling (`Muon+AdamW` BF16, `8,192 tok/step`):** `herb_380m` achieves **`5,041.9 tok/s`** (`15.13 GiB` no-ckpt) / **`4,318.6 tok/s`** (`5.73 GiB` full-ckpt) at `seq=4096`, and **`3,917.4 tok/s`** (`15.19 GiB`) / **`3,415.9 tok/s`** (`5.74 GiB`) at `seq=8192`. `herb_500m` full-ckpt hits `3,404.1 tok/s` (`7.44 GiB`) at `seq=4096` and `2,706.5 tok/s` (`7.45 GiB`) at `seq=8192`.
- **Muon vs AdamW & WSD Convergence:**
  - `herb_380m` (30 steps @ `seq=2048`, `WSD 1-sqrt`): **Muon+AdamW hits `0.0022` final loss** (`mid=0.0078`, `mean_gnorm=1.4434`) vs **AdamW `0.0190`** (`mid=0.1269`, `mean_gnorm=1.8744`), with `0` NaN/Inf and **`31.32 dB` post-quant FP8 E4M3FN SNR** (`cos=0.99963`).
  - `herb_50m_proxy` (80 steps @ `seq=1024`): `wsd_cosine` (`0.0077`) and `wsd_1sqrt` (`0.0087`) cut final loss ~2× vs immediate `cosine` (`0.0151`); `fp8_qat` and `fp8_scaled_mm` both converge cleanly (`0.0088`, `>31.5 dB` SNR).
- **Precision Policy:** Because eager `torch._scaled_mm` without fused TransformerEngine kernels incurs a `~2.1×` Python launch tax on GB10 (`2,803` vs `5,921.5 tok/s`), default training uses **BF16 autocast + FP32 master/head** (or `fp8_qat` at `3.3%` overhead) and exports per-channel `float8_e4m3fn` for Rust serving.

### 5.2 Live From-Scratch Pretraining & Transfer Proof (`buttercup` GB10, `from_scratch_pretrain_spark_20261201.json`)

Implemented in `scripts/build_from_scratch_pretrain_corpus.py` and `scripts/train_from_scratch_herb_spark.py` over a strictly `commercial_clean` corpus (`5,999,616` packed `seq_len=512` MLM+span-corruption tokens across `HuggingFaceFW/fineweb-edu`, `HuggingFaceTB/finemath`, `qasper`, `quac`, `cuad_qa`, `ragtruth`, and `broad_qa_prose` + `20,000` train / `1,600` val `lean_start` System One `[STATE]/[Q]/[O]` examples with exact `1,905 / 1,918` `noul` balance, `0` Karpo KD rows, `0` `eval_firewall_v1` violations, and `0` `SixGramFirewall` leaks after dropping `3,410` prose + `115` decision 6-gram collisions):

| Arm / Tier (`init_backbone_sha256: 8949f643737ac409`, `0` NaNs, `0` WD Violations) | Tokens (`Steps`) | `tok/s` (`VRAM MiB`) | `val_mlm_loss` | `val_sys1_loss` | `val_sys1_acc` (`noul_bal`) | FP8 Mean SNR (`rank_gate`) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **`herb_50m_proxy` `adamw_joint`** (`AdamW`) | `3,803,798` (`280`) | `9,721.4` (`10,075.9`) | `10.8063 -> 7.6204` | `1.2675 -> 1.1622` | `31.25% -> 40.81%` (`56.25%`) | `31.59 dB` (`[]`) |
| **`herb_50m_proxy` `muon_joint`** (`MuonAdamWHybrid`) | `3,803,798` (`280`) | `9,523.7` (`9,951.7`) | `10.8063 ->` **`7.1299`** | `1.2675 ->` **`1.1513`** | `31.25% ->` **`43.19%`** (**`64.58%`**) | `31.59 dB` (`[]`) |
| **`herb_50m_proxy` `muon_mlm_transfer`** (`MLM -> Head Transfer`) | `2,293,760` (`280` + `105` xfer) | `7,903.6` (`9,719.7`) | `10.8063 -> 6.9985` | `1.2590 -> 1.1448` | `35.31% ->` **`42.31%`** (`59.03%`) | `31.59 dB` (`[]`) |
| **`herb_150m` `muon_joint`** (`151.03M` backbone, grad-ckpt) | `676,553` (`100`) | `2,991.1` (`6,005.7`) | `10.8021 -> 7.7316` | `1.2685 -> 1.1642` | `32.94% -> 40.25%` (`63.89%`) | `31.57 dB` (`[]`) |

- **Equal-Token `MuonAdamWHybrid` Speedup (`2.52×` MLM / `1.16×` System One):** From identical random weights (`8949f643737ac409`), `MuonAdamWHybrid` reaches `AdamW`'s `280`-step `val_mlm_loss` (`7.6204`) at **`1.51M` tokens / step `140`** (**`2.5159×`** token speedup) and `val_sys1_loss` (`1.1622`) at **`3.27M` tokens / step `245`** (**`1.1635×`**), gaining **`+2.38 pp`** System One accuracy (`+8.33 pp` `noul_balanced`, `+9.37 pp` `entity_other` `21.88% -> 31.25%`).
- **MLM -> `PortableHybridSetAttentionHead` Transfer & Parity:** Downstream transfer lifts held-out `val_sys1_acc` `+7.00 pp` (`35.31% -> 42.31%`, `negation 52.59% -> 63.79%`, `arc_c 52.63% -> 67.11%`) in `105` steps; `export_herb_bundle` -> `load_herb_bundle` roundtrip (`110` backbone tensors) passes at `0.002058` max abs diff (BF16) with strict `0-D` `rank_gate []` and `min_fp8_snr_db = 31.5488 dB >= 28 dB`.

---

## 6. Scaling Laws, `$0/hr` DGX Spark Proxy Ladder & Distributed Streaming

Implemented in `src/testforge/training/pretrain_scaling.py` and `src/testforge/eval/pretrain_proxy_suite.py` (Spark receipt `~/bucket/research/pretrain_proxy_spark_20261201.json` on `banana`).

### 6.1 Compute-Optimal vs Inference-Amortized Overtraining

Our 2:1 `[128, 128, null]` sliding-window/global schedule cuts attention FLOPs by **`62.5%` at `4k`** and **`66.1%` at `32k`** (`herb_380m`: `2.416 GFLOPs/tok` @ `4k`, `5.235 GFLOPs/tok` @ `32k`; `herb_500m`: `3.186` @ `4k`, `6.709` @ `32k`). Because System One encoders amortize across millions of sub-4ms production queries (`~$0.37/1M` L4), we target **inference-amortized overtraining (`100×–300× N` = `38B–150B+` tokens for `herb_380m`)** rather than Chinchilla `20× N` (`7.62B` tokens for `380M` / `3.06B` for `150M` / `10.06B` for `500M`).

### 6.2 `$0/hr` DGX Spark Proxy Ladder & Empirical Loss -> DI `0.3` Bridge

Before spending a single dollar on Vast.ai, every new architecture or mixture candidate must pass a **4-rung `$0/hr` Spark gate** (`bench_pretrain_proxy_spark.py` on `banana`, `81.81s` end-to-end):
- **Measured Spark Proxy Throughput (`banana`, BF16):** `herb_50m_proxy` **`15,826.8 tok/s`** (`2,787.6 MiB`), `herb_150m` **`8,429.97 tok/s`** (`6,558.5 MiB`), `herb_380m` (`grad_ckpt=True`) **`4,925.88 tok/s`** (`seq=512`, `7,391.1 MiB`) and **`4,806.71 tok/s`** (`seq=2048`, `8,167.3 MiB`).
- **Empirical Loss -> DI `0.3` Calibration Bridge (`n=19` real `~/bucket/` Phase 5B + `w20p` runs):** **`Spearman rho = 0.9022`**, **`Kendall tau = 0.729`**, **`Pearson r = 0.9927`**, **`MAE = 1.20`**, **`RMSE = 1.44`**.
- **4-Rung Gate & Mixture Ranking:**
  1. *Rung 1:* `MLM + span_corrupt + lean_start` loss & `0` zero-WD violations.
  2. *Rung 2:* Anti-collapse check (`rep-2k` + `fixed-1k` — catches narrow-template memorization where `val_sys1_loss -> 0.0` while `val_mlm_loss = 10.92`).
  3. *Rung 3:* Sealed `entity_other_v1` + `v11_val` + `negation_noul_v1`.
  4. *Rung 4:* `span_eval_sealed_v1` + 10-signal `router` + `0.000000` off-adapter diff + 0-D `rank_gate ()`.
  - `rank_candidate_mixtures` ranked `commercial_clean_broad_v1` (**GO**, `#1`) and `full_kd_hierarchical_v1` (**GO**, `#2`) while rejecting `vela3_cluster_e_tainted` (`eval_firewall_violation`), `flat_sqrtN_micro_diluted` (`micro_shard_dilution`), and `narrow_commercial_template` (`narrow_template_collapse`).

### 6.3 FSDP2 / DDP Topology & `Vast <-> HF Bucket -> R2` `/dev/shm` Streaming

- **Parallelism Matrix:**
  - *Stage 1 (`seq <= 4096`, `50M/150M/380M`):* **`DDP` (`no_sync()`)** — zero PCIe AllGather tax (`4.61 GiB` static for `380M` Muon+AdamW vs `6.38 GiB` AdamW), paired with offline pre-packed `4k/8k` shards (`>=16` CPU workers so packing never starves GPUs).
  - *Stage 2 (`4k -> 32k` `lean_start`) & `500M` (`>=80 GiB` GPUs):* **`FSDP2` (`fully_shard`, `reshard_after_forward=False` ZeRO-2, BF16 param / FP32 reduce)** (`1.20–1.58 GiB` static) + `LPTTokenBalancedStepBatches` (`<=6.03%` 32k bubble).
  - *`31.8 GiB` `RTX 5090` (`500M` / `380M@32k`):* **`FSDP2` ZeRO-3 (`reshard_after_forward=True`)** + full activation checkpointing.
- **Zero-NAT-Relay `/dev/shm` Streaming (`0` `testforge-hub` egress):**
  - Rolling `/dev/shm/pretrain_ring` (`2 × 16 GB` prefetch window) + pinned `~8 GB` Stage 2/3 data (`min_free_dev_shm_gib >= 96`, `<= 65%` utilization).
  - Every `30m` or `1,000` steps, Rank 0 stages consolidated safetensors + FSDP2/Muon/AdamW DCP state + LPT cursor `(epoch, skip_steps)` to `/dev/shm/ckpt_staging/step_<N>` (`<2s`), streams asynchronously via `ionice -c 3` `hf buckets sync` (`HF_XET_HIGH_PERFORMANCE=1`, `~9.6s` per `3.73 GB` `380M` ckpt), mirrors milestones via `scripts/sync_bucket_to_r2.py`, and prunes older than `keep_last_k=2` only after SHA-256 verification.

---

## 7. Costed Vast.ai Execution Tiers (`$250`, `$1,000`, `$5,000`) & Spend Gates

Generated via read-only `vastai search offers` discovery (`configs/pretrain_vast_tiers_v1.json`, `scripts/plan_pretrain_vast_tiers.py --live`). **Zero paid clusters are running (`$0.00/hr`) and ZERO `vast_fleet.py launch` calls are permitted without explicit Coordinator/Founder sign-off.**

### 7.1 Live Read-Only Vast.ai Offer Snapshot (`2026-12-01`)

| Offer ID | Cluster | `$/hr` | VRAM / GPU | Guardrails (`<=$18/hr`, `>=97%`, `>=200GB`, `>=500Mbps`) | Est. `380M` BF16 `tok/s` (`$/1B tok`) |
| ---: | :--- | ---: | ---: | :--- | ---: |
| `61711632` | **`8× RTX PRO 6000 S`** (OR) | `$12.80` | `95.6 GiB` | **PASS** (best value compliant) | `490k` (`$7.26`) |
| `54231811` | `8× RTX PRO 6000 WS` (CA) | `$16.00` | `95.6 GiB` | **PASS** (`4,030` BF16 TFLOPS) | `617k` (`$7.20`) |
| `60129298` | `8× RTX 5090` (CA) | `$6.51` | `31.8 GiB` | **PASS** (`31.8 GiB` -> ZeRO-3 for `500M`/`32k`) | `257k` (`$7.05`) |
| `45379678` | `4× H200` (FR) | `$16.84` | `140.4 GiB` | **PASS** (`NVLink`) | `721k` (`$6.49`) |
| `63464529` | `8× H200` (IS) | `$48.43` | `140.4 GiB` | `MAX_DPH=50` override required | `1.44M` (`$9.33`) |
| `58420487` | **`8× B200`** (US, `39.5 Gbps`) | **`$65.01`** | `179.1 GiB` | `MAX_DPH=70` override required (best `$/1B`) | **`3.28M` (`$5.51`)** |

### 7.2 Three Costed Execution Tiers

| Tier | Cluster & Wall-Clock | Projected Spend | Token & Model Deliverable | Mandatory Go/No-Go Gate |
| :--- | :--- | ---: | :--- | :--- |
| **`$250` PoC & Calibration** | `8× RTX PRO 6000 S` (`id=61711632`, `19.5h` @ `$12.80/hr`) | **`$249.60`** | `50M` (`2.0h`/`22.1B`) + `150M` overtrained (`11.0h`/`44.3B`, `~290×N`) + `380M` slope probe (`4.0h`/`7.0B`) + `2.5h` eval/sync | Confirm `380M` loss slope & native `lean_start` > `45+` proxy DI `0.3` before `$1k` commit |
| **`$1,000` Flagship `380M`** | `8× RTX PRO 6000 S` (`78.0h` @ `$12.80/hr`, or `15.3h` `8× B200` overnight burst) | **`$998.40`** | `380M` (`45h`/`79.4B` Stage 1 + `15h`/`16.0B` Stage 2 `32k` `lean_start` + `8h`/`10.5B` Stage 3 + `380M->150M` Phase 5C KD) + `10h` eval/buffer | Mid-Stage-1 `fixed-1k` slope check; Stage-2 `lean_start` beats `50.36` `vela3-fast` parity target; immediate `--execute` teardown at `campaign.done` |
| **`$5,000` Frontier Suite** | `8× B200` (`id=58420487`, `76.9h` @ `$65.01/hr`, `MAX_DPH=70`, or `2× 8× PRO 6000 S` `195h`) | **`$4,999.27`** | `380M` (`24h`/`265B`, `~696×N`) + `500M` GQA stretch (`32h`/`247B`, `~491×N`) + `10h`/`65B` post-train/Omni/soup/KD + `10.9h` eval/buffer | Full Official DI `0.3` (`140k` `o1+o4`), DI `0.4.1`, `vision_ood_gate`, `span_eval_sealed_v1`, `router`, Candle Rust FP8 L4 `p50 < 5ms` |

---

## 8. Execution & Verification Guardrails

1. **Zero Unauthorized Vast Spend:** Run `vast_fleet.py launch` ONLY after explicit Coordinator/Founder approval of a tier (`$250`, `$1,000`, or `$5,000`), always dry-run first, and wire hard wall-clock + `campaign.done` -> HF Bucket/R2 SHA-256 sync -> immediate `vast_fleet.py destroy --execute` (`$0.00/hr` zero idle).
2. **Pre-Launch Checklist (All Passing Today):**
   - Data & Firewall: `29/29` pytest (`@vp-data`) + `20/20` independent `UNCONDITIONAL GO` (`@vp-evals`).
   - Architecture & Optimizer: `40/41` (`1` `flash_attn` skip on `bunny`) + `INTEGRATED_E2E_OK` + `herb_optim_spark_20261201.json` (`buttercup`).
   - Live From-Scratch Pretraining Proof (`buttercup` GB10): `from_scratch_pretrain_spark_20261201.json` + `from_scratch_pretrain_corpus_firewall_receipt_20261201.json` (`2.52×` Muon vs AdamW MLM speedup, `31.55 dB` min FP8 SNR, `0` firewall/zero-WD/NaN violations, `10/10` Pod 3 `unittest` PASS).
   - Scaling & Proxy: `9/9` scaling pytest (`@vp-scaling`) + `6/6` Spark proxy pytest (`banana`, `pretrain_proxy_spark_20261201.json`) + `plan_pretrain_vast_tiers.py --check --live`.
   - Docs Drift Guard: `scripts/verify_docs_drift.py --strict` (`0` errors, `0` warnings).
