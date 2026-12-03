# Herb Training & Data-Pipeline Compression Recipe v1 (`HER-60`)

> **Status:** **Canonical Recipe v1.0** · **Machine Spec:** [`configs/recipes/herb_compression_v1.yaml`](../configs/recipes/herb_compression_v1.yaml)  
> **Owners:** `@vp-research`, `@vp-training`, `@vp-evals`, `@vp-docs`  
> **Primary Evidence:** [HERB_PROVENANCE.md](HERB_PROVENANCE.md) · [HERB_380M_SPEC.md](HERB_380M_SPEC.md) · [TYPED_DECISIONS_MASTER_V1.md](TYPED_DECISIONS_MASTER_V1.md) · [Cross-Basin Paper #4](../papers/cross_basin_born_again_kd/main.tex) · [EG2 Omni Paper #5](../papers/herb_embeddinggemma2_omni/main.tex)

---

> [!IMPORTANT]
> **What "Compression" Means in This Playbook (Strictly Training-Cycle & Data-Pipeline Compression)**
>
> Here **"compression" does NOT mean weight quantization (FP8/INT8) or weight pruning.** Instead, it codifies how TestForge compresses multi-week fresh-backbone training cycles down to hours across two compounding axes:
> 1. **Streamlining training data:** Pruning low-signal bloat, zero-KD filler, and non-English dead weight down to compact, slice-complete, English-primary high-leverage datapacks without gradient-fighting filler or `sqrt(N)` micro-shard dilution.
> 2. **Crossing models:** Cross-Basin Born-Again KD (transferring calibrated `o4` soft targets from an existing encoder basin such as ModernBERT/UltraBERT `herb-380m` + `herb-omni-v3` into a new backbone basin like EG2) paired with WiSE-FT and specialist weight-space souping across gradient-isolated passes.

---

## 1. Purpose & Backbone-Agnostic Onboarding Contract

The normative rules in [`configs/recipes/herb_compression_v1.yaml`](../configs/recipes/herb_compression_v1.yaml) let any new encoder backbone (`UltraBERT`, `ModernBERT`, `DeBERTa`, `EmbeddingGemma2`, or a future foundation backbone) inherit TestForge's Herb OG $\rightarrow$ EG2 training-compression discipline without re-learning costly negative ablations:

- **Abstracted Backbone Geometry:** Bind `${backbone.hidden_size}`, `${backbone.num_layers}`, `${backbone.intermediate_size}`, `${backbone.num_attention_heads}`, `${backbone.head_dim}`, `${backbone.vocab_size}`, and `${backbone.max_seq_len}` dynamically from model config—never hardcode layer counts (e.g., `24`).
- **Pre-Projection `R6` Hidden Tap:** Expose `${backbone.pre_projection_last_hidden_state}` (`language_model.layers[-1]` in EG2) invariant to `embedding_projection` so downstream `SpanBilinearHead` and `FlipExplainerHead` modules operate identically across backbones.
- **Canonical Keys & Offsets:** Enforce `noul = ["true", "false"]` (`true=0, false=1`), canonical key sorting on `choice`, strict **insertion-order preservation on `score`**, raw unescaped `target_text`, and dual Unicode scalar `[start, end)` + UTF-16 `[utf16_start, utf16_end)` offsets ([HERB_FLIP_EXPLAINER_API_SPEC.md](HERB_FLIP_EXPLAINER_API_SPEC.md)).
- **Data Streamlining & Firewall:** Every datapack passes `eval_harness/eval_firewall_v1.json` (`verdict == "GO"`, `0` violations, `0` 6-gram collisions) with `#343` protected replay floors (`tool_calling >= 0.04`, `high_k_intent >= 0.05`, `calibration_hallucination >= 0.03`, `state_machine_16k >= 0.06`), English-primary pruning of low-signal filler, and proportional sampling over two-tier mixtures rather than naive `sqrt(N)` shard equalization.

---

## 2. Six-Stage Backbone-Agnostic Recipe (`herb_compression_v1`)

| Stage | Name | Core Mechanism | Hard Guardrails Enforced |
| :--- | :--- | :--- | :--- |
| **Stage 1 (`Pass A`)** | English-Primary Cross-Basin Born-Again KD + VQA/Audio | Distill calibrated `o4` soft targets (`target_semantics="teacher_estimate"`) + `CE + 0.5*Brier + JS invariance` + multimodal VQA/Audio under `wsd_1sqrt` (`3%` / `77%` / `20%`) and `llrd` $\in [0.98, 1.00]$ | Isolate `global_infonce` away from `box`; exclude `SpatialBoxHeadV3`; zero WD on scales/norms/biases/gates/`ScalarMix`/`PoolQueries`; unclamped `log_softmax`; preserve `score` insertion order |
| **Stage 2 (`Pass B`)** | Gradient-Isolated Box Grounding + `16K–32K` Context + Light Replay | Train `SpatialBoxHeadV3` via `compute_box_distill_and_margin_loss` (BCE mask KD + smooth-L1 box KD + `0.5*conf_kd` + `0.50*margin` at `pos=1.0`, `neg=-1.5`) + `16K–32K` long-context + light protected replay | Reject joint `global_infonce` on `box` (`pcgrad=true` if contrastive branch exists); `HERB_PREFIX_KV=false`; disallow unconditioned `query_sandwich`; forbid uncontrolled row replacement |
| **Stage 3** | WiSE-FT / Multi-Specialist Model Souping | Combine specialists (`wise_ft` $\alpha \in [0.50, 0.95]$, Top-$K$ soup, EDM2 dual EMA $\gamma_1=16.97, \gamma_2=6.94$) strictly on locked `cert_suite_v2` | Keep photographic `real_box_cert_v2` curves separate from procedural `multi_image_box_cert_v2`; never tune on `cert_suite_v2_confirm` |
| **Stage 4** | Monotone 6-Parameter Post-Hoc Thermometer Calibration | Fit FP64 L-BFGS-B `LogCardinalityTemperatureCalibrator` (`log T = a[t] + b[t]*log(max(2,K)/2)`, `brier_weight=0.25`, `l2_reg=1e-4`) on merged/EMA weights over a broad OOD-inclusive split (`min_slope_samples >= 50`) | `enforce_non_sharpening_score: true` (`cal_a[1] >= 0.0`), `audio_cal_a >= 0.0` (`#38`), `omni_cal_a >= 0.0` (`#151`), `inherit_vision_noul`/`score` fallback, `max_ood_nll_delta <= 0.0`, Clopper-Pearson absent floor $\ge 299$ negs ($\le 1\%$ @ 95%) |
| **Stage 5** | English-Primary Gated Evaluation & Confirm Firewall | Gate candidates on `DI 0.3` overall **plus mandatory `english` vs `non_english` breakout**, `eval_firewall_v1` `GO` (`0` violations), and `score` insertion-order audit | One-shot untouched `cert_suite_v2_confirm` (`max_evaluations_per_candidate: 1`, `FULL_GO_ZERO_OVERLAP`) |
| **Stage 6** | `HER-30` Frozen-Activation Downstream Reuse | Cache frozen pre-projection layer activations once via `extract_suffix_layer_cache` + `torch.autocast("cuda", bfloat16)` to train `SpanBilinearHead`, Level 2 `FlipExplainerHead`, and `TaskLoRA` adapters | `67.42×` steady-state epoch speedup (`15.74×` cold 20-ep, break-even `0.99` epochs, `5×` lower VRAM); `HERB_LORA_PREMERGE=true` with `0.0` off-adapter diff |

---

## 3. Verified Empirical Foundations (Herb OG & EG2 Receipts)

Every stage constraint above rests on directly measured TestForge artifacts rather than intuition:

- **Cross-Basin KD, WiSE-FT & Data Compression (`Herb-150M` $\rightarrow$ `Herb-380M`):**
  - **Herb-150M `v1.1.4` (`6bff1d3c`):** `43.03` DI `0.3` `o1` (`43.33` `o2`, `99.06%` sealed neg) ([HERB_PROVENANCE.md](HERB_PROVENANCE.md)).
  - **WiSE-FT Pareto Recovery (`wise_a50`):** Blending `50% v1.1.4 + 50% joint_f4_s1100/raw` lifted `di_fixed1k` to **`43.21`**, restored official 140k DI `0.3` from `42.38` to **`42.75`** (`+0.37`), and held **`100.0%`** decisive entity binding and **`77.42%` `H2`**. Live Cluster D cross-basin KD (`ba_wisea50_f0_s1000`) hit **`42.50 o1 / 42.81 o4`**, while Cluster E reached **`42.80 o1 / 43.06 o4`**.
  - **Scaling Law (`Cluster G -> H -> J -> L`):** Fixing 58-shard $\sqrt{N}$ micro-shard dilution (`36.19` $\rightarrow$ `45.45` Cluster H `o1`), avoiding narrow zero-KD collapse (`11.33–12.23` $\rightarrow$ `+24.6` pts to `35.93` on broad CC/MIT/Apache QA), setting `llrd` $\in [0.98, 1.00]$ (vs `0.88=40.06`, `0.90=42.02`, `0.92=42.85`), and fixing step-0 `noul`/`score` KD propelled **`Herb-380M v3` (`soup_h380_v3_top3_wise95`)** to **`47.92` `o1` / `48.64` `o4`** across 140,620 official DI `0.3` rows ([HERB_380M_LAUNCH_GUIDE.md](HERB_380M_LAUNCH_GUIDE.md), [Paper #4](../papers/cross_basin_born_again_kd/main.tex)).
- **EG2 Stage `2.0a–2.0c`, Calibration & `HER-30` Receipts:**
  - **Disjoint Platt / Thermometer Calibration:** Stage `2.0a` cut `SEALED150` box `ECE` **$0.46166 \rightarrow 0.03901$** (Brier $0.28588 \rightarrow 0.05558$). Production OOD calibration in `stage_mm_v211_calibrated_pack.py` (`#38` / `#151`) cut `ADB-v0` (`n=1,989`) `ECE` **$0.3220 \rightarrow 0.1604$** (`herb-omni v2.1.1`) and unseen `MMStar` `ECE` **$0.0930 \rightarrow 0.0505$** (`herb-240m-vl v2.1.1`).
  - **`HER-30` Frozen-Activation Reuse (`scripts/bench_frozen_activation_reuse.py`):** Pre-extracting suffix layer caches under `torch.autocast("cuda", dtype=torch.bfloat16)` eliminates the `0.028` BF16 autocast mismatch (`0.0` parity diff, `2e-7` grad diff), delivering **`67.42×`** steady-state epoch speedup (`36.51s -> 0.54s`), **`15.74×`** cold 20-epoch speedup (`730.1s -> 46.4s`, `10.8s` warm), `break_even = 0.99` epochs, and **`5×`** lower VRAM (`7,856 -> 1,570 MB`) ([knowledge/04-optimization-averaging-and-systems.md](../knowledge/04-optimization-averaging-and-systems.md)).

---

## 4. Explicit Anti-Patterns (Never Repeat)

| Anti-Pattern | Verified Negative Effect | Enforced Guard in `herb_compression_v1.yaml` |
| :--- | :--- | :--- |
| **Joint `global_infonce` + `box` in one loss** | Negative gradient interference in `vision_tower_167m` (`global_infonce` vs `vision_qa = -0.1728` [`75.0%` neg], vs `box = -0.0534` [`87.5%` neg]) and `full_backbone` (`-0.0423` on `8/8` batches), plus microstep weight dilution (`16.67% -> 12.99%`), dropping `SEALED150` AUROC **`-12.36 pp`** (`0.92639 -> 0.80278`) | `isolate_global_infonce_from_box: true` (`Pass A`) & `disallow_joint_global_infonce_on_box: true` (`Pass B`; `box` vs `vision_qa` is `+0.0026`/`+0.0054`) |
| **Small-sample / `cal_a < 0` ($T < 1$) sharpening & narrow fits** | Narrow single-dataset calibration (e.g., POPE-only `vision_cal_a[2]` or `ADB-v0`/`score` `cal_a < 0` over-sharpening) degrades OOD calibration/NLL on unseen distributions (`MME`, `ADB-v0`) | `enforce_non_sharpening_score: true` (`cal_a[1] >= 0.0`), `audio_cal_a_min: 0.0`, `omni_cal_a_min: 0.0`, `min_slope_samples >= 50`, `max_ood_nll_delta <= 0.0`, broad OOD split |
| **Unconditioned `[Q]+[state]+[Q]` query sandwich** | Without dedicated sandwich pretraining, degrades frozen long-context (`2K–32K`) accuracy by **`-7.09` to `-21.67 pp`** on `full_unified` and **`-28.33` to `-40.42 pp`** on `full_unified_32k` (`all_layer_scalar_mix` `79.17% -> 38.75%`) | `disallow_unconditioned_query_sandwich: true` |
| **Alphabetical `score` key sorting** | Silently scrambles ordinal rubrics (`["low","moderate","high","critical"]` $\rightarrow$ `["critical","high","low","moderate"]`), corrupting ordinal `gold_idx` and `RPS` targets (`her20_wire_trace.json`, `rps_ordinal_distance_delta = 0.45868`) | `preserve_score_insertion_order: true`, `forbid_alphabetical_score_sort: true` |
| **Uncontrolled equal-row data replacement (`HER-20 Step B`)** | Swapping equal rows of failure-family views collapsed disjoint `evidence_grounding` by **`-27.5 pp`** base accuracy and **`-42.5 pp`** `cf_both`, and `ordinal_scoring` by **`-24.0 pp`** `cf_both`, triggering **`STOP_NO_GO`** | `disallow_uncontrolled_equal_row_replacement: true`, `light_replay_only: true` |
| **`58`-shard $\sqrt{N}$ micro-shard dilution / `llrd < 0.98`** | $\sqrt{N}$ equalization dropped Cluster G `Herb-380M` to `36.19` vs single broad Karpo KD `41.21`; `llrd=0.88` starved bottom layers (`0.053` scale at layer 0 $\rightarrow$ `40.06` vs `45.45` at `llrd=1.00`) | `sampling_mode: "proportional_two_tier"`, `forbid_sqrt_n_microshard_dilution: true`, `llrd_min: 0.98` |

---

## 5. FinOps, Storage & Release Hygiene Policy

`configs/recipes/herb_compression_v1.yaml` bundles mandatory infrastructure rails matching [`scripts/vast_fleet.py`](../scripts/vast_fleet.py), [`scripts/vast_run_and_reap.sh`](../scripts/vast_run_and_reap.sh), and [`scripts/stage_mm_v211_calibrated_pack.py`](../scripts/stage_mm_v211_calibrated_pack.py):

1. **Dry-Run First & `EXIT` Trap Reap:** All Vast provisioning runs dry-run first and wrap `--execute` jobs in `trap cleanup EXIT INT TERM`, verifying `0` surviving billed instances post-run.
2. **Dual-Watchdog Policy:** Combine a **node-local watchdog** (`stall_timeout_sec`, `max_wallclock_sec`, `keep_on_fail_default: false`) inside remote workers with a **hub-side reaper** enforcing `GuardrailConfig` caps (`max_dph_usd: 18.0`, `max_clusters: 4`, `max_fleet_dph_usd: 45.0`, `verified_only: true`, `min_reliability: 0.97`).
3. **Storage Discipline:** Stage fast-cache datasets and checkpoints directly in Vast `/dev/shm` and sync `Vast <-> HF Bucket` directly (zero `testforge-hub` NAT relay; never keep `.git/`, `.venv/`, or live SQLite WAL DBs inside `~/bucket`).
4. **Digest-Bound Artifacts:** Emit `SHA256SUMS` for every staged release bundle via `write_sha256sums()`.

---

## 6. Fresh-Backbone Onboarding Checklist

To apply `herb_compression_v1` cleanly to a brand-new backbone (zero prior Herb checkpoints required):

1. **Bind Geometry & Tap:** Populate `backbone_contract.geometry_placeholders` and expose dynamic `num_layers`, `R6` pre-projection hidden state `${backbone.pre_projection_last_hidden_state}`, and raw unescaped offset extraction.
2. **Verify Data Firewall:** Filter candidate mixtures against `eval_harness/eval_firewall_v1.json` (`0` violations, `0` 6-gram overlaps), enforce `#343` replay floors, prune non-English bloat/dead weight, and keep `score` insertion order intact.
3. **Run Gradient-Isolated Passes:** Execute **Stage 1 (`Pass A`)** Cross-Basin Born-Again KD (`o4` soft targets + VQA + Audio) and **Stage 2 (`Pass B`)** (`SpatialBoxHeadV3` + `16K–32K` + light replay) under `vast_run_and_reap.sh` with dual watchdogs.
4. **Soup & Calibrate:** Select WiSE-FT / Top-$K$ EMA soup candidates exclusively on `cert_suite_v2` (**Stage 3**, photo vs procedural curves separated), then fit FP64 6-parameter `LogCardinalityTemperatureCalibrator` (**Stage 4**) enforcing `cal_a[1] >= 0.0` and `max_ood_nll_delta <= 0.0`.
5. **Gate & Reuse:** Run **Stage 5** (`DI 0.3` overall + `english`/`non_english` breakout + one-shot `cert_suite_v2_confirm`), then run **Stage 6** (`HER-30` BF16-autocast frozen-activation caching) to attach `SpanBilinearHead`, Level 2 `FlipExplainerHead` ([HERB_FLIP_EXPLAINER_API_SPEC.md](HERB_FLIP_EXPLAINER_API_SPEC.md)), and pre-merged `TaskLoRA` adapters (`HERB_LORA_PREMERGE=true`), stamping final artifacts with `SHA256SUMS`.
