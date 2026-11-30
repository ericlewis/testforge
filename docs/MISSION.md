# TestForge: Mission, Architecture, Empirical Proof & Current State

> **“Herb-150M: Good judgment on a small budget.”** — named for Herbert A. Simon and bounded rationality ([README.md](../README.md#L8)).

---

## 1. Executive Thesis — What TestForge Is & Why It Exists

**TestForge** is an end-to-end research forge and miniature operational model company built around a single architectural conviction: **production enterprise decisions should not rely on slow, uncalibrated LLM chain-of-thought at runtime, nor on mode-collapsing policy-gradient RL.**

Instead, TestForge operationalizes the **System-2 → System-1** paradigm for bounded judgment:

1. **Offline Epistemic Marginalization:** Expensive reasoning, multi-teacher ensembles, synthetic counterfactuals, and human audits happen *offline* to distill calibrated beliefs into compact (~150M parameter), bidirectional **typed decision encoders** (**Herb-150M**, originally **Tern**).
2. **Typed Decision Primitives at 3 Milliseconds:** At runtime, the model accepts a structured state and caller-defined questions across three typed primitives — `choice` (unordered semantic options), `noul` (boolean verification), and `score` (ordered rubric) — and outputs **calibrated, permutation-invariant posterior probabilities** $\hat{p}(y \mid S, q, \mathcal{C}_q)$ in **2.3–3.1 ms** (matching the TypeSafe Jev `/v1/systemone` contract).
3. **Strict Boundary Between Belief and Action:** The model *never* executes actions, evaluates its own metrics, or decides when it is ready to ship. Pure deterministic application code (`policy.py`) handles literal shortcuts, visibility/truncation guardrails, and **Bayes-optimal expected-cost action selection**:

$$a^\star = \arg\min_a \sum_y \hat{p}(y \mid S, q, \mathcal{C}_q)\, C(a, y)$$

### Dual Identity

TestForge deliberately fuses two tightly coupled products inside one repository ([README.md](../README.md#L1-L13), [ARCHITECTURE.md](ARCHITECTURE.md#L3-L9)):

| Pillar | Role | Primary Code & Artifacts |
| :--- | :--- | :--- |
| **Universal HF Decision Forge** | Converts 19+ Hugging Face encoder, reranker, embedder, and causal decoder architectures into calibrated typed decision models via `BackboneSpec`, distillation, weight-space merging, and calibration. | [modeling/](../src/testforge/modeling), [training/](../src/testforge/training), [distill/](../src/testforge/distill), [calibration/](../src/testforge/calibration), [paper/](../paper) |
| **TypeSafe-in-a-Box (`Box` / `Autopilot`)** | A single-operator local model company that turns a user-flagged mistake into 7 cheap non-training probes, a 5-artifact sealed counterfactual family, matched-control training, blind prediction-first evaluation, and an atomic CAS release swap or rollback. | [box/](../src/testforge/box), [workflows/](../workflows), [box_data/](../box_data), [deploy/](../deploy) |

### Strict Epistemic Discipline: Three Separated Claims

A defining feature of the project's mission is refusing to conflate benchmark progress, simulated operational plumbing, and real customer proof ([README.md](../README.md#L3-L12)):

| Claim | Definition & Bar | Committed `HEAD` (`fef99e1`) | Uncommitted Working Tree (Nov 29) |
| :--- | :--- | :--- | :--- |
| **1. Model Research (`Herb-150M` Step One)** | Frozen general-purpose 150M checkpoint beats **Amber 150M (`42.75/100`)** on all `140,178` public **Decision Index 0.3** requests (proving unfamiliar post-freeze schema generalization before workflow specialization). | **OPEN** — `42.12` (`orders=1`) / `42.34` (`orders=4`); trails Amber by `-0.41`. *(Separate 380M checkpoint scored `44.83`, excluded from 150M gate.)* | **PASSED** — `Herb-150M v1.1.1` (`Quad-DSBM`) scores **`43.01` (`o1`) / `43.14` (`o4`)**, beating Amber by `+0.26` / `+0.39` ([step_one_status.json](../box_data/step_one_status.json)) with all 5 SHA-256 digests recorded and [README.md](../README.md#L4-L11) aligned. |
| **2. Offline Simulated Company Rehearsal (`Box`)** | End-to-end case capture, intervention probes, sealed receipts, lineage, and atomic CAS swap/rollback across `repair_triage` and `invoice_matching`. | **PASSED (simulation only)** — local rule-based `EntityBindingDemoEngine` (`is_simulation=True`), underpowered for production risk bounds. | **PASSED (simulation only)** — `box_data/` releases and rehearsal experiments hardened in place with `is_simulation=true` / `simulated_rehearsal=true` and re-hashed CAS pointer. |
| **3. External Customer Workflow Pilot (Turns 1–2)** | Real trained checkpoint beating Cheaper Rival #1 (literal code) and Cheaper Rival #2 (equal-budget ordinary training) on fresh external cases and passing the 149-family Clopper–Pearson Use gate. | **PENDING** | **PENDING** |

---

## 2. System Architecture & Distinctive Technical Mechanisms

```mermaid
flowchart LR
    subgraph OFFLINE["Offline Forge & Discovery Loop"]
        T["System-2 Teachers & Generators\n(Herb-380M, Karpo-31B, Qwen3, Jev, SchemaLab)"]
        FW["Governance & Hygiene\n(6-Gram Firewall, Zero-Mass Quarantine, SplitLock)"]
        TR["Training & Basin Merging\n(Unclamped CE/KL, Hard-Only W-Clip,\nEDM2 EMA, Steep-LLRD, DSBM, FP64 Soup)"]
        CAL["FP64 Calibration\n(6-Param Log-Cardinality Temp)"]
        T --> FW --> TR --> CAL
    end

    subgraph RUNTIME["Production Serving & Deterministic Policy"]
        SRV["Serving Stack\n(Rust FA2 herb_serve_rs / HF Endpoint /\nFP8-INT8 / ONNX / CF Edge Cache)"]
        POL["Pure Deterministic policy.py\n(Truncation Guard -> Literal Shortcut ->\nBayes Min Expected Cost -> Escalation)"]
        SRV --> POL
    end

    subgraph BOX["TypeSafe-in-a-Box 6-Stage Autopilot"]
        CAP["1. Capture\n(Shadow Mode & Escalations)"]
        DIA["2. Diagnose\n(7-Probe Intervention Bench)"]
        SEAL["3. Case Seal\n(5-Artifact CaseFamily)"]
        RIV["4. Research vs Rival\n(Equal-Budget Control)"]
        EVAL["5. Blind Sealed Eval\n(Behavior + Use Receipts)"]
        PROM["6. Atomic CAS Promote\n(flock + fsync + Rollback)"]
        CAP --> DIA --> SEAL --> RIV --> EVAL --> PROM
    end

    CAL --> SRV
    POL --> CAP
    DIA -- "Non-capability fix\n(code / renderer / threshold)" --> POL
    RIV -. "Triggers targeted\nmicro-wave" .-> TR
    PROM --> SRV
```

### The Typed Decision Contract & Operating Invariants
- **Four Canonical Identities** ([identities.py](../src/testforge/box/identities.py)): Every record carries `source_family_id` (split-locking unit), `visible_state_id`, `question_schema_id` (with mandatory `target_semantics` ∈ `{audited_fact, reviewer_consensus, empirical_outcome, teacher_estimate}`), and `decision_id`.
- **Zero-Mass & Partial-Score Quarantine** ([types.py](../src/testforge/core/types.py)): Missing, non-finite, incomplete, or all-zero score vectors are *never* silently normalized to uniform; `allow_uniform_fallback=False` quarantines them from training and routes runtime uncertainty to `propose_review_unsupported`.
- **Sev Visibility & Truncation Accounting** ([rendering.py](../src/testforge/core/rendering.py), [identities.py](../src/testforge/box/identities.py)): Token budgets reserve questions and options first so **options are never truncated**, retaining 65% head + 35% tail of long states and flagging visibility loss directly to `policy.py`.

### Herb-150M & Core ML Mechanisms
- **Model Architecture** ([decision_model.py](../src/testforge/modeling/decision_model.py), [heads.py](../src/testforge/modeling/heads.py), [02_architecture.tex](../paper/sections/02_architecture.tex)):
  - Backbone: bare `dmis-lab/UltraBERT-150M` (24L × 768H bidirectional Transformer, alternating global + ±128 sliding-window RoPE, 16k train / 32k infer context; FP32 master weights under BF16 autocast).
  - Readout: a 1.8M-parameter (`7.1 MiB`) strictly **FP32** `HybridSetAttentionHead`:
    1. Typed stride-2 `LayerScalarMix` (per-layer RMSNorm, zero weight decay on scales/gates).
    2. `AttentiveSpanPool` ($W = 384$) with role-specific question and option queries.
    3. **Score-gated ordinal rank MLP** on $(\frac{k-1}{K-1}, \frac{1}{K})$ active *only* when `type_id == TYPE_SCORE` — giving simultaneous ordinal awareness on `score` and exact permutation equivariance on `choice`/`noul`.
    4. 1-layer 6-head zero-position-bias Set Attention Block (`SAB`).
    5. Cardinality-scaled cosine + RMSNorm-gated linear readout:
       $$z_k = \exp\bigl(\operatorname{clip}(s_\tau + c_\tau \log(K/2),\, 0,\, \ln 100)\bigr)\cos(q, \tilde{u}_k) + \beta_\tau w_{\text{lin}}^\top \operatorname{RMSNorm}(\tilde{u}_k)$$
- **Prefix-Tree Shared Logical RoPE** ([sequence.py](../src/testforge/modeling/sequence.py)): Places all sibling options at identical logical RoPE offsets and masks local sliding-window layers on *logical* RoPE distance so option #150 sits directly beside the question inside ±128 local windows, isolating siblings (`allow_state_to_single_q=False`) for exact 0% order-flip invariance and chunk-slicing parity. *(In production, flat attention + FA2 is often chosen for speed, compensated by `--orders 4` averaging; Proposition 1 in the paper proves `flat_shared_rope` recovers 1-pass equivariance.)*
- **Proper Scoring & Hard-Only W-Clip** ([losses.py](../src/testforge/training/losses.py), [03-objectives-distillation-and-rlcd.md](../knowledge/03-objectives-distillation-and-rlcd.md)): Default supervised loss is **plain unclamped soft CE** (`label_smoothing=0`). Canonical W-Clip ($\eta=0.50, m=0.70$) fires *only* on verified hard targets ($H(y) \le 10^{-4}$) when a teacher's argmax disagrees with gold, transferring bounded mass while preserving relative neighbor odds and never distorting genuine soft targets.
- **Optimization & Weight-Space Geometry** ([train_from_scratch.py](../src/testforge/training/train_from_scratch.py), [ema_merge.py](../src/testforge/training/ema_merge.py), [encoder_soup.py](../src/testforge/training/encoder_soup.py), [task_vector_merge.py](../src/testforge/training/task_vector_merge.py)):
  - Strict `0.0` weight decay on scales, slopes, norms, biases, and gates (audited at startup to prevent `logit_scale` erosion).
  - Dual EDM2 Power-Function EMA (paused during 200-step frozen head warmup, reset on unfreeze).
  - **Early-Peak Micro-Waves + Steep LLRD ($0.60\text{–}0.72$):** Above DI 42, 600–1,200-step micro-waves peaking at steps 300–600 beat full 1-epoch training by `+0.45` DI while preventing catastrophic drift on sensitive benchmarks.
  - **Depth-Stratified Basin Merging (DSBM) & FP64 Encoder-Only Souping:** Anchoring brittle lower layers `0..s-1` to a calibrated Gen-2 backbone while merging upper layers `s..23` + head eliminates destructive encoder-basin interference across divergent specialists; encoder-only FP64 soups keep cosine/SAB head parameters intact from one anchor.
- **Calibration & Formal Risk Bounds** ([calibrator.py](../src/testforge/calibration/calibrator.py), [metrics.py](../src/testforge/calibration/metrics.py)):
  - 6-parameter FP64 `LogCardinalityTemperatureCalibrator`, $\log T(\tau, K) = a_\tau + b_\tau \log(K/2)$, fitted post-EMA via L-BFGS-B (strictly argmax-preserving).
  - Exact 1-sided 95% Clopper–Pearson binomial UCB gating production risk (requiring $\ge 149$ independent auto-verifications with 0 errors to bound error rate $< 2\%$).
  - Standalone `O(K)` contiguous RPS conformal intervals and Learn-Then-Test FWER control.
- **Closed-Loop Discovery (`SchemaLab` & `autoresearch_data.py`)** ([schemalab/](../src/testforge/schemalab), [autoresearch_data.py](../src/testforge/flywheel/autoresearch_data.py)): Combines 6-gram contamination firewalls, water-filling capped sampling ($\alpha = 0.40$), Rao-Blackwellized teacher marginalization, and zero-roundtrip Jev quality-gating (bundling `self_contained`, `nontrivial`, and `contrast` meta-questions into the same labeling call) with an 8-GPU in-process tournament harness ([run_autoresearch_8gpu.py](../scripts/run_autoresearch_8gpu.py)).

---

## 3. Empirical Results, Scientific Proof & Post-Paper Frontier

The scientific results are compiled in the 19-page manuscript *Good Judgment on a Small Budget: Bounded-Rationality Typed Decision Encoders at 3 Milliseconds* ([main.tex](../paper/main.tex), [build_assets.py](../paper/build_assets.py)) and verified against raw `scores.json` receipts across `runs/`.

### Decision Index 0.3 Progression (`140,178` Scored Requests, 43 Datasets)

| Checkpoint / Milestone | DI 0.3 (`o1`) | DI 0.3 (`o4`) | Knowledge | Language | Retrieval | Tools | Arts | Batched Latency (med / p95) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Historical Tern 50:50 Baseline | 10.73 | — | — | — | — | — | — | — |
| Wave 4 (`W4`) | 25.82 | — | — | — | — | — | — | — |
| Wave 14 (`W14` Soup) | 38.62 | — | — | — | — | — | — | 27.9 ms |
| `FullSoup` (`z30c` / `HEAD` README) | 42.12 | 42.34 *(z23a)* | — | — | — | — | — | — |
| **Amber 150M (Predeclared SOTA Target)** | **42.75** | — | 13.75 | 43.47 | 64.96 | 61.29 | **37.53** | — |
| `W51b` (Multi-Scale TR-KD) | 42.87 | 43.07 | — | — | — | — | — | — |
| `Tri-DSBM` ($s=14$) | 43.00 | 43.12 | — | — | — | **62.37** | — | **2.3 / 21.8 ms** (`o1`) |
| **`Quad-DSBM` (`Herb-150M v1.1.1`)** | **43.01** | **43.14** | **14.61** | **45.50** | **65.79** | 62.15 | 30.71 | 3.1 / 28.2 ms (`o1`) · 4.5 / 74.6 ms (`o4`) |
| *Separate 380M Milestone (`Herb-380M`)* | *44.83* | — | *18.58* | *53.58* | *62.53* | *56.27* | *33.69* | *28.2 / 50.4 ms* |

*(Area breakdown for `Quad-DSBM` reflects `o4` from [step_one_status.json](../box_data/step_one_status.json); `o1` hits `45.58` Language and `31.15` Arts. Note `W41c-Frozen o4` peaks at `14.85` Knowledge and `W53a o4` at `62.39` Tools among 150M checkpoints.)*

### Four Headline Scientific Findings
1. **Capacity vs. Distillation Crossover (150M vs. 380M):** Despite being 2.5× smaller, distilled `Herb-150M` (`Quad-DSBM o4`) **beats `Herb-380M` on Retrieval (`+3.26`), Tools (`+5.88`), and High-Cardinality catalogs ($K \ge 10$, `+3.61` across 8/11 wins** — e.g., Home `+15.91`, ACOS `+12.38`, CLINC150 `+6.86`, API-Bank `+5.63`), while remaining capacity-bound on binary world knowledge (`-7.48`, winning 2/9).
2. **Depth-Stratified Basin Merging & Donor Regularization:** Merging upper layers `s..23` while anchoring lower layers `0..s-1` traces a clean inverted-U peaking at $s=14$ (`43.00` vs `42.80` uniform soup, `+0.20` DI; Home `12.50 -> 17.05`). Blending just `8%` of an orthogonal `UltraBERT-Embed` donor (`37.66` DI) into `W36` (`42.33`) lifts score to `42.54` (`+0.21`, $r = 0.427$) via both direct retrieval transfer (`RAGTruth +4.13`) and flat-basin regularization (`MuSR +2.12`, `GPQA +2.04`).
3. **Efficiency & Quantization Pareto:** In `v1.1`, sliding-window SDPA cuts single-card 32k-token inference from `940.23 ms / 11,132 MiB` down to **`203.65 ms / 1,550 MiB`** (**4.62× faster, 7.18× less VRAM**). Per-output-channel `FP8` and `INT8` (`w8a16`, `187.73 MiB` total weights, FP32 head preserved) retain **`42.97` and `42.96` (`o4`)** at `2.6 ms` median ([BENCH_SUBMISSION.md](../paper/BENCH_SUBMISSION.md)).
4. **Validated Negative Results & Hard Limits:**
   - **RLCD & Recurrent Backbones:** Gaussian-logit REINFORCE is strictly dominated ($10^3\text{–}10^4\times$ higher MSE, rejected in `EXP-003`); 50,160-step Spark RLCD (`v14_rlcd_soup50`) regressed `-0.24` DI (`38.62 -> 38.38`); `KLM-1.6 99M` scored `18.91` at `133.4 ms` median (`969.2 ms` p95).
   - **Single-Pass Reasoning Limits:** Non-CoT encoders remain sub-chance on multi-step code execution (`CRUXEval` `34.56%` vs `36.97%` chance) and multi-hop math (`HLE` `15.57%` vs `16.41%`, `GSM8K` `17.89%` vs `25.0%`), and trail Amber on subjective Arts (`30.71` vs `37.53`).

### Post-Paper Frontier (Nov 28–29, 2026)
Experiments run after the paper's Nov 26–27 freeze reveal two major next-generation directions:
- **Cross-Encoder Reranker Backbones Break Out:** In the 38-run multi-backbone ablation (`runs/spark_nandi_minilm_ablation_20261129`, 64k Stage-1 Karpo KD on `fixed-1k` DI 0.3), Waves 4–4b show **`ultrabert-150m-reranker @ 3e-5` leaping to `26.93 o1 / 27.19 o4`** — a massive **`+4.99` DI (`o1`) jump over base `UltraBERT-150M` (`21.94`)**, overturning the early Nov 19 single-run bare-DMIS default. A `70% UltraBERT-Embed + 30% UltraBERT-Reranker` soup hits `25.47 o1 / 26.27 o4` with best ValAcc (`67.54%`) and When2Call (`80.24%`).
- **Closed-Loop Autoresearch Data Discovery:** Early runs of [autoresearch_data.py](../src/testforge/flywheel/autoresearch_data.py) (`pilot_v2`) improved sealed `soft_nll` by `+0.0193` (`0.4444 -> 0.4252`, ECE `0.0670 -> 0.0489`), while the first 8-GPU tournament wave (`autoresearch_8gpu`) gained `+0.0122` on the check split but slightly regressed on sealed test (`-0.0062` NLL, `-0.08` DI), underscoring why the blind sealed gate exists.

---

## 4. Productization, Enterprise Workflows & Production Serving Stack

### The 6-Stage `CompanyAutopilot` Control Plane
Hosted in [box/](../src/testforge/box) and backed by Git-tracked JSON (`box_data/`) + a rebuildable SQLite lineage index (`box_data/.index.sqlite`), the Box encodes a strict **host-owned MLOps doctrine**:

1. **`1_capture`:** `ShadowModeRunner` compares incumbent vs. candidate and samples three mandatory strata (100% disagreements, 25% random agreements, 35% confident autos); `EscalatingDecisionEngine` escalates uncertain calls (`p_max < 0.70` or `margin < 0.25`) to native teachers while logging KL.
2. **`2_diagnose`:** Before spending a single GPU-minute, `InterventionBench` ([interventions.py](../src/testforge/box/interventions.py)) runs **7 cheap probes** (`menu_rotation`, `one_fact_edit`, `evidence_removal`, `wording_swap`, `entity_grouping`, `cross_request_independence`, `geometric_rotation_pooling`) plus truncation and literal-code checks. Only a confirmed `capability_gap` opens training.
3. **`3_case_seal`:** Generates a 5-artifact `CaseFamily` (`minimal_repro`, `decisive_edit`, `irrelevant_edit`, `ambiguous_case`, `independent_transfer` with `permanent_regression=True`) admitted through `SealAdmissionValidator` (enforcing split-locks, zero-mass quarantine, and privacy/revocation scopes).
4. **`4_research_rival`:** Logs the hypothesis in `autopilot/ledger.jsonl` and must falsify **Cheaper Rival #2** (an equal-budget ordinary training control).
5. **`5_sealed_eval`:** Prediction-first blind evaluation ([sealed_eval.py](../src/testforge/box/sealed_eval.py)) freezes predictions before unmasking keys, emitting separate **Behavior Receipts** (decisive-pair both-sides-correct $\ge +5\text{ pp}$, paired family bootstrap 95% LCB $> 0$) and **Use Receipts** (3 menu denominators, 149-family Clopper–Pearson UCB, deterministic literal share, p95 latency).
6. **`6_cas_promote`:** Acquires `RLock` + POSIX `fcntl.flock`, verifies expected current release ID (CAS), stages the bundle, and atomically swaps [active_release.json](../box_data/active_release.json) via temp + `fsync` + `os.replace`, with instant atomic rollback.

### Reference Enterprise Workflows
- **`repair_triage` (`v1.1.0`)** ([workflows/repair_triage/](../workflows/repair_triage)): Proposed support routing (never ships hardware/refunds). Enforces truncation guard → warranty check → **Cheaper Rival #1** regex literal-serial shortcut (counted separately) → 4 typed model judgments (`requested_remedy`, `tested_device_ref`, `customer_unit_verified`, `operational_impact`) → Bayes min-expected-cost selection (`propose_verification_present: [45, 1]`, `propose_review_await_original: [4, 8]`, `propose_review_unresolved: [5, 5]`).
- **`invoice_matching` (`v1.0.0`)** ([workflows/invoice_matching/](../workflows/invoice_matching)): Zero-shot AP transfer workflow. Combines deterministic multi-hop FK/evidence joining ([fact_join.py](../src/testforge/fact_join.py), auto-escalating `MISSING_EVIDENCE` / `CONFLICTING_TIMESTAMPS`), a deterministic `\$50,000` auto-approve ceiling, 3 typed model judgments, and Bayes cost routing (`approve_payout: [60, 1]`).

### Production Serving, Edge Caching & Fleet Infrastructure
- **Zero-Python Rust FA2 Server** ([deploy/herb_serve_rs/](../deploy/herb_serve_rs)): Native `axum` + `tokio` + `candle` binary implementing `UltrabertBackbone`, span-window-sliced `HybridSetAttentionHead` (10–50× readout FLOP cut), 6-param calibration, length-sorted `DynamicBatcher`, constant-time Bearer auth, and strict TypeSafe OpenAPI 3.1.0 `/v1/systemone` parity (`< 1e-4` vs PyTorch). `trim_fa2.py` trims `candle-flash-attn` from 53 `.cu` files to 3 non-causal `hdim=128` kernels (shrinking build time from ~30 min to ~2–3 min and binary from ~350 MB to ~30 MB).
- **HF Dedicated Inference & Quantized Distribution** ([deploy/hf_endpoint/](../deploy/hf_endpoint), [onnx_runner.py](../src/testforge/modeling/onnx_runner.py)): FastAPI/Rust deployable AWS L4 endpoints, zero-`torchao` 168-layer per-output-channel `FP8`/`INT8` Hub exporter (`ericlewis/herb-150m-{fp8,int8}`), and CPU ONNXRuntime runner (`HerbOnnxCPU`).
- **Cloudflare Edge Caching Proxy** ([deploy/cf_proxy/](../deploy/cf_proxy)): Deployed at `herb.ericlewis.ai`, deterministically canonicalizing `POST /v1/systemone` JSON payloads into SHA-256 `caches.default` keys (24h TTL) in front of the Hugging Face Endpoint.
- **Training Fleet & Telemetry** ([docker/](../docker), [live_telemetry.py](../src/testforge/box/live_telemetry.py), [dgx_spark_fleet.json](../configs/dgx_spark_fleet.json)): 2-tier GitOps containers syncing HF Storage Buckets into `/dev/shm` with `SHA256SUMS` verification, monitored across 41 GPUs (4×8 RTX PRO 6000 clusters, RunPod H100, and 8× DGX Spark GB10 nodes with strict hands-off rules for `codex-bolt`).

---

## 5. Historical Evolution & Glossary

Over an intense **10-day sprint (Nov 19–29, 2026; 38 commits + active working tree)**, the repository evolved across five phases:
1. **Foundation & Forensics (`e46af43`..`5ee6973`, Nov 19–20):** 108-file baseline (`docs/`, `knowledge/`, Box, HF forge), 216-case format/over-deferral forensics, Prefix-Tree shared RoPE, FP64 WiSE-FT, and `lean_start` parity.
2. **Autopilot & Multi-Cluster Scale (`bd5bb97`..`66a8348`, Nov 24):** `+35.5k` LOC adding `CompanyAutopilot`, `live_telemetry`, KLM-1.6, Bekko, Amber/Crivo distillation, Waves 2/3/6a/When2Call/ToolRet flywheel, Vast.ai Docker/Xet boot, and 8-GPU native DI 0.3 screening.
3. **DI 0.3 Parity, Rebrand & Claim Hardening (`ba8ad9f`..`203a61c`, Nov 24–26):** Exact Clef parity, `--orders 1..4`, **Tern → Herb-150M** rebrand, and strict separation of 380M (`44.83`) from the 150M Step One gate.
4. **Production Serving & Rust FA2 (`14d6cf9`..`fef99e1`, Nov 29):** HF Dedicated Endpoint, `fact_join`, FP8/INT8 companion pipeline, strict `/v1/systemone` OpenAPI parity, and `herb_serve_rs` (`+10.2k` LOC).
5. **Uncommitted Frontier (Nov 29 post-`fef99e1`):** Paper manuscript + asset builder, `step_one_status.json` Step One pass (`43.14`), Cloudflare proxy, CPU ONNX runner, W&B/Trackio tracking, 5.4k-LOC `autoresearch_data.py`, and active correctness hardening ([CORRECTNESS_HANDOFF.md](CORRECTNESS_HANDOFF.md)).

### Naming & Codename Reference

| Name | Meaning in This Repository |
| :--- | :--- |
| **TestForge** | Repository, Python package, universal HF decision forge, and local Box control plane. |
| **TypeSafe / Jev / System One** | External reference paradigm & HTTP API (`POST /v1/systemone`, `jev-latest`) that TestForge targets and distills from. |
| **Tern → Herb (`Herb-150M`)** | Original model/runtime name (`tern-150m-v0.1..v0.3`, Parquet schema), rebranded Nov 25–26 to **Herb** (`ericlewis/herb-150m`). |
| **Amber (`Amber 150M` / `AmberMLPHead`)** | Predeclared 150M DI 0.3 competitor (`42.75`), also studied via 3-way NLI logit distillation and option-aware MLP head ablation. |
| **Crivo / Bekko / KLM-1.6** | `Crivo`: 50:50 gold/teacher + cardinality-gated $\tau=2$ KD ablation. `Bekko`: external System-One dataset adapter. `KLM-1.6`: vendored MinimaLabs Gated DeltaNet-2 recurrent hybrid backbone (ablation control; `18.91` DI). |
| **Clef / Laya / Sev / PICK** | External reference baselines & empirical audits: Clef (`lean_start` parity & RLCD), Laya (Banking77 & Gaussian-logit REINFORCE), Sev (option truncation), PICK (sibling-question isolation). |
| **SchemaLab** | Closed-loop synthetic schema factory, novelty gate, Rao-Blackwell marginalizer, counterfactual synthesizer, and offline workflow generator. |
| **Box / Autopilot** | Local single-operator MLOps control plane (6-stage closed loop + hardened `127.0.0.1:8765` Workbench). |

---

## 6. Candid Health Check — Engineering Reality, Tensions & Remaining Mission

TestForge has **246 Python tests across 43 files** + **7 Rust unit/async tests** and a genuinely battle-tested training, evaluation, and Rust/HF serving core. At the same time, rapid research velocity has introduced several concrete gaps and internal tensions that matter before declaring the mission finished:

> [!WARNING]
> **Active Tensions & Provenance Status Across the Repo**
> 1. **Step One Digests & `README.md` (Resolved Nov 29):** [step_one_status.json](../box_data/step_one_status.json) now carries all 5 SHA-256 digests mandated by [SPEC.md](SPEC.md#L7) and [IMPLEMENTATION.md](IMPLEMENTATION.md#L10), and [README.md](../README.md#L4-L11) reflects `Herb-150M v1.1.1` `PASSED` (`43.01 o1 / 43.14 o4`). *(Still uncommitted on `main`.)*
> 2. **In-Flight Correctness Hardening (`CORRECTNESS_HANDOFF.md`):** A Nov 29 audit ([CORRECTNESS_HANDOFF.md](CORRECTNESS_HANDOFF.md)) exposed real violations of spec invariants (partial `score_complete=false` rows admitted as `[1,0]`, option ID `"0"` misresolution, `native_di03_8gpu.py` ignoring saved layout/separator/`--no-bf16` and logging chunk-duration-per-row as per-request latency, swallowed `KeyError` in `export_quants.py`, empty-span crash, fake `validation_half_split` identity calibrator, and `prob_quality.py` NaN/soft-target ECE bugs). Fixes are uncommitted in the working tree and CUDA/ONNX paths still await hardware verification.
> 3. **Legacy `box_data/` Simulation Provenance (Resolved Nov 29):** On-disk releases (`tern-150m-v0.1..v0.3.json`) and rehearsal experiments (`EXP-001..003`, `EXP-auto-004..005`) have been updated in place with `is_simulation: true` / `simulated_rehearsal: true` and a re-hashed `active_release.json`, so `compute_company_metrics()` accurately reports `claim_scope: "offline_rehearsal_simulation"` and `simulation_only: true`.
> 4. **Prefix-Tree 0%-Flip Invariant vs. Flat-Attention `--orders 4`:** While [ARCHITECTURE.md](ARCHITECTURE.md#L90) champions Prefix-Tree (`allow_state_to_single_q=False`) for exact permutation invariance, production `Herb-150M` runs trade it for FA2 speed (`--attention-mode flat`) and recover `+0.13` to `+0.22` DI via 4-order test-time averaging (`43.01 -> 43.14`).
> 5. **Remaining Doc, Paper & UI Drift:**
>    - `docs/` and `knowledge/` have not been refreshed since Nov 19–20 (still naming **Tern** and disclaiming HTTP parity despite shipping strict `/v1/systemone` Rust/HF servers).
>    - Macro and request-count mismatches in [04_experiments.tex](../paper/sections/04_experiments.tex#L48-L102), [01_intro.tex](../paper/sections/01_intro.tex#L8), [build_assets.py](../paper/build_assets.py), and [BENCH_SUBMISSION.md](../paper/BENCH_SUBMISSION.md) were corrected and `main.pdf` rebuilt (`442` suite-excluded; `140,178 ok / 0 unsupported`); calibration metrics for `Quad-DSBM` itself remain omitted from the paper.
>    - [workbench.py](../src/testforge/box/workbench.py) exposes the full interactive 5-view REST API, whereas [ui_template.py](../src/testforge/box/ui_template.py) evolved into a purely observational single-screen Chronograph Dial.
>    - `.github/workflows/` builds Docker/Rust/quant artifacts but does not yet run the Python/Rust test suite on PRs.

### Maturity Separation: Hot-Path vs. Standalone Spec Modules
- **Battle-tested production core:** `core/`, `modeling/{registry,sequence,heads,decision_model,portable_hybrid_sab_head,quantization}`, `training/{losses,train_from_scratch,ema_merge(DualEDM2PowerEMA),encoder_soup,task_vector_merge,wise_ft}`, `calibration/{LogCardinalityTemp,metrics}`, `eval/native_di03_8gpu.py`, `deploy/{herb_serve_rs,hf_endpoint,cf_proxy}`, and `box/` governance & store hardening.
- **Clean, unit-tested modules *not* wired into `train_from_scratch.py` hot paths:** `training/packing.py` (`LPTTokenBalancedStepBatches`), `ema_merge.py` Hilbert KKT synthesis & WSM merge coefficients, `data/collator.py` (`Gate2AAugmentingCollator`), `data/governance.py` (`DeterministicRuleReplayEngine`, `ExecutionReceiptIngestor`), `calibration/calibrator.py` (`RPSConformalOrdinalPredictor`, `LearnThenTestCalibrator`), `schemalab/engine.py`, and vendored `modeling/klm/`.

### What Remains to Complete the Mission
1. **Verify & Commit Step One + Correctness Fixes:** Finish hardware verification of the uncommitted `CORRECTNESS_HANDOFF.md` fixes, commit the reconciled Step One digests/README, paper fixes, and `box_data/` hardening, and add an automated test-runner CI workflow.
2. **Reconcile Legacy `docs/` & `knowledge/`:** Update older `docs/` and `knowledge/` notes from `Tern` to `Herb-150M` (incorporating the Nov 29 `ultrabert-150m-reranker` `+4.99` DI discovery).
3. **Execute Pilot Turns 1 & 2 (The Unproven Half of the Mission):** Move `TypeSafe-in-a-Box` off `EntityBindingDemoEngine` onto a real trained `Herb-150M` checkpoint, beat both Cheaper Rivals on fresh external `repair_triage` and `invoice_matching` cases, and pass the $\ge 149$-family Clopper–Pearson Use gate in production shadow/pilot operation.
