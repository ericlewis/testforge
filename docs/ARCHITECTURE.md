# TestForge Architecture Specification — TypeSafe-in-a-Box & Universal HF Decision Forge

> **Scope:** A miniature, single-operator working typed-decision model company ("TypeSafe-in-a-box", runtime and releases presented as **Tern**) built on a universal Hugging Face Typed Decision Forge (`noul`, `choice`, `score`). **Step One** proves a frozen general-purpose Tern v0 checkpoint beats the predeclared external benchmark target (**Amber 150M `42.75/100`** on the complete `140,178`-request public **Decision Index 0.3**); **Turn 1+** runs the full improvement flywheel over that qualified incumbent, joined by one traceable lineage from a user's flagged mistake to the release that changed the answer. See [SPEC.md](SPEC.md) and [IMPLEMENTATION.md](IMPLEMENTATION.md).

---

## 1. System Overview & Architectural Boundaries

TestForge is a **self-contained product and experimental control plane** that drives `Tern`, `JevTrainer`, and any compatible Hugging Face model through thin runtime/trainer adapters.

```mermaid
flowchart LR
    U["Workbench (Playwright / Human)\nOne-Fact Edit + Visibility + Flag"] --> I["7-Probe Intervention Bench\n& Mandatory Triage Disposition"]
    I -->|Non-model fix| W["Versioned Workflow Dir\n(workflow.json + policy.py)"]
    I -->|capability_gap| CL["Case Library (Git JSON/YAML + SQLite)\n4 Identities + 5-Artifact Family + Provenance"]
    CL --> RD["Research Desk\nMatched Controls + SchemaLab + Ledger"]
    RD --> TR["Pluggable Engine/Trainer Adapters\n(Tern / JevTrainer / Native HF)"]
    TR --> RS["Release Shelf\nPortable Bundle + 4-Claim Scorecard + Thermometer"]
    RS --> RT["Runtime & SDK + Shadow Mode\nStratified Audit Queue (Disagree + Agree + Confident Auto)"]
    RT --> U
```

### Non-Negotiable Operating Principles
1. **The Workflow Is the Basic Unit:** A training row is too small and a whole application is too large. Each workflow ships as a versioned directory containing typed questions (`workflow.json`) and pure deterministic application logic (`policy.py`), plus expected edit assertions and a scorecard.
2. **Strict Probability Semantics (`target_semantics`):** Every question and every labeled example declares what its probability predicts: `audited_fact`, `reviewer_consensus`, `empirical_outcome`, or `teacher_estimate`. Scorecards report metrics separately per semantics—never silently conflating teacher agreement with factual truth or operational outcomes.
3. **Mandatory Visibility & Truncation Accounting (Sev Finding):** Every inference trace records exact state/option token coverage and flags any truncated option definition or state span. A model is never allowed to silently emit plausible probabilities after dropping the text needed to distinguish answers.
4. **7-Probe Intervention Bench Before Training Queue:** Flagging a mistake does not dump rows into fine-tuning. The operator runs cheap interventions (menu rotation, one-fact edit, evidence removal, wording swap, entity grouping, cross-request independence replay, and offline Choice-only geometric rotation pooling) and records an explicit triage disposition (`ambiguous_question | missing_evidence | renderer_issue | threshold_issue | deterministic_code_fix | capability_gap`).
5. **Four Distinct Identities:** Source family (`source_family_id`, reserved *before* generating variants to protect evaluation), visible state (`visible_state_id`), question schema (`question_schema_id`), and labeled decision (`decision_id`, used for training deduplication). A single text hash cannot do both jobs.
6. **Host Owns Metric Arithmetic, Permissions, Budgets & Release Gates:** Agents may summarize evidence and propose hypotheses, never certify their own guesses or mutate immutable evaluation assets (`mix_heldout`, split locks, firewalls).
7. **Zero-Mass & Partial-Score Quarantine:** Missing logprobs, failed teacher rollouts, truncated `top_logprobs` menus, or all-zero vectors are marked `score_complete=False` / `eligible_soft_target=False` (or routed to `propose_review_unsupported` at runtime) and quarantined from training—never silently normalized to a uniform distribution.
8. **Prediction-First Sealed Evaluation & Honest Milestone Gating (`testforge.box.sealed_eval`):** Engines emit frozen blind JSONL predictions before joining against sealed keys to produce Behavior Receipts (paired family-bootstrap 95% CIs) and Use Receipts (3 menu denominators + exact Clopper-Pearson UCB with the 149-sample independent power check). `evaluate_step_one_benchmark_gate()` blocks partial/smoke runs from claiming Step One (`> 42.75` vs. Amber 150M on `140,178` requests).
9. **Single-Tenant Local Box in v1:** Private customer data never leaves the local machine; schema fields keep room for dual-workspace air-gap separation when an outside pilot later opts in to contribute rights-cleared public task families.
10. **Four Separate Release Claims & Calibration Thermometer:** Never collapse a release to one "best model" badge. Report **Runtime Conformance**, **Supported Coverage / Visibility**, **Judgment Quality (by `target_semantics`, with debiased ECE, bootstrap 95% CIs, and post-TS NLL/Brier/RPS)**, and **Useful Automation at Fixed Error Tolerance** separately, alongside a **calibration thermometer** fitted on one population and checked for transfer on another.

---

## 2. Versioned Workflow Directory Contract (`workflows/<name>/`)

```text
workflows/repair_triage/
├── workflow.json     # Version, input schema, questions (with target_semantics), cost_matrix, thresholds, edit_assertions
└── policy.py         # Pure deterministic decide(state, judgments, thresholds, visibility) -> DecisionOutcome
```

- **Declarative manifest (`workflow.json`):** Machine-inspectable by the Workbench, Intervention Bench, Case Library, and agents without arbitrary code execution. Declares:
  - Typed questions (`noul`, `choice`, `score`) with explicit `target_semantics`.
  - Optional action **cost matrix** $C(a, y)$ so application code executes **Bayes-optimal expected-cost selection** $\arg\min_a \sum_y p(y \mid x)\,C(a, y)$ directly over calibrated probabilities (no policy-gradient RL needed for known discrete costs).
  - Explicit **`insufficient_evidence` escalation path** when required facts are missing or visibility is truncated.
  - Behavioral assertions under edits (decisive edit must flip action; irrelevant edit must preserve action; missing evidence must escalate).
- **Executable policy (`policy.py`):** Owns serial comparison, date arithmetic, eligibility rules, cost minimization, and escalation routing. In `workflows/repair_triage/` (`v1.1.0`), `policy.py` emits **proposed routing only** (`propose_verification_present`, `propose_review_await_original`, `propose_review_unresolved`, `propose_review_omitted_candidate`, `propose_review_unsupported`) and executes **Cheaper Rival #1** (`route_kind="deterministic_literal_match"`) before linguistic model routing so literal serial wins are counted separately.

---

## 3. Persistence, Traceable Lineage & 5-Artifact Case Families (`testforge.box.cases`)

- **Primary source of truth:** Git-tracked, human-diffable JSON/JSONL/YAML files under `box_data/` (`incidents/`, `case_families/`, `experiments/`, `releases/`, `shadow_receipts/`, `active_release.json`), with bulk training datasets in content-addressed Parquet.
- **Rebuildable query index:** Local SQLite database (`box_data/.index.sqlite`) rebuilt deterministically from the Git files on startup or via `PYTHONPATH=src python3 -m testforge.cli index`, enabling instant cross-view lineage traversal:
  `incident_id -> disposition -> case_family_id -> experiment_id -> manifest_hash -> release_id`.
- **Idempotent Capture, Permissions, Seal Admission & Atomic CAS Releases:**
  - `save_incident()` deduplicates repeated deliveries by `event_key` and records `permission_scope` (`private_local` by default), `authority`, `intended_use`, and `reviewer_minutes`.
  - `revoke_incident()` sets `permission_scope="revoked"`, blocks future exports, and flags downstream releases in lineage for review.
  - `SealAdmissionValidator.validate_and_seal()` enforces split-lock non-crossing (`source_family_id`), quarantines zero-mass/non-finite rows, blocks `private_local`/`revoked` rows from `public_release` seals, and hashes admitted records deterministically (`seal_sha256`).
  - `stage_and_promote_release()` and `rollback_release()` stage bundles, verify optional preflight probes, check Compare-And-Swap (`expected_current_release_id`), and atomically swap `active_release.json` via `os.replace()`.
- **5-Artifact Case Family** (created when `disposition == "capability_gap"`):
  1. `minimal_repro` — smallest realistic case preserving the failure (marked `permanent_regression=True` so average gains never hide unresolved user incidents).
  2. `decisive_edit` — minimal edit flipping the correct answer and policy outcome.
  3. `irrelevant_edit` — nuisance perturbation (e.g., technician name or unrelated order) that must preserve judgments.
  4. `ambiguous_case` — identifying evidence removed; verifies broader uncertainty or explicit escalation.
  5. `independent_transfer` — same underlying skill authored in a separate workflow with whole `source_family_id` reserved in `heldout_transfer` before variant synthesis.
- **Strict Evidence Provenance:** Separately records `audited_record`, `human_judgment`, `deterministic_code`, `teacher_sample`, and `teacher_timeout` (no label).

---

## 4. Universal Hugging Face Engine & Modeling Stack (`testforge.modeling`, `testforge.training`)

TestForge supports converting most suitable Hugging Face architectures via `testforge.modeling.registry` (`BackboneSpec`):

| Family Class | Representative HF `model_type`s | Sequence Topology | Default Readout | Earned Optimization / Precision Contract |
| :--- | :--- | :--- | :--- | :--- |
| **Hybrid Local-Global RoPE Encoders** | `ultrabert`, `modernbert`, `ettin` | `tree` (Prefix-Tree Shared Logical RoPE) | `cosine` default (`hybrid_sab` targeted challenger) | UltraBERT: FP32 master weights under BF16 autocast; `1.2e-5` enc LR, LLRD `0.94`, zero WD on scales/norms |
| **Full-Attention RoPE Encoders** | `neobert`, `eurobert`, `nomic_bert`, `new` (GTE) | `tree` | `cosine` / `hybrid_sab` | FP32 master weights; `2.0e-5` enc LR |
| **Relative-Bias / Abs-Pos Encoders** | `deberta-v2`, `roberta`, `xlm-roberta`, `bert`, `electra` | `tree` (4D SDPA mask + shared logical pos) | `cosine` / `hybrid_sab` | `2.0e-5` enc LR |
| **Causal Decoders (0.5B–32B)** | `qwen2`, `qwen3`, `qwen3_moe`, `llama`, `gemma2`, `gemma3`, `mistral`, `phi3`, `exaone`, `granite` | `tree_causal` (KV-cacheable State) or `lm_head` ($\ge 7\text{B}$) | `cosine` / `hybrid_sab` or `lm_head` | `1.0e-5` full / `1.0e-4` LoRA |

### Earned Modeling & Loss Defaults (Updated From Empirical Evidence)
1. **Default Backbone (150M Class):** Bare `dmis-lab/UltraBERT-150M` won matched 2M unseen-development EMA selection (`0.10198` vs. `0.08446` reranker), whereas `ultrabert-150m-reranker` led on Tern/synthetic. Release scorecards declare which objective governs promotion and publish both slices.
2. **Default Head (`CosineSpanHead`):** Per *Small Heads, Strong Decisions v3* (arXiv:2611.15592v3), the compact cosine head matched the 27M joint head at ~half inference latency. `HybridSetAttentionHead` (memory-safe `LayerScalarMix` + FP32 `AttentiveSpanPool` + score-gated rank emb + 1-layer permutation-equivariant SAB + RMSNorm-gated linear term) is retained as a clean opt-in challenger for ordinal / high-$K$ contrast ablations.
3. **Default Supervised Loss (Plain Unclamped Soft CE):** Per the internal RLCD synthesis and KLM-1.6 Brier ablation (`-1.52 pp`, CI `[-2.61, -0.44]`), default supervised training uses plain unclamped `F.log_softmax` soft CE (`label_smoothing=0.0`, `w_brier=0.0`, `w_rps=0.0`). Never clamp `log q` inside a supervised loss (flooring at $c=10^{-4}$ breaks strict propriety below $e\cdot c \approx 2.72 \times 10^{-4}$). Direct differentiable RPS is opt-in for matched multi-seed ablations; **zero Gaussian-logit REINFORCE** is used anywhere on supervised data.
4. **Systems & Averaging:** Zero-WD exemptions on scales/slopes/norms/biases, WSD `1-sqrt` cooldown, dtype-safe `DualEDM2PowerEMA` (paused across frozen head warmup + `reset_from(model)` + overflow-safe ratio KKT synthesis), corrected monotone **WSM** merging, and **LPT token-balanced DDP packing**.
5. **Prefix-Tree Order Invariance:** `allow_state_to_single_q=False` default guarantees 0.0% choice option-order flip rate and single-vs-multi-question / option-slicing parity—directly addressing the verified `16.82%` winner flip rate observed on rotated 20-way Finance menus (even though near-vs-far local-window decay did not reproduce at step 21,879).

---

## 5. Multi-Teacher W-Clip Distillation, SchemaLab & Day-2 Bandit RLCD

- **Closed-Loop `SchemaLab` (`testforge.schemalab`):** Artifact-grounded schema extraction + vectorized `SchemaNoveltyGate` + concurrent `RaoBlackwellMarginalizer` (exact post-CoT logprobs, aleatoric/epistemic JSD) + minimal-edit `flip`/`ambiguous` counterfactuals + student `CalibrationFlywheel`, tagged with `target_semantics="teacher_estimate"` until verified by code/humans.
- **Multi-Teacher W-Clip Distillation (`testforge.distill`):** Canonical EMNLP 2026 W-Clip strictly on hard-label errors ($H(y) \le 10^{-4}$), log-linear multi-teacher pooling with anchor-bridged $K > 20$ support, CoT-SC wall-clock budget estimator, and mass-covering Forward KL + Hard-CE anchor.
- **Day-2 Offline Bandit RLCD (`testforge.training.rlcd_flywheel`):** Reserved strictly for **logged partial-outcome production receipts** (where standard CE cannot be evaluated), using strictly proper Coupled Clipped-IPS Bandit Brier / Symmetrized Clipped-IPS Bandit RPS / Cutpoint RPS with cached `ref_logits` Forward KL anchoring and auto-halt guardrails (`ips_clip_frac > 0.15` or Kish `ips_ess_ratio < 0.35`).

---

## 6. Five Visible Views (`testforge.box.workbench`) & Company Metrics

Served over one repo and one local Python HTTP service (`testforge serve`):
1. **Workbench:** Run any workflow, compare two releases side-by-side, perform 1-click "Change One Fact" edits, inspect exact Visibility Accounting and downstream `policy.py` outcomes, run the **7-probe Intervention Bench**, and flag mistakes with mandatory triage dispositions.
2. **Case Library:** Inspect skills, 5-artifact case families, 4 canonical IDs, provenance tags, split locks, permanent regressions, and full incident→release lineage.
3. **Research Desk:** Track falsifiable hypotheses, matched controls, failed experiments, reviewer/teacher/GPU cost, and host-owned multi-metric gate verdicts.
4. **Release Shelf:** Displays an honest **Step One (`OPEN`)** benchmark status banner alongside portable release bundles across all **4 separate release claims**, calibration thermometer transfer, permanent regressions, honest known remaining failures, and install / atomic CAS rollback (`POST /api/rollback`).
5. **Runtime & SDK:** Local SDK code snippets, live **Shadow Mode** comparison with stratified review sampling (disagreements + random agreements + confidently automated cases), and the three compounding company metrics: **Useful Automation**, **Learning Efficiency**, and **Transfer**.
