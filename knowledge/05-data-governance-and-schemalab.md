# 05 — Data Governance, Anti-Shortcut Mix & SchemaLab

Architecture and optimization set the efficiency ceiling; **data diversity, leak-proof governance, shortcut-breaking augmentations, and closed-loop synthetic counterfactuals (`schemalab`)** determine zero-shot generalization.

---

## 1. Water-Filling Per-Task Capped Temperature Sampling

Unbalanced corpora let high-volume workflows (e.g., Tern) absorb nearly all gradient updates. Inspired by `tasksource-decider-nano v5` (480k tightly capped mix) and `UltraGliClass v0.1` (hard-negative 20–150 label menus + 8K long-context Stage 3):

1. Group rows by `(source_family, task)`.
2. Enforce strict per-task caps:
   - `jev`: $\le 600$ / task
   - `tern`: $\le 8,000$ / task
   - `public`: $\le 10,000$ / task
   - `procedural`: $\le 12,000$ / task
   - `tools`, `routing`, `ordinal`: $\le 15,000$ / task
   - `high_k` (15–150 options): $\le 20,000$ / task
3. Sample task shares with temperature $\alpha = 0.40$: $p_t \propto \min(N_t, \text{cap}_t)^{\alpha}$, using water-filling redistribution when a task hits its available cap.
4. **High-leverage domain coverage:**
   - **Ordinal rubrics ($K = 3..10$):** 5-star ratings, rounded STS-B 0–5, severity/urgency, essay/readability rubrics in both descriptive and bare-code forms (`1..5`, `L1..L6`, `A..F`).
   - **High-cardinality hard negatives ($K = 15..150$):** LEDGAR, HWU64, fine-grained topic/emotion/tool taxonomies.
   - **Tools & LLM routing:** ToolACE, xLAM, Glaive, Hermes, ToolRet, xRouteBench, LLMRouterBench.
   - **Long-context needles (2K–16K tokens):** `procedural-typed-decisions` levels 0–4 wrapped in distractor text (+27.6 pp visible-evidence lift; +13.2 pp with unseen encyclopedic filler).
5. **Precompute `est_tokens`** during shard export for $O(1)$ LPT DDP packing startup.

---

## 2. Governance: Firewall, Split Lock, Rule Replay & License Hygiene

### Exact + Word 6-Gram Contamination Firewall (`testforge.data.firewall`)
- Indexes every evaluation panel (`Original Tern 5k`, `Stratified Tern 5k`, `Synthetic held out`, `mix_development`, `mix_heldout`, Decision Index public) after stripping JSON/template boilerplate.
- Rejects any training row matching a protected normalized state hash **or** sharing any non-boilerplate word 6-gram (`max_eval_df_frac = 0.05` prevents common English/template phrases from causing false positives).
- Also deduplicates exact training states.

### Cumulative `FamilySplitLock` (`project.splits.lock.json`) & Admission Hygiene
- Permanently binds every `source_family_id` (seed + all counterfactual/flywheel variants) to `"train"`, `"sentinel"`, or `"heldout"` **before** generating variants.
- Removed families remain recorded in the lockfile so future restorations never cross split boundaries.
- `--locked-splits` CI mode fails loudly on any unseen `source_family_id`.
- **Zero-Mass & Partial-Score Quarantine (`SealAdmissionValidator`):** Never normalize an all-zero vector, failed teacher rollout, or truncated `top_logprobs` menu into a fake uniform distribution. Quarantine incomplete rows (`score_complete=False`, `eligible_soft_target=False`) at admission.
- **Permissioned & Idempotent Capture:** Deduplicate repeated submissions by `event_key`, default scope to `private_local`, block private/revoked rows from public release exports, and on revocation flag affected release lineage for review (acknowledging deletion does not erase prior weight influence).

### Deterministic Rule Replay (`DeterministicRuleReplayEngine`)
- Verifies every structured enterprise policy rule's `source_quote` verbatim against its source document (exact character span provenance).
- Replays approved rules on scenario states to generate deterministic typed-decision labels.
- **Zero silent corruption:** Equal-priority conflicting rules (e.g., simultaneous `allow` and `escalate`) are withheld from training and routed to a review queue with up to 5 concrete witness states.

### Dataset License Hygiene (`DatasetLicenseRegistry`)
Track license class (`commercial_permissive`, `apache_2`, `mit`, `cc_by`, `nc_research_only`, `unknown`) per source in every build manifest so production commercial builds automatically filter non-commercial or unverified sources.

---

## 3. Closed-Loop Synthetic Data Lab (`testforge.schemalab`)

Four coupled mechanisms approximate TypeSafe's generalization engine without proprietary training losses:

| Lever | Implementation in `testforge.schemalab` | Purpose |
| :--- | :--- | :--- |
| **1. Schema Factory (Meta-Diversity)** | `SchemaLabEngine.extract_schema_from_artifact` + vectorized `SchemaNoveltyGate` ($\max \cos \ge 0.85$ rejected; pluggable `UltraBERT-Embed-150M` or hashed-ngram fallback) | Extracts fresh multi-question (`noul`, `choice`, `score`) workflows directly from real messy artifacts and stops template collapse. |
| **2. System-2 → System-1 Marginalization** | Concurrent `RaoBlackwellMarginalizer` across a 2-family teacher ensemble (e.g., Qwen3-30B-A3B + Llama/Gemma/Atlas) | Averages exact post-CoT option token logprobs over $M$ option-permuted rollouts (never quantized hard votes), decomposes $H(\bar{p}) = \mathbb{E}[H(p_m)] + \text{JSD}_{\text{epistemic}}$, and applies canonical W-Clip. |
| **3. True $[0, 1]$ Uncertainty** | `CounterfactualSynthesizer` (`cf_flip`, `cf_ambiguous`) | Applies minimal realistic edits to create crisp decision-boundary flips and genuinely borderline (~50/50) states locked to the same `family_id`. |
| **4. Calibration-Error Flywheel** | `CalibrationFlywheel` | Scores candidate batches with the current student EMA checkpoint, ranks worst confident mistakes ($\text{KL} + 1.5 \cdot p_{\text{wrong}}$), and synthesizes dense family-locked boundary repairs right on the student's failure surface. |

---

## 4. Online Anti-Shortcut Collator (`testforge.data.collator`)

Applied **strictly inside training workers** (eval untouched):

1. **Hard-Negative 20–150 Expansion (25% of `choice`):** Expands menus up to `expand_k_max=80` (at 4K context) or `150` (at 8K–16K) using 70% hashed-cosine hard negatives strictly below a `0.92` near-duplicate ceiling + 30% random negatives; paired with **15% dynamic distractor subsampling** so $K$ never acts as a domain fingerprint.
2. **Abstention (6%):** Appends `"None of the above / Cannot be determined"`; on 50% of those rows drops the top gold option and transfers its exact probability mass to abstention.
3. **Mutually Exclusive Shortcut Breakers:**
   - **10% label-name dropout (`choice`):** Renders definitions alone so the model cannot rely on label tokens.
   - **10% bare-code compression (`score` / `choice`):** Replaces verbose labels with bare codes (`1..K`, `L1..LK`, `A..F`, `A1..C2`) to build CEFR-style ordinal robustness.
4. **Negation Coherence (`noul`):** 20% linguistic polarity flip inverting `[1-p, p] <-> [p, 1-p]` + 15% prompt paraphrase.
5. **State Hardening:** 5% light QWERTY typo noise (`word_corrupt_prob=0.04`) + 2.5% wrong-option-targeted prompt-injection strings with gold targets unchanged.
