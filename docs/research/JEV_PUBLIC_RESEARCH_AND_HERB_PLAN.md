# How TypeSafe Builds Jev — Public-Source Research & Herb Action Plan

*Public-source research archive (December 2, 2026) and TestForge diagnostic/experiment plan for Herb.*

## Bottom Line

Jev is reproducible as an API and test target, not as a training recipe. Public statements from TypeSafe's founder confirm they combine existing open-weight models, did not pretrain Jev from scratch, and maintain an in-house synthetic-data team that analyzes model weaknesses to synthesize training data targeting the underlying failure mode. Their stated optimization target is calibrated, typed judgments. Specific backbones, combination mechanics, dataset recipes, RLCD equations, and inference kernel implementation details remain undisclosed.

The highest-leverage architectural distinction for Herb is at the **serving contract level**:
- **Shared-state parallel question evaluation** (ingesting state once and answering multiple distinct questions) is a *packing and KV/state-reuse* problem.
- **Order, rename, paraphrase, and noise invariance** (plus **counterfactual sensitivity** to decisive edits) is a *one-pass (`orders=1`) generalization and calibration* problem.

These must be diagnosed separately before committing additional training spend.

## Key Primary Sources & Empirical Takeaways

1. **Synthetic Data & Robustness Around Failures (TypeSafe / Diogo Almeida):**
   - Synthetic data team inspects failure cases and constructs general families addressing the underlying weakness rather than patching individual examples.
   - Irrelevant-context / nonce checks (e.g., adding irrelevant UUIDs) probe whether predictions drift under semantics-preserving perturbations.
   - Sources: [Latent Space Interview](https://latent.space/p/jev/), [Matt Turck MAD Interview (37:51–45:56)](https://www.mattturck.com/podcast/95-einstein-5-mr-bean-jevs-creator-on-why-ai-cant-automate-anything-reliably-dio), [Introducing System One & Jev](https://typesafe.ai/blog/introducing-system-one-models-and-jev).
2. **Release Policy & Public Evaluation Artifacts:**
   - Guarded private validation sets separated from public benchmark snapshots: [Lies, Damned Lies, and Benchmarks](https://typesafe.ai/blog/lies-damned-lies-and-benchmarks), [Jev 1.14 Release](https://typesafe.ai/blog/jev-1-14).
   - Serving model limits & multi-question speculative fan-out contract: [TypeSafe Models](https://docs.typesafe.ai/models), [Confidence Docs](https://docs.typesafe.ai/confidence), [WorkflowEvals](https://github.com/typesafe-ai/WorkflowEvals).
   - Independent studies highlight why **per-example drift** must be measured rather than relying solely on aggregate scores: option reversals can mask individual flips via cancellation ([decision-models-eval](https://github.com/sammy143/decision-models-eval)), and repeated identical requests showed top-answer flips ([typesafe-ai/skills#17](https://github.com/typesafe-ai/skills/issues/17)).
3. **Disclosed Open Mechanisms:**
   - **T-Tech T-Decision-1:** Supervised `CE + 0.5 * Brier` improved ECE by `2.61` points with essentially unchanged (`+0.05`) accuracy over `CE` alone; bidirectional within-question masking beat causal (`94.38%` vs `91.78%` in 9B ablation); GRPO reasoning teacher underperformed direct supervision while costing ~`6x` compute ([T-Tech blog](https://huggingface.co/blog/t-tech/t-decision-1)).
   - **Small Heads, Strong Decisions ([arXiv:2611.15592](https://arxiv.org/abs/2611.15592)):** Multi-question shared-prompt evaluation matched single-question accuracy with ~`1.6x` inference speedup on one H100 while showing larger backbones drive out-of-domain gains.

## TestForge Diagnostic-First Plan for Herb (`$0/hr` DGX Sparks First)

Before spending on further post-training or large `orders=4` teacher runs, execute two independent diagnostics first:

### Diagnostic 1 — Sealed Per-Case Invariance, Repeatability & Counterfactual Suite
- **Targets:** `Choice`, `Noul`, and `Score` across real Herb weakness slices (`arcC`, `router`, `nli4ct`, `entity_other`, `when2call`, ambiguous abstention, evidence grounding, negation, ordinal scoring).
- **Important Herb Slot-Sorting Detail:** Because `HerbForDecisions` sorts option dict keys (`sorted((str(k), v) ...)` in `src/testforge/modeling/...`), choice permutations must reassign `(slot_key -> option_text)` AND test renamed keys (`1/2/3/4` vs `A/B/C/D`), aligning probabilities by stable canonical `choice_id`. Score views preserve ordinal scale semantics.
- **Sibling Types:**
  - *Same-label:* slot reorders/renames, question paraphrases, irrelevant UUID/nonce metadata, neutral distractors, and exact repeated-request repeatability checks.
  - *Different-label:* minimal single-fact counterfactual edits verified against evidence (no template shortcuts).
- **Isolation & Metrics:** Partition strictly by `family_id` and source before generating siblings; keep a sealed panel (`eval_firewall_v1.json`) and separate calibration split. Report per-case flip rates, aligned TV/JS probability distance, counterfactual sensitivity, NLL, Brier, ECE, reliability curves, and operational risk at matched escalation/coverage — comparing `orders=1` vs offline `orders=4` on `Herb-150M` and `Herb-380M`.

### Diagnostic 2 — `1Q` vs `4Q` Shared-State Packing, Isolation & `32K` Real-Evidence Benchmark
- Compare `1Q single`, `4Q serial`, `4Q concurrent`, and `4Q jointly packed` over identical states at `~256`, `~2K`, `~8K`, and `32,768` tokens (fixed device/precision/warmup; warm model + E2E `p50`/`p95`, throughput, peak memory, plus cold-start/connection overhead).
- Measure cross-question isolation (unrelated question inserted in pack must not shift existing answers or leak), audit `herb-serve-rs` state reuse vs bidirectional visibility, and verify `32,768`-token real-evidence needle retrieval separately for `Choice`, `Noul`, and `Score`.

### Post-Diagnostic Training Sequencing (Held Until Diagnostics Complete)
1. **Baseline Cheap Control:** Matched `CE + 0.5 * Brier` direct supervision vs current supervised objective (no teacher).
2. **Independent Ablations:** Matched-ID consistency across semantics-preserving siblings (never applied to counterfactual flips, which supervise the flipped target) and offline `orders=4 -> orders=1` distribution distillation (retaining a no-teacher control so ensemble overconfidence/errors are audited).
3. **Production Rule:** Strict `orders=1` serving; keep `orders=4` offline as evaluation/teacher only.
