# TestForge Engineering Knowledge Base

This knowledge base combines the universal Hugging Face typed-decision engineering stack with the **TypeSafe-in-a-box** operating model and verified empirical forensics (including the Nov 2026 RLCD analysis, Sev truncation study, Small Heads v3 study, Nokia AnyJev geometric rotation pooling, and local UltraBERT/Gemma/KLM experiments).

Companion specifications: [SPEC.md](../docs/SPEC.md) · [IMPLEMENTATION.md](../docs/IMPLEMENTATION.md) · [ARCHITECTURE.md](../docs/ARCHITECTURE.md).

## Index

| Guide | Topics Covered |
| :--- | :--- |
| [01 — HF Model Compatibility](01-hf-model-compatibility.md) | Universal HF model family matrix, earned defaults (bare `UltraBERT-150M` unseen-dev winner, `CosineSpanHead` default per Small Heads v3), Sev visibility/truncation accountability, Prefix-Tree vs. Causal-Tree vs. LM-Head, precision & FlexAttention caveats. |
| [02 — Failure Modes & Diagnostics](02-failure-modes-and-diagnostics.md) | Step 14,586 / 21,879 forensic x-ray (including actual Finance rotation `16.82%` flips / `+0.53 pp` near-vs-far CI), Sev truncation loss (`15.8% -> 31.2%`), `target_semantics` conflation, **zero-mass / partial-score quarantine**, **7-probe Intervention Bench** (incl. cross-request independence & Choice-only geometric rotation pooling) & mandatory triage dispositions before fine-tuning. |
| [03 — Objectives, Distillation & RLCD](03-objectives-distillation-and-rlcd.md) | Full verified RLCD theory (Stein equivalence, $(M-1)/M$ baseline, $1/\sigma$ std blowup, $e\cdot c$ floor impropriety, KLM-1.6 Brier `-1.52 pp`, plain unclamped soft CE default), Bayes-optimal expected-cost policy vs. RL, canonical W-Clip, and strictly proper partial-outcome bandit IPS. |
| [04 — Optimization, Averaging & Systems](04-optimization-averaging-and-systems.md) | HF optimization presets, Dual EDM2 Power-Function EMA + KKT synthesis, corrected monotone WSM weights, LPT DDP packing, FlexAttention tile considerations, and CoT-SC token budgeting. |
| [05 — Data Governance & SchemaLab](05-data-governance-and-schemalab.md) | 4 distinct identities (family vs. visible state vs. schema vs. decision), 5-artifact Case Families + permanent regressions, strict evidence provenance, **zero-mass quarantine & `SealAdmissionValidator`**, **`event_key` idempotency & revocation**, water-filling sampling, 6-gram firewall, `FamilySplitLock`, rule replay, `SchemaLab`, and anti-shortcut collator. |
| [06 — Calibration, Serving, Releases & Company Metrics](06-calibration-serving-and-gates.md) | Calibration thermometer (no predetermined $T>1$), debiased ECE + bootstrap CIs + post-TS NLL/Brier/RPS, **Step One (`> 42.75/100` vs. Amber 150M on `140,178`-request Decision Index 0.3)**, **Behavior + Use receipts**, **3 menu denominators**, **149-sample exact binomial power rule**, 4 separate release claims, **atomic CAS promotion/rollback**, Shadow Mode stratified sampling, Gates 0–4, and the 3 company metrics (`Useful Automation`, `Learning Efficiency`, `Transfer`). |
