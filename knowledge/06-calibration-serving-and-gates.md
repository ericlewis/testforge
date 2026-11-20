# 06 — Calibration Thermometer, 4-Claim Releases, Shadow Mode & Company Metrics

---

## 1. Calibration Thermometer (Never a Predetermined Temperature)

`Sev` proved a narrow binary log-score mechanism where noisy objectives push fitted temperatures upward, **not** a universal rule that every deployed model needs $T > 1$. Put a **calibration thermometer** in every release process:
1. **Always fit on EMA / merged weights** (never raw weights, which mask EMA underconfidence).
2. **Fit on one population, measure transfer on another:** Fit the 6-parameter FP64 L-BFGS curve $\log T(\text{type}, K) = a_{\text{type}} + b_{\text{type}}\log(K/2)$ on a balanced multi-domain split and explicitly report out-of-population transfer NLL/Brier/debiased ECE.
3. **Never rely on plug-in binned ECE alone:** Plug-in binned ECE is discontinuous and upward-biased on finite single-seed runs (Błasiok et al. 2023; Kumar, Liang & Ma 2019). Every release scorecard reports **debiased ECE**, **bootstrap 95% confidence intervals**, and **post-temperature-scaling NLL, Brier, and RPS**.
4. **Zero-Shot Debiasing & Statistical Wrappers:**
   - **Contextual Calibration (`state=""`)**: default prior-agnostic zero-shot debiaser.
   - **Batch Calibration (`balanced_prior_only=True`)**: strictly restricted to known-balanced benchmarks/streams (harms imbalanced production queues).
   - **Learn-Then-Test (LTT):** Finite-sample Clopper-Pearson threshold guarantees (`P(Risk <= alpha) >= 1 - delta`).
   - **$O(K)$ RPS Conformal Sets:** Guaranteed contiguous ordinal intervals (e.g., `{B1, B2}`) on `score`.

---

## 2. Two Receipts, Four Separate Claims & Three Menu Denominators

Informed by the original KLM Tern baseline (`1.54` Decision Index 0.3 at `86.77%` coverage), bare-DMIS vs. reranker tradeoffs, and the first-turn specification ([SPEC.md](../docs/SPEC.md), [IMPLEMENTATION.md](../docs/IMPLEMENTATION.md)):

- **Behavior Receipt:** Family-grouped decisive pairs both-sides-correct ($\ge +5\text{ pp}$ vs. equal-budget ordinary rival, paired family-bootstrap 95% lower bound $> 0$; unsupported fails pair), irrelevant-edit stability ($\le 2\text{ pp}$ guardrail), missing-evidence routing, and candidate-omission handling.
- **Use Receipt:** Exact one-sided 95% Clopper-Pearson UCB on auto-verification error rate (**requires $\ge 149$ independent representative auto-verifications even at 0 errors to certify $<2\%$ risk** — sibling variants do not count as independent!), useful coverage vs. cost, and **three menu-coverage denominators**: (1) candidate recall on knowable cases, (2) reader accuracy conditional on candidate presence, and (3) proposed routing across ALL eligible cases (plus count unknown).
- **Event-Recomputed Release Integrity (AutoJev rule):** Recompute headline metrics directly from frozen prediction rows + separate sealed answer key, tagging `(population, split_role, denominator, producing_release, scoring_revision)` and hard-rejecting selection/development metrics mislabeled as confirmation.
- **Offline Geometric Rotation Pooling (AnyJev diagnostic):** Verified on 749 Tern Finance states (step 14,586: `39.25% / 1.9151` → arithmetic `39.92% / 1.8939` → geometric `40.32% / 1.8892`; step 21,879: `39.65% / 1.9921` → geometric `39.65% / 1.9858`). Keep as an offline `Choice`-only diagnostic; never enable running batch priors during replay.

| Claim | What It Measures | Key Artifacts |
| :--- | :--- | :--- |
| **1. Runtime Conformance** | Valid simplex probabilities, typed API contract (incl. `score` vs `choice`), compiled GPU/Mac latency, 8K–32K FP32-under-BF16 numerical parity | Conformance suite + latency percentiles |
| **2. Supported Coverage & Visibility** | Fraction of eligible requests served without error AND exact state/option token visibility (zero silent option truncation per Sev) | `VisibilityReport` summary across workflows |
| **3. Judgment Quality (by `target_semantics`)** | Accuracy, NLL, KL, Brier, RPS, debiased ECE, post-TS metrics + bootstrap 95% CIs reported **separately** for `audited_fact`, `reviewer_consensus`, `empirical_outcome`, and `teacher_estimate` | Per-semantics tables + calibration thermometer + permanent regression check |
| **4. Useful Automation** | Fraction of eligible workflow cases resolved automatically at fixed tolerated error rate + net cost per resolved case (inference + retries + escalation + review) | End-to-end `policy.py` workflow scorecard + known remaining failures |

---

## 3. Shadow Mode & Stratified Adjudication Sampling

Before promoting a candidate release, run incumbent and candidate in parallel shadow mode on eligible workflow inputs (`testforge.box.releases.ShadowModeRunner`):
- Sample **disagreements** between incumbent and candidate for adjudication.
- **Critically, ALSO sample random agreements AND confidently automated cases:** A review queue populated solely by low-confidence or escalated cases systematically misses confident errors.
- Promotion emits a versioned portable bundle (weights/ref, tokenizer, renderer, schema version, calibration thermometer, content hashes, lineage back to triggering incidents, honest known remaining failures, and a rollback target).

---

## 4. The Three Compounding Company Metrics

Judge the miniature company as a whole by three numbers:
1. **Useful Automation:** At a fixed tolerated error rate, what fraction of eligible cases does the workflow resolve, and what does each correctly resolved case cost after inference, retries, escalation, and review?
2. **Learning Efficiency:** How many reviewer hours, teacher calls, and GPU-hours did it take to produce a confirmed gain on a new source family—and did targeted case-family generation beat spending that same budget on random examples?
3. **Transfer:** When we fixed one customer-visible incident, how many independently authored workflows improved (e.g., Repair serial binding → Invoice-to-PO matching), and which old capabilities regressed?

---

## 5. Step One Milestone, Execution Gates & Host Safety Rails

- **First Gating Milestone (Step One — `evaluate_step_one_benchmark_gate`):** Before launching Turn 1+ workflow tuning, a frozen general-purpose **Tern v0** candidate (bare-DMIS `UltraBERT-150M` + `CosineSpanHead` + plain unclamped soft CE + EMA) must beat **Amber 150M (`42.75/100`)** on the complete **`140,178`-request** public **Decision Index 0.3** with the official scorer and all 5 artifact SHA-256 digests archived (historical Tern 50:50 sits at `10.73/100`, gap `-32.02`). Partial subsets and mock/smoke runs remain `status="OPEN"`.
- **Atomic CAS Release Pointers (`stage_and_promote_release` / `rollback_release`):** Releases stage digests outside the active pointer, run fixed preflight probes, verify `expected_current_release_id`, and swap `box_data/active_release.json` atomically via `os.replace()`.
- **Production Host Isolation:** Never modify active production training runs (`kfih4amf4z50hf`) without explicit human sign-off; run exploratory Gates 0–2 and Gate 4 dry-runs strictly on the study host (`68.209.74.85`) or local Mac.
- **Host Owns Gates:** Agents may summarize diagnostics and propose falsifiable hypotheses in the append-only ledger; host code exclusively computes metrics, enforces `mix_heldout` isolation, checks budgets, and evaluates multi-metric promotion bars.
- **Mandatory Human Pause Gates:** Stop and emit JSON + Markdown reports after Gate 0, Gate 1, Gate 2, Gate 3 (pre-`mix_heldout`), and Gate 4 dry-run.
