# TypeSafe-in-a-Box — Product & Operating Specification (TestForge / Tern)

**Status:** Active Specification. **First milestone (Step One):** demonstrate that our own general-purpose typed decision model (**Tern v0**) beats a predeclared competitive benchmark reference (**Amber 150M `42.75/100`** on the complete `140,178`-request public **Decision Index 0.3**, vs. historical Tern 50:50 at `10.73/100`). **First improvement cycle:** adopt the qualified v0 release as frozen incumbent and use a private local repair-ticket verification workflow (proposed routing only) to find and fix a genuine failure. **Companion:** [IMPLEMENTATION.md](IMPLEMENTATION.md) · [ARCHITECTURE.md](ARCHITECTURE.md).

### Step One: Make a General-Purpose Model That Beats the Benchmark First

The company starts by making something other people can actually use on unfamiliar schemas authored *after* weights freeze. Start from bare-DMIS `UltraBERT-150M`, the small cosine decision head, broad typed records, unclamped soft-target CE, and EMA. **Step One stays open** until a frozen Tern checkpoint beats `42.75` on the official complete `140,178`-request public Decision Index 0.3 with archived predictions, model/renderer/suite/scorer hashes, and full coverage accounting. Smoke results, workflow demos, and packaging are progress—never a substitute for passing Step One. After the win, hand off the verified portable bundle (weights, tokenizer, head, renderer, loader, runnable unfamiliar-schema example, and scorecard) before launching the first repair improvement cycle.

Use "TypeSafe-in-a-box" as the project working title; present the runtime and releases as **Tern** (built on the **TestForge** control plane). The first deliverable makes no claim of affiliation, Jev model parity, or full HTTP compatibility.

---

## 1. Roles & Users

| Person | Job | Success Criterion |
| :--- | :--- | :--- |
| **Application developer** | Specify a bounded judgment and call it from code | Runs a saved example offline, inspects probabilities and readout provenance, handles unsupported inputs explicitly, and switches back to a previous release. |
| **Domain reviewer** | Explain a real failure and establish what visible input supports | Corrects an answer, records missing evidence or disagreement, logs reviewer minutes, and traces which release used the correction. |
| **Lab operator / research agent** | Diagnose the failure, build verified cases, and test competing fixes | Spends a declared budget against a cheaper rival (code baseline + matched ordinary continuation) and returns a reproducible positive, negative, or inconclusive result. |
| **Release evaluator** | Score frozen predictions on withheld cases and shadow traffic | Rejects unverified submissions, publishes Behavior + Use receipts with exact denominators, and reproduces the installed model's behavior offline. |

---

## 2. Runtime Contract & Readout Receipts

Every request carries a visible state and named questions. Outcome labels, family IDs, reviewer notes, and policy decisions remain strictly outside model inputs. Renderer, tokenizer, head, and calibration versions are pinned with the weights.

| Primitive | Required Behavior |
| :--- | :--- |
| **Noul** | Finite probability $p \in [0, 1]$ that the stated proposition holds. A probability near zero can be a confident negative. |
| **Choice** | Preserves semantic option IDs and descriptions. Returns full normalized distribution, selected ID (deterministic tie-breaking), and documented concentration statistic (explicitly distinguishing distribution confidence from empirical probability of being correct). |
| **Score** | Preserves rubric order and level descriptions. Returns per-level probabilities, expected level, **separate modal level**, legend, and documented confidence. |

### Non-Negotiable Readout Rules
1. **Zero-Mass & Partial-Score Quarantine:** A missing log probability, failed teacher rollout, truncated top-logprob menu, or all-zero vector MUST NEVER be normalized into a fake uniform distribution. Mark `score_complete=False`, `eligible_soft_target=False`, and quarantine from training.
2. **Visibility & Over-Context Rejection:** Account for every state span and option definition reaching the model; explicitly report over-context or truncated requests rather than silently returning probabilities after dropping distinguishing text.
3. **Complete Readout Receipt:** Every observation records engine/release/renderer revision, presented semantic option IDs, `score_availability`, readout method, prior revision (`None` by default; no running batch prior during replay), number of model calls, fallback usage, elapsed ms, and proposed route or unsupported reason.
4. **Cross-Request Independence:** Replaying a ticket before and after unrelated tickets under the frozen configuration must reproduce probabilities within release tolerance.

---

## 3. Workflow Contract & Repair Verification Schema

Each workflow directory (`workflows/<name>/`) pins separate versions for schema, policy, thresholds, and model weights so threshold changes replay cleanly on saved probabilities.

For **first-turn repair verification (`workflows/repair_triage/`)**:
- **Questions & `target_semantics`:**
  - `tested_device_ref` (`choice`, `audited_fact`): `customer_unit`, `loaner`, `other`, `unresolved`.
  - `requested_remedy` (`choice`, `reviewer_consensus`): `repair`, `replacement`, `refund`, `status_update`.
  - `customer_unit_verified` (`noul`, `audited_fact`): whether visible evidence establishes the customer's own unit passed verification.
  - `operational_impact` (`score`, `empirical_outcome`): `s0`..`s3` operational disruption.
- **Proposed Routing Only (Never Releases Hardware or Refunds):**
  - **Cheaper Rival #1 (Deterministic Literal Code Path):** If unambiguous literal serial numbers resolve the verified device directly, deterministic `policy.py` routes via `route_kind="deterministic_literal_match"` and counts it separately from linguistic model routing.
  - **Model Linguistic Path:** Resolves non-literal references (*"The loaner passed; we still need to test your original"*, *"It passed"* with both devices plausible, or a passing test naming a third device omitted from a restricted menu).
  - Conflicts, missing evidence, omitted menu candidates, truncated inputs, or subthreshold confidence always route to review (`propose_review_*`).

---

## 4. Two Receipts, Three Menu Denominators & Acceptance Checks

Every release page is generated directly from immutable recorded predictions, verdicts, and events—displaying **two distinct receipts** and rejecting any selection/development metric mislabeled as confirmation:

1. **Behavior Receipt:** Family-grouped decisive pairs both-sides-correct (paired family-bootstrap 95% CI vs. matched ordinary continuation), irrelevant-edit stability, ambiguity/missing-evidence routing, and candidate-omission handling.
2. **Use Receipt:**
   - **Three menu denominators:** (a) share of knowable adjudicated cases whose correct entity appeared in the menu (candidate recall), (b) reader accuracy conditional on candidate presence, and (c) proposed routing outcomes across ALL eligible tickets (plus explicit count whose correct entity is unknown).
   - **Exact finite-sample risk bound:** One-sided 95% exact Clopper-Pearson binomial UCB on auto-verification error rate (explicitly warning when independent sample count is below required power — e.g. $\ge 149$ independent auto-verifications required even at 0 errors for $<2\%$ risk!).
   - **Shadow stratified sampling:** Samples disagreements, agreements, automated proposals, and escalations with recorded inclusion probabilities.

### What Counts as Done
- **Step one passed:** Frozen Tern v0 checkpoint beats the predeclared external target (`> 42.75/100`, Amber 150M) on the complete `140,178`-request public Decision Index 0.3 using the official scorer, with archived predictions, artifact digests, and verified offline developer handoff on an unfamiliar schema.
- **Pipeline exercised:** Second operator reproduces a frozen incident through auditable promotion, rejection, or inconclusive verdict, with full lineage traversal, offline replay, and verified atomic rollback.
- **First successful learning turn:** Candidate beats both its matched ordinary control and v0 incumbent on Behavior + Use receipts, passes shadow audit on fresh cases, and installs reversibly.
- **Company thesis demonstrated (Turn 2):** Outside developer repeats the loop on an independently authored workflow (`invoice_matching`) with measured reviewer minutes, GPU-hours, transfer gain, and regression checks on repair.
