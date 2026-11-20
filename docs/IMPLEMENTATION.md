# Model Build & First Flywheel Turn — Implementation Plan & Release Gates

**First milestone (Step One):** a verified benchmark win (`> 42.75/100` vs. Amber 150M on the complete `140,178`-request public Decision Index 0.3; historical Tern 50:50 is `10.73/100`, gap `-32.02`) by a Tern-trained general-purpose decision model. **Next deliverable:** a measured improvement over that qualified v0 model on a real repair-ticket workflow. **Companion:** [SPEC.md](SPEC.md) · [ARCHITECTURE.md](ARCHITECTURE.md).

## Step One: Train Until Tern Beats a Competitive Reference (`testforge.box.sealed_eval.evaluate_step_one_benchmark_gate`)

1. **Fix the model contract:** Text/structured state + caller-defined `Noul`, `Choice`, `Score` questions; pinned native renderer and explicit overflow reporting; author unfamiliar-domain examples before checkpoint selection.
2. **Build & inventory candidates:** Bare-DMIS `UltraBERT-150M` + cosine decision head + broad typed corpus + unclamped soft-target CE + EMA. Inventory existing 2M bare-DMIS Track A step-5,209 unit-EMA and broad-data candidates first before funding extra training.
3. **Qualify as a general model:** Verify all three primitives, option/level mapping, coverage, offline reload, predeclared dev/held-out panels, unfamiliar post-freeze schema, hardware/latency; freeze one candidate on dev data.
4. **Measure the win on the complete suite:** Run all `140,178` eligible requests on public Decision Index 0.3 with the official scorer; archive predictions, model/renderer/suite/scorer SHA-256 digests, comparator revision, exclusions, precision, per-area scores, unsupported/error counts, and pass/miss verdict. A miss keeps Step One open and records that the public result informed subsequent development.
5. **Hand off winning Tern v0 bundle:** Weights, tokenizer, head, native loader, renderer, manifest, scorecard, and offline local example reproducing the benchmark-winning artifact in an isolated workspace.

**First improvement cycle (Packages 1–5, after v0 delivery):** adopt qualified v0 as frozen incumbent (using bare-DMIS Track A step-5,209 unit-EMA as fallback candidate during offline plumbing rehearsal) → capture permissioned repair incident → verify case families & splits → train matched pair (targeted vs. equal-budget ordinary rival) → freeze predictions & score sealed confirmation key → shadow-test on fresh cases → stage, verify digests, atomically switch release pointer (with CAS) or retain incumbent.

---

## 1. Three Core Engineering Decisions

1. **Give Every Proposed Fix a Cheaper Rival:**
   - *Rival 1 (Ordinary Code):* If explicit identifiers resolve the incident literally, ship the deterministic `policy.py` fix and count it separately (`deterministic_literal_match`). Reserve model training for genuine linguistic reference resolution (e.g., *"the loaner passed; we still need to test your original"*).
   - *Rival 2 (Matched Ordinary Continuation):* Compare targeted case-family training against equal-budget training on ordinary independently labeled cases from the same frozen incumbent.
2. **Keep Two Separate Receipts:**
   - *Behavior Receipt* (controlled decisive pairs, irrelevant edits, ambiguity & candidate-omission probes).
   - *Use Receipt* (fresh representative inputs, three menu-coverage denominators, exact binomial risk UCB, useful coverage, latency, and cost).
3. **Leave a Compounding Dividend Every Turn:** Even a negative experiment leaves a verified case family, working replay, reviewer-minutes + compute cost ledger, and falsified hypothesis.

---

## 2. Lessons Borrowed From Five Public Implementations

| Source | Adopted Mechanism in TestForge | Guardrail Enforced |
| :--- | :--- | :--- |
| **Nokia AnyJev** | Complete `ReadoutReceipt` provenance + offline **geometric rotation pooling** (aligned log-probs + softmax; verified on Tern 749 Finance states: `40.32% / 1.8892` at step 14,586 and `39.65% / 1.9858` at step 21,879). | Keep single-read native Tern as default; restrict rotations strictly to unordered `Choice`; forbid running batch priors during replay; quarantine partial `top_logprobs` rows (never convert absent menus to uniform). |
| **SimpleJev / JevAny** | End-to-end paired workflow replays with identical starting states, menus, fallback counts, elapsed time, and routes. | Retain losing and unsupported cases in scorecards; label split roles explicitly. |
| **JevForge** | Hard-negative plausible wrong devices with independent verification of all sibling labels and per-primitive tradeoff reporting (Choice vs Score). | Retain equal-budget ordinary continuation; explicitly annotate whether the correct device appeared in the menu. |
| **AutoJev** | Event-recomputed release pages attaching `(population, split_role, denominator, producing_release, scoring_revision)` to every number. | Hard-reject any selection/development metric mislabeled as independent confirmation. |
| **TFDF / YDF** | Shallow tabular error-prediction gate (missing serials, menu size, top-2 margin) as a future rival to fixed confidence thresholds. | Keep hand-coded deterministic policy first; defer YDF until sufficient out-of-fold adjudicated outcomes accumulate. |

---

## 3. Local Trust Boundary & Module Map

- **Loopback-only local service**, zero outbound network calls by default; tickets, teacher replies, and READMEs supply data only (never shell execution or release switches).
- **Candidate scoring runs strictly blind to the confirmation answer key and active release pointer.**
- **Atomic CAS release pointer (`active_release.json`):** Stages candidate bundle, verifies SHA-256 digests + fixed probes, checks `expected_current_release_id`, and atomically swaps via temp-file + `os.replace()`. Crashes mid-write leave the incumbent untouched.

| Module in `src/testforge/box/` | Responsibility |
| :--- | :--- |
| `workflows.py` + `workflows/*/` | Versioned declarative questions + `target_semantics` + pure deterministic `policy.py` (proposed routing + literal-serial shortcut). |
| `cases.py` | Idempotent permissioned case store (`event_key`, `permission_scope`, `revocation`), 4 identities, 5-artifact families, `SealAdmissionValidator`, SQLite lineage index, and atomic CAS release pointer. |
| `interventions.py` | 5-probe Intervention Bench + cross-request independence replay + offline geometric/arithmetic rotation pooling diagnostic. |
| `sealed_eval.py` | Prediction-first frozen JSONL emission, blind key join, Behavior Receipt (paired family-bootstrap CI), Use Receipt (3 denominators + exact Clopper-Pearson UCB + 149-case power check), and event-recomputed scorecard verifier. |
| `releases.py` | Portable Release Bundles, 4-claim scorecards, Shadow Mode stratified audit queue, and company metrics. |
| `workbench.py` | Zero-build loopback 5-view Workbench UI + REST API. |

---

## 4. First-Turn Pilot Release Gates (Illustrative Defaults)

| Gate | Requirement |
| :--- | :--- |
| **Behavior** | Targeted arm improves family-grouped decisive pairs (both-sides-correct) by $\ge +5\text{ pp}$ over matched ordinary control with paired family-bootstrap 95% lower bound $> 0$, and beats incumbent. Unsupported responses fail the pair. |
| **Preservation** | Ordinary remedy accuracy, irrelevant-edit stability, and supported coverage regress by $\le 2\text{ pp}$ each (paired family CIs). Track soft NLL/Brier per semantics and RPS for `Score`. |
| **Use** | Exact one-sided 95% Clopper-Pearson UCB on proposed auto-verification error meets tolerated risk limit (requires $\ge 149$ independent representative auto-verifications for $<2\%$ at 0 errors), and useful coverage or cost beats incumbent. Always-defer fails coverage. |
| **Runtime** | P95 latency within device budget, offline reload parity within tolerance, cross-request independence verified, and atomic rollback verified. |
