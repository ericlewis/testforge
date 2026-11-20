# 02 — Failure Modes, Empirical Forensics & Intervention Bench

Every engineering change in TestForge must trace to a **verified intervention**, never an untested architectural story.

---

## 1. Verified Empirical Lessons From Local Runs

| Observation | Actual Evidence | Operating Rule for TestForge |
| :--- | :--- | :--- |
| **Finance 20-way rotation probe** | On 749 identical menus at Step 21,879, rotation changed **16.82%** of winners, yet near-minus-far recall was only **+0.53 pp** (paired 95% CI `−1.60` to `+2.67`), and at Step 14,586 slots 11–15 actually had the *highest* recall. | **Order sensitivity (16.82% flips) IS verified**, justifying order-invariant Prefix-Tree encoding; the hypothesized local-window far-slot decay did *not* reproduce—always diagnose with cheap interventions before funding an architectural explanation! |
| **Entity grouping probe (FinEntity)** | Switching from grouped entity questions to one entity per request materially changed accuracy. | Include `entity_grouping` as a first-class probe on the Intervention Bench. |
| **Option-token truncation (`Sev`)** | Increasing option-token budget `256 → 512` raised base Laya zero-shot Banking77 accuracy from **15.8% → 31.2%** (`512/192 → 1024/256` lifted CE training accuracy `78.2% → 78.9%`). | Mandatory **Visibility Accounting** on every request and release scorecard: verify which state evidence and option definitions actually reached the model. |
| **Repair counterfactual experiment (Gemma)** | Broad-only control got **0/60** serial pairs and **10/60** intent pairs right on both sides; paired tuning reached **37/60** and **60/60**, *yet still missed signoff on the original hard ticket*. | Build 5-artifact case families AND preserve the original user incident as a **permanent named regression**—average lift and an unresolved user incident can coexist. |
| **LR overshoot & EMA ECE shift (Step 14,586)** | Raw slightly beat EMA on Original Tern 5k (`87.92% vs 87.68%`), while EMA lifted unseen `mix_heldout` `+3.08 pp` (`52.54% → 55.62%`)—yet EMA *worsened* ECE on 4 of 5 panels because weight averaging dampens alignment norms while raising accuracy. | Use gentler UltraBERT LR (`1.2e-5` enc / `1.2e-4` head), exempt scales/norms from WD, and always fit post-hoc calibration on **EMA/merged weights** (never raw weights). |
| **Probability semantics conflation** | A `0.70` can mean audited service record fact, 7/10 reviewer consensus, 70% empirical reopen rate, or one teacher's confidence. | Require explicit `target_semantics` on every workflow question and label; never mix them silently in a single scorecard. |

---

## 2. Structural & Robustness Failure Catalog

1. **Weight-Decay Erosion of `logit_scale`:** Raw scale hit `6.8857` (vs. `6.8897` decay-only prediction), starving 20-way softmax headroom (`36.9%` max confidence at $\Delta_c=0.35$) and forcing a `0.45 → 0.48` clamp hack. Fix: strict `weight_decay = 0.0` on scales, slopes, gates, norms, biases, mix weights, and pool queries.
2. **Unit-Sphere Interior Ordinal Unreachability (CEFR A2/C1 Collapse):** On a 60° cone across 6 levels ($\cos 12^\circ = 0.9781$), a 2.19% alignment deficit makes an interior code mathematically unreachable under pure cosine similarity. Fix: evaluate Contextual Calibration (`state=""`) + direct differentiable RPS / `HybridSetAttentionHead` in matched ablations.
3. **Labels Override Definitions (arXiv:2610.02586):** Contradicting option names collapsed TREC `88.6% → 22.2%` and AUROC `0.89 → 0.36`. Counter: 10% label-name dropout vs. 10% bare-code compression.
4. **Negation Incoherence, Abstention Collapse, Prompt Injection & Typos:** Counter with 20% `noul` polarity flip, 6% abstention (with exact gold-mass transfer on 50%), 2.5% wrong-option prompt injection (targets unchanged), and 5% light QWERTY typo noise.

5. **Zero-Mass / Partial-Score Fallback to Uniform (Flagged in `IMPLEMENTATION.md`):** Missing `top_logprobs`, failed teacher rollouts, or all-zero engine vectors must NEVER be silently converted into a uniform distribution. Quarantine incomplete vectors (`score_complete=False`, `eligible_soft_target=False`) and route runtime workflows to `propose_review_unsupported`.

---

## 3. The 7-Probe Intervention Bench & Triage Dispositions

Before any flagged incident can open a training hypothesis, run cheap interventions in the Workbench (`testforge.box.interventions`):
1. **Menu Rotation** — reveals option-order sensitivity (`winner_flipped`, max probability shift).
2. **One-Fact Edit** — compares original vs. edited state side-by-side across probabilities AND downstream `policy.py` outcomes.
3. **Evidence Removal** — removes identifying facts (e.g., tested reference or serial) to test uncertainty / insufficient-evidence escalation.
4. **Wording / Definition Swap** — checks whether the model reads criteria vs. memorizing label tokens.
5. **Single-vs-Grouped Entity Framing** — isolates cross-question interference.
6. **Cross-Request Independence Replay** — interleaves unrelated requests between identical target evaluations to detect any hidden cross-request state or running batch-prior leak.
7. **Offline Geometric Rotation Pooling (Choice-only)** — compares single-read probabilities against aligned geometric mean across unordered `Choice` menu rotations (verified on Tern 749 Finance states: `40.32% / 1.8892` at step 14,586 and `39.65% / 1.9858` at step 21,879); strictly raises `ValueError` if applied to ordered `Score` rubrics.

Every flagged incident requires an explicit **Triage Disposition** before closing or escalating:
- `ambiguous_question` (rewrite prompt/options)
- `missing_evidence` (update application input or escalation rule)
- `renderer_issue` (fix truncation or entity burial)
- `threshold_issue` (adjust `policy.py` thresholds or cost matrix)
- `deterministic_code_fix` (move deterministic rule—serial check, date math—out of model into `policy.py`)
- `capability_gap` (ONLY disposition that creates a 5-artifact Case Family and opens a Research Desk hypothesis)
