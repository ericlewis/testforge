# 02 — Failure Modes, Empirical Forensics & Intervention Bench

Every engineering change in TestForge must trace to a **verified intervention**, never an untested architectural story.

---

## 1. Verified Empirical Lessons From Local Runs

| Observation | Actual Evidence | Operating Rule for TestForge |
| :--- | :--- | :--- |
| **Finance 20-way rotation probe** | On 749 identical menus at Step 21,879, rotation changed **16.82%** of winners, yet near-minus-far recall was only **+0.53 pp** (paired 95% CI `−1.60` to `+2.67`), and at Step 14,586 slots 11–15 actually had the *highest* recall. | **Order sensitivity (16.82% flips) IS verified**, justifying order-invariant Prefix-Tree encoding; the hypothesized local-window far-slot decay did *not* reproduce—always diagnose with cheap interventions before funding an architectural explanation! |
| **Multi-question grouping & sibling-question order drift (4×H100)** | Grouping related questions raised throughput (**874 → 924 questions/s**) and lowered peak VRAM (**25.2 → 20.6 GiB**), yet changed **302 / 4,593 (6.58%)** shared-field predictions; changing *only* sibling-question order flipped **18 / 245 (7.35%)** predictions at nearly identical latency. | Never use flat bidirectional concatenation for grouped questions: TestForge's **Prefix-Tree Shared Logical RoPE** (`allow_state_to_single_q=False`, strict cross-question isolation, identical logical RoPE start offset per question branch) preserves the shared-state speed/VRAM win with **0.0%** grouping drift and **0.0%** sibling-order flips. |
| **Entity grouping probe (FinEntity)** | Switching from grouped entity questions to one entity per request materially changed accuracy. | Include `entity_grouping` as a first-class probe on the Intervention Bench. |
| **Option-token truncation (`Sev`)** | Increasing option-token budget `256 → 512` raised base Laya zero-shot Banking77 accuracy from **15.8% → 31.2%** (`512/192 → 1024/256` lifted CE training accuracy `78.2% → 78.9%`). | Mandatory **Visibility Accounting** on every request and release scorecard: verify which state evidence and option definitions actually reached the model. |
| **Repair counterfactual experiment (Gemma)** | Broad-only control got **0/60** serial pairs and **10/60** intent pairs right on both sides; paired tuning reached **37/60** and **60/60**, *yet still missed signoff on the original hard ticket*. | Build 5-artifact case families AND preserve the original user incident as a **permanent named regression**—average lift and an unresolved user incident can coexist. |
| **LR overshoot & EMA ECE shift (Step 14,586)** | Raw slightly beat EMA on Original Tern 5k (`87.92% vs 87.68%`), while EMA lifted unseen `mix_heldout` `+3.08 pp` (`52.54% → 55.62%`)—yet EMA *worsened* ECE on 4 of 5 panels because weight averaging dampens alignment norms while raising accuracy. | Use gentler UltraBERT LR (`1.2e-5` enc / `1.2e-4` head), exempt scales/norms from WD, and always fit post-hoc calibration on **EMA/merged weights** (never raw weights). |
| **Workflow state format & over-deferral (Checkpoint `83,402`, 216 cases)** | On identical facts/rules/questions/labels, original accuracy shifted from **28/216** (JSON) and **22/216** (tickets/memos) to **67/216** (plain-text field lines); decisive-edit pairs went **8/216** (JSON) and **2/216** (memos) → **42/216** (field lines). Entity binding jumped **0/36 → 17/36 → 34/36** (**30/36** decisive pairs) and attachment rose **596/864 → 852/864** in memos, yet complete cases still deferred **188/216** (JSON/memos) and **148/216** (field lines), with `waiver` and `corroboration` at **0/36** in every format. | Render structured states as **plain-text labeled field lines** (`key: value`) rather than JSON; always measure complete-case false-review deferral alongside missing-evidence escalation; test/train across both field lines and realistic prose memos; track per-mechanism decisive-edit pairs explicitly. |
| **Probability semantics conflation** | A `0.70` can mean audited service record fact, 7/10 reviewer consensus, 70% empirical reopen rate, or one teacher's confidence. | Require explicit `target_semantics` on every workflow question and label; never mix them silently in a single scorecard. |

---

## 1.1 State Presentation Format & Over-Deferral Forensics (Checkpoint `83,402`)

Paired 216-case evaluation on UltraBERT checkpoint **83,402** (`ema-unit`, 6 mechanisms × 36 families = 216 cases; identical underlying facts, rules, questions, and labels) comparing **JSON** vs. **realistic tickets and memos** vs. **plain-text field lines** ([workflow-format-comparison.json](file:///Users/ericlewis/.codex/visualizations/2026/11/20/01a1f72a-d808-7e80-b0f4-24d86dac232d/workflow-format-comparison.json), [testforge-216-memos.jsonl](file:///Users/ericlewis/.codex/visualizations/2026/11/20/01a1f72a-d808-7e80-b0f4-24d86dac232d/testforge-216-memos.jsonl)):

| Result Metric | JSON | Tickets and Memos | Plain-Text Field Lines |
| :--- | :---: | :---: | :---: |
| **Original judgment correct** (`/216`) | `28/216` | `22/216` | **`67/216`** |
| **Both sides of decisive edit correct** (`/216`) | `8/216` | `2/216` | **`42/216`** |
| **Complete originals deferred to `review`** (`/216`) | `188/216` | `188/216` | **`148/216`** |
| **Stable on irrelevant edit** (`/216`) | `214/216` | **`216/216`** | `209/216` |
| **Missing evidence routed to `review`** (`/216`) | **`216/216`** | `204/216` | `211/216` |
| **Sibling / attachment question correct** (`/864`) | `596/864` | **`852/864`** | `642/864` |

Per-mechanism original accuracy (`/36`) and decisive-edit pairs correct (`dec_both / 36`):

| Mechanism (`n = 36` families) | JSON (`orig` / `dec_both`) | Tickets & Memos (`orig` / `dec_both`) | Plain-Text Field Lines (`orig` / `dec_both`) |
| :--- | :---: | :---: | :---: |
| `entity_binding` | `0/36` (`0`) | `17/36` (`2`) | **`34/36` (`30`)** |
| `approval_limit` | `23/36` (`8`) | `0/36` (`0`) | **`23/36` (`12`)** |
| `prerequisites` | `5/36` (`0`) | `2/36` (`0`) | **`10/36`** (`0`) |
| `latest_revision` | `0/36` (`0`) | **`3/36`** (`0`) | `0/36` (`0`) |
| `corroboration` | `0/36` (`0`) | `0/36` (`0`) | `0/36` (`0`) |
| `waiver` | `0/36` (`0`) | `0/36` (`0`) | `0/36` (`0`) |

**Operating rules enforced across TestForge:**
1. **Default to plain-text labeled field lines (`key: value`)** instead of raw JSON when rendering structured workflow state (`render_tern_state` should keep flattening nested structures into labeled lines rather than falling back to JSON syntax).
2. **Track over-deferral explicitly:** never evaluate routing solely on missing-evidence safety (`216/216` review on incomplete inputs means little if `148–188/216` complete cases also collapse into `review`).
3. **Train and test on both labeled field lines and realistic prose tickets/memos** once specializing on workflows, and require per-mechanism decisive-pair gates so aggregate attachment gains (`852/864`) never mask `0/36` failures on `waiver`, `corroboration`, `latest_revision`, or `prerequisites`.
4. **Isolate sibling questions structurally (Prefix-Tree parity):** flat multi-question grouping in the 4×H100 test saved memory (`25.2 → 20.6 GiB`) and boosted speed (`874 → 924 q/s`) at the cost of altering `302/4,593` shared-field predictions and flipping `18/245` under pure question reordering; enforce strict sibling-question isolation + shared logical RoPE offsets (`test_single_vs_multi_question_state_representation_parity`).

---

## 1.2 Multimodal Conflict, Long-Context Readout & Prefix-KV Forensics (Dec 2–3, 2026)

| Observation & Receipt | Verified Evidence | Operating Rule |
| :--- | :--- | :--- |
| **Vision-Tower Contrastive Gradient Conflict (`stage2_ab_results.json`, EG2 Arm 2)** | Over `8` real CUDA batches, `global_infonce` directly conflicts inside `vision_tower_167m` (`167.8M` params) against **`vision_qa` ($\cos = -0.1728$, `75.0%` neg batches)** and **`box` ($\cos = -0.0534$, `87.5%` neg)**, and across `full_backbone_744m` (`box vs global_infonce` $= -0.0423$ on `8/8 = 100.0%` neg batches; `vision_qa vs global_infonce` $= -0.1020$). Conversely, **`box vs vision_qa` ($+0.0026$ tower / $+0.0054$ full)** and **`box vs failure_family` ($+0.0032$ LM trunk)** show near-zero conflict. | Never mix naive embedding-level `global_infonce` straight into shared visual localization towers alongside microstep weight dilution (Arm 3 `16.67% → 12.99%` box share, `-12.36 pp` AUROC drift); decouple or stop-grad global contrastive losses from localization/vision towers. |
| **Un-Pretrained `query_sandwich` Collapse (`stage2_c_results.json`, `N=240` `2K–32K`)** | On frozen `full_unified_32k` (`20`-pos grid), `[Q]+[state]+[Q]` formatting degraded every frozen readout: `all_layer_scalar_mix` (`79.17% → 38.75%`, **`-40.42 pp`**), `final_layer_only` (`71.67% → 39.17%`, **`-32.50 pp`**), and `global_layers_only` (`68.33% → 40.00%`, **`-28.33 pp`**). On normal prompts, `all_layer_scalar_mix` led (`79.17% [73.6, 83.8]` vs `global_layers_only` `68.33% [62.2, 73.9]`, `0.30 pp` CI overlap; `36/60` vs `34/60` at `30.7K`). | Never apply `[Q]+[state]+[Q]` query-sandwich duplication at inference/probe time unless the trunk was pretrained with bidirectional query-sandwich formatting. |
| **`1×` Prefix KV Bidirectional Mismatch (`986ce14`, `fdd54c3`, `VERIFIED_DECISION_RELIABILITY_REPORT.md`)** | Caching state-only prefix KV (`StatePrefixKv` / `PrefixKvCache`) sped up `32K` inference (`3.21×` cold / `17.06×` warm on `banana` GB10 BF16; `3.37×` / `21.21×` `Herb-380M` at `32.6K`), yet dropped suffix-to-prefix backward attention and caused **`1/4` middle/end needle flips** (`max_tv = 0.6826–0.8428`), whereas bidirectional varlen packing preserves `0/4` flips (`max_tv = 0.000017`). | Keep **`HERB_PREFIX_KV=false` (opt-in OFF by default** in `deploy/herb_serve_rs/src/config.rs`) on all bidirectionally trained weights until causal-prefix models pass `0/4` needle parity. |
| **`HER-20 Step B` Stop-Rule Collapse (`e7f3f8b`, `900c5db`, Spark Control & Slice Diag)** | Equal-row / equal-family commercial-clean replacement (`failure_family_her20_step_b_v1`, `1,482` train / `164` val families) under `arm1_consistency_no_teacher` (`r=16`) hit near-ceiling in-distribution `val_after` (**`0.9451`/`1.0000`**), yet **collapsed disjoint `evidence_grounding` (`-27.5 pp` acc / `-42.5 pp` `cf_both`)** and **regressed `sealed_gate` `ordinal_scoring` (`-24.0 pp` `cf_both`)** vs matched control. Follow-up `scripts/diag_her20_failure_slices.py` (`900c5db`) probing live `AutoModelForMultipleChoice.ask_many` (`modeling_herb.py`) confirmed slot wiring (`extract_slot_probs_from_answer` / `map_slot_probs_to_choice_ids`) is clean and isolated `disjoint` `s0`/`s2` misses to `herb-380m`'s own surface prior (`'low'` vs `'1_low'..'4_critical'`). | Never infer real generalization from in-distribution `val_after` saturation, and verify slot wiring across paired views before blaming code vs surface priors: always run a **`$0/hr` matched Spark replacement control + fresh untouched disjoint eval** before funding paid teacher minting (`HER-21`) or Stage `2.1` arms (**`HER-21` & Arm `2B` remain `HOLD_STOP_NO_GO`**). |
| **`HER-26` Diagnostic Lock & Photo vs Procedural Curve Separation (`e73d7c2`, `900c5db`)** | Once `cert_suite_v2` operating points were inspected (`summarize_cert_v2_operating_points.py`: at matched `16/200 = 8.0%` FP on `multi_image_box_cert_v2`, Arm 2 hits **`68.0%`** vs Prod **`59.5%`**, whereas photographic `real_box_cert_v2` trails at $68.75\%$ vs $73.12\%$ raw / $62.50\%$ vs $71.88\%$ gated), combined box averages masked precision-recall vs domain differences. | Lock `cert_suite_v2` (`LOCKED_LONGITUDINAL_DIAGNOSTIC`), mint an untouched zero-overlap confirmation tranche (`cert_suite_v2_confirm` via `build_cert_v2_confirm_tranche.py`: `FULL_GO_ZERO_OVERLAP`, `0/9` collisions across `480` real box + `160` realworld + `400` multi-img + `240` `32K` needle), and inspect photo vs procedural curves separately. |
| **`HER-16` Gemma4 / EG2 Candle Rust Parity Traps (`926ac38`–`0546590`)** | Real-checkpoint parity against `transformers==5.24.1` uncovered five silent divergence sources: parameterless `v_norm` (`with_scale=False`), attention `scaling=1.0` (not `1/sqrt(head_dim)`), projection-only PLE (`language_model.ple.*`), **`head_dim=512` MQA exceeding `candle-flash-attn 0.11.1`'s `<=256` cap** (`16 GiB` naive scores at `32K`), and BF16 precision loss on `language_model.norm` + `embedding_projection`. | Enforce exact layer-by-layer parity (`examples/eg2_*_parity.rs`), use online tiled BF16→FP32 SDPA for `head_dim=512` MQA (`layers {5,11,17,23}`), implement parameterless `rms_norm_unscaled` + `scaling=1.0`, and **retain `F32` weights/compute on `language_model.norm`, `embedding_projection`, and heads** (`5.51e-7` F32 / `<0.005` BF16 decisions; `cos=1.00000048` F32 / `0.99985` BF16 audio). |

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
