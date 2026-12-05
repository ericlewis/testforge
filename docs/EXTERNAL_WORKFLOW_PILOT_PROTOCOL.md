# External Workflow Pilot Protocol (`HER-32` No-Cost Preparation)

> **Status:** **Pre-Registered Protocol & Isolated Shadow Harness Ready (`2026-12-02`)** · Customer recruitment, external data access, live operational execution, `box_data/active_release.json` cutovers, and incremental cloud/API spend remain **explicitly founder-gated**.
> **Owners:** **Product & GTM Lead** (`@vp-product`) · **Co-Owners:** Model Science & Ops/Serving
> **Runner:** [`examples/pilot_shadow_prep.py`](../examples/pilot_shadow_prep.py) · **Sealed Scorer:** [`src/testforge/box/sealed_eval.py`](../src/testforge/box/sealed_eval.py)

---

## 1. Epistemic Boundary & Reused Infrastructure

Per [README.md](../README.md) and [MISSION.md](MISSION.md), TestForge never markets frozen benchmark scores or offline simulations as customer proof:

1. **Frozen Model Benchmarks** (`Herb-150M v1.1.1` `43.01 o1 / 43.14 o4` DI `0.3`, `Herb-380M` `47.92 o1 / 48.64 o4`) prove frozen schema generalization only.
2. **Offline Simulation Rehearsal** (`box_data/active_release.json` -> `tern-150m-v0.3`, `EntityBindingDemoEngine`, `is_simulation=true`) exercises local CAS plumbing only and is permanently unpromotable via `check_promotion_gates()`.
3. **External Customer Workflow Pilot (`PENDING` founder clearance)** must evaluate a real certified Herb checkpoint (`HerbSystemOneEngineAdapter`, `orders=1` canonical) against a deterministic code baseline on fresh external cases inside an isolated shadow directory before any live operational decision.

All pilot prep reuses existing repository contracts without introducing a new platform:
- Primary workflow: [`workflows/repair_triage/`](../workflows/repair_triage/workflow.json) (`v1.1.0`, proposed routing only).
- Transfer workflow: [`workflows/invoice_matching/`](../workflows/invoice_matching/workflow.json) (`v1.0.0`, zero invoice training rows).
- Sealed evaluation & gate code: [`src/testforge/box/sealed_eval.py`](../src/testforge/box/sealed_eval.py), [`src/testforge/box/identities.py`](../src/testforge/box/identities.py), and [`src/testforge/box/engines.py`](../src/testforge/box/engines.py).

---

## 2. Deterministic Code Baseline & Control Hygiene

### 2.1 Cheaper Rival #1 (`DeterministicCodeBaselineEngine`)
- **Zero model calls (`0` tokens):** Returns calibrated neutral/unresolved placeholders so `workflows/repair_triage/policy.py` and `workflows/invoice_matching/policy.py` execute their pure deterministic paths first:
  - Literal passing-serial regex (`route_kind="deterministic_literal_match"`), inactive-warranty escalation, and visibility-truncation escalation in `repair_triage`.
  - Structured/prose `fact_join` conflict/missing-evidence detection (`should_escalate`) and `$50,000` auto-approval ceiling in `invoice_matching`.
- All remaining non-literal linguistic cases route safely to review (`propose_review_unresolved` / `escalate_ap_review`).

### 2.2 Strict Separation: Workflow-Only Evaluation vs. Training Comparison
- **Workflow-Only Evaluation:** Compares (1) `DeterministicCodeBaselineEngine`, (2) certified full-traffic incumbent (`herb-150m` at `orders=1`, noting historical `herb-380m` runs predate its `HER-64` delisting), (3) the **predeclared selective non-deterministic comparison arm** (leaving unambiguous deterministic tool routes untouched behind identical mandatory safeguards and invoking Herb only on remaining non-deterministic/ambiguous routes — Section `4.1`), and (4) candidate checkpoint on identical blind frozen requests (`freeze_predictions`), with `telemetry` capturing client `e2e_ms` and `Server-Timing`.
- **Training Comparison (Equal-Budget Control Rule):** Any claim that targeted training beats an ordinary training control requires **exact match on base checkpoint, dataset budget, optimizer steps, and research objective**. Track 1A `arm0_ce_only` must **not** be treated as an equal-budget control when checkpoints, training mixtures, or step counts differ.

---

## 3. Independent Case & Denominator Definitions

1. **Unit of Statistical Independence (`source_family_id`):** Minimal reproductions, decisive counterfactual edits, paraphrases, and irrelevant perturbations derived from the same underlying incident/ticket share one `source_family_id` and must never cross `train`/`selection`/`calibration`/`confirmation`/`shadow_fresh`.
2. **Preserved Behavior Receipt (`score_sealed_predictions`):**
   - Family-grouped decisive pairs (`both_sides_correct_rate`), paired family-bootstrap 95% CI vs. comparator (`delta >= +0.05` and `CI_lo > 0`), irrelevant-edit stability, and ambiguity/omission routing.
3. **Preserved Use Receipt (`score_sealed_predictions` + `compute_scoped_auto_risk`):**
   - **Denominator 1 (`knowable_adjudicated_cases`):** Candidate recall in menu (`unknown_entity_cases` reported explicitly).
   - **Denominator 2 (`candidate_in_menu`):** Reader accuracy conditional on candidate presence.
   - **Denominator 3 (`total_eligible`):** Useful automation coverage across all eligible tickets, explicitly separating `deterministic_literal_code_share` from `model_linguistic_judgment`.
   - **Denominator 4 (Scoped Auto-Risk Gate — `automated == True` only):** Computes exact one-sided 95% Clopper–Pearson upper confidence bound separately for `all_automated` and **`model_only_automated`** (`route_kind == "model_linguistic_judgment"`), aggregating at most 1 worst-case outcome per independent `source_family_id` so deterministic literal shortcuts or manual escalations cannot inflate `n`. Certifying `< 2%` upper risk at 95% confidence requires **$n \ge 149$ zero-error independent automated families** (`min_independent_samples_for_risk_bound(0.02, 0.95) == 149`).

---

## 4. Isolated Shadow Baseline Run (`2026-12-02`, Repo Fixtures Only)

Executed in an isolated `/tmp` directory via `examples/pilot_shadow_prep.py --live` (`no_store=True`, canonical `orders=1`, `0` prod mutations) across the `15` deduplicated repository workflow fixtures (`6` independent `source_family_id`s across `repair_triage` and `invoice_matching`):

| Engine (`orders=1`, Isolated `/tmp`) | Both-Sides-Correct | Auto Coverage | Det. Literal Share | Scoped Auto Families (Model / All) | 95% Risk UCB (All) | Gate Scope |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| `deterministic-code-baseline-v1` (`0` model calls) | `0.0%` | `6.7%` | `13.3%` | `0` / `1` | `0.9500` | `offline_research_verdict_only_underpowered` |
| `herb-150m-o1-shadow` (live `/v1/systemone`) | `0.0%` | `13.3%` | `13.3%` | `1` / `2` | `0.7764` | `offline_research_verdict_only_underpowered` (`p50=133.53 ms` fresh-TCP) |
| `herb-380m-o1-shadow` (live `/v1/systemone`) | `50.0%` | `40.0%` | `13.3%` | `4` / `5` | `0.8107` | `offline_research_verdict_only_underpowered` (`p50=144.3 ms` fresh-TCP) |

Both live shadow runs remain properly gated at `offline_research_verdict_only_underpowered` (`n <= 5 << 149` and non-zero multi-hop/calibration misses), confirming the safety gates block premature production claims until `>= 149` independent external families pass under founder-approved pilot execution.

### 4.1 Planned Fresh Action-Disabled Shadow Pilot Design: Selective Non-Deterministic Comparison Arm

- **Why Full-Traffic Invocation Cannot Be Assumed Faster (`HER-33` 24-Case Reconstructed Audit):** Evangeline's audit of the reconstructed `24` `core_lora` simulation cases ([`her33_agent_call_reduction_pinned_receipt.json`](receipts/her33_agent_call_reduction_pinned_receipt.json)) found that invoking `herb-150m` across all requests added **`+364 ms/task`** end-to-end overall (`+363.69 ms/task`, receipt paired bootstrap 95% CI **`+83..+655 ms/task`** `[+82.69, +654.85]`) despite cutting simulated fallback calls **`11 -> 9`** (`0.46 -> 0.38`/task). On the **`8` direct-tool cases** (`tool_01..tool_08`), unconditional Herb invocation added **`+888 ms` avg** (`+888.11 ms`) with **no correctness change** (`8/8` correct in both arms, including two unnecessary fallback escalations), and on the **`11` tasks with `0` fallback calls in both arms**, uncached remote `no-store` verification added **`+428 ms` avg** (`+428.38 ms`) over `0.2–0.3 ms` in-process deterministic checks. **Do NOT infer a global latency win or set a confidence threshold from these 24 cases.**
- **Predeclared Selective Arm (`deterministic-prefilter-plus-herb-nondet`):** The planned fresh **action-disabled shadow pilot** predeclares a separate comparison arm that:
  1. Executes all unambiguous deterministic tool routes untouched behind the **exact same mandatory safeguards** (`DeterministicCodeBaselineEngine` literal rules + unconditional host regex PII/security checks), and
  2. Invokes Herb **only on the remaining non-deterministic/ambiguous routes** (`0` Herb calls on unambiguous deterministic tool hits).
- **Mandatory Two-Incumbent Comparison & Stratification:** Score this selective non-deterministic arm head-to-head against **both incumbents** — (a) `deterministic-code-baseline-v1` and (b) full-traffic `150M/core` (`herb-150m` at `orders=1`) — **stratified by workflow family (`workflow_id` and `source_family_id`)**, tracking:
  1. **Incorrect actions** (`false_local_resolve`, `missed_jailbreak_block`, `false_block`, and `unnecessary_escalation` tracked separately),
  2. **Real `p50` / `p95` end-to-end latency** (observed shadow workflow wall-clock `e2e_ms`, never synthetic client simulation constants), and
  3. **Marginal cost per correct workflow** (`total_marginal_usd / correct_workflows`, reported overall and per `workflow_id`).

---

## 5. Offline Partner Intake Format & Validator (`--validate-intake`)

Before accepting any partner-exported `.jsonl` or `.csv` pilot batch, validate it offline through [`examples/pilot_shadow_prep.py`](../examples/pilot_shadow_prep.py) (`validate_partner_intake_file` delegating split-locks, permission scopes, zero-mass quarantine, and deterministic `seal_sha256` digests to [`SealAdmissionValidator`](../src/testforge/box/cases.py)):

```bash
# Validate synthetic JSONL or CSV partner intake fixtures (public_release or private_local)
.venv/bin/python examples/pilot_shadow_prep.py --validate-intake tests/fixtures/her32_partner_intake_sample.jsonl --export-target public_release --json
.venv/bin/python examples/pilot_shadow_prep.py --validate-intake tests/fixtures/her32_partner_intake_sample.csv --export-target public_release --json
```

Reference fixtures ([`her32_partner_intake_sample.jsonl`](../tests/fixtures/her32_partner_intake_sample.jsonl) and [`her32_partner_intake_sample.csv`](../tests/fixtures/her32_partner_intake_sample.csv)) enforce:
1. Registered `workflow_id` (`repair_triage`, `invoice_matching`), valid `qid`, allowed `expected_policy_action`, unique `request_id`, non-empty `state`, and matching `target_probs` cardinality.
2. Same `source_family_id` across counterfactual `pair_id` edits, zero cross-split `source_family_id` leakage, `permission_scope` admission (`consented_public_transfer` required for `public_release`, zero `revoked` rows), and zero-mass quarantine.
3. Explicit underpowered warning whenever `shadow_fresh` independent families `< 149` (`min_independent_samples_for_risk_bound(0.02, 0.95) == 149`).
