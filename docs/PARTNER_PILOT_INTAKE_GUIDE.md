# Design-Partner Workflow Pilot Intake Guide (`HER-32`)

> **Status:** **Internal Pre-Pilot Technical Spec (`HER-32`, Draft Only)** · Zero external partner outreach, zero live customer data collection, and zero writes to `box_data/` or production serving are authorized without explicit founder approval.
> **Companion Protocol:** [EXTERNAL_WORKFLOW_PILOT_PROTOCOL.md](EXTERNAL_WORKFLOW_PILOT_PROTOCOL.md) · **Validator & Runner:** [`examples/pilot_shadow_prep.py`](../examples/pilot_shadow_prep.py)

---

## 1. Zero-PII & Governance Prerequisites

Every external pilot dataset batch must clear all four requirements **before** entering `--validate-intake` or any isolated `/tmp` shadow evaluation:

1. **Zero PII & Zero Secrets:** Scrub personal names, customer emails, phone numbers, physical addresses, SSNs/tax IDs, bank details, and bearer/API credentials at export time. Replace identifiers with synthetic tokens (e.g., `PARTNER-RMA-9001`, `SN-PARTNER-C10`).
2. **Explicit `permission_scope` Tagging:**
   - `private_local`: Approved strictly for isolated on-prem/VPC shadow evaluation (`--export-target private_local`). **Automatically blocked** if `--export-target public_release` is requested.
   - `consented_public_transfer`: Cleared for cross-boundary evaluation transfer (`--export-target public_release`).
   - `revoked`: Unconditionally quarantined across all targets.
3. **One Independence Key (`source_family_id`):** Every underlying incident, ticket, or invoice (along with any counterfactual `pair_id` edits, paraphrases, or irrelevant perturbations) must carry a single shared `source_family_id`. Families must never cross `split` boundaries (`train`, `development`, `selection`, `calibration`, `confirmation`, `shadow_fresh`).
4. **Canonical `orders=1` & No-Write Isolation:** Shadow runs execute in read-only `/tmp` staging (`no_store=True`) against `HerbSystemOneEngineAdapter` (`orders=1` canonical) and `DeterministicCodeBaselineEngine` (`0` model calls), never mutating `box_data/` or live endpoints.

---

## 2. Export Formats & Required Schema (`.jsonl` or `.csv`)

Ingest supports nested JSON Lines (`.jsonl`, `"state": {...}`) or flattened CSV (`.csv`, top-level fields or `state.<key>` columns). Reference fixtures: [`her32_partner_intake_sample.jsonl`](../tests/fixtures/her32_partner_intake_sample.jsonl) and [`her32_partner_intake_sample.csv`](../tests/fixtures/her32_partner_intake_sample.csv) (`4` rows, `3` families, identical `seal_sha256=bf127ad7ef5c`).

### A. Common Required Envelope Columns

| Column / Field | Type / Allowed Values | Validation Rule (`validate_partner_intake_records`) |
| :--- | :--- | :--- |
| `request_id` | Non-empty unique string | Rejects missing or duplicate `request_id`. |
| `workflow_id` | `repair_triage` \| `invoice_matching` | Must match registered workflow under [`workflows/`](../workflows/repair_triage/workflow.json). |
| `qid` | `customer_unit_verified` (`repair_triage`) \| `invoice_match_verified` (`invoice_matching`) | Must match question spec in `workflow.json`. |
| `source_family_id` | Non-empty string | Independence unit; all rows in one `pair_id` must share identical `source_family_id` and `split`. |
| `split` | `shadow_fresh` (default) \| `train` \| `development` \| `selection` \| `calibration` \| `confirmation` | Pilot evaluation targets `shadow_fresh`; cross-split `source_family_id` fails seal admission. |
| `permission_scope` | `private_local` \| `consented_public_transfer` \| `revoked` | Enforced by [`SealAdmissionValidator`](../src/testforge/box/cases.py) against `--export-target`. |
| `role` | `ordinary` \| `minimal_repro` \| `decisive_edit` \| `irrelevant_edit` \| `ambiguous_case` \| `independent_transfer` | Governs paired counterfactual and transfer slicing (`pair_id` optional for singletons). |
| `expected_policy_action` | Workflow `cost_matrix` action \| `propose_review_omitted_candidate` | Example: `propose_review_await_original`, `propose_verification_present`, `hold_invoice`. |
| `expected_option_id` | Valid option ID (e.g. `yes` \| `no`) or empty | Must belong to `qspec.options` when provided. |
| `target_probs` | JSON array (e.g. `[1.0, 0.0]`) | Must match `len(qspec.options)` with finite positive sum when `score_complete=true` (zero-mass rows quarantine). |

Optional boolean/metadata flags: `pair_id`, `score_complete` (default `true`), `knowable` (defaults `false` for `ambiguous_case`), `candidate_in_menu` (defaults `false` for `propose_review_omitted_candidate`), and `target_semantics`.

### B. Workflow State Columns (Nested `state` in JSONL / Columns in CSV)

- **`repair_triage`:** `ticket_id` (str), `customer_serial` (str), `loaner_serial` (str), `warranty_active` (bool: `true`/`false`), `customer_message` (str), `technician_notes` (str).
- **`invoice_matching`:** `invoice_id` (str), `invoice_po_ref` (str), `other_po_ref` (str), `invoice_amount_usd` (float), `vendor_note` (str), `approval_memo` (str).

---

## 3. Behavior vs. Use Receipts & the `149`-Family `<2%` Gate

All pilot evaluations preserve strict separation between **Behavior** and **Use** via [`sealed_eval.py`](../src/testforge/box/sealed_eval.py):

1. **Behavior Receipts (Judgment Calibration & Causal Grounding):** Decisive pair accuracy (`both_sides_correct_rate`), paired family-bootstrap `95%` CI against `DeterministicCodeBaselineEngine` and certified `HerbSystemOneEngineAdapter` (`orders=1`), irrelevant-edit flip rate, and ambiguity/omission handling.
2. **Use Receipts & Scoped Auto-Risk (`compute_scoped_auto_risk`):**
   - Tracks `knowable_adjudicated_cases`, `candidate_in_menu`, and `total_eligible` (`deterministic_literal_code_share` vs. `model_linguistic_judgment`).
   - Computes exact one-sided `95%` Clopper–Pearson upper confidence bounds separately for `all_automated` and **`model_only_automated`**, counting **at most `1` worst-case outcome per `source_family_id`**.
   - **Statistical Gate (`min_independent_samples_for_risk_bound(0.02, 0.95) == 149`):** Certifying `<2%` error rate at `95%` confidence requires **$n \ge 149$ zero-error independent `shadow_fresh` automated families**. Any smaller batch triggers `underpowered_for_2pct_gate: true` and cannot justify a production reliability claim.

---

## 4. Turnkey Offline Validation Commands (`0` Spend, `/tmp` Only)

```bash
# 1. Validate synthetic reference fixtures (or a partner .csv / .jsonl export) offline
.venv/bin/python examples/pilot_shadow_prep.py \
  --validate-intake tests/fixtures/her32_partner_intake_sample.jsonl \
  --export-target private_local --json

.venv/bin/python examples/pilot_shadow_prep.py \
  --validate-intake tests/fixtures/her32_partner_intake_sample.csv \
  --export-target private_local --json

# 2. Run isolated deterministic-baseline shadow dry-run inside /tmp (zero network, zero prod mutation)
.venv/bin/python examples/pilot_shadow_prep.py \
  --intake tests/fixtures/her32_partner_intake_sample.jsonl \
  --export-target private_local \
  --shadow-dir /tmp/her32_partner_shadow_check
```
