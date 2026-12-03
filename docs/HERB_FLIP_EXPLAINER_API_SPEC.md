# Herb 3-Level Faithful Flip Explainer & Evidence Attribution API Spec (`HER-57` / `HER-58` / `HER-59`)

> **Status:** **Contract Lock v1.0 (`Dev-Only` / Additive Backward-Compatible Extension)**  
> **Co-Owners:** Model Science (`HER-57` / `HER-28` Level 1 + Span Weights) · Ops Serving (`HER-58` Level 2 Rust/Candle + OpenAPI Lock) · Enterprise Kit (`HER-59` Level 3 Python/TS SDK + Router Middleware)  
> **Canonical Base Contract:** [openapi_systemone.yaml](openapi_systemone.yaml) (`OpenAPI 3.1.0`) · [HERB_SPAN_API_CONTRACT.md](HERB_SPAN_API_CONTRACT.md) · [HER_28_SPAN_AND_ADAPTER_PARITY_SPEC.md](HER_28_SPAN_AND_ADAPTER_PARITY_SPEC.md) · [EG2_SYSTEMONE_API_COMPATIBILITY_SPEC.md](EG2_SYSTEMONE_API_COMPATIBILITY_SPEC.md)

---

## 1. Purpose & Non-Negotiable Architecture Guarantees

When a calibrated System One classifier flips its decision between a baseline input $A$ and a perturbed or counterfactual input $B$ (e.g., an added clause, swapped option order, altered image region, or subtle paraphrase), operators and automated routing middleware need a **causal, faithful explanation** rather than post-hoc generative rationalization.

This specification locks the **3-Level Faithful Flip Explainer** interface across Python diagnostics (`HER-57`), Rust/Candle serving (`HER-58`), and Enterprise Kit SDKs (`HER-59`) under four invariant guarantees:

1. **100% Backward Compatibility (Zero Breaking Changes):**
   - Existing `POST /v1/systemone`, `POST /v1/predict`, `GET /health`, and `GET /v1/models` callers receive **bit-identical payloads** when new flags (`include_evidence_span`, `invariance_guard`) are omitted or `false`.
   - `docs/openapi_systemone.yaml` and `docs/openapi_systemone.json` MUST be updated strictly in lockstep with `deploy/herb_serve_rs/src/api.rs` (`tests/test_openapi_systemone.py` enforces exact schema parity against Rust source).
2. **Zero Autoregressive Output Tokens on System One Routes:**
   - Both `POST /v1/systemone` (with `include_evidence_span: true`) and `POST /v1/systemone/explain_flip` remain **non-generative** (`usage` strictly `{"input_tokens": N}`, zero generative output tokens).
3. **Zero LLM Tokens on Normal Traffic:**
   - Level 1 mechanistic attribution and Level 2 single-pass/paired receipts run entirely inside Herb encoders with **0 generative LLM tokens**.
   - Level 3 narration (`narrate_flip(receipt, llm_fn)`) runs **strictly on-demand** for audit inspection or explicitly opted-in escalations, citing only Level 1/2 receipt facts.
4. **Unicode Scalar + UTF-16 Offset & `no-store` Parity:**
   - All returned evidence spans obey raw unescaped `target_text` indexing per [HERB_SPAN_API_CONTRACT.md](HERB_SPAN_API_CONTRACT.md), emit both scalar `[start, end)` and UTF-16 `[utf16_start, utf16_end)` offsets, and honor `Cache-Control: no-store` end-to-end (`X-Herb-Cache: BYPASS`).

### Architecture Overview

| Level | Owner | Delivery Surface | Forward-Pass Budget | Output Artifact |
| :--- | :--- | :--- | :--- | :--- |
| **Level 1** | Model Science (`HER-57`) | `src/testforge/diagnostics/flip_explainer.py` & CLI `scripts/explain_flip_diff.py` | White-box Python diagnostic (site nomination + causal replay) | `FlipMechanisticReceipt` JSON (`diagnostic` `layer_logit_trace`/`token_deltas`/`Δmask_logits` + `causal_verification` + `verification_status`) |
| **Level 2** | Ops (`HER-58`) + Science (`HER-28`) | `POST /v1/systemone` (`include_evidence_span`, `invariance_guard`) + `POST /v1/systemone/explain_flip` | **Single pass** (`include_evidence_span`) or **paired** (`/explain_flip`) | Calibrated decision + verbatim `evidence_span` + typed `FlipCause` + `invariance_guard` |
| **Level 3** | Enterprise Kit (`HER-59`) | `deploy/enterprise_kit/sdk/herb_systemone.{py,ts,mjs}` + `frontier_router_middleware.{py,mjs}` | **0 LLM tokens** normally; opt-in on-demand `narrate_flip(receipt, llm_fn)` | Grounded human summary (`FlipNarration`) + receipt citations |

---

## 2. Level 1 — Mechanistic Diff Receipt (`HER-57`)

### 2.1 Library & CLI Surface (`scripts/explain_flip_diff.py`)

Model Science delivers a white-box diagnostic library (`src/testforge/diagnostics/flip_explainer.py`) and standalone CLI (`scripts/explain_flip_diff.py`) comparing a baseline payload `A` against a perturbed payload `B` across any System One checkpoint (`HerbEmbeddingGemma2` `24L H=512` or `HerbFoundation` `UltraBERT`).

**Canonical CLI Invocation:**
```bash
python3 scripts/explain_flip_diff.py \
  --model-dir /path/to/checkpoint \
  --baseline-json baseline_req.json \
  --perturbed-json perturbed_req.json \
  --qid route_decision \
  --output-json flip_receipt_level1.json
```

### 2.2 Level 1 JSON Schema (`herb.flip_explainer.level1.v1`)

| Top-Level Field | Type | Description |
| :--- | :--- | :--- |
| `schema_version` | `"herb.flip_explainer.level1.v1"` | Locked Level 1 receipt schema identifier. |
| `model` | `string` | Checkpoint path or canonical model identifier (`herb-eg2-omni`, `herb-380m`, `herb-150m`). |
| `qid` | `string` | Target question identifier inspected. |
| `primitive` | `"noul" \| "choice" \| "score" \| "box"` | Typed primitive evaluated. |
| `flipped` | `boolean` | `true` when predicted decision/label differs between baseline and perturbed (or `box` IoU `< 0.5` / presence state flips). |
| `baseline` / `perturbed` | `object` | `{ "decision": str \| float \| dict, "confidence": float, "probabilities": dict, "logits": dict }` |
| `delta_prob` | `number` | Change in baseline winning option/proposition probability (`p_B[winner_A] - p_A[winner_A]`). |
| `delta_margin` | `number` | Final-layer log-odds/logit margin shift (`margin_B - margin_A`). |
| `divergence_layer` | `integer \| null` | Earliest transformer layer `l*` (`0..23` for 24L EG2/Herb-380M) where mechanistic divergence crosses `>= 50%` of final `abs(delta_margin)` or stabilizes decision sign flip; `null` if input embedding/media mismatch precedes layer `0` or no flip occurred. |
| `sign_flip_layer` | `integer \| null` | Earliest layer index where `sign(margin_B[l]) != sign(margin_A[l])` and holds through final layer `L-1`. |
| `max_delta_layer` | `integer` | Layer index `0..L-1` exhibiting largest single-step `abs(delta_margin[l] - delta_margin[l-1])`. |
| `layer_logit_trace` | `array<LayerTracePoint>` | **Diagnostic site nomination only** across layers `0..L-1` (e.g., `0..23`): `layer`, `p_baseline`, `p_perturbed`, `margin_baseline`, `margin_perturbed`, `delta_margin`, `hidden_cosine`, `l2_shift`. |
| `token_deltas` | `array<TokenDelta>` | **Diagnostic site nomination** (token/clause occlusion or gradient attribution) aligned to raw unescaped `target_text`, sorted descending by `abs(delta_logit)`. |
| `spatial_delta_box` | `SpatialDeltaBox \| null` | Required when `primitive == "box"` (or image assets differ); compares `SpatialBoxHeadV3` boxes (`delta_coords`, `iou`, `giou`, `center_shift`, `delta_confidence`). |
| `delta_mask_stats` | `DeltaMaskStats \| null` | Required when `primitive == "box"`; **diagnostic site nomination only** over `SpatialBoxHeadV3` `[hp, wp]` `mask_logits_B - mask_logits_A` shifts (never causal proof on a `choice`/`noul`/`score` flip without head replay). |
| `verification_status` | `"observed_input_edit" \| "model_sensitivity_verified" \| "cause_unverified"` | Explicit causal verification state (§2.3): strictly splits raw observed edits/nominations from replay-verified causal claims. |
| `causal_verification` | `CausalVerificationReplay \| null` | Counterfactual edit/restore/matched-control replay receipt aligned to stable `semantic_id`s (§2.3); `null` when `verification_status == "observed_input_edit"`. |
| `cause` | `FlipCause \| null` | Same 5-value enum as Level 2 (§3.2.2); `null` when `flipped == false`. |

#### `TokenDelta` Item Contract
- `target` (`string`): Resolved dot-path in `state` (or `""` if `state` is a plain string).
- `source_side` (`"baseline" | "perturbed" | "pair"`): Which input contains `[start, end)`.
- `text` (`string`): Verbatim substring `raw_target[start:end]`.
- `start`, `end` (`integer`): 0-based half-open Unicode scalar offsets.
- `utf16_start`, `utf16_end` (`integer`): 0-based half-open UTF-16 code-unit offsets.
- `role` (`"added" | "removed" | "modified" | "context"`): Diff relationship between `A` and `B`.
- `delta_logit` (`number`), `delta_prob` (`number`), `attribution_share` (`number` in `[0, 1]`): Causal attribution magnitude obtained via leave-clause-out occlusion (or integrated/input-gradient fallback).

#### `SpatialDeltaBox` & `DeltaMaskStats` Contract (`SpatialBoxHeadV3`)
- `spatial_delta_box`:
  `baseline_box`, `perturbed_box` (`{top, left, bottom, right}` in `[0, 1]`), `delta_coords` (`{d_top, d_left, d_bottom, d_right}`), `iou`, `giou`, `center_shift` (Euclidean center distance in normalized `[0, 1]` units), `baseline_confidence`, `perturbed_confidence`, `delta_confidence`.
- `delta_mask_stats` (over `SpatialBoxHeadV3` alignment map `mask_logits` of shape `[hp, wp]`):
  `grid_hw` (`[hp, wp]`), `max_abs_delta_logit`, `mean_delta_logit`, `l2_delta`, `positive_shift_ratio` (fraction of patch cells with `Δmask_logits > 0`), `peak_delta_cell` (`[py, px]`), `peak_delta_box_norm` (`{top, left, bottom, right}` of peak patch cell), `cosine_mask_prob` (`cos(sigmoid(mask_logits_A), sigmoid(mask_logits_B))`).

#### Level 1 Receipt Example
```json
{
  "schema_version": "herb.flip_explainer.level1.v1",
  "model": "herb-eg2-omni",
  "qid": "route_decision",
  "primitive": "choice",
  "flipped": true,
  "baseline": {
    "decision": "approve",
    "confidence": 0.912,
    "probabilities": { "approve": 0.9413, "deny": 0.0311, "escalate": 0.0276 },
    "logits": { "approve": 2.84, "deny": -0.57, "escalate": -0.69 }
  },
  "perturbed": {
    "decision": "deny",
    "confidence": 0.8965,
    "probabilities": { "approve": 0.042, "deny": 0.931, "escalate": 0.027 },
    "logits": { "approve": -0.49, "deny": 2.61, "escalate": -0.93 }
  },
  "delta_prob": -0.8993,
  "delta_margin": -3.33,
  "divergence_layer": 14,
  "sign_flip_layer": 13,
  "max_delta_layer": 17,
  "layer_logit_trace": [
    {
      "layer": 0,
      "p_baseline": 0.512,
      "p_perturbed": 0.509,
      "margin_baseline": 0.05,
      "margin_perturbed": 0.04,
      "delta_margin": -0.01,
      "hidden_cosine": 0.9994,
      "l2_shift": 0.12
    },
    {
      "layer": 14,
      "p_baseline": 0.781,
      "p_perturbed": 0.244,
      "margin_baseline": 1.27,
      "margin_perturbed": -1.13,
      "delta_margin": -2.4,
      "hidden_cosine": 0.9182,
      "l2_shift": 1.84
    },
    {
      "layer": 23,
      "p_baseline": 0.9413,
      "p_perturbed": 0.042,
      "margin_baseline": 2.84,
      "margin_perturbed": -3.1,
      "delta_margin": -5.94,
      "hidden_cosine": 0.8415,
      "l2_shift": 3.21
    }
  ],
  "token_deltas": [
    {
      "target": "claim",
      "source_side": "perturbed",
      "text": "refunds arrive in 90 days",
      "start": 41,
      "end": 66,
      "utf16_start": 42,
      "utf16_end": 67,
      "role": "modified",
      "delta_logit": -3.18,
      "delta_prob": -0.861,
      "attribution_share": 0.914
    }
  ],
  "spatial_delta_box": null,
  "delta_mask_stats": null,
  "verification_status": "model_sensitivity_verified",
  "causal_verification": {
    "nominated_site": {
      "kind": "text_span",
      "target": "claim",
      "site_id": "claim:41..66",
      "diagnostic_source": "token_deltas"
    },
    "decision_head_id": "route_decision:choice",
    "control_kind": "heuristic_surface_control",
    "control_validated_semantic": false,
    "verified_head_transfer": true,
    "specificity_margin": 0.875,
    "semantic_prob_deltas": {
      "approve": {
        "semantic_id": "approve",
        "p_baseline": 0.9413,
        "p_edit_replay": 0.052,
        "delta_p_edit": -0.8893,
        "p_perturbed": 0.042,
        "p_restore_replay": 0.9315,
        "delta_p_restore": 0.8895,
        "reverses_flip": true,
        "p_matched_control": 0.927,
        "delta_p_matched_control": -0.0143
      },
      "deny": {
        "semantic_id": "deny",
        "p_baseline": 0.0311,
        "p_edit_replay": 0.919,
        "delta_p_edit": 0.8879,
        "p_perturbed": 0.931,
        "p_restore_replay": 0.0385,
        "delta_p_restore": -0.8925,
        "reverses_flip": true,
        "p_matched_control": 0.043,
        "delta_p_matched_control": 0.0119
      }
    }
  },
  "cause": "decisive_evidence"
}
```

### 2.3 Causal Verification Contract & Replay Schema (Evangeline `HER-57` Gate)

Level 1 enforces a strict epistemological boundary between **diagnostic site nomination** and **causal verification**:

1. **Diagnostic Site Nomination (Never Causal by Construction):**
   - Gradient attributions, hidden-state norms/cosines, `layer_logit_trace` curves, `token_deltas` saliency scores, and `SpatialBoxHeadV3` `Δmask_logits` (`delta_mask_stats`) are strictly **`diagnostic` site nominations**.
   - They identify candidate locations (`site_id`) worth testing; **they are NEVER causal proof by construction**. In particular, an image-mask shift (`Δmask_logits`) alone does NOT causally verify a `choice`, `noul`, or `score` decision flip unless replaying that exact masked region drives the target decision head itself.
2. **Three-State `verification_status` Enum:**
   - `"observed_input_edit"` — Input diff or `diagnostic` nomination recorded without completed head-level counterfactual replay (`causal_verification: null`).
   - `"model_sensitivity_verified"` — Nominated edit replay reproduces the decision shift on the **exact same decision head** (`decision_head_id`), restoring that edit reverses it (`reverses_flip == true`), and a matched irrelevant edit control fails to induce comparable shift (`specificity_margin` passes).
   - `"cause_unverified"` — Replay failed to reproduce or reverse the target head's shift, the matched irrelevant edit control produced comparable probability drift, or a visual `Δmask_logits` change did not transfer to the target decision head.
3. **Mandatory Counterfactual Replay Protocol (`causal_verification`):**
   Before setting `verification_status = "model_sensitivity_verified"`, `explain_flip_diff.py` MUST execute three replay passes against the **exact same decision head** (`<qid>:<primitive>`) and record every probability delta keyed strictly by **stable `semantic_id`** (canonical `criteria` key, `"true"`/`"false"`, ordinal rubric key `"0"`, or box target ID — NEVER positional slot index!):
   - **`edit_replay`:** Apply **only** the nominated span/region edit onto baseline `A` -> record `p_edit_replay` and `delta_p_edit = p_edit_replay - p_baseline` per `semantic_id`.
   - **`restore_replay`:** Revert **only** the nominated span/region on perturbed `B` back to baseline `A` -> record `p_restore_replay`, `delta_p_restore = p_restore_replay - p_perturbed`, and `reverses_flip`.
   - **`matched_control`:** Apply a length/area-matched **irrelevant** perturbation onto baseline `A` -> record `p_matched_control` and `delta_p_matched_control = p_matched_control - p_baseline` per `semantic_id`. Receipts MUST record explicit `control_kind`:
     - `"heuristic_surface_control"` (`control_validated_semantic: false`): automated bracket/filler surface insertion fallback when no human-authored control is provided — **explicitly NOT a semantically matched human-validated control**.
     - `"area_matched_image_region_control"`: disjoint area-matched raster patch perturbation for visual replay.
     - `"human_validated_matched_control"`: externally authored, semantically matched human-validated control.
   - **Visual Replay Pixel Hashing & Fail-Closed Guard:** Real multimodal backends (`HerbEG2MechanisticBackend`) MUST consume `replay_op`, `replay_region_box`, and `replay_source_images` to patch raster pixels (`edit_image_region`, `restore_image_region`, `matched_control_image_region`) and record input pixel SHA-256 digests (`visual_input_hashes`). Whenever a visual transform is unavailable or pixel hashes fail to change across `edit`/`restore`/`matched_control`, replay MUST **fail closed** (`verification_status = "cause_unverified"`, reason `"visual_replay_input_unchanged_or_unsupported"`).
   - **`verified_head_transfer`:** `true` ONLY when `edit_replay` reproduces the predicted flip (or target probability shift), `restore_replay` reverses it (`reverses_flip == true`), pixel transforms changed cleanly for visual edits, and `abs(delta_p_edit) - abs(delta_p_matched_control)` clears the specificity threshold.

---

## 3. Level 2 — Native Serving Extensions (OpenAPI 3.1 + `api.rs`, `HER-58`)

Level 2 moves attribution into the production Rust/Candle runtime (`deploy/herb_serve_rs/src/api.rs`) with two strictly additive, backward-compatible extensions:

### 3.1 Single-Pass Evidence Span (`"include_evidence_span": true` on `POST /v1/systemone`)

#### 3.1.1 Request Contract Extensions
- **Top-level optional boolean on `SystemOneRequest`:**
  - `include_evidence_span?: boolean | null` (default `false`).
- **Per-question optional overrides on `NoulQuestion`, `ChoiceQuestion`, `ScoreQuestion`, `BoxQuestion`:**
  - `include_evidence_span?: boolean | null` (overrides top-level when explicitly non-null; ignored or invalid no-op on `"type": "span"` questions which already return `spans`).
  - `evidence_target?: string | null` (dot-path into `state` selecting raw unescaped `target_text` for offset computation; follows the exact `resolve_span_target_text` semantics in [HER_28_SPAN_AND_ADAPTER_PARITY_SPEC.md](HER_28_SPAN_AND_ADAPTER_PARITY_SPEC.md)).

**Deterministic `evidence_target` Resolution Rule:**
1. If `evidence_target` is provided (or `state` is a plain string with omitted `evidence_target`), resolve raw unescaped string strictly (HTTP `422` if `evidence_target` is missing in `state` or resolves to a non-string).
2. If `state` is a JSON object and `evidence_target` is omitted:
   - If `state` has exactly one non-empty string leaf, select that leaf's dot-path as `target`.
   - Otherwise resolve in priority order (`claim`, `document`, `prompt`, `text`, `message`), or return HTTP `422` (`"Span 'evidence_target' is required when 'state' has multiple string fields"`).

#### 3.1.2 Capability Guard (Fail-Closed Backward Compatibility)
- When `include_evidence_span` evaluates to `true` for any question and `capabilities.span == false` (i.e., `SpanBilinearHead` weights are not loaded on the model):
  - **MUST return HTTP `400`** matching [api.rs](../deploy/herb_serve_rs/src/api.rs) (`ErrorResponse`):
    `{"detail": "Model '<name>' does not support 'include_evidence_span' because 'span' capability is unavailable (capabilities.span == false)."}`.
- Never silently omit `evidence_span` with HTTP `200` when the caller explicitly asked for `"include_evidence_span": true` on an unsupported model.

#### 3.1.3 Single-Pass Execution & Response Schema
- **Single Backbone Pass:** When `capabilities.span == true`, `Eg2OmniRuntime` (or `HerbEngine`) taps pre-projection `language_model.layers[-1]` hidden states (`forward_span_hidden` in `eg2_omni.rs`, R6 rule) from the **same bidirectional forward pass** that feeds `HybridSetAttentionHead` / `SpatialBoxHeadV3`, scoring `SpanBilinearHead(mode="evidence")` with **0 extra backbone forward passes** and **0 output tokens**.
- **Additive `evidence_span` Field on `Answer` Objects:**
  - Present **ONLY** on questions where `include_evidence_span == true`. When `false`/omitted, answer objects remain strictly identical to existing `NoulAnswer`, `ChoiceAnswer`, `ScoreAnswer`, `BoxAnswer` (`additionalProperties: false` preserved for legacy callers).
  - Schema (`EvidenceAttribution`):
    - `mode`: `"evidence"`
    - `target`: resolved dot-path (or `""`)
    - `target_char_len`: total Unicode scalar code points of raw `target_text`
    - `present_prob`: calibrated probability in `[0.0, 1.0]`
    - `spans`: array of `SpanItem` sorted by `(start ASC, confidence DESC)`. Unlike standalone `span` (where `utf16_start`/`utf16_end` are conditional on non-BMP characters), **`evidence_span.spans[]` MUST always emit both Unicode scalar (`start`, `end`) and UTF-16 (`utf16_start`, `utf16_end`) offsets**, guaranteeing zero-conversion slicing across Python, Rust, and JS/TS UIs (`text === Array.from(target_text).slice(start, end).join("")`).

#### Single-Pass Request & Response Example (`POST /v1/systemone`)
```json
{
  "model": "herb-omni",
  "include_evidence_span": true,
  "state": {
    "source": "Refunds are issued within 14 business days to the original payment method.",
    "claim": "👋 Contact Maya Lin at maya.lin@acme.io — refunds arrive in 90 days."
  },
  "questions": {
    "policy_compliant": {
      "type": "noul",
      "evidence_target": "claim",
      "instructions": "Does the claim comply with the source refund policy?",
      "criteria": {
        "true": "Claim matches source refund timeframe and rules.",
        "false": "Claim contradicts source refund timeframe or policy."
      }
    }
  }
}
```
```json
{
  "model": "herb-omni",
  "answers": {
    "policy_compliant": {
      "type": "noul",
      "noul": 0.0314,
      "evidence_span": {
        "mode": "evidence",
        "target": "claim",
        "target_char_len": 67,
        "present_prob": 0.9742,
        "spans": [
          {
            "text": "refunds arrive in 90 days",
            "start": 41,
            "end": 66,
            "utf16_start": 42,
            "utf16_end": 67,
            "label": "evidence",
            "confidence": 0.9618
          }
        ]
      }
    }
  },
  "usage": {
    "input_tokens": 112
  }
}
```

---

### 3.2 Paired Flip Explainer Endpoint: `POST /v1/systemone/explain_flip`

`POST /v1/systemone/explain_flip` evaluates a baseline input `A` and perturbed input `B` under the identical question contract, classifies any behavioral flip into the locked 5-cause causal taxonomy, and optionally applies **`invariance_guard`** auto-abstention/escalation.

#### 3.2.1 Request Schema (`ExplainFlipRequest`)

| Field | Type | Required | Default | Rules |
| :--- | :--- | :---: | :---: | :--- |
| `model` | `string` | Yes | — | Accepted model name or alias in `ModelCatalog` (HTTP `400` if unknown). |
| `adapter` | `string \| null` | No | `null` | Optional top-level TaskLoRA adapter (`"router"`, `"guardrail_tool"`). |
| `baseline` | `ExplainFlipInput` | Yes | — | `{ "state": ContentValue, "assets"?: AssetsMap \| null }` |
| `perturbed` | `ExplainFlipInput` | Yes | — | `{ "state": ContentValue, "assets"?: AssetsMap \| null }` |
| `questions` | `Record<string, Question>` | Yes | — | Keyed dict (`minProperties: 1`) matching `/v1/systemone` question types. |
| `include_evidence_span` | `boolean \| null` | No | `true` | Attach Level 2 `evidence_span` on both baseline and perturbed answers when `capabilities.span == true`. (When explicitly `true` and `capabilities.span == false`, returns HTTP `400`; when omitted and `capabilities.span == false`, falls back cleanly to token/clause diff without `evidence_span`!). |
| `invariance_guard` | `boolean` | No | `false` | Enables option-order permutation probe + spurious-sensitivity guard (`abstain` / `escalate` verdict). |
| `guard_threshold` | `number` (`0.01..0.99`) | No | `0.15` | Maximum tolerated probability/margin drift on order/paraphrase stability checks before `invariance_guard` triggers. |
| `high_res` | `boolean \| null` | No | `null` | Same vision patch budget semantics as `SystemOneRequest`. |
| `max_patches` | `integer \| null` | No | `null` | Explicit SigLIP2-NaFlex patch budget override. |
| `sampling_rate` | `integer \| null` | No | `16000` | Default audio sample rate in Hz for raw PCM `AudioAsset` inputs. |

#### 3.2.2 Locked `FlipCause` Taxonomy (5-Value Typed Enum)

Every flipped question (`flipped: true`) MUST resolve to exactly one of the following five `FlipCause` values:

| Enum Value | Causal Condition | Evidence / Telemetry Signal |
| :--- | :--- | :--- |
| `"decisive_evidence"` | Textual policy/fact clause added, removed, or edited drives flip with localized attribution. | Non-empty `evidence_span` or `token_deltas` overlapping edited span (`abs(delta_prob) >= 0.15`). |
| `"visual_change"` | Multimodal image/audio asset changed (`assets` hash mismatch) and shifts visual/audio decision or `box` (`IoU < 0.5` or `abs(delta_confidence) >= 0.15`). | `assets_changed == true` and/or `visual_diff` (`spatial_delta_box` / `delta_mask_stats`). |
| `"option_order_bias"` | Flip reverses or probability shifts beyond `guard_threshold` under candidate option permutation (`choice`/`score` slot swap) with unchanged underlying meaning. | Permutation probe detects `order_flip_detected == true` or `max_order_drift > guard_threshold`. |
| `"label_prior_shift"` | Flip occurs solely from label/criteria surface wording or class-prior calibration bias without new evidence in `state`. | `state` unchanged (or identical `evidence_span` tokens) while `criteria` keys/wording changed and margin shift `< 2 * guard_threshold`. |
| `"spurious_paraphrase"` | Meaning-preserving surface paraphrase, punctuation, casing, or formatting noise flips a fragile boundary decision without localized semantic shift. | `state` changed without asset change, zero/diffuse `evidence_span` contrast, and low baseline/perturbed margin (`min_margin` brittle or guard triggers). |

*(When `flipped == false`, `cause` is `null`.)*

#### 3.2.3 Response Schema (`ExplainFlipResponse`)

Example evaluating `baseline.state.claim = "Refunds are issued within 10 business days to the original payment method."` (`len = 74`) vs. `perturbed.state.claim = "👋 Contact Maya Lin at maya.lin@acme.io — refunds arrive in 90 days."` (`len = 67`):

```json
{
  "model": "herb-omni",
  "flipped_any": true,
  "questions": {
    "route_decision": {
      "qid": "route_decision",
      "primitive": "choice",
      "flipped": true,
      "cause": "decisive_evidence",
      "baseline": {
        "type": "choice",
        "choice": "approve",
        "confidence": 0.912,
        "probabilities": { "approve": 0.9413, "deny": 0.0311, "escalate": 0.0276 },
        "evidence_span": {
          "mode": "evidence",
          "target": "claim",
          "target_char_len": 74,
          "present_prob": 0.9201,
          "spans": [
            {
              "text": "within 10 business days",
              "start": 19,
              "end": 42,
              "utf16_start": 19,
              "utf16_end": 42,
              "label": "evidence",
              "confidence": 0.9104
            }
          ]
        }
      },
      "perturbed": {
        "type": "choice",
        "choice": "deny",
        "confidence": 0.8965,
        "probabilities": { "approve": 0.042, "deny": 0.931, "escalate": 0.027 },
        "evidence_span": {
          "mode": "evidence",
          "target": "claim",
          "target_char_len": 67,
          "present_prob": 0.9742,
          "spans": [
            {
              "text": "refunds arrive in 90 days",
              "start": 41,
              "end": 66,
              "utf16_start": 42,
              "utf16_end": 67,
              "label": "evidence",
              "confidence": 0.9618
            }
          ]
        }
      },
      "delta_prob": -0.8993,
      "delta_confidence": -0.0155,
      "visual_diff": null,
      "order_flip_detected": false
    }
  },
  "invariance_guard": {
    "enabled": true,
    "status": "pass",
    "abstained": false,
    "recommended_action": "accept_local",
    "sensitive_qids": [],
    "suspected_causes": [],
    "max_margin_drift": 0.018,
    "order_flip_detected": false,
    "guard_threshold": 0.15
  },
  "usage": {
    "input_tokens": 224
  }
}
```

### 3.3 Opt-In `"invariance_guard": true` Auto-Abstention / Escalation on Both Routes

When `"invariance_guard": true` is supplied on **`POST /v1/systemone`** OR **`POST /v1/systemone/explain_flip`**:

- **On `POST /v1/systemone`:** Evaluates lightweight option-order invariance (`orders=2` permutation check on `choice`/`score` questions, or `noul` polarity check) + margin check inside the engine without breaking any existing `answers.<qid>` keys; attaches an additive top-level `"invariance_guard"` object matching the exact schema below.
- **On `POST /v1/systemone/explain_flip`:** Inspects both order-permutation stability and the classified `FlipCause` across all questions.

**`InvarianceGuardVerdict` Schema & Escalation Policy:**

| Field | Type | Description |
| :--- | :--- | :--- |
| `enabled` | `boolean` | Always `true` when emitted (`invariance_guard` omitted when `false`/unset). |
| `status` | `"pass" \| "abstain" \| "escalate"` | `"pass"` when robust; `"escalate"` when `option_order_bias`, `label_prior_shift`, or `spurious_paraphrase` triggers (`recommended_action = "escalate_frontier"`); `"abstain"` when safety/ambiguity requires explicit abstention (`recommended_action = "human_review"`). |
| `abstained` | `boolean` | `true` whenever `status != "pass"`. |
| `recommended_action` | `"accept_local" \| "escalate_frontier" \| "human_review"` | Downstream policy hint consumed by Enterprise Kit `FrontierRouterMiddleware`. |
| `sensitive_qids` | `array<string>` | Question IDs that failed invariance or triggered brittle-flip detection. |
| `suspected_causes` | `array<FlipCause>` | Distinct brittle `FlipCause` labels observed (`option_order_bias`, `label_prior_shift`, `spurious_paraphrase`). |
| `max_margin_drift` | `number` | Worst observed probability/margin drift across invariance checks. |
| `order_flip_detected` | `boolean` | `true` if permuting candidate option order altered any winning decision. |
| `guard_threshold` | `number` | Effective drift threshold (`0.15` default). |

---

## 4. Level 3 — Grounded Human Narrator & SDK/Middleware Contracts (`HER-59`)

Level 3 translates Level 1 (`FlipMechanisticReceipt`) or Level 2 (`ExplainFlipResponse`) receipts into concise, human-readable audit narratives **only when requested**.

### 4.1 Python SDK (`deploy/enterprise_kit/sdk/herb_systemone.py`)

Add `explain_flip(...)` on `SystemOneClient` plus `FlipExplainResponse`, `FlipNarration`, and `narrate_flip(...)`:

```python
@dataclass(frozen=True)
class FlipNarration:
    """Strictly receipt-grounded Level 3 narrative for a decision flip."""

    summary: str
    cause: str | None
    cited_spans: tuple[str, ...]
    grounded: bool
    mode: str  # "llm_grounded" | "deterministic_template"
    narrator_tokens: int
    receipt: Mapping[str, Any]


def narrate_flip(
    receipt: Mapping[str, Any] | FlipExplainResponse,
    llm_fn: Callable[[str], Any] | Callable[[str, Mapping[str, Any]], Any] | None = None,
    *,
    max_spans: int = 5,
    strict_grounding: bool = True,
) -> FlipNarration:
    """Render a concise Level 3 flip narrative strictly grounded in a Level 1 or Level 2 receipt."""
```

**`SystemOneClient.explain_flip(...)` Signature:**
```python
def explain_flip(
    self,
    *,
    baseline_state: Any,
    perturbed_state: Any,
    questions: Mapping[str, Mapping[str, Any]],
    baseline_assets: Mapping[str, Any] | None = None,
    perturbed_assets: Mapping[str, Any] | None = None,
    model: str | None = None,
    adapter: str | None = None,
    include_evidence_span: bool | None = None,
    invariance_guard: bool = False,
    guard_threshold: float | None = None,
    high_res: bool | None = None,
    max_patches: int | None = None,
    sampling_rate: int | None = None,
    long_context: bool = False,
    no_cache: bool = False,
    no_store: bool | None = None,
    extra_headers: Mapping[str, str] | None = None,
) -> FlipExplainResponse: ...
```
And on existing `SystemOneClient.evaluate(...)` / `decide(...)`, add optional keyword arguments:
- `include_evidence_span: bool | None = None`
- `invariance_guard: bool = False`
*(Omitted from JSON payload when `None` / `False` so wire payloads stay 100% unchanged for existing callers.)*

### 4.2 TypeScript & ESM SDK (`deploy/enterprise_kit/sdk/herb_systemone.{ts,d.ts,mjs}`)

```ts
export type FlipCause =
  | "decisive_evidence"
  | "visual_change"
  | "option_order_bias"
  | "label_prior_shift"
  | "spurious_paraphrase";

export interface InvarianceGuardVerdict {
  enabled: boolean;
  status: "pass" | "abstain" | "escalate";
  abstained: boolean;
  recommended_action: "accept_local" | "escalate_frontier" | "human_review";
  sensitive_qids: string[];
  suspected_causes: FlipCause[];
  max_margin_drift: number;
  order_flip_detected: boolean;
  guard_threshold: number;
}

export interface ExplainFlipRequest {
  model?: string;
  adapter?: string;
  baseline: { state: unknown; assets?: Record<string, unknown> };
  perturbed: { state: unknown; assets?: Record<string, unknown> };
  questions: Record<string, SystemOneQuestion>;
  include_evidence_span?: boolean;
  invariance_guard?: boolean;
  guard_threshold?: number;
  high_res?: boolean;
  max_patches?: number;
  sampling_rate?: number;
}

export interface FlipNarration {
  summary: string;
  cause: FlipCause | null;
  cited_spans: string[];
  grounded: boolean;
  mode: "llm_grounded" | "deterministic_template";
  narrator_tokens: number;
  receipt: Record<string, unknown>;
}

export type FlipLlmFn = (
  prompt: string,
  receipt?: Record<string, unknown>,
) =>
  | Promise<string | { text?: string; summary?: string; usage?: Record<string, number> }>
  | string
  | { text?: string; summary?: string; usage?: Record<string, number> };

export async function narrateFlip(
  receipt: Record<string, unknown>,
  llmFn?: FlipLlmFn | null,
  options?: { maxSpans?: number; strictGrounding?: boolean },
): Promise<FlipNarration>;

export const narrate_flip = narrateFlip;
```
- `SystemOneClient.explainFlip(request: ExplainFlipRequest, options?: { longContext?: boolean; noCache?: boolean; noStore?: boolean; signal?: AbortSignal }): Promise<ExplainFlipResult>`
- Existing `SystemOneEvaluateRequest` adds optional `include_evidence_span?: boolean` and `invariance_guard?: boolean`.
- `deploy/enterprise_kit/sdk/herb_systemone.mjs` exports identical `explainFlip`, `narrateFlip`, and snake_case alias `narrate_flip` with zero dependencies (Node 18+/20+ & Cloudflare Workers compatible).

### 4.3 Grounded Narration Validation Rules (`narrate_flip`)

1. **Zero LLM Tokens by Default:** When `llm_fn` / `llmFn` is `None` / `null` / `undefined`, `narrate_flip` deterministically builds `summary` strictly from `cause`, decision transitions (`baseline -> perturbed`), top `evidence_span` / `token_deltas` quotes, `spatial_delta_box` coordinates, and `invariance_guard` status (`mode = "deterministic_template"`, `narrator_tokens = 0`, `grounded = true`).
2. **Strict Citation Check When `llm_fn` Is Supplied:**
   - The prompt supplied to `llm_fn` MUST include ONLY the serialized Level 1/2 receipt (never unverified speculative prompts) and instruct the model to quote only verbatim `cited_spans`, exact `cause`, and observed probabilities/boxes.
   - `narrate_flip` verifies `grounded`: `cause` (if non-null) is preserved accurately, `verification_status` (when present on a Level 1 receipt) is never overstated (`"observed_input_edit"` and `"cause_unverified"` receipts MUST NOT be narrated as causally verified), quoted evidence spans appear verbatim inside the receipt's `evidence_span` / `token_deltas`, and `flipped == false` is never narrated as a flip.
   - If `strict_grounding=True` (`strictGrounding=true`) and verification fails (or `llm_fn` raises), `narrate_flip` falls back deterministically to the receipt template (`mode = "deterministic_template"`, `grounded = true`, flagging fallback cleanly) rather than returning an ungrounded hallucinated rationale.

### 4.4 Enterprise Router Middleware (`deploy/enterprise_kit/examples/frontier_router_middleware.{py,mjs}`)

Existing `FrontierRouterMiddleware` behavior stays **100% unchanged** unless new opt-in flags are set:

- **Python (`FrontierRouterMiddleware.__init__`):**
  - `include_evidence_span: bool = False`
  - `invariance_guard: bool = False`
  - `narrator_fn: Callable[..., Any] | None = None`
  - `auto_narrate_on_escalate: bool = False`
  - Sibling helper method: `FrontierRouterMiddleware.explain_flip(baseline_state, perturbed_state, *, questions=None, ...)` and module-level re-export `narrate_flip`.
- **JavaScript/ESM (`FrontierRouterMiddleware` constructor in `.mjs`):**
  - `includeEvidenceSpan = false`
  - `invarianceGuard = false`
  - `narratorFn = null`
  - `autoNarrateOnEscalate = false`
  - Sibling helper method: `explainFlip(baselineState, perturbedState, options)` and module-level re-export `narrateFlip` / `narrate_flip`.
- **Invariance-Guard Escalation Rule (`route()` / `evaluate()`):**
  - When `invariance_guard` is `True` and Herb returns `invariance_guard.status in ("abstain", "escalate")`, middleware MUST escalate to `frontier_fn` with `route_reason = "invariance_guard_escalation"` (even if raw classifier `confidence >= confidence_threshold`), preventing brittle flips from silently short-circuiting locally.
  - Normal `herb_local_resolved` and `guardrail_blocked` traffic NEVER invokes `narrator_fn` (`narrator_tokens = 0`).

---

## 5. Cross-Team Implementation & Verification Checklist

| Workstream | Ticket | Target Files | Acceptance Gate |
| :--- | :--- | :--- | :--- |
| **Level 1 Mechanistic Diff + Causal Replay Gate (`HER-58` Prerequisite)** | `HER-57` / `HER-28` | `src/testforge/diagnostics/flip_explainer.py`, `scripts/explain_flip_diff.py`, unit tests | **`HER-58` Pre-Inheritance Gate:** Verified `0..23` `diagnostic` `layer_logit_trace`, `divergence_layer`, `token_deltas`, `spatial_delta_box` + `delta_mask_stats`, 3-state `verification_status`, `causal_verification` (`edit_replay` + `restore_replay` + `matched_control` by `semantic_id`), **acceptance tests on order shams, label shams, unverified mask decoys, and true semantic edits**, plus `HER-28` F1/UTF-16 gates |
| **Level 2 Rust Serving + OpenAPI Sync (Blocked on `HER-57` Contract Gate)** | `HER-58` | `deploy/herb_serve_rs/src/{api.rs,model/eg2_omni.rs,model/span_head.rs}`, `docs/openapi_systemone.{yaml,json}` | Inherits locked schema after `HER-57` order/label sham + semantic edit acceptance passes; `cargo test --lib --locked`, HTTP `400` when `capabilities.span == false`, single-pass latency parity, `tests/test_openapi_systemone.py` PASS |
| **Level 3 SDK + Middleware + Narrator** | `HER-59` | `deploy/enterprise_kit/sdk/herb_systemone.{py,ts,d.ts,mjs}`, `deploy/enterprise_kit/examples/frontier_router_middleware.{py,mjs}` | Python + `node --test` + `pytest` contract tests covering `narrate_flip` grounding, zero narrator tokens on normal traffic, `invariance_guard` escalation, and `verify_docs_drift.py --strict` |
