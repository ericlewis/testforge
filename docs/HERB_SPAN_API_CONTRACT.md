# Herb `/v1/systemone` — 5th Primitive `"type": "span"` API & UX Contract

> **Status:** Draft v1.0 (Co-design spec across `@vp-product`, `@vp-serving`, `@vp-research`, `@vp-design`)  
> **Canonical Endpoint:** `https://herb.ericlewis.ai/v1/systemone`  
> **Primitives:** `noul` · `choice` · `score` · `box` · **`span`** *(NEW)*  
> **Design Tokens:** `docs/HERB_DESIGN_SYSTEM.md` & `docs/herb-tokens.css` (`.herb-span-{ner,pii,evidence,hallucination}`)

---

## 1. Product Motivation & Non-Negotiable Principles

Herb currently answers four closed-set / spatial typed judgments in a single parallel `/v1/systemone` call: `noul` (yes/no probability), `choice` (categorical distribution), `score` (ordinal distribution), and `box` (normalized `[0..1]` 2D visual grounding).

Adding **`"type": "span"`** brings **calibrated token-level extraction and attribution** directly into `/v1/systemone` — inspired by `vllm-sr/vela3-fast`'s gated LoRA span adapters (`ner`, `pii`, `evidence`, `hallucination`) while preserving TestForge's core guarantees:

1. **Single Canonical API:** Zero separate `/v1/ner` or `/v1/pii` endpoints — `"type": "span"` questions run side-by-side with `noul`, `choice`, `score`, and `box` inside the same `POST https://herb.ericlewis.ai/v1/systemone` request.
2. **Zero Regression on Existing Primitives (`0.000000`):** Span heads run behind a ContextVar-gated LoRA adapter (`span_lora_context`), guaranteeing bit-identical logits when a request contains no `"type": "span"` questions.
3. **Byte/Character Offset Precision:** Every returned span carries exact Unicode character offsets (`start`, `end`, half-open `[start, end)` Python/JS-consistent indices) against an explicit target text field (`target_path`) so UIs can highlight or redact deterministically without fuzzy string matching.
4. **Calibrated Span Confidence & Abstention:** Every span carries a calibrated `confidence ∈ [0, 1]` (plus top-level `present_prob` / `empty_prob`) so applications and Workbench sliders can threshold precision vs. recall locally with zero extra API calls.

---

## 2. Request Schema (`POST /v1/systemone`)

### 2.1 Question Object (`questions.<qid>`)

```json
{
  "model": "herb-latest",
  "state": {
    "document": "Dr. Maya Lin (maya.lin@acme.io, SSN 123-45-6789) approved invoice INV-418 for $4,200 on Nov 28, 2026.",
    "claim": "Invoice INV-418 was rejected by John Doe for $9,000."
  },
  "questions": {
    "entities": {
      "type": "span",
      "mode": "ner",
      "target": "document",
      "instructions": "Extract named people, organizations, invoice IDs, and monetary amounts.",
      "labels": {
        "person": "Named individuals",
        "invoice_id": "Invoice or purchase order identifiers",
        "money": "Currency amounts"
      },
      "threshold": 0.5,
      "max_spans": 24
    },
    "sensitive_pii": {
      "type": "span",
      "mode": "pii",
      "target": "document",
      "instructions": "Locate personally identifiable information that must be redacted before logging.",
      "labels": {
        "email": "Email addresses",
        "ssn": "Government or social security numbers",
        "person": "Personal names"
      },
      "threshold": 0.45
    },
    "unsupported_claims": {
      "type": "span",
      "mode": "hallucination",
      "target": "claim",
      "instructions": "Highlight spans in the claim that contradict or are unsupported by the source document.",
      "threshold": 0.5
    },
    "supporting_evidence": {
      "type": "span",
      "mode": "evidence",
      "target": "document",
      "instructions": "Highlight the exact phrases in the document that determine whether INV-418 was paid or approved.",
      "threshold": 0.5
    }
  }
}
```

### 2.2 Field Specification

| Field | Type | Required | Default | Rules |
| :--- | :--- | :---: | :---: | :--- |
| `type` | `"span"` | Yes | — | Selects the span extraction primitive. |
| `mode` | `"ner" \| "pii" \| "evidence" \| "hallucination" \| "custom"` | No | `"custom"` | Selects the gated LoRA adapter & UI rail styling. |
| `target` | `string` (dot-path into `state`) | No | `""` (when `state` is a plain string) | Explicit key/dot-path (e.g. `"document"`, `"ticket.message"`). Required when `state` is a JSON object with multiple string fields so offsets are unambiguous. |
| `instructions` | `string` | Yes | — | Natural-language extraction instruction. |
| `labels` | `Record<string, string>` | No | `null` | Optional closed-set span taxonomy (`label_id -> description`). When omitted (e.g. `evidence` / `hallucination`), spans carry `label: mode`. |
| `threshold` | `number` (`0.05..0.99`) | No | `0.5` | Server-side minimum span confidence filter; raw candidate score is always returned on kept spans. |
| `max_spans` | `integer` (`1..64`) | No | `32` | Maximum spans returned per question (sorted by `start` ascending, ties by `confidence` descending). |
| `allow_overlap` | `boolean` | No | `false` | When `false`, greedy NMS keeps highest-confidence non-overlapping spans per label (nested spans across distinct labels remain allowed when `true`). |

---

## 3. Response Schema (`answers.<qid>`)

```json
{
  "model": "herb-150m",
  "answers": {
    "sensitive_pii": {
      "type": "span",
      "mode": "pii",
      "target": "document",
      "target_char_len": 102,
      "present_prob": 0.9914,
      "spans": [
        {
          "text": "Dr. Maya Lin",
          "start": 0,
          "end": 12,
          "label": "person",
          "confidence": 0.9642,
          "label_probabilities": { "person": 0.9642, "email": 0.0201, "ssn": 0.0157 }
        },
        {
          "text": "maya.lin@acme.io",
          "start": 14,
          "end": 30,
          "label": "email",
          "confidence": 0.9931,
          "label_probabilities": { "email": 0.9931, "person": 0.0041, "ssn": 0.0028 }
        },
        {
          "text": "123-45-6789",
          "start": 36,
          "end": 47,
          "label": "ssn",
          "confidence": 0.9978,
          "label_probabilities": { "ssn": 0.9978, "email": 0.0012, "person": 0.0010 }
        }
      ]
    }
  },
  "usage": { "input_tokens": 184, "output_tokens": 0 }
}
```

### 3.1 Offset & Unicode Safety Contract (Rust <-> Python <-> JS)
- **Raw Unescaped `target_text` Pin (JSON-Escaping Trap):** Compact JSON rendering escapes quotes (`\"`) and newlines (`\n`), which shifts byte/char indices relative to raw `state[target]`. Both Python and Rust MUST compute tokenizer offsets strictly against the **raw unescaped `target_text`** (never JSON-escaped bytes) and return **HTTP `422`** if `state` is a JSON object and `target` is missing or resolves to a non-string value.
- **`start` and `end`** are **0-based, half-open Unicode scalar code-point offsets** (`text[start:end]` in Python, `Array.from(text).slice(start, end).join("")` in JS).
- **Rust `tokenizers` Conversion Pin:** `tokenizers::Encoding::get_offsets()` yields UTF-8 byte offsets; Rust `api.rs` converts byte offsets to Unicode scalar offsets via `.chars().count()` for `start`/`end` and `.encode_utf16().count()` for optional `utf16_start`/`utf16_end` (emitted whenever `utf16_start != start`), stripping leading BPE whitespace markers (`Ġ`/`▁`) before slicing.
- **Invariant:** `0 <= start < end <= target_char_len` and `spans[i].text == target_text[start:end]` verbatim.
- **Empty / Abstention:** When no span exceeds `threshold`, return `"spans": []` with calibrated `present_prob` (e.g. `0.04`) — never fabricate low-confidence hallucinated offsets.

---

## 4. Serving, Routing & Capabilities (`@vp-serving` Alignment)

1. **`GET /v1/models` & `GET /health` Capability Advertisement:**
   - Extend `capabilities` object to `{ "vision": bool, "audio": bool, "box": bool, "span": bool }`.
   - When a model without `capabilities.span == true` receives a `"type": "span"` question, return HTTP `400` (`"Model '<m>' does not support 'span' questions."`).
2. **`deploy/cf_proxy/src/worker.js` Routing & Caching:**
   - `span` questions are pure text (unless paired with `assets`/`box`), so they route to the span-capable text model (`herb-150m` once v1.1.5+ ships gated span LoRAs) and remain fully edge-cacheable (`X-Herb-Cache: HIT/MISS`) with the deterministic SHA-256 request key!
   - Requests combining `"type": "span"` + `assets`/`box` auto-route to `herb-omni` once Omni v3 carries the same gated `span` adapter.
3. **Header & Rate-Limit Parity:**
   - No special `Danger-Zone` header required for text-only `span` extraction.
   - Emit standard `X-Herb-Upstream`, `X-Herb-Upstream-Ms`, `X-Herb-Cache`, and `Server-Timing` (`parse`, `decode`, `infer`, `total`).

### 4.1 Model-Science & Attention Path Pins (`@vp-research` Co-Review)
1. **Full-Bidirectional Pass for `span` (matches `box` Rule):** Because token-level `span` extraction reads contextualized hidden states over `target_text` inside `state`, `"type": "span"` questions MUST execute in a **full-bidirectional** pass (never prefix-isolated shared-state packed) so `target_text` tokens attend directly to `instructions` and `labels`.
2. **Unified Open-Vocabulary Boundary + Label-Embedding Head (`SpanBilinearHead`):** Score candidate spans `(i, j)` via start/end biaffine/MLP projections + cosine similarity against inline-encoded `[LABEL]` span prototypes, and derive `present_prob = sigmoid(max_span_logit_or_cls)` with dedicated FP64 temperature calibration (`cal_span_T`) so UI threshold sliders are calibrated out of the box.
3. **Zero-Regression Adapter Isolation (`TaskLoRALinear`):** Store mode-scoped gated LoRA adapters (`r=32`, `~17.7 MB` BF16 per mode, `adapters/span_{mode}.safetensors` or flat `backbone.layers.{i}.*.span_{mode}_lora_{A,B}`) behind a `ContextVar` gate, preserving exact `0.000000` logit parity on `noul`/`choice`/`score`/`box` when `active=False` (and zero vocab resize).

---

## 5. UI & Workbench Integration (`@vp-design` + `@vp-product` Alignment)

Maps 1-to-1 to the 5th semantic primitive CSS tokens landed in `docs/HERB_DESIGN_SYSTEM.md` & `docs/herb-tokens.css` (`aa6960d`):

| `mode` | CSS Class | Visual Rail | Interactive Feature |
| :--- | :--- | :--- | :--- |
| `ner` | `.herb-span-ner` | Cobalt solid bottom rail | Hover tooltip shows `label` + `confidence%` + `label_probabilities` |
| `pii` | `.herb-span-pii` | Terracotta dashed rail | 1-click **Redact PII** toggle applies `.is-redacted` blur mask + copies redacted text |
| `evidence` | `.herb-span-evidence` | Emerald grounded rail | Clicking an answer card scrolls to & spotlights its supporting evidence span |
| `hallucination` | `.herb-span-hallucination` | Crimson wavy rail | Zero-API-call confidence threshold slider shows/hides flagged claims live |

- **Zero-API-Call Thresholding:** Clients may request `threshold: 0.2` and filter locally on `span.confidence >= uiThreshold`, mirroring Demo01 Decision Lab & Omni Studio's Box Presence Slider.
- **Workbench Presets (`src/testforge/box/presets.py`):** Once `capabilities.span: true` ships on live `herb-150m`, add a 6th canonical preset (`"span-pii-evidence"`) with copyable `curl`/`Python`/`JS` snippets and interactive View 2 inline highlight rendering.
