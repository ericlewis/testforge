# EG2 Unified Sub-1B Omni — `/v1/systemone` API Compatibility & Rollout Spec

> **Release Gate Status:** **RESEARCH / DEV-ONLY — NO PRODUCTION PROMOTION** (`HER-23` Design & Wire-Contract Spec).  
> **Stealth & Promotion Hold:** Strictly internal to private `ericlewis/testforge`. **Do NOT** promote `google/embeddinggemma-2` (`744M`) to production AWS L4 or public `herb-proxy` / Playground until **all three gates pass**: **`HER-27`** (Stage 2.1 non-regressing training runs) + **`HER-26`** (Cert Suite v2 incl. `>=299` independent absent negatives at `<=1%` FP) + **`HER-16`** (Candle Rust + FA2 + CUDA Graph serving + `HER-28` span/adapter parity).  
> **Canonical Wire Contract:** [openapi_systemone.yaml](openapi_systemone.yaml) (`OpenAPI 3.1.0`) · [api.rs](../deploy/herb_serve_rs/src/api.rs) · **Fleet Routing:** [worker.js](../deploy/cf_proxy/src/worker.js) · [deploy.py](../deploy/hf_endpoint/deploy.py)

---

## 1. Executive Summary & Architectural Scope

Production [deploy.py](../deploy/hf_endpoint/deploy.py) and [cloudflare.config.ts](../deploy/cf_proxy/cloudflare.config.ts) currently maintain **three always-on (`min_replica=1`) AWS `us-east-1` `nvidia-l4 x1` endpoints** (`$0.80/hr` each = **`$2.40/hr`**, `$1,728/mo` base cluster COGS at `720 hrs/mo`):

1. **`herb-150m-rs`** (`ericlewis/herb-150m@33590c4`): text `noul`/`choice`/`score`, `span` (`pii`, `ner`, `evidence`, `hallucination`), `router`, `guardrail_tool`.
2. **`herb-380m-rs`** (`ericlewis/herb-380m@a598544`): frontier text `noul`/`choice`/`score` (`47.92 o1 / 48.64 o4` DI `0.3`, `4.34 ms` live L4 per [HERB_380M_LAUNCH_GUIDE.md](HERB_380M_LAUNCH_GUIDE.md)).
3. **`herb-omni-v3-rs`** (`ericlewis/herb-omni-v3@ec64f90`): EarlyInline vision + audio + cross-reference `box` (`SpatialBoxHeadV3`).

`HerbEmbeddingGemma2` ([herb_embeddinggemma2.py](../src/testforge/modeling/herb_embeddinggemma2.py), wrapping `google/embeddinggemma-2`, **`748.58M` total**: `130M` non-embed 24L bidirectional `H=512` trunk with `5:1` sliding/global RoPE + `167.76M` `gemma4_vision` 16L + `305.61M` `gemma4_audio` 12L Conformer + `HybridSetAttentionHead` + bridge-free `SpatialBoxHeadV3`; `HER-16` M0–M4b `0546590` `85/85` `cargo test --lib` parity complete, dev-only) targets collapsing that 3-endpoint fleet into a unified `nvidia-l4` deployment: a single replica (`$0.80/hr`, `$576/mo`, **`-67%` / `$1,152/mo` saved**) represents a **hypothetical single-replica GPU compute upper bound** pending mixed-workload burst/queue/recovery benchmarks (`HER-16 M5`), while retaining `min_replica=2` for HA / rolling deploys / mixed text+media burst isolation yields **`$1.60/hr` (`$1,152/mo`, `-33%`)** — both preserving **zero breaking wire changes** for existing `/v1/systemone` clients.

### Critical Compatibility & Breaking-Change Risks Surfaced by Code Audit

Auditing [api.rs](../deploy/herb_serve_rs/src/api.rs), [render.rs](../deploy/herb_serve_rs/src/render.rs), [config.rs](../deploy/herb_serve_rs/src/config.rs), [worker.js](../deploy/cf_proxy/src/worker.js), and [herb_embeddinggemma2.py](../src/testforge/modeling/herb_embeddinggemma2.py) surfaced **six concrete risks** that must be engineered away before any cutover:

| # | Breaking-Change / Drift Risk | Verified Root Cause in Codebase | Required Mitigation Before Cutover |
|---|---|---|---|
| **R1** | **`noul` Binary Polarity Inversion (`1 - p`)** | `render.rs:580-583` (`api.rs`) places `["true", "false"]` at indices `[0, 1]` (`noul = probs[0]`), whereas `herb_embeddinggemma2.py:99-103` (`ordered_option_pairs`) emits `["false", "true"]` (`probs[1] = p_true`, verified in `her20_wire_trace.json`). | Serving & GGUF/safetensors export (`HER-16`) MUST resolve `p_true` strictly by key `"true"` (or normalize `noul` option slots to `["true", "false"]`). Never assume index `0 == "true"`. |
| **R2** | **`span` + Gated LoRA (`router`, `guardrail_tool`) Parity Gap** | `HerbEmbeddingGemma2` exposes `decisions`, `box`, and `embed`, with no trained EG2 `SpanHead` or `router`/`guardrail_tool` adapters. `api.rs:1766-1818` returns HTTP `400` when missing, and live `no-store` shadow replay (`4336a3e`, `n=24 core`) proves `herb-150m` (`router`+`span`) cuts wrong actions `20.8% -> 8.3%` (`0` missed-JB, `$1.601/1k` correct workflows) while unadapted zero-shot `herb-380m` incurs `25.0%` false-local-resolve blocks. | Complete `HER-28` (`SpanBilinearHead` + Hybrid Pre-Merged `TaskLoRA` parity) before retiring `herb-150m-rs`, or execute Stage 1 (`-33%` 2-L4 interim: collapse `herb-380m-rs` + `herb-omni-v3-rs`, keep `herb-150m-rs` live until `FULL_3_TO_1_READY`). |
| **R3** | **Hidden Abstention Trap on `box` Confidence** | Stage `2.0a` (`stage2_ab_results.json`) showed raw `p=0.50` gave `full_unified` `83.33% raw_acc50` at `0/30` FP but **`0.00% gated_acc50`** (`100%` abstention, `max pos_conf_prob=0.4902`), while `full_unified_contrastive` had `73.33% raw_acc50` with **`30/30` (`100%`) absent FP**. `BoxAnswer` has `additionalProperties: false` (`type`, `box`, `confidence`). | Freeze Platt/temperature calibration `(cal_a, cal_b)` on disjoint `dev_cal_v2` so `BoxAnswer.confidence == 0.50` sits cleanly at the certified `<= 1%` FP operating point (Sect. 4). Never add undeclared keys to strict `BoxAnswer`. |
| **R4** | **Heterogeneous Audio Batching Limitation** | `herb_embeddinggemma2.py:394` raises `ValueError` if one item in a batch has `audio` and another has `audio=None`. | Candle serving (`HER-16`) MUST replicate `api.rs:1934` grouping by effective `(eff_img_keys, eff_aud_keys)` so mixed multi-question `/v1/systemone` requests never fail in batch assembly. |
| **R5** | **`/health` `prefix_kv` Schema Drift & Semantic Mismatch** | `api.rs:1336-1337` emits `"prefix_kv"` and `"prefix_kv_supported"` on `GET /health`, which strict `HealthResponse` (`additionalProperties: false`) in `openapi_systemone.yaml` on `origin/main` does not yet declare. Also, EG2 trains full-bidirectional attention (`stage2_c_results.json`), incompatible with prefix-isolated KV caching without training support. | Sync `HealthResponse` in OpenAPI 3.1 (via sibling Enterprise Kit schema update) and keep `HERB_PREFIX_KV` **OFF (`false`)** and `prefix_kv_supported: false` on EG2 unless prefix-isolated KV semantics pass zero-drift parity. |
| **R6** | **`512 -> 768` Backbone Projection Jump & `32K` Latency Budget** | `EmbeddingGemma2Model` applies a final `embedding_projection` from `H=512` to `768`. Meanwhile Stage `2.0c` eager PyTorch took `80.68ms` (`2K`) .. `7,314ms` (`32K`), above the `HER-26` `2K <= 40.0ms` L4 SLA. | Candle `HER-16` MUST tap uniform `H=512` `language_model.layers[*]` hidden states (like Python hooks), wire `varlen` FlashAttention-2 + CUDA Graph + FP8, and pass `32K` L4 SLA (`<= 40.0ms @ 2K`, matching `herb-380m` at `256`). |

---

## 2. Full Contract Mapping: 3-Endpoint Fleet -> Unified EG2

### 2.1 Modality, Question Type & Adapter Compatibility Matrix

Every capability exported by [openapi_systemone.yaml](openapi_systemone.yaml) maps cleanly onto a single EG2 server target as follows:

| Contract Surface | `herb-150m-rs` (Current L4) | `herb-380m-rs` (Current L4) | `herb-omni-v3-rs` (Current L4) | Unified EG2 Target (`google/embeddinggemma-2`, `744M`) | Wire-Compatibility Requirement |
|---|---|---|---|---|---|
| **`noul`** (`bool` / binary) | Yes (`["true","false"]`) | Yes (`["true","false"]`) | Yes (`["true","false"]`) | **Yes (`HybridSetAttentionHead`, `cal_a[2], cal_b[2]`)** | Strict `/v1/systemone` returns `{"type":"noul","noul": p_true}` (`p_true` keyed by `"true"`, never positional `idx=0`). |
| **`choice`** (`1..255` keys) | Yes (`orders=1..4`) | Yes (`orders=1..4`) | Yes (`orders=1..4`) | **Yes (`HybridSetAttentionHead`, `cal_a[0], cal_b[0]`)** | Sort option keys canonically; preserve `orders` permutation averaging on `/v1/predict` and `confidence = (max_p - 1/K)/(1 - 1/K)`. |
| **`score`** (`1..10` ordinal) | Yes (`0..N-1` floats) | Yes (`0..N-1` floats) | Yes (`0..N-1` floats) | **Yes (`HybridSetAttentionHead`, `cal_a[1], cal_b[1]`)** | Preserve list order `0..N-1` without sorting (`her20_wire_trace.json` fix kept); return `score = sum(i * p_i)`, `legend`, `probabilities`, `confidence`. |
| **`box`** (2D localization) | HTTP `400` (`box: false`) | HTTP `400` (`box: false`) | Yes (`SpatialBoxHeadV3`) | **Yes (Bridge-Free `SpatialBoxHeadV3` on inline `[boi+1:eoi]`)** | Always dispatch `box` under full-bidirectional attention (per [HERB_OMNI_V3_NO_BRIDGE_SPEC.md](HERB_OMNI_V3_NO_BRIDGE_SPEC.md) `#175`); preserve `select_box_target_and_exemplars` & Platt-calibrated `confidence`. |
| **`span`** (`pii`,`ner`,`evidence`,`hallucination`,`custom`) | Yes (`capabilities.span=true`) | Optional via `adapters/` (`OpenAPI` true) | HTTP `400` (`span: false`) | **Blocked on `HER-28` (`SpanHead` / adapter parity)** | Must support UTF-8 scalar `start`/`end`, `utf16_start`/`utf16_end`, `present_prob`, `target`, `threshold`, `max_spans`, `allow_overlap` before retiring `herb-150m-rs`. |
| **Text + Structured JSON `state`** | Yes (`<=32K`) | Yes (`<=32K`) | Yes (`<=32K`) | **Yes (`262K` RoPE, `5:1` sliding/global)** | Preserve canonical sorted-key compact JSON serialization (`render_value`), `TypeSafe-Danger-Zone-Long-Context: "true"` (`14,336 -> 32,768` tok). |
| **Vision `assets`** (`type: "image"`) | Auto-routed to Omni (`400` direct) | Auto-routed to Omni (`400` direct) | Yes (`SigLIP2-NaFlex`, 64/144 tok) | **Yes (`gemma4_vision` `167M`, inline `[boi..eoi]`)** | Preserve object-map `assets`, `data_base64`/`base64`/`b64`/`part`, `high_res`, `max_patches`, `TypeSafe-Danger-Zone-Images: "true"`, `<asset_key>` & backtick routing. |
| **Audio `assets`** (`type: "audio"`) | Auto-routed to Omni (`400` direct) | Auto-routed to Omni (`400` direct) | Yes (`Dasheng-Base`) | **Yes (`gemma4_audio` `305M`, `<\|audio\|>` span)** | Support `data_base64`/`base64`/`b64`/`part`/`array` + `sampling_rate` (`16 kHz` resample); group heterogeneous batches in Rust. |
| **Adapters** (`router`, `guardrail_tool`) | Pre-merged on `herb-150m-rs` | Optional via flags | HTTP `400` | **Blocked on `HER-28` parity** | Accept top-level & per-question `adapter` without HTTP `400` regression before retiring `herb-150m-rs`. |
| **`usage` Schema** | `{"input_tokens": N}` only | `{"input_tokens": N}` only | `{"input_tokens": N}` only | **Strictly `{"input_tokens": N}` only** | Zero autoregressive output tokens (`Usage` sets `additionalProperties: false`). |

### 2.2 HTTP Headers, Endpoints & Caching Wire Contract

All routes (`GET /health`, `GET /v1/models`, `POST /v1/systemone`, `POST /v1/predict`, plus legacy `/`, `/v1/decide`, `/v1/choose`, `/v1/verify`, `/v1/score`, `/v1/ask_many`, `/v1/decide_batch` in `api.rs:3024-3035`) remain unchanged:

- **Request Headers Honored Identically:**
  - `Authorization: Bearer <token>` (when `HERB_API_KEYS` configured)
  - `Content-Encoding: zstd` / `x-zstd` (decompressed up to `50 MiB`) and `multipart/form-data` (`request` + binary media parts)
  - `TypeSafe-Danger-Zone-Images: "true"`, `TypeSafe-Danger-Zone-Audio: "true"`, `TypeSafe-Danger-Zone-Long-Context: "true"` (strict `api.rs:1720-1747` returns `422 literal_error` if any non-`"true"` value is sent)
  - `X-Herb-Model` (edge routing hint)
  - `Cache-Control: no-store` (`worker.js:317` bypasses both edge cache reads and writes)
- **Response Headers Emitted Identically:**
  - `Server-Timing`: `parse;dur=..., decode;dur=..., media_pre;dur=..., media_enc;dur=..., queue;dur=..., infer;dur=..., total;dur=...` (2 decimal places matching OpenAPI regex)
  - `X-Herb-Truncated`: `"true"` or `"false"`
  - `X-Herb-Max-Seq-Len`: effective token limit (`14336` standard or `32768` with `TypeSafe-Danger-Zone-Long-Context: true`)
  - `X-Herb-Dropped-State-Tokens`: non-negative integer (`0` when untruncated)
  - Edge proxy headers: `X-Herb-Upstream`, `X-Herb-Upstream-Ms`, `X-Herb-Cache` (`HIT` / `MISS` / `BYPASS` / `PASS` / `SKIP`), `X-Herb-Cache-Key` (first `16` hex chars of SHA-256 over `keyPayload = {v: cacheVersion, u: selected.target, p: pathname, q: search, lc, img, aud, body: canonicalize(parsed)}`)
- **Edge Proxy Bypass & Streaming Cutover Findings (`worker.js` Line-by-Line Audit):**
  - `GET /health` always bypasses edge caching (`passthrough(..., cacheLabel: "BYPASS", forceNoStore: true)`); `POST /v1/systemone` with `Cache-Control: no-store` triggers `noStore=true, bypassRead=true` (`X-Herb-Cache: BYPASS`, skipping both cache read and `cache.put`) — mandatory for all dark shadow replay and canary traffic because `Authorization` tokens are intentionally omitted from `keyPayload`.
  - Payloads with `Content-Encoding: zstd` / `> 20 MiB` JSON (`worker.js:778-795`) or `> 512 KiB` JSON (`838-850`) or `multipart/form-data` (`888-954`) stream via `X-Herb-Cache: PASS`. Crucially, on `zstd` or `> 20 MiB` JSON without `X-Herb-Model: herb-omni-v3`, `hasMultimodalHeaders(request.headers)` routes to `OMNI_UPSTREAM_URL` (`herb-omni`) without rewriting `model` in the compressed stream (`body: request.body`), making full legacy `HERB_MODEL_ALIASES` acceptance inside EG2 `ModelCatalog` mandatory to prevent HTTP `400`.
- **`/health` (`HERB_PREFIX_KV` Default OFF):**
  - `api.rs:1327-1339` returns `status`, `device`, `backend: "rust-candle"`, `model`, `capabilities` (all `6` bools incl. `guardrail_tool`), `cuda_graph`, `native_fp8`, `prefix_kv` (`false` by default unless `HERB_PREFIX_KV=true`), and `prefix_kv_supported`.
  - **OpenAPI Sync:** `HealthResponse` on `origin/main` omitted `prefix_kv`/`prefix_kv_supported` and `ModelCapabilities.required` omitted `guardrail_tool`; remediated on `gtm/enterprise-kit-hardening` alongside `XHerbCache` (`PASS`/`SKIP`) and `X-Herb-Cache-Key`. On EG2, `HERB_PREFIX_KV` MUST stay `false` and `prefix_kv_supported: false` unless prefix-isolated attention is validated.

---

## 3. Model Alias Routing & Catalog Compatibility

In [api.rs](../deploy/herb_serve_rs/src/api.rs) (`line 1757`), strict `POST /v1/systemone` rejects any `model` string outside `ModelCatalog::is_accepted` with HTTP `400`, and returns `state.engine.catalog.model_name` in `SystemOneResponse.model`. At the Cloudflare edge ([worker.js](../deploy/cf_proxy/src/worker.js)), `resolveUpstream` + `rewrittenUpstreamModel` map aliases before forwarding, while self-hosted VPC callers hit `herb-serve` directly with original `model` strings.

Therefore, unified EG2 MUST preserve **100% alias acceptance** both in `ModelCatalog` (`HERB_MODEL_ALIASES` / `config.rs`) and in `worker.js` + `/v1/models`:

<!-- contract-fixture: AliasRoutingMap id=eg2_alias_map -->
```json
{
  "canonical_eg2_id": "herb-eg2-omni",
  "deprecated_public_aliases_preserved": [
    "herb-150m",
    "herb-latest",
    "jev",
    "jev-latest",
    "herb-380m",
    "herb-380m-latest",
    "ericlewis/herb-380m",
    "herb-omni",
    "herb-omni-340m",
    "herb-omni-340M",
    "herb-omni-latest",
    "ericlewis/herb-omni",
    "herb-omni-v3",
    "herb-omni-v3-latest",
    "ericlewis/herb-omni-v3",
    "herb-240m-vl",
    "herb-vl-latest",
    "ericlewis/herb-240m-vl"
  ],
  "additive_eg2_aliases_post_cert_only": [
    "herb-eg2",
    "herb-eg2-omni",
    "herb-eg2-latest",
    "ericlewis/herb-eg2-omni"
  ],
  "response_model_field_policy": "Edge proxy rewrites deprecated model names in request body or forwards X-Herb-Model so direct-VPC callers receive 200 OK; SystemOneResponse.model echoes active catalog name while clients only assert string type (never hardcode != legacy name unless opting in).",
  "edge_cache_key_note": "worker.js keys SHA-256 cache entries on selected.target (`u`); unifying upstream requires bumping CACHE_VERSION in cloudflare.config.ts."
}
```

> **Zero-Breakage Client Rule & Edge Cache Isolation:** Never break direct-VPC callers (no `herb-proxy`) that send `"model": "herb-150m"`, `"model": "herb-380m"`, or `"model": "herb-omni-v3"` directly to `http://localhost:8000/v1/systemone` ([openapi_systemone.yaml](openapi_systemone.yaml) local server). All legacy aliases MUST stay in `ModelCatalog.accepted_names` (`HERB_MODEL_ALIASES`), and `CACHE_VERSION` in [cloudflare.config.ts](../deploy/cf_proxy/cloudflare.config.ts) MUST bump on every upstream endpoint flip (since `worker.js` keys `__herb_cache/systemone/<hash>` on `selected.target` `u` and `__herb_cache/models/<cacheVersion>` rather than endpoint URL).

---

## 4. Mandatory `box` Operating-Point & Calibration Contract

### 4.1 Empirical Rationale (Stage `2.0a` Hidden Abstention Trap)

Archived Stage `2.0a` measurements (`~/bucket/research/embeddinggemma2_omni_v2/stage_2_0/stage2_ab_results.json` and `cert_suite_v2_and_rfc.json`) proved that evaluating `SpatialBoxHeadV3` at raw `p = sigmoid(conf_logit) = 0.50` or quoting geometry-only `Acc@50` alone is scientifically invalid and operationally dangerous:

| Arm (Stage `2.0a`, `SEALED150`: `120` pos / `30` neg) | AUROC (Pos vs Neg) | Geometry-Only `raw_acc50` | Uncalibrated `p=0.50` (`gated_acc50` / `absent_fp`) | Disjoint Dev-Frozen Calibration (`dev_cal_v2`) | Frozen Transfer Result on `SEALED150` |
|---|---|---|---|---|---|
| **`full_unified` (Arm 2)** | **`0.92639`** | `83.33%` (`88.33%` pt, `0.5945` mIoU) | **`0.00%` `gated_acc50`** at `0/30` FP (`100%` abstention; max `pos_conf_prob=0.4902`) | Platt scaling (`ECE 0.46166 -> 0.03901`, `Brier 0.28588 -> 0.05558`) | Calibration cleanly separates scores, requires dev-frozen operating point to unlock recall |
| **`full_unified_contrastive` (Arm 3)** | `0.80278` (degraded) | `73.33%` | `73.33%` `gated_acc50` ONLY at **`30/30` (`100%`) absent FP** | Platt + frozen `tau` (`0/30` on `dev_cal_v2`, cal prob `0.96013`) | Collapses to **`19.17%` `gated_acc50`** at `1/30` (`3.33%`) absent FP (`78.33%` pos abstain) |

### 4.2 Serving & Certification Rules for `type: "box"`

1. **Separate Geometry from Paired Operating Points:** Every EG2 evaluation and release card MUST report geometry-only `(raw_acc50, raw_point_acc, raw_miou)` **separately** from dev-frozen paired `(gated_acc50, absent_fp k/N, pos_abstain_rate, Clopper-Pearson 95% upper bound)`.
2. **Never Promote on Raw `p=0.50` or Uncalibrated Logits:** `SpatialBoxHeadV3` emits raw `conf_logit`; serving MUST apply frozen disjoint-dev affine/Platt calibration (`calibrated_logit = a * conf_logit + b`, `BoxAnswer.confidence = sigmoid(calibrated_logit)`) so the canonical client abstention threshold (`confidence >= 0.50`) corresponds directly to the certified operating point.
3. **Wire Schema Stability (`BoxAnswer`):** Strict `/v1/systemone` `BoxAnswer` (`additionalProperties: false`) emits ONLY `{"type": "box", "box": {"top", "bottom", "left", "right"}, "confidence": <float in [0,1]>}`. Abstention gates live in calibrated `confidence` (clients check `confidence < threshold` rather than expecting an undocumented `"abstained"` boolean key that would break strict OpenAPI clients).
4. **Minimum Independent Negative Panel (`HER-26`):** Phase 1 `SEALED150` (`n=30` negatives) can only certify a `9.50%` 95% Clopper-Pearson upper bound even at `0/30` FP. Promotion REQUIRES Cert Suite v2 (`>= 299` independent absent scene families — e.g. `0/320` yields **`0.93% <= 1.0%`** one-sided 95% upper bound; `<= 1` error requires `n >= 473`).

---

## 5. Schema-Validated Compatibility Payloads

Every payload below conforms strictly to existing OpenAPI 3.1 schemas in [openapi_systemone.yaml](openapi_systemone.yaml) (`SystemOneRequest`, `SystemOneResponse`, `HealthResponse`) and is verified automatically in [test_eg2_api_compat_spec.py](../tests/test_eg2_api_compat_spec.py).

### 5.1 Health Discovery (Target Post-Certification Shape)

*(Note: on `origin/main`, `HealthResponse` omits `prefix_kv` and `prefix_kv_supported`; this fixture reflects the strict OpenAPI schema on `origin/main` while runtime also emits `"prefix_kv": false` and `"prefix_kv_supported": false` until prefix-isolated KV is validated for EG2.)*

<!-- contract-fixture: HealthResponse id=eg2_health_strict -->
```json
{
  "status": "ok",
  "device": "cuda:0",
  "backend": "rust-candle",
  "model": "herb-omni-v3",
  "cuda_graph": true,
  "native_fp8": true,
  "capabilities": {
    "vision": true,
    "audio": true,
    "box": true,
    "span": true,
    "router": true,
    "guardrail_tool": true
  }
}
```

### 5.2 Drop-In Text Routing & Decision Compatibility (`model: "herb-380m"` -> Unified EG2)

<!-- contract-fixture: SystemOneRequest id=eg2_text_dropin_req -->
```json
{
  "model": "herb-380m",
  "adapter": "router",
  "state": {
    "ticket": "SSO login returns HTTP 500 error for all enterprise users after SAML certificate rotation.",
    "plan": "enterprise"
  },
  "questions": {
    "is_outage": {
      "type": "noul",
      "instructions": "Does this describe a login or authentication failure?",
      "criteria": {
        "true": "Authentication, SSO, SAML, or identity outage",
        "false": "Unrelated request"
      }
    },
    "team": {
      "type": "choice",
      "instructions": "Which engineering team should own this ticket?",
      "criteria": {
        "auth": "Authentication, SSO, SAML, or identity",
        "billing": "Invoices, subscriptions, or payments",
        "search": "Indexing or search relevance"
      }
    },
    "severity": {
      "type": "score",
      "instructions": "Rate outage severity.",
      "criteria": [
        "Low impact",
        "Single-user degradation",
        "Enterprise-wide outage"
      ]
    }
  }
}
```

<!-- contract-fixture: SystemOneResponse id=eg2_text_dropin_resp -->
```json
{
  "model": "herb-380m",
  "answers": {
    "is_outage": {
      "type": "noul",
      "noul": 0.9882
    },
    "team": {
      "type": "choice",
      "choice": "auth",
      "confidence": 0.9715,
      "probabilities": {
        "auth": 0.981,
        "billing": 0.011,
        "search": 0.008
      }
    },
    "severity": {
      "type": "score",
      "score": 1.94,
      "confidence": 0.94,
      "legend": {
        "0": "Low impact",
        "1": "Single-user degradation",
        "2": "Enterprise-wide outage"
      },
      "probabilities": {
        "0": 0.01,
        "1": 0.04,
        "2": 0.95
      }
    }
  },
  "usage": {
    "input_tokens": 96
  }
}
```

### 5.3 Unified Vision + Audio + Calibrated Cross-Ref `box` Compatibility (`model: "herb-omni-v3"`)

<!-- contract-fixture: SystemOneRequest id=eg2_omni_crossref_req -->
```json
{
  "model": "herb-omni-v3",
  "assets": {
    "scene": {
      "type": "image",
      "format": "png",
      "data_base64": "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg=="
    },
    "exemplar": {
      "type": "image",
      "format": "png",
      "data_base64": "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg=="
    },
    "operator_note": {
      "type": "audio",
      "sampling_rate": 16000,
      "array": [0.0, 0.01, -0.01, 0.0]
    }
  },
  "state": {
    "scene_photo": "<scene>",
    "reference_crop": "<exemplar>",
    "clip": "<operator_note>"
  },
  "questions": {
    "target_present": {
      "type": "noul",
      "instructions": "Does the object matching `reference_crop` appear inside `scene_photo`, considering `clip`?"
    },
    "target_box": {
      "type": "box",
      "instructions": "Locate the object matching `reference_crop` inside `scene_photo`."
    }
  },
  "high_res": true
}
```

<!-- contract-fixture: SystemOneResponse id=eg2_omni_crossref_resp -->
```json
{
  "model": "herb-omni-v3",
  "answers": {
    "target_present": {
      "type": "noul",
      "noul": 0.9461
    },
    "target_box": {
      "type": "box",
      "box": {
        "top": 0.14,
        "bottom": 0.68,
        "left": 0.24,
        "right": 0.76
      },
      "confidence": 0.9148
    }
  },
  "usage": {
    "input_tokens": 256
  }
}
```

### 5.4 Span Parity Target Contract (`model: "herb-150m"` — Requires `HER-28` Before `150M` Retirement)

<!-- contract-fixture: SystemOneRequest id=eg2_span_target_req -->
```json
{
  "model": "herb-150m",
  "state": {
    "claim": "Contact Maya Lin at maya.lin@acme.io for refunds."
  },
  "questions": {
    "pii_guard": {
      "type": "span",
      "mode": "pii",
      "target": "claim",
      "instructions": "Locate personally identifiable information (names and emails).",
      "labels": {
        "person": "Personal names",
        "email": "Email addresses"
      },
      "threshold": 0.45,
      "max_spans": 24,
      "allow_overlap": false
    }
  }
}
```

<!-- contract-fixture: SystemOneResponse id=eg2_span_target_resp -->
```json
{
  "model": "herb-150m",
  "answers": {
    "pii_guard": {
      "type": "span",
      "mode": "pii",
      "target": "claim",
      "target_char_len": 49,
      "present_prob": 0.9852,
      "spans": [
        {
          "text": "Maya Lin",
          "start": 8,
          "end": 16,
          "label": "person",
          "confidence": 0.9512,
          "label_probabilities": {
            "person": 0.9512,
            "email": 0.0488
          }
        },
        {
          "text": "maya.lin@acme.io",
          "start": 20,
          "end": 36,
          "label": "email",
          "confidence": 0.9931,
          "label_probabilities": {
            "email": 0.9931,
            "person": 0.0069
          }
        }
      ]
    }
  },
  "usage": {
    "input_tokens": 84
  }
}
```

---

## 6. Single-L4 Economics, Staged Rollout & Instant Rollback

### 6.1 GPU Fleet Economics (`nvidia-l4`, `aws/us-east-1`, Hypothetical Upper Bound vs. HA)

Per [HERB_T4_VS_L4_COGS_ANALYSIS.md](HERB_T4_VS_L4_COGS_ANALYSIS.md), `nvidia-t4` (`$0.50/hr`) was definitively ruled **`NO-GO`** due to `>=2.84x` worse `$/1M req` and absence of `sm_80+` varlen FlashAttention-2. Therefore unified EG2 remains locked on **`nvidia-l4` (`24 GB`, `$0.80/hr`)**, where `748.58M` (`1,435.84 MiB` BF16+F32 weights, `4.49 GiB` base resident VRAM; `~4.9–5.2 GiB` with `HER-28` adapters prior to concurrent batching) fits comfortably on a `24 GiB` L4:

| Cluster Topology | Endpoints / Replicas | Hourly COGS | Monthly COGS (`720h`) | Savings vs Current 3-L4 | Prerequisite Gate & Policy Caveat |
|---|---|---:|---:|---:|---|
| **Current Steady-State (3 L4)** | `herb-150m-rs` + `herb-380m-rs` + `herb-omni-v3-rs` (`min_replica=1`) | `$2.40 / hr` | `$1,728 / mo` | baseline | Live production |
| **Interim Stage 1 / Unified HA (`min_replica=2`)** | `herb-150m-rs` + EG2 (`380m`+`omni-v3`), OR **Unified EG2 (`2×` L4 HA)** | `$1.60 / hr` | `$1,152 / mo` | **`-33%`** (`$576/mo`) | **HA retention triggers:** retain `min_replica=2` if zero-downtime rolling deploys, tail-latency isolation, or mixed text+media burst `p95` requires 2 replicas. |
| **Hypothetical Single-Replica Ceiling (1 L4)** | **Single Unified EG2 Endpoint (`min_replica=1`)** | **`$0.80 / hr`** | **`$576 / mo`** | **`-67%` (`$1,152/mo`)** | **Hypothetical compute upper bound only:** requires `HER-27` (lean `2A/2C/2D`; Arm `2B` held `STOP_NO_GO`), `HER-26` `FULL_GO_ZERO_OVERLAP`, `HER-16 M5` mixed-workload burst/recovery L4 bench, & **`HER-28`** (`4336a3e`). |

### 6.2 Promotion-Gated Rollout Sequence (All Steps Blocked Until Sign-Off)

1. **Stage 0 — Offline Gate Verification (`$0` / Existing Receipts):** Verify `HER-27` non-regression, `HER-26` Cert Suite v2 (`0/320` -> `<=0.93%` absent FP upper bound, `32K >= 95%`, `2K <= 40.0ms`), `HER-16` Candle Rust parity (`max_abs_diff <= 0.01`, exact `"true"` `noul` polarity, heterogeneous audio batching), and `HER-28` (`span` + `router` + `guardrail_tool` if executing 3 -> 1 directly).
2. **Stage 1 — Dark Shadow Replay (`0%` user impact):** Provision `herb-eg2-omni-rs` staging L4 (`CACHE_CONTROL: no-store`); asynchronously mirror sampled `/v1/systemone` traffic from `herb-proxy` (`ctx.waitUntil`) and compare `noul`/`choice`/`score`/`box`/`span` answers, `X-Herb-*` headers, `usage` (`input_tokens` only), and `Server-Timing` p50/p95 against live `herb-150m-rs`, `herb-380m-rs`, and `herb-omni-v3-rs`.
3. **Stage 2 — Canary Split (`5% -> 25% -> 100%`):** Route flagged canary traffic (`X-Herb-Model: herb-eg2-omni` and sampled default traffic) while keeping all three steady-state `rust-sha-b016597` / `herb-sha-d045139` L4 endpoints warm (`min_replica=1`) for zero-downtime fallback. Hold `24h` at `100%` error-free before scaling down retired endpoints.

### 6.3 Instant Zero-Downtime Rollback

If error rate (`5xx` / `4xx`), `box` absent FP, `noul` polarity parity, `p95` latency, or calibration ECE breaches SLA:

1. Restore `UPSTREAM_URL`, `OMNI_UPSTREAM_URL`, `HERB_380M_ENDPOINT_URL`, and `HERB_OMNI_V3_ENDPOINT_URL` in [cloudflare.config.ts](../deploy/cf_proxy/cloudflare.config.ts) (pinned under `placement: { mode: "targeted", region: "aws:us-east-1" }`) back to the three steady-state endpoints (`herb-150m-rs`, `herb-380m-rs`, `herb-omni-v3-rs` on `rust-sha-b016597` / `herb-sha-d045139`).
2. Bump `CACHE_VERSION` in [cloudflare.config.ts](../deploy/cf_proxy/cloudflare.config.ts) (`vars.CACHE_VERSION`) so Cloudflare Cache API immediately invalidates **both** `__herb_cache/systemone/<sha256>` (keyed on `{v: cacheVersion, u: selected.target, ...}`) and `__herb_cache/models/<cacheVersion>` (`CACHE_TTL_SECONDS="86400"`, `MODELS_CACHE_TTL_SECONDS=300`).
3. Deploy `herb-proxy` (`<30s` global edge propagation via `cf`) and re-run `scripts/verify_live_products.py --require-span --require-router --require-380m --json`.
