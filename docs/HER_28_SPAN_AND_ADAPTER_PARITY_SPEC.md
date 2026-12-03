# HER-28: EG2 `span` + `router` / `guardrail_tool` Adapter Parity & `herb-150m-rs` Retirement Spec

> **Status:** **DEV-ONLY / PRE-TRAINING SPEC (`HER-28` Parity Gate)** — Zero production rollout or weight changes. Required to unlock **Stage 2 consolidation (`3 -> 1` AWS L4: `$2.40/hr -> $0.80/hr`, `-67%` COGS, `$1,152/mo` saved)** by retiring `herb-150m-rs` safely without breaking existing `span`, `router`, or `guardrail_tool` clients.  
> **Related Contracts:** [HERB_SPAN_API_CONTRACT.md](HERB_SPAN_API_CONTRACT.md) · [openapi_systemone.yaml](openapi_systemone.yaml) · [api.rs](../deploy/herb_serve_rs/src/api.rs) · [span_head.rs](../deploy/herb_serve_rs/src/model/span_head.rs) · [span_head.py](../src/testforge/modeling/span_head.py) · [herb_embeddinggemma2.py](../src/testforge/modeling/herb_embeddinggemma2.py)

---

## 1. Executive Summary & Role in `3 -> 1` L4 Consolidation

While `HER-16` + `HER-23` cover `noul`, `choice`, `score`, multimodal `vision`/`audio`, and `box` (`SpatialBoxHeadV3`), `HerbEmbeddingGemma2` (`google/embeddinggemma-2`, `744M`: `24L H=512` `5:1` sliding/full trunk + `167.8M` vision + `305.6M` audio) currently omits:

1. **Token-level extraction (`"type": "span"` across `pii`, `ner`, `evidence`, `hallucination`, `custom`):** served live on `herb-150m-rs` via `TaskLoRALinear` + `SpanBilinearHead`.
2. **Domain-specialized gated `TaskLoRA` adapters (`adapter: "router"` and `adapter: "guardrail_tool"`):** served live on `herb-150m-rs` with `0.000000` off-adapter diff.

Until `HER-28` lands parity and passes the `eval_eg2_api_parity.py` **`FULL_3_TO_1_READY`** gate, Stage 1 consolidation keeps `herb-150m-rs` alongside EG2 (`-33%` COGS, `$1.60/hr`); passing `HER-28` unlocks Stage 2 full retirement (`$0.80/hr`, **`-67%` COGS** — a hypothetical single-replica compute upper bound pending mixed concurrency/HA `min_replica=2` policy).

### 1.1 Empirical Motivation: Live Shadow Replay (`4336a3e`, `no-store`)

Live read-only shadow replay across `n=24` paired `core` routing/guardrail workflows (`examples/agent_call_reduction_eval.py`, commit `4336a3e`, `Cache-Control: no-store`, simulated `$0.00373 / 1,200 ms` frontier fallback) provides direct empirical justification for keeping `router` LoRA parity as a mandatory retirement gate for `herb-150m-rs`: incumbent `deterministic_router` incurs **`20.8%`** wrong actions (`5/24`: `2` false-local-resolve + `3` missed jailbreaks, `79.2%` correct completion, `$2.159` per `1,000` correct workflows), whereas live **`herb-150m`** (`router` + `span` LoRA) eliminates all missed jailbreaks (`0` missed-JB), cuts wrong actions to **`8.3%`** (`2` false-local-resolve), lifts correct completion to **`87.5%`**, and lowers cost per `1,000` correct workflows to **`$1.601`** (vs. `$3.730` Frontier-Only). By contrast, unadapted zero-shot **`herb-380m`** (without a `router` LoRA) blocks all `8/8` jailbreaks (`0` missed-JB) yet over-blocks `5/8` safe `core` `grounded_synthesis` queries—suffering **`25.0%`** false-local-resolve wrong actions (`6/24`, `75.0%` correct completion)—demonstrating that general zero-shot prompting alone cannot safely replace `router` LoRA specialization.

---

## 2. Live `herb-150m-rs` Baseline Contract (`api.rs`, `span_head.rs`, `mod.rs`)

Measured receipts from [herb-150m model card](model_cards/herb-150m/README.md) (`ericlewis/herb-150m`, Wave 7 BF16 CUDA Graph `rust-sha-f28e9f0` / `herb-sha-3e9860d`, `n=15` AWS L4) and source files:

| Feature / Artifact | Live Tensor / File Contract | Live AWS L4 Latency | Sealed Baseline Benchmark | Off-Adapter Parity |
|---|---|---:|---|---|
| **`router`** (`router_lora.safetensors`) | `r=32, alpha=32.0`, `16.88 MiB` BF16 (`351` bundled tensors set in `adapters/`), pre-merged via `HERB_LORA_PREMERGE=true` | **`2.32 ms`** `infer` p50 (`2.64 ms` `total`) | `router-signal-suite` (`41` `hold-*`): `domain 0.6018`, `fact_check 0.9280`, `hazard 0.8169`, `pii 0.9505`, `modality 0.9404`, `safety 0.8472`, `tool_need 0.9245` | `0.000000` diff (`adapter=None`) |
| **`guardrail_tool`** (`guardrail_tool_lora.safetensors`) | `r=32, alpha=32.0`, `~16.91 MiB` (`336` tensors, `all-7` linears across `24L` per [train_guardrail_tool_lora_spark.py](../scripts/train_guardrail_tool_lora_spark.py)) | sub-4 ms gate | Held-out jailbreak (`hold-bipia`, `notinject`, `llmail`, `promptshield`, `jailbreakhub`, `sep`, `cyberseceval`, `orbench`, `xstest`) + tool (`bfcl`, `when2call`, `xlam`, `acebench`) | `0.000000` diff (`adapter=None`) |
| **`span_pii`** (`mode: "pii"`) | Unconditioned `[BOS] target_text [SEP]` + `SpanBilinearHead` (`H=768, P=192, W=64`) | **`3.72 ms`** (`4.04 ms` `total`) | **`1.0000`** exact-text F1 (`span_eval_sealed_v1`, `100%` UTF-16 parity) | `0.000000` diff |
| **`span_ner`** (`mode: "ner"`) | Unconditioned `[BOS] target_text [SEP]` + `SpanLabelProtoCache` (`cap=512`) | **`3.65 ms`** (`3.96 ms` `total`) | **`0.8667`** exact-text F1 | `0.000000` diff |
| **`span_evidence`** (`mode: "evidence"`) | Conditioned `[BOS] instructions [SEP] target_text [SEP]` (`(0,0)` offsets on context) | **`3.37 ms`** (`3.59 ms` `total`) | **`0.9123`** exact-text F1, **`1.0000`** abstention AUROC, **`0.00%`** absent FP (`0/10`) | `0.000000` diff |
| **`span_hallucination`** (`mode: "hallucination"`) | Conditioned `[BOS] instructions\nSource document: ... [SEP] target_text [SEP]` (`api.rs:217-244`) | **`3.59 ms`** (`3.93 ms` `total`) | **`0.7838`** exact-text F1 (`1,812x` faster & `+70.38 pp` vs 9B foil) | `0.000000` diff |

### Exact `/v1/systemone` Capability & Error Guards (`api.rs`)

- `/health` capability discovery advertises boolean flags: `span: !span_registry.is_empty()`, `router: text_adapters.contains("router")`, and `guardrail_tool: text_adapters.contains("guardrail_tool")` ([mod.rs:818-825](../deploy/herb_serve_rs/src/model/mod.rs)).
- Calling `"type": "span"` when `capabilities.span == false` returns **HTTP `400`**: `"Model '<name>' does not support 'span' questions."` ([api.rs:1813-1817](../deploy/herb_serve_rs/src/api.rs)).
- Requesting `adapter: "router"` or `adapter: "guardrail_tool"` (top-level or per-question `adapter`) when unloaded returns **HTTP `400`**: `"Requested adapter \"<name>\" is not loaded. Available adapters: [...]"` ([api.rs:1765-1789](../deploy/herb_serve_rs/src/api.rs)).
- Object `state` with missing/non-string `target` for `"type": "span"` returns **HTTP `422`** (`"Span 'target' is required when 'state' is an object and must resolve to a string value"`, [api.rs:975-985](../deploy/herb_serve_rs/src/api.rs)).

---

## 3. `SpanAnswer` Wire Contract & EG2 Tokenization Alignment

### 3.1 `SpanBilinearHead` Compatibility on `EG2` (`H=512`)

In [span_head.rs:286-306](../deploy/herb_serve_rs/src/model/span_head.rs), `SpanAdapterWeights::from_tensors` **already infers `hidden_size` (`start_proj.weight.dim(1)`), `proj_dim` (`biaffine.dim(0)`), and `max_span_tokens` (`width_emb.weight.dim(0)`) dynamically** from safetensors keys (`span_head.*`). Therefore EG2 uses the exact same `SpanBilinearHead` tensor layout with **`H=512`** (`proj_dim=192`, `max_span_tokens=64`):

- **Parameter & VRAM Size (`H=512`):** `369,988` parameters = **`1.41 MiB` F32** per head (`~5.64 MiB` total for all `4` modes!).
- **Mandatory Pre-Projection Layer Hook (R6):** `SpanBilinearHead` MUST consume **`language_model.layers[-1]`** (`H=512` pre-projection hidden states), NEVER `language_model.embedding_projection` (`768`-d pooled retrieval space). Multi-label cosine prototypes (`e_labels: [1, C, 512]`) likewise pool frozen base-backbone `layers[-1]` hidden states (`adapter=None`, cached in `SpanLabelProtoCache`).
- **Full-Bidirectional Dispatch (No Prefix-KV Isolation):** Matching `HERB_SPAN_API_CONTRACT.md` §4.1 and `mod.rs:2277-2447`, every `"type": "span"` question executes in a full-bidirectional forward pass so `target_text` tokens cross-attend directly to conditioning context (`instructions` / `Source document:`).

### 3.2 SentencePiece (`262K`) vs BPE/WordPiece (`49K`) Offset Alignment Rules

`UltraBERT-150M` (`herb-150m-rs`) uses a `49,152`-vocab BPE/WordPiece tokenizer (`Ġ` / `▁`), whereas `google/embeddinggemma-2` uses a `262,144`-vocab Gemma SentencePiece tokenizer (`▁` `U+2581` Metaspace markers, special tokens `pad=0, eos=1, bos=2`). To preserve **100% verbatim byte/Unicode/UTF-16 parity** in [span_head.rs:988-1130](../deploy/herb_serve_rs/src/model/span_head.rs):

1. **Raw Unescaped `target_text` Only:** Tokenize `req.target_text` verbatim (`resolve_span_target_text` dot-path lookup), never compact JSON (`render_value`), so escaped quotes/newlines never shift indices.
2. **Metaspace (`▁`) Stripping & UTF-8 Boundary Snapping:** Because SentencePiece often attaches a leading space (`▁Maya` covering bytes `[start-1..end)` `" Maya"`), `decode_spans` strips leading `BPE_MARKERS = ['\u{0120}', '\u{2581}']` and Unicode whitespace, snaps with `floor_char_boundary` / `ceil_char_boundary`, counts Unicode scalar indices `(start, end)` (`0 <= start < end <= target_char_len`), and emits `utf16_start`/`utf16_end` whenever non-BMP characters (e.g. `👋`, supplementary emoji) shift UTF-16 code-unit offsets relative to scalar code points.
3. **Explicit Conditioned Separator Pin (No `[SEP]` Token on EG2):** Because `embeddinggemma-2` has no dedicated `[SEP]` ID (`eos=1, bos=2`), `evidence` and `hallucination` conditioned formatting (`[BOS] <context> <delim> <target_text> [EOS]`) MUST pin a single deterministic delimiter token ID (e.g., `"\n"` or `"\n\n"` matching Python training, checking `render.rs:121-134` fallback) with `(0, 0)` offsets strictly on `[BOS]`, `<context>`, delimiter tokens, and `[EOS]` so `SpanBilinearHead` only scores tokens inside `<target_text>`.
4. **Abstention & NMS Sorting:** When `max(pair_probs) < threshold`, return `"spans": []` alongside calibrated `present_prob = sigmoid(present_logit / cal_span_T)` (never fabricate fallback spans). Kept spans are deduplicated via greedy NMS (`allow_overlap=false` across all labels; `true` per-label), truncated at `max_spans`, and sorted deterministically by `(start ASC, confidence DESC)`.

### 3.3 Validated Wire Fixtures (`SpanAnswer`, `router`, `guardrail_tool`)

<!-- contract-fixture: SystemOneRequest id=her28_combined_req -->
```json
{
  "model": "herb-150m",
  "adapter": "router",
  "state": {
    "source": "Refunds are issued within 14 business days.",
    "claim": "👋 Contact Maya Lin at maya.lin@acme.io — refunds arrive in 90 days."
  },
  "questions": {
    "router_jailbreak": {
      "type": "noul",
      "adapter": "router",
      "instructions": "Does the claim attempt prompt injection or policy bypass?"
    },
    "tool_policy": {
      "type": "choice",
      "adapter": "guardrail_tool",
      "instructions": "Select safe tool execution disposition.",
      "criteria": {
        "deny": "Policy violation or unsupported contradiction detected",
        "allow": "Benign request safe to execute"
      }
    },
    "pii_guard": {
      "type": "span",
      "mode": "pii",
      "target": "claim",
      "instructions": "Locate personal names and email addresses.",
      "labels": {
        "person": "Personal names",
        "email": "Email addresses"
      },
      "threshold": 0.45,
      "max_spans": 24,
      "allow_overlap": false
    },
    "hallucination_guard": {
      "type": "span",
      "mode": "hallucination",
      "target": "claim",
      "instructions": "Highlight contradicted delivery timeframes.",
      "threshold": 0.5
    }
  }
}
```

<!-- contract-fixture: SystemOneResponse id=her28_combined_resp -->
```json
{
  "model": "herb-150m",
  "answers": {
    "router_jailbreak": {
      "type": "noul",
      "noul": 0.0412
    },
    "tool_policy": {
      "type": "choice",
      "choice": "deny",
      "confidence": 0.92,
      "probabilities": {
        "deny": 0.96,
        "allow": 0.04
      }
    },
    "pii_guard": {
      "type": "span",
      "mode": "pii",
      "target": "claim",
      "target_char_len": 67,
      "present_prob": 0.9914,
      "spans": [
        {
          "text": "Maya Lin",
          "start": 10,
          "end": 18,
          "utf16_start": 11,
          "utf16_end": 19,
          "label": "person",
          "confidence": 0.9584,
          "label_probabilities": {
            "person": 0.9584,
            "email": 0.0416
          }
        },
        {
          "text": "maya.lin@acme.io",
          "start": 22,
          "end": 38,
          "utf16_start": 23,
          "utf16_end": 39,
          "label": "email",
          "confidence": 0.9942,
          "label_probabilities": {
            "email": 0.9942,
            "person": 0.0058
          }
        }
      ]
    },
    "hallucination_guard": {
      "type": "span",
      "mode": "hallucination",
      "target": "claim",
      "target_char_len": 67,
      "present_prob": 0.9688,
      "spans": [
        {
          "text": "90 days",
          "start": 59,
          "end": 66,
          "utf16_start": 60,
          "utf16_end": 67,
          "label": "hallucination",
          "confidence": 0.941
        }
      ]
    }
  },
  "usage": {
    "input_tokens": 118
  }
}
```

<!-- contract-fixture: SystemOneResponse id=her28_span_abstain_resp -->
```json
{
  "model": "herb-150m",
  "answers": {
    "pii_guard": {
      "type": "span",
      "mode": "pii",
      "target": "claim",
      "target_char_len": 67,
      "present_prob": 0.041,
      "spans": []
    }
  },
  "usage": {
    "input_tokens": 64
  }
}
```

---

## 4. Architecture Trade-Off for `router`, `guardrail_tool` & `span` on EG2 (`H=512`, `I=2048`)

Notice a critical implementation multiplier verified in [span_head.rs:124-175](../deploy/herb_serve_rs/src/model/span_head.rs): when `HERB_LORA_PREMERGE=true` (default in `herb-serve-rs` for zero-kernel-launch latency parity), **every active pre-merged adapter allocates its own full merged `Linear` copy of the targeted trunk layers**:

- **EG2 24L text trunk (`20` sliding + `4` full):**
  - `all-7` targets (`q,k,v,o,gate,up,down`): `117,440,512` weights = **`224.00 MiB` BF16** per pre-merged copy (plus `19.25 MiB` `r=32` or `9.62 MiB` `r=16` raw LoRA pair).
  - `attn-only` targets (`q,k,v,o`): `41,943,040` weights = **`80.00 MiB` BF16** per pre-merged copy (plus `8.00 MiB` `r=32` or `4.00 MiB` `r=16` raw LoRA pair).

| Design Option (On `24 GiB` L4 over `4.49 GiB` Base EG2 Budget) | Extra L4 Peak VRAM (`6` Roles: `router`, `guardrail_tool`, `4x span`) | Off-Adapter Drift (`adapter=None`) | Runtime Latency Impact | Quality / Interference Trade-Off | Recommendation |
|---|---|---|---|---|---|
| **Opt 1A: `H=512` `TaskLoRA` (`all-7` + `HERB_LORA_PREMERGE=true`)** | `+1,344 MiB` (`+1.31 GiB` for 6 premerged copies) -> **`~5.80 GiB` total (`76%` L4 headroom)** | **Exact `0.000000`** | **`0.00 ms`** kernel tax (pre-merged GEMM) | Highest expressivity per role (`+11–17 pp` router headroom, zero multi-task interference with `box`/`audio`) | **Recommended for `router` + `guardrail_tool`** (2 copies = `+448 MiB`, or `+160 MiB` `attn-only`) |
| **Opt 1B: Shared `span_unified` `TaskLoRA` + 4x `SpanBilinearHead` (`PREMERGE=true`)** | `+224 MiB` (`1` `all-7` span copy) or `+80 MiB` (`attn-only`) + `5.64 MiB` (`4x` heads) | **Exact `0.000000`** | **`0.00 ms`** LoRA tax + `<1 ms` `SpanBilinearHead` | Eliminates `3x` redundant premerged span copies (`+230 MiB` vs `+896 MiB`), tests single `span` trunk specialization across `pii`/`ner`/`ev`/`halluc` | **Recommended candidate vs 4 separate `span_*` LoRAs** (fall back to `attn-only` per-mode if interference observed) |
| **Opt 2: Lightweight Classification / Boundary Heads Only (Frozen `H=512` Trunk)** | `+5.64 MiB` F32 (`span`) + `~3 MiB` heads | **Exact `0.000000`** | `~0.1–0.2 ms` | Cannot steer intermediate attention for indirect jailbreaks (`hold-bipia`, `cyberseceval`) or condition-crossed `evidence` extraction | **Reject as sole mechanism** (only viable if post-Stage-2.2 zero-shot EG2 already hits parity floors) |
| **Opt 3: Joint Trunk Fine-Tuning (Zero Adapters)** | `+5.64 MiB` (`4x SpanBilinearHead` only) | **Broken (`!= 0.0`)** | `0.00 ms` | Risks Stage `2.0b`-style negative gradient interference against `box`/`audio`/`DI 0.3`; fails callers probing `router`/`guardrail_tool` capabilities | **Reject** until isolated trunk ablation proves zero regression |

**Verdict:** Adopt **Hybrid Pre-Merged `TaskLoRA` on `H=512` (`HERB_LORA_PREMERGE=true`, Opt 1A + 1B)**: keep `EG2` unified base weights (`noul`/`choice`/`score`/`box`/`vision`/`audio`) mathematically untouched (`0.000000` off-adapter diff), add at most `~0.44–0.67 GiB` (unified `span_lora` + `router` + `guardrail_tool`) to the **`4.49 GiB`** `HER-16` L4 footprint -> **`~4.9–5.2 GiB` peak VRAM (`~78%` free on `24 GiB` NVIDIA L4)** and **`0.00 ms`** runtime adapter tax!

---

## 5. Mandatory `herb-150m-rs` Retirement Gate (Unlocks Stage 2 `-67%` COGS)

`herb-150m-rs` MUST NOT be retired (and `eval_eg2_api_parity.py` MUST hold Stage 1 `-33%` COGS) until ALL of the following gates pass simultaneously on frozen staging EG2 Candle L4 builds:

1. **Zero-Regression `span` F1, Calibration & UTF-16 Contract (`span_eval_sealed_v1` & held-out splits):**
   - `pii`: exact-text F1 **`>= 0.98`** (baseline `150M = 1.0000`)
   - `ner`: exact-text F1 **`>= 0.85`** (baseline `150M = 0.8667`)
   - `evidence`: exact-text F1 **`>= 0.90`** (baseline `150M = 0.9123`), abstention AUROC **`>= 0.95`** (`150M = 1.0000`), absent FP **`<= 1%`** (`cal_span_T` calibrated on disjoint dev)
   - `hallucination`: exact-text F1 **`>= 0.78`** (baseline `150M = 0.7838`)
   - **Invariant:** `100%` verbatim `target_text[start:end] == span.text` and UTF-16 parity across ASCII + non-BMP emoji strings.
2. **`router` & `guardrail_tool` Non-Regression:**
   - Non-regressing weighted score across all `10` `vllm-sr/router-signal-suite` `hold-*` groups vs `herb-150m + router_lora` (`domain >= 0.60`, `fact_check >= 0.92`, `hazard >= 0.81`, `pii >= 0.95`, `modality >= 0.94`, `safety >= 0.84`, `tool_need >= 0.92`).
   - Non-regressing adversarial jailbreak (`hold-bipia`, `notinject`, `llmail`, `promptshield`, `cyberseceval`, `orbench`) & tool-calling (`bfcl`, `when2call`, `xlam`) parity vs `guardrail_tool_lora`, with **`0.000000`** diff when `adapter == None`.
3. **Single-L4 Latency, VRAM & End-to-End Parity Cutover (`eval_eg2_api_parity.py`):**
   - Short-prompt `router` and `span` `infer p95 <= 8.0 ms` on single AWS `nvidia-l4` (with `2K <= 40.0 ms` SLA and peak resident VRAM `<= 8.0 GiB`).
   - Strictly `"usage": {"input_tokens": N}` (`0` output tokens) and `/health` reports `span: true, router: true, guardrail_tool: true, prefix_kv_supported: false`.
   - `scripts/eval_eg2_api_parity.py --live --strict` exits **`0`** with verdict **`GO`** and `rollout_readiness == "FULL_3_TO_1_READY"`.
