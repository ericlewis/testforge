# Hugging Face Hub Model Card Release Packet (Founder Sign-Off)

> **Status:** **STAGED LOCALLY ONLY — DO NOT PUSH TO HUGGING FACE HUB WITHOUT EXPLICIT FOUNDER SIGN-OFF.**  
> **Owner:** `@vp-devrel` (Division 3 — Docs & DevEx, reporting to `@svp-devex`)  
> **Wire Contract:** `POST https://herb.ericlewis.ai/v1/systemone` ([openapi_systemone.yaml](../openapi_systemone.yaml)) — `usage: {"input_tokens": N}` only (zero output tokens), object-map `assets`, `Server-Timing`.

---

## 1. Staged Model Card Inventory & Receipt Provenance

| HF Repository | Visibility | Target Tag / Revision | Staged Card Path | SHA-256 (first 12) | Verified Receipt Sources |
| :--- | :---: | :--- | :--- | :--- | :--- |
| `ericlewis/herb-150m` | **Public** | `v1.1.4` (`6bff1d3c`, adapters `407debc6`) | [`herb-150m/README.md`](herb-150m/README.md) | `4dc73be1d017` | [EXTERNAL_BENCHMARK_SCORECARD.md](../EXTERNAL_BENCHMARK_SCORECARD.md) (`42.94` official DI `0.3`, `41`-split `router-signal-suite`), [HERB_PERF_REPORT.md](../HERB_PERF_REPORT.md), `live_l4_wave5_sub5ms_span_and_router_herb_sha_5909b25.json` (`n=15` live L4: `3.75ms` router, `3.79–3.92ms` span), `blossom_wave5_sub5ms_span_and_router_receipt.json` (`3.17–4.67ms` GB10) |
| `ericlewis/herb-omni-fp8` | **Private** | `v2.1.1` (`fd40d134`, weights `560e03ad`) | [`herb-omni-fp8/README.md`](herb-omni-fp8/README.md) | `e967e3b91183` | [EXTERNAL_BENCHMARK_SCORECARD.md](../EXTERNAL_BENCHMARK_SCORECARD.md) (`MMStar` ECE `1.45×`, `ADB-v0` ECE `2.05×`), [HERB_PROVENANCE.md](../HERB_PROVENANCE.md) (`92.09%` audio, `0.84 GiB` VRAM), [HERB_PERF_REPORT.md](../HERB_PERF_REPORT.md) (`live_l4_omni_fp8_wave6_cc2b598.json`: `5.98ms` `box_1q` warm, `11.97ms` `box_4q`, `7.22ms` `img_qa`, `15.11ms` cold miss) |
| `ericlewis/herb-240m-vl` | **Private** | `v2.1.1` (`f72575f0`, weights `7a7707ff`) | [`herb-240m-vl/README.md`](herb-240m-vl/README.md) | `0f09a4b78ff0` | [EXTERNAL_BENCHMARK_SCORECARD.md](../EXTERNAL_BENCHMARK_SCORECARD.md) (`MMStar` ECE `0.0930 -> 0.0505`, `1.84×`), [HERB_PROVENANCE.md](../HERB_PROVENANCE.md) (`42.94` DI `0.3`, `53.61%` `@256` zero-shortcut VL, `62.93%` RefCOCO / `91.22%` Synth box, `1.3%` ScreenSpot scope note) |

---

## 2. Pre-Publish Automated Quality Gates (All Verified PASS)

Every staged card passes the following automated checks locally before Founder sign-off:

1. **YAML Frontmatter & License:** Valid Hugging Face YAML frontmatter with `license: apache-2.0` and `library_name: herb-serve` (`tests/test_examples_and_model_cards.py`).
2. **OpenAPI 3.1 Wire Parity:** Every JSON response block inside all 3 model cards validates strictly against `SystemOneResponse` in [`docs/openapi_systemone.json`](../openapi_systemone.json) (`usage` contains `input_tokens` only, zero `output_tokens`).
3. **Live Endpoint Model Names:** `herb-150m` quickstart targets `"model": "herb-150m"`; `herb-omni-fp8` quickstart targets `"model": "herb-omni"` (canonical live alias backed by `ericlewis/herb-omni-fp8` on `https://herb.ericlewis.ai`); `herb-240m-vl` quickstart targets `"model": "herb-240m-vl"`.
4. **Zero-Drift Guard:** `scripts/verify_docs_drift.py` reports `0 errors, 0 warnings` across all staged cards.
5. **Secrets & Privacy Check:** Zero tokens, zero API keys, zero private bucket URLs exposed in public snippets; `herb-omni-fp8` and `herb-240m-vl` remain Private repos unless Founder explicitly approves visibility changes.

---

## 3. Exact Dry-Run & Publish Commands (Hold Until Founder Approval)

### Step A: Local Verification & Dry-Run Inspection (Safe to Run Anytime)

```bash
# 1. Verify OpenAPI 3.1 schema, cookbooks, and model cards pass 100%
uv run --no-project --with pytest --with pyyaml --with jsonschema \
  pytest tests/test_openapi_systemone.py tests/test_herb_client.py \
         tests/test_examples_and_model_cards.py tests/test_benchmark_cookbook.py -v

# 2. Verify zero documentation drift against deploy/herb_serve_rs/src/api.rs
.venv/bin/python scripts/verify_docs_drift.py --strict

# 3. Verify Hugging Face CLI auth identity (read-only, no writes)
.venv/bin/hf auth whoami
```

### Step B: Publish Commands (**RUN ONLY AFTER EXPLICIT FOUNDER SIGN-OFF**)

> **Note:** Remove the leading `echo DRY-RUN:` prefix only after Founder sign-off, and remove the `> **Staged Locally:**` callout banner from each card prior to upload.

```bash
# 1. Public repo: ericlewis/herb-150m (v1.1.4 + router/span adapters)
echo DRY-RUN: .venv/bin/hf upload ericlewis/herb-150m \
  docs/model_cards/herb-150m/README.md README.md \
  --repo-type model \
  --commit-message "docs: publish receipt-backed v1.1.4 model card (DI 0.3, router/span, live L4 latency)"

# 2. Private repo: ericlewis/herb-omni-fp8 (v2.1.1)
echo DRY-RUN: .venv/bin/hf upload ericlewis/herb-omni-fp8 \
  docs/model_cards/herb-omni-fp8/README.md README.md \
  --repo-type model \
  --commit-message "docs: publish receipt-backed v2.1.1 FP8 model card (OOD calibration, MediaContextCache, box)"

# 3. Private repo: ericlewis/herb-240m-vl (v2.1.1)
echo DRY-RUN: .venv/bin/hf upload ericlewis/herb-240m-vl \
  docs/model_cards/herb-240m-vl/README.md README.md \
  --repo-type model \
  --commit-message "docs: publish receipt-backed v2.1.1 VL model card (OOD ECE, zero-shortcut vision, box)"
```

---

## 4. Wave 5 Live L4 Refresh Status (Complete)

`ghcr.io/ericlewis/herb-serve:rust-sha-19a35e6` (`herb-sha-5909b25`, `SpanLabelProtoCache` + sparse candidate `SpanBilinearHead`) is now **LIVE** on `herb-150m-rs` and archived in `~/bucket/perf/live_adapters_20261201/live_l4_wave5_sub5ms_span_and_router_herb_sha_5909b25.json` (`n=15`, `no-store`: `router_1q = 3.75ms`, `span_pii = 3.92ms`, `span_ner = 3.89ms`, `span_hallucination = 3.79ms`). [`herb-150m/README.md`](herb-150m/README.md) and [`SYSTEM_ONE_VS_GENERATIVE_EXTRACTORS.md`](../SYSTEM_ONE_VS_GENERATIVE_EXTRACTORS.md) are refreshed and ready for Founder publish sign-off.
