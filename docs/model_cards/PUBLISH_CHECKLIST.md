# Hugging Face Hub Model Card Release Packet (Founder Sign-Off)

> **Status:** **`ericlewis/herb-150m` PUBLISHED** ([commit `fa0b91ff`](https://huggingface.co/ericlewis/herb-150m/commit/fa0b91ff14de0d4facb22026ab100a46a5f37e31)); **`ericlewis/herb-380m` PUBLISHED & LIVE ON AWS L4 (`4.34 ms`)** ([commit `02de78b6`](https://huggingface.co/ericlewis/herb-380m/commit/02de78b6538c4c46d7c50eee19128a415b44f36a)); **`ericlewis/herb-omni-v3` PUBLISHED PUBLIC (`#1255`)** ([commit `ec64f901`](https://huggingface.co/ericlewis/herb-omni-v3/commit/ec64f901f268a95f843722988b20495b0fee47ea)); Private cards (`ericlewis/herb-omni-fp8`, `ericlewis/herb-240m-vl`) remain **STAGED LOCALLY ONLY — DO NOT PUSH WITHOUT EXPLICIT FOUNDER SIGN-OFF.**  
> **Owner:** `@vp-devrel` (Division 3 — Docs & DevEx, reporting to `@svp-devex`)  
> **Wire Contract:** `POST https://herb.ericlewis.ai/v1/systemone` ([openapi_systemone.yaml](../openapi_systemone.yaml)) — `usage: {"input_tokens": N}` only (zero output tokens), object-map `assets`, `Server-Timing`.

---

## 1. Model Card Inventory & Receipt Provenance

| HF Repository | Visibility / Status | Target Tag / Revision | Card Path | SHA-256 (first 12) | Verified Receipt Sources |
| :--- | :---: | :--- | :--- | :--- | :--- |
| `ericlewis/herb-150m` | **Public · LIVE** ([`fa0b91ff`](https://huggingface.co/ericlewis/herb-150m/commit/fa0b91ff14de0d4facb22026ab100a46a5f37e31)) | `v1.1.4` (`6bff1d3c`, adapters `2a4b4ee1`, Wave 7 `f28e9f0`) | [`herb-150m/README.md`](herb-150m/README.md) | `8d59e0f2b6d2` | [EXTERNAL_BENCHMARK_SCORECARD.md](../EXTERNAL_BENCHMARK_SCORECARD.md) (`42.94` official DI `0.3`, `41`-split `router-signal-suite`), [HERB_PERF_REPORT.md](../HERB_PERF_REPORT.md), `wave7_l4_prod_bf16_cudagraph_20261201.json` (`n=15` live Wave 7 L4: `2.32ms` router, `2.49–2.51ms` base, `3.37–3.72ms` span), `span_evidence_v5_sealed_grade_20261201.json` (`0.9123` Exact F1, `1.0000` AUROC, `0.00%` absent FP), `clairic_flash_foil_20261201.json` (`6,241×` PII / `5,662×` NER / `1,812×` Hallucination) |
| `ericlewis/herb-omni-fp8` | **Private · Staged** | `v2.1.1` (`fd40d134`, weights `560e03ad`) | [`herb-omni-fp8/README.md`](herb-omni-fp8/README.md) | `e967e3b91183` | [EXTERNAL_BENCHMARK_SCORECARD.md](../EXTERNAL_BENCHMARK_SCORECARD.md) (`MMStar` ECE `1.45×`, `ADB-v0` ECE `2.05×`), [HERB_PROVENANCE.md](../HERB_PROVENANCE.md) (`92.09%` audio, `0.84 GiB` VRAM), [HERB_PERF_REPORT.md](../HERB_PERF_REPORT.md) (`live_l4_omni_fp8_wave6_cc2b598.json`: `5.98ms` `box_1q` warm, `11.97ms` `box_4q`, `7.22ms` `img_qa`, `15.11ms` cold miss) |
| `ericlewis/herb-240m-vl` | **Private · Staged** | `v2.1.1` (`f72575f0`, weights `7a7707ff`) | [`herb-240m-vl/README.md`](herb-240m-vl/README.md) | `0f09a4b78ff0` | [EXTERNAL_BENCHMARK_SCORECARD.md](../EXTERNAL_BENCHMARK_SCORECARD.md) (`MMStar` ECE `0.0930 -> 0.0505`, `1.84×`), [HERB_PROVENANCE.md](../HERB_PROVENANCE.md) (`42.94` DI `0.3`, `53.61%` `@256` zero-shortcut VL, `62.93%` RefCOCO / `91.22%` Synth box, `1.3%` ScreenSpot scope note) |
| `ericlewis/herb-380m` | **Public · LIVE** ([`02de78b6`](https://huggingface.co/ericlewis/herb-380m/commit/02de78b6538c4c46d7c50eee19128a415b44f36a)) | `v1.0.0` (`soup_h380_v3_top3_wise95`, weights [`5f703cf8`](https://huggingface.co/ericlewis/herb-380m/commit/5f703cf8ae2a434a0bff6d422c0515ef54432fcf)) | [`herb-380m/README.md`](herb-380m/README.md) | `49227c8c7391` | `founder_422_summary.json` (`47.92 o1` / `48.64 o4` Official 140k DI `0.3`), `herb_380m_v3_wise95_grade_20261202.json` (`5/6` gates + honest `v11_val 84.57% [-1.44pp]` note), live AWS L4 `herb-380m-rs` (`4.34 ms` `noul`/`choice`, `4.36 ms` `score`, `5.46 ms` `mixed_2q`, `ex418_max_abs_diff=0.000878`, `22/22` `other_sink`, `11/11` smoke PASS) |
| `ericlewis/herb-omni-v3` | **Public · LIVE** ([`ec64f901`](https://huggingface.co/ericlewis/herb-omni-v3/commit/ec64f901f268a95f843722988b20495b0fee47ea)) | `rc1` (`herb_omni_v3_rc1`, weights [`ec68b5cd`](https://huggingface.co/ericlewis/herb-omni-v3/commit/ec68b5cde21a84da05d54d770a3ca24d911450b6), Rust `044bdd2`) | [`herb-omni-v3/README.md`](herb-omni-v3/README.md) | `0bc9745b6bb2` | `herb_omni_v3_rc1_rust_parity_044bdd2_20261202.json` (`UNCONDITIONAL GO`: `SEALED150 0.5976 mIoU / 70.00% Acc@50 / 0.00% afp`, blind `REAL200 0.5484 mIoU / 64.00% Acc@50 / 10.00% afp`, Vision `+27.3pp`, Audio `87.5%` @ `12.4 ms`, Text `0.0019–0.0027` vs `v1.1.4`) |

---

## 2. Pre-Publish Automated Quality Gates (All Verified PASS)

Every model card passes the following automated checks locally before publication:

1. **YAML Frontmatter & License:** Valid Hugging Face YAML frontmatter with `license: apache-2.0` and `library_name: herb-serve` (`tests/test_examples_and_model_cards.py`).
2. **OpenAPI 3.1 Wire Parity:** Every JSON response block inside all 3 model cards validates strictly against `SystemOneResponse` in [`docs/openapi_systemone.json`](../openapi_systemone.json) (`usage` contains `input_tokens` only, zero `output_tokens`).
3. **Live Endpoint Model Names:** `herb-150m` quickstart targets `"model": "herb-150m"`; `herb-omni-fp8` quickstart targets `"model": "herb-omni"` (canonical live alias backed by `ericlewis/herb-omni-fp8` on `https://herb.ericlewis.ai`); `herb-240m-vl` quickstart targets `"model": "herb-240m-vl"`.
4. **Zero-Drift Guard:** `scripts/verify_docs_drift.py` reports `0 errors, 0 warnings` across all cards.
5. **Secrets & Privacy Check:** Zero tokens, zero API keys, zero private bucket URLs exposed in public snippets; `herb-omni-fp8` and `herb-240m-vl` remain Private repos unless Founder explicitly approves visibility changes.

---

## 3. Verification & Publish Commands

### Step A: Local Verification (Safe to Run Anytime)

```bash
# 1. Verify OpenAPI 3.1 schema, cookbooks, and model cards pass 100%
uv run --no-project --with pytest --with pyyaml --with jsonschema \
  pytest tests/test_openapi_systemone.py tests/test_herb_client.py \
         tests/test_examples_and_model_cards.py tests/test_benchmark_cookbook.py -v

# 2. Verify zero documentation drift against deploy/herb_serve_rs/src/api.rs
.venv/bin/python scripts/verify_docs_drift.py --strict
```

### Step B: Remaining Private Repo Publish Commands (**HOLD UNTIL EXPLICIT FOUNDER SIGN-OFF**)

> **Published:** `ericlewis/herb-150m/README.md` is live at [`https://huggingface.co/ericlewis/herb-150m/commit/fa0b91ff14de0d4facb22026ab100a46a5f37e31`](https://huggingface.co/ericlewis/herb-150m/commit/fa0b91ff14de0d4facb22026ab100a46a5f37e31) (verified bit-identical SHA-256 `8d59e0f2b6d2`).  
> **Note:** Remove the leading `echo DRY-RUN:` prefix and strip `> **Staged Locally:**` only after Founder sign-off on private repos.

```bash
# Private repo: ericlewis/herb-omni-fp8 (v2.1.1)
echo DRY-RUN: .venv/bin/hf upload ericlewis/herb-omni-fp8 \
  docs/model_cards/herb-omni-fp8/README.md README.md \
  --repo-type model \
  --commit-message "docs: publish receipt-backed v2.1.1 FP8 model card (OOD calibration, MediaContextCache, box)"

# Private repo: ericlewis/herb-240m-vl (v2.1.1)
echo DRY-RUN: .venv/bin/hf upload ericlewis/herb-240m-vl \
  docs/model_cards/herb-240m-vl/README.md README.md \
  --repo-type model \
  --commit-message "docs: publish receipt-backed v2.1.1 VL model card (OOD ECE, zero-shortcut vision, box)"
```

---

## 4. Publish Receipt Log

- **`2026-12-02` — `ericlewis/herb-omni-v3` PUBLISHED PUBLIC ON HF HUB (`#1255`, `$0/hr`, Live v2.1.1 Untouched):**
  - **Weights Commit URL:** `https://huggingface.co/ericlewis/herb-omni-v3/commit/ec68b5cde21a84da05d54d770a3ca24d911450b6` (`5/5` LFS weights exact SHA-256 match, `SHA256SUMS 10/10`)
  - **README Commit URL:** `https://huggingface.co/ericlewis/herb-omni-v3/commit/ec64f901f268a95f843722988b20495b0fee47ea` (`HTTP 200`, bit-identical live raw SHA-256 `0bc9745b6bb2f66c3d675d3d9971e526df6d5af8d1c1bb7adf0ead5e6d5e219a`)
  - **Scope:** Public `ericlewis/herb-omni-v3` (`rc1`, live Rust `044bdd2` `UNCONDITIONAL GO`); live v2.1.1 `herb-omni` endpoint & private cards (`herb-omni-fp8`, `herb-240m-vl`) untouched; no new paid endpoint created.
- **`2026-12-02` — `ericlewis/herb-380m` `README.md` UPDATED LIVE (AWS L4 `4.34 ms` + Independent 27-Probe Parity Audit):**
  - **Commit URL:** `https://huggingface.co/ericlewis/herb-380m/commit/02de78b6538c4c46d7c50eee19128a415b44f36a`
  - **Live Raw SHA-256:** `49227c8c73919fb38cd4a03df965c65bd5a1f52231ee19252b2a3f85f2a5d0d3` (`HTTP 200`, bit-identical with `docs/model_cards/herb-380m/README.md`)
  - **Scope:** Public `README.md` only (added live AWS L4 `4.34 ms` serving latency + `@vp-evals` `ex418_max_abs_diff = 0.000878` / `22/22` `other_sink` parity audit; weights & private repos untouched).
- **`2026-12-02` — `ericlewis/herb-380m` PUBLISHED PUBLIC & LIVE ON AWS L4 (`herb-380m-rs`, Founder GO `#1146`):**
  - **Weights Commit URL:** `https://huggingface.co/ericlewis/herb-380m/commit/5f703cf8ae2a434a0bff6d422c0515ef54432fcf` (`model.safetensors` `sha256:9c02978e...44cd`, `joint_head.safetensors` `sha256:4bf87469...a30e`)
  - **Initial README Commit URL:** `https://huggingface.co/ericlewis/herb-380m/commit/a59854484a1d7f177e36792590c6d6297f6fdb7e` (`sha256:4cc53d8fb96cfbb69cb6b7c67cf871a086e963a14d5d8a1f66549e6db2b1f5f6`)
  - **Live Endpoint Receipt:** `ericlewis/herb-380m-rs` (`nvidia-l4` x1, `minReplica=1..5`, `rust-sha-fc4b598`, `HERB_CUDA_GRAPH=true`, `HERB_NATIVE_FP8_GEMM=false`) — `11/11` smoke PASS, `4.34 ms` `noul_1q`/`choice_1q`, `4.36 ms` `score_1q`, `5.46 ms` `mixed_2q`, zero generated tokens.
- **`2026-12-01` — `ericlewis/herb-150m` `README.md` UPDATED (Wave 7 BF16 CUDA Graph LIVE):**
  - **Commit URL:** `https://huggingface.co/ericlewis/herb-150m/commit/fa0b91ff14de0d4facb22026ab100a46a5f37e31`
  - **Live Raw SHA-256:** `8d59e0f2b6d26da3f0300a024c361fb6ca2772007792dc07d30401e9acd81bb1` (`HTTP 200`, bit-identical with `docs/model_cards/herb-150m/README.md`)
  - **Scope:** Public `README.md` only (updated live L4 Wave 7 BF16 CUDA-Graph `n=15` latencies: `2.32 ms` router, `2.49–2.51 ms` base, `3.37–3.72 ms` span, `6,241×` PII / `5,662×` NER / `1,812×` Hallucination vs 9B foil; weights & private repos untouched).
- **`2026-12-01` — `ericlewis/herb-150m` `README.md` UPDATED (`span_evidence_v5` LIVE):**
  - **Commit URL:** `https://huggingface.co/ericlewis/herb-150m/commit/4aaa2133e42c7f02115b0502afea2b0e6cfbcf3e`
  - **Live Raw SHA-256:** `30ccf43bbdf7a4a77f97646c2204bd011a1b3b96217e2508a78b64fd3bdff6db` (`HTTP 200`, bit-identical with `docs/model_cards/herb-150m/README.md`)
  - **Scope:** Public `README.md` only (added `adapters/span_evidence.safetensors` `rev=2a4b4ee1`, `0.9123` Exact F1, `1.0000` AUROC, `0.00%` absent FP, `3.68 ms` live L4 `n=15`; weights & private repos untouched).
- **`2026-12-01` — `ericlewis/herb-150m` `README.md` PUBLISHED:**
  - **Commit URL:** `https://huggingface.co/ericlewis/herb-150m/commit/84252d10612e1a1c24512c7248874ed34ffe1858`
  - **Live Raw SHA-256:** `a404785f9fcbdf36b45e98143b88606f388b6723b1c8ed69ade1b27aa6a5a92a` (`HTTP 200`, bit-identical with `docs/model_cards/herb-150m/README.md`)
  - **Scope:** Public `README.md` only (`v1.1.4` weights & `adapters/` untouched; private `ericlewis/herb-omni-fp8` and `ericlewis/herb-240m-vl` untouched).
