# Herb-380M Day-Zero Launch Guide & Promotion Checklist

> **Status:** **DELISTING / SUPERSEDED (`2026-12-04`)** — See [HERB_380M_DELISTING_RUNBOOK.md](HERB_380M_DELISTING_RUNBOOK.md) for the active edge soft-alias / `410` cutover, `herb-380m-rs` teardown (`~$584/mo`), and `ericlewis/herb-380m` disposition. *(Historical `2026-12-02` launch receipts preserved below.)*  
> **Owner:** `@vp-docs` (Division 3 — Docs & DevEx, coordinated with `@svp-devex`, `@vp-serving`, `@vp-evals`, and `@vp-devrel`).  
> **Primary Architecture Spec:** [HERB_380M_SPEC.md](HERB_380M_SPEC.md) · **Wire Contract:** [openapi_systemone.yaml](openapi_systemone.yaml) (`POST /v1/systemone`, `usage: {"input_tokens": N}` only — zero generated output tokens).

---

## 1. Architecture Summary & Verified Day-Zero Receipts

`Herb-380M` scales the native Candle Rust `herb-serve` backbone from `150M` (`H=768`) to `380.8M` (`H=1024`) while keeping the **exact same `24`-layer depth**, **`vocab=49152` tokenizer**, and **zero-output-token `/v1/systemone` wire contract**. Because `deploy/herb_serve_rs/src/model/{ultrabert.rs,head.rs,quant.rs}` reads dimensions dynamically from `config.json` and `joint_head_config.json`, `Herb-380M` runs on the existing Rust + FlashAttention-2 + FP8 E4M3FN binary with **zero Rust code changes**.

### 1.1 Verified Model Geometry (`scripts/certify_herb380m_rust.py`)

| Parameter | Verified Value | Serving Contract Note |
| :--- | :--- | :--- |
| **Backbone** | `UltraBERT-380M` (`24L`, `H=1024`, `I=3072`, `8` heads, `head_dim=128`, `vocab=49152`) | `168` linear layers (`218` tensors); `128`-aligned FP8 E4M3FN per-channel scales |
| **Decision Head** | `PortableHybridSetAttentionHead` (`kind="hybrid_sab"`, `width=512`, `sab_heads=8`, `sab_ffn=1024`, `scalar_mix_stride=4`) | `6` scalar-mix layer taps; `rank_gate` MUST be 0-D scalar FP32 (`shape: []`) in `joint_head.safetensors` |
| **Supported Primitives** | `noul`, `choice`, `score` (text System One; multimodal requests with `assets`/`box` auto-route to `herb-omni`) | Canonical `noul` polarity: `["true", "false"]` (`true=0, false=1`) |
| **Footprint (BF16 / FP8)** | `768.2 MB` (`755.1` backbone + `13.2` head) / **`442.2 MB`** (`-43.2%` backbone) | Peak GPU VRAM `1,010–1,042 MiB` (`4.2–4.3%` of a `24 GB` NVIDIA L4) |

### 1.2 Verified Pre-Cluster-J Receipts (Empirical, Zero Invented Numbers)

1. **Cluster H Official `140k` Decision Index `0.3` (`o1`, `soup_ch_380m_noul_repaired`, [EXTERNAL_BENCHMARK_SCORECARD.md](EXTERNAL_BENCHMARK_SCORECARD.md)):**
   - **Official DI `0.3` (`o1`):** **`45.45`** (`+2.51` over `Herb-150M v1.1.4` `42.94`; `balanced_raw = 58.94`, `breadth_skill = 42.14`, `complete = True`, `140,178` scored rows, receipt: `eval_harness/herb380m_cluster_h_repaired_di03_o1/scores.json`).
   - **Area Deltas vs `v1.1.4`:** `knowledge +5.74` (`14.18 -> 19.92`), `tools +5.25` (`61.71 -> 66.96`), `arts +4.15` (`31.31 -> 35.46`), `language -0.60` (`45.41 -> 44.81`), `retrieval -0.99` (`65.55 -> 64.56`).
2. **Day-Zero Rust + FP8 Certification on NVIDIA GB10 (`bubbles`, `soup_ch_380m_top3`, `n=20`, `verdict: "GO"`, [HERB_PERF_REPORT.md](HERB_PERF_REPORT.md)):**
   - **FP8 E4M3FN Quantization:** `168` linear layers, **`min_snr_db = 31.537 dB`**, **`mean_snr_db = 31.574 dB`**, **`nan_count = 0`**.
   - **PyTorch vs Candle Rust Parity (`noul` + `choice` + `score`):** `fp32` **`max_abs_diff = 2.09e-06`** (`1.02s` cold start), `bf16` **`0.006633`** (`1.25s`), `fp8` **`0.027448`** (`1.50s`).
   - **Latency (`n=20` on GB10):**
     - **BF16 (`1,010 MiB`):** `1q_noul` **`5.24 ms`** p50 / `5.76 ms` p95 (`172.99 QPS`), `3q_mixed` **`6.99 ms`**, `10q_short` **`12.62 ms`**.
     - **FP8 (`1,042 MiB`):** `1q_noul` **`5.29 ms`** p50 / `6.07 ms` p95 (`167.45 QPS`), `3q_mixed` **`6.91 ms`**, `10q_short` **`12.82 ms`**.
     - **Depth-Bound Scaling:** Only **`+0.20 ms` (`+4.0%`)** over `Herb-150M` (`5.04 ms` on GB10) for `2.54×` parameters because both models execute the same `L=24` kernel depth.

### 1.3 Live Production Launch Receipts (`Herb-380M v3`, `soup_h380_v3_top3_wise95` — Verified `2026-12-02`)

Every release gate below is backed by an archived receipt and live AWS L4 + Cloudflare `herb-proxy` verification:

| Release Metric | Gate / Target | Verified Live Value | Receipt / Artifact |
| :--- | :--- | :--- | :--- |
| Official `140k` DI `0.3` (`o1`) | `> 45.45` Cluster H baseline | **`47.92`** (`61.26` raw, `44.48` breadth, `+5.18` vs `150M`) | `~/bucket/research/herb_380m_v3_campaign/founder_422_summary.json` |
| Official `140k` DI `0.3` (`o4`) | Complete (`140,620` rows, `0` errors) | **`48.64`** (`61.77` raw, `45.17` breadth, `+5.90` vs `150M`) | `~/bucket/research/herb_380m_v3_campaign/founder_422_summary.json` |
| `grade_v115_candidate.py` | Release audit | **`5/6` PASS** *(honest footnote: `v11_val 84.57%`, `-1.44 pp` vs `v1.1.4`)* | `~/bucket/research/herb_380m_v3_campaign/founder_422_summary.json` |
| Hugging Face Hub (`ericlewis/herb-380m`) | Public pinned revisions + SHA-256 | Weights **`5f703cf8`** (`model.safetensors` `9c02978e…`, `joint_head.safetensors` `4bf87469…`) · Card **`a5985448`** | [PUBLISH_CHECKLIST.md](model_cards/PUBLISH_CHECKLIST.md) |
| Live AWS L4 Endpoint (`herb-380m-rs`) | `aws/us-east-1 nvidia-l4 x1`, `minReplica=1`, Wave 7 BF16 CUDA Graph | **`4.34 ms`** `noul`/`choice`, **`4.36 ms`** `score`, **`5.46 ms`** `mixed_2q`, `11/11` smoke PASS, `0` output tokens | `rust-sha-fc4b598` (`HERB_CUDA_GRAPH=true`, `HERB_NATIVE_FP8_GEMM=false`, `HERB_WARMUP=true`) |
| Cloudflare `herb-proxy` Edge Routing | `https://herb.ericlewis.ai` (`herb-380m`, `herb-380m-latest`, `ericlewis/herb-380m`) | **LIVE `HTTP/2 200`** (`X-Herb-Upstream: herb-380m`, `/v1/models` advertised, `CACHE_VERSION=herb-multi-33590c4-fd40d13-a598544-herb380m`) | `deploy/cf_proxy/cloudflare.config.ts` |

---

## 2. Pre-Launch Certification Gates (Step-by-Step)

Run both certification steps on the promoted Cluster J `soup_h380_v2_top3` export **before** creating or updating the Hugging Face Dedicated Endpoint.

### Step 1: Geometry, FP8 E4M3FN Export & Candle Rust Parity (`GO` Verdict Required)

```bash
.venv/bin/python scripts/certify_herb380m_rust.py \
  --model-dir /path/to/soup_h380_v2_top3 \
  --binary /path/to/herb-serve \
  --fp8-out-dir /path/to/soup_h380_v2_top3_fp8 \
  --dtypes fp32,bf16,fp8 \
  --requests 20 \
  --min-snr-db 25.0 \
  --out /path/to/herb380m_v2_rust_cert_receipt.json
```

**Pass Criteria:**
- Exit code `0` (`"verdict": "GO"`).
- `geometry.passed == true` (`hidden_size=1024`, `intermediate_size=3072`, `num_hidden_layers=24`, `vocab_size=49152`, `head_kind="hybrid_sab"`, `rank_gate` 0-D scalar FP32 `[]`).
- `fp8_export.passed == true` (`min_snr_db >= 25.0`, `nan_count == 0`).
- `parity.fp32.passed`, `parity.bf16.passed`, and `parity.fp8.passed` all `true`.

### Step 2: Quality, Calibration & Firewall Gates

- Confirm `grade_v115_candidate.py` reports **`6/6` PASS** on the exported candidate (verifying canonical `noul` polarity `true=0, false=1` without post-hoc head repair).
- Confirm Official `140k` DI `0.3` (`o1` and `o4`) receipts are complete (`140,178` rows, `0` errors) and archived in `~/bucket/eval_harness/`.
- Confirm `eval_firewall_receipt.json` reports `0` violations against all sealed evaluation suites.

---

## 3. Infrastructure Rollout (`HF Dedicated L4` + `Cloudflare Edge Proxy`)

### Step 3: Dry-Run & Deploy HF Dedicated Endpoint (`herb-380m-rs`)

`deploy/hf_endpoint/deploy.py` defines the locked **`herb-380m-rs`** preset and enforces **`min_replica >= 1`** via `PRODUCTION_ALWAYS_ON_ENDPOINTS` (`{"herb-150m-rs", "herb-omni", "herb-380m-rs"}`) so production requests never stall on cold starts. Per [HERB_T4_VS_L4_COGS_ANALYSIS.md](HERB_T4_VS_L4_COGS_ANALYSIS.md), **`nvidia-l4` (`x1`, `$0.80/hr`)** is mandatory over `nvidia-t4` (L4 delivers `>= 2.84×` lower $/1M req and native FlashAttention-2 + FP8 performance).

Locked preset defaults (`deploy/hf_endpoint/deploy.py`):
- `repo`: `ericlewis/herb-380m` · `name`: `herb-380m-rs` · `namespace`: `ericlewis`
- `vendor`: `aws` · `region`: `us-east-1` · `instance_type`: `nvidia-l4` · `instance_size`: `x1`
- `min_replica`: `1` · `max_replica`: `5` · `endpoint_type`: `public`
- `runtime`: `rust` · `image_url`: `ghcr.io/ericlewis/herb-serve:rust-sha-9ce0b6b` · `port`: `8000` · `health_route`: `/health`
- `env`: `HERB_WARMUP=true` *(Clap requires boolean `true`/`false`, not `1`)*

Always run **`--dry-run`** first and inspect the redacted JSON plan before deploying:

```bash
# 1. Dry-run (validates guardrails & prints plan JSON without mutating HF Hub or Endpoints)
.venv/bin/python deploy/hf_endpoint/deploy.py --preset herb-380m-rs --dry-run

# 2. Execute after Founder / @svp-eng sign-off (optionally pin --revision <hf_sha>)
.venv/bin/python deploy/hf_endpoint/deploy.py --preset herb-380m-rs
```

### Step 4: Bind `HERB_380M_ENDPOINT_URL` in `herb-proxy` (Cloudflare Edge)

`deploy/cf_proxy/src/worker.js` already supports `Herb-380M` routing behind the optional `HERB_380M_ENDPOINT_URL` binding:
- **Aliases Routed:** `herb-380m`, `herb-380m-latest`, and `ericlewis/herb-380m` (rewritten cleanly to `herb-380m` upstream).
- **Multimodal Safety:** Any request containing `assets`, `images`/`image`, `audio`/`audios`, or a `type: "box"` question still auto-routes to `OMNI_UPSTREAM_URL` (`herb-omni`) even if the caller passes `model: "herb-380m"`.
- **Automatic Model Advertisement:** Once `HERB_380M_ENDPOINT_URL` is non-empty, `GET /v1/models` automatically advertises `herb-380m`, `herb-380m-latest`, and `ericlewis/herb-380m`.

Rollout steps in `deploy/cf_proxy/`:
1. Add `HERB_380M_ENDPOINT_URL: "https://<endpoint-id>.endpoints.huggingface.cloud"` to `vars` in `deploy/cf_proxy/cloudflare.config.ts`.
2. Bump `CACHE_VERSION` in `deploy/cf_proxy/cloudflare.config.ts` (e.g., `herb-multi-<150m_sha>-<omni_sha>-380m-<380m_sha>`) to invalidate cached `/v1/models` and `/v1/systemone` edge entries cleanly.
3. Run unit tests (`node --test deploy/cf_proxy/worker.test.mjs`) and deploy `herb-proxy`.

### Step 5: Live Contract & End-to-End Smoke Verification

Run the automated live verification suite with **`--require-380m`**:

```bash
.venv/bin/python scripts/verify_live_products.py \
  --require-span \
  --require-router \
  --require-380m \
  --json
```

Manual `curl` verification against `https://herb.ericlewis.ai/v1/systemone` (confirming `HTTP 200`, `X-Herb-Upstream: herb-380m`, `Server-Timing`, and `usage` containing `input_tokens` only):

```bash
curl -i -s -X POST https://herb.ericlewis.ai/v1/systemone \
  -H "Content-Type: application/json" \
  -H "X-Herb-Model: herb-380m" \
  -H "Cache-Control: no-store" \
  -d '{
    "model": "herb-380m",
    "state": {
      "ticket": "SSO login returns HTTP 500 error for all enterprise users after SAML certificate rotation."
    },
    "questions": {
      "is_outage": {
        "type": "noul",
        "instructions": "Does this describe a login or authentication failure?"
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
        "instructions": "How severe is this incident?",
        "criteria": [
          "Low impact",
          "Single-user degradation",
          "Enterprise-wide outage"
        ]
      }
    }
  }'
```

Expected response shape (canonical zero-output-token wire contract):

```json
{
  "model": "herb-380m",
  "answers": {
    "is_outage": { "type": "noul", "noul": 0.99 },
    "team": { "type": "choice", "choice": "auth", "confidence": 0.99, "probabilities": { "auth": 0.99, "billing": 0.005, "search": 0.005 } },
    "severity": { "type": "score", "score": 2.0, "confidence": 0.98, "legend": { "0": "Low impact", "1": "Single-user degradation", "2": "Enterprise-wide outage" }, "probabilities": { "0": 0.005, "1": 0.015, "2": 0.98 } }
  },
  "usage": { "input_tokens": 92 }
}
```

---

## 4. Day-Zero Docs, Model Card & Playground Promotion Checklist

Execute every item below after Steps 1–5 pass (never before live receipts exist):

- [x] **Benchmark Scorecard (`@vp-bench` / `@vp-evals`):** Cluster L (`soup_h380_v3_top3_wise95`) Official `140k` DI `0.3` receipts (`47.92 o1 / 48.64 o4`) archived and folded into [EXTERNAL_BENCHMARK_SCORECARD.md](EXTERNAL_BENCHMARK_SCORECARD.md).
- [x] **Live AWS L4 Receipt (`@vp-serving` / `@vp-perf`):** Live `herb-380m-rs` AWS L4 `Server-Timing` receipt (`4.34 ms` `noul`/`choice`, `4.36 ms` `score`, `5.46 ms` `mixed_2q`, `11/11` PASS) recorded in [PUBLISH_CHECKLIST.md](model_cards/PUBLISH_CHECKLIST.md) and [HERB_PERF_REPORT.md](HERB_PERF_REPORT.md).
- [x] **Hugging Face Model Card (`@vp-devrel` / `@vp-serving`):** Promoted `docs/model_cards/herb-380m/README.md`, published public `ericlewis/herb-380m` (`5f703cf8` weights, `a5985448` card), and updated [PUBLISH_CHECKLIST.md](model_cards/PUBLISH_CHECKLIST.md).
- [x] **OpenAPI Spec (`@vp-devrel` & `@vp-docs`):** `herb-380m` added to `docs/openapi_systemone.{yaml,json}` (`073f443`) and mirrored byte-identically to Playground `public/openapi.json`.
- [x] **Live Interactive `/docs` (`@vp-docs` & `@eng-docs`):**
  - Promoted `herb-380m` into the **Models & Benchmarks** matrix and top **Changelog** row (`ericlewis/herb-380m@a5985448`) in `components/docs/DocsShell.tsx`.
  - Added runnable **`Herb-380M Flagship (~4.3ms)`** preset (`herb-380m-flagship`) in `components/docs/LiveExplorer.tsx`.
  - Populated [HERB_380M_LAUNCH_GUIDE.md](HERB_380M_LAUNCH_GUIDE.md) Section 1.3 with verified live Cluster L, HF Hub, AWS L4, and `herb-proxy` receipts.
- [x] **Zero-Drift CI Gate (Mandatory):**
  ```bash
  .venv/bin/python scripts/verify_docs_drift.py \
    --playground-dir ~/playgrounds/ericlewis-typesafe-playground \
    --strict
  ```
  Verified `0` errors, `0` warnings across all docs, model cards, OpenAPI specs, and Playground `/docs`.
- [ ] **Mandatory Visual QA Gate (`@coordinator` + `@vp-design`):** Run the `1440×900` Cloudflare Browser Rendering screenshot check on `https://herb.ericlewis.ai/docs` after rolling `pod6/herb-380m-live-docs` before declaring final visual sign-off.

---

## 5. Rollback & Operational Safety Rails

- **Instant Zero-Downtime Rollback:** Remove `HERB_380M_ENDPOINT_URL` from `deploy/cf_proxy/cloudflare.config.ts`, bump `CACHE_VERSION`, and redeploy `herb-proxy`. `GET /v1/models` immediately stops advertising `herb-380m`, and any in-flight `model: "herb-380m"` request gracefully falls back to `UPSTREAM_URL` (`herb-150m`).
- **Always-On Guardrail:** Never scale `herb-380m-rs` to `min_replica=0` while `HERB_380M_ENDPOINT_URL` is bound; `PRODUCTION_ALWAYS_ON_ENDPOINTS` enforces `min_replica >= 1`.
- **Secrets Hygiene:** Credentials stay outside git (`~/.cache/huggingface/token`, `~/.config/testforge/secrets.env`); never log, print, or commit tokens or private bucket URLs in docs, model cards, or proxy configs.
