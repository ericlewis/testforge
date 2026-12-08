# Herb Enterprise Self-Host VPC Kit

Turnkey, **zero-Python**, single-binary deployment of **`herb-serve`** (Rust/Candle + FlashAttention-2 + Wave 7 BF16 CUDA Graph) inside your private VPC or air-gapped enclave — Apache-2.0 licensed, `~325 MB` container footprint, and **`0` generated tokens** on the wire (`POST /v1/systemone`).

---

## Why Self-Host Herb in Your VPC?

| Capability | Herb Self-Host (`herb-serve`) | Typical 9B–27B Autoregressive Guardrail |
| :--- | :--- | :--- |
| **Runtime Footprint** | Single Rust binary (`~325 MB` image, zero Python / zero PyTorch) | `6–15 GB` Python/vLLM/SGLang image |
| **GPU VRAM (`herb-150m` / `herb-omni-v3`)** | **`~0.6 GiB`** (`150M`) / **`0.84 GiB`** (`Omni v3`) — fits on a single `$0.80/hr` NVIDIA L4 | `18–54 GiB` (`1–4×` A100/H100) |
| **Live AWS L4 Latency (`p50`)** | **`2.32 ms`** router · **`2.49–2.51 ms`** `150M` · **`3.37–3.72 ms`** span · **`4.30 ms`** `Omni v3` text | `360 ms – 23,218 ms` (decode-bound) |
| **Effective Cost per 1M Decisions** | **`<= $0.37 / 1M`** (`150M` L4) · `$576/mo` per L4 replica | `$44 – $3,732+ / 1M` |
| **Data Residency & Egress** | `100%` inside your VPC (`HF_HUB_OFFLINE=1` air-gapped ready, read-only model mount) | External API egress / token logging |
| **Wire Determinism** | `usage: {"input_tokens": N}` only, `Server-Timing`, `X-Herb-Truncated`, exact UTF-16 span offsets | Variable decode lengths & offset drift |

---

## 3-Command Bring-Up

### 1. Configure Environment

```bash
cd deploy/enterprise_kit
cp .env.example .env
# Edit .env to set a strong HERB_API_KEY (or leave empty on an isolated private subnet)
```

### 2. Launch Inside Your VPC

```bash
# Default tier: Herb-150M on :8000 (all 6 adapters auto-discovered: router, guardrail_tool, span_{pii,ner,hallucination,evidence})
docker compose up -d

# Optional: add Herb-Omni v3 multimodal tier (vision, audio, cross-ref 2D box) on :8002
docker compose --profile multimodal up -d

# Optional: CPU-only local dev / CI smoke on :8003 (pure CPU Dockerfile.cpu build, no NVIDIA GPU required)
docker compose --profile cpu up -d --build
```

> **Migration Note (`herb-380m` Delisted):** Explicit `herb-380m` requests return `410 Gone` on the hosted edge gateway (`https://herb.ericlewis.ai`) and `--profile flagship` has been removed from this compose stack. Use **`herb-150m`** (`http://localhost:8000`) for fast pure text, and **`herb-hybrid`** (hosted automatic text/multimodal routing) or **`--profile multimodal`** (`herb-omni-v3` on `:8002`) for multimodal traffic.

### 3. Optional Single-Piece Dual-Tower Artifact (`herb-omni-dual`)

For self-hosted deployments that prefer a single combined checkpoint instead of running separate `herb-150m` and `herb-omni` services, `herb-serve` natively loads `model_type: "herb_dual_tower"` (`herb-omni-dual`) — packing `Herb-150M` (`text_tower.*`) and the `Herb-Omni` `arm_2g_modulewise` multimodal tower (`eg2_tower.*`) into one deterministic `model.safetensors` bundle (`scripts/pack_herb_dual_tower.py`):

- **Dual-Dtype & Exact Routing:** `text_tower` loads in the primary `--dtype` (`bf16` with FlashAttention-2, CUDA Graph, and Prefix KV) while `eg2_tower` defaults to `f32` (`HERB_DUAL_EG2_DTYPE=f32`). Pure-text requests trigger zero vision/audio encodes (`0.0` max abs diff vs standalone `Herb-150M`), while requests with `image` or `audio` payloads match standalone `Herb-Omni` `arm_2g` (`f32`) to `0.0` max abs diff (see [`receipts/her16_dual_tower_single_artifact/README.md`](../../receipts/her16_dual_tower_single_artifact/README.md)).
- **Standing Caveats & Rollout Status:**
  - Keep `HERB_DUAL_EG2_DTYPE=f32`; `arm_2g_modulewise` `bf16` CUDA media parity remains unverified ([`receipts/her16_eg2_cross_runtime_parity/README.md`](../../receipts/her16_eg2_cross_runtime_parity/README.md)), and multimodal scoring reflects the `text_cal_keep_mm_unscaled` calibration regime.
  - Because `herb-serve` serializes GPU worker batches, pure-text requests arriving during an in-flight uncached ViT/audio forward pass still observe head-of-line queuing delay (`67.18 ms` mixed `p50` vs `14.04 ms` isolated `p50`).
  - Live production L4 deployment of `herb-omni-dual` awaits explicit Founder sign-off; the default enterprise compose stack above remains unchanged (`herb-150m` + optional `herb-omni-v3`).

### 3. Verify Health, Run Smoke Test, & Wire OpenAI System One Guardrails

```bash
curl -sS http://localhost:8000/health
python3 examples/quickstart_systemone.py --base-url http://localhost:8000 --api-key "$HERB_API_KEY"
python3 examples/openai_guardrail_quickstart.py --base-url http://localhost:8000 --api-key "$HERB_API_KEY"
```

Drop-in TypeSafe `/v1/systemone` + OpenAI guardrail SDKs live in [`sdk/herb_systemone.py`](sdk/herb_systemone.py) and [`sdk/herb_systemone.ts`](sdk/herb_systemone.ts) with zero external package dependencies.

---

## Air-Gapped / Zero-Internet Enclave Mode

1. Pre-fetch the Apache-2.0 weights on a staging bastion into `./models/herb-150m` (or `./models/herb-omni-v3`):
   ```bash
   hf download ericlewis/herb-150m --local-dir ./models/herb-150m
   ```
2. Set the following in `.env`:
   ```dotenv
   HF_HUB_OFFLINE=1
   HERB_150M_MODEL_DIR=/repository
   HERB_150M_LOCAL_PATH=./models/herb-150m
   ```
3. Run `docker compose up -d`. The model directory is mounted `:ro` (read-only), and `herb-serve` never makes outbound network requests.

---

## Hardware & Acceleration Policy

| GPU Class | Recommended Flags | Verified Single-Question `infer p50` | Notes |
| :--- | :--- | ---: | :--- |
| **AWS NVIDIA L4 (`sm_89`, `24 GiB`)** | `HERB_CUDA_GRAPH=true`, `HERB_NATIVE_FP8_GEMM=false`, `HERB_WARMUP=true` | **`2.32–2.51 ms`** (`150M`) · **`4.30 ms`** text / **`5.98 ms`** `box` (`Omni v3`) | Exact `0.000000` CUDA-Graph parity vs eager BF16; `32K` context (`HERB_MAX_SEQ_LEN=32768`) |
| **NVIDIA Blackwell GB10 / RTX 5090 / PRO 6000 (`sm_120`/`sm_121`)** | `HERB_CUDA_GRAPH=true`, `HERB_NATIVE_FP8_GEMM=true`, `HERB_WARMUP=true` | **`1.96 ms`** (`150M`) | Native cuBLASLt FP8 E4M3FN Tensor Cores (`<= 0.0107` max diff) |
| **CPU-Only Dev / CI** | `--profile cpu` (`HERB_DEVICE=cpu`, `HERB_DTYPE=fp32`) | — *(benchmark locally via [`efficiency_frontier_harness.py`](../../examples/efficiency_frontier_harness.py))* | Zero-GPU `/v1/systemone` parity on `:8003`; run `python3 examples/efficiency_frontier_harness.py --base-url http://127.0.0.1:8003 --device-label cpu-docker` |

---

## Production Security, Observability & Context Headers

- **Bearer Authentication:** Set `HERB_API_KEY` (or comma-separated `HERB_API_KEYS` for zero-downtime key rotation). `/health` remains unauthenticated for load-balancer probes; `/v1/systemone` and `/v1/models` enforce `Authorization: Bearer <token>`.
- **`Server-Timing` Telemetry:** Every response emits `parse`, `decode`, `media_pre`, `media_enc`, `queue`, `infer`, and `total` durations in milliseconds for Prometheus / OpenTelemetry scraping.
- **`/health` Capability & Acceleration Discovery:** Unauthenticated `GET /health` reports `capabilities` plus acceleration flags `cuda_graph`, `native_fp8`, `prefix_kv`, and `prefix_kv_supported`. Experimental `1x` state-prefix KV reuse (`HERB_PREFIX_KV`) is **OFF (`false`) by default** for bidirectionally trained weights.
- **32K Context & Overflow Headers:** Default `HERB_MAX_SEQ_LEN=32768` and `HERB_MAX_BATCH_TOKENS=32768`. When `HERB_ON_OVERFLOW=truncate` clips an oversized state, `herb-serve` emits `X-Herb-Truncated: true`, `X-Herb-Max-Seq-Len` (active token budget, e.g. `32768`), and `X-Herb-Dropped-State-Tokens` (count dropped; `0` when untruncated) so callers can detect truncation deterministically (or set `HERB_ON_OVERFLOW=error` for strict `HTTP 400` rejection).
- **Zero-Latency Custom Domain LoRAs:** See [`examples/custom_lora_workflow.md`](examples/custom_lora_workflow.md) for merging custom domain LoRAs into drop-in checkpoints (`0.00 ms` tax) or hot-mounting isolated `adapters/*.safetensors`.

---

## Included Files & Verification

- [`docker-compose.yml`](docker-compose.yml) — Multi-profile VPC Compose stack (`herb-150m`, `multimodal`, `cpu`)
- [`Dockerfile.cpu`](Dockerfile.cpu) — Pure-CPU Ubuntu 24.04 build (`--no-default-features`) with zero CUDA dependencies
- [`.env.example`](.env.example) — Documented environment template
- [`sdk/herb_systemone.py`](sdk/herb_systemone.py) & [`sdk/herb_systemone.ts`](sdk/herb_systemone.ts) — Zero-dependency `/v1/systemone` + `OpenAISystemOneGuard` SDKs
- [`examples/quickstart_systemone.py`](examples/quickstart_systemone.py) — Zero-dependency Python smoke & onboarding client
- [`examples/openai_guardrail_quickstart.py`](examples/openai_guardrail_quickstart.py) — OpenAI chat pre/post-flight System One guardrail wrapper demo
- [`examples/merge_task_lora.py`](examples/merge_task_lora.py) — Offline zero-latency `TaskLoRA` merger + equivalence verifier (`0.00 ms` tax)
- [`examples/custom_lora_workflow.md`](examples/custom_lora_workflow.md) — Merged `0 ms` & multi-adapter custom LoRA workflow
- Canonical OpenAPI 3.1 contract: [`docs/openapi_systemone.yaml`](../../docs/openapi_systemone.yaml)
- Automated contract test: `pytest tests/test_enterprise_kit.py -v`

---

## Enterprise Pilot Kit & End-to-End Quickstart Flow

Full turnkey workflow from drop-in SDKs through shadow evaluation, board readout, and TCO sizing:

| Stage | Component (`deploy/enterprise_kit/`) | Purpose |
| :--- | :--- | :--- |
| **1. SDKs** | [`sdk/herb_systemone.py`](sdk/herb_systemone.py) · `sdk/herb_systemone.mjs` + `.d.ts` | Zero-dependency Python & ESM/TypeScript clients (`Cache-Control: no-store`, `Server-Timing`, `X-Herb-*`) |
| **2. Router Middleware** | [`examples/frontier_router_middleware.py`](examples/frontier_router_middleware.py) · `examples/frontier_router_middleware.mjs` | Pre-flight jailbreak block, high-confidence local short-circuit, `fail_open` / `failOpen` fallback & JSONL shadow telemetry |
| **3. Pilot Readout** | `pilot_report_generator.py` | Turnkey 1-page board readout (`p50`/`p95`/`p99`, `100%` `no_store_verified`, confusion matrix, Go/No-Go) |
| **4. Economics & TCO** | `roi_calculator.py` | Multi-tier AWS L4 vs frontier API TCO, break-even volume, sensitivity band & latency reduction calculator |
| **5. Security & Briefs** | `CASE_STUDY_FRONTIER_ROUTING.md` · `SECURITY_AND_COMPLIANCE_FAQ.md` | External technical case study (`70.8%–72.7%` call avoidance) & zero-retention / air-gap compliance FAQ |

```python
# 1. Initialize zero-retention System One client + router middleware (SDK -> Middleware -> Shadow JSONL)
from sdk.herb_systemone import SystemOneClient
from examples.frontier_router_middleware import FrontierRouterMiddleware

mw = FrontierRouterMiddleware(
    SystemOneClient(base_url="http://127.0.0.1:8000"),
    frontier_fn=lambda state, _req: call_frontier_llm(state),
    confidence_threshold=0.85,
    shadow_log_path="/tmp/pilot_shadow.jsonl",
)
verdict = mw.route({"claim": "Standard warranty request within 14 days."})
# 2. Then score & model savings:
# python3 deploy/enterprise_kit/pilot_report_generator.py --input /tmp/pilot_shadow.jsonl --strict
# python3 deploy/enterprise_kit/roi_calculator.py --frontier-model claude-sonnet-4 --requests-per-day 1000000
```
