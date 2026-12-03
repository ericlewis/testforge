# Herb System One — Enterprise Security, Privacy & Compliance FAQ

> **Scope:** Security, data-residency, privacy, determinism, and operational controls for **Herb System One** (`herb-serve` Rust/Candle serving engine over `POST /v1/systemone`, OpenAPI 3.1). Applies to both **Self-Hosted VPC Docker Compose** (`deploy/enterprise_kit/`) and **Dedicated Single-Tenant Endpoints**.

---

## 1. Zero Data Retention (`Cache-Control: no-store` / `no_store=True`)

- **Does Herb store, cache, or persist customer request payloads or responses?**
  - **Self-Hosted VPC (`docker-compose.yml`):** No. The `herb-serve` Rust binary runs completely statelessly in GPU/CPU memory, writes zero prompt/response records to disk, and mounts model artifacts read-only (`:ro`).
  - **Managed Edge Proxy (`https://herb.ericlewis.ai`):** Passing HTTP header `Cache-Control: no-store` (or setting `no_store=True` in [`sdk/herb_systemone.py`](sdk/herb_systemone.py) and [`sdk/herb_systemone.ts`](sdk/herb_systemone.ts)) bypasses both edge cache lookup and edge cache write (`X-Herb-Cache: BYPASS`). During shadow pilots, every verification request enforces `no_store=True` and is audited via `no_store_verified: true`.

---

## 2. Zero Training on Customer Data & Offline Air-Gapped Execution

- **Are customer payloads or shadow-pilot logs ever used to train, fine-tune, or distill Herb models?**
  - **Never.** Customer inference traffic and pilot telemetry are strictly excluded from all training corpora.
  - Self-hosted containers launch with `HF_HUB_OFFLINE=1`, pinned local checkpoints (`:ro`), and **zero outbound network requests**.
  - Organizations requiring domain specialization train and merge custom LoRA adapters offline inside their own infrastructure using [`examples/merge_task_lora.py`](examples/merge_task_lora.py) (`0.00 ms` serving overhead, zero telemetry egress).

---

## 3. Tenant Isolation, Network Security & Authentication

- **How are network boundaries, credentials, and GPU memory isolated?**
  - **Private VPC / Enclave Self-Hosting:** Deploy [`docker-compose.yml`](docker-compose.yml) behind your internal TLS ingress / service mesh on private subnets with zero public internet exposure.
  - **Bearer Auth & Zero-Downtime Rotation:** Enable `HERB_API_KEY` (or comma-separated `HERB_API_KEYS`) so `/v1/systemone` and `/v1/models` reject unauthenticated callers while keeping `/health` open for load-balancer readiness probes.
  - **Dedicated Hosted Isolation:** Production hosted deployments run on dedicated single-tenant NVIDIA L4 endpoints (`herb-150m-rs`, `herb-380m-rs`, `herb-omni-v3-rs`) over TLS — never sharing GPU memory across customers.

---

## 4. Non-Generative Determinism & Prompt-Injection Containment

- **How does System One mitigate prompt-injection and unconstrained data-leakage risks?**
  - **Zero Autoregressive Decode:** Unlike generative LLMs, Herb scores closed decision heads (`noul`, `choice`, `score`), normalized `[0, 1]` bounding boxes (`box`), or exact source-text character offsets (`span`) in a single parallel encoder forward pass. Responses report only `usage: {"input_tokens": N}` — Herb cannot generate free-form prose, recite system prompts, or hallucinate ungrounded text into downstream parsers.
  - **Audit-Grade Repeatability & Fail-Loud Overflow:** Canonical evaluation guarantees `0` variance across repeated identical inputs (`0 / 1,500` live flips). When `HERB_ON_OVERFLOW=truncate` clips a state exceeding the `32,768`-token window, `herb-serve` explicitly sets `X-Herb-Truncated: true`, `X-Herb-Max-Seq-Len`, and `X-Herb-Dropped-State-Tokens` (or rejects with `HTTP 400` when `HERB_ON_OVERFLOW=error`).

---

## 5. Production SLA, Observability & Instant Rollback

- **What latency guarantees, telemetry, and rollback controls are available?**
  - **Predictable Sub-10ms Inline Latency:** Always-on single-tenant L4 replicas (`min_replica >= 1`) prevent cold-start stalls (`2.32–2.51 ms` `150M`, `4.34 ms` `380M` p50 `infer`). Every response includes a W3C `Server-Timing` header (`parse`, `decode`, `media_pre`, `media_enc`, `queue`, `infer`, `total`) for Prometheus/OpenTelemetry monitoring.
  - **Instantaneous Shadow & Rollback Posture:** Pilots start read-only in shadow mode (`no_store=True`) with zero impact on production responses. Container image digests are pinned immutably, allowing sub-minute load-balancer traffic drain, `HERB_API_KEYS` revocation, or image-tag rollback with zero API schema change.
