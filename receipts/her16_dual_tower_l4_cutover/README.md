# Single-Piece Dual-Tower Live Single-L4 Production Cutover (`herb-omni-dual-rs`)

Production edge traffic (`https://herb.ericlewis.ai`) now runs on **one** AWS `us-east-1` `nvidia-l4` Inference Endpoint (`herb-omni-dual-rs`) serving single-piece `ericlewis/herb-omni-dual` (`1.81 GB` `model.safetensors` + all `6` `Herb-150M` task adapters), consolidating the prior `2× L4` topology (`herb-150m-rs` + `herb-omni-v3-rs`, `~$1,152/mo`) into `1× L4` (`~$576/mo`, saving **`~$576/mo`** permanently — **`~$1,152/mo`** combined with `herb-380m` delisting). Both legacy endpoints are reversibly `paused`, not deleted.

## 1. Live Deployment Provenance

- **HF Endpoint (`running`):** `herb-omni-dual-rs` → `https://6b1863c9788124b3781b173f.endpoints.huggingface.cloud` (`aws/us-east-1`, `nvidia-l4 x1`, `minReplica: 1`, `maxReplica: 5`, `pendingRequests: 1.5`)
- **HF Model Bundle (`private`):** `ericlewis/herb-omni-dual` @ `9ef147e264e93794a8eb72d3cc5aa2da609dec43` (`model.safetensors` `1,806,902,132` bytes SHA-256 `d1c31e97...3af82`, + `6` adapters `span_pii`, `span_ner`, `span_hallucination`, `span_evidence`, `router_lora`, `guardrail_tool_lora`)
- **Container Image:** `ghcr.io/ericlewis/herb-serve:rust-sha-891edfa` (`sha256:fca03c70aaf799cd76aefc69ebff3d6d9b58f4a4dfc5e7a4177dc02e4eba0268`)
- **Edge Gateway (`herb-proxy`):** [`deploy/cf_proxy/src/worker.js`](../../deploy/cf_proxy/src/worker.js) (`sha256: 7366c0b6...e589`) deployed via Cloudflare API with `CACHE_VERSION="herb-dual-891edfa-9ef147e-delist380m"` and strict `HERB_380M_DELIST_MODE="410"`.

## 2. Live Direct L4 Verification (`herb-omni-dual-rs` vs. `herb-150m-rs`)

Measured before Cloudflare cutover and before pausing legacy endpoints (full JSON: [`live_l4_smoke.json`](live_l4_smoke.json)):

| Probe Suite | Result vs. Incumbent / Contract | Live AWS L4 RTT (`ms`) |
| --- | --- | --- |
| `/health` | `status: "ok"`, `cuda_graph: true`, `prefix_kv_supported: true`, **all 6 capabilities `true`** (`vision`, `audio`, `box`, `span`, `router`, `guardrail_tool`) | — |
| Pure-text parity (`20` `fixed-1k` rows + `2` `score` probes) | **`max_abs_diff = 0.0`** vs. live `herb-150m-rs` | **`p50 = 27.09 ms`** / `p95 = 144.15 ms` (vs. `herb-150m-rs` `30.98 ms`) |
| Adapter parity (`span_pii`, `span_ner`, `router`, `guardrail_tool`) | **`max_abs_diff = 0.0`** across all `4` adapter probes vs. `herb-150m-rs` | `span_ner 9.89 ms`, `router 22.39 ms`, `guardrail_tool 22.53 ms`, `span_pii 463.32 ms` |
| Multimodal warm smoke (`rwv2_chartqa_val_0315.png` + `sealed_eval_ac_00000.wav`) | `200 OK` across all `4` modes (`rgb_decision`, `rgb_box` `confidence=0.9791`, `pcm_audio`, `joint_rgb_pcm`) | **`overall p50 = 41.88 ms`** (`pcm 22.73 ms`, `rgb 42.45 ms`, `rgb_box 54.75 ms`, `joint 41.88 ms`) |

## 3. Post-Cutover Edge Verification & Reversibly Paused Legacy Endpoints

After deploying `herb-proxy` (`herb.ericlewis.ai`), verifying pre-pause edge traffic, and pausing `herb-150m-rs` and `herb-omni-v3-rs`:

- **HF Endpoint Fleet State:** ONLY `herb-omni-dual-rs` is `running` (`1× L4`); `herb-150m-rs`, `herb-omni-v3-rs`, `herb-380m-rs`, and `herb-omni` are all `paused`.
- **Post-Pause `https://herb.ericlewis.ai` (`Cache-Control: no-store`):** `GET /health` (`model: "herb-omni-dual"`), `herb-150m` pure text (`200 OK`), `span_pii` (`200 OK`), `herb-hybrid` RGB `box` (`200 OK`), `herb-omni-v3` PCM audio (`200 OK`), and `herb-380m` (`HTTP 410 Gone`) all verified green with legacy endpoints offline.

## 4. Standing Caveats & 1-Command Rollback

- **`f32` Media & Calibration:** `eg2_tower` runs in `HERB_DUAL_EG2_DTYPE=f32` (`bf16` CUDA media parity remains `UNVERIFIED`) with `text_cal_keep_mm_unscaled` calibration; `real_box_cert_v2` absent FP is `1.56%` (`CP95 UB = 3.26%`), `multi_image_box_cert_v2` `@0/200` FP gated recall is `43.00%`, and `cert_suite_v2_confirm` stays `CLOSED`.
- **Single-Worker Concurrency:** Concurrent uncached ViT/audio forward passes queue mid-pass pure-text calls behind the active media pass.
- **Instant Rollback:** Run `hf endpoints resume herb-150m-rs --namespace ericlewis` and `hf endpoints resume herb-omni-v3-rs --namespace ericlewis`, then restore the legacy URLs in `herb-proxy` bindings.
