# Herb `/v1/systemone` Multi-Language Cookbooks

Zero-dependency, copy-pasteable `curl`, Python (stdlib `urllib`), and TypeScript (`fetch`) recipes for `POST /v1/systemone`.

## Environment Variables

```bash
export HERB_BASE_URL="https://herb.ericlewis.ai"   # or http://localhost:8000 for local herb-serve
export HERB_API_KEY="your-api-key"                  # optional for local unauthenticated servers
```

## Recipes

| Cookbook | Primitive / Feature | Latency Target | Files |
| :--- | :--- | :--- | :--- |
| **10-Signal Agent Router** | `adapter: "router"` (`choice` + `noul` across 10 router signals) | `<2.5ms` live Wave 7 L4 (`2.32ms` p50) | [`router.sh`](router_10_signal/router.sh) · [`router.py`](router_10_signal/router.py) · [`router.ts`](router_10_signal/router.ts) |
| **PII & Hallucination Span Guard** | `type: "span"` (`mode: "pii"`, `"hallucination"`, `"ner"`, `"evidence"`) | `<4ms` live Wave 7 L4 (`3.37–3.72ms` p50) | [`span_guard.sh`](span_pii_hallucination_guard/span_guard.sh) · [`span_guard.py`](span_pii_hallucination_guard/span_guard.py) · [`span_guard.ts`](span_pii_hallucination_guard/span_guard.ts) |
| **Multimodal Image QA & Bounding Box** | `herb-omni` (`ericlewis/herb-omni-fp8`) + `assets` dict + backticked ref + `type: "box"` | `5.98ms` warm / `8.12ms` cold `box` (`11.97ms` `4q`) | [`multimodal_box.sh`](multimodal_image_qa_box/multimodal_box.sh) · [`multimodal_box.py`](multimodal_image_qa_box/multimodal_box.py) · [`multimodal_box.ts`](multimodal_image_qa_box/multimodal_box.ts) |
| **Multimodal Audio QA (Multipart)** | `herb-omni` + `multipart/form-data` binary audio `part` (`Dasheng-Base`) | `~10–20ms` GPU infer | [`audio_qa.sh`](multimodal_audio_qa/audio_qa.sh) · [`audio_qa.py`](multimodal_audio_qa/audio_qa.py) · [`audio_qa.ts`](multimodal_audio_qa/audio_qa.ts) |

## Drop-In Framework & Edge Middleware (`examples/middleware/`)

Plug `<4 ms` System One routing and parallel span guards (`pii` + `hallucination` + `evidence`, zero generated tokens) directly into production stacks:

- **Python LLM Guard & FastAPI/Starlette ASGI:** [`middleware/python_llm_guard/herb_middleware.py`](middleware/python_llm_guard/herb_middleware.py)
- **LangGraph Conditional Router & Verifier Nodes:** [`middleware/langgraph_router_guard/langgraph_herb_nodes.py`](middleware/langgraph_router_guard/langgraph_herb_nodes.py)
- **TypeScript Edge Guard (Node / Workers / Vercel / Hono):** [`middleware/ts_edge_guard/herb_edge_guard.ts`](middleware/ts_edge_guard/herb_edge_guard.ts)
- **Cloudflare AI Gateway Worker Proxy:** [`middleware/cloudflare_ai_gateway/worker.ts`](middleware/cloudflare_ai_gateway/worker.ts)
- **Overview & Tests:** [`middleware/README.md`](middleware/README.md)

## Thin Typed Clients (Zero-Dependency)

Drop-in typed wrappers covering `/v1/systemone`, `/v1/models`, `/health`, all 5 question primitives, `adapter: "router"`, object-map `assets`, and `Server-Timing` telemetry parsing:

- **Python (`stdlib` only):** [`clients/herb_client.py`](clients/herb_client.py)
- **TypeScript (`fetch` only):** [`clients/herb_client.ts`](clients/herb_client.ts)

## Live Latency & 9B Foil Benchmark

Run a zero-dependency uncached (`Cache-Control: no-store`) latency benchmark against `https://herb.ericlewis.ai/v1/systemone` or a local `herb-serve` instance, verifying zero output tokens and printing a Markdown speedup table against archived `Cloudflare/clairic-flash` (`9B`) receipts:

```bash
python3 examples/benchmark_systemone_latency.py --runs 5
```

- **Script:** [`benchmark_systemone_latency.py`](benchmark_systemone_latency.py)

## Efficiency Frontier, Agent Simulation & Offline Pilot Prep (`HER-32` / `HER-33`)

Zero-spend evaluation harnesses built on existing workflow packages and `/v1/systemone` (`orders=1` canonical; isolated `/tmp` execution only, zero production mutations):

- **One-Pass (`o1`) Efficiency Frontier (`Conn Setup E2E` + `Modeled Peak dec/s` + `$/1M` Correct Accepted):** [`efficiency_frontier_harness.py`](efficiency_frontier_harness.py)
- **Agent Call-Reduction & Unseen-Schema Simulation (Equal-Access `deterministic_router` vs. `herb-150m`/`herb-380m`):** [`agent_call_reduction_eval.py`](agent_call_reduction_eval.py) *(simulation / measurement-path evidence only — fallback latency/cost are constants and unseen-schema fallback is fixture-backed; not a customer proof)*
- **Isolated Pilot Shadow Prep & Offline Partner-Intake Validator (`SealAdmissionValidator` + `149`-Family Gate):** [`pilot_shadow_prep.py`](pilot_shadow_prep.py)

```bash
python3 examples/pilot_shadow_prep.py --validate-intake tests/fixtures/her32_partner_intake_sample.jsonl --export-target public_release
python3 examples/agent_call_reduction_eval.py --models herb-150m herb-380m --suite all
```

> **Response Contract:** Every `/v1/systemone` response returns `Server-Timing` in headers and `usage: {"input_tokens": <int>}` in the JSON body (`output_tokens` is never emitted). See [`docs/openapi_systemone.yaml`](../docs/openapi_systemone.yaml).
