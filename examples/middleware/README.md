# Drop-In System One Middleware Cookbooks (`<4 ms`, Zero Generated Tokens)

Production-ready, zero-dependency middleware recipes placing **`Herb-150M` (`POST /v1/systemone`)** on the hot path in front of and behind any System Two LLM:

| Middleware | Runtime / Framework | Pre-LLM (`adapter: "router"`) | Post-LLM (`type: "span"`) | Files |
| :--- | :--- | :--- | :--- | :--- |
| **Python LLM Guard & ASGI** | Python 3.10+ stdlib · FastAPI / Starlette | Jailbreak + hazard + PII + tool-need (`2.32 ms` L4) | Parallel `pii` + `hallucination` + `evidence` (`3.37–3.72 ms` L4) | [`python_llm_guard/herb_middleware.py`](python_llm_guard/herb_middleware.py) · [README](python_llm_guard/README.md) |
| **LangGraph Router & Verifier** | LangGraph `StateGraph` (optional) · pure Python nodes | `herb_route_node` -> `block` / `tool` / `llm` conditional edge | `herb_verify_node` deterministic PII redaction + verbatim evidence | [`langgraph_router_guard/langgraph_herb_nodes.py`](langgraph_router_guard/langgraph_herb_nodes.py) · [README](langgraph_router_guard/README.md) |
| **TypeScript Edge Guard** | Node 18+ · Cloudflare Workers · Vercel Edge · Hono · Next.js | `createHerbEdgeGuard` + optional `mode: "pii"` prompt scrub | `guardChatTurn` w/ UTF-16 (`utf16_start`/`utf16_end`) emoji-safe redaction | [`ts_edge_guard/herb_edge_guard.ts`](ts_edge_guard/herb_edge_guard.ts) · [README](ts_edge_guard/README.md) |
| **Cloudflare AI Gateway Worker** | Cloudflare Workers + AI Gateway (`/v1/{acct}/{gw}/openai/...`) | Short-circuits jailbreaks (`HTTP 400`) before AI Gateway / LLM | Optional prompt PII scrub + `X-Herb-Router-Ms` & `Server-Timing` headers | [`cloudflare_ai_gateway/worker.ts`](cloudflare_ai_gateway/worker.ts) · [`wrangler.toml`](cloudflare_ai_gateway/wrangler.toml) · [README](cloudflare_ai_gateway/README.md) |

## Wire Contract Guarantee

Every middleware strictly adheres to [`docs/openapi_systemone.yaml`](../../docs/openapi_systemone.yaml):
- Endpoint: `POST /v1/systemone`
- `usage`: `{"input_tokens": <int>}` only (zero generated tokens)
- `Server-Timing`: `parse`, `decode`, `media_pre`, `media_enc`, `queue`, `infer`, `total`
- Exact verbatim offsets: `[start, end)` Unicode scalar (Python) and `[utf16_start, utf16_end)` UTF-16 code units (TypeScript/JavaScript)

## Local Verification

```bash
# Python + LangGraph middleware tests & OpenAPI 3.1 contract parity
uv run --no-project --with pytest --with pyyaml --with jsonschema \
  pytest tests/test_middleware_python.py -v

# TypeScript Edge Guard + Cloudflare AI Gateway Worker tests
node --test tests/test_middleware_ts.mjs
```
