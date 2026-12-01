# Herb + Cloudflare AI Gateway Middleware Worker

Drop-in Cloudflare Worker proxy sitting in front of **Cloudflare AI Gateway** (`https://gateway.ai.cloudflare.com/v1/{account_id}/{gateway_id}/openai/chat/completions`).

## Request Flow

1. **Pre-LLM `<4 ms` Router Gate:** Calls `POST /v1/systemone` (`model: "herb-150m"`, `adapter: "router"`, zero decode tokens) to score `jailbreak` and `hazard`.
2. **Short-Circuit on Attack (`HTTP 400`):** Blocks prompt injections/hazards immediately with calibrated probabilities, `X-Herb-Router-Ms`, `X-Herb-Timing`, and `Server-Timing` — Cloudflare AI Gateway is never billed or invoked.
3. **Optional UTF-16 PII Redaction (`REDACT_PII = "true"`):** Runs `mode: "pii"` in parallel and redacts PII spans using `utf16_start`/`utf16_end` (emoji-safe) before forwarding to Cloudflare AI Gateway.

## Deploy

```bash
cd examples/middleware/cloudflare_ai_gateway
npx wrangler secret put CF_ACCOUNT_ID
npx wrangler secret put CF_GATEWAY_ID
npx wrangler secret put HERB_API_KEY
npx wrangler deploy
```
