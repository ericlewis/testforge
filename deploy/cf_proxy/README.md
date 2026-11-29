# `herb-proxy` (Cloudflare Worker Custom Domain & Deterministic Cache)

Edge proxy and deterministic response cache in front of the Hugging Face Dedicated Inference endpoint (`herb-150m-rs`), exposed at `https://herb.ericlewis.ai`.

## Behavior
- **`POST /v1/systemone` (`application/json`, `<= 512 KiB`):** Canonicalizes JSON object keys recursively, hashes `(CACHE_VERSION, path, query, TypeSafe-Danger-Zone-* headers, canonical_body)` with SHA-256, and caches `200 application/json` responses in Cloudflare's edge `caches.default` under a synthetic `GET` key (`X-Herb-Cache: HIT | MISS | BYPASS | SKIP`).
- **`GET /v1/models`:** Cached per PoP for 300s (`CACHE_VERSION`-scoped).
- **`GET /health`:** Never cached (`Cache-Control: no-store`, `X-Herb-Cache: BYPASS`).
- **All other routes** (`/`, `/v1/decide`, `/v1/choose`, `/v1/verify`, `/v1/score`, `/v1/ask_many`, `/v1/decide_batch`, `multipart/form-data`, payloads `> 512 KiB`): Transparently streamed to upstream (`X-Herb-Cache: PASS`).
- **CORS:** Full preflight (`OPTIONS -> 204`) and permissive `Access-Control-Allow-Origin: *` headers on every response, exposing `X-Herb-Cache`, `X-Herb-Upstream-Ms`, and `X-Herb-Cache-Key`.
- **Optional protected origin auth:** If an `HF_TOKEN` Worker secret is configured, the proxy injects `Authorization: Bearer <HF_TOKEN>` on upstream requests.
- **Origin-adjacent placement & API-friendly security:** `herb-proxy` uses targeted placement (`region: "aws:us-east-1"`) to sit adjacent to the `aws/us-east-1` HF endpoint and concentrate edge cache hits in one PoP, and Browser Integrity Check is disabled via a Configuration Rule scoped to `herb.ericlewis.ai`.

## Cache Control & Invalidation
- **Bypass read + write:** Send `Cache-Control: no-store` to skip cache lookup and avoid storing the result.
- **Force refresh (bypass read, update cache):** Send `Cache-Control: no-cache` or `Pragma: no-cache`.
- **Model / container rollout:** Bump `CACHE_VERSION` (e.g., `herb-150m-<hf_rev>-<ghcr_sha>`) to automatically bust all cached `/v1/systemone` and `/v1/models` entries.

## Examples (`https://herb.ericlewis.ai`)

### Health check
```bash
curl -s https://herb.ericlewis.ai/health | jq
```

### Models
```bash
curl -s https://herb.ericlewis.ai/v1/models | jq
```

### `POST /v1/systemone`
```bash
curl -i -s -X POST https://herb.ericlewis.ai/v1/systemone \
  -H "Content-Type: application/json" \
  -d '{
    "model": "herb-latest",
    "state": "I was charged twice for my subscription this month. Please refund the extra charge.",
    "questions": {
      "billing": {
        "type": "noul",
        "instructions": "Is this message about billing?"
      },
      "tone": {
        "type": "choice",
        "instructions": "What is the tone of this message?",
        "criteria": {
          "angry": "An upset or hostile message",
          "calm": "A neutral or polite message",
          "excited": "An enthusiastic or eager message"
        }
      },
      "urgency": {
        "type": "score",
        "instructions": "How urgent is this message?",
        "criteria": [
          "Can wait",
          "Needs attention this week",
          "Needs attention today"
        ]
      }
    }
  }'
```

### Bypass cache
```bash
curl -i -s -X POST https://herb.ericlewis.ai/v1/systemone \
  -H "Content-Type: application/json" \
  -H "Cache-Control: no-store" \
  -d '{"model":"herb-latest","state":"Double charged!","questions":{"billing":{"type":"noul","instructions":"Is this about billing?"}}}'
```
