# `herb-proxy` (Cloudflare Worker Custom Domain & Deterministic Cache)

Edge proxy and deterministic response cache in front of the Hugging Face Dedicated Inference endpoints (`herb-150m-rs`, `herb-omni`, and `herb-240m-vl`), exposed at `https://herb.ericlewis.ai`.

## Behavior
- **Model-based upstream routing:**
  - `herb-omni-next`, `herb-omni-v4`, `herb-omni-v4-latest`, `ericlewis/herb-omni-next`, `ericlewis/herb-omni-v4` → `HERB_OMNI_NEXT_ENDPOINT_URL` (optional; when unbound, multimodal falls back `HERB_OMNI_V3_ENDPOINT_URL` → `OMNI_UPSTREAM_URL`)
  - `herb-omni-v3`, `herb-omni-v3-latest`, `ericlewis/herb-omni-v3` → `HERB_OMNI_V3_ENDPOINT_URL` (optional)
  - `herb-omni-340m`, `herb-omni`, `ericlewis/herb-omni`, `herb-omni-latest` → `OMNI_UPSTREAM_URL` (`herb-omni` on L4)
  - `herb-240m-vl`, `ericlewis/herb-240m-vl`, `herb-vl-latest` → `VL_UPSTREAM_URL` (optional; omitted when retired)
  - `herb-380m`, `herb-380m-latest`, `ericlewis/herb-380m` (delisted from `/v1/models`):
    - Default / soft deprecation (`HERB_380M_DELIST_MODE` unset or `"alias_150m"`): when `HERB_380M_ENDPOINT_URL` is unset, softly aliases to `UPSTREAM_URL` (`herb-150m`) with response headers `X-Herb-Deprecated: herb-380m` and `X-Herb-Model-Resolved: herb-150m` (preserving backward compat if `HERB_380M_ENDPOINT_URL` is explicitly bound in staging).
    - Strict delist mode (`HERB_380M_DELIST_MODE="410"`): fails closed with HTTP `410 Gone` JSON + CORS.
  - `herb-150m`, `ericlewis/herb-150m`, `herb-latest`, `jev-latest` (or default) → `UPSTREAM_URL` (`herb-150m-rs` on L4)
  - **Opt-in Hybrid Auto-Routing (`herb-hybrid`, `herb-auto`, `herb-hybrid-fast`):**
    - `herb-hybrid` / `herb-auto`: routes multimodal payloads (`assets`, `images`/`image`, `audio`/`audios`, `type: "box"` questions, or multimodal Danger-Zone headers / multipart uploads) to `HERB_OMNI_NEXT_ENDPOINT_URL` (fallback `HERB_OMNI_V3_ENDPOINT_URL` → `OMNI_UPSTREAM_URL`), and pure-text payloads directly to `UPSTREAM_URL` (`herb-150m`).
    - `herb-hybrid-fast`: routes multimodal payloads to `HERB_OMNI_NEXT_ENDPOINT_URL` (fallback `HERB_OMNI_V3_ENDPOINT_URL` → `OMNI_UPSTREAM_URL`), and pure-text payloads to `UPSTREAM_URL` (`herb-150m`).
  - **Multimodal auto-routing:** Any `/v1/systemone` (JSON or `multipart/form-data`) or direct POST carrying `assets`, `images`/`image`, `audio`/`audios`, or a `type: "box"` question automatically routes to `OMNI_UPSTREAM_URL` (`herb-omni`) even when the caller specifies `herb-latest` or `jev-latest` (rewriting forwarded `model` seamlessly while preserving canonical cache keys).
  - Buffered `Uint8Array`/`ArrayBuffer` POST bodies include an explicit `Content-Length` header to avoid chunked framing and Linux 40ms `TCP_DELACK_MIN` stalls.
  - Responses include `X-Herb-Upstream`, `X-Herb-Routed-Target`, and `X-Herb-Route-Reason` (`multimodal_payload | pure_text_payload | explicit_model`).
- **`POST /v1/systemone` (`application/json`, `<= 512 KiB`):** Canonicalizes JSON object keys recursively, hashes `(CACHE_VERSION, upstream, path, query, TypeSafe-Danger-Zone-* headers, canonical_body)` with SHA-256, and caches `200 application/json` responses in Cloudflare's edge `caches.default` under a synthetic `GET` key (`X-Herb-Cache: HIT | MISS | BYPASS | SKIP`). Larger JSON payloads, `Content-Encoding: zstd` payloads, and `multipart/form-data` uploads bypass edge cache (`X-Herb-Cache: PASS`) while still routing by `model` (or `X-Herb-Model`); compressed or >20 MiB streamed requests using proxy-only hybrid/unnormalized aliases fail closed with HTTP `415`.
- **`GET /v1/models`:** Returns aggregated `herb-150m` and `herb-omni-340m` (plus optional `herb-240m-vl` if `VL_UPSTREAM_URL` is configured) entries without waking scaled-to-zero multimodal replicas, cached per PoP for 300s (`CACHE_VERSION`-scoped).
- **`GET /health`:** Never cached (`Cache-Control: no-store`, `X-Herb-Cache: BYPASS`). Supports `?model=herb-omni` / `?model=herb-omni-340m` (or `X-Herb-Model` header).
- **All other routes** (`/`, `/v1/decide`, `/v1/choose`, `/v1/verify`, `/v1/score`, `/v1/ask_many`, `/v1/decide_batch`): Routed by JSON `model` or `X-Herb-Model` header and streamed to upstream (`X-Herb-Cache: PASS`).
- **CORS:** Full preflight (`OPTIONS -> 204`, including `Content-Encoding` and `TypeSafe-Danger-Zone-Audio`) and permissive `Access-Control-Allow-Origin: *` headers on every response, exposing `X-Herb-Cache`, `X-Herb-Upstream`, `X-Herb-Routed-Target`, `X-Herb-Route-Reason`, `X-Herb-Deprecated`, `X-Herb-Model-Resolved`, `X-Herb-Upstream-Ms`, `X-Herb-Cache-Key`, and `Server-Timing`.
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

### Multimodal (`herb-240m-vl` / `herb-omni`)
```bash
curl -i -s "https://herb.ericlewis.ai/health?model=herb-omni"

curl -i -s -X POST https://herb.ericlewis.ai/v1/systemone \
  -F 'request={"model":"herb-omni","state":"Inspect image and audio.","assets":{"img":{"type":"image","format":"png","part":"img"},"clip":{"type":"audio","format":"wav","part":"clip"}},"questions":{"match":{"type":"noul","instructions":"Do the image and audio match?"}}}' \
  -F "img=@chart.png;type=image/png" \
  -F "clip=@clip.wav;type=audio/wav"
```
