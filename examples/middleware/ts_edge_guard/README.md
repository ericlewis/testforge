# Herb TypeScript Edge Guard Middleware (`fetch`-only)

Zero-dependency ESM TypeScript middleware for **Node 18+, Cloudflare Workers, Vercel Edge, Hono, and Next.js Edge** using `POST /v1/systemone` (`model: "herb-150m"`).

## What It Does

1. **Pre-call (`<4 ms` `adapter: "router"`):** Checks `jailbreak`, `hazard`, and `tool_need` in a single parallel pass (with optional `mode: "pii"` prompt redaction). Blocks jailbreaks/hazards *before* your LLM is ever invoked.
2. **Post-call (`<4 ms` `type: "span"`):** Runs `pii` (and `hallucination` + `evidence` when `sourceContext` is provided) in one parallel call, redacting PII safely with `utf16_start` / `utf16_end` offsets (non-BMP emoji safe).
3. **Zero decode tokens:** Every Herb call emits `usage: {"input_tokens": N}` only and forwards `Server-Timing` / `X-Herb-Timing` telemetry.

## Quickstart

```ts
import { createHerbEdgeGuard } from "./herb_edge_guard.ts";

const guard = createHerbEdgeGuard({
  baseUrl: process.env.HERB_BASE_URL ?? "https://herb.ericlewis.ai",
  apiKey: process.env.HERB_API_KEY,
  redactPromptPii: true,
});

const result = await guard.guardChatTurn({
  prompt: "Hi 🚀 please summarize invoice INV-824.",
  sourceContext: "Invoice INV-824 was approved on Oct 16.",
  callLlm: async (safePrompt) => `Approved on Oct 16 for ${safePrompt}`,
});

console.log({ blocked: result.blocked, xHerbTiming: result.xHerbTiming, answer: result.answer });
```
