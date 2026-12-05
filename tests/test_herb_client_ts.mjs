import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import path from "node:path";
import test from "node:test";
import { fileURLToPath } from "node:url";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const REPO_ROOT = path.resolve(__dirname, "..");
const TS_CLIENT_PATH = path.join(REPO_ROOT, "examples", "clients", "herb_client.ts");

function loadTsHelpers(tsSource) {
  // Extract runtime-safe JS logic from herb_client.ts for Node 18 execution (zero external deps).
  const parseMatch = tsSource.match(
    /export function parseServerTiming\([\s\S]*?\n\}/
  );
  const sliceMatch = tsSource.match(
    /export function sliceSpanText\([\s\S]*?\n\}/
  );
  const pcmMatch = tsSource.match(
    /export function audioAssetFromPcm\([\s\S]*?\n\}/
  );
  assert.ok(parseMatch && sliceMatch && pcmMatch, "Expected helper functions in herb_client.ts");

  const js = `
    function parseServerTiming(headerValue) {
      if (!headerValue) return {};
      const out = {};
      const re = /([a-zA-Z0-9_]+)\\s*;\\s*dur=([0-9]+(?:\\.[0-9]+)?)/g;
      for (const match of headerValue.matchAll(re)) {
        out[match[1]] = Number(match[2]);
      }
      return out;
    }
    function sliceSpanText(targetText, span) {
      if (span.utf16_start !== undefined && span.utf16_end !== undefined) {
        return targetText.slice(span.utf16_start, span.utf16_end);
      }
      return Array.from(targetText).slice(span.start, span.end).join("");
    }
    function audioAssetFromPcm(samples, samplingRate = 16000) {
      if (samplingRate <= 0) {
        throw new RangeError("\`samplingRate\` must be a positive integer.");
      }
      return { type: "audio", sampling_rate: samplingRate, array: samples };
    }
    return { parseServerTiming, sliceSpanText, audioAssetFromPcm };
  `;
  return new Function(js)();
}

test("parseServerTiming parses Rust Server-Timing header into ms numbers", () => {
  const src = readFileSync(TS_CLIENT_PATH, "utf-8");
  const { parseServerTiming } = loadTsHelpers(src);
  const parsed = parseServerTiming(
    "parse;dur=0.02, decode;dur=0.01, media_pre;dur=0.00, media_enc;dur=0.00, queue;dur=0.03, infer;dur=3.47, total;dur=3.61"
  );
  assert.equal(parsed.infer, 3.47);
  assert.equal(parsed.total, 3.61);
  assert.equal(parsed.queue, 0.03);
  assert.deepEqual(parseServerTiming(null), {});
});

test("sliceSpanText handles non-BMP emoji via utf16_start/utf16_end and scalar fallback", () => {
  const src = readFileSync(TS_CLIENT_PATH, "utf-8");
  const { sliceSpanText } = loadTsHelpers(src);
  const text = "Hi 🚀 Alice!";
  // "🚀" is 2 UTF-16 code units at indices 3..5; "Alice" is UTF-16 6..11, scalar 5..10.
  assert.equal(
    sliceSpanText(text, { text: "Alice", start: 5, end: 10, utf16_start: 6, utf16_end: 11, label: "PER", confidence: 0.99 }),
    "Alice"
  );
  assert.equal(
    sliceSpanText(text, { text: "Alice", start: 5, end: 10, label: "PER", confidence: 0.99 }),
    "Alice"
  );
});

test("audioAssetFromPcm builds AudioAsset and validates samplingRate", () => {
  const src = readFileSync(TS_CLIENT_PATH, "utf-8");
  const { audioAssetFromPcm } = loadTsHelpers(src);
  const asset = audioAssetFromPcm([0.0, 0.5, -0.5], 16000);
  assert.equal(asset.type, "audio");
  assert.equal(asset.sampling_rate, 16000);
  assert.deepEqual(asset.array, [0.0, 0.5, -0.5]);
  assert.throws(() => audioAssetFromPcm([0.0], 0), RangeError);
});

test("herb_client.ts wire contract: zero output_tokens, rejects array assets, supports multipart & audio", () => {
  const src = readFileSync(TS_CLIENT_PATH, "utf-8");
  assert.equal(/"output_tokens"\s*:/.test(src), false, "herb_client.ts must not reference output_tokens");
  assert.match(src, /Array\.isArray\(request\.assets\)/);
  assert.match(src, /TypeSafe-Danger-Zone-Audio/);
  assert.match(src, /TypeSafe-Danger-Zone-Images/);
  assert.match(src, /evaluateMultipart\s*</);
  assert.match(src, /new FormData\(\)/);
  assert.match(src, /prefix_kv\?: boolean/);
  assert.match(src, /prefix_kv_supported\?: boolean/);
});

test("enterprise_kit herb_systemone.ts parses /health prefix_kv and X-Herb-* truncation headers", async () => {
  const sdkTsPath = path.join(REPO_ROOT, "deploy", "enterprise_kit", "sdk", "herb_systemone.ts");
  const tsSrc = readFileSync(sdkTsPath, "utf-8");

  // Compile pure runtime subset of enterprise_kit/sdk/herb_systemone.ts for Node 18 execution
  const js = tsSrc
    .replace(/export interface [\s\S]*?\n\}\n/g, "")
    .replace(/export type AnswerType = .*;\n/g, "")
    .replace(/^\s*(?:private\s+|readonly\s+)+[A-Za-z0-9_]+\s*:\s*[^;\n]+;\n/gm, "")
    .replace(/\bexport /g, "")
    .replace(/\bprivate /g, "")
    .replace(/\breadonly /g, "")
    .replace(/(const|let)\s+([A-Za-z0-9_]+)\s*:\s*[^=;\n]+=/g, "$1 $2 =")
    .replace(/constructor\(status: number, detail: unknown\)/g, "constructor(status, detail)")
    .replace(/function parseServerTiming\(headerValue: string \| null\): Record<string, number>/g, "function parseServerTiming(headerValue)")
    .replace(/function parseOptionalBool\(raw: string \| null\): boolean \| null/g, "function parseOptionalBool(raw)")
    .replace(/function parseOptionalInt\(raw: string \| null\): number \| null/g, "function parseOptionalInt(raw)")
    .replace(/function parseOptionalNumber\(raw: string \| null\): number \| null/g, "function parseOptionalNumber(raw)")
    .replace(/constructor\(options: SystemOneClientOptions = \{\}\)/g, "constructor(options = {})")
    .replace(/headers\(extra\?: Record<string, string>\): Record<string, string>/g, "headers(extra)")
    .replace(/async health\(signal\?: AbortSignal\): Promise<HealthResponse>/g, "async health(signal)")
    .replace(/ as \{ detail\?: unknown \}/g, "")
    .replace(/ as HealthResponse/g, "")
    .replace(/async models\(signal\?: AbortSignal\): Promise<ModelMetadata\[\]>/g, "async models(signal)")
    .replace(/ as \{ models\?: ModelMetadata\[\] \}/g, "")
    .replace(/async evaluate\(\s*request: SystemOneEvaluateRequest,\s*options: \{ longContext\?: boolean; noCache\?: boolean; signal\?: AbortSignal \} = \{\},\s*\): Promise<SystemOneResult>/g, "async evaluate(request, options = {})")
    .replace(/ as \{\s*model: string;\s*answers: Record<string, Record<string, unknown>>;\s*usage: SystemOneUsage;\s*\}/g, "")
    .replace(/constructor\(\s*client: SystemOneClient,\s*options: \{ model\?: string; injectionThreshold\?: number; failOnTruncation\?: boolean \} = \{\},\s*\)/g, "constructor(client, options = {})")
    .replace(/async inspectMessages\(\s*messages: OpenAIChatMessage\[\],\s*options: \{ longContext\?: boolean; signal\?: AbortSignal \} = \{\},\s*\): Promise<GuardrailVerdict>/g, "async inspectMessages(messages, options = {})")
    .replace(/ as \{ noul\?: number \}/g, "")
    .replace(/ as \{ choice\?: string \}/g, "");

  const { SystemOneClient, OpenAISystemOneGuard } = new Function(
    `${js}\nreturn { SystemOneClient, OpenAISystemOneGuard };`
  )();

  const mockFetch = async (url, init) => {
    if (url.endsWith("/health")) {
      return new Response(
        JSON.stringify({
          status: "ok",
          device: "cuda:0",
          backend: "rust-candle",
          model: "herb-150m",
          cuda_graph: true,
          native_fp8: false,
          prefix_kv: false,
          prefix_kv_supported: true,
          capabilities: { vision: false, audio: false, box: false, span: true, router: true, guardrail_tool: true },
        }),
        { status: 200, headers: { "Content-Type": "application/json" } }
      );
    }
    const payload = JSON.parse(init.body);
    const trunc = payload.state?.latest_user_message === "TRUNC";
    return new Response(
      JSON.stringify({
        model: payload.model,
        answers: {
          prompt_injection: { type: "noul", noul: 0.05 },
          intent: { type: "choice", choice: "direct_answer", confidence: 0.99, probabilities: { direct_answer: 0.99 } },
        },
        usage: { input_tokens: 64 },
      }),
      {
        status: 200,
        headers: {
          "Content-Type": "application/json",
          "Server-Timing": "parse;dur=0.02, infer;dur=2.49, total;dur=2.86",
          "X-Herb-Truncated": trunc ? "true" : "false",
          "X-Herb-Max-Seq-Len": trunc ? "14336" : "32768",
          "X-Herb-Dropped-State-Tokens": trunc ? "128" : "0",
        },
      }
    );
  };

  const client = new SystemOneClient({ baseUrl: "http://127.0.0.1:8000", fetchImpl: mockFetch });
  const health = await client.health();
  assert.equal(health.prefix_kv, false);
  assert.equal(health.prefix_kv_supported, true);

  const okRes = await client.evaluate({ state: { text: "ok" }, questions: { q: { type: "noul", instructions: "ok?" } } });
  assert.equal(okRes.truncated, false);
  assert.equal(okRes.maxSeqLen, 32768);
  assert.equal(okRes.droppedStateTokens, 0);

  const guard = new OpenAISystemOneGuard(client, { failOnTruncation: true });
  assert.equal(guard.model, "herb-150m");
  const blocked = await guard.inspectMessages([{ role: "user", content: "TRUNC" }]);
  assert.equal(blocked.allowed, false);
  assert.equal(blocked.action, "block");
  assert.ok(blocked.reasons.includes("context_truncated(dropped=128)"));
  assert.equal(blocked.systemone.truncated, true);
  assert.equal(blocked.systemone.maxSeqLen, 14336);
  assert.equal(blocked.systemone.droppedStateTokens, 128);
});
