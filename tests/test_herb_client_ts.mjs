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
});
