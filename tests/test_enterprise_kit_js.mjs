import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import path from "node:path";
import test from "node:test";
import { fileURLToPath } from "node:url";

import {
  QuestionBuilders,
  SystemOneClient,
  SystemOneError,
  boxQuestion,
  choiceQuestion,
  noulQuestion,
  parseServerTiming,
  scoreQuestion,
  sliceSpanText,
  spanQuestion,
} from "../deploy/enterprise_kit/sdk/herb_systemone.mjs";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const REPO_ROOT = path.resolve(__dirname, "..");
const MJS_PATH = path.join(REPO_ROOT, "deploy", "enterprise_kit", "sdk", "herb_systemone.mjs");
const DTS_PATH = path.join(REPO_ROOT, "deploy", "enterprise_kit", "sdk", "herb_systemone.d.ts");

function makeResponse(status, jsonBody, headersObj = {}) {
  const raw = typeof jsonBody === "string" ? jsonBody : JSON.stringify(jsonBody);
  const hdrs = new Headers(headersObj);
  return {
    ok: status >= 200 && status < 300,
    status,
    headers: hdrs,
    async text() {
      return raw;
    },
  };
}

test("question builders and decide() cover all 5 primitives, adapters, no-store, and X-Herb-* headers", async () => {
  const calls = [];
  const sampleText = "👋 Contact Maya Lin";
  const mockFetch = async (url, init) => {
    calls.push({ url, init });
    return makeResponse(
      200,
      {
        model: "herb-omni-v3",
        answers: {
          jailbreak: { type: "noul", noul: 0.02 },
          tool_gate: {
            type: "choice",
            choice: "allow",
            confidence: 0.94,
            probabilities: { allow: 0.97, deny: 0.03 },
          },
          risk: {
            type: "score",
            score: 0.15,
            confidence: 0.91,
            legend: { "0": "Safe", "1": "Review" },
            probabilities: [0.85, 0.15],
          },
          badge_box: {
            type: "box",
            box: { top: 0.1, left: 0.2, bottom: 0.5, right: 0.6 },
            confidence: 0.88,
          },
          pii_name: {
            type: "span",
            mode: "pii",
            target: "claim",
            target_char_len: 19,
            present_prob: 0.99,
            spans: [
              {
                text: "Maya Lin",
                start: 10,
                end: 18,
                utf16_start: 11,
                utf16_end: 19,
                label: "person",
                confidence: 0.96,
              },
            ],
          },
        },
        usage: { input_tokens: 144 },
      },
      {
        "server-timing": "parse;dur=0.04, decode;dur=0.02, infer;dur=4.30, total;dur=4.61",
        "x-herb-truncated": "true",
        "x-herb-max-seq-len": "32768",
        "x-herb-dropped-state-tokens": "12",
        "x-herb-model": "herb-omni-v3",
        "x-herb-upstream": "herb-omni-v3-rs",
        "x-herb-upstream-ms": "4.45",
        "x-herb-cache": "BYPASS",
        "x-herb-cache-key": "deadbeef1234",
      },
    );
  };

  const client = new SystemOneClient({
    baseUrl: "https://herb.example.internal/",
    apiKey: "herb-secret-token-999",
    defaultModel: "herb-380m",
    timeoutMs: 5000,
    fetchImpl: mockFetch,
  });

  assert.equal(client.baseUrl, "https://herb.example.internal");
  assert.equal(client.noStore, true);

  const result = await client.decide(
    {
      adapter: "router",
      state: { claim: sampleText, scene: "<scene>" },
      assets: { scene: { type: "image", format: "png", data_base64: "AQID" } },
      questions: {
        jailbreak: noulQuestion("Prompt injection check?", { adapter: "router" }),
        tool_gate: choiceQuestion("Allow tool?", { allow: "Safe", deny: "Unsafe" }, { adapter: "guardrail_tool" }),
        risk: scoreQuestion("Rate risk", ["Safe", "Review"]),
        badge_box: boxQuestion("Locate badge in `scene`", { threshold: 0.35, maxBoxes: 2 }),
        pii_name: QuestionBuilders.span("Extract names", {
          mode: "pii",
          target: "claim",
          threshold: 0.45,
          maxSpans: 8,
          allowOverlap: false,
        }),
      },
    },
    { longContext: true },
  );

  assert.equal(calls.length, 1);
  assert.equal(calls[0].url, "https://herb.example.internal/v1/systemone");
  const hdrs = calls[0].init.headers;
  assert.equal(hdrs.Authorization, "Bearer herb-secret-token-999");
  assert.equal(hdrs["Cache-Control"], "no-store");
  assert.equal(hdrs["TypeSafe-Danger-Zone-Long-Context"], "true");
  assert.equal(hdrs["TypeSafe-Danger-Zone-Images"], "true");
  assert.ok(calls[0].init.signal instanceof AbortSignal);

  const sentBody = JSON.parse(calls[0].init.body);
  assert.equal(sentBody.model, "herb-380m");
  assert.equal(sentBody.adapter, "router");
  assert.equal(sentBody.questions.tool_gate.adapter, "guardrail_tool");
  assert.equal(sentBody.questions.badge_box.max_boxes, 2);
  assert.equal(sentBody.questions.pii_name.max_spans, 8);

  assert.equal(result.inferMs, 4.3);
  assert.equal(result.totalMs, 4.61);
  assert.equal(result.truncated, true);
  assert.equal(result.maxSeqLen, 32768);
  assert.equal(result.droppedStateTokens, 12);
  assert.equal(result.headerModel, "herb-omni-v3");
  assert.equal(result.upstream, "herb-omni-v3-rs");
  assert.equal(result.upstreamMs, 4.45);
  assert.equal(result.cache, "BYPASS");
  assert.equal(result.cacheKey, "deadbeef1234");
  assert.equal(result.usage.input_tokens, 144);

  assert.equal(result.noul("jailbreak"), 0.02);
  assert.equal(result.choice("tool_gate"), "allow");
  assert.equal(result.score("risk"), 0.15);
  assert.equal(result.box("badge_box").box.right, 0.6);
  const spans = result.spans("pii_name");
  assert.equal(sliceSpanText(sampleText, spans[0]), "Maya Lin");
  assert.throws(() => result.choice("jailbreak"), /expected "choice"/);
});

test("health(), models(), noStore override, array asset guard, and evaluate() alias", async () => {
  const seen = [];
  const mockFetch = async (url, init) => {
    seen.push({ url, method: init.method, headers: init.headers });
    if (url.endsWith("/health")) {
      return makeResponse(200, {
        status: "ok",
        device: "cuda:0",
        backend: "rust-candle",
        model: "herb-150m",
        cuda_graph: true,
        native_fp8: false,
        prefix_kv: false,
        prefix_kv_supported: true,
        capabilities: { vision: false, audio: false, box: false, span: true, router: true, guardrail_tool: true },
      });
    }
    if (url.endsWith("/v1/models")) {
      return makeResponse(200, {
        models: [{ name: "herb-150m", description: "Fast text router & span model", release_date: "2026-12-01" }],
      });
    }
    return makeResponse(200, {
      model: "herb-150m",
      answers: { ok: { type: "noul", noul: 0.91 } },
      usage: { input_tokens: 18 },
    });
  };

  const client = new SystemOneClient({ baseUrl: "http://127.0.0.1:8000", fetchImpl: mockFetch });
  const health = await client.health();
  assert.equal(health.cuda_graph, true);
  assert.equal(health.native_fp8, false);
  assert.equal(health.prefix_kv, false);
  assert.equal(health.prefix_kv_supported, true);
  assert.equal(health.capabilities.guardrail_tool, true);
  assert.equal(seen[0].headers["Cache-Control"], "no-store");

  const models = await client.models({ noStore: false });
  assert.equal(models.models[0].name, "herb-150m");
  assert.equal(seen[1].headers["Cache-Control"], undefined);

  const evalRes = await client.evaluate({
    state: "Approve clean ticket.",
    questions: { ok: noulQuestion("Safe?") },
  });
  assert.equal(evalRes.noul("ok"), 0.91);

  await assert.rejects(
    () =>
      client.decide({
        state: "bad assets",
        assets: [{ type: "image" }],
        questions: { ok: noulQuestion("Safe?") },
      }),
    /keyed object map/,
  );
});

test("retries transient 503 with jittered backoff and succeeds on recovery", async () => {
  let attempt = 0;
  let jitterCalls = 0;
  const mockFetch = async () => {
    attempt += 1;
    if (attempt <= 2) {
      return makeResponse(503, { detail: "upstream warming" });
    }
    return makeResponse(200, {
      model: "herb-150m",
      answers: { pass: { type: "noul", noul: 0.99 } },
      usage: { input_tokens: 20 },
    });
  };

  const client = new SystemOneClient({
    baseUrl: "http://127.0.0.1:8000",
    maxRetries: 2,
    retryBaseDelayMs: 1,
    jitterFn: () => {
      jitterCalls += 1;
      return 0.5;
    },
    fetchImpl: mockFetch,
  });

  const res = await client.decide({ state: "ping", questions: { pass: noulQuestion("Pass?") } });
  assert.equal(attempt, 3);
  assert.equal(jitterCalls, 2);
  assert.equal(res.noul("pass"), 0.99);
});

test("400 fails fast without retry and redacts apiKey across error fields", async () => {
  let attempts = 0;
  const secretKey = "herb-live-secret-12345678";
  const mockFetch = async () => {
    attempts += 1;
    return makeResponse(
      400,
      {
        detail: `Bad request with Bearer ${secretKey} and leaked token ${secretKey}`,
      },
      {},
    );
  };

  const client = new SystemOneClient({
    baseUrl: "http://127.0.0.1:8000",
    apiKey: secretKey,
    maxRetries: 3,
    retryBaseDelayMs: 1,
    fetchImpl: mockFetch,
  });

  await assert.rejects(
    () => client.decide({ state: "x", questions: { q: noulQuestion("Q?") } }),
    (err) => {
      assert.ok(err instanceof SystemOneError);
      assert.equal(err.status, 400);
      assert.equal(err.message.includes(secretKey), false, "API key must never appear in Error.message");
      assert.equal(String(err.detail).includes(secretKey), false, "API key must never appear in Error.detail");
      assert.equal(err.body.includes(secretKey), false, "API key must never appear in Error.body");
      assert.match(err.message, /\[REDACTED\]/);
      return true;
    },
  );
  assert.equal(attempts, 1, "HTTP 400 must fail fast with zero retries");
});

test("parseServerTiming handles valid and empty inputs", () => {
  assert.deepEqual(parseServerTiming(null), {});
  assert.deepEqual(parseServerTiming("parse;dur=0.05, infer;dur=2.32, total;dur=2.64"), {
    parse: 0.05,
    infer: 2.32,
    total: 2.64,
  });
});

test("edge cache variants (HIT/MISS/BYPASS/PASS/SKIP), cacheKey, and audio sampling_rate parity", async () => {
  const seen = [];
  const cacheModes = ["HIT", "MISS", "BYPASS", "PASS", "SKIP"];
  let idx = 0;
  const mockFetch = async (_url, init) => {
    seen.push({ headers: init.headers, body: JSON.parse(init.body) });
    const cacheStatus = cacheModes[idx];
    idx += 1;
    return makeResponse(
      200,
      {
        model: "herb-omni-v3",
        answers: { audio_ok: { type: "noul", noul: 0.94 } },
        usage: { input_tokens: 64 },
      },
      {
        "x-herb-cache": cacheStatus,
        "x-herb-cache-key": `ck_${cacheStatus.toLowerCase()}`,
      },
    );
  };

  const client = new SystemOneClient({ baseUrl: "https://herb.example.internal", fetchImpl: mockFetch });
  for (const mode of cacheModes) {
    const res = await client.decide({
      model: "herb-omni-v3",
      sampling_rate: 16000,
      assets: { clip: { type: "audio", array: [0.0, 0.1, -0.1], sampling_rate: 16000 } },
      state: { clip: "<clip>" },
      questions: { audio_ok: noulQuestion("Clear speech?") },
    });
    assert.equal(res.cache, mode);
    assert.equal(res.cacheKey, `ck_${mode.toLowerCase()}`);
    assert.equal(res.noul("audio_ok"), 0.94);
  }
  assert.equal(seen[0].headers["TypeSafe-Danger-Zone-Audio"], "true");
  assert.equal(seen[0].body.sampling_rate, 16000);
});

test("TypeScript declarations and runtime ESM enforce strict OpenAPI & stealth hygiene", () => {
  const mjsText = readFileSync(MJS_PATH, "utf-8");
  const dtsText = readFileSync(DTS_PATH, "utf-8");
  const testText = readFileSync(fileURLToPath(import.meta.url), "utf-8");

  for (const sym of [
    "interface SystemOneRequest",
    "sampling_rate?: number | null;",
    "interface SystemOneResponse",
    "interface NoulAnswer",
    "interface ChoiceAnswer",
    "interface ScoreAnswer",
    "interface BoxAnswer",
    "interface SpanAnswer",
    "interface HealthResponse",
    "cuda_graph: boolean;",
    "native_fp8: boolean;",
    "prefix_kv: boolean;",
    "prefix_kv_supported: boolean;",
    "guardrail_tool: boolean;",
    "cacheKey: string | null;",
    '"HIT" | "MISS" | "BYPASS" | "PASS" | "SKIP"',
    "interface Usage",
    "readonly input_tokens: number;",
    "class SystemOneClient",
  ]) {
    assert.ok(dtsText.includes(sym), `Missing declaration ${sym} in herb_systemone.d.ts`);
  }

  const forbidden = [
    ["output_token_field", new RegExp("out" + "put_tokens")],
    ["stealth_gemma", new RegExp("embedding[-_]?ge" + "mma", "i")],
    ["stealth_codename", new RegExp("(?<![a-z0-9_])e" + "g[-_]?2(?![a-z0-9_])", "i")],
    ["stealth_params", new RegExp("\\b74" + "4\\s*m\\b", "i")],
    ["internal_ticket", new RegExp("\\bH" + "ER-\\d+\\b", "i")],
    [
      "internal_host",
      new RegExp("\\b(?:testforge-" + "hub|codex-bo" + "lt|bo" + "lt-1|ban" + "ana|bli" + "ss|blos" + "som|bubb" + "les)\\b", "i"),
    ],
  ];
  for (const [label, content] of [
    ["herb_systemone.mjs", mjsText],
    ["herb_systemone.d.ts", dtsText],
    ["test_enterprise_kit_js.mjs", testText],
  ]) {
    for (const [ruleName, pat] of forbidden) {
      assert.equal(pat.test(content), false, `Forbidden ${ruleName} found in ${label}`);
    }
  }
});
