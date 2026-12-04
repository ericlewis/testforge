#!/usr/bin/env node
/**
 * HER-16 Lever C End-to-End Local Staging Dry-Run Harness (ZERO live prod deploy).
 *
 * Wraps `deploy/cf_proxy/src/worker.js` in a real Node HTTP/1.1 server on 127.0.0.1:0,
 * forwards real HTTP requests to two live Rust/Candle `herb-serve` upstreams
 * (local `herb-150m`/`380m` for pure-text + read-only `herb-omni` endpoint for multimodal),
 * verifies routing, header/body model normalization, >512 KiB parity, fail-closed bounds,
 * and collects steady-state p50/p95 latencies across all modalities.
 */

import assert from "node:assert/strict";
import { webcrypto } from "node:crypto";
import fs from "node:fs";
import http from "node:http";
import path from "node:path";
import { Readable } from "node:stream";
import { fileURLToPath } from "node:url";
import zlib from "node:zlib";

if (!globalThis.crypto) {
  globalThis.crypto = webcrypto;
}

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const REPO_ROOT = path.resolve(__dirname, "..");

const RESERVED_HOST_PREFIX_RE = /^(?:codex-)?(?:bunny|bolt|breeze)(?:$|[.-])/i;
const DISALLOWED_DOMAIN_SUFFIXES = [
  "ericlewis.ai",
  "endpoints.huggingface.cloud",
  "hf.space",
  "huggingface.co",
  "workers.dev",
  "typesafe.ai",
];

export function isDisallowedStagingHost(hostname) {
  const host = String(hostname || "")
    .trim()
    .toLowerCase()
    .replace(/\.+$/, "")
    .replace(/^\[|\]$/g, "");
  if (!host) return true;
  if (host.split(".").some((label) => RESERVED_HOST_PREFIX_RE.test(label))) {
    return true;
  }
  return DISALLOWED_DOMAIN_SUFFIXES.some((suffix) => host === suffix || host.endsWith(`.${suffix}`));
}

export function validateStagingEndpoint(rawUrl, label, { required = true } = {}) {
  const trimmed = typeof rawUrl === "string" ? rawUrl.trim() : "";
  if (!trimmed) {
    if (required) {
      throw new Error(`Missing required staging endpoint for ${label} (explicit URL must be provided)`);
    }
    return "";
  }
  let parsed;
  try {
    parsed = new URL(trimmed);
  } catch (err) {
    throw new Error(`Invalid URL for ${label} (${trimmed}): ${err.message}`);
  }
  if (parsed.protocol !== "http:" && parsed.protocol !== "https:") {
    throw new Error(`Unsupported protocol for ${label}: ${parsed.protocol}`);
  }
  if (isDisallowedStagingHost(parsed.hostname)) {
    throw new Error(
      `Refusing reserved/protected or production host for ${label}: ${parsed.hostname} (${trimmed})`,
    );
  }
  return trimmed.replace(/\/+$/, "");
}

export function validateStagingConfig(opts) {
  return {
    ...opts,
    primaryUrl: validateStagingEndpoint(opts.primaryUrl, "--primary-url / UPSTREAM_URL", { required: true }),
    omniUrl: validateStagingEndpoint(opts.omniUrl, "--omni-url / OMNI_UPSTREAM_URL", { required: true }),
    omniNextUrl: validateStagingEndpoint(opts.omniNextUrl, "--omni-next-url / HERB_OMNI_NEXT_ENDPOINT_URL", {
      required: false,
    }),
    herb380mUrl: validateStagingEndpoint(opts.herb380mUrl, "--herb-380m-url / HERB_380M_ENDPOINT_URL", {
      required: false,
    }),
  };
}

export function buildApprovedStagingOrigins(opts, extraUrls = []) {
  const urls = [opts.primaryUrl, opts.omniUrl, opts.omniNextUrl, opts.herb380mUrl, ...extraUrls].filter(Boolean);
  return new Set(urls.map((u) => new URL(u).origin));
}

export function createGuardedStagingFetch(baseFetch, approvedOrigins) {
  const allowed = new Set(approvedOrigins);
  return async function guardedStagingFetch(input, init = {}) {
    const rawUrl = typeof input === "string" ? input : input instanceof URL ? input.toString() : input?.url;
    let parsed;
    try {
      parsed = new URL(String(rawUrl || ""));
    } catch (err) {
      throw new Error(`Refusing outbound staging fetch with invalid URL (${rawUrl}): ${err.message}`);
    }
    if (parsed.protocol !== "http:" && parsed.protocol !== "https:") {
      throw new Error(`Refusing outbound staging fetch with unsupported protocol: ${parsed.protocol}`);
    }
    if (isDisallowedStagingHost(parsed.hostname)) {
      throw new Error(
        `Refusing outbound staging fetch to reserved/protected or production host: ${parsed.hostname} (${parsed.origin})`,
      );
    }
    if (!allowed.has(parsed.origin)) {
      throw new Error(
        `Refusing outbound staging fetch to unapproved origin ${parsed.origin} (allowed: ${Array.from(allowed).join(", ")})`,
      );
    }
    const nextInit = { ...init, redirect: "error" };
    if (typeof Request !== "undefined" && input instanceof Request) {
      const guardedReq = new Request(input, { redirect: "error" });
      return baseFetch(guardedReq, nextInit);
    }
    return baseFetch(input, nextInit);
  };
}

export function assertValidAudioAnswerPayload(jsonBody, questionKey, label) {
  assert.ok(
    jsonBody && typeof jsonBody === "object" && !Array.isArray(jsonBody),
    `${label}: expected JSON object payload`,
  );
  assert.equal(
    jsonBody.model,
    "herb-omni",
    `${label}: expected upstream model "herb-omni", got ${JSON.stringify(jsonBody.model)}`,
  );
  assert.ok(
    jsonBody.answers && typeof jsonBody.answers === "object" && !Array.isArray(jsonBody.answers),
    `${label}: missing answers object in audio response`,
  );
  const ans = jsonBody.answers[questionKey];
  assert.ok(
    ans && typeof ans === "object" && !Array.isArray(ans),
    `${label}: missing answers.${questionKey} in audio response`,
  );
  assert.equal(
    ans.type,
    "noul",
    `${label}: expected answers.${questionKey}.type === "noul", got ${JSON.stringify(ans.type)}`,
  );
  assert.ok(
    typeof ans.noul === "number" && Number.isFinite(ans.noul) && ans.noul >= 0 && ans.noul <= 1,
    `${label}: expected finite answers.${questionKey}.noul in [0, 1], got ${JSON.stringify(ans.noul)}`,
  );
  return ans;
}

export function parseArgs(argv) {
  const opts = {
    workerPath: path.join(REPO_ROOT, "deploy", "cf_proxy", "src", "worker.js"),
    primaryUrl: process.env.UPSTREAM_URL || "",
    omniUrl: process.env.OMNI_UPSTREAM_URL || "",
    omniNextUrl: process.env.HERB_OMNI_NEXT_ENDPOINT_URL || "",
    herb380mUrl: process.env.HERB_380M_ENDPOINT_URL || "",
    iterations: 15,
    warmup: 3,
    jsonOut: "",
    mdOut: "",
  };
  for (let i = 0; i < argv.length; i++) {
    const a = argv[i];
    if (a === "--worker-path" && argv[i + 1]) opts.workerPath = argv[++i];
    else if (a === "--primary-url" && argv[i + 1]) opts.primaryUrl = argv[++i];
    else if (a === "--omni-url" && argv[i + 1]) opts.omniUrl = argv[++i];
    else if (a === "--omni-next-url" && argv[i + 1]) opts.omniNextUrl = argv[++i];
    else if (a === "--herb-380m-url" && argv[i + 1]) opts.herb380mUrl = argv[++i];
    else if (a === "--iterations" && argv[i + 1]) opts.iterations = Number.parseInt(argv[++i], 10);
    else if (a === "--warmup" && argv[i + 1]) opts.warmup = Number.parseInt(argv[++i], 10);
    else if (a === "--json-out" && argv[i + 1]) opts.jsonOut = argv[++i];
    else if (a === "--md-out" && argv[i + 1]) opts.mdOut = argv[++i];
  }
  return opts;
}

function installLocalCache() {
  const store = new Map();
  globalThis.caches = {
    default: {
      async match(req) {
        const hit = store.get(req.url);
        return hit ? hit.clone() : undefined;
      },
      async put(req, res) {
        store.set(req.url, res.clone());
      },
    },
  };
  return store;
}

function makeSolidPng(width = 64, height = 64, rgb = [220, 40, 40]) {
  const crcTable = new Uint32Array(256);
  for (let n = 0; n < 256; n++) {
    let c = n;
    for (let k = 0; k < 8; k++) c = (c & 1) ? 0xedb88320 ^ (c >>> 1) : c >>> 1;
    crcTable[n] = c >>> 0;
  }
  const crc32 = (buf) => {
    let c = 0xffffffff;
    for (const b of buf) c = crcTable[(c ^ b) & 0xff] ^ (c >>> 8);
    return (c ^ 0xffffffff) >>> 0;
  };
  const chunk = (tag, data) => {
    const tagBuf = Buffer.from(tag, "ascii");
    const lenBuf = Buffer.alloc(4);
    lenBuf.writeUInt32BE(data.length, 0);
    const crcBuf = Buffer.alloc(4);
    crcBuf.writeUInt32BE(crc32(Buffer.concat([tagBuf, data])), 0);
    return Buffer.concat([lenBuf, tagBuf, data, crcBuf]);
  };
  const ihdr = Buffer.alloc(13);
  ihdr.writeUInt32BE(width, 0);
  ihdr.writeUInt32BE(height, 4);
  ihdr[8] = 8;
  ihdr[9] = 2;
  const rowSize = 1 + width * 3;
  const raw = Buffer.alloc(height * rowSize);
  for (let y = 0; y < height; y++) {
    const rowOff = y * rowSize;
    raw[rowOff] = 0;
    for (let x = 0; x < width; x++) {
      const pxOff = rowOff + 1 + x * 3;
      raw[pxOff] = rgb[0];
      raw[pxOff + 1] = rgb[1];
      raw[pxOff + 2] = rgb[2];
    }
  }
  return Buffer.concat([
    Buffer.from([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a]),
    chunk("IHDR", ihdr),
    chunk("IDAT", zlib.deflateSync(raw)),
    chunk("IEND", Buffer.alloc(0)),
  ]);
}

function makeSineWav(freq = 440, sampleRate = 16000, durationSec = 0.25) {
  const numSamples = Math.floor(sampleRate * durationSec);
  const data = Buffer.alloc(numSamples * 2);
  for (let i = 0; i < numSamples; i++) {
    const sample = Math.round(16000 * Math.sin((2 * Math.PI * freq * i) / sampleRate));
    data.writeInt16LE(sample, i * 2);
  }
  const header = Buffer.alloc(44);
  header.write("RIFF", 0);
  header.writeUInt32LE(36 + data.length, 4);
  header.write("WAVE", 8);
  header.write("fmt ", 12);
  header.writeUInt32LE(16, 16);
  header.writeUInt16LE(1, 20);
  header.writeUInt16LE(1, 22);
  header.writeUInt32LE(sampleRate, 24);
  header.writeUInt32LE(sampleRate * 2, 28);
  header.writeUInt16LE(2, 32);
  header.writeUInt16LE(16, 34);
  header.write("data", 36);
  header.writeUInt32LE(data.length, 40);
  return Buffer.concat([header, data]);
}

function summarize(values) {
  const sorted = [...values].sort((a, b) => a - b);
  const pct = (q) => sorted[Math.min(sorted.length - 1, Math.floor(q * (sorted.length - 1)))];
  const mean = sorted.reduce((acc, v) => acc + v, 0) / sorted.length;
  return {
    n: sorted.length,
    min_ms: Number(sorted[0].toFixed(2)),
    p50_ms: Number(pct(0.5).toFixed(2)),
    p95_ms: Number(pct(0.95).toFixed(2)),
    max_ms: Number(sorted[sorted.length - 1].toFixed(2)),
    mean_ms: Number(mean.toFixed(2)),
  };
}

async function startLocalProxyServer(worker, getEnv) {
  const pending = [];
  const ctx = {
    waitUntil(promise) {
      pending.push(Promise.resolve(promise));
    },
  };

  const server = http.createServer(async (req, res) => {
    try {
      const origin = `http://${req.headers.host || "127.0.0.1"}`;
      const url = new URL(req.url || "/", origin);
      const headers = new Headers();
      for (const [k, v] of Object.entries(req.headers)) {
        if (v === undefined) continue;
        if (Array.isArray(v)) {
          for (const item of v) headers.append(k, item);
        } else {
          headers.set(k, v);
        }
      }
      const hasBody = req.method !== "GET" && req.method !== "HEAD";
      const fetchReq = new Request(url.toString(), {
        method: req.method,
        headers,
        ...(hasBody ? { body: Readable.toWeb(req), duplex: "half" } : {}),
      });
      const resp = await worker.fetch(fetchReq, getEnv(), ctx);
      const outHeaders = {};
      resp.headers.forEach((value, key) => {
        outHeaders[key] = value;
      });
      const buf = Buffer.from(await resp.arrayBuffer());
      res.writeHead(resp.status, outHeaders);
      res.end(buf);
    } catch (err) {
      res.writeHead(500, { "Content-Type": "application/json" });
      res.end(JSON.stringify({ detail: String(err) }));
    }
  });

  await new Promise((resolve) => server.listen(0, "127.0.0.1", resolve));
  const addr = server.address();
  const baseUrl = `http://127.0.0.1:${addr.port}`;
  return {
    baseUrl,
    async flushCacheTasks() {
      await Promise.allSettled(pending.splice(0, pending.length));
    },
    close: () => new Promise((resolve) => server.close(resolve)),
  };
}

async function httpRequest(baseUrl, pathStr, init = {}, fetchImpl = globalThis.fetch) {
  const t0 = performance.now();
  const resp = await fetchImpl(`${baseUrl}${pathStr}`, { ...init, redirect: "error" });
  const text = await resp.text();
  const wallMs = performance.now() - t0;
  let json = null;
  try {
    json = JSON.parse(text);
  } catch {
    json = null;
  }
  return { status: resp.status, headers: resp.headers, json, text, wallMs };
}

export async function main(argv = process.argv.slice(2), { startProxy = startLocalProxyServer } = {}) {
  const originalFetch = globalThis.fetch;
  const hadCaches = Object.prototype.hasOwnProperty.call(globalThis, "caches");
  const originalCaches = globalThis.caches;
  let proxy = null;

  try {
    const opts = validateStagingConfig(parseArgs(argv));
    const approvedUpstreamOrigins = buildApprovedStagingOrigins(opts);
    const guardedUpstreamFetch = createGuardedStagingFetch(originalFetch, approvedUpstreamOrigins);
    globalThis.fetch = guardedUpstreamFetch;

    const workerMod = await import(opts.workerPath);
    const worker = workerMod.default;
    if (!worker || typeof worker.fetch !== "function") {
      throw new Error(`Invalid Worker module at ${opts.workerPath}: missing default.fetch`);
    }

    installLocalCache();
    let currentEnv = {
      UPSTREAM_URL: opts.primaryUrl.replace(/\/+$/, ""),
      OMNI_UPSTREAM_URL: opts.omniUrl.replace(/\/+$/, ""),
      ...(opts.herb380mUrl ? { HERB_380M_ENDPOINT_URL: opts.herb380mUrl.replace(/\/+$/, "") } : {}),
      CACHE_VERSION: `leverc-dryrun-${Date.now()}`,
      CACHE_TTL_SECONDS: "60",
    };
    const expectedTextTarget = opts.herb380mUrl ? "herb-380m" : "herb-150m";
    const expectedOmniTarget = "herb-omni";

    proxy = await startProxy(worker, () => currentEnv);
    const approvedClientOrigins = buildApprovedStagingOrigins(opts, [proxy.baseUrl]);
    const clientFetch = createGuardedStagingFetch(originalFetch, approvedClientOrigins);
    const req = (baseUrl, pathStr, init = {}) => httpRequest(baseUrl, pathStr, init, clientFetch);
    const checks = [];
    const latencyBench = {};

    const recordCheck = (name, ok, details) => {
      checks.push({ name, ok, ...details });
      assert.ok(ok, `Check failed [${name}]: ${JSON.stringify(details)}`);
    };

    // 1. Direct upstream /health verification & proxy /health + /v1/models
    const primHealth = await req(currentEnv.UPSTREAM_URL, "/health");
    const omniHealth = await req(currentEnv.OMNI_UPSTREAM_URL, "/health");
    const proxyHealth = await req(proxy.baseUrl, "/health");
    const proxyModels = await req(proxy.baseUrl, "/v1/models");
    const modelNames = (proxyModels.json?.models || []).map((m) => m.name);

    recordCheck("upstreams_and_proxy_health", primHealth.status === 200 && omniHealth.status === 200 && proxyHealth.status === 200, {
      primary_health: primHealth.json,
      omni_health: omniHealth.json,
      proxy_health_target: proxyHealth.headers.get("x-herb-routed-target"),
      advertised_models_sample: modelNames.filter((n) =>
        ["herb-150m", "herb-380m", "herb-omni", "herb-hybrid", "herb-auto", "herb-hybrid-fast"].includes(n),
      ),
    });
    assert.ok(modelNames.includes("herb-hybrid") && modelNames.includes("herb-auto") && modelNames.includes("herb-hybrid-fast"));

    // 2. Pure-text hybrid auto-routing (herb-hybrid, herb-auto, herb-hybrid-fast, + strict /v1/decide header rewrite)
    const pureTextChecks = [];
    for (const alias of ["herb-hybrid", "herb-auto", "herb-hybrid-fast"]) {
      const targetForAlias = alias === "herb-hybrid-fast" ? "herb-150m" : expectedTextTarget;
      const r1 = await req(proxy.baseUrl, "/v1/systemone", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          model: alias,
          state: `Invoice #1042 for $${alias.length * 10} marked PAID by Alice.`,
          questions: {
            paid: { type: "noul", instructions: "Was this invoice paid?" },
            owner: { type: "choice", instructions: "Who marked it paid?", criteria: { alice: "Alice", bob: "Bob" } },
            clarity: { type: "score", instructions: "How clear?", criteria: ["Unclear", "Clear"] },
          },
        }),
      });
      await proxy.flushCacheTasks();
      const r2 = await req(proxy.baseUrl, "/v1/systemone", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          model: alias,
          state: `Invoice #1042 for $${alias.length * 10} marked PAID by Alice.`,
          questions: {
            paid: { type: "noul", instructions: "Was this invoice paid?" },
            owner: { type: "choice", instructions: "Who marked it paid?", criteria: { alice: "Alice", bob: "Bob" } },
            clarity: { type: "score", instructions: "How clear?", criteria: ["Unclear", "Clear"] },
          },
        }),
      });
      pureTextChecks.push({
        alias,
        status_miss: r1.status,
        status_hit: r2.status,
        cache_miss: r1.headers.get("x-herb-cache"),
        cache_hit: r2.headers.get("x-herb-cache"),
        routed_target: r1.headers.get("x-herb-routed-target"),
        route_reason: r1.headers.get("x-herb-route-reason"),
        upstream_model: r1.json?.model,
      });
      assert.equal(r1.status, 200, `r1 failed (${r1.status}): ${r1.text}`);
      assert.equal(r2.status, 200, `r2 failed (${r2.status}): ${r2.text}`);
      assert.equal(r1.headers.get("x-herb-cache"), "MISS");
      assert.equal(r2.headers.get("x-herb-cache"), "HIT");
      assert.equal(r1.headers.get("x-herb-routed-target"), targetForAlias);
      assert.equal(r1.headers.get("x-herb-route-reason"), "pure_text_payload");
    }

    // Strict-origin header normalization on /v1/decide (X-Herb-Model: herb-hybrid, omitted body model)
    const rDirect = await req(proxy.baseUrl, "/v1/decide", {
      method: "POST",
      headers: { "Content-Type": "application/json", "X-Herb-Model": "herb-hybrid" },
      body: JSON.stringify({
        state: "Order delivered to front porch at 10:15am.",
        questions: { delivered: { type: "noul", instructions: "Was the order delivered?" } },
      }),
    });
    assert.equal(rDirect.status, 200);
    assert.equal(rDirect.headers.get("x-herb-routed-target"), expectedTextTarget);
    assert.equal(rDirect.headers.get("x-herb-route-reason"), "pure_text_payload");
    recordCheck("pure_text_hybrid_and_header_rewrite", true, {
      runs: pureTextChecks,
      direct_decide: {
        status: rDirect.status,
        routed_target: rDirect.headers.get("x-herb-routed-target"),
        upstream_model: rDirect.json?.model,
      },
    });

    // 3. Multimodal routing: inline PNG + box, inline WAV audio, multipart/form-data, Danger-Zone headers
    const pngB64 = makeSolidPng(64, 64, [220, 40, 40]).toString("base64");
    const wavB64 = makeSineWav(440, 16000, 0.25).toString("base64");

    const rImg = await req(proxy.baseUrl, "/v1/systemone", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        model: "herb-hybrid",
        state: { scene: "img0", note: "Red target box check" },
        assets: { img0: { type: "image", format: "png", data_base64: pngB64 } },
        questions: {
          has_red: { type: "noul", instructions: "Is there a red object in `scene`?" },
          loc: { type: "box", instructions: "Locate the red target in `scene`." },
        },
      }),
    });
    assert.equal(rImg.status, 200);
    assert.equal(rImg.headers.get("x-herb-routed-target"), expectedOmniTarget);
    assert.equal(rImg.headers.get("x-herb-route-reason"), "multimodal_payload");
    assert.equal(rImg.json?.answers?.loc?.type, "box");

    const rAudio = await req(proxy.baseUrl, "/v1/systemone", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        model: "herb-auto",
        state: { clip: "aud0", note: "440Hz sine tone" },
        assets: { aud0: { type: "audio", format: "wav", data_base64: wavB64 } },
        questions: {
          tone: { type: "noul", instructions: "Is an audible tone present in `clip`?" },
        },
      }),
    });
    assert.equal(rAudio.status, 200);
    assert.equal(rAudio.headers.get("x-herb-routed-target"), expectedOmniTarget);
    assert.equal(rAudio.headers.get("x-herb-route-reason"), "multimodal_payload");
    const rAudioAns = assertValidAudioAnswerPayload(rAudio.json, "tone", "check_audio");

    const fd = new FormData();
    fd.append(
      "request",
      JSON.stringify({
        model: "herb-hybrid",
        state: { scene: "img_mp", note: "Multipart hybrid staging test" },
        assets: { img_mp: { type: "image", format: "png", part: "frame" } },
        questions: {
          present: { type: "noul", instructions: "Is frame clear?" },
          box_mp: { type: "box", instructions: "Locate region in `scene`." },
        },
      }),
    );
    fd.append("frame", new Blob([makeSolidPng(48, 48, [40, 200, 40])], { type: "image/png" }), "frame.png");
    const rMp = await req(proxy.baseUrl, "/v1/systemone", {
      method: "POST",
      headers: { "X-Herb-Model": "herb-hybrid" },
      body: fd,
    });
    assert.equal(rMp.status, 200);
    assert.equal(rMp.headers.get("x-herb-routed-target"), expectedOmniTarget);
    assert.equal(rMp.headers.get("x-herb-route-reason"), "multimodal_payload");
    assert.equal(rMp.json?.answers?.box_mp?.type, "box");

    const rDzAudio = await req(proxy.baseUrl, "/v1/decide", {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
        "X-Herb-Model": "herb-hybrid",
        "TypeSafe-Danger-Zone-Audio": "true",
      },
      body: JSON.stringify({
        model: "herb-hybrid",
        state: "Danger-Zone audio header routing test",
        questions: { q: { type: "noul", instructions: "Is this multimodal-routed?" } },
      }),
    });
    assert.equal(rDzAudio.status, 200);
    assert.equal(rDzAudio.headers.get("x-herb-routed-target"), expectedOmniTarget);
    assert.equal(rDzAudio.headers.get("x-herb-route-reason"), "multimodal_payload");
    const rDzAudioAns = assertValidAudioAnswerPayload(rDzAudio.json, "q", "check_danger_zone_audio");

    recordCheck("multimodal_image_box_audio_multipart_dz", true, {
      image_box: {
        status: rImg.status,
        target: rImg.headers.get("x-herb-routed-target"),
        box: rImg.json?.answers?.loc,
      },
      audio: {
        status: rAudio.status,
        target: rAudio.headers.get("x-herb-routed-target"),
        answer: rAudioAns,
      },
      multipart: {
        status: rMp.status,
        target: rMp.headers.get("x-herb-routed-target"),
        box: rMp.json?.answers?.box_mp,
      },
      danger_zone_audio: {
        status: rDzAudio.status,
        target: rDzAudio.headers.get("x-herb-routed-target"),
        reason: rDzAudio.headers.get("x-herb-route-reason"),
        answer: rDzAudioAns,
      },
    });

    // 4. >512 KiB (~600 KiB) parity across pure-text & multimodal + header/body normalization
    const bigPad = "parity ".repeat(90_000); // ~630 KB
    assert.ok(Buffer.byteLength(bigPad) > 512 * 1024);

    const rBigText = await req(proxy.baseUrl, "/v1/systemone", {
      method: "POST",
      headers: { "Content-Type": "application/json", "X-Herb-Model": "herb-hybrid" },
      body: JSON.stringify({
        model: "herb-hybrid",
        state: `Contract terms summary. ${bigPad}`,
        questions: { q: { type: "noul", instructions: "Does state mention contract terms?" } },
      }),
    });
    assert.equal(rBigText.status, 200);
    assert.equal(rBigText.headers.get("x-herb-cache"), "PASS");
    assert.equal(rBigText.headers.get("x-herb-routed-target"), expectedTextTarget);
    assert.equal(rBigText.headers.get("x-herb-route-reason"), "pure_text_payload");

    const rBigOmni = await req(proxy.baseUrl, "/v1/systemone", {
      method: "POST",
      headers: { "Content-Type": "application/json", "X-Herb-Model": "herb-omni" },
      body: JSON.stringify({
        model: "jev-latest",
        state: `Parity multimodal check >512 KiB. ${bigPad}`,
        questions: { q: { type: "noul", instructions: "Is this valid?" } },
      }),
    });
    assert.equal(rBigOmni.status, 200);
    assert.equal(rBigOmni.headers.get("x-herb-cache"), "PASS");
    assert.equal(rBigOmni.headers.get("x-herb-routed-target"), expectedOmniTarget);
    assert.equal(rBigOmni.json?.model, "herb-omni");

    recordCheck("above_512kib_parity", true, {
      payload_bytes_approx: Buffer.byteLength(bigPad),
      big_text: {
        status: rBigText.status,
        cache: rBigText.headers.get("x-herb-cache"),
        target: rBigText.headers.get("x-herb-routed-target"),
        truncated: rBigText.headers.get("x-herb-truncated"),
      },
      big_omni_jev_alias_rewrite: {
        status: rBigOmni.status,
        cache: rBigOmni.headers.get("x-herb-cache"),
        target: rBigOmni.headers.get("x-herb-routed-target"),
        upstream_model: rBigOmni.json?.model,
      },
    });

    // 5. Fail-closed boundary checks (unknown X-Herb-Model -> 400, compressed hybrid -> 415)
    const rUnknown = await req(proxy.baseUrl, "/v1/decide", {
      method: "POST",
      headers: { "Content-Type": "application/json", "X-Herb-Model": "not-a-model" },
      body: JSON.stringify({ state: "x", questions: { q: { type: "noul", instructions: "x?" } } }),
    });
    const rGzipHybrid = await req(proxy.baseUrl, "/v1/systemone", {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
        "Content-Encoding": "gzip",
        "X-Herb-Model": "herb-hybrid",
      },
      body: zlib.gzipSync(Buffer.from("{}")),
    });
    assert.equal(rUnknown.status, 400);
    assert.equal(rGzipHybrid.status, 415);
    recordCheck("fail_closed_boundaries", true, {
      unknown_model_status: rUnknown.status,
      compressed_hybrid_status: rGzipHybrid.status,
    });

    // 6. Optional check when HERB_OMNI_NEXT_ENDPOINT_URL is probed against omni upstream
    let omniNextCatalogCheck = null;
    if (opts.omniNextUrl) {
      const savedEnv = currentEnv;
      currentEnv = { ...savedEnv, HERB_OMNI_NEXT_ENDPOINT_URL: opts.omniNextUrl.replace(/\/+$/, "") };
      const rNext = await req(proxy.baseUrl, "/v1/systemone", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          model: "herb-hybrid",
          state: { scene: "img0" },
          assets: { img0: { type: "image", format: "png", data_base64: pngB64 } },
          questions: { q: { type: "noul", instructions: "Visible?" } },
        }),
      });
      currentEnv = savedEnv;
      omniNextCatalogCheck = {
        proxy_routed_target: rNext.headers.get("x-herb-routed-target"),
        upstream_status: rNext.status,
        upstream_detail: rNext.json?.detail || rNext.json?.model || rNext.text.slice(0, 160),
      };
    }

    // 7. Steady-state end-to-end latency probes (bypass read cache with no-store header so every probe hits upstream)
    const workloads = [
      [
        "text_hybrid_3q",
        () => ({
          url: "/v1/systemone",
          init: {
            method: "POST",
            headers: { "Content-Type": "application/json", "Cache-Control": "no-store" },
            body: JSON.stringify({
              model: "herb-hybrid",
              state: "The invoice total is $42.00 and was marked PAID by Alice.",
              questions: {
                paid: { type: "noul", instructions: "Was it paid?" },
                owner: { type: "choice", instructions: "Who marked it?", criteria: { alice: "Alice", bob: "Bob" } },
                score: { type: "score", instructions: "Clarity?", criteria: ["Low", "High"] },
              },
            }),
          },
          expectedTarget: expectedTextTarget,
        }),
      ],
      [
        "text_hybrid_11q_same_state",
        () => ({
          url: "/v1/systemone",
          init: {
            method: "POST",
            headers: { "Content-Type": "application/json", "Cache-Control": "no-store" },
            body: JSON.stringify({
              model: "herb-hybrid",
              state: "Expense receipt $18.50 coffee meeting on Monday; manager approved in Slack.",
              questions: {
                q0: { type: "noul", instructions: "Approved?" },
                ...Object.fromEntries(
                  Array.from({ length: 10 }, (_, idx) => [
                    `s${idx + 1}`,
                    { type: "noul", instructions: `Check rule ${idx + 1}?` },
                  ]),
                ),
              },
            }),
          },
          expectedTarget: expectedTextTarget,
        }),
      ],
      [
        "text_hybrid_600k",
        () => ({
          url: "/v1/systemone",
          init: {
            method: "POST",
            headers: { "Content-Type": "application/json", "Cache-Control": "no-store" },
            body: JSON.stringify({
              model: "herb-hybrid",
              state: `Large state header. ${bigPad}`,
              questions: { q: { type: "noul", instructions: "Valid state?" } },
            }),
          },
          expectedTarget: expectedTextTarget,
        }),
      ],
      [
        "image_box_hybrid",
        () => ({
          url: "/v1/systemone",
          init: {
            method: "POST",
            headers: { "Content-Type": "application/json", "Cache-Control": "no-store" },
            body: JSON.stringify({
              model: "herb-hybrid",
              state: { scene: "img0", caption: "Red square target" },
              assets: { img0: { type: "image", format: "png", data_base64: pngB64 } },
              questions: {
                present: { type: "noul", instructions: "Red target visible?" },
                box: { type: "box", instructions: "Locate target in `scene`." },
              },
            }),
          },
          expectedTarget: expectedOmniTarget,
        }),
      ],
      [
        "audio_hybrid",
        () => ({
          url: "/v1/systemone",
          init: {
            method: "POST",
            headers: { "Content-Type": "application/json", "Cache-Control": "no-store" },
            body: JSON.stringify({
              model: "herb-auto",
              state: { clip: "aud0", note: "440Hz tone" },
              assets: { aud0: { type: "audio", format: "wav", data_base64: wavB64 } },
              questions: { tone: { type: "noul", instructions: "Tone audible in `clip`?" } },
            }),
          },
          expectedTarget: expectedOmniTarget,
        }),
      ],
      [
        "multipart_image_box_hybrid",
        () => {
          const mfd = new FormData();
          mfd.append(
            "request",
            JSON.stringify({
              model: "herb-hybrid",
              state: { scene: "img_mp", note: "Multipart latency check" },
              assets: { img_mp: { type: "image", format: "png", part: "frame" } },
              questions: {
                ok: { type: "noul", instructions: "Clear?" },
                box: { type: "box", instructions: "Locate in `scene`." },
              },
            }),
          );
          mfd.append("frame", new Blob([makeSolidPng(64, 64, [20, 40, 220])], { type: "image/png" }), "frame.png");
          return {
            url: "/v1/systemone",
            init: {
              method: "POST",
              headers: { "X-Herb-Model": "herb-hybrid", "Cache-Control": "no-store" },
              body: mfd,
            },
            expectedTarget: expectedOmniTarget,
          };
        },
      ],
    ];

    for (const [name, buildReq] of workloads) {
      for (let w = 0; w < opts.warmup; w++) {
        const spec = buildReq();
        const r = await req(proxy.baseUrl, spec.url, spec.init);
        assert.equal(r.status, 200, `warmup ${name} failed: ${r.status} ${r.text}`);
        assert.equal(r.headers.get("x-herb-routed-target"), spec.expectedTarget);
        if (name === "audio_hybrid") {
          assertValidAudioAnswerPayload(r.json, "tone", `warmup_${name}_${w}`);
        }
      }
      const wallSamples = [];
      const upSamples = [];
      let lastTiming = "";
      let routedTarget = "";
      for (let i = 0; i < opts.iterations; i++) {
        const spec = buildReq();
        const r = await req(proxy.baseUrl, spec.url, spec.init);
        assert.equal(r.status, 200, `bench ${name} iter ${i} failed: ${r.status} ${r.text}`);
        routedTarget = r.headers.get("x-herb-routed-target") || "";
        assert.equal(routedTarget, spec.expectedTarget);
        if (name === "audio_hybrid") {
          assertValidAudioAnswerPayload(r.json, "tone", `bench_${name}_${i}`);
        }
        wallSamples.push(r.wallMs);
        const upMs = Number.parseFloat(r.headers.get("x-herb-upstream-ms") || "");
        if (Number.isFinite(upMs)) upSamples.push(upMs);
        lastTiming = r.headers.get("server-timing") || "";
      }
      latencyBench[name] = {
        routed_target: routedTarget,
        proxy_e2e: summarize(wallSamples),
        upstream_ms_header: upSamples.length > 0 ? summarize(upSamples) : null,
        last_server_timing: lastTiming,
      };
    }

    const report = {
      timestamp_utc: new Date().toISOString(),
      live_prod_deploy: false,
      config: {
        primary_url: currentEnv.UPSTREAM_URL,
        omni_url: currentEnv.OMNI_UPSTREAM_URL,
        herb_380m_url: currentEnv.HERB_380M_ENDPOINT_URL || null,
        warmup: opts.warmup,
        iterations: opts.iterations,
      },
      checks,
      ...(omniNextCatalogCheck ? { omni_next_catalog_probe: omniNextCatalogCheck } : {}),
      latency_ms: latencyBench,
    };

    const jsonText = `${JSON.stringify(report, null, 2)}\n`;
    if (opts.jsonOut) {
      fs.mkdirSync(path.dirname(opts.jsonOut), { recursive: true });
      fs.writeFileSync(opts.jsonOut, jsonText, "utf8");
    }
    if (opts.mdOut) {
      const mdLines = [
        "# HER-16 Lever C End-to-End Local Staging Dry-Run Receipt",
        "",
        `- **Timestamp (UTC):** \`${report.timestamp_utc}\``,
        `- **Live Prod Deploy:** \`false\` (local Node HTTP wrapper around \`deploy/cf_proxy/src/worker.js\`)`,
        `- **Primary Text Upstream:** \`${report.config.primary_url}\` (\`${expectedTextTarget}\`)`,
        `- **Multimodal Omni Upstream:** \`${report.config.omni_url}\` (\`${expectedOmniTarget}\`)`,
        "",
        "## Functional & Parity Checks",
        "",
        "| Check | Result | Target / Notes |",
        "| :--- | :--- | :--- |",
        ...checks.map((c) => `| \`${c.name}\` | ${c.ok ? "PASS" : "FAIL"} | \`${JSON.stringify(c)}\` |`),
        "",
        "## End-to-End Proxy Latency (`warmup=" + opts.warmup + "`, `n=" + opts.iterations + "`)",
        "",
        "| Workload | Routed Target | Proxy p50 (ms) | Proxy p95 (ms) | Proxy min (ms) | Upstream p50 (ms) |",
        "| :--- | :--- | ---: | ---: | ---: | ---: |",
        ...Object.entries(latencyBench).map(([k, v]) => {
          const up = v.upstream_ms_header ? `${v.upstream_ms_header.p50_ms}` : "n/a";
          return `| \`${k}\` | \`${v.routed_target}\` | ${v.proxy_e2e.p50_ms} | ${v.proxy_e2e.p95_ms} | ${v.proxy_e2e.min_ms} | ${up} |`;
        }),
      ];
      if (omniNextCatalogCheck) {
        mdLines.push(
          "",
          "## `HERB_OMNI_NEXT_ENDPOINT_URL` Catalog Compatibility Probe",
          "",
          `- Routed Target: \`${omniNextCatalogCheck.proxy_routed_target}\`, Upstream Status: \`${omniNextCatalogCheck.upstream_status}\`, Detail: \`${omniNextCatalogCheck.upstream_detail}\``,
        );
      }
      fs.mkdirSync(path.dirname(opts.mdOut), { recursive: true });
      fs.writeFileSync(opts.mdOut, `${mdLines.join("\n")}\n`, "utf8");
    }

    console.log(jsonText);
  } finally {
    globalThis.fetch = originalFetch;
    if (hadCaches) {
      globalThis.caches = originalCaches;
    } else {
      delete globalThis.caches;
    }
    if (proxy) {
      await proxy.close();
    }
  }
}

const isDirectExecution =
  Boolean(process.argv[1]) && fs.realpathSync(process.argv[1]) === fs.realpathSync(fileURLToPath(import.meta.url));

if (isDirectExecution) {
  main().catch((err) => {
    console.error(err);
    process.exit(1);
  });
}
