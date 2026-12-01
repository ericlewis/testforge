#!/usr/bin/env node
/**
 * Live end-to-end smoke & parity verifier for https://herb.ericlewis.ai (`herb-proxy` + HF endpoints).
 * Checks: /health, /v1/models, OPTIONS CORS, Payload 1 (jev-latest rich criteria),
 * Payload 2 (jev-latest + assets + box auto-route to herb-omni), multipart auto-route,
 * cache MISS->HIT, and herb-omni Server-Timing `parse;dur` spike rate.
 *
 * Usage:
 *   node deploy/cf_proxy/smoke_live.mjs [--url https://herb.ericlewis.ai] [--parse-runs 12]
 */
import assert from "node:assert/strict";
import { deflateSync } from "node:zlib";

function parseArgs(argv) {
  let url = "https://herb.ericlewis.ai";
  let parseRuns = 12;
  for (let i = 0; i < argv.length; i++) {
    if (argv[i] === "--url" && argv[i + 1]) url = argv[++i].replace(/\/+$/, "");
    else if (argv[i] === "--parse-runs" && argv[i + 1]) parseRuns = Math.max(1, Number.parseInt(argv[++i], 10) || 12);
  }
  return { url, parseRuns };
}

function crc32(buf) {
  let c = 0xffffffff;
  for (let i = 0; i < buf.length; i++) {
    c ^= buf[i];
    for (let k = 0; k < 8; k++) c = (c >>> 1) ^ (0xedb88320 & -(c & 1));
  }
  return (c ^ 0xffffffff) >>> 0;
}

function makeSolidPng(r, g, b, w = 16, h = 16) {
  const rows = [];
  for (let y = 0; y < h; y++) {
    const row = Buffer.alloc(1 + w * 3);
    row[0] = 0;
    for (let x = 0; x < w; x++) {
      row[1 + x * 3] = r;
      row[2 + x * 3] = g;
      row[3 + x * 3] = b;
    }
    rows.push(row);
  }
  const chunk = (type, data) => {
    const t = Buffer.from(type, "ascii");
    const len = Buffer.alloc(4);
    len.writeUInt32BE(data.length, 0);
    const crc = Buffer.alloc(4);
    crc.writeUInt32BE(crc32(Buffer.concat([t, data])), 0);
    return Buffer.concat([len, t, data, crc]);
  };
  const ihdr = Buffer.alloc(13);
  ihdr.writeUInt32BE(w, 0);
  ihdr.writeUInt32BE(h, 4);
  ihdr[8] = 8;
  ihdr[9] = 2;
  return Buffer.concat([
    Buffer.from([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a]),
    chunk("IHDR", ihdr),
    chunk("IDAT", deflateSync(Buffer.concat(rows))),
    chunk("IEND", Buffer.alloc(0)),
  ]);
}

function parseServerTiming(header) {
  const out = {};
  if (!header) return out;
  for (const part of header.split(",")) {
    const m = part.trim().match(/^([^;]+);dur=([0-9.]+)/);
    if (m) out[m[1].trim()] = Number.parseFloat(m[2]);
  }
  return out;
}

async function main() {
  const { url, parseRuns } = parseArgs(process.argv.slice(2));
  const summary = { url, checks: {} };

  // 1. GET /health & /v1/models & OPTIONS CORS
  const rHealth = await fetch(`${url}/health`);
  assert.equal(rHealth.status, 200, "/health status");
  const healthBody = await rHealth.json();
  summary.checks.health = { status: rHealth.status, upstream: rHealth.headers.get("x-herb-upstream"), body: healthBody };

  const rModels = await fetch(`${url}/v1/models`);
  assert.equal(rModels.status, 200, "/v1/models status");
  const modelsBody = await rModels.json();
  const modelNames = (modelsBody.models || []).map((m) => m.name);
  assert.ok(modelNames.includes("herb-150m"), "missing herb-150m");
  assert.ok(modelNames.includes("herb-omni-340m"), "missing herb-omni-340m");
  summary.checks.models = { count: modelNames.length, names: modelNames };

  const rOpt = await fetch(`${url}/v1/systemone`, { method: "OPTIONS" });
  assert.equal(rOpt.status, 204, "OPTIONS status");
  const allowHdrs = rOpt.headers.get("access-control-allow-headers") || "";
  assert.ok(allowHdrs.includes("Content-Encoding"), "missing Content-Encoding in CORS");
  assert.ok(allowHdrs.includes("TypeSafe-Danger-Zone-Audio"), "missing TypeSafe-Danger-Zone-Audio in CORS");
  summary.checks.cors = { status: rOpt.status, allow_origin: rOpt.headers.get("access-control-allow-origin") };

  // 2. Payload 1: model="jev-latest" + rich nested JSON criteria -> herb-150m + cache MISS->HIT
  const nonce = `smoke-${Date.now()}`;
  const p1 = {
    model: "jev-latest",
    state: { observation: "clear noon sky, 10 mile visibility", nonce },
    questions: {
      sky_color: {
        type: "choice",
        instructions: "What color is the sky?",
        criteria: {
          blue: { rgb: [0, 100, 255], note: "clear daytime sky" },
          gray: { rgb: [128, 128, 128], note: "overcast" },
        },
      },
      is_clear: { type: "noul", instructions: "Is the sky clear?" },
    },
  };
  const r1Miss = await fetch(`${url}/v1/systemone`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(p1),
  });
  const b1Miss = await r1Miss.json();
  assert.equal(r1Miss.status, 200, `Payload 1 failed: ${JSON.stringify(b1Miss)}`);
  assert.equal(r1Miss.headers.get("x-herb-upstream"), "herb-150m");
  assert.equal(b1Miss.answers.sky_color.choice, "blue");
  assert.ok(b1Miss.answers.is_clear.noul > 0.7, `expected clear sky >0.7, got ${b1Miss.answers.is_clear.noul}`);

  const r1Hit = await fetch(`${url}/v1/systemone`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(p1),
  });
  assert.equal(r1Hit.status, 200);
  summary.checks.payload1_jev_latest = {
    upstream: r1Miss.headers.get("x-herb-upstream"),
    miss_cache: r1Miss.headers.get("x-herb-cache"),
    hit_cache: r1Hit.headers.get("x-herb-cache"),
    up_ms: Number(r1Miss.headers.get("x-herb-upstream-ms")),
    sky_color: b1Miss.answers.sky_color.choice,
    is_clear: Number(b1Miss.answers.is_clear.noul.toFixed(4)),
    expose_server_timing: (r1Miss.headers.get("access-control-expose-headers") || "").includes("Server-Timing"),
  };

  // 3. Payload 2 (JSON): model="jev-latest" + assets + box -> auto-routes to herb-omni
  const pngA = makeSolidPng(20, 80, 220);
  const pngB = makeSolidPng(220, 40, 40);
  const r2 = await fetch(`${url}/v1/systemone`, {
    method: "POST",
    headers: {
      "Content-Type": "application/json",
      "Cache-Control": "no-store",
      "TypeSafe-Danger-Zone-Images": "true",
    },
    body: JSON.stringify({
      model: "jev-latest",
      state: "<shelf_liquids>",
      assets: {
        shelf_liquids: { type: "image", format: "png", data_base64: pngA.toString("base64") },
        water_molecule: { type: "image", format: "png", data_base64: pngB.toString("base64") },
      },
      questions: {
        locate: { type: "box", instructions: "Where is <water_molecule>?" },
      },
    }),
  });
  const b2 = await r2.json();
  assert.equal(r2.status, 200, `Payload 2 JSON failed: ${JSON.stringify(b2)}`);
  assert.equal(r2.headers.get("x-herb-upstream"), "herb-omni");
  assert.equal(b2.answers.locate.type, "box");
  summary.checks.payload2_json_autoroute = {
    upstream: r2.headers.get("x-herb-upstream"),
    up_ms: Number(r2.headers.get("x-herb-upstream-ms")),
    server_timing: parseServerTiming(r2.headers.get("server-timing")),
    box: b2.answers.locate.box,
    confidence: Number((b2.answers.locate.confidence ?? 0).toFixed(4)),
  };

  // 4. Payload 2 (multipart): model="herb-latest" -> auto-routes to herb-omni
  const fd = new FormData();
  fd.append(
    "request",
    JSON.stringify({
      model: "herb-latest",
      state: "<scene>",
      assets: { scene: { type: "image", format: "png", part: "scene" } },
      questions: { has_blue: { type: "noul", instructions: "Does the image contain blue?" } },
    }),
  );
  fd.append("scene", new Blob([pngA], { type: "image/png" }), "scene.png");
  const r3 = await fetch(`${url}/v1/systemone`, {
    method: "POST",
    headers: { "TypeSafe-Danger-Zone-Images": "true" },
    body: fd,
  });
  const b3 = await r3.json();
  assert.equal(r3.status, 200, `Payload 2 multipart failed: ${JSON.stringify(b3)}`);
  assert.equal(r3.headers.get("x-herb-upstream"), "herb-omni");
  summary.checks.payload2_multipart_autoroute = {
    upstream: r3.headers.get("x-herb-upstream"),
    up_ms: Number(r3.headers.get("x-herb-upstream-ms")),
    has_blue: Number(b3.answers.has_blue.noul.toFixed(4)),
  };

  // 5. herb-omni Server-Timing parse;dur spike test (validates Content-Length TCP_DELACK_MIN fix)
  const parses = [];
  const upMs = [];
  const infers = [];
  for (let i = 0; i < parseRuns; i++) {
    const r = await fetch(`${url}/v1/systemone`, {
      method: "POST",
      headers: { "Content-Type": "application/json", "Cache-Control": "no-store" },
      body: JSON.stringify({
        model: "herb-omni",
        state: `Invoice #${418 + i} ($240.00) was paid on 2026-11-26 via ACH.`,
        questions: { unpaid: { type: "noul", instructions: "Is the invoice unpaid?" } },
      }),
    });
    assert.equal(r.status, 200);
    await r.json();
    const st = parseServerTiming(r.headers.get("server-timing"));
    if (Number.isFinite(st.parse)) parses.push(st.parse);
    if (Number.isFinite(st.infer)) infers.push(st.infer);
    upMs.push(Number(r.headers.get("x-herb-upstream-ms")));
  }
  const med = (arr) => {
    const s = [...arr].sort((a, b) => a - b);
    return s.length ? s[Math.floor(s.length / 2)] : null;
  };
  summary.checks.parse_spike_probe = {
    runs: parseRuns,
    spikes_gt_20ms: parses.filter((x) => x > 20).length,
    parse_p50_ms: med(parses),
    parse_max_ms: parses.length ? Math.max(...parses) : null,
    infer_p50_ms: med(infers),
    upstream_p50_ms: med(upMs),
    upstream_min_ms: Math.min(...upMs),
  };

  console.log(JSON.stringify(summary, null, 2));
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
