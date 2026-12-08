import assert from "node:assert/strict";
import { webcrypto } from "node:crypto";
import test from "node:test";
import worker, {
  buildStaticModelEntries,
  hasMultimodalHeaders,
  hasMultimodalPayload,
  resolveRoute,
  resolveUpstream,
  rewrittenUpstreamModel,
} from "./src/worker.js";

if (!globalThis.crypto) {
  globalThis.crypto = webcrypto;
}

const ENV = {
  UPSTREAM_URL: "https://primary.example",
  OMNI_UPSTREAM_URL: "https://omni.example",
  VL_UPSTREAM_URL: "https://vl.example",
  CACHE_VERSION: "test-v1",
  CACHE_TTL_SECONDS: "60",
};

const CTX = {
  waitUntil() {},
};

function installMockCaches() {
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

test("resolveUpstream routes herb-omni (incl. herb-omni-340m) and herb-240m-vl aliases and defaults to herb-150m", () => {
  assert.deepEqual(resolveUpstream("herb-omni", ENV), {
    base: "https://omni.example",
    target: "herb-omni",
  });
  assert.deepEqual(resolveUpstream("herb-omni-340m", ENV), {
    base: "https://omni.example",
    target: "herb-omni",
  });
  assert.deepEqual(resolveUpstream("ericlewis/herb-omni", ENV), {
    base: "https://omni.example",
    target: "herb-omni",
  });
  assert.deepEqual(resolveUpstream("herb-omni-latest", ENV), {
    base: "https://omni.example",
    target: "herb-omni",
  });
  assert.deepEqual(resolveUpstream("herb-240m-vl", ENV), {
    base: "https://vl.example",
    target: "herb-240m-vl",
  });
  assert.deepEqual(resolveUpstream("herb-vl-latest", ENV), {
    base: "https://vl.example",
    target: "herb-240m-vl",
  });
  assert.deepEqual(resolveUpstream("herb-latest", ENV), {
    base: "https://primary.example",
    target: "herb-150m",
  });
});

test("OPTIONS preflight advertises Content-Encoding and TypeSafe-Danger-Zone-Audio", async () => {
  const resp = await worker.fetch(
    new Request("https://herb.ericlewis.ai/v1/systemone", { method: "OPTIONS" }),
    ENV,
    CTX,
  );
  assert.equal(resp.status, 204);
  assert.equal(resp.headers.get("Access-Control-Allow-Origin"), "*");
  const allowHeaders = resp.headers.get("Access-Control-Allow-Headers") || "";
  assert.ok(allowHeaders.includes("Content-Encoding"));
  assert.ok(allowHeaders.includes("TypeSafe-Danger-Zone-Audio"));
  assert.ok(allowHeaders.includes("TypeSafe-Danger-Zone-Images"));
  assert.ok(allowHeaders.includes("X-Herb-Model"));
});

test("GET /health routes by ?model= query or X-Herb-Model header", async () => {
  installMockCaches();
  const seen = [];
  const origFetch = globalThis.fetch;
  globalThis.fetch = async (url) => {
    seen.push(url);
    return new Response(JSON.stringify({ status: "ok" }), {
      status: 200,
      headers: { "Content-Type": "application/json" },
    });
  };
  try {
    const r1 = await worker.fetch(new Request("https://herb.ericlewis.ai/health"), ENV, CTX);
    assert.equal(r1.headers.get("X-Herb-Upstream"), "herb-150m");
    const r2 = await worker.fetch(new Request("https://herb.ericlewis.ai/health?model=herb-omni"), ENV, CTX);
    assert.equal(r2.headers.get("X-Herb-Upstream"), "herb-omni");
    const r3 = await worker.fetch(
      new Request("https://herb.ericlewis.ai/health", { headers: { "X-Herb-Model": "herb-240m-vl" } }),
      ENV,
      CTX,
    );
    assert.equal(r3.headers.get("X-Herb-Upstream"), "herb-240m-vl");
    assert.deepEqual(seen, [
      "https://primary.example/health",
      "https://omni.example/health?model=herb-omni",
      "https://vl.example/health",
    ]);
  } finally {
    globalThis.fetch = origFetch;
  }
});

test("GET /v1/models aggregates multimodal models without waking multimodal origins", async () => {
  installMockCaches();
  const seen = [];
  const origFetch = globalThis.fetch;
  globalThis.fetch = async (url) => {
    seen.push(url);
    return new Response(
      JSON.stringify({
        models: [{ name: "herb-150m", description: "base", release_date: "2026-11-29" }],
      }),
      { status: 200, headers: { "Content-Type": "application/json" } },
    );
  };
  try {
    const resp = await worker.fetch(new Request("https://herb.ericlewis.ai/v1/models"), ENV, CTX);
    assert.equal(resp.status, 200);
    const data = await resp.json();
    const names = data.models.map((m) => m.name);
    assert.ok(names.includes("herb-150m"));
    assert.ok(names.includes("herb-omni-340m"));
    assert.ok(names.includes("herb-omni"));
    assert.ok(names.includes("herb-omni-latest"));
    assert.ok(names.includes("herb-240m-vl"));
    const omniEntry = data.models.find((m) => m.name === "herb-omni-340m");
    assert.ok(omniEntry.description.includes("box"));
    assert.equal(omniEntry.release_date, "2026-12-01");
    const vlEntry = data.models.find((m) => m.name === "herb-240m-vl");
    assert.ok(vlEntry.description.includes("box"));
    assert.deepEqual(seen, ["https://primary.example/v1/models"]);

    // When VL_UPSTREAM_URL is omitted (live config), herb-240m-vl is omitted while herb-omni-340m remains.
    installMockCaches();
    const liveEnv = { ...ENV, VL_UPSTREAM_URL: undefined };
    const liveResp = await worker.fetch(new Request("https://herb.ericlewis.ai/v1/models"), liveEnv, CTX);
    const liveNames = (await liveResp.json()).models.map((m) => m.name);
    assert.ok(liveNames.includes("herb-omni-340m"));
    assert.ok(!liveNames.includes("herb-240m-vl"));
  } finally {
    globalThis.fetch = origFetch;
  }
});

test("POST /v1/systemone routes small JSON, large JSON (>512 KiB), and multipart form-data", async () => {
  installMockCaches();
  const seen = [];
  const origFetch = globalThis.fetch;
  globalThis.fetch = async (url, init) => {
    seen.push({ url, headers: new Headers(init.headers) });
    return new Response(JSON.stringify({ model: "ok", answers: {}, usage: { input_tokens: 1, output_tokens: 0 } }), {
      status: 200,
      headers: { "Content-Type": "application/json" },
    });
  };
  try {
    // 1. Small JSON for herb-240m-vl
    const rVl = await worker.fetch(
      new Request("https://herb.ericlewis.ai/v1/systemone", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ model: "herb-240m-vl", state: "s", questions: { q: { type: "noul" } } }),
      }),
      ENV,
      CTX,
    );
    assert.equal(rVl.headers.get("X-Herb-Upstream"), "herb-240m-vl");
    assert.equal(rVl.headers.get("X-Herb-Cache"), "MISS");
    assert.ok((rVl.headers.get("Access-Control-Expose-Headers") || "").includes("Server-Timing"));

    // 2. Large JSON (>512 KiB) for herb-omni -> still routes to omni, bypasses cache (PASS)
    const big = "x".repeat(600_000);
    const rBig = await worker.fetch(
      new Request("https://herb.ericlewis.ai/v1/systemone", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ model: "herb-omni", state: big, questions: { q: { type: "noul" } } }),
      }),
      ENV,
      CTX,
    );
    assert.equal(rBig.headers.get("X-Herb-Upstream"), "herb-omni");
    assert.equal(rBig.headers.get("X-Herb-Cache"), "PASS");

    // 3. Multipart upload for herb-omni (no X-Herb-Model header)
    const fd = new FormData();
    fd.append(
      "request",
      JSON.stringify({ model: "herb-omni", state: "mp", questions: { q: { type: "noul" } } }),
    );
    fd.append("img", new Blob(["fake-png"], { type: "image/png" }), "sample.png");
    const rMp = await worker.fetch(
      new Request("https://herb.ericlewis.ai/v1/systemone", {
        method: "POST",
        body: fd,
      }),
      ENV,
      CTX,
    );
    assert.equal(rMp.headers.get("X-Herb-Upstream"), "herb-omni");
    assert.equal(rMp.headers.get("X-Herb-Cache"), "PASS");

    // 4. zstd-compressed JSON + TypeSafe-Danger-Zone-Audio forwarded to herb-omni via X-Herb-Model
    const rZstd = await worker.fetch(
      new Request("https://herb.ericlewis.ai/v1/systemone", {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
          "Content-Encoding": "zstd",
          "X-Herb-Model": "herb-omni-340m",
          "TypeSafe-Danger-Zone-Audio": "true",
        },
        body: new Uint8Array([0x28, 0xb5, 0x2f, 0xfd]),
      }),
      ENV,
      CTX,
    );
    assert.equal(rZstd.headers.get("X-Herb-Upstream"), "herb-omni");
    assert.equal(rZstd.headers.get("X-Herb-Cache"), "PASS");
    assert.equal(seen[3].headers.get("content-encoding"), "zstd");
    assert.equal(seen[3].headers.get("typesafe-danger-zone-audio"), "true");

    assert.deepEqual(
      seen.map((s) => s.url),
      [
        "https://vl.example/v1/systemone",
        "https://omni.example/v1/systemone",
        "https://omni.example/v1/systemone",
        "https://omni.example/v1/systemone",
      ],
    );
  } finally {
    globalThis.fetch = origFetch;
  }
});

test("TypeSafe /v1/systemone parity: jev-latest alias, multimodal auto-routing, and explicit Content-Length", async () => {
  installMockCaches();
  const seen = [];
  const origFetch = globalThis.fetch;
  globalThis.fetch = async (url, init) => {
    const headers = new Headers(init.headers);
    let bodyText = null;
    let formReq = null;
    let hasFile = false;
    if (init.body instanceof Uint8Array || init.body instanceof ArrayBuffer) {
      bodyText = new TextDecoder().decode(init.body);
    } else if (init.body instanceof FormData) {
      const rp = init.body.get("request");
      formReq = typeof rp === "string" ? JSON.parse(rp) : null;
      hasFile = init.body.get("scene") !== null;
    }
    seen.push({ url, headers, bodyText, formReq, hasFile });
    return new Response(
      JSON.stringify({ model: "ok", answers: {}, usage: { input_tokens: 1, output_tokens: 0 } }),
      { status: 200, headers: { "Content-Type": "application/json" } },
    );
  };
  try {
    assert.equal(hasMultimodalPayload({ model: "jev-latest", state: "hi", questions: { q: { type: "noul" } } }), false);
    assert.equal(
      hasMultimodalPayload({ model: "jev-latest", state: "<img1>", assets: { img1: { type: "image" } }, questions: {} }),
      true,
    );
    assert.equal(
      hasMultimodalPayload({ model: "herb-latest", state: "s", questions: { b: { type: "box" } } }),
      true,
    );

    // 1. Payload 1: model="jev-latest", text-only rich criteria -> herb-150m with rewritten model + explicit Content-Length
    const p1 = {
      model: "jev-latest",
      state: { observation: "clear noon sky" },
      questions: {
        sky_color: {
          type: "choice",
          instructions: "Sky color?",
          criteria: { blue: { rgb: [0, 100, 255] }, gray: { rgb: [128, 128, 128] } },
        },
      },
    };
    const r1 = await worker.fetch(
      new Request("https://herb.ericlewis.ai/v1/systemone", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(p1),
      }),
      ENV,
      CTX,
    );
    assert.equal(r1.headers.get("X-Herb-Upstream"), "herb-150m");
    assert.equal(r1.headers.get("X-Herb-Cache"), "MISS");
    assert.equal(seen[0].url, "https://primary.example/v1/systemone");
    assert.equal(JSON.parse(seen[0].bodyText).model, "herb-150m");
    assert.equal(
      seen[0].headers.get("content-length"),
      String(new TextEncoder().encode(seen[0].bodyText).byteLength),
    );

    // 2. Payload 2 (JSON): model="jev-latest" with assets + box -> auto-routes to herb-omni & rewrites model
    const p2 = {
      model: "jev-latest",
      state: "<shelf_liquids>",
      assets: {
        shelf_liquids: { type: "image", format: "png", data_base64: "AAAA" },
        water_molecule: { type: "image", format: "png", data_base64: "BBBB" },
      },
      questions: {
        locate: { type: "box", instructions: "Where is <water_molecule>?" },
      },
    };
    const r2 = await worker.fetch(
      new Request("https://herb.ericlewis.ai/v1/systemone", {
        method: "POST",
        headers: { "Content-Type": "application/json", "TypeSafe-Danger-Zone-Images": "true" },
        body: JSON.stringify(p2),
      }),
      ENV,
      CTX,
    );
    assert.equal(r2.headers.get("X-Herb-Upstream"), "herb-omni");
    assert.equal(seen[1].url, "https://omni.example/v1/systemone");
    assert.equal(JSON.parse(seen[1].bodyText).model, "herb-omni");
    assert.equal(
      seen[1].headers.get("content-length"),
      String(new TextEncoder().encode(seen[1].bodyText).byteLength),
    );

    // 3. Payload 2 (multipart): model="herb-latest" -> auto-routes to herb-omni & rewrites request part while keeping file parts
    const fd = new FormData();
    fd.append(
      "request",
      JSON.stringify({
        model: "herb-latest",
        state: "<scene>",
        assets: { scene: { type: "image", format: "png", part: "scene" } },
        questions: { q: { type: "box", instructions: "Find bottle" } },
      }),
    );
    fd.append("scene", new Blob(["fake-png"], { type: "image/png" }), "scene.png");
    const r3 = await worker.fetch(
      new Request("https://herb.ericlewis.ai/v1/systemone", {
        method: "POST",
        body: fd,
      }),
      ENV,
      CTX,
    );
    assert.equal(r3.headers.get("X-Herb-Upstream"), "herb-omni");
    assert.equal(seen[2].url, "https://omni.example/v1/systemone");
    assert.equal(seen[2].formReq.model, "herb-omni");
    assert.equal(seen[2].hasFile, true);

    // 4. Compressed zstd JSON with TypeSafe-Danger-Zone-Images/Audio (no X-Herb-Model) -> auto-routes to herb-omni
    assert.equal(hasMultimodalHeaders(new Headers()), false);
    assert.equal(hasMultimodalHeaders(new Headers({ "TypeSafe-Danger-Zone-Images": "true" })), true);
    assert.equal(hasMultimodalHeaders(new Headers({ "TypeSafe-Danger-Zone-Audio": "true" })), true);
    const r4 = await worker.fetch(
      new Request("https://herb.ericlewis.ai/v1/systemone", {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
          "Content-Encoding": "zstd",
          "TypeSafe-Danger-Zone-Images": "true",
        },
        body: new Uint8Array([0x28, 0xb5, 0x2f, 0xfd, 0x00]),
      }),
      ENV,
      CTX,
    );
    assert.equal(r4.headers.get("X-Herb-Upstream"), "herb-omni");
    assert.equal(r4.headers.get("X-Herb-Cache"), "PASS");
    assert.equal(seen[3].url, "https://omni.example/v1/systemone");

    // 5. Compressed zstd JSON without multimodal headers still routes to herb-150m
    const r5 = await worker.fetch(
      new Request("https://herb.ericlewis.ai/v1/systemone", {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
          "Content-Encoding": "zstd",
        },
        body: new Uint8Array([0x28, 0xb5, 0x2f, 0xfd, 0x01]),
      }),
      ENV,
      CTX,
    );
    assert.equal(r5.headers.get("X-Herb-Upstream"), "herb-150m");
    assert.equal(seen[4].url, "https://primary.example/v1/systemone");
  } finally {
    globalThis.fetch = origFetch;
  }
});

test("HERB_380M_ENDPOINT_URL: optional herb-380m routing, /v1/models gating, /health, and model normalization", async () => {
  const ENV_380M = {
    ...ENV,
    HERB_380M_ENDPOINT_URL: "https://herb380m.example/",
  };

  // 1. Unbound (prod today): herb-380m aliases fall back cleanly to herb-150m
  for (const alias of ["herb-380m", "herb-380m-latest", "ericlewis/herb-380m"]) {
    assert.deepEqual(resolveUpstream(alias, ENV), {
      base: "https://primary.example",
      target: "herb-150m",
    });
  }

  // 2. Bound: all 3 aliases route to HERB_380M_ENDPOINT_URL (trailing slash trimmed)
  for (const alias of ["herb-380m", "herb-380m-latest", "ericlewis/herb-380m"]) {
    assert.deepEqual(resolveUpstream(alias, ENV_380M), {
      base: "https://herb380m.example",
      target: "herb-380m",
    });
  }

  // 3. Multimodal payload with model="herb-380m" still auto-routes safely to herb-omni
  assert.deepEqual(resolveUpstream("herb-380m", ENV_380M, { multimodal: true }), {
    base: "https://omni.example",
    target: "herb-omni",
  });

  // 4. GET /v1/models advertises herb-380m aliases ONLY when HERB_380M_ENDPOINT_URL is bound (without waking origin)
  const seen = [];
  const origFetch = globalThis.fetch;
  globalThis.fetch = async (url, init) => {
    let bodyText = null;
    if (init && (init.body instanceof Uint8Array || init.body instanceof ArrayBuffer)) {
      bodyText = new TextDecoder().decode(init.body);
    }
    seen.push({ url, bodyText });
    if (String(url).endsWith("/v1/models")) {
      return new Response(
        JSON.stringify({
          models: [{ name: "herb-150m", description: "base", release_date: "2026-12-01" }],
        }),
        { status: 200, headers: { "Content-Type": "application/json" } },
      );
    }
    if (String(url).includes("/health")) {
      return new Response(JSON.stringify({ status: "ok", model: "herb-380m" }), {
        status: 200,
        headers: { "Content-Type": "application/json" },
      });
    }
    return new Response(
      JSON.stringify({ model: "herb-380m", answers: { q: { type: "noul", noul: 0.9 } }, usage: { input_tokens: 12 } }),
      { status: 200, headers: { "Content-Type": "application/json" } },
    );
  };
  try {
    installMockCaches();
    const rUnbound = await worker.fetch(new Request("https://herb.ericlewis.ai/v1/models"), ENV, CTX);
    const namesUnbound = (await rUnbound.json()).models.map((m) => m.name);
    assert.ok(!namesUnbound.includes("herb-380m"));
    assert.ok(!namesUnbound.includes("herb-380m-latest"));
    assert.ok(!namesUnbound.includes("ericlewis/herb-380m"));

    installMockCaches();
    const rBound = await worker.fetch(new Request("https://herb.ericlewis.ai/v1/models"), ENV_380M, CTX);
    const namesBound = (await rBound.json()).models.map((m) => m.name);
    // herb-380m is delisted from /v1/models even if HERB_380M_ENDPOINT_URL is still bound in staging
    assert.ok(!namesBound.includes("herb-380m"));
    assert.ok(!namesBound.includes("herb-380m-latest"));
    assert.ok(!namesBound.includes("ericlewis/herb-380m"));
    assert.equal(seen[1].url, "https://primary.example/v1/models");

    // 5. GET /health?model=herb-380m and X-Herb-Model: ericlewis/herb-380m route to herb380m.example
    const rH1 = await worker.fetch(new Request("https://herb.ericlewis.ai/health?model=herb-380m"), ENV_380M, CTX);
    assert.equal(rH1.headers.get("X-Herb-Upstream"), "herb-380m");
    const rH2 = await worker.fetch(
      new Request("https://herb.ericlewis.ai/health", { headers: { "X-Herb-Model": "ericlewis/herb-380m" } }),
      ENV_380M,
      CTX,
    );
    assert.equal(rH2.headers.get("X-Herb-Upstream"), "herb-380m");
    assert.equal(seen[2].url, "https://herb380m.example/health?model=herb-380m");
    assert.equal(seen[3].url, "https://herb380m.example/health");

    // 6. POST /v1/systemone normalizes alias herb-380m-latest -> herb-380m and isolates cache from herb-150m
    installMockCaches();
    const rSys = await worker.fetch(
      new Request("https://herb.ericlewis.ai/v1/systemone", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ model: "herb-380m-latest", state: "s", questions: { q: { type: "noul" } } }),
      }),
      ENV_380M,
      CTX,
    );
    assert.equal(rSys.headers.get("X-Herb-Upstream"), "herb-380m");
    assert.equal(rSys.headers.get("X-Herb-Cache"), "MISS");
    assert.equal(seen[4].url, "https://herb380m.example/v1/systemone");
    assert.equal(JSON.parse(seen[4].bodyText).model, "herb-380m");

    const rSysHit = await worker.fetch(
      new Request("https://herb.ericlewis.ai/v1/systemone", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ model: "herb-380m-latest", state: "s", questions: { q: { type: "noul" } } }),
      }),
      ENV_380M,
      CTX,
    );
    assert.equal(rSysHit.headers.get("X-Herb-Upstream"), "herb-380m");
    assert.equal(rSysHit.headers.get("X-Herb-Cache"), "HIT");
  } finally {
    globalThis.fetch = origFetch;
  }
});

test("POST /api/run with X-Herb-Model: herb-omni-340m routes to primary playground and forwards headers", async () => {
  installMockCaches();
  const seen = [];
  const origFetch = globalThis.fetch;
  globalThis.fetch = async (url, init) => {
    seen.push({ url, headers: new Headers(init?.headers) });
    return new Response(JSON.stringify({ ok: true }), {
      status: 200,
      headers: { "Content-Type": "application/json" },
    });
  };
  try {
    const resp = await worker.fetch(
      new Request("https://herb.ericlewis.ai/api/run", {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
          "X-Herb-Model": "herb-omni-340m",
          "X-TypeSafe-API-Key": "user-key-123",
        },
        body: JSON.stringify({ model: "herb-latest", state: { t: "hi" }, questions: {} }),
      }),
      ENV,
      CTX,
    );
    assert.equal(resp.status, 200);
    assert.equal(resp.headers.get("X-Herb-Upstream"), "herb-150m");
    assert.equal(seen[0].url, "https://primary.example/api/run");
    assert.equal(seen[0].headers.get("x-herb-model"), "herb-omni-340m");
    assert.equal(seen[0].headers.get("x-typesafe-api-key"), "user-key-123");

    const sysResp = await worker.fetch(
      new Request("https://herb.ericlewis.ai/v1/systemone", {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
          "X-Herb-Model": "herb-omni-340m",
        },
        body: JSON.stringify({ model: "herb-latest", state: "hi", questions: { q: { type: "noul" } } }),
      }),
      ENV,
      CTX,
    );
    assert.equal(sysResp.headers.get("X-Herb-Upstream"), "herb-omni");
    assert.equal(seen[1].url, "https://omni.example/v1/systemone");
  } finally {
    globalThis.fetch = origFetch;
  }
});

test("HERB_OMNI_V3_ENDPOINT_URL: optional herb-omni-v3 routing, /v1/models gating, /health, multimodal, and normalization", async () => {
  const ENV_OMNI_V3 = {
    ...ENV,
    HERB_OMNI_V3_ENDPOINT_URL: "https://omniv3.example/",
  };

  // 1. Unbound: herb-omni-v3 aliases fall back cleanly without disturbing prod
  for (const alias of ["herb-omni-v3", "herb-omni-v3-latest", "ericlewis/herb-omni-v3"]) {
    assert.deepEqual(resolveUpstream(alias, ENV), {
      base: "https://primary.example",
      target: "herb-150m",
    });
    assert.deepEqual(resolveUpstream(alias, ENV, { multimodal: true }), {
      base: "https://omni.example",
      target: "herb-omni",
    });
  }

  // 2. Bound: all 3 aliases route to HERB_OMNI_V3_ENDPOINT_URL for both text and multimodal
  for (const alias of ["herb-omni-v3", "herb-omni-v3-latest", "ericlewis/herb-omni-v3"]) {
    assert.deepEqual(resolveUpstream(alias, ENV_OMNI_V3), {
      base: "https://omniv3.example",
      target: "herb-omni-v3",
    });
    assert.deepEqual(resolveUpstream(alias, ENV_OMNI_V3, { multimodal: true }), {
      base: "https://omniv3.example",
      target: "herb-omni-v3",
    });
  }

  // 3. Live v2.1.1 herb-omni and generic multimodal auto-routing stay untouched on OMNI_UPSTREAM_URL
  assert.deepEqual(resolveUpstream("herb-omni", ENV_OMNI_V3), {
    base: "https://omni.example",
    target: "herb-omni",
  });
  assert.deepEqual(resolveUpstream("herb-latest", ENV_OMNI_V3, { multimodal: true }), {
    base: "https://omni.example",
    target: "herb-omni",
  });

  const seen = [];
  const origFetch = globalThis.fetch;
  globalThis.fetch = async (url, init) => {
    let bodyText = null;
    let formReq = null;
    if (init && (init.body instanceof Uint8Array || init.body instanceof ArrayBuffer)) {
      bodyText = new TextDecoder().decode(init.body);
    } else if (init && init.body instanceof FormData) {
      const rp = init.body.get("request");
      formReq = typeof rp === "string" ? JSON.parse(rp) : null;
    }
    seen.push({ url, bodyText, formReq, headers: new Headers(init?.headers) });
    if (String(url).endsWith("/v1/models")) {
      return new Response(
        JSON.stringify({
          models: [{ name: "herb-150m", description: "base", release_date: "2026-12-01" }],
        }),
        { status: 200, headers: { "Content-Type": "application/json" } },
      );
    }
    if (String(url).includes("/health")) {
      return new Response(JSON.stringify({ status: "ok", model: "herb-omni-v3" }), {
        status: 200,
        headers: { "Content-Type": "application/json" },
      });
    }
    return new Response(
      JSON.stringify({ model: "herb-omni-v3", answers: { q: { type: "noul", noul: 0.95 } }, usage: { input_tokens: 18 } }),
      { status: 200, headers: { "Content-Type": "application/json" } },
    );
  };
  try {
    // 4. GET /v1/models advertises herb-omni-v3 aliases ONLY when HERB_OMNI_V3_ENDPOINT_URL is bound
    installMockCaches();
    const rUnbound = await worker.fetch(new Request("https://herb.ericlewis.ai/v1/models"), ENV, CTX);
    const namesUnbound = (await rUnbound.json()).models.map((m) => m.name);
    assert.ok(!namesUnbound.includes("herb-omni-v3"));
    assert.ok(!namesUnbound.includes("herb-omni-v3-latest"));
    assert.ok(!namesUnbound.includes("ericlewis/herb-omni-v3"));

    installMockCaches();
    const rBound = await worker.fetch(new Request("https://herb.ericlewis.ai/v1/models"), ENV_OMNI_V3, CTX);
    const namesBound = (await rBound.json()).models.map((m) => m.name);
    assert.ok(namesBound.includes("herb-omni-v3"));
    assert.ok(namesBound.includes("herb-omni-v3-latest"));
    assert.ok(namesBound.includes("ericlewis/herb-omni-v3"));
    assert.ok(namesBound.includes("herb-omni"));

    // 5. GET /health?model=herb-omni-v3 and X-Herb-Model: ericlewis/herb-omni-v3
    const rH1 = await worker.fetch(new Request("https://herb.ericlewis.ai/health?model=herb-omni-v3"), ENV_OMNI_V3, CTX);
    assert.equal(rH1.headers.get("X-Herb-Upstream"), "herb-omni-v3");
    assert.equal(rH1.headers.get("X-Herb-Cache"), "BYPASS");
    const rH2 = await worker.fetch(
      new Request("https://herb.ericlewis.ai/health", { headers: { "X-Herb-Model": "ericlewis/herb-omni-v3" } }),
      ENV_OMNI_V3,
      CTX,
    );
    assert.equal(rH2.headers.get("X-Herb-Upstream"), "herb-omni-v3");
    assert.equal(seen[2].url, "https://omniv3.example/health?model=herb-omni-v3");
    assert.equal(seen[3].url, "https://omniv3.example/health");

    // 6. POST /v1/systemone (JSON multimodal + alias normalization + cache MISS -> HIT)
    installMockCaches();
    const payload = {
      model: "herb-omni-v3-latest",
      state: "<scene>",
      assets: { scene: { type: "image", format: "png", data_base64: "AAAA" } },
      questions: { locate: { type: "box", instructions: "Locate object" } },
    };
    const rSys = await worker.fetch(
      new Request("https://herb.ericlewis.ai/v1/systemone", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      }),
      ENV_OMNI_V3,
      CTX,
    );
    assert.equal(rSys.headers.get("X-Herb-Upstream"), "herb-omni-v3");
    assert.equal(rSys.headers.get("X-Herb-Cache"), "MISS");
    assert.equal(seen[4].url, "https://omniv3.example/v1/systemone");
    assert.equal(JSON.parse(seen[4].bodyText).model, "herb-omni-v3");

    const rSysHit = await worker.fetch(
      new Request("https://herb.ericlewis.ai/v1/systemone", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      }),
      ENV_OMNI_V3,
      CTX,
    );
    assert.equal(rSysHit.headers.get("X-Herb-Upstream"), "herb-omni-v3");
    assert.equal(rSysHit.headers.get("X-Herb-Cache"), "HIT");

    // 7. Multipart upload for ericlewis/herb-omni-v3 rewrites model -> herb-omni-v3
    const fd = new FormData();
    fd.append(
      "request",
      JSON.stringify({ model: "ericlewis/herb-omni-v3", state: "mp", questions: { q: { type: "noul" } } }),
    );
    fd.append("img", new Blob(["fake-png"], { type: "image/png" }), "sample.png");
    const rMp = await worker.fetch(
      new Request("https://herb.ericlewis.ai/v1/systemone", {
        method: "POST",
        body: fd,
      }),
      ENV_OMNI_V3,
      CTX,
    );
    assert.equal(rMp.headers.get("X-Herb-Upstream"), "herb-omni-v3");
    assert.equal(rMp.headers.get("X-Herb-Cache"), "PASS");
    assert.equal(seen[5].url, "https://omniv3.example/v1/systemone");
    assert.equal(seen[5].formReq.model, "herb-omni-v3");
  } finally {
    globalThis.fetch = origFetch;
  }
});

test("X-Herb-Truncated and X-Herb-Max-Seq-Len are exposed via CORS and preserved across cache MISS and HIT", async () => {
  const origFetch = globalThis.fetch;
  globalThis.fetch = async () =>
    new Response(JSON.stringify({ model: "herb-150m", answers: { q: { type: "noul", noul: 0.9 } } }), {
      status: 200,
      headers: {
        "Content-Type": "application/json",
        "X-Herb-Truncated": "true",
        "X-Herb-Max-Seq-Len": "32768",
        "X-Herb-Dropped-State-Tokens": "1200",
        "Server-Timing": "infer;dur=2.40, total;dur=2.80",
      },
    });

  try {
    const reqInit = {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ model: "herb-150m", state: "long context doc", questions: { q: { type: "noul" } } }),
    };

    const rMiss = await worker.fetch(new Request("https://herb.ericlewis.ai/v1/systemone", reqInit), ENV, CTX);
    assert.equal(rMiss.status, 200);
    assert.equal(rMiss.headers.get("X-Herb-Cache"), "MISS");
    assert.equal(rMiss.headers.get("X-Herb-Truncated"), "true");
    assert.equal(rMiss.headers.get("X-Herb-Max-Seq-Len"), "32768");
    assert.equal(rMiss.headers.get("X-Herb-Dropped-State-Tokens"), "1200");
    const exposed = rMiss.headers.get("Access-Control-Expose-Headers") || "";
    assert.match(exposed, /\bX-Herb-Truncated\b/);
    assert.match(exposed, /\bX-Herb-Max-Seq-Len\b/);
    assert.match(exposed, /\bX-Herb-Dropped-State-Tokens\b/);

    const rHit = await worker.fetch(new Request("https://herb.ericlewis.ai/v1/systemone", reqInit), ENV, CTX);
    assert.equal(rHit.status, 200);
    assert.equal(rHit.headers.get("X-Herb-Cache"), "HIT");
    assert.equal(rHit.headers.get("X-Herb-Truncated"), "true");
    assert.equal(rHit.headers.get("X-Herb-Max-Seq-Len"), "32768");
    assert.equal(rHit.headers.get("X-Herb-Dropped-State-Tokens"), "1200");
  } finally {
    globalThis.fetch = origFetch;
  }
});

test("Lever C: HERB_OMNI_NEXT_ENDPOINT_URL, herb-hybrid / herb-auto / herb-hybrid-fast routing, fallback chains, headers & /v1/models", async () => {
  const ENV_FULL = {
    ...ENV,
    HERB_380M_ENDPOINT_URL: "https://herb380m.example/",
    HERB_OMNI_V3_ENDPOINT_URL: "https://omniv3.example/",
    HERB_OMNI_NEXT_ENDPOINT_URL: "https://omninext.example/",
  };

  // 1. Explicit omni-next / v4 aliases route to HERB_OMNI_NEXT_ENDPOINT_URL when bound, preserving explicit_model reason
  for (const alias of [
    "herb-omni-next",
    "herb-omni-v4",
    "herb-omni-v4-latest",
    "ericlewis/herb-omni-next",
    "ericlewis/herb-omni-v4",
  ]) {
    assert.deepEqual(resolveUpstream(alias, ENV_FULL), {
      base: "https://omninext.example",
      target: "herb-omni-next",
    });
    assert.deepEqual(resolveRoute(alias, ENV_FULL), {
      base: "https://omninext.example",
      target: "herb-omni-next",
      reason: "explicit_model",
    });
    assert.deepEqual(resolveRoute(alias, ENV_FULL, { multimodal: true }), {
      base: "https://omninext.example",
      target: "herb-omni-next",
      reason: "explicit_model",
    });
  }

  // Unbound HERB_OMNI_NEXT_ENDPOINT_URL falls back cleanly without disturbing existing endpoints
  assert.deepEqual(resolveRoute("herb-omni-next", ENV), {
    base: "https://primary.example",
    target: "herb-150m",
    reason: "explicit_model",
  });
  assert.deepEqual(resolveRoute("herb-omni-v4", ENV, { multimodal: true }), {
    base: "https://omni.example",
    target: "herb-omni",
    reason: "multimodal_payload",
  });

  // 2. herb-hybrid & herb-auto route pure-text directly -> herb-150m (even when HERB_380M_ENDPOINT_URL is bound) and multimodal -> herb-omni-next
  for (const alias of ["herb-hybrid", "herb-auto"]) {
    assert.deepEqual(resolveRoute(alias, ENV_FULL, { multimodal: false }), {
      base: "https://primary.example",
      target: "herb-150m",
      reason: "pure_text_payload",
    });
    assert.deepEqual(resolveRoute(alias, ENV_FULL, { multimodal: true }), {
      base: "https://omninext.example",
      target: "herb-omni-next",
      reason: "multimodal_payload",
    });

    // When HERB_380M_ENDPOINT_URL is unbound -> UPSTREAM_URL (herb-150m)
    const no380Env = { ...ENV_FULL, HERB_380M_ENDPOINT_URL: undefined };
    assert.deepEqual(resolveRoute(alias, no380Env, { multimodal: false }), {
      base: "https://primary.example",
      target: "herb-150m",
      reason: "pure_text_payload",
    });

    // Fallback chain for multimodal: HERB_OMNI_NEXT -> HERB_OMNI_V3 -> OMNI_UPSTREAM -> UPSTREAM
    const noOmniNextEnv = { ...ENV_FULL, HERB_OMNI_NEXT_ENDPOINT_URL: undefined };
    assert.deepEqual(resolveRoute(alias, noOmniNextEnv, { multimodal: true }), {
      base: "https://omniv3.example",
      target: "herb-omni-v3",
      reason: "multimodal_payload",
    });
    const onlyLegacyOmniEnv = { ...noOmniNextEnv, HERB_OMNI_V3_ENDPOINT_URL: undefined };
    assert.deepEqual(resolveRoute(alias, onlyLegacyOmniEnv, { multimodal: true }), {
      base: "https://omni.example",
      target: "herb-omni",
      reason: "multimodal_payload",
    });
    const textOnlyEnv = { UPSTREAM_URL: "https://primary.example" };
    assert.deepEqual(resolveRoute(alias, textOnlyEnv, { multimodal: true }), {
      base: "https://primary.example",
      target: "herb-150m",
      reason: "multimodal_payload",
    });
  }

  // 3. herb-hybrid-fast routes pure-text -> UPSTREAM_URL (herb-150m) and multimodal -> omni-next (with fallback chain)
  assert.deepEqual(resolveRoute("herb-hybrid-fast", ENV_FULL, { multimodal: false }), {
    base: "https://primary.example",
    target: "herb-150m",
    reason: "pure_text_payload",
  });
  assert.deepEqual(resolveRoute("herb-hybrid-fast", ENV_FULL, { multimodal: true }), {
    base: "https://omninext.example",
    target: "herb-omni-next",
    reason: "multimodal_payload",
  });
  assert.deepEqual(
    resolveRoute("herb-hybrid-fast", { ...ENV_FULL, HERB_OMNI_NEXT_ENDPOINT_URL: undefined }, { multimodal: true }),
    {
      base: "https://omniv3.example",
      target: "herb-omni-v3",
      reason: "multimodal_payload",
    },
  );

  // 4. Backward compatibility for all existing model names
  assert.deepEqual(resolveRoute("herb-150m", ENV_FULL), {
    base: "https://primary.example",
    target: "herb-150m",
    reason: "explicit_model",
  });
  assert.deepEqual(resolveRoute("herb-380m", ENV_FULL), {
    base: "https://herb380m.example",
    target: "herb-380m",
    reason: "explicit_model",
  });
  assert.deepEqual(resolveRoute("herb-omni", ENV_FULL), {
    base: "https://omni.example",
    target: "herb-omni",
    reason: "explicit_model",
  });
  assert.deepEqual(resolveRoute("herb-omni-v3", ENV_FULL), {
    base: "https://omniv3.example",
    target: "herb-omni-v3",
    reason: "explicit_model",
  });
  assert.deepEqual(resolveRoute("herb-240m-vl", ENV_FULL), {
    base: "https://vl.example",
    target: "herb-240m-vl",
    reason: "explicit_model",
  });
  assert.deepEqual(resolveRoute("jev-latest", ENV_FULL), {
    base: "https://primary.example",
    target: "herb-150m",
    reason: "explicit_model",
  });
  assert.deepEqual(resolveRoute("herb-latest", ENV_FULL, { multimodal: true }), {
    base: "https://omni.example",
    target: "herb-omni",
    reason: "multimodal_payload",
  });

  // 5. rewrittenUpstreamModel rewrites hybrid, omni-next/v4 aliases, and drop-in aliases accurately
  assert.equal(rewrittenUpstreamModel("herb-omni-next", { target: "herb-omni-next" }), null);
  assert.equal(rewrittenUpstreamModel("herb-omni-v4", { target: "herb-omni-next" }), "herb-omni-next");
  assert.equal(rewrittenUpstreamModel("herb-omni-v4-latest", { target: "herb-omni-next" }), "herb-omni-next");
  assert.equal(rewrittenUpstreamModel("ericlewis/herb-omni-next", { target: "herb-omni-next" }), "herb-omni-next");
  assert.equal(rewrittenUpstreamModel("ericlewis/herb-omni-v4", { target: "herb-omni-next" }), "herb-omni-next");
  assert.equal(rewrittenUpstreamModel("herb-hybrid", { target: "herb-150m" }), "herb-150m");
  assert.equal(rewrittenUpstreamModel("herb-auto", { target: "herb-omni-next" }), "herb-omni-next");
  assert.equal(rewrittenUpstreamModel("herb-hybrid-fast", { target: "herb-150m" }), "herb-150m");
  assert.equal(rewrittenUpstreamModel("herb-380m", { target: "herb-150m" }), "herb-150m");
  assert.equal(rewrittenUpstreamModel("herb-380m-latest", { target: "herb-150m" }), "herb-150m");
  assert.equal(rewrittenUpstreamModel("ericlewis/herb-380m", { target: "herb-150m" }), "herb-150m");
  assert.equal(rewrittenUpstreamModel("jev-latest", { target: "herb-150m" }), "herb-150m");
  assert.equal(rewrittenUpstreamModel("herb-150m", { target: "herb-150m" }), null);

  // 6. buildStaticModelEntries / /v1/models advertise new aliases cleanly when bound
  const textOnlyModels = buildStaticModelEntries({ UPSTREAM_URL: "https://primary.example" }).map((m) => m.name);
  assert.ok(!textOnlyModels.includes("herb-omni-next"));
  assert.ok(!textOnlyModels.includes("herb-omni-v4"));
  assert.ok(!textOnlyModels.includes("herb-hybrid"));
  assert.ok(!textOnlyModels.includes("herb-hybrid-fast"));

  const fullStaticModels = buildStaticModelEntries(ENV_FULL).map((m) => m.name);
  for (const name of [
    "herb-omni-next",
    "herb-omni-v4",
    "herb-omni-v4-latest",
    "ericlewis/herb-omni-next",
    "ericlewis/herb-omni-v4",
    "herb-hybrid",
    "herb-auto",
    "herb-hybrid-fast",
  ]) {
    assert.ok(fullStaticModels.includes(name), `expected ${name} in /v1/models`);
  }

  // 7. End-to-end Worker fetch tests: pure-text, image, audio, box, zstd, multipart, HIT/MISS & headers
  const seen = [];
  const origFetch = globalThis.fetch;
  globalThis.fetch = async (url, init) => {
    let bodyJson = null;
    let formReq = null;
    if (init?.body instanceof Uint8Array || init?.body instanceof ArrayBuffer) {
      try {
        bodyJson = JSON.parse(new TextDecoder().decode(init.body));
      } catch {
        bodyJson = null;
      }
    } else if (init?.body instanceof FormData) {
      const rp = init.body.get("request");
      formReq = typeof rp === "string" ? JSON.parse(rp) : null;
    }
    seen.push({ url: String(url), bodyJson, formReq });
    return new Response(JSON.stringify({ ok: true, answers: { q: { type: "noul", noul: 0.9 } } }), {
      status: 200,
      headers: { "Content-Type": "application/json" },
    });
  };

  try {
    installMockCaches();

    // (a) herb-hybrid pure-text -> herb-150m (MISS then HIT preserving X-Herb-Routed-Target & X-Herb-Route-Reason)
    const textBody = JSON.stringify({
      model: "herb-hybrid",
      state: "pure text query",
      questions: { q: { type: "noul" } },
    });
    const rTextMiss = await worker.fetch(
      new Request("https://herb.ericlewis.ai/v1/systemone", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: textBody,
      }),
      ENV_FULL,
      CTX,
    );
    assert.equal(rTextMiss.headers.get("X-Herb-Cache"), "MISS");
    assert.equal(rTextMiss.headers.get("X-Herb-Upstream"), "herb-150m");
    assert.equal(rTextMiss.headers.get("X-Herb-Routed-Target"), "herb-150m");
    assert.equal(rTextMiss.headers.get("X-Herb-Route-Reason"), "pure_text_payload");
    const exposed = rTextMiss.headers.get("Access-Control-Expose-Headers") || "";
    assert.match(exposed, /\bX-Herb-Routed-Target\b/);
    assert.match(exposed, /\bX-Herb-Route-Reason\b/);
    assert.equal(seen.at(-1).url, "https://primary.example/v1/systemone");
    assert.equal(seen.at(-1).bodyJson.model, "herb-150m");

    const rTextHit = await worker.fetch(
      new Request("https://herb.ericlewis.ai/v1/systemone", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: textBody,
      }),
      ENV_FULL,
      CTX,
    );
    assert.equal(rTextHit.headers.get("X-Herb-Cache"), "HIT");
    assert.equal(rTextHit.headers.get("X-Herb-Routed-Target"), "herb-150m");
    assert.equal(rTextHit.headers.get("X-Herb-Route-Reason"), "pure_text_payload");

    // (b) herb-hybrid-fast pure-text -> herb-150m (cache key isolated from herb-hybrid)
    const rFastText = await worker.fetch(
      new Request("https://herb.ericlewis.ai/v1/systemone", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          model: "herb-hybrid-fast",
          state: "pure text query",
          questions: { q: { type: "noul" } },
        }),
      }),
      ENV_FULL,
      CTX,
    );
    assert.equal(rFastText.headers.get("X-Herb-Cache"), "MISS");
    assert.equal(rFastText.headers.get("X-Herb-Routed-Target"), "herb-150m");
    assert.equal(rFastText.headers.get("X-Herb-Route-Reason"), "pure_text_payload");
    assert.equal(seen.at(-1).url, "https://primary.example/v1/systemone");
    assert.equal(seen.at(-1).bodyJson.model, "herb-150m");

    // (c) Multimodal image / audio / box payloads on herb-hybrid, herb-auto & herb-hybrid-fast -> herb-omni-next
    const mmCases = [
      { model: "herb-hybrid", state: "<img1>", assets: { img1: { type: "image", format: "png", data_base64: "AA" } }, questions: { q: { type: "noul" } } },
      { model: "herb-auto", state: "listen", audio: "base64wav", questions: { q: { type: "noul" } } },
      { model: "herb-hybrid-fast", state: "find object", questions: { b: { type: "box", instructions: "box" } } },
    ];
    for (const payload of mmCases) {
      const rMm = await worker.fetch(
        new Request("https://herb.ericlewis.ai/v1/systemone", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(payload),
        }),
        ENV_FULL,
        CTX,
      );
      assert.equal(rMm.headers.get("X-Herb-Upstream"), "herb-omni-next");
      assert.equal(rMm.headers.get("X-Herb-Routed-Target"), "herb-omni-next");
      assert.equal(rMm.headers.get("X-Herb-Route-Reason"), "multimodal_payload");
      assert.equal(seen.at(-1).url, "https://omninext.example/v1/systemone");
      assert.equal(seen.at(-1).bodyJson.model, "herb-omni-next");
    }

    // (d) Multipart form-data with herb-hybrid -> herb-omni-next
    const fd = new FormData();
    fd.append("request", JSON.stringify({ model: "herb-hybrid", state: "mp", questions: { q: { type: "noul" } } }));
    fd.append("clip", new Blob(["wav-bytes"], { type: "audio/wav" }), "clip.wav");
    const rMp = await worker.fetch(
      new Request("https://herb.ericlewis.ai/v1/systemone", { method: "POST", body: fd }),
      ENV_FULL,
      CTX,
    );
    assert.equal(rMp.headers.get("X-Herb-Routed-Target"), "herb-omni-next");
    assert.equal(rMp.headers.get("X-Herb-Route-Reason"), "multimodal_payload");
    assert.equal(seen.at(-1).url, "https://omninext.example/v1/systemone");
    assert.equal(seen.at(-1).formReq.model, "herb-omni-next");

    // (e) Compressed zstd with TypeSafe-Danger-Zone-Audio + X-Herb-Model: herb-hybrid fails closed (415) without calling origin
    const countBeforeZstd = seen.length;
    const rZstd = await worker.fetch(
      new Request("https://herb.ericlewis.ai/v1/systemone", {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
          "Content-Encoding": "zstd",
          "X-Herb-Model": "herb-hybrid",
          "TypeSafe-Danger-Zone-Audio": "true",
        },
        body: new Uint8Array([0x28, 0xb5, 0x2f, 0xfd]),
      }),
      ENV_FULL,
      CTX,
    );
    assert.equal(rZstd.status, 415);
    assert.equal(seen.length, countBeforeZstd);
    const zstdErr = await rZstd.json();
    assert.match(zstdErr.detail, /canonical model ID/i);
  } finally {
    globalThis.fetch = origFetch;
  }
});

test("Fix B: strict canonical origin fixture validates JSON, /v1/decide, multipart X-Herb-Model, gzip & oversized streams", async () => {
  const ENV_FULL = {
    ...ENV,
    HERB_380M_ENDPOINT_URL: "https://herb380m.example/",
    HERB_OMNI_V3_ENDPOINT_URL: "https://omniv3.example/",
    HERB_OMNI_NEXT_ENDPOINT_URL: "https://omninext.example/",
  };

  const ACCEPTED_CANONICAL_BY_ORIGIN = new Map([
    ["https://primary.example", new Set(["herb-150m"])],
    ["https://herb380m.example", new Set(["herb-380m"])],
    ["https://omni.example", new Set(["herb-omni", "herb-omni-340m"])],
    ["https://omniv3.example", new Set(["herb-omni-v3"])],
    ["https://omninext.example", new Set(["herb-omni-next"])],
  ]);

  const seen = [];
  const origFetch = globalThis.fetch;
  globalThis.fetch = async (url, init) => {
    const parsedUrl = new URL(String(url));
    const origin = parsedUrl.origin;
    const allowed = ACCEPTED_CANONICAL_BY_ORIGIN.get(origin) || new Set();
    const headers = new Headers(init?.headers);
    const headerModel = headers.get("x-herb-model");

    let bodyModel = null;
    let bodyJson = null;
    let formReq = null;
    let hasStreamBody = false;
    let streamBytes = 0;
    if (init?.body instanceof Uint8Array || init?.body instanceof ArrayBuffer) {
      try {
        bodyJson = JSON.parse(new TextDecoder().decode(init.body));
        if (typeof bodyJson?.model === "string") {
          bodyModel = bodyJson.model;
        }
      } catch {
        bodyJson = null;
      }
    } else if (init?.body instanceof FormData) {
      const rp = init.body.get("request");
      formReq = typeof rp === "string" ? JSON.parse(rp) : null;
      if (typeof formReq?.model === "string") {
        bodyModel = formReq.model;
      }
    } else if (typeof ReadableStream !== "undefined" && init?.body instanceof ReadableStream) {
      hasStreamBody = true;
      const reader = init.body.getReader();
      while (true) {
        const { done, value } = await reader.read();
        if (done) break;
        streamBytes += value.byteLength;
      }
    }

    seen.push({
      url: String(url),
      origin,
      path: parsedUrl.pathname,
      bodyModel,
      headerModel,
      bodyJson,
      formReq,
      hasStreamBody,
      streamBytes,
    });

    if (bodyModel !== null && !allowed.has(bodyModel)) {
      return new Response(JSON.stringify({ detail: `Unknown model: ${bodyModel}` }), {
        status: 400,
        headers: { "Content-Type": "application/json" },
      });
    }
    if (headerModel !== null && !allowed.has(headerModel)) {
      return new Response(JSON.stringify({ detail: `Unknown header model: ${headerModel}` }), {
        status: 400,
        headers: { "Content-Type": "application/json" },
      });
    }

    return new Response(JSON.stringify({ ok: true, answers: { q: { type: "noul", noul: 0.9 } } }), {
      status: 200,
      headers: { "Content-Type": "application/json" },
    });
  };

  try {
    installMockCaches();

    // 1. Direct /v1/decide & /v1/systemone with X-Herb-Model: herb-hybrid MUST inspect JSON body even without Danger-Zone headers
    for (const path of ["/v1/decide", "/v1/systemone"]) {
      // Pure text with X-Herb-Model: herb-hybrid & omitted body model -> herb-150m (strict origin accepts X-Herb-Model: herb-150m)
      const rTxtHdr = await worker.fetch(
        new Request(`https://herb.ericlewis.ai${path}`, {
          method: "POST",
          headers: {
            "Content-Type": "application/json",
            "X-Herb-Model": "herb-hybrid",
            "Cache-Control": "no-store",
          },
          body: JSON.stringify({ state: "plain text", questions: { q: { type: "noul" } } }),
        }),
        ENV_FULL,
        CTX,
      );
      assert.equal(rTxtHdr.status, 200);
      assert.equal(rTxtHdr.headers.get("X-Herb-Routed-Target"), "herb-150m");
      assert.equal(rTxtHdr.headers.get("X-Herb-Route-Reason"), "pure_text_payload");
      assert.equal(seen.at(-1).origin, "https://primary.example");
      assert.equal(seen.at(-1).headerModel, "herb-150m");

      // Multimodal image / audio / box WITHOUT Danger-Zone headers + X-Herb-Model: herb-hybrid -> herb-omni-next
      for (const [label, payload] of [
        ["image-assets", { state: "<img1>", assets: { img1: { type: "image", format: "png", data_base64: "AA" } }, questions: { q: { type: "noul" } } }],
        ["audio", { state: "clip", audio: "AA==", questions: { q: { type: "noul" } } }],
        ["box", { state: "find it", questions: { b: { type: "box", instructions: "box" } } }],
      ]) {
        const rMmHdr = await worker.fetch(
          new Request(`https://herb.ericlewis.ai${path}`, {
            method: "POST",
            headers: {
              "Content-Type": "application/json",
              "X-Herb-Model": "herb-hybrid",
              "Cache-Control": "no-store",
            },
            body: JSON.stringify(payload),
          }),
          ENV_FULL,
          CTX,
        );
        assert.equal(rMmHdr.status, 200, `${path} ${label} should succeed`);
        assert.equal(rMmHdr.headers.get("X-Herb-Routed-Target"), "herb-omni-next");
        assert.equal(rMmHdr.headers.get("X-Herb-Route-Reason"), "multimodal_payload");
        assert.equal(seen.at(-1).origin, "https://omninext.example");
        assert.equal(seen.at(-1).headerModel, "herb-omni-next");
      }

      // Same with body model: "herb-auto" & X-Herb-Model: "herb-auto", plus "herb-hybrid-fast"
      const rDirectBox = await worker.fetch(
        new Request(`https://herb.ericlewis.ai${path}`, {
          method: "POST",
          headers: {
            "Content-Type": "application/json",
            "X-Herb-Model": "herb-auto",
            "Cache-Control": "no-store",
          },
          body: JSON.stringify({ model: "herb-auto", state: "locate", questions: { b: { type: "box", instructions: "cat" } } }),
        }),
        ENV_FULL,
        CTX,
      );
      assert.equal(rDirectBox.status, 200);
      assert.equal(seen.at(-1).origin, "https://omninext.example");
      assert.equal(seen.at(-1).bodyModel, "herb-omni-next");
      assert.equal(seen.at(-1).headerModel, "herb-omni-next");

      const rDirectFast = await worker.fetch(
        new Request(`https://herb.ericlewis.ai${path}`, {
          method: "POST",
          headers: {
            "Content-Type": "application/json",
            "X-Herb-Model": "herb-hybrid-fast",
            "Cache-Control": "no-store",
          },
          body: JSON.stringify({ model: "herb-hybrid-fast", state: "fast pure text", questions: { q: { type: "noul" } } }),
        }),
        ENV_FULL,
        CTX,
      );
      assert.equal(rDirectFast.status, 200);
      assert.equal(seen.at(-1).origin, "https://primary.example");
      assert.equal(seen.at(-1).bodyModel, "herb-150m");
      assert.equal(seen.at(-1).headerModel, "herb-150m");
    }

    // 2. Multipart /v1/systemone WITH and WITHOUT X-Herb-Model rewrites request part + header cleanly for strict origin
    for (const withHeader of [false, true]) {
      for (const alias of ["herb-hybrid", "herb-auto", "herb-hybrid-fast", "herb-omni-v4"]) {
        const fd = new FormData();
        fd.append("request", JSON.stringify({ model: alias, state: "mp strict", questions: { q: { type: "noul" } } }));
        fd.append("clip", new Blob(["wav"], { type: "audio/wav" }), "clip.wav");
        const headers = withHeader ? { "X-Herb-Model": alias } : {};
        const rMp = await worker.fetch(
          new Request("https://herb.ericlewis.ai/v1/systemone", {
            method: "POST",
            headers,
            body: fd,
          }),
          ENV_FULL,
          CTX,
        );
        assert.equal(rMp.status, 200, `multipart alias=${alias} withHeader=${withHeader}`);
        assert.equal(rMp.headers.get("X-Herb-Routed-Target"), "herb-omni-next");
        assert.equal(seen.at(-1).origin, "https://omninext.example");
        assert.equal(seen.at(-1).bodyModel, "herb-omni-next");
        if (withHeader) {
          assert.equal(seen.at(-1).headerModel, "herb-omni-next");
        }
      }
    }

    // Header X-Herb-Model: herb-hybrid + multipart request part carrying model: "herb-latest"
    const fdDropin = new FormData();
    fdDropin.append("request", JSON.stringify({ model: "herb-latest", state: "mp dropin", questions: { q: { type: "noul" } } }));
    fdDropin.append("img", new Blob(["png"], { type: "image/png" }), "img.png");
    const rMpDropin = await worker.fetch(
      new Request("https://herb.ericlewis.ai/v1/systemone", {
        method: "POST",
        headers: { "X-Herb-Model": "herb-hybrid" },
        body: fdDropin,
      }),
      ENV_FULL,
      CTX,
    );
    assert.equal(rMpDropin.status, 200);
    assert.equal(seen.at(-1).bodyModel, "herb-omni-next");
    assert.equal(seen.at(-1).headerModel, "herb-omni-next");

    // 3. Compressed (Content-Encoding: gzip/br/deflate) and oversized streamed paths MUST fail closed (415) without calling origin
    const countBeforeFailClosed = seen.length;
    for (const [path, headers] of [
      ["/v1/systemone", { "Content-Type": "application/json", "Content-Encoding": "gzip", "X-Herb-Model": "herb-hybrid" }],
      ["/v1/systemone", { "Content-Type": "application/json", "Content-Encoding": "br", "X-Herb-Model": "herb-auto" }],
      ["/v1/systemone", { "Content-Type": "application/json", "Content-Encoding": "deflate", "X-Herb-Model": "herb-omni-v4" }],
      ["/v1/decide", { "Content-Type": "application/json", "Content-Encoding": "gzip", "X-Herb-Model": "herb-hybrid-fast" }],
      ["/v1/systemone", { "Content-Type": "application/json", "Content-Length": String(21 * 1024 * 1024), "X-Herb-Model": "herb-hybrid" }],
      ["/v1/decide", { "Content-Type": "application/json", "Content-Length": String(21 * 1024 * 1024), "X-Herb-Model": "herb-hybrid" }],
      ["/v1/systemone", { "Content-Type": "multipart/form-data; boundary=x", "Content-Length": String(21 * 1024 * 1024), "X-Herb-Model": "herb-hybrid" }],
    ]) {
      const rErr = await worker.fetch(
        new Request(`https://herb.ericlewis.ai${path}`, {
          method: "POST",
          headers,
          body: new Uint8Array([0x1f, 0x8b, 0x08, 0x00]),
        }),
        ENV_FULL,
        CTX,
      );
      assert.equal(rErr.status, 415, `${path} ${JSON.stringify(headers)} should fail closed 415`);
      assert.equal(rErr.headers.get("Access-Control-Allow-Origin"), "*");
      const errBody = await rErr.json();
      assert.match(errBody.detail, /uncompressed JSON|canonical model ID/i);
    }
    assert.equal(seen.length, countBeforeFailClosed);

    // Canonical model ID over gzip streams cleanly to strict origin
    const rCanonGzip = await worker.fetch(
      new Request("https://herb.ericlewis.ai/v1/systemone", {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
          "Content-Encoding": "gzip",
          "X-Herb-Model": "herb-omni-next",
        },
        body: new Uint8Array([0x1f, 0x8b, 0x08, 0x00]),
      }),
      ENV_FULL,
      CTX,
    );
    assert.equal(rCanonGzip.status, 200);
    assert.equal(seen.at(-1).origin, "https://omninext.example");
    assert.equal(seen.at(-1).headerModel, "herb-omni-next");

    // 4. (a) Bounded length-unknown 30 MiB chunked ReadableStream aborts early before 30 MiB & fails closed
    const makeTrackedStream = (totalChunks = 30, chunkSize = 1024 * 1024) => {
      const tracker = { chunksPulled: 0, bytesPulled: 0, canceled: false };
      const stream = new ReadableStream({
        pull(controller) {
          if (tracker.chunksPulled >= totalChunks) {
            controller.close();
            return;
          }
          tracker.chunksPulled += 1;
          tracker.bytesPulled += chunkSize;
          controller.enqueue(new Uint8Array(chunkSize));
        },
        cancel() {
          tracker.canceled = true;
        },
      });
      return { stream, tracker };
    };

    const countBeforeBounded = seen.length;
    for (const [path, contentType, extraHeaders, expectedStatus] of [
      ["/v1/systemone", "application/json", {}, 413],
      ["/v1/decide", "application/json", {}, 413],
      ["/v1/systemone", "multipart/form-data; boundary=x", {}, 413],
      ["/v1/systemone", "application/json", { "X-Herb-Model": "herb-hybrid" }, 415],
      ["/v1/decide", "application/json", { "X-Herb-Model": "herb-omni-v4" }, 415],
      ["/v1/systemone", "multipart/form-data; boundary=x", { "X-Herb-Model": "herb-hybrid" }, 415],
    ]) {
      const { stream, tracker } = makeTrackedStream(30, 1024 * 1024);
      const req = new Request(`https://herb.ericlewis.ai${path}`, {
        method: "POST",
        headers: { "Content-Type": contentType, ...extraHeaders },
        body: stream,
        duplex: "half",
      });
      req.arrayBuffer = () => {
        throw new Error("request.arrayBuffer() MUST NOT be called on bounded streamed reads");
      };
      const rStreamErr = await worker.fetch(req, ENV_FULL, CTX);
      assert.equal(rStreamErr.status, expectedStatus, `${path} ${JSON.stringify(extraHeaders)}`);
      assert.equal(rStreamErr.headers.get("Access-Control-Allow-Origin"), "*");
      assert.equal(tracker.canceled, true, "stream must cancel immediately on budget exceed");
      assert.ok(
        tracker.bytesPulled <= 21 * 1024 * 1024,
        `expected early abort <= 21 MiB, got ${tracker.bytesPulled}`,
      );
      const bodyErr = await rStreamErr.json();
      assert.ok(typeof bodyErr.detail === "string" && bodyErr.detail.length > 0);
    }

    // Oversized Content-Length (>20 MiB) without X-Herb-Model + unreadable JSON/multipart fail closed
    for (const [path, headers, body, expectedStatus] of [
      ["/v1/systemone", { "Content-Type": "application/json", "Content-Length": String(21 * 1024 * 1024) }, new Uint8Array([0x7b]), 413],
      ["/v1/decide", { "Content-Type": "application/json", "Content-Length": String(21 * 1024 * 1024) }, new Uint8Array([0x7b]), 413],
      ["/v1/systemone", { "Content-Type": "multipart/form-data; boundary=x", "Content-Length": String(21 * 1024 * 1024) }, new Uint8Array([0x2d]), 413],
      ["/v1/systemone", { "Content-Type": "application/json" }, "{bad json", 415],
      ["/v1/decide", { "Content-Type": "application/json", "X-Herb-Model": "herb-hybrid" }, "{bad json", 415],
      ["/v1/systemone", { "Content-Type": "application/json", "X-Herb-Model": "herb-omni-v4" }, "[1,2,3]", 415],
      ["/v1/systemone", { "Content-Type": "multipart/form-data; boundary=bad" }, "--bad--", 415],
      ["/v1/systemone", { "Content-Type": "multipart/form-data; boundary=bad", "X-Herb-Model": "herb-hybrid" }, "--bad--", 415],
    ]) {
      const rFail = await worker.fetch(
        new Request(`https://herb.ericlewis.ai${path}`, { method: "POST", headers, body }),
        ENV_FULL,
        CTX,
      );
      assert.equal(rFail.status, expectedStatus, `${path} ${JSON.stringify(headers)}`);
      assert.equal(rFail.headers.get("Access-Control-Allow-Origin"), "*");
    }
    assert.equal(seen.length, countBeforeBounded);

    // 5. (b) TypeSafe-Danger-Zone-Audio / Images on valid JSON are NEVER discarded on /v1/decide & /v1/systemone
    for (const path of ["/v1/decide", "/v1/systemone"]) {
      for (const [dzHeader, alias] of [
        [{ "TypeSafe-Danger-Zone-Audio": "true" }, "herb-hybrid"],
        [{ "TypeSafe-Danger-Zone-Images": "true" }, "herb-hybrid-fast"],
      ]) {
        const rDz = await worker.fetch(
          new Request(`https://herb.ericlewis.ai${path}`, {
            method: "POST",
            headers: {
              "Content-Type": "application/json",
              "X-Herb-Model": alias,
              ...dzHeader,
            },
            body: JSON.stringify({
              model: alias,
              state: `text state with danger-zone header on ${path}`,
              questions: { q: { type: "noul" } },
            }),
          }),
          ENV_FULL,
          CTX,
        );
        assert.equal(rDz.status, 200, `${path} ${alias} ${JSON.stringify(dzHeader)}`);
        assert.equal(rDz.headers.get("X-Herb-Routed-Target"), "herb-omni-next");
        assert.equal(rDz.headers.get("X-Herb-Route-Reason"), "multimodal_payload");
        assert.equal(seen.at(-1).origin, "https://omninext.example");
        assert.equal(seen.at(-1).bodyModel, "herb-omni-next");
        assert.equal(seen.at(-1).headerModel, "herb-omni-next");
      }
    }

    // 6. (c) Canonical streaming is preserved across 30 MiB length-unknown ReadableStream when explicit canonical X-Herb-Model is set
    for (const [path, contentType] of [
      ["/v1/systemone", "application/json"],
      ["/v1/decide", "application/json"],
      ["/v1/systemone", "multipart/form-data; boundary=x"],
    ]) {
      const { stream, tracker } = makeTrackedStream(30, 1024 * 1024);
      const rCanonStream = await worker.fetch(
        new Request(`https://herb.ericlewis.ai${path}`, {
          method: "POST",
          headers: {
            "Content-Type": contentType,
            "X-Herb-Model": "herb-omni-next",
          },
          body: stream,
          duplex: "half",
        }),
        ENV_FULL,
        CTX,
      );
      assert.equal(rCanonStream.status, 200, `canonical stream ${path} ${contentType}`);
      assert.equal(tracker.canceled, false);
      assert.equal(seen.at(-1).origin, "https://omninext.example");
      assert.equal(seen.at(-1).headerModel, "herb-omni-next");
      assert.equal(seen.at(-1).hasStreamBody, true);
      assert.equal(seen.at(-1).streamBytes, 30 * 1024 * 1024);
    }

    // 7. Strict-origin parity across BOTH sides of the 512 KiB cache cutoff (<512 KiB vs ~600 KiB)
    // Even with canonical X-Herb-Model: herb-omni-next, inspection uses the full 20 MiB budget
    // so body model aliases (jev-latest -> herb-omni-next, herb-hybrid -> herb-380m) still normalize identically.
    const smallState = "s".repeat(128);
    const largeState = "s".repeat(600 * 1024);
    for (const [label, stateText, expectedCache] of [
      ["below_512k_cacheable", smallState, "MISS"],
      ["above_512k_uncacheable", largeState, "PASS"],
    ]) {
      const rJev = await worker.fetch(
        new Request("https://herb.ericlewis.ai/v1/systemone", {
          method: "POST",
          headers: {
            "Content-Type": "application/json",
            "X-Herb-Model": "herb-omni-next",
          },
          body: JSON.stringify({
            model: "jev-latest",
            state: `${label}:${stateText}`,
            questions: { q: { type: "noul" } },
          }),
        }),
        ENV_FULL,
        CTX,
      );
      assert.equal(rJev.status, 200, `jev-latest parity ${label}`);
      assert.equal(rJev.headers.get("X-Herb-Cache"), expectedCache);
      assert.equal(seen.at(-1).origin, "https://omninext.example");
      assert.equal(seen.at(-1).bodyModel, "herb-omni-next");
      assert.equal(seen.at(-1).headerModel, "herb-omni-next");

      const rHybridBody = await worker.fetch(
        new Request("https://herb.ericlewis.ai/v1/systemone", {
          method: "POST",
          headers: {
            "Content-Type": "application/json",
            "X-Herb-Model": "herb-omni-next",
          },
          body: JSON.stringify({
            model: "herb-hybrid",
            state: `${label}-hybrid:${stateText}`,
            questions: { q: { type: "noul" } },
          }),
        }),
        ENV_FULL,
        CTX,
      );
      assert.equal(rHybridBody.status, 200, `herb-hybrid body parity ${label}`);
      assert.equal(rHybridBody.headers.get("X-Herb-Cache"), expectedCache);
      assert.equal(seen.at(-1).origin, "https://primary.example");
      assert.equal(seen.at(-1).bodyModel, "herb-150m");
      assert.equal(seen.at(-1).headerModel, "herb-150m");
    }

    // 8. Positive canonical validation: unknown X-Herb-Model rejected cleanly, and unbound endpoints never stream canonically
    const countBeforeInvalid = seen.length;
    for (const [path, headers, body] of [
      ["/v1/systemone", { "Content-Type": "application/json", "X-Herb-Model": "not-a-model" }, JSON.stringify({ state: "s", questions: { q: { type: "noul" } } })],
      ["/v1/decide", { "Content-Type": "application/json", "X-Herb-Model": "not-a-model" }, JSON.stringify({ model: "not-a-model", state: "s", questions: { q: { type: "noul" } } })],
      ["/v1/systemone", { "Content-Type": "application/json", "Content-Encoding": "gzip", "X-Herb-Model": "not-a-model" }, new Uint8Array([0x1f, 0x8b])],
      ["/v1/systemone", { "Content-Type": "multipart/form-data; boundary=x", "X-Herb-Model": "not-a-model" }, "--x--"],
      ["/v1/decide", { "Content-Type": "application/json", "Content-Length": String(21 * 1024 * 1024), "X-Herb-Model": "not-a-model" }, new Uint8Array([0x7b])],
    ]) {
      const rUnknown = await worker.fetch(
        new Request(`https://herb.ericlewis.ai${path}`, { method: "POST", headers, body }),
        ENV_FULL,
        CTX,
      );
      assert.equal(rUnknown.status, 400, `unknown model ${path} ${JSON.stringify(headers)}`);
      assert.equal(rUnknown.headers.get("Access-Control-Allow-Origin"), "*");
      const errJson = await rUnknown.json();
      assert.match(errJson.detail, /Unknown X-Herb-Model/i);
    }

    // Unbound dedicated endpoint canonical ID (herb-omni-next without bound URL) must NOT stream canonically
    const envNoDedicated = { ...ENV };
    for (const [modelName, expectedStatus] of [
      ["herb-omni-next", 415],
    ]) {
      const { stream, tracker } = makeTrackedStream(30, 1024 * 1024);
      const rUnbound = await worker.fetch(
        new Request("https://herb.ericlewis.ai/v1/decide", {
          method: "POST",
          headers: { "Content-Type": "application/json", "X-Herb-Model": modelName },
          body: stream,
          duplex: "half",
        }),
        envNoDedicated,
        CTX,
      );
      assert.equal(rUnbound.status, expectedStatus, `unbound ${modelName} stream must fail closed`);
      assert.equal(tracker.canceled, true);
    }

    // 9. Mid-read ReadableStream rejection returns structured 415 JSON + CORS without throwing or leaking reader lock
    const makeErroringStream = () => {
      let count = 0;
      return new ReadableStream({
        pull(controller) {
          if (count === 0) {
            count += 1;
            controller.enqueue(new TextEncoder().encode('{"state":"partial"'));
            return;
          }
          controller.error(new Error("simulated client disconnect mid-read"));
        },
      });
    };

    for (const [path, contentType, extraHeaders] of [
      ["/v1/systemone", "application/json", {}],
      ["/v1/systemone", "application/json", { "X-Herb-Model": "herb-omni-next" }],
      ["/v1/systemone", "multipart/form-data; boundary=x", {}],
      ["/v1/decide", "application/json", {}],
      ["/v1/decide", "application/json", { "X-Herb-Model": "herb-hybrid" }],
    ]) {
      const stream = makeErroringStream();
      const req = new Request(`https://herb.ericlewis.ai${path}`, {
        method: "POST",
        headers: { "Content-Type": contentType, ...extraHeaders },
        body: stream,
        duplex: "half",
      });
      const rStreamFail = await worker.fetch(req, ENV_FULL, CTX);
      assert.equal(rStreamFail.status, 415, `errored stream on ${path} ${JSON.stringify(extraHeaders)}`);
      assert.equal(rStreamFail.headers.get("Content-Type"), "application/json");
      assert.equal(rStreamFail.headers.get("Access-Control-Allow-Origin"), "*");
      assert.equal(rStreamFail.headers.get("X-Herb-Cache"), "BYPASS");
      assert.equal(req.body.locked, false, "reader lock must be cleaned up on stream read failure");
      const errBody = await rStreamFail.json();
      assert.match(errBody.detail, /Unable to read/i);
    }
    assert.equal(seen.length, countBeforeInvalid);
  } finally {
    globalThis.fetch = origFetch;
  }
});

test("herb-380m delisting: /v1/models omission, soft alias to herb-150m with X-Herb-Deprecated, and HERB_380M_DELIST_MODE=410", async () => {
  const seen = [];
  const origFetch = globalThis.fetch;
  globalThis.fetch = async (url, init) => {
    const headers = new Headers(init?.headers);
    let bodyJson = null;
    if (init?.body instanceof Uint8Array || init?.body instanceof ArrayBuffer) {
      try {
        bodyJson = JSON.parse(new TextDecoder().decode(init.body));
      } catch {
        bodyJson = null;
      }
    }
    seen.push({ url: String(url), headerModel: headers.get("x-herb-model"), bodyJson });
    if (String(url).endsWith("/v1/models")) {
      return new Response(
        JSON.stringify({
          models: [
            { name: "herb-150m", description: "primary", release_date: "2026-12-01" },
            { name: "herb-380m", description: "stale upstream entry", release_date: "2026-12-01" },
          ],
        }),
        { status: 200, headers: { "Content-Type": "application/json" } },
      );
    }
    if (String(url).includes("/health")) {
      return new Response(JSON.stringify({ status: "ok", model: "herb-150m" }), {
        status: 200,
        headers: { "Content-Type": "application/json" },
      });
    }
    if (bodyJson?.model && bodyJson.model !== "herb-150m") {
      return new Response(JSON.stringify({ detail: `Unknown model ${bodyJson.model}` }), {
        status: 400,
        headers: { "Content-Type": "application/json" },
      });
    }
    if (headers.get("x-herb-model") && headers.get("x-herb-model") !== "herb-150m") {
      return new Response(JSON.stringify({ detail: `Unknown header ${headers.get("x-herb-model")}` }), {
        status: 400,
        headers: { "Content-Type": "application/json" },
      });
    }
    return new Response(
      JSON.stringify({ model: "herb-150m", answers: { q: { type: "noul", noul: 0.91 } }, usage: { input_tokens: 10 } }),
      { status: 200, headers: { "Content-Type": "application/json" } },
    );
  };

  try {
    // 1. /v1/models omits herb-380m, herb-380m-latest, and ericlewis/herb-380m (even if upstream or env mentions it)
    for (const testEnv of [
      ENV,
      { ...ENV, HERB_380M_ENDPOINT_URL: "https://herb380m.example/" },
      { ...ENV, HERB_380M_DELIST_MODE: "410" },
    ]) {
      installMockCaches();
      const rModels = await worker.fetch(new Request("https://herb.ericlewis.ai/v1/models"), testEnv, CTX);
      assert.equal(rModels.status, 200);
      const names = (await rModels.json()).models.map((m) => m.name);
      assert.ok(names.includes("herb-150m"));
      assert.ok(!names.includes("herb-380m"));
      assert.ok(!names.includes("herb-380m-latest"));
      assert.ok(!names.includes("ericlewis/herb-380m"));
    }

    // 2. Soft deprecation (HERB_380M_DELIST_MODE unset or "alias_150m") with HERB_380M_ENDPOINT_URL unset:
    //    routes to herb-150m, rewrites forwarded model/header to herb-150m, emits X-Herb-Deprecated & X-Herb-Model-Resolved on MISS & HIT
    for (const delistEnv of [ENV, { ...ENV, HERB_380M_DELIST_MODE: "alias_150m" }]) {
      for (const alias of ["herb-380m", "herb-380m-latest", "ericlewis/herb-380m"]) {
        installMockCaches();
        const reqBody = JSON.stringify({
          model: alias,
          state: `soft delist ${alias}`,
          questions: { q: { type: "noul" } },
        });
        const rMiss = await worker.fetch(
          new Request("https://herb.ericlewis.ai/v1/systemone", {
            method: "POST",
            headers: { "Content-Type": "application/json", "X-Herb-Model": alias },
            body: reqBody,
          }),
          delistEnv,
          CTX,
        );
        assert.equal(rMiss.status, 200);
        assert.equal(rMiss.headers.get("X-Herb-Cache"), "MISS");
        assert.equal(rMiss.headers.get("X-Herb-Upstream"), "herb-150m");
        assert.equal(rMiss.headers.get("X-Herb-Routed-Target"), "herb-150m");
        assert.equal(rMiss.headers.get("X-Herb-Deprecated"), "herb-380m");
        assert.equal(rMiss.headers.get("X-Herb-Model-Resolved"), "herb-150m");
        const exposed = rMiss.headers.get("Access-Control-Expose-Headers") || "";
        assert.match(exposed, /\bX-Herb-Deprecated\b/);
        assert.match(exposed, /\bX-Herb-Model-Resolved\b/);
        assert.equal(seen.at(-1).url, "https://primary.example/v1/systemone");
        assert.equal(seen.at(-1).bodyJson.model, "herb-150m");
        assert.equal(seen.at(-1).headerModel, "herb-150m");

        const rHit = await worker.fetch(
          new Request("https://herb.ericlewis.ai/v1/systemone", {
            method: "POST",
            headers: { "Content-Type": "application/json", "X-Herb-Model": alias },
            body: reqBody,
          }),
          delistEnv,
          CTX,
        );
        assert.equal(rHit.status, 200);
        assert.equal(rHit.headers.get("X-Herb-Cache"), "HIT");
        assert.equal(rHit.headers.get("X-Herb-Deprecated"), "herb-380m");
        assert.equal(rHit.headers.get("X-Herb-Model-Resolved"), "herb-150m");
      }

      // Direct POST /v1/decide & GET /health also soft-alias with deprecation headers
      const rDecide = await worker.fetch(
        new Request("https://herb.ericlewis.ai/v1/decide", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ model: "herb-380m", state: "s", questions: { q: { type: "noul" } } }),
        }),
        delistEnv,
        CTX,
      );
      assert.equal(rDecide.status, 200);
      assert.equal(rDecide.headers.get("X-Herb-Routed-Target"), "herb-150m");
      assert.equal(rDecide.headers.get("X-Herb-Deprecated"), "herb-380m");
      assert.equal(rDecide.headers.get("X-Herb-Model-Resolved"), "herb-150m");
      assert.equal(seen.at(-1).bodyJson.model, "herb-150m");

      const rHealth = await worker.fetch(
        new Request("https://herb.ericlewis.ai/health?model=herb-380m"),
        delistEnv,
        CTX,
      );
      assert.equal(rHealth.status, 200);
      assert.equal(rHealth.headers.get("X-Herb-Upstream"), "herb-150m");
      assert.equal(rHealth.headers.get("X-Herb-Deprecated"), "herb-380m");
      assert.equal(rHealth.headers.get("X-Herb-Model-Resolved"), "herb-150m");
    }

    // 3. Explicit HERB_380M_ENDPOINT_URL (when HERB_380M_DELIST_MODE != "410") preserves backward compat without deprecation header,
    //    while herb-hybrid / herb-auto pure-text still route directly to herb-150m
    const stagingEnv = { ...ENV, HERB_380M_ENDPOINT_URL: "https://herb380m.example/" };
    const rStagingHybrid = await worker.fetch(
      new Request("https://herb.ericlewis.ai/v1/systemone", {
        method: "POST",
        headers: { "Content-Type": "application/json", "Cache-Control": "no-store" },
        body: JSON.stringify({ model: "herb-auto", state: "s", questions: { q: { type: "noul" } } }),
      }),
      stagingEnv,
      CTX,
    );
    assert.equal(rStagingHybrid.status, 200);
    assert.equal(rStagingHybrid.headers.get("X-Herb-Routed-Target"), "herb-150m");
    assert.equal(rStagingHybrid.headers.get("X-Herb-Deprecated"), null);

    // 4. Strict delist mode (HERB_380M_DELIST_MODE="410") fails closed with HTTP 410 Gone JSON + CORS (zero upstream calls)
    for (const strictEnv of [
      { ...ENV, HERB_380M_DELIST_MODE: "410" },
      { ...ENV, HERB_380M_ENDPOINT_URL: "https://herb380m.example/", HERB_380M_DELIST_MODE: "410" },
    ]) {
      const seenBefore410 = seen.length;
      for (const alias of ["herb-380m", "herb-380m-latest", "ericlewis/herb-380m"]) {
        const fd410 = new FormData();
        fd410.append("request", JSON.stringify({ model: alias, state: "mp", questions: { q: { type: "noul" } } }));
        fd410.append("img", new Blob(["png"], { type: "image/png" }), "img.png");

        for (const req of [
          new Request("https://herb.ericlewis.ai/v1/systemone", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ model: alias, state: "s", questions: { q: { type: "noul" } } }),
          }),
          new Request("https://herb.ericlewis.ai/v1/systemone", {
            method: "POST",
            body: fd410,
          }),
          new Request("https://herb.ericlewis.ai/v1/decide", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ model: alias, state: "s", questions: { q: { type: "noul" } } }),
          }),
          new Request("https://herb.ericlewis.ai/v1/systemone", {
            method: "POST",
            headers: {
              "Content-Type": "application/json",
              "Content-Encoding": "gzip",
              "X-Herb-Model": alias,
            },
            body: new Uint8Array([0x1f, 0x8b]),
          }),
          new Request(`https://herb.ericlewis.ai/health?model=${encodeURIComponent(alias)}`),
          new Request("https://herb.ericlewis.ai/health", { headers: { "X-Herb-Model": alias } }),
        ]) {
          const r410 = await worker.fetch(req, strictEnv, CTX);
          assert.equal(r410.status, 410, `expected 410 for ${alias} ${req.url}`);
          assert.equal(r410.headers.get("Content-Type"), "application/json");
          assert.equal(r410.headers.get("Access-Control-Allow-Origin"), "*");
          assert.equal(r410.headers.get("X-Herb-Cache"), "BYPASS");
          assert.equal(r410.headers.get("X-Herb-Deprecated"), "herb-380m");
          const body410 = await r410.json();
          assert.match(body410.detail, /delisted/i);
          assert.match(body410.detail, /herb-150m/);
          assert.match(body410.detail, /herb-hybrid/);
        }
      }
      assert.equal(seen.length, seenBefore410, "HERB_380M_DELIST_MODE=410 must never call upstream");
    }

    // 5. Regression (a): HERB_380M_DELIST_MODE="410" must inspect multipart & /v1/decide bodies BEFORE
    //    taking headerCanon.ok fast path (so X-Herb-Model: herb-150m/herb-omni + body model: "herb-380m" returns 410),
    //    and fail closed on uninspectable bodies when any herb-380m hint is present.
    const strict410Env = { ...ENV, HERB_380M_DELIST_MODE: "410" };
    const seenBeforeBypass410 = seen.length;
    for (const hdrModel of ["herb-150m", "herb-omni"]) {
      for (const bodyAlias of ["herb-380m", "herb-380m-latest", "ericlewis/herb-380m"]) {
        const fdBypass = new FormData();
        fdBypass.append(
          "request",
          JSON.stringify({ model: bodyAlias, state: "mp", questions: { q: { type: "noul" } } }),
        );
        fdBypass.append("img", new Blob(["png"], { type: "image/png" }), "img.png");
        const rMp410 = await worker.fetch(
          new Request("https://herb.ericlewis.ai/v1/systemone", {
            method: "POST",
            headers: { "X-Herb-Model": hdrModel },
            body: fdBypass,
          }),
          strict410Env,
          CTX,
        );
        assert.equal(rMp410.status, 410, `multipart ${hdrModel}+${bodyAlias} must return 410`);
        assert.equal(rMp410.headers.get("Access-Control-Allow-Origin"), "*");
        assert.equal(rMp410.headers.get("X-Herb-Deprecated"), "herb-380m");

        const rDecide410 = await worker.fetch(
          new Request("https://herb.ericlewis.ai/v1/decide", {
            method: "POST",
            headers: { "Content-Type": "application/json", "X-Herb-Model": hdrModel },
            body: JSON.stringify({ model: bodyAlias, state: "s", questions: { q: { type: "noul" } } }),
          }),
          strict410Env,
          CTX,
        );
        assert.equal(rDecide410.status, 410, `/v1/decide ${hdrModel}+${bodyAlias} must return 410`);
        assert.equal(rDecide410.headers.get("Access-Control-Allow-Origin"), "*");
        assert.equal(rDecide410.headers.get("X-Herb-Deprecated"), "herb-380m");

        const rSys410 = await worker.fetch(
          new Request("https://herb.ericlewis.ai/v1/systemone", {
            method: "POST",
            headers: { "Content-Type": "application/json", "X-Herb-Model": hdrModel },
            body: JSON.stringify({ model: bodyAlias, state: "s", questions: { q: { type: "noul" } } }),
          }),
          strict410Env,
          CTX,
        );
        assert.equal(rSys410.status, 410, `/v1/systemone ${hdrModel}+${bodyAlias} must return 410`);
      }
    }

    // Uninspectable bodies under strict 410 mode fail closed (410 when query/header hint present, 415/413 on unreadable/oversized with canonical header)
    const rQueryHintZstd = await worker.fetch(
      new Request("https://herb.ericlewis.ai/v1/systemone?model=herb-380m", {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
          "Content-Encoding": "zstd",
          "X-Herb-Model": "herb-150m",
        },
        body: new Uint8Array([0x28, 0xb5, 0x2f, 0xfd]),
      }),
      strict410Env,
      CTX,
    );
    assert.equal(rQueryHintZstd.status, 410);

    const rBadJson410 = await worker.fetch(
      new Request("https://herb.ericlewis.ai/v1/systemone", {
        method: "POST",
        headers: { "Content-Type": "application/json", "X-Herb-Model": "herb-150m" },
        body: '{"model":"herb-380m"',
      }),
      strict410Env,
      CTX,
    );
    assert.equal(rBadJson410.status, 415);
    assert.equal(seen.length, seenBeforeBypass410, "strict 410 bypass/fail-closed checks must never call upstream");

    // Non-380m multipart / /v1/decide with X-Herb-Model: herb-150m still succeeds under strict 410 mode
    const rOkDecide410 = await worker.fetch(
      new Request("https://herb.ericlewis.ai/v1/decide", {
        method: "POST",
        headers: { "Content-Type": "application/json", "X-Herb-Model": "herb-150m" },
        body: JSON.stringify({ model: "herb-150m", state: "s", questions: { q: { type: "noul" } } }),
      }),
      strict410Env,
      CTX,
    );
    assert.equal(rOkDecide410.status, 200);

    // 6. Regression (b): compressed (zstd/gzip) and >20 MiB streamed requests carrying X-Herb-Model: herb-380m
    //    in soft-alias mode (unset or alias_150m) cleanly route to herb-150m with rewritten header + X-Herb-Deprecated
    for (const softEnv of [ENV, { ...ENV, HERB_380M_DELIST_MODE: "alias_150m" }]) {
      for (const alias of ["herb-380m", "herb-380m-latest", "ericlewis/herb-380m"]) {
        for (const [path, encoding] of [
          ["/v1/systemone", "zstd"],
          ["/v1/decide", "gzip"],
        ]) {
          const rCompressed = await worker.fetch(
            new Request(`https://herb.ericlewis.ai${path}`, {
              method: "POST",
              headers: {
                "Content-Type": "application/json",
                "Content-Encoding": encoding,
                "X-Herb-Model": alias,
              },
              body: new Uint8Array([0x28, 0xb5, 0x2f, 0xfd]),
            }),
            softEnv,
            CTX,
          );
          assert.equal(rCompressed.status, 200, `${path} ${encoding} ${alias} should soft-alias cleanly`);
          assert.equal(rCompressed.headers.get("X-Herb-Upstream"), "herb-150m");
          assert.equal(rCompressed.headers.get("X-Herb-Routed-Target"), "herb-150m");
          assert.equal(rCompressed.headers.get("X-Herb-Deprecated"), "herb-380m");
          assert.equal(rCompressed.headers.get("X-Herb-Model-Resolved"), "herb-150m");
          assert.equal(seen.at(-1).url, `https://primary.example${path}`);
          assert.equal(seen.at(-1).headerModel, "herb-150m");
        }

        // >20 MiB Content-Length and >20 MiB chunked ReadableStream with X-Herb-Model: herb-380m*
        const rOversizedLen = await worker.fetch(
          new Request("https://herb.ericlewis.ai/v1/systemone", {
            method: "POST",
            headers: {
              "Content-Type": "application/json",
              "Content-Length": String(21 * 1024 * 1024),
              "X-Herb-Model": alias,
            },
            body: new Uint8Array([0x7b, 0x7d]),
          }),
          softEnv,
          CTX,
        );
        assert.equal(rOversizedLen.status, 200, `>20 MiB Content-Length ${alias} should soft-alias cleanly`);
        assert.equal(rOversizedLen.headers.get("X-Herb-Routed-Target"), "herb-150m");
        assert.equal(rOversizedLen.headers.get("X-Herb-Deprecated"), "herb-380m");
        assert.equal(rOversizedLen.headers.get("X-Herb-Model-Resolved"), "herb-150m");
        assert.equal(seen.at(-1).headerModel, "herb-150m");
      }

      // Unknown-length 25 MiB ReadableStream across /v1/systemone and /v1/decide
      for (const path of ["/v1/systemone", "/v1/decide"]) {
        let chunks = 0;
        const bigStream = new ReadableStream({
          pull(controller) {
            if (chunks >= 25) {
              controller.close();
              return;
            }
            chunks += 1;
            controller.enqueue(new Uint8Array(1024 * 1024));
          },
        });
        const rStreamSoft = await worker.fetch(
          new Request(`https://herb.ericlewis.ai${path}`, {
            method: "POST",
            headers: { "Content-Type": "application/json", "X-Herb-Model": "herb-380m" },
            body: bigStream,
            duplex: "half",
          }),
          softEnv,
          CTX,
        );
        assert.equal(rStreamSoft.status, 200, `25 MiB stream ${path} X-Herb-Model: herb-380m should succeed`);
        assert.equal(rStreamSoft.headers.get("X-Herb-Routed-Target"), "herb-150m");
        assert.equal(rStreamSoft.headers.get("X-Herb-Deprecated"), "herb-380m");
        assert.equal(rStreamSoft.headers.get("X-Herb-Model-Resolved"), "herb-150m");
        assert.equal(seen.at(-1).headerModel, "herb-150m");
      }
    }
  } finally {
    globalThis.fetch = origFetch;
  }
});

test("HER-64 hermetic Strict-150M mock origin: strict 410 delist, separate herb-auto/herb-hybrid rewrite, and fail-closed uninspectable bounds", async () => {
  const upstreamCalls = [];
  const origFetch = globalThis.fetch;

  // Strict-150M mock origin: inspects BOTH body (JSON / multipart) AND X-Herb-Model header;
  // rejects anything other than canonical "herb-150m" with HTTP 400/422.
  globalThis.fetch = async (url, init) => {
    const parsedUrl = new URL(String(url));
    const headers = new Headers(init?.headers);
    const headerModel = headers.get("x-herb-model");
    const contentEncoding = (headers.get("content-encoding") || "").toLowerCase();

    let bodyModel = null;
    let bodyKind = "none";
    if (init?.body instanceof Uint8Array || init?.body instanceof ArrayBuffer) {
      if (contentEncoding) {
        bodyKind = `compressed:${contentEncoding}`;
      } else {
        bodyKind = "json";
        const parsed = JSON.parse(new TextDecoder().decode(init.body));
        if (typeof parsed?.model === "string") {
          bodyModel = parsed.model;
        }
      }
    } else if (init?.body instanceof FormData) {
      bodyKind = "multipart";
      const reqPart = init.body.get("request");
      const reqText = typeof reqPart === "string" ? reqPart : await reqPart.text();
      const parsed = JSON.parse(reqText);
      if (typeof parsed?.model === "string") {
        bodyModel = parsed.model;
      }
    } else if (typeof ReadableStream !== "undefined" && init?.body instanceof ReadableStream) {
      bodyKind = "stream";
      const reader = init.body.getReader();
      while (true) {
        const { done } = await reader.read();
        if (done) break;
      }
    }

    upstreamCalls.push({
      path: parsedUrl.pathname,
      bodyKind,
      bodyModel,
      headerModel,
    });

    if (headerModel !== null && headerModel !== "herb-150m") {
      return new Response(JSON.stringify({ detail: `Strict-150M rejected header model "${headerModel}"` }), {
        status: 400,
        headers: { "Content-Type": "application/json" },
      });
    }
    if (bodyModel !== null && bodyModel !== "herb-150m") {
      return new Response(JSON.stringify({ detail: `Strict-150M rejected body model "${bodyModel}"` }), {
        status: 422,
        headers: { "Content-Type": "application/json" },
      });
    }

    if (parsedUrl.pathname === "/health") {
      return new Response(JSON.stringify({ status: "ok", model: "herb-150m" }), {
        status: 200,
        headers: { "Content-Type": "application/json" },
      });
    }
    return new Response(
      JSON.stringify({
        model: "herb-150m",
        answers: { q: { type: "noul", noul: 0.93 } },
        usage: { input_tokens: 12 },
      }),
      { status: 200, headers: { "Content-Type": "application/json" } },
    );
  };

  const STRICT_150M_ENV = {
    UPSTREAM_URL: "https://strict-150m.example",
    CACHE_VERSION: "strict-150m-410-v1",
    CACHE_TTL_SECONDS: "60",
    HERB_380M_DELIST_MODE: "410",
  };

  const makeOversizedStream = (chunksCount = 25) => {
    let n = 0;
    return new ReadableStream({
      pull(controller) {
        if (n >= chunksCount) {
          controller.close();
          return;
        }
        n += 1;
        controller.enqueue(new Uint8Array(1024 * 1024));
      },
    });
  };

  try {
    installMockCaches();

    // 1. Explicit retired herb-380m IDs return 410 Gone JSON + CORS with 0 upstream calls across ALL request shapes
    for (const alias of ["herb-380m", "herb-380m-latest", "ericlewis/herb-380m"]) {
      for (const hdr of [undefined, alias, "herb-150m"]) {
        // /v1/systemone JSON
        const jsonHdrs = { "Content-Type": "application/json", ...(hdr ? { "X-Herb-Model": hdr } : {}) };
        const rSys = await worker.fetch(
          new Request("https://herb.ericlewis.ai/v1/systemone", {
            method: "POST",
            headers: jsonHdrs,
            body: JSON.stringify({ model: alias, state: "s", questions: { q: { type: "noul" } } }),
          }),
          STRICT_150M_ENV,
          CTX,
        );
        assert.equal(rSys.status, 410, `/v1/systemone JSON ${alias} hdr=${hdr}`);
        assert.equal(rSys.headers.get("Access-Control-Allow-Origin"), "*");
        assert.match((await rSys.json()).detail, /delisted/i);

        // /v1/systemone multipart/form-data
        const fd = new FormData();
        fd.append("request", JSON.stringify({ model: alias, state: "mp", questions: { q: { type: "noul" } } }));
        fd.append("img", new Blob(["png"], { type: "image/png" }), "img.png");
        const rMp = await worker.fetch(
          new Request("https://herb.ericlewis.ai/v1/systemone", {
            method: "POST",
            ...(hdr ? { headers: { "X-Herb-Model": hdr } } : {}),
            body: fd,
          }),
          STRICT_150M_ENV,
          CTX,
        );
        assert.equal(rMp.status, 410, `/v1/systemone multipart ${alias} hdr=${hdr}`);
        assert.equal(rMp.headers.get("Access-Control-Allow-Origin"), "*");

        // /v1/decide JSON
        const rDec = await worker.fetch(
          new Request("https://herb.ericlewis.ai/v1/decide", {
            method: "POST",
            headers: jsonHdrs,
            body: JSON.stringify({ model: alias, state: "s", questions: { q: { type: "noul" } } }),
          }),
          STRICT_150M_ENV,
          CTX,
        );
        assert.equal(rDec.status, 410, `/v1/decide JSON ${alias} hdr=${hdr}`);
        assert.equal(rDec.headers.get("Access-Control-Allow-Origin"), "*");
      }

      // Compressed zstd/gzip + >20 MiB Content-Length + 25 MiB chunked streams with retired alias or ?model= hint
      for (const [url, headers, body] of [
        [
          "https://herb.ericlewis.ai/v1/systemone",
          { "Content-Type": "application/json", "Content-Encoding": "zstd", "X-Herb-Model": alias },
          new Uint8Array([0x28, 0xb5, 0x2f, 0xfd]),
        ],
        [
          "https://herb.ericlewis.ai/v1/decide",
          { "Content-Type": "application/json", "Content-Encoding": "gzip", "X-Herb-Model": alias },
          new Uint8Array([0x1f, 0x8b, 0x08, 0x00]),
        ],
        [
          `https://herb.ericlewis.ai/v1/systemone?model=${encodeURIComponent(alias)}`,
          { "Content-Type": "application/json", "Content-Encoding": "zstd", "X-Herb-Model": "herb-150m" },
          new Uint8Array([0x28, 0xb5, 0x2f, 0xfd]),
        ],
        [
          "https://herb.ericlewis.ai/v1/systemone",
          { "Content-Type": "application/json", "Content-Length": String(21 * 1024 * 1024), "X-Herb-Model": alias },
          new Uint8Array([0x7b, 0x7d]),
        ],
        [
          `https://herb.ericlewis.ai/v1/decide?model=${encodeURIComponent(alias)}`,
          { "Content-Type": "application/json", "Content-Length": String(21 * 1024 * 1024), "X-Herb-Model": "herb-150m" },
          new Uint8Array([0x7b, 0x7d]),
        ],
        [
          "https://herb.ericlewis.ai/v1/systemone",
          { "Content-Type": "application/json", "X-Herb-Model": alias },
          makeOversizedStream(25),
        ],
      ]) {
        const init = {
          method: "POST",
          headers,
          body,
          ...(body instanceof ReadableStream ? { duplex: "half" } : {}),
        };
        const r410 = await worker.fetch(new Request(url, init), STRICT_150M_ENV, CTX);
        assert.equal(r410.status, 410, `expected 410 for ${url} ${JSON.stringify(headers)}`);
        assert.equal(r410.headers.get("Access-Control-Allow-Origin"), "*");
      }
    }
    assert.equal(upstreamCalls.length, 0, "strict 410 explicit herb-380m requests must make 0 upstream calls");

    // 2. Uninspectable / ambiguous requests under strict 410 mode fail closed with 0 upstream calls
    for (const [url, headers, body] of [
      // Compressed hybrid/auto aliases cannot inspect payload
      [
        "https://herb.ericlewis.ai/v1/systemone",
        { "Content-Type": "application/json", "Content-Encoding": "zstd", "X-Herb-Model": "herb-auto" },
        new Uint8Array([0x28, 0xb5, 0x2f, 0xfd]),
      ],
      [
        "https://herb.ericlewis.ai/v1/decide",
        { "Content-Type": "application/json", "Content-Encoding": "gzip", "X-Herb-Model": "herb-hybrid" },
        new Uint8Array([0x1f, 0x8b, 0x08, 0x00]),
      ],
      // Unreadable JSON/multipart even when X-Herb-Model: herb-150m is set
      [
        "https://herb.ericlewis.ai/v1/systemone",
        { "Content-Type": "application/json", "X-Herb-Model": "herb-150m" },
        '{"model":"herb-380m"',
      ],
      [
        "https://herb.ericlewis.ai/v1/decide",
        { "Content-Type": "application/json", "X-Herb-Model": "herb-150m" },
        '{"model":"herb-380m"',
      ],
      [
        "https://herb.ericlewis.ai/v1/systemone",
        { "Content-Type": "multipart/form-data; boundary=bad", "X-Herb-Model": "herb-150m" },
        "--bad--",
      ],
      // >20 MiB Content-Length without canonical header or with hybrid alias
      [
        "https://herb.ericlewis.ai/v1/systemone",
        { "Content-Type": "application/json", "Content-Length": String(21 * 1024 * 1024) },
        new Uint8Array([0x7b]),
      ],
      [
        "https://herb.ericlewis.ai/v1/decide",
        { "Content-Type": "application/json", "Content-Length": String(21 * 1024 * 1024), "X-Herb-Model": "herb-auto" },
        new Uint8Array([0x7b]),
      ],
      // >20 MiB chunked ReadableStream under strict 410 mode (even with X-Herb-Model: herb-150m) cannot be inspected
      [
        "https://herb.ericlewis.ai/v1/systemone",
        { "Content-Type": "application/json", "X-Herb-Model": "herb-150m" },
        makeOversizedStream(25),
      ],
      [
        "https://herb.ericlewis.ai/v1/systemone",
        { "Content-Type": "multipart/form-data; boundary=x", "X-Herb-Model": "herb-150m" },
        makeOversizedStream(25),
      ],
      [
        "https://herb.ericlewis.ai/v1/decide",
        { "Content-Type": "application/json", "X-Herb-Model": "herb-150m" },
        makeOversizedStream(25),
      ],
    ]) {
      const init = {
        method: "POST",
        headers,
        body,
        ...(body instanceof ReadableStream ? { duplex: "half" } : {}),
      };
      const rFailClosed = await worker.fetch(new Request(url, init), STRICT_150M_ENV, CTX);
      assert.ok(
        rFailClosed.status === 413 || rFailClosed.status === 415,
        `expected 413/415 fail-closed for ${url} ${JSON.stringify(headers)}, got ${rFailClosed.status}`,
      );
      assert.equal(rFailClosed.headers.get("Access-Control-Allow-Origin"), "*");
    }
    assert.equal(upstreamCalls.length, 0, "uninspectable/ambiguous requests under 410 must make 0 upstream calls");

    // 3. Separate herb-auto / herb-hybrid routing cleanly rewrites & forwards ONLY "herb-150m" to strict-150M origin
    for (const hybridAlias of ["herb-auto", "herb-hybrid"]) {
      for (const withHeader of [false, true]) {
        const hdrs = {
          "Content-Type": "application/json",
          "Cache-Control": "no-store",
          ...(withHeader ? { "X-Herb-Model": hybridAlias } : {}),
        };

        const rSysOk = await worker.fetch(
          new Request("https://herb.ericlewis.ai/v1/systemone", {
            method: "POST",
            headers: hdrs,
            body: JSON.stringify({ model: hybridAlias, state: "clean text", questions: { q: { type: "noul" } } }),
          }),
          STRICT_150M_ENV,
          CTX,
        );
        assert.equal(rSysOk.status, 200, `/v1/systemone ${hybridAlias} withHeader=${withHeader}`);
        assert.equal(rSysOk.headers.get("X-Herb-Routed-Target"), "herb-150m");
        assert.equal(rSysOk.headers.get("X-Herb-Deprecated"), null);
        assert.equal(upstreamCalls.at(-1).bodyModel, "herb-150m");
        assert.equal(upstreamCalls.at(-1).headerModel, withHeader ? "herb-150m" : null);

        const rDecOk = await worker.fetch(
          new Request("https://herb.ericlewis.ai/v1/decide", {
            method: "POST",
            headers: hdrs,
            body: JSON.stringify({ model: hybridAlias, state: "clean decide", questions: { q: { type: "noul" } } }),
          }),
          STRICT_150M_ENV,
          CTX,
        );
        assert.equal(rDecOk.status, 200, `/v1/decide ${hybridAlias} withHeader=${withHeader}`);
        assert.equal(rDecOk.headers.get("X-Herb-Routed-Target"), "herb-150m");
        assert.equal(rDecOk.headers.get("X-Herb-Deprecated"), null);
        assert.equal(upstreamCalls.at(-1).bodyModel, "herb-150m");
        assert.equal(upstreamCalls.at(-1).headerModel, withHeader ? "herb-150m" : null);
      }

      // Multipart inspectable request with herb-auto/herb-hybrid when only 150M origin is bound
      const fdHybrid = new FormData();
      fdHybrid.append("request", JSON.stringify({ model: hybridAlias, state: "mp", questions: { q: { type: "noul" } } }));
      fdHybrid.append("img", new Blob(["png"], { type: "image/png" }), "img.png");
      const rMpOk = await worker.fetch(
        new Request("https://herb.ericlewis.ai/v1/systemone", {
          method: "POST",
          headers: { "X-Herb-Model": hybridAlias },
          body: fdHybrid,
        }),
        STRICT_150M_ENV,
        CTX,
      );
      assert.equal(rMpOk.status, 200);
      assert.equal(rMpOk.headers.get("X-Herb-Routed-Target"), "herb-150m");
      assert.equal(upstreamCalls.at(-1).bodyModel, "herb-150m");
      assert.equal(upstreamCalls.at(-1).headerModel, "herb-150m");
    }
    assert.equal(upstreamCalls.length, 10);
  } finally {
    globalThis.fetch = origFetch;
  }
});

test("Single-piece herb-omni-dual routing, /v1/models advertisement, and herb-380m 410 preservation", async () => {
  const DUAL_URL = "https://6b1863c9788124b3781b173f.endpoints.huggingface.cloud";
  const DUAL_ENV = {
    UPSTREAM_URL: DUAL_URL,
    OMNI_UPSTREAM_URL: DUAL_URL,
    HERB_380M_ENDPOINT_URL: "",
    HERB_380M_DELIST_MODE: "410",
    HERB_OMNI_V3_ENDPOINT_URL: DUAL_URL,
    HERB_OMNI_NEXT_ENDPOINT_URL: DUAL_URL,
    CACHE_VERSION: "herb-dual-891edfa-9ef147e-delist380m",
    CACHE_TTL_SECONDS: "86400",
  };
  const CTX = { waitUntil() {} };

  for (const alias of ["herb-omni-dual", "herb-omni-dual-latest", "herb-dual", "ericlewis/herb-omni-dual"]) {
    assert.deepEqual(resolveRoute(alias, DUAL_ENV), {
      base: DUAL_URL,
      target: "herb-omni-dual",
      reason: "explicit_model",
    });
  }
  assert.equal(rewrittenUpstreamModel("herb-omni-dual", { target: "herb-omni-dual" }), null);
  assert.equal(rewrittenUpstreamModel("herb-dual", { target: "herb-omni-dual" }), "herb-omni-dual");
  assert.equal(rewrittenUpstreamModel("ericlewis/herb-omni-dual", { target: "herb-omni-dual" }), "herb-omni-dual");

  const entries = buildStaticModelEntries(DUAL_ENV).map((m) => m.name);
  for (const name of ["herb-omni-dual", "herb-omni-dual-latest", "herb-dual", "ericlewis/herb-omni-dual"]) {
    assert.ok(entries.includes(name), `expected ${name} in static models`);
  }
  assert.ok(!entries.some((n) => n.includes("herb-380m")));

  const seen = [];
  const origFetch = globalThis.fetch;
  globalThis.fetch = async (url, init) => {
    let bodyJson = null;
    if (init?.body instanceof Uint8Array || init?.body instanceof ArrayBuffer) {
      bodyJson = JSON.parse(new TextDecoder().decode(init.body));
    }
    seen.push({ url: String(url), method: init?.method || "GET", bodyJson });
    return new Response(JSON.stringify({ ok: true, models: [{ name: "herb-150m" }, { name: "herb-omni-dual" }] }), {
      status: 200,
      headers: { "Content-Type": "application/json" },
    });
  };

  try {
    installMockCaches();
    const rModels = await worker.fetch(new Request("https://herb.ericlewis.ai/v1/models"), DUAL_ENV, CTX);
    assert.equal(rModels.status, 200);
    const modelNames = (await rModels.json()).models.map((m) => m.name);
    assert.ok(modelNames.includes("herb-omni-dual"));
    assert.ok(!modelNames.some((n) => n.includes("herb-380m")));

    const rDual = await worker.fetch(
      new Request("https://herb.ericlewis.ai/v1/systemone", {
        method: "POST",
        headers: { "Content-Type": "application/json", "Cache-Control": "no-store" },
        body: JSON.stringify({ model: "herb-dual", state: "hello", questions: { q: { type: "noul" } } }),
      }),
      DUAL_ENV,
      CTX,
    );
    assert.equal(rDual.status, 200);
    assert.equal(rDual.headers.get("X-Herb-Routed-Target"), "herb-omni-dual");
    assert.equal(seen.at(-1).url, `${DUAL_URL}/v1/systemone`);
    assert.equal(seen.at(-1).bodyJson.model, "herb-omni-dual");

    const r380 = await worker.fetch(
      new Request("https://herb.ericlewis.ai/v1/systemone", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ model: "herb-380m", state: "hello", questions: { q: { type: "noul" } } }),
      }),
      DUAL_ENV,
      CTX,
    );
    assert.equal(r380.status, 410);
  } finally {
    globalThis.fetch = origFetch;
  }
});
