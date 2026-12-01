const MAX_CACHE_BODY_BYTES = 524288; // 512 KiB
const MAX_ROUTING_BODY_BYTES = 20 * 1024 * 1024; // 20 MiB
const DEFAULT_CACHE_TTL_SECONDS = 86400;
const MODELS_CACHE_TTL_SECONDS = 300;
const CORS_ALLOW_HEADERS = [
  "Content-Type",
  "Content-Encoding",
  "Authorization",
  "Cache-Control",
  "Pragma",
  "TypeSafe-Danger-Zone-Images",
  "TypeSafe-Danger-Zone-Audio",
  "TypeSafe-Danger-Zone-Long-Context",
  "X-Herb-Model",
  "X-Scale-Up-Timeout",
].join(", ");
const CORS_EXPOSE_HEADERS =
  "X-Herb-Cache, X-Herb-Upstream, X-Herb-Upstream-Ms, X-Herb-Cache-Key, Server-Timing";
const FORWARDED_HEADER_NAMES = [
  "content-type",
  "content-encoding",
  "accept",
  "typesafe-danger-zone-images",
  "typesafe-danger-zone-audio",
  "typesafe-danger-zone-long-context",
  "x-scale-up-timeout",
];

const OMNI_MODEL_NAMES = new Set([
  "herb-omni",
  "herb-omni-340m",
  "ericlewis/herb-omni",
  "herb-omni-latest",
]);
const VL_MODEL_NAMES = new Set(["herb-240m-vl", "ericlewis/herb-240m-vl", "herb-vl-latest"]);

const DIRECT_POST_PATHS = new Set([
  "/",
  "/v1/predict",
  "/v1/decide",
  "/v1/choose",
  "/v1/verify",
  "/v1/score",
  "/v1/ask_many",
  "/v1/decide_batch",
]);

function cleanBaseUrl(raw) {
  return typeof raw === "string" ? raw.trim().replace(/\/+$/, "") : "";
}

/**
 * Selects the upstream HF Dedicated Endpoint base URL and label for a model name.
 * @param {string | null | undefined} modelName
 * @param {Record<string, string | undefined>} env
 * @returns {{ base: string, target: string }}
 */
export function resolveUpstream(modelName, env) {
  const norm = typeof modelName === "string" ? modelName.trim().toLowerCase() : "";
  const omniBase = cleanBaseUrl(env.OMNI_UPSTREAM_URL);
  const vlBase = cleanBaseUrl(env.VL_UPSTREAM_URL);
  const primaryBase = cleanBaseUrl(env.UPSTREAM_URL);

  if (OMNI_MODEL_NAMES.has(norm) && omniBase) {
    return { base: omniBase, target: "herb-omni" };
  }
  if (VL_MODEL_NAMES.has(norm) && vlBase) {
    return { base: vlBase, target: "herb-240m-vl" };
  }
  return { base: primaryBase, target: "herb-150m" };
}

function buildStaticModelEntries(env) {
  const entries = [];
  if (cleanBaseUrl(env.OMNI_UPSTREAM_URL)) {
    entries.push(
      {
        name: "herb-omni-340m",
        description: "herb-omni-340m multimodal decision model (text, vision, audio; noul, choice, score, box).",
        release_date: "2026-11-30",
      },
      {
        name: "herb-omni",
        description: "Alias for herb-omni-340m.",
        release_date: "2026-11-30",
      },
      {
        name: "herb-omni-latest",
        description: "Alias for herb-omni-340m.",
        release_date: "2026-11-30",
      }
    );
  }
  if (cleanBaseUrl(env.VL_UPSTREAM_URL)) {
    entries.push(
      {
        name: "herb-240m-vl",
        description: "herb-240m-vl vision-language decision model (text, vision; noul, choice, score, box).",
        release_date: "2026-11-30",
      },
      {
        name: "ericlewis/herb-240m-vl",
        description: "Alias for herb-240m-vl.",
        release_date: "2026-11-30",
      },
      {
        name: "herb-vl-latest",
        description: "Alias for herb-240m-vl.",
        release_date: "2026-11-30",
      }
    );
  }
  return entries;
}

function mergeModelsList(baseModels, env) {
  const list = Array.isArray(baseModels) ? baseModels.map((m) => ({ ...m })) : [];
  const seen = new Set(list.map((m) => m && m.name).filter(Boolean));
  for (const entry of buildStaticModelEntries(env)) {
    if (!seen.has(entry.name)) {
      seen.add(entry.name);
      list.push(entry);
    }
  }
  return list;
}

/**
 * Recursively sorts object keys for deterministic JSON serialization while preserving arrays and primitives.
 * @param {unknown} value
 * @returns {unknown}
 */
export function canonicalize(value) {
  if (Array.isArray(value)) {
    return value.map(canonicalize);
  }
  if (value !== null && typeof value === "object") {
    const out = {};
    for (const key of Object.keys(value).sort()) {
      out[key] = canonicalize(value[key]);
    }
    return out;
  }
  return value;
}

/**
 * Computes lowercase SHA-256 hex digest of a UTF-8 string.
 * @param {string} text
 * @returns {Promise<string>}
 */
async function sha256Hex(text) {
  const bytes = new TextEncoder().encode(text);
  const digest = await crypto.subtle.digest("SHA-256", bytes);
  return Array.from(new Uint8Array(digest), (b) => b.toString(16).padStart(2, "0")).join("");
}

/**
 * Parses Cache-Control and Pragma request directives for cache bypass behavior.
 * @param {Headers} headers
 * @returns {{ noStore: boolean, bypassRead: boolean }}
 */
function parseCacheDirectives(headers) {
  const cacheControl = (headers.get("cache-control") || "").toLowerCase();
  const pragma = (headers.get("pragma") || "").toLowerCase();
  const noStore = cacheControl.includes("no-store");
  const bypassRead = noStore || cacheControl.includes("no-cache") || pragma.includes("no-cache");
  return { noStore, bypassRead };
}

/**
 * Applies permissive CORS headers and exposed diagnostic headers to a Headers instance.
 * @param {Headers} headers
 */
function applyCorsHeaders(headers) {
  headers.set("Access-Control-Allow-Origin", "*");
  headers.set("Access-Control-Expose-Headers", CORS_EXPOSE_HEADERS);
}

/**
 * Builds filtered headers forwarded to the upstream inference endpoint.
 * @param {Headers} reqHeaders
 * @param {Record<string, string | undefined>} env
 * @returns {Headers}
 */
function buildUpstreamHeaders(reqHeaders, env) {
  const out = new Headers();
  for (const name of FORWARDED_HEADER_NAMES) {
    const val = reqHeaders.get(name);
    if (val !== null) {
      out.set(name, val);
    }
  }
  const hfToken = typeof env.HF_TOKEN === "string" ? env.HF_TOKEN.trim() : "";
  if (hfToken) {
    out.set("authorization", `Bearer ${hfToken}`);
  } else {
    const clientAuth = reqHeaders.get("authorization");
    if (clientAuth !== null) {
      out.set("authorization", clientAuth);
    }
  }
  return out;
}

/**
 * Parses a positive integer TTL from env or returns fallback.
 * @param {string | undefined} raw
 * @param {number} fallback
 * @returns {number}
 */
function parseTtlSeconds(raw, fallback) {
  const n = Number.parseInt(raw || "", 10);
  return Number.isFinite(n) && n > 0 ? n : fallback;
}

/**
 * Emits structured JSON request log for Workers Logs & Traces.
 * @param {Record<string, unknown>} fields
 */
function logRequest(fields) {
  console.log(JSON.stringify({ event: "herb_proxy", ...fields }));
}

/**
 * Forwards a request to upstream and wraps network failures in a 502 JSON response.
 * @param {string} targetUrl
 * @param {RequestInit} init
 * @param {string} method
 * @param {string} path
 * @param {string} upstreamTarget
 * @param {number} startMs
 * @returns {Promise<{ ok: true, response: Response, upstreamMs: number } | { ok: false, response: Response }>}
 */
async function fetchUpstream(targetUrl, init, method, path, upstreamTarget, startMs) {
  const upStart = Date.now();
  try {
    const response = await fetch(targetUrl, init);
    const upstreamMs = Date.now() - upStart;
    return { ok: true, response, upstreamMs };
  } catch (err) {
    const totalMs = Date.now() - startMs;
    console.error(
      JSON.stringify({
        event: "herb_proxy_error",
        method,
        path,
        upstream: upstreamTarget,
        error: err instanceof Error ? err.message : String(err),
        total_ms: totalMs,
      })
    );
    const headers = new Headers({
      "Content-Type": "application/json",
      "X-Herb-Upstream": upstreamTarget,
    });
    applyCorsHeaders(headers);
    return {
      ok: false,
      response: new Response(
        JSON.stringify({ detail: "Upstream inference service unreachable." }),
        { status: 502, headers }
      ),
    };
  }
}

/**
 * Handles cache-backed GET or POST requests using Cloudflare's default Cache API.
 */
async function handleCachedRequest({
  request,
  env,
  ctx,
  url,
  upstreamBase,
  upstreamTarget,
  cacheReq,
  cacheKeyShort,
  ttlSeconds,
  forwardBody,
  bypassRead,
  noStore,
  startMs,
}) {
  const cache = typeof caches !== "undefined" && caches.default ? caches.default : null;

  if (cache && !bypassRead) {
    const cached = await cache.match(cacheReq);
    if (cached) {
      const headers = new Headers(cached.headers);
      headers.set("X-Herb-Cache", "HIT");
      headers.set("X-Herb-Upstream", upstreamTarget);
      if (cacheKeyShort) {
        headers.set("X-Herb-Cache-Key", cacheKeyShort);
      }
      applyCorsHeaders(headers);
      const totalMs = Date.now() - startMs;
      logRequest({
        method: request.method,
        path: url.pathname,
        upstream: upstreamTarget,
        cache: "HIT",
        status: cached.status,
        total_ms: totalMs,
        ...(cacheKeyShort ? { cache_key: cacheKeyShort } : {}),
      });
      return new Response(cached.body, { status: cached.status, headers });
    }
  }

  const targetUrl = `${upstreamBase}${url.pathname}${url.search}`;
  const up = await fetchUpstream(
    targetUrl,
    {
      method: request.method,
      headers: buildUpstreamHeaders(request.headers, env),
      ...(forwardBody !== undefined ? { body: forwardBody } : {}),
    },
    request.method,
    url.pathname,
    upstreamTarget,
    startMs
  );
  if (!up.ok) {
    return up.response;
  }

  const upstreamResp = up.response;
  const contentType = (upstreamResp.headers.get("content-type") || "").toLowerCase();
  const isCacheableResponse =
    cache !== null && upstreamResp.status === 200 && contentType.includes("application/json") && !noStore;

  if (isCacheableResponse) {
    const cacheHeaders = new Headers(upstreamResp.headers);
    cacheHeaders.delete("set-cookie");
    cacheHeaders.delete("pragma");
    cacheHeaders.delete("expires");
    cacheHeaders.delete("vary");
    cacheHeaders.set("Cache-Control", `public, max-age=${ttlSeconds}`);
    const toCache = new Response(upstreamResp.clone().body, {
      status: 200,
      headers: cacheHeaders,
    });
    ctx.waitUntil(cache.put(cacheReq, toCache));
  }

  const cacheStatus = bypassRead ? "BYPASS" : upstreamResp.status === 200 ? "MISS" : "SKIP";
  const headers = new Headers(upstreamResp.headers);
  headers.set("X-Herb-Cache", cacheStatus);
  headers.set("X-Herb-Upstream", upstreamTarget);
  headers.set("X-Herb-Upstream-Ms", String(up.upstreamMs));
  if (cacheKeyShort) {
    headers.set("X-Herb-Cache-Key", cacheKeyShort);
  }
  applyCorsHeaders(headers);

  logRequest({
    method: request.method,
    path: url.pathname,
    upstream: upstreamTarget,
    cache: cacheStatus,
    status: upstreamResp.status,
    upstream_ms: up.upstreamMs,
    total_ms: Date.now() - startMs,
    ...(cacheKeyShort ? { cache_key: cacheKeyShort } : {}),
  });

  return new Response(upstreamResp.body, {
    status: upstreamResp.status,
    headers,
  });
}

/**
 * Streams a request directly to upstream without touching the edge cache.
 */
async function passthrough({
  request,
  env,
  url,
  upstreamBase,
  upstreamTarget,
  body,
  cacheLabel,
  forceNoStore,
  startMs,
}) {
  const targetUrl = `${upstreamBase}${url.pathname}${url.search}`;
  const up = await fetchUpstream(
    targetUrl,
    {
      method: request.method,
      headers: buildUpstreamHeaders(request.headers, env),
      ...(body !== undefined ? { body } : {}),
    },
    request.method,
    url.pathname,
    upstreamTarget,
    startMs
  );
  if (!up.ok) {
    return up.response;
  }

  const upstreamResp = up.response;
  const headers = new Headers(upstreamResp.headers);
  headers.set("X-Herb-Cache", cacheLabel);
  headers.set("X-Herb-Upstream", upstreamTarget);
  headers.set("X-Herb-Upstream-Ms", String(up.upstreamMs));
  if (forceNoStore) {
    headers.set("Cache-Control", "no-store");
  }
  applyCorsHeaders(headers);

  logRequest({
    method: request.method,
    path: url.pathname,
    upstream: upstreamTarget,
    cache: cacheLabel,
    status: upstreamResp.status,
    upstream_ms: up.upstreamMs,
    total_ms: Date.now() - startMs,
  });

  return new Response(upstreamResp.body, {
    status: upstreamResp.status,
    headers,
  });
}

async function handleModelsRequest({ request, env, ctx, url, cacheVersion, bypassRead, noStore, startMs }) {
  const cache = typeof caches !== "undefined" && caches.default ? caches.default : null;
  const cacheReq = new Request(`https://${url.hostname}/__herb_cache/models/${cacheVersion}`, {
    method: "GET",
  });

  if (cache && !bypassRead) {
    const cached = await cache.match(cacheReq);
    if (cached) {
      const headers = new Headers(cached.headers);
      headers.set("X-Herb-Cache", "HIT");
      headers.set("X-Herb-Upstream", "herb-150m");
      applyCorsHeaders(headers);
      logRequest({
        method: request.method,
        path: url.pathname,
        upstream: "herb-150m",
        cache: "HIT",
        status: cached.status,
        total_ms: Date.now() - startMs,
      });
      return new Response(cached.body, { status: cached.status, headers });
    }
  }

  const primary = resolveUpstream(null, env);
  const targetUrl = `${primary.base}${url.pathname}${url.search}`;
  const up = await fetchUpstream(
    targetUrl,
    {
      method: "GET",
      headers: buildUpstreamHeaders(request.headers, env),
    },
    request.method,
    url.pathname,
    primary.target,
    startMs
  );

  let baseModels = null;
  let upstreamMs = 0;
  let fromPrimary = false;
  if (up.ok && up.response.status === 200) {
    upstreamMs = up.upstreamMs;
    try {
      const parsed = await up.response.json();
      if (parsed && Array.isArray(parsed.models)) {
        baseModels = parsed.models;
        fromPrimary = true;
      }
    } catch {
      fromPrimary = false;
    }
  } else if (up.ok) {
    upstreamMs = up.upstreamMs;
    await up.response.body?.cancel();
  }

  if (!fromPrimary) {
    baseModels = [
      {
        name: "herb-150m",
        description: "herb-150m typed decision model (noul, choice, score).",
        release_date: "2026-11-29",
      },
      {
        name: "ericlewis/herb-150m",
        description: "Alias for herb-150m.",
        release_date: "2026-11-29",
      },
      {
        name: "herb-latest",
        description: "Alias for herb-150m.",
        release_date: "2026-11-29",
      },
    ];
  }

  const aggregated = JSON.stringify({ models: mergeModelsList(baseModels, env) });
  const cacheHeaders = new Headers({
    "Content-Type": "application/json",
    "Cache-Control": `public, max-age=${MODELS_CACHE_TTL_SECONDS}`,
  });

  if (cache && fromPrimary && !noStore) {
    ctx.waitUntil(cache.put(cacheReq, new Response(aggregated, { status: 200, headers: cacheHeaders })));
  }

  const cacheStatus = !fromPrimary ? "SKIP" : bypassRead ? "BYPASS" : "MISS";
  const headers = new Headers({
    "Content-Type": "application/json",
    "X-Herb-Cache": cacheStatus,
    "X-Herb-Upstream": primary.target,
    "X-Herb-Upstream-Ms": String(upstreamMs),
  });
  applyCorsHeaders(headers);

  logRequest({
    method: request.method,
    path: url.pathname,
    upstream: primary.target,
    cache: cacheStatus,
    status: 200,
    upstream_ms: upstreamMs,
    total_ms: Date.now() - startMs,
  });

  return new Response(aggregated, { status: 200, headers });
}

export default {
  /**
   * Cloudflare Worker fetch entrypoint for herb-proxy.
   * @param {Request} request
   * @param {Record<string, string | undefined>} env
   * @param {ExecutionContext} ctx
   * @returns {Promise<Response>}
   */
  async fetch(request, env, ctx) {
    const startMs = Date.now();

    if (request.method === "OPTIONS") {
      return new Response(null, {
        status: 204,
        headers: {
          "Access-Control-Allow-Origin": "*",
          "Access-Control-Allow-Methods": "GET, POST, OPTIONS",
          "Access-Control-Allow-Headers": CORS_ALLOW_HEADERS,
          "Access-Control-Max-Age": "86400",
        },
      });
    }

    const primaryUpstream = cleanBaseUrl(env.UPSTREAM_URL);
    if (!primaryUpstream) {
      const headers = new Headers({ "Content-Type": "application/json" });
      applyCorsHeaders(headers);
      return new Response(JSON.stringify({ detail: "UPSTREAM_URL is not configured." }), {
        status: 500,
        headers,
      });
    }

    const url = new URL(request.url);
    const cacheVersion = env.CACHE_VERSION || "v1";
    const { noStore, bypassRead } = parseCacheDirectives(request.headers);
    const headerModel = request.headers.get("x-herb-model");

    if (request.method === "GET" && url.pathname === "/health") {
      const healthModel = url.searchParams.get("model") || headerModel;
      const selected = resolveUpstream(healthModel, env);
      return passthrough({
        request,
        env,
        url,
        upstreamBase: selected.base,
        upstreamTarget: selected.target,
        body: undefined,
        cacheLabel: "BYPASS",
        forceNoStore: true,
        startMs,
      });
    }

    if (request.method === "GET" && url.pathname === "/v1/models") {
      return handleModelsRequest({
        request,
        env,
        ctx,
        url,
        cacheVersion,
        bypassRead,
        noStore,
        startMs,
      });
    }

    const reqContentType = (request.headers.get("content-type") || "").toLowerCase();
    const reqContentEncoding = (request.headers.get("content-encoding") || "").trim().toLowerCase();
    const rawLength = Number.parseInt(request.headers.get("content-length") || "", 10);

    if (
      request.method === "POST" &&
      url.pathname === "/v1/systemone" &&
      reqContentType.startsWith("application/json")
    ) {
      if (
        reqContentEncoding ||
        (Number.isFinite(rawLength) && rawLength > MAX_ROUTING_BODY_BYTES)
      ) {
        const selected = resolveUpstream(headerModel, env);
        return passthrough({
          request,
          env,
          url,
          upstreamBase: selected.base,
          upstreamTarget: selected.target,
          body: request.body,
          cacheLabel: "PASS",
          forceNoStore: false,
          startMs,
        });
      }

      const bodyBytes = new Uint8Array(await request.arrayBuffer());
      let parsed = null;
      let validJson = false;
      try {
        parsed = JSON.parse(new TextDecoder().decode(bodyBytes));
        validJson = true;
      } catch {
        validJson = false;
      }

      const modelHint =
        parsed && typeof parsed === "object" && !Array.isArray(parsed) && typeof parsed.model === "string"
          ? parsed.model
          : headerModel;
      const selected = resolveUpstream(modelHint, env);

      if (!validJson) {
        return passthrough({
          request,
          env,
          url,
          upstreamBase: selected.base,
          upstreamTarget: selected.target,
          body: bodyBytes,
          cacheLabel: "SKIP",
          forceNoStore: false,
          startMs,
        });
      }

      if (bodyBytes.byteLength > MAX_CACHE_BODY_BYTES) {
        return passthrough({
          request,
          env,
          url,
          upstreamBase: selected.base,
          upstreamTarget: selected.target,
          body: bodyBytes,
          cacheLabel: "PASS",
          forceNoStore: false,
          startMs,
        });
      }

      const keyPayload = {
        v: cacheVersion,
        u: selected.target,
        p: url.pathname,
        q: url.search,
        lc: (request.headers.get("typesafe-danger-zone-long-context") || "").trim().toLowerCase(),
        img: (request.headers.get("typesafe-danger-zone-images") || "").trim().toLowerCase(),
        aud: (request.headers.get("typesafe-danger-zone-audio") || "").trim().toLowerCase(),
        body: canonicalize(parsed),
      };
      const hash = await sha256Hex(JSON.stringify(keyPayload));
      const cacheReq = new Request(`https://${url.hostname}/__herb_cache/systemone/${hash}`, {
        method: "GET",
      });
      const ttlSeconds = parseTtlSeconds(env.CACHE_TTL_SECONDS, DEFAULT_CACHE_TTL_SECONDS);

      return handleCachedRequest({
        request,
        env,
        ctx,
        url,
        upstreamBase: selected.base,
        upstreamTarget: selected.target,
        cacheReq,
        cacheKeyShort: hash.slice(0, 16),
        ttlSeconds,
        forwardBody: bodyBytes,
        bypassRead,
        noStore,
        startMs,
      });
    }

    if (
      request.method === "POST" &&
      url.pathname === "/v1/systemone" &&
      reqContentType.startsWith("multipart/form-data")
    ) {
      if (
        headerModel ||
        reqContentEncoding ||
        (Number.isFinite(rawLength) && rawLength > MAX_ROUTING_BODY_BYTES)
      ) {
        const selected = resolveUpstream(headerModel, env);
        return passthrough({
          request,
          env,
          url,
          upstreamBase: selected.base,
          upstreamTarget: selected.target,
          body: request.body,
          cacheLabel: "PASS",
          forceNoStore: false,
          startMs,
        });
      }

      const buf = await request.arrayBuffer();
      let modelHint = null;
      try {
        const form = await new Response(buf, { headers: request.headers }).formData();
        const reqPart = form.get("request");
        if (typeof reqPart === "string") {
          const parsedReq = JSON.parse(reqPart);
          if (parsedReq && typeof parsedReq.model === "string") {
            modelHint = parsedReq.model;
          }
        } else if (reqPart && typeof reqPart.text === "function") {
          const parsedReq = JSON.parse(await reqPart.text());
          if (parsedReq && typeof parsedReq.model === "string") {
            modelHint = parsedReq.model;
          }
        }
      } catch {
        modelHint = null;
      }

      const selected = resolveUpstream(modelHint, env);
      return passthrough({
        request,
        env,
        url,
        upstreamBase: selected.base,
        upstreamTarget: selected.target,
        body: buf,
        cacheLabel: "PASS",
        forceNoStore: false,
        startMs,
      });
    }

    if (
      request.method === "POST" &&
      DIRECT_POST_PATHS.has(url.pathname) &&
      reqContentType.includes("application/json")
    ) {
      if (
        headerModel ||
        reqContentEncoding ||
        (Number.isFinite(rawLength) && rawLength > MAX_ROUTING_BODY_BYTES)
      ) {
        const selected = resolveUpstream(headerModel, env);
        return passthrough({
          request,
          env,
          url,
          upstreamBase: selected.base,
          upstreamTarget: selected.target,
          body: request.body,
          cacheLabel: "PASS",
          forceNoStore: false,
          startMs,
        });
      }

      const buf = await request.arrayBuffer();
      let modelHint = null;
      try {
        const parsed = JSON.parse(new TextDecoder().decode(buf));
        if (parsed && typeof parsed === "object" && !Array.isArray(parsed) && typeof parsed.model === "string") {
          modelHint = parsed.model;
        }
      } catch {
        modelHint = null;
      }
      const selected = resolveUpstream(modelHint, env);
      return passthrough({
        request,
        env,
        url,
        upstreamBase: selected.base,
        upstreamTarget: selected.target,
        body: buf,
        cacheLabel: "PASS",
        forceNoStore: false,
        startMs,
      });
    }

    const selected = resolveUpstream(headerModel, env);
    const forwardBody =
      request.method === "GET" || request.method === "HEAD" ? undefined : request.body;
    return passthrough({
      request,
      env,
      url,
      upstreamBase: selected.base,
      upstreamTarget: selected.target,
      body: forwardBody,
      cacheLabel: "PASS",
      forceNoStore: false,
      startMs,
    });
  },
};
