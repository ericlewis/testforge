const MAX_CACHE_BODY_BYTES = 524288; // 512 KiB
const DEFAULT_CACHE_TTL_SECONDS = 86400;
const MODELS_CACHE_TTL_SECONDS = 300;
const CORS_ALLOW_HEADERS = [
  "Content-Type",
  "Authorization",
  "Cache-Control",
  "Pragma",
  "TypeSafe-Danger-Zone-Images",
  "TypeSafe-Danger-Zone-Long-Context",
  "X-Scale-Up-Timeout",
].join(", ");
const CORS_EXPOSE_HEADERS = "X-Herb-Cache, X-Herb-Upstream-Ms, X-Herb-Cache-Key";
const FORWARDED_HEADER_NAMES = [
  "content-type",
  "accept",
  "typesafe-danger-zone-images",
  "typesafe-danger-zone-long-context",
  "x-scale-up-timeout",
];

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
 * @param {number} startMs
 * @returns {Promise<{ ok: true, response: Response, upstreamMs: number } | { ok: false, response: Response }>}
 */
async function fetchUpstream(targetUrl, init, method, path, startMs) {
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
        error: err instanceof Error ? err.message : String(err),
        total_ms: totalMs,
      })
    );
    const headers = new Headers({ "Content-Type": "application/json" });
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
  cacheReq,
  cacheKeyShort,
  ttlSeconds,
  forwardBody,
  bypassRead,
  noStore,
  startMs,
}) {
  const cache = caches.default;

  if (!bypassRead) {
    const cached = await cache.match(cacheReq);
    if (cached) {
      const headers = new Headers(cached.headers);
      headers.set("X-Herb-Cache", "HIT");
      if (cacheKeyShort) {
        headers.set("X-Herb-Cache-Key", cacheKeyShort);
      }
      applyCorsHeaders(headers);
      const totalMs = Date.now() - startMs;
      logRequest({
        method: request.method,
        path: url.pathname,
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
    startMs
  );
  if (!up.ok) {
    return up.response;
  }

  const upstreamResp = up.response;
  const contentType = (upstreamResp.headers.get("content-type") || "").toLowerCase();
  const isCacheableResponse =
    upstreamResp.status === 200 && contentType.includes("application/json") && !noStore;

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
  headers.set("X-Herb-Upstream-Ms", String(up.upstreamMs));
  if (cacheKeyShort) {
    headers.set("X-Herb-Cache-Key", cacheKeyShort);
  }
  applyCorsHeaders(headers);

  logRequest({
    method: request.method,
    path: url.pathname,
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
async function passthrough({ request, env, url, upstreamBase, body, cacheLabel, forceNoStore, startMs }) {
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
    startMs
  );
  if (!up.ok) {
    return up.response;
  }

  const upstreamResp = up.response;
  const headers = new Headers(upstreamResp.headers);
  headers.set("X-Herb-Cache", cacheLabel);
  headers.set("X-Herb-Upstream-Ms", String(up.upstreamMs));
  if (forceNoStore) {
    headers.set("Cache-Control", "no-store");
  }
  applyCorsHeaders(headers);

  logRequest({
    method: request.method,
    path: url.pathname,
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

    const upstreamBase = (env.UPSTREAM_URL || "").replace(/\/+$/, "");
    if (!upstreamBase) {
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

    if (request.method === "GET" && url.pathname === "/health") {
      return passthrough({
        request,
        env,
        url,
        upstreamBase,
        body: undefined,
        cacheLabel: "BYPASS",
        forceNoStore: true,
        startMs,
      });
    }

    if (request.method === "GET" && url.pathname === "/v1/models") {
      const cacheReq = new Request(`https://${url.hostname}/__herb_cache/models/${cacheVersion}`, {
        method: "GET",
      });
      return handleCachedRequest({
        request,
        env,
        ctx,
        url,
        upstreamBase,
        cacheReq,
        cacheKeyShort: null,
        ttlSeconds: MODELS_CACHE_TTL_SECONDS,
        forwardBody: undefined,
        bypassRead,
        noStore,
        startMs,
      });
    }

    const reqContentType = (request.headers.get("content-type") || "").toLowerCase();
    if (
      request.method === "POST" &&
      url.pathname === "/v1/systemone" &&
      reqContentType.startsWith("application/json")
    ) {
      const rawLength = Number.parseInt(request.headers.get("content-length") || "", 10);
      if (Number.isFinite(rawLength) && rawLength > MAX_CACHE_BODY_BYTES) {
        return passthrough({
          request,
          env,
          url,
          upstreamBase,
          body: request.body,
          cacheLabel: "PASS",
          forceNoStore: false,
          startMs,
        });
      }

      const bodyBytes = new Uint8Array(await request.arrayBuffer());
      if (bodyBytes.byteLength > MAX_CACHE_BODY_BYTES) {
        return passthrough({
          request,
          env,
          url,
          upstreamBase,
          body: bodyBytes,
          cacheLabel: "PASS",
          forceNoStore: false,
          startMs,
        });
      }

      let parsed;
      try {
        parsed = JSON.parse(new TextDecoder().decode(bodyBytes));
      } catch {
        return passthrough({
          request,
          env,
          url,
          upstreamBase,
          body: bodyBytes,
          cacheLabel: "SKIP",
          forceNoStore: false,
          startMs,
        });
      }

      const keyPayload = {
        v: cacheVersion,
        p: url.pathname,
        q: url.search,
        lc: (request.headers.get("typesafe-danger-zone-long-context") || "").trim().toLowerCase(),
        img: (request.headers.get("typesafe-danger-zone-images") || "").trim().toLowerCase(),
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
        upstreamBase,
        cacheReq,
        cacheKeyShort: hash.slice(0, 16),
        ttlSeconds,
        forwardBody: bodyBytes,
        bypassRead,
        noStore,
        startMs,
      });
    }

    const forwardBody =
      request.method === "GET" || request.method === "HEAD" ? undefined : request.body;
    return passthrough({
      request,
      env,
      url,
      upstreamBase,
      body: forwardBody,
      cacheLabel: "PASS",
      forceNoStore: false,
      startMs,
    });
  },
};
