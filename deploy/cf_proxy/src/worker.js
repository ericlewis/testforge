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
  "X-TypeSafe-API-Key",
  "X-Scale-Up-Timeout",
].join(", ");
const CORS_EXPOSE_HEADERS =
  "X-Herb-Cache, X-Herb-Upstream, X-Herb-Routed-Target, X-Herb-Route-Reason, X-Herb-Deprecated, X-Herb-Model-Resolved, X-Herb-Upstream-Ms, X-Herb-Cache-Key, X-Herb-Truncated, X-Herb-Max-Seq-Len, X-Herb-Dropped-State-Tokens, Server-Timing";
const FORWARDED_HEADER_NAMES = [
  "content-type",
  "content-encoding",
  "accept",
  "typesafe-danger-zone-images",
  "typesafe-danger-zone-audio",
  "typesafe-danger-zone-long-context",
  "x-herb-model",
  "x-typesafe-api-key",
  "x-scale-up-timeout",
];

const OMNI_NEXT_MODEL_NAMES = new Set([
  "herb-omni-next",
  "herb-omni-v4",
  "herb-omni-v4-latest",
  "ericlewis/herb-omni-next",
  "ericlewis/herb-omni-v4",
]);
const DUAL_MODEL_NAMES = new Set([
  "herb-omni-dual",
  "herb-omni-dual-latest",
  "herb-dual",
  "ericlewis/herb-omni-dual",
]);
const HYBRID_MODEL_NAMES = new Set(["herb-hybrid", "herb-auto"]);
const HYBRID_FAST_MODEL_NAMES = new Set(["herb-hybrid-fast"]);
const OMNI_MODEL_NAMES = new Set([
  "herb-omni",
  "herb-omni-340m",
  "ericlewis/herb-omni",
  "herb-omni-latest",
]);
const OMNI_V3_MODEL_NAMES = new Set([
  "herb-omni-v3",
  "herb-omni-v3-latest",
  "ericlewis/herb-omni-v3",
]);
const VL_MODEL_NAMES = new Set(["herb-240m-vl", "ericlewis/herb-240m-vl", "herb-vl-latest"]);
const HERB_380M_MODEL_NAMES = new Set(["herb-380m", "herb-380m-latest", "ericlewis/herb-380m"]);
const DROPIN_ALIAS_NAMES = new Set(["jev-latest", "jev"]);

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

/**
 * Returns true if a parsed JSON decision payload carries multimodal inputs (assets/images/audio)
 * or a `box` localization question that requires a multimodal upstream (`herb-omni`).
 * @param {unknown} payload
 * @returns {boolean}
 */
export function hasMultimodalPayload(payload) {
  if (!payload || typeof payload !== "object" || Array.isArray(payload)) {
    return false;
  }
  const obj = /** @type {Record<string, unknown>} */ (payload);

  const assets = obj.assets;
  if (assets && typeof assets === "object") {
    if (Array.isArray(assets) ? assets.length > 0 : Object.keys(assets).length > 0) {
      return true;
    }
  }

  for (const field of ["images", "image", "audio", "audios"]) {
    const v = obj[field];
    if (Array.isArray(v) && v.length > 0) return true;
    if (typeof v === "string" && v.trim().length > 0) return true;
    if (v && typeof v === "object" && !Array.isArray(v) && Object.keys(v).length > 0) return true;
  }

  if (obj.type === "box" || obj.kind === "box") {
    return true;
  }

  const questions = obj.questions;
  if (questions && typeof questions === "object") {
    const items = Array.isArray(questions) ? questions : Object.values(questions);
    for (const q of items) {
      if (q && typeof q === "object" && (q.type === "box" || q.kind === "box")) {
        return true;
      }
    }
  }

  if (Array.isArray(obj.requests)) {
    for (const req of obj.requests) {
      if (hasMultimodalPayload(req)) return true;
    }
  }
  return false;
}

/**
 * Detects TypeSafe multimodal danger-zone headers so compressed (`Content-Encoding: zstd`)
 * or oversized JSON requests from `typesafe-sdk` still auto-route to `herb-omni`.
 * @param {Headers} headers
 * @returns {boolean}
 */
export function hasMultimodalHeaders(headers) {
  const img = (headers.get("typesafe-danger-zone-images") || "").trim().toLowerCase();
  const aud = (headers.get("typesafe-danger-zone-audio") || "").trim().toLowerCase();
  return img === "true" || aud === "true";
}

/**
 * Computes the upstream model name if a drop-in alias (`jev-latest`), hybrid auto-router alias
 * (`herb-hybrid` / `herb-auto` / `herb-hybrid-fast`), omni-next alias, or auto-routed multimodal
 * request requires model-name normalization for strict validation.
 * Returns `null` when the existing `model` string can be forwarded unchanged.
 * @param {unknown} rawModel
 * @param {{ target: string }} selected
 * @returns {string | null}
 */
export function rewrittenUpstreamModel(rawModel, selected) {
  if (typeof rawModel !== "string") return null;
  const norm = rawModel.trim().toLowerCase();
  if (!norm) return null;
  if (selected.target === "herb-omni-dual") {
    return norm === "herb-omni-dual" ? null : "herb-omni-dual";
  }
  if (selected.target === "herb-omni-next") {
    return norm === "herb-omni-next" ? null : "herb-omni-next";
  }
  if (selected.target === "herb-omni-v3") {
    return norm === "herb-omni-v3" ? null : "herb-omni-v3";
  }
  if (selected.target === "herb-omni") {
    return OMNI_MODEL_NAMES.has(norm) ? null : "herb-omni";
  }
  if (selected.target === "herb-380m") {
    return norm === "herb-380m" ? null : "herb-380m";
  }
  if (
    selected.target === "herb-150m" &&
    (DROPIN_ALIAS_NAMES.has(norm) ||
      HYBRID_MODEL_NAMES.has(norm) ||
      HYBRID_FAST_MODEL_NAMES.has(norm) ||
      OMNI_NEXT_MODEL_NAMES.has(norm) ||
      HERB_380M_MODEL_NAMES.has(norm))
  ) {
    return "herb-150m";
  }
  return null;
}

function getHerb380mDelistMode(env) {
  const raw =
    typeof env?.HERB_380M_DELIST_MODE === "string" ? env.HERB_380M_DELIST_MODE.trim().toLowerCase() : "";
  return raw === "410" ? "410" : "alias_150m";
}

function isHerb380mModel(modelName) {
  const norm = typeof modelName === "string" ? modelName.trim().toLowerCase() : "";
  return HERB_380M_MODEL_NAMES.has(norm);
}

function isHerb380mSoftAlias(modelName, env) {
  return (
    isHerb380mModel(modelName) &&
    getHerb380mDelistMode(env) !== "410" &&
    !cleanBaseUrl(env?.HERB_380M_ENDPOINT_URL)
  );
}

function buildHerb380mDeprecation(requestedModel, selected) {
  if (!isHerb380mModel(requestedModel) || selected.target === "herb-380m") {
    return null;
  }
  return {
    deprecatedModel: "herb-380m",
    resolvedModel: selected.target,
  };
}

function cleanBaseUrl(raw) {
  return typeof raw === "string" ? raw.trim().replace(/\/+$/, "") : "";
}

function isHybridModelAlias(modelName) {
  const norm = typeof modelName === "string" ? modelName.trim().toLowerCase() : "";
  return HYBRID_MODEL_NAMES.has(norm) || HYBRID_FAST_MODEL_NAMES.has(norm);
}

function selectModelHint(parsedObj, headerModel) {
  const bodyModel =
    parsedObj && typeof parsedObj === "object" && !Array.isArray(parsedObj) && typeof parsedObj.model === "string"
      ? parsedObj.model.trim()
      : "";
  const isDefaultAlias = /^(?:herb-latest|jev-latest|jev)$/i.test(bodyModel);
  const hdr = typeof headerModel === "string" ? headerModel.trim() : "";
  return isDefaultAlias && hdr ? hdr : bodyModel || hdr || null;
}

function isUnbufferableStreamedRequest(reqContentEncoding, rawLength) {
  const hasEncoding = Boolean(reqContentEncoding && reqContentEncoding !== "identity");
  const tooLarge = Number.isFinite(rawLength) && rawLength > MAX_ROUTING_BODY_BYTES;
  return hasEncoding || tooLarge;
}

function requiresStreamedAliasFailClosed(headerModel, selected) {
  return isHybridModelAlias(headerModel) || Boolean(rewrittenUpstreamModel(headerModel, selected));
}

const CANONICAL_PRIMARY_MODEL_NAMES = new Set([
  "herb-150m",
  "ericlewis/herb-150m",
  "herb-150m-latest",
  "herb-latest",
]);
const CANONICAL_ENDPOINT_RULES = [
  { names: CANONICAL_PRIMARY_MODEL_NAMES, target: "herb-150m", envKey: "UPSTREAM_URL" },
  { names: new Set(["herb-380m"]), target: "herb-380m", envKey: "HERB_380M_ENDPOINT_URL" },
  { names: OMNI_MODEL_NAMES, target: "herb-omni", envKey: "OMNI_UPSTREAM_URL" },
  { names: new Set(["herb-omni-v3"]), target: "herb-omni-v3", envKey: "HERB_OMNI_V3_ENDPOINT_URL" },
  { names: new Set(["herb-omni-next"]), target: "herb-omni-next", envKey: "HERB_OMNI_NEXT_ENDPOINT_URL" },
  { names: new Set(["herb-omni-dual"]), target: "herb-omni-dual", envKey: "HERB_OMNI_NEXT_ENDPOINT_URL" },
  { names: VL_MODEL_NAMES, target: "herb-240m-vl", envKey: "VL_UPSTREAM_URL" },
];
const KNOWN_NON_CANONICAL_ALIASES = new Set([
  ...HYBRID_MODEL_NAMES,
  ...HYBRID_FAST_MODEL_NAMES,
  ...DROPIN_ALIAS_NAMES,
  ...HERB_380M_MODEL_NAMES,
  ...OMNI_V3_MODEL_NAMES,
  ...OMNI_NEXT_MODEL_NAMES,
  ...DUAL_MODEL_NAMES,
]);

function hasExplicitCanonicalHeaderModel(headerModel, env, multimodal) {
  const trimmed = typeof headerModel === "string" ? headerModel.trim() : "";
  if (!trimmed) {
    return { ok: false, unknown: false, selected: null };
  }
  const norm = trimmed.toLowerCase();
  const rule = CANONICAL_ENDPOINT_RULES.find((entry) => entry.names.has(norm));
  if (!rule) {
    if (KNOWN_NON_CANONICAL_ALIASES.has(norm)) {
      return { ok: false, unknown: false, selected: resolveRoute(trimmed, env, { multimodal }) };
    }
    return { ok: false, unknown: true, selected: null };
  }
  if (!cleanBaseUrl(env[rule.envKey])) {
    return { ok: false, unknown: false, selected: resolveRoute(trimmed, env, { multimodal }) };
  }
  const selected = resolveRoute(trimmed, env, { multimodal });
  if (
    selected.target !== rule.target ||
    !selected.base ||
    requiresStreamedAliasFailClosed(trimmed, selected)
  ) {
    return { ok: false, unknown: false, selected };
  }
  return { ok: true, unknown: false, selected };
}

function proxyErrorResponse(status, detail, extraHeaders = null) {
  const headers = new Headers({
    "Content-Type": "application/json",
    "X-Herb-Cache": "BYPASS",
  });
  if (extraHeaders) {
    for (const [key, value] of Object.entries(extraHeaders)) {
      headers.set(key, value);
    }
  }
  applyCorsHeaders(headers);
  return new Response(JSON.stringify({ detail }), {
    status,
    headers,
  });
}

function herb380mDelistedResponse(requestedModel) {
  const label = typeof requestedModel === "string" && requestedModel.trim() ? requestedModel.trim() : "herb-380m";
  return proxyErrorResponse(
    410,
    `Model "${label}" has been delisted and is no longer served. Use "herb-150m" for low-latency text or "herb-hybrid" for automatic text/multimodal routing.`,
    { "X-Herb-Deprecated": "herb-380m" }
  );
}

function unsupportedStreamedAliasResponse(detail) {
  return proxyErrorResponse(415, detail);
}

function failClosedOversizedOrStreamedAlias({ headerModel, env, multimodal }) {
  const headerCanon = hasExplicitCanonicalHeaderModel(headerModel, env, multimodal);
  if (
    headerModel &&
    headerCanon.selected &&
    requiresStreamedAliasFailClosed(headerModel, headerCanon.selected)
  ) {
    return unsupportedStreamedAliasResponse(
      "Compressed or oversized streamed requests cannot use proxy-only hybrid or unnormalized model aliases; send uncompressed JSON within the 20 MiB buffer limit or pass a canonical model ID."
    );
  }
  return proxyErrorResponse(
    413,
    "Oversized request body exceeds 20 MiB buffer limit without an explicit canonical X-Herb-Model header; pass a canonical X-Herb-Model header to stream larger uploads."
  );
}

function makeSplicedBodyStream(bufferedChunks, reader) {
  let chunkIndex = 0;
  return new ReadableStream({
    async pull(controller) {
      if (chunkIndex < bufferedChunks.length) {
        controller.enqueue(bufferedChunks[chunkIndex++]);
        return;
      }
      try {
        while (true) {
          const { done, value } = await reader.read();
          if (done) {
            try {
              reader.releaseLock();
            } catch {
              // Ignore lock release errors on stream completion.
            }
            controller.close();
            return;
          }
          if (value && value.byteLength > 0) {
            controller.enqueue(value);
            return;
          }
        }
      } catch (err) {
        try {
          reader.releaseLock();
        } catch {
          // Ignore lock release errors on stream failure.
        }
        controller.error(err);
      }
    },
    async cancel(reason) {
      try {
        await reader.cancel(reason);
      } finally {
        try {
          reader.releaseLock();
        } catch {
          // Ignore lock release errors on cancel.
        }
      }
    },
  });
}

async function readRequestBytesUpToLimit(
  request,
  { maxBytes = MAX_ROUTING_BODY_BYTES, spliceOnExceed = false } = {}
) {
  if (!request.body) {
    return { ok: true, exceeded: false, readError: false, bytes: new Uint8Array(0), stream: null };
  }
  let reader;
  try {
    reader = request.body.getReader();
  } catch (err) {
    return {
      ok: false,
      exceeded: false,
      readError: true,
      error: err instanceof Error ? err.message : String(err),
      bytes: null,
      stream: null,
    };
  }
  const chunks = [];
  let total = 0;
  let released = false;
  try {
    while (true) {
      const { done, value } = await reader.read();
      if (done) {
        break;
      }
      if (!value || value.byteLength === 0) {
        continue;
      }
      total += value.byteLength;
      if (total > maxBytes) {
        if (spliceOnExceed) {
          chunks.push(value);
          released = true;
          return {
            ok: true,
            exceeded: true,
            readError: false,
            bytes: null,
            stream: makeSplicedBodyStream(chunks, reader),
          };
        }
        try {
          await reader.cancel("Request body exceeds 20 MiB proxy inspection limit");
        } catch {
          // Ignore cancellation errors if already closed.
        }
        return { ok: true, exceeded: true, readError: false, bytes: null, stream: null };
      }
      chunks.push(value);
    }
  } catch (err) {
    try {
      await reader.cancel("Request stream read failed");
    } catch {
      // Ignore cancel errors on already-errored stream.
    }
    return {
      ok: false,
      exceeded: false,
      readError: true,
      error: err instanceof Error ? err.message : String(err),
      bytes: null,
      stream: null,
    };
  } finally {
    if (!released) {
      try {
        reader.releaseLock();
      } catch {
        // Lock may already be released after cancel.
      }
    }
  }
  const bytes = new Uint8Array(total);
  let offset = 0;
  for (const chunk of chunks) {
    bytes.set(chunk, offset);
    offset += chunk.byteLength;
  }
  return { ok: true, exceeded: false, readError: false, bytes, stream: null };
}

function resolveHybridMultimodalTarget(env) {
  const omniNextBase = cleanBaseUrl(env.HERB_OMNI_NEXT_ENDPOINT_URL);
  if (omniNextBase) {
    return { base: omniNextBase, target: "herb-omni-next", reason: "multimodal_payload" };
  }
  const omniV3Base = cleanBaseUrl(env.HERB_OMNI_V3_ENDPOINT_URL);
  if (omniV3Base) {
    return { base: omniV3Base, target: "herb-omni-v3", reason: "multimodal_payload" };
  }
  const omniBase = cleanBaseUrl(env.OMNI_UPSTREAM_URL);
  if (omniBase) {
    return { base: omniBase, target: "herb-omni", reason: "multimodal_payload" };
  }
  return { base: cleanBaseUrl(env.UPSTREAM_URL), target: "herb-150m", reason: "multimodal_payload" };
}

/**
 * Selects the upstream HF Dedicated Endpoint base URL, target label, and route reason.
 * @param {string | null | undefined} modelName
 * @param {Record<string, string | undefined>} env
 * @param {{ multimodal?: boolean }} [opts]
 * @returns {{ base: string, target: string, reason: "multimodal_payload" | "pure_text_payload" | "explicit_model" }}
 */
export function resolveRoute(modelName, env, opts = {}) {
  const norm = typeof modelName === "string" ? modelName.trim().toLowerCase() : "";
  const omniNextBase = cleanBaseUrl(env.HERB_OMNI_NEXT_ENDPOINT_URL);
  const omniV3Base = cleanBaseUrl(env.HERB_OMNI_V3_ENDPOINT_URL);
  const omniBase = cleanBaseUrl(env.OMNI_UPSTREAM_URL);
  const vlBase = cleanBaseUrl(env.VL_UPSTREAM_URL);
  const herb380mBase = cleanBaseUrl(env.HERB_380M_ENDPOINT_URL);
  const primaryBase = cleanBaseUrl(env.UPSTREAM_URL);

  if (DUAL_MODEL_NAMES.has(norm)) {
    const dualBase = omniNextBase || primaryBase;
    return { base: dualBase, target: "herb-omni-dual", reason: "explicit_model" };
  }
  if (OMNI_NEXT_MODEL_NAMES.has(norm)) {
    if (omniNextBase) {
      return { base: omniNextBase, target: "herb-omni-next", reason: "explicit_model" };
    }
    if (opts.multimodal) {
      return resolveHybridMultimodalTarget(env);
    }
    return { base: primaryBase, target: "herb-150m", reason: "explicit_model" };
  }
  if (HYBRID_MODEL_NAMES.has(norm)) {
    if (opts.multimodal) {
      return resolveHybridMultimodalTarget(env);
    }
    return { base: primaryBase, target: "herb-150m", reason: "pure_text_payload" };
  }
  if (HYBRID_FAST_MODEL_NAMES.has(norm)) {
    if (opts.multimodal) {
      return resolveHybridMultimodalTarget(env);
    }
    return { base: primaryBase, target: "herb-150m", reason: "pure_text_payload" };
  }

  if (OMNI_V3_MODEL_NAMES.has(norm) && omniV3Base) {
    return { base: omniV3Base, target: "herb-omni-v3", reason: "explicit_model" };
  }
  if (OMNI_MODEL_NAMES.has(norm) && omniBase) {
    return { base: omniBase, target: "herb-omni", reason: "explicit_model" };
  }
  if (VL_MODEL_NAMES.has(norm) && vlBase) {
    return { base: vlBase, target: "herb-240m-vl", reason: "explicit_model" };
  }
  if (opts.multimodal && omniBase) {
    return { base: omniBase, target: "herb-omni", reason: "multimodal_payload" };
  }
  if (HERB_380M_MODEL_NAMES.has(norm) && herb380mBase && getHerb380mDelistMode(env) !== "410") {
    return { base: herb380mBase, target: "herb-380m", reason: "explicit_model" };
  }
  return { base: primaryBase, target: "herb-150m", reason: "explicit_model" };
}

/**
 * Selects the upstream HF Dedicated Endpoint base URL and label for a model name.
 * Routes explicit `herb-omni-next` / `herb-omni-v4` / `herb-omni-v3` aliases to their bound endpoints,
 * handles opt-in `herb-hybrid` / `herb-auto` / `herb-hybrid-fast` hybrid auto-routing,
 * and preserves backward-compatible routing for all existing aliases.
 * @param {string | null | undefined} modelName
 * @param {Record<string, string | undefined>} env
 * @param {{ multimodal?: boolean }} [opts]
 * @returns {{ base: string, target: string }}
 */
export function resolveUpstream(modelName, env, opts = {}) {
  const { base, target } = resolveRoute(modelName, env, opts);
  return { base, target };
}

export function buildStaticModelEntries(env) {
  const entries = [];
  const omniNextBase = cleanBaseUrl(env.HERB_OMNI_NEXT_ENDPOINT_URL);
  const omniV3Base = cleanBaseUrl(env.HERB_OMNI_V3_ENDPOINT_URL);
  const omniBase = cleanBaseUrl(env.OMNI_UPSTREAM_URL);
  const primaryBase = cleanBaseUrl(env.UPSTREAM_URL);
  const hasMultimodal = Boolean(omniNextBase || omniV3Base || omniBase);

  if (omniNextBase) {
    entries.push(
      {
        name: "herb-omni-next",
        description: "herb-omni-next unified decision model (text, vision, audio, box, span; noul, choice, score, box, span).",
        release_date: "2026-12-04",
      },
      {
        name: "herb-omni-v4",
        description: "Alias for herb-omni-next.",
        release_date: "2026-12-04",
      },
      {
        name: "herb-omni-v4-latest",
        description: "Alias for herb-omni-next.",
        release_date: "2026-12-04",
      },
      {
        name: "ericlewis/herb-omni-next",
        description: "Alias for herb-omni-next.",
        release_date: "2026-12-04",
      },
      {
        name: "ericlewis/herb-omni-v4",
        description: "Alias for herb-omni-next.",
        release_date: "2026-12-04",
      },
      {
        name: "herb-omni-dual",
        description: "Single-piece unified dual-tower decision model (text, span, router, guardrail, vision, audio, box).",
        release_date: "2026-12-08",
      },
      {
        name: "herb-omni-dual-latest",
        description: "Alias for herb-omni-dual.",
        release_date: "2026-12-08",
      },
      {
        name: "herb-dual",
        description: "Alias for herb-omni-dual.",
        release_date: "2026-12-08",
      },
      {
        name: "ericlewis/herb-omni-dual",
        description: "Alias for herb-omni-dual.",
        release_date: "2026-12-08",
      }
    );
  }
  if (hasMultimodal && primaryBase) {
    entries.push(
      {
        name: "herb-hybrid",
        description: "Hybrid auto-router: pure-text to herb-150m, multimodal to herb-omni-next (fallback herb-omni-v3 / herb-omni).",
        release_date: "2026-12-04",
      },
      {
        name: "herb-auto",
        description: "Alias for herb-hybrid.",
        release_date: "2026-12-04",
      }
    );
  }
  if (hasMultimodal && primaryBase) {
    entries.push({
      name: "herb-hybrid-fast",
      description: "Fast hybrid auto-router: pure-text to herb-150m, multimodal to herb-omni-next (fallback herb-omni-v3 / herb-omni).",
      release_date: "2026-12-04",
    });
  }
  if (omniV3Base) {
    entries.push(
      {
        name: "herb-omni-v3",
        description: "herb-omni-v3 multimodal decision model (text, vision, audio, cross-ref box; noul, choice, score, box).",
        release_date: "2026-12-02",
      },
      {
        name: "herb-omni-v3-latest",
        description: "Alias for herb-omni-v3.",
        release_date: "2026-12-02",
      },
      {
        name: "ericlewis/herb-omni-v3",
        description: "Alias for herb-omni-v3.",
        release_date: "2026-12-02",
      }
    );
  }
  if (omniBase) {
    entries.push(
      {
        name: "herb-omni-340m",
        description: "herb-omni-340m multimodal decision model (text, vision, audio; noul, choice, score, box).",
        release_date: "2026-12-01",
      },
      {
        name: "herb-omni",
        description: "Alias for herb-omni-340m.",
        release_date: "2026-12-01",
      },
      {
        name: "herb-omni-latest",
        description: "Alias for herb-omni-340m.",
        release_date: "2026-12-01",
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
  const list = Array.isArray(baseModels)
    ? baseModels
        .filter((m) => !isHerb380mModel(m?.name))
        .map((m) => ({ ...m }))
    : [];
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
 * Sets routing metadata headers alongside CORS headers on proxy responses.
 * @param {Headers} headers
 * @param {string} upstreamTarget
 * @param {string} routeReason
 */
function applyRoutingAndCorsHeaders(
  headers,
  upstreamTarget,
  routeReason = "explicit_model",
  deprecation = null
) {
  headers.set("X-Herb-Upstream", upstreamTarget);
  headers.set("X-Herb-Routed-Target", upstreamTarget);
  headers.set("X-Herb-Route-Reason", routeReason);
  if (deprecation) {
    headers.set("X-Herb-Deprecated", deprecation.deprecatedModel);
    headers.set("X-Herb-Model-Resolved", deprecation.resolvedModel);
  }
  applyCorsHeaders(headers);
}

/**
 * Builds filtered headers forwarded to the upstream inference endpoint.
 * @param {Headers} reqHeaders
 * @param {Record<string, string | undefined>} env
 * @param {BodyInit | undefined} [body]
 * @param {string | null} [overrideModelHeader]
 * @returns {Headers}
 */
function buildUpstreamHeaders(reqHeaders, env, body, overrideModelHeader = null) {
  const out = new Headers();
  for (const name of FORWARDED_HEADER_NAMES) {
    const val = reqHeaders.get(name);
    if (val !== null) {
      out.set(name, val);
    }
  }
  if (overrideModelHeader) {
    out.set("x-herb-model", overrideModelHeader);
  }
  // Explicit Content-Length for buffered binary bodies avoids chunked HTTP/1.1 framing
  // and Linux's 40ms TCP_DELACK_MIN stall on HF ingress.
  if (typeof FormData !== "undefined" && body instanceof FormData) {
    out.delete("content-type");
    out.delete("content-length");
  } else if (body instanceof Uint8Array || body instanceof ArrayBuffer) {
    out.set("content-length", String(body.byteLength));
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
async function fetchUpstream(
  targetUrl,
  init,
  method,
  path,
  upstreamTarget,
  startMs,
  routeReason = "explicit_model",
  deprecation = null
) {
  const upStart = Date.now();
  try {
    const reqInit =
      init.body && typeof ReadableStream !== "undefined" && init.body instanceof ReadableStream
        ? { ...init, duplex: "half" }
        : init;
    const response = await fetch(targetUrl, reqInit);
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
        route_reason: routeReason,
        error: err instanceof Error ? err.message : String(err),
        total_ms: totalMs,
      })
    );
    const headers = new Headers({
      "Content-Type": "application/json",
    });
    applyRoutingAndCorsHeaders(headers, upstreamTarget, routeReason, deprecation);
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
  routeReason = "explicit_model",
  deprecation = null,
  overrideModelHeader = null,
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
      if (cacheKeyShort) {
        headers.set("X-Herb-Cache-Key", cacheKeyShort);
      }
      applyRoutingAndCorsHeaders(headers, upstreamTarget, routeReason, deprecation);
      const totalMs = Date.now() - startMs;
      logRequest({
        method: request.method,
        path: url.pathname,
        upstream: upstreamTarget,
        route_reason: routeReason,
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
      headers: buildUpstreamHeaders(request.headers, env, forwardBody, overrideModelHeader),
      ...(forwardBody !== undefined ? { body: forwardBody } : {}),
    },
    request.method,
    url.pathname,
    upstreamTarget,
    startMs,
    routeReason,
    deprecation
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
  headers.set("X-Herb-Upstream-Ms", String(up.upstreamMs));
  if (cacheKeyShort) {
    headers.set("X-Herb-Cache-Key", cacheKeyShort);
  }
  applyRoutingAndCorsHeaders(headers, upstreamTarget, routeReason, deprecation);

  logRequest({
    method: request.method,
    path: url.pathname,
    upstream: upstreamTarget,
    route_reason: routeReason,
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
  routeReason = "explicit_model",
  deprecation = null,
  overrideModelHeader = null,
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
      headers: buildUpstreamHeaders(request.headers, env, body, overrideModelHeader),
      ...(body !== undefined ? { body } : {}),
    },
    request.method,
    url.pathname,
    upstreamTarget,
    startMs,
    routeReason,
    deprecation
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
  applyRoutingAndCorsHeaders(headers, upstreamTarget, routeReason, deprecation);

  logRequest({
    method: request.method,
    path: url.pathname,
    upstream: upstreamTarget,
    route_reason: routeReason,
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

async function handleUnbufferableInference({
  request,
  env,
  url,
  headerModel,
  multimodal,
  tooLarge = false,
  body = request.body,
  startMs,
}) {
  const delistMode = getHerb380mDelistMode(env);
  const queryModel = url.searchParams.get("model");
  if (delistMode === "410" && (isHerb380mModel(headerModel) || isHerb380mModel(queryModel))) {
    return herb380mDelistedResponse(isHerb380mModel(headerModel) ? headerModel : queryModel);
  }
  const softAliasStream = isHerb380mSoftAlias(headerModel, env);
  const headerCanon = hasExplicitCanonicalHeaderModel(headerModel, env, multimodal);
  if (headerCanon.unknown) {
    return proxyErrorResponse(
      400,
      `Unknown X-Herb-Model header "${String(headerModel).trim()}"; pass a supported canonical model ID or alias.`
    );
  }
  const selected = resolveRoute(headerModel, env, { multimodal });
  const deprecation = buildHerb380mDeprecation(headerModel, selected);
  const overrideModelHeader = softAliasStream ? rewrittenUpstreamModel(headerModel, selected) : null;
  if (!softAliasStream && requiresStreamedAliasFailClosed(headerModel, selected)) {
    return unsupportedStreamedAliasResponse(
      "Compressed or oversized streamed requests cannot use proxy-only hybrid or unnormalized model aliases; send uncompressed JSON within the 20 MiB buffer limit or pass a canonical model ID."
    );
  }
  if (headerModel && headerModel.trim() && !headerCanon.ok && !softAliasStream) {
    return tooLarge
      ? proxyErrorResponse(
          413,
          "Oversized request body exceeds 20 MiB buffer limit for an unbound X-Herb-Model target."
        )
      : unsupportedStreamedAliasResponse(
          "Compressed or oversized streamed requests cannot target an unbound model endpoint without a bound canonical X-Herb-Model."
        );
  }
  if (tooLarge && !headerCanon.ok && !softAliasStream) {
    return proxyErrorResponse(
      413,
      "Oversized request body exceeds 20 MiB buffer limit without an explicit canonical X-Herb-Model header; pass a canonical X-Herb-Model header to stream larger uploads."
    );
  }
  return passthrough({
    request,
    env,
    url,
    upstreamBase: selected.base,
    upstreamTarget: selected.target,
    routeReason: selected.reason,
    deprecation,
    overrideModelHeader,
    body,
    cacheLabel: "PASS",
    forceNoStore: false,
    startMs,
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
      applyRoutingAndCorsHeaders(headers, "herb-150m", "explicit_model");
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

  const primary = resolveRoute(null, env);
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
        release_date: "2026-12-01",
      },
      {
        name: "ericlewis/herb-150m",
        description: "Alias for herb-150m.",
        release_date: "2026-12-01",
      },
      {
        name: "herb-latest",
        description: "Alias for herb-150m.",
        release_date: "2026-12-01",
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
    "X-Herb-Upstream-Ms": String(upstreamMs),
  });
  applyRoutingAndCorsHeaders(headers, primary.target, primary.reason);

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
    const cacheVersion = env.CACHE_VERSION || "v2";
    const delistMode = getHerb380mDelistMode(env);
    const { noStore, bypassRead } = parseCacheDirectives(request.headers);
    const headerModel = request.headers.get("x-herb-model");

    if (request.method === "GET" && url.pathname === "/health") {
      const healthModel = url.searchParams.get("model") || headerModel;
      if (isHerb380mModel(healthModel) && delistMode === "410") {
        return herb380mDelistedResponse(healthModel);
      }
      const selected = resolveRoute(healthModel, env);
      const deprecation = buildHerb380mDeprecation(healthModel, selected);
      return passthrough({
        request,
        env,
        url,
        upstreamBase: selected.base,
        upstreamTarget: selected.target,
        routeReason: selected.reason,
        deprecation,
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
    const headerMultimodal = hasMultimodalHeaders(request.headers);
    const isInferencePost =
      request.method === "POST" &&
      ((url.pathname === "/v1/systemone" &&
        (reqContentType.startsWith("application/json") ||
          reqContentType.startsWith("multipart/form-data"))) ||
        (DIRECT_POST_PATHS.has(url.pathname) && reqContentType.includes("application/json")));

    if (isInferencePost) {
      const queryModel = url.searchParams.get("model");
      if (delistMode === "410" && (isHerb380mModel(headerModel) || isHerb380mModel(queryModel))) {
        return herb380mDelistedResponse(isHerb380mModel(headerModel) ? headerModel : queryModel);
      }
      const initialHeaderCheck = hasExplicitCanonicalHeaderModel(
        headerModel,
        env,
        reqContentType.startsWith("multipart/form-data") ? true : headerMultimodal
      );
      if (initialHeaderCheck.unknown) {
        return proxyErrorResponse(
          400,
          `Unknown X-Herb-Model header "${String(headerModel).trim()}"; pass a supported canonical model ID or alias.`
        );
      }
    }

    if (
      request.method === "POST" &&
      url.pathname === "/v1/systemone" &&
      reqContentType.startsWith("application/json")
    ) {
      if (isUnbufferableStreamedRequest(reqContentEncoding, rawLength)) {
        return handleUnbufferableInference({
          request,
          env,
          url,
          headerModel,
          multimodal: headerMultimodal,
          tooLarge: Number.isFinite(rawLength) && rawLength > MAX_ROUTING_BODY_BYTES,
          startMs,
        });
      }

      const headerCanon = hasExplicitCanonicalHeaderModel(headerModel, env, headerMultimodal);
      const softAliasStream = isHerb380mSoftAlias(headerModel, env);
      const allowStreamSplice = (headerCanon.ok && delistMode !== "410") || softAliasStream;
      const bodyRead = await readRequestBytesUpToLimit(request, {
        maxBytes: MAX_ROUTING_BODY_BYTES,
        spliceOnExceed: allowStreamSplice,
      });
      if (!bodyRead.ok || bodyRead.readError) {
        return proxyErrorResponse(
          415,
          "Unable to read request body stream for routing inspection."
        );
      }
      if (bodyRead.exceeded) {
        if (allowStreamSplice && bodyRead.stream) {
          const selected = softAliasStream
            ? resolveRoute(headerModel, env, { multimodal: headerMultimodal })
            : headerCanon.selected;
          return passthrough({
            request,
            env,
            url,
            upstreamBase: selected.base,
            upstreamTarget: selected.target,
            routeReason: selected.reason,
            deprecation: buildHerb380mDeprecation(headerModel, selected),
            overrideModelHeader: softAliasStream ? rewrittenUpstreamModel(headerModel, selected) : null,
            body: bodyRead.stream,
            cacheLabel: "PASS",
            forceNoStore: false,
            startMs,
          });
        }
        return failClosedOversizedOrStreamedAlias({
          headerModel,
          env,
          multimodal: headerMultimodal,
        });
      }

      const bodyBytes = bodyRead.bytes;
      let parsed = null;
      let validJson = false;
      try {
        parsed = JSON.parse(new TextDecoder().decode(bodyBytes));
        validJson = Boolean(parsed && typeof parsed === "object" && !Array.isArray(parsed));
      } catch {
        parsed = null;
        validJson = false;
      }

      const isMultimodal = validJson
        ? headerMultimodal || hasMultimodalPayload(parsed)
        : headerMultimodal;

      if (!validJson) {
        const fallbackCanon = hasExplicitCanonicalHeaderModel(headerModel, env, isMultimodal);
        if (!fallbackCanon.ok || delistMode === "410") {
          return proxyErrorResponse(
            415,
            "Unreadable JSON payload requires an explicit canonical X-Herb-Model header."
          );
        }
        return passthrough({
          request,
          env,
          url,
          upstreamBase: fallbackCanon.selected.base,
          upstreamTarget: fallbackCanon.selected.target,
          routeReason: fallbackCanon.selected.reason,
          body: bodyBytes,
          cacheLabel: "SKIP",
          forceNoStore: false,
          startMs,
        });
      }

      const modelHint = selectModelHint(parsed, headerModel);
      if (isHerb380mModel(modelHint) && delistMode === "410") {
        return herb380mDelistedResponse(modelHint);
      }
      const selected = resolveRoute(modelHint, env, { multimodal: isMultimodal });
      const deprecation = buildHerb380mDeprecation(modelHint, selected);
      const overrideModelHeader = rewrittenUpstreamModel(headerModel, selected);

      const rewrittenModel = rewrittenUpstreamModel(parsed?.model, selected);
      const forwardBytes = rewrittenModel
        ? new TextEncoder().encode(JSON.stringify({ ...parsed, model: rewrittenModel }))
        : bodyBytes;

      if (bodyBytes.byteLength > MAX_CACHE_BODY_BYTES) {
        return passthrough({
          request,
          env,
          url,
          upstreamBase: selected.base,
          upstreamTarget: selected.target,
          routeReason: selected.reason,
          deprecation,
          overrideModelHeader,
          body: forwardBytes,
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
        routeReason: selected.reason,
        deprecation,
        overrideModelHeader,
        cacheReq,
        cacheKeyShort: hash.slice(0, 16),
        ttlSeconds,
        forwardBody: forwardBytes,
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
      if (isUnbufferableStreamedRequest(reqContentEncoding, rawLength)) {
        return handleUnbufferableInference({
          request,
          env,
          url,
          headerModel,
          multimodal: true,
          tooLarge: Number.isFinite(rawLength) && rawLength > MAX_ROUTING_BODY_BYTES,
          startMs,
        });
      }

      const headerCanon = hasExplicitCanonicalHeaderModel(headerModel, env, true);
      const softAliasStream = isHerb380mSoftAlias(headerModel, env);
      if (headerCanon.ok && delistMode !== "410") {
        return passthrough({
          request,
          env,
          url,
          upstreamBase: headerCanon.selected.base,
          upstreamTarget: headerCanon.selected.target,
          routeReason: headerCanon.selected.reason,
          body: request.body,
          cacheLabel: "PASS",
          forceNoStore: false,
          startMs,
        });
      }

      const bodyRead = await readRequestBytesUpToLimit(request, {
        maxBytes: MAX_ROUTING_BODY_BYTES,
        spliceOnExceed: softAliasStream,
      });
      if (!bodyRead.ok || bodyRead.readError) {
        return proxyErrorResponse(
          415,
          "Unable to read multipart request body stream for routing inspection."
        );
      }
      if (bodyRead.exceeded) {
        if (softAliasStream && bodyRead.stream) {
          const selected = resolveRoute(headerModel, env, { multimodal: true });
          return passthrough({
            request,
            env,
            url,
            upstreamBase: selected.base,
            upstreamTarget: selected.target,
            routeReason: selected.reason,
            deprecation: buildHerb380mDeprecation(headerModel, selected),
            overrideModelHeader: rewrittenUpstreamModel(headerModel, selected),
            body: bodyRead.stream,
            cacheLabel: "PASS",
            forceNoStore: false,
            startMs,
          });
        }
        return failClosedOversizedOrStreamedAlias({
          headerModel,
          env,
          multimodal: true,
        });
      }

      const buf = bodyRead.bytes;
      let parsedReq = null;
      let parsedForm = null;
      try {
        parsedForm = await new Response(buf, { headers: request.headers }).formData();
        const reqPart = parsedForm.get("request");
        if (typeof reqPart === "string") {
          parsedReq = JSON.parse(reqPart);
        } else if (reqPart && typeof reqPart.text === "function") {
          parsedReq = JSON.parse(await reqPart.text());
        }
      } catch {
        parsedReq = null;
        parsedForm = null;
      }

      if (!parsedForm || !parsedReq || typeof parsedReq !== "object" || Array.isArray(parsedReq)) {
        return proxyErrorResponse(
          415,
          "Unreadable multipart payload requires an explicit canonical X-Herb-Model header."
        );
      }

      const modelHint = selectModelHint(parsedReq, headerModel);
      if (isHerb380mModel(modelHint) && delistMode === "410") {
        return herb380mDelistedResponse(modelHint);
      }
      const selected = resolveRoute(modelHint, env, { multimodal: true });
      const deprecation = buildHerb380mDeprecation(modelHint, selected);
      const overrideModelHeader = rewrittenUpstreamModel(headerModel, selected);
      let forwardBody = buf;
      const rewrittenModel = rewrittenUpstreamModel(parsedReq?.model, selected);
      if (rewrittenModel && parsedForm && parsedReq) {
        const rebuilt = new FormData();
        rebuilt.append("request", JSON.stringify({ ...parsedReq, model: rewrittenModel }));
        for (const [k, v] of parsedForm.entries()) {
          if (k !== "request") {
            rebuilt.append(k, v);
          }
        }
        forwardBody = rebuilt;
      }
      return passthrough({
        request,
        env,
        url,
        upstreamBase: selected.base,
        upstreamTarget: selected.target,
        routeReason: selected.reason,
        deprecation,
        overrideModelHeader,
        body: forwardBody,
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
      if (isUnbufferableStreamedRequest(reqContentEncoding, rawLength)) {
        return handleUnbufferableInference({
          request,
          env,
          url,
          headerModel,
          multimodal: headerMultimodal,
          tooLarge: Number.isFinite(rawLength) && rawLength > MAX_ROUTING_BODY_BYTES,
          startMs,
        });
      }

      const headerCanon = hasExplicitCanonicalHeaderModel(headerModel, env, headerMultimodal);
      const softAliasStream = isHerb380mSoftAlias(headerModel, env);
      if (headerCanon.ok && delistMode !== "410") {
        return passthrough({
          request,
          env,
          url,
          upstreamBase: headerCanon.selected.base,
          upstreamTarget: headerCanon.selected.target,
          routeReason: headerCanon.selected.reason,
          body: request.body,
          cacheLabel: "PASS",
          forceNoStore: false,
          startMs,
        });
      }

      const bodyRead = await readRequestBytesUpToLimit(request, {
        maxBytes: MAX_ROUTING_BODY_BYTES,
        spliceOnExceed: softAliasStream,
      });
      if (!bodyRead.ok || bodyRead.readError) {
        return proxyErrorResponse(
          415,
          "Unable to read request body stream for routing inspection."
        );
      }
      if (bodyRead.exceeded) {
        if (softAliasStream && bodyRead.stream) {
          const selected = resolveRoute(headerModel, env, { multimodal: headerMultimodal });
          return passthrough({
            request,
            env,
            url,
            upstreamBase: selected.base,
            upstreamTarget: selected.target,
            routeReason: selected.reason,
            deprecation: buildHerb380mDeprecation(headerModel, selected),
            overrideModelHeader: rewrittenUpstreamModel(headerModel, selected),
            body: bodyRead.stream,
            cacheLabel: "PASS",
            forceNoStore: false,
            startMs,
          });
        }
        return failClosedOversizedOrStreamedAlias({
          headerModel,
          env,
          multimodal: headerMultimodal,
        });
      }

      const buf = bodyRead.bytes;
      let parsed = null;
      let validJson = false;
      try {
        parsed = JSON.parse(new TextDecoder().decode(buf));
        validJson = Boolean(parsed && typeof parsed === "object" && !Array.isArray(parsed));
      } catch {
        parsed = null;
        validJson = false;
      }

      if (!validJson) {
        return proxyErrorResponse(
          415,
          "Unreadable JSON payload requires an explicit canonical X-Herb-Model header."
        );
      }

      const modelHint = selectModelHint(parsed, headerModel);
      if (isHerb380mModel(modelHint) && delistMode === "410") {
        return herb380mDelistedResponse(modelHint);
      }
      const isMultimodal = headerMultimodal || hasMultimodalPayload(parsed);
      const selected = resolveRoute(modelHint, env, { multimodal: isMultimodal });
      const deprecation = buildHerb380mDeprecation(modelHint, selected);
      const overrideModelHeader = rewrittenUpstreamModel(headerModel, selected);
      const rewrittenModel = rewrittenUpstreamModel(parsed?.model, selected);
      const forwardBody =
        rewrittenModel && parsed && typeof parsed === "object" && !Array.isArray(parsed)
          ? new TextEncoder().encode(JSON.stringify({ ...parsed, model: rewrittenModel }))
          : buf;
      return passthrough({
        request,
        env,
        url,
        upstreamBase: selected.base,
        upstreamTarget: selected.target,
        routeReason: selected.reason,
        deprecation,
        overrideModelHeader,
        body: forwardBody,
        cacheLabel: "PASS",
        forceNoStore: false,
        startMs,
      });
    }

    // Non-inference routes (Next.js playground pages, static assets, and /api/* handlers)
    // always target the primary playground origin; /api/* forwards X-Herb-Model to serverJevTransport.
    const selected = resolveRoute(null, env);
    const forwardBody =
      request.method === "GET" || request.method === "HEAD" ? undefined : request.body;
    return passthrough({
      request,
      env,
      url,
      upstreamBase: selected.base,
      upstreamTarget: selected.target,
      routeReason: selected.reason,
      body: forwardBody,
      cacheLabel: "PASS",
      forceNoStore: false,
      startMs,
    });
  },
};
