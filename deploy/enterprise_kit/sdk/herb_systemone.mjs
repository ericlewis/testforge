/**
 * Zero-dependency ESM SDK for Herb System One (`/v1/systemone`).
 * Compatible with Node 18+/20+ and Cloudflare Workers using standard `fetch`
 * and `AbortSignal.timeout`.
 */

const RETRYABLE_STATUS_CODES = new Set([429, 502, 503, 504]);

function readEnv(key) {
  if (typeof process !== "undefined" && process.env && key in process.env) {
    return process.env[key];
  }
  return undefined;
}

export function redactSecret(text, apiKey = "") {
  let out = String(text ?? "");
  if (apiKey) {
    out = out.split(apiKey).join("[REDACTED]");
  }
  out = out.replace(/(Bearer\s+)[A-Za-z0-9._~+/=-]+/gi, "$1[REDACTED]");
  out = out.replace(/\b(?:sk|hf|lin_api|gh[pousr])_[A-Za-z0-9_-]{8,}\b/g, "[REDACTED]");
  return out;
}

function sanitizeValue(value, apiKey = "") {
  if (typeof value === "string") {
    return redactSecret(value, apiKey);
  }
  if (Array.isArray(value)) {
    return value.map((item) => sanitizeValue(item, apiKey));
  }
  if (value && typeof value === "object") {
    const clean = {};
    for (const [k, v] of Object.entries(value)) {
      clean[k] = sanitizeValue(v, apiKey);
    }
    return clean;
  }
  return value;
}

export class SystemOneError extends Error {
  constructor(status, detail, body = "", apiKey = "") {
    const safeDetail = sanitizeValue(detail, apiKey);
    const safeBody = redactSecret(body, apiKey);
    const rendered = typeof safeDetail === "string" ? safeDetail : JSON.stringify(safeDetail);
    super(`SystemOne HTTP ${status}: ${rendered}`);
    this.name = "SystemOneError";
    this.status = status;
    this.detail = safeDetail;
    this.body = safeBody;
  }
}

export function parseServerTiming(headerValue) {
  if (!headerValue) {
    return {};
  }
  const out = {};
  const re = /([a-zA-Z0-9_]+)\s*;\s*dur=([0-9]+(?:\.[0-9]+)?)/g;
  for (const match of String(headerValue).matchAll(re)) {
    out[match[1]] = Number(match[2]);
  }
  return out;
}

export function sliceSpanText(targetText, span) {
  const source = String(targetText ?? "");
  if (
    span &&
    typeof span.utf16_start === "number" &&
    typeof span.utf16_end === "number"
  ) {
    return source.slice(span.utf16_start, span.utf16_end);
  }
  return Array.from(source).slice(span.start, span.end).join("");
}

function parseOptionalBool(raw) {
  if (raw === null || raw === undefined) return null;
  const trimmed = String(raw).trim().toLowerCase();
  if (trimmed === "true") return true;
  if (trimmed === "false") return false;
  return null;
}

function parseOptionalInt(raw) {
  if (raw === null || raw === undefined) return null;
  const trimmed = String(raw).trim();
  if (!/^\d+$/.test(trimmed)) return null;
  return Number.parseInt(trimmed, 10);
}

function parseOptionalFloat(raw) {
  if (raw === null || raw === undefined) return null;
  const trimmed = String(raw).trim();
  if (!trimmed) return null;
  const val = Number(trimmed);
  return Number.isFinite(val) ? val : null;
}

function sleep(ms) {
  if (ms <= 0) return Promise.resolve();
  return new Promise((resolve) => setTimeout(resolve, ms));
}

function buildAbortSignal(timeoutMs, callerSignal) {
  const timeoutSignal = timeoutMs > 0 && typeof AbortSignal.timeout === "function"
    ? AbortSignal.timeout(timeoutMs)
    : undefined;

  if (!callerSignal) {
    return { signal: timeoutSignal, cleanup: () => {} };
  }
  if (!timeoutSignal) {
    return { signal: callerSignal, cleanup: () => {} };
  }
  if (typeof AbortSignal.any === "function") {
    return { signal: AbortSignal.any([callerSignal, timeoutSignal]), cleanup: () => {} };
  }

  const controller = new AbortController();
  const onAbort = () => controller.abort(callerSignal.reason ?? new Error("Request aborted"));
  if (callerSignal.aborted) {
    onAbort();
    return { signal: controller.signal, cleanup: () => {} };
  }
  callerSignal.addEventListener("abort", onAbort, { once: true });
  const timer = setTimeout(
    () => controller.abort(new DOMException("Request timed out", "TimeoutError")),
    timeoutMs,
  );
  return {
    signal: controller.signal,
    cleanup: () => {
      clearTimeout(timer);
      callerSignal.removeEventListener("abort", onAbort);
    },
  };
}

export function noulQuestion(instructions, options = {}) {
  const q = { type: "noul", instructions };
  if (options.adapter !== undefined) q.adapter = options.adapter;
  if (options.criteria !== undefined) q.criteria = options.criteria;
  return q;
}

export function choiceQuestion(instructions, criteria, options = {}) {
  const q = { type: "choice", instructions, criteria };
  if (options.adapter !== undefined) q.adapter = options.adapter;
  return q;
}

export function scoreQuestion(instructions, criteria, options = {}) {
  const q = { type: "score", instructions, criteria };
  if (options.adapter !== undefined) q.adapter = options.adapter;
  return q;
}

export function boxQuestion(instructions, options = {}) {
  const q = { type: "box", instructions };
  if (options.labels !== undefined) q.labels = options.labels;
  if (options.targets !== undefined) q.targets = options.targets;
  if (options.threshold !== undefined) q.threshold = options.threshold;
  if (options.maxBoxes !== undefined) q.max_boxes = options.maxBoxes;
  return q;
}

export function spanQuestion(instructions, options = {}) {
  const q = { type: "span", instructions };
  if (options.mode !== undefined) q.mode = options.mode;
  if (options.target !== undefined) q.target = options.target;
  if (options.labels !== undefined) q.labels = options.labels;
  if (options.threshold !== undefined) q.threshold = options.threshold;
  if (options.maxSpans !== undefined) q.max_spans = options.maxSpans;
  if (options.allowOverlap !== undefined) q.allow_overlap = options.allowOverlap;
  if (options.adapter !== undefined) q.adapter = options.adapter;
  return q;
}

export const QuestionBuilders = Object.freeze({
  noul: noulQuestion,
  choice: choiceQuestion,
  score: scoreQuestion,
  box: boxQuestion,
  span: spanQuestion,
});

function wrapResponse(body, status, headers) {
  const serverTimingMs = parseServerTiming(headers.get("server-timing"));
  const answers = body.answers ?? {};

  function getTypedAnswer(key, expectedType) {
    const ans = answers[key];
    if (!ans) {
      throw new Error(`Missing answer for question ${JSON.stringify(key)}`);
    }
    if (ans.type !== expectedType) {
      throw new Error(
        `Answer ${JSON.stringify(key)} has type ${JSON.stringify(ans.type)}, expected ${JSON.stringify(expectedType)}`,
      );
    }
    return ans;
  }

  return {
    model: String(body.model),
    answers,
    usage: body.usage,
    status,
    serverTimingMs,
    inferMs: serverTimingMs.infer ?? null,
    totalMs: serverTimingMs.total ?? null,
    truncated: parseOptionalBool(headers.get("x-herb-truncated")),
    maxSeqLen: parseOptionalInt(headers.get("x-herb-max-seq-len")),
    droppedStateTokens: parseOptionalInt(headers.get("x-herb-dropped-state-tokens")),
    headerModel: headers.get("x-herb-model") ?? null,
    upstream: headers.get("x-herb-upstream") ?? null,
    upstreamMs: parseOptionalFloat(headers.get("x-herb-upstream-ms")),
    cache: headers.get("x-herb-cache") ?? null,
    cacheKey: headers.get("x-herb-cache-key") ?? null,
    noul(key) {
      return Number(getTypedAnswer(key, "noul").noul);
    },
    choice(key) {
      return String(getTypedAnswer(key, "choice").choice);
    },
    score(key) {
      return Number(getTypedAnswer(key, "score").score);
    },
    box(key) {
      return getTypedAnswer(key, "box");
    },
    spans(key) {
      return [...(getTypedAnswer(key, "span").spans ?? [])];
    },
  };
}

export class SystemOneClient {
  constructor(options = {}) {
    const resolvedUrl = options.baseUrl ?? readEnv("HERB_BASE_URL") ?? "http://127.0.0.1:8000";
    this.baseUrl = String(resolvedUrl).replace(/\/+$/, "");
    this.apiKey = options.apiKey ?? readEnv("HERB_API_KEY") ?? "";
    this.defaultModel = options.defaultModel ?? "herb-150m";
    this.timeoutMs = options.timeoutMs ?? 15_000;
    this.maxRetries = options.maxRetries ?? 2;
    this.noStore = options.noStore ?? true;
    this.fetchImpl = options.fetchImpl ?? globalThis.fetch;
    this.retryBaseDelayMs = options.retryBaseDelayMs ?? 50;
    this.jitterFn = options.jitterFn ?? Math.random;
  }

  _buildHeaders(extraHeaders = {}, noStoreOverride) {
    const useNoStore = noStoreOverride !== undefined ? noStoreOverride : this.noStore;
    const headers = {
      Accept: "application/json",
      "Content-Type": "application/json",
    };
    if (this.apiKey) {
      headers.Authorization = `Bearer ${this.apiKey}`;
    }
    if (useNoStore) {
      headers["Cache-Control"] = "no-store";
    }
    Object.assign(headers, extraHeaders);
    return headers;
  }

  async _requestJson(method, path, payload, options = {}) {
    const url = `${this.baseUrl}${path}`;
    const headers = this._buildHeaders(options.extraHeaders, options.noStore);
    const body = payload !== undefined ? JSON.stringify(payload) : undefined;
    const maxAttempts = 1 + Math.max(0, Number(this.maxRetries ?? 0));

    for (let attempt = 0; attempt < maxAttempts; attempt += 1) {
      const { signal, cleanup } = buildAbortSignal(this.timeoutMs, options.signal);
      let res;
      try {
        res = await this.fetchImpl(url, { method, headers, body, signal });
      } catch (err) {
        cleanup();
        const isLast = attempt + 1 >= maxAttempts;
        const callerAborted = Boolean(options.signal && options.signal.aborted);
        if (callerAborted || isLast) {
          const safeMsg = redactSecret(err?.message ?? String(err), this.apiKey);
          throw new Error(`SystemOne network error: ${safeMsg}`);
        }
        const delay = this.retryBaseDelayMs * (2 ** attempt) * (0.5 + 0.5 * this.jitterFn());
        await sleep(delay);
        continue;
      }
      cleanup();

      const rawText = await res.text();
      if (res.ok) {
        return {
          status: res.status,
          headers: res.headers,
          body: JSON.parse(rawText),
        };
      }

      if (RETRYABLE_STATUS_CODES.has(res.status) && attempt + 1 < maxAttempts) {
        const delay = this.retryBaseDelayMs * (2 ** attempt) * (0.5 + 0.5 * this.jitterFn());
        await sleep(delay);
        continue;
      }

      let detail = rawText;
      try {
        const parsed = JSON.parse(rawText);
        detail = parsed?.detail ?? parsed;
      } catch {
        // retain text response body
      }
      throw new SystemOneError(res.status, detail, rawText, this.apiKey);
    }
  }

  async health(options = {}) {
    const { body } = await this._requestJson("GET", "/health", undefined, options);
    return body;
  }

  async models(options = {}) {
    const { body } = await this._requestJson("GET", "/v1/models", undefined, options);
    return body;
  }

  async decide(payload, options = {}) {
    if (!payload || typeof payload !== "object") {
      throw new TypeError("decide(payload) requires a request object.");
    }
    if (Array.isArray(payload.assets)) {
      throw new TypeError("`assets` must be a keyed object map (`{assetKey: asset}`), never an array.");
    }

    const requestBody = {
      model: payload.model ?? this.defaultModel,
      state: payload.state,
      questions: payload.questions,
      ...(payload.adapter !== undefined ? { adapter: payload.adapter } : {}),
      ...(payload.assets !== undefined ? { assets: payload.assets } : {}),
      ...(payload.high_res !== undefined ? { high_res: payload.high_res } : {}),
      ...(payload.max_patches !== undefined ? { max_patches: payload.max_patches } : {}),
      ...(payload.sampling_rate !== undefined ? { sampling_rate: payload.sampling_rate } : {}),
      ...(payload.include_evidence_span !== undefined ? { include_evidence_span: Boolean(payload.include_evidence_span) } : {}),
    };

    const extraHeaders = { ...(options.extraHeaders ?? {}) };
    if (options.longContext) {
      extraHeaders["TypeSafe-Danger-Zone-Long-Context"] = "true";
    }
    if (payload.assets && typeof payload.assets === "object") {
      const assetList = Object.values(payload.assets);
      if (assetList.some((a) => a && a.type === "image")) {
        extraHeaders["TypeSafe-Danger-Zone-Images"] = "true";
      }
      if (assetList.some((a) => a && a.type === "audio")) {
        extraHeaders["TypeSafe-Danger-Zone-Audio"] = "true";
      }
    }

    const { status, headers, body } = await this._requestJson("POST", "/v1/systemone", requestBody, {
      ...options,
      extraHeaders,
    });
    return wrapResponse(body, status, headers);
  }

  async evaluate(payload, options = {}) {
    return this.decide(payload, options);
  }
}
