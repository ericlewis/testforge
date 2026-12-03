/**
 * Zero-dependency typed TypeScript client for the Herb System One API (`/v1/systemone`).
 *
 * Matches `docs/openapi_systemone.yaml` and `deploy/herb_serve_rs/src/api.rs` bit-for-bit:
 * - All 5 primitives: `noul`, `choice`, `score`, `box`, `span`
 * - Top-level & per-question `adapter` (e.g. `adapter: "router"`)
 * - Object-map multimodal `assets` (`image` / `audio`, never arrays)
 * - `usage: { input_tokens: number }` (zero output tokens)
 * - `Server-Timing` + `X-Herb-*` telemetry parsing
 *
 * Works in Node 18+, Bun, Deno, Cloudflare Workers, and modern browsers using standard `fetch`.
 */

export const DEFAULT_BASE_URL = "https://herb.ericlewis.ai";

export type ContentValue = string | Record<string, unknown> | unknown[];
export type ImageFormat = "png" | "jpg" | "jpeg" | "webp" | "gif" | "bmp";
export type SpanMode = "ner" | "pii" | "evidence" | "hallucination" | "custom";

// ---------------------------------------------------------------------------
// Request Types
// ---------------------------------------------------------------------------

export interface ImageAsset {
  type: "image";
  format?: ImageFormat | null;
  data_base64?: string;
  base64?: string;
  b64?: string;
  part?: string;
}

export interface AudioAsset {
  type: "audio";
  format?: string | null;
  sampling_rate?: number;
  data_base64?: string;
  base64?: string;
  b64?: string;
  part?: string;
  array?: number[] | number[][];
}

export type Asset = ImageAsset | AudioAsset;
export type AssetsMap = Record<string, Asset>;

export interface NoulQuestion {
  type: "noul";
  instructions?: ContentValue | null;
  criteria?: { true?: ContentValue | null; false?: ContentValue | null } | null;
  adapter?: string | null;
}

export interface ChoiceQuestion {
  type: "choice";
  instructions?: ContentValue | null;
  criteria: Record<string, ContentValue | null>;
  adapter?: string | null;
}

export interface ScoreQuestion {
  type: "score";
  instructions?: ContentValue | null;
  criteria: ContentValue[];
  adapter?: string | null;
}

export interface BoxQuestion {
  type: "box";
  instructions?: ContentValue | null;
  adapter?: string | null;
}

export interface SpanQuestion {
  type: "span";
  mode?: SpanMode | null;
  target?: string | null;
  instructions: string;
  labels?: Record<string, string> | null;
  threshold?: number | null;
  max_spans?: number | null;
  allow_overlap?: boolean | null;
  adapter?: string | null;
}

export type Question =
  | NoulQuestion
  | ChoiceQuestion
  | ScoreQuestion
  | BoxQuestion
  | SpanQuestion;

export interface SystemOneRequest<
  Q extends Record<string, Question> = Record<string, Question>
> {
  model: string;
  state: ContentValue;
  questions: Q;
  adapter?: string | null;
  assets?: AssetsMap | null;
  high_res?: boolean | null;
  max_patches?: number | null;
}

// ---------------------------------------------------------------------------
// Response Types
// ---------------------------------------------------------------------------

export interface NoulAnswer {
  type: "noul";
  noul: number;
}

export interface ChoiceAnswer {
  type: "choice";
  choice: string;
  confidence: number;
  probabilities: Record<string, number>;
}

export interface ScoreAnswer {
  type: "score";
  score: number;
  confidence: number;
  legend: Record<string, ContentValue>;
  probabilities: Record<string, number>;
}

export interface BoxCoordinates {
  top: number;
  bottom: number;
  left: number;
  right: number;
}

export interface BoxAnswer {
  type: "box";
  box: BoxCoordinates;
  confidence: number;
}

export interface SpanItem {
  text: string;
  start: number;
  end: number;
  utf16_start?: number;
  utf16_end?: number;
  label: string;
  confidence: number;
  label_probabilities?: Record<string, number>;
}

export interface SpanAnswer {
  type: "span";
  mode: SpanMode;
  target: string;
  target_char_len: number;
  present_prob: number;
  spans: SpanItem[];
}

export type Answer =
  | NoulAnswer
  | ChoiceAnswer
  | ScoreAnswer
  | BoxAnswer
  | SpanAnswer;

export type AnswerFor<Q extends Question> = Q extends NoulQuestion
  ? NoulAnswer
  : Q extends ChoiceQuestion
    ? ChoiceAnswer
    : Q extends ScoreQuestion
      ? ScoreAnswer
      : Q extends BoxQuestion
        ? BoxAnswer
        : Q extends SpanQuestion
          ? SpanAnswer
          : Answer;

export interface Usage {
  input_tokens: number;
}

export interface SystemOneBody<
  Q extends Record<string, Question> = Record<string, Question>
> {
  model: string;
  answers: { [K in keyof Q]: AnswerFor<Q[K]> };
  usage: Usage;
}

export interface ModelCapabilities {
  vision: boolean;
  audio: boolean;
  box: boolean;
  span: boolean;
  router: boolean;
  guardrail_tool?: boolean;
}

export interface HealthResponse {
  status: "ok";
  device: string;
  backend: "rust-candle";
  model: string;
  capabilities: ModelCapabilities;
  cuda_graph?: boolean;
  native_fp8?: boolean;
  prefix_kv?: boolean;
  prefix_kv_supported?: boolean;
}

export interface ModelMetadata {
  name: string;
  description: string;
  release_date: string;
}

export interface SystemOneResult<
  Q extends Record<string, Question> = Record<string, Question>
> {
  model: string;
  answers: { [K in keyof Q]: AnswerFor<Q[K]> };
  usage: Usage;
  serverTimingMs: Record<string, number>;
  upstream: string | null;
  upstreamMs: number | null;
  cache: string | null;
  truncated: boolean | null;
  maxSeqLen: number | null;
  droppedStateTokens: number | null;
  status: number;
}

// ---------------------------------------------------------------------------
// Helpers & Error Class
// ---------------------------------------------------------------------------

export function parseServerTiming(headerValue: string | null): Record<string, number> {
  if (!headerValue) return {};
  const out: Record<string, number> = {};
  const re = /([a-zA-Z0-9_]+)\s*;\s*dur=([0-9]+(?:\.[0-9]+)?)/g;
  for (const match of headerValue.matchAll(re)) {
    out[match[1]] = Number(match[2]);
  }
  return out;
}

/**
 * Build an `AudioAsset` from normalized float PCM samples (`[-1.0, 1.0]`).
 */
export function audioAssetFromPcm(
  samples: number[] | number[][],
  samplingRate = 16000
): AudioAsset {
  if (samplingRate <= 0) {
    throw new RangeError("`samplingRate` must be a positive integer.");
  }
  return {
    type: "audio",
    sampling_rate: samplingRate,
    array: samples,
  };
}

/**
 * Build an `AudioAsset` from a local audio file (Node.js / Bun / Deno).
 */
export async function audioAssetFromFile(
  filePath: string,
  format?: string | null,
  samplingRate?: number
): Promise<AudioAsset> {
  const [{ readFile }, path] = await Promise.all([
    import("node:fs/promises"),
    import("node:path"),
  ]);
  const raw = await readFile(filePath);
  const inferred = format ?? (path.extname(filePath).replace(/^\./, "").toLowerCase() || undefined);
  const asset: AudioAsset = {
    type: "audio",
    data_base64: raw.toString("base64"),
  };
  if (inferred) {
    asset.format = inferred;
  }
  if (samplingRate !== undefined) {
    asset.sampling_rate = samplingRate;
  }
  return asset;
}

export interface MultipartFile {
  filename: string;
  data: Blob | Uint8Array | ArrayBuffer;
  mimeType?: string;
}

/**
 * Safely slice a span from a JavaScript string using `utf16_start`/`utf16_end` when present
 * (required when the target string contains non-BMP characters like emoji).
 */
export function sliceSpanText(targetText: string, span: SpanItem): string {
  if (span.utf16_start !== undefined && span.utf16_end !== undefined) {
    return targetText.slice(span.utf16_start, span.utf16_end);
  }
  return Array.from(targetText).slice(span.start, span.end).join("");
}

export class HerbAPIError extends Error {
  readonly status: number;
  readonly detail: unknown;
  readonly rawBody: string;

  constructor(status: number, detail: unknown, rawBody = "") {
    super(`Herb API HTTP ${status}: ${typeof detail === "string" ? detail : JSON.stringify(detail)}`);
    this.name = "HerbAPIError";
    this.status = status;
    this.detail = detail;
    this.rawBody = rawBody;
  }
}

// ---------------------------------------------------------------------------
// Zero-Dependency Client
// ---------------------------------------------------------------------------

export interface HerbClientOptions {
  baseUrl?: string;
  apiKey?: string;
  fetchImpl?: typeof fetch;
}

export interface EvaluateOptions {
  longContext?: boolean;
  noCache?: boolean;
  headers?: Record<string, string>;
  signal?: AbortSignal;
}

export class HerbClient {
  readonly baseUrl: string;
  readonly apiKey?: string;
  private readonly fetchImpl: typeof fetch;

  constructor(options: HerbClientOptions = {}) {
    this.baseUrl = (options.baseUrl ?? DEFAULT_BASE_URL).replace(/\/+$/, "");
    this.apiKey = options.apiKey;
    this.fetchImpl = options.fetchImpl ?? globalThis.fetch.bind(globalThis);
  }

  private buildHeaders(extra?: Record<string, string>): Record<string, string> {
    const headers: Record<string, string> = {
      Accept: "application/json",
    };
    if (this.apiKey) {
      headers.Authorization = `Bearer ${this.apiKey}`;
    }
    if (extra) {
      Object.assign(headers, extra);
    }
    return headers;
  }

  async health(signal?: AbortSignal): Promise<HealthResponse> {
    const res = await this.fetchImpl(`${this.baseUrl}/health`, {
      method: "GET",
      headers: this.buildHeaders(),
      signal,
    });
    const raw = await res.text();
    if (!res.ok) {
      throw new HerbAPIError(res.status, raw, raw);
    }
    return JSON.parse(raw) as HealthResponse;
  }

  async models(signal?: AbortSignal): Promise<ModelMetadata[]> {
    const res = await this.fetchImpl(`${this.baseUrl}/v1/models`, {
      method: "GET",
      headers: this.buildHeaders(),
      signal,
    });
    const raw = await res.text();
    if (!res.ok) {
      let detail: unknown = raw;
      try {
        detail = (JSON.parse(raw) as { detail?: unknown }).detail ?? raw;
      } catch {
        // keep raw text
      }
      throw new HerbAPIError(res.status, detail, raw);
    }
    const parsed = JSON.parse(raw) as { models?: ModelMetadata[] };
    return parsed.models ?? [];
  }

  private buildEvaluateHeaders<Q extends Record<string, Question>>(
    request: SystemOneRequest<Q>,
    options: EvaluateOptions,
    contentType?: string
  ): Record<string, string> {
    if (request.assets && Array.isArray(request.assets)) {
      throw new TypeError("`assets` must be an object map `{ key: Asset }`, never an array.");
    }

    const reqHeaders: Record<string, string> = {
      "X-Herb-Model": request.model,
    };
    if (contentType) {
      reqHeaders["Content-Type"] = contentType;
    }

    if (request.assets) {
      const vals = Object.values(request.assets);
      if (vals.some((a) => a.type === "image")) {
        reqHeaders["TypeSafe-Danger-Zone-Images"] = "true";
      }
      if (vals.some((a) => a.type === "audio")) {
        reqHeaders["TypeSafe-Danger-Zone-Audio"] = "true";
      }
    }
    if (options.longContext) {
      reqHeaders["TypeSafe-Danger-Zone-Long-Context"] = "true";
    }
    if (options.noCache) {
      reqHeaders["Cache-Control"] = "no-store";
    }
    if (options.headers) {
      Object.assign(reqHeaders, options.headers);
    }
    return reqHeaders;
  }

  private async parseSystemOneResponse<Q extends Record<string, Question>>(
    res: Response
  ): Promise<SystemOneResult<Q>> {
    const raw = await res.text();
    if (!res.ok) {
      let detail: unknown = raw;
      try {
        detail = (JSON.parse(raw) as { detail?: unknown }).detail ?? raw;
      } catch {
        // keep raw text
      }
      throw new HerbAPIError(res.status, detail, raw);
    }

    const body = JSON.parse(raw) as SystemOneBody<Q>;
    const upstreamMsRaw = res.headers.get("x-herb-upstream-ms");
    const upstreamMs =
      upstreamMsRaw !== null && upstreamMsRaw.trim() !== "" && !Number.isNaN(Number(upstreamMsRaw))
        ? Number(upstreamMsRaw)
        : null;
    const truncatedRaw = res.headers.get("x-herb-truncated");
    const truncated = truncatedRaw === "true" ? true : truncatedRaw === "false" ? false : null;
    const maxSeqLenRaw = res.headers.get("x-herb-max-seq-len");
    const maxSeqLen =
      maxSeqLenRaw !== null && maxSeqLenRaw.trim() !== "" && Number.isInteger(Number(maxSeqLenRaw))
        ? Number(maxSeqLenRaw)
        : null;
    const droppedRaw = res.headers.get("x-herb-dropped-state-tokens");
    const droppedStateTokens =
      droppedRaw !== null && droppedRaw.trim() !== "" && Number.isInteger(Number(droppedRaw))
        ? Number(droppedRaw)
        : null;

    return {
      model: body.model,
      answers: body.answers,
      usage: body.usage,
      serverTimingMs: parseServerTiming(res.headers.get("server-timing")),
      upstream: res.headers.get("x-herb-upstream"),
      upstreamMs,
      cache: res.headers.get("x-herb-cache"),
      truncated,
      maxSeqLen,
      droppedStateTokens,
      status: res.status,
    };
  }

  async evaluate<Q extends Record<string, Question>>(
    request: SystemOneRequest<Q>,
    options: EvaluateOptions = {}
  ): Promise<SystemOneResult<Q>> {
    const reqHeaders = this.buildEvaluateHeaders(request, options, "application/json");
    const res = await this.fetchImpl(`${this.baseUrl}/v1/systemone`, {
      method: "POST",
      headers: this.buildHeaders(reqHeaders),
      body: JSON.stringify(request),
      signal: options.signal,
    });
    return this.parseSystemOneResponse<Q>(res);
  }

  async evaluateMultipart<Q extends Record<string, Question>>(
    request: SystemOneRequest<Q>,
    files: Record<string, MultipartFile>,
    options: EvaluateOptions = {}
  ): Promise<SystemOneResult<Q>> {
    const reqHeaders = this.buildEvaluateHeaders(request, options);
    const form = new FormData();
    form.append(
      "request",
      new Blob([JSON.stringify(request)], { type: "application/json" }),
      "request.json"
    );
    for (const [partName, file] of Object.entries(files)) {
      const blob =
        file.data instanceof Blob
          ? file.data
          : new Blob([file.data], { type: file.mimeType ?? "application/octet-stream" });
      form.append(partName, blob, file.filename);
    }

    const res = await this.fetchImpl(`${this.baseUrl}/v1/systemone`, {
      method: "POST",
      headers: this.buildHeaders(reqHeaders),
      body: form,
      signal: options.signal,
    });
    return this.parseSystemOneResponse<Q>(res);
  }
}
