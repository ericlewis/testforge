/**
 * TypeScript declarations for Herb System One zero-dependency ESM SDK (`herb_systemone.mjs`).
 * Matches `docs/openapi_systemone.yaml` strictly (zero generated tokens).
 */

export type AnswerType = "noul" | "choice" | "score" | "box" | "span";
export type SpanMode = "ner" | "pii" | "evidence" | "hallucination" | "custom";
export type KnownAdapter = "router" | "guardrail_tool" | (string & {});
export type CacheStatus = "HIT" | "MISS" | "BYPASS" | "PASS" | "SKIP" | (string & {});

export interface ImageAsset {
  type: "image";
  format?: "png" | "jpg" | "jpeg" | "webp" | "gif" | "bmp" | null;
  data_base64?: string | null;
  base64?: string | null;
  b64?: string | null;
  part?: string | null;
  url?: string | null;
  multipart_field?: string | null;
}

export interface AudioAsset {
  type: "audio";
  format?: "wav" | "flac" | "mp3" | "ogg" | "webm" | "pcm" | null;
  data_base64?: string | null;
  base64?: string | null;
  b64?: string | null;
  part?: string | null;
  array?: number[] | number[][] | null;
  sampling_rate?: number | null;
  url?: string | null;
  multipart_field?: string | null;
}

export type SystemOneAsset = ImageAsset | AudioAsset;

export interface NoulQuestion {
  type: "noul";
  instructions: string;
  adapter?: KnownAdapter | null;
  criteria?: { true: string; false: string } | Record<string, string> | null;
}

export interface ChoiceQuestion {
  type: "choice";
  instructions: string;
  criteria: Record<string, string>;
  adapter?: KnownAdapter | null;
}

export interface ScoreQuestion {
  type: "score";
  instructions: string;
  criteria: string[];
  adapter?: KnownAdapter | null;
}

export interface BoxQuestion {
  type: "box";
  instructions: string;
  labels?: Record<string, string> | null;
  targets?: string[] | null;
  threshold?: number | null;
  max_boxes?: number | null;
}

export interface SpanQuestion {
  type: "span";
  instructions: string;
  mode?: SpanMode | null;
  target?: string | null;
  labels?: Record<string, string> | null;
  threshold?: number | null;
  max_spans?: number | null;
  allow_overlap?: boolean | null;
  adapter?: KnownAdapter | null;
}

export type SystemOneQuestion =
  | NoulQuestion
  | ChoiceQuestion
  | ScoreQuestion
  | BoxQuestion
  | SpanQuestion;

export interface SystemOneRequest {
  model?: string;
  adapter?: KnownAdapter | null;
  state: unknown;
  assets?: Record<string, SystemOneAsset> | null;
  questions: Record<string, SystemOneQuestion>;
  high_res?: boolean | null;
  max_patches?: number | null;
  sampling_rate?: number | null;
}

export interface Usage {
  readonly input_tokens: number;
}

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
  legend: Record<string, unknown>;
  probabilities: number[];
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

export type SystemOneAnswer =
  | NoulAnswer
  | ChoiceAnswer
  | ScoreAnswer
  | BoxAnswer
  | SpanAnswer;

export interface SystemOneResponse {
  model: string;
  answers: Record<string, SystemOneAnswer>;
  usage: Usage;
}

export interface SystemOneClientResult extends SystemOneResponse {
  status: number;
  serverTimingMs: Record<string, number>;
  inferMs: number | null;
  totalMs: number | null;
  truncated: boolean | null;
  maxSeqLen: number | null;
  droppedStateTokens: number | null;
  headerModel: string | null;
  upstream: string | null;
  upstreamMs: number | null;
  cache: CacheStatus | null;
  cacheKey: string | null;
  noul(key: string): number;
  choice(key: string): string;
  score(key: string): number;
  box(key: string): BoxAnswer;
  spans(key: string): SpanItem[];
}

export interface ModelCapabilities {
  vision: boolean;
  audio: boolean;
  box: boolean;
  span: boolean;
  router: boolean;
  guardrail_tool: boolean;
}

export interface HealthResponse {
  status: "ok";
  device: string;
  backend: string;
  model: string;
  capabilities: ModelCapabilities;
  cuda_graph: boolean;
  native_fp8: boolean;
  prefix_kv: boolean;
  prefix_kv_supported: boolean;
}

export interface ModelMetadata {
  name: string;
  description: string;
  release_date: string;
}

export interface ModelsResponse {
  models: ModelMetadata[];
}

export interface SystemOneClientOptions {
  baseUrl?: string;
  apiKey?: string;
  defaultModel?: string;
  timeoutMs?: number;
  maxRetries?: number;
  noStore?: boolean;
  fetchImpl?: typeof fetch;
  retryBaseDelayMs?: number;
  jitterFn?: () => number;
}

export interface DecideOptions {
  longContext?: boolean;
  noStore?: boolean;
  signal?: AbortSignal;
  extraHeaders?: Record<string, string>;
}

export declare class SystemOneError extends Error {
  readonly status: number;
  readonly detail: unknown;
  readonly body: string;
  constructor(status: number, detail: unknown, body?: string, apiKey?: string);
}

export declare function redactSecret(text: string, apiKey?: string): string;
export declare function parseServerTiming(headerValue: string | null): Record<string, number>;
export declare function sliceSpanText(targetText: string, span: SpanItem): string;

export declare function noulQuestion(
  instructions: string,
  options?: { adapter?: KnownAdapter | null; criteria?: NoulQuestion["criteria"] },
): NoulQuestion;

export declare function choiceQuestion(
  instructions: string,
  criteria: Record<string, string>,
  options?: { adapter?: KnownAdapter | null },
): ChoiceQuestion;

export declare function scoreQuestion(
  instructions: string,
  criteria: string[],
  options?: { adapter?: KnownAdapter | null },
): ScoreQuestion;

export declare function boxQuestion(
  instructions: string,
  options?: {
    labels?: Record<string, string> | null;
    targets?: string[] | null;
    threshold?: number | null;
    maxBoxes?: number | null;
  },
): BoxQuestion;

export declare function spanQuestion(
  instructions: string,
  options?: {
    mode?: SpanMode | null;
    target?: string | null;
    labels?: Record<string, string> | null;
    threshold?: number | null;
    maxSpans?: number | null;
    allowOverlap?: boolean | null;
    adapter?: KnownAdapter | null;
  },
): SpanQuestion;

export declare const QuestionBuilders: {
  readonly noul: typeof noulQuestion;
  readonly choice: typeof choiceQuestion;
  readonly score: typeof scoreQuestion;
  readonly box: typeof boxQuestion;
  readonly span: typeof spanQuestion;
};

export declare class SystemOneClient {
  readonly baseUrl: string;
  readonly apiKey: string;
  readonly defaultModel: string;
  readonly timeoutMs: number;
  readonly maxRetries: number;
  readonly noStore: boolean;
  constructor(options?: SystemOneClientOptions);
  health(options?: Pick<DecideOptions, "noStore" | "signal" | "extraHeaders">): Promise<HealthResponse>;
  models(options?: Pick<DecideOptions, "noStore" | "signal" | "extraHeaders">): Promise<ModelsResponse>;
  decide(payload: SystemOneRequest, options?: DecideOptions): Promise<SystemOneClientResult>;
  evaluate(payload: SystemOneRequest, options?: DecideOptions): Promise<SystemOneClientResult>;
}
