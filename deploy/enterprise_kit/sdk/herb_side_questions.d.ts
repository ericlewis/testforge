/**
 * TypeScript declarations for Herb SideQuestions zero-dependency ESM SDK (`herb_side_questions.mjs`).
 */

import type { DecideOptions, SystemOneClient, SystemOneClientOptions, SystemOneClientResult } from "./herb_systemone.js";

export interface SideQuestionSpec {
  id: string;
  type?: "noul";
  instructions: string;
  criteria?: Record<string, string>;
  adapter?: string | null;
  includeEvidenceSpan?: boolean;
  include_evidence_span?: boolean;
  evidenceTarget?: string | null;
  evidence_target?: string | null;
}

export type SideQuestionInput = string | SideQuestionSpec;

export interface SideQuestionContribution {
  key: string;
  instructions: string;
  probability: number;
  weight: number;
  contribution: number;
  evidence_span?: Record<string, unknown>;
}

export interface SideQuestionResult {
  prediction: boolean;
  probability: number;
  rawMainProbability: number;
  intercept: number;
  threshold: number;
  mode: "logistic" | "linear";
  rawLinearScore: number;
  questionProbabilities: Record<string, number>;
  contributions: Record<string, SideQuestionContribution>;
  evidenceSpans: Record<string, Record<string, unknown>>;
  systemone: SystemOneClientResult;
}

export interface SideQuestionCombinerOptions {
  mode?: "logistic" | "linear";
  l2Reg?: number;
  threshold?: number;
  questionKeys?: string[];
  intercept?: number;
  weights?: Record<string, number>;
  fitted?: boolean;
}

export interface SideQuestionsRunnerOptions extends SystemOneClientOptions {
  mainKey?: string;
  model?: string;
  adapter?: string;
  includeEvidenceSpan?: boolean;
  evidenceTarget?: string;
  client?: SystemOneClient;
  combiner?: SideQuestionCombiner;
}

export declare function hasExplicitCriteria(criteria: Record<string, string> | null | undefined): boolean;

export declare function coerceSideQuestion(item: SideQuestionInput, defaultId: string): SideQuestionSpec;

export declare class SideQuestionCombiner {
  mode: "logistic" | "linear";
  l2Reg: number;
  threshold: number;
  questionKeys: string[];
  intercept: number;
  weights: Record<string, number>;
  fitted: boolean;
  fitSummary: Record<string, unknown>;
  constructor(options?: SideQuestionCombinerOptions);
  fit(
    probabilityRows: Array<Record<string, number>>,
    labels: Array<boolean | number>,
    options?: { questionKeys?: string[]; maxIter?: number; tol?: number },
  ): Record<string, unknown>;
  score(
    probabilities: Record<string, number>,
    options?: {
      mainKey?: string;
      instructionsByKey?: Record<string, string>;
      evidenceSpansByKey?: Record<string, Record<string, unknown>>;
    },
  ): {
    probability: number;
    prediction: boolean;
    rawLinearScore: number;
    contributions: Record<string, SideQuestionContribution>;
  };
}

export declare class HerbSideQuestionsRunner {
  readonly mainKey: string;
  readonly mainQuestion: SideQuestionSpec;
  readonly sideQuestions: SideQuestionSpec[];
  readonly questionKeys: string[];
  readonly questionsWithoutExplicitCriteria: string[];
  readonly client: SystemOneClient;
  combiner: SideQuestionCombiner;
  constructor(
    mainQuestion: SideQuestionInput,
    sideQuestions?: SideQuestionInput[],
    options?: SideQuestionsRunnerOptions,
  );
  buildQuestionsPayload(options?: {
    includeSideQuestions?: boolean;
    includeEvidenceSpan?: boolean;
    evidenceTarget?: string;
    adapter?: string;
  }): Record<string, Record<string, unknown>>;
  run(
    state: unknown,
    options?: DecideOptions & {
      model?: string;
      adapter?: string;
      assets?: Record<string, unknown>;
      includeEvidenceSpan?: boolean;
      evidenceTarget?: string;
    },
  ): Promise<SideQuestionResult>;
}

export declare class Noul {
  readonly runner: HerbSideQuestionsRunner;
  constructor(
    question: SideQuestionInput,
    sideQuestions?: SideQuestionInput[],
    options?: SideQuestionsRunnerOptions & { runner?: HerbSideQuestionsRunner },
  );
  forward(
    state: unknown,
    options?: Parameters<HerbSideQuestionsRunner["run"]>[1],
  ): Promise<SideQuestionResult>;
}

export { Noul as HerbDSPyNoul, Noul as SideQuestionsNoul };
