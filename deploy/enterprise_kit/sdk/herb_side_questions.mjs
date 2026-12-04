/**
 * Zero-dependency ESM SDK for Herb SideQuestions (`/v1/systemone` single-pass batching,
 * regularized Glass-Box Combiner, optional `evidence_span` linkage, and `Noul` adapter).
 */

import { SystemOneClient } from "./herb_systemone.mjs";

function clampProb(prob) {
  const v = Number(prob);
  if (!Number.isFinite(v)) return 0.5;
  return Math.min(1, Math.max(0, v));
}

function sigmoid(z) {
  if (z >= 35) return 1 - 1e-15;
  if (z <= -35) return 1e-15;
  if (z >= 0) {
    const e = Math.exp(-z);
    return 1 / (1 + e);
  }
  const e = Math.exp(z);
  return e / (1 + e);
}

function solveLinearSystem(matrix, rhs) {
  const n = rhs.length;
  const aug = matrix.map((row, idx) => [...row, Number(rhs[idx])]);
  for (let col = 0; col < n; col += 1) {
    let pivotRow = col;
    for (let r = col + 1; r < n; r += 1) {
      if (Math.abs(aug[r][col]) > Math.abs(aug[pivotRow][col])) {
        pivotRow = r;
      }
    }
    if (Math.abs(aug[pivotRow][col]) < 1e-14) {
      aug[col][col] += 1e-10;
    } else if (pivotRow !== col) {
      [aug[col], aug[pivotRow]] = [aug[pivotRow], aug[col]];
    }
    const invPivot = 1 / aug[col][col];
    for (let j = col; j <= n; j += 1) {
      aug[col][j] *= invPivot;
    }
    for (let r = 0; r < n; r += 1) {
      if (r === col) continue;
      const factor = aug[r][col];
      if (factor === 0) continue;
      for (let j = col; j <= n; j += 1) {
        aug[r][j] -= factor * aug[col][j];
      }
    }
  }
  return aug.map((row) => row[n]);
}

export function hasExplicitCriteria(criteria) {
  if (!criteria || typeof criteria !== "object" || Array.isArray(criteria)) {
    return false;
  }
  const rawTrue = criteria.true;
  const rawFalse = criteria.false;
  return Boolean(
    typeof rawTrue === "string" &&
      rawTrue.trim() &&
      typeof rawFalse === "string" &&
      rawFalse.trim()
  );
}

function warnMissingExplicitCriteria(qid) {
  if (typeof console !== "undefined" && typeof console.warn === "function") {
    console.warn(
      `SideQuestion '${qid}' was constructed without explicit opposing criteria ({ true: ..., false: ... }); Herb falls back to generic truth/falsity labels, which can cause polarity collapse on negated or contrasting side questions.`
    );
  }
}

export function coerceSideQuestion(item, defaultId) {
  if (typeof item === "string") {
    warnMissingExplicitCriteria(defaultId);
    return { id: defaultId, type: "noul", instructions: item };
  }
  if (!item || typeof item !== "object") {
    throw new TypeError(`Unsupported side-question specification: ${typeof item}`);
  }
  const qid = String(item.id ?? item.key ?? defaultId);
  const criteria = item.criteria ? { ...item.criteria } : undefined;
  if (!hasExplicitCriteria(criteria)) {
    warnMissingExplicitCriteria(qid);
  }
  return {
    id: qid,
    type: "noul",
    instructions: String(item.instructions),
    ...(criteria ? { criteria } : {}),
    ...(item.adapter !== undefined ? { adapter: item.adapter } : {}),
    ...(item.includeEvidenceSpan !== undefined || item.include_evidence_span !== undefined
      ? { includeEvidenceSpan: Boolean(item.includeEvidenceSpan ?? item.include_evidence_span) }
      : {}),
    ...(item.evidenceTarget !== undefined || item.evidence_target !== undefined
      ? { evidenceTarget: String(item.evidenceTarget ?? item.evidence_target) }
      : {}),
  };
}

function toWireQuestion(sq, defaults = {}) {
  const out = {
    type: "noul",
    instructions: sq.instructions,
  };
  if (sq.criteria) {
    out.criteria = sq.criteria;
  }
  const adapter = sq.adapter !== undefined ? sq.adapter : defaults.adapter;
  if (adapter !== undefined && adapter !== null) {
    out.adapter = adapter;
  }
  const incSpan = sq.includeEvidenceSpan !== undefined
    ? sq.includeEvidenceSpan
    : Boolean(defaults.includeEvidenceSpan);
  if (incSpan) {
    out.include_evidence_span = true;
    const target = sq.evidenceTarget ?? defaults.evidenceTarget;
    if (target !== undefined && target !== null) {
      out.evidence_target = target;
    }
  }
  return out;
}

export class SideQuestionCombiner {
  constructor(options = {}) {
    const mode = String(options.mode ?? "logistic").trim().toLowerCase();
    if (mode !== "logistic" && mode !== "linear") {
      throw new TypeError(`Unsupported combiner mode '${mode}'; expected 'logistic' or 'linear'.`);
    }
    this.mode = mode;
    this.l2Reg = Number(options.l2Reg ?? 1e-2);
    this.threshold = Number(options.threshold ?? 0.5);
    this.questionKeys = Array.isArray(options.questionKeys) ? [...options.questionKeys] : [];
    this.intercept = Number(options.intercept ?? 0);
    this.weights = options.weights ? { ...options.weights } : {};
    this.fitted = Boolean(options.fitted || (options.weights && Object.keys(this.weights).length > 0));
    this.fitSummary = {};
  }

  fit(probabilityRows, labels, options = {}) {
    const n = probabilityRows.length;
    if (n === 0 || n !== labels.length) {
      throw new RangeError(`Mismatched non-empty training set required (rows=${n}, labels=${labels.length}).`);
    }
    const keys = Array.isArray(options.questionKeys)
      ? [...options.questionKeys]
      : Object.keys(probabilityRows[0]);
    const d = keys.length;
    const p = d + 1;
    const X = probabilityRows.map((row) => keys.map((k) => clampProb(row[k])));
    const y = labels.map((lbl) => (Number(lbl) >= 0.5 ? 1 : 0));
    const normSw = Array.from({ length: n }, () => 1 / n);
    const maxIter = options.maxIter ?? 50;
    const tol = options.tol ?? 1e-9;

    let beta;
    if (this.mode === "linear") {
      const ata = Array.from({ length: p }, () => new Array(p).fill(0));
      const aty = new Array(p).fill(0);
      for (let i = 0; i < n; i += 1) {
        const xAug = [1, ...X[i]];
        const wi = normSw[i];
        const yi = y[i];
        for (let a = 0; a < p; a += 1) {
          const va = wi * xAug[a];
          aty[a] += va * yi;
          for (let b = 0; b < p; b += 1) {
            ata[a][b] += va * xAug[b];
          }
        }
      }
      for (let j = 1; j < p; j += 1) {
        ata[j][j] += this.l2Reg;
      }
      beta = solveLinearSystem(ata, aty);
    } else {
      const meanY = Math.min(1 - 1e-6, Math.max(1e-6, y.reduce((s, v) => s + v, 0) / n));
      beta = [Math.log(meanY / (1 - meanY)), ...new Array(d).fill(0)];
      const objFn = (bvec) => {
        let total = 0;
        for (let i = 0; i < n; i += 1) {
          let z = bvec[0];
          for (let j = 0; j < d; j += 1) z += bvec[j + 1] * X[i][j];
          const sp = z >= 0 ? z + Math.log1p(Math.exp(-z)) : Math.log1p(Math.exp(z));
          total += normSw[i] * (sp - y[i] * z);
        }
        for (let j = 1; j < p; j += 1) {
          total += 0.5 * this.l2Reg * bvec[j] * bvec[j];
        }
        return total;
      };
      let prevObj = objFn(beta);
      for (let iter = 0; iter < maxIter; iter += 1) {
        const grad = new Array(p).fill(0);
        const hess = Array.from({ length: p }, () => new Array(p).fill(0));
        for (let i = 0; i < n; i += 1) {
          let z = beta[0];
          for (let j = 0; j < d; j += 1) z += beta[j + 1] * X[i][j];
          const prob = sigmoid(z);
          const diff = normSw[i] * (prob - y[i]);
          const hw = normSw[i] * Math.max(1e-12, prob * (1 - prob));
          const xAug = [1, ...X[i]];
          for (let a = 0; a < p; a += 1) {
            grad[a] += diff * xAug[a];
            const va = hw * xAug[a];
            for (let b = 0; b < p; b += 1) {
              hess[a][b] += va * xAug[b];
            }
          }
        }
        for (let j = 1; j < p; j += 1) {
          grad[j] += this.l2Reg * beta[j];
          hess[j][j] += this.l2Reg;
        }
        hess[0][0] += 1e-12;
        const step = solveLinearSystem(hess, grad);
        let scale = 1;
        let accepted = false;
        for (let ls = 0; ls < 12; ls += 1) {
          const cand = beta.map((b, j) => b - scale * step[j]);
          const candObj = objFn(cand);
          if (candObj <= prevObj + 1e-12) {
            beta = cand;
            prevObj = candObj;
            accepted = true;
            break;
          }
          scale *= 0.5;
        }
        if (!accepted || Math.max(...step.map((v) => Math.abs(v) * scale)) < tol) {
          break;
        }
      }
    }

    this.questionKeys = keys;
    this.intercept = beta[0];
    this.weights = {};
    for (let j = 0; j < d; j += 1) {
      this.weights[keys[j]] = beta[j + 1];
    }
    this.fitted = true;
    this.fitSummary = {
      numSamples: n,
      mode: this.mode,
      l2Reg: this.l2Reg,
      intercept: this.intercept,
      weights: { ...this.weights },
    };
    return { ...this.fitSummary };
  }

  score(probabilities, options = {}) {
    const keys = this.questionKeys.length > 0 ? this.questionKeys : Object.keys(probabilities);
    const mainKey = options.mainKey ?? "main";
    const instructionsByKey = options.instructionsByKey ?? {};
    const spansByKey = options.evidenceSpansByKey ?? {};

    if (!this.fitted && this.mode === "logistic") {
      const pMain = clampProb(probabilities[mainKey] ?? probabilities[keys[0]]);
      const pClipped = Math.min(1 - 1e-6, Math.max(1e-6, pMain));
      const contributions = {};
      for (const k of keys) {
        const pk = clampProb(probabilities[k]);
        const wk = k === mainKey ? 1 : 0;
        contributions[k] = {
          key: k,
          instructions: instructionsByKey[k] ?? k,
          probability: pk,
          weight: wk,
          contribution: wk * pk,
          ...(spansByKey[k] ? { evidence_span: spansByKey[k] } : {}),
        };
      }
      return {
        probability: pMain,
        prediction: pMain >= this.threshold,
        rawLinearScore: Math.log(pClipped / (1 - pClipped)),
        contributions,
      };
    }

    let linearScore = this.intercept;
    const contributions = {};
    for (const k of keys) {
      const pk = clampProb(probabilities[k]);
      const wk = Number(this.weights[k] ?? 0);
      const contrib = wk * pk;
      linearScore += contrib;
      contributions[k] = {
        key: k,
        instructions: instructionsByKey[k] ?? k,
        probability: pk,
        weight: wk,
        contribution: contrib,
        ...(spansByKey[k] ? { evidence_span: spansByKey[k] } : {}),
      };
    }
    const probability = this.mode === "logistic" ? sigmoid(linearScore) : clampProb(linearScore);
    return {
      probability,
      prediction: probability >= this.threshold,
      rawLinearScore: linearScore,
      contributions,
    };
  }
}

export class HerbSideQuestionsRunner {
  constructor(mainQuestion, sideQuestions = [], options = {}) {
    this.mainKey = String(options.mainKey ?? "main");
    this.mainQuestion = coerceSideQuestion(mainQuestion, this.mainKey);
    this.sideQuestions = [];
    const seen = new Set([this.mainKey]);
    sideQuestions.forEach((rawSq, idx) => {
      const sq = coerceSideQuestion(rawSq, `sq_${idx + 1}`);
      if (seen.has(sq.id)) {
        throw new Error(`Duplicate question key '${sq.id}' in SideQuestions batch.`);
      }
      seen.add(sq.id);
      this.sideQuestions.push(sq);
    });
    this.questionKeys = [this.mainKey, ...this.sideQuestions.map((q) => q.id)];
    this.questionsWithoutExplicitCriteria = [this.mainQuestion, ...this.sideQuestions]
      .filter((q) => !hasExplicitCriteria(q.criteria))
      .map((q) => q.id);
    this.model = options.model ?? "herb-150m";
    this.adapter = options.adapter;
    this.includeEvidenceSpan = Boolean(options.includeEvidenceSpan ?? false);
    this.evidenceTarget = options.evidenceTarget;
    this.client = options.client ?? new SystemOneClient({
      baseUrl: options.baseUrl,
      apiKey: options.apiKey,
      defaultModel: this.model,
      timeoutMs: options.timeoutMs,
      noStore: options.noStore ?? true,
      fetchImpl: options.fetchImpl,
    });
    this.combiner = options.combiner ?? new SideQuestionCombiner({ questionKeys: this.questionKeys });
    if (this.combiner.questionKeys.length === 0) {
      this.combiner.questionKeys = [...this.questionKeys];
    }
  }

  buildQuestionsPayload(options = {}) {
    const incSpan = options.includeEvidenceSpan ?? this.includeEvidenceSpan;
    const evTarget = options.evidenceTarget ?? this.evidenceTarget;
    const adapter = options.adapter ?? this.adapter;
    const questions = {
      [this.mainKey]: toWireQuestion(this.mainQuestion, {
        includeEvidenceSpan: incSpan,
        evidenceTarget: evTarget,
        adapter,
      }),
    };
    if (options.includeSideQuestions ?? true) {
      for (const sq of this.sideQuestions) {
        questions[sq.id] = toWireQuestion(sq, {
          includeEvidenceSpan: incSpan,
          evidenceTarget: evTarget,
          adapter,
        });
      }
    }
    return questions;
  }

  async run(state, options = {}) {
    const incSpan = options.includeEvidenceSpan ?? this.includeEvidenceSpan;
    const questions = this.buildQuestionsPayload({
      includeSideQuestions: true,
      includeEvidenceSpan: incSpan,
      evidenceTarget: options.evidenceTarget,
      adapter: options.adapter,
    });
    const payload = {
      model: options.model ?? this.model,
      state,
      questions,
      ...(options.adapter ?? this.adapter ? { adapter: options.adapter ?? this.adapter } : {}),
      ...(options.assets ? { assets: options.assets } : {}),
      ...(incSpan ? { include_evidence_span: true } : {}),
    };
    const res = await this.client.decide(payload, {
      longContext: Boolean(options.longContext),
      noStore: options.noStore,
      signal: options.signal,
    });
    const probs = {};
    const spansByKey = {};
    const instructionsByKey = { [this.mainKey]: this.mainQuestion.instructions };
    for (const sq of this.sideQuestions) instructionsByKey[sq.id] = sq.instructions;

    for (const k of this.questionKeys) {
      probs[k] = res.noul(k);
      const ans = res.answers?.[k];
      if (ans && typeof ans.evidence_span === "object" && ans.evidence_span !== null) {
        spansByKey[k] = ans.evidence_span;
      }
    }

    const scored = this.combiner.score(probs, {
      mainKey: this.mainKey,
      instructionsByKey,
      evidenceSpansByKey: spansByKey,
    });

    return {
      prediction: scored.prediction,
      probability: scored.probability,
      rawMainProbability: probs[this.mainKey],
      intercept: this.combiner.intercept,
      threshold: this.combiner.threshold,
      mode: this.combiner.mode,
      rawLinearScore: scored.rawLinearScore,
      questionProbabilities: probs,
      contributions: scored.contributions,
      evidenceSpans: spansByKey,
      systemone: res,
    };
  }
}

export class Noul {
  constructor(question, sideQuestions = [], options = {}) {
    this.runner = options.runner ?? new HerbSideQuestionsRunner(question, sideQuestions, options);
  }

  async forward(state, options = {}) {
    return this.runner.run(state, options);
  }
}

export { Noul as HerbDSPyNoul, Noul as SideQuestionsNoul };
