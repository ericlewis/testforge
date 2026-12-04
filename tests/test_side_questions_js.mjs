import assert from "node:assert/strict";
import test from "node:test";

import {
  HerbSideQuestionsRunner,
  Noul,
  SideQuestionCombiner,
  coerceSideQuestion,
  hasExplicitCriteria,
} from "../deploy/enterprise_kit/sdk/herb_side_questions.mjs";
import { SystemOneClient } from "../deploy/enterprise_kit/sdk/herb_systemone.mjs";

function makeResponse(status, jsonBody, headersObj = {}) {
  return {
    ok: status >= 200 && status < 300,
    status,
    headers: new Headers(headersObj),
    async text() {
      return JSON.stringify(jsonBody);
    },
  };
}

test("SideQuestionCombiner fits exact L2 logistic & linear weights and preserves arithmetic identity", () => {
  const comb = new SideQuestionCombiner({ mode: "logistic", l2Reg: 1e-2 });
  const summary = comb.fit(
    [
      { main: 0.35, sq_1: 0.92, sq_2: 0.12 },
      { main: 0.65, sq_1: 0.10, sq_2: 0.89 },
      { main: 0.80, sq_1: 0.88, sq_2: 0.14 },
      { main: 0.20, sq_1: 0.15, sq_2: 0.86 },
    ],
    [true, false, true, false],
  );
  assert.ok(summary.weights.sq_1 > 0);
  assert.ok(summary.weights.sq_2 < 0);

  const scored = comb.score({ main: 0.35, sq_1: 0.92, sq_2: 0.12 });
  assert.equal(scored.prediction, true);
  assert.ok(scored.probability > 0.85);
  const reconstructed =
    comb.intercept +
    Object.values(scored.contributions).reduce((acc, item) => acc + item.contribution, 0);
  assert.ok(Math.abs(scored.rawLinearScore - reconstructed) < 1e-9);
});

test("HerbSideQuestionsRunner & Noul pack {main, sq_1..sq_4} once and link optional evidence_span", async () => {
  const calls = [];
  const client = new SystemOneClient({
    baseUrl: "https://herb.example.internal",
    defaultModel: "herb-150m",
    fetchImpl: async (url, init) => {
      calls.push({ url, body: JSON.parse(init.body), headers: init.headers });
      return makeResponse(
        200,
        {
          model: "herb-150m",
          answers: {
            main: {
              type: "noul",
              noul: 0.38,
              evidence_span: {
                mode: "evidence",
                target: "review",
                target_char_len: 18,
                present_prob: 0.95,
                spans: [],
              },
            },
            sq_1: { type: "noul", noul: 0.94 },
            sq_2: { type: "noul", noul: 0.89 },
          },
          usage: { input_tokens: 108 },
        },
        { "server-timing": "infer;dur=2.90, total;dur=3.20" },
      );
    },
  });

  const combiner = new SideQuestionCombiner({
    mode: "logistic",
    questionKeys: ["main", "sq_1", "sq_2"],
    intercept: -2.0,
    weights: { main: 0.4, sq_1: 2.5, sq_2: 2.0 },
    fitted: true,
  });
  const module = new Noul(
    "Is review deceptive?",
    ["Promotional tone?", "No concrete details?"],
    { client, combiner, includeEvidenceSpan: true, evidenceTarget: "review" },
  );

  const res = await module.forward({ review: "Unforgettable stay!" });
  assert.equal(calls.length, 1);
  assert.deepEqual(Object.keys(calls[0].body.questions), ["main", "sq_1", "sq_2"]);
  assert.equal(calls[0].body.include_evidence_span, true);
  assert.equal(calls[0].body.questions.main.include_evidence_span, true);
  assert.equal(res.prediction, true);
  assert.ok(res.probability > 0.85);
  assert.equal(res.evidenceSpans.main.target, "review");
});

test("hasExplicitCriteria and SideQuestion missing-criteria warning guardrail", () => {
  assert.equal(hasExplicitCriteria(null), false);
  assert.equal(hasExplicitCriteria({ true: "Yes" }), false);
  assert.equal(hasExplicitCriteria({ true: "  ", false: "No" }), false);
  assert.equal(
    hasExplicitCriteria({
      true: "All parameters are provided.",
      false: "A parameter is missing.",
    }),
    true,
  );

  const origWarn = console.warn;
  const warnings = [];
  console.warn = (...args) => {
    warnings.push(args.join(" "));
  };
  try {
    const sqWarn = coerceSideQuestion("Missing parameter?", "sq_1");
    assert.equal(sqWarn.criteria, undefined);
    assert.equal(warnings.length, 1);
    assert.match(warnings[0], /without explicit opposing criteria/);

    const runner = new HerbSideQuestionsRunner(
      {
        id: "main",
        instructions: "Should call tool?",
        criteria: { true: "Call tool.", false: "Do not call tool." },
      },
      [
        {
          id: "sq_1",
          instructions: "Params complete?",
          criteria: { true: "Params complete.", false: "Params incomplete." },
        },
      ],
      { baseUrl: "https://herb.example.internal" },
    );
    assert.deepEqual(runner.questionsWithoutExplicitCriteria, []);
    assert.equal(warnings.length, 1);

    const runnerMissing = new HerbSideQuestionsRunner("Should call tool?", ["Params complete?"], {
      baseUrl: "https://herb.example.internal",
    });
    assert.deepEqual(runnerMissing.questionsWithoutExplicitCriteria, ["main", "sq_1"]);
    assert.equal(warnings.length, 3);
  } finally {
    console.warn = origWarn;
  }
});
