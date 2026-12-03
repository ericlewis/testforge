# Herb SideQuestions & Glass-Box `Noul` Kit (`HER-61`)

> **Status:** **Enterprise Kit SDK + Harness v1.0**  
> **SDK Modules:** [`herb_side_questions.py`](../deploy/enterprise_kit/sdk/herb_side_questions.py) · [`herb_side_questions.mjs`](../deploy/enterprise_kit/sdk/herb_side_questions.mjs) · [`herb_side_questions.d.ts`](../deploy/enterprise_kit/sdk/herb_side_questions.d.ts)  
> **Quickstart & Harness:** [`side_questions_quickstart.py`](../deploy/enterprise_kit/examples/side_questions_quickstart.py) · [`bench_side_questions.py`](../scripts/bench_side_questions.py)  
> **Aligned Specs:** [openapi_systemone.yaml](openapi_systemone.yaml) · [HERB_FLIP_EXPLAINER_API_SPEC.md](HERB_FLIP_EXPLAINER_API_SPEC.md)

---

## 1. Architecture: Single-Pass Batching + Glass-Box Attribution

Instead of making $1 + K$ sequential LLM calls or emitting opaque chain-of-thought tokens, **Herb SideQuestions** packs the primary decision (`main`) together with $K$ decomposing forensic questions (`sq_1..sq_k`) into **one `POST /v1/systemone` request**:

1. **`state` Sent Once (`HerbSideQuestionsRunner`):** Sends `{"model": ..., "state": state, "questions": {"main": ..., "sq_1": ..., "sq_k": ...}}` with `Cache-Control: no-store` and `0` generated output tokens (`usage: {"input_tokens": N}`).
2. **Zero-Dependency Glass-Box Combiner (`SideQuestionCombiner`):** Fits exact FP64 L2-regularized logistic (IRLS/Newton-Raphson) or linear ridge weights over `[p(main), p(sq_1)..p(sq_k)]` on a held-in training split (`fit()`), outputting calibrated `probability`, boolean `prediction`, and exact signed per-question weights and contributions `w_i * p(sq_i)`.
3. **Optional Single-Pass `evidence_span` Linkage:** Setting `include_evidence_span=True` passes `"include_evidence_span": true` cleanly per [HERB_FLIP_EXPLAINER_API_SPEC.md](HERB_FLIP_EXPLAINER_API_SPEC.md) and attaches verbatim Unicode scalar + UTF-16 `evidence_span` attributions onto every matching `SideQuestionContribution`. When `False` (default), request payloads remain bit-identical to legacy `/v1/systemone` callers.
4. **DSPy-Compatible `Noul` Drop-In Adapter (`Noul`):** Exposes a clean callable module (`pred = classifier(state)` / `.forward(state)` / `.fit(states, labels)`) inheriting `dspy.Module` automatically when `dspy` is installed and running with zero heavy dependencies otherwise.

---

## 2. Quick Usage (Python & ESM/TypeScript)

```python
from deploy.enterprise_kit.sdk.herb_side_questions import Noul, SideQuestionCombiner

classifier = Noul(
    question="Is this hotel review deceptive rather than a genuine stay?",
    side_questions=[
        "Does it rely on superlatives while omitting room layout details?",
        "Does it emphasize personal feelings over concrete stay logistics?",
    ],
    base_url="http://127.0.0.1:8000",
    model="herb-150m",
    combiner=SideQuestionCombiner(mode="logistic", l2_reg=1e-2),
)
classifier.fit(train_states, train_labels)
pred = classifier(test_state)
```

- Run offline quickstart smoke:
  `python3 deploy/enterprise_kit/examples/side_questions_quickstart.py --mock`
- Run paired `1q baseline` vs `1+10q SideQuestions` benchmark against any `/v1/systemone` endpoint:
  `python3 scripts/bench_side_questions.py --base-url http://127.0.0.1:8000 --model herb-150m --preset deceptive_hotel --output-json /tmp/sq_bench.json`

---

## 3. Zero-Leakage Combiner Discipline

- Always fit `SideQuestionCombiner` strictly on labeled training/calibration states (`train` split) and score held-out `test` states independently (`scripts/bench_side_questions.py` enforces this separation automatically).
- Inspect `ranked_contributions()` / `ranked_weights` to confirm positive and negative weight directions match domain expectations before deploying `combiner.save(...)`.
