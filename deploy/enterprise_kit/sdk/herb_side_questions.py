"""Glass-Box SideQuestions Runner, Regularized Combiner, and DSPy-Compatible `Noul` Adapter.

Sends `state` once per example with `{main, sq_1..sq_k}` packed in a single
`/v1/systemone` request, fits calibrated L2-regularized logistic or linear
combiner weights over `[p(main), p(sq_1)..p(sq_k)]`, exposes exact signed
per-question attributions (`w_i * p(sq_i)`), and optionally links single-pass
`evidence_span` attributions per `docs/HERB_FLIP_EXPLAINER_API_SPEC.md`.
"""

from __future__ import annotations

import json
import math
import statistics
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

try:
    from herb_systemone import SystemOneClient, SystemOneResponse
except ImportError:  # pragma: no cover - allow package-relative or standalone import
    import importlib.util as _ilu

    _SYS_PATH = Path(__file__).with_name("herb_systemone.py")
    _SPEC = _ilu.spec_from_file_location("herb_systemone", _SYS_PATH)
    assert _SPEC is not None and _SPEC.loader is not None
    _MOD = _ilu.module_from_spec(_SPEC)
    import sys as _sys

    _sys.modules.setdefault("herb_systemone", _MOD)
    _SPEC.loader.exec_module(_MOD)
    SystemOneClient = _MOD.SystemOneClient
    SystemOneResponse = _MOD.SystemOneResponse

try:  # Optional DSPy base class inheritance without introducing a hard runtime dependency.
    import dspy as _dspy  # type: ignore[import-not-found]

    _DSPY_MODULE_BASE: type[Any] = _dspy.Module
except Exception:  # pragma: no cover - standard zero-dep execution path
    _dspy = None
    _DSPY_MODULE_BASE = object


def _clamp_prob(prob: float) -> float:
    val = float(prob)
    if not math.isfinite(val):
        return 0.5
    return min(1.0, max(0.0, val))


def _sigmoid(z: float) -> float:
    if z >= 35.0:
        return 1.0 - 1e-15
    if z <= -35.0:
        return 1e-15
    if z >= 0.0:
        e = math.exp(-z)
        return 1.0 / (1.0 + e)
    e = math.exp(z)
    return e / (1.0 + e)


def _solve_linear_system(a: list[list[float]], b: list[float]) -> list[float]:
    """Solve dense linear system `A x = b` via Gaussian elimination with partial pivoting."""
    n = len(b)
    aug = [list(a[i]) + [float(b[i])] for i in range(n)]
    for col in range(n):
        pivot_row = max(range(col, n), key=lambda r: abs(aug[r][col]))
        pivot_val = aug[pivot_row][col]
        if abs(pivot_val) < 1e-14:
            aug[col][col] += 1e-10
            pivot_val = aug[col][col]
        if pivot_row != col:
            aug[col], aug[pivot_row] = aug[pivot_row], aug[col]
        inv_pivot = 1.0 / aug[col][col]
        for j in range(col, n + 1):
            aug[col][j] *= inv_pivot
        for r in range(n):
            if r == col:
                continue
            factor = aug[r][col]
            if factor == 0.0:
                continue
            for j in range(col, n + 1):
                aug[r][j] -= factor * aug[col][j]
    return [aug[i][n] for i in range(n)]


def has_explicit_criteria(criteria: Mapping[str, Any] | None) -> bool:
    """Return True iff `criteria` supplies non-empty opposing `true` and `false` labels."""
    if not isinstance(criteria, Mapping):
        return False
    raw_true = criteria.get("true")
    raw_false = criteria.get("false")
    return bool(
        isinstance(raw_true, str)
        and raw_true.strip()
        and isinstance(raw_false, str)
        and raw_false.strip()
    )


@dataclass(frozen=True)
class SideQuestion:
    """Single typed `noul` question used as either `main` or a decomposing side question."""

    id: str
    instructions: str
    criteria: Mapping[str, str] | None = None
    adapter: str | None = None
    include_evidence_span: bool | None = None
    evidence_target: str | None = None

    def __post_init__(self) -> None:
        if not self.has_explicit_criteria:
            warnings.warn(
                f"SideQuestion {self.id!r} was constructed without explicit opposing "
                "criteria={'true': ..., 'false': ...}. Herb falls back to generic "
                "truth/falsity labels, which can cause polarity collapse on negated "
                "or contrasting side questions.",
                UserWarning,
                stacklevel=3,
            )

    @property
    def has_explicit_criteria(self) -> bool:
        """Whether explicit opposing `true` and `false` criteria strings are attached."""
        return has_explicit_criteria(self.criteria)

    def to_question_dict(
        self,
        *,
        default_include_evidence_span: bool = False,
        default_evidence_target: str | None = None,
        default_adapter: str | None = None,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "type": "noul",
            "instructions": self.instructions,
        }
        if self.criteria is not None:
            payload["criteria"] = {str(k): str(v) for k, v in self.criteria.items()}
        eff_adapter = self.adapter if self.adapter is not None else default_adapter
        if eff_adapter is not None:
            payload["adapter"] = eff_adapter
        eff_inc_span = (
            self.include_evidence_span
            if self.include_evidence_span is not None
            else default_include_evidence_span
        )
        if eff_inc_span:
            payload["include_evidence_span"] = True
            eff_target = self.evidence_target if self.evidence_target is not None else default_evidence_target
            if eff_target is not None:
                payload["evidence_target"] = eff_target
        return payload


def coerce_side_question(item: SideQuestion | str | Mapping[str, Any], *, default_id: str) -> SideQuestion:
    """Normalize a string, mapping, or `SideQuestion` into a `SideQuestion` instance."""
    if isinstance(item, SideQuestion):
        return item
    if isinstance(item, str):
        return SideQuestion(id=default_id, instructions=item)
    if isinstance(item, Mapping):
        qid = str(item.get("id") or item.get("key") or default_id)
        instructions = str(item["instructions"])
        raw_crit = item.get("criteria")
        criteria = {str(k): str(v) for k, v in raw_crit.items()} if isinstance(raw_crit, Mapping) else None
        inc = item.get("include_evidence_span")
        return SideQuestion(
            id=qid,
            instructions=instructions,
            criteria=criteria,
            adapter=str(item["adapter"]) if item.get("adapter") is not None else None,
            include_evidence_span=bool(inc) if inc is not None else None,
            evidence_target=str(item["evidence_target"]) if item.get("evidence_target") is not None else None,
        )
    raise TypeError(f"Unsupported side-question specification: {type(item).__name__}")


@dataclass(frozen=True)
class SideQuestionContribution:
    """Exact signed glass-box attribution for one question in the combiner."""

    key: str
    instructions: str
    probability: float
    weight: float
    contribution: float
    evidence_span: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "key": self.key,
            "instructions": self.instructions,
            "probability": round(self.probability, 6),
            "weight": round(self.weight, 6),
            "contribution": round(self.contribution, 6),
        }
        if self.evidence_span is not None:
            out["evidence_span"] = self.evidence_span
        return out


@dataclass(frozen=True)
class SideQuestionResult:
    """Complete single-batch SideQuestions inference & glass-box combiner output."""

    prediction: bool
    probability: float
    raw_main_probability: float
    intercept: float
    threshold: float
    mode: str
    raw_linear_score: float
    question_probabilities: dict[str, float]
    contributions: dict[str, SideQuestionContribution]
    evidence_spans: dict[str, dict[str, Any]]
    systemone: SystemOneResponse

    def ranked_contributions(self, *, by_abs: bool = True) -> list[SideQuestionContribution]:
        items = list(self.contributions.values())
        if by_abs:
            items.sort(key=lambda c: abs(c.contribution), reverse=True)
        return items

    def to_dict(self) -> dict[str, Any]:
        return {
            "prediction": self.prediction,
            "probability": round(self.probability, 6),
            "raw_main_probability": round(self.raw_main_probability, 6),
            "intercept": round(self.intercept, 6),
            "threshold": self.threshold,
            "mode": self.mode,
            "raw_linear_score": round(self.raw_linear_score, 6),
            "question_probabilities": {k: round(v, 6) for k, v in self.question_probabilities.items()},
            "contributions": {k: c.to_dict() for k, c in self.contributions.items()},
            "evidence_spans": self.evidence_spans,
            "usage": dict(self.systemone.usage),
            "infer_ms": self.systemone.infer_ms,
            "total_ms": self.systemone.total_ms,
        }


class SideQuestionCombiner:
    """Zero-dependency glass-box regularized logistic or linear combiner over `[p(main), p(sq_1)..p(sq_k)]`."""

    def __init__(
        self,
        *,
        mode: str = "logistic",
        l2_reg: float = 1e-2,
        threshold: float = 0.5,
        question_keys: Sequence[str] | None = None,
        intercept: float = 0.0,
        weights: Mapping[str, float] | None = None,
        fitted: bool = False,
    ) -> None:
        normalized_mode = str(mode).strip().lower()
        if normalized_mode not in ("logistic", "linear"):
            raise ValueError(f"Unsupported combiner mode {mode!r}; expected 'logistic' or 'linear'.")
        if l2_reg < 0.0:
            raise ValueError(f"l2_reg must be non-negative, got {l2_reg}")
        if not (0.0 <= float(threshold) <= 1.0):
            raise ValueError(f"threshold must lie in [0, 1], got {threshold}")

        self.mode = normalized_mode
        self.l2_reg = float(l2_reg)
        self.threshold = float(threshold)
        self.question_keys: list[str] = list(question_keys) if question_keys is not None else []
        self.intercept: float = float(intercept)
        self.weights: dict[str, float] = {str(k): float(v) for k, v in (weights or {}).items()}
        self.fitted = bool(fitted or (weights is not None and len(self.weights) > 0))
        self.fit_summary: dict[str, Any] = {}

    def fit(
        self,
        probability_rows: Sequence[Mapping[str, float]] | Sequence[Sequence[float]],
        labels: Sequence[bool | int | float],
        *,
        question_keys: Sequence[str] | None = None,
        sample_weights: Sequence[float] | None = None,
        max_iter: int = 50,
        tol: float = 1e-9,
    ) -> dict[str, Any]:
        """Fit exact FP64 L2-regularized weights (intercept unpenalized) over question probabilities."""
        n = len(probability_rows)
        if n == 0 or n != len(labels):
            raise ValueError(f"Mismatched non-empty training set required (rows={n}, labels={len(labels)}).")

        first = probability_rows[0]
        if isinstance(first, Mapping):
            keys = list(question_keys) if question_keys is not None else list(first.keys())
            X = [[_clamp_prob(row[k]) for k in keys] for row in probability_rows]  # type: ignore[index]
        else:
            dim = len(first)
            keys = (
                list(question_keys)
                if question_keys is not None
                else ([f"q_{i}" for i in range(dim)])
            )
            if len(keys) != dim:
                raise ValueError(f"question_keys length ({len(keys)}) != feature width ({dim}).")
            X = [[_clamp_prob(v) for v in row] for row in probability_rows]  # type: ignore[union-attr]

        d = len(keys)
        if d == 0:
            raise ValueError("Cannot fit combiner with zero question features.")

        y = [1.0 if float(lbl) >= 0.5 else 0.0 for lbl in labels]
        sw = [float(w) for w in sample_weights] if sample_weights is not None else [1.0] * n
        if len(sw) != n or any(w < 0.0 for w in sw):
            raise ValueError("sample_weights must match row count and be non-negative.")
        sw_sum = sum(sw)
        if sw_sum <= 0.0:
            raise ValueError("Sum of sample_weights must be positive.")
        norm_sw = [w / sw_sum for w in sw]

        if self.mode == "linear":
            # Ridge regression minimizing (1 / 2) * sum_i norm_sw[i] * (beta^T x_aug - y_i)^2 + (l2_reg / 2) * ||w||^2
            p = d + 1
            ata = [[0.0] * p for _ in range(p)]
            aty = [0.0] * p
            for row, yi, wi in zip(X, y, norm_sw):
                x_aug = [1.0] + list(row)
                for a in range(p):
                    va = wi * x_aug[a]
                    aty[a] += va * yi
                    for b in range(p):
                        ata[a][b] += va * x_aug[b]
            for j in range(1, p):
                ata[j][j] += self.l2_reg
            beta = _solve_linear_system(ata, aty)
        else:
            # L2-regularized logistic regression via exact damped Newton-Raphson (IRLS).
            p = d + 1
            mean_y = sum(wi * yi for wi, yi in zip(norm_sw, y))
            clipped_y = min(1.0 - 1e-6, max(1e-6, mean_y))
            beta = [math.log(clipped_y / (1.0 - clipped_y))] + [0.0] * d

            def _obj(bvec: list[float]) -> float:
                nll = 0.0
                for row, yi, wi in zip(X, y, norm_sw):
                    z = bvec[0] + sum(bvec[j + 1] * row[j] for j in range(d))
                    # stable log(1 + exp(z)) - y * z
                    softplus = z + math.log1p(math.exp(-z)) if z >= 0.0 else math.log1p(math.exp(z))
                    nll += wi * (softplus - yi * z)
                reg = 0.5 * self.l2_reg * sum(bvec[j] * bvec[j] for j in range(1, p))
                return nll + reg

            prev_obj = _obj(beta)
            for _ in range(max_iter):
                grad = [0.0] * p
                hess = [[0.0] * p for _ in range(p)]
                for row, yi, wi in zip(X, y, norm_sw):
                    z = beta[0] + sum(beta[j + 1] * row[j] for j in range(d))
                    prob = _sigmoid(z)
                    diff = wi * (prob - yi)
                    hess_w = wi * max(1e-12, prob * (1.0 - prob))
                    x_aug = [1.0] + list(row)
                    for a in range(p):
                        grad[a] += diff * x_aug[a]
                        va = hess_w * x_aug[a]
                        for b in range(p):
                            hess[a][b] += va * x_aug[b]
                for j in range(1, p):
                    grad[j] += self.l2_reg * beta[j]
                    hess[j][j] += self.l2_reg
                hess[0][0] += 1e-12

                step = _solve_linear_system(hess, grad)
                step_scale = 1.0
                accepted = False
                for _ls in range(12):
                    cand = [beta[j] - step_scale * step[j] for j in range(p)]
                    cand_obj = _obj(cand)
                    if cand_obj <= prev_obj + 1e-12:
                        max_delta = max(abs(cand[j] - beta[j]) for j in range(p))
                        beta = cand
                        prev_obj = cand_obj
                        accepted = True
                        if max_delta < tol:
                            break
                        break
                    step_scale *= 0.5
                if not accepted or max(abs(step[j]) * step_scale for j in range(p)) < tol:
                    break

        self.question_keys = keys
        self.intercept = float(beta[0])
        self.weights = {k: float(beta[idx + 1]) for idx, k in enumerate(keys)}
        self.fitted = True

        # Summarize training fit metrics transparently
        correct = 0
        brier_sum = 0.0
        for row_dict_or_seq, yi in zip(X, y):
            p_map = {k: row_dict_or_seq[idx] for idx, k in enumerate(keys)}
            pred_prob, pred_bool, _, _ = self.score(p_map)
            if pred_bool == (yi >= 0.5):
                correct += 1
            brier_sum += (pred_prob - yi) ** 2

        self.fit_summary = {
            "num_samples": n,
            "mode": self.mode,
            "l2_reg": self.l2_reg,
            "train_accuracy": round(correct / n, 6),
            "train_brier": round(brier_sum / n, 6),
            "intercept": round(self.intercept, 6),
            "weights": {k: round(v, 6) for k, v in self.weights.items()},
        }
        return dict(self.fit_summary)

    def score(
        self,
        probabilities: Mapping[str, float],
        *,
        instructions_by_key: Mapping[str, str] | None = None,
        evidence_spans_by_key: Mapping[str, dict[str, Any]] | None = None,
        main_key: str = "main",
    ) -> tuple[float, bool, float, dict[str, SideQuestionContribution]]:
        """Compute calibrated probability, boolean prediction, raw linear score, and exact `w_i * p_i` attributions."""
        keys = self.question_keys if self.question_keys else list(probabilities.keys())
        if not keys:
            raise ValueError("Cannot score empty question probabilities.")

        if self.fitted and self.weights:
            eff_intercept = self.intercept
            eff_weights = {k: float(self.weights.get(k, 0.0)) for k in keys}
        elif self.mode == "logistic":
            # Reasonable zero-shot glass-box fallback prior before fitting:
            # logit centered at main probability if no weights were loaded.
            eff_weights = {k: (1.0 if k == main_key else 0.0) for k in keys}
            p_main = _clamp_prob(probabilities.get(main_key, next(iter(probabilities.values()))))
            p_clipped = min(1.0 - 1e-6, max(1e-6, p_main))
            raw_z = math.log(p_clipped / (1.0 - p_clipped))
            contribs = {
                k: SideQuestionContribution(
                    key=k,
                    instructions=(instructions_by_key or {}).get(k, k),
                    probability=_clamp_prob(probabilities.get(k, 0.5)),
                    weight=eff_weights[k],
                    contribution=eff_weights[k] * _clamp_prob(probabilities.get(k, 0.5)),
                    evidence_span=(evidence_spans_by_key or {}).get(k),
                )
                for k in keys
            }
            return p_main, (p_main >= self.threshold), raw_z, contribs
        else:
            eff_intercept = 0.0
            eff_weights = {k: (1.0 if k == main_key else 0.0) for k in keys}

        linear_score = eff_intercept
        contribs: dict[str, SideQuestionContribution] = {}
        for k in keys:
            pk = _clamp_prob(probabilities.get(k, 0.5))
            wk = float(eff_weights.get(k, 0.0))
            contrib = wk * pk
            linear_score += contrib
            contribs[k] = SideQuestionContribution(
                key=k,
                instructions=(instructions_by_key or {}).get(k, k),
                probability=pk,
                weight=wk,
                contribution=contrib,
                evidence_span=(evidence_spans_by_key or {}).get(k),
            )

        prob = _sigmoid(linear_score) if self.mode == "logistic" else _clamp_prob(linear_score)
        pred = prob >= self.threshold
        return prob, pred, linear_score, contribs

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": "herb.side_questions_combiner.v1",
            "mode": self.mode,
            "l2_reg": self.l2_reg,
            "threshold": self.threshold,
            "question_keys": list(self.question_keys),
            "intercept": self.intercept,
            "weights": dict(self.weights),
            "fitted": self.fitted,
            "fit_summary": dict(self.fit_summary),
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "SideQuestionCombiner":
        comb = cls(
            mode=str(payload.get("mode", "logistic")),
            l2_reg=float(payload.get("l2_reg", 1e-2)),
            threshold=float(payload.get("threshold", 0.5)),
            question_keys=list(payload.get("question_keys") or []),
            intercept=float(payload.get("intercept", 0.0)),
            weights={str(k): float(v) for k, v in (payload.get("weights") or {}).items()},
            fitted=bool(payload.get("fitted", True)),
        )
        comb.fit_summary = dict(payload.get("fit_summary") or {})
        return comb

    def save(self, path: Path | str) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), indent=2) + "\n", encoding="utf-8")

    @classmethod
    def load(cls, path: Path | str) -> "SideQuestionCombiner":
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))


class HerbSideQuestionsRunner:
    """Packs `main` + `sq_1..sq_k` into a single `/v1/systemone` forward pass with `state` sent once."""

    def __init__(
        self,
        main_question: SideQuestion | str | Mapping[str, Any],
        side_questions: Sequence[SideQuestion | str | Mapping[str, Any]] = (),
        *,
        client: SystemOneClient | None = None,
        base_url: str | None = None,
        api_key: str | None = None,
        model: str = "herb-150m",
        timeout_s: float = 15.0,
        main_key: str = "main",
        combiner: SideQuestionCombiner | None = None,
        adapter: str | None = None,
        include_evidence_span: bool = False,
        evidence_target: str | None = None,
        no_store: bool = True,
    ) -> None:
        self.client = client or SystemOneClient(
            base_url=base_url,
            api_key=api_key,
            default_model=model,
            timeout_s=timeout_s,
        )
        self.model = model
        self.main_key = str(main_key)
        self.main_question = coerce_side_question(main_question, default_id=self.main_key)
        self.side_questions: list[SideQuestion] = []
        seen_ids = {self.main_key}
        for idx, raw_sq in enumerate(side_questions, start=1):
            sq = coerce_side_question(raw_sq, default_id=f"sq_{idx}")
            if sq.id in seen_ids:
                raise ValueError(f"Duplicate question key {sq.id!r} in SideQuestions batch.")
            seen_ids.add(sq.id)
            self.side_questions.append(sq)

        self.question_keys = [self.main_key] + [sq.id for sq in self.side_questions]
        self.questions_without_explicit_criteria: tuple[str, ...] = tuple(
            q.id for q in self.all_questions() if not q.has_explicit_criteria
        )
        self.combiner = combiner or SideQuestionCombiner(question_keys=self.question_keys)
        if not self.combiner.question_keys:
            self.combiner.question_keys = list(self.question_keys)
        self.adapter = adapter
        self.include_evidence_span = bool(include_evidence_span)
        self.evidence_target = evidence_target
        self.no_store = bool(no_store)

    def all_questions(self) -> list[SideQuestion]:
        return [self.main_question] + self.side_questions

    def build_questions_payload(
        self,
        *,
        include_side_questions: bool = True,
        include_evidence_span: bool | None = None,
        evidence_target: str | None = None,
        adapter: str | None = None,
    ) -> dict[str, dict[str, Any]]:
        eff_inc_span = self.include_evidence_span if include_evidence_span is None else bool(include_evidence_span)
        eff_target = self.evidence_target if evidence_target is None else evidence_target
        eff_adapter = self.adapter if adapter is None else adapter

        questions_out: dict[str, dict[str, Any]] = {
            self.main_key: self.main_question.to_question_dict(
                default_include_evidence_span=eff_inc_span,
                default_evidence_target=eff_target,
                default_adapter=eff_adapter,
            )
        }
        if include_side_questions:
            for sq in self.side_questions:
                questions_out[sq.id] = sq.to_question_dict(
                    default_include_evidence_span=eff_inc_span,
                    default_evidence_target=eff_target,
                    default_adapter=eff_adapter,
                )
        return questions_out

    def _call_systemone(
        self,
        state: Any,
        questions: Mapping[str, Mapping[str, Any]],
        *,
        assets: Mapping[str, Any] | None = None,
        model: str | None = None,
        adapter: str | None = None,
        include_evidence_span: bool = False,
        long_context: bool = False,
        no_store: bool | None = None,
    ) -> SystemOneResponse:
        # Backward-compatible request construction: only touch /v1/systemone directly
        # when top-level include_evidence_span=True is requested cleanly.
        use_no_store = self.no_store if no_store is None else bool(no_store)
        if not include_evidence_span:
            return self.client.evaluate(
                state=state,
                questions=questions,
                model=model or self.model,
                adapter=adapter if adapter is not None else self.adapter,
                assets=assets,
                long_context=long_context,
                no_store=use_no_store,
            )

        payload: dict[str, Any] = {
            "model": model or self.model,
            "state": state,
            "questions": dict(questions),
            "include_evidence_span": True,
        }
        eff_adapter = adapter if adapter is not None else self.adapter
        if eff_adapter is not None:
            payload["adapter"] = eff_adapter
        if assets is not None:
            payload["assets"] = dict(assets)
        hdrs: dict[str, str] = {}
        if long_context:
            hdrs["TypeSafe-Danger-Zone-Long-Context"] = "true"
        if use_no_store:
            hdrs["Cache-Control"] = "no-store"

        # Use SystemOneClient._request_json + SystemOneClient.evaluate parsing parity cleanly
        from herb_systemone import _parse_optional_bool, _parse_optional_float, _parse_optional_int, parse_server_timing

        status, resp_hdrs, body = self.client._request_json("POST", "/v1/systemone", payload, extra_headers=hdrs)
        return SystemOneResponse(
            model=str(body["model"]),
            answers=dict(body["answers"]),
            usage={str(k): int(v) for k, v in body["usage"].items()},
            status=status,
            server_timing_ms=parse_server_timing(resp_hdrs.get("server-timing")),
            truncated=_parse_optional_bool(resp_hdrs.get("x-herb-truncated")),
            max_seq_len=_parse_optional_int(resp_hdrs.get("x-herb-max-seq-len")),
            dropped_state_tokens=_parse_optional_int(resp_hdrs.get("x-herb-dropped-state-tokens")),
            upstream=resp_hdrs.get("x-herb-upstream"),
            upstream_ms=_parse_optional_float(resp_hdrs.get("x-herb-upstream-ms")),
            cache=resp_hdrs.get("x-herb-cache"),
            cache_key=resp_hdrs.get("x-herb-cache-key"),
            header_model=resp_hdrs.get("x-herb-model"),
        )

    def run(
        self,
        state: Any,
        *,
        assets: Mapping[str, Any] | None = None,
        model: str | None = None,
        adapter: str | None = None,
        include_evidence_span: bool | None = None,
        evidence_target: str | None = None,
        long_context: bool = False,
        no_store: bool | None = None,
    ) -> SideQuestionResult:
        """Send `state` ONCE with `{main, sq_1..sq_k}` and combine probabilities in glass-box mode."""
        eff_inc_span = self.include_evidence_span if include_evidence_span is None else bool(include_evidence_span)
        questions_payload = self.build_questions_payload(
            include_side_questions=True,
            include_evidence_span=eff_inc_span,
            evidence_target=evidence_target,
            adapter=adapter,
        )
        res = self._call_systemone(
            state,
            questions_payload,
            assets=assets,
            model=model,
            adapter=adapter,
            include_evidence_span=eff_inc_span,
            long_context=long_context,
            no_store=no_store,
        )
        probs: dict[str, float] = {}
        spans_by_key: dict[str, dict[str, Any]] = {}
        inst_by_key = {q.id: q.instructions for q in self.all_questions()}
        for k in self.question_keys:
            probs[k] = res.noul(k)
            ans = res.answers.get(k) or {}
            ev = ans.get("evidence_span")
            if isinstance(ev, Mapping):
                spans_by_key[k] = dict(ev)

        combined_prob, pred, raw_score, contribs = self.combiner.score(
            probs,
            instructions_by_key=inst_by_key,
            evidence_spans_by_key=spans_by_key,
            main_key=self.main_key,
        )
        return SideQuestionResult(
            prediction=pred,
            probability=combined_prob,
            raw_main_probability=probs[self.main_key],
            intercept=self.combiner.intercept,
            threshold=self.combiner.threshold,
            mode=self.combiner.mode,
            raw_linear_score=raw_score,
            question_probabilities=probs,
            contributions=contribs,
            evidence_spans=spans_by_key,
            systemone=res,
        )

    def run_baseline_main_only(
        self,
        state: Any,
        *,
        assets: Mapping[str, Any] | None = None,
        model: str | None = None,
        adapter: str | None = None,
        long_context: bool = False,
        no_store: bool | None = None,
    ) -> SystemOneResponse:
        """Send `state` with ONLY `{main}` for clean `1q baseline` vs `1+Kq SideQuestions` measurement."""
        questions_payload = self.build_questions_payload(
            include_side_questions=False,
            include_evidence_span=False,
            adapter=adapter,
        )
        return self._call_systemone(
            state,
            questions_payload,
            assets=assets,
            model=model,
            adapter=adapter,
            include_evidence_span=False,
            long_context=long_context,
            no_store=no_store,
        )

    def fit_combiner(
        self,
        states: Sequence[Any],
        labels: Sequence[bool | int | float],
        *,
        mode: str | None = None,
        l2_reg: float | None = None,
        threshold: float | None = None,
        long_context: bool = False,
        no_store: bool | None = None,
    ) -> dict[str, Any]:
        """Score labeled examples once each with `{main, sq_1..sq_k}` and fit `self.combiner`."""
        if len(states) != len(labels):
            raise ValueError("states and labels must have equal length.")
        if mode is not None or l2_reg is not None or threshold is not None:
            self.combiner = SideQuestionCombiner(
                mode=mode or self.combiner.mode,
                l2_reg=self.combiner.l2_reg if l2_reg is None else float(l2_reg),
                threshold=self.combiner.threshold if threshold is None else float(threshold),
                question_keys=self.question_keys,
            )
        rows: list[dict[str, float]] = []
        for st in states:
            res = self.run(st, long_context=long_context, no_store=no_store, include_evidence_span=False)
            rows.append(res.question_probabilities)
        return self.combiner.fit(rows, labels, question_keys=self.question_keys)


@dataclass(frozen=True)
class SideQuestionPrediction:
    """DSPy-style prediction object returned by `Noul` / `HerbDSPyNoul`."""

    prediction: bool
    probability: float
    raw_main_probability: float
    contributions: dict[str, SideQuestionContribution]
    evidence_spans: dict[str, dict[str, Any]]
    question_probabilities: dict[str, float]
    result: SideQuestionResult

    @property
    def answer(self) -> bool:
        return self.prediction

    def __getitem__(self, key: str) -> Any:
        return getattr(self, key)

    def to_dict(self) -> dict[str, Any]:
        return self.result.to_dict()

    def to_dspy_prediction(self) -> Any:
        payload = self.to_dict()
        if _dspy is not None:  # pragma: no cover
            return _dspy.Prediction(**payload)
        return payload


class Noul(_DSPY_MODULE_BASE):  # type: ignore[misc]
    """Drop-in DSPy-compatible `Noul` module backed by a single-batch `HerbSideQuestionsRunner`."""

    def __init__(
        self,
        question: SideQuestion | str | Mapping[str, Any],
        side_questions: Sequence[SideQuestion | str | Mapping[str, Any]] = (),
        *,
        runner: HerbSideQuestionsRunner | None = None,
        client: SystemOneClient | None = None,
        base_url: str | None = None,
        api_key: str | None = None,
        model: str = "herb-150m",
        combiner: SideQuestionCombiner | None = None,
        include_evidence_span: bool = False,
        evidence_target: str | None = None,
        threshold: float = 0.5,
    ) -> None:
        if _DSPY_MODULE_BASE is not object:  # pragma: no cover
            super().__init__()
        if runner is not None:
            self.runner = runner
        else:
            comb = combiner or SideQuestionCombiner(threshold=threshold)
            self.runner = HerbSideQuestionsRunner(
                main_question=question,
                side_questions=side_questions,
                client=client,
                base_url=base_url,
                api_key=api_key,
                model=model,
                combiner=comb,
                include_evidence_span=include_evidence_span,
                evidence_target=evidence_target,
            )

    def forward(
        self,
        state: Any,
        *,
        assets: Mapping[str, Any] | None = None,
        include_evidence_span: bool | None = None,
        evidence_target: str | None = None,
        long_context: bool = False,
        no_store: bool | None = None,
    ) -> SideQuestionPrediction:
        res = self.runner.run(
            state,
            assets=assets,
            include_evidence_span=include_evidence_span,
            evidence_target=evidence_target,
            long_context=long_context,
            no_store=no_store,
        )
        return SideQuestionPrediction(
            prediction=res.prediction,
            probability=res.probability,
            raw_main_probability=res.raw_main_probability,
            contributions=res.contributions,
            evidence_spans=res.evidence_spans,
            question_probabilities=res.question_probabilities,
            result=res,
        )

    def __call__(self, state: Any = None, **kwargs: Any) -> SideQuestionPrediction:
        if state is None and "state" in kwargs:
            state = kwargs.pop("state")
        return self.forward(state, **kwargs)

    def fit(
        self,
        states: Sequence[Any],
        labels: Sequence[bool | int | float],
        **kwargs: Any,
    ) -> dict[str, Any]:
        return self.runner.fit_combiner(states, labels, **kwargs)


SideQuestionsNoul = Noul
HerbDSPyNoul = Noul

__all__ = [
    "HerbDSPyNoul",
    "HerbSideQuestionsRunner",
    "Noul",
    "SideQuestion",
    "SideQuestionCombiner",
    "SideQuestionContribution",
    "SideQuestionPrediction",
    "SideQuestionResult",
    "SideQuestionsNoul",
    "coerce_side_question",
    "has_explicit_criteria",
]
