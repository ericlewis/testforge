"""Native typed-decision teacher clients (OpenAI `/v1/decisions` & TypeSafe `/v1/systemone`).

Enforces TestForge contracts:
  - Secrets stay outside Git and never leak to logs or remote artifacts.
  - Zero-Mass & Refusal Quarantine: refusals, missing probabilities, or non-finite
    vectors yield `score_complete[qid] = False` and are NEVER converted into fake
    uniform distributions.
  - Calibrated multi-teacher log-linear / linear pooling via `blend_multi_teacher_probs_np`.
"""

from __future__ import annotations

import asyncio
import json
import math
import os
import random
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np

from testforge.core.types import DecisionQuestion
from testforge.distill.wclip_distill import blend_multi_teacher_probs_np

_POSITIVE_NOUL_KEYS = frozenset({"true", "yes", "1"})
_NEGATIVE_NOUL_KEYS = frozenset({"false", "no", "0"})
DEFAULT_SECRETS_PATH = Path.home() / ".config" / "testforge" / "secrets.env"


def load_local_secrets(
    path: str | Path = DEFAULT_SECRETS_PATH,
    *,
    populate_environ: bool = True,
) -> dict[str, str]:
    """Loads KEY=VALUE pairs from a private local secrets file without echoing values."""
    p = Path(path).expanduser()
    loaded: dict[str, str] = {}
    if not p.is_file():
        return loaded
    for raw_line in p.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        key = k.strip()
        val = v.strip().strip('"').strip("'")
        if key and val:
            loaded[key] = val
            if populate_environ and not os.environ.get(key):
                os.environ[key] = val
    return loaded


def _noul_probs_aligned(p_true: float, q: DecisionQuestion) -> tuple[list[float], bool]:
    """Maps a scalar p_true in [0, 1] onto `q.options` order (typically [no, yes])."""
    if not math.isfinite(p_true) or p_true < -1e-6 or p_true > 1.0 + 1e-6:
        return [], False
    p = min(1.0, max(0.0, float(p_true)))
    n = len(q.options)
    if n != 2:
        return [], False
    id0 = q.options[0].id.strip().lower()
    id1 = q.options[1].id.strip().lower()
    if id0 in _NEGATIVE_NOUL_KEYS and id1 in _POSITIVE_NOUL_KEYS:
        return [1.0 - p, p], True
    if id0 in _POSITIVE_NOUL_KEYS and id1 in _NEGATIVE_NOUL_KEYS:
        return [p, 1.0 - p], True
    # Standard convention matches parse_tern_parquet_row: index 0 negative, index 1 positive.
    return [1.0 - p, p], True


def _validate_and_normalize_vec(vec: Sequence[float]) -> tuple[list[float], bool]:
    vals: list[float] = []
    for x in vec:
        try:
            f = float(x)
        except (TypeError, ValueError):
            return [], False
        if not math.isfinite(f) or f < 0.0:
            return [], False
        vals.append(f)
    tot = sum(vals)
    if tot <= 1e-12:
        return [], False
    return [v / tot for v in vals], True


def _default_http_post_json(
    url: str,
    headers: Mapping[str, str],
    payload: Mapping[str, Any],
    timeout_sec: float,
) -> tuple[int, dict[str, Any]]:
    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    req_headers = {
        "Content-Type": "application/json",
        "Accept": "application/json",
        "User-Agent": "TestForge-Flywheel/1.0",
        **dict(headers),
    }
    req = urllib.request.Request(url=url, data=body, headers=req_headers, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
            status = int(getattr(resp, "status", 200))
            data = json.loads(resp.read().decode("utf-8"))
            return status, data
    except urllib.error.HTTPError as exc:
        err_body = ""
        try:
            err_body = exc.read().decode("utf-8", errors="ignore")[:500]
        except Exception:
            pass
        raise TeacherHTTPError(exc.code, err_body) from exc


class TeacherHTTPError(RuntimeError):
    def __init__(self, status_code: int, detail: str):
        self.status_code = int(status_code)
        self.detail = detail
        super().__init__(f"HTTP {status_code}: {detail}")


@dataclass
class DecisionTeacherResponse:
    teacher_name: str
    model: str
    answers: dict[str, list[float]]
    score_complete: dict[str, bool]
    refusals: list[str] = field(default_factory=list)
    usage: dict[str, int] = field(default_factory=dict)
    latency_ms: float = 0.0
    estimated_cost_usd: float = 0.0
    raw_meta: dict[str, Any] = field(default_factory=dict)

    def to_summary_dict(self) -> dict[str, Any]:
        return asdict(self)


HttpPostFn = Callable[[str, Mapping[str, str], Mapping[str, Any], float], tuple[int, dict[str, Any]]]


class _BaseDecisionTeacher:
    teacher_name: str
    endpoint_url: str

    def __init__(
        self,
        *,
        model: str,
        api_key: str | None = None,
        env_key_name: str,
        secrets_path: str | Path = DEFAULT_SECRETS_PATH,
        timeout_sec: float = 60.0,
        max_concurrency: int = 8,
        max_retries: int = 5,
        http_post_fn: HttpPostFn | None = None,
    ):
        self.model = model
        secrets = load_local_secrets(secrets_path)
        self._api_key = api_key or os.environ.get(env_key_name) or secrets.get(env_key_name, "")
        self.timeout_sec = float(timeout_sec)
        self.max_concurrency = max(1, int(max_concurrency))
        self.max_retries = max(0, int(max_retries))
        self._http_post = http_post_fn or _default_http_post_json
        self._executor = ThreadPoolExecutor(max_workers=self.max_concurrency)

    def close(self) -> None:
        self._executor.shutdown(wait=True)

    def __enter__(self) -> "_BaseDecisionTeacher":
        return self

    def __exit__(self, *args: Any) -> None:
        self.close()

    def _require_key(self) -> str:
        if not self._api_key:
            raise RuntimeError(
                f"Missing API key for {self.teacher_name}; set it in ~/.config/testforge/secrets.env or environment."
            )
        return self._api_key

    def build_headers(self, state: Any) -> dict[str, str]:
        raise NotImplementedError

    def build_payload(self, state: Any, questions: Sequence[DecisionQuestion]) -> dict[str, Any]:
        raise NotImplementedError

    def parse_response(
        self,
        data: Mapping[str, Any],
        questions: Sequence[DecisionQuestion],
        latency_ms: float,
    ) -> DecisionTeacherResponse:
        raise NotImplementedError

    def score_sync(self, state: Any, questions: Sequence[DecisionQuestion]) -> DecisionTeacherResponse:
        headers = self.build_headers(state)
        payload = self.build_payload(state, questions)
        t0 = time.perf_counter()
        last_exc: Exception | None = None
        for attempt in range(self.max_retries + 1):
            try:
                _status, data = self._http_post(self.endpoint_url, headers, payload, self.timeout_sec)
                latency_ms = (time.perf_counter() - t0) * 1000.0
                return self.parse_response(data, questions, latency_ms)
            except TeacherHTTPError as exc:
                last_exc = exc
                if exc.status_code in (429, 500, 502, 503, 504) and attempt < self.max_retries:
                    backoff = min(20.0, (0.75 * (2**attempt)) + random.uniform(0.05, 0.35))
                    time.sleep(backoff)
                    continue
                raise
            except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
                last_exc = exc
                if attempt < self.max_retries:
                    backoff = min(20.0, (0.75 * (2**attempt)) + random.uniform(0.05, 0.35))
                    time.sleep(backoff)
                    continue
                raise
        assert last_exc is not None
        raise last_exc

    async def score_async(
        self,
        state: Any,
        questions: Sequence[DecisionQuestion],
        semaphore: asyncio.Semaphore | None = None,
    ) -> DecisionTeacherResponse:
        loop = asyncio.get_running_loop()
        if semaphore is None:
            return await loop.run_in_executor(self._executor, self.score_sync, state, questions)
        async with semaphore:
            return await loop.run_in_executor(self._executor, self.score_sync, state, questions)


class OpenAIDecisionsTeacher(_BaseDecisionTeacher):
    """Client for OpenAI `POST /v1/decisions` (`gpt-6-luna`, `$0.10 / 1M` uncached input tokens)."""

    teacher_name = "openai_decisions"
    endpoint_url = "https://api.openai.com/v1/decisions"
    price_per_1m_input_tokens_usd = 0.10

    def __init__(
        self,
        *,
        model: str = "gpt-6-luna",
        api_key: str | None = None,
        secrets_path: str | Path = DEFAULT_SECRETS_PATH,
        timeout_sec: float = 60.0,
        max_concurrency: int = 12,
        max_retries: int = 5,
        prompt_cache_key: str | None = None,
        http_post_fn: HttpPostFn | None = None,
    ):
        super().__init__(
            model=model,
            api_key=api_key,
            env_key_name="OPENAI_API_KEY",
            secrets_path=secrets_path,
            timeout_sec=timeout_sec,
            max_concurrency=max_concurrency,
            max_retries=max_retries,
            http_post_fn=http_post_fn,
        )
        self.prompt_cache_key = prompt_cache_key

    def build_headers(self, state: Any) -> dict[str, str]:
        return {"Authorization": f"Bearer {self._require_key()}"}

    @staticmethod
    def format_input(state: Any) -> Any:
        if isinstance(state, str):
            return state
        return [
            {
                "role": "user",
                "content": [{"type": "input_json", "data": state}],
            }
        ]

    @staticmethod
    def format_question(q: DecisionQuestion) -> dict[str, Any]:
        if q.kind == "noul":
            return {
                "type": "predicate",
                "name": q.qid,
                "instructions": q.prompt,
            }
        if q.kind == "choice":
            choices = []
            for opt in q.options:
                item: dict[str, Any] = {"value": opt.id}
                desc = (opt.description or opt.label or "").strip()
                if desc:
                    item["description"] = desc
                choices.append(item)
            return {
                "type": "choice",
                "name": q.qid,
                "instructions": q.prompt,
                "choices": choices,
            }
        if q.kind == "score":
            levels = []
            for opt in q.options:
                lvl: dict[str, Any] = {"label": opt.label or opt.id}
                desc = (opt.description or "").strip()
                if desc:
                    lvl["description"] = desc
                levels.append(lvl)
            return {
                "type": "score",
                "name": q.qid,
                "instructions": q.prompt,
                "levels": levels,
            }
        raise ValueError(f"Unsupported DecisionQuestion.kind: {q.kind}")

    def build_payload(self, state: Any, questions: Sequence[DecisionQuestion]) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "model": self.model,
            "input": self.format_input(state),
            "questions": [self.format_question(q) for q in questions],
        }
        if self.prompt_cache_key:
            payload["prompt_cache_key"] = self.prompt_cache_key
        return payload

    def parse_response(
        self,
        data: Mapping[str, Any],
        questions: Sequence[DecisionQuestion],
        latency_ms: float,
    ) -> DecisionTeacherResponse:
        q_by_id = {q.qid: q for q in questions}
        answers_out: dict[str, list[float]] = {}
        complete: dict[str, bool] = {q.qid: False for q in questions}
        refusals: list[str] = []

        for ans in data.get("answers") or []:
            if not isinstance(ans, Mapping):
                continue
            qname = str(ans.get("name") or "")
            q = q_by_id.get(qname)
            if q is None:
                continue
            atype = str(ans.get("type") or "")
            if atype == "refusal":
                refusals.append(qname)
                answers_out[qname] = []
                complete[qname] = False
                continue

            if atype == "predicate" and q.kind == "noul":
                try:
                    p_true = float(ans.get("probability"))
                except (TypeError, ValueError):
                    p_true = math.nan
                vec, ok = _noul_probs_aligned(p_true, q)
                answers_out[qname] = vec
                complete[qname] = ok
                continue

            if atype == "choice" and q.kind == "choice":
                prob_items = ans.get("probabilities") or []
                by_val: dict[str, float] = {}
                for item in prob_items:
                    if isinstance(item, Mapping) and "value" in item:
                        try:
                            by_val[str(item["value"])] = float(item["probability"])
                        except (TypeError, ValueError):
                            pass
                if len(by_val) != len(q.options) or any(opt.id not in by_val for opt in q.options):
                    answers_out[qname] = []
                    complete[qname] = False
                else:
                    vec, ok = _validate_and_normalize_vec([by_val[opt.id] for opt in q.options])
                    answers_out[qname] = vec
                    complete[qname] = ok
                continue

            if atype == "score" and q.kind == "score":
                prob_items = ans.get("probabilities") or []
                by_idx: dict[int, float] = {}
                by_lbl: dict[str, float] = {}
                for item in prob_items:
                    if not isinstance(item, Mapping):
                        continue
                    try:
                        p = float(item["probability"])
                    except (TypeError, ValueError, KeyError):
                        continue
                    if "value" in item:
                        try:
                            by_idx[int(item["value"])] = p
                        except (TypeError, ValueError):
                            pass
                    if "label" in item and item["label"] is not None:
                        by_lbl[str(item["label"])] = p
                raw_vec: list[float] = []
                missing = False
                for idx, opt in enumerate(q.options):
                    if idx in by_idx:
                        raw_vec.append(by_idx[idx])
                    elif opt.label in by_lbl:
                        raw_vec.append(by_lbl[opt.label])
                    elif opt.id in by_lbl:
                        raw_vec.append(by_lbl[opt.id])
                    else:
                        missing = True
                        break
                if missing:
                    answers_out[qname] = []
                    complete[qname] = False
                else:
                    vec, ok = _validate_and_normalize_vec(raw_vec)
                    answers_out[qname] = vec
                    complete[qname] = ok

        usage_raw = dict(data.get("usage") or {})
        in_tok = int(usage_raw.get("input_tokens") or 0)
        cached_tok = int((usage_raw.get("input_tokens_details") or {}).get("cached_tokens") or 0)
        uncached_tok = max(0, in_tok - cached_tok)
        cost_usd = (uncached_tok + 0.1 * cached_tok) / 1_000_000.0 * self.price_per_1m_input_tokens_usd
        return DecisionTeacherResponse(
            teacher_name=self.teacher_name,
            model=str(data.get("model") or self.model),
            answers=answers_out,
            score_complete=complete,
            refusals=refusals,
            usage={
                "input_tokens": in_tok,
                "cached_tokens": cached_tok,
                "output_tokens": int(usage_raw.get("output_tokens") or 0),
            },
            latency_ms=latency_ms,
            estimated_cost_usd=cost_usd,
        )


class TypeSafeJevTeacher(_BaseDecisionTeacher):
    """Client for TypeSafe `POST /v1/systemone` (`jev-latest`)."""

    teacher_name = "typesafe_jev"
    endpoint_url = "https://api.typesafe.ai/v1/systemone"

    def __init__(
        self,
        *,
        model: str = "jev-latest",
        api_key: str | None = None,
        secrets_path: str | Path = DEFAULT_SECRETS_PATH,
        timeout_sec: float = 60.0,
        max_concurrency: int = 8,
        max_retries: int = 5,
        long_context_char_threshold: int = 12000,
        http_post_fn: HttpPostFn | None = None,
    ):
        super().__init__(
            model=model,
            api_key=api_key,
            env_key_name="TYPESAFE_API_KEY",
            secrets_path=secrets_path,
            timeout_sec=timeout_sec,
            max_concurrency=max_concurrency,
            max_retries=max_retries,
            http_post_fn=http_post_fn,
        )
        self.long_context_char_threshold = int(long_context_char_threshold)

    def build_headers(self, state: Any) -> dict[str, str]:
        headers = {"Authorization": f"Bearer {self._require_key()}"}
        state_chars = len(state) if isinstance(state, str) else len(json.dumps(state, ensure_ascii=False))
        if state_chars >= self.long_context_char_threshold:
            headers["TypeSafe-Danger-Zone-Long-Context"] = "true"
        return headers

    @staticmethod
    def format_question(q: DecisionQuestion) -> dict[str, Any]:
        if q.kind == "noul":
            return {
                "type": "noul",
                "instructions": q.prompt,
            }
        if q.kind == "choice":
            return {
                "type": "choice",
                "instructions": q.prompt,
                "criteria": {
                    opt.id: (opt.description or opt.label or opt.id) for opt in q.options
                },
            }
        if q.kind == "score":
            return {
                "type": "score",
                "instructions": q.prompt,
                "criteria": [
                    (f"{opt.label}: {opt.description}".strip(": ") if opt.description else (opt.label or opt.id))
                    for opt in q.options
                ],
            }
        raise ValueError(f"Unsupported DecisionQuestion.kind: {q.kind}")

    def build_payload(self, state: Any, questions: Sequence[DecisionQuestion]) -> dict[str, Any]:
        return {
            "model": self.model,
            "state": state,
            "questions": {q.qid: self.format_question(q) for q in questions},
        }

    def parse_response(
        self,
        data: Mapping[str, Any],
        questions: Sequence[DecisionQuestion],
        latency_ms: float,
    ) -> DecisionTeacherResponse:
        answers_map = data.get("answers") or {}
        answers_out: dict[str, list[float]] = {}
        complete: dict[str, bool] = {q.qid: False for q in questions}
        refusals: list[str] = []

        for q in questions:
            ans = answers_map.get(q.qid)
            if not isinstance(ans, Mapping):
                answers_out[q.qid] = []
                continue
            atype = str(ans.get("type") or "")
            if atype == "refusal":
                refusals.append(q.qid)
                answers_out[q.qid] = []
                continue
            if q.kind == "noul" and atype == "noul":
                try:
                    p_true = float(ans.get("noul"))
                except (TypeError, ValueError):
                    p_true = math.nan
                vec, ok = _noul_probs_aligned(p_true, q)
                answers_out[q.qid] = vec
                complete[q.qid] = ok
                continue
            if q.kind == "choice" and atype == "choice":
                probs_map = ans.get("probabilities") or {}
                if not isinstance(probs_map, Mapping) or any(opt.id not in probs_map for opt in q.options):
                    answers_out[q.qid] = []
                    complete[q.qid] = False
                else:
                    vec, ok = _validate_and_normalize_vec([probs_map[opt.id] for opt in q.options])
                    answers_out[q.qid] = vec
                    complete[q.qid] = ok
                continue
            if q.kind == "score" and atype == "score":
                probs_obj = ans.get("probabilities")
                raw_vec: list[float] = []
                missing = False
                if isinstance(probs_obj, Mapping):
                    for idx, _opt in enumerate(q.options):
                        if str(idx) in probs_obj:
                            raw_vec.append(probs_obj[str(idx)])
                        elif idx in probs_obj:
                            raw_vec.append(probs_obj[idx])
                        else:
                            missing = True
                            break
                elif isinstance(probs_obj, Sequence) and len(probs_obj) == len(q.options):
                    raw_vec = list(probs_obj)
                else:
                    missing = True
                if missing:
                    answers_out[q.qid] = []
                    complete[q.qid] = False
                else:
                    vec, ok = _validate_and_normalize_vec(raw_vec)
                    answers_out[q.qid] = vec
                    complete[q.qid] = ok

        usage_raw = dict(data.get("usage") or {})
        return DecisionTeacherResponse(
            teacher_name=self.teacher_name,
            model=str(data.get("model") or self.model),
            answers=answers_out,
            score_complete=complete,
            refusals=refusals,
            usage={
                "input_tokens": int(usage_raw.get("input_tokens") or 0),
                "output_tokens": int(usage_raw.get("output_tokens") or 0),
            },
            latency_ms=latency_ms,
            estimated_cost_usd=0.0,
        )


def jsd_np(p: np.ndarray, q: np.ndarray) -> float:
    """Jensen-Shannon divergence (base-e) between two 1D probability distributions."""
    p_ = np.maximum(np.asarray(p, dtype=np.float64), 1e-12)
    q_ = np.maximum(np.asarray(q, dtype=np.float64), 1e-12)
    p_ /= p_.sum()
    q_ /= q_.sum()
    m = 0.5 * (p_ + q_)
    return float(0.5 * (np.sum(p_ * np.log(p_ / m)) + np.sum(q_ * np.log(q_ / m))))


@dataclass
class PooledQuestionResult:
    probs: list[float]
    eligible: bool
    epistemic_jsd: float
    agreement: bool
    teacher_answers: dict[str, list[float]] = field(default_factory=dict)


class MultiDecisionTeacherPool:
    """Queries 1 or 2 native typed-decision teachers, checks JSD, and pools via log-linear blend."""

    def __init__(
        self,
        *,
        primary: _BaseDecisionTeacher,
        secondary: _BaseDecisionTeacher | None = None,
        secondary_weight: float = 0.45,
        blend_mode: str = "log_linear",
    ):
        self.primary = primary
        self.secondary = secondary
        self.secondary_weight = float(secondary_weight)
        self.blend_mode = blend_mode

    async def score_item_async(
        self,
        state: Any,
        questions: Sequence[DecisionQuestion],
        *,
        primary_sem: asyncio.Semaphore | None = None,
        secondary_sem: asyncio.Semaphore | None = None,
        use_secondary: bool = True,
    ) -> tuple[dict[str, PooledQuestionResult], list[DecisionTeacherResponse]]:
        if self.secondary is not None and use_secondary:
            r1, r2 = await asyncio.gather(
                self.primary.score_async(state, questions, primary_sem),
                self.secondary.score_async(state, questions, secondary_sem),
            )
            responses = [r1, r2]
        else:
            r1 = await self.primary.score_async(state, questions, primary_sem)
            r2 = None
            responses = [r1]

        out: dict[str, PooledQuestionResult] = {}
        for q in questions:
            ok1 = r1.score_complete.get(q.qid, False)
            v1 = r1.answers.get(q.qid, [])
            ok2 = r2.score_complete.get(q.qid, False) if r2 is not None else False
            v2 = r2.answers.get(q.qid, []) if r2 is not None else []

            if ok1 and ok2 and len(v1) == len(q.options) and len(v2) == len(q.options):
                p1 = np.asarray(v1, dtype=np.float64)[None, :]
                p2 = np.asarray(v2, dtype=np.float64)[None, :]
                pooled = blend_multi_teacher_probs_np(
                    p1,
                    p2,
                    w_decoder=self.secondary_weight,
                    blend_mode=self.blend_mode,
                )[0].tolist()
                jsd = jsd_np(p1[0], p2[0])
                agree = int(np.argmax(p1[0])) == int(np.argmax(p2[0]))
                out[q.qid] = PooledQuestionResult(
                    probs=pooled,
                    eligible=True,
                    epistemic_jsd=jsd,
                    agreement=agree,
                    teacher_answers={self.primary.teacher_name: v1, self.secondary.teacher_name: v2},
                )
            elif ok1 and len(v1) == len(q.options):
                out[q.qid] = PooledQuestionResult(
                    probs=list(v1),
                    eligible=True,
                    epistemic_jsd=0.0,
                    agreement=True,
                    teacher_answers={self.primary.teacher_name: v1},
                )
            elif ok2 and len(v2) == len(q.options):
                out[q.qid] = PooledQuestionResult(
                    probs=list(v2),
                    eligible=True,
                    epistemic_jsd=0.0,
                    agreement=True,
                    teacher_answers={self.secondary.teacher_name: v2},
                )
            else:
                out[q.qid] = PooledQuestionResult(
                    probs=[],
                    eligible=False,
                    epistemic_jsd=0.0,
                    agreement=False,
                    teacher_answers={},
                )
        return out, responses
