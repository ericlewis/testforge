"""OpenAI `/v1/responses` structured reasoning generator for TestForge Flywheel & SchemaLab.

Uses Python stdlib (`urllib.request`, `ThreadPoolExecutor`) plus `load_local_secrets`
from `testforge.distill.decision_teachers` so API keys remain strictly outside Git.
Supports strict `json_schema` outputs, reasoning effort control, jittered retries on
transient HTTP failures, hard USD budget ceilings, and zero-ResourceWarning cleanup.
"""

from __future__ import annotations

import asyncio
import json
import os
import random
import threading
import time
import urllib.error
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

from testforge.distill.decision_teachers import (
    DEFAULT_SECRETS_PATH,
    HttpPostFn,
    TeacherHTTPError,
    _default_http_post_json,
    load_local_secrets,
)


class BudgetExceededError(RuntimeError):
    """Raised when cumulative API spending reaches `max_cost_usd`."""


# Conservative upper-bound token pricing ($ / 1M tokens) for budget guardrails:
# (uncached_input_usd_per_1m, cached_input_usd_per_1m, output_usd_per_1m).
_MODEL_PRICING_PER_1M: dict[str, tuple[float, float, float]] = {
    "gpt-5.4": (2.50, 0.25, 15.00),
    "gpt-5.4-mini": (0.75, 0.075, 4.50),
    "gpt-5.4-nano": (0.20, 0.02, 1.25),
    "gpt-5.4-pro": (30.00, 3.00, 120.00),
    "gpt-5.5": (2.50, 0.25, 15.00),
    "gpt-5.5-pro": (30.00, 3.00, 120.00),
    "gpt-6-sol": (2.50, 0.25, 15.00),
    "gpt-6-astra": (2.50, 0.25, 15.00),
    "gpt-6.1-sol": (2.50, 0.25, 15.00),
    "gpt-6.2-sol": (2.50, 0.25, 15.00),
    "o3": (2.00, 0.50, 8.00),
    "o3-pro": (20.00, 5.00, 80.00),
}
_DEFAULT_PRICING = (2.50, 0.25, 15.00)


def lookup_model_pricing(model: str) -> tuple[float, float, float]:
    """Returns `(uncached_in_per_1m, cached_in_per_1m, out_per_1m)` for `model`."""
    norm = str(model or "").strip().lower()
    if norm in _MODEL_PRICING_PER_1M:
        return _MODEL_PRICING_PER_1M[norm]
    # Match longest known prefix (e.g. dated model snapshots like gpt-5.4-2026-03-05).
    for prefix in sorted(_MODEL_PRICING_PER_1M.keys(), key=len, reverse=True):
        if norm.startswith(prefix):
            return _MODEL_PRICING_PER_1M[prefix]
    return _DEFAULT_PRICING


def estimate_responses_cost_usd(model: str, usage: Mapping[str, Any] | None) -> float:
    """Computes conservative estimated USD cost from a Responses API `usage` dict."""
    if not isinstance(usage, Mapping):
        return 0.0
    in_toks = max(0, int(usage.get("input_tokens") or 0))
    in_det = usage.get("input_tokens_details")
    cached_toks = max(0, int((in_det or {}).get("cached_tokens") or 0)) if isinstance(in_det, Mapping) else 0
    uncached_in = max(0, in_toks - cached_toks)
    out_toks = max(0, int(usage.get("output_tokens") or 0))
    p_in, p_cached, p_out = lookup_model_pricing(model)
    return (
        (uncached_in / 1_000_000.0) * p_in
        + (cached_toks / 1_000_000.0) * p_cached
        + (out_toks / 1_000_000.0) * p_out
    )


def extract_responses_text(data: Mapping[str, Any]) -> tuple[str, str | None]:
    """Extracts concatenated `output_text` (or refusal reason) from `/v1/responses` JSON."""
    texts: list[str] = []
    refusal: str | None = None
    for item in data.get("output") or []:
        if not isinstance(item, Mapping):
            continue
        itype = str(item.get("type") or "")
        if itype == "message":
            for part in item.get("content") or []:
                if not isinstance(part, Mapping):
                    continue
                ptype = str(part.get("type") or "")
                if ptype == "refusal":
                    refusal = str(part.get("refusal") or part.get("text") or "refusal")
                elif ptype in ("output_text", "text") and part.get("text"):
                    texts.append(str(part["text"]))
        elif itype in ("output_text", "text") and item.get("text"):
            texts.append(str(item["text"]))
    raw = "\n".join(texts).strip()
    if not raw and isinstance(data.get("output_text"), str):
        raw = str(data["output_text"]).strip()
    return raw, refusal


@dataclass(frozen=True)
class ReasoningGenerationRequest:
    """Single structured generation call specification for `generate_batch_async`."""

    system_prompt: str
    user_prompt: str
    schema_name: str
    json_schema: Mapping[str, Any]
    reasoning_effort: str | None = None
    max_output_tokens: int | None = None
    tag: str = ""


class OpenAIReasoningGenerator:
    """Thread-safe OpenAI `/v1/responses` client with strict Structured Outputs and budget cap."""

    def __init__(
        self,
        *,
        api_key: str | None = None,
        model: str = "gpt-5.4",
        reasoning_effort: str = "medium",
        max_output_tokens: int = 6000,
        base_url: str = "https://api.openai.com/v1/responses",
        timeout_s: float = 120.0,
        max_retries: int = 4,
        max_cost_usd: float = 10.0,
        secrets_path: str | Path = DEFAULT_SECRETS_PATH,
        max_concurrency: int = 8,
        http_post_fn: HttpPostFn | None = None,
    ):
        secrets = load_local_secrets(secrets_path)
        self._api_key = api_key or os.environ.get("OPENAI_API_KEY") or secrets.get("OPENAI_API_KEY", "")
        self.model = str(model)
        self.reasoning_effort = str(reasoning_effort)
        self.max_output_tokens = int(max_output_tokens)
        self.base_url = str(base_url)
        self.timeout_s = float(timeout_s)
        self.max_retries = max(0, int(max_retries))
        self.max_cost_usd = float(max_cost_usd)
        self.max_concurrency = max(1, int(max_concurrency))
        self._http_post = http_post_fn or _default_http_post_json
        self._executor = ThreadPoolExecutor(max_workers=self.max_concurrency)
        self._lock = threading.Lock()
        self._closed = False

        self.requests_count = 0
        self.failed_requests = 0
        self.input_tokens = 0
        self.cached_tokens = 0
        self.output_tokens = 0
        self.reasoning_tokens = 0
        self.total_cost_usd = 0.0
        self.latency_ms_sum = 0.0
        self.budget_exceeded = False

    def close(self) -> None:
        if not self._closed:
            self._executor.shutdown(wait=True)
            self._closed = True

    def __enter__(self) -> "OpenAIReasoningGenerator":
        return self

    def __exit__(self, *args: Any) -> None:
        self.close()

    def _require_key(self) -> str:
        if not self._api_key:
            raise RuntimeError(
                "Missing OPENAI_API_KEY; set it in ~/.config/testforge/secrets.env or environment."
            )
        return self._api_key

    def build_headers(self) -> dict[str, str]:
        return {
            "Authorization": f"Bearer {self._require_key()}",
            "Content-Type": "application/json",
        }

    def build_payload(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        schema_name: str,
        json_schema: Mapping[str, Any],
        reasoning_effort: str | None = None,
        max_output_tokens: int | None = None,
    ) -> dict[str, Any]:
        eff = str(reasoning_effort or self.reasoning_effort)
        max_tok = int(max_output_tokens or self.max_output_tokens)
        payload: dict[str, Any] = {
            "model": self.model,
            "input": [
                {"role": "system", "content": str(system_prompt)},
                {"role": "user", "content": str(user_prompt)},
            ],
            "max_output_tokens": max_tok,
            "text": {
                "format": {
                    "type": "json_schema",
                    "name": str(schema_name),
                    "strict": True,
                    "schema": dict(json_schema),
                }
            },
        }
        if eff and eff.lower() != "none":
            payload["reasoning"] = {"effort": eff}
        return payload

    def _check_budget(self) -> None:
        with self._lock:
            if self.total_cost_usd >= self.max_cost_usd:
                self.budget_exceeded = True
                raise BudgetExceededError(
                    f"OpenAIReasoningGenerator reached max_cost_usd ceiling (${self.max_cost_usd:.4f}, spent=${self.total_cost_usd:.4f})"
                )

    def _record_usage(self, data: Mapping[str, Any], latency_ms: float) -> float:
        usage = data.get("usage")
        cost = estimate_responses_cost_usd(self.model, usage if isinstance(usage, Mapping) else None)
        with self._lock:
            self.requests_count += 1
            self.latency_ms_sum += float(latency_ms)
            if isinstance(usage, Mapping):
                self.input_tokens += int(usage.get("input_tokens") or 0)
                in_det = usage.get("input_tokens_details")
                if isinstance(in_det, Mapping):
                    self.cached_tokens += int(in_det.get("cached_tokens") or 0)
                self.output_tokens += int(usage.get("output_tokens") or 0)
                out_det = usage.get("output_tokens_details")
                if isinstance(out_det, Mapping):
                    self.reasoning_tokens += int(out_det.get("reasoning_tokens") or 0)
            self.total_cost_usd += cost
            if self.total_cost_usd >= self.max_cost_usd:
                self.budget_exceeded = True
        return cost

    def get_usage_summary(self) -> dict[str, Any]:
        with self._lock:
            reqs = max(1, self.requests_count)
            return {
                "model": self.model,
                "reasoning_effort": self.reasoning_effort,
                "requests": self.requests_count,
                "failed_requests": self.failed_requests,
                "input_tokens": self.input_tokens,
                "cached_tokens": self.cached_tokens,
                "output_tokens": self.output_tokens,
                "reasoning_tokens": self.reasoning_tokens,
                "total_cost_usd": round(self.total_cost_usd, 5),
                "max_cost_usd": round(self.max_cost_usd, 5),
                "budget_exceeded": self.budget_exceeded,
                "mean_latency_ms": round(self.latency_ms_sum / reqs, 2) if self.requests_count else 0.0,
            }

    def generate_structured_sync(
        self,
        system_prompt: str,
        user_prompt: str,
        schema_name: str,
        json_schema: Mapping[str, Any],
        *,
        reasoning_effort: str | None = None,
        max_output_tokens: int | None = None,
    ) -> dict[str, Any]:
        self._check_budget()
        headers = self.build_headers()
        payload = self.build_payload(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            schema_name=schema_name,
            json_schema=json_schema,
            reasoning_effort=reasoning_effort,
            max_output_tokens=max_output_tokens,
        )
        t0 = time.perf_counter()
        last_exc: Exception | None = None
        for attempt in range(self.max_retries + 1):
            self._check_budget()
            try:
                _status, data = self._http_post(self.base_url, headers, payload, self.timeout_s)
                latency_ms = (time.perf_counter() - t0) * 1000.0
                self._record_usage(data, latency_ms)

                raw_text, refusal = extract_responses_text(data)
                if refusal is not None:
                    raise ValueError(f"Model refused structured generation: {refusal}")
                if not raw_text:
                    status = data.get("status")
                    raise ValueError(f"Empty output_text from /v1/responses (status={status!r})")
                parsed = json.loads(raw_text)
                if not isinstance(parsed, dict):
                    raise ValueError(f"Expected JSON object output, got {type(parsed).__name__}")
                return parsed
            except BudgetExceededError:
                raise
            except TeacherHTTPError as exc:
                last_exc = exc
                if exc.status_code in (429, 500, 502, 503, 504) and attempt < self.max_retries:
                    backoff = min(20.0, (0.8 * (2**attempt)) + random.uniform(0.05, 0.4))
                    time.sleep(backoff)
                    continue
                with self._lock:
                    self.failed_requests += 1
                raise
            except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, ValueError) as exc:
                last_exc = exc
                # Refusals should fail immediately rather than retrying wastefully
                if isinstance(exc, ValueError) and str(exc).startswith("Model refused"):
                    with self._lock:
                        self.failed_requests += 1
                    raise
                if attempt < self.max_retries:
                    backoff = min(20.0, (0.8 * (2**attempt)) + random.uniform(0.05, 0.4))
                    time.sleep(backoff)
                    continue
                with self._lock:
                    self.failed_requests += 1
                raise
        assert last_exc is not None
        raise last_exc

    async def generate_batch_async(
        self,
        requests: Sequence[ReasoningGenerationRequest | Mapping[str, Any]],
        *,
        concurrency: int | None = None,
        progress_callback: Any | None = None,
    ) -> tuple[list[dict[str, Any] | None], dict[str, Any]]:
        """Runs structured generation calls concurrently under the hard USD ceiling."""
        eff_conc = max(1, int(concurrency or self.max_concurrency))
        sem = asyncio.Semaphore(eff_conc)
        loop = asyncio.get_running_loop()
        total = len(requests)
        done = 0
        errors_detail: list[str] = []

        def _unpack(req: ReasoningGenerationRequest | Mapping[str, Any]) -> tuple[str, str, str, Mapping[str, Any], str | None, int | None]:
            if isinstance(req, ReasoningGenerationRequest):
                return (
                    req.system_prompt,
                    req.user_prompt,
                    req.schema_name,
                    req.json_schema,
                    req.reasoning_effort,
                    req.max_output_tokens,
                )
            return (
                str(req["system_prompt"]),
                str(req["user_prompt"]),
                str(req["schema_name"]),
                req["json_schema"],
                req.get("reasoning_effort"),
                req.get("max_output_tokens"),
            )

        async def _one(idx: int, req: ReasoningGenerationRequest | Mapping[str, Any]) -> dict[str, Any] | None:
            nonlocal done
            sys_p, usr_p, s_name, j_schema, r_eff, m_tok = _unpack(req)
            async with sem:
                with self._lock:
                    if self.total_cost_usd >= self.max_cost_usd:
                        self.budget_exceeded = True
                        done += 1
                        return None
                try:
                    out = await loop.run_in_executor(
                        self._executor,
                        lambda: self.generate_structured_sync(
                            sys_p,
                            usr_p,
                            s_name,
                            j_schema,
                            reasoning_effort=r_eff,
                            max_output_tokens=m_tok,
                        ),
                    )
                except Exception as exc:  # pragma: no cover
                    out = None
                    if len(errors_detail) < 25:
                        errors_detail.append(f"[{idx}] {type(exc).__name__}: {exc}")
                done += 1
                if progress_callback and (done % 5 == 0 or done == total):
                    progress_callback(done, total)
                return out

        results = await asyncio.gather(*(_one(i, r) for i, r in enumerate(requests)))
        summary = self.get_usage_summary()
        summary["error_samples"] = errors_detail
        return list(results), summary


def generate_contrastive_for_failure_cluster(
    generator: OpenAIReasoningGenerator,
    *,
    workflow_name: str,
    failure_description: str,
    question_schema: Mapping[str, Any],
    seed_examples: Sequence[Mapping[str, Any]] = (),
    num_pairs: int = 3,
    reasoning_effort: str | None = None,
) -> dict[str, Any]:
    """Generates paired contrastive synthetic episodes targeting a diagnosed failure cluster."""
    schema = {
        "type": "object",
        "properties": {
            "pairs": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "scenario_summary": {"type": "string"},
                        "positive_state_json": {"type": "string"},
                        "positive_gold_label": {"type": "string"},
                        "negative_state_json": {"type": "string"},
                        "negative_gold_label": {"type": "string"},
                        "contrastive_pivot": {"type": "string"},
                    },
                    "required": [
                        "scenario_summary",
                        "positive_state_json",
                        "positive_gold_label",
                        "negative_state_json",
                        "negative_gold_label",
                        "contrastive_pivot",
                    ],
                    "additionalProperties": False,
                },
            }
        },
        "required": ["pairs"],
        "additionalProperties": False,
    }
    sys_prompt = (
        "You design high-leverage paired contrastive training episodes for a typed decision classifier. "
        "Every pair must share nearly identical surface wording except for a single decisive causal cue "
        "that flips the correct label cleanly."
    )
    user_prompt = json.dumps(
        {
            "workflow_name": workflow_name,
            "failure_description": failure_description,
            "question_schema": dict(question_schema),
            "seed_examples": list(seed_examples)[:4],
            "num_pairs": max(1, int(num_pairs)),
        },
        ensure_ascii=False,
    )
    return generator.generate_structured_sync(
        sys_prompt,
        user_prompt,
        schema_name="contrastive_failure_pairs",
        json_schema=schema,
        reasoning_effort=reasoning_effort,
    )
