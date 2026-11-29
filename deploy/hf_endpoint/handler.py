"""Custom Hugging Face Dedicated Inference Endpoint handler for Herb decision models."""

from __future__ import annotations

import os
import threading
from typing import Any, Callable, Mapping


def _env_flag(name: str, default: bool = False) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip().lower() in ("1", "true", "yes", "on")


def _resolve_dtype(torch_mod: Any, device: str) -> Any:
    raw = (os.environ.get("HERB_DTYPE") or "").strip().lower()
    if not raw:
        return torch_mod.bfloat16 if device == "cuda" else torch_mod.float32
    mapping = {
        "bf16": torch_mod.bfloat16,
        "bfloat16": torch_mod.bfloat16,
        "fp16": torch_mod.float16,
        "float16": torch_mod.float16,
        "fp32": torch_mod.float32,
        "float32": torch_mod.float32,
    }
    if raw not in mapping:
        raise ValueError(f"Unsupported HERB_DTYPE={raw!r}; expected bfloat16, float16, or float32.")
    return mapping[raw]


def _normalize_kind(kind: Any) -> str | None:
    if kind is None:
        return None
    norm = str(kind).strip().lower()
    if norm == "verify":
        return "noul"
    return norm


def _normalize_question_spec(spec: Any) -> Any:
    if not isinstance(spec, Mapping):
        return spec
    out = dict(spec)
    raw_kind = out.get("kind", out.get("type"))
    norm_kind = _normalize_kind(raw_kind)
    if "type" in out:
        out["type"] = norm_kind
    if "kind" in out:
        out["kind"] = norm_kind
    if norm_kind == "score" and "criteria" in out and "levels" not in out:
        out["levels"] = out["criteria"]
    elif norm_kind == "choice" and "criteria" in out and "options" not in out:
        out["options"] = out["criteria"]
    if out.get("question") is None and out.get("instructions") is None:
        out["question"] = ""
    return out


def _enrich_systemone_answer(ans: Any, spec: Any) -> Any:
    if not isinstance(ans, Mapping):
        return ans
    out = dict(ans)
    ans_type = _normalize_kind(out.get("type"))
    probs = out.get("probabilities")

    if ans_type == "noul":
        if "noul" not in out and isinstance(probs, Mapping) and "true" in probs:
            out["noul"] = float(probs["true"])
        return out

    if ans_type == "choice":
        if "confidence" not in out and isinstance(probs, Mapping) and probs:
            n_options = len(probs)
            p_best = max(float(v) for v in probs.values())
            out["confidence"] = (
                1.0 if n_options <= 1 else max(0.0, (p_best - 1.0 / n_options) / (1.0 - 1.0 / n_options))
            )
        return out

    if ans_type == "score":
        criteria = spec.get("criteria", spec.get("levels")) if isinstance(spec, Mapping) else None
        if "legend" not in out:
            if isinstance(criteria, Mapping):
                out["legend"] = {str(k): v for k, v in criteria.items()}
            elif isinstance(criteria, (list, tuple)):
                out["legend"] = {str(i): item for i, item in enumerate(criteria)}
        if "confidence" not in out and isinstance(probs, Mapping) and probs:
            bins_map = probs.get("bins") if isinstance(probs.get("bins"), Mapping) else probs
            if isinstance(bins_map, Mapping) and bins_map:
                if isinstance(criteria, (list, tuple)) and len(criteria) == len(bins_map):
                    ordered_keys = [str(i) for i in range(len(criteria))]
                    prob_vals = (
                        [float(bins_map[k]) for k in ordered_keys]
                        if all(k in bins_map for k in ordered_keys)
                        else [float(v) for v in bins_map.values()]
                    )
                elif isinstance(criteria, Mapping) and len(criteria) == len(bins_map):
                    ordered_keys = [str(k) for k in criteria.keys()]
                    prob_vals = (
                        [float(bins_map[k]) for k in ordered_keys]
                        if all(k in bins_map for k in ordered_keys)
                        else [float(v) for v in bins_map.values()]
                    )
                else:
                    prob_vals = [float(v) for v in bins_map.values()]
                n_options = len(prob_vals)
                if n_options <= 1:
                    out["confidence"] = 1.0
                else:
                    best_idx = max(range(n_options), key=lambda idx: prob_vals[idx])
                    distance = sum(p * abs(level - best_idx) for level, p in enumerate(prob_vals))
                    uniform_distance = sum(abs(level - (n_options - 1) / 2.0) for level in range(n_options)) / n_options
                    out["confidence"] = 1.0 if uniform_distance <= 0.0 else max(0.0, 1.0 - distance / uniform_distance)
        return out

    return out


def _merge_payload(data: Mapping[str, Any]) -> tuple[dict[str, Any], Any]:
    """Unwraps optional HF `{\"inputs\": ..., \"parameters\": {...}}` envelope without mutating `data`."""
    raw_inputs = data.get("inputs")
    raw_params = data.get("parameters")
    params: dict[str, Any] = dict(raw_params) if isinstance(raw_params, Mapping) else {}

    if isinstance(raw_inputs, list):
        return params, raw_inputs

    payload: dict[str, Any] = {}
    for k, v in data.items():
        if k not in ("inputs", "parameters"):
            payload[k] = v

    if isinstance(raw_inputs, Mapping):
        for k, v in raw_inputs.items():
            payload.setdefault(k, v)
    elif raw_inputs is not None and "state" not in payload:
        payload["state"] = raw_inputs

    # Explicit parameters override envelope fields
    for k, v in params.items():
        payload[k] = v

    return payload, raw_inputs


class EndpointHandler:
    """HF Inference Toolkit handler wrapping `HerbForDecisions` (`choose`, `verify`, `score`, `ask_many`, `decide_batch`)."""

    def __init__(self, path: str = "") -> None:
        import torch
        from transformers import AutoModelForMultipleChoice

        self._torch = torch
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        dtype = _resolve_dtype(torch, self.device)

        self.default_orders = max(1, int(os.environ.get("HERB_DEFAULT_ORDERS", "1")))
        default_overflow = (os.environ.get("HERB_ON_OVERFLOW") or "truncate").strip().lower()

        load_kwargs: dict[str, Any] = {
            "trust_remote_code": True,
            "dtype": dtype,
        }
        quantize = (os.environ.get("HERB_QUANTIZE") or "").strip()
        if quantize:
            load_kwargs["quantize"] = quantize
        quantize_compute = (os.environ.get("HERB_QUANTIZE_COMPUTE") or "").strip()
        if quantize_compute:
            load_kwargs["quantize_compute"] = quantize_compute
        max_seq_len = (os.environ.get("HERB_MAX_SEQ_LEN") or "").strip()
        if max_seq_len:
            load_kwargs["max_seq_len"] = int(max_seq_len)
        if default_overflow:
            load_kwargs["on_overflow"] = default_overflow

        model_ref = path or "ericlewis/herb-150m"
        self.model = AutoModelForMultipleChoice.from_pretrained(model_ref, **load_kwargs).to(self.device).eval()

        self._compile_enabled = _env_flag("HERB_COMPILE", False)
        self._compile_lock = threading.Lock()
        if self._compile_enabled:
            compile_mode = (os.environ.get("HERB_COMPILE_MODE") or "reduce-overhead").strip()
            self.model.compile(mode=compile_mode)
            if _env_flag("HERB_COMPILE_WARMUP", True):
                with self._compile_lock:
                    self._mark_cudagraph_step()
                    self.model.verify("warmup", "warmup?", calibrate=False)

    def _mark_cudagraph_step(self) -> None:
        compiler = getattr(self._torch, "compiler", None)
        mark = getattr(compiler, "cudagraph_mark_step_begin", None)
        if callable(mark):
            mark()

    def _call_model(self, fn: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
        if self._compile_enabled:
            with self._compile_lock:
                self._mark_cudagraph_step()
                return fn(*args, **kwargs)
        return fn(*args, **kwargs)

    def _common_kwargs(self, payload: Mapping[str, Any], *, include_orders: bool = True) -> dict[str, Any]:
        kwargs: dict[str, Any] = {}
        if include_orders:
            kwargs["orders"] = int(payload.get("orders", self.default_orders))
        for key in ("max_seq_len", "on_overflow", "warn_on_truncate", "parse_json_state", "calibrate"):
            if key in payload and payload[key] is not None:
                kwargs[key] = payload[key]
        return kwargs

    def _batch_kwargs(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        kwargs = self._common_kwargs(payload, include_orders=True)
        for key in ("batch_size", "max_batch_tokens"):
            if key in payload and payload[key] is not None:
                kwargs[key] = int(payload[key])
        return kwargs

    def __call__(self, data: dict[str, Any]) -> dict[str, Any] | list[dict[str, Any]]:
        if not isinstance(data, Mapping):
            raise ValueError(
                "Request payload must be a JSON object containing `question` (single), "
                "`questions` (shared-state list or keyed dict), or `requests` (heterogeneous batch)."
            )

        payload, raw_inputs = _merge_payload(data)

        # 1. Heterogeneous batch: {"requests": [...]} or {"inputs": [{...}, ...]}
        if "requests" in data or "requests" in payload or (
            isinstance(raw_inputs, list) and all(isinstance(item, Mapping) for item in raw_inputs)
        ):
            requests = payload.get("requests", raw_inputs)
            if not isinstance(requests, list) or not all(isinstance(r, Mapping) for r in requests):
                raise ValueError("`requests` (or list `inputs`) must be a list of decision request objects.")
            return self._call_model(self.model.decide_batch, list(requests), **self._batch_kwargs(payload))

        # 2. Shared-state multi-question batch:
        #    a) keyed dict {"state": ..., "questions": {qid: spec}} -> {"answers": {qid: result}}
        #    b) list {"state": ..., "questions": [...]} -> list[result]
        if "questions" in payload:
            questions = payload.get("questions")
            if isinstance(questions, Mapping):
                qids = list(questions.keys())
                q_list = [_normalize_question_spec(questions[qid]) for qid in qids]
                results = self._call_model(
                    self.model.ask_many, payload.get("state"), q_list, **self._batch_kwargs(payload)
                )
                return {
                    "answers": {
                        str(qid): _enrich_systemone_answer(ans, questions[qid])
                        for qid, ans in zip(qids, results)
                    }
                }
            if isinstance(questions, list):
                q_list = [_normalize_question_spec(q) for q in questions]
                return self._call_model(
                    self.model.ask_many, payload.get("state"), q_list, **self._batch_kwargs(payload)
                )
            raise ValueError("`questions` must be a dict `{qid: spec}` or a list of question strings/objects.")

        # 3. Single decision: choose / verify (noul) / score
        question = payload.get("question", payload.get("instructions"))
        if question is None:
            raise ValueError(
                "Invalid payload: provide `question` (single decision), `questions` (ask_many / predict), "
                "or `requests` (decide_batch). Also supports HF `{\"inputs\": ..., \"parameters\": ...}`."
            )

        options = payload.get("options", payload.get("criteria"))
        levels = payload.get("levels")
        kind = _normalize_kind(payload.get("kind", payload.get("type")))

        return self._call_model(
            self.model.decide,
            payload.get("state"),
            question,
            options=options,
            levels=levels,
            kind=kind,
            **self._common_kwargs(payload, include_orders=True),
        )
