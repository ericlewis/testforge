"""Custom Hugging Face Dedicated Inference Endpoint handler for Herb decision models."""

from __future__ import annotations

import json
import os
import threading
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence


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


def _is_number(val: Any) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool)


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
    elif norm_kind == "noul" and isinstance(out.get("criteria"), Mapping):
        cleaned = {str(k): v for k, v in out["criteria"].items() if v is not None}
        if cleaned:
            out["criteria"] = cleaned
        else:
            out.pop("criteria", None)
    if out.get("question") is None and out.get("instructions") is None:
        out["question"] = ""
    return out


def _compute_usage(results: Sequence[Any]) -> dict[str, int]:
    total_input_tokens = sum(
        int(r["input_tokens"])
        for r in results
        if isinstance(r, Mapping) and _is_number(r.get("input_tokens"))
    )
    return {"input_tokens": max(0, total_input_tokens), "output_tokens": 0}


def _enrich_systemone_answer(ans: Any, spec: Any, *, strict: bool = False) -> Any:
    if not isinstance(ans, Mapping):
        return ans
    out = dict(ans)
    ans_type = _normalize_kind(out.get("type"))
    probs = out.get("probabilities")

    if ans_type == "noul":
        p_true: float | None = None
        if _is_number(out.get("noul")):
            p_true = float(out["noul"])
        elif isinstance(probs, Mapping) and _is_number(probs.get("true")):
            p_true = float(probs["true"])
        if p_true is not None:
            out["noul"] = p_true
        if strict:
            if p_true is None:
                raise ValueError("Model noul answer missing numeric probability.")
            return {"type": "noul", "noul": p_true}
        return out

    if ans_type == "choice":
        prob_map: dict[str, float] = (
            {str(k): float(v) for k, v in probs.items()} if isinstance(probs, Mapping) else {}
        )
        if "choice" in out and out["choice"] is not None:
            choice = str(out["choice"])
        elif prob_map:
            choice = max(prob_map, key=lambda k: prob_map[k])
        else:
            choice = ""
        if _is_number(out.get("confidence")):
            confidence = float(out["confidence"])
        elif prob_map:
            n_options = len(prob_map)
            p_best = max(prob_map.values())
            confidence = (
                1.0 if n_options <= 1 else max(0.0, (p_best - 1.0 / n_options) / (1.0 - 1.0 / n_options))
            )
        else:
            confidence = 0.0
        out["choice"] = choice
        out["confidence"] = confidence
        if prob_map:
            out["probabilities"] = prob_map
        if strict:
            return {
                "type": "choice",
                "choice": choice,
                "confidence": confidence,
                "probabilities": prob_map,
            }
        return out

    if ans_type == "score":
        criteria = spec.get("criteria", spec.get("levels")) if isinstance(spec, Mapping) else None
        if isinstance(out.get("legend"), Mapping):
            legend: dict[str, Any] = {str(k): v for k, v in out["legend"].items()}
        elif isinstance(criteria, Mapping):
            legend = {str(k): v for k, v in criteria.items()}
        elif isinstance(criteria, (list, tuple)):
            legend = {str(i): item for i, item in enumerate(criteria)}
        else:
            legend = {}

        bins_map = (
            probs.get("bins")
            if isinstance(probs, Mapping) and isinstance(probs.get("bins"), Mapping)
            else probs
        )
        prob_map_score: dict[str, float] = {}
        prob_vals: list[float] = []
        if isinstance(bins_map, Mapping) and bins_map:
            if isinstance(criteria, (list, tuple)):
                ordered_keys = [str(i) for i in range(len(criteria))]
                if all(k in bins_map for k in ordered_keys):
                    prob_map_score = {k: float(bins_map[k]) for k in ordered_keys}
                    prob_vals = [prob_map_score[k] for k in ordered_keys]
                else:
                    prob_map_score = {str(k): float(v) for k, v in bins_map.items()}
                    prob_vals = list(prob_map_score.values())
            elif isinstance(criteria, Mapping):
                ordered_keys = [str(k) for k in criteria.keys()]
                if all(k in bins_map for k in ordered_keys):
                    prob_map_score = {k: float(bins_map[k]) for k in ordered_keys}
                    prob_vals = [prob_map_score[k] for k in ordered_keys]
                else:
                    prob_map_score = {str(k): float(v) for k, v in bins_map.items()}
                    prob_vals = list(prob_map_score.values())
            else:
                prob_map_score = {str(k): float(v) for k, v in bins_map.items()}
                prob_vals = list(prob_map_score.values())

        if _is_number(out.get("expected")):
            expected_score = float(out["expected"])
        elif prob_vals:
            expected_score = float(sum(idx * p for idx, p in enumerate(prob_vals)))
        elif _is_number(out.get("score")):
            expected_score = float(out["score"])
        else:
            expected_score = float(str(out.get("score", 0.0)))

        if _is_number(out.get("confidence")):
            confidence = float(out["confidence"])
        elif prob_vals:
            n_options = len(prob_vals)
            if n_options <= 1:
                confidence = 1.0
            else:
                best_idx = max(range(n_options), key=lambda idx: prob_vals[idx])
                distance = sum(p * abs(level - best_idx) for level, p in enumerate(prob_vals))
                uniform_distance = (
                    sum(abs(level - (n_options - 1) / 2.0) for level in range(n_options)) / n_options
                )
                confidence = 1.0 if uniform_distance <= 0.0 else max(0.0, 1.0 - distance / uniform_distance)
        else:
            confidence = 0.0

        out["score"] = expected_score
        out["legend"] = legend
        out["confidence"] = confidence
        if prob_map_score:
            out["probabilities"] = prob_map_score
        if strict:
            return {
                "type": "score",
                "score": expected_score,
                "confidence": confidence,
                "legend": legend,
                "probabilities": prob_map_score,
            }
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

        dc: dict[str, Any] = {}
        try:
            model_path = Path(model_ref)
            dc_file = model_path / "decision_config.json"
            if model_path.is_dir() and dc_file.is_file():
                loaded_dc = json.loads(dc_file.read_text(encoding="utf-8"))
                if isinstance(loaded_dc, Mapping):
                    dc = dict(loaded_dc)
        except (OSError, ValueError):
            dc = {}

        dc_backbone = str(dc.get("backbone_id") or "").strip()
        if dc_backbone:
            backbone_id: str | None = dc_backbone
        elif "/" in model_ref and not model_ref.startswith("/"):
            backbone_id = model_ref
        else:
            backbone_id = None

        env_model_name = (os.environ.get("HERB_MODEL_NAME") or "").strip()
        if env_model_name:
            self.model_name = env_model_name
        elif backbone_id:
            self.model_name = backbone_id.rsplit("/", 1)[-1]
        else:
            self.model_name = "herb-150m"

        self.model_description = (
            (os.environ.get("HERB_MODEL_DESCRIPTION") or "").strip()
            or f"{self.model_name} typed decision model (noul, choice, score)."
        )
        self.model_release_date = (
            (os.environ.get("HERB_MODEL_RELEASE_DATE") or "").strip()
            or str(dc.get("release_date") or "").strip()
            or "2026-11-29"
        )

        self.model_entries: list[dict[str, str]] = [
            {
                "name": self.model_name,
                "description": self.model_description,
                "release_date": self.model_release_date,
            }
        ]
        seen_names: set[str] = {self.model_name}
        alias_candidates: list[str] = []
        if backbone_id:
            alias_candidates.append(backbone_id)
        alias_candidates.append("herb-latest")
        raw_aliases = os.environ.get("HERB_MODEL_ALIASES") or ""
        for part in raw_aliases.split(","):
            alias = part.strip()
            if alias:
                alias_candidates.append(alias)
        for alias in alias_candidates:
            if alias and alias not in seen_names:
                seen_names.add(alias)
                self.model_entries.append(
                    {
                        "name": alias,
                        "description": f"Alias for {self.model_name}.",
                        "release_date": self.model_release_date,
                    }
                )

        self.accepted_model_names: set[str] = set(seen_names)
        self.allow_any_model: bool = _env_flag("HERB_ALLOW_ANY_MODEL", False)

        raw_std_msl = (os.environ.get("HERB_STANDARD_MAX_SEQ_LEN") or "").strip()
        self.standard_max_seq_len: int | None = int(raw_std_msl) if raw_std_msl else None
        raw_long_msl = (os.environ.get("HERB_LONG_CONTEXT_MAX_SEQ_LEN") or "").strip()
        if raw_long_msl:
            self.long_context_max_seq_len: int | None = int(raw_long_msl)
        else:
            mpw = getattr(self.model, "max_position_window", None)
            self.long_context_max_seq_len = int(mpw) if isinstance(mpw, int) and not isinstance(mpw, bool) else None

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

    def list_models(self) -> dict[str, Any]:
        return {"models": [dict(entry) for entry in self.model_entries]}

    def systemone(
        self,
        payload: Mapping[str, Any],
        *,
        long_context: bool = False,
        danger_zone_images: bool = False,
    ) -> dict[str, Any]:
        if not isinstance(payload, Mapping):
            raise ValueError("System One request payload must be a JSON object.")

        req_model = str(payload.get("model") or "").strip()
        if not req_model:
            raise ValueError("`model` is required.")
        if not self.allow_any_model and req_model not in self.accepted_model_names:
            raise ValueError(
                f"Unknown model {req_model!r}. Available models: {sorted(self.accepted_model_names)}"
            )

        if payload.get("assets") is not None:
            raise ValueError(
                "Image assets require a vision-language model and are not supported by this text-only model."
            )

        if "state" not in payload or not isinstance(payload["state"], (str, Mapping, list)):
            raise ValueError("`state` is required and must be a string, object, or array.")

        questions = payload.get("questions")
        if not isinstance(questions, Mapping) or not questions:
            raise ValueError("`questions` must be a non-empty object mapping question names to specs.")

        qids = list(questions.keys())
        for qid in qids:
            spec = questions[qid]
            if isinstance(spec, Mapping) and _normalize_kind(spec.get("type")) == "box":
                raise ValueError(
                    "Box questions require a vision-language model and are not supported by this text-only model."
                )

        q_list = [_normalize_question_spec(questions[qid]) for qid in qids]
        batch_kwargs = self._batch_kwargs(payload)
        if "max_seq_len" not in batch_kwargs:
            if long_context and self.long_context_max_seq_len is not None:
                batch_kwargs["max_seq_len"] = self.long_context_max_seq_len
            elif not long_context and self.standard_max_seq_len is not None:
                batch_kwargs["max_seq_len"] = self.standard_max_seq_len

        results = self._call_model(self.model.ask_many, payload["state"], q_list, **batch_kwargs)
        return {
            "model": self.model_name,
            "answers": {
                str(qid): _enrich_systemone_answer(ans, questions[qid], strict=True)
                for qid, ans in zip(qids, results)
            },
            "usage": _compute_usage(results),
        }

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
        #    a) keyed dict {"state": ..., "questions": {qid: spec}} -> {"model": ..., "answers": {qid: result}, "usage": ...}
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
                    "model": self.model_name,
                    "answers": {
                        str(qid): _enrich_systemone_answer(ans, questions[qid], strict=False)
                        for qid, ans in zip(qids, results)
                    },
                    "usage": _compute_usage(results),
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
