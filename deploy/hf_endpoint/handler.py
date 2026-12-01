"""Custom Hugging Face Dedicated Inference Endpoint handler for Herb decision models."""

from __future__ import annotations

import base64
import binascii
import io
import json
import os
import re
import threading
import wave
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


def _strip_data_uri(raw: str) -> str:
    s = raw.strip()
    if s.lower().startswith("data:"):
        comma = s.find(",")
        if comma == -1 or ";base64" not in s[:comma].lower():
            raise ValueError("Invalid data URI: expected 'data:<mime>;base64,<payload>'.")
        return s[comma + 1 :]
    return s


def _b64decode_bytes(raw_str: str, *, label: str) -> bytes:
    cleaned = "".join(_strip_data_uri(raw_str).split())
    if not cleaned:
        raise ValueError(f"Empty base64 payload for {label}.")
    try:
        decoded = base64.b64decode(cleaned, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise ValueError(f"Invalid base64 payload for {label}: {exc}") from exc
    if not decoded:
        raise ValueError(f"Decoded empty bytes for {label}.")
    return decoded


def _decode_image_input(
    item: Any,
    *,
    multipart_files: Mapping[str, bytes] | None = None,
    label: str = "image",
) -> bytes:
    if isinstance(item, (bytes, bytearray)):
        raw = bytes(item)
        if not raw:
            raise ValueError(f"Empty bytes for {label}.")
        return raw
    if isinstance(item, str):
        return _b64decode_bytes(item, label=label)
    if isinstance(item, Mapping):
        if item.get("part") is not None:
            part_name = str(item["part"]).strip()
            if not part_name:
                raise ValueError(f"Empty multipart part name for {label}.")
            if not multipart_files or part_name not in multipart_files:
                raise ValueError(f"Missing multipart file part {part_name!r} for {label}.")
            raw = multipart_files[part_name]
            if not raw:
                raise ValueError(f"Empty multipart file part {part_name!r} for {label}.")
            return bytes(raw)
        for key in ("data_base64", "base64", "b64"):
            if item.get(key) is not None:
                if not isinstance(item[key], str):
                    raise ValueError(f"Field {key!r} for {label} must be a base64 string.")
                return _b64decode_bytes(item[key], label=label)
        if item.get("bytes") is not None:
            raw_b = item["bytes"]
            if not isinstance(raw_b, (bytes, bytearray)) or not raw_b:
                raise ValueError(f"Field 'bytes' for {label} must be non-empty bytes.")
            return bytes(raw_b)
        raise ValueError(f"Image asset {label} must provide 'data_base64' or 'part'.")
    raise ValueError(f"Unsupported image input type for {label}: {type(item).__name__}.")


def _decode_audio_bytes(raw: bytes) -> dict[str, Any]:
    if not raw:
        raise ValueError("Invalid or unsupported audio payload: empty audio bytes.")
    import numpy as np

    sf_err: Exception | None = None
    try:
        import soundfile as sf  # type: ignore

        wav, sr = sf.read(io.BytesIO(raw), dtype="float32", always_2d=False)
        arr = np.asarray(wav, dtype=np.float32)
        if arr.ndim > 1:
            arr = arr.mean(axis=-1)
        if arr.size == 0:
            raise ValueError("decoded empty audio stream")
        return {"array": np.ascontiguousarray(arr, dtype=np.float32), "sampling_rate": int(sr)}
    except Exception as exc:
        sf_err = exc

    try:
        with wave.open(io.BytesIO(raw), "rb") as wf:
            sr = int(wf.getframerate())
            n_ch = int(wf.getnchannels())
            sw = int(wf.getsampwidth())
            frames = wf.readframes(wf.getnframes())
        if sr <= 0 or n_ch <= 0 or not frames:
            raise ValueError("empty or malformed WAV header")
        if sw == 1:
            arr = (np.frombuffer(frames, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
        elif sw == 2:
            arr = np.frombuffer(frames, dtype=np.int16).astype(np.float32) / 32768.0
        elif sw == 4:
            arr = np.frombuffer(frames, dtype=np.int32).astype(np.float32) / 2147483648.0
        else:
            raise ValueError(f"unsupported WAV sample width {sw}")
        if n_ch > 1:
            arr = arr.reshape(-1, n_ch).mean(axis=-1)
        if arr.size == 0:
            raise ValueError("decoded empty WAV stream")
        return {"array": np.ascontiguousarray(arr, dtype=np.float32), "sampling_rate": sr}
    except Exception as wav_exc:
        detail = f"{wav_exc}" if sf_err is None else f"{sf_err}; wave fallback: {wav_exc}"
        raise ValueError(f"Invalid or unsupported audio payload: {detail}") from wav_exc


def _decode_audio_input(
    item: Any,
    *,
    default_sr: int = 16000,
    multipart_files: Mapping[str, bytes] | None = None,
    label: str = "audio",
) -> dict[str, Any]:
    if isinstance(item, (bytes, bytearray)):
        return _decode_audio_bytes(bytes(item))
    if isinstance(item, str):
        return _decode_audio_bytes(_b64decode_bytes(item, label=label))
    if isinstance(item, Mapping):
        if "array" in item and item["array"] is not None:
            import numpy as np

            arr = np.asarray(item["array"], dtype=np.float32)
            if arr.ndim > 1:
                arr = arr.mean(axis=-1)
            if arr.size == 0:
                raise ValueError(f"Empty audio array for {label}.")
            sr = int(item.get("sampling_rate") or default_sr)
            return {"array": np.ascontiguousarray(arr, dtype=np.float32), "sampling_rate": sr}
        if item.get("part") is not None:
            part_name = str(item["part"]).strip()
            if not part_name:
                raise ValueError(f"Empty multipart part name for {label}.")
            if not multipart_files or part_name not in multipart_files:
                raise ValueError(f"Missing multipart file part {part_name!r} for {label}.")
            return _decode_audio_bytes(bytes(multipart_files[part_name]))
        for key in ("data_base64", "base64", "b64"):
            if item.get(key) is not None:
                if not isinstance(item[key], str):
                    raise ValueError(f"Field {key!r} for {label} must be a base64 string.")
                return _decode_audio_bytes(_b64decode_bytes(item[key], label=label))
        if item.get("bytes") is not None:
            raw_b = item["bytes"]
            if not isinstance(raw_b, (bytes, bytearray)) or not raw_b:
                raise ValueError(f"Field 'bytes' for {label} must be non-empty bytes.")
            return _decode_audio_bytes(bytes(raw_b))
        raise ValueError(f"Audio asset {label} must provide 'data_base64', 'part', or 'array'.")
    raise ValueError(f"Unsupported audio input type for {label}: {type(item).__name__}.")


def _is_media_runtime_error(exc: Exception) -> bool:
    if isinstance(exc, OSError):
        return True
    name = type(exc).__name__.lower()
    msg = str(exc).lower()
    return "image" in name or "soundfile" in name or "cannot identify image" in msg


_BACKTICK_REF_RE = re.compile(r"`([^`\n]+)`")


def _compile_asset_patterns(keys: Sequence[str]) -> dict[str, re.Pattern[str]]:
    return {k: re.compile(rf"(?<!\w){re.escape(k)}(?!\w)") for k in keys if k}


def _find_referenced_asset_keys(
    obj: Any,
    keys: Sequence[str],
    patterns: Mapping[str, re.Pattern[str]],
) -> list[str]:
    if not keys:
        return []
    found: list[str] = []
    seen: set[str] = set()

    def _walk(val: Any) -> None:
        if isinstance(val, str):
            for k in keys:
                if k in seen:
                    continue
                pat = patterns.get(k)
                if val == k or (pat is not None and pat.search(val)):
                    seen.add(k)
                    found.append(k)
        elif isinstance(val, Mapping):
            for v in val.values():
                _walk(v)
        elif isinstance(val, (list, tuple)):
            for item in val:
                _walk(item)

    _walk(obj)
    return found


def _map_state_paths_to_asset_keys(
    state: Any,
    keys: Sequence[str],
    patterns: Mapping[str, re.Pattern[str]],
) -> dict[str, list[str]]:
    if not keys:
        return {}
    path_map: dict[str, list[str]] = {}

    def _walk(val: Any, path: str) -> list[str]:
        if isinstance(val, str):
            hits = _find_referenced_asset_keys(val, keys, patterns)
            if path and hits:
                path_map[path] = hits
            return hits
        if isinstance(val, Mapping):
            merged: list[str] = []
            seen: set[str] = set()
            for k, v in val.items():
                sub_path = f"{path}.{k}" if path else str(k)
                for h in _walk(v, sub_path):
                    if h not in seen:
                        seen.add(h)
                        merged.append(h)
            if path and merged:
                path_map[path] = merged
            return merged
        if isinstance(val, (list, tuple)):
            merged = []
            seen = set()
            for idx, item in enumerate(val):
                sub_path = f"{path}.{idx}" if path else str(idx)
                for h in _walk(item, sub_path):
                    if h not in seen:
                        seen.add(h)
                        merged.append(h)
            if path and merged:
                path_map[path] = merged
            return merged
        return []

    _walk(state, "")
    return path_map


def _extract_backtick_paths(obj: Any) -> list[str]:
    out: list[str] = []
    seen: set[str] = set()

    def _walk(val: Any) -> None:
        if isinstance(val, str):
            for m in _BACKTICK_REF_RE.finditer(val):
                ref = m.group(1).strip()
                if ref and ref not in seen:
                    seen.add(ref)
                    out.append(ref)
        elif isinstance(val, Mapping):
            for v in val.values():
                _walk(v)
        elif isinstance(val, (list, tuple)):
            for item in val:
                _walk(item)

    _walk(obj)
    return out


def _replace_asset_placeholders(
    obj: Any,
    replacements: Mapping[str, str],
    patterns: Mapping[str, re.Pattern[str]],
) -> Any:
    if not replacements:
        return obj
    ordered_keys = sorted(replacements.keys(), key=len, reverse=True)

    def _walk(val: Any) -> Any:
        if isinstance(val, str):
            if val in replacements:
                return replacements[val]
            out = val
            for k in ordered_keys:
                pat = patterns.get(k)
                if pat is not None and k in out:
                    out = pat.sub(lambda _m, rep=replacements[k]: rep, out)
            return out
        if isinstance(val, Mapping):
            return {k: _walk(v) for k, v in val.items()}
        if isinstance(val, list):
            return [_walk(item) for item in val]
        if isinstance(val, tuple):
            return tuple(_walk(item) for item in val)
        return val

    return _walk(obj)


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


def _normalize_model_result(ans: Any, *, inferred_type: str | None = None) -> Any:
    """Normalizes `HerbMultimodalForDecisions` outputs (missing `type`, `verdict` vs `value`) to Herb API parity."""
    if not isinstance(ans, Mapping):
        return ans
    out = dict(ans)
    ans_type = _normalize_kind(out.get("type")) or _normalize_kind(inferred_type)
    if ans_type is None:
        if "choice" in out:
            ans_type = "choice"
        elif "expected" in out:
            ans_type = "score"
        elif "verdict" in out or "value" in out or "noul" in out:
            ans_type = "noul"
        elif "top" in out and "left" in out and "bottom" in out and "right" in out:
            ans_type = "box"

    if ans_type is not None:
        out["type"] = ans_type

    if ans_type == "noul":
        probs = out.get("probabilities")
        if "value" not in out and "verdict" in out:
            out["value"] = bool(out["verdict"])
        if "noul" not in out:
            if isinstance(probs, Mapping) and _is_number(probs.get("true")):
                out["noul"] = float(probs["true"])
            elif _is_number(out.get("score")):
                out["noul"] = float(out["score"])
        if "value" not in out and _is_number(out.get("noul")):
            out["value"] = float(out["noul"]) >= 0.5
    return out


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

    if ans_type == "box" or isinstance(out.get("box"), Mapping) or (
        "top" in out and "left" in out and "bottom" in out and "right" in out
    ):
        raw_box = out.get("box") if isinstance(out.get("box"), Mapping) else out
        box_coords = {
            "top": float(raw_box["top"]),
            "bottom": float(raw_box["bottom"]),
            "left": float(raw_box["left"]),
            "right": float(raw_box["right"]),
        }
        conf_val = float(out["confidence"]) if _is_number(out.get("confidence")) else None
        box_ans: dict[str, Any] = {
            "type": "box",
            "box": box_coords,
            "confidence": conf_val,
        }
        return box_ans if strict else {**out, **box_ans}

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
    """HF Inference Toolkit handler wrapping Herb decision models (text, vision, audio, box)."""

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

        self.supports_vision: bool = getattr(self.model, "vision_encoder", None) is not None
        self.supports_audio: bool = getattr(self.model, "audio_encoder", None) is not None
        self.supports_box: bool = getattr(self.model, "box_head", None) is not None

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
        elif self.supports_vision:
            self.model_name = "herb-omni" if self.supports_audio else "herb-240m-vl"
        elif backbone_id:
            self.model_name = backbone_id.rsplit("/", 1)[-1]
        else:
            self.model_name = "herb-150m"

        q_types_desc = "noul, choice, score, box" if self.supports_box else "noul, choice, score"
        default_desc = (
            f"{self.model_name} multimodal decision model (text, vision, audio; {q_types_desc})."
            if self.supports_audio
            else (
                f"{self.model_name} vision-language decision model (text, vision; {q_types_desc})."
                if self.supports_vision
                else f"{self.model_name} typed decision model ({q_types_desc})."
            )
        )
        self.model_description = (os.environ.get("HERB_MODEL_DESCRIPTION") or "").strip() or default_desc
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
        if backbone_id and (not self.supports_vision or backbone_id.rsplit("/", 1)[-1] == self.model_name):
            alias_candidates.append(backbone_id)
        if self.supports_audio:
            alias_candidates.append("herb-omni-340m")
            alias_candidates.append("herb-omni-latest")
        elif self.supports_vision:
            alias_candidates.append("herb-vl-latest")
        else:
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

        # Silent drop-in compatibility aliases accepted on /v1/systemone without polluting /v1/models.
        self.accepted_model_names: set[str] = set(seen_names) | {"jev-latest", "jev"}
        if self.supports_vision or self.supports_audio:
            self.accepted_model_names |= {"herb-latest", "herb-150m"}
        self.allow_any_model: bool = _env_flag("HERB_ALLOW_ANY_MODEL", False)

        raw_std_msl = (os.environ.get("HERB_STANDARD_MAX_SEQ_LEN") or "").strip()
        self.standard_max_seq_len: int | None = int(raw_std_msl) if raw_std_msl else None
        raw_long_msl = (os.environ.get("HERB_LONG_CONTEXT_MAX_SEQ_LEN") or "").strip()
        if raw_long_msl:
            self.long_context_max_seq_len: int | None = int(raw_long_msl)
        else:
            mpw = getattr(self.model, "max_position_window", None)
            self.long_context_max_seq_len = int(mpw) if isinstance(mpw, int) and not isinstance(mpw, bool) else None

        self._compile_enabled = _env_flag("HERB_COMPILE", False) and callable(getattr(self.model, "compile", None))
        self._compile_lock = threading.Lock()
        if self._compile_enabled:
            compile_mode = (os.environ.get("HERB_COMPILE_MODE") or "reduce-overhead").strip()
            self.model.compile(mode=compile_mode)
            if _env_flag("HERB_COMPILE_WARMUP", True) and callable(getattr(self.model, "verify", None)):
                with self._compile_lock:
                    self._mark_cudagraph_step()
                    self.model.verify("warmup", "warmup?", calibrate=False)

    def _mark_cudagraph_step(self) -> None:
        compiler = getattr(self._torch, "compiler", None)
        mark = getattr(compiler, "cudagraph_mark_step_begin", None)
        if callable(mark):
            mark()

    def _call_model(self, fn: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
        try:
            if self._compile_enabled:
                with self._compile_lock:
                    self._mark_cudagraph_step()
                    return fn(*args, **kwargs)
            return fn(*args, **kwargs)
        except ValueError:
            raise
        except Exception as exc:
            if _is_media_runtime_error(exc):
                raise ValueError(f"Invalid media payload: {exc}") from exc
            raise

    def _extract_named_assets(
        self,
        payload: Mapping[str, Any],
        *,
        multipart_files: Mapping[str, bytes] | None = None,
    ) -> tuple[dict[str, bytes], dict[str, dict[str, Any]]]:
        image_assets: dict[str, bytes] = {}
        audio_assets: dict[str, dict[str, Any]] = {}
        default_sr = int(payload.get("sampling_rate") or 16000)

        assets = payload.get("assets")
        if assets is not None:
            if not isinstance(assets, Mapping):
                raise ValueError("`assets` must be a JSON object mapping asset names to asset specs.")
            for raw_name, spec in assets.items():
                name = str(raw_name)
                if not isinstance(spec, Mapping):
                    raise ValueError(f"Asset {name!r} must be an object.")
                atype = str(spec.get("type") or "").strip().lower()
                if atype == "image":
                    if not self.supports_vision:
                        raise ValueError(
                            "Image assets require a vision-language model and are not supported by this text-only model."
                        )
                    image_assets[name] = _decode_image_input(
                        spec, multipart_files=multipart_files, label=f"assets.{name}"
                    )
                elif atype == "audio":
                    if not self.supports_audio:
                        raise ValueError(
                            "Audio assets require an audio-capable model (e.g. herb-omni) and are not supported by this model."
                        )
                    asset_sr = int(spec.get("sampling_rate") or default_sr)
                    audio_assets[name] = _decode_audio_input(
                        spec,
                        default_sr=asset_sr,
                        multipart_files=multipart_files,
                        label=f"assets.{name}",
                    )
                else:
                    raise ValueError(f"Unsupported asset type {atype!r} for asset {name!r}; expected 'image' or 'audio'.")
        return image_assets, audio_assets

    def _extract_media_kwargs(
        self,
        payload: Mapping[str, Any],
        *,
        multipart_files: Mapping[str, bytes] | None = None,
        named_assets: tuple[dict[str, bytes], dict[str, dict[str, Any]]] | None = None,
    ) -> dict[str, Any]:
        image_assets, audio_assets = (
            named_assets
            if named_assets is not None
            else self._extract_named_assets(payload, multipart_files=multipart_files)
        )
        decoded_images: list[bytes] = list(image_assets.values())
        decoded_audio: list[dict[str, Any]] = list(audio_assets.values())
        default_sr = int(payload.get("sampling_rate") or 16000)

        if payload.get("images") is not None:
            if not self.supports_vision:
                raise ValueError(
                    "Image assets require a vision-language model and are not supported by this text-only model."
                )
            raw_imgs = payload["images"]
            seq = raw_imgs if isinstance(raw_imgs, (list, tuple)) else [raw_imgs]
            for idx, item in enumerate(seq):
                decoded_images.append(
                    _decode_image_input(item, multipart_files=multipart_files, label=f"images[{idx}]")
                )
        if payload.get("image") is not None:
            if not self.supports_vision:
                raise ValueError(
                    "Image assets require a vision-language model and are not supported by this text-only model."
                )
            decoded_images.append(
                _decode_image_input(payload["image"], multipart_files=multipart_files, label="image")
            )

        if payload.get("audio") is not None:
            if not self.supports_audio:
                raise ValueError(
                    "Audio assets require an audio-capable model (e.g. herb-omni) and are not supported by this model."
                )
            raw_aud = payload["audio"]
            seq = raw_aud if isinstance(raw_aud, (list, tuple)) else [raw_aud]
            for idx, item in enumerate(seq):
                decoded_audio.append(
                    _decode_audio_input(
                        item,
                        default_sr=default_sr,
                        multipart_files=multipart_files,
                        label=f"audio[{idx}]",
                    )
                )

        out: dict[str, Any] = {}
        if decoded_images:
            out["images"] = decoded_images
        if decoded_audio:
            out["audio"] = decoded_audio[0] if len(decoded_audio) == 1 else decoded_audio
        if payload.get("sampling_rate") is not None:
            out["sampling_rate"] = default_sr
        if payload.get("high_res") is not None:
            out["high_res"] = bool(payload["high_res"])
        if payload.get("max_patches") is not None:
            out["max_patches"] = int(payload["max_patches"])
        return out

    def _common_kwargs(
        self,
        payload: Mapping[str, Any],
        *,
        include_orders: bool = True,
        multipart_files: Mapping[str, bytes] | None = None,
        named_assets: tuple[dict[str, bytes], dict[str, dict[str, Any]]] | None = None,
    ) -> dict[str, Any]:
        kwargs: dict[str, Any] = {}
        if include_orders:
            kwargs["orders"] = int(payload.get("orders", self.default_orders))
        for key in ("max_seq_len", "on_overflow", "warn_on_truncate", "parse_json_state", "calibrate"):
            if key in payload and payload[key] is not None:
                kwargs[key] = payload[key]
        kwargs.update(
            self._extract_media_kwargs(payload, multipart_files=multipart_files, named_assets=named_assets)
        )
        return kwargs

    def _batch_kwargs(
        self,
        payload: Mapping[str, Any],
        *,
        multipart_files: Mapping[str, bytes] | None = None,
        named_assets: tuple[dict[str, bytes], dict[str, dict[str, Any]]] | None = None,
    ) -> dict[str, Any]:
        kwargs = self._common_kwargs(
            payload, include_orders=True, multipart_files=multipart_files, named_assets=named_assets
        )
        for key in ("batch_size", "max_batch_tokens"):
            if key in payload and payload[key] is not None:
                kwargs[key] = int(payload[key])
        return kwargs

    def list_models(self) -> dict[str, Any]:
        return {"models": [dict(entry) for entry in self.model_entries]}

    def health_info(self) -> dict[str, Any]:
        return {
            "status": "ok",
            "device": self.device,
            "model": self.model_name,
            "capabilities": {
                "vision": self.supports_vision,
                "audio": self.supports_audio,
                "box": self.supports_box,
            },
        }

    def systemone(
        self,
        payload: Mapping[str, Any],
        *,
        long_context: bool = False,
        danger_zone_images: bool = False,
        multipart_files: Mapping[str, bytes] | None = None,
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

        if "state" not in payload or not isinstance(payload["state"], (str, Mapping, list)):
            raise ValueError("`state` is required and must be a string, object, or array.")

        questions = payload.get("questions")
        if not isinstance(questions, Mapping) or not questions:
            raise ValueError("`questions` must be a non-empty object mapping question names to specs.")

        image_assets, audio_assets = self._extract_named_assets(payload, multipart_files=multipart_files)
        batch_kwargs = self._batch_kwargs(
            payload, multipart_files=multipart_files, named_assets=(image_assets, audio_assets)
        )

        qids = list(questions.keys())
        box_qids: list[Any] = []
        other_qids: list[Any] = []
        for qid in qids:
            spec = questions[qid]
            if isinstance(spec, Mapping) and _normalize_kind(spec.get("type")) == "box":
                if not self.supports_box:
                    raise ValueError(
                        "Box questions require a vision-language model with a box head and are not supported by this model."
                    )
                box_qids.append(qid)
            else:
                other_qids.append(qid)

        if box_qids and "images" not in batch_kwargs:
            raise ValueError("Box questions require at least one image asset.")

        if "max_seq_len" not in batch_kwargs:
            if long_context and self.long_context_max_seq_len is not None:
                batch_kwargs["max_seq_len"] = self.long_context_max_seq_len
            elif not long_context and self.standard_max_seq_len is not None:
                batch_kwargs["max_seq_len"] = self.standard_max_seq_len

        img_keys = list(image_assets.keys())
        aud_keys = list(audio_assets.keys())
        all_asset_keys = img_keys + aud_keys
        asset_patterns = _compile_asset_patterns(all_asset_keys)

        state_val = payload["state"]
        state_img_keys = _find_referenced_asset_keys(state_val, img_keys, asset_patterns)
        state_aud_keys = _find_referenced_asset_keys(state_val, aud_keys, asset_patterns)
        state_path_to_img_keys = _map_state_paths_to_asset_keys(state_val, img_keys, asset_patterns)
        leaf_to_img_paths: dict[str, list[str]] = {}
        for path in state_path_to_img_keys:
            leaf = path.rsplit(".", 1)[-1]
            leaf_to_img_paths.setdefault(leaf, []).append(path)

        q_ref_imgs: dict[Any, list[str]] = {}
        q_ref_auds: dict[Any, list[str]] = {}
        any_referenced_imgs: set[str] = set(state_img_keys)
        any_referenced_auds: set[str] = set(state_aud_keys)
        for qid in qids:
            q_spec = questions[qid]
            ri = _find_referenced_asset_keys(q_spec, img_keys, asset_patterns)
            ra = _find_referenced_asset_keys(q_spec, aud_keys, asset_patterns)
            q_ref_imgs[qid] = ri
            q_ref_auds[qid] = ra
            any_referenced_imgs.update(ri)
            any_referenced_auds.update(ra)

        # Unreferenced assets (e.g. callers who attach assets without placeholder strings) remain shared.
        shared_img_keys = list(state_img_keys) + [k for k in img_keys if k not in any_referenced_imgs]
        shared_aud_keys = list(state_aud_keys) + [k for k in aud_keys if k not in any_referenced_auds]

        # Replace raw opaque placeholder strings with crisp tokens so UUID keys do not pollute text context.
        replacements: dict[str, str] = {}
        for idx, k in enumerate(img_keys, start=1):
            replacements[k] = "[image]" if len(img_keys) == 1 else f"[image {idx}]"
        for idx, k in enumerate(aud_keys, start=1):
            replacements[k] = "[audio]" if len(aud_keys) == 1 else f"[audio {idx}]"

        cleaned_state = _replace_asset_placeholders(state_val, replacements, asset_patterns)

        raw_results_by_qid: dict[Any, Any] = {}
        all_results: list[Any] = []

        if other_qids:
            # Group non-box questions by their effective (image_keys, audio_keys) so shared-state questions
            # stay batched in one `ask_many` call while question-local assets stay scoped to their question.
            grouped_qids: dict[tuple[tuple[str, ...], tuple[str, ...]], list[Any]] = {}
            for qid in other_qids:
                eff_imgs = list(dict.fromkeys(shared_img_keys + q_ref_imgs[qid]))
                eff_auds = list(dict.fromkeys(shared_aud_keys + q_ref_auds[qid]))
                grouped_qids.setdefault((tuple(eff_imgs), tuple(eff_auds)), []).append(qid)

            for (eff_img_keys, eff_aud_keys), group_qids in grouped_qids.items():
                group_kwargs = dict(batch_kwargs)
                if image_assets:
                    if eff_img_keys:
                        group_kwargs["images"] = [image_assets[k] for k in eff_img_keys]
                    else:
                        group_kwargs.pop("images", None)
                if audio_assets:
                    if eff_aud_keys:
                        aud_vals = [audio_assets[k] for k in eff_aud_keys]
                        group_kwargs["audio"] = aud_vals[0] if len(aud_vals) == 1 else aud_vals
                    else:
                        group_kwargs.pop("audio", None)

                q_list = [
                    _normalize_question_spec(_replace_asset_placeholders(questions[qid], replacements, asset_patterns))
                    for qid in group_qids
                ]
                other_results = self._call_model(self.model.ask_many, cleaned_state, q_list, **group_kwargs)
                for qid, q_spec, ans in zip(group_qids, q_list, other_results):
                    q_t = q_spec.get("type") if isinstance(q_spec, Mapping) else "noul"
                    norm_ans = _normalize_model_result(ans, inferred_type=q_t)
                    raw_results_by_qid[qid] = norm_ans
                    all_results.append(norm_ans)

        if box_qids:
            base_box_kwargs: dict[str, Any] = {}
            if "high_res" in batch_kwargs:
                base_box_kwargs["high_res"] = batch_kwargs["high_res"]
            elif "max_patches" not in batch_kwargs:
                # Standard TypeSafe Box requests do not pass high_res; default to @512 for peak grounding accuracy.
                base_box_kwargs["high_res"] = True
            if "max_patches" in batch_kwargs:
                base_box_kwargs["max_patches"] = batch_kwargs["max_patches"]

            for qid in box_qids:
                spec = questions[qid]
                raw_instr = spec.get("instructions") if isinstance(spec, Mapping) else ""
                target_img_key: str | None = None
                if image_assets:
                    direct_hits = _find_referenced_asset_keys(raw_instr, img_keys, asset_patterns)
                    state_img_set = set(state_img_keys)
                    instr_str = raw_instr if isinstance(raw_instr, str) else json.dumps(raw_instr, ensure_ascii=False)
                    # 1. If instructions reference a key also in `state` (multi-scene selection), pick it.
                    state_direct_hits = [k for k in direct_hits if k in state_img_set]
                    if state_direct_hits:
                        target_img_key = state_direct_hits[0]
                    else:
                        # 2. If instructions explicitly target a question-local canvas via preposition
                        #    (e.g. "the dog in 77b0d4a1-poster" or "project onto <jev_ph>"), honor it.
                        for k in direct_hits:
                            if re.search(
                                rf"\b(?:in|inside|within|on|onto|across)\s+[`\"'<]*{re.escape(k)}(?![A-Za-z0-9_-])",
                                instr_str,
                                flags=re.IGNORECASE,
                            ):
                                target_img_key = k
                                break
                    if target_img_key is None:
                        # 3. Check backtick state-path references (e.g. "Locate cat in `photo`").
                        for ref in _extract_backtick_paths(raw_instr):
                            if ref in state_path_to_img_keys:
                                target_img_key = state_path_to_img_keys[ref][0]
                                break
                            matches = leaf_to_img_paths.get(ref, [])
                            if len(matches) == 1:
                                target_img_key = state_path_to_img_keys[matches[0]][0]
                                break
                    # 4. Preserve `state` scene image when `instructions` only references a distinct visual exemplar
                    #    (e.g. `state: "<shelf_liquids>"`, `instructions: "Where is <water_molecule>?"`).
                    if target_img_key is None:
                        if state_img_keys:
                            target_img_key = state_img_keys[0]
                        elif direct_hits:
                            target_img_key = direct_hits[0]
                        elif shared_img_keys:
                            target_img_key = shared_img_keys[0]
                        else:
                            target_img_key = img_keys[0]
                    target_images = [image_assets[target_img_key]]
                else:
                    target_images = [batch_kwargs["images"][0]]

                cleaned_instr = _replace_asset_placeholders(raw_instr, replacements, asset_patterns)
                box_kwargs = {**base_box_kwargs, "images": target_images}
                ans = self._call_model(self.model.box, cleaned_state, cleaned_instr or "", **box_kwargs)
                norm_ans = _normalize_model_result(ans, inferred_type="box")
                raw_results_by_qid[qid] = norm_ans
                all_results.append(norm_ans)

        return {
            "model": self.model_name,
            "answers": {
                str(qid): _enrich_systemone_answer(raw_results_by_qid[qid], questions[qid], strict=True)
                for qid in qids
            },
            "usage": _compute_usage(all_results),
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
            normalized_requests: list[dict[str, Any]] = []
            for req in requests:
                req_copy = dict(req)
                media_kw = self._extract_media_kwargs(req_copy)
                req_copy.pop("assets", None)
                req_copy.pop("image", None)
                req_copy.update(media_kw)
                normalized_requests.append(req_copy)
            raw_out = self._call_model(self.model.decide_batch, normalized_requests, **self._batch_kwargs(payload))
            return [
                _normalize_model_result(
                    item,
                    inferred_type=(req.get("kind", req.get("type")) if isinstance(req, Mapping) else None),
                )
                for item, req in zip(raw_out, normalized_requests)
            ]

        # 2. Shared-state multi-question batch:
        #    a) keyed dict {"state": ..., "questions": {qid: spec}} -> {"model": ..., "answers": {qid: result}, "usage": ...}
        #    b) list {"state": ..., "questions": [...]} -> list[result]
        if "questions" in payload:
            questions = payload.get("questions")
            if isinstance(questions, Mapping):
                qids = list(questions.keys())
                q_list = [_normalize_question_spec(questions[qid]) for qid in qids]
                raw_results = self._call_model(
                    self.model.ask_many, payload.get("state"), q_list, **self._batch_kwargs(payload)
                )
                results = [
                    _normalize_model_result(
                        ans,
                        inferred_type=(spec.get("type") if isinstance(spec, Mapping) else "noul"),
                    )
                    for ans, spec in zip(raw_results, q_list)
                ]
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
                raw_results = self._call_model(
                    self.model.ask_many, payload.get("state"), q_list, **self._batch_kwargs(payload)
                )
                return [
                    _normalize_model_result(
                        ans,
                        inferred_type=(spec.get("type") if isinstance(spec, Mapping) else "noul"),
                    )
                    for ans, spec in zip(raw_results, q_list)
                ]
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

        raw_res = self._call_model(
            self.model.decide,
            payload.get("state"),
            question,
            options=options,
            levels=levels,
            kind=kind,
            **self._common_kwargs(payload, include_orders=True),
        )
        return _normalize_model_result(raw_res, inferred_type=kind)
