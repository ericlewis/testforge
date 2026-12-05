"""Herb-Qwen4 Clef Readout Architecture (`Qwen/Qwen4-35B-A3B` + FP32 `HybridSetAttentionHead`).

Wraps a frozen ``Qwen4MoeForConditionalGeneration`` (or ``Qwen4MoeModel``) backbone cleanly
for pure-prefill typed decision scoring (``choice``, ``score``, ``noul``) with zero token
generation and zero ``lm_head`` computation:
  1. Freezes all backbone weights (``requires_grad_(False)``) and forces ``backbone.eval()``.
  2. Resolves the underlying ``Qwen4MoeModel`` trunk directly, bypassing the ``248K``-vocab
     ``lm_head`` completely (0 calls, 0 logit buffer allocation).
  3. Registers lightweight forward hooks strictly on the 10 Qwen Sparse Attention (QSA) global
     ``full_attention`` layers ``[3, 7, 11, 15, 19, 23, 27, 31, 35, 39]`` (``H=2048``),
     folding the ``hc_count=4`` Hyper-Connection residual stream ``[B, L, 4*H] -> [B, L, H]``
     before detaching under ``torch.no_grad()``.
  4. Attaches a trainable FP32 ``HybridSetAttentionHead`` (~33 MB) supporting both single-question
     and shared-state multi-question single-pass scoring, and saves/loads strictly the compact
     head + config artifacts.
"""

from __future__ import annotations

import collections
import inspect
import json
import math
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import torch
import torch.nn as nn
from safetensors.torch import load_file, save_file

from testforge.core.types import KIND_TO_TYPE_ID
from testforge.modeling.heads import HybridSetAttentionHead
from testforge.modeling.herb_embeddinggemma2 import (
    _norm_cal3,
    _serialize_state_text,
    ordered_option_pairs,
)
from testforge.training.losses import audit_zero_wd_names, is_zero_wd_param

DEFAULT_QWEN4_MODEL_ID = "Qwen/Qwen4-35B-A3B"
DEFAULT_QWEN4_QSA_LAYERS: tuple[int, ...] = (3, 7, 11, 15, 19, 23, 27, 31, 35, 39)
QWEN4_CLEF_CONFIG_FILENAME = "herb_qwen4_clef_config.json"
QWEN4_CLEF_HEAD_FILENAME = "herb_qwen4_clef_head.safetensors"

_IMAGE_TOKEN_STRIP_RE = re.compile(
    r"<\|(?:image_pad|video_pad|vision_start|vision_end)\|>|<image>|\[image\]",
    re.I,
)


@dataclass
class HerbQwen4ClefConfig:
    """Serialized Clef head & Qwen4 QSA-tap architecture specification (plus optional calibration)."""

    backbone_model_id: str = DEFAULT_QWEN4_MODEL_ID
    model_type: str = "qwen4_moe"
    text_hidden_size: int = 2048
    vision_hidden_size: int = 1152
    num_hidden_layers: int = 40
    qsa_layer_indices: list[int] = field(default_factory=lambda: list(DEFAULT_QWEN4_QSA_LAYERS))
    hc_count: int = 4
    head_width: int = 768
    sab_heads: int = 8
    sab_ffn: int = 1536
    per_type_scalar_mix: bool = True
    init_scale: float = 12.0
    max_seq_len: int = 16384
    cal_a: list[float] = field(default_factory=lambda: [0.0, 0.0, 0.0])
    cal_b: list[float] = field(default_factory=lambda: [0.0, 0.0, 0.0])
    vision_cal_a: list[float] | None = None
    vision_cal_b: list[float] | None = None

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        for opt_k in ("vision_cal_a", "vision_cal_b"):
            if payload.get(opt_k) is None:
                payload.pop(opt_k, None)
        return payload

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "HerbQwen4ClefConfig":
        valid = {f.name for f in cls.__dataclass_fields__.values()}
        filtered = {k: v for k, v in data.items() if k in valid}
        if "qsa_layer_indices" in filtered:
            filtered["qsa_layer_indices"] = [int(i) for i in filtered["qsa_layer_indices"]]
        for req_k in ("cal_a", "cal_b"):
            if req_k in filtered:
                filtered[req_k] = _norm_cal3(filtered[req_k])
        for opt_k in ("vision_cal_a", "vision_cal_b"):
            if opt_k in filtered and filtered[opt_k] is not None:
                filtered[opt_k] = _norm_cal3(filtered[opt_k])
        return cls(**filtered)

    @classmethod
    def from_backbone_config(cls, backbone_config: Any, **overrides: Any) -> "HerbQwen4ClefConfig":
        """Infer Qwen4 QSA layer indices, hidden size, and Hyper-Connection stream count cleanly."""
        text_cfg = getattr(backbone_config, "text_config", None) or backbone_config
        vis_cfg = getattr(backbone_config, "vision_config", None)
        num_layers = int(getattr(text_cfg, "num_hidden_layers", 40) or 40)
        layer_types = list(getattr(text_cfg, "layer_types", []) or [])
        qsa_layers = [
            idx
            for idx, ltype in enumerate(layer_types)
            if str(ltype).strip().lower() in ("full_attention", "qsa", "global_attention")
        ]
        if not qsa_layers:
            if num_layers == 40:
                qsa_layers = list(DEFAULT_QWEN4_QSA_LAYERS)
            else:
                qsa_layers = list(range(3, num_layers, 4))
                if (num_layers - 1) not in qsa_layers:
                    qsa_layers.append(num_layers - 1)
        data: dict[str, Any] = {
            "backbone_model_id": str(getattr(backbone_config, "_name_or_path", "") or DEFAULT_QWEN4_MODEL_ID),
            "model_type": str(getattr(backbone_config, "model_type", "qwen4_moe") or "qwen4_moe"),
            "text_hidden_size": int(getattr(text_cfg, "hidden_size", 2048) or 2048),
            "vision_hidden_size": int(getattr(vis_cfg, "hidden_size", 1152) or 1152),
            "num_hidden_layers": num_layers,
            "qsa_layer_indices": qsa_layers,
            "hc_count": max(1, int(getattr(text_cfg, "hc_count", 1) or 1)),
        }
        data.update({k: v for k, v in overrides.items() if v is not None})
        return cls.from_dict(data)


def resolve_qwen4_model_trunk(backbone: nn.Module) -> nn.Module:
    """Return ``Qwen4MoeModel`` (or text-model holder) bypassing ``lm_head`` completely."""
    inner = getattr(backbone, "model", None)
    if inner is not None and hasattr(inner, "language_model"):
        return inner
    if hasattr(backbone, "language_model"):
        return backbone
    raise ValueError(
        "Expected Qwen4 backbone exposing `.model.language_model` or `.language_model` "
        f"(got {type(backbone).__name__})."
    )


def resolve_qwen4_text_layers(backbone: nn.Module) -> nn.ModuleList:
    """Resolve `language_model.layers` from either conditional-gen or base `Qwen4MoeModel`."""
    trunk = resolve_qwen4_model_trunk(backbone)
    lm = trunk.language_model
    layers = getattr(lm, "layers", None)
    if layers is None:
        raise ValueError(f"Qwen4 language_model {type(lm).__name__} has no `.layers` ModuleList")
    return layers


def _fold_hyper_connections(hidden: torch.Tensor, hidden_size: int, hc_count: int) -> torch.Tensor:
    """Fold ``[B, L, hc_count * H]`` Hyper-Connections decoder outputs uniformly to ``[B, L, H]``."""
    last_dim = int(hidden.shape[-1])
    if last_dim == int(hidden_size):
        return hidden
    if int(hc_count) > 1 and last_dim == int(hc_count) * int(hidden_size):
        return hidden.unflatten(-1, (int(hc_count), int(hidden_size))).mean(dim=-2)
    raise ValueError(
        f"Unexpected QSA layer hidden width {last_dim}: expected {hidden_size} or {hc_count}*{hidden_size}"
    )


def _filter_forward_kwargs(module: nn.Module, raw_kwargs: Mapping[str, Any]) -> dict[str, Any]:
    """Filter `model_inputs` to parameters accepted by `module.forward` while stripping None values."""
    clean = {k: v for k, v in raw_kwargs.items() if v is not None}
    try:
        sig = inspect.signature(module.forward)
        accepts_varkw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())
        if not accepts_varkw:
            allowed = set(sig.parameters.keys())
            clean = {k: v for k, v in clean.items() if k in allowed}
    except (TypeError, ValueError):
        pass
    return clean


class CacheCloneError(RuntimeError):
    """Raised when a backbone cache/past_key_values snapshot cannot be cloned or verified isolated."""


_IMMUTABLE_CACHE_ATOMS = (type(None), bool, int, float, str, bytes, torch.dtype, torch.device, type)


def _tensor_storage_ptr(t: torch.Tensor) -> int:
    try:
        return int(t.untyped_storage().data_ptr())
    except Exception:
        return int(t.storage().data_ptr())


def _iter_slots(obj: Any) -> list[str]:
    slots: list[str] = []
    for cls in type(obj).__mro__:
        raw = cls.__dict__.get("__slots__", ())
        if isinstance(raw, str):
            slots.append(raw)
        elif raw:
            slots.extend(str(s) for s in raw if s not in ("__dict__", "__weakref__"))
    return slots


def _collect_cache_state(root: Any) -> tuple[list[tuple[int, tuple[int, ...]]], set[int]]:
    """Collect non-empty tensor storage pointers and mutable container object IDs recursively."""
    nonempty_ptrs: list[tuple[int, tuple[int, ...]]] = []
    mutable_ids: set[int] = set()
    visited: set[int] = set()

    def _walk(obj: Any) -> None:
        if isinstance(obj, _IMMUTABLE_CACHE_ATOMS):
            return
        if isinstance(obj, torch.Tensor):
            if obj.numel() > 0:
                nonempty_ptrs.append((_tensor_storage_ptr(obj), tuple(int(d) for d in obj.shape)))
            return
        oid = id(obj)
        if oid in visited:
            return
        visited.add(oid)
        if isinstance(obj, tuple):
            for item in obj:
                _walk(item)
            return
        if isinstance(obj, list):
            mutable_ids.add(oid)
            for item in obj:
                _walk(item)
            return
        if isinstance(obj, dict):
            mutable_ids.add(oid)
            for k, v in obj.items():
                _walk(k)
                _walk(v)
            return
        if isinstance(obj, set):
            mutable_ids.add(oid)
            for item in obj:
                _walk(item)
            return
        if isinstance(obj, nn.Module) or callable(obj):
            raise CacheCloneError(f"Unsupported non-data object inside cache: {type(obj).__name__}")
        has_state = hasattr(obj, "__dict__") or bool(_iter_slots(obj))
        if not has_state:
            raise CacheCloneError(f"Opaque non-inspectable cache object type: {type(obj).__name__}")
        mutable_ids.add(oid)
        if hasattr(obj, "__dict__"):
            for v in obj.__dict__.values():
                _walk(v)
        for sname in _iter_slots(obj):
            if hasattr(obj, sname):
                _walk(getattr(obj, sname))

    _walk(root)
    return nonempty_ptrs, mutable_ids


def verify_cache_clone_isolation(original: Any, cloned: Any) -> int:
    """Verify `cloned` shares zero non-empty tensor storage or mutable containers with `original`."""
    if original is None or cloned is None:
        raise CacheCloneError("Cache object is None; cannot verify cache isolation.")
    if cloned is original and not isinstance(original, tuple):
        raise CacheCloneError(f"Cache clone returned same object identity ({type(original).__name__}).")

    orig_ptrs, orig_mut = _collect_cache_state(original)
    clone_ptrs, clone_mut = _collect_cache_state(cloned)

    if not orig_ptrs:
        raise CacheCloneError(
            f"Cache object {type(original).__name__} exposed zero non-empty tensors; cannot verify isolation."
        )
    if len(orig_ptrs) != len(clone_ptrs):
        raise CacheCloneError(
            f"Cloned cache tensor count mismatch ({len(clone_ptrs)} != {len(orig_ptrs)}) for {type(original).__name__}."
        )
    shared_ptrs = {ptr for ptr, _ in orig_ptrs} & {ptr for ptr, _ in clone_ptrs}
    if shared_ptrs:
        raise CacheCloneError(
            f"Cloned cache {type(original).__name__} shares {len(shared_ptrs)} tensor storage buffer(s) with prefix cache."
        )
    shared_mut = orig_mut & clone_mut
    if shared_mut:
        raise CacheCloneError(
            f"Cloned cache {type(original).__name__} shares {len(shared_mut)} mutable container(s) with prefix cache."
        )
    return len(clone_ptrs)


def clone_qwen4_cache(cache: Any) -> Any:
    """Deep-clone a Qwen4 KV + GatedDeltaNet/PLE/QSA cache and strictly verify storage isolation."""
    if cache is None:
        raise CacheCloneError("Cannot clone None cache.")

    clone_fn = getattr(cache, "clone", None)
    if callable(clone_fn):
        try:
            cloned = clone_fn()
        except CacheCloneError:
            raise
        except Exception as exc:
            raise CacheCloneError(f"Cache {type(cache).__name__}.clone() failed: {exc}") from exc
        verify_cache_clone_isolation(cache, cloned)
        return cloned

    memo: dict[int, Any] = {}

    def _clone(obj: Any) -> Any:
        if isinstance(obj, _IMMUTABLE_CACHE_ATOMS):
            return obj
        if isinstance(obj, torch.Tensor):
            return obj.detach().clone()
        oid = id(obj)
        if oid in memo:
            return memo[oid]
        if isinstance(obj, tuple):
            vals = [_clone(x) for x in obj]
            if hasattr(obj, "_fields"):
                res = type(obj)(*vals)
            else:
                res = tuple(vals)
            memo[oid] = res
            return res
        if isinstance(obj, list):
            res_l: list[Any] = []
            memo[oid] = res_l
            res_l.extend(_clone(x) for x in obj)
            return res_l
        if isinstance(obj, collections.defaultdict):
            res_dd = collections.defaultdict(obj.default_factory)
            memo[oid] = res_dd
            for k, v in obj.items():
                res_dd[_clone(k)] = _clone(v)
            return res_dd
        if isinstance(obj, dict):
            res_d: dict[Any, Any] = {}
            memo[oid] = res_d
            for k, v in obj.items():
                res_d[_clone(k)] = _clone(v)
            return res_d
        if isinstance(obj, set):
            res_s = {_clone(x) for x in obj}
            memo[oid] = res_s
            return res_s
        if isinstance(obj, nn.Module) or callable(obj):
            raise CacheCloneError(f"Cannot clone non-data object inside cache: {type(obj).__name__}")

        cls = type(obj)
        slots = _iter_slots(obj)
        if not hasattr(obj, "__dict__") and not slots:
            raise CacheCloneError(f"Cannot clone opaque cache object of type {cls.__name__}")
        try:
            new_obj = cls.__new__(cls)
        except Exception as exc:
            raise CacheCloneError(f"Failed to allocate cloned {cls.__name__}: {exc}") from exc
        memo[oid] = new_obj
        if hasattr(obj, "__dict__"):
            for k, v in obj.__dict__.items():
                setattr(new_obj, k, _clone(v))
        for sname in slots:
            if hasattr(obj, sname):
                setattr(new_obj, sname, _clone(getattr(obj, sname)))
        return new_obj

    cloned = _clone(cache)
    verify_cache_clone_isolation(cache, cloned)
    return cloned


def _bind_cache_kwarg(trunk: nn.Module, fwd_kwargs: dict[str, Any], cache_obj: Any) -> dict[str, Any]:
    """Bind `cache_obj` to `cache` (`transformers>=5.26`) or `past_key_values` cleanly."""
    out = dict(fwd_kwargs)
    if cache_obj is None:
        return out
    try:
        params = inspect.signature(trunk.forward).parameters
    except (TypeError, ValueError):
        params = {}
    if "cache" in params:
        out.pop("past_key_values", None)
        out["cache"] = cache_obj
    elif "past_key_values" in params:
        out.pop("cache", None)
        out["past_key_values"] = cache_obj
    else:
        out["past_key_values"] = cache_obj
    return out


def _extract_cache_from_output(out: Any) -> Any:
    """Extract cache/past_key_values from HuggingFace `ModelOutput`, mapping, or custom object."""
    cache = getattr(out, "cache", None)
    if cache is not None:
        return cache
    cache = getattr(out, "past_key_values", None)
    if cache is not None:
        return cache
    if isinstance(out, Mapping):
        if out.get("cache") is not None:
            return out.get("cache")
        if out.get("past_key_values") is not None:
            return out.get("past_key_values")
    return None


class HerbQwen4Clef(nn.Module):
    """Frozen Qwen4-35B-A3B QSA-tapped backbone paired with FP32 ``HybridSetAttentionHead``."""

    def __init__(
        self,
        backbone: nn.Module,
        config: HerbQwen4ClefConfig | None = None,
    ) -> None:
        super().__init__()
        self.backbone = backbone
        for param in self.backbone.parameters():
            param.requires_grad_(False)
        self.backbone.eval()

        self.config = (
            config
            if config is not None
            else HerbQwen4ClefConfig.from_backbone_config(getattr(backbone, "config", object()))
        )
        layers = resolve_qwen4_text_layers(self.backbone)
        if not self.config.qsa_layer_indices:
            raise ValueError("qsa_layer_indices cannot be empty")
        if max(self.config.qsa_layer_indices) >= len(layers) or min(self.config.qsa_layer_indices) < 0:
            raise ValueError(
                f"qsa_layer_indices {self.config.qsa_layer_indices} out of range for {len(layers)} layers"
            )

        self.head = HybridSetAttentionHead(
            hidden_size=self.config.text_hidden_size,
            num_layers=len(self.config.qsa_layer_indices),
            width=self.config.head_width,
            sab_heads=self.config.sab_heads,
            sab_ffn=self.config.sab_ffn,
            scalar_mix_stride=1,
            use_scalar_mix=True,
            per_type_scalar_mix=self.config.per_type_scalar_mix,
            init_scale=self.config.init_scale,
        ).float()

    def train(self, mode: bool = True) -> "HerbQwen4Clef":
        """Toggle Clef head train/eval without ever switching the frozen backbone into train mode."""
        self.training = bool(mode)
        self.head.train(mode)
        self.backbone.eval()
        return self

    @property
    def device(self) -> torch.device:
        return next(self.head.parameters()).device

    def param_counts(self) -> dict[str, int]:
        backbone_total = sum(p.numel() for p in self.backbone.parameters())
        backbone_trainable = sum(p.numel() for p in self.backbone.parameters() if p.requires_grad)
        head_trainable = sum(p.numel() for p in self.head.parameters() if p.requires_grad)
        return {
            "backbone_total": int(backbone_total),
            "backbone_trainable": int(backbone_trainable),
            "head_trainable": int(head_trainable),
        }

    def forward_backbone_qsa_cached(
        self,
        model_inputs: Mapping[str, Any],
        *,
        use_cache: bool = True,
        cache: Any = None,
    ) -> tuple[list[torch.Tensor], Any, int]:
        """Run ``Qwen4MoeModel`` under ``torch.no_grad()``, hooking QSA layers and optionally capturing cache."""
        trunk = resolve_qwen4_model_trunk(self.backbone)
        layers = resolve_qwen4_text_layers(self.backbone)
        qsa_indices = list(self.config.qsa_layer_indices)
        hidden_size = int(self.config.text_hidden_size)
        hc_count = int(self.config.hc_count)

        captured: dict[int, torch.Tensor] = {}
        handles: list[Any] = []

        def _make_hook(layer_idx: int):
            def _hook(_mod: nn.Module, _inp: Any, out: Any) -> None:
                raw = out[0] if isinstance(out, tuple) else out
                folded = _fold_hyper_connections(raw, hidden_size=hidden_size, hc_count=hc_count)
                captured[layer_idx] = folded.detach()

            return _hook

        raw_kwargs: dict[str, Any] = {
            **model_inputs,
            "output_hidden_states": False,
            "use_cache": bool(use_cache),
            "return_dict": True,
        }
        if cache is not None:
            raw_kwargs = _bind_cache_kwarg(trunk, raw_kwargs, cache)
        fwd_kwargs = _filter_forward_kwargs(trunk, raw_kwargs)
        try:
            for idx in qsa_indices:
                handles.append(layers[idx].register_forward_hook(_make_hook(idx)))
            with torch.no_grad():
                out = trunk(**fwd_kwargs)
        finally:
            for h in handles:
                h.remove()

        missing = [idx for idx in qsa_indices if idx not in captured]
        if missing:
            raise RuntimeError(f"QSA forward hooks did not capture expected layers: {missing}")

        out_cache = _extract_cache_from_output(out) if use_cache else None
        has_mm = any(
            model_inputs.get(k) is not None
            for k in ("pixel_values", "pixel_values_videos", "image_grid_thw", "video_grid_thw")
        )
        raw_rd = getattr(trunk, "rope_deltas", None) if (has_mm and cache is None) else None
        rope_delta = int(raw_rd.reshape(-1)[0].item()) if raw_rd is not None else 0
        return [captured[idx] for idx in qsa_indices], out_cache, rope_delta

    def forward_backbone_qsa(self, model_inputs: Mapping[str, Any]) -> list[torch.Tensor]:
        """Run ``Qwen4MoeModel`` under ``torch.no_grad()``, hooking strictly the QSA layers."""
        taps, _, _ = self.forward_backbone_qsa_cached(model_inputs, use_cache=False, cache=None)
        return taps

    def _pool_question_from_row_taps(
        self,
        row_taps: Sequence[torch.Tensor],
        q_span: tuple[int, int],
        o_spans: Sequence[tuple[int, int]],
        q_type_row: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Mix 10-layer QSA taps in FP32 and pool one question + its options."""
        scalar_mix = self.head.scalar_mix
        assert scalar_mix is not None
        seq_h = scalar_mix(list(row_taps), q_types=q_type_row)[0].float()
        q_vec = self.head.span_pool.pool_spans(seq_h, [q_span], role="question")[0]
        o_list = list(o_spans)
        if o_list:
            o_vecs = self.head.span_pool.pool_spans(seq_h, o_list, role="option")
        else:
            o_vecs = seq_h.new_zeros((0, int(self.config.text_hidden_size)), dtype=torch.float32)
        return q_vec, o_vecs

    def _score_pooled_questions(
        self,
        q_vecs_list: Sequence[torch.Tensor],
        o_vecs_list: Sequence[torch.Tensor],
        q_types: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        """Assemble padded `[Q, max_k, H]` option tensors and score with `self.head.score_pooled`."""
        head_dev = next(self.head.parameters()).device
        q_count = len(q_vecs_list)
        h_dim = int(self.config.text_hidden_size)
        max_k = max((int(ov.shape[0]) for ov in o_vecs_list), default=1)
        qt = q_types.to(device=head_dev, dtype=torch.long).view(-1)
        if int(qt.shape[0]) != q_count:
            raise ValueError(f"q_types length {int(qt.shape[0])} != q_count={q_count}")

        if q_count == 0:
            empty_logits = torch.zeros((0, max_k), dtype=torch.float32, device=head_dev)
            empty_mask = torch.zeros((0, max_k), dtype=torch.bool, device=head_dev)
            empty_n = torch.zeros((0,), dtype=torch.long, device=head_dev)
            return {"logits": empty_logits, "opt_mask": empty_mask, "q_types": qt, "q_num_opts": empty_n}

        q_vecs = torch.stack([qv.to(device=head_dev, dtype=torch.float32) for qv in q_vecs_list], dim=0)
        o_vecs = q_vecs.new_zeros((q_count, max_k, h_dim), dtype=torch.float32)
        opt_mask = torch.zeros((q_count, max_k), dtype=torch.bool, device=head_dev)
        q_num_opts = torch.zeros((q_count,), dtype=torch.long, device=head_dev)
        for qi, ov in enumerate(o_vecs_list):
            k_i = int(ov.shape[0])
            q_num_opts[qi] = k_i
            if k_i > 0:
                o_vecs[qi, :k_i] = ov.to(device=head_dev, dtype=torch.float32)
                opt_mask[qi, :k_i] = True

        logits = self.head.score_pooled(q_vecs, o_vecs, opt_mask, qt, q_num_opts)
        return {
            "logits": logits,
            "opt_mask": opt_mask,
            "q_types": qt,
            "q_num_opts": q_num_opts,
        }

    def forward_decisions(
        self,
        model_inputs: Mapping[str, Any],
        question_spans: Sequence[tuple[int, int]],
        option_spans: Sequence[Sequence[tuple[int, int]]],
        q_types: torch.Tensor,
        *,
        row_indices: Sequence[int] | None = None,
    ) -> dict[str, torch.Tensor]:
        """Score 1q or shared-state multi-question decisions in FP32 with zero ``lm_head`` calls."""
        qsa_taps = self.forward_backbone_qsa(model_inputs)
        head_dev = next(self.head.parameters()).device
        taps = [t.to(device=head_dev) for t in qsa_taps]
        bsz = int(taps[0].shape[0])

        q_count = len(question_spans)
        if len(option_spans) != q_count:
            raise ValueError(f"Mismatch: len(question_spans)={q_count} != len(option_spans)={len(option_spans)}")
        r_indices = list(range(q_count)) if row_indices is None else [int(ri) for ri in row_indices]
        if len(r_indices) != q_count:
            raise ValueError(f"Mismatch: len(row_indices)={len(r_indices)} != q_count={q_count}")
        if any(ri < 0 or ri >= bsz for ri in r_indices):
            raise ValueError(f"row_indices {r_indices} out of bounds for batch size {bsz}")

        qt = q_types.to(device=head_dev, dtype=torch.long).view(-1)
        if int(qt.shape[0]) != q_count:
            raise ValueError(f"q_types length {int(qt.shape[0])} != q_count={q_count}")

        scalar_mix = self.head.scalar_mix
        assert scalar_mix is not None
        mixed_cache: dict[tuple[int, int], torch.Tensor] = {}
        q_vecs_list: list[torch.Tensor] = []
        o_vecs_list: list[torch.Tensor] = []
        with torch.autocast(device_type=head_dev.type, enabled=False):
            for qi in range(q_count):
                ri = r_indices[qi]
                qt_i = int(qt[qi].item())
                cache_key = (ri, qt_i if self.head.per_type_scalar_mix else 0)
                if cache_key not in mixed_cache:
                    row_taps = [t[ri : ri + 1] for t in taps]
                    row_qt = qt[qi : qi + 1] if self.head.per_type_scalar_mix else None
                    mixed_cache[cache_key] = scalar_mix(row_taps, q_types=row_qt)[0].float()
                seq_h = mixed_cache[cache_key]
                q_vecs_list.append(self.head.span_pool.pool_spans(seq_h, [question_spans[qi]], role="question")[0])
                o_s = list(option_spans[qi])
                if o_s:
                    o_vecs_list.append(self.head.span_pool.pool_spans(seq_h, o_s, role="option"))
                else:
                    o_vecs_list.append(seq_h.new_zeros((0, int(self.config.text_hidden_size)), dtype=torch.float32))
        return self._score_pooled_questions(q_vecs_list, o_vecs_list, qt)

    def forward_independent(
        self,
        batches: Sequence[Mapping[str, Any]],
    ) -> dict[str, torch.Tensor]:
        """Evaluate each prepared 1q batch cleanly in isolation (`0` cross-question causal attention)."""
        head_dev = next(self.head.parameters()).device
        if not batches:
            return self._score_pooled_questions([], [], torch.zeros((0,), dtype=torch.long, device=head_dev))

        q_vecs_list: list[torch.Tensor] = []
        o_vecs_list: list[torch.Tensor] = []
        qt_chunks: list[torch.Tensor] = []
        for b in batches:
            qsa_taps = self.forward_backbone_qsa(b["model_inputs"])
            taps = [t.to(device=head_dev) for t in qsa_taps]
            q_spans = b["question_spans"]
            o_spans = b["option_spans"]
            b_qt = b["q_types"].to(device=head_dev, dtype=torch.long).view(-1)
            r_indices = b.get("row_indices")
            if r_indices is None:
                r_indices = list(range(len(q_spans)))
            qt_chunks.append(b_qt)
            with torch.autocast(device_type=head_dev.type, enabled=False):
                for qi, ri in enumerate(r_indices):
                    row_taps = [t[ri : ri + 1] for t in taps]
                    row_qt = b_qt[qi : qi + 1] if self.head.per_type_scalar_mix else None
                    qv, ov = self._pool_question_from_row_taps(row_taps, q_spans[qi], o_spans[qi], row_qt)
                    q_vecs_list.append(qv)
                    o_vecs_list.append(ov)
        qt_all = torch.cat(qt_chunks, dim=0) if qt_chunks else torch.zeros((0,), dtype=torch.long, device=head_dev)
        return self._score_pooled_questions(q_vecs_list, o_vecs_list, qt_all)

    def _validate_shared_prefix_call(
        self,
        *,
        prefix_inputs: Mapping[str, Any],
        suffix_inputs_list: Sequence[Mapping[str, Any]],
        question_spans: Sequence[tuple[int, int]],
        option_spans: Sequence[Sequence[tuple[int, int]]],
        q_types: torch.Tensor,
        independent_batches: Sequence[Mapping[str, Any]] | None,
    ) -> tuple[int, int, torch.Tensor, torch.device]:
        """Validate shared-prefix arguments and return `(q_count, l_prefix, qt_on_head, head_dev)`."""
        q_count = len(question_spans)
        if len(option_spans) != q_count:
            raise ValueError("Mismatch between question_spans and option_spans lengths")

        head_dev = next(self.head.parameters()).device
        qt = q_types.to(device=head_dev, dtype=torch.long).view(-1)
        if int(qt.shape[0]) != q_count:
            raise ValueError(f"q_types length {int(qt.shape[0])} != q_count={q_count}")

        pref_ids = prefix_inputs.get("input_ids")
        l_prefix = int(pref_ids.shape[1]) if pref_ids is not None else 0
        if q_count > 0:
            if l_prefix > 0 and len(suffix_inputs_list) != q_count:
                raise ValueError("Mismatch between suffix_inputs_list, question_spans, and option_spans lengths")
            if l_prefix == 0 and independent_batches is None and len(suffix_inputs_list) != q_count:
                raise ValueError(
                    "Zero shared prefix requires either independent_batches or suffix_inputs_list matching question_spans"
                )
            if independent_batches is not None and len(independent_batches) != q_count:
                raise ValueError("Mismatch between independent_batches and question_spans lengths")
        return q_count, l_prefix, qt, head_dev

    def _run_shared_prefix_independent_fallback(
        self,
        *,
        reason: str,
        prefix_inputs: Mapping[str, Any],
        suffix_inputs_list: Sequence[Mapping[str, Any]],
        question_spans: Sequence[tuple[int, int]],
        option_spans: Sequence[Sequence[tuple[int, int]]],
        qt: torch.Tensor,
        independent_batches: Sequence[Mapping[str, Any]] | None,
    ) -> dict[str, Any]:
        """Evaluate each question independently when shared-prefix execution cannot be used."""
        q_count = len(question_spans)
        pref_ids = prefix_inputs.get("input_ids")
        l_prefix = int(pref_ids.shape[1]) if pref_ids is not None else 0
        if independent_batches is not None:
            res_fb = self.forward_independent(independent_batches)
        else:
            built: list[dict[str, Any]] = []
            for qi in range(q_count):
                suf_in = dict(suffix_inputs_list[qi])
                if l_prefix > 0 and pref_ids is not None:
                    s_ids = suf_in["input_ids"]
                    p_mask = prefix_inputs.get("attention_mask")
                    if p_mask is None:
                        p_mask = torch.ones_like(pref_ids)
                    s_mask = suf_in.get("attention_mask")
                    if s_mask is None:
                        s_mask = torch.ones_like(s_ids)
                    merged_in = dict(prefix_inputs)
                    merged_in["input_ids"] = torch.cat([pref_ids, s_ids], dim=1)
                    merged_in["attention_mask"] = torch.cat([p_mask.to(s_mask.device), s_mask], dim=1)
                    if "mm_token_type_ids" in merged_in and merged_in["mm_token_type_ids"] is not None:
                        p_mm = merged_in["mm_token_type_ids"]
                        s_mm = suf_in.get("mm_token_type_ids")
                        if s_mm is None:
                            s_mm = torch.zeros_like(s_ids, dtype=p_mm.dtype)
                        merged_in["mm_token_type_ids"] = torch.cat([p_mm, s_mm.to(p_mm.device)], dim=1)
                    qs_abs = (question_spans[qi][0] + l_prefix, question_spans[qi][1] + l_prefix)
                    os_abs = [(os_[0] + l_prefix, os_[1] + l_prefix) for os_ in option_spans[qi]]
                else:
                    merged_in = suf_in
                    qs_abs = question_spans[qi]
                    os_abs = list(option_spans[qi])
                built.append(
                    {
                        "model_inputs": merged_in,
                        "question_spans": [qs_abs],
                        "option_spans": [os_abs],
                        "q_types": qt[qi : qi + 1],
                        "row_indices": [0],
                    }
                )
            res_fb = self.forward_independent(built)
        res_fb["prefix_tokens"] = 0
        res_fb["cache_fallback"] = True
        res_fb["cache_fallback_reason"] = reason
        return res_fb

    def forward_shared_prefix_fork(
        self,
        *,
        prefix_inputs: Mapping[str, Any],
        suffix_inputs_list: Sequence[Mapping[str, Any]],
        question_spans: Sequence[tuple[int, int]],
        option_spans: Sequence[Sequence[tuple[int, int]]],
        q_types: torch.Tensor,
        fallback_to_independent: bool = False,
        independent_batches: Sequence[Mapping[str, Any]] | None = None,
    ) -> dict[str, Any]:
        """Prefill `[STATE]` once with `use_cache=True`, then fork each question off a verified cache clone."""
        q_count, l_prefix, qt, head_dev = self._validate_shared_prefix_call(
            prefix_inputs=prefix_inputs,
            suffix_inputs_list=suffix_inputs_list,
            question_spans=question_spans,
            option_spans=option_spans,
            q_types=q_types,
            independent_batches=independent_batches,
        )
        if q_count == 0:
            res = self._score_pooled_questions([], [], qt)
            res.update({"prefix_tokens": 0, "cache_fallback": False, "cache_fallback_reason": ""})
            return res

        def _run_independent_fallback(reason: str) -> dict[str, Any]:
            return self._run_shared_prefix_independent_fallback(
                reason=reason,
                prefix_inputs=prefix_inputs,
                suffix_inputs_list=suffix_inputs_list,
                question_spans=question_spans,
                option_spans=option_spans,
                qt=qt,
                independent_batches=independent_batches,
            )

        pref_ids = prefix_inputs.get("input_ids")
        if l_prefix == 0 or q_count == 1:
            if l_prefix == 0:
                if not fallback_to_independent and independent_batches is None and len(suffix_inputs_list) == 0:
                    raise CacheCloneError("Zero shared prefix tokens; cannot fork without independent inputs.")
                return _run_independent_fallback("zero_common_prefix")
            # M == 1: evaluate full [prefix + suffix] in a single uncached pass for exact parity.
            res_1q = _run_independent_fallback("")
            res_1q["cache_fallback"] = False
            res_1q["prefix_tokens"] = l_prefix
            return res_1q

        # M >= 2: run `[STATE]` prefix ONCE with `use_cache=True`, verify & clone cache per branch.
        _, prefix_cache, rope_delta = self.forward_backbone_qsa_cached(prefix_inputs, use_cache=True, cache=None)
        try:
            first_branch_cache = clone_qwen4_cache(prefix_cache)
        except CacheCloneError as exc:
            if fallback_to_independent:
                return _run_independent_fallback(str(exc))
            raise

        pref_mask = prefix_inputs.get("attention_mask")
        if pref_mask is None:
            pref_mask = torch.ones((1, l_prefix), dtype=torch.long, device=pref_ids.device)

        q_vecs_list: list[torch.Tensor] = []
        o_vecs_list: list[torch.Tensor] = []
        for qi in range(q_count):
            if qi == 0:
                branch_cache = first_branch_cache
            else:
                try:
                    branch_cache = clone_qwen4_cache(prefix_cache)
                except CacheCloneError as exc:
                    if fallback_to_independent:
                        return _run_independent_fallback(str(exc))
                    raise
            suf_in = dict(suffix_inputs_list[qi])
            suf_ids = suf_in["input_ids"]
            suf_len = int(suf_ids.shape[1])
            suf_mask = suf_in.get("attention_mask")
            if suf_mask is None:
                suf_mask = torch.ones((1, suf_len), dtype=pref_mask.dtype, device=suf_ids.device)
            full_mask = torch.cat([pref_mask.to(device=suf_ids.device), suf_mask.to(device=suf_ids.device)], dim=1)
            pos_ids = (
                torch.arange(l_prefix, l_prefix + suf_len, dtype=torch.long, device=suf_ids.device).unsqueeze(0)
                + int(rope_delta)
            )
            suf_call = {
                **suf_in,
                "attention_mask": full_mask,
                "position_ids": pos_ids,
            }
            suf_taps, _, _ = self.forward_backbone_qsa_cached(suf_call, use_cache=True, cache=branch_cache)
            taps_dev = [t.to(device=head_dev) for t in suf_taps]
            row_qt = qt[qi : qi + 1] if self.head.per_type_scalar_mix else None
            with torch.autocast(device_type=head_dev.type, enabled=False):
                qv, ov = self._pool_question_from_row_taps(taps_dev, question_spans[qi], option_spans[qi], row_qt)
            q_vecs_list.append(qv)
            o_vecs_list.append(ov)

        res = self._score_pooled_questions(q_vecs_list, o_vecs_list, qt)
        res["prefix_tokens"] = l_prefix
        res["cache_fallback"] = False
        res["cache_fallback_reason"] = ""
        return res

    def forward_shared_state_isolated(
        self,
        *,
        prefix_inputs: Mapping[str, Any],
        suffix_inputs_list: Sequence[Mapping[str, Any]],
        question_spans: Sequence[tuple[int, int]],
        option_spans: Sequence[Sequence[tuple[int, int]]],
        q_types: torch.Tensor,
        fallback_to_independent: bool = False,
        independent_batches: Sequence[Mapping[str, Any]] | None = None,
        rope_delta: int = 0,
        mask_dtype: torch.dtype = torch.float32,
    ) -> dict[str, Any]:
        """Evaluate `[STATE] + [branch_0] + ... + [branch_{M-1}]` in ONE pass with question isolation.

        Builds an explicit 4D additive causal-prefix + block-diagonal suffix attention mask and
        resets per-branch ``position_ids`` to ``[L_prefix .. L_prefix + L_branch_i) + rope_delta``.

        Architectural caveat (hybrid linear-attention backbones vs pure causal full attention):
            * On **pure full self-attention** backbones (every layer consumes the 4D additive
              attention mask and RoPE ``position_ids``), each branch ``i`` receives the exact
              mathematical inputs of an isolated ``[STATE] + [branch_i]`` pass, yielding
              add/reorder invariance within FP tolerance and identical counterfactual flips.
            * On **hybrid ``Qwen4`` (``GatedDeltaNet`` + ``causal_conv1d`` + ``QSA``)** backbones,
              linear-attention / depthwise-conv layers only consume a 1D validity mask and advance
              a single sequential recurrent/conv state along the concatenated sequence. Without a
              segmented/tree linear-state reset at ``L_prefix``, ``GatedDeltaNet`` state still
              leaks sequentially across concatenated branches; ``exact_isolation_guaranteed`` is
              therefore ``False`` whenever ``layer_types`` contains linear/recurrent layers.
        """
        q_count, l_prefix, qt, head_dev = self._validate_shared_prefix_call(
            prefix_inputs=prefix_inputs,
            suffix_inputs_list=suffix_inputs_list,
            question_spans=question_spans,
            option_spans=option_spans,
            q_types=q_types,
            independent_batches=independent_batches,
        )
        has_linear = _backbone_has_linear_attention(self.backbone)
        guarantee_note = (
            "Hybrid linear-attention (GatedDeltaNet/conv1d) layers detected: 4D mask and per-branch "
            "position_ids isolate full-attention QSA layers, whereas linear-attention recurrence still "
            "advances sequentially across concatenated branches unless segmented/reset at L_prefix."
            if has_linear
            else "Pure full-attention layers detected: 4D causal-prefix + block-diagonal mask and "
            "per-branch RoPE position_ids provide exact single-pass question isolation."
        )

        if q_count == 0:
            res = self._score_pooled_questions([], [], qt)
            res.update(
                {
                    "prefix_tokens": 0,
                    "total_tokens": 0,
                    "isolated_single_pass": False,
                    "cache_fallback": False,
                    "cache_fallback_reason": "",
                    "has_linear_attention_layers": has_linear,
                    "exact_isolation_guaranteed": not has_linear,
                    "isolation_guarantee_note": guarantee_note,
                }
            )
            return res

        if l_prefix == 0:
            if not fallback_to_independent and independent_batches is None and len(suffix_inputs_list) == 0:
                raise ValueError("Zero shared prefix tokens; cannot run single-pass isolated forward without independent inputs.")
            res_fb = self._run_shared_prefix_independent_fallback(
                reason="zero_common_prefix",
                prefix_inputs=prefix_inputs,
                suffix_inputs_list=suffix_inputs_list,
                question_spans=question_spans,
                option_spans=option_spans,
                qt=qt,
                independent_batches=independent_batches,
            )
            res_fb.update(
                {
                    "total_tokens": 0,
                    "isolated_single_pass": False,
                    "has_linear_attention_layers": has_linear,
                    "exact_isolation_guaranteed": True,
                    "isolation_guarantee_note": "Zero shared prefix; evaluated via exact isolated 1q fallback.",
                }
            )
            return res_fb

        built = build_shared_state_isolated_inputs(
            prefix_inputs=prefix_inputs,
            suffix_inputs_list=suffix_inputs_list,
            question_spans=question_spans,
            option_spans=option_spans,
            rope_delta=int(rope_delta),
            mask_dtype=mask_dtype,
        )
        res = self.forward_decisions(
            built["model_inputs"],
            built["question_spans"],
            built["option_spans"],
            qt,
            row_indices=[0] * q_count,
        )
        res.update(
            {
                "prefix_tokens": int(l_prefix),
                "total_tokens": int(built["total_tokens"]),
                "isolated_single_pass": True,
                "cache_fallback": False,
                "cache_fallback_reason": "",
                "has_linear_attention_layers": has_linear,
                "exact_isolation_guaranteed": not has_linear,
                "isolation_guarantee_note": guarantee_note,
            }
        )
        return res

    def forward(
        self,
        *,
        model_inputs: Mapping[str, Any],
        question_spans: Sequence[tuple[int, int]],
        option_spans: Sequence[Sequence[tuple[int, int]]],
        q_types: torch.Tensor,
        row_indices: Sequence[int] | None = None,
    ) -> dict[str, torch.Tensor]:
        return self.forward_decisions(
            model_inputs=model_inputs,
            question_spans=question_spans,
            option_spans=option_spans,
            q_types=q_types,
            row_indices=row_indices,
        )


def build_qwen4_clef_param_groups(
    model: HerbQwen4Clef,
    *,
    lr_head: float = 4.0e-4,
    weight_decay: float = 0.01,
) -> list[dict[str, Any]]:
    """Build AdamW parameter groups over Clef head ONLY with strict ``audit_zero_wd_names == []``."""
    if any(p.requires_grad for p in model.backbone.parameters()):
        raise AssertionError("Frozen Qwen4 backbone unexpectedly has trainable parameters")

    decay_params, decay_names = [], []
    nodecay_params, nodecay_names = [], []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if is_zero_wd_param(name, ndim=param.ndim):
            nodecay_params.append(param)
            nodecay_names.append(name)
        else:
            decay_params.append(param)
            decay_names.append(name)

    groups: list[dict[str, Any]] = []
    if decay_params:
        groups.append(
            {
                "name": "head_decay",
                "params": decay_params,
                "param_names": decay_names,
                "lr": float(lr_head),
                "base_lr": float(lr_head),
                "weight_decay": float(weight_decay),
            }
        )
    if nodecay_params:
        groups.append(
            {
                "name": "head_nodecay",
                "params": nodecay_params,
                "param_names": nodecay_names,
                "lr": float(lr_head),
                "base_lr": float(lr_head),
                "weight_decay": 0.0,
            }
        )
    violations = audit_zero_wd_names(groups)
    if violations:
        raise AssertionError(f"Zero-WD audit failed on Qwen4 Clef param groups: {violations}")
    return groups


def save_qwen4_clef_checkpoint(
    model: HerbQwen4Clef,
    out_dir: Path | str,
    *,
    extra_meta: Mapping[str, Any] | None = None,
) -> Path:
    """Save ONLY the tiny FP32 Clef head + JSON config (never serializing 56.8B backbone weights)."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    cfg_dict = model.config.to_dict()
    if extra_meta:
        cfg_dict["meta"] = dict(extra_meta)
    (out / QWEN4_CLEF_CONFIG_FILENAME).write_text(json.dumps(cfg_dict, indent=2) + "\n", encoding="utf-8")

    head_sd = {f"head.{k}": v.detach().float().cpu().contiguous() for k, v in model.head.state_dict().items()}
    save_file(head_sd, str(out / QWEN4_CLEF_HEAD_FILENAME))
    return out


def load_qwen4_clef_checkpoint(
    ckpt_dir: Path | str,
    *,
    backbone: nn.Module | None = None,
    backbone_model_id: str | None = None,
    dtype: torch.dtype = torch.bfloat16,
    device: torch.device | str = "cpu",
) -> tuple[HerbQwen4Clef, dict[str, Any]]:
    """Load saved Clef head weights + config onto a supplied or HF-loaded frozen Qwen4 backbone."""
    cdir = Path(ckpt_dir)
    raw_cfg = json.loads((cdir / QWEN4_CLEF_CONFIG_FILENAME).read_text(encoding="utf-8"))
    cfg = HerbQwen4ClefConfig.from_dict(raw_cfg)
    target_id = backbone_model_id or cfg.backbone_model_id

    if backbone is None:
        from transformers import AutoConfig, Qwen4MoeForConditionalGeneration

        bb_cfg = AutoConfig.from_pretrained(target_id, trust_remote_code=False)
        backbone = Qwen4MoeForConditionalGeneration.from_pretrained(
            target_id,
            config=bb_cfg,
            torch_dtype=dtype,
            device_map=None,
        )
        backbone.to(device)

    model = HerbQwen4Clef(backbone=backbone, config=cfg)
    raw_sd = load_file(str(cdir / QWEN4_CLEF_HEAD_FILENAME), device="cpu")
    head_sd = {
        (k[5:] if k.startswith("head.") else k): v.float()
        for k, v in raw_sd.items()
    }
    model.head.load_state_dict(head_sd, strict=True)
    model.head.to(device=device, dtype=torch.float32)
    model.eval()
    return model, raw_cfg


# ---------------------------------------------------------------------------
# Prompt formatting & UTF-8 byte-exact span alignment (1q & shared-state 1+9q)
# ---------------------------------------------------------------------------


def _format_single_row_prompt(
    row: Mapping[str, Any],
    *,
    max_state_chars: int = 0,
    strip_state: bool = False,
) -> tuple[str, list[dict[str, Any]], list[Any]]:
    """Render 1q or multi-question shared-state row into prompt text + UTF-8 byte spans."""
    raw_imgs = row.get("images")
    if raw_imgs is None:
        images: list[Any] = []
    elif isinstance(raw_imgs, (list, tuple)):
        images = [im for im in raw_imgs if im is not None]
    else:
        images = [raw_imgs]

    state_str = "" if strip_state else _IMAGE_TOKEN_STRIP_RE.sub("", _serialize_state_text(row.get("state"))).strip()
    if (not strip_state) and int(max_state_chars) > 0 and len(state_str) > int(max_state_chars):
        half = int(max_state_chars) // 2
        tail = int(max_state_chars) - half
        state_str = state_str[:half].rstrip() + "\n...[state truncated]...\n" + state_str[-tail:].lstrip()

    q_entries = row.get("questions")
    if q_entries is None:
        q_entries = [
            {
                "qid": row.get("qid", "q0"),
                "question": row.get("question", ""),
                "options": row.get("options", {}),
                "kind": row.get("kind", "choice"),
                "preserve_option_order": bool(row.get("preserve_option_order", False)),
            }
        ]

    chunks: list[str] = []
    byte_len = 0

    def _append(s: str) -> tuple[int, int]:
        nonlocal byte_len
        b = s.encode("utf-8")
        start = byte_len
        byte_len += len(b)
        chunks.append(s)
        return start, byte_len

    if state_str:
        _append(f"Context:\n{state_str}\n\n")

    q_meta: list[dict[str, Any]] = []
    multi = len(q_entries) > 1
    for qi, qspec in enumerate(q_entries):
        kind = str(qspec.get("kind") or "choice").strip().lower()
        q_raw = _IMAGE_TOKEN_STRIP_RE.sub("", str(qspec.get("question") or "")).strip()
        q_body = q_raw if q_raw else "Decision question"
        prefix = f"Question {qi + 1}: " if multi else "Question: "
        _append(prefix)
        q_bspan = _append(q_body)
        _append("\nOptions:")
        pairs = ordered_option_pairs(
            qspec.get("options") or {},
            kind,
            preserve_option_order=bool(qspec.get("preserve_option_order", False)),
        )
        opt_keys: list[str] = []
        opt_bspans: list[tuple[int, int]] = []
        for ok, ov in pairs:
            opt_keys.append(str(ok))
            _append(f"\n- {ok}: ")
            o_body = str(ov).strip() if str(ov).strip() else str(ok)
            opt_bspans.append(_append(o_body))
        _append("\n")
        q_meta.append(
            {
                "qid": str(qspec.get("qid", f"q{qi}")),
                "kind": kind,
                "opt_keys": opt_keys,
                "q_bspan": q_bspan,
                "opt_bspans": opt_bspans,
            }
        )
    return "".join(chunks).rstrip("\n"), q_meta, images


def _single_token_bytes(tokenizer: Any, tid: int) -> bytes:
    """Decode one non-special token ID into exact UTF-8 bytes (`tiktoken` or HF fallback)."""
    tik_model = getattr(tokenizer, "model", None)
    if tik_model is not None and hasattr(tik_model, "decode_single_token_bytes"):
        return bytes(tik_model.decode_single_token_bytes(int(tid)))
    byte_dec = getattr(tokenizer, "byte_decoder", None)
    dec_map = getattr(tokenizer, "decoder", None)
    if isinstance(byte_dec, Mapping) and isinstance(dec_map, Mapping) and tid in dec_map:
        try:
            return bytes(byte_dec[c] for c in dec_map[tid])
        except KeyError:
            pass
    if hasattr(tokenizer, "convert_ids_to_tokens"):
        tok = tokenizer.convert_ids_to_tokens(int(tid))
        if isinstance(tok, str):
            if isinstance(byte_dec, Mapping) and all(ch in byte_dec for ch in tok):
                return bytes(byte_dec[ch] for ch in tok)
            return tok.replace("▁", " ").replace("Ġ", " ").encode("utf-8")
    return str(tokenizer.decode([int(tid)], skip_special_tokens=False)).encode("utf-8")


def _align_byte_spans_to_tokens(
    tokenizer: Any,
    ids_1d: Sequence[int],
    attn_1d: Sequence[int],
    prompt_text: str,
    q_meta: Sequence[Mapping[str, Any]],
) -> tuple[list[tuple[int, int]], list[list[tuple[int, int]]]]:
    """Map exact prompt UTF-8 byte ranges onto post-expansion ``input_ids`` token positions."""
    special_ids = set(getattr(tokenizer, "all_special_ids", []) or [])
    pad_id = getattr(tokenizer, "pad_token_id", None)
    if pad_id is not None:
        special_ids.add(int(pad_id))
    for attr in ("image_token_id", "video_token_id", "vision_start_token_id", "vision_end_token_id"):
        val = getattr(tokenizer, attr, None)
        if val is not None:
            special_ids.add(int(val))

    tok_spans: list[tuple[int, int, int]] = []
    byte_chunks: list[bytes] = []
    cursor = 0
    for ti, (tid, att) in enumerate(zip(ids_1d, attn_1d)):
        if int(att) == 0 or int(tid) in special_ids:
            continue
        tb = _single_token_bytes(tokenizer, int(tid))
        if not tb:
            continue
        byte_chunks.append(tb)
        tok_spans.append((ti, cursor, cursor + len(tb)))
        cursor += len(tb)

    full_bytes = b"".join(byte_chunks)
    prompt_bytes = prompt_text.encode("utf-8")
    base_off = full_bytes.find(prompt_bytes)
    if base_off < 0:
        # Handle minor spacing differences cleanly by normalized last-48-byte anchor match
        anchor = prompt_bytes[-min(len(prompt_bytes), 48) :]
        a_pos = full_bytes.rfind(anchor)
        if a_pos >= 0:
            base_off = a_pos - (len(prompt_bytes) - len(anchor))
        else:
            base_off = max(0, len(full_bytes) - len(prompt_bytes))

    real_toks = [ti for ti, _, _ in tok_spans]
    fallback_tok = (real_toks[-1], real_toks[-1] + 1) if real_toks else (0, 1)

    def _to_tok(bs: int, be: int) -> tuple[int, int]:
        g0 = base_off + int(bs)
        g1 = base_off + int(be)
        hits = [ti for ti, ts, te in tok_spans if te > g0 and ts < g1]
        if hits:
            return (hits[0], hits[-1] + 1)
        return fallback_tok

    q_toks = [_to_tok(*qm["q_bspan"]) for qm in q_meta]
    o_toks = [[_to_tok(*ob) for ob in qm["opt_bspans"]] for qm in q_meta]
    return q_toks, o_toks


def _tokenize_qwen4_conversations(
    processor: Any,
    conversations: Sequence[list[dict[str, Any]]],
    prompt_texts: Sequence[str],
    images_per_row: Sequence[list[Any]],
) -> dict[str, Any]:
    """Tokenize via Qwen4VLProcessor anti-injection path with clean mock fallback."""
    if hasattr(processor, "apply_chat_template"):
        try:
            out = processor.apply_chat_template(
                list(conversations),
                tokenize=True,
                return_dict=True,
                add_generation_prompt=False,
                return_tensors="pt",
                padding=True,
                enable_thinking=False,
            )
            if isinstance(out, Mapping) and "input_ids" in out:
                return dict(out)
        except TypeError:
            pass

    tok = getattr(processor, "tokenizer", processor)
    encoded = tok(list(prompt_texts), padding=True, truncation=False, return_tensors="pt")
    out = dict(encoded)
    if any(images_per_row) and callable(processor):
        try:
            mm = processor(text=list(prompt_texts), images=images_per_row, padding=True, return_tensors="pt")
            out = dict(mm)
        except Exception:
            pass
    return out


def prepare_qwen4_decision_batch(
    processor: Any,
    rows: Sequence[Mapping[str, Any]],
    *,
    max_state_chars: int = 0,
    max_seq_len: int | None = None,
    on_overflow: str = "truncate_state",
) -> dict[str, Any]:
    """Batch-prepare 1q or multi-question Qwen4 decision rows with exact token spans.

    Supports ``on_overflow="error"`` (eval mode; raises ``ValueError`` if ``seq_len > max_seq_len``)
    and ``on_overflow="truncate_state"`` (training mode; trims state cleanly so Questions & Options
    are never truncated).
    """
    tokenizer = getattr(processor, "tokenizer", processor)
    max_len_int = int(max_seq_len) if max_seq_len is not None and int(max_seq_len) > 0 else None

    state_budget: int | None = int(max_state_chars) if int(max_state_chars) > 0 else None
    for attempt in range(5):
        convs: list[list[dict[str, Any]]] = []
        prompt_texts: list[str] = []
        metas_per_row: list[list[dict[str, Any]]] = []
        imgs_per_row: list[list[Any]] = []
        for row in rows:
            p_txt, q_meta, imgs = _format_single_row_prompt(
                row,
                max_state_chars=(state_budget if state_budget is not None else 0),
                strip_state=(state_budget == 0),
            )
            content: list[dict[str, Any]] = [{"type": "image", "image": im} for im in imgs]
            content.append({"type": "text", "text": p_txt})
            convs.append([{"role": "user", "content": content}])
            prompt_texts.append(p_txt)
            metas_per_row.append(q_meta)
            imgs_per_row.append(imgs)

        model_inputs = _tokenize_qwen4_conversations(processor, convs, prompt_texts, imgs_per_row)
        seq_len = int(model_inputs["input_ids"].shape[1])
        if max_len_int is None or seq_len <= max_len_int:
            break
        if on_overflow == "error" or attempt == 4 or state_budget == 0:
            raise ValueError(
                f"Input length {seq_len} exceeds max_seq_len={max_len_int} (on_overflow={on_overflow!r})"
            )
        # Shrink state budget aggressively with headroom (down to 0) so Questions & Options always stay intact
        cur_max_state = max(len(_serialize_state_text(r.get("state"))) for r in rows)
        eff_cur = cur_max_state if state_budget is None else min(state_budget, cur_max_state)
        cut_chars = max(256, int((seq_len - max_len_int + 192) * 3.5))
        next_budget = max(0, eff_cur - cut_chars)
        state_budget = 0 if (attempt >= 3 or eff_cur <= 256) else next_budget

    input_ids_list = model_inputs["input_ids"].detach().cpu().tolist()
    attn_tensor = model_inputs.get("attention_mask")
    if attn_tensor is None:
        attn_list = [[1] * len(r) for r in input_ids_list]
    else:
        attn_list = attn_tensor.detach().cpu().tolist()

    question_spans: list[tuple[int, int]] = []
    option_spans: list[list[tuple[int, int]]] = []
    q_types_list: list[int] = []
    opt_keys_all: list[list[str]] = []
    row_indices: list[int] = []
    q_meta_flat: list[dict[str, Any]] = []

    for ri, (ids_row, att_row, p_txt, qm_list) in enumerate(
        zip(input_ids_list, attn_list, prompt_texts, metas_per_row)
    ):
        q_toks, o_toks = _align_byte_spans_to_tokens(tokenizer, ids_row, att_row, p_txt, qm_list)
        for qm, qs, os_list in zip(qm_list, q_toks, o_toks):
            question_spans.append(qs)
            option_spans.append(os_list)
            q_types_list.append(KIND_TO_TYPE_ID.get(qm["kind"], 0))
            opt_keys_all.append(qm["opt_keys"])
            row_indices.append(ri)
            q_meta_flat.append({"row_index": ri, "qid": qm["qid"], "kind": qm["kind"]})

    return {
        "model_inputs": model_inputs,
        "question_spans": question_spans,
        "option_spans": option_spans,
        "q_types": torch.tensor(q_types_list, dtype=torch.long),
        "opt_keys": opt_keys_all,
        "row_indices": row_indices,
        "question_meta": q_meta_flat,
    }


def split_row_into_independent_questions(row: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Expand a 1q or multi-question row into `M` isolated 1-question rows sharing only `[STATE]`/`images`."""
    raw_qs = row.get("questions")
    if raw_qs is None:
        q_entries: list[dict[str, Any]] = [
            {
                "qid": row.get("qid", "q0"),
                "question": row.get("question", ""),
                "options": row.get("options", {}),
                "kind": row.get("kind", "choice"),
                "preserve_option_order": bool(row.get("preserve_option_order", False)),
            }
        ]
    elif isinstance(raw_qs, Mapping):
        q_entries = [{"qid": str(k), **dict(v)} for k, v in raw_qs.items()]
    else:
        q_entries = [dict(q) for q in raw_qs]

    out: list[dict[str, Any]] = []
    for q_spec in q_entries:
        item: dict[str, Any] = {"state": row.get("state"), "questions": [q_spec]}
        if "images" in row:
            item["images"] = row["images"]
        out.append(item)
    return out


def prepare_qwen4_shared_prefix_row(
    processor: Any,
    row: Mapping[str, Any],
    *,
    max_state_chars: int = 0,
    max_seq_len: int | None = None,
    on_overflow: str = "error",
) -> dict[str, Any]:
    """Prepare a multi-question row as a single `[STATE]` prefix + `M` disjoint question suffixes.

    Each question `i` is tokenized and span-aligned identically to `independent` (`1q`) evaluation,
    and `l_common` is the exact longest common token prefix strictly preceding every question/option
    span so `shared_prefix_fork` produces logits mathematically identical to `independent`.
    """
    ind_rows = split_row_into_independent_questions(row)
    ind_batches = [
        prepare_qwen4_decision_batch(
            processor,
            [ind_r],
            max_state_chars=max_state_chars,
            max_seq_len=max_seq_len,
            on_overflow=on_overflow,
        )
        for ind_r in ind_rows
    ]
    if not ind_batches:
        return {
            "l_common": 0,
            "prefix_inputs": {},
            "suffix_inputs_list": [],
            "question_spans": [],
            "option_spans": [],
            "q_types": torch.zeros((0,), dtype=torch.long),
            "opt_keys": [],
            "question_meta": [],
            "independent_batches": [],
        }

    q_spans_abs = [b["question_spans"][0] for b in ind_batches]
    o_spans_abs = [list(b["option_spans"][0]) for b in ind_batches]
    q_types = torch.cat([b["q_types"] for b in ind_batches], dim=0)
    opt_keys = [b["opt_keys"][0] for b in ind_batches]
    q_meta = [b["question_meta"][0] for b in ind_batches]

    def _zero_prefix_payload() -> dict[str, Any]:
        return {
            "l_common": 0,
            "prefix_inputs": {},
            "suffix_inputs_list": [dict(b["model_inputs"]) for b in ind_batches],
            "question_spans": q_spans_abs,
            "option_spans": o_spans_abs,
            "q_types": q_types,
            "opt_keys": opt_keys,
            "question_meta": q_meta,
            "independent_batches": ind_batches,
        }

    ids_seqs: list[list[int]] = []
    mm_seqs: list[list[int] | None] = []
    for b in ind_batches:
        mi = b["model_inputs"]
        ids_t = mi["input_ids"][0]
        attn_t = mi.get("attention_mask")
        if attn_t is not None and not bool(torch.all(attn_t[0] == 1).item()):
            # Fallback safely if a tokenizer emits leading/non-contiguous padding for batch=1
            return _zero_prefix_payload()
        ids_seqs.append(ids_t.detach().cpu().tolist())
        mm_t = mi.get("mm_token_type_ids")
        mm_seqs.append(mm_t[0].detach().cpu().tolist() if mm_t is not None else None)

    min_span_start = min(
        [int(qs[0]) for qs in q_spans_abs]
        + [int(os_[0]) for olist in o_spans_abs for os_ in olist]
    )
    min_seq_len = min(len(s) for s in ids_seqs)
    upper = max(0, min(min_seq_len - 1, min_span_start))

    l_common = 0
    while l_common < upper:
        tok0 = ids_seqs[0][l_common]
        if any(seq[l_common] != tok0 for seq in ids_seqs[1:]):
            break
        if mm_seqs[0] is not None:
            mm0 = mm_seqs[0][l_common]
            if any(mseq is None or mseq[l_common] != mm0 for mseq in mm_seqs[1:]):
                break
        l_common += 1

    # Ensure no multimodal vision tokens lie inside any suffix [l_common:].
    if l_common > 0 and any(mseq is not None and any(v > 0 for v in mseq[l_common:]) for mseq in mm_seqs):
        l_common = 0

    if l_common <= 0:
        return _zero_prefix_payload()

    mi0 = ind_batches[0]["model_inputs"]
    prefix_inputs: dict[str, Any] = {
        "input_ids": mi0["input_ids"][:, :l_common].contiguous(),
    }
    if mi0.get("attention_mask") is not None:
        prefix_inputs["attention_mask"] = mi0["attention_mask"][:, :l_common].contiguous()
    else:
        prefix_inputs["attention_mask"] = torch.ones_like(prefix_inputs["input_ids"])
    if mi0.get("mm_token_type_ids") is not None:
        prefix_inputs["mm_token_type_ids"] = mi0["mm_token_type_ids"][:, :l_common].contiguous()
    for mm_key in ("pixel_values", "pixel_values_videos", "image_grid_thw", "video_grid_thw"):
        if mi0.get(mm_key) is not None:
            prefix_inputs[mm_key] = mi0[mm_key]

    suffix_inputs_list: list[dict[str, Any]] = []
    for b in ind_batches:
        mi = b["model_inputs"]
        suf: dict[str, Any] = {
            "input_ids": mi["input_ids"][:, l_common:].contiguous(),
        }
        if mi.get("attention_mask") is not None:
            suf["attention_mask"] = mi["attention_mask"][:, l_common:].contiguous()
        else:
            suf["attention_mask"] = torch.ones_like(suf["input_ids"])
        if mi.get("mm_token_type_ids") is not None:
            suf["mm_token_type_ids"] = mi["mm_token_type_ids"][:, l_common:].contiguous()
        suffix_inputs_list.append(suf)

    suf_q_spans = [(qs[0] - l_common, qs[1] - l_common) for qs in q_spans_abs]
    suf_o_spans = [[(os_[0] - l_common, os_[1] - l_common) for os_ in olist] for olist in o_spans_abs]

    return {
        "l_common": l_common,
        "prefix_inputs": prefix_inputs,
        "suffix_inputs_list": suffix_inputs_list,
        "question_spans": suf_q_spans,
        "option_spans": suf_o_spans,
        "q_types": q_types,
        "opt_keys": opt_keys,
        "question_meta": q_meta,
        "independent_batches": ind_batches,
    }


def _backbone_has_linear_attention(backbone: nn.Module) -> bool:
    """Return True if backbone config declares linear/DeltaNet/recurrent layers."""
    cfg = getattr(backbone, "config", None)
    if cfg is None:
        return False
    text_cfg = getattr(cfg, "text_config", cfg)
    layer_types = getattr(text_cfg, "layer_types", None)
    if layer_types is None:
        layer_types = getattr(cfg, "layer_types", None)
    if not layer_types:
        return False
    return any(
        any(tok in str(lt).lower() for tok in ("linear", "delta", "mamba", "recurrent"))
        for lt in layer_types
    )


def build_shared_state_isolated_attention_mask(
    prefix_len: int,
    branch_lengths: Sequence[int],
    *,
    prefix_attention_mask: torch.Tensor | None = None,
    branch_attention_masks: Sequence[torch.Tensor | None] | None = None,
    dtype: torch.dtype = torch.float32,
    device: torch.device | None = None,
) -> torch.Tensor:
    """Build 4D `[1, 1, L_total, L_total]` additive causal-prefix + block-diagonal suffix mask.

    Allowed entries hold ``0.0`` and disallowed entries hold ``torch.finfo(dtype).min``:
      * Prefix tokens ``[0..prefix_len)`` attend causally within ``[0..prefix_len)``.
      * Each branch ``i`` attends to all valid prefix tokens ``[0..prefix_len)`` AND causally
        within branch ``i`` ``[offset_i..offset_i + len_i)``.
      * Cross-branch attention (branch ``i`` to branch ``j != i``) is masked out (``min``).
    """
    if int(prefix_len) < 0:
        raise ValueError(f"prefix_len must be >= 0, got {prefix_len}")
    b_lens = [int(bl) for bl in branch_lengths]
    if any(bl < 0 for bl in b_lens):
        raise ValueError(f"branch_lengths must be >= 0, got {b_lens}")
    if not dtype.is_floating_point:
        raise ValueError(f"Additive attention mask requires floating dtype, got {dtype}")
    if branch_attention_masks is not None and len(branch_attention_masks) != len(b_lens):
        raise ValueError(
            f"branch_attention_masks length {len(branch_attention_masks)} != len(branch_lengths)={len(b_lens)}"
        )

    p_len = int(prefix_len)
    total_len = p_len + sum(b_lens)
    if total_len == 0:
        return torch.zeros((1, 1, 0, 0), dtype=dtype, device=device)

    allowed = torch.zeros((total_len, total_len), dtype=torch.bool, device=device)
    if p_len > 0:
        allowed[:p_len, :p_len] = torch.tril(torch.ones((p_len, p_len), dtype=torch.bool, device=device))

    offset = p_len
    for b_len in b_lens:
        if b_len > 0:
            if p_len > 0:
                allowed[offset : offset + b_len, :p_len] = True
            allowed[offset : offset + b_len, offset : offset + b_len] = torch.tril(
                torch.ones((b_len, b_len), dtype=torch.bool, device=device)
            )
        offset += b_len

    valid_chunks: list[torch.Tensor] = []
    if p_len > 0:
        if prefix_attention_mask is not None:
            valid_chunks.append(prefix_attention_mask.to(device=device, dtype=torch.bool).reshape(-1)[:p_len])
        else:
            valid_chunks.append(torch.ones((p_len,), dtype=torch.bool, device=device))
    for i, b_len in enumerate(b_lens):
        if b_len == 0:
            continue
        b_mask = branch_attention_masks[i] if branch_attention_masks is not None else None
        if b_mask is not None:
            valid_chunks.append(b_mask.to(device=device, dtype=torch.bool).reshape(-1)[:b_len])
        else:
            valid_chunks.append(torch.ones((b_len,), dtype=torch.bool, device=device))

    key_valid = torch.cat(valid_chunks, dim=0)
    allowed = allowed & key_valid.unsqueeze(0)
    # Keep self-attention on masked query positions so softmax never produces NaNs.
    diag = torch.eye(total_len, dtype=torch.bool, device=device)
    allowed = allowed | (diag & (~key_valid).unsqueeze(1))

    masked_val = float(torch.finfo(dtype).min)
    zeros = torch.zeros((1, 1, total_len, total_len), dtype=dtype, device=device)
    negs = torch.full((1, 1, total_len, total_len), masked_val, dtype=dtype, device=device)
    return torch.where(allowed.unsqueeze(0).unsqueeze(0), zeros, negs)


def build_shared_state_isolated_position_ids(
    prefix_len: int,
    branch_lengths: Sequence[int],
    *,
    rope_delta: int = 0,
    device: torch.device | None = None,
) -> torch.Tensor:
    """Build `[1, L_total]` RoPE `position_ids` resetting every branch to `[prefix_len .. prefix_len + L_i)`.

    Prefix positions span ``0 .. prefix_len - 1``, and every branch ``i`` restarts at
    ``prefix_len + rope_delta`` so its RoPE coordinates match isolated ``[STATE] + [branch_i]``.
    """
    if int(prefix_len) < 0:
        raise ValueError(f"prefix_len must be >= 0, got {prefix_len}")
    b_lens = [int(bl) for bl in branch_lengths]
    if any(bl < 0 for bl in b_lens):
        raise ValueError(f"branch_lengths must be >= 0, got {b_lens}")

    p_len = int(prefix_len)
    parts: list[torch.Tensor] = []
    if p_len > 0:
        parts.append(torch.arange(0, p_len, dtype=torch.long, device=device))
    for b_len in b_lens:
        if b_len > 0:
            parts.append(torch.arange(p_len, p_len + b_len, dtype=torch.long, device=device) + int(rope_delta))
    if not parts:
        return torch.zeros((1, 0), dtype=torch.long, device=device)
    return torch.cat(parts, dim=0).unsqueeze(0)


def build_shared_state_isolated_inputs(
    *,
    prefix_inputs: Mapping[str, Any],
    suffix_inputs_list: Sequence[Mapping[str, Any]],
    question_spans: Sequence[tuple[int, int]],
    option_spans: Sequence[Sequence[tuple[int, int]]],
    rope_delta: int = 0,
    mask_dtype: torch.dtype = torch.float32,
) -> dict[str, Any]:
    """Assemble concatenated single-pass isolated `model_inputs` and global spans from prefix + branches."""
    pref_ids = prefix_inputs.get("input_ids")
    if pref_ids is None or int(pref_ids.shape[1]) == 0:
        raise ValueError("build_shared_state_isolated_inputs requires non-empty prefix_inputs['input_ids']")
    if int(pref_ids.shape[0]) != 1:
        raise ValueError(f"Expected unbatched prefix batch size 1, got {int(pref_ids.shape[0])}")
    q_count = len(question_spans)
    if len(suffix_inputs_list) != q_count or len(option_spans) != q_count:
        raise ValueError("Mismatch among suffix_inputs_list, question_spans, and option_spans lengths")

    dev = pref_ids.device
    p_len = int(pref_ids.shape[1])
    suf_ids_list: list[torch.Tensor] = []
    suf_masks_list: list[torch.Tensor | None] = []
    branch_lengths: list[int] = []
    for suf_in in suffix_inputs_list:
        s_ids = suf_in["input_ids"].to(device=dev)
        if int(s_ids.shape[0]) != 1:
            raise ValueError(f"Expected unbatched suffix batch size 1, got {int(s_ids.shape[0])}")
        suf_ids_list.append(s_ids)
        s_mask = suf_in.get("attention_mask")
        suf_masks_list.append(s_mask.to(device=dev) if s_mask is not None else None)
        branch_lengths.append(int(s_ids.shape[1]))

    all_ids = torch.cat([pref_ids, *suf_ids_list], dim=1)
    p_mask = prefix_inputs.get("attention_mask")
    mask_4d = build_shared_state_isolated_attention_mask(
        p_len,
        branch_lengths,
        prefix_attention_mask=(p_mask.to(device=dev) if p_mask is not None else None),
        branch_attention_masks=suf_masks_list,
        dtype=mask_dtype,
        device=dev,
    )
    pos_ids = build_shared_state_isolated_position_ids(
        p_len,
        branch_lengths,
        rope_delta=int(rope_delta),
        device=dev,
    )

    model_inputs: dict[str, Any] = {
        "input_ids": all_ids,
        "attention_mask": mask_4d,
        "position_ids": pos_ids,
    }
    if prefix_inputs.get("mm_token_type_ids") is not None:
        p_mm = prefix_inputs["mm_token_type_ids"].to(device=dev)
        mm_parts = [p_mm]
        for suf_in, s_ids in zip(suffix_inputs_list, suf_ids_list):
            s_mm = suf_in.get("mm_token_type_ids")
            if s_mm is None:
                s_mm = torch.zeros_like(s_ids, dtype=p_mm.dtype)
            mm_parts.append(s_mm.to(device=dev, dtype=p_mm.dtype))
        model_inputs["mm_token_type_ids"] = torch.cat(mm_parts, dim=1)

    for mm_key in ("pixel_values", "pixel_values_videos", "image_grid_thw", "video_grid_thw"):
        if prefix_inputs.get(mm_key) is not None:
            model_inputs[mm_key] = prefix_inputs[mm_key]

    abs_q_spans: list[tuple[int, int]] = []
    abs_o_spans: list[list[tuple[int, int]]] = []
    offset = p_len
    for b_len, qs, olist in zip(branch_lengths, question_spans, option_spans):
        abs_q_spans.append((int(qs[0]) + offset, int(qs[1]) + offset))
        abs_o_spans.append([(int(os_[0]) + offset, int(os_[1]) + offset) for os_ in olist])
        offset += b_len

    return {
        "model_inputs": model_inputs,
        "question_spans": abs_q_spans,
        "option_spans": abs_o_spans,
        "prefix_len": p_len,
        "branch_lengths": branch_lengths,
        "total_tokens": int(all_ids.shape[1]),
    }


def prepare_qwen4_shared_state_isolated_row(
    processor: Any,
    row: Mapping[str, Any],
    *,
    max_state_chars: int = 0,
    max_seq_len: int | None = None,
    on_overflow: str = "error",
    rope_delta: int = 0,
    mask_dtype: torch.dtype = torch.float32,
) -> dict[str, Any]:
    """Prepare a multi-question row for a single-pass shared-state isolated forward."""
    prep = prepare_qwen4_shared_prefix_row(
        processor,
        row,
        max_state_chars=max_state_chars,
        max_seq_len=max_seq_len,
        on_overflow=on_overflow,
    )
    l_common = int(prep["l_common"])
    if l_common <= 0 or not prep["question_spans"]:
        return {
            **prep,
            "isolated_inputs": None,
            "isolated_question_spans": [],
            "isolated_option_spans": [],
            "branch_lengths": [],
            "total_tokens": 0,
        }

    built = build_shared_state_isolated_inputs(
        prefix_inputs=prep["prefix_inputs"],
        suffix_inputs_list=prep["suffix_inputs_list"],
        question_spans=prep["question_spans"],
        option_spans=prep["option_spans"],
        rope_delta=int(rope_delta),
        mask_dtype=mask_dtype,
    )
    if max_seq_len is not None and int(max_seq_len) > 0 and built["total_tokens"] > int(max_seq_len):
        if on_overflow == "error":
            raise ValueError(
                f"Isolated concatenated length {built['total_tokens']} exceeds max_seq_len={int(max_seq_len)}"
            )
    return {
        **prep,
        "isolated_inputs": built["model_inputs"],
        "isolated_question_spans": built["question_spans"],
        "isolated_option_spans": built["option_spans"],
        "branch_lengths": built["branch_lengths"],
        "total_tokens": built["total_tokens"],
    }


__all__ = [
    "CacheCloneError",
    "DEFAULT_QWEN4_MODEL_ID",
    "DEFAULT_QWEN4_QSA_LAYERS",
    "HerbQwen4Clef",
    "HerbQwen4ClefConfig",
    "QWEN4_CLEF_CONFIG_FILENAME",
    "QWEN4_CLEF_HEAD_FILENAME",
    "build_qwen4_clef_param_groups",
    "build_shared_state_isolated_attention_mask",
    "build_shared_state_isolated_inputs",
    "build_shared_state_isolated_position_ids",
    "clone_qwen4_cache",
    "load_qwen4_clef_checkpoint",
    "prepare_qwen4_decision_batch",
    "prepare_qwen4_shared_prefix_row",
    "prepare_qwen4_shared_state_isolated_row",
    "resolve_qwen4_model_trunk",
    "resolve_qwen4_text_layers",
    "save_qwen4_clef_checkpoint",
    "split_row_into_independent_questions",
    "verify_cache_clone_isolation",
]
