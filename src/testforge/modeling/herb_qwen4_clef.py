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
import gc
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
DEFAULT_QWEN4_LORA_TARGETS: tuple[str, ...] = (
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "in_proj_qkv",
    "in_proj_z",
    "out_proj",
)
QWEN4_CLEF_CONFIG_FILENAME = "herb_qwen4_clef_config.json"
QWEN4_CLEF_HEAD_FILENAME = "herb_qwen4_clef_head.safetensors"

_IMAGE_TOKEN_STRIP_RE = re.compile(
    r"<\|(?:image_pad|video_pad|vision_start|vision_end)\|>|<image>|\[image\]",
    re.I,
)


def _resolve_hook_layer_indices(
    num_layers: int,
    layer_types: Sequence[Any],
    scope: str,
) -> list[int]:
    """Resolve hooked backbone layer indices for `'qsa'`, `'all_upper'`, or `'all'`."""
    sc = str(scope or "qsa").strip().lower()
    if sc == "all_upper":
        return list(range(num_layers // 2, num_layers))
    if sc == "all":
        return list(range(num_layers))
    if sc not in ("qsa", "custom"):
        raise ValueError(f"Unsupported hook_layer_scope={scope!r}; expected qsa/all_upper/all/custom")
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
    return qsa_layers


@dataclass
class HerbQwen4ClefConfig:
    """Serialized Clef head, residual `lm_head`, hook-scope, & LoRA architecture specification."""

    backbone_model_id: str = DEFAULT_QWEN4_MODEL_ID
    model_type: str = "qwen4_moe"
    text_hidden_size: int = 2048
    vision_hidden_size: int = 1152
    num_hidden_layers: int = 40
    qsa_layer_indices: list[int] = field(default_factory=lambda: list(DEFAULT_QWEN4_QSA_LAYERS))
    hook_layer_scope: str = "qsa"
    prompt_style: str = "clef_legacy"
    hc_count: int = 4
    head_width: int = 768
    sab_heads: int = 8
    sab_ffn: int = 1536
    per_type_scalar_mix: bool = True
    init_scale: float = 12.0
    max_seq_len: int = 16384
    use_lm_head_residual: bool = False
    lm_head_mode: str = "full"
    truncate_num_layers: int | None = None
    fp32_deltanet_state: bool = False
    alpha_clef_init: float = 0.0
    tau_lm_init: float = 1.0
    use_lora: bool = False
    lora_r: int = 16
    lora_alpha: float = 32.0
    lora_dropout: float = 0.0
    lora_target_modules: list[str] = field(default_factory=lambda: list(DEFAULT_QWEN4_LORA_TARGETS))
    lora_layer_min: int | None = None
    cal_a: list[float] = field(default_factory=lambda: [0.0, 0.0, 0.0])
    cal_b: list[float] = field(default_factory=lambda: [0.0, 0.0, 0.0])
    vision_cal_a: list[float] | None = None
    vision_cal_b: list[float] | None = None

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        for opt_k in ("vision_cal_a", "vision_cal_b", "lora_layer_min", "truncate_num_layers"):
            if payload.get(opt_k) is None:
                payload.pop(opt_k, None)
        return payload

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "HerbQwen4ClefConfig":
        valid = {f.name for f in cls.__dataclass_fields__.values()}
        filtered = {k: v for k, v in data.items() if k in valid}
        if "qsa_layer_indices" in filtered:
            filtered["qsa_layer_indices"] = [int(i) for i in filtered["qsa_layer_indices"]]
        if "lora_target_modules" in filtered and filtered["lora_target_modules"] is not None:
            filtered["lora_target_modules"] = [str(x) for x in filtered["lora_target_modules"]]
        if "truncate_num_layers" in filtered and filtered["truncate_num_layers"] is not None:
            filtered["truncate_num_layers"] = int(filtered["truncate_num_layers"])
        mode = str(filtered.get("lm_head_mode") or "full").strip().lower()
        if mode not in ("none", "option_slice", "full"):
            raise ValueError(f"Unsupported lm_head_mode={mode!r}; expected none/option_slice/full")
        filtered["lm_head_mode"] = mode
        if mode == "none":
            filtered["use_lm_head_residual"] = False
        elif mode == "option_slice":
            filtered["use_lm_head_residual"] = True
        for req_k in ("cal_a", "cal_b"):
            if req_k in filtered:
                filtered[req_k] = _norm_cal3(filtered[req_k])
        for opt_k in ("vision_cal_a", "vision_cal_b"):
            if opt_k in filtered and filtered[opt_k] is not None:
                filtered[opt_k] = _norm_cal3(filtered[opt_k])
        return cls(**filtered)

    @classmethod
    def from_backbone_config(cls, backbone_config: Any, **overrides: Any) -> "HerbQwen4ClefConfig":
        """Infer Qwen4 hooked layer indices, hidden size, Hyper-Connection count, and LoRA defaults."""
        text_cfg = getattr(backbone_config, "text_config", None) or backbone_config
        vis_cfg = getattr(backbone_config, "vision_config", None)
        raw_layers = int(getattr(text_cfg, "num_hidden_layers", 40) or 40)
        trunc_raw = overrides.get("truncate_num_layers")
        num_layers = int(trunc_raw) if trunc_raw is not None else raw_layers
        num_layers = max(1, min(raw_layers, num_layers))
        layer_types = list(getattr(text_cfg, "layer_types", []) or [])[:num_layers]
        scope = str(overrides.get("hook_layer_scope") or "qsa")
        if overrides.get("qsa_layer_indices") is not None:
            hooked_layers = [int(i) for i in overrides["qsa_layer_indices"] if int(i) < num_layers]
        else:
            hooked_layers = _resolve_hook_layer_indices(num_layers, layer_types, scope)
        use_lora = bool(overrides.get("use_lora", False))
        lora_min = overrides.get("lora_layer_min")
        if use_lora and lora_min is None:
            lora_min = num_layers // 2
        lm_mode = str(overrides.get("lm_head_mode") or "full").strip().lower()
        data: dict[str, Any] = {
            "backbone_model_id": str(getattr(backbone_config, "_name_or_path", "") or DEFAULT_QWEN4_MODEL_ID),
            "model_type": str(getattr(backbone_config, "model_type", "qwen4_moe") or "qwen4_moe"),
            "text_hidden_size": int(getattr(text_cfg, "hidden_size", 2048) or 2048),
            "vision_hidden_size": int(vis_cfg_h := int(getattr(vis_cfg, "hidden_size", 1152) or 1152)),
            "num_hidden_layers": num_layers,
            "qsa_layer_indices": hooked_layers,
            "hook_layer_scope": scope,
            "hc_count": max(1, int(getattr(text_cfg, "hc_count", 1) or 1)),
            "lora_layer_min": lora_min,
            "lm_head_mode": lm_mode,
        }
        del vis_cfg_h
        data.update({k: v for k, v in overrides.items() if v is not None})
        data["num_hidden_layers"] = num_layers
        data["qsa_layer_indices"] = hooked_layers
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


def _walk_clone_cache(cache: Any, tensor_fn: Any) -> Any:
    """Deep-clone a cache tree, transforming leaf tensors via `tensor_fn` and verifying isolation."""
    memo: dict[int, Any] = {}

    def _clone(obj: Any) -> Any:
        if isinstance(obj, _IMMUTABLE_CACHE_ATOMS):
            return obj
        if isinstance(obj, torch.Tensor):
            return tensor_fn(obj)
        oid = id(obj)
        if oid in memo:
            return memo[oid]
        if isinstance(obj, tuple):
            vals = [_clone(x) for x in obj]
            res = type(obj)(*vals) if hasattr(obj, "_fields") else tuple(vals)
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

    return _walk_clone_cache(cache, lambda t: t.detach().clone())


def broadcast_qwen4_cache(cache: Any, batch_size: int) -> Any:
    """Broadcast a `B=1` Qwen4 cache to `[batch_size, ...]` with isolated contiguous storage."""
    if cache is None:
        raise CacheCloneError("Cannot broadcast None cache.")
    bsz = max(1, int(batch_size))
    if bsz == 1:
        return clone_qwen4_cache(cache)

    # First isolate via clone_qwen4_cache (handles custom .clone() objects cleanly), then expand batch dim 1 -> bsz.
    base_clone = clone_qwen4_cache(cache)

    def _expand_batch(t: torch.Tensor) -> torch.Tensor:
        if t.ndim >= 2 and int(t.shape[0]) == 1:
            return t.detach().expand(bsz, *t.shape[1:]).clone()
        return t.detach().clone()

    return _walk_clone_cache(base_clone, _expand_batch)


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


def _extract_last_hidden_from_output(out: Any) -> torch.Tensor | None:
    """Extract `last_hidden_state` tensor from `ModelOutput` or mapping if present."""
    lh = getattr(out, "last_hidden_state", None)
    if lh is not None:
        return lh
    if isinstance(out, Mapping):
        return out.get("last_hidden_state")
    return None


class _LoRALinear(nn.Module):
    """Lightweight dependency-free LoRA adapter wrapping a strictly frozen `nn.Linear`."""

    def __init__(
        self,
        base: nn.Linear,
        *,
        r: int = 16,
        lora_alpha: float = 32.0,
        lora_dropout: float = 0.0,
    ) -> None:
        super().__init__()
        if int(r) <= 0:
            raise ValueError(f"LoRA rank r must be > 0, got {r}")
        for p in base.parameters():
            p.requires_grad_(False)
        self.base = base
        self.r = int(r)
        self.lora_alpha = float(lora_alpha)
        self.scaling = float(lora_alpha) / float(self.r)
        self.lora_enabled: bool = True
        self.dropout = nn.Dropout(float(lora_dropout)) if float(lora_dropout) > 0.0 else nn.Identity()

        dev = base.weight.device
        self.lora_A = nn.Parameter(torch.empty((self.r, int(base.in_features)), device=dev, dtype=torch.float32))
        self.lora_B = nn.Parameter(torch.zeros((int(base.out_features), self.r), device=dev, dtype=torch.float32))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        nn.init.zeros_(self.lora_B)

    @property
    def weight(self) -> torch.Tensor:
        return self.base.weight

    @property
    def bias(self) -> torch.Tensor | None:
        return self.base.bias

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base_out = self.base(x)
        if not self.lora_enabled:
            return base_out
        x_d = self.dropout(x).to(dtype=self.lora_A.dtype)
        lora_delta = (x_d @ self.lora_A.t()) @ self.lora_B.t()
        return base_out + (lora_delta * self.scaling).to(dtype=base_out.dtype)


def apply_qwen4_lora(
    backbone: nn.Module,
    *,
    r: int = 16,
    lora_alpha: float = 32.0,
    lora_dropout: float = 0.0,
    target_modules: Sequence[str] = DEFAULT_QWEN4_LORA_TARGETS,
    layer_min: int = 0,
) -> list[str]:
    """Attach `_LoRALinear` adapters to matching `nn.Linear` projections in layers `>= layer_min`."""
    layers = resolve_qwen4_text_layers(backbone)
    target_set = {str(t) for t in target_modules}
    adapted: list[str] = []
    for lidx in range(max(0, int(layer_min)), len(layers)):
        layer_mod = layers[lidx]
        for mod_name, child in list(layer_mod.named_modules()):
            if not mod_name:
                continue
            leaf = mod_name.rsplit(".", 1)[-1]
            if leaf not in target_set or not isinstance(child, nn.Linear):
                continue
            parent_path = mod_name.rsplit(".", 1)[0] if "." in mod_name else ""
            parent = layer_mod.get_submodule(parent_path) if parent_path else layer_mod
            setattr(
                parent,
                leaf,
                _LoRALinear(child, r=int(r), lora_alpha=float(lora_alpha), lora_dropout=float(lora_dropout)),
            )
            adapted.append(f"layers.{lidx}.{mod_name}")
    return adapted


def _iter_lora_modules(backbone: nn.Module) -> Iterable[tuple[str, _LoRALinear]]:
    for name, mod in backbone.named_modules():
        if isinstance(mod, _LoRALinear):
            yield name, mod


def _resolve_lm_head_module(backbone: nn.Module) -> nn.Module | None:
    lm_head = getattr(backbone, "lm_head", None)
    if lm_head is not None:
        return lm_head
    get_out = getattr(backbone, "get_output_embeddings", None)
    if callable(get_out):
        return get_out()
    return None


def drop_backbone_lm_head(backbone: nn.Module) -> int:
    """Physically delete `backbone.lm_head` to eliminate full-vocab memory and compute; return freed params."""
    lm_head = _resolve_lm_head_module(backbone)
    freed = sum(int(p.numel()) for p in lm_head.parameters()) if lm_head is not None else 0
    if hasattr(backbone, "lm_head"):
        setattr(backbone, "lm_head", None)
    inner = getattr(backbone, "model", None)
    if inner is not None and hasattr(inner, "lm_head"):
        setattr(inner, "lm_head", None)
    if hasattr(backbone, "set_output_embeddings"):
        try:
            backbone.set_output_embeddings(None)
        except Exception:
            pass
    gc.collect()
    return freed


def offload_qwen4_ple_embeddings_to_cpu(backbone: nn.Module) -> tuple[int, int]:
    """Keep frozen `ngram_embedding` PLE lookup tables on CPU RAM (`0` GPU VRAM) and return `(modules, params)`."""
    n_mods = 0
    n_params = 0
    for _name, mod in backbone.named_modules():
        emb = getattr(mod, "ngram_embedding", None)
        if emb is None or not isinstance(emb, nn.Module):
            continue
        for p in emb.parameters():
            p.requires_grad_(False)
            n_params += int(p.numel())
        emb.to(device="cpu")
        n_mods += 1
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return n_mods, n_params


def move_qwen4_backbone_to_device(
    backbone: nn.Module,
    device: torch.device | str,
    *,
    offload_ple_to_cpu: bool = False,
) -> tuple[int, int]:
    """Move Qwen4 trunk to `device` while optionally keeping massive `ngram_embedding` tables on CPU RAM."""
    dev = torch.device(device)
    if not offload_ple_to_cpu or dev.type == "cpu":
        backbone.to(dev)
        return (0, 0)
    ple_embs: list[tuple[nn.Module, torch.Tensor]] = []
    n_mods = 0
    n_params = 0
    for mod in backbone.modules():
        emb = getattr(mod, "ngram_embedding", None)
        if isinstance(emb, nn.Module):
            for p in emb.parameters():
                p.requires_grad_(False)
                n_params += int(p.numel())
            emb.to(device="cpu")
            ple_embs.append((mod, emb))
            setattr(mod, "ngram_embedding", None)
            n_mods += 1
    try:
        backbone.to(dev)
    finally:
        for mod, emb in ple_embs:
            setattr(mod, "ngram_embedding", emb)
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return n_mods, n_params


def collect_canonical_option_token_ids(
    tokenizer: Any,
    extra_token_ids: Iterable[int] = (),
) -> list[int]:
    """Collect sorted unique single-token vocabulary IDs for canonical System One options (`A..Z`, `TRUE/FALSE`)."""
    candidates = [chr(65 + i) for i in range(26)] + [f" {chr(65 + i)}" for i in range(26)]
    candidates += ["True", "False", " True", " False", "TRUE", "FALSE", "Yes", "No", " Yes", " No"]
    ids: set[int] = {int(t) for t in extra_token_ids if int(t) >= 0}
    if hasattr(tokenizer, "encode"):
        for text in candidates:
            enc = [int(t) for t in tokenizer.encode(text, add_special_tokens=False)]
            if len(enc) == 1 and enc[0] >= 0:
                ids.add(enc[0])
    return sorted(ids)


def extract_option_lm_slice(
    backbone: nn.Module,
    token_ids: Sequence[int],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """Extract FP32 `(slice_token_ids, slice_weight, slice_bias)` strictly for `token_ids` from `lm_head`."""
    lm_head = _resolve_lm_head_module(backbone)
    if lm_head is None:
        raise RuntimeError("Cannot extract option_slice: backbone has no `lm_head`.")
    weight = getattr(lm_head, "weight", None)
    if weight is None:
        raise RuntimeError(f"lm_head {type(lm_head).__name__} has no `.weight` parameter.")
    vocab_sz = int(weight.shape[0])
    clean_ids = sorted({int(t) for t in token_ids if 0 <= int(t) < vocab_sz})
    if not clean_ids:
        raise ValueError("extract_option_lm_slice resolved 0 valid option token IDs.")
    idx_t = torch.tensor(clean_ids, dtype=torch.long, device=weight.device)
    w_slice = weight.detach().index_select(0, idx_t).float().cpu().contiguous()
    bias = getattr(lm_head, "bias", None)
    b_slice = bias.detach().index_select(0, idx_t).float().cpu().contiguous() if bias is not None else None
    return torch.tensor(clean_ids, dtype=torch.long), w_slice, b_slice


def compute_option_logprobs_from_slice(
    hidden_vecs: torch.Tensor,
    option_token_ids: torch.Tensor,
    opt_mask: torch.Tensor,
    slice_token_ids: torch.Tensor,
    slice_weight: torch.Tensor,
    slice_bias: torch.Tensor | None = None,
) -> torch.Tensor:
    """Compute option logits `z_lm` (`[Q, K_max]`) strictly from compact sliced `lm_head` rows (`0` 248K matmul)."""
    dev = hidden_vecs.device
    q_count = int(hidden_vecs.shape[0])
    max_k = int(opt_mask.shape[1])
    if q_count == 0:
        return torch.zeros((0, max_k), dtype=torch.float32, device=dev)
    w = slice_weight.to(device=dev, dtype=torch.float32)
    b = slice_bias.to(device=dev, dtype=torch.float32) if slice_bias is not None else None
    slice_logits = hidden_vecs.float() @ w.t()
    if b is not None:
        slice_logits = slice_logits + b.unsqueeze(0)
    # Normalize over the active slice only for numerical stability; constant offset cancels identically in softmax / log-odds.
    slice_lp = slice_logits - torch.logsumexp(slice_logits, dim=-1, keepdim=True)

    id_to_col = {int(tid): col for col, tid in enumerate(slice_token_ids.tolist())}
    toks = option_token_ids.to(device="cpu", dtype=torch.long)
    if toks.ndim == 2:
        toks = toks.unsqueeze(-1)
    k_tok = min(max_k, int(toks.shape[1]))
    n_var = int(toks.shape[2])
    mapped = torch.full((q_count, k_tok, n_var), -1, dtype=torch.long)
    tok_list = toks[:, :k_tok, :].tolist()
    for qi in range(q_count):
        for oi in range(k_tok):
            for vi in range(n_var):
                col = id_to_col.get(int(tok_list[qi][oi][vi]))
                if col is not None:
                    mapped[qi, oi, vi] = col
    mapped = mapped.to(device=dev)
    valid_var = mapped >= 0
    safe_cols = mapped.clamp(min=0, max=max(0, int(slice_lp.shape[-1]) - 1))
    gathered = torch.gather(
        slice_lp.unsqueeze(1).unsqueeze(2).expand(q_count, k_tok, n_var, int(slice_lp.shape[-1])),
        dim=-1,
        index=safe_cols.unsqueeze(-1),
    ).squeeze(-1)
    gathered = gathered.masked_fill(~valid_var, -1e9)
    opt_lp_raw = torch.logsumexp(gathered, dim=-1)
    has_any_var = valid_var.any(dim=-1)

    out = torch.full((q_count, max_k), -1e9, dtype=torch.float32, device=dev)
    for qi in range(q_count):
        k_valid = int(opt_mask[qi].sum().item())
        if k_valid > 0:
            kk = min(k_valid, k_tok)
            vals = opt_lp_raw[qi, :kk]
            out[qi, :kk] = torch.where(has_any_var[qi, :kk], vals, vals.new_full((kk,), -1e9))
        elif k_tok >= 2 and bool(has_any_var[qi, 0].item()) and bool(has_any_var[qi, 1].item()):
            out[qi, 0] = opt_lp_raw[qi, 0] - opt_lp_raw[qi, 1]
    return out


def truncate_qwen4_backbone_layers(backbone: nn.Module, num_layers: int) -> list[str]:
    """Truncate Qwen4 decoder layers to `layers[:num_layers]`, update config metadata, and free pruned VRAM."""
    trunk = resolve_qwen4_model_trunk(backbone)
    lm = trunk.language_model
    layers = resolve_qwen4_text_layers(backbone)
    keep = max(1, int(num_layers))
    if keep > len(layers):
        raise ValueError(f"Cannot truncate {len(layers)} layers to {keep}")
    if keep < len(layers):
        lm.layers = nn.ModuleList(list(layers)[:keep])
    kept_types: list[str] = []
    for holder in (backbone, trunk, lm):
        cfg = getattr(holder, "config", None)
        if cfg is None:
            continue
        text_cfg = getattr(cfg, "text_config", None)
        for sub_cfg in (cfg, text_cfg):
            if sub_cfg is None:
                continue
            if hasattr(sub_cfg, "num_hidden_layers"):
                sub_cfg.num_hidden_layers = keep
            lt = getattr(sub_cfg, "layer_types", None)
            if isinstance(lt, (list, tuple)):
                trimmed = list(lt)[:keep]
                sub_cfg.layer_types = trimmed
                if not kept_types:
                    kept_types = [str(x) for x in trimmed]
    gc.collect()
    return kept_types


def enable_fp32_deltanet_state(backbone: nn.Module, *, cast_weights: bool = True) -> int:
    """Wrap GatedDeltaNet linear-attention layers so conv/recurrent state and scan execute in FP32."""
    layers = resolve_qwen4_text_layers(backbone)
    wrapped = 0
    for layer in layers:
        for _name, mod in layer.named_modules():
            is_gdn = "gateddeltanet" in type(mod).__name__.lower() or (
                hasattr(mod, "in_proj_qkv") and hasattr(mod, "conv1d")
            )
            if not is_gdn or getattr(mod, "_herb_fp32_state_wrapped", False):
                continue
            if cast_weights:
                has_nonfloat = any(not p.is_floating_point() for p in mod.parameters())
                if not has_nonfloat:
                    mod.float()
            orig_fwd = mod.forward

            def _fp32_fwd(*args: Any, _orig=orig_fwd, _mod=mod, **kwargs: Any) -> Any:
                h_in = args[0] if args else kwargs.get("hidden_states")
                orig_dtype = h_in.dtype if isinstance(h_in, torch.Tensor) else torch.bfloat16
                cache_obj = kwargs.get("cache") or kwargs.get("past_key_values")
                lidx = getattr(_mod, "layer_idx", None)
                if cache_obj is not None and lidx is not None and hasattr(cache_obj, "layers") and lidx < len(cache_obj.layers):
                    clayer = cache_obj.layers[lidx]
                    for attr_name in ("conv_states", "recurrent_states"):
                        st_obj = getattr(clayer, attr_name, None)
                        if isinstance(st_obj, list):
                            for si, st_val in enumerate(st_obj):
                                if isinstance(st_val, torch.Tensor) and st_val.is_floating_point() and st_val.dtype != torch.float32:
                                    st_obj[si] = st_val.float()
                        elif isinstance(st_obj, dict):
                            for si, st_val in list(st_obj.items()):
                                if si == 0 and isinstance(st_val, torch.Tensor) and st_val.is_floating_point() and st_val.dtype != torch.float32:
                                    st_obj[si] = st_val.float()
                new_args = tuple(a.float() if isinstance(a, torch.Tensor) and a.is_floating_point() else a for a in args)
                new_kwargs = dict(kwargs)
                if isinstance(new_kwargs.get("hidden_states"), torch.Tensor):
                    new_kwargs["hidden_states"] = new_kwargs["hidden_states"].float()
                dev_type = h_in.device.type if isinstance(h_in, torch.Tensor) else "cpu"
                with torch.autocast(device_type=dev_type, enabled=False):
                    out = _orig(*new_args, **new_kwargs)
                if isinstance(out, tuple):
                    first = out[0].to(dtype=orig_dtype) if isinstance(out[0], torch.Tensor) else out[0]
                    return (first, *out[1:])
                return out.to(dtype=orig_dtype) if isinstance(out, torch.Tensor) else out

            mod.forward = _fp32_fwd  # type: ignore[method-assign]
            mod._herb_fp32_state_wrapped = True
            wrapped += 1
    return wrapped


def _format_qwen4_state_text(state: Any) -> str:
    """Format a row's `state` identically to Qwen4 zero-shot `format_state_text` (leaves EG2 untouched)."""
    if state is None or state == "" or state == {}:
        return ""
    if isinstance(state, str):
        return state.strip()
    return json.dumps(state, ensure_ascii=False, separators=(",", ":"))


def _option_codes_for_count(k: int) -> list[str]:
    """Return canonical option letter codes (`A..Z` for `k<=26`, fixed-width base-26 above)."""
    alpha = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    if k <= 26:
        return [alpha[i] for i in range(max(0, int(k)))]
    base = 26
    width = 2
    while (base**width) < k:
        width += 1
    codes: list[str] = []
    for idx in range(k):
        rem = idx
        chars: list[str] = []
        for _ in range(width):
            chars.append(alpha[rem % base])
            rem //= base
        codes.append("".join(reversed(chars)))
    return codes


def build_option_token_ids_tensor(
    tokenizer: Any,
    opt_keys_list: Sequence[Sequence[str]],
    q_types: torch.Tensor,
    *,
    device: torch.device | str | None = None,
) -> torch.Tensor | None:
    """Build `[Q, max_k, 2]` canonical option-code token IDs (`'A'` / `' A'`) when `tokenizer` supports `.encode`."""
    if not hasattr(tokenizer, "encode") or not opt_keys_list:
        return None
    q_count = len(opt_keys_list)
    max_k = max(max((len(ks) for ks in opt_keys_list), default=1), 2)
    out = torch.full((q_count, max_k, 2), -1, dtype=torch.long)
    any_valid = False
    for qi, keys in enumerate(opt_keys_list):
        is_noul = int(q_types[qi].item()) == 2
        if is_noul and keys:
            # Zero-shot Qwen4 prompt labels TRUE="A" and FALSE="B"; align slots cleanly to `keys` (`["false","true"]` or `["true","false"]`).
            codes = [
                ("A" if str(k).strip().lower() in ("true", "yes", "1", "t", "y") else "B")
                for k in keys
            ]
        else:
            codes = ["B", "A"] if (is_noul or len(keys) == 0) else _option_codes_for_count(len(keys))
        for oi, code in enumerate(codes[:max_k]):
            for vi, variant in enumerate((code, f" {code}")):
                ids = [int(t) for t in tokenizer.encode(variant, add_special_tokens=False)]
                if len(ids) == 1:
                    out[qi, oi, vi] = ids[0]
                    any_valid = True
    if not any_valid:
        return None
    return out.to(device=device) if device is not None else out


def compute_option_logprobs_from_vocab_logits(
    vocab_logits: torch.Tensor,
    option_token_ids: torch.Tensor,
    opt_mask: torch.Tensor,
    q_types: torch.Tensor | None = None,
) -> torch.Tensor:
    """Extract canonical option logprobs `z_lm` (`[Q, K_max]`) from `[Q, V]` vocab logits.

    Supports both ``[Q, K_max]`` single-token IDs and ``[Q, K_max, V_var]`` multi-variant IDs
    (padded with ``< 0``). For ``noul`` binary rows (where ``opt_mask[i, 0] == False``) with 2
    token IDs ``[true_id, false_id]``, stores exact log-odds ``log_p(true) - log_p(false)`` at
    index ``0`` so ``sigmoid(z_lm[i, 0]) == softmax([log_p_true, log_p_false])[0]``.
    """
    dev = vocab_logits.device
    q_count, vocab_sz = vocab_logits.shape
    max_k = int(opt_mask.shape[1])
    toks = option_token_ids.to(device=dev, dtype=torch.long)
    if toks.ndim == 2:
        toks = toks.unsqueeze(-1)
    if int(toks.shape[0]) != q_count or int(toks.shape[1]) < 1:
        raise ValueError(f"option_token_ids shape {tuple(toks.shape)} incompatible with Q={q_count}, K={max_k}")

    log_probs = torch.log_softmax(vocab_logits.float(), dim=-1)
    k_tok = min(max_k, int(toks.shape[1]))
    safe_toks = toks[:, :k_tok, :].clamp(min=0, max=max(0, vocab_sz - 1))
    valid_var = toks[:, :k_tok, :] >= 0
    gathered = torch.gather(
        log_probs.unsqueeze(1).unsqueeze(2).expand(q_count, k_tok, int(toks.shape[2]), vocab_sz),
        dim=-1,
        index=safe_toks.unsqueeze(-1),
    ).squeeze(-1)
    gathered = gathered.masked_fill(~valid_var, -1e9)
    opt_lp_raw = torch.logsumexp(gathered, dim=-1)
    has_any_var = valid_var.any(dim=-1)

    out = torch.full((q_count, max_k), -1e9, dtype=torch.float32, device=dev)
    for qi in range(q_count):
        k_valid = int(opt_mask[qi].sum().item())
        if k_valid > 0:
            kk = min(k_valid, k_tok)
            vals = opt_lp_raw[qi, :kk]
            out[qi, :kk] = torch.where(has_any_var[qi, :kk], vals, vals.new_full((kk,), -1e9))
        elif k_tok >= 2 and bool(has_any_var[qi, 0].item()) and bool(has_any_var[qi, 1].item()):
            # Canonical binary log-odds for noul [TRUE, FALSE]
            out[qi, 0] = opt_lp_raw[qi, 0] - opt_lp_raw[qi, 1]
    return out


class HerbQwen4Clef(nn.Module):
    """Frozen/LoRA Qwen4-35B-A3B QSA-tapped backbone paired with FP32 ``HybridSetAttentionHead``."""

    def __init__(
        self,
        backbone: nn.Module,
        config: HerbQwen4ClefConfig | None = None,
        *,
        tokenizer: Any = None,
        drop_lm_head_if_none: bool = True,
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

        if self.config.truncate_num_layers is not None:
            truncate_qwen4_backbone_layers(self.backbone, int(self.config.truncate_num_layers))
            self.config.qsa_layer_indices = [
                int(i) for i in self.config.qsa_layer_indices if int(i) < int(self.config.truncate_num_layers)
            ]

        layers = resolve_qwen4_text_layers(self.backbone)
        if not self.config.qsa_layer_indices:
            raise ValueError("qsa_layer_indices cannot be empty")
        if max(self.config.qsa_layer_indices) >= len(layers) or min(self.config.qsa_layer_indices) < 0:
            raise ValueError(
                f"qsa_layer_indices {self.config.qsa_layer_indices} out of range for {len(layers)} layers"
            )

        self.fp32_deltanet_wrapped = 0
        if self.config.fp32_deltanet_state:
            self.fp32_deltanet_wrapped = enable_fp32_deltanet_state(self.backbone)

        self.register_buffer("option_lm_token_ids", None, persistent=False)
        self.register_buffer("option_lm_weight", None, persistent=False)
        self.register_buffer("option_lm_bias", None, persistent=False)
        self.register_buffer("teacher_lm_token_ids", None, persistent=False)
        self.register_buffer("teacher_lm_weight", None, persistent=False)
        self.register_buffer("teacher_lm_bias", None, persistent=False)

        if self.config.lm_head_mode == "option_slice" and tokenizer is not None and _resolve_lm_head_module(self.backbone) is not None:
            tids = collect_canonical_option_token_ids(tokenizer)
            tok_t, w_t, b_t = extract_option_lm_slice(self.backbone, tids)
            self.set_option_lm_slice(tok_t, w_t, b_t)
            drop_backbone_lm_head(self.backbone)
        elif self.config.lm_head_mode == "none" and drop_lm_head_if_none:
            drop_backbone_lm_head(self.backbone)

        self.adapted_lora_modules: list[str] = []
        if self.config.use_lora:
            layer_min = (
                int(self.config.lora_layer_min)
                if self.config.lora_layer_min is not None
                else (len(layers) // 2)
            )
            self.adapted_lora_modules = apply_qwen4_lora(
                self.backbone,
                r=int(self.config.lora_r),
                lora_alpha=float(self.config.lora_alpha),
                lora_dropout=float(self.config.lora_dropout),
                target_modules=self.config.lora_target_modules,
                layer_min=layer_min,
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

        if self.config.use_lm_head_residual:
            self.alpha_clef: nn.Parameter | None = nn.Parameter(
                torch.tensor(float(self.config.alpha_clef_init), dtype=torch.float32)
            )
            self.tau_lm: nn.Parameter | None = nn.Parameter(
                torch.tensor(float(self.config.tau_lm_init), dtype=torch.float32)
            )
        else:
            self.register_parameter("alpha_clef", None)
            self.register_parameter("tau_lm", None)

    def set_option_lm_slice(
        self,
        token_ids: torch.Tensor,
        weight: torch.Tensor,
        bias: torch.Tensor | None = None,
        *,
        teacher_only: bool = False,
    ) -> None:
        """Attach compact option-token lm_head slice weights (optionally strictly for KL teacher targets)."""
        dev = self.device if hasattr(self, "head") else weight.device
        t_t = token_ids.to(device=dev, dtype=torch.long).contiguous()
        w_t = weight.to(device=dev, dtype=torch.float32).contiguous()
        b_t = bias.to(device=dev, dtype=torch.float32).contiguous() if bias is not None else None
        if teacher_only:
            self.teacher_lm_token_ids = t_t
            self.teacher_lm_weight = w_t
            self.teacher_lm_bias = b_t
        else:
            self.option_lm_token_ids = t_t
            self.option_lm_weight = w_t
            self.option_lm_bias = b_t

    def _has_active_lm_reader(self) -> bool:
        return (self.option_lm_weight is not None and self.option_lm_token_ids is not None) or (
            _resolve_lm_head_module(self.backbone) is not None
        )

    def _has_teacher_lm_slice(self) -> bool:
        return self.teacher_lm_weight is not None and self.teacher_lm_token_ids is not None

    def _score_hidden_with_lm_or_slice(
        self,
        h_vecs: torch.Tensor,
        option_token_ids: torch.Tensor,
        opt_mask: torch.Tensor,
        qt: torch.Tensor,
        *,
        teacher_only: bool = False,
    ) -> torch.Tensor:
        """Compute canonical option logprobs via compact `option_slice` or full `lm_head`."""
        head_dev = qt.device
        if int(h_vecs.shape[0]) == 0:
            return torch.zeros_like(opt_mask, dtype=torch.float32, device=head_dev)
        if teacher_only:
            assert self.teacher_lm_token_ids is not None and self.teacher_lm_weight is not None
            return compute_option_logprobs_from_slice(
                h_vecs.detach().to(device=head_dev),
                option_token_ids.to(device=head_dev),
                opt_mask,
                self.teacher_lm_token_ids,
                self.teacher_lm_weight,
                self.teacher_lm_bias,
            )
        if self.option_lm_weight is not None and self.option_lm_token_ids is not None:
            return compute_option_logprobs_from_slice(
                h_vecs.detach().to(device=head_dev),
                option_token_ids.to(device=head_dev),
                opt_mask,
                self.option_lm_token_ids,
                self.option_lm_weight,
                self.option_lm_bias,
            )
        lm_head = _resolve_lm_head_module(self.backbone)
        if lm_head is None:
            raise RuntimeError("use_lm_head_residual=True requires backbone lm_head or option_slice weights")
        with torch.no_grad():
            vocab_logits = lm_head(h_vecs.detach())
        return compute_option_logprobs_from_vocab_logits(
            vocab_logits.to(device=head_dev),
            option_token_ids.to(device=head_dev),
            opt_mask,
            qt,
        )

    def train(self, mode: bool = True) -> "HerbQwen4Clef":
        """Toggle head & LoRA train/eval while keeping the frozen base backbone in eval mode."""
        self.training = bool(mode)
        self.head.train(mode)
        self.backbone.eval()
        for _, lora_mod in _iter_lora_modules(self.backbone):
            lora_mod.dropout.train(bool(mode))
        return self

    @property
    def device(self) -> torch.device:
        return next(self.head.parameters()).device

    def param_counts(self) -> dict[str, int]:
        backbone_total = sum(p.numel() for p in self.backbone.parameters())
        backbone_lora_trainable = sum(
            p.numel()
            for _, mod in _iter_lora_modules(self.backbone)
            for p in (mod.lora_A, mod.lora_B)
            if p.requires_grad
        )
        backbone_all_trainable = sum(p.numel() for p in self.backbone.parameters() if p.requires_grad)
        backbone_base_trainable = int(backbone_all_trainable - backbone_lora_trainable)
        head_trainable = sum(p.numel() for p in self.head.parameters() if p.requires_grad)
        if self.alpha_clef is not None and self.alpha_clef.requires_grad:
            head_trainable += int(self.alpha_clef.numel())
        if self.tau_lm is not None and self.tau_lm.requires_grad:
            head_trainable += int(self.tau_lm.numel())
        return {
            "backbone_total": int(backbone_total),
            "backbone_trainable": int(backbone_base_trainable),
            "backbone_base_trainable": int(backbone_base_trainable),
            "backbone_lora_trainable": int(backbone_lora_trainable),
            "head_trainable": int(head_trainable),
        }

    def _has_trainable_lora(self) -> bool:
        return bool(self.adapted_lora_modules) and any(
            p.requires_grad
            for _, mod in _iter_lora_modules(self.backbone)
            for p in (mod.lora_A, mod.lora_B)
        )

    def forward_backbone_qsa_cached(
        self,
        model_inputs: Mapping[str, Any],
        *,
        use_cache: bool = True,
        cache: Any = None,
        capture_last_hidden: bool = False,
    ) -> tuple[list[torch.Tensor], Any, int] | tuple[list[torch.Tensor], Any, int, torch.Tensor | None]:
        """Run trunk under `no_grad` (or LoRA grad when training), hooking target layers + optional cache."""
        trunk = resolve_qwen4_model_trunk(self.backbone)
        layers = resolve_qwen4_text_layers(self.backbone)
        qsa_indices = list(self.config.qsa_layer_indices)
        hidden_size = int(self.config.text_hidden_size)
        hc_count = int(self.config.hc_count)
        use_lora_grad = self.training and torch.is_grad_enabled() and self._has_trainable_lora()

        captured: dict[int, torch.Tensor] = {}
        handles: list[Any] = []

        def _make_hook(layer_idx: int):
            def _hook(_mod: nn.Module, _inp: Any, out: Any) -> None:
                raw = out[0] if isinstance(out, tuple) else out
                folded = _fold_hyper_connections(raw, hidden_size=hidden_size, hc_count=hc_count)
                captured[layer_idx] = folded if use_lora_grad else folded.detach()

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
            if use_lora_grad:
                out = trunk(**fwd_kwargs)
            else:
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
        taps = [captured[idx] for idx in qsa_indices]
        if capture_last_hidden:
            lh = _extract_last_hidden_from_output(out)
            return taps, out_cache, rope_delta, (lh.detach() if lh is not None else None)
        return taps, out_cache, rope_delta

    def forward_backbone_qsa(self, model_inputs: Mapping[str, Any]) -> list[torch.Tensor]:
        """Run ``Qwen4MoeModel`` hooking configured QSA/upper layers without cache."""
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

    def _extract_lm_logits_at_anchors(
        self,
        last_hidden: torch.Tensor,
        row_indices: Sequence[int],
        anchor_positions: Sequence[int],
        option_token_ids: torch.Tensor,
        opt_mask: torch.Tensor,
        qt: torch.Tensor,
        *,
        teacher_only: bool = False,
    ) -> torch.Tensor:
        """Compute canonical option logprobs `z_lm` strictly at `Q` anchor positions."""
        head_dev = qt.device
        q_count = len(anchor_positions)
        if q_count == 0:
            return torch.zeros_like(opt_mask, dtype=torch.float32, device=head_dev)
        h_vecs = torch.stack(
            [last_hidden[int(ri), int(pos)] for ri, pos in zip(row_indices, anchor_positions)],
            dim=0,
        )
        return self._score_hidden_with_lm_or_slice(
            h_vecs, option_token_ids, opt_mask, qt, teacher_only=teacher_only
        )

    def _finalize_residual_fusion(
        self,
        res: dict[str, torch.Tensor],
        *,
        lm_logits: torch.Tensor | None = None,
        last_hidden: torch.Tensor | None = None,
        row_indices: Sequence[int] | None = None,
        anchor_positions: Sequence[int] | None = None,
        option_token_ids: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Fuse residual `lm_head` logprobs with Clef logits: `z = tau_lm * z_lm + alpha_clef * z_clef`."""
        z_clef = res["logits"]
        res["clef_logits"] = z_clef
        if (
            self._has_teacher_lm_slice()
            and option_token_ids is not None
            and last_hidden is not None
        ):
            r_idx_t = row_indices if row_indices is not None else [0] * int(z_clef.shape[0])
            a_pos_t = anchor_positions if anchor_positions is not None else [int(last_hidden.shape[1]) - 1] * int(z_clef.shape[0])
            res["teacher_lm_logits"] = self._extract_lm_logits_at_anchors(
                last_hidden, r_idx_t, a_pos_t, option_token_ids, res["opt_mask"], res["q_types"], teacher_only=True
            )
        if not self.config.use_lm_head_residual:
            return res

        z_lm: torch.Tensor | None = None
        if lm_logits is not None:
            z_lm = lm_logits.to(device=z_clef.device, dtype=torch.float32)
        elif option_token_ids is not None and last_hidden is not None:
            r_idx = row_indices if row_indices is not None else [0] * int(z_clef.shape[0])
            a_pos = anchor_positions if anchor_positions is not None else [int(last_hidden.shape[1]) - 1] * int(z_clef.shape[0])
            z_lm = self._extract_lm_logits_at_anchors(
                last_hidden, r_idx, a_pos, option_token_ids, res["opt_mask"], res["q_types"]
            )

        if z_lm is None:
            return res

        assert self.tau_lm is not None and self.alpha_clef is not None
        opt_mask = res["opt_mask"]
        q_num_opts = res["q_num_opts"]
        active_slots = opt_mask.clone()
        is_noul = q_num_opts == 0
        if bool(is_noul.any()) and int(active_slots.shape[1]) > 0:
            active_slots[is_noul, 0] = True

        # Rows with incomplete single-token lm_head coverage (e.g. k > 26 multi-token options)
        # fall back to z_clef instead of propagating -1e9 sentinels into tau_lm gradients.
        lm_valid_per_slot = active_slots & torch.isfinite(z_lm) & (z_lm > -1e7)
        row_has_full_lm = (~active_slots | lm_valid_per_slot).all(dim=-1)
        use_lm = active_slots & row_has_full_lm.unsqueeze(-1)

        z_lm_safe = torch.where(use_lm, z_lm, torch.zeros_like(z_lm))
        z_clef_safe = torch.where(active_slots, z_clef, torch.zeros_like(z_clef))
        fused = self.tau_lm.float() * z_lm_safe + self.alpha_clef.float() * z_clef_safe
        res["lm_logits"] = z_lm_safe
        res["lm_residual_active_mask"] = row_has_full_lm
        res["logits"] = torch.where(active_slots, fused, z_clef)
        return res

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
            return {
                "logits": empty_logits,
                "clef_logits": empty_logits,
                "opt_mask": empty_mask,
                "q_types": qt,
                "q_num_opts": empty_n,
            }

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
            "clef_logits": logits,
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
        lm_logits: torch.Tensor | None = None,
        option_token_ids: torch.Tensor | None = None,
        anchor_positions: Sequence[int] | None = None,
    ) -> dict[str, torch.Tensor]:
        """Score 1q or shared-state multi-question decisions in FP32 with optional residual `lm_head`."""
        need_lh = bool(self.config.use_lm_head_residual and lm_logits is None and option_token_ids is not None)
        need_teacher = bool(self._has_teacher_lm_slice() and option_token_ids is not None)
        if need_lh or need_teacher:
            qsa_taps, _, _, last_hidden = self.forward_backbone_qsa_cached(
                model_inputs, use_cache=False, cache=None, capture_last_hidden=True
            )
        else:
            qsa_taps = self.forward_backbone_qsa(model_inputs)
            last_hidden = None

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
        def_anchors: list[int] = []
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
                def_anchors.append(max(0, int(o_s[-1][1]) - 1) if o_s else max(0, int(question_spans[qi][1]) - 1))
                if o_s:
                    o_vecs_list.append(self.head.span_pool.pool_spans(seq_h, o_s, role="option"))
                else:
                    o_vecs_list.append(seq_h.new_zeros((0, int(self.config.text_hidden_size)), dtype=torch.float32))
        res = self._score_pooled_questions(q_vecs_list, o_vecs_list, qt)
        return self._finalize_residual_fusion(
            res,
            lm_logits=lm_logits,
            last_hidden=last_hidden,
            row_indices=r_indices,
            anchor_positions=(def_anchors if anchor_positions is None else anchor_positions),
            option_token_ids=option_token_ids,
        )

    def forward_independent(
        self,
        batches: Sequence[Mapping[str, Any]],
        *,
        lm_logits: torch.Tensor | None = None,
        option_token_ids: torch.Tensor | None = None,
        anchor_positions: Sequence[int] | None = None,
    ) -> dict[str, torch.Tensor]:
        """Evaluate each prepared 1q batch cleanly in isolation (`0` cross-question causal attention)."""
        head_dev = next(self.head.parameters()).device
        if not batches:
            return self._score_pooled_questions([], [], torch.zeros((0,), dtype=torch.long, device=head_dev))

        need_lh = bool(self.config.use_lm_head_residual and lm_logits is None and option_token_ids is not None)
        need_teacher = bool(self._has_teacher_lm_slice() and option_token_ids is not None)
        capture_lh = bool(need_lh or need_teacher)
        q_vecs_list: list[torch.Tensor] = []
        o_vecs_list: list[torch.Tensor] = []
        qt_chunks: list[torch.Tensor] = []
        anchor_h_list: list[torch.Tensor] = []
        global_qi = 0
        for b in batches:
            if capture_lh:
                qsa_taps, _, _, last_hidden = self.forward_backbone_qsa_cached(
                    b["model_inputs"], use_cache=False, cache=None, capture_last_hidden=True
                )
            else:
                qsa_taps = self.forward_backbone_qsa(b["model_inputs"])
                last_hidden = None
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
                    if capture_lh and last_hidden is not None:
                        o_s = list(o_spans[qi])
                        b_anchors = b.get("anchor_positions")
                        if anchor_positions is not None:
                            pos = int(anchor_positions[global_qi])
                        elif b_anchors is not None and qi < len(b_anchors):
                            pos = int(b_anchors[qi])
                        else:
                            pos = max(0, int(o_s[-1][1]) - 1) if o_s else max(0, int(q_spans[qi][1]) - 1)
                        anchor_h_list.append(last_hidden[int(ri), pos])
                    global_qi += 1
        qt_all = torch.cat(qt_chunks, dim=0) if qt_chunks else torch.zeros((0,), dtype=torch.long, device=head_dev)
        res = self._score_pooled_questions(q_vecs_list, o_vecs_list, qt_all)
        h_stacked = torch.stack(anchor_h_list, dim=0) if anchor_h_list else None
        if need_teacher and h_stacked is not None and option_token_ids is not None:
            res["teacher_lm_logits"] = self._score_hidden_with_lm_or_slice(
                h_stacked, option_token_ids, res["opt_mask"], res["q_types"], teacher_only=True
            )
        z_lm_resolved = lm_logits
        if need_lh and self._has_active_lm_reader() and h_stacked is not None and option_token_ids is not None:
            z_lm_resolved = self._score_hidden_with_lm_or_slice(
                h_stacked, option_token_ids, res["opt_mask"], res["q_types"], teacher_only=False
            )
        return self._finalize_residual_fusion(res, lm_logits=z_lm_resolved)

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
        lm_logits: torch.Tensor | None = None,
        option_token_ids: torch.Tensor | None = None,
        anchor_positions: Sequence[int] | None = None,
    ) -> dict[str, Any]:
        """Evaluate each question independently when shared-prefix execution cannot be used."""
        q_count = len(question_spans)
        pref_ids = prefix_inputs.get("input_ids")
        l_prefix = int(pref_ids.shape[1]) if pref_ids is not None else 0
        if independent_batches is not None:
            res_fb = self.forward_independent(
                independent_batches,
                lm_logits=lm_logits,
                option_token_ids=option_token_ids,
                anchor_positions=None,
            )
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
                built_item: dict[str, Any] = {
                    "model_inputs": merged_in,
                    "question_spans": [qs_abs],
                    "option_spans": [os_abs],
                    "q_types": qt[qi : qi + 1],
                    "row_indices": [0],
                }
                if anchor_positions is not None and qi < len(anchor_positions):
                    shift = l_prefix if (l_prefix > 0 and pref_ids is not None) else 0
                    built_item["anchor_positions"] = [int(anchor_positions[qi]) + shift]
                built.append(built_item)
            res_fb = self.forward_independent(
                built,
                lm_logits=lm_logits,
                option_token_ids=option_token_ids,
                anchor_positions=None,
            )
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
        lm_logits: torch.Tensor | None = None,
        option_token_ids: torch.Tensor | None = None,
        anchor_positions: Sequence[int] | None = None,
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
                lm_logits=lm_logits,
                option_token_ids=option_token_ids,
                anchor_positions=anchor_positions,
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
        res = self._finalize_residual_fusion(res, lm_logits=lm_logits)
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
        lm_logits: torch.Tensor | None = None,
        option_token_ids: torch.Tensor | None = None,
        anchor_positions: Sequence[int] | None = None,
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
            lm_logits=lm_logits,
            option_token_ids=option_token_ids,
            anchor_positions=anchor_positions,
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

    def forward_batched_prefix_fork(
        self,
        *,
        prefix_inputs: Mapping[str, Any],
        suffix_inputs_list: Sequence[Mapping[str, Any]],
        question_spans: Sequence[tuple[int, int]],
        option_spans: Sequence[Sequence[tuple[int, int]]],
        q_types: torch.Tensor,
        pad_prefix_to_chunk_size: int = 64,
        pad_token_id: int = 0,
        fallback_to_independent: bool = False,
        independent_batches: Sequence[Mapping[str, Any]] | None = None,
        lm_logits: torch.Tensor | None = None,
        option_token_ids: torch.Tensor | None = None,
        anchor_positions: Sequence[int] | None = None,
    ) -> dict[str, Any]:
        """[EXPERIMENTAL / NON-EXACT ON BF16 GATED-DELTANET] Prefill `[STATE]` once & score `M` suffixes batched.

        Quarantine notice: Verified B200 measurements on ``Qwen/Qwen4-35B-A3B`` (``bfloat16``) show
        BF16 ``GatedDeltaNet`` prefix-cache splits introduce ``~0.897–0.899`` mean (``3.75–3.84`` max)
        normalized logit drift (``~0.011–0.012`` mean, ``0.077–0.086`` max probability diff) vs ``1q``
        ``independent``. Use ``forward_independent`` (batched ``1q`` isolation) for canonical exact serving.
        """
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
            res.update(
                {
                    "prefix_tokens": 0,
                    "padded_prefix_tokens": 0,
                    "batched_prefix_fork": False,
                    "cache_fallback": False,
                    "cache_fallback_reason": "",
                }
            )
            return res

        if l_prefix == 0 or q_count == 1:
            if l_prefix == 0:
                if not fallback_to_independent and independent_batches is None and len(suffix_inputs_list) == 0:
                    raise CacheCloneError("Zero shared prefix tokens; cannot run batched prefix fork.")
                res_fb = self._run_shared_prefix_independent_fallback(
                    reason="zero_common_prefix",
                    prefix_inputs=prefix_inputs,
                    suffix_inputs_list=suffix_inputs_list,
                    question_spans=question_spans,
                    option_spans=option_spans,
                    qt=qt,
                    independent_batches=independent_batches,
                    lm_logits=lm_logits,
                    option_token_ids=option_token_ids,
                    anchor_positions=anchor_positions,
                )
                res_fb.update({"padded_prefix_tokens": 0, "batched_prefix_fork": False})
                return res_fb
            res_1q = self._run_shared_prefix_independent_fallback(
                reason="",
                prefix_inputs=prefix_inputs,
                suffix_inputs_list=suffix_inputs_list,
                question_spans=question_spans,
                option_spans=option_spans,
                qt=qt,
                independent_batches=independent_batches,
                lm_logits=lm_logits,
                option_token_ids=option_token_ids,
                anchor_positions=anchor_positions,
            )
            res_1q.update(
                {
                    "cache_fallback": False,
                    "prefix_tokens": int(l_prefix),
                    "padded_prefix_tokens": int(l_prefix),
                    "batched_prefix_fork": False,
                }
            )
            return res_1q

        pref_call = dict(prefix_inputs)
        pref_ids = pref_call["input_ids"]
        dev = pref_ids.device
        pref_mask = pref_call.get("attention_mask")
        if pref_mask is None:
            pref_mask = torch.ones((1, l_prefix), dtype=torch.long, device=dev)
        else:
            pref_mask = pref_mask.to(device=dev)

        chunk = max(0, int(pad_prefix_to_chunk_size))
        pad_p = ((chunk - (l_prefix % chunk)) % chunk) if chunk > 1 else 0
        l_prefix_padded = l_prefix + pad_p
        if pad_p > 0:
            left_pad_ids = torch.full((1, pad_p), int(pad_token_id), dtype=pref_ids.dtype, device=dev)
            left_pad_mask = torch.zeros((1, pad_p), dtype=pref_mask.dtype, device=dev)
            pref_call["input_ids"] = torch.cat([left_pad_ids, pref_ids], dim=1)
            pref_mask = torch.cat([left_pad_mask, pref_mask], dim=1)
            pref_call["attention_mask"] = pref_mask
            has_vision = any(
                pref_call.get(k) is not None for k in ("pixel_values", "image_grid_thw", "video_grid_thw")
            )
            if not has_vision and pref_call.get("position_ids") is None:
                pref_call["position_ids"] = torch.cat(
                    [
                        torch.zeros((1, pad_p), dtype=torch.long, device=dev),
                        torch.arange(0, l_prefix, dtype=torch.long, device=dev).unsqueeze(0),
                    ],
                    dim=1,
                )
            if pref_call.get("mm_token_type_ids") is not None:
                p_mm = pref_call["mm_token_type_ids"].to(device=dev)
                pref_call["mm_token_type_ids"] = torch.cat(
                    [torch.zeros((1, pad_p), dtype=p_mm.dtype, device=dev), p_mm], dim=1
                )

        _, prefix_cache, rope_delta = self.forward_backbone_qsa_cached(pref_call, use_cache=True, cache=None)
        try:
            batched_cache = broadcast_qwen4_cache(prefix_cache, q_count)
        except CacheCloneError as exc:
            if fallback_to_independent:
                res_fb = self._run_shared_prefix_independent_fallback(
                    reason=str(exc),
                    prefix_inputs=prefix_inputs,
                    suffix_inputs_list=suffix_inputs_list,
                    question_spans=question_spans,
                    option_spans=option_spans,
                    qt=qt,
                    independent_batches=independent_batches,
                    lm_logits=lm_logits,
                    option_token_ids=option_token_ids,
                    anchor_positions=anchor_positions,
                )
                res_fb.update({"padded_prefix_tokens": int(l_prefix_padded), "batched_prefix_fork": False})
                return res_fb
            raise

        suf_lens = [int(s["input_ids"].shape[1]) for s in suffix_inputs_list]
        suf_max = max(suf_lens)
        b_suf_ids = torch.full((q_count, suf_max), int(pad_token_id), dtype=pref_ids.dtype, device=dev)
        b_suf_mask = torch.zeros((q_count, suf_max), dtype=pref_mask.dtype, device=dev)
        b_pos_ids = torch.zeros((q_count, suf_max), dtype=torch.long, device=dev)

        has_mm_tok = any(s.get("mm_token_type_ids") is not None for s in suffix_inputs_list) or (
            prefix_inputs.get("mm_token_type_ids") is not None
        )
        b_mm_ids = torch.zeros((q_count, suf_max), dtype=torch.long, device=dev) if has_mm_tok else None

        for qi, suf_in in enumerate(suffix_inputs_list):
            s_ids = suf_in["input_ids"].to(device=dev)
            s_len = int(s_ids.shape[1])
            b_suf_ids[qi, :s_len] = s_ids[0]
            s_mask = suf_in.get("attention_mask")
            if s_mask is not None:
                b_suf_mask[qi, :s_len] = s_mask.to(device=dev)[0]
            else:
                b_suf_mask[qi, :s_len] = 1
            pos_real = torch.arange(l_prefix, l_prefix + s_len, dtype=torch.long, device=dev) + int(rope_delta)
            b_pos_ids[qi, :s_len] = pos_real
            if s_len < suf_max:
                b_pos_ids[qi, s_len:] = l_prefix + max(0, s_len - 1) + int(rope_delta)
            if b_mm_ids is not None and suf_in.get("mm_token_type_ids") is not None:
                b_mm_ids[qi, :s_len] = suf_in["mm_token_type_ids"].to(device=dev)[0]

        full_mask = torch.cat([pref_mask.expand(q_count, -1), b_suf_mask], dim=1)
        batched_call: dict[str, Any] = {
            "input_ids": b_suf_ids,
            "attention_mask": full_mask,
            "position_ids": b_pos_ids,
        }
        if b_mm_ids is not None:
            batched_call["mm_token_type_ids"] = b_mm_ids

        need_lh = bool(self.config.use_lm_head_residual and lm_logits is None and option_token_ids is not None)
        need_teacher = bool(self._has_teacher_lm_slice() and option_token_ids is not None)
        if need_lh or need_teacher:
            suf_taps, _, _, last_hidden = self.forward_backbone_qsa_cached(
                batched_call, use_cache=True, cache=batched_cache, capture_last_hidden=True
            )
        else:
            suf_taps, _, _ = self.forward_backbone_qsa_cached(batched_call, use_cache=True, cache=batched_cache)
            last_hidden = None

        taps_dev = [t.to(device=head_dev) for t in suf_taps]
        q_vecs_list: list[torch.Tensor] = []
        o_vecs_list: list[torch.Tensor] = []
        def_anchors: list[int] = []
        for qi in range(q_count):
            row_taps = [t[qi : qi + 1] for t in taps_dev]
            row_qt = qt[qi : qi + 1] if self.head.per_type_scalar_mix else None
            o_s = list(option_spans[qi])
            def_anchors.append(max(0, int(o_s[-1][1]) - 1) if o_s else max(0, int(question_spans[qi][1]) - 1))
            with torch.autocast(device_type=head_dev.type, enabled=False):
                qv, ov = self._pool_question_from_row_taps(row_taps, question_spans[qi], o_s, row_qt)
            q_vecs_list.append(qv)
            o_vecs_list.append(ov)

        res = self._score_pooled_questions(q_vecs_list, o_vecs_list, qt)
        res = self._finalize_residual_fusion(
            res,
            lm_logits=lm_logits,
            last_hidden=last_hidden,
            row_indices=list(range(q_count)),
            anchor_positions=(def_anchors if anchor_positions is None else anchor_positions),
            option_token_ids=option_token_ids,
        )
        res.update(
            {
                "prefix_tokens": int(l_prefix),
                "padded_prefix_tokens": int(l_prefix_padded),
                "suffix_batch_shape": [int(q_count), int(suf_max)],
                "batched_prefix_fork": True,
                "cache_fallback": False,
                "cache_fallback_reason": "",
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
        lm_logits: torch.Tensor | None = None,
        option_token_ids: torch.Tensor | None = None,
        anchor_positions: Sequence[int] | None = None,
    ) -> dict[str, torch.Tensor]:
        return self.forward_decisions(
            model_inputs=model_inputs,
            question_spans=question_spans,
            option_spans=option_spans,
            q_types=q_types,
            row_indices=row_indices,
            lm_logits=lm_logits,
            option_token_ids=option_token_ids,
            anchor_positions=anchor_positions,
        )


def build_qwen4_clef_param_groups(
    model: HerbQwen4Clef,
    *,
    lr_head: float = 4.0e-4,
    lr_lora: float = 1.0e-4,
    weight_decay: float = 0.01,
) -> list[dict[str, Any]]:
    """Build AdamW parameter groups over Clef head + optional LoRA adapters (`audit_zero_wd_names == []`)."""
    p_counts = model.param_counts()
    if p_counts["backbone_base_trainable"] != 0:
        raise AssertionError(
            f"Frozen Qwen4 base backbone unexpectedly has trainable parameters: {p_counts}"
        )

    lora_param_ids: set[int] = {
        id(p)
        for _, mod in _iter_lora_modules(model.backbone)
        for p in (mod.lora_A, mod.lora_B)
    }

    buckets: dict[tuple[str, float, float], dict[str, Any]] = {}
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        is_lora = id(param) in lora_param_ids
        lr = float(lr_lora) if is_lora else float(lr_head)
        no_wd = is_zero_wd_param(name, ndim=param.ndim)
        wd = 0.0 if no_wd else float(weight_decay)
        grp_name = ("lora_" if is_lora else "head_") + ("nodecay" if wd == 0.0 else "decay")
        key = (grp_name, lr, wd)
        if key not in buckets:
            buckets[key] = {
                "name": grp_name,
                "params": [],
                "param_names": [],
                "lr": lr,
                "base_lr": lr,
                "weight_decay": wd,
            }
        buckets[key]["params"].append(param)
        buckets[key]["param_names"].append(name)

    groups = list(buckets.values())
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
    """Save compact FP32 Clef head + optional residual gates & LoRA adapters (never 56.8B base weights)."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    cfg_dict = model.config.to_dict()
    if extra_meta:
        cfg_dict["meta"] = dict(extra_meta)
    (out / QWEN4_CLEF_CONFIG_FILENAME).write_text(json.dumps(cfg_dict, indent=2) + "\n", encoding="utf-8")

    sd = {f"head.{k}": v.detach().float().cpu().contiguous() for k, v in model.head.state_dict().items()}
    if model.alpha_clef is not None:
        sd["alpha_clef"] = model.alpha_clef.detach().float().cpu().contiguous()
    if model.tau_lm is not None:
        sd["tau_lm"] = model.tau_lm.detach().float().cpu().contiguous()
    if model.config.lm_head_mode == "option_slice" and model.option_lm_token_ids is not None and model.option_lm_weight is not None:
        sd["option_lm.token_ids"] = model.option_lm_token_ids.detach().long().cpu().contiguous()
        sd["option_lm.weight"] = model.option_lm_weight.detach().float().cpu().contiguous()
        if model.option_lm_bias is not None:
            sd["option_lm.bias"] = model.option_lm_bias.detach().float().cpu().contiguous()
    for mod_name, lora_mod in _iter_lora_modules(model.backbone):
        sd[f"lora.{mod_name}.lora_A"] = lora_mod.lora_A.detach().float().cpu().contiguous()
        sd[f"lora.{mod_name}.lora_B"] = lora_mod.lora_B.detach().float().cpu().contiguous()
    save_file(sd, str(out / QWEN4_CLEF_HEAD_FILENAME))
    return out


def load_qwen4_clef_checkpoint(
    ckpt_dir: Path | str,
    *,
    backbone: nn.Module | None = None,
    backbone_model_id: str | None = None,
    dtype: torch.dtype = torch.bfloat16,
    device: torch.device | str = "cpu",
) -> tuple[HerbQwen4Clef, dict[str, Any]]:
    """Load saved Clef head, residual gates, & optional LoRA weights onto a frozen Qwen4 backbone."""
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

    model = HerbQwen4Clef(backbone=backbone, config=cfg, drop_lm_head_if_none=(cfg.lm_head_mode in ("none", "option_slice")))
    raw_sd = load_file(str(cdir / QWEN4_CLEF_HEAD_FILENAME), device="cpu")
    head_sd: dict[str, torch.Tensor] = {}
    lora_sd: dict[str, torch.Tensor] = {}
    opt_lm_sd: dict[str, torch.Tensor] = {}
    for k, v in raw_sd.items():
        if k == "alpha_clef":
            if model.alpha_clef is not None:
                with torch.no_grad():
                    model.alpha_clef.copy_(v.to(device=model.alpha_clef.device, dtype=torch.float32))
        elif k == "tau_lm":
            if model.tau_lm is not None:
                with torch.no_grad():
                    model.tau_lm.copy_(v.to(device=model.tau_lm.device, dtype=torch.float32))
        elif k.startswith("option_lm."):
            opt_lm_sd[k[len("option_lm."):]] = v
        elif k.startswith("lora."):
            lora_sd[k[5:]] = v
        else:
            head_sd[k[5:] if k.startswith("head.") else k] = v.float()

    model.head.load_state_dict(head_sd, strict=True)
    model.head.to(device=device, dtype=torch.float32)
    if opt_lm_sd and "token_ids" in opt_lm_sd and "weight" in opt_lm_sd:
        model.set_option_lm_slice(opt_lm_sd["token_ids"], opt_lm_sd["weight"], opt_lm_sd.get("bias"))
        drop_backbone_lm_head(model.backbone)
    if model.alpha_clef is not None:
        model.alpha_clef.data = model.alpha_clef.data.to(device=device, dtype=torch.float32)
    if model.tau_lm is not None:
        model.tau_lm.data = model.tau_lm.data.to(device=device, dtype=torch.float32)
    if lora_sd:
        lora_mods = dict(_iter_lora_modules(model.backbone))
        for full_k, tensor_v in lora_sd.items():
            mod_name, param_leaf = full_k.rsplit(".", 1)
            if mod_name in lora_mods:
                target_p = getattr(lora_mods[mod_name], param_leaf)
                with torch.no_grad():
                    target_p.copy_(tensor_v.to(device=target_p.device, dtype=target_p.dtype))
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
    prompt_style: str = "clef_legacy",
) -> tuple[str, list[dict[str, Any]], list[Any], str | None]:
    """Render 1q or multi-question shared-state row into prompt text, UTF-8 byte spans, & optional system msg."""
    style = str(prompt_style or "clef_legacy").strip().lower()
    if style not in ("clef_legacy", "zero_shot_shared", "zero_shot_exact"):
        raise ValueError(f"Unsupported prompt_style={prompt_style!r}; expected clef_legacy/zero_shot_shared/zero_shot_exact")
    use_zs = style != "clef_legacy"
    raw_imgs = row.get("images")
    if raw_imgs is None:
        raw_seq: list[Any] = []
    elif isinstance(raw_imgs, (list, tuple)):
        raw_seq = [im for im in raw_imgs if im is not None]
    else:
        raw_seq = [raw_imgs]
    images: list[Any] = []
    for im in raw_seq:
        if isinstance(im, (bytes, bytearray)):
            import io
            from PIL import Image

            with Image.open(io.BytesIO(bytes(im))) as opened:
                images.append(opened.convert("RGB"))
        else:
            images.append(im)

    raw_st = _format_qwen4_state_text(row.get("state")) if use_zs else _serialize_state_text(row.get("state"))
    state_str = "" if strip_state else _IMAGE_TOKEN_STRIP_RE.sub("", raw_st).strip()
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
    first_codes: list[str] = []
    for qi, qspec in enumerate(q_entries):
        kind = str(qspec.get("kind") or "choice").strip().lower()
        q_raw = _IMAGE_TOKEN_STRIP_RE.sub("", str(qspec.get("question") or "")).strip()
        q_body = q_raw if q_raw else "Decision question"
        if use_zs:
            prefix = f"Question {qi + 1}:\n" if multi else "Question:\n"
            _append(prefix)
            q_bspan = _append(q_body)
            _append("\n\nOptions:\n")
        else:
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
        if use_zs and kind == "noul":
            pmap = {str(ok): str(ov).strip() or str(ok) for ok, ov in pairs}
            t_desc = pmap.get("true", "Yes / True")
            f_desc = pmap.get("false", "No / False")
            # Match native `build_zero_shot_option_mapping` order ("A) TRUE: ..." then "B) FALSE: ...")
            # while emitting spans aligned to canonical `opt_keys` (`["false", "true"]`).
            bspan_by_key: dict[str, tuple[int, int]] = {}
            _append("A) ")
            bspan_by_key["true"] = _append(f"TRUE: {t_desc}")
            _append("\nB) ")
            bspan_by_key["false"] = _append(f"FALSE: {f_desc}")
            for ok, _ in pairs:
                opt_keys.append(str(ok))
                opt_bspans.append(bspan_by_key[str(ok)])
            if qi == 0:
                first_codes = ["A", "B"]
        elif use_zs:
            codes = _option_codes_for_count(len(pairs))
            if qi == 0:
                first_codes = list(codes)
            for idx, (ok, ov) in enumerate(pairs):
                opt_keys.append(str(ok))
                if idx > 0:
                    _append("\n")
                _append(f"{codes[idx]}) ")
                o_body = str(ov).strip() if str(ov).strip() else str(ok)
                opt_bspans.append(_append(o_body))
        else:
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
    if use_zs:
        _append("\nAnswer:")
        if style == "zero_shot_exact" and not multi and first_codes:
            if len(first_codes) <= 26 and all(len(c) == 1 for c in first_codes):
                code_hint = f"single capital option letter from [{', '.join(first_codes)}]"
            else:
                code_hint = f"exact option code ({first_codes[0]} .. {first_codes[-1]}) matching one of the choices"
            sys_msg: str | None = (
                f"You are a precise decision evaluator. Reply with ONLY the {code_hint} "
                "with no punctuation or explanation."
            )
        else:
            sys_msg = (
                "You are a precise decision evaluator. Reply with ONLY the single capital option letter "
                "or exact option code matching one of the choices with no punctuation or explanation."
            )
    else:
        sys_msg = None
    return ("".join(chunks) if use_zs else "".join(chunks).rstrip("\n")), q_meta, images, sys_msg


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
    *,
    add_generation_prompt: bool = False,
) -> dict[str, Any]:
    """Tokenize via Qwen4VLProcessor anti-injection path with clean mock fallback."""
    if hasattr(processor, "apply_chat_template"):
        try:
            out = processor.apply_chat_template(
                list(conversations),
                tokenize=True,
                return_dict=True,
                add_generation_prompt=bool(add_generation_prompt),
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
    prompt_style: str = "clef_legacy",
) -> dict[str, Any]:
    """Batch-prepare 1q or multi-question Qwen4 decision rows with exact token spans.

    Supports ``on_overflow="error"`` (eval mode; raises ``ValueError`` if ``seq_len > max_seq_len``)
    and ``on_overflow="truncate_state"`` (training mode; trims state cleanly so Questions & Options
    are never truncated). When ``prompt_style`` is ``"zero_shot_shared"`` or ``"zero_shot_exact"``,
    aligns candidate formatting (`A) ...`, `Answer:`), generation prompt, and `anchor_positions`
    to the exact next-token logprob slot used by zero-shot Qwen4 evaluation.
    """
    tokenizer = getattr(processor, "tokenizer", processor)
    max_len_int = int(max_seq_len) if max_seq_len is not None and int(max_seq_len) > 0 else None
    style = str(prompt_style or "clef_legacy").strip().lower()
    use_zs = style != "clef_legacy"

    state_budget: int | None = int(max_state_chars) if int(max_state_chars) > 0 else None
    for attempt in range(5):
        convs: list[list[dict[str, Any]]] = []
        prompt_texts: list[str] = []
        metas_per_row: list[list[dict[str, Any]]] = []
        imgs_per_row: list[list[Any]] = []
        for row in rows:
            p_txt, q_meta, imgs, sys_msg = _format_single_row_prompt(
                row,
                max_state_chars=(state_budget if state_budget is not None else 0),
                strip_state=(state_budget == 0),
                prompt_style=style,
            )
            content: list[dict[str, Any]] = [{"type": "image", "image": im} for im in imgs]
            content.append({"type": "text", "text": p_txt})
            msgs: list[dict[str, Any]] = []
            if sys_msg is not None:
                msgs.append({"role": "system", "content": sys_msg})
            msgs.append({"role": "user", "content": content})
            convs.append(msgs)
            prompt_texts.append(p_txt)
            metas_per_row.append(q_meta)
            imgs_per_row.append(imgs)

        model_inputs = _tokenize_qwen4_conversations(
            processor,
            convs,
            prompt_texts,
            imgs_per_row,
            add_generation_prompt=use_zs,
        )
        seq_len = int(model_inputs["input_ids"].shape[1])
        if max_len_int is None or seq_len <= max_len_int:
            break
        if on_overflow == "error" or attempt == 4 or state_budget == 0:
            raise ValueError(
                f"Input length {seq_len} exceeds max_seq_len={max_len_int} (on_overflow={on_overflow!r})"
            )
        # Shrink state budget aggressively with headroom (down to 0) so Questions & Options always stay intact
        cur_max_state = max(
            len(_format_qwen4_state_text(r.get("state")) if use_zs else _serialize_state_text(r.get("state")))
            for r in rows
        )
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
    anchor_positions: list[int] = []
    q_meta_flat: list[dict[str, Any]] = []

    for ri, (ids_row, att_row, p_txt, qm_list) in enumerate(
        zip(input_ids_list, attn_list, prompt_texts, metas_per_row)
    ):
        q_toks, o_toks = _align_byte_spans_to_tokens(tokenizer, ids_row, att_row, p_txt, qm_list)
        last_real = max((ti for ti, mv in enumerate(att_row) if int(mv) == 1), default=max(0, len(ids_row) - 1))
        for qm, qs, os_list in zip(qm_list, q_toks, o_toks):
            question_spans.append(qs)
            option_spans.append(os_list)
            q_types_list.append(KIND_TO_TYPE_ID.get(qm["kind"], 0))
            opt_keys_all.append(qm["opt_keys"])
            row_indices.append(ri)
            anchor_positions.append(
                last_real if use_zs else (max(0, int(os_list[-1][1]) - 1) if os_list else max(0, int(qs[1]) - 1))
            )
            q_meta_flat.append({"row_index": ri, "qid": qm["qid"], "kind": qm["kind"]})

    return {
        "model_inputs": model_inputs,
        "question_spans": question_spans,
        "option_spans": option_spans,
        "q_types": torch.tensor(q_types_list, dtype=torch.long),
        "opt_keys": opt_keys_all,
        "row_indices": row_indices,
        "anchor_positions": anchor_positions,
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
    prompt_style: str = "clef_legacy",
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
            prompt_style=prompt_style,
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
            "anchor_positions": [],
            "q_types": torch.zeros((0,), dtype=torch.long),
            "opt_keys": [],
            "question_meta": [],
            "independent_batches": [],
        }

    q_spans_abs = [b["question_spans"][0] for b in ind_batches]
    o_spans_abs = [list(b["option_spans"][0]) for b in ind_batches]
    anchors_abs = [int(b["anchor_positions"][0]) for b in ind_batches]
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
            "anchor_positions": anchors_abs,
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
    suf_anchors = [int(a) - l_common for a in anchors_abs]

    return {
        "l_common": l_common,
        "prefix_inputs": prefix_inputs,
        "suffix_inputs_list": suffix_inputs_list,
        "question_spans": suf_q_spans,
        "option_spans": suf_o_spans,
        "anchor_positions": suf_anchors,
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
    "DEFAULT_QWEN4_LORA_TARGETS",
    "DEFAULT_QWEN4_MODEL_ID",
    "DEFAULT_QWEN4_QSA_LAYERS",
    "HerbQwen4Clef",
    "HerbQwen4ClefConfig",
    "QWEN4_CLEF_CONFIG_FILENAME",
    "QWEN4_CLEF_HEAD_FILENAME",
    "apply_qwen4_lora",
    "broadcast_qwen4_cache",
    "build_option_token_ids_tensor",
    "build_qwen4_clef_param_groups",
    "build_shared_state_isolated_attention_mask",
    "build_shared_state_isolated_inputs",
    "build_shared_state_isolated_position_ids",
    "clone_qwen4_cache",
    "collect_canonical_option_token_ids",
    "compute_option_logprobs_from_slice",
    "compute_option_logprobs_from_vocab_logits",
    "drop_backbone_lm_head",
    "enable_fp32_deltanet_state",
    "extract_option_lm_slice",
    "load_qwen4_clef_checkpoint",
    "move_qwen4_backbone_to_device",
    "offload_qwen4_ple_embeddings_to_cpu",
    "prepare_qwen4_decision_batch",
    "prepare_qwen4_shared_prefix_row",
    "prepare_qwen4_shared_state_isolated_row",
    "resolve_qwen4_model_trunk",
    "resolve_qwen4_text_layers",
    "save_qwen4_clef_checkpoint",
    "split_row_into_independent_questions",
    "verify_cache_clone_isolation",
]
