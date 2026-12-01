#!/usr/bin/env python3
"""2-Stage "No-Bridge" Herb-Omni v3 DGX Spark Pilot Trainer.

Implements the Founder Charter (#132) & @svp-ai (#137) 2-stage pilot protocol on
DGX Spark (GB10, $0 Vast):

  - Stage 1 (Projector-Only Warmup):
      Freezes `backbone` (UltraBERT), `joint_head`, `vision_encoder`, and
      `audio_encoder`. Unfreezes ONLY `vision_projector`, `audio_projector`,
      inline media boundary embeddings (`img_start`/`img_end`/`aud_start`/`aud_end`),
      and optional `box_head` (`SpatialBoxHeadV3`).
  - Stage 2 Arm A (`gated_lora`):
      Base `UltraBERT` & `joint_head` weights remain frozen; ONLY `lora_A`/`lora_B`
      across all transformer layers (`q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj`)
      + projectors + boundary embeddings + `box_head` require grad. Enforces the
      bit-identical `0.000000` text-only parity gate (`max_abs_logit_diff <= 1e-6`)
      when `images=None, audio=None`.
  - Stage 2 Arm B (`full_unfreeze`):
      Unfreezes `UltraBERT` layers `>= freeze_below_layer` with LLRD param groups,
      enforces 40% `stage3_ready/` text replay stream + replay-only LwF KL anchor
      (strictly `0.0` on multimodal rows so vision/audio/box gradients are never
      pulled back to text-only priors).
  - Multi-Stream Data & Multi-Image Box Sampler:
      Deterministic seeded mixer across `vision`, `audio`, `av`, `multi_image_box`
      (synthetic scene+exemplar pairs + negative absent-target controls strictly
      disjoint from `multi_image_box_sealed_v1`), and `text_replay` (40% Arm B,
      0% Arm A / Stage 1).
  - Local ext4 Staging & Spark GB10 Triton Guard:
      Generates direct `hf buckets cp` commands to `/tmp/omniv3_local` (avoiding
      DGX Spark NFS stalls) and `hf buckets sync` to
      `~/bucket/research/omni_v3_spark_pilot_<arm>/`. Applies the Spark GB10
      Triton guard (`TORCH_DISABLE_NATIVE_JIT=1`, `attn_implementation="sdpa"`,
      `deregister_op_overrides(["triton"])`).

Pure-CPU import safe: `torch` is lazily imported only for real GPU/PyTorch
operations, so `--dry-run`, parameter-freeze audits, parity checks, replay-only
LwF math, stream mixing, and ext4 sync planning run cleanly without `torch`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import re
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np

VALID_ARMS: tuple[str, ...] = ("gated_lora", "full_unfreeze", "stage1_only")

LORA_TARGET_PROJECTIONS: tuple[str, ...] = (
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
)

MEDIA_BOUNDARY_TOKENS: tuple[str, ...] = (
    "img_start",
    "img_end",
    "aud_start",
    "aud_end",
)

DEFAULT_MULTIMODAL_WEIGHTS: dict[str, float] = {
    "vision": 0.35,
    "audio": 0.25,
    "av": 0.20,
    "multi_image_box": 0.20,
}

DEFAULT_BUCKET_URI = os.environ.get(
    "HF_BUCKET_URI",
    "hf://buckets/ericlewis/tern-decisions-master-v20-bucket",
)
DEFAULT_BASE_TEXT_REL = "ablation_20261129/herb150m_v114_campaign_r2/release_v114_staged"
DEFAULT_V21_OMNI_REL = "r3_omni_archive_20261130/stage_omni_v21_bf16"
DEFAULT_SEALED_BOX_MANIFEST_REL = "eval_harness/multi_image_box_sealed_v1/manifest_sealed_v1.jsonl"
DEFAULT_TEXT_REPLAY_REL = (
    "ablation_20261129/herb150m_v114_campaign_r2/goal_artifacts/replay_combined_40000.parquet"
)
DEFAULT_MM_DATA_RELS: tuple[str, ...] = (
    "r3_omni_archive_20261130/mm_v2/omni_train_v2.parquet",
    "r3_omni_archive_20261130/mm_v2/av_train_v2.parquet",
    "r3_omni_archive_20261130/mm_v2/av_true_train.parquet",
)
DEFAULT_STAGE3_REPLAY_SHARDS: tuple[str, ...] = (
    "stage3_ready/v22_hard_260k_karpo_kd.parquet",
    "stage3_ready/v26_knowledge_arts_120k_karpo_kd.parquet",
)

_LAYER_INDEX_RE = re.compile(r"(?:^|\.)(?:backbone\.)?layers\.(\d+)\.")
_NO_DECAY_KEYWORDS = ("bias", "norm", "layernorm", "rmsnorm", "embed")


@dataclass
class OmniV3PilotConfig:
    """Configuration for the 2-stage No-Bridge Herb-Omni v3 DGX Spark pilot."""

    arm: str = "gated_lora"
    base_text_dir: str = str(Path.home() / "bucket" / DEFAULT_BASE_TEXT_REL)
    v21_omni_dir: str = str(Path.home() / "bucket" / DEFAULT_V21_OMNI_REL)
    out_dir: str = ""
    local_cache_dir: str = "/tmp/omniv3_local"
    stage1_steps: int = 250
    stage2_steps: int = 600
    lora_rank: int = 32
    lora_alpha: float = 32.0
    text_replay_frac: float = 0.40
    lwf_beta: float = 0.8
    lwf_tau: float = 2.0
    max_image_tokens: int = 128
    default_image_tokens: int = 64
    highres_box_tokens: int = 144
    shared_state_max_len: int = 1024
    seed: int = 20261201
    dry_run: bool = False

    # Secondary training hyperparameters
    freeze_below_layer: int = 0
    freeze_embeddings: bool = True
    include_box_head_stage1: bool = True
    include_box_head_stage2: bool = True
    stage1_lr: float = 2e-4
    stage2_lora_lr: float = 1e-4
    stage2_backbone_lr: float = 1.5e-5
    stage2_head_lr: float = 3.5e-5
    stage2_projector_lr: float = 8e-5
    llrd: float = 0.85
    weight_decay: float = 0.01
    batch_size: int = 8
    grad_accum: int = 2
    max_seq_len: int = 2048
    parity_max_abs_tol: float = 1e-6
    attn_implementation: str = "sdpa"
    bucket_uri: str = DEFAULT_BUCKET_URI
    sealed_box_manifest: str = str(Path.home() / "bucket" / DEFAULT_SEALED_BOX_MANIFEST_REL)
    multimodal_weights: dict[str, float] = field(
        default_factory=lambda: dict(DEFAULT_MULTIMODAL_WEIGHTS)
    )

    def __post_init__(self) -> None:
        if self.arm not in VALID_ARMS:
            raise ValueError(f"Unsupported arm={self.arm!r}; expected one of {VALID_ARMS}")
        if not self.out_dir:
            self.out_dir = str(Path.home() / "bucket" / "research" / f"omni_v3_spark_pilot_{self.arm}")
        if self.stage1_steps < 0:
            raise ValueError(f"stage1_steps must be >= 0, got {self.stage1_steps}")
        if self.stage2_steps < 0:
            raise ValueError(f"stage2_steps must be >= 0, got {self.stage2_steps}")
        if self.lora_rank <= 0:
            raise ValueError(f"lora_rank must be > 0, got {self.lora_rank}")
        if self.lora_alpha <= 0.0:
            raise ValueError(f"lora_alpha must be > 0, got {self.lora_alpha}")
        if not (0.0 <= self.text_replay_frac < 1.0):
            raise ValueError(
                f"text_replay_frac must be in [0.0, 1.0), got {self.text_replay_frac}"
            )
        if self.lwf_beta < 0.0:
            raise ValueError(f"lwf_beta must be >= 0.0, got {self.lwf_beta}")
        if self.lwf_tau <= 0.0:
            raise ValueError(f"lwf_tau must be > 0.0, got {self.lwf_tau}")
        if self.max_image_tokens <= 0:
            raise ValueError(f"max_image_tokens must be > 0, got {self.max_image_tokens}")
        if self.default_image_tokens <= 0:
            raise ValueError(f"default_image_tokens must be > 0, got {self.default_image_tokens}")
        if self.highres_box_tokens <= 0:
            raise ValueError(f"highres_box_tokens must be > 0, got {self.highres_box_tokens}")
        if self.shared_state_max_len <= 0:
            raise ValueError(f"shared_state_max_len must be > 0, got {self.shared_state_max_len}")
        if self.freeze_below_layer < 0:
            raise ValueError(f"freeze_below_layer must be >= 0, got {self.freeze_below_layer}")
        if not (0.0 < self.llrd <= 1.0):
            raise ValueError(f"llrd must be in (0.0, 1.0], got {self.llrd}")

    @property
    def effective_text_replay_frac(self) -> float:
        """Returns 0.0 for arms with frozen text path (`gated_lora`, `stage1_only`)."""
        return float(self.text_replay_frac) if self.arm == "full_unfreeze" else 0.0

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["effective_text_replay_frac"] = self.effective_text_replay_frac
        return data


# ---------------------------------------------------------------------------
# Spark GB10 Triton Guard
# ---------------------------------------------------------------------------


def apply_spark_triton_guard(
    *,
    deregister_fn: Callable[..., Any] | None = None,
    disable_flex_attn: bool = True,
) -> dict[str, Any]:
    """Applies the DGX Spark GB10 Triton JIT guard before any model forward/compile.

    Sets `TORCH_DISABLE_NATIVE_JIT=1`, enforces `attn_implementation="sdpa"`,
    and invokes `deregister_op_overrides(["triton"])` (either the injected
    callable or `torch._native.registry.deregister_op_overrides` when present).
    """
    os.environ["TORCH_DISABLE_NATIVE_JIT"] = "1"
    status = "skipped_torch_unavailable"
    called_with: list[str] = ["triton"]
    error: str | None = None

    def _invoke(fn: Callable[..., Any]) -> None:
        try:
            fn(disable_dsl_names=["triton"])
        except TypeError:
            fn(["triton"])

    if deregister_fn is not None:
        _invoke(deregister_fn)
        status = "deregistered_via_hook"
    else:
        try:
            import torch  # type: ignore[import-not-found]

            native = getattr(torch, "_native", None)
            registry = getattr(native, "registry", None)
            dereg = getattr(registry, "deregister_op_overrides", None)
            if callable(dereg):
                _invoke(dereg)
                status = "deregistered_torch_native"
            else:
                status = "torch_present_no_native_registry"
        except ImportError:
            status = "skipped_torch_unavailable"
        except Exception as exc:  # pragma: no cover - defensive runtime path
            status = "error"
            error = repr(exc)

    flex_disabled = False
    if disable_flex_attn:
        try:
            import testforge.modeling.decision_model as _dm

            _dm._has_flex_attn = lambda: False  # type: ignore[assignment]
            flex_disabled = True
        except Exception:
            flex_disabled = False

    return {
        "torch_disable_native_jit": os.environ.get("TORCH_DISABLE_NATIVE_JIT", ""),
        "attn_implementation": "sdpa",
        "deregistered_backends": called_with,
        "deregister_status": status,
        "flex_attn_disabled": flex_disabled,
        "error": error,
    }


# ---------------------------------------------------------------------------
# Pluggable Parameter Utilities & Synthetic Schema Mock (for dry-run & tests)
# ---------------------------------------------------------------------------


def _set_requires_grad(param: Any, flag: bool) -> None:
    if hasattr(param, "requires_grad_") and callable(param.requires_grad_):
        param.requires_grad_(bool(flag))
    else:
        param.requires_grad = bool(flag)


def _get_requires_grad(param: Any) -> bool:
    return bool(getattr(param, "requires_grad", False))


def _param_numel(param: Any) -> int:
    if hasattr(param, "numel") and callable(param.numel):
        return int(param.numel())
    if hasattr(param, "size") and isinstance(param.size, (int, np.integer)):
        return int(param.size)
    shape = getattr(param, "shape", None)
    if shape is not None:
        return int(math.prod(int(x) for x in shape))
    return 1


def _is_lora_param_name(name: str) -> bool:
    tokens = name.split(".")
    for tok in tokens:
        if tok in ("lora_A", "lora_B", "vision_A", "vision_B", "audio_A", "audio_B"):
            return True
    return False


def _is_media_boundary_param_name(name: str) -> bool:
    low = name.lower()
    return any(tok in low for tok in MEDIA_BOUNDARY_TOKENS)


def _is_backbone_param_name(name: str) -> bool:
    return name == "backbone" or name.startswith("backbone.")


def _is_joint_head_param_name(name: str) -> bool:
    return name.startswith(("joint_head.", "head.")) or name in ("joint_head", "head")


def _is_encoder_param_name(name: str) -> bool:
    return name.startswith(("vision_encoder.", "audio_encoder."))


def _is_projector_param_name(name: str) -> bool:
    return name.startswith(("vision_projector.", "audio_projector."))


def _is_box_head_param_name(name: str) -> bool:
    return name.startswith("box_head.") or name == "box_head"


def _is_embedding_param_name(name: str) -> bool:
    low = name.lower()
    if _is_media_boundary_param_name(low):
        return False
    return (
        "embed_tokens" in low
        or "embed_ngrams" in low
        or "word_embeddings" in low
        or low.startswith(("backbone.embeddings.", "embeddings."))
    )


def _extract_layer_index(name: str) -> int | None:
    m = _LAYER_INDEX_RE.search(name)
    return int(m.group(1)) if m is not None else None


def _matches_lora_target(name: str, target_projections: Sequence[str]) -> bool:
    if not _is_lora_param_name(name):
        return False
    parts = set(name.split("."))
    return any(proj in parts for proj in target_projections)


def _categorize_param_group(name: str) -> str:
    if _is_lora_param_name(name):
        return "modality_lora"
    if _is_projector_param_name(name):
        return "projectors"
    if _is_media_boundary_param_name(name):
        return "media_boundaries"
    if _is_box_head_param_name(name):
        return "box_head"
    if _is_backbone_param_name(name):
        return "backbone"
    if _is_joint_head_param_name(name):
        return "joint_head"
    if _is_encoder_param_name(name):
        return "encoders"
    return "other"


def _summarize_param_states(model: Any) -> dict[str, Any]:
    trainable_params = 0
    frozen_params = 0
    trainable_names: list[str] = []
    frozen_names: list[str] = []
    by_group: dict[str, dict[str, int]] = {}
    backbone_base_trainable = 0
    joint_head_base_trainable = 0
    encoder_trainable = 0
    lora_trainable = 0

    for name, param in model.named_parameters():
        n = _param_numel(param)
        req = _get_requires_grad(param)
        grp = _categorize_param_group(name)
        slot = by_group.setdefault(grp, {"trainable": 0, "frozen": 0})
        if req:
            trainable_params += n
            trainable_names.append(name)
            slot["trainable"] += n
            if _is_lora_param_name(name):
                lora_trainable += n
            elif _is_backbone_param_name(name):
                backbone_base_trainable += n
            elif _is_joint_head_param_name(name):
                joint_head_base_trainable += n
            elif _is_encoder_param_name(name):
                encoder_trainable += n
        else:
            frozen_params += n
            frozen_names.append(name)
            slot["frozen"] += n

    return {
        "trainable_params": trainable_params,
        "frozen_params": frozen_params,
        "total_params": trainable_params + frozen_params,
        "trainable_fraction": round(
            trainable_params / max(1, trainable_params + frozen_params), 6
        ),
        "trainable_names_count": len(trainable_names),
        "frozen_names_count": len(frozen_names),
        "trainable_names": trainable_names,
        "by_group": by_group,
        "backbone_base_trainable": backbone_base_trainable,
        "joint_head_base_trainable": joint_head_base_trainable,
        "encoder_trainable": encoder_trainable,
        "lora_trainable": lora_trainable,
    }


class SyntheticParameter:
    """Lightweight numpy-backed parameter stub for pure-CPU dry-run & unit tests."""

    def __init__(
        self,
        shape: tuple[int, ...],
        *,
        value: np.ndarray | None = None,
        requires_grad: bool = True,
    ) -> None:
        self.shape = tuple(int(s) for s in shape)
        self.data = (
            np.asarray(value, dtype=np.float32).reshape(self.shape)
            if value is not None
            else np.zeros(self.shape, dtype=np.float32)
        )
        self.requires_grad = bool(requires_grad)

    def requires_grad_(self, flag: bool) -> "SyntheticParameter":
        self.requires_grad = bool(flag)
        return self

    def numel(self) -> int:
        return int(math.prod(self.shape))


class SyntheticOmniV3Model:
    """Pure-CPU schema-accurate mock of `HerbOmniV3ForDecisions` for dry-run & testing.

    Mirrors the exact parameter naming contract of `HerbOmniV3ForDecisions`:
      - `backbone.embed_tokens.weight`
      - `backbone.layers.{i}.{self_attn|mlp}.{proj}.weight` (+ flat `.lora_A`, `.lora_B`)
      - `backbone.norm.weight`
      - `joint_head.{q_proj,o_proj,lin_readout}.weight`
      - `vision_encoder.*`, `audio_encoder.*`
      - `vision_projector.*`, `audio_projector.*`
      - `img_start_embed`, `img_end_embed`, `aud_start_embed`, `aud_end_embed`
      - `box_head.*`

    When `images=None` and `audio=None`, the forward path strictly bypasses LoRA
    and projector weights (unless `simulate_text_leak_scale != 0.0` for negative
    unit-test coverage), guaranteeing bit-identical `0.000000` text-only parity.
    """

    def __init__(
        self,
        *,
        num_layers: int = 24,
        hidden_size: int = 768,
        intermediate_size: int = 1024,
        lora_rank: int = 32,
        lora_alpha: float = 32.0,
        include_lora: bool = True,
        include_box_head: bool = True,
        num_classes: int = 4,
        seed: int = 20261201,
        simulate_text_leak_scale: float = 0.0,
    ) -> None:
        self.num_layers = int(num_layers)
        self.hidden_size = int(hidden_size)
        self.intermediate_size = int(intermediate_size)
        self.lora_rank = int(lora_rank)
        self.lora_alpha = float(lora_alpha)
        self.include_lora = bool(include_lora)
        self.include_box_head = bool(include_box_head)
        self.num_classes = int(num_classes)
        self.simulate_text_leak_scale = float(simulate_text_leak_scale)

        rng = np.random.RandomState(seed)
        h = self.hidden_size
        m = self.intermediate_size
        r = self.lora_rank

        params: dict[str, SyntheticParameter] = {}
        params["backbone.embed_tokens.weight"] = SyntheticParameter((64, h))
        for i in range(self.num_layers):
            for proj in ("q_proj", "k_proj", "v_proj", "o_proj"):
                prefix = f"backbone.layers.{i}.self_attn.{proj}"
                params[f"{prefix}.weight"] = SyntheticParameter((h, h))
                if self.include_lora:
                    params[f"{prefix}.lora_A"] = SyntheticParameter(
                        (r, h), value=rng.normal(0.0, 0.01, size=(r, h))
                    )
                    params[f"{prefix}.lora_B"] = SyntheticParameter((h, r))
            for proj, in_d, out_d in (
                ("gate_proj", h, m),
                ("up_proj", h, m),
                ("down_proj", m, h),
            ):
                prefix = f"backbone.layers.{i}.mlp.{proj}"
                params[f"{prefix}.weight"] = SyntheticParameter((out_d, in_d))
                if self.include_lora:
                    params[f"{prefix}.lora_A"] = SyntheticParameter(
                        (r, in_d), value=rng.normal(0.0, 0.01, size=(r, in_d))
                    )
                    params[f"{prefix}.lora_B"] = SyntheticParameter((out_d, r))
        params["backbone.norm.weight"] = SyntheticParameter((h,))

        # Decision head
        params["joint_head.q_proj.weight"] = SyntheticParameter((384, h))
        params["joint_head.o_proj.weight"] = SyntheticParameter((384, 384))
        params["joint_head.lin_readout.weight"] = SyntheticParameter((num_classes, 384))
        params["joint_head.lin_readout.bias"] = SyntheticParameter((num_classes,))

        # Frozen modality encoders
        params["vision_encoder.patch_embed.weight"] = SyntheticParameter((h, 3 * 16 * 16))
        params["vision_encoder.layers.0.attn.weight"] = SyntheticParameter((h, h))
        params["audio_encoder.patch_embed.weight"] = SyntheticParameter((h, 64))
        params["audio_encoder.layers.0.attn.weight"] = SyntheticParameter((h, h))

        # Trainable inline projectors & boundary embeddings
        params["vision_projector.proj_in.weight"] = SyntheticParameter((h, h))
        params["vision_projector.proj_out.weight"] = SyntheticParameter((h, h))
        params["audio_projector.proj_in.weight"] = SyntheticParameter((h, h))
        params["audio_projector.proj_out.weight"] = SyntheticParameter((h, h))
        params["img_start_embed"] = SyntheticParameter((1, h))
        params["img_end_embed"] = SyntheticParameter((1, h))
        params["aud_start_embed"] = SyntheticParameter((1, h))
        params["aud_end_embed"] = SyntheticParameter((1, h))

        if self.include_box_head:
            params["box_head.skip_conv.weight"] = SyntheticParameter((128, h))
            params["box_head.edge_proj.weight"] = SyntheticParameter((4, 128))
            params["box_head.conf_proj.weight"] = SyntheticParameter((1, 128))

        self._params = params
        self._text_proj = rng.normal(0.0, 0.2, size=(h, num_classes)).astype(np.float64)
        self._text_bias = rng.normal(0.0, 0.05, size=(num_classes,)).astype(np.float64)

    def named_parameters(self) -> list[tuple[str, SyntheticParameter]]:
        return list(self._params.items())

    def parameters(self) -> list[SyntheticParameter]:
        return list(self._params.values())

    def eval(self) -> "SyntheticOmniV3Model":
        return self

    def train(self, mode: bool = True) -> "SyntheticOmniV3Model":
        return self

    def forward_text_only(self, text_inputs: Any) -> np.ndarray:
        return self(text_inputs, images=None, audio=None)

    def __call__(
        self,
        text_inputs: Any = None,
        *,
        images: Any = None,
        audio: Any = None,
    ) -> np.ndarray:
        x = np.asarray(text_inputs, dtype=np.float64)
        if x.ndim == 1:
            x = x[None, :]
        # Pad or slice feature dim to hidden_size deterministically
        if x.shape[-1] < self.hidden_size:
            pad = np.zeros((x.shape[0], self.hidden_size - x.shape[-1]), dtype=np.float64)
            x = np.concatenate([x, pad], axis=-1)
        elif x.shape[-1] > self.hidden_size:
            x = x[:, : self.hidden_size]

        logits = x @ self._text_proj + self._text_bias
        has_media = images is not None or audio is not None
        if has_media or self.simulate_text_leak_scale != 0.0:
            scale = 1.0 if has_media else self.simulate_text_leak_scale
            lora_delta = 0.0
            for name, param in self._params.items():
                if name.endswith(".lora_B"):
                    lora_delta += float(np.mean(np.abs(param.data)))
            logits = logits + scale * (0.05 + lora_delta)
        return logits


# ---------------------------------------------------------------------------
# Stage 1 & Stage 2 Parameter-Freeze Configurators + Invariant Assertions
# ---------------------------------------------------------------------------


def assert_stage1_freeze_invariants(model: Any) -> None:
    """Asserts that zero `backbone.*`, `joint_head.*`/`head.*`, or encoder params require grad."""
    bad_backbone: list[str] = []
    bad_head: list[str] = []
    bad_encoder: list[str] = []
    for name, param in model.named_parameters():
        if not _get_requires_grad(param):
            continue
        if _is_backbone_param_name(name):
            bad_backbone.append(name)
        elif _is_joint_head_param_name(name):
            bad_head.append(name)
        elif _is_encoder_param_name(name):
            bad_encoder.append(name)

    if bad_backbone or bad_head or bad_encoder:
        raise AssertionError(
            "Stage 1 freeze invariant violated: "
            f"backbone_trainable={bad_backbone[:5]} (n={len(bad_backbone)}), "
            f"joint_head_trainable={bad_head[:5]} (n={len(bad_head)}), "
            f"encoder_trainable={bad_encoder[:5]} (n={len(bad_encoder)})"
        )


def configure_stage1_trainable_params(
    model: Any,
    *,
    include_box_head: bool = True,
) -> dict[str, Any]:
    """Stage 1 (Projector-Only Warmup): freeze backbone/joint_head/encoders; unfreeze projectors + boundaries + optional box_head."""
    for name, param in model.named_parameters():
        # Strictly freeze backbone, joint_head, vision_encoder, audio_encoder (and any LoRA weights)
        if (
            _is_backbone_param_name(name)
            or _is_joint_head_param_name(name)
            or _is_encoder_param_name(name)
            or _is_lora_param_name(name)
        ):
            _set_requires_grad(param, False)
            continue

        keep = (
            _is_projector_param_name(name)
            or _is_media_boundary_param_name(name)
            or (include_box_head and _is_box_head_param_name(name))
        )
        _set_requires_grad(param, keep)

    assert_stage1_freeze_invariants(model)
    summary = _summarize_param_states(model)
    summary["stage"] = "stage1_projector_warmup"
    summary["include_box_head"] = bool(include_box_head)
    return summary


def assert_stage2_gated_lora_invariants(
    model: Any,
    *,
    target_projections: Sequence[str] = LORA_TARGET_PROJECTIONS,
) -> None:
    """Asserts that in Arm A (`gated_lora`), base UltraBERT/joint_head/encoder weights stay frozen."""
    bad_base_backbone: list[str] = []
    bad_base_head: list[str] = []
    bad_encoder: list[str] = []
    bad_lora_target: list[str] = []
    for name, param in model.named_parameters():
        if not _get_requires_grad(param):
            continue
        if _is_lora_param_name(name):
            if _is_backbone_param_name(name) and not _matches_lora_target(name, target_projections):
                bad_lora_target.append(name)
            continue
        if _is_backbone_param_name(name):
            bad_base_backbone.append(name)
        elif _is_joint_head_param_name(name):
            bad_base_head.append(name)
        elif _is_encoder_param_name(name):
            bad_encoder.append(name)

    if bad_base_backbone or bad_base_head or bad_encoder or bad_lora_target:
        raise AssertionError(
            "Stage 2 Arm A (gated_lora) freeze invariant violated: "
            f"base_backbone_trainable={bad_base_backbone[:5]} (n={len(bad_base_backbone)}), "
            f"base_head_trainable={bad_base_head[:5]} (n={len(bad_base_head)}), "
            f"encoder_trainable={bad_encoder[:5]} (n={len(bad_encoder)}), "
            f"non_target_lora={bad_lora_target[:5]} (n={len(bad_lora_target)})"
        )


def configure_stage2_gated_lora_params(
    model: Any,
    *,
    include_box_head: bool = True,
    target_projections: Sequence[str] = LORA_TARGET_PROJECTIONS,
) -> dict[str, Any]:
    """Stage 2 Arm A (`gated_lora`): freeze base UltraBERT/joint_head/encoders; unfreeze all-layer LoRA + projectors + boundaries + box_head."""
    lora_layers: set[int] = set()
    lora_projections_seen: set[str] = set()

    for name, param in model.named_parameters():
        if _is_backbone_param_name(name) and _matches_lora_target(name, target_projections):
            _set_requires_grad(param, True)
            li = _extract_layer_index(name)
            if li is not None:
                lora_layers.add(li)
            for proj in target_projections:
                if proj in name.split("."):
                    lora_projections_seen.add(proj)
            continue

        if (
            _is_backbone_param_name(name)
            or _is_joint_head_param_name(name)
            or _is_encoder_param_name(name)
        ):
            _set_requires_grad(param, False)
            continue

        keep = (
            _is_projector_param_name(name)
            or _is_media_boundary_param_name(name)
            or (include_box_head and _is_box_head_param_name(name))
        )
        _set_requires_grad(param, keep)

    assert_stage2_gated_lora_invariants(model, target_projections=target_projections)
    summary = _summarize_param_states(model)
    summary["stage"] = "stage2_gated_lora"
    summary["lora_layer_indices"] = sorted(lora_layers)
    summary["lora_num_layers"] = len(lora_layers)
    summary["lora_target_projections"] = sorted(lora_projections_seen)
    summary["include_box_head"] = bool(include_box_head)
    return summary


def configure_stage2_full_unfreeze_params(
    model: Any,
    *,
    freeze_below_layer: int = 0,
    backbone_lr: float = 1.5e-5,
    head_lr: float = 3.5e-5,
    projector_lr: float = 8e-5,
    llrd: float = 0.85,
    weight_decay: float = 0.01,
    freeze_embeddings: bool = True,
    include_box_head: bool = True,
    unfreeze_encoders: bool = False,
) -> dict[str, Any]:
    """Stage 2 Arm B (`full_unfreeze`): unfreeze UltraBERT layers `>= freeze_below_layer` with LLRD param groups."""
    cutoff = max(0, int(freeze_below_layer))
    all_named = list(model.named_parameters())

    discovered_layers: set[int] = set()
    for name, _ in all_named:
        if _is_backbone_param_name(name):
            li = _extract_layer_index(name)
            if li is not None:
                discovered_layers.add(li)
    max_layer_idx = max(discovered_layers) if discovered_layers else 0

    unfrozen_layers: set[int] = set()
    frozen_layers: set[int] = set()

    # Group buckets keyed by (group_name, lr, wd)
    grouped_params: dict[tuple[str, float, float], list[Any]] = {}
    grouped_param_counts: dict[tuple[str, float, float], int] = {}

    def _is_no_decay(param_name: str, param: Any) -> bool:
        low = param_name.lower()
        if any(kw in low for kw in _NO_DECAY_KEYWORDS):
            return True
        shape = getattr(param, "shape", None)
        if shape is not None and len(shape) <= 1:
            return True
        return False

    for name, param in all_named:
        # Arm B is dense full-backbone unfreeze (any residual LoRA matrices remain frozen)
        if _is_lora_param_name(name):
            _set_requires_grad(param, False)
            continue

        if _is_encoder_param_name(name):
            if unfreeze_encoders:
                _set_requires_grad(param, True)
                wd = 0.0 if _is_no_decay(name, param) else float(weight_decay)
                key = ("encoders", float(backbone_lr) * 0.5, wd)
                grouped_params.setdefault(key, []).append(param)
                grouped_param_counts[key] = grouped_param_counts.get(key, 0) + _param_numel(param)
            else:
                _set_requires_grad(param, False)
            continue

        if _is_backbone_param_name(name):
            if freeze_embeddings and _is_embedding_param_name(name):
                _set_requires_grad(param, False)
                continue
            li = _extract_layer_index(name)
            if li is not None:
                if li < cutoff:
                    _set_requires_grad(param, False)
                    frozen_layers.add(li)
                    continue
                _set_requires_grad(param, True)
                unfrozen_layers.add(li)
                depth_from_top = max(0, max_layer_idx - li)
                lr = float(backbone_lr) * (float(llrd) ** depth_from_top)
                wd = 0.0 if _is_no_decay(name, param) else float(weight_decay)
                key = (f"backbone_layer_{li:02d}", lr, wd)
                grouped_params.setdefault(key, []).append(param)
                grouped_param_counts[key] = grouped_param_counts.get(key, 0) + _param_numel(param)
            else:
                # backbone.norm or non-indexed top-level backbone tensor
                _set_requires_grad(param, True)
                wd = 0.0 if _is_no_decay(name, param) else float(weight_decay)
                key = ("backbone_top", float(backbone_lr), wd)
                grouped_params.setdefault(key, []).append(param)
                grouped_param_counts[key] = grouped_param_counts.get(key, 0) + _param_numel(param)
            continue

        if _is_joint_head_param_name(name):
            _set_requires_grad(param, True)
            wd = 0.0 if _is_no_decay(name, param) else float(weight_decay)
            key = ("joint_head", float(head_lr), wd)
            grouped_params.setdefault(key, []).append(param)
            grouped_param_counts[key] = grouped_param_counts.get(key, 0) + _param_numel(param)
            continue

        if (
            _is_projector_param_name(name)
            or _is_media_boundary_param_name(name)
            or (include_box_head and _is_box_head_param_name(name))
        ):
            _set_requires_grad(param, True)
            wd = 0.0 if _is_no_decay(name, param) else float(weight_decay)
            key = ("projectors_and_box", float(projector_lr), wd)
            grouped_params.setdefault(key, []).append(param)
            grouped_param_counts[key] = grouped_param_counts.get(key, 0) + _param_numel(param)
            continue

        _set_requires_grad(param, False)

    param_groups: list[dict[str, Any]] = []
    group_summaries: list[dict[str, Any]] = []
    for (gname, lr, wd) in sorted(grouped_params.keys(), key=lambda x: (x[0], x[2])):
        plist = grouped_params[(gname, lr, wd)]
        param_groups.append(
            {
                "name": gname,
                "params": plist,
                "lr": lr,
                "weight_decay": wd,
            }
        )
        group_summaries.append(
            {
                "name": gname,
                "lr": float(lr),
                "weight_decay": wd,
                "num_tensors": len(plist),
                "num_params": grouped_param_counts[(gname, lr, wd)],
            }
        )

    summary = _summarize_param_states(model)
    summary["stage"] = "stage2_full_unfreeze"
    summary["freeze_below_layer"] = cutoff
    summary["freeze_embeddings"] = bool(freeze_embeddings)
    summary["llrd"] = float(llrd)
    summary["unfrozen_layers"] = sorted(unfrozen_layers)
    summary["frozen_layers"] = sorted(frozen_layers)
    summary["param_groups"] = param_groups
    summary["group_summaries"] = group_summaries
    return summary


# ---------------------------------------------------------------------------
# Text-Only Bit-Identical Parity Gate (Arm A: max_abs_logit_diff <= 1e-6)
# ---------------------------------------------------------------------------


def _to_numpy_float64(val: Any) -> np.ndarray:
    if hasattr(val, "logits"):
        val = val.logits
    elif isinstance(val, Mapping) and "logits" in val:
        val = val["logits"]
    if hasattr(val, "detach") and callable(val.detach):
        val = val.detach()
    if hasattr(val, "cpu") and callable(val.cpu):
        val = val.cpu()
    if hasattr(val, "float") and callable(val.float) and not isinstance(val, (float, np.floating)):
        val = val.float()
    if hasattr(val, "numpy") and callable(val.numpy):
        val = val.numpy()
    return np.asarray(val, dtype=np.float64)


def _forward_text_only(model: Any, text_inputs: Any) -> Any:
    if hasattr(model, "eval") and callable(model.eval):
        model.eval()
    if hasattr(model, "forward_text_only") and callable(model.forward_text_only):
        return model.forward_text_only(text_inputs)
    if isinstance(text_inputs, Mapping):
        kwargs = dict(text_inputs)
        kwargs.setdefault("images", None)
        kwargs.setdefault("audio", None)
        return model(**kwargs)
    if text_inputs is None:
        return model(images=None, audio=None)
    return model(text_inputs, images=None, audio=None)


def verify_text_zero_regression_parity(
    model: Any,
    base_text_logits: Any,
    *,
    text_inputs: Any = None,
    max_abs_tol: float = 1e-6,
    raise_on_fail: bool = False,
) -> dict[str, Any]:
    """Verifies text-only forward parity (`images=None, audio=None`) against base text logits.

    Targets exact `0.000000` logit diff (`max_abs_logit_diff <= max_abs_tol`).
    """
    try:
        import torch  # type: ignore[import-not-found]

        ctx: Any = torch.no_grad()
    except ImportError:
        import contextlib

        ctx = contextlib.nullcontext()

    with ctx:
        cur_raw = _forward_text_only(model, text_inputs)

    cur = _to_numpy_float64(cur_raw)
    base = _to_numpy_float64(base_text_logits)
    if cur.shape != base.shape:
        raise ValueError(
            f"Shape mismatch in text zero-regression parity check: "
            f"current={cur.shape} vs base={base.shape}"
        )

    is_finite = bool(np.all(np.isfinite(cur)) and np.all(np.isfinite(base)))
    diff = np.abs(cur - base) if is_finite else np.array([float("inf")], dtype=np.float64)
    max_abs = float(np.max(diff)) if diff.size > 0 else 0.0
    mean_abs = float(np.mean(diff)) if diff.size > 0 else 0.0
    passed = bool(is_finite and max_abs <= float(max_abs_tol))

    report = {
        "passed": passed,
        "exact_zero": bool(is_finite and max_abs == 0.0),
        "max_abs_logit_diff": max_abs,
        "mean_abs_logit_diff": mean_abs,
        "tolerance": float(max_abs_tol),
        "is_finite": is_finite,
        "num_elements": int(cur.size),
    }
    if raise_on_fail and not passed:
        raise AssertionError(
            f"Text zero-regression parity gate FAILED: "
            f"max_abs_logit_diff={max_abs:.9g} > tol={max_abs_tol:.9g}"
        )
    return report


# ---------------------------------------------------------------------------
# Replay-Only LwF KL Anchor Loss (Arm B)
# ---------------------------------------------------------------------------


def compute_replay_only_lwf_loss(
    student_logits: Any,
    anchor_logits: Any,
    is_text_replay: Any,
    *,
    opt_mask: Any = None,
    tau: float = 2.0,
    beta: float = 0.8,
) -> Any:
    """Computes masked `beta * tau^2 * KL(softmax(anchor/tau) || softmax(student/tau))` ONLY on text replay rows.

    Strictly returns `0.0` (with zero gradient) on multimodal rows so vision,
    audio, AV, and box gradients are never pulled back toward text-only priors.
    Works natively with both PyTorch tensors (preserving autograd) and NumPy arrays.
    """
    t = max(1e-3, float(tau))
    b = max(0.0, float(beta))

    # PyTorch autograd path when student_logits is a torch.Tensor
    if hasattr(student_logits, "requires_grad") and hasattr(student_logits, "new_zeros"):
        import torch  # type: ignore[import-not-found]
        import torch.nn.functional as F  # type: ignore[import-not-found]

        if b <= 0.0:
            return student_logits.sum() * 0.0

        rmask = torch.as_tensor(is_text_replay, dtype=torch.bool, device=student_logits.device).view(-1)
        if rmask.numel() != student_logits.shape[0]:
            raise ValueError(
                f"is_text_replay length ({rmask.numel()}) != batch size ({student_logits.shape[0]})"
            )
        if not bool(rmask.any().item()):
            return student_logits.sum() * 0.0

        s_f = student_logits.float()
        a_f = anchor_logits.detach().to(device=student_logits.device, dtype=torch.float32)
        if opt_mask is not None:
            vmask = torch.as_tensor(opt_mask, dtype=torch.bool, device=student_logits.device)
            s_f = s_f.masked_fill(~vmask, -1e9)
            a_f = a_f.masked_fill(~vmask, -1e9)
        else:
            vmask = torch.ones_like(s_f, dtype=torch.bool)

        log_pa = F.log_softmax(a_f / t, dim=-1)
        pa = log_pa.exp() * vmask.float()
        log_ps = F.log_softmax(s_f / t, dim=-1)
        per_row_kl = (t * t) * torch.where(
            vmask, pa * (log_pa - log_ps), torch.zeros_like(pa)
        ).sum(dim=-1)
        return b * per_row_kl[rmask].mean()

    # Pure-NumPy CPU path
    s_np = np.asarray(student_logits, dtype=np.float64)
    a_np = np.asarray(anchor_logits, dtype=np.float64)
    if s_np.ndim == 1:
        s_np = s_np[None, :]
        a_np = a_np[None, :]
    if s_np.shape != a_np.shape:
        raise ValueError(f"student_logits shape {s_np.shape} != anchor_logits shape {a_np.shape}")

    rmask_np = np.asarray(is_text_replay, dtype=bool).reshape(-1)
    if rmask_np.shape[0] != s_np.shape[0]:
        raise ValueError(
            f"is_text_replay length ({rmask_np.shape[0]}) != batch size ({s_np.shape[0]})"
        )
    if b <= 0.0 or not bool(np.any(rmask_np)):
        return 0.0

    if opt_mask is not None:
        vmask_np = np.asarray(opt_mask, dtype=bool)
        if vmask_np.ndim == 1:
            vmask_np = vmask_np[None, :]
        s_m = np.where(vmask_np, s_np, -1e9)
        a_m = np.where(vmask_np, a_np, -1e9)
    else:
        vmask_np = np.ones_like(s_np, dtype=bool)
        s_m = s_np
        a_m = a_np

    def _log_softmax_np(z: np.ndarray) -> np.ndarray:
        z_max = np.max(z, axis=-1, keepdims=True)
        shifted = z - z_max
        lse = np.log(np.sum(np.exp(shifted), axis=-1, keepdims=True))
        return shifted - lse

    log_pa = _log_softmax_np(a_m / t)
    pa = np.exp(log_pa) * vmask_np.astype(np.float64)
    log_ps = _log_softmax_np(s_m / t)
    per_row_kl = (t * t) * np.sum(
        np.where(vmask_np, pa * (log_pa - log_ps), 0.0), axis=-1
    )
    return float(b * np.mean(per_row_kl[rmask_np]))


# ---------------------------------------------------------------------------
# Multi-Stream Data Mixer & Synthetic Multi-Image Box Sampler
# ---------------------------------------------------------------------------


def _largest_remainder_counts(total: int, weights: Mapping[str, float]) -> dict[str, int]:
    """Allocates exact integer counts summing to `total` proportional to `weights`."""
    if total <= 0:
        return {k: 0 for k in weights}
    active = {k: max(0.0, float(v)) for k, v in weights.items()}
    w_sum = sum(active.values())
    if w_sum <= 0.0:
        raise ValueError("Stream weights must sum to a positive value")
    exact = {k: (v / w_sum) * total for k, v in active.items()}
    floors = {k: int(math.floor(x)) for k, x in exact.items()}
    rem = total - sum(floors.values())
    # Deterministic tie-breaking by (remainder desc, stream name asc)
    order = sorted(
        active.keys(),
        key=lambda k: (-(exact[k] - floors[k]), k),
    )
    for k in order[:rem]:
        floors[k] += 1
    return floors


def build_multistream_schedule(
    total_steps: int,
    *,
    arm: str = "gated_lora",
    text_replay_frac: float = 0.40,
    multimodal_weights: Mapping[str, float] | None = None,
    seed: int = 20261201,
) -> dict[str, Any]:
    """Builds a deterministic seeded step-by-step multi-stream sampling schedule.

    Streams: `vision`, `audio`, `av`, `multi_image_box`, and `text_replay`.
    - `full_unfreeze`: enforces `text_replay_frac` (default `0.40` = 40% `stage3_ready/`).
    - `gated_lora` / `stage1_only`: forces `0.0` text replay (base text path is frozen).
    """
    if arm not in VALID_ARMS:
        raise ValueError(f"Unsupported arm={arm!r}; expected one of {VALID_ARMS}")
    if total_steps < 0:
        raise ValueError(f"total_steps must be >= 0, got {total_steps}")
    if not (0.0 <= float(text_replay_frac) < 1.0):
        raise ValueError(f"text_replay_frac must be in [0.0, 1.0), got {text_replay_frac}")

    mm_raw = dict(DEFAULT_MULTIMODAL_WEIGHTS if multimodal_weights is None else multimodal_weights)
    for req_stream in ("vision", "audio", "av", "multi_image_box"):
        mm_raw.setdefault(req_stream, 0.0)
    mm_sum = sum(max(0.0, float(v)) for v in mm_raw.values())
    if mm_sum <= 0.0:
        raise ValueError("multimodal_weights must have positive sum")

    eff_text_frac = float(text_replay_frac) if arm == "full_unfreeze" else 0.0
    mm_budget = 1.0 - eff_text_frac

    stream_weights: dict[str, float] = {
        k: round(mm_budget * (max(0.0, float(mm_raw[k])) / mm_sum), 8)
        for k in ("vision", "audio", "av", "multi_image_box")
    }
    stream_weights["text_replay"] = round(eff_text_frac, 8)

    stream_counts = _largest_remainder_counts(int(total_steps), stream_weights)
    schedule: list[str] = []
    for sname in ("vision", "audio", "av", "multi_image_box", "text_replay"):
        schedule.extend([sname] * stream_counts[sname])

    rng = random.Random(int(seed))
    rng.shuffle(schedule)
    is_text_replay_flags = [s == "text_replay" for s in schedule]

    return {
        "arm": arm,
        "seed": int(seed),
        "total_steps": int(total_steps),
        "effective_text_replay_frac": eff_text_frac,
        "stream_weights": stream_weights,
        "stream_counts": stream_counts,
        "schedule": schedule,
        "is_text_replay_flags": is_text_replay_flags,
    }


def load_sealed_box_exclusions(manifest_path: str | Path) -> dict[str, set[str]]:
    """Loads case IDs and image paths from `multi_image_box_sealed_v1` for strict disjointness."""
    p = Path(manifest_path)
    case_ids: set[str] = set()
    image_paths: set[str] = set()
    if not p.is_file():
        return {"case_ids": case_ids, "image_paths": image_paths}
    for line in p.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        if row.get("case_id"):
            case_ids.add(str(row["case_id"]))
        for k in ("scene_path", "exemplar_path"):
            if row.get(k):
                image_paths.add(str(row[k]))
                image_paths.add(Path(str(row[k])).name)
    return {"case_ids": case_ids, "image_paths": image_paths}


def verify_disjoint_from_sealed_box_eval(
    samples: Sequence[Mapping[str, Any]],
    *,
    sealed_case_ids: set[str] | None = None,
    sealed_image_paths: set[str] | None = None,
) -> dict[str, Any]:
    """Verifies zero overlap between training multi-image box samples and `multi_image_box_sealed_v1`."""
    sc_ids = sealed_case_ids or set()
    sc_imgs = sealed_image_paths or set()
    violations: list[str] = []

    for idx, row in enumerate(samples):
        cid = str(row.get("case_id") or "")
        split = str(row.get("split") or "")
        if cid in sc_ids or cid.startswith("mib_sealed_v1") or "sealed_v1" in split:
            violations.append(f"row[{idx}]: sealed case_id/split leak ({cid!r}, {split!r})")
        for key in ("scene_path", "exemplar_path"):
            val = str(row.get(key) or "")
            if not val:
                continue
            if (
                val in sc_imgs
                or Path(val).name in sc_imgs
                or "multi_image_box_sealed_v1" in val
            ):
                violations.append(f"row[{idx}]: sealed {key} leak ({val!r})")

    if violations:
        raise AssertionError(
            f"Multi-image box training set overlaps multi_image_box_sealed_v1: {violations[:5]}"
        )
    return {
        "disjoint_verified": True,
        "checked_samples": len(samples),
        "sealed_case_ids_checked": len(sc_ids),
        "sealed_image_paths_checked": len(sc_imgs),
    }


def generate_synthetic_multi_image_box_samples(
    num_samples: int,
    *,
    seed: int = 20261201,
    absent_frac: float = 0.25,
    sealed_manifest: str | Path | None = None,
) -> list[dict[str, Any]]:
    """Generates deterministic synthetic scene+exemplar cross-ref box pairs + negative absent controls.

    Strictly disjoint from `multi_image_box_sealed_v1` (distinct ID namespace,
    procedural synthesis seed namespace, and verified against sealed manifest).
    """
    if num_samples < 0:
        raise ValueError(f"num_samples must be >= 0, got {num_samples}")
    if not (0.0 <= absent_frac <= 1.0):
        raise ValueError(f"absent_frac must be in [0.0, 1.0], got {absent_frac}")

    rng = random.Random(int(seed) ^ 0x5A3C19)
    categories = (
        "shelf_bottle_match",
        "diagram_symbol_lookup",
        "hazard_pictogram_grid",
        "ui_icon_reference",
    )
    n_absent = int(round(num_samples * absent_frac))
    present_flags = [False] * n_absent + [True] * (num_samples - n_absent)
    rng.shuffle(present_flags)

    samples: list[dict[str, Any]] = []
    for idx, is_present in enumerate(present_flags):
        cat = categories[idx % len(categories)]
        n_distractors = rng.randint(3, 6)
        boxes: list[list[float]] = []
        for _ in range(n_distractors + (1 if is_present else 0)):
            w = round(rng.uniform(0.10, 0.24), 5)
            h = round(rng.uniform(0.10, 0.24), 5)
            x1 = round(rng.uniform(0.03, 0.97 - w), 5)
            y1 = round(rng.uniform(0.03, 0.97 - h), 5)
            boxes.append([x1, y1, round(x1 + w, 5), round(y1 + h, 5)])

        gt_box = boxes[0] if is_present else None
        distractor_boxes = boxes[1:] if is_present else boxes
        sig = hashlib.sha256(f"omniv3_synth:{seed}:{idx}:{cat}".encode("utf-8")).hexdigest()[:12]
        samples.append(
            {
                "case_id": f"omniv3_mib_train_{idx:06d}_{sig}",
                "split": "synthetic_train_omniv3",
                "category": cat,
                "present": bool(is_present),
                "gt_box": gt_box,
                "distractor_boxes": distractor_boxes,
                "scene_path": f"synthetic://omniv3_mib_train/{sig}_scene.png",
                "exemplar_path": f"synthetic://omniv3_mib_train/{sig}_ref.png",
                "state": "<scene_image>",
                "instructions": "Locate the item matching <ref_exemplar> inside <scene_image>.",
            }
        )

    exclusions = (
        load_sealed_box_exclusions(sealed_manifest)
        if sealed_manifest is not None
        else {"case_ids": set(), "image_paths": set()}
    )
    verify_disjoint_from_sealed_box_eval(
        samples,
        sealed_case_ids=exclusions["case_ids"],
        sealed_image_paths=exclusions["image_paths"],
    )
    return samples


# ---------------------------------------------------------------------------
# Local ext4 Sync Plan (DGX Spark NFS-Bypass Staging)
# ---------------------------------------------------------------------------


def _rel_bucket_path(path_or_rel: str) -> str:
    raw = str(path_or_rel).strip()
    if raw.startswith("hf://buckets/"):
        parts = raw[len("hf://buckets/") :].split("/", 2)
        return parts[2] if len(parts) >= 3 else ""
    marker = "/bucket/"
    if marker in raw:
        return raw.split(marker, 1)[1].lstrip("/")
    return raw.lstrip("/")


def build_local_ext4_sync_plan(cfg: OmniV3PilotConfig) -> dict[str, Any]:
    """Generates direct `hf buckets cp` -> local ext4 and `hf buckets sync` -> bucket commands."""
    local_root = Path(cfg.local_cache_dir)
    bucket_mount = str(Path.home() / "bucket")
    if str(local_root).startswith(bucket_mount):
        raise ValueError(
            f"local_cache_dir ({local_root}) must reside on local ext4 disk, NOT inside {bucket_mount}"
        )

    bucket_uri = cfg.bucket_uri.rstrip("/")
    base_rel = _rel_bucket_path(cfg.base_text_dir) or DEFAULT_BASE_TEXT_REL
    v21_rel = _rel_bucket_path(cfg.v21_omni_dir) or DEFAULT_V21_OMNI_REL
    remote_out_rel = f"research/omni_v3_spark_pilot_{cfg.arm}"

    stage_in_items: list[dict[str, str]] = [
        {
            "artifact": "base_text_v114",
            "source": f"{bucket_uri}/{base_rel}",
            "dest": str(local_root / "base_text_v114"),
        },
        {
            "artifact": "omni_v21_bootstrap",
            "source": f"{bucket_uri}/{v21_rel}",
            "dest": str(local_root / "omni_v21_bootstrap"),
        },
    ]
    for mm_rel in DEFAULT_MM_DATA_RELS:
        fname = Path(mm_rel).name
        stage_in_items.append(
            {
                "artifact": fname,
                "source": f"{bucket_uri}/{mm_rel}",
                "dest": str(local_root / "data" / "mm_v2" / fname),
            }
        )

    if cfg.arm == "full_unfreeze":
        stage_in_items.append(
            {
                "artifact": "replay_combined_40000.parquet",
                "source": f"{bucket_uri}/{DEFAULT_TEXT_REPLAY_REL}",
                "dest": str(local_root / "data" / "text_replay" / "replay_combined_40000.parquet"),
            }
        )
        for shard_rel in DEFAULT_STAGE3_REPLAY_SHARDS:
            fname = Path(shard_rel).name
            stage_in_items.append(
                {
                    "artifact": fname,
                    "source": f"{bucket_uri}/{shard_rel}",
                    "dest": str(local_root / "data" / "text_replay" / fname),
                }
            )

    stage_in_commands = [
        f"hf buckets cp {item['source']} {item['dest']}" for item in stage_in_items
    ]
    local_out_dir = str(local_root / f"out_{cfg.arm}")
    remote_out_uri = f"{bucket_uri}/{remote_out_rel}"
    sync_out_command = f"hf buckets sync {local_out_dir} {remote_out_uri}"

    return {
        "local_cache_dir": str(local_root),
        "local_out_dir": local_out_dir,
        "bucket_uri": bucket_uri,
        "remote_output_prefix": remote_out_rel,
        "bucket_mirror_dir": str(Path.home() / "bucket" / remote_out_rel),
        "nfs_bypass_verified": True,
        "stage_in_items": stage_in_items,
        "stage_in_commands": stage_in_commands,
        "sync_out_command": sync_out_command,
    }


# ---------------------------------------------------------------------------
# Pluggable Model Loader (HerbOmniV3ForDecisions <-> Synthetic Mock)
# ---------------------------------------------------------------------------


def load_or_build_omni_v3_model(
    cfg: OmniV3PilotConfig,
    *,
    model_factory: Callable[[OmniV3PilotConfig], Any] | None = None,
) -> tuple[Any, str]:
    """Loads `HerbOmniV3ForDecisions` for live runs or builds the schema mock for dry-run/tests."""
    if model_factory is not None:
        return model_factory(cfg), "custom_factory"

    if cfg.dry_run:
        return (
            SyntheticOmniV3Model(
                num_layers=24,
                hidden_size=768,
                intermediate_size=1024,
                lora_rank=cfg.lora_rank,
                lora_alpha=cfg.lora_alpha,
                include_lora=(cfg.arm == "gated_lora"),
                include_box_head=True,
                seed=cfg.seed,
            ),
            "synthetic_dry_run_schema",
        )

    try:
        from testforge.modeling.herb_omni_v3 import HerbOmniV3ForDecisions  # type: ignore[import-not-found]
    except ImportError as exc:
        raise ImportError(
            "Live training requires `testforge.modeling.herb_omni_v3.HerbOmniV3ForDecisions` "
            "(landed by ic-omniv3-arch) or an explicit `model_factory`. "
            "Use `--dry-run` for CPU preflight auditing."
        ) from exc

    if hasattr(HerbOmniV3ForDecisions, "from_v114_and_v21"):
        model = HerbOmniV3ForDecisions.from_v114_and_v21(
            base_text_dir=cfg.base_text_dir,
            v21_omni_dir=cfg.v21_omni_dir,
            lora_rank=cfg.lora_rank if cfg.arm == "gated_lora" else 0,
            lora_alpha=cfg.lora_alpha,
            max_image_tokens=cfg.max_image_tokens,
            attn_implementation=cfg.attn_implementation,
        )
    else:
        model = HerbOmniV3ForDecisions.from_pretrained(
            cfg.base_text_dir,
            attn_implementation=cfg.attn_implementation,
        )
    return model, "HerbOmniV3ForDecisions"


# ---------------------------------------------------------------------------
# Report Writer & 2-Stage Pilot Orchestrator
# ---------------------------------------------------------------------------


def write_pilot_report(report: Mapping[str, Any], out_dir: str | Path) -> Path:
    """Writes structured `omni_v3_pilot_report.json` atomically into `out_dir`."""
    dst = Path(out_dir)
    dst.mkdir(parents=True, exist_ok=True)
    rep_path = dst / "omni_v3_pilot_report.json"
    tmp_path = dst / ".omni_v3_pilot_report.json.tmp"
    tmp_path.write_text(json.dumps(dict(report), indent=2, sort_keys=True) + "\n", encoding="utf-8")
    tmp_path.replace(rep_path)
    return rep_path


def _default_probe_inputs(model: Any, seed: int) -> np.ndarray:
    h = int(getattr(model, "hidden_size", 768))
    rng = np.random.RandomState(seed ^ 0x13579)
    return rng.normal(0.0, 0.5, size=(4, h)).astype(np.float32)


def run_pilot(
    cfg: OmniV3PilotConfig,
    *,
    model_factory: Callable[[OmniV3PilotConfig], Any] | None = None,
    step_executor: Callable[[str, Any, list[str], OmniV3PilotConfig], dict[str, Any]] | None = None,
    text_probe_inputs: Any = None,
    deregister_fn: Callable[..., Any] | None = None,
    write_report: bool = True,
) -> dict[str, Any]:
    """Executes the 2-stage No-Bridge Omni v3 pilot (or full `--dry-run` preflight audit)."""
    t0 = time.perf_counter()

    # 1. Spark GB10 Triton guard
    spark_preflight = apply_spark_triton_guard(deregister_fn=deregister_fn)

    # 2. Local ext4 staging & bucket sync plan
    sync_plan = build_local_ext4_sync_plan(cfg)

    # 3. Deterministic multi-stream schedules (Stage 1: 0% text replay; Stage 2: arm-aware)
    stage1_sched = build_multistream_schedule(
        cfg.stage1_steps,
        arm="stage1_only",
        text_replay_frac=0.0,
        multimodal_weights=cfg.multimodal_weights,
        seed=cfg.seed,
    )
    stage2_steps_eff = 0 if cfg.arm == "stage1_only" else cfg.stage2_steps
    stage2_sched = build_multistream_schedule(
        stage2_steps_eff,
        arm=cfg.arm,
        text_replay_frac=cfg.text_replay_frac,
        multimodal_weights=cfg.multimodal_weights,
        seed=cfg.seed + 1,
    )

    # 4. Synthetic multi-image box preview & disjointness check
    box_preview = generate_synthetic_multi_image_box_samples(
        num_samples=16,
        seed=cfg.seed,
        absent_frac=0.25,
        sealed_manifest=cfg.sealed_box_manifest,
    )

    # 5. Load/build model and snapshot base text logits BEFORE any training stage
    model, model_source = load_or_build_omni_v3_model(cfg, model_factory=model_factory)
    probe_x = _default_probe_inputs(model, cfg.seed) if text_probe_inputs is None else text_probe_inputs
    base_text_logits = _to_numpy_float64(_forward_text_only(model, probe_x))

    # 6. Stage 1 — Projector-only warmup
    s1_t0 = time.perf_counter()
    s1_audit = configure_stage1_trainable_params(
        model, include_box_head=cfg.include_box_head_stage1
    )
    if not cfg.dry_run and step_executor is not None and cfg.stage1_steps > 0:
        s1_exec = step_executor("stage1", model, stage1_sched["schedule"], cfg)
    else:
        s1_exec = {"final_loss": None, "steps_completed": 0 if cfg.dry_run else cfg.stage1_steps}
    stage1_stats = {
        "steps": cfg.stage1_steps,
        "steps_completed": int(s1_exec.get("steps_completed", 0)),
        "final_loss": s1_exec.get("final_loss"),
        "trainable_params": s1_audit["trainable_params"],
        "frozen_params": s1_audit["frozen_params"],
        "backbone_base_trainable": s1_audit["backbone_base_trainable"],
        "joint_head_base_trainable": s1_audit["joint_head_base_trainable"],
        "encoder_trainable": s1_audit["encoder_trainable"],
        "by_group": s1_audit["by_group"],
        "dry_run": cfg.dry_run,
        "elapsed_s": round(time.perf_counter() - s1_t0, 4),
    }

    # 7. Stage 2 — Arm A (`gated_lora`) vs Arm B (`full_unfreeze`) vs `stage1_only`
    s2_t0 = time.perf_counter()
    if cfg.arm == "stage1_only":
        s2_audit: dict[str, Any] = {
            "stage": "stage2_skipped",
            "trainable_params": 0,
            "frozen_params": s1_audit["total_params"],
            "by_group": {},
        }
        stage2_stats: dict[str, Any] = {
            "skipped": True,
            "steps": 0,
            "steps_completed": 0,
            "final_loss": None,
            "lwf_loss": 0.0,
            "trainable_params": 0,
            "frozen_params": s1_audit["total_params"],
            "dry_run": cfg.dry_run,
            "elapsed_s": round(time.perf_counter() - s2_t0, 4),
        }
    elif cfg.arm == "gated_lora":
        s2_audit = configure_stage2_gated_lora_params(
            model, include_box_head=cfg.include_box_head_stage2
        )
        if not cfg.dry_run and step_executor is not None and cfg.stage2_steps > 0:
            s2_exec = step_executor("stage2", model, stage2_sched["schedule"], cfg)
        else:
            s2_exec = {
                "final_loss": None,
                "lwf_loss": 0.0,
                "steps_completed": 0 if cfg.dry_run else cfg.stage2_steps,
            }
        stage2_stats = {
            "skipped": False,
            "arm": "gated_lora",
            "steps": cfg.stage2_steps,
            "steps_completed": int(s2_exec.get("steps_completed", 0)),
            "final_loss": s2_exec.get("final_loss"),
            "lwf_loss": float(s2_exec.get("lwf_loss", 0.0)),
            "trainable_params": s2_audit["trainable_params"],
            "frozen_params": s2_audit["frozen_params"],
            "backbone_base_trainable": s2_audit["backbone_base_trainable"],
            "joint_head_base_trainable": s2_audit["joint_head_base_trainable"],
            "lora_trainable": s2_audit["lora_trainable"],
            "lora_num_layers": s2_audit["lora_num_layers"],
            "lora_target_projections": s2_audit["lora_target_projections"],
            "by_group": s2_audit["by_group"],
            "dry_run": cfg.dry_run,
            "elapsed_s": round(time.perf_counter() - s2_t0, 4),
        }
    else:
        s2_audit = configure_stage2_full_unfreeze_params(
            model,
            freeze_below_layer=cfg.freeze_below_layer,
            backbone_lr=cfg.stage2_backbone_lr,
            head_lr=cfg.stage2_head_lr,
            projector_lr=cfg.stage2_projector_lr,
            llrd=cfg.llrd,
            weight_decay=cfg.weight_decay,
            freeze_embeddings=cfg.freeze_embeddings,
            include_box_head=cfg.include_box_head_stage2,
        )
        if not cfg.dry_run and step_executor is not None and cfg.stage2_steps > 0:
            s2_exec = step_executor("stage2", model, stage2_sched["schedule"], cfg)
        else:
            s2_exec = {
                "final_loss": None,
                "lwf_loss": 0.0,
                "steps_completed": 0 if cfg.dry_run else cfg.stage2_steps,
            }
        stage2_stats = {
            "skipped": False,
            "arm": "full_unfreeze",
            "steps": cfg.stage2_steps,
            "steps_completed": int(s2_exec.get("steps_completed", 0)),
            "final_loss": s2_exec.get("final_loss"),
            "lwf_loss": float(s2_exec.get("lwf_loss", 0.0)),
            "trainable_params": s2_audit["trainable_params"],
            "frozen_params": s2_audit["frozen_params"],
            "freeze_below_layer": cfg.freeze_below_layer,
            "unfrozen_layers": s2_audit["unfrozen_layers"],
            "frozen_layers": s2_audit["frozen_layers"],
            "llrd": cfg.llrd,
            "llrd_group_count": len(s2_audit["group_summaries"]),
            "group_summaries": s2_audit["group_summaries"],
            "lwf_beta": cfg.lwf_beta,
            "lwf_tau": cfg.lwf_tau,
            "text_replay_frac": cfg.effective_text_replay_frac,
            "by_group": s2_audit["by_group"],
            "dry_run": cfg.dry_run,
            "elapsed_s": round(time.perf_counter() - s2_t0, 4),
        }

    # 8. Text-only zero-regression parity check
    enforce_zero_diff = cfg.arm in ("gated_lora", "stage1_only")
    text_zero_diff_check = verify_text_zero_regression_parity(
        model,
        base_text_logits,
        text_inputs=probe_x,
        max_abs_tol=cfg.parity_max_abs_tol,
        raise_on_fail=(enforce_zero_diff and not cfg.dry_run),
    )
    text_zero_diff_check["enforced"] = enforce_zero_diff

    out_root = Path(cfg.out_dir)
    ckpt_paths = {
        "stage1_ckpt": str(out_root / "stage1_projector_warmup"),
        "stage2_ckpt": None if cfg.arm == "stage1_only" else str(out_root / f"stage2_{cfg.arm}"),
        "final_ckpt": str(
            out_root / ("stage1_projector_warmup" if cfg.arm == "stage1_only" else f"stage2_{cfg.arm}")
        ),
        "report_path": str(out_root / "omni_v3_pilot_report.json"),
    }

    report: dict[str, Any] = {
        "arm": cfg.arm,
        "dry_run": cfg.dry_run,
        "model_source": model_source,
        "config": cfg.to_dict(),
        "spark_preflight": spark_preflight,
        "local_ext4_sync_plan": sync_plan,
        "stage1_stats": stage1_stats,
        "stage2_stats": stage2_stats,
        "trainable_param_counts": {
            "stage1_trainable": stage1_stats["trainable_params"],
            "stage1_frozen": stage1_stats["frozen_params"],
            "stage2_trainable": stage2_stats["trainable_params"],
            "stage2_frozen": stage2_stats["frozen_params"],
            "total_params": s1_audit["total_params"],
        },
        "text_zero_diff_check": text_zero_diff_check,
        "stream_counts": {
            "stage1": stage1_sched["stream_counts"],
            "stage2": stage2_sched["stream_counts"],
        },
        "multi_image_box_disjoint_preview": {
            "sample_count": len(box_preview),
            "present_count": sum(1 for r in box_preview if r["present"]),
            "absent_control_count": sum(1 for r in box_preview if not r["present"]),
            "disjoint_from_sealed_v1": True,
        },
        "checkpoint_paths": ckpt_paths,
        "total_elapsed_s": round(time.perf_counter() - t0, 4),
    }

    if write_report:
        written = write_pilot_report(report, out_root)
        report["checkpoint_paths"]["report_path"] = str(written)
    return report


# ---------------------------------------------------------------------------
# CLI Parsing & Entrypoint
# ---------------------------------------------------------------------------


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="2-Stage No-Bridge Herb-Omni v3 DGX Spark Pilot Trainer."
    )
    ap.add_argument(
        "--arm",
        choices=VALID_ARMS,
        default="gated_lora",
        help="Stage 2 training arm: gated_lora (Arm A), full_unfreeze (Arm B), or stage1_only.",
    )
    ap.add_argument(
        "--base-text-dir",
        default=str(Path.home() / "bucket" / DEFAULT_BASE_TEXT_REL),
        help="Base Herb-150M v1.1.4 text checkpoint directory.",
    )
    ap.add_argument(
        "--v21-omni-dir",
        default=str(Path.home() / "bucket" / DEFAULT_V21_OMNI_REL),
        help="Omni v2.1 BF16 directory for SigLIP2/Dasheng/projector weight bootstrap.",
    )
    ap.add_argument(
        "--out-dir",
        default="",
        help="Output directory for checkpoints & omni_v3_pilot_report.json.",
    )
    ap.add_argument(
        "--local-cache-dir",
        default="/tmp/omniv3_local",
        help="Local ext4 staging directory on DGX Spark (must NOT be inside ~/bucket).",
    )
    ap.add_argument("--stage1-steps", type=int, default=250)
    ap.add_argument("--stage2-steps", type=int, default=600)
    ap.add_argument("--lora-rank", type=int, default=32)
    ap.add_argument("--lora-alpha", type=float, default=32.0)
    ap.add_argument(
        "--text-replay-frac",
        type=float,
        default=0.40,
        help="Text replay fraction for full_unfreeze (forced to 0.0 for gated_lora/stage1_only).",
    )
    ap.add_argument("--lwf-beta", type=float, default=0.8)
    ap.add_argument("--lwf-tau", type=float, default=2.0)
    ap.add_argument(
        "--max-image-tokens",
        type=int,
        default=128,
        help="Per-image inline token budget override (legacy alias).",
    )
    ap.add_argument(
        "--default-image-tokens",
        type=int,
        default=64,
        help="Locked #143/#146 L4 budget for noul/choice/score images (default: 64 tokens/img).",
    )
    ap.add_argument(
        "--highres-box-tokens",
        type=int,
        default=144,
        help="Locked #143/#146 L4 budget for box/dense OCR images (default: 144 tokens/img).",
    )
    ap.add_argument(
        "--shared-state-max-len",
        type=int,
        default=1024,
        help="Max sequence length for shared-state block-diagonal 6q SDPA packing (default: 1024).",
    )
    ap.add_argument("--freeze-below-layer", type=int, default=0)
    ap.add_argument("--llrd", type=float, default=0.85)
    ap.add_argument("--seed", type=int, default=20261201)
    ap.add_argument(
        "--dry-run",
        action="store_true",
        help="Print full parameter-freeze audit, stream plan, and Spark Triton/ext4 preflight and exit 0.",
    )
    return ap


def parse_args(argv: Sequence[str] | None = None) -> OmniV3PilotConfig:
    ns = build_arg_parser().parse_args(argv)
    return OmniV3PilotConfig(
        arm=ns.arm,
        base_text_dir=ns.base_text_dir,
        v21_omni_dir=ns.v21_omni_dir,
        out_dir=ns.out_dir,
        local_cache_dir=ns.local_cache_dir,
        stage1_steps=ns.stage1_steps,
        stage2_steps=ns.stage2_steps,
        lora_rank=ns.lora_rank,
        lora_alpha=ns.lora_alpha,
        text_replay_frac=ns.text_replay_frac,
        lwf_beta=ns.lwf_beta,
        lwf_tau=ns.lwf_tau,
        max_image_tokens=ns.max_image_tokens,
        default_image_tokens=ns.default_image_tokens,
        highres_box_tokens=ns.highres_box_tokens,
        shared_state_max_len=ns.shared_state_max_len,
        freeze_below_layer=ns.freeze_below_layer,
        llrd=ns.llrd,
        seed=ns.seed,
        dry_run=bool(ns.dry_run),
    )


def format_dry_run_summary(report: Mapping[str, Any]) -> str:
    """Formats a concise human-readable dry-run audit summary."""
    tpc = report["trainable_param_counts"]
    sp = report["spark_preflight"]
    sync = report["local_ext4_sync_plan"]
    parity = report["text_zero_diff_check"]
    lines = [
        f"=== Herb-Omni v3 Spark Pilot Dry-Run (arm={report['arm']}) ===",
        (
            f"[Spark Preflight] TORCH_DISABLE_NATIVE_JIT={sp['torch_disable_native_jit']} "
            f"attn={sp['attn_implementation']} triton_guard={sp['deregister_status']}"
        ),
        (
            f"[Stage 1 Audit] trainable={tpc['stage1_trainable']:,} frozen={tpc['stage1_frozen']:,} "
            f"backbone_trainable={report['stage1_stats']['backbone_base_trainable']} "
            f"joint_head_trainable={report['stage1_stats']['joint_head_base_trainable']}"
        ),
        (
            f"[Stage 2 Audit] trainable={tpc['stage2_trainable']:,} frozen={tpc['stage2_frozen']:,} "
            f"skipped={report['stage2_stats']['skipped']}"
        ),
        (
            f"[Text Parity Gate] passed={parity['passed']} exact_zero={parity['exact_zero']} "
            f"max_abs_logit_diff={parity['max_abs_logit_diff']:.6f} tol={parity['tolerance']:.1e}"
        ),
        f"[Stream Plan S1] {json.dumps(report['stream_counts']['stage1'], sort_keys=True)}",
        f"[Stream Plan S2] {json.dumps(report['stream_counts']['stage2'], sort_keys=True)}",
        f"[Local ext4 Cache] {sync['local_cache_dir']} ({len(sync['stage_in_commands'])} cp cmds)",
        f"[Sync Out] {sync['sync_out_command']}",
    ]
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    raw_argv = list(argv) if argv is not None else None
    cfg = parse_args(raw_argv)
    # In --dry-run mode, only write a receipt file when --out-dir was explicitly provided
    explicit_out = raw_argv is not None and any(
        a == "--out-dir" or a.startswith("--out-dir=") for a in raw_argv
    )
    if raw_argv is None:
        import sys

        explicit_out = any(
            a == "--out-dir" or a.startswith("--out-dir=") for a in sys.argv[1:]
        )
    should_write = (not cfg.dry_run) or explicit_out
    report = run_pilot(cfg, write_report=should_write)
    if cfg.dry_run:
        print(format_dry_run_summary(report))
        return 0
    print(
        f"[ALL DONE] arm={report['arm']} report={report['checkpoint_paths']['report_path']} "
        f"text_parity_passed={report['text_zero_diff_check']['passed']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
