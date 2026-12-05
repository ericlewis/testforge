"""Single-Checkpoint PyTorch Graft: Herb-150M Text + EG2 Vision/Audio Encoders (`HER-69`).

Unifies:
  1. Frozen ``Herb-150M v1.1.4`` (``UltraBERT-150M``, ``H=768``, ``24L``) text trunk
     + ``HybridSetAttentionHead``, wrapped with ContextVar-gated ``ModalityLoRALinear``
     (``modality_lora_context(active=...)``).
  2. ``EmbeddingGemma-2`` modal towers: ``gemma4_vision`` (``167M``, ``768``-d pre/post-pool)
     and ``gemma4_audio`` (``305M``, ``12L`` Conformer, ``1024`` hidden, ``1536`` output_proj).
  3. Lightweight ``RMSNorm + MLP`` ``vision_proj`` (``768 -> 768``) and ``audio_proj``
     (``1536 -> 768``), learnable media boundary vectors (``<img_start/end>``,
     ``<aud_start/end>``), and inline splicing (``splice_inline_media_embeds``).
  4. Bridge-free ``SpatialBoxHeadV3(vis_dim=768, text_dim=768, hidden_dim=256)`` and
     regime-separated modality calibrators (``cal_{a,b}``, ``vision_cal_{a,b}``,
     ``audio_cal_{a,b}``, ``omni_cal_{a,b}``).
  5. Unified single-checkpoint persistence (``save_pretrained`` / ``from_pretrained``) into
     ONE ``config.json`` + flat ``model.safetensors`` matching ``herb_serve_rs``.

Pure-text fast-path invariant (``has_media=False``):
  - Executes ``0`` forward calls on ``gemma4_vision`` and ``gemma4_audio`` (and projectors).
  - Runs inside ``modality_lora_context(active=False)``, producing exact ``0.000000``
    max absolute difference vs unwrapped ``Herb-150M v1.1.4`` regardless of trained
    ``ModalityLoRALinear`` weights.
"""

from __future__ import annotations

import copy
import json
import math
import shutil
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable, Literal, Mapping, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file, save_file

from testforge.core.types import KIND_TO_TYPE_ID
from testforge.modeling.heads import HybridSetAttentionHead
from testforge.modeling.herb_embeddinggemma2 import (
    extract_image_grid_shapes,
    find_image_content_spans,
    ordered_option_pairs,
)
from testforge.modeling.herb_omni_v3 import (
    DEFAULT_MODALITY_LORA_TARGETS,
    MediaSpan,
    ModalityLoRAConfig,
    ModalityLoRALinear,
    PlaceholderSpan,
    SpatialBoxHeadV3,
    SplicedMediaCoord,
    SplicedSequence,
    apply_sliding_window_to_mask,
    attach_modality_lora,
    box_iou_and_giou,
    build_shared_state_block_diag_mask,
    build_shared_state_position_ids,
    compute_spatial_box_v3_loss,
    extract_modality_lora_state_dict,
    find_asset_placeholder_spans,
    is_modality_lora_active,
    merge_modality_lora,
    modality_lora_context,
    should_merge_modality_lora_from_env,
    splice_inline_media_embeds,
    unmerge_modality_lora,
    wrap_media_span,
)
from testforge.training.losses import audit_zero_wd_names, is_zero_wd_param

HERB_150M_GE2_GRAFT_MODEL_TYPE = "herb_150m_ge2_graft"
DEFAULT_HERB_150M_ID = "ericlewis/herb-150m"
DEFAULT_EG2_MODEL_ID = "google/embeddinggemma-2"


def _to_plain_dict(obj: Any) -> dict[str, Any]:
    if obj is None:
        return {}
    if isinstance(obj, Mapping):
        return copy.deepcopy(dict(obj))
    if hasattr(obj, "to_dict"):
        return copy.deepcopy(dict(obj.to_dict()))
    return {k: v for k, v in vars(obj).items() if not k.startswith("_")}


@dataclass
class Herb150mGe2GraftConfig:
    """Unified configuration for ``Herb150mGe2Graft`` matching ``herb_serve_rs/src/config.rs``."""

    model_type: str = HERB_150M_GE2_GRAFT_MODEL_TYPE
    architectures: list[str] = field(default_factory=lambda: ["Herb150mGe2GraftForDecisions"])
    herb150m_name_or_path: str = DEFAULT_HERB_150M_ID
    eg2_name_or_path: str = DEFAULT_EG2_MODEL_ID
    text_pure_bit_invariant: bool = True

    # Herb-150M (UltraBERT) text backbone + HybridSetAttentionHead
    text_hidden_size: int = 768
    num_hidden_layers: int = 24
    intermediate_size: int = 1024
    num_attention_heads: int = 6
    num_key_value_heads: int = 6
    head_dim: int = 128
    vocab_size: int = 49152
    head_width: int = 384
    sab_heads: int = 6
    sab_ffn: int = 768
    scalar_mix_stride: int = 2
    use_scalar_mix: bool = True
    per_type_scalar_mix: bool = True
    init_scale: float = 12.0
    has_mm_head: bool = True

    # EG2 gemma4_vision (167M, 768-d pre/post-pool)
    has_vision: bool = True
    vision_hidden_size: int = 768
    vision_proj_hidden_size: int = 768
    vision_pooling_kernel_size: int = 3
    default_image_tokens: int = 280

    # EG2 gemma4_audio (305M, 12L Conformer H=1024 -> output_proj_dims=1536)
    has_audio: bool = True
    audio_hidden_size: int = 1024
    audio_output_dim: int = 1536
    audio_proj_hidden_size: int = 768
    audio_pool_stride: int = 1

    # Bridge-free SpatialBoxHeadV3
    has_box_head: bool = True
    box_head_version: int = 3
    box_head_dim: int = 256

    # ContextVar-gated Modality LoRA
    modality_lora: ModalityLoRAConfig = field(default_factory=ModalityLoRAConfig)

    # Regime-separated calibrators [choice, score, noul]
    cal_a: list[float] = field(default_factory=lambda: [0.0, 0.0, 0.0])
    cal_b: list[float] = field(default_factory=lambda: [0.0, 0.0, 0.0])
    vision_cal_a: list[float] = field(default_factory=lambda: [0.0, 0.0, 0.0])
    vision_cal_b: list[float] = field(default_factory=lambda: [0.0, 0.0, 0.0])
    audio_cal_a: list[float] = field(default_factory=lambda: [0.0, 0.0, 0.0])
    audio_cal_b: list[float] = field(default_factory=lambda: [0.0, 0.0, 0.0])
    omni_cal_a: list[float] = field(default_factory=lambda: [0.0, 0.0, 0.0])
    omni_cal_b: list[float] = field(default_factory=lambda: [0.0, 0.0, 0.0])

    # Standalone sub-configs for offline zero-download from_pretrained reconstruction & Rust config.rs
    text_config: dict[str, Any] = field(default_factory=dict)
    vision_config: dict[str, Any] = field(default_factory=dict)
    audio_config: dict[str, Any] = field(default_factory=dict)
    decision_config: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.model_type != HERB_150M_GE2_GRAFT_MODEL_TYPE:
            raise ValueError(
                f"Expected model_type={HERB_150M_GE2_GRAFT_MODEL_TYPE!r}, got {self.model_type!r}"
            )
        if not self.text_pure_bit_invariant:
            raise ValueError("Herb150mGe2GraftConfig requires text_pure_bit_invariant=True")
        if isinstance(self.modality_lora, Mapping):
            self.modality_lora = ModalityLoRAConfig.from_dict(self.modality_lora)
        self.text_hidden_size = int(self.text_hidden_size)
        self.num_hidden_layers = int(self.num_hidden_layers)
        self.intermediate_size = int(self.intermediate_size)
        self.num_attention_heads = int(self.num_attention_heads)
        self.num_key_value_heads = int(self.num_key_value_heads)
        self.head_dim = int(self.head_dim)
        self.vocab_size = int(self.vocab_size)
        self.head_width = int(self.head_width)
        self.sab_heads = int(self.sab_heads)
        self.sab_ffn = int(self.sab_ffn)
        self.scalar_mix_stride = int(self.scalar_mix_stride)
        self.vision_hidden_size = int(self.vision_hidden_size)
        self.vision_proj_hidden_size = int(self.vision_proj_hidden_size)
        self.vision_pooling_kernel_size = int(self.vision_pooling_kernel_size)
        self.default_image_tokens = int(self.default_image_tokens)
        self.audio_hidden_size = int(self.audio_hidden_size)
        self.audio_output_dim = int(self.audio_output_dim)
        self.audio_proj_hidden_size = int(self.audio_proj_hidden_size)
        self.audio_pool_stride = int(self.audio_pool_stride)
        self.box_head_version = int(self.box_head_version)
        self.box_head_dim = int(self.box_head_dim)
        if self.audio_pool_stride <= 0:
            raise ValueError(f"audio_pool_stride must be > 0, got {self.audio_pool_stride}")
        for attr in (
            "cal_a",
            "cal_b",
            "vision_cal_a",
            "vision_cal_b",
            "audio_cal_a",
            "audio_cal_b",
            "omni_cal_a",
            "omni_cal_b",
        ):
            vals = [float(x) for x in getattr(self, attr)]
            if len(vals) != 3:
                raise ValueError(f"{attr} must have length 3, got {len(vals)}")
            setattr(self, attr, vals)

    @classmethod
    def from_component_configs(
        cls,
        text_cfg: Any,
        vision_cfg: Any = None,
        audio_cfg: Any = None,
        decision_cfg: Mapping[str, Any] | None = None,
        **overrides: Any,
    ) -> "Herb150mGe2GraftConfig":
        """Build config directly from ``Herb-150M`` + ``EG2`` sub-configs."""
        tc = _to_plain_dict(text_cfg)
        vc = _to_plain_dict(vision_cfg)
        ac = _to_plain_dict(audio_cfg)
        dc = copy.deepcopy(dict(decision_cfg)) if decision_cfg else {}

        hidden = int(tc.get("hidden_size", 768))
        n_heads = int(tc.get("num_attention_heads", 6))
        vis_h = int(vc.get("hidden_size", 768)) if vc else 768
        aud_h = int(ac.get("hidden_size", 1024)) if ac else 1024
        aud_out = int(ac.get("output_proj_dims", aud_h)) if ac else 1536

        kwargs: dict[str, Any] = {
            "text_hidden_size": hidden,
            "num_hidden_layers": int(tc.get("num_hidden_layers", 24)),
            "intermediate_size": int(tc.get("intermediate_size", 1024)),
            "num_attention_heads": n_heads,
            "num_key_value_heads": int(tc.get("num_key_value_heads", n_heads)),
            "head_dim": int(tc.get("head_dim", hidden // max(1, n_heads))),
            "vocab_size": int(tc.get("vocab_size", 49152)),
            "head_width": int(dc.get("head_width", 384)),
            "sab_heads": int(dc.get("sab_heads", 6)),
            "sab_ffn": int(dc.get("sab_ffn", 768)),
            "scalar_mix_stride": int(dc.get("scalar_mix_stride", 2)),
            "use_scalar_mix": bool(dc.get("use_scalar_mix", True)),
            "per_type_scalar_mix": bool(dc.get("per_type_scalar_mix", True)),
            "vision_hidden_size": vis_h,
            "vision_proj_hidden_size": hidden,
            "vision_pooling_kernel_size": int(vc.get("pooling_kernel_size", 3)) if vc else 3,
            "default_image_tokens": int(vc.get("default_output_length", 280)) if vc else 280,
            "audio_hidden_size": aud_h,
            "audio_output_dim": aud_out,
            "audio_proj_hidden_size": hidden,
            "cal_a": [float(x) for x in dc.get("cal_a", [0.0, 0.0, 0.0])],
            "cal_b": [float(x) for x in dc.get("cal_b", [0.0, 0.0, 0.0])],
            "text_config": tc,
            "vision_config": vc,
            "audio_config": ac,
            "decision_config": dc,
        }
        kwargs.update(overrides)
        return cls(**kwargs)

    def to_dict(self) -> dict[str, Any]:
        """Serialize to unified Python + Rust ``config.rs`` compatible dictionary."""
        data = asdict(self)
        data["modality_lora"] = self.modality_lora.to_dict()
        data["vision_projector_in_dim"] = self.vision_hidden_size
        data["vision_projector_out_dim"] = self.text_hidden_size
        data["audio_projector_in_dim"] = self.audio_output_dim
        data["audio_projector_out_dim"] = self.text_hidden_size

        tc = copy.deepcopy(self.text_config) if self.text_config else {}
        tc.setdefault("model_type", "ultrabert")
        tc.setdefault("hidden_size", self.text_hidden_size)
        tc.setdefault("intermediate_size", self.intermediate_size)
        tc.setdefault("num_hidden_layers", self.num_hidden_layers)
        tc.setdefault("num_attention_heads", self.num_attention_heads)
        tc.setdefault("num_key_value_heads", self.num_key_value_heads)
        tc.setdefault("head_dim", self.head_dim)
        tc.setdefault("vocab_size", self.vocab_size)
        data["text_config"] = tc

        vc = copy.deepcopy(self.vision_config) if self.vision_config else {}
        vc.setdefault("model_type", "gemma4_vision")
        vc.setdefault("hidden_size", self.vision_hidden_size)
        vc.setdefault("pooling_kernel_size", self.vision_pooling_kernel_size)
        vc.setdefault("default_output_length", self.default_image_tokens)
        data["vision_config"] = vc

        ac = copy.deepcopy(self.audio_config) if self.audio_config else {}
        ac.setdefault("model_type", "gemma4_audio")
        ac.setdefault("hidden_size", self.audio_hidden_size)
        ac.setdefault("output_proj_dims", self.audio_output_dim)
        data["audio_config"] = ac

        dc = copy.deepcopy(self.decision_config) if self.decision_config else {}
        dc.setdefault("backbone_id", self.herb150m_name_or_path)
        dc["cal_a"] = list(self.cal_a)
        dc["cal_b"] = list(self.cal_b)
        data["decision_config"] = dc

        data["head_config"] = {
            "kind": "hybrid_sab",
            "hidden_size": self.text_hidden_size,
            "num_layers": self.num_hidden_layers,
            "width": self.head_width,
            "sab_heads": self.sab_heads,
            "sab_ffn": self.sab_ffn,
            "scalar_mix_stride": self.scalar_mix_stride,
            "use_scalar_mix": self.use_scalar_mix,
            "per_type_scalar_mix": self.per_type_scalar_mix,
        }
        return data

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "Herb150mGe2GraftConfig":
        raw = dict(data)
        tc = dict(raw.get("text_config") or {})
        vc = dict(raw.get("vision_config") or {})
        ac = dict(raw.get("audio_config") or {})
        dc = dict(raw.get("decision_config") or {})
        hc = dict(raw.get("head_config") or {})

        raw.setdefault("text_hidden_size", tc.get("hidden_size", hc.get("hidden_size", 768)))
        raw.setdefault("num_hidden_layers", tc.get("num_hidden_layers", hc.get("num_layers", 24)))
        raw.setdefault("intermediate_size", tc.get("intermediate_size", 1024))
        raw.setdefault("num_attention_heads", tc.get("num_attention_heads", 6))
        raw.setdefault("num_key_value_heads", tc.get("num_key_value_heads", raw["num_attention_heads"]))
        raw.setdefault("head_dim", tc.get("head_dim", 128))
        raw.setdefault("vocab_size", tc.get("vocab_size", 49152))
        raw.setdefault("head_width", hc.get("width", dc.get("head_width", 384)))
        raw.setdefault("sab_heads", hc.get("sab_heads", dc.get("sab_heads", 6)))
        raw.setdefault("sab_ffn", hc.get("sab_ffn", dc.get("sab_ffn", 768)))
        raw.setdefault("scalar_mix_stride", hc.get("scalar_mix_stride", dc.get("scalar_mix_stride", 2)))
        raw.setdefault("use_scalar_mix", hc.get("use_scalar_mix", dc.get("use_scalar_mix", True)))
        raw.setdefault("per_type_scalar_mix", hc.get("per_type_scalar_mix", dc.get("per_type_scalar_mix", True)))
        raw.setdefault("vision_hidden_size", raw.get("vision_projector_in_dim", vc.get("hidden_size", 768)))
        raw.setdefault("vision_pooling_kernel_size", vc.get("pooling_kernel_size", 3))
        raw.setdefault("audio_hidden_size", ac.get("hidden_size", 1024))
        raw.setdefault(
            "audio_output_dim",
            raw.get("audio_projector_in_dim", ac.get("output_proj_dims", raw["audio_hidden_size"])),
        )
        if "cal_a" not in raw and "cal_a" in dc:
            raw["cal_a"] = dc["cal_a"]
        if "cal_b" not in raw and "cal_b" in dc:
            raw["cal_b"] = dc["cal_b"]
        if "has_mm_head" not in raw:
            if "use_mm_head" in raw:
                raw["has_mm_head"] = bool(raw["use_mm_head"])
            else:
                # Preserve v1 checkpoint backwards-compatibility when field is absent.
                raw["has_mm_head"] = False

        valid = set(cls.__dataclass_fields__)
        return cls(**{k: v for k, v in raw.items() if k in valid})


class _RMSNorm(nn.Module):
    """FP32-stabilized RMSNorm preserving input dtype."""

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = float(eps)
        self.weight = nn.Parameter(torch.ones(int(dim), dtype=torch.float32))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        normed = xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (normed * self.weight.float()).to(dtype=x.dtype)


class ModalityRMSMLPProjector(nn.Module):
    """Lightweight RMSNorm + 2-layer GELU MLP + RMSNorm + bounded ``out_scale`` projector."""

    OUT_SCALE_MAX: float = 0.50

    def __init__(
        self,
        in_dim: int,
        hidden_dim: int,
        out_dim: int,
        *,
        pool_stride: int = 1,
        init_out_scale: float = 0.02,
        eps: float = 1e-6,
    ) -> None:
        super().__init__()
        self.in_dim = int(in_dim)
        self.hidden_dim = int(hidden_dim)
        self.out_dim = int(out_dim)
        self.pool_stride = max(1, int(pool_stride))
        self.in_norm = _RMSNorm(self.in_dim, eps=eps)
        self.fc1 = nn.Linear(self.in_dim, self.hidden_dim, bias=False)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(self.hidden_dim, self.out_dim, bias=False)
        nn.init.normal_(self.fc2.weight, mean=0.0, std=0.02)
        self.out_norm = _RMSNorm(self.out_dim, eps=eps)
        self.out_scale = nn.Parameter(torch.tensor(float(init_out_scale), dtype=torch.float32))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        squeeze = x.ndim == 2
        h = x.unsqueeze(0) if squeeze else x
        if not torch.is_autocast_enabled() and h.dtype != self.in_norm.weight.dtype:
            h = h.to(dtype=self.in_norm.weight.dtype)
        if self.pool_stride > 1:
            if h.shape[1] < self.pool_stride:
                h = F.pad(h, (0, 0, 0, self.pool_stride - h.shape[1]))
            h = F.avg_pool1d(
                h.transpose(1, 2),
                kernel_size=self.pool_stride,
                stride=self.pool_stride,
                ceil_mode=True,
            ).transpose(1, 2)
        h = self.out_norm(self.fc2(self.act(self.fc1(self.in_norm(h)))))
        scale = self.out_scale.clamp(-self.OUT_SCALE_MAX, self.OUT_SCALE_MAX).to(device=h.device, dtype=h.dtype)
        out = h * scale
        return out.squeeze(0) if squeeze else out


class ModalityCalibratorModule(nn.Module):
    """Stores regime-separated cardinality temperature calibrators inside ``model.safetensors``."""

    def __init__(self, config: Herb150mGe2GraftConfig) -> None:
        super().__init__()
        self.cal_a = nn.Parameter(torch.tensor(config.cal_a, dtype=torch.float32), requires_grad=False)
        self.cal_b = nn.Parameter(torch.tensor(config.cal_b, dtype=torch.float32), requires_grad=False)
        self.vision_cal_a = nn.Parameter(torch.tensor(config.vision_cal_a, dtype=torch.float32), requires_grad=False)
        self.vision_cal_b = nn.Parameter(torch.tensor(config.vision_cal_b, dtype=torch.float32), requires_grad=False)
        self.audio_cal_a = nn.Parameter(torch.tensor(config.audio_cal_a, dtype=torch.float32), requires_grad=False)
        self.audio_cal_b = nn.Parameter(torch.tensor(config.audio_cal_b, dtype=torch.float32), requires_grad=False)
        self.omni_cal_a = nn.Parameter(torch.tensor(config.omni_cal_a, dtype=torch.float32), requires_grad=False)
        self.omni_cal_b = nn.Parameter(torch.tensor(config.omni_cal_b, dtype=torch.float32), requires_grad=False)

    def sync_from_config(self, config: Herb150mGe2GraftConfig) -> None:
        with torch.no_grad():
            for name in (
                "cal_a",
                "cal_b",
                "vision_cal_a",
                "vision_cal_b",
                "audio_cal_a",
                "audio_cal_b",
                "omni_cal_a",
                "omni_cal_b",
            ):
                param = getattr(self, name)
                vals = torch.tensor(getattr(config, name), device=param.device, dtype=torch.float32)
                param.copy_(vals)

    def sync_to_config(self, config: Herb150mGe2GraftConfig) -> None:
        for name in (
            "cal_a",
            "cal_b",
            "vision_cal_a",
            "vision_cal_b",
            "audio_cal_a",
            "audio_cal_b",
            "omni_cal_a",
            "omni_cal_b",
        ):
            setattr(config, name, [float(x) for x in getattr(self, name).detach().cpu().tolist()])

    def select_ab(self, *, has_vision: bool, has_audio: bool) -> tuple[torch.Tensor, torch.Tensor]:
        if has_vision and has_audio:
            return self.omni_cal_a, self.omni_cal_b
        if has_vision:
            return self.vision_cal_a, self.vision_cal_b
        if has_audio:
            return self.audio_cal_a, self.audio_cal_b
        return self.cal_a, self.cal_b

    def calibrate_logits(
        self,
        logits: torch.Tensor,
        q_types: torch.Tensor,
        q_num_opts: torch.Tensor,
        *,
        has_vision: bool = False,
        has_audio: bool = False,
    ) -> torch.Tensor:
        a_vec, b_vec = self.select_ab(has_vision=has_vision, has_audio=has_audio)
        qt = q_types.to(device=logits.device, dtype=torch.long).view(-1)
        a_q = a_vec.to(device=logits.device, dtype=torch.float32)[qt]
        b_q = b_vec.to(device=logits.device, dtype=torch.float32)[qt]
        k_clamp = q_num_opts.to(device=logits.device, dtype=torch.float32).clamp_min(2.0)
        log_t = (a_q + b_q * torch.log(k_clamp / 2.0)).clamp(-2.5, 2.5)
        temp = torch.exp(log_t).view(-1, 1)
        return logits.float() / temp


def _is_native_ultrabert(backbone: nn.Module) -> bool:
    b_cfg = getattr(backbone, "config", None)
    return (
        getattr(b_cfg, "model_type", "") == "ultrabert"
        and hasattr(backbone, "embed_tokens")
        and hasattr(backbone, "layers")
        and hasattr(backbone, "rotary_emb")
        and hasattr(backbone, "norm")
    )


def _window_schedule_for_ultrabert(backbone: nn.Module, num_layers: int) -> tuple[list[int | None], list[Any], bool]:
    b_cfg = getattr(backbone, "config", None)
    is_moddict = isinstance(getattr(backbone, "rotary_emb", None), nn.ModuleDict)
    if is_moddict:
        windows = list(getattr(b_cfg, "attention_windows", []))
        rope_keys = list(getattr(b_cfg, "rope_theta", []))
        return windows, rope_keys, True
    layer_types = list(getattr(b_cfg, "layer_types", ["full_attention"] * num_layers))
    sliding_w = int(getattr(b_cfg, "sliding_window", 128) or 128)
    windows = [sliding_w if lt == "sliding_attention" else None for lt in layer_types]
    return windows, layer_types, False


def _prepare_4d_masks(
    *,
    seq_len: int,
    batch_size: int,
    dtype: torch.dtype,
    device: torch.device,
    attention_mask: torch.Tensor | None,
    position_ids: torch.Tensor,
    global_bool_mask: torch.Tensor | None,
    local_bool_mask: torch.Tensor | None,
    windows: Sequence[int | None],
) -> dict[int | None, torch.Tensor]:
    if global_bool_mask is None:
        if attention_mask is None:
            valid = torch.ones((batch_size, seq_len), dtype=torch.bool, device=device)
        elif attention_mask.ndim == 2:
            valid = attention_mask.to(device=device).bool()
        elif attention_mask.ndim == 3:
            global_bool_mask = attention_mask.to(device=device).bool()
            valid = None
        elif attention_mask.ndim == 4:
            global_bool_mask = attention_mask[:, 0].to(device=device).bool()
            valid = None
        else:
            raise ValueError(f"Unsupported attention_mask ndim={attention_mask.ndim}")
        if global_bool_mask is None:
            assert valid is not None
            global_bool_mask = valid.unsqueeze(2) & valid.unsqueeze(1)
    else:
        global_bool_mask = global_bool_mask.to(device=device).bool()
        if global_bool_mask.ndim == 2:
            global_bool_mask = global_bool_mask.unsqueeze(0)
        if global_bool_mask.shape[0] == 1 and batch_size > 1:
            global_bool_mask = global_bool_mask.expand(batch_size, -1, -1)

    eye = torch.eye(seq_len, dtype=torch.bool, device=device).unsqueeze(0)
    g_safe = global_bool_mask | ((~global_bool_mask.any(dim=-1, keepdim=True)) & eye)
    min_val = torch.finfo(dtype).min
    g_add = torch.where(g_safe, 0.0, min_val).to(dtype).unsqueeze(1)
    mask_by_win: dict[int | None, torch.Tensor] = {None: g_add}

    distinct_windows = {w for w in windows if w is not None}
    for w in distinct_windows:
        if local_bool_mask is not None:
            lb = local_bool_mask.to(device=device).bool()
            if lb.ndim == 2:
                lb = lb.unsqueeze(0)
            if lb.shape[0] == 1 and batch_size > 1:
                lb = lb.expand(batch_size, -1, -1)
        else:
            # Logical position_ids window matches both sequential 0..L-1 and packed shared-state passes!
            if batch_size == 1:
                lb = apply_sliding_window_to_mask(g_safe[0], position_ids[0], int(w)).unsqueeze(0)
            else:
                within = (position_ids.unsqueeze(2) - position_ids.unsqueeze(1)).abs() <= int(w)
                lb = g_safe & within
        l_safe = lb | ((~lb.any(dim=-1, keepdim=True)) & eye)
        mask_by_win[w] = torch.where(l_safe, 0.0, min_val).to(dtype).unsqueeze(1)
    return mask_by_win


class Herb150mGe2Graft(nn.Module):
    """Unified Single-Checkpoint ``Herb-150M v1.1.4 + EG2 Vision/Audio`` Graft."""

    def __init__(
        self,
        config: Herb150mGe2GraftConfig,
        *,
        backbone: nn.Module,
        gemma4_vision: nn.Module | None = None,
        gemma4_audio: nn.Module | None = None,
        decision_head: HybridSetAttentionHead | None = None,
        mm_decision_head: HybridSetAttentionHead | None = None,
        box_head: SpatialBoxHeadV3 | None = None,
        attach_lora: bool = True,
    ) -> None:
        super().__init__()
        self.config = config
        self.backbone = backbone
        self.gemma4_vision = gemma4_vision
        self.gemma4_audio = gemma4_audio

        h_dim = int(config.text_hidden_size)
        if config.has_vision:
            self.vision_proj: ModalityRMSMLPProjector | None = ModalityRMSMLPProjector(
                in_dim=config.vision_hidden_size,
                hidden_dim=config.vision_proj_hidden_size,
                out_dim=h_dim,
                pool_stride=1,
            )
            self.img_start_embed: nn.Parameter | None = nn.Parameter(torch.empty(1, h_dim))
            self.img_end_embed: nn.Parameter | None = nn.Parameter(torch.empty(1, h_dim))
            nn.init.normal_(self.img_start_embed, std=0.02)
            nn.init.normal_(self.img_end_embed, std=0.02)
        else:
            self.vision_proj = None
            self.img_start_embed = None
            self.img_end_embed = None

        if config.has_audio:
            self.audio_proj: ModalityRMSMLPProjector | None = ModalityRMSMLPProjector(
                in_dim=config.audio_output_dim,
                hidden_dim=config.audio_proj_hidden_size,
                out_dim=h_dim,
                pool_stride=config.audio_pool_stride,
            )
            self.aud_start_embed: nn.Parameter | None = nn.Parameter(torch.empty(1, h_dim))
            self.aud_end_embed: nn.Parameter | None = nn.Parameter(torch.empty(1, h_dim))
            nn.init.normal_(self.aud_start_embed, std=0.02)
            nn.init.normal_(self.aud_end_embed, std=0.02)
        else:
            self.audio_proj = None
            self.aud_start_embed = None
            self.aud_end_embed = None

        if decision_head is not None:
            self.head = decision_head.float()
        else:
            self.head = HybridSetAttentionHead(
                hidden_size=h_dim,
                num_layers=config.num_hidden_layers,
                width=config.head_width,
                sab_heads=config.sab_heads,
                sab_ffn=config.sab_ffn,
                scalar_mix_stride=config.scalar_mix_stride,
                use_scalar_mix=config.use_scalar_mix,
                per_type_scalar_mix=config.per_type_scalar_mix,
                init_scale=config.init_scale,
            ).float()

        if mm_decision_head is not None:
            self.mm_head: HybridSetAttentionHead | None = mm_decision_head.float()
        elif config.has_mm_head:
            self.mm_head = HybridSetAttentionHead(
                hidden_size=h_dim,
                num_layers=config.num_hidden_layers,
                width=config.head_width,
                sab_heads=config.sab_heads,
                sab_ffn=config.sab_ffn,
                scalar_mix_stride=config.scalar_mix_stride,
                use_scalar_mix=config.use_scalar_mix,
                per_type_scalar_mix=config.per_type_scalar_mix,
                init_scale=config.init_scale,
            ).float()
            self.init_mm_head_from_text_head()
        else:
            self.mm_head = None

        if box_head is not None:
            self.box_head: SpatialBoxHeadV3 | None = box_head.float()
        elif config.has_box_head:
            self.box_head = SpatialBoxHeadV3(
                vis_dim=config.vision_hidden_size,
                text_dim=h_dim,
                hidden_dim=config.box_head_dim,
            ).float()
        else:
            self.box_head = None

        self.modality_cal = ModalityCalibratorModule(config)

        # Populate sub-configs for self-contained save_pretrained() if caller supplied bare modules.
        if not self.config.text_config and hasattr(self.backbone, "config"):
            self.config.text_config = _to_plain_dict(self.backbone.config)
        if not self.config.vision_config and self.gemma4_vision is not None and hasattr(self.gemma4_vision, "config"):
            self.config.vision_config = _to_plain_dict(self.gemma4_vision.config)
        if not self.config.audio_config and self.gemma4_audio is not None and hasattr(self.gemma4_audio, "config"):
            self.config.audio_config = _to_plain_dict(self.gemma4_audio.config)

        self.lora_modules: list[ModalityLoRALinear] = []
        if attach_lora and config.modality_lora.rank > 0:
            self.lora_modules = attach_modality_lora(
                self.backbone,
                rank=config.modality_lora.rank,
                alpha=config.modality_lora.alpha,
                dropout=config.modality_lora.dropout,
                targets=config.modality_lora.targets,
                start_layer=config.modality_lora.start_layer,
                end_layer=config.modality_lora.end_layer,
            )

        if should_merge_modality_lora_from_env():
            self.merge_modality_lora(replace_with_linear=False)

    @property
    def device(self) -> torch.device:
        return next(self.backbone.parameters()).device

    def embed_tokens(self, input_ids: torch.Tensor) -> torch.Tensor:
        emb = getattr(self.backbone, "embed_tokens", None)
        if emb is None and hasattr(self.backbone, "get_input_embeddings"):
            emb = self.backbone.get_input_embeddings()
        if emb is None:
            raise AttributeError("Backbone must expose `embed_tokens` or `get_input_embeddings()`.")
        return emb(input_ids)

    def merge_modality_lora(self, *, replace_with_linear: bool = False) -> int:
        count = merge_modality_lora(self.backbone, replace_with_linear=replace_with_linear)
        if replace_with_linear:
            self.lora_modules = []
        return count

    def unmerge_modality_lora(self) -> int:
        return unmerge_modality_lora(self.backbone)

    def modality_lora_state_dict(self) -> dict[str, torch.Tensor]:
        return extract_modality_lora_state_dict(self)

    def init_mm_head_from_text_head(self) -> None:
        """Warm-initialize multimodal-only ``mm_head`` from frozen pure-text ``self.head``."""
        if self.mm_head is not None:
            self.mm_head.load_state_dict(copy.deepcopy(self.head.state_dict()), strict=True)

    def _wanted_layer_indices(self, num_layers: int) -> set[int]:
        wanted: set[int] = set()
        if self.head.scalar_mix is not None:
            wanted.update(int(i) for i in self.head.scalar_mix.selected_indices if 0 <= int(i) < num_layers)
        if self.mm_head is not None and self.mm_head.scalar_mix is not None:
            wanted.update(int(i) for i in self.mm_head.scalar_mix.selected_indices if 0 <= int(i) < num_layers)
        if num_layers > 0:
            wanted.add(num_layers - 1)
        return wanted

    # ------------------------------------------------------------------
    # EG2 Vision & Audio Encoding
    # ------------------------------------------------------------------

    def encode_vision(
        self,
        pixel_values: torch.Tensor,
        image_position_ids: torch.Tensor,
        *,
        capture_pre_pool: bool = False,
        keys: Sequence[str] | None = None,
    ) -> tuple[list[MediaSpan], dict[str, torch.Tensor]]:
        """Encode images with ``gemma4_vision`` + ``vision_proj`` into boundary-wrapped ``MediaSpan``s."""
        if self.gemma4_vision is None or self.vision_proj is None:
            raise RuntimeError("Vision tower / vision_proj is not initialized on this graft.")
        if self.img_start_embed is None or self.img_end_embed is None:
            raise RuntimeError("Missing img_start_embed / img_end_embed.")

        grids = extract_image_grid_shapes(
            image_position_ids,
            pooling_kernel_size=self.config.vision_pooling_kernel_size,
        )
        n_imgs = len(grids)
        resolved_keys = list(keys) if keys is not None else [f"img_{i}" for i in range(n_imgs)]
        if len(resolved_keys) != n_imgs:
            raise ValueError(f"Expected {n_imgs} image keys, got {len(resolved_keys)}")

        captured_pre: list[torch.Tensor] = []
        handle = None
        if capture_pre_pool:
            target_mod = getattr(self.gemma4_vision, "encoder", self.gemma4_vision)

            def _pre_hook(_mod: nn.Module, _inp: Any, out: Any) -> None:
                hs = out[0] if isinstance(out, tuple) else getattr(out, "last_hidden_state", out)
                captured_pre.append(hs)

            handle = target_mod.register_forward_hook(_pre_hook)

        try:
            vis_out = self.gemma4_vision(
                pixel_values=pixel_values,
                pixel_position_ids=image_position_ids,
            )
        finally:
            if handle is not None:
                handle.remove()

        pooled_hs = vis_out[0] if isinstance(vis_out, tuple) else getattr(vis_out, "last_hidden_state", vis_out)
        k_pool = max(1, int(self.config.vision_pooling_kernel_size))
        non_pad = (image_position_ids != -1).all(dim=-1)

        if pooled_hs.ndim == 3:
            per_img_raw = [pooled_hs[i, : grids[i][2] * grids[i][3]] for i in range(n_imgs)]
        elif pooled_hs.ndim == 2:
            expected_hg_wg = [hg * wg for _, _, hg, wg, _ in grids]
            if sum(expected_hg_wg) == int(pooled_hs.shape[0]):
                split_sizes = expected_hg_wg
            else:
                split_sizes = (non_pad.sum(dim=-1) // (k_pool * k_pool)).tolist()
            per_img_raw = list(torch.split(pooled_hs, [int(s) for s in split_sizes], dim=0))
        else:
            raise ValueError(f"Unsupported gemma4_vision output ndim={pooled_hs.ndim}")

        spans: list[MediaSpan] = []
        skips: dict[str, torch.Tensor] = {}
        pre_tensor = captured_pre[0] if captured_pre else None
        for idx, (raw_toks, (hp, wp, hg, wg, valid_mask)) in enumerate(zip(per_img_raw, grids)):
            proj_toks = self.vision_proj(raw_toks)
            # Align hg/wg if adaptive pooler output length differs slightly from floor(hp/k)*floor(wp/k)
            if int(proj_toks.shape[0]) != hg * wg:
                g_dim = int(proj_toks.shape[0])
                hg_eff = max(1, min(hg, g_dim))
                wg_eff = max(1, g_dim // hg_eff)
                if hg_eff * wg_eff == g_dim:
                    hg, wg = hg_eff, wg_eff
            key = resolved_keys[idx]
            spans.append(
                wrap_media_span(
                    key=key,
                    modality="image",
                    content_embeds=proj_toks,
                    start_embed=self.img_start_embed,
                    end_embed=self.img_end_embed,
                    hp=hp,
                    wp=wp,
                    hg=hg,
                    wg=wg,
                )
            )
            if pre_tensor is not None:
                skips[key] = pre_tensor[idx][valid_mask]
        return spans, skips

    def encode_audio(
        self,
        input_features: torch.Tensor,
        input_features_mask: torch.Tensor | None = None,
        *,
        keys: Sequence[str] | None = None,
    ) -> list[MediaSpan]:
        """Encode audio with ``gemma4_audio`` + ``audio_proj`` into boundary-wrapped ``MediaSpan``s."""
        if self.gemma4_audio is None or self.audio_proj is None:
            raise RuntimeError("Audio tower / audio_proj is not initialized on this graft.")
        if self.aud_start_embed is None or self.aud_end_embed is None:
            raise RuntimeError("Missing aud_start_embed / aud_end_embed.")

        aud_out = self.gemma4_audio(input_features, input_features_mask)
        if isinstance(aud_out, tuple):
            aud_hs = aud_out[0]
            aud_mask = aud_out[1] if len(aud_out) > 1 else None
        else:
            aud_hs = getattr(aud_out, "last_hidden_state", aud_out)
            aud_mask = getattr(aud_out, "attention_mask", None)

        bsz = int(aud_hs.shape[0])
        resolved_keys = list(keys) if keys is not None else [f"aud_{i}" for i in range(bsz)]
        if len(resolved_keys) != bsz:
            raise ValueError(f"Expected {bsz} audio keys, got {len(resolved_keys)}")

        spans: list[MediaSpan] = []
        for idx in range(bsz):
            seq = aud_hs[idx]
            if aud_mask is not None:
                vm = aud_mask[idx].bool().to(device=seq.device)
                if bool(vm.any().item()):
                    seq = seq[vm]
            proj = self.audio_proj(seq)
            spans.append(
                wrap_media_span(
                    key=resolved_keys[idx],
                    modality="audio",
                    content_embeds=proj,
                    start_embed=self.aud_start_embed,
                    end_embed=self.aud_end_embed,
                )
            )
        return spans

    # ------------------------------------------------------------------
    # Text Backbone Execution (Pure-Text Bit-Invariant + Packed Block-Diag)
    # ------------------------------------------------------------------

    def forward_text_backbone(
        self,
        *,
        input_ids: torch.Tensor | None = None,
        inputs_embeds: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.Tensor | None = None,
        global_bool_mask: torch.Tensor | None = None,
        local_bool_mask: torch.Tensor | None = None,
        has_media: bool | torch.Tensor = False,
    ) -> dict[str, Any]:
        """Run ``Herb-150M`` trunk strictly under ``modality_lora_context(active=has_media)``.

        When ``has_media=False``, executes unmodified base linear weights (zero LoRA addition)
        for exact ``0.000000`` bit-invariance vs unwrapped ``Herb-150M``.
        """
        if (input_ids is None) == (inputs_embeds is None):
            raise ValueError("Specify exactly one of `input_ids` or `inputs_embeds`.")

        layers = getattr(self.backbone, "layers", None)
        if layers is None:
            raise AttributeError("Backbone must expose `.layers`")
        n_layers = len(layers)
        wanted = self._wanted_layer_indices(n_layers)

        with modality_lora_context(active=has_media):
            if _is_native_ultrabert(self.backbone):
                hidden_states = self.embed_tokens(input_ids) if inputs_embeds is None else inputs_embeds
                bsz, seq_len, _ = hidden_states.shape
                dev = hidden_states.device
                if position_ids is None:
                    pos_ids = torch.arange(seq_len, dtype=torch.long, device=dev).unsqueeze(0).expand(bsz, -1)
                else:
                    pos_ids = position_ids.to(device=dev, dtype=torch.long)
                    if pos_ids.ndim == 1:
                        pos_ids = pos_ids.unsqueeze(0).expand(bsz, -1)

                windows, rope_keys, is_moddict = _window_schedule_for_ultrabert(self.backbone, n_layers)
                mask_by_win = _prepare_4d_masks(
                    seq_len=seq_len,
                    batch_size=bsz,
                    dtype=hidden_states.dtype,
                    device=dev,
                    attention_mask=attention_mask,
                    position_ids=pos_ids,
                    global_bool_mask=global_bool_mask,
                    local_bool_mask=local_bool_mask,
                    windows=windows,
                )

                pos_embs: dict[Any, Any] = {}
                if is_moddict:
                    for base in set(rope_keys):
                        key = str(base).replace(".", "_")
                        if key not in self.backbone.rotary_emb:
                            key = str(float(base)).replace(".", "_")
                        pos_embs[base] = self.backbone.rotary_emb[key](hidden_states, pos_ids)
                else:
                    for lt in set(rope_keys):
                        pos_embs[lt] = self.backbone.rotary_emb(hidden_states, pos_ids, lt)

                captured: dict[int, torch.Tensor] = {}
                for idx in range(n_layers):
                    win = windows[idx] if idx < len(windows) else None
                    layer_mask = mask_by_win.get(win, mask_by_win[None])
                    layer_kwargs: dict[str, Any] = {
                        "attention_mask": layer_mask,
                        "position_ids": pos_ids,
                    }
                    if idx < len(rope_keys) and rope_keys[idx] in pos_embs:
                        layer_kwargs["position_embeddings"] = pos_embs[rope_keys[idx]]
                    if is_moddict and win is not None:
                        layer_kwargs["sliding_window"] = win
                    hidden_states = layers[idx](hidden_states, **layer_kwargs)
                    if idx in wanted and idx < n_layers - 1:
                        captured[idx] = hidden_states

                hidden_states = self.backbone.norm(hidden_states)
                if (n_layers - 1) in wanted:
                    captured[n_layers - 1] = hidden_states
                return {"captured_layers": captured, "last_hidden_state": hidden_states}

            # Generic / lightweight backbone fallback via forward hooks
            captured = {}
            handles = []

            def _make_hook(layer_i: int):
                def _hook(_mod: nn.Module, _inp: Any, out: Any) -> None:
                    captured[layer_i] = out[0] if isinstance(out, tuple) else out

                return _hook

            try:
                for idx in sorted(wanted):
                    handles.append(layers[idx].register_forward_hook(_make_hook(idx)))
                bb_kwargs: dict[str, Any] = {}
                if input_ids is not None:
                    bb_kwargs["input_ids"] = input_ids
                else:
                    bb_kwargs["inputs_embeds"] = inputs_embeds
                if global_bool_mask is not None:
                    bb_kwargs["attention_mask"] = global_bool_mask
                elif attention_mask is not None:
                    bb_kwargs["attention_mask"] = attention_mask
                if position_ids is not None:
                    bb_kwargs["position_ids"] = position_ids
                out = self.backbone(**bb_kwargs)
            finally:
                for h in handles:
                    h.remove()

            last_hs = out[0] if isinstance(out, tuple) else getattr(out, "last_hidden_state", out)
            if (n_layers - 1) in wanted:
                captured[n_layers - 1] = last_hs
            return {"captured_layers": captured, "last_hidden_state": last_hs}

    def _score_captured_layers(
        self,
        captured: Mapping[int, torch.Tensor],
        last_hidden_state: torch.Tensor,
        question_spans: Sequence[tuple[int, int]],
        option_spans: Sequence[Sequence[tuple[int, int]]],
        q_types: torch.Tensor,
        *,
        row_indices: Sequence[int] | None = None,
        has_vision: bool = False,
        has_audio: bool = False,
        apply_calibration: bool = False,
    ) -> dict[str, torch.Tensor]:
        dev = last_hidden_state.device
        qt = q_types.to(device=dev, dtype=torch.long).view(-1)
        bsz = len(question_spans)
        r_indices = list(range(bsz)) if row_indices is None else [int(i) for i in row_indices]
        use_mm = bool((has_vision or has_audio) and self.mm_head is not None)
        active_head = self.mm_head if use_mm else self.head
        assert active_head is not None

        if active_head.scalar_mix is not None:
            if not getattr(active_head.scalar_mix, "per_type", False):
                mixed = active_head.scalar_mix(captured).float()
                seq_for_q = [mixed[ri] for ri in r_indices]
            else:
                seq_for_q = []
                for qi, ri in enumerate(r_indices):
                    row_cap = {idx: t[ri : ri + 1] for idx, t in captured.items()}
                    seq_for_q.append(active_head.scalar_mix(row_cap, q_types=qt[qi : qi + 1]).float()[0])
        else:
            lf = last_hidden_state.float()
            seq_for_q = [lf[ri] for ri in r_indices]

        h_dim = int(last_hidden_state.shape[-1])
        max_k = max((len(os_) for os_ in option_spans), default=1)
        q_vecs = last_hidden_state.new_zeros((bsz, h_dim), dtype=torch.float32)
        o_vecs = last_hidden_state.new_zeros((bsz, max_k, h_dim), dtype=torch.float32)
        opt_mask = torch.zeros((bsz, max_k), dtype=torch.bool, device=dev)
        q_num_opts = torch.zeros((bsz,), dtype=torch.long, device=dev)

        for qi in range(bsz):
            seq_h = seq_for_q[qi]
            q_vecs[qi] = active_head.span_pool.pool_spans(seq_h, [question_spans[qi]], role="question")[0]
            o_s = list(option_spans[qi])
            k_i = len(o_s)
            q_num_opts[qi] = k_i
            if k_i > 0:
                o_vecs[qi, :k_i] = active_head.span_pool.pool_spans(seq_h, o_s, role="option")
                opt_mask[qi, :k_i] = True

        raw_logits = active_head.score_pooled(q_vecs, o_vecs, opt_mask, qt, q_num_opts)
        cal_logits = self.modality_cal.calibrate_logits(
            raw_logits, qt, q_num_opts, has_vision=has_vision, has_audio=has_audio
        ).masked_fill(~opt_mask, -1e9)
        probs = F.softmax(cal_logits, dim=-1) * opt_mask.float()
        return {
            "logits": cal_logits if apply_calibration else raw_logits,
            "raw_logits": raw_logits,
            "calibrated_logits": cal_logits,
            "probs": probs,
            "opt_mask": opt_mask,
            "q_types": qt,
            "q_num_opts": q_num_opts,
        }

    # ------------------------------------------------------------------
    # Unified Decision, Box Localization, and Shared-State Packing Passes
    # ------------------------------------------------------------------

    def forward_decisions(
        self,
        *,
        input_ids: torch.Tensor | None = None,
        inputs_embeds: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.Tensor | None = None,
        global_bool_mask: torch.Tensor | None = None,
        local_bool_mask: torch.Tensor | None = None,
        question_spans: Sequence[tuple[int, int]],
        option_spans: Sequence[Sequence[tuple[int, int]]],
        q_types: torch.Tensor,
        pixel_values: torch.Tensor | None = None,
        image_position_ids: torch.Tensor | None = None,
        input_features: torch.Tensor | None = None,
        input_features_mask: torch.Tensor | None = None,
        placeholder_spans: Sequence[PlaceholderSpan | tuple[str, int, int]] = (),
        media_spans: Mapping[str, MediaSpan] | Sequence[MediaSpan] | None = None,
        media_keys: Sequence[str] | None = None,
        prefix_insert_pos: int = 0,
        apply_calibration: bool = False,
    ) -> dict[str, Any]:
        """Score decisions across pure-text (``0.000000`` invariant), vision, audio, or omni inputs."""
        has_images = pixel_values is not None
        has_audio_in = input_features is not None
        has_pre_spans = bool(media_spans)
        has_media = has_images or has_audio_in or has_pre_spans

        # Pure-Text Invariant Fast Path: ZERO calls to modal towers/projectors, ModalityLoRA OFF.
        if not has_media:
            bb = self.forward_text_backbone(
                input_ids=input_ids,
                inputs_embeds=inputs_embeds,
                attention_mask=attention_mask,
                position_ids=position_ids,
                global_bool_mask=global_bool_mask,
                local_bool_mask=local_bool_mask,
                has_media=False,
            )
            res = self._score_captured_layers(
                bb["captured_layers"],
                bb["last_hidden_state"],
                question_spans,
                option_spans,
                q_types,
                has_vision=False,
                has_audio=False,
                apply_calibration=apply_calibration,
            )
            res["has_media"] = False
            res["spliced"] = None
            return res

        # Multimodal early-fusion path: encode modal inputs -> splice inline -> UltraBERT (LoRA ON).
        base_embeds = inputs_embeds if inputs_embeds is not None else self.embed_tokens(input_ids)
        if base_embeds.ndim == 2:
            base_embeds = base_embeds.unsqueeze(0)
        if int(base_embeds.shape[0]) != 1:
            raise ValueError(
                "Inline splicing with unaligned modal payloads expects batch_size=1 per sequence; "
                "use packed shared-state or pre-spliced `inputs_embeds` for B>1."
            )

        collected_spans: list[MediaSpan] = []
        used_vision = has_images
        used_audio = has_audio_in
        if media_spans:
            if isinstance(media_spans, Mapping):
                collected_spans.extend(media_spans.values())
            else:
                collected_spans.extend(media_spans)
            used_vision = used_vision or any(sp.modality == "image" for sp in collected_spans)
            used_audio = used_audio or any(sp.modality == "audio" for sp in collected_spans)
        if pixel_values is not None:
            if image_position_ids is None:
                raise ValueError("`image_position_ids` is required when `pixel_values` is provided.")
            img_keys = None
            if media_keys is not None:
                n_i = int(image_position_ids.shape[0])
                img_keys = list(media_keys[:n_i])
            v_spans, _ = self.encode_vision(pixel_values, image_position_ids, capture_pre_pool=False, keys=img_keys)
            collected_spans.extend(v_spans)
        if input_features is not None:
            aud_keys = None
            if media_keys is not None and pixel_values is not None:
                aud_keys = list(media_keys[int(image_position_ids.shape[0]) :])  # type: ignore[union-attr]
            elif media_keys is not None:
                aud_keys = list(media_keys)
            a_spans = self.encode_audio(input_features, input_features_mask, keys=aud_keys)
            collected_spans.extend(a_spans)

        spliced = splice_inline_media_embeds(
            base_embeds,
            placeholder_spans=placeholder_spans,
            media_spans=collected_spans,
            prefix_insert_pos=prefix_insert_pos,
        )
        in_embeds = spliced.inputs_embeds
        if in_embeds.ndim == 2:
            in_embeds = in_embeds.unsqueeze(0)
        if not torch.is_autocast_enabled() and in_embeds.dtype != base_embeds.dtype:
            in_embeds = in_embeds.to(dtype=base_embeds.dtype)

        remapped_q = [spliced.remap_span(qs, qe) for qs, qe in question_spans]
        remapped_o = [[spliced.remap_span(os_, oe_) for os_, oe_ in o_list] for o_list in option_spans]

        new_len = int(in_embeds.shape[1])
        post_mask = torch.ones((1, new_len), dtype=torch.long, device=in_embeds.device)
        bb = self.forward_text_backbone(
            inputs_embeds=in_embeds,
            attention_mask=post_mask,
            position_ids=position_ids,
            global_bool_mask=global_bool_mask,
            local_bool_mask=local_bool_mask,
            has_media=True,
        )
        res = self._score_captured_layers(
            bb["captured_layers"],
            bb["last_hidden_state"],
            remapped_q,
            remapped_o,
            q_types,
            has_vision=used_vision,
            has_audio=used_audio,
            apply_calibration=apply_calibration,
        )
        res["has_media"] = True
        res["spliced"] = spliced
        return res

    def forward_box(
        self,
        *,
        input_ids: torch.Tensor | None = None,
        inputs_embeds: torch.Tensor | None = None,
        pixel_values: torch.Tensor,
        image_position_ids: torch.Tensor,
        placeholder_spans: Sequence[PlaceholderSpan | tuple[str, int, int]] = (),
        media_keys: Sequence[str] | None = None,
        target_box_key: str = "img_0",
        question_span: tuple[int, int] | None = None,
        prefix_insert_pos: int = 0,
    ) -> dict[str, Any]:
        """Bridge-free spatial localization via ``SpatialBoxHeadV3`` + pre-pool ``gemma4_vision`` skip."""
        if self.box_head is None:
            raise RuntimeError("SpatialBoxHeadV3 is disabled (has_box_head=False).")
        base_embeds = inputs_embeds if inputs_embeds is not None else self.embed_tokens(input_ids)
        if base_embeds.ndim == 2:
            base_embeds = base_embeds.unsqueeze(0)

        v_spans, raw_skips = self.encode_vision(
            pixel_values,
            image_position_ids,
            capture_pre_pool=True,
            keys=media_keys,
        )
        spliced = splice_inline_media_embeds(
            base_embeds,
            placeholder_spans=placeholder_spans,
            media_spans=v_spans,
            prefix_insert_pos=prefix_insert_pos,
        )
        in_embeds = spliced.inputs_embeds
        if in_embeds.ndim == 2:
            in_embeds = in_embeds.unsqueeze(0)
        if not torch.is_autocast_enabled() and in_embeds.dtype != base_embeds.dtype:
            in_embeds = in_embeds.to(dtype=base_embeds.dtype)

        bb = self.forward_text_backbone(
            inputs_embeds=in_embeds,
            attention_mask=torch.ones((1, int(in_embeds.shape[1])), dtype=torch.long, device=in_embeds.device),
            has_media=True,
        )
        last_hs = bb["last_hidden_state"]
        coord = spliced.coord_for(target_box_key)
        ref_patches: list[torch.Tensor] = []
        ref_grids: list[tuple[int, int]] = []
        seen: set[str] = set()
        for mc in spliced.media_coords:
            if mc.modality == "image" and mc.key != target_box_key and mc.key not in seen and mc.key in raw_skips:
                seen.add(mc.key)
                ref_patches.append(raw_skips[mc.key])
                ref_grids.append((mc.hp, mc.wp))

        q_summary = None
        if question_span is not None:
            rs, re_ = spliced.remap_span(question_span[0], question_span[1])
            if re_ > rs:
                q_summary = last_hs[0, rs:re_].float()

        box_out = self.box_head.forward_from_sequence(
            last_hidden_state=last_hs,
            target_coord=coord,
            vis_patches=raw_skips[target_box_key],
            query_summary=q_summary,
            ref_vis_patches=ref_patches if ref_patches else None,
            ref_grids=ref_grids if ref_grids else None,
        )
        box_out["spliced"] = spliced
        return box_out

    def forward_shared_state_decisions(
        self,
        *,
        prefix_input_ids: torch.Tensor | None = None,
        prefix_embeds: torch.Tensor | None = None,
        q_input_ids_list: Sequence[torch.Tensor] = (),
        q_embeds_list: Sequence[torch.Tensor] = (),
        question_spans: Sequence[tuple[int, int]],
        option_spans: Sequence[Sequence[tuple[int, int]]],
        q_types: torch.Tensor,
        pixel_values: torch.Tensor | None = None,
        image_position_ids: torch.Tensor | None = None,
        input_features: torch.Tensor | None = None,
        input_features_mask: torch.Tensor | None = None,
        prefix_placeholder_spans: Sequence[PlaceholderSpan | tuple[str, int, int]] = (),
        media_keys: Sequence[str] | None = None,
        prefix_insert_pos: int = 0,
        apply_calibration: bool = False,
    ) -> dict[str, Any]:
        """Single-pass shared-state block-diagonal forward guaranteeing add & reorder invariance."""
        q_seqs: list[torch.Tensor] = []
        if q_embeds_list:
            for qe in q_embeds_list:
                t = qe.unsqueeze(0) if qe.ndim == 2 else qe
                q_seqs.append(t)
        elif q_input_ids_list:
            for qids in q_input_ids_list:
                t = self.embed_tokens(qids.unsqueeze(0) if qids.ndim == 1 else qids)
                q_seqs.append(t)
        else:
            raise ValueError("Provide either `q_input_ids_list` or `q_embeds_list`.")

        q_count = len(q_seqs)
        if len(question_spans) != q_count or len(option_spans) != q_count:
            raise ValueError("question_spans and option_spans must match question count.")

        if prefix_embeds is not None:
            p_base = prefix_embeds.unsqueeze(0) if prefix_embeds.ndim == 2 else prefix_embeds
        elif prefix_input_ids is not None:
            p_base = self.embed_tokens(prefix_input_ids.unsqueeze(0) if prefix_input_ids.ndim == 1 else prefix_input_ids)
        else:
            h_dim = int(q_seqs[0].shape[-1])
            p_base = q_seqs[0].new_empty((1, 0, h_dim))

        has_images = pixel_values is not None
        has_audio_in = input_features is not None
        has_media = has_images or has_audio_in
        if has_media:
            collected: list[MediaSpan] = []
            if pixel_values is not None:
                if image_position_ids is None:
                    raise ValueError("`image_position_ids` required when `pixel_values` is provided.")
                n_i = int(image_position_ids.shape[0])
                ik = list(media_keys[:n_i]) if media_keys is not None else None
                vs, _ = self.encode_vision(pixel_values, image_position_ids, capture_pre_pool=False, keys=ik)
                collected.extend(vs)
            if input_features is not None:
                ak = (
                    list(media_keys[int(image_position_ids.shape[0]) :])  # type: ignore[union-attr]
                    if (media_keys is not None and pixel_values is not None)
                    else (list(media_keys) if media_keys is not None else None)
                )
                collected.extend(self.encode_audio(input_features, input_features_mask, keys=ak))
            spliced_prefix = splice_inline_media_embeds(
                p_base,
                placeholder_spans=prefix_placeholder_spans,
                media_spans=collected,
                prefix_insert_pos=prefix_insert_pos,
            )
            p_embeds = spliced_prefix.inputs_embeds
            if p_embeds.ndim == 2:
                p_embeds = p_embeds.unsqueeze(0)
        else:
            p_embeds = p_base

        p_len = int(p_embeds.shape[1])
        q_lens = [int(q.shape[1]) for q in q_seqs]
        packed_embeds = torch.cat([p_embeds, *q_seqs], dim=1)
        if not torch.is_autocast_enabled() and packed_embeds.dtype != p_base.dtype:
            packed_embeds = packed_embeds.to(dtype=p_base.dtype)
        dev = packed_embeds.device

        global_mask = build_shared_state_block_diag_mask(p_len, q_lens, dtype=torch.bool, device=dev).unsqueeze(0)
        pos_ids = build_shared_state_position_ids(p_len, q_lens, device=dev).unsqueeze(0)

        bb = self.forward_text_backbone(
            inputs_embeds=packed_embeds,
            global_bool_mask=global_mask,
            position_ids=pos_ids,
            has_media=has_media,
        )

        abs_q_spans: list[tuple[int, int]] = []
        abs_o_spans: list[list[tuple[int, int]]] = []
        cursor = p_len
        for qi, ql in enumerate(q_lens):
            qs, qe = question_spans[qi]
            abs_q_spans.append((cursor + int(qs), cursor + int(qe)))
            abs_o_spans.append([(cursor + int(os_), cursor + int(oe_)) for os_, oe_ in option_spans[qi]])
            cursor += ql

        res = self._score_captured_layers(
            bb["captured_layers"],
            bb["last_hidden_state"],
            abs_q_spans,
            abs_o_spans,
            q_types,
            row_indices=[0] * q_count,
            has_vision=has_images,
            has_audio=has_audio_in,
            apply_calibration=apply_calibration,
        )
        res["has_media"] = has_media
        res["prefix_len"] = p_len
        return res

    def forward_cobatched_decisions(
        self,
        items: Sequence[Mapping[str, Any]],
        *,
        apply_calibration: bool = False,
    ) -> dict[str, Any]:
        """Execute a mixed co-batch of pure-text and multimodal requests in exact batch order.

        Guarantees:
          - Pure-text items (``pixel_values is None and input_features is None and not media_spans``)
            are dispatched strictly on the pure-text fast path (``0`` calls to modal encoders or
            projectors, ``modality_lora_context(active=False)``, text-only ``cal_a/cal_b``),
            yielding exact ``0.000000`` max abs diff vs unwrapped ``Herb-150M``.
          - Multimodal items are routed individually/together with ``modality_lora_context(active=True)``
            and regime-specific ``vision_cal`` / ``audio_cal`` / ``omni_cal`` calibration.
        """
        if not items:
            raise ValueError("forward_cobatched_decisions requires at least one item.")

        def _item_has_media(it: Mapping[str, Any]) -> bool:
            return bool(
                it.get("pixel_values") is not None
                or it.get("input_features") is not None
                or it.get("media_spans")
            )

        has_media_list = [_item_has_media(it) for it in items]
        pure_indices = [i for i, hm in enumerate(has_media_list) if not hm]
        mm_indices = [i for i, hm in enumerate(has_media_list) if hm]

        per_item_out: dict[int, dict[str, Any]] = {}
        dev = self.device

        # Batch pure-text items together ONLY with other pure-text items (0 modal calls, LoRA OFF).
        if pure_indices:
            pure_items = [items[i] for i in pure_indices]
            pad_id = int(getattr(getattr(self.backbone, "config", None), "pad_token_id", 0) or 0)
            use_ids = all(it.get("input_ids") is not None for it in pure_items)
            if use_ids:
                lens = [int(it["input_ids"].shape[-1]) for it in pure_items]
                max_l = max(lens)
                b_pure = len(pure_items)
                ids_b = torch.full((b_pure, max_l), pad_id, dtype=torch.long, device=dev)
                mask_b = torch.zeros((b_pure, max_l), dtype=torch.long, device=dev)
                for bi, it in enumerate(pure_items):
                    t_id = it["input_ids"]
                    if t_id.ndim == 2:
                        t_id = t_id[0]
                    l_i = int(t_id.shape[0])
                    ids_b[bi, :l_i] = t_id.to(device=dev)
                    am = it.get("attention_mask")
                    if am is not None:
                        am_1d = am[0] if am.ndim == 2 else am
                        mask_b[bi, :l_i] = am_1d.to(device=dev)
                    else:
                        mask_b[bi, :l_i] = 1
                pure_res = self.forward_decisions(
                    input_ids=ids_b,
                    attention_mask=mask_b,
                    question_spans=[it["question_span"] for it in pure_items],
                    option_spans=[it["option_spans"] for it in pure_items],
                    q_types=torch.tensor([int(it["q_type"]) for it in pure_items], dtype=torch.long, device=dev),
                    apply_calibration=apply_calibration,
                )
                for bi, orig_idx in enumerate(pure_indices):
                    per_item_out[orig_idx] = {
                        "logits": pure_res["logits"][bi : bi + 1],
                        "raw_logits": pure_res["raw_logits"][bi : bi + 1],
                        "calibrated_logits": pure_res["calibrated_logits"][bi : bi + 1],
                        "probs": pure_res["probs"][bi : bi + 1],
                        "opt_mask": pure_res["opt_mask"][bi : bi + 1],
                        "q_types": pure_res["q_types"][bi : bi + 1],
                        "q_num_opts": pure_res["q_num_opts"][bi : bi + 1],
                    }
            else:
                for orig_idx in pure_indices:
                    it = items[orig_idx]
                    r = self.forward_decisions(
                        input_ids=it.get("input_ids"),
                        inputs_embeds=it.get("inputs_embeds"),
                        attention_mask=it.get("attention_mask"),
                        question_spans=[it["question_span"]],
                        option_spans=[it["option_spans"]],
                        q_types=torch.tensor([int(it["q_type"])], dtype=torch.long, device=dev),
                        apply_calibration=apply_calibration,
                    )
                    per_item_out[orig_idx] = r

        for orig_idx in mm_indices:
            it = items[orig_idx]
            per_item_out[orig_idx] = self.forward_decisions(
                input_ids=it.get("input_ids"),
                inputs_embeds=it.get("inputs_embeds"),
                attention_mask=it.get("attention_mask"),
                question_spans=[it["question_span"]],
                option_spans=[it["option_spans"]],
                q_types=torch.tensor([int(it["q_type"])], dtype=torch.long, device=dev),
                pixel_values=it.get("pixel_values"),
                image_position_ids=it.get("image_position_ids"),
                input_features=it.get("input_features"),
                input_features_mask=it.get("input_features_mask"),
                placeholder_spans=it.get("placeholder_spans", ()),
                media_spans=it.get("media_spans"),
                media_keys=it.get("media_keys"),
                prefix_insert_pos=int(it.get("prefix_insert_pos", 0)),
                apply_calibration=apply_calibration,
            )

        bsz = len(items)
        max_k = max(int(per_item_out[i]["logits"].shape[1]) for i in range(bsz))
        out_logits = torch.full((bsz, max_k), -1e9, dtype=torch.float32, device=dev)
        out_raw = torch.full((bsz, max_k), -1e9, dtype=torch.float32, device=dev)
        out_cal = torch.full((bsz, max_k), -1e9, dtype=torch.float32, device=dev)
        out_probs = torch.zeros((bsz, max_k), dtype=torch.float32, device=dev)
        out_mask = torch.zeros((bsz, max_k), dtype=torch.bool, device=dev)
        out_qt = torch.zeros((bsz,), dtype=torch.long, device=dev)
        out_num = torch.zeros((bsz,), dtype=torch.long, device=dev)

        for i in range(bsz):
            r = per_item_out[i]
            k_i = int(r["logits"].shape[1])
            out_logits[i, :k_i] = r["logits"][0]
            out_raw[i, :k_i] = r["raw_logits"][0]
            out_cal[i, :k_i] = r["calibrated_logits"][0]
            out_probs[i, :k_i] = r["probs"][0]
            out_mask[i, :k_i] = r["opt_mask"][0]
            out_qt[i] = r["q_types"][0]
            out_num[i] = r["q_num_opts"][0]

        return {
            "logits": out_logits,
            "raw_logits": out_raw,
            "calibrated_logits": out_cal,
            "probs": out_probs,
            "opt_mask": out_mask,
            "q_types": out_qt,
            "q_num_opts": out_num,
            "has_media_mask": torch.tensor(has_media_list, dtype=torch.bool, device=dev),
        }

    def forward(self, mode: str = "decisions", **kwargs: Any) -> dict[str, Any]:
        m = str(mode or "decisions").strip().lower()
        if m == "decisions":
            return self.forward_decisions(**kwargs)
        if m == "cobatched":
            return self.forward_cobatched_decisions(**kwargs)
        if m == "box":
            return self.forward_box(**kwargs)
        if m == "shared_state":
            return self.forward_shared_state_decisions(**kwargs)
        raise ValueError(f"Unsupported Herb150mGe2Graft forward mode: {mode!r}")

    # ------------------------------------------------------------------
    # Two-Stage Freezing, Weight Grafting & Unified Single-Checkpoint Save/Load
    # ------------------------------------------------------------------

    def configure_training_stage(
        self,
        stage: Literal["stage1_projector", "stage2_modality_lora"],
        *,
        freeze_vision_encoder: bool = True,
        freeze_audio_encoder: bool = True,
    ) -> dict[str, int]:
        """Freeze ALL ``Herb-150M`` base trunk & head weights permanently; unfreeze stage targets."""
        st = str(stage).strip().lower()
        if st not in ("stage1_projector", "stage2_modality_lora"):
            raise ValueError(f"Unknown stage {stage!r}; expected 'stage1_projector' or 'stage2_modality_lora'")

        # Freeze every parameter first so Herb-150M base weights & decision head NEVER receive grads.
        for p in self.parameters():
            p.requires_grad_(False)

        for mod in (self.vision_proj, self.audio_proj, self.box_head, self.mm_head):
            if mod is not None:
                for p in mod.parameters():
                    p.requires_grad_(True)
        for emb in (self.img_start_embed, self.img_end_embed, self.aud_start_embed, self.aud_end_embed):
            if emb is not None:
                emb.requires_grad_(True)

        if st == "stage2_modality_lora":
            for name, param in self.backbone.named_parameters():
                if name.endswith(".lora_A") or name.endswith(".lora_B"):
                    param.requires_grad_(True)
            if not freeze_vision_encoder and self.gemma4_vision is not None:
                for p in self.gemma4_vision.parameters():
                    p.requires_grad_(True)
            if not freeze_audio_encoder and self.gemma4_audio is not None:
                for p in self.gemma4_audio.parameters():
                    p.requires_grad_(True)
        elif not freeze_vision_encoder or not freeze_audio_encoder:
            if not freeze_vision_encoder and self.gemma4_vision is not None:
                for p in self.gemma4_vision.parameters():
                    p.requires_grad_(True)
            if not freeze_audio_encoder and self.gemma4_audio is not None:
                for p in self.gemma4_audio.parameters():
                    p.requires_grad_(True)

        trainable = sum(int(p.numel()) for p in self.parameters() if p.requires_grad)
        frozen = sum(int(p.numel()) for p in self.parameters() if not p.requires_grad)
        return {"trainable_params": trainable, "frozen_params": frozen}

    def build_optimizer_param_groups(
        self,
        *,
        lr_proj: float = 1e-3,
        lr_box: float = 5e-4,
        lr_mm_head: float = 2e-4,
        lr_lora: float = 2e-4,
        lr_encoder: float = 1e-5,
        weight_decay: float = 0.01,
    ) -> list[dict[str, Any]]:
        """Build AdamW parameter groups complying strictly with ``audit_zero_wd_names == []``."""
        buckets: dict[str, tuple[float, float, list[nn.Parameter], list[str]]] = {}
        for name, param in self.named_parameters():
            if not param.requires_grad:
                continue
            if name.startswith("box_head."):
                lr_base, prefix = float(lr_box), "box"
            elif name.startswith("mm_head."):
                lr_base, prefix = float(lr_mm_head), "mm_head"
            elif name.endswith((".lora_A", ".lora_B")):
                lr_base, prefix = float(lr_lora), "lora"
            elif name.startswith(("gemma4_vision.", "gemma4_audio.")):
                lr_base, prefix = float(lr_encoder), "encoder"
            else:
                lr_base, prefix = float(lr_proj), "proj"

            no_wd = is_zero_wd_param(name, ndim=param.ndim) or name.endswith("_embed") or name.endswith("out_scale")
            wd_val = 0.0 if no_wd else float(weight_decay)
            key = f"{prefix}_{'nodecay' if no_wd else 'decay'}"
            if key not in buckets:
                buckets[key] = (lr_base, wd_val, [], [])
            buckets[key][2].append(param)
            buckets[key][3].append(name)

        groups = [
            {
                "name": k,
                "params": params,
                "param_names": pnames,
                "lr": lr_v,
                "base_lr": lr_v,
                "weight_decay": wd_v,
            }
            for k, (lr_v, wd_v, params, pnames) in buckets.items()
            if params
        ]
        violations = audit_zero_wd_names(groups)
        if violations:
            raise AssertionError(f"Zero-WD audit failed on graft param groups: {violations}")
        return groups

    def save_pretrained(
        self,
        out_dir: Path | str,
        *,
        tokenizer_dir: Path | str | None = None,
        extra_meta: Mapping[str, Any] | None = None,
    ) -> Path:
        """Save ONE unified single-checkpoint release (``config.json`` + flat ``model.safetensors``)."""
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        self.modality_cal.sync_to_config(self.config)

        cfg_dict = self.config.to_dict()
        if extra_meta:
            cfg_dict["meta"] = dict(extra_meta)
        (out / "config.json").write_text(json.dumps(cfg_dict, indent=2) + "\n", encoding="utf-8")

        seen_ptrs: set[int] = set()
        flat_sd: dict[str, torch.Tensor] = {}
        for k, v in self.state_dict().items():
            t = v.detach().cpu()
            ptr = t.data_ptr()
            if ptr in seen_ptrs:
                t = t.clone()
            else:
                seen_ptrs.add(t.data_ptr())
            flat_sd[k] = t.contiguous()
        save_file(flat_sd, str(out / "model.safetensors"))

        if tokenizer_dir is not None:
            t_dir = Path(tokenizer_dir)
            for fname in (
                "tokenizer.json",
                "tokenizer_config.json",
                "special_tokens_map.json",
                "configuration_ultrabert.py",
                "modeling_ultrabert.py",
                "preprocessor_config.json",
                "processor_config.json",
            ):
                src = t_dir / fname
                if src.is_file() and not (out / fname).exists():
                    shutil.copy2(src, out / fname)
        return out

    @classmethod
    def from_pretrained(
        cls,
        ckpt_dir: Path | str,
        *,
        device: torch.device | str = "cpu",
        dtype: torch.dtype | None = None,
        strict: bool = True,
        has_mm_head: bool | None = None,
        backbone_factory: Callable[[Herb150mGe2GraftConfig], nn.Module] | None = None,
        vision_factory: Callable[[Herb150mGe2GraftConfig], nn.Module] | None = None,
        audio_factory: Callable[[Herb150mGe2GraftConfig], nn.Module] | None = None,
    ) -> "Herb150mGe2Graft":
        """Reconstruct unified ``Herb150mGe2Graft`` offline from ONE checkpoint directory.

        When ``has_mm_head=True`` is passed while loading a v1 checkpoint lacking
        ``mm_head.*`` weights, instantiates ``mm_head`` and initializes it cleanly
        from the loaded pure-text ``head`` (while failing closed on any other strict
        missing/unexpected state-dict mismatch). When ``has_mm_head=False`` and the
        checkpoint already contains ``mm_head.*`` weights under ``strict=True``, raises
        ``ValueError`` instead of silently ignoring active weights.
        """
        ckpt = Path(ckpt_dir)
        cfg_path = ckpt / "config.json"
        if not cfg_path.is_file():
            raise FileNotFoundError(f"Missing config.json in {ckpt}")
        cfg = Herb150mGe2GraftConfig.from_dict(json.loads(cfg_path.read_text(encoding="utf-8")))

        if backbone_factory is not None:
            backbone = backbone_factory(cfg)
        else:
            backbone = _instantiate_ultrabert_from_config(
                cfg.text_config,
                ckpt_dir=ckpt,
                fallback_id=cfg.herb150m_name_or_path,
            )

        vis_enc: nn.Module | None = None
        if cfg.has_vision:
            if vision_factory is not None:
                vis_enc = vision_factory(cfg)
            else:
                from transformers.models.gemma4.configuration_gemma4 import Gemma4VisionConfig
                from transformers.models.gemma4.modeling_gemma4 import Gemma4VisionModel

                vc = {k: v for k, v in (cfg.vision_config or {}).items() if k != "model_type"}
                vis_enc = Gemma4VisionModel(Gemma4VisionConfig(**vc))

        aud_enc: nn.Module | None = None
        if cfg.has_audio:
            if audio_factory is not None:
                aud_enc = audio_factory(cfg)
            else:
                from transformers.models.gemma4.configuration_gemma4 import Gemma4AudioConfig
                from transformers.models.gemma4.modeling_gemma4 import Gemma4AudioModel

                ac = {k: v for k, v in (cfg.audio_config or {}).items() if k != "model_type"}
                aud_enc = Gemma4AudioModel(Gemma4AudioConfig(**ac))

        sd_path = ckpt / "model.safetensors"
        if not sd_path.is_file():
            raise FileNotFoundError(f"Missing unified model.safetensors in {ckpt}")
        sd = load_file(str(sd_path), device="cpu")
        has_mm_weights = any(k.startswith("mm_head.") for k in sd)

        upgrade_v1_to_mm_head = False
        if has_mm_head is False:
            if has_mm_weights and strict:
                raise ValueError(
                    f"Checkpoint {ckpt} contains mm_head.* weights; cannot load strictly with has_mm_head=False"
                )
            cfg.has_mm_head = False
        elif has_mm_head is True:
            cfg.has_mm_head = True
            upgrade_v1_to_mm_head = not has_mm_weights
        else:
            if not has_mm_weights:
                cfg.has_mm_head = False
            elif has_mm_weights and not cfg.has_mm_head:
                cfg.has_mm_head = True

        model = cls(
            cfg,
            backbone=backbone,
            gemma4_vision=vis_enc,
            gemma4_audio=aud_enc,
            attach_lora=True,
        )
        if upgrade_v1_to_mm_head:
            incompat = model.load_state_dict(sd, strict=False)
            if strict:
                non_mm_missing = [k for k in incompat.missing_keys if not k.startswith("mm_head.")]
                if non_mm_missing or incompat.unexpected_keys:
                    raise RuntimeError(
                        "v1->v2 mm_head upgrade failed strict state_dict verification: "
                        f"missing={non_mm_missing}, unexpected={incompat.unexpected_keys}"
                    )
            model.init_mm_head_from_text_head()
        else:
            model.load_state_dict(sd, strict=strict)
        model.modality_cal.sync_to_config(model.config)
        return cast_graft_precision(model, device=device, backbone_dtype=dtype)


def cast_graft_precision(
    model: "Herb150mGe2Graft",
    *,
    device: torch.device | str | None = None,
    backbone_dtype: torch.dtype | None = None,
) -> "Herb150mGe2Graft":
    """Move graft to ``device`` and cast ONLY trunk + modal encoders to ``backbone_dtype``.

    Pure-text ``head``, multimodal ``mm_head`` (``HybridSetAttentionHead`` + ``ScalarMix``),
    ``modality_cal``, ``box_head``, modal projectors, boundary embeddings, and
    ``ModalityLoRALinear`` adapters stay strictly in FP32 so pure-text ``has_media=False``
    guarantees ``0.000000`` parity.
    """
    if device is not None:
        model = model.to(device=device)
    if backbone_dtype is not None:
        for pname, param in model.backbone.named_parameters():
            if not pname.endswith((".lora_A", ".lora_B")):
                param.data = param.data.to(dtype=backbone_dtype)
        if model.gemma4_vision is not None:
            model.gemma4_vision.to(dtype=backbone_dtype)
        if model.gemma4_audio is not None:
            model.gemma4_audio.to(dtype=backbone_dtype)
    return model


def _instantiate_ultrabert_from_config(
    text_config: Mapping[str, Any],
    *,
    ckpt_dir: Path,
    fallback_id: str,
) -> nn.Module:
    """Construct ``UltrabertModel`` offline from ``ckpt_dir`` remote-code files or HF fallback."""
    import importlib.util
    import sys

    cfg_py = ckpt_dir / "configuration_ultrabert.py"
    mod_py = ckpt_dir / "modeling_ultrabert.py"
    if cfg_py.is_file() and mod_py.is_file():
        cfg_spec = importlib.util.spec_from_file_location("_graft_cfg_ultrabert", str(cfg_py))
        assert cfg_spec is not None and cfg_spec.loader is not None
        cfg_mod = importlib.util.module_from_spec(cfg_spec)
        sys.modules["_graft_cfg_ultrabert"] = cfg_mod
        cfg_spec.loader.exec_module(cfg_mod)

        # Resolve relative `.configuration_ultrabert` import inside modeling_ultrabert.py
        pkg_name = "_graft_ultrabert_pkg"
        pkg_mod = type(sys)(pkg_name)
        pkg_mod.__path__ = [str(ckpt_dir)]  # type: ignore[attr-defined]
        sys.modules[pkg_name] = pkg_mod
        sys.modules[f"{pkg_name}.configuration_ultrabert"] = cfg_mod

        m_spec = importlib.util.spec_from_file_location(f"{pkg_name}.modeling_ultrabert", str(mod_py))
        assert m_spec is not None and m_spec.loader is not None
        m_mod = importlib.util.module_from_spec(m_spec)
        m_mod.__package__ = pkg_name
        sys.modules[m_spec.name] = m_mod
        m_spec.loader.exec_module(m_mod)

        ucfg = cfg_mod.UltrabertConfig(**{k: v for k, v in text_config.items() if k != "model_type"})
        return m_mod.UltrabertModel(ucfg)

    from transformers import AutoConfig, AutoModel

    hf_tcfg = AutoConfig.from_pretrained(fallback_id, trust_remote_code=True)
    return AutoModel.from_config(hf_tcfg, trust_remote_code=True)


def _strip_prefix(sd: Mapping[str, torch.Tensor], prefixes: Sequence[str]) -> dict[str, torch.Tensor]:
    out: dict[str, torch.Tensor] = {}
    for k, v in sd.items():
        matched = False
        for p in prefixes:
            if k.startswith(p):
                out[k[len(p) :]] = v
                matched = True
                break
        if not matched and "." not in k:
            out[k] = v
    return out


def graft_weights_from_150m_and_eg2(
    model: Herb150mGe2Graft,
    *,
    herb150m_dir: Path | str,
    eg2_dir: Path | str,
    strict_backbone: bool = True,
    strict_modal: bool = True,
) -> dict[str, Any]:
    """Graft pretrained ``Herb-150M`` (trunk + head + text ``cal_a/b``) & ``EG2`` (vision/audio) weights."""
    h_dir = Path(herb150m_dir)
    e_dir = Path(eg2_dir)

    # 1. Herb-150M text backbone
    bb_sd_path = h_dir / "model.safetensors"
    if not bb_sd_path.is_file():
        raise FileNotFoundError(f"Missing Herb-150M weights: {bb_sd_path}")
    raw_bb = load_file(str(bb_sd_path), device="cpu")
    clean_bb: dict[str, torch.Tensor] = {}
    for k, v in raw_bb.items():
        nk = k[len("backbone.") :] if k.startswith("backbone.") else (k[len("ultrabase.") :] if k.startswith("ultrabase.") else k)
        clean_bb[nk] = v

    # When ModalityLoRALinear is attached, lora_A/lora_B remain untouched during base weight copy.
    incompatible_bb = model.backbone.load_state_dict(clean_bb, strict=False)
    missing_base = [k for k in incompatible_bb.missing_keys if not k.endswith((".lora_A", ".lora_B"))]
    if strict_backbone and (missing_base or incompatible_bb.unexpected_keys):
        raise RuntimeError(
            f"Herb-150M backbone graft mismatch: missing={missing_base}, unexpected={incompatible_bb.unexpected_keys}"
        )

    # 2. Herb-150M HybridSetAttentionHead & text decision_config calibrators
    head_sd_path = h_dir / "joint_head.safetensors"
    if head_sd_path.is_file():
        raw_head = load_file(str(head_sd_path), device="cpu")
        clean_head = {k[len("head.") :] if k.startswith("head.") else k: v for k, v in raw_head.items()}
        model.head.load_state_dict(clean_head, strict=True)
        model.init_mm_head_from_text_head()
    elif strict_backbone:
        raise FileNotFoundError(f"Missing Herb-150M joint_head.safetensors: {head_sd_path}")

    dec_cfg_path = h_dir / "decision_config.json"
    if dec_cfg_path.is_file():
        dc = json.loads(dec_cfg_path.read_text(encoding="utf-8"))
        model.config.decision_config = dc
        if "cal_a" in dc and "cal_b" in dc:
            model.config.cal_a = [float(x) for x in dc["cal_a"]]
            model.config.cal_b = [float(x) for x in dc["cal_b"]]

    # 3. EG2 gemma4_vision + gemma4_audio (supports both raw HF EG2 dir & arm_2g_modulewise bundle)
    e_bb_dir = e_dir / "backbone" if (e_dir / "backbone" / "model.safetensors").is_file() else e_dir
    e_sd_path = e_bb_dir / "model.safetensors"
    if not e_sd_path.is_file():
        raise FileNotFoundError(f"Missing EG2 safetensors: {e_sd_path}")
    eg2_sd = load_file(str(e_sd_path), device="cpu")

    if model.gemma4_vision is not None:
        vis_sub = {
            k.split("vision_tower.", 1)[1]: v
            for k, v in eg2_sd.items()
            if "vision_tower." in k
        }
        if not vis_sub:
            vis_sub = {k.split("gemma4_vision.", 1)[1]: v for k, v in eg2_sd.items() if "gemma4_vision." in k}
        inc_v = model.gemma4_vision.load_state_dict(vis_sub, strict=strict_modal)
        if strict_modal and (inc_v.missing_keys or inc_v.unexpected_keys):
            raise RuntimeError(f"gemma4_vision graft mismatch: {inc_v}")

    if model.gemma4_audio is not None:
        aud_sub = {
            k.split("audio_tower.", 1)[1]: v
            for k, v in eg2_sd.items()
            if "audio_tower." in k
        }
        if not aud_sub:
            aud_sub = {k.split("gemma4_audio.", 1)[1]: v for k, v in eg2_sd.items() if "gemma4_audio." in k}
        inc_a = model.gemma4_audio.load_state_dict(aud_sub, strict=strict_modal)
        if strict_modal and (inc_a.missing_keys or inc_a.unexpected_keys):
            raise RuntimeError(f"gemma4_audio graft mismatch: {inc_a}")

    model.modality_cal.sync_from_config(model.config)
    return {
        "backbone_tensors_loaded": len(clean_bb),
        "vision_tensors_loaded": len(vis_sub) if model.gemma4_vision is not None else 0,
        "audio_tensors_loaded": len(aud_sub) if model.gemma4_audio is not None else 0,
    }


Herb150mGe2GraftForDecisions = Herb150mGe2Graft

__all__ = [
    "HERB_150M_GE2_GRAFT_MODEL_TYPE",
    "DEFAULT_HERB_150M_ID",
    "DEFAULT_EG2_MODEL_ID",
    "Herb150mGe2GraftConfig",
    "ModalityRMSMLPProjector",
    "ModalityCalibratorModule",
    "Herb150mGe2Graft",
    "Herb150mGe2GraftForDecisions",
    "cast_graft_precision",
    "graft_weights_from_150m_and_eg2",
    # Re-export shared-state & ModalityLoRA utilities
    "ModalityLoRAConfig",
    "ModalityLoRALinear",
    "modality_lora_context",
    "is_modality_lora_active",
    "attach_modality_lora",
    "merge_modality_lora",
    "unmerge_modality_lora",
    "extract_modality_lora_state_dict",
    "PlaceholderSpan",
    "MediaSpan",
    "SplicedMediaCoord",
    "SplicedSequence",
    "wrap_media_span",
    "find_asset_placeholder_spans",
    "splice_inline_media_embeds",
    "SpatialBoxHeadV3",
    "compute_spatial_box_v3_loss",
    "box_iou_and_giou",
    "build_shared_state_block_diag_mask",
    "build_shared_state_position_ids",
    "apply_sliding_window_to_mask",
    "extract_image_grid_shapes",
    "find_image_content_spans",
    "ordered_option_pairs",
]
