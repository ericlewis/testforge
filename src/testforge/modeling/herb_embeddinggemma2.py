"""Herb-EmbeddingGemma2 ("True-Unified No-Bridge Omni") Decision & Localization Architecture.

Wraps HuggingFace ``EmbeddingGemma2Model`` (``google/embeddinggemma-2``, 744M total:
130M non-embed 24L bidirectional H=512 text trunk with 5:1 sliding=512 / full=262K RoPE,
167M ``gemma4_vision`` 16L encoder, 305M ``gemma4_audio`` 12L encoder) directly with:
  1. ``HybridSetAttentionHead(hidden_size=512, num_layers=24)`` reading pre-projection
     uniform 512-d hidden states hooked cleanly from ``language_model.layers[*]``
     (avoiding the final ``embedding_projection`` 512->768 dimension jump).
  2. Bridge-free ``SpatialBoxHeadV3(vis_dim=768, text_dim=512, hidden_dim=256)`` reading
     contextualized inline target visual tokens ``[boi+1 : eoi]`` at layer 23 alongside
     pre-pool high-res ``vision_tower.encoder`` patches ``[hp*wp, 768]`` (plus optional
     pre-pool exemplar patches for cross-image localization).
  3. Zero cross-attention bridges and zero modality LoRA switches.
"""

from __future__ import annotations

import copy
import json
import math
import re
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Iterator, Mapping, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file, save_file

from testforge.core.types import KIND_TO_TYPE_ID
from testforge.modeling.heads import HybridSetAttentionHead
from testforge.modeling.cross_image_box import clamp_valid_box
from testforge.modeling.herb_omni_v3 import SpatialBoxHeadV3, box_iou_and_giou
from testforge.modeling.span_head import (
    SpanBilinearHead,
    TaskLoRALinear,
    export_span_adapter_state_dict,
    load_flat_safetensors,
    load_span_adapter_state_dict,
    save_flat_safetensors,
    wrap_linears_with_task_lora,
)
from testforge.training.losses import audit_zero_wd_names, is_zero_wd_param

DEFAULT_EG2_MODEL_ID = "google/embeddinggemma-2"

EG2_LORA_ATTN_TARGETS: tuple[str, ...] = ("q_proj", "k_proj", "v_proj", "o_proj")
EG2_LORA_MLP_TARGETS: tuple[str, ...] = ("gate_proj", "up_proj", "down_proj")
EG2_LORA_ALL7_TARGETS: tuple[str, ...] = EG2_LORA_ATTN_TARGETS + EG2_LORA_MLP_TARGETS
EG2_LORA_TARGET_PRESETS: dict[str, tuple[str, ...]] = {
    "attn": EG2_LORA_ATTN_TARGETS,
    "attn-only": EG2_LORA_ATTN_TARGETS,
    "attn_only": EG2_LORA_ATTN_TARGETS,
    "all7": EG2_LORA_ALL7_TARGETS,
    "all-7": EG2_LORA_ALL7_TARGETS,
    "all_7": EG2_LORA_ALL7_TARGETS,
}
EG2_DEFAULT_ADAPTER_ROLES: tuple[str, ...] = ("router", "guardrail_tool", "span_unified")

_MEDIA_IMAGE_PLACEHOLDER_RE = re.compile(
    r"<(?:image|photo|img|img_\d+|scene|target|exemplar|ref|asset_key|visual|picture)>|\[image\]",
    re.I,
)
_MEDIA_AUDIO_PLACEHOLDER_RE = re.compile(r"<(?:audio|wav|clip|sound)>|\[audio\]", re.I)


@dataclass
class HerbEmbeddingGemma2Config:
    """Configuration for ``HerbEmbeddingGemma2``."""

    model_type: str = "herb_embeddinggemma2"
    backbone_name_or_path: str = DEFAULT_EG2_MODEL_ID
    text_hidden_size: int = 512
    embedding_dim: int = 768
    num_hidden_layers: int = 24
    vision_hidden_size: int = 768
    pooling_kernel_size: int = 3
    head_width: int = 384
    sab_heads: int = 6
    sab_ffn: int = 768
    scalar_mix_stride: int = 2
    use_scalar_mix: bool = True
    per_type_scalar_mix: bool = False
    init_scale: float = 12.0
    box_head_dim: int = 256
    has_box_head: bool = True
    has_span_head: bool = False
    span_proj_dim: int = 192
    span_max_tokens: int = 64
    cal_a: list[float] = field(default_factory=lambda: [0.0, 0.0, 0.0])
    cal_b: list[float] = field(default_factory=lambda: [0.0, 0.0, 0.0])
    vision_cal_a: list[float] | None = None
    vision_cal_b: list[float] | None = None
    audio_cal_a: list[float] | None = None
    audio_cal_b: list[float] | None = None
    omni_cal_a: list[float] | None = None
    omni_cal_b: list[float] | None = None

    @classmethod
    def from_backbone_config(cls, hf_cfg: Any, **overrides: Any) -> "HerbEmbeddingGemma2Config":
        tcfg = getattr(hf_cfg, "text_config", hf_cfg)
        vcfg = getattr(hf_cfg, "vision_config", None)
        kwargs: dict[str, Any] = {
            "text_hidden_size": int(getattr(tcfg, "hidden_size", 512)),
            "embedding_dim": int(getattr(tcfg, "embedding_dim", getattr(tcfg, "hidden_size", 768))),
            "num_hidden_layers": int(getattr(tcfg, "num_hidden_layers", 24)),
            "vision_hidden_size": int(getattr(vcfg, "hidden_size", 768)) if vcfg is not None else 768,
            "pooling_kernel_size": int(getattr(vcfg, "pooling_kernel_size", 3)) if vcfg is not None else 3,
        }
        kwargs.update(overrides)
        return cls(**kwargs)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "HerbEmbeddingGemma2Config":
        valid = {f for f in cls.__dataclass_fields__}
        return cls(**{k: v for k, v in data.items() if k in valid})

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        for opt_k in (
            "vision_cal_a",
            "vision_cal_b",
            "audio_cal_a",
            "audio_cal_b",
            "omni_cal_a",
            "omni_cal_b",
        ):
            if data.get(opt_k) is None:
                data.pop(opt_k, None)
        return data


def ordered_option_pairs(
    options: Mapping[str, Any] | Sequence[Any],
    kind: str,
    *,
    preserve_option_order: bool = False,
) -> list[tuple[str, str]]:
    """Return canonical ``(slot_key, option_text)`` pairs matching Herb serving order."""
    if isinstance(options, Mapping):
        raw = {str(k): str(v) for k, v in options.items()}
    else:
        raw = {f"opt_{i}": str(v) for i, v in enumerate(options)}
    k_norm = str(kind or "choice").strip().lower()
    if k_norm == "noul":
        if set(k.lower() for k in raw) == {"false", "true"}:
            low = {k.lower(): k for k in raw}
            return [(low["false"], raw[low["false"]]), (low["true"], raw[low["true"]])]
        return [(k, raw[k]) for k in list(raw.keys())]
    if k_norm == "score" or preserve_option_order:
        return [(k, raw[k]) for k in list(raw.keys())]
    return [(k, raw[k]) for k in sorted(raw.keys(), key=str)]


def _serialize_state_text(state: Any) -> str:
    if state is None:
        return ""
    if isinstance(state, str):
        return state.strip()
    return json.dumps(state, ensure_ascii=False, sort_keys=False)


def _replace_placeholders_limited(text: str, pattern: re.Pattern[str], token: str, max_count: int) -> tuple[str, int]:
    used = 0

    def _sub(match: re.Match[str]) -> str:
        nonlocal used
        if used < max_count:
            used += 1
            return token
        return match.group(0)

    return pattern.sub(_sub, text), used


def _truncate_state_preserving_media(
    state_str: str,
    *,
    image_token: str,
    audio_token: str,
    max_state_chars: int,
) -> str:
    """Truncate non-media characters in ``state_str`` without ever dropping media tokens."""
    if max_state_chars <= 0 or len(state_str) <= max_state_chars:
        return state_str
    tokens_found = re.findall(
        re.escape(image_token) + "|" + re.escape(audio_token),
        state_str,
    )
    plain = re.sub(
        re.escape(image_token) + "|" + re.escape(audio_token),
        " ",
        state_str,
    ).strip()
    media_prefix = " ".join(tokens_found)
    avail = max(0, max_state_chars - len(media_prefix) - 2)
    if avail == 0:
        return media_prefix
    if len(plain) > avail:
        # Keep head + tail so needle evidence at start or end of long context is never lost together
        half = avail // 2
        tail_len = max(0, avail - half - 5)
        plain = f"{plain[:half]} ... {plain[-tail_len:]}" if tail_len > 0 else plain[:avail]
    return f"{media_prefix}\n{plain}".strip() if media_prefix else plain


def format_eg2_prompt(
    *,
    state: Any,
    question: str,
    options: Mapping[str, Any] | Sequence[Any],
    kind: str,
    image_token: str,
    audio_token: str,
    num_images: int = 0,
    num_audios: int = 0,
    max_state_chars: int = 0,
    preserve_option_order: bool = False,
) -> tuple[str, str, tuple[int, int], list[tuple[int, int]], list[str]]:
    """Format a multimodal decision prompt + exact suffix character spans for Question and Options."""
    state_str = _serialize_state_text(state)
    state_str, img_used = _replace_placeholders_limited(state_str, _MEDIA_IMAGE_PLACEHOLDER_RE, image_token, num_images)
    state_str, aud_used = _replace_placeholders_limited(state_str, _MEDIA_AUDIO_PLACEHOLDER_RE, audio_token, num_audios)

    q_clean = str(question or "").strip()
    if img_used < num_images:
        q_clean, q_img_used = _replace_placeholders_limited(
            q_clean, _MEDIA_IMAGE_PLACEHOLDER_RE, image_token, num_images - img_used
        )
        img_used += q_img_used
    if aud_used < num_audios:
        q_clean, q_aud_used = _replace_placeholders_limited(
            q_clean, _MEDIA_AUDIO_PLACEHOLDER_RE, audio_token, num_audios - aud_used
        )
        aud_used += q_aud_used

    missing_prefix: list[str] = []
    if img_used < num_images:
        missing_prefix.extend([image_token] * (num_images - img_used))
    if aud_used < num_audios:
        missing_prefix.extend([audio_token] * (num_audios - aud_used))

    if max_state_chars > 0:
        state_str = _truncate_state_preserving_media(
            state_str,
            image_token=image_token,
            audio_token=audio_token,
            max_state_chars=max_state_chars,
        )

    prefix_parts: list[str] = []
    if missing_prefix:
        prefix_parts.append(" ".join(missing_prefix))
    if state_str:
        prefix_parts.append(state_str)
    prefix = "\n".join(prefix_parts)

    opt_pairs = ordered_option_pairs(options, kind, preserve_option_order=preserve_option_order)
    opt_keys = [k for k, _ in opt_pairs]

    # Build deterministic suffix with zero media placeholders so character offsets stay exact
    suffix_chunks: list[str] = ["\nQuestion: "]
    q_c_start = len("".join(suffix_chunks))
    suffix_chunks.append(q_clean)
    q_c_end = len("".join(suffix_chunks))
    suffix_chunks.append("\nOptions:")
    opt_c_spans: list[tuple[int, int]] = []
    for k, v in opt_pairs:
        suffix_chunks.append(f"\n- {k}: ")
        os_ = len("".join(suffix_chunks))
        suffix_chunks.append(v if v else k)
        oe_ = len("".join(suffix_chunks))
        opt_c_spans.append((os_, oe_))

    suffix = "".join(suffix_chunks)
    full_prompt = f"{prefix}{suffix}" if prefix else suffix.lstrip("\n")
    if not prefix:
        # Adjust local suffix char offsets if leading "\n" was stripped
        shift = len(suffix) - len(full_prompt)
        suffix = full_prompt
        q_c_span = (q_c_start - shift, q_c_end - shift)
        opt_c_spans = [(a - shift, b - shift) for a, b in opt_c_spans]
    else:
        q_c_span = (q_c_start, q_c_end)
    return full_prompt, suffix, q_c_span, opt_c_spans, opt_keys


def extract_spans_from_offsets(
    offset_row: Sequence[tuple[int, int]],
    seq_len: int,
    *,
    suffix_len: int,
    q_char_span: tuple[int, int],
    opt_char_spans: Sequence[tuple[int, int]],
) -> tuple[tuple[int, int], list[tuple[int, int]]]:
    """Map suffix character spans onto post-media-expansion token indices via ``offset_mapping``."""
    max_char = max((int(b) for _, b in offset_row), default=0)
    suffix_base = max(0, max_char - int(suffix_len))

    def _to_tok(cs: int, ce: int) -> tuple[int, int]:
        gc_s = suffix_base + int(cs)
        gc_e = suffix_base + int(ce)
        toks = [
            idx
            for idx, (ts, te) in enumerate(offset_row)
            if int(te) > int(ts) and int(te) > gc_s and int(ts) < gc_e
        ]
        if toks:
            return (toks[0], toks[-1] + 1)
        # Deterministic fallback to final real text token
        real_toks = [idx for idx, (ts, te) in enumerate(offset_row) if int(te) > int(ts)]
        if real_toks:
            last = real_toks[-1]
            return (last, last + 1)
        return (max(0, seq_len - 2), max(1, seq_len - 1))

    q_tok = _to_tok(*q_char_span)
    o_toks = [_to_tok(a, b) for a, b in opt_char_spans]
    return q_tok, o_toks


def find_image_content_spans(
    input_ids_1d: torch.Tensor,
    boi_token_id: int,
    eoi_token_id: int,
) -> list[tuple[int, int]]:
    """Return ``(content_start, content_end)`` spans for every inline ``<boi>...<eoi>`` block."""
    bois = (input_ids_1d == int(boi_token_id)).nonzero(as_tuple=True)[0].tolist()
    eois = (input_ids_1d == int(eoi_token_id)).nonzero(as_tuple=True)[0].tolist()
    spans: list[tuple[int, int]] = []
    for b, e in zip(bois, eois):
        if e > b:
            spans.append((int(b) + 1, int(e)))
    return spans


def extract_image_grid_shapes(
    image_position_ids: torch.Tensor,
    *,
    pooling_kernel_size: int = 3,
) -> list[tuple[int, int, int, int, torch.Tensor]]:
    """Extract ``(hp, wp, hg, wg, valid_mask)`` per image from ``Gemma4`` 2D patch coordinates."""
    k = max(1, int(pooling_kernel_size))
    out: list[tuple[int, int, int, int, torch.Tensor]] = []
    for bi in range(int(image_position_ids.shape[0])):
        valid = (image_position_ids[bi] != -1).all(dim=-1)
        vp = image_position_ids[bi][valid]
        if int(vp.shape[0]) == 0:
            raise ValueError(f"Image {bi} has zero valid patch coordinates.")
        wp = int(vp[:, 0].max().item()) + 1
        hp = int(vp[:, 1].max().item()) + 1
        hg = max(1, hp // k)
        wg = max(1, wp // k)
        out.append((hp, wp, hg, wg, valid))
    return out


def prepare_eg2_decision_batch(
    processor: Any,
    items: Sequence[Mapping[str, Any]],
    *,
    max_state_chars: int = 0,
    max_seq_len: int | None = None,
) -> dict[str, Any]:
    """Batch-tokenize multimodal decision items and extract exact token spans.

    Each item mapping expects:
      - ``state``: str | dict | None
      - ``question``: str
      - ``options``: Mapping[str, str]
      - ``kind``: "choice" | "score" | "noul"
      - optional ``images``: PIL.Image | list[PIL.Image] | None
      - optional ``audio``: np.ndarray | list[np.ndarray] | None
    """
    img_tok = str(getattr(processor, "image_token", "<|image|>"))
    aud_tok = str(getattr(processor, "audio_token", "<|audio|>"))

    prompts: list[str] = []
    suffixes: list[str] = []
    q_c_spans: list[tuple[int, int]] = []
    opt_c_spans_all: list[list[tuple[int, int]]] = []
    opt_keys_all: list[list[str]] = []
    kinds: list[str] = []
    flat_images: list[list[Any]] = []
    has_any_image = False
    flat_audios: list[Any] = []
    has_any_audio = False

    # Convert approximate max_seq_len token budget to conservative char cap if specified
    char_cap = int(max_state_chars)
    if char_cap <= 0 and max_seq_len is not None and int(max_seq_len) > 0:
        char_cap = max(256, int(max_seq_len) * 8)

    for it in items:
        raw_imgs = it.get("images", it.get("image"))
        if raw_imgs is None:
            imgs_i: list[Any] = []
        elif isinstance(raw_imgs, (list, tuple)):
            imgs_i = list(raw_imgs)
        else:
            imgs_i = [raw_imgs]
        if imgs_i:
            has_any_image = True
        flat_images.append(imgs_i)

        raw_aud = it.get("audio")
        if raw_aud is not None:
            has_any_audio = True
            flat_audios.append(raw_aud)

        kind = str(it.get("kind") or "choice").strip().lower()
        kinds.append(kind)
        prompt, suffix, qc, ocs, okeys = format_eg2_prompt(
            state=it.get("state"),
            question=str(it["question"]),
            options=it["options"],
            kind=kind,
            image_token=img_tok,
            audio_token=aud_tok,
            num_images=len(imgs_i),
            num_audios=1 if raw_aud is not None else 0,
            max_state_chars=char_cap,
            preserve_option_order=bool(it.get("preserve_option_order", False)),
        )
        prompts.append(prompt)
        suffixes.append(suffix)
        q_c_spans.append(qc)
        opt_c_spans_all.append(ocs)
        opt_keys_all.append(okeys)

    proc_kwargs: dict[str, Any] = {
        "text": prompts,
        "padding": True,
        "return_offsets_mapping": True,
        "return_tensors": "pt",
    }
    if has_any_image:
        # Handle mixed image/no-image batches cleanly via nested list
        proc_kwargs["images"] = flat_images
    if has_any_audio:
        if len(flat_audios) != len(items):
            raise ValueError("Within a single batch, audio items must not be mixed with audio=None unless split.")
        proc_kwargs["audio"] = flat_audios

    enc = processor(**proc_kwargs)
    seq_len = int(enc["input_ids"].shape[1])
    if max_seq_len is not None and int(max_seq_len) > 0 and seq_len > int(max_seq_len) and items:
        target_seq = int(max_seq_len)
        cur_cap = char_cap if char_cap > 0 else max(256, max(len(p) for p in prompts))
        for _retry in range(5):
            if seq_len <= target_seq or cur_cap <= 1:
                break
            shrink = int(cur_cap * (float(target_seq) * 0.85) / float(max(seq_len, 1)))
            if shrink >= cur_cap:
                shrink = cur_cap - max(16, (seq_len - target_seq) * 4)
            cur_cap = max(1, shrink)
            prompts_retry: list[str] = []
            suffixes_retry: list[str] = []
            q_c_retry: list[tuple[int, int]] = []
            o_c_retry: list[list[tuple[int, int]]] = []
            for idx, it in enumerate(items):
                p_r, s_r, qc_r, ocs_r, _ = format_eg2_prompt(
                    state=it.get("state"),
                    question=str(it["question"]),
                    options=it["options"],
                    kind=kinds[idx],
                    image_token=img_tok,
                    audio_token=aud_tok,
                    num_images=len(flat_images[idx]),
                    num_audios=1 if it.get("audio") is not None else 0,
                    max_state_chars=cur_cap,
                    preserve_option_order=bool(it.get("preserve_option_order", False)),
                )
                prompts_retry.append(p_r)
                suffixes_retry.append(s_r)
                q_c_retry.append(qc_r)
                o_c_retry.append(ocs_r)
            proc_kwargs["text"] = prompts_retry
            enc = processor(**proc_kwargs)
            suffixes = suffixes_retry
            q_c_spans = q_c_retry
            opt_c_spans_all = o_c_retry
            seq_len = int(enc["input_ids"].shape[1])

    offsets = enc.pop("offset_mapping")

    q_spans: list[tuple[int, int]] = []
    o_spans: list[list[tuple[int, int]]] = []
    q_types: list[int] = []
    for bi in range(len(items)):
        off_i = offsets[bi].tolist() if hasattr(offsets[bi], "tolist") else offsets[bi]
        qt, ots = extract_spans_from_offsets(
            off_i,
            seq_len,
            suffix_len=len(suffixes[bi]),
            q_char_span=q_c_spans[bi],
            opt_char_spans=opt_c_spans_all[bi],
        )
        q_spans.append(qt)
        o_spans.append(ots)
        q_types.append(KIND_TO_TYPE_ID.get(kinds[bi], 0))

    return {
        "model_inputs": dict(enc),
        "question_spans": q_spans,
        "option_spans": o_spans,
        "q_types": torch.tensor(q_types, dtype=torch.long),
        "opt_keys": opt_keys_all,
    }


def prepare_eg2_box_input(
    processor: Any,
    *,
    scene_image: Any,
    exemplar_image: Any | None = None,
    instructions: str = "",
    state: Any = None,
) -> dict[str, Any]:
    """Prepare one single- or multi-image box localization batch with deterministic image indices."""
    img_tok = str(getattr(processor, "image_token", "<|image|>"))
    state_str = _serialize_state_text(state)
    state_clean = _MEDIA_IMAGE_PLACEHOLDER_RE.sub("", state_str).strip()
    inst_clean = _MEDIA_IMAGE_PLACEHOLDER_RE.sub("the target", str(instructions or "Locate target.")).strip()

    images: list[Any] = [scene_image]
    parts = [f"Target scene: {img_tok}"]
    ref_indices: tuple[int, ...] = ()
    if exemplar_image is not None:
        images.append(exemplar_image)
        parts.append(f"Reference exemplar: {img_tok}")
        ref_indices = (1,)
    if state_clean:
        parts.append(state_clean)
    prefix = "\n".join(parts)
    suffix = f"\nQuestion: {inst_clean}"
    q_c_span = (len("\nQuestion: "), len(suffix))
    prompt = f"{prefix}{suffix}"

    enc = processor(
        text=[prompt],
        images=[images],
        padding=True,
        return_offsets_mapping=True,
        return_tensors="pt",
    )
    offsets = enc.pop("offset_mapping")[0]
    off_row = offsets.tolist() if hasattr(offsets, "tolist") else offsets
    seq_len = int(enc["input_ids"].shape[1])
    q_span, _ = extract_spans_from_offsets(
        off_row,
        seq_len,
        suffix_len=len(suffix),
        q_char_span=q_c_span,
        opt_char_spans=[],
    )
    return {
        "model_inputs": dict(enc),
        "scene_image_idx": 0,
        "ref_image_indices": ref_indices,
        "question_span": q_span,
    }


def move_model_inputs(model_inputs: Mapping[str, Any], device: torch.device) -> dict[str, Any]:
    """Move tensor entries in ``model_inputs`` onto ``device`` without mutating caller dict."""
    return {
        k: (v.to(device=device, non_blocking=True) if torch.is_tensor(v) else v)
        for k, v in model_inputs.items()
    }


class HerbEmbeddingGemma2(nn.Module):
    """Unified Bridge-Free Multimodal Decision & Spatial Localization Model over EmbeddingGemma-2."""

    def __init__(
        self,
        backbone: nn.Module,
        config: HerbEmbeddingGemma2Config | None = None,
    ) -> None:
        super().__init__()
        self.backbone = backbone
        self.config = (
            config
            if config is not None
            else HerbEmbeddingGemma2Config.from_backbone_config(backbone.config)
        )
        self.head = HybridSetAttentionHead(
            hidden_size=self.config.text_hidden_size,
            num_layers=self.config.num_hidden_layers,
            width=self.config.head_width,
            sab_heads=self.config.sab_heads,
            sab_ffn=self.config.sab_ffn,
            scalar_mix_stride=self.config.scalar_mix_stride,
            use_scalar_mix=self.config.use_scalar_mix,
            per_type_scalar_mix=self.config.per_type_scalar_mix,
            init_scale=self.config.init_scale,
        ).float()
        self.box_head = (
            SpatialBoxHeadV3(
                vis_dim=self.config.vision_hidden_size,
                text_dim=self.config.text_hidden_size,
                hidden_dim=self.config.box_head_dim,
            ).float()
            if self.config.has_box_head
            else None
        )
        self.span_head = (
            SpanBilinearHead(
                hidden_size=self.config.text_hidden_size,
                proj_dim=self.config.span_proj_dim,
                max_span_tokens=self.config.span_max_tokens,
            ).float()
            if self.config.has_span_head
            else None
        )
        self.logit_scale = nn.Parameter(
            torch.tensor(math.log(1.0 / 0.07), dtype=torch.float32)
        )

    @property
    def device(self) -> torch.device:
        return next(self.backbone.parameters()).device

    def _text_layers(self) -> Sequence[nn.Module]:
        return self.backbone.language_model.layers

    def forward_backbone(
        self,
        model_inputs: Mapping[str, Any],
        *,
        capture_vision_encoder: bool = False,
        capture_last_layer: bool = False,
        last_layer_only: bool = False,
    ) -> dict[str, Any]:
        """Run ``EmbeddingGemma2Model`` while hooking selected uniform-width 512-d text layers."""
        layers = self._text_layers()
        n_layers = len(layers)
        if last_layer_only:
            wanted = {n_layers - 1}
        elif self.head.scalar_mix is not None:
            wanted = {i for i in self.head.scalar_mix.selected_indices if 0 <= i < n_layers}
        else:
            wanted = {n_layers - 1}
        if capture_vision_encoder or capture_last_layer:
            wanted.add(n_layers - 1)

        captured_text: dict[int, torch.Tensor] = {}
        captured_vis: list[torch.Tensor] = []
        handles: list[Any] = []

        def _make_text_hook(idx: int):
            def _hook(_mod: nn.Module, _inp: Any, out: Any) -> None:
                captured_text[idx] = out[0] if isinstance(out, tuple) else out

            return _hook

        def _vis_hook(_mod: nn.Module, _inp: Any, out: Any) -> None:
            hs = out[0] if isinstance(out, tuple) else getattr(out, "last_hidden_state", out)
            captured_vis.append(hs)

        try:
            for idx in sorted(wanted):
                handles.append(layers[idx].register_forward_hook(_make_text_hook(idx)))
            if capture_vision_encoder and getattr(self.backbone, "vision_tower", None) is not None:
                vt = self.backbone.vision_tower
                target_mod = getattr(vt, "encoder", vt)
                handles.append(target_mod.register_forward_hook(_vis_hook))

            outputs = self.backbone(
                **model_inputs,
                output_hidden_states=False,
                return_dict=True,
            )
        finally:
            for h in handles:
                h.remove()

        last_layer_hs = captured_text.get(n_layers - 1)
        return {
            "outputs": outputs,
            "captured_layers": captured_text,
            "last_layer_hs": last_layer_hs,
            "embedding_hs": outputs.last_hidden_state,
            "pre_pool_vision": captured_vis[0] if captured_vis else None,
        }

    def pool_embedding_768(
        self,
        embedding_hs: torch.Tensor,
        attention_mask: torch.Tensor | None,
    ) -> torch.Tensor:
        """L2-normalized FP32 mean pool of post-projection ``[B, L, 768]`` embeddings."""
        hs = embedding_hs.float()
        if attention_mask is None:
            pooled = hs.mean(dim=1)
        else:
            m = attention_mask.to(device=hs.device, dtype=torch.float32).unsqueeze(-1)
            pooled = (hs * m).sum(dim=1) / m.sum(dim=1).clamp_min(1.0)
        return F.normalize(pooled, dim=-1, eps=1e-6)

    def forward_decisions(
        self,
        model_inputs: Mapping[str, Any],
        question_spans: Sequence[tuple[int, int]],
        option_spans: Sequence[Sequence[tuple[int, int]]],
        q_types: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        """Forward decision scoring returning logits ``[B, K_max]``, ``opt_mask``, and ``pooled_emb``."""
        bb = self.forward_backbone(model_inputs, capture_vision_encoder=False)
        captured = bb["captured_layers"]
        dev = next(iter(captured.values())).device
        qt = q_types.to(device=dev, dtype=torch.long)

        if self.head.scalar_mix is not None:
            mixed = self.head.scalar_mix(
                captured,
                q_types=qt if self.head.per_type_scalar_mix else None,
            ).float()
        else:
            mixed = bb["last_layer_hs"].float()

        bsz = int(mixed.shape[0])
        h_dim = int(mixed.shape[-1])
        max_k = max((len(os_) for os_ in option_spans), default=1)
        q_vecs = mixed.new_zeros((bsz, h_dim), dtype=torch.float32)
        o_vecs = mixed.new_zeros((bsz, max_k, h_dim), dtype=torch.float32)
        opt_mask = torch.zeros((bsz, max_k), dtype=torch.bool, device=dev)
        q_num_opts = torch.zeros((bsz,), dtype=torch.long, device=dev)

        for bi in range(bsz):
            q_vecs[bi] = self.head.span_pool.pool_spans(mixed[bi], [question_spans[bi]], role="question")[0]
            o_s = list(option_spans[bi])
            k_i = len(o_s)
            q_num_opts[bi] = k_i
            if k_i > 0:
                o_vecs[bi, :k_i] = self.head.span_pool.pool_spans(mixed[bi], o_s, role="option")
                opt_mask[bi, :k_i] = True

        logits = self.head.score_pooled(q_vecs, o_vecs, opt_mask, qt, q_num_opts)
        pooled_emb = self.pool_embedding_768(bb["embedding_hs"], model_inputs.get("attention_mask"))
        return {
            "logits": logits,
            "opt_mask": opt_mask,
            "q_types": qt,
            "q_num_opts": q_num_opts,
            "pooled_emb": pooled_emb,
        }

    def forward_box(
        self,
        model_inputs: Mapping[str, Any],
        *,
        scene_image_idx: int = 0,
        ref_image_indices: Sequence[int] = (),
        question_span: tuple[int, int] | None = None,
    ) -> dict[str, torch.Tensor]:
        """Bridge-free spatial localization from inline visual span ``[boi+1:eoi]`` + pre-pool patches."""
        if self.box_head is None:
            raise RuntimeError("SpatialBoxHeadV3 is disabled (has_box_head=False).")
        bb = self.forward_backbone(model_inputs, capture_vision_encoder=True)
        pre_vis = bb["pre_pool_vision"]
        if pre_vis is None:
            raise RuntimeError("Failed to capture vision_tower.encoder pre-pool patches.")

        last_hs = bb["last_layer_hs"][0]  # [L, 512]
        input_ids_1d = model_inputs["input_ids"][0]
        boi_id = int(getattr(self.backbone.config, "boi_token_id", 255999))
        eoi_id = int(getattr(self.backbone.config, "eoi_token_id", 258882))
        img_spans = find_image_content_spans(input_ids_1d, boi_id, eoi_id)
        if not img_spans or scene_image_idx >= len(img_spans):
            raise ValueError(f"Expected >= {scene_image_idx + 1} inline image spans, found {len(img_spans)}.")

        grids = extract_image_grid_shapes(
            model_inputs["image_position_ids"],
            pooling_kernel_size=self.config.pooling_kernel_size,
        )
        hp, wp, hg, wg, valid_s = grids[scene_image_idx]
        s_start, s_end = img_spans[scene_image_idx]
        ctx_vis = last_hs[s_start:s_end].float()
        vis_patches = pre_vis[scene_image_idx][valid_s].float()

        # Match hg*wg strictly against contextualized inline token count
        if int(ctx_vis.shape[0]) != hg * wg:
            raise ValueError(
                f"Inline image span {scene_image_idx} len {ctx_vis.shape[0]} != hg*wg={hg}*{wg}={hg * wg}"
            )

        ref_patches_list: list[torch.Tensor] = []
        ref_grids: list[tuple[int, int]] = []
        for ri in ref_image_indices:
            if 0 <= ri < len(grids) and ri != scene_image_idx:
                hr, wr, _, _, valid_r = grids[ri]
                ref_patches_list.append(pre_vis[ri][valid_r].float())
                ref_grids.append((hr, wr))

        q_summary = (
            last_hs[question_span[0] : question_span[1]].float()
            if question_span is not None and question_span[1] > question_span[0]
            else None
        )
        return self.box_head.forward_single(
            ctx_vis=ctx_vis,
            hg=hg,
            wg=wg,
            vis_patches=vis_patches,
            hp=hp,
            wp=wp,
            query_summary=q_summary,
            ref_vis_patches=ref_patches_list if ref_patches_list else None,
            ref_grids=ref_grids if ref_grids else None,
        )

    def forward_span(
        self,
        model_inputs: Mapping[str, Any],
        *,
        target_mask: torch.Tensor | None = None,
        e_labels: torch.Tensor | None = None,
    ) -> dict[str, Any]:
        """Run full-bidirectional EG2 forward pass and score ``SpanBilinearHead`` on R6 ``layers[-1]``."""
        if self.span_head is None:
            raise RuntimeError("SpanBilinearHead is disabled (has_span_head=False).")
        bb = self.forward_backbone(
            model_inputs,
            capture_vision_encoder=False,
            capture_last_layer=True,
            last_layer_only=True,
        )
        last_hs = bb["last_layer_hs"]
        if last_hs is None:
            raise RuntimeError("Failed to capture R6 pre-projection language_model.layers[-1] hidden states.")
        h_target = last_hs.float()
        mask = target_mask if target_mask is not None else model_inputs.get("attention_mask")
        if mask is not None:
            mask = mask.to(device=h_target.device, dtype=torch.bool)
        e_lab = e_labels.to(device=h_target.device, dtype=h_target.dtype) if e_labels is not None else None
        if e_lab is not None and e_lab.ndim == 3 and e_lab.shape[0] == 1 and h_target.shape[0] > 1:
            e_lab = e_lab.expand(h_target.shape[0], -1, -1)
        out = dict(self.span_head(h_target, attention_mask=mask, e_labels=e_lab))
        out["last_layer_hs"] = h_target
        return out

    def forward(
        self,
        mode: str = "decisions",
        **kwargs: Any,
    ) -> dict[str, Any]:
        """Unified DDP-safe dispatch entry point for ``decisions``, ``box``, ``span``, and ``embed``."""
        m = str(mode or "decisions").strip().lower()
        if m == "decisions":
            return self.forward_decisions(
                model_inputs=kwargs["model_inputs"],
                question_spans=kwargs["question_spans"],
                option_spans=kwargs["option_spans"],
                q_types=kwargs["q_types"],
            )
        if m == "box":
            return self.forward_box(
                model_inputs=kwargs["model_inputs"],
                scene_image_idx=int(kwargs.get("scene_image_idx", 0)),
                ref_image_indices=kwargs.get("ref_image_indices", ()),
                question_span=kwargs.get("question_span"),
            )
        if m == "span":
            return self.forward_span(
                model_inputs=kwargs["model_inputs"],
                target_mask=kwargs.get("target_mask", kwargs.get("span_mask")),
                e_labels=kwargs.get("e_labels"),
            )
        if m == "embed":
            mi = kwargs["model_inputs"]
            bb = self.forward_backbone(mi, capture_vision_encoder=False)
            return {
                "pooled_emb": self.pool_embedding_768(bb["embedding_hs"], mi.get("attention_mask")),
            }
        raise ValueError(f"Unsupported HerbEmbeddingGemma2 forward mode: {mode!r}")


def configure_trainable_arm(model: HerbEmbeddingGemma2, arm: str) -> dict[str, int]:
    """Configure requires_grad strictly per ablation arm: ``head_only``, ``full_unified*``, or ``stage2_1_*``."""
    arm_l = str(arm).strip().lower()
    valid_arms = {
        "head_only",
        "full_unified",
        "full_unified_contrastive",
        "full_unified_32k",
        "stage2_1_control",
        "stage2_1_pcgrad_contrastive",
        "stage2_1_grounding_distill",
    }
    if arm_l not in valid_arms:
        raise ValueError(f"Unsupported ablation arm: {arm!r}")

    if arm_l == "head_only":
        for p in model.backbone.parameters():
            p.requires_grad_(False)
        for p in model.head.parameters():
            p.requires_grad_(True)
        if model.box_head is not None:
            for p in model.box_head.parameters():
                p.requires_grad_(True)
        if model.span_head is not None:
            for p in model.span_head.parameters():
                p.requires_grad_(True)
        model.logit_scale.requires_grad_(False)
    else:
        for p in model.parameters():
            p.requires_grad_(True)
        model.logit_scale.requires_grad_(arm_l in {"full_unified_contrastive", "stage2_1_pcgrad_contrastive"})

    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {"total_params": int(total), "trainable_params": int(trainable)}


_TRUNK_LAYER_RE = re.compile(r"(?:^|\.)layers\.(\d+)\.")


def build_eg2_param_groups(
    model: HerbEmbeddingGemma2,
    *,
    lr_trunk: float = 1.5e-5,
    lr_towers: float = 1.0e-5,
    lr_head: float = 5.0e-4,
    weight_decay: float = 0.01,
    llrd: float = 1.0,
    embed_lr_mult: float | None = None,
) -> list[dict[str, Any]]:
    """Create AdamW parameter groups with strict ``audit_zero_wd_names == []`` compliance.

    When ``llrd < 1.0``, assigns per-layer learning rate ``lr_trunk * (llrd ** (L - 1 - l))``
    across ``language_model.layers.l`` and defaults ``embed_tokens`` to ``0.3 * lr_trunk``.
    """
    llrd_f = float(llrd)
    if llrd_f <= 0.0 or llrd_f > 1.0:
        raise ValueError(f"llrd must be in (0, 1], got {llrd!r}")
    use_llrd = llrd_f < 1.0 or embed_lr_mult is not None
    emb_mult = 0.3 if (embed_lr_mult is None and llrd_f < 1.0) else float(1.0 if embed_lr_mult is None else embed_lr_mult)
    num_layers = max(1, int(getattr(getattr(model, "config", None), "num_hidden_layers", 24) or 24))

    buckets: dict[str, tuple[float, float, list[nn.Parameter], list[str]]] = {
        "head_decay": (float(lr_head), float(weight_decay), [], []),
        "head_nodecay": (float(lr_head), 0.0, [], []),
        "trunk_decay": (float(lr_trunk), float(weight_decay), [], []),
        "trunk_nodecay": (float(lr_trunk), 0.0, [], []),
        "towers_decay": (float(lr_towers), float(weight_decay), [], []),
        "towers_nodecay": (float(lr_towers), 0.0, [], []),
    }

    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        is_head = name.startswith(("head.", "box_head.", "span_head.", "logit_scale"))
        is_tower = "vision_tower." in name or "audio_tower." in name or "embed_vision." in name or "embed_audio." in name
        no_wd = is_zero_wd_param(name, ndim=param.ndim) or ("embed_tokens" in name)
        wd_val = 0.0 if no_wd else float(weight_decay)
        wd_tag = "nodecay" if no_wd else "decay"
        prefix = "head" if is_head else ("towers" if is_tower else "trunk")
        if prefix == "trunk" and use_llrd:
            if "embed_tokens" in name:
                key = f"trunk_embed_{wd_tag}"
                lr_val = float(lr_trunk) * emb_mult
            else:
                m_layer = _TRUNK_LAYER_RE.search(name)
                if m_layer is not None:
                    l_idx = min(num_layers - 1, max(0, int(m_layer.group(1))))
                    scale = llrd_f ** max(0, (num_layers - 1) - l_idx)
                    key = f"trunk_l{l_idx:02d}_{wd_tag}"
                    lr_val = float(lr_trunk) * scale
                else:
                    key = f"trunk_{wd_tag}"
                    lr_val = float(lr_trunk)
            if key not in buckets:
                buckets[key] = (lr_val, wd_val, [], [])
        else:
            key = f"{prefix}_{wd_tag}"
        buckets[key][2].append(param)
        buckets[key][3].append(name)

    groups: list[dict[str, Any]] = []
    for gname, (lr, wd, params, pnames) in buckets.items():
        if params:
            groups.append(
                {
                    "name": gname,
                    "params": params,
                    "param_names": pnames,
                    "lr": lr,
                    "base_lr": lr,
                    "weight_decay": wd,
                }
            )
    violations = audit_zero_wd_names(groups)
    if violations:
        raise AssertionError(f"Zero-WD audit failed on EG2 param groups: {violations}")
    return groups


def save_eg2_checkpoint(
    model: HerbEmbeddingGemma2,
    out_dir: Path | str,
    *,
    extra_meta: Mapping[str, Any] | None = None,
) -> Path:
    """Save trainable heads + config (+ full backbone weights if unfrozen) to ``out_dir``."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    cfg_dict = model.config.to_dict()
    if extra_meta:
        cfg_dict["meta"] = dict(extra_meta)
    (out / "herb_eg2_config.json").write_text(json.dumps(cfg_dict, indent=2) + "\n", encoding="utf-8")

    head_sd: dict[str, torch.Tensor] = {f"head.{k}": v.detach().cpu().contiguous() for k, v in model.head.state_dict().items()}
    if model.box_head is not None:
        head_sd.update({f"box_head.{k}": v.detach().cpu().contiguous() for k, v in model.box_head.state_dict().items()})
    if model.span_head is not None:
        head_sd.update({f"span_head.{k}": v.detach().cpu().contiguous() for k, v in model.span_head.state_dict().items()})
    head_sd["logit_scale"] = model.logit_scale.detach().cpu().contiguous()
    save_file(head_sd, str(out / "herb_eg2_heads.safetensors"))

    if any(p.requires_grad for p in model.backbone.parameters()):
        model.backbone.save_pretrained(str(out / "backbone"))
    return out


def load_eg2_checkpoint(
    ckpt_dir: Path | str,
    *,
    fallback_backbone_path: str = DEFAULT_EG2_MODEL_ID,
    dtype: torch.dtype = torch.float32,
    device: torch.device | str = "cpu",
    has_span_head: bool | None = None,
) -> tuple[HerbEmbeddingGemma2, Any]:
    """Load ``HerbEmbeddingGemma2`` and matching HF ``AutoProcessor`` from a saved checkpoint dir."""
    from transformers import AutoModel, AutoProcessor

    ckpt = Path(ckpt_dir)
    cfg_path = ckpt / "herb_eg2_config.json"
    if not cfg_path.is_file():
        raise FileNotFoundError(f"Missing herb_eg2_config.json in {ckpt}")
    cfg = HerbEmbeddingGemma2Config.from_dict(json.loads(cfg_path.read_text(encoding="utf-8")))
    if has_span_head is not None:
        cfg.has_span_head = bool(has_span_head)

    bb_dir = ckpt / "backbone"
    bb_src = str(bb_dir) if (bb_dir / "config.json").is_file() else (
        cfg.backbone_name_or_path if Path(cfg.backbone_name_or_path).exists() else fallback_backbone_path
    )
    proc_src = (
        str(bb_dir)
        if (bb_dir / "tokenizer.json").is_file()
        else (cfg.backbone_name_or_path if Path(cfg.backbone_name_or_path).exists() else fallback_backbone_path)
    )
    proc = AutoProcessor.from_pretrained(proc_src)
    backbone = AutoModel.from_pretrained(bb_src, dtype=dtype).to(device)
    model = HerbEmbeddingGemma2(backbone, cfg).to(device)
    model.head.float()
    if model.box_head is not None:
        model.box_head.float()
    if model.span_head is not None:
        model.span_head.float()

    heads_path = ckpt / "herb_eg2_heads.safetensors"
    if heads_path.is_file():
        sd = load_file(str(heads_path), device="cpu")
        head_sd = {k[len("head.") :]: v for k, v in sd.items() if k.startswith("head.")}
        if head_sd:
            model.head.load_state_dict(head_sd, strict=True)
        box_sd = {k[len("box_head.") :]: v for k, v in sd.items() if k.startswith("box_head.")}
        if box_sd and model.box_head is not None:
            model.box_head.load_state_dict(box_sd, strict=True)
        span_sd = {k[len("span_head.") :]: v for k, v in sd.items() if k.startswith("span_head.")}
        if span_sd and model.span_head is not None:
            model.span_head.load_state_dict(span_sd, strict=True)
        if "logit_scale" in sd:
            with torch.no_grad():
                model.logit_scale.copy_(sd["logit_scale"].to(device=model.logit_scale.device, dtype=model.logit_scale.dtype))

    return model, proc


def resolve_eg2_lora_targets(targets: str | Sequence[str] = "all7") -> tuple[str, ...]:
    """Resolve an EG2 LoRA target preset (``attn-only`` / ``all-7``) or explicit suffix list."""
    if isinstance(targets, str):
        key = targets.strip().lower()
        if key not in EG2_LORA_TARGET_PRESETS:
            raise ValueError(f"Unknown EG2 LoRA target preset {targets!r}; expected one of {sorted(EG2_LORA_TARGET_PRESETS)}")
        return EG2_LORA_TARGET_PRESETS[key]
    resolved = tuple(str(x).strip() for x in targets if str(x).strip())
    if not resolved:
        raise ValueError("EG2 LoRA target suffix list must be non-empty.")
    return resolved


def attach_eg2_task_lora(
    model: HerbEmbeddingGemma2,
    *,
    adapter_names: Sequence[str] = EG2_DEFAULT_ADAPTER_ROLES,
    targets: str | Sequence[str] = "all7",
    rank: int = 32,
    alpha: float = 32.0,
) -> list[str]:
    """Attach gated ``TaskLoRALinear`` adapters strictly to EG2's 24L text trunk (`language_model`)."""
    target_suffixes = resolve_eg2_lora_targets(targets)
    return wrap_linears_with_task_lora(
        model.backbone.language_model,
        target_suffixes=target_suffixes,
        adapter_names=tuple(adapter_names),
        rank=int(rank),
        alpha=float(alpha),
    )


def compute_eg2_lora_footprint(
    model: HerbEmbeddingGemma2,
    *,
    targets: str | Sequence[str] = "all7",
    rank: int = 32,
) -> dict[str, Any]:
    """Compute exact parameter counts & BF16 MiB budget for EG2 TaskLoRA + pre-merged copies."""
    target_suffixes = set(resolve_eg2_lora_targets(targets))
    num_modules = 0
    base_weight_params = 0
    lora_params_per_adapter = 0
    for name, mod in model.backbone.language_model.named_modules():
        leaf = name.rpartition(".")[-1]
        if leaf in target_suffixes and isinstance(mod, (nn.Linear, TaskLoRALinear)):
            num_modules += 1
            base_weight_params += int(mod.weight.numel())
            lora_params_per_adapter += int(rank) * (int(mod.in_features) + int(mod.out_features))
    return {
        "targets": tuple(sorted(target_suffixes)),
        "rank": int(rank),
        "num_target_modules": int(num_modules),
        "base_weight_params": int(base_weight_params),
        "premerged_copy_mib_bf16": round(base_weight_params * 2 / (1024 * 1024), 4),
        "lora_params_per_adapter": int(lora_params_per_adapter),
        "lora_mib_bf16": round(lora_params_per_adapter * 2 / (1024 * 1024), 4),
    }


def export_eg2_task_lora_adapter(
    model: HerbEmbeddingGemma2,
    adapter_name: str,
    *,
    include_span_head: bool = False,
    dtype: torch.dtype = torch.bfloat16,
    key_prefix: str = "backbone.",
    path: str | Path | None = None,
) -> dict[str, torch.Tensor]:
    """Export one flat EG2 TaskLoRA adapter (``backbone.layers.*`` + optional ``span_head.*``)."""
    head = model.span_head if (include_span_head and model.span_head is not None) else None
    raw_sd = export_span_adapter_state_dict(
        model.backbone.language_model,
        adapter_name,
        head=head,
        dtype=dtype,
        path=None,
    )
    out_sd: dict[str, torch.Tensor] = {}
    for k, v in raw_sd.items():
        if k.startswith("span_head."):
            out_sd[k] = v
        else:
            out_sd[f"{key_prefix}{k}"] = v
    if path is not None:
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        save_flat_safetensors(out_sd, out_path)
    return out_sd


def load_eg2_task_lora_adapter(
    model: HerbEmbeddingGemma2,
    adapter_name: str,
    state: Mapping[str, torch.Tensor] | str | Path,
    *,
    load_span_head: bool = False,
) -> list[str]:
    """Load an exported flat EG2 TaskLoRA safetensors bundle into ``model.backbone.language_model``."""
    raw = load_flat_safetensors(state) if isinstance(state, (str, Path)) else state
    norm: dict[str, torch.Tensor] = {}
    for k, v in raw.items():
        if k.startswith("backbone.language_model."):
            norm[k[len("backbone.language_model.") :]] = v
        elif k.startswith("backbone."):
            norm[k[len("backbone.") :]] = v
        else:
            norm[k] = v
    head = model.span_head if (load_span_head and model.span_head is not None) else None
    return load_span_adapter_state_dict(model.backbone.language_model, adapter_name, norm, head=head)


def merge_eg2_task_lora(
    model: HerbEmbeddingGemma2,
    adapter_name: str,
    *,
    clone: bool = True,
    key_prefix: str = "backbone.",
    export_premerged_path: str | Path | None = None,
    export_dtype: torch.dtype = torch.bfloat16,
) -> HerbEmbeddingGemma2:
    """Pre-merge one EG2 ``TaskLoRALinear`` adapter into plain ``nn.Linear`` layers.

    Uses F32 accumulation matching ``herb_serve_rs/src/model/span_head.rs`` while leaving the
    source ``model`` untouched when ``clone=True`` (``0.0`` drift on base weights).
    """
    target_model = copy.deepcopy(model) if clone else model
    premerged_tensors: dict[str, torch.Tensor] = {}

    for parent_path, parent in list(target_model.backbone.language_model.named_modules()):
        for cname, child in list(parent.named_children()):
            if not isinstance(child, TaskLoRALinear):
                continue
            if adapter_name not in child.lora_A:
                raise KeyError(f"Adapter {adapter_name!r} missing on {parent_path}.{cname}; have {child.adapter_names}")
            acc_dtype = torch.float64 if child.weight.dtype == torch.float64 else torch.float32
            w_acc = child.weight.detach().to(dtype=acc_dtype)
            a_acc = child.lora_A[adapter_name].detach().to(device=w_acc.device, dtype=acc_dtype)
            b_acc = child.lora_B[adapter_name].detach().to(device=w_acc.device, dtype=acc_dtype)
            w_merged = (w_acc + child.scaling * (b_acc @ a_acc)).to(dtype=child.weight.dtype).contiguous()

            plain = nn.Linear(
                child.in_features,
                child.out_features,
                bias=(child.bias is not None),
                device=child.weight.device,
                dtype=child.weight.dtype,
            )
            with torch.no_grad():
                plain.weight.copy_(w_merged)
                if plain.bias is not None and child.bias is not None:
                    plain.bias.copy_(child.bias.detach())
            setattr(parent, cname, plain)

            full_name = f"{parent_path}.{cname}" if parent_path else cname
            premerged_tensors[f"{key_prefix}{full_name}.weight"] = w_merged.detach().to(dtype=export_dtype).cpu().contiguous()
            if plain.bias is not None:
                premerged_tensors[f"{key_prefix}{full_name}.bias"] = plain.bias.detach().to(dtype=export_dtype).cpu().contiguous()

    if not premerged_tensors:
        raise ValueError("No TaskLoRALinear layers found under model.backbone.language_model to merge.")
    if export_premerged_path is not None:
        out_p = Path(export_premerged_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        save_flat_safetensors(premerged_tensors, out_p)
    return target_model


def _norm_cal3(vec: Sequence[float] | None, fallback: Sequence[float] = (0.0, 0.0, 0.0)) -> list[float]:
    src = list(fallback) if vec is None else [float(x) for x in vec]
    while len(src) < 3:
        src.append(0.0)
    return src[:3]


def infer_eg2_item_modality(item: Mapping[str, Any]) -> str:
    """Return canonical decision item modality (`text`, `vision`, `audio`, or `omni_av`)."""
    raw_imgs = item.get("images", item.get("image"))
    if raw_imgs is None:
        has_img = False
    elif isinstance(raw_imgs, (list, tuple)):
        has_img = len(raw_imgs) > 0
    else:
        has_img = True
    has_aud = item.get("audio") is not None
    if has_img and has_aud:
        return "omni_av"
    if has_aud:
        return "audio"
    if has_img:
        return "vision"
    return "text"


def resolve_eg2_modality_calibrator(config: Any, modality: str) -> tuple[list[float], list[float]]:
    """Resolve `(cal_a, cal_b)` for `modality`, honoring explicit `[0.0, 0.0, 0.0]` overrides.

    When a modality-specific field (`vision_cal_a`, `audio_cal_a`, `omni_cal_a`) is explicitly
    present (not `None`, including `[0.0, 0.0, 0.0]` to keep that modality unscaled), it takes
    precedence over the text default `(cal_a, cal_b)`. Legacy configs with `None` fall back to
    `(cal_a, cal_b)`.
    """
    if isinstance(config, Mapping):
        get_fn = config.get
    else:
        get_fn = lambda k, d=None: getattr(config, k, d) if config is not None else d

    text_a = _norm_cal3(get_fn("cal_a", None))
    text_b = _norm_cal3(get_fn("cal_b", None))
    mod = str(modality or "text").strip().lower()
    field_map = {
        "vision": ("vision_cal_a", "vision_cal_b"),
        "audio": ("audio_cal_a", "audio_cal_b"),
        "omni_av": ("omni_cal_a", "omni_cal_b"),
    }
    if mod in field_map:
        ak, bk = field_map[mod]
        mod_a = get_fn(ak, None)
        mod_b = get_fn(bk, None)
        if mod_a is not None:
            return _norm_cal3(mod_a), _norm_cal3(mod_b)
        if mod_b is not None:
            return text_a, _norm_cal3(mod_b)
    return text_a, text_b


def _apply_per_row_calibrator(
    logits: torch.Tensor,
    q_types: torch.Tensor,
    opt_mask: torch.Tensor,
    a_rows: Sequence[Sequence[float]],
    b_rows: Sequence[Sequence[float]],
) -> torch.Tensor:
    if logits.numel() == 0:
        return logits
    if not any(abs(float(x)) > 1e-9 for vec in (*a_rows, *b_rows) for x in vec[:3]):
        return logits

    a_tbl = logits.new_tensor([_norm_cal3(v) for v in a_rows], dtype=torch.float32)
    b_tbl = logits.new_tensor([_norm_cal3(v) for v in b_rows], dtype=torch.float32)
    row_idx = torch.arange(int(logits.shape[0]), device=logits.device, dtype=torch.long)
    qt = q_types.to(device=logits.device, dtype=torch.long).clamp(0, 2)
    a = a_tbl[row_idx, qt]
    b = b_tbl[row_idx, qt]
    k_counts = opt_mask.to(dtype=torch.float32).sum(dim=-1).clamp(min=2.0)
    log_t = (a + b * torch.log(k_counts / 2.0)).clamp(-2.5, 2.5)
    temps = torch.exp(log_t).unsqueeze(-1)
    active = (a.abs() > 1e-9) | (b.abs() > 1e-9)
    scaled = logits.float() / torch.where(active.unsqueeze(-1), temps, torch.ones_like(temps))
    return scaled.to(dtype=logits.dtype)


def apply_eg2_type_calibrator(
    logits: torch.Tensor,
    q_types: torch.Tensor,
    opt_mask: torch.Tensor,
    cal_a: Sequence[float] | None,
    cal_b: Sequence[float] | None,
) -> torch.Tensor:
    """Apply 6-parameter log-cardinality temperature scaling matching Rust `apply_type_calibrator`."""
    if logits.numel() == 0:
        return logits
    a_list = _norm_cal3(cal_a)
    b_list = _norm_cal3(cal_b)
    if not any(abs(x) > 1e-9 for x in (*a_list, *b_list)):
        return logits
    bsz = int(logits.shape[0])
    return _apply_per_row_calibrator(logits, q_types, opt_mask, [a_list] * bsz, [b_list] * bsz)


def apply_eg2_modality_type_calibrator(
    logits: torch.Tensor,
    q_types: torch.Tensor,
    opt_mask: torch.Tensor,
    config: Any,
    modalities: Sequence[str] | None = None,
) -> torch.Tensor:
    """Apply modality-aware 6-parameter log-cardinality temperature scaling per batch row."""
    if logits.numel() == 0 or config is None:
        return logits
    bsz = int(logits.shape[0])
    row_mods = list(modalities) if modalities is not None else ["text"] * bsz
    if len(row_mods) != bsz:
        raise ValueError(f"Expected {bsz} modality labels matching logits batch size, got {len(row_mods)}")
    a_rows: list[list[float]] = []
    b_rows: list[list[float]] = []
    for mod in row_mods:
        ca, cb = resolve_eg2_modality_calibrator(config, mod)
        a_rows.append(ca)
        b_rows.append(cb)
    return _apply_per_row_calibrator(logits, q_types, opt_mask, a_rows, b_rows)


__all__ = [
    "DEFAULT_EG2_MODEL_ID",
    "EG2_DEFAULT_ADAPTER_ROLES",
    "EG2_LORA_ALL7_TARGETS",
    "EG2_LORA_ATTN_TARGETS",
    "EG2_LORA_MLP_TARGETS",
    "EG2_LORA_TARGET_PRESETS",
    "HerbEmbeddingGemma2",
    "HerbEmbeddingGemma2Config",
    "apply_eg2_modality_type_calibrator",
    "apply_eg2_type_calibrator",
    "infer_eg2_item_modality",
    "resolve_eg2_modality_calibrator",
    "attach_eg2_task_lora",
    "box_iou_and_giou",
    "build_eg2_param_groups",
    "clamp_valid_box",
    "compute_eg2_lora_footprint",
    "configure_trainable_arm",
    "export_eg2_task_lora_adapter",
    "extract_image_grid_shapes",
    "extract_spans_from_offsets",
    "load_eg2_task_lora_adapter",
    "merge_eg2_task_lora",
    "resolve_eg2_lora_targets",
    "find_image_content_spans",
    "format_eg2_prompt",
    "load_eg2_checkpoint",
    "move_model_inputs",
    "ordered_option_pairs",
    "prepare_eg2_box_input",
    "prepare_eg2_decision_batch",
    "save_eg2_checkpoint",
]
