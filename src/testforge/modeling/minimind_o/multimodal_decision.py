"""Multimodal `MiniMindOmniForDecisions` wrapper with ContextVar-gated Modality LoRA.

Zero `testforge.*` imports: works both inside `testforge.modeling.minimind_o` and
inside standalone exported Hugging Face directories via relative imports.

Key guarantees:
  1. Text-only inputs (`images=None, audio=None`) bypass media tokens and keep
     both `vision_lora` and `audio_lora` ContextVar gates inactive -> bit-identical
     `0.000000` max logit diff vs the text decision champion.
  2. Vision (`SiglipVisionModel` -> `MMVisionProjector` * `vision_out_scale`) and
     Audio (`KaldiWavFrontend` -> `SenseVoiceEncoderSmall` -> adaptive cap ->
     `MMAudioProjector` * `audio_out_scale`) inject modality blocks into the
     Prefix-Tree State prefix and activate thread-safe ContextVar LoRAs.
  3. Complete Herb API parity: `.choose()`, `.verify()`, `.score()`, `.decide()`,
     `.ask_many()`, `.decide_batch()`, plus differentiable `forward_tree_batch()`.
"""

from __future__ import annotations

import base64
import binascii
import contextlib
import io
import json
import math
import wave
from contextvars import ContextVar
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, Mapping, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import (
    AutoConfig,
    AutoTokenizer,
    PretrainedConfig,
    PreTrainedModel,
    SiglipVisionConfig,
    SiglipVisionModel,
)
from transformers.modeling_outputs import MultipleChoiceModelOutput

from .configuration_minimind_o import MiniMindOmniConfig
from .modeling_minimind_o import (
    MMAudioProjector,
    MMVisionProjector,
    MiniMindOmniThinkerModel,
    load_minimind_o_projectors,
)
from .sensevoice_pure import KaldiWavFrontend, SenseVoiceEncoderSmall, load_sensevoice_pure

try:
    from .hybrid_sab_head import PortableHybridSetAttentionHead
except ImportError:  # pragma: no cover - inside testforge package before export_hf
    import importlib as _importlib

    PortableHybridSetAttentionHead = _importlib.import_module(
        "..portable_hybrid_sab_head", package=__package__
    ).PortableHybridSetAttentionHead


# ---------------------------------------------------------------------------
# Thread-safe ContextVar LoRA Gates
# ---------------------------------------------------------------------------

_ACTIVE_VISION_LORA: ContextVar[bool | torch.Tensor] = ContextVar("minimind_o_vision_lora", default=False)
_ACTIVE_AUDIO_LORA: ContextVar[bool | torch.Tensor] = ContextVar("minimind_o_audio_lora", default=False)

_DEFAULT_LORA_TARGETS: tuple[str, ...] = (
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
)

TYPE_CHOICE = 0
TYPE_SCORE = 1
TYPE_NOUL = 2
_QT_TO_ID: dict[str, int] = {"choice": TYPE_CHOICE, "score": TYPE_SCORE, "noul": TYPE_NOUL}

BLOCK_PAD = 0
BLOCK_STATE = 1
BLOCK_QUESTION = 2
BLOCK_OPTION = 3


@contextlib.contextmanager
def modality_lora_context(
    *,
    vision: bool | torch.Tensor = False,
    audio: bool | torch.Tensor = False,
):
    """Thread-safe ContextVar guard activating `vision_lora` and/or `audio_lora`."""
    tok_v = _ACTIVE_VISION_LORA.set(vision)
    tok_a = _ACTIVE_AUDIO_LORA.set(audio)
    try:
        yield
    finally:
        _ACTIVE_AUDIO_LORA.reset(tok_a)
        _ACTIVE_VISION_LORA.reset(tok_v)


class ModalityLoRAAdapter(nn.Module):
    """FP32 LoRA adapter (`B @ A`) with Kaiming-A and zero-B initialization."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        rank: int = 16,
        alpha: float = 32.0,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.rank = int(rank)
        self.alpha = float(alpha)
        self.scaling = float(alpha) / float(max(1, self.rank))
        self.lora_A = nn.Parameter(torch.empty((self.rank, int(in_features)), dtype=torch.float32))
        self.lora_B = nn.Parameter(torch.zeros((int(out_features), self.rank), dtype=torch.float32))
        self.dropout = nn.Dropout(p=float(dropout)) if float(dropout) > 0.0 else nn.Identity()
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        with torch.autocast(device_type=x.device.type, enabled=False):
            xf = self.dropout(x.float())
            h = F.linear(xf, self.lora_A.float())
            return F.linear(h, self.lora_B.float()) * self.scaling


class DualModalityLoRALinear(nn.Module):
    """Drop-in replacement for `nn.Linear` keeping base `weight`/`bias` names intact."""

    def __init__(
        self,
        base_linear: nn.Linear,
        *,
        rank: int = 16,
        alpha: float = 32.0,
        dropout: float = 0.0,
        enable_vision: bool = True,
        enable_audio: bool = True,
    ) -> None:
        super().__init__()
        self.in_features = int(base_linear.in_features)
        self.out_features = int(base_linear.out_features)
        self.weight = base_linear.weight
        self.bias = base_linear.bias
        self.vision_lora: ModalityLoRAAdapter | None = (
            ModalityLoRAAdapter(self.in_features, self.out_features, rank=rank, alpha=alpha, dropout=dropout)
            if enable_vision
            else None
        )
        self.audio_lora: ModalityLoRAAdapter | None = (
            ModalityLoRAAdapter(self.in_features, self.out_features, rank=rank, alpha=alpha, dropout=dropout)
            if enable_audio
            else None
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = F.linear(x, self.weight, self.bias)
        v_gate = _ACTIVE_VISION_LORA.get()
        a_gate = _ACTIVE_AUDIO_LORA.get()
        if v_gate is False and a_gate is False:
            return out

        if self.vision_lora is not None:
            if isinstance(v_gate, torch.Tensor):
                vm = v_gate.to(device=out.device, dtype=out.dtype).view(-1, *([1] * (out.ndim - 1)))
                out = out + self.vision_lora(x).to(dtype=out.dtype) * vm
            elif v_gate:
                out = out + self.vision_lora(x).to(dtype=out.dtype)

        if self.audio_lora is not None:
            if isinstance(a_gate, torch.Tensor):
                am = a_gate.to(device=out.device, dtype=out.dtype).view(-1, *([1] * (out.ndim - 1)))
                out = out + self.audio_lora(x).to(dtype=out.dtype) * am
            elif a_gate:
                out = out + self.audio_lora(x).to(dtype=out.dtype)

        return out


# ---------------------------------------------------------------------------
# Self-Contained Prefix-Tree Sequence, Rendering & Calibration Utilities
# ---------------------------------------------------------------------------

@dataclass
class _PackedTree:
    input_ids: np.ndarray
    logical_pos: np.ndarray
    block_kind: np.ndarray
    qix: np.ndarray
    oix: np.ndarray
    doc_id: np.ndarray
    question_spans: list[tuple[int, int]]
    option_spans: list[list[tuple[int, int]]]
    unpadded_len: int


def _truncate_head_tail(tokens: Sequence[int], max_tokens: int, head_frac: float = 0.65) -> list[int]:
    n = len(tokens)
    if max_tokens <= 0:
        return []
    if n <= max_tokens:
        return list(tokens)
    head_len = max(1, int(round(max_tokens * head_frac)))
    tail_len = max(0, max_tokens - head_len)
    head = list(tokens[:head_len])
    tail = list(tokens[n - tail_len :]) if tail_len > 0 else []
    return head + tail


def _build_prefix_tree(
    state_ids: Sequence[int],
    question_ids_list: Sequence[Sequence[int]],
    option_ids_nested: Sequence[Sequence[Sequence[int]]],
    *,
    max_seq_len: int = 4096,
    pad_token_id: int = 0,
    pad_multiple: int = 64,
    sep_token_id: int | None = None,
    media_prefix_ids: Sequence[int] = (),
    bos_token_id: int | None = None,
) -> tuple[_PackedTree, bool, int]:
    """Builds `state_first` Prefix-Tree tensors while never truncating `media_prefix_ids`."""
    sep = [int(sep_token_id)] if sep_token_id is not None else []
    bos = [int(bos_token_id)] if bos_token_id is not None else []
    media = list(media_prefix_ids)

    qo_budget = 0
    for q_ids, opts in zip(question_ids_list, option_ids_nested):
        qo_budget += len(sep) + len(q_ids)
        for o_ids in opts:
            qo_budget += len(sep) + len(o_ids)

    fixed_budget = len(bos) + len(media) + qo_budget
    if fixed_budget > max_seq_len:
        raise ValueError(
            f"Media + question + options ({fixed_budget} tokens) exceed max_seq_len={max_seq_len}."
        )
    max_text_state = max(0, max_seq_len - fixed_budget)
    dropped = max(0, len(state_ids) - max_text_state)
    trimmed_text = _truncate_head_tail(state_ids, max_text_state)
    full_state = bos + media + trimmed_text

    in_ids: list[int] = list(full_state)
    lpos: list[int] = list(range(len(full_state)))
    bkind: list[int] = [BLOCK_STATE] * len(full_state)
    qix_l: list[int] = [-1] * len(full_state)
    oix_l: list[int] = [-1] * len(full_state)
    q_spans: list[tuple[int, int]] = []
    opt_spans: list[list[tuple[int, int]]] = []

    state_len = len(full_state)
    for qi, (q_toks, opts) in enumerate(zip(question_ids_list, option_ids_nested)):
        q_block = sep + list(q_toks)
        q_start = len(in_ids)
        in_ids.extend(q_block)
        lpos.extend(range(state_len, state_len + len(q_block)))
        bkind.extend([BLOCK_QUESTION] * len(q_block))
        qix_l.extend([qi] * len(q_block))
        oix_l.extend([-1] * len(q_block))
        q_spans.append((q_start + len(sep), len(in_ids)))

        opt_base = state_len + len(q_block)
        this_opts: list[tuple[int, int]] = []
        for oi, o_toks in enumerate(opts):
            o_block = sep + list(o_toks)
            o_start = len(in_ids)
            in_ids.extend(o_block)
            lpos.extend(range(opt_base, opt_base + len(o_block)))
            bkind.extend([BLOCK_OPTION] * len(o_block))
            qix_l.extend([qi] * len(o_block))
            oix_l.extend([oi] * len(o_block))
            this_opts.append((o_start + len(sep), len(in_ids)))
        opt_spans.append(this_opts)

    unpadded = len(in_ids)
    pad_len = 0
    if pad_multiple > 1 and unpadded % pad_multiple != 0:
        pad_len = min(max_seq_len - unpadded, pad_multiple - (unpadded % pad_multiple))
    if pad_len > 0:
        in_ids.extend([int(pad_token_id)] * pad_len)
        lpos.extend([0] * pad_len)
        bkind.extend([BLOCK_PAD] * pad_len)
        qix_l.extend([-1] * pad_len)
        oix_l.extend([-1] * pad_len)

    doc_ids = [0 if k != BLOCK_PAD else -1 for k in bkind]
    seq = _PackedTree(
        input_ids=np.asarray(in_ids, dtype=np.int64),
        logical_pos=np.asarray(lpos, dtype=np.int64),
        block_kind=np.asarray(bkind, dtype=np.int8),
        qix=np.asarray(qix_l, dtype=np.int32),
        oix=np.asarray(oix_l, dtype=np.int32),
        doc_id=np.asarray(doc_ids, dtype=np.int32),
        question_spans=q_spans,
        option_spans=opt_spans,
        unpadded_len=unpadded,
    )
    return seq, (dropped > 0), dropped


def _build_dense_tree_mask_np(
    seq: _PackedTree,
    *,
    is_causal: bool = True,
    allow_state_to_single_q: bool = False,
) -> np.ndarray:
    bk_q = seq.block_kind[:, None]
    bk_k = seq.block_kind[None, :]
    qix_q = seq.qix[:, None]
    qix_k = seq.qix[None, :]
    oix_q = seq.oix[:, None]
    oix_k = seq.oix[None, :]
    doc_q = seq.doc_id[:, None]
    doc_k = seq.doc_id[None, :]
    lpos_q = seq.logical_pos[:, None]
    lpos_k = seq.logical_pos[None, :]

    valid = (bk_q != BLOCK_PAD) & (bk_k != BLOCK_PAD) & (doc_q == doc_k)
    state_vis = (bk_q == BLOCK_STATE) & (bk_k == BLOCK_STATE)
    if allow_state_to_single_q and len(seq.question_spans) == 1:
        state_vis = state_vis | ((bk_q == BLOCK_STATE) & (bk_k == BLOCK_QUESTION))
    q_vis = (bk_q == BLOCK_QUESTION) & (
        (bk_k == BLOCK_STATE) | ((bk_k == BLOCK_QUESTION) & (qix_q == qix_k))
    )
    o_vis = (bk_q == BLOCK_OPTION) & (
        (bk_k == BLOCK_STATE)
        | ((bk_k == BLOCK_QUESTION) & (qix_q == qix_k))
        | ((bk_k == BLOCK_OPTION) & (qix_q == qix_k) & (oix_q == oix_k))
    )
    mask = valid & (state_vis | q_vis | o_vis)
    if is_causal:
        mask = mask & (lpos_k <= lpos_q)
    return mask


def _clef_render(value: Any) -> str:
    if isinstance(value, str):
        return value
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), sort_keys=True)


def _clef_parsed_state(state: Any, *, parse_json_state: bool = True) -> Any:
    if not parse_json_state or not isinstance(state, str):
        return state
    stripped = state.strip()
    if stripped.startswith(("{", "[", '"')):
        try:
            return json.loads(stripped)
        except json.JSONDecodeError:
            return state
    return state


def _option_orders(n: int, k: int) -> list[list[int]]:
    given = list(range(n))
    rotated = given[n // 2 :] + given[: n // 2]
    out: list[list[int]] = []
    for perm in (given, given[::-1], rotated, rotated[::-1])[: max(1, int(k))]:
        if perm not in out:
            out.append(perm)
    return out


# ---------------------------------------------------------------------------
# Media Preprocessing (Pure PIL/Torch Images, Pure Torch/Wave/SF Audio)
# ---------------------------------------------------------------------------

def preprocess_image_tensor(
    image: Any,
    *,
    image_size: int = 256,
) -> torch.Tensor:
    """Converts PIL / bytes / path / numpy / Tensor into normalized `[3, H, W]` SigLIP tensor."""
    if isinstance(image, torch.Tensor):
        t = image.detach().float()
        if t.ndim == 4 and t.shape[0] == 1:
            t = t.squeeze(0)
        if t.ndim == 3 and t.shape[0] not in (1, 3, 4) and t.shape[-1] in (1, 3, 4):
            t = t.permute(2, 0, 1)
        if t.shape[0] == 1:
            t = t.repeat(3, 1, 1)
        elif t.shape[0] == 4:
            t = t[:3]
        if t.max().item() > 1.5 or t.min().item() >= 0.0 and t.max().item() > 1.0:
            t = t / 255.0
        if t.shape[1] != image_size or t.shape[2] != image_size:
            t = F.interpolate(
                t.unsqueeze(0), size=(image_size, image_size), mode="bicubic", align_corners=False
            ).squeeze(0)
        # If tensor looks like [0, 1], rescale to [-1, 1]; if already [-1, 1], normalize safely
        if t.min().item() >= 0.0:
            t = (t - 0.5) / 0.5
        return t.contiguous().float()

    if isinstance(image, np.ndarray):
        arr = image
        if arr.ndim == 4 and arr.shape[0] == 1:
            arr = arr[0]
        if arr.ndim == 2:
            arr = np.stack([arr, arr, arr], axis=-1)
        if arr.ndim == 3 and arr.shape[0] in (1, 3, 4) and arr.shape[-1] not in (1, 3, 4):
            arr = np.transpose(arr, (1, 2, 0))
        if arr.shape[-1] == 1:
            arr = np.repeat(arr, 3, axis=-1)
        elif arr.shape[-1] == 4:
            arr = arr[..., :3]
        if arr.dtype != np.uint8:
            max_v = float(np.max(arr)) if arr.size else 1.0
            if max_v <= 1.0 and float(np.min(arr)) >= 0.0:
                arr = np.clip(arr * 255.0, 0.0, 255.0).astype(np.uint8)
            elif float(np.min(arr)) < 0.0:
                t = torch.from_numpy(np.transpose(arr, (2, 0, 1)).copy()).float()
                if t.shape[1] != image_size or t.shape[2] != image_size:
                    t = F.interpolate(
                        t.unsqueeze(0), size=(image_size, image_size), mode="bicubic", align_corners=False
                    ).squeeze(0)
                return t.contiguous()
            else:
                arr = np.clip(arr, 0.0, 255.0).astype(np.uint8)
        try:
            import importlib as _il

            Image = _il.import_module("PIL.Image")
            pil_img = Image.fromarray(arr, mode="RGB")
        except ImportError:
            t = torch.from_numpy(np.transpose(arr, (2, 0, 1)).copy()).float() / 255.0
            if t.shape[1] != image_size or t.shape[2] != image_size:
                t = F.interpolate(
                    t.unsqueeze(0), size=(image_size, image_size), mode="bicubic", align_corners=False
                ).squeeze(0)
            return ((t - 0.5) / 0.5).contiguous()
    else:
        import importlib as _il

        Image = _il.import_module("PIL.Image")

        if isinstance(image, Image.Image):
            pil_img = image.convert("RGB")
        elif isinstance(image, (bytes, bytearray)):
            pil_img = Image.open(io.BytesIO(bytes(image))).convert("RGB")
        elif isinstance(image, Path):
            pil_img = Image.open(image).convert("RGB")
        elif isinstance(image, str):
            p = Path(image)
            if p.is_file():
                pil_img = Image.open(p).convert("RGB")
            else:
                raw_s = image.strip()
                if raw_s.lower().startswith("data:") and "," in raw_s:
                    raw_s = raw_s.split(",", 1)[1]
                try:
                    decoded = base64.b64decode("".join(raw_s.split()), validate=True)
                except (binascii.Error, ValueError) as exc:
                    raise ValueError(f"Image string is neither an existing file path nor valid base64: {exc}") from exc
                pil_img = Image.open(io.BytesIO(decoded)).convert("RGB")
        else:
            raise TypeError(f"Unsupported image input type: {type(image).__name__}")

    resample = getattr(getattr(type(pil_img), "Resampling", None), "BICUBIC", None)
    if resample is None:
        resample = getattr(getattr(Image, "Resampling", Image), "BICUBIC", 3)
    if pil_img.size != (image_size, image_size):
        pil_img = pil_img.resize((image_size, image_size), resample=resample)
    np_img = np.asarray(pil_img, dtype=np.float32) * (1.0 / 255.0)
    np_img = (np_img - 0.5) / 0.5
    return torch.from_numpy(np.transpose(np_img, (2, 0, 1)).copy()).float()


def _decode_audio_bytes_pure(raw: bytes) -> tuple[torch.Tensor, int]:
    if not raw:
        raise ValueError("Empty audio bytes.")
    try:
        import soundfile as sf  # type: ignore

        wav, sr = sf.read(io.BytesIO(raw), dtype="float32", always_2d=False)
        arr = np.asarray(wav, dtype=np.float32)
        if arr.ndim > 1:
            arr = arr.mean(axis=-1)
        if arr.size == 0:
            raise ValueError("Decoded empty audio stream.")
        return torch.from_numpy(np.ascontiguousarray(arr, dtype=np.float32)), int(sr)
    except ImportError:
        pass

    with wave.open(io.BytesIO(raw), "rb") as wf:
        sr = int(wf.getframerate())
        n_ch = int(wf.getnchannels())
        sw = int(wf.getsampwidth())
        frames = wf.readframes(wf.getnframes())
    if sr <= 0 or n_ch <= 0 or not frames:
        raise ValueError("Empty or malformed WAV payload.")
    if sw == 1:
        arr = (np.frombuffer(frames, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
    elif sw == 2:
        arr = np.frombuffer(frames, dtype=np.int16).astype(np.float32) / 32768.0
    elif sw == 4:
        arr = np.frombuffer(frames, dtype=np.int32).astype(np.float32) / 2147483648.0
    else:
        raise ValueError(f"Unsupported WAV sample width: {sw}")
    if n_ch > 1:
        arr = arr.reshape(-1, n_ch).mean(axis=-1)
    return torch.from_numpy(np.ascontiguousarray(arr, dtype=np.float32)), sr


def preprocess_audio_input(audio: Any, *, default_sr: int = 16000) -> tuple[torch.Tensor, int]:
    """Normalizes `(wav, sr)`, `{'array', 'sampling_rate'}`, bytes, path, numpy, or Tensor -> `(1D float32 Tensor, sr)`."""
    if isinstance(audio, tuple) and len(audio) == 2:
        wav, sr = audio
        w_t = wav.detach().float() if isinstance(wav, torch.Tensor) else torch.as_tensor(np.asarray(wav, dtype=np.float32))
        if w_t.ndim > 1:
            w_t = w_t.mean(dim=-1 if w_t.shape[-1] <= 8 else 0)
        return w_t.reshape(-1).float(), int(sr)
    if isinstance(audio, Mapping):
        if audio.get("array") is not None:
            arr = np.asarray(audio["array"], dtype=np.float32)
            if arr.ndim > 1:
                arr = arr.mean(axis=-1)
            sr = int(audio.get("sampling_rate") or default_sr)
            return torch.from_numpy(np.ascontiguousarray(arr, dtype=np.float32)), sr
        if audio.get("bytes") is not None:
            return _decode_audio_bytes_pure(bytes(audio["bytes"]))
        for k in ("data_base64", "base64", "b64"):
            if audio.get(k) is not None:
                return _decode_audio_bytes_pure(base64.b64decode("".join(str(audio[k]).split()), validate=True))
        if audio.get("path") is not None:
            return _decode_audio_bytes_pure(Path(str(audio["path"])).read_bytes())
        raise ValueError(f"Unsupported audio mapping keys: {sorted(audio.keys())}")
    if isinstance(audio, (bytes, bytearray)):
        return _decode_audio_bytes_pure(bytes(audio))
    if isinstance(audio, Path):
        return _decode_audio_bytes_pure(audio.read_bytes())
    if isinstance(audio, str):
        p = Path(audio)
        if p.is_file():
            return _decode_audio_bytes_pure(p.read_bytes())
        raw_s = audio.strip()
        if raw_s.lower().startswith("data:") and "," in raw_s:
            raw_s = raw_s.split(",", 1)[1]
        return _decode_audio_bytes_pure(base64.b64decode("".join(raw_s.split()), validate=True))
    if isinstance(audio, torch.Tensor):
        w_t = audio.detach().float()
        if w_t.ndim > 1:
            w_t = w_t.mean(dim=-1 if w_t.shape[-1] <= 8 else 0)
        return w_t.reshape(-1).float(), int(default_sr)
    if isinstance(audio, np.ndarray):
        arr = np.asarray(audio, dtype=np.float32)
        if arr.ndim > 1:
            arr = arr.mean(axis=-1)
        return torch.from_numpy(np.ascontiguousarray(arr, dtype=np.float32)), int(default_sr)
    raise TypeError(f"Unsupported audio input type: {type(audio).__name__}")


def _unwrap_media_list(items: Any) -> list[Any]:
    if items is None:
        return []
    if isinstance(items, (list, tuple)):
        # Distinguish (wav, sr) tuple from list of audio inputs
        if (
            len(items) == 2
            and isinstance(items, tuple)
            and isinstance(items[1], (int, float))
            and not isinstance(items[1], bool)
            and not isinstance(items[0], (str, bytes, Path, Mapping))
        ):
            return [items]
        return list(items)
    return [items]


# ---------------------------------------------------------------------------
# MiniMindOmniDecisionConfig
# ---------------------------------------------------------------------------

def _default_siglip_vision_dict() -> dict[str, Any]:
    return {
        "model_type": "siglip_vision_model",
        "hidden_size": 768,
        "intermediate_size": 3072,
        "num_hidden_layers": 12,
        "num_attention_heads": 12,
        "num_channels": 3,
        "image_size": 256,
        "patch_size": 32,
        "hidden_act": "gelu_pytorch_tanh",
        "layer_norm_eps": 1e-6,
    }


def _default_sensevoice_audio_dict() -> dict[str, Any]:
    return {
        "input_size": 560,
        "output_size": 512,
        "attention_heads": 4,
        "linear_units": 2048,
        "num_blocks": 50,
        "tp_blocks": 20,
        "kernel_size": 11,
        "sanm_shfit": 0,
        "normalize_before": True,
        "fs": 16000,
        "window": "hamming",
        "n_mels": 80,
        "frame_length_ms": 25.0,
        "frame_shift_ms": 10.0,
        "lfr_m": 7,
        "lfr_n": 6,
        "max_audio_frames": 256,
    }


class MiniMindOmniDecisionConfig(PretrainedConfig):
    """Hugging Face configuration for multimodal `MiniMindOmniForDecisions`."""

    model_type = "minimind-o-decision"

    def __init__(
        self,
        text_config: dict[str, Any] | MiniMindOmniConfig | None = None,
        vision_config: dict[str, Any] | SiglipVisionConfig | None = None,
        audio_config: dict[str, Any] | None = None,
        has_vision: bool = True,
        has_audio: bool = True,
        vision_start_token_id: int = 9,
        vision_end_token_id: int = 10,
        image_pad_token_id: int = 12,
        audio_start_token_id: int = 14,
        audio_end_token_id: int = 15,
        audio_pad_token_id: int = 16,
        head_width: int = 384,
        sab_heads: int = 6,
        sab_ffn: int = 768,
        scalar_mix_stride: int = 1,
        use_scalar_mix: bool = True,
        per_type_scalar_mix: bool = True,
        lora_rank: int = 16,
        lora_alpha: float = 32.0,
        lora_dropout: float = 0.0,
        lora_target_modules: Sequence[str] | None = None,
        sequence: str | None = None,
        layout: str = "state_first",
        render_format: str = "lean_start",
        allow_state_to_single_q: bool = False,
        max_seq_len: int = 4096,
        pad_multiple: int = 64,
        cal_a: Sequence[float] | None = None,
        cal_b: Sequence[float] | None = None,
        vision_cal_a: Sequence[float] | None = None,
        vision_cal_b: Sequence[float] | None = None,
        audio_cal_a: Sequence[float] | None = None,
        audio_cal_b: Sequence[float] | None = None,
        omni_cal_a: Sequence[float] | None = None,
        omni_cal_b: Sequence[float] | None = None,
        **kwargs: Any,
    ) -> None:
        if isinstance(text_config, MiniMindOmniConfig):
            t_dict = text_config.to_dict()
        elif isinstance(text_config, Mapping):
            t_dict = dict(text_config)
        else:
            t_dict = MiniMindOmniConfig().to_dict()
        # Drop any nested auto_map inside sub-config
        t_dict.pop("auto_map", None)

        if isinstance(vision_config, SiglipVisionConfig):
            v_dict = vision_config.to_dict()
        elif isinstance(vision_config, Mapping):
            v_dict = dict(vision_config)
        else:
            v_dict = _default_siglip_vision_dict()

        a_dict = _default_sensevoice_audio_dict()
        if isinstance(audio_config, Mapping):
            a_dict.update(audio_config)

        self.text_config = t_dict
        self.vision_config = v_dict
        self.audio_config = a_dict
        self.has_vision = bool(has_vision)
        self.has_audio = bool(has_audio)

        self.vision_start_token_id = int(vision_start_token_id)
        self.vision_end_token_id = int(vision_end_token_id)
        self.image_pad_token_id = int(image_pad_token_id)
        self.audio_start_token_id = int(audio_start_token_id)
        self.audio_end_token_id = int(audio_end_token_id)
        self.audio_pad_token_id = int(audio_pad_token_id)

        self.head_width = int(head_width)
        self.sab_heads = int(sab_heads)
        self.sab_ffn = int(sab_ffn)
        self.scalar_mix_stride = int(scalar_mix_stride)
        self.use_scalar_mix = bool(use_scalar_mix)
        self.per_type_scalar_mix = bool(per_type_scalar_mix)

        self.lora_rank = int(lora_rank)
        self.lora_alpha = float(lora_alpha)
        self.lora_dropout = float(lora_dropout)
        self.lora_target_modules = list(lora_target_modules) if lora_target_modules is not None else list(_DEFAULT_LORA_TARGETS)

        is_bidir = bool(self.text_config.get("use_bidirectional_attention", False))
        self.sequence = str(sequence) if sequence is not None else ("tree" if is_bidir else "tree_causal")
        self.layout = str(layout)
        self.render_format = str(render_format)
        self.allow_state_to_single_q = bool(allow_state_to_single_q)
        self.max_seq_len = int(max_seq_len)
        self.pad_multiple = int(pad_multiple)

        self.cal_a = [float(x) for x in (cal_a if cal_a is not None else [0.0, 0.0, 0.0])]
        self.cal_b = [float(x) for x in (cal_b if cal_b is not None else [0.0, 0.0, 0.0])]
        self.vision_cal_a = [float(x) for x in (vision_cal_a if vision_cal_a is not None else [0.0, 0.0, 0.0])]
        self.vision_cal_b = [float(x) for x in (vision_cal_b if vision_cal_b is not None else [0.0, 0.0, 0.0])]
        self.audio_cal_a = [float(x) for x in (audio_cal_a if audio_cal_a is not None else [0.0, 0.0, 0.0])]
        self.audio_cal_b = [float(x) for x in (audio_cal_b if audio_cal_b is not None else [0.0, 0.0, 0.0])]
        self.omni_cal_a = [float(x) for x in (omni_cal_a if omni_cal_a is not None else [0.0, 0.0, 0.0])]
        self.omni_cal_b = [float(x) for x in (omni_cal_b if omni_cal_b is not None else [0.0, 0.0, 0.0])]

        self.hidden_size = int(self.text_config.get("hidden_size", 768))
        self.num_hidden_layers = int(self.text_config.get("num_hidden_layers", 8))
        self.vocab_size = int(self.text_config.get("vocab_size", 6400))
        self.max_position_embeddings = int(self.text_config.get("max_position_embeddings", 32768))

        kwargs.pop("tie_word_embeddings", None)
        bos_id = kwargs.pop("bos_token_id", self.text_config.get("bos_token_id", 1))
        eos_id = kwargs.pop("eos_token_id", self.text_config.get("eos_token_id", 2))
        pad_id = kwargs.pop("pad_token_id", self.text_config.get("pad_token_id", 0))
        super().__init__(
            bos_token_id=bos_id,
            eos_token_id=eos_id,
            pad_token_id=pad_id,
            tie_word_embeddings=False,
            **kwargs,
        )

    def get_text_config(self, decoder: bool = False) -> MiniMindOmniConfig:  # type: ignore[override]
        del decoder
        return MiniMindOmniConfig(**self.text_config)


# ---------------------------------------------------------------------------
# MiniMindOmniForDecisions
# ---------------------------------------------------------------------------

class MiniMindOmniForDecisions(PreTrainedModel):
    """
    Multimodal typed-decision model over `MiniMindOmniThinkerModel` +
    `PortableHybridSetAttentionHead` + frozen `SiglipVisionModel` + frozen
    pure-PyTorch `SenseVoiceEncoderSmall` + ContextVar-gated Modality LoRAs.
    """

    config_class = MiniMindOmniDecisionConfig
    base_model_prefix = "backbone"
    supports_gradient_checkpointing = True
    _no_split_modules = ["MiniMindBlock", "SiglipEncoderLayer", "EncoderLayerSANM"]

    def __init__(self, config: MiniMindOmniDecisionConfig) -> None:
        super().__init__(config)
        self.config = config
        text_cfg = config.get_text_config()
        self.backbone = MiniMindOmniThinkerModel(text_cfg)

        if config.lora_rank > 0:
            self._install_modality_lora(
                rank=config.lora_rank,
                alpha=config.lora_alpha,
                dropout=config.lora_dropout,
                target_modules=config.lora_target_modules,
                enable_vision=config.has_vision,
                enable_audio=config.has_audio,
            )

        self.head = PortableHybridSetAttentionHead(
            hidden_size=int(text_cfg.hidden_size),
            num_layers=int(text_cfg.num_hidden_layers),
            width=int(config.head_width),
            sab_heads=int(config.sab_heads),
            sab_ffn=int(config.sab_ffn),
            scalar_mix_stride=int(config.scalar_mix_stride),
            use_scalar_mix=bool(config.use_scalar_mix),
            per_type_scalar_mix=bool(config.per_type_scalar_mix),
        )

        if config.has_vision:
            vis_cfg = SiglipVisionConfig(**config.vision_config)
            self.vision_encoder: SiglipVisionModel | None = SiglipVisionModel(vis_cfg)
            self.vision_proj: MMVisionProjector | None = MMVisionProjector(
                in_dim=int(vis_cfg.hidden_size),
                out_dim=int(text_cfg.hidden_size),
            )
            self.vision_out_scale: nn.Parameter | None = nn.Parameter(torch.tensor(1.0, dtype=torch.float32))
        else:
            self.vision_encoder = None
            self.vision_proj = None
            self.vision_out_scale = None

        if config.has_audio:
            ac = config.audio_config
            self.audio_frontend: KaldiWavFrontend | None = KaldiWavFrontend(
                fs=int(ac.get("fs", 16000)),
                window=str(ac.get("window", "hamming")),
                n_mels=int(ac.get("n_mels", 80)),
                frame_length_ms=float(ac.get("frame_length_ms", 25.0)),
                frame_shift_ms=float(ac.get("frame_shift_ms", 10.0)),
                lfr_m=int(ac.get("lfr_m", 7)),
                lfr_n=int(ac.get("lfr_n", 6)),
            )
            self.audio_encoder: SenseVoiceEncoderSmall | None = SenseVoiceEncoderSmall(
                input_size=int(ac.get("input_size", 560)),
                output_size=int(ac.get("output_size", 512)),
                attention_heads=int(ac.get("attention_heads", 4)),
                linear_units=int(ac.get("linear_units", 2048)),
                num_blocks=int(ac.get("num_blocks", 50)),
                tp_blocks=int(ac.get("tp_blocks", 20)),
                normalize_before=bool(ac.get("normalize_before", True)),
                kernel_size=int(ac.get("kernel_size", 11)),
                sanm_shfit=int(ac.get("sanm_shfit", 0)),
            )
            self.audio_proj: MMAudioProjector | None = MMAudioProjector(
                in_dim=int(ac.get("output_size", 512)),
                out_dim=int(text_cfg.hidden_size),
            )
            self.audio_out_scale: nn.Parameter | None = nn.Parameter(torch.tensor(1.0, dtype=torch.float32))
        else:
            self.audio_frontend = None
            self.audio_encoder = None
            self.audio_proj = None
            self.audio_out_scale = None

        self.tokenizer: Any = None
        self.max_position_window: int = int(config.max_seq_len)
        self.post_init()

    def _init_weights(self, module: nn.Module) -> None:
        del module
        return

    def _install_modality_lora(
        self,
        *,
        rank: int,
        alpha: float,
        dropout: float,
        target_modules: Sequence[str],
        enable_vision: bool,
        enable_audio: bool,
    ) -> None:
        targets = set(target_modules)
        for layer in self.backbone.layers:
            for parent in (layer.self_attn, layer.mlp):
                for name in list(vars(parent).get("_modules", {}).keys()):
                    if name not in targets:
                        continue
                    child = getattr(parent, name)
                    if isinstance(child, nn.Linear) and not isinstance(child, DualModalityLoRALinear):
                        setattr(
                            parent,
                            name,
                            DualModalityLoRALinear(
                                child,
                                rank=rank,
                                alpha=alpha,
                                dropout=dropout,
                                enable_vision=enable_vision,
                                enable_audio=enable_audio,
                            ),
                        )

    def freeze_for_multimodal_training(self, *, freeze_projectors: bool = False) -> None:
        """Freezes text backbone, head, and frozen media encoders; keeps modality adapters trainable."""
        for p in self.parameters():
            p.requires_grad_(False)

        if self.vision_encoder is not None:
            self.vision_encoder.eval()
        if self.audio_encoder is not None:
            self.audio_encoder.eval()

        if not freeze_projectors:
            if self.vision_proj is not None:
                for p in self.vision_proj.parameters():
                    p.requires_grad_(True)
            if self.audio_proj is not None:
                for p in self.audio_proj.parameters():
                    p.requires_grad_(True)

        if self.vision_out_scale is not None:
            self.vision_out_scale.requires_grad_(True)
        if self.audio_out_scale is not None:
            self.audio_out_scale.requires_grad_(True)

        for mod in self.backbone.modules():
            if isinstance(mod, DualModalityLoRALinear):
                if mod.vision_lora is not None:
                    for p in mod.vision_lora.parameters():
                        p.requires_grad_(True)
                if mod.audio_lora is not None:
                    for p in mod.audio_lora.parameters():
                        p.requires_grad_(True)

    def enable_gradient_checkpointing(self, enabled: bool = True) -> None:
        if enabled and hasattr(self.backbone, "gradient_checkpointing_enable"):
            self.backbone.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        elif not enabled and hasattr(self.backbone, "gradient_checkpointing_disable"):
            self.backbone.gradient_checkpointing_disable()

    @classmethod
    def from_pretrained(cls, pretrained_model_name_or_path: str | Path, *model_args: Any, **kwargs: Any):
        # Accept Herb endpoint kwargs gracefully without failing transformers from_pretrained
        max_seq_len = kwargs.pop("max_seq_len", None)
        kwargs.pop("on_overflow", None)
        kwargs.pop("quantize", None)
        kwargs.pop("quantize_compute", None)
        model = super().from_pretrained(pretrained_model_name_or_path, *model_args, **kwargs)
        if max_seq_len is not None:
            model.config.max_seq_len = int(max_seq_len)
            model.max_position_window = int(max_seq_len)
        root = Path(str(pretrained_model_name_or_path))
        if model.tokenizer is None and root.is_dir() and (root / "tokenizer.json").is_file():
            try:
                from transformers import PreTrainedTokenizerFast

                model.tokenizer = PreTrainedTokenizerFast.from_pretrained(str(root))
            except Exception:
                model.tokenizer = AutoTokenizer.from_pretrained(str(root), trust_remote_code=True)
        return model

    @classmethod
    def from_text_champion(
        cls,
        text_ckpt_dir: str | Path,
        minimind_3o_dir: str | Path,
        siglip_dir: str | Path | None = None,
        sensevoice_dir: str | Path | None = None,
        *,
        lora_rank: int = 16,
        lora_alpha: float = 32.0,
        lora_dropout: float = 0.0,
        max_audio_frames: int = 256,
        head_width: int | None = None,
        sab_heads: int | None = None,
        sab_ffn: int | None = None,
        torch_dtype: torch.dtype = torch.float32,
    ) -> "MiniMindOmniForDecisions":
        """Builds a multimodal `MiniMindOmniForDecisions` from a trained text champion checkpoint."""
        ckpt_path = Path(text_ckpt_dir)
        cfg_file = ckpt_path / "config.json"
        raw_cfg = json.loads(cfg_file.read_text(encoding="utf-8")) if cfg_file.is_file() else {}
        raw_cfg.pop("auto_map", None)
        text_cfg = MiniMindOmniConfig(**raw_cfg) if raw_cfg else MiniMindOmniConfig()

        dc_file = ckpt_path / "decision_config.json"
        dc = json.loads(dc_file.read_text(encoding="utf-8")) if dc_file.is_file() else {}
        jh_file = ckpt_path / "joint_head_config.json"
        jh = json.loads(jh_file.read_text(encoding="utf-8")) if jh_file.is_file() else {}

        vis_proj, aud_proj = load_minimind_o_projectors(minimind_3o_dir, config=text_cfg, torch_dtype=torch.float32)

        if siglip_dir is not None and Path(siglip_dir).is_dir():
            vis_cfg_obj = SiglipVisionConfig.from_pretrained(str(siglip_dir), local_files_only=True)
            vis_cfg_dict = vis_cfg_obj.to_dict()
        else:
            vis_cfg_dict = _default_siglip_vision_dict()
            vis_dim = int(vis_proj.mlp[0].weight.shape[0])
            vis_cfg_dict["hidden_size"] = vis_dim
            if vis_dim % int(vis_cfg_dict["num_attention_heads"]) != 0:
                vis_cfg_dict["num_attention_heads"] = next(h for h in (8, 4, 2, 1) if vis_dim % h == 0)

        audio_cfg_dict = _default_sensevoice_audio_dict()
        audio_cfg_dict["max_audio_frames"] = int(max_audio_frames)
        aud_dim = int(aud_proj.mlp[0].weight.shape[0])
        audio_cfg_dict["output_size"] = aud_dim
        if sensevoice_dir is not None and (Path(sensevoice_dir) / "config.yaml").is_file():
            from .sensevoice_pure import _parse_simple_yaml

            sv_yaml = _parse_simple_yaml((Path(sensevoice_dir) / "config.yaml").read_text(encoding="utf-8"))
            enc_c = sv_yaml.get("encoder_conf") if isinstance(sv_yaml.get("encoder_conf"), Mapping) else {}
            front_c = sv_yaml.get("frontend_conf") if isinstance(sv_yaml.get("frontend_conf"), Mapping) else {}
            for k in ("output_size", "attention_heads", "linear_units", "num_blocks", "tp_blocks", "kernel_size", "sanm_shfit", "normalize_before"):
                if k in enc_c:
                    audio_cfg_dict[k] = enc_c[k]
            for k in ("fs", "window", "n_mels", "lfr_m", "lfr_n"):
                if k in front_c:
                    audio_cfg_dict[k] = front_c[k]
            if "frame_length" in front_c:
                audio_cfg_dict["frame_length_ms"] = float(front_c["frame_length"])
            if "frame_shift" in front_c:
                audio_cfg_dict["frame_shift_ms"] = float(front_c["frame_shift"])
            audio_cfg_dict["input_size"] = int(audio_cfg_dict["n_mels"]) * int(audio_cfg_dict["lfr_m"])
        elif aud_dim % int(audio_cfg_dict["attention_heads"]) != 0:
            audio_cfg_dict["attention_heads"] = next(h for h in (4, 2, 1) if aud_dim % h == 0)

        dec_cfg = MiniMindOmniDecisionConfig(
            text_config=text_cfg.to_dict(),
            vision_config=vis_cfg_dict,
            audio_config=audio_cfg_dict,
            has_vision=True,
            has_audio=True,
            head_width=int(head_width or jh.get("width", dc.get("head_width", 384))),
            sab_heads=int(sab_heads or jh.get("sab_heads", dc.get("sab_heads", 6))),
            sab_ffn=int(sab_ffn or jh.get("sab_ffn", dc.get("sab_ffn", 768))),
            scalar_mix_stride=int(jh.get("scalar_mix_stride", dc.get("scalar_mix_stride", 1))),
            use_scalar_mix=bool(jh.get("use_scalar_mix", dc.get("use_scalar_mix", True))),
            per_type_scalar_mix=bool(jh.get("per_type_scalar_mix", dc.get("per_type_scalar_mix", True))),
            lora_rank=int(lora_rank),
            lora_alpha=float(lora_alpha),
            lora_dropout=float(lora_dropout),
            sequence=str(dc.get("sequence", "tree" if text_cfg.use_bidirectional_attention else "tree_causal")),
            layout=str(dc.get("layout", "state_first")),
            render_format=str(dc.get("render_format", "lean_start")),
            allow_state_to_single_q=bool(dc.get("allow_state_to_single_q", False)),
            max_seq_len=int(dc.get("max_seq_len", 4096)),
            pad_multiple=int(dc.get("pad_multiple", 64)),
            cal_a=dc.get("cal_a", [0.0, 0.0, 0.0]),
            cal_b=dc.get("cal_b", [0.0, 0.0, 0.0]),
        )

        model = cls(dec_cfg)

        # 1. Load text champion Thinker backbone weights cleanly (without overwriting LoRA parameters)
        st_file = ckpt_path / "model.safetensors"
        bin_file = ckpt_path / "pytorch_model.bin"
        if st_file.is_file():
            from safetensors.torch import load_file

            bb_raw = load_file(str(st_file))
        elif bin_file.is_file():
            bb_raw = torch.load(bin_file, map_location="cpu", weights_only=True)
        else:
            raise FileNotFoundError(f"No model.safetensors or pytorch_model.bin in text_ckpt_dir={ckpt_path}")

        bb_sd: dict[str, torch.Tensor] = {}
        for k, v in bb_raw.items():
            clean_k = k[len("model.") :] if k.startswith("model.") else k
            if clean_k.startswith(("talker.", "lm_head.", "vision_proj.", "audio_proj.")):
                continue
            bb_sd[clean_k] = v.to(dtype=torch_dtype)
        missing, unexpected = model.backbone.load_state_dict(bb_sd, strict=False)
        non_lora_missing = [k for k in missing if "vision_lora." not in k and "audio_lora." not in k]
        if non_lora_missing:
            raise RuntimeError(f"Missing non-LoRA backbone keys loading {ckpt_path}: {non_lora_missing}")
        if unexpected:
            raise RuntimeError(f"Unexpected backbone keys loading {ckpt_path}: {unexpected}")

        # 2. Load text champion decision head strictly in FP32
        jh_st = ckpt_path / "joint_head.safetensors"
        pt_head = ckpt_path / "decision_head.pt"
        if jh_st.is_file():
            from safetensors.torch import load_file

            h_sd = {k: v.float() for k, v in load_file(str(jh_st)).items()}
        elif pt_head.is_file():
            h_sd = {k: v.float() for k, v in torch.load(pt_head, map_location="cpu", weights_only=True).items()}
        else:
            raise FileNotFoundError(f"No joint_head.safetensors or decision_head.pt in {ckpt_path}")
        if model.head.per_type_scalar_mix:
            if "scalar_mix.layer_logits" in h_sd and h_sd["scalar_mix.layer_logits"].ndim == 1:
                h_sd["scalar_mix.layer_logits"] = h_sd["scalar_mix.layer_logits"].unsqueeze(0).expand(3, -1).clone()
            if "scalar_mix.gamma" in h_sd and h_sd["scalar_mix.gamma"].shape == (1,):
                h_sd["scalar_mix.gamma"] = h_sd["scalar_mix.gamma"].expand(3).clone()
        model.head.load_state_dict(h_sd, strict=True)
        model.head.float()

        # 3. Load frozen SigLIP2 vision encoder & pretrained vision_proj / audio_proj
        if siglip_dir is not None and model.vision_encoder is not None:
            vis_loaded = SiglipVisionModel.from_pretrained(str(siglip_dir), torch_dtype=torch_dtype)
            model.vision_encoder.load_state_dict(vis_loaded.state_dict(), strict=True)
            for p in model.vision_encoder.parameters():
                p.requires_grad_(False)
            model.vision_encoder.eval()

        if model.vision_proj is not None:
            model.vision_proj.load_state_dict(vis_proj.state_dict(), strict=True)
        if model.audio_proj is not None:
            model.audio_proj.load_state_dict(aud_proj.state_dict(), strict=True)

        # 4. Load frozen pure-PyTorch SenseVoiceSmall + am.mvn
        if sensevoice_dir is not None and model.audio_encoder is not None and model.audio_frontend is not None:
            sv_enc, sv_front = load_sensevoice_pure(sensevoice_dir, dtype=torch_dtype)
            model.audio_encoder.load_state_dict(sv_enc.state_dict(), strict=True)
            model.audio_frontend.load_state_dict(sv_front.state_dict(), strict=True)
            for p in model.audio_encoder.parameters():
                p.requires_grad_(False)
            model.audio_encoder.eval()

        # 5. Load tokenizer with trust_remote_code=False (never import upstream model_omni.py)
        tok_src = ckpt_path if (ckpt_path / "tokenizer.json").is_file() else Path(minimind_3o_dir)
        if (tok_src / "tokenizer.json").is_file() or (tok_src / "tokenizer_config.json").is_file():
            model.tokenizer = AutoTokenizer.from_pretrained(str(tok_src), trust_remote_code=False)

        model.freeze_for_multimodal_training(freeze_projectors=False)
        return model

    # -----------------------------------------------------------------------
    # Media Encoding Helpers
    # -----------------------------------------------------------------------

    def _get_device_and_dtype(self) -> tuple[torch.device, torch.dtype]:
        p = next(self.backbone.parameters())
        return p.device, p.dtype

    def encode_vision_pixels(self, pixel_values: torch.Tensor) -> torch.Tensor:
        """Encodes `[N, 3, H, W]` pixels through frozen SigLIP -> FP32 `vision_proj` * `vision_out_scale`."""
        if self.vision_encoder is None or self.vision_proj is None or self.vision_out_scale is None:
            raise RuntimeError("This model does not have a vision encoder configured.")
        pv = pixel_values.to(
            device=next(self.vision_encoder.parameters()).device,
            dtype=next(self.vision_encoder.parameters()).dtype,
        )
        with torch.no_grad():
            vis_hidden = self.vision_encoder(pixel_values=pv).last_hidden_state  # [N, 64, 768]
        with torch.autocast(device_type=vis_hidden.device.type, enabled=False):
            proj_dtype = next(self.vision_proj.parameters()).dtype
            emb = self.vision_proj(vis_hidden.to(dtype=proj_dtype)).float()
            return emb * self.vision_out_scale.float()

    def _adaptive_audio_cap(self, aud_hidden: torch.Tensor, aud_lens: torch.Tensor) -> tuple[list[torch.Tensor], torch.Tensor]:
        """Gentle adaptive cap: keeps <= max_audio_frames (~15s) native; avg_pool1d stride-2 above."""
        max_frames = int(self.config.audio_config.get("max_audio_frames", 256))
        out_seqs: list[torch.Tensor] = []
        new_lens: list[int] = []
        for b in range(aud_hidden.size(0)):
            ln = max(1, int(aud_lens[b].item()))
            seq = aud_hidden[b, :ln]  # [T, 512]
            while seq.size(0) > max_frames:
                seq = (
                    F.avg_pool1d(
                        seq.unsqueeze(0).transpose(1, 2),
                        kernel_size=2,
                        stride=2,
                        ceil_mode=True,
                        count_include_pad=False,
                    )
                    .transpose(1, 2)
                    .squeeze(0)
                )
            out_seqs.append(seq)
            new_lens.append(seq.size(0))
        return out_seqs, torch.tensor(new_lens, dtype=torch.long, device=aud_hidden.device)

    def encode_audio_waveforms(
        self,
        waveforms: Sequence[tuple[torch.Tensor, int]] | torch.Tensor,
        audio_lengths: torch.Tensor | None = None,
        sample_rate: int = 16000,
    ) -> list[torch.Tensor]:
        """Encodes mono waveforms through `KaldiWavFrontend` -> frozen `SenseVoiceEncoderSmall` -> `audio_proj` * `audio_out_scale`."""
        if (
            self.audio_frontend is None
            or self.audio_encoder is None
            or self.audio_proj is None
            or self.audio_out_scale is None
        ):
            raise RuntimeError("This model does not have an audio encoder configured.")
        enc_param = next(self.audio_encoder.parameters())
        device = enc_param.device
        enc_dtype = enc_param.dtype

        if isinstance(waveforms, torch.Tensor):
            fbank, flens = self.audio_frontend(
                waveforms.to(device=device),
                waveform_lengths=(audio_lengths.to(device=device) if audio_lengths is not None else None),
                sample_rate=sample_rate,
            )
        else:
            f_list: list[torch.Tensor] = []
            l_list: list[int] = []
            for wav, sr in waveforms:
                fb = self.audio_frontend.compute_fbank_single(wav.to(device=device), sample_rate=int(sr))
                f_list.append(fb)
                l_list.append(fb.size(0))
            if not f_list:
                return []
            max_t = max(l_list)
            fbank = torch.zeros((len(f_list), max_t, self.audio_frontend.output_dim), dtype=torch.float32, device=device)
            for idx, fb in enumerate(f_list):
                fbank[idx, : fb.size(0)] = fb
            flens = torch.tensor(l_list, dtype=torch.long, device=device)

        with torch.no_grad():
            aud_hidden, aud_olens = self.audio_encoder(fbank.to(dtype=enc_dtype), flens)

        capped_list, _ = self._adaptive_audio_cap(aud_hidden.float(), aud_olens)
        with torch.autocast(device_type=device.type, enabled=False):
            proj_dtype = next(self.audio_proj.parameters()).dtype
            scale = self.audio_out_scale.float()
            return [self.audio_proj(seq.to(dtype=proj_dtype)).float() * scale for seq in capped_list]

    def _inject_media_embeds(
        self,
        input_ids: torch.Tensor,  # [B, L]
        vis_embeds_per_row: Sequence[Sequence[torch.Tensor] | None] | None,
        aud_embeds_per_row: Sequence[Sequence[torch.Tensor] | None] | None,
    ) -> torch.Tensor:
        """Replaces `<|image_pad|>` and `<|audio_pad|>` spans in `embed_tokens(input_ids)` cleanly."""
        inputs_embeds = self.backbone.embed_tokens(input_ids).clone()
        img_pad_id = int(self.config.image_pad_token_id)
        aud_pad_id = int(self.config.audio_pad_token_id)

        for b in range(input_ids.size(0)):
            ids_row = input_ids[b]
            if vis_embeds_per_row is not None and vis_embeds_per_row[b]:
                vis_mask = ids_row == img_pad_id
                vis_cat = torch.cat(list(vis_embeds_per_row[b]), dim=0).to(
                    device=inputs_embeds.device, dtype=inputs_embeds.dtype
                )
                n_slots = int(vis_mask.sum().item())
                if n_slots != vis_cat.size(0):
                    raise ValueError(
                        f"Vision slot count ({n_slots}) != vision embeddings ({vis_cat.size(0)}) on row {b}."
                    )
                inputs_embeds[b, vis_mask] = vis_cat

            if aud_embeds_per_row is not None and aud_embeds_per_row[b]:
                aud_mask = ids_row == aud_pad_id
                aud_cat = torch.cat(list(aud_embeds_per_row[b]), dim=0).to(
                    device=inputs_embeds.device, dtype=inputs_embeds.dtype
                )
                n_slots = int(aud_mask.sum().item())
                if n_slots != aud_cat.size(0):
                    raise ValueError(
                        f"Audio slot count ({n_slots}) != audio embeddings ({aud_cat.size(0)}) on row {b}."
                    )
                inputs_embeds[b, aud_mask] = aud_cat

        if self.training and any(p.requires_grad for p in self.backbone.parameters()):
            inputs_embeds.requires_grad_(True)
        return inputs_embeds

    # -----------------------------------------------------------------------
    # Core Tree Forward & Differentiable Training Entry Point
    # -----------------------------------------------------------------------

    def _run_backbone(
        self,
        input_ids: torch.Tensor,
        pos_ids: torch.Tensor,
        global_bool_mask: torch.Tensor,
        *,
        vis_embeds_per_row: Sequence[Sequence[torch.Tensor] | None] | None = None,
        aud_embeds_per_row: Sequence[Sequence[torch.Tensor] | None] | None = None,
        use_bf16_autocast: bool = True,
    ) -> tuple[tuple[torch.Tensor, ...] | None, torch.Tensor | None]:
        device = input_ids.device
        L = input_ids.size(1)
        eye = torch.eye(L, dtype=torch.bool, device=device).unsqueeze(0)
        g_safe = global_bool_mask | ((~global_bool_mask.any(dim=-1, keepdim=True)) & eye)
        mask_4d = g_safe.unsqueeze(1)

        has_vis_rows = (
            [bool(v) for v in vis_embeds_per_row]
            if vis_embeds_per_row is not None
            else [False] * input_ids.size(0)
        )
        has_aud_rows = (
            [bool(a) for a in aud_embeds_per_row]
            if aud_embeds_per_row is not None
            else [False] * input_ids.size(0)
        )
        any_v = any(has_vis_rows)
        any_a = any(has_aud_rows)

        scalar_mix = getattr(self.head, "scalar_mix", None)
        need_all_layers = scalar_mix is not None
        autocast_enabled = bool(use_bf16_autocast and device.type == "cuda")

        if not any_v and not any_a:
            # Strict text-only path: zero media injection, both LoRAs disabled -> exact 0.0 diff!
            backbone_frozen = not any(
                p.requires_grad
                for n, p in self.backbone.named_parameters()
                if "vision_lora." not in n and "audio_lora." not in n
            )
            grad_ctx = torch.no_grad() if (backbone_frozen or not self.training) else contextlib.nullcontext()
            with grad_ctx, modality_lora_context(vision=False, audio=False):
                with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=autocast_enabled):
                    outputs = self.backbone(
                        input_ids=input_ids,
                        attention_mask=mask_4d,
                        position_ids=pos_ids,
                        output_hidden_states=need_all_layers,
                        return_dict=True,
                    )
        else:
            v_ctx: bool | torch.Tensor = (
                True
                if all(has_vis_rows)
                else (torch.tensor(has_vis_rows, dtype=torch.bool, device=device) if any_v else False)
            )
            a_ctx: bool | torch.Tensor = (
                True
                if all(has_aud_rows)
                else (torch.tensor(has_aud_rows, dtype=torch.bool, device=device) if any_a else False)
            )
            inputs_embeds = self._inject_media_embeds(input_ids, vis_embeds_per_row, aud_embeds_per_row)
            with modality_lora_context(vision=v_ctx, audio=a_ctx):
                with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=autocast_enabled):
                    outputs = self.backbone(
                        inputs_embeds=inputs_embeds,
                        attention_mask=mask_4d,
                        position_ids=pos_ids,
                        output_hidden_states=need_all_layers,
                        return_dict=True,
                    )

        if need_all_layers and outputs.hidden_states is not None:
            return tuple(outputs.hidden_states), None
        return None, outputs.last_hidden_state

    def _mix_hidden(
        self,
        raw_map: tuple[torch.Tensor, ...] | None,
        raw_last: torch.Tensor | None,
        q_types: torch.Tensor,
        q_seq_index: torch.Tensor | None,
        bsz: int,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        scalar_mix = getattr(self.head, "scalar_mix", None)
        if raw_map is None or scalar_mix is None:
            assert raw_last is not None
            h = raw_last.float()
            return (h[q_seq_index] if q_seq_index is not None else h), q_seq_index
        if not getattr(scalar_mix, "per_type", False):
            h = scalar_mix(raw_map).float()
            return (h[q_seq_index] if q_seq_index is not None else h), q_seq_index

        q_total = int(q_types.size(0))
        if q_seq_index is None or q_total == bsz:
            if q_seq_index is None:
                seq_t = q_types
            else:
                seq_t = torch.empty(bsz, dtype=q_types.dtype, device=q_types.device)
                seq_t[q_seq_index] = q_types
            h = scalar_mix(raw_map, q_types=seq_t).float()
            return (h[q_seq_index] if q_seq_index is not None else h), q_seq_index

        unique_types = [int(t) for t in torch.unique(q_types).tolist()]
        if len(unique_types) == 1:
            seq_t = torch.full((bsz,), unique_types[0], dtype=torch.long, device=q_types.device)
            h = scalar_mix(raw_map, q_types=seq_t).float()
            return h[q_seq_index], q_seq_index

        first_h = scalar_mix(
            raw_map, q_types=torch.full((bsz,), unique_types[0], dtype=torch.long, device=q_types.device)
        ).float()
        _, seq_len, hidden_dim = first_h.shape
        h_q = first_h.new_empty((q_total, seq_len, hidden_dim))
        m0 = q_types == unique_types[0]
        h_q[m0] = first_h[q_seq_index[m0]]
        for ut in unique_types[1:]:
            h_t = scalar_mix(
                raw_map, q_types=torch.full((bsz,), ut, dtype=torch.long, device=q_types.device)
            ).float()
            mt = q_types == ut
            h_q[mt] = h_t[q_seq_index[mt]]
        return h_q, None

    def _score_batch_hidden(self, h_q: torch.Tensor, batch: Mapping[str, torch.Tensor]) -> torch.Tensor:
        q_mask = batch["q_token_mask"].bool()
        opt_masks = batch["opt_token_masks"].bool()
        opt_valid = batch["opt_valid"].bool()
        _, _, H = h_q.shape
        with torch.autocast(device_type=h_q.device.type, enabled=False):
            h_f = h_q.float()
            scale = 1.0 / math.sqrt(H)
            q_scores = torch.matmul(h_f, self.head.span_pool.q_query.float()) * scale
            q_has = q_mask.any(dim=-1, keepdim=True)
            q_scores = q_scores.masked_fill(~q_mask & q_has, -1e9)
            q_attn = F.softmax(q_scores, dim=-1) * q_mask.float()
            q_vecs = torch.bmm(q_attn.unsqueeze(1), h_f).squeeze(1)

            o_scores = torch.matmul(h_f, self.head.span_pool.o_query.float()) * scale
            o_scores_bk = o_scores.unsqueeze(1).expand(-1, opt_masks.size(1), -1)
            o_has = opt_masks.any(dim=-1, keepdim=True)
            o_scores_bk = o_scores_bk.masked_fill(~opt_masks & o_has, -1e9)
            o_attn = F.softmax(o_scores_bk, dim=-1) * opt_masks.float()
            o_vecs = torch.bmm(o_attn, h_f)

            return self.head.score_pooled(
                q_vecs,
                o_vecs,
                opt_valid,
                batch["q_types"].long(),
                batch["q_num_opts"].long(),
            )

    def forward_tree_batch(
        self,
        batch: Mapping[str, Any],
        *,
        use_bf16_autocast: bool = True,
    ) -> torch.Tensor:
        """Differentiable forward pass for multimodal or text-only Prefix-Tree batches."""
        input_ids = batch["input_ids"]
        pos_ids = batch["pos_ids"]
        global_mask = batch["global_mask"]
        bsz = int(input_ids.size(0))

        vis_per_row: list[list[torch.Tensor]] | None = None
        if batch.get("pixel_values") is not None:
            pv = batch["pixel_values"]
            vis_all = self.encode_vision_pixels(pv)  # [N_img, 64, H]
            img_row_idx = batch.get("image_row_indices")
            vis_per_row = [[] for _ in range(bsz)]
            if img_row_idx is None:
                for b in range(min(bsz, vis_all.size(0))):
                    vis_per_row[b].append(vis_all[b])
            else:
                for i, rb in enumerate(img_row_idx.tolist()):
                    vis_per_row[int(rb)].append(vis_all[i])

        aud_per_row: list[list[torch.Tensor]] | None = None
        if batch.get("audio_waveforms") is not None:
            aud_list = self.encode_audio_waveforms(
                batch["audio_waveforms"],
                audio_lengths=batch.get("audio_lengths"),
                sample_rate=int(batch.get("audio_sample_rate", 16000)),
            )
            aud_row_idx = batch.get("audio_row_indices")
            aud_per_row = [[] for _ in range(bsz)]
            if aud_row_idx is None:
                for b in range(min(bsz, len(aud_list))):
                    aud_per_row[b].append(aud_list[b])
            else:
                for i, rb in enumerate(aud_row_idx.tolist()):
                    aud_per_row[int(rb)].append(aud_list[i])

        raw_map, raw_last = self._run_backbone(
            input_ids,
            pos_ids,
            global_mask,
            vis_embeds_per_row=vis_per_row,
            aud_embeds_per_row=aud_per_row,
            use_bf16_autocast=use_bf16_autocast,
        )
        q_seq = batch["q_seq_index"].long() if "q_seq_index" in batch else None
        h_q, _ = self._mix_hidden(raw_map, raw_last, batch["q_types"].long(), q_seq, bsz)
        return self._score_batch_hidden(h_q, batch)

    def forward(
        self,
        batch: Mapping[str, Any] | None = None,
        *,
        input_ids: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.Tensor | None = None,
        pixel_values: torch.Tensor | None = None,
        audio_waveforms: torch.Tensor | None = None,
        audio_lengths: torch.Tensor | None = None,
        use_bf16_autocast: bool = True,
        **kwargs: Any,
    ) -> torch.Tensor | MultipleChoiceModelOutput:
        if batch is not None and isinstance(batch, Mapping):
            return self.forward_tree_batch(batch, use_bf16_autocast=use_bf16_autocast)
        if "q_token_mask" in kwargs and input_ids is not None:
            merged = {
                "input_ids": input_ids,
                "pos_ids": position_ids if position_ids is not None else kwargs["pos_ids"],
                "global_mask": kwargs["global_mask"],
                "pixel_values": pixel_values,
                "audio_waveforms": audio_waveforms,
                "audio_lengths": audio_lengths,
                **kwargs,
            }
            return self.forward_tree_batch(merged, use_bf16_autocast=use_bf16_autocast)
        if input_ids is None:
            raise ValueError("Expected `batch` dict or `input_ids`.")

        # Standard HF AutoModelForMultipleChoice [B, K, L] compatibility path
        if input_ids.ndim == 3:
            bsz, k_opts, seq_len = input_ids.shape
            flat_ids = input_ids.view(bsz * k_opts, seq_len)
            flat_mask = (
                attention_mask.view(bsz * k_opts, seq_len)
                if attention_mask is not None
                else (flat_ids != int(self.config.pad_token_id or 0)).long()
            )
            with modality_lora_context(vision=False, audio=False):
                out = self.backbone(input_ids=flat_ids, attention_mask=flat_mask, return_dict=True)
            pooled = out.last_hidden_state.float().mean(dim=1).view(bsz, k_opts, -1)
            q_vecs = pooled.mean(dim=1)
            opt_mask = torch.ones((bsz, k_opts), dtype=torch.bool, device=input_ids.device)
            qt = torch.zeros((bsz,), dtype=torch.long, device=input_ids.device)
            qn = torch.full((bsz,), k_opts, dtype=torch.long, device=input_ids.device)
            logits = self.head.score_pooled(q_vecs, pooled, opt_mask, qt, qn)
            return MultipleChoiceModelOutput(logits=logits)

        with modality_lora_context(vision=False, audio=False):
            out = self.backbone(
                input_ids=input_ids,
                attention_mask=attention_mask,
                position_ids=position_ids,
                output_hidden_states=True,
                return_dict=True,
            )
        return MultipleChoiceModelOutput(logits=out.last_hidden_state[:, :1, 0])

    # -----------------------------------------------------------------------
    # Calibration & High-Level Herb Inference API
    # -----------------------------------------------------------------------

    def _apply_calibrator(
        self,
        logits: torch.Tensor,
        q_type_id: int,
        num_opts: int,
        *,
        has_vision: bool,
        has_audio: bool,
    ) -> torch.Tensor:
        if has_vision and has_audio:
            cal_a, cal_b = self.config.omni_cal_a, self.config.omni_cal_b
        elif has_vision:
            cal_a, cal_b = self.config.vision_cal_a, self.config.vision_cal_b
        elif has_audio:
            cal_a, cal_b = self.config.audio_cal_a, self.config.audio_cal_b
        else:
            cal_a, cal_b = self.config.cal_a, self.config.cal_b

        a = float(cal_a[q_type_id])
        b = float(cal_b[q_type_id])
        if abs(a) <= 1e-9 and abs(b) <= 1e-9:
            return logits
        log_k_ratio = math.log(max(2.0, float(num_opts)) / 2.0)
        log_t = max(-2.5, min(2.5, a + b * log_k_ratio))
        return logits / math.exp(log_t)

    def _get_tokenizer(self, tokenizer: Any = None) -> Any:
        tok = tokenizer if tokenizer is not None else self.tokenizer
        if tok is None:
            raise ValueError("No tokenizer attached; load from a checkpoint with tokenizer files or pass `tokenizer=`.")
        return tok

    def _resolve_special_ids(self, tok: Any) -> tuple[int, int | None, int | None]:
        pad_id = getattr(tok, "pad_token_id", None)
        if pad_id is None:
            pad_id = int(self.config.pad_token_id or 0)
        sep_id = getattr(tok, "sep_token_id", None)
        if sep_id is None:
            sep_id = getattr(tok, "eos_token_id", None)
        if sep_id is None:
            sep_id = self.config.eos_token_id
        bos_id = getattr(tok, "bos_token_id", None)
        if bos_id is None:
            bos_id = self.config.bos_token_id
        prepend_bos = self.config.render_format == "lean_start"
        return int(pad_id), (int(sep_id) if sep_id is not None else None), (int(bos_id) if (prepend_bos and bos_id is not None) else None)

    def _tokenize_state_text(self, state: Any, *, tok: Any, parse_json_state: bool | None) -> list[int]:
        use_json = True if parse_json_state is None else bool(parse_json_state)
        parsed = _clef_parsed_state(state, parse_json_state=use_json)
        rendered = _clef_render(parsed)
        return list(tok.encode(rendered, add_special_tokens=False))

    def _prepare_question_passes(
        self,
        raw_state_ids: Sequence[int],
        *,
        question: Any,
        options: Sequence[Any] | Mapping[Any, Any] | None = None,
        levels: Sequence[Any] | Mapping[Any, Any] | None = None,
        kind: str | None = None,
        orders: int = 1,
        tok: Any,
        media_prefix_ids: Sequence[int],
        max_seq_len: int | None,
        on_overflow: Literal["truncate", "error"] | None,
    ) -> tuple[str, dict[str, Any], list[tuple[_PackedTree, int]]]:
        inferred = (kind or ("score" if levels is not None else ("choice" if options is not None else "noul"))).strip().lower()
        if inferred == "verify":
            inferred = "noul"
        seq_limit = int(max_seq_len if max_seq_len is not None else self.config.max_seq_len)
        overflow = on_overflow or "truncate"
        pad_id, sep_id, bos_id = self._resolve_special_ids(tok)
        pad_mult = int(self.config.pad_multiple)

        q_ids = list(tok.encode(_clef_render(question if question is not None else ""), add_special_tokens=False))

        def _encode_opts(pairs: Sequence[tuple[str, Any]]) -> list[list[int]]:
            out: list[list[int]] = []
            for opt_id, desc in pairs:
                sem: dict[str, Any] = {"option_id": str(opt_id)}
                if desc is not None:
                    sem["description"] = desc
                out.append(list(tok.encode(_clef_render(sem), add_special_tokens=False)))
            return out

        def _build_one(o_toks: Sequence[Sequence[int]], qt_id: int) -> tuple[_PackedTree, int, bool, int]:
            seq, trunc, dropped = _build_prefix_tree(
                raw_state_ids,
                [q_ids],
                [o_toks],
                max_seq_len=seq_limit,
                pad_token_id=pad_id,
                pad_multiple=pad_mult,
                sep_token_id=sep_id,
                media_prefix_ids=media_prefix_ids,
                bos_token_id=bos_id,
            )
            if trunc and overflow == "error":
                raise ValueError(f"State truncated by {dropped} tokens with on_overflow='error' (max_seq_len={seq_limit}).")
            return seq, qt_id, trunc, dropped

        if inferred == "choice":
            if options is None:
                raise ValueError("`options` is required when kind='choice'.")
            if isinstance(options, Mapping):
                orig_keys = [str(k) for k in options.keys()]
                sorted_pairs = sorted((str(k), v) for k, v in options.items())
            else:
                opts_seq = [str(x) for x in options]
                if not opts_seq:
                    raise ValueError("`options` must be non-empty.")
                orig_keys = opts_seq
                sorted_pairs = sorted((k, k) for k in opts_seq)
            base_o_ids = _encode_opts(sorted_pairs)
            perms = _option_orders(len(sorted_pairs), orders) if len(sorted_pairs) >= 2 else [list(range(len(sorted_pairs)))]
            passes: list[tuple[_PackedTree, int]] = []
            perm_keys: list[list[str]] = []
            any_trunc, max_dropped, max_u = False, 0, 0
            for perm in perms:
                perm_keys.append([sorted_pairs[j][0] for j in perm])
                seq, qt_id, trunc, dropped = _build_one([base_o_ids[j] for j in perm], TYPE_CHOICE)
                passes.append((seq, qt_id))
                any_trunc = any_trunc or trunc
                max_dropped = max(max_dropped, dropped)
                max_u = max(max_u, seq.unpadded_len)
            return (
                "choice",
                {
                    "orig_keys": orig_keys,
                    "perm_keys": perm_keys,
                    "truncated": any_trunc,
                    "dropped_state_tokens": max_dropped,
                    "input_tokens": max_u,
                },
                passes,
            )

        if inferred == "score":
            src = levels if levels is not None else options
            if src is None:
                raise ValueError("`levels` (or `options`) is required when kind='score'.")
            pairs = (
                [(str(k), v) for k, v in src.items()]
                if isinstance(src, Mapping)
                else [(str(i), v) for i, v in enumerate(list(src))]
            )
            if not pairs:
                raise ValueError("`levels` must be non-empty.")
            o_ids = _encode_opts(pairs)
            seq, qt_id, trunc, dropped = _build_one(o_ids, TYPE_SCORE)
            legend = {k: v for k, v in pairs}
            return (
                "score",
                {
                    "keys": [k for k, _ in pairs],
                    "legend": legend,
                    "truncated": trunc,
                    "dropped_state_tokens": dropped,
                    "input_tokens": seq.unpadded_len,
                },
                [(seq, qt_id)],
            )

        if inferred == "noul":
            desc: dict[str, Any] = {
                "true": "The proposition is true or the answer is yes.",
                "false": "The proposition is false or the answer is no.",
            }
            if isinstance(options, Mapping):
                desc.update({str(k): v for k, v in options.items()})
            pairs = [("true", desc["true"]), ("false", desc["false"])]
            o_ids = _encode_opts(pairs)
            seq, qt_id, trunc, dropped = _build_one(o_ids, TYPE_NOUL)
            return (
                "noul",
                {"truncated": trunc, "dropped_state_tokens": dropped, "input_tokens": seq.unpadded_len},
                [(seq, qt_id)],
            )

        raise ValueError(f"Unknown decision kind {inferred!r}; expected 'choice', 'score', or 'noul'.")

    def _encode_media_assets(
        self,
        images: Any = None,
        audio: Any = None,
        *,
        sampling_rate: int = 16000,
    ) -> tuple[list[torch.Tensor], list[torch.Tensor], list[int]]:
        device, _ = self._get_device_and_dtype()
        vis_embeds: list[torch.Tensor] = []
        aud_embeds: list[torch.Tensor] = []
        media_prefix: list[int] = []

        img_list = _unwrap_media_list(images)
        if img_list:
            img_sz = int(self.config.vision_config.get("image_size", 256))
            px = torch.stack([preprocess_image_tensor(im, image_size=img_sz) for im in img_list], dim=0).to(device)
            enc_v = self.encode_vision_pixels(px)  # [M, N_v, H]
            for i in range(enc_v.size(0)):
                ve = enc_v[i]
                vis_embeds.append(ve)
                media_prefix.append(int(self.config.vision_start_token_id))
                media_prefix.extend([int(self.config.image_pad_token_id)] * ve.size(0))
                media_prefix.append(int(self.config.vision_end_token_id))

        aud_list = _unwrap_media_list(audio)
        if aud_list:
            parsed_aud = [preprocess_audio_input(a, default_sr=sampling_rate) for a in aud_list]
            enc_a = self.encode_audio_waveforms(parsed_aud)
            for ae in enc_a:
                aud_embeds.append(ae)
                media_prefix.append(int(self.config.audio_start_token_id))
                media_prefix.extend([int(self.config.audio_pad_token_id)] * ae.size(0))
                media_prefix.append(int(self.config.audio_end_token_id))

        return vis_embeds, aud_embeds, media_prefix

    @torch.inference_mode()
    def _score_tree_passes(
        self,
        passes: Sequence[tuple[_PackedTree, int]],
        *,
        vis_embeds: list[torch.Tensor],
        aud_embeds: list[torch.Tensor],
        calibrate: bool = True,
        pad_token_id: int = 0,
    ) -> list[torch.Tensor]:
        if not passes:
            return []
        device, _ = self._get_device_and_dtype()
        is_causal = bool(self.config.sequence == "tree_causal" and not self.config.text_config.get("use_bidirectional_attention", False))
        allow_s2q = bool(self.config.allow_state_to_single_q)

        bsz = len(passes)
        max_l = max(s.unpadded_len for s, _ in passes)
        max_k = max(len(s.option_spans[0]) for s, _ in passes)

        in_ids = np.full((bsz, max_l), pad_token_id, dtype=np.int64)
        pos_ids = np.zeros((bsz, max_l), dtype=np.int64)
        g_mask = np.zeros((bsz, max_l, max_l), dtype=bool)
        q_tok = np.zeros((bsz, max_l), dtype=bool)
        o_tok = np.zeros((bsz, max_k, max_l), dtype=bool)
        o_val = np.zeros((bsz, max_k), dtype=bool)
        q_types = np.zeros((bsz,), dtype=np.int64)
        q_num = np.zeros((bsz,), dtype=np.int64)

        for b, (seq, qt_id) in enumerate(passes):
            ul = seq.unpadded_len
            in_ids[b, :ul] = seq.input_ids[:ul]
            pos_ids[b, :ul] = seq.logical_pos[:ul]
            g_sub = _build_dense_tree_mask_np(seq, is_causal=is_causal, allow_state_to_single_q=allow_s2q)
            g_mask[b, :ul, :ul] = g_sub[:ul, :ul]
            qs, qe = seq.question_spans[0]
            q_tok[b, qs:qe] = True
            o_spans = seq.option_spans[0]
            k = len(o_spans)
            q_types[b] = qt_id
            q_num[b] = k
            o_val[b, :k] = True
            for oi, (os_, oe_) in enumerate(o_spans):
                o_tok[b, oi, os_:oe_] = True

        batch = {
            "input_ids": torch.from_numpy(in_ids).to(device),
            "pos_ids": torch.from_numpy(pos_ids).to(device),
            "global_mask": torch.from_numpy(g_mask).to(device),
            "q_token_mask": torch.from_numpy(q_tok).to(device),
            "opt_token_masks": torch.from_numpy(o_tok).to(device),
            "opt_valid": torch.from_numpy(o_val).to(device),
            "q_types": torch.from_numpy(q_types).to(device),
            "q_num_opts": torch.from_numpy(q_num).to(device),
        }

        vis_rows = [vis_embeds] * bsz if vis_embeds else None
        aud_rows = [aud_embeds] * bsz if aud_embeds else None
        raw_map, raw_last = self._run_backbone(
            batch["input_ids"],
            batch["pos_ids"],
            batch["global_mask"],
            vis_embeds_per_row=vis_rows,
            aud_embeds_per_row=aud_rows,
            use_bf16_autocast=(device.type == "cuda"),
        )
        h_q, _ = self._mix_hidden(raw_map, raw_last, batch["q_types"], None, bsz)
        logits_batch = self._score_batch_hidden(h_q, batch)

        has_v = bool(vis_embeds)
        has_a = bool(aud_embeds)
        out: list[torch.Tensor] = []
        for b in range(bsz):
            k = int(q_num[b])
            qt = int(q_types[b])
            row_lg = logits_batch[b, :k]
            if calibrate:
                row_lg = self._apply_calibrator(row_lg, qt, k, has_vision=has_v, has_audio=has_a)
            out.append(row_lg)
        return out

    def _format_question_result(
        self,
        inferred: str,
        meta: Mapping[str, Any],
        logits_list: Sequence[torch.Tensor],
    ) -> dict[str, Any]:
        if inferred == "choice":
            orig_keys: list[str] = meta["orig_keys"]
            prob_runs = [
                {p_keys[j]: float(probs[j]) for j in range(len(p_keys))}
                for p_keys, logits in zip(meta["perm_keys"], logits_list)
                for probs in (F.softmax(logits.float(), dim=-1).tolist(),)
            ]
            if len(prob_runs) == 1:
                final_probs = {k: float(prob_runs[0][k]) for k in orig_keys}
            else:
                avg = {k: sum(run[k] for run in prob_runs) / len(prob_runs) for k in orig_keys}
                tot = sum(avg.values())
                final_probs = {k: v / tot for k, v in avg.items()} if tot > 0 else {k: float(prob_runs[0][k]) for k in orig_keys}
            n_opts = len(final_probs)
            p_best = max(final_probs.values()) if final_probs else 0.0
            conf = 1.0 if n_opts <= 1 else max(0.0, (p_best - 1.0 / n_opts) / (1.0 - 1.0 / n_opts))
            return {
                "type": "choice",
                "choice": max(final_probs, key=lambda k: final_probs[k]),
                "confidence": float(conf),
                "probabilities": final_probs,
                "truncated": bool(meta["truncated"]),
                "dropped_state_tokens": int(meta["dropped_state_tokens"]),
                "input_tokens": int(meta["input_tokens"]),
            }

        if inferred == "noul":
            probs = F.softmax(logits_list[0].float(), dim=-1).tolist()
            p_t, p_f = float(probs[0]), float(probs[1])
            return {
                "type": "noul",
                "value": p_t >= p_f,
                "noul": p_t,
                "probabilities": {"true": p_t, "false": p_f},
                "truncated": bool(meta["truncated"]),
                "dropped_state_tokens": int(meta["dropped_state_tokens"]),
                "input_tokens": int(meta["input_tokens"]),
            }

        keys: list[str] = meta["keys"]
        probs = F.softmax(logits_list[0].float(), dim=-1).tolist()
        prob_map = {keys[i]: float(probs[i]) for i in range(len(keys))}
        best_idx = max(range(len(keys)), key=lambda i: probs[i])
        try:
            expected = sum(float(k) * float(p) for k, p in prob_map.items())
        except ValueError:
            expected = sum(float(i) * float(probs[i]) for i in range(len(probs)))
        n_opts = len(probs)
        if n_opts <= 1:
            conf = 1.0
        else:
            dist = sum(p * abs(level - best_idx) for level, p in enumerate(probs))
            uni_dist = sum(abs(level - (n_opts - 1) / 2.0) for level in range(n_opts)) / n_opts
            conf = 1.0 if uni_dist <= 0.0 else max(0.0, 1.0 - dist / uni_dist)
        return {
            "type": "score",
            "score": keys[best_idx],
            "expected": float(expected),
            "confidence": float(conf),
            "legend": dict(meta.get("legend", {})),
            "probabilities": prob_map,
            "truncated": bool(meta["truncated"]),
            "dropped_state_tokens": int(meta["dropped_state_tokens"]),
            "input_tokens": int(meta["input_tokens"]),
        }

    def choose(
        self,
        state: Any,
        question: Any,
        options: Sequence[Any] | Mapping[Any, Any],
        *,
        orders: int = 1,
        images: Any = None,
        audio: Any = None,
        sampling_rate: int = 16000,
        tokenizer: Any = None,
        max_seq_len: int | None = None,
        on_overflow: Literal["truncate", "error"] | None = None,
        warn_on_truncate: bool | None = None,
        parse_json_state: bool | None = None,
        calibrate: bool = True,
    ) -> dict[str, Any]:
        del warn_on_truncate
        return self.decide(
            state,
            question,
            options=options,
            kind="choice",
            orders=orders,
            images=images,
            audio=audio,
            sampling_rate=sampling_rate,
            tokenizer=tokenizer,
            max_seq_len=max_seq_len,
            on_overflow=on_overflow,
            parse_json_state=parse_json_state,
            calibrate=calibrate,
        )

    def verify(
        self,
        state: Any,
        question: Any,
        *,
        criteria: Mapping[str, Any] | None = None,
        images: Any = None,
        audio: Any = None,
        sampling_rate: int = 16000,
        tokenizer: Any = None,
        max_seq_len: int | None = None,
        on_overflow: Literal["truncate", "error"] | None = None,
        warn_on_truncate: bool | None = None,
        parse_json_state: bool | None = None,
        calibrate: bool = True,
    ) -> dict[str, Any]:
        del warn_on_truncate
        return self.decide(
            state,
            question,
            options=criteria,
            kind="noul",
            images=images,
            audio=audio,
            sampling_rate=sampling_rate,
            tokenizer=tokenizer,
            max_seq_len=max_seq_len,
            on_overflow=on_overflow,
            parse_json_state=parse_json_state,
            calibrate=calibrate,
        )

    def score(
        self,
        state: Any,
        question: Any,
        levels: Sequence[Any] | Mapping[Any, Any],
        *,
        images: Any = None,
        audio: Any = None,
        sampling_rate: int = 16000,
        tokenizer: Any = None,
        max_seq_len: int | None = None,
        on_overflow: Literal["truncate", "error"] | None = None,
        warn_on_truncate: bool | None = None,
        parse_json_state: bool | None = None,
        calibrate: bool = True,
    ) -> dict[str, Any]:
        del warn_on_truncate
        return self.decide(
            state,
            question,
            levels=levels,
            kind="score",
            images=images,
            audio=audio,
            sampling_rate=sampling_rate,
            tokenizer=tokenizer,
            max_seq_len=max_seq_len,
            on_overflow=on_overflow,
            parse_json_state=parse_json_state,
            calibrate=calibrate,
        )

    def decide(
        self,
        state: Any,
        question: Any,
        *,
        options: Sequence[Any] | Mapping[Any, Any] | None = None,
        levels: Sequence[Any] | Mapping[Any, Any] | None = None,
        kind: str | None = None,
        orders: int = 1,
        images: Any = None,
        audio: Any = None,
        sampling_rate: int = 16000,
        tokenizer: Any = None,
        max_seq_len: int | None = None,
        on_overflow: Literal["truncate", "error"] | None = None,
        warn_on_truncate: bool | None = None,
        parse_json_state: bool | None = None,
        calibrate: bool = True,
    ) -> dict[str, Any]:
        del warn_on_truncate
        tok = self._get_tokenizer(tokenizer)
        pad_id, _, _ = self._resolve_special_ids(tok)
        raw_state_ids = self._tokenize_state_text(state, tok=tok, parse_json_state=parse_json_state)
        with torch.inference_mode():
            vis_embeds, aud_embeds, media_prefix = self._encode_media_assets(
                images=images, audio=audio, sampling_rate=sampling_rate
            )
            inferred, meta, passes = self._prepare_question_passes(
                raw_state_ids,
                question=question,
                options=options,
                levels=levels,
                kind=kind,
                orders=orders,
                tok=tok,
                media_prefix_ids=media_prefix,
                max_seq_len=max_seq_len,
                on_overflow=on_overflow,
            )
            logits_list = self._score_tree_passes(
                passes,
                vis_embeds=vis_embeds,
                aud_embeds=aud_embeds,
                calibrate=calibrate,
                pad_token_id=pad_id,
            )
        return self._format_question_result(inferred, meta, logits_list)

    def ask_many(
        self,
        state: Any,
        questions: Sequence[str | Mapping[str, Any]] | Mapping[str, Any],
        *,
        orders: int = 1,
        batch_size: int = 32,
        max_batch_tokens: int = 32768,
        images: Any = None,
        audio: Any = None,
        sampling_rate: int = 16000,
        tokenizer: Any = None,
        max_seq_len: int | None = None,
        on_overflow: Literal["truncate", "error"] | None = None,
        warn_on_truncate: bool | None = None,
        parse_json_state: bool | None = None,
        calibrate: bool = True,
    ) -> list[dict[str, Any]] | dict[str, dict[str, Any]]:
        del warn_on_truncate
        is_mapping = isinstance(questions, Mapping)
        q_items = list(questions.values()) if is_mapping else list(questions)
        if not q_items:
            return {} if is_mapping else []

        tok = self._get_tokenizer(tokenizer)
        pad_id, _, _ = self._resolve_special_ids(tok)
        raw_state_ids = self._tokenize_state_text(state, tok=tok, parse_json_state=parse_json_state)

        with torch.inference_mode():
            vis_embeds, aud_embeds, media_prefix = self._encode_media_assets(
                images=images, audio=audio, sampling_rate=sampling_rate
            )
            prepared: list[tuple[str, dict[str, Any], int, int]] = []
            all_passes: list[tuple[_PackedTree, int]] = []
            for q_spec in q_items:
                if isinstance(q_spec, str):
                    q_text, opts, lvls, q_kind, q_orders = q_spec, None, None, "noul", 1
                elif isinstance(q_spec, Mapping):
                    q_text = q_spec.get("question", q_spec.get("instructions", q_spec.get("prompt", "")))
                    opts = q_spec.get("options", q_spec.get("criteria"))
                    lvls = q_spec.get("levels")
                    q_kind = q_spec.get("kind", q_spec.get("type"))
                    q_orders = int(q_spec.get("orders", orders))
                else:
                    raise TypeError(f"Unsupported question spec type: {type(q_spec).__name__}")

                inferred, meta, q_passes = self._prepare_question_passes(
                    raw_state_ids,
                    question=q_text,
                    options=opts,
                    levels=lvls,
                    kind=q_kind,
                    orders=q_orders,
                    tok=tok,
                    media_prefix_ids=media_prefix,
                    max_seq_len=max_seq_len,
                    on_overflow=on_overflow,
                )
                s = len(all_passes)
                all_passes.extend(q_passes)
                prepared.append((inferred, meta, s, len(all_passes)))

            # Chunked execution respecting batch_size and max_batch_tokens
            all_logits: list[torch.Tensor] = []
            pos = 0
            max_b = max(1, int(batch_size))
            max_toks = max(1, int(max_batch_tokens))
            while pos < len(all_passes):
                chunk: list[tuple[_PackedTree, int]] = []
                cur_max_l = 0
                while pos < len(all_passes) and len(chunk) < max_b:
                    cand_l = all_passes[pos][0].unpadded_len
                    next_max_l = max(cur_max_l, cand_l)
                    if chunk and next_max_l * (len(chunk) + 1) > max_toks:
                        break
                    chunk.append(all_passes[pos])
                    cur_max_l = next_max_l
                    pos += 1
                all_logits.extend(
                    self._score_tree_passes(
                        chunk,
                        vis_embeds=vis_embeds,
                        aud_embeds=aud_embeds,
                        calibrate=calibrate,
                        pad_token_id=pad_id,
                    )
                )

        res_list = [
            self._format_question_result(inferred, meta, all_logits[s:e])
            for inferred, meta, s, e in prepared
        ]
        if is_mapping:
            return {str(k): v for k, v in zip(questions.keys(), res_list)}
        return res_list

    def decide_batch(
        self,
        requests: Sequence[Mapping[str, Any]],
        *,
        orders: int = 1,
        batch_size: int = 32,
        max_batch_tokens: int = 32768,
        tokenizer: Any = None,
        max_seq_len: int | None = None,
        on_overflow: Literal["truncate", "error"] | None = None,
        warn_on_truncate: bool | None = None,
        parse_json_state: bool | None = None,
        calibrate: bool = True,
    ) -> list[dict[str, Any]]:
        del batch_size, max_batch_tokens, warn_on_truncate
        if not requests:
            return []
        results: list[dict[str, Any]] = []
        for req in requests:
            req_imgs = req.get("images", req.get("image"))
            req_aud = req.get("audio")
            results.append(
                self.decide(
                    req.get("state"),
                    req.get("question", req.get("instructions", req.get("prompt", ""))),
                    options=req.get("options", req.get("criteria")),
                    levels=req.get("levels"),
                    kind=req.get("kind", req.get("type")),
                    orders=int(req.get("orders", orders)),
                    images=req_imgs,
                    audio=req_aud,
                    sampling_rate=int(req.get("sampling_rate", 16000)),
                    tokenizer=tokenizer,
                    max_seq_len=req.get("max_seq_len", max_seq_len),
                    on_overflow=req.get("on_overflow", on_overflow),
                    parse_json_state=req.get("parse_json_state", parse_json_state),
                    calibrate=bool(req.get("calibrate", calibrate)),
                )
            )
        return results


__all__ = [
    "DualModalityLoRALinear",
    "MiniMindOmniDecisionConfig",
    "MiniMindOmniForDecisions",
    "ModalityLoRAAdapter",
    "modality_lora_context",
    "preprocess_audio_input",
    "preprocess_image_tensor",
]
