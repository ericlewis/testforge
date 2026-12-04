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

import inspect
import json
import math
import re
from contextlib import nullcontext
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

    def forward_backbone_qsa(self, model_inputs: Mapping[str, Any]) -> list[torch.Tensor]:
        """Run ``Qwen4MoeModel`` under ``torch.no_grad()``, hooking strictly the QSA layers."""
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

        fwd_kwargs = _filter_forward_kwargs(
            trunk,
            {
                **model_inputs,
                "output_hidden_states": False,
                "use_cache": False,
                "return_dict": True,
            },
        )
        try:
            for idx in qsa_indices:
                handles.append(layers[idx].register_forward_hook(_make_hook(idx)))
            with torch.no_grad():
                trunk(**fwd_kwargs)
        finally:
            for h in handles:
                h.remove()

        missing = [idx for idx in qsa_indices if idx not in captured]
        if missing:
            raise RuntimeError(f"QSA forward hooks did not capture expected layers: {missing}")
        return [captured[idx] for idx in qsa_indices]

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

        h_dim = int(self.config.text_hidden_size)
        max_k = max((len(os_) for os_ in option_spans), default=1)
        q_vecs = taps[0].new_zeros((q_count, h_dim), dtype=torch.float32)
        o_vecs = taps[0].new_zeros((q_count, max_k, h_dim), dtype=torch.float32)
        opt_mask = torch.zeros((q_count, max_k), dtype=torch.bool, device=head_dev)
        q_num_opts = torch.zeros((q_count,), dtype=torch.long, device=head_dev)

        mixed_cache: dict[tuple[int, int], torch.Tensor] = {}
        scalar_mix = self.head.scalar_mix
        assert scalar_mix is not None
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
                q_vecs[qi] = self.head.span_pool.pool_spans(seq_h, [question_spans[qi]], role="question")[0]
                o_s = list(option_spans[qi])
                k_i = len(o_s)
                q_num_opts[qi] = k_i
                if k_i > 0:
                    o_vecs[qi, :k_i] = self.head.span_pool.pool_spans(seq_h, o_s, role="option")
                    opt_mask[qi, :k_i] = True

        logits = self.head.score_pooled(q_vecs, o_vecs, opt_mask, qt, q_num_opts)
        return {
            "logits": logits,
            "opt_mask": opt_mask,
            "q_types": qt,
            "q_num_opts": q_num_opts,
        }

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


__all__ = [
    "DEFAULT_QWEN4_MODEL_ID",
    "DEFAULT_QWEN4_QSA_LAYERS",
    "HerbQwen4Clef",
    "HerbQwen4ClefConfig",
    "QWEN4_CLEF_CONFIG_FILENAME",
    "QWEN4_CLEF_HEAD_FILENAME",
    "build_qwen4_clef_param_groups",
    "load_qwen4_clef_checkpoint",
    "prepare_qwen4_decision_batch",
    "resolve_qwen4_model_trunk",
    "resolve_qwen4_text_layers",
    "save_qwen4_clef_checkpoint",
]
