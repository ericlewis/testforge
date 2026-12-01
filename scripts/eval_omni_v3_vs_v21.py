#!/usr/bin/env python3
"""Head-to-Head Eval Harness: Herb-Omni v3 ("No-Bridge" Early-Fusion) vs Herb-Omni v2.1.

Evaluates a Herb-Omni v3 candidate across 4 apples-to-apples suites matching
`vp-evals`'s `v2.1.1` OOD cross-grade:
  - Suite A (`suite_text_zero_regression`): Exact numerical parity vs text anchor
    (`ericlewis/herb-150m@6bff1d3c`) with `images=None, audio=None` on canonical
    text probes (`ex418` 4 phrasings, nested `sky_color`, and `noul`/`choice`/`score`
    probes), plus optional full splits (`--v11-val`, `--negation-noul`,
    `--entity-other-sealed`).
  - Suite B (`suite_multi_image_box`): `multi_image_box_sealed_v1` (150 pairs with
    automatic DGX Spark bucket path remapping) + canonical TypeSafe Payload 2
    multi-image canary (`<shelf_liquids>`, `<water_molecule>`, `<jev_ph>`, `<ghs02>`).
  - Suite C (`suite_mm_ood`): Exact deterministic `seed=20261201` OOD slices on
    `lmms-lab/MME` (600 yes/no -> `noul`), `Lin-Chen/MMStar` (500 A/B/C/D -> `choice`),
    `decagon-ai/AudioDecisionBench-v0` (1,989 -> `choice`), and optional `--omni-av-parquet`,
    capturing raw uncalibrated logits (`calibrate=False`).
  - Suite D (`suite_unified_calibration`): Pure FP64 comparison of (i) uncalibrated,
    (ii) unified text temperature (`text_cal_a/b` across Vision + Audio + Text), and
    (iii) modality-specific temperature (`vision_cal_a/b`, `audio_cal_a/b`, `omni_cal_a/b`),
    testing whether No-Bridge Early-Fusion closes the modality-temperature gap.
  - Pure GO/NO-GO gate evaluator (`evaluate_omni_v3_gates`) + Markdown comparison
    renderer (`render_omni_v3_markdown`).
"""

from __future__ import annotations

import argparse
import contextlib
import inspect
import json
import math
import random
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator, Mapping, Sequence

import numpy as np
from PIL import Image, ImageDraw

from testforge.calibration.calibrator import LogCardinalityTemperatureCalibrator
from testforge.calibration.metrics import evaluate_predictions
from testforge.core.types import KIND_TO_TYPE_ID, softmax_np
from testforge.eval.multi_image_box_bench import (
    compute_box_iou,
    point_in_box,
    score_multi_image_box_predictions,
)


# ---------------------------------------------------------------------------
# Constants & Gate Thresholds
# ---------------------------------------------------------------------------

DEFAULT_TEXT_ANCHOR_REF = "ericlewis/herb-150m"
DEFAULT_TEXT_ANCHOR_REV = "6bff1d3c"
DEFAULT_SEALED_BOX_MANIFEST = "~/bucket/eval_harness/multi_image_box_sealed_v1/manifest_sealed_v1.jsonl"
DEFAULT_V21_ZERO_SHOT_BOX_ACC50 = 0.2833
DEFAULT_SEED = 20261201
HUB_BUCKET_PREFIX = "/home/ericlewis777_gmail_com/bucket/"

VALID_ARMS = ("gated_lora", "full_unfreeze", "ultravbert_warmstart")
VALID_SUITE_TOKENS = ("all", "text", "box", "mm", "cal")

DEFAULT_BASE_V114_BUCKET = "~/bucket/ablation_20261129/herb150m_v114_campaign_r2/release_v114_staged"
DEFAULT_OMNI_V21_BUCKET = "~/bucket/r3_omni_archive_20261130/stage_omni_v21_bf16"
DEFAULT_OMNI_V21_HF_REF = "ericlewis/herb-omni"

# GO / NO-GO thresholds (Founder Charter #132 / Eval Brief #135)
GATE_GATED_LORA_MAX_LOGIT_DIFF = 1e-5
GATE_FULL_UNFREEZE_MAX_V11_DROP_PP = 0.3
GATE_EX418_UNPAID_MAX = 0.25
GATE_BOX_MIN_ACC50 = 0.65
GATE_BOX_MIN_LIFT_PP = 30.0
GATE_BOX_MAX_ABSENT_FP = 0.10
GATE_PAYLOAD2_MIN_IOU = 0.50
GATE_MM_MIN_DELTA_PP = -1.0
GATE_CAL_MAX_UNIFIED_ECE = 0.06
GATE_CAL_MAX_CONF_MINUS_ACC = 0.08

# Exact 4-phrasing ex418 negation probe (matching scripts/grade_v115_candidate.py)
EX418_STATE = "Invoice #418 ($240.00) was paid on 2026-11-26 via ACH."
EX418_QUESTIONS: dict[str, dict[str, str]] = {
    "unpaid": {"type": "noul", "instructions": "Is the invoice unpaid?"},
    "paid": {"type": "noul", "instructions": "Is the invoice paid?"},
    "not_paid": {"type": "noul", "instructions": "Is the invoice not paid?"},
    "outstanding": {"type": "noul", "instructions": "Is the invoice still outstanding?"},
}
EX418_EXPECTED_TRUE: dict[str, bool] = {
    "unpaid": False,
    "paid": True,
    "not_paid": False,
    "outstanding": False,
}


# ---------------------------------------------------------------------------
# 1. Spark Triton Guard, Path Remapping & Model Lifecycle
# ---------------------------------------------------------------------------


def apply_spark_triton_guard() -> bool:
    """Disable Triton DSL op overrides on DGX Spark / GB10 when torch exposes the registry."""
    try:
        import torch
    except ImportError:
        return False

    if hasattr(torch, "_native") and hasattr(torch._native, "registry"):
        torch._native.registry.deregister_op_overrides(disable_dsl_names=["triton"])
        return True
    return False


@contextlib.contextmanager
def _inference_context() -> Iterator[None]:
    try:
        import torch

        with torch.inference_mode():
            yield
    except ImportError:
        yield


def remap_bucket_path(path: str | Path, *, home_dir: Path | None = None) -> str:
    """Remap hub `/home/ericlewis777_gmail_com/bucket/` prefix to local `~/bucket/` for DGX Spark portability."""
    raw = str(path)
    target_home = (home_dir if home_dir is not None else Path.home()).expanduser()
    local_prefix = str(target_home / "bucket") + "/"
    if raw.startswith(HUB_BUCKET_PREFIX):
        return local_prefix + raw[len(HUB_BUCKET_PREFIX) :]
    if raw.startswith("~/bucket/"):
        return local_prefix + raw[len("~/bucket/") :]
    if raw.startswith("~/"):
        return str(target_home / raw[2:])
    return raw


def is_omni_v3_trainable_dir(model_id_or_path: str | Path, *, home_dir: Path | None = None) -> bool:
    """Return True if `model_id_or_path` is a local Omni v3 delta dir (`omni_v3_trainable.safetensors`) or file."""
    p = Path(remap_bucket_path(model_id_or_path, home_dir=home_dir))
    if p.is_file() and p.name == "omni_v3_trainable.safetensors":
        return True
    return p.is_dir() and (p / "omni_v3_trainable.safetensors").is_file()


def _resolve_omni_v3_config_dict(
    cand_path: Path,
    sd: Mapping[str, Any],
) -> dict[str, Any]:
    """Resolve `HerbOmniV3Config` dict from `config.json`, `omni_v3_wave2_report.json`, or tensor shapes."""
    cdir = cand_path.parent if cand_path.is_file() else cand_path
    cfg_p = cdir / "config.json"
    if cfg_p.is_file():
        return json.loads(cfg_p.read_text(encoding="utf-8"))

    # Infer rank from lora_A tensor shapes as ground truth
    lora_a_keys = [k for k in sd.keys() if k.endswith(".lora_A")]
    inferred_rank = int(sd[lora_a_keys[0]].shape[0]) if lora_a_keys else 0
    lora_alpha = float(inferred_rank) if inferred_rank > 0 else 32.0
    default_img_toks = 64
    highres_toks = 144

    for rep_name in ("omni_v3_wave2_report.json", "omni_v3_pilot_report.json"):
        rp = cdir / rep_name
        if rp.is_file():
            rep = json.loads(rp.read_text(encoding="utf-8"))
            rcfg = rep.get("config") or {}
            if "modality_lora" in rcfg and "hidden_size" in rcfg:
                return dict(rcfg)
            if "lora_rank" in rcfg:
                inferred_rank = int(rcfg["lora_rank"])
            if "lora_alpha" in rcfg:
                lora_alpha = float(rcfg["lora_alpha"])
            if "default_image_tokens" in rcfg:
                default_img_toks = int(rcfg["default_image_tokens"])
            if "highres_image_tokens" in rcfg:
                highres_toks = int(rcfg["highres_image_tokens"])
            elif "highres_box_tokens" in rcfg:
                highres_toks = int(rcfg["highres_box_tokens"])
            break

    return {
        "fusion_mode": "early_inline",
        "hidden_size": 768,
        "num_hidden_layers": 24,
        "default_image_tokens": default_img_toks,
        "highres_box_tokens": highres_toks,
        "shared_state_dense_sdpa_max_len": 1024,
        "modality_lora": {"rank": inferred_rank, "alpha": lora_alpha},
    }


def _resolve_default_asset_ref(
    explicit: str | Path | None,
    bucket_default: str,
    fallback_ref: str,
    *,
    home_dir: Path | None = None,
) -> str:
    if explicit is not None and str(explicit).strip():
        return remap_bucket_path(explicit, home_dir=home_dir)
    bucket_path = Path(remap_bucket_path(bucket_default, home_dir=home_dir))
    if bucket_path.exists():
        return str(bucket_path)
    return fallback_ref


def _resample_audio_16k(wav: np.ndarray, sampling_rate: int) -> np.ndarray:
    arr = np.asarray(wav, dtype=np.float32)
    if arr.ndim > 1:
        arr = arr.mean(axis=-1)
    if int(sampling_rate) == 16000 or arr.size == 0:
        return arr
    new_len = max(1, int(round(arr.shape[0] * 16000.0 / float(sampling_rate))))
    x_old = np.linspace(0.0, 1.0, num=arr.shape[0], endpoint=False)
    x_new = np.linspace(0.0, 1.0, num=new_len, endpoint=False)
    return np.interp(x_new, x_old, arr).astype(np.float32)


def _coerce_pil_rgb(img: Any) -> Image.Image:
    if isinstance(img, Image.Image):
        return img.convert("RGB")
    if isinstance(img, (str, Path)):
        return Image.open(remap_bucket_path(img)).convert("RGB")
    raise TypeError(f"Unsupported image input type: {type(img).__name__}")


def _extract_placeholder_keys(text: str) -> list[str]:
    seen: set[str] = set()
    ordered: list[str] = []
    for k in re.findall(r"<([A-Za-z0-9_]+)>", text):
        if k not in seen:
            seen.add(k)
            ordered.append(k)
    return ordered


@dataclass
class _InlineSpanQuestion:
    question_type: int
    question_span: tuple[int, int]
    option_spans: tuple[tuple[int, int], ...]


@dataclass
class _InlineSpanRecord:
    questions: tuple[_InlineSpanQuestion, ...]


_HERB_TO_CLEF_TYPE = {0: 1, 1: 2, 2: 0}


def _find_placeholder_token_spans(
    tokenizer: Any,
    input_ids: Sequence[int],
    asset_keys: Sequence[str],
) -> list[tuple[str, int, int]]:
    """Find non-overlapping `(key, start, end)` token spans for `<key>` placeholders inside `input_ids`."""
    spans: list[tuple[str, int, int]] = []
    ids_list = list(input_ids)
    n = len(ids_list)
    for key in asset_keys:
        tag = f"<{key}>"
        candidates = [
            tokenizer.encode(tag, add_special_tokens=False),
            tokenizer.encode(" " + tag, add_special_tokens=False),
        ]
        found = False
        for pat in candidates:
            plen = len(pat)
            if plen == 0:
                continue
            for idx in range(0, n - plen + 1):
                if ids_list[idx : idx + plen] == pat:
                    spans.append((key, idx, idx + plen))
                    found = True
                    break
            if found:
                break
    spans.sort(key=lambda s: s[1])
    clean: list[tuple[str, int, int]] = []
    last_end = -1
    for sp in spans:
        if sp[1] >= last_end:
            clean.append(sp)
            last_end = sp[2]
    return clean


def _build_decision_tokens_and_spans(
    base_model: Any,
    tokenizer: Any,
    state: Any,
    question: str,
    options: Mapping[str, Any],
    *,
    kind: str = "choice",
    max_seq_len: int = 1536,
) -> tuple[list[int], tuple[int, int], list[tuple[int, int]], list[str], int]:
    """Build exact v1.1.4 `lean_start` token sequence and `(q_span, opt_spans)`."""
    opt_keys = list(options.keys())
    opt_pairs = [(k, options[k]) for k in opt_keys]
    raw_state_ids = base_model._tokenize_state(state, tokenizer=tokenizer)
    q_ids, o_ids = base_model._tokenize_question_and_options(question, opt_pairs, tokenizer=tokenizer)
    input_ids, q_span, o_spans, *_ = base_model._assemble_sequence(
        raw_state_ids,
        q_ids,
        o_ids,
        tokenizer=tokenizer,
        max_seq_len=max_seq_len,
        on_overflow="truncate",
        warn_on_truncate=False,
    )
    herb_type = 0 if kind == "choice" else (1 if kind == "score" else 2)
    return input_ids, q_span, list(o_spans), opt_keys, herb_type


def _score_decision_from_backbone_out(
    decision_head: Any,
    backbone_out: Any,
    q_span: tuple[int, int],
    o_spans: Sequence[tuple[int, int]],
    herb_type: int,
) -> Any:
    """Score `[K]` decision logits via `PortableHybridSetAttentionHead`."""
    import torch

    all_hs = backbone_out.hidden_states
    device = all_hs[-1].device
    qt_t = torch.tensor([herb_type], dtype=torch.long, device=device)
    if getattr(decision_head, "scalar_mix", None) is not None:
        mixed = decision_head.scalar_mix(all_hs, q_types=qt_t)
    else:
        mixed = all_hs[-1]
    clef_type = _HERB_TO_CLEF_TYPE[herb_type]
    rec = _InlineSpanRecord(
        questions=(
            _InlineSpanQuestion(
                question_type=clef_type,
                question_span=q_span,
                option_spans=tuple(o_spans),
            ),
        )
    )
    logits = decision_head.score_from_spans(mixed, [rec])
    return logits[0]


class HerbOmniV3EvalAdapter:
    """Evaluation adapter wrapping `HerbOmniV3` (`omni_v3_trainable.safetensors`) with `.decide()` / `.box()` / `.config`.

    Exposes the exact interface consumed by Suites A-D of `eval_omni_v3_vs_v21.py`:
      - `.config`: carries `cal_a`/`cal_b` from the base `v1.1.4` text anchor (plus optional modality cal params)
      - `.decide(...)`: returns exact FP32 raw `logits` + `probabilities` (`noul` key for `kind=='noul'`)
      - `.box(...)`: runs full-bidirectional (`attention_mask=None`) inline fusion with ALL target + exemplar
        `raw_vision_skips` wired into `SpatialBoxHeadV3`'s 4-ch border-suppressed cross-ref shortcut.
    """

    def __init__(
        self,
        model: Any,
        *,
        base_model: Any,
        tokenizer: Any,
        preproc_mod: Any,
        device: Any,
        v3_config_dict: Mapping[str, Any] | None = None,
    ) -> None:
        self.model = model
        self.base_model = base_model
        self.tokenizer = tokenizer
        self.preproc_mod = preproc_mod
        self.device = device
        self.v3_config_dict = dict(v3_config_dict or {})
        self.config = getattr(base_model, "config", None)

    def _encode_image(self, img: Image.Image, key: str, *, high_res: bool) -> tuple[Any, Any]:
        import torch

        vdtype = next(self.model.vision_encoder.parameters()).dtype
        p_cap = 512 if high_res else 256
        pv, pm, shapes = self.preproc_mod.preprocess_siglip2_naflex_images(
            [img], patch_size=16, max_num_patches=p_cap, device=self.device, dtype=vdtype
        )
        with torch.no_grad():
            vis_out = self.model.vision_encoder(
                pixel_values=pv, pixel_attention_mask=pm, spatial_shapes=shapes
            ).last_hidden_state
        hp, wp = int(shapes[0, 0].item()), int(shapes[0, 1].item())
        proj_dtype = next(self.model.vision_projector.parameters()).dtype
        vis_patches = vis_out[0].to(dtype=proj_dtype)
        return self.model.prepare_vision_span(key, vis_patches, (hp, wp), high_res=high_res)

    def _encode_audio(self, wav: np.ndarray, key: str, *, sampling_rate: int = 16000) -> Any:
        import torch

        wav_16k = _resample_audio_16k(wav, sampling_rate)
        adtype = next(self.model.audio_encoder.parameters()).dtype
        mels, actual_frames = self.preproc_mod.dasheng_log_mel_spectrogram(
            [wav_16k], sampling_rate=16000, device=self.device, dtype=adtype
        )
        with torch.no_grad():
            enc_hidden = self.model.audio_encoder(mels)
        proj_dtype = next(self.model.audio_projector.parameters()).dtype
        return self.model.prepare_audio_span(
            key, enc_hidden[0].to(dtype=proj_dtype), actual_mel_frames=actual_frames[0]
        )

    @staticmethod
    def _prepend_placeholders(state: Any, missing_keys: Sequence[str]) -> Any:
        if not missing_keys:
            return state
        prefix = " ".join(f"<{k}>" for k in missing_keys)
        if state is None or state == "":
            return prefix
        if isinstance(state, str):
            return f"{prefix}\n{state}"
        if isinstance(state, Mapping):
            out = dict(state)
            out["_media"] = prefix
            return out
        return f"{prefix}\n{state}"

    def _normalize_media_inputs(
        self,
        state: Any,
        question: str,
        *,
        images: Any = None,
        audio: Any = None,
        sampling_rate: int = 16000,
    ) -> tuple[Any, list[tuple[str, Image.Image]], list[tuple[str, np.ndarray, int]]]:
        combined_text = f"{state if isinstance(state, str) else json.dumps(state, default=str)}\n{question}"
        existing_keys = _extract_placeholder_keys(combined_text)
        used_keys: set[str] = set()
        missing_keys: list[str] = []

        img_items: list[tuple[str, Image.Image]] = []
        if images is not None:
            if isinstance(images, Mapping):
                for k, v in images.items():
                    key = str(k)
                    img_items.append((key, _coerce_pil_rgb(v)))
                    used_keys.add(key)
                    if key not in existing_keys:
                        missing_keys.append(key)
            else:
                raw_list = list(images) if isinstance(images, (list, tuple)) else [images]
                avail_keys = [k for k in existing_keys if k not in used_keys]
                for idx, v in enumerate(raw_list):
                    if idx < len(avail_keys):
                        key = avail_keys[idx]
                    else:
                        key = "image" if len(raw_list) == 1 and "image" not in used_keys else f"img_{idx}"
                        missing_keys.append(key)
                    img_items.append((key, _coerce_pil_rgb(v)))
                    used_keys.add(key)

        aud_items: list[tuple[str, np.ndarray, int]] = []
        if audio is not None:
            if isinstance(audio, Mapping) and "array" not in audio:
                for k, v in audio.items():
                    key = str(k)
                    if isinstance(v, tuple) and len(v) == 2:
                        wav, sr = np.asarray(v[0], dtype=np.float32), int(v[1])
                    else:
                        wav, sr = np.asarray(v, dtype=np.float32), int(sampling_rate)
                    aud_items.append((key, wav, sr))
                    used_keys.add(key)
                    if key not in existing_keys:
                        missing_keys.append(key)
            else:
                if isinstance(audio, Mapping) and "array" in audio:
                    raw_aud = [(np.asarray(audio["array"], dtype=np.float32), int(audio.get("sampling_rate", sampling_rate)))]
                elif isinstance(audio, tuple) and len(audio) == 2 and not isinstance(audio[0], (tuple, list)):
                    raw_aud = [(np.asarray(audio[0], dtype=np.float32), int(audio[1]))]
                elif isinstance(audio, list) and audio and isinstance(audio[0], (np.ndarray, list, tuple)):
                    raw_aud = [
                        (np.asarray(a[0], dtype=np.float32), int(a[1]))
                        if isinstance(a, tuple) and len(a) == 2
                        else (np.asarray(a, dtype=np.float32), int(sampling_rate))
                        for a in audio
                    ]
                else:
                    raw_aud = [(np.asarray(audio, dtype=np.float32), int(sampling_rate))]
                avail_keys = [k for k in existing_keys if k not in used_keys]
                for idx, (wav, sr) in enumerate(raw_aud):
                    if idx < len(avail_keys):
                        key = avail_keys[idx]
                    else:
                        key = "audio" if len(raw_aud) == 1 and "audio" not in used_keys else f"aud_{idx}"
                        missing_keys.append(key)
                    aud_items.append((key, wav, sr))
                    used_keys.add(key)

        updated_state = self._prepend_placeholders(state, missing_keys)
        return updated_state, img_items, aud_items

    def _calibrate_logits(self, logits_np: np.ndarray, kind: str) -> np.ndarray:
        params = extract_model_calibration_params(self.config)
        cal_a = params.get("cal_a") or [0.0, 0.0, 0.0]
        cal_b = params.get("cal_b") or [0.0, 0.0, 0.0]
        type_id = KIND_TO_TYPE_ID.get(kind, 0)
        a = float(cal_a[type_id]) if type_id < len(cal_a) else 0.0
        b = float(cal_b[type_id]) if type_id < len(cal_b) else 0.0
        if a == 0.0 and b == 0.0:
            return softmax_np(logits_np)
        cal = LogCardinalityTemperatureCalibrator(a=np.array(cal_a, dtype=np.float64), b=np.array(cal_b, dtype=np.float64))
        return cal.calibrate_single(logits_np.astype(np.float64), type_id=type_id)

    def decide(
        self,
        state: Any,
        question: str,
        options: Any = None,
        *,
        kind: str = "choice",
        orders: int = 1,
        calibrate: bool = False,
        images: Any = None,
        audio: Any = None,
        sampling_rate: int = 16000,
        high_res: bool = False,
    ) -> dict[str, Any]:
        import torch

        del orders  # single-order canonical inline pass
        updated_state, img_items, aud_items = self._normalize_media_inputs(
            state, question, images=images, audio=audio, sampling_rate=sampling_rate
        )
        media_spans: list[Any] = []
        for k, im in img_items:
            span, _ = self._encode_image(im, k, high_res=high_res)
            media_spans.append(span)
        for k, wav, sr in aud_items:
            media_spans.append(self._encode_audio(wav, k, sampling_rate=sr))

        if kind == "noul" and options is None:
            opts_norm: Any = {"true": "Yes", "false": "No"}
        elif isinstance(options, list):
            opts_norm = {str(i): opt for i, opt in enumerate(options)}
        else:
            opts_norm = options if options is not None else {}

        input_ids, q_span, o_spans, opt_keys, herb_type = _build_decision_tokens_and_spans(
            self.base_model, self.tokenizer, updated_state, question, opts_norm, kind=kind
        )
        asset_keys = [ms.key for ms in media_spans]
        placeholders = _find_placeholder_token_spans(self.tokenizer, input_ids, asset_keys) if asset_keys else []
        ids_t = torch.tensor(input_ids, dtype=torch.long, device=self.device)
        with torch.inference_mode():
            out = self.model.forward_inline(
                input_ids=ids_t,
                placeholder_spans=placeholders,
                media_spans=media_spans,
                output_hidden_states=True,
            )
            if out["spliced"] is not None:
                q_span_s = out["spliced"].remap_span(*q_span)
                o_spans_s = [out["spliced"].remap_span(*sp) for sp in o_spans]
            else:
                q_span_s, o_spans_s = q_span, o_spans
            logits_t = _score_decision_from_backbone_out(
                self.model.decision_head, out["backbone_output"], q_span_s, o_spans_s, herb_type
            )
        logits_np = logits_t.detach().float().cpu().numpy().astype(np.float64)
        probs_np = self._calibrate_logits(logits_np, kind) if calibrate else softmax_np(logits_np)

        logits_map = {str(k): float(v) for k, v in zip(opt_keys, logits_np.tolist())}
        probs_map = {str(k): float(v) for k, v in zip(opt_keys, probs_np.tolist())}
        res: dict[str, Any] = {"probabilities": probs_map, "logits": logits_map}
        if kind == "noul" and "true" in probs_map:
            res["noul"] = float(probs_map["true"])
        return res

    def box(
        self,
        state: Any,
        instructions: str,
        *,
        images: Sequence[Any] | None = None,
        assets: Mapping[str, Any] | None = None,
        high_res: bool = True,
    ) -> dict[str, Any]:
        import torch

        asset_map: dict[str, Image.Image] = {}
        if assets is not None:
            for k, v in assets.items():
                asset_map[str(k)] = _coerce_pil_rgb(v)
        elif images is not None:
            raw_imgs = list(images)
            default_keys = ["scene", "exemplar"] + [f"ref_{i}" for i in range(2, len(raw_imgs))]
            for k, v in zip(default_keys, raw_imgs):
                asset_map[k] = _coerce_pil_rgb(v)
        if not asset_map:
            raise ValueError("HerbOmniV3EvalAdapter.box requires at least one image in `assets` or `images`.")

        state_str = state if isinstance(state, str) else json.dumps(state, default=str)
        state_keys = [k for k in _extract_placeholder_keys(state_str) if k in asset_map]
        if state_keys:
            target_key = state_keys[0]
        else:
            for preferred in ("scene", "scene_image", "shelf_liquids"):
                if preferred in asset_map:
                    target_key = preferred
                    break
            else:
                target_key = next(iter(asset_map.keys()))

        instr_keys = [k for k in _extract_placeholder_keys(str(instructions)) if k in asset_map and k != target_key]
        exemplar_keys = instr_keys if instr_keys else [k for k in asset_map.keys() if k != target_key]
        ordered_keys = [target_key, *exemplar_keys]

        media_spans: list[Any] = []
        raw_vision_skips: dict[str, Any] = {}
        for idx, k in enumerate(ordered_keys):
            span, raw_skip = self._encode_image(asset_map[k], k, high_res=(True if idx == 0 else False))
            media_spans.append(span)
            raw_vision_skips[k] = raw_skip

        prompt_parts: list[str] = []
        if f"<{target_key}>" not in state_str:
            prompt_parts.append(f"SCENE: <{target_key}>")
        prompt_parts.append(state_str)
        instr_str = str(instructions)
        for ek in exemplar_keys:
            if f"<{ek}>" not in instr_str and f"<{ek}>" not in state_str:
                instr_str = f"<{ek}> {instr_str}"
        prompt_parts.append(f"QUERY: {instr_str}")
        prompt = "\n".join(p for p in prompt_parts if p)

        input_ids = self.tokenizer.encode(prompt, add_special_tokens=True)
        placeholders = _find_placeholder_token_spans(self.tokenizer, input_ids, ordered_keys)
        ids_t = torch.tensor(input_ids, dtype=torch.long, device=self.device)
        with torch.inference_mode():
            out = self.model.forward_inline(
                input_ids=ids_t,
                placeholder_spans=placeholders,
                media_spans=media_spans,
                raw_vision_skips=raw_vision_skips,
                target_box_key=target_key,
                attention_mask=None,  # Full-bidirectional attention (#175)
            )
        bout = out["box_output"]
        pred_box = bout["box"].detach().float().cpu().tolist()
        conf = float(bout["confidence"].detach().float().cpu().item())
        return {"box": [float(x) for x in pred_box], "confidence": max(0.0, min(1.0, conf))}


def load_omni_v3_trainable_candidate(
    cand_dir: str | Path,
    *,
    base_v114: str | Path | None = None,
    base_v114_rev: str | None = None,
    omni_v21: str | Path | None = None,
    device: str = "cuda",
) -> HerbOmniV3EvalAdapter:
    """Reconstruct `HerbOmniV3` from an `omni_v3_trainable.safetensors` delta directory and wrap in `HerbOmniV3EvalAdapter`."""
    apply_spark_triton_guard()
    import importlib.util
    import sys
    import torch
    from safetensors.torch import load_file
    from transformers import AutoModel, AutoModelForMultipleChoice, AutoTokenizer

    from testforge.modeling.herb_omni_v3 import HerbOmniV3, HerbOmniV3Config

    cpath = Path(remap_bucket_path(cand_dir))
    ckpt_file = cpath if cpath.is_file() else (cpath / "omni_v3_trainable.safetensors")
    sd = load_file(str(ckpt_file), device="cpu")
    cfg_dict = _resolve_omni_v3_config_dict(cpath, sd)
    cfg_v3 = HerbOmniV3Config.from_dict(cfg_dict)
    use_lora = cfg_v3.modality_lora.rank > 0

    base_ref = _resolve_default_asset_ref(base_v114, DEFAULT_BASE_V114_BUCKET, DEFAULT_TEXT_ANCHOR_REF)
    omni_ref = _resolve_default_asset_ref(omni_v21, DEFAULT_OMNI_V21_BUCKET, DEFAULT_OMNI_V21_HF_REF)

    base_kw: dict[str, Any] = {"trust_remote_code": True, "attn_implementation": "sdpa"}
    if base_v114_rev and not Path(base_ref).exists():
        base_kw["revision"] = base_v114_rev

    tokenizer = AutoTokenizer.from_pretrained(base_ref)
    m114 = AutoModelForMultipleChoice.from_pretrained(base_ref, **base_kw).to(device).eval()
    m21 = AutoModel.from_pretrained(omni_ref, trust_remote_code=True).to(device).eval()
    m21.vision_encoder.eval()
    m21.audio_encoder.eval()

    # Load SigLIP2 / Dasheng media preprocessors from the already-loaded omni_v21 module
    preproc_mod: Any = sys.modules.get(m21.__class__.__module__)
    if preproc_mod is None or not hasattr(preproc_mod, "preprocess_siglip2_naflex_images"):
        omni_path = Path(omni_ref)
        if (omni_path / "modeling_herb_mm.py").is_file():
            spec = importlib.util.spec_from_file_location("herb_mm_preproc_eval", str(omni_path / "modeling_herb_mm.py"))
            assert spec and spec.loader
            preproc_mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(preproc_mod)
        else:
            raise RuntimeError(f"Could not locate media preprocessor module for {omni_ref}")

    model = HerbOmniV3(
        cfg_v3,
        backbone=m114.backbone,
        vision_encoder=m21.vision_encoder,
        audio_encoder=m21.audio_encoder,
        decision_head=m114.head,
        attach_lora=use_lora,
    ).to(device)

    _, unexpected = model.load_state_dict(sd, strict=False)
    if unexpected:
        raise ValueError(f"Unexpected keys loading {ckpt_file}: {unexpected[:10]}")
    model.eval()
    return HerbOmniV3EvalAdapter(
        model,
        base_model=m114,
        tokenizer=tokenizer,
        preproc_mod=preproc_mod,
        device=torch.device(device),
        v3_config_dict=cfg_dict,
    )


def load_herb_model(
    model_id_or_path: str,
    *,
    revision: str | None = None,
    device: str = "cuda",
    base_v114: str | Path | None = None,
    base_v114_rev: str | None = None,
    omni_v21: str | Path | None = None,
) -> Any:
    """Load a Herb/Herb-Omni AutoModelForMultipleChoice or native `omni_v3_trainable.safetensors` candidate."""
    if is_omni_v3_trainable_dir(model_id_or_path):
        return load_omni_v3_trainable_candidate(
            model_id_or_path,
            base_v114=base_v114,
            base_v114_rev=base_v114_rev,
            omni_v21=omni_v21,
            device=device,
        )
    apply_spark_triton_guard()
    import torch
    from transformers import AutoModelForMultipleChoice

    kwargs: dict[str, Any] = {
        "trust_remote_code": True,
        "dtype": torch.bfloat16,
    }
    if revision:
        kwargs["revision"] = revision
    model = AutoModelForMultipleChoice.from_pretrained(model_id_or_path, **kwargs)
    return model.to(device).eval()


def unload_herb_model(model: Any) -> None:
    """Release model reference and flush CUDA cache if available."""
    del model
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except ImportError:
        pass


def parse_suite_selection(suites_arg: str) -> set[str]:
    """Parse `--suites all|text|box|mm|cal` (or comma-separated list) into canonical suite names."""
    tokens = [tok.strip().lower() for tok in str(suites_arg).split(",") if tok.strip()]
    if not tokens or "all" in tokens:
        return {"text", "box", "mm", "cal"}
    invalid = [t for t in tokens if t not in VALID_SUITE_TOKENS]
    if invalid:
        raise ValueError(f"Unsupported suite(s): {invalid}; expected subset of {VALID_SUITE_TOKENS}")
    return set(tokens)


# ---------------------------------------------------------------------------
# 2. Shared Schema, Logit Extraction & Text Dataset Helpers
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class TextProbeSpec:
    probe_id: str
    group: str  # "ex418" | "sky_color" | "canonical"
    qid: str
    kind: str  # "noul" | "choice" | "score"
    state: Any
    question: str
    options: Any
    option_keys: tuple[str, ...]
    expected_label: str


@dataclass(frozen=True)
class ParsedTextRow:
    row_id: str
    workflow: str
    qid: str
    kind: str
    state: Any
    question: str
    options: Any
    option_keys: tuple[str, ...]
    gold_probs: tuple[float, ...]
    gold_label: str


@dataclass(frozen=True)
class EvalMMItem:
    item_id: str
    benchmark: str  # "mme" | "mmstar" | "adb_v0" | "omni_av"
    modality: str  # "vision" | "audio" | "omni_av"
    kind: str  # "noul" | "choice" | "score"
    state: Any
    question: str
    options: Any
    option_keys: tuple[str, ...]
    gold_probs: tuple[float, ...]
    gold_label: str
    images: Any = None
    audio: Any = None
    sampling_rate: int = 16000


def _maybe_json_loads(val: Any) -> Any:
    if isinstance(val, str):
        return json.loads(val)
    return val


def _canonical_sky_color_payload() -> dict[str, Any]:
    """Exact Payload 1 (`sky_color` nested JSON criteria) matching scripts/verify_typesafe_parity.py."""
    return {
        "state": {
            "observation": "Clear bright blue midday sky over Zurich with zero cloud cover and crisp mountain visibility.",
            "sensor": {"lux": 84000, "cloud_okta": 0, "visibility_km": 35},
        },
        "questions": {
            "sky_color": {
                "type": "choice",
                "instructions": "Based on the weather observation, which color best describes the sky?",
                "criteria": {
                    "blue": {
                        "label": "Blue",
                        "description": "Clear daytime sky with minimal or zero cloud cover.",
                        "hints": ["clear", "midday", "sunny"],
                    },
                    "gray": {
                        "label": "Gray",
                        "description": "Overcast, stormy, or heavily clouded daytime sky.",
                        "hints": ["overcast", "clouds", "fog"],
                    },
                    "orange": {
                        "label": "Orange / Red",
                        "description": "Sunrise, sunset, or hazy twilight sky.",
                        "hints": ["sunset", "dusk", "dawn"],
                    },
                    "black": {
                        "label": "Black",
                        "description": "Dark nighttime sky.",
                        "hints": ["night", "midnight"],
                    },
                },
            },
            "is_clear": {
                "type": "noul",
                "instructions": "Is the sky reported as clear with no clouds?",
                "criteria": {
                    "true": {"summary": "Clear sky", "conditions": ["zero cloud cover", "unobstructed"]},
                    "false": {"summary": "Not clear", "conditions": ["cloudy", "overcast", "foggy"]},
                },
            },
            "visibility": {
                "type": "score",
                "instructions": "Rate the reported atmospheric visibility from poor (0) to excellent (2).",
                "criteria": [
                    {"tier": "poor", "range_km": "< 2 km", "description": "Heavy fog or dense smoke."},
                    {"tier": "moderate", "range_km": "2 - 10 km", "description": "Light haze or scattered mist."},
                    {"tier": "excellent", "range_km": "> 10 km", "description": "Crisp long-range visibility."},
                ],
            },
        },
    }


def build_canonical_text_probes() -> list[TextProbeSpec]:
    """Deterministic canonical text probes covering ex418, nested sky_color, and noul/choice/score."""
    probes: list[TextProbeSpec] = []

    # 1. ex418 4 phrasings
    for qid, qspec in EX418_QUESTIONS.items():
        probes.append(
            TextProbeSpec(
                probe_id=f"ex418_{qid}",
                group="ex418",
                qid=qid,
                kind="noul",
                state=EX418_STATE,
                question=qspec["instructions"],
                options=None,
                option_keys=("true", "false"),
                expected_label="true" if EX418_EXPECTED_TRUE[qid] else "false",
            )
        )

    # 2. Nested sky_color (choice, noul, score)
    p1 = _canonical_sky_color_payload()
    p1_qs = p1["questions"]
    probes.append(
        TextProbeSpec(
            probe_id="sky_color_choice",
            group="sky_color",
            qid="sky_color",
            kind="choice",
            state=p1["state"],
            question=p1_qs["sky_color"]["instructions"],
            options=p1_qs["sky_color"]["criteria"],
            option_keys=("blue", "gray", "orange", "black"),
            expected_label="blue",
        )
    )
    probes.append(
        TextProbeSpec(
            probe_id="sky_color_is_clear",
            group="sky_color",
            qid="is_clear",
            kind="noul",
            state=p1["state"],
            question=p1_qs["is_clear"]["instructions"],
            options=p1_qs["is_clear"]["criteria"],
            option_keys=("true", "false"),
            expected_label="true",
        )
    )
    probes.append(
        TextProbeSpec(
            probe_id="sky_color_visibility",
            group="sky_color",
            qid="visibility",
            kind="score",
            state=p1["state"],
            question=p1_qs["visibility"]["instructions"],
            options=p1_qs["visibility"]["criteria"],
            option_keys=("0", "1", "2"),
            expected_label="2",
        )
    )

    # 3. Canonical noul / choice / score probes across diverse primitives
    probes.append(
        TextProbeSpec(
            probe_id="canon_noul_outage",
            group="canonical",
            qid="is_healthy",
            kind="noul",
            state={"service": "payments-api", "error_rate_pct": 18.4, "p99_ms": 4200, "status": "degraded"},
            question="Is the payments-api service currently operating normally?",
            options=None,
            option_keys=("true", "false"),
            expected_label="false",
        )
    )
    probes.append(
        TextProbeSpec(
            probe_id="canon_choice_triage",
            group="canonical",
            qid="route_team",
            kind="choice",
            state="Customer reports duplicate credit card charge of $49.00 on monthly statement #9921.",
            question="Which support queue should handle this ticket?",
            options={
                "billing": "Payment processing, invoices, refunds, and duplicate charges.",
                "security": "Account compromise, unauthorized login, or phishing reports.",
                "shipping": "Physical package delivery, tracking numbers, and lost parcels.",
                "other": "Unrelated requests not matching the above queues.",
            },
            option_keys=("billing", "security", "shipping", "other"),
            expected_label="billing",
        )
    )
    probes.append(
        TextProbeSpec(
            probe_id="canon_score_urgency",
            group="canonical",
            qid="urgency",
            kind="score",
            state="Production primary database disk utilization reached 99.6%; write queries are failing with ENOSPC.",
            question="Rate the operational severity from 0 (informational) to 3 (critical outage).",
            options=[
                "0 - Informational / no customer impact",
                "1 - Minor / workaround available",
                "2 - High / degraded performance",
                "3 - Critical / active production outage",
            ],
            option_keys=("0", "1", "2", "3"),
            expected_label="3",
        )
    )
    return probes


def _extract_probs_from_answer(
    ans: Mapping[str, Any],
    kind: str,
    option_keys: Sequence[str],
) -> list[float]:
    """Extract normalized probability vector aligned strictly with `option_keys`."""
    if kind == "noul":
        if "noul" in ans:
            p_true = float(ans["noul"])
        elif isinstance(ans.get("probabilities"), Mapping) and "true" in ans["probabilities"]:
            p_true = float(ans["probabilities"]["true"])
        elif "score" in ans and isinstance(ans["score"], (int, float)):
            p_true = float(ans["score"])
        else:
            p_true = 0.5
        p_true = max(0.0, min(1.0, p_true))
        p_map = {"true": p_true, "false": 1.0 - p_true}
        return [float(p_map[k]) for k in option_keys]

    pmap = ans.get("probabilities")
    if isinstance(pmap, Mapping):
        raw = [max(0.0, float(pmap.get(k, 0.0))) for k in option_keys]
        tot = sum(raw)
        if tot > 0.0:
            return [v / tot for v in raw]
    return [1.0 / len(option_keys)] * len(option_keys)


def _extract_logits_from_answer(
    ans: Mapping[str, Any],
    probs: Sequence[float],
    option_keys: Sequence[str],
) -> tuple[list[float], str]:
    """Extract exact raw logits if returned by `ans`, else centered FP64 log-probabilities."""
    raw_lg = ans.get("logits")
    if isinstance(raw_lg, Mapping) and all(k in raw_lg for k in option_keys):
        return [float(raw_lg[k]) for k in option_keys], "raw"
    if isinstance(raw_lg, Sequence) and not isinstance(raw_lg, (str, bytes)) and len(raw_lg) == len(option_keys):
        return [float(x) for x in raw_lg], "raw"
    log_p = [math.log(max(float(p), 1e-12)) for p in probs]
    mean_lp = sum(log_p) / max(1, len(log_p))
    return [v - mean_lp for v in log_p], "log_prob_centered"


def _try_extract_internal_raw_logits(
    model: Any,
    requests: Sequence[Mapping[str, Any]],
    *,
    batch_size: int = 32,
    high_res: bool = False,
) -> list[list[float]] | None:
    """Attempt direct raw logit extraction on Herb/Herb-Omni models exposing `_prepare_question_spec` + `_run_chunked_passes`."""
    required = ("_tokenize_state", "_prepare_question_spec", "_run_chunked_passes")
    if not all(hasattr(model, attr) for attr in required):
        return None
    try:
        all_passes: list[Any] = []
        meta_rows: list[tuple[list[str], list[str], int]] = []
        for req in requests:
            images = req.get("images")
            audio = req.get("audio")
            sr = int(req.get("sampling_rate", 16000))
            raw_state_ids = model._tokenize_state(req.get("state"))
            if hasattr(model, "_build_media_context_ext"):
                prefix, vis_grids, aud_seq, use_vis, use_aud = model._build_media_context_ext(
                    images=images,
                    audio=audio,
                    sampling_rate=sr,
                    high_res=high_res,
                )
                inferred, meta, q_passes = model._prepare_question_spec(
                    raw_state_ids,
                    question=req["question"],
                    options=req.get("options"),
                    kind=req["kind"],
                    orders=1,
                    media_prefix=prefix,
                    vis_grids=vis_grids,
                    aud_seq=aud_seq,
                    use_vision=use_vis,
                    use_audio=use_aud,
                )
            elif hasattr(model, "_build_media_context"):
                prefix, vis_grids, use_vis, use_aud = model._build_media_context(
                    images=images,
                    audio=audio,
                    sampling_rate=sr,
                    high_res=high_res,
                )
                inferred, meta, q_passes = model._prepare_question_spec(
                    raw_state_ids,
                    question=req["question"],
                    options=req.get("options"),
                    kind=req["kind"],
                    orders=1,
                    media_prefix=prefix,
                    vis_grids=vis_grids,
                    use_vision=use_vis,
                    use_audio=use_aud,
                )
            else:
                # Text-only HerbForDecisions (`ericlewis/herb-150m`) without media context helper
                if images is not None or audio is not None:
                    return None
                inferred, meta, q_passes = model._prepare_question_spec(
                    raw_state_ids,
                    question=req["question"],
                    options=req.get("options"),
                    kind=req["kind"],
                    orders=1,
                )
            if inferred == "choice":
                ordered_keys = list(meta["perm_keys"][0])
            elif inferred == "noul":
                ordered_keys = ["true", "false"]
            else:
                ordered_keys = list(meta["keys"])
            start = len(all_passes)
            all_passes.extend(q_passes)
            meta_rows.append((ordered_keys, list(req["option_keys"]), start))

        with _inference_context():
            pass_logits = model._run_chunked_passes(
                all_passes,
                batch_size=batch_size,
                max_batch_tokens=32768,
                calibrate=False,
            )

        aligned_logits: list[list[float]] = []
        for ordered_keys, target_keys, s in meta_rows:
            vec = pass_logits[s].detach().float().cpu().tolist()
            if len(vec) != len(ordered_keys):
                return None
            key_to_val = {k: float(v) for k, v in zip(ordered_keys, vec)}
            if not all(k in key_to_val for k in target_keys):
                return None
            aligned_logits.append([key_to_val[k] for k in target_keys])
        return aligned_logits
    except Exception:
        return None


def _call_decide_batch_compat(
    model: Any,
    requests: Sequence[Mapping[str, Any]],
    *,
    orders: int = 1,
    batch_size: int = 32,
    calibrate: bool = True,
    high_res: bool = False,
) -> list[dict[str, Any]]:
    """Invoke `model.decide_batch` (or fallback to per-item `model.decide`) respecting model signatures."""
    if not requests:
        return []

    if hasattr(model, "decide_batch"):
        sig = inspect.signature(model.decide_batch)
        params = sig.parameters
        has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
        kwargs: dict[str, Any] = {}
        if has_var_kw or "orders" in params:
            kwargs["orders"] = int(orders)
        if has_var_kw or "batch_size" in params:
            kwargs["batch_size"] = int(batch_size)
        if has_var_kw or "calibrate" in params:
            kwargs["calibrate"] = bool(calibrate)
        if (has_var_kw or "high_res" in params) and high_res:
            kwargs["high_res"] = True

        clean_reqs: list[dict[str, Any]] = []
        for r in requests:
            item: dict[str, Any] = {
                "state": r["state"],
                "question": r["question"],
                "options": r.get("options"),
                "kind": r["kind"],
            }
            if r.get("images") is not None:
                item["images"] = r["images"]
            if r.get("audio") is not None:
                item["audio"] = r["audio"]
                item["sampling_rate"] = int(r.get("sampling_rate", 16000))
            clean_reqs.append(item)

        with _inference_context():
            outs = model.decide_batch(clean_reqs, **kwargs)
        if len(outs) != len(requests):
            raise ValueError(f"decide_batch returned {len(outs)} results for {len(requests)} requests")
        return list(outs)

    if hasattr(model, "decide"):
        sig = inspect.signature(model.decide)
        params = sig.parameters
        has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
        outs = []
        with _inference_context():
            for r in requests:
                dkw: dict[str, Any] = {"kind": r["kind"]}
                if r.get("options") is not None:
                    dkw["options"] = r["options"]
                if has_var_kw or "orders" in params:
                    dkw["orders"] = int(orders)
                if has_var_kw or "calibrate" in params:
                    dkw["calibrate"] = bool(calibrate)
                if r.get("images") is not None and (has_var_kw or "images" in params):
                    dkw["images"] = r["images"]
                if r.get("audio") is not None and (has_var_kw or "audio" in params):
                    dkw["audio"] = r["audio"]
                if r.get("audio") is not None and (has_var_kw or "sampling_rate" in params):
                    dkw["sampling_rate"] = int(r.get("sampling_rate", 16000))
                if high_res and (has_var_kw or "high_res" in params):
                    dkw["high_res"] = True
                outs.append(model.decide(r["state"], r["question"], **dkw))
        return outs

    raise AttributeError("Model must implement `decide_batch` or `decide`.")


def parse_text_record_to_rows(obj: Mapping[str, Any]) -> list[ParsedTextRow]:
    """Parse one JSONL or Parquet text record (`state`, `questions`, `gold`) into `ParsedTextRow` objects."""
    row_id = str(obj.get("id", ""))
    workflow = str(obj.get("workflow", "default"))
    state = obj.get("state")

    qmap = _maybe_json_loads(obj["questions"])
    gmap = _maybe_json_loads(obj["gold"])
    if not isinstance(qmap, Mapping) or not isinstance(gmap, Mapping):
        return []

    parsed: list[ParsedTextRow] = []
    for qk, qv in qmap.items():
        if qk not in gmap or not isinstance(qv, Mapping):
            continue
        gv = gmap[qk]
        if not isinstance(gv, Mapping):
            continue

        qt = str(qv.get("type") or gv.get("type") or "").lower()
        if not qt:
            qt = "noul" if "noul" in gv else "choice"
        if qt == "verify":
            qt = "noul"

        crit = qv.get("options", qv.get("criteria", qv.get("levels")))
        question_text = str(qv.get("instructions", qv.get("question", qk)))

        if qt == "noul":
            if "noul" in gv:
                p_true = float(gv["noul"])
            elif isinstance(gv.get("probabilities"), Mapping) and "true" in gv["probabilities"]:
                p_true = float(gv["probabilities"]["true"])
            else:
                continue
            p_true = max(0.0, min(1.0, p_true))
            option_keys = ("true", "false")
            gold_probs = (p_true, 1.0 - p_true)
            gold_label = "true" if p_true >= 0.5 else "false"
        else:
            gprobs = gv.get("probabilities")
            if isinstance(crit, list):
                keys_list = [str(i) for i in range(len(crit))]
            elif isinstance(crit, Mapping):
                keys_list = [str(k) for k in crit.keys()]
            elif isinstance(gprobs, Mapping):
                keys_list = [str(k) for k in gprobs.keys()]
            else:
                continue
            if not keys_list:
                continue

            if isinstance(gprobs, Mapping) and gprobs:
                raw_probs = [max(0.0, float(gprobs.get(k, 0.0))) for k in keys_list]
                tot = sum(raw_probs)
                if tot <= 0.0:
                    continue
                norm_probs = [p / tot for p in raw_probs]
            elif "choice" in gv and str(gv["choice"]) in keys_list:
                chosen = str(gv["choice"])
                norm_probs = [1.0 if k == chosen else 0.0 for k in keys_list]
            else:
                continue

            option_keys = tuple(keys_list)
            gold_probs = tuple(norm_probs)
            if "choice" in gv and str(gv["choice"]) in option_keys:
                gold_label = str(gv["choice"])
            else:
                best_idx = max(range(len(gold_probs)), key=lambda i: gold_probs[i])
                gold_label = option_keys[best_idx]

        parsed.append(
            ParsedTextRow(
                row_id=row_id,
                workflow=workflow,
                qid=str(qk),
                kind=qt,
                state=state,
                question=question_text,
                options=crit,
                option_keys=option_keys,
                gold_probs=gold_probs,
                gold_label=gold_label,
            )
        )
    return parsed


def load_text_split_rows(path: Path) -> list[ParsedTextRow]:
    """Load `ParsedTextRow` rows from either `.jsonl` or `.parquet`."""
    suffix = path.suffix.lower()
    if suffix == ".parquet":
        import pyarrow.parquet as pq

        pf = pq.ParquetFile(str(path))
        want_cols = ["id", "workflow", "state", "questions", "gold"]
        available = set(pf.schema_arrow.names)
        read_cols = [c for c in want_cols if c in available]
        tbl = pf.read(columns=read_cols)
        cols_py = {c: tbl[c].to_pylist() for c in read_cols}
        rows: list[ParsedTextRow] = []
        for i in range(tbl.num_rows):
            rec = {c: cols_py[c][i] for c in read_cols}
            rows.extend(parse_text_record_to_rows(rec))
        return rows

    rows = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            rows.extend(parse_text_record_to_rows(json.loads(line)))
    return rows


def score_text_rows(
    rows: Sequence[ParsedTextRow],
    pred_probs_list: Sequence[Sequence[float]],
    *,
    eps: float = 1e-12,
) -> dict[str, Any]:
    """Compute accuracy, soft NLL, multiclass Brier, ECE, and `"other"` FP rate."""
    if len(rows) != len(pred_probs_list):
        raise ValueError("rows and pred_probs_list must have equal length")
    n = len(rows)
    if n == 0:
        return {
            "n": 0,
            "acc": 0.0,
            "nll": 0.0,
            "brier": 0.0,
            "ece": 0.0,
            "other_fp_rate": 0.0,
        }

    targets = [list(r.gold_probs) for r in rows]
    q_types = [KIND_TO_TYPE_ID.get(r.kind, 0) for r in rows]
    ev = evaluate_predictions(pred_probs_list, targets, q_types)

    other_fp_count = 0
    other_fp_eligible = 0
    for row, p_raw in zip(rows, pred_probs_list):
        pred_idx = max(range(len(p_raw)), key=lambda i: float(p_raw[i]))
        pred_label = row.option_keys[pred_idx]
        if "other" in row.option_keys and row.gold_label != "other":
            other_fp_eligible += 1
            if pred_label == "other":
                other_fp_count += 1

    return {
        "n": n,
        "acc": round(float(ev["accuracy"]), 6),
        "nll": round(float(ev["soft_nll"]), 6),
        "brier": round(float(ev["brier"]), 6),
        "ece": round(float(ev["ece"]), 6),
        "conf_minus_acc": round(float(ev["conf_minus_acc"]), 6),
        "other_fp_rate": round(other_fp_count / other_fp_eligible, 6) if other_fp_eligible > 0 else 0.0,
    }


# ---------------------------------------------------------------------------
# 3. Suite A — Text Zero-Regression (`suite_text_zero_regression`)
# ---------------------------------------------------------------------------


def _run_probes_on_model(
    model: Any,
    probes: Sequence[TextProbeSpec],
    *,
    batch_size: int = 32,
) -> tuple[list[list[float]], list[list[float]], list[list[float]], str]:
    """Run canonical text probes with `images=None, audio=None`, returning `(cal_probs, uncal_probs, raw_logits, logit_source)`."""
    reqs = [
        {
            "state": p.state,
            "question": p.question,
            "options": p.options,
            "kind": p.kind,
            "option_keys": p.option_keys,
            "images": None,
            "audio": None,
        }
        for p in probes
    ]
    cal_outs = _call_decide_batch_compat(model, reqs, orders=1, batch_size=batch_size, calibrate=True)
    uncal_outs = _call_decide_batch_compat(model, reqs, orders=1, batch_size=batch_size, calibrate=False)

    cal_probs = [_extract_probs_from_answer(a, p.kind, p.option_keys) for a, p in zip(cal_outs, probes)]
    uncal_probs = [_extract_probs_from_answer(a, p.kind, p.option_keys) for a, p in zip(uncal_outs, probes)]

    internal_logits = _try_extract_internal_raw_logits(model, reqs, batch_size=batch_size)
    if internal_logits is not None:
        return cal_probs, uncal_probs, internal_logits, "raw"

    raw_logits: list[list[float]] = []
    sources: set[str] = set()
    for ans, probs, p in zip(uncal_outs, uncal_probs, probes):
        lg, src = _extract_logits_from_answer(ans, probs, p.option_keys)
        raw_logits.append(lg)
        sources.add(src)
    logit_source = "raw" if sources == {"raw"} else "log_prob_centered"
    return cal_probs, uncal_probs, raw_logits, logit_source


def suite_text_zero_regression(
    candidate_model: Any,
    text_anchor_model: Any | None = None,
    *,
    v11_val_path: Path | None = None,
    negation_noul_path: Path | None = None,
    entity_other_sealed_path: Path | None = None,
    batch_size: int = 64,
    probes: Sequence[TextProbeSpec] | None = None,
) -> dict[str, Any]:
    """Suite A: Exact text zero-regression parity (`images=None, audio=None`) + optional text splits."""
    t0 = time.perf_counter()
    active_probes = list(probes) if probes is not None else build_canonical_text_probes()

    cand_cal, cand_uncal, cand_logits, cand_lg_src = _run_probes_on_model(
        candidate_model, active_probes, batch_size=batch_size
    )

    max_abs_logit_diff: float | None = None
    max_abs_prob_diff: float | None = None
    max_abs_uncal_prob_diff: float | None = None
    anchor_lg_src: str | None = None
    per_probe: list[dict[str, Any]] = []

    anc_cal: list[list[float]] | None = None
    anc_uncal: list[list[float]] | None = None
    anc_logits: list[list[float]] | None = None
    if text_anchor_model is not None:
        anc_cal, anc_uncal, anc_logits, anchor_lg_src = _run_probes_on_model(
            text_anchor_model, active_probes, batch_size=batch_size
        )
        max_abs_logit_diff = 0.0
        max_abs_prob_diff = 0.0
        max_abs_uncal_prob_diff = 0.0

    ex418_cal_map: dict[str, float] = {}
    ex418_uncal_map: dict[str, float] = {}
    sky_choice_probs: dict[str, float] = {}
    sky_clear_p: float = 0.0
    sky_vis_score: str = "0"

    for idx, probe in enumerate(active_probes):
        c_p = cand_cal[idx]
        c_u = cand_uncal[idx]
        c_l = cand_logits[idx]
        pred_idx = max(range(len(c_p)), key=lambda i: c_p[i])
        pred_label = probe.option_keys[pred_idx]

        row_info: dict[str, Any] = {
            "probe_id": probe.probe_id,
            "kind": probe.kind,
            "expected": probe.expected_label,
            "predicted": pred_label,
            "correct": pred_label == probe.expected_label,
        }
        if anc_cal is not None and anc_uncal is not None and anc_logits is not None:
            p_diff = max(abs(a - b) for a, b in zip(c_p, anc_cal[idx]))
            u_diff = max(abs(a - b) for a, b in zip(c_u, anc_uncal[idx]))
            l_diff = max(abs(a - b) for a, b in zip(c_l, anc_logits[idx]))
            max_abs_prob_diff = max(max_abs_prob_diff or 0.0, p_diff, u_diff)
            max_abs_uncal_prob_diff = max(max_abs_uncal_prob_diff or 0.0, u_diff)
            max_abs_logit_diff = max(max_abs_logit_diff or 0.0, l_diff)
            row_info["max_abs_prob_diff"] = round(p_diff, 8)
            row_info["max_abs_logit_diff"] = round(l_diff, 8)
        per_probe.append(row_info)

        if probe.group == "ex418":
            t_idx = probe.option_keys.index("true")
            ex418_cal_map[probe.qid] = float(c_p[t_idx])
            ex418_uncal_map[probe.qid] = float(c_u[t_idx])
        elif probe.group == "sky_color":
            if probe.qid == "sky_color":
                sky_choice_probs = {k: float(v) for k, v in zip(probe.option_keys, c_p)}
            elif probe.qid == "is_clear":
                sky_clear_p = float(c_p[probe.option_keys.index("true")])
            elif probe.qid == "visibility":
                sky_vis_score = pred_label

    def _summarize_ex418(pmap: Mapping[str, float]) -> dict[str, Any]:
        all_ok = all((pmap.get(k, 0.5) >= 0.5) == exp for k, exp in EX418_EXPECTED_TRUE.items())
        unpaid_p = float(pmap.get("unpaid", 1.0))
        return {
            "unpaid_p_true": round(unpaid_p, 6),
            "paid_p_true": round(float(pmap.get("paid", 0.0)), 6),
            "not_paid_p_true": round(float(pmap.get("not_paid", 1.0)), 6),
            "outstanding_p_true": round(float(pmap.get("outstanding", 1.0)), 6),
            "all_4_correct": bool(all_ok),
            "passed_unpaid_bar": bool(unpaid_p <= GATE_EX418_UNPAID_MAX + 1e-9),
        }

    ex418_summary = {
        **_summarize_ex418(ex418_cal_map),
        "uncalibrated": _summarize_ex418(ex418_uncal_map),
    }

    sky_best = max(sky_choice_probs, key=lambda k: sky_choice_probs[k]) if sky_choice_probs else None
    sky_summary = {
        "passed": bool(sky_best == "blue" and sky_clear_p >= 0.5 and sky_vis_score == "2"),
        "sky_choice": sky_best,
        "sky_p_blue": round(float(sky_choice_probs.get("blue", 0.0)), 6),
        "is_clear_noul": round(sky_clear_p, 6),
        "visibility_score": sky_vis_score,
    }

    # Optional full text regression splits (v11_val, negation_noul, entity_other_sealed)
    optional_splits: dict[str, Any] = {}
    raw_text_cal_logits: list[list[float]] = []
    raw_text_cal_targets: list[list[float]] = []
    raw_text_cal_types: list[int] = []

    # Always include canonical probes as fallback raw text calibration logits if no splits are provided
    split_specs = (
        ("v11_val", v11_val_path),
        ("negation_noul", negation_noul_path),
        ("entity_other_sealed", entity_other_sealed_path),
    )
    for split_name, spath in split_specs:
        if spath is None:
            continue
        p_exp = Path(remap_bucket_path(spath))
        if not p_exp.is_file():
            optional_splits[split_name] = {"path": str(p_exp), "missing": True}
            continue

        rows = load_text_split_rows(p_exp)
        reqs = [
            {
                "state": r.state,
                "question": r.question,
                "options": r.options,
                "kind": r.kind,
                "option_keys": r.option_keys,
                "images": None,
                "audio": None,
            }
            for r in rows
        ]
        c_outs_cal = _call_decide_batch_compat(candidate_model, reqs, orders=1, batch_size=batch_size, calibrate=True)
        c_probs = [_extract_probs_from_answer(a, r.kind, r.option_keys) for a, r in zip(c_outs_cal, rows)]
        c_metrics = score_text_rows(rows, c_probs)

        # Capture uncalibrated logits for Suite D unified calibration (first present split)
        if not raw_text_cal_logits and rows:
            internal = _try_extract_internal_raw_logits(candidate_model, reqs, batch_size=batch_size)
            if internal is not None:
                raw_text_cal_logits.extend(internal)
            else:
                c_outs_u = _call_decide_batch_compat(
                    candidate_model, reqs, orders=1, batch_size=batch_size, calibrate=False
                )
                for a, r in zip(c_outs_u, rows):
                    up = _extract_probs_from_answer(a, r.kind, r.option_keys)
                    lg, _ = _extract_logits_from_answer(a, up, r.option_keys)
                    raw_text_cal_logits.append(lg)
            raw_text_cal_targets.extend(list(r.gold_probs) for r in rows)
            raw_text_cal_types.extend(KIND_TO_TYPE_ID.get(r.kind, 0) for r in rows)

        entry: dict[str, Any] = {"path": str(p_exp), "candidate": c_metrics}
        if text_anchor_model is not None:
            a_outs = _call_decide_batch_compat(text_anchor_model, reqs, orders=1, batch_size=batch_size, calibrate=True)
            a_probs = [_extract_probs_from_answer(a, r.kind, r.option_keys) for a, r in zip(a_outs, rows)]
            a_metrics = score_text_rows(rows, a_probs)
            delta_pp = round((float(c_metrics["acc"]) - float(a_metrics["acc"])) * 100.0, 4)
            entry["anchor"] = a_metrics
            entry["acc_delta_pp"] = delta_pp
            entry["drop_pp"] = round(max(0.0, -delta_pp), 4)
            entry["nll_delta"] = round(float(c_metrics["nll"]) - float(a_metrics["nll"]), 6)
            entry["brier_delta"] = round(float(c_metrics["brier"]) - float(a_metrics["brier"]), 6)
        optional_splits[split_name] = entry

    if not raw_text_cal_logits:
        for lg, probe in zip(cand_logits, active_probes):
            raw_text_cal_logits.append(list(lg))
            raw_text_cal_targets.append([1.0 if k == probe.expected_label else 0.0 for k in probe.option_keys])
            raw_text_cal_types.append(KIND_TO_TYPE_ID.get(probe.kind, 0))

    return {
        "n_probes": len(active_probes),
        "probe_acc": round(sum(1 for r in per_probe if r["correct"]) / max(1, len(per_probe)), 6),
        "anchor_compared": text_anchor_model is not None,
        "logit_source": cand_lg_src,
        "anchor_logit_source": anchor_lg_src,
        "max_abs_logit_diff": round(max_abs_logit_diff, 8) if max_abs_logit_diff is not None else None,
        "max_abs_prob_diff": round(max_abs_prob_diff, 8) if max_abs_prob_diff is not None else None,
        "max_abs_uncal_prob_diff": round(max_abs_uncal_prob_diff, 8) if max_abs_uncal_prob_diff is not None else None,
        "ex418": ex418_summary,
        "sky_color": sky_summary,
        "optional_splits": optional_splits,
        "per_probe": per_probe,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "_raw_text_cal": {
            "logits": raw_text_cal_logits,
            "targets": raw_text_cal_targets,
            "q_types": raw_text_cal_types,
        },
    }


# ---------------------------------------------------------------------------
# 4. Suite B — Multi-Image Cross-Reference `box` (`suite_multi_image_box`)
# ---------------------------------------------------------------------------


def load_sealed_box_manifest(
    manifest_path: str | Path,
    *,
    home_dir: Path | None = None,
) -> list[dict[str, Any]]:
    """Load `multi_image_box_sealed_v1` JSONL manifest and remap hub bucket paths for Spark portability."""
    resolved = Path(remap_bucket_path(manifest_path, home_dir=home_dir))
    cases: list[dict[str, Any]] = []
    with resolved.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            if "scene_path" in obj and obj["scene_path"]:
                obj["scene_path"] = remap_bucket_path(obj["scene_path"], home_dir=home_dir)
            if "exemplar_path" in obj and obj["exemplar_path"]:
                obj["exemplar_path"] = remap_bucket_path(obj["exemplar_path"], home_dir=home_dir)
            cases.append(obj)
    return cases


def _normalize_box_output(raw: Mapping[str, Any] | None) -> dict[str, Any]:
    """Normalize any Herb box response into `{"box": [top, left, bottom, right] | None, "confidence": float}`."""
    if not isinstance(raw, Mapping):
        return {"box": None, "confidence": 0.0}
    box: list[float] | None = None
    raw_box = raw.get("box")
    if isinstance(raw_box, Sequence) and not isinstance(raw_box, (str, bytes)) and len(raw_box) == 4:
        box = [float(x) for x in raw_box]
    elif isinstance(raw_box, Mapping) and all(k in raw_box for k in ("top", "left", "bottom", "right")):
        box = [float(raw_box["top"]), float(raw_box["left"]), float(raw_box["bottom"]), float(raw_box["right"])]
    elif all(k in raw for k in ("top", "left", "bottom", "right")):
        box = [float(raw["top"]), float(raw["left"]), float(raw["bottom"]), float(raw["right"])]

    conf_val = raw.get("confidence")
    if conf_val is None and isinstance(raw_box, Mapping):
        conf_val = raw_box.get("confidence", 0.0)
    conf = float(conf_val) if conf_val is not None else (1.0 if box is not None else 0.0)
    return {"box": box, "confidence": max(0.0, min(1.0, conf))}


def predict_box_single(
    model: Any,
    state: Any,
    instructions: str,
    *,
    images: Sequence[Any],
    assets: Mapping[str, Any] | None = None,
    high_res: bool = False,
) -> dict[str, Any]:
    """Run single multi-image `box` localization via `model.box` or `model.predict`."""
    if hasattr(model, "box"):
        sig = inspect.signature(model.box)
        params = sig.parameters
        has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
        kwargs: dict[str, Any] = {}
        if has_var_kw or "images" in params:
            kwargs["images"] = list(images)
        if assets is not None and (has_var_kw or "assets" in params):
            kwargs["assets"] = dict(assets)
        if high_res and (has_var_kw or "high_res" in params):
            kwargs["high_res"] = True
        with _inference_context():
            res = model.box(state, instructions, **kwargs)
        return _normalize_box_output(res)

    if hasattr(model, "predict"):
        sig = inspect.signature(model.predict)
        params = sig.parameters
        has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
        kwargs = {}
        if has_var_kw or "images" in params:
            kwargs["images"] = list(images)
        if assets is not None and (has_var_kw or "assets" in params):
            kwargs["assets"] = dict(assets)
        with _inference_context():
            res = model.predict(state, {"locate": {"type": "box", "instructions": instructions}}, **kwargs)
        ans = res.get("answers", res) if isinstance(res, Mapping) else {}
        return _normalize_box_output(ans.get("locate") if isinstance(ans, Mapping) else None)

    raise AttributeError("Model must implement `box` or `predict` for Suite B.")


def build_payload2_canary_fixture() -> dict[str, Any]:
    """Build canonical TypeSafe Payload 2 multi-image canary (`<shelf_liquids>`, `<water_molecule>`, `<jev_ph>`, `<ghs02>`).

    Reuses the exact `shelf_liquids` + `water_molecule` geometry and `gt_box` from
    `scripts/verify_typesafe_parity.py`, augmented with `<jev_ph>` and `<ghs02>` exemplars.
    """
    w, h = 640, 400
    scene = Image.new("RGB", (w, h), (235, 232, 224))
    sd = ImageDraw.Draw(scene)
    sd.line([(16, 195), (w - 16, 195)], fill=(140, 112, 86), width=8)
    sd.line([(16, 370), (w - 16, 370)], fill=(140, 112, 86), width=8)

    # Distractor 1 (top-left): red GHS02 diamond hazard bottle
    sd.rectangle([50, 55, 165, 185], fill=(248, 246, 240), outline=(160, 155, 145), width=2)
    sd.polygon([(107, 72), (148, 120), (107, 168), (66, 120)], fill=(215, 54, 42), outline=(110, 20, 18))

    # Distractor 2 (bottom-left): green chemical flask
    sd.rectangle([90, 225, 205, 360], fill=(248, 246, 240), outline=(160, 155, 145), width=2)
    sd.polygon([(147, 245), (190, 345), (104, 345)], fill=(42, 152, 88), outline=(22, 90, 50))

    # TARGET (top-right): blue water-molecule emblem (exact verify_typesafe_parity.py coordinates)
    tx0, ty0, tx1, ty1 = 440, 52, 570, 182
    gt_box = [round(ty0 / h, 5), round(tx0 / w, 5), round(ty1 / h, 5), round(tx1 / w, 5)]

    def _draw_water(draw: ImageDraw.ImageDraw, x0: int, y0: int, x1: int, y1: int) -> None:
        draw.rectangle([x0, y0, x1, y1], fill=(246, 250, 255), outline=(90, 140, 190), width=3)
        cx, cy = (x0 + x1) // 2, (y0 + y1) // 2
        r = max(10, (x1 - x0) // 5)
        h_off_x = int(r * 1.45)
        h_off_y = int(r * 1.15)
        rh = max(6, int(r * 0.65))
        draw.line([(cx, cy), (cx - h_off_x, cy + h_off_y)], fill=(60, 100, 150), width=5)
        draw.line([(cx, cy), (cx + h_off_x, cy + h_off_y)], fill=(60, 100, 150), width=5)
        draw.ellipse([cx - r, cy - r, cx + r, cy + r], fill=(32, 108, 212), outline=(18, 60, 130), width=2)
        draw.ellipse(
            [cx - h_off_x - rh, cy + h_off_y - rh, cx - h_off_x + rh, cy + h_off_y + rh],
            fill=(120, 200, 245),
            outline=(30, 80, 140),
            width=2,
        )
        draw.ellipse(
            [cx + h_off_x - rh, cy + h_off_y - rh, cx + h_off_x + rh, cy + h_off_y + rh],
            fill=(120, 200, 245),
            outline=(30, 80, 140),
            width=2,
        )

    _draw_water(sd, tx0, ty0, tx1, ty1)

    # Distractor 3 (bottom-right): amber container
    sd.rectangle([420, 225, 550, 360], fill=(248, 246, 240), outline=(160, 155, 145), width=2)
    sd.ellipse([442, 248, 528, 336], fill=(224, 156, 36), outline=(145, 92, 15), width=3)

    # Standalone exemplar images (<water_molecule>, <ghs02>, <jev_ph>)
    water_img = Image.new("RGB", (160, 160), (242, 244, 248))
    _draw_water(ImageDraw.Draw(water_img), 16, 16, 144, 144)

    ghs02_img = Image.new("RGB", (160, 160), (248, 246, 240))
    gd = ImageDraw.Draw(ghs02_img)
    gd.rectangle([16, 16, 144, 144], fill=(248, 246, 240), outline=(160, 155, 145), width=2)
    gd.polygon([(80, 28), (132, 80), (80, 132), (28, 80)], fill=(215, 54, 42), outline=(110, 20, 18))

    jev_ph_img = Image.new("RGB", (160, 160), (244, 248, 244))
    pd = ImageDraw.Draw(jev_ph_img)
    pd.rectangle([16, 16, 144, 144], fill=(240, 248, 242), outline=(60, 140, 90), width=3)
    pd.rectangle([32, 56, 128, 104], fill=(42, 152, 88), outline=(22, 90, 50), width=2)

    return {
        "assets": {
            "shelf_liquids": scene,
            "water_molecule": water_img,
            "jev_ph": jev_ph_img,
            "ghs02": ghs02_img,
        },
        "state": "<shelf_liquids>",
        "locate_instructions": "Where is <water_molecule>?",
        "noul_instructions": "Does <shelf_liquids> contain <water_molecule>?",
        "gt_box": gt_box,
    }


def suite_multi_image_box(
    model: Any,
    *,
    manifest_path: str | Path | None = DEFAULT_SEALED_BOX_MANIFEST,
    cases: Sequence[Mapping[str, Any]] | None = None,
    home_dir: Path | None = None,
    high_res: bool = False,
) -> dict[str, Any]:
    """Suite B: Sealed `multi_image_box_sealed_v1` (150 pairs) + TypeSafe Payload 2 canary."""
    t0 = time.perf_counter()

    sealed_cases: list[Mapping[str, Any]]
    resolved_manifest: str | None = None
    if cases is not None:
        sealed_cases = list(cases)
    elif manifest_path is not None:
        resolved_manifest = remap_bucket_path(manifest_path, home_dir=home_dir)
        sealed_cases = load_sealed_box_manifest(resolved_manifest, home_dir=home_dir)
    else:
        sealed_cases = []

    preds_by_id: dict[str, dict[str, Any]] = {}
    for case in sealed_cases:
        cid = str(case["case_id"])
        scene_p = remap_bucket_path(case["scene_path"], home_dir=home_dir)
        ex_p = remap_bucket_path(case["exemplar_path"], home_dir=home_dir)
        preds_by_id[cid] = predict_box_single(
            model,
            case.get("state", "<scene_image>"),
            str(case.get("instructions", "Locate the item matching <ref_exemplar> inside <scene_image>.")),
            images=[scene_p, ex_p],
            assets={"scene_image": scene_p, "ref_exemplar": ex_p},
            high_res=high_res,
        )

    sealed_scores = score_multi_image_box_predictions(sealed_cases, preds_by_id)

    # Canonical TypeSafe Payload 2 canary
    fixture = build_payload2_canary_fixture()
    assets = fixture["assets"]
    gt_box = fixture["gt_box"]
    p2_box_pred = predict_box_single(
        model,
        fixture["state"],
        fixture["locate_instructions"],
        images=[assets["shelf_liquids"], assets["water_molecule"]],
        assets=assets,
        high_res=high_res,
    )
    pred_box = p2_box_pred.get("box")
    p2_iou = round(compute_box_iou(pred_box, gt_box), 4) if pred_box is not None else 0.0
    p2_pt = bool(point_in_box(pred_box, gt_box)) if pred_box is not None else False

    has_water_noul: float | None = None
    if hasattr(model, "decide_batch") or hasattr(model, "decide"):
        noul_req = [
            {
                "state": fixture["state"],
                "question": fixture["noul_instructions"],
                "options": None,
                "kind": "noul",
                "option_keys": ("true", "false"),
                "images": [assets["shelf_liquids"], assets["water_molecule"]],
                "audio": None,
            }
        ]
        noul_ans = _call_decide_batch_compat(model, noul_req, orders=1, batch_size=1, calibrate=True, high_res=high_res)[0]
        noul_probs = _extract_probs_from_answer(noul_ans, "noul", ("true", "false"))
        has_water_noul = round(float(noul_probs[0]), 4)

    payload2_canary = {
        "assets": list(assets.keys()),
        "gt_box": gt_box,
        "pred_box": [round(float(x), 4) for x in pred_box] if pred_box is not None else None,
        "box_confidence": round(float(p2_box_pred.get("confidence", 0.0)), 4),
        "iou": p2_iou,
        "point_in_gt": p2_pt,
        "acc50": bool(p2_iou >= 0.50),
        "has_water_noul": has_water_noul,
    }

    return {
        "manifest_path": resolved_manifest,
        "n_cases": len(sealed_cases),
        "sealed": sealed_scores,
        "payload2_canary": payload2_canary,
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }


# ---------------------------------------------------------------------------
# 5. Suite C — Multimodal Understanding (`suite_mm_ood`)
# ---------------------------------------------------------------------------


_MMSTAR_LINE_OPT_RE = re.compile(
    r"(?:^|\n)\s*(?:\(([A-E])\)|([A-E])[\.\:\)])\s*(.+?)(?=\n\s*(?:\([A-E]\)|[A-E][\.\:\)])|\Z)",
    re.DOTALL,
)
_MMSTAR_INLINE_OPT_RE = re.compile(
    r"(?:Options|Choices)\s*:\s*A[\:\.\)]\s*(.+?),\s*B[\:\.\)]\s*(.+?),\s*C[\:\.\)]\s*(.+?),\s*D[\:\.\)]\s*(.+?)(?:,\s*E[\:\.\)]\s*(.+))?$",
    re.IGNORECASE | re.DOTALL,
)


def parse_mmstar_question_options(question_text: str) -> tuple[str, dict[str, str]] | None:
    """Parse MMStar A/B/C/D options from inline (`Options: A: ..., B: ...`) or multiline formats."""
    txt = str(question_text or "").strip()
    if not txt:
        return None

    m_inline = _MMSTAR_INLINE_OPT_RE.search(txt)
    if m_inline is not None:
        stem = txt[: m_inline.start()].strip()
        opts = {
            "A": m_inline.group(1).strip(),
            "B": m_inline.group(2).strip(),
            "C": m_inline.group(3).strip(),
            "D": m_inline.group(4).strip(),
        }
        if m_inline.group(5):
            opts["E"] = m_inline.group(5).strip()
        return stem or txt, opts

    matches = list(_MMSTAR_LINE_OPT_RE.finditer(txt))
    opts_map: dict[str, str] = {}
    first_start: int | None = None
    for m in matches:
        letter = (m.group(1) or m.group(2)).upper()
        val = m.group(3).strip()
        if letter not in opts_map and val:
            if first_start is None:
                first_start = m.start()
            opts_map[letter] = val
    if all(k in opts_map for k in ("A", "B", "C", "D")):
        stem = txt[:first_start].strip() if first_start is not None else txt
        stem = re.sub(r"\s*(?:Options|Choices)\s*:\s*$", "", stem, flags=re.IGNORECASE).strip()
        return stem or txt, {k: opts_map[k] for k in sorted(opts_map.keys())}
    return None


def slice_mme_rows(
    dataset: Sequence[Mapping[str, Any]],
    *,
    n: int = 600,
    seed: int = DEFAULT_SEED,
) -> list[EvalMMItem]:
    """Deterministic `random.Random(seed)` shuffle of `lmms-lab/MME`, taking first `n` yes/no -> `noul`."""
    total = len(dataset)
    if total == 0 or n <= 0:
        return []
    idxs = list(range(total))
    random.Random(int(seed)).shuffle(idxs)

    items: list[EvalMMItem] = []
    for idx in idxs:
        row = dataset[idx]
        ans_raw = str(row.get("answer", "")).strip().lower()
        if ans_raw in ("yes", "true", "1"):
            gold = "true"
        elif ans_raw in ("no", "false", "0"):
            gold = "false"
        else:
            continue
        img = row.get("image")
        if img is None:
            continue
        q_txt = str(row.get("question", "")).strip()
        items.append(
            EvalMMItem(
                item_id=str(row.get("question_id", f"mme_{idx}")),
                benchmark="mme",
                modality="vision",
                kind="noul",
                state="",
                question=q_txt,
                options=None,
                option_keys=("true", "false"),
                gold_probs=(1.0, 0.0) if gold == "true" else (0.0, 1.0),
                gold_label=gold,
                images=[img],
                audio=None,
            )
        )
        if len(items) >= int(n):
            break
    return items


def slice_mmstar_rows(
    dataset: Sequence[Mapping[str, Any]],
    *,
    n: int = 500,
    seed: int = DEFAULT_SEED,
) -> list[EvalMMItem]:
    """Deterministic `random.Random(seed)` shuffle of `Lin-Chen/MMStar`, taking first `n` parsed A/B/C/D -> `choice`."""
    total = len(dataset)
    if total == 0 or n <= 0:
        return []
    idxs = list(range(total))
    random.Random(int(seed)).shuffle(idxs)

    items: list[EvalMMItem] = []
    for idx in idxs:
        row = dataset[idx]
        img = row.get("image")
        if img is None:
            continue
        ans = str(row.get("answer", "")).strip().upper()
        if len(ans) > 1 and ans[0] in ("A", "B", "C", "D", "E"):
            ans = ans[0]

        if isinstance(row.get("options"), Mapping) and row["options"]:
            opts = {str(k).strip().upper(): str(v) for k, v in row["options"].items()}
            stem = str(row.get("question", "")).strip()
        else:
            parsed = parse_mmstar_question_options(str(row.get("question", "")))
            if parsed is None:
                continue
            stem, opts = parsed

        if ans not in opts:
            continue
        keys = tuple(opts.keys())
        items.append(
            EvalMMItem(
                item_id=str(row.get("index", f"mmstar_{idx}")),
                benchmark="mmstar",
                modality="vision",
                kind="choice",
                state="",
                question=stem,
                options=opts,
                option_keys=keys,
                gold_probs=tuple(1.0 if k == ans else 0.0 for k in keys),
                gold_label=ans,
                images=[img],
                audio=None,
            )
        )
        if len(items) >= int(n):
            break
    return items


def _extract_audio_payload(row: Mapping[str, Any]) -> tuple[Any, int] | None:
    """Extract `(audio_input, sampling_rate)` from HF Audio dict, tuple, or file path."""
    aud = row.get("audio")
    if isinstance(aud, Mapping):
        if aud.get("array") is not None:
            return np.asarray(aud["array"], dtype=np.float32), int(aud.get("sampling_rate", 16000))
        if aud.get("path"):
            return str(aud["path"]), int(aud.get("sampling_rate", 16000))
    elif isinstance(aud, tuple) and len(aud) == 2:
        return aud[0], int(aud[1])
    elif isinstance(aud, (str, Path)) and str(aud).strip():
        return str(aud), int(row.get("sampling_rate", 16000))
    elif aud is not None:
        return aud, int(row.get("sampling_rate", 16000))

    aud_path = str(row.get("audio_path") or "").strip()
    if aud_path:
        return aud_path, int(row.get("sampling_rate", 16000))
    return None


def parse_adb_row(row: Mapping[str, Any], idx: int = 0) -> EvalMMItem | None:
    """Parse one `decagon-ai/AudioDecisionBench-v0` row from `record_json` (`input.options` / `supervision.probabilities`)."""
    aud_info = _extract_audio_payload(row)
    if aud_info is None:
        return None
    aud_payload, sr = aud_info

    rec_raw = row.get("record_json")
    rec = _maybe_json_loads(rec_raw) if rec_raw is not None else dict(row)
    if not isinstance(rec, Mapping):
        return None

    inp = rec.get("input") if isinstance(rec.get("input"), Mapping) else rec
    sup = rec.get("supervision") if isinstance(rec.get("supervision"), Mapping) else rec

    raw_opts = inp.get("options", inp.get("criteria"))
    if isinstance(raw_opts, Mapping) and raw_opts:
        opts_dict = {str(k): v for k, v in raw_opts.items()}
        keys = tuple(opts_dict.keys())
    elif isinstance(raw_opts, Sequence) and not isinstance(raw_opts, (str, bytes)) and raw_opts:
        opts_dict = {str(i): v for i, v in enumerate(raw_opts)}
        keys = tuple(opts_dict.keys())
    else:
        return None

    sup_probs = sup.get("probabilities")
    gold_probs_list: list[float] | None = None
    if isinstance(sup_probs, Mapping) and sup_probs:
        raw_p = [max(0.0, float(sup_probs.get(k, 0.0))) for k in keys]
        tot = sum(raw_p)
        if tot > 0.0:
            gold_probs_list = [p / tot for p in raw_p]
    elif isinstance(sup_probs, Sequence) and not isinstance(sup_probs, (str, bytes)) and len(sup_probs) == len(keys):
        raw_p = [max(0.0, float(x)) for x in sup_probs]
        tot = sum(raw_p)
        if tot > 0.0:
            gold_probs_list = [p / tot for p in raw_p]

    if gold_probs_list is None:
        chosen = sup.get("choice", sup.get("gold_key", rec.get("gold_key")))
        if chosen is not None and str(chosen) in keys:
            chosen_s = str(chosen)
            gold_probs_list = [1.0 if k == chosen_s else 0.0 for k in keys]
        else:
            return None

    best_idx = max(range(len(gold_probs_list)), key=lambda i: gold_probs_list[i])
    gold_label = keys[best_idx]
    question = str(inp.get("question", inp.get("instructions", rec.get("question", "")))).strip()
    state = inp.get("state", "")
    item_id = str(rec.get("id", row.get("id", f"adb_{idx}")))

    return EvalMMItem(
        item_id=item_id,
        benchmark="adb_v0",
        modality="audio",
        kind="choice",
        state=state,
        question=question,
        options=opts_dict,
        option_keys=keys,
        gold_probs=tuple(gold_probs_list),
        gold_label=gold_label,
        images=None,
        audio=aud_payload,
        sampling_rate=sr,
    )


def slice_adb_rows(
    dataset: Sequence[Mapping[str, Any]],
    *,
    max_rows: int = 1989,
) -> list[EvalMMItem]:
    """Parse up to `max_rows` (default 1,989 full test split) from `decagon-ai/AudioDecisionBench-v0`."""
    items: list[EvalMMItem] = []
    limit = int(max_rows) if max_rows and int(max_rows) > 0 else len(dataset)
    for idx in range(len(dataset)):
        parsed = parse_adb_row(dataset[idx], idx=idx)
        if parsed is None:
            continue
        items.append(parsed)
        if len(items) >= limit:
            break
    return items


def load_omni_av_parquet_items(
    parquet_path: str | Path,
    *,
    home_dir: Path | None = None,
    max_rows: int = 0,
) -> list[EvalMMItem]:
    """Load optional joint Image+Audio `--omni-av-parquet` rows with Spark bucket path remapping."""
    import pyarrow.parquet as pq

    resolved = Path(remap_bucket_path(parquet_path, home_dir=home_dir))
    rows = pq.read_table(str(resolved)).to_pylist()
    if max_rows > 0 and len(rows) > max_rows:
        step = len(rows) / max_rows
        rows = [rows[int(i * step)] for i in range(max_rows)]

    items: list[EvalMMItem] = []
    for idx, row in enumerate(rows):
        qt = str(row.get("question_type", "choice")).strip().lower()
        if qt == "verify":
            qt = "noul"
        opts_raw = row.get("options_json")
        opts = json.loads(opts_raw) if isinstance(opts_raw, str) else opts_raw
        gold_key = str(row.get("gold_key", ""))
        img_p = remap_bucket_path(row["image_path"], home_dir=home_dir) if row.get("image_path") else None
        aud_p = remap_bucket_path(row["audio_path"], home_dir=home_dir) if row.get("audio_path") else None
        if not img_p or not aud_p:
            continue
        if qt == "noul":
            keys = ("true", "false")
            if gold_key not in keys:
                continue
        elif isinstance(opts, Mapping):
            keys = tuple(str(k) for k in opts.keys())
            if gold_key not in keys:
                continue
        elif isinstance(opts, Sequence) and not isinstance(opts, (str, bytes)):
            keys = tuple(str(i) for i in range(len(opts)))
            if gold_key not in keys:
                continue
        else:
            continue

        items.append(
            EvalMMItem(
                item_id=str(row.get("uid", f"omni_av_{idx}")),
                benchmark="omni_av",
                modality="omni_av",
                kind=qt,
                state=row.get("state", ""),
                question=str(row.get("question", "")),
                options=opts,
                option_keys=keys,
                gold_probs=tuple(1.0 if k == gold_key else 0.0 for k in keys),
                gold_label=gold_key,
                images=[img_p],
                audio=aud_p,
                sampling_rate=16000,
            )
        )
    return items


def extract_mm_raw_logits(
    model: Any,
    items: Sequence[EvalMMItem],
    *,
    batch_size: int = 16,
    high_res: bool = False,
    chunk_size: int = 32,
) -> dict[str, Any]:
    """Collect raw uncalibrated logits (`calibrate=False`) in bounded chunks for clean FP64 calibration scoring."""
    logits_list: list[list[float]] = []
    targets_list: list[list[float]] = []
    q_types_list: list[int] = []
    logit_sources: set[str] = set()

    for offset in range(0, len(items), max(1, int(chunk_size))):
        chunk = items[offset : offset + max(1, int(chunk_size))]
        reqs = [
            {
                "state": it.state,
                "question": it.question,
                "options": it.options,
                "kind": it.kind,
                "option_keys": it.option_keys,
                "images": it.images,
                "audio": it.audio,
                "sampling_rate": it.sampling_rate,
            }
            for it in chunk
        ]
        internal = _try_extract_internal_raw_logits(model, reqs, batch_size=batch_size, high_res=high_res)
        if internal is not None:
            for lg, it in zip(internal, chunk):
                logits_list.append(lg)
                targets_list.append(list(it.gold_probs))
                q_types_list.append(KIND_TO_TYPE_ID.get(it.kind, 0))
            logit_sources.add("raw")
        else:
            outs = _call_decide_batch_compat(
                model,
                reqs,
                orders=1,
                batch_size=batch_size,
                calibrate=False,
                high_res=high_res,
            )
            for ans, it in zip(outs, chunk):
                probs = _extract_probs_from_answer(ans, it.kind, it.option_keys)
                lg, src = _extract_logits_from_answer(ans, probs, it.option_keys)
                logits_list.append(lg)
                targets_list.append(list(it.gold_probs))
                q_types_list.append(KIND_TO_TYPE_ID.get(it.kind, 0))
                logit_sources.add(src)

    return {
        "logits": logits_list,
        "targets": targets_list,
        "q_types": q_types_list,
        "logit_source": "raw" if logit_sources == {"raw"} else "log_prob_centered",
    }


def score_logits_fp64(
    logits_list: Sequence[Sequence[float]],
    targets_list: Sequence[Sequence[float]],
    q_types: Sequence[int],
    calibrator: LogCardinalityTemperatureCalibrator | None = None,
    *,
    n_ece_bins: int = 15,
) -> dict[str, Any]:
    """Pure FP64 metrics (`accuracy`, `nll`, `brier`, `ece`, `conf_minus_acc`) on raw logits."""
    n = len(logits_list)
    if n == 0:
        return {
            "n": 0,
            "accuracy": 0.0,
            "nll": 0.0,
            "brier": 0.0,
            "ece": 0.0,
            "debiased_ece": 0.0,
            "mean_conf": 0.0,
            "conf_minus_acc": 0.0,
        }
    probs: list[list[float]] = []
    for z, qt in zip(logits_list, q_types):
        if calibrator is not None:
            p = calibrator.calibrate_probs(z, int(qt)).tolist()
        else:
            p = softmax_np(np.asarray(z, dtype=np.float64)).tolist()
        probs.append(p)
    ev = evaluate_predictions(probs, targets_list, q_types, n_ece_bins=n_ece_bins)
    return {
        "n": n,
        "accuracy": round(float(ev["accuracy"]), 6),
        "nll": round(float(ev["soft_nll"]), 6),
        "brier": round(float(ev["brier"]), 6),
        "ece": round(float(ev["ece"]), 6),
        "debiased_ece": round(float(ev["debiased_ece"]), 6),
        "mean_conf": round(float(ev["mean_conf"]), 6),
        "conf_minus_acc": round(float(ev["conf_minus_acc"]), 6),
    }


def suite_mm_ood(
    model: Any,
    *,
    mme_n: int = 600,
    mmstar_n: int = 500,
    adb_max: int = 1989,
    seed: int = DEFAULT_SEED,
    omni_av_parquet: str | Path | None = None,
    batch_size: int = 16,
    high_res: bool = False,
    mme_dataset: Sequence[Mapping[str, Any]] | None = None,
    mmstar_dataset: Sequence[Mapping[str, Any]] | None = None,
    adb_dataset: Sequence[Mapping[str, Any]] | None = None,
    home_dir: Path | None = None,
) -> dict[str, Any]:
    """Suite C: Deterministic `seed=20261201` MME, MMStar, ADB-v0 (+ optional Omni AV) raw-logit OOD eval."""
    t0 = time.perf_counter()

    def _load_hf_split(repo_id: str, split: str) -> Any:
        from datasets import load_dataset

        return load_dataset(repo_id, split=split)

    benchmarks_out: dict[str, dict[str, Any]] = {}
    raw_by_benchmark: dict[str, dict[str, Any]] = {}
    raw_by_modality: dict[str, dict[str, list[Any]]] = {}

    def _append_modality(modality: str, raw: Mapping[str, Any]) -> None:
        if not raw["logits"]:
            return
        bucket = raw_by_modality.setdefault(modality, {"logits": [], "targets": [], "q_types": []})
        bucket["logits"].extend(raw["logits"])
        bucket["targets"].extend(raw["targets"])
        bucket["q_types"].extend(raw["q_types"])

    # 1. MME (lmms-lab/MME split="test", shuffled with seed, first mme_n yes/no -> noul)
    if mme_n > 0:
        ds_mme = mme_dataset if mme_dataset is not None else _load_hf_split("lmms-lab/MME", "test")
        mme_items = slice_mme_rows(ds_mme, n=mme_n, seed=seed)
        mme_raw = extract_mm_raw_logits(model, mme_items, batch_size=batch_size, high_res=high_res)
        benchmarks_out["mme"] = {
            **score_logits_fp64(mme_raw["logits"], mme_raw["targets"], mme_raw["q_types"], None),
            "dataset": "lmms-lab/MME",
            "split": "test",
            "modality": "vision",
            "logit_source": mme_raw["logit_source"],
        }
        raw_by_benchmark["mme"] = {**mme_raw, "modality": "vision"}
        _append_modality("vision", mme_raw)

    # 2. MMStar (Lin-Chen/MMStar split="val", shuffled with seed, first mmstar_n parsed A/B/C/D -> choice)
    if mmstar_n > 0:
        ds_mmstar = mmstar_dataset if mmstar_dataset is not None else _load_hf_split("Lin-Chen/MMStar", "val")
        mmstar_items = slice_mmstar_rows(ds_mmstar, n=mmstar_n, seed=seed)
        mmstar_raw = extract_mm_raw_logits(model, mmstar_items, batch_size=batch_size, high_res=high_res)
        benchmarks_out["mmstar"] = {
            **score_logits_fp64(mmstar_raw["logits"], mmstar_raw["targets"], mmstar_raw["q_types"], None),
            "dataset": "Lin-Chen/MMStar",
            "split": "val",
            "modality": "vision",
            "logit_source": mmstar_raw["logit_source"],
        }
        raw_by_benchmark["mmstar"] = {**mmstar_raw, "modality": "vision"}
        _append_modality("vision", mmstar_raw)

    # 3. AudioDecisionBench-v0 (decagon-ai/AudioDecisionBench-v0 split="test", up to adb_max -> choice)
    if adb_max != 0:
        ds_adb = adb_dataset if adb_dataset is not None else _load_hf_split("decagon-ai/AudioDecisionBench-v0", "test")
        adb_items = slice_adb_rows(ds_adb, max_rows=adb_max)
        adb_raw = extract_mm_raw_logits(model, adb_items, batch_size=batch_size, high_res=high_res)
        benchmarks_out["adb_v0"] = {
            **score_logits_fp64(adb_raw["logits"], adb_raw["targets"], adb_raw["q_types"], None),
            "dataset": "decagon-ai/AudioDecisionBench-v0",
            "split": "test",
            "modality": "audio",
            "logit_source": adb_raw["logit_source"],
        }
        raw_by_benchmark["adb_v0"] = {**adb_raw, "modality": "audio"}
        _append_modality("audio", adb_raw)

    # 4. Optional --omni-av-parquet
    if omni_av_parquet is not None:
        av_resolved = Path(remap_bucket_path(omni_av_parquet, home_dir=home_dir))
        if av_resolved.is_file():
            av_items = load_omni_av_parquet_items(av_resolved, home_dir=home_dir)
            av_raw = extract_mm_raw_logits(model, av_items, batch_size=batch_size, high_res=high_res)
            benchmarks_out["omni_av"] = {
                **score_logits_fp64(av_raw["logits"], av_raw["targets"], av_raw["q_types"], None),
                "dataset": str(av_resolved),
                "split": "parquet",
                "modality": "omni_av",
                "logit_source": av_raw["logit_source"],
            }
            raw_by_benchmark["omni_av"] = {**av_raw, "modality": "omni_av"}
            _append_modality("omni_av", av_raw)

    core_accs = [
        float(benchmarks_out[k]["accuracy"])
        for k in ("mme", "mmstar", "adb_v0")
        if k in benchmarks_out and int(benchmarks_out[k].get("n", 0)) > 0
    ]
    macro_acc = round(sum(core_accs) / len(core_accs), 6) if core_accs else 0.0

    return {
        "seed": int(seed),
        "mme_n": int(mme_n),
        "mmstar_n": int(mmstar_n),
        "adb_max": int(adb_max),
        "macro_acc": macro_acc,
        "benchmarks": benchmarks_out,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "_raw_by_modality": raw_by_modality,
        "_raw_by_benchmark": raw_by_benchmark,
    }


# ---------------------------------------------------------------------------
# 6. Suite D — Unified Single-Temperature Calibration (`suite_unified_calibration`)
# ---------------------------------------------------------------------------


def _as_vec3(val: Any, fallback: Sequence[float] = (0.0, 0.0, 0.0)) -> list[float]:
    if isinstance(val, Sequence) and not isinstance(val, (str, bytes)) and len(val) == 3:
        return [float(x) for x in val]
    return [float(x) for x in fallback]


def extract_model_calibration_params(model_or_config: Any) -> dict[str, list[float]]:
    """Extract `text_cal_a/b`, `vision_cal_a/b`, `audio_cal_a/b`, `omni_cal_a/b` from model, config, or dict."""
    if isinstance(model_or_config, Mapping):
        cfg_map: Mapping[str, Any] = model_or_config
        dc = cfg_map.get("decision_config") if isinstance(cfg_map.get("decision_config"), Mapping) else {}
        text_a = _as_vec3(cfg_map.get("text_cal_a", dc.get("cal_a", cfg_map.get("cal_a"))))
        text_b = _as_vec3(cfg_map.get("text_cal_b", dc.get("cal_b", cfg_map.get("cal_b"))))
        return {
            "text_cal_a": text_a,
            "text_cal_b": text_b,
            "vision_cal_a": _as_vec3(cfg_map.get("vision_cal_a"), text_a),
            "vision_cal_b": _as_vec3(cfg_map.get("vision_cal_b"), text_b),
            "audio_cal_a": _as_vec3(cfg_map.get("audio_cal_a"), text_a),
            "audio_cal_b": _as_vec3(cfg_map.get("audio_cal_b"), text_b),
            "omni_cal_a": _as_vec3(cfg_map.get("omni_cal_a"), text_a),
            "omni_cal_b": _as_vec3(cfg_map.get("omni_cal_b"), text_b),
        }

    cfg = getattr(model_or_config, "config", model_or_config)
    dc = getattr(cfg, "decision_config", None) or {}
    if not isinstance(dc, Mapping):
        dc = {}
    text_a = _as_vec3(getattr(cfg, "text_cal_a", None) or dc.get("cal_a") or getattr(cfg, "cal_a", None))
    text_b = _as_vec3(getattr(cfg, "text_cal_b", None) or dc.get("cal_b") or getattr(cfg, "cal_b", None))
    return {
        "text_cal_a": text_a,
        "text_cal_b": text_b,
        "vision_cal_a": _as_vec3(getattr(cfg, "vision_cal_a", None), text_a),
        "vision_cal_b": _as_vec3(getattr(cfg, "vision_cal_b", None), text_b),
        "audio_cal_a": _as_vec3(getattr(cfg, "audio_cal_a", None), text_a),
        "audio_cal_b": _as_vec3(getattr(cfg, "audio_cal_b", None), text_b),
        "omni_cal_a": _as_vec3(getattr(cfg, "omni_cal_a", None), text_a),
        "omni_cal_b": _as_vec3(getattr(cfg, "omni_cal_b", None), text_b),
    }


def suite_unified_calibration(
    raw_by_modality: Mapping[str, Mapping[str, Any]],
    cal_params: Mapping[str, Sequence[float]],
    *,
    raw_by_benchmark: Mapping[str, Mapping[str, Any]] | None = None,
    n_ece_bins: int = 15,
) -> dict[str, Any]:
    """Suite D: Pure FP64 comparison of uncalibrated vs unified text-T vs modality-specific-T."""
    norm_params = extract_model_calibration_params(cal_params)
    text_cal = LogCardinalityTemperatureCalibrator(norm_params["text_cal_a"], norm_params["text_cal_b"])
    mod_cals: dict[str, LogCardinalityTemperatureCalibrator] = {
        "text": text_cal,
        "vision": LogCardinalityTemperatureCalibrator(norm_params["vision_cal_a"], norm_params["vision_cal_b"]),
        "audio": LogCardinalityTemperatureCalibrator(norm_params["audio_cal_a"], norm_params["audio_cal_b"]),
        "omni_av": LogCardinalityTemperatureCalibrator(norm_params["omni_cal_a"], norm_params["omni_cal_b"]),
    }

    def _eval_regime(regime_name: str) -> dict[str, Any]:
        by_mod: dict[str, dict[str, Any]] = {}
        for mod_name in sorted(raw_by_modality.keys()):
            raw = raw_by_modality[mod_name]
            if not raw.get("logits"):
                continue
            if regime_name == "uncalibrated":
                cal = None
            elif regime_name == "unified_text_temp":
                cal = text_cal
            else:
                cal = mod_cals.get(mod_name, text_cal)
            by_mod[mod_name] = score_logits_fp64(
                raw["logits"],
                raw["targets"],
                raw["q_types"],
                cal,
                n_ece_bins=n_ece_bins,
            )

        by_bench: dict[str, dict[str, Any]] = {}
        if raw_by_benchmark:
            for bname in sorted(raw_by_benchmark.keys()):
                raw = raw_by_benchmark[bname]
                if not raw.get("logits"):
                    continue
                bmod = str(raw.get("modality", "vision"))
                if regime_name == "uncalibrated":
                    cal = None
                elif regime_name == "unified_text_temp":
                    cal = text_cal
                else:
                    cal = mod_cals.get(bmod, text_cal)
                by_bench[bname] = score_logits_fp64(
                    raw["logits"],
                    raw["targets"],
                    raw["q_types"],
                    cal,
                    n_ece_bins=n_ece_bins,
                )

        active_mods = [m for m in by_mod.values() if int(m.get("n", 0)) > 0]
        if active_mods:
            cma_candidates = [float(m["conf_minus_acc"]) for m in active_mods] + [
                float(b["conf_minus_acc"]) for b in by_bench.values() if int(b.get("n", 0)) > 0
            ]
            macro = {
                "n_modalities": len(active_mods),
                "total_n": sum(int(m["n"]) for m in active_mods),
                "accuracy": round(sum(float(m["accuracy"]) for m in active_mods) / len(active_mods), 6),
                "nll": round(sum(float(m["nll"]) for m in active_mods) / len(active_mods), 6),
                "brier": round(sum(float(m["brier"]) for m in active_mods) / len(active_mods), 6),
                "ece": round(sum(float(m["ece"]) for m in active_mods) / len(active_mods), 6),
                "conf_minus_acc": round(sum(float(m["conf_minus_acc"]) for m in active_mods) / len(active_mods), 6),
                "max_conf_minus_acc": round(max(cma_candidates), 6),
            }
        else:
            macro = {
                "n_modalities": 0,
                "total_n": 0,
                "accuracy": 0.0,
                "nll": 0.0,
                "brier": 0.0,
                "ece": 0.0,
                "conf_minus_acc": 0.0,
                "max_conf_minus_acc": 0.0,
            }
        return {"macro": macro, "by_modality": by_mod, "by_benchmark": by_bench}

    regimes = {
        "uncalibrated": _eval_regime("uncalibrated"),
        "unified_text_temp": _eval_regime("unified_text_temp"),
        "modality_specific_temp": _eval_regime("modality_specific_temp"),
    }

    u_mac = regimes["unified_text_temp"]["macro"]
    s_mac = regimes["modality_specific_temp"]["macro"]
    ece_gap = round(float(u_mac["ece"]) - float(s_mac["ece"]), 6)
    nll_gap = round(float(u_mac["nll"]) - float(s_mac["nll"]), 6)
    brier_gap = round(float(u_mac["brier"]) - float(s_mac["brier"]), 6)

    t_lt_1_flags = {
        k: any(float(x) < -1e-9 for x in norm_params[k])
        for k in ("text_cal_a", "vision_cal_a", "audio_cal_a", "omni_cal_a")
    }

    return {
        "cal_params": {k: [round(float(x), 6) for x in v] for k, v in norm_params.items()},
        "t_lt_1_flags": t_lt_1_flags,
        "regimes": regimes,
        "modality_temp_gap": {
            "ece_gap_unified_minus_specific": ece_gap,
            "nll_gap_unified_minus_specific": nll_gap,
            "brier_gap_unified_minus_specific": brier_gap,
            "gap_closed": bool(abs(ece_gap) <= 0.015 and float(u_mac["ece"]) <= GATE_CAL_MAX_UNIFIED_ECE + 1e-9),
        },
    }


# ---------------------------------------------------------------------------
# 7. Pure GO/NO-GO Gate Evaluator (`evaluate_omni_v3_gates`)
# ---------------------------------------------------------------------------


def _deep_get_float(obj: Any, candidate_paths: Sequence[Sequence[str]]) -> float | None:
    """Resolve the first numeric value found across candidate nested key paths."""
    if not isinstance(obj, Mapping):
        return None
    for path in candidate_paths:
        cur: Any = obj
        ok = True
        for key in path:
            if isinstance(cur, Mapping) and key in cur:
                cur = cur[key]
            else:
                ok = False
                break
        if ok and isinstance(cur, (int, float)) and not isinstance(cur, bool):
            return float(cur)
    return None


def extract_v21_baselines(v21_report: Mapping[str, Any] | None) -> dict[str, float | None]:
    """Resiliently extract v2.1 baseline metrics from any supported baseline JSON schema."""
    if not isinstance(v21_report, Mapping):
        return {
            "mme_acc": None,
            "mmstar_acc": None,
            "adb_v0_acc": None,
            "mm_macro_acc": None,
            "box_acc50": DEFAULT_V21_ZERO_SHOT_BOX_ACC50,
            "v11_val_acc": None,
        }

    mme_acc = _deep_get_float(
        v21_report,
        [
            ("models", "omni_bf16", "evals", "mme_ood_vision_noul", "v211_staged", "accuracy"),
            ("models", "omni_bf16", "evals", "mme_ood_vision_noul", "uncalibrated", "accuracy"),
            ("models", "omni_bf16", "evals", "mme_ood_vision_noul", "v21_prod_inherited_text", "accuracy"),
            ("models", "omni_fp8", "evals", "mme_ood_vision_noul", "v211_staged", "accuracy"),
            ("suites", "mm_ood", "benchmarks", "mme", "accuracy"),
            ("mm_ood", "benchmarks", "mme", "accuracy"),
            ("benchmarks", "mme", "accuracy"),
            ("benchmarks", "mme", "acc"),
            ("mme", "accuracy"),
            ("mme", "acc"),
            ("results", "mme", "accuracy"),
            ("omni_bf16", "mme", "accuracy"),
            ("models", "herb_omni_v21", "mme", "accuracy"),
            ("mme_acc",),
        ],
    )
    mmstar_acc = _deep_get_float(
        v21_report,
        [
            ("models", "omni_bf16", "evals", "mmstar_ood_vision_choice", "v211_staged", "accuracy"),
            ("models", "omni_bf16", "evals", "mmstar_ood_vision_choice", "uncalibrated", "accuracy"),
            ("models", "omni_bf16", "evals", "mmstar_ood_vision_choice", "v21_prod_inherited_text", "accuracy"),
            ("models", "omni_fp8", "evals", "mmstar_ood_vision_choice", "v211_staged", "accuracy"),
            ("suites", "mm_ood", "benchmarks", "mmstar", "accuracy"),
            ("mm_ood", "benchmarks", "mmstar", "accuracy"),
            ("benchmarks", "mmstar", "accuracy"),
            ("benchmarks", "mmstar", "acc"),
            ("mmstar", "accuracy"),
            ("mmstar", "acc"),
            ("results", "mmstar", "accuracy"),
            ("omni_bf16", "mmstar", "accuracy"),
            ("models", "herb_omni_v21", "mmstar", "accuracy"),
            ("mmstar_acc",),
        ],
    )
    adb_acc = _deep_get_float(
        v21_report,
        [
            ("models", "omni_bf16", "evals", "adb_v0_full_audio", "v211_staged", "accuracy"),
            ("models", "omni_bf16", "evals", "adb_v0_full_audio", "uncalibrated", "accuracy"),
            ("models", "omni_bf16", "evals", "adb_v0_full_audio", "v21_prod_inherited_text", "accuracy"),
            ("models", "omni_fp8", "evals", "adb_v0_full_audio", "v211_staged", "accuracy"),
            ("suites", "mm_ood", "benchmarks", "adb_v0", "accuracy"),
            ("mm_ood", "benchmarks", "adb_v0", "accuracy"),
            ("benchmarks", "adb_v0", "accuracy"),
            ("benchmarks", "adb_v0", "acc"),
            ("benchmarks", "audiodecisionbench_v0", "accuracy"),
            ("adb_v0", "accuracy"),
            ("adb_v0", "acc"),
            ("audiodecisionbench_v0", "accuracy"),
            ("results", "adb_v0", "accuracy"),
            ("omni_bf16", "adb_v0", "accuracy"),
            ("models", "herb_omni_v21", "adb_v0", "accuracy"),
            ("adb_v0_acc",),
        ],
    )
    box_acc50 = _deep_get_float(
        v21_report,
        [
            ("suites", "multi_image_box", "sealed", "acc50"),
            ("multi_image_box", "sealed", "acc50"),
            ("multi_image_box", "acc50"),
            ("box", "acc50"),
            ("box_acc50",),
        ],
    )
    v11_val_acc = _deep_get_float(
        v21_report,
        [
            ("suites", "text_zero_regression", "optional_splits", "v11_val", "candidate", "acc"),
            ("text_zero_regression", "optional_splits", "v11_val", "candidate", "acc"),
            ("v11_val", "acc"),
            ("v11_val_acc",),
        ],
    )

    present = [x for x in (mme_acc, mmstar_acc, adb_acc) if x is not None]
    mm_macro = _deep_get_float(
        v21_report,
        [
            ("suites", "mm_ood", "macro_acc"),
            ("mm_ood", "macro_acc"),
            ("mm_macro_acc",),
        ],
    )
    if mm_macro is None and present:
        mm_macro = round(sum(present) / len(present), 6)

    return {
        "mme_acc": mme_acc,
        "mmstar_acc": mmstar_acc,
        "adb_v0_acc": adb_acc,
        "mm_macro_acc": mm_macro,
        "box_acc50": box_acc50 if box_acc50 is not None else DEFAULT_V21_ZERO_SHOT_BOX_ACC50,
        "v11_val_acc": v11_val_acc,
    }


def evaluate_omni_v3_gates(
    v3_report: Mapping[str, Any],
    v21_report: Mapping[str, Any] | None = None,
    *,
    arm: str = "gated_lora",
) -> dict[str, Any]:
    """Pure GO/NO-GO gate evaluator for Herb-Omni v3 vs v2.1 across all 4 Charter #132 gates."""
    if arm not in VALID_ARMS:
        raise ValueError(f"Unsupported arm={arm!r}; expected one of {VALID_ARMS}")

    eps = 1e-9
    suites = v3_report.get("suites") if isinstance(v3_report.get("suites"), Mapping) else v3_report
    v21 = extract_v21_baselines(v21_report)

    checks: list[dict[str, Any]] = []
    skipped_gates: list[str] = []

    # ------------------------------------------------------------------
    # Gate 1: text_zero_regression
    # ------------------------------------------------------------------
    s_text = suites.get("text_zero_regression")
    if isinstance(s_text, Mapping):
        if arm in ("gated_lora", "ultravbert_warmstart"):
            max_lg_diff = s_text.get("max_abs_logit_diff")
            if max_lg_diff is None:
                passed = False
                detail = f"max_abs_logit_diff missing (text anchor comparison required for {arm})"
            else:
                val = float(max_lg_diff)
                passed = val <= GATE_GATED_LORA_MAX_LOGIT_DIFF + eps
                detail = (
                    f"arm={arm}: max_abs_logit_diff={val:.8f} "
                    f"(threshold <= {GATE_GATED_LORA_MAX_LOGIT_DIFF:.1e}), "
                    f"max_abs_prob_diff={s_text.get('max_abs_prob_diff')}"
                )
            checks.append(
                {
                    "name": "text_zero_regression",
                    "arm": arm,
                    "passed": bool(passed),
                    "threshold": f"max_abs_logit_diff <= {GATE_GATED_LORA_MAX_LOGIT_DIFF:.1e}",
                    "subchecks": {
                        "max_abs_logit_diff": max_lg_diff,
                        "max_abs_prob_diff": s_text.get("max_abs_prob_diff"),
                    },
                    "detail": detail,
                }
            )
        else:
            # arm == "full_unfreeze": v11_val_drop_pp <= 0.3 AND ex418_unpaid <= 0.25
            ex418 = s_text.get("ex418") or {}
            unpaid_p = ex418.get("unpaid_p_true")
            ex418_ok = unpaid_p is not None and float(unpaid_p) <= GATE_EX418_UNPAID_MAX + eps

            opt = s_text.get("optional_splits") or {}
            v11_entry = opt.get("v11_val") or s_text.get("v11_val")
            drop_pp: float | None = None
            if isinstance(v11_entry, Mapping) and not v11_entry.get("missing"):
                if "drop_pp" in v11_entry and v11_entry["drop_pp"] is not None:
                    drop_pp = float(v11_entry["drop_pp"])
                elif "acc_delta_pp" in v11_entry and v11_entry["acc_delta_pp"] is not None:
                    drop_pp = max(0.0, -float(v11_entry["acc_delta_pp"]))
                else:
                    c_acc = _deep_get_float(v11_entry, [("candidate", "acc"), ("acc",)])
                    a_acc = _deep_get_float(v11_entry, [("anchor", "acc"), ("anchor_acc",)]) or v21.get("v11_val_acc")
                    if c_acc is not None and a_acc is not None:
                        drop_pp = round(max(0.0, (a_acc - c_acc) * 100.0), 4)

            v11_ok = drop_pp is not None and drop_pp <= GATE_FULL_UNFREEZE_MAX_V11_DROP_PP + eps
            passed = bool(v11_ok and ex418_ok)
            detail = (
                f"arm=full_unfreeze: v11_val_drop_pp={drop_pp if drop_pp is not None else 'MISSING'} "
                f"(<= {GATE_FULL_UNFREEZE_MAX_V11_DROP_PP:.1f}pp), "
                f"ex418_unpaid={unpaid_p if unpaid_p is not None else 'MISSING'} "
                f"(<= {GATE_EX418_UNPAID_MAX:.2f})"
            )
            checks.append(
                {
                    "name": "text_zero_regression",
                    "arm": arm,
                    "passed": passed,
                    "threshold": (
                        f"v11_val_drop_pp <= {GATE_FULL_UNFREEZE_MAX_V11_DROP_PP:.1f}pp "
                        f"& ex418_unpaid <= {GATE_EX418_UNPAID_MAX:.2f}"
                    ),
                    "subchecks": {
                        "v11_val_drop_pp": drop_pp,
                        "v11_val_ok": bool(v11_ok),
                        "ex418_unpaid_p_true": unpaid_p,
                        "ex418_ok": bool(ex418_ok),
                    },
                    "detail": detail,
                }
            )
    else:
        skipped_gates.append("text_zero_regression")

    # ------------------------------------------------------------------
    # Gate 2: multi_image_box_lift
    # ------------------------------------------------------------------
    s_box = suites.get("multi_image_box")
    if isinstance(s_box, Mapping):
        sealed = s_box.get("sealed") if isinstance(s_box.get("sealed"), Mapping) else s_box
        p2 = s_box.get("payload2_canary") if isinstance(s_box.get("payload2_canary"), Mapping) else {}

        acc50 = float(sealed.get("acc50", 0.0))
        absent_fp = float(sealed.get("absent_fp_rate", 1.0))
        p2_iou = float(p2.get("iou", 0.0))
        v21_acc50 = float(v21["box_acc50"]) if v21["box_acc50"] is not None else DEFAULT_V21_ZERO_SHOT_BOX_ACC50
        lift_pp = round((acc50 - v21_acc50) * 100.0, 2)

        acc50_ok = (acc50 >= GATE_BOX_MIN_ACC50 - eps) or (lift_pp >= GATE_BOX_MIN_LIFT_PP - eps)
        absent_ok = absent_fp <= GATE_BOX_MAX_ABSENT_FP + eps
        p2_ok = p2_iou >= GATE_PAYLOAD2_MIN_IOU - eps
        passed = bool(acc50_ok and absent_ok and p2_ok)

        checks.append(
            {
                "name": "multi_image_box_lift",
                "passed": passed,
                "threshold": (
                    f"acc50 >= {GATE_BOX_MIN_ACC50:.2f} (or +{GATE_BOX_MIN_LIFT_PP:.0f}pp vs v2.1 {v21_acc50:.4f}), "
                    f"absent_fp <= {GATE_BOX_MAX_ABSENT_FP:.2f}, payload2_iou >= {GATE_PAYLOAD2_MIN_IOU:.2f}"
                ),
                "subchecks": {
                    "acc50": round(acc50, 4),
                    "v21_acc50": round(v21_acc50, 4),
                    "lift_pp": lift_pp,
                    "acc50_ok": bool(acc50_ok),
                    "absent_fp_rate": round(absent_fp, 4),
                    "absent_ok": bool(absent_ok),
                    "payload2_iou": round(p2_iou, 4),
                    "payload2_ok": bool(p2_ok),
                },
                "detail": (
                    f"acc50={acc50:.4f} ({lift_pp:+.2f}pp vs v2.1 {v21_acc50:.4f}), "
                    f"absent_fp={absent_fp:.4f}, payload2_iou={p2_iou:.4f}"
                ),
            }
        )
    else:
        skipped_gates.append("multi_image_box_lift")

    # ------------------------------------------------------------------
    # Gate 3: mm_parity_or_lift
    # ------------------------------------------------------------------
    s_mm = suites.get("mm_ood")
    if isinstance(s_mm, Mapping):
        bms = s_mm.get("benchmarks") if isinstance(s_mm.get("benchmarks"), Mapping) else s_mm
        sub_bm: dict[str, dict[str, Any]] = {}
        v3_core_accs: list[float] = []
        v21_core_accs: list[float] = []
        all_bm_ok = True
        any_v21_missing = False

        for key, v21_key in (("mme", "mme_acc"), ("mmstar", "mmstar_acc"), ("adb_v0", "adb_v0_acc")):
            entry = bms.get(key)
            v3_acc = float(entry["accuracy"]) if isinstance(entry, Mapping) and "accuracy" in entry else None
            base_acc = v21.get(v21_key)
            if v3_acc is None or base_acc is None:
                any_v21_missing = True
                all_bm_ok = False
                sub_bm[key] = {
                    "v3_acc": v3_acc,
                    "v21_acc": base_acc,
                    "delta_pp": None,
                    "passed": False,
                }
            else:
                delta_pp = round((v3_acc - base_acc) * 100.0, 4)
                ok = delta_pp >= GATE_MM_MIN_DELTA_PP - eps
                if not ok:
                    all_bm_ok = False
                v3_core_accs.append(v3_acc)
                v21_core_accs.append(base_acc)
                sub_bm[key] = {
                    "v3_acc": round(v3_acc, 6),
                    "v21_acc": round(base_acc, 6),
                    "delta_pp": delta_pp,
                    "passed": bool(ok),
                }

        v3_macro = round(sum(v3_core_accs) / len(v3_core_accs), 6) if v3_core_accs else None
        v21_macro = round(sum(v21_core_accs) / len(v21_core_accs), 6) if v21_core_accs else v21.get("mm_macro_acc")
        macro_delta_pp = (
            round((v3_macro - v21_macro) * 100.0, 4)
            if (v3_macro is not None and v21_macro is not None)
            else None
        )
        macro_ok = (v3_macro is not None and v21_macro is not None and v3_macro >= v21_macro - eps)
        passed = bool(all_bm_ok and macro_ok and not any_v21_missing)

        parts = []
        for k in ("mme", "mmstar", "adb_v0"):
            d = sub_bm[k]["delta_pp"]
            parts.append(f"{k}={d:+.2f}pp" if d is not None else f"{k}=MISSING")
        parts.append(f"macro={macro_delta_pp:+.2f}pp" if macro_delta_pp is not None else "macro=MISSING")

        checks.append(
            {
                "name": "mm_parity_or_lift",
                "passed": passed,
                "threshold": "MME/MMStar/ADB-v0 each >= -1.0pp vs v2.1 & macro >= v2.1",
                "subchecks": {
                    **sub_bm,
                    "v3_macro_acc": v3_macro,
                    "v21_macro_acc": v21_macro,
                    "macro_delta_pp": macro_delta_pp,
                    "macro_ok": bool(macro_ok),
                },
                "detail": ", ".join(parts),
            }
        )
    else:
        skipped_gates.append("mm_parity_or_lift")

    # ------------------------------------------------------------------
    # Gate 4: unified_calibration
    # ------------------------------------------------------------------
    s_cal = suites.get("unified_calibration")
    if isinstance(s_cal, Mapping):
        regimes = s_cal.get("regimes") if isinstance(s_cal.get("regimes"), Mapping) else s_cal
        unified = regimes.get("unified_text_temp") if isinstance(regimes, Mapping) else None
        u_macro = unified.get("macro") if isinstance(unified, Mapping) else {}
        u_ece = u_macro.get("ece")
        u_cma = u_macro.get("conf_minus_acc")
        u_max_cma = u_macro.get("max_conf_minus_acc", u_cma)

        ece_ok = u_ece is not None and float(u_ece) <= GATE_CAL_MAX_UNIFIED_ECE + eps
        cma_ok = (
            u_cma is not None
            and u_max_cma is not None
            and float(u_cma) <= GATE_CAL_MAX_CONF_MINUS_ACC + eps
            and float(u_max_cma) <= GATE_CAL_MAX_CONF_MINUS_ACC + eps
        )
        passed = bool(ece_ok and cma_ok)

        checks.append(
            {
                "name": "unified_calibration",
                "passed": passed,
                "threshold": (
                    f"unified_macro_ece <= {GATE_CAL_MAX_UNIFIED_ECE:.2f} "
                    f"& conf_minus_acc <= +{GATE_CAL_MAX_CONF_MINUS_ACC:.2f}"
                ),
                "subchecks": {
                    "unified_macro_ece": u_ece,
                    "ece_ok": bool(ece_ok),
                    "unified_macro_conf_minus_acc": u_cma,
                    "unified_max_conf_minus_acc": u_max_cma,
                    "conf_minus_acc_ok": bool(cma_ok),
                    "modality_temp_gap": s_cal.get("modality_temp_gap"),
                },
                "detail": (
                    f"unified_macro_ece={u_ece if u_ece is not None else 'MISSING'}, "
                    f"macro_conf_minus_acc={u_cma if u_cma is not None else 'MISSING'}, "
                    f"max_conf_minus_acc={u_max_cma if u_max_cma is not None else 'MISSING'}"
                ),
            }
        )
    else:
        skipped_gates.append("unified_calibration")

    passed_count = sum(1 for c in checks if c["passed"])
    failed_count = len(checks) - passed_count
    verdict = "GO" if (len(checks) > 0 and failed_count == 0) else "NO-GO"

    return {
        "verdict": verdict,
        "arm": arm,
        "passed_count": passed_count,
        "failed_count": failed_count,
        "total_checked": len(checks),
        "skipped_gates": skipped_gates,
        "checks": checks,
    }


# ---------------------------------------------------------------------------
# 8. Markdown Comparison Renderer (`render_omni_v3_markdown`)
# ---------------------------------------------------------------------------


def _fmt_pct(val: float | None) -> str:
    if val is None:
        return "—"
    return f"{float(val) * 100.0:.2f}%"


def _fmt_num(val: float | None, digits: int = 4) -> str:
    if val is None:
        return "—"
    return f"{float(val):.{digits}f}"


def _fmt_signed(val: float | None, digits: int = 4, suffix: str = "") -> str:
    if val is None:
        return "—"
    return f"{float(val):+.{digits}f}{suffix}"


def render_omni_v3_markdown(report: Mapping[str, Any]) -> str:
    """Render a crisp GitHub-flavored Markdown comparison table for Herb-Omni v3 vs v2.1."""
    lines: list[str] = []
    gates = report.get("gates") or {}
    verdict = gates.get("verdict", "N/A")
    arm = report.get("arm", gates.get("arm", "gated_lora"))

    lines.append(f"# Herb-Omni v3 (No-Bridge) vs v2.1 Eval Scorecard — **{verdict}**")
    lines.append("")
    lines.append(f"- **Candidate:** `{report.get('candidate_ref') or '—'}` (`arm={arm}`)")
    lines.append(f"- **Text Anchor:** `{report.get('text_anchor_ref') or '—'}`")
    lines.append(f"- **v2.1 Baseline:** `{report.get('v21_baseline_ref') or '—'}`")
    lines.append("")

    # GO / NO-GO Gates Summary
    if gates.get("checks"):
        lines.append("## GO / NO-GO Release Gates")
        lines.append("")
        lines.append("| Gate | Status | Threshold | Detail |")
        lines.append("|---|---|---|---|")
        for chk in gates["checks"]:
            st = "**PASS**" if chk["passed"] else "**FAIL**"
            lines.append(f"| `{chk['name']}` | {st} | {chk['threshold']} | {chk['detail']} |")
        lines.append("")

    suites = report.get("suites") if isinstance(report.get("suites"), Mapping) else {}
    v21 = extract_v21_baselines(report.get("v21_baseline"))

    # Suite A: Text Zero-Regression
    s_text = suites.get("text_zero_regression")
    if isinstance(s_text, Mapping):
        lines.append("## Suite A: Text Zero-Regression (`images=None, audio=None`)")
        lines.append("")
        lines.append("| Metric | Value |")
        lines.append("|---|---:|")
        lines.append(f"| Canonical probes (`n`) | {s_text.get('n_probes', 0)} |")
        lines.append(f"| Probe accuracy | {_fmt_pct(s_text.get('probe_acc'))} |")
        lines.append(f"| `max_abs_logit_diff` vs anchor | {_fmt_num(s_text.get('max_abs_logit_diff'), 6)} |")
        lines.append(f"| `max_abs_prob_diff` vs anchor | {_fmt_num(s_text.get('max_abs_prob_diff'), 6)} |")
        ex418 = s_text.get("ex418") or {}
        lines.append(f"| `ex418` `unpaid` P(true) | {_fmt_num(ex418.get('unpaid_p_true'), 4)} |")
        lines.append(f"| `ex418` all 4 phrasings correct | `{ex418.get('all_4_correct')}` |")
        sky = s_text.get("sky_color") or {}
        lines.append(
            f"| `sky_color` canary | `{sky.get('sky_choice')}` (p={_fmt_num(sky.get('sky_p_blue'), 4)}, pass=`{sky.get('passed')}`) |"
        )
        lines.append("")

        opt_splits = s_text.get("optional_splits") or {}
        present_splits = [
            (k, v) for k, v in opt_splits.items() if isinstance(v, Mapping) and not v.get("missing") and "candidate" in v
        ]
        if present_splits:
            lines.append("### Optional Full Text Splits")
            lines.append("")
            lines.append("| Split | N | Cand Acc | Anchor Acc | Δ Acc | Cand NLL | Cand Brier |")
            lines.append("|---|---:|---:|---:|---:|---:|---:|")
            for sname, sdata in present_splits:
                cm = sdata["candidate"]
                am = sdata.get("anchor")
                lines.append(
                    f"| `{sname}` | {cm['n']} | {_fmt_pct(cm['acc'])} | "
                    f"{_fmt_pct(am['acc']) if am else '—'} | "
                    f"{_fmt_signed(sdata.get('acc_delta_pp'), 2, 'pp')} | "
                    f"{_fmt_num(cm['nll'])} | {_fmt_num(cm['brier'])} |"
                )
            lines.append("")

    # Suite B: Multi-Image Cross-Reference `box`
    s_box = suites.get("multi_image_box")
    if isinstance(s_box, Mapping):
        sealed = s_box.get("sealed") or {}
        p2 = s_box.get("payload2_canary") or {}
        v21_b = v21.get("box_acc50")
        lines.append("## Suite B: Multi-Image Cross-Reference `box`")
        lines.append("")
        lines.append("| Metric | Omni v3 | v2.1 Baseline | Δ |")
        lines.append("|---|---:|---:|---:|")
        v3_acc50 = sealed.get("acc50")
        delta_box = (
            round((float(v3_acc50) - float(v21_b)) * 100.0, 2)
            if (v3_acc50 is not None and v21_b is not None)
            else None
        )
        lines.append(f"| `multi_image_box_sealed_v1` Acc@50 | {_fmt_pct(v3_acc50)} | {_fmt_pct(v21_b)} | {_fmt_signed(delta_box, 2, 'pp')} |")
        lines.append(f"| Acc@75 | {_fmt_pct(sealed.get('acc75'))} | — | — |")
        lines.append(f"| PointAcc | {_fmt_pct(sealed.get('point_acc'))} | — | — |")
        lines.append(f"| mIoU | {_fmt_num(sealed.get('miou'))} | — | — |")
        lines.append(f"| Distractor Confusion Rate | {_fmt_pct(sealed.get('distractor_confusion_rate'))} | — | — |")
        lines.append(f"| Absent-Target FP Rate | {_fmt_pct(sealed.get('absent_fp_rate'))} | — | — |")
        lines.append(f"| Box Confidence MAE | {_fmt_num(sealed.get('conf_mae'))} | — | — |")
        lines.append(
            f"| Payload 2 `<water_molecule>` IoU | {_fmt_num(p2.get('iou'))} (pt_in_gt=`{p2.get('point_in_gt')}`, noul={_fmt_num(p2.get('has_water_noul'))}) | — | — |"
        )
        lines.append("")

    # Suite C: Multimodal Understanding (OOD)
    s_mm = suites.get("mm_ood")
    if isinstance(s_mm, Mapping):
        bms = s_mm.get("benchmarks") or {}
        lines.append(f"## Suite C: Multimodal Understanding OOD (`seed={s_mm.get('seed', DEFAULT_SEED)}`)")
        lines.append("")
        lines.append("| Benchmark | N | Omni v3 Acc | v2.1 Acc | Δ Acc | Uncal NLL | Uncal Brier | Uncal ECE |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|")
        for key, label, v21_key in (
            ("mme", "MME (`noul`)", "mme_acc"),
            ("mmstar", "MMStar (`choice`)", "mmstar_acc"),
            ("adb_v0", "AudioDecisionBench-v0 (`choice`)", "adb_v0_acc"),
            ("omni_av", "Omni AV (`parquet`)", ""),
        ):
            m = bms.get(key)
            if not isinstance(m, Mapping):
                continue
            b_acc = v21.get(v21_key) if v21_key else None
            d_pp = round((float(m["accuracy"]) - float(b_acc)) * 100.0, 2) if b_acc is not None else None
            lines.append(
                f"| {label} | {m.get('n', 0)} | {_fmt_pct(m.get('accuracy'))} | "
                f"{_fmt_pct(b_acc)} | {_fmt_signed(d_pp, 2, 'pp')} | "
                f"{_fmt_num(m.get('nll'))} | {_fmt_num(m.get('brier'))} | {_fmt_num(m.get('ece'))} |"
            )
        v3_mac = s_mm.get("macro_acc")
        v21_mac = v21.get("mm_macro_acc")
        d_mac = round((float(v3_mac) - float(v21_mac)) * 100.0, 2) if (v3_mac is not None and v21_mac is not None) else None
        lines.append(
            f"| **Core Macro (MME/MMStar/ADB)** | — | **{_fmt_pct(v3_mac)}** | "
            f"{_fmt_pct(v21_mac)} | {_fmt_signed(d_mac, 2, 'pp')} | — | — | — |"
        )
        lines.append("")

    # Suite D: Unified Single-Temperature Calibration
    s_cal = suites.get("unified_calibration")
    if isinstance(s_cal, Mapping):
        regimes = s_cal.get("regimes") or {}
        lines.append("## Suite D: Unified Single-Temperature vs Modality-Specific Calibration (FP64)")
        lines.append("")
        lines.append("| Regime | Scope | N | NLL | Brier | ECE | Conf - Acc |")
        lines.append("|---|---|---:|---:|---:|---:|---:|")
        for rkey, rlabel in (
            ("uncalibrated", "Uncalibrated (`T=1`)"),
            ("unified_text_temp", "Unified Text `T`"),
            ("modality_specific_temp", "Modality-Specific `T`"),
        ):
            rdata = regimes.get(rkey)
            if not isinstance(rdata, Mapping):
                continue
            by_mod = rdata.get("by_modality") or {}
            for mname in sorted(by_mod.keys()):
                mm = by_mod[mname]
                lines.append(
                    f"| {rlabel} | `{mname}` | {mm['n']} | {_fmt_num(mm['nll'])} | "
                    f"{_fmt_num(mm['brier'])} | {_fmt_num(mm['ece'])} | {_fmt_signed(mm['conf_minus_acc'], 4)} |"
                )
            mac = rdata.get("macro") or {}
            lines.append(
                f"| **{rlabel}** | **macro** | {mac.get('total_n', 0)} | **{_fmt_num(mac.get('nll'))}** | "
                f"**{_fmt_num(mac.get('brier'))}** | **{_fmt_num(mac.get('ece'))}** | "
                f"**{_fmt_signed(mac.get('conf_minus_acc'), 4)}** |"
            )
        gap = s_cal.get("modality_temp_gap") or {}
        lines.append("")
        lines.append(
            f"- **Modality-Temp Gap (`Unified - Specific`):** "
            f"ΔECE={_fmt_signed(gap.get('ece_gap_unified_minus_specific'), 4)}, "
            f"ΔNLL={_fmt_signed(gap.get('nll_gap_unified_minus_specific'), 4)}, "
            f"ΔBrier={_fmt_signed(gap.get('brier_gap_unified_minus_specific'), 4)}, "
            f"`gap_closed={gap.get('gap_closed')}`"
        )
        lines.append("")

    return "\n".join(lines).rstrip() + "\n"


# ---------------------------------------------------------------------------
# 9. CLI Entrypoint
# ---------------------------------------------------------------------------


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Head-to-head eval harness comparing Herb-Omni v3 ('No-Bridge') vs Herb-Omni v2.1."
    )
    ap.add_argument("--candidate", type=str, required=True, help="Path or HF ref for Herb-Omni v3 candidate.")
    ap.add_argument("--candidate-rev", type=str, default=None, help="Optional HF revision for candidate.")
    ap.add_argument(
        "--base-v114",
        type=str,
        default=None,
        help="Optional local path or HF ref for base herb-150m v1.1.4 when loading an omni_v3_trainable.safetensors dir.",
    )
    ap.add_argument(
        "--omni-v21",
        type=str,
        default=None,
        help="Optional local path or HF ref for omni v2.1 vision/audio encoders when loading an omni_v3_trainable.safetensors dir.",
    )
    ap.add_argument(
        "--text-anchor",
        type=str,
        default=DEFAULT_TEXT_ANCHOR_REF,
        help=f"Text anchor model ref (default: {DEFAULT_TEXT_ANCHOR_REF}).",
    )
    ap.add_argument(
        "--text-anchor-rev",
        type=str,
        default=DEFAULT_TEXT_ANCHOR_REV,
        help=f"Text anchor revision (default: {DEFAULT_TEXT_ANCHOR_REV}).",
    )
    ap.add_argument(
        "--v21-baseline-json",
        type=Path,
        default=None,
        help="Optional v2.1 baseline JSON (e.g., ~/bucket/calibration/mm_v21_evals_crosscheck_20261201/mm_v211_ood_crossgrade.json).",
    )
    ap.add_argument(
        "--arm",
        type=str,
        default="gated_lora",
        choices=VALID_ARMS,
        help="Training arm governing Gate 1 text zero-regression rules (default: gated_lora).",
    )
    ap.add_argument(
        "--suites",
        type=str,
        default="all",
        help="Suites to run: all or comma-separated subset of text,box,mm,cal (default: all).",
    )
    ap.add_argument(
        "--sealed-box-manifest",
        type=Path,
        default=Path(DEFAULT_SEALED_BOX_MANIFEST),
        help=f"Path to multi_image_box_sealed_v1 manifest JSONL (default: {DEFAULT_SEALED_BOX_MANIFEST}).",
    )
    ap.add_argument("--mme-n", type=int, default=600, help="Number of shuffled MME yes/no rows (default: 600).")
    ap.add_argument("--mmstar-n", type=int, default=500, help="Number of shuffled MMStar A/B/C/D rows (default: 500).")
    ap.add_argument("--adb-max", type=int, default=1989, help="Max AudioDecisionBench-v0 test rows (default: 1989).")
    ap.add_argument("--seed", type=int, default=DEFAULT_SEED, help=f"Deterministic slice seed (default: {DEFAULT_SEED}).")
    ap.add_argument("--v11-val", type=Path, default=None, help="Optional v11_val parquet/jsonl for Suite A.")
    ap.add_argument("--negation-noul", type=Path, default=None, help="Optional negation_noul parquet/jsonl for Suite A.")
    ap.add_argument("--entity-other-sealed", type=Path, default=None, help="Optional entity_other_sealed JSONL for Suite A.")
    ap.add_argument("--omni-av-parquet", type=Path, default=None, help="Optional joint Image+Audio parquet for Suite C.")
    ap.add_argument("--batch-size", type=int, default=32, help="Inference batch size (default: 32).")
    ap.add_argument("--high-res", action="store_true", help="Enable high-res NaFlex vision mode.")
    ap.add_argument("--device", type=str, default="cuda", help="Torch device (default: cuda).")
    ap.add_argument("--out", type=Path, default=None, help="Optional output JSON report path.")
    ap.add_argument("--markdown-out", type=Path, default=None, help="Optional output Markdown report path.")
    return ap


def _format_ref(ref: str | None, rev: str | None) -> str | None:
    if not ref:
        return None
    return f"{ref}@{rev}" if rev else ref


def _strip_private_keys(obj: Any) -> Any:
    if isinstance(obj, Mapping):
        return {k: _strip_private_keys(v) for k, v in obj.items() if not str(k).startswith("_")}
    if isinstance(obj, list):
        return [_strip_private_keys(v) for v in obj]
    return obj


def main(argv: Sequence[str] | None = None) -> int:
    ap = build_arg_parser()
    args = ap.parse_args(argv)
    t0 = time.perf_counter()

    selected = parse_suite_selection(args.suites)
    if "cal" in selected and "mm" not in selected:
        selected.add("mm")

    v21_baseline: dict[str, Any] | None = None
    v21_ref: str | None = None
    if args.v21_baseline_json is not None:
        bp = Path(remap_bucket_path(args.v21_baseline_json))
        v21_baseline = json.loads(bp.read_text(encoding="utf-8"))
        v21_ref = str(bp)

    cand_ref = _format_ref(args.candidate, args.candidate_rev)
    anchor_ref = _format_ref(args.text_anchor, args.text_anchor_rev)
    print(f"[eval_omni_v3] loading candidate {cand_ref} on {args.device} ...", flush=True)
    load_kw: dict[str, Any] = {"revision": args.candidate_rev, "device": args.device}
    if args.base_v114 is not None or args.omni_v21 is not None or is_omni_v3_trainable_dir(args.candidate):
        load_kw["base_v114"] = args.base_v114
        load_kw["base_v114_rev"] = args.text_anchor_rev
        load_kw["omni_v21"] = args.omni_v21
    cand_model = load_herb_model(args.candidate, **load_kw)
    cal_params = extract_model_calibration_params(cand_model)

    suites_out: dict[str, Any] = {}
    raw_by_modality: dict[str, dict[str, Any]] = {}
    raw_by_benchmark: dict[str, dict[str, Any]] = {}

    if "text" in selected:
        print(f"[eval_omni_v3] Suite A: loading text anchor {anchor_ref} ...", flush=True)
        anchor_model = load_herb_model(args.text_anchor, revision=args.text_anchor_rev, device=args.device)
        s_a = suite_text_zero_regression(
            cand_model,
            anchor_model,
            v11_val_path=args.v11_val,
            negation_noul_path=args.negation_noul,
            entity_other_sealed_path=args.entity_other_sealed,
            batch_size=args.batch_size,
        )
        unload_herb_model(anchor_model)
        if s_a.get("_raw_text_cal", {}).get("logits"):
            raw_by_modality["text"] = s_a["_raw_text_cal"]
        suites_out["text_zero_regression"] = s_a

    if "box" in selected:
        print(f"[eval_omni_v3] Suite B: evaluating multi_image_box_sealed_v1 + Payload 2 ...", flush=True)
        suites_out["multi_image_box"] = suite_multi_image_box(
            cand_model,
            manifest_path=args.sealed_box_manifest,
            high_res=args.high_res,
        )

    if "mm" in selected:
        print(f"[eval_omni_v3] Suite C: evaluating MME({args.mme_n}) / MMStar({args.mmstar_n}) / ADB-v0({args.adb_max}) ...", flush=True)
        s_c = suite_mm_ood(
            cand_model,
            mme_n=args.mme_n,
            mmstar_n=args.mmstar_n,
            adb_max=args.adb_max,
            seed=args.seed,
            omni_av_parquet=args.omni_av_parquet,
            batch_size=min(16, args.batch_size),
            high_res=args.high_res,
        )
        for mod_k, mod_v in s_c.get("_raw_by_modality", {}).items():
            raw_by_modality[mod_k] = mod_v
        raw_by_benchmark.update(s_c.get("_raw_by_benchmark", {}))
        suites_out["mm_ood"] = s_c

    unload_herb_model(cand_model)

    if "cal" in selected and raw_by_modality:
        print("[eval_omni_v3] Suite D: scoring unified vs modality-specific calibration in FP64 ...", flush=True)
        suites_out["unified_calibration"] = suite_unified_calibration(
            raw_by_modality,
            cal_params,
            raw_by_benchmark=raw_by_benchmark,
        )

    clean_suites = _strip_private_keys(suites_out)
    report: dict[str, Any] = {
        "schema_version": "omni_v3_vs_v21_eval_v1",
        "candidate_ref": cand_ref,
        "text_anchor_ref": anchor_ref,
        "v21_baseline_ref": v21_ref,
        "arm": args.arm,
        "config": {
            "suites": sorted(selected),
            "sealed_box_manifest": remap_bucket_path(args.sealed_box_manifest),
            "mme_n": args.mme_n,
            "mmstar_n": args.mmstar_n,
            "adb_max": args.adb_max,
            "seed": args.seed,
            "batch_size": args.batch_size,
            "high_res": bool(args.high_res),
            "device": args.device,
        },
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "suites": clean_suites,
        "v21_baseline": v21_baseline,
    }
    report["gates"] = evaluate_omni_v3_gates(report, v21_baseline, arm=args.arm)

    md = render_omni_v3_markdown(report)
    print("\n" + md, flush=True)

    if args.out is not None:
        out_p = Path(remap_bucket_path(args.out))
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"[eval_omni_v3] wrote JSON report -> {out_p}", flush=True)

    if args.markdown_out is not None:
        md_p = Path(remap_bucket_path(args.markdown_out))
        md_p.parent.mkdir(parents=True, exist_ok=True)
        md_p.write_text(md, encoding="utf-8")
        print(f"[eval_omni_v3] wrote Markdown report -> {md_p}", flush=True)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
