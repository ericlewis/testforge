#!/usr/bin/env python3
"""Train & certify `audio_decision_lora` (`~14.8 MB` BF16) for Native Audio & Cross-Modal AV Grounding.

Plugs cleanly into `audio_decision_pack_v1` (`train.parquet` / `train.jsonl` and
`eval_sealed.parquet` / `eval_sealed.jsonl`):
  `id, split, source, family, task_type (choice|noul|score), question, options_json|options,
   gold_key, gold_idx|label, audio_path, image_path, infonce_caption|caption, license, license_tier`

Architecture & Safety Guarantees:
  1. Exact `0.00000000` bit-identity on text-only (`modality_lora_context(False), audio_lora_context(False)`).
  2. Exact `0.00000000` bit-identity on Stage-2 vision-only (`modality_lora_context(True), audio_lora_context(False)`).
  3. Stage-0.5 Audio-Text Backbone-Through Symmetric InfoNCE + Stage-2 Joint Audio/AV (`choice`,
     `noul`, `score`) with persistent InfoNCE anchor & strict `#715` zero-WD audit.
  4. Built-in Before-vs-After blind sealed evaluation with Real-vs-Silence (`zeros_like(wav)`),
     AV Real-vs-Blank Image (`gray 128`), per-family / per-task-type metrics, and `#422` concrete
     before-vs-after predictions.
"""

from __future__ import annotations

import argparse
import collections
import json
import math
import os
import random
import sys
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["TORCH_DISABLE_NATIVE_JIT"] = "1"

import numpy as np
import soundfile as sf
import torch

if hasattr(torch, "_native") and hasattr(torch._native, "registry"):
    torch._native.registry.deregister_op_overrides(disable_dsl_names=["triton"])

import torch.nn.functional as F
from PIL import Image
from safetensors.torch import load_file, save_file
from transformers import AutoModel, AutoModelForMultipleChoice, AutoTokenizer

_REPO_ROOT = Path(__file__).resolve().parent.parent
for _p in (str(_REPO_ROOT / "src"), str(_REPO_ROOT / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from testforge.modeling.audio_lora import (  # noqa: E402
    attach_audio_lora,
    audio_lora_context,
    extract_audio_lora_state_dict,
    load_audio_lora_state_dict,
)
from testforge.modeling.herb_omni_v3 import (  # noqa: E402
    HerbOmniV3,
    HerbOmniV3Config,
    ModalityLoRAConfig,
    modality_lora_context,
)
from testforge.modeling.omniv3_infonce import (  # noqa: E402
    compute_symmetric_infonce_loss,
    init_infonce_logit_scale,
)
from testforge.training.losses import is_zero_wd_param  # noqa: E402
from run_omni_v3_spark_gpu import (  # noqa: E402
    _load_media_preprocessors,
    compute_ece,
    encode_image_to_span,
    eval_text_probes,
    forward_decision_inline,
)


def load_audio_decision_rows(pack_dir: Path, *, split: str = "train") -> list[dict[str, Any]]:
    """Load `train.{jsonl,parquet}` or `eval_sealed.{jsonl,parquet}` from `pack_dir`."""
    candidates = (
        ("train.jsonl", "train.parquet")
        if split == "train"
        else ("eval_sealed.jsonl", "eval_sealed.parquet", "eval.jsonl", "eval.parquet")
    )
    for name in candidates:
        p = pack_dir / name
        if p.is_file():
            if name.endswith(".jsonl"):
                return [
                    json.loads(ln)
                    for ln in p.read_text(encoding="utf-8").splitlines()
                    if ln.strip()
                ]
            import pyarrow.parquet as pq

            return pq.read_table(str(p)).to_pylist()
    raise FileNotFoundError(f"Expected one of {candidates} in {pack_dir}")


def normalize_audio_row(row: Mapping[str, Any], pack_dir: Path) -> dict[str, Any]:
    """Normalize `audio_decision_pack_v1` JSONL or parquet row for training/evaluation."""
    tt = str(row.get("task_type") or "choice").strip().lower()
    raw_opts = row.get("options")
    if raw_opts is None and isinstance(row.get("options_json"), str):
        raw_opts = json.loads(row["options_json"])

    if tt == "noul":
        if isinstance(raw_opts, Mapping) and len(raw_opts) == 2:
            options = {str(k): str(v) for k, v in raw_opts.items()}
        else:
            options = {"false": "No / False", "true": "Yes / True"}
        opt_keys = list(options.keys())
        gk = row.get("gold_key")
        if gk is not None and str(gk) in opt_keys:
            gold_idx = opt_keys.index(str(gk))
        else:
            lbl = row.get("label")
            if lbl is None:
                lbl = row.get("gold_idx", 0)
            if isinstance(lbl, bool):
                target_key = "true" if lbl else "false"
                gold_idx = opt_keys.index(target_key) if target_key in opt_keys else (1 if lbl else 0)
            elif isinstance(lbl, (int, float)):
                gold_idx = 1 if float(lbl) >= 0.5 else 0
            else:
                target_key = "true" if str(lbl).strip().lower() in ("true", "yes", "1") else "false"
                gold_idx = opt_keys.index(target_key) if target_key in opt_keys else (1 if target_key == "true" else 0)
    elif tt == "score":
        if isinstance(raw_opts, Mapping):
            options = {str(k): str(v) for k, v in raw_opts.items()}
        elif isinstance(raw_opts, (list, tuple)) and raw_opts:
            options = {str(x): str(x) for x in raw_opts}
        else:
            options = {str(k): str(k) for k in range(1, 6)}
        opt_keys = list(options.keys())
        gk = row.get("gold_key")
        if gk is not None and str(gk) in opt_keys:
            gold_idx = opt_keys.index(str(gk))
        else:
            lbl = row.get("label", row.get("gold_idx", 0))
            gold_idx = int(lbl) if isinstance(lbl, (int, float)) else 0
            gold_idx = max(0, min(len(options) - 1, gold_idx))
    else:
        tt = "choice"
        if isinstance(raw_opts, Mapping):
            options = {str(k): str(v) for k, v in raw_opts.items()}
        elif isinstance(raw_opts, (list, tuple)):
            options = {str(x): str(x) for x in raw_opts}
        else:
            raise ValueError(f"Unsupported options in row {row.get('id')}: {raw_opts!r}")
        opt_keys = list(options.keys())
        gk = row.get("gold_key")
        if gk is not None and str(gk) in opt_keys:
            gold_idx = opt_keys.index(str(gk))
        else:
            lbl = row.get("label", row.get("gold_idx", 0))
            gold_idx = int(lbl) if isinstance(lbl, (int, float)) else 0
            gold_idx = max(0, min(len(options) - 1, gold_idx))

    aud_rel = str(row["audio_path"])
    aud_abs = Path(aud_rel) if Path(aud_rel).is_absolute() else (pack_dir / aud_rel)
    img_rel = row.get("image_path")
    img_abs = None
    if img_rel:
        ip = Path(str(img_rel))
        img_abs = ip if ip.is_absolute() else (pack_dir / str(img_rel))

    state = row.get("state")
    if isinstance(state, Mapping):
        state_obj = dict(state)
    elif isinstance(state, str) and state.strip():
        try:
            parsed = json.loads(state)
            state_obj = dict(parsed) if isinstance(parsed, Mapping) else {"context": state}
        except Exception:
            state_obj = {"context": state}
    else:
        state_obj = {}
    if "audio" not in state_obj:
        state_obj["audio"] = "<audio>"
    if img_abs is not None and "image" not in state_obj:
        state_obj["image"] = "<image>"
    state_str = json.dumps(state_obj, ensure_ascii=False)

    opt_keys = list(options.keys())
    return {
        "id": str(row.get("id", "")),
        "family": str(row.get("family") or row.get("category") or "audio"),
        "source": str(row.get("source") or ""),
        "task_type": tt,
        "question": str(row["question"]),
        "options": options,
        "opt_keys": opt_keys,
        "gold_idx": int(gold_idx),
        "gold_key": opt_keys[int(gold_idx)],
        "state_str": state_str,
        "audio_path": aud_abs,
        "image_path": img_abs,
        "caption": str(row.get("caption") or row.get("infonce_caption") or row["question"]),
    }


def _load_wav_16k(path: Path) -> np.ndarray:
    wav, sr = sf.read(str(path), dtype="float32")
    if wav.ndim > 1:
        wav = wav.mean(axis=-1)
    if int(sr) != 16000:
        n_out = max(1, int(round(len(wav) * 16000.0 / float(sr))))
        wav = np.interp(
            np.linspace(0.0, 1.0, n_out, endpoint=False),
            np.linspace(0.0, 1.0, len(wav), endpoint=False),
            wav,
        ).astype(np.float32)
    return wav.astype(np.float32)


@torch.no_grad()
def precompute_frozen_media_cache(
    model: HerbOmniV3,
    preproc_mod: Any,
    items: Sequence[Mapping[str, Any]],
    device: torch.device,
) -> tuple[dict[str, tuple[torch.Tensor, int]], dict[str, tuple[torch.Tensor, tuple[int, int]]]]:
    """Pre-encode all unique WAVs (Dasheng) and PNGs (SigLIP2) once on GPU (10x speedup)."""
    adtype = next(model.audio_encoder.parameters()).dtype
    vdtype = next(model.vision_encoder.parameters()).dtype

    audio_cache: dict[str, tuple[torch.Tensor, int]] = {}
    unique_auds = sorted({str(it["audio_path"]) for it in items})
    # Batch Dasheng encoding in chunks of 32 for fast GB10 precompute
    for i in range(0, len(unique_auds), 32):
        batch_paths = unique_auds[i : i + 32]
        wavs = [_load_wav_16k(Path(p)) for p in batch_paths]
        mels, actual_frames = preproc_mod.dasheng_log_mel_spectrogram(
            wavs, sampling_rate=16000, device=device, dtype=adtype
        )
        enc_hidden = model.audio_encoder(mels)  # [B, T, 768]
        for j, p in enumerate(batch_paths):
            audio_cache[p] = (
                enc_hidden[j].detach().to(dtype=torch.bfloat16, device="cpu").contiguous(),
                int(actual_frames[j]),
            )

    # Canonical silence WAV (2.0s @ 16kHz zeros) for Real-vs-Silence causal control
    sil_wav = np.zeros(32000, dtype=np.float32)
    sil_mels, sil_frames = preproc_mod.dasheng_log_mel_spectrogram(
        [sil_wav], sampling_rate=16000, device=device, dtype=adtype
    )
    sil_hidden = model.audio_encoder(sil_mels)
    audio_cache["__SILENCE__"] = (
        sil_hidden[0].detach().to(dtype=torch.bfloat16, device="cpu").contiguous(),
        int(sil_frames[0]),
    )

    vision_cache: dict[str, tuple[torch.Tensor, tuple[int, int]]] = {}
    unique_imgs = sorted({str(it["image_path"]) for it in items if it["image_path"] is not None})
    for p in unique_imgs:
        im = Image.open(p).convert("RGB")
        pv, pm, shapes = preproc_mod.preprocess_siglip2_naflex_images(
            [im], patch_size=16, max_num_patches=256, device=device, dtype=vdtype
        )
        vis_out = model.vision_encoder(
            pixel_values=pv, pixel_attention_mask=pm, spatial_shapes=shapes
        ).last_hidden_state
        hp, wp = int(shapes[0, 0].item()), int(shapes[0, 1].item())
        vision_cache[p] = (
            vis_out[0].detach().to(dtype=torch.bfloat16, device="cpu").contiguous(),
            (hp, wp),
        )

    # Canonical neutral gray image (96x96) for AV Real-vs-Blank causal control
    blank_im = Image.new("RGB", (96, 96), (128, 128, 128))
    pv, pm, shapes = preproc_mod.preprocess_siglip2_naflex_images(
        [blank_im], patch_size=16, max_num_patches=256, device=device, dtype=vdtype
    )
    vis_out = model.vision_encoder(
        pixel_values=pv, pixel_attention_mask=pm, spatial_shapes=shapes
    ).last_hidden_state
    vision_cache["__BLANK_IMAGE__"] = (
        vis_out[0].detach().to(dtype=torch.bfloat16, device="cpu").contiguous(),
        (int(shapes[0, 0].item()), int(shapes[0, 1].item())),
    )

    return audio_cache, vision_cache


def _span_from_audio_cache(
    model: HerbOmniV3,
    audio_cache: Mapping[str, tuple[torch.Tensor, int]],
    key_path: str,
    device: torch.device,
) -> Any:
    enc_cpu, mel_frames = audio_cache[key_path]
    proj_dtype = next(model.audio_projector.parameters()).dtype
    enc_dev = enc_cpu.to(device=device, dtype=proj_dtype)
    return model.prepare_audio_span("audio", enc_dev, actual_mel_frames=mel_frames)


def _span_from_vision_cache(
    model: HerbOmniV3,
    vision_cache: Mapping[str, tuple[torch.Tensor, tuple[int, int]]],
    key_path: str,
    device: torch.device,
) -> Any:
    vis_cpu, shape_hw = vision_cache[key_path]
    proj_dtype = next(model.vision_projector.parameters()).dtype
    vis_dev = vis_cpu.to(device=device, dtype=proj_dtype)
    span, _ = model.prepare_vision_span("image", vis_dev, shape_hw, high_res=False)
    return span


@torch.no_grad()
def eval_vision_only_probes(
    model: HerbOmniV3,
    m114: Any,
    preproc_mod: Any,
    tokenizer: Any,
    device: torch.device,
) -> np.ndarray:
    """Deterministic vision-only probes under `modality_lora_context(True), audio_lora_context(False)`."""
    model.eval()
    red_im = Image.new("RGB", (64, 64), (220, 30, 30))
    blue_im = Image.new("RGB", (64, 64), (30, 30, 220))
    outs: list[np.ndarray] = []
    with modality_lora_context(True), audio_lora_context(False):
        for im in (red_im, blue_im):
            span, _ = encode_image_to_span(model, preproc_mod, im, "img0", high_res=False, device=device)
            logits = forward_decision_inline(
                model,
                m114,
                tokenizer,
                '{"photo": "<img0>"}',
                "Is the image predominantly red?",
                {"false": "false", "true": "true"},
                kind="noul",
                media_spans=[span],
                device=device,
            )
            outs.append(logits.detach().float().cpu().numpy().reshape(-1))
    return np.concatenate(outs, axis=0)


@torch.no_grad()
def evaluate_audio_sealed_suite(
    model: HerbOmniV3,
    m114: Any,
    tokenizer: Any,
    eval_items: Sequence[Mapping[str, Any]],
    audio_cache: Mapping[str, tuple[torch.Tensor, int]],
    vision_cache: Mapping[str, tuple[torch.Tensor, tuple[int, int]]],
    device: torch.device,
    *,
    use_audio_lora: bool,
    ablate_audio: bool = False,
    ablate_image: bool = False,
) -> dict[str, Any]:
    """Evaluate `audio_decision_sealed_v1` with optional silence / blank-image causal controls."""
    model.eval()
    probs_all: list[np.ndarray] = []
    labels_all: list[int] = []
    nlls: list[float] = []
    by_family: dict[str, dict[str, list[Any]]] = collections.defaultdict(
        lambda: {"probs": [], "labels": [], "nlls": []}
    )
    by_task: dict[str, dict[str, list[Any]]] = collections.defaultdict(
        lambda: {"probs": [], "labels": [], "nlls": []}
    )
    per_row: list[dict[str, Any]] = []

    with modality_lora_context(True), audio_lora_context(use_audio_lora):
        for it in eval_items:
            aud_key = "__SILENCE__" if ablate_audio else str(it["audio_path"])
            spans = [_span_from_audio_cache(model, audio_cache, aud_key, device)]
            if it["image_path"] is not None:
                img_key = "__BLANK_IMAGE__" if ablate_image else str(it["image_path"])
                spans.append(_span_from_vision_cache(model, vision_cache, img_key, device))
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                logits = forward_decision_inline(
                    model,
                    m114,
                    tokenizer,
                    it["state_str"],
                    it["question"],
                    it["options"],
                    kind=it["task_type"],
                    media_spans=spans,
                    device=device,
                )
            logits_f = logits.detach().float().view(-1)
            probs = torch.softmax(logits_f, dim=-1).cpu().numpy()
            gold = int(it["gold_idx"])
            pred_idx = int(np.argmax(probs))
            p_gold = float(max(probs[gold], 1e-12))
            nll = float(-math.log(p_gold))

            probs_all.append(probs)
            labels_all.append(gold)
            nlls.append(nll)
            fam = str(it["family"])
            tt = str(it["task_type"])
            by_family[fam]["probs"].append(probs)
            by_family[fam]["labels"].append(gold)
            by_family[fam]["nlls"].append(nll)
            by_task[tt]["probs"].append(probs)
            by_task[tt]["labels"].append(gold)
            by_task[tt]["nlls"].append(nll)

            per_row.append(
                {
                    "id": it["id"],
                    "family": fam,
                    "task_type": tt,
                    "question": it["question"],
                    "gold_key": it["gold_key"],
                    "pred_key": it["opt_keys"][pred_idx],
                    "correct": bool(pred_idx == gold),
                    "p_gold": round(p_gold, 4),
                    "p_pred": round(float(probs[pred_idx]), 4),
                }
            )

    def _agg(ps: Sequence[np.ndarray], ls: Sequence[int], ns: Sequence[float]) -> dict[str, Any]:
        if not ps:
            return {"n": 0, "acc": 0.0, "nll": 0.0, "ece": 0.0}
        acc = float(np.mean([int(np.argmax(p)) == int(y) for p, y in zip(ps, ls)]))
        return {
            "n": len(ps),
            "acc": round(acc, 5),
            "nll": round(float(np.mean(ns)), 5),
            "ece": compute_ece(ps, ls),
        }

    return {
        "overall": _agg(probs_all, labels_all, nlls),
        "by_family": {
            k: _agg(v["probs"], v["labels"], v["nlls"]) for k, v in sorted(by_family.items())
        },
        "by_task_type": {
            k: _agg(v["probs"], v["labels"], v["nlls"]) for k, v in sorted(by_task.items())
        },
        "per_row": per_row,
    }


@torch.no_grad()
def measure_audio_real_vs_silence_embed_l2(
    model: HerbOmniV3,
    eval_items: Sequence[Mapping[str, Any]],
    audio_cache: Mapping[str, tuple[torch.Tensor, int]],
    device: torch.device,
    *,
    use_audio_lora: bool,
    sample_n: int = 32,
) -> float:
    """Measure mean L2 distance between real-audio and silence Layer-24 UltraBERT pools."""
    model.eval()
    with modality_lora_context(True), audio_lora_context(use_audio_lora):
        sil_span = _span_from_audio_cache(model, audio_cache, "__SILENCE__", device)
        sil_out = model.backbone(inputs_embeds=sil_span.embeds.unsqueeze(0), use_cache=False)
        sil_hs = sil_out[0] if isinstance(sil_out, tuple) else sil_out.last_hidden_state
        sil_vec = F.normalize(sil_hs[0].float().mean(dim=0), dim=-1)

        diffs: list[float] = []
        for it in eval_items[:sample_n]:
            sp = _span_from_audio_cache(model, audio_cache, str(it["audio_path"]), device)
            out = model.backbone(inputs_embeds=sp.embeds.unsqueeze(0), use_cache=False)
            hs = out[0] if isinstance(out, tuple) else out.last_hidden_state
            vec = F.normalize(hs[0].float().mean(dim=0), dim=-1)
            diffs.append(float(torch.norm(vec - sil_vec, p=2).item()))
    return round(float(np.mean(diffs)) if diffs else 0.0, 5)


def build_audio_lora_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Train & certify decoupled audio_decision_lora (~14.8 MB BF16)")
    p.add_argument("--base-v114", type=Path, required=True)
    p.add_argument("--omni-v21", type=Path, required=True)
    p.add_argument("--w25-ckpt", type=Path, required=True)
    p.add_argument("--pack-dir", type=Path, required=True)
    p.add_argument("--eval-dir", type=Path, default=None)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--lora-rank", type=int, default=64)
    p.add_argument("--lora-alpha", type=float, default=64.0)
    p.add_argument("--default-image-tokens", type=int, default=64)
    p.add_argument("--highres-image-tokens", type=int, default=256)
    p.add_argument("--audio-lora-rank", type=int, default=28)
    p.add_argument("--audio-lora-alpha", type=float, default=28.0)
    p.add_argument("--stage05-steps", type=int, default=300)
    p.add_argument("--stage05-batch", type=int, default=16)
    p.add_argument("--stage2-steps", type=int, default=1200)
    p.add_argument("--grad-accum", type=int, default=4)
    p.add_argument("--lr-audio-lora", type=float, default=1.5e-4)
    p.add_argument("--lr-audio-proj", type=float, default=4.0e-4)
    p.add_argument("--infonce-weight", type=float, default=0.25)
    p.add_argument("--seed", type=int, default=20261201)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_audio_lora_arg_parser().parse_args(argv)
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(int(args.seed))
    torch.manual_seed(int(args.seed))
    np.random.seed(int(args.seed))

    raw_rows = load_audio_decision_rows(args.pack_dir, split="train")
    items = [normalize_audio_row(r, args.pack_dir) for r in raw_rows]
    fam_buckets: dict[str, list[int]] = collections.defaultdict(list)
    for idx, it in enumerate(items):
        fam_buckets[it["family"]].append(idx)
    fam_names = sorted(fam_buckets.keys())
    print(
        f"[audio-lora] Loaded {len(items)} train rows across {fam_names} from {args.pack_dir}",
        flush=True,
    )

    eval_items: list[dict[str, Any]] = []
    if args.eval_dir is not None:
        raw_eval = load_audio_decision_rows(args.eval_dir, split="eval")
        eval_items = [normalize_audio_row(r, args.eval_dir) for r in raw_eval]
        print(f"[audio-lora] Loaded {len(eval_items)} sealed eval rows from {args.eval_dir}", flush=True)

    preproc_mod = _load_media_preprocessors(args.omni_v21)
    tokenizer = AutoTokenizer.from_pretrained(str(args.base_v114))
    m114 = AutoModelForMultipleChoice.from_pretrained(
        str(args.base_v114), trust_remote_code=True, attn_implementation="sdpa"
    ).to(device).eval()
    m21 = AutoModel.from_pretrained(str(args.omni_v21), trust_remote_code=True).to(device).eval()

    cfg_v3 = HerbOmniV3Config(
        hidden_size=int(getattr(m114.config, "hidden_size", 768)),
        num_hidden_layers=int(getattr(m114.config, "num_hidden_layers", 24)),
        default_image_tokens=int(args.default_image_tokens),
        highres_box_tokens=int(args.highres_image_tokens),
        shared_state_dense_sdpa_max_len=1024,
        modality_lora=ModalityLoRAConfig(
            rank=int(args.lora_rank), alpha=float(args.lora_alpha), dropout=0.0
        ),
        has_audio=True,
        has_box_head=True,
    )
    model = HerbOmniV3(
        cfg_v3,
        backbone=m114.model if hasattr(m114, "model") else m114.backbone,
        vision_encoder=m21.vision_encoder,
        audio_encoder=m21.audio_encoder,
        decision_head=m114.head,
        attach_lora=True,
    ).to(device)
    model.vision_encoder.eval()
    model.audio_encoder.eval()

    w25_sd = load_file(str(args.w25_ckpt), device="cpu")
    model.load_state_dict(w25_sd, strict=False)

    t_cache = time.time()
    audio_cache, vision_cache = precompute_frozen_media_cache(
        model, preproc_mod, items + eval_items, device
    )
    print(
        f"[audio-lora] Precomputed frozen features in {time.time() - t_cache:.1f}s "
        f"(audio={len(audio_cache)}, vision={len(vision_cache)})",
        flush=True,
    )

    # Exact zero-drift baselines BEFORE attaching AudioLoRALinear
    text_before = eval_text_probes(model, m114, tokenizer, device)
    vision_before = eval_vision_only_probes(model, m114, preproc_mod, tokenizer, device)

    # Blind sealed baseline BEFORE audio_decision_lora training
    eval_before: dict[str, Any] | None = None
    embed_l2_before: float | None = None
    if eval_items:
        eval_before = evaluate_audio_sealed_suite(
            model, m114, tokenizer, eval_items, audio_cache, vision_cache, device,
            use_audio_lora=False,
        )
        embed_l2_before = measure_audio_real_vs_silence_embed_l2(
            model, eval_items, audio_cache, device, use_audio_lora=False
        )
        print(
            f"[audio-lora] BEFORE baseline sealed_acc={eval_before['overall']['acc']:.4f} "
            f"nll={eval_before['overall']['nll']:.4f} embed_l2={embed_l2_before:.4f} "
            f"by_family={ {k: v['acc'] for k, v in eval_before['by_family'].items()} }",
            flush=True,
        )

    wrapped = attach_audio_lora(
        model.backbone,
        rank=int(args.audio_lora_rank),
        alpha=float(args.audio_lora_alpha),
        dropout=0.0,
        lora_dtype=torch.float32,
    )
    print(f"[audio-lora] Attached {len(wrapped)} AudioLoRALinear layers (r={args.audio_lora_rank})", flush=True)

    # Freeze EVERYTHING except audio_lora_*, audio_projector.*, and aud_start/end_embed
    for p in model.parameters():
        p.requires_grad_(False)
    aud_lora_decay: list[torch.nn.Parameter] = []
    aud_proj_decay: list[torch.nn.Parameter] = []
    aud_nodecay: list[torch.nn.Parameter] = []
    decay_names: list[str] = []
    for name, p in model.named_parameters():
        if name.endswith(".audio_lora_A") or name.endswith(".audio_lora_B"):
            p.requires_grad_(True)
            aud_lora_decay.append(p)
            decay_names.append(name)
        elif name.startswith("audio_projector.") or name in ("aud_start_embed", "aud_end_embed"):
            p.requires_grad_(True)
            if is_zero_wd_param(name, ndim=p.ndim):
                aud_nodecay.append(p)
            else:
                aud_proj_decay.append(p)
                decay_names.append(name)

    # Strict #715 zero-WD audit
    zero_wd_violations = [n for n in decay_names if is_zero_wd_param(n, ndim=2)]
    if zero_wd_violations:
        raise RuntimeError(f"Zero-WD audit failed: {zero_wd_violations}")

    logit_scale = init_infonce_logit_scale(device=device, init_temp=0.07)
    all_trainable = aud_lora_decay + aud_proj_decay + aud_nodecay + [logit_scale]
    pgs = [
        {"params": aud_lora_decay, "lr": float(args.lr_audio_lora), "base_lr": float(args.lr_audio_lora), "weight_decay": 0.01},
        {"params": aud_proj_decay, "lr": float(args.lr_audio_proj), "base_lr": float(args.lr_audio_proj), "weight_decay": 0.01},
        {"params": aud_nodecay + [logit_scale], "lr": float(args.lr_audio_proj), "base_lr": float(args.lr_audio_proj), "weight_decay": 0.0},
    ]
    opt = torch.optim.AdamW(pgs)

    # Precompute frozen UltraBERT L24 caption embeddings for Stage-0.5 Audio-Text InfoNCE
    backbone = model.backbone
    txt_embs: list[torch.Tensor] = []
    with torch.no_grad(), modality_lora_context(False), audio_lora_context(False):
        for i in range(0, len(items), 64):
            caps = [it["caption"] for it in items[i : i + 64]]
            enc = tokenizer(caps, padding=True, truncation=True, max_length=96, return_tensors="pt").to(device)
            out = backbone(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"], use_cache=False)
            hs = out[0] if isinstance(out, tuple) else out.last_hidden_state
            mask = enc["attention_mask"].unsqueeze(-1).float()
            emb = F.normalize((hs.float() * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1.0), dim=-1)
            txt_embs.append(emb.cpu())
    all_txt_emb = torch.cat(txt_embs, dim=0)

    def _encode_audio_batch_emb(batch_items: list[dict[str, Any]]) -> torch.Tensor:
        spans = [
            _span_from_audio_cache(model, audio_cache, str(it["audio_path"]), device).embeds
            for it in batch_items
        ]
        max_len = max(s.shape[0] for s in spans)
        h_dim = spans[0].shape[1]
        padded = torch.zeros((len(spans), max_len, h_dim), device=device, dtype=spans[0].dtype)
        attn_mask = torch.zeros((len(spans), max_len), device=device, dtype=torch.long)
        for bi, sp in enumerate(spans):
            seg_len = sp.shape[0]
            padded[bi, :seg_len] = sp
            attn_mask[bi, :seg_len] = 1
        with modality_lora_context(True), audio_lora_context(True):
            out = model.backbone(inputs_embeds=padded, attention_mask=attn_mask, use_cache=False)
            hs = out[0] if isinstance(out, tuple) else out.last_hidden_state
        mask_f = attn_mask.unsqueeze(-1).float()
        pooled = (hs.float() * mask_f).sum(dim=1) / mask_f.sum(dim=1).clamp(min=1.0)
        return F.normalize(pooled, dim=-1)

    # Stage 0.5: Audio-Text Backbone-Through Symmetric InfoNCE
    model.train()
    model.vision_encoder.eval()
    model.audio_encoder.eval()
    s05_final_loss: float | None = None
    t_s05 = time.time()
    if int(args.stage05_steps) > 0:
        w05 = max(10, int(0.1 * args.stage05_steps))
        for step in range(1, int(args.stage05_steps) + 1):
            sc = (
                step / float(w05)
                if step <= w05
                else (
                    0.1
                    + 0.9
                    * 0.5
                    * (1.0 + math.cos(math.pi * (step - w05) / float(max(1, args.stage05_steps - w05))))
                )
            )
            for pg in opt.param_groups:
                pg["lr"] = pg["base_lr"] * sc
            idxs = rng.sample(range(len(items)), min(int(args.stage05_batch), len(items)))
            b_items = [items[j] for j in idxs]
            b_txt = all_txt_emb[idxs].to(device)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                a_emb = _encode_audio_batch_emb(b_items)
                l_nce, _ = compute_symmetric_infonce_loss(a_emb, b_txt, logit_scale)
            l_nce.backward()
            torch.nn.utils.clip_grad_norm_(all_trainable, 1.0)
            opt.step()
            s05_final_loss = float(l_nce.item())
            if step % 50 == 0 or step == int(args.stage05_steps):
                print(
                    f"[audio-lora-s05] step {step}/{args.stage05_steps} loss={s05_final_loss:.4f} "
                    f"out_scale={float(model.audio_projector.out_scale.item()):.4f} "
                    f"elapsed={time.time() - t_s05:.1f}s",
                    flush=True,
                )

    # Stage 2: Family-Balanced Joint Audio + Cross-Modal AV Decision Training + InfoNCE Anchor
    w2 = max(20, int(0.08 * args.stage2_steps))
    ema_loss: float | None = None
    t_s2 = time.time()
    for step in range(1, int(args.stage2_steps) + 1):
        sc = (
            step / float(w2)
            if step <= w2
            else (
                0.1
                + 0.9
                * 0.5
                * (1.0 + math.cos(math.pi * (step - w2) / float(max(1, args.stage2_steps - w2))))
            )
        )
        for pg in opt.param_groups:
            pg["lr"] = pg["base_lr"] * sc
        opt.zero_grad(set_to_none=True)
        step_loss = 0.0
        with modality_lora_context(True), audio_lora_context(True):
            for ga in range(int(args.grad_accum)):
                fam = fam_names[(step * int(args.grad_accum) + ga) % len(fam_names)]
                it = items[rng.choice(fam_buckets[fam])]
                spans = [_span_from_audio_cache(model, audio_cache, str(it["audio_path"]), device)]
                if it["image_path"] is not None:
                    spans.append(_span_from_vision_cache(model, vision_cache, str(it["image_path"]), device))
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                    logits = forward_decision_inline(
                        model,
                        m114,
                        tokenizer,
                        it["state_str"],
                        it["question"],
                        it["options"],
                        kind=it["task_type"],
                        media_spans=spans,
                        device=device,
                    )
                    ce = F.cross_entropy(logits.view(1, -1).float(), torch.tensor([it["gold_idx"]], device=device))
                (ce / float(args.grad_accum)).backward()
                step_loss += float(ce.item()) / float(args.grad_accum)
        if float(args.infonce_weight) > 0.0 and (step % 4 == 0):
            idxs = rng.sample(range(len(items)), min(12, len(items)))
            b_items = [items[j] for j in idxs]
            b_txt = all_txt_emb[idxs].to(device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                a_emb = _encode_audio_batch_emb(b_items)
                l_anc, _ = compute_symmetric_infonce_loss(a_emb, b_txt, logit_scale)
            (float(args.infonce_weight) * l_anc).backward()
        torch.nn.utils.clip_grad_norm_(all_trainable, 1.0)
        opt.step()
        ema_loss = step_loss if ema_loss is None else (0.9 * ema_loss + 0.1 * step_loss)
        if step % 100 == 0 or step == int(args.stage2_steps):
            print(
                f"[audio-lora-s2] step {step}/{args.stage2_steps} ema_loss={ema_loss:.4f} "
                f"out_scale={float(model.audio_projector.out_scale.item()):.4f} "
                f"elapsed={time.time() - t_s2:.1f}s",
                flush=True,
            )

    # Exact Zero-Drift Verification
    model.eval()
    with audio_lora_context(False):
        text_after = eval_text_probes(model, m114, tokenizer, device)
        vision_after = eval_vision_only_probes(model, m114, preproc_mod, tokenizer, device)
    text_diff = float(np.max(np.abs(text_after - text_before)))
    vision_diff = float(np.max(np.abs(vision_after - vision_before)))

    # Save BF16 Safetensors Artifacts
    audio_lora_sd = extract_audio_lora_state_dict(model, dtype=torch.bfloat16, flat_candle_keys=True)
    audio_proj_sd = {
        k: v.detach().to(dtype=torch.bfloat16, device="cpu").contiguous()
        for k, v in model.state_dict().items()
        if k.startswith("audio_projector.") or k in ("aud_start_embed", "aud_end_embed")
    }
    lora_p = args.out_dir / "audio_decision_lora.safetensors"
    proj_p = args.out_dir / "audio_projector.safetensors"
    save_file(audio_lora_sd, str(lora_p))
    save_file(audio_proj_sd, str(proj_p))

    # Reload exported BF16 artifacts back into model so sealed eval certifies exact deployed weights!
    reloaded_lora_n = load_audio_lora_state_dict(model, load_file(str(lora_p), device="cpu"))
    reloaded_proj_sd = load_file(str(proj_p), device="cpu")
    model.load_state_dict(reloaded_proj_sd, strict=False)
    with audio_lora_context(False):
        text_reload_diff = float(np.max(np.abs(eval_text_probes(model, m114, tokenizer, device) - text_before)))
        vision_reload_diff = float(
            np.max(np.abs(eval_vision_only_probes(model, m114, preproc_mod, tokenizer, device) - vision_before))
        )
    print(
        f"[audio-lora] Reloaded {reloaded_lora_n} BF16 audio_lora tensors + {len(reloaded_proj_sd)} projector tensors | "
        f"post-reload text_diff={text_reload_diff} vision_diff={vision_reload_diff}",
        flush=True,
    )

    # Full Blind Sealed Evaluation + Causal Controls (Real-vs-Silence & AV Real-vs-Blank)
    eval_section: dict[str, Any] = {}
    if eval_items:
        eval_after = evaluate_audio_sealed_suite(
            model, m114, tokenizer, eval_items, audio_cache, vision_cache, device,
            use_audio_lora=True,
        )
        eval_silence = evaluate_audio_sealed_suite(
            model, m114, tokenizer, eval_items, audio_cache, vision_cache, device,
            use_audio_lora=True, ablate_audio=True,
        )
        av_only = [it for it in eval_items if it["image_path"] is not None]
        eval_av_blank = evaluate_audio_sealed_suite(
            model, m114, tokenizer, av_only, audio_cache, vision_cache, device,
            use_audio_lora=True, ablate_image=True,
        ) if av_only else None
        embed_l2_after = measure_audio_real_vs_silence_embed_l2(
            model, eval_items, audio_cache, device, use_audio_lora=True
        )

        # Build #422 concrete before-vs-after sample table (3 per family)
        before_by_id = {r["id"]: r for r in (eval_before["per_row"] if eval_before else [])}
        sil_by_id = {r["id"]: r for r in eval_silence["per_row"]}
        blank_by_id = {r["id"]: r for r in (eval_av_blank["per_row"] if eval_av_blank else [])}
        concrete_samples: list[dict[str, Any]] = []
        fam_seen: dict[str, int] = collections.defaultdict(int)
        for row in eval_after["per_row"]:
            fam = row["family"]
            if fam_seen[fam] >= 3:
                continue
            fam_seen[fam] += 1
            b = before_by_id.get(row["id"], {})
            s = sil_by_id.get(row["id"], {})
            bl = blank_by_id.get(row["id"], {})
            concrete_samples.append(
                {
                    "id": row["id"],
                    "family": fam,
                    "task_type": row["task_type"],
                    "question": row["question"],
                    "gold_key": row["gold_key"],
                    "before_pred": b.get("pred_key"),
                    "before_p_gold": b.get("p_gold"),
                    "after_pred": row["pred_key"],
                    "after_p_gold": row["p_gold"],
                    "after_correct": row["correct"],
                    "silence_pred": s.get("pred_key"),
                    "silence_p_gold": s.get("p_gold"),
                    "blank_image_pred": bl.get("pred_key") if bl else None,
                }
            )

        # Save full blind per-row predictions JSONL for independent @vp-evals verification
        pred_jsonl = args.out_dir / "eval_sealed_predictions.jsonl"
        with pred_jsonl.open("w", encoding="utf-8") as fh:
            for r in eval_after["per_row"]:
                b = before_by_id.get(r["id"], {})
                s = sil_by_id.get(r["id"], {})
                bl = blank_by_id.get(r["id"], {})
                rec = {
                    **r,
                    "before_pred_key": b.get("pred_key"),
                    "before_p_gold": b.get("p_gold"),
                    "silence_pred_key": s.get("pred_key"),
                    "silence_p_gold": s.get("p_gold"),
                    "blank_image_pred_key": bl.get("pred_key") if bl else None,
                }
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")

        real_acc = float(eval_after["overall"]["acc"])
        sil_acc = float(eval_silence["overall"]["acc"])
        av_real_acc = float(eval_after["by_family"].get("av_congruence", {}).get("acc", 0.0))
        av_sil_acc = float(eval_silence["by_family"].get("av_congruence", {}).get("acc", 0.0))
        av_blank_acc = float(eval_av_blank["overall"]["acc"]) if eval_av_blank else 0.0

        # Per-(family, task_type) full causal table across all 8 slices
        by_ft_rows: dict[tuple[str, str], list[dict[str, Any]]] = collections.defaultdict(list)
        for r in eval_after["per_row"]:
            by_ft_rows[(r["family"], r["task_type"])].append(r)
        by_family_task: dict[str, dict[str, Any]] = {}
        for (fam, tt), rs in sorted(by_ft_rows.items()):
            n_ft = len(rs)
            b_acc = sum(1 for r in rs if before_by_id.get(r["id"], {}).get("correct")) / max(1, n_ft)
            a_acc = sum(1 for r in rs if r["correct"]) / max(1, n_ft)
            s_acc = sum(1 for r in rs if sil_by_id.get(r["id"], {}).get("correct")) / max(1, n_ft)
            bl_rs = [blank_by_id[r["id"]] for r in rs if r["id"] in blank_by_id]
            bl_acc = (sum(1 for b in bl_rs if b["correct"]) / len(bl_rs)) if bl_rs else None
            entry: dict[str, Any] = {
                "n": n_ft,
                "before_acc": round(b_acc, 5),
                "after_acc": round(a_acc, 5),
                "silence_acc": round(s_acc, 5),
                "real_minus_silence_pp": round((a_acc - s_acc) * 100.0, 2),
            }
            if bl_acc is not None:
                entry["blank_image_acc"] = round(bl_acc, 5)
                entry["real_minus_blank_image_pp"] = round((a_acc - bl_acc) * 100.0, 2)
            by_family_task[f"{fam}/{tt}"] = entry

        eval_section = {
            "before_baseline": {
                "overall": eval_before["overall"] if eval_before else None,
                "by_family": eval_before["by_family"] if eval_before else None,
                "by_task_type": eval_before["by_task_type"] if eval_before else None,
                "audio_real_vs_silence_embed_l2": embed_l2_before,
            },
            "after_audio_lora": {
                "overall": eval_after["overall"],
                "by_family": eval_after["by_family"],
                "by_task_type": eval_after["by_task_type"],
                "audio_real_vs_silence_embed_l2": embed_l2_after,
            },
            "causal_controls": {
                "real_acc": round(real_acc, 5),
                "silence_acc": round(sil_acc, 5),
                "real_minus_silence_pp": round((real_acc - sil_acc) * 100.0, 2),
                "by_family_silence_acc": {
                    k: v["acc"] for k, v in eval_silence["by_family"].items()
                },
                "by_family_real_minus_silence_pp": {
                    k: round((eval_after["by_family"][k]["acc"] - eval_silence["by_family"][k]["acc"]) * 100.0, 2)
                    for k in eval_after["by_family"]
                },
                "by_family_task": by_family_task,
                "av_real_acc": round(av_real_acc, 5),
                "av_silence_acc": round(av_sil_acc, 5),
                "av_real_minus_silence_pp": round((av_real_acc - av_sil_acc) * 100.0, 2),
                "av_blank_image_acc": round(av_blank_acc, 5),
                "av_real_minus_blank_image_pp": round((av_real_acc - av_blank_acc) * 100.0, 2),
            },
            "concrete_predictions": concrete_samples,
        }

    report = {
        "audio_lora_rank": int(args.audio_lora_rank),
        "audio_lora_tensors": len(audio_lora_sd),
        "audio_lora_safetensors_mb": round(lora_p.stat().st_size / (1024 * 1024), 2),
        "audio_projector_safetensors_mb": round(proj_p.stat().st_size / (1024 * 1024), 2),
        "audio_projector_out_scale": round(float(model.audio_projector.out_scale.item()), 5),
        "zero_wd_audit_violations": zero_wd_violations,
        "train_rows": len(items),
        "eval_rows": len(eval_items),
        "stage05_steps": int(args.stage05_steps),
        "stage05_final_loss": round(s05_final_loss, 5) if s05_final_loss is not None else None,
        "stage2_steps": int(args.stage2_steps),
        "stage2_final_ema_loss": round(ema_loss, 5) if ema_loss is not None else None,
        "text_max_abs_logit_diff": text_diff,
        "vision_only_max_abs_logit_diff": vision_diff,
        "post_reload_audio_lora_tensors": int(reloaded_lora_n),
        "post_reload_text_max_abs_logit_diff": text_reload_diff,
        "post_reload_vision_only_max_abs_logit_diff": vision_reload_diff,
        "sealed_eval": eval_section,
        "elapsed_s": round(time.time() - t0, 1),
    }
    (args.out_dir / "audio_decision_lora_report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(f"[audio-lora] DONE in {report['elapsed_s']}s | text_diff={text_diff} vision_diff={vision_diff}", flush=True)
    if eval_section:
        print(
            f"[audio-lora] SEALED EVAL: before={eval_section['before_baseline']['overall']['acc']:.4f} -> "
            f"after={eval_section['after_audio_lora']['overall']['acc']:.4f} | "
            f"real-silence={eval_section['causal_controls']['real_minus_silence_pp']:+.2f}pp | "
            f"av_real-blank={eval_section['causal_controls']['av_real_minus_blank_image_pp']:+.2f}pp",
            flush=True,
        )
    if text_diff > 1e-6 or vision_diff > 1e-6:
        raise RuntimeError(f"Zero-drift violated: text={text_diff}, vision={vision_diff}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
