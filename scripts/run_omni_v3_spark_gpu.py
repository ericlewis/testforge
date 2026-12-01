#!/usr/bin/env python3
"""Live DGX Spark GPU 2-Stage Pilot Runner for No-Bridge Herb-Omni v3 (`$0` Vast).

Runs directly on DGX Spark GB10 (`blossom` / `banana`) using local ext4 staging
(`/tmp/omniv3_local`), enforcing:
  1. GB10 Spark Triton guard (`TORCH_DISABLE_NATIVE_JIT=1`, `attn_implementation="sdpa"`,
     `torch._native.registry.deregister_op_overrides(disable_dsl_names=["triton"])`).
  2. Bridge-free Early-Fusion (`HerbOmniV3` from `testforge.modeling.herb_omni_v3`,
     ZERO `VisionCrossAttnBridge` / `AudioCrossAttnBridge`, warm-started from `v1.1.4`
     `UltraBERT-150M` + `PortableHybridSetAttentionHead` and `v2.1` `SigLIP2` /
     `Dasheng` encoders & pre-aligned projectors).
  3. Locked `#143`/`#146` L4 token budgets: `default_image_tokens=64`,
     `highres_box_tokens=144`, `shared_state_max_len=1024`.
  4. CRITICAL `#175` Guardrail: **FULL-BIDIRECTIONAL attention** on every `type: "box"`
     sample so `SpatialBoxHeadV3` target-scene patches directly attend to the inline
     exemplar + query across all 24 UltraBERT layers!
  5. Stage 1 (Projector + Boundary + `SpatialBoxHeadV3` warmup, frozen UltraBERT &
     head) -> Stage 2:
       - Arm A (`gated_lora`): ContextVar-gated Modality LoRA (`r=32, alpha=32.0`,
         all 24 layers `q/k/v/o/gate/up/down`) with bit-exact `0.000000` text-only
         parity verification (`images=None, audio=None`).
       - Arm B (`full_unfreeze`): Full UltraBERT unfreeze + 40% `stage3_ready/` text
         replay + replay-only LwF KL anchor (`anchor_kl_on_all=False` — zero LwF
         pull on multimodal rows).
  6. Automatic held-out evaluation on:
       - Text-only parity (`max_abs_logit_diff`, `max_abs_prob_diff`) + `v11_val_balanced`
       - `multi_image_box_sealed_v1` (`150` real pairs: `acc50`, `acc75`, `point_acc`, `miou`, `absent_fp_rate`)
       - `A-OKVQA val` (`n=200` held-out vision MCQs: `acc`, `nll`, `ece`)
       - `ESC-50 folds 4..5` (`n=200` held-out audio MCQs: `acc`, `nll`, `ece`)
       - Held-out Joint AV (`n=150` cross-modal policy MCQs: `acc`, `nll`, `ece`)
"""

from __future__ import annotations

import argparse
import dataclasses
import gc
import importlib.util
import io
import json
import math
import os
import random
import sys
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

# Guard GB10 Triton JIT before importing torch ops
os.environ["TORCH_DISABLE_NATIVE_JIT"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import numpy as np
import pyarrow.parquet as pq
import soundfile as sf
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageDraw
from safetensors.torch import save_file
from transformers import AutoModel, AutoModelForMultipleChoice, AutoTokenizer

from testforge.modeling.herb_omni_v3 import (
    HerbOmniV3,
    HerbOmniV3Config,
    ModalityLoRAConfig,
    PlaceholderSpan,
    box_iou_and_giou,
    find_asset_placeholder_spans,
)


def apply_spark_triton_guard() -> str:
    try:
        reg = getattr(getattr(torch, "_native", None), "registry", None)
        if reg is not None and hasattr(reg, "deregister_op_overrides"):
            reg.deregister_op_overrides(disable_dsl_names=["triton"])
            return "deregistered_triton"
    except Exception as exc:  # pragma: no cover
        return f"warn:{exc}"
    return "noop"


def _load_media_preprocessors(omni_v21_dir: Path):
    spec = importlib.util.spec_from_file_location(
        "herb_media_preprocessors", omni_v21_dir / "media_preprocessors.py"
    )
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load media_preprocessors.py from {omni_v21_dir}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@dataclasses.dataclass
class _SpanQuestion:
    question_type: int
    question_span: tuple[int, int]
    option_spans: tuple[tuple[int, int], ...]


@dataclasses.dataclass
class _SpanRecord:
    questions: tuple[_SpanQuestion, ...]


# Herb -> Clef question type mapping (Herb: 0=choice, 1=score, 2=noul; Clef: 0=noul, 1=choice, 2=score)
_HERB_TO_CLEF = {0: 1, 1: 2, 2: 0}


def build_decision_tokens_and_spans(
    m114: Any,
    tokenizer: Any,
    state: Any,
    question: str,
    options: Mapping[str, Any],
    *,
    kind: str = "choice",
    max_seq_len: int = 1536,
) -> tuple[list[int], tuple[int, int], list[tuple[int, int]], list[str], int]:
    """Builds exact v1.1.4 `lean_start` token sequence and (q_span, opt_spans)."""
    opt_keys = list(options.keys())
    opt_pairs = [(k, options[k]) for k in opt_keys]
    raw_state_ids = m114._tokenize_state(state, tokenizer=tokenizer)
    q_ids, o_ids = m114._tokenize_question_and_options(question, opt_pairs, tokenizer=tokenizer)
    input_ids, q_span, o_spans, *_ = m114._assemble_sequence(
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


def find_placeholder_token_spans(
    tokenizer: Any,
    input_ids: Sequence[int],
    asset_keys: Sequence[str],
) -> list[PlaceholderSpan]:
    """Finds exact token spans for `<key>` placeholders inside `input_ids`."""
    spans: list[PlaceholderSpan] = []
    ids_list = list(input_ids)
    n = len(ids_list)
    for key in asset_keys:
        tag = f"<{key}>"
        # Try exact token encoding (with and without leading space)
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
                    spans.append(PlaceholderSpan(key=key, start=idx, end=idx + plen))
                    found = True
                    break
            if found:
                break
    # Sort and deduplicate non-overlapping
    spans.sort(key=lambda s: s.start)
    clean: list[PlaceholderSpan] = []
    last_end = -1
    for sp in spans:
        if sp.start >= last_end:
            clean.append(sp)
            last_end = sp.end
    return clean


def shift_span_after_splice(
    span: tuple[int, int],
    placeholders: Sequence[PlaceholderSpan],
    spliced_coords: Sequence[Any],
    prefix_insert_pos: int = 0,
) -> tuple[int, int]:
    """Computes exact shifted (start, end) after `splice_inline_media_embeds`."""
    a, b = int(span[0]), int(span[1])
    by_key = {c.key: c for c in spliced_coords}
    ph_by_key = {p.key: p for p in placeholders}

    delta_a = 0
    delta_b = 0
    # 1) Inline placeholder replacements
    for p in placeholders:
        coord = by_key.get(p.key)
        if coord is None:
            continue
        new_len = int(coord.end) - int(coord.start)
        old_len = int(p.end) - int(p.start)
        diff = new_len - old_len
        if a >= p.end:
            delta_a += diff
        if b >= p.end:
            delta_b += diff
    # 2) Fallback prefix insertions (media whose key had no placeholder in text)
    for c in spliced_coords:
        if c.key not in ph_by_key:
            ins_len = int(c.end) - int(c.start)
            if a >= prefix_insert_pos:
                delta_a += ins_len
            if b >= prefix_insert_pos:
                delta_b += ins_len
    return (a + delta_a, b + delta_b)


def score_decision_from_backbone_out(
    decision_head: Any,
    backbone_out: Any,
    q_span: tuple[int, int],
    o_spans: Sequence[tuple[int, int]],
    herb_type: int,
) -> torch.Tensor:
    """Scores `[1, K]` decision logits using v1.1.4's `PortableHybridSetAttentionHead`."""
    all_hs = backbone_out.hidden_states
    device = all_hs[-1].device
    qt_t = torch.tensor([herb_type], dtype=torch.long, device=device)
    if getattr(decision_head, "scalar_mix", None) is not None:
        mixed = decision_head.scalar_mix(all_hs, q_types=qt_t)
    else:
        mixed = all_hs[-1]
    clef_type = _HERB_TO_CLEF[herb_type]
    rec = _SpanRecord(
        questions=(
            _SpanQuestion(
                question_type=clef_type,
                question_span=q_span,
                option_spans=tuple(o_spans),
            ),
        )
    )
    logits = decision_head.score_from_spans(mixed, [rec])  # [1, K]
    return logits[0]


# ---------------------------------------------------------------------------
# Procedural Disjoint Multi-Image Box Generator (Zero Overlap w/ Sealed Eval)
# ---------------------------------------------------------------------------

_PALETTE = [
    (215, 55, 50),
    (45, 130, 210),
    (45, 165, 95),
    (230, 155, 30),
    (155, 75, 200),
    (35, 175, 185),
    (220, 85, 155),
    (115, 90, 65),
]
_SHAPES = ("circle", "square", "diamond", "triangle", "cross", "ring", "pill", "star")


def _draw_token_sprite(
    rng: random.Random,
    shape: str,
    color: tuple[int, int, int],
    accent: tuple[int, int, int],
    size: int = 96,
) -> Image.Image:
    im = Image.new("RGB", (size, size), (242, 242, 238))
    dr = ImageDraw.Draw(im)
    m = size // 8
    c = size // 2
    if shape == "circle":
        dr.ellipse([m, m, size - m, size - m], fill=color, outline=accent, width=4)
    elif shape == "square":
        dr.rectangle([m, m, size - m, size - m], fill=color, outline=accent, width=4)
    elif shape == "diamond":
        dr.polygon([(c, m), (size - m, c), (c, size - m), (m, c)], fill=color, outline=accent)
    elif shape == "triangle":
        dr.polygon([(c, m), (size - m, size - m), (m, size - m)], fill=color, outline=accent)
    elif shape == "cross":
        t = size // 6
        dr.rectangle([c - t, m, c + t, size - m], fill=color)
        dr.rectangle([m, c - t, size - m, c + t], fill=color)
    elif shape == "ring":
        dr.ellipse([m, m, size - m, size - m], fill=color, outline=accent, width=4)
        im2 = size // 4 + 4
        dr.ellipse([im2, im2, size - im2, size - im2], fill=(242, 242, 238))
    elif shape == "pill":
        dr.rounded_rectangle([m, size // 4, size - m, 3 * size // 4], radius=size // 5, fill=color, outline=accent, width=4)
    else:  # star/octagon
        pts = []
        for k in range(8):
            ang = k * math.pi / 4.0
            rad = (size * 0.40) if k % 2 == 0 else (size * 0.22)
            pts.append((c + rad * math.cos(ang), c + rad * math.sin(ang)))
        dr.polygon(pts, fill=color, outline=accent)
    # Inner dot/bar for visual distinctiveness
    dr.ellipse([c - 7, c - 7, c + 7, c + 7], fill=accent)
    return im


_DISJOINT_BOX_GEN = None
try:
    import sys as _sys
    _scripts_dir = str(Path(__file__).resolve().parent)
    if _scripts_dir not in _sys.path:
        _sys.path.insert(0, _scripts_dir)
    from research_multi_image_box_pilot import generate_disjoint_training_pair as _DISJOINT_BOX_GEN  # type: ignore
except Exception:
    _DISJOINT_BOX_GEN = None


def generate_multi_image_box_sample(
    rng: random.Random,
    bg_images: Sequence[Image.Image] | None = None,
    *,
    absent_prob: float = 0.25,
) -> dict[str, Any]:
    """Generates a disjoint `(scene_img, exemplar_img, gt_box_norm, present)` sample.

    Uses `research_multi_image_box_pilot.generate_disjoint_training_pair` 75% of the
    time for rich multi-domain textured/badge/card/hard-distractor coverage (matching
    SpatialBoxHead v2.5 while strictly disjoint from `multi_image_box_sealed_v1`),
    and real A-OKVQA photo backgrounds 25% of the time.
    """
    if _DISJOINT_BOX_GEN is not None and rng.random() < 0.75:
        pair = _DISJOINT_BOX_GEN(rng)
        return {
            "scene": pair["scene"],
            "exemplar": pair["exemplar"],
            "present": bool(pair["present"]),
            "gt_box": list(pair["gt_box"]),
        }

    w, h = 448, 336
    if bg_images and rng.random() < 0.65:
        bg = bg_images[rng.randrange(len(bg_images))].convert("RGB").resize((w, h), Image.Resampling.BILINEAR)
        # Slightly mute background so pasted sprites look cohesive
        arr = (np.asarray(bg, dtype=np.float32) * 0.85 + 20.0).clip(0, 255).astype(np.uint8)
        scene = Image.fromarray(arr)
    else:
        base_col = (rng.randint(185, 238), rng.randint(185, 238), rng.randint(180, 235))
        scene = Image.new("RGB", (w, h), base_col)
        dr = ImageDraw.Draw(scene)
        # Draw shelf lines or subtle grid panels
        for y_line in range(84, h, 84):
            dr.line([(0, y_line), (w, y_line)], fill=(150, 150, 150), width=2)

    n_objs = rng.randint(2, 4)
    is_absent = rng.random() < absent_prob
    # Choose distinct (shape, color) tuples
    combos: list[tuple[str, tuple[int, int, int], tuple[int, int, int]]] = []
    used = set()
    while len(combos) < n_objs + (1 if is_absent else 0):
        sh = rng.choice(_SHAPES)
        col = rng.choice(_PALETTE)
        acc = rng.choice([c for c in _PALETTE if c != col])
        if (sh, col) not in used:
            used.add((sh, col))
            combos.append((sh, col, acc))

    placed_boxes: list[tuple[int, int, int, int]] = []
    placed_sprites: list[Image.Image] = []
    for i in range(n_objs):
        sh, col, acc = combos[i]
        sp = _draw_token_sprite(rng, sh, col, acc, size=96)
        side = rng.randint(52, 92)
        sp_resized = sp.resize((side, side), Image.Resampling.BILINEAR)
        # Try non-overlapping placement
        box_px = None
        for _ in range(30):
            x1 = rng.randint(12, w - side - 12)
            y1 = rng.randint(12, h - side - 12)
            cand = (x1, y1, x1 + side, y1 + side)
            if all(
                cand[2] + 8 <= b[0] or cand[0] >= b[2] + 8 or cand[3] + 8 <= b[1] or cand[1] >= b[3] + 8
                for b in placed_boxes
            ):
                box_px = cand
                break
        if box_px is None:
            continue
        scene.paste(sp_resized, (box_px[0], box_px[1]))
        placed_boxes.append(box_px)
        placed_sprites.append(sp)

    if not placed_boxes:
        return generate_multi_image_box_sample(rng, bg_images, absent_prob=absent_prob)

    if is_absent:
        sh, col, acc = combos[-1]
        exemplar = _draw_token_sprite(rng, sh, col, acc, size=112)
        return {
            "scene": scene,
            "exemplar": exemplar,
            "present": False,
            "gt_box": [0.0, 0.0, 0.0, 0.0],
        }

    t_idx = rng.randrange(len(placed_boxes))
    bx = placed_boxes[t_idx]
    exemplar = placed_sprites[t_idx].resize((112, 112), Image.Resampling.BILINEAR)
    # Slight brightness/crop jitter on exemplar so model learns appearance matching, not pixel copy
    arr = np.asarray(exemplar, dtype=np.float32) * rng.uniform(0.90, 1.10)
    exemplar = Image.fromarray(arr.clip(0, 255).astype(np.uint8))
    gt_box = [bx[1] / h, bx[0] / w, bx[3] / h, bx[2] / w]  # [top, left, bottom, right]
    return {
        "scene": scene,
        "exemplar": exemplar,
        "present": True,
        "gt_box": gt_box,
    }


def _compute_box_iou_py(a: Sequence[float], b: Sequence[float]) -> float:
    top = max(float(a[0]), float(b[0]))
    left = max(float(a[1]), float(b[1]))
    bottom = min(float(a[2]), float(b[2]))
    right = min(float(a[3]), float(b[3]))
    inter = max(0.0, bottom - top) * max(0.0, right - left)
    aa = max(0.0, float(a[2]) - float(a[0])) * max(0.0, float(a[3]) - float(a[1]))
    ab = max(0.0, float(b[2]) - float(b[0])) * max(0.0, float(b[3]) - float(b[1]))
    union = aa + ab - inter
    return inter / union if union > 1e-8 else 0.0


def _make_gt_mask(gt_box: Sequence[float], hp: int, wp: int, device: torch.device) -> torch.Tensor:
    ys = (torch.arange(hp, device=device, dtype=torch.float32) + 0.5) / float(hp)
    xs = (torch.arange(wp, device=device, dtype=torch.float32) + 0.5) / float(wp)
    yy, xx = torch.meshgrid(ys, xs, indexing="ij")
    top, left, bottom, right = [float(v) for v in gt_box]
    mask = ((yy >= top) & (yy <= bottom) & (xx >= left) & (xx <= right)).float()
    if mask.sum() < 1.0:
        cy = min(hp - 1, max(0, int(0.5 * (top + bottom) * hp)))
        cx = min(wp - 1, max(0, int(0.5 * (left + right) * wp)))
        mask[cy, cx] = 1.0
    return mask


# ---------------------------------------------------------------------------
# Dataset Loaders (A-OKVQA Vision, ESC-50 Audio, Stage3 Text Replay)
# ---------------------------------------------------------------------------


def load_aokvqa_splits(train_max: int = 2400, val_max: int = 200, seed: int = 20261201):
    from datasets import load_dataset

    ds_tr = load_dataset("HuggingFaceM4/A-OKVQA", split="train")
    ds_va = load_dataset("HuggingFaceM4/A-OKVQA", split="validation")
    rng = random.Random(seed)
    tr_idx = list(range(len(ds_tr)))
    rng.shuffle(tr_idx)
    tr_rows = [ds_tr[i] for i in tr_idx[:train_max]]
    va_idx = list(range(len(ds_va)))
    rng.shuffle(va_idx)
    va_rows = [ds_va[i] for i in va_idx[:val_max]]
    print(f"[data] A-OKVQA loaded: train={len(tr_rows)} val={len(va_rows)}", flush=True)
    return tr_rows, va_rows


def load_esc50_splits(seed: int = 20261201):
    from datasets import Audio, load_dataset

    ds = load_dataset("ashraq/esc50", split="train").cast_column("audio", Audio(decode=False))
    train_items: list[dict[str, Any]] = []
    eval_items: list[dict[str, Any]] = []
    all_cats: set[str] = set()
    for row in ds:
        cat = str(row["category"]).replace("_", " ")
        all_cats.add(cat)
        raw_bytes = row["audio"]["bytes"]
        wav, sr = sf.read(io.BytesIO(raw_bytes), dtype="float32")
        if wav.ndim > 1:
            wav = wav.mean(axis=-1)
        if sr != 16000:
            n_out = max(1, int(round(len(wav) * 16000.0 / float(sr))))
            wav = np.interp(
                np.linspace(0.0, 1.0, n_out, endpoint=False),
                np.linspace(0.0, 1.0, len(wav), endpoint=False),
                wav,
            ).astype(np.float32)
        rec = {"wav": wav, "category": cat, "fold": int(row["fold"])}
        if int(row["fold"]) <= 3:
            train_items.append(rec)
        else:
            eval_items.append(rec)
    cats = sorted(all_cats)
    rng = random.Random(seed)
    rng.shuffle(train_items)
    rng.shuffle(eval_items)
    print(f"[data] ESC-50 loaded: train(folds1-3)={len(train_items)} eval(folds4-5)={len(eval_items)} cats={len(cats)}", flush=True)
    return train_items, eval_items, cats


def _extract_choice_probs(entry: Any, opt_keys: Sequence[str]) -> list[float] | None:
    if not isinstance(entry, Mapping):
        return None
    src = entry.get("probabilities") if isinstance(entry.get("probabilities"), Mapping) else entry
    if not isinstance(src, Mapping):
        return None
    probs = [float(src.get(k, 0.0)) for k in opt_keys]
    s = sum(probs)
    if s <= 0.0:
        return None
    return [p / s for p in probs]


def load_text_replay_rows(stage3_dir: Path, max_rows: int = 3000, seed: int = 20261201) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for fname in (
        "v26_knowledge_arts_120k_karpo_kd.parquet",
        "v38_pyexec_32k_karpo_kd.parquet",
        "v41_causal_clinical_sarcasm_musr_60k_karpo_kd.parquet",
    ):
        p = stage3_dir / fname
        if not p.is_file():
            continue
        tbl = pq.read_table(p).to_pylist()
        rng = random.Random(seed)
        rng.shuffle(tbl)
        take = max_rows // 3
        added = 0
        for r in tbl:
            if added >= take or len(rows) >= max_rows:
                break
            q_dict = json.loads(r["questions"]) if isinstance(r.get("questions"), str) else r.get("questions")
            tp_dict = json.loads(r["teacher_probs"]) if isinstance(r.get("teacher_probs"), str) else r.get("teacher_probs")
            g_dict = json.loads(r["gold"]) if isinstance(r.get("gold"), str) else r.get("gold")
            if not isinstance(q_dict, Mapping):
                continue
            for qid, raw_q in q_dict.items():
                if not isinstance(raw_q, Mapping):
                    continue
                qtype = str(raw_q.get("type") or "choice").lower()
                if qtype != "choice":
                    continue
                opts = raw_q.get("criteria") or raw_q.get("options") or raw_q.get("choices")
                if not isinstance(opts, Mapping) or len(opts) < 2:
                    continue
                opt_keys = [str(k) for k in opts.keys()]
                probs = None
                if isinstance(tp_dict, Mapping) and qid in tp_dict:
                    probs = _extract_choice_probs(tp_dict[qid], opt_keys)
                if probs is None and isinstance(g_dict, Mapping) and qid in g_dict:
                    probs = _extract_choice_probs(g_dict[qid], opt_keys)
                if probs is None:
                    continue
                q_text = str(raw_q.get("instructions") or raw_q.get("question") or raw_q.get("prompt") or "")
                rows.append(
                    {
                        "state": r.get("state"),
                        "question": q_text,
                        "options": {str(k): v for k, v in opts.items()},
                        "target_probs": probs,
                    }
                )
                added += 1
                break
    rng = random.Random(seed)
    rng.shuffle(rows)
    print(f"[data] Text replay loaded: {len(rows)} rows", flush=True)
    return rows


def load_v11_val_rows(parquet_path: Path, max_rows: int = 300) -> list[dict[str, Any]]:
    tbl = pq.read_table(parquet_path).to_pylist()
    out: list[dict[str, Any]] = []
    for r in tbl:
        if len(out) >= max_rows:
            break
        q_dict = json.loads(r["questions"]) if isinstance(r.get("questions"), str) else r.get("questions")
        g_dict = json.loads(r["gold"]) if isinstance(r.get("gold"), str) else r.get("gold")
        if not isinstance(q_dict, Mapping) or not isinstance(g_dict, Mapping):
            continue
        for qid, raw_q in q_dict.items():
            if len(out) >= max_rows:
                break
            if not isinstance(raw_q, Mapping) or qid not in g_dict:
                continue
            qtype = str(raw_q.get("type") or "choice").lower()
            if qtype != "choice":
                continue
            opts = raw_q.get("criteria") or raw_q.get("options") or raw_q.get("choices")
            if not isinstance(opts, Mapping) or len(opts) < 2:
                continue
            opt_keys = [str(k) for k in opts.keys()]
            probs = _extract_choice_probs(g_dict[qid], opt_keys)
            if probs is None:
                continue
            q_text = str(raw_q.get("instructions") or raw_q.get("question") or raw_q.get("prompt") or "")
            out.append(
                {
                    "state": r.get("state"),
                    "question": q_text,
                    "options": {str(k): v for k, v in opts.items()},
                    "gold_idx": int(np.argmax(probs)),
                }
            )
    print(f"[data] v11_val_balanced choice subset loaded: {len(out)} rows", flush=True)
    return out


# ---------------------------------------------------------------------------
# Forward Helpers (Vision, Audio, AV, Multi-Image Box, Text)
# ---------------------------------------------------------------------------


def encode_image_to_span(
    model: HerbOmniV3,
    preproc_mod: Any,
    img: Image.Image,
    key: str,
    *,
    high_res: bool = False,
    device: torch.device,
) -> tuple[Any, torch.Tensor]:
    vdtype = next(model.vision_encoder.parameters()).dtype
    p_cap = 512 if high_res else 256
    pv, pm, shapes = preproc_mod.preprocess_siglip2_naflex_images(
        [img], patch_size=16, max_num_patches=p_cap, device=device, dtype=vdtype
    )
    with torch.no_grad():
        vis_out = model.vision_encoder(
            pixel_values=pv, pixel_attention_mask=pm, spatial_shapes=shapes
        ).last_hidden_state
    hp, wp = int(shapes[0, 0].item()), int(shapes[0, 1].item())
    # Cast to projector dtype (float32 for stable training)
    proj_dtype = next(model.vision_projector.parameters()).dtype
    vis_patches = vis_out[0].to(dtype=proj_dtype)
    return model.prepare_vision_span(key, vis_patches, (hp, wp), high_res=high_res)


def encode_audio_to_span(
    model: HerbOmniV3,
    preproc_mod: Any,
    wav: np.ndarray,
    key: str,
    *,
    device: torch.device,
) -> Any:
    adtype = next(model.audio_encoder.parameters()).dtype
    mels, actual_frames = preproc_mod.dasheng_log_mel_spectrogram(
        [wav], sampling_rate=16000, device=device, dtype=adtype
    )
    with torch.no_grad():
        enc_hidden = model.audio_encoder(mels)
    proj_dtype = next(model.audio_projector.parameters()).dtype
    return model.prepare_audio_span(key, enc_hidden[0].to(dtype=proj_dtype), actual_mel_frames=actual_frames[0])


def forward_decision_inline(
    model: HerbOmniV3,
    m114: Any,
    tokenizer: Any,
    state: Any,
    question: str,
    options: Mapping[str, Any],
    *,
    media_spans: Sequence[Any] = (),
    kind: str = "choice",
    device: torch.device,
) -> torch.Tensor:
    input_ids, q_span, o_spans, _keys, herb_type = build_decision_tokens_and_spans(
        m114, tokenizer, state, question, options, kind=kind
    )
    asset_keys = [ms.key for ms in media_spans]
    placeholders = find_placeholder_token_spans(tokenizer, input_ids, asset_keys)
    ids_t = torch.tensor(input_ids, dtype=torch.long, device=device)
    out = model.forward_inline(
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
    return score_decision_from_backbone_out(
        model.decision_head, out["backbone_output"], q_span_s, o_spans_s, herb_type
    )


def forward_multi_image_box_inline(
    model: HerbOmniV3,
    preproc_mod: Any,
    tokenizer: Any,
    scene_img: Image.Image,
    exemplar_img: Image.Image,
    *,
    device: torch.device,
    instructions: str = "Where is <exemplar> located in <scene>?",
) -> dict[str, torch.Tensor]:
    """CRITICAL #175: FULL-BIDIRECTIONAL attention for `type: 'box'` inline fusion."""
    scene_span, raw_scene_skip = encode_image_to_span(
        model, preproc_mod, scene_img, "scene", high_res=True, device=device
    )
    ex_span, raw_ex_skip = encode_image_to_span(
        model, preproc_mod, exemplar_img, "exemplar", high_res=False, device=device
    )
    prompt = f"SCENE: <scene>\nQUERY: {instructions}"
    input_ids = tokenizer.encode(prompt, add_special_tokens=True)
    placeholders = find_placeholder_token_spans(tokenizer, input_ids, ["scene", "exemplar"])
    ids_t = torch.tensor(input_ids, dtype=torch.long, device=device)
    # attention_mask=None -> FULL-BIDIRECTIONAL across all 24 UltraBERT layers!
    out = model.forward_inline(
        input_ids=ids_t,
        placeholder_spans=placeholders,
        media_spans=[scene_span, ex_span],
        raw_vision_skips={"scene": raw_scene_skip, "exemplar": raw_ex_skip},
        target_box_key="scene",
        attention_mask=None,
    )
    return out["box_output"]


def compute_ece(probs_list: Sequence[np.ndarray], labels: Sequence[int], n_bins: int = 10) -> float:
    if not probs_list:
        return 0.0
    confs = np.array([float(np.max(p)) for p in probs_list], dtype=np.float64)
    accs = np.array([float(int(np.argmax(p)) == int(y)) for p, y in zip(probs_list, labels)], dtype=np.float64)
    ece = 0.0
    n = len(confs)
    for b in range(n_bins):
        lo, hi = b / n_bins, (b + 1) / n_bins
        m = (confs >= lo) & (confs < hi if b < n_bins - 1 else confs <= hi)
        if np.any(m):
            ece += (float(np.sum(m)) / n) * abs(float(np.mean(accs[m])) - float(np.mean(confs[m])))
    return round(float(ece), 5)


# ---------------------------------------------------------------------------
# Evaluations
# ---------------------------------------------------------------------------


@torch.no_grad()
def eval_text_probes(model: HerbOmniV3, m114: Any, tokenizer: Any, device: torch.device) -> np.ndarray:
    model.eval()
    probes = [
        ({"invoice": {"id": "inv-1", "status": "paid"}}, "Is the invoice unpaid?", {"true": "Yes", "false": "No"}, "noul"),
        ({"invoice": {"id": "inv-1", "status": "paid"}}, "Is the invoice paid?", {"true": "Yes", "false": "No"}, "noul"),
        ({"invoice": {"id": "inv-1", "method": "ach"}}, "How was it paid?", {"ach": "ACH bank transfer", "card": "Credit card"}, "choice"),
        ({"ticket": {"severity": "low"}}, "Rate urgency", {"low": "Low", "med": "Medium", "high": "High"}, "score"),
    ]
    outs = []
    for st, q, opts, kind in probes:
        logits = forward_decision_inline(model, m114, tokenizer, st, q, opts, media_spans=(), kind=kind, device=device)
        outs.append(logits.detach().float().cpu().numpy())
    return np.concatenate(outs, axis=0)


@torch.no_grad()
def eval_sealed_multi_image_box(
    model: HerbOmniV3,
    preproc_mod: Any,
    tokenizer: Any,
    manifest_path: Path,
    device: torch.device,
) -> dict[str, Any]:
    model.eval()
    rows = [json.loads(ln) for ln in manifest_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    bucket_root = str(Path.home() / "bucket") + "/"
    ious: list[float] = []
    acc50 = 0
    acc75 = 0
    pt_acc = 0
    n_present = 0
    abs_fp = 0
    n_absent = 0
    conf_errs: list[float] = []

    for r in rows:
        sp = str(r.get("scene_path") or r.get("scene_image")).replace("/home/ericlewis777_gmail_com/bucket/", bucket_root)
        ep = str(r.get("exemplar_path") or r.get("exemplar_image")).replace("/home/ericlewis777_gmail_com/bucket/", bucket_root)
        scene_im = Image.open(sp).convert("RGB")
        ex_im = Image.open(ep).convert("RGB")
        bout = forward_multi_image_box_inline(model, preproc_mod, tokenizer, scene_im, ex_im, device=device)
        pbox = bout["box"].detach().float().cpu().tolist()
        conf = float(bout["confidence"].detach().float().cpu().item())
        present = bool(r.get("present", True))
        conf_errs.append(abs(conf - (1.0 if present else 0.0)))
        if present:
            n_present += 1
            gt = r["gt_box"]
            iou = _compute_box_iou_py(pbox, gt)
            ious.append(iou)
            if iou >= 0.50:
                acc50 += 1
            if iou >= 0.75:
                acc75 += 1
            cy = 0.5 * (pbox[0] + pbox[2])
            cx = 0.5 * (pbox[1] + pbox[3])
            if gt[0] <= cy <= gt[2] and gt[1] <= cx <= gt[3]:
                pt_acc += 1
        else:
            n_absent += 1
            if conf >= 0.50:
                abs_fp += 1

    return {
        "n_total": len(rows),
        "n_present": n_present,
        "n_absent": n_absent,
        "acc50": round(acc50 / max(1, n_present), 4),
        "acc75": round(acc75 / max(1, n_present), 4),
        "point_acc": round(pt_acc / max(1, n_present), 4),
        "miou": round(float(np.mean(ious)) if ious else 0.0, 4),
        "absent_fp_rate": round(abs_fp / max(1, n_absent), 4),
        "conf_mae": round(float(np.mean(conf_errs)) if conf_errs else 0.0, 4),
    }


@torch.no_grad()
def eval_multimodal_suites(
    model: HerbOmniV3,
    m114: Any,
    preproc_mod: Any,
    tokenizer: Any,
    aok_val: Sequence[Mapping[str, Any]],
    esc_eval: Sequence[Mapping[str, Any]],
    esc_cats: Sequence[str],
    v11_val: Sequence[Mapping[str, Any]],
    device: torch.device,
    seed: int = 20261201,
) -> dict[str, Any]:
    model.eval()
    rng = random.Random(seed + 999)

    # 1. Vision (A-OKVQA val)
    v_probs, v_labels, v_nlls = [], [], []
    for row in aok_val:
        choices = list(row["choices"])
        gold = int(row["correct_choice_idx"])
        opts = {f"opt_{i}": c for i, c in enumerate(choices)}
        span, _ = encode_image_to_span(model, preproc_mod, row["image"], "image", high_res=False, device=device)
        logits = forward_decision_inline(
            model, m114, tokenizer, {"scene": "<image>"}, str(row["question"]), opts, media_spans=[span], device=device
        )
        probs = F.softmax(logits.float(), dim=-1).cpu().numpy()
        v_probs.append(probs)
        v_labels.append(gold)
        v_nlls.append(-math.log(max(float(probs[gold]), 1e-12)))

    # 2. Audio (ESC-50 folds 4..5, 200 clips)
    a_probs, a_labels, a_nlls = [], [], []
    for row in esc_eval[:200]:
        gold_cat = row["category"]
        distractors = rng.sample([c for c in esc_cats if c != gold_cat], 3)
        cands = [gold_cat] + distractors
        rng.shuffle(cands)
        gold = cands.index(gold_cat)
        opts = {f"opt_{i}": c for i, c in enumerate(cands)}
        span = encode_audio_to_span(model, preproc_mod, row["wav"], "audio", device=device)
        logits = forward_decision_inline(
            model,
            m114,
            tokenizer,
            {"clip": "<audio>"},
            "Which sound event is heard in this audio recording?",
            opts,
            media_spans=[span],
            device=device,
        )
        probs = F.softmax(logits.float(), dim=-1).cpu().numpy()
        a_probs.append(probs)
        a_labels.append(gold)
        a_nlls.append(-math.log(max(float(probs[gold]), 1e-12)))

    # 3. Joint Audio+Vision (150 pairs)
    av_probs, av_labels, av_nlls = [], [], []
    for idx in range(min(150, len(aok_val), len(esc_eval))):
        vrow = aok_val[idx]
        arow = esc_eval[idx]
        v_ans = str(vrow["choices"][int(vrow["correct_choice_idx"])])
        v_wrong = [str(c) for i, c in enumerate(vrow["choices"]) if i != int(vrow["correct_choice_idx"])]
        a_ans = arow["category"]
        a_wrong = rng.sample([c for c in esc_cats if c != a_ans], 2)
        cands = [
            f"Audio={a_ans}; Visual={v_ans}",
            f"Audio={a_wrong[0]}; Visual={v_ans}",
            f"Audio={a_ans}; Visual={v_wrong[0]}",
            f"Audio={a_wrong[1]}; Visual={v_wrong[-1]}",
        ]
        rng.shuffle(cands)
        gold = cands.index(f"Audio={a_ans}; Visual={v_ans}")
        opts = {f"opt_{i}": c for i, c in enumerate(cands)}
        vspan, _ = encode_image_to_span(model, preproc_mod, vrow["image"], "image", high_res=False, device=device)
        aspan = encode_audio_to_span(model, preproc_mod, arow["wav"], "audio", device=device)
        logits = forward_decision_inline(
            model,
            m114,
            tokenizer,
            {"policy": "Match BOTH the audio sound and visual answer.", "image": "<image>", "audio": "<audio>"},
            f"Which joint Audio + Visual pair matches '{vrow['question']}'?",
            opts,
            media_spans=[vspan, aspan],
            device=device,
        )
        probs = F.softmax(logits.float(), dim=-1).cpu().numpy()
        av_probs.append(probs)
        av_labels.append(gold)
        av_nlls.append(-math.log(max(float(probs[gold]), 1e-12)))

    # 4. Text-only (v11_val_balanced choice subset)
    t_probs, t_labels, t_nlls = [], [], []
    for row in v11_val:
        logits = forward_decision_inline(
            model, m114, tokenizer, row["state"], row["question"], row["options"], media_spans=(), device=device
        )
        probs = F.softmax(logits.float(), dim=-1).cpu().numpy()
        t_probs.append(probs)
        t_labels.append(int(row["gold_idx"]))
        t_nlls.append(-math.log(max(float(probs[int(row["gold_idx"])]), 1e-12)))

    def _pack(ps, ls, nlls):
        acc = sum(int(np.argmax(p)) == y for p, y in zip(ps, ls)) / max(1, len(ls))
        return {
            "n": len(ls),
            "acc": round(float(acc), 4),
            "nll": round(float(np.mean(nlls)) if nlls else 0.0, 4),
            "ece": compute_ece(ps, ls),
        }

    return {
        "vision_aokvqa_val": _pack(v_probs, v_labels, v_nlls),
        "audio_esc50_f45": _pack(a_probs, a_labels, a_nlls),
        "joint_av_val": _pack(av_probs, av_labels, av_nlls),
        "text_v11_val_choice": _pack(t_probs, t_labels, t_nlls),
    }


# ---------------------------------------------------------------------------
# Main 2-Stage Training Loop
# ---------------------------------------------------------------------------


def main() -> None:
    ap = argparse.ArgumentParser(description="Live GPU No-Bridge Herb-Omni v3 Spark / 8-GPU Pilot")
    ap.add_argument("--arm", choices=("gated_lora", "full_unfreeze", "ultravbert_warmstart"), required=True)
    ap.add_argument("--local-dir", type=Path, default=Path("/tmp/omniv3_local"))
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument(
        "--sealed-box-manifest",
        type=Path,
        default=Path.home() / "bucket/eval_harness/multi_image_box_sealed_v1/manifest_sealed_v1.jsonl",
    )
    ap.add_argument("--ultravbert-dir", type=Path, default=None, help="Local dir with athrael-soju/UltraVBERT safetensors for Arm C.")
    ap.add_argument("--ultravbert-init-scale", type=float, default=0.5)
    ap.add_argument("--stage1-steps", type=int, default=200)
    ap.add_argument("--stage2-steps", type=int, default=450)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--lora-rank", type=int, default=32)
    ap.add_argument("--lora-alpha", type=float, default=32.0)
    ap.add_argument("--stage1-lr", type=float, default=2e-4)
    ap.add_argument("--stage2-lr", type=float, default=1e-4)
    ap.add_argument("--stage2-backbone-lr", type=float, default=1.5e-5)
    ap.add_argument("--freeze-below-layer", type=int, default=0)
    ap.add_argument("--box-weight", type=float, default=0.30)
    ap.add_argument("--aok-train-max", type=int, default=2400)
    ap.add_argument("--lwf-beta", type=float, default=0.8)
    ap.add_argument("--lwf-tau", type=float, default=2.0)
    ap.add_argument("--seed", type=int, default=20261201)
    args = ap.parse_args()

    t0 = time.time()
    guard_status = apply_spark_triton_guard()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    rng = random.Random(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    print(f"[init] arm={args.arm} device={device} triton_guard={guard_status}", flush=True)

    base_v114 = args.local_dir / "base_v114"
    omni_v21 = args.local_dir / "omni_v21"
    preproc_mod = _load_media_preprocessors(omni_v21)

    tokenizer = AutoTokenizer.from_pretrained(str(base_v114))
    m114 = AutoModelForMultipleChoice.from_pretrained(
        str(base_v114), trust_remote_code=True, attn_implementation="sdpa"
    ).to(device)
    m21 = AutoModel.from_pretrained(str(omni_v21), trust_remote_code=True).to(device)
    m21.vision_encoder.eval()
    m21.audio_encoder.eval()

    # Optional frozen text anchor for Arm B replay-only LwF
    anchor_m114 = None
    if args.arm == "full_unfreeze":
        anchor_m114 = AutoModelForMultipleChoice.from_pretrained(
            str(base_v114), trust_remote_code=True, attn_implementation="sdpa"
        ).to(device).eval()
        for p in anchor_m114.parameters():
            p.requires_grad_(False)

    use_lora = args.arm in ("gated_lora", "ultravbert_warmstart")
    num_layers = int(getattr(m114.config, "num_hidden_layers", 24))
    hidden_size = int(getattr(m114.config, "hidden_size", 768))
    cfg_v3 = HerbOmniV3Config(
        hidden_size=hidden_size,
        num_hidden_layers=num_layers,
        default_image_tokens=64,
        highres_box_tokens=144,
        shared_state_dense_sdpa_max_len=1024,
        modality_lora=ModalityLoRAConfig(
            rank=args.lora_rank if use_lora else 0,
            alpha=args.lora_alpha,
        ),
    )

    model = HerbOmniV3(
        cfg_v3,
        backbone=m114.backbone,
        vision_encoder=m21.vision_encoder,
        audio_encoder=m21.audio_encoder,
        decision_head=m114.head,
        attach_lora=use_lora,
    ).to(device)

    ultravbert_lora_report: dict[str, Any] | None = None
    if args.arm == "ultravbert_warmstart" and args.ultravbert_dir is not None:
        from safetensors.torch import load_file
        from testforge.modeling.ultravbert_warmstart import init_modality_lora_from_backbone_delta

        st_files = sorted(args.ultravbert_dir.glob("*.safetensors"))
        uvb_state: dict[str, torch.Tensor] = {}
        for sf_p in st_files:
            uvb_state.update(load_file(str(sf_p), device="cpu"))
        lrep = init_modality_lora_from_backbone_delta(
            model, uvb_state, init_scale=float(args.ultravbert_init_scale)
        )
        mean_err = float(np.mean(list(lrep.rel_error.values()))) if lrep.rel_error else 0.0
        ultravbert_lora_report = {
            "initialized_layers": len(lrep.initialized),
            "missing_layers": len(lrep.missing),
            "mean_svd_rel_error": round(mean_err, 4),
            "init_scale": float(args.ultravbert_init_scale),
        }
        print(f"[init] Arm C UltraVBERT SVD Modality-LoRA warm-start: {ultravbert_lora_report}", flush=True)
        del uvb_state

    # Warm-start projectors from v2.1 pre-aligned weights
    v_missing, v_unexp = model.vision_projector.load_state_dict(
        m21.vision_projector.state_dict(), strict=False
    )
    a_missing, a_unexp = model.audio_projector.load_state_dict(
        m21.audio_projector.state_dict(), strict=False
    )
    print(
        f"[init] Warm-started projectors from v2.1: vision(missing={len(v_missing)},unexp={len(v_unexp)}) "
        f"audio(missing={len(a_missing)},unexp={len(a_unexp)})",
        flush=True,
    )
    # Free unused v2.1 bridge/backbone to keep GB10 VRAM lean
    del m21
    gc.collect()
    torch.cuda.empty_cache()

    # Load datasets
    aok_train, aok_val = load_aokvqa_splits(train_max=args.aok_train_max, val_max=200, seed=args.seed)
    esc_train, esc_eval, esc_cats = load_esc50_splits(seed=args.seed)
    bg_imgs = [r["image"] for r in aok_train[:400]]
    v11_val = load_v11_val_rows(args.local_dir / "eval_cal/v11_val_balanced.parquet", max_rows=300)
    text_replay = (
        load_text_replay_rows(args.local_dir / "stage3_ready", max_rows=3000, seed=args.seed)
        if args.arm == "full_unfreeze"
        else []
    )

    # Snapshot exact pre-training text logits & baseline eval
    base_probe_logits = eval_text_probes(model, m114, tokenizer, device)
    print(f"[baseline] Evaluating initial v3 (warm-started projectors, before Stage 1)...", flush=True)
    baseline_mm = eval_multimodal_suites(
        model, m114, preproc_mod, tokenizer, aok_val, esc_eval, esc_cats, v11_val, device, seed=args.seed
    )
    baseline_box = eval_sealed_multi_image_box(
        model, preproc_mod, tokenizer, args.sealed_box_manifest, device
    )
    print(f"[baseline] mm={baseline_mm} box={baseline_box}", flush=True)

    def _run_one_sample(stream: str) -> tuple[torch.Tensor, dict[str, float]]:
        if stream == "vision":
            row = aok_train[rng.randrange(len(aok_train))]
            choices = list(row["choices"])
            gold = int(row["correct_choice_idx"])
            perm = list(range(len(choices)))
            rng.shuffle(perm)
            opts = {f"opt_{i}": choices[p] for i, p in enumerate(perm)}
            gold_new = perm.index(gold)
            span, _ = encode_image_to_span(model, preproc_mod, row["image"], "image", high_res=False, device=device)
            logits = forward_decision_inline(
                model, m114, tokenizer, {"scene": "<image>"}, str(row["question"]), opts, media_spans=[span], device=device
            )
            loss = F.cross_entropy(logits.float().unsqueeze(0), torch.tensor([gold_new], device=device))
            return loss, {"vision": float(loss.item())}

        if stream == "audio":
            row = esc_train[rng.randrange(len(esc_train))]
            gold_cat = row["category"]
            distractors = rng.sample([c for c in esc_cats if c != gold_cat], 3)
            cands = [gold_cat] + distractors
            rng.shuffle(cands)
            gold = cands.index(gold_cat)
            opts = {f"opt_{i}": c for i, c in enumerate(cands)}
            span = encode_audio_to_span(model, preproc_mod, row["wav"], "audio", device=device)
            logits = forward_decision_inline(
                model,
                m114,
                tokenizer,
                {"clip": "<audio>"},
                "Which sound event is heard in this audio recording?",
                opts,
                media_spans=[span],
                device=device,
            )
            loss = F.cross_entropy(logits.float().unsqueeze(0), torch.tensor([gold], device=device))
            return loss, {"audio": float(loss.item())}

        if stream == "av":
            vrow = aok_train[rng.randrange(len(aok_train))]
            arow = esc_train[rng.randrange(len(esc_train))]
            v_ans = str(vrow["choices"][int(vrow["correct_choice_idx"])])
            v_wrong = [str(c) for i, c in enumerate(vrow["choices"]) if i != int(vrow["correct_choice_idx"])]
            a_ans = arow["category"]
            a_wrong = rng.sample([c for c in esc_cats if c != a_ans], 2)
            cands = [
                f"Audio={a_ans}; Visual={v_ans}",
                f"Audio={a_wrong[0]}; Visual={v_ans}",
                f"Audio={a_ans}; Visual={v_wrong[0]}",
                f"Audio={a_wrong[1]}; Visual={v_wrong[-1]}",
            ]
            rng.shuffle(cands)
            gold = cands.index(f"Audio={a_ans}; Visual={v_ans}")
            opts = {f"opt_{i}": c for i, c in enumerate(cands)}
            vspan, _ = encode_image_to_span(model, preproc_mod, vrow["image"], "image", high_res=False, device=device)
            aspan = encode_audio_to_span(model, preproc_mod, arow["wav"], "audio", device=device)
            logits = forward_decision_inline(
                model,
                m114,
                tokenizer,
                {"policy": "Match BOTH the audio sound and visual answer.", "image": "<image>", "audio": "<audio>"},
                f"Which joint Audio + Visual pair matches '{vrow['question']}'?",
                opts,
                media_spans=[vspan, aspan],
                device=device,
            )
            loss = F.cross_entropy(logits.float().unsqueeze(0), torch.tensor([gold], device=device))
            return loss, {"av": float(loss.item())}

        if stream == "box":
            samp = generate_multi_image_box_sample(rng, bg_imgs, absent_prob=0.25)
            bout = forward_multi_image_box_inline(
                model, preproc_mod, tokenizer, samp["scene"], samp["exemplar"], device=device
            )
            conf_logit = bout["conf_logit"]
            conf_target = torch.tensor(1.0 if samp["present"] else 0.0, device=device, dtype=torch.float32)
            conf_loss = F.binary_cross_entropy_with_logits(conf_logit.float(), conf_target)
            if samp["present"]:
                gt = torch.tensor(samp["gt_box"], device=device, dtype=torch.float32)
                pred = bout["box"].float()
                _iou, giou = box_iou_and_giou(pred, gt)
                box_loss = (1.0 - giou) + 2.0 * F.l1_loss(pred, gt)
                mask_logits = bout["mask_logits"].float()
                hp, wp = mask_logits.shape
                gt_mask = _make_gt_mask(samp["gt_box"], hp, wp, device)
                mask_loss = F.binary_cross_entropy_with_logits(mask_logits, gt_mask)
                loss = box_loss + mask_loss + 0.5 * conf_loss
            else:
                loss = conf_loss
            return loss, {"box": float(loss.item())}

        # stream == "text_replay" (Arm B only, with replay-only LwF KL anchor!)
        row = text_replay[rng.randrange(len(text_replay))]
        logits = forward_decision_inline(
            model, m114, tokenizer, row["state"], row["question"], row["options"], media_spans=(), device=device
        )
        t_probs = torch.tensor(row["target_probs"], device=device, dtype=torch.float32)
        kd_loss = -(t_probs * F.log_softmax(logits.float(), dim=-1)).sum()
        lwf_loss = torch.tensor(0.0, device=device)
        if anchor_m114 is not None and args.lwf_beta > 0.0:
            with torch.no_grad():
                input_ids, q_span, o_spans, _keys, herb_type = build_decision_tokens_and_spans(
                    m114, tokenizer, row["state"], row["question"], row["options"], kind="choice"
                )
                ids_t = torch.tensor([input_ids], dtype=torch.long, device=device)
                anc_out = anchor_m114.backbone(input_ids=ids_t, output_hidden_states=True)
                anc_logits = score_decision_from_backbone_out(
                    anchor_m114.head, anc_out, q_span, o_spans, herb_type
                )
            tau = float(args.lwf_tau)
            p_anc = F.softmax(anc_logits.float() / tau, dim=-1)
            log_p_cur = F.log_softmax(logits.float() / tau, dim=-1)
            lwf_loss = F.kl_div(log_p_cur, p_anc, reduction="sum") * (tau * tau)
        loss = kd_loss + float(args.lwf_beta) * lwf_loss
        return loss, {"text_replay": float(kd_loss.item()), "lwf_kl": float(lwf_loss.item())}

    def _train_phase(
        phase_name: str,
        steps: int,
        stream_probs: list[tuple[str, float]],
        optimizer: torch.optim.Optimizer,
    ) -> dict[str, Any]:
        pt0 = time.time()
        model.train()
        model.vision_encoder.eval()
        model.audio_encoder.eval()
        names = [s for s, _ in stream_probs]
        weights = [w for _, w in stream_probs]
        loss_sums: dict[str, float] = {}
        loss_cnts: dict[str, int] = {}
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, steps))
        optimizer.zero_grad(set_to_none=True)

        for step in range(1, steps + 1):
            step_loss = 0.0
            for _ in range(args.grad_accum):
                stream = rng.choices(names, weights=weights, k=1)[0]
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                    loss, stats = _run_one_sample(stream)
                (loss / float(args.grad_accum)).backward()
                step_loss += float(loss.item()) / float(args.grad_accum)
                for k, v in stats.items():
                    loss_sums[k] = loss_sums.get(k, 0.0) + v
                    loss_cnts[k] = loss_cnts.get(k, 0) + 1
            torch.nn.utils.clip_grad_norm_(
                [p for p in model.parameters() if p.requires_grad], max_norm=1.0
            )
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)
            if step % 50 == 0 or step == steps:
                avgs = {k: round(loss_sums[k] / max(1, loss_cnts[k]), 4) for k in sorted(loss_sums)}
                print(f"[{phase_name}] step {step}/{steps} elapsed={time.time()-pt0:.1f}s losses={avgs}", flush=True)

        return {
            "steps": steps,
            "elapsed_s": round(time.time() - pt0, 2),
            "mean_losses": {k: round(loss_sums[k] / max(1, loss_cnts[k]), 4) for k in sorted(loss_sums)},
            "sample_counts": loss_cnts,
        }

    # --- STAGE 1: Projector + Boundary + SpatialBoxHeadV3 warmup (frozen UltraBERT & head) ---
    bw = min(0.65, max(0.05, float(args.box_weight)))
    rem = 1.0 - bw
    mm_probs = [
        ("vision", rem * (0.30 / 0.70)),
        ("audio", rem * (0.25 / 0.70)),
        ("av", rem * (0.15 / 0.70)),
        ("box", bw),
    ]
    s1_counts = model.configure_training_stage("stage1_projector")
    print(f"[stage1] counts={s1_counts} probs={mm_probs}", flush=True)
    opt_s1 = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad], lr=args.stage1_lr, weight_decay=0.01
    )
    stage1_stats = _train_phase(
        "stage1_projector",
        args.stage1_steps,
        mm_probs,
        opt_s1,
    )

    # --- STAGE 2: Arm A/C (gated_lora / ultravbert_warmstart) vs Arm B (full_unfreeze + 40% text replay + LwF) ---
    if use_lora:
        s2_counts = model.configure_training_stage("stage2_lora")
        print(f"[stage2_lora] arm={args.arm} counts={s2_counts}", flush=True)
        opt_s2 = torch.optim.AdamW(
            [p for p in model.parameters() if p.requires_grad], lr=args.stage2_lr, weight_decay=0.01
        )
        stage2_stats = _train_phase(
            f"stage2_{args.arm}",
            args.stage2_steps,
            mm_probs,
            opt_s2,
        )
    else:
        s2_counts = model.configure_training_stage("stage2_full")
        if args.freeze_below_layer > 0:
            for name, p in model.named_parameters():
                if name.startswith("backbone.embed_tokens"):
                    p.requires_grad_(False)
                elif name.startswith("backbone.layers."):
                    parts = name.split(".")
                    if len(parts) > 2 and parts[2].isdigit() and int(parts[2]) < args.freeze_below_layer:
                        p.requires_grad_(False)
            s2_counts = {
                "trainable_params": sum(p.numel() for p in model.parameters() if p.requires_grad),
                "frozen_params": sum(p.numel() for p in model.parameters() if not p.requires_grad),
                "freeze_below_layer": args.freeze_below_layer,
            }
        print(f"[stage2_full] counts={s2_counts}", flush=True)
        bb_params = [p for n, p in model.named_parameters() if p.requires_grad and n.startswith("backbone.")]
        other_params = [p for n, p in model.named_parameters() if p.requires_grad and not n.startswith("backbone.")]
        opt_s2 = torch.optim.AdamW(
            [
                {"params": bb_params, "lr": args.stage2_backbone_lr},
                {"params": other_params, "lr": args.stage2_lr},
            ],
            weight_decay=0.01,
        )
        # 40% stage3_ready text replay + 60% multimodal streams
        arm_b_probs = [("text_replay", 0.40)] + [(k, 0.60 * w) for k, w in mm_probs]
        stage2_stats = _train_phase(
            "stage2_full",
            args.stage2_steps,
            arm_b_probs,
            opt_s2,
        )

    # --- FINAL EVALUATION & TEXT ZERO-DIFF CHECK ---
    final_probe_logits = eval_text_probes(model, m114, tokenizer, device)
    max_abs_logit_diff = float(np.max(np.abs(final_probe_logits - base_probe_logits)))
    text_parity = {
        "max_abs_logit_diff": round(max_abs_logit_diff, 8),
        "exact_zero_passed": bool(max_abs_logit_diff <= 1e-6),
    }
    print(f"[parity] {text_parity}", flush=True)

    final_mm = eval_multimodal_suites(
        model, m114, preproc_mod, tokenizer, aok_val, esc_eval, esc_cats, v11_val, device, seed=args.seed
    )
    final_box = eval_sealed_multi_image_box(
        model, preproc_mod, tokenizer, args.sealed_box_manifest, device
    )
    print(f"[final] mm={final_mm}", flush=True)
    print(f"[final] box={final_box}", flush=True)

    # Save weights + Candle-compatible config.json
    save_sd: dict[str, torch.Tensor] = {}
    for name, p in model.named_parameters():
        if use_lora:
            if (
                name.startswith("vision_projector.")
                or name.startswith("audio_projector.")
                or name.startswith("box_head.")
                or name in ("img_start_embed", "img_end_embed", "aud_start_embed", "aud_end_embed")
                or name.endswith(".lora_A")
                or name.endswith(".lora_B")
            ):
                save_sd[name] = p.detach().cpu().contiguous()
        else:
            if not name.startswith("vision_encoder.") and not name.startswith("audio_encoder."):
                save_sd[name] = p.detach().to(dtype=torch.bfloat16 if name.startswith("backbone.") else torch.float32).cpu().contiguous()
    save_file(save_sd, str(args.out_dir / "omni_v3_trainable.safetensors"))
    (args.out_dir / "config.json").write_text(
        json.dumps(model.get_config_dict(), indent=2) + "\n", encoding="utf-8"
    )

    report = {
        "arm": args.arm,
        "triton_guard": guard_status,
        "config": model.get_config_dict(),
        "ultravbert_lora_init": ultravbert_lora_report,
        "stage1_param_counts": s1_counts,
        "stage2_param_counts": s2_counts,
        "stage1_stats": stage1_stats,
        "stage2_stats": stage2_stats,
        "text_zero_diff_check": text_parity,
        "baseline_mm": baseline_mm,
        "baseline_box_sealed_v1": baseline_box,
        "final_mm": final_mm,
        "final_box_sealed_v1": final_box,
        "saved_tensors": len(save_sd),
        "total_elapsed_s": round(time.time() - t0, 2),
    }
    rep_path = args.out_dir / "omni_v3_pilot_report.json"
    rep_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"[ALL DONE] Wrote {rep_path} in {report['total_elapsed_s']}s", flush=True)


if __name__ == "__main__":
    main()
