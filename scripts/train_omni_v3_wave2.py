#!/usr/bin/env python3
"""No-Bridge Herb-Omni v3 Wave 2 Real-World General Vision Trainer (Founder #327).

Trains `HerbOmniV3` (strictly ContextVar-gated `ModalityLoRALinear` -> exact `0.000000`
text-only logit parity) on high-volume real-world vision mixtures from
`~/bucket/data_packs/omniv3_vision_wave2/`:
  1. `vqa_mcq`          — General real-image VQA & MCQ (VQAv2 / GQA / PixMo / Cauldron)
  2. `binary_noul`      — Balanced binary vision `noul` (yes/no visual grounding)
  3. `claim_verify`     — Contrastive `"Does this image support the claim?"` `noul` pairs
  4. `defect_attribute` — High-res (`144–256` tokens) physical attribute / defect / device inspection
  5. Optional Audio (`ESC-50`), Joint AV, and Multi-image `box` (`#175` full-bidir + `375c894` 4-ch cross-ref)

Founder #327 Non-Negotiables:
  - ZERO brittle literal placeholder strings (`<asset_key>`, `` `photo` ``, `<image>`) in
    training questions — every prompt uses natural, varied multimodal phrasing while the
    internal media splice anchor lives strictly in `state`.
  - Balanced real-world vision `choice` + `noul` (50/50 true/false) + high-res inspection.
  - Can warm-start directly from Cluster A's best `omni_v3_trainable.safetensors` delta.
"""

from __future__ import annotations

import argparse
import gc
import inspect
import io
import json
import math
import os
import random
import re
import sys
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

os.environ.setdefault("TORCH_DISABLE_NATIVE_JIT", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

_REPO_ROOT = Path(__file__).resolve().parent.parent
for _p in (str(_REPO_ROOT / "src"), str(_REPO_ROOT / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)


# ---------------------------------------------------------------------------
# Natural Multimodal Phrasing & Placeholder Leak Sanitizer (Founder #327)
# ---------------------------------------------------------------------------

_LITERAL_PLACEHOLDER_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"`(?:photo|image|img|img_\d+|picture|frame|scene|screenshot|asset_[a-z0-9_]+)`", re.I), "the image"),
    (re.compile(r"<(?:image|photo|img|img_\d+|scene|exemplar|asset_key|visual|picture)>", re.I), "the image"),
    (re.compile(r"\bthe\s+the\s+image\b", re.I), "the image"),
    (re.compile(r"\bthis\s+the\s+image\b", re.I), "this image"),
    (re.compile(r"\bin\s+a\s+the\s+image\b", re.I), "in the image"),
)

_NATURAL_VQA_PREFIXES: tuple[str, ...] = (
    "",
    "Based on the image, ",
    "Looking closely at the photo, ",
    "Inspect the image carefully and answer: ",
    "From what is visible in the picture, ",
    "Examine the image: ",
)

_NATURAL_NOUL_TEMPLATES: tuple[str, ...] = (
    "{q}",
    "Based on the image, is the following statement true? {q}",
    "Looking at the photo, verify whether this is true: {q}",
    "Does the image support this claim? {q}",
)

_NATURAL_STATE_KEYS: tuple[str, ...] = (
    "image",
    "photo",
    "picture",
    "scene",
    "visual",
)


def sanitize_natural_question(question: str) -> str:
    """Strips/normalizes brittle literal placeholder tokens from training questions (#327)."""
    out = str(question or "").strip()
    for pat, repl in _LITERAL_PLACEHOLDER_PATTERNS:
        out = pat.sub(repl, out)
    out = re.sub(r"\s{2,}", " ", out).strip()
    return out


def has_literal_placeholder_leak(question: str) -> bool:
    """Returns True if any brittle literal image placeholder (`photo`, <image>, <asset_key>) remains."""
    q = str(question or "")
    for pat, _ in _LITERAL_PLACEHOLDER_PATTERNS[:2]:
        if pat.search(q):
            return True
    return False


def format_natural_vision_prompt(
    question: str,
    *,
    kind: str,
    rng: random.Random,
    varied_phrasing: bool = True,
) -> tuple[dict[str, str], str]:
    """Builds `(state, natural_question)` with zero placeholder leaks in `natural_question`.

    The internal splice marker `<image>` lives strictly inside `state` so `HerbOmniV3`
    splices visual tokens inline, while `question` stays 100% natural English.
    """
    clean_q = sanitize_natural_question(question)
    state_key = rng.choice(_NATURAL_STATE_KEYS) if varied_phrasing else "image"
    state = {state_key: "<image>"}

    if not varied_phrasing or not clean_q:
        return state, clean_q

    lower = clean_q.lower()
    already_framed = any(
        lower.startswith(p)
        for p in ("based on", "looking ", "inspect ", "examine ", "does the image", "does this image", "in the image", "in this ")
    )
    if kind == "noul" and not already_framed and rng.random() < 0.45:
        tmpl = rng.choice(_NATURAL_NOUL_TEMPLATES)
        clean_q = tmpl.format(q=clean_q)
    elif kind == "choice" and not already_framed and rng.random() < 0.35:
        pref = rng.choice(_NATURAL_VQA_PREFIXES)
        if pref and clean_q[0].isupper() and not clean_q.startswith("I "):
            clean_q = pref + clean_q[0].lower() + clean_q[1:]
        else:
            clean_q = pref + clean_q
    return state, sanitize_natural_question(clean_q)


# ---------------------------------------------------------------------------
# Wave 2 Real-World Vision Pack Loader (`~/bucket/data_packs/omniv3_vision_wave2/`)
# ---------------------------------------------------------------------------

CANONICAL_BUCKETS: tuple[str, ...] = (
    "vqa_mcq",
    "binary_noul",
    "claim_verify",
    "defect_attribute",
)


def _infer_task_bucket(rec: Mapping[str, Any], kind: str) -> str:
    raw = str(
        rec.get("task_bucket")
        or rec.get("bucket")
        or rec.get("pillar")
        or rec.get("category")
        or rec.get("source_family")
        or rec.get("source")
        or rec.get("benchmark")
        or ""
    ).lower()
    if any(k in raw for k in ("defect", "damage", "crack", "inspect", "severity", "attribute", "highres", "device")):
        return "defect_attribute"
    if any(k in raw for k in ("claim", "contrastive", "verify", "entail", "halluc", "support")):
        return "claim_verify"
    if kind == "noul" or any(k in raw for k in ("noul", "yesno", "binary", "bool")):
        return "binary_noul"
    return "vqa_mcq"


def normalize_wave2_record(rec: Mapping[str, Any], *, pack_dir: Path | None = None) -> dict[str, Any] | None:
    """Normalizes a heterogeneous Wave 2/3 JSONL/Parquet OR `QWEN4_KD_PARQUET_SCHEMA` vision record."""
    if (
        rec.get("questions") is not None
        and rec.get("gold") is not None
        and not (rec.get("question") or rec.get("instructions") or rec.get("prompt"))
    ):
        from testforge.training.qwen4_kd_recipe import qwen4_kd_row_to_vision_record

        return qwen4_kd_row_to_vision_record(rec, pack_dir=pack_dir)

    # Extract question
    question = str(rec.get("question") or rec.get("instructions") or rec.get("prompt") or "").strip()
    if not question:
        return None
    question = sanitize_natural_question(question)

    # Extract image reference(s) (path, list of paths/bytes, or embedded bytes)
    img_path = rec.get("image_path") or rec.get("image_file") or rec.get("img_path")
    img_bytes = None
    raw_bytes = rec.get("image_bytes")
    if isinstance(raw_bytes, (bytes, bytearray)):
        img_bytes = bytes(raw_bytes)
    raw_img = rec.get("image")
    if img_bytes is None and isinstance(raw_img, (bytes, bytearray)):
        img_bytes = bytes(raw_img)
    elif isinstance(raw_img, Mapping):
        if img_bytes is None and isinstance(raw_img.get("bytes"), (bytes, bytearray)):
            img_bytes = bytes(raw_img["bytes"])
        elif raw_img.get("path") and not img_path:
            img_path = str(raw_img["path"])
    elif isinstance(raw_img, str) and not img_path:
        img_path = raw_img

    resolved_path: str | None = None
    if img_path:
        p = Path(str(img_path))
        if not p.is_absolute() and pack_dir is not None:
            p = pack_dir / p
        resolved_path = str(p)

    resolved_paths: list[str] | None = None
    if isinstance(rec.get("image_paths"), Sequence) and not isinstance(rec.get("image_paths"), (str, bytes)):
        rp_list: list[str] = []
        for raw_p in rec["image_paths"]:
            if not raw_p:
                continue
            p = Path(str(raw_p))
            if not p.is_absolute() and pack_dir is not None:
                p = pack_dir / p
            rp_list.append(str(p))
        if rp_list:
            resolved_paths = rp_list
            if resolved_path is None:
                resolved_path = rp_list[0]

    img_bytes_list: list[bytes] | None = None
    if isinstance(rec.get("image_bytes_list"), Sequence) and not isinstance(rec.get("image_bytes_list"), (str, bytes)):
        b_list = [bytes(b) for b in rec["image_bytes_list"] if isinstance(b, (bytes, bytearray)) and len(b) > 0]
        if b_list:
            img_bytes_list = b_list
            if img_bytes is None:
                img_bytes = b_list[0]

    if resolved_path is None and img_bytes is None and not resolved_paths and not img_bytes_list:
        return None

    # Determine kind & options/gold (supports omni_train_v2.parquet `question_type` + `options_json`)
    raw_kind = str(rec.get("question_type") or rec.get("kind") or rec.get("type") or "").strip().lower()
    if raw_kind in ("verify", "bool", "yesno", "binary"):
        raw_kind = "noul"

    opts_raw = rec.get("options") or rec.get("criteria") or rec.get("choices")
    if opts_raw is None and isinstance(rec.get("options_json"), str) and rec["options_json"].strip():
        try:
            opts_raw = json.loads(rec["options_json"])
        except json.JSONDecodeError:
            opts_raw = None
    if raw_kind == "noul" or (opts_raw is None and any(k in rec for k in ("label", "answer", "is_true", "gold", "gold_key"))):
        # Binary vision noul
        gold_val = rec.get("is_true")
        if gold_val is None:
            gold_val = rec.get("gold_key", rec.get("label", rec.get("answer", rec.get("gold"))))
        if isinstance(gold_val, bool):
            y = 1 if gold_val else 0
        elif isinstance(gold_val, (int, float)) and gold_val in (0, 1):
            y = int(gold_val)
        elif isinstance(gold_val, str):
            gv = gold_val.strip().lower()
            if gv in ("true", "yes", "1", "supported", "present", "pass"):
                y = 1
            elif gv in ("false", "no", "0", "unsupported", "contradicted", "absent", "fail"):
                y = 0
            else:
                return None
        else:
            return None
        kind = "noul"
        options = {"false": "No / False", "true": "Yes / True"}
        gold_idx = y
    else:
        kind = "choice"
        if isinstance(opts_raw, Mapping):
            options = {str(k): str(v) for k, v in opts_raw.items()}
            keys = list(options.keys())
        elif isinstance(opts_raw, (list, tuple)) and len(opts_raw) >= 2:
            keys = [f"opt_{i}" for i in range(len(opts_raw))]
            options = {k: str(v) for k, v in zip(keys, opts_raw)}
        else:
            return None
        if len(keys) < 2:
            return None

        ans = rec.get("gold_idx")
        if ans is not None and isinstance(ans, int) and 0 <= ans < len(keys):
            gold_idx = ans
        else:
            gk = rec.get("gold_key") or rec.get("answer") or rec.get("label") or rec.get("gold")
            if isinstance(gk, int) and 0 <= gk < len(keys):
                gold_idx = gk
            elif isinstance(gk, str):
                if gk in keys:
                    gold_idx = keys.index(gk)
                else:
                    # Try matching option text
                    matches = [i for i, k in enumerate(keys) if options[k].strip().lower() == gk.strip().lower()]
                    if not matches:
                        return None
                    gold_idx = matches[0]
            else:
                return None

    bucket = _infer_task_bucket(rec, kind)
    high_res = bool(rec.get("high_res", bucket == "defect_attribute"))
    out_rec: dict[str, Any] = {
        "id": str(rec.get("id") or rec.get("uid") or ""),
        "kind": kind,
        "bucket": bucket,
        "question": question,
        "options": options,
        "gold_idx": int(gold_idx),
        "high_res": high_res,
        "image_path": resolved_path,
        "image_bytes": img_bytes,
        "image_paths": resolved_paths,
        "image_bytes_list": img_bytes_list,
        "source": str(rec.get("source") or rec.get("dataset") or bucket),
        "infonce_caption": rec.get("infonce_caption"),
    }
    if rec.get("teacher_probs") is not None:
        out_rec["teacher_probs"] = rec.get("teacher_probs")
    if rec.get("teacher_logits") is not None:
        out_rec["teacher_logits"] = rec.get("teacher_logits")
    if rec.get("teacher_agrees_with_gold") is not None:
        out_rec["teacher_agrees_with_gold"] = bool(rec.get("teacher_agrees_with_gold"))
    return out_rec


def load_wave2_vision_pack(
    pack_dir: Path | str | Sequence[Path | str],
    *,
    max_per_bucket: int = 25000,
    seed: int = 20261201,
) -> dict[str, list[dict[str, Any]]]:
    """Loads & buckets normalized Wave 2 / Wave 3 real-world vision samples from one or more pack dirs."""
    buckets: dict[str, list[dict[str, Any]]] = {b: [] for b in CANONICAL_BUCKETS}
    if isinstance(pack_dir, (str, Path)):
        raw_parts = [p.strip() for p in str(pack_dir).split(",") if p.strip()]
        pack_dirs = [Path(p) for p in raw_parts]
    else:
        pack_dirs = [Path(p) for p in pack_dir]

    files: list[tuple[Path, Path]] = []
    for pd in pack_dirs:
        if not pd.exists():
            continue
        for p in sorted(pd.rglob("*")):
            if (
                p.is_file()
                and p.suffix.lower() in (".jsonl", ".parquet")
                and not any(tok in p.name.lower() for tok in ("eval", "sealed", "manifest", "stats", "audit", "report", "pool"))
            ):
                files.append((pd, p))

    for pd, fp in files:
        raw_iter: list[Mapping[str, Any]] = []
        if fp.suffix.lower() == ".jsonl":
            with fp.open("r", encoding="utf-8") as fh:
                for line in fh:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        raw_iter.append(json.loads(line))
                    except json.JSONDecodeError:
                        continue
        elif fp.suffix.lower() == ".parquet":
            import pyarrow.parquet as pq

            raw_iter = pq.read_table(fp).to_pylist()

        for rec in raw_iter:
            norm = normalize_wave2_record(rec, pack_dir=pd)
            if norm is not None:
                buckets[norm["bucket"]].append(norm)

    rng = random.Random(seed)
    for b in CANONICAL_BUCKETS:
        rng.shuffle(buckets[b])
        if max_per_bucket > 0 and len(buckets[b]) > max_per_bucket:
            buckets[b] = buckets[b][:max_per_bucket]
    return buckets


def open_sample_image(sample: Mapping[str, Any]) -> Image.Image:
    """Opens a normalized sample's image (bytes or path) as RGB PIL Image."""
    raw_bytes = sample.get("image_bytes")
    if isinstance(raw_bytes, (bytes, bytearray)):
        return Image.open(io.BytesIO(raw_bytes)).convert("RGB")
    img_path = sample.get("image_path")
    if img_path:
        return Image.open(str(img_path)).convert("RGB")
    raise FileNotFoundError(f"Sample has neither image_bytes nor image_path: {sample.get('id')}")


def build_wave2_stream_probs(
    available_buckets: Mapping[str, Sequence[Any]],
    *,
    include_audio: bool = True,
    include_av: bool = True,
    include_box: bool = True,
    noul_boost: float = 1.0,
    box_weight: float = 0.15,
) -> list[tuple[str, float]]:
    """Computes normalized stream sampling weights honoring Founder #327 balance."""
    base_weights: dict[str, float] = {
        "vqa_mcq": 0.30,
        "binary_noul": 0.22 * float(noul_boost),
        "claim_verify": 0.18 * float(noul_boost),
        "defect_attribute": 0.15,
    }
    active: list[tuple[str, float]] = [
        (b, w) for b, w in base_weights.items() if len(available_buckets.get(b, ())) > 0 and w > 0
    ]
    if not active:
        active = [("aokvqa_fallback", 0.55)]
    if include_audio:
        active.append(("audio", 0.12))
    if include_av:
        active.append(("av", 0.08))
    if include_box and box_weight > 0:
        active.append(("box", float(box_weight)))
    total = sum(w for _, w in active)
    return [(name, w / total) for name, w in active]


# ---------------------------------------------------------------------------
# Anti-Collapse Vision Projector Init & Live Health Gate (#352 / #353)
# ---------------------------------------------------------------------------


def configure_vision_projector_anti_collapse(
    vision_projector: torch.nn.Module,
    *,
    init_scale: float = 0.06,
    max_scale: float = 0.30,
    reinit_weights: bool = True,
) -> dict[str, Any]:
    """Fixes #352 411x vision_projector collapse: fresh weights + raised out_scale/clamp.

    Avoids copying collapsed v2.1 vision_projector weights, raises `out_scale` from
    `0.02 -> 0.06`, and widens the runtime clamp from `[-0.15, 0.15]` to
    `[-max_scale, max_scale]` (`0.30` default) without modifying `herb_omni_v3.py`.
    """
    with torch.no_grad():
        if reinit_weights:
            if hasattr(vision_projector, "norm") and hasattr(vision_projector.norm, "reset_parameters"):
                vision_projector.norm.reset_parameters()
            if hasattr(vision_projector, "fc1") and isinstance(vision_projector.fc1, torch.nn.Linear):
                torch.nn.init.kaiming_uniform_(vision_projector.fc1.weight, a=math.sqrt(5))
                if vision_projector.fc1.bias is not None:
                    torch.nn.init.zeros_(vision_projector.fc1.bias)
            if hasattr(vision_projector, "fc2") and isinstance(vision_projector.fc2, torch.nn.Linear):
                torch.nn.init.xavier_uniform_(vision_projector.fc2.weight, gain=0.5)
                if vision_projector.fc2.bias is not None:
                    torch.nn.init.zeros_(vision_projector.fc2.bias)
        if hasattr(vision_projector, "out_scale") and isinstance(vision_projector.out_scale, torch.nn.Parameter):
            vision_projector.out_scale.fill_(float(init_scale))

    # Widen effective out_scale clamp to [-max_scale, max_scale] ONLY when the underlying module clamp is narrower.
    setattr(vision_projector, "max_out_scale", float(max_scale))
    native_max = getattr(vision_projector, "OUT_SCALE_MAX", None)
    if native_max is None:
        native_max_f = 0.15
        if hasattr(vision_projector, "forward_with_grids"):
            try:
                if "clamp(-0.30" in inspect.getsource(vision_projector.forward_with_grids):
                    native_max_f = 0.30
            except (OSError, TypeError):
                pass
    else:
        native_max_f = float(native_max)

    if (
        float(max_scale) > native_max_f + 1e-6
        and hasattr(vision_projector, "forward_with_grids")
        and not getattr(vision_projector, "_wave2_clamp_wrapped", False)
    ):
        orig_fn = vision_projector.forward_with_grids

        def _widened_forward_with_grids(*args: Any, **kwargs: Any) -> Any:
            grids = orig_fn(*args, **kwargs)
            if hasattr(vision_projector, "out_scale"):
                raw_s = vision_projector.out_scale
                base_clamped = raw_s.clamp(-native_max_f, native_max_f)
                wide_clamped = raw_s.clamp(-float(max_scale), float(max_scale))
                # Only rescale when raw_s exceeds the underlying native clamp
                if float(raw_s.detach().abs().item()) > native_max_f:
                    ratio = wide_clamped / base_clamped.sign().mul(base_clamped.abs().clamp_min(1e-6))
                    for g in grids:
                        g.tokens = g.tokens * ratio.to(dtype=g.tokens.dtype)
            return grids

        vision_projector.forward_with_grids = _widened_forward_with_grids  # type: ignore[method-assign]
        setattr(vision_projector, "_wave2_clamp_wrapped", True)

    return {
        "reinit_weights": bool(reinit_weights),
        "init_scale": float(init_scale),
        "max_scale": float(max_scale),
        "actual_out_scale": float(vision_projector.out_scale.detach().item())
        if hasattr(vision_projector, "out_scale")
        else None,
    }


@torch.no_grad()
def measure_vision_projector_health(
    model: Any,
    preproc_mod: Any,
    device: torch.device,
    *,
    min_proj_diff: float = 0.03,
) -> dict[str, Any]:
    """Measures SigLIP2 raw vs projected red-vs-blue inter-sample diff (#352 health gate)."""
    from run_omni_v3_spark_gpu import encode_image_to_span

    was_training = model.training
    model.eval()
    try:
        red_img = Image.new("RGB", (256, 256), (220, 30, 30))
        blue_img = Image.new("RGB", (256, 256), (30, 30, 220))
        r_span, r_raw = encode_image_to_span(model, preproc_mod, red_img, "red", high_res=False, device=device)
        b_span, b_raw = encode_image_to_span(model, preproc_mod, blue_img, "blue", high_res=False, device=device)
        raw_diff = float((r_raw.float() - b_raw.float()).abs().mean().item())
        proj_diff = float((r_span.embeds.float() - b_span.embeds.float()).abs().mean().item())
        proj_std = float(r_span.embeds.float().std().item())
        proj_norm = float(r_span.embeds.float().norm(dim=-1).mean().item())
        out_scale = float(model.vision_projector.out_scale.detach().item()) if hasattr(model.vision_projector, "out_scale") else 0.0
    finally:
        if was_training:
            model.train()
            if getattr(model, "vision_encoder", None) is not None:
                model.vision_encoder.eval()
            if getattr(model, "audio_encoder", None) is not None:
                model.audio_encoder.eval()

    return {
        "raw_red_vs_blue_diff": round(raw_diff, 5),
        "proj_red_vs_blue_diff": round(proj_diff, 5),
        "proj_token_std": round(proj_std, 5),
        "proj_token_norm": round(proj_norm, 5),
        "vision_out_scale": round(out_scale, 5),
        "min_threshold": float(min_proj_diff),
        "passed": bool(proj_diff >= float(min_proj_diff)),
    }


def compute_projector_vicreg_variance_loss(
    span_embeds: torch.Tensor,
    *,
    prev_image_mean: torch.Tensor | None = None,
    has_boundary_tokens: bool = True,
    target_std: float = 0.03,
    eps: float = 1e-4,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Wave 2.5 anti-silencing VICReg spatial + inter-image variance hinge (#394/#396).

    Prevents `vision_projector` from collapsing all patches and images into a single
    constant DC vector (which leaves per-token LayerNorm std high while crushing
    `proj_red_vs_blue_diff` to ~0.001). Returns `(loss, detached_cur_image_mean)`.
    """
    content = span_embeds[1:-1].float() if (has_boundary_tokens and span_embeds.shape[0] > 2) else span_embeds.float()
    if content.shape[0] >= 2:
        spatial_std = torch.sqrt(content.var(dim=0, unbiased=False) + float(eps))
        spatial_loss = F.relu(float(target_std) - spatial_std).pow(2).mean()
    else:
        spatial_loss = content.new_zeros(())

    cur_mean = content.mean(dim=0)
    if prev_image_mean is not None and prev_image_mean.shape == cur_mean.shape:
        diff = cur_mean - prev_image_mean.detach().to(device=cur_mean.device, dtype=cur_mean.dtype)
        inter_diff = torch.sqrt(diff.pow(2).mean() + float(eps))
        inter_loss = F.relu(float(target_std) - inter_diff).pow(2)
    else:
        inter_loss = cur_mean.new_zeros(())

    return spatial_loss + inter_loss, cur_mean.detach()


# ---------------------------------------------------------------------------
# Main Wave 2 GPU Training Loop
# ---------------------------------------------------------------------------


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="No-Bridge Herb-Omni v3 Wave 2 Real-World General Vision Trainer")
    ap.add_argument("--arm", choices=("gated_lora", "ultravbert_warmstart"), default="gated_lora")
    ap.add_argument("--local-dir", type=Path, required=True, help="Local /dev/shm dir with base_v114/ and omni_v21/")
    ap.add_argument(
        "--vision-pack-dir",
        type=Path,
        required=True,
        help="Path to ~/bucket/data_packs/omniv3_vision_wave2/ (or /dev/shm copy)",
    )
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--init-omni-v3-ckpt", type=Path, default=None, help="Optional Cluster A omni_v3_trainable.safetensors")
    ap.add_argument("--ultravbert-dir", type=Path, default=None)
    ap.add_argument("--ultravbert-init-scale", type=float, default=0.5)
    ap.add_argument("--sealed-box-manifest", type=Path, default=None)
    ap.add_argument("--lora-rank", type=int, default=64)
    ap.add_argument("--lora-alpha", type=float, default=64.0)
    ap.add_argument("--default-image-tokens", type=int, default=64)
    ap.add_argument("--highres-image-tokens", type=int, default=144)
    ap.add_argument("--stage1-steps", type=int, default=300)
    ap.add_argument("--stage2-steps", type=int, default=1400)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--stage1-lr", type=float, default=5.0e-4, help="Stage 1 vision/audio projector LR (#353: 5e-4)")
    ap.add_argument("--stage2-lr", type=float, default=8.0e-5, help="Stage 2 Modality-LoRA LR")
    ap.add_argument("--box-head-lr", type=float, default=8.0e-4, help="Dedicated SpatialBoxHeadV3 LR (#351: 5e-4..1e-3)")
    ap.add_argument("--vision-proj-init-scale", type=float, default=0.06, help="Initial vision_projector.out_scale (#352/#353)")
    ap.add_argument("--vision-proj-max-scale", type=float, default=0.30, help="Max vision_projector.out_scale clamp (#352/#353)")
    ap.add_argument("--min-proj-red-blue-diff", type=float, default=0.03, help="Stage-1 red-vs-blue projector health gate (#352)")
    ap.add_argument("--strict-health-gate", action="store_true", help="Abort Stage 2 if Stage 1 fails proj_red_vs_blue_diff gate.")
    ap.add_argument("--keep-v21-vision-projector", action="store_true", help="Keep collapsed v2.1 vision_projector weights (default: fresh anti-collapse init).")
    ap.add_argument("--vicreg-var-weight", type=float, default=0.0, help="Wave 2.5 VICReg spatial+inter-image variance hinge weight (#396; e.g. 25.0).")
    ap.add_argument("--vicreg-target-std", type=float, default=0.03, help="Wave 2.5 VICReg minimum spatial std & inter-image diff floor (#396).")
    ap.add_argument("--noul-boost", type=float, default=1.0)
    ap.add_argument("--box-weight", type=float, default=0.15)
    ap.add_argument("--max-per-bucket", type=int, default=25000)
    ap.add_argument("--seed", type=int, default=20261202)
    args = ap.parse_args(argv)

    from safetensors.torch import load_file, save_file
    from transformers import AutoModel, AutoModelForMultipleChoice, AutoTokenizer
    from testforge.eval.di_herb_engine import apply_spark_triton_guard
    from testforge.modeling.herb_omni_v3 import (
        HerbOmniV3,
        HerbOmniV3Config,
        ModalityLoRAConfig,
        ModalityLoRALinear,
        box_iou_and_giou,
    )
    try:
        from testforge.modeling.herb_omni_v3 import compute_spatial_box_v3_loss
    except ImportError:
        compute_spatial_box_v3_loss = None  # type: ignore[assignment]
    from run_omni_v3_spark_gpu import (
        _load_media_preprocessors,
        _make_gt_mask,
        encode_audio_to_span,
        encode_image_to_span,
        eval_sealed_multi_image_box,
        eval_text_probes,
        forward_decision_inline,
        forward_multi_image_box_inline,
        generate_multi_image_box_sample,
        load_esc50_splits,
    )

    t0 = time.time()
    guard = apply_spark_triton_guard()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    rng = random.Random(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    print(f"[wave2-init] arm={args.arm} device={device} guard={guard} hi_res_tok={args.highres_image_tokens}", flush=True)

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

    cfg_v3 = HerbOmniV3Config(
        hidden_size=int(getattr(m114.config, "hidden_size", 768)),
        num_hidden_layers=int(getattr(m114.config, "num_hidden_layers", 24)),
        default_image_tokens=int(args.default_image_tokens),
        highres_box_tokens=int(args.highres_image_tokens),
        shared_state_dense_sdpa_max_len=1024,
        modality_lora=ModalityLoRAConfig(rank=int(args.lora_rank), alpha=float(args.lora_alpha)),
    )
    model = HerbOmniV3(
        cfg_v3,
        backbone=m114.backbone,
        vision_encoder=m21.vision_encoder,
        audio_encoder=m21.audio_encoder,
        decision_head=m114.head,
        attach_lora=True,
    ).to(device)

    # Warm-start audio_projector from v2.1 (ESC-50 97%); by default re-init vision_projector
    # cleanly with higher out_scale/clamp to eliminate the #352 411x v2.1 projector collapse!
    if args.keep_v21_vision_projector:
        model.vision_projector.load_state_dict(m21.vision_projector.state_dict(), strict=False)
    model.audio_projector.load_state_dict(m21.audio_projector.state_dict(), strict=False)
    del m21
    gc.collect()
    torch.cuda.empty_cache()

    proj_cfg_info = configure_vision_projector_anti_collapse(
        model.vision_projector,
        init_scale=float(args.vision_proj_init_scale),
        max_scale=float(args.vision_proj_max_scale),
        reinit_weights=not bool(args.keep_v21_vision_projector),
    )
    print(f"[wave2-init] Anti-collapse vision_projector config: {proj_cfg_info}", flush=True)

    # Optional UltraVBERT GPU-SVD warm-start
    if args.arm == "ultravbert_warmstart" and args.ultravbert_dir is not None:
        from testforge.modeling.ultravbert_warmstart import _lookup as _uvb_lookup

        uvb_state: dict[str, torch.Tensor] = {}
        for sf_p in sorted(args.ultravbert_dir.glob("*.safetensors")):
            uvb_state.update(load_file(str(sf_p), device="cpu"))
        scale_f = float(args.ultravbert_init_scale)
        n_init = 0
        with torch.no_grad():
            for mod_name, mod in model.named_modules():
                if not isinstance(mod, ModalityLoRALinear):
                    continue
                w_uvb = _uvb_lookup(uvb_state, mod_name)
                if w_uvb is None:
                    continue
                delta = w_uvb.to(device=device, dtype=torch.float32) - mod.weight.detach().to(device=device, dtype=torch.float32)
                u, s, vh = torch.linalg.svd(delta, full_matrices=False)
                r = min(mod.rank, int(s.numel()))
                root = (s[:r] * scale_f).sqrt() / (mod.scaling ** 0.5)
                a = torch.zeros_like(mod.lora_A, dtype=torch.float32, device=device)
                b = torch.zeros_like(mod.lora_B, dtype=torch.float32, device=device)
                a[:r] = root[:, None] * vh[:r]
                b[:, :r] = u[:, :r] * root[None, :]
                mod.lora_A.copy_(a.to(mod.lora_A.dtype))
                mod.lora_B.copy_(b.to(mod.lora_B.dtype))
                n_init += 1
        print(f"[wave2-init] UltraVBERT GPU-SVD warm-start: {n_init} layers (scale={scale_f})", flush=True)
        del uvb_state
        torch.cuda.empty_cache()

    # Optional Cluster A checkpoint warm-start (preserves Audio 97% + AV 100%, skipping collapsed vision_projector!)
    if args.init_omni_v3_ckpt is not None and args.init_omni_v3_ckpt.is_file():
        ckpt_sd = load_file(str(args.init_omni_v3_ckpt), device="cpu")
        if not args.keep_v21_vision_projector:
            ckpt_sd = {
                k: v
                for k, v in ckpt_sd.items()
                if not k.startswith("vision_projector.") and not k.startswith("box_head.")
            }
        miss, unexp = model.load_state_dict(ckpt_sd, strict=False)
        print(
            f"[wave2-init] Loaded Cluster A warm-start {args.init_omni_v3_ckpt}: "
            f"loaded={len(ckpt_sd)} unexp={len(unexp)} (fresh_vis_proj={not args.keep_v21_vision_projector})",
            flush=True,
        )

    init_proj_health = measure_vision_projector_health(
        model, preproc_mod, device, min_proj_diff=float(args.min_proj_red_blue_diff)
    )
    print(f"[wave2-health] Step-0 vision_projector health: {init_proj_health}", flush=True)
    text_probes_before = eval_text_probes(model, m114, tokenizer, device)

    # Load Wave 2 real-world vision data pack
    buckets = load_wave2_vision_pack(args.vision_pack_dir, max_per_bucket=args.max_per_bucket, seed=args.seed)
    counts = {k: len(v) for k, v in buckets.items()}
    print(f"[wave2-data] Loaded Wave 2 vision pack ({args.vision_pack_dir}): {counts}", flush=True)
    if sum(counts.values()) == 0:
        raise RuntimeError(f"Wave 2 vision pack at {args.vision_pack_dir} is empty! Materialize omniv3_vision_wave2 first.")

    # Load ESC-50 audio replay to preserve Audio + Joint AV
    esc_train, _esc_eval, esc_cats = load_esc50_splits(seed=args.seed)
    stream_probs = build_wave2_stream_probs(
        buckets,
        include_audio=len(esc_train) > 0,
        include_av=len(esc_train) > 0 and len(buckets["vqa_mcq"]) > 0,
        include_box=args.box_weight > 0,
        noul_boost=args.noul_boost,
        box_weight=args.box_weight,
    )
    print(f"[wave2-data] Stream probs: {[(k, round(v, 3)) for k, v in stream_probs]}", flush=True)

    def _pick_stream() -> str:
        r = rng.random()
        acc = 0.0
        for name, prob in stream_probs:
            acc += prob
            if r <= acc:
                return name
        return stream_probs[-1][0]

    prev_vision_mean: dict[str, torch.Tensor | None] = {"mean": None}

    def _step_loss(stream: str) -> tuple[torch.Tensor, dict[str, float]]:
        if stream in CANONICAL_BUCKETS:
            row = buckets[stream][rng.randrange(len(buckets[stream]))]
            img = open_sample_image(row)
            state, nat_q = format_natural_vision_prompt(
                row["question"], kind=row["kind"], rng=rng, varied_phrasing=True
            )
            vspan, _ = encode_image_to_span(
                model, preproc_mod, img, "image", high_res=bool(row["high_res"]), device=device
            )
            logits = forward_decision_inline(
                model,
                m114,
                tokenizer,
                state,
                nat_q,
                row["options"],
                kind=row["kind"],
                media_spans=[vspan],
                device=device,
            )
            ce_loss = F.cross_entropy(logits.float().unsqueeze(0), torch.tensor([row["gold_idx"]], device=device))
            info = {stream: float(ce_loss.item())}
            loss = ce_loss
            if float(args.vicreg_var_weight) > 0.0:
                vreg, cur_mean = compute_projector_vicreg_variance_loss(
                    vspan.embeds,
                    prev_image_mean=prev_vision_mean["mean"],
                    has_boundary_tokens=bool(vspan.has_boundary_tokens),
                    target_std=float(args.vicreg_target_std),
                )
                prev_vision_mean["mean"] = cur_mean
                loss = loss + float(args.vicreg_var_weight) * vreg
                info["vicreg"] = float(vreg.item())
            return loss, info

        if stream == "audio":
            arow = esc_train[rng.randrange(len(esc_train))]
            gold_cat = arow["category"]
            distractors = rng.sample([c for c in esc_cats if c != gold_cat], 3)
            cands = [gold_cat] + distractors
            rng.shuffle(cands)
            gold = cands.index(gold_cat)
            opts = {f"opt_{i}": c.replace("_", " ") for i, c in enumerate(cands)}
            aspan = encode_audio_to_span(model, preproc_mod, arow["wav"], "audio", device=device)
            logits = forward_decision_inline(
                model,
                m114,
                tokenizer,
                {"audio": "<audio>"},
                "What sound is heard in the audio clip?",
                opts,
                media_spans=[aspan],
                device=device,
            )
            loss = F.cross_entropy(logits.float().unsqueeze(0), torch.tensor([gold], device=device))
            return loss, {"audio": float(loss.item())}

        if stream == "av":
            vrow = buckets["vqa_mcq"][rng.randrange(len(buckets["vqa_mcq"]))]
            arow = esc_train[rng.randrange(len(esc_train))]
            v_keys = list(vrow["options"].keys())
            v_ans = vrow["options"][v_keys[vrow["gold_idx"]]]
            a_cat = arow["category"].replace("_", " ")
            wrong_v = vrow["options"][v_keys[(vrow["gold_idx"] + 1) % len(v_keys)]]
            wrong_a = rng.choice([c for c in esc_cats if c != arow["category"]]).replace("_", " ")
            pairs = [
                f"Audio: {a_cat} | Visual: {v_ans}",
                f"Audio: {wrong_a} | Visual: {v_ans}",
                f"Audio: {a_cat} | Visual: {wrong_v}",
                f"Audio: {wrong_a} | Visual: {wrong_v}",
            ]
            perm = list(range(4))
            rng.shuffle(perm)
            gold = perm.index(0)
            opts = {f"opt_{i}": pairs[p] for i, p in enumerate(perm)}
            vspan, _ = encode_image_to_span(model, preproc_mod, open_sample_image(vrow), "image", high_res=False, device=device)
            aspan = encode_audio_to_span(model, preproc_mod, arow["wav"], "audio", device=device)
            logits = forward_decision_inline(
                model,
                m114,
                tokenizer,
                {"image": "<image>", "audio": "<audio>"},
                f"Which Audio + Visual pair matches both the clip and the question: {vrow['question']}",
                opts,
                media_spans=[vspan, aspan],
                device=device,
            )
            ce_loss = F.cross_entropy(logits.float().unsqueeze(0), torch.tensor([gold], device=device))
            info = {"av": float(ce_loss.item())}
            loss = ce_loss
            if float(args.vicreg_var_weight) > 0.0:
                vreg, cur_mean = compute_projector_vicreg_variance_loss(
                    vspan.embeds,
                    prev_image_mean=prev_vision_mean["mean"],
                    has_boundary_tokens=bool(vspan.has_boundary_tokens),
                    target_std=float(args.vicreg_target_std),
                )
                prev_vision_mean["mean"] = cur_mean
                loss = loss + float(args.vicreg_var_weight) * vreg
                info["vicreg"] = float(vreg.item())
            return loss, info

        # stream == "box" (#351: compute_spatial_box_v3_loss fixes center-collapse + absent-FP!)
        samp = generate_multi_image_box_sample(rng, None, absent_prob=0.25)
        bout = forward_multi_image_box_inline(
            model, preproc_mod, tokenizer, samp["scene"], samp["exemplar"], device=device
        )
        if compute_spatial_box_v3_loss is not None:
            ld = compute_spatial_box_v3_loss(
                bout,
                samp["gt_box"] if samp["present"] else None,
                present=bool(samp["present"]),
                mask_pos_weight=8.0,
                edge_sigma=0.75,
                conf_weight=1.5,
            )
            loss = ld["loss"]
        else:
            conf_target = torch.tensor(1.0 if samp["present"] else 0.0, device=device, dtype=torch.float32)
            conf_loss = F.binary_cross_entropy_with_logits(bout["conf_logit"].float(), conf_target)
            if samp["present"]:
                gt = torch.tensor(samp["gt_box"], device=device, dtype=torch.float32)
                pred = bout["box"].float()
                _iou, giou = box_iou_and_giou(pred, gt)
                box_loss = (1.0 - giou) + 2.0 * F.l1_loss(pred, gt)
                mask_logits = bout["mask_logits"].float()
                hp, wp = mask_logits.shape
                mask_loss = F.binary_cross_entropy_with_logits(mask_logits, _make_gt_mask(samp["gt_box"], hp, wp, device))
                loss = box_loss + mask_loss + 1.5 * conf_loss
            else:
                mask_logits = bout["mask_logits"].float()
                loss = F.binary_cross_entropy_with_logits(mask_logits, torch.zeros_like(mask_logits)) + 1.5 * conf_loss
        return loss, {"box": float(loss.item())}

    def _run_stage(stage_name: str, steps: int, lr: float, *, train_lora: bool) -> list[dict[str, Any]]:
        if steps <= 0:
            return []
        for p in model.parameters():
            p.requires_grad_(False)
        proj_params: list[torch.nn.Parameter] = []
        box_params: list[torch.nn.Parameter] = []
        lora_params: list[torch.nn.Parameter] = []
        for mod in (model.vision_projector, model.audio_projector):
            if mod is not None:
                for p in mod.parameters():
                    p.requires_grad_(True)
                    proj_params.append(p)
        if model.box_head is not None:
            for p in model.box_head.parameters():
                p.requires_grad_(True)
                box_params.append(p)
        if train_lora:
            for name, p in model.named_parameters():
                if "lora_A" in name or "lora_B" in name:
                    p.requires_grad_(True)
                    lora_params.append(p)
        param_groups: list[dict[str, Any]] = []
        if proj_params:
            param_groups.append({"params": proj_params, "lr": float(args.stage1_lr if not train_lora else max(lr, 2.5e-4)), "base_lr": float(args.stage1_lr if not train_lora else max(lr, 2.5e-4))})
        if box_params:
            param_groups.append({"params": box_params, "lr": float(args.box_head_lr), "base_lr": float(args.box_head_lr)})
        if lora_params:
            param_groups.append({"params": lora_params, "lr": float(lr), "base_lr": float(lr)})
        trainable = [p for pg in param_groups for p in pg["params"]]
        n_train = sum(p.numel() for p in trainable)
        opt = torch.optim.AdamW(param_groups, weight_decay=0.01)
        warmup = max(10, int(0.08 * steps))
        print(f"[{stage_name}] steps={steps} lr={lr} box_lr={args.box_head_lr} trainable_params={n_train}", flush=True)
        model.train()
        model.vision_encoder.eval()
        model.audio_encoder.eval()
        hist: list[dict[str, Any]] = []
        ema: dict[str, float] = {}
        ts = time.time()
        for step in range(1, steps + 1):
            if step <= warmup:
                scale = step / float(warmup)
            else:
                prog = (step - warmup) / float(max(1, steps - warmup))
                scale = 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog))
            for pg in opt.param_groups:
                pg["lr"] = pg["base_lr"] * scale
            opt.zero_grad(set_to_none=True)
            for _ in range(args.grad_accum):
                st = _pick_stream()
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                    loss, info = _step_loss(st)
                (loss / float(args.grad_accum)).backward()
                for k, v in info.items():
                    ema[k] = 0.9 * ema.get(k, v) + 0.1 * v
            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            opt.step()
            if step % 50 == 0 or step == steps:
                rec = {"step": step, "elapsed_s": round(time.time() - ts, 1), "losses": {k: round(v, 4) for k, v in sorted(ema.items())}}
                hist.append(rec)
                print(f"[{stage_name}] step {step}/{steps} elapsed={rec['elapsed_s']}s losses={rec['losses']}", flush=True)
        return hist

    # Stage 1: Projector + BoxHead alignment (LoRA frozen) — skip cleanly when stage1_steps=0 (Wave 2.5 #396!)
    if int(args.stage1_steps) > 0:
        h1 = _run_stage("wave2_stage1_proj", args.stage1_steps, args.stage1_lr, train_lora=False)
        stage1_proj_health = measure_vision_projector_health(
            model, preproc_mod, device, min_proj_diff=float(args.min_proj_red_blue_diff)
        )
        print(f"[wave2-health] Post-Stage-1 vision_projector health gate: {stage1_proj_health}", flush=True)
        if not stage1_proj_health["passed"]:
            msg = f"Stage-1 vision_projector health gate FAILED (proj_red_vs_blue_diff={stage1_proj_health['proj_red_vs_blue_diff']} < {args.min_proj_red_blue_diff})!"
            if args.strict_health_gate:
                raise RuntimeError(msg)
            print(f"[wave2-health] WARNING: {msg} Continuing because --strict-health-gate is off.", flush=True)
    else:
        h1 = []
        stage1_proj_health = init_proj_health
        print(
            f"[wave2-health] Skipping frozen Stage 1 (stage1_steps=0 — Wave 2.5 joint Step-0 ModalityLoRA + vision_projector; "
            f"vicreg_var_weight={args.vicreg_var_weight}, vicreg_target_std={args.vicreg_target_std})",
            flush=True,
        )

    # Stage 2: Joint Projector + BoxHead + ContextVar-gated Modality-LoRA (base backbone 100% frozen!)
    h2 = _run_stage("wave2_stage2_lora", args.stage2_steps, args.stage2_lr, train_lora=True)
    final_proj_health = measure_vision_projector_health(
        model, preproc_mod, device, min_proj_diff=float(args.min_proj_red_blue_diff)
    )
    print(f"[wave2-health] Final vision_projector health: {final_proj_health}", flush=True)

    # Verify exact 0.000000 text-only parity!
    text_probes_after = eval_text_probes(model, m114, tokenizer, device)
    max_diff = float(np.max(np.abs(text_probes_after - text_probes_before)))
    zero_diff = {"max_abs_logit_diff": max_diff, "exact_zero_passed": bool(max_diff <= 1e-5)}
    print(f"[wave2-verify] text_zero_diff={zero_diff}", flush=True)
    if max_diff > 1e-5:
        raise RuntimeError(f"Text zero-diff invariant violated: {zero_diff}")

    box_eval = None
    if args.sealed_box_manifest is not None and args.sealed_box_manifest.is_file():
        box_eval = eval_sealed_multi_image_box(model, preproc_mod, tokenizer, args.sealed_box_manifest, device)
        print(f"[wave2-eval] sealed_box={box_eval}", flush=True)

    # Export flat safetensors delta compatible with eval_omni_v3_vs_v21.py & Candle omni_v3.rs
    delta_sd = {
        k: v.detach().to(dtype=torch.bfloat16, device="cpu").contiguous()
        for k, v in model.state_dict().items()
        if any(tok in k for tok in ("vision_projector.", "audio_projector.", "box_head.", "lora_A", "lora_B"))
    }
    ckpt_path = args.out_dir / "omni_v3_trainable.safetensors"
    save_file(delta_sd, str(ckpt_path))
    report = {
        "arm": args.arm,
        "wave": "omni_v3_wave2_real_vision",
        "config": {
            "lora_rank": args.lora_rank,
            "lora_alpha": args.lora_alpha,
            "default_image_tokens": args.default_image_tokens,
            "highres_image_tokens": args.highres_image_tokens,
            "stage1_steps": args.stage1_steps,
            "stage2_steps": args.stage2_steps,
            "vicreg_var_weight": args.vicreg_var_weight,
            "vicreg_target_std": args.vicreg_target_std,
            "noul_boost": args.noul_boost,
            "box_weight": args.box_weight,
            "init_omni_v3_ckpt": str(args.init_omni_v3_ckpt) if args.init_omni_v3_ckpt else None,
        },
        "data_counts": counts,
        "stream_probs": stream_probs,
        "vision_projector_init": proj_cfg_info,
        "vision_projector_health": {
            "step0": init_proj_health,
            "post_stage1": stage1_proj_health,
            "final": final_proj_health,
        },
        "text_zero_diff_check": zero_diff,
        "final_box_sealed_v1": box_eval,
        "stage1_history": h1,
        "stage2_history": h2,
        "ckpt_path": str(ckpt_path),
        "total_elapsed_s": round(time.time() - t0, 2),
    }
    (args.out_dir / "omni_v3_wave2_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"[wave2-done] Wrote {ckpt_path} ({len(delta_sd)} tensors) in {report['total_elapsed_s']}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
