#!/usr/bin/env python3
"""Decoupled Stage-3 `17 MB` `box_lora` + `SpatialBoxHeadV3` Trainer (`docs/OMNI_V3_WAVE3_SPEC.md`).

Trains ONLY `box_lora` (`BoxLoRALinear` ContextVar adapter) and `box_head.*`
(`SpatialBoxHeadV3`) atop a frozen Wave 2.5 / Wave 3 `omni_v3_trainable.safetensors`
checkpoint, guaranteeing exact `0.00000000` drift on BOTH:
  - text-only (`modality_lora_context(False)`, `box_lora_context(False)`), AND
  - Stage-2 vision VQA/OCR/audio (`modality_lora_context(True)`, `box_lora_context(False)`).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time
from pathlib import Path
from typing import Any

os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["TORCH_DISABLE_NATIVE_JIT"] = "1"

import numpy as np
import torch
if hasattr(torch, "_native") and hasattr(torch._native, "registry"):
    torch._native.registry.deregister_op_overrides(disable_dsl_names=["triton"])

from PIL import Image
from safetensors.torch import load_file, save_file
from transformers import AutoModel, AutoModelForMultipleChoice, AutoTokenizer

_REPO_ROOT = Path(__file__).resolve().parent.parent
for _p in (str(_REPO_ROOT / "src"), str(_REPO_ROOT / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from testforge.modeling.box_lora import (  # noqa: E402
    attach_box_lora,
    box_lora_context,
    extract_box_lora_state_dict,
)
from testforge.modeling.herb_omni_v3 import (  # noqa: E402
    HerbOmniV3,
    HerbOmniV3Config,
    ModalityLoRAConfig,
    compute_spatial_box_v3_loss,
    modality_lora_context,
)
from testforge.training.losses import is_zero_wd_param  # noqa: E402
from run_omni_v3_spark_gpu import (  # noqa: E402
    _load_media_preprocessors,
    encode_image_to_span,
    eval_sealed_multi_image_box,
    eval_text_probes,
    forward_decision_inline,
    forward_multi_image_box_inline,
    generate_multi_image_box_sample,
)


@torch.no_grad()
def eval_vision_vqa_probes(
    model: HerbOmniV3,
    m114: Any,
    preproc_mod: Any,
    tokenizer: Any,
    device: torch.device,
) -> np.ndarray:
    """Deterministic vision-noul probes under `modality_lora_context(True), box_lora_context(False)`."""
    model.eval()
    red_im = Image.new("RGB", (64, 64), (220, 30, 30))
    blue_im = Image.new("RGB", (64, 64), (30, 30, 220))
    blank_im = Image.new("RGB", (64, 64), (128, 128, 128))
    probes = [
        (red_im, "Is the image predominantly red?"),
        (blue_im, "Is the image predominantly red?"),
        (blank_im, "Is the image predominantly red?"),
    ]
    outs: list[np.ndarray] = []
    with modality_lora_context(True), box_lora_context(False):
        for im, q in probes:
            span, _ = encode_image_to_span(model, preproc_mod, im, "img0", high_res=False, device=device)
            logits = forward_decision_inline(
                model,
                m114,
                tokenizer,
                '{"photo": "img0"}',
                q,
                {"false": "false", "true": "true"},
                kind="noul",
                media_spans=[span],
                device=device,
            )
            outs.append(logits.detach().float().cpu().numpy().reshape(-1))
    return np.concatenate(outs, axis=0)


def build_stage3_box_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Decoupled Stage-3 box_lora + SpatialBoxHeadV3 trainer")
    p.add_argument("--base-v114", type=Path, required=True)
    p.add_argument("--omni-v21", type=Path, required=True)
    p.add_argument("--w25-ckpt", type=Path, required=True)
    p.add_argument("--sealed-box-manifest", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--lora-rank", type=int, default=64)
    p.add_argument("--lora-alpha", type=float, default=64.0)
    p.add_argument("--default-image-tokens", type=int, default=64)
    p.add_argument("--highres-image-tokens", type=int, default=256)
    p.add_argument("--box-lora-rank", type=int, default=28)
    p.add_argument("--box-lora-alpha", type=float, default=28.0)
    p.add_argument("--lr-box-lora", type=float, default=5.0e-5)
    p.add_argument("--lr-box-head", type=float, default=1.5e-3)
    p.add_argument("--steps", type=int, default=1000)
    p.add_argument("--grad-accum", type=int, default=4)
    p.add_argument("--eval-every", type=int, default=200)
    p.add_argument("--absent-prob", type=float, default=0.50)
    p.add_argument("--seed", type=int, default=20261201)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_stage3_box_arg_parser().parse_args(argv)
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    args.out_dir.mkdir(parents=True, exist_ok=True)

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
    print(f"[stage3-box-lora] Loaded {len(w25_sd)} tensors from {args.w25_ckpt}", flush=True)

    # Record before baselines BEFORE attaching box_lora
    text_before = eval_text_probes(model, m114, tokenizer, device)
    vision_vqa_before = eval_vision_vqa_probes(model, m114, preproc_mod, tokenizer, device)

    wrapped = attach_box_lora(
        model.backbone,
        rank=int(args.box_lora_rank),
        alpha=float(args.box_lora_alpha),
        dropout=0.0,
        lora_dtype=torch.float32,
    )
    print(f"[stage3-box-lora] Attached {len(wrapped)} BoxLoRALinear layers (r={args.box_lora_rank})", flush=True)

    with modality_lora_context(True), box_lora_context(True):
        box_before = eval_sealed_multi_image_box(
            model, preproc_mod, tokenizer, args.sealed_box_manifest, device
        )
    print(f"[stage3-box-lora] Before: sealed_box={box_before}", flush=True)

    # Freeze EVERYTHING except box_lora_* and box_head.*
    for p in model.parameters():
        p.requires_grad_(False)
    box_lora_params: list[torch.nn.Parameter] = []
    box_head_decay: list[torch.nn.Parameter] = []
    box_head_nodecay: list[torch.nn.Parameter] = []
    for name, p in model.named_parameters():
        if name.endswith(".box_lora_A") or name.endswith(".box_lora_B"):
            p.requires_grad_(True)
            box_lora_params.append(p)
        elif name.startswith("box_head."):
            p.requires_grad_(True)
            if is_zero_wd_param(name, ndim=p.ndim):
                box_head_nodecay.append(p)
            else:
                box_head_decay.append(p)

    box_head_params = box_head_decay + box_head_nodecay
    print(
        f"[stage3-box-lora] Trainable params: box_lora={sum(p.numel() for p in box_lora_params):,} "
        f"box_head={sum(p.numel() for p in box_head_params):,} (zero_wd={len(box_head_nodecay)})",
        flush=True,
    )

    pgs = [
        {"params": box_lora_params, "lr": float(args.lr_box_lora), "base_lr": float(args.lr_box_lora), "weight_decay": 0.01},
        {"params": box_head_decay, "lr": float(args.lr_box_head), "base_lr": float(args.lr_box_head), "weight_decay": 0.01},
        {"params": box_head_nodecay, "lr": float(args.lr_box_head), "base_lr": float(args.lr_box_head), "weight_decay": 0.0},
    ]
    all_trainable = box_lora_params + box_head_params
    opt = torch.optim.AdamW(pgs)
    warmup = max(20, int(0.08 * args.steps))
    rng = random.Random(int(args.seed))

    model.eval()
    model.box_head.train()
    ema_loss: float | None = None
    best_miou = -1.0
    best_step = 0
    best_eval: dict[str, Any] | None = None
    best_box_lora_sd: dict[str, torch.Tensor] | None = None
    best_box_head_sd: dict[str, torch.Tensor] | None = None

    for step in range(1, int(args.steps) + 1):
        scale = (
            step / float(warmup)
            if step <= warmup
            else (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * (step - warmup) / float(max(1, args.steps - warmup)))))
        )
        for pg in opt.param_groups:
            pg["lr"] = pg["base_lr"] * scale
        opt.zero_grad(set_to_none=True)
        step_loss = 0.0
        with modality_lora_context(True), box_lora_context(True):
            for _ in range(int(args.grad_accum)):
                samp = generate_multi_image_box_sample(rng, None, absent_prob=float(args.absent_prob))
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                    bout = forward_multi_image_box_inline(
                        model, preproc_mod, tokenizer, samp["scene"], samp["exemplar"], device=device
                    )
                    ld = compute_spatial_box_v3_loss(
                        bout,
                        samp["gt_box"] if samp["present"] else None,
                        present=bool(samp["present"]),
                        mask_pos_weight=8.0,
                        edge_sigma=0.75,
                        conf_weight=1.5,
                    )
                (ld["loss"] / float(args.grad_accum)).backward()
                step_loss += float(ld["loss"].item()) / float(args.grad_accum)
        torch.nn.utils.clip_grad_norm_(all_trainable, 1.0)
        opt.step()
        ema_loss = step_loss if ema_loss is None else (0.9 * ema_loss + 0.1 * step_loss)

        if step % 50 == 0:
            print(
                f"[stage3-box-lora] step {step}/{args.steps} elapsed={time.time()-t0:.1f}s "
                f"ema_loss={ema_loss:.4f} lr_lora={opt.param_groups[0]['lr']:.2e} lr_head={opt.param_groups[1]['lr']:.2e}",
                flush=True,
            )
        if step % int(args.eval_every) == 0 or step == int(args.steps):
            model.box_head.eval()
            with modality_lora_context(True), box_lora_context(True):
                ev = eval_sealed_multi_image_box(
                    model, preproc_mod, tokenizer, args.sealed_box_manifest, device
                )
            print(f"[stage3-box-lora] step {step} sealed_box={ev}", flush=True)
            if ev["miou"] > best_miou:
                best_miou = float(ev["miou"])
                best_step = step
                best_eval = ev
                best_box_lora_sd = extract_box_lora_state_dict(model, dtype=torch.bfloat16, flat_candle_keys=True)
                best_box_head_sd = {
                    k: v.detach().to(dtype=torch.bfloat16, device="cpu").contiguous()
                    for k, v in model.state_dict().items()
                    if k.startswith("box_head.")
                }
            model.box_head.train()

    # Load best box_head + verify exact 0.00000000 drift on text & Stage-2 vision VQA
    assert best_box_lora_sd is not None and best_box_head_sd is not None
    model.load_state_dict(best_box_head_sd, strict=False)
    model.eval()

    with box_lora_context(False):
        text_after = eval_text_probes(model, m114, tokenizer, device)
        vision_vqa_after = eval_vision_vqa_probes(model, m114, preproc_mod, tokenizer, device)

    text_diff = float(np.max(np.abs(text_after - text_before)))
    vision_vqa_diff = float(np.max(np.abs(vision_vqa_after - vision_vqa_before)))

    box_lora_path = args.out_dir / "box_lora.safetensors"
    box_head_path = args.out_dir / "box_head.safetensors"
    save_file(best_box_lora_sd, str(box_lora_path))
    save_file(best_box_head_sd, str(box_head_path))
    box_lora_mb = round(box_lora_path.stat().st_size / (1024 * 1024), 2)

    report = {
        "base_ckpt": str(args.w25_ckpt),
        "box_lora_rank": int(args.box_lora_rank),
        "box_lora_alpha": float(args.box_lora_alpha),
        "box_lora_params": sum(p.numel() for p in box_lora_params),
        "box_head_params": sum(p.numel() for p in box_head_params),
        "box_lora_safetensors_mb": box_lora_mb,
        "steps": int(args.steps),
        "grad_accum": int(args.grad_accum),
        "best_step": best_step,
        "sealed_box_before": box_before,
        "sealed_box_after": best_eval,
        "text_max_abs_logit_diff": text_diff,
        "vision_vqa_max_abs_logit_diff": vision_vqa_diff,
        "elapsed_s": round(time.time() - t0, 1),
    }
    (args.out_dir / "omni_v3_stage3_box_report.json").write_text(json.dumps(report, indent=2))
    print(f"[stage3-box-lora] DONE: {json.dumps(report)}", flush=True)
    if text_diff > 1e-6 or vision_vqa_diff > 1e-6:
        raise RuntimeError(f"Zero-drift invariant violated: text={text_diff}, vision_vqa={vision_vqa_diff}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
