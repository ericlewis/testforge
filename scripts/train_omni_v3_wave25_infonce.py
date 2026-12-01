#!/usr/bin/env python3
"""Cluster F (`herb_omniv3_wave25_8gpu`) Wave 2.5 Backbone-Through Symmetric InfoNCE Trainer (#412/#414/#429).

Implements the `@vp-research` `#412`/`#429` breakthrough that smashed No-Bridge vision blindness
(`81.25%` real vs `62.50%` blank zero-shot in `90.9s` on `buttercup`, `R@5 = 46.48%`):
  - **Precompute Mode (`--precompute-cache-only`):** Runs ONCE on GPU 0 (~60s) to cache up to
    `--infonce-cache-max` positive `(SigLIP2 raw patches bf16, hp, wp, frozen UltraBERT L24 text emb bf16)`
    pairs from `omniv3_vision_wave2/` (strictly filtering out `false` `noul` claims via
    `extract_positive_infonce_caption`) into a shared `/dev/shm/.../infonce_cache.pt`.
  - **Mode A (`--arm gated_lora` / `ultravbert_warmstart`):** ContextVar-gated `ModalityLoRA`
    (exact `max_abs_logit_diff == 0.00000000` text-only bit-identity!).
  - **Mode B (`--arm topk_unfrozen`, `--unfreeze-top-k 6|12`):** Unfreezes top-K UltraBERT layers
    with explicit text LwF anchor (`--text-lwf-weight`, preserving `v1.1.4` text logits) as a
    high-capacity fallback arm (`#411`/`#414`).
  - **Stage 0.5 (Backbone-Through Symmetric InfoNCE, `B=64`, `800–1200` steps):** Passes
    `[img_start, patches, img_end]` through `backbone` (under `modality_lora_context(True)` or
    top-K unfrozen layers) and aligns Layer-24 mean-pool to frozen `backbone(positive_caption)`.
  - **Stage 2 (Joint Decision + Persistent `B=16` InfoNCE Anchor + 50/50 Box + Audio/AV):**
    Jointly trains real-world `vqa_mcq` + `binary_noul` + `defect_attribute` + `audio` + `av` +
    `compute_spatial_box_v3_loss` WITH a persistent mini-batch InfoNCE anchor (`--infonce-stage2-weight`)
    so neither `vision_projector` nor `ModalityLoRA` can EVER silence vision!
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
from typing import Any, Sequence

os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["TORCH_DISABLE_NATIVE_JIT"] = "1"

import numpy as np
import torch
import torch.nn.functional as F

_REPO_ROOT = Path(__file__).resolve().parent.parent
for _p in (str(_REPO_ROOT / "src"), str(_REPO_ROOT / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from train_omni_v3_wave2 import (  # noqa: E402
    CANONICAL_BUCKETS,
    build_wave2_stream_probs,
    compute_projector_vicreg_variance_loss,
    configure_vision_projector_anti_collapse,
    format_natural_vision_prompt,
    load_wave2_vision_pack,
    measure_vision_projector_health,
    open_sample_image,
)


def _load_infonce_module():
    from testforge.modeling.omniv3_infonce import (
        compute_symmetric_infonce_loss,
        extract_positive_infonce_caption,
        forward_backbone_visual_embeddings,
        init_infonce_logit_scale,
    )

    return (
        extract_positive_infonce_caption,
        init_infonce_logit_scale,
        forward_backbone_visual_embeddings,
        compute_symmetric_infonce_loss,
    )


@torch.no_grad()
def precompute_infonce_cache(
    *,
    vision_pack_dir: Path | str,
    base_v114_dir: Path,
    omni_v21_dir: Path,
    cache_path: Path,
    max_items: int = 16000,
    max_per_bucket: int = 25000,
    max_num_patches: int = 256,
    seed: int = 20261202,
    device: torch.device,
) -> Path:
    """Precompute shared `(raw_siglip2_patches bf16, hp, wp, frozen_ultrabert_L24_text_emb bf16)` cache."""
    from transformers import AutoModel, AutoModelForMultipleChoice, AutoTokenizer
    from run_omni_v3_spark_gpu import _load_media_preprocessors

    extract_pos, _, _, _ = _load_infonce_module()
    t0 = time.time()
    rng = random.Random(seed)
    preproc_mod = _load_media_preprocessors(omni_v21_dir)
    tokenizer = AutoTokenizer.from_pretrained(str(base_v114_dir))
    m114 = AutoModelForMultipleChoice.from_pretrained(
        str(base_v114_dir), trust_remote_code=True, attn_implementation="sdpa"
    ).to(device).eval()
    m21 = AutoModel.from_pretrained(str(omni_v21_dir), trust_remote_code=True).to(device).eval()
    m21.vision_encoder.eval()

    buckets = load_wave2_vision_pack(vision_pack_dir, max_per_bucket=max_per_bucket, seed=seed)
    candidates: list[tuple[dict[str, Any], str]] = []
    for bname in CANONICAL_BUCKETS:
        for row in buckets.get(bname, []):
            keys = list(row["options"].keys())
            gk = keys[row["gold_idx"]]
            cap = extract_pos(
                kind=row["kind"],
                question=row["question"],
                options=row["options"],
                gold_key=gk,
                infonce_caption=row.get("infonce_caption"),
            )
            if cap:
                candidates.append((row, cap))
    rng.shuffle(candidates)
    candidates = candidates[: int(max_items)]
    print(f"[infonce-cache] Precomputing {len(candidates)} positive image-text pairs on {device}...", flush=True)

    # 1. Encode frozen UltraBERT L24 text embeddings in fast batches of 128
    backbone = m114.model if hasattr(m114, "model") else m114.backbone
    txt_embs: list[torch.Tensor] = []
    bs_txt = 128
    for i in range(0, len(candidates), bs_txt):
        caps = [c[1] for c in candidates[i : i + bs_txt]]
        enc = tokenizer(caps, padding=True, truncation=True, max_length=128, return_tensors="pt").to(device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            out = backbone(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"], output_hidden_states=True)
        hs = out.hidden_states[-1].float() if getattr(out, "hidden_states", None) is not None else out.last_hidden_state.float()
        m_f = enc["attention_mask"].unsqueeze(-1).float()
        pooled = (hs * m_f).sum(dim=1) / m_f.sum(dim=1).clamp(min=1.0)
        txt_embs.append(F.normalize(pooled, dim=-1).to(dtype=torch.bfloat16, device="cpu"))
    all_txt = torch.cat(txt_embs, dim=0)

    # 2. Encode frozen SigLIP2 raw patches in fast batches of 32 (bf16 CPU)
    vdtype = next(m21.vision_encoder.parameters()).dtype
    vis_items: list[tuple[torch.Tensor, int, int]] = []
    valid_idx: list[int] = []
    bs_vis = 32
    for start in range(0, len(candidates), bs_vis):
        chunk = candidates[start : start + bs_vis]
        imgs: list[Any] = []
        chunk_ids: list[int] = []
        for off, (row, _cap) in enumerate(chunk):
            try:
                imgs.append(open_sample_image(row))
                chunk_ids.append(start + off)
            except Exception:
                continue
        if not imgs:
            continue
        pv, pm, shapes = preproc_mod.preprocess_siglip2_naflex_images(
            imgs, patch_size=16, max_num_patches=int(max_num_patches), device=device, dtype=vdtype
        )
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            vout = m21.vision_encoder(pixel_values=pv, pixel_attention_mask=pm, spatial_shapes=shapes).last_hidden_state
        for bi, orig_idx in enumerate(chunk_ids):
            hp, wp = int(shapes[bi, 0].item()), int(shapes[bi, 1].item())
            raw_v = vout[bi, : hp * wp].detach().to(dtype=torch.bfloat16, device="cpu").contiguous()
            vis_items.append((raw_v, hp, wp))
            valid_idx.append(orig_idx)
        done = min(len(candidates), start + bs_vis)
        if done % 2048 < bs_vis or done == len(candidates):
            print(f"[infonce-cache] {done}/{len(candidates)} images ({len(valid_idx)} valid) in {time.time()-t0:.1f}s", flush=True)

    if len(vis_items) < 256:
        raise RuntimeError(f"InfoNCE cache precompute produced only {len(vis_items)} valid items (<256)!")

    txt_final = all_txt[valid_idx].contiguous()
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"vis_items": vis_items, "txt_embs": txt_final, "count": len(vis_items)}, str(cache_path))
    print(f"[infonce-cache] Saved {len(vis_items)} pairs -> {cache_path} in {time.time()-t0:.1f}s", flush=True)
    return cache_path


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Wave 2.5 Backbone-Through Symmetric InfoNCE Omni v3 Trainer")
    ap.add_argument("--arm", choices=("gated_lora", "ultravbert_warmstart", "topk_unfrozen"), default="gated_lora")
    ap.add_argument("--local-dir", type=Path, required=True)
    ap.add_argument("--vision-pack-dir", type=str, required=True, help="Single pack dir or comma-separated list (e.g. wave2,wave3)")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--infonce-cache", type=Path, required=True)
    ap.add_argument("--precompute-cache-only", action="store_true")
    ap.add_argument("--infonce-cache-max", type=int, default=16000)
    ap.add_argument("--infonce-max-patches", type=int, default=256, help="SigLIP2 NaFlex max_num_patches during InfoNCE cache (e.g. 400-576 for Wave 3 hi256)")
    ap.add_argument("--init-omni-v3-ckpt", type=Path, default=None)
    ap.add_argument("--ultravbert-dir", type=Path, default=None)
    ap.add_argument("--ultravbert-init-scale", type=float, default=0.5)
    ap.add_argument("--sealed-box-manifest", type=Path, default=None)
    ap.add_argument("--lora-rank", type=int, default=64)
    ap.add_argument("--lora-alpha", type=float, default=64.0)
    ap.add_argument("--unfreeze-top-k", type=int, default=6, help="Top-K UltraBERT layers unfrozen when --arm topk_unfrozen")
    ap.add_argument("--text-lwf-weight", type=float, default=1.0, help="Text LwF anchor weight for topk_unfrozen arm")
    ap.add_argument("--default-image-tokens", type=int, default=64)
    ap.add_argument("--highres-image-tokens", type=int, default=144)
    ap.add_argument("--stage05-steps", type=int, default=800, help="Stage-0.5 Backbone-Through Symmetric InfoNCE steps")
    ap.add_argument("--stage05-batch", type=int, default=64, help="Stage-0.5 InfoNCE batch size")
    ap.add_argument("--stage05-proj-lr", type=float, default=3.5e-4)
    ap.add_argument("--stage05-lora-lr", type=float, default=1.5e-4, help="Two-regime optimum (#456): 1.5e-4 in Stage-0.5 InfoNCE -> 3e-5 in Stage-2")
    ap.add_argument("--stage2-steps", type=int, default=1400)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--stage2-lr", type=float, default=3.0e-5, help="Gentle Stage-2 LoRA LR (#444 <= 3e-5 prevents overwriting [Q]/[O])")
    ap.add_argument("--box-head-lr", type=float, default=8.0e-4)
    ap.add_argument("--box-loss-scale", type=float, default=0.10, help="Scale down box loss so loss=4.0 never blows up ModalityLoRA (#444)")
    ap.add_argument("--text-decision-kl-weight", type=float, default=0.35, help="v1.1.4 text-decision KL anchor under modality_lora_context(True) (#444)")
    ap.add_argument("--infonce-stage2-weight", type=float, default=0.30, help="Persistent Stage-2 InfoNCE anchor weight")
    ap.add_argument("--infonce-stage2-batch", type=int, default=16)
    ap.add_argument("--vicreg-var-weight", type=float, default=10.0)
    ap.add_argument("--vision-proj-init-scale", type=float, default=0.04, help="Matched to embed_tokens RMS (~0.022-0.04)")
    ap.add_argument("--vision-proj-max-scale", type=float, default=0.30)
    ap.add_argument("--noul-boost", type=float, default=1.1)
    ap.add_argument("--box-weight", type=float, default=0.18)
    ap.add_argument("--max-per-bucket", type=int, default=25000)
    ap.add_argument("--seed", type=int, default=20261205)
    args = ap.parse_args(argv)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    base_v114 = args.local_dir / "base_v114"
    omni_v21 = args.local_dir / "omni_v21"

    if args.precompute_cache_only:
        precompute_infonce_cache(
            vision_pack_dir=args.vision_pack_dir,
            base_v114_dir=base_v114,
            omni_v21_dir=omni_v21,
            cache_path=args.infonce_cache,
            max_items=args.infonce_cache_max,
            max_per_bucket=args.max_per_bucket,
            max_num_patches=args.infonce_max_patches,
            seed=args.seed,
            device=device,
        )
        return 0

    from safetensors.torch import load_file, save_file
    from transformers import AutoModel, AutoModelForMultipleChoice, AutoTokenizer
    from testforge.eval.di_herb_engine import apply_spark_triton_guard
    from testforge.modeling.herb_omni_v3 import (
        HerbOmniV3,
        HerbOmniV3Config,
        ModalityLoRAConfig,
        ModalityLoRALinear,
        compute_spatial_box_v3_loss,
    )
    from run_omni_v3_spark_gpu import (
        _load_media_preprocessors,
        build_decision_tokens_and_spans,
        encode_audio_to_span,
        encode_image_to_span,
        eval_sealed_multi_image_box,
        eval_text_probes,
        forward_decision_inline,
        forward_multi_image_box_inline,
        generate_multi_image_box_sample,
        load_esc50_splits,
        score_decision_from_backbone_out,
    )

    _, init_infonce_logit_scale, forward_backbone_visual_embeddings, compute_symmetric_infonce_loss = _load_infonce_module()

    t0 = time.time()
    apply_spark_triton_guard()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    rng = random.Random(args.seed)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    use_lora = args.arm != "topk_unfrozen"
    print(f"[wave25-init] arm={args.arm} use_lora={use_lora} device={device} hi_res={args.highres_image_tokens}", flush=True)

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
        modality_lora=ModalityLoRAConfig(
            rank=int(args.lora_rank) if use_lora else 0,
            alpha=float(args.lora_alpha),
            dropout=0.0,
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
        attach_lora=use_lora,
    ).to(device)
    model.vision_encoder.eval()
    model.audio_encoder.eval()

    # Copy ONLY audio_projector from v2.1; fresh anti-collapse vision_projector (out_scale=0.04 matched to text RMS!)
    v21_sd = m21.state_dict()
    model.load_state_dict({k: v for k, v in v21_sd.items() if k.startswith("audio_projector.")}, strict=False)
    proj_cfg_info = configure_vision_projector_anti_collapse(
        model.vision_projector,
        init_scale=float(args.vision_proj_init_scale),
        max_scale=float(args.vision_proj_max_scale),
        reinit_weights=True,
    )
    print(f"[wave25-init] Anti-collapse vision_projector: {proj_cfg_info}", flush=True)

    # Optional UltraVBERT GPU-SVD warm-start
    if args.arm == "ultravbert_warmstart" and args.ultravbert_dir is not None and args.ultravbert_dir.is_dir():
        uvb_state: dict[str, torch.Tensor] = {}
        for sf in sorted(args.ultravbert_dir.glob("*.safetensors")):
            uvb_state.update(load_file(str(sf), device="cpu"))
        n_init = 0
        scale_f = float(args.ultravbert_init_scale)
        with torch.no_grad():
            for name, mod in model.backbone.named_modules():
                if not isinstance(mod, ModalityLoRALinear):
                    continue
                cand_keys = [f"model.{name}.weight", f"backbone.{name}.weight", f"{name}.weight"]
                uvb_w = next((uvb_state[k] for k in cand_keys if k in uvb_state), None)
                if uvb_w is None or tuple(uvb_w.shape) != tuple(mod.weight.shape):
                    continue
                delta = (uvb_w.to(device=device, dtype=torch.float32) - mod.weight.detach().float())
                u, s, vh = torch.linalg.svd(delta, full_matrices=False)
                r = min(mod.rank, s.shape[0])
                root = (s[:r] * scale_f).sqrt() / (mod.scaling ** 0.5)
                a = torch.zeros_like(mod.lora_A, dtype=torch.float32, device=device)
                b = torch.zeros_like(mod.lora_B, dtype=torch.float32, device=device)
                a[:r] = root[:, None] * vh[:r]
                b[:, :r] = u[:, :r] * root[None, :]
                mod.lora_A.copy_(a.to(mod.lora_A.dtype))
                mod.lora_B.copy_(b.to(mod.lora_B.dtype))
                n_init += 1
        print(f"[wave25-init] UltraVBERT GPU-SVD warm-start: {n_init} layers", flush=True)
        del uvb_state
        torch.cuda.empty_cache()

    # Optional Cluster A warm-start (preserves Audio 97% + AV 100%, skips collapsed vision_projector!)
    if use_lora and args.init_omni_v3_ckpt is not None and args.init_omni_v3_ckpt.is_file():
        ckpt_sd = load_file(str(args.init_omni_v3_ckpt), device="cpu")
        ckpt_sd = {k: v for k, v in ckpt_sd.items() if not k.startswith("vision_projector.") and not k.startswith("box_head.")}
        model.load_state_dict(ckpt_sd, strict=False)
        print(f"[wave25-init] Loaded Cluster A warm-start ({len(ckpt_sd)} tensors, fresh vision_projector)", flush=True)

    # Record baseline text probes (for zero-diff check on LoRA arms AND LwF anchor for topk_unfrozen!)
    text_probes_before = eval_text_probes(model, m114, tokenizer, device)
    init_health = measure_vision_projector_health(model, preproc_mod, device, min_proj_diff=0.008)
    print(f"[wave25-health] Step-0 health: {init_health}", flush=True)

    # Load shared precomputed InfoNCE cache (train / val split 95/5!)
    cache = torch.load(str(args.infonce_cache), map_location="cpu", weights_only=False)
    vis_all: list[tuple[torch.Tensor, int, int]] = cache["vis_items"]
    txt_all: torch.Tensor = cache["txt_embs"]
    n_total = len(vis_all)
    n_val = min(256, max(64, n_total // 20))
    val_vis, val_txt = vis_all[:n_val], txt_all[:n_val].to(device=device, dtype=torch.float32)
    trn_vis, trn_txt = vis_all[n_val:], txt_all[n_val:]
    n_trn = len(trn_vis)
    print(f"[wave25-infonce] Loaded cache: train={n_trn} val={n_val}", flush=True)

    logit_scale = init_infonce_logit_scale(device=device, init_temp=0.07)

    def _collect_trainable_params(*, include_box: bool) -> tuple[list[torch.nn.Parameter], list[torch.nn.Parameter], list[torch.nn.Parameter]]:
        for p in model.parameters():
            p.requires_grad_(False)
        proj_p: list[torch.nn.Parameter] = [logit_scale]
        box_p: list[torch.nn.Parameter] = []
        adapt_p: list[torch.nn.Parameter] = []
        for mod in (model.vision_projector, model.audio_projector):
            if mod is not None:
                for p in mod.parameters():
                    p.requires_grad_(True)
                    proj_p.append(p)
        for p in (model.img_start_embed, model.img_end_embed, model.aud_start_embed, model.aud_end_embed):
            if isinstance(p, torch.nn.Parameter):
                p.requires_grad_(True)
                proj_p.append(p)
        if include_box and model.box_head is not None:
            for p in model.box_head.parameters():
                p.requires_grad_(True)
                box_p.append(p)
        if use_lora:
            for name, p in model.named_parameters():
                if "lora_A" in name or "lora_B" in name:
                    p.requires_grad_(True)
                    adapt_p.append(p)
        else:
            # Top-K Unfrozen UltraBERT layers!
            layers = getattr(model.backbone, "layers", None)
            if layers is not None:
                k_start = max(0, len(layers) - int(args.unfreeze_top_k))
                for li in range(k_start, len(layers)):
                    for p in layers[li].parameters():
                        p.requires_grad_(True)
                        adapt_p.append(p)
        return proj_p, box_p, adapt_p

    @torch.no_grad()
    def _eval_infonce_val() -> dict[str, float]:
        model.eval()
        v_list: list[torch.Tensor] = []
        for i in range(0, len(val_vis), 32):
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                ve = forward_backbone_visual_embeddings(model, val_vis[i : i + 32], device=device, use_modality_lora=use_lora)
            v_list.append(ve.float())
        V = F.normalize(torch.cat(v_list, dim=0), dim=-1)
        T = F.normalize(val_txt.float(), dim=-1)
        sim = V @ T.T
        labels = torch.arange(sim.shape[0], device=device)
        r1 = float((sim.argmax(dim=1) == labels).float().mean().item())
        top5 = sim.topk(min(5, sim.shape[1]), dim=1).indices
        r5 = float((top5 == labels.unsqueeze(1)).any(dim=1).float().mean().item())
        model.train()
        model.vision_encoder.eval()
        model.audio_encoder.eval()
        return {"val_i2t_r1": round(r1, 4), "val_i2t_r5": round(r5, 4)}

    # Text-decision reference logits (used for BOTH LoRA decision-reading anchor #444 AND topk_unfrozen LwF!)
    lwf_refs: list[tuple[dict[str, Any], str, dict[str, str], torch.Tensor]] = []
    if (not use_lora and float(args.text_lwf_weight) > 0.0) or (use_lora and float(args.text_decision_kl_weight) > 0.0):
        sample_qs = [
            ({"text": "Invoice #1042 status is Paid in full on 2026-10-01."}, "Is the invoice unpaid?", {"false": "No", "true": "Yes"}),
            ({"text": "Customer requests refund for damaged screen within 14-day window."}, "Should we approve refund?", {"false": "No", "true": "Yes"}),
            ({"text": "Server CPU at 99% and health check failing for 5 minutes."}, "Select severity", {"a": "Low", "b": "Medium", "c": "Critical"}),
            ({"text": "User asks for weather in Seattle tomorrow."}, "Which tool should be called?", {"a": "get_weather", "b": "send_email", "c": "delete_db"}),
        ]
        model.eval()
        with torch.no_grad():
            for st_d, q_s, opts_d in sample_qs:
                ref_l = forward_decision_inline(
                    model, m114, tokenizer, st_d, q_s, opts_d,
                    kind="noul" if len(opts_d) == 2 and "true" in opts_d else "choice",
                    media_spans=[], device=device,
                ).detach().float()
                lwf_refs.append((st_d, q_s, opts_d, ref_l))

    # =========================================================================
    # STAGE 0.5: Backbone-Through Symmetric InfoNCE (#412/#429) — auto-resumes if omni_v3_stage05.safetensors exists!
    # =========================================================================
    s05_hist: list[dict[str, Any]] = []
    s05_ckpt_path = args.out_dir / "omni_v3_stage05.safetensors"
    if s05_ckpt_path.is_file():
        s05_loaded = load_file(str(s05_ckpt_path), device="cpu")
        model.load_state_dict(s05_loaded, strict=False)
        print(f"[wave25_stage05_infonce] Resumed saved Stage-0.5 checkpoint {s05_ckpt_path} ({len(s05_loaded)} tensors) — jumping straight to Stage 2!", flush=True)
    elif int(args.stage05_steps) > 0:
        proj_p, _, adapt_p = _collect_trainable_params(include_box=False)
        pg05 = [
            {"params": proj_p, "lr": float(args.stage05_proj_lr), "base_lr": float(args.stage05_proj_lr)},
            {"params": adapt_p, "lr": float(args.stage05_lora_lr if use_lora else 2.5e-5), "base_lr": float(args.stage05_lora_lr if use_lora else 2.5e-5)},
        ]
        trainable05 = [p for pg in pg05 for p in pg["params"]]
        opt05 = torch.optim.AdamW(pg05, weight_decay=0.01)
        warmup05 = max(20, int(0.08 * args.stage05_steps))
        model.train()
        model.vision_encoder.eval()
        model.audio_encoder.eval()
        ts05 = time.time()
        print(f"[wave25_stage05_infonce] steps={args.stage05_steps} batch={args.stage05_batch} params={sum(p.numel() for p in trainable05)}", flush=True)
        for step in range(1, int(args.stage05_steps) + 1):
            scale = step / float(warmup05) if step <= warmup05 else (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * (step - warmup05) / float(max(1, args.stage05_steps - warmup05)))))
            for pg in opt05.param_groups:
                pg["lr"] = pg["base_lr"] * scale
            idxs = rng.sample(range(n_trn), min(int(args.stage05_batch), n_trn))
            b_vis = [trn_vis[i] for i in idxs]
            b_txt = trn_txt[idxs].to(device=device, dtype=torch.float32)
            opt05.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                v_emb = forward_backbone_visual_embeddings(model, b_vis, device=device, use_modality_lora=use_lora)
                loss05, m05 = compute_symmetric_infonce_loss(v_emb, b_txt, logit_scale)
            loss05.backward()
            torch.nn.utils.clip_grad_norm_(trainable05, 1.0)
            opt05.step()
            if step % 100 == 0 or step == int(args.stage05_steps):
                v_met = _eval_infonce_val()
                rec = {"step": step, "elapsed_s": round(time.time() - ts05, 1), **m05, **v_met}
                s05_hist.append(rec)
                print(f"[wave25_stage05_infonce] {rec}", flush=True)

    s05_health = measure_vision_projector_health(model, preproc_mod, device, min_proj_diff=0.008)
    s05_val = _eval_infonce_val()
    print(f"[wave25-health] Post-Stage-0.5 health={s05_health} val={s05_val}", flush=True)
    # Save Stage-0.5 InfoNCE checkpoint immediately (#444 insurance — guarantees +11..18pp checkpoint!)
    s05_keep = ["vision_projector.", "audio_projector.", "box_head.", "img_start_embed", "img_end_embed", "aud_start_embed", "aud_end_embed"]
    if not use_lora and getattr(model.backbone, "layers", None) is not None:
        k_start = max(0, len(model.backbone.layers) - int(args.unfreeze_top_k))
        s05_keep.extend(f"backbone.layers.{li}." for li in range(k_start, len(model.backbone.layers)))
    s05_sd = {
        k: v.detach().to(dtype=torch.bfloat16, device="cpu").contiguous()
        for k, v in model.state_dict().items()
        if any(k.startswith(p) for p in s05_keep) or ("lora_A" in k) or ("lora_B" in k)
    }
    save_file(s05_sd, str(args.out_dir / "omni_v3_stage05.safetensors"))

    # =========================================================================
    # STAGE 2: Joint Decision + Persistent B=16 InfoNCE Anchor + Box + Audio/AV
    # =========================================================================
    buckets = load_wave2_vision_pack(args.vision_pack_dir, max_per_bucket=args.max_per_bucket, seed=args.seed)
    try:
        esc_train, _esc_eval, esc_cats = load_esc50_splits(seed=args.seed)
    except Exception as exc:
        print(f"[wave25-data] WARNING: ESC-50 load skipped ({type(exc).__name__}: {exc}) — continuing with real-world vision + box!", flush=True)
        esc_train, _esc_eval, esc_cats = [], [], []
    stream_probs = build_wave2_stream_probs(
        buckets,
        include_audio=len(esc_train) > 0,
        include_av=len(esc_train) > 0 and len(buckets["vqa_mcq"]) > 0,
        include_box=args.box_weight > 0,
        noul_boost=args.noul_boost,
        box_weight=args.box_weight,
    )
    print(f"[wave25-data] Stream probs: {[(k, round(v, 3)) for k, v in stream_probs]}", flush=True)

    def _pick_stream() -> str:
        r = rng.random()
        acc = 0.0
        for name, prob in stream_probs:
            acc += prob
            if r <= acc:
                return name
        return stream_probs[-1][0]

    prev_vis_mean: dict[str, torch.Tensor | None] = {"mean": None}

    def _step_decision_loss(stream: str) -> tuple[torch.Tensor, dict[str, float]]:
        if stream in CANONICAL_BUCKETS:
            row = buckets[stream][rng.randrange(len(buckets[stream]))]
            img = open_sample_image(row)
            state, nat_q = format_natural_vision_prompt(row["question"], kind=row["kind"], rng=rng, varied_phrasing=True)
            vspan, _ = encode_image_to_span(model, preproc_mod, img, "image", high_res=bool(row["high_res"]), device=device)
            logits = forward_decision_inline(
                model, m114, tokenizer, state, nat_q, row["options"], kind=row["kind"], media_spans=[vspan], device=device
            )
            ce = F.cross_entropy(logits.float().unsqueeze(0), torch.tensor([row["gold_idx"]], device=device))
            loss = ce
            info = {stream: float(ce.item())}
            if float(args.vicreg_var_weight) > 0.0:
                vreg, cur_m = compute_projector_vicreg_variance_loss(
                    vspan.embeds, prev_image_mean=prev_vis_mean["mean"], target_std=0.025
                )
                prev_vis_mean["mean"] = cur_m
                loss = loss + float(args.vicreg_var_weight) * vreg
                info["vicreg"] = float(vreg.item())
            return loss, info

        if stream == "audio":
            arow = esc_train[rng.randrange(len(esc_train))]
            gold_cat = arow["category"]
            cands = [gold_cat] + rng.sample([c for c in esc_cats if c != gold_cat], 3)
            rng.shuffle(cands)
            gold = cands.index(gold_cat)
            opts = {f"opt_{i}": c.replace("_", " ") for i, c in enumerate(cands)}
            aspan = encode_audio_to_span(model, preproc_mod, arow["wav"], "audio", device=device)
            logits = forward_decision_inline(
                model, m114, tokenizer, {"audio": "<audio>"}, "What sound is heard in the audio clip?", opts, media_spans=[aspan], device=device
            )
            ce = F.cross_entropy(logits.float().unsqueeze(0), torch.tensor([gold], device=device))
            return ce, {"audio": float(ce.item())}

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
            perm = [0, 1, 2, 3]
            rng.shuffle(perm)
            opts = {f"opt_{i}": pairs[p] for i, p in enumerate(perm)}
            vspan, _ = encode_image_to_span(model, preproc_mod, open_sample_image(vrow), "image", high_res=False, device=device)
            aspan = encode_audio_to_span(model, preproc_mod, arow["wav"], "audio", device=device)
            logits = forward_decision_inline(
                model, m114, tokenizer, {"image": "<image>", "audio": "<audio>"},
                f"Which Audio + Visual pair matches both the clip and the question: {vrow['question']}",
                opts, media_spans=[vspan, aspan], device=device,
            )
            ce = F.cross_entropy(logits.float().unsqueeze(0), torch.tensor([perm.index(0)], device=device))
            return ce, {"av": float(ce.item())}

        # Box stream (#351: 50/50 present/absent + compute_spatial_box_v3_loss, scaled by box_loss_scale #444!)
        samp = generate_multi_image_box_sample(rng, None, absent_prob=0.50)
        bout = forward_multi_image_box_inline(model, preproc_mod, tokenizer, samp["scene"], samp["exemplar"], device=device)
        ld = compute_spatial_box_v3_loss(
            bout, samp["gt_box"] if samp["present"] else None, present=bool(samp["present"]),
            mask_pos_weight=8.0, edge_sigma=0.75, conf_weight=1.5,
        )
        return ld["loss"] * float(args.box_loss_scale), {"box": float(ld["loss"].item())}

    proj_p, box_p, adapt_p = _collect_trainable_params(include_box=True)
    pg2 = [
        {"params": proj_p, "lr": float(max(args.stage2_lr, 2.0e-4)), "base_lr": float(max(args.stage2_lr, 2.0e-4))},
        {"params": box_p, "lr": float(args.box_head_lr), "base_lr": float(args.box_head_lr)},
        {"params": adapt_p, "lr": float(args.stage2_lr if use_lora else 1.5e-5), "base_lr": float(args.stage2_lr if use_lora else 1.5e-5)},
    ]
    trainable2 = [p for pg in pg2 for p in pg["params"]]
    opt2 = torch.optim.AdamW(pg2, weight_decay=0.01)
    warmup2 = max(20, int(0.08 * args.stage2_steps))
    model.train()
    model.vision_encoder.eval()
    model.audio_encoder.eval()
    s2_hist: list[dict[str, Any]] = []
    ema: dict[str, float] = {}
    ts2 = time.time()
    print(f"[wave25_stage2_joint] steps={args.stage2_steps} infonce_w={args.infonce_stage2_weight} params={sum(p.numel() for p in trainable2)}", flush=True)

    for step in range(1, int(args.stage2_steps) + 1):
        scale = step / float(warmup2) if step <= warmup2 else (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * (step - warmup2) / float(max(1, args.stage2_steps - warmup2)))))
        for pg in opt2.param_groups:
            pg["lr"] = pg["base_lr"] * scale
        opt2.zero_grad(set_to_none=True)
        for _ in range(int(args.grad_accum)):
            st = _pick_stream()
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                loss, info = _step_decision_loss(st)
            (loss / float(args.grad_accum)).backward()
            for k, v in info.items():
                ema[k] = 0.9 * ema.get(k, v) + 0.1 * v

        # Persistent B=16 InfoNCE anchor every step!
        if float(args.infonce_stage2_weight) > 0.0:
            idxs = rng.sample(range(n_trn), min(int(args.infonce_stage2_batch), n_trn))
            b_vis = [trn_vis[i] for i in idxs]
            b_txt = trn_txt[idxs].to(device=device, dtype=torch.float32)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                v_emb = forward_backbone_visual_embeddings(model, b_vis, device=device, use_modality_lora=use_lora)
                l_in, m_in = compute_symmetric_infonce_loss(v_emb, b_txt, logit_scale)
            (float(args.infonce_stage2_weight) * l_in).backward()
            ema["infonce_anchor"] = 0.9 * ema.get("infonce_anchor", m_in["loss"]) + 0.1 * m_in["loss"]

        # Text-decision KL/MSE preservation anchor (#444: prevents ModalityLoRA & top-K from overwriting [Q]/[O] reading!)
        # For use_lora=True, invoke forward_backbone(..., has_media=True) so ModalityLoRA IS active on text decisions!
        if lwf_refs:
            st_d, q_s, opts_d, ref_l = lwf_refs[step % len(lwf_refs)]
            w_td = float(args.text_decision_kl_weight if use_lora else args.text_lwf_weight)
            if w_td > 0.0:
                kind_d = "noul" if len(opts_d) == 2 and "true" in opts_d else "choice"
                ids_d, q_sp, o_sps, _k_d, h_type = build_decision_tokens_and_spans(
                    m114, tokenizer, st_d, q_s, opts_d, kind=kind_d
                )
                ids_dt = torch.tensor(ids_d, dtype=torch.long, device=device)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                    emb_d = model.embed_tokens(ids_dt).unsqueeze(0)
                    bb_d = model.forward_backbone(
                        inputs_embeds=emb_d,
                        has_media=use_lora,
                        output_hidden_states=True,
                    )
                    cur_l = score_decision_from_backbone_out(
                        model.decision_head, bb_d, q_sp, o_sps, h_type
                    ).float()
                    lwf_l = F.mse_loss(cur_l, ref_l)
                if lwf_l.requires_grad:
                    (w_td * lwf_l).backward()
                ema["text_lwf"] = 0.9 * ema.get("text_lwf", float(lwf_l.item())) + 0.1 * float(lwf_l.item())

        torch.nn.utils.clip_grad_norm_(trainable2, 1.0)
        opt2.step()
        if step % 100 == 0 or step == int(args.stage2_steps):
            rec = {"step": step, "elapsed_s": round(time.time() - ts2, 1), "losses": {k: round(v, 4) for k, v in sorted(ema.items())}}
            s2_hist.append(rec)
            print(f"[wave25_stage2_joint] step {step}/{args.stage2_steps} elapsed={rec['elapsed_s']}s losses={rec['losses']}", flush=True)

    final_health = measure_vision_projector_health(model, preproc_mod, device, min_proj_diff=0.008)
    final_val = _eval_infonce_val()
    text_probes_after = eval_text_probes(model, m114, tokenizer, device)
    max_diff = float(np.max(np.abs(text_probes_after - text_probes_before)))
    zero_diff = {"max_abs_logit_diff": max_diff, "exact_zero_passed": bool(max_diff <= 1e-5)}
    print(f"[wave25-final] health={final_health} val={final_val} text_zero_diff={zero_diff}", flush=True)
    if use_lora and max_diff > 1e-5:
        raise RuntimeError(f"Text zero-diff invariant violated on gated_lora arm: {zero_diff}")

    # Save compact safetensors delta BEFORE optional sealed-box eval so an eval path issue never discards weights!
    keep_prefixes = ["vision_projector.", "audio_projector.", "box_head.", "img_start_embed", "img_end_embed", "aud_start_embed", "aud_end_embed"]
    if not use_lora:
        layers = getattr(model.backbone, "layers", None)
        if layers is not None:
            k_start = max(0, len(layers) - int(args.unfreeze_top_k))
            for li in range(k_start, len(layers)):
                keep_prefixes.append(f"backbone.layers.{li}.")
    delta_sd = {
        k: v.detach().to(dtype=torch.bfloat16, device="cpu").contiguous()
        for k, v in model.state_dict().items()
        if any(k.startswith(p) for p in keep_prefixes) or ("lora_A" in k) or ("lora_B" in k)
    }
    ckpt_path = args.out_dir / "omni_v3_trainable.safetensors"
    save_file(delta_sd, str(ckpt_path))

    box_eval = None
    if args.sealed_box_manifest is not None and args.sealed_box_manifest.is_file():
        try:
            box_eval = eval_sealed_multi_image_box(model, preproc_mod, tokenizer, args.sealed_box_manifest, device)
            print(f"[wave25-eval] sealed_box={box_eval}", flush=True)
        except Exception as exc:
            box_eval = {"error": str(exc)}
            print(f"[wave25-eval] WARNING sealed_box failed: {exc}", flush=True)
    report = {
        "arm": args.arm,
        "wave": "omni_v3_wave25_infonce",
        "config": {
            "use_lora": use_lora,
            "lora_rank": args.lora_rank if use_lora else 0,
            "lora_alpha": args.lora_alpha if use_lora else 0.0,
            "unfreeze_top_k": 0 if use_lora else args.unfreeze_top_k,
            "default_image_tokens": args.default_image_tokens,
            "highres_image_tokens": args.highres_image_tokens,
            "stage05_steps": args.stage05_steps,
            "stage2_steps": args.stage2_steps,
            "infonce_stage2_weight": args.infonce_stage2_weight,
            "vicreg_var_weight": args.vicreg_var_weight,
            "noul_boost": args.noul_boost,
            "box_weight": args.box_weight,
        },
        "vision_projector_init": proj_cfg_info,
        "vision_projector_health": {"step0": init_health, "post_stage05": s05_health, "final": final_health},
        "infonce_retrieval": {"post_stage05": s05_val, "final": final_val},
        "text_zero_diff_check": zero_diff,
        "final_box_sealed_v1": box_eval,
        "stage05_history": s05_hist,
        "stage2_history": s2_hist,
        "ckpt_path": str(ckpt_path),
        "total_elapsed_s": round(time.time() - t0, 2),
    }
    (args.out_dir / "omni_v3_wave2_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"[wave25-done] Wrote {ckpt_path} ({len(delta_sd)} tensors) in {report['total_elapsed_s']}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
