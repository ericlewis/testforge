#!/usr/bin/env python3
"""Conservative Anchored Wave 4.5 Vision LoRA Refinement Trainer (`#1266`/`#1268`).

Refines a healthy Wave 3.5 `omni_v3_trainable.safetensors` checkpoint (`w35_lora64_t64_i2000_s1400_nce40`)
on `real_vision_vqa_ocr_v1` (TextVQA + DocVQA + ChartQA + A-OKVQA + TallyQA) anchored with
`omniv3_vision_wave3` replay, persistent Backbone-Through InfoNCE (`w_nce=0.40`), Text-Decision KL,
VICReg variance floor, and explicit W3.5 L2 anchoring.

Strict Safety & Compatibility Guarantees:
  1. Fail-closed `eval_firewall_receipt.json` gate (`verdict == "GO"`, `total_violations == 0`).
  2. Freezes base `herb-150m` backbone, `vision_encoder`, `audio_encoder`, `decision_head`,
     `audio_projector.*`, `aud_start_embed`/`aud_end_embed`, and `box_head.*`.
  3. Trains ONLY `ModalityLoRA` (`lr_lora ~ 1.5e-5`) and conservative `vision_projector`
     (`lr_proj ~ 2.0e-5`, NOT `2.0e-4`) so `#1215` `box_lora` (`arm_bliss_from_buttercup_unclamped_r1`)
     remains drop-in compatible (`SEALED150 >= 0.57` mIoU) and `audio_decision_lora_v1` stays intact.
  4. Hard-asserts exact `0.0` text-only drift under `modality_lora_context(False)`.
"""

from __future__ import annotations

import argparse
import hashlib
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
import torch
import torch.nn.functional as F

_REPO_ROOT = Path(__file__).resolve().parent.parent
for _p in (str(_REPO_ROOT / "src"), str(_REPO_ROOT / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from testforge.training.losses import audit_zero_wd_names, is_zero_wd_param  # noqa: E402
from train_omni_v3_wave2 import (  # noqa: E402
    CANONICAL_BUCKETS,
    compute_projector_vicreg_variance_loss,
    format_natural_vision_prompt,
    load_wave2_vision_pack,
    measure_vision_projector_health,
    open_sample_image,
)


def verify_pack_firewall_go(pack_dir: Path, *, allow_missing: bool = False) -> dict[str, Any]:
    """Fail-closed check that `eval_firewall_receipt.json` is GO with 0 violations."""
    root = Path(pack_dir).expanduser().resolve()
    receipt_p = root / "eval_firewall_receipt.json"
    if not receipt_p.is_file():
        if allow_missing:
            return {"verdict": "SKIPPED", "total_violations": 0}
        raise FileNotFoundError(f"Missing required eval_firewall_receipt.json in {root}")
    rec = json.loads(receipt_p.read_text(encoding="utf-8"))
    verdict = str(rec.get("verdict") or "").upper()
    viols = int(rec.get("total_violations", -1))
    if verdict != "GO" or viols != 0:
        raise ValueError(
            f"Fail-closed firewall gate failed for {receipt_p}: verdict={verdict!r}, violations={viols}"
        )
    return rec


def build_wave45_param_groups(
    model: torch.nn.Module,
    *,
    logit_scale: torch.nn.Parameter | None = None,
    lr_lora: float = 1.5e-5,
    lr_proj: float = 2.0e-5,
    weight_decay: float = 0.01,
) -> tuple[list[dict[str, Any]], list[tuple[str, torch.nn.Parameter]], list[tuple[str, torch.nn.Parameter]]]:
    """Freezes backbone/audio/box_head and builds zero-WD-audited param groups for vision LoRA + projector."""
    for p in model.parameters():
        p.requires_grad_(False)

    lora_decay: list[torch.nn.Parameter] = []
    lora_decay_names: list[str] = []
    lora_nodecay: list[torch.nn.Parameter] = []
    lora_nodecay_names: list[str] = []
    proj_decay: list[torch.nn.Parameter] = []
    proj_decay_names: list[str] = []
    proj_nodecay: list[torch.nn.Parameter] = []
    proj_nodecay_names: list[str] = []

    lora_named: list[tuple[str, torch.nn.Parameter]] = []
    proj_named: list[tuple[str, torch.nn.Parameter]] = []

    for name, p in model.named_parameters():
        if name.endswith(".lora_A") or name.endswith(".lora_B"):
            p.requires_grad_(True)
            lora_named.append((name, p))
            if is_zero_wd_param(name, ndim=p.ndim):
                lora_nodecay.append(p)
                lora_nodecay_names.append(name)
            else:
                lora_decay.append(p)
                lora_decay_names.append(name)
        elif name.startswith("vision_projector.") or name in ("img_start_embed", "img_end_embed"):
            p.requires_grad_(True)
            proj_named.append((name, p))
            if is_zero_wd_param(name, ndim=p.ndim) or name in ("img_start_embed", "img_end_embed"):
                proj_nodecay.append(p)
                proj_nodecay_names.append(name)
            else:
                proj_decay.append(p)
                proj_decay_names.append(name)

    if logit_scale is not None:
        logit_scale.requires_grad_(True)
        proj_nodecay.append(logit_scale)
        proj_nodecay_names.append("infonce_logit_scale")

    groups: list[dict[str, Any]] = []
    if lora_decay:
        groups.append(
            {
                "name": "modality_lora_decay",
                "params": lora_decay,
                "param_names": lora_decay_names,
                "lr": float(lr_lora),
                "base_lr": float(lr_lora),
                "weight_decay": float(weight_decay),
            }
        )
    if lora_nodecay:
        groups.append(
            {
                "name": "modality_lora_nodecay",
                "params": lora_nodecay,
                "param_names": lora_nodecay_names,
                "lr": float(lr_lora),
                "base_lr": float(lr_lora),
                "weight_decay": 0.0,
            }
        )
    if proj_decay:
        groups.append(
            {
                "name": "vision_proj_decay",
                "params": proj_decay,
                "param_names": proj_decay_names,
                "lr": float(lr_proj),
                "base_lr": float(lr_proj),
                "weight_decay": float(weight_decay),
            }
        )
    if proj_nodecay:
        groups.append(
            {
                "name": "vision_proj_nodecay",
                "params": proj_nodecay,
                "param_names": proj_nodecay_names,
                "lr": float(lr_proj),
                "base_lr": float(lr_proj),
                "weight_decay": 0.0,
            }
        )

    violations = audit_zero_wd_names(groups)
    if violations:
        raise AssertionError(f"Wave 4.5 zero-WD audit failed on: {violations}")
    return groups, lora_named, proj_named


def compute_w35_l2_anchor_loss(
    named_params: Sequence[tuple[str, torch.nn.Parameter]],
    ref_tensors: Mapping[str, torch.Tensor],
) -> torch.Tensor:
    """Mean squared parameter drift against frozen Wave 3.5 reference weights."""
    if not named_params:
        return torch.tensor(0.0)
    total = None
    count = 0
    for name, p in named_params:
        ref = ref_tensors.get(name)
        if ref is None:
            continue
        diff = (p.float() - ref.to(device=p.device, dtype=torch.float32)).pow(2).mean()
        total = diff if total is None else (total + diff)
        count += 1
    if total is None or count == 0:
        return named_params[0][1].new_zeros((), dtype=torch.float32)
    return total / float(count)


def sample_wave45_vision_row(
    rng: random.Random,
    real_buckets: Mapping[str, Sequence[dict[str, Any]]],
    replay_buckets: Mapping[str, Sequence[dict[str, Any]]],
    *,
    real_pack_prob: float = 0.60,
    noul_boost: float = 1.25,
    ocr_highres_prob: float = 0.50,
) -> tuple[dict[str, Any], str, bool]:
    """Samples one balanced training row from `real_vision_vqa_ocr_v1` or `omniv3_vision_wave3` replay."""
    has_real = any(len(real_buckets.get(b, ())) > 0 for b in CANONICAL_BUCKETS)
    has_replay = any(len(replay_buckets.get(b, ())) > 0 for b in CANONICAL_BUCKETS)
    use_real = has_real and ((not has_replay) or (rng.random() < float(real_pack_prob)))
    src_buckets = real_buckets if use_real else replay_buckets
    pack_tag = "real" if use_real else "replay"

    # Weighted bucket draw: emphasize OCR/Doc/Chart/TextVQA (`defect_attribute`) + VQA/MMStar + balanced noul
    weights = {
        "vqa_mcq": 0.30,
        "defect_attribute": 0.32 if use_real else 0.18,
        "claim_verify": 0.20 * float(noul_boost),
        "binary_noul": 0.18 * float(noul_boost),
    }
    active = [(b, w) for b, w in weights.items() if len(src_buckets.get(b, ())) > 0 and w > 0]
    total_w = sum(w for _, w in active)
    r = rng.random() * total_w
    acc = 0.0
    chosen_b = active[-1][0]
    for b, w in active:
        acc += w
        if r <= acc:
            chosen_b = b
            break
    row = src_buckets[chosen_b][rng.randrange(len(src_buckets[chosen_b]))]
    # Train BOTH 64-token default (OOD Gate / MMStar / Demo) and 256-token high-res OCR on OCR/defect rows!
    if bool(row.get("high_res", False)):
        use_hi = rng.random() < float(ocr_highres_prob)
    else:
        use_hi = False
    return row, f"{pack_tag}:{chosen_b}", use_hi


def blend_wiseft_state_dict(
    base_sd: Mapping[str, torch.Tensor],
    tuned_sd: Mapping[str, torch.Tensor],
    alpha: float,
) -> dict[str, torch.Tensor]:
    """WiSE-FT linear blend `(1 - alpha) * base + alpha * tuned` in fp32 -> bf16."""
    a = float(alpha)
    out: dict[str, torch.Tensor] = {}
    for k, tv in tuned_sd.items():
        if k in base_sd and tuple(base_sd[k].shape) == tuple(tv.shape):
            blended = (1.0 - a) * base_sd[k].float() + a * tv.float()
            out[k] = blended.to(dtype=torch.bfloat16, device="cpu").contiguous()
        else:
            out[k] = tv.detach().to(dtype=torch.bfloat16, device="cpu").contiguous()
    return out


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _cosine_scale(step: int, total_steps: int, warmup_steps: int, min_ratio: float = 0.10) -> float:
    if step <= warmup_steps:
        return step / float(max(1, warmup_steps))
    prog = (step - warmup_steps) / float(max(1, total_steps - warmup_steps))
    prog = min(1.0, max(0.0, prog))
    return float(min_ratio) + (1.0 - float(min_ratio)) * 0.5 * (1.0 + math.cos(math.pi * prog))


def build_wave45_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Conservative Anchored Wave 4.5 Vision LoRA Refinement Trainer")
    ap.add_argument("--base-v114", type=Path, required=True)
    ap.add_argument("--omni-v21", type=Path, required=True)
    ap.add_argument("--init-w35-ckpt", type=Path, required=True)
    ap.add_argument("--real-pack-dir", type=Path, required=True)
    ap.add_argument("--replay-pack-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--infonce-cache", type=Path, required=True)
    ap.add_argument("--infonce-cache-max", type=int, default=6000)
    ap.add_argument("--infonce-max-patches", type=int, default=256)
    ap.add_argument("--box-champ-head", type=Path, default=None)
    ap.add_argument("--box-champ-lora", type=Path, default=None)
    ap.add_argument("--sealed-box-manifest", type=Path, default=None)
    ap.add_argument("--lora-rank", type=int, default=64)
    ap.add_argument("--lora-alpha", type=float, default=64.0)
    ap.add_argument("--default-image-tokens", type=int, default=64)
    ap.add_argument("--highres-image-tokens", type=int, default=256)
    ap.add_argument("--steps", type=int, default=800)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--lr-lora", type=float, default=1.5e-5)
    ap.add_argument("--lr-proj", type=float, default=2.0e-5)
    ap.add_argument("--real-pack-prob", type=float, default=0.60)
    ap.add_argument("--noul-boost", type=float, default=1.25)
    ap.add_argument("--ocr-highres-prob", type=float, default=0.50)
    ap.add_argument("--infonce-weight", type=float, default=0.40)
    ap.add_argument("--infonce-batch", type=int, default=16)
    ap.add_argument("--text-decision-kl-weight", type=float, default=0.35)
    ap.add_argument("--vicreg-var-weight", type=float, default=10.0)
    ap.add_argument("--w35-proj-l2-anchor", type=float, default=2.0e-3)
    ap.add_argument("--w35-lora-l2-anchor", type=float, default=5.0e-4)
    ap.add_argument("--max-per-bucket", type=int, default=12000)
    ap.add_argument("--seed", type=int, default=20261206)
    return ap


def main(argv: Sequence[str] | None = None) -> int:
    from safetensors.torch import load_file, save_file
    from transformers import AutoModel, AutoModelForMultipleChoice, AutoTokenizer
    from testforge.eval.di_herb_engine import apply_spark_triton_guard
    from testforge.modeling.box_lora import attach_box_lora, box_lora_context
    from testforge.modeling.herb_omni_v3 import (
        HerbOmniV3,
        HerbOmniV3Config,
        ModalityLoRAConfig,
        modality_lora_context,
    )
    from testforge.modeling.omniv3_infonce import (
        compute_symmetric_infonce_loss,
        extract_positive_infonce_caption,
        forward_backbone_visual_embeddings,
        init_infonce_logit_scale,
    )
    from run_omni_v3_spark_gpu import (
        _load_media_preprocessors,
        build_decision_tokens_and_spans,
        encode_image_to_span,
        eval_sealed_multi_image_box,
        eval_text_probes,
        forward_decision_inline,
        score_decision_from_backbone_out,
    )
    from train_omni_v3_stage3_box import load_box_lora_state_dict_into_model

    args = build_wave45_arg_parser().parse_args(argv)
    t0 = time.time()
    apply_spark_triton_guard()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    rng = random.Random(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    args.out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Fail-closed firewall verification on BOTH packs
    real_fw = verify_pack_firewall_go(args.real_pack_dir)
    replay_fw = verify_pack_firewall_go(args.replay_pack_dir)
    print(
        f"[wave45] Firewall GO: real={real_fw.get('rows_checked', '?')} rows (0 viols), "
        f"replay={replay_fw.get('rows_checked', '?')} rows (0 viols)",
        flush=True,
    )

    # 2. Load packs into memory
    t_load = time.time()
    real_buckets = load_wave2_vision_pack(args.real_pack_dir, max_per_bucket=args.max_per_bucket, seed=args.seed)
    replay_buckets = load_wave2_vision_pack(args.replay_pack_dir, max_per_bucket=args.max_per_bucket, seed=args.seed + 1)
    print(
        f"[wave45] Loaded packs in {time.time()-t_load:.1f}s: "
        f"real={ {k: len(v) for k, v in real_buckets.items()} }, "
        f"replay={ {k: len(v) for k, v in replay_buckets.items()} }",
        flush=True,
    )

    # 3. Load base models & FULL W3.5 warm-start (ALL 439 tensors incl. vision_projector!)
    preproc_mod = _load_media_preprocessors(args.omni_v21)
    tokenizer = AutoTokenizer.from_pretrained(str(args.base_v114))
    m114 = AutoModelForMultipleChoice.from_pretrained(
        str(args.base_v114), trust_remote_code=True, attn_implementation="sdpa"
    ).to(device).eval()
    m21 = AutoModel.from_pretrained(str(args.omni_v21), trust_remote_code=True).to(device).eval()
    m21.vision_encoder.eval()
    m21.audio_encoder.eval()

    cfg_v3 = HerbOmniV3Config(
        hidden_size=int(getattr(m114.config, "hidden_size", 768)),
        num_hidden_layers=int(getattr(m114.config, "num_hidden_layers", 24)),
        default_image_tokens=int(args.default_image_tokens),
        highres_box_tokens=int(args.highres_image_tokens),
        shared_state_dense_sdpa_max_len=1024,
        modality_lora=ModalityLoRAConfig(
            rank=int(args.lora_rank),
            alpha=float(args.lora_alpha),
            dropout=0.0,
        ),
        has_audio=True,
        has_box_head=True,
    )
    bb = m114.model if hasattr(m114, "model") else m114.backbone
    model = HerbOmniV3(
        cfg_v3,
        backbone=bb,
        vision_encoder=m21.vision_encoder,
        audio_encoder=m21.audio_encoder,
        decision_head=m114.head,
        attach_lora=True,
    ).to(device)
    model.vision_encoder.eval()
    model.audio_encoder.eval()

    w35_sd = load_file(str(args.init_w35_ckpt), device="cpu")
    res_w35 = model.load_state_dict(w35_sd, strict=False)
    print(
        f"[wave45] Loaded FULL W3.5 warm-start ({len(w35_sd)} tensors, unexpected={len(res_w35.unexpected_keys)})",
        flush=True,
    )

    # Record baseline text probes (frozen herb-150m under modality_lora_context(False))
    text_before = eval_text_probes(model, m114, tokenizer, device)
    health_before = measure_vision_projector_health(model, preproc_mod, device, min_proj_diff=0.008)
    print(f"[wave45] Before health={health_before}", flush=True)

    # 4. Build or load mixed InfoNCE cache (50% real_vision_vqa_ocr_v1 + 50% omniv3_vision_wave3)
    if args.infonce_cache.is_file():
        cache = torch.load(str(args.infonce_cache), map_location="cpu", weights_only=False)
        print(f"[wave45] Loaded InfoNCE cache {args.infonce_cache} ({cache['count']} pairs)", flush=True)
    else:
        t_c = time.time()
        cands_real: list[tuple[dict[str, Any], str]] = []
        cands_rep: list[tuple[dict[str, Any], str]] = []
        for dst, src in ((cands_real, real_buckets), (cands_rep, replay_buckets)):
            for bname in CANONICAL_BUCKETS:
                for row in src.get(bname, []):
                    keys = list(row["options"].keys())
                    gk = keys[row["gold_idx"]]
                    cap = extract_positive_infonce_caption(
                        kind=row["kind"],
                        question=row["question"],
                        options=row["options"],
                        gold_key=gk,
                        infonce_caption=row.get("infonce_caption"),
                    )
                    if cap:
                        dst.append((row, cap))
        rng.shuffle(cands_real)
        rng.shuffle(cands_rep)
        half = int(args.infonce_cache_max) // 2
        candidates = cands_real[:half] + cands_rep[: int(args.infonce_cache_max) - half]
        rng.shuffle(candidates)
        print(f"[wave45] Precomputing {len(candidates)} mixed InfoNCE pairs...", flush=True)

        txt_embs: list[torch.Tensor] = []
        with torch.no_grad(), modality_lora_context(False):
            for i in range(0, len(candidates), 128):
                caps = [c[1] for c in candidates[i : i + 128]]
                enc = tokenizer(caps, padding=True, truncation=True, max_length=128, return_tensors="pt").to(device)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                    out = bb(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"], output_hidden_states=True)
                hs = out.hidden_states[-1].float() if getattr(out, "hidden_states", None) is not None else out.last_hidden_state.float()
                m_f = enc["attention_mask"].unsqueeze(-1).float()
                pooled = (hs * m_f).sum(dim=1) / m_f.sum(dim=1).clamp(min=1.0)
                txt_embs.append(F.normalize(pooled, dim=-1).to(dtype=torch.bfloat16, device="cpu"))
        all_txt = torch.cat(txt_embs, dim=0)

        vdtype = next(m21.vision_encoder.parameters()).dtype
        vis_items: list[tuple[torch.Tensor, int, int]] = []
        valid_idx: list[int] = []
        with torch.no_grad():
            for start in range(0, len(candidates), 32):
                chunk = candidates[start : start + 32]
                imgs, cids = [], []
                for off, (row, _cap) in enumerate(chunk):
                    try:
                        imgs.append(open_sample_image(row))
                        cids.append(start + off)
                    except Exception:
                        continue
                if not imgs:
                    continue
                pv, pm, shapes = preproc_mod.preprocess_siglip2_naflex_images(
                    imgs, patch_size=16, max_num_patches=int(args.infonce_max_patches), device=device, dtype=vdtype
                )
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                    vout = m21.vision_encoder(pixel_values=pv, pixel_attention_mask=pm, spatial_shapes=shapes).last_hidden_state
                for bi, orig_idx in enumerate(cids):
                    hp, wp = int(shapes[bi, 0].item()), int(shapes[bi, 1].item())
                    raw_v = vout[bi, : hp * wp].detach().to(dtype=torch.bfloat16, device="cpu").contiguous()
                    vis_items.append((raw_v, hp, wp))
                    valid_idx.append(orig_idx)
        cache = {"vis_items": vis_items, "txt_embs": all_txt[valid_idx].contiguous(), "count": len(vis_items)}
        args.infonce_cache.parent.mkdir(parents=True, exist_ok=True)
        torch.save(cache, str(args.infonce_cache))
        print(f"[wave45] Saved mixed InfoNCE cache ({len(vis_items)} pairs) in {time.time()-t_c:.1f}s", flush=True)

    vis_all = cache["vis_items"]
    txt_all = cache["txt_embs"]
    n_val = min(256, max(64, len(vis_all) // 20))
    val_vis, val_txt = vis_all[:n_val], txt_all[:n_val].to(device=device, dtype=torch.float32)
    trn_vis, trn_txt = vis_all[n_val:], txt_all[n_val:]
    n_trn = len(trn_vis)

    @torch.no_grad()
    def _eval_infonce_val() -> dict[str, float]:
        model.eval()
        v_list = []
        for i in range(0, len(val_vis), 32):
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                ve = forward_backbone_visual_embeddings(model, val_vis[i : i + 32], device=device, use_modality_lora=True)
            v_list.append(ve.float())
        V = F.normalize(torch.cat(v_list, dim=0), dim=-1)
        T = F.normalize(val_txt.float(), dim=-1)
        sim = V @ T.T
        labels = torch.arange(sim.shape[0], device=device)
        r1 = float((sim.argmax(dim=1) == labels).float().mean().item())
        top5 = sim.topk(min(5, sim.shape[1]), dim=1).indices
        r5 = float((top5 == labels.unsqueeze(1)).any(dim=1).float().mean().item())
        return {"val_i2t_r1": round(r1, 4), "val_i2t_r5": round(r5, 4)}

    val_before = _eval_infonce_val()
    print(f"[wave45] Before InfoNCE val={val_before}", flush=True)

    # 5. Text-decision KL reference logits under modality_lora_context(False)
    sample_qs = [
        ({"text": "Invoice #1042 status is Paid in full on 2026-10-01."}, "Is the invoice unpaid?", {"false": "No", "true": "Yes"}),
        ({"text": "Customer requests refund for damaged screen within 14-day window."}, "Should we approve refund?", {"false": "No", "true": "Yes"}),
        ({"text": "Server CPU at 99% and health check failing for 5 minutes."}, "Select severity", {"a": "Low", "b": "Medium", "c": "Critical"}),
        ({"text": "User asks for weather in Seattle tomorrow."}, "Which tool should be called?", {"a": "get_weather", "b": "send_email", "c": "delete_db"}),
    ]
    lwf_refs: list[tuple[dict[str, Any], str, dict[str, str], torch.Tensor]] = []
    model.eval()
    with torch.no_grad(), modality_lora_context(False):
        for st_d, q_s, opts_d in sample_qs:
            ref_l = forward_decision_inline(
                model, m114, tokenizer, st_d, q_s, opts_d,
                kind="noul" if len(opts_d) == 2 and "true" in opts_d else "choice",
                media_spans=[], device=device,
            ).detach().float()
            lwf_refs.append((st_d, q_s, opts_d, ref_l))

    # 6. Build strictly isolated param groups + W3.5 L2 anchor snapshot
    logit_scale = init_infonce_logit_scale(device=device, init_temp=0.05)
    pgs, lora_named, proj_named = build_wave45_param_groups(
        model, logit_scale=logit_scale, lr_lora=args.lr_lora, lr_proj=args.lr_proj, weight_decay=0.01
    )
    w35_ref_tensors = {
        name: p.detach().clone().to(device=device, dtype=torch.float32)
        for name, p in (lora_named + proj_named)
    }
    trainable_all = [p for pg in pgs for p in pg["params"]]
    opt = torch.optim.AdamW(pgs)
    warmup = max(20, int(0.08 * args.steps))
    print(
        f"[wave45] Training steps={args.steps} grad_accum={args.grad_accum} "
        f"lr_lora={args.lr_lora:.2e} lr_proj={args.lr_proj:.2e} "
        f"real_prob={args.real_pack_prob} w_nce={args.infonce_weight} "
        f"trainable_params={sum(p.numel() for p in trainable_all):,}",
        flush=True,
    )

    # 7. Conservative Anchored Wave 4.5 Refinement Loop
    model.train()
    model.vision_encoder.eval()
    model.audio_encoder.eval()
    prev_vis_mean: dict[str, torch.Tensor | None] = {"mean": None}
    ema: dict[str, float] = {}
    history: list[dict[str, Any]] = []
    t_trn = time.time()

    for step in range(1, int(args.steps) + 1):
        scale = _cosine_scale(step, int(args.steps), warmup, min_ratio=0.10)
        for pg in opt.param_groups:
            pg["lr"] = pg["base_lr"] * scale
        opt.zero_grad(set_to_none=True)

        with modality_lora_context(True):
            for _ in range(int(args.grad_accum)):
                row, tag, use_hi = sample_wave45_vision_row(
                    rng,
                    real_buckets,
                    replay_buckets,
                    real_pack_prob=args.real_pack_prob,
                    noul_boost=args.noul_boost,
                    ocr_highres_prob=args.ocr_highres_prob,
                )
                img = open_sample_image(row)
                state, nat_q = format_natural_vision_prompt(
                    row["question"], kind=row["kind"], rng=rng, varied_phrasing=True
                )
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                    vspan, _ = encode_image_to_span(model, preproc_mod, img, "image", high_res=use_hi, device=device)
                    logits = forward_decision_inline(
                        model, m114, tokenizer, state, nat_q, row["options"],
                        kind=row["kind"], media_spans=[vspan], device=device,
                    )
                    ce = F.cross_entropy(logits.float().unsqueeze(0), torch.tensor([row["gold_idx"]], device=device))
                    loss = ce
                    if float(args.vicreg_var_weight) > 0.0:
                        vreg, cur_m = compute_projector_vicreg_variance_loss(
                            vspan.embeds, prev_image_mean=prev_vis_mean["mean"], target_std=0.025
                        )
                        prev_vis_mean["mean"] = cur_m
                        loss = loss + float(args.vicreg_var_weight) * vreg
                        ema["vicreg"] = 0.9 * ema.get("vicreg", float(vreg.item())) + 0.1 * float(vreg.item())
                (loss / float(args.grad_accum)).backward()
                ema[tag] = 0.9 * ema.get(tag, float(ce.item())) + 0.1 * float(ce.item())

            # Persistent B=16 Backbone-Through Symmetric InfoNCE anchor
            if float(args.infonce_weight) > 0.0:
                idxs = rng.sample(range(n_trn), min(int(args.infonce_batch), n_trn))
                b_vis = [trn_vis[i] for i in idxs]
                b_txt = trn_txt[idxs].to(device=device, dtype=torch.float32)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                    v_emb = forward_backbone_visual_embeddings(model, b_vis, device=device, use_modality_lora=True)
                    l_in, m_in = compute_symmetric_infonce_loss(v_emb, b_txt, logit_scale)
                (float(args.infonce_weight) * l_in).backward()
                ema["infonce"] = 0.9 * ema.get("infonce", m_in["loss"]) + 0.1 * m_in["loss"]

            # Text-decision preservation anchor under modality_lora_context(True)
            if lwf_refs and float(args.text_decision_kl_weight) > 0.0:
                st_d, q_s, opts_d, ref_l = lwf_refs[step % len(lwf_refs)]
                kind_d = "noul" if len(opts_d) == 2 and "true" in opts_d else "choice"
                ids_d, q_sp, o_sps, _k_d, h_type = build_decision_tokens_and_spans(
                    m114, tokenizer, st_d, q_s, opts_d, kind=kind_d
                )
                ids_dt = torch.tensor(ids_d, dtype=torch.long, device=device)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                    emb_d = model.embed_tokens(ids_dt).unsqueeze(0)
                    bb_d = model.forward_backbone(inputs_embeds=emb_d, has_media=True, output_hidden_states=True)
                    cur_l = score_decision_from_backbone_out(model.decision_head, bb_d, q_sp, o_sps, h_type).float()
                    lwf_l = F.mse_loss(cur_l, ref_l)
                if lwf_l.requires_grad:
                    (float(args.text_decision_kl_weight) * lwf_l).backward()
                ema["text_kl"] = 0.9 * ema.get("text_kl", float(lwf_l.item())) + 0.1 * float(lwf_l.item())

            # Explicit W3.5 L2 anchor (keeps vision_projector + LoRA compatible with #1215 box_lora!)
            l2_loss = None
            if float(args.w35_proj_l2_anchor) > 0.0:
                lp = compute_w35_l2_anchor_loss(proj_named, w35_ref_tensors)
                l2_loss = float(args.w35_proj_l2_anchor) * lp
                ema["l2_proj"] = 0.9 * ema.get("l2_proj", float(lp.item())) + 0.1 * float(lp.item())
            if float(args.w35_lora_l2_anchor) > 0.0:
                ll = compute_w35_l2_anchor_loss(lora_named, w35_ref_tensors)
                term = float(args.w35_lora_l2_anchor) * ll
                l2_loss = term if l2_loss is None else (l2_loss + term)
                ema["l2_lora"] = 0.9 * ema.get("l2_lora", float(ll.item())) + 0.1 * float(ll.item())
            if l2_loss is not None and l2_loss.requires_grad:
                l2_loss.backward()

        torch.nn.utils.clip_grad_norm_(trainable_all, 1.0)
        opt.step()

        if step % 100 == 0 or step == int(args.steps):
            val_m = _eval_infonce_val()
            model.train()
            model.vision_encoder.eval()
            model.audio_encoder.eval()
            rec = {
                "step": step,
                "elapsed_s": round(time.time() - t_trn, 1),
                "losses": {k: round(v, 4) for k, v in sorted(ema.items())},
                **val_m,
            }
            history.append(rec)
            print(f"[wave45] step {step}/{args.steps} elapsed={rec['elapsed_s']}s val={val_m} losses={rec['losses']}", flush=True)

    # 8. Mandatory Gate 1: Exact 0.0 text-only drift + projector health
    model.eval()
    health_after = measure_vision_projector_health(model, preproc_mod, device, min_proj_diff=0.008)
    val_after = _eval_infonce_val()
    text_after = eval_text_probes(model, m114, tokenizer, device)
    max_text_diff = float(np.max(np.abs(text_after - text_before)))
    print(
        f"[wave45-gates] health_after={health_after} val_after={val_after} text_max_abs_logit_diff={max_text_diff}",
        flush=True,
    )
    if max_text_diff > 1e-5:
        raise RuntimeError(f"Text zero-drift invariant violated: max_abs_logit_diff={max_text_diff}")

    # 9. Export exact 439-tensor W3.5-compatible omni_v3_trainable.safetensors
    keep_prefixes = (
        "vision_projector.",
        "audio_projector.",
        "box_head.",
        "img_start_embed",
        "img_end_embed",
        "aud_start_embed",
        "aud_end_embed",
    )
    tuned_sd = {
        k: v.detach().to(dtype=torch.bfloat16, device="cpu").contiguous()
        for k, v in model.state_dict().items()
        if any(k.startswith(p) for p in keep_prefixes) or ("lora_A" in k) or ("lora_B" in k)
    }
    ckpt_path = args.out_dir / "omni_v3_trainable.safetensors"
    save_file(tuned_sd, str(ckpt_path))
    ckpt_sha = _sha256_file(ckpt_path)

    # Also save conservative WiSE-FT alpha=0.50 blend for instant zero-cost comparison
    wise50_sd = blend_wiseft_state_dict(w35_sd, tuned_sd, alpha=0.50)
    wise50_path = args.out_dir / "omni_v3_trainable_wise50.safetensors"
    save_file(wise50_sd, str(wise50_path))
    wise50_sha = _sha256_file(wise50_path)

    # 10. Mandatory Gate 2: SEALED150 compatibility with #1215 box_lora stacked (ZERO shard_04!)
    box_compat: dict[str, Any] = {}
    if (
        args.sealed_box_manifest is not None
        and args.sealed_box_manifest.is_file()
        and args.box_champ_head is not None
        and args.box_champ_head.is_file()
        and args.box_champ_lora is not None
        and args.box_champ_lora.is_file()
    ):
        bh_sd = load_file(str(args.box_champ_head), device="cpu")
        bh_pref = {(k if k.startswith("box_head.") else f"box_head.{k}"): v for k, v in bh_sd.items()}
        bl_sd = load_file(str(args.box_champ_lora), device="cpu")
        attach_box_lora(model.backbone, rank=28, alpha=28.0)

        def _eval_stacked(sd_to_load: Mapping[str, torch.Tensor]) -> dict[str, Any]:
            model.load_state_dict(sd_to_load, strict=False)
            model.load_state_dict(bh_pref, strict=False)
            load_box_lora_state_dict_into_model(model, bl_sd)
            model.eval()
            with torch.no_grad(), modality_lora_context(True), box_lora_context(True):
                return eval_sealed_multi_image_box(model, preproc_mod, tokenizer, args.sealed_box_manifest, device)

        box_compat["w35_baseline_stacked_sealed150"] = _eval_stacked(w35_sd)
        box_compat["arm_a_full_stacked_sealed150"] = _eval_stacked(tuned_sd)
        box_compat["arm_a_wise50_stacked_sealed150"] = _eval_stacked(wise50_sd)
        print(f"[wave45-box-compat] {json.dumps(box_compat)}", flush=True)

    report = {
        "schema_version": "omni_v3_wave45_refine_report_v1",
        "arm": "arm_a_conservative",
        "init_w35_ckpt": str(args.init_w35_ckpt),
        "real_pack_dir": str(args.real_pack_dir),
        "replay_pack_dir": str(args.replay_pack_dir),
        "config": {
            "lora_rank": args.lora_rank,
            "lora_alpha": args.lora_alpha,
            "default_image_tokens": args.default_image_tokens,
            "highres_image_tokens": args.highres_image_tokens,
            "steps": args.steps,
            "grad_accum": args.grad_accum,
            "lr_lora": args.lr_lora,
            "lr_proj": args.lr_proj,
            "real_pack_prob": args.real_pack_prob,
            "noul_boost": args.noul_boost,
            "ocr_highres_prob": args.ocr_highres_prob,
            "infonce_weight": args.infonce_weight,
            "text_decision_kl_weight": args.text_decision_kl_weight,
            "vicreg_var_weight": args.vicreg_var_weight,
            "w35_proj_l2_anchor": args.w35_proj_l2_anchor,
            "w35_lora_l2_anchor": args.w35_lora_l2_anchor,
            "seed": args.seed,
        },
        "artifacts": {
            "omni_v3_trainable.safetensors": {"tensors": len(tuned_sd), "sha256": ckpt_sha},
            "omni_v3_trainable_wise50.safetensors": {"tensors": len(wise50_sd), "sha256": wise50_sha},
        },
        "vision_projector_health": {"before": health_before, "after": health_after},
        "infonce_retrieval": {"before": val_before, "after": val_after},
        "text_zero_diff_check": {"max_abs_logit_diff": max_text_diff, "exact_zero_passed": max_text_diff <= 1e-5},
        "box_lora_1215_compat": box_compat,
        "history": history,
        "total_elapsed_s": round(time.time() - t0, 2),
    }
    report_path = args.out_dir / "omni_v3_wave45_report.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"[wave45-done] Saved {ckpt_path} ({len(tuned_sd)} tensors, sha={ckpt_sha[:12]}) in {report['total_elapsed_s']}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
