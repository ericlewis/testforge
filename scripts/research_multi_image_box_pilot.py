#!/usr/bin/env python3
"""Pilot 2 Research Script: Multi-Image Cross-Reference `box` + SpatialBoxHead v2.5 + GUI Zoom Diagnostic.

Runs 3 experiments on DGX Spark (`bliss`) with frozen `herb-omni v2.1` BF16 backbone:
  1. Zero-shot multi-image `box` probes (a/b/c/d) on sealed `multi_image_box_sealed_v1` (150 pairs).
  2. Frozen-backbone `SpatialBoxHead v2.5` (`CrossImageBoxAdapter`) trained on 2,400 strictly
     disjoint procedural multi-image pairs (`seed=424242`), evaluated on `multi_image_box_sealed_v1`
     plus single-image chart canary bit-exact parity check.
  3. Zero-training GUI `screenspot_zs` resolution & 2-stage coarse-to-fine zoom crop diagnostic
     comparing `max_patches=512` vs `1024` vs `2stage_zoom@512`.

Archives report, adapter weights, and exact predictions JSONLs to
`~/bucket/research/multi_image_box_pilot_20261201/`.
"""
from __future__ import annotations

import torch

# CRITICAL PyTorch 2.14 Spark Fix: disable Triton JIT op overrides before any GPU forward pass
if hasattr(torch, "_native") and hasattr(torch._native, "registry"):
    torch._native.registry.deregister_op_overrides(disable_dsl_names=["triton"])

import argparse
import colorsys
import copy
import io
import json
import math
import random
import shutil
import sys
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter
from safetensors.torch import save_file as save_safetensors
from transformers import AutoModel, AutoTokenizer

# Ensure local repo `src/` is importable when invoked standalone or on Spark
_SCRIPT_DIR = Path(__file__).resolve().parent
for _cand in (_SCRIPT_DIR.parent / "src", _SCRIPT_DIR.parent):
    if (_cand / "testforge" / "modeling" / "cross_image_box.py").exists():
        if str(_cand) not in sys.path:
            sys.path.insert(0, str(_cand))
        break

from testforge.modeling.cross_image_box import (
    SpatialBoxHeadV25,
    box_iou_and_giou,
    clamp_valid_box,
    compute_cross_image_similarity_maps,
    compute_zoom_crop_window,
    extract_box_from_similarity_map,
    map_crop_box_to_full,
)


# ---------------------------------------------------------------------------
# Exact Sealed Evaluation Scorer (mirrors vp-evals `score_multi_image_box_predictions`)
# ---------------------------------------------------------------------------


def compute_box_iou_py(a: Sequence[float], b: Sequence[float]) -> float:
    top = max(float(a[0]), float(b[0]))
    left = max(float(a[1]), float(b[1]))
    bottom = min(float(a[2]), float(b[2]))
    right = min(float(a[3]), float(b[3]))
    inter = max(0.0, bottom - top) * max(0.0, right - left)
    area_a = max(0.0, float(a[2]) - float(a[0])) * max(0.0, float(a[3]) - float(a[1]))
    area_b = max(0.0, float(b[2]) - float(b[0])) * max(0.0, float(b[3]) - float(b[1]))
    union = area_a + area_b - inter
    return float(inter / union) if union > 1e-12 else 0.0


def point_in_box_py(pred: Sequence[float], gt: Sequence[float]) -> bool:
    cy = 0.5 * (float(pred[0]) + float(pred[2]))
    cx = 0.5 * (float(pred[1]) + float(pred[3]))
    return (float(gt[0]) <= cy <= float(gt[2])) and (float(gt[1]) <= cx <= float(gt[3]))


def score_multi_image_predictions(
    cases: Sequence[Mapping[str, Any]],
    predictions_by_id: Mapping[str, Mapping[str, Any]],
    *,
    absent_conf_threshold: float = 0.50,
) -> dict[str, Any]:
    ious: list[float] = []
    acc50: list[float] = []
    acc75: list[float] = []
    pt_hits: list[float] = []
    conf_errs: list[float] = []
    distractor_hits: list[float] = []
    absent_fps: list[float] = []
    by_diff: dict[str, dict[str, list[float]]] = {}

    for c in cases:
        cid = str(c["case_id"])
        pred = predictions_by_id.get(cid)
        diff = str(c.get("difficulty", "unknown"))
        if c["present"]:
            gt = c["gt_box"]
            if pred is None or not pred.get("box"):
                iou, a50, a75, pt, conf, hit_dist = 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
            else:
                pbox = pred["box"]
                conf = float(pred.get("confidence", 0.0))
                iou = compute_box_iou_py(pbox, gt)
                a50 = 1.0 if iou >= 0.50 else 0.0
                a75 = 1.0 if iou >= 0.75 else 0.0
                pt = 1.0 if point_in_box_py(pbox, gt) else 0.0
                hit_dist = (
                    1.0
                    if (
                        a50 == 0.0
                        and any(compute_box_iou_py(pbox, db) >= 0.50 for db in c.get("distractor_boxes", ()))
                    )
                    else 0.0
                )
            ious.append(iou)
            acc50.append(a50)
            acc75.append(a75)
            pt_hits.append(pt)
            conf_errs.append(abs(conf - a50))
            distractor_hits.append(hit_dist)
            grp = by_diff.setdefault(diff, {"iou": [], "acc50": [], "pt": []})
            grp["iou"].append(iou)
            grp["acc50"].append(a50)
            grp["pt"].append(pt)
        else:
            conf = float(pred.get("confidence", 0.0)) if pred is not None else 0.0
            absent_fps.append(1.0 if conf >= absent_conf_threshold else 0.0)

    def _m(xs: Sequence[float]) -> float:
        return round(float(np.mean(xs)), 4) if xs else 0.0

    return {
        "n_present": len(ious),
        "n_absent": len(absent_fps),
        "acc50": _m(acc50),
        "acc75": _m(acc75),
        "point_acc": _m(pt_hits),
        "miou": _m(ious),
        "distractor_confusion_rate": _m(distractor_hits),
        "conf_mae": _m(conf_errs),
        "absent_fp_rate": _m(absent_fps),
        "by_difficulty": {
            k: {"n": len(v["iou"]), "acc50": _m(v["acc50"]), "point_acc": _m(v["pt"]), "miou": _m(v["iou"])}
            for k, v in sorted(by_diff.items())
        },
    }


def load_sealed_manifest(manifest_path: Path) -> list[dict[str, Any]]:
    home_bucket = str(Path.home() / "bucket") + "/"
    hub_prefix = "/home/ericlewis777_gmail_com/bucket/"
    cases: list[dict[str, Any]] = []
    for line in manifest_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        row = json.loads(line)
        for key in ("scene_path", "exemplar_path"):
            p = str(row[key])
            if p.startswith(hub_prefix):
                p = home_bucket + p[len(hub_prefix) :]
            row[key] = p
        cases.append(row)
    return cases


def save_predictions_jsonl(path: Path, cases: Sequence[Mapping[str, Any]], preds_by_id: Mapping[str, Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines: list[str] = []
    for c in cases:
        cid = str(c["case_id"])
        p = preds_by_id[cid]
        lines.append(
            json.dumps(
                {
                    "case_id": cid,
                    "box": [round(float(x), 5) for x in p["box"]],
                    "confidence": round(float(p["confidence"]), 5),
                    "present": bool(c["present"]),
                    "difficulty": str(c.get("difficulty", "")),
                },
                sort_keys=True,
            )
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


# ---------------------------------------------------------------------------
# Frozen Herb-Omni v2.1 Feature Extraction Helpers
# ---------------------------------------------------------------------------


def _import_media_preprocessors(model_dir: Path):
    import importlib.util

    spec = importlib.util.spec_from_file_location("herb_media_preprocessors", str(model_dir / "media_preprocessors.py"))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@torch.inference_mode()
def extract_pair_features(
    model: Any,
    tokenizer: Any,
    preproc_mod: Any,
    scene_img: Image.Image,
    ref_img: Image.Image,
    state: str,
    question: str,
    *,
    max_patches_scene: int = 512,
    max_patches_ref: int = 128,
    include_ref_in_prefix: bool = False,
) -> dict[str, Any]:
    """Run frozen SigLIP2-NaFlex + UltraBERT once and return patch & contextual tensors."""
    dev = next(model.vision_encoder.parameters()).device
    vdtype = next(model.vision_encoder.parameters()).dtype
    bb_dtype = model.backbone.embed_tokens.weight.dtype
    p_sz = int(model.config.vision_config.get("patch_size", 16))
    s_fac = int(model.vision_projector.scale)

    # Encode scene at native aspect up to max_patches_scene
    pv_s, pm_s, ss_s = preproc_mod.preprocess_siglip2_naflex_images(
        scene_img, patch_size=p_sz, max_num_patches=max_patches_scene, device=dev, dtype=vdtype
    )
    vis_s_out = model.vision_encoder(pixel_values=pv_s, pixel_attention_mask=pm_s, spatial_shapes=ss_s).last_hidden_state
    pref_s = model.vision_projector(vis_s_out, ss_s)[0].to(dtype=bb_dtype)
    hp_s, wp_s = int(ss_s[0, 0].item()), int(ss_s[0, 1].item())
    hg_s, wg_s = (hp_s + s_fac - 1) // s_fac, (wp_s + s_fac - 1) // s_fac

    # Encode exemplar at native aspect up to max_patches_ref
    pv_r, pm_r, ss_r = preproc_mod.preprocess_siglip2_naflex_images(
        ref_img, patch_size=p_sz, max_num_patches=max_patches_ref, device=dev, dtype=vdtype
    )
    vis_r_out = model.vision_encoder(pixel_values=pv_r, pixel_attention_mask=pm_r, spatial_shapes=ss_r).last_hidden_state
    pref_r = model.vision_projector(vis_r_out, ss_r)[0].to(dtype=bb_dtype)
    hp_r, wp_r = int(ss_r[0, 0].item()), int(ss_r[0, 1].item())
    hg_r, wg_r = (hp_r + s_fac - 1) // s_fac, (wp_r + s_fac - 1) // s_fac

    start_tok = model.img_start_embed.to(device=dev, dtype=bb_dtype).squeeze(0)
    end_tok = model.img_end_embed.to(device=dev, dtype=bb_dtype).squeeze(0)

    if include_ref_in_prefix:
        prefix = torch.cat([start_tok, pref_s, end_tok, start_tok, pref_r, end_tok], dim=0)
        ref_off = 1 + int(pref_s.shape[0]) + 1 + 1
    else:
        prefix = torch.cat([start_tok, pref_s, end_tok], dim=0)
        ref_off = -1

    sep_id = model._separator_id(tokenizer)
    st_ids = model._tokenize_state(state, tokenizer=tokenizer) if (state is not None and state != "") else []
    q_ids = list(tokenizer.encode(str(question), add_special_tokens=False))
    if not q_ids:
        q_ids = [sep_id or 1]

    txt_ids: list[int] = []
    if st_ids:
        txt_ids.extend(st_ids[:256])
        if sep_id is not None:
            txt_ids.append(sep_id)
    q_s = len(txt_ids)
    txt_ids.extend(q_ids[:128])
    q_e = len(txt_ids)
    if sep_id is not None:
        txt_ids.append(sep_id)

    m_len = int(prefix.shape[0])
    txt_emb = model.backbone.embed_tokens(torch.tensor(txt_ids, dtype=torch.long, device=dev))
    embeds = torch.cat([prefix, txt_emb], dim=0).unsqueeze(0)
    seq_len = int(embeds.shape[1])
    attn_mask = torch.ones((1, seq_len), dtype=torch.bool, device=dev)
    pos_ids = torch.arange(seq_len, dtype=torch.long, device=dev).unsqueeze(0)

    last_h, _ = model._forward_backbone_captured(
        input_ids=None,
        inputs_embeds=embeds,
        attn_mask_bool=attn_mask,
        pos_ids=pos_ids,
        wanted=set(),
        has_padding=False,
        use_vision=True,
        use_audio=False,
    )

    has_glob = bool(getattr(model.config, "vision_global_prefix", False)) and int(pref_s.shape[0]) == hg_s * wg_s + 1
    vis_off = 2 if has_glob else 1
    ctx_vis = last_h[0, vis_off : vis_off + hg_s * wg_s]
    ctx_ref = last_h[0, ref_off : ref_off + hg_r * wg_r] if include_ref_in_prefix else None
    q_toks = last_h[0, m_len + q_s : m_len + q_e]
    q_raw_toks = txt_emb[q_s:q_e]

    return {
        "vis_scene": vis_s_out[0, : hp_s * wp_s].detach(),
        "hp_s": hp_s,
        "wp_s": wp_s,
        "ctx_vis": ctx_vis.detach(),
        "hg_s": hg_s,
        "wg_s": wg_s,
        "vis_ref": vis_r_out[0, : hp_r * wp_r].detach(),
        "hp_r": hp_r,
        "wp_r": wp_r,
        "ctx_ref": ctx_ref.detach() if ctx_ref is not None else None,
        "q_tokens": q_toks.detach(),
        "q_raw_tokens": q_raw_toks.detach(),
    }


@torch.inference_mode()
def forward_box_head_with_align_injection(
    box_head: nn.Module,
    vis_patches: torch.Tensor,
    hp: int,
    wp: int,
    ctx_vis: torch.Tensor,
    hg: int,
    wg: int,
    q_tokens: torch.Tensor,
    q_raw_tokens: torch.Tensor | None,
    sim_z_map: torch.Tensor,
    alpha: float = 2.0,
) -> dict[str, torch.Tensor]:
    """Zero-weight-edit SpatialBoxHead v2 forward pass injecting `alpha * S_z` into `align_logits`."""
    dev = vis_patches.device
    vp = vis_patches[: hp * wp].float()
    cv = ctx_vis[: hg * wg].float()
    qt = q_tokens.float()

    log_mag = torch.log1p(vp.norm(dim=-1, keepdim=True))
    log_mag = (log_mag - log_mag.mean(dim=0, keepdim=True)) / log_mag.std(dim=0, keepdim=True).clamp(min=1e-4)

    cv_2d = box_head.ctx_proj(cv).view(hg, wg, box_head.hidden_dim).permute(2, 0, 1).unsqueeze(0)
    cv_up = (
        F.interpolate(cv_2d, size=(hp, wp), mode="bilinear", align_corners=False)
        .squeeze(0)
        .permute(1, 2, 0)
        .reshape(hp * wp, box_head.hidden_dim)
    )

    ys = (torch.arange(hp, device=dev, dtype=torch.float32) + 0.5) / float(hp)
    xs = (torch.arange(wp, device=dev, dtype=torch.float32) + 0.5) / float(wp)
    yy, xx = torch.meshgrid(ys, xs, indexing="ij")
    coords = torch.stack([yy, xx, yy - 0.5, xx - 0.5], dim=-1).reshape(hp * wp, 4)

    f_vis = box_head.vis_proj(vp) + box_head.vis_raw_proj(vp * 0.04) + box_head.mag_proj(log_mag) + cv_up
    f = f_vis + box_head.coord_proj(coords)

    qf = box_head.q_proj(qt)
    if q_raw_tokens is not None and int(q_raw_tokens.shape[0]) == int(qt.shape[0]):
        qf = qf + box_head.q_raw_proj(q_raw_tokens.float())
    qf = qf.unsqueeze(0)
    q_pool = qf.mean(dim=1)

    va = F.normalize(box_head.align_v(f_vis), dim=-1)
    qa = F.normalize(box_head.align_q(q_pool), dim=-1)
    align_logits = ((va @ qa.T).squeeze(-1) * 10.0 + box_head.align_bias).view(hp, wp)
    align_logits = align_logits + float(alpha) * sim_z_map.to(device=dev, dtype=torch.float32)

    f_seq = f.unsqueeze(0)
    a1, _ = box_head.xattn1(box_head.xnorm1(f_seq), qf, qf, need_weights=False)
    f_seq = f_seq + a1
    f_seq = f_seq + box_head.xffn1(f_seq)

    vs_in = box_head.v_snorm(f_seq)
    sa, _ = box_head.v_sattn(vs_in, vs_in, vs_in, need_weights=False)
    f_seq = f_seq + sa
    f_seq = f_seq + box_head.v_sffn(f_seq)

    a2, _ = box_head.xattn2(box_head.xnorm2(f_seq), qf, qf, need_weights=False)
    f_seq = f_seq + a2
    f_seq = f_seq + box_head.xffn2(f_seq)

    gamma, beta = box_head.q_film(q_pool).chunk(2, dim=-1)
    f_seq = f_seq * (1.0 + 0.2 * torch.tanh(gamma).unsqueeze(1)) + 0.2 * beta.unsqueeze(1)
    f_2d = f_seq.squeeze(0).view(hp, wp, box_head.hidden_dim).permute(2, 0, 1).unsqueeze(0)
    f_2d = box_head.conv2(box_head.conv1(f_2d)).squeeze(0)

    mask_in = torch.cat([f_2d, align_logits.unsqueeze(0)], dim=0).unsqueeze(0)
    mask_logits = box_head.mask_head(mask_in).squeeze(0).squeeze(0)
    mask_prob = torch.sigmoid(mask_logits)
    f_masked = f_2d * mask_prob.unsqueeze(0)

    y_feat = torch.cat(
        [
            f_2d.mean(dim=2),
            f_2d.amax(dim=2),
            f_masked.mean(dim=2),
            mask_prob.mean(dim=1).unsqueeze(0),
            mask_prob.amax(dim=1).unsqueeze(0),
        ],
        dim=0,
    ).transpose(0, 1)
    x_feat = torch.cat(
        [
            f_2d.mean(dim=1),
            f_2d.amax(dim=1),
            f_masked.mean(dim=1),
            mask_prob.mean(dim=0).unsqueeze(0),
            mask_prob.amax(dim=0).unsqueeze(0),
        ],
        dim=0,
    ).transpose(0, 1)

    y_out = box_head.y_head(y_feat)
    x_out = box_head.x_head(x_feat)

    p_top = F.softmax(y_out[:, 0], dim=0)
    p_bot = F.softmax(y_out[:, 1], dim=0)
    p_left = F.softmax(x_out[:, 0], dim=0)
    p_right = F.softmax(x_out[:, 1], dim=0)

    dy = 0.5 / float(hp)
    dx = 0.5 / float(wp)
    top_raw = (p_top * (ys + dy * torch.tanh(y_out[:, 2]))).sum()
    bot_raw = (p_bot * (ys + dy * torch.tanh(y_out[:, 3]))).sum()
    left_raw = (p_left * (xs + dx * torch.tanh(x_out[:, 2]))).sum()
    right_raw = (p_right * (xs + dx * torch.tanh(x_out[:, 3]))).sum()

    box = clamp_valid_box(torch.stack([top_raw, left_raw, bot_raw, right_raw], dim=0))
    top, left, bottom, right = box.unbind(0)

    in_y = torch.sigmoid((ys - top) * (hp * 2.0)) * torch.sigmoid((bottom - ys) * (hp * 2.0))
    in_x = torch.sigmoid((xs - left) * (wp * 2.0)) * torch.sigmoid((right - xs) * (wp * 2.0))
    box_w = in_y[:, None] * in_x[None, :]
    box_w = box_w / box_w.sum().clamp(min=1e-6)
    region_feat = (f_2d * box_w.unsqueeze(0)).sum(dim=(1, 2))

    def _sharp(p: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        ent = -(p * p.clamp(min=1e-8).log()).sum() / max(math.log(max(2, p.numel())), 1e-6)
        return p.max(), 1.0 - ent

    s_t, e_t = _sharp(p_top)
    s_b, e_b = _sharp(p_bot)
    s_l, e_l = _sharp(p_left)
    s_r, e_r = _sharp(p_right)
    m_max = mask_prob.max()
    m_in = (mask_prob * box_w).sum()
    stats = torch.stack([s_t, e_t, s_b, e_b, s_l, e_l, s_r, e_r, m_max, m_in], dim=0)
    conf_logit = box_head.conf_head(torch.cat([region_feat, q_pool.squeeze(0), stats], dim=0)).squeeze(-1)

    return {
        "box": box,
        "conf_logit": conf_logit,
        "mask_logits": mask_logits,
        "align_logits": align_logits,
    }


# ---------------------------------------------------------------------------
# Experiment 1: Zero-Shot Multi-Image `box` Probes (150 sealed pairs)
# ---------------------------------------------------------------------------


def run_experiment_1_zeroshot(
    model: Any,
    tokenizer: Any,
    preproc_mod: Any,
    sealed_cases: Sequence[Mapping[str, Any]],
    out_dir: Path,
    *,
    max_patches_scene: int = 512,
    max_patches_ref: int = 128,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Run all 4 zero-shot probes (a/b/c/d) and return metrics + cached eval features."""
    print(f"[Exp 1] Running 4 zero-shot probes on {len(sealed_cases)} sealed pairs...", flush=True)
    dev = next(model.vision_encoder.parameters()).device

    preds_a: dict[str, dict[str, Any]] = {}
    preds_b: dict[str, dict[str, Any]] = {}
    preds_c_raw: dict[str, dict[str, Any]] = {}
    preds_c: dict[str, dict[str, Any]] = {}
    preds_d: dict[str, dict[str, Any]] = {}
    eval_cache: list[dict[str, Any]] = []

    t0 = time.perf_counter()
    for idx, c in enumerate(sealed_cases):
        cid = str(c["case_id"])
        scene_img = Image.open(c["scene_path"]).convert("RGB")
        ref_img = Image.open(c["exemplar_path"]).convert("RGB")

        # Extract single-prefix features (also cached for Exp 2 eval!)
        feat_single = extract_pair_features(
            model,
            tokenizer,
            preproc_mod,
            scene_img,
            ref_img,
            c["state"],
            c["instructions"],
            max_patches_scene=max_patches_scene,
            max_patches_ref=max_patches_ref,
            include_ref_in_prefix=False,
        )
        # Extract multi-prefix features for probes (b) and (d)
        feat_multi = extract_pair_features(
            model,
            tokenizer,
            preproc_mod,
            scene_img,
            ref_img,
            c["state"],
            c["instructions"],
            max_patches_scene=max_patches_scene,
            max_patches_ref=max_patches_ref,
            include_ref_in_prefix=True,
        )

        # Cache CPU FP16 multi-prefix features for fast Exp 2 sealed eval (both cross_ref & full_adapter)
        eval_cache.append(
            {
                "case_id": cid,
                "present": bool(c["present"]),
                "gt_box": c["gt_box"],
                "difficulty": c["difficulty"],
                "vis_scene": feat_multi["vis_scene"].to(dtype=torch.float16, device="cpu"),
                "hp_s": feat_multi["hp_s"],
                "wp_s": feat_multi["wp_s"],
                "ctx_vis": feat_multi["ctx_vis"].to(dtype=torch.float16, device="cpu"),
                "hg_s": feat_multi["hg_s"],
                "wg_s": feat_multi["wg_s"],
                "vis_ref": feat_multi["vis_ref"].to(dtype=torch.float16, device="cpu"),
                "hp_r": feat_multi["hp_r"],
                "wp_r": feat_multi["wp_r"],
                "ctx_ref": feat_multi["ctx_ref"].to(dtype=torch.float16, device="cpu"),
                "q_tokens": feat_multi["q_tokens"].to(dtype=torch.float16, device="cpu"),
                "q_raw_tokens": feat_multi["q_raw_tokens"].to(dtype=torch.float16, device="cpu"),
            }
        )

        with torch.inference_mode(), torch.autocast(device_type=dev.type, enabled=False):
            # Probe (a): Current prod single-image `box` on scene with stripped/generic text
            out_a = model.box_head.forward_single(
                feat_single["vis_scene"],
                feat_single["hp_s"],
                feat_single["wp_s"],
                feat_single["ctx_vis"],
                feat_single["hg_s"],
                feat_single["wg_s"],
                feat_single["q_tokens"],
                q_raw_tokens=feat_single["q_raw_tokens"],
            )
            preds_a[cid] = {
                "box": out_a["box"].detach().cpu().tolist(),
                "confidence": float(torch.sigmoid(out_a["conf_logit"]).detach().cpu().item()),
            }

            # Probe (b): Multi-prefix UltraBERT ([scene, exemplar]) + ctx_ref appended to q_tokens
            q_ext = torch.cat([feat_multi["q_tokens"], feat_multi["ctx_ref"]], dim=0)
            out_b = model.box_head.forward_single(
                feat_multi["vis_scene"],
                feat_multi["hp_s"],
                feat_multi["wp_s"],
                feat_multi["ctx_vis"],
                feat_multi["hg_s"],
                feat_multi["wg_s"],
                q_ext,
                q_raw_tokens=None,
            )
            preds_b[cid] = {
                "box": out_b["box"].detach().cpu().tolist(),
                "confidence": float(torch.sigmoid(out_b["conf_logit"]).detach().cpu().item()),
            }

            # Probe (c): Dense SigLIP2 Cross-Image Patch Cosine Similarity
            sim_bundle = compute_cross_image_similarity_maps(
                feat_single["vis_scene"],
                feat_single["hp_s"],
                feat_single["wp_s"],
                [(feat_single["vis_ref"], feat_single["hp_r"], feat_single["wp_r"])],
                topk=3,
            )
            # (c-raw) naive all-patch max_sim (shows border-background matching artifact)
            p_c_raw = extract_box_from_similarity_map(
                sim_bundle["sim_channels"][0],
                z_map=sim_bundle["sim_channels"][3],
                conf_sim_mid=0.55,
                conf_z_mid=3.2,
            )
            preds_c_raw[cid] = {"box": p_c_raw["box"], "confidence": p_c_raw["confidence"]}

            # (c) interior background-suppressed top-k similarity + peak/z-score confidence
            bg_map = sim_bundle["bg_suppressed_map"]
            bg_z = (bg_map - bg_map.median()) / bg_map.std(unbiased=False).clamp(min=1e-4)
            p_c = extract_box_from_similarity_map(
                bg_map,
                z_map=bg_z,
                peak_frac=0.52,
                min_rel_z=1.35,
                conf_sim_mid=0.18,
                conf_z_mid=3.6,
                pad_patches=0.45,
            )
            preds_c[cid] = {"box": p_c["box"], "confidence": p_c["confidence"]}

            # Probe (d): Hybrid (b) + (c) — inject alpha * S_z into SpatialBoxHead's align_logits
            out_d = forward_box_head_with_align_injection(
                model.box_head,
                feat_multi["vis_scene"],
                feat_multi["hp_s"],
                feat_multi["wp_s"],
                feat_multi["ctx_vis"],
                feat_multi["hg_s"],
                feat_multi["wg_s"],
                q_ext,
                None,
                bg_z.clamp(-3.0, 8.0),
                alpha=2.2,
            )
            conf_d_head = float(torch.sigmoid(out_d["conf_logit"]).detach().cpu().item())
            conf_d_hyb = float(0.45 * conf_d_head + 0.55 * p_c["confidence"])
            preds_d[cid] = {
                "box": out_d["box"].detach().cpu().tolist(),
                "confidence": round(conf_d_hyb, 4),
            }

        if (idx + 1) % 50 == 0 or (idx + 1) == len(sealed_cases):
            print(f"  [Exp 1] processed {idx + 1}/{len(sealed_cases)} ({time.perf_counter() - t0:.1f}s)", flush=True)

    results = {
        "zs_a_prod_single": score_multi_image_predictions(sealed_cases, preds_a),
        "zs_b_multiprefix": score_multi_image_predictions(sealed_cases, preds_b),
        "zs_c_siglip_raw_max": score_multi_image_predictions(sealed_cases, preds_c_raw),
        "zs_c_siglip_bg_sup": score_multi_image_predictions(sealed_cases, preds_c),
        "zs_d_hybrid_align": score_multi_image_predictions(sealed_cases, preds_d),
    }

    for name, pred_map in (
        ("preds_zs_a_prod_single.jsonl", preds_a),
        ("preds_zs_b_multiprefix.jsonl", preds_b),
        ("preds_zs_c_siglip_bg_sup.jsonl", preds_c),
        ("preds_zs_d_hybrid_align.jsonl", preds_d),
    ):
        save_predictions_jsonl(out_dir / name, sealed_cases, pred_map)

    for k, m in results.items():
        print(
            f"  [Exp 1] {k:22s} | Acc@50={m['acc50']:.3f} Acc@75={m['acc75']:.3f} "
            f"Pt={m['point_acc']:.3f} mIoU={m['miou']:.3f} DistConf={m['distractor_confusion_rate']:.3f} "
            f"ConfMAE={m['conf_mae']:.3f} AbsFP={m['absent_fp_rate']:.3f}",
            flush=True,
        )
    return results, eval_cache


# ---------------------------------------------------------------------------
# Experiment 2: Strictly Disjoint Procedural Training Generator (`seed=424242`)
# ---------------------------------------------------------------------------

_DISJOINT_STYLES = (
    "star_badge",
    "shield_crest",
    "gear_cog",
    "chevron_arrow",
    "bullseye_pill",
    "text_stamp",
    "pennant_flag",
    "hourglass_tie",
    "quadrant_tile",
    "crescent_pip",
    "stacked_bars",
    "framed_glyph",
)

_STAMP_CODES = (
    "A7", "B4", "C9", "D2", "E6", "F3", "G8", "H5", "J1", "K4",
    "M2", "N7", "P9", "Q5", "R3", "S8", "T6", "V4", "W1", "X9",
)


def _hsv_rgb(h: float, s: float, v: float) -> tuple[int, int, int]:
    r, g, b = colorsys.hsv_to_rgb(h % 1.0, max(0.0, min(1.0, s)), max(0.0, min(1.0, v)))
    return (int(round(r * 255)), int(round(g * 255)), int(round(b * 255)))


def _sample_distinct_rgb(rng: random.Random, avoid_hue: float | None = None) -> tuple[tuple[int, int, int], float]:
    for _ in range(20):
        h = rng.random()
        if avoid_hue is not None:
            dh = min(abs(h - avoid_hue), 1.0 - abs(h - avoid_hue))
            if dh < 0.16:
                continue
        s = rng.uniform(0.55, 0.92)
        v = rng.uniform(0.45, 0.90)
        return _hsv_rgb(h, s, v), h
    h = ((avoid_hue or 0.0) + 0.42) % 1.0
    return _hsv_rgb(h, 0.78, 0.78), h


def _make_textured_background(rng: random.Random, w: int, h: int) -> Image.Image:
    mode = rng.choice(["gradient", "grid", "dots", "bands", "matte_noise"])
    base_h = rng.random()
    dark_bg = rng.random() < 0.22
    if dark_bg:
        c0 = np.array(_hsv_rgb(base_h, rng.uniform(0.05, 0.20), rng.uniform(0.18, 0.34)), dtype=np.float32)
        c1 = np.array(_hsv_rgb(base_h + 0.05, rng.uniform(0.05, 0.22), rng.uniform(0.24, 0.40)), dtype=np.float32)
    else:
        c0 = np.array(_hsv_rgb(base_h, rng.uniform(0.02, 0.14), rng.uniform(0.78, 0.95)), dtype=np.float32)
        c1 = np.array(_hsv_rgb(base_h + 0.04, rng.uniform(0.02, 0.16), rng.uniform(0.72, 0.92)), dtype=np.float32)

    if mode == "gradient":
        t = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None, None]
        arr = c0[None, None, :] * (1.0 - t) + c1[None, None, :] * t
        arr = np.broadcast_to(arr, (h, w, 3)).copy()
    else:
        arr = np.broadcast_to(c0[None, None, :], (h, w, 3)).copy()

    # Subtle sensor noise
    noise = np.random.default_rng(rng.randrange(1 << 30)).normal(0.0, rng.uniform(1.5, 5.0), size=(h, w, 3))
    arr = np.clip(arr + noise, 0, 255).astype(np.uint8)
    img = Image.fromarray(arr, mode="RGB")
    draw = ImageDraw.Draw(img)

    line_col = tuple(int(max(0, min(255, v))) for v in (c0 * (1.25 if dark_bg else 0.84)))
    if mode == "grid":
        step = rng.randint(28, 56)
        for x in range(step, w, step):
            draw.line([(x, 0), (x, h)], fill=line_col, width=1)
        for y in range(step, h, step):
            draw.line([(0, y), (w, y)], fill=line_col, width=1)
    elif mode == "dots":
        step = rng.randint(24, 44)
        for y in range(step // 2, h, step):
            for x in range(step // 2, w, step):
                draw.ellipse([x - 2, y - 2, x + 2, y + 2], fill=line_col)
    elif mode == "bands":
        nb = rng.randint(3, 6)
        bh = max(1, h // nb)
        for b in range(nb):
            if b % 2 == 1:
                draw.rectangle([0, b * bh, w, min(h, (b + 1) * bh)], fill=line_col)
    return img


def _render_disjoint_token(
    size: int,
    style: str,
    fg: tuple[int, int, int],
    acc: tuple[int, int, int],
    third: tuple[int, int, int],
    card_bg: tuple[int, int, int] | None,
    code_text: str,
    variant: int,
) -> Image.Image:
    """Render a high-res procedural icon/badge/sticker on an RGBA patch (disjoint from sealed bench)."""
    s = max(48, int(size))
    im = Image.new("RGBA", (s, s), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    pad = max(4, s // 10)
    cx, cy = s / 2.0, s / 2.0

    if card_bg is not None:
        r = max(4, s // 7)
        outline = tuple(max(0, c - 45) for c in card_bg) + (255,)
        d.rounded_rectangle([2, 2, s - 3, s - 3], radius=r, fill=card_bg + (255,), outline=outline, width=max(2, s // 40))

    x0, y0, x1, y1 = pad, pad, s - pad, s - pad
    rx, ry = (x1 - x0) / 2.0, (y1 - y0) / 2.0
    fg_a, acc_a, th_a = fg + (255,), acc + (255,), third + (255,)

    if style == "star_badge":
        n_pts = 5 + (variant % 3)
        pts = []
        for k in range(n_pts * 2):
            ang = math.radians(-90 + k * 180.0 / n_pts)
            rad = rx if k % 2 == 0 else rx * 0.45
            pts.append((cx + rad * math.cos(ang), cy + rad * math.sin(ang)))
        d.polygon(pts, fill=fg_a, outline=acc_a)
        cr = max(3, int(rx * 0.26))
        d.ellipse([cx - cr, cy - cr, cx + cr, cy + cr], fill=acc_a)

    elif style == "shield_crest":
        pts = [
            (x0 + rx * 0.1, y0),
            (x1 - rx * 0.1, y0),
            (x1, y0 + ry * 0.9),
            (cx, y1),
            (x0, y0 + ry * 0.9),
        ]
        d.polygon(pts, fill=fg_a, outline=acc_a)
        if variant % 2 == 0:
            d.polygon([(cx, y0 + 2), (x1 - rx * 0.15, y0 + 2), (x1 - 2, y0 + ry * 0.85), (cx, y1 - 3)], fill=acc_a)
        else:
            d.rectangle([cx - rx * 0.18, y0 + 4, cx + rx * 0.18, y1 - 6], fill=acc_a)

    elif style == "gear_cog":
        n_teeth = 8
        pts = []
        for k in range(n_teeth * 2):
            ang = math.radians(k * 360.0 / (n_teeth * 2))
            rad = rx if k % 2 == 0 else rx * 0.72
            pts.append((cx + rad * math.cos(ang), cy + rad * math.sin(ang)))
        d.polygon(pts, fill=fg_a, outline=acc_a)
        ir = rx * 0.36
        d.ellipse([cx - ir, cy - ir, cx + ir, cy + ir], fill=acc_a, outline=th_a, width=2)

    elif style == "chevron_arrow":
        direction = variant % 4
        if direction == 0:
            pts = [(cx, y0), (x1, cy), (cx + rx * 0.35, cy), (cx + rx * 0.35, y1), (cx - rx * 0.35, y1), (cx - rx * 0.35, cy), (x0, cy)]
        elif direction == 1:
            pts = [(x1, cy), (cx, y1), (cx, cy + ry * 0.35), (x0, cy + ry * 0.35), (x0, cy - ry * 0.35), (cx, cy - ry * 0.35), (cx, y0)]
        elif direction == 2:
            pts = [(cx, y1), (x0, cy), (cx - rx * 0.35, cy), (cx - rx * 0.35, y0), (cx + rx * 0.35, y0), (cx + rx * 0.35, cy), (x1, cy)]
        else:
            pts = [(x0, cy), (cx, y0), (cx, cy - ry * 0.35), (x1, cy - ry * 0.35), (x1, cy + ry * 0.35), (cx, cy + ry * 0.35), (cx, y1)]
        d.polygon(pts, fill=fg_a, outline=acc_a)
        d.ellipse([cx - rx * 0.16, cy - ry * 0.16, cx + rx * 0.16, cy + ry * 0.16], fill=th_a)

    elif style == "bullseye_pill":
        d.rounded_rectangle([x0, y0 + ry * 0.2, x1, y1 - ry * 0.2], radius=int(ry * 0.6), fill=fg_a, outline=acc_a, width=3)
        d.ellipse([cx - rx * 0.42, cy - ry * 0.42, cx + rx * 0.42, cy + ry * 0.42], fill=acc_a)
        d.ellipse([cx - rx * 0.18, cy - ry * 0.18, cx + rx * 0.18, cy + ry * 0.18], fill=th_a)

    elif style == "text_stamp":
        d.rounded_rectangle([x0, y0 + ry * 0.12, x1, y1 - ry * 0.12], radius=max(4, s // 8), fill=fg_a, outline=acc_a, width=3)
        d.rectangle([x0 + 4, y0 + ry * 0.28, x1 - 4, y0 + ry * 0.44], fill=acc_a)
        # Crisp bitmap label centered
        d.text((cx - 8, cy - 2), code_text, fill=(255, 255, 255, 255))

    elif style == "pennant_flag":
        d.rectangle([x0 + rx * 0.12, y0, x0 + rx * 0.28, y1], fill=acc_a)
        d.polygon([(x0 + rx * 0.28, y0 + 2), (x1, y0 + ry * 0.55), (x0 + rx * 0.28, y0 + ry * 1.15)], fill=fg_a, outline=th_a)
        d.ellipse([x0 + rx * 0.08, y0 - 2, x0 + rx * 0.32, y0 + rx * 0.22], fill=th_a)

    elif style == "hourglass_tie":
        d.polygon([(x0, y0), (x1, y0), (cx, cy)], fill=fg_a, outline=acc_a)
        d.polygon([(x0, y1), (x1, y1), (cx, cy)], fill=acc_a, outline=fg_a)
        d.ellipse([cx - rx * 0.22, cy - ry * 0.22, cx + rx * 0.22, cy + ry * 0.22], fill=th_a)

    elif style == "quadrant_tile":
        d.rectangle([x0, y0, cx, cy], fill=fg_a)
        d.rectangle([cx, y0, x1, cy], fill=acc_a)
        d.rectangle([x0, cy, cx, y1], fill=th_a)
        d.rectangle([cx, cy, x1, y1], fill=fg_a)
        d.rectangle([x0, y0, x1, y1], outline=(40, 40, 45, 255), width=2)

    elif style == "crescent_pip":
        d.ellipse([x0, y0, x1, y1], fill=fg_a)
        cut_bg = (card_bg + (255,)) if card_bg is not None else (235, 235, 235, 255)
        d.ellipse([x0 + rx * 0.55, y0 + ry * 0.1, x1 + rx * 0.2, y1 - ry * 0.1], fill=cut_bg)
        d.ellipse([cx + rx * 0.25, cy - ry * 0.25, cx + rx * 0.72, cy + ry * 0.22], fill=acc_a)

    elif style == "stacked_bars":
        bh = max(4, int((y1 - y0) / 4.2))
        d.rounded_rectangle([x0, y0, x1 - rx * 0.3, y0 + bh], radius=3, fill=fg_a)
        d.rounded_rectangle([x0 + rx * 0.15, cy - bh // 2, x1, cy + bh // 2], radius=3, fill=acc_a)
        d.rounded_rectangle([x0, y1 - bh, x1 - rx * 0.15, y1], radius=3, fill=th_a)

    else:  # framed_glyph
        d.rectangle([x0, y0, x1, y1], fill=fg_a, outline=acc_a, width=max(3, s // 16))
        d.polygon([(cx, y0 + ry * 0.3), (x1 - rx * 0.3, y1 - ry * 0.3), (x0 + rx * 0.3, y1 - ry * 0.3)], fill=th_a)
        d.rectangle([x0 + 4, y0 + 4, x0 + rx * 0.45, y0 + ry * 0.45], fill=acc_a)

    return im


def _apply_jitter(im: Image.Image, rng: random.Random, *, allow_rot: bool = True) -> Image.Image:
    out = im
    if allow_rot and rng.random() < 0.35:
        ang = rng.uniform(-11.0, 11.0)
        out = out.rotate(ang, resample=Image.Resampling.BILINEAR, expand=False)
    if rng.random() < 0.45:
        rgb = out.convert("RGB")
        alpha = out.split()[-1] if out.mode == "RGBA" else None
        rgb = ImageEnhance.Brightness(rgb).enhance(rng.uniform(0.88, 1.12))
        rgb = ImageEnhance.Contrast(rgb).enhance(rng.uniform(0.88, 1.14))
        if alpha is not None:
            rgb.putalpha(alpha)
        out = rgb
    return out


def _boxes_overlap_px(a: tuple[int, int, int, int], b: tuple[int, int, int, int], margin: int = 8) -> bool:
    return not (a[2] + margin <= b[0] or b[2] + margin <= a[0] or a[3] + margin <= b[1] or b[3] + margin <= a[1])


def generate_disjoint_training_pair(rng: random.Random) -> dict[str, Any]:
    """Generate one strictly disjoint synthetic multi-image exemplar-in-scene training pair."""
    is_present = rng.random() >= 0.20  # 80% present, 20% absent negatives
    w, h = rng.choice([(480, 360), (512, 512), (640, 480), (600, 400), (700, 460), (448, 448)])
    scene = _make_textured_background(rng, w, h)

    # Pick target identity
    t_style = rng.choice(_DISJOINT_STYLES)
    t_fg, t_fg_h = _sample_distinct_rgb(rng)
    t_acc, t_acc_h = _sample_distinct_rgb(rng, avoid_hue=t_fg_h)
    t_third, _ = _sample_distinct_rgb(rng, avoid_hue=t_acc_h)
    use_card = rng.random() < 0.65
    card_tone = rng.randint(234, 252)
    t_card = (card_tone, card_tone - rng.randint(0, 6), card_tone - rng.randint(0, 10)) if use_card else None
    t_code = rng.choice(_STAMP_CODES)
    t_var = rng.randrange(4)

    # Render exemplar on varied independent canvas with jitter
    ex_sz = rng.choice([112, 128, 144, 160, 192, 216])
    ex_bg_val = rng.randint(215, 250)
    exemplar = Image.new("RGB", (ex_sz, ex_sz), (ex_bg_val, ex_bg_val - rng.randint(0, 5), ex_bg_val - rng.randint(0, 8)))
    ex_pad = int(ex_sz * rng.uniform(0.05, 0.14))
    ex_tok_sz = max(48, ex_sz - 2 * ex_pad)
    ex_tok = _render_disjoint_token(ex_tok_sz, t_style, t_fg, t_acc, t_third, t_card, t_code, t_var)
    ex_tok = _apply_jitter(ex_tok, rng, allow_rot=False)
    exemplar.paste(ex_tok, (ex_pad, ex_pad), ex_tok)

    # Choose scale regime (35% small-scale, 35% medium, 30% standard)
    regime = rng.choices(["small", "medium", "large"], weights=[0.35, 0.35, 0.30])[0]
    if regime == "small":
        obj_min, obj_max = 38, 64
        n_dist = rng.randint(6, 10)
    elif regime == "medium":
        obj_min, obj_max = 60, 88
        n_dist = rng.randint(5, 8)
    else:
        obj_min, obj_max = 82, 118
        n_dist = rng.randint(4, 7)

    placed: list[tuple[int, int, int, int]] = []

    def _place_rect() -> tuple[int, int, int, int] | None:
        for _ in range(80):
            ow = rng.randint(obj_min, obj_max)
            oh = int(ow * rng.uniform(0.84, 1.18))
            x0 = rng.randint(12, max(13, w - ow - 12))
            y0 = rng.randint(12, max(13, h - oh - 12))
            cand = (x0, y0, x0 + ow, y0 + oh)
            if all(not _boxes_overlap_px(cand, p, margin=8) for p in placed):
                placed.append(cand)
                return cand
        return None

    gt_box: list[float] | None = None
    if is_present:
        t_rect = _place_rect()
        if t_rect is not None:
            tw, th = t_rect[2] - t_rect[0], t_rect[3] - t_rect[1]
            sc_tok = _render_disjoint_token(max(tw, th), t_style, t_fg, t_acc, t_third, t_card, t_code, t_var)
            sc_tok = _apply_jitter(sc_tok, rng, allow_rot=True)
            sc_tok = sc_tok.resize((tw, th), resample=Image.Resampling.BILINEAR)
            scene.paste(sc_tok, (t_rect[0], t_rect[1]), sc_tok)
            gt_box = [t_rect[1] / h, t_rect[0] / w, t_rect[3] / h, t_rect[2] / w]
        else:
            is_present = False

    # Place rich mix of hard distractors (especially color-swaps, same-shape, same-color!)
    other_styles = [s for s in _DISJOINT_STYLES if s != t_style]
    for d_i in range(n_dist):
        d_rect = _place_rect()
        if d_rect is None:
            break
        dw, dh = d_rect[2] - d_rect[0], d_rect[3] - d_rect[1]
        dtype = d_i % 4
        if dtype == 0:
            # Same shape, different primary color (hard distractor)
            d_style = t_style
            d_fg, d_fg_h = _sample_distinct_rgb(rng, avoid_hue=t_fg_h)
            d_acc = t_acc
            d_third = t_third
            d_code = rng.choice([c for c in _STAMP_CODES if c != t_code])
            d_var = t_var
        elif dtype == 1:
            # Swapped primary & accent colors!
            d_style = t_style if rng.random() < 0.7 else rng.choice(other_styles)
            d_fg, d_acc, d_third = t_acc, t_fg, t_third
            d_code = rng.choice([c for c in _STAMP_CODES if c != t_code])
            d_var = (t_var + 1) % 4 if d_style == t_style and d_style in ("chevron_arrow", "star_badge") else t_var
        elif dtype == 2:
            # Same primary color, different shape
            d_style = rng.choice(other_styles)
            d_fg, d_acc = t_fg, t_acc
            d_third, _ = _sample_distinct_rgb(rng)
            d_code = t_code
            d_var = rng.randrange(4)
        else:
            # Completely unrelated distractor
            d_style = rng.choice(other_styles)
            d_fg, d_h = _sample_distinct_rgb(rng, avoid_hue=t_fg_h)
            d_acc, _ = _sample_distinct_rgb(rng, avoid_hue=d_h)
            d_third, _ = _sample_distinct_rgb(rng)
            d_code = rng.choice([c for c in _STAMP_CODES if c != t_code])
            d_var = rng.randrange(4)

        d_tok = _render_disjoint_token(max(dw, dh), d_style, d_fg, d_acc, d_third, t_card, d_code, d_var)
        d_tok = _apply_jitter(d_tok, rng, allow_rot=True)
        d_tok = d_tok.resize((dw, dh), resample=Image.Resampling.BILINEAR)
        scene.paste(d_tok, (d_rect[0], d_rect[1]), d_tok)

    if rng.random() < 0.15:
        scene = scene.filter(ImageFilter.GaussianBlur(radius=rng.uniform(0.3, 0.8)))

    return {
        "scene": scene,
        "exemplar": exemplar,
        "present": is_present,
        "gt_box": gt_box,
        "state": "<scene_image>",
        "instructions": "Locate the item matching <ref_exemplar> inside <scene_image>.",
    }


def _make_gt_mask_and_edge_targets(
    gt_box: Sequence[float], hp: int, wp: int, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    t, l, b, r = [float(x) for x in gt_box]
    ys = (torch.arange(hp, device=device, dtype=torch.float32) + 0.5) / float(hp)
    xs = (torch.arange(wp, device=device, dtype=torch.float32) + 0.5) / float(wp)
    yy, xx = torch.meshgrid(ys, xs, indexing="ij")

    # Patch belongs to foreground if patch center falls inside [t, b] x [l, r] (or nearest patch if tiny)
    mask = ((yy >= t) & (yy <= b) & (xx >= l) & (xx <= r)).float()
    if float(mask.sum().item()) < 1.0:
        cy = int(max(0, min(hp - 1, round(0.5 * (t + b) * hp - 0.5))))
        cx = int(max(0, min(wp - 1, round(0.5 * (l + r) * wp - 0.5))))
        mask[cy, cx] = 1.0

    sig_y = max(0.8 / float(hp), 0.03)
    sig_x = max(0.8 / float(wp), 0.03)

    def _soft_1d(grid: torch.Tensor, target_val: float, sig: float) -> torch.Tensor:
        logits = -0.5 * ((grid - target_val) / sig) ** 2
        return F.softmax(logits, dim=0)

    return (
        mask,
        _soft_1d(ys, t, sig_y),
        _soft_1d(ys, b, sig_y),
        _soft_1d(xs, l, sig_x),
        _soft_1d(xs, r, sig_x),
    )


def _compute_adapter_sample_loss(
    out: Mapping[str, torch.Tensor],
    present: bool,
    gt_box: Sequence[float] | None,
    hp: int,
    wp: int,
    *,
    step: int,
) -> tuple[torch.Tensor, dict[str, float]]:
    dev = out["box"].device
    mask_logits = out["mask_logits"]
    align_logits = out["align_logits"]
    conf_logit = out["conf_logit"]

    if not present or gt_box is None:
        zeros = torch.zeros((hp, wp), device=dev, dtype=torch.float32)
        loss_mask = F.binary_cross_entropy_with_logits(mask_logits, zeros)
        loss_align = F.binary_cross_entropy_with_logits(align_logits, zeros)
        loss_conf = F.binary_cross_entropy_with_logits(conf_logit, torch.tensor(0.0, device=dev))
        total = 1.6 * loss_mask + 0.5 * loss_align + 2.2 * loss_conf
        return total, {"loss": float(total.item()), "iou": 0.0}

    gt_t = torch.tensor(gt_box, device=dev, dtype=torch.float32)
    gt_mask, tgt_top, tgt_bot, tgt_left, tgt_right = _make_gt_mask_and_edge_targets(gt_box, hp, wp, dev)

    # Box L1 + GIoU loss
    box = out["box"]
    iou, giou = box_iou_and_giou(box.unsqueeze(0), gt_t.unsqueeze(0))
    iou_s = iou.squeeze(0)
    giou_s = giou.squeeze(0)
    loss_box = 2.5 * F.smooth_l1_loss(box, gt_t, beta=0.05) + 2.2 * (1.0 - giou_s)

    # Edge distribution soft-CE loss
    loss_edge = 0.5 * (
        -(tgt_top * F.log_softmax(out["y_top_logits"], dim=0)).sum()
        - (tgt_bot * F.log_softmax(out["y_bot_logits"], dim=0)).sum()
        - (tgt_left * F.log_softmax(out["x_left_logits"], dim=0)).sum()
        - (tgt_right * F.log_softmax(out["x_right_logits"], dim=0)).sum()
    )

    # 2D Mask BCE + Dice loss
    pos_w = torch.tensor(4.0, device=dev, dtype=torch.float32)
    loss_mask_bce = F.binary_cross_entropy_with_logits(mask_logits, gt_mask, pos_weight=pos_w)
    m_prob = torch.sigmoid(mask_logits)
    dice_inter = (m_prob * gt_mask).sum()
    loss_dice = 1.0 - (2.0 * dice_inter + 1.0) / (m_prob.sum() + gt_mask.sum() + 1.0)

    # Auxiliary dense alignment + optional learned metric margin loss
    loss_align = F.binary_cross_entropy_with_logits(align_logits, gt_mask, pos_weight=pos_w)
    if "learned_sim_channels" in out:
        l_max = out["learned_sim_channels"][0]
        fg_bool = gt_mask > 0.5
        bg_bool = ~fg_bool
        if bool(fg_bool.any().item()) and bool(bg_bool.any().item()):
            fg_sim = l_max[fg_bool].mean()
            bg_hard = l_max[bg_bool].topk(min(8, int(bg_bool.sum().item()))).values.mean()
            loss_metric = F.relu(0.28 - (fg_sim - bg_hard))
        else:
            loss_metric = torch.tensor(0.0, device=dev)
    else:
        loss_metric = torch.tensor(0.0, device=dev)

    # Confidence calibration target: align directly with P(present AND IoU >= 0.50)
    if step < 60:
        conf_target = torch.tensor(1.0, device=dev)
    else:
        conf_target = (iou_s.detach() >= 0.50).float()
    loss_conf = F.binary_cross_entropy_with_logits(conf_logit, conf_target)

    total = loss_box + loss_edge + 1.5 * loss_mask_bce + 1.0 * loss_dice + 0.6 * loss_align + 0.8 * loss_metric + 1.3 * loss_conf
    return total, {"loss": float(total.item()), "iou": float(iou_s.detach().item())}


def _evaluate_v25_cache(
    v25: SpatialBoxHeadV25,
    cases: Sequence[Mapping[str, Any]],
    cache: Sequence[Mapping[str, Any]],
    device: torch.device,
    *,
    mode: str,
) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    v25.eval()
    preds: dict[str, dict[str, Any]] = {}
    with torch.inference_mode(), torch.autocast(device_type=device.type, enabled=False):
        for item in cache:
            cid = str(item["case_id"])
            out = v25.forward_single(
                item["vis_scene"].to(device=device, dtype=torch.float32),
                int(item["hp_s"]),
                int(item["wp_s"]),
                item["ctx_vis"].to(device=device, dtype=torch.float32),
                int(item["hg_s"]),
                int(item["wg_s"]),
                item["q_tokens"].to(device=device, dtype=torch.float32),
                q_raw_tokens=item["q_raw_tokens"].to(device=device, dtype=torch.float32),
                ref_vis_patches=[
                    (
                        item["vis_ref"].to(device=device, dtype=torch.float32),
                        int(item["hp_r"]),
                        int(item["wp_r"]),
                    )
                ],
                ref_ctx_vis=item["ctx_ref"].to(device=device, dtype=torch.float32),
                mode=mode,
            )
            preds[cid] = {
                "box": out["box"].detach().cpu().tolist(),
                "confidence": float(torch.sigmoid(out["conf_logit"]).detach().cpu().item()),
            }
    return score_multi_image_predictions(cases, preds), preds


def run_single_image_chart_canary_parity(
    model: Any,
    tokenizer: Any,
    preproc_mod: Any,
    v25: SpatialBoxHeadV25,
    *,
    n_samples: int = 20,
    seed: int = 77701,
) -> dict[str, Any]:
    """Verify bit-exact 0.0 single-image regression when ref_vis_patches=None on a 20-chart canary."""
    rng = random.Random(seed)
    dev = next(model.vision_encoder.parameters()).device
    v25.eval()

    bar_colors = [
        ("red", (215, 65, 55)),
        ("blue", (50, 115, 200)),
        ("green", (45, 160, 95)),
        ("orange", (235, 145, 40)),
        ("purple", (145, 80, 185)),
    ]
    labels = ["Q1", "Q2", "Q3", "Q4", "Q5"]

    max_box_diff = 0.0
    max_conf_diff = 0.0
    ious: list[float] = []
    acc50: list[float] = []
    pt_hits: list[float] = []

    for i in range(n_samples):
        w, h = 512, 384
        img = Image.new("RGB", (w, h), (250, 250, 248))
        d = ImageDraw.Draw(img)
        d.line([(56, 40), (56, h - 52), (w - 30, h - 52)], fill=(60, 60, 65), width=3)

        vals = [rng.randint(40, 250) for _ in range(5)]
        # Make sure tallest bar is clearly unique
        tall_i = i % 5
        vals[tall_i] = max(vals) + 35
        vals[tall_i] = min(265, vals[tall_i])
        perm_colors = list(bar_colors)
        rng.shuffle(perm_colors)

        bar_boxes: list[list[float]] = []
        base_y = h - 52
        for j in range(5):
            bx0 = 80 + j * 80
            bx1 = bx0 + 48
            by0 = base_y - vals[j]
            d.rectangle([bx0, by0, bx1, base_y], fill=perm_colors[j][1], outline=(40, 40, 40), width=2)
            d.text((bx0 + 14, base_y + 10), labels[j], fill=(30, 30, 35))
            bar_boxes.append([by0 / h, bx0 / w, base_y / h, bx1 / w])

        if i % 2 == 0:
            q = "Locate the tallest bar in the chart."
            gt = bar_boxes[tall_i]
        else:
            pick = (i // 2) % 5
            q = f"Locate the {perm_colors[pick][0]} bar in the chart."
            gt = bar_boxes[pick]

        feat = extract_pair_features(
            model,
            tokenizer,
            preproc_mod,
            img,
            img,
            "",
            q,
            max_patches_scene=512,
            max_patches_ref=64,
            include_ref_in_prefix=False,
        )
        with torch.inference_mode(), torch.autocast(device_type=dev.type, enabled=False):
            o_base = model.box_head.forward_single(
                feat["vis_scene"],
                feat["hp_s"],
                feat["wp_s"],
                feat["ctx_vis"],
                feat["hg_s"],
                feat["wg_s"],
                feat["q_tokens"],
                q_raw_tokens=feat["q_raw_tokens"],
            )
            o_v25 = v25.forward_single(
                feat["vis_scene"],
                feat["hp_s"],
                feat["wp_s"],
                feat["ctx_vis"],
                feat["hg_s"],
                feat["wg_s"],
                feat["q_tokens"],
                q_raw_tokens=feat["q_raw_tokens"],
                ref_vis_patches=None,
            )
            b_diff = float((o_base["box"] - o_v25["box"]).abs().max().item())
            c_diff = float((torch.sigmoid(o_base["conf_logit"]) - torch.sigmoid(o_v25["conf_logit"])).abs().item())
            max_box_diff = max(max_box_diff, b_diff)
            max_conf_diff = max(max_conf_diff, c_diff)

            pbox = o_v25["box"].detach().cpu().tolist()
            iou = compute_box_iou_py(pbox, gt)
            ious.append(iou)
            acc50.append(1.0 if iou >= 0.50 else 0.0)
            pt_hits.append(1.0 if point_in_box_py(pbox, gt) else 0.0)

    return {
        "n_charts": n_samples,
        "max_abs_box_diff_vs_v2": max_box_diff,
        "max_abs_conf_diff_vs_v2": max_conf_diff,
        "exact_zero_regression": bool(max_box_diff == 0.0 and max_conf_diff == 0.0),
        "canary_acc50": round(float(np.mean(acc50)), 4),
        "canary_point_acc": round(float(np.mean(pt_hits)), 4),
        "canary_miou": round(float(np.mean(ious)), 4),
    }


def _train_v25_arm(
    v25: SpatialBoxHeadV25,
    mode: str,
    train_cache: Sequence[Mapping[str, Any]],
    val_cases: Sequence[Mapping[str, Any]],
    val_cache: Sequence[Mapping[str, Any]],
    device: torch.device,
    *,
    steps: int,
    batch_size: int,
    lr: float,
    seed: int,
) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    """Train either `cross_ref` (exact Rust spec) or `full_adapter` arm on cached frozen features."""
    submod = v25.cross_ref if mode == "cross_ref" else v25.adapter
    trainable_params = [p for p in submod.parameters() if p.requires_grad]
    n_trainable = sum(p.numel() for p in trainable_params)
    print(f"[Exp 2:{mode}] Trainable params: {n_trainable:,} (base_head & backbones 100% frozen)", flush=True)

    optimizer = torch.optim.AdamW(trainable_params, lr=lr, weight_decay=1e-2)
    warmup_steps = min(40, max(10, steps // 12))

    def _lr_scale(st: int) -> float:
        if st < warmup_steps:
            return float(st + 1) / float(max(1, warmup_steps))
        prog = float(st - warmup_steps) / float(max(1, steps - warmup_steps))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, _lr_scale)

    best_val_score = -1.0
    best_state: dict[str, torch.Tensor] | None = None
    best_step = 0
    train_log: list[dict[str, Any]] = []
    train_rng = random.Random(seed + (1337 if mode == "cross_ref" else 2337))

    t_train0 = time.perf_counter()
    for step in range(1, steps + 1):
        submod.train()
        optimizer.zero_grad(set_to_none=True)
        batch_indices = [train_rng.randrange(len(train_cache)) for _ in range(batch_size)]

        batch_loss = torch.tensor(0.0, device=device)
        ious_b: list[float] = []
        with torch.autocast(device_type=device.type, enabled=False):
            for bi in batch_indices:
                item = train_cache[bi]
                out = v25.forward_single(
                    item["vis_scene"].to(device=device, dtype=torch.float32),
                    int(item["hp_s"]),
                    int(item["wp_s"]),
                    item["ctx_vis"].to(device=device, dtype=torch.float32),
                    int(item["hg_s"]),
                    int(item["wg_s"]),
                    item["q_tokens"].to(device=device, dtype=torch.float32),
                    q_raw_tokens=item["q_raw_tokens"].to(device=device, dtype=torch.float32),
                    ref_vis_patches=[
                        (
                            item["vis_ref"].to(device=device, dtype=torch.float32),
                            int(item["hp_r"]),
                            int(item["wp_r"]),
                        )
                    ],
                    ref_ctx_vis=item["ctx_ref"].to(device=device, dtype=torch.float32),
                    mode=mode,
                )
                sample_loss, info = _compute_adapter_sample_loss(
                    out,
                    bool(item["present"]),
                    item["gt_box"],
                    int(item["hp_s"]),
                    int(item["wp_s"]),
                    step=step,
                )
                batch_loss = batch_loss + sample_loss / float(batch_size)
                if item["present"]:
                    ious_b.append(info["iou"])

        batch_loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
        optimizer.step()
        scheduler.step()

        if step % 50 == 0 or step == steps:
            val_metrics, _ = _evaluate_v25_cache(v25, val_cases, val_cache, device, mode=mode)
            val_comp = (
                0.55 * val_metrics["acc50"]
                + 0.25 * val_metrics["miou"]
                - 0.20 * val_metrics["absent_fp_rate"]
                - 0.15 * val_metrics["conf_mae"]
            )
            if val_comp > best_val_score:
                best_val_score = val_comp
                best_step = step
                best_state = copy.deepcopy({k: v.detach().cpu() for k, v in submod.state_dict().items()})
            row_log = {
                "step": step,
                "train_loss": round(float(batch_loss.item()), 4),
                "train_batch_miou": round(float(np.mean(ious_b)), 4) if ious_b else 0.0,
                "val_acc50": val_metrics["acc50"],
                "val_miou": val_metrics["miou"],
                "val_absent_fp": val_metrics["absent_fp_rate"],
                "val_conf_mae": val_metrics["conf_mae"],
                "elapsed_s": round(time.perf_counter() - t_train0, 1),
            }
            train_log.append(row_log)
            print(
                f"  [Exp 2:{mode}] step {step:4d}/{steps} | loss={row_log['train_loss']:.3f} "
                f"val_Acc50={val_metrics['acc50']:.3f} val_mIoU={val_metrics['miou']:.3f} "
                f"val_AbsFP={val_metrics['absent_fp_rate']:.3f} val_ConfMAE={val_metrics['conf_mae']:.3f} "
                f"({row_log['elapsed_s']:.1f}s)",
                flush=True,
            )

    train_sec = time.perf_counter() - t_train0
    assert best_state is not None
    submod.load_state_dict(best_state, strict=True)
    return best_state, {
        "n_trainable_params": n_trainable,
        "steps": steps,
        "best_step": best_step,
        "lr": lr,
        "train_sec": round(train_sec, 1),
        "train_log": train_log,
    }


def run_experiment_2_v25_pilot(
    model: Any,
    tokenizer: Any,
    preproc_mod: Any,
    sealed_cases: Sequence[Mapping[str, Any]],
    eval_cache: Sequence[Mapping[str, Any]],
    out_dir: Path,
    *,
    n_train_total: int = 2400,
    seed: int = 424242,
    steps: int = 450,
    batch_size: int = 16,
    lr: float = 4e-4,
    max_patches_scene: int = 512,
    max_patches_ref: int = 128,
) -> dict[str, Any]:
    """Generate 2,400 disjoint training pairs, cache frozen multi-prefix features, train BOTH v2.5 arms, evaluate."""
    dev = next(model.vision_encoder.parameters()).device
    print(f"[Exp 2] Generating & caching {n_train_total} strictly disjoint procedural pairs (seed={seed})...", flush=True)

    rng = random.Random(seed)
    t_gen0 = time.perf_counter()
    all_cache: list[dict[str, Any]] = []
    val_cases: list[dict[str, Any]] = []

    n_val = min(200, max(100, n_train_total // 12))
    n_train = n_train_total - n_val

    for idx in range(n_train_total):
        sample = generate_disjoint_training_pair(rng)
        feat = extract_pair_features(
            model,
            tokenizer,
            preproc_mod,
            sample["scene"],
            sample["exemplar"],
            sample["state"],
            sample["instructions"],
            max_patches_scene=max_patches_scene,
            max_patches_ref=max_patches_ref,
            include_ref_in_prefix=True,
        )
        cid = f"disjoint_train_{idx:05d}"
        entry = {
            "case_id": cid,
            "present": bool(sample["present"]),
            "gt_box": sample["gt_box"],
            "vis_scene": feat["vis_scene"].to(dtype=torch.float16, device="cpu"),
            "hp_s": feat["hp_s"],
            "wp_s": feat["wp_s"],
            "ctx_vis": feat["ctx_vis"].to(dtype=torch.float16, device="cpu"),
            "hg_s": feat["hg_s"],
            "wg_s": feat["wg_s"],
            "vis_ref": feat["vis_ref"].to(dtype=torch.float16, device="cpu"),
            "hp_r": feat["hp_r"],
            "wp_r": feat["wp_r"],
            "ctx_ref": feat["ctx_ref"].to(dtype=torch.float16, device="cpu"),
            "q_tokens": feat["q_tokens"].to(dtype=torch.float16, device="cpu"),
            "q_raw_tokens": feat["q_raw_tokens"].to(dtype=torch.float16, device="cpu"),
        }
        all_cache.append(entry)
        if idx >= n_train:
            val_cases.append(
                {
                    "case_id": cid,
                    "present": bool(sample["present"]),
                    "gt_box": sample["gt_box"],
                    "difficulty": "val_present" if sample["present"] else "val_absent",
                    "distractor_boxes": [],
                }
            )
        if (idx + 1) % 300 == 0 or (idx + 1) == n_train_total:
            print(f"  [Exp 2] cached {idx + 1}/{n_train_total} ({time.perf_counter() - t_gen0:.1f}s)", flush=True)

    train_cache = all_cache[:n_train]
    val_cache = all_cache[n_train:]
    cache_sec = time.perf_counter() - t_gen0

    for p in model.parameters():
        p.requires_grad_(False)

    torch.manual_seed(seed)
    v25 = SpatialBoxHeadV25(
        model.box_head,
        vis_dim=int(model.config.vision_config.get("hidden_size", 768)),
        text_dim=int(model.config.hidden_size),
        adapter_dim=256,
        adapter_heads=8,
        freeze_base=True,
        mode="cross_ref",
    ).to(device=dev)

    # Arm 2A: Exact Rust Serving Spec (`box_head.cross_ref.*`, ~116K params)
    _, cr_info = _train_v25_arm(
        v25,
        "cross_ref",
        train_cache,
        val_cases,
        val_cache,
        dev,
        steps=steps,
        batch_size=batch_size,
        lr=lr * 2.5,  # lightweight residual adapter tolerates 1e-3 cleanly
        seed=seed,
    )
    cr_sealed_metrics, cr_sealed_preds = _evaluate_v25_cache(v25, sealed_cases, eval_cache, dev, mode="cross_ref")
    save_predictions_jsonl(out_dir / "preds_v25_cross_ref_rust_spec.jsonl", sealed_cases, cr_sealed_preds)
    cr_sf_path = out_dir / "box_head_cross_ref_v25.safetensors"
    save_safetensors(v25.cross_ref.export_safetensors_dict(), str(cr_sf_path))

    # Arm 2B: Higher-capacity CrossImageBoxAdapter (~2.9M params)
    _, full_info = _train_v25_arm(
        v25,
        "full_adapter",
        train_cache,
        val_cases,
        val_cache,
        dev,
        steps=steps,
        batch_size=batch_size,
        lr=lr,
        seed=seed,
    )
    full_sealed_metrics, full_sealed_preds = _evaluate_v25_cache(v25, sealed_cases, eval_cache, dev, mode="full_adapter")
    save_predictions_jsonl(out_dir / "preds_v25_full_adapter.jsonl", sealed_cases, full_sealed_preds)

    # Pick winning arm as primary `preds_v25_sealed_v1.jsonl` (strictly logging both!)
    primary_mode = "full_adapter" if full_sealed_metrics["acc50"] >= cr_sealed_metrics["acc50"] else "cross_ref"
    primary_preds = full_sealed_preds if primary_mode == "full_adapter" else cr_sealed_preds
    save_predictions_jsonl(out_dir / "preds_v25_sealed_v1.jsonl", sealed_cases, primary_preds)

    ckpt_path = out_dir / "spatial_box_head_v25_adapter.pt"
    v25.save_adapter(
        ckpt_path,
        metadata={
            "train_seed": seed,
            "n_train_total": n_train_total,
            "n_train": n_train,
            "n_val": n_val,
            "primary_mode": primary_mode,
            "cross_ref_rust_spec_metrics": cr_sealed_metrics,
            "full_adapter_metrics": full_sealed_metrics,
        },
    )

    print("[Exp 2] Verifying single-image chart canary parity (ref_vis_patches=None)...", flush=True)
    chart_canary = run_single_image_chart_canary_parity(model, tokenizer, preproc_mod, v25, n_samples=20)
    print(
        f"  [Exp 2] Arm 2A (cross_ref Rust spec, {cr_info['n_trainable_params']:,} params): "
        f"Acc@50={cr_sealed_metrics['acc50']:.3f} Acc@75={cr_sealed_metrics['acc75']:.3f} "
        f"Pt={cr_sealed_metrics['point_acc']:.3f} mIoU={cr_sealed_metrics['miou']:.3f} "
        f"DistConf={cr_sealed_metrics['distractor_confusion_rate']:.3f} ConfMAE={cr_sealed_metrics['conf_mae']:.3f} "
        f"AbsFP={cr_sealed_metrics['absent_fp_rate']:.3f}",
        flush=True,
    )
    print(
        f"  [Exp 2] Arm 2B (full_adapter, {full_info['n_trainable_params']:,} params): "
        f"Acc@50={full_sealed_metrics['acc50']:.3f} Acc@75={full_sealed_metrics['acc75']:.3f} "
        f"Pt={full_sealed_metrics['point_acc']:.3f} mIoU={full_sealed_metrics['miou']:.3f} "
        f"DistConf={full_sealed_metrics['distractor_confusion_rate']:.3f} ConfMAE={full_sealed_metrics['conf_mae']:.3f} "
        f"AbsFP={full_sealed_metrics['absent_fp_rate']:.3f}",
        flush=True,
    )
    print(
        f"  [Exp 2] Chart Canary Parity: exact_zero={chart_canary['exact_zero_regression']} "
        f"(max_box_diff={chart_canary['max_abs_box_diff_vs_v2']}, canary_acc50={chart_canary['canary_acc50']:.3f})",
        flush=True,
    )

    return {
        "train_config": {
            "seed": seed,
            "n_train_total": n_train_total,
            "n_train": n_train,
            "n_val": n_val,
            "batch_size": batch_size,
            "feature_cache_sec": round(cache_sec, 1),
            "primary_mode": primary_mode,
        },
        "v25_cross_ref_rust_spec": {
            "train_info": cr_info,
            "sealed_v1_metrics": cr_sealed_metrics,
            "safetensors_file": cr_sf_path.name,
            "safetensors_keys": list(v25.cross_ref.export_safetensors_dict().keys()),
        },
        "v25_full_adapter": {
            "train_info": full_info,
            "sealed_v1_metrics": full_sealed_metrics,
        },
        "single_image_chart_canary": chart_canary,
    }


# ---------------------------------------------------------------------------
# Experiment 3: Zero-Training GUI `screenspot_zs` Resolution & 2-Stage Zoom
# ---------------------------------------------------------------------------


def _load_screenspot_100(cache_dir: Path, n_samples: int = 100) -> tuple[str, list[dict[str, Any]]]:
    """Load 100 stratified real ScreenSpot samples from HF parquet, else fallback to synthetic 1920x1080 GUI."""
    try:
        import huggingface_hub
        import pyarrow.parquet as pq

        tok_path = Path.home() / ".cache/huggingface/token"
        tok = tok_path.read_text(encoding="utf-8").strip() if tok_path.exists() else None
        pq_path = huggingface_hub.hf_hub_download(
            "rootsautomation/ScreenSpot",
            "data/test-00000-of-00003.parquet",
            repo_type="dataset",
            token=tok,
            local_dir=str(cache_dir),
        )
        tbl = pq.read_table(pq_path)
        n_rows = tbl.num_rows
        # Deterministic evenly spaced 100-sample slice covering both icons & text
        idxs = [int(round(i * (n_rows - 1) / max(1, n_samples - 1))) for i in range(n_samples)]
        out: list[dict[str, Any]] = []
        for k, ridx in enumerate(idxs):
            img_cell = tbl["image"][ridx].as_py()
            if isinstance(img_cell, dict) and img_cell.get("bytes") is not None:
                im = Image.open(io.BytesIO(img_cell["bytes"])).convert("RGB")
            else:
                raise RuntimeError("Unexpected ScreenSpot image cell format")
            raw_bbox = [float(v) for v in tbl["bbox"][ridx].as_py()]
            # ScreenSpot parquet stores normalized [x1, y1, x2, y2] -> convert to [top, left, bottom, right]
            x1, y1, x2, y2 = raw_bbox
            if x2 <= x1 or y2 <= y1:
                # Handle [x, y, w, h] defensively if encountered
                x2 = x1 + abs(x2)
                y2 = y1 + abs(y2)
            gt_tlbr = [max(0.0, min(1.0, y1)), max(0.0, min(1.0, x1)), max(0.0, min(1.0, y2)), max(0.0, min(1.0, x2))]
            out.append(
                {
                    "sample_id": f"screenspot_{k:03d}_{tbl['file_name'][ridx].as_py()}",
                    "image": im,
                    "instruction": str(tbl["instruction"][ridx].as_py()),
                    "data_type": str(tbl["data_type"][ridx].as_py()),
                    "data_source": str(tbl["data_source"][ridx].as_py()),
                    "gt_box": gt_tlbr,
                }
            )
        return "rootsautomation/ScreenSpot (shard0 100-sample slice)", out
    except Exception as exc:
        print(f"[Exp 3] ScreenSpot HF unavailable ({type(exc).__name__}: {exc}); using synthetic 1920x1080 GUI fallback.", flush=True)
        rng = random.Random(20261202)
        out = []
        icon_specs = [
            ("Close window", (215, 65, 60)),
            ("Settings gear", (75, 125, 200)),
            ("Search", (55, 165, 115)),
            ("Save file", (155, 95, 195)),
            ("Notifications bell", (225, 155, 45)),
        ]
        for k in range(n_samples):
            w, h = 1920, 1080
            im = Image.new("RGB", (w, h), (242, 244, 248))
            d = ImageDraw.Draw(im)
            d.rectangle([0, 0, w, 48], fill=(38, 44, 56))
            d.rectangle([0, 48, 220, h], fill=(228, 232, 238))
            pick = k % len(icon_specs)
            gt_box = [0.0, 0.0, 0.05, 0.05]
            for j, (label, col) in enumerate(icon_specs):
                x0 = rng.randint(260, w - 80)
                y0 = rng.randint(80, h - 80)
                sz = 28
                d.rounded_rectangle([x0, y0, x0 + sz, y0 + sz], radius=5, fill=col)
                d.text((x0 + 34, y0 + 8), label, fill=(30, 34, 42))
                if j == pick:
                    gt_box = [y0 / h, x0 / w, (y0 + sz) / h, (x0 + sz) / w]
            out.append(
                {
                    "sample_id": f"synth_gui_1080p_{k:03d}",
                    "image": im,
                    "instruction": f"Click the {icon_specs[pick][0]} button",
                    "data_type": "icon",
                    "data_source": "synthetic_1080p",
                    "gt_box": gt_box,
                }
            )
        return "synthetic_1920x1080_tiny_gui (100 samples)", out


def run_experiment_3_gui_zoom(
    model: Any,
    tokenizer: Any,
    cache_dir: Path,
    *,
    n_samples: int = 100,
) -> dict[str, Any]:
    """Compare frozen `herb-omni v2.1` `box` at 512 vs 1024 vs 2-stage 2.5x coarse-to-fine zoom."""
    source_name, samples = _load_screenspot_100(cache_dir, n_samples=n_samples)
    print(f"[Exp 3] Running GUI resolution & 2-stage zoom diagnostic on {len(samples)} samples ({source_name})...", flush=True)

    # Warmup 2 calls so latency numbers exclude CUDA init
    for s in samples[:2]:
        _ = model.box("", f"Locate the UI element: {s['instruction']}", images=s["image"], tokenizer=tokenizer, max_patches=512)
    if torch.cuda.is_available():
        torch.cuda.synchronize()

    modes = ("box_512", "box_1024", "zoom_2stage_512")
    stats: dict[str, dict[str, list[float]]] = {
        m: {"iou": [], "acc50": [], "acc75": [], "pt": [], "lat_ms": []} for m in modes
    }
    by_type: dict[str, dict[str, dict[str, list[float]]]] = {m: {} for m in modes}

    for idx, s in enumerate(samples):
        im: Image.Image = s["image"]
        w0, h0 = im.size
        q = f"Locate the UI element: {s['instruction']}"
        gt = s["gt_box"]
        dtype_k = s["data_type"]

        # 1. box@512
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        r512 = model.box("", q, images=im, tokenizer=tokenizer, max_patches=512)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        lat512 = (time.perf_counter() - t0) * 1000.0
        b512 = [r512["top"], r512["left"], r512["bottom"], r512["right"]]

        # 2. box@1024
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        r1024 = model.box("", q, images=im, tokenizer=tokenizer, max_patches=1024)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        lat1024 = (time.perf_counter() - t0) * 1000.0
        b1024 = [r1024["top"], r1024["left"], r1024["bottom"], r1024["right"]]

        # 3. 2-stage coarse-to-fine zoom crop: box@512 -> crop 2.5x window -> re-box@512 mapped back
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        crop_px = compute_zoom_crop_window(b512, w0, h0, scale=2.5, min_crop_frac=0.35, max_crop_frac=0.65)
        crop_im = im.crop(crop_px)
        r_fine = model.box("", q, images=crop_im, tokenizer=tokenizer, max_patches=512)
        b_zoom = map_crop_box_to_full(
            [r_fine["top"], r_fine["left"], r_fine["bottom"], r_fine["right"]],
            crop_px,
            w0,
            h0,
        )
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        lat_zoom = lat512 + (time.perf_counter() - t0) * 1000.0

        for m, pred_b, lat in (("box_512", b512, lat512), ("box_1024", b1024, lat1024), ("zoom_2stage_512", b_zoom, lat_zoom)):
            iou = compute_box_iou_py(pred_b, gt)
            a50 = 1.0 if iou >= 0.50 else 0.0
            a75 = 1.0 if iou >= 0.75 else 0.0
            pt = 1.0 if point_in_box_py(pred_b, gt) else 0.0
            stats[m]["iou"].append(iou)
            stats[m]["acc50"].append(a50)
            stats[m]["acc75"].append(a75)
            stats[m]["pt"].append(pt)
            stats[m]["lat_ms"].append(lat)
            grp = by_type[m].setdefault(dtype_k, {"iou": [], "acc50": [], "pt": []})
            grp["iou"].append(iou)
            grp["acc50"].append(a50)
            grp["pt"].append(pt)

        if (idx + 1) % 25 == 0 or (idx + 1) == len(samples):
            print(f"  [Exp 3] evaluated {idx + 1}/{len(samples)}", flush=True)

    summary: dict[str, Any] = {"dataset": source_name, "n_samples": len(samples), "modes": {}}
    for m in modes:
        st = stats[m]
        summary["modes"][m] = {
            "acc50": round(float(np.mean(st["acc50"])), 4),
            "acc75": round(float(np.mean(st["acc75"])), 4),
            "point_acc": round(float(np.mean(st["pt"])), 4),
            "miou": round(float(np.mean(st["iou"])), 4),
            "avg_latency_ms": round(float(np.mean(st["lat_ms"])), 2),
            "p95_latency_ms": round(float(np.percentile(st["lat_ms"], 95)), 2),
            "by_data_type": {
                dt: {
                    "n": len(v["iou"]),
                    "acc50": round(float(np.mean(v["acc50"])), 4),
                    "point_acc": round(float(np.mean(v["pt"])), 4),
                    "miou": round(float(np.mean(v["iou"])), 4),
                }
                for dt, v in sorted(by_type[m].items())
            },
        }
        sm = summary["modes"][m]
        print(
            f"  [Exp 3] {m:16s} | Acc@50={sm['acc50']:.3f} Acc@75={sm['acc75']:.3f} "
            f"Pt={sm['point_acc']:.3f} mIoU={sm['miou']:.3f} "
            f"avg_lat={sm['avg_latency_ms']:.1f}ms p95={sm['p95_latency_ms']:.1f}ms",
            flush=True,
        )
    return summary


# ---------------------------------------------------------------------------
# Main Entrypoint
# ---------------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser(description="Pilot 2 Multi-Image Box & GUI Zoom Research Script")
    parser.add_argument("--model-dir", type=Path, default=Path.home() / "vp_research_work/omni_v21_bf16")
    parser.add_argument(
        "--sealed-manifest",
        type=Path,
        default=Path.home() / "bucket/eval_harness/multi_image_box_sealed_v1/manifest_sealed_v1.jsonl",
    )
    parser.add_argument("--work-out-dir", type=Path, default=Path.home() / "vp_research_work/pilot2_out")
    parser.add_argument(
        "--archive-dir",
        type=Path,
        default=Path.home() / "bucket/research/multi_image_box_pilot_20261201",
    )
    parser.add_argument("--experiments", type=str, default="1,2,3")
    parser.add_argument("--train-samples", type=int, default=2400)
    parser.add_argument("--steps", type=int, default=450)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=4e-4)
    parser.add_argument("--max-patches-scene", type=int, default=512)
    parser.add_argument("--max-patches-ref", type=int, default=128)
    parser.add_argument("--gui-samples", type=int, default=100)
    args = parser.parse_args()

    exp_set = {x.strip() for x in args.experiments.split(",") if x.strip()}
    args.work_out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Pilot 2] Loading {args.model_dir} on {device} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu'})...", flush=True)

    tokenizer = AutoTokenizer.from_pretrained(str(args.model_dir), trust_remote_code=True, local_files_only=True)
    model = AutoModel.from_pretrained(
        str(args.model_dir),
        trust_remote_code=True,
        dtype=torch.bfloat16,
        local_files_only=True,
    ).to(device)
    model.eval()
    preproc_mod = _import_media_preprocessors(args.model_dir)

    report: dict[str, Any] = {
        "model_dir": str(args.model_dir),
        "sealed_manifest": str(args.sealed_manifest),
        "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "torch_version": torch.__version__,
        "max_patches_scene": args.max_patches_scene,
        "max_patches_ref": args.max_patches_ref,
    }

    sealed_cases = load_sealed_manifest(args.sealed_manifest)
    eval_cache: list[dict[str, Any]] = []

    if "1" in exp_set or "2" in exp_set:
        exp1_res, eval_cache = run_experiment_1_zeroshot(
            model,
            tokenizer,
            preproc_mod,
            sealed_cases,
            args.work_out_dir,
            max_patches_scene=args.max_patches_scene,
            max_patches_ref=args.max_patches_ref,
        )
        report["experiment_1_zeroshot"] = exp1_res

    if "2" in exp_set:
        exp2_res = run_experiment_2_v25_pilot(
            model,
            tokenizer,
            preproc_mod,
            sealed_cases,
            eval_cache,
            args.work_out_dir,
            n_train_total=args.train_samples,
            seed=424242,
            steps=args.steps,
            batch_size=args.batch_size,
            lr=args.lr,
            max_patches_scene=args.max_patches_scene,
            max_patches_ref=args.max_patches_ref,
        )
        report["experiment_2_v25_pilot"] = exp2_res

    if "3" in exp_set:
        exp3_res = run_experiment_3_gui_zoom(
            model,
            tokenizer,
            Path.home() / "vp_research_work/screenspot_cache",
            n_samples=args.gui_samples,
        )
        report["experiment_3_gui_zoom"] = exp3_res

    report_path = args.work_out_dir / "pilot2_report.json"
    report_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"[Pilot 2] Wrote local report: {report_path}", flush=True)

    # Archive all artifacts cleanly to shared HF bucket
    args.archive_dir.mkdir(parents=True, exist_ok=True)
    for fpath in sorted(args.work_out_dir.iterdir()):
        if fpath.is_file():
            shutil.copy2(fpath, args.archive_dir / fpath.name)
    print(f"[Pilot 2] Archived {len(list(args.work_out_dir.iterdir()))} artifacts to {args.archive_dir}", flush=True)


if __name__ == "__main__":
    main()
