#!/usr/bin/env python3
"""$0 DGX Spark Controlled Proof-of-Concept: Omni v3 Wave 2.5 Anti-Silencing Recipe (`#396`/`#400`).

Tests the exact Wave 2.5 hypothesis before any Vast.ai spend:
  1. `stage1_steps = 0`: Joint Step-0 `ModalityLoRA (r=64)` + fresh `NaFlexPixelShuffleProjector`
     (`out_scale=0.08`, clamp `(-0.30, 0.30)`) — eliminates frozen-backbone visual-token silencing!
  2. 2-line VICReg Inter-Image & Spatial Patch Variance Hinge on projected visual tokens:
       `var_loss = lambda_var * (relu(target_inter - inter_diff)^2 + relu(target_spatial - spatial_std)^2)`
     preventing `vision_projector` from collapsing distinct images toward a constant DC token!
  3. Exact 50/50 present/absent `multi_image_box` balance (`absent_prob=0.50`) + `compute_spatial_box_v3_loss`
     with dedicated `box_head` LR (`1.5e-3`) + `raw_ex_skip`.
  4. Live verification on:
       - `proj_red_vs_blue_diff` trajectory (Step 0 / 50 / 150 / 350)
       - Paired real-vs-blank `sanity_noul` (32 solid-color + cracked-screen probes from `vision_ood_gate.py`)
       - `multi_image_box_sealed_v1` (150 pairs: `acc50`, `point_acc`, `miou`, `absent_fp_rate`)
       - Bit-identical text-only invariance (`max_abs_logit_diff == 0.00000000`)!
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import random
import sys
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from safetensors.torch import save_file
from transformers import AutoModel, AutoModelForMultipleChoice, AutoTokenizer

REPO_ROOT = Path(__file__).resolve().parent.parent
for p in (REPO_ROOT / "src", REPO_ROOT / "scripts"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from run_omni_v3_spark_gpu import (  # noqa: E402
    _load_media_preprocessors,
    apply_spark_triton_guard,
    encode_image_to_span,
    eval_sealed_multi_image_box,
    eval_text_probes,
    forward_decision_inline,
    forward_multi_image_box_inline,
    generate_multi_image_box_sample,
)
from testforge.modeling.herb_omni_v3 import (  # noqa: E402
    HerbOmniV3,
    HerbOmniV3Config,
    ModalityLoRAConfig,
    compute_spatial_box_v3_loss,
)


def load_local_wave2_shards(pack_dir: Path, max_rows: int = 4000, seed: int = 20261201) -> list[dict[str, Any]]:
    import io
    import pyarrow.parquet as pq

    rng = random.Random(seed)
    rows: list[dict[str, Any]] = []
    for p in sorted(pack_dir.glob("*.parquet")):
        tbl = pq.read_table(p, columns=["question_type", "question", "options_json", "gold_key", "image_bytes", "bucket"])
        for i in range(tbl.num_rows):
            qt = str(tbl["question_type"][i].as_py() or "choice").lower()
            q = str(tbl["question"][i].as_py() or "").strip()
            opts = json.loads(str(tbl["options_json"][i].as_py() or "{}"))
            gk = str(tbl["gold_key"][i].as_py() or "")
            ib = tbl["image_bytes"][i].as_py()
            bkt = str(tbl["bucket"][i].as_py() or "")
            if not q or not opts or gk not in opts or not ib:
                continue
            keys = list(opts.keys())
            rows.append({
                "kind": "noul" if qt == "noul" else "choice",
                "question": q,
                "options": opts,
                "gold_idx": keys.index(gk),
                "image_bytes": bytes(ib),
                "bucket": bkt,
            })
    rng.shuffle(rows)
    return rows[:max_rows]


def make_sanity_noul_probes() -> list[dict[str, Any]]:
    """32 zero-shortcut paired real-vs-blank probes (16 solid colors + 16 cracked-vs-pristine screens)."""
    from PIL import ImageDraw

    probes: list[dict[str, Any]] = []
    colors = [
        ("red", (220, 30, 30)),
        ("blue", (30, 60, 225)),
        ("green", (30, 185, 50)),
        ("yellow", (235, 220, 35)),
    ]
    for cname, rgb in colors:
        im = Image.new("RGB", (224, 224), rgb)
        for q_col, _ in colors:
            probes.append({
                "kind": "noul",
                "image": im,
                "question": f"Is the image predominantly {q_col}?",
                "options": {"false": "No", "true": "Yes"},
                "gold_idx": 1 if q_col == cname else 0,
                "group": "solid_color",
            })

    # 8 pristine dark phone screens vs 8 cracked phone screens
    for idx in range(8):
        rng = random.Random(9000 + idx)
        base_col = (25 + idx * 4, 28 + idx * 3, 35 + idx * 4)
        pristine = Image.new("RGB", (256, 256), base_col)
        dr_p = ImageDraw.Draw(pristine)
        dr_p.rectangle([40, 20, 216, 236], fill=(18, 22, 30), outline=(90, 95, 105), width=4)
        cracked = pristine.copy()
        dr_c = ImageDraw.Draw(cracked)
        cx, cy = rng.randint(90, 165), rng.randint(75, 180)
        for ray in range(12):
            ang = ray * (2 * math.pi / 12) + rng.uniform(-0.15, 0.15)
            rlen = rng.randint(45, 95)
            ex = int(cx + rlen * math.cos(ang))
            ey = int(cy + rlen * math.sin(ang))
            dr_c.line([(cx, cy), (ex, ey)], fill=(235, 240, 250), width=2)
            dr_c.line([(cx + 1, cy + 1), (ex + 1, ey + 1)], fill=(170, 185, 210), width=1)
        probes.append({
            "kind": "noul",
            "image": cracked,
            "question": "Does the screen in this image have visible cracks or shatter damage?",
            "options": {"false": "No, the screen is intact.", "true": "Yes, the screen is visibly cracked."},
            "gold_idx": 1,
            "group": "defect",
        })
        probes.append({
            "kind": "noul",
            "image": pristine,
            "question": "Does the screen in this image have visible cracks or shatter damage?",
            "options": {"false": "No, the screen is intact.", "true": "Yes, the screen is visibly cracked."},
            "gold_idx": 0,
            "group": "defect",
        })
    return probes


@torch.no_grad()
def eval_real_vs_blank_sanity(
    model: HerbOmniV3, m114: Any, preproc_mod: Any, tokenizer: Any, probes: Sequence[Mapping[str, Any]], device: torch.device
) -> dict[str, Any]:
    model.eval()
    blank = Image.new("RGB", (224, 224), (128, 128, 128))
    bspan, _ = encode_image_to_span(model, preproc_mod, blank, "image", high_res=False, device=device)
    real_ok = blank_ok = flips = 0
    for pr in probes:
        rspan, _ = encode_image_to_span(model, preproc_mod, pr["image"], "image", high_res=False, device=device)
        lr = forward_decision_inline(
            model, m114, tokenizer, {"image": "<image>"}, pr["question"], pr["options"],
            kind=pr["kind"], media_spans=[rspan], device=device
        )
        lb = forward_decision_inline(
            model, m114, tokenizer, {"image": "<image>"}, pr["question"], pr["options"],
            kind=pr["kind"], media_spans=[bspan], device=device
        )
        pr_r = int(torch.argmax(lr).item())
        pr_b = int(torch.argmax(lb).item())
        if pr_r == int(pr["gold_idx"]):
            real_ok += 1
        if pr_b == int(pr["gold_idx"]):
            blank_ok += 1
        if pr_r != pr_b:
            flips += 1
    n = max(1, len(probes))
    return {
        "n": len(probes),
        "real_acc": round(real_ok / n, 4),
        "blank_acc": round(blank_ok / n, 4),
        "real_minus_blank_pp": round(100.0 * (real_ok - blank_ok) / n, 2),
        "flip_rate": round(flips / n, 4),
    }


@torch.no_grad()
def measure_proj_health(model: HerbOmniV3, preproc_mod: Any, device: torch.device) -> dict[str, float]:
    model.eval()
    red = Image.new("RGB", (224, 224), (225, 25, 25))
    blue = Image.new("RGB", (224, 224), (25, 45, 225))
    rs, rr = encode_image_to_span(model, preproc_mod, red, "image", high_res=False, device=device)
    bs, br = encode_image_to_span(model, preproc_mod, blue, "image", high_res=False, device=device)
    n_p = min(int(rs.embeds.shape[0]), int(bs.embeds.shape[0]))
    p_diff = float((rs.embeds[:n_p].float() - bs.embeds[:n_p].float()).abs().mean().item())
    r_diff = float((rr.float() - br.float()).abs().mean().item())
    scale = float(model.vision_projector.out_scale.detach().item())
    return {
        "raw_red_vs_blue_diff": round(r_diff, 5),
        "proj_red_vs_blue_diff": round(p_diff, 5),
        "vision_out_scale": round(scale, 5),
    }


def compute_vicreg_anti_collapse_loss(
    tokens: torch.Tensor,
    prev_img_mean: torch.Tensor | None,
    *,
    target_inter_diff: float = 0.06,
    target_spatial_std: float = 0.025,
    weight: float = 400.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """2-line VICReg Inter-Image & Spatial Patch Variance Hinge preventing visual-token silencing."""
    t_f = tokens.float()
    cur_mean = t_f.mean(dim=0)
    spatial_std = t_f.std(dim=0, unbiased=False).mean()
    loss_sp = F.relu(float(target_spatial_std) - spatial_std).pow(2)
    if prev_img_mean is not None:
        inter_diff = (cur_mean - prev_img_mean.detach()).abs().mean()
        loss_inter = F.relu(float(target_inter_diff) - inter_diff).pow(2)
    else:
        loss_inter = loss_sp.new_zeros(())
    return float(weight) * (loss_inter + loss_sp), cur_mean.detach()


def main() -> int:
    ap = argparse.ArgumentParser(description="Wave 2.5 $0 Spark Proof: Joint Step-0 LoRA + VICReg Anti-Collapse")
    ap.add_argument("--base-v114", type=Path, required=True)
    ap.add_argument("--omni-v21", type=Path, required=True)
    ap.add_argument("--vision-pack-dir", type=Path, required=True)
    ap.add_argument("--sealed-box-manifest", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--steps", type=int, default=350)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--lora-rank", type=int, default=64)
    ap.add_argument("--proj-init-scale", type=float, default=0.08)
    ap.add_argument("--vicreg-weight", type=float, default=400.0)
    ap.add_argument("--seed", type=int, default=20261201)
    args = ap.parse_args()

    t0 = time.time()
    apply_spark_triton_guard()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    rng = random.Random(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    args.out_dir.mkdir(parents=True, exist_ok=True)

    preproc_mod = _load_media_preprocessors(args.omni_v21)
    tokenizer = AutoTokenizer.from_pretrained(str(args.base_v114))
    m114 = AutoModelForMultipleChoice.from_pretrained(
        str(args.base_v114), trust_remote_code=True, attn_implementation="sdpa"
    ).to(device)
    m21 = AutoModel.from_pretrained(str(args.omni_v21), trust_remote_code=True).to(device)
    m21.vision_encoder.eval()
    m21.audio_encoder.eval()

    cfg_v3 = HerbOmniV3Config(
        hidden_size=int(getattr(m114.config, "hidden_size", 768)),
        num_hidden_layers=int(getattr(m114.config, "num_hidden_layers", 24)),
        default_image_tokens=64,
        highres_box_tokens=144,
        shared_state_dense_sdpa_max_len=1024,
        modality_lora=ModalityLoRAConfig(rank=args.lora_rank, alpha=float(args.lora_rank)),
    )
    model = HerbOmniV3(
        cfg_v3,
        backbone=m114.backbone,
        vision_encoder=m21.vision_encoder,
        audio_encoder=m21.audio_encoder,
        decision_head=m114.head,
        attach_lora=True,
    ).to(device)
    # FRESH vision_projector (NEVER load collapsed v2.1 vision_projector!) + raised init scale 0.08
    with torch.no_grad():
        model.vision_projector.out_scale.fill_(float(args.proj_init_scale))
    del m21
    gc.collect()
    torch.cuda.empty_cache()

    # Stage 1 = 0 steps! Immediately unlock Joint ModalityLoRA + vision_projector + box_head from Step 0!
    counts = model.configure_training_stage("stage2_lora")
    print(f"[wave25-init] stage1_steps=0 JOINT stage2_lora counts={counts}", flush=True)

    text_before = eval_text_probes(model, m114, tokenizer, device)
    sanity_probes = make_sanity_noul_probes()
    h0 = measure_proj_health(model, preproc_mod, device)
    san0 = eval_real_vs_blank_sanity(model, m114, preproc_mod, tokenizer, sanity_probes, device)
    print(f"[wave25-step0] health={h0} sanity_noul={san0}", flush=True)

    import io
    vision_rows = load_local_wave2_shards(args.vision_pack_dir, max_rows=5000, seed=args.seed)
    bg_imgs = [Image.open(io.BytesIO(r["image_bytes"])).convert("RGB") for r in vision_rows[:120]]
    print(f"[wave25-data] Loaded {len(vision_rows)} real-world vision rows + {len(bg_imgs)} real box bgs", flush=True)

    proj_params = [p for n, p in model.named_parameters() if p.requires_grad and n.startswith("vision_projector.")]
    box_params = [p for n, p in model.named_parameters() if p.requires_grad and n.startswith("box_head.")]
    other_params = [
        p for n, p in model.named_parameters()
        if p.requires_grad and not n.startswith("vision_projector.") and not n.startswith("box_head.")
    ]
    optimizer = torch.optim.AdamW(
        [
            {"params": proj_params, "lr": 4.0e-4},
            {"params": box_params, "lr": 1.5e-3},
            {"params": other_params, "lr": 1.5e-4},
        ],
        weight_decay=0.01,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, args.steps))

    health_traj = [{"step": 0, **h0}]
    prev_vis_mean: torch.Tensor | None = None
    loss_sums: dict[str, float] = {}
    loss_cnts: dict[str, int] = {}

    model.train()
    model.vision_encoder.eval()
    model.audio_encoder.eval()
    optimizer.zero_grad(set_to_none=True)

    for step in range(1, args.steps + 1):
        for _ in range(args.grad_accum):
            if rng.random() < 0.25:
                # 50/50 balanced present/absent multi-image box
                samp = generate_multi_image_box_sample(rng, bg_imgs, absent_prob=0.50)
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                    bout = forward_multi_image_box_inline(
                        model, preproc_mod, tokenizer, samp["scene"], samp["exemplar"], device=device
                    )
                    ld = compute_spatial_box_v3_loss(
                        bout, samp.get("gt_box") if samp["present"] else None,
                        present=bool(samp["present"]), conf_weight=2.0
                    )
                    loss = ld["loss"]
                k_name = "box"
            else:
                row = vision_rows[rng.randrange(len(vision_rows))]
                img = Image.open(io.BytesIO(row["image_bytes"])).convert("RGB")
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                    vspan, _ = encode_image_to_span(model, preproc_mod, img, "image", high_res=False, device=device)
                    # Extract projected visual tokens (skipping img_start/img_end boundary tokens)
                    proj_toks = vspan.embeds[1:-1] if vspan.embeds.shape[0] > 2 else vspan.embeds
                    var_loss, prev_vis_mean = compute_vicreg_anti_collapse_loss(
                        proj_toks, prev_vis_mean,
                        target_inter_diff=0.06, target_spatial_std=0.025, weight=args.vicreg_weight
                    )
                    logits = forward_decision_inline(
                        model, m114, tokenizer, {"image": "<image>"}, row["question"], row["options"],
                        kind=row["kind"], media_spans=[vspan], device=device
                    )
                    ce = F.cross_entropy(logits.float().unsqueeze(0), torch.tensor([row["gold_idx"]], device=device))
                    loss = ce + var_loss
                k_name = row["kind"]
                loss_sums["vicreg"] = loss_sums.get("vicreg", 0.0) + float(var_loss.item())
                loss_cnts["vicreg"] = loss_cnts.get("vicreg", 0) + 1

            (loss / float(args.grad_accum)).backward()
            loss_sums[k_name] = loss_sums.get(k_name, 0.0) + float(loss.item())
            loss_cnts[k_name] = loss_cnts.get(k_name, 0) + 1

        torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
        optimizer.step()
        scheduler.step()
        optimizer.zero_grad(set_to_none=True)

        if step in (50, 150, 250, args.steps):
            h_cur = measure_proj_health(model, preproc_mod, device)
            health_traj.append({"step": step, **h_cur})
            avgs = {k: round(loss_sums[k] / max(1, loss_cnts[k]), 4) for k in sorted(loss_sums)}
            print(f"[wave25] step {step}/{args.steps} ({time.time()-t0:.1f}s) health={h_cur} losses={avgs}", flush=True)
            model.train()
            model.vision_encoder.eval()
            model.audio_encoder.eval()

    text_after = eval_text_probes(model, m114, tokenizer, device)
    max_text_diff = float(np.max(np.abs(text_after - text_before)))
    san_final = eval_real_vs_blank_sanity(model, m114, preproc_mod, tokenizer, sanity_probes, device)
    box_final = eval_sealed_multi_image_box(model, preproc_mod, tokenizer, args.sealed_box_manifest, device)
    h_final = health_traj[-1]

    report = {
        "recipe": "wave25_stage1_0_vicreg_anticollapse",
        "steps": args.steps,
        "elapsed_s": round(time.time() - t0, 1),
        "text_max_abs_logit_diff": round(max_text_diff, 8),
        "health_trajectory": health_traj,
        "sanity_noul_step0": san0,
        "sanity_noul_final": san_final,
        "sealed_box_final": box_final,
    }
    (args.out_dir / "wave25_spark_proof.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"WAVE25_SPARK_PROOF: {json.dumps(report)}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
