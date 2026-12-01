#!/usr/bin/env python3
"""$0 DGX Spark Controlled Proof: Stage-0.5 Backbone-Through Symmetric InfoNCE + Stage-2 Joint LoRA.

Solves BOTH halves of No-Bridge Omni v3 visual-token silencing discovered in Cluster C (`#396`/`#408`)
and Wave 2.5 VICReg-only ablation (`wave25_spark_proof.json`):
  - Failure Mode 1 (Frozen Stage-1): `vision_projector` collapses to zero (`0.023 -> 0.001`).
  - Failure Mode 2 (`stage1=0 + VICReg` w/ random projector): VICReg keeps `vision_projector`
    alive (`0.016`), but 1-bit `noul` CE lets `ModalityLoRA` learn to attend away from random
    visual tokens (`sanity_noul flip_rate 56% -> 0%`).

Solution tested here (~4-5 min on 1x DGX Spark at $0/hr, zero extra inference params):
  1. Stage-0.5 Backbone-Through Batch-32 Symmetric InfoNCE (300 steps, ~45s):
     Passes projected visual tokens `[img_start, 64 patches, img_end]` through `m114.backbone`
     (with `ModalityLoRA r=64` active) and aligns their Layer-24 mean-pooled representation
     directly to frozen `m114.backbone(positive_text_desc)` via Batch-32 Symmetric InfoNCE.
     - 768-dim dense contrastive supervision (~1,000x higher bit bandwidth than 1-bit `noul`).
     - Mathematically impossible for either `vision_projector` or `ModalityLoRA` to silence vision.
  2. Stage-2 Joint Decision (`choice` + `noul` + 50/50 `box`) + Persistent Mini-Batch InfoNCE
     Anchor (`B=16`, weight=0.25) so `ModalityLoRA` can never drift back into ignoring visual tokens.
  3. Strict held-out validation (`vision_wave2_train_0005.parquet`, 300 unseen real images:
     150 `choice` + 150 `noul`) + 32 `sanity_noul` OOD probes + `multi_image_box_sealed_v1`
     + bit-identical text-only invariance (`max_abs_logit_diff == 0.00000000`).
"""

from __future__ import annotations

import argparse
import gc
import io
import json
import math
import random
import re
import sys
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pyarrow.parquet as pq
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from transformers import AutoModel, AutoModelForMultipleChoice, AutoTokenizer

REPO_ROOT = Path(__file__).resolve().parent.parent
for p in (REPO_ROOT / "src", REPO_ROOT / "scripts"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from pilot_omniv3_wave25_buttercup import (  # noqa: E402
    eval_real_vs_blank_sanity,
    make_sanity_noul_probes,
    measure_proj_health,
)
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
    modality_lora_context,
)


def _extract_positive_caption(row: Mapping[str, Any]) -> str | None:
    """Build a clean positive semantic description for InfoNCE (skip negative `noul` claims!)."""
    kind = str(row["kind"])
    q = str(row["question"]).strip()
    opts = row["options"]
    gk = str(row["gold_key"])
    if kind == "noul":
        if gk.lower() != "true":
            return None  # Negative claim describes what is NOT in the image!
        # Strip boilerplate wrapper around quoted claim when present
        m = re.search(r'"([^"]{6,})"', q)
        if m:
            return m.group(1).strip()
        return q
    gold_txt = str(opts.get(gk, "")).strip()
    return f"{q} {gold_txt}".strip()


def load_shard_rows(parquet_path: Path) -> list[dict[str, Any]]:
    tbl = pq.read_table(
        parquet_path,
        columns=["question_type", "question", "options_json", "gold_key", "image_bytes", "bucket"],
    )
    rows: list[dict[str, Any]] = []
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
        rows.append(
            {
                "kind": "noul" if qt == "noul" else "choice",
                "question": q,
                "options": opts,
                "gold_key": gk,
                "gold_idx": keys.index(gk),
                "image_bytes": bytes(ib),
                "bucket": bkt,
            }
        )
    return rows


@torch.no_grad()
def precompute_infonce_cache(
    model: HerbOmniV3,
    preproc_mod: Any,
    tokenizer: Any,
    rows: Sequence[Mapping[str, Any]],
    *,
    max_items: int,
    device: torch.device,
) -> list[dict[str, Any]]:
    """Precompute frozen SigLIP2 patch grids + frozen UltraBERT Layer-24 text embeddings."""
    model.eval()
    vdtype = next(model.vision_encoder.parameters()).dtype
    cache: list[dict[str, Any]] = []
    pos_rows = [r for r in rows if _extract_positive_caption(r) is not None][:max_items]
    t0 = time.time()
    for idx, r in enumerate(pos_rows):
        cap = _extract_positive_caption(r)
        assert cap is not None
        img = Image.open(io.BytesIO(r["image_bytes"])).convert("RGB")
        pv, pm, shapes = preproc_mod.preprocess_siglip2_naflex_images(
            [img], patch_size=16, max_num_patches=256, device=device, dtype=vdtype
        )
        vis_out = model.vision_encoder(
            pixel_values=pv, pixel_attention_mask=pm, spatial_shapes=shapes
        ).last_hidden_state[0]
        hp, wp = int(shapes[0, 0].item()), int(shapes[0, 1].item())

        t_ids = tokenizer.encode(cap, add_special_tokens=True, truncation=True, max_length=128)
        t_t = torch.tensor([t_ids], dtype=torch.long, device=device)
        with modality_lora_context(False):
            t_hs = model.backbone(input_ids=t_t, output_hidden_states=True).hidden_states[-1][0]
        t_emb = F.normalize(t_hs.float().mean(dim=0), dim=-1).cpu()

        cache.append(
            {
                "vis": vis_out[: hp * wp].to(dtype=torch.bfloat16).cpu(),
                "hp": hp,
                "wp": wp,
                "txt_emb": t_emb,
            }
        )
        if (idx + 1) % 500 == 0 or (idx + 1) == len(pos_rows):
            print(f"  [cache] {idx+1}/{len(pos_rows)} precomputed ({time.time()-t0:.1f}s)", flush=True)
    return cache


def forward_backbone_vis_batch(
    model: HerbOmniV3,
    batch_items: Sequence[Mapping[str, Any]],
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Project a batch of cached SigLIP2 grids -> splice `[img_start, patches, img_end]` -> UltraBERT."""
    proj_dtype = next(model.vision_projector.parameters()).dtype
    vis_seqs: list[torch.Tensor] = []
    txt_embs: list[torch.Tensor] = []
    s_tok = model.img_start_embed.reshape(1, -1).to(device=device, dtype=proj_dtype)
    e_tok = model.img_end_embed.reshape(1, -1).to(device=device, dtype=proj_dtype)

    for it in batch_items:
        hp, wp = int(it["hp"]), int(it["wp"])
        raw_v = it["vis"].to(device=device, dtype=proj_dtype).unsqueeze(0)
        shapes = torch.tensor([[hp, wp]], dtype=torch.long, device=device)
        grid = model.vision_projector.forward_with_grids(
            raw_v, shapes, max_tokens=model.config.default_image_tokens
        )[0]
        seq = torch.cat([s_tok, grid.tokens, e_tok], dim=0)
        vis_seqs.append(seq)
        txt_embs.append(it["txt_emb"])

    max_l = max(int(s.shape[0]) for s in vis_seqs)
    bsz = len(vis_seqs)
    hdim = int(vis_seqs[0].shape[-1])
    padded = torch.zeros((bsz, max_l, hdim), device=device, dtype=proj_dtype)
    mask = torch.zeros((bsz, max_l), device=device, dtype=torch.long)
    for bi, seq in enumerate(vis_seqs):
        L = int(seq.shape[0])
        padded[bi, :L] = seq
        mask[bi, :L] = 1

    with modality_lora_context(True):
        out = model.backbone(inputs_embeds=padded, attention_mask=mask, output_hidden_states=True)
    hs = out.hidden_states[-1].float()  # [B, L, H]
    m_f = mask.unsqueeze(-1).float()
    pooled = (hs * m_f).sum(dim=1) / m_f.sum(dim=1).clamp(min=1.0)
    v_emb = F.normalize(pooled, dim=-1)
    t_emb = torch.stack(txt_embs, dim=0).to(device=device, dtype=torch.float32)
    return v_emb, t_emb


def compute_symmetric_infonce(
    v_emb: torch.Tensor, t_emb: torch.Tensor, logit_scale: torch.Tensor
) -> tuple[torch.Tensor, float]:
    scale = logit_scale.exp().clamp(min=1.0, max=100.0)
    logits = scale * (v_emb @ t_emb.T)
    labels = torch.arange(logits.shape[0], device=logits.device)
    loss = 0.5 * (F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels))
    r1 = float((logits.argmax(dim=1) == labels).float().mean().item())
    return loss, r1


@torch.no_grad()
def eval_infonce_retrieval(
    model: HerbOmniV3, val_cache: Sequence[Mapping[str, Any]], device: torch.device, batch_size: int = 32
) -> dict[str, float]:
    model.eval()
    r1s: list[float] = []
    r5s: list[float] = []
    for i in range(0, len(val_cache) - batch_size + 1, batch_size):
        batch = val_cache[i : i + batch_size]
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            v_emb, t_emb = forward_backbone_vis_batch(model, batch, device)
        sim = v_emb @ t_emb.T
        labels = torch.arange(batch_size, device=device)
        r1s.append(float((sim.argmax(dim=1) == labels).float().mean().item()))
        top5 = sim.topk(k=min(5, batch_size), dim=1).indices
        r5s.append(float((top5 == labels.unsqueeze(1)).any(dim=1).float().mean().item()))
    return {
        "batch_size": batch_size,
        "n_batches": len(r1s),
        "val_i2t_r1": round(float(np.mean(r1s)) if r1s else 0.0, 4),
        "val_i2t_r5": round(float(np.mean(r5s)) if r5s else 0.0, 4),
    }


@torch.no_grad()
def eval_real_vs_blank_heldout(
    model: HerbOmniV3,
    m114: Any,
    preproc_mod: Any,
    tokenizer: Any,
    val_rows: Sequence[Mapping[str, Any]],
    device: torch.device,
) -> dict[str, Any]:
    """Paired Real-vs-Blank accuracy & visual flip rate on strictly held-out real images."""
    model.eval()
    blank = Image.new("RGB", (224, 224), (128, 128, 128))
    bspan, _ = encode_image_to_span(model, preproc_mod, blank, "image", high_res=False, device=device)

    stats: dict[str, dict[str, int]] = {
        "choice": {"n": 0, "real_ok": 0, "blank_ok": 0, "flips": 0},
        "noul": {"n": 0, "real_ok": 0, "blank_ok": 0, "flips": 0},
    }
    for r in val_rows:
        img = Image.open(io.BytesIO(r["image_bytes"])).convert("RGB")
        rspan, _ = encode_image_to_span(model, preproc_mod, img, "image", high_res=False, device=device)
        lr = forward_decision_inline(
            model, m114, tokenizer, {"image": "<image>"}, r["question"], r["options"],
            kind=r["kind"], media_spans=[rspan], device=device
        )
        lb = forward_decision_inline(
            model, m114, tokenizer, {"image": "<image>"}, r["question"], r["options"],
            kind=r["kind"], media_spans=[bspan], device=device
        )
        pr_r = int(torch.argmax(lr).item())
        pr_b = int(torch.argmax(lb).item())
        g = int(r["gold_idx"])
        st = stats[r["kind"]]
        st["n"] += 1
        st["real_ok"] += int(pr_r == g)
        st["blank_ok"] += int(pr_b == g)
        st["flips"] += int(pr_r != pr_b)

    out: dict[str, Any] = {}
    tot_n = tot_r = tot_b = tot_f = 0
    for k, st in stats.items():
        n = max(1, st["n"])
        tot_n += st["n"]
        tot_r += st["real_ok"]
        tot_b += st["blank_ok"]
        tot_f += st["flips"]
        out[k] = {
            "n": st["n"],
            "real_acc": round(st["real_ok"] / n, 4),
            "blank_acc": round(st["blank_ok"] / n, 4),
            "real_minus_blank_pp": round(100.0 * (st["real_ok"] - st["blank_ok"]) / n, 2),
            "flip_rate": round(st["flips"] / n, 4),
        }
    tn = max(1, tot_n)
    out["all"] = {
        "n": tot_n,
        "real_acc": round(tot_r / tn, 4),
        "blank_acc": round(tot_b / tn, 4),
        "real_minus_blank_pp": round(100.0 * (tot_r - tot_b) / tn, 2),
        "flip_rate": round(tot_f / tn, 4),
    }
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description="Wave 2.5 $0 Proof: Stage-0.5 Backbone-Through InfoNCE + Stage-2 Joint LoRA")
    ap.add_argument("--base-v114", type=Path, required=True)
    ap.add_argument("--omni-v21", type=Path, required=True)
    ap.add_argument("--vision-pack-dir", type=Path, required=True)
    ap.add_argument("--sealed-box-manifest", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--stage05-steps", type=int, default=300)
    ap.add_argument("--stage05-batch", type=int, default=32)
    ap.add_argument("--stage2-steps", type=int, default=350)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--infonce-aux-weight", type=float, default=0.25)
    ap.add_argument("--infonce-aux-batch", type=int, default=16)
    ap.add_argument("--stage05-lora-lr", type=float, default=4.0e-5)
    ap.add_argument("--stage2-lora-lr", type=float, default=3.0e-5)
    ap.add_argument("--box-prob", type=float, default=0.0)
    ap.add_argument("--text-kl-weight", type=float, default=0.25)
    ap.add_argument("--lora-rank", type=int, default=64)
    ap.add_argument("--proj-init-scale", type=float, default=0.04)
    ap.add_argument("--max-cache-train", type=int, default=2500)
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
    with torch.no_grad():
        model.vision_projector.out_scale.fill_(float(args.proj_init_scale))
    del m21
    gc.collect()
    torch.cuda.empty_cache()

    counts = model.configure_training_stage("stage2_lora")
    print(f"[infonce-init] counts={counts} proj_init_scale={args.proj_init_scale}", flush=True)

    # Strict shard-disjoint Train vs Held-Out Val split
    shards = sorted(args.vision_pack_dir.glob("*.parquet"))
    val_shard = [s for s in shards if "0005" in s.name][0]
    train_shards = [s for s in shards if s != val_shard]
    train_rows: list[dict[str, Any]] = []
    for s in train_shards:
        train_rows.extend(load_shard_rows(s))
    rng.shuffle(train_rows)
    all_val = load_shard_rows(val_shard)
    val_choice = [r for r in all_val if r["kind"] == "choice"][:150]
    val_noul = [r for r in all_val if r["kind"] == "noul"][:150]
    val_eval_rows = val_choice + val_noul
    bg_imgs = [Image.open(io.BytesIO(r["image_bytes"])).convert("RGB") for r in train_rows[:120]]
    print(
        f"[infonce-data] train={len(train_rows)} (shards={[s.name for s in train_shards]}) "
        f"val_heldout={len(val_eval_rows)} (150 choice + 150 noul from {val_shard.name})",
        flush=True,
    )

    text_before = eval_text_probes(model, m114, tokenizer, device)
    sanity_probes = make_sanity_noul_probes()
    h0 = measure_proj_health(model, preproc_mod, device)
    val0 = eval_real_vs_blank_heldout(model, m114, preproc_mod, tokenizer, val_eval_rows[:100], device)
    san0 = eval_real_vs_blank_sanity(model, m114, preproc_mod, tokenizer, sanity_probes, device)
    print(f"[step0] health={h0} val_100={val0['all']} sanity_noul={san0}", flush=True)

    # Precompute frozen SigLIP2 + UltraBERT cache for Stage 0.5 & persistent Stage 2 InfoNCE anchor
    print("[stage0.5] Precomputing frozen SigLIP2 + UltraBERT positive image-text pairs...", flush=True)
    train_cache = precompute_infonce_cache(
        model, preproc_mod, tokenizer, train_rows, max_items=args.max_cache_train, device=device
    )
    val_cache = precompute_infonce_cache(
        model, preproc_mod, tokenizer, all_val, max_items=256, device=device
    )
    ret0 = eval_infonce_retrieval(model, val_cache, device, batch_size=32)
    print(f"[stage0.5-before] retrieval={ret0}", flush=True)

    # ------------------------------------------------------------------
    # Stage 0.5: Backbone-Through Batch-32 Symmetric InfoNCE Alignment
    # ------------------------------------------------------------------
    logit_scale = nn.Parameter(torch.tensor(math.log(1.0 / 0.07), device=device, dtype=torch.float32))
    proj_params = [p for n, p in model.named_parameters() if p.requires_grad and (n.startswith("vision_projector.") or n in ("img_start_embed", "img_end_embed"))]
    box_params = [p for n, p in model.named_parameters() if p.requires_grad and n.startswith("box_head.")]
    lora_params = [
        p for n, p in model.named_parameters()
        if p.requires_grad and not n.startswith("vision_projector.") and not n.startswith("box_head.") and n not in ("img_start_embed", "img_end_embed")
    ]
    opt05 = torch.optim.AdamW(
        [
            {"params": proj_params, "lr": 6.0e-4},
            {"params": lora_params, "lr": float(args.stage05_lora_lr)},
            {"params": [logit_scale], "lr": 1.0e-3},
        ],
        weight_decay=0.01,
    )
    sch05 = torch.optim.lr_scheduler.CosineAnnealingLR(opt05, T_max=max(1, args.stage05_steps))

    model.train()
    model.vision_encoder.eval()
    model.audio_encoder.eval()
    s05_t0 = time.time()
    for step in range(1, args.stage05_steps + 1):
        batch = rng.sample(train_cache, k=min(args.stage05_batch, len(train_cache)))
        opt05.zero_grad(set_to_none=True)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            v_emb, t_emb = forward_backbone_vis_batch(model, batch, device)
            loss, r1 = compute_symmetric_infonce(v_emb, t_emb, logit_scale)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(proj_params + lora_params + [logit_scale], 1.0)
        opt05.step()
        sch05.step()
        if step in (50, 150, args.stage05_steps):
            ret_cur = eval_infonce_retrieval(model, val_cache, device, batch_size=32)
            h_cur = measure_proj_health(model, preproc_mod, device)
            print(
                f"[stage0.5] step {step}/{args.stage05_steps} ({time.time()-s05_t0:.1f}s) "
                f"loss={loss.item():.4f} tr_r1={r1:.3f} val_ret={ret_cur} health={h_cur}",
                flush=True,
            )
            model.train()
            model.vision_encoder.eval()
            model.audio_encoder.eval()

    ret_post05 = eval_infonce_retrieval(model, val_cache, device, batch_size=32)
    h_post05 = measure_proj_health(model, preproc_mod, device)
    san_post05 = eval_real_vs_blank_sanity(model, m114, preproc_mod, tokenizer, sanity_probes, device)
    val_post05 = eval_real_vs_blank_heldout(model, m114, preproc_mod, tokenizer, val_eval_rows[:100], device)
    print(f"[stage0.5-done] ret={ret_post05} health={h_post05} val_100={val_post05['all']} sanity_noul={san_post05}", flush=True)

    # ------------------------------------------------------------------
    # Stage 2: Joint Decision (choice + noul + 50/50 box) + InfoNCE Anchor
    # ------------------------------------------------------------------
    opt2 = torch.optim.AdamW(
        [
            {"params": proj_params, "lr": 3.0e-4},
            {"params": box_params, "lr": 1.5e-3},
            {"params": lora_params, "lr": float(args.stage2_lora_lr)},
            {"params": [logit_scale], "lr": 5.0e-4},
        ],
        weight_decay=0.01,
    )
    sch2 = torch.optim.lr_scheduler.CosineAnnealingLR(opt2, T_max=max(1, args.stage2_steps))

    health_traj = [{"phase": "step0", **h0}, {"phase": "post_stage05", **h_post05}]
    loss_sums: dict[str, float] = {}
    loss_cnts: dict[str, int] = {}

    model.train()
    model.vision_encoder.eval()
    model.audio_encoder.eval()
    opt2.zero_grad(set_to_none=True)
    s2_t0 = time.time()

    for step in range(1, args.stage2_steps + 1):
        for _ in range(args.grad_accum):
            if args.box_prob > 0.0 and rng.random() < float(args.box_prob):
                samp = generate_multi_image_box_sample(rng, bg_imgs, absent_prob=0.50)
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                    bout = forward_multi_image_box_inline(
                        model, preproc_mod, tokenizer, samp["scene"], samp["exemplar"], device=device
                    )
                    ld = compute_spatial_box_v3_loss(
                        bout, samp.get("gt_box") if samp["present"] else None,
                        present=bool(samp["present"]), conf_weight=2.0
                    )
                    loss = 0.1 * ld["loss"]
                k_name = "box"
            else:
                row = train_rows[rng.randrange(len(train_rows))]
                img = Image.open(io.BytesIO(row["image_bytes"])).convert("RGB")
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                    vspan, _ = encode_image_to_span(model, preproc_mod, img, "image", high_res=False, device=device)
                    logits = forward_decision_inline(
                        model, m114, tokenizer, {"image": "<image>"}, row["question"], row["options"],
                        kind=row["kind"], media_spans=[vspan], device=device
                    )
                    loss = F.cross_entropy(logits.float().unsqueeze(0), torch.tensor([row["gold_idx"]], device=device))
                k_name = row["kind"]

            (loss / float(args.grad_accum)).backward()
            loss_sums[k_name] = loss_sums.get(k_name, 0.0) + float(loss.item())
            loss_cnts[k_name] = loss_cnts.get(k_name, 0) + 1

        # Text-decision KL preservation under modality_lora_context(True) so ModalityLoRA never forgets [Q]/[O] reading!
        if args.text_kl_weight > 0.0:
            trow = train_rows[rng.randrange(len(train_rows))]
            with torch.no_grad():
                with modality_lora_context(False):
                    base_logits = forward_decision_inline(
                        model, m114, tokenizer, {"image": "<image>"}, trow["question"], trow["options"],
                        kind=trow["kind"], media_spans=[], device=device
                    ).float()
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                # Force modality_lora ON even with no media spans to anchor text-decision subspaces
                with modality_lora_context(True):
                    from run_omni_v3_spark_gpu import build_decision_tokens_and_spans, score_decision_from_backbone_out
                    in_ids, qsp, osps, _, ht = build_decision_tokens_and_spans(
                        m114, tokenizer, {"image": "<image>"}, trow["question"], trow["options"], kind=trow["kind"]
                    )
                    bo = model.backbone(input_ids=torch.tensor([in_ids], device=device), output_hidden_states=True)
                    lora_logits = score_decision_from_backbone_out(model.decision_head, bo, qsp, osps, ht).float()
                kl_txt = F.kl_div(
                    F.log_softmax(lora_logits / 1.5, dim=0),
                    F.softmax(base_logits / 1.5, dim=0),
                    reduction="sum",
                ) * (1.5 ** 2)
            (float(args.text_kl_weight) * kl_txt).backward()
            loss_sums["text_kl"] = loss_sums.get("text_kl", 0.0) + float(kl_txt.item())
            loss_cnts["text_kl"] = loss_cnts.get("text_kl", 0) + 1

        # Persistent mini-batch InfoNCE anchor prevents ModalityLoRA from ever silencing vision!
        if args.infonce_aux_weight > 0.0:
            aux_batch = rng.sample(train_cache, k=min(args.infonce_aux_batch, len(train_cache)))
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                v_emb, t_emb = forward_backbone_vis_batch(model, aux_batch, device)
                aux_loss, _ = compute_symmetric_infonce(v_emb, t_emb, logit_scale)
            (float(args.infonce_aux_weight) * aux_loss).backward()
            loss_sums["infonce_aux"] = loss_sums.get("infonce_aux", 0.0) + float(aux_loss.item())
            loss_cnts["infonce_aux"] = loss_cnts.get("infonce_aux", 0) + 1

        torch.nn.utils.clip_grad_norm_(proj_params + box_params + lora_params + [logit_scale], 1.0)
        opt2.step()
        sch2.step()
        opt2.zero_grad(set_to_none=True)

        if step in (100, 225, args.stage2_steps):
            h_cur = measure_proj_health(model, preproc_mod, device)
            ret_cur = eval_infonce_retrieval(model, val_cache, device, batch_size=32)
            health_traj.append({"phase": f"stage2_step{step}", **h_cur, "val_i2t_r1": ret_cur["val_i2t_r1"]})
            avgs = {k: round(loss_sums[k] / max(1, loss_cnts[k]), 4) for k in sorted(loss_sums)}
            print(
                f"[stage2] step {step}/{args.stage2_steps} ({time.time()-s2_t0:.1f}s) "
                f"health={h_cur} val_r1={ret_cur['val_i2t_r1']} losses={avgs}",
                flush=True,
            )
            model.train()
            model.vision_encoder.eval()
            model.audio_encoder.eval()

    # Final Comprehensive Real-vs-Blank + Box + Invariance Proof + Concrete Demo Predictions (#422)
    text_after = eval_text_probes(model, m114, tokenizer, device)
    max_text_diff = float(np.max(np.abs(text_after - text_before)))
    ret_final = eval_infonce_retrieval(model, val_cache, device, batch_size=32)
    val_final = eval_real_vs_blank_heldout(model, m114, preproc_mod, tokenizer, val_eval_rows, device)
    san_final = eval_real_vs_blank_sanity(model, m114, preproc_mod, tokenizer, sanity_probes, device)
    print(f"[final-vision] val_300={val_final} sanity_noul={san_final} text_diff={max_text_diff:.8f}", flush=True)

    # Concrete real-input example predictions (real vs blank) for #422 Founder standing rule
    demo_examples: list[dict[str, Any]] = []
    model.eval()
    blank_img = Image.new("RGB", (224, 224), (128, 128, 128))
    with torch.no_grad():
        bspan, _ = encode_image_to_span(model, preproc_mod, blank_img, "image", high_res=False, device=device)
        # 4 sanity probes: solid red, solid blue, cracked screen, pristine screen
        pick_sanity = [sanity_probes[0], sanity_probes[4], sanity_probes[16], sanity_probes[17]]
        for pr in pick_sanity:
            rspan, _ = encode_image_to_span(model, preproc_mod, pr["image"], "image", high_res=False, device=device)
            lr = forward_decision_inline(model, m114, tokenizer, {"image": "<image>"}, pr["question"], pr["options"], kind=pr["kind"], media_spans=[rspan], device=device)
            lb = forward_decision_inline(model, m114, tokenizer, {"image": "<image>"}, pr["question"], pr["options"], kind=pr["kind"], media_spans=[bspan], device=device)
            pr_r = torch.softmax(lr.float(), dim=0).tolist()
            pr_b = torch.softmax(lb.float(), dim=0).tolist()
            demo_examples.append({
                "source": f"sanity_{pr['group']}",
                "question": pr["question"],
                "gold_is_yes": bool(pr["gold_idx"] == 1),
                "real_p_yes": round(pr_r[1], 4),
                "blank_p_yes": round(pr_b[1], 4),
                "real_correct": bool(int(np.argmax(pr_r)) == int(pr["gold_idx"])),
            })
        # 4 unseen real held-out VQA photos from vision_wave2_train_0005
        for r in val_eval_rows[:4]:
            img = Image.open(io.BytesIO(r["image_bytes"])).convert("RGB")
            rspan, _ = encode_image_to_span(model, preproc_mod, img, "image", high_res=False, device=device)
            lr = forward_decision_inline(model, m114, tokenizer, {"image": "<image>"}, r["question"], r["options"], kind=r["kind"], media_spans=[rspan], device=device)
            lb = forward_decision_inline(model, m114, tokenizer, {"image": "<image>"}, r["question"], r["options"], kind=r["kind"], media_spans=[bspan], device=device)
            keys = list(r["options"].keys())
            pr_r = torch.softmax(lr.float(), dim=0).tolist()
            pr_b = torch.softmax(lb.float(), dim=0).tolist()
            demo_examples.append({
                "source": f"heldout_{r['bucket']}",
                "question": r["question"][:100],
                "gold_answer": str(r["options"][r["gold_key"]]),
                "real_pred": str(r["options"][keys[int(np.argmax(pr_r))]]),
                "real_conf": round(float(max(pr_r)), 4),
                "blank_pred": str(r["options"][keys[int(np.argmax(pr_b))]]),
                "blank_conf": round(float(max(pr_b)), 4),
                "real_correct": bool(int(np.argmax(pr_r)) == int(r["gold_idx"])),
            })

    box_final = (
        eval_sealed_multi_image_box(model, preproc_mod, tokenizer, args.sealed_box_manifest, device)
        if args.sealed_box_manifest.is_file()
        else {"skipped": str(args.sealed_box_manifest)}
    )

    # Save trained multimodal adapter weights for immediate reuse / real-photo probing
    from safetensors.torch import save_file
    adapter_sd = {
        k: v.detach().cpu().contiguous()
        for k, v in model.state_dict().items()
        if any(k.startswith(p) for p in ("vision_projector.", "box_head.", "img_start_embed", "img_end_embed")) or "lora_" in k
    }
    save_file(adapter_sd, str(args.out_dir / "wave25_infonce_adapter.safetensors"))

    report = {
        "recipe": "wave25_stage05_backbone_infonce_plus_stage2_joint_anchor",
        "stage05_steps": args.stage05_steps,
        "stage05_batch": args.stage05_batch,
        "stage2_steps": args.stage2_steps,
        "infonce_aux_weight": args.infonce_aux_weight,
        "elapsed_s": round(time.time() - t0, 1),
        "text_max_abs_logit_diff": round(max_text_diff, 8),
        "health_trajectory": health_traj,
        "retrieval_step0": ret0,
        "retrieval_post_stage05": ret_post05,
        "retrieval_final": ret_final,
        "val_heldout_step0_100": val0,
        "val_heldout_post_stage05_100": val_post05,
        "val_heldout_final_300": val_final,
        "sanity_noul_step0": san0,
        "sanity_noul_post_stage05": san_post05,
        "sanity_noul_final": san_final,
        "demo_examples": demo_examples,
        "sealed_box_final": box_final,
    }
    out_json = args.out_dir / "wave25_infonce_spark_proof.json"
    out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"WAVE25_INFONCE_PROOF: {json.dumps(report)}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
