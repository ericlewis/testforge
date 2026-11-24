"""Supervised + Offline Clipped-IPS RLCD Polish Trainer (`>= 2:1` ratio + guardrails).

Loads a pretrained Tern checkpoint (e.g. `v14_soup_3way_eq`), enforces `>= 2:1`
supervised-to-bandit ratio in every batch using `RLCDFlywheelLoss` (`BANDIT_ACTION`
+ `BANDIT_UTILITY` + `SUPERVISED_GOLD` with cached `ref_logits` Forward KL anchor
and dual-ascent KL controller), verifies `FlywheelGuardrails`, evaluates validation
metrics + DualEDM2PowerEMA, and exports an updated checkpoint.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import shutil
import time
from datetime import timedelta
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pyarrow.parquet as pq
import torch
import torch.distributed as dist
from safetensors.torch import load_file, save_file
from torch.nn.parallel import DistributedDataParallel as DDP
from transformers import AutoTokenizer

from testforge.core.rendering import render_state_lean_start
from testforge.core.types import DecisionConfig, DecisionQuestion, OptionSpec, RowMode
from testforge.training.rlcd_flywheel import FlywheelGuardrails, HybridRLCDLoss
from testforge.modeling.decision_model import TypedDecisionModel
from testforge.training.ema_merge import DualEDM2PowerEMA
from testforge.training.losses import (
    DEFAULT_ZERO_WD_PATTERNS,
    audit_zero_wd_names,
    build_optimizer_param_groups,
    wsd_lr_multiplier,
)
from testforge.training.train_from_scratch import (
    TokenizedTreeItem,
    _maybe_json,
    _temporary_shadow,
    collate_tree_batch,
    evaluate_items,
    load_tern_parquet_examples,
    pretokenize_examples,
)


def _load_bandit_examples(
    parquet_paths: Sequence[str],
    *,
    max_rows: int | None = None,
    seed: int = 42,
    ddp_rank: int = 0,
    ddp_world_size: int = 1,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    rows_raw: list[dict[str, Any]] = []
    for p in parquet_paths:
        tbl = pq.read_table(str(p))
        for i, r in enumerate(tbl.to_pylist()):
            if (i % ddp_world_size) == ddp_rank:
                rows_raw.append(r)

    if max_rows is not None and len(rows_raw) > max_rows:
        rng = random.Random(seed + ddp_rank)
        rng.shuffle(rows_raw)
        rows_raw = rows_raw[:max_rows]

    examples: list[dict[str, Any]] = []
    counts_by_mode = {"action": 0, "utility": 0}
    for idx, r in enumerate(rows_raw):
        q_dict = _maybe_json(r.get("questions"))
        g_dict = _maybe_json(r.get("gold"))
        ref_logits = json.loads(r["rlcd_ref_logits"]) if isinstance(r.get("rlcd_ref_logits"), str) else list(r["rlcd_ref_logits"])
        mode = int(r["row_mode"])
        action = int(r["rlcd_action"])
        outcome = float(r["rlcd_outcome"])
        prop = float(r["rlcd_propensity"])
        state_text = render_state_lean_start(r.get("state"))
        if not isinstance(q_dict, dict) or len(q_dict) != 1:
            continue
        qid, raw_q = next(iter(q_dict.items()))
        criteria = raw_q.get("criteria") or {}
        options = [OptionSpec(id=str(k), label=str(k), description=str(v)) for k, v in criteria.items()]
        probs = [0.0] * len(options)
        if isinstance(g_dict, dict) and qid in g_dict and isinstance(g_dict[qid].get("probabilities"), dict):
            pmap = g_dict[qid]["probabilities"]
            probs = [float(pmap.get(o.id, 0.0)) for o in options]
        else:
            probs[0] = 1.0
        dq = DecisionQuestion(
            qid=str(qid),
            kind=str(raw_q.get("type", "choice")),  # type: ignore[arg-type]
            prompt=str(raw_q.get("instructions", "")),
            options=options,
            target_probs=probs,
            row_mode=mode,
            ref_logits=[float(x) for x in ref_logits],
            action=action,
            propensity=prop,
            outcome=outcome,
        ).normalize_(allow_uniform_fallback=True)
        if len(dq.ref_logits or []) != len(options):
            continue
        counts_by_mode["action" if mode == int(RowMode.BANDIT_ACTION) else "utility"] += 1
        examples.append(
            {
                "row_id": str(r.get("id") or f"bandit:{idx}"),
                "source_family": str(r.get("source_family") or "spark_rlcd"),
                "source": str(r.get("source") or "spark_rlcd"),
                "triplet_id": "",
                "raw_state": r.get("state"),
                "state_text": state_text,
                "question": dq,
                "teacher_probs": None,
                "teacher_logits": None,
                "_bandit_meta": {
                    "row_mode": mode,
                    "action": action,
                    "outcome": outcome,
                    "propensity": prop,
                    "ref_logits": [float(x) for x in ref_logits],
                },
            }
        )
    return examples, {"rows_loaded": len(examples), "counts_by_mode": counts_by_mode}


def _attach_rlcd_batch_fields(
    batch: dict[str, torch.Tensor],
    chunk: Sequence[tuple[TokenizedTreeItem, dict[str, Any] | None]],
    *,
    sup_kd_weight: float,
    device: torch.device,
) -> dict[str, torch.Tensor]:
    max_k = int(batch["opt_valid"].shape[1])
    Q = int(batch["opt_valid"].shape[0])
    row_modes = np.zeros((Q,), dtype=np.int64)
    actions = np.zeros((Q,), dtype=np.int64)
    outcomes = np.zeros((Q,), dtype=np.float32)
    propensities = np.ones((Q,), dtype=np.float32)
    ref_logits = np.zeros((Q, max_k), dtype=np.float32)
    has_ref = np.zeros((Q,), dtype=bool)
    sup_targets = batch["targets"].clone()

    q_row = 0
    for it, bmeta in chunk:
        n_q = len(it.resolved_targets)
        for qi in range(n_q):
            if bmeta is None:
                row_modes[q_row] = int(RowMode.SUPERVISED_GOLD)
                if batch["has_teacher_probs"][q_row].item() and sup_kd_weight > 0.0:
                    w = float(sup_kd_weight)
                    sup_targets[q_row] = w * batch["teacher_probs"][q_row] + (1.0 - w) * batch["targets"][q_row]
            else:
                row_modes[q_row] = int(bmeta["row_mode"])
                actions[q_row] = int(bmeta["action"])
                outcomes[q_row] = float(bmeta["outcome"])
                propensities[q_row] = float(bmeta["propensity"])
                rl = bmeta["ref_logits"]
                ref_logits[q_row, : len(rl)] = np.asarray(rl, dtype=np.float32)
                has_ref[q_row] = True
            q_row += 1

    batch["row_modes"] = torch.as_tensor(row_modes, dtype=torch.long, device=device)
    batch["rlcd_actions"] = torch.as_tensor(actions, dtype=torch.long, device=device)
    batch["rlcd_outcomes"] = torch.as_tensor(outcomes, dtype=torch.float32, device=device)
    batch["rlcd_propensities"] = torch.as_tensor(propensities, dtype=torch.float32, device=device)
    batch["rlcd_ref_logits"] = torch.as_tensor(ref_logits, dtype=torch.float32, device=device)
    batch["rlcd_has_ref"] = torch.as_tensor(has_ref, dtype=torch.bool, device=device)
    batch["sup_targets"] = sup_targets
    return batch


def main() -> None:
    p = argparse.ArgumentParser(description="Supervised + RLCD Polish Trainer for Tern")
    p.add_argument("--backbone", required=True, type=Path)
    p.add_argument("--sup-parquet", nargs="+", required=True)
    p.add_argument("--rlcd-parquet", nargs="+", required=True)
    p.add_argument("--val-parquet", nargs="+", required=True)
    p.add_argument("--out-dir", required=True, type=Path)
    p.add_argument("--max-sup-rows", type=int, default=105000)
    p.add_argument("--max-rlcd-rows", type=int, default=None)
    p.add_argument("--max-val-rows", type=int, default=None)
    p.add_argument("--max-seq-len", type=int, default=2048)
    p.add_argument("--sup-batch-size", type=int, default=16)
    p.add_argument("--bandit-batch-size", type=int, default=8)
    p.add_argument("--grad-accum", type=int, default=2)
    p.add_argument("--epochs", type=int, default=1)
    p.add_argument("--max-steps", type=int, default=0)
    p.add_argument("--encoder-lr", type=float, default=1.0e-5)
    p.add_argument("--head-lr", type=float, default=5.0e-5)
    p.add_argument("--sup-kd-weight", type=float, default=0.85)
    p.add_argument("--bandit-weight", type=float, default=1.0)
    p.add_argument("--utility-weight", type=float, default=0.15)
    p.add_argument("--kl-anchor-init", type=float, default=0.05)
    p.add_argument("--target-kl", type=float, default=0.03)
    p.add_argument("--ips-clip-max", type=float, default=5.0)
    p.add_argument("--eval-every", type=int, default=200)
    p.add_argument("--log-every", type=int, default=25)
    p.add_argument("--seed", type=int, default=6101)
    args = p.parse_args()

    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    is_ddp = world_size > 1 and torch.cuda.is_available()
    if is_ddp:
        dist.init_process_group(backend="nccl", timeout=timedelta(minutes=30))
        torch.cuda.set_device(local_rank)
        device = torch.device("cuda", local_rank)
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    is_main = rank == 0

    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    torch.manual_seed(args.seed + rank)
    np.random.seed(args.seed + rank)
    random.seed(args.seed + rank)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    telem_path = args.out_dir / "telemetry.jsonl"

    tok = AutoTokenizer.from_pretrained(str(args.backbone), trust_remote_code=True, local_files_only=True)
    pad_id = int(tok.pad_token_id if tok.pad_token_id is not None else 0)
    sep_id = int(tok.sep_token_id if tok.sep_token_id is not None else tok.eos_token_id)
    bos_id = tok.bos_token_id

    cfg = DecisionConfig(
        backbone_id=str(args.backbone),
        model_type="ultrabert",
        sequence="sequential",
        layout="state_first",
        head_type="hybrid_sab",
        head_width=384,
        sab_heads=6,
        sab_ffn=768,
        scalar_mix_stride=2,
        use_scalar_mix=True,
        allow_state_to_single_q=False,
        max_seq_len=args.max_seq_len,
        pad_multiple=64,
    )
    model = TypedDecisionModel.from_hf_pretrained(
        str(args.backbone),
        decision_config=cfg,
        trust_remote_code=True,
        local_files_only=True,
    ).to(device)

    sup_ex, sup_stats = load_tern_parquet_examples(
        args.sup_parquet,
        max_rows=(args.max_sup_rows // world_size) if args.max_sup_rows else None,
        seed=args.seed,
        render_format="lean_start",
        ddp_rank=rank,
        ddp_world_size=world_size,
    )
    ban_ex, ban_stats = _load_bandit_examples(
        args.rlcd_parquet,
        max_rows=(args.max_rlcd_rows // world_size) if args.max_rlcd_rows else None,
        seed=args.seed + 17,
        ddp_rank=rank,
        ddp_world_size=world_size,
    )
    val_ex, val_stats = (
        load_tern_parquet_examples(
            args.val_parquet,
            max_rows=args.max_val_rows,
            seed=args.seed,
            render_format="lean_start",
        )
        if is_main
        else ([], {})
    )

    sup_items, _ = pretokenize_examples(
        sup_ex, tok, max_seq_len=args.max_seq_len, pad_token_id=pad_id, sep_token_id=sep_id,
        bos_token_id=bos_id, render_format="lean_start", layout="state_first", permute_choice_options=True,
        seed=args.seed + rank,
    )
    ban_items, _ = pretokenize_examples(
        ban_ex, tok, max_seq_len=args.max_seq_len, pad_token_id=pad_id, sep_token_id=sep_id,
        bos_token_id=bos_id, render_format="lean_start", layout="state_first", permute_choice_options=False,
        seed=args.seed + rank,
    )
    if len(ban_items) != len(ban_ex):
        raise RuntimeError(f"Bandit items mismatch after pretokenization: {len(ban_items)} vs {len(ban_ex)}")
    val_items, _ = (
        pretokenize_examples(
            val_ex, tok, max_seq_len=args.max_seq_len, pad_token_id=pad_id, sep_token_id=sep_id,
            bos_token_id=bos_id, render_format="lean_start", layout="state_first",
        )
        if is_main
        else ([], {})
    )
    ban_pairs = [(it, ex["_bandit_meta"]) for it, ex in zip(ban_items, ban_ex)]
    sup_pairs = [(it, None) for it in sup_items]

    guardrails = FlywheelGuardrails(
        ips_clip_max=args.ips_clip_max,
        kl_anchor_init=args.kl_anchor_init,
        target_kl=args.target_kl,
    )
    rlcd_loss_fn = HybridRLCDLoss(
        guardrails=guardrails,
        w_rps=0.0,
        w_brier=0.0,
        bandit_weight=args.bandit_weight,
        utility_weight=args.utility_weight,
    ).to(device)

    param_groups = build_optimizer_param_groups(
        model,
        encoder_lr=args.encoder_lr,
        head_lr=args.head_lr,
        llrd=0.95,
        embedding_lr_mult=0.20,
        encoder_weight_decay=0.05,
        head_weight_decay=0.01,
        zero_wd_patterns=DEFAULT_ZERO_WD_PATTERNS,
    )
    if audit_zero_wd_names(param_groups, patterns=DEFAULT_ZERO_WD_PATTERNS):
        raise RuntimeError("Zero-WD audit failed!")
    base_lrs = [float(g["lr"]) for g in param_groups]
    optimizer = torch.optim.AdamW(
        [{k: v for k, v in g.items() if k != "param_names"} for g in param_groups],
        betas=(0.9, 0.98),
        eps=1e-6,
        fused=(device.type == "cuda"),
    )

    ema = DualEDM2PowerEMA(model, gammas=(16.97, 6.94)) if is_main else None
    ddp_model = DDP(model, device_ids=[local_rank]) if is_ddp else model

    steps_per_ep = max(1, len(ban_pairs) // max(1, args.bandit_batch_size * args.grad_accum))
    if is_ddp:
        st_t = torch.tensor([steps_per_ep], dtype=torch.long, device=device)
        dist.all_reduce(st_t, op=dist.ReduceOp.MIN)
        steps_per_ep = int(st_t.item())
    total_steps = args.max_steps if args.max_steps > 0 else steps_per_ep * args.epochs

    best_val_nll = float("inf")
    best_shadow = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()} if is_main else None
    actual_attn_impl = str(getattr(getattr(model.backbone, "config", None), "_attn_implementation", "sdpa"))
    use_flat_2d = actual_attn_impl == "flash_attention_2"
    loc_rad = model.backbone_spec.local_window_radius

    if is_main:
        init_val = evaluate_items(model, val_items, batch_size=32, pad_token_id=pad_id, device=device, attention_mode="flat")
        init_val.pop("_cache", None)
        print(f"INIT_VAL acc={init_val['overall']['accuracy']:.4f} kl={init_val['overall']['kl']:.4f}", flush=True)
        best_val_nll = float(init_val["overall"]["soft_nll"])

    global_step = 0
    halt_triggered = False
    cum_ban = 0
    ema_steps = 0
    ema_clip = 0.0
    ema_ess = 0.0
    ema_kl = 0.0
    ema_beta = 0.85
    t0 = time.perf_counter()
    for ep in range(args.epochs):
        rng_ep = random.Random(args.seed + ep * 1000 + rank)
        rng_ep.shuffle(sup_pairs)
        rng_ep.shuffle(ban_pairs)
        sup_ptr = 0
        ban_ptr = 0
        ddp_model.train()

        for step_idx in range(steps_per_ep):
            if args.max_steps > 0 and global_step >= args.max_steps:
                break
            mult = wsd_lr_multiplier(global_step, total_steps, warmup_frac=0.05, stable_frac=0.65, cooldown_profile="1-sqrt")
            for gi, grp in enumerate(optimizer.param_groups):
                grp["lr"] = base_lrs[gi] * mult
            optimizer.zero_grad(set_to_none=True)

            last_metrics: dict[str, float] = {}
            loss_val = 0.0
            local_n_sup = 0.0
            local_n_ban = 0.0
            local_clip_sum = 0.0
            local_ess_sum = 0.0
            local_kl_sum = 0.0
            for ga in range(args.grad_accum):
                if sup_ptr + args.sup_batch_size > len(sup_pairs):
                    rng_ep.shuffle(sup_pairs)
                    sup_ptr = 0
                if ban_ptr + args.bandit_batch_size > len(ban_pairs):
                    rng_ep.shuffle(ban_pairs)
                    ban_ptr = 0
                chunk = sup_pairs[sup_ptr : sup_ptr + args.sup_batch_size] + ban_pairs[ban_ptr : ban_ptr + args.bandit_batch_size]
                sup_ptr += args.sup_batch_size
                ban_ptr += args.bandit_batch_size

                batch = collate_tree_batch(
                    [c[0] for c in chunk],
                    local_window_radius=loc_rad,
                    pad_token_id=pad_id,
                    allow_state_to_single_q=False,
                    attention_mode="flat",
                    skip_dense_masks=use_flat_2d,
                    device=device,
                )
                _attach_rlcd_batch_fields(batch, chunk, sup_kd_weight=args.sup_kd_weight, device=device)
                sync_ctx = ddp_model.no_sync() if (is_ddp and ga < args.grad_accum - 1) else torch.enable_grad()
                with sync_ctx:
                    logits = ddp_model(batch)
                    loss, metrics = rlcd_loss_fn(
                        logits=logits,
                        opt_mask=batch["opt_valid"].bool(),
                        q_types=batch["q_types"].long(),
                        q_num_opts=batch["q_num_opts"].long(),
                        row_modes=batch["row_modes"],
                        targets=batch["sup_targets"],
                        actions=batch["rlcd_actions"],
                        outcomes=batch["rlcd_outcomes"],
                        propensities=batch["rlcd_propensities"],
                        ref_logits=batch["rlcd_ref_logits"],
                        has_ref_mask=batch["rlcd_has_ref"],
                        update_controllers=(ga == args.grad_accum - 1),
                    )
                    (loss / args.grad_accum).backward()
                    loss_val += float(loss.detach().item()) / args.grad_accum
                    n_s = float(metrics.get("n_supervised", 0.0))
                    n_b = float(metrics.get("n_bandit", 0.0))
                    local_n_sup += n_s
                    local_n_ban += n_b
                    local_clip_sum += float(metrics.get("ips_clip_frac", 0.0)) * n_b
                    local_ess_sum += float(metrics.get("ips_ess_ratio", 1.0)) * n_b
                    local_kl_sum += float(metrics.get("mean_kl_anchor", 0.0)) * n_b
                    last_metrics = metrics

            if is_ddp:
                agg = torch.tensor(
                    [local_n_sup, local_n_ban, local_clip_sum, local_ess_sum, local_kl_sum, loss_val],
                    dtype=torch.float64,
                    device=device,
                )
                dist.all_reduce(agg, op=dist.ReduceOp.SUM)
                g_n_sup, g_n_ban, g_clip_sum, g_ess_sum, g_kl_sum, g_loss_sum = [float(x) for x in agg.tolist()]
                loss_val = g_loss_sum / float(world_size)
            else:
                g_n_sup, g_n_ban = local_n_sup, local_n_ban
                g_clip_sum, g_ess_sum, g_kl_sum = local_clip_sum, local_ess_sum, local_kl_sum

            step_clip = g_clip_sum / max(1.0, g_n_ban)
            step_ess = g_ess_sum / max(1.0, g_n_ban)
            step_kl = g_kl_sum / max(1.0, g_n_ban)
            step_ratio = g_n_sup / max(1.0, g_n_ban)
            cum_ban += int(round(g_n_ban))
            ema_steps += 1
            debias = 1.0 - (ema_beta ** ema_steps)
            ema_clip = ema_beta * ema_clip + (1.0 - ema_beta) * step_clip
            ema_ess = ema_beta * ema_ess + (1.0 - ema_beta) * step_ess
            ema_kl = ema_beta * ema_kl + (1.0 - ema_beta) * step_kl
            sm_clip = ema_clip / debias
            sm_ess = ema_ess / debias
            sm_kl = ema_kl / debias

            last_metrics = {
                **last_metrics,
                "n_supervised": g_n_sup,
                "n_bandit": g_n_ban,
                "sup_to_bandit_ratio": step_ratio,
                "ips_clip_frac": step_clip,
                "ips_ess_ratio": step_ess,
                "mean_kl_anchor": step_kl,
                "ema_ips_clip_frac": sm_clip,
                "ema_ips_ess_ratio": sm_ess,
                "ema_mean_kl_anchor": sm_kl,
            }

            if step_ratio + 1e-9 < 2.0:
                raise RuntimeError(f"Supervision ratio < 2.0: {last_metrics}")

            halt_reason = 0.0
            if step_kl > 1.0:
                halt_reason = 3.0
            elif cum_ban >= 64:
                gh, _ = guardrails.should_halt(sm_clip, sm_ess)
                if gh:
                    halt_reason = 1.0 if sm_clip > guardrails.max_ips_clip_frac else 2.0
                elif cum_ban >= 128 and sm_kl > 0.25:
                    halt_reason = 3.0
            last_metrics["should_halt"] = 1.0 if halt_reason > 0.0 else 0.0
            last_metrics["halt_reason"] = halt_reason

            if halt_reason > 0.0:
                halt_triggered = True
                if is_main:
                    print(f"HALT GUARDRAIL TRIGGERED at step {global_step + 1}: {last_metrics}", flush=True)
                break

            gnorm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0).item())
            optimizer.step()
            if ema is not None:
                ema.update(model)
            global_step += 1

            if is_main and (global_step % args.log_every == 0 or global_step == total_steps):
                rec = {
                    "event": "train",
                    "step": global_step,
                    "total_steps": total_steps,
                    "loss": round(loss_val, 5),
                    "gnorm": round(gnorm, 3),
                    "mean_kl_anchor": round(step_kl, 5),
                    "kl_anchor_w": round(last_metrics.get("kl_anchor_weight", 0.0), 4),
                    "ips_clip_frac": round(step_clip, 4),
                    "ips_ess_ratio": round(step_ess, 4),
                    "ema_clip_frac": round(sm_clip, 4),
                    "ema_ess_ratio": round(sm_ess, 4),
                    "sup_to_bandit_ratio": round(step_ratio, 2),
                    "elapsed_s": round(time.perf_counter() - t0, 2),
                }
                with telem_path.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(rec) + "\n")
                print(
                    f"[step {global_step}/{total_steps}] loss={rec['loss']:.4f} kl={rec['mean_kl_anchor']:.4f} "
                    f"clip={rec['ips_clip_frac']:.4f}(ema={rec['ema_clip_frac']:.4f}) "
                    f"ess={rec['ips_ess_ratio']:.4f}(ema={rec['ema_ess_ratio']:.4f}) ratio={rec['sup_to_bandit_ratio']:.2f}",
                    flush=True,
                )

            if is_main and args.eval_every > 0 and global_step % args.eval_every == 0:
                assert ema is not None
                for idx_g, g in enumerate(ema.gammas):
                    vr = evaluate_items(
                        model, val_items, batch_size=32, pad_token_id=pad_id, device=device,
                        shadow=ema.shadows[idx_g], attention_mode="flat",
                    )
                    nll = float(vr["overall"]["soft_nll"])
                    print(f"[step {global_step} VAL ema={g}] acc={vr['overall']['accuracy']:.4f} kl={vr['overall']['kl']:.4f} nll={nll:.4f}", flush=True)
                    if nll < best_val_nll:
                        best_val_nll = nll
                        best_shadow = {k: v.detach().cpu().clone() for k, v in ema.shadows[idx_g].items()}
                ddp_model.train()

        if halt_triggered or (args.max_steps > 0 and global_step >= args.max_steps):
            break

    if is_main:
        assert ema is not None and best_shadow is not None
        for idx_g, g in enumerate(ema.gammas):
            vr = evaluate_items(
                model, val_items, batch_size=32, pad_token_id=pad_id, device=device,
                shadow=ema.shadows[idx_g], attention_mode="flat",
            )
            nll = float(vr["overall"]["soft_nll"])
            if nll < best_val_nll:
                best_val_nll = nll
                best_shadow = {k: v.detach().cpu().clone() for k, v in ema.shadows[idx_g].items()}

        save_dir = args.out_dir / "best_ema"
        with _temporary_shadow(model, best_shadow):
            model.save_pretrained(save_dir)
            tok.save_pretrained(save_dir)
        final_val = evaluate_items(
            model, val_items, batch_size=32, pad_token_id=pad_id, device=device,
            shadow=best_shadow, attention_mode="flat",
        )
        final_val.pop("_cache", None)
        summary = {
            "backbone": str(args.backbone),
            "steps": global_step,
            "halt_triggered": halt_triggered,
            "sup_stats": sup_stats,
            "ban_stats": ban_stats,
            "best_val_nll": round(best_val_nll, 5),
            "final_val": final_val,
            "checkpoint_dir": str(save_dir),
        }
        (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        print("RLCD_POLISH_COMPLETE:", json.dumps(final_val["overall"]), flush=True)

    if is_ddp:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
