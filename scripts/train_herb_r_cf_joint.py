#!/usr/bin/env python3
"""Paired counterfactual & whole-case contradiction trainer with replay anchoring.

Reads executable `(base, decisive_flip, irrelevant_perturbation)` triplets grouped by `cf_group_id`
and optimizes joint cross-entropy + `invariance_kl_loss` + `decisive_flip_margin_loss` +
`whole_case_contradiction_loss`, interleaved with replay micro-batches to protect DI skills.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import shutil
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Mapping, Sequence

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT / "src"))
if str(_REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT / "scripts"))

from preflight_loop_guard import is_toxic_row  # noqa: E402
from testforge.modeling.herb_foundation import parse_recurrence_blocks, parse_recurrence_steps  # noqa: E402
from testforge.modeling.herb_r_recurrent import HerbRRecurrentEncoder, load_herb_bundle_auto  # noqa: E402
from testforge.modeling.herb_v2_dual_encoder import (  # noqa: E402
    HerbV2DualEncoder,
    UnsupportedQuestionError,
    get_param_groups_with_zero_wd,
)
from testforge.training.counterfactual_loss import (  # noqa: E402
    decisive_flip_margin_loss,
    invariance_kl_loss,
    whole_case_contradiction_loss,
)


def _parse_json_maybe(val: Any) -> Any:
    if isinstance(val, str):
        try:
            return json.loads(val)
        except Exception:
            return val
    return val


def _unpack_gold(val: Any) -> str | None:
    if val is None:
        return None
    if isinstance(val, Mapping):
        for k in ("choice", "answer", "gold", "label", "value", "noul"):
            if k in val and val[k] is not None:
                val = val[k]
                break
        else:
            return None
    if isinstance(val, bool):
        return "yes" if val else "no"
    return str(val)


def _encode_item(
    tok: Any,
    marker_ids: Mapping[str, int],
    state: Any,
    qspec: Mapping[str, Any],
    gold_val: Any,
    *,
    max_len: int,
) -> dict[str, Any] | None:
    try:
        rec = HerbV2DualEncoder.encode_sequence(tok, marker_ids, state, qspec, max_len=max_len)
    except UnsupportedQuestionError:
        return None
    names = rec["names"]
    gstr = _unpack_gold(gold_val)
    if gstr is None:
        return None
    if gstr in names:
        gidx = names.index(gstr)
    elif rec["qtype"] == "noul":
        gl = gstr.strip().lower()
        if gl in ("true", "1", "1.0", "yes"):
            gidx = names.index("yes")
        elif gl in ("false", "0", "0.0", "no"):
            gidx = names.index("no")
        else:
            return None
    else:
        return None
    rec["gold_idx"] = gidx
    return rec


def load_cf_triplets(
    path: Path,
    tok: Any,
    marker_ids: Mapping[str, int],
    *,
    max_len: int = 2048,
) -> list[dict[str, Any]]:
    """Load and pretokenize intact `(base, decisive_flip, irrelevant_perturbation)` triplets."""
    grouped: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            row = json.loads(line)
            if is_toxic_row(row):
                raise RuntimeError(f"Toxic row detected in {path}: {row.get('id')}")
            meta = row.get("metadata") or {}
            gid = str(meta.get("cf_group_id") or "")
            rel = str(meta.get("cf_relation") or "")
            if not gid or rel not in ("base", "decisive_flip", "irrelevant_perturbation"):
                continue
            grouped[gid][rel] = row

    triplets: list[dict[str, Any]] = []
    for gid, parts in grouped.items():
        if set(parts.keys()) != {"base", "decisive_flip", "irrelevant_perturbation"}:
            continue
        enc_parts: dict[str, dict[str, Any]] = {}
        ok = True
        for rel, row in parts.items():
            qs = row["questions"]
            gold = row["gold"]
            q_order = list(qs.keys())
            q_recs: dict[str, dict[str, Any]] = {}
            for qk in q_order:
                rec = _encode_item(tok, marker_ids, row["state"], qs[qk], gold.get(qk), max_len=max_len)
                if rec is None:
                    ok = False
                    break
                q_recs[qk] = rec
            if not ok:
                break
            forbid_raw = (row.get("case_consistency_rules") or {}).get("forbidden_pairs") or []
            forbid_idx: list[tuple[int, int]] = []
            if forbid_raw and len(q_order) >= 2:
                n0 = q_recs[q_order[0]]["names"]
                n1 = q_recs[q_order[1]]["names"]
                for a_str, b_str in forbid_raw:
                    if a_str in n0 and b_str in n1:
                        forbid_idx.append((n0.index(a_str), n1.index(b_str)))
            enc_parts[rel] = {
                "q_order": q_order,
                "q_recs": q_recs,
                "forbidden_idx": forbid_idx,
            }
        if ok:
            triplets.append({"gid": gid, "parts": enc_parts})
    return triplets


def _extract_soft_probs(tp: Any, names: Sequence[str], qtype: str) -> list[float] | None:
    if isinstance(tp, Mapping):
        vals = []
        for nm in names:
            if qtype == "noul" and nm == "yes":
                v = tp.get("yes", tp.get("true", tp.get("True")))
            elif qtype == "noul" and nm == "no":
                v = tp.get("no", tp.get("false", tp.get("False")))
            else:
                v = tp.get(nm)
            vals.append(float(v) if v is not None else 0.0)
        sm = sum(vals)
        if sm > 1e-6:
            return [v / sm for v in vals]
    elif isinstance(tp, Sequence) and not isinstance(tp, (str, bytes)) and len(tp) == len(names):
        vals = [max(0.0, float(v)) for v in tp]
        sm = sum(vals)
        if sm > 1e-6:
            return [v / sm for v in vals]
    return None


def load_replay_items(
    paths: Sequence[Path],
    tok: Any,
    marker_ids: Mapping[str, int],
    *,
    cap: int = 8000,
    max_len: int = 2048,
    seed: int = 2001,
    shuffle_pool: bool = False,
) -> list[dict[str, Any]]:
    """Reservoir-sample clean replay examples across one or more JSONL files."""
    rng = random.Random(seed)
    pool: list[dict[str, Any]] = []
    seen = 0
    for path in paths:
        with Path(path).open("r", encoding="utf-8") as fh:
            for line in fh:
                if not line.strip():
                    continue
                row = json.loads(line)
                if is_toxic_row(row):
                    continue
                seen += 1
                if len(pool) < cap:
                    pool.append(row)
                else:
                    j = rng.randrange(seen)
                    if j < cap:
                        pool[j] = row
    if shuffle_pool and pool:
        rng.shuffle(pool)

    items: list[dict[str, Any]] = []
    for row in pool:
        state = _parse_json_maybe(row.get("state"))
        qs = _parse_json_maybe(row.get("questions"))
        gold_map = _parse_json_maybe(row.get("gold")) or _parse_json_maybe(row.get("expected")) or {}
        tp_raw = _parse_json_maybe(row.get("teacher_probs"))
        if isinstance(qs, Mapping):
            tp_map = tp_raw if isinstance(tp_raw, Mapping) else {}
            for qk, qspec in qs.items():
                if not isinstance(qspec, Mapping):
                    continue
                rec = _encode_item(tok, marker_ids, state, qspec, gold_map.get(qk), max_len=max_len)
                if rec is None:
                    continue
                rec["soft_probs"] = _extract_soft_probs(tp_map.get(qk), rec["names"], rec["qtype"])
                items.append(rec)
        else:
            qspec = row.get("question") if isinstance(row.get("question"), Mapping) else {
                "type": row.get("kind", row.get("type", "choice")),
                "instructions": row.get("instructions") if row.get("instructions") is not None else row.get("question"),
                "criteria": row.get("criteria") if row.get("criteria") is not None else (row.get("options") or row.get("levels")),
            }
            rec = _encode_item(tok, marker_ids, state, qspec, row.get("gold"), max_len=max_len)
            if rec is not None:
                rec["soft_probs"] = _extract_soft_probs(tp_raw, rec["names"], rec["qtype"])
                items.append(rec)
    return items


def _forward_batch(
    model: torch.nn.Module,
    raw_model: HerbV2DualEncoder,
    batch: Sequence[dict[str, Any]],
    *,
    device: torch.device,
    pad_id: int,
) -> list[list[torch.Tensor]]:
    max_w = max(len(r["ids"]) for r in batch)
    x = torch.full((len(batch), max_w), pad_id, dtype=torch.long)
    msk = torch.zeros((len(batch), max_w), dtype=torch.long)
    for i, r in enumerate(batch):
        l = len(r["ids"])
        x[i, :l] = torch.tensor(r["ids"], dtype=torch.long)
        msk[i, :l] = 1
    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
        if isinstance(raw_model, HerbRRecurrentEncoder):
            fwd_kwargs: dict[str, Any] = {"return_all_steps": True}
            if getattr(raw_model, "use_state_cosine_residual", False):
                fwd_kwargs["q_types"] = [r["qtype"] for r in batch]
            return model(
                x.to(device),
                msk.to(device),
                [r["q_pos"] for r in batch],
                [r["opt_pos"] for r in batch],
                [r["pool"] for r in batch],
                **fwd_kwargs,
            )
        return [
            model(
                x.to(device),
                msk.to(device),
                [r["q_pos"] for r in batch],
                [r["opt_pos"] for r in batch],
                [r["pool"] for r in batch],
            )
        ]


def _step_weights(n_steps: int) -> list[float]:
    if n_steps <= 1:
        return [1.0]
    w = [0.25 for _ in range(n_steps - 1)] + [1.0]
    tot = sum(w)
    return [x / tot for x in w]


def main() -> int:
    from contextlib import nullcontext

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--init-model", type=Path, required=True)
    ap.add_argument("--cf-train-jsonl", type=Path, required=True)
    ap.add_argument("--replay-jsonl", type=Path, nargs="+", default=None)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--steps", type=int, default=500)
    ap.add_argument("--triplets-per-step", type=int, default=2)
    ap.add_argument("--replay-batch-size", type=int, default=8)
    ap.add_argument("--replay-cap", type=int, default=8000)
    ap.add_argument("--encoder-lr", type=float, default=3.0e-6)
    ap.add_argument("--head-lr", type=float, default=2.0e-5)
    ap.add_argument("--w-flip", type=float, default=0.5)
    ap.add_argument("--w-inv", type=float, default=0.5)
    ap.add_argument("--w-contra", type=float, default=1.0)
    ap.add_argument("--w-replay", type=float, default=1.0)
    ap.add_argument("--max-len", type=int, default=2048)
    ap.add_argument("--override-recurrence-steps", type=int, default=0)
    ap.add_argument("--enable-state-cosine-residual", action="store_true")
    ap.add_argument("--state-cosine-proj-dim", type=int, default=128)
    ap.add_argument("--kl-anchor-weight", type=float, default=0.0)
    ap.add_argument("--kl-anchor-model", type=Path, default=None)
    ap.add_argument("--freeze-lower-layers", type=int, default=0)
    ap.add_argument("--mid-loop-blocks", default="", help="Optional MOBIUS-style mid-backbone recurrence blocks, e.g. '6-9,9-12,12-15'")
    ap.add_argument("--mid-loop-steps", default="0.5,0.5", help="Comma-separated Euler damping steps per looped block")
    ap.add_argument("--replay-shuffle", action="store_true")
    ap.add_argument("--replay-kd-alpha", type=float, default=0.0)
    ap.add_argument("--replay-kd-temp", type=float, default=1.25)
    ap.add_argument("--seed", type=int, default=2001)
    args = ap.parse_args()

    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    ddp = world_size > 1
    if ddp:
        if torch.cuda.is_available():
            torch.cuda.set_device(local_rank)
            dist.init_process_group(backend="nccl")
            device = torch.device(f"cuda:{local_rank}")
        else:
            dist.init_process_group(backend="gloo")
            device = torch.device("cpu")
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    torch.manual_seed(args.seed + rank * 997)
    rng = random.Random(args.seed + rank * 997)

    raw_model, tok, _ = load_herb_bundle_auto(args.init_model, device=device)
    if args.mid_loop_blocks:
        raw_model.cfg.recurrence_blocks = parse_recurrence_blocks(args.mid_loop_blocks)
        raw_model.cfg.recurrence_steps = parse_recurrence_steps(args.mid_loop_steps)
        raw_model.cfg.__post_init__()
        raw_model.encoder.config.recurrence_blocks = list(raw_model.cfg.recurrence_blocks)
        raw_model.encoder.config.recurrence_steps = list(raw_model.cfg.recurrence_steps)
    if args.override_recurrence_steps > 0 and isinstance(raw_model, HerbRRecurrentEncoder):
        raw_model.set_recurrence_steps(args.override_recurrence_steps)
    if args.enable_state_cosine_residual and isinstance(raw_model, HerbRRecurrentEncoder):
        if not getattr(raw_model, "use_state_cosine_residual", False):
            raw_model.enable_state_cosine_residual(proj_dim=args.state_cosine_proj_dim)

    if args.freeze_lower_layers > 0:
        for p in raw_model.encoder.embed_tokens.parameters():
            p.requires_grad = False
        for layer in raw_model.encoder.layers[: int(args.freeze_lower_layers)]:
            for p in layer.parameters():
                p.requires_grad = False

    anchor_model: HerbV2DualEncoder | None = None
    if args.kl_anchor_weight > 0.0:
        anchor_path = args.kl_anchor_model if args.kl_anchor_model is not None else args.init_model
        anchor_model, _, _ = load_herb_bundle_auto(
            anchor_path,
            device=device,
            dtype=torch.bfloat16 if device.type == "cuda" else torch.float32,
        )
        anchor_model.eval()
        for p in anchor_model.parameters():
            p.requires_grad = False

    raw_model.encoder.enable_gradient_checkpointing(True)
    raw_model.train()
    pad_id = int(getattr(tok, "pad_token_id", 0) or 0)

    all_triplets = load_cf_triplets(args.cf_train_jsonl, tok, raw_model.marker_ids, max_len=args.max_len)
    if not all_triplets:
        raise RuntimeError(f"Zero valid counterfactual triplets loaded from {args.cf_train_jsonl}")
    all_replay = (
        load_replay_items(
            args.replay_jsonl,
            tok,
            raw_model.marker_ids,
            cap=args.replay_cap,
            max_len=args.max_len,
            seed=args.seed,
            shuffle_pool=bool(args.replay_shuffle),
        )
        if args.replay_jsonl is not None
        else []
    )
    triplets = all_triplets[rank::world_size] if (ddp and len(all_triplets) >= world_size) else list(all_triplets)
    replay = all_replay[rank::world_size] if (ddp and all_replay and len(all_replay) >= world_size) else list(all_replay)
    if rank == 0:
        n_tot = sum(p.numel() for p in raw_model.parameters())
        n_tr = sum(p.numel() for p in raw_model.parameters() if p.requires_grad)
        rec_steps = getattr(raw_model, "recurrence_steps", 0)
        sc_res = getattr(raw_model, "use_state_cosine_residual", False)
        print(
            f"[DATA] world={world_size} total_triplets={len(all_triplets):,} local_triplets={len(triplets):,} "
            f"total_replay={len(all_replay):,} local_replay={len(replay):,} params={n_tot:,} trainable={n_tr:,} "
            f"recurrence_steps={rec_steps} state_cosine_res={sc_res} kl_anchor={args.kl_anchor_weight} freeze_lower={args.freeze_lower_layers}",
            flush=True,
        )

    model: torch.nn.Module = (
        DDP(raw_model, device_ids=[local_rank] if device.type == "cuda" else None, find_unused_parameters=True)
        if ddp
        else raw_model
    )

    opt = torch.optim.AdamW(
        get_param_groups_with_zero_wd(raw_model, encoder_lr=args.encoder_lr, head_lr=args.head_lr, weight_decay=0.01)
    )
    warmup = max(20, int(0.08 * args.steps))

    def _lr_lambda(step: int) -> float:
        if step < warmup:
            return float(step + 1) / float(warmup)
        prog = float(step - warmup) / float(max(1, args.steps - warmup))
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, _lr_lambda)

    t0 = time.perf_counter()
    acc_stats = {"ce": 0.0, "flip": 0.0, "inv": 0.0, "contra": 0.0, "replay": 0.0, "kl_anc": 0.0, "n": 0}
    cf_idx = 0
    rep_idx = 0
    rng.shuffle(triplets)
    if replay:
        rng.shuffle(replay)

    for step in range(1, args.steps + 1):
        opt.zero_grad(set_to_none=True)

        # 1. Sample triplets
        batch_triplets = []
        for _ in range(args.triplets_per_step):
            if cf_idx >= len(triplets):
                rng.shuffle(triplets)
                cf_idx = 0
            batch_triplets.append(triplets[cf_idx])
            cf_idx += 1

        flat_recs: list[dict[str, Any]] = []
        index_map: list[dict[str, dict[str, int]]] = []
        for tr in batch_triplets:
            tmap: dict[str, dict[str, int]] = {}
            for rel, pinfo in tr["parts"].items():
                rmap: dict[str, int] = {}
                for qk in pinfo["q_order"]:
                    rmap[qk] = len(flat_recs)
                    flat_recs.append(pinfo["q_recs"][qk])
                tmap[rel] = rmap
            index_map.append(tmap)

        out_steps = _forward_batch(model, raw_model, flat_recs, device=device, pad_id=pad_id)
        sw = _step_weights(len(out_steps))

        loss_ce = torch.zeros((), device=device, dtype=torch.float32)
        for s_wt, logits_list in zip(sw, out_steps):
            ce_items = [
                F.cross_entropy(
                    lg.float().unsqueeze(0),
                    torch.tensor([rec["gold_idx"]], device=device, dtype=torch.long),
                )
                for lg, rec in zip(logits_list, flat_recs)
            ]
            loss_ce = loss_ce + s_wt * torch.stack(ce_items).mean()

        final_lg = out_steps[-1]
        inv_terms: list[torch.Tensor] = []
        flip_terms: list[torch.Tensor] = []
        contra_terms: list[torch.Tensor] = []

        for tr, tmap in zip(batch_triplets, index_map):
            q_order = tr["parts"]["base"]["q_order"]
            for qk in q_order:
                ib = tmap["base"][qk]
                ii = tmap["irrelevant_perturbation"][qk]
                ifl = tmap["decisive_flip"][qk]
                inv_terms.append(invariance_kl_loss(final_lg[ib], final_lg[ii]))
                gb = flat_recs[ib]["gold_idx"]
                gf = flat_recs[ifl]["gold_idx"]
                if gf != gb:
                    flip_terms.append(decisive_flip_margin_loss(final_lg[ifl], gf, gb, margin=1.5))

            for rel, pinfo in tr["parts"].items():
                if pinfo["forbidden_idx"] and len(pinfo["q_order"]) >= 2:
                    i0 = tmap[rel][pinfo["q_order"][0]]
                    i1 = tmap[rel][pinfo["q_order"][1]]
                    contra_terms.append(
                        whole_case_contradiction_loss(final_lg[i0], final_lg[i1], pinfo["forbidden_idx"])
                    )

        loss_inv = torch.stack(inv_terms).mean() if inv_terms else torch.zeros((), device=device)
        loss_flip = torch.stack(flip_terms).mean() if flip_terms else torch.zeros((), device=device)
        loss_contra = torch.stack(contra_terms).mean() if contra_terms else torch.zeros((), device=device)
        loss_cf = (
            loss_ce
            + args.w_flip * loss_flip
            + args.w_inv * loss_inv
            + args.w_contra * loss_contra
        )
        sync_ctx = model.no_sync() if (ddp and replay) else nullcontext()
        with sync_ctx:
            loss_cf.backward()

        # 2. Interleaved Replay Anchor backward (+ optional Frozen-Anchor KL)
        rep_loss_val = 0.0
        kl_anc_val = 0.0
        if replay:
            rep_batch = []
            for _ in range(args.replay_batch_size):
                if rep_idx >= len(replay):
                    rng.shuffle(replay)
                    rep_idx = 0
                rep_batch.append(replay[rep_idx])
                rep_idx += 1
            rep_steps = _forward_batch(model, raw_model, rep_batch, device=device, pad_id=pad_id)
            rep_sw = _step_weights(len(rep_steps))
            loss_rep = torch.zeros((), device=device, dtype=torch.float32)
            for s_wt, logits_list in zip(rep_sw, rep_steps):
                r_items = []
                for lg, rec in zip(logits_list, rep_batch):
                    ce_i = F.cross_entropy(
                        lg.float().unsqueeze(0),
                        torch.tensor([rec["gold_idx"]], device=device, dtype=torch.long),
                    )
                    if rec["soft_probs"] is not None and args.replay_kd_alpha > 0.0:
                        tp = torch.tensor(rec["soft_probs"], device=device, dtype=torch.float32).clamp(min=1e-8)
                        tp = tp / tp.sum()
                        t_kd = float(args.replay_kd_temp)
                        if t_kd != 1.0:
                            t_dist = F.softmax(torch.log(tp) / t_kd, dim=-1)
                            kd_i = F.kl_div(F.log_softmax(lg.float() / t_kd, dim=-1), t_dist, reduction="sum") * (t_kd * t_kd)
                        else:
                            kd_i = F.kl_div(F.log_softmax(lg.float(), dim=-1), tp, reduction="sum")
                        a_kd = float(args.replay_kd_alpha)
                        r_items.append((1.0 - a_kd) * ce_i + a_kd * kd_i)
                    else:
                        r_items.append(ce_i)
                loss_rep = loss_rep + s_wt * torch.stack(r_items).mean()

            if anchor_model is not None and args.kl_anchor_weight > 0.0:
                with torch.no_grad():
                    anchor_lg = _forward_batch(anchor_model, anchor_model, rep_batch, device=device, pad_id=pad_id)[-1]
                kl_items = [
                    F.kl_div(
                        F.log_softmax(lg.float(), dim=-1),
                        F.softmax(alg.float(), dim=-1),
                        reduction="sum",
                    )
                    for lg, alg in zip(rep_steps[-1], anchor_lg)
                ]
                kl_anc = torch.stack(kl_items).mean()
                kl_anc_val = float(kl_anc.detach().item())
                loss_rep = loss_rep + args.kl_anchor_weight * kl_anc

            (args.w_replay * loss_rep).backward()
            rep_loss_val = float(loss_rep.detach().item())

        torch.nn.utils.clip_grad_norm_(raw_model.parameters(), 1.0)
        opt.step()
        sched.step()

        acc_stats["ce"] += float(loss_ce.detach().item())
        acc_stats["flip"] += float(loss_flip.detach().item())
        acc_stats["inv"] += float(loss_inv.detach().item())
        acc_stats["contra"] += float(loss_contra.detach().item())
        acc_stats["replay"] += rep_loss_val
        acc_stats["kl_anc"] += kl_anc_val
        acc_stats["n"] += 1

        if rank == 0 and (step % 50 == 0 or step == args.steps):
            n = max(1, acc_stats["n"])
            print(
                f"[STEP {step}/{args.steps}] ce={acc_stats['ce']/n:.4f} flip={acc_stats['flip']/n:.4f} "
                f"inv={acc_stats['inv']/n:.4f} contra={acc_stats['contra']/n:.4f} "
                f"replay={acc_stats['replay']/n:.4f} kl_anc={acc_stats['kl_anc']/n:.4f} elapsed={time.perf_counter()-t0:.1f}s",
                flush=True,
            )
            acc_stats = {"ce": 0.0, "flip": 0.0, "inv": 0.0, "contra": 0.0, "replay": 0.0, "kl_anc": 0.0, "n": 0}

    if rank == 0:
        raw_model.save_bundle(args.out_dir, tokenizer_src=args.init_model)
        cal_src = Path(args.init_model) / "calib.json"
        if cal_src.is_file():
            shutil.copy2(cal_src, args.out_dir / "calib.json")
        print(f"[DONE] Saved bundle to {args.out_dir} in {time.perf_counter()-t0:.1f}s", flush=True)
    if ddp:
        dist.barrier()
        dist.destroy_process_group()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
