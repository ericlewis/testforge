#!/usr/bin/env python3
"""Multi-GPU / Parallel-Arm Trainer for `Herb-150M v2` (`QF-Dual`, `QF-Dual+ScalarMix`, `HybridSAB`).

Supports:
  - Question-First Dual Readout (`qf_dual`, `qf_dual_mix`) initialized cleanly from EITHER
    `dmis-lab/UltraBERT-150M` OR `ericlewis/herb-150m`
  - State-First `HybridSetAttentionHead` control (`herb_sab`) initialized from `ericlewis/herb-150m`
  - Dynamic token-budgeted length bucketing up to `max_len=32768` (never truncates mid-input; filters > max_len)
  - Mixed supervision: temperature-scaled Soft-KD KL when `teacher_probs` present + Cross-Entropy on `gold`
  - Uniform `noul` (`{"no", "yes"}`) and `choice`/`score` option marker alignment
  - DDP multi-GPU training OR single-GPU isolated arm launches via `CUDA_VISIBLE_DEVICES`
  - BF16 autocast with FP32 master weights & readout head + zero-WD parameter grouping
"""

from __future__ import annotations

import argparse
import contextlib
import dataclasses
import gzip
import json
import math
import os
import random
import shutil
import sys
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT / "src"))

from testforge.modeling.herb_foundation import parse_recurrence_blocks, parse_recurrence_steps
from testforge.modeling.herb_r_recurrent import HerbRRecurrentEncoder, load_herb_bundle_auto
from testforge.modeling.herb_v2_dual_encoder import (
    DEFAULT_MARKER_IDS,
    FULL_VOCAB_SIZE,
    HerbV2DualEncoder,
    UnsupportedQuestionError,
    build_herb_v2_config,
    get_param_groups_with_zero_wd,
    normalize_question_options,
    render_option_text,
    render_text,
)


def _iter_rows_any(path: Path, max_rows: int | None = None, *, rank: int = 0, world_size: int = 1):
    suf = "".join(path.suffixes).lower()
    count = 0
    idx = 0
    if ".parquet" in suf:
        import pyarrow.parquet as pq

        pf = pq.ParquetFile(str(path))
        for batch in pf.iter_batches(batch_size=4096):
            for row in batch.to_pylist():
                if max_rows is None and world_size > 1:
                    take = (idx % world_size) == rank
                    idx += 1
                    if not take:
                        continue
                yield row
                count += 1
                if max_rows and count >= max_rows:
                    return
    else:
        opener = gzip.open if suf.endswith(".gz") else open
        with opener(path, "rt", encoding="utf-8") as fh:
            for line in fh:
                if not line.strip():
                    continue
                if max_rows is None and world_size > 1:
                    take = (idx % world_size) == rank
                    idx += 1
                    if not take:
                        continue
                yield json.loads(line)
                count += 1
                if max_rows and count >= max_rows:
                    return


def _unpack_gold_value(gv: Any) -> str | None:
    if gv is None:
        return None
    if isinstance(gv, bool):
        return "yes" if gv else "no"
    if isinstance(gv, (int, float)):
        return "yes" if float(gv) >= 0.5 else "no"
    if isinstance(gv, Mapping):
        for k in ("choice", "label", "answer", "gold"):
            if gv.get(k) is not None:
                val = gv[k]
                if isinstance(val, bool):
                    return "yes" if val else "no"
                return str(val)
        if gv.get("noul") is not None:
            return "yes" if float(gv["noul"]) >= 0.5 else "no"
        probs = gv.get("probabilities")
        if isinstance(probs, Mapping) and probs:
            return str(max(probs, key=lambda k: float(probs[k])))
        return None
    return str(gv)


def _extract_examples_from_row(row: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Normalize heterogeneous Herb Parquet / Qwen4 KD / Synth JSONL rows into canonical items."""
    state = row.get("state")
    if state is None and "parts" in row and isinstance(row["parts"], list) and row["parts"]:
        state = row["parts"][0].get("text")
    if state is None:
        return []

    out: list[dict[str, Any]] = []

    # Case 1: flat row (`kind`/`type`, `instructions`/`question`, `criteria`/`options`, `gold`)
    if "instructions" in row or "question" in row:
        q = {
            "type": row.get("kind") or row.get("type") or "choice",
            "instructions": row.get("instructions") if row.get("instructions") is not None else row.get("question"),
            "criteria": row.get("criteria") if row.get("criteria") is not None else row.get("options"),
        }
        gold_str = _unpack_gold_value(row.get("gold") if row.get("gold") is not None else row.get("expected"))
        tprobs = row.get("teacher_probs")
        if isinstance(tprobs, str):
            try:
                tprobs = json.loads(tprobs)
            except Exception:
                tprobs = None
        if gold_str is not None or tprobs is not None:
            out.append({"state": state, "question": q, "gold": gold_str, "teacher_probs": tprobs})
        return out

    # Case 2: nested `questions` dict (Herb stage_decision_v1 / Qwen4 KD / DI format)
    qs = row.get("questions")
    if isinstance(qs, str):
        try:
            qs = json.loads(qs)
        except Exception:
            qs = None
    if not isinstance(qs, Mapping):
        return out

    gmap = row.get("gold")
    if isinstance(gmap, str):
        try:
            gmap = json.loads(gmap)
        except Exception:
            pass
    if not isinstance(gmap, Mapping):
        gmap = row.get("expected")
        if isinstance(gmap, str):
            try:
                gmap = json.loads(gmap)
            except Exception:
                gmap = {}
    if not isinstance(gmap, Mapping):
        gmap = {}

    tp_map = row.get("teacher_probs")
    if isinstance(tp_map, str):
        try:
            tp_map = json.loads(tp_map)
        except Exception:
            tp_map = {}
    if not isinstance(tp_map, Mapping):
        tp_map = {}

    for qk, qspec in qs.items():
        if not isinstance(qspec, Mapping):
            continue
        gold_str = _unpack_gold_value(gmap.get(qk))
        tp = tp_map.get(qk)
        if gold_str is None and tp is None:
            continue
        out.append({"state": state, "question": dict(qspec), "gold": gold_str, "teacher_probs": tp})
    return out


def pretokenize_examples(
    paths_and_caps: Sequence[tuple[Path, int | None, float]],
    tok: Any,
    marker_ids: Mapping[str, int],
    *,
    max_len: int,
    seed: int,
    rank: int = 0,
    world_size: int = 1,
    option_shuffle_prob: float = 0.0,
) -> list[dict[str, Any]]:
    """Load, normalize, deterministically shard by rank, and pretokenize items into memory."""
    rng = random.Random(seed + rank * 977)
    items: list[dict[str, Any]] = []
    skipped_len = 0
    skipped_bad = 0

    for path, cap, weight in paths_and_caps:
        if not path.exists():
            if rank == 0:
                print(f"[WARN] Missing input shard: {path}", flush=True)
            continue
        local_rows: list[dict[str, Any]] = []
        # Deterministic load & cap across ranks, or modulo-stream before json.loads when uncapped.
        if cap is not None:
            raw_pool = list(_iter_rows_any(path, max_rows=cap * 2))
            if len(raw_pool) > cap:
                rng.shuffle(raw_pool)
                raw_pool = raw_pool[:cap]
            if world_size > 1:
                raw_pool = raw_pool[rank::world_size]
        else:
            raw_pool = list(_iter_rows_any(path, max_rows=None, rank=rank, world_size=world_size))
        for r in raw_pool:
            for ex in _extract_examples_from_row(r):
                try:
                    q_spec = dict(ex["question"])
                    qt_raw = str(q_spec.get("type", q_spec.get("kind", "choice")) or "choice").strip().lower()
                    if option_shuffle_prob > 0.0 and qt_raw == "choice" and rng.random() < option_shuffle_prob:
                        crit = q_spec.get("criteria") if q_spec.get("criteria") is not None else q_spec.get("options")
                        if isinstance(crit, Mapping) and len(crit) > 1:
                            ks = list(crit.keys())
                            rng.shuffle(ks)
                            q_spec["criteria"] = {k: crit[k] for k in ks}
                        elif isinstance(crit, list) and len(crit) > 1:
                            ks = list(crit)
                            rng.shuffle(ks)
                            q_spec["criteria"] = ks
                    rec = HerbV2DualEncoder.encode_sequence(
                        tok,
                        marker_ids,
                        ex["state"],
                        q_spec,
                        max_len=max_len,
                    )
                except UnsupportedQuestionError:
                    skipped_len += 1
                    continue
                except Exception:
                    skipped_bad += 1
                    continue

                names = rec["names"]
                if len(names) < 2:
                    continue

                gold_idx = -1
                if ex["gold"] is not None:
                    g = str(ex["gold"]).strip()
                    if g in names:
                        gold_idx = names.index(g)
                    elif rec["qtype"] == "noul":
                        gl = g.lower()
                        target_lbl = None
                        if gl in ("true", "1", "1.0", "yes"):
                            target_lbl = "yes"
                        elif gl in ("false", "0", "0.0", "no"):
                            target_lbl = "no"
                        else:
                            try:
                                fv = float(gl)
                                if math.isfinite(fv):
                                    target_lbl = "yes" if fv >= 0.5 else "no"
                            except ValueError:
                                pass
                        if target_lbl is not None and target_lbl in names:
                            gold_idx = names.index(target_lbl)

                soft_probs: list[float] | None = None
                tp = ex["teacher_probs"]
                if isinstance(tp, Mapping):
                    vals = []
                    for nm in names:
                        if rec["qtype"] == "noul" and nm == "yes":
                            v = tp.get("yes", tp.get("true", tp.get("True")))
                        elif rec["qtype"] == "noul" and nm == "no":
                            v = tp.get("no", tp.get("false", tp.get("False")))
                        else:
                            v = tp.get(nm)
                        vals.append(float(v) if v is not None else 0.0)
                    s = sum(vals)
                    if s > 1e-6:
                        soft_probs = [v / s for v in vals]
                elif isinstance(tp, Sequence) and len(tp) == len(names):
                    vals = [max(0.0, float(v)) for v in tp]
                    s = sum(vals)
                    if s > 1e-6:
                        soft_probs = [v / s for v in vals]

                if gold_idx < 0 and soft_probs is None:
                    continue

                rec["gold_idx"] = gold_idx
                rec["soft_probs"] = soft_probs
                local_rows.append(rec)

        if weight > 1.0 and local_rows:
            whole = int(weight)
            frac = weight - whole
            extra = rng.sample(local_rows, int(len(local_rows) * frac)) if frac > 0 else []
            local_rows = local_rows * whole + extra
        elif 0.0 < weight < 1.0 and local_rows:
            k = max(1, int(len(local_rows) * weight))
            local_rows = rng.sample(local_rows, k)

        if rank == 0:
            est = f" (~{len(local_rows) * world_size:,} global)" if world_size > 1 else ""
            print(f"[DATA] {path.name}: kept_rank0={len(local_rows):,}{est} items (weight={weight})", flush=True)
        items.extend(local_rows)

    if rank == 0:
        print(f"[DATA] Total rank0 pretokenized={len(items):,} (skipped_len={skipped_len}, skipped_bad={skipped_bad})", flush=True)
    return items


def build_length_bucketed_batches(
    items: list[dict[str, Any]],
    *,
    max_tokens_per_batch: int = 24576,
    max_batch_size: int = 32,
    seed: int = 0,
    epoch: int = 0,
) -> list[list[dict[str, Any]]]:
    """Pack shuffled items by length so padding waste stays low and memory bounded."""
    rng = random.Random(seed * 1009 + epoch)
    bounds = (128, 256, 512, 1024, 2048, 4096, 5120, 6144, 8192, 16384, 32768)
    buckets: dict[int, list[dict[str, Any]]] = {b: [] for b in bounds}
    for it in items:
        l = len(it["ids"])
        for b in bounds:
            if l <= b:
                buckets[b].append(it)
                break

    batches: list[list[dict[str, Any]]] = []
    for b in bounds:
        pool = buckets[b]
        if not pool:
            continue
        rng.shuffle(pool)
        cur: list[dict[str, Any]] = []
        cur_max = 0
        for it in pool:
            l = len(it["ids"])
            new_max = max(cur_max, l)
            if cur and (new_max * (len(cur) + 1) > max_tokens_per_batch or len(cur) >= max_batch_size):
                batches.append(cur)
                cur = [it]
                cur_max = l
            else:
                cur.append(it)
                cur_max = new_max
        if cur:
            batches.append(cur)

    rng.shuffle(batches)
    return batches


def compute_batch_loss(
    model: nn.Module,
    batch: Sequence[dict[str, Any]],
    *,
    device: torch.device,
    pad_id: int,
    alpha_kd: float = 0.70,
    kd_temp: float = 1.25,
    bf16: bool = True,
    deep_sup_weights: Sequence[float] | None = None,
    anchor_model: nn.Module | None = None,
    kl_anchor_weight: float = 0.0,
) -> tuple[torch.Tensor, float]:
    max_w = max(len(r["ids"]) for r in batch)
    x = torch.full((len(batch), max_w), pad_id, dtype=torch.long)
    msk = torch.zeros((len(batch), max_w), dtype=torch.long)
    for i, r in enumerate(batch):
        l = len(r["ids"])
        x[i, :l] = torch.tensor(r["ids"], dtype=torch.long)
        msk[i, :l] = 1

    x_dev = x.to(device, non_blocking=True)
    msk_dev = msk.to(device, non_blocking=True)
    q_pos = [r["q_pos"] for r in batch]
    opt_pos = [r["opt_pos"] for r in batch]
    pool = [r["pool"] for r in batch]
    q_types = [r.get("qtype", "choice") for r in batch]

    raw_mod = model.module if hasattr(model, "module") else model
    use_q_types = bool(getattr(raw_mod, "use_state_cosine_residual", False))
    fwd_kwargs: dict[str, Any] = {"q_types": q_types} if use_q_types else {}

    use_deep = bool(deep_sup_weights)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=bf16 and device.type == "cuda"):
        if use_deep and isinstance(raw_mod, HerbRRecurrentEncoder):
            out_steps = model(
                x_dev,
                msk_dev,
                q_pos,
                opt_pos,
                pool,
                return_all_steps=True,
                **fwd_kwargs,
            )
        else:
            out_steps = [
                model(
                    x_dev,
                    msk_dev,
                    q_pos,
                    opt_pos,
                    pool,
                    **fwd_kwargs,
                )
            ]

    if len(out_steps) == 1:
        step_weights = [1.0]
    else:
        w = list(deep_sup_weights or [])
        if len(w) != len(out_steps):
            w = [float(i + 1) / float(len(out_steps)) for i in range(len(out_steps))]
        ws = sum(w) or 1.0
        step_weights = [float(v) / ws for v in w]

    step_losses: list[torch.Tensor] = []
    correct = 0
    total_acc = 0
    for step_idx, logits_list in enumerate(out_steps):
        is_last = step_idx == (len(out_steps) - 1)
        losses: list[torch.Tensor] = []
        for r, lg in zip(batch, logits_list):
            g = r["gold_idx"]
            sp = r["soft_probs"]
            l_ce = None
            l_kd = None
            if g >= 0:
                l_ce = F.cross_entropy(lg.unsqueeze(0), torch.tensor([g], device=device, dtype=torch.long))
                if is_last:
                    if int(lg.argmax().item()) == g:
                        correct += 1
                    total_acc += 1
            if sp is not None:
                t_prob = torch.tensor(sp, device=device, dtype=torch.float32).clamp(min=1e-8)
                t_prob = t_prob / t_prob.sum()
                if kd_temp != 1.0:
                    t_logits = torch.log(t_prob) / kd_temp
                    t_dist = F.softmax(t_logits, dim=-1)
                    s_log_p = F.log_softmax(lg / kd_temp, dim=-1)
                    l_kd = F.kl_div(s_log_p, t_dist, reduction="sum") * (kd_temp * kd_temp)
                else:
                    l_kd = F.kl_div(F.log_softmax(lg, dim=-1), t_prob, reduction="sum")

            if l_ce is not None and l_kd is not None:
                losses.append(alpha_kd * l_kd + (1.0 - alpha_kd) * l_ce)
            elif l_kd is not None:
                losses.append(l_kd)
            elif l_ce is not None:
                losses.append(l_ce)

        if losses:
            step_losses.append(step_weights[step_idx] * torch.stack(losses).mean())

    loss = sum(step_losses) if step_losses else torch.tensor(0.0, device=device, requires_grad=True)
    if anchor_model is not None and kl_anchor_weight > 0.0 and out_steps and out_steps[-1]:
        anc_kwargs: dict[str, Any] = {"q_types": q_types} if getattr(anchor_model, "use_state_cosine_residual", False) else {}
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=bf16 and device.type == "cuda"):
            anc_out = anchor_model(x_dev, msk_dev, q_pos, opt_pos, pool, **anc_kwargs)
            anchor_lg = anc_out[-1] if isinstance(anc_out, list) and anc_out and isinstance(anc_out[0], list) else anc_out
        kl_items = [
            F.kl_div(
                F.log_softmax(lg.float(), dim=-1),
                F.softmax(alg.float(), dim=-1),
                reduction="sum",
            )
            for lg, alg in zip(out_steps[-1], anchor_lg)
        ]
        if kl_items:
            loss = loss + float(kl_anchor_weight) * torch.stack(kl_items).mean()
    acc = (correct / total_acc) if total_acc > 0 else 0.0
    return loss, acc


def parse_input_spec(spec: str) -> tuple[Path, int | None, float]:
    """Parse `PATH[:CAP[:WEIGHT]]` input spec."""
    parts = spec.split(":")
    p = Path(parts[0]).expanduser()
    cap = int(parts[1]) if len(parts) > 1 and parts[1] else None
    w = float(parts[2]) if len(parts) > 2 and parts[2] else 1.0
    return p, cap, w


def main() -> int:
    ap = argparse.ArgumentParser(description="Train Herb-150M v2 Question-First Dual-Readout model.")
    ap.add_argument("--init-model", required=True, help="dmis-lab/UltraBERT-150M or ericlewis/herb-150m or local bundle")
    ap.add_argument("--tokenizer-from", default=None, help="Optional tokenizer source (defaults to --init-model)")
    ap.add_argument("--inputs", nargs="+", required=True, help="Input files as PATH[:CAP[:WEIGHT]]")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--arch", choices=["qf_dual", "herb_r"], default="qf_dual")
    ap.add_argument("--use-scalar-mix", action="store_true")
    ap.add_argument("--recurrence-steps", type=int, default=4)
    ap.add_argument("--recurrence-dim", type=int, default=512)
    ap.add_argument("--recurrence-heads", type=int, default=8)
    ap.add_argument("--recurrence-ffn-dim", type=int, default=1024)
    ap.add_argument("--unshared-recurrence", action="store_true")
    ap.add_argument("--freeze-backbone", action="store_true")
    ap.add_argument("--freeze-base-head", action="store_true")
    ap.add_argument("--enable-state-cosine-residual", action="store_true")
    ap.add_argument("--state-cosine-proj-dim", type=int, default=128)
    ap.add_argument("--freeze-lower-layers", type=int, default=0)
    ap.add_argument("--mid-loop-blocks", default="", help="Optional MOBIUS-style mid-backbone recurrence blocks, e.g. '6-9,9-12,12-15'")
    ap.add_argument("--mid-loop-steps", default="0.5,0.5", help="Comma-separated Euler damping steps per looped block")
    ap.add_argument("--kl-anchor-weight", type=float, default=0.0)
    ap.add_argument("--kl-anchor-model", default=None)
    ap.add_argument("--deep-sup-weights", default="0.1,0.2,0.3,1.0", help="Comma-separated weights for recurrence step supervision")
    ap.add_argument("--option-shuffle-prob", type=float, default=0.0, help="Randomly shuffle categorical option order during pretokenization")
    ap.add_argument("--head-warmup-steps", type=int, default=0, help="Hold encoder LR at 0 for first N opt steps before unfreezing")
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--max-len", type=int, default=4096)
    ap.add_argument("--max-tokens-per-batch", type=int, default=24576)
    ap.add_argument("--max-batch-size", type=int, default=32)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--encoder-lr", type=float, default=4e-5)
    ap.add_argument("--head-lr", type=float, default=3e-4)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--warmup-frac", type=float, default=0.05)
    ap.add_argument("--alpha-kd", type=float, default=0.70)
    ap.add_argument("--kd-temp", type=float, default=1.25)
    ap.add_argument("--seed", type=int, default=101)
    ap.add_argument("--gradient-checkpointing", action="store_true")
    ap.add_argument("--save-every-steps", type=int, default=0)
    ap.add_argument("--log-every", type=int, default=50)
    ap.add_argument("--out-dtype", choices=["float32", "bfloat16"], default="float32")
    args = ap.parse_args()

    # Optional DDP init
    ddp = "RANK" in os.environ and "WORLD_SIZE" in os.environ and int(os.environ["WORLD_SIZE"]) > 1
    rank = 0
    world_size = 1
    local_rank = 0
    if ddp:
        dist.init_process_group(backend="nccl")
        rank = dist.get_rank()
        world_size = dist.get_world_size()
        local_rank = int(os.environ.get("LOCAL_RANK", rank))
        torch.cuda.set_device(local_rank)
        device = torch.device("cuda", local_rank)
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    torch.manual_seed(args.seed + rank)
    random.seed(args.seed + rank)
    np.random.seed(args.seed + rank)

    from transformers import AutoConfig, AutoTokenizer

    tok_src = args.tokenizer_from or args.init_model
    tok = AutoTokenizer.from_pretrained(tok_src, trust_remote_code=True)
    src_cfg = AutoConfig.from_pretrained(args.init_model, trust_remote_code=True).to_dict()
    cfg = build_herb_v2_config(src_cfg, vocab_size=FULL_VOCAB_SIZE)
    if args.mid_loop_blocks:
        cfg.recurrence_blocks = parse_recurrence_blocks(args.mid_loop_blocks)
        cfg.recurrence_steps = parse_recurrence_steps(args.mid_loop_steps)
        cfg.__post_init__()

    if args.arch == "herb_r":
        model: HerbV2DualEncoder = HerbRRecurrentEncoder(
            cfg,
            proj_dim=256,
            use_scalar_mix=args.use_scalar_mix,
            d_r=args.recurrence_dim,
            n_heads=args.recurrence_heads,
            ffn_dim=args.recurrence_ffn_dim,
            recurrence_steps=args.recurrence_steps,
            unshared_recurrence=args.unshared_recurrence,
        )
    else:
        model = HerbV2DualEncoder(cfg, proj_dim=256, use_scalar_mix=args.use_scalar_mix)
    init_stats = model.initialize_from_backbone(args.init_model, seed=args.seed)
    if args.enable_state_cosine_residual and isinstance(model, HerbRRecurrentEncoder):
        if not getattr(model, "use_state_cosine_residual", False):
            model.enable_state_cosine_residual(proj_dim=args.state_cosine_proj_dim)
    if args.freeze_backbone:
        for p in model.encoder.parameters():
            p.requires_grad = False
    elif args.freeze_lower_layers > 0:
        for p in model.encoder.embed_tokens.parameters():
            p.requires_grad = False
        for layer in model.encoder.layers[: int(args.freeze_lower_layers)]:
            for p in layer.parameters():
                p.requires_grad = False
    if args.freeze_base_head:
        for attr in ("norm", "w_o", "w_q", "w_p", "cls_mlp", "log_tau"):
            mod = getattr(model, attr, None)
            if isinstance(mod, nn.Parameter):
                mod.requires_grad = False
            elif isinstance(mod, nn.Module):
                for p in mod.parameters():
                    p.requires_grad = False
    if args.gradient_checkpointing and not args.freeze_backbone:
        model.encoder.enable_gradient_checkpointing(True)
    model = model.to(device)

    anchor_model: nn.Module | None = None
    if args.kl_anchor_weight > 0.0:
        anchor_ref = args.kl_anchor_model or args.init_model
        anchor_model, _, _ = load_herb_bundle_auto(
            anchor_ref,
            device=device,
            dtype=torch.bfloat16 if device.type == "cuda" else torch.float32,
        )
        anchor_model.eval()
        for p in anchor_model.parameters():
            p.requires_grad = False

    if rank == 0:
        n_tot = sum(p.numel() for p in model.parameters())
        n_tr = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(
            f"[INIT] arch={args.arch} model={args.init_model} scalar_mix={args.use_scalar_mix} "
            f"freeze={args.freeze_backbone} freeze_lower={args.freeze_lower_layers} "
            f"sc_res={getattr(model, 'use_state_cosine_residual', False)} kl_anchor={args.kl_anchor_weight} "
            f"params={n_tot:,} trainable={n_tr:,} stats={init_stats}",
            flush=True,
        )

    need_find_unused = bool((args.use_scalar_mix or args.freeze_backbone or args.arch == "herb_r") and ddp)
    train_mod: nn.Module = (
        nn.parallel.DistributedDataParallel(
            model,
            device_ids=[local_rank],
            find_unused_parameters=need_find_unused,
        )
        if ddp
        else model
    )

    specs = [parse_input_spec(s) for s in args.inputs]
    items = pretokenize_examples(
        specs,
        tok,
        model.marker_ids,
        max_len=args.max_len,
        seed=args.seed,
        rank=rank,
        world_size=world_size,
        option_shuffle_prob=args.option_shuffle_prob,
    )

    param_groups = get_param_groups_with_zero_wd(
        model,
        encoder_lr=args.encoder_lr,
        head_lr=args.head_lr,
        weight_decay=args.weight_decay,
    )
    opt = torch.optim.AdamW(param_groups, betas=(0.9, 0.98), eps=1e-8)

    pad_id = int(getattr(tok, "pad_token_id", 0) or 0)
    local_micro_per_ep = max(1, len(build_length_bucketed_batches(items, max_tokens_per_batch=args.max_tokens_per_batch, max_batch_size=args.max_batch_size, seed=args.seed, epoch=0)))
    if ddp:
        t_len = torch.tensor([local_micro_per_ep], device=device, dtype=torch.long)
        dist.all_reduce(t_len, op=dist.ReduceOp.MIN)
        total_micro_per_ep = int(t_len.item())
    else:
        total_micro_per_ep = local_micro_per_ep
    total_opt_steps = max(1, (total_micro_per_ep * args.epochs) // max(1, args.grad_accum))
    warmup_steps = max(10, int(total_opt_steps * args.warmup_frac))

    def _make_lr_lambda(is_enc_group: bool):
        def _fn(step: int) -> float:
            if is_enc_group and args.head_warmup_steps > 0 and step < args.head_warmup_steps:
                return 0.0
            eff_step = step - (args.head_warmup_steps if is_enc_group else 0)
            eff_tot = max(1, total_opt_steps - (args.head_warmup_steps if is_enc_group else 0))
            eff_warm = max(5, min(warmup_steps, eff_tot // 3))
            if eff_step < eff_warm:
                return float(eff_step + 1) / float(eff_warm)
            prog = float(eff_step - eff_warm) / float(max(1, eff_tot - eff_warm))
            return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))
        return _fn

    lr_lambdas = [_make_lr_lambda(abs(pg["lr"] - float(args.encoder_lr)) < 1e-12 and not args.freeze_backbone) for pg in param_groups]
    scheduler = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambdas)
    deep_w = [float(v) for v in args.deep_sup_weights.split(",") if v.strip()] if args.deep_sup_weights else None

    t0 = time.perf_counter()
    opt_step = 0
    micro_step = 0
    running_loss = 0.0
    running_acc = 0.0
    train_mod.train()

    for ep in range(args.epochs):
        batches = build_length_bucketed_batches(
            items,
            max_tokens_per_batch=args.max_tokens_per_batch,
            max_batch_size=args.max_batch_size,
            seed=args.seed,
            epoch=ep,
        )
        if ddp:
            t_b = torch.tensor([len(batches)], device=device, dtype=torch.long)
            dist.all_reduce(t_b, op=dist.ReduceOp.MIN)
            batches = batches[: int(t_b.item())]
        for batch in batches:
            micro_step += 1
            sync_ctx = train_mod.no_sync() if (ddp and micro_step % args.grad_accum != 0) else contextlib.nullcontext()
            with sync_ctx:
                loss, acc = compute_batch_loss(
                    train_mod,
                    batch,
                    device=device,
                    pad_id=pad_id,
                    alpha_kd=args.alpha_kd,
                    kd_temp=args.kd_temp,
                    deep_sup_weights=deep_w if args.arch == "herb_r" else None,
                    anchor_model=anchor_model,
                    kl_anchor_weight=args.kl_anchor_weight,
                )
                (loss / float(args.grad_accum)).backward()
            running_loss += float(loss.detach().item())
            running_acc += float(acc)

            if micro_step % args.grad_accum == 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                scheduler.step()
                opt.zero_grad(set_to_none=True)
                opt_step += 1

                if rank == 0 and opt_step % args.log_every == 0:
                    dt = time.perf_counter() - t0
                    denom = args.log_every * args.grad_accum
                    print(
                        f"[EP {ep + 1}/{args.epochs}] step={opt_step}/{total_opt_steps} "
                        f"loss={running_loss / denom:.4f} acc={running_acc / denom:.4f} "
                        f"lr={scheduler.get_last_lr()[0]:.2e} tau={float(model.log_tau.exp().item()):.4f} elapsed={dt:.1f}s",
                        flush=True,
                    )
                    running_loss = 0.0
                    running_acc = 0.0

                if rank == 0 and args.save_every_steps > 0 and opt_step % args.save_every_steps == 0:
                    out_dtype = torch.bfloat16 if args.out_dtype == "bfloat16" else torch.float32
                    model.save_bundle(
                        args.out_dir / f"step_{opt_step}",
                        tok_src,
                        dtype=out_dtype,
                        extra_meta={"seed": args.seed, "step": opt_step, "epochs": args.epochs},
                    )

    if ddp:
        dist.barrier()

    if rank == 0:
        out_dtype = torch.bfloat16 if args.out_dtype == "bfloat16" else torch.float32
        model.save_bundle(
            args.out_dir,
            tok_src,
            dtype=out_dtype,
            extra_meta={
                "seed": args.seed,
                "epochs": args.epochs,
                "opt_steps": opt_step,
                "init_model": args.init_model,
                "use_scalar_mix": args.use_scalar_mix,
                "elapsed_s": round(time.perf_counter() - t0, 2),
            },
        )
        print(f"[DONE] Saved bundle to {args.out_dir} in {time.perf_counter() - t0:.1f}s", flush=True)

    if ddp:
        dist.destroy_process_group()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
