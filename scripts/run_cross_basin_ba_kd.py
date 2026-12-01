#!/usr/bin/env python3
"""Cluster D (`herb150m_cross_basin_ba_kd_8gpu`) Live Cross-Basin Born-Again KD Trainer (#343/#362).

Performs live online cross-basin ensemble Born-Again distillation on a single 96 GB GPU:
  - Frozen Teacher A: `wise_a50` (43.21 fixed-1k, 100% decisive entity pairs, 77.42% H2)
                      or `v1.1.4` incumbent (43.03 full DI 0.3)
  - Frozen Teacher B: `ub_rerank_stage3b_r5/model/best_ema` (41.95 o4, Tools 59.25,
                      Home Appliance Simulator 21.59, RAGTruth 34.63, FinEntity 72.54)
  - Live Ensemble Teacher: `p_ens = w_a * P_A(T) + (1 - w_a) * P_B(T)` computed on the fly
    on every question (including dynamically permuted choice options — zero serialization loss!)
  - Protected Replay Mix (#343/#330):
      * `stage1/v19_stage1_820k_karpo_kd.parquet` (`BANKING77`/`CLINC150` intent + `PhishNChips`)
      * `stage2_ready/v20_stage2_260k_karpo_kd.parquet` (`API-Bank`/tool-calling + `RAGTruth`)
      * All 7 `stage3_ready/` Karpo-KD packs (strictly excluding `seed=9115` 300-row/file holdouts!)
      * `entity_other_v1/train.jsonl` (zero `eval_sealed.jsonl` leakage!)
      * `replay_longctx_48000.parquet` (`16K` state-machine/simulator & long-context replay!)
  - Auto-blends `wise_a50` & `wise_a70` against `v1.1.4` for immediate Pareto screening.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import shutil
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

os.environ["TORCH_DISABLE_NATIVE_JIT"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import numpy as np
import pyarrow.parquet as pq
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer

from testforge.modeling.decision_model import TypedDecisionModel, _has_flash_attn, _has_flex_attn
from testforge.training.dsbm_tournament import _load_safetensors_np_pure, _save_safetensors_np_pure
from testforge.training.losses import perm_consistency_kl_loss
from testforge.training.lwf_lab import (
    compute_sliced_distill_and_lwf_loss,
    freeze_model_below_layer,
    pack_length_bucketed_batches,
    resolve_collate_attention_mode,
)
from testforge.training.train_from_scratch import (
    DEFAULT_ZERO_WD_PATTERNS,
    build_optimizer_param_groups,
    collate_tree_batch,
    parse_tern_parquet_row,
    pretokenize_examples,
    resolve_prepend_bos,
    resolve_sep_token_id,
    wsd_lr_multiplier,
)

STAGE3_FILES: tuple[tuple[str, str], ...] = (
    ("v26_know_arts", "v26_knowledge_arts_120k_karpo_kd.parquet"),
    ("v38_pyexec", "v38_pyexec_32k_karpo_kd.parquet"),
    ("v39_arts_math", "v39_arts_math_60k_karpo_kd.parquet"),
    ("v41_causal", "v41_causal_clinical_sarcasm_musr_60k_karpo_kd.parquet"),
    ("v42_tools_arts", "v42_tools_retrieval_arts_60k_karpo_kd.parquet"),
    ("v43_esci_anli_wino", "v43_real_esci_anli_hella_wino_arts_60k_karpo_kd.parquet"),
    ("v45_real_causal_math", "v45_real_causal_halluc_math_irony_pref_60k_karpo_kd.parquet"),
)


def _split_disjoint(rows: Sequence[dict[str, Any]], *, holdout_n: int = 300, seed: int = 9115):
    idx = list(range(len(rows)))
    random.Random(seed).shuffle(idx)
    return [rows[i] for i in idx[:holdout_n]], [rows[i] for i in idx[holdout_n:]]


def _sample_parquet_rows(path: Path, n: int, rng: random.Random) -> list[dict[str, Any]]:
    """Reservoir/row-group subsampler avoiding loading full 820k tables when n << total."""
    pf = pq.ParquetFile(path)
    total = pf.metadata.num_rows
    if n <= 0 or total <= n:
        rows = pq.read_table(path).to_pylist()
        rng.shuffle(rows)
        return rows[:n] if n > 0 else rows
    n_rg = pf.num_row_groups
    rg_order = list(range(n_rg))
    rng.shuffle(rg_order)
    per_rg = max(1, (n // n_rg) + 256)
    picked: list[dict[str, Any]] = []
    for rg in rg_order:
        rg_rows = pf.read_row_group(rg).to_pylist()
        rng.shuffle(rg_rows)
        picked.extend(rg_rows[:per_rg])
        if len(picked) >= int(n * 1.15):
            break
    rng.shuffle(picked)
    return picked[:n]


def _load_entity_other_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for raw in path.read_text(encoding="utf-8").splitlines():
        if not raw.strip():
            continue
        r = json.loads(raw)
        if "questions" in r and "gold" in r:
            rows.append(r)
            continue
        opts = r.get("options") or r.get("criteria") or {}
        if not isinstance(opts, Mapping) or len(opts) < 2:
            continue
        kind = str(r.get("kind") or r.get("type") or "choice").lower()
        gold_key = r.get("gold_key") or r.get("answer") or r.get("label")
        probs = r.get("probabilities") or r.get("teacher_probs")
        if not isinstance(probs, Mapping) and gold_key is not None:
            probs = {str(k): (1.0 if str(k) == str(gold_key) else 0.0) for k in opts.keys()}
        if not isinstance(probs, Mapping):
            continue
        rows.append(
            {
                "id": str(r.get("id") or f"ent_{len(rows)}"),
                "source_family": str(r.get("workflow") or r.get("source_family") or "entity_other_v1"),
                "state": r.get("state"),
                "questions": json.dumps(
                    {
                        "q0": {
                            "type": kind,
                            "instructions": str(r.get("question") or r.get("instructions") or ""),
                            "criteria": {str(k): v for k, v in opts.items()},
                        }
                    }
                ),
                "gold": json.dumps({"q0": {"type": kind, "probabilities": {str(k): float(probs.get(k, 0.0)) for k in opts.keys()}}}),
            }
        )
    return rows


def compute_cross_basin_ensemble_kl(
    logits_student: torch.Tensor,
    logits_a: torch.Tensor,
    logits_b: torch.Tensor,
    q_num_opts: torch.Tensor,
    *,
    w_a: float = 0.50,
    tau: float = 1.5,
) -> torch.Tensor:
    """Computes exact temperature-scaled KL(w_a * P_A(T) + (1-w_a) * P_B(T) || P_student(T)).

    Handles both multi-option (`q_num_opts >= 2`, softmax over valid options) and
    binary `noul` (`q_num_opts == 1`, Bernoulli KL via sigmoid) cleanly in FP32.
    """
    zs = logits_student.float()
    za = logits_a.float()
    zb = logits_b.float()
    t = float(tau)
    wa = float(w_a)
    wb = 1.0 - wa
    q_count, k_max = zs.shape
    if q_count == 0:
        return zs.sum() * 0.0

    arange_k = torch.arange(k_max, device=zs.device).unsqueeze(0)
    valid_mask = arange_k < q_num_opts.unsqueeze(1)
    is_binary = q_num_opts <= 1

    losses: list[torch.Tensor] = []
    if (~is_binary).any():
        idx = ~is_binary
        vm = valid_mask[idx]
        neg_inf = torch.tensor(-1e9, device=zs.device, dtype=torch.float32)
        sa = torch.softmax(torch.where(vm, za[idx] / t, neg_inf), dim=-1)
        sb = torch.softmax(torch.where(vm, zb[idx] / t, neg_inf), dim=-1)
        p_ens = (wa * sa + wb * sb).clamp_min(1e-8)
        p_ens = torch.where(vm, p_ens, torch.zeros_like(p_ens))
        p_ens = p_ens / p_ens.sum(dim=-1, keepdim=True).clamp_min(1e-8)
        log_ps = F.log_softmax(torch.where(vm, zs[idx] / t, neg_inf), dim=-1)
        log_pe = torch.where(vm, torch.log(p_ens.clamp_min(1e-8)), torch.zeros_like(p_ens))
        kl_mc = torch.where(vm, p_ens * (log_pe - log_ps), torch.zeros_like(p_ens)).sum(dim=-1) * (t * t)
        losses.append(kl_mc)

    if is_binary.any():
        idx = is_binary
        pa = torch.sigmoid(za[idx, 0] / t)
        pb = torch.sigmoid(zb[idx, 0] / t)
        pe = (wa * pa + wb * pb).clamp(1e-6, 1.0 - 1e-6)
        log_ps1 = F.logsigmoid(zs[idx, 0] / t)
        log_ps0 = F.logsigmoid(-zs[idx, 0] / t)
        kl_bin = (
            pe * (torch.log(pe) - log_ps1) + (1.0 - pe) * (torch.log(1.0 - pe) - log_ps0)
        ) * (t * t)
        losses.append(kl_bin)

    return torch.cat(losses, dim=0).mean() if losses else (zs.sum() * 0.0)


def blend_wise_ft(base_dir: Path, cand_dir: Path, out_dir: Path, *, alpha: float) -> None:
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for p in sorted(base_dir.iterdir()):
        if p.is_file() and p.name not in ("model.safetensors", "joint_head.safetensors", "SHA256SUMS"):
            shutil.copy2(p, out_dir / p.name)
    for fname in ("model.safetensors", "joint_head.safetensors"):
        bp, cp = base_dir / fname, cand_dir / fname
        if not bp.is_file() or not cp.is_file():
            continue
        b_sd, b_dt = _load_safetensors_np_pure(bp)
        c_sd, _ = _load_safetensors_np_pure(cp)
        merged = {}
        for k, bv in b_sd.items():
            if k not in c_sd or bv.shape != c_sd[k].shape or not np.issubdtype(bv.dtype, np.floating):
                merged[k] = bv
                continue
            merged[k] = ((1.0 - alpha) * bv.astype(np.float64) + alpha * c_sd[k].astype(np.float64)).astype(bv.dtype)
        _save_safetensors_np_pure(merged, out_dir / fname, st_dtypes=b_dt)


def main() -> None:
    ap = argparse.ArgumentParser(description="Cluster D Cross-Basin Live Ensemble Born-Again KD Trainer")
    ap.add_argument("--arm-name", required=True)
    ap.add_argument("--data-dir", type=Path, required=True)
    ap.add_argument("--init-dir", type=Path, required=True, help="Student init checkpoint (wise_a50 / base_v114 / s3b)")
    ap.add_argument("--teacher-a-dir", type=Path, required=True, help="Teacher A (wise_a50 or v1.1.4)")
    ap.add_argument("--teacher-b-dir", type=Path, required=True, help="Teacher B (ub_rerank_stage3b_r5/model/best_ema)")
    ap.add_argument("--base-v114-dir", type=Path, required=True, help="Canonical v1.1.4 dir for *.py copy & WiSE-FT blend")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--teacher-a-weight", type=float, default=0.50)
    ap.add_argument("--beta-ba", type=float, default=0.65, help="Weight on cross-basin ensemble KL vs gold/Karpo loss")
    ap.add_argument("--tau-ba", type=float, default=1.5)
    ap.add_argument("--perm-weight", type=float, default=0.35)
    ap.add_argument("--stage1-rows", type=int, default=16000)
    ap.add_argument("--stage2-rows", type=int, default=16000)
    ap.add_argument("--stage3-per-file", type=int, default=4000)
    ap.add_argument("--replay-rows", type=int, default=18000)
    ap.add_argument("--entity-mult", type=int, default=2)
    ap.add_argument("--max-steps", type=int, default=1000)
    ap.add_argument("--freeze-below-layer", type=int, default=4)
    ap.add_argument("--encoder-lr", type=float, default=8.0e-6)
    ap.add_argument("--head-lr", type=float, default=4.0e-5)
    ap.add_argument("--max-seq-len", type=int, default=4096)
    ap.add_argument("--seed", type=int, default=4350)
    args = ap.parse_args()

    t0 = time.perf_counter()
    rng = random.Random(args.seed)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    args.out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Assemble Protected Replay + H2 + Entity Mix (#343/#330)
    target_rows: list[dict[str, Any]] = []
    # Protected Pillar 1: Stage 1 (BANKING77/CLINC150 intent + PhishNChips)
    s1_p = args.data_dir / "stage1/v19_stage1_820k_karpo_kd.parquet"
    if s1_p.is_file() and args.stage1_rows > 0:
        s1_take = _sample_parquet_rows(s1_p, args.stage1_rows, rng)
        target_rows.extend(s1_take)
        print(f"[{args.arm_name}] protected stage1 (BANKING77/PhishNChips): {len(s1_take)}", flush=True)

    # Protected Pillar 2: Stage 2 (API-Bank/tool-calling + RAGTruth)
    s2_p = args.data_dir / "stage2_ready/v20_stage2_260k_karpo_kd.parquet"
    if s2_p.is_file() and args.stage2_rows > 0:
        s2_take = _sample_parquet_rows(s2_p, args.stage2_rows, rng)
        target_rows.extend(s2_take)
        print(f"[{args.arm_name}] protected stage2 (API-Bank/RAGTruth): {len(s2_take)}", flush=True)

    # Pillar 3: All 7 stage3_ready H2 packs (strictly excluding seed=9115 300-row holdouts!)
    for tag, fname in STAGE3_FILES:
        p = args.data_dir / "stage3_ready" / fname
        if not p.is_file():
            continue
        all_rows = pq.read_table(p).to_pylist()
        _hold, tr = _split_disjoint(all_rows, holdout_n=300, seed=9115)
        rng.shuffle(tr)
        take = tr[: args.stage3_per_file]
        target_rows.extend(take)
        print(f"[{args.arm_name}] stage3 {tag}: {len(take)} (300 holdout excluded)", flush=True)

    # Pillar 4: entity_other_v1/train.jsonl (zero eval_sealed leakage!)
    ent_p = args.data_dir / "data_packs/entity_other_v1/train.jsonl"
    if ent_p.is_file() and args.entity_mult > 0:
        ent_rows = _load_entity_other_jsonl(ent_p)
        for _ in range(args.entity_mult):
            target_rows.extend(ent_rows)
        print(f"[{args.arm_name}] entity_other_v1: {len(ent_rows)} x {args.entity_mult}", flush=True)

    # Pillar 5: Long-context & 16K simulator replay
    rep_p = args.data_dir / "replay/replay_longctx_48000.parquet"
    replay_rows = _sample_parquet_rows(rep_p, args.replay_rows, rng) if rep_p.is_file() else []
    print(f"[{args.arm_name}] total target={len(target_rows)} replay={len(replay_rows)}", flush=True)

    # 2. Load Student + Frozen Cross-Basin Teachers A & B
    attn_impl = "flash_attention_2" if _has_flash_attn() else ("flex_attention" if _has_flex_attn() else "sdpa")
    tokenizer = AutoTokenizer.from_pretrained(str(args.base_v114_dir), trust_remote_code=True)

    def _load_tdm(path: Path) -> TypedDecisionModel:
        try:
            return TypedDecisionModel.from_hf_pretrained(str(path), trust_remote_code=True, attn_implementation=attn_impl).to(device)
        except TypeError:
            return TypedDecisionModel.from_hf_pretrained(str(path), trust_remote_code=True).to(device)

    model = _load_tdm(args.init_dir)
    if hasattr(model, "enable_gradient_checkpointing"):
        model.enable_gradient_checkpointing(True)
    teacher_a = _load_tdm(args.teacher_a_dir).eval()
    teacher_b = _load_tdm(args.teacher_b_dir).eval()
    for p in list(teacher_a.parameters()) + list(teacher_b.parameters()):
        p.requires_grad_(False)

    dc = model.decision_config
    render_format = str(getattr(dc, "render_format", "lean_start") or "lean_start")
    layout = str(getattr(dc, "layout", "state_first") or "state_first")
    pad_id = int(tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0)
    sep_id = resolve_sep_token_id(tokenizer, model.backbone_spec.model_type)
    bos_id = tokenizer.bos_token_id if tokenizer.bos_token_id is not None else tokenizer.cls_token_id
    need_bos = resolve_prepend_bos(model.backbone_spec.model_type, render_format)
    cal_a = list(getattr(dc, "cal_a", [0.0, 0.0, 0.0]) or [0.0, 0.0, 0.0])
    cal_b = list(getattr(dc, "cal_b", [0.0, 0.0, 0.0]) or [0.0, 0.0, 0.0])

    frozen_names = freeze_model_below_layer(model, args.freeze_below_layer)

    def _pretok(rows: Sequence[Mapping[str, Any]], perm_frac: float) -> list[Any]:
        exs: list[dict[str, Any]] = []
        for r in rows:
            parsed, _ = parse_tern_parquet_row(r, render_format=render_format)
            exs.extend(parsed)
        if not exs:
            return []
        pt, _ = pretokenize_examples(
            exs,
            tokenizer,
            max_seq_len=int(args.max_seq_len),
            pad_token_id=pad_id,
            sep_token_id=sep_id,
            bos_token_id=bos_id,
            render_format=render_format,
            layout=layout,
            permute_choice_options=True,
            perm_consistency_frac=float(perm_frac),
            seed=int(args.seed),
            prepend_bos=need_bos,
        )
        return pt

    pk_w = max(0.0, float(args.perm_weight))
    target_pt = _pretok(target_rows, 0.35 if pk_w > 0 else 0.0)
    replay_pt = _pretok(replay_rows, 0.0)
    combined: list[tuple[Any, bool]] = [(it, False) for it in target_pt] + [(it, True) for it in replay_pt]
    print(f"[{args.arm_name}] pretok target={len(target_pt)} replay={len(replay_pt)} frozen={len(frozen_names)}", flush=True)

    param_groups = build_optimizer_param_groups(
        model,
        encoder_lr=float(args.encoder_lr),
        head_lr=float(args.head_lr),
        llrd=0.86,
        encoder_weight_decay=0.01,
        head_weight_decay=0.01,
        zero_wd_patterns=DEFAULT_ZERO_WD_PATTERNS,
    )
    base_lrs = [float(g["lr"]) for g in param_groups]
    optimizer = torch.optim.AdamW(
        [{k: v for k, v in g.items() if k != "param_names"} for g in param_groups],
        betas=(0.9, 0.98),
        eps=1e-6,
        fused=(device.type == "cuda"),
    )
    polyak_shadow = {k: v.detach().clone().float() for k, v in model.state_dict().items() if v.is_floating_point()}

    win = model.backbone_spec.local_window_radius
    allow_s2q = bool(getattr(model.decision_config, "allow_state_to_single_q", False))
    batch_attn_mode = resolve_collate_attention_mode(str(getattr(dc, "sequence", "sequential")))
    actual_attn_impl = str(getattr(getattr(model.backbone, "config", None), "_attn_implementation", attn_impl))
    skip_dense_masks = (
        batch_attn_mode == "flat"
        and (actual_attn_impl in ("flash_attention_2", "flex_attention") or model.backbone_spec.model_type != "ultrabert")
    ) or (batch_attn_mode == "shared_flat" and actual_attn_impl == "flex_attention")

    model.train()
    optimizer.zero_grad(set_to_none=True)
    epoch_idx = 0
    packed = pack_length_bucketed_batches(combined, max_batch_size=16, max_tokens_per_batch=16384, seed=args.seed)
    b_ptr = 0
    grad_accum = 2
    hist_ba: list[float] = []
    hist_kd: list[float] = []

    for opt_step in range(int(args.max_steps)):
        for _ in range(grad_accum):
            if b_ptr >= len(packed):
                epoch_idx += 1
                packed = pack_length_bucketed_batches(
                    combined, max_batch_size=16, max_tokens_per_batch=16384, seed=args.seed + epoch_idx
                )
                b_ptr = 0
            pair_chunk = packed[b_ptr]
            b_ptr += 1
            chunk = [p[0] for p in pair_chunk]
            q_rep: list[bool] = []
            for it, is_rep in pair_chunk:
                q_rep.extend([is_rep] * len(it.resolved_targets))
            max_u = max(int(it.seq.unpadded_len) for it in chunk)
            pad_mult = (2048 if max_u > 8192 else (512 if max_u > 2048 else (256 if max_u > 512 else 64))) if skip_dense_masks else 64
            batch = collate_tree_batch(
                chunk,
                local_window_radius=win,
                pad_token_id=pad_id,
                pad_multiple=pad_mult,
                option_pad_multiple=4,
                allow_state_to_single_q=allow_s2q,
                attention_mode=batch_attn_mode,
                skip_dense_masks=skip_dense_masks,
                device=device,
            )
            is_rep_t = torch.tensor(q_rep, dtype=torch.bool, device=device)

            # Live Cross-Basin Ensemble Teacher forward (Teacher A + Teacher B in bf16)
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                za = teacher_a.forward_tree_batch(batch)
                zb = teacher_b.forward_tree_batch(batch)

            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                out_m = model(batch)
                logits_m = out_m[0] if isinstance(out_m, tuple) else out_m
                base_loss, _ = compute_sliced_distill_and_lwf_loss(
                    logits_m,
                    batch,
                    is_rep_t,
                    None,
                    distill_mode="temp_kl",
                    alpha_kd=0.78,
                    tau=1.8,
                    beta_lwf=0.0,
                    tau_lwf=2.0,
                    replay_kd_weight=0.5,
                )
                ba_kl = compute_cross_basin_ensemble_kl(
                    logits_m,
                    za,
                    zb,
                    batch["q_num_opts"],
                    w_a=float(args.teacher_a_weight),
                    tau=float(args.tau_ba),
                )
                perm_loss = logits_m.sum() * 0.0
                if pk_w > 0.0 and "perm_pair_ids" in batch:
                    p_sum, n_pp = perm_consistency_kl_loss(
                        logits_m, batch["q_num_opts"], batch["perm_pair_ids"], batch["perm_orig_idx"], tau=1.0
                    )
                    if n_pp > 0:
                        perm_loss = p_sum / float(n_pp)

            beta = float(args.beta_ba)
            tot_loss = (1.0 - beta) * base_loss + beta * ba_kl + pk_w * perm_loss
            (tot_loss / float(grad_accum)).backward()
            hist_ba.append(float(ba_kl.detach().item()))
            hist_kd.append(float(base_loss.detach().item()))

        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        mult_lr = wsd_lr_multiplier(opt_step, int(args.max_steps), warmup_frac=0.05, stable_frac=0.75, cooldown_profile="1-sqrt")
        for gi, grp in enumerate(optimizer.param_groups):
            grp["lr"] = base_lrs[gi] * mult_lr
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)

        d = 0.994
        with torch.no_grad():
            for k, v in model.state_dict().items():
                if k in polyak_shadow:
                    polyak_shadow[k].mul_(d).add_(v.detach().float(), alpha=(1.0 - d))

        if (opt_step + 1) % 100 == 0 or (opt_step + 1) == int(args.max_steps):
            print(
                f"[{args.arm_name}] step {opt_step+1}/{args.max_steps} elapsed={time.perf_counter()-t0:.1f}s "
                f"ba_kl={np.mean(hist_ba[-40:]):.4f} kd={np.mean(hist_kd[-40:]):.4f}",
                flush=True,
            )

    # Materialize Polyak EMA
    sd = {k: v.detach().clone() for k, v in model.state_dict().items()}
    for k, v in polyak_shadow.items():
        if k in sd:
            sd[k] = v.to(dtype=sd[k].dtype, device=sd[k].device)
    model.load_state_dict(sd, strict=True)

    raw_dir = args.out_dir / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    model.decision_config.cal_a = cal_a
    model.decision_config.cal_b = cal_b
    model.save_pretrained(raw_dir)
    tokenizer.save_pretrained(raw_dir)
    # Copy portable modeling_herb.py / handler.py / etc. from canonical v1.1.4!
    for py_f in args.base_v114_dir.glob("*.py"):
        if py_f.is_file():
            shutil.copy2(py_f, raw_dir / py_f.name)

    del teacher_a, teacher_b, model, optimizer, polyak_shadow
    if device.type == "cuda":
        torch.cuda.empty_cache()

    # Auto-blend WiSE-FT a50 and a70 against canonical v1.1.4
    blends = {}
    for a in (0.50, 0.70):
        bname = f"wise_a{int(round(a * 100))}"
        bdir = args.out_dir / bname
        blend_wise_ft(args.base_v114_dir, raw_dir, bdir, alpha=a)
        blends[bname] = str(bdir)

    summary = {
        "arm_name": args.arm_name,
        "init_dir": str(args.init_dir),
        "teacher_a_dir": str(args.teacher_a_dir),
        "teacher_b_dir": str(args.teacher_b_dir),
        "teacher_a_weight": args.teacher_a_weight,
        "beta_ba": args.beta_ba,
        "max_steps": args.max_steps,
        "freeze_below_layer": args.freeze_below_layer,
        "mean_ba_kl_last40": round(float(np.mean(hist_ba[-40:])), 5),
        "mean_kd_last40": round(float(np.mean(hist_kd[-40:])), 5),
        "raw_dir": str(raw_dir),
        "blends": blends,
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
    (args.out_dir / "arm_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"[{args.arm_name}] ALL DONE in {summary['elapsed_s']}s", flush=True)


if __name__ == "__main__":
    main()
