#!/usr/bin/env python3
"""Cluster E (`herb150m_di435_targeted_8gpu`) Domain-Routed 3-Teacher Cross-Basin Born-Again KD Trainer (#411/#414).

Targets breaking `43.3–43.5+` Official Full 140,178-row DI 0.3 while preserving `95%+ Demo01`,
`79%+ H2`, and `6/6` release gates by fixing the exact regressions pinpointed in `#406`/`#419`:
  - `[3] API-Bank (-3.21pp)` & `[2] ToolRet (-0.99pp)` -> `3x` `stage2_ready/v20_stage2_260k` + `v55_gen4_v47_alltypes_allow380_500k`
  - `[22] POP909-CL (-2.65pp)`, `[21] Humicroedit (-1.67pp)`, `[43] CRUXEval (-1.40pp)` -> `v37_arts_knowledge_prog_80k` + `v55`
  - `[9] Home appliance (-1.14pp)` -> `v36_universal_statemachine_96k` + `replay_longctx_48000`
  - `[56] PhishNChips (-1.35pp)` -> `stage1/v19_stage1_820k_karpo_kd`
  - **Domain-Routed 3-Teacher Live Ensemble KD:**
      * Protected DI 0.3 rows (`stage1`, `stage2`, `v55`, `v36`, `v37`, `replay_longctx`):
        `w_a * P(v1.1.4) + (1 - w_a) * P(ub_rerank_stage3b_r5)` — ZERO `wise_a50` `API-Bank` drag!
      * H2 + Entity rows (`stage3_ready` `v26..v45` disjoint of `seed=9115` holdout, `entity_other_v1/train.jsonl`):
        `w_c * P(cluster_d_winner) + (1 - w_c) * P(v1.1.4)` — full `95.45% Demo01` + `79.25% H2` + `75%` paired transfer!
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
                "gold": json.dumps(
                    {"q0": {"type": kind, "probabilities": {str(k): float(probs.get(k, 0.0)) for k in opts.keys()}}}
                ),
            }
        )
    return rows


def compute_domain_routed_ensemble_kl(
    logits_student: torch.Tensor,
    logits_a: torch.Tensor,
    logits_b: torch.Tensor,
    q_num_opts: torch.Tensor,
    *,
    logits_c: torch.Tensor | None = None,
    is_h2_entity: torch.Tensor | None = None,
    w_a: float = 0.65,
    w_c: float = 0.70,
    tau: float = 1.5,
) -> torch.Tensor:
    """Computes temperature-scaled ensemble KL with optional per-question domain routing.

    - Protected DI 0.3 questions (`is_h2_entity == False`):
        `p_ens = w_a * P_A(T) + (1 - w_a) * P_B(T)` (e.g., `v1.1.4 + s3b` — full `API-Bank`/`Tools`/`Arts`!)
    - H2 / Entity questions (`is_h2_entity == True`, when `logits_c` is provided):
        `p_ens = w_c * P_C(T) + (1 - w_c) * P_A(T)` (e.g., `cluster_d_winner + v1.1.4` — full `Demo01`/`H2`!)
    """
    zs = logits_student.float()
    za = logits_a.float()
    zb = logits_b.float()
    zc = logits_c.float() if logits_c is not None else None
    t = float(tau)
    q_count, k_max = zs.shape
    if q_count == 0:
        return zs.sum() * 0.0

    arange_k = torch.arange(k_max, device=zs.device).unsqueeze(0)
    valid_mask = arange_k < q_num_opts.unsqueeze(1)
    is_binary = q_num_opts <= 1
    route_c = (
        is_h2_entity.to(device=zs.device, dtype=torch.bool)
        if (zc is not None and is_h2_entity is not None)
        else torch.zeros(q_count, dtype=torch.bool, device=zs.device)
    )

    losses: list[torch.Tensor] = []
    if (~is_binary).any():
        idx = ~is_binary
        vm = valid_mask[idx]
        neg_inf = torch.tensor(-1e9, device=zs.device, dtype=torch.float32)
        sa = torch.softmax(torch.where(vm, za[idx] / t, neg_inf), dim=-1)
        sb = torch.softmax(torch.where(vm, zb[idx] / t, neg_inf), dim=-1)
        p_prot = (float(w_a) * sa + (1.0 - float(w_a)) * sb).clamp_min(1e-8)
        if zc is not None:
            sc = torch.softmax(torch.where(vm, zc[idx] / t, neg_inf), dim=-1)
            p_h2 = (float(w_c) * sc + (1.0 - float(w_c)) * sa).clamp_min(1e-8)
            rc = route_c[idx].unsqueeze(1)
            p_ens = torch.where(rc, p_h2, p_prot)
        else:
            p_ens = p_prot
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
        pe_prot = (float(w_a) * pa + (1.0 - float(w_a)) * pb).clamp(1e-6, 1.0 - 1e-6)
        if zc is not None:
            pc = torch.sigmoid(zc[idx, 0] / t)
            pe_h2 = (float(w_c) * pc + (1.0 - float(w_c)) * pa).clamp(1e-6, 1.0 - 1e-6)
            pe = torch.where(route_c[idx], pe_h2, pe_prot)
        else:
            pe = pe_prot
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
    ap = argparse.ArgumentParser(description="Cluster E Domain-Routed 3-Teacher DI 43.5+ Trainer")
    ap.add_argument("--arm-name", required=True)
    ap.add_argument("--data-dir", type=Path, required=True)
    ap.add_argument("--init-dir", type=Path, required=True)
    ap.add_argument("--teacher-a-dir", type=Path, required=True, help="Primary DI 0.3 anchor teacher (v1.1.4)")
    ap.add_argument("--teacher-b-dir", type=Path, required=True, help="Cross-basin Tools/Retrieval teacher (s3b)")
    ap.add_argument("--teacher-c-dir", type=Path, default=None, help="H2/Demo01/Entity teacher (Cluster D #1)")
    ap.add_argument("--domain-routed-teachers", action="store_true")
    ap.add_argument("--base-v114-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--teacher-a-weight", type=float, default=0.65)
    ap.add_argument("--teacher-c-weight", type=float, default=0.70)
    ap.add_argument("--beta-ba", type=float, default=0.70)
    ap.add_argument("--tau-ba", type=float, default=1.5)
    ap.add_argument("--perm-weight", type=float, default=0.35)
    ap.add_argument("--stage1-rows", type=int, default=24000)
    ap.add_argument("--stage2-rows", type=int, default=40000)
    ap.add_argument("--v55-rows", type=int, default=28000)
    ap.add_argument("--v36-rows", type=int, default=12000)
    ap.add_argument("--v37-rows", type=int, default=12000)
    ap.add_argument("--vela-parquet", type=Path, default=None, help="Phase 5A gold-gated Vela3 (50.36) soft-target parquet")
    ap.add_argument("--vela-rows", type=int, default=0, help="Number of Vela3 gold-gated rows to include in protected pillar")
    ap.add_argument("--stage3-per-file", type=int, default=4000)
    ap.add_argument("--replay-rows", type=int, default=18000)
    ap.add_argument("--entity-mult", type=int, default=2)
    ap.add_argument("--max-steps", type=int, default=1100)
    ap.add_argument("--freeze-below-layer", type=int, default=0)
    ap.add_argument("--encoder-lr", type=float, default=7.0e-6)
    ap.add_argument("--head-lr", type=float, default=3.5e-5)
    ap.add_argument("--max-seq-len", type=int, default=4096)
    ap.add_argument("--seed", type=int, default=4450)
    args = ap.parse_args()

    t0 = time.perf_counter()
    rng = random.Random(args.seed)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    args.out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Assemble Protected DI 0.3 Pillars (domain=0) + H2/Entity Pillars (domain=1)
    prot_rows: list[dict[str, Any]] = []
    h2_ent_rows: list[dict[str, Any]] = []

    def _add_pq(rel: str, n: int, bucket: list[dict[str, Any]], label: str) -> None:
        p = args.data_dir / rel
        if p.is_file() and n > 0:
            take = _sample_parquet_rows(p, n, rng)
            bucket.extend(take)
            print(f"[{args.arm_name}] {label}: {len(take)}", flush=True)

    _add_pq("stage1/v19_stage1_820k_karpo_kd.parquet", args.stage1_rows, prot_rows, "stage1 (BANKING77/PhishNChips)")
    _add_pq("stage2_ready/v20_stage2_260k_karpo_kd.parquet", args.stage2_rows, prot_rows, "stage2 (API-Bank/ToolRet/RAGTruth)")
    _add_pq("stage3_ready/v55_gen4_v47_alltypes_allow380_500k.parquet", args.v55_rows, prot_rows, "v55_gen4_alltypes")
    _add_pq("stage3_ready/v36_universal_statemachine_96k.parquet", args.v36_rows, prot_rows, "v36_statemachine (HomeAppliance)")
    _add_pq("stage3_ready/v37_arts_knowledge_prog_80k.parquet", args.v37_rows, prot_rows, "v37_arts_know_prog (CRUXEval/POP909)")
    if args.vela_parquet is not None and args.vela_parquet.is_file() and args.vela_rows > 0:
        v_take = _sample_parquet_rows(args.vela_parquet, args.vela_rows, rng)
        prot_rows.extend(v_take)
        print(f"[{args.arm_name}] Phase 5A vela3_gold_gated (50.36 super-teacher): {len(v_take)}", flush=True)

    for tag, fname in STAGE3_FILES:
        p = args.data_dir / "stage3_ready" / fname
        if not p.is_file() or args.stage3_per_file <= 0:
            continue
        all_rows = pq.read_table(p).to_pylist()
        _hold, tr = _split_disjoint(all_rows, holdout_n=300, seed=9115)
        rng.shuffle(tr)
        take = tr[: args.stage3_per_file]
        h2_ent_rows.extend(take)
        print(f"[{args.arm_name}] stage3 {tag}: {len(take)} (300 holdout excluded)", flush=True)

    ent_p = args.data_dir / "data_packs/entity_other_v1/train.jsonl"
    if ent_p.is_file() and args.entity_mult > 0:
        ent_rows = _load_entity_other_jsonl(ent_p)
        for _ in range(args.entity_mult):
            h2_ent_rows.extend(ent_rows)
        print(f"[{args.arm_name}] entity_other_v1: {len(ent_rows)} x {args.entity_mult}", flush=True)

    rep_p = args.data_dir / "replay/replay_longctx_48000.parquet"
    replay_rows = _sample_parquet_rows(rep_p, args.replay_rows, rng) if rep_p.is_file() else []
    print(
        f"[{args.arm_name}] total protected={len(prot_rows)} h2_entity={len(h2_ent_rows)} replay={len(replay_rows)}",
        flush=True,
    )

    # 2. Load Student + Frozen Teachers (A, B, optional C)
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
    teacher_c = _load_tdm(args.teacher_c_dir).eval() if (args.teacher_c_dir and args.teacher_c_dir.is_dir()) else None
    for m in (teacher_a, teacher_b, teacher_c):
        if m is not None:
            for p in m.parameters():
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
    prot_pt = _pretok(prot_rows, 0.25 if pk_w > 0 else 0.0)
    h2_pt = _pretok(h2_ent_rows, 0.35 if pk_w > 0 else 0.0)
    replay_pt = _pretok(replay_rows, 0.0)

    # Pack as (item, tag): 0=protected, 1=h2_entity, 2=replay (protected)
    combined: list[tuple[Any, int]] = (
        [(it, 0) for it in prot_pt]
        + [(it, 1) for it in h2_pt]
        + [(it, 2) for it in replay_pt]
    )
    print(
        f"[{args.arm_name}] pretok prot={len(prot_pt)} h2_ent={len(h2_pt)} replay={len(replay_pt)} "
        f"frozen={len(frozen_names)} routed={bool(args.domain_routed_teachers and teacher_c is not None)}",
        flush=True,
    )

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
            q_h2: list[bool] = []
            for it, tag in pair_chunk:
                nq = len(it.resolved_targets)
                q_rep.extend([tag == 2] * nq)
                q_h2.extend([tag == 1] * nq)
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
            is_h2_t = torch.tensor(q_h2, dtype=torch.bool, device=device)

            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                za = teacher_a.forward_tree_batch(batch)
                zb = teacher_b.forward_tree_batch(batch)
                zc = teacher_c.forward_tree_batch(batch) if (teacher_c is not None and args.domain_routed_teachers) else None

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
                ba_kl = compute_domain_routed_ensemble_kl(
                    logits_m,
                    za,
                    zb,
                    batch["q_num_opts"],
                    logits_c=zc,
                    is_h2_entity=is_h2_t,
                    w_a=float(args.teacher_a_weight),
                    w_c=float(args.teacher_c_weight),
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
    for py_f in args.base_v114_dir.glob("*.py"):
        if py_f.is_file():
            shutil.copy2(py_f, raw_dir / py_f.name)

    del teacher_a, teacher_b, teacher_c, model, optimizer, polyak_shadow
    if device.type == "cuda":
        torch.cuda.empty_cache()

    blends = {}
    for a in (0.50, 0.70):
        bname = f"wise_a{int(round(a * 100))}"
        bdir = args.out_dir / bname
        blend_wise_ft(args.base_v114_dir, raw_dir, bdir, alpha=a)
        blends[bname] = str(bdir)

    summary = {
        "arm_name": args.arm_name,
        "init_dir": str(args.init_dir),
        "domain_routed": bool(args.domain_routed_teachers and args.teacher_c_dir),
        "teacher_a_weight": args.teacher_a_weight,
        "teacher_c_weight": args.teacher_c_weight,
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
