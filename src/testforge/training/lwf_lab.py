"""Mechanistic LwF + Layer-Freeze + TIES-DSBM Research Trainer for Herb-150M."""

from __future__ import annotations

import json
import math
import os
import random
import re
import shutil
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from testforge.training.dsbm_tournament import (
    _load_safetensors_np_pure,
    _save_safetensors_np_pure,
)
from testforge.training.task_vector_merge import merge_tensor_dicts_fp64

_LAYER_RE = re.compile(r"(?:^|\.)layers\.(\d+)\.")


@dataclass
class LwFTrainConfig:
    """Configuration for replay-anchored Learning without Forgetting (LwF) arms."""

    max_steps: int = 300
    batch_size: int = 16
    grad_accum: int = 4
    max_seq_len: int = 1024
    encoder_lr: float = 5e-6
    head_lr: float = 3.5e-5
    llrd: float = 0.72
    slice_upsample_ratio: float = 0.30
    distill_mode: str = "temp_kl"
    alpha_kd: float = 0.78
    tau: float = 1.6
    beta_lwf: float = 0.35
    tau_lwf: float = 2.0
    replay_kd_weight: float = 1.0
    freeze_below_layer: int | None = None
    ema_mode: str = "edm2"  # "edm2" | "polyak" | "none"
    polyak_decay: float = 0.992
    weight_decay: float = 0.01
    max_tokens_per_batch: int = 16384
    gradient_checkpointing: bool = False
    perm_consistency_weight: float = 0.0
    perm_consistency_frac: float = 0.0
    perm_consistency_temp: float = 1.0
    anchor_kl_on_all: bool = False
    seed: int = 0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def resolve_collate_attention_mode(seq_mode: str) -> str:
    """Maps `DecisionConfig.sequence` to the exact `collate_tree_batch` attention_mode."""
    s = str(seq_mode or "sequential").strip().lower()
    if s in ("tree", "tree_causal", "shared_flat"):
        return s
    return "flat"


def pack_length_bucketed_batches(
    items_with_flags: Sequence[tuple[Any, bool]],
    *,
    max_batch_size: int = 16,
    max_tokens_per_batch: int = 16384,
    seed: int = 0,
) -> list[list[tuple[Any, bool]]]:
    """Packs `(PretokenizedItem, is_replay)` pairs into token-budgeted length-bucketed microbatches, keeping `perm_twin` pairs intact."""
    rng = random.Random(int(seed))
    bounds = (512, 1024, 2048, 4096, 8192, 16384)
    budget = max(2048, int(max_tokens_per_batch))
    bs_max = max(1, int(max_batch_size))

    buckets: dict[int, list[list[tuple[Any, bool]]]] = {i: [] for i in range(len(bounds) + 1)}
    for pair in items_with_flags:
        it, is_rep = pair
        u_len = int(it.seq.unpadded_len)
        tw = getattr(it, "perm_twin", None)
        if tw is not None:
            tw_u = int(tw.seq.unpadded_len)
            pair_u = max(u_len, tw_u)
            pair_a = ((pair_u + 63) // 64) * 64
            if 2 * pair_a <= budget and bs_max >= 2:
                unit = [pair, (tw, is_rep)]
                u_len = pair_u
            else:
                unit = [pair]
        else:
            unit = [pair]
        b_idx = len(bounds)
        for i, hi in enumerate(bounds):
            if u_len <= hi:
                b_idx = i
                break
        buckets[b_idx].append(unit)

    batches: list[list[tuple[Any, bool]]] = []
    for b_idx in sorted(buckets):
        grp = buckets[b_idx]
        if not grp:
            continue
        rng.shuffle(grp)
        cur: list[tuple[Any, bool]] = []
        cur_max_l = 0
        cur_cap = bs_max
        for unit in grp:
            u_len = max(int(p[0].seq.unpadded_len) for p in unit)
            a_len = ((u_len + 63) // 64) * 64
            if u_len > 8192:
                base_cap = 1
            elif u_len > 4096:
                base_cap = min(2, bs_max)
            elif u_len > 2048:
                base_cap = min(4, bs_max)
            else:
                base_cap = bs_max
            eff_cap = max(base_cap, len(unit)) if len(unit) == 2 and base_cap == 1 and 2 * a_len <= budget else base_cap
            cand_max = max(cur_max_l, a_len)
            cand_cap = min(cur_cap, eff_cap) if cur else eff_cap
            if cur and (cand_max * (len(cur) + len(unit)) > budget or (len(cur) + len(unit)) > cand_cap or base_cap == 1):
                batches.append(cur)
                cur = list(unit)
                cur_max_l = a_len
                cur_cap = eff_cap
            else:
                cur.extend(unit)
                cur_max_l = cand_max
                cur_cap = cand_cap
            if base_cap == 1 and len(cur) >= eff_cap:
                batches.append(cur)
                cur = []
                cur_max_l = 0
                cur_cap = bs_max
        if cur:
            batches.append(cur)
    rng.shuffle(batches)
    return batches


def compute_sliced_distill_and_lwf_loss(
    logits_m: Any,
    batch_d: Mapping[str, Any],
    is_rep_t: Any,
    anchor_logits: Any,
    *,
    distill_mode: str = "switch_dual_t",
    alpha_kd: float = 0.70,
    tau: float = 2.0,
    beta_lwf: float = 1.0,
    tau_lwf: float = 2.0,
    replay_kd_weight: float = 0.0,
    anchor_mask: Any = None,
) -> tuple[Any, Any]:
    """Computes target KD/gold loss + optional down-weighted replay KD + pure LwF anchor KL."""
    from testforge.training.losses import logit_distillation_loss

    rep_kd_w = max(0.0, float(replay_kd_weight))
    if rep_kd_w >= 1.0 - 1e-6:
        loss_sum_all, _ = logit_distillation_loss(
            logits_m,
            batch_d["targets"],
            batch_d["opt_valid"],
            batch_d["q_types"],
            batch_d["q_num_opts"],
            teacher_probs=batch_d.get("teacher_probs"),
            has_teacher_probs=batch_d.get("has_teacher_probs"),
            teacher_logits=batch_d.get("teacher_logits"),
            has_teacher_logits=batch_d.get("has_teacher_logits"),
            mode=distill_mode,
            alpha_kd=float(alpha_kd),
            tau=float(tau),
            use_wclip=True,
            reduction="sum",
        )
        base_loss = loss_sum_all / max(1, int(batch_d["targets"].size(0)))
    else:
        def _slice_loss(mask_t: Any) -> Any:
            n_sel = int(mask_t.sum().item())
            if n_sel <= 0:
                return logits_m.sum() * 0.0
            tp = batch_d.get("teacher_probs")
            htp = batch_d.get("has_teacher_probs")
            tl = batch_d.get("teacher_logits")
            htl = batch_d.get("has_teacher_logits")
            ls, _ = logit_distillation_loss(
                logits_m[mask_t],
                batch_d["targets"][mask_t],
                batch_d["opt_valid"][mask_t],
                batch_d["q_types"][mask_t],
                batch_d["q_num_opts"][mask_t],
                teacher_probs=(tp[mask_t] if tp is not None else None),
                has_teacher_probs=(htp[mask_t] if htp is not None else None),
                teacher_logits=(tl[mask_t] if tl is not None else None),
                has_teacher_logits=(htl[mask_t] if htl is not None else None),
                mode=distill_mode,
                alpha_kd=float(alpha_kd),
                tau=float(tau),
                use_wclip=True,
                reduction="sum",
            )
            return ls / float(n_sel)

        base_loss = _slice_loss(~is_rep_t)
        if rep_kd_w > 0.0:
            base_loss = base_loss + rep_kd_w * _slice_loss(is_rep_t)

    lwf_mask = is_rep_t if anchor_mask is None else anchor_mask
    lwf_t = (
        compute_anchor_kl_loss(
            logits_m, anchor_logits, batch_d["opt_valid"], lwf_mask, tau=float(tau_lwf)
        )
        if (anchor_logits is not None and float(beta_lwf) > 0.0)
        else base_loss * 0.0
    )
    return base_loss, lwf_t


def compute_anchor_kl_loss(
    student_logits: Any,
    anchor_logits: Any,
    opt_mask: Any,
    is_replay_mask: Any,
    *,
    tau: float = 2.0,
) -> Any:
    """Masked `tau^2 * KL(softmax(anchor/tau) || softmax(student/tau))` strictly on replay rows."""
    import torch
    import torch.nn.functional as F

    if is_replay_mask is None or not bool(is_replay_mask.any().item()):
        return student_logits.sum() * 0.0

    t = max(1e-3, float(tau))
    mask = opt_mask.bool()
    a_masked = anchor_logits.float().masked_fill(~mask, -1e9)
    s_masked = student_logits.float().masked_fill(~mask, -1e9)

    log_pa = F.log_softmax(a_masked / t, dim=-1)
    pa = log_pa.exp() * mask.float()
    log_ps = F.log_softmax(s_masked / t, dim=-1)
    per_q_kl = (t * t) * torch.where(mask, pa * (log_pa - log_ps), torch.zeros_like(pa)).sum(dim=-1)

    rmask = is_replay_mask.bool().view(-1)
    n_rep = int(rmask.sum().item())
    if n_rep <= 0:
        return student_logits.sum() * 0.0
    return per_q_kl[rmask].mean()


def freeze_model_below_layer(model: Any, freeze_below_layer: int | None) -> list[str]:
    """Freezes embeddings and transformer layers `< freeze_below_layer`; returns frozen names."""
    if freeze_below_layer is None or int(freeze_below_layer) <= 0:
        return []
    cutoff = int(freeze_below_layer)
    frozen: list[str] = []
    for name, param in model.named_parameters():
        low = name.lower()
        is_embed = "embed_tokens" in low or "embed_ngrams" in low or "embeddings" in low or low.startswith("embed")
        m = _LAYER_RE.search(name)
        is_low_layer = m is not None and int(m.group(1)) < cutoff
        if is_embed or is_low_layer:
            param.requires_grad = False
            frozen.append(name)
    return frozen


def _layer_idx_enc(key: str) -> int | None:
    if key.startswith("layers."):
        try:
            return int(key.split(".", 2)[1])
        except ValueError:
            return None
    if key.startswith("backbone.layers."):
        try:
            return int(key.split(".", 3)[2])
        except ValueError:
            return None
    return None


def _is_lower_enc_key(key: str, split_layer: int) -> bool:
    li = _layer_idx_enc(key)
    if li is not None and li < int(split_layer):
        return True
    low = key.lower()
    return (
        key.startswith(("embed_tokens.", "embed_ngrams.", "embeddings.", "backbone.embed"))
        or "word_embeddings" in low
    )


def ties_dsbm_merge(
    anchor_dir: Path,
    donors: Sequence[tuple[Path, float]],
    *,
    split_layer: int = 12,
    lo_alpha: float = 0.0,
    trim_density: float = 0.8,
    sign_consensus: bool = True,
    head_anchor_weight: float | None = None,
    out_dir: Path,
) -> Path:
    """Combines TIES task-vector consensus trimming on upper layers/head with DSBM lower-layer protection."""
    if not donors:
        raise ValueError("At least one (donor_dir, weight) pair is required")

    anc_dir = Path(anchor_dir)
    dst_dir = Path(out_dir)
    dst_dir.mkdir(parents=True, exist_ok=True)
    for item in anc_dir.iterdir():
        if item.is_file() and item.name not in ("model.safetensors", "joint_head.safetensors", "SHA256SUMS"):
            shutil.copy2(item, dst_dir / item.name)

    tot_w = sum(float(w) for _, w in donors)
    if tot_w < -1e-6 or tot_w > 1.0 + 1e-6:
        raise ValueError(f"Donor weights must lie in [0, 1], got sum={tot_w}")

    anc_enc, enc_dtypes = _load_safetensors_np_pure(anc_dir / "model.safetensors")
    don_encs = [_load_safetensors_np_pure(Path(d) / "model.safetensors")[0] for d, _ in donors]
    weights = [float(w) for _, w in donors]

    # TIES merge for upper layers (FP64 task-vector accumulation + trim + sign consensus)
    ties_enc, _enc_stats = merge_tensor_dicts_fp64(
        anc_enc,
        don_encs,
        weights,
        trim_density=trim_density,
        sign_consensus=sign_consensus,
    )

    merged_enc: dict[str, np.ndarray] = {}
    safe_tot = max(1e-12, tot_w)
    la = float(lo_alpha)
    for k, ta in anc_enc.items():
        if not np.issubdtype(ta.dtype, np.floating):
            merged_enc[k] = ta.copy()
            continue
        if _is_lower_enc_key(k, split_layer):
            if la == 0.0:
                merged_enc[k] = ta.copy()
            else:
                don_mean = np.zeros_like(ta, dtype=np.float64)
                for de, w in zip(don_encs, weights):
                    don_mean += de[k].astype(np.float64) * (w / safe_tot)
                val = (1.0 - la) * ta.astype(np.float64) + la * don_mean
                merged_enc[k] = val.astype(ta.dtype)
        else:
            merged_enc[k] = np.asarray(ties_enc[k], dtype=ta.dtype)

    # Joint head merge with optional separate head anchor weight
    anc_head, head_dtypes = _load_safetensors_np_pure(anc_dir / "joint_head.safetensors")
    don_heads_raw = [_load_safetensors_np_pure(Path(d) / "joint_head.safetensors")[0] for d, _ in donors]
    don_heads = [
        {
            k: (dh[k].reshape(anc_head[k].shape) if dh[k].shape != anc_head[k].shape and dh[k].size == anc_head[k].size else dh[k])
            for k in anc_head
        }
        for dh in don_heads_raw
    ]
    if head_anchor_weight is not None:
        target_head_don_sum = max(0.0, min(1.0, 1.0 - float(head_anchor_weight)))
        scale = (target_head_don_sum / safe_tot) if tot_w > 1e-12 else 0.0
        head_weights = [w * scale for w in weights]
    else:
        head_weights = weights

    merged_head_raw, _head_stats = merge_tensor_dicts_fp64(
        anc_head,
        don_heads,
        head_weights,
        trim_density=trim_density,
        sign_consensus=sign_consensus,
    )
    merged_head = {
        k: (
            np.asarray(v, dtype=np.float32).reshape(anc_head[k].shape)
            if np.issubdtype(np.asarray(v).dtype, np.floating)
            else np.asarray(v).reshape(anc_head[k].shape)
        )
        for k, v in merged_head_raw.items()
    }
    head_out_dtypes = {k: ("F32" if dt == "BF16" else dt) for k, dt in head_dtypes.items()}

    _save_safetensors_np_pure(merged_enc, dst_dir / "model.safetensors", enc_dtypes)
    _save_safetensors_np_pure(merged_head, dst_dir / "joint_head.safetensors", head_out_dtypes)
    return dst_dir


def average_permuted_choice_predictions(
    perm_logits: Sequence[Sequence[float]],
    perms: Sequence[Sequence[int]],
    *,
    temperature: float = 1.0,
) -> dict[str, Any]:
    """Unpermutes multiple choice-order logit passes to canonical option order `0..K-1` and averages probabilities."""
    if not perm_logits or len(perm_logits) != len(perms):
        raise ValueError("perm_logits and perms must be non-empty sequences of equal length")
    k = len(perm_logits[0])
    if k < 2:
        raise ValueError(f"Expected >= 2 options for choice prediction averaging, got {k}")
    t = max(1e-4, float(temperature))

    canon_probs_runs: list[np.ndarray] = []
    canon_logits_runs: list[np.ndarray] = []
    argmaxes: list[int] = []
    for raw_z, perm in zip(perm_logits, perms):
        if len(raw_z) != k or len(perm) != k:
            raise ValueError("Mismatched option count across permutation passes")
        z_c = np.zeros(k, dtype=np.float64)
        for pos_j, orig_i in enumerate(perm):
            z_c[int(orig_i)] = float(raw_z[pos_j])
        z_scaled = z_c / t
        z_shifted = z_scaled - float(np.max(z_scaled))
        exp_z = np.exp(z_shifted)
        probs = exp_z / max(1e-12, float(np.sum(exp_z)))
        canon_probs_runs.append(probs)
        canon_logits_runs.append(z_c)
        argmaxes.append(int(np.argmax(probs)))

    avg_probs = np.mean(np.stack(canon_probs_runs, axis=0), axis=0)
    avg_probs = np.clip(avg_probs, 1e-12, None)
    avg_probs = avg_probs / float(np.sum(avg_probs))

    # Zero-centered mean raw logits preserve calibration temperature independence while smoothing permutation noise
    centered_runs = [z - float(np.mean(z)) for z in canon_logits_runs]
    avg_logits = np.mean(np.stack(centered_runs, axis=0), axis=0)

    order_l1 = 0.0
    p0 = canon_probs_runs[0]
    for p_r in canon_probs_runs[1:]:
        order_l1 = max(order_l1, float(np.sum(np.abs(p_r - p0))))
    argmax_flip = any(a != argmaxes[0] for a in argmaxes[1:])

    return {
        "o4_probs": [float(x) for x in avg_probs],
        "o4_logits": [float(x) for x in avg_logits],
        "o1_probs": [float(x) for x in p0],
        "order_l1": float(order_l1),
        "argmax_flip": bool(argmax_flip),
        "n_passes": len(canon_probs_runs),
    }


def _eval_prob_metrics(
    logits_list: Sequence[Sequence[float]],
    targets_list: Sequence[Sequence[float]],
    q_types: Sequence[int],
    calibrator: Any = None,
) -> dict[str, float]:
    from testforge.core.types import softmax_np

    nlls: list[float] = []
    briers: list[float] = []
    correct = 0
    for z, y, qt in zip(logits_list, targets_list, q_types):
        z_arr = np.asarray(z, dtype=np.float64)
        y_arr = np.asarray(y, dtype=np.float64)
        p = calibrator.calibrate_probs(z_arr, int(qt)) if calibrator is not None else softmax_np(z_arr)
        p = np.clip(p, 1e-12, 1.0)
        nlls.append(float(-np.sum(y_arr * np.log(p))))
        briers.append(float(np.sum((p - y_arr) ** 2)))
        if int(np.argmax(p)) == int(np.argmax(y_arr)):
            correct += 1
    n = max(1, len(nlls))
    return {
        "accuracy": round(correct / n, 6),
        "soft_nll": round(sum(nlls) / n, 6),
        "brier": round(sum(briers) / n, 6),
    }


def fit_bundle_calibrator_on_val(
    bundle_dir: Path,
    val_pq_path: Path,
    *,
    device_spec: str = "cuda:0",
    max_seq_len: int = 8192,
    batch_size: int = 32,
) -> dict[str, Any]:
    """Fits `LogCardinalityTemperatureCalibrator` on `val_balanced.parquet` raw logits and updates `decision_config.json`."""
    import pyarrow.parquet as pq
    import torch
    from transformers import AutoTokenizer
    from testforge.calibration.calibrator import LogCardinalityTemperatureCalibrator
    from testforge.modeling.decision_model import TypedDecisionModel, _has_flex_attn
    from testforge.training.train_from_scratch import (
        collate_tree_batch,
        parse_tern_parquet_row,
        pretokenize_examples,
        resolve_prepend_bos,
        resolve_sep_token_id,
    )

    bdir = Path(bundle_dir)
    device = torch.device(device_spec if torch.cuda.is_available() else "cpu")
    attn_impl = "flex_attention" if (device.type == "cuda" and _has_flex_attn()) else "sdpa"
    tok = AutoTokenizer.from_pretrained(str(bdir), trust_remote_code=True, local_files_only=True)
    model = TypedDecisionModel.from_hf_pretrained(
        str(bdir), trust_remote_code=True, attn_implementation=attn_impl
    ).to(device).eval()
    dc = model.decision_config
    render_format = str(getattr(dc, "render_format", "lean_start") or "lean_start")
    layout = str(getattr(dc, "layout", "state_first") or "state_first")
    pad_id = int(tok.pad_token_id if tok.pad_token_id is not None else 0)
    sep_id = resolve_sep_token_id(tok, model.backbone_spec.model_type)
    bos_id = tok.bos_token_id if tok.bos_token_id is not None else tok.cls_token_id
    need_bos = resolve_prepend_bos(model.backbone_spec.model_type, render_format)

    tbl = pq.read_table(str(val_pq_path))
    rows = tbl.to_pylist()
    exs: list[dict[str, Any]] = []
    for r in rows:
        parsed, _q = parse_tern_parquet_row(r, render_format=render_format)
        exs.extend(parsed)
    pt, _ = pretokenize_examples(
        exs,
        tok,
        max_seq_len=int(max_seq_len),
        pad_token_id=pad_id,
        sep_token_id=sep_id,
        bos_token_id=bos_id,
        render_format=render_format,
        layout=layout,
        permute_choice_options=False,
        seed=0,
        prepend_bos=need_bos,
    )
    batch_attn_mode = resolve_collate_attention_mode(str(getattr(dc, "sequence", "sequential")))
    actual_attn_impl = str(getattr(getattr(model.backbone, "config", None), "_attn_implementation", attn_impl))
    skip_dense = (
        batch_attn_mode == "flat"
        and (actual_attn_impl in ("flash_attention_2", "flex_attention") or model.backbone_spec.model_type != "ultrabert")
    )
    win = model.backbone_spec.local_window_radius
    allow_s2q = bool(getattr(dc, "allow_state_to_single_q", False))

    # Pack by length for fast deterministic inference
    paired = [(it, False) for it in pt]
    batches = pack_length_bucketed_batches(
        paired, max_batch_size=int(batch_size), max_tokens_per_batch=16384, seed=0
    )
    logits_list: list[list[float]] = []
    targets_list: list[list[float]] = []
    q_types: list[int] = []
    with torch.inference_mode():
        for pair_chunk in batches:
            chunk = [p[0] for p in pair_chunk]
            max_u = max(int(it.seq.unpadded_len) for it in chunk)
            pad_mult = 2048 if (skip_dense and max_u > 8192) else (512 if (skip_dense and max_u > 2048) else 64)
            batch = collate_tree_batch(
                chunk,
                local_window_radius=win,
                pad_token_id=pad_id,
                pad_multiple=pad_mult,
                option_pad_multiple=4,
                allow_state_to_single_q=allow_s2q,
                attention_mode=batch_attn_mode,
                skip_dense_masks=skip_dense,
                device=device,
            )
            if device.type == "cuda":
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    out = model.forward_tree_batch(batch)
            else:
                out = model.forward_tree_batch(batch)
            z_np = out.detach().float().cpu().numpy()
            y_np = batch["targets"].detach().float().cpu().numpy()
            k_np = batch["q_num_opts"].detach().cpu().numpy()
            qt_np = batch["q_types"].detach().cpu().numpy()
            for i in range(z_np.shape[0]):
                k_i = int(k_np[i])
                logits_list.append(z_np[i, :k_i].tolist())
                targets_list.append(y_np[i, :k_i].tolist())
                q_types.append(int(qt_np[i]))

    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()

    dc_path = bdir / "decision_config.json"
    dc_json = json.loads(dc_path.read_text(encoding="utf-8"))
    prev_cal = LogCardinalityTemperatureCalibrator(
        a=dc_json.get("cal_a", [0.0, 0.0, 0.0]),
        b=dc_json.get("cal_b", [0.0, 0.0, 0.0]),
    )
    pre_metrics = _eval_prob_metrics(logits_list, targets_list, q_types, prev_cal)

    new_cal = LogCardinalityTemperatureCalibrator()
    fit_summary = new_cal.fit(logits_list, targets_list, q_types, brier_weight=0.25, l2_reg=1e-4)
    post_metrics = _eval_prob_metrics(logits_list, targets_list, q_types, new_cal)

    dc_json["cal_a"] = [float(x) for x in new_cal.a.tolist()]
    dc_json["cal_b"] = [float(x) for x in new_cal.b.tolist()]
    dc_path.write_text(json.dumps(dc_json, indent=2) + "\n", encoding="utf-8")

    return {
        "n_eval": len(logits_list),
        "pre_metrics": pre_metrics,
        "post_metrics": post_metrics,
        "cal_a": dc_json["cal_a"],
        "cal_b": dc_json["cal_b"],
        "fit_summary": fit_summary,
    }


def train_lwf_arm(
    base_backbone: str | Path,
    target_rows: Sequence[Mapping[str, Any]],
    replay_rows: Sequence[Mapping[str, Any]],
    cfg: LwFTrainConfig,
    out_dir: str | Path,
    *,
    device_spec: str = "auto",
    attn_implementation: str = "auto",
    attention_mode: str | None = None,
) -> dict[str, Any]:
    """Trains a single LwF/layer-freeze/EMA arm from `base_backbone` and saves checkpoint to `out_dir`."""
    import torch
    from transformers import AutoTokenizer
    from testforge.modeling.decision_model import TypedDecisionModel, _has_flash_attn, _has_flex_attn
    from testforge.training.losses import logit_distillation_loss, perm_consistency_kl_loss
    from testforge.training.train_from_scratch import (
        DEFAULT_ZERO_WD_PATTERNS,
        DualEDM2PowerEMA,
        build_optimizer_param_groups,
        collate_tree_batch,
        parse_tern_parquet_row,
        pretokenize_examples,
        resolve_prepend_bos,
        resolve_sep_token_id,
        wsd_lr_multiplier,
    )

    t0 = time.perf_counter()
    if device_spec != "auto":
        device = torch.device(device_spec)
    elif torch.cuda.is_available():
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")

    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.set_float32_matmul_precision("high")

    req_attn = str(attn_implementation if attention_mode is None else attention_mode).strip().lower()
    if req_attn in ("auto", "tree", "flat", "shared_flat"):
        if device.type == "cuda":
            if _has_flash_attn():
                resolved_attn = "flash_attention_2"
            elif _has_flex_attn():
                resolved_attn = "flex_attention"
            else:
                resolved_attn = "sdpa"
        else:
            resolved_attn = "sdpa"
    else:
        resolved_attn = req_attn

    base_str = str(base_backbone)
    tokenizer = AutoTokenizer.from_pretrained(base_str, trust_remote_code=True)
    try:
        model = TypedDecisionModel.from_hf_pretrained(
            base_str, trust_remote_code=True, attn_implementation=resolved_attn
        ).to(device)
    except TypeError:
        model = TypedDecisionModel.from_hf_pretrained(base_str, trust_remote_code=True).to(device)

    if bool(cfg.gradient_checkpointing):
        if hasattr(model, "enable_gradient_checkpointing"):
            model.enable_gradient_checkpointing(True)

    anchor_model: Any = None
    if float(cfg.beta_lwf) > 0.0 and (len(replay_rows) > 0 or bool(cfg.anchor_kl_on_all)):
        try:
            anchor_model = TypedDecisionModel.from_hf_pretrained(
                base_str, trust_remote_code=True, attn_implementation=resolved_attn
            ).to(device)
        except TypeError:
            anchor_model = TypedDecisionModel.from_hf_pretrained(base_str, trust_remote_code=True).to(device)
        anchor_model.eval()
        for p in anchor_model.parameters():
            p.requires_grad = False

    dc = model.decision_config
    render_format = str(getattr(dc, "render_format", "lean_start") or "lean_start")
    layout = str(getattr(dc, "layout", "state_first") or "state_first")
    pad_id = int(tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0)
    sep_id = resolve_sep_token_id(tokenizer, model.backbone_spec.model_type)
    bos_id = tokenizer.bos_token_id if tokenizer.bos_token_id is not None else tokenizer.cls_token_id
    need_bos = resolve_prepend_bos(model.backbone_spec.model_type, render_format)
    cal_a = list(getattr(dc, "cal_a", [0.0, 0.0, 0.0]) or [0.0, 0.0, 0.0])
    cal_b = list(getattr(dc, "cal_b", [0.0, 0.0, 0.0]) or [0.0, 0.0, 0.0])

    frozen_names = freeze_model_below_layer(model, cfg.freeze_below_layer)

    def _rows_to_pretok(rows: Sequence[Mapping[str, Any]], *, perm_frac: float = 0.0) -> list[Any]:
        exs: list[dict[str, Any]] = []
        for r in rows:
            parsed, _q = parse_tern_parquet_row(r, render_format=render_format)
            exs.extend(parsed)
        if not exs:
            return []
        pt, _ = pretokenize_examples(
            exs,
            tokenizer,
            max_seq_len=int(cfg.max_seq_len),
            pad_token_id=pad_id,
            sep_token_id=sep_id,
            bos_token_id=bos_id,
            render_format=render_format,
            layout=layout,
            permute_choice_options=True,
            perm_consistency_frac=float(perm_frac),
            seed=int(cfg.seed),
            prepend_bos=need_bos,
        )
        return pt

    t_pt0 = time.perf_counter()
    pk_w = max(0.0, float(cfg.perm_consistency_weight))
    pk_f = float(cfg.perm_consistency_frac) if pk_w > 0.0 else 0.0
    target_pt = _rows_to_pretok(target_rows, perm_frac=pk_f)
    replay_pt = _rows_to_pretok(replay_rows, perm_frac=0.0)
    pretok_elapsed_s = time.perf_counter() - t_pt0
    if not target_pt and not replay_pt:
        raise ValueError("Both target_rows and replay_rows yielded zero valid pretokenized examples")

    # Tag replay vs target while upsampling target examples per `slice_upsample_ratio`
    combined: list[tuple[Any, bool]] = [(it, True) for it in replay_pt]
    if target_pt:
        if replay_pt and float(cfg.slice_upsample_ratio) > 0.0:
            r = min(0.85, max(0.05, float(cfg.slice_upsample_ratio)))
            want_n = len(replay_pt) * r / (1.0 - r)
            mult = max(1, min(20, int(round(want_n / len(target_pt)))))
        else:
            mult = 1
        for _ in range(mult):
            combined.extend((it, False) for it in target_pt)
    else:
        mult = 0

    param_groups = build_optimizer_param_groups(
        model,
        encoder_lr=float(cfg.encoder_lr),
        head_lr=float(cfg.head_lr),
        llrd=float(cfg.llrd),
        encoder_weight_decay=float(cfg.weight_decay),
        head_weight_decay=float(cfg.weight_decay),
        zero_wd_patterns=DEFAULT_ZERO_WD_PATTERNS,
    )
    base_lrs = [float(g["lr"]) for g in param_groups]
    optimizer = torch.optim.AdamW(
        [{k: v for k, v in g.items() if k != "param_names"} for g in param_groups],
        betas=(0.9, 0.98),
        eps=1e-6,
        fused=(device.type == "cuda"),
    )

    ema_mode = str(cfg.ema_mode).lower()
    edm_ema = DualEDM2PowerEMA(model, gammas=(16.97, 6.94)) if ema_mode == "edm2" else None
    polyak_shadow: dict[str, torch.Tensor] | None = (
        {k: v.detach().clone().float() for k, v in model.state_dict().items() if v.is_floating_point()}
        if ema_mode == "polyak"
        else None
    )

    rng = random.Random(int(cfg.seed))
    win = model.backbone_spec.local_window_radius
    allow_s2q = bool(getattr(model.decision_config, "allow_state_to_single_q", False))
    batch_attn_mode = resolve_collate_attention_mode(str(getattr(dc, "sequence", "sequential")))
    actual_attn_impl = str(getattr(getattr(model.backbone, "config", None), "_attn_implementation", resolved_attn))
    skip_dense_masks = (
        batch_attn_mode == "flat"
        and (actual_attn_impl in ("flash_attention_2", "flex_attention") or model.backbone_spec.model_type != "ultrabert")
    ) or (batch_attn_mode == "shared_flat" and actual_attn_impl == "flex_attention")
    use_bf16 = device.type == "cuda"
    max_train_seq_len_seen = max((int(it.seq.unpadded_len) for it, _ in combined), default=0)

    model.train()
    optimizer.zero_grad(set_to_none=True)
    epoch_idx = 0
    packed_batches = pack_length_bucketed_batches(
        combined,
        max_batch_size=int(cfg.batch_size),
        max_tokens_per_batch=int(cfg.max_tokens_per_batch),
        seed=int(cfg.seed) + epoch_idx,
    )
    b_ptr = 0
    kd_losses: list[float] = []
    lwf_losses: list[float] = []
    perm_losses: list[float] = []
    perm_pairs_seen = 0

    for opt_step in range(int(cfg.max_steps)):
        for _micro in range(int(cfg.grad_accum)):
            if b_ptr >= len(packed_batches):
                epoch_idx += 1
                packed_batches = pack_length_bucketed_batches(
                    combined,
                    max_batch_size=int(cfg.batch_size),
                    max_tokens_per_batch=int(cfg.max_tokens_per_batch),
                    seed=int(cfg.seed) + epoch_idx,
                )
                b_ptr = 0
            pair_chunk = packed_batches[b_ptr]
            b_ptr += 1
            chunk = [p[0] for p in pair_chunk]
            q_replay_flags: list[bool] = []
            for it, is_rep in pair_chunk:
                q_replay_flags.extend([is_rep] * len(it.resolved_targets))

            max_u = max(int(it.seq.unpadded_len) for it in chunk)
            if skip_dense_masks:
                pad_mult = 2048 if max_u > 8192 else (512 if max_u > 2048 else (256 if max_u > 512 else 64))
            else:
                pad_mult = 64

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
                **({"is_causal": True} if batch_attn_mode == "tree_causal" else {}),
            )
            is_rep_t = torch.tensor(q_replay_flags, dtype=torch.bool, device=device)
            lwf_mask_t = torch.ones_like(is_rep_t) if bool(cfg.anchor_kl_on_all) else is_rep_t

            if anchor_model is not None and (bool(cfg.anchor_kl_on_all) or bool(is_rep_t.any().item())):
                with torch.no_grad():
                    if use_bf16:
                        with torch.autocast("cuda", dtype=torch.bfloat16):
                            a_out = anchor_model.forward_tree_batch(batch)
                    else:
                        a_out = anchor_model.forward_tree_batch(batch)
            else:
                a_out = None

            def _step_losses() -> tuple[Any, Any, Any, int]:
                out_m = model(batch)
                logits_m = out_m[0] if isinstance(out_m, tuple) else out_m
                b_l, a_l = compute_sliced_distill_and_lwf_loss(
                    logits_m,
                    batch,
                    is_rep_t,
                    a_out,
                    distill_mode=cfg.distill_mode,
                    alpha_kd=float(cfg.alpha_kd),
                    tau=float(cfg.tau),
                    beta_lwf=float(cfg.beta_lwf),
                    tau_lwf=float(cfg.tau_lwf),
                    replay_kd_weight=float(cfg.replay_kd_weight),
                    anchor_mask=lwf_mask_t,
                )
                p_l = logits_m.sum() * 0.0
                n_pp = 0
                if pk_w > 0.0 and "perm_pair_ids" in batch:
                    p_sum, n_pp = perm_consistency_kl_loss(
                        logits_m,
                        batch["q_num_opts"],
                        batch["perm_pair_ids"],
                        batch["perm_orig_idx"],
                        tau=float(cfg.perm_consistency_temp),
                    )
                    if n_pp > 0:
                        p_l = p_sum / float(n_pp)
                return b_l, a_l, p_l, n_pp

            if use_bf16:
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    base_loss, lwf_term, perm_term, n_perm_p = _step_losses()
            else:
                base_loss, lwf_term, perm_term, n_perm_p = _step_losses()
            tot_loss = base_loss + float(cfg.beta_lwf) * lwf_term + pk_w * perm_term
            (tot_loss / max(1, int(cfg.grad_accum))).backward()

            kd_losses.append(float(base_loss.detach().item()))
            lwf_losses.append(float(lwf_term.detach().item()))
            perm_losses.append(float(perm_term.detach().item()))
            perm_pairs_seen += int(n_perm_p)

        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        mult_lr = wsd_lr_multiplier(
            opt_step, int(cfg.max_steps), warmup_frac=0.05, stable_frac=0.75, cooldown_profile="1-sqrt"
        )
        for gi, grp in enumerate(optimizer.param_groups):
            grp["lr"] = base_lrs[gi] * mult_lr
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)

        if edm_ema is not None:
            edm_ema.update(model)
        elif polyak_shadow is not None:
            d = float(cfg.polyak_decay)
            with torch.no_grad():
                for k, v in model.state_dict().items():
                    if k in polyak_shadow:
                        polyak_shadow[k].mul_(d).add_(v.detach().float(), alpha=(1.0 - d))

    # Materialize EMA / Polyak weights onto model
    if edm_ema is not None:
        sd = {k: v.detach().clone() for k, v in model.state_dict().items()}
        for k, v in edm_ema.shadows[0].items():
            if k in sd:
                sd[k] = v.detach().to(dtype=sd[k].dtype, device=sd[k].device)
        model.load_state_dict(sd, strict=True)
    elif polyak_shadow is not None:
        sd = {k: v.detach().clone() for k, v in model.state_dict().items()}
        for k, v in polyak_shadow.items():
            if k in sd:
                sd[k] = v.to(dtype=sd[k].dtype, device=sd[k].device)
        model.load_state_dict(sd, strict=True)

    dst = Path(out_dir)
    dst.mkdir(parents=True, exist_ok=True)
    model.decision_config.cal_a = cal_a
    model.decision_config.cal_b = cal_b
    model.save_pretrained(dst)
    tokenizer.save_pretrained(dst)
    src_dir = Path(base_str)
    if src_dir.is_dir():
        for py_file in src_dir.glob("*.py"):
            if py_file.is_file():
                shutil.copy2(py_file, dst / py_file.name)

    if anchor_model is not None:
        del anchor_model
    del model, optimizer, edm_ema, polyak_shadow
    if device.type == "cuda":
        torch.cuda.empty_cache()

    return {
        "out_dir": str(dst),
        "target_pretok": len(target_pt),
        "replay_pretok": len(replay_pt),
        "target_mult": mult,
        "frozen_params": len(frozen_names),
        "batch_attn_mode": batch_attn_mode,
        "attn_impl": actual_attn_impl,
        "skip_dense_masks": bool(skip_dense_masks),
        "max_train_seq_len_seen": max_train_seq_len_seen,
        "mean_kd_loss": round(sum(kd_losses[-40:]) / max(1, len(kd_losses[-40:])), 5),
        "mean_lwf_loss": round(sum(lwf_losses[-40:]) / max(1, len(lwf_losses[-40:])), 5),
        "mean_perm_loss": round(sum(perm_losses[-40:]) / max(1, len(perm_losses[-40:])), 5),
        "perm_pairs_seen": int(perm_pairs_seen),
        "pretok_s": round(pretok_elapsed_s, 2),
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
