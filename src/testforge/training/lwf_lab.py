"""Mechanistic LwF + Layer-Freeze + TIES-DSBM Research Trainer for Herb-150M."""

from __future__ import annotations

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
    seed: int = 0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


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

    lwf_t = (
        compute_anchor_kl_loss(
            logits_m, anchor_logits, batch_d["opt_valid"], is_rep_t, tau=float(tau_lwf)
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
    don_heads = [_load_safetensors_np_pure(Path(d) / "joint_head.safetensors")[0] for d, _ in donors]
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
        k: (np.asarray(v, dtype=np.float32) if np.issubdtype(np.asarray(v).dtype, np.floating) else np.asarray(v))
        for k, v in merged_head_raw.items()
    }
    head_out_dtypes = {k: ("F32" if dt == "BF16" else dt) for k, dt in head_dtypes.items()}

    _save_safetensors_np_pure(merged_enc, dst_dir / "model.safetensors", enc_dtypes)
    _save_safetensors_np_pure(merged_head, dst_dir / "joint_head.safetensors", head_out_dtypes)
    return dst_dir


def train_lwf_arm(
    base_backbone: str | Path,
    target_rows: Sequence[Mapping[str, Any]],
    replay_rows: Sequence[Mapping[str, Any]],
    cfg: LwFTrainConfig,
    out_dir: str | Path,
    *,
    device_spec: str = "auto",
    attention_mode: str = "sdpa",
) -> dict[str, Any]:
    """Trains a single LwF/layer-freeze/EMA arm from `base_backbone` and saves checkpoint to `out_dir`."""
    import torch
    from transformers import AutoTokenizer
    from testforge.modeling.decision_model import TypedDecisionModel
    from testforge.training.losses import logit_distillation_loss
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

    base_str = str(base_backbone)
    tokenizer = AutoTokenizer.from_pretrained(base_str, trust_remote_code=True)
    try:
        model = TypedDecisionModel.from_hf_pretrained(
            base_str, trust_remote_code=True, attn_implementation=attention_mode
        ).to(device)
    except TypeError:
        model = TypedDecisionModel.from_hf_pretrained(base_str, trust_remote_code=True).to(device)

    anchor_model: Any = None
    if float(cfg.beta_lwf) > 0.0 and len(replay_rows) > 0:
        try:
            anchor_model = TypedDecisionModel.from_hf_pretrained(
                base_str, trust_remote_code=True, attn_implementation=attention_mode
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

    def _rows_to_pretok(rows: Sequence[Mapping[str, Any]]) -> list[Any]:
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
            seed=int(cfg.seed),
            prepend_bos=need_bos,
        )
        return pt

    t_pt0 = time.perf_counter()
    target_pt = _rows_to_pretok(target_rows)
    replay_pt = _rows_to_pretok(replay_rows)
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
    use_bf16 = device.type == "cuda"

    model.train()
    optimizer.zero_grad(set_to_none=True)
    order = list(range(len(combined)))
    rng.shuffle(order)
    ptr = 0
    kd_losses: list[float] = []
    lwf_losses: list[float] = []

    for opt_step in range(int(cfg.max_steps)):
        for _micro in range(int(cfg.grad_accum)):
            if ptr + int(cfg.batch_size) > len(order):
                rng.shuffle(order)
                ptr = 0
            idxs = order[ptr : ptr + int(cfg.batch_size)]
            ptr += len(idxs)
            pair_chunk = [combined[i] for i in idxs]
            chunk = [p[0] for p in pair_chunk]
            q_replay_flags: list[bool] = []
            for it, is_rep in pair_chunk:
                q_replay_flags.extend([is_rep] * len(it.resolved_targets))

            batch = collate_tree_batch(
                chunk,
                local_window_radius=win,
                pad_token_id=pad_id,
                option_pad_multiple=4,
                allow_state_to_single_q=allow_s2q,
                attention_mode=attention_mode,
                device=device,
            )
            is_rep_t = torch.tensor(q_replay_flags, dtype=torch.bool, device=device)

            if anchor_model is not None and bool(is_rep_t.any().item()):
                with torch.no_grad():
                    if use_bf16:
                        with torch.autocast("cuda", dtype=torch.bfloat16):
                            a_out = anchor_model.forward_tree_batch(batch)
                    else:
                        a_out = anchor_model.forward_tree_batch(batch)
            else:
                a_out = None

            def _step_losses() -> tuple[Any, Any]:
                out_m = model(batch)
                logits_m = out_m[0] if isinstance(out_m, tuple) else out_m
                return compute_sliced_distill_and_lwf_loss(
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
                )

            if use_bf16:
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    base_loss, lwf_term = _step_losses()
            else:
                base_loss, lwf_term = _step_losses()
            tot_loss = base_loss + float(cfg.beta_lwf) * lwf_term
            (tot_loss / max(1, int(cfg.grad_accum))).backward()

            kd_losses.append(float(base_loss.detach().item()))
            lwf_losses.append(float(lwf_term.detach().item()))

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
        "mean_kd_loss": round(sum(kd_losses[-40:]) / max(1, len(kd_losses[-40:])), 5),
        "mean_lwf_loss": round(sum(lwf_losses[-40:]) / max(1, len(lwf_losses[-40:])), 5),
        "pretok_s": round(pretok_elapsed_s, 2),
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
