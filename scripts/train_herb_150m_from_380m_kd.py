#!/usr/bin/env python3
"""Turnkey Phase 5C / Track-1 Phase-B Same-Family Super-Teacher KD Trainer (`Herb-380M -> Herb-150M`).

Implements 3-level distillation from frozen 24L `Herb-380M` (`H=1024, width=512`) into
24L `Herb-150M` (`H=768, width=384`) with ZERO extra inference parameters at export:
  1. Calibrated menu-logit KD (`alpha_logit=0.70`, `tau=1.8`, optional 2-order teacher averaging
     and gold-gating across `choice`, `score`, and `noul`).
  2. Multi-layer hidden-state alignment (`alpha_hid=0.15`) at `LayerScalarMix.selected_indices`
     (`L3, 7, 11, 15, 19, 23`) via training-only `LayerHiddenProjector` (`768 -> 1024`).
  3. `SetAttentionBlock` pairwise option-relation alignment (`alpha_rel=0.15`).

Supports:
  - `--plan-only`: deterministic 8-GPU campaign manifest (`phase5c_campaign_plan.json`).
  - `--smoke-synthetic`: 3-step synthetic KD + zero-overhead export verification.
  - `--arm-index <0..7>` / `--run-8gpu`: full runnable Phase B execution over a firewall-cleared
    unified clean-slate pack (`--unified-pack`) or `typed_decisions_master_v1` (`--manifest`),
    with WSD/cosine scheduling, zero-WD safety audit (`audit_zero_wd_names == []`), FP32 master
    weights + BF16 autocast + FP32 head, scalar `rank_gate ()` normalization, FP8 SNR check, and
    checkpoint souping.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import math
import os
import random
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from testforge.core.rendering import (
    render_option_lean_start,
    render_question_lean_start,
    render_state_lean_start,
)
from testforge.core.types import DecisionQuestion, OptionSpec
from testforge.data.master_pack import DEFAULT_MANIFEST_PATH, adapt_row_to_canonical, load_master_manifest
from testforge.eval.eval_firewall import check_source_path_and_split
from testforge.modeling.herb_380m_surgery import normalize_portable_head_state_dict
from testforge.modeling.herb_foundation import (
    HERB_SPECIAL_TOKENS,
    HerbFoundationConfig,
    HerbFoundationForDecisions,
    assemble_system_one_ids,
)
from testforge.modeling.portable_hybrid_sab_head import PortableHybridSetAttentionHead
from testforge.training.herb_380m_kd import SameFamilySuperTeacherKD
from testforge.training.herb_optim import (
    HERB_PRETRAIN_ZERO_WD_PATTERNS,
    WSDScheduleConfig,
    apply_wsd_lr_schedule,
    measure_fp8_quant_snr,
)
from testforge.training.losses import audit_zero_wd_names, is_zero_wd_param

_TYPE_STR_TO_TF: dict[str, int] = {
    "choice": 0,
    "score": 1,
    "noul": 2,
}
_DEFAULT_SELECTED_LAYERS: tuple[int, ...] = (3, 7, 11, 15, 19, 23)
_KNOWN_BACKBONE_PREFIXES: tuple[str, ...] = ("backbone.", "ultrabert.", "encoder.", "model.")


@dataclasses.dataclass(frozen=True)
class Phase5CArmSpec:
    name: str
    gpu_id: int
    license_tier: str  # "all" | "commercial_clean"
    steps: int = 2000
    head_warmup_steps: int = 200
    lr_backbone: float = 2.5e-5
    lr_head: float = 2.0e-4
    lr_head_warmup: float = 1.0e-3
    layer_decay: float = 0.95
    schedule: str = "wsd_cosine"  # "wsd_1sqrt" | "wsd_cosine" | "cosine"
    tau: float = 1.8
    alpha_logit: float = 0.70
    alpha_hid: float = 0.15
    alpha_rel: float = 0.15
    use_2order_teacher: bool = True
    seed: int = 20261201


def default_phase5c_8gpu_arms() -> list[Phase5CArmSpec]:
    """Balanced 8-GPU Phase 5C / Phase B campaign distilling Herb-380M -> Herb-150M."""
    return [
        Phase5CArmSpec("h150_kd_full_s1", gpu_id=0, license_tier="all", lr_backbone=2.5e-5, seed=20261201),
        Phase5CArmSpec("h150_kd_full_t20_s2", gpu_id=1, license_tier="all", tau=2.0, lr_backbone=2.0e-5, seed=20261202),
        Phase5CArmSpec("h150_kd_full_hid20_s3", gpu_id=2, license_tier="all", alpha_logit=0.65, alpha_hid=0.20, alpha_rel=0.15, seed=20261203),
        Phase5CArmSpec("h150_kd_full_rel20_s4", gpu_id=3, license_tier="all", alpha_logit=0.65, alpha_hid=0.15, alpha_rel=0.20, seed=20261204),
        Phase5CArmSpec("h150_kd_comm_s5", gpu_id=4, license_tier="commercial_clean", lr_backbone=2.5e-5, seed=20261205),
        Phase5CArmSpec("h150_kd_comm_t20_s6", gpu_id=5, license_tier="commercial_clean", tau=2.0, lr_backbone=2.0e-5, seed=20261206),
        Phase5CArmSpec("h150_kd_comm_hid20_s7", gpu_id=6, license_tier="commercial_clean", alpha_logit=0.65, alpha_hid=0.20, alpha_rel=0.15, seed=20261207),
        Phase5CArmSpec("h150_kd_comm_s2500_s8", gpu_id=7, license_tier="commercial_clean", steps=2500, lr_backbone=2.0e-5, seed=20261208),
    ]


def cluster_h_phase_b_arms() -> list[Phase5CArmSpec]:
    """Track-1 Cluster H Phase B 8-GPU super-teacher KD arms (`all` lineage matching WINNER_A)."""
    return [
        Phase5CArmSpec("ch150_kd_wsd1_s1", gpu_id=0, license_tier="all", steps=2000, head_warmup_steps=200, lr_backbone=2.5e-5, lr_head=2.0e-4, schedule="wsd_1sqrt", tau=1.8, alpha_logit=0.70, alpha_hid=0.15, alpha_rel=0.15, seed=20261211),
        Phase5CArmSpec("ch150_kd_cos_s2", gpu_id=1, license_tier="all", steps=2000, head_warmup_steps=200, lr_backbone=2.5e-5, lr_head=2.0e-4, schedule="cosine", tau=1.8, alpha_logit=0.70, alpha_hid=0.15, alpha_rel=0.15, seed=20261212),
        Phase5CArmSpec("ch150_kd_t20_s3", gpu_id=2, license_tier="all", steps=2000, head_warmup_steps=200, lr_backbone=2.0e-5, lr_head=2.0e-4, schedule="wsd_1sqrt", tau=2.0, alpha_logit=0.70, alpha_hid=0.15, alpha_rel=0.15, seed=20261213),
        Phase5CArmSpec("ch150_kd_hid20_s4", gpu_id=3, license_tier="all", steps=2000, head_warmup_steps=200, lr_backbone=2.5e-5, lr_head=2.0e-4, schedule="wsd_1sqrt", tau=1.8, alpha_logit=0.65, alpha_hid=0.20, alpha_rel=0.15, seed=20261214),
        Phase5CArmSpec("ch150_kd_rel20_s5", gpu_id=4, license_tier="all", steps=2000, head_warmup_steps=200, lr_backbone=2.5e-5, lr_head=2.0e-4, schedule="wsd_1sqrt", tau=1.8, alpha_logit=0.65, alpha_hid=0.15, alpha_rel=0.20, seed=20261215),
        Phase5CArmSpec("ch150_kd_lr3e5_s6", gpu_id=5, license_tier="all", steps=2000, head_warmup_steps=200, lr_backbone=3.0e-5, lr_head=2.5e-4, schedule="wsd_1sqrt", tau=1.6, alpha_logit=0.75, alpha_hid=0.15, alpha_rel=0.10, seed=20261216),
        Phase5CArmSpec("ch150_kd_s2500_cos_s7", gpu_id=6, license_tier="all", steps=2500, head_warmup_steps=200, lr_backbone=2.0e-5, lr_head=2.0e-4, schedule="cosine", tau=1.8, alpha_logit=0.70, alpha_hid=0.15, alpha_rel=0.15, seed=20261217),
        Phase5CArmSpec("ch150_kd_s3000_wsd1_s8", gpu_id=7, license_tier="all", steps=3000, head_warmup_steps=250, lr_backbone=2.0e-5, lr_head=2.0e-4, schedule="wsd_1sqrt", tau=1.8, alpha_logit=0.70, alpha_hid=0.15, alpha_rel=0.15, seed=20261218),
    ]


def _resolve_tf_type(herb_type: str | int) -> int:
    if isinstance(herb_type, int):
        if 0 <= herb_type <= 2:
            return herb_type
        raise ValueError(f"Unsupported integer herb_type={herb_type}; expected 0..2")
    key = str(herb_type).strip().lower()
    if key not in _TYPE_STR_TO_TF:
        raise ValueError(f"Unsupported herb_type={herb_type!r}; expected one of {sorted(_TYPE_STR_TO_TF)}")
    return _TYPE_STR_TO_TF[key]


def _mean_pool_spans(hidden_lh: torch.Tensor, spans: Sequence[tuple[int, int]]) -> torch.Tensor:
    """Mean-pools `[L, H]` hidden states over `[start, end)` spans into `[N, H]`."""
    seq_len, hidden_dim = hidden_lh.shape
    pooled: list[torch.Tensor] = []
    for start, end in spans:
        s_c = max(0, min(int(start), seq_len))
        e_c = max(s_c, min(int(end), seq_len))
        if e_c <= s_c:
            pooled.append(hidden_lh.new_zeros((hidden_dim,)))
        else:
            pooled.append(hidden_lh[s_c:e_c].mean(dim=0))
    return torch.stack(pooled, dim=0) if pooled else hidden_lh.new_zeros((0, hidden_dim))


def _extract_hidden_states_tuple(backbone_out: Any) -> tuple[torch.Tensor, ...]:
    if isinstance(backbone_out, Mapping):
        hs = backbone_out.get("hidden_states")
        if hs is None and "last_hidden_state" in backbone_out:
            hs = (backbone_out["last_hidden_state"],)
    else:
        hs = getattr(backbone_out, "hidden_states", None)
        if hs is None and hasattr(backbone_out, "last_hidden_state"):
            hs = (backbone_out.last_hidden_state,)
    if not hs:
        raise ValueError("Backbone output must contain `hidden_states` (or `last_hidden_state`).")
    return tuple(hs)


def _select_tap_indices(head: nn.Module, num_layers: int) -> list[int]:
    scalar_mix = getattr(head, "scalar_mix", None)
    if scalar_mix is not None and hasattr(scalar_mix, "selected_indices"):
        return [int(i) for i in scalar_mix.selected_indices if 0 <= int(i) < num_layers]
    default_valid = [i for i in _DEFAULT_SELECTED_LAYERS if 0 <= i < num_layers]
    return default_valid if default_valid else list(range(num_layers))


def extract_decision_taps_and_sab(
    model: nn.Module,
    input_ids: torch.Tensor,
    q_span: tuple[int, int],
    o_spans: Sequence[tuple[int, int]],
    herb_type: str | int = "choice",
) -> dict[str, Any]:
    """Runs `model.backbone` and `model.head`, returning logits, layer taps, and post-SAB option vectors.

    Returns:
      - ``logits``: ``[K]`` typed decision logits
      - ``layer_taps``: ``dict[int, Tensor]`` mapping ``layer_idx -> [1 + K, H]`` mean-pooled
        over ``[q_span, *o_spans]`` at ``LayerScalarMix.selected_indices``
      - ``sab_opt_vecs``: ``[K, width]`` post-``SetAttentionBlock`` option vectors
    """
    if input_ids.dim() == 1:
        input_ids = input_ids.unsqueeze(0)
    if input_ids.shape[0] != 1:
        raise ValueError(f"extract_decision_taps_and_sab expects batch size 1, got {tuple(input_ids.shape)}")

    tf_type = _resolve_tf_type(herb_type)
    num_opts = len(o_spans)
    backbone = model.backbone  # type: ignore[attr-defined]
    head = model.head  # type: ignore[attr-defined]

    try:
        bb_out = backbone(input_ids=input_ids, output_hidden_states=True)
    except TypeError:
        bb_out = backbone(input_ids)

    hidden_states = _extract_hidden_states_tuple(bb_out)
    layers_attr = getattr(backbone, "layers", None)
    if layers_attr is not None:
        num_layers = len(layers_attr)
    elif getattr(getattr(head, "scalar_mix", None), "num_layers", None) is not None:
        num_layers = int(head.scalar_mix.num_layers)
    else:
        num_layers = max(1, len(hidden_states) - 1) if len(hidden_states) > 1 else 1
    offset = 1 if len(hidden_states) == (num_layers + 1) else 0

    selected_indices = _select_tap_indices(head, num_layers)
    all_spans = [tuple(q_span), *[tuple(sp) for sp in o_spans]]
    layer_taps: dict[int, torch.Tensor] = {}
    for layer_idx in selected_indices:
        h_l = hidden_states[layer_idx + offset][0]
        layer_taps[layer_idx] = _mean_pool_spans(h_l, all_spans)

    device = hidden_states[-1].device
    q_types = torch.tensor([tf_type], dtype=torch.long, device=device)

    has_hybrid_head = all(
        hasattr(head, attr) for attr in ("span_pool", "score_pooled", "sab")
    )
    if has_hybrid_head:
        scalar_mix = getattr(head, "scalar_mix", None)
        if scalar_mix is not None:
            mixed_h = scalar_mix(
                hidden_states,
                q_types=q_types if getattr(scalar_mix, "per_type", False) else None,
            )[0]
        else:
            mixed_h = hidden_states[-1][0]

        q_vec = head.span_pool.pool_spans(mixed_h, [tuple(q_span)], role="question")  # [1, H]
        o_vecs = head.span_pool.pool_spans(mixed_h, [tuple(sp) for sp in o_spans], role="option")  # [K, H]
        opt_mask = torch.ones((1, num_opts), dtype=torch.bool, device=device)
        q_num_opts = torch.tensor([num_opts], dtype=torch.long, device=device)

        captured_sab: list[torch.Tensor] = []

        def _sab_hook(_mod: nn.Module, _inp: Any, out: torch.Tensor) -> None:
            captured_sab.append(out[0])

        hook = head.sab.register_forward_hook(_sab_hook)
        try:
            logits_2d = head.score_pooled(q_vec, o_vecs.unsqueeze(0), opt_mask, q_types, q_num_opts)
        finally:
            hook.remove()

        logits = logits_2d[0]
        if captured_sab:
            sab_opt_vecs = captured_sab[0]
        else:
            o_proj = head.o_proj(o_vecs.unsqueeze(0).float()) if hasattr(head, "o_proj") else o_vecs.unsqueeze(0).float()
            sab_opt_vecs = head.sab(o_proj, opt_mask)[0]
    else:
        last_h = hidden_states[-1][0]
        pooled_all = _mean_pool_spans(last_h, all_spans)
        q_vec = pooled_all[:1]
        o_vecs = pooled_all[1:]
        if hasattr(head, "o_proj"):
            sab_opt_vecs = head.o_proj(o_vecs.float())
        else:
            sab_opt_vecs = o_vecs.float()
        if callable(head):
            try:
                logits = head(q_vec, o_vecs, herb_type=herb_type)
            except TypeError:
                logits = head(o_vecs)
            if logits.dim() > 1:
                logits = logits.reshape(-1)[:num_opts]
        else:
            logits = F.cosine_similarity(q_vec, o_vecs, dim=-1)

    return {
        "logits": logits,
        "layer_taps": layer_taps,
        "sab_opt_vecs": sab_opt_vecs,
    }


def _forward_teacher_2order(
    teacher_model: nn.Module,
    sample: Mapping[str, Any],
    *,
    use_2order_teacher: bool,
) -> dict[str, Any]:
    input_ids = sample["input_ids"]
    q_span = tuple(sample["q_span"])
    o_spans = [tuple(sp) for sp in sample["o_spans"]]
    herb_type = sample.get("herb_type", "choice")

    with torch.no_grad():
        t_fwd = extract_decision_taps_and_sab(teacher_model, input_ids, q_span, o_spans, herb_type)
        if not use_2order_teacher or len(o_spans) <= 1:
            return t_fwd

        has_explicit_rev = all(k in sample for k in ("rev_input_ids", "rev_q_span", "rev_o_spans"))
        if has_explicit_rev:
            t_rev = extract_decision_taps_and_sab(
                teacher_model,
                sample["rev_input_ids"],
                tuple(sample["rev_q_span"]),
                [tuple(sp) for sp in sample["rev_o_spans"]],
                herb_type,
            )
            t_fwd["logits"] = 0.5 * (t_fwd["logits"] + torch.flip(t_rev["logits"], dims=[-1]))
        elif str(herb_type).strip().lower() != "score":
            t_rev = extract_decision_taps_and_sab(
                teacher_model,
                input_ids,
                q_span,
                list(reversed(o_spans)),
                herb_type,
            )
            t_fwd["logits"] = 0.5 * (t_fwd["logits"] + torch.flip(t_rev["logits"], dims=[-1]))
    return t_fwd


def compute_phase5c_batch_step(
    student_model: nn.Module,
    teacher_model: nn.Module,
    kd_module: SameFamilySuperTeacherKD,
    sample: Mapping[str, Any],
    *,
    tau: float = 1.8,
    alpha_logit: float = 0.70,
    alpha_hid: float = 0.15,
    alpha_rel: float = 0.15,
    use_2order_teacher: bool = True,
) -> dict[str, torch.Tensor]:
    """Runs one Phase 5C 3-level KD step (frozen teacher + trainable student + KD projector)."""
    teacher_model.eval()
    t_out = _forward_teacher_2order(teacher_model, sample, use_2order_teacher=use_2order_teacher)

    s_out = extract_decision_taps_and_sab(
        student_model,
        sample["input_ids"],
        tuple(sample["q_span"]),
        [tuple(sp) for sp in sample["o_spans"]],
        sample.get("herb_type", "choice"),
    )

    s_logits = s_out["logits"].unsqueeze(0)  # [1, K]
    t_logits = t_out["logits"].detach().unsqueeze(0)  # [1, K]
    num_opts = int(s_logits.shape[-1])
    device = s_logits.device

    gold_raw = sample.get("gold_idx")
    gold_tensor: torch.Tensor | None = None
    if gold_raw is not None:
        gold_val = int(gold_raw.item()) if isinstance(gold_raw, torch.Tensor) else int(gold_raw)
        gold_tensor = torch.tensor([gold_val], dtype=torch.long, device=device)

    common_layers = sorted(set(s_out["layer_taps"].keys()) & set(t_out["layer_taps"].keys()))
    s_taps = [s_out["layer_taps"][idx] for idx in common_layers] if common_layers else None
    t_taps = [t_out["layer_taps"][idx].detach() for idx in common_layers] if common_layers else None

    opt_mask = torch.ones((1, num_opts), dtype=torch.bool, device=device)
    total_loss, metrics = kd_module.compute_super_teacher_kd_loss(
        s_logits,
        t_logits,
        gold_idx=gold_tensor,
        student_taps=s_taps,
        teacher_taps=t_taps,
        student_opt_vecs=s_out["sab_opt_vecs"].unsqueeze(0),
        teacher_opt_vecs=t_out["sab_opt_vecs"].detach().unsqueeze(0),
        opt_mask=opt_mask,
        tau=tau,
        alpha_logit=alpha_logit,
        alpha_hid=alpha_hid,
        alpha_rel=alpha_rel,
    )

    if gold_tensor is not None and 0 <= int(gold_tensor.item()) < num_opts:
        ce_val = F.cross_entropy(s_logits.detach().float(), gold_tensor)
    else:
        ce_val = s_logits.new_zeros(())

    return {
        "loss": total_loss,
        "logit_kl": torch.tensor(metrics["logit"], dtype=torch.float32, device=device),
        "hid_loss": torch.tensor(metrics["hidden"], dtype=torch.float32, device=device),
        "rel_loss": torch.tensor(metrics["relation"], dtype=torch.float32, device=device),
        "ce": ce_val,
        "teacher_agree_rate": torch.tensor(metrics["teacher_agree_rate"], dtype=torch.float32, device=device),
    }


def export_student_zero_overhead(
    student_model: nn.Module,
    template_v150_dir: Path,
    out_dir: Path,
    metrics: Mapping[str, Any] | None = None,
    *,
    fallback_template_dir: Path | None = None,
) -> Path:
    """Exports ONLY `student_model.backbone` (BF16) + `student_model.head` (FP32).

    Strictly discards `SameFamilySuperTeacherKD` (`768 -> 1024` projectors), enforces
    0-D FP32 scalar `rank_gate ()`, and preserves Rust `herb-serve` config parity.
    """
    from safetensors.torch import save_file

    out_path = Path(out_dir)
    template_path = Path(template_v150_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    skip_files = {
        "model.safetensors",
        "joint_head.safetensors",
        "train_metrics.json",
        "config.json",
        "joint_head_config.json",
        "decision_config.json",
        "SHA256SUMS",
    }
    if fallback_template_dir is not None and Path(fallback_template_dir).is_dir():
        for item in Path(fallback_template_dir).iterdir():
            if item.is_file() and item.name not in skip_files:
                shutil.copy2(item, out_path / item.name)
    if template_path.is_dir():
        for item in template_path.iterdir():
            if item.is_file() and item.name not in skip_files:
                shutil.copy2(item, out_path / item.name)
        # Preserve template config.json when student_model has no HerbFoundationConfig (e.g., _SyntheticHerbModel)
        if not isinstance(getattr(student_model, "config", None), HerbFoundationConfig) and (template_path / "config.json").is_file():
            shutil.copy2(template_path / "config.json", out_path / "config.json")

    backbone_sd = {
        k: v.detach().to(dtype=torch.bfloat16).cpu().contiguous()
        for k, v in student_model.backbone.state_dict().items()  # type: ignore[union-attr]
        if "projector" not in k.lower()
    }
    head_sd = normalize_portable_head_state_dict(
        {
            k: v
            for k, v in student_model.head.state_dict().items()  # type: ignore[union-attr]
            if "projector" not in k.lower()
        }
    )

    save_file(backbone_sd, str(out_path / "model.safetensors"))
    save_file(head_sd, str(out_path / "joint_head.safetensors"))

    cfg = getattr(student_model, "config", None) or getattr(student_model.backbone, "config", None)  # type: ignore[union-attr]
    head = student_model.head  # type: ignore[union-attr]
    if isinstance(cfg, HerbFoundationConfig):
        cfg_dict = cfg.to_dict()
        # Preserve HF auto_map from fallback/template config if present
        for src_cfg_dir in (template_path, Path(fallback_template_dir) if fallback_template_dir else None):
            if src_cfg_dir is not None and (src_cfg_dir / "config.json").is_file():
                try:
                    src_raw = json.loads((src_cfg_dir / "config.json").read_text(encoding="utf-8"))
                    if "auto_map" in src_raw and "auto_map" not in cfg_dict:
                        cfg_dict["auto_map"] = src_raw["auto_map"]
                except Exception:
                    pass
        (out_path / "config.json").write_text(json.dumps(cfg_dict, indent=2) + "\n", encoding="utf-8")

        dc = {
            "backbone_id": "ericlewis/herb-150m",
            "model_type": "ultrabert",
            "sequence": "sequential",
            "layout": "state_first",
            "head_type": "hybrid_sab",
            "head_width": int(getattr(head, "width", cfg.head_width)),
            "sab_heads": int(getattr(getattr(head, "sab", None), "num_heads", cfg.sab_heads)),
            "sab_ffn": int(getattr(getattr(getattr(head, "sab", None), "ffn_in", None), "out_features", cfg.sab_ffn)),
            "scalar_mix_stride": int(cfg.scalar_mix_stride),
            "use_scalar_mix": bool(getattr(head, "use_scalar_mix", True)),
            "per_type_scalar_mix": bool(getattr(head, "per_type_scalar_mix", True)),
            "allow_state_to_single_q": False,
            "compact_option_render": True,
            "render_format": "lean_start",
            "max_seq_len": 16384,
            "max_position_window": int(cfg.max_position_embeddings),
            "cal_a": [0.0, 0.0, 0.0],
            "cal_b": [0.0, 0.0, 0.0],
        }
        (out_path / "decision_config.json").write_text(json.dumps(dc, indent=2) + "\n", encoding="utf-8")

    if hasattr(head, "width") and hasattr(head, "sab"):
        jh_cfg = {
            "kind": "hybrid_sab",
            "hidden_size": int(getattr(head, "hidden_size", 768)),
            "num_layers": int(getattr(head, "num_layers", 24)),
            "width": int(head.width),
            "sab_heads": int(head.sab.num_heads),
            "sab_ffn": int(head.sab.ffn_in.out_features),
            "scalar_mix_stride": int(getattr(cfg, "scalar_mix_stride", 4) if cfg is not None else 4),
            "use_scalar_mix": bool(getattr(head, "use_scalar_mix", True)),
            "per_type_scalar_mix": bool(getattr(head, "per_type_scalar_mix", True)),
        }
        (out_path / "joint_head_config.json").write_text(json.dumps(jh_cfg, indent=2) + "\n", encoding="utf-8")

    if metrics is not None:
        (out_path / "train_metrics.json").write_text(json.dumps(dict(metrics), indent=2) + "\n", encoding="utf-8")
    return out_path


def soup_phase5c_checkpoints(
    ckpt_dirs: Sequence[Path],
    out_dir: Path,
    *,
    weights: Sequence[float] | None = None,
) -> Path:
    """Uniform or weighted parameter soup across exported Herb-150M KD checkpoints."""
    from safetensors.torch import load_file, save_file

    if not ckpt_dirs:
        raise ValueError("ckpt_dirs must be non-empty")
    ws = [1.0 / len(ckpt_dirs)] * len(ckpt_dirs) if weights is None else list(weights)
    w_sum = sum(ws) or 1.0
    ws = [float(w) / w_sum for w in ws]

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    for item in Path(ckpt_dirs[0]).iterdir():
        if item.is_file() and item.name not in ("model.safetensors", "joint_head.safetensors", "train_metrics.json"):
            shutil.copy2(item, out_path / item.name)

    for fname, out_dtype in (("model.safetensors", torch.bfloat16), ("joint_head.safetensors", torch.float32)):
        acc: dict[str, torch.Tensor] = {}
        for ckpt, w in zip(ckpt_dirs, ws):
            sd = load_file(str(Path(ckpt) / fname), device="cpu")
            for k, v in sd.items():
                term = v.float() * float(w)
                acc[k] = term if k not in acc else (acc[k] + term)
        if fname == "joint_head.safetensors":
            acc = normalize_portable_head_state_dict(acc)
        save_file({k: v.to(dtype=out_dtype).contiguous() for k, v in acc.items()}, str(out_path / fname))
    return out_path


def build_phase5c_param_groups(
    student_model: nn.Module,
    kd_module: SameFamilySuperTeacherKD | None = None,
    *,
    lr_backbone: float = 2.5e-5,
    lr_head: float = 2.0e-4,
    layer_decay: float = 0.95,
    weight_decay: float = 0.05,
    head_weight_decay: float = 0.01,
    backbone_trainable: bool = True,
) -> list[dict[str, Any]]:
    """Builds LLRD + zero-WD-audited AdamW param groups for Phase 5C / Phase B distillation."""
    backbone = student_model.backbone  # type: ignore[attr-defined]
    head = student_model.head  # type: ignore[attr-defined]
    num_layers = int(len(getattr(backbone, "layers", ())) or 24)
    buckets: dict[tuple[float, float], dict[str, Any]] = {}

    def _add(name: str, param: nn.Parameter, lr: float, wd: float) -> None:
        if not param.requires_grad:
            return
        eff_wd = 0.0 if is_zero_wd_param(name, ndim=param.ndim, patterns=HERB_PRETRAIN_ZERO_WD_PATTERNS) else float(wd)
        key = (round(float(lr), 12), round(eff_wd, 12))
        if key not in buckets:
            buckets[key] = {
                "params": [],
                "param_names": [],
                "lr": float(lr),
                "initial_lr": float(lr),
                "weight_decay": eff_wd,
                "optimizer_kind": "adamw",
            }
        buckets[key]["params"].append(param)
        buckets[key]["param_names"].append(name)

    for name, param in backbone.named_parameters():
        if not backbone_trainable:
            param.requires_grad_(False)
            continue
        param.requires_grad_(True)
        full_name = f"backbone.{name}"
        if name.startswith("layers."):
            parts = name.split(".")
            layer_idx = int(parts[1]) if len(parts) > 1 and parts[1].isdigit() else (num_layers - 1)
            lr = float(lr_backbone) * (float(layer_decay) ** (num_layers - 1 - layer_idx))
        elif "embed_tokens" in name:
            lr = float(lr_backbone) * (float(layer_decay) ** num_layers)
        else:
            lr = float(lr_backbone)
        _add(full_name, param, lr, weight_decay)

    for name, param in head.named_parameters():
        param.requires_grad_(True)
        _add(f"head.{name}", param, lr_head, head_weight_decay)

    if kd_module is not None:
        for name, param in kd_module.named_parameters():
            param.requires_grad_(True)
            _add(f"kd.{name}", param, lr_head, head_weight_decay)

    groups = list(buckets.values())
    violations = audit_zero_wd_names(groups, patterns=HERB_PRETRAIN_ZERO_WD_PATTERNS)
    if violations:
        raise RuntimeError(f"Zero-WD audit failed for Phase 5C parameters: {violations}")
    return groups


def _strip_backbone_prefixes(key: str) -> str:
    out = key
    changed = True
    while changed:
        changed = False
        for pfx in _KNOWN_BACKBONE_PREFIXES:
            if out.startswith(pfx):
                out = out[len(pfx) :]
                changed = True
                break
    return out


def _load_foundation_config_and_state(
    model_ref: str | Path,
    *,
    default_tier: str,
    scalar_mix_stride_override: int | None = None,
) -> tuple[HerbFoundationConfig, dict[str, torch.Tensor], dict[str, torch.Tensor] | None, Path | None]:
    """Resolves config, backbone state dict, optional head state dict, and local dir from path or HF ID."""
    from safetensors.torch import load_file

    ref_str = str(model_ref)
    local_dir = Path(ref_str).expanduser()
    resolved_dir: Path | None = local_dir if local_dir.is_dir() else None

    if resolved_dir is None:
        from huggingface_hub import snapshot_download

        resolved_dir = Path(snapshot_download(repo_id=ref_str))

    cfg_path = resolved_dir / "config.json"
    if cfg_path.is_file():
        raw_cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        # Normalize rope_parameters -> rope_theta if HF 5.x saved nested dict
        if "rope_theta" not in raw_cfg and isinstance(raw_cfg.get("rope_parameters"), Mapping):
            raw_cfg["rope_theta"] = raw_cfg["rope_parameters"].get("rope_theta", 10000.0)
        # Drop null values (e.g. max_position_embeddings: null on HF UltraBERT) so defaults apply
        clean_cfg = {k: v for k, v in raw_cfg.items() if v is not None}
        cfg = HerbFoundationConfig.from_dict(clean_cfg)
    else:
        cfg = HerbFoundationConfig.from_tier(default_tier)

    jh_cfg_path = resolved_dir / "joint_head_config.json"
    if jh_cfg_path.is_file():
        jh_cfg = json.loads(jh_cfg_path.read_text(encoding="utf-8"))
        cfg.head_width = int(jh_cfg.get("width", cfg.head_width))
        cfg.sab_heads = int(jh_cfg.get("sab_heads", cfg.sab_heads))
        cfg.sab_ffn = int(jh_cfg.get("sab_ffn", cfg.sab_ffn))
        cfg.scalar_mix_stride = int(jh_cfg.get("scalar_mix_stride", cfg.scalar_mix_stride))
        cfg.use_scalar_mix = bool(jh_cfg.get("use_scalar_mix", cfg.use_scalar_mix))
        cfg.per_type_scalar_mix = bool(jh_cfg.get("per_type_scalar_mix", cfg.per_type_scalar_mix))

    if scalar_mix_stride_override is not None:
        cfg.scalar_mix_stride = int(scalar_mix_stride_override)

    # Load model weights (single safetensors, sharded safetensors, or pytorch_model.bin)
    raw_bb: dict[str, torch.Tensor] = {}
    single_st = resolved_dir / "model.safetensors"
    index_st = resolved_dir / "model.safetensors.index.json"
    if single_st.is_file():
        raw_bb = load_file(str(single_st), device="cpu")
    elif index_st.is_file():
        idx_meta = json.loads(index_st.read_text(encoding="utf-8"))
        for shard_name in sorted(set(idx_meta.get("weight_map", {}).values())):
            raw_bb.update(load_file(str(resolved_dir / shard_name), device="cpu"))
    else:
        bin_path = resolved_dir / "pytorch_model.bin"
        if not bin_path.is_file():
            raise FileNotFoundError(f"No model.safetensors or pytorch_model.bin found in {resolved_dir}")
        raw_bb = torch.load(str(bin_path), map_location="cpu", weights_only=True)

    bb_keys = set(HerbFoundationConfig.from_dict(cfg.to_dict()).to_dict().keys())  # unused, keep explicit filter
    del bb_keys
    norm_bb: dict[str, torch.Tensor] = {}
    for k, v in raw_bb.items():
        nk = _strip_backbone_prefixes(k)
        if nk == "embed_tokens.weight" or nk == "norm.weight" or nk.startswith("layers."):
            if ".attn_norm." in nk:
                nk = nk.replace(".attn_norm.", ".input_layernorm.")
            elif ".mlp_norm." in nk:
                nk = nk.replace(".mlp_norm.", ".post_attention_layernorm.")
            norm_bb[nk] = v

    head_sd: dict[str, torch.Tensor] | None = None
    jh_path = resolved_dir / "joint_head.safetensors"
    if jh_path.is_file():
        head_sd = {k: v.float() for k, v in load_file(str(jh_path), device="cpu").items()}

    return cfg, norm_bb, head_sd, resolved_dir


def load_teacher_and_student_models(
    teacher_ref: str | Path,
    student_ref: str | Path,
    *,
    device: torch.device,
    use_gradient_checkpointing: bool = False,
) -> tuple[HerbFoundationForDecisions, HerbFoundationForDecisions, Any, Path, Path]:
    """Loads frozen `Herb-380M` teacher and FP32-master-weight `Herb-150M` student + tokenizer."""
    from transformers import AutoTokenizer

    t_cfg, t_bb_sd, t_head_sd, t_dir = _load_foundation_config_and_state(
        teacher_ref,
        default_tier="herb_380m",
    )
    assert t_dir is not None
    teacher = HerbFoundationForDecisions(t_cfg)
    teacher.backbone.load_state_dict(t_bb_sd, strict=True)
    if t_head_sd is not None:
        teacher.head.load_state_dict(t_head_sd, strict=True)
    teacher.backbone.to(device=device, dtype=torch.bfloat16 if device.type == "cuda" else torch.float32)
    teacher.head.to(device=device, dtype=torch.float32)
    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad_(False)

    # Align student scalar_mix_stride with teacher (default 4 -> 6 taps [3,7,11,15,19,23])
    # unless student already ships a trained joint_head.safetensors with its own stride.
    s_cfg, s_bb_sd, s_head_sd, s_dir = _load_foundation_config_and_state(
        student_ref,
        default_tier="herb_150m",
        scalar_mix_stride_override=None,
    )
    assert s_dir is not None
    if s_head_sd is None:
        s_cfg.scalar_mix_stride = int(t_cfg.scalar_mix_stride)
        s_cfg.head_width = 384
        s_cfg.sab_heads = 6
        s_cfg.sab_ffn = 768
        s_cfg.per_type_scalar_mix = bool(t_cfg.per_type_scalar_mix)

    student = HerbFoundationForDecisions(s_cfg)
    student.backbone.load_state_dict(s_bb_sd, strict=True)
    if s_head_sd is not None:
        student.head.load_state_dict(s_head_sd, strict=True)
    # FP32 master weights for optimizer stability under CUDA BF16 autocast (UltraBERT-JEV Sec. 5.3)
    student.to(device=device, dtype=torch.float32)
    if use_gradient_checkpointing:
        student.backbone.enable_gradient_checkpointing(True)

    tok_dir = s_dir if (s_dir / "tokenizer.json").is_file() else t_dir
    tokenizer = AutoTokenizer.from_pretrained(str(tok_dir), local_files_only=True)
    return teacher, student, tokenizer, t_dir, s_dir


def _resolve_gold_index_phase5c(
    kind: str,
    gold: Any,
    perm_keys: Sequence[str],
    orig_options: Any,
) -> int | None:
    if isinstance(gold, Mapping):
        for k in ("label", "answer", "value", "score"):
            if gold.get(k) is not None:
                gold = gold[k]
                break
        else:
            if isinstance(gold.get("probabilities"), Mapping) and gold["probabilities"]:
                gold = max(gold["probabilities"].items(), key=lambda kv: float(kv[1]))[0]
    if kind == "noul":
        if isinstance(gold, bool):
            return 1 if gold else 0
        if isinstance(gold, (int, float)):
            return 1 if int(gold) != 0 else 0
        s = str(gold).strip().lower()
        if s in ("true", "yes", "1", "present", "supported", "valid"):
            return 1
        if s in ("false", "no", "0", "absent", "unsupported", "invalid"):
            return 0
        return None
    if isinstance(gold, int) and not isinstance(gold, bool):
        if isinstance(orig_options, list) and 0 <= gold < len(orig_options):
            target_key = str(orig_options[gold])
            if target_key in perm_keys:
                return list(perm_keys).index(target_key)
        return gold if 0 <= gold < len(perm_keys) else None
    g_str = str(gold).strip()
    if g_str in perm_keys:
        return list(perm_keys).index(g_str)
    for idx, k in enumerate(perm_keys):
        if str(k).strip().lower() == g_str.lower():
            return idx
    return None


def _row_to_phase5c_sample(
    canon: Mapping[str, Any],
    tokenizer: Any,
    *,
    max_seq_len: int = 4096,
    rng: random.Random | None = None,
) -> dict[str, Any] | None:
    """Renders a canonical row into native `lean_start` `[BOS, state, SEP, q, SEP, o_0...]` tensors."""
    tt = str(canon.get("task_type") or "choice").strip().lower()
    if tt not in _TYPE_STR_TO_TF:
        return None

    raw_options = canon.get("options")
    opt_specs: list[OptionSpec] = []
    if tt == "noul":
        opt_specs = [
            OptionSpec(id="false", label="false", description="The proposition is false or the answer is no."),
            OptionSpec(id="true", label="true", description="The proposition is true or the answer is yes."),
        ]
    elif isinstance(raw_options, Mapping):
        for k, v in raw_options.items():
            opt_specs.append(OptionSpec(id=str(k), label=str(k), description=str(v)))
    elif isinstance(raw_options, Sequence) and not isinstance(raw_options, (str, bytes)):
        for item in raw_options:
            if isinstance(item, Mapping):
                oid = str(item.get("id") or item.get("option_id") or item.get("label") or len(opt_specs))
                lbl = str(item.get("label") or oid)
                desc = str(item.get("description") or lbl)
                opt_specs.append(OptionSpec(id=oid, label=lbl, description=desc))
            else:
                s = str(item)
                opt_specs.append(OptionSpec(id=s, label=s, description=s))
    if len(opt_specs) < 2:
        return None

    if rng is not None and tt == "choice" and len(opt_specs) > 1:
        perm_idx = list(range(len(opt_specs)))
        rng.shuffle(perm_idx)
        opt_specs = [opt_specs[i] for i in perm_idx]

    perm_keys = [o.id for o in opt_specs]
    gold_idx = _resolve_gold_index_phase5c(tt, canon.get("gold"), perm_keys, raw_options)

    state_str = render_state_lean_start(canon.get("state"))
    q_obj = DecisionQuestion(qid="q0", kind=tt, prompt=str(canon.get("question") or ""), options=opt_specs, target_probs={})  # type: ignore[arg-type]
    q_str = render_question_lean_start(q_obj)
    o_strs = [render_option_lean_start(o) for o in opt_specs]

    bos_id = int(getattr(tokenizer, "bos_token_id", None) or HERB_SPECIAL_TOKENS["bos_token_id"])
    sep_id = int(getattr(tokenizer, "sep_token_id", None) or HERB_SPECIAL_TOKENS["sep_token_id"])

    def _encode(text: str) -> list[int]:
        if hasattr(tokenizer, "encode"):
            try:
                return [int(x) for x in tokenizer.encode(text, add_special_tokens=False)]
            except TypeError:
                return [int(x) for x in tokenizer.encode(text)]
        return [int(x) for x in tokenizer(text, add_special_tokens=False)["input_ids"]]

    state_ids = _encode(state_str)
    q_ids = _encode(q_str)
    o_ids_list = [_encode(os_txt) for os_txt in o_strs]

    try:
        fwd = assemble_system_one_ids(
            state_ids,
            q_ids,
            o_ids_list,
            bos_token_id=bos_id,
            sep_token_id=sep_id,
            max_seq_len=int(max_seq_len),
        )
    except ValueError:
        return None

    out: dict[str, Any] = {
        "input_ids": torch.tensor([fwd["input_ids"]], dtype=torch.long),
        "q_span": fwd["q_span"],
        "o_spans": fwd["o_spans"],
        "herb_type": tt,
        "gold_idx": gold_idx,
    }

    if tt != "score" and len(o_ids_list) > 1:
        rev = assemble_system_one_ids(
            state_ids,
            q_ids,
            list(reversed(o_ids_list)),
            bos_token_id=bos_id,
            sep_token_id=sep_id,
            max_seq_len=int(max_seq_len),
        )
        out["rev_input_ids"] = torch.tensor([rev["input_ids"]], dtype=torch.long)
        out["rev_q_span"] = rev["q_span"]
        out["rev_o_spans"] = rev["o_spans"]

    return out


def _is_blocked_source_path(path_str: str) -> bool:
    low = path_str.replace("\\", "/").lower()
    if "vela3_gold_gated_32k_cluster_e" in low:
        return True
    ok, _reason = check_source_path_and_split(path_str)
    return not ok


def _resolve_shard_file(sh: Mapping[str, Any], manifest_dir: Path, bucket_root: Path) -> Path | None:
    rel = str(sh.get("rel_path") or "")
    candidates: list[Path] = []
    if rel:
        candidates.append(manifest_dir / rel)
        candidates.append(bucket_root / rel)
    if sh.get("path"):
        candidates.append(Path(str(sh["path"])).expanduser())
    for cand in candidates:
        if cand.is_file():
            return cand
    return None


def _stream_shard_records(sh_path: Path, *, max_records: int, seed: int) -> list[dict[str, Any]]:
    """Reservoir/bounded reader for JSONL or Parquet shards using streaming Parquet batches."""
    rng = random.Random(seed)
    if sh_path.suffix.lower() in (".jsonl", ".ndjson"):
        reservoir: list[dict[str, Any]] = []
        with sh_path.open("r", encoding="utf-8") as fh:
            for idx, line in enumerate(fh):
                s = line.strip()
                if not s:
                    continue
                rec = json.loads(s)
                if len(reservoir) < max_records:
                    reservoir.append(rec)
                else:
                    j = rng.randint(0, idx)
                    if j < max_records:
                        reservoir[j] = rec
        rng.shuffle(reservoir)
        return reservoir
    if sh_path.suffix.lower() == ".parquet":
        import pyarrow.parquet as pq

        pf = pq.ParquetFile(str(sh_path))
        reservoir = []
        seen = 0
        for batch in pf.iter_batches(batch_size=4096):
            for rec in batch.to_pylist():
                if len(reservoir) < max_records:
                    reservoir.append(rec)
                else:
                    j = rng.randint(0, seen)
                    if j < max_records:
                        reservoir[j] = rec
                seen += 1
        rng.shuffle(reservoir)
        return reservoir
    return []


def load_phase5c_training_rows(
    *,
    unified_pack: Path | None,
    manifest_path: Path,
    license_tier: str,
    max_examples: int,
    seed: int = 20261201,
    bucket_root: Path | None = None,
) -> list[dict[str, Any]]:
    """Loads firewall-cleared canonical training rows from a unified pack or master manifest."""
    rng = random.Random(int(seed))
    rows: list[dict[str, Any]] = []

    if unified_pack is not None:
        pack_path = Path(unified_pack).expanduser()
        if not pack_path.is_file():
            raise FileNotFoundError(f"Unified pack not found: {pack_path}")
        if _is_blocked_source_path(str(pack_path)):
            raise ValueError(f"Blocked source path refused by eval firewall: {pack_path}")

        raw_records = _stream_shard_records(pack_path, max_records=max_examples * 2, seed=int(seed))
        for rec in raw_records:
            src_meta = str(rec.get("source_path") or rec.get("source_shard") or "")
            if src_meta and _is_blocked_source_path(src_meta):
                continue
            tier = str(rec.get("license_tier") or "commercial_clean").lower()
            if license_tier == "commercial_clean" and tier != "commercial_clean":
                continue
            canon = adapt_row_to_canonical(rec, source_meta={"path": str(pack_path), "license_tier": tier})
            if str(canon.get("task_type", "")).lower() in _TYPE_STR_TO_TF:
                rows.append(canon)
            if len(rows) >= max_examples:
                break
        return rows

    m_path = Path(manifest_path).expanduser()
    manifest = load_master_manifest(
        m_path,
        license_tier=license_tier,  # type: ignore[arg-type]
        modalities="text",
        include_eval=False,
    )
    root = (bucket_root or Path("~/bucket")).expanduser()
    shards = [
        sh
        for sh in manifest.get("shards", [])
        if sh.get("role") != "eval_only"
        and sh.get("firewall_status") in ("train_cleared", "PASS")
        and not _is_blocked_source_path(str(sh.get("rel_path", "")))
    ]
    readable: list[tuple[Mapping[str, Any], Path]] = []
    for sh in shards:
        resolved = _resolve_shard_file(sh, m_path.parent, root)
        if resolved is not None:
            readable.append((sh, resolved))
    if not readable:
        raise FileNotFoundError(f"No readable cleared shards found under {m_path.parent} or {root} from {m_path}")

    per_shard = max(1, math.ceil(max_examples / len(readable)))
    for sh_idx, (sh, sh_path) in enumerate(readable):
        adapter = sh.get("schema_adapter")
        recs = _stream_shard_records(sh_path, max_records=per_shard * 2, seed=int(seed) + sh_idx)
        taken = 0
        for rec in recs:
            src_meta = str(rec.get("source_path") or rec.get("source_shard") or "")
            if src_meta and _is_blocked_source_path(src_meta):
                continue
            row_tier = str(rec.get("license_tier") or sh.get("license_tier") or "commercial_clean").lower()
            if license_tier == "commercial_clean" and row_tier != "commercial_clean":
                continue
            canon = adapt_row_to_canonical(rec, schema_adapter=adapter, source_meta=sh)
            if str(canon.get("task_type", "")).lower() in _TYPE_STR_TO_TF:
                rows.append(canon)
                taken += 1
                if taken >= per_shard:
                    break
    rng.shuffle(rows)
    return rows[:max_examples]


def _move_sample_to_device(sample: Mapping[str, Any], device: torch.device) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in sample.items():
        out[k] = v.to(device) if isinstance(v, torch.Tensor) else v
    return out


def run_arm_phase5c_kd(
    arm: Phase5CArmSpec,
    *,
    teacher_ref: str | Path,
    student_ref: str | Path,
    unified_pack: Path | None,
    manifest_path: Path,
    out_dir: Path,
    steps_override: int | None = None,
    head_warmup_override: int | None = None,
    grad_accum: int = 16,
    max_seq_len: int = 4096,
    max_grad_norm: float = 1.0,
    use_gradient_checkpointing: bool = False,
    bucket_root: Path | None = None,
) -> dict[str, Any]:
    """Executes one runnable Phase 5C / Phase B 3-level KD arm and exports zero-overhead Herb-150M."""
    random.seed(arm.seed)
    np_rng = random.Random(arm.seed)
    torch.manual_seed(arm.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(arm.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    teacher, student, tokenizer, t_dir, s_dir = load_teacher_and_student_models(
        teacher_ref,
        student_ref,
        device=device,
        use_gradient_checkpointing=use_gradient_checkpointing,
    )

    t_indices = _select_tap_indices(teacher.head, len(teacher.backbone.layers))
    s_indices = _select_tap_indices(student.head, len(student.backbone.layers))
    common_taps = sorted(set(t_indices) & set(s_indices))
    kd_module = SameFamilySuperTeacherKD(
        num_taps=max(1, len(common_taps)),
        student_dim=int(student.config.hidden_size),
        teacher_dim=int(teacher.config.hidden_size),
    ).to(device=device, dtype=torch.float32)

    total_steps = int(steps_override if steps_override is not None else arm.steps)
    warmup_steps = int(head_warmup_override if head_warmup_override is not None else arm.head_warmup_steps)
    eff_accum = max(1, int(grad_accum))

    raw_rows = load_phase5c_training_rows(
        unified_pack=unified_pack,
        manifest_path=manifest_path,
        license_tier=arm.license_tier,
        max_examples=max(64, (warmup_steps + total_steps) * eff_accum),
        seed=arm.seed,
        bucket_root=bucket_root,
    )
    if not raw_rows:
        raise RuntimeError(f"[{arm.name}] Zero valid Phase B training rows loaded.")

    t0 = time.time()
    row_cursor = 0

    def _next_sample() -> dict[str, Any] | None:
        nonlocal row_cursor
        for _ in range(min(len(raw_rows), 16)):
            canon = raw_rows[row_cursor % len(raw_rows)]
            row_cursor += 1
            smp = _row_to_phase5c_sample(canon, tokenizer, max_seq_len=max_seq_len, rng=np_rng)
            if smp is not None:
                return _move_sample_to_device(smp, device)
        return None

    def _run_phase_loop(
        *,
        phase_name: str,
        n_steps: int,
        optimizer: torch.optim.Optimizer,
        sched_cfg: WSDScheduleConfig,
    ) -> list[dict[str, float | int | str]]:
        if n_steps <= 0:
            return []
        student.train()
        kd_module.train()
        trainable = [p for grp in optimizer.param_groups for p in grp["params"] if p.requires_grad]
        logs: list[dict[str, float | int | str]] = []

        for step in range(n_steps):
            lr_mult, _, _ = apply_wsd_lr_schedule(optimizer, step, n_steps, sched_cfg)
            optimizer.zero_grad(set_to_none=True)
            acc_loss = 0.0
            acc_kl = 0.0
            acc_hid = 0.0
            acc_rel = 0.0
            acc_ce = 0.0
            micro = 0
            for _ in range(eff_accum):
                smp = _next_sample()
                if smp is None:
                    continue
                with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                    step_out = compute_phase5c_batch_step(
                        student,
                        teacher,
                        kd_module,
                        smp,
                        tau=arm.tau,
                        alpha_logit=arm.alpha_logit,
                        alpha_hid=arm.alpha_hid,
                        alpha_rel=arm.alpha_rel,
                        use_2order_teacher=arm.use_2order_teacher,
                    )
                loss = step_out["loss"] / float(eff_accum)
                if not torch.isfinite(loss):
                    raise FloatingPointError(f"[{arm.name}][{phase_name} step={step}] Non-finite loss: {loss.item()}")
                loss.backward()
                acc_loss += float(step_out["loss"].item())
                acc_kl += float(step_out["logit_kl"].item())
                acc_hid += float(step_out["hid_loss"].item())
                acc_rel += float(step_out["rel_loss"].item())
                acc_ce += float(step_out["ce"].item())
                micro += 1

            if micro == 0:
                continue
            grad_norm = float(torch.nn.utils.clip_grad_norm_(trainable, max_grad_norm).item())
            if not math.isfinite(grad_norm):
                raise FloatingPointError(f"[{arm.name}][{phase_name} step={step}] Non-finite grad_norm: {grad_norm}")
            optimizer.step()

            rec = {
                "phase": phase_name,
                "step": step + 1,
                "lr_mult": round(lr_mult, 5),
                "loss": round(acc_loss / micro, 5),
                "logit_kl": round(acc_kl / micro, 5),
                "hid_loss": round(acc_hid / micro, 5),
                "rel_loss": round(acc_rel / micro, 5),
                "ce": round(acc_ce / micro, 5),
                "grad_norm": round(grad_norm, 5),
            }
            logs.append(rec)
            if step == 0 or (step + 1) % 25 == 0 or (step + 1) == n_steps:
                print(
                    f"[{arm.name}][{phase_name}] step={step+1}/{n_steps} "
                    f"loss={rec['loss']:.4f} kl={rec['logit_kl']:.4f} "
                    f"hid={rec['hid_loss']:.4f} rel={rec['rel_loss']:.4f} "
                    f"ce={rec['ce']:.4f} gnorm={rec['grad_norm']:.3f}",
                    flush=True,
                )
        return logs

    # Stage A: Frozen-backbone head + projector warmup
    s1_logs: list[dict[str, float | int | str]] = []
    if warmup_steps > 0:
        groups_s1 = build_phase5c_param_groups(
            student,
            kd_module,
            lr_backbone=0.0,
            lr_head=arm.lr_head_warmup,
            backbone_trainable=False,
        )
        opt_s1 = torch.optim.AdamW(groups_s1, betas=(0.9, 0.98), eps=1e-6)
        s1_logs = _run_phase_loop(
            phase_name="head_warmup",
            n_steps=warmup_steps,
            optimizer=opt_s1,
            sched_cfg=WSDScheduleConfig("cosine", warmup_frac=0.10, min_lr_ratio=0.30),
        )

    # Stage B: Full-model 3-level Super-Teacher KD
    groups_s2 = build_phase5c_param_groups(
        student,
        kd_module,
        lr_backbone=arm.lr_backbone,
        lr_head=arm.lr_head,
        layer_decay=arm.layer_decay,
        backbone_trainable=True,
    )
    opt_s2 = torch.optim.AdamW(groups_s2, betas=(0.9, 0.98), eps=1e-6)
    sched_s2 = WSDScheduleConfig(arm.schedule, warmup_frac=0.08, stable_frac=0.62, min_lr_ratio=0.10)
    s2_logs = _run_phase_loop(
        phase_name="full_kd",
        n_steps=total_steps,
        optimizer=opt_s2,
        sched_cfg=sched_s2,
    )

    fp8_snr = measure_fp8_quant_snr(student.backbone)
    elapsed_s = round(time.time() - t0, 2)

    arm_out = Path(out_dir) if Path(out_dir).name == arm.name else (Path(out_dir) / arm.name)
    template_dir = s_dir if (s_dir / "tokenizer.json").is_file() else t_dir
    metrics = {
        "arm": dataclasses.asdict(arm),
        "elapsed_s": elapsed_s,
        "rows_loaded": len(raw_rows),
        "common_taps": common_taps,
        "zero_wd_violations": 0,
        "fp8_post_quant_snr": fp8_snr,
        "final_loss": s2_logs[-1]["loss"] if s2_logs else (s1_logs[-1]["loss"] if s1_logs else None),
        "head_warmup_logs": s1_logs[-5:],
        "full_kd_logs": s2_logs[-10:],
    }
    export_student_zero_overhead(
        student,
        template_dir,
        arm_out,
        metrics=metrics,
        fallback_template_dir=t_dir,
    )
    return metrics


def run_8gpu_phase5c_campaign(
    *,
    teacher_ref: str | Path,
    student_ref: str | Path,
    unified_pack: Path | None,
    manifest_path: Path,
    out_dir: Path,
    campaign: str = "phase5c",
    steps_override: int | None = None,
    head_warmup_override: int | None = None,
    grad_accum: int = 16,
    max_seq_len: int = 4096,
) -> dict[str, Any]:
    """Launches all 8 Phase 5C / Cluster H Phase B arms in parallel across GPUs 0..7 and builds soups."""
    out_root = Path(out_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    arms = cluster_h_phase_b_arms() if campaign == "cluster_h" else default_phase5c_8gpu_arms()
    n_gpus = max(1, torch.cuda.device_count()) if torch.cuda.is_available() else 1

    procs: list[tuple[Phase5CArmSpec, subprocess.Popen[str], Any]] = []
    for arm in arms:
        env = dict(os.environ)
        if torch.cuda.is_available():
            env["CUDA_VISIBLE_DEVICES"] = str(arm.gpu_id % n_gpus)
        cmd = [
            sys.executable,
            __file__,
            "--teacher-380m",
            str(teacher_ref),
            "--student-150m",
            str(student_ref),
            "--manifest",
            str(manifest_path),
            "--out-dir",
            str(out_root),
            "--arm",
            arm.name,
            "--grad-accum",
            str(grad_accum),
            "--max-seq-len",
            str(max_seq_len),
        ]
        if unified_pack is not None:
            cmd.extend(["--unified-pack", str(unified_pack)])
        if steps_override is not None:
            cmd.extend(["--steps", str(steps_override)])
        if head_warmup_override is not None:
            cmd.extend(["--head-warmup-steps", str(head_warmup_override)])
        log_fh = (out_root / f"{arm.name}.log").open("w", encoding="utf-8")
        proc = subprocess.Popen(cmd, env=env, stdout=log_fh, stderr=subprocess.STDOUT, text=True)
        procs.append((arm, proc, log_fh))

    failures: list[str] = []
    try:
        for arm, proc, log_fh in procs:
            rc = proc.wait()
            log_fh.close()
            if rc != 0:
                failures.append(f"{arm.name} (rc={rc})")
    finally:
        for _, _, log_fh in procs:
            if not log_fh.closed:
                log_fh.close()
    if failures:
        raise RuntimeError(f"Phase 5C 8-GPU arm(s) failed: {failures}")

    full_ckpts = [out_root / a.name for a in arms if a.license_tier == "all" and (out_root / a.name / "model.safetensors").is_file()]
    comm_ckpts = [out_root / a.name for a in arms if a.license_tier == "commercial_clean" and (out_root / a.name / "model.safetensors").is_file()]
    soups: dict[str, str] = {}
    if full_ckpts:
        soup_full = soup_phase5c_checkpoints(full_ckpts, out_root / "soup_H150_full")
        soups["full"] = str(soup_full)
    if comm_ckpts:
        soup_comm = soup_phase5c_checkpoints(comm_ckpts, out_root / "soup_H150_comm")
        soups["commercial_clean"] = str(soup_comm)

    summary = {"out_dir": str(out_root), "arms_completed": len(arms), "soups": soups}
    (out_root / "phase5c_campaign_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def build_phase5c_plan(
    *,
    teacher_380m: Path,
    student_150m: Path,
    manifest_path: Path,
    out_dir: Path,
    campaign: str = "phase5c",
) -> dict[str, Any]:
    """Builds the deterministic 8-GPU Phase 5C / Cluster H KD campaign plan without touching GPUs."""
    arms = cluster_h_phase_b_arms() if campaign == "cluster_h" else default_phase5c_8gpu_arms()
    shard_counts: dict[str, int] = {"all_text_shards": 0, "commercial_clean_text_shards": 0}
    if manifest_path.is_file():
        all_m = load_master_manifest(manifest_path, license_tier="all", modalities="text", include_eval=False)
        comm_m = load_master_manifest(manifest_path, license_tier="commercial_clean", modalities="text", include_eval=False)
        shard_counts["all_text_shards"] = len(all_m.get("shards", []))
        shard_counts["commercial_clean_text_shards"] = len(comm_m.get("shards", []))

    return {
        "campaign": "herb_150m_phase5c_super_teacher_kd",
        "teacher_380m": str(teacher_380m),
        "student_150m": str(student_150m),
        "manifest_path": str(manifest_path),
        "out_dir": str(out_dir),
        "shard_counts": shard_counts,
        "distillation": {
            "tau": 1.8,
            "alpha_logit": 0.70,
            "alpha_hid": 0.15,
            "alpha_rel": 0.15,
            "use_2order_teacher": True,
            "selected_layers": list(_DEFAULT_SELECTED_LAYERS),
            "zero_inference_overhead_export": True,
        },
        "arms": [dataclasses.asdict(a) for a in arms],
        "target_gates": {
            "official_di03_o1": ">= 44.0-46.0+ (up from 42.94)",
            "l4_latency": "< 5ms (unchanged 150M)",
            "candle_rust_parity": "100% (zero projector keys in export, scalar rank_gate [])",
        },
    }


class _SyntheticTinyEncoder(nn.Module):
    """Lightweight 4-layer Transformer-like encoder for `--smoke-synthetic` verification."""

    def __init__(self, vocab_size: int = 128, hidden_size: int = 64, num_layers: int = 4) -> None:
        super().__init__()
        self.embed_tokens = nn.Embedding(vocab_size, hidden_size)
        self.layers = nn.ModuleList(
            [nn.Linear(hidden_size, hidden_size) for _ in range(num_layers)]
        )
        self.norm = nn.LayerNorm(hidden_size)

    def forward(self, input_ids: torch.Tensor, output_hidden_states: bool = True) -> dict[str, Any]:
        h = self.embed_tokens(input_ids)
        states = [h]
        for layer in self.layers:
            h = h + F.gelu(layer(h))
            states.append(h)
        h = self.norm(h)
        states[-1] = h
        out: dict[str, Any] = {"last_hidden_state": h}
        if output_hidden_states:
            out["hidden_states"] = tuple(states)
        return out


class _SyntheticHerbModel(nn.Module):
    def __init__(self, hidden_size: int, width: int, num_layers: int = 4, sab_heads: int = 4) -> None:
        super().__init__()
        self.backbone = _SyntheticTinyEncoder(vocab_size=128, hidden_size=hidden_size, num_layers=num_layers)
        self.head = PortableHybridSetAttentionHead(
            hidden_size=hidden_size,
            num_layers=num_layers,
            width=width,
            sab_heads=sab_heads,
            sab_ffn=width * 2,
            scalar_mix_stride=1,
            per_type_scalar_mix=True,
        )


def run_synthetic_smoke(out_dir: Path) -> dict[str, Any]:
    """Runs 3 synthetic Phase 5C KD steps and verifies loss drops + zero-overhead export."""
    torch.manual_seed(20261201)
    teacher = _SyntheticHerbModel(hidden_size=64, width=32, num_layers=4, sab_heads=4).eval()
    for p in teacher.parameters():
        p.requires_grad_(False)

    student = _SyntheticHerbModel(hidden_size=48, width=24, num_layers=4, sab_heads=4).train()
    kd_module = SameFamilySuperTeacherKD(num_taps=4, student_dim=48, teacher_dim=64)

    opt = torch.optim.AdamW(
        list(student.parameters()) + list(kd_module.parameters()),
        lr=3e-3,
    )
    sample = {
        "input_ids": torch.randint(0, 128, (1, 20), dtype=torch.long),
        "q_span": (1, 5),
        "o_spans": [(6, 10), (11, 15), (16, 19)],
        "herb_type": "choice",
        "gold_idx": 1,
    }

    losses: list[float] = []
    for _ in range(3):
        opt.zero_grad()
        step_out = compute_phase5c_batch_step(student, teacher, kd_module, sample)
        step_out["loss"].backward()
        opt.step()
        losses.append(float(step_out["loss"].item()))

    template_dir = out_dir / "_synthetic_template"
    template_dir.mkdir(parents=True, exist_ok=True)
    (template_dir / "config.json").write_text(
        json.dumps({"model_type": "herb_decision", "hidden_size": 48, "head_width": 24}, indent=2) + "\n",
        encoding="utf-8",
    )

    export_dir = out_dir / "exported_student"
    export_student_zero_overhead(
        student,
        template_dir,
        export_dir,
        metrics={"smoke_losses": losses},
    )
    return {
        "losses": losses,
        "loss_dropped": losses[-1] < losses[0],
        "export_dir": str(export_dir),
    }


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Turnkey Phase 5C / Phase B Herb-380M -> Herb-150M Super-Teacher KD Trainer")
    ap.add_argument("--teacher-380m", "--teacher-dir", dest="teacher_380m", type=str, default=str(Path("~/bucket/research/herb_380m_phase5b/soup").expanduser()))
    ap.add_argument("--student-150m", "--student-dir", dest="student_150m", type=str, default="dmis-lab/UltraBERT-150M")
    ap.add_argument("--unified-pack", type=Path, default=None, help="Firewall-cleared unified pack (.jsonl or .parquet)")
    ap.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST_PATH.expanduser())
    ap.add_argument("--bucket-root", type=Path, default=None, help="Root directory for shard rel_path resolution")
    ap.add_argument("--out-dir", type=Path, default=Path("runs/herb_150m_phase5c_kd"))
    ap.add_argument("--plan-only", action="store_true", help="Emit 8-GPU Phase 5C plan JSON and exit")
    ap.add_argument("--smoke-synthetic", action="store_true", help="Run 3-step synthetic KD + export smoke test")
    ap.add_argument("--campaign", choices=("phase5c", "cluster_h"), default="phase5c", help="8-GPU arm preset for --plan-only / --run-8gpu / --arm-index")
    ap.add_argument("--arm-index", type=int, default=None, help="Run a single arm [0..7] from selected --campaign")
    ap.add_argument("--arm", type=str, default=None, help="Run a single named arm from cluster_h_phase_b_arms() or default_phase5c_8gpu_arms()")
    ap.add_argument("--run-8gpu", action="store_true", help="Launch all 8 arms across GPUs 0..7 and build soups")
    ap.add_argument("--steps", type=int, default=None, help="Override Stage-B full KD step count")
    ap.add_argument("--head-warmup-steps", type=int, default=None, help="Override frozen-backbone head warmup steps")
    ap.add_argument("--grad-accum", type=int, default=16, help="Gradient accumulation micro-steps")
    ap.add_argument("--max-seq-len", type=int, default=4096, help="Max sequence length")
    ap.add_argument("--grad-ckpt", action="store_true", help="Enable gradient checkpointing on student backbone")
    return ap.parse_args(argv)


def _resolve_arm_spec(arm_name: str | None, arm_index: int | None, campaign: str = "phase5c") -> Phase5CArmSpec | None:
    campaign_arms = cluster_h_phase_b_arms() if campaign == "cluster_h" else default_phase5c_8gpu_arms()
    all_by_name = {a.name: a for a in (default_phase5c_8gpu_arms() + cluster_h_phase_b_arms())}
    if arm_name is not None:
        if arm_name in all_by_name:
            return all_by_name[arm_name]
        if arm_name.isdigit() and 0 <= int(arm_name) < len(campaign_arms):
            return campaign_arms[int(arm_name)]
        raise ValueError(f"Unknown --arm {arm_name!r}; expected one of {sorted(all_by_name)}")
    if arm_index is not None:
        if not (0 <= int(arm_index) < len(campaign_arms)):
            raise ValueError(f"--arm-index must be in [0, {len(campaign_arms)-1}], got {arm_index}")
        return campaign_arms[int(arm_index)]
    return None


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    if args.plan_only:
        plan = build_phase5c_plan(
            teacher_380m=Path(args.teacher_380m).expanduser(),
            student_150m=Path(args.student_150m).expanduser(),
            manifest_path=args.manifest,
            out_dir=args.out_dir,
            campaign=args.campaign,
        )
        args.out_dir.mkdir(parents=True, exist_ok=True)
        (args.out_dir / "phase5c_campaign_plan.json").write_text(json.dumps(plan, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(plan, indent=2))
        return 0

    if args.smoke_synthetic:
        res = run_synthetic_smoke(args.out_dir)
        print(json.dumps(res, indent=2))
        return 0

    if args.run_8gpu:
        summary = run_8gpu_phase5c_campaign(
            teacher_ref=args.teacher_380m,
            student_ref=args.student_150m,
            unified_pack=args.unified_pack,
            manifest_path=args.manifest,
            out_dir=args.out_dir,
            campaign=args.campaign,
            steps_override=args.steps,
            head_warmup_override=args.head_warmup_steps,
            grad_accum=args.grad_accum,
            max_seq_len=args.max_seq_len,
        )
        print(json.dumps(summary, indent=2))
        return 0

    selected_arm = _resolve_arm_spec(args.arm, args.arm_index, args.campaign)
    if selected_arm is not None:
        metrics = run_arm_phase5c_kd(
            selected_arm,
            teacher_ref=args.teacher_380m,
            student_ref=args.student_150m,
            unified_pack=args.unified_pack,
            manifest_path=args.manifest,
            out_dir=args.out_dir,
            steps_override=args.steps,
            head_warmup_override=args.head_warmup_steps,
            grad_accum=args.grad_accum,
            max_seq_len=args.max_seq_len,
            use_gradient_checkpointing=args.grad_ckpt,
            bucket_root=args.bucket_root,
        )
        print(json.dumps(metrics, indent=2))
        return 0

    raise SystemExit(
        "Specify --plan-only, --smoke-synthetic, --arm <name>, --arm-index <0..7>, or --run-8gpu."
    )


if __name__ == "__main__":
    raise SystemExit(main())
