#!/usr/bin/env python3
"""Turnkey 8-GPU Phase 5B Trainer for Herb-380M (Track 5 `#432`/`#457`, Target 52-54+ DI 0.3).

Trains ``Herb-380M`` initialized from Apache-2.0 ``vllm-sr/vela3-fast`` (``soup_X2``,
``~/bucket/research/herb_380m_init/``) with a fresh FP32 ``PortableHybridSetAttentionHead``
(``H=1024, width=512, 8 SAB heads, LayerScalarMix stride=4``) on ``typed_decisions_master_v1``.

Two-Stage Recipe (prevents random head gradients from damaging 50.36 soup_X2 backbone):
  - Stage 1 (Frozen Backbone Head Warmup, default 300 steps, lr_head=1.5e-3):
      Trains ONLY ``PortableHybridSetAttentionHead`` on balanced ``choice`` + ``noul`` + ``score``.
  - Stage 2 (Full-Model Layerwise-Decay Decision KD + Permutation Consistency, 2000 steps):
      Unfreezes ``UltraBERT-380M`` backbone with layerwise LR decay ``0.95`` (``lr_backbone=2e-5``,
      ``lr_head=2e-4``), dual-temperature gold-gated KL + hard CE + 2-order option permutation
      consistency KL + ordinal ``score`` supervision across ``typed_decisions_master_v1``.

Supports both ``--license-tier commercial_clean`` (for clean commercial flagship release) and
``--license-tier all`` (full ``research_kd + commercial_clean`` super-teacher for Phase 5C
``380M -> 150M`` distillation), plus ``--plan-only`` for deterministic 8-arm campaign manifests.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import math
import os
import random
import shutil
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from testforge.data.master_pack import DEFAULT_MANIFEST_PATH, adapt_row_to_canonical, load_master_manifest


def _configure_spark_runtime() -> None:
    """Disable native Triton JIT overrides on DGX Spark GB10 to avoid Python.h compile errors."""
    os.environ.setdefault("TORCH_DISABLE_NATIVE_JIT", "1")
    try:
        reg = getattr(getattr(torch, "_native", None), "registry", None)
        if reg is not None and hasattr(reg, "deregister_op_overrides"):
            reg.deregister_op_overrides(disable_dsl_names=["triton"])
    except Exception:
        pass


@dataclasses.dataclass(frozen=True)
class Herb380MArmSpec:
    name: str
    gpu_id: int
    license_tier: str  # "all" | "commercial_clean"
    stage1_steps: int = 600
    stage2_steps: int = 1600
    lr_head_s1: float = 1.5e-3
    lr_backbone_s2: float = 8.0e-6
    lr_head_s2: float = 1.5e-4
    layer_decay: float = 0.94
    l2sp_lambda: float = 0.0
    alpha_kd: float = 0.75
    kd_tau: float = 1.8
    perm_weight: float = 0.25
    freeze_below_layer: int = 0
    schedule_type: str = "cosine"  # "cosine" | "wsd_1sqrt" | "wsd_cosine"
    stable_frac: float = 0.75
    seed: int = 20261201


def build_cosine_lr_lambda(total_steps: int, *, warmup_frac: float = 0.08, min_lr_ratio: float = 0.10):
    """Returns a step-indexed linear-warmup + cosine-decay LR multiplier callable."""
    warmup_steps = max(1, int(round(float(warmup_frac) * max(1, total_steps))))

    def _lr_lambda(cur_step: int) -> float:
        if cur_step < warmup_steps:
            return float(cur_step + 1) / float(warmup_steps)
        prog = float(cur_step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        prog = min(1.0, max(0.0, prog))
        return float(min_lr_ratio) + (1.0 - float(min_lr_ratio)) * 0.5 * (1.0 + math.cos(math.pi * prog))

    return _lr_lambda


def build_lr_lambda(
    total_steps: int,
    *,
    schedule_type: str = "cosine",
    warmup_frac: float = 0.05,
    stable_frac: float = 0.75,
    min_lr_ratio: float = 0.05,
):
    """Returns a step-indexed LR multiplier for `cosine`, `wsd_1sqrt`, or `wsd_cosine`."""
    stype = str(schedule_type or "cosine").strip().lower()
    if stype == "cosine":
        return build_cosine_lr_lambda(total_steps, warmup_frac=max(0.05, warmup_frac), min_lr_ratio=max(0.05, min_lr_ratio))
    from testforge.training.herb_optim import WSDScheduleConfig

    cfg = WSDScheduleConfig(
        schedule_type=stype,
        warmup_frac=warmup_frac,
        stable_frac=stable_frac,
        min_lr_ratio=min_lr_ratio,
    )

    def _wsd_lambda(cur_step: int) -> float:
        return float(cfg.multiplier(cur_step, max(1, total_steps)))

    return _wsd_lambda


def cluster_h_phase_a_arms() -> list[Herb380MArmSpec]:
    """Track 1 Cluster H Clean-Slate Unified Phase A (8x RTX PRO 6000 S, 256k-384k Two-Tier rows/arm)."""
    return [
        Herb380MArmSpec("ch_380m_wsd_lr20_f0",   gpu_id=0, license_tier="all", stage1_steps=400, stage2_steps=8000,  lr_backbone_s2=2.0e-5, lr_head_s2=2.0e-4, perm_weight=0.30, freeze_below_layer=0, schedule_type="wsd_1sqrt", seed=20261211),
        Herb380MArmSpec("ch_380m_wsd_lr15_f0",   gpu_id=1, license_tier="all", stage1_steps=400, stage2_steps=8000,  lr_backbone_s2=1.5e-5, lr_head_s2=1.8e-4, perm_weight=0.30, freeze_below_layer=0, schedule_type="wsd_1sqrt", seed=20261212),
        Herb380MArmSpec("ch_380m_wsd_lr25_f0",   gpu_id=2, license_tier="all", stage1_steps=400, stage2_steps=8000,  lr_backbone_s2=2.5e-5, lr_head_s2=2.2e-4, perm_weight=0.30, freeze_below_layer=0, schedule_type="wsd_1sqrt", seed=20261213),
        Herb380MArmSpec("ch_380m_cos_lr20_f0",   gpu_id=3, license_tier="all", stage1_steps=400, stage2_steps=8000,  lr_backbone_s2=2.0e-5, lr_head_s2=2.0e-4, perm_weight=0.30, freeze_below_layer=0, schedule_type="cosine",    seed=20261214),
        Herb380MArmSpec("ch_380m_wsd_lr20_f4",   gpu_id=4, license_tier="all", stage1_steps=400, stage2_steps=8000,  lr_backbone_s2=2.0e-5, lr_head_s2=2.0e-4, perm_weight=0.30, freeze_below_layer=4, schedule_type="wsd_1sqrt", seed=20261215),
        Herb380MArmSpec("ch_380m_wsd_lr20_hkd",  gpu_id=5, license_tier="all", stage1_steps=400, stage2_steps=8000,  lr_backbone_s2=2.0e-5, lr_head_s2=2.0e-4, alpha_kd=0.85, kd_tau=2.0, perm_weight=0.30, freeze_below_layer=0, schedule_type="wsd_1sqrt", seed=20261216),
        Herb380MArmSpec("ch_380m_cos_lr15_p35",  gpu_id=6, license_tier="all", stage1_steps=400, stage2_steps=10000, lr_backbone_s2=1.5e-5, lr_head_s2=1.8e-4, perm_weight=0.35, freeze_below_layer=0, schedule_type="cosine",    seed=20261217),
        Herb380MArmSpec("ch_380m_wsd_lr20_384k", gpu_id=7, license_tier="all", stage1_steps=400, stage2_steps=12000, lr_backbone_s2=2.0e-5, lr_head_s2=2.0e-4, perm_weight=0.30, freeze_below_layer=0, schedule_type="wsd_1sqrt", seed=20261218),
    ]


def herb_380m_v2_arms() -> list[Herb380MArmSpec]:
    """Herb-380M v2 8-GPU Campaign (#853): fixed noul/score KD + LLRD (0.88-0.92) + L2-SP + 30% WSD cooldown."""
    return [
        # GPUs 0-2: Controlled LLRD sweep (0.90 / 0.88 / 0.92) with L2-SP=1e-4 + 30% WSD 1-sqrt cooldown
        Herb380MArmSpec("h380_v2_llrd90_l2sp1e4_lr20",      gpu_id=0, license_tier="all",              stage1_steps=400, stage2_steps=8000,  lr_backbone_s2=2.0e-5, lr_head_s2=2.0e-4, layer_decay=0.90, l2sp_lambda=1.0e-4, alpha_kd=0.75, kd_tau=1.8, perm_weight=0.30, freeze_below_layer=0, schedule_type="wsd_1sqrt", stable_frac=0.65, seed=20261221),
        Herb380MArmSpec("h380_v2_llrd88_l2sp1e4_lr20",      gpu_id=1, license_tier="all",              stage1_steps=400, stage2_steps=8000,  lr_backbone_s2=2.0e-5, lr_head_s2=2.0e-4, layer_decay=0.88, l2sp_lambda=1.0e-4, alpha_kd=0.75, kd_tau=1.8, perm_weight=0.30, freeze_below_layer=0, schedule_type="wsd_1sqrt", stable_frac=0.65, seed=20261222),
        Herb380MArmSpec("h380_v2_llrd92_l2sp1e4_lr20",      gpu_id=2, license_tier="all",              stage1_steps=400, stage2_steps=8000,  lr_backbone_s2=2.0e-5, lr_head_s2=2.0e-4, layer_decay=0.92, l2sp_lambda=1.0e-4, alpha_kd=0.75, kd_tau=1.8, perm_weight=0.30, freeze_below_layer=0, schedule_type="wsd_1sqrt", stable_frac=0.65, seed=20261223),
        # GPU 3: Controlled L2-SP ablation (LLRD=0.90 alone, l2sp_lambda=0.0)
        Herb380MArmSpec("h380_v2_llrd90_l2sp0_lr20",        gpu_id=3, license_tier="all",              stage1_steps=400, stage2_steps=8000,  lr_backbone_s2=2.0e-5, lr_head_s2=2.0e-4, layer_decay=0.90, l2sp_lambda=0.0,    alpha_kd=0.75, kd_tau=1.8, perm_weight=0.30, freeze_below_layer=0, schedule_type="wsd_1sqrt", stable_frac=0.65, seed=20261224),
        # GPU 4: Higher peak LR + stronger L2-SP elastic anchor (3e-4)
        Herb380MArmSpec("h380_v2_llrd90_l2sp3e4_lr25",      gpu_id=4, license_tier="all",              stage1_steps=400, stage2_steps=8000,  lr_backbone_s2=2.5e-5, lr_head_s2=2.2e-4, layer_decay=0.90, l2sp_lambda=3.0e-4, alpha_kd=0.75, kd_tau=1.8, perm_weight=0.30, freeze_below_layer=0, schedule_type="wsd_1sqrt", stable_frac=0.65, seed=20261225),
        # GPU 5: High-KD arm (alpha_kd=0.85, tau=2.0) for Knowledge/Tools soup diversity
        Herb380MArmSpec("h380_v2_llrd90_l2sp1e4_hkd",       gpu_id=5, license_tier="all",              stage1_steps=400, stage2_steps=8000,  lr_backbone_s2=2.0e-5, lr_head_s2=2.0e-4, layer_decay=0.90, l2sp_lambda=1.0e-4, alpha_kd=0.85, kd_tau=2.0, perm_weight=0.30, freeze_below_layer=0, schedule_type="wsd_1sqrt", stable_frac=0.65, seed=20261226),
        # GPU 6: Extended 320k steps (10k) guarded by LLRD=0.88 + L2-SP=1e-4 against Cluster H 384k drift
        Herb380MArmSpec("h380_v2_llrd88_l2sp1e4_lr18_320k", gpu_id=6, license_tier="all",              stage1_steps=400, stage2_steps=10000, lr_backbone_s2=1.8e-5, lr_head_s2=1.8e-4, layer_decay=0.88, l2sp_lambda=1.0e-4, alpha_kd=0.75, kd_tau=1.8, perm_weight=0.30, freeze_below_layer=0, schedule_type="wsd_1sqrt", stable_frac=0.65, seed=20261227),
        # GPU 7: Strictly commercial_clean lineage arm (Apache-2.0/MIT/CC-BY-4.0)
        Herb380MArmSpec("h380_v2_comm_llrd90_l2sp1e4",      gpu_id=7, license_tier="commercial_clean", stage1_steps=400, stage2_steps=8000,  lr_backbone_s2=2.0e-5, lr_head_s2=2.0e-4, layer_decay=0.90, l2sp_lambda=1.0e-4, alpha_kd=0.75, kd_tau=1.8, perm_weight=0.30, freeze_below_layer=0, schedule_type="wsd_1sqrt", stable_frac=0.65, seed=20261228),
    ]


def herb_380m_v3_arms() -> list[Herb380MArmSpec]:
    """Herb-380M v3 8-GPU Campaign (#993): Cluster H+J winning recipe (llrd in {0.98, 1.00}, f0, l2sp, wsd_1sqrt)."""
    return [
        Herb380MArmSpec("h380_v3_llrd100_l2sp5e5_lr20", gpu_id=0, license_tier="all",              stage1_steps=400, stage2_steps=8000,  lr_backbone_s2=2.0e-5, lr_head_s2=2.0e-4, layer_decay=1.00, l2sp_lambda=5.0e-5, alpha_kd=0.75, kd_tau=1.8, perm_weight=0.30, freeze_below_layer=0, schedule_type="wsd_1sqrt", stable_frac=0.65, seed=20261231),
        Herb380MArmSpec("h380_v3_llrd98_l2sp5e5_lr20",  gpu_id=1, license_tier="all",              stage1_steps=400, stage2_steps=8000,  lr_backbone_s2=2.0e-5, lr_head_s2=2.0e-4, layer_decay=0.98, l2sp_lambda=5.0e-5, alpha_kd=0.75, kd_tau=1.8, perm_weight=0.30, freeze_below_layer=0, schedule_type="wsd_1sqrt", stable_frac=0.65, seed=20261232),
        Herb380MArmSpec("h380_v3_llrd100_l2sp1e4_lr20", gpu_id=2, license_tier="all",              stage1_steps=400, stage2_steps=8000,  lr_backbone_s2=2.0e-5, lr_head_s2=2.0e-4, layer_decay=1.00, l2sp_lambda=1.0e-4, alpha_kd=0.75, kd_tau=1.8, perm_weight=0.30, freeze_below_layer=0, schedule_type="wsd_1sqrt", stable_frac=0.65, seed=20261233),
        Herb380MArmSpec("h380_v3_llrd98_l2sp1e4_lr20",  gpu_id=3, license_tier="all",              stage1_steps=400, stage2_steps=8000,  lr_backbone_s2=2.0e-5, lr_head_s2=2.0e-4, layer_decay=0.98, l2sp_lambda=1.0e-4, alpha_kd=0.75, kd_tau=1.8, perm_weight=0.30, freeze_below_layer=0, schedule_type="wsd_1sqrt", stable_frac=0.65, seed=20261234),
        Herb380MArmSpec("h380_v3_llrd100_l2sp0_lr20",   gpu_id=4, license_tier="all",              stage1_steps=400, stage2_steps=8000,  lr_backbone_s2=2.0e-5, lr_head_s2=2.0e-4, layer_decay=1.00, l2sp_lambda=0.0,    alpha_kd=0.75, kd_tau=1.8, perm_weight=0.30, freeze_below_layer=0, schedule_type="wsd_1sqrt", stable_frac=0.65, seed=20261235),
        Herb380MArmSpec("h380_v3_llrd98_l2sp5e5_hkd",   gpu_id=5, license_tier="all",              stage1_steps=400, stage2_steps=8000,  lr_backbone_s2=2.0e-5, lr_head_s2=2.0e-4, layer_decay=0.98, l2sp_lambda=5.0e-5, alpha_kd=0.85, kd_tau=2.0, perm_weight=0.30, freeze_below_layer=0, schedule_type="wsd_1sqrt", stable_frac=0.65, seed=20261236),
        Herb380MArmSpec("h380_v3_llrd100_l2sp5e5_320k", gpu_id=6, license_tier="all",              stage1_steps=400, stage2_steps=10000, lr_backbone_s2=1.8e-5, lr_head_s2=1.8e-4, layer_decay=1.00, l2sp_lambda=5.0e-5, alpha_kd=0.75, kd_tau=1.8, perm_weight=0.30, freeze_below_layer=0, schedule_type="wsd_1sqrt", stable_frac=0.65, seed=20261237),
        Herb380MArmSpec("h380_v3_comm_llrd98_l2sp5e5",  gpu_id=7, license_tier="commercial_clean", stage1_steps=400, stage2_steps=8000,  lr_backbone_s2=2.0e-5, lr_head_s2=2.0e-4, layer_decay=0.98, l2sp_lambda=5.0e-5, alpha_kd=0.75, kd_tau=1.8, perm_weight=0.30, freeze_below_layer=0, schedule_type="wsd_1sqrt", stable_frac=0.65, seed=20261238),
    ]


def apply_arm_overrides(
    arm: Herb380MArmSpec,
    *,
    llrd: float | None = None,
    l2sp_lambda: float | None = None,
    stable_frac: float | None = None,
) -> Herb380MArmSpec:
    """Applies validated CLI overrides (--llrd, --l2sp-lambda, --stable-frac) to an Herb380MArmSpec."""
    updates: dict[str, Any] = {}
    if llrd is not None:
        if not (0.0 < float(llrd) <= 1.0):
            raise ValueError(f"--llrd must be in (0.0, 1.0], got {llrd}")
        updates["layer_decay"] = float(llrd)
    if l2sp_lambda is not None:
        if float(l2sp_lambda) < 0.0:
            raise ValueError(f"--l2sp-lambda must be >= 0.0, got {l2sp_lambda}")
        updates["l2sp_lambda"] = float(l2sp_lambda)
    if stable_frac is not None:
        if not (0.0 < float(stable_frac) < 1.0):
            raise ValueError(f"--stable-frac must be in (0.0, 1.0), got {stable_frac}")
        updates["stable_frac"] = float(stable_frac)
    return dataclasses.replace(arm, **updates) if updates else arm


def default_8gpu_campaign_arms() -> list[Herb380MArmSpec]:
    """Balanced 8-GPU Phase 5B v2 campaign: 4x full super-teacher + 4x commercial_clean flagship."""
    return [
        # GPUs 0-3: Full `typed_decisions_master_v1` (61 stratified shards) -> 52-54+ super-teacher
        Herb380MArmSpec("h380_full_lr20_p25_s1", gpu_id=0, license_tier="all", lr_backbone_s2=8.0e-6, perm_weight=0.25, freeze_below_layer=0, seed=20261201),
        Herb380MArmSpec("h380_full_lr15_p30_s2", gpu_id=1, license_tier="all", lr_backbone_s2=5.0e-6, perm_weight=0.30, freeze_below_layer=0, seed=20261202),
        Herb380MArmSpec("h380_full_lr25_f4_s3",  gpu_id=2, license_tier="all", lr_backbone_s2=1.2e-5, perm_weight=0.25, freeze_below_layer=8, seed=20261203),
        Herb380MArmSpec("h380_full_highkd_s4",   gpu_id=3, license_tier="all", lr_backbone_s2=1.0e-5, alpha_kd=0.85, kd_tau=2.0, freeze_below_layer=4, seed=20261204),
        # GPUs 4-7: Strictly `commercial_clean` lineage -> Apache-2.0/MIT commercial flagship
        Herb380MArmSpec("h380_comm_lr20_p25_s5", gpu_id=4, license_tier="commercial_clean", lr_backbone_s2=8.0e-6, perm_weight=0.25, freeze_below_layer=0, seed=20261205),
        Herb380MArmSpec("h380_comm_lr15_p35_s6", gpu_id=5, license_tier="commercial_clean", lr_backbone_s2=5.0e-6, perm_weight=0.35, freeze_below_layer=0, seed=20261206),
        Herb380MArmSpec("h380_comm_lr25_f4_s7",  gpu_id=6, license_tier="commercial_clean", lr_backbone_s2=1.2e-5, perm_weight=0.25, freeze_below_layer=8, seed=20261207),
        Herb380MArmSpec("h380_comm_s2500_s8",    gpu_id=7, license_tier="commercial_clean", stage2_steps=1800, lr_backbone_s2=1.0e-5, freeze_below_layer=4, seed=20261208),
    ]


def build_head_param_groups(
    model: nn.Module,
    *,
    lr_head: float,
    weight_decay: float = 0.01,
) -> list[dict[str, Any]]:
    """Builds Stage-1 head-only AdamW param groups with strict zero-WD exemption audit (#715)."""
    from testforge.training.losses import audit_zero_wd_names, is_zero_wd_param

    decay_params: list[nn.Parameter] = []
    decay_names: list[str] = []
    zero_params: list[nn.Parameter] = []
    zero_names: list[str] = []
    for name, param in model.named_parameters():
        if not name.startswith("head.") or not param.requires_grad:
            continue
        if is_zero_wd_param(name, ndim=param.ndim):
            zero_params.append(param)
            zero_names.append(name)
        else:
            decay_params.append(param)
            decay_names.append(name)
    groups: list[dict[str, Any]] = []
    if decay_params:
        groups.append({"params": decay_params, "param_names": decay_names, "lr": float(lr_head), "weight_decay": float(weight_decay)})
    if zero_params:
        groups.append({"params": zero_params, "param_names": zero_names, "lr": float(lr_head), "weight_decay": 0.0})
    violations = audit_zero_wd_names(groups)
    if violations:
        raise AssertionError(f"Stage-1 zero-WD audit failed on: {violations}")
    return groups


def build_layerwise_param_groups(
    model: nn.Module,
    *,
    lr_backbone: float,
    lr_head: float,
    layer_decay: float = 0.95,
    num_layers: int = 24,
    weight_decay: float = 0.01,
    freeze_below_layer: int = 0,
) -> list[dict[str, Any]]:
    """Builds AdamW parameter groups with exponential layerwise LR decay & strict zero-WD audit (#715)."""
    from testforge.training.losses import audit_zero_wd_names, is_zero_wd_param

    groups_map: dict[tuple[float, float], list[nn.Parameter]] = {}
    names_map: dict[tuple[float, float], list[str]] = {}

    for name, param in model.named_parameters():
        is_head = name.startswith("head.")
        if not is_head and freeze_below_layer > 0:
            if name.startswith("backbone.embed_tokens"):
                param.requires_grad = False
                continue
            if name.startswith("backbone.layers."):
                parts = name.split(".")
                if len(parts) > 2 and parts[2].isdigit() and int(parts[2]) < freeze_below_layer:
                    param.requires_grad = False
                    continue

        param.requires_grad = True
        wd = 0.0 if is_zero_wd_param(name, ndim=param.ndim) else float(weight_decay)

        if is_head:
            lr = float(lr_head)
        elif name.startswith("backbone.layers."):
            parts = name.split(".")
            layer_idx = int(parts[2]) if len(parts) > 2 and parts[2].isdigit() else (num_layers - 1)
            lr = float(lr_backbone) * (float(layer_decay) ** (num_layers - 1 - layer_idx))
        elif name.startswith("backbone.embed_tokens"):
            lr = float(lr_backbone) * (float(layer_decay) ** num_layers)
        else:
            lr = float(lr_backbone)

        key = (round(lr, 10), wd)
        groups_map.setdefault(key, []).append(param)
        names_map.setdefault(key, []).append(name)

    groups = [
        {"params": ps, "param_names": names_map[(lr, wd)], "lr": lr, "weight_decay": wd}
        for (lr, wd), ps in groups_map.items()
    ]
    violations = audit_zero_wd_names(groups)
    if violations:
        raise AssertionError(f"Stage-2 zero-WD audit failed on: {violations}")
    return groups


def snapshot_backbone_l2sp_anchor(model: nn.Module) -> dict[str, torch.Tensor]:
    """Snapshots trainable non-zero-WD backbone weights (`soup_X2` init) for L2-SP regularization.

    Excludes `head.*` parameters and all zero-WD parameters (RMSNorm/LayerNorm weights, biases,
    and 1D scalars) so the strict `#715` zero-WD invariant is preserved under L2-SP.
    """
    from testforge.training.losses import is_zero_wd_param

    anchor: dict[str, torch.Tensor] = {}
    for name, param in model.named_parameters():
        if not name.startswith("backbone.") or not param.requires_grad:
            continue
        if is_zero_wd_param(name, ndim=param.ndim):
            continue
        anchor[name] = param.detach().clone()
    return anchor


def compute_l2sp_loss(
    model: nn.Module,
    anchor_weights: Mapping[str, torch.Tensor] | None,
    *,
    l2sp_lambda: float,
) -> torch.Tensor:
    """Computes L2-SP elastic weight anchor `0.5 * lambda * sum(||w - w_init||_2^2)` on backbone decay params."""
    first_param = next(model.parameters(), None)
    device = first_param.device if first_param is not None else torch.device("cpu")
    if float(l2sp_lambda) <= 0.0 or not anchor_weights:
        return torch.zeros((), dtype=torch.float32, device=device)

    total_sq: torch.Tensor | None = None
    for name, param in model.named_parameters():
        if not param.requires_grad or name not in anchor_weights:
            continue
        w0 = anchor_weights[name].to(device=param.device, dtype=torch.float32)
        diff_sq = (param.float() - w0).pow(2).sum()
        total_sq = diff_sq if total_sq is None else (total_sq + diff_sq)

    if total_sq is None:
        return torch.zeros((), dtype=torch.float32, device=device)
    return 0.5 * float(l2sp_lambda) * total_sq


def compute_decision_kd_step_loss(
    student_logits: torch.Tensor,
    *,
    gold_idx: int | None = None,
    teacher_probs: Sequence[float] | None = None,
    rev_logits: torch.Tensor | None = None,
    alpha_kd: float = 0.75,
    kd_tau: float = 1.8,
    perm_weight: float = 0.25,
) -> dict[str, torch.Tensor]:
    """Composite loss: gold-gated dual-T KL + hard CE + 2-order option permutation consistency."""
    s_f = student_logits.float()
    losses: dict[str, torch.Tensor] = {}

    ce = s_f.new_zeros(())
    if gold_idx is not None and 0 <= int(gold_idx) < int(s_f.shape[-1]):
        ce = F.cross_entropy(s_f.unsqueeze(0), torch.tensor([int(gold_idx)], device=s_f.device))
    losses["ce"] = ce

    kd = s_f.new_zeros(())
    use_kd = False
    if teacher_probs is not None and len(teacher_probs) == int(s_f.shape[-1]):
        tp = torch.tensor(teacher_probs, dtype=torch.float32, device=s_f.device)
        tp = tp / tp.sum().clamp(min=1e-8)
        # Gold-gating: only apply KD when teacher agrees with gold (or when no hard gold exists)
        if gold_idx is None or int(tp.argmax().item()) == int(gold_idx):
            t_soft = F.softmax(torch.log(tp.clamp(min=1e-8)) / float(kd_tau), dim=-1)
            kd = F.kl_div(F.log_softmax(s_f / float(kd_tau), dim=-1), t_soft, reduction="sum") * (float(kd_tau) ** 2)
            use_kd = True
    losses["kd"] = kd

    perm = s_f.new_zeros(())
    if rev_logits is not None and rev_logits.shape == s_f.shape:
        rev_aligned = torch.flip(rev_logits.float(), dims=[-1])
        p_fwd = F.softmax(s_f.detach(), dim=-1)
        p_rev = F.softmax(rev_aligned.detach(), dim=-1)
        perm = 0.5 * (
            F.kl_div(F.log_softmax(s_f, dim=-1), p_rev, reduction="sum")
            + F.kl_div(F.log_softmax(rev_aligned, dim=-1), p_fwd, reduction="sum")
        )
    losses["perm"] = perm

    base = (float(alpha_kd) * kd + (1.0 - float(alpha_kd)) * ce) if use_kd else ce
    losses["loss"] = base + float(perm_weight) * perm
    return losses


def resolve_training_shards(
    manifest_path: Path,
    *,
    license_tier: str = "all",
    bucket_root: Path | None = None,
) -> list[dict[str, Any]]:
    """Selects strictly non-eval, firewall-passed text decision shards from typed_decisions_master_v1."""
    manifest = load_master_manifest(
        manifest_path,
        license_tier=license_tier,  # type: ignore[arg-type]
        modalities="text",
        include_eval=False,
    )
    root = (bucket_root or Path("~/bucket")).expanduser()
    selected: list[dict[str, Any]] = []
    for sh in manifest.get("shards", []):
        if sh.get("role") == "eval_only" or sh.get("firewall_status") not in ("train_cleared", "PASS"):
            continue
        rel = str(sh.get("rel_path", ""))
        selected.append(
            {
                "id": sh["id"],
                "path": str(root / rel) if rel else "",
                "license_tier": sh.get("license_tier"),
                "num_rows": int(sh.get("num_rows", 0)),
                "schema_adapter": sh.get("schema_adapter"),
            }
        )
    return selected


def build_campaign_plan(
    *,
    init_dir: Path,
    manifest_path: Path,
    out_root: Path,
    campaign: str = "default",
) -> dict[str, Any]:
    """Emits a deterministic 8-GPU Herb-380M campaign plan without touching GPUs."""
    if campaign == "herb_380m_v3":
        arms = herb_380m_v3_arms()
        campaign_name = "herb_380m_v3_8gpu"
    elif campaign == "herb_380m_v2":
        arms = herb_380m_v2_arms()
        campaign_name = "herb_380m_v2_8gpu"
    elif campaign == "cluster_h":
        arms = cluster_h_phase_a_arms()
        campaign_name = "cluster_h_phase_a_380m_8gpu"
    else:
        arms = default_8gpu_campaign_arms()
        campaign_name = "herb_380m_phase5b_8gpu"
    shards_all = resolve_training_shards(manifest_path, license_tier="all") if manifest_path.is_file() else []
    shards_comm = (
        resolve_training_shards(manifest_path, license_tier="commercial_clean") if manifest_path.is_file() else []
    )
    return {
        "campaign": campaign_name,
        "init_dir": str(init_dir),
        "manifest_path": str(manifest_path),
        "out_root": str(out_root),
        "shard_counts": {
            "all_text_shards": len(shards_all),
            "all_text_rows": sum(s["num_rows"] for s in shards_all),
            "commercial_clean_text_shards": len(shards_comm),
            "commercial_clean_text_rows": sum(s["num_rows"] for s in shards_comm),
        },
        "arms": [dataclasses.asdict(a) for a in arms],
        "post_train_soup": {
            "full_soup_arms": [a.name for a in arms if a.license_tier == "all"],
            "commercial_soup_arms": [a.name for a in arms if a.license_tier == "commercial_clean"],
        },
        "target_gates": {
            "official_di03_o1": ">= 50.0-52.0 (beat Cluster H 45.28 & rival/beat vela3-fast 50.36)"
            if campaign in ("herb_380m_v2", "herb_380m_v3")
            else ">= 52.0 (beat vela3-fast 50.36 by +1.6 to +3.6 pts)",
            "demo01_o1_o2": ">= 95.0%",
            "h2_entity_binding": ">= 82.0%",
            "v11_val": ">= 86.5%" if campaign in ("herb_380m_v2", "herb_380m_v3") else ">= 89.0%",
            "ex418_p_unpaid": "<= 0.15",
            "candle_rust_parity": "max_abs_diff < 1e-3 (zero Rust code changes)",
        },
    }


def save_portable_herb_380m_checkpoint(
    model: nn.Module,
    *,
    init_dir: Path,
    out_dir: Path,
    metrics: Mapping[str, Any] | None = None,
) -> Path:
    """Exports a Candle-ready Herb-380M checkpoint (model.safetensors + joint_head.safetensors)."""
    from safetensors.torch import save_file

    out_dir.mkdir(parents=True, exist_ok=True)
    for item in init_dir.iterdir():
        if item.is_file() and item.name not in ("model.safetensors", "joint_head.safetensors"):
            shutil.copy2(item, out_dir / item.name)

    from testforge.modeling.herb_380m_surgery import normalize_portable_head_state_dict

    backbone_sd = {
        k: v.detach().to(dtype=torch.bfloat16).cpu().contiguous()
        for k, v in model.backbone.state_dict().items()  # type: ignore[union-attr]
    }
    head_sd = normalize_portable_head_state_dict(model.head.state_dict())  # type: ignore[union-attr]
    save_file(backbone_sd, str(out_dir / "model.safetensors"))
    save_file(head_sd, str(out_dir / "joint_head.safetensors"))
    if metrics is not None:
        (out_dir / "train_metrics.json").write_text(json.dumps(dict(metrics), indent=2) + "\n", encoding="utf-8")
    return out_dir


def soup_herb_380m_checkpoints(
    ckpt_dirs: Sequence[Path],
    out_dir: Path,
    *,
    weights: Sequence[float] | None = None,
) -> Path:
    """Uniform or weighted parameter soup across trained Herb-380M checkpoints (`soup_H380`)."""
    from safetensors.torch import load_file, save_file

    if not ckpt_dirs:
        raise ValueError("ckpt_dirs must be non-empty")
    ws = [1.0 / len(ckpt_dirs)] * len(ckpt_dirs) if weights is None else list(weights)
    w_sum = sum(ws)
    ws = [float(w) / w_sum for w in ws]

    out_dir.mkdir(parents=True, exist_ok=True)
    for item in ckpt_dirs[0].iterdir():
        if item.is_file() and item.name not in ("model.safetensors", "joint_head.safetensors"):
            shutil.copy2(item, out_dir / item.name)

    from testforge.modeling.herb_380m_surgery import normalize_portable_head_state_dict

    for fname, out_dtype in (("model.safetensors", torch.bfloat16), ("joint_head.safetensors", torch.float32)):
        acc: dict[str, torch.Tensor] = {}
        for ckpt, w in zip(ckpt_dirs, ws):
            sd = load_file(str(ckpt / fname), device="cpu")
            for k, v in sd.items():
                term = v.float() * float(w)
                acc[k] = term if k not in acc else (acc[k] + term)
        if fname == "joint_head.safetensors":
            acc = normalize_portable_head_state_dict(acc)
        save_file({k: v.to(dtype=out_dtype).contiguous() for k, v in acc.items()}, str(out_dir / fname))
    return out_dir


def _resolve_gold_index(
    kind: str,
    gold: Any,
    perm_keys: Sequence[str],
    orig_options: Any,
) -> int | None:
    """Maps canonical gold value (scalar or stage_decision_v1 dict) into an index in ``perm_keys``."""
    if isinstance(gold, Mapping):
        if "label" in gold and gold["label"] is not None:
            gold = gold["label"]
        elif "answer" in gold and gold["answer"] is not None:
            gold = gold["answer"]
        elif "value" in gold and gold["value"] is not None:
            gold = gold["value"]
        elif "score" in gold and gold["score"] is not None:
            gold = gold["score"]
        elif "choice" in gold and gold["choice"] is not None:
            gold = gold["choice"]
        elif "noul" in gold and gold["noul"] is not None:
            gold = float(gold["noul"]) >= 0.5
        elif isinstance(gold.get("probabilities"), Mapping) and gold["probabilities"]:
            gold = max(gold["probabilities"].items(), key=lambda kv: float(kv[1]))[0]

    if kind == "noul":
        is_true: bool | None = None
        if isinstance(gold, bool):
            is_true = gold
        elif isinstance(gold, int):
            is_true = gold != 0
        elif isinstance(gold, float):
            is_true = gold >= 0.5
        else:
            s = str(gold).strip().lower()
            if s in ("true", "yes", "1", "present", "supported", "valid"):
                is_true = True
            elif s in ("false", "no", "0", "absent", "unsupported", "invalid"):
                is_true = False
        if is_true is None:
            return None
        keys = [str(k).strip().lower() for k in perm_keys] if perm_keys else ["true", "false"]
        target = "true" if is_true else "false"
        if target in keys:
            return keys.index(target)
        return 0 if is_true else 1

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


def _extract_teacher_probs(raw_row: Mapping[str, Any], perm_keys: Sequence[str]) -> list[float] | None:
    """Extracts aligned teacher probability vector if present in the shard row."""
    tp = raw_row.get("teacher_probs")
    if tp is None:
        tp = raw_row.get("karpo_probs")
    if isinstance(tp, str):
        try:
            tp = json.loads(tp)
        except Exception:
            tp = None

    def _scalar_noul(val: Any) -> list[float] | None:
        if (
            list(perm_keys) == ["true", "false"]
            and isinstance(val, (int, float))
            and not isinstance(val, bool)
        ):
            p_true = max(0.0, min(1.0, float(val)))
            return [p_true, 1.0 - p_true]
        return None

    scalar_hit = _scalar_noul(tp)
    if scalar_hit is not None:
        return scalar_hit

    if isinstance(tp, Mapping):
        # Unwrap single-key nested dict even when the outer question key collides with perm_keys (#889/#991).
        if len(tp) == 1:
            only_val = next(iter(tp.values()))
            if isinstance(only_val, Mapping):
                tp = only_val
            else:
                scalar_inner = _scalar_noul(only_val)
                if scalar_inner is not None:
                    return scalar_inner
        elif not any(
            k in tp and isinstance(tp.get(k), (int, float)) and not isinstance(tp.get(k), bool)
            for k in perm_keys
        ):
            # Multi-question dict fallback: pick first nested Mapping (or scalar noul) if no flat numeric keys.
            for v in tp.values():
                if isinstance(v, Mapping):
                    tp = v
                    break
                scalar_inner = _scalar_noul(v)
                if scalar_inner is not None:
                    return scalar_inner

        if isinstance(tp, Mapping):
            vals: list[float] = []
            for k in perm_keys:
                v = tp.get(k, 0.0)
                if isinstance(v, (int, float)) and not isinstance(v, bool):
                    vals.append(float(v))
                else:
                    vals.append(0.0)
            if sum(vals) > 0:
                return vals
            if list(perm_keys) == ["true", "false"] and "noul" in tp:
                scalar_inner = _scalar_noul(tp["noul"])
                if scalar_inner is not None:
                    return scalar_inner

    if isinstance(tp, (list, tuple)) and len(tp) == len(perm_keys):
        vals = [float(x) for x in tp if isinstance(x, (int, float)) and not isinstance(x, bool)]
        if len(vals) == len(perm_keys) and sum(vals) > 0:
            return vals
    return None


def iter_training_examples(
    shards: Sequence[Mapping[str, Any]],
    *,
    max_examples: int,
    seed: int = 20261201,
    broad_tier_frac: float = 0.72,
) -> list[dict[str, Any]]:
    """Two-Tier Hierarchical (`0.72` Broad Core / `0.28` Specialist & Replay) streaming sampler (#681/#710).

    When given a single pre-built clean-slate pack (`cluster_h_clean_slate_v1.parquet`), streams
    directly via `ParquetFile.iter_batches(batch_size=4096)` (FUSE/RAM safe) and shuffles cleanly.
    """
    import pyarrow.parquet as pq

    rng = random.Random(seed)
    shard_list = [sh for sh in shards if sh.get("path") and Path(str(sh["path"])).is_file()]
    if not shard_list:
        raise FileNotFoundError("No readable training shards found on disk.")

    broad_tokens = (
        "v19_stage1",
        "v20_stage2",
        "v11_1_stage",
        "v26_",
        "v37_",
        "v39_",
        "v41_",
        "v43_",
        "v47c",
        "v51_",
        "v52_",
        "v53_",
        "v54_",
        "v55_",
        "cluster_h_clean_slate",
        "commercial_clean_broad_qa",
        "commercial_clean_reasoning_v2",
        "herb_380m_v2",
        "herb_380m_v3",
    )

    if len(shard_list) == 1:
        quotas = [max_examples]
    else:
        broad_idx: list[int] = []
        spec_idx: list[int] = []
        for idx, sh in enumerate(shard_list):
            name_l = str(sh.get("rel_path") or sh.get("path") or "").lower()
            if any(tok in name_l for tok in broad_tokens):
                broad_idx.append(idx)
            else:
                spec_idx.append(idx)

        quotas = [0] * len(shard_list)
        if broad_idx and spec_idx:
            broad_budget = int(round(max_examples * float(broad_tier_frac)))
            spec_budget = max(1, max_examples - broad_budget)
            for idxs, budget in ((broad_idx, broad_budget), (spec_idx, spec_budget)):
                ws = [math.sqrt(max(1.0, float(shard_list[i].get("num_rows") or shard_list[i].get("rows") or 10000))) for i in idxs]
                w_sum = sum(ws) or 1.0
                min_q = max(1, min(16, budget // max(1, len(idxs))))
                for i, w in zip(idxs, ws):
                    quotas[i] = max(min_q, int(round(budget * (w / w_sum))))
        else:
            prebalanced_tokens = ("herb_380m_v2", "herb_380m_v3", "cluster_h_clean_slate")
            is_prebalanced = len(shard_list) <= 4 and all(
                any(tok in str(sh.get("rel_path") or sh.get("path") or "").lower() for tok in prebalanced_tokens)
                for sh in shard_list
            )
            if is_prebalanced:
                # Preserve exact proportional tier ratios across pre-balanced v2/v3 packs (#998).
                ws = [max(1.0, float(sh.get("num_rows") or sh.get("rows") or 10000)) for sh in shard_list]
            else:
                ws = [math.sqrt(max(1.0, float(sh.get("num_rows") or sh.get("rows") or 10000))) for sh in shard_list]
            w_sum = sum(ws) or 1.0
            min_q = 1 if is_prebalanced else max(1, min(16, max_examples // max(1, len(shard_list))))
            quotas = [max(min_q, int(round(max_examples * (w / w_sum)))) for w in ws]

    def _valid_canon(raw_obj: dict[str, Any], adapter: Any, sh_meta: Mapping[str, Any]) -> dict[str, Any] | None:
        canon = adapt_row_to_canonical(raw_obj, schema_adapter=adapter, source_meta=sh_meta)
        tt = str(canon.get("task_type") or "choice").lower()
        if tt not in ("choice", "score", "noul"):
            return None
        opts = canon.get("options")
        if tt in ("choice", "score") and (not opts or (isinstance(opts, (list, dict)) and len(opts) < 2)):
            return None
        return {"canon": canon, "raw": raw_obj}

    examples: list[dict[str, Any]] = []
    shards_used = 0
    for sh, quota in zip(shard_list, quotas):
        sh_path = Path(str(sh["path"]))
        adapter = sh.get("schema_adapter")
        sh_rows: list[dict[str, Any]] = []

        if sh_path.suffix.lower() in (".jsonl", ".ndjson"):
            raw_lines: list[dict[str, Any]] = []
            with sh_path.open("r", encoding="utf-8") as fh:
                for line in fh:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        obj = json.loads(line)
                    except Exception:
                        continue
                    if isinstance(obj, dict):
                        raw_lines.append(obj)
            rng.shuffle(raw_lines)
            for obj in raw_lines:
                item = _valid_canon(obj, adapter, sh)
                if item is not None:
                    sh_rows.append(item)
                    if len(sh_rows) >= quota:
                        break
        else:
            try:
                pf = pq.ParquetFile(str(sh_path))
            except Exception as exc:
                print(f"[herb-380m] WARNING skipping unreadable parquet shard {sh_path.name}: {exc}", flush=True)
                continue
            total_pf_rows = int(pf.metadata.num_rows) if pf.metadata is not None else 0
            # Streaming stride/reservoir sampling via iter_batches(4096) — never loads an 820k row group at once!
            keep_prob = min(1.0, (float(quota) * 1.25) / float(max(1, total_pf_rows))) if total_pf_rows > quota else 1.0
            for batch in pf.iter_batches(batch_size=4096):
                py_rows = batch.to_pylist()
                rng.shuffle(py_rows)
                for raw in py_rows:
                    if keep_prob < 1.0 and rng.random() > keep_prob:
                        continue
                    item = _valid_canon(raw, adapter, sh)
                    if item is not None:
                        sh_rows.append(item)
                        if len(sh_rows) >= quota:
                            break
                if len(sh_rows) >= quota:
                    break
        if sh_rows:
            shards_used += 1
            examples.extend(sh_rows)

    if not examples:
        raise RuntimeError("Zero valid decision examples extracted from training shards.")
    rng.shuffle(examples)
    if len(examples) > max_examples:
        examples = examples[:max_examples]
    print(
        f"[herb-380m] Two-Tier streaming sampling: loaded {len(examples)} examples across {shards_used}/{len(shard_list)} shards",
        flush=True,
    )
    return examples


def load_herb_380m_for_training(
    init_dir: Path,
    *,
    device: torch.device,
    max_seq_len: int = 4096,
) -> tuple[nn.Module, Any]:
    """Loads Herb-380M (`HerbForDecisions`) with BF16 backbone + FP32 PortableHybridSetAttentionHead."""
    from transformers import AutoModelForMultipleChoice, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(str(init_dir), trust_remote_code=True, local_files_only=True)
    model = AutoModelForMultipleChoice.from_pretrained(
        str(init_dir),
        trust_remote_code=True,
        local_files_only=True,
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
        max_seq_len=int(max_seq_len),
        tokenizer=tokenizer,
    )
    model.to(device)
    if hasattr(model, "head") and model.head is not None:
        model.head.float()
    return model, tokenizer


def _run_stage_loop(
    model: nn.Module,
    *,
    examples: Sequence[Mapping[str, Any]],
    optimizer: torch.optim.Optimizer,
    steps: int,
    stage_name: str,
    arm: Herb380MArmSpec,
    grad_accum: int = 1,
    micro_batch: int = 4,
    token_budget: int = 16384,
    max_grad_norm: float = 1.0,
    save_every_steps: int = 0,
    checkpoint_cb: Any = None,
    l2sp_anchor: Mapping[str, torch.Tensor] | None = None,
) -> list[dict[str, float | int | str]]:
    """Executes ``steps`` optimizer updates with token-budget dynamic microbatching, L2-SP, & WSD/cosine LR."""
    model.train()
    records: list[dict[str, float | int | str]] = []
    ex_idx = 0
    n_ex = len(examples)
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    use_cuda_bf16 = torch.cuda.is_available() and any(p.is_cuda for p in trainable_params)

    sched_type = "cosine" if stage_name == "stage1_head" else arm.schedule_type
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lr_lambda=build_lr_lambda(steps, schedule_type=sched_type, stable_frac=arm.stable_frac),
    )
    target_examples_per_step = max(1, int(grad_accum))
    mb_cap = max(1, min(int(micro_batch), target_examples_per_step))
    t_stage0 = time.time()

    for step in range(1, steps + 1):
        optimizer.zero_grad(set_to_none=True)
        accum_loss = 0.0
        accum_ce = 0.0
        accum_kd = 0.0
        accum_perm = 0.0
        valid_examples = 0

        # Prepare target_examples_per_step valid items for this optimizer step
        prepared: list[tuple[list[Any], int | None, list[float] | None, int]] = []
        attempts = 0
        max_attempts = max(12, target_examples_per_step * 4)
        while len(prepared) < target_examples_per_step and attempts < max_attempts:
            attempts += 1
            ex = examples[ex_idx % n_ex]
            ex_idx += 1
            canon = ex["canon"]
            raw = ex["raw"]
            tt = str(canon["task_type"]).lower()
            opts = canon["options"]

            raw_state_ids = model._tokenize_state(canon["state"], tokenizer=model.tokenizer, parse_json_state=True)
            try:
                _, meta, passes = model._prepare_question_spec(
                    raw_state_ids,
                    question=canon["question"],
                    options=opts if tt == "choice" else None,
                    levels=opts if tt == "score" else None,
                    kind=tt,
                    orders=2 if tt in ("choice", "score") else 1,
                    tokenizer=model.tokenizer,
                    max_seq_len=model.max_seq_len,
                    on_overflow="truncate",
                    warn_on_truncate=False,
                )
            except ValueError:
                continue
            if tt == "choice":
                perm_keys = (meta.get("perm_keys") or [[]])[0]
            elif tt == "score":
                perm_keys = list(meta.get("keys") or opts or [])
            else:  # noul: modeling_herb._prepare_question_spec & render.rs emit ["true", "false"]
                perm_keys = ["true", "false"]
            gold_idx = _resolve_gold_index(tt, canon.get("gold"), perm_keys, opts)
            teacher_probs = _extract_teacher_probs(raw, perm_keys) if perm_keys else None
            if gold_idx is None and teacher_probs is None:
                continue
            max_pass_len = max((len(p[0]) for p in passes), default=1)
            prepared.append((list(passes), gold_idx, teacher_probs, int(max_pass_len)))

        if not prepared:
            continue

        # Sort prepared items by sequence length to minimize padding inside each GPU micro-batch!
        prepared.sort(key=lambda item: item[3])

        # Pack into dynamic token-budget micro-batches (up to mb_cap examples & token_budget padded tokens)
        micro_batches: list[list[tuple[list[Any], int | None, list[float] | None, int]]] = []
        cur_mb: list[tuple[list[Any], int | None, list[float] | None, int]] = []
        cur_seqs = 0
        cur_max_len = 0
        for item in prepared:
            n_seqs_item = len(item[0])
            new_max_len = max(cur_max_len, item[3])
            new_seqs = cur_seqs + n_seqs_item
            if cur_mb and (len(cur_mb) >= mb_cap or (new_seqs * new_max_len > int(token_budget))):
                micro_batches.append(cur_mb)
                cur_mb = [item]
                cur_seqs = n_seqs_item
                cur_max_len = item[3]
            else:
                cur_mb.append(item)
                cur_seqs = new_seqs
                cur_max_len = new_max_len
        if cur_mb:
            micro_batches.append(cur_mb)

        denom = float(len(prepared))
        for mb in micro_batches:
            flat_passes: list[Any] = []
            slices: list[tuple[int, int, int | None, list[float] | None]] = []
            offset = 0
            for passes_i, g_i, tp_i, _ in mb:
                flat_passes.extend(passes_i)
                slices.append((offset, len(passes_i), g_i, tp_i))
                offset += len(passes_i)

            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_cuda_bf16):
                logits_list = model._score_spans_batch(flat_passes, calibrate=False)

            mb_loss_terms: list[torch.Tensor] = []
            for start_idx, cnt_p, g_i, tp_i in slices:
                fwd_logits = logits_list[start_idx]
                rev_logits = logits_list[start_idx + 1] if cnt_p > 1 else None
                step_losses = compute_decision_kd_step_loss(
                    fwd_logits,
                    gold_idx=g_i,
                    teacher_probs=tp_i,
                    rev_logits=rev_logits,
                    alpha_kd=arm.alpha_kd,
                    kd_tau=arm.kd_tau,
                    perm_weight=arm.perm_weight,
                )
                li = step_losses["loss"]
                if not torch.isfinite(li):
                    raise FloatingPointError(f"[{stage_name} step={step}] Non-finite loss: {li.item()}")
                if li.requires_grad:
                    mb_loss_terms.append(li)
                    accum_loss += float(li.item())
                    accum_ce += float(step_losses["ce"].item())
                    accum_kd += float(step_losses["kd"].item())
                    accum_perm += float(step_losses["perm"].item())
                    valid_examples += 1

            if mb_loss_terms:
                (torch.stack(mb_loss_terms).sum() / denom).backward()

        if valid_examples == 0:
            continue

        l2sp_val = 0.0
        if l2sp_anchor and float(arm.l2sp_lambda) > 0.0:
            l2sp_loss = compute_l2sp_loss(model, l2sp_anchor, l2sp_lambda=arm.l2sp_lambda)
            if not torch.isfinite(l2sp_loss):
                raise FloatingPointError(f"[{stage_name} step={step}] Non-finite L2-SP loss: {l2sp_loss.item()}")
            if l2sp_loss.requires_grad:
                l2sp_loss.backward()
            l2sp_val = float(l2sp_loss.item())

        for p in trainable_params:
            if p.grad is not None and not torch.isfinite(p.grad).all():
                raise FloatingPointError(f"[{stage_name} step={step}] Non-finite gradient detected!")

        grad_norm = float(torch.nn.utils.clip_grad_norm_(trainable_params, max_grad_norm).item())
        if not math.isfinite(grad_norm):
            raise FloatingPointError(f"[{stage_name} step={step}] Non-finite grad_norm: {grad_norm}")
        optimizer.step()
        scheduler.step()

        rec = {
            "stage": stage_name,
            "step": step,
            "loss": round(accum_loss / max(1, valid_examples) + l2sp_val, 5),
            "ce": round(accum_ce / max(1, valid_examples), 5),
            "kd": round(accum_kd / max(1, valid_examples), 5),
            "perm": round(accum_perm / max(1, valid_examples), 5),
            "l2sp": round(l2sp_val, 6),
            "grad_norm": round(grad_norm, 5),
            "ex_per_sec": round((step * target_examples_per_step) / max(1e-3, time.time() - t_stage0), 1),
        }
        records.append(rec)
        if step == 1 or step % 50 == 0 or step == steps:
            l2sp_str = f" l2sp={rec['l2sp']:.5f}" if l2sp_val > 0.0 else ""
            print(
                f"[{arm.name}][{stage_name}] step={step}/{steps} "
                f"loss={rec['loss']:.4f} ce={rec['ce']:.4f} kd={rec['kd']:.4f} "
                f"perm={rec['perm']:.4f}{l2sp_str} grad_norm={rec['grad_norm']:.4f} "
                f"ex/s={rec['ex_per_sec']}",
                flush=True,
            )
        if save_every_steps > 0 and checkpoint_cb is not None and step % save_every_steps == 0 and step < steps:
            checkpoint_cb(step, rec)
    return records


def run_arm_training(
    arm: Herb380MArmSpec,
    *,
    init_dir: Path,
    manifest_path: Path,
    bucket_root: Path | None,
    out_dir: Path,
    smoke_steps: int | None = None,
    max_seq_len: int = 4096,
    grad_accum: int = 32,
    micro_batch: int = 8,
    token_budget: int = 16384,
    save_every_steps: int = 0,
) -> dict[str, Any]:
    """Runs two-stage Phase 5B / Cluster H Herb-380M training (or N-step GPU smoke test) for one arm."""
    _configure_spark_runtime()
    random.seed(arm.seed)
    np.random.seed(arm.seed)
    torch.manual_seed(arm.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(arm.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    shards = resolve_training_shards(manifest_path, license_tier=arm.license_tier, bucket_root=bucket_root)

    if smoke_steps is not None:
        s1_steps = min(2, max(1, smoke_steps // 2))
        s2_steps = max(1, smoke_steps - s1_steps)
        eff_accum = 1
        eff_mb = 1
        max_ex = max(16, smoke_steps * 2)
    else:
        s1_steps = arm.stage1_steps
        s2_steps = arm.stage2_steps
        eff_accum = max(1, grad_accum)
        eff_mb = max(1, micro_batch)
        max_ex = (s1_steps + s2_steps) * eff_accum

    examples = iter_training_examples(shards, max_examples=max_ex, seed=arm.seed)
    model, _ = load_herb_380m_for_training(init_dir, device=device, max_seq_len=max_seq_len)

    t0 = time.time()
    # Stage 1: Frozen backbone head warmup with strict zero-WD audit (#715)
    for p in model.backbone.parameters():
        p.requires_grad = False
    for p in model.head.parameters():
        p.requires_grad = True
    s1_groups = build_head_param_groups(model, lr_head=arm.lr_head_s1, weight_decay=0.01)
    opt_s1 = torch.optim.AdamW(s1_groups)
    s1_count = min(len(examples), s1_steps * eff_accum)
    s1_examples = examples[:s1_count] if s1_count > 0 else examples
    s2_examples = examples[s1_count:] if len(examples) > s1_count else examples
    s1_logs = _run_stage_loop(
        model,
        examples=s1_examples,
        optimizer=opt_s1,
        steps=s1_steps,
        stage_name="stage1_head",
        arm=arm,
        grad_accum=eff_accum,
        micro_batch=eff_mb,
        token_budget=token_budget,
    )
    if smoke_steps is None and arm.gpu_id == 0:
        s1_ckpt_dir = out_dir.parent / "h380_stage1_head_only"
        save_portable_herb_380m_checkpoint(model, init_dir=init_dir, out_dir=s1_ckpt_dir)
        print(f"[{arm.name}] Saved Stage-1 frozen-backbone head-only baseline -> {s1_ckpt_dir}", flush=True)

    # Stage 2: Full-model layerwise-decay decision KD + permutation consistency (+ optional L2-SP anchor)
    num_layers = int(getattr(getattr(model, "config", None), "num_hidden_layers", 24))
    param_groups = build_layerwise_param_groups(
        model,
        lr_backbone=arm.lr_backbone_s2,
        lr_head=arm.lr_head_s2,
        layer_decay=arm.layer_decay,
        num_layers=num_layers,
        freeze_below_layer=arm.freeze_below_layer,
    )
    l2sp_anchor = snapshot_backbone_l2sp_anchor(model) if float(arm.l2sp_lambda) > 0.0 else None
    if l2sp_anchor is not None:
        print(
            f"[{arm.name}] L2-SP anchor enabled (lambda={arm.l2sp_lambda:g}, "
            f"anchored_tensors={len(l2sp_anchor)}, llrd={arm.layer_decay:.2f}, stable_frac={arm.stable_frac:.2f})",
            flush=True,
        )
    opt_s2 = torch.optim.AdamW(param_groups)

    def _mid_ckpt(step_num: int, _rec: dict[str, Any]) -> None:
        mid_dir = out_dir / f"ckpt_step_{step_num}"
        save_portable_herb_380m_checkpoint(model, init_dir=init_dir, out_dir=mid_dir)
        print(f"[{arm.name}] Saved mid-run checkpoint -> {mid_dir}", flush=True)

    s2_logs = _run_stage_loop(
        model,
        examples=s2_examples,
        optimizer=opt_s2,
        steps=s2_steps,
        stage_name="stage2_full",
        arm=arm,
        grad_accum=eff_accum,
        micro_batch=eff_mb,
        token_budget=token_budget,
        save_every_steps=int(save_every_steps) if smoke_steps is None else 0,
        checkpoint_cb=_mid_ckpt,
        l2sp_anchor=l2sp_anchor,
    )

    elapsed_s = round(time.time() - t0, 2)
    metrics = {
        "arm": dataclasses.asdict(arm),
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "smoke_steps": smoke_steps,
        "stage1_steps_run": s1_steps,
        "stage2_steps_run": s2_steps,
        "grad_accum": eff_accum,
        "micro_batch": eff_mb,
        "examples_loaded": len(examples),
        "elapsed_s": elapsed_s,
        "stage1_logs": s1_logs,
        "stage2_logs": s2_logs,
        "final_loss": s2_logs[-1]["loss"] if s2_logs else s1_logs[-1]["loss"],
        "final_grad_norm": s2_logs[-1]["grad_norm"] if s2_logs else s1_logs[-1]["grad_norm"],
    }
    save_portable_herb_380m_checkpoint(model, init_dir=init_dir, out_dir=out_dir, metrics=metrics)
    print(f"[{arm.name}] Saved checkpoint to {out_dir} in {elapsed_s}s", flush=True)
    return metrics


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Turnkey 8-GPU Phase 5B / Cluster H / v2 Herb-380M Trainer & Campaign Planner")
    ap.add_argument("--init-dir", type=Path, default=Path("~/bucket/research/herb_380m_init").expanduser())
    ap.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST_PATH.expanduser())
    ap.add_argument("--bucket-root", type=Path, default=Path("~/bucket").expanduser())
    ap.add_argument("--out-dir", type=Path, default=Path("runs/herb_380m_phase5b"))
    ap.add_argument("--campaign", choices=["default", "cluster_h", "herb_380m_v2", "herb_380m_v3"], default="default")
    ap.add_argument("--plan-only", action="store_true", help="Emit 8-GPU campaign plan JSON and exit")
    ap.add_argument("--arm", type=str, default=None, help="Run a single Herb380MArmSpec by name")
    ap.add_argument("--llrd", type=float, default=None, help="Override layerwise LR decay (e.g. 0.88-0.92)")
    ap.add_argument("--l2sp-lambda", type=float, default=None, help="Override L2-SP backbone anchor lambda (e.g. 1e-4)")
    ap.add_argument("--stable-frac", type=float, default=None, help="Override WSD stable_frac (e.g. 0.65 for 30%% cooldown)")
    ap.add_argument("--smoke-steps", type=int, default=None, help="Run an N-step GPU smoke test (e.g. 5)")
    ap.add_argument("--max-seq-len", type=int, default=4096)
    ap.add_argument("--grad-accum", type=int, default=32)
    ap.add_argument("--micro-batch", type=int, default=8)
    ap.add_argument("--token-budget", type=int, default=16384)
    ap.add_argument("--save-every-steps", type=int, default=0)
    ap.add_argument("--soup-dirs", type=Path, nargs="+", default=None, help="Checkpoint dirs to soup")
    ap.add_argument("--soup-out", type=Path, default=None, help="Output dir for souped checkpoint")
    return ap.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    if args.soup_dirs:
        if args.soup_out is None:
            raise SystemExit("--soup-out is required when --soup-dirs is provided")
        out = soup_herb_380m_checkpoints(args.soup_dirs, args.soup_out)
        print(f"[soup] Wrote {out}")
        return 0

    if args.plan_only:
        plan = build_campaign_plan(
            init_dir=args.init_dir,
            manifest_path=args.manifest,
            out_root=args.out_dir,
            campaign=args.campaign,
        )
        args.out_dir.mkdir(parents=True, exist_ok=True)
        out_json = args.out_dir / f"{args.campaign}_campaign_plan.json"
        out_json.write_text(json.dumps(plan, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(plan, indent=2))
        return 0

    if args.arm:
        all_arms = default_8gpu_campaign_arms() + cluster_h_phase_a_arms() + herb_380m_v2_arms() + herb_380m_v3_arms()
        arms_by_name = {a.name: a for a in all_arms}
        if args.arm not in arms_by_name:
            raise SystemExit(f"Unknown arm {args.arm!r}. Valid arms: {sorted(arms_by_name)}")
        arm = apply_arm_overrides(
            arms_by_name[args.arm],
            llrd=args.llrd,
            l2sp_lambda=args.l2sp_lambda,
            stable_frac=args.stable_frac,
        )
        run_arm_training(
            arm,
            init_dir=args.init_dir.expanduser(),
            manifest_path=args.manifest.expanduser(),
            bucket_root=args.bucket_root.expanduser(),
            out_dir=args.out_dir.expanduser(),
            smoke_steps=args.smoke_steps,
            max_seq_len=args.max_seq_len,
            grad_accum=args.grad_accum,
            micro_batch=args.micro_batch,
            token_budget=args.token_budget,
            save_every_steps=args.save_every_steps,
        )
        return 0

    raise SystemExit("Specify --plan-only, --arm <name>, or --soup-dirs <dirs...> --soup-out <dir>.")


if __name__ == "__main__":
    raise SystemExit(main())
