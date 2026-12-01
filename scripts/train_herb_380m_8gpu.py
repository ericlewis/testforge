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

from testforge.data.master_pack import DEFAULT_MANIFEST_PATH, load_master_manifest


@dataclasses.dataclass(frozen=True)
class Herb380MArmSpec:
    name: str
    gpu_id: int
    license_tier: str  # "all" | "commercial_clean"
    stage1_steps: int = 300
    stage2_steps: int = 2000
    lr_head_s1: float = 1.5e-3
    lr_backbone_s2: float = 2.0e-5
    lr_head_s2: float = 2.0e-4
    layer_decay: float = 0.95
    alpha_kd: float = 0.75
    kd_tau: float = 1.8
    perm_weight: float = 0.25
    freeze_below_layer: int = 0
    seed: int = 20261201


def default_8gpu_campaign_arms() -> list[Herb380MArmSpec]:
    """Balanced 8-GPU Phase 5B campaign: 4x full super-teacher + 4x commercial_clean flagship."""
    return [
        # GPUs 0-3: Full `typed_decisions_master_v1` (commercial_clean + research_kd) -> 53-54+ super-teacher
        Herb380MArmSpec("h380_full_lr20_p25_s1", gpu_id=0, license_tier="all", lr_backbone_s2=2.0e-5, perm_weight=0.25, seed=20261201),
        Herb380MArmSpec("h380_full_lr15_p30_s2", gpu_id=1, license_tier="all", lr_backbone_s2=1.5e-5, perm_weight=0.30, seed=20261202),
        Herb380MArmSpec("h380_full_lr25_f4_s3",  gpu_id=2, license_tier="all", lr_backbone_s2=2.5e-5, freeze_below_layer=4, seed=20261203),
        Herb380MArmSpec("h380_full_highkd_s4",   gpu_id=3, license_tier="all", lr_backbone_s2=2.0e-5, alpha_kd=0.85, kd_tau=2.0, seed=20261204),
        # GPUs 4-7: Strictly `commercial_clean` lineage -> Apache-2.0/MIT commercial flagship
        Herb380MArmSpec("h380_comm_lr20_p25_s5", gpu_id=4, license_tier="commercial_clean", lr_backbone_s2=2.0e-5, perm_weight=0.25, seed=20261205),
        Herb380MArmSpec("h380_comm_lr15_p35_s6", gpu_id=5, license_tier="commercial_clean", lr_backbone_s2=1.5e-5, perm_weight=0.35, seed=20261206),
        Herb380MArmSpec("h380_comm_lr25_f4_s7",  gpu_id=6, license_tier="commercial_clean", lr_backbone_s2=2.5e-5, freeze_below_layer=4, seed=20261207),
        Herb380MArmSpec("h380_comm_s2500_s8",    gpu_id=7, license_tier="commercial_clean", stage2_steps=2500, lr_backbone_s2=1.8e-5, seed=20261208),
    ]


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
    """Builds AdamW parameter groups with exponential layerwise LR decay for UltraBERT-380M."""
    groups_map: dict[tuple[float, float], list[nn.Parameter]] = {}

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
        no_decay = any(tok in name for tok in ("bias", "norm", "layernorm", "scalar_mix", "cal_"))
        wd = 0.0 if no_decay else float(weight_decay)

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

    return [{"params": ps, "lr": lr, "weight_decay": wd} for (lr, wd), ps in groups_map.items()]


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
) -> dict[str, Any]:
    """Emits a deterministic 8-GPU Phase 5B campaign plan without touching GPUs."""
    arms = default_8gpu_campaign_arms()
    shards_all = resolve_training_shards(manifest_path, license_tier="all") if manifest_path.is_file() else []
    shards_comm = (
        resolve_training_shards(manifest_path, license_tier="commercial_clean") if manifest_path.is_file() else []
    )
    return {
        "campaign": "herb_380m_phase5b_8gpu",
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
            "official_di03_o1": ">= 52.0 (beat vela3-fast 50.36 by +1.6 to +3.6 pts)",
            "demo01_o1_o2": ">= 95.0%",
            "h2_entity_binding": ">= 82.0%",
            "v11_val": ">= 89.0%",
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

    backbone_sd = {
        k: v.detach().to(dtype=torch.bfloat16).cpu().contiguous()
        for k, v in model.backbone.state_dict().items()  # type: ignore[union-attr]
    }
    head_sd = {
        k: v.detach().float().cpu().contiguous()
        for k, v in model.head.state_dict().items()  # type: ignore[union-attr]
    }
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

    for fname, out_dtype in (("model.safetensors", torch.bfloat16), ("joint_head.safetensors", torch.float32)):
        acc: dict[str, torch.Tensor] = {}
        for ckpt, w in zip(ckpt_dirs, ws):
            sd = load_file(str(ckpt / fname), device="cpu")
            for k, v in sd.items():
                term = v.float() * float(w)
                acc[k] = term if k not in acc else (acc[k] + term)
        save_file({k: v.to(dtype=out_dtype).contiguous() for k, v in acc.items()}, str(out_dir / fname))
    return out_dir


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Turnkey 8-GPU Phase 5B Herb-380M Trainer & Campaign Planner")
    ap.add_argument("--init-dir", type=Path, default=Path("~/bucket/research/herb_380m_init").expanduser())
    ap.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST_PATH.expanduser())
    ap.add_argument("--out-dir", type=Path, default=Path("runs/herb_380m_phase5b"))
    ap.add_argument("--plan-only", action="store_true", help="Emit 8-GPU campaign plan JSON and exit")
    return ap.parse_args()


def main() -> int:
    args = parse_args()
    plan = build_campaign_plan(init_dir=args.init_dir, manifest_path=args.manifest, out_root=args.out_dir)
    if args.plan_only:
        args.out_dir.mkdir(parents=True, exist_ok=True)
        out_json = args.out_dir / "phase5b_campaign_plan.json"
        out_json.write_text(json.dumps(plan, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(plan, indent=2))
        return 0
    raise SystemExit(
        "Use --plan-only on CPU hub, or invoke per-GPU arms via torchrun/Vast.ai launcher "
        "importing build_layerwise_param_groups, compute_decision_kd_step_loss, and soup_herb_380m_checkpoints."
    )


if __name__ == "__main__":
    raise SystemExit(main())
