"""Unit tests for Conservative Anchored Wave 4.5 Vision LoRA refinement (`train_omni_v3_wave45_refine.py`)."""

from __future__ import annotations

import json
import random
import sys
from pathlib import Path

import torch
import torch.nn as nn

_REPO = Path(__file__).resolve().parent.parent
for _p in (str(_REPO / "src"), str(_REPO / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from testforge.modeling.herb_omni_v3 import attach_modality_lora  # noqa: E402
from testforge.training.losses import audit_zero_wd_names  # noqa: E402
from train_omni_v3_wave45_refine import (  # noqa: E402
    blend_wiseft_state_dict,
    build_wave45_param_groups,
    compute_w35_l2_anchor_loss,
    sample_wave45_vision_row,
    verify_pack_firewall_go,
)


class _TinyLayer(nn.Module):
    def __init__(self, d: int = 16) -> None:
        super().__init__()
        self.self_attn = nn.Module()
        self.self_attn.q_proj = nn.Linear(d, d, bias=False)
        self.self_attn.k_proj = nn.Linear(d, d, bias=False)
        self.self_attn.v_proj = nn.Linear(d, d, bias=False)
        self.self_attn.o_proj = nn.Linear(d, d, bias=False)
        self.mlp = nn.Module()
        self.mlp.gate_proj = nn.Linear(d, d * 2, bias=False)
        self.mlp.up_proj = nn.Linear(d, d * 2, bias=False)
        self.mlp.down_proj = nn.Linear(d * 2, d, bias=False)


class _TinyOmni(nn.Module):
    def __init__(self, d: int = 16) -> None:
        super().__init__()
        self.backbone = nn.Module()
        self.backbone.layers = nn.ModuleList([_TinyLayer(d)])
        self.vision_projector = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d))
        self.audio_projector = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d))
        self.box_head = nn.Linear(d, 4)
        self.img_start_embed = nn.Parameter(torch.zeros(d))
        self.img_end_embed = nn.Parameter(torch.zeros(d))
        self.aud_start_embed = nn.Parameter(torch.zeros(d))
        self.aud_end_embed = nn.Parameter(torch.zeros(d))


def test_wave45_param_isolation_zero_wd_and_l2_anchor() -> None:
    m = _TinyOmni(16)
    attach_modality_lora(m.backbone, rank=4, alpha=4.0)
    ls = nn.Parameter(torch.tensor(2.5))
    pgs, lora_named, proj_named = build_wave45_param_groups(
        m, logit_scale=ls, lr_lora=1.5e-5, lr_proj=2.0e-5, weight_decay=0.01
    )
    assert audit_zero_wd_names(pgs) == []
    assert len(lora_named) == 14
    assert len(proj_named) == 6  # LayerNorm w/b + Linear w/b + img_start + img_end
    for name, p in m.named_parameters():
        if name.startswith("audio_projector.") or name.startswith("box_head.") or name.startswith("aud_"):
            assert not p.requires_grad, f"{name} must stay frozen!"
        if name.endswith(".lora_A") or name.endswith(".lora_B"):
            assert p.requires_grad

    # L2 anchor is 0.0 at init and positive after parameter step
    ref = {n: p.detach().clone() for n, p in (lora_named + proj_named)}
    assert compute_w35_l2_anchor_loss(proj_named, ref).item() == 0.0
    with torch.no_grad():
        proj_named[0][1].add_(0.5)
    loss_l2 = compute_w35_l2_anchor_loss(proj_named, ref)
    assert loss_l2.item() > 0.0


def test_wave45_firewall_gate_and_wiseft_and_sampler(tmp_path: Path) -> None:
    # Missing firewall fails closed
    try:
        verify_pack_firewall_go(tmp_path)
        raise AssertionError("Expected FileNotFoundError")
    except FileNotFoundError:
        pass

    # Non-GO fails closed
    (tmp_path / "eval_firewall_receipt.json").write_text(
        json.dumps({"verdict": "NO-GO", "total_violations": 1}), encoding="utf-8"
    )
    try:
        verify_pack_firewall_go(tmp_path)
        raise AssertionError("Expected ValueError")
    except ValueError:
        pass

    # GO passes
    (tmp_path / "eval_firewall_receipt.json").write_text(
        json.dumps({"verdict": "GO", "total_violations": 0}), encoding="utf-8"
    )
    assert verify_pack_firewall_go(tmp_path)["verdict"] == "GO"

    # WiSE-FT blend math
    b = {"w": torch.zeros(4, dtype=torch.bfloat16)}
    t = {"w": torch.full((4,), 2.0, dtype=torch.bfloat16)}
    blended = blend_wiseft_state_dict(b, t, alpha=0.50)
    assert torch.allclose(blended["w"].float(), torch.ones(4), atol=1e-2)

    # Dual-pack sampler honors real_pack_prob and high_res mix
    real_b = {
        "vqa_mcq": [{"id": "r1", "kind": "choice", "high_res": False}],
        "defect_attribute": [{"id": "r2", "kind": "choice", "high_res": True}],
        "claim_verify": [],
        "binary_noul": [],
    }
    rep_b = {
        "vqa_mcq": [{"id": "w1", "kind": "choice", "high_res": False}],
        "defect_attribute": [],
        "claim_verify": [],
        "binary_noul": [],
    }
    rng = random.Random(42)
    real_cnt = sum(
        1 for _ in range(200) if sample_wave45_vision_row(rng, real_b, rep_b, real_pack_prob=0.60)[1].startswith("real:")
    )
    assert 95 <= real_cnt <= 145
