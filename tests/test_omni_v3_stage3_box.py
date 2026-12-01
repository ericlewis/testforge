"""Tests for decoupled Stage-3 `box_lora` (`BoxLoRALinear`) + zero-drift invariants."""

from __future__ import annotations

import torch
import torch.nn as nn

from testforge.modeling.box_lora import (
    BoxLoRALinear,
    attach_box_lora,
    box_lora_context,
    extract_box_lora_state_dict,
)
from testforge.modeling.herb_omni_v3 import (
    ModalityLoRALinear,
    attach_modality_lora,
    modality_lora_context,
)


class _DummyLayer(nn.Module):
    def __init__(self, hidden: int = 32, inter: int = 64) -> None:
        super().__init__()
        self.self_attn = nn.Module()
        self.self_attn.q_proj = nn.Linear(hidden, hidden, bias=False)
        self.self_attn.k_proj = nn.Linear(hidden, hidden, bias=False)
        self.self_attn.v_proj = nn.Linear(hidden, hidden, bias=False)
        self.self_attn.o_proj = nn.Linear(hidden, hidden, bias=False)
        self.mlp = nn.Module()
        self.mlp.gate_proj = nn.Linear(hidden, inter, bias=False)
        self.mlp.up_proj = nn.Linear(hidden, inter, bias=False)
        self.mlp.down_proj = nn.Linear(inter, hidden, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.self_attn.o_proj(self.self_attn.q_proj(x) + self.self_attn.v_proj(x))
        m = self.mlp.down_proj(self.mlp.gate_proj(h) * self.mlp.up_proj(h))
        return x + h + m


class _DummyBackbone(nn.Module):
    def __init__(self, n_layers: int = 2, hidden: int = 32, inter: int = 64) -> None:
        super().__init__()
        self.layers = nn.ModuleList([_DummyLayer(hidden, inter) for _ in range(n_layers)])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for layer in self.layers:
            x = layer(x)
        return x


def test_box_lora_zero_drift_on_text_and_modality_vqa() -> None:
    torch.manual_seed(0)
    backbone = _DummyBackbone(n_layers=2, hidden=32, inter=64)
    mod_loras = attach_modality_lora(backbone, rank=8, alpha=8.0)
    assert len(mod_loras) == 14
    with torch.no_grad():
        for m in mod_loras:
            m.lora_B.normal_(std=0.05)

    x = torch.randn(2, 5, 32)
    with modality_lora_context(False):
        text_ref = backbone(x).detach()
    with modality_lora_context(True):
        vqa_ref = backbone(x).detach()
    assert (vqa_ref - text_ref).abs().max().item() > 1e-3

    box_loras = attach_box_lora(backbone, rank=4, alpha=4.0)
    assert len(box_loras) == 14
    with torch.no_grad():
        for b in box_loras:
            b.box_lora_B.normal_(std=0.05)

    with modality_lora_context(False), box_lora_context(False):
        text_after = backbone(x).detach()
    with modality_lora_context(True), box_lora_context(False):
        vqa_after = backbone(x).detach()
    with modality_lora_context(True), box_lora_context(True):
        box_after = backbone(x).detach()

    assert (text_after - text_ref).abs().max().item() == 0.0
    assert (vqa_after - vqa_ref).abs().max().item() == 0.0
    assert (box_after - vqa_ref).abs().max().item() > 1e-3


def test_extract_box_lora_state_dict_flat_candle_keys() -> None:
    backbone = _DummyBackbone(n_layers=1, hidden=16, inter=32)
    attach_modality_lora(backbone, rank=4, alpha=4.0)
    attach_box_lora(backbone, rank=4, alpha=4.0)
    sd = extract_box_lora_state_dict(backbone, dtype=torch.bfloat16, flat_candle_keys=True)
    assert len(sd) == 14
    assert "layers.0.self_attn.q_proj.lora_A" in sd
    assert "layers.0.self_attn.q_proj.lora_B" in sd
    assert all(v.dtype == torch.bfloat16 for v in sd.values())
    assert all("box_lora" not in k for k in sd)
