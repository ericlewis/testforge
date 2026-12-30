"""Unit tests for P3 mid-backbone Euler-damped block recurrence (`HerbFoundationModel`)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest
import torch

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_ROOT / "src"))

from testforge.modeling.herb_foundation import (
    HerbFoundationConfig,
    HerbFoundationModel,
    build_layer_schedule,
    parse_recurrence_blocks,
    parse_recurrence_steps,
)
from testforge.modeling.herb_v2_dual_encoder import HerbV2DualEncoder, build_herb_v2_config


def _tiny_cfg(**overrides) -> HerbFoundationConfig:
    kw = dict(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=6,
        num_attention_heads=2,
        num_key_value_heads=2,
        head_dim=16,
        max_position_embeddings=128,
        attention_windows=[8, 8, None, 8, 8, None],
        rope_theta=[10000.0, 10000.0, 2560000.0, 10000.0, 10000.0, 2560000.0],
    )
    kw.update(overrides)
    return HerbFoundationConfig(**kw)


def test_schedule_parsing_and_validation() -> None:
    blocks = parse_recurrence_blocks("1-3,3-5")
    steps = parse_recurrence_steps("0.5,0.5")
    assert blocks == [[1, 3], [3, 5]]
    assert steps == [0.5, 0.5]
    sched = build_layer_schedule(6, blocks, steps)
    assert sched == [([0], []), ([1, 2], [0.5, 0.5]), ([3, 4], [0.5, 0.5]), ([5], [])]
    with pytest.raises(ValueError, match="Overlapping"):
        build_layer_schedule(6, [[1, 4], [3, 5]], [0.5, 0.5])


def test_zero_diff_when_disabled_and_zero_extra_params() -> None:
    torch.manual_seed(0)
    m_base = HerbFoundationModel(_tiny_cfg())
    m_loop = HerbFoundationModel(_tiny_cfg(recurrence_blocks=[[1, 3], [3, 5]], recurrence_steps=[0.5, 0.5]))
    m_loop.load_state_dict(m_base.state_dict(), strict=True)
    m_base.eval()
    m_loop.eval()

    assert sum(p.numel() for p in m_base.parameters()) == sum(p.numel() for p in m_loop.parameters())

    # Empty schedule must match identically
    m_empty = HerbFoundationModel(_tiny_cfg(recurrence_blocks=[], recurrence_steps=[]))
    m_empty.load_state_dict(m_base.state_dict(), strict=True)
    m_empty.eval()

    ids = torch.randint(0, 64, (2, 16))
    msk = torch.ones_like(ids)
    with torch.no_grad():
        o_base = m_base(ids, attention_mask=msk, selected_layer_indices=[2, 4, 5], output_hidden_states=True)
        o_empty = m_empty(ids, attention_mask=msk, selected_layer_indices=[2, 4, 5], output_hidden_states=True)
        o_loop = m_loop(ids, attention_mask=msk, selected_layer_indices=[2, 4, 5], output_hidden_states=True)

    assert torch.max(torch.abs(o_base["last_hidden_state"] - o_empty["last_hidden_state"])).item() == 0.0
    assert torch.max(torch.abs(o_base["last_hidden_state"] - o_loop["last_hidden_state"])).item() > 1e-4
    assert set(o_loop["layer_taps"].keys()) == {2, 4, 5}
    assert len(o_loop["hidden_states"]) == 7  # embed + 6 layers


def test_forward_packed_and_grad_checkpointing_backward() -> None:
    torch.manual_seed(2)
    m = HerbFoundationModel(_tiny_cfg(recurrence_blocks=[[2, 4]], recurrence_steps=[0.5, 0.5]))
    m.train()
    m.enable_gradient_checkpointing(True)

    ids = torch.randint(0, 64, (2, 12))
    msk = torch.ones_like(ids)
    out = m(ids, attention_mask=msk, selected_layer_indices=[3])
    loss = out["last_hidden_state"].pow(2).mean() + out["layer_taps"][3].pow(2).mean()
    loss.backward()
    assert m.layers[2].mlp.gate_proj.weight.grad is not None
    assert torch.isfinite(m.layers[2].mlp.gate_proj.weight.grad).all()

    # forward_packed parity with unpadded batch
    m.eval()
    packed_ids = ids.reshape(-1)
    cu = torch.tensor([0, 12, 24], dtype=torch.int32)
    with torch.no_grad():
        op = m.forward_packed(packed_ids, cu_seqlens=cu, max_seqlen=12, selected_layer_indices=[3], use_flash_attn=False)
        od = m(ids, attention_mask=msk, selected_layer_indices=[3])
    diff = torch.max(torch.abs(op["last_hidden_state"] - od["last_hidden_state"].reshape(-1, 32))).item()
    assert diff < 1e-5


def test_save_load_config_round_trip(tmp_path: Path) -> None:
    cfg = _tiny_cfg(recurrence_blocks=[[1, 3], [3, 5]], recurrence_steps=[0.5, 0.5])
    model = HerbV2DualEncoder(cfg, proj_dim=16)
    bdir = model.save_bundle(tmp_path / "loop_bundle")
    raw = json.loads((bdir / "config.json").read_text(encoding="utf-8"))
    assert raw["recurrence_blocks"] == [[1, 3], [3, 5]]
    assert raw["recurrence_steps"] == [0.5, 0.5]
    cfg2 = build_herb_v2_config(raw, vocab_size=raw["vocab_size"])
    assert cfg2.recurrence_blocks == [[1, 3], [3, 5]]
    assert cfg2.recurrence_steps == [0.5, 0.5]
