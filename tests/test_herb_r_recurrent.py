"""Unit tests for `HerbRRecurrentEncoder` (`Herb-R`) architecture & engine integration."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch

from testforge.modeling.herb_foundation import HerbFoundationConfig
from testforge.modeling.herb_r_recurrent import (
    HerbRRecurrentEncoder,
    load_herb_bundle_auto,
)
from testforge.modeling.herb_v2_dual_encoder import (
    DEFAULT_MARKER_IDS,
    FULL_VOCAB_SIZE,
    HerbV2DualEncoder,
    get_param_groups_with_zero_wd,
)


class _DummyTokenizer:
    bos_token_id = 0
    eos_token_id = 0
    pad_token_id = 0

    def __call__(self, text: str, add_special_tokens: bool = False):
        return {"input_ids": [100 + (b % 40000) for b in text.encode("utf-8")]}


def _tiny_cfg() -> HerbFoundationConfig:
    return HerbFoundationConfig(
        vocab_size=FULL_VOCAB_SIZE,
        hidden_size=64,
        num_hidden_layers=3,
        num_attention_heads=2,
        num_key_value_heads=2,
        head_dim=32,
        intermediate_size=128,
        max_position_embeddings=512,
    )


def test_production_150m_param_budget():
    m = HerbRRecurrentEncoder(d_r=512, n_heads=8, ffn_dim=1024, recurrence_steps=4, use_scalar_mix=False)
    total = sum(p.numel() for p in m.parameters())
    assert 150_000_000 <= total <= 160_000_000, f"Unexpected param count: {total}"


def test_warmstart_identity_from_h0(tmp_path: Path):
    cfg = _tiny_cfg()
    h0 = HerbV2DualEncoder(cfg, proj_dim=32, use_scalar_mix=False)
    h0.eval()
    h0.save_bundle(tmp_path / "h0", dtype=torch.float32)

    hr = HerbRRecurrentEncoder(cfg, proj_dim=32, d_r=32, n_heads=4, ffn_dim=64, recurrence_steps=4, use_scalar_mix=True)
    stats = hr.initialize_from_backbone(tmp_path / "h0")
    assert stats["mode"] == "full_v2"
    hr.eval()

    tok = _DummyTokenizer()
    r1 = HerbV2DualEncoder.encode_sequence(
        tok,
        DEFAULT_MARKER_IDS,
        "Room A light is off; master switch locked.",
        {"type": "choice", "instructions": "Action?", "criteria": {"allow": "turn on", "deny": "reject", "ask": "ask"}},
        max_len=256,
    )
    r2 = HerbV2DualEncoder.encode_sequence(
        tok,
        DEFAULT_MARKER_IDS,
        "Short",
        {"type": "noul", "instructions": "Ok?"},
        max_len=256,
    )
    recs = [r1, r2]
    max_w = max(len(r["ids"]) for r in recs)
    x = torch.zeros((2, max_w), dtype=torch.long)
    msk = torch.zeros((2, max_w), dtype=torch.long)
    for i, r in enumerate(recs):
        l = len(r["ids"])
        x[i, :l] = torch.tensor(r["ids"], dtype=torch.long)
        msk[i, :l] = 1

    with torch.no_grad():
        l_h0 = h0(x, msk, [r["q_pos"] for r in recs], [r["opt_pos"] for r in recs], [r["pool"] for r in recs])
        l_hr = hr(x, msk, [r["q_pos"] for r in recs], [r["opt_pos"] for r in recs], [r["pool"] for r in recs])
        for a, b in zip(l_h0, l_hr):
            assert torch.max(torch.abs(a - b)).item() < 1e-5


def test_recurrent_steps_grad_flow_freeze_and_roundtrip(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    cfg = _tiny_cfg()
    for unshared in (False, True):
        m = HerbRRecurrentEncoder(
            cfg,
            proj_dim=32,
            d_r=32,
            n_heads=4,
            ffn_dim=64,
            recurrence_steps=4,
            unshared_recurrence=unshared,
            use_scalar_mix=True,
            scalar_mix_stride=1,
        )
        m.freeze_backbone(True)
        for p in m.encoder.parameters():
            assert not p.requires_grad
        for p in m.recurrent_head.parameters():
            assert p.requires_grad

        tok = _DummyTokenizer()
        r1 = HerbV2DualEncoder.encode_sequence(
            tok,
            DEFAULT_MARKER_IDS,
            "Clause 1 overrides Clause 2 on weekends.",
            {"type": "choice", "instructions": "Valid?", "criteria": {"a": "yes", "b": "no", "c": "partial", "d": "n/a"}},
            max_len=256,
        )
        x = torch.tensor([r1["ids"]], dtype=torch.long)
        msk = torch.ones_like(x)

        # Two steps so delta_head becomes non-zero on step 1 and gradients propagate cleanly into step blocks on step 2.
        opt = torch.optim.AdamW(get_param_groups_with_zero_wd(m, encoder_lr=1e-4, head_lr=1e-2), lr=1e-2)
        for _ in range(2):
            opt.zero_grad()
            steps = m(x, msk, [r1["q_pos"]], [r1["opt_pos"]], [r1["pool"]], return_all_steps=True)
            assert len(steps) == 4
            loss = sum(torch.nn.functional.cross_entropy(s[0].unsqueeze(0), torch.tensor([1])) for s in steps) / 4.0
            loss.backward()
            opt.step()

        assert m.recurrent_head.ev_kv.weight.grad is not None
        assert float(m.recurrent_head.ev_kv.weight.grad.abs().sum().item()) > 0.0
        assert m.recurrent_head.blocks[-1].qkv_sab.weight.grad is not None
        assert float(m.recurrent_head.blocks[-1].qkv_sab.weight.grad.abs().sum().item()) > 0.0

    # Save & auto-load roundtrip without hitting HF Hub
    m_save = HerbRRecurrentEncoder(cfg, proj_dim=32, d_r=32, n_heads=4, ffn_dim=64, recurrence_steps=2)
    bdir = tmp_path / "herb_r_bundle"
    m_save.save_bundle(bdir, dtype=torch.float32)
    cfg_json = json.loads((bdir / "config.json").read_text())
    assert cfg_json["herb_r_recurrent"]["format"] == "herb-r-recurrent/1"
    assert cfg_json["herb_r_recurrent"]["recurrence_steps"] == 2

    import transformers

    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", lambda *a, **k: _DummyTokenizer())
    loaded, _, _ = load_herb_bundle_auto(bdir)
    assert isinstance(loaded, HerbRRecurrentEncoder)
    assert loaded.recurrence_steps == 2
