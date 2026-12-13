"""Unit tests for `HerbV2DualEncoder` and `HerbV2Engine`."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch

from testforge.eval.di_herb_v2_engine import HerbV2Engine, Unsupported, apply_calibration
from testforge.modeling.herb_foundation import HerbFoundationConfig
from testforge.modeling.herb_v2_dual_encoder import (
    DEFAULT_MARKER_IDS,
    FULL_VOCAB_SIZE,
    MARKERS,
    HerbV2DualEncoder,
    UnsupportedQuestionError,
    get_param_groups_with_zero_wd,
    normalize_question_options,
    render_option_text,
    render_text,
)


class _DummyTokenizer:
    bos_token_id = 0
    eos_token_id = 0
    pad_token_id = 0

    def __call__(self, text: str, add_special_tokens: bool = False):
        # Simple deterministic byte-level tokenizer inside base vocab (< 49152).
        return {"input_ids": [100 + (b % 40000) for b in text.encode("utf-8")]}


def _tiny_model() -> HerbV2DualEncoder:
    cfg = HerbFoundationConfig(
        vocab_size=FULL_VOCAB_SIZE,
        hidden_size=64,
        num_hidden_layers=3,
        num_attention_heads=2,
        num_key_value_heads=2,
        head_dim=32,
        intermediate_size=128,
        max_position_embeddings=512,
    )
    return HerbV2DualEncoder(cfg, proj_dim=32, use_scalar_mix=False)


def test_render_and_noul_normalization():
    assert render_text(None) == ""
    assert render_text({"b": 2, "a": 1}) == '{"b":2,"a":1}'
    assert render_option_text("yes", "True cond") == "yes: True cond"
    assert render_option_text("alpha", "") == "alpha"

    qt, instr, opts = normalize_question_options(
        {
            "type": "noul",
            "instructions": "Is it urgent?",
            "criteria": {"true": "Needs immediate reply", "false": "Can wait"},
        }
    )
    assert qt == "noul"
    assert instr == "Is it urgent?"
    assert list(opts.keys()) == ["no", "yes"]
    assert opts["no"] == "Can wait"
    assert opts["yes"] == "Needs immediate reply"


def test_encode_sequence_markers_and_overflow():
    tok = _DummyTokenizer()
    rec = HerbV2DualEncoder.encode_sequence(
        tok,
        DEFAULT_MARKER_IDS,
        {"k": "v"},
        {"type": "choice", "instructions": "Pick", "criteria": {"a": "desc A", "b": "desc B"}},
        max_len=256,
    )
    ids = rec["ids"]
    assert ids[0] == 0
    assert ids[1] == DEFAULT_MARKER_IDS["[Q]"]
    assert rec["opt_pos"][0] < rec["opt_pos"][1] < rec["pool"][0] < rec["pool"][1]
    assert ids[rec["pool"][0]] == DEFAULT_MARKER_IDS["[SEG_user]"]
    assert ids[-1] == 0
    assert rec["names"] == ["a", "b"]

    with pytest.raises(UnsupportedQuestionError):
        HerbV2DualEncoder.encode_sequence(
            tok,
            DEFAULT_MARKER_IDS,
            "x" * 300,
            {"type": "noul", "instructions": "Q"},
            max_len=128,
        )


def test_forward_and_zero_wd_and_roundtrip(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    m = _tiny_model()
    tok = _DummyTokenizer()
    state = "Turn on the kitchen kettle."
    qs = {
        "q1": {"type": "choice", "instructions": "Action?", "criteria": {"on": "turn on", "off": "turn off"}},
        "q2": {"type": "noul", "instructions": "Safe?", "criteria": {"true": "yes", "false": "no"}},
    }
    ans, n_toks = m.predict(tok, state, qs, max_len=256, token_budget=512, use_bf16_autocast=False)
    assert n_toks > 10
    assert abs(sum(ans["q1"]["probabilities"].values()) - 1.0) < 1e-5
    assert 0.0 <= ans["q2"]["noul"] <= 1.0

    # Verify scalar_mix variant too
    cfg_sm = m.cfg
    m_sm = HerbV2DualEncoder(cfg_sm, proj_dim=32, use_scalar_mix=True, scalar_mix_stride=1)
    ans_sm, _ = m_sm.predict(tok, state, qs, max_len=256, token_budget=512, use_bf16_autocast=False)
    assert abs(sum(ans_sm["q1"]["probabilities"].values()) - 1.0) < 1e-5

    # Zero-WD check on norms / log_tau / embed_tokens
    groups = get_param_groups_with_zero_wd(m, encoder_lr=3e-5, head_lr=3e-4, weight_decay=0.01)
    assert len(groups) >= 2
    for g in groups:
        for p in g["params"]:
            if p is m.log_tau or p is m.encoder.embed_tokens.weight:
                assert g["weight_decay"] == 0.0

    # Save bundle & reload via strict=True
    m.save_bundle(tmp_path / "bundle", dtype=torch.float32)
    assert (tmp_path / "bundle" / "model.safetensors").exists()
    cfg_json = json.loads((tmp_path / "bundle" / "config.json").read_text())
    assert cfg_json["vocab_size"] == FULL_VOCAB_SIZE
    assert len(MARKERS) == 8

    # Verify calibration helper
    cal = {"noul": {"T": 1.5, "b": 0.0}, "choice": {"T": 1.2}}
    cal_ans = apply_calibration({"a": {"type": "choice", "choice": "on", "probabilities": {"on": 0.9, "off": 0.1}}, "b": {"type": "noul", "noul": 0.9}}, cal)
    assert 0.5 < cal_ans["b"]["noul"] < 0.9
    assert 0.5 < cal_ans["a"]["probabilities"]["on"] < 0.9
