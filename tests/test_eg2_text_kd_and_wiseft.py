"""Unit tests for Stage 2.2 text-KD, English breakout, and WiSE-FT EG2 soup helpers."""

from __future__ import annotations

import json
import random
from pathlib import Path

import pytest
import torch

from scripts.summarize_di03_english_split import classify_row_language
from scripts.train_eg2_text_kd import (
    compute_text_kd_step_loss,
    configure_eg2_text_only_trainable,
    is_english_text_row,
)
from scripts.wise_ft_eg2 import soup_eg2_checkpoints
from tests.test_di_herb_eg2_engine import _DummyOffsetTokenizer
from testforge.modeling.herb_embeddinggemma2 import (
    HerbEmbeddingGemma2,
    HerbEmbeddingGemma2Config,
    save_eg2_checkpoint,
)


def _make_tiny_eg2() -> HerbEmbeddingGemma2:
    from scripts.train_embeddinggemma2_omni import _build_tiny_eg2_config
    from transformers.models.embedding_gemma2.modeling_embedding_gemma2 import EmbeddingGemma2Model

    hf_cfg = _build_tiny_eg2_config()
    backbone = EmbeddingGemma2Model(hf_cfg)
    cfg = HerbEmbeddingGemma2Config.from_backbone_config(
        hf_cfg,
        head_width=32,
        sab_heads=2,
        sab_ffn=64,
        box_head_dim=32,
        scalar_mix_stride=2,
    )
    return HerbEmbeddingGemma2(backbone, cfg)


def test_is_english_text_row_and_di03_language_classifier() -> None:
    assert is_english_text_row({"metadata": {"lang": "En"}}, "Check status", "Account state") is True
    assert is_english_text_row({"metadata": {"lang": "Ar"}}, "Check status", "Account state") is False
    assert is_english_text_row({"metadata": {"locale": "jp"}}, "Pick item", "Item info") is False
    assert is_english_text_row({}, "Select option", "مرحبا بالعالم هذا نص عربي طويل جدا للاختبار " * 3) is False

    assert classify_row_language({"metadata": {"lang": "En"}}) == "english"
    assert classify_row_language({"metadata": {"lang": "Ar"}}) == "non_english"
    assert classify_row_language({"metadata": {"locale": "es"}}) == "non_english"
    assert classify_row_language({}) == "english"


def test_wise_ft_eg2_soup_interpolates_and_resets_calibration(tmp_path: Path) -> None:
    m1 = _make_tiny_eg2()
    m2 = _make_tiny_eg2()
    with torch.no_grad():
        for p in m1.parameters():
            p.fill_(1.0)
        for p in m2.parameters():
            p.fill_(3.0)
    m1.config.cal_a = [0.5, 0.2, 0.1]
    d1 = save_eg2_checkpoint(m1, tmp_path / "c1")
    d2 = save_eg2_checkpoint(m2, tmp_path / "c2")

    out = soup_eg2_checkpoints([d1, d2], [0.25, 0.75], tmp_path / "soup")
    cfg = json.loads((out / "herb_eg2_config.json").read_text(encoding="utf-8"))
    assert cfg["cal_a"] == [0.0, 0.0, 0.0]

    from safetensors.torch import load_file

    heads = load_file(str(out / "herb_eg2_heads.safetensors"))
    bb = load_file(str(out / "backbone/model.safetensors"))
    assert torch.allclose(heads["logit_scale"], torch.tensor(2.5))
    emb_key = next(k for k in bb.keys() if "embed_tokens.weight" in k)
    assert torch.allclose(bb[emb_key], torch.full_like(bb[emb_key], 2.5))


def test_configure_text_only_and_text_kd_step_loss_backward() -> None:
    model = _make_tiny_eg2()
    counts = configure_eg2_text_only_trainable(model)
    assert counts["trainable_text_backbone"] > 0
    assert counts["trainable_head"] > 0
    assert counts["frozen_total"] > 0
    assert all(not p.requires_grad for p in model.box_head.parameters())

    proc = _DummyOffsetTokenizer()
    chunk = [
        {
            "state": "Refund status: paid",
            "question": "Approve refund?",
            "kind": "choice",
            "options": {"a": "Approve", "b": "Reject", "c": "Hold"},
            "gold_map": {"a": 1.0, "b": 0.0, "c": 0.0},
            "teacher_map": {"a": 0.85, "b": 0.10, "c": 0.05},
        },
        {
            "state": "Verified receipt",
            "question": "Is valid?",
            "kind": "noul",
            "options": {"false": "No", "true": "Yes"},
            "gold_map": {"true": 1.0, "false": 0.0},
            "teacher_map": None,
        },
    ]
    loss, stats = compute_text_kd_step_loss(
        model,
        proc,
        chunk,
        device=torch.device("cpu"),
        rng=random.Random(7),
        max_seq_len=512,
        js_pairs=1,
    )
    assert torch.isfinite(loss)
    assert 0.0 <= stats["kd_frac"] <= 1.0
    loss.backward()
    assert any(p.grad is not None for p in model.head.parameters())
