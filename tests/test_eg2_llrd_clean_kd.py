"""Tests for EmbeddingGemma2 LLRD parameter grouping and pure-KD corpus filtering."""

from __future__ import annotations

import json
import random
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import torch
import torch.nn as nn

from scripts.train_eg2_text_kd import compute_lr_multiplier, load_english_text_kd_corpus
from testforge.modeling.herb_embeddinggemma2 import (
    HerbEmbeddingGemma2Config,
    build_eg2_param_groups,
)
from testforge.training.losses import audit_zero_wd_names


class _TinyLM(nn.Module):
    def __init__(self, num_layers: int = 4) -> None:
        super().__init__()
        self.embed_tokens = nn.Embedding(16, 8)
        self.layers = nn.ModuleList([nn.Linear(8, 8) for _ in range(num_layers)])
        self.norm = nn.LayerNorm(8)


class _TinyBackbone(nn.Module):
    def __init__(self, num_layers: int = 4) -> None:
        super().__init__()
        self.language_model = _TinyLM(num_layers=num_layers)


class _DummyEG2(nn.Module):
    def __init__(self, num_layers: int = 4) -> None:
        super().__init__()
        self.config = HerbEmbeddingGemma2Config(
            text_hidden_size=8,
            embedding_dim=8,
            num_hidden_layers=num_layers,
            vision_hidden_size=8,
            head_width=8,
            sab_heads=2,
            sab_ffn=8,
            box_head_dim=4,
            has_box_head=False,
        )
        self.backbone = _TinyBackbone(num_layers=num_layers)
        self.head = nn.Linear(8, 4)
        self.logit_scale = nn.Parameter(torch.tensor(1.0))


def test_build_eg2_param_groups_llrd_and_zero_wd() -> None:
    model = _DummyEG2(num_layers=4)
    groups = build_eg2_param_groups(model, lr_trunk=1e-4, lr_head=5e-4, llrd=0.95)
    assert audit_zero_wd_names(groups) == []
    by_name = {g["name"]: g["lr"] for g in groups}
    assert abs(by_name["head_decay"] - 5e-4) < 1e-12
    assert abs(by_name["trunk_embed_nodecay"] - 3e-5) < 1e-12
    assert abs(by_name["trunk_l03_decay"] - 1e-4) < 1e-12
    assert abs(by_name["trunk_l00_decay"] - (1e-4 * (0.95**3))) < 1e-12


def _write_min_parquet(path: Path, *, with_teacher: bool) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    questions = json.dumps(
        {
            "q": {
                "type": "choice",
                "instructions": "Pick best option.",
                "criteria": {"a": "alpha", "b": "beta"},
            }
        }
    )
    gold = json.dumps({"q": {"type": "choice", "probabilities": {"a": 1.0, "b": 0.0}}})
    cols: dict[str, list[str]] = {
        "state": [json.dumps({"ctx": "unit test context"})],
        "questions": [questions],
        "gold": [gold],
    }
    if with_teacher:
        cols["teacher_probs"] = [json.dumps({"q": {"a": 0.85, "b": 0.15}})]
    pq.write_table(pa.table(cols), path)


def test_load_english_text_kd_corpus_skips_h380v2_and_non_kd_by_default(tmp_path: Path) -> None:
    _write_min_parquet(tmp_path / "stage1/v19_stage1_820k_karpo_kd.parquet", with_teacher=True)
    _write_min_parquet(tmp_path / "herb_380m_v2_pack/herb_380m_v2_commercial_clean.parquet", with_teacher=False)
    _write_min_parquet(tmp_path / "stage2_ready/v20_stage2_260k_karpo_kd.parquet", with_teacher=False)

    items, counts = load_english_text_kd_corpus(
        tmp_path,
        rng=random.Random(1),
        rank=0,
        world_size=1,
        max_per_source=100,
    )
    assert len(items) == 1
    assert counts == {"stage1_v19": 1}
    assert items[0]["teacher_map"] is not None


def test_compute_lr_multiplier_cosine_and_wsd() -> None:
    # Linear warmup ends at warmup_steps with 1.0, then cosine decays smoothly to min_lr_ratio.
    w_start = compute_lr_multiplier(0, total_steps=100, warmup_steps=10, lr_schedule="cosine", min_lr_ratio=0.1)
    w_peak = compute_lr_multiplier(9, total_steps=100, warmup_steps=10, lr_schedule="cosine", min_lr_ratio=0.1)
    w_mid = compute_lr_multiplier(55, total_steps=100, warmup_steps=10, lr_schedule="cosine", min_lr_ratio=0.1)
    w_end = compute_lr_multiplier(100, total_steps=100, warmup_steps=10, lr_schedule="cosine", min_lr_ratio=0.1)
    assert abs(w_start - 0.1) < 1e-9
    assert abs(w_peak - 1.0) < 1e-9
    assert 0.1 < w_mid < 1.0
    assert abs(w_end - 0.1) < 1e-9
    # WSD retains plateau at 1.0 during stable phase.
    assert compute_lr_multiplier(55, total_steps=100, warmup_steps=10, lr_schedule="wsd", min_lr_ratio=0.1) == 1.0
