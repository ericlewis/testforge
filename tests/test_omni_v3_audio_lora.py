"""Tests for `audio_decision_lora` (`AudioLoRALinear`) + zero-drift invariants."""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

try:
    import torch
    import torch.nn as nn

    _HAS_TORCH = True
except ImportError:  # pragma: no cover - CPU hub without torch
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]
    _HAS_TORCH = False

if _HAS_TORCH:
    from testforge.modeling.audio_lora import (
        AudioLoRALinear,
        attach_audio_lora,
        audio_lora_context,
        extract_audio_lora_state_dict,
        load_audio_lora_state_dict,
    )
    from testforge.modeling.herb_omni_v3 import (
        attach_modality_lora,
        modality_lora_context,
    )


def test_audio_lora_public_api_ast_contract() -> None:
    """Pure-Python contract check so CPU CI verifies exports without requiring torch."""
    repo_root = Path(__file__).resolve().parent.parent
    mod_ast = ast.parse((repo_root / "src/testforge/modeling/audio_lora.py").read_text(encoding="utf-8"))
    defs = {
        node.name
        for node in mod_ast.body
        if isinstance(node, (ast.FunctionDef, ast.ClassDef))
    }
    for required in (
        "AudioLoRALinear",
        "audio_lora_context",
        "is_audio_lora_active",
        "attach_audio_lora",
        "extract_audio_lora_state_dict",
        "load_audio_lora_state_dict",
    ):
        assert required in defs, f"Missing required symbol {required} in audio_lora.py"

    tr_ast = ast.parse((repo_root / "scripts/train_omni_v3_audio_lora.py").read_text(encoding="utf-8"))
    tr_defs = {
        node.name
        for node in tr_ast.body
        if isinstance(node, (ast.FunctionDef, ast.ClassDef))
    }
    for required in (
        "load_audio_decision_rows",
        "normalize_audio_row",
        "precompute_frozen_media_cache",
        "evaluate_audio_sealed_suite",
        "build_audio_lora_arg_parser",
    ):
        assert required in tr_defs, f"Missing required symbol {required} in train_omni_v3_audio_lora.py"


if _HAS_TORCH:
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


@pytest.mark.skipif(not _HAS_TORCH, reason="requires torch")
def test_audio_lora_zero_drift_on_text_and_vision() -> None:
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
        vis_ref = backbone(x).detach()
    assert (vis_ref - text_ref).abs().max().item() > 1e-3

    aud_loras = attach_audio_lora(backbone, rank=4, alpha=4.0)
    assert len(aud_loras) == 14
    with torch.no_grad():
        for a in aud_loras:
            a.audio_lora_B.normal_(std=0.05)

    with modality_lora_context(False), audio_lora_context(False):
        text_after = backbone(x).detach()
    with modality_lora_context(True), audio_lora_context(False):
        vis_after = backbone(x).detach()
    with modality_lora_context(True), audio_lora_context(True):
        aud_after = backbone(x).detach()

    assert (text_after - text_ref).abs().max().item() == 0.0
    assert (vis_after - vis_ref).abs().max().item() == 0.0
    assert (aud_after - vis_ref).abs().max().item() > 1e-3


@pytest.mark.skipif(not _HAS_TORCH, reason="requires torch")
def test_extract_audio_lora_state_dict_flat_candle_keys() -> None:
    backbone = _DummyBackbone(n_layers=1, hidden=16, inter=32)
    attach_modality_lora(backbone, rank=4, alpha=4.0)
    attach_audio_lora(backbone, rank=4, alpha=4.0)
    sd = extract_audio_lora_state_dict(backbone, dtype=torch.bfloat16, flat_candle_keys=True)
    assert len(sd) == 14
    assert "layers.0.self_attn.q_proj.lora_A" in sd
    assert "layers.0.self_attn.q_proj.lora_B" in sd
    assert all(v.dtype == torch.bfloat16 for v in sd.values())
    assert all("audio_lora" not in k for k in sd)


@pytest.mark.skipif(not _HAS_TORCH, reason="requires torch")
def test_normalize_audio_row_936_schema(tmp_path) -> None:
    import json
    import sys
    from pathlib import Path

    scripts_dir = str(Path(__file__).resolve().parent.parent / "scripts")
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    from train_omni_v3_audio_lora import load_audio_decision_rows, normalize_audio_row

    rows = [
        {
            "id": "a1",
            "split": "train",
            "category": "siren",
            "modality": "audio",
            "task_type": "choice",
            "audio_path": "wav/a1.wav",
            "image_path": None,
            "caption": "An urgent siren",
            "state": {"audio": "audio"},
            "question": "What sound is heard?",
            "options": ["dog", "siren"],
            "label": 1,
            "license": "synthetic_cc0",
            "source": "synth",
        },
        {
            "id": "av1",
            "split": "train",
            "category": "av_count",
            "modality": "av",
            "task_type": "noul",
            "audio_path": "wav/av1.wav",
            "image_path": "img/av1.png",
            "caption": "Two beeps and two circles",
            "state": {"audio": "audio", "image": "image"},
            "question": "Do beeps match circles?",
            "options": None,
            "label": 1,
            "license": "synthetic_cc0",
            "source": "synth",
        },
    ]
    (tmp_path / "train.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    loaded = load_audio_decision_rows(tmp_path)
    assert len(loaded) == 2
    n0 = normalize_audio_row(loaded[0], tmp_path)
    assert n0["task_type"] == "choice" and n0["gold_idx"] == 1 and n0["image_path"] is None
    n1 = normalize_audio_row(loaded[1], tmp_path)
    assert n1["task_type"] == "noul" and n1["gold_idx"] == 1 and n1["image_path"] == tmp_path / "img/av1.png"

    # Also verify audio_decision_pack_v1 parquet-style row with options_json, gold_key, infonce_caption
    pq_row = {
        "id": "sealed_eval_av_00001",
        "split": "sealed_eval",
        "source": "audio_av_congruence",
        "family": "av_congruence",
        "task_type": "noul",
        "question": "Does the number of audio tone bursts match the visual markers?",
        "options_json": json.dumps({"false": "No / False", "true": "Yes / True"}),
        "gold_key": "true",
        "gold_idx": 1,
        "audio_path": "wavs/sealed_eval_av_00001.wav",
        "image_path": "images/sealed_eval_av_00001.png",
        "infonce_caption": "Image with 3 visual markers paired with 3 audio tone bursts.",
    }
    npq = normalize_audio_row(pq_row, tmp_path)
    assert npq["family"] == "av_congruence"
    assert npq["gold_idx"] == 1 and npq["gold_key"] == "true"
    assert "<audio>" in npq["state_str"] and "<image>" in npq["state_str"]
    assert npq["caption"].startswith("Image with 3 visual markers")


@pytest.mark.skipif(not _HAS_TORCH, reason="requires torch")
def test_load_audio_lora_state_dict_roundtrip() -> None:
    torch.manual_seed(42)
    b1 = _DummyBackbone(n_layers=1, hidden=16, inter=32)
    attach_modality_lora(b1, rank=4, alpha=4.0)
    aud1 = attach_audio_lora(b1, rank=4, alpha=4.0)
    with torch.no_grad():
        for a in aud1:
            a.audio_lora_B.normal_(std=0.05)

    sd = extract_audio_lora_state_dict(b1, dtype=torch.float32, flat_candle_keys=True)

    b2 = _DummyBackbone(n_layers=1, hidden=16, inter=32)
    attach_modality_lora(b2, rank=4, alpha=4.0)
    attach_audio_lora(b2, rank=4, alpha=4.0)
    # Copy base + modality weights so only audio_lora comes from load_audio_lora_state_dict
    base_only = {k: v for k, v in b1.state_dict().items() if ".audio_lora_" not in k}
    b2.load_state_dict(base_only, strict=False)
    n_loaded = load_audio_lora_state_dict(b2, sd)
    assert n_loaded == 14

    x = torch.randn(2, 4, 16)
    with modality_lora_context(True), audio_lora_context(True):
        y1 = b1(x)
        y2 = b2(x)
    assert (y1 - y2).abs().max().item() == 0.0
