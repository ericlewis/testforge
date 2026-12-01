"""Unit tests for Backbone-Through Symmetric InfoNCE helper (`omniv3_infonce.py`)."""

from __future__ import annotations

import types

import torch
import torch.nn as nn

from testforge.modeling.herb_omni_v3 import HerbOmniV3, HerbOmniV3Config, ModalityLoRAConfig
from testforge.modeling.omniv3_infonce import (
    compute_symmetric_infonce_loss,
    extract_positive_infonce_caption,
    forward_backbone_visual_embeddings,
    init_infonce_logit_scale,
)


class _DummyBackbone(nn.Module):
    def __init__(self, hidden: int = 32, vocab: int = 64) -> None:
        super().__init__()
        self.embed = nn.Embedding(vocab, hidden)
        self.layers = nn.ModuleList([nn.Linear(hidden, hidden)])
        self.config = types.SimpleNamespace(hidden_size=hidden, num_hidden_layers=1)

    def get_input_embeddings(self) -> nn.Module:
        return self.embed

    def forward(
        self,
        input_ids: torch.Tensor | None = None,
        inputs_embeds: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
        output_hidden_states: bool = True,
    ):
        x = self.embed(input_ids) if inputs_embeds is None else inputs_embeds
        h = self.layers[0](x)
        return types.SimpleNamespace(last_hidden_state=h, hidden_states=(x, h))


def test_extract_positive_infonce_caption_filters_negative_noul() -> None:
    assert (
        extract_positive_infonce_caption(
            kind="noul",
            question='Look closely: is "The screen is cracked" accurate?',
            options={"false": "No", "true": "Yes"},
            gold_key="false",
        )
        is None
    )
    assert (
        extract_positive_infonce_caption(
            kind="noul",
            question='Look closely: is "The screen is visibly cracked" accurate?',
            options={"false": "No", "true": "Yes"},
            gold_key="true",
        )
        == "The screen is visibly cracked"
    )
    assert (
        extract_positive_infonce_caption(
            kind="choice",
            question="What color is the hydrant?",
            options={"opt_0": "red", "opt_1": "blue"},
            gold_key="opt_0",
        )
        == "What color is the hydrant? red"
    )


def test_symmetric_infonce_loss_and_gradient_flow() -> None:
    torch.manual_seed(0)
    backbone = _DummyBackbone(hidden=32)
    cfg = HerbOmniV3Config(
        hidden_size=32,
        num_hidden_layers=1,
        vision_hidden_size=16,
        vision_projector_hidden_size=32,
        default_image_tokens=4,
        has_audio=False,
        has_box_head=False,
        modality_lora=ModalityLoRAConfig(rank=4, alpha=4.0, targets=("layers",)),
    )
    model = HerbOmniV3(cfg, backbone=backbone, attach_lora=False)
    logit_scale = init_infonce_logit_scale("cpu")

    # Two distinct grids with different spatial sizes
    grids = [
        (torch.randn(16, 16), 4, 4),
        (torch.randn(12, 16), 3, 4),
        (torch.randn(16, 16), 4, 4),
        (torch.randn(16, 16), 4, 4),
    ]
    v_emb = forward_backbone_visual_embeddings(model, grids, use_modality_lora=True)
    assert v_emb.shape == (4, 32)
    assert torch.allclose(v_emb.norm(dim=-1), torch.ones(4), atol=1e-4)

    # Identical targets -> R@1 == 1.0 and loss strictly below chance ln(4)
    loss_perfect, metrics_perfect = compute_symmetric_infonce_loss(v_emb, v_emb.detach(), logit_scale)
    assert metrics_perfect["i2t_r1"] == 1.0
    assert metrics_perfect["t2i_r1"] == 1.0
    assert loss_perfect.item() < 1.386

    # Orthogonal identical vectors -> near-zero InfoNCE loss
    eye4 = torch.eye(4, 32)
    loss_orth, metrics_orth = compute_symmetric_infonce_loss(eye4, eye4, logit_scale)
    assert metrics_orth["i2t_r1"] == 1.0
    assert loss_orth.item() < 0.01

    # Gradient flows cleanly back into vision_projector & logit_scale
    txt_target = torch.randn(4, 32)
    loss, _ = compute_symmetric_infonce_loss(v_emb, txt_target, logit_scale)
    loss.backward()
    assert model.vision_projector.fc1.weight.grad is not None
    assert model.vision_projector.fc1.weight.grad.abs().sum().item() > 0.0
    assert logit_scale.grad is not None
