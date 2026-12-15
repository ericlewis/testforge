"""Unit tests for `StateCosineResidualHead` (`~295k` params, zero-init identity, gradients)."""

from __future__ import annotations

import torch

from testforge.modeling.state_cosine_residual import StateCosineResidualHead


def test_param_budget_and_zero_init_identity() -> None:
    head = StateCosineResidualHead(hidden_size=768, proj_dim=128, num_question_types=3)
    n_params = sum(p.numel() for p in head.parameters())
    assert n_params == 295_299  # ~0.19% of 150M

    herb_logits = torch.tensor([[1.2, -0.4, 0.3], [0.1, 2.5, -1.0]], dtype=torch.float32)
    q_vec = torch.randn(2, 768)
    o_vecs = torch.randn(2, 3, 768)
    pooled_state = torch.randn(2, 768)
    q_type = torch.tensor([0, 2], dtype=torch.long)

    out = head(herb_logits, q_vec, o_vecs, pooled_state, q_type)
    assert out.shape == herb_logits.shape
    assert torch.allclose(out, herb_logits, atol=0.0)


def test_single_case_and_gradient_flow() -> None:
    head = StateCosineResidualHead(hidden_size=64, proj_dim=16, num_question_types=3)
    herb_logits = torch.tensor([0.5, -0.2, 0.9, -0.1], requires_grad=True)
    q_vec = torch.randn(64)
    o_vecs = torch.randn(4, 64)
    pooled_state = torch.randn(64)

    # Step 1: at gate == 0, gate receives gradient directly
    out0 = head(herb_logits, q_vec, o_vecs, pooled_state, q_type=1)
    loss0 = (out0 * torch.tensor([1.0, -1.0, 0.5, -0.5])).sum()
    loss0.backward()
    assert head.gate.grad is not None
    assert abs(float(head.gate.grad[1].item())) > 1e-6
    assert abs(float(head.gate.grad[0].item())) == 0.0

    # Step 2: once gate is non-zero, all projections receive gradients
    head.zero_grad()
    with torch.no_grad():
        head.gate.fill_(0.25)
    out1 = head(herb_logits, q_vec, o_vecs, pooled_state, q_type=1)
    loss1 = (out1 * torch.tensor([1.0, -1.0, 0.5, -0.5])).sum()
    loss1.backward()
    for pname, p in head.named_parameters():
        assert p.grad is not None, f"Missing grad on {pname}"
        assert float(p.grad.abs().sum().item()) > 0.0, f"Zero grad on {pname}"
