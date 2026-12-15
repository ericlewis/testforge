"""Unit tests for `StateCosineResidualHead` (`~295k` params, zero-init identity, gradients)."""

from __future__ import annotations

import torch

from testforge.modeling.herb_foundation import HerbFoundationConfig
from testforge.modeling.herb_r_recurrent import HerbRRecurrentEncoder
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


def test_herb_r_enable_state_cosine_residual_zero_init_and_t4() -> None:
    cfg = HerbFoundationConfig(
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=4,
        head_dim=16,
        vocab_size=49160,
        max_position_embeddings=64,
        rope_theta=(10000.0,),
    )
    model = HerbRRecurrentEncoder(cfg, proj_dim=32, d_r=64, n_heads=4, ffn_dim=128, recurrence_steps=2)
    model.eval()
    x = torch.randint(0, 1000, (2, 16))
    msk = torch.ones_like(x)
    q_pos = [2, 3]
    opt_pos = [[4, 5], [5, 6, 7]]
    pool = [(8, 15), (9, 15)]

    with torch.no_grad():
        base_out = model(x, msk, q_pos, opt_pos, pool)
        model.enable_state_cosine_residual(proj_dim=16)
        res_out = model(x, msk, q_pos, opt_pos, pool, q_types=["choice", "noul"])
        for a, b in zip(base_out, res_out):
            assert torch.allclose(a, b, atol=1e-6)

        model.set_recurrence_steps(4)
        all_steps = model(x, msk, q_pos, opt_pos, pool, q_types=["choice", "noul"], return_all_steps=True)
        assert len(all_steps) == 4
