"""PyTorch verification suite (runs automatically when `torch` is installed; skipped cleanly on CPU-only laptops)."""

from __future__ import annotations

import unittest

try:
    import torch
    import torch.nn as nn

    _HAS_TORCH = True
except ImportError:
    _HAS_TORCH = False


@unittest.skipUnless(_HAS_TORCH, "PyTorch not installed in local environment")
class TestTorchModules(unittest.TestCase):
    def test_hybrid_sab_head_zero_choice_flip_rate_and_score_only_rank_gating(self) -> None:
        from testforge.core.types import TYPE_CHOICE, TYPE_SCORE
        from testforge.modeling.heads import HybridSetAttentionHead

        torch.manual_seed(0)
        head = HybridSetAttentionHead(hidden_size=64, num_layers=6, width=48, sab_heads=6, sab_ffn=96, scalar_mix_stride=2)
        head.eval()

        q_vec = torch.randn(1, 64)
        o_vecs = torch.randn(1, 20, 64)
        mask = torch.ones(1, 20, dtype=torch.bool)
        q_num = torch.tensor([20], dtype=torch.long)

        # 1. Exact 0.0% choice flip rate across 20 random 20-way permutations!
        base_logits = head.score_pooled(q_vec, o_vecs, mask, torch.tensor([TYPE_CHOICE]), q_num)[0]
        for seed in range(20):
            g = torch.Generator().manual_seed(seed)
            perm = torch.randperm(20, generator=g)
            inv_perm = torch.argsort(perm)
            perm_logits = head.score_pooled(q_vec, o_vecs[:, perm, :], mask, torch.tensor([TYPE_CHOICE]), q_num)[0]
            restored = perm_logits[inv_perm]
            max_diff = float((base_logits - restored).abs().max().item())
            self.assertLess(max_diff, 1e-4)
            self.assertEqual(int(base_logits.argmax()), int(restored.argmax()))

        # 2. Score questions ARE order-aware (rank embeddings active ONLY on TYPE_SCORE)
        score_a = head.score_pooled(q_vec, o_vecs, mask, torch.tensor([TYPE_SCORE]), q_num)[0]
        rev = torch.arange(19, -1, -1)
        score_b = head.score_pooled(q_vec, o_vecs[:, rev, :], mask, torch.tensor([TYPE_SCORE]), q_num)[0][rev]
        self.assertGreater(float((score_a - score_b).abs().max().item()), 1e-4)

    def test_zero_wd_param_groups_and_mixed_dtype_edm2_ema(self) -> None:
        from testforge.modeling.heads import HybridSetAttentionHead
        from testforge.training.ema_merge import DualEDM2PowerEMA
        from testforge.training.losses import audit_zero_wd_names, build_optimizer_param_groups

        class _TinyModel(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.backbone = nn.Sequential(nn.Linear(32, 32))
                self.head = HybridSetAttentionHead(hidden_size=32, num_layers=2, width=24, sab_heads=4, sab_ffn=48)

        m = _TinyModel()
        groups = build_optimizer_param_groups(m, encoder_lr=1.2e-5, head_lr=1.2e-4)
        self.assertEqual(audit_zero_wd_names(groups), [])

        # Simulate mixed BF16 backbone + FP32 head -> DualEDM2PowerEMA must update cleanly
        m.backbone.to(dtype=torch.bfloat16)
        ema = DualEDM2PowerEMA(m, gammas=(16.97, 6.94))
        ema.pause()
        self.assertEqual(ema.update(m), (1.0, 1.0))
        ema.reset_from(m)
        betas = ema.update(m)
        self.assertEqual(betas, (0.0, 0.0))

    def test_gate3_wclip_distill_and_hybrid_rlcd_backward(self) -> None:
        from testforge.core.types import TYPE_CHOICE, TYPE_SCORE, RowMode
        from testforge.distill.wclip_distill import Gate3WClipDistillLoss
        from testforge.training.rlcd_flywheel import HybridRLCDLoss

        z = torch.randn((3, 5), requires_grad=True)
        p_t = torch.tensor([[0.80, 0.06, 0.05, 0.05, 0.04], [0.1, 0.1, 0.6, 0.1, 0.1], [0.5, 0.3, 0.1, 0.05, 0.05]])
        y_g = torch.tensor([[0.0, 0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0, 0.0], [0.3, 0.5, 0.1, 0.05, 0.05]])
        mask = torch.ones((3, 5), dtype=torch.bool)

        distill_loss, _ = Gate3WClipDistillLoss()(
            z, p_t, y_g, mask, torch.tensor([TYPE_CHOICE, TYPE_SCORE, TYPE_CHOICE]), torch.tensor([5, 5, 5])
        )
        distill_loss.backward()
        self.assertTrue(torch.isfinite(z.grad).all())

        z2 = torch.randn((3, 5), requires_grad=True)
        rlcd = HybridRLCDLoss()
        rl_loss, rm = rlcd(
            logits=z2,
            opt_mask=mask,
            q_types=torch.tensor([TYPE_CHOICE, TYPE_CHOICE, TYPE_SCORE]),
            q_num_opts=torch.tensor([5, 5, 5]),
            row_modes=torch.tensor([int(RowMode.SUPERVISED_GOLD), int(RowMode.BANDIT_ACTION), int(RowMode.BANDIT_CUTPOINT)]),
            targets=y_g,
            actions=torch.tensor([0, 2, 1]),
            outcomes=torch.tensor([0.0, 1.0, 1.0]),
            propensities=torch.tensor([1.0, 0.5, 0.5]),
            ref_logits=z2.detach().clone(),
        )
        rl_loss.backward()
        self.assertTrue(torch.isfinite(z2.grad).all())
        self.assertEqual(rm["should_halt"], 0.0)


if __name__ == "__main__":
    unittest.main()
