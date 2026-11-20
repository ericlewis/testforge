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

    def test_typed_decision_model_forward_tree_batch_and_permutation_invariance(self) -> None:
        from testforge.core.types import DecisionConfig, TYPE_CHOICE
        from testforge.modeling.decision_model import TypedDecisionModel
        from testforge.modeling.sequence import build_prefix_tree_sequence
        from testforge.training.train_from_scratch import TokenizedTreeItem, collate_tree_batch

        class _MockConfig:
            model_type = "modernbert"
            hidden_size = 32
            num_hidden_layers = 2
            max_position_embeddings = 512

        class _MockOutput:
            def __init__(self, last_hidden_state: torch.Tensor) -> None:
                self.last_hidden_state = last_hidden_state
                self.hidden_states = None

        class _MockBackbone(nn.Module):
            """Positional+mask-respecting toy encoder verifying exact Prefix-Tree tree batching."""

            def __init__(self) -> None:
                super().__init__()
                self.config = _MockConfig()
                self.emb = nn.Embedding(100, 32)
                self.pos_emb = nn.Embedding(128, 32)
                self.proj = nn.Linear(32, 32)

            def forward(self, input_ids, position_ids=None, attention_mask=None, **kwargs):
                x = self.emb(input_ids) + self.pos_emb(position_ids.clamp(0, 127))
                # Masked mean over allowed keys (proves mask blocks sibling leak & PAD!)
                attn = attention_mask[:, 0].float()  # [B, L, L]
                attn = attn / attn.sum(dim=-1, keepdim=True).clamp_min(1.0)
                mixed = torch.bmm(attn, self.proj(x))
                return _MockOutput(mixed)

        torch.manual_seed(7)
        cfg = DecisionConfig(backbone_id="mock", model_type="modernbert", sequence="tree", head_type="cosine", head_width=24)
        dm = TypedDecisionModel(_MockBackbone(), cfg).eval()

        s_ids = [10, 11, 12, 13]
        q_ids = [20, 21]
        opts_a = [[30, 31], [40, 41], [50, 51]]
        perm = [2, 0, 1]
        opts_b = [opts_a[i] for i in perm]
        inv_perm = [perm.index(i) for i in range(3)]

        it_a = TokenizedTreeItem(
            seq=build_prefix_tree_sequence(s_ids, [q_ids], [opts_a], max_seq_len=64, pad_multiple=1, sep_token_id=2),
            q_type=TYPE_CHOICE,
            target_probs=[0.0, 1.0, 0.0],
            state_truncated=False,
        )
        it_b = TokenizedTreeItem(
            seq=build_prefix_tree_sequence(s_ids, [q_ids], [opts_b], max_seq_len=64, pad_multiple=1, sep_token_id=2),
            q_type=TYPE_CHOICE,
            target_probs=[0.0, 0.0, 1.0],
            state_truncated=False,
        )
        batch = collate_tree_batch([it_a, it_b], local_window_radius=128, pad_multiple=8, device=torch.device("cpu"))
        logits = dm.forward_tree_batch(batch, use_bf16_autocast=False)
        self.assertEqual(tuple(logits.shape), (2, 3))
        z_a = logits[0]
        z_b_restored = logits[1][inv_perm]
        self.assertLess(float((z_a - z_b_restored).abs().max().item()), 1e-5)
        self.assertEqual(int(z_a.argmax()), int(z_b_restored.argmax()))

    def test_cosine_span_head_pre_head_norm_zero_wd_and_config_roundtrip(self) -> None:
        from testforge.core.types import DecisionConfig, TYPE_CHOICE
        from testforge.modeling.heads import CosineSpanHead
        from testforge.training.losses import audit_zero_wd_names, build_optimizer_param_groups

        cfg = DecisionConfig(head_type="cosine", use_input_norm=True)
        cfg_rt = DecisionConfig.from_dict(cfg.to_dict())
        self.assertTrue(cfg_rt.use_input_norm)

        class _TinyModel(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.backbone = nn.Sequential(nn.Linear(32, 32))
                self.head = CosineSpanHead(hidden_size=32, width=24, use_input_norm=True)

        m = _TinyModel().eval()
        self.assertIsNotNone(m.head.q_norm)
        self.assertIsNotNone(m.head.o_norm)
        groups = build_optimizer_param_groups(m, encoder_lr=2.5e-5, head_lr=3e-4)
        self.assertEqual(audit_zero_wd_names(groups), [])

        torch.manual_seed(3)
        q_vec = torch.randn(1, 32) * 20.0
        o_vecs = torch.randn(1, 5, 32) * 20.0
        mask = torch.ones(1, 5, dtype=torch.bool)
        perm = torch.tensor([3, 1, 4, 0, 2])
        inv_perm = torch.argsort(perm)
        z_a = m.head.score_pooled(q_vec, o_vecs, mask, torch.tensor([TYPE_CHOICE]), torch.tensor([5]))[0]
        z_b = m.head.score_pooled(q_vec, o_vecs[:, perm, :], mask, torch.tensor([TYPE_CHOICE]), torch.tensor([5]))[0][inv_perm]
        self.assertLess(float((z_a - z_b).abs().max().item()), 1e-5)
        self.assertEqual(int(z_a.argmax()), int(z_b.argmax()))


if __name__ == "__main__":
    unittest.main()
