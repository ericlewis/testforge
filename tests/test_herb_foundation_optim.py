"""Unit tests for MuonAdamWHybrid, WSD schedules, activation checkpointing, and FP8 stability."""

from __future__ import annotations

import math
import unittest

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    _HAS_TORCH = True
except ImportError:  # pragma: no cover
    _HAS_TORCH = False

from testforge.training.herb_optim import WSDScheduleConfig
from testforge.training.losses import audit_zero_wd_names


class TestWSDScheduleConfig(unittest.TestCase):
    def test_wsd_1sqrt_vs_wsd_cosine_vs_cosine(self) -> None:
        wsd_1s = WSDScheduleConfig("wsd_1sqrt", warmup_frac=0.10, stable_frac=0.70, min_lr_ratio=0.05)
        wsd_cos = WSDScheduleConfig("wsd_cosine", warmup_frac=0.10, stable_frac=0.70, min_lr_ratio=0.05)
        cos = WSDScheduleConfig("cosine", warmup_frac=0.10, stable_frac=0.70, min_lr_ratio=0.05)

        total = 100
        # Warmup ramps linearly, stable phase stays at 1.0 for WSD, cosine decays immediately after warmup
        self.assertLess(wsd_1s.multiplier(0, total), 0.2)
        self.assertAlmostEqual(wsd_1s.multiplier(10, total), 1.0, places=6)
        self.assertAlmostEqual(wsd_1s.multiplier(50, total), 1.0, places=6)
        self.assertAlmostEqual(wsd_cos.multiplier(50, total), 1.0, places=6)
        self.assertLess(cos.multiplier(50, total), 0.85)

        # Cooldown tails hit min_lr_ratio at step=total
        self.assertAlmostEqual(wsd_1s.multiplier(total, total), 0.05, places=6)
        self.assertAlmostEqual(wsd_cos.multiplier(total, total), 0.05, places=6)
        self.assertAlmostEqual(cos.multiplier(total, total), 0.05, places=6)

        # 1-sqrt drops more sharply early in cooldown than cosine
        self.assertLess(wsd_1s.multiplier(85, total), wsd_cos.multiplier(85, total))


if _HAS_TORCH:

    class _DummyBlock(nn.Module):
        def __init__(self, hidden: int = 32, inter: int = 64) -> None:
            super().__init__()
            self.input_layernorm = nn.RMSNorm(hidden, eps=1e-6)
            self.self_attn = nn.Module()
            self.self_attn.q_proj = nn.Linear(hidden, hidden, bias=False)
            self.self_attn.k_proj = nn.Linear(hidden, hidden, bias=False)
            self.self_attn.v_proj = nn.Linear(hidden, hidden, bias=False)
            self.self_attn.o_proj = nn.Linear(hidden, hidden, bias=False)
            self.post_attention_layernorm = nn.RMSNorm(hidden, eps=1e-6)
            self.mlp = nn.Module()
            self.mlp.gate_proj = nn.Linear(hidden, inter, bias=False)
            self.mlp.up_proj = nn.Linear(hidden, inter, bias=False)
            self.mlp.down_proj = nn.Linear(inter, hidden, bias=False)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            h = self.input_layernorm(x)
            q = self.self_attn.q_proj(h)
            k = self.self_attn.k_proj(h)
            v = self.self_attn.v_proj(h)
            attn = F.scaled_dot_product_attention(q.unsqueeze(1), k.unsqueeze(1), v.unsqueeze(1), is_causal=False).squeeze(1)
            x = x + self.self_attn.o_proj(attn)
            m = self.post_attention_layernorm(x)
            x = x + self.mlp.down_proj(F.silu(self.mlp.gate_proj(m)) * self.mlp.up_proj(m))
            return x

    class _DummyFoundationWithHead(nn.Module):
        def __init__(self, vocab: int = 128, hidden: int = 32, inter: int = 64, layers: int = 2) -> None:
            super().__init__()
            self.embed_tokens = nn.Embedding(vocab, hidden)
            self.layers = nn.ModuleList([_DummyBlock(hidden, inter) for _ in range(layers)])
            self.norm = nn.RMSNorm(hidden, eps=1e-6)
            self.lm_head = nn.Linear(hidden, vocab, bias=False)
            self.head = nn.Module()
            self.head.proj = nn.Linear(hidden, hidden)
            self.head.rank_gate = nn.Parameter(torch.tensor(0.25))
            self.head.log_scale = nn.Parameter(torch.tensor(math.log(12.0)))
            self.head.layer_logits = nn.Parameter(torch.zeros(layers))
            self.head.q_query = nn.Parameter(torch.randn(hidden))

        def forward(self, input_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            x = self.embed_tokens(input_ids)
            for layer in self.layers:
                x = layer(x)
            x = self.norm(x)
            lm = self.lm_head(x)
            pooled = self.head.proj(x[:, 0, :])
            score = (pooled * self.head.q_query).sum(dim=-1) * self.head.log_scale.exp() + 0.0 * self.head.rank_gate + 0.0 * self.head.layer_logits.sum()
            return lm, score


@unittest.skipUnless(_HAS_TORCH, "PyTorch not installed in local environment")
class TestHerbFoundationOptim(unittest.TestCase):
    def test_newton_schulz_5_rectangular_orthogonality(self) -> None:
        from testforge.training.herb_optim import newton_schulz_5

        torch.manual_seed(0)
        for shape in ((64, 32), (32, 64), (48, 48)):
            g = torch.randn(shape, dtype=torch.float32)
            orth = newton_schulz_5(g, steps=5)
            self.assertEqual(orth.shape, shape)
            self.assertTrue(torch.isfinite(orth).all())
            gram = (orth.t() @ orth) if shape[0] >= shape[1] else (orth @ orth.t())
            svals = torch.linalg.eigvalsh(gram).sqrt()
            self.assertGreater(float(svals.min().item()), 0.55)
            self.assertLess(float(svals.max().item()), 1.35)

    def test_param_group_partitioning_and_zero_wd_audit(self) -> None:
        from testforge.training.herb_optim import (
            HERB_PRETRAIN_ZERO_WD_PATTERNS,
            build_herb_pretrain_param_groups,
            summarize_param_groups,
        )

        model = _DummyFoundationWithHead()
        groups = build_herb_pretrain_param_groups(model, optimizer_mode="muon_adamw_hybrid")
        self.assertEqual(audit_zero_wd_names(groups, patterns=HERB_PRETRAIN_ZERO_WD_PATTERNS), [])

        muon_names = {n for g in groups if g["optimizer_kind"] == "muon" for n in g["param_names"]}
        adamw_names = {n for g in groups if g["optimizer_kind"] == "adamw" for n in g["param_names"]}
        self.assertIn("layers.0.self_attn.q_proj.weight", muon_names)
        self.assertIn("layers.1.mlp.down_proj.weight", muon_names)
        self.assertNotIn("embed_tokens.weight", muon_names)
        self.assertNotIn("lm_head.weight", muon_names)
        self.assertNotIn("head.proj.weight", muon_names)
        self.assertIn("embed_tokens.weight", adamw_names)
        self.assertIn("head.rank_gate", adamw_names)

        summary = summarize_param_groups(groups)
        self.assertGreater(summary["muon_params"], 0)
        self.assertGreater(summary["adamw_zero_wd_params"], 0)
        self.assertEqual(summary["total_params"], sum(p.numel() for p in model.parameters()))

    def test_muon_adamw_hybrid_step_and_wsd_convergence(self) -> None:
        from testforge.training.herb_optim import (
            MuonAdamWHybrid,
            apply_wsd_lr_schedule,
            build_herb_pretrain_param_groups,
        )

        torch.manual_seed(7)
        model = _DummyFoundationWithHead()
        groups = build_herb_pretrain_param_groups(
            model,
            optimizer_mode="muon_adamw_hybrid",
            muon_lr=5e-3,
            adamw_lr=1e-3,
            head_lr=2e-3,
        )
        opt = MuonAdamWHybrid(groups)
        sched = WSDScheduleConfig("wsd_1sqrt", warmup_frac=0.2, stable_frac=0.5, min_lr_ratio=0.1)

        x_ids = torch.randint(0, 128, (4, 16))
        targets = torch.randint(0, 128, (4, 16))
        losses: list[float] = []
        for step in range(12):
            mult, max_m, max_a = apply_wsd_lr_schedule(opt, step, 12, sched)
            self.assertGreater(mult, 0.0)
            self.assertGreater(max_m, 0.0)
            self.assertGreater(max_a, 0.0)
            opt.zero_grad(set_to_none=True)
            lm, score = model(x_ids)
            loss = F.cross_entropy(lm.view(-1, 128), targets.view(-1)) + 0.01 * score.pow(2).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            losses.append(float(loss.item()))

        self.assertTrue(all(math.isfinite(v) for v in losses))
        self.assertLess(losses[-1], losses[0])

    def test_fp8_quant_snr_and_qat_wrapper_preserve_names(self) -> None:
        from testforge.training.herb_optim import measure_fp8_quant_snr, swap_encoder_linears_to_fp8

        torch.manual_seed(3)
        model = _DummyFoundationWithHead()
        orig_param_names = [n for n, _ in model.named_parameters()]
        snr = measure_fp8_quant_snr(model)
        self.assertEqual(snr["layers_measured"], 14)
        self.assertGreater(snr["mean_snr_db"], 20.0)
        self.assertGreater(snr["mean_cosine"], 0.99)

        replaced = swap_encoder_linears_to_fp8(model, mode="fp8_qat")
        self.assertEqual(replaced, 14)
        self.assertEqual([n for n, _ in model.named_parameters()], orig_param_names)

        x_ids = torch.randint(0, 128, (2, 16))
        lm, score = model(x_ids)
        loss = lm.pow(2).mean() + score.pow(2).mean()
        loss.backward()
        for p in model.parameters():
            if p.grad is not None:
                self.assertTrue(torch.isfinite(p.grad).all())

    def test_activation_checkpointing_matches_uncheckpointed_grads(self) -> None:
        from testforge.training.herb_optim import apply_block_activation_checkpointing

        torch.manual_seed(11)
        m_ref = _DummyFoundationWithHead(layers=4)
        m_ckpt = _DummyFoundationWithHead(layers=4)
        m_ckpt.load_state_dict(m_ref.state_dict())

        wrapped = apply_block_activation_checkpointing(m_ckpt.layers, mode="full")
        self.assertEqual(wrapped, 4)

        x_ids = torch.randint(0, 128, (2, 16))
        lm_ref, sc_ref = m_ref(x_ids)
        (lm_ref.sum() + sc_ref.sum()).backward()

        lm_ckpt, sc_ckpt = m_ckpt(x_ids)
        (lm_ckpt.sum() + sc_ckpt.sum()).backward()

        self.assertLess(float((lm_ref - lm_ckpt).abs().max().item()), 1e-5)
        for (n1, p1), (n2, p2) in zip(m_ref.named_parameters(), m_ckpt.named_parameters()):
            self.assertEqual(n1, n2)
            assert p1.grad is not None and p2.grad is not None
            self.assertLess(float((p1.grad - p2.grad).abs().max().item()), 1e-4)

    @unittest.skipUnless(_HAS_TORCH and torch.cuda.is_available(), "CUDA required for _scaled_mm FP8 kernel")
    def test_fp8_scaled_mm_cuda_forward_backward(self) -> None:
        from testforge.training.herb_optim import swap_encoder_linears_to_fp8

        torch.manual_seed(5)
        model = _DummyFoundationWithHead(vocab=128, hidden=64, inter=128, layers=2).cuda()
        replaced = swap_encoder_linears_to_fp8(model, mode="fp8_scaled_mm")
        self.assertEqual(replaced, 14)

        x_ids = torch.randint(0, 128, (2, 16), device="cuda")
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            lm, score = model(x_ids)
            loss = lm.float().pow(2).mean() + score.float().pow(2).mean()
        loss.backward()
        for p in model.parameters():
            if p.grad is not None:
                self.assertTrue(torch.isfinite(p.grad).all())

