"""Unit tests for cancellation-free, term-wise non-negative KL divergence."""

from __future__ import annotations

import math
import unittest

from testforge.core.types import TYPE_CHOICE, RowMode, kl_divergence

try:
    import torch
    import torch.nn.functional as F

    _HAS_TORCH = True
except ImportError:
    _HAS_TORCH = False

if _HAS_TORCH:
    from testforge.distill.wclip_distill import Gate3WClipDistillLoss
    from testforge.training.losses import logit_distillation_loss, stable_forward_kl_from_log_probs
    from testforge.training.rlcd_flywheel import HybridRLCDLoss


def _certified_fp64_kl_from_log_probs(
    lpt32: "torch.Tensor", lps32: "torch.Tensor", mask: "torch.Tensor"
) -> "torch.Tensor":
    lpt = lpt32.double()
    lps = lps32.double()
    pt = torch.where(mask, lpt.exp(), torch.zeros_like(lpt))
    ps = torch.where(mask, lps.exp(), torch.zeros_like(lps))
    u = torch.where(mask, lps - lpt, torch.zeros_like(lps))
    return torch.where(mask, (ps - pt) - pt * u, torch.zeros_like(pt)).sum(dim=-1)


class TestStableKL(unittest.TestCase):
    def test_scalar_kl_divergence_near_identity_and_zeros(self) -> None:
        q = [0.25, 0.5, 0.25]
        p_same = [0.25, 0.5, 0.25]
        self.assertEqual(kl_divergence(q, p_same), 0.0)

        for eps_d in (1e-8, 1e-7, 1e-5, 1e-3):
            p_near = [0.25 + eps_d, 0.5 - eps_d, 0.25]
            val = kl_divergence(q, p_near)
            expected = 3.0 * (eps_d ** 2)
            self.assertGreater(val, 0.0)
            self.assertTrue(math.isclose(val, expected, rel_tol=2e-3), f"{eps_d=}, {val=}, {expected=}")

        # Zero-target support entry with positive prediction mass must still be non-negative and exact.
        self.assertTrue(math.isclose(kl_divergence([1.0, 0.0], [0.5, 0.5]), math.log(2.0), rel_tol=1e-12))

    @unittest.skipUnless(_HAS_TORCH, "PyTorch not installed")
    def test_stable_forward_kl_matches_fp64_near_identity(self) -> None:
        for delta in (1e-4, 3e-4, 1e-3, 1e-2):
            torch.manual_seed(0)
            z_t32 = torch.tensor(
                [
                    [1.2, -0.4, 0.3, -2.1],
                    [0.0, 0.5, -0.5, 0.2],
                    [2.0, -1.0, 0.1, 0.0],
                ],
                dtype=torch.float32,
            )
            mask = torch.tensor(
                [
                    [True, True, True, True],
                    [True, True, True, False],
                    [True, True, False, False],
                ]
            )
            z_s32 = z_t32 + torch.randn_like(z_t32) * delta
            lpt32 = F.log_softmax(z_t32.masked_fill(~mask, -1e9), dim=-1)
            lps32 = F.log_softmax(z_s32.masked_fill(~mask, -1e9), dim=-1)
            ref_kl = _certified_fp64_kl_from_log_probs(lpt32, lps32, mask)

            got_kl = stable_forward_kl_from_log_probs(lpt32, lps32, mask)
            self.assertTrue(torch.all(got_kl >= 0.0).item())
            self.assertTrue(torch.isfinite(got_kl).all().item())
            rel_err = ((got_kl.double() - ref_kl).abs() / ref_kl.clamp_min(1e-12)).max().item()
            self.assertLess(rel_err, 1e-3, f"{delta=}, {rel_err=}")

    @unittest.skipUnless(_HAS_TORCH, "PyTorch not installed")
    def test_stable_forward_kl_exact_zero_on_identical_inputs(self) -> None:
        mask = torch.tensor([[True, True, True, False]])
        z_t = torch.tensor([[0.7, -0.2, 1.3, -1e9]], dtype=torch.float32)
        z_s = z_t.clone().detach().requires_grad_(True)

        lpt = F.log_softmax(z_t.masked_fill(~mask, -1e9), dim=-1)
        lps = F.log_softmax(z_s.masked_fill(~mask, -1e9), dim=-1)
        kl = stable_forward_kl_from_log_probs(lpt, lps, mask)
        self.assertEqual(kl.item(), 0.0)
        kl.sum().backward()
        self.assertIsNotNone(z_s.grad)
        self.assertTrue(torch.isfinite(z_s.grad).all().item())
        self.assertEqual(z_s.grad.abs().max().item(), 0.0)

    @unittest.skipUnless(_HAS_TORCH, "PyTorch not installed")
    def test_stable_forward_kl_gradients_and_extreme_u_overflow_safety(self) -> None:
        mask = torch.tensor(
            [
                [True, True, True, False],
                [True, True, False, False],
            ]
        )
        z_t = torch.tensor(
            [
                [0.4, -0.1, 0.2, -1e9],
                [25.0, -25.0, -1e9, -1e9],
            ],
            dtype=torch.float32,
        )
        z_s = torch.tensor(
            [
                [0.4 + 2e-4, -0.1 - 1e-4, 0.2 + 5e-5, -1e9],
                [-25.0, 25.0, -1e9, -1e9],
            ],
            dtype=torch.float32,
            requires_grad=True,
        )

        lpt = F.log_softmax(z_t.masked_fill(~mask, -1e9), dim=-1)
        lps = F.log_softmax(z_s.masked_fill(~mask, -1e9), dim=-1)
        kl = stable_forward_kl_from_log_probs(lpt, lps, mask)
        self.assertTrue(torch.all(kl >= 0.0).item())
        self.assertTrue(torch.isfinite(kl).all().item())

        kl.sum().backward()
        self.assertIsNotNone(z_s.grad)
        self.assertTrue(torch.isfinite(z_s.grad).all().item())
        self.assertEqual(z_s.grad[0, 3].item(), 0.0)
        self.assertEqual(z_s.grad[1, 2].item(), 0.0)
        self.assertEqual(z_s.grad[1, 3].item(), 0.0)

        p_t = torch.where(mask, lpt.exp(), 0.0)
        p_s = torch.where(mask, lps.detach().exp(), 0.0)
        expected_grad = torch.where(mask, p_s - p_t, 0.0)
        self.assertTrue(torch.allclose(z_s.grad, expected_grad, atol=1e-6, rtol=1e-4))

    @unittest.skipUnless(_HAS_TORCH, "PyTorch not installed")
    def test_rlcd_flywheel_near_identical_anchor_never_negative(self) -> None:
        loss_fn = HybridRLCDLoss()
        mask = torch.tensor([[True, True, True, False], [True, True, False, False]])
        ref_logits = torch.tensor([[1.5, -0.3, 0.2, -1e4], [0.0, 2.0, -1e4, -1e4]], dtype=torch.float32)
        logits = (ref_logits + torch.tensor([[1e-5, -1e-5, 0.0, 0.0], [-1e-5, 1e-5, 0.0, 0.0]])).requires_grad_(True)
        targets = torch.tensor([[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]], dtype=torch.float32)
        q_types = torch.tensor([TYPE_CHOICE, TYPE_CHOICE], dtype=torch.long)
        q_num_opts = torch.tensor([3, 2], dtype=torch.long)
        row_modes = torch.tensor([int(RowMode.SUPERVISED_GOLD), int(RowMode.SUPERVISED_GOLD)], dtype=torch.long)

        loss, stats = loss_fn(
            logits=logits,
            opt_mask=mask,
            q_types=q_types,
            q_num_opts=q_num_opts,
            row_modes=row_modes,
            targets=targets,
            ref_logits=ref_logits,
            update_controllers=False,
        )
        self.assertGreaterEqual(stats["mean_kl_anchor"], 0.0)
        loss.backward()
        self.assertIsNotNone(logits.grad)
        self.assertTrue(torch.isfinite(logits.grad).all().item())

    @unittest.skipUnless(_HAS_TORCH, "PyTorch not installed")
    def test_logit_distillation_and_wclip_near_identical_teacher(self) -> None:
        mask = torch.tensor([[True, True, True]])
        teacher_logits = torch.tensor([[1.0, -0.5, 0.2]], dtype=torch.float32)
        gold = torch.tensor([[1.0, 0.0, 0.0]], dtype=torch.float32)
        q_types = torch.tensor([TYPE_CHOICE], dtype=torch.long)
        q_num_opts = torch.tensor([3], dtype=torch.long)

        for mode in ("temp_kl", "blend_50_50"):
            student_logits = (teacher_logits + 1e-4).requires_grad_(True)
            loss, stats = logit_distillation_loss(
                student_logits,
                gold,
                mask,
                q_types,
                q_num_opts,
                teacher_logits=teacher_logits,
                mode=mode,
                tau=2.0,
            )
            self.assertGreaterEqual(stats["kd_loss"], 0.0)
            loss.backward()
            self.assertIsNotNone(student_logits.grad)
            self.assertTrue(torch.isfinite(student_logits.grad).all().item())

        wclip_loss = Gate3WClipDistillLoss(apply_wclip_online=False, tau=2.0)
        teacher_probs = F.softmax(teacher_logits, dim=-1)
        s_logits = (teacher_logits - 1e-4).requires_grad_(True)
        w_loss, w_stats = wclip_loss(s_logits, teacher_probs, gold, mask, q_types, q_num_opts)
        self.assertGreaterEqual(w_stats["kd_fwd_kl"], 0.0)
        w_loss.backward()
        self.assertIsNotNone(s_logits.grad)
        self.assertTrue(torch.isfinite(s_logits.grad).all().item())


if __name__ == "__main__":
    unittest.main()
