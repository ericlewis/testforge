"""Tests for EDM2 KKT synthesis, FIXED monotone WSM weights, LPT DDP packing, and WSD/zero-WD audits."""

from __future__ import annotations

import math
import random
import unittest

import numpy as np

from testforge.training.ema_merge import (
    edm2_gamma_from_sigma_rel,
    solve_edm2_synthesis_weights,
    soup_state_dicts,
    synthesize_edm2_state_dict,
    wsm_merge_coefficients,
    wsm_merge_state_dicts,
)
from testforge.training.losses import audit_zero_wd_names, is_zero_wd_param, wsd_lr_multiplier
from testforge.training.packing import LPTTokenBalancedStepBatches


class TestEmaWsmAndPacking(unittest.TestCase):
    def test_edm2_zero_step0_bias_and_kkt_synthesis(self) -> None:
        T = 400
        g1, g2 = 16.97, 6.94
        target_sigma = 0.075
        g_target = edm2_gamma_from_sigma_rel(target_sigma)

        def theta_fn(t: int) -> float:
            return math.sin(t / 60.0) + 0.003 * t

        sh1, sh2, exact = 999.0, 999.0, 999.0
        snapshots = []
        for t in range(1, T + 1):
            val = theta_fn(t)
            b1 = (1.0 - 1.0 / t) ** (g1 + 1.0)
            b2 = (1.0 - 1.0 / t) ** (g2 + 1.0)
            bt = (1.0 - 1.0 / t) ** (g_target + 1.0)
            sh1 = b1 * sh1 + (1.0 - b1) * val
            sh2 = b2 * sh2 + (1.0 - b2) * val
            exact = bt * exact + (1.0 - bt) * val
            if t == 1:
                self.assertEqual(b1, 0.0)
                self.assertAlmostEqual(sh1, val, places=10)
            if t % 40 == 0:
                snapshots.append({"t": t, "gamma": g1, "state_dict": {"w": np.array([sh1])}})
                snapshots.append({"t": t, "gamma": g2, "state_dict": {"w": np.array([sh2])}})

        synth_sd, alphas = synthesize_edm2_state_dict(snapshots, target_t=float(T), target_sigma_rel=target_sigma)
        err = abs(float(synth_sd["w"][0]) - exact)
        self.assertLess(err, 5e-3)
        self.assertAlmostEqual(float(alphas.sum()), 1.0, places=6)

    def test_fixed_wsm_merge_coefficients_are_nonnegative_and_monotone(self) -> None:
        # 1-sqrt and cosine-tail must be strictly positive, sum to 1.0, and strictly increasing!
        for prof in ("1-sqrt", "cosine-tail"):
            coeffs = wsm_merge_coefficients(5, profile=prof)
            self.assertAlmostEqual(sum(coeffs), 1.0, places=9)
            self.assertTrue(all(c > 0.0 for c in coeffs))
            for i in range(len(coeffs) - 1):
                self.assertGreater(coeffs[i + 1], coeffs[i], f"{prof} not strictly increasing: {coeffs}")

        # Linear WSM theorem == uniform
        lin = wsm_merge_coefficients(5, profile="linear")
        self.assertEqual(lin, [0.2] * 5)

        # Symmetric cosine is strictly positive & sums to 1.0
        cos_c = wsm_merge_coefficients(5, profile="cosine")
        self.assertAlmostEqual(sum(cos_c), 1.0, places=9)
        self.assertTrue(all(c > 0.0 for c in cos_c))

        # State dict merge uses heaviest weight on latest checkpoint under 1-sqrt
        ckpts = [{"w": np.array([float(i)])} for i in range(5)]
        merged, coeffs = wsm_merge_state_dicts(ckpts, profile="1-sqrt")
        self.assertGreater(float(merged["w"][0]), 2.0)  # > uniform mean of 2.0
        soup = soup_state_dicts(ckpts)
        self.assertAlmostEqual(float(soup["w"][0]), 2.0, places=6)

    def test_lpt_ddp_packing_global_batch_identity_and_straggler_reduction(self) -> None:
        rng = np.random.default_rng(42)
        lengths = np.clip(np.exp(rng.normal(6.0, 1.3, size=6000)), 80, 8192).astype(int).tolist()

        samplers = [
            LPTTokenBalancedStepBatches(
                lengths=lengths,
                max_tokens_per_band=16384,
                max_seq_len=8192,
                max_rows_per_band=64,
                world_size=8,
                rank=r,
                bands_per_rank=4,
                seed=42,
            )
            for r in range(8)
        ]

        # Verify zero overlap across ranks & deterministic resume
        all_rows = [idx for s in samplers for band in s for idx in band]
        self.assertEqual(len(all_rows), len(set(all_rows)))

        # Verify LPT ratio beats naive random assignment
        all_costs = [samplers[0].band_cost(b) for s in samplers for b in s]
        rng_py = random.Random(42)
        rng_py.shuffle(all_costs)
        unit = 8 * 4
        naive_ratios = []
        for i in range(0, len(all_costs) - unit + 1, unit):
            chunk = all_costs[i : i + unit]
            loads = [sum(chunk[r * 4 : (r + 1) * 4]) for r in range(8)]
            naive_ratios.append(max(loads) / (sum(loads) / 8.0))
        naive_avg = float(np.mean(naive_ratios))
        lpt_avg = samplers[0].last_balance_stats["avg_max_over_mean_latency"]
        self.assertLess(lpt_avg, naive_avg)

        # Verify O(1) mid-epoch skip_steps resume
        n_full = len(samplers[0])
        samplers[0].set_epoch(0, skip_steps=5)
        self.assertEqual(len(samplers[0]), n_full - 5 * 4)

    def test_wsd_schedule_and_zero_wd_audit(self) -> None:
        self.assertAlmostEqual(wsd_lr_multiplier(0, 1000, warmup_frac=0.03), 1 / 30, places=5)
        self.assertAlmostEqual(wsd_lr_multiplier(500, 1000, warmup_frac=0.03, stable_frac=0.77), 1.0, places=5)
        self.assertLess(wsd_lr_multiplier(900, 1000, cooldown_profile="1-sqrt"), 0.35)
        self.assertAlmostEqual(wsd_lr_multiplier(1000, 1000, cooldown_profile="1-sqrt"), 0.0, places=6)

        self.assertTrue(is_zero_wd_param("head.log_scale"))
        self.assertTrue(is_zero_wd_param("head.card_slope"))
        self.assertTrue(is_zero_wd_param("head.scalar_mix.layer_logits"))
        self.assertFalse(is_zero_wd_param("backbone.encoder.layers.5.mlp.w1.weight", ndim=2))

        bad_groups = [{"weight_decay": 0.02, "param_names": ["head.log_scale", "head.q_proj.weight"]}]
        self.assertEqual(audit_zero_wd_names(bad_groups), ["head.log_scale"])


if __name__ == "__main__":
    unittest.main()
