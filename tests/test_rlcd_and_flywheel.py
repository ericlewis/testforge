"""Tests for Gate 4 RLCD unbiasedness / fixed-point math, Kish ESS guardrails, and bounded research orchestrator."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np

from testforge.flywheel.orchestrator import (
    FlywheelOrchestrator,
    HypothesisLedger,
    HypothesisRecord,
    MultiMetricPromotionGate,
    ReadOnlyEvalBoundary,
)
from testforge.training.rlcd_flywheel import (
    FlywheelGuardrails,
    coupled_bandit_brier_np,
    cutpoint_bandit_rps_np,
    kish_ess_ratio_np,
    symmetrized_bandit_rps_np,
)


class TestRLCDAndFlywheel(unittest.TestCase):
    def test_bandit_brier_and_bandit_rps_unique_minimizer_is_true_distribution(self) -> None:
        """Verifies exact statistical unbiasedness: E[L(p)] is uniquely minimized at p* = y."""
        rng = np.random.default_rng(42)
        y_true = np.array([0.10, 0.25, 0.40, 0.20, 0.05], dtype=np.float64)
        mu_policy = np.array([0.20, 0.20, 0.20, 0.20, 0.20], dtype=np.float64)
        N = 40_000

        # Sample taken actions from logging policy mu and binary exact-match outcomes r_a = 1[a == Y]
        actions = rng.choice(len(y_true), size=N, p=mu_policy)
        y_realized = rng.choice(len(y_true), size=N, p=y_true)
        outcomes = (actions == y_realized).astype(np.float64)
        propensities = mu_policy[actions]

        # Compare expected loss at p = y_true vs perturbed distributions
        p_wrong = np.array([0.05, 0.05, 0.80, 0.05, 0.05], dtype=np.float64)
        p_unif = np.full(5, 0.20, dtype=np.float64)

        l_bb_true, _ = coupled_bandit_brier_np(np.tile(y_true, (N, 1)), actions, outcomes, propensities, clip_max=10.0)
        l_bb_wrong, _ = coupled_bandit_brier_np(np.tile(p_wrong, (N, 1)), actions, outcomes, propensities, clip_max=10.0)
        l_bb_unif, _ = coupled_bandit_brier_np(np.tile(p_unif, (N, 1)), actions, outcomes, propensities, clip_max=10.0)
        self.assertLess(float(np.mean(l_bb_true)), float(np.mean(l_bb_wrong)) - 0.05)
        self.assertLess(float(np.mean(l_bb_true)), float(np.mean(l_bb_unif)) - 0.02)

        l_rps_true, _ = symmetrized_bandit_rps_np(np.tile(y_true, (N, 1)), actions, outcomes, propensities, clip_max=10.0)
        l_rps_wrong, _ = symmetrized_bandit_rps_np(np.tile(p_wrong, (N, 1)), actions, outcomes, propensities, clip_max=10.0)
        self.assertLess(float(np.mean(l_rps_true)), float(np.mean(l_rps_wrong)) - 0.01)

        # Cutpoint RPS: sample random cutpoints c in 0..3 and observe o_c = 1[Y <= c]
        cuts = rng.integers(0, 4, size=N)
        o_cuts = (y_realized <= cuts).astype(np.float64)
        l_cut_true, _ = cutpoint_bandit_rps_np(np.tile(y_true, (N, 1)), cuts, o_cuts, np.full(N, 0.25), clip_max=10.0)
        l_cut_wrong, _ = cutpoint_bandit_rps_np(np.tile(p_wrong, (N, 1)), cuts, o_cuts, np.full(N, 0.25), clip_max=10.0)
        self.assertLess(float(np.mean(l_cut_true)), float(np.mean(l_cut_wrong)) - 0.05)

    def test_kish_ess_and_auto_halt_guardrails(self) -> None:
        g = FlywheelGuardrails(max_ips_clip_frac=0.15, min_ips_ess_ratio=0.35)
        self.assertAlmostEqual(kish_ess_ratio_np(np.ones(100)), 1.0, places=6)
        # Degenerate spike weight collapses ESS
        skewed = np.array([100.0] + [1.0] * 99)
        ess = kish_ess_ratio_np(skewed)
        self.assertLess(ess, 0.35)
        halt, _ = g.should_halt(ips_clip_frac=0.05, ips_ess_ratio=ess)
        self.assertTrue(halt)

        halt_clip, _ = g.should_halt(ips_clip_frac=0.20, ips_ess_ratio=0.80)
        self.assertTrue(halt_clip)
        halt_ok, _ = g.should_halt(ips_clip_frac=0.04, ips_ess_ratio=0.72)
        self.assertFalse(halt_ok)

    def test_bounded_orchestrator_boundary_ledger_and_promotion_gate(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            eval_dir = root / "immutable_eval"
            eval_dir.mkdir()
            ledger = HypothesisLedger(root / "ledger.jsonl")
            boundary = ReadOnlyEvalBoundary(eval_dir)
            gate = MultiMetricPromotionGate(min_sentinel_gain=0.004, audit_every_n_promotions=2)
            orch = FlywheelOrchestrator(boundary=boundary, ledger=ledger, gate=gate)

            h1 = HypothesisRecord(
                hypothesis_id="H001",
                target_slice="cefr_dev",
                expected_delta="w_rps=0.75 lowers CEFR MAE by 0.03",
                patch_scope={"w_rps": 0.75},
                rollback_rule="Revert if S_sentinel < +0.004",
            )
            # 1. Attempting to access mix_heldout is blocked
            ok_leak, _ = orch.register_and_validate(
                h1, files_to_modify=[root / "configs" / "run.json"], datasets_used=["mix_development", "mix_heldout"]
            )
            self.assertFalse(ok_leak)

            # 2. Attempting to mutate protected eval/governance files is blocked
            ok_mut, _ = orch.register_and_validate(
                h1, files_to_modify=[eval_dir / "eval.py"], datasets_used=["mix_development"]
            )
            self.assertFalse(ok_mut)

            # 3. Clean registration succeeds
            ok_reg, _ = orch.register_and_validate(
                h1, files_to_modify=[root / "configs" / "run.json"], datasets_used=["mix_development"]
            )
            self.assertTrue(ok_reg)

            # 4. Reject if choice_flip_rate > 0 even when S_sentinel improves
            base = {"s_sentinel": 0.500, "cefr_mae": 0.65, "finance_top1": 0.50, "ece": 0.032, "throughput_sps": 100.0}
            bad_cand = {"s_sentinel": 0.520, "cefr_mae": 0.62, "finance_top1": 0.52, "ece": 0.030, "throughput_sps": 99.0, "choice_flip_rate": 0.02}
            dec_bad = orch.finalize_run(h1, base, bad_cand)
            self.assertFalse(dec_bad.promote)

            # 5. Re-proposing the exact same rejected hypothesis is blocked by ledger!
            h1_dup = HypothesisRecord(
                hypothesis_id="H002",
                target_slice="cefr_dev",
                expected_delta="retry same dead config",
                patch_scope={"w_rps": 0.75},
                rollback_rule="n/a",
            )
            ok_dup, _ = orch.register_and_validate(
                h1_dup, files_to_modify=[root / "configs" / "run.json"], datasets_used=["mix_development"]
            )
            self.assertFalse(ok_dup)

            # 6. Valid improvement promotes cleanly
            h3 = HypothesisRecord(
                hypothesis_id="H003",
                target_slice="finance_dev",
                expected_delta="w_rps=0.50 + lr=1.1e-5",
                patch_scope={"w_rps": 0.50, "enc_lr": 1.1e-5},
                rollback_rule="revert",
            )
            self.assertTrue(
                orch.register_and_validate(h3, files_to_modify=[root / "configs" / "run.json"], datasets_used=["mix_development"])[0]
            )
            good_cand = {"s_sentinel": 0.510, "cefr_mae": 0.61, "finance_top1": 0.53, "ece": 0.031, "throughput_sps": 98.0, "choice_flip_rate": 0.0}
            dec_good = orch.finalize_run(h3, base, good_cand)
            self.assertTrue(dec_good.promote)


if __name__ == "__main__":
    unittest.main()
