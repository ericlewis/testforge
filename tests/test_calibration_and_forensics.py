"""Tests for 6-param FP64 calibrator, Contextual/Batch debiasing, LTT, O(K) RPS conformal, Gate 0 & Unsloth score fix."""

from __future__ import annotations

import math
import tempfile
import unittest
from pathlib import Path

import numpy as np

from testforge.calibration.calibrator import (
    LearnThenTestCalibrator,
    LogCardinalityTemperatureCalibrator,
    RPSConformalOrdinalPredictor,
    batch_debias_logits,
    contextual_debias_logits,
)
from testforge.calibration.metrics import compute_s_sentinel, evaluate_predictions
from testforge.core.types import TYPE_CHOICE, TYPE_NOUL, TYPE_SCORE, softmax_np
from testforge.distill.wclip_distill import (
    AtlasTeacherConfig,
    MultiTeacherScorerClient,
    blend_multi_teacher_probs_np,
    estimate_cot_sc_budget,
)
from testforge.eval.gate0_forensics import run_gate0_forensics
from testforge.eval.unsloth_compat import format_typed_decision_response


class TestCalibrationAndForensics(unittest.TestCase):
    def test_six_param_calibrator_recovers_cardinality_scale_and_preserves_argmax(self) -> None:
        rng = np.random.default_rng(7)
        logits_list = []
        targets_list = []
        q_types = []

        # Generate underconfident logits at K=20 (true T=0.5) and slightly overconfident at K=2 (true T=1.2)
        for _ in range(180):
            z_true = rng.normal(0.0, 2.2, size=2)
            p_true = softmax_np(z_true)
            logits_list.append((z_true * 1.2).tolist())
            targets_list.append(p_true.tolist())
            q_types.append(TYPE_NOUL)

        for k, true_t in ((4, 0.85), (20, 0.45)):
            for _ in range(180):
                z_true = rng.normal(0.0, 2.0, size=k)
                p_true = softmax_np(z_true)
                # Raw logits shrunk by `true_t` (so dividing by `true_t` restores calibration!)
                logits_list.append((z_true * true_t).tolist())
                targets_list.append(p_true.tolist())
                q_types.append(TYPE_CHOICE)

        cal = LogCardinalityTemperatureCalibrator()
        cal.fit(logits_list, targets_list, q_types, brier_weight=0.25)

        raw_probs = [softmax_np(np.asarray(z)).tolist() for z in logits_list]
        cal_probs = [cal.calibrate_probs(z, qt).tolist() for z, qt in zip(logits_list, q_types)]

        m_raw = evaluate_predictions(raw_probs, targets_list, q_types)
        m_cal = evaluate_predictions(cal_probs, targets_list, q_types)

        # Argmax accuracy must be strictly identical; KL must drop drastically!
        self.assertAlmostEqual(m_raw["accuracy"], m_cal["accuracy"], places=9)
        self.assertLess(m_cal["kl"], m_raw["kl"] * 0.25)
        self.assertLess(cal.temperature(TYPE_CHOICE, 20), cal.temperature(TYPE_CHOICE, 4))

    def test_batch_debias_guard_and_cefr_prior_collapse_recovery(self) -> None:
        rng = np.random.default_rng(11)
        N, K = 600, 6
        gold = rng.integers(0, K, size=N)
        # Simulated CEFR logits with strong readability signal (sigma=0.45) PLUS severe negative bias on A2 (1) & C1 (4)
        latent = gold.astype(np.float64) + rng.normal(0.0, 0.45, size=N)
        centers = np.arange(K, dtype=np.float64)
        true_logits = -1.6 * ((latent[:, None] - centers[None, :]) ** 2)
        prior_bias = np.array([0.5, -2.8, 0.7, 0.7, -2.8, 0.5], dtype=np.float64)
        biased_logits = true_logits + prior_bias[None, :]

        # Guard: batch_debias_logits must raise without explicit balanced_prior_only=True
        with self.assertRaises(ValueError):
            batch_debias_logits(biased_logits)

        p_raw = softmax_np(biased_logits, axis=-1)
        p_ctx = softmax_np(contextual_debias_logits(biased_logits, prior_bias), axis=-1)
        p_bat = softmax_np(batch_debias_logits(biased_logits, balanced_prior_only=True), axis=-1)

        acc_raw = float(np.mean(np.argmax(p_raw, axis=-1) == gold))
        acc_ctx = float(np.mean(np.argmax(p_ctx, axis=-1) == gold))
        acc_bat = float(np.mean(np.argmax(p_bat, axis=-1) == gold))
        self.assertGreater(acc_ctx, acc_raw + 0.10)
        self.assertGreater(acc_bat, acc_raw + 0.10)
        # Verify A2 (idx 1) and C1 (idx 4) occupancy recovers from collapse
        raw_occ_a2 = float(np.mean(np.argmax(p_raw, axis=-1) == 1))
        ctx_occ_a2 = float(np.mean(np.argmax(p_ctx, axis=-1) == 1))
        self.assertLess(raw_occ_a2, 0.03)
        self.assertGreater(ctx_occ_a2, 0.10)

    def test_ltt_threshold_and_contiguous_rps_conformal_sets(self) -> None:
        rng = np.random.default_rng(21)
        confs = rng.uniform(0.35, 0.99, size=2000)
        # Well-calibrated high-confidence tail (~98.5% accuracy above 0.85)
        p_corr = np.where(confs >= 0.80, 0.985, 0.55)
        correct = (rng.uniform(0.0, 1.0, size=2000) < p_corr).astype(int)
        ltt = LearnThenTestCalibrator(alpha_risk=0.05, delta=0.05)
        res = ltt.fit(confs.tolist(), correct.tolist())
        self.assertTrue(res.feasible)
        self.assertIsNotNone(res.threshold)
        self.assertLessEqual(res.upper_confidence_bound, 0.05)

        # RPS Conformal Prediction -> guaranteed contiguous intervals + >= 1 - alpha coverage
        cal_probs = []
        cal_gold = []
        for _ in range(400):
            y = int(rng.integers(0, 6))
            z = -2.0 * ((y + rng.normal(0.0, 0.6) - np.arange(6)) ** 2)
            cal_probs.append(softmax_np(z).tolist())
            cal_gold.append(y)

        cp = RPSConformalOrdinalPredictor(alpha=0.10)
        cp.fit(cal_probs[:250], cal_gold[:250])
        hits = 0
        for p, y in zip(cal_probs[250:], cal_gold[250:]):
            interval = cp.predict_interval(p)
            # Contiguous interval check
            self.assertEqual(interval, list(range(interval[0], interval[-1] + 1)))
            if y in interval:
                hits += 1
        self.assertGreaterEqual(hits / 150.0, 0.85)

    def test_gate0_forensics_runner_and_unsloth_score_fix(self) -> None:
        rng = np.random.default_rng(99)
        N_fin, K_fin = 100, 20
        fin_gold = rng.integers(0, K_fin, size=N_fin)
        base_z = rng.normal(0.0, 0.6, size=(N_fin, K_fin))
        base_z[np.arange(N_fin), fin_gold] += 2.2
        probs_by_shift = {s: softmax_np(base_z + rng.normal(0.0, 0.1, size=base_z.shape), axis=-1) for s in (0, 5, 10, 15)}

        cefr_gold = rng.integers(0, 6, size=120)
        cefr_z = -1.2 * ((cefr_gold[:, None] - np.arange(6)[None, :]) ** 2) + np.array([0.4, -2.0, 0.5, 0.5, -2.0, 0.4])
        cf_z = np.array([0.4, -2.0, 0.5, 0.5, -2.0, 0.4])

        dev_z = [cefr_z[i].tolist() for i in range(60)]
        dev_y = [np.eye(6)[cefr_gold[i]].tolist() for i in range(60)]
        eval_z = [cefr_z[i].tolist() for i in range(60, 120)]
        eval_y = [np.eye(6)[cefr_gold[i]].tolist() for i in range(60, 120)]

        with tempfile.TemporaryDirectory() as tmp:
            rep = run_gate0_forensics(
                finance_canonical_probs_by_shift=probs_by_shift,
                finance_gold_indices=fin_gold,
                cefr_logits=cefr_z,
                cefr_gold_indices=cefr_gold,
                cefr_content_free_logits=cf_z,
                dev_logits=dev_z,
                dev_targets=dev_y,
                dev_q_types=[TYPE_SCORE] * 60,
                eval_logits=eval_z,
                eval_targets=eval_y,
                eval_q_types=[TYPE_SCORE] * 60,
                out_dir=Path(tmp),
            )
            self.assertTrue((Path(tmp) / "gate0_forensics_report.json").exists())
            self.assertTrue((Path(tmp) / "gate0_logits_cache.npz").exists())
            self.assertIn("1-5", rep["probe1_finance_cyclic"]["physical_slot_bucket_recall"])
            self.assertEqual(len(rep["probe2_cefr_debiasing"]["raw"]["confusion_matrix"]), 6)

        # Unsloth compatibility regression check: score MUST emit type="score" & level_probabilities
        resp_score = format_typed_decision_response("score", [0.05, 0.15, 0.60, 0.20], ["A1", "A2", "B1", "B2"], question_id="q_cefr")
        self.assertEqual(resp_score["type"], "score")
        self.assertEqual(resp_score["level_index"], 2)
        self.assertEqual(resp_score["level_label"], "B1")
        self.assertIn("level_probabilities", resp_score)
        self.assertNotIn("selected_option", resp_score)

        # S_sentinel formula exactness
        self.assertAlmostEqual(compute_s_sentinel(0.80, 0.50, 0.20), 0.25 * 0.80 + 0.35 * 0.50 + 0.40 * 0.20, places=9)

    def test_distill_blend_cot_budget_and_k_gt_20_chunking(self) -> None:
        # CoT-SC budget catches realistic 250k x 8 x 192 = 384M tokens -> ~8.89h @ 12k tok/s
        est = estimate_cot_sc_budget(250_000, rollouts_per_row=8, avg_output_tokens=192, aggregate_tok_per_sec=12_000.0, target_max_hours=3.0)
        self.assertEqual(est.total_output_tokens, 384_000_000)
        self.assertGreater(est.estimated_hours, 8.0)
        self.assertIn("Exceeds", est.recommendation)

        # Geometric multi-teacher pooling
        p_e = np.array([[0.80, 0.15, 0.05]])
        p_d = np.array([[0.10, 0.80, 0.10]])
        blended = blend_multi_teacher_probs_np(p_e, p_d, w_decoder=0.55, blend_mode="log_linear")
        self.assertAlmostEqual(float(blended.sum()), 1.0, places=6)
        self.assertGreater(float(blended[0, 1]), float(blended[0, 0]))

        # K > 20 anchor-bridged chunking reconstructs exact probability vector across 35 options
        true_logits = np.linspace(-2.0, 2.5, 35)
        true_probs = softmax_np(true_logits)

        class _StubClient(MultiTeacherScorerClient):
            def _score_small_menu_logits(self, state, instructions, options):
                # Map option labels "opt_i" back to true_logits[i] + arbitrary chunk offset
                idxs = [int(o.split("_")[1]) for o in options]
                return true_logits[idxs] - 3.7

        client = _StubClient(AtlasTeacherConfig(max_single_pass_options=12))
        est_probs = client.score_option_logprobs("s", "q", [f"opt_{i}" for i in range(35)])
        np.testing.assert_allclose(est_probs, true_probs, atol=1e-5)

    def test_six_param_calibrator_holds_slope_zero_on_tiny_split(self) -> None:
        rng = np.random.default_rng(17)
        logits_list = []
        targets_list = []
        q_types = []
        # 18 score rows with spread in K (4..8) < min_slope_samples=50 -> slope b_1 must stay 0.0
        for idx in range(18):
            k = 4 + (idx % 5)
            z_true = rng.normal(0.0, 1.5, size=k)
            logits_list.append((z_true * 0.7).tolist())
            targets_list.append(softmax_np(z_true).tolist())
            q_types.append(TYPE_SCORE)

        cal = LogCardinalityTemperatureCalibrator()
        cal.fit(logits_list, targets_list, q_types, max_iter=100)
        self.assertEqual(float(cal.b[TYPE_SCORE]), 0.0)
        self.assertLess(float(cal.a[TYPE_SCORE]), 0.0)


if __name__ == "__main__":
    unittest.main()
