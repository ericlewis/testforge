"""Tests for type x option-count probability-quality evaluator."""

from __future__ import annotations

import math
import unittest

from testforge.eval.prob_quality import (
    format_prob_quality_markdown,
    option_count_bucket,
    summarize_probability_quality,
)


class ProbQualityTests(unittest.TestCase):
    def test_option_count_buckets(self) -> None:
        self.assertEqual(option_count_bucket(1), "2")
        self.assertEqual(option_count_bucket(2), "2")
        self.assertEqual(option_count_bucket(3), "3-5")
        self.assertEqual(option_count_bucket(5), "3-5")
        self.assertEqual(option_count_bucket(6), "6-10")
        self.assertEqual(option_count_bucket(10), "6-10")
        self.assertEqual(option_count_bucket(11), "11+")
        self.assertEqual(option_count_bucket(24), "11+")

    def test_same_winner_different_probability_mass(self) -> None:
        base = [
            {"kind": "choice", "probs": [0.70, 0.20, 0.10], "gold_index": 0},
            {"kind": "noul", "probs": [0.90, 0.10], "gold_probs": [1.0, 0.0]},
        ]
        shifted = [
            {"kind": "choice", "probs": [0.60, 0.25, 0.15], "gold_index": 0},
            {"kind": "noul", "probs": [0.90, 0.10], "gold_probs": [1.0, 0.0]},
        ]
        rep_a = summarize_probability_quality(base, ece_bins=10)
        rep_b = summarize_probability_quality(shifted, ece_bins=10)

        # Same winner (100% accuracy in both), yet P(gold) drops by 10pp on choice:3-5
        self.assertEqual(rep_a["overall"]["accuracy"], 1.0)
        self.assertEqual(rep_b["overall"]["accuracy"], 1.0)
        self.assertAlmostEqual(rep_a["by_kind_and_options"]["choice:3-5"]["mean_p_gold"], 0.70, places=6)
        self.assertAlmostEqual(rep_b["by_kind_and_options"]["choice:3-5"]["mean_p_gold"], 0.60, places=6)
        self.assertGreater(
            rep_b["by_kind_and_options"]["choice:3-5"]["soft_nll"],
            rep_a["by_kind_and_options"]["choice:3-5"]["soft_nll"],
        )
        self.assertGreater(
            rep_b["by_kind_and_options"]["choice:3-5"]["brier"],
            rep_a["by_kind_and_options"]["choice:3-5"]["brier"],
        )

    def test_exact_metrics_and_markdown(self) -> None:
        records = [
            {"kind": "score", "probs": [0.1, 0.8, 0.1], "gold_index": 1},
            {"kind": "choice", "probs": [0.05] * 10 + [0.50], "gold_index": 10},  # 11+ bucket
            {"kind": "choice", "probs": [0.5, 0.1, 0.1, 0.1, 0.1, 0.1], "gold_index": 1},  # 6-10 miss
        ]
        rep = summarize_probability_quality(records, ece_bins=5)
        self.assertEqual(rep["overall"]["n"], 3)
        self.assertAlmostEqual(rep["overall"]["accuracy"], 2.0 / 3.0, places=6)
        expected_nll = (-math.log(0.8) - math.log(0.50) - math.log(0.1)) / 3.0
        self.assertAlmostEqual(rep["overall"]["soft_nll"], expected_nll, places=5)
        self.assertIn("choice:11+", rep["by_kind_and_options"])
        self.assertIn("choice:6-10", rep["by_kind_and_options"])
        self.assertIn("score:3-5", rep["by_kind_and_options"])

        md = format_prob_quality_markdown(rep)
        self.assertIn("| choice:11+ | 1 | 1.0000 | 0.5000 |", md)
        self.assertIn("| overall | 3 |", md)
        self.assertIn("Modal Acc", md)

    def test_invalid_distributions_rejected_or_counted_before_normalization(self) -> None:
        # [NaN, 1.0] must NEVER silently normalize to [0.0, 1.0] and score as perfect!
        with self.assertRaises(ValueError):
            summarize_probability_quality([{"kind": "noul", "probs": [float("nan"), 1.0], "gold_index": 1}])
        with self.assertRaises(ValueError):
            summarize_probability_quality([{"kind": "choice", "probs": [-0.2, 1.2], "gold_index": 1}])
        with self.assertRaises(ValueError):
            summarize_probability_quality([{"kind": "choice", "probs": [float("inf"), 1.0], "gold_index": 1}])
        with self.assertRaises(ValueError):
            summarize_probability_quality([{"kind": "choice", "probs": [0.5, 0.5], "gold_probs": [float("nan"), 1.0]}])

        rep = summarize_probability_quality(
            [
                {"kind": "noul", "probs": [float("nan"), 1.0], "gold_index": 1},
                {"kind": "choice", "probs": [-0.1, 0.9], "gold_index": 1},
                {"kind": "choice", "probs": [0.0, 0.0], "gold_index": 0},
                {"kind": "choice", "probs": [0.8, 0.2], "gold_index": 0},
            ],
            on_invalid="count",
        )
        self.assertEqual(rep["invalid_records"], 3)
        self.assertEqual(rep["overall"]["n"], 1)
        self.assertAlmostEqual(rep["overall"]["accuracy"], 1.0, places=6)

    def test_soft_target_ece_exact_zero_and_modal_accuracy_labeled(self) -> None:
        exact_soft = [{"kind": "choice", "probs": [0.6, 0.4], "gold_probs": [0.6, 0.4]}]
        rep = summarize_probability_quality(exact_soft, ece_bins=10)
        self.assertEqual(rep["overall"]["ece"], 0.0)
        self.assertEqual(rep["overall"]["accuracy"], 1.0)
        self.assertEqual(rep["overall"]["modal_accuracy"], 1.0)

        miscal = [{"kind": "choice", "probs": [0.8, 0.2], "gold_probs": [0.6, 0.4]}]
        rep_m = summarize_probability_quality(miscal, ece_bins=10)
        self.assertAlmostEqual(rep_m["overall"]["ece"], 0.2, places=6)
        self.assertEqual(rep_m["overall"]["modal_accuracy"], 1.0)


if __name__ == "__main__":
    unittest.main()
