"""Unit tests for the sealed multi-image cross-reference box grounding benchmark."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from testforge.eval.multi_image_box_bench import (
    compute_box_iou,
    generate_multi_image_box_suite,
    point_in_box,
    score_multi_image_box_predictions,
)


class MultiImageBoxBenchTests(unittest.TestCase):
    def test_generate_and_score_perfect_and_distractor_predictions(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            cases = generate_multi_image_box_suite(td, n_present=12, n_absent=4, seed=77, split="unit")
            self.assertEqual(len(cases), 16)
            for c in cases:
                self.assertTrue(Path(c.scene_path).is_file())
                self.assertTrue(Path(c.exemplar_path).is_file())
                if c.present:
                    assert c.gt_box is not None
                    self.assertEqual(len(c.gt_box), 4)
                    self.assertLess(c.gt_box[0], c.gt_box[2])
                    self.assertLess(c.gt_box[1], c.gt_box[3])
                    self.assertGreaterEqual(len(c.distractor_boxes), 3)
                else:
                    self.assertIsNone(c.gt_box)

            # Oracle predictions -> 1.0 Acc@50, 0.0 absent FP rate, 0.0 conf_mae
            oracle = {
                c.case_id: ({"box": c.gt_box, "confidence": 1.0} if c.present else {"box": [0, 0, 0.1, 0.1], "confidence": 0.05})
                for c in cases
            }
            sc_oracle = score_multi_image_box_predictions([c.to_dict() for c in cases], oracle)
            self.assertEqual(sc_oracle["n_present"], 12)
            self.assertEqual(sc_oracle["n_absent"], 4)
            self.assertEqual(sc_oracle["acc50"], 1.0)
            self.assertEqual(sc_oracle["acc75"], 1.0)
            self.assertEqual(sc_oracle["point_acc"], 1.0)
            self.assertEqual(sc_oracle["distractor_confusion_rate"], 0.0)
            self.assertEqual(sc_oracle["absent_fp_rate"], 0.0)
            self.assertEqual(sc_oracle["conf_mae"], 0.0)

            # Distractor predictions -> 0.0 Acc@50, 1.0 distractor_confusion_rate
            bad = {
                c.case_id: ({"box": c.distractor_boxes[0], "confidence": 0.9} if c.present else {"box": [0, 0, 0.1, 0.1], "confidence": 0.9})
                for c in cases
            }
            sc_bad = score_multi_image_box_predictions([c.to_dict() for c in cases], bad)
            self.assertEqual(sc_bad["acc50"], 0.0)
            self.assertEqual(sc_bad["distractor_confusion_rate"], 1.0)
            self.assertEqual(sc_bad["absent_fp_rate"], 1.0)

    def test_iou_and_point_in_box(self) -> None:
        self.assertAlmostEqual(compute_box_iou([0.0, 0.0, 0.5, 0.5], [0.0, 0.0, 0.5, 0.5]), 1.0)
        self.assertAlmostEqual(compute_box_iou([0.0, 0.0, 0.5, 0.5], [0.5, 0.5, 1.0, 1.0]), 0.0)
        self.assertTrue(point_in_box([0.1, 0.1, 0.3, 0.3], [0.0, 0.0, 0.5, 0.5]))
        self.assertFalse(point_in_box([0.6, 0.6, 0.9, 0.9], [0.0, 0.0, 0.5, 0.5]))


if __name__ == "__main__":
    unittest.main()
