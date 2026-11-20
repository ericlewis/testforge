"""Tests for canonical IR, W-Clip, RPS properness vs. improper Expected-L1, and compact rendering."""

from __future__ import annotations

import math
import unittest

import numpy as np

from testforge.core.rendering import render_option_compact, truncate_state_head_tail
from testforge.core.types import (
    DecisionConfig,
    OptionSpec,
    apply_wclip_np,
    rps_score,
)
from testforge.training.losses import exact_rps_np


class TestCoreAndWClip(unittest.TestCase):
    def test_canonical_wclip_exact_math_and_neighbor_odds(self) -> None:
        # Row 0: Hard gold y=2, teacher confidently wrong k*=0 (0.80 vs 0.05)
        # delta = min(0.50 * 0.80, 0.70 * (0.80 - 0.05)) = min(0.40, 0.525) = 0.40
        p_t = [0.80, 0.06, 0.05, 0.05, 0.04]
        y_hard = [0.0, 0.0, 1.0, 0.0, 0.0]
        p_clip, triggered, delta = apply_wclip_np(p_t, gold_probs=y_hard, eta=0.50, margin_scale=0.70)
        self.assertTrue(triggered)
        self.assertAlmostEqual(delta, 0.40, places=6)
        expected = [0.40, 0.06, 0.45, 0.05, 0.04]
        for a, b in zip(p_clip, expected):
            self.assertAlmostEqual(a, b, places=6)
        # Non-involved neighbor odds p(1)/p(4) == 1.50 must remain untouched
        self.assertAlmostEqual(p_clip[1] / p_clip[4], p_t[1] / p_t[4], places=6)

    def test_wclip_skips_correct_teacher_and_soft_targets(self) -> None:
        # Correct hard teacher
        p_correct = [0.10, 0.08, 0.70, 0.07, 0.05]
        y_hard = [0.0, 0.0, 1.0, 0.0, 0.0]
        out1, trig1, _ = apply_wclip_np(p_correct, gold_probs=y_hard)
        self.assertFalse(trig1)
        self.assertEqual(out1, p_correct)

        # Genuine soft target (H(y) > 0) where argmax disagrees -> MUST NOT clip
        p_t = [0.55, 0.30, 0.10, 0.03, 0.02]
        y_soft = [0.35, 0.50, 0.10, 0.03, 0.02]
        out2, trig2, _ = apply_wclip_np(p_t, gold_probs=y_soft)
        self.assertFalse(trig2)
        for a, b in zip(out2, p_t):
            self.assertAlmostEqual(a, b, places=6)

    def test_rps_strict_properness_vs_improper_expected_l1_on_cefr(self) -> None:
        y_ambig = np.array([0.0, 0.10, 0.40, 0.40, 0.10, 0.0], dtype=np.float64)
        p_honest = y_ambig.copy()
        p_collapse = np.array([0.0, 0.0, 1.0, 0.0, 0.0, 0.0], dtype=np.float64)

        # Exact RPS: honest == 0.00000 < collapse == 0.05400
        self.assertAlmostEqual(rps_score(p_honest.tolist(), y_ambig.tolist()), 0.0, places=7)
        self.assertAlmostEqual(rps_score(p_collapse.tolist(), y_ambig.tolist()), 0.054, places=7)
        batch_rps = exact_rps_np(
            np.stack([p_honest, p_collapse]),
            np.stack([y_ambig, y_ambig]),
            np.array([6, 6]),
        )
        self.assertAlmostEqual(float(batch_rps[0]), 0.0, places=7)
        self.assertAlmostEqual(float(batch_rps[1]), 0.054, places=7)

        # Improper Expected-L1 rewards median collapse: 0.140 < 0.172
        dist = np.abs(np.arange(6)[:, None] - np.arange(6)[None, :]) / 5.0
        exp_l1_honest = float(p_honest @ dist @ y_ambig)
        exp_l1_collapse = float(p_collapse @ dist @ y_ambig)
        self.assertAlmostEqual(exp_l1_honest, 0.172, places=6)
        self.assertAlmostEqual(exp_l1_collapse, 0.140, places=6)
        self.assertLess(exp_l1_collapse, exp_l1_honest)

    def test_compact_rendering_and_head_tail_truncation(self) -> None:
        opt = OptionSpec(id="esc", label="Escalate", description="Requires CFO review")
        self.assertEqual(render_option_compact(opt, "choice", 0), "Escalate: Requires CFO review")
        self.assertEqual(render_option_compact(opt, "choice", 0, drop_label_name=True), "Requires CFO review")
        self.assertEqual(render_option_compact(opt, "score", 2), "Level 2 (Escalate): Requires CFO review")
        self.assertEqual(render_option_compact(opt, "score", 2, bare_code="B1"), "B1")

        toks = list(range(100))
        trimmed = truncate_state_head_tail(toks, max_state_tokens=20, head_frac=0.65)
        self.assertEqual(len(trimmed), 20)
        self.assertEqual(trimmed[:13], list(range(13)))
        self.assertEqual(trimmed[-7:], list(range(93, 100)))

    def test_decision_config_roundtrip(self) -> None:
        cfg = DecisionConfig(backbone_id="dmis-lab/UltraBERT-150M", sequence="tree", head_width=384)
        cfg2 = DecisionConfig.from_dict(cfg.to_dict())
        self.assertEqual(cfg, cfg2)

    def test_tern_parquet_parser_and_zero_mass_quarantine(self) -> None:
        import json as _json
        from testforge.training.train_from_scratch import parse_tern_parquet_row

        # Choice + Score + Noul valid parsing
        row_ok = {
            "id": "r1",
            "source_family": "demo_fam",
            "state": _json.dumps({"claim": "Water boils at 100C at 1 atm."}),
            "questions": _json.dumps(
                {
                    "verdict": {"type": "noul", "instructions": "Is the claim true?", "criteria": {"false": "No", "true": "Yes"}},
                    "rating": {"type": "score", "instructions": "Confidence?", "criteria": ["Low", "Med", "High"]},
                    "topic": {"type": "choice", "instructions": "Field?", "criteria": {"chem": "Chemistry", "hist": "History"}},
                }
            ),
            "gold": _json.dumps(
                {
                    "verdict": {"probabilities": {"false": 0.05, "true": 0.95}},
                    "rating": {"probabilities": {"0": 0.1, "1": 0.2, "2": 0.7}},
                    "topic": {"probabilities": {"chem": 1.0, "hist": 0.0}},
                }
            ),
        }
        adm, q_cnt = parse_tern_parquet_row(row_ok)
        self.assertEqual(len(adm), 3)
        self.assertEqual(q_cnt, 0)
        self.assertAlmostEqual(adm[0]["question"].target_probs[1], 0.95, places=6)  # true == index 1
        self.assertEqual(adm[1]["question"].kind, "score")
        self.assertEqual(adm[2]["question"].options[0].id, "chem")

        # Zero-mass gold row MUST be quarantined (never fabricated uniform!)
        row_zero = {
            "id": "r_bad",
            "source_family": "demo_fam",
            "state": _json.dumps({"input": "Corrupt"}),
            "questions": _json.dumps({"q0": {"type": "choice", "instructions": "Pick", "criteria": {"a": "A", "b": "B"}}}),
            "gold": _json.dumps({"q0": {"probabilities": {"a": 0.0, "b": 0.0}}}),
        }
        adm_bad, q_bad = parse_tern_parquet_row(row_zero)
        self.assertEqual(adm_bad, [])
        self.assertEqual(q_bad, 1)


if __name__ == "__main__":
    unittest.main()
