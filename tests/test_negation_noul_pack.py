"""Unit tests for morphological-negation & interrogative `noul` pack & evaluator."""

from __future__ import annotations

import json
import unittest
from collections import Counter

from testforge.flywheel.negation_noul_pack import (
    DEFAULT_NOUL_CRITERIA,
    EVAL_ANCHOR_NEGATION_SPECS,
    EVAL_HELDOUT_NEGATION_SPECS,
    FRAME_ORDER,
    TRAIN_NEGATION_SPECS,
    evaluate_negation_noul_suite,
    generate_negation_noul_eval_suite,
    generate_negation_noul_train_pack,
)
from testforge.training.train_from_scratch import parse_tern_parquet_row


class TestNegationNoulPack(unittest.TestCase):
    def test_lexicons_disjoint_and_family_disjointness(self) -> None:
        train_pairs = {s.pair_id for s in TRAIN_NEGATION_SPECS}
        heldout_pairs = {s.pair_id for s in EVAL_HELDOUT_NEGATION_SPECS}
        self.assertEqual(len(train_pairs), len(TRAIN_NEGATION_SPECS))
        self.assertEqual(len(heldout_pairs), len(EVAL_HELDOUT_NEGATION_SPECS))
        self.assertGreaterEqual(len(TRAIN_NEGATION_SPECS), 20)
        self.assertGreaterEqual(len(EVAL_HELDOUT_NEGATION_SPECS), 10)
        self.assertEqual(train_pairs & heldout_pairs, set())

        train_adjs = {s.pos_adj for s in TRAIN_NEGATION_SPECS} | {s.neg_adj for s in TRAIN_NEGATION_SPECS}
        heldout_adjs = {s.pos_adj for s in EVAL_HELDOUT_NEGATION_SPECS} | {
            s.neg_adj for s in EVAL_HELDOUT_NEGATION_SPECS
        }
        self.assertEqual(train_adjs & heldout_adjs, set())

        train_rows = generate_negation_noul_train_pack(n_families_per_spec=2, seed=101)
        eval_rows = generate_negation_noul_eval_suite(n_families_per_spec=2, seed=202)
        train_fams = {r["family_id"] for r in train_rows}
        eval_fams = {r["family_id"] for r in eval_rows}
        self.assertEqual(train_fams & eval_fams, set())

    def test_schema_cleanliness_and_strict_50_50_balance(self) -> None:
        train_rows = generate_negation_noul_train_pack(n_families_per_spec=4, seed=7101)
        eval_rows = generate_negation_noul_eval_suite(n_families_per_spec=2, seed=7909)

        self.assertEqual(len(train_rows), len(TRAIN_NEGATION_SPECS) * 4 * 10)
        self.assertEqual(
            len(eval_rows),
            (len(EVAL_ANCHOR_NEGATION_SPECS) + len(EVAL_HELDOUT_NEGATION_SPECS)) * 2 * 10,
        )

        for tag, rows in (("train", train_rows), ("eval", eval_rows)):
            by_frame: dict[str, Counter[bool]] = {f: Counter() for f in FRAME_ORDER}
            by_pair: dict[str, Counter[bool]] = {}
            by_fmt: dict[str, Counter[bool]] = {"prose": Counter(), "json": Counter()}
            overall = Counter()

            for r in rows:
                admitted, q_cnt = parse_tern_parquet_row(r, render_format="lean_start")
                self.assertEqual(q_cnt, 0, f"{tag} quarantined {r['id']}")
                self.assertEqual(len(admitted), 1, f"{tag} bad admitted len {r['id']}")

                gd = json.loads(r["gold"])["q"]
                qd = json.loads(r["questions"])["q"]
                if tag == "eval":
                    self.assertEqual(qd["criteria"], DEFAULT_NOUL_CRITERIA)

                is_true = float(gd["noul"]) >= 0.5
                overall[is_true] += 1
                by_frame[r["frame"]][is_true] += 1
                by_pair.setdefault(r["pair_id"], Counter())[is_true] += 1
                by_fmt[r["state_format"]][is_true] += 1

            self.assertEqual(overall[True], overall[False], f"{tag} overall imbalance: {overall}")
            for frame, cnt in by_frame.items():
                self.assertEqual(cnt[True], cnt[False], f"{tag} frame {frame} imbalance: {cnt}")
            for pid, cnt in by_pair.items():
                self.assertEqual(cnt[True], cnt[False], f"{tag} pair {pid} imbalance: {cnt}")
            for fmt, cnt in by_fmt.items():
                self.assertGreater(cnt[True], 0, f"{tag} fmt {fmt} empty")
                self.assertEqual(cnt[True], cnt[False], f"{tag} fmt {fmt} imbalance: {cnt}")

    def test_reproducibility(self) -> None:
        a = generate_negation_noul_train_pack(n_families_per_spec=2, seed=55)
        b = generate_negation_noul_train_pack(n_families_per_spec=2, seed=55)
        self.assertEqual(a, b)

    def test_evaluator_oracle_and_negated_interrogative_failure_detection(self) -> None:
        eval_rows = generate_negation_noul_eval_suite(n_families_per_spec=1, seed=7909)

        def _oracle_scorer(requests: list[dict]) -> list[dict]:
            out = []
            for r in eval_rows:
                is_true = float(json.loads(r["gold"])["q"]["noul"]) >= 0.5
                out.append(
                    {
                        "type": "noul",
                        "value": is_true,
                        "probabilities": {"true": 1.0 if is_true else 0.0, "false": 0.0 if is_true else 1.0},
                    }
                )
            self.assertEqual(len(out), len(requests))
            return out

        perfect = evaluate_negation_noul_suite(eval_rows, _oracle_scorer)
        self.assertEqual(perfect["overall_accuracy"], 1.0)
        self.assertEqual(perfect["overall_brier"], 0.0)
        self.assertEqual(perfect["decl_vs_interrog_neg_consistency"], 1.0)
        self.assertEqual(perfect["state_flip_sensitivity"], 1.0)
        self.assertEqual(perfect["family_exact_match"], 1.0)
        self.assertEqual(perfect["by_split"]["anchor"]["accuracy"], 1.0)
        self.assertEqual(perfect["by_split"]["heldout_transfer"]["accuracy"], 1.0)

        def _interrog_neg_pos_bug_scorer(requests: list[dict]) -> list[dict]:
            out = []
            for r in eval_rows:
                is_true = float(json.loads(r["gold"])["q"]["noul"]) >= 0.5
                # Fails ONLY on interrog_neg_morph when factual state is positive (predicts True instead of False)
                pred = True if (r["frame"] == "interrog_neg_morph" and r["state_polarity"] == "pos") else is_true
                p_t = 0.72 if pred else 0.12
                out.append({"type": "noul", "value": pred, "probabilities": {"true": p_t, "false": 1.0 - p_t}})
            return out

        buggy = evaluate_negation_noul_suite(eval_rows, _interrog_neg_pos_bug_scorer)
        self.assertAlmostEqual(buggy["by_frame"]["decl_neg_morph"]["accuracy"], 1.0)
        self.assertAlmostEqual(buggy["by_frame"]["interrog_neg_morph"]["accuracy"], 0.5)
        self.assertAlmostEqual(buggy["decl_vs_interrog_neg_consistency"], 0.5)
        self.assertAlmostEqual(buggy["state_flip_sensitivity"], 0.8)
        self.assertEqual(buggy["family_exact_match"], 0.0)
        self.assertEqual(buggy["worst_pairs"][0]["interrog_neg_morph_accuracy"], 0.5)
        self.assertGreater(len(buggy["worst_pairs"][0]["failing_examples"]), 0)


if __name__ == "__main__":
    unittest.main()
