"""Unit tests for the Bekko dataset adapter (`parse_bekko_case_rows`)."""

from __future__ import annotations

import json
import unittest

from testforge.data.bekko_adapter import parse_bekko_case_rows
from testforge.training.train_from_scratch import parse_tern_parquet_row


class TestBekkoAdapter(unittest.TestCase):
    def test_aligns_permuted_option_ids_preserves_score_values_and_single_state_parse(self) -> None:
        case = {
            "input": {
                "state_json": json.dumps({"premise": "The contract was signed Monday.", "hypothesis": "It was signed Tuesday."}),
                "decisions": [
                    {
                        "id": "entails",
                        "kind": "judgment",
                        "type": "noul",
                        "instructions_json": json.dumps("Does the story support the stated temporal relation?"),
                        "system_prompt": "",
                        "criteria": [
                            {"id": "false", "description_json": json.dumps("Unsupported; does not establish opposite."), "value": None},
                            {"id": "true", "description_json": json.dumps("Supports the relation."), "value": None},
                        ],
                        "documents": [],
                        "scoring": None,
                    },
                    {
                        "id": "severity",
                        "kind": "judgment",
                        "type": "score",
                        "instructions_json": json.dumps("Rate conflict severity."),
                        "system_prompt": "",
                        "criteria": [
                            {"id": "low", "description_json": json.dumps("Minor"), "value": 0.0},
                            {"id": "mid", "description_json": json.dumps("Moderate"), "value": 0.5},
                            {"id": "high", "description_json": json.dumps("Direct"), "value": 1.0},
                        ],
                        "documents": [],
                        "scoring": None,
                    },
                ],
            },
            "targets": [
                # Permuted order (`high`, `low`, `mid`) and `severity` placed first!
                {
                    "decision_id": "severity",
                    "kind": "judgment_distribution",
                    "annotation_kind": "soft_distribution",
                    "ids": ["high", "low", "mid"],
                    "probabilities": [0.7, 0.1, 0.2],
                    "metadata_json": "{}",
                },
                {
                    "decision_id": "entails",
                    "kind": "judgment_distribution",
                    "annotation_kind": "hard_label",
                    "ids": ["true", "false"],
                    "probabilities": [0.0, 1.0],
                    "metadata_json": "{}",
                },
            ],
            "split": "train",
            "case_id": "tracie:case:0",
            "group_id": "tracie:grp:0",
            "language": "en",
            "input_hash": "abc123",
        }

        rows, quar = parse_bekko_case_rows(case, subset_name="tracie")
        self.assertEqual(quar, 0)
        self.assertEqual(len(rows), 1)
        row = rows[0]
        self.assertEqual(row["group_id"], "tracie:grp:0")
        self.assertEqual(row["input_hash"], "abc123")
        q_dict = json.loads(row["questions"])
        self.assertEqual(q_dict["severity"]["criteria_values"], {"low": 0.0, "mid": 0.5, "high": 1.0})

        admitted, t_quar = parse_tern_parquet_row(row, render_format="lean_start")
        self.assertEqual(t_quar, 0)
        self.assertEqual(len(admitted), 2)
        by_qid = {ex["question"].qid: ex for ex in admitted}
        self.assertEqual(by_qid["entails"]["question"].target_probs, [1.0, 0.0])  # false=1.0, true=0.0
        self.assertAlmostEqual(sum(by_qid["severity"]["question"].target_probs), 1.0, places=6)
        self.assertAlmostEqual(by_qid["severity"]["question"].target_probs[0], 0.1, places=6)  # low
        self.assertAlmostEqual(by_qid["severity"]["question"].target_probs[1], 0.2, places=6)  # mid
        self.assertAlmostEqual(by_qid["severity"]["question"].target_probs[2], 0.7, places=6)  # high

    def test_quarantines_zero_mass_missing_id_and_bad_json(self) -> None:
        bad_prob = {
            "input": {
                "state_json": json.dumps({"premise": "p", "hypothesis": "h"}),
                "decisions": [
                    {
                        "id": "d1",
                        "type": "choice",
                        "instructions_json": json.dumps("q"),
                        "criteria": [
                            {"id": "a", "description_json": json.dumps("A"), "value": None},
                            {"id": "b", "description_json": json.dumps("B"), "value": None},
                        ],
                    }
                ],
            },
            "targets": [
                {"decision_id": "d1", "ids": ["a", "b"], "probabilities": [0.0, 0.0]},
            ],
            "case_id": "bad:0",
            "group_id": "bad:g0",
            "input_hash": "h0",
        }
        rows, quar = parse_bekko_case_rows(bad_prob, subset_name="defeasible_nli")
        self.assertEqual(rows, [])
        self.assertEqual(quar, 1)

        mismatch = {
            **bad_prob,
            "targets": [{"decision_id": "d1", "ids": ["a", "wrong"], "probabilities": [0.4, 0.6]}],
        }
        rows2, quar2 = parse_bekko_case_rows(mismatch, subset_name="defeasible_nli")
        self.assertEqual(rows2, [])
        self.assertEqual(quar2, 1)


if __name__ == "__main__":
    unittest.main()
