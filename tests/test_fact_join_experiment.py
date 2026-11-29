"""Unit tests for Experiment #1: resolved facts vs retrieved passages (`orders=1`)."""

from __future__ import annotations

import json
import unittest

from testforge.eval.fact_join_experiment import (
    build_fact_join_cases,
    resolve_prose_evidence,
    resolve_structured_state,
    run_fact_join_experiment,
)


class TestFactJoinExperiment(unittest.TestCase):
    def test_case_generation_and_joiners(self) -> None:
        cases = build_fact_join_cases()
        self.assertEqual(len(cases), 112)

        by_fam: dict[str, dict[str, dict]] = {}
        for c in cases:
            by_fam.setdefault(c["family_id"], {})[c["variant"]] = c
            raw_len = len(json.dumps(c["retrieved_state"]))
            res_state = c["resolved_state"]
            res_len = len(res_state) if isinstance(res_state, str) else len(json.dumps(res_state))
            self.assertLess(res_len, raw_len, f"{c['id']} resolved state should be smaller than raw")
            if c["track"] == "structured_multihop" and res_state["evidence_status"] == "resolved_ok":
                self.assertNotIn("prior_events_superseded", res_state)
                self.assertNotIn("conflicts", res_state)
                self.assertNotIn("missing_keys", res_state)

        self.assertEqual(len(by_fam), 32)
        for fid, fdict in by_fam.items():
            self.assertEqual(fdict["base"]["gold"], fdict["shuffled"]["gold"], fid)
            self.assertNotEqual(fdict["base"]["gold"], fdict["flipped"]["gold"], fid)
            if fid.startswith("struct_"):
                mc = fdict["missing_or_conflict"]
                self.assertIn(mc["resolved_state"]["evidence_status"], ("missing_evidence", "conflict_detected"))
                self.assertIn("escalate", mc["gold"])

    def test_resolve_prose_preserves_negations_and_chronology(self) -> None:
        raw = {
            "entity_id": "ORD-123",
            "retrieved_chunks": [
                {"chunk_id": "d1", "ts": "2026-11-10", "text": "Order #ORD-999 was lost."},
                {"chunk_id": "c2", "ts": "2026-11-20", "text": "Order #ORD-123 was NOT lost; delivered."},
                {"chunk_id": "c1", "ts": "2026-11-01", "text": "Order #ORD-123 needs replacement if lost."},
            ],
        }
        res = resolve_prose_evidence(raw)
        self.assertIsInstance(res, str)
        self.assertIn("[2026-11-01 | c1]", res)
        self.assertIn("[2026-11-20 | c2]", res)
        self.assertLess(res.index("c1"), res.index("c2"))
        self.assertIn("NOT lost", res)
        self.assertNotIn("ORD-999", res)
        self.assertNotIn("FLAG:", res)

        missing = resolve_prose_evidence({"entity_id": "ORD-777", "retrieved_chunks": []})
        self.assertIn("FLAG: MISSING_EVIDENCE", missing)

    def test_run_fact_join_experiment_metrics(self) -> None:
        cases = build_fact_join_cases()

        def _mock_predict(requests: list[dict]) -> tuple[list[dict], float]:
            out = []
            for idx, req in enumerate(requests):
                c = cases[idx]
                st = req["state"]
                is_resolved = isinstance(st, str) or (isinstance(st, dict) and "resolved_entity" in st)
                if is_resolved:
                    pred = c["gold"]
                else:
                    if c["variant"] in ("shuffled", "missing_or_conflict"):
                        pred = next(k for k in c["options"] if k != c["gold"])
                    else:
                        pred = c["gold"]
                out.append(
                    {
                        "type": "choice",
                        "choice": pred,
                        "probabilities": {pred: 0.9},
                        "input_tokens": 80 if is_resolved else 420,
                    }
                )
            return out, 100.0

        report = run_fact_join_experiment(_mock_predict, cases=cases)
        self.assertEqual(report["orders"], 1)
        self.assertEqual(report["resolved_facts"]["overall_accuracy"], 1.0)
        self.assertLess(report["retrieved_passages"]["overall_accuracy"], 1.0)
        self.assertGreater(report["delta_overall_accuracy"], 0.0)
        self.assertGreater(report["token_reduction_ratio"], 0.7)
        self.assertEqual(report["remaining_failures_after_join"], [])


if __name__ == "__main__":
    unittest.main()
