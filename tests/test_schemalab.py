"""End-to-end tests for SchemaLab: vectorized novelty gate, concurrent Rao-Blackwell marginalization, CF & flywheel."""

from __future__ import annotations

import unittest

from testforge.core.types import DecisionQuestion, OptionSpec
from testforge.schemalab.engine import run_smoke_test
from testforge.schemalab.novelty import SchemaNoveltyGate


class TestSchemaLab(unittest.TestCase):
    def test_vectorized_novelty_gate_rejects_near_duplicates_and_accepts_diverse(self) -> None:
        gate = SchemaNoveltyGate(max_cosine=0.80)
        q1 = [
            DecisionQuestion(
                qid="q0",
                kind="choice",
                prompt="Which Kubernetes remediation workflow should handle this OOMKilled container crash?",
                options=[
                    OptionSpec("a", "scale_memory", "Increase pod memory limit."),
                    OptionSpec("b", "rollback", "Rollback faulty deployment revision."),
                ],
                target_probs=[0.5, 0.5],
            )
        ]
        q1_near = [
            DecisionQuestion(
                qid="q0",
                kind="choice",
                prompt="Which Kubernetes remediation workflow should handle this OOMKilled container crash now?",
                options=[
                    OptionSpec("a", "scale_memory", "Increase pod memory limit."),
                    OptionSpec("b", "rollback", "Rollback faulty deployment revision."),
                ],
                target_probs=[0.5, 0.5],
            )
        ]
        q2_diverse = [
            DecisionQuestion(
                qid="q0",
                kind="score",
                prompt="Rate AML structuring risk for multi-tranche cross-border wire transfers.",
                options=[
                    OptionSpec("s0", "Low", "Normal treasury activity."),
                    OptionSpec("s1", "High", "File suspicious activity report."),
                ],
                target_probs=[0.5, 0.5],
            )
        ]
        ok1, _ = gate.check_and_register(q1)
        ok_dup, sim_dup = gate.check_and_register(q1_near)
        ok2, sim2 = gate.check_and_register(q2_diverse)

        self.assertTrue(ok1)
        self.assertFalse(ok_dup)
        self.assertGreaterEqual(sim_dup, 0.80)
        self.assertTrue(ok2)
        self.assertLess(sim2, 0.80)
        self.assertEqual(gate.size, 2)

    def test_schemalab_end_to_end_smoke_test(self) -> None:
        res = run_smoke_test()
        self.assertEqual(res["stats"]["firewall_rejected"], 1)
        self.assertEqual(res["stats"]["novelty_rejected"], 1)
        self.assertEqual(res["stats"]["families_built"], 3)
        self.assertGreater(res["mean_ambiguous_entropy"], res["mean_seed_entropy"])
        self.assertEqual(res["mined_failures"], 3)
        self.assertEqual(res["repairs_built"], 6)


if __name__ == "__main__":
    unittest.main()
