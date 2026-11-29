"""Unit tests for domain-disjoint `evidence_conflict_pack`."""

from __future__ import annotations

import json
import unittest
from collections import Counter

from testforge.eval.fact_join_experiment import build_fact_join_cases
from testforge.flywheel.evidence_conflict_pack import (
    DOMAIN_SPECS,
    EVIDENCE_CONFLICT_DOMAINS,
    generate_evidence_conflict_train_pack,
)


class TestEvidenceConflictPack(unittest.TestCase):
    def test_strict_domain_disjointness_from_exp1(self) -> None:
        exp1_cases = build_fact_join_cases()
        exp1_domains = {str(c["id"]).split("_")[1] for c in exp1_cases if str(c["id"]).startswith("struct_")}
        # Experiment #1 uses: shipment(_fulfillment), invoice(_billing), iam(_access), device(_calibration)
        self.assertEqual(exp1_domains, {"shipment", "invoice", "iam", "device"})
        for dom in EVIDENCE_CONFLICT_DOMAINS:
            self.assertNotIn(dom, {"shipment_fulfillment", "invoice_billing", "iam_access", "device_calibration"})
            self.assertNotIn(dom.split("_")[0], exp1_domains)

    def test_counts_balance_schema_and_position_invariance(self) -> None:
        rows = generate_evidence_conflict_train_pack()
        self.assertEqual(len(rows), 2400)

        by_mod = Counter(r["modality"] for r in rows)
        self.assertEqual(by_mod, {"structured": 1800, "prose": 600})

        by_var = Counter(r["variant"] for r in rows)
        self.assertEqual(
            by_var,
            {"resolved_a": 600, "resolved_b": 600, "missing_evidence": 600, "conflict_detected": 600},
        )

        esc_positions = Counter()
        escalate_keys = {s.action_escalate for s in DOMAIN_SPECS}
        for row in rows:
            q = json.loads(row["questions"])["q"]
            g = json.loads(row["gold"])["q"]
            self.assertEqual(q["type"], "choice")
            self.assertEqual(g["choice"], row["gold_choice"])
            self.assertAlmostEqual(sum(g["probabilities"].values()), 1.0)
            keys = list(q["criteria"].keys())
            self.assertEqual(len(keys), 3)
            if row["gold_choice"] in escalate_keys:
                esc_positions[keys.index(row["gold_choice"])] += 1

        # All 3 option positions appear roughly equally (~400 each across 1200 escalate rows)
        for pos in (0, 1, 2):
            self.assertGreater(esc_positions[pos], 340)

    def test_reproducibility(self) -> None:
        a = generate_evidence_conflict_train_pack(seed=1234)
        b = generate_evidence_conflict_train_pack(seed=1234)
        self.assertEqual(a, b)


if __name__ == "__main__":
    unittest.main()
