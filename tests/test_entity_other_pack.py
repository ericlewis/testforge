"""Unit tests for the Entity-Binding & Catch-All 'other' Anti-Sink flywheel pack."""

from __future__ import annotations

import json
import unittest

from testforge.flywheel.entity_other_pack import (
    COLS,
    HELDOUT_DEMO01_TAXONOMY,
    HELDOUT_ENTITY_DOMAINS,
    TRAIN_CATCHALL_TAXONOMIES,
    TRAIN_ENTITY_DOMAINS,
    build_entity_other_pack,
)


class EntityOtherPackTests(unittest.TestCase):
    def test_train_and_heldout_domains_are_strictly_disjoint(self) -> None:
        train_entity_wfs = {d.workflow for d in TRAIN_ENTITY_DOMAINS}
        heldout_entity_wfs = {d.workflow for d in HELDOUT_ENTITY_DOMAINS}
        self.assertTrue(train_entity_wfs.isdisjoint(heldout_entity_wfs))

        train_tax_wfs = {t.workflow for t in TRAIN_CATCHALL_TAXONOMIES}
        self.assertNotIn(HELDOUT_DEMO01_TAXONOMY.workflow, train_tax_wfs)

    def test_build_pack_schema_balance_and_demo01_coverage(self) -> None:
        train_rows, eval_rows = build_entity_other_pack(
            train_families_per_domain=10,
            eval_families_per_domain=5,
            train_other_repeats=2,
        )
        self.assertGreater(len(train_rows), 300)
        self.assertGreater(len(eval_rows), 90)

        for row in train_rows + eval_rows:
            for col in COLS:
                self.assertIn(col, row)
            qmap = json.loads(row["questions"])
            gmap = json.loads(row["gold"])
            self.assertIn("q", qmap)
            self.assertIn("q", gmap)
            probs = gmap["q"]["probabilities"]
            self.assertAlmostEqual(sum(probs.values()), 1.0, places=6)

        # Verify Demo01 sample-1 double-charge is in heldout eval with gold billing
        demo01_double = [
            r for r in eval_rows
            if r["workflow"] == "other_sink_demo01_sealed" and "€49" in r["state"]
        ]
        self.assertGreaterEqual(len(demo01_double), 1)
        for r in demo01_double:
            g = json.loads(r["gold"])["q"]
            self.assertEqual(g["choice"], "billing")
            self.assertEqual(g["probabilities"]["billing"], 1.0)
            self.assertEqual(g["probabilities"]["other"], 0.0)


if __name__ == "__main__":
    unittest.main()
