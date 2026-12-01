"""Unit tests for the formal 4-claim sealed release certification harness."""

from __future__ import annotations

import hashlib
import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path

from testforge.box.identities import min_independent_samples_for_risk_bound


def _load_cert_module():
    script_path = Path(__file__).resolve().parents[1] / "scripts" / "certify_herb_release.py"
    spec = importlib.util.spec_from_file_location("certify_herb_release", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["certify_herb_release"] = mod
    spec.loader.exec_module(mod)
    return mod


class CertifyHerbReleaseTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.mod = _load_cert_module()

    def test_confirmation_suite_meets_149_independent_family_power_floor(self) -> None:
        blind_reqs, key_rows, variants = self.mod.build_sealed_confirmation_suite(
            n_repair_families=80,
            n_invoice_families=80,
            n_irrel_per_wf=20,
            n_ambig_per_wf=20,
        )
        self.assertEqual(len(blind_reqs), len(key_rows))
        self.assertEqual(len(blind_reqs), len(variants))
        self.assertEqual(len(blind_reqs), 400)

        min_needed = min_independent_samples_for_risk_bound(0.02, confidence=0.95)
        self.assertEqual(min_needed, 149)

        unique_families = {row["source_family_id"] for row in key_rows}
        self.assertGreaterEqual(len(unique_families), 160)

        # Ensure every repair_triage case avoids literal serial matches in technician_notes
        for req in blind_reqs:
            if req["workflow_id"] == "repair_triage":
                notes = str(req["state"]["technician_notes"])
                self.assertNotIn(req["state"]["customer_serial"], notes)
                self.assertNotIn(req["state"]["loaner_serial"], notes)

        # Check paired minimal_repro + decisive_edit symmetry across all 160 families
        pairs: dict[str, set[str]] = {}
        for row in key_rows:
            if row["pair_id"]:
                pairs.setdefault(f"{row['source_family_id']}::{row['pair_id']}", set()).add(row["role"])
        self.assertEqual(len(pairs), 160)
        for roles in pairs.values():
            self.assertEqual(roles, {"minimal_repro", "decisive_edit"})

    def test_demo01_regression_contains_sample1_double_charge(self) -> None:
        sample_ids = [s["id"] for s in self.mod.DEMO01_SAMPLES]
        self.assertIn("double-charge", sample_ids)
        s1 = next(s for s in self.mod.DEMO01_SAMPLES if s["id"] == "double-charge")
        self.assertEqual(s1["expectedTeam"], "billing")
        self.assertIn("€49", s1["message"])
        self.assertIn("team", self.mod.DEMO01_QUESTIONS)

    def test_verify_sha256sums_detects_ok_and_mismatch(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            f1 = root / "config.json"
            f1.write_text('{"ok": true}\n', encoding="utf-8")
            h1 = hashlib.sha256(f1.read_bytes()).hexdigest()
            (root / "SHA256SUMS").write_text(f"{h1}  config.json\n", encoding="utf-8")

            ok = self.mod.verify_sha256sums(root)
            self.assertTrue(ok["passed"])
            self.assertEqual(ok["checked"], 1)

            f1.write_text('{"ok": false}\n', encoding="utf-8")
            bad = self.mod.verify_sha256sums(root)
            self.assertFalse(bad["passed"])
            self.assertEqual(bad["mismatches"], ["mismatch:config.json"])


if __name__ == "__main__":
    unittest.main()
