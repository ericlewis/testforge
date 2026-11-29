"""Unit tests for `workflows/invoice_matching/policy.py` fact-join integration."""

from __future__ import annotations

import importlib.util
import unittest
from pathlib import Path

from testforge.box.identities import VisibilityReport

POLICY_PATH = Path(__file__).resolve().parents[1] / "workflows" / "invoice_matching" / "policy.py"


def _load_policy():
    spec = importlib.util.spec_from_file_location("invoice_matching_policy", POLICY_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _clean_visibility() -> VisibilityReport:
    return VisibilityReport(
        max_seq_tokens=2048,
        max_option_tokens=64,
        state_total_tokens=100,
        state_visible_tokens=100,
        state_coverage_frac=1.0,
        state_truncated=False,
        options_total=5,
        options_truncated=0,
        any_truncated=False,
    )


def _match_judgments() -> dict[str, dict[str, object]]:
    return {
        "approved_po_target": {"top_id": "billed_po", "probs": [0.95, 0.03, 0.02]},
        "invoice_match_verified": {"top_id": "yes", "probs": [0.02, 0.98]},
    }


class TestInvoiceMatchingFactJoin(unittest.TestCase):
    def _base_tables(self) -> dict[str, list[dict[str, object]]]:
        return {
            "invoices": [
                {"invoice_id": "INV-90312", "po_id": "PO-7741", "invoice_amount_usd": 14200.0},
                {"invoice_id": "INV-90999", "po_id": "PO-8820", "invoice_amount_usd": 3100.0},
            ],
            "purchase_orders": [
                {"po_id": "PO-7741", "cost_center": "eng-tooling"},
                {"po_id": "PO-8820", "cost_center": "marketing"},
            ],
            "approval_events": [
                {"event_id": "EV-1", "po_id": "PO-7741", "ts": "2026-11-20T09:00:00Z", "status": "pending"},
                {"event_id": "EV-2", "po_id": "PO-7741", "ts": "2026-11-26T14:00:00Z", "status": "approved"},
                {"event_id": "EV-9", "po_id": "PO-8820", "ts": "2026-11-27T10:00:00Z", "status": "rejected"},
            ],
        }

    def test_structured_multihop_join_and_approval_flow(self) -> None:
        policy = _load_policy()
        raw = {"target_id": "INV-90312", "tables": self._base_tables()}
        pre = policy.preprocess_state(raw)

        # Caller input untouched
        self.assertNotIn("resolved_facts", raw)
        self.assertEqual(pre["evidence_status"], "resolved_ok")
        self.assertEqual(pre["invoice_amount_usd"], 14200.0)
        self.assertEqual(pre["invoice_po_ref"], "PO-7741")
        self.assertEqual(pre["resolved_facts"]["latest_event"]["status"], "approved")
        self.assertEqual(pre["sources"], ["invoices:INV-90312", "purchase_orders:PO-7741", "approval_events:EV-2"])

        # Order-invariant on reversed table rows
        rev_raw = {
            "target_id": "INV-90312",
            "tables": {k: list(reversed(v)) for k, v in self._base_tables().items()},
        }
        self.assertEqual(policy.preprocess_state(rev_raw)["resolved_facts"], pre["resolved_facts"])

        outcome = policy.decide(
            pre,
            _match_judgments(),
            {"min_match_confidence": 0.75, "auto_approve_max_usd": 50000.0},
            _clean_visibility(),
        )
        self.assertEqual(outcome.action, "approve_payout")
        self.assertTrue(outcome.automated)
        self.assertFalse(outcome.insufficient_evidence)

    def test_missing_po_and_conflicting_events_force_escalation(self) -> None:
        policy = _load_policy()
        tables = self._base_tables()

        # Missing PO link overrides high-confidence model approve judgments
        missing_state = policy.preprocess_state(
            {"target_id": "INV-90312", "tables": dict(tables, purchase_orders=[{"po_id": "PO-8820"}])}
        )
        self.assertEqual(missing_state["evidence_status"], "missing_evidence")
        out_miss = policy.decide(
            missing_state,
            _match_judgments(),
            {"min_match_confidence": 0.75, "auto_approve_max_usd": 50000.0},
            _clean_visibility(),
        )
        self.assertEqual(out_miss.action, "escalate_ap_review")
        self.assertFalse(out_miss.automated)
        self.assertTrue(out_miss.insufficient_evidence)

        # Conflicting approval statuses at the exact same latest timestamp also escalate deterministically
        conflict_tables = dict(
            tables,
            approval_events=list(tables["approval_events"])
            + [{"event_id": "EV-3", "po_id": "PO-7741", "ts": "2026-11-26T14:00:00Z", "status": "hold"}],
        )
        out_conf = policy.decide(
            {"target_id": "INV-90312", "tables": conflict_tables},
            _match_judgments(),
            {"min_match_confidence": 0.75, "auto_approve_max_usd": 50000.0},
            _clean_visibility(),
        )
        self.assertEqual(out_conf.action, "escalate_ap_review")
        self.assertTrue(out_conf.insufficient_evidence)
        self.assertEqual(out_conf.checks["evidence_status"], "conflict_detected")

    def test_retrieved_prose_chunks_join_and_conflict_escalation(self) -> None:
        policy = _load_policy()
        chunks = [
            {"chunk_id": "c2", "ts": "2026-11-26", "text": "INV-90312 PO-7741 cleared for payout."},
            {"chunk_id": "c0", "ts": "2026-11-27", "text": "Unrelated INV-88888 memo."},
            {"chunk_id": "c1", "ts": "2026-11-10", "text": "INV-90312 submitted awaiting receiving."},
        ]
        pre_ok = policy.preprocess_state(
            {"invoice_id": "INV-90312", "invoice_amount_usd": 14200.0, "retrieved_chunks": chunks}
        )
        self.assertEqual(pre_ok["evidence_status"], "resolved_ok")
        self.assertNotIn("INV-88888", pre_ok["resolved_evidence"])
        self.assertLess(pre_ok["resolved_evidence"].index("2026-11-10"), pre_ok["resolved_evidence"].index("2026-11-26"))

        pre_conf = policy.preprocess_state(
            {
                "invoice_id": "INV-90312",
                "invoice_amount_usd": 14200.0,
                "retrieved_chunks": chunks
                + [{"chunk_id": "c3", "ts": "2026-11-26", "text": "INV-90312 disputed duplicate charge."}],
            }
        )
        self.assertEqual(pre_conf["evidence_status"], "conflict_detected")
        out_conf = policy.decide(
            pre_conf,
            _match_judgments(),
            {"min_match_confidence": 0.75, "auto_approve_max_usd": 50000.0},
            _clean_visibility(),
        )
        self.assertEqual(out_conf.action, "escalate_ap_review")
        self.assertTrue(out_conf.insufficient_evidence)

    def test_flat_state_backward_compatible(self) -> None:
        policy = _load_policy()
        flat = {"invoice_id": "INV-1", "invoice_amount_usd": 14200.0, "approval_memo": "Approved PO-7741."}
        self.assertEqual(policy.preprocess_state(flat), flat)
        out = policy.decide(
            flat,
            _match_judgments(),
            {"min_match_confidence": 0.75, "auto_approve_max_usd": 50000.0},
            _clean_visibility(),
        )
        self.assertEqual(out.action, "approve_payout")


if __name__ == "__main__":
    unittest.main()
