"""Unit tests for reusable `testforge.fact_join` preprocessors."""

from __future__ import annotations

import random
import unittest

from testforge.fact_join import JoinHop, join_prose_evidence, join_structured_facts, should_escalate


class TestFactJoin(unittest.TestCase):
    def _sample_tables(self) -> dict[str, list[dict[str, object]]]:
        return {
            "customers": [
                {"customer_id": "CUST-1", "tier": "enterprise", "active_shipment_id": "SHIP-9"},
                {"customer_id": "CUST-2", "tier": "free", "active_shipment_id": "SHIP-8"},
            ],
            "shipments": [
                {"shipment_id": "SHIP-8", "carrier": "FedEx"},
                {"shipment_id": "SHIP-9", "carrier": "UPS"},
            ],
            "carrier_events": [
                {"event_id": "E-1", "shipment_id": "SHIP-9", "ts": "2026-11-20T09:00:00Z", "status": "in_transit"},
                {"event_id": "E-2", "shipment_id": "SHIP-9", "ts": "2026-11-26T18:00:00Z", "status": "delivered"},
                {"event_id": "E-9", "shipment_id": "SHIP-8", "ts": "2026-11-27T01:00:00Z", "status": "lost"},
            ],
        }

    def test_structured_multihop_resolution_and_order_invariance(self) -> None:
        tables = self._sample_tables()
        hops = [JoinHop(from_field="active_shipment_id", to_table="shipments", to_key="shipment_id", label="shipment")]

        res = join_structured_facts(
            tables,
            root_table="customers",
            root_key="customer_id",
            target_id="CUST-1",
            hops=hops,
            root_label="customer",
            event_table="carrier_events",
            event_fk="shipment_id",
        )
        self.assertEqual(res["evidence_status"], "resolved_ok")
        self.assertEqual(res["resolved_key_chain"], ["customer=CUST-1", "shipment=SHIP-9"])
        self.assertEqual(res["latest_event"]["status"], "delivered")
        self.assertEqual(res["sources"], ["customers:CUST-1", "shipments:SHIP-9", "carrier_events:E-2"])

        rng = random.Random(7)
        shuffled = {t: rng.sample(rows, len(rows)) for t, rows in tables.items()}
        res_shuf = join_structured_facts(
            shuffled,
            root_table="customers",
            root_key="customer_id",
            target_id="CUST-1",
            hops=hops,
            root_label="customer",
            event_table="carrier_events",
            event_fk="shipment_id",
        )
        self.assertEqual(res_shuf, res)

    def test_structured_missing_hop_and_conflict(self) -> None:
        tables = self._sample_tables()
        hops = [JoinHop(from_field="active_shipment_id", to_table="shipments", to_key="shipment_id", label="shipment")]

        tables_missing = dict(tables, shipments=[{"shipment_id": "SHIP-8", "carrier": "FedEx"}])
        missing = join_structured_facts(
            tables_missing,
            root_table="customers",
            root_key="customer_id",
            target_id="CUST-1",
            hops=hops,
            root_label="customer",
            event_table="carrier_events",
            event_fk="shipment_id",
        )
        self.assertEqual(missing["evidence_status"], "missing_evidence")
        self.assertEqual(missing["missing_keys"], ["shipment:SHIP-9"])
        self.assertIsNone(missing["latest_event"])

        tables_conflict = dict(
            tables,
            carrier_events=list(tables["carrier_events"])
            + [{"event_id": "E-3", "shipment_id": "SHIP-9", "ts": "2026-11-26T18:00:00Z", "status": "lost"}],
        )
        conflict = join_structured_facts(
            tables_conflict,
            root_table="customers",
            root_key="customer_id",
            target_id="CUST-1",
            hops=hops,
            root_label="customer",
            event_table="carrier_events",
            event_fk="shipment_id",
        )
        self.assertEqual(conflict["evidence_status"], "conflict_detected")
        self.assertIsNone(conflict["latest_event"])
        self.assertEqual(len(conflict["conflicting_events"]), 2)
        self.assertIn("delivered", conflict["conflicts"][0])
        self.assertIn("lost", conflict["conflicts"][0])

    def test_prose_join_chronology_missing_and_conflict(self) -> None:
        chunks = [
            {"chunk_id": "c3", "ts": "2026-11-26", "text": "Update for INV-418: refund is NOT authorized."},
            {"chunk_id": "c1", "ts": "2026-11-01", "text": "Noise about INV-999 being paid."},
            {"chunk_id": "c2", "ts": "2026-11-10", "text": "Initial INV-418 audit started."},
        ]
        joined = join_prose_evidence("INV-418", chunks)
        self.assertNotIn("INV-999", joined)
        self.assertIn("NOT authorized", joined)
        self.assertLess(joined.index("2026-11-10"), joined.index("2026-11-26"))
        self.assertNotIn("FLAG:", joined)

        missing = join_prose_evidence("INV-000", chunks)
        self.assertIn("FLAG: MISSING_EVIDENCE", missing)

        conflict = join_prose_evidence(
            "INV-418",
            chunks + [{"chunk_id": "c4", "ts": "2026-11-26", "text": "Contradictory INV-418 payout note."}],
        )
        self.assertIn("FLAG: CONFLICTING_TIMESTAMPS (2026-11-26)", conflict)

    def test_should_escalate_structured_and_prose(self) -> None:
        tables = self._sample_tables()
        hops = [JoinHop(from_field="active_shipment_id", to_table="shipments", to_key="shipment_id", label="shipment")]

        ok_struct = join_structured_facts(
            tables,
            root_table="customers",
            root_key="customer_id",
            target_id="CUST-1",
            hops=hops,
            root_label="customer",
            event_table="carrier_events",
            event_fk="shipment_id",
        )
        self.assertFalse(should_escalate(ok_struct))

        missing_struct = join_structured_facts(
            dict(tables, shipments=[]),
            root_table="customers",
            root_key="customer_id",
            target_id="CUST-1",
            hops=hops,
            root_label="customer",
            event_table="carrier_events",
            event_fk="shipment_id",
        )
        self.assertTrue(should_escalate(missing_struct))

        conflict_struct = join_structured_facts(
            dict(
                tables,
                carrier_events=list(tables["carrier_events"])
                + [{"event_id": "E-3", "shipment_id": "SHIP-9", "ts": "2026-11-26T18:00:00Z", "status": "lost"}],
            ),
            root_table="customers",
            root_key="customer_id",
            target_id="CUST-1",
            hops=hops,
            root_label="customer",
            event_table="carrier_events",
            event_fk="shipment_id",
        )
        self.assertTrue(should_escalate(conflict_struct))

        clean_prose = join_prose_evidence("INV-418", [{"chunk_id": "c1", "ts": "2026-11-26", "text": "INV-418 paid."}])
        missing_prose = join_prose_evidence("INV-000", [{"chunk_id": "c1", "ts": "2026-11-26", "text": "INV-418 paid."}])
        conflict_prose = join_prose_evidence(
            "INV-418",
            [
                {"chunk_id": "c1", "ts": "2026-11-26", "text": "INV-418 paid."},
                {"chunk_id": "c2", "ts": "2026-11-26", "text": "INV-418 disputed."},
            ],
        )
        self.assertFalse(should_escalate(clean_prose))
        self.assertTrue(should_escalate(missing_prose))
        self.assertTrue(should_escalate(conflict_prose))


if __name__ == "__main__":
    unittest.main()
