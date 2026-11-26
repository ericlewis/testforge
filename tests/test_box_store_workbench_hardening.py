"""Regression tests for the release store and local workbench server.

Covers: ID validation before any path is built, promotion that validates before it
swaps, the active pointer as the single source of truth, serialised promotions,
transactional index rebuilds, and the workbench's Host / Origin / Content-Type checks.
"""

from __future__ import annotations

import http.client
import json
import tempfile
import threading
import unittest
from pathlib import Path
from typing import Any

from testforge.box.cases import CaseLibraryStore, ExperimentEntry, IncidentRecord
from testforge.box.demo_seed import seed_section7_demo
from testforge.box.workbench import WorkbenchApp, create_workbench_server

_WORKFLOWS_DIR = Path(__file__).resolve().parents[1] / "workflows"
V1, V2 = "herb-150m-v0.1", "herb-150m-v0.2"


def _incident(incident_id: str) -> IncidentRecord:
    return IncidentRecord(
        incident_id=incident_id,
        workflow_id="repair_triage",
        release_id=V1,
        state={"ticket_id": "RMA-1"},
        visible_state_id="vis_x",
        flagged_qid="customer_unit_verified",
        observed_top_id="yes",
        observed_probs=[0.1, 0.9],
        expected_option_id="no",
        supporting_visible_fact="fact",
        reasonable_disagreement_possible=False,
        downstream_impact="impact",
    )


def _tree(root: Path) -> dict[str, bytes]:
    """Every file under root except the rebuildable index, so tests can assert 'nothing changed'."""
    return {
        str(p.relative_to(root)): p.read_bytes()
        for p in sorted(root.rglob("*"))
        if p.is_file() and not p.name.startswith(".index.sqlite") and p.name != ".store.lock"
    }


class _SeededStoreCase(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.tmp = Path(self._tmp.name)
        self.bd = self.tmp / "box_data"
        seed_section7_demo(_WORKFLOWS_DIR, self.bd)
        self.store = CaseLibraryStore(self.bd)


class TestStoreIdValidation(_SeededStoreCase):
    def test_install_with_traversal_id_is_rejected_and_changes_nothing(self) -> None:
        before = _tree(self.bd)
        with self.assertRaises(ValueError):
            self.store.install_release("../incidents/INC-repair-001")
        self.assertEqual(_tree(self.bd), before)
        self.assertEqual(CaseLibraryStore(self.bd).get_installed_release_id(), V2)

    def test_save_incident_with_traversal_id_writes_nothing_outside_the_store(self) -> None:
        with self.assertRaises(ValueError):
            self.store.save_incident(_incident("../../escaped"))
        self.assertFalse((self.tmp / "escaped.json").exists())

    def test_absolute_path_id_is_rejected(self) -> None:
        target = self.tmp / "abs_target"
        with self.assertRaises(ValueError):
            self.store.save_incident(_incident(str(target)))
        self.assertFalse(target.with_suffix(".json").exists())

    def test_every_id_keyed_writer_rejects_path_separators(self) -> None:
        bad = "../x"
        with self.assertRaises(ValueError):
            self.store.save_release({"release_id": bad})
        with self.assertRaises(ValueError):
            self.store.save_experiment(
                ExperimentEntry(
                    experiment_id=bad,
                    incumbent_release_id=V1,
                    candidate_release_id=None,
                    hypothesis="h",
                    control_description="c",
                    case_family_ids=[],
                    status="proposed",
                    metrics_delta={},
                    cost={},
                    verdict_note="",
                )
            )
        with self.assertRaises(ValueError):
            self.store.triage_incident(bad, "capability_gap")
        with self.assertRaises(ValueError):
            self.store.revoke_incident(bad)
        with self.assertRaises(ValueError):
            self.store.append_shadow_receipt({"workflow_id": bad})
        self.assertFalse((self.bd / "x.json").exists())
        self.assertFalse((self.bd / "x.jsonl").exists())


class TestReleasePromotion(_SeededStoreCase):
    def test_reinstalling_the_active_release_keeps_the_rollback_target(self) -> None:
        self.store.install_release(V2)
        self.assertEqual(self.store.read_active_pointer()["previous_release_id"], V1)
        rolled = self.store.rollback_release()
        self.assertEqual(rolled["release_id"], V1)
        self.assertEqual(self.store.get_installed_release_id(), V1)

    def test_release_file_whose_inner_id_differs_is_rejected_before_the_pointer_moves(self) -> None:
        ghost = dict(json.loads((self.bd / "releases" / f"{V1}.json").read_text(encoding="utf-8")))
        ghost["release_id"] = "some-other-id"
        ghost["installed"] = False
        (self.bd / "releases" / "ghost.json").write_text(json.dumps(ghost), encoding="utf-8")
        store = CaseLibraryStore(self.bd)
        with self.assertRaises(ValueError):
            store.install_release("ghost")
        self.assertEqual(store.read_active_pointer()["active_release_id"], V2)
        self.assertEqual(store.get_installed_release_id(), V2)

    def test_active_pointer_wins_over_stale_installed_flags(self) -> None:
        # Simulates a crash after the pointer swap but before the per-file flags were synced.
        ptr = self.store.read_active_pointer()
        ptr["active_release_id"], ptr["previous_release_id"] = V1, V2
        (self.bd / "active_release.json").write_text(json.dumps(ptr), encoding="utf-8")
        store = CaseLibraryStore(self.bd)
        self.assertEqual(store.get_installed_release_id(), V1)
        self.assertEqual({r["release_id"]: r["installed"] for r in store.list_releases()}, {V1: True, V2: False})

    def test_install_with_stale_expected_current_is_rejected(self) -> None:
        with self.assertRaises(RuntimeError):
            self.store.install_release(V1, expected_current_release_id=V1)
        self.assertEqual(self.store.get_installed_release_id(), V2)

    def test_two_promotions_with_the_same_expected_current_cannot_both_win(self) -> None:
        outcomes: dict[str, str] = {}

        def promote(name: str, preflight: Any = None) -> None:
            try:
                self.store.stage_and_promote_release(
                    V1, expected_current_release_id=V2, approver=name, preflight_fn=preflight
                )
                outcomes[name] = "promoted"
            except RuntimeError:
                outcomes[name] = "rejected"

        second = threading.Thread(target=promote, args=("second",))

        def start_second_mid_promotion(_candidate: dict[str, Any]) -> tuple[bool, str]:
            second.start()
            second.join(timeout=0.5)  # with a lock it is still waiting; without one it has already swapped
            return True, "ok"

        promote("first", start_second_mid_promotion)
        second.join(timeout=10)
        self.assertEqual(sorted(outcomes.values()), ["promoted", "rejected"])
        self.assertEqual(self.store.read_active_pointer()["approved_by"], "first")

    def test_pointer_digest_matches_the_bundle_and_detects_tampering(self) -> None:
        self.store.install_release(V1)
        ok, reason = self.store.verify_active_release()
        self.assertTrue(ok, reason)
        path = self.bd / "releases" / f"{V1}.json"
        obj = json.loads(path.read_text(encoding="utf-8"))
        obj["objective_policy"] = "tampered after promotion"
        path.write_text(json.dumps(obj), encoding="utf-8")
        ok, reason = self.store.verify_active_release()
        self.assertFalse(ok)
        self.assertIn("digest", reason)

    def test_seeded_pointer_digest_verifies(self) -> None:
        ok, reason = self.store.verify_active_release()
        self.assertTrue(ok, reason)


class TestIndexIntegrity(_SeededStoreCase):
    def test_failed_rebuild_keeps_the_previous_index(self) -> None:
        bad = self.bd / "incidents" / "broken.json"
        bad.write_text("{not json", encoding="utf-8")
        with self.assertRaises(Exception):
            self.store.rebuild_index()
        self.assertEqual(len(self.store.list_releases()), 2)
        self.assertEqual(self.store.get_installed_release_id(), V2)

    def test_rejected_save_leaves_the_store_openable(self) -> None:
        fam_path = self.bd / "case_families" / "CF-entity-binding-001.json"
        clone = json.loads(fam_path.read_text(encoding="utf-8"))
        clone["case_family_id"] = "CF-clone-001"  # same variant_ids as the original family
        from testforge.box.cases import CaseFamily

        with self.assertRaises(Exception):
            self.store.save_case_family(CaseFamily.from_dict(clone))
        self.assertFalse((self.bd / "case_families" / "CF-clone-001.json").exists())
        reopened = CaseLibraryStore(self.bd)
        self.assertEqual(len(reopened.list_case_families()), 1)

    def test_rejected_overwrite_restores_the_previous_file(self) -> None:
        fam_path = self.bd / "case_families" / "CF-entity-binding-001.json"
        original = fam_path.read_bytes()
        obj = json.loads(original)
        obj["variants"].append(dict(obj["variants"][0]))  # duplicate variant_id inside one family
        from testforge.box.cases import CaseFamily

        with self.assertRaises(Exception):
            self.store.save_case_family(CaseFamily.from_dict(obj))
        self.assertEqual(fam_path.read_bytes(), original)


class _ServerCase(_SeededStoreCase):
    def setUp(self) -> None:
        super().setUp()
        self.app = WorkbenchApp(_WORKFLOWS_DIR, self.bd)
        self.server = create_workbench_server(self.app, host="127.0.0.1", port=0)
        self.port = self.server.server_address[1]
        thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        thread.start()
        self.addCleanup(self.server.server_close)
        self.addCleanup(self.server.shutdown)

    def request(
        self,
        method: str,
        path: str,
        payload: Any = None,
        headers: dict[str, str] | None = None,
        raw_body: bytes | None = None,
    ) -> tuple[int, Any]:
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=5)
        try:
            hdrs = {"Content-Type": "application/json"} if method == "POST" else {}
            hdrs.update(headers or {})
            body = raw_body if raw_body is not None else (json.dumps(payload).encode() if payload is not None else None)
            conn.request(method, path, body=body, headers=hdrs)
            resp = conn.getresponse()
            raw = resp.read()
            try:
                return resp.status, json.loads(raw)
            except ValueError:
                return resp.status, raw
        finally:
            conn.close()

    def compare_payload(self) -> dict[str, Any]:
        wf = self.app.workflows["repair_triage"]
        return {"workflow_id": "repair_triage", "state": wf.examples[0]["state"], "release_a": V1, "release_b": V2}

    def flag_payload(self, **extra: Any) -> dict[str, Any]:
        wf = self.app.workflows["repair_triage"]
        return {
            "workflow_id": "repair_triage",
            "release_id": V2,
            "state": wf.examples[0]["state"],
            "flagged_qid": "customer_unit_verified",
            "expected_option_id": "no",
            "disposition": "capability_gap",
            **extra,
        }


class TestWorkbenchRequestChecks(_ServerCase):
    def test_cross_origin_post_cannot_switch_the_release(self) -> None:
        status, _ = self.request("POST", "/api/install", {"release_id": V1}, {"Origin": "https://evil.example"})
        self.assertEqual(status, 403)
        self.assertEqual(self.app.store.get_installed_release_id(), V2)

    def test_cross_site_fetch_metadata_is_rejected(self) -> None:
        status, _ = self.request("POST", "/api/rollback", {}, {"Sec-Fetch-Site": "cross-site"})
        self.assertEqual(status, 403)
        self.assertEqual(self.app.store.get_installed_release_id(), V2)

    def test_same_origin_post_is_accepted(self) -> None:
        origin = f"http://127.0.0.1:{self.port}"
        status, body = self.request("POST", "/api/compare", self.compare_payload(), {"Origin": origin})
        self.assertEqual(status, 200)
        self.assertIn("action_changed", body)

    def test_post_without_json_content_type_is_rejected(self) -> None:
        status, _ = self.request(
            "POST", "/api/install", {"release_id": V1}, {"Content-Type": "text/plain;charset=UTF-8"}
        )
        self.assertEqual(status, 415)
        self.assertEqual(self.app.store.get_installed_release_id(), V2)

    def test_unknown_host_header_is_rejected_for_reads_and_writes(self) -> None:
        status, _ = self.request("GET", "/api/state", headers={"Host": "attacker.example:8765"})
        self.assertEqual(status, 403)
        status, _ = self.request("POST", "/api/rollback", {}, {"Host": "attacker.example:8765"})
        self.assertEqual(status, 403)
        self.assertEqual(self.app.store.get_installed_release_id(), V2)

    def test_localhost_host_header_is_accepted(self) -> None:
        status, body = self.request("GET", "/api/state", headers={"Host": f"localhost:{self.port}"})
        self.assertEqual(status, 200)
        self.assertEqual(body["installed_release_id"], V2)

    def test_oversized_body_is_rejected_without_being_read(self) -> None:
        status, _ = self.request(
            "POST", "/api/compare", headers={"Content-Length": str(64 * 1024 * 1024)}, raw_body=b"{}"
        )
        self.assertEqual(status, 413)

    def test_non_object_json_body_is_a_client_error(self) -> None:
        status, body = self.request("POST", "/api/compare", raw_body=b"[1, 2]")
        self.assertEqual(status, 400)
        self.assertIn("error", body)


class TestWorkbenchStateChanges(_ServerCase):
    def test_install_with_traversal_id_is_a_client_error_and_the_store_survives(self) -> None:
        before = _tree(self.bd)
        status, body = self.request("POST", "/api/install", {"release_id": "../incidents/INC-repair-001"})
        self.assertEqual(status, 400)
        self.assertIn("error", body)
        self.assertEqual(_tree(self.bd), before)
        self.assertEqual(CaseLibraryStore(self.bd).get_installed_release_id(), V2)

    def test_install_with_stale_expected_current_is_a_conflict(self) -> None:
        status, _ = self.request(
            "POST", "/api/install", {"release_id": V1, "expected_current_release_id": V1}
        )
        self.assertEqual(status, 409)
        self.assertEqual(self.app.store.get_installed_release_id(), V2)

    def test_install_with_matching_expected_current_switches(self) -> None:
        status, body = self.request(
            "POST", "/api/install", {"release_id": V1, "expected_current_release_id": V2}
        )
        self.assertEqual(status, 200)
        self.assertTrue(body["installed"])
        self.assertEqual(self.app.store.get_installed_release_id(), V1)

    def test_flag_cannot_overwrite_an_existing_incident(self) -> None:
        path = self.bd / "incidents" / "INC-repair-001.json"
        original = path.read_bytes()
        status, _ = self.request("POST", "/api/flag", self.flag_payload(incident_id="INC-repair-001"))
        self.assertEqual(status, 409)
        self.assertEqual(path.read_bytes(), original)

    def test_flag_with_traversal_id_writes_nothing(self) -> None:
        status, _ = self.request("POST", "/api/flag", self.flag_payload(incident_id="../../escaped"))
        self.assertEqual(status, 400)
        self.assertFalse((self.tmp / "escaped.json").exists())

    def test_flag_without_an_id_still_records_an_incident(self) -> None:
        status, body = self.request("POST", "/api/flag", self.flag_payload())
        self.assertEqual(status, 201)
        self.assertTrue((self.bd / "incidents" / f"{body['incident_id']}.json").exists())


if __name__ == "__main__":
    unittest.main()
