"""Verification tests for Autonomous TypeSafe-in-a-Box Company Engine, Auto-Onboard & Executive UI."""

from __future__ import annotations

import json
import tempfile
import threading
import unittest
import urllib.request
from pathlib import Path
from typing import Any

from testforge.box.autopilot import auto_build_workflow_from_raw_input, auto_diagnose_state
from testforge.box.cases import CaseLibraryStore
from testforge.box.demo_seed import seed_section7_demo
from testforge.box.engines import EntityBindingDemoEngine
from testforge.box.sealed_eval import verify_release_scorecard_integrity
from testforge.box.workbench import WorkbenchApp, create_workbench_server
from testforge.box.workflows import load_workflow_dir, run_workflow

_REPO_ROOT = Path(__file__).resolve().parents[1]
_WORKFLOWS_DIR = _REPO_ROOT / "workflows"


def _http_get(url: str) -> tuple[int, str]:
    with urllib.request.urlopen(url, timeout=5) as resp:
        return int(resp.status), resp.read().decode("utf-8")


def _http_post(url: str, payload: dict[str, Any]) -> dict[str, Any]:
    req = urllib.request.Request(
        url=url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=5) as resp:
        return json.loads(resp.read().decode("utf-8"))


class TestAutonomousCompanyUI(unittest.TestCase):
    def test_auto_diagnose_7_probes_and_rival1_detection(self) -> None:
        repair_wf = load_workflow_dir(_WORKFLOWS_DIR / "repair_triage")
        v1 = EntityBindingDemoEngine("herb-150m-v0.1", mode="incumbent_v0_1")
        v2 = EntityBindingDemoEngine("herb-150m-v0.2", mode="candidate_v0_2")

        # 1. Incumbent v0.1 exhibits positional menu-rotation drift and capability gap on linguistic trap
        d1 = auto_diagnose_state(
            repair_wf, v1, repair_wf.examples[0]["state"], expected_action="propose_review_await_original"
        )
        self.assertEqual(len(d1["probe_cards"]), 7)
        self.assertGreater(d1["probes"]["menu_rotation"]["max_prob_delta"], 0.02)
        self.assertFalse(d1["probe_cards"][0]["passed"])
        self.assertEqual(d1["recommended_disposition"], "capability_gap")
        self.assertFalse(d1["rival1_literal_code"])

        # 2. Literal serial example triggers Cheaper Rival #1
        d_lit = auto_diagnose_state(repair_wf, v2, repair_wf.examples[3]["state"])
        self.assertTrue(d_lit["rival1_literal_code"])
        self.assertEqual(d_lit["base_trace"]["outcome"]["route_kind"], "deterministic_literal_match")

        # 3. RMA-20991-MULTIHOP on v0.2 recommends capability_gap
        d_mh = auto_diagnose_state(
            repair_wf, v2, repair_wf.examples[5]["state"], expected_action="propose_verification_present"
        )
        self.assertEqual(d_mh["recommended_disposition"], "capability_gap")
        self.assertEqual(d_mh["recommended_qid"], "customer_unit_verified")
        self.assertEqual(d_mh["recommended_expected_option_id"], "yes")

    def test_auto_build_workflow_from_raw_input_and_compare(self) -> None:
        raw = (
            "Ticket RMA-88412: Original scanner SN-X10 failed bench verification; "
            "loaner SN-LN-22 passed, customer still requests replacement ($4,200 exposure)."
        )
        wf = auto_build_workflow_from_raw_input(raw, title="Scanner Verification Auto")
        self.assertEqual([q.kind for q in wf.questions], ["choice", "noul", "score"])
        self.assertEqual(len(wf.examples), 4)
        self.assertTrue(all(q.target_semantics in ("audited_fact", "empirical_outcome") for q in wf.questions))

        with tempfile.TemporaryDirectory() as tmp:
            bd = Path(tmp) / "box_data"
            seed_section7_demo(_WORKFLOWS_DIR, bd)
            app = WorkbenchApp(_WORKFLOWS_DIR, bd)
            res = app.auto_onboard_workflow(raw, title="Scanner Auto", register=True)
            self.assertIn(res["workflow"]["workflow_id"], app.workflows)
            self.assertEqual(len(res["diagnosis"]["probe_cards"]), 7)
            cmp_match = app.compare_releases(
                res["workflow"]["workflow_id"],
                res["workflow"]["examples"][1]["state"],
                "herb-150m-v0.1",
                "herb-150m-v0.2",
            )
            self.assertEqual(cmp_match["release_b"]["outcome"]["action"], "propose_auto_clear")
            cmp_mismatch = app.compare_releases(
                res["workflow"]["workflow_id"],
                res["workflow"]["examples"][2]["state"],
                "herb-150m-v0.1",
                "herb-150m-v0.2",
            )
            self.assertEqual(cmp_mismatch["release_b"]["outcome"]["action"], "propose_hold_mismatch")

    def test_autonomous_company_turn_sealed_eval_cas_promotion_and_reset(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            bd = Path(tmp) / "box_data"
            seed_section7_demo(_WORKFLOWS_DIR, bd)

            # Seed sentinel flywheel_ledger.jsonl to verify autopilot never pollutes Spark worker ledger
            sentinel_line = json.dumps(
                {
                    "hypothesis_id": "HYP-SPARK-REAL-001",
                    "target_slice": "tools/when2call",
                    "expected_delta": "hold",
                    "patch_scope": {"turn": "t1"},
                    "rollback_rule": "hold",
                    "status": "proposed",
                    "created_ts": 1000.0,
                    "metrics": {},
                    "fingerprint": "real1234567890ab",
                }
            )
            fw_ledger_p = bd / "flywheel_ledger.jsonl"
            fw_ledger_p.write_text(sentinel_line + "\n", encoding="utf-8")

            app = WorkbenchApp(_WORKFLOWS_DIR, bd)
            server = create_workbench_server(app, host="127.0.0.1", port=0)
            port = server.server_address[1]
            t = threading.Thread(target=server.serve_forever, daemon=True)
            t.start()
            try:
                base = f"http://127.0.0.1:{port}"
                st_code, html = _http_get(f"{base}/")
                self.assertEqual(st_code, 200)
                self.assertIn("TestForge — TypeSafe-in-a-Box Decision Lab", html)
                self.assertIn("flywheel-svg", html)
                self.assertIn("sub-rtx", html)
                self.assertIn("HERB-150M", html)

                _, comp_raw = _http_get(f"{base}/api/company")
                comp0 = json.loads(comp_raw)
                self.assertEqual(comp0["installed_release_id"], "herb-150m-v0.2")
                self.assertEqual(len(comp0["autopilot"]["stages"]), 6)
                self.assertTrue(comp0["sealed_eval_latest"]["integrity_verified"])

                # Run complete 6-stage autonomous remediation turn via REST
                turn_res = _http_post(f"{base}/api/autopilot/run-turn", {})
                self.assertEqual(len(turn_res["executed_stages"]), 6)
                self.assertEqual(turn_res["installed_release_id"], "herb-150m-v0.3")

                # Verify sealed predictions + integrity
                se_dir = bd / "autopilot" / "sealed_eval"
                ok, errs = verify_release_scorecard_integrity(
                    turn_res["sealed_eval"],
                    se_dir / "preds_v0_3.jsonl",
                    se_dir / "sealed_key.jsonl",
                    expected_split_role="confirmation",
                )
                self.assertTrue(ok, errs)
                self.assertEqual(turn_res["sealed_eval"]["behavior_receipt"]["both_sides_correct_rate"], 1.0)
                self.assertGreater(turn_res["sealed_eval"]["behavior_receipt"]["paired_vs_comparator"]["delta"], 0.0)

                # Verify v0.3 solves RMA-20991-MULTIHOP & superseded PO transfer while preserving CF-entity-binding-001
                v3 = app.engines.get("herb-150m-v0.3")
                repair_wf = app.workflows["repair_triage"]
                inv_wf = app.workflows["invoice_matching"]
                self.assertEqual(
                    run_workflow(repair_wf, v3, repair_wf.examples[5]["state"]).outcome.action,
                    "propose_verification_present",
                )
                self.assertEqual(
                    run_workflow(repair_wf, v3, repair_wf.examples[0]["state"]).outcome.action,
                    "propose_review_await_original",
                )
                self.assertEqual(
                    run_workflow(
                        inv_wf,
                        v3,
                        {
                            "invoice_id": "INV-X1",
                            "invoice_po_ref": "PO-7741",
                            "other_po_ref": "PO-8820",
                            "invoice_amount_usd": 14200.0,
                            "vendor_note": "Amended invoice",
                            "approval_memo": "Original PO-7741 was superseded and reassigned to the amended billed PO; controller approved the reassigned active PO.",
                        },
                    ).outcome.action,
                    "approve_payout",
                )

                # Verify experiments & releases registered and Spark flywheel_ledger untouched
                store = CaseLibraryStore(bd)
                exp_ids = {e["experiment_id"] for e in store.list_experiments()}
                self.assertIn("EXP-auto-004", exp_ids)
                self.assertIn("EXP-auto-005", exp_ids)
                exp4 = next(e for e in store.list_experiments() if e["experiment_id"] == "EXP-auto-004")
                exp5 = next(e for e in store.list_experiments() if e["experiment_id"] == "EXP-auto-005")
                self.assertEqual(exp4["status"], "rejected")
                self.assertEqual(exp5["status"], "promoted")
                self.assertEqual(fw_ledger_p.read_text(encoding="utf-8").strip(), sentinel_line)

                # Verify /api/auto-workflow + /api/auto-diagnose + /api/autopilot/remediate + /api/revoke
                wf_res = _http_post(
                    f"{base}/api/auto-workflow",
                    {
                        "raw_text": "Invoice INV-77801 references PO-9100; memo approved alternate PO-1200.",
                        "title": "AP Auto Test",
                    },
                )
                self.assertIn("workflow", wf_res)
                diag_res = _http_post(
                    f"{base}/api/auto-diagnose",
                    {
                        "workflow_id": "repair_triage",
                        "release_id": "herb-150m-v0.3",
                        "state": repair_wf.examples[0]["state"],
                    },
                )
                self.assertEqual(len(diag_res["probe_cards"]), 7)

                rem = _http_post(
                    f"{base}/api/autopilot/remediate",
                    {
                        "workflow_id": "repair_triage",
                        "release_id": "herb-150m-v0.2",
                        "state": repair_wf.examples[5]["state"],
                        "expected_action": "propose_verification_present",
                        "disposition": "auto",
                    },
                )
                self.assertEqual(rem["disposition"], "capability_gap")
                self.assertTrue(rem["seal"]["passed"])

                rev = _http_post(f"{base}/api/revoke", {"incident_id": "INC-auto-reswap-002", "reason": "test_revoke"})
                self.assertEqual(rev["permission_scope"], "revoked")
                self.assertIn("herb-150m-v0.3", rev["affected_releases_flagged_for_review"])

                # Verify autopilot reset restores herb-150m-v0.2 cleanly without harming EXP-001..003 or flywheel_ledger
                rst = _http_post(f"{base}/api/autopilot/reset", {"replay": False})
                self.assertEqual(rst["installed_release_id"], "herb-150m-v0.2")
                self.assertEqual(app.store.get_installed_release_id(), "herb-150m-v0.2")
                remaining_exps = {e["experiment_id"] for e in app.store.list_experiments()}
                self.assertTrue({"EXP-001", "EXP-002", "EXP-003"}.issubset(remaining_exps))
                self.assertNotIn("EXP-auto-005", remaining_exps)
                self.assertEqual(fw_ledger_p.read_text(encoding="utf-8").strip(), sentinel_line)
            finally:
                app.autopilot.stop_background()
                app.poller.stop_background()
                server.shutdown()
                server.server_close()


if __name__ == "__main__":
    unittest.main()
