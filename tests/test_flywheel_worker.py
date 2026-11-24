"""Offline unit tests for FreeGPUScheduler, Tern/Spark adapters, and crash-safe FlywheelWorker."""

from __future__ import annotations

import fcntl
import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from testforge.box.cases import CaseLibraryStore, ExperimentEntry
from testforge.flywheel.adapters import (
    FreeGPUScheduler,
    RunHandle,
    SparkTestForgeTrainAdapter,
    SubprocessCommandAdapter,
    TernDecisionIndexEvalAdapter,
    TernLocalCycleAdapter,
)
from testforge.flywheel.orchestrator import HypothesisLedger, HypothesisRecord, MultiMetricPromotionGate
from testforge.flywheel.worker import FlywheelWorker, WorkerLockContentionError


def _write_fleet_cfg(path: Path) -> Path:
    cfg = {
        "fleet_name": "test_fleet",
        "safety_rails": {
            "min_free_disk_gib_for_writes": 20,
            "active_training_nodes_hands_off": ["codex-bolt"],
            "low_disk_nodes_requiring_cleanup": ["codex-bliss", "codex-blossom"],
        },
        "nodes": [
            {"ssh_host": "codex-bunny"},
            {"ssh_host": "codex-buttercup"},
            {"ssh_host": "codex-banana"},
            {"ssh_host": "codex-blossom"},
            {"ssh_host": "codex-bliss"},
            {"ssh_host": "codex-bolt"},
        ],
    }
    path.write_text(json.dumps(cfg), encoding="utf-8")
    return path


def _write_sealed_eval_dir(
    eval_dir: Path,
    *,
    decision_index: float = 44.5,
    complete: bool = True,
    completed_count: int = 140_178,
    tamper_results: bool = False,
) -> Path:
    eval_dir.mkdir(parents=True, exist_ok=True)
    scored_dir = eval_dir / "scored"
    scored_dir.mkdir(parents=True, exist_ok=True)

    results_p = eval_dir / "results.jsonl"
    raw_lines = '{"run_id":"r1","status":"ok","response":{"answers":{}}}\n'.encode("utf-8")
    results_p.write_bytes(raw_lines)
    pred_sha = hashlib.sha256(raw_lines).hexdigest()
    if tamper_results:
        results_p.write_bytes(raw_lines + b'{"tampered":true}\n')

    (eval_dir / "completed.json").write_text(
        json.dumps(
            {
                "counts": {"ok": completed_count, "unsupported": 0, "errors": 0},
                "predictions_sha256": pred_sha,
                "export_sha256": "abcd1234abcd1234",
                "environment_sha256": "env12345678",
                "status_sha256": "stat12345678",
            }
        ),
        encoding="utf-8",
    )
    (scored_dir / "scores.json").write_text(
        json.dumps(
            {
                "suite": "0.3",
                "completed": completed_count,
                "complete": complete,
                "decision_index": decision_index,
                "raw_index": decision_index + 12.0,
                "areas": [{"id": "tools", "skill": 0.65}],
            }
        ),
        encoding="utf-8",
    )
    return eval_dir


class FlywheelWorkerTests(unittest.TestCase):
    def test_free_gpu_scheduler_enforces_safety_rails_and_leases(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cfg_p = _write_fleet_cfg(Path(tmp) / "fleet.json")

            def fake_probe(fleet_cfg, hosts=None, timeout_sec=6):
                # Hands-off & low-disk nodes appear even if probe returned them
                return {
                    "nodes": [
                        {"ssh_host": "codex-bolt", "reachable": True, "gpu": "0 %, 40", "memory": "80Gi avail / 123Gi", "disk": "80G free / 3.7T", "containers": []},
                        {"ssh_host": "codex-bliss", "reachable": True, "gpu": "0 %, 40", "memory": "60Gi avail / 123Gi", "disk": "2.0G free / 3.7T", "containers": []},
                        {"ssh_host": "codex-blossom", "reachable": True, "gpu": "0 %, 40", "memory": "60Gi avail / 123Gi", "disk": "3.9G free / 3.7T", "containers": []},
                        {"ssh_host": "codex-bunny", "reachable": True, "gpu": "56 %, 60", "memory": "14Gi avail / 121Gi", "disk": "112G free / 3.6T", "containers": ["tf-v2-lean-flat-240k:Up 3h"]},
                        {"ssh_host": "codex-buttercup", "reachable": True, "gpu": "2 %, 45", "memory": "88Gi avail / 119Gi", "disk": "62G free / 3.6T", "containers": []},
                        {"ssh_host": "codex-banana", "reachable": True, "gpu": "1 %, 43", "memory": "38Gi avail / 123Gi", "disk": "21G free / 3.7T", "containers": []},
                    ]
                }

            sched = FreeGPUScheduler(fleet_config_path=cfg_p, probe_fn=fake_probe)
            alloc, statuses = sched.allocate_free_gpu(leased_hosts=["codex-buttercup"])
            self.assertIsNotNone(alloc)
            assert alloc is not None
            self.assertEqual(alloc.host, "codex-banana")  # buttercup leased, bunny busy/low-mem, others barred

            by_host = {s["ssh_host"]: s for s in statuses}
            self.assertFalse(by_host["codex-bolt"]["eligible"])
            self.assertIn("active_training_nodes_hands_off", ";".join(by_host["codex-bolt"]["reasons"]))
            self.assertFalse(by_host["codex-bunny"]["eligible"])
            self.assertIn("tf-v2-lean-flat-240k", ";".join(by_host["codex-bunny"]["reasons"]))
            self.assertFalse(by_host["codex-bliss"]["eligible"])

    def test_unattended_crash_resume_lifecycle_seal_and_auto_promote(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            bd = root / "box_data"
            wd = root / "worker"
            cfg_p = _write_fleet_cfg(root / "fleet.json")
            eval_dir = _write_sealed_eval_dir(root / "eval_out", decision_index=44.5, complete=True, completed_count=140_178)

            # Seed incumbent + candidate releases in CaseLibraryStore
            store = CaseLibraryStore(bd)
            store.save_release({"release_id": "incumbent-v0", "installed": False})
            store.save_release({"release_id": "cand-v1", "installed": False, "rollback_target": "incumbent-v0"})
            store.stage_and_promote_release("incumbent-v0", expected_current_release_id=None, approver="init")
            store.save_experiment(
                ExperimentEntry(
                    experiment_id="EXP-FLYWHEEL-001",
                    incumbent_release_id="incumbent-v0",
                    candidate_release_id="cand-v1",
                    hypothesis="Beat Step One",
                    control_description="Matched baseline",
                    case_family_ids=["tools"],
                    status="proposed",
                    metrics_delta={},
                    cost={"reviewer_hours": 0.0, "teacher_calls": 0.0, "gpu_hours": 0.0},
                    verdict_note="Pending",
                )
            )
            ledger = HypothesisLedger(bd / "flywheel_ledger.jsonl")
            ledger.append(
                HypothesisRecord(
                    hypothesis_id="HYP-FLYWHEEL-001",
                    target_slice="tools/when2call",
                    expected_delta="DI 20.92 -> 44.50",
                    patch_scope={"turn": "flywheel_turn001_when2call", "render_format": "lean_start"},
                    rollback_rule="Reject if DI regresses",
                    metrics={"baseline_di": 20.92},
                )
            )

            fleet_state = {"free": False}
            exec_calls: list[list[str]] = []
            container_state = {"running": True, "done": False}

            def fake_probe(fleet_cfg, hosts=None, timeout_sec=6):
                if not fleet_state["free"]:
                    return {
                        "nodes": [
                            {"ssh_host": "codex-bunny", "reachable": True, "gpu": "80 %, 65", "memory": "14Gi avail / 121Gi", "disk": "110G free / 3.6T", "containers": ["tf-v2-lean-flat-240k:Up"]},
                        ]
                    }
                return {
                    "nodes": [
                        {"ssh_host": "codex-bunny", "reachable": True, "gpu": "0 %, 42", "memory": "90Gi avail / 121Gi", "disk": "110G free / 3.6T", "containers": []},
                    ]
                }

            def fake_exec(cmd, cwd, timeout):
                cmd_s = " ".join(cmd)
                exec_calls.append(list(cmd))
                if "docker inspect" in cmd_s:
                    if container_state["done"]:
                        return 0, 'CTR:false|0\nHASSUM:1\nSUM:{"val_ema_1":0.82,"loss":0.31}\n', ""
                    return 0, "CTR:true|0\nHASSUM:0\nSUM:\n", ""
                return 0, "ctr_id_123\n", ""

            sched = FreeGPUScheduler(fleet_config_path=cfg_p, allowed_hosts=["codex-bunny"], probe_fn=fake_probe)
            tr_adapter = SparkTestForgeTrainAdapter(exec_fn=fake_exec)
            ev_adapter = TernDecisionIndexEvalAdapter(exec_fn=fake_exec)

            w1 = FlywheelWorker(
                box_data_dir=bd,
                worker_dir=wd,
                fleet_config_path=cfg_p,
                scheduler=sched,
                train_adapters={"spark_testforge_train": tr_adapter},
                eval_adapters={"tern_di_eval": ev_adapter},
                auto_promote=True,
            )

            # Tick 1: busy GPU -> synced & preflight_blocked
            t1 = w1.tick()
            self.assertEqual(len(t1["synced_hypotheses"]), 1)
            self.assertEqual(w1.list_jobs()[0].state, "preflight_blocked")

            # Attach sealed eval_dir to job_spec as normally configured before GPU frees
            j = w1.list_jobs()[0]
            j.job_spec["eval_dir"] = str(eval_dir)
            w1._save_job(j)

            # Tick 2: GPU frees -> launches train_adapter cleanly (1 launch)
            fleet_state["free"] = True
            t2 = w1.tick()
            self.assertEqual(w1.list_jobs()[0].state, "running_train")
            launches = [c for c in exec_calls if "mkdir -p" in " ".join(c)]
            self.assertEqual(len(launches), 1)
            self.assertEqual(t2["counts_by_state"], {"running_train": 1})

            # Simulate worker restart/crash recovery while container still running -> NO duplicate launch!
            w2 = FlywheelWorker(
                box_data_dir=bd,
                worker_dir=wd,
                fleet_config_path=cfg_p,
                scheduler=sched,
                train_adapters={"spark_testforge_train": tr_adapter},
                eval_adapters={"tern_di_eval": ev_adapter},
                auto_promote=True,
            )
            w2.tick()
            self.assertEqual(w2.list_jobs()[0].state, "running_train")
            launches_after = [c for c in exec_calls if "mkdir -p" in " ".join(c)]
            self.assertEqual(len(launches_after), 1)

            # Training completes -> transitions to running_eval
            container_state["done"] = True
            w2.tick()
            self.assertEqual(w2.list_jobs()[0].state, "running_eval")

            # Eval tick verifies sealed SHA256 -> promotes in Ledger, CaseLibraryStore & CAS release pointer!
            w2.tick()
            final_job = w2.list_jobs()[0]
            self.assertEqual(final_job.state, "verdict_recorded")
            self.assertTrue(final_job.verdict["promote"])
            self.assertTrue(final_job.verdict["promoted_release"])
            self.assertEqual(CaseLibraryStore(bd).get_installed_release_id(), "cand-v1")
            self.assertEqual(HypothesisLedger(bd / "flywheel_ledger.jsonl").records[-1].status, "promoted")

    def test_step_one_smoke_guard_tampered_seal_audit_pause_lock_and_tern_import(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            bd = root / "box_data"
            wd = root / "worker"
            cfg_p = _write_fleet_cfg(root / "fleet.json")
            smoke_eval = _write_sealed_eval_dir(root / "smoke_eval", decision_index=44.5, complete=False, completed_count=1000)
            tampered_eval = _write_sealed_eval_dir(root / "tampered_eval", decision_index=50.0, complete=True, completed_count=140_178, tamper_results=True)

            # 1. Tern backlog import (without mutating source backlog.json) + walled mix_heldout rejection
            backlog_p = root / "backlog.json"
            backlog_obj = {
                "id": "routing-004",
                "release": "20.92",
                "case": "letterpress/press-cream/press-cream-1",
                "paired_case": "letterpress/press-cream/press-cream-2",
                "edit_path": ["context", "marks_in_envelope"],
                "observed": "call",
                "target": "clarify",
                "call_probability": 0.756,
                "scope": {
                    "name": "argument-evidence-before-routing",
                    "intervention": "Supervise mandatory unresolved arg",
                    "control": "Matched route-only control",
                    "exit_test": "Pass disjoint confirmation and full DI",
                },
            }
            backlog_p.write_text(json.dumps(backlog_obj), encoding="utf-8")

            store = CaseLibraryStore(bd)
            store.save_release({"release_id": "20.92", "installed": False})
            store.save_release({"release_id": "tern-routing-004", "installed": False, "rollback_target": "20.92"})
            store.stage_and_promote_release("20.92", expected_current_release_id=None, approver="init")

            def free_probe(fleet_cfg, hosts=None, timeout_sec=6):
                return {"nodes": [{"ssh_host": "codex-bunny", "reachable": True, "gpu": "0 %, 40", "memory": "90Gi avail / 121Gi", "disk": "100G free / 3.6T", "containers": []}]}

            run_dir = root / "sub_run"
            run_dir.mkdir()
            (run_dir / "summary.json").write_text('{"loss":0.2}', encoding="utf-8")

            worker = FlywheelWorker(
                box_data_dir=bd,
                worker_dir=wd,
                fleet_config_path=cfg_p,
                scheduler=FreeGPUScheduler(fleet_config_path=cfg_p, allowed_hosts=["codex-bunny"], probe_fn=free_probe),
                gate=MultiMetricPromotionGate(min_sentinel_gain=0.004, audit_every_n_promotions=1),
                train_adapters={"subprocess_command": SubprocessCommandAdapter(exec_fn=lambda c, w, t: (0, "", ""))},
                auto_promote=True,
                require_complete_index_for_promote=True,
            )

            # Walled dataset check blocks mix_heldout
            with self.assertRaises(ValueError):
                worker.enqueue_hypothesis(
                    HypothesisRecord("HYP-BAD", "x", "y", {"a": 1}, "z"),
                    job_spec={"datasets_used": ["mix_heldout_v1"]},
                )

            # Enqueue Tern backlog targeting 1K smoke -> passes gate metric, but Step One blocks release promotion!
            job = worker.import_tern_backlog(
                backlog_p,
                extra_job_spec={
                    "train_adapter": "subprocess_command",
                    "command": ["echo", "ok"],
                    "run_dir": str(run_dir),
                    "eval_dir": str(smoke_eval),
                    "baseline_metrics": {"decision_index": 20.92, "s_sentinel": 0.2092},
                },
            )
            self.assertEqual(job.hypothesis_id, "HYP-TERN-ROUTING-004")

            # Enqueue a second job that should be paused by audit_every_n_promotions=1 after the first promotes
            job2 = worker.enqueue_hypothesis(
                HypothesisRecord("HYP-SECOND", "lang", "gain", {"t": "w2"}, "rollback"),
                job_spec={"train_adapter": "subprocess_command", "command": ["echo", "ok2"], "run_dir": str(run_dir)},
            )

            worker.tick()  # launch job1
            worker.tick()  # complete train -> start eval
            worker.tick()  # complete eval (1K smoke) -> verdict_recorded, NOT promoted as release, next tick audit pauses job2!
            j1_done = [j for j in worker.list_jobs() if j.job_id == job.job_id][0]
            self.assertEqual(j1_done.state, "verdict_recorded")
            self.assertTrue(j1_done.verdict["promote"])
            self.assertFalse(j1_done.verdict["promoted_release"])
            self.assertIn("140,178", j1_done.verdict["promotion_note"])
            self.assertEqual(CaseLibraryStore(bd).get_installed_release_id(), "20.92")

            worker.tick()  # job2 must now be paused by mandatory audit!
            j2 = [j for j in worker.list_jobs() if j.job_id == job2.job_id][0]
            self.assertEqual(j2.state, "preflight_blocked")
            self.assertIn("audit", j2.last_message.lower())

            # Tampered results fail cryptographic seal check cleanly
            bad_out = TernDecisionIndexEvalAdapter.verify_sealed_directory(tampered_eval)
            self.assertFalse(bad_out.passed_seal)
            self.assertIn("SHA256 mismatch", bad_out.seal_reason)

            # Lock contention check: hold external flock -> tick() raises WorkerLockContentionError
            with worker.lock_path.open("a+", encoding="utf-8") as ext_fh:
                fcntl.flock(ext_fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                try:
                    with self.assertRaises(WorkerLockContentionError):
                        worker.tick()
                finally:
                    fcntl.flock(ext_fh.fileno(), fcntl.LOCK_UN)

            # TernLocalCycleAdapter status wrapper routes cleanly
            cycle = TernLocalCycleAdapter(exec_fn=lambda c, w, t: (0, "complete cache.py", ""))
            missing_dir = cycle.query_status(root / "no_run_py")
            self.assertFalse(missing_dir["exists"])


if __name__ == "__main__":
    unittest.main()
