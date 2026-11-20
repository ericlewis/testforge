"""Cheap 7-Probe Intervention Bench — diagnose behavior BEFORE opening a training hypothesis.

Seven built-in probes inspired by the FinEntity, Finance rotation, AnyJev, and Repair findings:
  1. menu_rotation              — cyclic shifts of `choice` menus (exposes order sensitivity)
  2. one_fact_edit              — side-by-side probability & downstream `policy.py` outcome diff
  3. evidence_removal           — strips an identifying snippet to test uncertainty / escalation
  4. wording_swap               — drops label names (definitions only) to expose label shortcuts
  5. entity_grouping            — compares grouped multi-question pass vs. isolated per-question pass
  6. cross_request_independence — replays target state before & after unrelated traffic to verify zero batch-prior leak
  7. geometric_rotation_pooling — offline Choice-only diagnostic comparing single-read vs. geometric rotation mean
"""

from __future__ import annotations

import copy
from typing import Any, Sequence

from testforge.box.identities import arithmetic_pool_probs, geometric_pool_probs
from testforge.box.workflows import WorkflowPackage, run_workflow


class InterventionBench:
    def __init__(self, workflow: WorkflowPackage, engine: Any):
        self.workflow = workflow
        self.engine = engine

    def probe_menu_rotation(
        self,
        state: dict[str, Any],
        qid: str | None = None,
    ) -> dict[str, Any]:
        target_q = next(
            (q for q in self.workflow.questions if (qid is None and q.kind == "choice") or q.qid == qid),
            None,
        )
        if target_q is None:
            return {"probe": "menu_rotation", "skipped": True, "reason": "No choice question in workflow."}

        K = len(target_q.options)
        shifts = sorted({0, 1, K // 2, K - 1})
        runs = []
        winners = []
        base_probs = None
        max_prob_delta = 0.0

        for s in shifts:
            perm = [(i + s) % K for i in range(K)]
            trace = run_workflow(self.workflow, self.engine, state, option_permutations={target_q.qid: perm})
            j = trace.judgments[target_q.qid]
            if base_probs is None:
                base_probs = j["probs"]
            else:
                delta = max(abs(a - b) for a, b in zip(base_probs, j["probs"]))
                max_prob_delta = max(max_prob_delta, delta)
            winners.append(j["top_id"])
            runs.append({"shift": s, "top_id": j["top_id"], "probs": j["probs"], "action": trace.outcome.action})

        flipped = len(set(winners)) > 1
        return {
            "probe": "menu_rotation",
            "qid": target_q.qid,
            "shifts_tested": shifts,
            "winner_flipped": flipped,
            "unique_winners": sorted(set(winners)),
            "max_prob_delta": round(max_prob_delta, 5),
            "runs": runs,
            "diagnosis": (
                "Order-sensitive menu detected: investigate Prefix-Tree Shared RoPE or menu rendering."
                if flipped
                else "Order-invariant across tested rotations (0 flips)."
            ),
        }

    def probe_one_fact_edit(
        self,
        original_state: dict[str, Any],
        edited_state: dict[str, Any],
    ) -> dict[str, Any]:
        orig = run_workflow(self.workflow, self.engine, original_state)
        edit = run_workflow(self.workflow, self.engine, edited_state)

        diffs: dict[str, Any] = {}
        for q in self.workflow.questions:
            p0 = orig.judgments[q.qid]["probs"]
            p1 = edit.judgments[q.qid]["probs"]
            diffs[q.qid] = {
                "target_semantics": q.target_semantics,
                "orig_top": orig.judgments[q.qid]["top_id"],
                "edit_top": edit.judgments[q.qid]["top_id"],
                "winner_changed": orig.judgments[q.qid]["top_id"] != edit.judgments[q.qid]["top_id"],
                "prob_deltas": [round(b - a, 4) for a, b in zip(p0, p1)],
                "max_abs_delta": round(max(abs(b - a) for a, b in zip(p0, p1)), 4),
            }

        return {
            "probe": "one_fact_edit",
            "orig_action": orig.outcome.action,
            "edit_action": edit.outcome.action,
            "policy_action_changed": orig.outcome.action != edit.outcome.action,
            "question_diffs": diffs,
            "orig_trace": orig.to_dict(),
            "edit_trace": edit.to_dict(),
        }

    def probe_evidence_removal(
        self,
        state: dict[str, Any],
        field_name: str,
        remove_substring: str | None = None,
    ) -> dict[str, Any]:
        redacted = copy.deepcopy(state)
        if field_name in redacted:
            val = redacted[field_name]
            if remove_substring and isinstance(val, str):
                redacted[field_name] = val.replace(remove_substring, "[REDACTED]")
            else:
                redacted[field_name] = ""
        res = self.probe_one_fact_edit(state, redacted)
        res["probe"] = "evidence_removal"
        res["redacted_field"] = field_name
        res["triggered_insufficient_evidence"] = bool(res["edit_trace"]["outcome"]["insufficient_evidence"])
        res["diagnosis"] = (
            "Workflow safely escalated / flagged insufficient evidence when fact was removed."
            if res["triggered_insufficient_evidence"] or not res["edit_trace"]["outcome"]["automated"]
            else "WARNING: Model/policy still auto-approved after identifying evidence was removed!"
        )
        return res

    def probe_wording_swap(self, state: dict[str, Any]) -> dict[str, Any]:
        normal = run_workflow(self.workflow, self.engine, state, drop_label_names=False)
        desc_only = run_workflow(self.workflow, self.engine, state, drop_label_names=True)
        changed_qids = [
            q.qid
            for q in self.workflow.questions
            if normal.judgments[q.qid]["top_id"] != desc_only.judgments[q.qid]["top_id"]
        ]
        return {
            "probe": "wording_swap",
            "changed_qids": changed_qids,
            "normal_action": normal.outcome.action,
            "definitions_only_action": desc_only.outcome.action,
            "shortcut_risk_detected": len(changed_qids) > 0,
            "diagnosis": (
                f"Label-shortcut sensitivity detected on {changed_qids} when label names were dropped."
                if changed_qids
                else "Judgments held steady when reading option descriptions alone."
            ),
        }

    def probe_entity_grouping(self, state: dict[str, Any]) -> dict[str, Any]:
        grouped = run_workflow(self.workflow, self.engine, state, grouped_mode=True)
        isolated = run_workflow(self.workflow, self.engine, state, grouped_mode=False)
        changed_qids = [
            q.qid
            for q in self.workflow.questions
            if grouped.judgments[q.qid]["top_id"] != isolated.judgments[q.qid]["top_id"]
        ]
        max_delta = max(
            max(
                abs(a - b)
                for a, b in zip(grouped.judgments[q.qid]["probs"], isolated.judgments[q.qid]["probs"])
            )
            for q in self.workflow.questions
        )
        return {
            "probe": "entity_grouping",
            "changed_qids": changed_qids,
            "max_prob_delta": round(max_delta, 5),
            "grouped_action": grouped.outcome.action,
            "isolated_action": isolated.outcome.action,
            "diagnosis": (
                f"Cross-question grouping interference detected on {changed_qids}; consider isolated single-entity framing."
                if changed_qids
                else "Grouped and isolated single-question framings agree."
            ),
        }

    def probe_cross_request_independence(
        self,
        target_state: dict[str, Any],
        unrelated_states: Sequence[dict[str, Any]],
        *,
        atol: float = 1e-6,
    ) -> dict[str, Any]:
        """
        SPEC Acceptance Check 1: replays `target_state` before and after unrelated traffic under the
        frozen engine to verify zero hidden cross-request state (e.g., no running batch prior leak).
        """
        before = run_workflow(self.workflow, self.engine, target_state)
        for st in unrelated_states:
            run_workflow(self.workflow, self.engine, st)
        after = run_workflow(self.workflow, self.engine, target_state)

        max_diff = max(
            max(
                abs(a - b)
                for a, b in zip(before.judgments[q.qid]["probs"], after.judgments[q.qid]["probs"])
            )
            for q in self.workflow.questions
        )
        independent = max_diff <= atol and before.outcome.action == after.outcome.action
        return {
            "probe": "cross_request_independence",
            "unrelated_requests_interleaved": len(unrelated_states),
            "max_prob_diff": round(max_diff, 8),
            "action_before": before.outcome.action,
            "action_after": after.outcome.action,
            "independent": independent,
            "diagnosis": (
                "PASS: exact cross-request independence verified."
                if independent
                else f"FAIL: cross-request state drift detected (max_prob_diff={max_diff:.6f})."
            ),
        }

    def probe_geometric_rotation_pooling(
        self,
        state: dict[str, Any],
        qid: str | None = None,
    ) -> dict[str, Any]:
        """
        Offline Choice-only diagnostic (Nokia AnyJev permute.py): compares single-read probabilities
        against aligned arithmetic and geometric rotation ensembles. Refuses ordered Score menus.
        """
        target_q = next(
            (q for q in self.workflow.questions if (qid is None and q.kind == "choice") or q.qid == qid),
            None,
        )
        if target_q is None:
            return {"probe": "geometric_rotation_pooling", "skipped": True, "reason": "No choice question found."}
        if target_q.kind != "choice":
            raise ValueError(f"Rotation pooling is restricted to unordered Choice menus (got kind='{target_q.kind}').")

        K = len(target_q.options)
        shifts = sorted({0, 1, K // 2, K - 1})
        aligned_runs: list[list[float]] = []
        for s in shifts:
            perm = [(i + s) % K for i in range(K)]
            tr = run_workflow(self.workflow, self.engine, state, option_permutations={target_q.qid: perm})
            aligned_runs.append(tr.judgments[target_q.qid]["probs"])

        orig = aligned_runs[0]
        arith = arithmetic_pool_probs(aligned_runs)
        geom = geometric_pool_probs(aligned_runs)
        return {
            "probe": "geometric_rotation_pooling",
            "qid": target_q.qid,
            "num_reads": len(shifts),
            "original_probs": [round(x, 6) for x in orig],
            "arithmetic_pooled_probs": [round(x, 6) for x in arith],
            "geometric_pooled_probs": [round(x, 6) for x in geom],
            "original_top": target_q.options[max(range(K), key=lambda i: orig[i])].id,
            "geometric_top": target_q.options[max(range(K), key=lambda i: geom[i])].id,
            "note": "Offline Choice diagnostic only; single-read native Tern remains serving default unless multi-read beats coverage/cost.",
        }
