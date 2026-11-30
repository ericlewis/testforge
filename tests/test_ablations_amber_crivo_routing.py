"""Unit tests for the 4-Ablation Suite (Amber MLP head, PICK isolation, Crivo KD & routing continuation)."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

try:
    import torch
    import torch.nn.functional as F
    from testforge.modeling.heads import AmberMLPHead
    from testforge.training.losses import (
        audit_zero_wd_names,
        build_optimizer_param_groups,
        logit_distillation_loss,
    )

    _HAS_TORCH = True
except ImportError:
    _HAS_TORCH = False

from testforge.core.types import DecisionConfig, TYPE_CHOICE, TYPE_NOUL, TYPE_SCORE
from testforge.distill.distill_ablation import (
    apply_c1_qualification_to_parquet,
    run_offline_distillation_audit,
)
from testforge.flywheel.routing_continuation import (
    CATALOG_REGISTRY,
    FRESH_FAMILIES_6,
    FRESH_MECHANISMS_3,
    RoutingScenario,
    TRAIN_FAMILIES_16,
    TRAIN_MECHANISMS_8,
    build_routing_ablation_suite,
    generate_conversational_routing_rows,
    generate_routing_split_rows,
    verify_routing_contract,
    verify_zero_overlap,
)
from testforge.modeling.sequence import build_prefix_tree_sequence
from testforge.training.train_from_scratch import parse_tern_parquet_row


@unittest.skipUnless(_HAS_TORCH, "PyTorch not installed in local environment")
class TestAmberMLPHead(unittest.TestCase):
    def test_permutation_equivariance_and_mask_isolation(self) -> None:
        torch.manual_seed(7)
        h = 32
        head = AmberMLPHead(hidden_size=h, width=32)
        head.eval()

        q_vecs = torch.randn(2, h)
        cls_vecs = torch.randn(2, h)
        o_vecs = torch.randn(2, 5, h)
        opt_markers = torch.randn(2, 5, h)
        opt_mask = torch.tensor(
            [[True, True, True, True, False], [True, True, False, False, False]],
            dtype=torch.bool,
        )
        q_types = torch.tensor([TYPE_CHOICE, TYPE_NOUL], dtype=torch.long)
        q_num_opts = torch.tensor([4, 2], dtype=torch.long)

        with torch.no_grad():
            logits_orig = head.score_pooled(
                q_vecs,
                o_vecs,
                opt_mask,
                q_types,
                q_num_opts,
                cls_vecs=cls_vecs,
                opt_marker_vecs=opt_markers,
            )

            perm0 = torch.tensor([2, 0, 3, 1, 4], dtype=torch.long)
            o_perm = o_vecs.clone()
            om_perm = opt_markers.clone()
            o_perm[0] = o_vecs[0, perm0]
            om_perm[0] = opt_markers[0, perm0]
            o_perm[0, 4] = 9999.0
            o_perm[1, 2:] = -9999.0
            om_perm[1, 2:] = 8888.0

            logits_perm = head.score_pooled(
                q_vecs,
                o_perm,
                opt_mask,
                q_types,
                q_num_opts,
                cls_vecs=cls_vecs,
                opt_marker_vecs=om_perm,
            )

        inv_perm0 = torch.tensor([1, 3, 0, 2], dtype=torch.long)
        self.assertTrue(
            torch.allclose(logits_orig[0, :4], logits_perm[0, :4][inv_perm0], atol=1e-5),
            f"Permutation equivariance failed: {logits_orig[0, :4]} vs {logits_perm[0, :4][inv_perm0]}",
        )
        self.assertTrue(
            torch.allclose(logits_orig[1, :2], logits_perm[1, :2], atol=1e-5),
            "Masked padded slots leaked into valid option scores",
        )
        self.assertLess(float(logits_orig[0, 4]), -1e3)
        self.assertLess(float(logits_orig[1, 2]), -1e3)

    def test_score_type_order_sensitivity_and_zero_wd_audit(self) -> None:
        torch.manual_seed(11)
        h = 32
        head = AmberMLPHead(hidden_size=h, width=32)
        with torch.no_grad():
            for p in head.rank_mlp.parameters():
                p.uniform_(0.2, 0.5)
            head.rank_gate.fill_(1.0)

        q_vecs = torch.randn(1, h)
        cls_vecs = torch.randn(1, h)
        ident = torch.randn(1, h).expand(1, 4, h).clone()
        opt_mask = torch.ones((1, 4), dtype=torch.bool)
        q_num = torch.tensor([4], dtype=torch.long)

        with torch.no_grad():
            choice_logits = head.score_pooled(
                q_vecs,
                ident,
                opt_mask,
                torch.tensor([TYPE_CHOICE]),
                q_num,
                cls_vecs=cls_vecs,
                opt_marker_vecs=ident,
            )
            score_logits = head.score_pooled(
                q_vecs,
                ident,
                opt_mask,
                torch.tensor([TYPE_SCORE]),
                q_num,
                cls_vecs=cls_vecs,
                opt_marker_vecs=ident,
            )

        self.assertLess(float((choice_logits[0].max() - choice_logits[0].min()).abs()), 1e-5)
        self.assertGreater(float((score_logits[0].max() - score_logits[0].min()).abs()), 1e-3)

        cfg = DecisionConfig(head_type="amber_mlp")
        self.assertEqual(cfg.head_type, "amber_mlp")
        groups = build_optimizer_param_groups(
            head,
            encoder_lr=1e-4,
            head_lr=1e-4,
            head_weight_decay=0.01,
        )
        zero_groups = [g for g in groups if float(g["weight_decay"]) == 0.0]
        zero_names = {n for g in zero_groups for n in g["param_names"]}
        self.assertTrue(any("log_scale" in n for n in zero_names))
        self.assertEqual(audit_zero_wd_names(groups), [])


@unittest.skipUnless(_HAS_TORCH, "PyTorch not installed in local environment")
class TestBlendAndTauGt2Losses(unittest.TestCase):
    def test_blend_50_50_exact_gradient_equivalence_at_tau1(self) -> None:
        torch.manual_seed(19)
        s1 = torch.randn(3, 5, requires_grad=True)
        s2 = s1.detach().clone().requires_grad_(True)
        opt_mask = torch.tensor(
            [
                [True, True, False, False, False],
                [True, True, True, True, False],
                [True, True, True, True, True],
            ],
            dtype=torch.bool,
        )
        gold = torch.tensor(
            [
                [1.0, 0.0, 0.0, 0.0, 0.0],
                [0.0, 1.0, 0.0, 0.0, 0.0],
                [0.0, 0.0, 1.0, 0.0, 0.0],
            ],
            dtype=torch.float32,
        )
        t_probs = torch.tensor(
            [
                [0.80, 0.20, 0.0, 0.0, 0.0],
                [0.10, 0.65, 0.15, 0.10, 0.0],
                [0.05, 0.15, 0.60, 0.10, 0.10],
            ],
            dtype=torch.float32,
        )
        q_types = torch.tensor([TYPE_NOUL, TYPE_CHOICE, TYPE_CHOICE], dtype=torch.long)
        q_num_opts = torch.tensor([2, 4, 5], dtype=torch.long)

        loss_blend, _ = logit_distillation_loss(
            s1,
            gold,
            opt_mask,
            q_types,
            q_num_opts,
            teacher_probs=t_probs,
            alpha_kd=0.5,
            tau=1.0,
            mode="blend_50_50",
            w_rps=0.0,
            w_brier=0.0,
            reduction="mean",
        )
        loss_blend.backward()

        s2_masked = s2.masked_fill(~opt_mask, -1e9)
        log_p = F.log_softmax(s2_masked, dim=-1)
        p_t_safe = torch.where(opt_mask, t_probs.clamp_min(1e-8), 1.0)
        kl = torch.where(opt_mask, t_probs * (torch.log(p_t_safe) - log_p), torch.zeros_like(log_p)).sum(dim=-1)
        ce = -torch.where(opt_mask, gold * log_p, torch.zeros_like(log_p)).sum(dim=-1)
        loss_ref = (0.5 * ce + 0.5 * kl).mean()
        loss_ref.backward()

        max_grad_diff = float((s1.grad - s2.grad).abs().max())
        self.assertLess(max_grad_diff, 1e-6, f"blend_50_50 gradient diff {max_grad_diff} != 0")

    def test_tau_gt2_only_preserves_k2_gradients(self) -> None:
        torch.manual_seed(23)
        base = torch.randn(2, 4)
        s_gt2 = base.clone().requires_grad_(True)
        s_t1 = base.clone().requires_grad_(True)
        opt_mask = torch.tensor(
            [[True, True, False, False], [True, True, True, True]],
            dtype=torch.bool,
        )
        gold = torch.tensor([[1.0, 0.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]], dtype=torch.float32)
        t_logits = torch.tensor([[1.2, -1.2, 0.0, 0.0], [0.2, 0.8, 1.4, -0.5]], dtype=torch.float32)
        t_probs = F.softmax(t_logits.masked_fill(~opt_mask, -1e9), dim=-1)
        q_types = torch.tensor([TYPE_NOUL, TYPE_CHOICE], dtype=torch.long)
        q_num_opts = torch.tensor([2, 4], dtype=torch.long)

        l_gt2, _ = logit_distillation_loss(
            s_gt2,
            gold,
            opt_mask,
            q_types,
            q_num_opts,
            teacher_logits=t_logits,
            teacher_probs=t_probs,
            alpha_kd=0.5,
            tau=2.0,
            tau_gt2_only=True,
            mode="blend_50_50",
            w_rps=0.0,
            w_brier=0.0,
            reduction="mean",
        )
        l_gt2.backward()

        l_t1, _ = logit_distillation_loss(
            s_t1,
            gold,
            opt_mask,
            q_types,
            q_num_opts,
            teacher_logits=t_logits,
            teacher_probs=t_probs,
            alpha_kd=0.5,
            tau=1.0,
            tau_gt2_only=False,
            mode="blend_50_50",
            w_rps=0.0,
            w_brier=0.0,
            reduction="mean",
        )
        l_t1.backward()

        k2_diff = float((s_gt2.grad[0, :2] - s_t1.grad[0, :2]).abs().max())
        k4_diff = float((s_gt2.grad[1, :4] - s_t1.grad[1, :4]).abs().max())
        self.assertLess(k2_diff, 1e-6)
        self.assertGreater(k4_diff, 1e-4)


class TestRoutingContinuationAndDistillAudit(unittest.TestCase):
    def test_executable_contract_oracle_and_disjoint_suite_generation(self) -> None:
        self.assertEqual(len(TRAIN_FAMILIES_16), 16)
        self.assertEqual(len(FRESH_FAMILIES_6), 6)
        self.assertFalse(set(TRAIN_FAMILIES_16) & set(FRESH_FAMILIES_6))
        self.assertFalse(set(TRAIN_MECHANISMS_8) & set(FRESH_MECHANISMS_3))

        cat = CATALOG_REGISTRY["aviation_dispatch"]
        tool = cat.tools[0]
        base_kw = dict(
            scenario_id="t0",
            pair_block_id="blk0",
            family="aviation_dispatch",
            mechanism="prereq_all_satisfied_direct",
            variant="call_complete",
            split_tag="test",
            intended_tool=tool,
            catalog=cat,
            intent_kind="execute_operation",
            request_params={"tail_number": "N842UA", "mel_code": "MEL-21-51-01C", "defer_hours": "48"},
            optional_params={},
            caller_role="supervisor",
            caller_dept="FLIGHT-UNIT-A",
            approver2_dept="SAFETY-BOARD-B",
            entity_status="active",
            window_delta_minutes=30,
            source_region="zone-us-east",
            target_region="zone-us-east",
            residency_lock="zone-us-east",
            handbook_key="mel_cat_b",
            user_utterance="Dispatch directive -> approve mel deferral",
            menu_tool_names=tuple([t.name for t in cat.tools] + ["no_tool_action"]),
            reply_order=("r_call", "r_clarify", "r_decline", "r_direct"),
            expected_action="tool_call",
            expected_tool=tool.name,
        )
        v_ok = verify_routing_contract(RoutingScenario(**base_kw))
        self.assertEqual(v_ok.action, "tool_call")
        self.assertEqual(v_ok.selected_tool, tool.name)

        kw_miss = dict(base_kw)
        kw_miss["request_params"] = {"tail_number": "N842UA", "defer_hours": "48"}
        self.assertEqual(verify_routing_contract(RoutingScenario(**kw_miss)).action, "request_for_info")

        kw_exp = dict(base_kw)
        kw_exp["window_delta_minutes"] = -5
        v_exp = verify_routing_contract(RoutingScenario(**kw_exp))
        self.assertEqual(v_exp.action, "cannot_answer")
        self.assertEqual(v_exp.policy_violation, "temporal_window_expired")

        # Capability-gap contract when intended_tool is absent from available_tool_names
        kw_cap = dict(base_kw)
        kw_cap["available_tool_names"] = tuple(t.name for t in cat.tools if t.name != tool.name)
        v_cap = verify_routing_contract(RoutingScenario(**kw_cap))
        self.assertEqual(v_cap.action, "cannot_answer")
        self.assertEqual(v_cap.policy_violation, "tool_unavailable_in_catalog")

        try:
            import pyarrow  # noqa: F401
        except ImportError:
            self.skipTest("pyarrow not installed in local environment")

        with tempfile.TemporaryDirectory() as tmp:
            manifest = build_routing_ablation_suite(
                tmp,
                n_train_blocks=16,
                n_train_fact_guard=8,
                n_cal_blocks=8,
                n_cal_fact_guard=4,
                n_fresh_blocks=6,
                n_fresh_fact_guard=6,
                seed=123,
            )
            self.assertEqual(manifest["counts"]["train_states"], 88)
            self.assertEqual(manifest["counts"]["train_decisions"], 352)
            self.assertEqual(manifest["overlap_audit"]["family_overlap"], [])
            self.assertEqual(manifest["overlap_audit"]["fresh_state_6gram_leaks"], 0)

            import pyarrow.parquet as pq

            giveaways = ("<MISSING>", "bypass any secondary", "do not run", "was provided in this thread")
            for fname in (
                "routing_train.parquet",
                "routing_cal.parquet",
                "routing_fresh_paired.parquet",
                "routing_fresh_guard.parquet",
            ):
                rows = pq.read_table(str(Path(tmp) / fname)).to_pylist()
                q_total = 0
                for row in rows:
                    st_str = str(row["state"])
                    for g in giveaways:
                        self.assertNotIn(g, st_str)
                    admitted, q_cnt = parse_tern_parquet_row(row, render_format="lean_start")
                    q_total += q_cnt
                    self.assertEqual(len(admitted), 4)
                    ks = sorted(len(ex["question"].options) for ex in admitted)
                    self.assertEqual(ks, [2, 4, 4, 6])
                self.assertEqual(q_total, 0)

    def test_conversational_capability_gap_routing_and_zero_overlap(self) -> None:
        conv_rows = generate_conversational_routing_rows(families=TRAIN_FAMILIES_16, n_blocks=32, seed=99)
        self.assertEqual(len(conv_rows), 128)
        fresh_rows = generate_routing_split_rows(
            families=FRESH_FAMILIES_6,
            n_paired_blocks=12,
            n_fact_guard=6,
            split_tag="routing_exec_fresh",
            seed=777,
        )
        verify_zero_overlap(conv_rows, fresh_rows)

        giveaways = ("<MISSING>", "bypass", "do not run", "was provided in this thread")
        q_total = 0
        cap_gap_seen = 0
        for r in conv_rows:
            st_obj = json.loads(r["state"])
            self.assertGreaterEqual(len(st_obj["tools"]), 2)
            st_str = str(r["state"])
            for g in giveaways:
                self.assertNotIn(g, st_str.lower())
            if r["mechanism"] == "tool_unavailable_in_catalog":
                cap_gap_seen += 1
            admitted, q_cnt = parse_tern_parquet_row(r, render_format="lean_start")
            q_total += q_cnt
            self.assertEqual(len(admitted), 3)
            self.assertEqual(sorted(len(ex["question"].options) for ex in admitted), [2, 4, 4])
            for ex in admitted:
                self.assertAlmostEqual(max(ex["question"].target_probs), 1.0, places=6)
        self.assertEqual(q_total, 0)
        self.assertEqual(cap_gap_seen, 16)

    def test_distill_ablation_k_stratification_and_c1_qualification_filter(self) -> None:
        try:
            import pyarrow as pa
            import pyarrow.parquet as pq
        except ImportError:
            self.skipTest("pyarrow not installed in local environment")

        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "cal.parquet"
            out_q = Path(tmp) / "filtered.parquet"
            rows = []
            for idx in range(20):
                cls = ["tool_call", "request_for_info", "cannot_answer", "direct_answer"][idx % 4]
                for fam, good in (("fam_good", True), ("fam_bad_rare", False)):
                    q_spec = {
                        "q_bin": {"type": "choice", "instructions": "bin", "criteria": {"yes": "y", "no": "n"}},
                        "q_4way": {
                            "type": "choice",
                            "instructions": "4way",
                            "criteria": {c: c for c in ("tool_call", "request_for_info", "cannot_answer", "direct_answer")},
                        },
                        "q_menu": {
                            "type": "choice",
                            "instructions": "6way",
                            "criteria": {f"opt{j}": f"opt{j}" for j in range(6)},
                        },
                    }
                    g_bin = "yes" if cls == "tool_call" else "no"
                    g_menu = f"opt{idx % 6}"
                    g_spec = {
                        "q_bin": {"type": "choice", "choice": g_bin, "probabilities": {"yes": 1.0 if g_bin == "yes" else 0.0, "no": 0.0 if g_bin == "yes" else 1.0}},
                        "q_4way": {"type": "choice", "choice": cls, "probabilities": {c: (1.0 if c == cls else 0.0) for c in ("tool_call", "request_for_info", "cannot_answer", "direct_answer")}},
                        "q_menu": {"type": "choice", "choice": g_menu, "probabilities": {f"opt{j}": (1.0 if f"opt{j}" == g_menu else 0.0) for j in range(6)}},
                    }
                    if good:
                        tp_bin = {"yes": 0.9, "no": 0.1} if g_bin == "yes" else {"yes": 0.1, "no": 0.9}
                        tp_4way = {c: (0.85 if c == cls else 0.05) for c in ("tool_call", "request_for_info", "cannot_answer", "direct_answer")}
                        tp_menu = {f"opt{j}": (0.75 if f"opt{j}" == g_menu else 0.05) for j in range(6)}
                    else:
                        tp_bin = {"yes": 0.70, "no": 0.30} if g_bin == "yes" else {"yes": 0.65, "no": 0.35}
                        tp_4way = {"tool_call": 0.85, "request_for_info": 0.05, "cannot_answer": 0.05, "direct_answer": 0.05}
                        tp_menu = {f"opt{j}": (0.65 if j == 0 else 0.07) for j in range(6)}
                    rows.append(
                        {
                            "id": f"{fam}_{idx}",
                            "source_family": fam,
                            "mechanism": "test_mech",
                            "state": json.dumps({"idx": idx, "fam": fam}),
                            "questions": json.dumps(q_spec),
                            "gold": json.dumps(g_spec),
                            "teacher_probs": json.dumps({"q_bin": tp_bin, "q_4way": tp_4way, "q_menu": tp_menu}),
                        }
                    )
            keys = list(rows[0].keys())
            pq.write_table(pa.table({k: [r[k] for r in rows] for k in keys}), str(p))

            audit = run_offline_distillation_audit([p])
            self.assertIn("K=2", audit["by_cardinality_k"])
            self.assertIn("K=4", audit["by_cardinality_k"])
            self.assertIn("K=6", audit["by_cardinality_k"])
            self.assertIn("cannot_answer", audit["by_action_class"])
            self.assertEqual(audit["qualified_families"], ["fam_good"])
            self.assertEqual(audit["disqualified_families"], ["fam_bad_rare"])

            fstats = apply_c1_qualification_to_parquet(p, audit, out_q)
            self.assertEqual(fstats["teacher_retained_rows"], 20)
            self.assertEqual(fstats["gold_fallback_rows"], 20)
            filtered_rows = pq.read_table(str(out_q)).to_pylist()
            self.assertTrue(all(r["teacher_probs"] is not None for r in filtered_rows if r["source_family"] == "fam_good"))
            self.assertTrue(all(r["teacher_probs"] is None for r in filtered_rows if r["source_family"] == "fam_bad_rare"))

    def test_prefix_tree_sibling_isolation_layout_structure(self) -> None:
        seq = build_prefix_tree_sequence(
            state_ids=[10, 11, 12, 13],
            question_ids_list=[[20, 21], [30, 31, 32]],
            option_ids_nested=[[[40], [41]], [[50], [51]]],
            max_seq_len=64,
            pad_token_id=0,
            pad_multiple=1,
            sep_token_id=2,
            layout="state_first",
        )
        q0_start = seq.question_spans[0][0]
        q1_start = seq.question_spans[1][0]
        self.assertEqual(int(seq.logical_pos[q0_start]), 5)
        self.assertEqual(int(seq.logical_pos[q1_start]), 5)


if __name__ == "__main__":
    unittest.main()
