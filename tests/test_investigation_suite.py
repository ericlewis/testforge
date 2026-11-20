"""Unit tests for the 3-pillar investigation suite:
  1. Recursive `render_state_field_lines`
  2. 216-case `workflow_bench` scoring & seed-3407 leak-proof Parquet export
  3. `TypedDecisionModel.score_tree_sequence` grouping & sibling-order invariance + `wise_ft` FP64 blending
"""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from testforge.core.rendering import render_state_field_lines
from testforge.eval.workflow_bench import (
    build_workflow_training_rows,
    export_workflow_training_parquet,
    render_workflow_state,
    score_workflow_predictions,
)
from testforge.schemalab.workflow_generator import generate_workflows

try:
    import pyarrow as _pa  # noqa: F401

    _HAS_PYARROW = True
except ImportError:
    _HAS_PYARROW = False

try:
    import torch
    import torch.nn as nn

    _HAS_TORCH = True
except ImportError:
    _HAS_TORCH = False


class TestInvestigationSuite(unittest.TestCase):
    def test_render_state_field_lines_flattens_nested_json_cleanly(self) -> None:
        raw = json.dumps(
            {
                "record_type": "repair ticket",
                "attachments": [],
                "evidence": {
                    "requested_ref": "UNIT-1234-1",
                    "approval_ref": "UNIT-1234-2",
                    "revisions": [{"revision": 1, "approved": False}, {"revision": 2, "approved": True}],
                },
            }
        )
        rendered = render_state_field_lines(raw)
        self.assertNotIn("{", rendered)
        self.assertNotIn("}", rendered)
        self.assertIn("evidence.requested_ref: UNIT-1234-1", rendered)
        self.assertIn("evidence.approval_ref: UNIT-1234-2", rendered)
        self.assertIn("attachments: none", rendered)
        self.assertIn("revision=1, approved=false; revision=2, approved=true", rendered)

        # Single-key {"input": ...} passthrough preserved
        self.assertEqual(render_state_field_lines(json.dumps({"input": "hello world"})), "hello world")

        # Nested lists-of-lists and nested dicts-inside-lists must preserve structure cleanly
        nested = render_state_field_lines(
            json.dumps(
                {
                    "directed_edges": [["node_0", "node_1"], ["node_0", "node_5"]],
                    "worlds": [{"attributes": {"warm": True, "heavy": False}, "weight": 3}],
                }
            )
        )
        self.assertNotIn("{", nested)
        self.assertNotIn("}", nested)
        self.assertNotIn("True", nested)
        self.assertNotIn("False", nested)
        self.assertIn("directed_edges: [node_0, node_1]; [node_0, node_5]", nested)
        self.assertIn("worlds: attributes=(warm=true, heavy=false), weight=3", nested)

    def test_workflow_bench_scoring_memo_and_disjoint_export_guard(self) -> None:
        recs = list(generate_workflows(seed=3407, families_per_cell=12))
        self.assertEqual(len(recs), 864)  # 216 families x 4 variants

        # Field lines and memo renderers eliminate JSON braces
        fl = render_workflow_state(recs[0], "field_lines")
        mm = render_workflow_state(recs[0], "memo")
        self.assertNotIn("{", fl)
        self.assertNotIn("{", mm)
        self.assertIn("Source on file:", mm)

        # 1. Perfect oracle predictions
        perfect_p = [
            r.questions[0].options[r.questions[0].gold_index].id  # type: ignore[index]
            for r in recs
        ]
        perfect_s = [
            r.questions[1].options[r.questions[1].gold_index].id  # type: ignore[index]
            for r in recs
        ]
        s_perf = score_workflow_predictions(recs, perfect_p, perfect_s)
        self.assertEqual(s_perf["families"], 216)
        self.assertEqual(s_perf["original"]["primary_correct"], 216)
        self.assertEqual(s_perf["original"]["complete_deferred_to_review"], 0)
        self.assertEqual(s_perf["family_metrics"]["decisive_both_correct"], 216)
        self.assertEqual(s_perf["family_metrics"]["irrelevant_stable"], 216)
        self.assertEqual(s_perf["family_metrics"]["missing_routed_to_review"], 216)
        self.assertEqual(s_perf["family_metrics"]["sibling_correct"], 864)

        # 2. All-review degenerate predictor -> 0 complete originals right, 216/216 deferred
        all_rev = ["unresolved"] * len(recs)
        s_rev = score_workflow_predictions(recs, all_rev, perfect_s)
        self.assertEqual(s_rev["original"]["primary_correct"], 0)
        self.assertEqual(s_rev["original"]["complete_deferred_to_review"], 216)
        self.assertEqual(s_rev["family_metrics"]["decisive_both_correct"], 0)
        self.assertEqual(s_rev["family_metrics"]["missing_routed_to_review"], 216)

        # 3. Disjoint training builder must strictly forbid seed 3407 and parse cleanly into Tern IR
        with self.assertRaises(ValueError):
            build_workflow_training_rows([1001, 3407], ["field_lines"])

        rows = build_workflow_training_rows([1001], ["field_lines", "memo"], families_per_cell=1)
        self.assertEqual(len(rows), 144)  # 18 families * 4 variants * 2 formats
        from testforge.training.train_from_scratch import parse_tern_parquet_row

        admitted_total = 0
        quarantined_total = 0
        for row in rows:
            adm, q_cnt = parse_tern_parquet_row(row)
            admitted_total += len(adm)
            quarantined_total += q_cnt
        self.assertEqual(admitted_total, 288)
        self.assertEqual(quarantined_total, 0)

    @unittest.skipUnless(_HAS_PYARROW, "pyarrow not installed in local environment")
    def test_workflow_parquet_export_and_load_roundtrip(self) -> None:
        from testforge.training.train_from_scratch import load_tern_parquet_examples

        with tempfile.TemporaryDirectory() as tmp:
            good_path = Path(tmp) / "train.parquet"
            info = export_workflow_training_parquet([1001], ["field_lines", "memo"], good_path, families_per_cell=1)
            self.assertEqual(info["rows_written"], 144)
            examples, stats = load_tern_parquet_examples([good_path])
            self.assertEqual(stats["rows_read"], 144)
            self.assertEqual(stats["quarantined_questions"], 0)
            self.assertEqual(len(examples), 288)

    @unittest.skipUnless(_HAS_TORCH, "PyTorch not installed in local environment")
    def test_prefix_tree_grouping_sibling_order_parity_and_wise_ft_fp64(self) -> None:
        from testforge.core.types import TYPE_CHOICE, TYPE_NOUL, DecisionConfig
        from testforge.modeling.decision_model import TypedDecisionModel
        from testforge.modeling.sequence import build_prefix_tree_sequence
        from testforge.training.wise_ft import blend_state_dicts_fp64

        class _MockConfig:
            model_type = "modernbert"
            hidden_size = 32
            num_hidden_layers = 2
            max_position_embeddings = 512

        class _MockOutput:
            def __init__(self, last_hidden_state: torch.Tensor) -> None:
                self.last_hidden_state = last_hidden_state
                self.hidden_states = None

        class _MockBackbone(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.config = _MockConfig()
                self.emb = nn.Embedding(200, 32)
                self.pos_emb = nn.Embedding(256, 32)
                self.proj = nn.Linear(32, 32)

            def forward(self, input_ids, position_ids=None, attention_mask=None, **kwargs):
                x = self.emb(input_ids) + self.pos_emb(position_ids.clamp(0, 255))
                attn = attention_mask[:, 0].float()
                attn = attn / attn.sum(dim=-1, keepdim=True).clamp_min(1.0)
                return _MockOutput(torch.bmm(attn, self.proj(x)))

        torch.manual_seed(11)
        cfg = DecisionConfig(backbone_id="mock", model_type="modernbert", sequence="tree", head_type="cosine", head_width=24)
        dm = TypedDecisionModel(_MockBackbone(), cfg).eval()

        s = [10, 11, 12, 13]
        q0, q1 = [20, 21, 22], [30, 31]
        o0, o1 = [[40, 41], [42, 43], [44, 45]], [[50], [51]]

        seq_s0 = build_prefix_tree_sequence(s, [q0], [o0], max_seq_len=128, pad_multiple=1, sep_token_id=2)
        seq_s1 = build_prefix_tree_sequence(s, [q1], [o1], max_seq_len=128, pad_multiple=1, sep_token_id=2)
        seq_grp = build_prefix_tree_sequence(s, [q0, q1], [o0, o1], max_seq_len=128, pad_multiple=1, sep_token_id=2)
        seq_rev = build_prefix_tree_sequence(s, [q1, q0], [o1, o0], max_seq_len=128, pad_multiple=1, sep_token_id=2)

        z_s0 = dm.score_tree_sequence(seq_s0, [TYPE_CHOICE], device=torch.device("cpu"), use_bf16_autocast=False)[0]
        z_s1 = dm.score_tree_sequence(seq_s1, [TYPE_NOUL], device=torch.device("cpu"), use_bf16_autocast=False)[0]
        z_g0, z_g1 = dm.score_tree_sequence(seq_grp, [TYPE_CHOICE, TYPE_NOUL], device=torch.device("cpu"), use_bf16_autocast=False)
        z_r1, z_r0 = dm.score_tree_sequence(seq_rev, [TYPE_NOUL, TYPE_CHOICE], device=torch.device("cpu"), use_bf16_autocast=False)

        self.assertLess(float((z_s0 - z_g0).abs().max().item()), 1e-5)
        self.assertLess(float((z_s1 - z_g1).abs().max().item()), 1e-5)
        self.assertLess(float((z_g0 - z_r0).abs().max().item()), 1e-5)
        self.assertLess(float((z_g1 - z_r1).abs().max().item()), 1e-5)

        # WiSE-FT FP64 interpolation check
        base_sd = {"w": torch.tensor([1.0, 3.0], dtype=torch.float32)}
        ft_sd = {"w": torch.tensor([5.0, 7.0], dtype=torch.float32), "head_only": torch.tensor([9.0])}
        mid = blend_state_dicts_fp64(base_sd, ft_sd, alpha=0.25)
        self.assertTrue(torch.allclose(mid["w"], torch.tensor([2.0, 4.0], dtype=torch.float32)))
        self.assertTrue(torch.equal(mid["head_only"], ft_sd["head_only"]))

    @unittest.skipUnless(_HAS_TORCH, "PyTorch not installed in local environment")
    def test_native_joint_cosine_head_schema_zero_wd_and_roundtrip(self) -> None:
        from safetensors.torch import load_file, save_file
        from testforge.core.types import TYPE_CHOICE, DecisionConfig
        from testforge.modeling.decision_model import TypedDecisionModel
        from testforge.modeling.heads import NativeJointCosineHead
        from testforge.training.losses import audit_zero_wd_names, build_optimizer_param_groups

        class _MockConfig:
            model_type = "modernbert"
            hidden_size = 32
            num_hidden_layers = 2
            max_position_embeddings = 512

        class _TinyBackbone(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.config = _MockConfig()
                self.lin = nn.Linear(32, 32)

        class _TinyModel(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.backbone = _TinyBackbone()
                self.head = NativeJointCosineHead(hidden_size=32, width=16, init_scale=8.0)

        m = _TinyModel().eval()
        expected_keys = {
            "logit_scale",
            "question_projection.0.weight",
            "question_projection.0.bias",
            "question_projection.1.weight",
            "question_projection.1.bias",
            "option_projection.0.weight",
            "option_projection.0.bias",
            "option_projection.1.weight",
            "option_projection.1.bias",
        }
        self.assertEqual(set(m.head.state_dict().keys()), expected_keys)
        groups = build_optimizer_param_groups(m, encoder_lr=1.5e-5, head_lr=3e-4)
        self.assertEqual(audit_zero_wd_names(groups), [])

        # Choice permutation invariance & TypedDecisionModel save_pretrained -> joint_head.safetensors
        torch.manual_seed(9)
        q_vec = torch.randn(1, 32)
        o_vecs = torch.randn(1, 4, 32)
        mask = torch.ones(1, 4, dtype=torch.bool)
        perm = torch.tensor([2, 0, 3, 1])
        inv_perm = torch.argsort(perm)
        z_a = m.head.score_pooled(q_vec, o_vecs, mask, torch.tensor([TYPE_CHOICE]), torch.tensor([4]))[0]
        z_b = m.head.score_pooled(q_vec, o_vecs[:, perm, :], mask, torch.tensor([TYPE_CHOICE]), torch.tensor([4]))[0][inv_perm]
        self.assertLess(float((z_a - z_b).abs().max().item()), 1e-5)

        cfg = DecisionConfig(backbone_id="mock", model_type="modernbert", sequence="tree", head_type="native_cosine", head_width=16)
        dm = TypedDecisionModel(_TinyBackbone(), cfg)
        dm.head.load_state_dict(m.head.state_dict(), strict=True)
        with tempfile.TemporaryDirectory() as tmp:
            dm.save_pretrained(tmp)
            jh_path = Path(tmp) / "joint_head.safetensors"
            jh_cfg_path = Path(tmp) / "joint_head_config.json"
            self.assertTrue(jh_path.exists())
            self.assertTrue(jh_cfg_path.exists())
            reloaded = load_file(str(jh_path))
            self.assertEqual(set(reloaded.keys()), expected_keys)
            for k in expected_keys:
                self.assertTrue(torch.equal(reloaded[k], m.head.state_dict()[k]))
            # Verify explicit save_file roundtrip
            save_file(reloaded, str(jh_path))

    def test_lean_start_renderers(self) -> None:
        from testforge.core.rendering import (
            render_option_lean_start,
            render_question_lean_start,
            render_state_lean_start,
        )
        from testforge.core.types import DecisionQuestion, OptionSpec

        self.assertEqual(
            render_state_lean_start(json.dumps({"b": 2, "a": True})),
            '{"a":true,"b":2}',
        )
        self.assertEqual(render_state_lean_start(json.dumps("plain text passage")), "plain text passage")
        self.assertEqual(render_state_lean_start("raw unquoted passage"), "raw unquoted passage")
        q = DecisionQuestion(
            qid="q1",
            kind="choice",
            prompt="  Route request.  ",
            options=[
                OptionSpec(id="proceed", label="proceed", description="Approve now"),
                OptionSpec(id="hold", label="hold", description=""),
            ],
            target_probs=[1.0, 0.0],
        )
        self.assertEqual(render_question_lean_start(q), "Route request.")
        self.assertEqual(render_option_lean_start(q.options[0]), '{"description":"Approve now","option_id":"proceed"}')
        self.assertEqual(render_option_lean_start(q.options[1]), '{"description":"hold","option_id":"hold"}')

    @unittest.skipUnless(_HAS_TORCH, "PyTorch not installed in local environment")
    def test_collate_flat_attention_mode_masks_and_positions(self) -> None:
        from testforge.modeling.sequence import build_prefix_tree_sequence
        from testforge.training.train_from_scratch import TokenizedTreeItem, collate_tree_batch

        seq = build_prefix_tree_sequence([1, 2, 3], [[4, 5]], [[[6], [7]]], max_seq_len=64, pad_multiple=1, sep_token_id=15)
        item = TokenizedTreeItem(seq=seq, q_type=0, target_probs=[1.0, 0.0], state_truncated=False)
        batch = collate_tree_batch(
            [item],
            local_window_radius=2,
            pad_token_id=0,
            pad_multiple=8,
            attention_mode="flat",
            device=torch.device("cpu"),
        )
        ul = seq.unpadded_len
        self.assertTrue(torch.equal(batch["pos_ids"][0, :ul], torch.arange(ul, dtype=torch.long)))
        self.assertTrue(bool(batch["global_mask"][0, :ul, :ul].all()))
        self.assertFalse(bool(batch["global_mask"][0, :ul, ul:].any()))
        # Local window radius=2 -> token 0 sees 0..2 but not 3
        self.assertTrue(bool(batch["local_mask"][0, 0, 2]))
        if ul > 3:
            self.assertFalse(bool(batch["local_mask"][0, 0, 3]))


if __name__ == "__main__":
    unittest.main()
