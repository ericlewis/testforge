"""Tests for Direct Span Pooling, CosineSpanHead Upgrades, Disagreement Mining, and Fictional ToolRet Hard-Negatives."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from testforge.core.types import TYPE_CHOICE, TYPE_NOUL, TYPE_SCORE, DecisionConfig
from testforge.flywheel.toolret_hard_negatives import (
    CONFIRM_FAMILIES,
    DEV_FAMILIES,
    TRAIN_FAMILIES,
    build_toolret_hardneg_pack,
    evaluate_temperature_modes_offline,
    is_tool_admissible,
    rank_candidates_bm25_fts5,
    score_ranking_suite,
)
from testforge.flywheel.turn_runner import compute_disagreement_mining_scores

try:
    import torch

    _HAS_TORCH = True
except ImportError:
    _HAS_TORCH = False

try:
    import pyarrow.parquet as pq

    _HAS_PYARROW = True
except ImportError:
    _HAS_PYARROW = False


class DisagreementMiningTests(unittest.TestCase):
    def test_jsd_and_normalized_entropy(self) -> None:
        pa = np.array(
            [
                [0.9, 0.1, 0.0],
                [0.5, 0.5, 0.0],
                [0.05, 0.90, 0.05],
            ],
            dtype=np.float64,
        )
        pb = np.array(
            [
                [0.9, 0.1, 0.0],
                [0.5, 0.5, 0.0],
                [0.90, 0.05, 0.05],
            ],
            dtype=np.float64,
        )
        valid = np.array(
            [
                [True, True, False],
                [True, True, False],
                [True, True, True],
            ],
            dtype=bool,
        )
        res = compute_disagreement_mining_scores(pa, pb, valid)
        self.assertAlmostEqual(float(res["jsd"][0]), 0.0, places=8)
        self.assertAlmostEqual(float(res["jsd"][1]), 0.0, places=8)
        self.assertAlmostEqual(float(res["norm_entropy"][1]), 1.0, places=6)
        self.assertGreater(float(res["jsd"][2]), 0.4)


@unittest.skipUnless(_HAS_TORCH, "PyTorch required")
class SpanPoolingAndHeadUpgradeTests(unittest.TestCase):
    def test_direct_span_pool_matches_cumsum_and_dense_fwd_and_bwd(self) -> None:
        from testforge.modeling.heads import _cumsum_pool_spans, _dense_span_pool, _direct_span_pool, _pool_spans

        torch.manual_seed(7)
        h_ref = torch.randn((2, 64, 32), dtype=torch.bfloat16)
        spans = torch.tensor(
            [
                [
                    [[4, 9], [10, 14], [15, 21], [0, 0]],
                    [[22, 26], [30, 35], [0, 0], [0, 0]],
                ],
                [
                    [[2, 8], [12, 16], [18, 22], [25, 29]],
                    [[0, 0], [0, 0], [0, 0], [0, 0]],
                ],
            ],
            dtype=torch.long,
        )
        g_out = torch.randn((2, 2, 4, 32), dtype=torch.float32)

        outs = {}
        grads = {}
        for mode, fn in (("dense", _dense_span_pool), ("cumsum", _cumsum_pool_spans), ("direct", _direct_span_pool)):
            h = h_ref.detach().clone().requires_grad_(True)
            out = fn(h, spans)
            (out * g_out).sum().backward()
            outs[mode] = out.detach()
            grads[mode] = h.grad.detach().float()

        self.assertLess((outs["direct"] - outs["dense"]).abs().max().item(), 1e-5)
        self.assertLess((outs["cumsum"] - outs["dense"]).abs().max().item(), 1e-5)
        self.assertLess((grads["direct"] - grads["dense"]).abs().max().item(), 1e-3)
        # Empty span must be strictly zero
        self.assertEqual(float(outs["direct"][0, 0, 3].abs().max().item()), 0.0)
        self.assertEqual(float(outs["direct"][1, 1, 0].abs().max().item()), 0.0)

        # Auto dispatch selects direct when sparse and matches dense
        auto_out = _pool_spans(h_ref, spans, mode="auto")
        self.assertLess((auto_out - outs["dense"]).abs().max().item(), 1e-5)

        # seq_indices path (packed sequences)
        q_spans_packed = torch.tensor(
            [
                [[4, 9], [10, 14], [15, 21]],
                [[22, 26], [30, 35], [0, 0]],
                [[2, 8], [12, 16], [18, 22]],
            ],
            dtype=torch.long,
        )
        seq_idx = torch.tensor([0, 0, 1], dtype=torch.long)
        d_packed = _direct_span_pool(h_ref, q_spans_packed, seq_indices=seq_idx)
        c_packed = _cumsum_pool_spans(h_ref, q_spans_packed, seq_indices=seq_idx)
        self.assertLess((d_packed - c_packed).abs().max().item(), 1e-5)

    def test_power_of_two_bucketing_and_listwise_global_mix(self) -> None:
        from dataclasses import dataclass
        from testforge.modeling.heads import CosineSpanHead, NativeJointCosineHead, fast_spans_of
        from testforge.training.losses import DEFAULT_ZERO_WD_PATTERNS, audit_zero_wd_names, build_optimizer_param_groups

        @dataclass
        class _Q:
            question_span: tuple[int, int]
            option_spans: tuple[tuple[int, int], ...]

        @dataclass
        class _Rec:
            questions: list[_Q]

        recs = [_Rec([_Q((1, 4), ((5, 7), (8, 10), (11, 13), (14, 16), (17, 19)))])]
        sp = fast_spans_of(recs, bucket_powers_of_two=True)
        self.assertEqual(tuple(sp.shape), (1, 4, 1 + 8, 2))

        torch.manual_seed(11)
        base_head = CosineSpanHead(hidden_size=16, width=12, use_post_layernorm=True, use_listwise_centering=False)
        lw_head = CosineSpanHead(
            hidden_size=16,
            width=12,
            use_post_layernorm=True,
            use_listwise_centering=True,
            num_layers=6,
            global_layer_indices=[1, 3, 5],
        )
        lw_head.load_state_dict(base_head.state_dict(), strict=False)

        q_v = torch.randn((2, 16), dtype=torch.float32)
        o_v = torch.randn((2, 4, 16), dtype=torch.float32)
        mask = torch.tensor([[True, True, True, False], [True, True, True, True]])
        qt = torch.tensor([TYPE_CHOICE, TYPE_SCORE], dtype=torch.long)
        qn = mask.sum(dim=-1)

        # At init listwise_alpha == 0.0 -> exact identity with base head!
        z_base = base_head.score_pooled(q_v, o_v, mask, qt, qn)
        z_lw0 = lw_head.score_pooled(q_v, o_v, mask, qt, qn)
        self.assertLess((z_base - z_lw0).abs().max().item(), 1e-6)

        # After setting alpha != 0, still strictly option-order permutation equivariant & gets gradient
        with torch.no_grad():
            lw_head.listwise_alpha.fill_(0.4)
        perm = torch.tensor([2, 0, 1, 3], dtype=torch.long)
        o_perm = torch.cat([o_v[:1, perm], o_v[1:, perm]], dim=0)
        m_perm = torch.cat([mask[:1, perm], mask[1:, perm]], dim=0)
        z_a = lw_head.score_pooled(q_v, o_v, mask, qt, qn)
        z_b = lw_head.score_pooled(q_v, o_perm, m_perm, qt, qn)
        inv_perm = torch.argsort(perm)
        self.assertLess((z_a[:, :3] - z_b[:, inv_perm[:3]]).abs().max().item(), 1e-5)

        z_a.sum().backward()
        self.assertIsNotNone(lw_head.listwise_alpha.grad)
        self.assertGreater(float(lw_head.listwise_alpha.grad.abs().sum().item()), 0.0)

        # NativeJointCosineHead keeps strictly 9 tensors & enforces scale >= 1.0
        nat = NativeJointCosineHead(hidden_size=16, width=12, init_scale=0.5)
        self.assertEqual(len(nat.state_dict()), 9)
        z_nat = nat.score_pooled(q_v, o_v, mask, qt, qn)
        self.assertLessEqual(float(z_nat[0, :3].abs().max().item()), 1.0001)  # cos * clamp(min=1.0) <= 1.0

        # Zero-WD audit covers listwise_alpha & global LayerScalarMix params
        class _Wrap(torch.nn.Module):
            def __init__(self, h):
                super().__init__()
                self.backbone = torch.nn.Linear(16, 16)
                self.head = h

        groups = build_optimizer_param_groups(_Wrap(lw_head), zero_wd_patterns=DEFAULT_ZERO_WD_PATTERNS)
        self.assertEqual(audit_zero_wd_names(groups, patterns=DEFAULT_ZERO_WD_PATTERNS), [])

        # DecisionConfig backward & forward serialization
        cfg = DecisionConfig(use_listwise_centering=True, scalar_mix_layer_indices=[17, 20, 23])
        reloaded = DecisionConfig.from_dict(cfg.to_dict())
        self.assertTrue(reloaded.use_listwise_centering)
        self.assertEqual(reloaded.scalar_mix_layer_indices, [17, 20, 23])


@unittest.skipUnless(_HAS_PYARROW, "PyArrow required")
class ToolRetHardNegativeSuiteTests(unittest.TestCase):
    def test_pack_disjointness_bm25_strata_offline_temp_and_parquet_parse(self) -> None:
        from testforge.training.train_from_scratch import load_tern_parquet_examples

        self.assertTrue(set(TRAIN_FAMILIES).isdisjoint(DEV_FAMILIES))
        self.assertTrue(set(TRAIN_FAMILIES).isdisjoint(CONFIRM_FAMILIES))
        self.assertTrue(set(DEV_FAMILIES).isdisjoint(CONFIRM_FAMILIES))

        with tempfile.TemporaryDirectory() as tmp:
            out = build_toolret_hardneg_pack(
                out_dir=tmp,
                train_queries=48,
                train_candidates=8,
                dev_queries=40,
                confirm_queries=40,
                eval_candidates=32,
                below10_frac=0.30,
                seed=1234,
            )
            self.assertEqual(out["files"]["train.parquet"]["rows"], 48)
            self.assertEqual(out["files"]["dev_32.parquet"]["rows"], 40)
            self.assertEqual(out["files"]["confirm_32.parquet"]["rows"], 40)

            # Check dev records verify both BM25 strata exist and nDCG is strictly non-trivial (< 100)
            dev_bm25 = out["bm25_baseline"]["dev"]
            self.assertGreater(dev_bm25["n_queries"], 0)
            self.assertIn("bm25_top10", dev_bm25["by_bm25_stratum"])
            self.assertIn("bm25_below10", dev_bm25["by_bm25_stratum"])
            self.assertEqual(dev_bm25["by_bm25_stratum"]["bm25_below10"]["ndcg_at_10_x100"], 0.0)
            self.assertLess(dev_bm25["ndcg_at_10_x100"], 90.0)

            # Zero quarantined through load_tern_parquet_examples + canonical JSON instructions
            ex, stats = load_tern_parquet_examples([Path(tmp) / "train.parquet"], render_format="lean_start")
            self.assertEqual(stats["quarantined_questions"], 0)
            self.assertEqual(stats["admitted_examples"], 48 * 8)
            parsed_instr = json.loads(ex[0]["question"].prompt)
            self.assertIn("candidate", parsed_instr)
            self.assertIn("task", parsed_instr)
            self.assertTrue(ex[0]["triplet_id"].startswith("train:"))

            # Check score_ranking_suite math
            dev_recs = [
                json.loads(line)
                for line in (Path(tmp) / "dev_records.jsonl").read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            oracle_probs = {
                r["query_id"]: {cid: (0.99 if r["qrels"][cid] > 0 else 0.01) for cid in r["scorable_ids"]}
                for r in dev_recs
            }
            oracle_score = score_ranking_suite(dev_recs, oracle_probs)
            self.assertEqual(oracle_score["ndcg_at_10_x100"], 100.0)
            self.assertEqual(oracle_score["hit_at_1"], 1.0)

            # Check offline cached-logit temperature mode evaluation
            rng = np.random.default_rng(7)
            fit_z = rng.normal(size=(60, 2)).tolist()
            fit_y = [[0.0, 1.0] if z[1] > z[0] else [1.0, 0.0] for z in fit_z]
            fit_t = [i % 3 for i in range(60)]
            eval_z = rng.normal(size=(45, 3)).tolist()
            eval_y = [[1.0, 0.0, 0.0] for _ in eval_z]
            eval_t = [i % 3 for i in range(45)]
            t_audit = evaluate_temperature_modes_offline(
                fit_logits=fit_z,
                fit_targets=fit_y,
                fit_q_types=fit_t,
                eval_logits=eval_z,
                eval_targets=eval_y,
                eval_q_types=eval_t,
            )
            for mode in ("unit", "global", "per_type", "type_width"):
                self.assertIn(mode, t_audit)
                self.assertIn("overall", t_audit[mode])
                self.assertIn("choice", t_audit[mode])

    def test_pack_shared_state_non_adjacent_duplicate_source_indices(self) -> None:
        from testforge.core.types import DecisionQuestion, OptionSpec
        from testforge.training.train_from_scratch import pretokenize_examples

        class _StubTok:
            def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
                return [abs(hash(w)) % 500 + 10 for w in text.split()] or [10]

        def _make_ex(state: str, qtext: str, y1: float) -> dict:
            q = DecisionQuestion(
                qid=qtext,
                kind="choice",
                prompt=qtext,
                options=[
                    OptionSpec(id="no", label="no"),
                    OptionSpec(id="yes", label="yes"),
                ],
                target_probs=[1.0 - y1, y1],
            )
            return {"state_text": state, "question": q, "triplet_id": "t0"}

        # q0 and q2 share state_A with distinct intermediate state_B at q1 (reproduces non-adjacent duplicate state)
        examples = [
            _make_ex("shared state alpha one two", "question zero", 1.0),
            _make_ex("distinct state beta three four", "question one", 0.0),
            _make_ex("shared state alpha one two", "question two", 0.0),
            _make_ex("distinct state gamma five six", "question three", 1.0),
        ]
        items, _ = pretokenize_examples(
            examples,
            _StubTok(),
            max_seq_len=512,
            pad_token_id=0,
            sep_token_id=2,
            bos_token_id=1,
            render_format="lean_start",
            layout="state_first",
            pack_shared_state=True,
            max_questions_per_seq=8,
        )
        # q0 and q2 get packed together ahead of q1, so positional iteration order is [0, 2, 1, 3], NOT [0, 1, 2, 3]
        mapped: list[int] = []
        for it in items:
            for tgt, src_idx in zip(it.resolved_targets, it.resolved_source_indices):
                self.assertIsNotNone(src_idx)
                assert src_idx is not None
                self.assertEqual(tgt, list(examples[src_idx]["question"].target_probs))
                mapped.append(src_idx)
        self.assertEqual(set(mapped), {0, 1, 2, 3})
        self.assertEqual(len(mapped), 4)
        self.assertNotEqual(mapped, [0, 1, 2, 3])


if __name__ == "__main__":
    unittest.main()
