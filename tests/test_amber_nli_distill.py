"""Unit & end-to-end tests for Amber logit caching, divergence audit, and triplet-margin distillation."""

from __future__ import annotations

import json
import math
import unittest

import numpy as np

from testforge.core.types import TYPE_CHOICE, DecisionConfig, DecisionQuestion, OptionSpec, softmax_np
from testforge.distill.amber_logit_distill import (
    AmberSpecialTokens,
    assemble_uni_seq,
    compute_teacher_divergence_audit,
    fit_lengths,
    option_orders,
    render_amber_state,
)
from testforge.training.train_from_scratch import (
    iter_triplet_collocated_batches,
    parse_tern_parquet_row,
    pretokenize_examples,
)

try:
    import torch
    import torch.nn as nn

    from testforge.distill.amber_logit_distill import AmberBatchLogitScorer, AmberUniModel
    from testforge.modeling.decision_model import TypedDecisionModel
    from testforge.training.losses import logit_distillation_loss, within_triplet_margin_loss
    from testforge.training.train_from_scratch import collate_tree_batch

    _HAS_TORCH = True
except ImportError:
    _HAS_TORCH = False


class _LocalTokenizer:
    cls_token_id = 1
    sep_token_id = 2
    mask_token_id = 3
    pad_token_id = 0

    def __init__(self) -> None:
        self._vocab: dict[str, int] = {}

    def _ids(self, text: str) -> list[int]:
        out: list[int] = []
        for tok in str(text).split():
            if tok not in self._vocab:
                self._vocab[tok] = 10 + (len(self._vocab) % 500)
            out.append(self._vocab[tok])
        return out or [10]

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        return self._ids(text)

    def __call__(self, texts: list[str], add_special_tokens: bool = False) -> dict[str, list[list[int]]]:
        return {"input_ids": [self._ids(t) for t in texts]}


class TestAmberNliPurePython(unittest.TestCase):
    def test_amber_state_fit_orders_and_uni_seq(self) -> None:
        rendered = render_amber_state({"claim": "C1", "count": 3})
        self.assertEqual(rendered, "claim: C1\ncount: 3")
        self.assertEqual(fit_lengths([5, 20, 4], budget=17), [5, 8, 4])
        self.assertEqual(option_orders(3, 2), [[0, 1, 2], [2, 1, 0]])
        sp = AmberSpecialTokens(cls=1, sep=2, mask=3, pad=0)
        seq = assemble_uni_seq([11, 12], [[21], [22, 23], [24]], [31, 32, 33, 34], sp, max_len=32)
        self.assertEqual(seq.ids[0], sp.cls)
        self.assertEqual(seq.ids[-1], sp.sep)
        self.assertEqual(len(seq.markers), 3)
        for m, (s, e) in zip(seq.markers, seq.spans):
            self.assertEqual(seq.ids[m], sp.mask)
            self.assertEqual(m + 1, s)
            self.assertGreater(e, s)

    def test_compute_teacher_divergence_audit_exact_metrics(self) -> None:
        # 2 complete triplets (6 rows); Amber errs on row 4 (contradicted -> not_mentioned),
        # while 3-teacher errs on row 2 (not_mentioned -> contradicted).
        labels = ["entailed", "contradicted", "not_mentioned"]
        gold_seq = ["entailed", "contradicted", "not_mentioned", "entailed", "contradicted", "not_mentioned"]
        tids = ["t0", "t0", "t0", "t1", "t1", "t1"]
        meta = [
            {"id": f"c{i}", "triplet_id": tids[i], "gold": gold_seq[i], "author": "rule", "mechanism": "neg"}
            for i in range(6)
        ]
        amber_logits = [
            [3.0, -1.5, -1.5],   # ok E
            [-1.5, 3.0, -1.5],   # ok C
            [-1.5, -1.5, 3.0],   # ok NM
            [2.5, -1.0, -1.5],   # ok E
            [-1.0, -0.2, 1.2],   # wrong: C -> NM!
            [-1.0, -1.0, 2.0],   # ok NM
        ]
        amber_records = []
        for i, z in enumerate(amber_logits):
            c = (np.asarray(z, dtype=np.float64) - np.mean(z)).tolist()
            p = softmax_np(c).tolist()
            amber_records.append(
                {
                    "id": f"c{i}",
                    "option_keys": labels,
                    "logits_mean": c,
                    "probs_order_avg": p,
                    "probs_from_mean_logits": p,
                }
            )
        three_t = [
            [0.95, 0.025, 0.025],
            [0.02, 0.96, 0.02],
            [0.05, 0.75, 0.20],   # wrong: NM -> C
            [0.90, 0.05, 0.05],
            [0.05, 0.90, 0.05],
            [0.02, 0.03, 0.95],
        ]
        audit = compute_teacher_divergence_audit(meta, amber_records, three_t, labels=labels)
        am = audit["overall_metrics"]["amber_probs_order_avg"]
        tm = audit["overall_metrics"]["three_teacher"]
        self.assertAlmostEqual(am["accuracy"], 5 / 6, places=4)
        self.assertAlmostEqual(tm["accuracy"], 5 / 6, places=4)
        self.assertEqual(am["contradicted_to_not_mentioned"]["count"], 1)
        self.assertEqual(tm["not_mentioned_to_contradicted"]["count"], 1)
        self.assertEqual(audit["triplet_metrics"]["complete_triplets"], 2)
        self.assertEqual(audit["triplet_metrics"]["amber"]["both_c_and_nm_correct"], 1)
        self.assertEqual(audit["divergence"]["amber_right_3teacher_wrong"], 1)
        self.assertEqual(audit["divergence"]["three_teacher_right_amber_wrong"], 1)
        self.assertEqual(audit["wclip_audit"]["amber"]["trigger_count"], 1)
        self.assertEqual(audit["wclip_audit"]["three_teacher"]["trigger_count"], 1)
        # T-sweep contains all 6 temperatures
        self.assertEqual(len(audit["temperature_sweep"]), 6)

    def test_triplet_collocation_keeps_triplets_intact_and_parses_teacher_cols(self) -> None:
        rows = []
        for t_idx in range(4):
            for lbl in ("entailed", "contradicted", "not_mentioned"):
                rows.append(
                    {
                        "id": f"id-{t_idx}-{lbl}",
                        "triplet_id": f"tr-{t_idx}",
                        "source_family": "fam",
                        "source": "src",
                        "state": {"claim": f"Claim {t_idx}", "document": f"Doc {t_idx} {lbl} " + "word " * (t_idx + 1)},
                        "questions": json.dumps(
                            {
                                "rel": {
                                    "type": "choice",
                                    "instructions": "Rel?",
                                    "criteria": {"entailed": "yes", "contradicted": "no", "not_mentioned": "unk"},
                                }
                            }
                        ),
                        "gold": json.dumps({"rel": {"choice": lbl, "probabilities": {lbl: 1.0}}}),
                        "teacher_probs": json.dumps({"rel": {"entailed": 0.6, "contradicted": 0.3, "not_mentioned": 0.1}}),
                        "teacher_logits": json.dumps({"rel": {"entailed": 1.2, "contradicted": 0.5, "not_mentioned": -0.7}}),
                    }
                )
        # Add 3 ungrouped rows
        for u in range(3):
            rows.append(
                {
                    "id": f"ung-{u}",
                    "source_family": "tool",
                    "source": "tool",
                    "state": "Tool request context",
                    "questions": json.dumps({"q": {"type": "noul", "instructions": "Call tool?", "criteria": {"true": "y", "false": "n"}}}),
                    "gold": json.dumps({"q": {"noul": 1.0}}),
                }
            )
        examples = []
        for r in rows:
            adm, q_cnt = parse_tern_parquet_row(r, render_format="lean_start")
            self.assertEqual(q_cnt, 0)
            examples.extend(adm)

        tok = _LocalTokenizer()
        items, _ = pretokenize_examples(examples, tok, max_seq_len=128, render_format="lean_start")
        self.assertEqual(len(items), 15)
        self.assertIsNotNone(items[0].teacher_logits)
        self.assertIsNone(items[-1].group_id)

        for seed in (1, 7, 19):
            batches = list(iter_triplet_collocated_batches(items, batch_size=6, shuffle=True, seed=seed))
            flat_count = sum(len(b) for b in batches)
            self.assertEqual(flat_count, 15)
            # Every triplet group must appear completely inside one single batch
            seen_batches_by_gid: dict[str, list[int]] = {}
            for bi, b in enumerate(batches):
                for it in b:
                    if it.group_id is not None:
                        seen_batches_by_gid.setdefault(it.group_id, []).append(bi)
            self.assertEqual(len(seen_batches_by_gid), 4)
            for gid, bis in seen_batches_by_gid.items():
                self.assertEqual(len(bis), 3)
                self.assertEqual(len(set(bis)), 1, msg=f"Triplet {gid} split across batches {bis}")


@unittest.skipUnless(_HAS_TORCH, "PyTorch not installed")
class TestAmberNliTorchLossesAndScorer(unittest.TestCase):
    def test_amber_uni_model_batched_order_symmetry(self) -> None:
        class _DummyEncCfg:
            model_type = "bert"
            _attn_implementation = "sdpa"

        class _DummyEncOut:
            def __init__(self, x: torch.Tensor) -> None:
                self.last_hidden_state = x

        class _DummyEnc(nn.Module):
            def __init__(self, hidden: int = 16) -> None:
                super().__init__()
                self.config = _DummyEncCfg()
                self.emb = nn.Embedding(600, hidden)

            def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor | None = None):
                return _DummyEncOut(self.emb(input_ids))

        torch.manual_seed(0)
        tok = _LocalTokenizer()
        enc = _DummyEnc(hidden=16)
        uni = AmberUniModel(enc, hidden=16, width=16, dropout=0.0).eval()
        scorer = AmberBatchLogitScorer(uni, tok, device=torch.device("cpu"), dtype=torch.float32, orders=2, token_budget=256)
        cases = [
            {
                "id": f"case-{i}",
                "state": {"claim": f"Claim number {i}", "document": "Shared document context " + "x " * (i * 2 + 1)},
                "instructions": "Classify relation",
                "option_keys": ["entailed", "contradicted", "not_mentioned"],
                "option_texts": ["Entails claim", "Contradicts claim", "Leaves claim undecided"],
            }
            for i in range(4)
        ]
        scored = scorer.score_cases(cases)
        self.assertEqual(len(scored), 4)
        for s in scored:
            self.assertEqual(len(s["logits_by_order"]), 2)
            self.assertAlmostEqual(sum(s["logits_mean"]), 0.0, places=5)
            self.assertAlmostEqual(sum(s["probs_order_avg"]), 1.0, places=5)
            self.assertTrue(all(math.isfinite(v) for v in s["logits_mean"]))

    def test_logit_distillation_modes_and_wclip(self) -> None:
        z_s = torch.tensor([[2.0, -1.0, 0.5], [1.0, -0.5, -0.5], [0.2, 1.1, -0.3]], dtype=torch.float32)
        gold = torch.tensor([[1.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=torch.float32)
        mask = torch.ones((3, 3), dtype=torch.bool)
        qt = torch.full((3,), TYPE_CHOICE, dtype=torch.long)
        qn = torch.full((3,), 3, dtype=torch.long)
        t_logits = torch.tensor([[3.0, -1.0, 0.2], [-2.0, 4.0, -1.0], [0.1, 0.9, -0.2]], dtype=torch.float32)  # row 1 wrong vs gold!
        has_t = torch.tensor([True, True, False], dtype=torch.bool)

        # zscore_logit_mse must be scale-invariant on student & teacher logits when alpha=1.0 across active teacher rows
        has_all = torch.tensor([True, True, True], dtype=torch.bool)
        l_z1, _ = logit_distillation_loss(
            z_s, gold, mask, qt, qn, teacher_logits=t_logits, has_teacher_logits=has_all,
            mode="zscore_logit_mse", alpha_kd=1.0, use_wclip=False
        )
        l_z2, _ = logit_distillation_loss(
            z_s * 5.0, gold, mask, qt, qn, teacher_logits=t_logits * 5.0, has_teacher_logits=has_all,
            mode="zscore_logit_mse", alpha_kd=1.0, use_wclip=False
        )
        self.assertAlmostEqual(float(l_z1.item()), float(l_z2.item()), places=4)

        # Mixed batch fallback check (row 2 has_teacher=False falls back to gold CE)
        _, stats_z = logit_distillation_loss(
            z_s, gold, mask, qt, qn, teacher_logits=t_logits, has_teacher_logits=has_t,
            mode="zscore_logit_mse", alpha_kd=1.0, use_wclip=False
        )
        self.assertAlmostEqual(stats_z["teacher_active_frac"], 2.0 / 3.0, places=4)

        # Centered & temp_kl & wclip_kd produce finite differentiable loss with W-Clip firing on row 1
        for m in ("temp_kl", "centered_logit_mse", "wclip_kd"):
            z_req = z_s.clone().requires_grad_(True)
            loss, st = logit_distillation_loss(
                z_req, gold, mask, qt, qn, teacher_logits=t_logits, has_teacher_logits=has_t,
                mode=m, alpha_kd=0.7, tau=2.0, use_wclip=True
            )
            loss.backward()
            self.assertTrue(torch.isfinite(loss))
            self.assertTrue(torch.isfinite(z_req.grad).all())
            self.assertGreater(st["wclip_triggered_frac"], 0.0)

    def test_within_triplet_margin_loss_exact_formula_and_gradient_direction(self) -> None:
        # Row 0: C (gold=1), Row 1: NM (gold=2) sharing group_id=0; Row 2: ungrouped (-1)
        z_s = torch.tensor(
            [
                [0.0, 0.4, 0.2],   # d_C: z_C - z_NM = +0.2
                [0.0, 0.1, 0.2],   # d_NM: z_C - z_NM = -0.1  => delta_S = 0.3
                [0.0, 5.0, -5.0],  # ungrouped: must have zero gradient
            ],
            dtype=torch.float32,
            requires_grad=True,
        )
        gold = torch.tensor([[0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0]], dtype=torch.float32)
        mask = torch.ones((3, 3), dtype=torch.bool)
        gids = torch.tensor([0, 0, -1], dtype=torch.long)

        loss, stats = within_triplet_margin_loss(
            z_s, gold, mask, gids, margin=2.0, w_gold_margin=1.0, w_teacher_margin=0.0, reduction="sum"
        )
        self.assertEqual(int(stats["triplet_pairs_active"]), 1)
        self.assertAlmostEqual(stats["mean_student_delta"], 0.3, places=5)
        expected = math.log(1.0 + math.exp(2.0 - 0.3))
        self.assertAlmostEqual(float(loss.item()), expected, places=5)

        loss.backward()
        # Gradient of loss w.r.t. z_C(d_C) is negative (pushes up), w.r.t. z_NM(d_C) is positive (pushes down)
        self.assertLess(float(z_s.grad[0, 1]), 0.0)
        self.assertGreater(float(z_s.grad[0, 2]), 0.0)
        # Reversed on d_NM: pushes z_C(d_NM) down, z_NM(d_NM) up
        self.assertGreater(float(z_s.grad[1, 1]), 0.0)
        self.assertLess(float(z_s.grad[1, 2]), 0.0)
        # Ungrouped row receives exactly zero gradient
        self.assertTrue(torch.allclose(z_s.grad[2], torch.zeros(3)))

        # With teacher margin + W-Clip when teacher agrees correctly
        z_t = torch.tensor([[0.0, 2.5, -1.0], [0.0, -1.5, 2.0], [0.0, 0.0, 0.0]], dtype=torch.float32)
        z_s2 = z_s.detach().clone().requires_grad_(True)
        loss2, st2 = within_triplet_margin_loss(
            z_s2, gold, mask, gids, teacher_logits=z_t, margin=2.0, w_gold_margin=1.0, w_teacher_margin=0.5, use_wclip=True
        )
        loss2.backward()
        self.assertGreater(st2["teacher_margin_loss"], 0.0)
        self.assertAlmostEqual(st2["mean_teacher_delta"], 7.0, places=4)

    def test_end_to_end_forward_and_backward_mixed_triplet_and_shared_state(self) -> None:
        class _MockCfg:
            model_type = "modernbert"
            hidden_size = 32
            num_hidden_layers = 2
            max_position_embeddings = 512

        class _MockOut:
            def __init__(self, x: torch.Tensor) -> None:
                self.last_hidden_state = x
                self.hidden_states = None

        class _MockBB(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.config = _MockCfg()
                self.emb = nn.Embedding(600, 32)
                self.proj = nn.Linear(32, 32)

            def forward(self, input_ids, position_ids=None, attention_mask=None, **kwargs):
                return _MockOut(self.proj(self.emb(input_ids)))

        torch.manual_seed(7)
        tok = _LocalTokenizer()
        # 1 triplet (3 rows with teacher_logits) + 2 shared-state questions without teacher logits
        examples = [
            {
                "row_id": f"t:{k}",
                "source_family": "nli",
                "triplet_id": "tr-A",
                "state_text": f"doc_{k} clause",
                "question": DecisionQuestion(
                    "rel",
                    "choice",
                    "Rel?",
                    [OptionSpec(o, o, o) for o in ("entailed", "contradicted", "not_mentioned")],
                    [1.0 if j == k else 0.0 for j in range(3)],
                ),
                "teacher_logits": [2.0 if j == k else -1.0 for j in range(3)],
                "teacher_probs": [0.8 if j == k else 0.1 for j in range(3)],
            }
            for k in range(3)
        ] + [
            {
                "row_id": f"s:{k}",
                "source_family": "contract",
                "state_text": " ".join(f"section_{i}" for i in range(25)),
                "question": DecisionQuestion(
                    f"q{k}",
                    "choice",
                    f"Clause {k}?",
                    [OptionSpec(o, o, o) for o in ("entailed", "contradicted", "not_mentioned")],
                    [1.0, 0.0, 0.0],
                ),
            }
            for k in range(2)
        ]
        items, vis = pretokenize_examples(examples, tok, max_seq_len=256, render_format="lean_start", pack_shared_state=True)
        self.assertEqual(len(items), 4)  # 3 singletons + 1 merged 2-question shared-state item
        self.assertGreater(vis["token_savings_frac"], 0.1)

        batch = collate_tree_batch(items, local_window_radius=128, pad_multiple=16, device=torch.device("cpu"))
        self.assertEqual(tuple(batch["targets"].shape)[0], 5)
        self.assertEqual(batch["group_ids"].tolist(), [0, 0, 0, -1, -1])
        self.assertEqual(batch["has_teacher_logits"].tolist(), [True, True, True, False, False])

        dec_cfg = DecisionConfig(backbone_id="mock", model_type="modernbert", sequence="tree", head_type="cosine", head_width=16)
        model = TypedDecisionModel(_MockBB(), dec_cfg)
        s_logits = model.forward_tree_batch(batch)
        kd_sum, kd_st = logit_distillation_loss(
            s_logits,
            batch["targets"],
            batch["opt_valid"],
            batch["q_types"],
            batch["q_num_opts"],
            teacher_probs=batch["teacher_probs"],
            has_teacher_probs=batch["has_teacher_probs"],
            teacher_logits=batch["teacher_logits"],
            has_teacher_logits=batch["has_teacher_logits"],
            mode="zscore_logit_mse",
            alpha_kd=0.5,
            use_wclip=True,
        )
        m_sum, m_st = within_triplet_margin_loss(
            s_logits,
            batch["targets"],
            batch["opt_valid"],
            batch["group_ids"],
            teacher_logits=batch["teacher_logits"],
            has_teacher_logits=batch["has_teacher_logits"],
            w_gold_margin=1.0,
            w_teacher_margin=0.25,
            use_wclip=True,
        )
        self.assertEqual(int(m_st["triplet_pairs_active"]), 3)
        self.assertAlmostEqual(kd_st["teacher_active_frac"], 3.0 / 5.0, places=5)
        total = kd_sum / 5.0 + m_sum / 3.0
        total.backward()
        self.assertTrue(torch.isfinite(total))


if __name__ == "__main__":
    unittest.main()
