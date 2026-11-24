"""Tests for BF16-safe span heads, O(B*L*H) cumsum span pooling, affine-free LN, and option bucketing."""

from __future__ import annotations

import unittest
from types import SimpleNamespace

from testforge.core.types import TYPE_CHOICE, DecisionConfig, DecisionQuestion, OptionSpec
from testforge.training.train_from_scratch import pretokenize_examples

try:
    import torch
    import torch.nn as nn

    from testforge.modeling.decision_model import TypedDecisionModel
    from testforge.modeling.heads import (
        CosineSpanHead,
        HybridSetAttentionHead,
        NativeJointCosineHead,
        fast_spans_of,
    )
    from testforge.training.train_from_scratch import collate_tree_batch

    _HAS_TORCH = True
except ImportError:
    _HAS_TORCH = False


class _ToyTok:
    cls_token_id = 1
    sep_token_id = 2
    bos_token_id = 1
    pad_token_id = 0

    def __init__(self) -> None:
        self._v: dict[str, int] = {}

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        out: list[int] = []
        for w in str(text).split():
            if w not in self._v:
                self._v[w] = 10 + (len(self._v) % 500)
            out.append(self._v[w])
        return out or [10]


@unittest.skipUnless(_HAS_TORCH, "PyTorch not installed")
class TestCosineHeadRepairs(unittest.TestCase):
    def test_pure_bf16_heads_and_cumsum_score_spans_fp32_parity(self) -> None:
        torch.manual_seed(0)
        b_sz, seq_len, h_dim = 2, 20, 32
        hidden = torch.randn(b_sz, seq_len, h_dim, dtype=torch.float32)
        spans = torch.tensor(
            [
                [
                    [[1, 4], [5, 8], [9, 13], [0, 0]],
                    [[2, 6], [7, 10], [11, 14], [15, 19]],
                ],
                [
                    [[1, 5], [6, 9], [10, 14], [0, 0]],
                    [[0, 0], [0, 0], [0, 0], [0, 0]],
                ],
            ],
            dtype=torch.long,
        )

        # Compare FP32 NativeJointCosineHead.score_spans (cumsum) vs dense mask pooling + score_pooled
        nj_fp32 = NativeJointCosineHead(hidden_size=h_dim, width=24)
        out_cumsum = nj_fp32.score_spans(hidden, spans)
        self.assertEqual(out_cumsum.dtype, torch.float32)

        pos = torch.arange(seq_len)
        s0, e0 = spans.flatten(1, 2).unbind(-1)
        inside = (pos >= s0.unsqueeze(-1)) & (pos < e0.unsqueeze(-1))
        pooled_dense = ((inside.float() @ hidden) / (e0 - s0).clamp_min(1).unsqueeze(-1).float()).view(b_sz, 2, 4, h_dim)
        opt_mask = (spans[:, :, 1:, 1] > spans[:, :, 1:, 0]).reshape(b_sz * 2, 3)
        out_dense = nj_fp32.score_pooled(
            pooled_dense[:, :, 0, :].reshape(b_sz * 2, h_dim),
            pooled_dense[:, :, 1:, :].reshape(b_sz * 2, 3, h_dim),
            opt_mask,
            torch.zeros(b_sz * 2, dtype=torch.long),
            opt_mask.sum(-1).clamp_min(1),
        ).view(b_sz, 2, 3)
        self.assertLess(float((out_cumsum - out_dense).abs().max().item()), 1e-5)

        # Pure BF16 cast across all 3 heads + score_spans: FP32 outputs, zero dtype mismatch, finite grads
        hidden_bf16 = hidden.to(torch.bfloat16)
        q_v = torch.randn(4, h_dim, dtype=torch.bfloat16)
        o_v = torch.randn(4, 3, h_dim, dtype=torch.bfloat16)
        om = torch.tensor([[True, True, False], [True, True, True], [True, True, False], [True, True, True]])
        qt = torch.full((4,), TYPE_CHOICE, dtype=torch.long)
        qn = om.sum(dim=-1)

        for head in (
            CosineSpanHead(h_dim, width=24, use_post_layernorm=True),
            NativeJointCosineHead(h_dim, width=24),
            HybridSetAttentionHead(h_dim, num_layers=2, width=24, sab_heads=4, sab_ffn=48, use_scalar_mix=False),
        ):
            head.to(torch.bfloat16)
            out = head.score_pooled(q_v, o_v, om, qt, qn)
            self.assertEqual(out.dtype, torch.float32)
            self.assertTrue(torch.isfinite(out).all())
            out.sum().backward()
            for p in head.parameters():
                if p.grad is not None:
                    self.assertTrue(torch.isfinite(p.grad).all())

        nj_bf16 = NativeJointCosineHead(h_dim, width=24).to(torch.bfloat16)
        sp_out = nj_bf16.score_spans(hidden_bf16, spans)
        self.assertEqual(sp_out.dtype, torch.float32)
        sp_out.sum().backward()
        self.assertTrue(torch.isfinite(nj_bf16.logit_scale.grad))

        cs_bf16 = CosineSpanHead(h_dim, width=24, use_post_layernorm=True).to(torch.bfloat16)
        cs_sp_out = cs_bf16.score_spans(hidden_bf16, spans)
        self.assertEqual(cs_sp_out.dtype, torch.float32)

    def test_cosine_head_post_layernorm_has_zero_redundant_affine_params(self) -> None:
        h = CosineSpanHead(hidden_size=32, width=16, use_post_layernorm=True)
        self.assertIsNone(h.q_proj.bias)
        self.assertIsNone(h.o_proj.bias)
        self.assertIsNotNone(h.q_post_ln)
        self.assertFalse(h.q_post_ln.elementwise_affine)  # type: ignore[union-attr]
        self.assertEqual(sum(1 for _ in h.q_post_ln.parameters()), 0)  # type: ignore[union-attr]
        self.assertEqual(sum(1 for _ in h.o_post_ln.parameters()), 0)  # type: ignore[union-attr]

    def test_fast_spans_of_bucketing_and_coordinates(self) -> None:
        records = [
            SimpleNamespace(
                questions=[
                    SimpleNamespace(question_span=(1, 5), option_spans=[(6, 9), (10, 12)]),
                    SimpleNamespace(question_span=(13, 16), option_spans=[(17, 19), (20, 22), (23, 27)]),
                ]
            ),
            SimpleNamespace(
                questions=[
                    SimpleNamespace(question_span=(2, 4), option_spans=[(5, 8), (9, 14)]),
                ]
            ),
        ]
        spans = fast_spans_of(records, bucket_multiple=4)
        self.assertEqual(tuple(spans.shape), (2, 4, 5, 2))  # Q=4, 1+O=5 (O padded to 4)
        self.assertEqual(spans[0, 1, 0].tolist(), [13, 16])
        self.assertEqual(spans[0, 1, 3].tolist(), [23, 27])
        self.assertEqual(spans[1, 0, 2].tolist(), [9, 14])
        self.assertEqual(spans[1, 1, 0].tolist(), [0, 0])

    def test_forward_tree_batch_cumsum_matches_mask_bmm_and_option_bucketing(self) -> None:
        class _Cfg:
            model_type = "modernbert"
            hidden_size = 32
            num_hidden_layers = 2
            max_position_embeddings = 512

        class _Out:
            def __init__(self, x: torch.Tensor) -> None:
                self.last_hidden_state = x
                self.hidden_states = None

        class _BB(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.config = _Cfg()
                self.emb = nn.Embedding(600, 32)
                self.proj = nn.Linear(32, 32)

            def forward(self, input_ids, position_ids=None, attention_mask=None, **kwargs):
                return _Out(self.proj(self.emb(input_ids)))

        torch.manual_seed(4)
        tok = _ToyTok()
        examples = [
            {
                "row_id": f"r:{i}",
                "source_family": "s",
                "state_text": "Shared contract clause text across questions",
                "question": DecisionQuestion(
                    f"q{i}",
                    "choice",
                    f"Clause question {i}?",
                    [OptionSpec(o, o, f"opt {o}") for o in ("entailed", "contradicted", "not_mentioned")],
                    [1.0 if j == i % 3 else 0.0 for j in range(3)],
                ),
            }
            for i in range(3)
        ] + [
            {
                "row_id": "r:solo",
                "source_family": "solo",
                "state_text": "Separate shorter context",
                "question": DecisionQuestion(
                    "qs",
                    "noul",
                    "Applies?",
                    [OptionSpec("false", "false", "no"), OptionSpec("true", "true", "yes")],
                    [0.2, 0.8],
                ),
            }
        ]
        items, _ = pretokenize_examples(
            examples, tok, max_seq_len=256, pad_token_id=0, sep_token_id=2, bos_token_id=1,
            render_format="lean_start", layout="qo_first", pack_shared_state=True, max_questions_per_seq=8
        )
        batch = collate_tree_batch(
            items, local_window_radius=128, pad_multiple=16, option_pad_multiple=4, device=torch.device("cpu")
        )
        self.assertEqual(tuple(batch["opt_valid"].shape), (4, 4))  # 3 options bucketed up to 4
        self.assertIn("q_spans", batch)
        self.assertIn("opt_spans", batch)

        for head_t in ("cosine", "native_cosine"):
            dec_cfg = DecisionConfig(backbone_id="mock", model_type="modernbert", sequence="tree", head_type=head_t, head_width=16)  # type: ignore[arg-type]
            m = TypedDecisionModel(_BB(), dec_cfg).eval()
            out_cumsum = m.forward_tree_batch(batch)
            batch_no_spans = {k: v for k, v in batch.items() if k not in ("q_spans", "opt_spans")}
            out_bmm = m.forward_tree_batch(batch_no_spans)
            self.assertLess(float((out_cumsum - out_bmm).abs().max().item()), 1e-5)
            self.assertTrue(torch.all(out_cumsum[:, 3] == -1e4))


if __name__ == "__main__":
    unittest.main()
