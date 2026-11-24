"""Tests for right-padded Tree layouts (`qo_first`, `q_state_o`), choice permutation, and encoder-only souping."""

from __future__ import annotations

import hashlib
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from testforge.core.types import TYPE_CHOICE, DecisionConfig, DecisionQuestion, OptionSpec
from testforge.modeling.sequence import (
    BLOCK_OPTION,
    BLOCK_PAD,
    BLOCK_QUESTION,
    BLOCK_STATE,
    build_dense_tree_mask_np,
    build_prefix_tree_sequence,
)
from testforge.training.encoder_soup import soup_encoder_only_on_disk
from testforge.training.train_from_scratch import pretokenize_examples

try:
    import torch
    import torch.nn as nn
    from safetensors.numpy import save_file as np_save_safetensors

    from testforge.modeling.decision_model import TypedDecisionModel
    from testforge.training.ema_merge import DualEDM2PowerEMA
    from testforge.training.losses import build_optimizer_param_groups, logit_distillation_loss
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


class TestLayoutsAndPermutation(unittest.TestCase):
    def test_right_padding_and_qo_first_local_window_visibility(self) -> None:
        state_long = list(range(100, 600))  # 500 tokens
        q_toks = [11, 12, 13]
        opts = [[21, 22], [31, 32, 33], [41, 42]]

        for layout in ("state_first", "qo_first", "q_state_o"):
            seq = build_prefix_tree_sequence(
                state_long,
                [q_toks],
                [opts],
                max_seq_len=600,
                pad_token_id=0,
                pad_multiple=32,
                bos_token_id=1,
                sep_token_id=2,
                layout=layout,  # type: ignore[arg-type]
            )
            ul = seq.unpadded_len
            # Strict right-padding invariant across all layouts
            self.assertGreater(len(seq.input_ids), ul)
            self.assertTrue(np.all(seq.block_kind[:ul] != BLOCK_PAD))
            self.assertTrue(np.all(seq.block_kind[ul:] == BLOCK_PAD))
            # Shared logical RoPE offset across all sibling options
            opt_lpos0 = [int(seq.logical_pos[s]) for s, _ in seq.option_spans[0]]
            self.assertEqual(len(set(opt_lpos0)), 1)

            if layout == "qo_first":
                # Q and O sit immediately after [BOS], inside local window 128 of STATE opening tokens!
                self.assertEqual(int(seq.input_ids[0]), 1)
                self.assertEqual(int(seq.block_kind[1]), BLOCK_QUESTION)
                q_s, _ = seq.question_spans[0]
                self.assertEqual(int(seq.logical_pos[q_s]), 2)  # [BOS]=0, [SEP]=1, Q[0]=2
                mask = build_dense_tree_mask_np(seq, local_window_radius=128)
                state_pos = np.where(seq.block_kind == BLOCK_STATE)[0]
                first_body_state_idx = int(state_pos[1])  # immediately after Q+O
                o_s, o_e = seq.option_spans[0][0]
                self.assertTrue(bool(mask[o_s:o_e, first_body_state_idx].any()))
                self.assertTrue(bool(mask[q_s, first_body_state_idx]))

            if layout == "q_state_o":
                first_q = int(seq.question_spans[0][0])
                first_o = int(seq.option_spans[0][0][0])
                state_pos = np.where(seq.block_kind[:ul] == BLOCK_STATE)[0]
                body_state = state_pos[state_pos > 0]
                self.assertLess(first_q, int(body_state[0]))
                self.assertGreater(first_o, int(body_state[-1]))

    def test_permute_choice_options_only_affects_choice(self) -> None:
        tok = _ToyTok()
        ex_choice = {
            "row_id": "c1",
            "source_family": "f",
            "triplet_id": "t1",
            "state_text": "Doc text body",
            "question": DecisionQuestion(
                "q",
                "choice",
                "Pick",
                [OptionSpec("E", "E", "entailed"), OptionSpec("C", "C", "contradicted"), OptionSpec("N", "N", "not mentioned")],
                [0.1, 0.7, 0.2],
            ),
            "teacher_logits": [-1.0, 2.0, 0.0],
        }
        ex_score = {
            "row_id": "s1",
            "source_family": "f",
            "state_text": "Doc text body",
            "question": DecisionQuestion(
                "s",
                "score",
                "Rate",
                [OptionSpec("0", "0", "low"), OptionSpec("1", "1", "mid"), OptionSpec("2", "2", "high")],
                [0.1, 0.2, 0.7],
            ),
        }
        base_items, _ = pretokenize_examples(
            [ex_choice, ex_score], tok, max_seq_len=256, bos_token_id=1, sep_token_id=2,
            render_format="lean_start", layout="qo_first", permute_choice_options=False, seed=42
        )
        # Find a seed that produces a non-identity permutation on 3 choices
        perm_items, _ = pretokenize_examples(
            [ex_choice, ex_score], tok, max_seq_len=256, bos_token_id=1, sep_token_id=2,
            render_format="lean_start", layout="qo_first", permute_choice_options=True, seed=7
        )
        # Choice targets + teacher_logits stay paired cleanly, while Score stays strictly untouched
        self.assertNotEqual(perm_items[0].target_probs, base_items[0].target_probs)
        self.assertEqual(sorted(perm_items[0].target_probs), sorted(base_items[0].target_probs))
        self.assertEqual(
            perm_items[0].target_probs.index(0.7),
            perm_items[0].teacher_logits.index(2.0),  # type: ignore[union-attr]
        )
        self.assertEqual(perm_items[1].target_probs, [0.1, 0.2, 0.7])
        self.assertEqual(perm_items[1].seq.input_ids.tolist(), base_items[1].seq.input_ids.tolist())


@unittest.skipUnless(_HAS_TORCH, "PyTorch / safetensors not installed")
class TestLayoutsAndEncoderSoupTorch(unittest.TestCase):
    def _make_mock_model(self, head_type: str = "cosine") -> TypedDecisionModel:
        class _Cfg:
            model_type = "modernbert"
            hidden_size = 32
            num_hidden_layers = 2
            max_position_embeddings = 512

        class _Out:
            def __init__(self, last_hidden_state: torch.Tensor, hidden_states=None) -> None:
                self.last_hidden_state = last_hidden_state
                self.hidden_states = hidden_states

        class _BB(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.config = _Cfg()
                self.emb = nn.Embedding(600, 32)
                self.proj = nn.Linear(32, 32)

            def forward(self, input_ids, position_ids=None, attention_mask=None, output_hidden_states=False, **kwargs):
                h0 = self.emb(input_ids)
                h1 = self.proj(h0)
                hs = (h0, h1, h1) if output_hidden_states else None
                return _Out(h1, hs)

        dec_cfg = DecisionConfig(
            backbone_id="mock",
            model_type="modernbert",
            sequence="tree",
            head_type=head_type,  # type: ignore[arg-type]
            head_width=16,
            sab_heads=4,
            sab_ffn=32,
            scalar_mix_stride=1,
        )
        return TypedDecisionModel(_BB(), dec_cfg)

    def test_zero_flip_permutation_invariance_on_qo_first_and_q_state_o(self) -> None:
        torch.manual_seed(0)
        tok = _ToyTok()
        from testforge.training.train_from_scratch import verify_prefix_tree_permutation_invariance

        for head_t in ("cosine", "hybrid_sab"):
            m = self._make_mock_model(head_t).eval()
            for lay in ("qo_first", "q_state_o"):
                res = verify_prefix_tree_permutation_invariance(
                    m, tok, pad_token_id=0, sep_token_id=2, device=torch.device("cpu"),
                    attention_mode="tree", layout=lay, bos_token_id=1
                )
                self.assertFalse(res["winner_flipped"], msg=f"Failed {head_t} {lay}")
                self.assertLess(res["max_abs_logit_diff"], 1e-4)

    def test_soup_encoder_only_preserves_unaveraged_head(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            c0 = root / "seed0"
            c1 = root / "seed1"
            out = root / "souped"
            c0.mkdir()
            c1.mkdir()

            w0 = {"encoder.w": np.array([[1.0, 3.0]], dtype=np.float32), "encoder.b": np.array([2.0], dtype=np.float32)}
            w1 = {"encoder.w": np.array([[5.0, 7.0]], dtype=np.float32), "encoder.b": np.array([6.0], dtype=np.float32)}
            np_save_safetensors(w0, str(c0 / "model.safetensors"))
            np_save_safetensors(w1, str(c1 / "model.safetensors"))

            jh0 = {"q_proj.weight": np.array([[10.0, 20.0]], dtype=np.float32), "logit_scale": np.array(2.5, dtype=np.float32)}
            jh1 = {"q_proj.weight": np.array([[-10.0, -20.0]], dtype=np.float32), "logit_scale": np.array(0.5, dtype=np.float32)}
            np_save_safetensors(jh0, str(c0 / "joint_head.safetensors"))
            np_save_safetensors(jh1, str(c1 / "joint_head.safetensors"))
            torch.save({"q": torch.tensor([1.0, 2.0])}, c0 / "decision_head.pt")
            torch.save({"q": torch.tensor([99.0, 99.0])}, c1 / "decision_head.pt")
            (c0 / "decision_config.json").write_text('{"layout":"qo_first"}', encoding="utf-8")
            (c1 / "decision_config.json").write_text('{"layout":"qo_first"}', encoding="utf-8")

            sha_head0 = hashlib.sha256((c0 / "decision_head.pt").read_bytes()).hexdigest()
            sha_jh0 = hashlib.sha256((c0 / "joint_head.safetensors").read_bytes()).hexdigest()

            manifest = soup_encoder_only_on_disk([c0, c1], head_source_index=0, out_dir=out)
            self.assertFalse(manifest["head_averaged"])
            self.assertEqual(manifest["averaged_backbone_tensors"], 2)
            self.assertEqual(manifest["preserved_head_files"]["decision_head.pt"]["sha256"], sha_head0)
            self.assertEqual(manifest["preserved_head_files"]["joint_head.safetensors"]["sha256"], sha_jh0)

            from testforge.training.task_vector_merge import _load_safetensors_np

            out_bb = _load_safetensors_np(out / "model.safetensors")
            np.testing.assert_allclose(out_bb["encoder.w"], np.array([[3.0, 5.0]], dtype=np.float32), rtol=1e-6)
            np.testing.assert_allclose(out_bb["encoder.b"], np.array([4.0], dtype=np.float32), rtol=1e-6)
            out_jh = _load_safetensors_np(out / "joint_head.safetensors")
            np.testing.assert_allclose(out_jh["q_proj.weight"], jh0["q_proj.weight"], rtol=1e-7)

    def test_frozen_backbone_calibration_updates_head_only_with_ema(self) -> None:
        torch.manual_seed(3)
        tok = _ToyTok()
        for head_t in ("cosine", "hybrid_sab"):
            m = self._make_mock_model(head_t)
            for p in m.backbone.parameters():
                p.requires_grad_(False)
            bb_before = {k: v.detach().clone() for k, v in m.backbone.state_dict().items()}

            pg = build_optimizer_param_groups(m, encoder_lr=1e-5, head_lr=1e-2)
            opt = torch.optim.AdamW([{k: v for k, v in g.items() if k != "param_names"} for g in pg])
            ema = DualEDM2PowerEMA(m, gammas=(16.97, 6.94))

            ex = [
                {
                    "row_id": f"r{i}",
                    "source_family": "cal",
                    "state_text": f"contract clause {i} governs notice period",
                    "question": DecisionQuestion(
                        "q", "choice", "Relation?",
                        [OptionSpec(o, o, o) for o in ("entailed", "contradicted", "not_mentioned")],
                        [1.0 if i % 3 == j else 0.0 for j in range(3)],
                    ),
                    "teacher_probs": [0.85 if i % 3 == j else 0.075 for j in range(3)],
                }
                for i in range(4)
            ]
            items, _ = pretokenize_examples(ex, tok, max_seq_len=128, bos_token_id=1, sep_token_id=2, render_format="lean_start", layout="qo_first")
            batch = collate_tree_batch(items, local_window_radius=128, pad_multiple=16, device=torch.device("cpu"))

            opt.zero_grad()
            logits = m.forward_tree_batch(batch)
            loss_sum, _ = logit_distillation_loss(
                logits, batch["targets"], batch["opt_valid"], batch["q_types"], batch["q_num_opts"],
                teacher_probs=batch["teacher_probs"], has_teacher_probs=batch["has_teacher_probs"],
                mode="temp_kl", alpha_kd=0.7, tau=1.5, w_brier=0.25, reduction="sum",
            )
            (loss_sum / 4.0).backward()
            for p in m.backbone.parameters():
                self.assertIsNone(p.grad)
            head_grads = [p.grad for p in m.head.parameters() if p.grad is not None]
            self.assertGreater(len(head_grads), 0)
            self.assertTrue(any(float(g.abs().sum().item()) > 0.0 for g in head_grads))
            opt.step()
            ema.update(m)

            for k, v0 in bb_before.items():
                self.assertTrue(torch.equal(v0, m.backbone.state_dict()[k]))


if __name__ == "__main__":
    unittest.main()
