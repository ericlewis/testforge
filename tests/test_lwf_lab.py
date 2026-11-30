"""Unit tests for LwF anchor KL, lower-layer freeze, and TIES-DSBM merging."""

from __future__ import annotations

import importlib.util
import tempfile
import unittest
from pathlib import Path

import numpy as np

from testforge.training.dsbm_tournament import (
    _load_safetensors_np_pure,
    _save_safetensors_np_pure,
)
from testforge.training.lwf_lab import (
    LwFTrainConfig,
    compute_anchor_kl_loss,
    compute_sliced_distill_and_lwf_loss,
    freeze_model_below_layer,
    ties_dsbm_merge,
)

_HAS_TORCH = importlib.util.find_spec("torch") is not None


class TestLwFLab(unittest.TestCase):
    @unittest.skipUnless(_HAS_TORCH, "torch not installed locally (verified on GPU host)")
    def test_compute_anchor_kl_loss_masked_to_replay_rows(self) -> None:
        import torch

        anchor_logits = torch.tensor(
            [
                [2.0, -1.0, 0.0, 0.0],
                [3.0, -2.0, 0.0, 0.0],
            ],
            dtype=torch.float32,
        )
        opt_mask = torch.tensor(
            [
                [True, True, False, False],
                [True, True, False, False],
            ]
        )
        self.assertAlmostEqual(
            float(
                compute_anchor_kl_loss(
                    anchor_logits.clone(),
                    anchor_logits,
                    opt_mask,
                    torch.tensor([False, True]),
                    tau=2.0,
                ).item()
            ),
            0.0,
            places=6,
        )
        shifted_target = anchor_logits.clone()
        shifted_target[0, 0] = -4.0
        self.assertAlmostEqual(
            float(
                compute_anchor_kl_loss(
                    shifted_target,
                    anchor_logits,
                    opt_mask,
                    torch.tensor([False, True]),
                    tau=2.0,
                ).item()
            ),
            0.0,
            places=6,
        )
        shifted_replay = anchor_logits.clone()
        shifted_replay[1, 0] = -4.0
        self.assertGreater(
            float(
                compute_anchor_kl_loss(
                    shifted_replay,
                    anchor_logits,
                    opt_mask,
                    torch.tensor([False, True]),
                    tau=2.0,
                ).item()
            ),
            0.5,
        )
        self.assertAlmostEqual(
            float(
                compute_anchor_kl_loss(
                    shifted_replay,
                    anchor_logits,
                    opt_mask,
                    torch.tensor([False, False]),
                ).item()
            ),
            0.0,
            places=6,
        )

    @unittest.skipUnless(_HAS_TORCH, "torch not installed locally (verified on GPU host)")
    def test_freeze_model_below_layer(self) -> None:
        import torch
        import torch.nn as nn

        class Dummy(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.backbone = nn.Module()
                self.backbone.embed_tokens = nn.Parameter(torch.zeros(4, 4))
                self.backbone.layers = nn.ModuleList([nn.Linear(4, 4) for _ in range(4)])
                self.head = nn.Linear(4, 2)

        m = Dummy()
        frozen = freeze_model_below_layer(m, 2)
        self.assertGreater(len(frozen), 0)
        self.assertFalse(m.backbone.embed_tokens.requires_grad)
        self.assertFalse(m.backbone.layers[0].weight.requires_grad)
        self.assertFalse(m.backbone.layers[1].weight.requires_grad)
        self.assertTrue(m.backbone.layers[2].weight.requires_grad)
        self.assertTrue(m.backbone.layers[3].weight.requires_grad)
        self.assertTrue(m.head.weight.requires_grad)

    def test_ties_dsbm_merge_preserves_lower_layers_and_cancels_opposing_deltas(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            anc = root / "anchor"
            d1 = root / "donor1"
            d2 = root / "donor2"
            out = root / "merged"
            for d in (anc, d1, d2):
                d.mkdir()
            (anc / "config.json").write_text('{"ok": true}\n', encoding="utf-8")

            enc_dt = {"embed_tokens.weight": "BF16", "layers.0.weight": "BF16", "layers.14.weight": "BF16"}
            base_enc = {
                "embed_tokens.weight": np.ones((2, 2), dtype=np.float32),
                "layers.0.weight": np.ones((2, 2), dtype=np.float32),
                "layers.14.weight": np.zeros((2, 2), dtype=np.float32),
            }
            d1_enc = {
                "embed_tokens.weight": np.full((2, 2), 5.0, dtype=np.float32),
                "layers.0.weight": np.full((2, 2), 5.0, dtype=np.float32),
                "layers.14.weight": np.array([[2.0, 0.0], [0.0, 4.0]], dtype=np.float32),
            }
            d2_enc = {
                "embed_tokens.weight": np.full((2, 2), 9.0, dtype=np.float32),
                "layers.0.weight": np.full((2, 2), 9.0, dtype=np.float32),
                "layers.14.weight": np.array([[2.0, 0.0], [0.0, -1.0]], dtype=np.float32),
            }
            head_dt = {"head.w": "F32"}
            base_head = {"head.w": np.zeros((2, 2), dtype=np.float32)}
            d1_head = {"head.w": np.full((2, 2), 2.0, dtype=np.float32)}
            d2_head = {"head.w": np.full((2, 2), 2.0, dtype=np.float32)}

            _save_safetensors_np_pure(base_enc, anc / "model.safetensors", enc_dt)
            _save_safetensors_np_pure(d1_enc, d1 / "model.safetensors", enc_dt)
            _save_safetensors_np_pure(d2_enc, d2 / "model.safetensors", enc_dt)
            _save_safetensors_np_pure(base_head, anc / "joint_head.safetensors", head_dt)
            _save_safetensors_np_pure(d1_head, d1 / "joint_head.safetensors", head_dt)
            _save_safetensors_np_pure(d2_head, d2 / "joint_head.safetensors", head_dt)

            ties_dsbm_merge(
                anc,
                [(d1, 0.25), (d2, 0.25)],
                split_layer=12,
                lo_alpha=0.0,
                trim_density=1.0,
                sign_consensus=True,
                head_anchor_weight=0.80,
                out_dir=out,
            )
            self.assertTrue((out / "config.json").is_file())
            m_enc, m_dt = _load_safetensors_np_pure(out / "model.safetensors")
            m_head, _ = _load_safetensors_np_pure(out / "joint_head.safetensors")
            self.assertEqual(m_dt["layers.14.weight"], "BF16")
            self.assertTrue(np.allclose(m_enc["embed_tokens.weight"], np.ones((2, 2))))
            self.assertTrue(np.allclose(m_enc["layers.0.weight"], np.ones((2, 2))))
            self.assertAlmostEqual(float(m_enc["layers.14.weight"][0, 0]), 1.0, places=3)
            self.assertAlmostEqual(float(m_enc["layers.14.weight"][1, 1]), 1.0, places=3)
            self.assertAlmostEqual(float(m_head["head.w"][0, 0]), 0.40, places=4)

    @unittest.skipUnless(_HAS_TORCH, "torch not installed locally (verified on GPU host)")
    def test_pure_lwf_zero_replay_kd_preserves_anchor_with_zero_grad(self) -> None:
        import torch

        anchor_logits = torch.tensor(
            [[2.0, -1.0, 0.0, 0.0], [1.5, 0.5, 0.0, 0.0]],
            dtype=torch.float32,
        )
        student_logits = anchor_logits.clone().detach().requires_grad_(True)
        batch_d = {
            "targets": torch.tensor([[0.0, 1.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]], dtype=torch.float32),
            "opt_valid": torch.tensor([[True, True, False, False], [True, True, False, False]]),
            "q_types": torch.tensor([0, 0], dtype=torch.long),
            "q_num_opts": torch.tensor([2, 2], dtype=torch.long),
        }
        base_loss, lwf_term = compute_sliced_distill_and_lwf_loss(
            student_logits,
            batch_d,
            torch.tensor([True, True]),
            anchor_logits,
            distill_mode="temp_kl",
            beta_lwf=1.5,
            tau_lwf=2.0,
            replay_kd_weight=0.0,
        )
        tot = base_loss + 1.5 * lwf_term
        tot.backward()
        self.assertAlmostEqual(float(base_loss.item()), 0.0, places=6)
        self.assertAlmostEqual(float(lwf_term.item()), 0.0, places=6)
        self.assertTrue(torch.allclose(student_logits.grad, torch.zeros_like(student_logits), atol=1e-6))

    def test_config_defaults(self) -> None:
        cfg = LwFTrainConfig()
        d = cfg.to_dict()
        self.assertEqual(d["beta_lwf"], 0.35)
        self.assertEqual(d["replay_kd_weight"], 1.0)
        self.assertEqual(d["distill_mode"], "temp_kl")


if __name__ == "__main__":
    unittest.main()
