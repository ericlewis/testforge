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
    average_permuted_choice_predictions,
    compute_anchor_kl_loss,
    compute_sliced_distill_and_lwf_loss,
    freeze_model_below_layer,
    pack_length_bucketed_batches,
    resolve_collate_attention_mode,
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

    def test_resolve_collate_attention_mode(self) -> None:
        self.assertEqual(resolve_collate_attention_mode("sequential"), "flat")
        self.assertEqual(resolve_collate_attention_mode("flat"), "flat")
        self.assertEqual(resolve_collate_attention_mode("tree"), "tree")
        self.assertEqual(resolve_collate_attention_mode("tree_causal"), "tree_causal")
        self.assertEqual(resolve_collate_attention_mode("shared_flat"), "shared_flat")

    def test_pack_length_bucketed_batches(self) -> None:
        class _Seq:
            def __init__(self, ulen: int) -> None:
                self.unpadded_len = ulen

        class _Item:
            def __init__(self, ulen: int) -> None:
                self.seq = _Seq(ulen)

        items = [(_Item(l), i % 2 == 0) for i, l in enumerate([200, 300, 450, 1800, 3200, 12000, 30000])]
        batches = pack_length_bucketed_batches(items, max_batch_size=16, max_tokens_per_batch=16384, seed=7)
        flat_items = [id(p[0]) for b in batches for p in b]
        self.assertEqual(sorted(flat_items), sorted(id(p[0]) for p in items))
        for b in batches:
            max_u = max(p[0].seq.unpadded_len for p in b)
            if max_u > 8192:
                self.assertEqual(len(b), 1)
            a_len = ((max_u + 63) // 64) * 64
            if len(b) > 1:
                self.assertLessEqual(a_len * len(b), 16384)

    def test_config_defaults(self) -> None:
        cfg = LwFTrainConfig()
        d = cfg.to_dict()
        self.assertEqual(d["beta_lwf"], 0.35)
        self.assertEqual(d["replay_kd_weight"], 1.0)
        self.assertEqual(d["max_tokens_per_batch"], 16384)
        self.assertFalse(d["gradient_checkpointing"])
        self.assertEqual(d["distill_mode"], "temp_kl")
        self.assertEqual(d["perm_consistency_weight"], 0.0)
        self.assertFalse(d["anchor_kl_on_all"])

    def test_pack_length_bucketed_batches_preserves_perm_twins(self) -> None:
        class _Seq:
            def __init__(self, ulen: int) -> None:
                self.unpadded_len = ulen

        class _Item:
            def __init__(self, ulen: int, twin: _Item | None = None, pid: int | None = None) -> None:
                self.seq = _Seq(ulen)
                self.perm_twin = twin
                self.perm_pair_key = pid

        items: list[tuple[_Item, bool]] = []
        for idx, ulen in enumerate([300, 600, 2400, 9000]):
            tw = _Item(ulen, pid=idx)
            it = _Item(ulen, twin=tw, pid=idx)
            items.append((it, False))
        # Extra solo item
        items.append((_Item(350), True))

        batches = pack_length_bucketed_batches(
            items, max_batch_size=8, max_tokens_per_batch=32768, seed=11
        )
        seen_pids: dict[int, list[int]] = {}
        for b_idx, batch in enumerate(batches):
            for it, _flag in batch:
                if it.perm_pair_key is not None:
                    seen_pids.setdefault(int(it.perm_pair_key), []).append(b_idx)
        self.assertEqual(sorted(seen_pids.keys()), [0, 1, 2, 3])
        for pid, b_idxs in seen_pids.items():
            self.assertEqual(len(b_idxs), 2, f"Expected twin pair for pid={pid}")
            self.assertEqual(b_idxs[0], b_idxs[1], f"Twin pair split across batches for pid={pid}")

    def test_average_permuted_choice_predictions_unpermutes_and_detects_flip(self) -> None:
        # Canonical option 0 wins after permutation averaging even though pass 1 flipped
        res = average_permuted_choice_predictions(
            perm_logits=[
                [2.0, 1.0, 0.0],     # perm [0, 1, 2] -> canonical [2.0, 1.0, 0.0] (argmax 0)
                [0.2, 0.1, 0.0],     # perm [2, 1, 0] -> canonical [0.0, 0.1, 0.2] (argmax 2 -> flip!)
                [2.5, 0.5, 0.0],     # perm [1, 0, 2] -> canonical [0.5, 2.5, 0.0]... wait: pos0->orig1=2.5, pos1->orig0=0.5
            ],
            perms=[
                [0, 1, 2],
                [2, 1, 0],
                [1, 0, 2],
            ],
            temperature=1.0,
        )
        self.assertTrue(res["argmax_flip"])
        self.assertGreater(res["order_l1"], 0.1)
        self.assertAlmostEqual(sum(res["o4_probs"]), 1.0, places=6)
        self.assertAlmostEqual(sum(res["o4_logits"]), 0.0, places=6)

        # Deterministic case: same underlying canonical logits [3.0, 0.0, -1.0] across 4 perms -> zero L1, no flip
        canon = [3.0, 0.0, -1.0]
        perms4 = [[0, 1, 2], [2, 1, 0], [1, 2, 0], [0, 2, 1]]
        perm_z = [[canon[idx] for idx in perm] for perm in perms4]
        exact = average_permuted_choice_predictions(perm_z, perms4, temperature=1.5)
        self.assertFalse(exact["argmax_flip"])
        self.assertAlmostEqual(exact["order_l1"], 0.0, places=6)
        self.assertEqual(int(np.argmax(exact["o4_probs"])), 0)

    @unittest.skipUnless(_HAS_TORCH, "torch not installed locally (verified on GPU host)")
    def test_train_lwf_arm_perm_consistency_smoke(self) -> None:
        import json
        import torch
        from testforge.training.losses import perm_consistency_kl_loss
        from testforge.training.train_from_scratch import collate_tree_batch, parse_tern_parquet_row, pretokenize_examples
        from transformers import AutoTokenizer

        model_dir = Path("/root/herb_tree_v12/release_v113")
        if not model_dir.is_dir():
            self.skipTest("HF bundle fixture only present on GPU host")

        tok = AutoTokenizer.from_pretrained(str(model_dir), trust_remote_code=True, local_files_only=True)
        rows = [
            {
                "id": f"smoke_{i}",
                "source_family": "smoke",
                "state": f"Case #{i}: server disk at 94% on node-{i}.",
                "questions": json.dumps(
                    {
                        "act": {
                            "type": "choice",
                            "instructions": "Best action?",
                            "criteria": {"a": "Prune temp logs", "b": "Ignore alert", "c": "Reboot host"},
                        }
                    }
                ),
                "gold": json.dumps({"act": {"probabilities": {"a": 1.0, "b": 0.0, "c": 0.0}}}),
            }
            for i in range(4)
        ]
        exs = []
        for r in rows:
            parsed, _ = parse_tern_parquet_row(r, render_format="lean_start")
            exs.extend(parsed)
        self.assertEqual(len(exs), 4)
        pt, _ = pretokenize_examples(
            exs,
            tok,
            max_seq_len=512,
            pad_token_id=int(tok.pad_token_id or 0),
            render_format="lean_start",
            permute_choice_options=True,
            perm_consistency_frac=1.0,
            seed=42,
        )
        self.assertEqual(len(pt), 4)
        batches = pack_length_bucketed_batches([(it, False) for it in pt], max_batch_size=8, max_tokens_per_batch=4096)
        pairs_total = 0
        for b in batches:
            cb = collate_tree_batch(
                [p[0] for p in b],
                local_window_radius=128,
                attention_mode="flat",
                skip_dense_masks=True,
                device=torch.device("cpu"),
            )
            fake_logits = torch.randn(cb["targets"].shape, dtype=torch.float32, requires_grad=True)
            loss_sum, n_pairs = perm_consistency_kl_loss(
                fake_logits, cb["q_num_opts"], cb["perm_pair_ids"], cb["perm_orig_idx"], tau=1.0
            )
            pairs_total += int(n_pairs)
            self.assertTrue(torch.isfinite(loss_sum))
        self.assertGreater(pairs_total, 0)


if __name__ == "__main__":
    unittest.main()
