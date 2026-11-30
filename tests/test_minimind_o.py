"""Tests for native `minimind-o` Thinker backbone, projectors, and TestForge integration."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

try:
    import torch

    _HAS_TORCH = True
except ImportError:
    _HAS_TORCH = False


def _tiny_config(*, use_bidirectional_attention: bool = False, use_moe: bool = False):
    from testforge.modeling.minimind_o import MiniMindOmniConfig

    return MiniMindOmniConfig(
        hidden_size=64,
        num_hidden_layers=3,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        intermediate_size=128,
        moe_intermediate_size=128,
        vocab_size=256,
        max_position_embeddings=128,
        use_bidirectional_attention=use_bidirectional_attention,
        use_moe=use_moe,
        num_experts=3,
        num_experts_per_tok=1,
    )


@unittest.skipUnless(_HAS_TORCH, "PyTorch not installed in local environment")
class TestMiniMindOmni(unittest.TestCase):
    def test_config_defaults_and_yarn_rope_scaling(self) -> None:
        from testforge.modeling.minimind_o import MiniMindOmniConfig

        cfg = MiniMindOmniConfig()
        self.assertEqual(cfg.model_type, "minimind-o")
        self.assertEqual(cfg.hidden_size, 768)
        self.assertEqual(cfg.num_hidden_layers, 8)
        self.assertEqual(cfg.num_attention_heads, 8)
        self.assertEqual(cfg.num_key_value_heads, 4)
        self.assertEqual(cfg.head_dim, 96)
        self.assertEqual(cfg.intermediate_size, 2432)
        self.assertEqual(cfg.vocab_size, 6400)
        self.assertEqual(cfg.max_position_embeddings, 32768)
        self.assertEqual(cfg.audio_ids, [16])
        self.assertEqual(cfg.image_ids, [12])
        self.assertEqual(cfg.think_end_ids, [26, 234, 234])
        self.assertEqual(cfg.bridge_layer, 3)
        self.assertFalse(cfg.use_bidirectional_attention)
        if isinstance(cfg.rope_scaling, dict):
            self.assertEqual(cfg.rope_scaling.get("rope_type"), "default")
        else:
            self.assertIsNone(cfg.rope_scaling)

        yarn_cfg = MiniMindOmniConfig(inference_rope_scaling=True)
        self.assertIsInstance(yarn_cfg.rope_scaling, dict)
        self.assertEqual(yarn_cfg.rope_scaling.get("rope_type") or yarn_cfg.rope_scaling.get("type"), "yarn")
        self.assertEqual(yarn_cfg.rope_scaling["factor"], 16)

    def test_thinker_forward_inputs_embeds_rope_resize_and_grad_ckpt(self) -> None:
        from testforge.modeling.minimind_o import MiniMindOmniThinkerModel

        torch.manual_seed(7)
        cfg = _tiny_config(use_bidirectional_attention=False)
        model = MiniMindOmniThinkerModel(cfg)
        model.eval()

        input_ids = torch.randint(0, cfg.vocab_size, (2, 12))
        pos_ids = torch.arange(12, dtype=torch.long).unsqueeze(0).expand(2, -1)

        out_ids = model(input_ids=input_ids, position_ids=pos_ids, output_hidden_states=True, return_dict=True)
        self.assertEqual(out_ids.last_hidden_state.shape, (2, 12, cfg.hidden_size))
        self.assertIsNotNone(out_ids.hidden_states)
        self.assertEqual(len(out_ids.hidden_states), cfg.num_hidden_layers + 1)
        self.assertTrue(torch.allclose(out_ids.last_hidden_state, out_ids.hidden_states[-1]))

        # inputs_embeds exact equivalence with input_ids
        embeds = model.get_input_embeddings()(input_ids)
        out_emb = model(inputs_embeds=embeds, position_ids=pos_ids, return_dict=True)
        max_diff = float((out_ids.last_hidden_state - out_emb.last_hidden_state).abs().max().item())
        self.assertLess(max_diff, 1e-6)

        # Simulate transformers 5.x meta-device buffer zeroing + arbitrary position_ids beyond max_position_embeddings
        # Run inside BF16 autocast to verify RoPE cache stays exact FP32 bit-for-bit identical to __init__!
        orig_cos = model.freqs_cos[: cfg.max_position_embeddings].detach().clone()
        orig_sin = model.freqs_sin[: cfg.max_position_embeddings].detach().clone()
        model.freqs_cos.zero_()
        model.freqs_sin.zero_()
        far_pos = torch.tensor([[0, 5, 140, 141, 142, 143]], dtype=torch.long)
        with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
            out_far = model(input_ids=input_ids[:1, :6], position_ids=far_pos)
        self.assertTrue(torch.isfinite(out_far.last_hidden_state).all())
        self.assertGreaterEqual(model.freqs_cos.size(0), 144)
        self.assertEqual(model.freqs_cos.dtype, torch.float32)
        self.assertEqual(model.freqs_sin.dtype, torch.float32)
        self.assertTrue(torch.equal(model.freqs_cos[: cfg.max_position_embeddings], orig_cos))
        self.assertTrue(torch.equal(model.freqs_sin[: cfg.max_position_embeddings], orig_sin))
        self.assertNotEqual(float(model.freqs_cos[0, 0].item()), 0.0)

        # Gradient checkpointing parity
        model.train()
        out_ref = model(input_ids=input_ids, position_ids=pos_ids).last_hidden_state
        loss_ref = out_ref.sum()
        loss_ref.backward()
        ref_grad = model.layers[0].self_attn.q_proj.weight.grad.detach().clone()
        model.zero_grad()

        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        out_ckpt = model(input_ids=input_ids, position_ids=pos_ids).last_hidden_state
        loss_ckpt = out_ckpt.sum()
        loss_ckpt.backward()
        ckpt_grad = model.layers[0].self_attn.q_proj.weight.grad.detach().clone()
        self.assertLess(float((ref_grad - ckpt_grad).abs().max().item()), 1e-5)

        # MoE variant smoke check
        moe_model = MiniMindOmniThinkerModel(_tiny_config(use_moe=True))
        moe_model.train()
        moe_out = moe_model(input_ids=input_ids)
        moe_out.last_hidden_state.sum().backward()
        self.assertTrue(torch.isfinite(moe_out.last_hidden_state).all())

    def test_2d_attention_mask_causal_vs_bidirectional(self) -> None:
        from testforge.modeling.minimind_o import MiniMindOmniThinkerModel

        torch.manual_seed(11)
        x = torch.tensor([[10, 11, 12, 0, 0]], dtype=torch.long)
        mask = torch.tensor([[1, 1, 1, 0, 0]], dtype=torch.long)

        # Causal: changing token 2 must NOT affect position 0 or 1
        m_causal = MiniMindOmniThinkerModel(_tiny_config(use_bidirectional_attention=False)).eval()
        x_pert = torch.tensor([[10, 11, 99, 0, 0]], dtype=torch.long)
        y1 = m_causal(input_ids=x, attention_mask=mask).last_hidden_state
        y2 = m_causal(input_ids=x_pert, attention_mask=mask).last_hidden_state
        self.assertLess(float((y1[0, :2] - y2[0, :2]).abs().max().item()), 1e-6)
        self.assertGreater(float((y1[0, 2] - y2[0, 2]).abs().max().item()), 1e-4)
        self.assertTrue(torch.isfinite(y1).all())

        # Bidirectional: changing token 2 DOES affect position 0
        m_bidir = MiniMindOmniThinkerModel(_tiny_config(use_bidirectional_attention=True)).eval()
        yb1 = m_bidir(input_ids=x, attention_mask=mask).last_hidden_state
        yb2 = m_bidir(input_ids=x_pert, attention_mask=mask).last_hidden_state
        self.assertGreater(float((yb1[0, 0] - yb2[0, 0]).abs().max().item()), 1e-4)

    def test_collate_tree_batch_causal_and_typed_decision_model_invariance(self) -> None:
        from testforge.core.types import DecisionConfig, TYPE_CHOICE, TYPE_NOUL, TYPE_SCORE
        from testforge.modeling.decision_model import TypedDecisionModel
        from testforge.modeling.minimind_o import MiniMindOmniThinkerModel
        from testforge.modeling.sequence import BLOCK_OPTION, BLOCK_QUESTION, BLOCK_STATE, build_prefix_tree_sequence
        from testforge.training.losses import audit_zero_wd_names, build_optimizer_param_groups
        from testforge.training.train_from_scratch import TokenizedTreeItem, collate_tree_batch

        torch.manual_seed(3)
        state = [10, 11, 12, 13, 14]
        q = [20, 21, 22]
        opts = [[30, 31], [40, 41, 42], [50, 51]]
        perm = [2, 0, 1]
        inv_perm = [perm.index(i) for i in range(3)]

        seq_a = build_prefix_tree_sequence(state, [q], [opts], max_seq_len=64, pad_multiple=1, sep_token_id=2)
        seq_b = build_prefix_tree_sequence(state, [q], [[opts[i] for i in perm]], max_seq_len=64, pad_multiple=1, sep_token_id=2)

        it_a = TokenizedTreeItem(seq=seq_a, q_type=TYPE_CHOICE, target_probs=[0.0, 1.0, 0.0], state_truncated=False)
        it_b = TokenizedTreeItem(seq=seq_b, q_type=TYPE_CHOICE, target_probs=[0.0, 0.0, 1.0], state_truncated=False)

        # Verify collate_tree_batch(is_causal=True) enforces causality + sibling isolation
        batch_causal = collate_tree_batch(
            [it_a],
            local_window_radius=None,
            pad_token_id=0,
            pad_multiple=8,
            attention_mode="tree_causal",
            is_causal=True,
            device=torch.device("cpu"),
        )
        gm = batch_causal["global_mask"][0].numpy()
        ul = seq_a.unpadded_len
        lp = seq_a.logical_pos[:ul]
        self.assertFalse(bool((gm[:ul, :ul] & (lp[None, :] > lp[:, None])).any()))
        o0s, o0e = seq_a.option_spans[0][0]
        o1s, o1e = seq_a.option_spans[0][1]
        self.assertFalse(bool(gm[o0s:o0e, o1s:o1e].any()))
        self.assertFalse(
            bool(gm[:ul, :ul][seq_a.block_kind[:ul] == BLOCK_STATE, :][:, seq_a.block_kind[:ul] == BLOCK_OPTION].any())
        )
        self.assertTrue(bool(gm[o0s:o0e, seq_a.question_spans[0][0]:seq_a.question_spans[0][1]].all()))

        # Test both causal (tree_causal) and bidirectional (tree) TypedDecisionModel with per_type_scalar_mix
        for bidir, seq_mode, is_causal in ((False, "tree_causal", True), (True, "tree", False)):
            cfg = _tiny_config(use_bidirectional_attention=bidir)
            backbone = MiniMindOmniThinkerModel(cfg)
            dec_cfg = DecisionConfig(
                backbone_id="tiny-minimind-o",
                model_type="minimind-o",
                sequence=seq_mode,
                head_type="hybrid_sab",
                head_width=32,
                sab_heads=4,
                sab_ffn=64,
                scalar_mix_stride=1,
                per_type_scalar_mix=True,
                max_seq_len=128,
                pad_multiple=8,
            )
            tdm = TypedDecisionModel(backbone=backbone, decision_config=dec_cfg)
            tdm.eval()

            # Zero-WD audit must pass cleanly
            groups = build_optimizer_param_groups(tdm, encoder_lr=8e-5, head_lr=4e-4)
            self.assertEqual(audit_zero_wd_names(groups), [])

            # 0.0% choice permutation invariance
            ba = collate_tree_batch([it_a], local_window_radius=None, attention_mode=seq_mode, is_causal=is_causal, pad_multiple=8, device=torch.device("cpu"))
            bb = collate_tree_batch([it_b], local_window_radius=None, attention_mode=seq_mode, is_causal=is_causal, pad_multiple=8, device=torch.device("cpu"))
            with torch.no_grad():
                za = tdm.forward_tree_batch(ba, use_bf16_autocast=False)[0]
                zb = tdm.forward_tree_batch(bb, use_bf16_autocast=False)[0][inv_perm]
            self.assertLess(float((za - zb).abs().max().item()), 1e-4)
            self.assertEqual(int(za.argmax()), int(zb.argmax()))

            # Forward + backward with mixed question types (choice, score, noul)
            tdm.train()
            it_score = TokenizedTreeItem(seq=seq_a, q_type=TYPE_SCORE, target_probs=[0.2, 0.5, 0.3], state_truncated=False)
            seq_noul = build_prefix_tree_sequence(state, [q], [[[30, 31], [40, 41]]], max_seq_len=64, pad_multiple=1, sep_token_id=2)
            it_noul = TokenizedTreeItem(seq=seq_noul, q_type=TYPE_NOUL, target_probs=[0.0, 1.0], state_truncated=False)
            mixed = collate_tree_batch(
                [it_a, it_score, it_noul],
                local_window_radius=None,
                attention_mode=seq_mode,
                is_causal=is_causal,
                pad_multiple=8,
                device=torch.device("cpu"),
            )
            logits = tdm(mixed, use_bf16_autocast=False)
            loss = logits.sum()
            loss.backward()
            self.assertTrue(torch.isfinite(loss))
            self.assertIsNotNone(tdm.backbone.layers[0].self_attn.q_proj.weight.grad)

    def test_upstream_bin_loading_projectors_and_save_reload_roundtrip(self) -> None:
        from testforge.core.types import DecisionConfig, TYPE_CHOICE
        from testforge.modeling.decision_model import TypedDecisionModel
        from testforge.modeling.minimind_o import (
            MMAudioProjector,
            MMVisionProjector,
            MiniMindOmniThinkerModel,
            load_minimind_o_projectors,
        )
        from testforge.modeling.sequence import build_prefix_tree_sequence
        from testforge.training.train_from_scratch import TokenizedTreeItem, build_arg_parser, collate_tree_batch

        # Verify CLI parser flags exist
        parser = build_arg_parser()
        parsed = parser.parse_args(
            [
                "--backbone",
                "dummy",
                "--train-parquet",
                "t.parquet",
                "--val-parquet",
                "v.parquet",
                "--out-dir",
                "out",
                "--attention-mode",
                "tree_causal",
                "--bidirectional-backbone",
            ]
        )
        self.assertEqual(parsed.attention_mode, "tree_causal")
        self.assertTrue(parsed.bidirectional_backbone)

        torch.manual_seed(17)
        cfg = _tiny_config(use_bidirectional_attention=False)
        thinker = MiniMindOmniThinkerModel(cfg).eval()
        vis_proj = MMVisionProjector(in_dim=cfg.image_hidden_size, out_dim=cfg.hidden_size).eval()
        aud_proj = MMAudioProjector(in_dim=cfg.audio_hidden_size, out_dim=cfg.hidden_size).eval()

        with tempfile.TemporaryDirectory() as tmp:
            upstream_dir = Path(tmp) / "upstream_minimind_3o"
            upstream_dir.mkdir()
            # Write upstream-style config.json with auto_map + poison model_omni.py to ensure it's never imported
            cfg_dict = cfg.to_dict()
            cfg_dict["auto_map"] = {
                "AutoConfig": "model_omni.OmniConfig",
                "AutoModelForCausalLM": "model_omni.MiniMindOmni",
            }
            (upstream_dir / "config.json").write_text(json.dumps(cfg_dict, indent=2), encoding="utf-8")
            (upstream_dir / "model_omni.py").write_text("raise RuntimeError('must not import remote model_omni.py')\n", encoding="utf-8")

            # Build upstream pytorch_model.bin with model.*, talker.*, lm_head.*, vision_proj.*, audio_proj.*
            upstream_sd: dict[str, torch.Tensor] = {}
            for k, v in thinker.state_dict().items():
                upstream_sd[f"model.{k}"] = v.clone()
            upstream_sd["lm_head.weight"] = thinker.embed_tokens.weight.clone()
            upstream_sd["talker.norm.weight"] = torch.ones(cfg.talker_hidden_size)
            for k, v in vis_proj.state_dict().items():
                upstream_sd[f"vision_proj.{k}"] = v.clone()
            for k, v in aud_proj.state_dict().items():
                upstream_sd[f"audio_proj.{k}"] = v.clone()
            torch.save(upstream_sd, upstream_dir / "pytorch_model.bin")

            # 1. Load projectors from pytorch_model.bin
            loaded_vp_bin, loaded_ap_bin = load_minimind_o_projectors(upstream_dir, config=cfg)
            for k, v in vis_proj.state_dict().items():
                self.assertTrue(torch.equal(loaded_vp_bin.state_dict()[k], v))
            for k, v in aud_proj.state_dict().items():
                self.assertTrue(torch.equal(loaded_ap_bin.state_dict()[k], v))

            # 2. Load projectors from model.safetensors
            from safetensors.torch import save_file

            st_dir = Path(tmp) / "st_proj"
            st_dir.mkdir()
            save_file(upstream_sd, str(st_dir / "model.safetensors"))
            loaded_vp_st, loaded_ap_st = load_minimind_o_projectors(st_dir, config=cfg)
            for k, v in vis_proj.state_dict().items():
                self.assertTrue(torch.equal(loaded_vp_st.state_dict()[k], v))
            for k, v in aud_proj.state_dict().items():
                self.assertTrue(torch.equal(loaded_ap_st.state_dict()[k], v))

            # 3. Load TypedDecisionModel from upstream pytorch_model.bin (causal)
            dec_cfg = DecisionConfig(
                backbone_id=str(upstream_dir),
                model_type="minimind-o",
                sequence="tree_causal",
                head_type="hybrid_sab",
                head_width=32,
                sab_heads=4,
                sab_ffn=64,
                scalar_mix_stride=1,
                per_type_scalar_mix=True,
                max_seq_len=128,
                pad_multiple=8,
            )
            tdm = TypedDecisionModel.from_hf_pretrained(upstream_dir, decision_config=dec_cfg).eval()
            for k, v in thinker.state_dict().items():
                self.assertTrue(torch.allclose(tdm.backbone.state_dict()[k], v, atol=1e-6), f"mismatch on {k}")

            # 4. Also verify bidirectional override from upstream dir
            tdm_bidir = TypedDecisionModel.from_hf_pretrained(
                upstream_dir, use_bidirectional_attention=True
            ).eval()
            self.assertFalse(tdm_bidir.backbone_spec.is_causal)
            self.assertTrue(bool(tdm_bidir.backbone.config.use_bidirectional_attention))

            # 5. Save and reload roundtrip via model.safetensors
            save_dir = Path(tmp) / "saved_ckpt"
            tdm.save_pretrained(save_dir)
            saved_cfg = json.loads((save_dir / "config.json").read_text(encoding="utf-8"))
            self.assertEqual(saved_cfg.get("auto_map"), {})
            saved_dc = json.loads((save_dir / "decision_config.json").read_text(encoding="utf-8"))
            self.assertEqual(saved_dc.get("sequence"), "tree_causal")

            reloaded = TypedDecisionModel.from_hf_pretrained(save_dir).eval()
            seq = build_prefix_tree_sequence([10, 11, 12], [[20, 21]], [[[30, 31], [40, 41]]], max_seq_len=64, pad_multiple=1, sep_token_id=2)
            it = TokenizedTreeItem(seq=seq, q_type=TYPE_CHOICE, target_probs=[1.0, 0.0], state_truncated=False)
            batch = collate_tree_batch([it], local_window_radius=None, attention_mode="tree_causal", is_causal=True, pad_multiple=8, device=torch.device("cpu"))
            with torch.no_grad():
                z_orig = tdm.forward_tree_batch(batch, use_bf16_autocast=False)
                z_reloaded = reloaded.forward_tree_batch(batch, use_bf16_autocast=False)
            self.assertLess(float((z_orig - z_reloaded).abs().max().item()), 1e-6)


if __name__ == "__main__":
    unittest.main()
