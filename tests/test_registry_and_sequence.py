"""Tests for Universal HF Backbone Registry and Prefix-Tree Shared Logical RoPE invariants."""

from __future__ import annotations

import random
import unittest

import numpy as np

from testforge.modeling.registry import (
    BackboneFamily,
    inspect_hf_model_config,
    list_supported_families,
    resolve_backbone_spec,
)
from testforge.modeling.sequence import (
    BLOCK_OPTION,
    BLOCK_QUESTION,
    BLOCK_STATE,
    build_dense_tree_mask_np,
    build_prefix_tree_sequence,
    slice_option_chunks,
    verify_tree_invariants,
)


class TestRegistryAndPrefixTree(unittest.TestCase):
    def test_universal_hf_registry_covers_all_major_families(self) -> None:
        specs = list_supported_families()
        self.assertGreaterEqual(len(specs), 16)

        ub = resolve_backbone_spec("ultrabert")
        self.assertEqual(ub.family, BackboneFamily.HYBRID_ROPE_ENCODER)
        self.assertEqual(ub.local_window_radius, 128)
        self.assertTrue(ub.require_fp32_master_weights)
        self.assertEqual(ub.default_sequence_mode, "tree")

        deb = resolve_backbone_spec("deberta-v3")
        self.assertEqual(deb.position_encoding, "relative_bias")
        self.assertEqual(deb.attention_backend, "sdpa_4d")

        qwen_small = inspect_hf_model_config({"model_type": "qwen3", "hidden_size": 1024, "num_hidden_layers": 28})
        self.assertEqual(qwen_small.default_sequence_mode, "tree_causal")
        self.assertEqual(qwen_small.default_head_type, "hybrid_sab")
        self.assertTrue(qwen_small.supports_kv_state_cache)

        # Large causal decoder (>= 7B) switches default recommendation to lm_head
        qwen_large = inspect_hf_model_config({"model_type": "qwen3", "hidden_size": 4096, "num_hidden_layers": 36})
        self.assertEqual(qwen_large.default_sequence_mode, "lm_head")
        self.assertEqual(qwen_large.default_head_type, "lm_head")

        # Unknown HF config resolves cleanly via generic fallback
        generic = inspect_hf_model_config({"architectures": ["CustomForCausalLM"], "max_position_embeddings": 16384})
        self.assertTrue(generic.is_causal)
        self.assertEqual(generic.native_max_context, 16384)

    def test_nandi_and_minilm_specs(self) -> None:
        nandi_direct = resolve_backbone_spec("nandi_encoder")
        self.assertEqual(nandi_direct.family, BackboneFamily.GLOBAL_ROPE_ENCODER)
        self.assertEqual(nandi_direct.native_max_context, 16384)
        self.assertEqual(nandi_direct.attention_backend, "sdpa_4d")
        self.assertEqual(nandi_direct.layer_name_hint, "layers")
        self.assertEqual(resolve_backbone_spec("nandi").model_type, "nandi_encoder")
        self.assertEqual(resolve_backbone_spec("embeddingnandi").model_type, "nandi_encoder")

        nandi_cfg = inspect_hf_model_config(
            {
                "model_type": "nandi_encoder",
                "hidden_size": 768,
                "num_hidden_layers": 28,
                "max_position_embeddings": 16384,
            }
        )
        self.assertEqual(nandi_cfg.model_type, "nandi_encoder")
        self.assertEqual(nandi_cfg.native_max_context, 16384)
        self.assertTrue(nandi_cfg.require_fp32_master_weights)

        minilm_cfg = inspect_hf_model_config(
            {
                "model_type": "bert",
                "hidden_size": 384,
                "num_hidden_layers": 6,
                "max_position_embeddings": 512,
            }
        )
        self.assertEqual(minilm_cfg.model_type, "bert")
        self.assertEqual(minilm_cfg.native_max_context, 512)
        self.assertEqual(minilm_cfg.position_encoding, "absolute")
        self.assertEqual(minilm_cfg.attention_backend, "sdpa_4d")

        voyage_cfg = inspect_hf_model_config(
            {
                "model_type": "qwen3",
                "hidden_size": 1024,
                "num_hidden_layers": 12,
                "max_position_embeddings": 40960,
                "use_bidirectional_attention": True,
                "auto_map": {"AutoModel": "modeling_qwen3_bidirectional.Qwen3BidirectionalModel"},
            }
        )
        self.assertEqual(voyage_cfg.model_type, "qwen3_bidirectional")
        self.assertFalse(voyage_cfg.is_causal)
        self.assertEqual(voyage_cfg.native_max_context, 40960)
        self.assertTrue(voyage_cfg.require_fp32_master_weights)

        null_ctx_cfg = inspect_hf_model_config(
            {
                "model_type": "ultrabert",
                "max_position_embeddings": None,
                "num_hidden_layers": 24,
                "hidden_size": 768,
            }
        )
        self.assertEqual(null_ctx_cfg.native_max_context, 32768)

        ub_sw_cfg = inspect_hf_model_config(
            {
                "model_type": "ultrabert",
                "sliding_window": 128,
                "max_position_embeddings": 32768,
                "num_hidden_layers": 24,
                "hidden_size": 768,
            }
        )
        self.assertEqual(ub_sw_cfg.local_window_radius, 128)

        mb_la_cfg = inspect_hf_model_config(
            {
                "model_type": "modernbert",
                "local_attention": 128,
                "max_position_embeddings": 8192,
                "num_hidden_layers": 22,
                "hidden_size": 768,
            }
        )
        self.assertEqual(mb_la_cfg.local_window_radius, 64)

    def test_minimind_o_causal_and_bidirectional_registry_specs(self) -> None:
        for alias in ("minimind-o", "minimind_o", "minimind-3o", "minimind3o", "minimind"):
            spec = resolve_backbone_spec(alias)
            self.assertEqual(spec.model_type, "minimind-o")
            self.assertEqual(spec.family, BackboneFamily.CAUSAL_DECODER)
            self.assertTrue(spec.is_causal)
            self.assertEqual(spec.default_sequence_mode, "tree_causal")
            self.assertEqual(spec.default_head_type, "hybrid_sab")
            self.assertEqual(spec.attention_backend, "sdpa_4d")
            self.assertEqual(spec.native_max_context, 32768)
            self.assertTrue(spec.require_fp32_master_weights)
            self.assertTrue(spec.supports_kv_state_cache)
            self.assertFalse(spec.supports_mlm_scoring)
            self.assertAlmostEqual(spec.recommended_enc_lr, 8.0e-5)
            self.assertAlmostEqual(spec.recommended_head_lr, 4.0e-4)
            self.assertAlmostEqual(spec.recommended_llrd, 0.92)
            self.assertEqual(spec.layer_name_hint, "layers")

        causal_cfg = inspect_hf_model_config(
            {
                "model_type": "minimind-o",
                "hidden_size": 768,
                "num_hidden_layers": 8,
                "max_position_embeddings": 32768,
                "use_bidirectional_attention": False,
            }
        )
        self.assertEqual(causal_cfg.family, BackboneFamily.CAUSAL_DECODER)
        self.assertTrue(causal_cfg.is_causal)
        self.assertEqual(causal_cfg.default_sequence_mode, "tree_causal")
        self.assertTrue(causal_cfg.supports_kv_state_cache)

        bidir_cfg = inspect_hf_model_config(
            {
                "model_type": "minimind-o",
                "hidden_size": 768,
                "num_hidden_layers": 8,
                "max_position_embeddings": 32768,
                "use_bidirectional_attention": True,
            }
        )
        self.assertEqual(bidir_cfg.model_type, "minimind-o")
        self.assertEqual(bidir_cfg.family, BackboneFamily.GLOBAL_ROPE_ENCODER)
        self.assertFalse(bidir_cfg.is_causal)
        self.assertEqual(bidir_cfg.default_sequence_mode, "tree")
        self.assertFalse(bidir_cfg.supports_kv_state_cache)
        self.assertTrue(bidir_cfg.require_fp32_master_weights)

    def test_20way_option20_reaches_question_inside_ultrabert_128_local_window(self) -> None:
        # Simulate Financial 20-way row with 360-token option list (>128 tokens past question!)
        state_ids = list(range(10, 90))       # 80 tokens
        q_ids = list(range(100, 120))         # 20 tokens
        opts = [list(range(1000 + i * 20, 1000 + i * 20 + 18)) for i in range(20)]  # 20 * 18 = 360 tokens

        seq = build_prefix_tree_sequence(
            state_ids=state_ids,
            question_ids_list=[q_ids],
            option_ids_nested=[opts],
            max_seq_len=1024,
            pad_multiple=128,
            sep_token_id=2,
        )
        # Verify sequence padded cleanly to multiple of 128
        self.assertEqual(len(seq.input_ids) % 128, 0)

        # Build UltraBERT ±128 local-window tree mask
        local_mask = build_dense_tree_mask_np(seq, is_causal=False, local_window_radius=128)
        inv = verify_tree_invariants(seq, local_mask, local_window_radius=128)
        self.assertTrue(inv["sibling_isolation"])
        self.assertTrue(inv["shared_option_offsets"])
        self.assertTrue(inv["all_options_reach_question"])
        self.assertTrue(inv["state_isolated_from_options"])

        # Specifically check Option #20 (index 19) directly attends to Question in local ±128 layer!
        q_start, q_end = seq.question_spans[0]
        o20_start, o20_end = seq.option_spans[0][19]
        self.assertTrue(bool(local_mask[o20_start:o20_end, q_start:q_end].all()))

    def test_causal_prefix_tree_respects_causality_and_sibling_isolation(self) -> None:
        state_ids = [10, 11, 12, 13, 14]
        q_ids = [20, 21, 22]
        opts = [[30, 31], [40, 41, 42], [50, 51]]
        seq = build_prefix_tree_sequence(
            state_ids=state_ids,
            question_ids_list=[q_ids],
            option_ids_nested=[opts],
            max_seq_len=64,
            pad_multiple=1,
        )
        causal_mask = build_dense_tree_mask_np(seq, is_causal=True, local_window_radius=1024)
        inv = verify_tree_invariants(seq, causal_mask, local_window_radius=1024)
        self.assertTrue(all(inv.values()))
        # Verify logical causality: no token attends to a strictly greater logical_pos
        q_pos = seq.logical_pos[:, None]
        k_pos = seq.logical_pos[None, :]
        self.assertFalse(bool((causal_mask & (k_pos > q_pos)).any()))

    def test_single_vs_multi_question_state_representation_parity(self) -> None:
        state_ids = [10, 11, 12, 13]
        seq1 = build_prefix_tree_sequence(state_ids, [[20, 21]], [[[30], [31]]], max_seq_len=64, pad_multiple=1)
        seq2 = build_prefix_tree_sequence(
            state_ids, [[20, 21], [22, 23]], [[[30], [31]], [[40], [41]]], max_seq_len=64, pad_multiple=1
        )
        m1 = build_dense_tree_mask_np(seq1, allow_state_to_single_q=False)
        m2 = build_dense_tree_mask_np(seq2, allow_state_to_single_q=False)
        # State tokens see identical submask (state-only) regardless of 1 vs 2 questions
        s1 = np.where(seq1.block_kind == BLOCK_STATE)[0]
        s2 = np.where(seq2.block_kind == BLOCK_STATE)[0]
        np.testing.assert_array_equal(m1[s1, :][:, s1], m2[s2, :][:, s2])
        self.assertFalse(bool(m1[s1, :][:, seq1.block_kind == BLOCK_QUESTION].any()))

    def test_option_chunk_slicing_covers_massive_menu(self) -> None:
        opts = [[i, i + 1] for i in range(150)]
        chunks = slice_option_chunks(opts, max_options_per_chunk=32)
        recovered = [idx for idxs, _ in chunks for idx in idxs]
        self.assertEqual(recovered, list(range(150)))


if __name__ == "__main__":
    unittest.main()
