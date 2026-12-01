"""Tests for from_scratch_mixture_v1 config, eval firewall enforcement, and 4k/8k/32k lean_start packing."""

from __future__ import annotations

import json
import unittest
from pathlib import Path

import numpy as np

from testforge.data.firewall import SixGramFirewall
from testforge.data.from_scratch_mix import (
    DEFAULT_MIXTURE_CONFIG_PATH,
    FastDeterministicTokenizer,
    benchmark_packing_pipeline,
    compute_seq_length_histogram,
    filter_admitted_rows_with_firewall,
    is_path_explicitly_blocked,
    load_from_scratch_mixture_config,
    load_real_bucket_sample_rows,
    pack_multi_request_bins,
    pack_row_to_lean_start_tree,
    resolve_stage_shards,
    validate_from_scratch_mixture_config,
    verify_rows_against_firewall,
)
from testforge.eval.eval_firewall import EvalFirewallIndex
from testforge.modeling.sequence import BLOCK_PAD, build_dense_tree_mask_np, verify_tree_invariants
from testforge.training.packing import LPTTokenBalancedStepBatches

_REPO_ROOT = Path(__file__).resolve().parents[1]
_BUCKET_ROOT = Path("~/bucket").expanduser()


class TestFromScratchMixtureAndPacking(unittest.TestCase):
    def test_config_schema_weights_and_anti_dilution(self) -> None:
        cfg_path = _REPO_ROOT / DEFAULT_MIXTURE_CONFIG_PATH
        cfg = load_from_scratch_mixture_config(cfg_path)
        report = validate_from_scratch_mixture_config(cfg)
        self.assertTrue(report["valid"], f"Config validation errors: {report['errors']}")

        self.assertEqual(cfg["vocab_contract"]["vocab_size"], 49152)
        self.assertFalse(cfg["vocab_contract"]["add_control_tokens"])
        self.assertEqual(cfg["vocab_contract"]["render_format"], "lean_start")
        self.assertEqual(cfg["gate2a_sampling"]["sampling_alpha"], 0.40)

    def test_firewall_blocks_vela3_cluster_e_and_eval_only(self) -> None:
        cfg = load_from_scratch_mixture_config(_REPO_ROOT / DEFAULT_MIXTURE_CONFIG_PATH)

        for bad_path, split in (
            ("data_packs/vela3_gold_gated_32k_cluster_e.parquet", "train"),
            ("eval_cal/amber_gold_val.parquet", "train"),
            ("eval_harness/span_eval_sealed_v1/manifest_sealed_v1.jsonl", "eval"),
            ("data_packs/entity_other_v1/eval_sealed.jsonl", "eval"),
            ("stage3_pending/unverified_draft.parquet", "train"),
        ):
            blocked, _ = is_path_explicitly_blocked(bad_path, cfg, split=split)
            self.assertTrue(blocked, f"Expected path to be blocked: {bad_path}")

        ok_blocked, _ = is_path_explicitly_blocked("stage3_ready/v35_statemachine_policy_96k.parquet", cfg, split="train")
        self.assertFalse(ok_blocked)

        manifest_path = _BUCKET_ROOT / "data_packs" / "typed_decisions_master_v1" / "manifest.json"
        if manifest_path.is_file():
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            res_comm = resolve_stage_shards(cfg, manifest, stage="stage3_posttrain", license_tier="commercial_clean")
            res_all = resolve_stage_shards(cfg, manifest, stage="stage3_posttrain", license_tier="all")

            self.assertGreater(res_comm["cleared_count"], 0)
            self.assertGreater(res_all["cleared_count"], res_comm["cleared_count"])
            self.assertTrue(all(s["role"] == "train" for s in res_all["cleared_shards"]))
            self.assertTrue(all(s["license_tier"] == "commercial_clean" for s in res_comm["cleared_shards"]))
            self.assertNotIn(
                "vela3_gold_gated_32k_cluster_e.parquet",
                {Path(s["rel_path"]).name for s in res_all["cleared_shards"]},
            )
            self.assertIn("state_machine_16k", res_comm["protected_replay_rows"])
            self.assertIn("tool_calling", res_all["protected_replay_rows"])

    def test_real_bucket_rows_zero_firewall_collisions(self) -> None:
        rows = load_real_bucket_sample_rows(
            _BUCKET_ROOT if _BUCKET_ROOT.is_dir() else None,
            max_entity_rows=120,
            n_negation_families=4,
            n_primitive_synth=12,
        )
        self.assertGreaterEqual(len(rows), 100)
        task_types = {r["task_type"] for r in rows}
        self.assertTrue({"choice", "noul", "score", "span", "router", "box"}.issubset(task_types))

        fw_path = _BUCKET_ROOT / "eval_harness" / "eval_firewall_v1.json"
        fw_idx = EvalFirewallIndex.load(fw_path) if fw_path.is_file() else EvalFirewallIndex()
        six_fw = SixGramFirewall(n=6, max_eval_df_frac=0.05)
        six_fw.add_protected("This exact sealed evaluation invoice #999999 must never appear in training.")

        audit = verify_rows_against_firewall(rows, firewall_index=fw_idx, six_gram_fw=six_fw, license_tier="commercial_clean")
        self.assertEqual(audit["verdict"], "GO", f"Firewall audit failed: {audit}")
        self.assertEqual(audit["total_violations"], 0)

        # Positive control: verify SixGramFirewall catches an injected leak
        leaked_row = dict(rows[0])
        leaked_row["state"] = "This exact sealed evaluation invoice #999999 must never appear in training."
        bad_audit = verify_rows_against_firewall([leaked_row], firewall_index=fw_idx, six_gram_fw=six_fw, license_tier="commercial_clean")
        self.assertEqual(bad_audit["verdict"], "NO-GO")
        self.assertEqual(bad_audit["six_gram_collisions"], 1)

    def test_row_level_kd_firewall_filter_drops_leaks_and_zero_mass(self) -> None:
        cfg = load_from_scratch_mixture_config(_REPO_ROOT / DEFAULT_MIXTURE_CONFIG_PATH)
        self.assertTrue(cfg["firewall"]["row_level_firewall_filter_required_for_kd"])

        fw_idx = EvalFirewallIndex()
        from testforge.eval.eval_firewall import text_fingerprint

        leaked_state = "Sealed wikihow evaluation prompt that must never leak into research_kd training."
        fw_idx.text_hashes.add(text_fingerprint(leaked_state))
        six_fw = SixGramFirewall(n=6, max_eval_df_frac=0.05)

        clean_kd_row = {
            "id": "kd_clean_1",
            "state": "Clean Karpo-31B decision state for logistics routing verification.",
            "question": "Select approved carrier.",
            "options": {"a": "Carrier A", "b": "Carrier B"},
            "gold": {"probabilities": {"a": 0.9, "b": 0.1}},
            "license": "Karpo-31B-KD",
            "license_tier": "research_kd",
            "source": "stage1_v19",
            "split": "train",
        }
        leaked_kd_row = dict(clean_kd_row, id="kd_leak_1", state=leaked_state)
        zero_mass_row = dict(
            clean_kd_row,
            id="kd_zero_1",
            state="Clean text but zero-mass gold.",
            gold={"probabilities": {"a": 0.0, "b": 0.0}, "score_complete": False},
        )
        dup_row = dict(clean_kd_row, id="kd_dup_1")

        admitted, stats = filter_admitted_rows_with_firewall(
            [clean_kd_row, leaked_kd_row, zero_mass_row, dup_row],
            firewall_index=fw_idx,
            six_gram_fw=six_fw,
            license_tier="all",
            cfg=cfg,
            dedup_train_exact=True,
        )
        self.assertEqual(len(admitted), 1)
        self.assertEqual(admitted[0]["id"], "kd_clean_1")
        self.assertEqual(stats["dropped_eval_firewall"], 1)
        self.assertEqual(stats["dropped_zero_mass"], 1)
        self.assertEqual(stats["dropped_exact_dup"], 1)

        post_audit = verify_rows_against_firewall(admitted, firewall_index=fw_idx, six_gram_fw=six_fw, license_tier="all")
        self.assertEqual(post_audit["verdict"], "GO")
        self.assertEqual(post_audit["total_violations"], 0)

    def test_lean_start_prefix_tree_packing_4k_8k_32k_and_isolation(self) -> None:
        tok = FastDeterministicTokenizer(vocab_size=49152)
        rows = load_real_bucket_sample_rows(
            _BUCKET_ROOT if _BUCKET_ROOT.is_dir() else None,
            max_entity_rows=40,
            n_negation_families=2,
            n_primitive_synth=8,
        )

        # Also test a >16k state to verify options are NEVER truncated and max_seq_len=32768 works
        long_state_row = dict(rows[0])
        long_state_row["state"] = {"long_context": " ".join(f"token_{i}" for i in range(18000))}
        long_tree = pack_row_to_lean_start_tree(long_state_row, tok, max_seq_len=32768)
        self.assertLessEqual(long_tree.unpadded_len, 32768)
        self.assertGreater(long_tree.unpadded_len, 16384)
        # Verify shared option logical RoPE offsets in O(L) without allocating a 32k^2 dense mask
        opt_starts = [int(long_tree.logical_pos[s]) for s, _ in long_tree.option_spans[0]]
        self.assertEqual(len(set(opt_starts)), 1)

        # Truncation + dense 4D tree-mask check at 1024 preserves all options intact
        trunc_tree = pack_row_to_lean_start_tree(long_state_row, tok, max_seq_len=1024)
        self.assertEqual(trunc_tree.unpadded_len, 1024)
        inv = verify_tree_invariants(trunc_tree, build_dense_tree_mask_np(trunc_tree))
        self.assertTrue(inv["sibling_isolation"])
        self.assertTrue(inv["shared_option_offsets"])
        self.assertTrue(inv["all_options_reach_question"])
        self.assertTrue(inv["state_isolated_from_options"])

        # Multi-request doc_id isolation check with dense mask at 1024
        small_trees = [pack_row_to_lean_start_tree(r, tok, max_seq_len=1024) for r in rows[:8]]
        small_slots = pack_multi_request_bins(small_trees, max_seq_len=1024, pad_multiple=128)
        self.assertTrue(any(s.num_requests >= 2 for s in small_slots))
        from testforge.modeling.sequence import PackedTreeSequence

        for s in small_slots:
            if s.num_requests >= 2:
                slot_view = PackedTreeSequence(
                    input_ids=s.input_ids,
                    logical_pos=s.logical_pos,
                    block_kind=s.block_kind,
                    qix=s.qix,
                    oix=s.oix,
                    doc_id=s.doc_id,
                    question_spans=[],
                    option_spans=[],
                    unpadded_len=s.unpadded_len,
                )
                mask = build_dense_tree_mask_np(slot_view)
                doc0_end = int(s.cu_seqlens[1])
                doc1_end = int(s.cu_seqlens[2])
                self.assertFalse(bool(mask[:doc0_end, doc0_end:doc1_end].any()))
                self.assertFalse(bool(mask[doc0_end:doc1_end, :doc0_end].any()))
                break

        for seq_cap in (4096, 8192, 32768):
            trees = [pack_row_to_lean_start_tree(r, tok, max_seq_len=seq_cap) for r in rows[:24]]
            slots = pack_multi_request_bins(trees, max_seq_len=seq_cap, pad_multiple=128)
            self.assertGreater(len(slots), 0)
            for slot in slots:
                self.assertEqual(slot.padded_len % 128, 0)
                self.assertLessEqual(slot.padded_len, seq_cap)
                self.assertEqual(int(slot.cu_seqlens[0]), 0)
                self.assertEqual(int(slot.cu_seqlens[-1]), slot.unpadded_len)
                self.assertTrue(int(slot.input_ids.max()) < 49152)
                self.assertTrue(int(slot.input_ids.min()) >= 0)
                if slot.padded_len > slot.unpadded_len:
                    self.assertTrue((slot.block_kind[slot.unpadded_len :] == BLOCK_PAD).all())

    def test_lpt_ddp_packing_and_reproducibility(self) -> None:
        rows = load_real_bucket_sample_rows(
            _BUCKET_ROOT if _BUCKET_ROOT.is_dir() else None,
            max_entity_rows=200,
            n_negation_families=6,
            n_primitive_synth=20,
        )
        r1 = benchmark_packing_pipeline(rows, max_seq_len=4096, max_tokens_per_band=8192, world_size=8, bands_per_rank=2, seed=42)
        r2 = benchmark_packing_pipeline(rows, max_seq_len=4096, max_tokens_per_band=8192, world_size=8, bands_per_rank=2, seed=42)

        self.assertEqual(r1["reproducibility_sha256"], r2["reproducibility_sha256"])
        self.assertEqual(r1["request_histogram"]["counts"][">32k"], 0)
        self.assertGreater(r1["mean_requests_per_slot"], 1.0)
        self.assertGreater(r1["slot_histogram"]["packing_efficiency_pct"], 85.0)
        self.assertGreater(r1["tokens_per_sec"], 0.0)

        # Verify LPT DDP rank balancing across packed 32k-capable request lengths
        req_lengths = [pack_row_to_lean_start_tree(r, FastDeterministicTokenizer(), max_seq_len=32768).unpadded_len for r in rows]
        hist = compute_seq_length_histogram(req_lengths)
        self.assertGreater(hist["counts"]["<=4k"], 0)
        self.assertGreater(hist["counts"]["4k-8k"], 0)
        self.assertGreater(hist["counts"]["8k-16k"], 0)
        self.assertGreater(hist["counts"]["16k-32k"], 0)
        self.assertEqual(hist["counts"][">32k"], 0)

        samplers = [
            LPTTokenBalancedStepBatches(
                lengths=req_lengths,
                max_tokens_per_band=32768,
                max_seq_len=32768,
                max_rows_per_band=32,
                world_size=8,
                rank=rank_id,
                bands_per_rank=2,
                seed=42,
                pad_align=128,
            )
            for rank_id in range(8)
        ]
        seen = [idx for s in samplers for band in s for idx in band]
        self.assertEqual(len(seen), len(set(seen)))
        self.assertLess(samplers[0].last_balance_stats["avg_max_over_mean_latency"], 1.5)


if __name__ == "__main__":
    unittest.main()
