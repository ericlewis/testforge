"""Unit tests for DSBM tournament roster, merging, sweep generation, and Stage-2 gating."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from testforge.training.dsbm_tournament import (
    DAEMON_ARM_SPECS,
    DSBMSweepSpec,
    _load_safetensors_np_pure,
    _save_safetensors_np_pure,
    build_daemon_arm_specs,
    choose_stage2_winner,
    dsbm_merge,
    dsbm_merge_state_dicts,
    generate_dsbm_sweep_specs,
    passes_fixed1k_gate,
    passes_full_di03_gate,
    select_stage2_shortlist,
)


def _make_fake_ckpt(
    ckpt_dir: Path,
    *,
    enc_val: float,
    head_val: float,
    num_layers: int = 18,
    dtype: np.dtype = np.dtype(np.float32),
) -> Path:
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    enc: dict[str, np.ndarray] = {
        "embed_tokens.weight": np.full((4, 4), enc_val, dtype=dtype),
        "final_norm.weight": np.full((4,), enc_val, dtype=dtype),
        "vocab_size": np.array([32], dtype=np.int64),
    }
    for li in range(num_layers):
        enc[f"layers.{li}.attn.weight"] = np.full((4, 4), enc_val + li * 0.01, dtype=dtype)
    _save_safetensors_np_pure(enc, ckpt_dir / "model.safetensors")

    head: dict[str, np.ndarray] = {
        "q_proj.weight": np.full((4, 4), head_val, dtype=np.float32),
        "logit_scale": np.array(head_val, dtype=np.float32),
    }
    _save_safetensors_np_pure(head, ckpt_dir / "joint_head.safetensors")
    (ckpt_dir / "decision_config.json").write_text('{"layout": "state_first"}', encoding="utf-8")
    (ckpt_dir / "joint_head_config.json").write_text('{"kind": "hybrid_sab"}', encoding="utf-8")
    return ckpt_dir


class TestDaemonArmSpecs(unittest.TestCase):
    def test_arm_roster_covers_8_gpus_gentle_llrd_longctx_and_zero_soup(self) -> None:
        specs = build_daemon_arm_specs()
        self.assertEqual(len(specs), 8)
        self.assertEqual(len(DAEMON_ARM_SPECS), 8)
        names = [s["name"] for s in specs]
        self.assertEqual(len(set(names)), 8)
        seed_offs = [s["seed_off"] for s in specs]
        self.assertEqual(sorted(seed_offs), list(range(1, 9)))

        subsets = {s["subset"] for s in specs}
        self.assertTrue({"all", "arts_know", "lang_nli", "tools_retr", "jev_only"}.issubset(subsets))
        self.assertTrue(any(s["max_seq_len"] >= 2048 for s in specs))
        for s in specs:
            self.assertEqual(s["soup"], 0.0)
            self.assertGreaterEqual(s["llrd"], 0.70)
            self.assertLessEqual(s["enc_lr"], 6.5e-6)
            self.assertLessEqual(s["head_lr"], 4.5e-5)

    def test_arm_specs_scaling_and_defensive_copy(self) -> None:
        s1 = build_daemon_arm_specs(lr_scale=0.5, steps_scale=1.5)
        s0 = build_daemon_arm_specs()
        self.assertAlmostEqual(s1[0]["enc_lr"], s0[0]["enc_lr"] * 0.5)
        self.assertAlmostEqual(s1[0]["head_lr"], s0[0]["head_lr"] * 0.5)
        self.assertEqual(s1[0]["steps"], int(round(s0[0]["steps"] * 1.5)))
        s1[0]["name"] = "mutated"
        self.assertNotEqual(build_daemon_arm_specs()[0]["name"], "mutated")


class TestDSBMMerge(unittest.TestCase):
    def test_weight_conservation_and_lower_layer_freeze_on_disk(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            anc = _make_fake_ckpt(root / "anc", enc_val=1.0, head_val=10.0, num_layers=18)
            d0 = _make_fake_ckpt(root / "d0", enc_val=3.0, head_val=20.0, num_layers=18)
            d1 = _make_fake_ckpt(root / "d1", enc_val=5.0, head_val=30.0, num_layers=18)
            out = root / "merged"

            # w_anc = 1 - 0.25 - 0.15 = 0.60; upper = 0.60*anc + 0.25*d0 + 0.15*d1
            dsbm_merge(
                anc,
                [(d0, 0.25), (d1, 0.15)],
                split_layer=12,
                lo_alpha=0.0,
                out_dir=out,
            )

            self.assertTrue((out / "decision_config.json").is_file())
            self.assertTrue((out / "joint_head_config.json").is_file())
            manifest = json.loads((out / "dsbm_manifest.json").read_text(encoding="utf-8"))
            self.assertAlmostEqual(manifest["anchor_weight"], 0.60, places=6)

            m_enc, _ = _load_safetensors_np_pure(out / "model.safetensors")
            m_head, _ = _load_safetensors_np_pure(out / "joint_head.safetensors")

            # Embeddings and layers 0..11 must be strictly frozen at anchor
            np.testing.assert_allclose(m_enc["embed_tokens.weight"], np.full((4, 4), 1.0, dtype=np.float32))
            for li in range(12):
                expected_lo = 1.0 + li * 0.01
                np.testing.assert_allclose(
                    m_enc[f"layers.{li}.attn.weight"],
                    np.full((4, 4), expected_lo, dtype=np.float32),
                    rtol=1e-6,
                )

            # Upper layers 12..17 and final_norm conserve sum(weights) == 1.0
            for li in range(12, 18):
                expected_hi = 0.60 * (1.0 + li * 0.01) + 0.25 * (3.0 + li * 0.01) + 0.15 * (5.0 + li * 0.01)
                np.testing.assert_allclose(
                    m_enc[f"layers.{li}.attn.weight"],
                    np.full((4, 4), expected_hi, dtype=np.float32),
                    rtol=1e-5,
                )
            np.testing.assert_allclose(
                m_enc["final_norm.weight"],
                np.full((4,), 0.60 * 1.0 + 0.25 * 3.0 + 0.15 * 5.0, dtype=np.float32),
                rtol=1e-5,
            )
            np.testing.assert_array_equal(m_enc["vocab_size"], np.array([32], dtype=np.int64))

            # Head uses donor weights when head_donors=None
            expected_head = 0.60 * 10.0 + 0.25 * 20.0 + 0.15 * 30.0
            np.testing.assert_allclose(
                m_head["q_proj.weight"],
                np.full((4, 4), expected_head, dtype=np.float32),
                rtol=1e-5,
            )

    def test_separate_head_donors_lo_alpha_and_wise_alpha(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            anc = _make_fake_ckpt(root / "anc", enc_val=2.0, head_val=10.0, num_layers=16)
            d0 = _make_fake_ckpt(root / "d0", enc_val=6.0, head_val=50.0, num_layers=16)
            d1 = _make_fake_ckpt(root / "d1", enc_val=10.0, head_val=90.0, num_layers=16)

            # Separate head_donors: anchor head = 0.80, d0 head = 0.20, encoder w_anc = 0.50 (0.30 d0 + 0.20 d1)
            out_sep = root / "merged_sep"
            dsbm_merge(
                anc,
                [(d0, 0.30), (d1, 0.20)],
                split_layer=14,
                lo_alpha=0.10,
                out_dir=out_sep,
                head_donors=[(d0, 0.20)],
                wise_alpha=0.50,
            )
            m_enc, _ = _load_safetensors_np_pure(out_sep / "model.safetensors")
            m_head, _ = _load_safetensors_np_pure(out_sep / "joint_head.safetensors")

            # Lower layer (layer 0):
            # don_mean = (0.30/0.50)*6 + (0.20/0.50)*10 = 3.6 + 4.0 = 7.6
            # dsbm_lo = 0.90*2.0 + 0.10*7.6 = 1.8 + 0.76 = 2.56
            # wise(0.50) = 0.50*2.0 + 0.50*2.56 = 2.28
            np.testing.assert_allclose(
                m_enc["layers.0.attn.weight"],
                np.full((4, 4), 2.28, dtype=np.float32),
                rtol=1e-5,
            )

            # Upper layer (layer 14): offset +0.14
            # dsbm_hi = 0.50*2.14 + 0.30*6.14 + 0.20*10.14 = 1.07 + 1.842 + 2.028 = 4.94
            # wise(0.50) = 0.50*2.14 + 0.50*4.94 = 3.54
            np.testing.assert_allclose(
                m_enc["layers.14.attn.weight"],
                np.full((4, 4), 3.54, dtype=np.float32),
                rtol=1e-5,
            )

            # Head:
            # dsbm_head = 0.80*10.0 + 0.20*50.0 = 18.0
            # wise(0.50) = 0.50*10.0 + 0.50*18.0 = 14.0
            np.testing.assert_allclose(
                m_head["q_proj.weight"],
                np.full((4, 4), 14.0, dtype=np.float32),
                rtol=1e-5,
            )

            # Empty head_donors=[] freezes head strictly at anchor
            out_frozen_head = root / "merged_frozen_head"
            dsbm_merge(
                anc,
                [(d0, 0.40)],
                split_layer=12,
                lo_alpha=0.0,
                out_dir=out_frozen_head,
                head_donors=[],
            )
            fh_head, _ = _load_safetensors_np_pure(out_frozen_head / "joint_head.safetensors")
            np.testing.assert_allclose(fh_head["q_proj.weight"], np.full((4, 4), 10.0, dtype=np.float32))

    def test_state_dict_weight_conservation_and_validation_errors(self) -> None:
        anc = {"model.layers.15.w": np.array([2.0], dtype=np.float32), "model.embed_tokens.w": np.array([2.0], dtype=np.float32)}
        d0 = {"model.layers.15.w": np.array([2.0], dtype=np.float32), "model.embed_tokens.w": np.array([9.0], dtype=np.float32)}
        # Constant tensor conservation: if anchor == donor == 2.0 on upper layer, output == 2.0
        merged, _ = dsbm_merge_state_dicts(anc, [(d0, 0.35)], split_layer=12, lo_alpha=0.0, wise_alpha=0.6)
        np.testing.assert_allclose(merged["model.layers.15.w"], np.array([2.0], dtype=np.float32))
        np.testing.assert_allclose(merged["model.embed_tokens.w"], np.array([2.0], dtype=np.float32))

        with self.assertRaises(ValueError):
            dsbm_merge_state_dicts(anc, [(d0, 0.6), (d0, 0.5)], split_layer=12, lo_alpha=0.0)
        with self.assertRaises(ValueError):
            dsbm_merge_state_dicts(anc, [(d0, -0.1)], split_layer=12, lo_alpha=0.0)
        with self.assertRaises(ValueError):
            dsbm_merge_state_dicts(anc, [(d0, 0.2)], split_layer=12, lo_alpha=1.2)
        with self.assertRaises(ValueError):
            dsbm_merge_state_dicts(anc, [(d0, 0.2)], split_layer=12, lo_alpha=0.0, wise_alpha=-0.1)

    def test_bf16_roundtrip_and_no_heavy_top_level_imports(self) -> None:
        import os
        import subprocess
        import sys

        repo_root = Path(__file__).resolve().parents[1]
        mod_path = repo_root / "src" / "testforge" / "training" / "dsbm_tournament.py"
        env = {**os.environ, "PYTHONPATH": str(repo_root / "src")}
        code = (
            "import importlib.util, sys; "
            f"spec = importlib.util.spec_from_file_location('dsbm_standalone', {str(mod_path)!r}); "
            "mod = importlib.util.module_from_spec(spec); "
            "sys.modules['dsbm_standalone'] = mod; "
            "spec.loader.exec_module(mod); "
            "assert 'torch' not in sys.modules and 'transformers' not in sys.modules"
        )
        proc = subprocess.run(
            [sys.executable, "-c", code],
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr or proc.stdout)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            anc = root / "anc_bf16"
            d0 = root / "d0_bf16"
            out = root / "out_bf16"
            anc.mkdir()
            d0.mkdir()
            _save_safetensors_np_pure(
                {
                    "embed_tokens.weight": np.full((2, 2), 1.0, dtype=np.float32),
                    "layers.14.attn.weight": np.full((2, 2), 1.0, dtype=np.float32),
                },
                anc / "model.safetensors",
                st_dtypes={"embed_tokens.weight": "BF16", "layers.14.attn.weight": "BF16"},
            )
            _save_safetensors_np_pure(
                {
                    "embed_tokens.weight": np.full((2, 2), 5.0, dtype=np.float32),
                    "layers.14.attn.weight": np.full((2, 2), 5.0, dtype=np.float32),
                },
                d0 / "model.safetensors",
                st_dtypes={"embed_tokens.weight": "BF16", "layers.14.attn.weight": "BF16"},
            )
            dsbm_merge(anc, [(d0, 0.25)], split_layer=12, lo_alpha=0.0, out_dir=out)
            m_enc, m_dtypes = _load_safetensors_np_pure(out / "model.safetensors")
            self.assertEqual(m_dtypes["layers.14.attn.weight"], "BF16")
            np.testing.assert_allclose(m_enc["embed_tokens.weight"], np.full((2, 2), 1.0, dtype=np.float32))
            np.testing.assert_allclose(m_enc["layers.14.attn.weight"], np.full((2, 2), 2.0, dtype=np.float32), atol=1e-2)


class TestCrossDomainSweepGeneration(unittest.TestCase):
    def test_cross_domain_sweep_avoids_blind_top2_specialist_overfit(self) -> None:
        arm_results = [
            {
                "name": "tools_retr_spec_s120",
                "spec": {"subset": "tools_retr", "max_seq_len": 1536},
                "ckpt_dir": "/tmp/arms/tools_retr",
                "check_gain": 0.0120,
                "ece_delta": 0.0020,
                "acc_delta": 0.0040,
            },
            {
                "name": "arts_know_spec_s120",
                "spec": {"subset": "arts_know", "max_seq_len": 1536},
                "ckpt_dir": "/tmp/arms/arts_know",
                "check_gain": 0.0110,
                "ece_delta": 0.0030,
                "acc_delta": 0.0030,
            },
            {
                "name": "lang_nli_spec_s120",
                "spec": {"subset": "lang_nli", "max_seq_len": 1536},
                "ckpt_dir": "/tmp/arms/lang_nli",
                "check_gain": 0.0045,
                "ece_delta": -0.0010,
                "acc_delta": 0.0020,
            },
            {
                "name": "all_gentle_llrd76_s140",
                "spec": {"subset": "all", "max_seq_len": 1024},
                "ckpt_dir": "/tmp/arms/all_gentle",
                "check_gain": 0.0050,
                "ece_delta": -0.0015,
                "acc_delta": 0.0025,
            },
            {
                "name": "all_longctx_2048_s120",
                "spec": {"subset": "all", "max_seq_len": 2048},
                "ckpt_dir": "/tmp/arms/all_longctx",
                "check_gain": 0.0040,
                "ece_delta": -0.0005,
                "acc_delta": 0.0015,
            },
            {
                "name": "jev_pure_s120",
                "spec": {"subset": "jev_only", "max_seq_len": 1536},
                "ckpt_dir": "/tmp/arms/jev_pure",
                "check_gain": 0.0035,
                "ece_delta": 0.0000,
                "acc_delta": 0.0010,
            },
        ]

        specs = generate_dsbm_sweep_specs(arm_results)
        self.assertGreaterEqual(len(specs), 6)
        self.assertTrue(all(isinstance(s, DSBMSweepSpec) for s in specs))

        # Must cover high-anchor safe regimes (0.60, 0.70, 0.80, 0.85, 0.90) and split layers (12, 14, 16)
        anchors = {round(s.anchor_weight, 2) for s in specs}
        splits = {s.split_layer for s in specs}
        self.assertTrue({0.60, 0.70, 0.80, 0.85, 0.90}.issubset(anchors))
        self.assertTrue({12, 14, 16}.issubset(splits))
        names = {s.name for s in specs}
        self.assertIn("dsbm_xdom4_s14_lo0_anc85", names)
        self.assertIn("dsbm_xdom4_s16_lo0_anc90", names)

        # Must include cross-domain merges combining arts_know + lang_nli + tools_retr + all
        xdom = next(s for s in specs if s.name == "dsbm_xdom4_s12_lo0_anc60")
        donor_paths = {str(p) for p, _ in xdom.donors}
        self.assertEqual(
            donor_paths,
            {"/tmp/arms/arts_know", "/tmp/arms/lang_nli", "/tmp/arms/tools_retr", "/tmp/arms/all_gentle"},
        )
        self.assertAlmostEqual(sum(w for _, w in xdom.donors) + xdom.anchor_weight, 1.0, places=6)
        self.assertIsNotNone(xdom.head_donors)
        self.assertGreaterEqual(xdom.head_anchor_weight, 0.60)

        # Even diverse2 must NOT blindly pair tools_retr + arts_know if tools_retr was #1?
        # Here #1 is tools_retr (role=tools_retr) and #2 is arts_know (role=arts_know);
        # cross-domain 4-way + broad_longctx + spec3 + wise_alpha are all generated!
        self.assertTrue(any(s.wise_alpha is not None and s.wise_alpha < 1.0 for s in specs))
        self.assertTrue(any(s.strategy == "broad_all_longctx" for s in specs))

        # Every generated spec has valid conservation weights
        for s in specs:
            self.assertLessEqual(sum(w for _, w in s.donors), 1.0 + 1e-6)
            if s.head_donors is not None:
                self.assertLessEqual(sum(w for _, w in s.head_donors), 1.0 + 1e-6)

    def test_unhealthy_arm_is_avoided_when_healthy_peer_exists(self) -> None:
        arm_results = [
            {
                "name": "all_bad_cal",
                "spec": {"subset": "all", "max_seq_len": 1024},
                "ckpt_dir": "/tmp/arms/all_bad",
                "check_gain": 0.0200,
                "ece_delta": 0.0400,  # unhealthy calibration drift
                "acc_delta": -0.0250,
            },
            {
                "name": "all_healthy",
                "spec": {"subset": "all", "max_seq_len": 1024},
                "ckpt_dir": "/tmp/arms/all_healthy",
                "check_gain": 0.0040,
                "ece_delta": 0.0010,
                "acc_delta": 0.0020,
            },
        ]
        specs = generate_dsbm_sweep_specs(arm_results)
        self.assertTrue(specs)
        for s in specs:
            donor_paths = {str(p) for p, _ in s.donors}
            self.assertNotIn("/tmp/arms/all_bad", donor_paths)
            self.assertIn("/tmp/arms/all_healthy", donor_paths)

    def test_generate_specs_computes_deltas_from_base_check_overall(self) -> None:
        base_ov = {"soft_nll": 0.500, "accuracy": 0.800, "ece": 0.020}
        arm_results = [
            {
                "name": "all_gentle_llrd76_s140",
                "subset": "all",
                "ckpt_dir": "/tmp/arms/all_gentle",
                "check_overall": {"soft_nll": 0.492, "accuracy": 0.805, "ece": 0.019},
            },
            {
                "name": "lang_nli_spec_s120",
                "subset": "lang_nli",
                "ckpt_dir": "/tmp/arms/lang_nli",
                "check_overall": {"soft_nll": 0.495, "accuracy": 0.802, "ece": 0.021},
            },
        ]
        specs = generate_dsbm_sweep_specs(arm_results, base_check_overall=base_ov)
        self.assertGreaterEqual(len(specs), 4)
        self.assertTrue(all(isinstance(s.to_dict()["donors"], list) for s in specs))


class TestStage1AndStage2Selection(unittest.TestCase):
    def test_shortlist_excludes_raw_specialists_and_keeps_high_anchor_dsbm(self) -> None:
        candidates = [
            {
                "name": "tools_retr_spec_s120",
                "kind": "raw_arm",
                "subset": "tools_retr",
                "check_gain": 0.0150,
                "ece_delta": 0.0020,
                "acc_delta": 0.0030,
            },
            {
                "name": "all_gentle_llrd76_s140",
                "kind": "raw_arm",
                "subset": "all",
                "check_gain": 0.0040,
                "ece_delta": 0.0010,
                "acc_delta": 0.0020,
            },
            {
                "name": "dsbm_xdom4_s12_lo0_anc60",
                "kind": "dsbm",
                "anchor_weight": 0.60,
                "check_gain": 0.0060,
                "ece_delta": 0.0005,
                "acc_delta": 0.0020,
            },
            {
                "name": "dsbm_broad_longctx_s12_lo0_anc60",
                "kind": "dsbm",
                "anchor_weight": 0.60,
                "check_gain": 0.0055,
                "ece_delta": 0.0005,
                "acc_delta": 0.0015,
            },
            {
                "name": "dsbm_xdom4_s14_lo0_anc70",
                "kind": "dsbm",
                "anchor_weight": 0.70,
                "check_gain": 0.0035,
                "ece_delta": -0.0005,
                "acc_delta": 0.0015,
            },
        ]
        short = select_stage2_shortlist(candidates, max_total=4, max_dsbm=3, max_raw=1)
        names = [c["name"] for c in short]
        self.assertNotIn("tools_retr_spec_s120", names)
        self.assertIn("dsbm_xdom4_s14_lo0_anc70", names)
        self.assertIn("all_gentle_llrd76_s140", names)
        self.assertEqual(len(short), 4)

    def test_passes_fixed1k_gate_strict_per_area_floors_and_cumulative_cap(self) -> None:
        cur = {
            "balanced_skill": 42.90,
            "areas": {"knowledge": 0.199, "language": 0.401, "retrieval": 0.620, "tools": 0.611, "arts": 0.366},
        }
        # Rejects -0.005 single-area drop even when overall skill jumps +0.25
        cand_drop = {
            "balanced_skill": 43.15,
            "areas": {"knowledge": 0.199, "language": 0.396, "retrieval": 0.640, "tools": 0.611, "arts": 0.366},
        }
        ok, _, _, msg = passes_fixed1k_gate(cand_drop, cur)
        self.assertFalse(ok)
        self.assertIn("language", msg)

        # Rejects multi-area erosion (-0.0025 across 3 areas = 0.0075 > max_neg_area_sum 0.006)
        cand_erosion = {
            "balanced_skill": 43.05,
            "areas": {"knowledge": 0.1965, "language": 0.3985, "retrieval": 0.635, "tools": 0.612, "arts": 0.3635},
        }
        ok_er, _, _, msg_er = passes_fixed1k_gate(cand_erosion, cur)
        self.assertFalse(ok_er)
        self.assertIn("max_neg_area_sum", msg_er)

        # Accepts balanced lift within <= 0.003 floor and <= 0.006 cumulative drop
        cand_good = {
            "balanced_skill": 43.04,
            "areas": {"knowledge": 0.198, "language": 0.400, "retrieval": 0.635, "tools": 0.614, "arts": 0.364},
        }
        ok_good, gain, deltas, _ = passes_fixed1k_gate(cand_good, cur)
        self.assertTrue(ok_good)
        self.assertAlmostEqual(gain, 0.14)
        self.assertAlmostEqual(deltas["arts"], -0.002)

    def test_choose_stage2_winner_prefers_dsbm_within_margin(self) -> None:
        evals = [
            {
                "name": "all_gentle_llrd76_s140",
                "kind": "raw_arm",
                "passed": True,
                "fixed1k": {"balanced_skill": 43.08},
                "area_deltas": {"knowledge": 0.001, "language": -0.001, "retrieval": 0.010, "tools": 0.001, "arts": 0.000},
                "ece_delta": 0.002,
            },
            {
                "name": "dsbm_xdom4_s14_lo0_anc70",
                "kind": "dsbm",
                "passed": True,
                "fixed1k": {"balanced_skill": 43.02},
                "area_deltas": {"knowledge": 0.002, "language": 0.001, "retrieval": 0.007, "tools": 0.001, "arts": 0.001},
                "ece_delta": 0.000,
            },
        ]
        winner = choose_stage2_winner(evals, dsbm_preference_margin=0.10)
        self.assertIsNotNone(winner)
        self.assertEqual(winner["name"], "dsbm_xdom4_s14_lo0_anc70")

        # If raw beats DSBM by > margin, raw wins
        evals[0]["fixed1k"]["balanced_skill"] = 43.20
        winner2 = choose_stage2_winner(evals, dsbm_preference_margin=0.10)
        self.assertIsNotNone(winner2)
        self.assertEqual(winner2["name"], "all_gentle_llrd76_s140")

        # If none pass, returns None
        self.assertIsNone(choose_stage2_winner([{"name": "x", "passed": False}]))

    def test_passes_full_di03_gate_thresholds_and_area_floors(self) -> None:
        best_full = {
            "balanced_skill": 42.96,
            "areas": {"knowledge": 0.141, "language": 0.454, "retrieval": 0.655, "tools": 0.617, "arts": 0.317},
        }
        # Accepts small real full DI 0.3 lift (>= +0.01) with safe area deltas
        cand_ok = {
            "balanced_skill": 42.98,
            "areas": {"knowledge": 0.143, "language": 0.452, "retrieval": 0.656, "tools": 0.617, "arts": 0.316},
        }
        ok, gain, deltas, msg = passes_full_di03_gate(cand_ok, best_full)
        self.assertTrue(ok)
        self.assertAlmostEqual(gain, 0.02)
        self.assertAlmostEqual(deltas["language"], -0.002)
        self.assertIn("full_gate_passed", msg)

        # Rejects gain < min_skill_gain (0.005 < 0.01)
        cand_flat = {
            "balanced_skill": 42.965,
            "areas": {"knowledge": 0.141, "language": 0.454, "retrieval": 0.656, "tools": 0.617, "arts": 0.317},
        }
        ok_flat, _, _, msg_flat = passes_full_di03_gate(cand_flat, best_full)
        self.assertFalse(ok_flat)
        self.assertIn("skill_gain", msg_flat)

        # Rejects single-area drop exceeding max_area_drop (-0.006 < -0.005)
        cand_drop = {
            "balanced_skill": 43.05,
            "areas": {"knowledge": 0.145, "language": 0.448, "retrieval": 0.660, "tools": 0.619, "arts": 0.317},
        }
        ok_drop, _, _, msg_drop = passes_full_di03_gate(cand_drop, best_full)
        self.assertFalse(ok_drop)
        self.assertIn("language", msg_drop)

        # Rejects negative-area sum exceeding max_neg_area_sum (3 * -0.004 = 0.012 > 0.010)
        cand_erosion = {
            "balanced_skill": 43.02,
            "areas": {"knowledge": 0.150, "language": 0.450, "retrieval": 0.651, "tools": 0.617, "arts": 0.313},
        }
        ok_er, _, _, msg_er = passes_full_di03_gate(cand_erosion, best_full)
        self.assertFalse(ok_er)
        self.assertIn("max_neg_area_sum", msg_er)


if __name__ == "__main__":
    unittest.main()
