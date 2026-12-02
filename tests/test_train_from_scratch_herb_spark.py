"""Unit tests for ``scripts/train_from_scratch_herb_spark.py``.

Written strictly with stdlib ``unittest`` so tests run identically both under
``pytest`` on ``testforge-hub`` and via ``python -m unittest`` on DGX Sparks.
"""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC_ROOT = _REPO_ROOT / "src"
_SCRIPTS_ROOT = _REPO_ROOT / "scripts"
for _p in (str(_SRC_ROOT), str(_SCRIPTS_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

try:
    import torch
    import train_from_scratch_herb_spark as trainer  # noqa: E402
    from testforge.training.herb_optim import (  # noqa: E402
        build_herb_pretrain_param_groups,
        summarize_param_groups,
    )
    from testforge.training.losses import audit_zero_wd_names  # noqa: E402

    _HAS_TORCH = True
except ImportError:  # pragma: no cover
    torch = None  # type: ignore[assignment]
    trainer = None  # type: ignore[assignment]
    _HAS_TORCH = False


@unittest.skipUnless(_HAS_TORCH, "PyTorch required for from-scratch trainer tests")
class TestTrainFromScratchHerbSpark(unittest.TestCase):
    def test_shared_backbone_identity_and_identical_seed_init(self) -> None:
        cfg = trainer.build_foundation_config("herb_50m_proxy", dry_run=True)
        self.assertEqual(cfg.attn_implementation, "sdpa")

        joint_a, sha_a = trainer.create_seeded_joint_models(
            cfg, seed=777, device=torch.device("cpu")
        )
        joint_b, sha_b = trainer.create_seeded_joint_models(
            cfg, seed=777, device=torch.device("cpu")
        )
        self.assertIs(joint_a.mlm_model.backbone, joint_a.dec_model.backbone)
        self.assertIs(joint_a.backbone, joint_a.mlm_model.backbone)
        self.assertEqual(sha_a, sha_b)
        self.assertEqual(list(joint_a.head.rank_gate.shape), [])

        for (na, pa), (nb, pb) in zip(
            joint_a.named_parameters(), joint_b.named_parameters(), strict=True
        ):
            self.assertEqual(na, nb)
            self.assertTrue(torch.equal(pa, pb), f"Seed mismatch on parameter {na}")

    def test_zero_wd_audit_and_param_group_partition(self) -> None:
        cfg = trainer.build_foundation_config("herb_50m_proxy", dry_run=True)
        joint, _ = trainer.create_seeded_joint_models(cfg, seed=42, device=torch.device("cpu"))

        groups_hybrid = build_herb_pretrain_param_groups(
            joint, optimizer_mode="muon_adamw_hybrid"
        )
        self.assertEqual(audit_zero_wd_names(groups_hybrid), [])
        summary_hybrid = summarize_param_groups(groups_hybrid)
        self.assertGreater(summary_hybrid["muon_params"], 0)
        self.assertGreater(summary_hybrid["adamw_zero_wd_params"], 0)

        groups_adamw = build_herb_pretrain_param_groups(joint, optimizer_mode="adamw")
        self.assertEqual(audit_zero_wd_names(groups_adamw), [])
        summary_adamw = summarize_param_groups(groups_adamw)
        self.assertEqual(summary_adamw["muon_params"], 0)

        xfer_groups = build_herb_pretrain_param_groups(
            joint.dec_model, optimizer_mode="muon_adamw_hybrid"
        )
        self.assertEqual(audit_zero_wd_names(xfer_groups), [])

    def test_tokens_to_target_speedup_interpolation(self) -> None:
        adamw_hist = [
            {"step": 0, "tokens_seen": 0, "val_mlm_loss": 4.0},
            {"step": 5, "tokens_seen": 500, "val_mlm_loss": 3.0},
            {"step": 10, "tokens_seen": 1000, "val_mlm_loss": 2.0},
        ]
        muon_hist = [
            {"step": 0, "tokens_seen": 0, "val_mlm_loss": 4.0},
            {"step": 5, "tokens_seen": 500, "val_mlm_loss": 2.0},
            {"step": 10, "tokens_seen": 1000, "val_mlm_loss": 1.4},
        ]
        res = trainer.compute_tokens_to_target_speedup(
            adamw_hist, muon_hist, metric_key="val_mlm_loss"
        )
        self.assertEqual(res["target_loss"], 2.0)
        self.assertEqual(res["adamw_tokens_to_target"], 1000.0)
        self.assertEqual(res["muon_tokens_to_target"], 500.0)
        self.assertAlmostEqual(res["speedup_ratio"], 2.0, places=4)

    def test_corpus_loader_jsonl_and_manifest_discovery(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            mlm_tr = root / "mlm_train.jsonl"
            mlm_va = root / "mlm_val.jsonl"
            sys1_tr = root / "sys1_train.jsonl"
            sys1_va = root / "sys1_val.jsonl"

            mlm_rows = [
                {"input_ids": [20 + ((i + j) % 40) for j in range(32)]}
                for i in range(6)
            ]
            mlm_tr.write_text(
                "\n".join(json.dumps(r) for r in mlm_rows) + "\n", encoding="utf-8"
            )
            mlm_va.write_text(
                "\n".join(json.dumps(r) for r in mlm_rows[:2]) + "\n", encoding="utf-8"
            )

            s1_raw = [
                {
                    "state": {"signal": "alpha", "count": i},
                    "question": "Which option matches alpha?",
                    "options": ["alpha", "beta"],
                    "label": 0,
                    "task_type": "choice",
                    "slice": "arcC",
                }
                for i in range(6)
            ]
            sys1_tr.write_text(
                "\n".join(json.dumps(r) for r in s1_raw) + "\n", encoding="utf-8"
            )
            sys1_va.write_text(
                "\n".join(json.dumps(r) for r in s1_raw[:2]) + "\n", encoding="utf-8"
            )
            (root / "manifest.json").write_text(
                json.dumps(
                    {
                        "mlm_train": "mlm_train.jsonl",
                        "mlm_val": "mlm_val.jsonl",
                        "sys1_train": "sys1_train.jsonl",
                        "sys1_val": "sys1_val.jsonl",
                    }
                ),
                encoding="utf-8",
            )

            corpus = trainer.load_pretrain_corpus(
                corpus_dir=root,
                mlm_train_path=None,
                mlm_val_path=None,
                sys1_train_path=None,
                sys1_val_path=None,
                offline_synthetic=False,
                vocab_size=512,
                seq_len=32,
                max_seq_len=256,
                tokenizer_dir=None,
                seed=99,
            )
            self.assertEqual(len(corpus["mlm_train"]), 6)
            self.assertEqual(len(corpus["mlm_val"]), 2)
            self.assertEqual(len(corpus["sys1_train"]), 6)
            self.assertEqual(len(corpus["sys1_val"]), 2)
            self.assertEqual(len(corpus["mlm_train"][0]["input_ids"]), 32)
            self.assertEqual(corpus["sys1_train"][0]["slice"], "arcC")
            self.assertEqual(len(corpus["sys1_train"][0]["o_spans"]), 2)

    def test_manifest_files_mapping_and_slice_tag(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            mlm_p = root / "mlm_train.jsonl"
            dec_p = root / "decision_train.jsonl"
            mlm_p.write_text(
                json.dumps({"input_ids": [24] * 16, "labels": [-100] * 16}) + "\n",
                encoding="utf-8",
            )
            dec_p.write_text(
                json.dumps(
                    {
                        "input_ids": [0, 20, 21, 15, 22, 15, 23, 15, 24],
                        "q_span": [4, 5],
                        "o_spans": [[6, 7], [8, 9]],
                        "q_type": 2,
                        "gold_index": 1,
                        "slice_tag": "negation",
                    }
                )
                + "\n",
                encoding="utf-8",
            )
            (root / "manifest.json").write_text(
                json.dumps(
                    {
                        "files": {
                            "mlm_train": {"path": "/nonexistent/host/mlm_train.jsonl"},
                            "decision_train": {"path": str(dec_p)},
                        }
                    }
                ),
                encoding="utf-8",
            )
            corpus = trainer.load_pretrain_corpus(
                corpus_dir=root,
                mlm_train_path=None,
                mlm_val_path=None,
                sys1_train_path=None,
                sys1_val_path=None,
                offline_synthetic=False,
                vocab_size=512,
                seq_len=16,
                max_seq_len=128,
                tokenizer_dir=None,
            )
            self.assertEqual(len(corpus["mlm_train"]), 1)
            self.assertEqual(corpus["sys1_train"][0]["slice"], "negation")
            self.assertEqual(corpus["sys1_train"][0]["herb_type"], 2)
            self.assertEqual(corpus["sys1_train"][0]["target_probs"], [0.0, 1.0])

    def test_end_to_end_dry_run_campaign_and_bundle_roundtrip(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out_json = Path(tmp) / "receipt.json"
            bundle_dir = Path(tmp) / "bundles"
            rc = trainer.main(
                [
                    "--dry-run",
                    "--device",
                    "cpu",
                    "--steps",
                    "6",
                    "--eval-every",
                    "3",
                    "--transfer-steps",
                    "4",
                    "--secondary-steps",
                    "4",
                    "--batch-size",
                    "2",
                    "--secondary-batch-size",
                    "2",
                    "--seq-len",
                    "64",
                    "--bundle-dir",
                    str(bundle_dir),
                    "--out",
                    str(out_json),
                ]
            )
            self.assertEqual(rc, 0)
            self.assertTrue(out_json.is_file())
            report = json.loads(out_json.read_text(encoding="utf-8"))

            self.assertEqual(report["schema_version"], "from_scratch_pretrain_spark_v1")
            self.assertTrue(report["paired_identical_init"])
            self.assertEqual(len(report["init_backbone_sha256"]), 1)

            arm_names = [a["arm"] for a in report["paired_arms"]]
            self.assertEqual(arm_names, ["adamw_joint", "muon_joint", "muon_mlm_transfer"])
            self.assertEqual(len(report["secondary_tier_runs"]), 1)
            self.assertEqual(report["secondary_tier_runs"][0]["tier"], "herb_150m")

            for arm in report["paired_arms"] + report["secondary_tier_runs"]:
                self.assertFalse(arm["use_flash_attn"])
                self.assertEqual(arm["attn_implementation"], "sdpa")
                self.assertEqual(arm["zero_wd_violations"], 0)
                self.assertEqual(arm["nan_inf_count"], 0)
                self.assertEqual(arm["rank_gate_shape"], [])
                self.assertGreaterEqual(arm["fp8_quant_snr"]["min_snr_db"], 28.0)
                last = arm["history"][-1]
                for key in (
                    "step",
                    "tokens_seen",
                    "cum_flops",
                    "val_mlm_loss",
                    "val_sys1_loss",
                    "val_sys1_acc",
                    "tok_per_s",
                    "peak_vram_mib",
                ):
                    self.assertIn(key, last)

            xfer_arm = report["paired_arms"][2]
            self.assertIsNotNone(xfer_arm["transfer_probe"])
            self.assertEqual(xfer_arm["transfer_probe"]["transfer_steps"], 4)

            muon_arm = report["paired_arms"][1]
            self.assertIsNotNone(muon_arm["bundle_export"])
            self.assertEqual(muon_arm["bundle_export"]["rank_gate_shape"], [])
            self.assertLess(muon_arm["bundle_export"]["roundtrip_max_abs_diff"], 0.05)

            self.assertEqual(report["gates"]["zero_wd_violations"], 0)
            self.assertEqual(report["gates"]["nan_inf_count"], 0)
            self.assertTrue(report["gates"]["all_fp8_ge_28db"])
            self.assertTrue(report["gates"]["rank_gate_all_scalar"])
            self.assertGreaterEqual(len(report["isoflop_probe_points"]), 3)
            self.assertIsNotNone(report["isoflop_scaling_fit"])


if __name__ == "__main__":
    unittest.main()
