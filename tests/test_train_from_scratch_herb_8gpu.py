"""Unit tests for ``scripts/train_from_scratch_herb_8gpu.py``.

Written with stdlib ``unittest`` and ``_HAS_TORCH`` import guards so CPU-only hub
``pytest`` runs collect and skip Torch tests without ``ModuleNotFoundError``.
"""

from __future__ import annotations

import json
import socket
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
    import torch.distributed as dist
    import torch.multiprocessing as mp
    import train_from_scratch_herb_8gpu as trainer  # noqa: E402

    _HAS_TORCH = True
except ImportError:  # pragma: no cover
    torch = None  # type: ignore[assignment]
    dist = None  # type: ignore[assignment]
    mp = None  # type: ignore[assignment]
    trainer = None  # type: ignore[assignment]
    _HAS_TORCH = False


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _ddp_gloo_worker(rank: int, world_size: int, port: int, out_dir_str: str) -> None:
    import os

    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    os.environ["RANK"] = str(rank)
    os.environ["LOCAL_RANK"] = str(rank)
    os.environ["WORLD_SIZE"] = str(world_size)
    try:
        rc = trainer.main(
            [
                "--dry-run",
                "--device",
                "cpu",
                "--tier",
                "herb_50m_proxy",
                "--steps",
                "2",
                "--eval-every",
                "2",
                "--micro-batch-size",
                "2",
                "--grad-accum-steps",
                "2",
                "--seq-len",
                "32",
                "--out-dir",
                out_dir_str,
            ]
        )
        assert rc == 0
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


@unittest.skipUnless(_HAS_TORCH, "PyTorch required for 8-GPU from-scratch trainer tests")
class TestTrainFromScratchHerb8GPU(unittest.TestCase):
    def test_masked_only_mlm_head_loss_and_grad_equivalence(self) -> None:
        from testforge.modeling.herb_foundation import HerbFoundationForMaskedLM

        cfg = trainer.build_foundation_config("herb_50m_proxy", dry_run=True, use_flash_attn=False)
        torch.manual_seed(123)
        ref_model = HerbFoundationForMaskedLM(cfg)
        torch.manual_seed(123)
        opt_model = HerbFoundationForMaskedLM(cfg)

        ids = torch.randint(20, 400, (2, 32), dtype=torch.long)
        attn = torch.ones((2, 32), dtype=torch.bool)
        labels = torch.full((2, 32), -100, dtype=torch.long)
        labels[0, [3, 7, 15]] = ids[0, [3, 7, 15]]
        labels[1, [2, 11, 20, 29]] = ids[1, [2, 11, 20, 29]]

        ref_loss = ref_model(ids, attention_mask=attn, labels=labels)["loss"]
        opt_loss = trainer.compute_masked_mlm_loss(
            opt_model.backbone,
            opt_model.head,
            opt_model.cls,
            ids,
            attention_mask=attn,
            labels=labels,
            amp_enabled=False,
            use_flash_attn=False,
        )
        self.assertTrue(torch.allclose(ref_loss, opt_loss, atol=1e-5, rtol=1e-5))

        ref_loss.backward()
        opt_loss.backward()
        for (na, pa), (nb, pb) in zip(
            ref_model.named_parameters(), opt_model.named_parameters(), strict=True
        ):
            self.assertEqual(na, nb)
            assert pa.grad is not None and pb.grad is not None
            self.assertTrue(
                torch.allclose(pa.grad, pb.grad, atol=1e-5, rtol=1e-5),
                f"Gradient mismatch on {na}",
            )

    def test_fail_closed_firewall_receipt_gate(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with self.assertRaises(FileNotFoundError):
                trainer.validate_corpus_firewall_receipt(root)

            receipt = root / "eval_firewall_receipt.json"
            bad_cases = [
                {"verdict": "NO-GO", "total_violations": 0, "six_gram_collisions": 0, "karpo_kd_rows": 0},
                {"verdict": "GO", "total_violations": 1, "six_gram_collisions": 0, "karpo_kd_rows": 0},
                {"verdict": "GO", "total_violations": 0, "six_gram_collisions": 2, "karpo_kd_rows": 0},
                {"verdict": "GO", "total_violations": 0, "six_gram_collisions": 0, "karpo_kd_rows": 5},
            ]
            for payload in bad_cases:
                receipt.write_text(json.dumps(payload), encoding="utf-8")
                with self.assertRaises(RuntimeError):
                    trainer.validate_corpus_firewall_receipt(root)

            receipt.write_text(
                json.dumps(
                    {
                        "verdict": "GO",
                        "total_violations": 0,
                        "six_gram_collisions": 0,
                        "karpo_kd_rows": 0,
                    }
                ),
                encoding="utf-8",
            )
            ok = trainer.validate_corpus_firewall_receipt(root)
            self.assertEqual(ok["verdict"], "GO")

    def test_multi_shard_manifest_discovery_and_rank_sharding(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for idx in range(2):
                (root / f"mlm_train_00{idx}.jsonl").write_text(
                    "\n".join(
                        json.dumps({"input_ids": [30 + idx * 10 + j] * 16})
                        for j in range(4)
                    )
                    + "\n",
                    encoding="utf-8",
                )
                (root / f"decision_train_00{idx}.jsonl").write_text(
                    "\n".join(
                        json.dumps(
                            {
                                "input_ids": [0, 32, 15, 33, 15, 34, 15, 35],
                                "q_span": [3, 4],
                                "o_spans": [[5, 6], [7, 8]],
                                "q_type": 0,
                                "gold_index": idx,
                                "slice_tag": f"slice_{idx}_{j}",
                            }
                        )
                        for j in range(4)
                    )
                    + "\n",
                    encoding="utf-8",
                )
            (root / "mlm_val.jsonl").write_text(
                json.dumps({"input_ids": [40] * 16}) + "\n", encoding="utf-8"
            )
            (root / "decision_val.jsonl").write_text(
                json.dumps(
                    {
                        "input_ids": [0, 32, 15, 33, 15, 34, 15, 35],
                        "q_span": [3, 4],
                        "o_spans": [[5, 6], [7, 8]],
                        "q_type": 2,
                        "gold_index": 0,
                    }
                )
                + "\n",
                encoding="utf-8",
            )
            (root / "manifest.json").write_text(
                json.dumps(
                    {
                        "files": {
                            "mlm_train_shards": [
                                {"path": "mlm_train_000.jsonl"},
                                {"path": "mlm_train_001.jsonl"},
                            ],
                            "decision_train_shards": [
                                {"path": "decision_train_000.jsonl"},
                                {"path": "decision_train_001.jsonl"},
                            ],
                            "mlm_val": {"path": "mlm_val.jsonl"},
                            "decision_val": {"path": "decision_val.jsonl"},
                        }
                    }
                ),
                encoding="utf-8",
            )
            shards = trainer.discover_corpus_shards(root)
            self.assertEqual(len(shards["mlm_train"]), 2)
            self.assertEqual(len(shards["decision_train"]), 2)

            b0 = trainer.StreamingShardBatcher(
                shards["decision_train"],
                normalize_fn=lambda r: trainer._normalize_decision_row(r, max_seq_len=64, vocab_size=512),
                rank=0,
                world_size=2,
                seed=77,
            )
            b1 = trainer.StreamingShardBatcher(
                shards["decision_train"],
                normalize_fn=lambda r: trainer._normalize_decision_row(r, max_seq_len=64, vocab_size=512),
                rank=1,
                world_size=2,
                seed=77,
            )
            s0 = {row["slice"] for row in b0.next_batch(4)}
            s1 = {row["slice"] for row in b1.next_batch(4)}
            self.assertTrue(s0.isdisjoint(s1))

    def test_plan_only_and_dry_run_firewall_corpus_execution(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            out_dir = root / "out"
            plan_json = root / "plan.json"
            rc_plan = trainer.main(
                [
                    "--plan-only",
                    "--offline-synthetic",
                    "--tier",
                    "herb_150m",
                    "--gradient-checkpointing",
                    "--use-flash-attn",
                    "false",
                    "--out-dir",
                    str(out_dir),
                    "--out-json",
                    str(plan_json),
                ]
            )
            self.assertEqual(rc_plan, 0)
            plan = json.loads(plan_json.read_text(encoding="utf-8"))
            self.assertEqual(plan["tier"], "herb_150m")
            self.assertTrue(plan["gradient_checkpointing"])
            self.assertFalse(plan["use_flash_attn"])

            # Build a firewall-cleared synthetic corpus dir on disk to test full gate + training + export.
            cdir = root / "corpus"
            cdir.mkdir(parents=True, exist_ok=True)
            syn = trainer.build_synthetic_pretrain_corpus(vocab_size=512, seq_len=64, seed=11)
            for name in ("mlm_train", "mlm_val", "decision_train", "decision_val"):
                (cdir / f"{name}.jsonl").write_text(
                    "\n".join(json.dumps(r) for r in syn[name]) + "\n", encoding="utf-8"
                )
            (cdir / "eval_firewall_receipt.json").write_text(
                json.dumps(
                    {
                        "verdict": "GO",
                        "total_violations": 0,
                        "six_gram_collisions": 0,
                        "karpo_kd_rows": 0,
                    }
                ),
                encoding="utf-8",
            )
            rc = trainer.main(
                [
                    "--dry-run",
                    "--device",
                    "cpu",
                    "--tier",
                    "herb_150m",
                    "--corpus-dir",
                    str(cdir),
                    "--steps",
                    "4",
                    "--eval-every",
                    "2",
                    "--grad-accum-steps",
                    "2",
                    "--micro-batch-size",
                    "2",
                    "--seq-len",
                    "64",
                    "--gradient-checkpointing",
                    "--out-dir",
                    str(out_dir),
                ]
            )
            self.assertEqual(rc, 0)
            rep_path = out_dir / "from_scratch_phase1_report.json"
            self.assertTrue(rep_path.is_file())
            rep = json.loads(rep_path.read_text(encoding="utf-8"))
            self.assertEqual(rep["zero_wd_violations"], 0)
            self.assertEqual(rep["nan_inf_count"], 0)
            self.assertEqual(rep["rank_gate_shape"], [])
            self.assertEqual(rep["bundle_export"]["rank_gate_shape"], [])
            self.assertGreaterEqual(rep["fp8_quant_snr"]["min_snr_db"], 28.0)
            self.assertEqual(rep["firewall_gate"]["verdict"], "GO")
            self.assertIn("cum_flops", rep["final_metrics"])
            self.assertIn("val_sys1_acc", rep["final_metrics"])

    def test_ddp_gloo_two_rank_no_sync_step(self) -> None:
        if not dist.is_available():
            self.skipTest("torch.distributed unavailable")
        with tempfile.TemporaryDirectory() as tmp:
            port = _free_port()
            mp.spawn(_ddp_gloo_worker, args=(2, port, tmp), nprocs=2, join=True)
            rep = json.loads((Path(tmp) / "from_scratch_phase1_report.json").read_text(encoding="utf-8"))
            self.assertEqual(rep["world_size"], 2)
            self.assertTrue(rep["ddp_active"])
            self.assertEqual(rep["zero_wd_violations"], 0)
            self.assertEqual(rep["nan_inf_count"], 0)
            self.assertEqual(rep["bundle_export"]["rank_gate_shape"], [])

    def test_init_bundle_stage2_resume(self) -> None:
        from testforge.modeling.herb_foundation import load_herb_bundle

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            p1_out = root / "phase1"
            rc1 = trainer.main(
                [
                    "--dry-run",
                    "--device",
                    "cpu",
                    "--tier",
                    "herb_50m_proxy",
                    "--stage-label",
                    "phase1",
                    "--steps",
                    "2",
                    "--eval-every",
                    "2",
                    "--micro-batch-size",
                    "2",
                    "--grad-accum-steps",
                    "2",
                    "--seq-len",
                    "32",
                    "--max-seq-len",
                    "512",
                    "--out-dir",
                    str(p1_out),
                ]
            )
            self.assertEqual(rc1, 0)
            p1_bundle = p1_out / "bundle"
            self.assertTrue((p1_bundle / "mlm_head.safetensors").is_file())
            loaded = load_herb_bundle(p1_bundle, device="cpu")
            self.assertEqual(list(loaded.head.rank_gate.shape), [])

            # Resume into Stage-2 with expanded max_seq_len and stage2_4k label.
            s2_out = root / "stage2"
            rc2 = trainer.main(
                [
                    "--dry-run",
                    "--device",
                    "cpu",
                    "--tier",
                    "herb_50m_proxy",
                    "--stage-label",
                    "stage2_4k",
                    "--init-bundle",
                    str(p1_bundle),
                    "--steps",
                    "2",
                    "--eval-every",
                    "2",
                    "--micro-batch-size",
                    "2",
                    "--grad-accum-steps",
                    "2",
                    "--seq-len",
                    "32",
                    "--max-seq-len",
                    "1024",
                    "--muon-lr",
                    "5e-4",
                    "--adamw-lr",
                    "1.5e-4",
                    "--out-dir",
                    str(s2_out),
                ]
            )
            self.assertEqual(rc2, 0)
            s2_rep = json.loads((s2_out / "from_scratch_phase1_report.json").read_text(encoding="utf-8"))
            self.assertEqual(s2_rep["stage_label"], "stage2_4k")
            self.assertEqual(s2_rep["init_bundle"], str(p1_bundle))
            self.assertEqual(s2_rep["rank_gate_shape"], [])
            self.assertEqual(s2_rep["bundle_export"]["rank_gate_shape"], [])
            self.assertEqual(s2_rep["zero_wd_violations"], 0)
            self.assertEqual(s2_rep["nan_inf_count"], 0)
            s2_cfg = json.loads((s2_out / "bundle" / "config.json").read_text(encoding="utf-8"))
            self.assertEqual(s2_cfg["max_position_embeddings"], 1024)

            # Verify backwards compatibility when Phase-1 bundle lacks mlm_head.safetensors.
            (p1_bundle / "mlm_head.safetensors").unlink()
            s2_compat_out = root / "stage2_compat"
            rc3 = trainer.main(
                [
                    "--dry-run",
                    "--device",
                    "cpu",
                    "--tier",
                    "herb_50m_proxy",
                    "--stage-label",
                    "stage2_compat",
                    "--init-bundle",
                    str(p1_bundle),
                    "--steps",
                    "1",
                    "--eval-every",
                    "1",
                    "--micro-batch-size",
                    "2",
                    "--grad-accum-steps",
                    "1",
                    "--seq-len",
                    "32",
                    "--max-seq-len",
                    "1024",
                    "--out-dir",
                    str(s2_compat_out),
                ]
            )
            self.assertEqual(rc3, 0)

    def test_v2_1b_sixty_shard_relative_manifest_and_column_projection(self) -> None:
        try:
            import pyarrow as pa
            import pyarrow.parquet as pq
        except ImportError:
            self.skipTest("pyarrow required for Zstd Parquet shard streaming test")

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            mlm_entries = []
            for idx in range(64):
                fname = f"mlm_train_w{idx % 3}_{idx:04d}.parquet"
                tbl = pa.table(
                    {
                        "input_ids": [[32 + idx, 33 + idx, 16, 34 + idx]],
                        "labels": [[-100, -100, 99 + idx, -100]],
                        "attention_mask": [[1, 1, 1, 1]],
                        "raw_ids": [[32 + idx, 33 + idx, 99 + idx, 34 + idx]],
                        "doc_id": [f"doc_{idx}"],
                    }
                )
                pq.write_table(tbl, str(root / fname), compression="zstd")
                mlm_entries.append({"path": fname})

            dec_entries = []
            for idx in range(12):
                fname = f"decision_train_{idx:04d}.parquet"
                tbl = pa.table(
                    {
                        "input_ids": [[0, 32, 15, 33, 15, 34, 15, 35]],
                        "q_span": [[3, 4]],
                        "o_spans": [[[5, 6], [7, 8]]],
                        "q_type": [0],
                        "gold_index": [idx % 2],
                        "slice_tag": [f"sl_{idx}"],
                        "state_text": ["unused heavy text" * 20],
                    }
                )
                pq.write_table(tbl, str(root / fname), compression="zstd")
                dec_entries.append({"filename": fname})

            pq.write_table(
                pa.table({"input_ids": [[40, 41, 42, 43]], "labels": [[-100, 41, -100, -100]], "attention_mask": [[1, 1, 1, 1]]}),
                str(root / "mlm_val.parquet"),
                compression="zstd",
            )
            pq.write_table(
                pa.table(
                    {
                        "input_ids": [[0, 32, 15, 33, 15, 34, 15, 35]],
                        "q_span": [[3, 4]],
                        "o_spans": [[[5, 6], [7, 8]]],
                        "q_type": [2],
                        "gold_index": [0],
                        "slice_tag": ["val_sl"],
                    }
                ),
                str(root / "decision_val.parquet"),
                compression="zstd",
            )
            (root / "manifest.json").write_text(
                json.dumps(
                    {
                        "files": {
                            "mlm_train_shards": mlm_entries,
                            "decision_train_shards": dec_entries,
                            "mlm_val": {"path": "mlm_val.parquet"},
                            "decision_val": {"path": "decision_val.parquet"},
                        }
                    }
                ),
                encoding="utf-8",
            )

            shards = trainer.discover_corpus_shards(root)
            self.assertEqual(len(shards["mlm_train"]), 64)
            self.assertEqual(len(shards["decision_train"]), 12)

            # Verify shard-level 8-rank disjointness and column projection.
            seen_per_rank: list[set[int]] = []
            for rank in range(8):
                b = trainer.StreamingShardBatcher(
                    shards["mlm_train"],
                    normalize_fn=lambda r: trainer._normalize_mlm_row(
                        r, seq_len=4, vocab_size=512, rng=trainer.random.Random(0)
                    ),
                    rank=rank,
                    world_size=8,
                    seed=2026,
                    columns=trainer._MLM_PARQUET_COLUMNS,
                )
                rows = b.next_batch(8)
                seen_per_rank.append({r["labels"][2] for r in rows})
            all_seen = set().union(*seen_per_rank)
            self.assertEqual(len(all_seen), 64)

            dec_cols = trainer._decision_read_columns(shards["decision_train"])
            self.assertIsNotNone(dec_cols)
            self.assertNotIn("state_text", dec_cols or ())
            raw_dec = list(trainer._iter_shard_file(shards["decision_train"][0], columns=dec_cols))
            self.assertNotIn("state_text", raw_dec[0])


if __name__ == "__main__":
    unittest.main()
