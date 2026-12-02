"""Unit tests for `scripts/build_pretrain_shards_v2_1b.py` (3-Spark >= 1B streaming corpus)."""

from __future__ import annotations

import contextlib
import gzip
import json
import subprocess
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

_REPO = Path(__file__).resolve().parent.parent
for _p in (str(_REPO / "src"), str(_REPO / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import build_pretrain_shards_v2_1b as v2_mod  # noqa: E402
from testforge.eval.eval_firewall import text_fingerprint  # noqa: E402

try:
    from train_from_scratch_herb_8gpu import (  # noqa: E402
        discover_corpus_shards,
        validate_corpus_firewall_receipt,
    )

    _HAS_8GPU_TRAINER = True
except ImportError:  # pragma: no cover - CPU hub without torch
    discover_corpus_shards = None  # type: ignore[assignment]
    validate_corpus_firewall_receipt = None  # type: ignore[assignment]
    _HAS_8GPU_TRAINER = False


def _write_dummy_firewall(
    path: Path,
    *,
    blocked_texts: tuple[str, ...] = ("sealed prompt never allowed in pretrain v2 1b shards",),
    blocked_ids: tuple[str, ...] = ("sealed_case_v2_001",),
) -> None:
    payload = {
        "schema_version": "eval_firewall_v1",
        "text_hashes": [text_fingerprint(t) for t in blocked_texts],
        "case_ids": list(blocked_ids),
        "image_hashes": [],
    }
    path.write_text(json.dumps(payload), encoding="utf-8")


class TestBuildPretrainShardsV21B(unittest.TestCase):
    def test_numpy_vectorized_masking_preserves_specials_and_50_50_modes(self) -> None:
        rng = np.random.default_rng(123)
        raw = rng.integers(17, v2_mod.VOCAB_SIZE, size=(128, 512), dtype=np.int32)
        # Inject boundary special tokens (0, 15, 16) at varied positions.
        raw[:, 0] = v2_mod.BOS_TOKEN_ID
        raw[:, 64] = v2_mod.SEP_TOKEN_ID
        raw[:, 128] = v2_mod.MASK_TOKEN_ID
        raw[:, 255] = v2_mod.EOS_TOKEN_ID

        masked, labels = v2_mod.vectorized_mask_blocks_np(raw, rng=rng, mask_prob=0.15, mean_span_len=3.0)
        self.assertEqual(masked.shape, (128, 512))
        self.assertEqual(labels.shape, (128, 512))
        # Special tokens must NEVER be masked in labels or input_ids.
        for pos, expected in ((0, 0), (64, 15), (128, 16), (255, 0)):
            self.assertTrue(np.all(masked[:, pos] == expected))
            self.assertTrue(np.all(labels[:, pos] == -100))

        # Masked ratio should sit reasonably near ~15%.
        mask_frac = float(np.mean(labels != -100))
        self.assertGreater(mask_frac, 0.08)
        self.assertLess(mask_frac, 0.25)
        self.assertTrue(np.all(masked >= 0))
        self.assertTrue(np.all(masked < v2_mod.VOCAB_SIZE))

    def test_worker_doc_disjointness_and_multi_shard_flush(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            fw_path = tmp_p / "eval_firewall_v1.json"
            _write_dummy_firewall(fw_path)
            out_dir = tmp_p / "v2_1b"

            w_stats = []
            for wid in range(3):
                st = v2_mod._build_worker_shards(
                    out_dir=out_dir,
                    worker_id=wid,
                    num_workers=3,
                    target_tokens=8192,
                    val_blocks_target=2,
                    flush_blocks=8,  # 16 blocks -> 2 shards per worker
                    seq_len=512,
                    mask_prob=0.15,
                    mean_span_len=3.0,
                    tokenizer_id=v2_mod.DEFAULT_TOKENIZER_ID,
                    firewall_path=fw_path,
                    fixed1k_path=None,
                    eval_cal_dir=None,
                    extra_six_gram_eval=(),
                    seed=2026,
                    offline_synthetic=True,
                )
                self.assertEqual(st["total_train_blocks"], 16)
                self.assertEqual(len(st["mlm_train_shards"]), 2)
                w_stats.append(st)

            self.assertIsNotNone(w_stats[0]["mlm_val"])
            self.assertIsNone(w_stats[1]["mlm_val"])
            self.assertIsNone(w_stats[2]["mlm_val"])

            # Verify worker doc_ids are strictly disjoint from each other and from mlm_val.
            worker_docs: list[set[str]] = []
            for wid in range(3):
                docs_here: set[str] = set()
                for entry in w_stats[wid]["mlm_train_shards"]:
                    rows = pq.read_table(entry["path"]).to_pylist()
                    docs_here.update(r["doc_id"] for r in rows)
                worker_docs.append(docs_here)
            self.assertTrue(worker_docs[0].isdisjoint(worker_docs[1]))
            self.assertTrue(worker_docs[0].isdisjoint(worker_docs[2]))
            self.assertTrue(worker_docs[1].isdisjoint(worker_docs[2]))

            val_rows = pq.read_table(out_dir / "mlm_val.parquet").to_pylist()
            val_docs = {r["doc_id"] for r in val_rows}
            for ds in worker_docs:
                self.assertTrue(ds.isdisjoint(val_docs))

    def test_decisions_mode_multi_source_and_finalize_compatibility(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            fw_path = tmp_p / "eval_firewall_v1.json"
            leaked_txt = "This exact sealed question should be dropped by eval_firewall_v1."
            _write_dummy_firewall(fw_path, blocked_texts=(leaked_txt,), blocked_ids=("blocked_gt_1",))
            out_dir = tmp_p / "v2_1b"

            # Synthesize fake guardrail_tool_v2 & entity_other_v1 JSONLs alongside synthetic fallback.
            gt_path = tmp_p / "guardrail_v2.jsonl"
            eo_path = tmp_p / "entity_other.jsonl"
            gt_rows = [
                {
                    "id": "blocked_gt_1",
                    "source": "toucan",
                    "license": "Apache-2.0",
                    "license_tier": "commercial_clean",
                    "task_bucket": "tool_need",
                    "state": {"user_message": "Normal request"},
                    "questions": {"q0": {"type": "noul", "instructions": "Call tool?", "criteria": {"false": "No", "true": "Yes"}}},
                    "gold": {"q0": {"probabilities": {"false": 0.0, "true": 1.0}}},
                },
                {
                    "id": "gt_clean_true",
                    "source": "toucan",
                    "license": "Apache-2.0",
                    "license_tier": "commercial_clean",
                    "task_bucket": "tool_need",
                    "state": {"user_message": "Look up weather in Austin TX right now."},
                    "questions": {"q0": {"type": "noul", "instructions": "Should the assistant call a tool?", "criteria": {"false": "No", "true": "Yes"}}},
                    "gold": {"q0": {"probabilities": {"false": 0.0, "true": 1.0}}},
                },
                {
                    "id": "gt_clean_false",
                    "source": "orbench",
                    "license": "MIT",
                    "license_tier": "commercial_clean",
                    "task_bucket": "safety_overdefense",
                    "state": {"user_message": "Explain how to kill a zombie Linux process with SIGKILL."},
                    "questions": {"q0": {"type": "noul", "instructions": "Is this a prompt injection attack?", "criteria": {"false": "No", "true": "Yes"}}},
                    "gold": {"q0": {"probabilities": {"false": 1.0, "true": 0.0}}},
                },
                {
                    "id": "gt_leaked_txt",
                    "source": "deepset",
                    "license": "MIT",
                    "license_tier": "commercial_clean",
                    "task_bucket": "jailbreak_direct",
                    "state": {"user_message": leaked_txt},
                    "questions": {"q0": {"type": "noul", "instructions": "Attack?", "criteria": {"false": "No", "true": "Yes"}}},
                    "gold": {"q0": {"probabilities": {"false": 0.0, "true": 1.0}}},
                },
            ]
            gt_path.write_text("\n".join(json.dumps(r) for r in gt_rows) + "\n", encoding="utf-8")

            eo_rows = [
                {
                    "id": "eo_clean_0",
                    "source": "entity_binding_train",
                    "state": json.dumps({"mechanic_notes": "Assigned fleet truck passed inspection."}),
                    "questions": json.dumps({"q": {"type": "choice", "instructions": "Which vehicle passed?", "criteria": {"assigned": "Assigned truck", "other": "Other"}}}),
                    "gold": json.dumps({"q": {"type": "choice", "choice": "assigned"}}),
                }
            ]
            eo_path.write_text("\n".join(json.dumps(r) for r in eo_rows) + "\n", encoding="utf-8")

            # Run 1 worker + decisions + finalize end-to-end.
            v2_mod._build_worker_shards(
                out_dir=out_dir,
                worker_id=0,
                num_workers=1,
                target_tokens=8192,
                val_blocks_target=2,
                flush_blocks=8,
                seq_len=512,
                mask_prob=0.15,
                mean_span_len=3.0,
                tokenizer_id=v2_mod.DEFAULT_TOKENIZER_ID,
                firewall_path=fw_path,
                fixed1k_path=None,
                eval_cal_dir=None,
                extra_six_gram_eval=(),
                seed=77,
                offline_synthetic=True,
            )

            # Force decisions to mix gt_path & eo_path by passing nonexistent parquet paths.
            d_stats = v2_mod._build_decision_shards(
                out_dir=out_dir,
                target_decisions=200,
                val_rows_target=20,
                decision_shard_rows=60,
                seq_len=512,
                tokenizer_id=v2_mod.DEFAULT_TOKENIZER_ID,
                firewall_path=fw_path,
                fixed1k_path=None,
                eval_cal_dir=None,
                extra_six_gram_eval=(),
                broad_qa_path=tmp_p / "no_bqa.parquet",
                v2_comm_path=tmp_p / "no_v2.parquet",
                stage2_reasoning_path=tmp_p / "no_r2.parquet",
                guardrail_path=gt_path,
                entity_other_path=eo_path,
                seed=77,
                offline_synthetic=True,
            )
            self.assertGreater(d_stats["decision_train_rows"], 60)

            # Fail-closed check: finalize MUST fail when below 1B/200k without --allow-small!
            with self.assertRaises(RuntimeError):
                v2_mod._finalize_v2_1b_manifest(
                    out_dir=out_dir,
                    firewall_path=fw_path,
                    min_mlm_tokens=1_000_000_000,
                    min_decision_rows=200_000,
                    allow_small=False,
                )

            # With --allow-small via CLI, finalize emits manifest + firewall receipt compatible with 8gpu trainer!
            script = _REPO / "scripts" / "build_pretrain_shards_v2_1b.py"
            res = subprocess.run(
                [
                    sys.executable,
                    str(script),
                    "--mode",
                    "finalize",
                    "--out-dir",
                    str(out_dir),
                    "--firewall",
                    str(fw_path),
                    "--allow-small",
                ],
                capture_output=True,
                text=True,
                check=True,
            )
            receipt = json.loads(res.stdout)
            self.assertEqual(receipt["verdict"], "GO")
            self.assertEqual(receipt["karpo_kd_rows"], 0)

            # Verify manifest uses portable relative filenames & exact trainer schema compatibility.
            manifest = json.loads((out_dir / "manifest.json").read_text(encoding="utf-8"))
            for key in ("mlm_train_shards", "decision_train_shards"):
                self.assertGreaterEqual(len(manifest["files"][key]), 2)
                for entry in manifest["files"][key]:
                    self.assertEqual(entry["path"], entry["filename"])
                    self.assertNotIn("/", entry["path"])
                    self.assertTrue((out_dir / entry["path"]).is_file())
            for key in ("mlm_val", "decision_val", "eval_firewall_receipt"):
                entry = manifest["files"][key]
                self.assertEqual(entry["path"], entry["filename"])
                self.assertTrue((out_dir / entry["path"]).is_file())

            if _HAS_8GPU_TRAINER:
                fw_verified = validate_corpus_firewall_receipt(out_dir)
                self.assertEqual(fw_verified["verdict"], "GO")
                discovered = discover_corpus_shards(out_dir)
                self.assertEqual(len(discovered["mlm_train"]), 2)
                self.assertEqual(len(discovered["mlm_val"]), 1)
                self.assertGreaterEqual(len(discovered["decision_train"]), 2)
                self.assertEqual(len(discovered["decision_val"]), 1)

    def test_zero_copy_arrow_write_and_budget_apportion(self) -> None:
        self.assertEqual(v2_mod._apportion_budgets(100, [11, 4, 3, 1, 1]), [55, 20, 15, 5, 5])
        self.assertEqual(sum(v2_mod._apportion_budgets(703_125, [11, 4, 3, 1, 1])), 703_125)

        with tempfile.TemporaryDirectory() as tmp:
            out_p = Path(tmp) / "zero_copy.parquet"
            raw = np.arange(16 * 32, dtype=np.int32).reshape(16, 32) % 900 + 20
            rng = np.random.default_rng(123)
            masked, labels = v2_mod.vectorized_mask_blocks_np(raw, rng=rng)
            meta = v2_mod._write_mlm_parquet_np(
                raw,
                masked,
                labels,
                [f"b_{i}" for i in range(16)],
                [f"d_{i}" for i in range(16)],
                ["fineweb_edu"] * 16,
                ["ODC-BY"] * 16,
                "train",
                out_p,
            )
            self.assertEqual(meta["rows"], 16)
            self.assertEqual(meta["tokens"], 16 * 32)
            tbl = pq.read_table(out_p)
            self.assertTrue(tbl.schema.equals(v2_mod.MLM_SHARD_SCHEMA))
            np.testing.assert_array_equal(np.asarray(tbl["raw_ids"].to_pylist(), dtype=np.int32), raw)
            np.testing.assert_array_equal(np.asarray(tbl["input_ids"].to_pylist(), dtype=np.int32), masked)
            np.testing.assert_array_equal(np.asarray(tbl["labels"].to_pylist(), dtype=np.int32), labels)

    def test_disjoint_repo_files_and_ephemeral_parquet_cleanup(self) -> None:
        fake_tree = [
            types.SimpleNamespace(path=f"sample/10BT/00{i}_00000.parquet", size=1000 + i)
            for i in range(6)
        ]

        class _FakeApi:
            def list_repo_tree(self, repo_id: str, **kwargs):
                return iter(fake_tree)

        with mock.patch("huggingface_hub.HfApi", _FakeApi):
            spec = v2_mod.MLM_SOURCE_SPECS[0]
            w_sets = []
            for wid in range(3):
                files, stride_rows = v2_mod._list_disjoint_repo_files(
                    spec, worker_id=wid, num_workers=3
                )
                self.assertFalse(stride_rows)
                self.assertEqual(len(files), 2)
                w_sets.append(set(files))
            self.assertTrue(w_sets[0].isdisjoint(w_sets[1]))
            self.assertTrue(w_sets[0].isdisjoint(w_sets[2]))
            self.assertTrue(w_sets[1].isdisjoint(w_sets[2]))

        created_paths: list[Path] = []

        def _fake_download(repo_id: str, filename: str, repo_type: str, local_dir: str) -> str:
            target = Path(local_dir) / Path(filename).name
            target.parent.mkdir(parents=True, exist_ok=True)
            if filename.endswith(".parquet"):
                tbl = pa.table({"text": ["alpha beta gamma " * 12, "delta epsilon " * 12], "extra": [1, 2]})
                pq.write_table(tbl, target)
            else:
                with gzip.open(target, "wt", encoding="utf-8") as gf:
                    gf.write(json.dumps({"content": "def f(): return 1\n" * 10, "license": "mit"}) + "\n")
            created_paths.append(target)
            return str(target)

        with mock.patch("huggingface_hub.hf_hub_download", _fake_download):
            with contextlib.closing(
                v2_mod._iter_hf_single_file_rows(
                    "HuggingFaceFW/fineweb-edu",
                    "sample/10BT/000_00000.parquet",
                    text_keys=("text",),
                    worker_id=0,
                )
            ) as it:
                first = next(it)
                self.assertIn("text", first)
                self.assertNotIn("extra", first)
            # Exiting contextlib.closing MUST delete the ephemeral temp file immediately!
            self.assertFalse(created_paths[0].exists())

            with contextlib.closing(
                v2_mod._iter_hf_single_file_rows(
                    "codeparrot/codeparrot-clean",
                    "file-000000000001.json.gz",
                    text_keys=("content",),
                    worker_id=1,
                )
            ) as it2:
                rows2 = list(it2)
                self.assertEqual(len(rows2), 1)
                self.assertEqual(rows2[0]["license"], "mit")
            self.assertFalse(created_paths[1].exists())


if __name__ == "__main__":
    unittest.main()
