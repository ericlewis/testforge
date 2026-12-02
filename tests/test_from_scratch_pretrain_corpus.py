"""Unit tests for `scripts/build_from_scratch_pretrain_corpus.py` (Pod 3)."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import pyarrow.parquet as pq

_REPO = Path(__file__).resolve().parent.parent
for _p in (str(_REPO / "src"), str(_REPO / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import build_from_scratch_pretrain_corpus as corpus_mod  # noqa: E402
from testforge.eval.eval_firewall import EvalFirewallIndex, text_fingerprint  # noqa: E402


def _write_dummy_firewall(
    path: Path,
    *,
    blocked_texts: tuple[str, ...] = ("sealed benchmark prompt sentence alpha beta gamma",),
    blocked_ids: tuple[str, ...] = ("sealed_case_001",),
) -> None:
    payload = {
        "schema_version": "eval_firewall_v1",
        "text_hashes": [text_fingerprint(t) for t in blocked_texts],
        "case_ids": list(blocked_ids),
        "image_hashes": [],
    }
    path.write_text(json.dumps(payload), encoding="utf-8")


class TestBuildFromScratchPretrainCorpus(unittest.TestCase):
    def test_fail_closed_missing_or_empty_firewall(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            with self.assertRaises(FileNotFoundError):
                corpus_mod.build_from_scratch_pretrain_corpus(
                    out_dir=tmp_p / "out1",
                    firewall_path=tmp_p / "does_not_exist.json",
                    fixed1k_path=None,
                    eval_cal_dir=None,
                    offline_synthetic=True,
                    plan_only=True,
                )
            empty_fw = tmp_p / "empty_fw.json"
            empty_fw.write_text(json.dumps({"text_hashes": [], "case_ids": []}), encoding="utf-8")
            with self.assertRaises(ValueError):
                corpus_mod.build_from_scratch_pretrain_corpus(
                    out_dir=tmp_p / "out2",
                    firewall_path=empty_fw,
                    fixed1k_path=None,
                    eval_cal_dir=None,
                    offline_synthetic=True,
                    plan_only=True,
                )

    def test_noul_canonical_true0_false1_regardless_of_dict_order(self) -> None:
        # Criteria places "false" first (as in GSM8K parquet), gold gives noul=1.0 -> gold_index MUST be 0 (true).
        row_true = {
            "id": "gsm_noul_true",
            "source_family": "openai_gsm8k",
            "source": "openai/gsm8k",
            "state": {"question": "What is 2 + 2?", "proposed": "4"},
            "questions": json.dumps(
                {
                    "q0": {
                        "type": "noul",
                        "instructions": "Is the proposed answer correct?",
                        "criteria": {"false": "Incorrect", "true": "Correct"},
                    }
                }
            ),
            "gold": json.dumps({"q0": {"type": "noul", "noul": 1.0, "probabilities": {"false": 0.0, "true": 1.0}}}),
            "license": "MIT",
            "license_tier": "commercial_clean",
            "split": "train",
        }
        cand_t = corpus_mod._extract_decision_candidate(row_true)
        self.assertIsNotNone(cand_t)
        assert cand_t is not None
        self.assertEqual([o.id for o in cand_t.options], ["true", "false"])
        self.assertEqual(cand_t.gold_index, 0)

        row_false = {
            **row_true,
            "id": "gsm_noul_false",
            "gold": json.dumps({"q0": {"type": "noul", "noul": 0.0, "probabilities": {"false": 1.0, "true": 0.0}}}),
        }
        cand_f = corpus_mod._extract_decision_candidate(row_false)
        self.assertIsNotNone(cand_f)
        assert cand_f is not None
        self.assertEqual([o.id for o in cand_f.options], ["true", "false"])
        self.assertEqual(cand_f.gold_index, 1)

        # Karpo / research_kd must be strictly rejected.
        karpo_row = {**row_true, "id": "karpo_bad", "license": "Karpo-31B-KD", "license_tier": "research_kd"}
        self.assertIsNone(corpus_mod._extract_decision_candidate(karpo_row))

    def test_firewall_and_six_gram_collision_dropping(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            fw_path = tmp_p / "fw.json"
            leaked_sentence = "Exact sealed benchmark item should never enter training shards."
            _write_dummy_firewall(fw_path, blocked_texts=(leaked_sentence,), blocked_ids=("sealed_id_9",))
            fw_idx = EvalFirewallIndex.load(fw_path)

            six_eval = tmp_p / "extra_eval.jsonl"
            six_eval.write_text(
                json.dumps({"state": "alpha beta gamma delta epsilon zeta eta theta", "questions": "q?"}) + "\n",
                encoding="utf-8",
            )
            six_fw, _ = corpus_mod.build_eval_six_gram_firewall(
                fixed1k_path=None, eval_cal_dir=None, extra_eval_paths=(six_eval,)
            )

            docs = [
                corpus_mod.ProseDocument("clean_1", "Clean Apache prose document about bidirectional encoders.", "s", "r", "Apache-2.0"),
                corpus_mod.ProseDocument("bad_hash", leaked_sentence, "s", "r", "MIT"),
                corpus_mod.ProseDocument("bad_6g", "Prefix words alpha beta gamma delta epsilon zeta eta theta suffix.", "s", "r", "MIT"),
                corpus_mod.ProseDocument("bad_karpo", "Some karpo distilled text.", "s", "r", "Karpo-31B-KD"),
            ]
            kept_docs, p_stats = corpus_mod._filter_prose_docs(
                docs, fw_idx=fw_idx, six_fw=six_fw, strict_osi_only=True
            )
            self.assertEqual([d.doc_id for d in kept_docs], ["clean_1"])
            self.assertEqual(p_stats["eval_hash_dropped"], 1)
            self.assertEqual(p_stats["six_gram_dropped"], 1)
            self.assertEqual(p_stats["blocked_license_dropped"], 1)

    def test_offline_synthetic_end_to_end_and_cli_plan(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            fw_path = tmp_p / "eval_firewall_v1.json"
            _write_dummy_firewall(fw_path)
            out_dir = tmp_p / "pod3_corpus"

            # 1. CLI --plan-only check
            script = _REPO / "scripts" / "build_from_scratch_pretrain_corpus.py"
            res = subprocess.run(
                [
                    sys.executable,
                    str(script),
                    "--plan-only",
                    "--offline-synthetic",
                    "--firewall",
                    str(fw_path),
                    "--fixed1k-path",
                    str(tmp_p / "no_fx.jsonl.gz"),
                    "--eval-cal-dir",
                    str(tmp_p / "no_cal"),
                ],
                capture_output=True,
                text=True,
                check=True,
            )
            plan = json.loads(res.stdout)
            self.assertEqual(plan["mode"], "plan_only")
            self.assertEqual(plan["firewall_text_hash_count"], 1)

            # 2. Full offline synthetic build (multi-shard via shard_rows=8)
            receipt = corpus_mod.build_from_scratch_pretrain_corpus(
                out_dir=out_dir,
                firewall_path=fw_path,
                fixed1k_path=None,
                eval_cal_dir=None,
                seq_len=512,
                mlm_train_tokens=8192,
                mlm_val_tokens=1024,
                decision_train_rows=40,
                decision_val_rows=10,
                shard_rows=8,
                seed=7,
                offline_synthetic=True,
            )
            self.assertEqual(receipt["verdict"], "GO")
            self.assertEqual(receipt["total_violations"], 0)
            self.assertEqual(receipt["karpo_kd_rows"], 0)
            self.assertTrue(receipt["doc_disjoint"])

            manifest = json.loads((out_dir / "manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(manifest["vocab_size"], 49152)
            self.assertEqual(manifest["special_tokens"]["sep_token_id"], 15)
            self.assertEqual(manifest["special_tokens"]["mask_token_id"], 16)
            mlm_shards = manifest["files"]["mlm_train_shards"]
            dec_shards = manifest["files"]["decision_train_shards"]
            self.assertEqual(len(mlm_shards), 2)  # 16 blocks / shard_rows=8
            self.assertGreaterEqual(len(dec_shards), 2)
            self.assertEqual(manifest["files"]["mlm_train"]["filename"], "mlm_train_000.parquet")
            self.assertEqual(manifest["files"]["decision_train"]["filename"], "decision_train_000.parquet")

            mlm_train = [r for s in mlm_shards for r in pq.read_table(s["path"]).to_pylist()]
            mlm_val = pq.read_table(manifest["files"]["mlm_val"]["path"]).to_pylist()
            self.assertTrue(mlm_train and mlm_val)
            self.assertTrue({r["doc_id"] for r in mlm_train}.isdisjoint({r["doc_id"] for r in mlm_val}))
            for blk in mlm_train + mlm_val:
                self.assertEqual(len(blk["input_ids"]), 512)
                self.assertEqual(len(blk["labels"]), 512)
                self.assertTrue(any(lbl != -100 for lbl in blk["labels"]))

            dec_train = [r for s in dec_shards for r in pq.read_table(s["path"]).to_pylist()]
            dec_val = pq.read_table(manifest["files"]["decision_val"]["path"]).to_pylist()
            self.assertTrue(dec_train and dec_val)
            self.assertTrue({r["doc_id"] for r in dec_train}.isdisjoint({r["doc_id"] for r in dec_val}))
            task_types = {r["task_type"] for r in dec_train + dec_val}
            self.assertEqual(task_types, {"choice", "noul", "score"})
            slice_tags = {r["slice_tag"] for r in dec_train + dec_val}
            self.assertTrue({"arc_c", "entity_other", "negation", "score_ordinal"}.issubset(slice_tags))
            for r in dec_train + dec_val:
                ids = r["input_ids"]
                self.assertLessEqual(len(ids), 512)
                self.assertEqual(ids[0], 0)
                qs, qe = r["q_span"]
                self.assertEqual(ids[qs - 1], 15)
                self.assertLess(qs, qe)
                for os_, oe in r["o_spans"]:
                    self.assertEqual(ids[os_ - 1], 15)
                    self.assertLess(os_, oe)
                if r["task_type"] == "noul":
                    self.assertEqual(r["option_keys"], ["true", "false"])
                    self.assertIn(r["gold_index"], (0, 1))

    def test_stage2_reasoning_v2_domain_buckets_and_python_code_fallback(self) -> None:
        import pyarrow as pa

        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            r2_path = tmp_p / "commercial_clean_reasoning_v2.parquet"
            buckets = (
                "causal_dag",
                "python_exec_trace",
                "sci_clinical_nli",
                "irony_sarcasm",
                "ragtruth_long_ctx_noul",
            )
            rows = []
            for i in range(40):
                b = buckets[i % len(buckets)]
                is_noul = b == "ragtruth_long_ctx_noul" or (i % 3 == 0)
                if is_noul:
                    is_t = (i % 2) == 0
                    q_obj = {
                        "q0": {
                            "type": "noul",
                            "instructions": f"Verify reasoning claim #{i} under {b}.",
                            "criteria": {"false": "No", "true": "Yes"},
                        }
                    }
                    g_obj = {"q0": {"type": "noul", "noul": 1.0 if is_t else 0.0}}
                else:
                    q_obj = {
                        "q0": {
                            "type": "choice",
                            "instructions": f"Pick trace outcome #{i}.",
                            "criteria": {"opt_0": "Result A", "opt_1": "Result B"},
                        }
                    }
                    g_obj = {"q0": {"type": "choice", "choice": "opt_0"}}
                state_txt = (
                    f"def trace_fn_{i}(x):\n    acc = x + {i}\n    return acc * 2\n# call trace_fn_{i}(3)\n"
                    + " " * 30
                    if b == "python_exec_trace"
                    else f"Structured {b} scenario #{i} verifying commercial-clean reasoning consistency."
                )
                rows.append(
                    {
                        "id": f"r2_test_{i:03d}",
                        "source_family": f"reasoning_v2_{b}",
                        "source": f"synthetic-internal/{b}",
                        "domain_bucket": b,
                        "state": json.dumps({"context": state_txt}),
                        "questions": json.dumps(q_obj),
                        "gold": json.dumps(g_obj),
                        "license": "synthetic-internal",
                        "license_tier": "commercial_clean",
                        "split": "train",
                    }
                )
            pq.write_table(pa.Table.from_pylist(rows), r2_path)

            cands = corpus_mod.load_decision_candidates(
                target_rows=40,
                seed=11,
                offline_synthetic=False,
                broad_qa_path=tmp_p / "none_broad.parquet",
                v2_comm_path=tmp_p / "none_v2.parquet",
                stage2_reasoning_path=r2_path,
            )
            self.assertEqual(set(c.slice_tag for c in cands), set(buckets))
            code_docs = corpus_mod._load_code_prose_docs(
                max_chars=2000,
                seed=11,
                allow_stream=False,
                strict_osi_only=False,
                stage2_reasoning_path=r2_path,
            )
            self.assertTrue(any(d.source == "reasoning_v2_code" for d in code_docs))

    def test_seq_len_4096_concatenation_and_longctx_decisions(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            fw_path = tmp_p / "eval_firewall_v1.json"
            _write_dummy_firewall(fw_path)
            out_dir = tmp_p / "stage2_4k"

            receipt = corpus_mod.build_from_scratch_pretrain_corpus(
                out_dir=out_dir,
                firewall_path=fw_path,
                fixed1k_path=None,
                eval_cal_dir=None,
                seq_len=4096,
                decision_max_seq_len=8192,
                mlm_train_tokens=16384,
                mlm_val_tokens=4096,
                decision_train_rows=32,
                decision_val_rows=8,
                shard_rows=2,
                seed=19,
                offline_synthetic=True,
            )
            self.assertEqual(receipt["verdict"], "GO")
            self.assertEqual(receipt["total_violations"], 0)
            manifest = json.loads((out_dir / "manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(manifest["seq_len"], 4096)
            self.assertEqual(manifest["decision_max_seq_len"], 8192)
            self.assertTrue(manifest["include_longctx_decisions"])

            mlm_shards = manifest["files"]["mlm_train_shards"]
            self.assertEqual(len(mlm_shards), 2)  # 4 blocks / shard_rows=2
            mlm_train = [r for s in mlm_shards for r in pq.read_table(s["path"]).to_pylist()]
            mlm_val = pq.read_table(manifest["files"]["mlm_val"]["path"]).to_pylist()
            self.assertEqual(len(mlm_train), 4)
            self.assertEqual(len(mlm_val), 1)
            for blk in mlm_train + mlm_val:
                self.assertEqual(len(blk["input_ids"]), 4096)
                self.assertEqual(len(blk["raw_ids"]), 4096)
                self.assertEqual(len(blk["labels"]), 4096)
                # Shorter docs must concatenate across <|endoftext|>=0 boundaries cleanly.
                self.assertGreaterEqual(blk["raw_ids"].count(0), 20)
                # Special tokens (<|endoftext|>=0, <|sep|>=15, <|mask|>=16) must stay unmasked in labels.
                for tok_id, lbl in zip(blk["raw_ids"], blk["labels"]):
                    if tok_id in (0, 15, 16):
                        self.assertEqual(lbl, -100)


if __name__ == "__main__":
    unittest.main()
