"""Unit tests for Wave 2 Multi-Deficit Super-Pack (`arts`, `grounded_nli`, `language_reasoning`)."""

from __future__ import annotations

import asyncio
import json
import tempfile
import unittest
from pathlib import Path

try:
    import pyarrow as _pa  # noqa: F401

    _HAS_PYARROW = True
except ImportError:
    _HAS_PYARROW = False

from testforge.distill.decision_teachers import OpenAIDecisionsTeacher, TypeSafeJevTeacher
from testforge.flywheel.turn_runner import register_wave2_experiment
from testforge.flywheel.wave2_superpack import (
    TaskFirewall,
    _select_relevant_contract_clauses,
    generate_bpomp_limerick_candidates,
    generate_cfcolor_candidates,
    load_hover_candidates,
    score_wave2_candidates_async,
    write_wave2_parquet_pack,
)
from testforge.training.train_from_scratch import (
    load_tern_parquet_examples,
    parse_tern_parquet_row,
)


def _mock_wave2_post(url, headers, payload, timeout):
    if "decisions" in url:
        answers = []
        for q in payload["questions"]:
            if q["type"] == "choice":
                vals = [c["value"] for c in q["choices"]]
                answers.append(
                    {
                        "type": "choice",
                        "name": q["name"],
                        "probabilities": [
                            {"value": v, "probability": (0.86 if i == 0 else 0.14 / (len(vals) - 1))}
                            for i, v in enumerate(vals)
                        ],
                    }
                )
            else:
                answers.append({"type": "predicate", "name": q["name"], "probability": 0.15})
        return 200, {"model": "gpt-6-luna", "answers": answers, "usage": {"input_tokens": 180}}
    ans = {}
    for qid, q in payload["questions"].items():
        if q["type"] == "choice":
            keys = list(q["criteria"].keys())
            ans[qid] = {
                "type": "choice",
                "probabilities": {k: (0.82 if i == 0 else 0.18 / (len(keys) - 1)) for i, k in enumerate(keys)},
            }
        else:
            ans[qid] = {"type": "noul", "noul": 0.2}
    return 200, {"model": "jev-latest", "answers": ans, "usage": {"input_tokens": 160, "output_tokens": 10}}


class Wave2SuperpackTests(unittest.TestCase):
    def test_cfcolor_and_firewall_and_contract_clause_selector(self) -> None:
        cands, stats = generate_cfcolor_candidates(train_count=12, val_count=4, seed=42)
        self.assertEqual(len(cands), 16)
        train_fams = {c.family_id for c in cands if c.split_role == "train"}
        val_fams = {c.family_id for c in cands if c.split_role == "val"}
        self.assertEqual(len(train_fams & val_fams), 0)

        fw = TaskFirewall(n=6)
        fw.add("The central arbitration clause forbids reverse engineering any software.")
        self.assertTrue(fw.is_blocked("The central arbitration clause forbids reverse engineering software."))
        self.assertFalse(fw.is_blocked("Payment terms are net thirty days after receipt of invoice."))

        long_nda = "PREAMBLE NDA TERMS.\n\n" + "\n\n".join(
            [f"Clause {i}: miscellaneous boilerplate provisions regarding notice periods." for i in range(80)]
        ) + "\n\nClause 99: Receiving Party shall not reverse engineer any prototypes."
        excerpt = _select_relevant_contract_clauses(long_nda, "shall not reverse engineer prototypes", max_chars=900)
        self.assertIn("reverse engineer", excerpt)
        self.assertIn("PREAMBLE", excerpt)

    def test_hover_inverted_label_and_scoring_roundtrip(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tpath = Path(tmp)
            (tpath / "test.jsonl").write_text(
                json.dumps({"id": "t0", "claim": "Protected test claim about the red lighthouse in Maine.", "evidence": "ev", "label": "0"}) + "\n",
                encoding="utf-8",
            )
            train_rows = [
                # Leak -> must be blocked
                {"id": "0", "claim": "'Protected test claim about the red lighthouse in Maine.'", "evidence": "Lighthouse text.", "label": "0"},
                # Clean supported ('0' in Dzeniks/hover)
                {"id": "1", "claim": "'Paris is the capital of France in Europe.'", "evidence": "'Paris serves as the capital city of France.'", "label": "0"},
                # Clean not supported ('1' in Dzeniks/hover)
                {"id": "2", "claim": "'Madrid is the capital of France in Europe.'", "evidence": "'Paris serves as the capital city of France.'", "label": "1"},
                # Clean extra for val/train split
                {"id": "3", "claim": "'Berlin is the capital of Germany in Central Europe.'", "evidence": "'Berlin is Germany capital.'", "label": "0"},
                {"id": "4", "claim": "'Rome is the capital of Germany today.'", "evidence": "'Rome is Italy capital.'", "label": "1"},
            ]
            (tpath / "train.jsonl").write_text(
                "\n".join(json.dumps(r) for r in train_rows) + "\n",
                encoding="utf-8",
            )
            cands, hstats = load_hover_candidates(tpath, train_count=4, val_count=1, seed=9)
            self.assertEqual(hstats["blocked"], 1)
            by_id = {c.row_id: c for c in cands}
            self.assertEqual(by_id["hover:1"].gold_idx, 0)  # SUPPORTED
            self.assertEqual(by_id["hover:2"].gold_idx, 1)  # NOT_SUPPORTED

            oa = OpenAIDecisionsTeacher(api_key="test", http_post_fn=_mock_wave2_post)
            ts = TypeSafeJevTeacher(api_key="test", http_post_fn=_mock_wave2_post)
            rows, sum_stats = asyncio.run(
                score_wave2_candidates_async(
                    cands,
                    primary=oa,
                    secondary=ts,
                    secondary_fraction=1.0,
                )
            )
            self.assertEqual(sum_stats["quarantined_or_error_items"], 0)
            admitted, q_cnt = parse_tern_parquet_row(rows[0], render_format="lean_start")
            self.assertEqual(q_cnt, 0)
            self.assertTrue(admitted[0]["question"].eligible_soft_target)

            if _HAS_PYARROW:
                out_dir = tpath / "pack"
                manifest = write_wave2_parquet_pack(
                    rows,
                    track="grounded_nli",
                    out_dir=out_dir,
                    task_stats={"hover": hstats},
                    teacher_stats=sum_stats,
                    teacher_mode="both",
                )
                reg = register_wave2_experiment(
                    track_manifests={"grounded_nli": manifest},
                    box_data_dir=tpath / "box_data",
                    ledger_path=tpath / "box_data/flywheel_ledger.jsonl",
                )
                self.assertEqual(reg["experiment_id"], "EXP-flywheel-002")
                exs, load_st = load_tern_parquet_examples(
                    [out_dir / "grounded_nli_train.parquet"],
                    render_format="lean_start",
                )
                self.assertEqual(load_st["quarantined_questions"], 0)
                self.assertGreater(len(exs), 0)

    @unittest.skipUnless(_HAS_PYARROW, "pyarrow not installed in local environment")
    def test_bpomp_limerick_generator_parquet(self) -> None:
        import pyarrow as pa
        import pyarrow.parquet as pq

        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "limericks.parquet"
            sample_lim = (
                "Compose a limerick.\n<LIMERICK_START> A clever young coder named Ray\n"
                "Wrote parsers in Python all day\n"
                "When tests turned out green\n"
                "The pipeline ran clean\n"
                "And shipped before fading away. <LIMERICK_END>"
            )
            pq.write_table(pa.table({"combined": [sample_lim]}), str(p))
            cands, stats = generate_bpomp_limerick_candidates(p, train_count=1, val_count=0, seed=5)
            self.assertEqual(len(cands), 1)
            self.assertEqual(stats["admitted"], 1)
            opts = cands[0].question.options
            self.assertNotEqual(opts[0].description, opts[1].description)


if __name__ == "__main__":
    unittest.main()
