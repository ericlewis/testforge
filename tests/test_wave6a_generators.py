"""Unit tests for Wave 6A real-data + synthetic generators."""
from __future__ import annotations

import json
import unittest
from collections import Counter

from testforge.flywheel.wave6a_generators import (
    generate_balanced_noul_groundedness,
    generate_counterfactual_reply_routing,
    generate_empty_state_stance_and_reformat,
    generate_length_balanced_rhyme_pairs,
    generate_longctx_tool_catalog_selection,
    generate_sparse_multiquestion_flat,
)
from testforge.training.train_from_scratch import parse_tern_parquet_row


class TestWave6AGenerators(unittest.TestCase):
    def _assert_all_clean(self, rows: list[dict[str, str]], tag: str) -> None:
        self.assertGreater(len(rows), 0, tag)
        for r in rows:
            admitted, q_cnt = parse_tern_parquet_row(r, render_format="lean_start")
            self.assertEqual(q_cnt, 0, f"{tag} quarantined row: {r['id']}")
            self.assertEqual(len(admitted), 1, f"{tag} bad admitted len: {r['id']}")

    def test_counterfactual_reply_routing_balance_and_cleanliness(self) -> None:
        rows = generate_counterfactual_reply_routing(n_triplets=120, n_direct=60, seed=42)
        self._assert_all_clean(rows, "reply_routing")

        noul_pos = noul_neg = 0
        choice_winners: Counter[str] = Counter()
        for r in rows:
            txt = r["questions"] + r["gold"]
            self.assertNotIn("<placeholder>", txt)
            self.assertNotIn("query_service", txt)
            gd = json.loads(r["gold"])
            if "response_choice" in gd:
                choice_winners[gd["response_choice"]["choice"]] += 1
            for qv in gd.values():
                if qv.get("type") == "noul":
                    if float(qv["noul"]) > 0.5:
                        noul_pos += 1
                    else:
                        noul_neg += 1
        self.assertEqual(noul_pos, noul_neg)
        self.assertGreater(noul_pos, 0)
        self.assertEqual(set(choice_winners.keys()), {"A", "B", "C", "D"})

    def test_sparse_multiquestion_flat_grouping_and_sparsity(self) -> None:
        rows = generate_sparse_multiquestion_flat(n_states=30, min_q=24, max_q=64, seed=7)
        self._assert_all_clean(rows, "sparse_mq")
        by_state: Counter[str] = Counter()
        yes_cnt = no_cnt = 0
        for r in rows:
            by_state[r["state"]] += 1
            gd = json.loads(r["gold"])
            val = next(iter(gd.values()))["choice"]
            if val == "yes":
                yes_cnt += 1
            else:
                no_cnt += 1
        self.assertEqual(len(by_state), 30)
        for st_cnt in by_state.values():
            self.assertGreaterEqual(st_cnt, 24)
            self.assertLessEqual(st_cnt, 64)
        pos_frac = yes_cnt / max(1, yes_cnt + no_cnt)
        self.assertLess(pos_frac, 0.20)
        self.assertGreater(pos_frac, 0.01)

    def test_length_balanced_rhyme_pairs_no_length_shortcut(self) -> None:
        mock_bpomp = [
            {
                "questions": json.dumps(
                    {
                        "q": {
                            "type": "choice",
                            "criteria": {
                                "option_0": "A baker down by the canal\nWalked home with a cheerful old pal.\nWhen thunder rolled near\nThey popped ginger beer\nAnd toasted their wooden corral.",
                                "option_1": "bad",
                            },
                        }
                    }
                ),
                "gold": json.dumps({"q": {"probabilities": {"option_0": 1.0, "option_1": 0.0}}}),
            },
            {
                "questions": json.dumps(
                    {
                        "q": {
                            "type": "choice",
                            "criteria": {
                                "option_0": "bad",
                                "option_1": "A tinker who docked in the evening\nKept clocks neatly ticking till freezing.\nThrough storms on the pier\nWith lanterns hung clear\nHis bells stayed remarkably pleasing.",
                            },
                        }
                    }
                ),
                "gold": json.dumps({"q": {"probabilities": {"option_0": 0.0, "option_1": 1.0}}}),
            },
        ]
        for tag, seed_rows in [("with_real", mock_bpomp), ("fallback", [])]:
            rows = generate_length_balanced_rhyme_pairs(seed_rows, n_target=200, seed=17)
            self._assert_all_clean(rows, f"rhyme_{tag}")
            opt_cnts: Counter[str] = Counter()
            shorter_gold = 0
            for r in rows:
                crit = json.loads(r["questions"])["answer"]["criteria"]
                win = json.loads(r["gold"])["answer"]["choice"]
                lose = "option_1" if win == "option_0" else "option_0"
                opt_cnts[win] += 1
                if len(crit[win]) < len(crit[lose]):
                    shorter_gold += 1
            self.assertEqual(opt_cnts["option_0"], opt_cnts["option_1"])
            shorter_frac = shorter_gold / len(rows)
            self.assertGreaterEqual(shorter_frac, 0.35, f"{tag} shorter_frac={shorter_frac}")
            self.assertLessEqual(shorter_frac, 0.65, f"{tag} shorter_frac={shorter_frac}")

    def test_balanced_noul_real_pools_stance_and_longctx(self) -> None:
        # 1. Real pools (grounded_nli + nli_6912 + amber NLI) + exact 50/50 noul balance
        gnli_mock = [
            {
                "state": f"Contract text #{i}: Vendor ships within {i + 5} days.",
                "questions": json.dumps({"q": {"type": "choice", "instructions": f"Clause\nVendor ships within {i + 5} days.", "criteria": {"Entailment": "E", "Contradiction": "C", "NotMentioned": "N"}}}),
                "gold": json.dumps({"q": {"probabilities": {"Entailment": 0.95, "Contradiction": 0.03, "NotMentioned": 0.02}}}),
            }
            for i in range(6)
        ] + [
            {
                "state": f"Contract text #{i}: Vendor ships within {i + 5} days.",
                "questions": json.dumps({"q": {"type": "choice", "instructions": "Clause\nVendor pays zero fee.", "criteria": {"Entailment": "E", "Contradiction": "C", "NotMentioned": "N"}}}),
                "gold": json.dumps({"q": {"probabilities": {"Entailment": 0.02, "Contradiction": 0.95, "NotMentioned": 0.03}}}),
            }
            for i in range(6)
        ]
        nli6_mock = [
            {
                "state": json.dumps({"document": f"Doc {i}: Facility operates Monday-Friday.", "claim": "Facility opens weekends."}),
                "questions": json.dumps({"relationship": {"type": "choice", "criteria": {"entailed": "e", "contradicted": "c", "not_mentioned": "n"}}}),
                "gold": json.dumps({"relationship": {"probabilities": {"entailed": 0.0, "contradicted": 1.0, "not_mentioned": 0.0}}}),
            }
            for i in range(6)
        ]
        amber_mock = [
            {
                "workflow": "ConTRoL-nli",
                "state": json.dumps({"text_A": f"Passage {i}: Water boils at 100 C.", "text_B": "Boiling occurs at 100 C."}),
                "questions": json.dumps({"entailment": {"type": "choice", "instructions": "NLI", "criteria": {"0": "entailment", "1": "neutral", "2": "contradiction"}}}),
                "gold": json.dumps({"entailment": {"probabilities": {"0": 1.0, "1": 0.0, "2": 0.0}}}),
            }
            for i in range(6)
        ] + [
            {
                "workflow": "doc-nli",
                "state": json.dumps({"items": {"A": {"inference_problem": f"text_A: Flight {i} departed Paris. text_B: It landed in Rome."}}}),
                "questions": json.dumps({"entailment": {"type": "noul", "instructions": 'Is the label of Item A "not_entailment"?', "criteria": {"false": "no", "true": "yes"}}}),
                "gold": json.dumps({"entailment": {"probabilities": {"false": 0.0, "true": 1.0}, "noul": 1.0}}),
            }
            for i in range(4)
        ]
        noul_rows = generate_balanced_noul_groundedness(
            gnli_mock, nli_6912_rows=nli6_mock, amber_nli_rows=amber_mock, n_synth=20, seed=11, target_total=40
        )
        self._assert_all_clean(noul_rows, "balanced_noul")
        self.assertEqual(len(noul_rows), 40)
        noul_pos = sum(1 for r in noul_rows if float(json.loads(r["gold"])["q"]["noul"]) > 0.5)
        self.assertEqual(noul_pos, 20)
        srcs = {r["source"] for r in noul_rows}
        self.assertIn("wave6a_amber_noul", srcs)

        # 2. Empty-state balanced stance + real task209 rebalance + v2 reformat
        v2_mock = [
            {
                "workflow": "hellaswag",
                "state": json.dumps({"context": f"Story {i} in the kitchen."}),
                "questions": json.dumps({"q1": {"type": "choice", "instructions": "Pick ending", "criteria": {"A": "cook", "B": "sleep"}}}),
                "gold": json.dumps({"q1": {"choice": "A", "probabilities": {"A": 1.0, "B": 0.0}}}),
            }
            for i in range(20)
        ]
        task209_mock = [
            {
                "source": "Lots-of-LoRAs/task209_stance",
                "state": "{}",
                "questions": json.dumps({"q": {"type": "choice", "instructions": f"Post {i}", "criteria": {"A": "Pro / In favor", "B": "Con / Against", "C": "Neutral / Neither"}}}),
                "gold": json.dumps({"q": {"probabilities": {"A": 1.0 if lbl == "A" else 0.0, "B": 1.0 if lbl == "B" else 0.0, "C": 1.0 if lbl == "C" else 0.0}}}),
            }
            for i, lbl in enumerate(["A"] * 10 + ["B"] * 10 + ["C"] * 2)
        ]
        es_rows = generate_empty_state_stance_and_reformat(v2_mock, lang_reason_rows=task209_mock, n_stance_synth=90, n_reformat=15, seed=13)
        self._assert_all_clean(es_rows, "empty_state")
        stance_cnts: Counter[str] = Counter()
        for r in es_rows:
            self.assertEqual(r["state"], "{}")
            if r["source"] == "wave6a_stance_3way_balanced":
                qd = json.loads(r["questions"])["q1"]
                gd = json.loads(r["gold"])["q1"]["choice"]
                stance_cnts[qd["criteria"][gd]] += 1
        self.assertEqual(dict(stance_cnts), {"against": 30, "favor": 30, "neutral": 30})
        t209_cnts = Counter(
            json.loads(r["questions"])["q"]["criteria"][json.loads(r["gold"])["q"]["choice"]]
            for r in es_rows if r["source"] == "wave6a_task209_stance_balanced"
        )
        self.assertEqual(t209_cnts["Pro / In favor"], t209_cnts["Con / Against"])
        self.assertEqual(t209_cnts["Pro / In favor"], t209_cnts["Neutral / Neither"])

        # 3. Long-context API catalog selection
        lc_rows = generate_longctx_tool_catalog_selection(n_examples=24, seed=19)
        self._assert_all_clean(lc_rows, "longctx_api")
        for r in lc_rows:
            qd = json.loads(r["questions"])["tool"]
            self.assertGreaterEqual(len(qd["criteria"]), 36)
            self.assertGreaterEqual(len(r["state"]), 14000)


if __name__ == "__main__":
    unittest.main()
