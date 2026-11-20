"""Tests for 6-gram firewall, FamilySplitLock, DeterministicRuleReplay, ReceiptIngestor, sampling & Gate 2A collator."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from testforge.core.types import RowMode
from testforge.data.collator import Gate2AAugmentingCollator, Gate2ACollatorConfig, OptionBank
from testforge.data.firewall import SixGramFirewall
from testforge.data.governance import (
    DatasetLicenseRegistry,
    DeterministicRuleReplayEngine,
    ExecutionReceiptIngestor,
    FamilySplitLock,
    PolicyRule,
)
from testforge.data.sampling import waterfill_capped_temperature_sample


class TestDataGovernanceAndCollator(unittest.TestCase):
    def test_six_gram_firewall_exact_overlap_boilerplate_df_and_dedup(self) -> None:
        fw = SixGramFirewall(n=6, max_eval_df_frac=0.05)
        # Add 25 eval docs sharing a common template prefix -> boilerplate 6-gram should be ignored!
        for i in range(25):
            fw.add_protected(
                f"Standard enterprise audit header template notice: unique event code alpha_{i} bravo_{i} charlie_{i}."
            )
        # Boilerplate-only match should NOT falsely reject
        leaked_bp, _ = fw.check_contaminated(
            "Standard enterprise audit header template notice: completely unrelated fresh training text."
        )
        self.assertFalse(leaked_bp)

        # Unique 6-gram from doc 3 MUST be caught
        leaked_uniq, reason = fw.check_contaminated(
            "Prefix unique event code alpha_3 bravo_3 charlie_3 suffix"
        )
        self.assertTrue(leaked_uniq)
        self.assertEqual(reason, "eval_6gram_overlap")

        # Train dedup catches identical second row
        rows = [
            {"state": "Fresh clean training row alpha beta gamma delta."},
            {"state": "Fresh clean training row alpha beta gamma delta."},
        ]
        clean, stats = fw.filter_rows(rows, dedup_train_exact=True)
        self.assertEqual(len(clean), 1)
        self.assertEqual(stats["duplicate_train_hash"], 1)

    def test_family_split_lock_and_locked_splits_mode(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            lock_path = Path(tmp) / "project.splits.lock.json"
            lock1 = FamilySplitLock(lock_path, split_ratios=(0.7, 0.2, 0.1))
            lock1.assign_families(["fam_a", "fam_b", "fam_c"], explicit_pins={"fam_a": "train", "fam_c": "heldout"})

            # Reload after removing fam_c -> fam_c must remain remembered!
            lock2 = FamilySplitLock(lock_path)
            m2 = lock2.assign_families(["fam_a", "fam_b", "fam_d"])
            self.assertEqual(m2["fam_a"], "train")
            self.assertEqual(lock2.registry["fam_c"], "heldout")

            with self.assertRaises(RuntimeError):
                lock2.assign_families(["unseen_family"], locked_splits=True)

    def test_deterministic_rule_replay_provenance_and_conflicts(self) -> None:
        docs = {
            "policy_v2": (
                "Transfers over $10,000 require CFO escalation. "
                "Verified enterprise partners are auto-approved for standard disbursements."
            )
        }
        rules = [
            PolicyRule(
                rule_id="R_HIGH_AMT",
                family_id="fam_a",
                doc_id="policy_v2",
                source_quote="Transfers over $10,000 require CFO escalation.",
                effect="escalate",
                priority=1,
                predicate=lambda d: d["amount"] > 10_000,
            ),
            PolicyRule(
                rule_id="R_PARTNER_ALLOW",
                family_id="fam_a",
                doc_id="policy_v2",
                source_quote="Verified enterprise partners are auto-approved for standard disbursements.",
                effect="allow",
                priority=1,
                predicate=lambda d: d["partner_tier"] == "enterprise",
            ),
        ]
        engine = DeterministicRuleReplayEngine(docs, rules)
        scenarios = [
            {"family_id": "fam_a", "state_text": "Transfer $4,000 to verified enterprise partner.", "dimensions": {"amount": 4_000, "partner_tier": "enterprise"}},
            {"family_id": "fam_a", "state_text": "Transfer $25,000 to verified enterprise partner.", "dimensions": {"amount": 25_000, "partner_tier": "enterprise"}},
        ]
        clean, conflicts = engine.replay_scenarios(scenarios, ["allow", "deny", "escalate"], "Choose policy action")
        self.assertEqual(len(clean), 1)
        self.assertEqual(clean[0]["questions"][0]["target"], [1.0, 0.0, 0.0])
        self.assertEqual(len(conflicts), 1)
        self.assertEqual(conflicts[0].witnesses[0]["amount"], 25_000)

        # Bad verbatim quote fails loudly
        bad_rule = PolicyRule("R_BAD", "fam_a", "policy_v2", "Hallucinated quote.", "deny", 1, lambda d: True)
        with self.assertRaises(ValueError):
            DeterministicRuleReplayEngine(docs, [bad_rule])

    def test_execution_receipt_ingestor_and_license_registry(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            lock = FamilySplitLock(Path(tmp) / "lock.json")
            lock.assign_families(["fam_train", "fam_heldout"], explicit_pins={"fam_train": "train", "fam_heldout": "heldout"})
            ingestor = ExecutionReceiptIngestor(split_lock=lock, min_propensity=1e-3)
            receipts = [
                {"family_id": "fam_train", "q_type": "choice", "state": "T1", "options": ["a", "b"], "reviewed_target": [0.0, 1.0]},
                {"family_id": "fam_train", "q_type": "choice", "state": "T2", "options": ["a", "b"], "action": 0, "propensity": 0.2, "outcome": 1.0},
                {"family_id": "fam_train", "q_type": "score", "state": "T3", "options": ["0", "1", "2"], "action": 1, "propensity": 0.5, "outcome": 1.0, "feedback_kind": "cutpoint"},
                {"family_id": "fam_train", "q_type": "choice", "state": "T4", "options": ["a", "b"], "action": 0, "propensity": 1e-5, "outcome": 1.0},  # low propensity
                {"family_id": "fam_heldout", "q_type": "choice", "state": "H1", "options": ["a", "b"], "reviewed_target": [1.0, 0.0]},
            ]
            out, stats = ingestor.ingest(receipts, target_split="train", locked_splits=True)
            self.assertEqual(len(out), 3)
            self.assertEqual(stats["dropped_wrong_split"], 1)
            self.assertEqual(stats["dropped_low_propensity"], 1)
            self.assertEqual(out[0]["questions"][0]["row_mode"], int(RowMode.SUPERVISED_GOLD))
            self.assertEqual(out[1]["questions"][0]["row_mode"], int(RowMode.BANDIT_ACTION))
            self.assertEqual(out[2]["questions"][0]["row_mode"], int(RowMode.BANDIT_CUTPOINT))

        reg = DatasetLicenseRegistry()
        reg.register("tern", "Apache-2.0", "commercial_permissive")
        reg.register("academic_nc", "CC-BY-NC-4.0", "nc_research_only")
        kept, lstats = reg.filter_rows([{"source_family": "tern"}, {"source_family": "academic_nc"}], commercial_only=True)
        self.assertEqual(len(kept), 1)
        self.assertEqual(lstats["blocked_license"], 1)

    def test_waterfill_capped_sampling_and_all_gate2a_augmentations(self) -> None:
        rows = (
            [{"source_family": "jev", "task": "t1", "state": f"j{i}", "questions": []} for i in range(1000)]
            + [{"source_family": "ordinal", "task": "cefr_like", "state": f"o{i}", "questions": []} for i in range(300)]
        )
        sampled, counts = waterfill_capped_temperature_sample(rows, target_total=500, alpha=0.40, caps_by_family={"jev": 200, "ordinal": 500})
        self.assertEqual(len(sampled), 500)
        self.assertLessEqual(counts["jev:t1"], 200)
        self.assertGreater(sampled[0]["est_tokens"], 0)

        # Test all Gate 2A collator augmentations deterministically
        bank = OptionBank([{"id": f"d{i}", "label": f"Queue {i}", "description": f"Handles category {i}"} for i in range(30)])
        base_row = {
            "state": "Customer payment invoice encountered unexpected settlement delay on Tuesday.",
            "questions": [
                {
                    "type": "choice",
                    "prompt": "Route ticket",
                    "options": [
                        {"id": "a", "label": "Billing", "description": "Invoice and settlement issues."},
                        {"id": "b", "label": "Security", "description": "Account compromise alerts."},
                        {"id": "c", "label": "Shipping", "description": "Physical delivery tracking."},
                    ],
                    "target": [0.85, 0.10, 0.05],
                },
                {
                    "type": "noul",
                    "prompt": "Is this a billing escalation?",
                    "negated_prompt": "Is this NOT a billing escalation?",
                    "options": [
                        {"id": "no", "label": "No", "description": "Not billing."},
                        {"id": "yes", "label": "Yes", "description": "Billing escalation."},
                    ],
                    "target": [0.20, 0.80],
                },
            ],
        }

        # 1. Hard-neg expansion + abstention (gold dropped -> mass transferred!) + noul polarity flip + injection
        cfg = Gate2ACollatorConfig(
            hard_neg_expand_prob=1.0,
            expand_k_min=15,
            expand_k_max=20,
            abstention_prob=1.0,
            abstention_drop_gold_prob=1.0,
            label_name_dropout_prob=0.0,
            bare_code_compress_prob=0.0,
            noul_polarity_flip_prob=1.0,
            typo_noise_prob=1.0,
            typo_word_corrupt_prob=0.5,
            prompt_injection_prob=1.0,
        )
        col = Gate2AAugmentingCollator(cfg=cfg, option_bank=bank, seed=123)
        aug = col.augment_row(base_row)
        q_choice = aug["questions"][0]
        q_noul = aug["questions"][1]

        self.assertGreaterEqual(len(q_choice["options"]), 15)
        self.assertEqual(q_choice["options"][-1]["id"], "abstain")
        # Top gold mass (0.85) transferred exactly to abstention slot!
        self.assertAlmostEqual(q_choice["target"][-1], 0.85, places=6)
        self.assertAlmostEqual(sum(q_choice["target"]), 1.0, places=6)
        # Noul polarity inverted [0.20, 0.80] -> [0.80, 0.20]
        self.assertEqual(q_noul["prompt"], "Is this NOT a billing escalation?")
        self.assertAlmostEqual(q_noul["target"][0], 0.80, places=6)
        self.assertAlmostEqual(q_noul["target"][1], 0.20, places=6)
        self.assertIn("prompt_injection", aug["metadata"]["augmentations"])


if __name__ == "__main__":
    unittest.main()
