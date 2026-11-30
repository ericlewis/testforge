"""Comprehensive offline unit tests for Herb-150M autoresearch data-discovery & distillation flywheel.

Pure `unittest` + stdlib + `numpy` (zero network calls, zero GPU, zero ResourceWarnings).
"""

from __future__ import annotations

import json
import math
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any, Mapping, Sequence
from unittest.mock import patch

from testforge.core.types import DecisionQuestion, OptionSpec
from testforge.distill.decision_teachers import DecisionTeacherResponse
from testforge.flywheel.autoresearch_data import (
    AutoresearchConfig,
    CallableHerbScorer,
    CallableHerbTrainer,
    CallableSliceProposer,
    DataSlice,
    EvalItem,
    EvalSplit,
    GateConfig,
    HerbEndpointScorer,
    JevSliceAnswerer,
    JsonDiskCache,
    LocalTrainFromScratchTrainer,
    build_eval_firewall,
    build_family_stratified_split,
    build_presplit_eval,
    check_promotion_gate,
    evaluate_predictions,
    evaluate_sealed_test,
    export_slices_dataset,
    format_sealed_comparison_table,
    load_eval_items,
    paired_family_bootstrap,
    run_autoresearch_loop,
)
from testforge.training.train_from_scratch import parse_tern_parquet_row

REPO_ROOT = Path(__file__).resolve().parents[1]
NEGATION_PACK = REPO_ROOT / "data_packs" / "negation_noul_v1" / "eval_sealed.jsonl"
EVIDENCE_PACK = REPO_ROOT / "data_packs" / "evidence_conflict_v1" / "train.jsonl"
NOTEBOOK_PATH = REPO_ROOT / "notebooks" / "autoresearch_herb_150m.ipynb"


def _make_noul_item(
    item_id: str,
    family_id: str,
    topic: str,
    state: str,
    p_true: float = 1.0,
    prompt: str = "Is the record compliant?",
) -> EvalItem:
    options = [
        OptionSpec(id="false", label="false", description="False or no."),
        OptionSpec(id="true", label="true", description="True or yes."),
    ]
    gold_probs = [1.0 - p_true, p_true]
    dq = DecisionQuestion(
        qid="q",
        kind="noul",
        prompt=prompt,
        options=options,
        target_probs=list(gold_probs),
        gold_index=1 if p_true >= 0.5 else 0,
    ).normalize_(allow_uniform_fallback=False)
    return EvalItem(
        item_id=item_id,
        family_id=family_id,
        topic=topic,
        kind="noul",
        state=state,
        state_text=state,
        question=dq,
        gold_probs=list(dq.target_probs),
        gold_index=int(dq.gold_index),
        source="unit_test",
    )


def _make_choice_item(
    item_id: str,
    family_id: str,
    topic: str,
    state: str,
    gold_index: int = 0,
    prompt: str = "Which action applies?",
) -> EvalItem:
    options = [
        OptionSpec(id="approve", label="approve", description="Approve request."),
        OptionSpec(id="escalate", label="escalate", description="Escalate request."),
        OptionSpec(id="deny", label="deny", description="Deny request."),
    ]
    gold_probs = [0.0, 0.0, 0.0]
    gold_probs[gold_index] = 1.0
    dq = DecisionQuestion(
        qid="q",
        kind="choice",
        prompt=prompt,
        options=options,
        target_probs=list(gold_probs),
        gold_index=gold_index,
    ).normalize_(allow_uniform_fallback=False)
    return EvalItem(
        item_id=item_id,
        family_id=family_id,
        topic=topic,
        kind="choice",
        state=state,
        state_text=state,
        question=dq,
        gold_probs=list(dq.target_probs),
        gold_index=gold_index,
        source="unit_test",
    )


def _make_score_item(
    item_id: str,
    family_id: str,
    topic: str,
    state: str,
    gold_index: int = 2,
    prompt: str = "Rate urgency.",
) -> EvalItem:
    options = [
        OptionSpec(id="0", label="0", description="Low"),
        OptionSpec(id="1", label="1", description="Medium"),
        OptionSpec(id="2", label="2", description="High"),
    ]
    gold_probs = [0.0, 0.0, 0.0]
    gold_probs[gold_index] = 1.0
    dq = DecisionQuestion(
        qid="q",
        kind="score",
        prompt=prompt,
        options=options,
        target_probs=list(gold_probs),
        gold_index=gold_index,
    ).normalize_(allow_uniform_fallback=False)
    return EvalItem(
        item_id=item_id,
        family_id=family_id,
        topic=topic,
        kind="score",
        state=state,
        state_text=state,
        question=dq,
        gold_probs=list(dq.target_probs),
        gold_index=gold_index,
        source="unit_test",
    )


def _make_synthetic_split() -> EvalSplit:
    read_items: list[EvalItem] = []
    check_items: list[EvalItem] = []
    test_items: list[EvalItem] = []
    for i in range(6):
        topic = "billing" if i < 3 else "auth"
        read_items.append(
            _make_noul_item(
                f"r_{i}",
                f"fam_read_{i}",
                topic,
                f"READ_SENTINEL_{i} alpha invoice audit ledger verified settled on schedule.",
                p_true=1.0 if i % 2 == 0 else 0.0,
            )
        )
        check_items.append(
            _make_noul_item(
                f"c_{i}",
                f"fam_check_{i}",
                topic,
                f"CHECK_SECRET_TOKEN_{i} bravo settlement review pending compliance signoff.",
                p_true=1.0 if i % 2 == 0 else 0.0,
            )
        )
        test_items.append(
            _make_noul_item(
                f"t_{i}",
                f"fam_test_{i}",
                topic,
                f"SEALED_TEST_SECRET_{i} charlie archival record locked for blind evaluation.",
                p_true=1.0 if i % 2 == 0 else 0.0,
            )
        )
    return build_presplit_eval(read_items, check_items, test_items)


# -----------------------------------------------------------------------------
# 1. Family-locked 3-way split
# -----------------------------------------------------------------------------


class TestFamilyLockedSplits(unittest.TestCase):
    def test_build_family_stratified_split_disjoint_and_deterministic(self) -> None:
        items: list[EvalItem] = []
        for topic in ("billing", "auth", "shipping"):
            for f_idx in range(6):
                fid = f"{topic}_fam_{f_idx}"
                for k in range(2):
                    items.append(
                        _make_noul_item(
                            f"{fid}_it{k}",
                            fid,
                            topic,
                            f"Record {fid} variant {k} status confirmed.",
                            p_true=float(k),
                        )
                    )

        split_a = build_family_stratified_split(items, read_frac=0.45, check_frac=0.25, test_frac=0.30, seed=42)
        split_b = build_family_stratified_split(items, read_frac=0.45, check_frac=0.25, test_frac=0.30, seed=42)

        self.assertGreater(len(split_a.read), 0)
        self.assertGreater(len(split_a.check), 0)
        self.assertGreater(len(split_a.test), 0)
        self.assertEqual(len(split_a.read) + len(split_a.check) + len(split_a.test), len(items))
        self.assertEqual([it.item_id for it in split_a.dev], [it.item_id for it in split_a.read + split_a.check])

        # Family disjointness
        split_a.validate_family_disjointness()
        rf = {it.family_id for it in split_a.read}
        cf = {it.family_id for it in split_a.check}
        tf = {it.family_id for it in split_a.test}
        self.assertTrue(rf.isdisjoint(cf))
        self.assertTrue(rf.isdisjoint(tf))
        self.assertTrue(cf.isdisjoint(tf))

        # Determinism
        self.assertEqual([it.item_id for it in split_a.read], [it.item_id for it in split_b.read])
        self.assertEqual([it.item_id for it in split_a.check], [it.item_id for it in split_b.check])
        self.assertEqual([it.item_id for it in split_a.test], [it.item_id for it in split_b.test])

        # Invalid fractions raise ValueError
        with self.assertRaises(ValueError):
            build_family_stratified_split(items, read_frac=-0.1, check_frac=0.5, test_frac=0.6)
        with self.assertRaises(ValueError):
            build_family_stratified_split(items, read_frac=0.0, check_frac=0.0, test_frac=0.0)

    def test_build_presplit_eval_raises_on_family_overlap(self) -> None:
        r = [_make_noul_item("r1", "fam_shared", "billing", "State R1")]
        c = [_make_noul_item("c1", "fam_shared", "billing", "State C1")]
        t = [_make_noul_item("t1", "fam_t1", "billing", "State T1")]

        with self.assertRaisesRegex(ValueError, "read&check"):
            build_presplit_eval(r, c, t)

        c_ok = [_make_noul_item("c2", "fam_c2", "billing", "State C2")]
        t_dup_r = [_make_noul_item("t2", "fam_shared", "billing", "State T2")]
        with self.assertRaisesRegex(ValueError, "read&test"):
            build_presplit_eval(r, c_ok, t_dup_r)

        t_dup_c = [_make_noul_item("t3", "fam_c2", "billing", "State T3")]
        with self.assertRaisesRegex(ValueError, "check&test"):
            build_presplit_eval(r, c_ok, t_dup_c)


# -----------------------------------------------------------------------------
# 2. Real data packs, zero-mass quarantine & canonical ["false", "true"] noul
# -----------------------------------------------------------------------------


class TestDataLoadingAndQuarantine(unittest.TestCase):
    def test_load_real_negation_and_evidence_packs(self) -> None:
        self.assertTrue(NEGATION_PACK.is_file(), f"Missing {NEGATION_PACK}")
        self.assertTrue(EVIDENCE_PACK.is_file(), f"Missing {EVIDENCE_PACK}")

        neg_items, neg_q = load_eval_items(NEGATION_PACK)
        self.assertGreater(len(neg_items), 100)
        self.assertEqual(neg_q, 0)
        for it in neg_items:
            self.assertEqual(it.kind, "noul")
            # Canonical ["false", "true"] order even though JSONL criteria lists "true" first!
            self.assertEqual([o.id for o in it.question.options], ["false", "true"])
            self.assertAlmostEqual(sum(it.gold_probs), 1.0, places=6)

        ev_items, ev_q = load_eval_items(EVIDENCE_PACK, max_items=60, seed=7)
        self.assertGreater(len(ev_items), 0)
        self.assertLessEqual(len(ev_items), 60)
        self.assertEqual(ev_q, 0)
        for it in ev_items:
            self.assertEqual(it.kind, "choice")
            self.assertGreaterEqual(len(it.question.options), 2)
            self.assertAlmostEqual(sum(it.gold_probs), 1.0, places=6)

    def test_zero_mass_and_partial_score_quarantine_and_noul_alignment(self) -> None:
        rows = [
            # 1. Zero-mass probabilities -> MUST be quarantined (never fabricated uniform)
            {
                "id": "zero_mass",
                "family_id": "f_zero",
                "state": "Zero mass test state.",
                "questions": {"q": {"type": "choice", "instructions": "Pick", "criteria": {"a": "A", "b": "B"}}},
                "gold": {"q": {"type": "choice", "probabilities": {"a": 0.0, "b": 0.0}}},
            },
            # 2. score_complete=False -> quarantined
            {
                "id": "incomplete_flag",
                "family_id": "f_inc",
                "state": "Incomplete flag state.",
                "questions": {"q": {"type": "choice", "instructions": "Pick", "criteria": {"a": "A", "b": "B"}}},
                "gold": {"q": {"type": "choice", "score_complete": False, "probabilities": {"a": 0.7, "b": 0.3}}},
            },
            # 3. Partial score map (missing option key, non-unit sum) -> quarantined
            {
                "id": "partial_map",
                "family_id": "f_part",
                "state": "Partial score map state.",
                "questions": {"q": {"type": "choice", "instructions": "Pick", "criteria": {"a": "A", "b": "B", "c": "C"}}},
                "gold": {"q": {"type": "choice", "probabilities": {"a": 0.4, "b": 0.2}}},
            },
            # 4. Negative probability -> quarantined
            {
                "id": "neg_prob",
                "family_id": "f_neg",
                "state": "Negative probability state.",
                "questions": {"q": {"type": "choice", "instructions": "Pick", "criteria": {"a": "A", "b": "B"}}},
                "gold": {"q": {"type": "choice", "probabilities": {"a": -0.2, "b": 1.2}}},
            },
            # 5. Valid noul with reversed criteria {"true", "false"} -> aligned to ["false", "true"]
            {
                "id": "valid_noul_rev",
                "family_id": "f_ok_noul",
                "state": "Invoice paid in full.",
                "questions": {
                    "q": {
                        "type": "noul",
                        "instructions": "Is the invoice paid?",
                        "criteria": {"true": "Paid.", "false": "Not paid."},
                    }
                },
                "gold": {"q": {"type": "noul", "noul": 0.85}},
            },
        ]

        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "mixed.jsonl"
            with p.open("w", encoding="utf-8") as fh:
                for r in rows:
                    fh.write(json.dumps(r) + "\n")
            admitted, quarantined = load_eval_items(p)

        self.assertEqual(quarantined, 4)
        self.assertEqual(len(admitted), 1)
        it = admitted[0]
        self.assertEqual(it.item_id, "valid_noul_rev")
        self.assertEqual([o.id for o in it.question.options], ["false", "true"])
        self.assertAlmostEqual(it.gold_probs[0], 0.15, places=6)
        self.assertAlmostEqual(it.gold_probs[1], 0.85, places=6)
        self.assertEqual(it.gold_index, 1)


# -----------------------------------------------------------------------------
# 3. SixGramFirewall drops contaminated episodes BEFORE Jev is called
# -----------------------------------------------------------------------------


class TestFirewallBeforeJev(unittest.TestCase):
    def test_contaminated_episodes_never_reach_jev(self) -> None:
        split = _make_synthetic_split()
        extra_text = "EXTRA_PROTECTED_BENCHMARK_TEXT nine ten eleven twelve thirteen fourteen."

        with tempfile.TemporaryDirectory() as tmp:
            extra_path = Path(tmp) / "extra_eval.jsonl"
            with extra_path.open("w", encoding="utf-8") as fh:
                fh.write(json.dumps({"state": extra_text}) + "\n")
            firewall = build_eval_firewall(split, extra_protected_paths=[extra_path])

        jev_calls: list[str] = []

        def _fake_jev(state: Any, questions: Sequence[DecisionQuestion]) -> DecisionTeacherResponse:
            jev_calls.append(str(state))
            ans = {}
            comp = {}
            for q in questions:
                p_true = 0.92 if "clean alpha" in str(state).lower() else 0.12
                ans[q.qid] = [1.0 - p_true, p_true]
                comp[q.qid] = True
            return DecisionTeacherResponse(
                teacher_name="stub_jev",
                model="jev-stub",
                answers=ans,
                score_complete=comp,
            )

        q_spec = [
            {
                "qid": "q1",
                "kind": "noul",
                "instructions": "Is the record valid?",
                "options": [
                    {"id": "false", "label": "false", "description": "No"},
                    {"id": "true", "label": "true", "description": "Yes"},
                ],
            }
        ]
        candidate = {
            "id": "fw_test@1.1",
            "name": "fw_test",
            "topic": "billing",
            "rationale": "Test firewall gating.",
            "episodes": [
                # Leaked from read
                {"state": f"Prefix {split.read[0].state_text}", "questions": q_spec},
                # Leaked from check
                {"state": f"Prefix {split.check[0].state_text}", "questions": q_spec},
                # Leaked from test
                {"state": f"Prefix {split.test[0].state_text}", "questions": q_spec},
                # Leaked from extra protected file
                {"state": f"Prefix {extra_text}", "questions": q_spec},
                # Two clean distinct episodes
                {"state": "Clean alpha synthetic transaction 9001 approved by treasury.", "questions": q_spec},
                {"state": "Clean beta synthetic transaction 9002 rejected for missing receipt.", "questions": q_spec},
            ],
        }

        answerer = JevSliceAnswerer(answer_fn=_fake_jev, max_concurrency=1)
        ds, stats = answerer.answer_candidate(candidate, firewall)

        self.assertIsNotNone(ds)
        assert ds is not None
        self.assertEqual(stats["contaminated_dropped"], 4)
        self.assertEqual(stats["episodes_clean"], 2)
        self.assertEqual(len(jev_calls), 2)
        for called_state in jev_calls:
            self.assertNotIn("READ_SENTINEL", called_state)
            self.assertNotIn("CHECK_SECRET_TOKEN", called_state)
            self.assertNotIn("SEALED_TEST_SECRET", called_state)
            self.assertNotIn("EXTRA_PROTECTED_BENCHMARK_TEXT", called_state)
        self.assertEqual(len(ds.rows), 2)


# -----------------------------------------------------------------------------
# 4. Jev refusal / zero-mass quarantine & flat slice rejection
# -----------------------------------------------------------------------------


class TestJevQuarantineAndFlatRejection(unittest.TestCase):
    def test_refusal_and_zero_mass_quarantined_never_uniform(self) -> None:
        split = _make_synthetic_split()
        firewall = build_eval_firewall(split)

        def _bad_jev(state: Any, questions: Sequence[DecisionQuestion]) -> DecisionTeacherResponse:
            return DecisionTeacherResponse(
                teacher_name="stub_jev",
                model="jev-stub",
                answers={
                    "q_refused": [0.2, 0.8],
                    "q_incomplete": [0.3, 0.7],
                    "q_zero": [0.0, 0.0],
                    "q_nan": [float("nan"), 1.0],
                },
                score_complete={
                    "q_refused": True,
                    "q_incomplete": False,
                    "q_zero": True,
                    "q_nan": True,
                },
                refusals=["q_refused"],
            )

        opts = [
            {"id": "false", "label": "false", "description": "No"},
            {"id": "true", "label": "true", "description": "Yes"},
        ]
        cand = {
            "id": "quarantine_test@1.1",
            "name": "quarantine_test",
            "topic": "billing",
            "episodes": [
                {
                    "state": "Brand new unique synthetic episode for quarantine verification 4242.",
                    "questions": [
                        {"qid": "q_refused", "kind": "noul", "instructions": "Q1?", "options": opts},
                        {"qid": "q_incomplete", "kind": "noul", "instructions": "Q2?", "options": opts},
                        {"qid": "q_zero", "kind": "noul", "instructions": "Q3?", "options": opts},
                        {"qid": "q_nan", "kind": "noul", "instructions": "Q4?", "options": opts},
                    ],
                }
            ],
        }
        answerer = JevSliceAnswerer(answer_fn=_bad_jev, max_concurrency=1)
        ds, stats = answerer.answer_candidate(cand, firewall)

        self.assertIsNone(ds)
        self.assertEqual(stats["questions_admitted"], 0)
        self.assertEqual(stats["questions_quarantined"], 4)
        self.assertEqual(stats["refusals"], 1)

    def test_flat_and_quarantined_slices_skip_training_in_loop(self) -> None:
        split = _make_synthetic_split()
        train_calls: list[str] = []

        def _flat_or_refused_proposer(prompt: str, call_idx: int) -> dict[str, Any]:
            opts = [
                {"id": "false", "label": "false", "description": "No"},
                {"id": "true", "label": "true", "description": "Yes"},
            ]
            return {
                "actions": [
                    {
                        "op": "add",
                        "target": "",
                        "name": f"flat_slice_{call_idx}",
                        "topic": "billing",
                        "rationale": "All episodes get identical Jev probs.",
                        "episodes": [
                            {
                                "state": f"Flat synthetic case A {call_idx} unique wording.",
                                "questions": [{"qid": "q", "kind": "noul", "instructions": "Valid?", "options": opts}],
                            },
                            {
                                "state": f"Flat synthetic case B {call_idx} unique wording.",
                                "questions": [{"qid": "q", "kind": "noul", "instructions": "Valid?", "options": opts}],
                            },
                        ],
                    },
                    {
                        "op": "add",
                        "target": "",
                        "name": f"quarantined_slice_{call_idx}",
                        "topic": "auth",
                        "rationale": "All questions refused.",
                        "episodes": [
                            {
                                "state": f"REFUSE_ME synthetic case {call_idx} unique wording.",
                                "questions": [{"qid": "q", "kind": "noul", "instructions": "Valid?", "options": opts}],
                            }
                        ],
                    },
                ]
            }

        def _jev(state: Any, questions: Sequence[DecisionQuestion]) -> DecisionTeacherResponse:
            if "REFUSE_ME" in str(state):
                return DecisionTeacherResponse(
                    teacher_name="stub",
                    model="stub",
                    answers={},
                    score_complete={"q": False},
                    refusals=["q"],
                )
            # Identical flat distribution across both episodes
            return DecisionTeacherResponse(
                teacher_name="stub",
                model="stub",
                answers={"q": [0.1, 0.9]},
                score_complete={"q": True},
            )

        def _trainer(slices: Sequence[DataSlice], step_tag: str) -> str:
            train_calls.append(step_tag)
            return f"trained_{step_tag}"

        def _scorer(items: Sequence[EvalItem], model_ref: str | None = None) -> dict[str, list[float]]:
            return {it.item_id: [0.4, 0.6] for it in items}

        run = run_autoresearch_loop(
            split,
            proposer=CallableSliceProposer(_flat_or_refused_proposer),
            answerer=JevSliceAnswerer(answer_fn=_jev, max_concurrency=1, min_prob_spread=0.01),
            trainer=CallableHerbTrainer(_trainer),
            scorer=CallableHerbScorer(_scorer),
            config=AutoresearchConfig(max_steps=1, tries=1, max_proposals=1),
        )

        self.assertEqual(train_calls, [])
        self.assertEqual(len(run.accepted_slices), 0)
        ops = [j.op for j in run.journal]
        self.assertIn("flat", ops)
        self.assertIn("contaminated", ops)
        self.assertTrue(all(not j.accepted for j in run.journal))


# -----------------------------------------------------------------------------
# 5. Check-split gating & guardrails
# -----------------------------------------------------------------------------


class TestPromotionGate(unittest.TestCase):
    def test_gate_accept_min_gain_ece_and_accuracy_guardrails(self) -> None:
        gate = GateConfig(
            primary_metric="soft_nll",
            min_gain=0.01,
            max_ece_regression=0.005,
            max_acc_regression=0.005,
        )
        base = {"overall": {"soft_nll": 0.80, "ece": 0.020, "accuracy": 0.70, "brier": 0.40}}

        # 1. Valid accept
        ok_cand = {"overall": {"soft_nll": 0.72, "ece": 0.022, "accuracy": 0.73, "brier": 0.34}}
        passed, gain, reasons = check_promotion_gate(base, ok_cand, gate)
        self.assertTrue(passed)
        self.assertAlmostEqual(gain, 0.08, places=6)
        self.assertTrue(reasons[0].startswith("PASS:"))

        # 2. Insufficient min_gain
        small_cand = {"overall": {"soft_nll": 0.795, "ece": 0.015, "accuracy": 0.75}}
        passed, gain, reasons = check_promotion_gate(base, small_cand, gate)
        self.assertFalse(passed)
        self.assertAlmostEqual(gain, 0.005, places=6)
        self.assertTrue(any("gain" in r for r in reasons))

        # 3. ECE regression rejection
        ece_bad = {"overall": {"soft_nll": 0.70, "ece": 0.040, "accuracy": 0.75}}
        passed, gain, reasons = check_promotion_gate(base, ece_bad, gate)
        self.assertFalse(passed)
        self.assertAlmostEqual(gain, 0.10, places=6)
        self.assertTrue(any("ECE regressed" in r for r in reasons))

        # 4. Modal-accuracy regression rejection
        acc_bad = {"overall": {"soft_nll": 0.70, "ece": 0.018, "accuracy": 0.65}}
        passed, gain, reasons = check_promotion_gate(base, acc_bad, gate)
        self.assertFalse(passed)
        self.assertTrue(any("Accuracy dropped" in r for r in reasons))

        # 5. Higher-is-better metric (accuracy)
        acc_gate = GateConfig(primary_metric="accuracy", min_gain=0.02, max_ece_regression=0.01, max_acc_regression=0.0)
        passed_acc, gain_acc, _ = check_promotion_gate(base, ok_cand, acc_gate)
        self.assertTrue(passed_acc)
        self.assertAlmostEqual(gain_acc, 0.03, places=6)


# -----------------------------------------------------------------------------
# 6. End-to-end run_autoresearch_loop (per_action & batch)
# -----------------------------------------------------------------------------


class TestAutoresearchLoopEndToEnd(unittest.TestCase):
    def _make_jev_answerer(self) -> JevSliceAnswerer:
        def _jev(state: Any, questions: Sequence[DecisionQuestion]) -> DecisionTeacherResponse:
            s_low = str(state).lower()
            ans: dict[str, list[float]] = {}
            comp: dict[str, bool] = {}
            for q in questions:
                if q.kind == "noul":
                    p_true = 0.90 if "positive" in s_low else 0.10
                    ans[q.qid] = [1.0 - p_true, p_true]
                elif q.kind == "score":
                    ans[q.qid] = [0.05, 0.25, 0.70] if "positive" in s_low else [0.70, 0.20, 0.10]
                else:
                    ans[q.qid] = [0.85, 0.10, 0.05] if "positive" in s_low else [0.05, 0.85, 0.10]
                comp[q.qid] = True
            return DecisionTeacherResponse(
                teacher_name="stub_jev",
                model="jev-stub",
                answers=ans,
                score_complete=comp,
            )

        return JevSliceAnswerer(answer_fn=_jev, max_concurrency=1)

    def _make_episodes(self, tag: str) -> list[dict[str, Any]]:
        return [
            {
                "state": f"Synthetic positive compliance case {tag} with fresh entities and timestamps.",
                "questions": [
                    {
                        "qid": "qn",
                        "kind": "noul",
                        "instructions": "Is the case compliant?",
                        "options": [
                            {"id": "false", "label": "false", "description": "No"},
                            {"id": "true", "label": "true", "description": "Yes"},
                        ],
                    },
                    {
                        "qid": "qs",
                        "kind": "score",
                        "instructions": "Rate confidence.",
                        "options": [
                            {"id": "0", "label": "0", "description": "Low"},
                            {"id": "1", "label": "1", "description": "Med"},
                            {"id": "2", "label": "2", "description": "High"},
                        ],
                    },
                ],
            },
            {
                "state": f"Synthetic negative compliance case {tag} with missing signoff evidence.",
                "questions": [
                    {
                        "qid": "qn",
                        "kind": "noul",
                        "instructions": "Is the case compliant?",
                        "options": [
                            {"id": "false", "label": "false", "description": "No"},
                            {"id": "true", "label": "true", "description": "Yes"},
                        ],
                    },
                    {
                        "qid": "qc",
                        "kind": "choice",
                        "instructions": "Choose next step.",
                        "options": [
                            {"id": "approve", "label": "approve", "description": "Approve"},
                            {"id": "escalate", "label": "escalate", "description": "Escalate"},
                            {"id": "deny", "label": "deny", "description": "Deny"},
                        ],
                    },
                ],
            },
        ]

    def test_per_action_loop_isolation_add_revise_drop_export_and_ledger(self) -> None:
        split = _make_synthetic_split()
        captured_prompts: list[str] = []

        def _proposer(prompt: str, call_idx: int) -> dict[str, Any]:
            captured_prompts.append(prompt)
            if call_idx == 1:
                return {
                    "actions": [
                        {
                            "op": "add",
                            "target": "",
                            "name": "bad_slice",
                            "topic": "billing",
                            "rationale": "Should be rejected by check gate.",
                            "episodes": self._make_episodes("bad_1"),
                        },
                        {
                            "op": "add",
                            "target": "",
                            "name": "slice_a",
                            "topic": "billing",
                            "rationale": "Strong billing slice.",
                            "episodes": self._make_episodes("a_1"),
                        },
                    ]
                }
            if call_idx == 2:
                return {
                    "actions": [
                        {
                            "op": "revise",
                            "target": "slice_a",
                            "name": "slice_a_v2",
                            "topic": "billing",
                            "rationale": "Sharper billing slice.",
                            "episodes": self._make_episodes("a_v2"),
                        },
                        {
                            "op": "add",
                            "target": "",
                            "name": "slice_b",
                            "topic": "auth",
                            "rationale": "Helpful auth slice.",
                            "episodes": self._make_episodes("b_1"),
                        },
                    ]
                }
            return {
                "actions": [
                    {
                        "op": "drop",
                        "target": "slice_b",
                        "name": "slice_b",
                        "topic": "auth",
                        "rationale": "Dropping slice_b improves check further in this synthetic test.",
                        "episodes": [],
                    }
                ]
            }

        def _trainer(slices: Sequence[DataSlice], step_tag: str) -> str:
            names = ",".join(s.name for s in slices)
            return f"model:{names}"

        # Deterministic score mapping so:
        # Step 1: add(bad_slice) fails, add(slice_a) passes
        # Step 2 (adds run before revises): add(slice_b) passes -> [slice_a, slice_b],
        #         revise(slice_a->slice_a_v2) passes -> [slice_a_v2, slice_b]
        # Step 3: drop(slice_b) passes -> [slice_a_v2]
        quality_by_model = {
            "baseline": 0.55,
            "model:bad_slice": 0.50,
            "model:slice_a": 0.72,
            "model:slice_a,slice_b": 0.80,
            "model:slice_a_v2,slice_b": 0.88,
        }

        def _trainer_tagged(slices: Sequence[DataSlice], step_tag: str) -> str:
            names = ",".join(s.name for s in slices)
            return f"model:{names}|tag={step_tag}"

        def _scorer(items: Sequence[EvalItem], model_ref: str | None = None) -> dict[str, list[float]]:
            ref = str(model_ref or "baseline")
            base_part = ref.split("|tag=")[0]
            if "s3_" in ref and base_part == "model:slice_a_v2":
                p = 0.94
            else:
                p = quality_by_model.get(base_part, 0.55)
            out: dict[str, list[float]] = {}
            for it in items:
                vec = [1.0 - p, p] if it.gold_index == 1 else [p, 1.0 - p]
                out[it.item_id] = vec
            return out

        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "out"
            ledger_path = Path(tmp) / "ledger.jsonl"
            cfg = AutoresearchConfig(
                max_steps=3,
                tries=2,
                max_proposals=6,
                examples=6,
                candidate_eval_mode="per_action",
                gate=GateConfig(primary_metric="soft_nll", min_gain=0.01, max_ece_regression=0.5, max_acc_regression=0.01),
                ledger_path=ledger_path,
                out_dir=out_dir,
            )
            run = run_autoresearch_loop(
                split,
                proposer=CallableSliceProposer(_proposer),
                answerer=self._make_jev_answerer(),
                trainer=CallableHerbTrainer(_trainer_tagged),
                scorer=CallableHerbScorer(_scorer),
                config=cfg,
            )

            # 1. Proposer prompt NEVER contains check or test states
            self.assertEqual(len(captured_prompts), 3)
            for p_text in captured_prompts:
                self.assertIn("READ_SENTINEL_", p_text)
                self.assertNotIn("CHECK_SECRET_TOKEN_", p_text)
                self.assertNotIn("SEALED_TEST_SECRET_", p_text)

            # 2. Rejected-history feedback appears in step 2 prompt
            self.assertIn("bad_slice", captured_prompts[1])

            # 3. add, revise, drop all occurred and final active slices == [slice_a_v2]
            ops = [(j.op, j.slice_name, j.accepted) for j in run.journal]
            self.assertIn(("skip", "bad_slice", False), ops)
            self.assertIn(("add", "slice_a", True), ops)
            self.assertIn(("revise", "slice_a_v2", True), ops)
            self.assertIn(("add", "slice_b", True), ops)
            self.assertIn(("drop", "slice_b", True), ops)
            self.assertEqual([s.name for s in run.accepted_slices], ["slice_a_v2"])
            self.assertEqual(len(run.snapshots), 4)  # Step 0..3

            # 4. Exported .jsonl schema parity with parse_tern_parquet_row
            exported_jsonl = out_dir / "accepted_slices.jsonl"
            self.assertTrue(exported_jsonl.is_file())
            parsed_kinds: set[str] = set()
            with exported_jsonl.open("r", encoding="utf-8") as fh:
                for line in fh:
                    row = json.loads(line)
                    admitted, q_cnt = parse_tern_parquet_row(row)
                    self.assertEqual(q_cnt, 0, f"Row quarantined by parse_tern_parquet_row: {row}")
                    self.assertEqual(len(admitted), 1)
                    dq = admitted[0]["question"]
                    self.assertTrue(dq.eligible_soft_target)
                    parsed_kinds.add(dq.kind)
                    if dq.kind == "noul":
                        self.assertEqual([o.id for o in dq.options], ["false", "true"])
            self.assertEqual(parsed_kinds, {"noul", "score", "choice"})

            # 5. HypothesisLedger persistence
            self.assertTrue(ledger_path.is_file())
            with ledger_path.open("r", encoding="utf-8") as fh:
                ledger_rows = [json.loads(line) for line in fh if line.strip()]
            self.assertEqual(len(ledger_rows), 5)
            statuses = [r["status"] for r in ledger_rows]
            self.assertIn("rejected", statuses)
            self.assertIn("promoted", statuses)

    def test_batch_mode_applies_actions_atomically(self) -> None:
        split = _make_synthetic_split()
        train_slice_counts: list[int] = []

        def _proposer(prompt: str, call_idx: int) -> dict[str, Any]:
            self.assertNotIn("CHECK_SECRET_TOKEN_", prompt)
            self.assertNotIn("SEALED_TEST_SECRET_", prompt)
            return {
                "actions": [
                    {
                        "op": "add",
                        "target": "",
                        "name": f"batch_a_{call_idx}",
                        "topic": "billing",
                        "rationale": "Batch A",
                        "episodes": self._make_episodes(f"ba_{call_idx}"),
                    },
                    {
                        "op": "add",
                        "target": "",
                        "name": f"batch_b_{call_idx}",
                        "topic": "auth",
                        "rationale": "Batch B",
                        "episodes": self._make_episodes(f"bb_{call_idx}"),
                    },
                ]
            }

        def _trainer(slices: Sequence[DataSlice], step_tag: str) -> str:
            train_slice_counts.append(len(slices))
            return f"batch_n={len(slices)}"

        def _scorer(items: Sequence[EvalItem], model_ref: str | None = None) -> dict[str, list[float]]:
            p = 0.85 if model_ref == "batch_n=2" else 0.58
            return {it.item_id: ([1.0 - p, p] if it.gold_index == 1 else [p, 1.0 - p]) for it in items}

        run = run_autoresearch_loop(
            split,
            proposer=CallableSliceProposer(_proposer),
            answerer=self._make_jev_answerer(),
            trainer=CallableHerbTrainer(_trainer),
            scorer=CallableHerbScorer(_scorer),
            config=AutoresearchConfig(
                max_steps=1,
                tries=1,
                max_proposals=2,
                candidate_eval_mode="batch",
                gate=GateConfig(primary_metric="soft_nll", min_gain=0.01, max_ece_regression=0.5, max_acc_regression=0.01),
            ),
        )

        # Single training call containing BOTH slices in batch mode
        self.assertEqual(train_slice_counts, [2])
        self.assertEqual(len(run.accepted_slices), 2)
        self.assertEqual(run.journal[0].op, "batch")
        self.assertTrue(run.journal[0].accepted)


# -----------------------------------------------------------------------------
# 7. Family-clustered paired_family_bootstrap & evaluate_sealed_test
# -----------------------------------------------------------------------------


class TestBootstrapAndSealedTest(unittest.TestCase):
    def test_paired_family_bootstrap_and_sealed_test_table(self) -> None:
        split = _make_synthetic_split()

        before_preds = {
            it.item_id: ([0.42, 0.58] if it.gold_index == 1 else [0.58, 0.42]) for it in split.test
        }
        after_preds = {
            it.item_id: ([0.10, 0.90] if it.gold_index == 1 else [0.90, 0.10]) for it in split.test
        }

        boot_nll = paired_family_bootstrap(split.test, before_preds, after_preds, metric="soft_nll", n_boot=300, seed=11)
        boot_nll_2 = paired_family_bootstrap(split.test, before_preds, after_preds, metric="soft_nll", n_boot=300, seed=11)
        self.assertEqual(boot_nll, boot_nll_2)
        self.assertEqual(boot_nll["n_families"], 6)
        self.assertEqual(boot_nll["n_items"], len(split.test))
        self.assertGreater(boot_nll["gain"], 0.3)
        self.assertLessEqual(boot_nll["gain_ci_low"], boot_nll["gain"] + 1e-6)
        self.assertGreaterEqual(boot_nll["gain_ci_high"], boot_nll["gain"] - 1e-6)
        self.assertEqual(boot_nll["p_improved"], 1.0)

        boot_ece = paired_family_bootstrap(split.test, before_preds, after_preds, metric="ece", n_boot=50, seed=3)
        self.assertEqual(boot_ece["metric"], "ece")
        self.assertEqual(boot_ece["n_families"], 6)

        # End-to-end sealed test evaluation on a completed run
        def _scorer(items: Sequence[EvalItem], model_ref: str | None = None) -> dict[str, list[float]]:
            p = 0.88 if model_ref and model_ref != "baseline" else 0.58
            return {it.item_id: ([1.0 - p, p] if it.gold_index == 1 else [p, 1.0 - p]) for it in items}

        def _proposer(prompt: str, call_idx: int) -> dict[str, Any]:
            opts = [
                {"id": "false", "label": "false", "description": "No"},
                {"id": "true", "label": "true", "description": "Yes"},
            ]
            return {
                "actions": [
                    {
                        "op": "add",
                        "target": "",
                        "name": "s1",
                        "topic": "billing",
                        "rationale": "Improve billing",
                        "episodes": [
                            {
                                "state": "Unique sealed eval test positive case 101.",
                                "questions": [{"qid": "q", "kind": "noul", "instructions": "Ok?", "options": opts}],
                            },
                            {
                                "state": "Unique sealed eval test negative case 102.",
                                "questions": [{"qid": "q", "kind": "noul", "instructions": "Ok?", "options": opts}],
                            },
                        ],
                    }
                ]
            }

        def _jev(state: Any, questions: Sequence[DecisionQuestion]) -> DecisionTeacherResponse:
            p_true = 0.9 if "positive" in str(state) else 0.1
            return DecisionTeacherResponse(
                teacher_name="stub", model="stub", answers={"q": [1.0 - p_true, p_true]}, score_complete={"q": True}
            )

        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "sealed_run"
            run = run_autoresearch_loop(
                split,
                proposer=CallableSliceProposer(_proposer),
                answerer=JevSliceAnswerer(answer_fn=_jev, max_concurrency=1),
                trainer=CallableHerbTrainer(lambda slices, tag: f"m_{tag}"),
                scorer=CallableHerbScorer(_scorer),
                config=AutoresearchConfig(
                    max_steps=1,
                    tries=1,
                    max_proposals=1,
                    gate=GateConfig(primary_metric="soft_nll", min_gain=0.01, max_ece_regression=0.5, max_acc_regression=0.01),
                    out_dir=out_dir,
                ),
            )
            sealed = evaluate_sealed_test(run, split, CallableHerbScorer(_scorer), n_boot=200, seed=5)
            self.assertEqual(len(sealed["steps"]), 2)
            self.assertIsNone(sealed["steps"][0]["bootstrap_vs_baseline"])
            self.assertIsNotNone(sealed["steps"][1]["bootstrap_vs_baseline"])
            self.assertGreater(sealed["final_vs_baseline"]["gain"], 0.3)

            table_md = format_sealed_comparison_table(sealed)
            self.assertIn("| Step | Slices | Accuracy | Soft NLL | Brier | ECE | Paired soft_nll Gain (95% CI) |", table_md)
            self.assertIn("| baseline |", table_md)
            self.assertIn("[+", table_md)
            self.assertTrue((out_dir / "sealed_test.json").is_file())


# -----------------------------------------------------------------------------
# 8. HerbEndpointScorer & LocalTrainFromScratchTrainer
# -----------------------------------------------------------------------------


class TestEndpointScorerAndLocalTrainer(unittest.TestCase):
    def test_herb_endpoint_scorer_all_kinds_cache_and_malformed_errors(self) -> None:
        shared_state = "Customer ticket #500 requests urgent duplicate refund."
        it_noul = _make_noul_item("q_noul", "f1", "billing", shared_state, p_true=1.0)
        it_choice = _make_choice_item("q_choice", "f1", "billing", shared_state, gold_index=1)
        it_score_flat = _make_score_item("q_score_flat", "f1", "billing", shared_state, gold_index=2)
        it_score_bins = _make_score_item("q_score_bins", "f2", "billing", "Separate state for bins score.", gold_index=2)

        calls: list[dict[str, Any]] = []

        def _stub_post(
            url: str,
            headers: Mapping[str, str],
            payload: Mapping[str, Any],
            timeout_s: float,
        ) -> dict[str, Any]:
            calls.append({"url": url, "headers": dict(headers), "payload": dict(payload), "timeout_s": timeout_s})
            qs = payload["questions"]
            ans: dict[str, Any] = {}
            if "q_noul" in qs:
                ans["q_noul"] = {"type": "noul", "noul": 0.82}
            if "q_choice" in qs:
                ans["q_choice"] = {
                    "type": "choice",
                    "probabilities": {"approve": 0.1, "escalate": 0.8, "deny": 0.1},
                }
            if "q_score_flat" in qs:
                ans["q_score_flat"] = {"type": "score", "probabilities": {"0": 0.1, "1": 0.2, "2": 0.7}}
            if "q_score_bins" in qs:
                ans["q_score_bins"] = {
                    "type": "score",
                    "probabilities": {"bins": {"0": 0.05, "1": 0.15, "2": 0.80}},
                }
            return {"model": "herb-150m", "answers": ans}

        with tempfile.TemporaryDirectory() as tmp:
            cache = JsonDiskCache(Path(tmp) / "cache")
            scorer = HerbEndpointScorer(
                "https://herb.example.test/",
                api_token="secret-tok",
                orders=2,
                max_concurrency=1,
                cache=cache,
                http_post_fn=_stub_post,
            )
            preds = scorer.score([it_noul, it_choice, it_score_flat, it_score_bins])

            # Grouped into 2 state requests
            self.assertEqual(len(calls), 2)
            self.assertEqual(calls[0]["url"], "https://herb.example.test/v1/predict")
            self.assertEqual(calls[0]["headers"]["Authorization"], "Bearer secret-tok")
            self.assertEqual(calls[0]["payload"]["orders"], 2)

            self.assertAlmostEqual(preds["q_noul"][0], 0.18, places=6)
            self.assertAlmostEqual(preds["q_noul"][1], 0.82, places=6)
            self.assertAlmostEqual(preds["q_choice"][1], 0.80, places=6)
            self.assertAlmostEqual(preds["q_score_flat"][2], 0.70, places=6)
            self.assertAlmostEqual(preds["q_score_bins"][2], 0.80, places=6)

            # Second call hits disk cache (zero additional HTTP requests)
            preds_cached = scorer.score([it_noul, it_choice, it_score_flat, it_score_bins])
            self.assertEqual(len(calls), 2)
            self.assertEqual(preds_cached, preds)

        # Malformed responses raise ValueError
        bad_payloads = [
            {"no_answers": {}},
            {"answers": {}},  # missing item_id
            {"answers": {"q_noul": {"type": "noul", "noul": 1.5}}},  # out of range
            {"answers": {"q_noul": {"type": "noul", "noul": float("nan")}}},  # non-finite
        ]
        for bad in bad_payloads:
            bad_scorer = HerbEndpointScorer(
                "https://herb.example.test",
                max_concurrency=1,
                http_post_fn=lambda u, h, p, t, _b=bad: _b,
            )
            with self.assertRaises(ValueError):
                bad_scorer.score([it_noul])

        bad_choice_scorer = HerbEndpointScorer(
            "https://herb.example.test",
            max_concurrency=1,
            http_post_fn=lambda u, h, p, t: {"answers": {"q_choice": {"probabilities": {"approve": 0.5}}}},
        )
        with self.assertRaises(ValueError):
            bad_choice_scorer.score([it_choice])

    def test_local_train_from_scratch_trainer_command_assembly_and_exec_fn(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp) / "train_work"
            captured: dict[str, Any] = {}

            def _stub_exec(cmd: list[str], ckpt_out: Path) -> Path:
                captured["cmd"] = list(cmd)
                captured["ckpt_out"] = ckpt_out
                best = ckpt_out / "best_ema"
                best.mkdir(parents=True, exist_ok=True)
                return best

            trainer = LocalTrainFromScratchTrainer(
                base_backbone="ericlewis/herb-150m",
                work_dir=work,
                val_items=[_make_noul_item("v1", "fv1", "billing", "Val state")],
                replay_parquets=["/replay/core.parquet"],
                cal_parquet="/cal/cal.parquet",
                max_steps=250,
                encoder_lr=2e-5,
                head_lr=1.5e-4,
                llrd=0.68,
                eval_every=50,
                python_executable="/custom/python",
                exec_fn=_stub_exec,
            )

            cmd = trainer.build_command(["/data/slices.parquet"], "/data/val.parquet", "/out/ckpt")
            self.assertEqual(cmd[:3], ["/custom/python", "-m", "testforge.training.train_from_scratch"])
            self.assertIn("--backbone", cmd)
            self.assertIn("ericlewis/herb-150m", cmd)
            self.assertIn("/data/slices.parquet", cmd)
            self.assertIn("/replay/core.parquet", cmd)
            self.assertIn("--cal-parquet", cmd)
            self.assertIn("/cal/cal.parquet", cmd)
            self.assertIn("--llrd", cmd)
            self.assertIn("0.68", cmd)
            self.assertIn("--no-wandb", cmd)

            # Verify train() invokes exec_fn with assembled command (patching parquet writers since pyarrow is optional)
            dummy_slice = DataSlice(
                slice_id="s1@1.1",
                name="s1",
                topic="billing",
                rationale="Test",
                rows=[{"id": "r1"}],
            )
            fake_train_pq = str(work / "fake_train.parquet")
            fake_val_pq = work / "fake_val.parquet"
            with patch(
                "testforge.flywheel.autoresearch_data.export_slices_dataset",
                return_value={"jsonl_path": str(work / "fake.jsonl"), "parquet_path": fake_train_pq, "num_rows": 1},
            ), patch(
                "testforge.flywheel.autoresearch_data._export_eval_items_to_parquet",
                return_value=fake_val_pq,
            ):
                ckpt_ret = trainer.train([dummy_slice], step_tag="s1_a1_test")

            self.assertTrue(ckpt_ret.endswith("best_ema"))
            self.assertIn(fake_train_pq, captured["cmd"])
            self.assertIn(str(fake_val_pq), captured["cmd"])
            self.assertIn("--out-dir", captured["cmd"])


# -----------------------------------------------------------------------------
# 9. CLI smoke test
# -----------------------------------------------------------------------------


class TestAutoresearchCLI(unittest.TestCase):
    def test_cli_offline_demo_smoke(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "cli_out"
            env = dict(os.environ)
            env["PYTHONPATH"] = str(REPO_ROOT / "src")
            proc = subprocess.run(
                [
                    sys.executable,
                    "-W",
                    "error::ResourceWarning",
                    "-m",
                    "testforge.cli",
                    "flywheel",
                    "autoresearch",
                    "--herb-backend",
                    "offline-demo",
                    "--max-steps",
                    "2",
                    "--run-sealed-test",
                    "--out-dir",
                    str(out_dir),
                ],
                cwd=str(REPO_ROOT),
                env=env,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, f"CLI failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}")
            summary = json.loads(proc.stdout)
            self.assertGreaterEqual(summary["kept_steps"], 1)
            self.assertIn("sealed_test", summary)
            self.assertIsNotNone(summary["sealed_test"]["final_vs_baseline"])
            self.assertTrue((out_dir / "run_summary.json").is_file())
            self.assertTrue((out_dir / "report.md").is_file())
            self.assertTrue((out_dir / "sealed_test.json").is_file())
            self.assertTrue((out_dir / "accepted_slices.jsonl").is_file())


# -----------------------------------------------------------------------------
# 10. Standalone notebook verification (nbformat 4.5 + isolated execution)
# -----------------------------------------------------------------------------


class TestStandaloneNotebook(unittest.TestCase):
    def test_notebook_valid_nbformat_4_5_and_standalone_execution(self) -> None:
        self.assertTrue(NOTEBOOK_PATH.is_file(), f"Missing notebook: {NOTEBOOK_PATH}")
        with NOTEBOOK_PATH.open("r", encoding="utf-8") as fh:
            nb = json.load(fh)

        self.assertEqual(nb.get("nbformat"), 4)
        self.assertGreaterEqual(int(nb.get("nbformat_minor", 0)), 5)
        cells = nb.get("cells")
        self.assertIsInstance(cells, list)
        self.assertGreaterEqual(len(cells), 6)

        code_cells = [c for c in cells if c.get("cell_type") == "code"]
        self.assertGreaterEqual(len(code_cells), 4)
        for idx, cell in enumerate(cells):
            self.assertIn("cell_type", cell, f"Cell {idx} missing cell_type")
            self.assertIn("source", cell, f"Cell {idx} missing source")
            self.assertIn("metadata", cell, f"Cell {idx} missing metadata")
            if cell["cell_type"] == "code":
                self.assertIn("outputs", cell, f"Code cell {idx} missing outputs")

        # Execute every code cell in an isolated temp directory with testforge blocked & scrubbed from sys.path
        runner_code = """
import json
import sys
from pathlib import Path

repo_root = Path(sys.argv[2]).resolve()
repo_src = (repo_root / "src").resolve()
def _keep_path(p: str) -> bool:
    if not p:
        return False
    rp = Path(p).resolve()
    if rp == repo_root or rp == repo_src:
        return False
    return True

sys.path = [p for p in sys.path if _keep_path(p)]

class _BlockTestForge:
    def find_spec(self, fullname, path, target=None):
        if fullname == "testforge" or fullname.startswith("testforge."):
            raise ImportError(f"Blocked non-standalone import: {fullname}")
        return None

sys.meta_path.insert(0, _BlockTestForge())

with open(sys.argv[1], "r", encoding="utf-8") as fh:
    nb = json.load(fh)

ns = {"__name__": "__main__"}
executed = 0
for idx, cell in enumerate(nb["cells"]):
    if cell.get("cell_type") != "code":
        continue
    raw_src = "".join(cell.get("source", []))
    lines = [ln for ln in raw_src.splitlines() if not ln.lstrip().startswith(("%", "!"))]
    src = "\\n".join(lines).strip()
    if not src:
        continue
    exec(compile(src, f"notebook_cell_{idx}", "exec"), ns)
    executed += 1

assert executed >= 5, f"Expected >= 5 executed code cells, got {executed}"
assert not any(k == "testforge" or k.startswith("testforge.") for k in sys.modules), "testforge was imported!"
print(json.dumps({"executed_code_cells": executed, "standalone_ok": True}))
"""
        with tempfile.TemporaryDirectory() as tmp:
            env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
            proc = subprocess.run(
                [
                    sys.executable,
                    "-W",
                    "error::ResourceWarning",
                    "-c",
                    runner_code,
                    str(NOTEBOOK_PATH),
                    str(REPO_ROOT),
                ],
                cwd=tmp,
                env=env,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(
                proc.returncode,
                0,
                f"Standalone notebook execution failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}",
            )
            last_line = [ln for ln in proc.stdout.splitlines() if ln.strip()][-1]
            result = json.loads(last_line)
            self.assertTrue(result["standalone_ok"])
            self.assertGreaterEqual(result["executed_code_cells"], 5)


class TestOpenAICompatibleChatProposer(unittest.TestCase):
    def test_structured_output_and_fallback_extraction(self) -> None:
        from testforge.flywheel.autoresearch_data import JsonDiskCache, OpenAICompatibleChatProposer

        calls: list[dict] = []

        def fake_post(url: str, headers: dict, payload: dict, timeout_s: float) -> dict:
            calls.append({"url": url, "has_rf": "response_format" in payload})
            if "response_format" in payload:
                return {"error": {"type": "structured_output_failed", "message": "fallback test"}}
            return {
                "choices": [
                    {
                        "message": {
                            "content": 'Here is the JSON:\n```json\n{"actions": [{"op": "add", "target": "", "name": "spark_slice", "topic": "arts", "rationale": "r", "episodes": []}]}\n```'
                        }
                    }
                ],
                "usage": {"prompt_tokens": 10, "completion_tokens": 20},
            }

        with tempfile.TemporaryDirectory() as tmp:
            cache = JsonDiskCache(Path(tmp) / "cache")
            with OpenAICompatibleChatProposer(
                model="edge0-120b-fp4",
                base_url="http://127.0.0.1:18094/v1",
                use_json_schema=True,
                cache=cache,
                http_post_fn=fake_post,
            ) as prop:
                out1 = prop.propose("test prompt", max_actions=3)
                out2 = prop.propose("test prompt", max_actions=3)
            self.assertEqual(len(calls), 2)
            self.assertTrue(calls[0]["has_rf"])
            self.assertFalse(calls[1]["has_rf"])
            self.assertEqual(calls[0]["url"], "http://127.0.0.1:18094/v1/chat/completions")
            self.assertEqual(out1["actions"][0]["name"], "spark_slice")
            self.assertEqual(out1, out2)


class TestOpenAIRealtimeResponsesProposer(unittest.TestCase):
    def test_persistent_ws_chaining_cache_and_error_handling(self) -> None:
        import types
        from testforge.flywheel.autoresearch_data import JsonDiskCache, OpenAIRealtimeResponsesProposer

        created_calls: list[dict] = []
        closed_flags: list[str] = []

        class _FakeConn:
            def __init__(self, script: list[list[object]]) -> None:
                self._script = list(script)
                self._cur_events: list[object] = []
                self.response = types.SimpleNamespace(create=self._create)

            def _create(self, **kwargs: object) -> None:
                created_calls.append(dict(kwargs))
                self._cur_events = list(self._script.pop(0))

            def __iter__(self):
                return iter(self._cur_events)

            def __enter__(self):
                return self

            def __exit__(self, *args):
                closed_flags.append("conn_closed")

        def _ev(etype: str, **kw: object):
            return types.SimpleNamespace(type=etype, to_json=lambda: json.dumps({"type": etype}), **kw)

        resp1_json = json.dumps(
            {"actions": [{"op": "add", "target": "", "name": "s1", "topic": "arts", "rationale": "r1", "episodes": []}]}
        )
        resp2_json = json.dumps(
            {"actions": [{"op": "add", "target": "", "name": "s2", "topic": "nli", "rationale": "r2", "episodes": []}]}
        )
        conn = _FakeConn(
            [
                [
                    _ev("response.output_text.delta", delta=resp1_json[:20]),
                    _ev("response.output_text.delta", delta=resp1_json[20:]),
                    _ev("response.completed", response=types.SimpleNamespace(id="resp_1", usage=types.SimpleNamespace(input_tokens=10, output_tokens=20))),
                ],
                [
                    _ev("response.output_text.delta", delta=resp2_json),
                    _ev("response.completed", response=types.SimpleNamespace(id="resp_2", usage=types.SimpleNamespace(input_tokens=12, output_tokens=25))),
                ],
            ]
        )
        fake_client = types.SimpleNamespace(responses=types.SimpleNamespace(connect=lambda: conn))

        with tempfile.TemporaryDirectory() as tmp:
            cache = JsonDiskCache(Path(tmp) / "ws_cache")
            with OpenAIRealtimeResponsesProposer(
                model="gpt-6.2-sol",
                service_tier="ultrafast",
                store=False,
                cache=cache,
                client=fake_client,
            ) as prop:
                out1 = prop.propose("prompt 1", max_actions=3)
                out2 = prop.propose("prompt 2", max_actions=3)
            self.assertEqual(len(created_calls), 2)
            self.assertEqual(created_calls[0]["model"], "gpt-6.2-sol")
            self.assertEqual(created_calls[0]["service_tier"], "ultrafast")
            self.assertIs(created_calls[0]["store"], False)
            self.assertIsNone(created_calls[0]["previous_response_id"])
            self.assertEqual(created_calls[1]["previous_response_id"], "resp_1")
            self.assertEqual(out1["actions"][0]["name"], "s1")
            self.assertEqual(out2["actions"][0]["name"], "s2")
            self.assertEqual(out2["response_id"], "resp_2")
            self.assertEqual(closed_flags, ["conn_closed"])

            # Verify cache replay without hitting connection
            with OpenAIRealtimeResponsesProposer(
                model="gpt-6.2-sol",
                service_tier="ultrafast",
                store=False,
                cache=cache,
                client=fake_client,
            ) as prop_cached:
                out1_cached = prop_cached.propose("prompt 1", max_actions=3)
                self.assertEqual(out1_cached["actions"][0]["name"], "s1")
                self.assertEqual(prop_cached.previous_response_id, "resp_1")
            self.assertEqual(len(created_calls), 2)

            # Error event and premature close
            err_conn = _FakeConn([[_ev("response.failed")], []])
            err_client = types.SimpleNamespace(responses=types.SimpleNamespace(connect=lambda: err_conn))
            with OpenAIRealtimeResponsesProposer(client=err_client) as prop_err:
                with self.assertRaises(RuntimeError):
                    prop_err.propose("bad 1")
                with self.assertRaises(RuntimeError):
                    prop_err.propose("bad 2")

    def test_v2_json_string_state_renders_identically_to_lean_start(self) -> None:
        from testforge.core.rendering import render_state_lean_start

        raw_obj = {"ticket": "T-42", "status": "escalated", "notes": ["missing signature", "urgent"]}
        json_str = json.dumps(raw_obj, ensure_ascii=False)
        row = {
            "id": "r_json_str",
            "state": json_str,
            "questions": {"q1": {"type": "noul", "instructions": "Is ticket escalated?"}},
            "gold": {"q1": {"type": "noul", "noul": 0.9}},
        }
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "eval.jsonl"
            p.write_text(json.dumps(row) + "\n", encoding="utf-8")
            items, q_cnt = load_eval_items(p)
        self.assertEqual(q_cnt, 0)
        self.assertEqual(len(items), 1)
        self.assertEqual(items[0].state_text, render_state_lean_start(json_str))
        self.assertEqual(items[0].state_text, render_state_lean_start(raw_obj))

    def test_v2_jev_triage_quality_gate_herb_prefilter_and_strategy(self) -> None:
        from testforge.flywheel.autoresearch_data import (
            JevFailureTriager,
            JevStrategySelector,
            rank_and_filter_slices_with_herb,
        )

        split = _make_synthetic_split()
        # Baseline predictions that miss badly on billing items
        preds = {}
        for it in split.read:
            k = len(it.question.options)
            if it.topic == "billing":
                wrong = (it.gold_index + 1) % k
                v = [0.05 / max(1, k - 1)] * k
                v[wrong] = 0.95
            else:
                v = [0.05 / max(1, k - 1)] * k
                v[it.gold_index] = 0.95
            preds[it.item_id] = v

        def _triage_fn(state: Any, qs: Sequence[DecisionQuestion]) -> DecisionTeacherResponse:
            ans = {}
            comp = {}
            for q in qs:
                if q.qid == "failure_pattern":
                    vec = [0.05] * len(q.options)
                    vec[0] = 0.70  # negation_or_exclusion
                    ans[q.qid] = vec
                elif q.qid == "gold_unambiguous":
                    ans[q.qid] = [0.1, 0.9]
                else:
                    ans[q.qid] = [0.15, 0.85]
                comp[q.qid] = True
            return DecisionTeacherResponse(teacher_name="stub", model="jev-stub", answers=ans, score_complete=comp)

        triager = JevFailureTriager(answer_fn=_triage_fn, max_concurrency=2, top_k=6)
        tri = triager.triage_misses(split.read, preds)
        self.assertEqual(tri["n_triaged"], 6)
        self.assertEqual(tri["failure_modes"][0]["failure_mode"], "negation_or_exclusion")
        self.assertIn("billing", tri["failure_modes"][0]["top_topics"])

        # Quality gate bundled meta-questions: low-quality episode dropped, zero __jev_meta_* leaked
        def _qgate_fn(state: Any, qs: Sequence[DecisionQuestion]) -> DecisionTeacherResponse:
            s_low = str(state).lower()
            ans, comp = {}, {}
            for q in qs:
                if q.qid == "__jev_meta_self_contained":
                    ans[q.qid] = [0.85, 0.15] if "vague" in s_low else [0.05, 0.95]
                elif q.qid == "__jev_meta_nontrivial":
                    ans[q.qid] = [0.1, 0.9]
                elif q.qid == "__jev_meta_contrast":
                    ans[q.qid] = [0.05, 0.15, 0.80]
                elif q.kind == "noul":
                    ans[q.qid] = [0.1, 0.9] if "active" in s_low else [0.9, 0.1]
                else:
                    ans[q.qid] = [0.8, 0.2]
                comp[q.qid] = True
            return DecisionTeacherResponse(teacher_name="stub", model="jev-stub", answers=ans, score_complete=comp)

        fw = build_eval_firewall(split)
        answ = JevSliceAnswerer(answer_fn=_qgate_fn, enable_quality_gate=True, min_self_contained=0.6, max_concurrency=2)
        cand = {
            "id": "qg@1",
            "name": "qg_slice",
            "topic": "billing",
            "rationale": "Test quality gate",
            "episodes": [
                {
                    "state": "Vague unclear partial snippet without facts.",
                    "questions": [{"qid": "q1", "kind": "noul", "instructions": "Active?", "options": []}],
                },
                {
                    "state": "Clear ledger alpha-991 confirms active subscription status.",
                    "questions": [{"qid": "q1", "kind": "noul", "instructions": "Active?", "options": []}],
                },
                {
                    "state": "Clear ledger beta-992 confirms cancelled subscription status.",
                    "questions": [{"qid": "q1", "kind": "noul", "instructions": "Active?", "options": []}],
                },
            ],
        }
        ds, st = answ.answer_candidate(cand, fw)
        self.assertIsNotNone(ds)
        assert ds is not None
        self.assertEqual(st["quality_dropped"], 1)
        self.assertEqual(len(ds.rows), 2)
        for row in ds.rows:
            self.assertNotIn("__jev_meta_", row["questions"])
            self.assertNotIn("__jev_meta_", row["gold"])

        # Herb prefilter keeps high-KL slice and drops easy slice
        easy_slice = DataSlice(slice_id="easy", name="easy", topic="billing", rationale="easy", rows=[ds.rows[0]], stats={})
        hard_slice = DataSlice(slice_id="hard", name="hard", topic="billing", rationale="hard", rows=[ds.rows[1]], stats={})

        def _herb_stub(items: Sequence[EvalItem], model_ref: str | None = None) -> dict[str, list[float]]:
            out = {}
            for it in items:
                if "alpha-991" in it.state_text:
                    out[it.item_id] = [0.1, 0.9]  # matches Jev -> KL ~ 0
                else:
                    out[it.item_id] = [0.1, 0.9]  # disagrees with Jev [0.9, 0.1] -> high KL!
            return out

        kept_slices, pf = rank_and_filter_slices_with_herb(
            [easy_slice, hard_slice], CallableHerbScorer(_herb_stub), "base", min_mean_kl=0.1
        )
        self.assertEqual([s.name for s in kept_slices], ["hard"])
        self.assertEqual(pf["slices_kept"], 1)

        # JevStrategySelector deterministic truth table
        def _strat_fn(state: Any, qs: Sequence[DecisionQuestion]) -> DecisionTeacherResponse:
            return DecisionTeacherResponse(
                teacher_name="stub",
                model="jev-stub",
                answers={"slices_repetitive": [0.1, 0.9], "mismatch_cause": [0.05, 0.05, 0.80, 0.05, 0.05]},
                score_complete={"slices_repetitive": True, "mismatch_cause": True},
            )

        sel = JevStrategySelector(answer_fn=_strat_fn)
        directive = sel.select(["- s1 (rejected)"], mean_herb_jev_kl=0.25)
        self.assertEqual(directive.action, "increase_episode_diversity")

    def test_v2_ws_delta_turns_parallel_proposer_and_batch_api(self) -> None:
        import types
        from testforge.flywheel.autoresearch_data import (
            OpenAIBatchSliceGenerator,
            OpenAIRealtimeResponsesProposer,
            ParallelOpenAISliceProposer,
        )

        # 1. Verify delta_prompt + luna omitting service_tier + telemetry
        sent_kwargs: list[dict[str, Any]] = []

        def _ev(etype: str, **kw: Any) -> Any:
            return types.SimpleNamespace(type=etype, **kw)

        class _Conn:
            def __init__(self, seqs: list[list[Any]]) -> None:
                self._seqs = list(seqs)
                self._idx = 0
                self.response = types.SimpleNamespace(create=lambda **kw: sent_kwargs.append(kw))

            def __enter__(self) -> "_Conn":
                return self

            def __exit__(self, *args: Any) -> None:
                return None

            def __iter__(self) -> Any:
                seq = self._seqs[self._idx]
                self._idx += 1
                return iter(seq)

        r_json = json.dumps({"actions": [{"op": "add", "target": "", "name": "d1", "topic": "t", "rationale": "r", "episodes": []}]})
        usage_ns = types.SimpleNamespace(
            input_tokens=100,
            output_tokens=40,
            input_tokens_details=types.SimpleNamespace(cached_tokens=80),
            output_tokens_details=types.SimpleNamespace(reasoning_tokens=5),
        )
        conn = _Conn(
            [
                [_ev("response.output_text.delta", delta=r_json), _ev("response.completed", response=types.SimpleNamespace(id="r1", service_tier="fast", usage=usage_ns))],
                [_ev("response.output_text.delta", delta=r_json), _ev("response.completed", response=types.SimpleNamespace(id="r2", service_tier="fast", usage=usage_ns))],
            ]
        )
        fake_client = types.SimpleNamespace(responses=types.SimpleNamespace(connect=lambda: conn))
        with OpenAIRealtimeResponsesProposer(
            model="gpt-6-luna",
            service_tier=None,
            reasoning_effort="none",
            text_verbosity="low",
            client=fake_client,
        ) as prop:
            o1 = prop.propose("FULL PROMPT 1", max_actions=2)
            o2 = prop.propose("FULL PROMPT 2", max_actions=2, delta_prompt="DELTA ONLY")
        self.assertNotIn("service_tier", sent_kwargs[0])
        self.assertEqual(sent_kwargs[0]["reasoning"], {"effort": "none"})
        self.assertEqual(sent_kwargs[0]["input"], "FULL PROMPT 1")
        self.assertEqual(sent_kwargs[1]["previous_response_id"], "r1")
        self.assertEqual(sent_kwargs[1]["input"], "DELTA ONLY")
        self.assertEqual(o2["usage"]["cached_tokens"], 80)
        self.assertEqual(o2["usage"]["reasoning_tokens"], 5)
        self.assertTrue(o2["latency"]["delta_turn"])
        self.assertIsNotNone(o1["latency"]["ttft_ms"])

        # 2. ParallelOpenAISliceProposer fan-out
        def _mk_worker_client() -> Any:
            c_one = _Conn(
                [[_ev("response.output_text.delta", delta=r_json), _ev("response.completed", response=types.SimpleNamespace(id="rp", service_tier="fast", usage=usage_ns))]]
            )
            return types.SimpleNamespace(responses=types.SimpleNamespace(connect=lambda: c_one))

        p_prop = ParallelOpenAISliceProposer(
            model="gpt-6-luna",
            service_tier=None,
            reasoning_effort="none",
            max_workers=2,
            client_factory=_mk_worker_client,
        )
        p_out = p_prop.propose(
            "Read-split examples:\nRAW_SENSITIVE_EVAL_SNIPPET_XYZ\n\nCurrent Herb-150M scoreboard:\n  step 0: acc=0.80",
            call_idx=1,
            max_actions=2,
            triage_result={"failure_modes": [{"failure_mode": "negation_or_exclusion", "description": "neg", "top_topics": ["billing"]}]},
        )
        self.assertEqual(len(p_out["actions"]), 2)
        self.assertEqual(p_out["usage"]["output_tokens"], 80)

        # Verify raw eval snippets are NOT leaked into worker prompts and partial worker failure degrades gracefully
        worker_inputs: list[str] = []
        worker_counter = {"n": 0}

        def _mk_partial_fail_client() -> Any:
            worker_counter["n"] += 1
            idx = worker_counter["n"]

            class _PartialConn:
                def __init__(self) -> None:
                    self.response = types.SimpleNamespace(create=lambda **kw: worker_inputs.append(str(kw.get("input", ""))))

                def __enter__(self) -> "_PartialConn":
                    return self

                def __exit__(self, *args: Any) -> None:
                    return None

                def __iter__(self) -> Any:
                    if idx == 1:
                        return iter([_ev("error", to_json=lambda: '{"code":"invalid_prompt"}')])
                    return iter([_ev("response.output_text.delta", delta=r_json), _ev("response.completed", response=types.SimpleNamespace(id="rp2", service_tier="fast", usage=usage_ns))])

            return types.SimpleNamespace(responses=types.SimpleNamespace(connect=lambda: _PartialConn()))

        p_partial = ParallelOpenAISliceProposer(
            model="gpt-6-luna", service_tier=None, reasoning_effort="none", max_workers=1, client_factory=_mk_partial_fail_client
        )
        part_out = p_partial.propose(
            "Read-split examples:\nRAW_SENSITIVE_EVAL_SNIPPET_XYZ\n\nCurrent Herb-150M scoreboard:\n  step 0: acc=0.80",
            call_idx=1,
            max_actions=2,
            triage_result={"failure_modes": [{"failure_mode": "negation_or_exclusion", "description": "neg", "top_topics": ["billing"]}]},
        )
        self.assertEqual(len(part_out["actions"]), 1)
        self.assertEqual(len(part_out["worker_errors"]), 1)
        for wi in worker_inputs:
            self.assertNotIn("RAW_SENSITIVE_EVAL_SNIPPET_XYZ", wi)

        # 3. OpenAIBatchSliceGenerator JSONL + out-of-order custom_id + expired error parsing
        with tempfile.TemporaryDirectory() as tmp:
            jpath = OpenAIBatchSliceGenerator.build_batch_jsonl(
                [
                    {"custom_id": "req-1", "prompt": "Generate slice 1"},
                    {"custom_id": "req-2", "prompt": "Generate slice 2"},
                ],
                Path(tmp) / "batch.jsonl",
                model="gpt-6-luna",
                reasoning_effort="none",
            )
            lines = [json.loads(l) for l in jpath.read_text(encoding="utf-8").splitlines()]
            self.assertEqual(len(lines), 2)
            self.assertEqual(lines[0]["url"], "/v1/responses")
            self.assertEqual(lines[0]["body"]["reasoning"], {"effort": "none"})

            out_jsonl = "\n".join(
                [
                    json.dumps(
                        {
                            "custom_id": "req-2",
                            "response": {
                                "status_code": 200,
                                "body": {
                                    "output": [{"type": "message", "content": [{"type": "output_text", "text": r_json}]}]
                                },
                            },
                            "error": None,
                        }
                    ),
                    json.dumps({"custom_id": "req-1", "response": None, "error": {"code": "batch_expired"}}),
                ]
            )
            fake_batch_client = types.SimpleNamespace(
                files=types.SimpleNamespace(
                    create=lambda **kw: types.SimpleNamespace(id="file_in_1"),
                    content=lambda fid: types.SimpleNamespace(text=out_jsonl),
                ),
                batches=types.SimpleNamespace(
                    create=lambda **kw: types.SimpleNamespace(id="batch_1", status="validating"),
                    retrieve=lambda bid: types.SimpleNamespace(
                        id=bid,
                        status="completed",
                        output_file_id="file_out_1",
                        error_file_id=None,
                        request_counts=types.SimpleNamespace(total=2, completed=1, failed=1),
                    ),
                    cancel=lambda bid: types.SimpleNamespace(id=bid, status="cancelling"),
                    list=lambda limit=10: types.SimpleNamespace(data=[types.SimpleNamespace(id="batch_1", status="completed", output_file_id="file_out_1")]),
                ),
            )
            with OpenAIBatchSliceGenerator(client=fake_batch_client) as bg:
                sub = bg.submit_batch(jpath, metadata={"run": "test"})
                self.assertEqual(sub["batch_id"], "batch_1")
                collected = bg.wait_and_collect("batch_1", poll_interval_s=0.01)
                self.assertIn("req-2", collected["actions_by_id"])
                self.assertEqual(len(collected["errors"]), 1)
                self.assertEqual(bg.cancel_batch("batch_1")["status"], "cancelling")
                self.assertEqual(len(bg.list_batches(limit=5)), 1)


if __name__ == "__main__":
    unittest.main()
