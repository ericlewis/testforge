"""Unit tests for scripts/grade_v115_candidate.py."""

from __future__ import annotations

import importlib.util
import json
import math
import random
import sys
from pathlib import Path
from typing import Any, Mapping, Sequence

import pytest


REPO_ROOT = Path(__file__).resolve().parent.parent
SCRIPT_PATH = REPO_ROOT / "scripts" / "grade_v115_candidate.py"


def _load_grader_module():
    spec = importlib.util.spec_from_file_location("grade_v115_candidate", SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["grade_v115_candidate"] = mod
    spec.loader.exec_module(mod)
    return mod


grader = _load_grader_module()


# ---------------------------------------------------------------------------
# Mock Model Fixtures
# ---------------------------------------------------------------------------


class MockHerbModel:
    """Deterministic mock implementing `decide_batch` and `predict` with exact Herb schemas."""

    def __init__(
        self,
        *,
        decide_fn=None,
        ex418_probs: Mapping[str, float] | None = None,
    ):
        self.decide_fn = decide_fn
        self.ex418_probs = dict(
            ex418_probs
            or {
                "unpaid": 0.04,
                "paid": 0.96,
                "not_paid": 0.05,
                "outstanding": 0.06,
            }
        )
        self.decide_batch_calls: list[dict[str, Any]] = []
        self.predict_calls: list[dict[str, Any]] = []

    def decide_batch(
        self,
        requests: Sequence[Mapping[str, Any]],
        *,
        orders: int = 1,
        batch_size: int = 64,
        calibrate: bool = True,
    ) -> list[dict[str, Any]]:
        self.decide_batch_calls.append(
            {
                "n": len(requests),
                "orders": orders,
                "batch_size": batch_size,
                "calibrate": calibrate,
                "first_req": dict(requests[0]) if requests else None,
            }
        )
        outs: list[dict[str, Any]] = []
        for idx, req in enumerate(requests):
            assert set(req.keys()) == {"state", "question", "options", "kind"}
            if self.decide_fn is not None:
                outs.append(self.decide_fn(req, idx, orders, calibrate))
            elif req["kind"] == "noul":
                outs.append({"noul": 0.9, "probabilities": {"false": 0.1, "true": 0.9}})
            else:
                opts = req["options"]
                keys = [str(i) for i in range(len(opts))] if isinstance(opts, list) else list(opts.keys())
                p = 1.0 / len(keys)
                outs.append({"probabilities": {k: p for k in keys}})
        return outs

    def predict(
        self,
        state: Any,
        questions: Mapping[str, Any],
        *,
        orders: int = 1,
        calibrate: bool = True,
    ) -> dict[str, Any]:
        self.predict_calls.append({"state": state, "questions": dict(questions), "orders": orders, "calibrate": calibrate})
        answers = {}
        for qk in questions:
            p_true = float(self.ex418_probs.get(qk, 0.5))
            if not calibrate:
                p_true = min(1.0, max(0.0, p_true + 0.01))
            answers[qk] = {"noul": p_true, "probabilities": {"false": 1.0 - p_true, "true": p_true}}
        return {"answers": answers}


class DecideBatchOnlyMockModel:
    """Mock exposing ONLY `decide_batch` (verifying `evaluate_ex418_suite` fallback path)."""

    def __init__(self, probs_by_question: Mapping[str, float]):
        self.probs_by_question = dict(probs_by_question)

    def decide_batch(self, requests, *, orders=1, batch_size=64, calibrate=True):
        outs = []
        for req in requests:
            p = float(self.probs_by_question[req["question"]])
            outs.append({"noul": p, "probabilities": {"false": 1.0 - p, "true": p}})
        return outs


# ---------------------------------------------------------------------------
# 1. JSONL / Record Parsing & Flat-Dict Schema Tests
# ---------------------------------------------------------------------------


def test_parse_record_choice_noul_and_score():
    choice_rec = {
        "id": "rt_f0000_target_choice",
        "workflow": "repair_triage",
        "family_id": "fam_000",
        "variant": "target_passed",
        "state": '{"technician_notes": "Customer original passed."}',
        "questions": json.dumps(
            {
                "q": {
                    "type": "choice",
                    "instructions": "Which device passed?",
                    "criteria": {
                        "customer_unit": "Original unit",
                        "loaner": "Loaner unit",
                        "other": "Third device",
                        "unresolved": "Ambiguous",
                    },
                }
            }
        ),
        "gold": json.dumps(
            {
                "q": {
                    "type": "choice",
                    "choice": "customer_unit",
                    "probabilities": {
                        "customer_unit": 1.0,
                        "loaner": 0.0,
                        "other": 0.0,
                        "unresolved": 0.0,
                    },
                }
            }
        ),
    }
    rows = grader.parse_record_to_rows(choice_rec)
    assert len(rows) == 1
    r = rows[0]
    assert r.row_id == "rt_f0000_target_choice"
    assert r.workflow == "repair_triage"
    assert r.family_id == "fam_000"
    assert r.variant == "target_passed"
    assert r.kind == "choice"
    assert r.gold_label == "customer_unit"
    assert r.option_keys == ("customer_unit", "loaner", "other", "unresolved")
    assert r.gold_probs == (1.0, 0.0, 0.0, 0.0)

    req = grader.to_decide_batch_request(r)
    assert req == {
        "state": choice_rec["state"],
        "question": "Which device passed?",
        "options": {
            "customer_unit": "Original unit",
            "loaner": "Loaner unit",
            "other": "Third device",
            "unresolved": "Ambiguous",
        },
        "kind": "choice",
    }

    noul_rec = {
        "id": "rt_f0000_distractor_noul",
        "workflow": "repair_triage",
        "family_id": "fam_000",
        "variant": "distractor_passed",
        "state": "Loaner passed.",
        "questions": json.dumps(
            {
                "q": {
                    "type": "noul",
                    "instructions": "Did the customer's original unit pass?",
                    "criteria": {"true": "Original passed", "false": "Not verified"},
                }
            }
        ),
        "gold": json.dumps({"q": {"type": "noul", "noul": 0.0, "probabilities": {"false": 1.0, "true": 0.0}}}),
    }
    noul_rows = grader.parse_record_to_rows(noul_rec)
    assert len(noul_rows) == 1
    nr = noul_rows[0]
    assert nr.kind == "noul"
    assert nr.option_keys == ("false", "true")
    assert nr.gold_probs == (1.0, 0.0)
    assert nr.gold_label == "false"

    score_rec = {
        "id": "v11_score_0",
        "workflow": "wave11_tsj_score",
        "state": "Item A",
        "questions": json.dumps(
            {
                "count-3": {
                    "type": "score",
                    "instructions": "How many match?",
                    "criteria": ["0", "1", "2", "3"],
                }
            }
        ),
        "gold": json.dumps({"count-3": {"probabilities": {"0": 0.0, "1": 0.0, "2": 1.0, "3": 0.0}}}),
    }
    s_rows = grader.parse_record_to_rows(score_rec)
    assert len(s_rows) == 1
    assert s_rows[0].qid == "count-3"
    assert s_rows[0].kind == "score"
    assert s_rows[0].option_keys == ("0", "1", "2", "3")
    assert s_rows[0].gold_label == "2"


def test_load_jsonl_rows_roundtrip(tmp_path: Path):
    p = tmp_path / "sample.jsonl"
    recs = [
        {
            "id": "r1",
            "workflow": "other_sink_demo01_sealed",
            "state": '{"ticket": {"message": "Charged twice"}}',
            "questions": json.dumps(
                {
                    "q": {
                        "type": "choice",
                        "instructions": "Which team?",
                        "criteria": {"billing": "Billing", "technical": "Tech", "other": "Other"},
                    }
                }
            ),
            "gold": json.dumps(
                {
                    "q": {
                        "type": "choice",
                        "choice": "billing",
                        "probabilities": {"billing": 1.0, "technical": 0.0, "other": 0.0},
                    }
                }
            ),
        },
        {
            "id": "r2",
            "workflow": "other_sink_demo01_sealed",
            "state": '{"ticket": {"message": "Fix the thing"}}',
            "questions": json.dumps(
                {
                    "q": {
                        "type": "choice",
                        "instructions": "Which team?",
                        "criteria": {"billing": "Billing", "technical": "Tech", "other": "Other"},
                    }
                }
            ),
            "gold": json.dumps(
                {
                    "q": {
                        "type": "choice",
                        "choice": "other",
                        "probabilities": {"billing": 0.0, "technical": 0.0, "other": 1.0},
                    }
                }
            ),
        },
    ]
    p.write_text("\n".join(json.dumps(r) for r in recs) + "\n", encoding="utf-8")
    loaded = grader.load_jsonl_rows(p)
    assert len(loaded) == 2
    assert [r.gold_label for r in loaded] == ["billing", "other"]


def test_real_entity_other_sealed_jsonl_schema_if_mounted():
    sealed = Path(grader.DEFAULT_ENTITY_OTHER_SEALED).expanduser()
    if not sealed.exists():
        pytest.skip("bucket not mounted in this environment")
    rows = grader.load_jsonl_rows(sealed)
    assert len(rows) == 502
    by_wf = {}
    for r in rows:
        by_wf.setdefault(r.workflow, []).append(r)
    assert len(by_wf["repair_triage"]) == 240
    assert len(by_wf["invoice_matching"]) == 240
    assert len(by_wf["other_sink_demo01_sealed"]) == 22

    # Perfect predictions should give 30/30 decisive pairs per paired workflow and 0% other FP
    for wf in ("repair_triage", "invoice_matching"):
        wf_rows = by_wf[wf]
        dp = grader.compute_decisive_pair_metrics(wf_rows, [list(r.gold_probs) for r in wf_rows], kind="choice")
        assert dp["decisive_pairs_total"] == 30
        assert dp["decisive_pair_rate"] == 1.0


# ---------------------------------------------------------------------------
# 2. Scoring Math, "other" FP Rate & Decisive-Pair Grouping Tests
# ---------------------------------------------------------------------------


def _make_choice_row(
    row_id: str,
    *,
    workflow: str = "repair_triage",
    family_id: str | None = "f0",
    variant: str | None = "target_passed",
    option_keys: Sequence[str] = ("customer_unit", "loaner", "other", "unresolved"),
    gold_label: str = "customer_unit",
    kind: str = "choice",
):
    gold_probs = tuple(1.0 if k == gold_label else 0.0 for k in option_keys)
    return grader.ParsedQuestionRow(
        row_id=row_id,
        workflow=workflow,
        family_id=family_id,
        variant=variant,
        eval_split=None,
        qid="q",
        kind=kind,
        state=f"state:{row_id}",
        question="Which?",
        options={k: k for k in option_keys},
        option_keys=tuple(option_keys),
        gold_probs=gold_probs,
        gold_label=gold_label,
    )


def test_score_row_predictions_nll_brier_and_other_fp_rate():
    rows = [
        # Eligible for other FP (gold != "other"): predicted "billing" (correct)
        _make_choice_row("d1", workflow="other_sink_demo01_sealed", family_id=None, variant=None, option_keys=("billing", "tech", "other"), gold_label="billing"),
        # Eligible for other FP (gold != "other"): predicted "other" -> FALSE POSITIVE!
        _make_choice_row("d2", workflow="other_sink_demo01_sealed", family_id=None, variant=None, option_keys=("billing", "tech", "other"), gold_label="tech"),
        # Eligible for other FP (gold != "other"): predicted "billing" (wrong, but NOT "other")
        _make_choice_row("d3", workflow="other_sink_demo01_sealed", family_id=None, variant=None, option_keys=("billing", "tech", "other"), gold_label="tech"),
        # NOT eligible for other FP (gold == "other"): predicted "other" -> true positive
        _make_choice_row("d4", workflow="other_sink_demo01_sealed", family_id=None, variant=None, option_keys=("billing", "tech", "other"), gold_label="other"),
        # NOT eligible (no "other" option at all)
        _make_choice_row("im1", workflow="invoice_matching", family_id="im_0", variant="target_passed", option_keys=("billed_po", "different_po"), gold_label="billed_po"),
    ]
    preds = [
        [0.8, 0.1, 0.1],  # correct (billing)
        [0.1, 0.2, 0.7],  # wrong -> other FP
        [0.6, 0.3, 0.1],  # wrong -> billing (not other FP)
        [0.05, 0.05, 0.9],  # correct (other)
        [0.9, 0.1],  # correct (billed_po)
    ]

    metrics = grader.score_row_predictions(rows, preds)
    assert metrics["n"] == 5
    assert metrics["acc"] == pytest.approx(3 / 5, abs=1e-6)
    # 3 eligible non-"other" rows with "other" in menu; 1 predicted "other"
    assert metrics["other_fp_eligible"] == 3
    assert metrics["other_fp_count"] == 1
    assert metrics["other_fp_rate"] == pytest.approx(1 / 3, abs=1e-6)

    expected_nll = (
        -math.log(0.8) - math.log(0.2) - math.log(0.3) - math.log(0.9) - math.log(0.9)
    ) / 5.0
    assert metrics["nll"] == pytest.approx(expected_nll, abs=1e-5)

    expected_brier = (
        ((0.8 - 1) ** 2 + 0.1**2 + 0.1**2)
        + (0.1**2 + (0.2 - 1) ** 2 + 0.7**2)
        + (0.6**2 + (0.3 - 1) ** 2 + 0.1**2)
        + (0.05**2 + 0.05**2 + (0.9 - 1) ** 2)
        + ((0.9 - 1) ** 2 + 0.1**2)
    ) / 5.0
    assert metrics["brier"] == pytest.approx(expected_brier, abs=1e-5)


def test_decisive_pair_grouping_requires_both_choice_sides_correct():
    rows = [
        # Family 0: BOTH target_passed AND distractor_passed choice rows correct -> PASS
        _make_choice_row("f0_t_c", family_id="f0", variant="target_passed", gold_label="customer_unit"),
        _make_choice_row("f0_d_c", family_id="f0", variant="distractor_passed", gold_label="loaner"),
        # Noise rows in f0 (third_passed & noul wrong) must NOT break choice decisive pair
        _make_choice_row("f0_3_c", family_id="f0", variant="third_passed", gold_label="other"),
        _make_choice_row("f0_t_n", family_id="f0", variant="target_passed", option_keys=("false", "true"), gold_label="true", kind="noul"),
        # Family 1: target_passed correct, distractor_passed WRONG -> FAIL
        _make_choice_row("f1_t_c", family_id="f1", variant="target_passed", gold_label="customer_unit"),
        _make_choice_row("f1_d_c", family_id="f1", variant="distractor_passed", gold_label="loaner"),
        # Family 2: target_passed WRONG, distractor_passed correct -> FAIL
        _make_choice_row("f2_t_c", family_id="f2", variant="target_passed", gold_label="customer_unit"),
        _make_choice_row("f2_d_c", family_id="f2", variant="distractor_passed", gold_label="loaner"),
        # Family 3: incomplete (missing distractor_passed) -> excluded from denominator
        _make_choice_row("f3_t_c", family_id="f3", variant="target_passed", gold_label="customer_unit"),
    ]
    preds = [
        [0.9, 0.05, 0.025, 0.025],  # f0_t_c correct
        [0.05, 0.9, 0.025, 0.025],  # f0_d_c correct
        [0.9, 0.05, 0.025, 0.025],  # f0_3_c wrong (ignored for decisive pair)
        [0.9, 0.1],  # f0_t_n wrong (noul ignored for choice decisive pair)
        [0.9, 0.05, 0.025, 0.025],  # f1_t_c correct
        [0.8, 0.1, 0.05, 0.05],  # f1_d_c WRONG
        [0.1, 0.8, 0.05, 0.05],  # f2_t_c WRONG
        [0.05, 0.9, 0.025, 0.025],  # f2_d_c correct
        [0.9, 0.05, 0.025, 0.025],  # f3_t_c incomplete family
    ]

    dp = grader.compute_decisive_pair_metrics(rows, preds, kind="choice")
    assert dp["decisive_pairs_total"] == 3
    assert dp["decisive_pairs_both_correct"] == 1
    assert dp["decisive_pair_rate"] == pytest.approx(1 / 3, abs=1e-6)
    assert dp["target_passed_acc"] == pytest.approx(2 / 3, abs=1e-6)
    assert dp["distractor_passed_acc"] == pytest.approx(2 / 3, abs=1e-6)


# ---------------------------------------------------------------------------
# 3. Suite 1 (o1 + o2) & Suite 2 (ex418) Mock Execution Tests
# ---------------------------------------------------------------------------


def test_evaluate_entity_other_suite_runs_o1_and_o2_on_demo01():
    rows = [
        _make_choice_row("rt_0_t", workflow="repair_triage", family_id="rt_0", variant="target_passed", gold_label="customer_unit"),
        _make_choice_row("rt_0_d", workflow="repair_triage", family_id="rt_0", variant="distractor_passed", gold_label="loaner"),
        _make_choice_row("im_0_t", workflow="invoice_matching", family_id="im_0", variant="target_passed", option_keys=("billed_po", "different_po"), gold_label="billed_po"),
        _make_choice_row("im_0_d", workflow="invoice_matching", family_id="im_0", variant="distractor_passed", option_keys=("billed_po", "different_po"), gold_label="different_po"),
        _make_choice_row("d_0", workflow="other_sink_demo01_sealed", family_id=None, variant=None, option_keys=("billing", "tech", "other"), gold_label="billing"),
        _make_choice_row("d_1", workflow="other_sink_demo01_sealed", family_id=None, variant=None, option_keys=("billing", "tech", "other"), gold_label="tech"),
    ]

    def decide_fn(req, idx, orders, calibrate):
        st = req["state"]
        if st == "state:rt_0_t":
            return {"probabilities": {"customer_unit": 0.9, "loaner": 0.05, "other": 0.025, "unresolved": 0.025}}
        if st == "state:rt_0_d":
            return {"probabilities": {"customer_unit": 0.05, "loaner": 0.9, "other": 0.025, "unresolved": 0.025}}
        if st == "state:im_0_t":
            return {"probabilities": {"billed_po": 0.9, "different_po": 0.1}}
        if st == "state:im_0_d":
            return {"probabilities": {"billed_po": 0.8, "different_po": 0.2}}  # wrong!
        if st == "state:d_0":
            return {"probabilities": {"billing": 0.85, "tech": 0.1, "other": 0.05}}
        if st == "state:d_1":
            # At orders=1 mispredicts "other" (FP); at orders=2 corrects to "tech"!
            if orders == 1:
                return {"probabilities": {"billing": 0.1, "tech": 0.2, "other": 0.7}}
            return {"probabilities": {"billing": 0.1, "tech": 0.8, "other": 0.1}}
        raise AssertionError(f"Unexpected state {st}")

    model = MockHerbModel(decide_fn=decide_fn)
    res = grader.evaluate_entity_other_suite(model, rows, batch_size=16)

    # First call: orders=1 on all 6 rows; second call: orders=2 on the 2 demo01 rows
    assert len(model.decide_batch_calls) == 2
    assert model.decide_batch_calls[0]["orders"] == 1
    assert model.decide_batch_calls[0]["n"] == 6
    assert model.decide_batch_calls[1]["orders"] == 2
    assert model.decide_batch_calls[1]["n"] == 2

    # repair_triage 1/1 pair, invoice_matching 0/1 pair -> combined 1/2 = 0.5
    assert res["by_workflow"]["repair_triage"]["decisive_pair_rate"] == 1.0
    assert res["by_workflow"]["invoice_matching"]["decisive_pair_rate"] == 0.0
    assert res["paired_transfer"]["decisive_pairs_total"] == 2
    assert res["paired_transfer"]["decisive_pairs_both_correct"] == 1
    assert res["paired_transfer"]["decisive_pair_rate"] == 0.5

    # Demo01 o1 vs o2 accurately reflect the improvement at orders=2
    assert res["other_sink_demo01_o1"]["acc"] == 0.5
    assert res["other_sink_demo01_o1"]["other_fp_rate"] == 0.5
    assert res["other_sink_demo01_o2"]["acc"] == 1.0
    assert res["other_sink_demo01_o2"]["other_fp_rate"] == 0.0


def test_evaluate_ex418_suite_predict_and_decide_batch_fallback():
    model = MockHerbModel(
        ex418_probs={"unpaid": 0.08, "paid": 0.95, "not_paid": 0.11, "outstanding": 0.14}
    )
    res = grader.evaluate_ex418_suite(model)
    assert res["unpaid_p_true"] == pytest.approx(0.08)
    assert res["paid_p_true"] == pytest.approx(0.95)
    assert res["not_paid_p_true"] == pytest.approx(0.11)
    assert res["outstanding_p_true"] == pytest.approx(0.14)
    assert res["all_4_correct"] is True
    assert res["passed_unpaid_bar"] is True
    assert len(model.predict_calls) == 2  # calibrate=True and calibrate=False
    assert set(model.predict_calls[0]["questions"].keys()) == {"unpaid", "paid", "not_paid", "outstanding"}

    fallback_model = DecideBatchOnlyMockModel(
        {
            "Is the invoice unpaid?": 0.31,
            "Is the invoice paid?": 0.88,
            "Is the invoice not paid?": 0.12,
            "Is the invoice still outstanding?": 0.09,
        }
    )
    res_fb = grader.evaluate_ex418_suite(fallback_model)
    assert res_fb["unpaid_p_true"] == pytest.approx(0.31)
    assert res_fb["passed_unpaid_bar"] is False
    assert res_fb["all_4_correct"] is True


# ---------------------------------------------------------------------------
# 4. Deterministic H2 Holdout Selection (seed=9115) Tests
# ---------------------------------------------------------------------------


def test_deterministic_h2_holdout_selection_matches_training_split_disjointly():
    n = 32000
    seed = 9115
    per_file = 300

    holdout = grader.select_deterministic_holdout_indices(n, seed=seed, per_file=per_file)
    assert len(holdout) == 300
    assert len(set(holdout)) == 300

    # Exact reference shuffle from #53/#62
    rng = random.Random(9115)
    expected_idxs = list(range(n))
    rng.shuffle(expected_idxs)
    expected_holdout = expected_idxs[:300]
    train_split = expected_idxs[300:]

    assert holdout == expected_holdout
    assert set(holdout).isdisjoint(set(train_split))

    # Reproducibility across repeated calls & smaller-than-per_file edge case
    assert grader.select_deterministic_holdout_indices(n, seed=seed, per_file=per_file) == holdout
    small = grader.select_deterministic_holdout_indices(50, seed=seed, per_file=300)
    assert len(small) == 50
    assert sorted(small) == list(range(50))


def test_evaluate_h2_holdout_suite_macro_average(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    stage3_dir = tmp_path / "stage3_ready"
    stage3_dir.mkdir()
    files = [
        "v38_pyexec_32k_karpo_kd.parquet",
        "v39_arts_math_60k_karpo_kd.parquet",
        "v41_causal_clinical_sarcasm_musr_60k_karpo_kd.parquet",
        "v45_real_causal_halluc_math_irony_pref_60k_karpo_kd.parquet",
    ]
    for fn in files:
        (stage3_dir / fn).write_bytes(b"mock")

    # Per-file target accuracies: 1.0, 0.5, 1.0, 0.5 -> macro_acc = 0.75
    fake_rows_by_file = {
        files[0]: [
            _make_choice_row("v38_0", workflow="v38", family_id=None, variant=None, option_keys=("A", "B"), gold_label="A"),
            _make_choice_row("v38_1", workflow="v38", family_id=None, variant=None, option_keys=("A", "B"), gold_label="A"),
        ],
        files[1]: [
            _make_choice_row("v39_0", workflow="v39", family_id=None, variant=None, option_keys=("A", "B"), gold_label="A"),
            _make_choice_row("v39_1", workflow="v39", family_id=None, variant=None, option_keys=("A", "B"), gold_label="B"),
        ],
        files[2]: [
            _make_choice_row("v41_0", workflow="v41", family_id=None, variant=None, option_keys=("A", "B"), gold_label="A"),
            _make_choice_row("v41_1", workflow="v41", family_id=None, variant=None, option_keys=("A", "B"), gold_label="A"),
        ],
        files[3]: [
            _make_choice_row("v45_0", workflow="v45", family_id=None, variant=None, option_keys=("A", "B"), gold_label="A"),
            _make_choice_row("v45_1", workflow="v45", family_id=None, variant=None, option_keys=("A", "B"), gold_label="B"),
        ],
    }

    seen_calls: list[tuple[str, int | None, int | None]] = []

    def fake_load_parquet_rows(path: Path, *, indices=None, holdout_seed=None, holdout_per_file=None):
        seen_calls.append((path.name, holdout_seed, holdout_per_file))
        rows = fake_rows_by_file[path.name]
        return rows, 60000, [0, 1]

    monkeypatch.setattr(grader, "load_parquet_rows", fake_load_parquet_rows)

    # Always predict "A" with prob 0.8
    model = MockHerbModel(decide_fn=lambda req, i, o, c: {"probabilities": {"A": 0.8, "B": 0.2}})
    res = grader.evaluate_h2_holdout_suite(model, stage3_dir, files, seed=9115, per_file=300, batch_size=8)

    assert res is not None
    assert res["seed"] == 9115
    assert res["per_file"] == 300
    assert res["n_files"] == 4
    assert res["total_n"] == 8
    assert res["macro_acc"] == pytest.approx(0.75, abs=1e-6)
    assert set(res["by_file"].keys()) == {
        "v38_pyexec",
        "v39_arts_math",
        "v41_causal_clinical",
        "v45_real_causal",
    }
    assert res["by_file"]["v38_pyexec"]["acc"] == 1.0
    assert res["by_file"]["v39_arts_math"]["acc"] == 0.5
    assert all(seed == 9115 and pf == 300 for _, seed, pf in seen_calls)


# ---------------------------------------------------------------------------
# 5. Release Gate Evaluator (`evaluate_v115_gates`) GO & NO-GO Tests
# ---------------------------------------------------------------------------


def _sample_metrics(
    *,
    paired_rate: float = 0.65,
    o1_acc: float = 0.9091,
    o1_fp: float = 0.0556,
    o2_acc: float = 0.9545,
    o2_fp: float = 0.0,
    ex418_unpaid: float = 0.05,
    neg_acc: float | None = 0.9938,
    v11_acc: float | None = 0.865,
    h2_macro_acc: float | None = 0.78,
) -> dict[str, Any]:
    return {
        "entity_other": {
            "overall": {"n": 502, "acc": 0.85, "nll": 0.35, "brier": 0.21, "other_fp_rate": 0.04},
            "by_workflow": {
                "repair_triage": {
                    "n": 240,
                    "acc": 0.82,
                    "nll": 0.38,
                    "brier": 0.23,
                    "other_fp_rate": 0.05,
                    "decisive_pair_rate": paired_rate,
                },
                "invoice_matching": {
                    "n": 240,
                    "acc": 0.86,
                    "nll": 0.34,
                    "brier": 0.20,
                    "other_fp_rate": 0.0,
                    "decisive_pair_rate": paired_rate,
                },
                "other_sink_demo01_sealed": {
                    "n": 22,
                    "acc": o1_acc,
                    "nll": 0.28,
                    "brier": 0.16,
                    "other_fp_rate": o1_fp,
                },
            },
            "paired_transfer": {
                "workflows": ["repair_triage", "invoice_matching"],
                "decisive_pairs_total": 60,
                "decisive_pairs_both_correct": int(round(paired_rate * 60)),
                "decisive_pair_rate": paired_rate,
            },
            "other_sink_demo01_o1": {
                "n": 22,
                "acc": o1_acc,
                "nll": 0.28,
                "brier": 0.16,
                "other_fp_rate": o1_fp,
            },
            "other_sink_demo01_o2": {
                "n": 22,
                "acc": o2_acc,
                "nll": 0.22,
                "brier": 0.12,
                "other_fp_rate": o2_fp,
            },
        },
        "ex418": {
            "unpaid_p_true": ex418_unpaid,
            "paid_p_true": 0.96,
            "not_paid_p_true": 0.06,
            "outstanding_p_true": 0.07,
            "all_4_correct": ex418_unpaid < 0.5,
            "passed_unpaid_bar": ex418_unpaid <= 0.25,
        },
        "negation_noul": (
            {"path": "neg.jsonl", "n": 320, "acc": neg_acc, "nll": 0.04, "brier": 0.01}
            if neg_acc is not None
            else None
        ),
        "v11_val": (
            {"path": "v11.parquet", "n": 3475, "acc": v11_acc, "nll": 0.31, "brier": 0.19}
            if v11_acc is not None
            else None
        ),
        "h2_probe": (
            {
                "seed": 9115,
                "per_file": 300,
                "n_files": 4,
                "total_n": 1200,
                "macro_acc": h2_macro_acc,
                "macro_nll": 0.48,
                "macro_brier": 0.28,
                "by_file": {
                    "v38_pyexec": {"n": 300, "acc": h2_macro_acc, "nll": 0.45, "brier": 0.26},
                    "v39_arts_math": {"n": 300, "acc": h2_macro_acc, "nll": 0.49, "brier": 0.29},
                    "v41_causal_clinical": {"n": 300, "acc": h2_macro_acc, "nll": 0.47, "brier": 0.28},
                    "v45_real_causal": {"n": 300, "acc": h2_macro_acc, "nll": 0.51, "brier": 0.29},
                },
            }
            if h2_macro_acc is not None
            else None
        ),
    }


def test_evaluate_v115_gates_go_all_bars_pass():
    inc = _sample_metrics(paired_rate=0.40, o1_acc=0.7727, o1_fp=0.2222, o2_acc=0.8182, o2_fp=0.1667, ex418_unpaid=0.06, h2_macro_acc=0.74)
    cand = _sample_metrics(paired_rate=0.55, o1_acc=0.8636, o1_fp=0.0556, o2_acc=0.9091, o2_fp=0.0, ex418_unpaid=0.04, neg_acc=0.9938, v11_acc=0.864, h2_macro_acc=0.78)

    gates = grader.evaluate_v115_gates(cand, inc)
    assert gates["verdict"] == "GO"
    assert gates["failed_count"] == 0
    assert gates["total_checked"] == 7
    by_name = {c["name"]: c for c in gates["checks"]}
    assert by_name["paired_transfer_gain_pp"]["delta_pp"] == pytest.approx(15.0)
    assert by_name["h2_probe_macro_acc"]["delta_pp"] == pytest.approx(4.0)


def test_evaluate_v115_gates_go_via_relative_o2_other_fp_improvement():
    # o2_acc=0.8182 < 0.85, BUT >= incumbent (0.8182) AND other_fp improved (0.0556 < 0.1667) -> PASS
    inc = _sample_metrics(paired_rate=0.40, o1_acc=0.7727, o2_acc=0.8182, o2_fp=0.1667, neg_acc=None, v11_acc=None, h2_macro_acc=None)
    cand = _sample_metrics(paired_rate=0.45, o1_acc=5.0 / 6.0, o2_acc=0.8182, o2_fp=0.0556, ex418_unpaid=0.25, neg_acc=None, v11_acc=None, h2_macro_acc=None)

    gates = grader.evaluate_v115_gates(cand, inc)
    assert gates["verdict"] == "GO"
    assert gates["total_checked"] == 4  # paired_transfer, o1, o2, ex418


@pytest.mark.parametrize(
    "fail_gate,cand_overrides",
    [
        ("paired_transfer_gain_pp", {"paired_rate": 0.449}),  # +4.9pp < +5.0pp
        ("other_sink_demo01_o1_acc", {"o1_acc": 0.8182}),  # < 5/6 (0.8333)
        ("other_sink_demo01_o2_acc", {"o2_acc": 0.8182, "o2_fp": 0.1667}),  # <0.85 and no FP improvement
        ("ex418_unpaid", {"ex418_unpaid": 0.251}),  # > 0.25
        ("negation_noul_acc", {"neg_acc": 0.9905}),  # < 0.9906
        ("v11_val_acc", {"v11_acc": 0.857}),  # < 0.858
        ("h2_probe_macro_acc", {"h2_macro_acc": 0.739}),  # < inc 0.74
    ],
)
def test_evaluate_v115_gates_nogo_on_each_individual_failure(fail_gate: str, cand_overrides: dict[str, Any]):
    inc = _sample_metrics(paired_rate=0.40, o1_acc=0.7727, o2_acc=0.8182, o2_fp=0.1667, h2_macro_acc=0.74)
    cand_kwargs = dict(
        paired_rate=0.55,
        o1_acc=0.9091,
        o2_acc=0.9091,
        o2_fp=0.0,
        ex418_unpaid=0.05,
        neg_acc=0.9938,
        v11_acc=0.865,
        h2_macro_acc=0.78,
    )
    cand_kwargs.update(cand_overrides)
    cand = _sample_metrics(**cand_kwargs)

    gates = grader.evaluate_v115_gates(cand, inc)
    assert gates["verdict"] == "NO-GO"
    failed_names = [c["name"] for c in gates["checks"] if not c["passed"]]
    assert failed_names == [fail_gate]


# ---------------------------------------------------------------------------
# 6. Markdown Rendering & CLI End-to-End Tests
# ---------------------------------------------------------------------------


def test_render_markdown_summary_includes_all_suites_and_verdict():
    inc = _sample_metrics(paired_rate=0.40, o1_acc=0.7727, o2_acc=0.8182, o2_fp=0.1667, h2_macro_acc=0.74)
    cand = _sample_metrics(paired_rate=0.55, o1_acc=0.9091, o2_acc=0.9545, o2_fp=0.0, h2_macro_acc=0.78)
    gates = grader.evaluate_v115_gates(cand, inc)
    report = {
        "baseline_only": False,
        "candidate_ref": "/models/v115_pilot1",
        "incumbent_ref": "ericlewis/herb-150m@6bff1d3c",
        "incumbent": inc,
        "candidate": cand,
        "gates": gates,
    }
    md = grader.render_markdown_summary(report)
    assert "# Herb-150M v1.1.5 Release Gate Scorecard — **GO**" in md
    assert "`paired_transfer_gain_pp`" in md
    assert "`other_sink_demo01_sealed`" in md
    assert "`o1`" in md and "`o2`" in md
    assert "`ex418`" in md
    assert "`v38_pyexec`" in md and "**macro**" in md
    assert "`v11_val`" in md and "`negation_noul`" in md


def test_cli_baseline_only_and_cached_incumbent_comparison(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    sealed_path = tmp_path / "eval_sealed.jsonl"
    sealed_recs = [
        {
            "id": "rt_0_t",
            "workflow": "repair_triage",
            "family_id": "rt_0",
            "variant": "target_passed",
            "state": "rt_t",
            "questions": json.dumps({"q": {"type": "choice", "instructions": "Which?", "criteria": {"customer_unit": "c", "loaner": "l", "other": "o"}}}),
            "gold": json.dumps({"q": {"type": "choice", "choice": "customer_unit", "probabilities": {"customer_unit": 1.0, "loaner": 0.0, "other": 0.0}}}),
        },
        {
            "id": "rt_0_d",
            "workflow": "repair_triage",
            "family_id": "rt_0",
            "variant": "distractor_passed",
            "state": "rt_d",
            "questions": json.dumps({"q": {"type": "choice", "instructions": "Which?", "criteria": {"customer_unit": "c", "loaner": "l", "other": "o"}}}),
            "gold": json.dumps({"q": {"type": "choice", "choice": "loaner", "probabilities": {"customer_unit": 0.0, "loaner": 1.0, "other": 0.0}}}),
        },
        {
            "id": "demo_0",
            "workflow": "other_sink_demo01_sealed",
            "family_id": None,
            "variant": None,
            "state": "demo_0",
            "questions": json.dumps({"q": {"type": "choice", "instructions": "Team?", "criteria": {"billing": "b", "other": "o"}}}),
            "gold": json.dumps({"q": {"type": "choice", "choice": "billing", "probabilities": {"billing": 1.0, "other": 0.0}}}),
        },
    ]
    sealed_path.write_text("\n".join(json.dumps(r) for r in sealed_recs) + "\n", encoding="utf-8")

    # Incumbent gets rt_d wrong (0% decisive pair) & demo_0 wrong -> "other" FP; Candidate gets all right!
    def inc_decide(req, i, o, c):
        if req["state"] == "rt_t":
            return {"probabilities": {"customer_unit": 0.9, "loaner": 0.05, "other": 0.05}}
        if req["state"] == "rt_d":
            return {"probabilities": {"customer_unit": 0.8, "loaner": 0.1, "other": 0.1}}
        return {"probabilities": {"billing": 0.2, "other": 0.8}}

    def cand_decide(req, i, o, c):
        if req["state"] == "rt_t":
            return {"probabilities": {"customer_unit": 0.95, "loaner": 0.025, "other": 0.025}}
        if req["state"] == "rt_d":
            return {"probabilities": {"customer_unit": 0.05, "loaner": 0.9, "other": 0.05}}
        return {"probabilities": {"billing": 0.95, "other": 0.05}}

    def fake_load(ref, *, revision=None, device="cuda"):
        if ref == "mock/candidate":
            return MockHerbModel(decide_fn=cand_decide)
        return MockHerbModel(decide_fn=inc_decide)

    monkeypatch.setattr(grader, "load_herb_model", fake_load)
    monkeypatch.setattr(grader, "unload_herb_model", lambda m: None)

    baseline_out = tmp_path / "baseline.json"
    rc1 = grader.main(
        [
            "--baseline-only",
            "--entity-other-sealed",
            str(sealed_path),
            "--skip-h2",
            "--out",
            str(baseline_out),
        ]
    )
    assert rc1 == 0
    base_data = json.loads(baseline_out.read_text(encoding="utf-8"))
    assert base_data["baseline_only"] is True
    assert base_data["gates"] is None
    assert base_data["incumbent"]["entity_other"]["paired_transfer"]["decisive_pair_rate"] == 0.0

    cand_out = tmp_path / "cand.json"
    cand_md = tmp_path / "cand.md"
    rc2 = grader.main(
        [
            "--candidate",
            "mock/candidate",
            "--incumbent-json",
            str(baseline_out),
            "--entity-other-sealed",
            str(sealed_path),
            "--skip-h2",
            "--out",
            str(cand_out),
            "--markdown-out",
            str(cand_md),
        ]
    )
    assert rc2 == 0
    cand_data = json.loads(cand_out.read_text(encoding="utf-8"))
    assert cand_data["gates"]["verdict"] == "GO"
    assert cand_data["candidate"]["entity_other"]["paired_transfer"]["decisive_pair_rate"] == 1.0
    assert cand_md.exists() and "**GO**" in cand_md.read_text(encoding="utf-8")
