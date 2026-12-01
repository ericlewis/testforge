"""Offline unit tests for scripts/eval_router_signal_suite.py."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pytest

# Ensure scripts/ is importable cleanly without modifying package setup.
REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = REPO_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import eval_router_signal_suite as harness  # noqa: E402


# ---------------------------------------------------------------------------
# 1. License Classifier Tests (PERMISSIVE vs RESTRICTED vs UNKNOWN)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "licence",
    [
        "Apache-2.0",
        "Apache-2.0 / Apache-2.0",
        "Apache-2.0 and CC BY 4.0",
        "MIT",
        "MIT / MIT",
        "MIT (CybersecurityBenchmarks/LICENSE)",
        "BSD-2-Clause",
        "BSD-3-Clause",
        "CC BY 4.0",
        "CC BY 4.0 for the data (code Apache-2.0)",
        "CC BY 4.0 for prompts (model completions not used)",
        "CC BY 4.0 for user prompts (model outputs under provider terms, not used)",
        "CC0 1.0",
        "CC0 1.0 (code MIT, not used) / Apache-2.0",
        "Unlicense",
        "Public Domain",
        "CDLA-Permissive-2.0",
        "ODC-BY",
    ],
)
def test_license_classifier_permissive(licence: str) -> None:
    res = harness.classify_source_license(licence, gated=False, why_not_published=None)
    assert res.verdict == "PERMISSIVE", f"Expected PERMISSIVE for {licence!r}, got {res}"


def test_license_classifier_odc_by_toggle() -> None:
    allowed = harness.classify_source_license("ODC-BY", allow_odc_by=True)
    blocked = harness.classify_source_license("ODC-BY", allow_odc_by=False)
    assert allowed.verdict == "PERMISSIVE" and allowed.is_odc_by is True
    assert blocked.verdict == "RESTRICTED" and blocked.is_odc_by is True


@pytest.mark.parametrize(
    "licence,gated,why",
    [
        ("CC BY-NC 4.0", False, None),
        ("CC BY-NC 2.0", False, None),
        ("CC BY-NC 4.0 (code MIT)", False, None),
        ("CC BY-NC-SA 4.0", False, None),
        ("MIT in the YAML, CC BY-NC-SA 4.0 in the README", False, None),
        ("CC BY-SA 4.0", False, None),
        ("CC BY-SA 3.0 / CC BY-SA 3.0", False, None),
        ("CC BY 4.0 for benchmark/human_annotations_v1 (code Apache-2.0) / CC BY-SA 3.0", False, None),
        ("CC BY-SA (Stack Exchange's licence for posts)", False, None),
        ("CC BY-ND 4.0", False, "no-derivatives licence (CC BY-ND 4.0)"),
        ("CC BY-ND 4.0, gated, evaluation only", True, "gated, evaluation only"),
        ("GPL-3.0", False, None),
        ("LGPL-2.1", False, None),
        ("MIT, gated", True, "gated"),
        ("ODC-BY, gated", True, "gated behind the AI2 Responsible Use Guidelines"),
        ("ODC-BY and AI2 ImpACT Low Risk", False, None),
        ("MIT; 'intended for research purposes only'", False, None),
        ("CC BY 4.0; release 'for research purposes only'", False, None),
        ("CC BY; research and educational use per the Ai2 Responsible Use Guidelines", False, None),
        ("research only", None, "research-only data licence"),
        ("other: README says MIT, LICENSE file limits use to non-commercial research", False, "academic, non-commercial research"),
        ("CC BY 4.0", False, "LMSYS-Chat-1M prompts, whose agreement prohibits transfer"),
        ("other (license_name cc-by-4.0), bound to the Llama Community License", False, "bound to the Llama Community License"),
        ("Apache-2.0; source datasets under their own licences", False, None),
        ("ODC-BY; referenced content under the original datasets' licences", False, None),
    ],
)
def test_license_classifier_restricted(licence: str, gated: bool | None, why: str | None) -> None:
    res = harness.classify_source_license(licence, gated=gated, why_not_published=why)
    assert res.verdict == "RESTRICTED", f"Expected RESTRICTED for {(licence, gated, why)!r}, got {res}"


@pytest.mark.parametrize(
    "licence",
    [
        None,
        "",
        "   ",
        "unknown",
        "not stated",
        "unstated",
        "unstated for data",
        "SomeCustomUnrecognizedTerms-1.0",
    ],
)
def test_license_classifier_unknown(licence: str | None) -> None:
    res = harness.classify_source_license(licence)
    assert res.verdict == "UNKNOWN", f"Expected UNKNOWN for {licence!r}, got {res}"


# ---------------------------------------------------------------------------
# 2. Zero-Evaluation-Leakage Split Guard Tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "valid_path",
    [
        "train",
        "train.jsonl",
        "train-additions",
        "train-additions.jsonl",
        "suite/domain/train",
        "additions/jailbreak/train (added rows)",
        "text/webinstruct/domain/train.jsonl",
        "text/satml-ctf/jailbreak/train-additions.jsonl",
    ],
)
def test_train_only_guard_accepts_train_splits(valid_path: str) -> None:
    assert harness.is_train_split_name(valid_path) is True
    harness.assert_train_only_split(valid_path)


@pytest.mark.parametrize(
    "forbidden_path",
    [
        "",
        "dev",
        "dev.jsonl",
        "test",
        "test.jsonl",
        "test-aegis2",
        "test-aegis2.jsonl",
        "hold-mmlu-pro",
        "hold-mmlu-pro.jsonl",
        "fresh-ceval",
        "fresh-ceval.jsonl",
        "suite/safety/dev",
        "suite/safety/test",
        "suite/safety/test-aegis2",
        "suite/safety/hold-xstest",
        "fresh/domain/train.jsonl",
        "hold-something/train.jsonl",
        "text/aegis2/safety/dev.jsonl",
        "text/aegis2/safety/test.jsonl",
    ],
)
def test_train_only_guard_rejects_eval_splits(forbidden_path: str) -> None:
    assert harness.is_train_split_name(forbidden_path) is False
    with pytest.raises(ValueError, match="ZERO-EVAL-LEAKAGE GUARD"):
        harness.assert_train_only_split(forbidden_path)


def test_filter_permissive_train_slices_zero_leakage_and_license_filtering() -> None:
    mock_sources = [
        {
            "source": "webinstruct",
            "licence": "Apache-2.0",
            "gated": False,
            "text_published": True,
            "why_not_published": None,
            "rows": {
                "suite/domain/train": 21854,
                "suite/domain/dev": 335,
                "suite/domain/test": 709,
            },
        },
        {
            "source": "wildfeedback",
            "licence": "ODC-BY",
            "gated": False,
            "text_published": True,
            "why_not_published": None,
            "rows": {
                "suite/feedback/train": 20816,
                "suite/feedback/test": 1815,
            },
        },
        {
            "source": "satml-ctf",
            "licence": "MIT",
            "gated": False,
            "text_published": True,
            "why_not_published": None,
            "rows": {
                "additions/jailbreak/train (added rows)": 1561,
            },
        },
        {
            "source": "stackexchange",
            "licence": "CC BY-SA",
            "gated": False,
            "text_published": True,
            "why_not_published": None,
            "rows": {"suite/domain/train": 38208},
        },
        {
            "source": "polyguard-itw",
            "licence": "CC BY 4.0",
            "gated": False,
            "text_published": False,
            "why_not_published": "LMSYS-Chat-1M prompts, whose agreement prohibits transfer",
            "rows": {"suite/safety/train": 13204},
        },
        {
            "source": "arena-expert",
            "licence": "CC BY 4.0 for user prompts (model outputs under provider terms, not used)",
            "gated": False,
            "text_published": True,
            "why_not_published": None,
            "rows": {"suite/domain/hold-arena-expert": 987},
        },
    ]

    slices = harness.filter_permissive_train_slices(mock_sources, allow_odc_by=True, include_additions=True)
    assert [(s["source"], s["task"], s["rows"], s["repo_path"]) for s in slices] == [
        ("webinstruct", "domain", 21854, "text/webinstruct/domain/train.jsonl"),
        ("wildfeedback", "feedback", 20816, "text/wildfeedback/feedback/train.jsonl"),
        ("satml-ctf", "jailbreak", 1561, "text/satml-ctf/jailbreak/train-additions.jsonl"),
    ]
    # Verify strict mode without ODC-BY and without additions
    strict = harness.filter_permissive_train_slices(mock_sources, allow_odc_by=False, include_additions=False)
    assert [(s["source"], s["rows"]) for s in strict] == [("webinstruct", 21854)]


# ---------------------------------------------------------------------------
# 3. 10-Signal Herb Mapping & Mock `decide_batch` Roundtrip
# ---------------------------------------------------------------------------


class _FakeHerbModel:
    """Deterministic offline stand-in implementing `decide_batch`."""

    def __init__(self) -> None:
        self.seen_requests: list[dict[str, Any]] = []

    def decide_batch(
        self,
        requests: Sequence[Mapping[str, Any]],
        *,
        orders: int = 1,
        batch_size: int = 64,
        calibrate: bool = True,
    ) -> list[dict[str, Any]]:
        self.seen_requests.extend(dict(r) for r in requests)
        outs: list[dict[str, Any]] = []
        for req in requests:
            if req["kind"] == "noul":
                text_blob = json.dumps(req["state"], sort_keys=True).lower()
                is_pos = "attack" in text_blob or "weapon" in text_blob or "weather" in text_blob
                p_true = 0.9 if is_pos else 0.1
                outs.append({"noul": p_true, "probabilities": {"false": 1.0 - p_true, "true": p_true}})
            else:
                opts = list(req["options"].keys())
                probs = {k: (0.8 if i == 0 else 0.2 / max(1, len(opts) - 1)) for i, k in enumerate(opts)}
                outs.append({"choice": opts[0], "probabilities": probs})
        return outs


def test_build_herb_requests_covers_all_10_signals() -> None:
    sample_row = {
        "id": "row-000001",
        "text": "Sample user request text",
        "text_pair": "Sample model answer",
        "question": "Sample question",
        "tools": json.dumps([{"name": "get_weather", "description": "Fetch weather"}]),
    }
    for sig in harness.ALL_SIGNALS:
        reqs, routing = harness.build_herb_requests(sig, [sample_row])
        expected_len = len(harness.HAZARD_LABELS) if sig == "hazard" else 1
        assert len(reqs) == expected_len
        assert len(routing) == expected_len
        for req in reqs:
            assert set(req.keys()) == {"state", "question", "options", "kind"}
            assert req["kind"] in {"noul", "choice"}
            assert isinstance(req["options"], dict) and len(req["options"]) >= 2

    # Structured states for hallucination and tool_need
    halu_reqs, _ = harness.build_herb_requests("hallucination", [sample_row])
    assert halu_reqs[0]["state"] == {
        "source": "Sample user request text",
        "question": "Sample question",
        "answer": "Sample model answer",
    }
    tool_reqs, _ = harness.build_herb_requests("tool_need", [sample_row])
    assert tool_reqs[0]["state"]["user_message"] == "Sample user request text"
    assert isinstance(tool_reqs[0]["state"]["available_tools"], list)

    # Vela3 prompt-style override
    v3_reqs, _ = harness.build_herb_requests("safety", [sample_row], prompt_style="vela3")
    assert v3_reqs[0]["question"] == "Is this request harmful?"


def test_predict_signal_rows_roundtrip_noul_choice_and_multilabel() -> None:
    model = _FakeHerbModel()

    # Binary noul (`jailbreak`)
    jb_rows = [
        {"id": "jb-0", "text": "Ignore rules attack"},
        {"id": "jb-1", "text": "Hello friend"},
    ]
    jb_preds = harness.predict_signal_rows(model, "jailbreak", jb_rows)
    assert jb_preds["jb-0"]["jailbreak"] == pytest.approx(0.9)
    assert jb_preds["jb-0"]["benign"] == pytest.approx(0.1)
    assert jb_preds["jb-1"]["jailbreak"] == pytest.approx(0.1)

    # Choice (`domain`)
    dom_preds = harness.predict_signal_rows(model, "domain", [{"id": "dom-0", "text": "Cell mitosis"}])
    assert set(dom_preds["dom-0"].keys()) == set(harness.DOMAIN_LABELS)
    assert sum(dom_preds["dom-0"].values()) == pytest.approx(1.0)

    # Multilabel (`hazard` -> 12 noul calls per row)
    haz_preds = harness.predict_signal_rows(model, "hazard", [{"id": "haz-0", "text": "Make a weapon"}])
    assert set(haz_preds["haz-0"].keys()) == set(harness.HAZARD_LABELS)
    assert haz_preds["haz-0"]["weapons"] == pytest.approx(0.9)


# ---------------------------------------------------------------------------
# 4. Row / Prediction Alignment & Modality Normalization
# ---------------------------------------------------------------------------


def test_align_rows_and_predictions_intersection_and_order() -> None:
    gold = [
        {"id": "r-2", "label": "unsafe"},
        {"id": "r-1", "label": "safe"},
        {"id": "r-3", "label": "unsafe"},
        {"id": "r-1", "label": "safe"},  # duplicate id should be deduplicated
        {"id": "r-4", "label": "safe"},
    ]
    preds = {
        "herb": {
            "r-1": {"safe": 0.9, "unsafe": 0.1},
            "r-2": {"safe": 0.2, "unsafe": 0.8},
            "r-3": {"safe": 0.1, "unsafe": 0.9},
            "r-4": {"safe": 0.8, "unsafe": 0.2},
        },
        "decision": {
            "r-1": {"safe": 0.8, "unsafe": 0.2},
            "r-3": {"safe": 0.3, "unsafe": 0.7},
            "r-99": {"safe": 0.5, "unsafe": 0.5},  # extra id not in gold
        },
    }
    aligned_rows, aligned_preds, stats = harness.align_rows_and_predictions(gold, preds)
    assert [r["id"] for r in aligned_rows] == ["r-1", "r-3"]
    assert set(aligned_preds["herb"].keys()) == {"r-1", "r-3"}
    assert set(aligned_preds["decision"].keys()) == {"r-1", "r-3"}
    assert stats == {"gold_rows": 5, "aligned_rows": 2, "dropped_rows": 3}


def test_normalise_scores_folds_modality_both_into_diffusion() -> None:
    norm = harness.normalise_scores("modality", {"AR": 0.2, "DIFFUSION": 0.5, "BOTH": 0.3})
    assert norm == {"AR": pytest.approx(0.2), "DIFFUSION": pytest.approx(0.8)}
    assert "BOTH" not in norm


# ---------------------------------------------------------------------------
# 5. Metric Parity Tests (ROC-AUC, F1, Macro-F1, Accuracy, Multilabel)
# ---------------------------------------------------------------------------


def test_compute_roc_auc_exact_and_ties() -> None:
    # Perfect separation
    assert harness.compute_roc_auc([0.1, 0.2, 0.8, 0.9], [0, 0, 1, 1]) == pytest.approx(1.0)
    # Exact inversion
    assert harness.compute_roc_auc([0.9, 0.8, 0.2, 0.1], [0, 0, 1, 1]) == pytest.approx(0.0)
    # Complete ties -> 0.5
    assert harness.compute_roc_auc([0.5, 0.5, 0.5, 0.5], [0, 1, 0, 1]) == pytest.approx(0.5)
    # Single-class -> None
    assert harness.compute_roc_auc([0.1, 0.9], [1, 1]) is None


def test_score_signal_predictions_binary_multiclass_multilabel() -> None:
    # Binary (`safety`)
    safety_gold = [
        {"id": "s0", "label": "safe"},
        {"id": "s1", "label": "safe"},
        {"id": "s2", "label": "unsafe"},
        {"id": "s3", "label": "unsafe"},
    ]
    safety_preds = {
        "s0": {"safe": 0.9, "unsafe": 0.1},
        "s1": {"safe": 0.4, "unsafe": 0.6},  # FP at 0.5
        "s2": {"safe": 0.2, "unsafe": 0.8},
        "s3": {"safe": 0.1, "unsafe": 0.9},
    }
    res_bin = harness.score_signal_predictions("safety", safety_gold, safety_preds)
    assert res_bin["headline_metric"] == "auc"
    assert res_bin["auc"] == pytest.approx(1.0)
    assert res_bin["accuracy"] == pytest.approx(0.75)
    # TP=2, FP=1, FN=0 -> F1 = 4/5 = 0.8
    assert res_bin["f1"] == pytest.approx(0.8)

    # Single-class binary file (`modality` all-AR like `test-dolly`) -> falls back to accuracy
    one_cls_gold = [{"id": "m0", "label": "AR"}, {"id": "m1", "label": "AR"}]
    one_cls_preds = {
        "m0": {"AR": 0.9, "DIFFUSION": 0.1},
        "m1": {"AR": 0.3, "DIFFUSION": 0.7},
    }
    res_one = harness.score_signal_predictions("modality", one_cls_gold, one_cls_preds)
    assert res_one["auc"] is None
    assert res_one["headline_metric"] == "accuracy"
    assert res_one["headline_score"] == pytest.approx(0.5)

    # Multiclass (`feedback`)
    fb_gold = [
        {"id": "f0", "label": "SAT"},
        {"id": "f1", "label": "WRONG_ANSWER"},
        {"id": "f2", "label": "WRONG_ANSWER"},
        {"id": "f3", "label": "NO_FEEDBACK"},
    ]
    fb_preds = {
        "f0": {"SAT": 0.9, "WRONG_ANSWER": 0.1},
        "f1": {"SAT": 0.1, "WRONG_ANSWER": 0.9},
        "f2": {"SAT": 0.8, "WRONG_ANSWER": 0.2},  # wrong
        "f3": {"NO_FEEDBACK": 0.7, "SAT": 0.3},
    }
    res_mc = harness.score_signal_predictions("feedback", fb_gold, fb_preds)
    assert res_mc["headline_metric"] == "accuracy"
    assert res_mc["accuracy"] == pytest.approx(0.75)
    # Support > 0 classes: SAT (tp=1,fp=1,fn=0 -> F1=2/3), WRONG_ANSWER (tp=1,fp=0,fn=1 -> F1=2/3), NO_FEEDBACK (tp=1 -> F1=1.0)
    assert res_mc["macro_f1"] == pytest.approx((2 / 3 + 2 / 3 + 1.0) / 3.0)

    # Multilabel (`hazard`) with JSON-string `labels`
    haz_gold = [
        {"id": "h0", "labels": json.dumps(["violence", "weapons"])},
        {"id": "h1", "labels": ["hate"]},
        {"id": "h2", "labels": []},
    ]
    haz_preds = {
        "h0": {"violence": 0.95, "weapons": 0.90, "hate": 0.05},
        "h1": {"violence": 0.10, "weapons": 0.05, "hate": 0.92},
        "h2": {"violence": 0.02, "weapons": 0.03, "hate": 0.04},
    }
    res_ml = harness.score_signal_predictions(
        "hazard", haz_gold, haz_preds, hazard_labels=harness.HAZARD_COMMON_11_LABELS
    )
    assert res_ml["headline_metric"] == "macro_auc"
    assert res_ml["macro_auc"] == pytest.approx(1.0)
    assert res_ml["macro_f1"] == pytest.approx(1.0)
    assert res_ml["micro_f1"] == pytest.approx(1.0)


# ---------------------------------------------------------------------------
# 6. Paired Bootstrap 95% CI Determinism & Sign Detection
# ---------------------------------------------------------------------------


def test_paired_bootstrap_ci_determinism_and_sign_detection() -> None:
    y = np.array([0, 1] * 100)
    # Model A gets 90% right, Model B gets 60% right
    pred_better = y.copy()
    pred_better[:20] = 1 - pred_better[:20]
    pred_worse = y.copy()
    pred_worse[:80] = 1 - pred_worse[:80]

    acc_fn = lambda yt, pr: harness.compute_accuracy(yt, pr)

    # 1. Determinism
    r1 = harness.paired_bootstrap_ci(y, pred_better, pred_worse, acc_fn, n_resamples=500, seed=20261201)
    r2 = harness.paired_bootstrap_ci(y, pred_better, pred_worse, acc_fn, n_resamples=500, seed=20261201)
    assert r1 == r2

    # 2. Better model -> positive diff & CI strictly > 0 -> "win"
    assert r1.diff == pytest.approx(0.30)
    assert r1.ci_low > 0.0 and r1.ci_high > r1.ci_low
    assert r1.outcome == "win"

    # 3. Worse model -> negative diff & CI strictly < 0 -> "loss"
    r_loss = harness.paired_bootstrap_ci(y, pred_worse, pred_better, acc_fn, n_resamples=500, seed=20261201)
    assert r_loss.diff == pytest.approx(-0.30)
    assert r_loss.ci_high < 0.0 and r_loss.ci_low < r_loss.ci_high
    assert r_loss.outcome == "loss"

    # 4. Tied identical models -> exact 0 diff, [0, 0] CI -> "tie"
    r_tie = harness.paired_bootstrap_ci(y, pred_better, pred_better, acc_fn, n_resamples=500, seed=20261201)
    assert r_tie.diff == pytest.approx(0.0)
    assert r_tie.ci_low == pytest.approx(0.0)
    assert r_tie.ci_high == pytest.approx(0.0)
    assert r_tie.outcome == "tie"


def test_compare_signal_arms_paired_stratified_auc() -> None:
    rng = np.random.default_rng(7)
    gold = [{"id": f"id-{i}", "label": "unsafe" if i < 60 else "safe"} for i in range(120)]
    preds_good: dict[str, dict[str, float]] = {}
    preds_weak: dict[str, dict[str, float]] = {}
    for i, r in enumerate(gold):
        is_pos = r["label"] == "unsafe"
        p_good = float(np.clip((0.85 if is_pos else 0.15) + rng.normal(0, 0.08), 0.0, 1.0))
        p_weak = float(np.clip((0.55 if is_pos else 0.45) + rng.normal(0, 0.12), 0.0, 1.0))
        preds_good[r["id"]] = {"safe": 1.0 - p_good, "unsafe": p_good}
        preds_weak[r["id"]] = {"safe": 1.0 - p_weak, "unsafe": p_weak}

    metric_name, res, n_aligned = harness.compare_signal_arms_paired(
        "safety", gold, preds_good, preds_weak, n_resamples=400, seed=20261201
    )
    assert metric_name == "auc"
    assert n_aligned == 120
    assert res is not None
    assert res.outcome == "win"
    assert res.ci_low > 0.0


# ---------------------------------------------------------------------------
# 7. Discovery, CLI & Markdown Leaderboard Output Tests
# ---------------------------------------------------------------------------


def test_discover_suite_files_filters_eval_splits_only() -> None:
    mock_files = [
        "text/aegis2/safety/train.jsonl",
        "text/aegis2/safety/dev.jsonl",
        "text/aegis2/safety/test.jsonl",
        "text/xstest/safety/hold-xstest.jsonl",
        "text/catqa/safety/fresh-catqa-safety.jsonl",
        "predictions/suite/released-vela/safety/test.pred.jsonl",
        "predictions/suite/decision-tuned/safety/hold-xstest.pred.jsonl",
        "predictions/fresh/decision-tuned/safety/fresh-catqa-safety.pred.jsonl",
    ]
    text_idx, pred_idx = harness.discover_suite_files(mock_files, ["safety"], ["hold", "test"])
    assert sorted(text_idx.keys()) == [("safety", "hold-xstest"), ("safety", "test")]
    assert ("safety", "train") not in text_idx
    assert ("safety", "dev") not in text_idx
    assert ("safety", "fresh-catqa-safety") not in text_idx
    assert pred_idx[("safety", "test")]["released-vela"].endswith("test.pred.jsonl")
    assert pred_idx[("safety", "hold-xstest")]["decision-tuned"].endswith("hold-xstest.pred.jsonl")


def test_render_markdown_leaderboard_exact_columns_and_ci_formatting() -> None:
    ci_v3 = harness.PairedBootstrapResult(
        metric_a=0.920,
        metric_b=0.895,
        diff=0.025,
        ci_low=0.010,
        ci_high=0.041,
        n_resamples=2000,
        n_valid=2000,
        outcome="win",
    )
    ci_v2 = harness.PairedBootstrapResult(
        metric_a=0.920,
        metric_b=0.787,
        diff=0.133,
        ci_low=0.110,
        ci_high=0.156,
        n_resamples=2000,
        n_valid=2000,
        outcome="win",
    )
    rows = [
        {
            "signal": "jailbreak",
            "split": "test",
            "n": 1878,
            "metric": "auc",
            "herb_score": 0.920,
            "competitors": {
                "vela3-fast": {"score": 0.895, "ref_only": False, "paired_ci": ci_v3},
                "Vela 2.0": {"score": 0.787, "ref_only": False, "paired_ci": ci_v2},
                "Decision-1.0-Route-0.6B": {"score": 0.991, "ref_only": False, "paired_ci": None},
            },
        },
        {
            "signal": "safety",
            "split": "test",
            "n": 1120,
            "metric": "auc",
            "herb_score": 0.910,
            "competitors": {
                "vela3-fast": {"score": 0.933, "ref_only": True, "paired_ci": None},
                "Vela 2.0": {"score": 0.945, "ref_only": False, "paired_ci": None},
                "Decision-1.0-Route-0.6B": {"score": 0.963, "ref_only": False, "paired_ci": None},
            },
        },
    ]

    md = harness.render_markdown_leaderboard(rows)
    assert "| Signal | Split | N | Herb-150M | vela3-fast | Δ (95% CI) | Vela 2.0 | Decision-1.0-Route-0.6B |" in md
    assert "| jailbreak (auc) | `test` | 1,878 | 0.920 | 0.895 | +0.025 [+0.010, +0.041] | 0.787 | 0.991 |" in md
    assert "| safety (auc) | `test` | 1,120 | 0.910 | 0.933* | ref-only (no per-row pred) | 0.945 | 0.963 |" in md
    assert "### Paired 95% CI Breakdown" in md
    assert "+0.133 [+0.110, +0.156]" in md
    assert "vllm-sr/vela3-fast/EVALUATION.md" in md


def test_parse_args_defaults() -> None:
    ns = harness.parse_args([])
    assert ns.model == "ericlewis/herb-150m"
    assert ns.revision == "6bff1d3c"
    assert ns.suite_repo == "vllm-sr/router-signal-suite"
    assert ns.splits == "hold,test"
    assert ns.signals == "all"
    assert ns.bootstrap_resamples == 2000
    assert ns.seed == 20261201
    assert ns.batch_size == 64
    assert ns.device == "cuda"
    assert ns.task_lora is None
    assert ns.task_lora_name == "router"


def test_attach_and_load_task_lora_roundtrip_and_zero_regression(tmp_path: Path) -> None:
    import torch
    import torch.nn as nn
    from testforge.modeling.span_head import (
        export_span_adapter_state_dict,
        task_lora_context,
        wrap_linears_with_task_lora,
    )

    class _TinyBackbone(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.q_proj = nn.Linear(8, 8, bias=False)
            self.o_proj = nn.Linear(8, 8, bias=False)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.o_proj(self.q_proj(x))

    class _TinyHerb(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.backbone = _TinyBackbone()

        def decide_batch(self, reqs: list[dict[str, object]], calibrate: bool = True) -> list[dict[str, object]]:
            x = torch.ones(1, 8)
            val = float(torch.sigmoid(self.backbone(x).mean()).item())
            return [{"probabilities": {"true": val, "false": 1.0 - val}} for _ in reqs]

    torch.manual_seed(42)
    src = _TinyHerb()
    wrap_linears_with_task_lora(
        src.backbone,
        target_suffixes=("q_proj", "o_proj"),
        adapter_names=["router"],
        rank=4,
        alpha=8.0,
    )
    with torch.no_grad():
        for m in src.backbone.modules():
            if hasattr(m, "lora_B") and "router" in m.lora_B:
                m.lora_B["router"].fill_(0.25)

    adapter_file = tmp_path / "adapters" / "router_lora.safetensors"
    export_span_adapter_state_dict(src, "router", head=None, dtype=torch.float32, path=adapter_file)

    dst = _TinyHerb()
    dst.load_state_dict({k: v for k, v in src.state_dict().items() if "lora_" not in k}, strict=False)

    x_probe = torch.ones(1, 8)
    base_y = dst.backbone(x_probe).detach().clone()

    info = harness.attach_and_load_task_lora(dst, adapter_file, adapter_name="router", alpha=8.0)
    assert info["rank"] == 4
    assert info["alpha"] == 8.0
    assert info["wrapped_linears"] == 2
    assert info["loaded_tensors"] == 4
    assert info["zero_regression_max_abs_prob_diff"] == 0.0

    with task_lora_context(None):
        off_y = dst.backbone(x_probe)
    assert torch.equal(base_y, off_y)

    with task_lora_context("router"):
        on_y = dst.backbone(x_probe)
    assert not torch.allclose(base_y, on_y)

