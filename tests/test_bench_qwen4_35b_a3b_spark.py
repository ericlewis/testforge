"""Unit tests for scripts/bench_qwen4_35b_a3b_spark.py."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = REPO_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import bench_qwen4_35b_a3b_spark as bench  # noqa: E402


def _make_row(
    dataset: str,
    cid: int,
    idx: int,
    *,
    qtype: str = "choice",
    n_opts: int = 4,
    gold: object = "option_1",
    scoring: dict | None = None,
) -> dict:
    if qtype == "noul":
        questions = {"q": {"type": "noul", "instructions": f"Claim {idx}", "criteria": {"true": "yes", "false": "no"}}}
        expected = {"q": bool(gold)}
    else:
        criteria = {f"option_{j}": f"val_{j}" for j in range(n_opts)}
        questions = {"q": {"type": "choice", "instructions": f"Q {idx}", "criteria": criteria}}
        expected = {"q": gold}
    row = {
        "id": f"{dataset}:{idx}",
        "family": dataset,
        "state": {"prompt": f"state {idx}"},
        "questions": questions,
        "expected": expected,
        "_evaluation": {"run_id": f"{cid}:{dataset}:{idx}", "catalog_id": cid, "dataset": dataset},
    }
    if scoring is not None:
        row["scoring"] = scoring
    return row


def test_select_stratified_fixed1k_hits_exact_200_and_all_targets() -> None:
    rows: list[dict] = []
    targets = [
        ("MMLU-Pro", 57, 18),
        ("GSM8K", 30, 36),
        ("Home appliance simulator", 9, 19),
        ("RouterBench", 6, 38),
        ("When2Call MCQ", 62, 18),
        ("BFCL", 1, 19),
    ]
    for ds, cid, n in targets:
        for i in range(n):
            rows.append(_make_row(ds, cid, i))
    for k, ds in enumerate(bench.DEFAULT_AUX_DATASETS):
        for i in range(18):
            rows.append(_make_row(ds, 100 + k, i, qtype="noul" if "RAGTruth" in ds else "choice", gold=True if "RAGTruth" in ds else "option_0"))

    picked = bench.select_stratified_fixed1k(rows, total_target=200)
    assert len(picked) == 200
    assert len({r["_evaluation"]["run_id"] for r in picked}) == 200
    for ds, _, n in targets:
        assert sum(1 for r in picked if r["_evaluation"]["dataset"] == ds) == n
    for ds in bench.DEFAULT_AUX_DATASETS:
        assert sum(1 for r in picked if r["_evaluation"]["dataset"] == ds) == 4


def test_extract_logprob_distribution_merges_leading_spaces_and_normalizes() -> None:
    items = [("A", "opt_a", "alpha"), ("B", "opt_b", "beta"), ("C", "opt_c", "gamma")]
    resp = {
        "choices": [
            {
                "message": {"content": " B", "reasoning_content": None},
                "logprobs": {
                    "content": [
                        {
                            "token": " B",
                            "logprob": -0.2,
                            "top_logprobs": [
                                {"token": " B", "logprob": -0.25},
                                {"token": "B", "logprob": -2.3},
                                {"token": "A", "logprob": -2.1},
                            ],
                        }
                    ]
                },
            }
        ]
    }
    dist = bench.extract_logprob_distribution(resp, items)
    assert dist["best_letter"] == "B"
    assert dist["best_canonical"] == "opt_b"
    assert abs(sum(dist["probs_by_letter"].values()) - 1.0) < 1e-9
    assert dist["probs_by_canonical"]["opt_b"] > dist["probs_by_canonical"]["opt_a"]
    assert not dist["reasoning_present"]
    assert dist["valid_raw_mass"] > 0.9


def test_parse_final_choice_letter_handles_cot_formats() -> None:
    assert bench.parse_final_choice_letter("Step 1...\nFINAL: C", ["A", "B", "C", "D"]) == "C"
    assert bench.parse_final_choice_letter("Answer: **J**", list("ABCDEFGHIJ")) == "J"
    assert bench.parse_final_choice_letter("D", ["A", "B", "C", "D"]) == "D"


def test_evaluate_fixed1k_and_router_scoring_stubbed() -> None:
    rb_scoring = {
        "type": "routing_outcome",
        "outcomes": {"option_0": {"quality": 0.0, "cost_usd": 0.001}, "option_1": {"quality": 1.0, "cost_usd": 0.0005}},
        "cost_penalty_per_usd": 10.0,
    }
    rb_row = {
        "id": "rb:0",
        "family": "RouterBench-0shot",
        "state": {"input_to_route": ["2+2?"]},
        "questions": {
            "quality": {"type": "choice", "instructions": "best quality", "criteria": {"option_0": "m0", "option_1": "m1"}},
            "cost_aware": {"type": "choice", "instructions": "cost aware", "criteria": {"option_0": "m0", "option_1": "m1"}},
        },
        "expected": {"quality": "option_1", "cost_aware": "option_1"},
        "scoring": rb_scoring,
        "_evaluation": {"run_id": "6:rb:0", "catalog_id": 6, "dataset": "RouterBench"},
    }
    ha_row = {
        "id": "ha:0",
        "family": "Home-Appliance",
        "state": {"request": "dim kitchen lamp"},
        "questions": {
            "q1": {"type": "choice", "instructions": "light?", "criteria": {"k_y": "yes", "k_n": "no"}},
            "q2": {"type": "choice", "instructions": "kettle?", "criteria": {"k_yes": "yes", "k_no": "no"}},
        },
        "expected": {"q1": "k_y", "q2": "k_no"},
        "_evaluation": {"run_id": "9:ha:0", "catalog_id": 9, "dataset": "Home appliance simulator"},
    }
    noul_row = _make_row("RAGTruth response-level hallucination", 59, 0, qtype="noul", gold=True)

    calls: list[dict] = []

    def fake_post(url: str, payload: dict) -> tuple[float, dict]:
        calls.append(payload)
        user_txt = payload["messages"][-1]["content"]
        if "FINAL:" in payload["messages"][0]["content"]:
            return 25.0, {"choices": [{"message": {"content": "check\nFINAL: B"}}], "timings": {"predicted_per_second": 42.0}}
        # Choose A for noul ("TRUE") and q2 ("k_no" is B!) / B for option_1
        ans = "A" if ("Question:\nTRUE" in user_txt or "kettle?" not in user_txt and "noul" in user_txt) else "B"
        if "Question:\nClaim 0" in user_txt:
            ans = "A"
        elif "Question:\nlight?" in user_txt:
            ans = "A"
        return 12.0, {
            "choices": [
                {
                    "message": {"content": ans, "reasoning_content": None},
                    "logprobs": {"content": [{"token": ans, "logprob": -0.05, "top_logprobs": [{"token": ans, "logprob": -0.05}]}]},
                }
            ],
            "timings": {"prompt_per_second": 1500.0},
        }

    ev = bench.evaluate_fixed1k_qwen4("http://stub", [rb_row, ha_row, noul_row], post_fn=fake_post)
    assert len(calls) == 5  # 2 RouterBench + 2 HomeApp + 1 noul
    scored = bench.score_dataset_slice([rb_row, ha_row, noul_row], ev["preds_logprob"])
    assert scored["per_dataset"]["RouterBench"]["router_quality"] == 1.0
    assert scored["per_dataset"]["Home appliance simulator"]["case_exact_accuracy"] == 1.0
    assert scored["per_dataset"]["RAGTruth response-level hallucination"]["score"] == 1.0


def test_evaluate_rwv2_qwen4_stubbed_real_vs_blank() -> None:
    items = [
        {
            "item_id": "rw1",
            "benchmark": "chartqa_val",
            "subtask": "chart_ocr",
            "kind": "choice",
            "state": "Analyze",
            "question": "Pick max",
            "options": {"A": "1", "B": "2"},
            "option_keys": ["A", "B"],
            "gold_label": "B",
            "image_bytes": b"\x89PNG\r\n\x1a\nfake",
        }
    ]
    baselines = {
        "herb_omni_v3": {"examples": {"rw1": {"real_ok": False}}},
        "arm_2g_modulewise": {"examples": {"rw1": {"real_ok": True}}},
    }

    import base64

    real_b64 = base64.b64encode(items[0]["image_bytes"]).decode("ascii")

    def fake_post(url: str, payload: dict) -> tuple[float, dict]:
        img_url = payload["messages"][1]["content"][0]["image_url"]["url"]
        ans = "B" if real_b64 in img_url else "A"
        return 15.0, {
            "choices": [
                {
                    "message": {"content": ans, "reasoning_content": None},
                    "logprobs": {"content": [{"token": ans, "logprob": -0.1, "top_logprobs": [{"token": ans, "logprob": -0.1}]}]},
                }
            ],
            "timings": {"prompt_per_second": 900.0},
        }

    res = bench.evaluate_rwv2_qwen4("http://stub", items, baselines, blank_png_bytes=b"\x89PNG\r\n\x1a\nblank", post_fn=fake_post)
    assert res["overall"]["qwen4_real_acc"] == 1.0
    assert res["overall"]["qwen4_blank_acc"] == 0.0
    assert res["overall"]["qwen4_lift_pp"] == 100.0
    assert res["overall"]["herb_omni_v3_real_acc_same_slice"] == 0.0
    assert res["overall"]["arm_2g_modulewise_real_acc_same_slice"] == 1.0
