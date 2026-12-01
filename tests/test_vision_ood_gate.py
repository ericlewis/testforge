"""Unit tests for Hard OOD Real-vs-Blank Vision Release Gate (`vision_ood_gate.py`)."""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pytest
from PIL import Image

from testforge.eval import vision_ood_gate as vog


def _rgb_img(rgb: tuple[int, int, int], size: tuple[int, int] = (64, 64)) -> Image.Image:
    return Image.new("RGB", size, rgb)


def test_build_vision_sanity_noul_probes_balanced_and_zero_text_shortcuts() -> None:
    probes = vog.build_vision_sanity_noul_probes()
    assert len(probes) == 32
    colors = [p for p in probes if p.subtask == "solid_color"]
    defects = [p for p in probes if p.subtask == "defect_cracked_screen"]
    assert len(colors) == 16
    assert len(defects) == 16
    assert sum(1 for p in colors if p.gold_label == "true") == 8
    assert sum(1 for p in defects if p.gold_label == "true") == 8

    # Natural phrasing only (zero literal <asset_key> or backticked placeholders)
    for p in probes:
        assert "<" not in p.question and "`" not in p.question
        assert "<" not in str(p.state) and "`" not in str(p.state)
        assert p.kind == "noul"
        assert p.option_keys == ("true", "false")

    # Cracked screen image must visibly differ from pristine screen image
    cracked_im = next(p.image for p in defects if p.gold_label == "true")
    pristine_im = next(p.image for p in defects if p.gold_label == "false")
    diff = np.abs(np.asarray(cracked_im, dtype=np.int16) - np.asarray(pristine_im, dtype=np.int16))
    assert float(diff.mean()) > 1.0


def test_chartqa_hard_options_numeric_yesno_and_categorical() -> None:
    rng = random.Random(20261201)
    k_yn, opts_yn, keys_yn, g_yn = vog.build_chartqa_hard_options("Yes", rng=rng)
    assert (k_yn, opts_yn, keys_yn, g_yn) == ("noul", None, ("true", "false"), "true")

    k_num, opts_num, keys_num, g_num = vog.build_chartqa_hard_options("42%", rng=rng)
    assert k_num == "choice"
    assert opts_num is not None and len(opts_num) == 4
    assert opts_num[g_num] == "42%"
    assert len(set(opts_num.values())) == 4
    assert all(v.endswith("%") for v in opts_num.values())

    k_cat, opts_cat, keys_cat, g_cat = vog.build_chartqa_hard_options("Brazil", rng=rng)
    assert k_cat == "choice" and opts_cat is not None
    assert opts_cat[g_cat] == "Brazil" and len(set(opts_cat.values())) == 4


def test_loaders_mme_mmstar_gqa_verify_chartqa_hard_mocked() -> None:
    mme_items = vog.load_mme_items(
        n=4,
        seed=7,
        dataset=[
            {"question_id": f"m{i}", "question": "Is there a dog? Please answer yes or no.", "answer": "Yes" if i % 2 == 0 else "No", "image": _rgb_img((10 * i, 20, 30))}
            for i in range(6)
        ],
    )
    assert len(mme_items) == 4
    assert all("Please answer yes or no." not in it.question for it in mme_items)

    mmstar_items = vog.load_mmstar_items(
        n=3,
        seed=7,
        dataset=[
            {"index": i, "question": "What color?\nOptions: A: red, B: blue, C: green, D: black", "answer": "B", "image": _rgb_img((0, 0, 255))}
            for i in range(5)
        ],
    )
    assert len(mmstar_items) == 3
    assert mmstar_items[0].options == {"A": "red", "B": "blue", "C": "green", "D": "black"}

    gqa_items = vog.load_gqa_verify_items(
        n=4,
        seed=7,
        instructions_dataset=[
            {"id": f"g{i}", "imageId": f"img{i}", "question": "Is it sunny?", "answer": "yes" if i < 3 else "no", "types": {"structural": "verify", "semantic": "global"}}
            for i in range(6)
        ]
        + [{"id": "non_verify", "imageId": "img0", "question": "What is it?", "answer": "cat", "types": {"structural": "query"}}],
        images_by_id={f"img{i}": _rgb_img((200, 200, 100)) for i in range(6)},
    )
    assert len(gqa_items) == 4
    assert sum(1 for it in gqa_items if it.gold_label == "true") == 2

    chart_items = vog.load_chartqa_hard_items(
        n=4,
        seed=7,
        dataset=[
            {"query": "What is the value in 2020?", "label": ["14"], "human_or_machine": 0, "image": _rgb_img((250, 250, 250))},
            {"query": "Machine row skipped", "label": ["99"], "human_or_machine": 1, "image": _rgb_img((250, 250, 250))},
            {"query": "Is A higher than B?", "label": ["No"], "human_or_machine": 0, "image": _rgb_img((250, 250, 250))},
        ],
    )
    assert len(chart_items) == 2
    assert {it.kind for it in chart_items} == {"choice", "noul"}


def test_paired_real_vs_blank_exposes_blind_vision_model_and_approves_grounded_model() -> None:
    probes = vog.build_vision_sanity_noul_probes()

    class _BlindModel:
        """Ignores pixels completely -> predicts `true` regardless of real vs blank."""

        def decide(self, state: Any, question: str, *, kind: str = "noul", images: Sequence[Any] = (), **kw: Any) -> dict[str, Any]:
            return {"noul": 0.85, "probabilities": {"true": 0.85, "false": 0.15}}

    class _GroundedOracle:
        """Uses real pixels -> 100% on real images, 50% (constant true) on blank gray control."""

        def __init__(self, items: Sequence[vog.VisionOODItem]) -> None:
            self.by_q = {}
            for it in items:
                arr = np.asarray(it.image, dtype=np.int16)
                sig = (int(arr[0, 0, 0]), int(arr[0, 0, 1]), int(arr[0, 0, 2]), float(arr.std()))
                self.by_q[(it.question, sig)] = it.gold_label

        def decide(self, state: Any, question: str, *, kind: str = "noul", images: Sequence[Any] = (), **kw: Any) -> dict[str, Any]:
            arr = np.asarray(images[0], dtype=np.int16)
            if float(arr.std()) == 0.0 and tuple(arr[0, 0].tolist()) == vog.BLANK_GRAY_RGB:
                return {"noul": 0.55, "probabilities": {"true": 0.55, "false": 0.45}}
            sig = (int(arr[0, 0, 0]), int(arr[0, 0, 1]), int(arr[0, 0, 2]), float(arr.std()))
            gold = self.by_q[(question, sig)]
            p_true = 0.95 if gold == "true" else 0.05
            return {"noul": p_true, "probabilities": {"true": p_true, "false": 1.0 - p_true}}

    blind_res = vog.run_vision_ood_benchmark(_BlindModel(), probes, n_resamples=200)
    assert blind_res["real_acc"] == pytest.approx(0.5)
    assert blind_res["real_minus_blank_lift_pp"] == pytest.approx(0.0)
    assert blind_res["flip_rate"] == pytest.approx(0.0)
    assert vog.evaluate_vision_ood_gates({"sanity_noul": blind_res})["verdict"] == "NO-GO"

    grounded_res = vog.run_vision_ood_benchmark(_GroundedOracle(probes), probes, n_resamples=200)
    assert grounded_res["real_acc"] == pytest.approx(1.0)
    assert grounded_res["blank_acc"] == pytest.approx(0.5)
    assert grounded_res["real_minus_blank_lift_pp"] == pytest.approx(50.0)
    assert grounded_res["flip_rate"] == pytest.approx(0.5)
    assert vog.evaluate_vision_ood_gates({"sanity_noul": grounded_res})["verdict"] == "GO"


def test_evaluate_vision_ood_gates_founder_nogo_triggers() -> None:
    passing: dict[str, dict[str, Any]] = {
        "mme": {"n": 600, "real_acc": 0.74, "blank_acc": 0.50, "real_minus_blank_lift_pp": 24.0, "flip_rate": 0.40, "real_ece": 0.04, "real_nll": 0.52, "lift_ci_95_pp": [20.0, 28.0]},
        "mmstar": {"n": 500, "real_acc": 0.46, "blank_acc": 0.27, "real_minus_blank_lift_pp": 19.0, "flip_rate": 0.52, "real_ece": 0.05, "real_nll": 1.21, "lift_ci_95_pp": [15.0, 23.0]},
        "gqa_verify": {"n": 500, "real_acc": 0.72, "blank_acc": 0.50, "real_minus_blank_lift_pp": 22.0, "flip_rate": 0.38, "real_ece": 0.05, "real_nll": 0.55, "lift_ci_95_pp": [18.0, 26.0]},
        "chartqa_hard": {"n": 400, "real_acc": 0.48, "blank_acc": 0.26, "real_minus_blank_lift_pp": 22.0, "flip_rate": 0.48, "real_ece": 0.06, "real_nll": 1.15, "lift_ci_95_pp": [17.0, 27.0]},
        "sanity_noul": {"n": 32, "real_acc": 0.96875, "blank_acc": 0.50, "real_minus_blank_lift_pp": 46.875, "flip_rate": 0.50, "real_ece": 0.03, "real_nll": 0.14, "lift_ci_95_pp": [31.0, 62.0]},
    }
    g_ok = vog.evaluate_vision_ood_gates(passing)
    assert g_ok["verdict"] == "GO"
    assert g_ok["passed_count"] == g_ok["total_checked"] == 8

    # Founder NO-GO #1: MME sits near ~50%
    bad_mme = {k: dict(v) for k, v in passing.items()}
    bad_mme["mme"]["real_acc"] = 0.51
    bad_mme["mme"]["real_minus_blank_lift_pp"] = 1.0
    assert vog.evaluate_vision_ood_gates(bad_mme)["verdict"] == "NO-GO"

    # Founder NO-GO #2: MMStar real-vs-blank lift is ~1pp
    bad_mmstar = {k: dict(v) for k, v in passing.items()}
    bad_mmstar["mmstar"]["real_minus_blank_lift_pp"] = 1.2
    assert vog.evaluate_vision_ood_gates(bad_mmstar)["verdict"] == "NO-GO"

    # Founder NO-GO #3: GQA-Verify real-vs-blank lift is ~1pp
    bad_gqa = {k: dict(v) for k, v in passing.items()}
    bad_gqa["gqa_verify"]["real_acc"] = 0.51
    bad_gqa["gqa_verify"]["real_minus_blank_lift_pp"] = 1.0
    assert vog.evaluate_vision_ood_gates(bad_gqa)["verdict"] == "NO-GO"

    # Markdown scorecard renders cleanly
    md = vog.render_vision_ood_markdown({"model_ref": "omni-v3", "benchmarks": passing, "gates": g_ok})
    assert "Hard OOD Real-vs-Blank Vision Release Gate — **GO**" in md
    assert "`mme`" in md and "`mmstar`" in md and "`gqa_verify`" in md and "`chartqa_hard`" in md and "`sanity_noul`" in md
