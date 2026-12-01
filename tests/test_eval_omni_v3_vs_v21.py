"""Unit tests for scripts/eval_omni_v3_vs_v21.py."""

from __future__ import annotations

import importlib.util
import json
import math
import sys
import types
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pytest
from PIL import Image

from testforge.core.types import KIND_TO_TYPE_ID
from testforge.eval.multi_image_box_bench import generate_multi_image_box_suite


REPO_ROOT = Path(__file__).resolve().parent.parent
SCRIPT_PATH = REPO_ROOT / "scripts" / "eval_omni_v3_vs_v21.py"


def _load_eval_module():
    spec = importlib.util.spec_from_file_location("eval_omni_v3_vs_v21", SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["eval_omni_v3_vs_v21"] = mod
    spec.loader.exec_module(mod)
    return mod


ev = _load_eval_module()


# ---------------------------------------------------------------------------
# Mock Models & Synthetic Datasets
# ---------------------------------------------------------------------------


class MockOmniModel:
    """Deterministic mock supporting `decide_batch`, `box`, and `config` calibration params."""

    def __init__(
        self,
        *,
        logit_shift: float = 0.0,
        ex418_unpaid_logit: float = -3.0,
        box_map: Mapping[str, Mapping[str, Any]] | None = None,
        payload2_box: Sequence[float] | None = None,
        payload2_conf: float = 0.92,
        cal_config: Mapping[str, Any] | None = None,
        mm_correct_rate: float = 1.0,
    ):
        self.logit_shift = float(logit_shift)
        self.ex418_unpaid_logit = float(ex418_unpaid_logit)
        self.box_map = dict(box_map or {})
        self.payload2_box = list(payload2_box) if payload2_box is not None else [0.13, 0.6875, 0.455, 0.89062]
        self.payload2_conf = float(payload2_conf)
        self.mm_correct_rate = float(mm_correct_rate)
        self.config = types.SimpleNamespace(
            decision_config={
                "cal_a": list((cal_config or {}).get("text_cal_a", [0.4, 0.4, 0.7])),
                "cal_b": list((cal_config or {}).get("text_cal_b", [0.05, -0.4, 0.0])),
            },
            vision_cal_a=list((cal_config or {}).get("vision_cal_a", [0.85, 0.0, 0.02])),
            vision_cal_b=list((cal_config or {}).get("vision_cal_b", [-0.15, 0.0, 0.0])),
            audio_cal_a=list((cal_config or {}).get("audio_cal_a", [1.2, 0.0, 0.0])),
            audio_cal_b=list((cal_config or {}).get("audio_cal_b", [-0.15, 0.0, 0.0])),
            omni_cal_a=list((cal_config or {}).get("omni_cal_a", [0.5, 0.0, 0.5])),
            omni_cal_b=list((cal_config or {}).get("omni_cal_b", [0.0, 0.0, 0.0])),
        )
        self.decide_batch_calls: list[dict[str, Any]] = []
        self.box_calls: list[dict[str, Any]] = []

    def _softmax(self, logits: Sequence[float]) -> list[float]:
        arr = np.asarray(logits, dtype=np.float64)
        arr = arr - np.max(arr)
        ex = np.exp(arr)
        return (ex / np.sum(ex)).tolist()

    def decide_batch(
        self,
        requests: Sequence[Mapping[str, Any]],
        *,
        orders: int = 1,
        batch_size: int = 32,
        calibrate: bool = True,
        high_res: bool = False,
    ) -> list[dict[str, Any]]:
        self.decide_batch_calls.append(
            {"n": len(requests), "orders": orders, "batch_size": batch_size, "calibrate": calibrate, "high_res": high_res}
        )
        outs: list[dict[str, Any]] = []
        for idx, req in enumerate(requests):
            kind = req["kind"]
            q = str(req["question"])
            opts = req.get("options")
            if kind == "noul":
                if "unpaid" in q.lower():
                    lg = [self.ex418_unpaid_logit + self.logit_shift, 0.0]
                elif "not paid" in q.lower() or "outstanding" in q.lower() or "operating normally" in q.lower():
                    lg = [-2.8 + self.logit_shift, 0.0]
                elif "answer=no" in q.lower():
                    lg = [-2.2 + self.logit_shift, 0.0]
                else:
                    lg = [2.6 + self.logit_shift, 0.0]
                if calibrate:
                    lg_eff = [x / 1.5 for x in lg]
                else:
                    lg_eff = lg
                probs = self._softmax(lg_eff)
                outs.append(
                    {
                        "noul": probs[0],
                        "probabilities": {"true": probs[0], "false": probs[1]},
                        "logits": {"true": lg[0], "false": lg[1]},
                    }
                )
            elif kind == "score":
                keys = [str(i) for i in range(len(opts))] if isinstance(opts, list) else list(opts.keys())
                # Highest rubric level wins for visibility & urgency probes
                lg = [-1.2 + 0.8 * i + (self.logit_shift if i == len(keys) - 1 else 0.0) for i in range(len(keys))]
                lg_eff = [x / 1.3 for x in lg] if calibrate else lg
                probs = self._softmax(lg_eff)
                outs.append(
                    {
                        "score": keys[int(np.argmax(probs))],
                        "probabilities": {k: p for k, p in zip(keys, probs)},
                        "logits": {k: v for k, v in zip(keys, lg)},
                    }
                )
            else:
                keys = [str(i) for i in range(len(opts))] if isinstance(opts, list) else list(opts.keys())
                # Pick first key (e.g. "blue", "billing", "A") or tag-specified key
                target_k = keys[0]
                for k in keys:
                    if f"gold={k}" in q:
                        target_k = k
                        break
                if self.mm_correct_rate < 1.0 and (idx % 2 == 1) and len(keys) > 1:
                    target_k = keys[-1] if keys[-1] != target_k else keys[0]
                lg = [
                    (2.4 + self.logit_shift) if k == target_k else -0.4
                    for k in keys
                ]
                lg_eff = [x / 1.4 for x in lg] if calibrate else lg
                probs = self._softmax(lg_eff)
                outs.append(
                    {
                        "choice": keys[int(np.argmax(probs))],
                        "probabilities": {k: p for k, p in zip(keys, probs)},
                        "logits": {k: v for k, v in zip(keys, lg)},
                    }
                )
        return outs

    def box(
        self,
        state: Any,
        question: Any,
        *,
        images: Sequence[Any],
        assets: Mapping[str, Any] | None = None,
        high_res: bool = False,
    ) -> dict[str, Any]:
        self.box_calls.append(
            {
                "state": state,
                "question": question,
                "n_images": len(images),
                "asset_keys": sorted(assets.keys()) if assets else None,
                "high_res": high_res,
            }
        )
        if state == "<shelf_liquids>":
            b = self.payload2_box
            return {"top": b[0], "left": b[1], "bottom": b[2], "right": b[3], "confidence": self.payload2_conf}

        scene_p = str(images[0])
        for cid, pred in self.box_map.items():
            if cid in scene_p:
                b = pred["box"]
                return {"top": b[0], "left": b[1], "bottom": b[2], "right": b[3], "confidence": pred["confidence"]}
        return {"top": 0.1, "left": 0.1, "bottom": 0.3, "right": 0.3, "confidence": 0.05}


def _dummy_img(color: tuple[int, int, int] = (120, 140, 160)) -> Image.Image:
    return Image.new("RGB", (32, 32), color)


# ---------------------------------------------------------------------------
# 1. Path Remapping, Spark Triton Guard & CLI Parsing
# ---------------------------------------------------------------------------


def test_remap_bucket_path_and_manifest_portability(tmp_path: Path) -> None:
    spark_home = Path("/home/dgx_user")
    hub_path = "/home/ericlewis777_gmail_com/bucket/eval_harness/multi_image_box_sealed_v1/images/mib_0000_scene.png"
    remapped = ev.remap_bucket_path(hub_path, home_dir=spark_home)
    assert remapped == "/home/dgx_user/bucket/eval_harness/multi_image_box_sealed_v1/images/mib_0000_scene.png"

    tilde_remapped = ev.remap_bucket_path("~/bucket/foo/bar.jsonl", home_dir=spark_home)
    assert tilde_remapped == "/home/dgx_user/bucket/foo/bar.jsonl"

    local_path = "/tmp/custom_images/scene.png"
    assert ev.remap_bucket_path(local_path, home_dir=spark_home) == local_path

    # Manifest loader remaps both scene_path and exemplar_path
    manifest = tmp_path / "manifest_sealed_v1.jsonl"
    rec = {
        "case_id": "mib_sealed_v1_0000",
        "present": True,
        "gt_box": [0.1, 0.2, 0.4, 0.5],
        "distractor_boxes": [],
        "difficulty": "easy",
        "scene_path": hub_path,
        "exemplar_path": "/home/ericlewis777_gmail_com/bucket/eval_harness/multi_image_box_sealed_v1/images/mib_0000_ref.png",
        "state": "<scene_image>",
        "instructions": "Locate <ref_exemplar> inside <scene_image>.",
    }
    manifest.write_text(json.dumps(rec) + "\n", encoding="utf-8")
    loaded = ev.load_sealed_box_manifest(manifest, home_dir=spark_home)
    assert len(loaded) == 1
    assert loaded[0]["scene_path"].startswith("/home/dgx_user/bucket/")
    assert loaded[0]["exemplar_path"].startswith("/home/dgx_user/bucket/")


def test_spark_triton_guard_invokes_deregister(monkeypatch: pytest.MonkeyPatch) -> None:
    called_with: list[Any] = []

    class FakeRegistry:
        @staticmethod
        def deregister_op_overrides(*, disable_dsl_names: list[str]) -> None:
            called_with.append(disable_dsl_names)

    fake_torch = types.SimpleNamespace(_native=types.SimpleNamespace(registry=FakeRegistry()))
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    assert ev.apply_spark_triton_guard() is True
    assert called_with == [["triton"]]


def test_cli_arg_parser_defaults_and_suite_selection() -> None:
    ap = ev.build_arg_parser()
    args = ap.parse_args(["--candidate", "ericlewis/herb-omni-v3-pilot"])
    assert args.candidate == "ericlewis/herb-omni-v3-pilot"
    assert args.text_anchor == "ericlewis/herb-150m"
    assert args.text_anchor_rev == "6bff1d3c"
    assert args.arm == "gated_lora"
    assert args.suites == "all"
    assert args.mme_n == 600
    assert args.mmstar_n == 500
    assert args.adb_max == 1989
    assert args.seed == 20261201
    assert args.device == "cuda"

    assert ev.parse_suite_selection("all") == {"text", "box", "mm", "cal"}
    assert ev.parse_suite_selection("text,box") == {"text", "box"}
    with pytest.raises(ValueError):
        ev.parse_suite_selection("text,invalid_suite")


# ---------------------------------------------------------------------------
# 2. Deterministic Seed=20261201 Slicing & Parsers (Suite C)
# ---------------------------------------------------------------------------


def test_deterministic_seed_20261201_mme_mmstar_adb_slicing() -> None:
    # MME: deterministic shuffle + yes/no filtering
    mme_ds = [
        {"question_id": f"mme_{i}", "question": f"Is object {i} red?", "answer": ("Yes" if i % 2 == 0 else "No"), "image": _dummy_img()}
        for i in range(40)
    ]
    mme_ds.append({"question_id": "mme_bad", "question": "Invalid?", "answer": "Maybe", "image": _dummy_img()})

    s1 = ev.slice_mme_rows(mme_ds, n=12, seed=20261201)
    s2 = ev.slice_mme_rows(mme_ds, n=12, seed=20261201)
    s_other_seed = ev.slice_mme_rows(mme_ds, n=12, seed=42)
    assert [x.item_id for x in s1] == [x.item_id for x in s2]
    assert [x.item_id for x in s1] != [x.item_id for x in s_other_seed]
    assert len(s1) == 12
    assert all(x.kind == "noul" and x.option_keys == ("true", "false") for x in s1)
    assert all(x.item_id != "mme_bad" for x in s1)

    # MMStar: inline, multiline A./B./C./D., and (A)/(B)/(C)/(D) parsing + deterministic shuffle
    mmstar_ds = []
    for i in range(30):
        if i % 3 == 0:
            q = f"What is item {i}?\nOptions: A: cat, B: dog, C: bird, D: fish"
        elif i % 3 == 1:
            q = f"Identify shape {i}:\nA. circle\nB. square\nC. triangle\nD. star"
        else:
            q = f"Pick color {i}:\n(A) red\n(B) blue\n(C) green\n(D) yellow"
        mmstar_ds.append({"index": f"ms_{i}", "question": q, "answer": ["A", "B", "C", "D"][i % 4], "image": _dummy_img()})
    mmstar_ds.append({"index": "ms_unparseable", "question": "Open ended without choices", "answer": "A", "image": _dummy_img()})

    ms1 = ev.slice_mmstar_rows(mmstar_ds, n=10, seed=20261201)
    ms2 = ev.slice_mmstar_rows(mmstar_ds, n=10, seed=20261201)
    assert [x.item_id for x in ms1] == [x.item_id for x in ms2]
    assert len(ms1) == 10
    assert all(x.kind == "choice" and set(x.option_keys) == {"A", "B", "C", "D"} for x in ms1)
    assert all(x.item_id != "ms_unparseable" for x in ms1)

    # AudioDecisionBench-v0: record_json input.options + supervision.probabilities
    adb_ds = [
        {
            "id": f"adb_{i}",
            "audio": {"array": np.zeros(800, dtype=np.float32), "sampling_rate": 16000},
            "record_json": json.dumps(
                {
                    "id": f"adb_{i}",
                    "input": {
                        "state": f"Clip {i}",
                        "question": "Classify sound event.",
                        "options": {"speech": "Human speech", "music": "Musical instrument", "siren": "Emergency siren"},
                    },
                    "supervision": {
                        "probabilities": {"speech": 0.85, "music": 0.10, "siren": 0.05},
                    },
                }
            ),
        }
        for i in range(15)
    ]
    adb_items = ev.slice_adb_rows(adb_ds, max_rows=10)
    assert len(adb_items) == 10
    assert adb_items[0].benchmark == "adb_v0"
    assert adb_items[0].modality == "audio"
    assert adb_items[0].option_keys == ("speech", "music", "siren")
    assert adb_items[0].gold_label == "speech"
    assert math.isclose(sum(adb_items[0].gold_probs), 1.0, abs_tol=1e-9)
    assert math.isclose(adb_items[0].gold_probs[0], 0.85, abs_tol=1e-9)


# ---------------------------------------------------------------------------
# 3. Suite A, B, C End-to-End with Mocked Models
# ---------------------------------------------------------------------------


def test_suite_a_text_zero_regression_parity_and_optional_splits(tmp_path: Path) -> None:
    anchor = MockOmniModel(logit_shift=0.0)
    cand_exact = MockOmniModel(logit_shift=0.0)
    cand_drifted = MockOmniModel(logit_shift=0.25)

    # Optional v11_val JSONL split
    v11_path = tmp_path / "v11_val.jsonl"
    v11_records = [
        {
            "id": "r1",
            "workflow": "billing",
            "state": "Invoice #10 was paid.",
            "questions": {"q1": {"type": "choice", "instructions": "Route? gold=a", "criteria": {"a": "A", "b": "B"}}},
            "gold": {"q1": {"type": "choice", "choice": "a", "probabilities": {"a": 1.0, "b": 0.0}}},
        },
        {
            "id": "r2",
            "workflow": "ops",
            "state": "Disk healthy.",
            "questions": {"q2": {"type": "noul", "instructions": "Is disk ok?"}},
            "gold": {"q2": {"type": "noul", "noul": 1.0}},
        },
    ]
    v11_path.write_text("\n".join(json.dumps(r) for r in v11_records) + "\n", encoding="utf-8")

    res_exact = ev.suite_text_zero_regression(cand_exact, anchor, v11_val_path=v11_path)
    assert res_exact["max_abs_logit_diff"] == 0.0
    assert res_exact["max_abs_prob_diff"] == 0.0
    assert res_exact["ex418"]["all_4_correct"] is True
    assert res_exact["ex418"]["passed_unpaid_bar"] is True
    assert res_exact["sky_color"]["passed"] is True
    assert res_exact["optional_splits"]["v11_val"]["candidate"]["acc"] == 1.0
    assert res_exact["optional_splits"]["v11_val"]["drop_pp"] == 0.0

    res_drift = ev.suite_text_zero_regression(cand_drifted, anchor)
    assert res_drift["max_abs_logit_diff"] == pytest.approx(0.25, abs=1e-6)
    assert res_drift["max_abs_prob_diff"] > 0.0


def test_suite_b_multi_image_box_sealed_and_payload2_canary(tmp_path: Path) -> None:
    cases = generate_multi_image_box_suite(tmp_path, n_present=9, n_absent=3, seed=20261201, split="unit_v1")
    manifest_path = tmp_path / "manifest_unit_v1.jsonl"

    oracle_map = {
        c.case_id: ({"box": c.gt_box, "confidence": 0.96} if c.present else {"box": [0.0, 0.0, 0.1, 0.1], "confidence": 0.04})
        for c in cases
    }
    model = MockOmniModel(box_map=oracle_map)
    res = ev.suite_multi_image_box(model, manifest_path=manifest_path)

    assert res["n_cases"] == 12
    assert res["sealed"]["acc50"] == 1.0
    assert res["sealed"]["acc75"] == 1.0
    assert res["sealed"]["point_acc"] == 1.0
    assert res["sealed"]["absent_fp_rate"] == 0.0
    assert res["payload2_canary"]["assets"] == ["shelf_liquids", "water_molecule", "jev_ph", "ghs02"]
    assert res["payload2_canary"]["iou"] == 1.0
    assert res["payload2_canary"]["point_in_gt"] is True
    assert res["payload2_canary"]["acc50"] is True
    assert res["payload2_canary"]["has_water_noul"] > 0.5


def test_suite_c_mm_ood_collects_uncalibrated_raw_logits() -> None:
    model = MockOmniModel()
    mme_ds = [
        {"question_id": f"m{i}", "question": ("Is sky blue?" if i % 2 == 0 else "Is sky green? answer=no"), "answer": ("yes" if i % 2 == 0 else "no"), "image": _dummy_img()}
        for i in range(10)
    ]
    mmstar_ds = [
        {"index": f"s{i}", "question": "Pick A gold=A\nOptions: A: one, B: two, C: three, D: four", "answer": "A", "image": _dummy_img()}
        for i in range(8)
    ]
    adb_ds = [
        {
            "id": f"a{i}",
            "audio": {"array": np.zeros(400, dtype=np.float32), "sampling_rate": 16000},
            "record_json": json.dumps(
                {
                    "id": f"a{i}",
                    "input": {"question": "Pick speech gold=speech", "options": {"speech": "s", "music": "m"}},
                    "supervision": {"probabilities": {"speech": 1.0, "music": 0.0}},
                }
            ),
        }
        for i in range(6)
    ]

    res = ev.suite_mm_ood(
        model,
        mme_n=10,
        mmstar_n=8,
        adb_max=6,
        seed=20261201,
        mme_dataset=mme_ds,
        mmstar_dataset=mmstar_ds,
        adb_dataset=adb_ds,
    )
    assert res["benchmarks"]["mme"]["n"] == 10
    assert res["benchmarks"]["mmstar"]["n"] == 8
    assert res["benchmarks"]["adb_v0"]["n"] == 6
    assert res["macro_acc"] == 1.0
    # Verify calibrate=False was used during raw logit extraction
    assert all(call["calibrate"] is False for call in model.decide_batch_calls)
    assert set(res["_raw_by_modality"].keys()) == {"vision", "audio"}
    assert len(res["_raw_by_modality"]["vision"]["logits"]) == 18
    assert len(res["_raw_by_modality"]["audio"]["logits"]) == 6


# ---------------------------------------------------------------------------
# 4. Suite D — Pure FP64 Calibration, ECE & Unified vs Modality-Specific Math
# ---------------------------------------------------------------------------


def test_suite_d_unified_vs_modality_specific_calibration_fp64() -> None:
    # Construct overconfident raw logits (accuracy=80%, raw softmax conf ~98%)
    # With T = exp(0.8) ~ 2.2255, softmax([4.0, 0.0] / T) -> ~0.858, drastically lowering NLL/Brier/ECE!
    def _make_overconfident_split(n: int = 50, q_type: int = 0) -> dict[str, Any]:
        logits: list[list[float]] = []
        targets: list[list[float]] = []
        q_types: list[int] = []
        for i in range(n):
            logits.append([4.0, 0.0])
            # 80% correct, 20% wrong -> true accuracy = 0.80
            targets.append([1.0, 0.0] if i % 5 != 0 else [0.0, 1.0])
            q_types.append(q_type)
        return {"logits": logits, "targets": targets, "q_types": q_types}

    raw_by_mod = {
        "vision": _make_overconfident_split(50, KIND_TO_TYPE_ID["choice"]),
        "audio": _make_overconfident_split(50, KIND_TO_TYPE_ID["choice"]),
        "text": _make_overconfident_split(50, KIND_TO_TYPE_ID["choice"]),
    }

    # Exact optimal log-temperature for 80% accuracy on logit diff 4.0:
    # sigmoid(4/T) = 0.8 -> 4/T = ln(4) = 1.38629 -> T = 2.88539 -> a = ln(T) = 1.05966
    a_opt = math.log(4.0 / math.log(4.0))
    cal_params = {
        "text_cal_a": [a_opt, a_opt, a_opt],
        "text_cal_b": [0.0, 0.0, 0.0],
        # Modality-specific gives Vision a slightly sharper T<1 (a=-0.4) to test gap + T<1 flag
        "vision_cal_a": [-0.4, 0.0, 0.0],
        "vision_cal_b": [0.0, 0.0, 0.0],
        "audio_cal_a": [a_opt, a_opt, a_opt],
        "audio_cal_b": [0.0, 0.0, 0.0],
    }

    res = ev.suite_unified_calibration(raw_by_mod, cal_params)
    uncal = res["regimes"]["uncalibrated"]["macro"]
    unified = res["regimes"]["unified_text_temp"]["macro"]
    specific = res["regimes"]["modality_specific_temp"]["macro"]

    # Accuracy is strictly invariant to positive temperature scaling
    assert uncal["accuracy"] == pytest.approx(0.80, abs=1e-6)
    assert unified["accuracy"] == pytest.approx(0.80, abs=1e-6)
    assert specific["accuracy"] == pytest.approx(0.80, abs=1e-6)

    # Unified text temperature calibrates 80% split to ~0.000 ECE and ~0.000 conf_minus_acc
    assert unified["ece"] < 0.005
    assert abs(unified["conf_minus_acc"]) < 0.005
    assert unified["nll"] < uncal["nll"]
    assert unified["brier"] < uncal["brier"]

    # Vision T<1 flag detected & worsens modality-specific vision conf_minus_acc
    assert res["t_lt_1_flags"]["vision_cal_a"] is True
    assert res["t_lt_1_flags"]["text_cal_a"] is False
    assert res["regimes"]["modality_specific_temp"]["by_modality"]["vision"]["conf_minus_acc"] > 0.15


# ---------------------------------------------------------------------------
# 5. Pure GO/NO-GO Gate Evaluator (Both Arms + All Failure Modes)
# ---------------------------------------------------------------------------


def _make_passing_reports() -> tuple[dict[str, Any], dict[str, Any]]:
    v21_report = {
        "benchmarks": {
            "mme": {"accuracy": 0.78},
            "mmstar": {"accuracy": 0.44},
            "adb_v0": {"accuracy": 0.72},
        },
        "box_acc50": 0.2833,
        "v11_val_acc": 0.860,
    }
    v3_report = {
        "candidate_ref": "ericlewis/herb-omni-v3@pilot1",
        "text_anchor_ref": "ericlewis/herb-150m@6bff1d3c",
        "v21_baseline_ref": "mm_v211_ood_crossgrade.json",
        "arm": "gated_lora",
        "suites": {
            "text_zero_regression": {
                "n_probes": 10,
                "probe_acc": 1.0,
                "max_abs_logit_diff": 0.0,
                "max_abs_prob_diff": 0.0,
                "ex418": {
                    "unpaid_p_true": 0.05,
                    "paid_p_true": 0.96,
                    "not_paid_p_true": 0.04,
                    "outstanding_p_true": 0.06,
                    "all_4_correct": True,
                    "passed_unpaid_bar": True,
                },
                "sky_color": {"passed": True, "sky_choice": "blue", "sky_p_blue": 0.95},
                "optional_splits": {
                    "v11_val": {
                        "candidate": {"n": 500, "acc": 0.858, "nll": 0.35, "brier": 0.19},
                        "anchor": {"n": 500, "acc": 0.860, "nll": 0.34, "brier": 0.19},
                        "acc_delta_pp": -0.2,
                        "drop_pp": 0.2,
                    }
                },
            },
            "multi_image_box": {
                "sealed": {
                    "n_present": 120,
                    "n_absent": 30,
                    "acc50": 0.72,
                    "acc75": 0.55,
                    "point_acc": 0.84,
                    "miou": 0.68,
                    "distractor_confusion_rate": 0.08,
                    "absent_fp_rate": 0.05,
                    "conf_mae": 0.11,
                },
                "payload2_canary": {
                    "iou": 0.74,
                    "point_in_gt": True,
                    "acc50": True,
                    "box_confidence": 0.91,
                    "has_water_noul": 0.94,
                },
            },
            "mm_ood": {
                "seed": 20261201,
                "macro_acc": 0.656667,
                "benchmarks": {
                    "mme": {"n": 600, "accuracy": 0.79, "nll": 0.45, "brier": 0.28, "ece": 0.04},
                    "mmstar": {"n": 500, "accuracy": 0.46, "nll": 1.12, "brier": 0.62, "ece": 0.05},
                    "adb_v0": {"n": 1989, "accuracy": 0.72, "nll": 0.78, "brier": 0.40, "ece": 0.04},
                },
            },
            "unified_calibration": {
                "regimes": {
                    "uncalibrated": {
                        "macro": {"total_n": 3089, "nll": 0.82, "brier": 0.44, "ece": 0.09, "conf_minus_acc": 0.09},
                        "by_modality": {},
                    },
                    "unified_text_temp": {
                        "macro": {
                            "total_n": 3089,
                            "nll": 0.65,
                            "brier": 0.36,
                            "ece": 0.038,
                            "conf_minus_acc": 0.02,
                            "max_conf_minus_acc": 0.04,
                        },
                        "by_modality": {
                            "vision": {"n": 1100, "nll": 0.62, "brier": 0.35, "ece": 0.036, "conf_minus_acc": 0.02},
                            "audio": {"n": 1989, "nll": 0.68, "brier": 0.37, "ece": 0.040, "conf_minus_acc": 0.02},
                        },
                    },
                    "modality_specific_temp": {
                        "macro": {"total_n": 3089, "nll": 0.64, "brier": 0.355, "ece": 0.034, "conf_minus_acc": 0.015},
                        "by_modality": {},
                    },
                },
                "modality_temp_gap": {
                    "ece_gap_unified_minus_specific": 0.004,
                    "nll_gap_unified_minus_specific": 0.01,
                    "brier_gap_unified_minus_specific": 0.005,
                    "gap_closed": True,
                },
            },
        },
    }
    return v3_report, v21_report


def test_gates_go_for_gated_lora_and_full_unfreeze() -> None:
    v3, v21 = _make_passing_reports()

    g_lora = ev.evaluate_omni_v3_gates(v3, v21, arm="gated_lora")
    assert g_lora["verdict"] == "GO"
    assert g_lora["passed_count"] == 4
    assert g_lora["failed_count"] == 0

    g_full = ev.evaluate_omni_v3_gates(v3, v21, arm="full_unfreeze")
    assert g_full["verdict"] == "GO"
    assert g_full["passed_count"] == 4

    # Gate 2 also passes via +30pp lift over v2.1 zero-shot (0.2833 + 0.30 = 0.5833 -> 0.59 passes!)
    v3["suites"]["multi_image_box"]["sealed"]["acc50"] = 0.59
    g_lift = ev.evaluate_omni_v3_gates(v3, v21, arm="gated_lora")
    assert g_lift["verdict"] == "GO"


def test_gates_nogo_modes_across_all_4_gates() -> None:
    # 1a. gated_lora fails if max_abs_logit_diff > 1e-5
    v3, v21 = _make_passing_reports()
    v3["suites"]["text_zero_regression"]["max_abs_logit_diff"] = 2e-4
    g = ev.evaluate_omni_v3_gates(v3, v21, arm="gated_lora")
    assert g["verdict"] == "NO-GO"
    assert any(c["name"] == "text_zero_regression" and not c["passed"] for c in g["checks"])

    # 1b. full_unfreeze fails if v11_val drops > 0.3pp OR ex418_unpaid > 0.25
    v3, v21 = _make_passing_reports()
    v3["suites"]["text_zero_regression"]["optional_splits"]["v11_val"]["drop_pp"] = 0.45
    g = ev.evaluate_omni_v3_gates(v3, v21, arm="full_unfreeze")
    assert g["verdict"] == "NO-GO"
    assert any(c["name"] == "text_zero_regression" and not c["passed"] for c in g["checks"])

    v3, v21 = _make_passing_reports()
    v3["suites"]["text_zero_regression"]["ex418"]["unpaid_p_true"] = 0.31
    g = ev.evaluate_omni_v3_gates(v3, v21, arm="full_unfreeze")
    assert g["verdict"] == "NO-GO"

    # 2. multi_image_box_lift fails on absent_fp > 0.10 or Payload 2 IoU < 0.50 or low acc50
    v3, v21 = _make_passing_reports()
    v3["suites"]["multi_image_box"]["sealed"]["absent_fp_rate"] = 0.15
    assert ev.evaluate_omni_v3_gates(v3, v21, arm="gated_lora")["verdict"] == "NO-GO"

    v3, v21 = _make_passing_reports()
    v3["suites"]["multi_image_box"]["payload2_canary"]["iou"] = 0.42
    assert ev.evaluate_omni_v3_gates(v3, v21, arm="gated_lora")["verdict"] == "NO-GO"

    v3, v21 = _make_passing_reports()
    v3["suites"]["multi_image_box"]["sealed"]["acc50"] = 0.50
    assert ev.evaluate_omni_v3_gates(v3, v21, arm="gated_lora")["verdict"] == "NO-GO"

    # 3. mm_parity_or_lift fails if single benchmark drops > 1.0pp OR macro < v2.1
    v3, v21 = _make_passing_reports()
    v3["suites"]["mm_ood"]["benchmarks"]["adb_v0"]["accuracy"] = 0.705  # -1.5pp vs 0.72
    g = ev.evaluate_omni_v3_gates(v3, v21, arm="gated_lora")
    assert g["verdict"] == "NO-GO"
    assert any(c["name"] == "mm_parity_or_lift" and not c["passed"] for c in g["checks"])

    v3, v21 = _make_passing_reports()
    # All within -1.0pp, but macro drops below v2.1
    v3["suites"]["mm_ood"]["benchmarks"]["mme"]["accuracy"] = 0.775
    v3["suites"]["mm_ood"]["benchmarks"]["mmstar"]["accuracy"] = 0.435
    v3["suites"]["mm_ood"]["benchmarks"]["adb_v0"]["accuracy"] = 0.715
    g = ev.evaluate_omni_v3_gates(v3, v21, arm="gated_lora")
    assert g["verdict"] == "NO-GO"

    # 4. unified_calibration fails if macro ECE > 0.06 OR OOD conf_minus_acc > +0.08
    v3, v21 = _make_passing_reports()
    v3["suites"]["unified_calibration"]["regimes"]["unified_text_temp"]["macro"]["ece"] = 0.075
    assert ev.evaluate_omni_v3_gates(v3, v21, arm="gated_lora")["verdict"] == "NO-GO"

    v3, v21 = _make_passing_reports()
    v3["suites"]["unified_calibration"]["regimes"]["unified_text_temp"]["macro"]["max_conf_minus_acc"] = 0.11
    g = ev.evaluate_omni_v3_gates(v3, v21, arm="gated_lora")
    assert g["verdict"] == "NO-GO"
    assert any(c["name"] == "unified_calibration" and not c["passed"] for c in g["checks"])


# ---------------------------------------------------------------------------
# 6. Markdown Comparison Table Renderer & End-to-End CLI Smoke
# ---------------------------------------------------------------------------


def test_render_omni_v3_markdown_includes_all_tables() -> None:
    v3, v21 = _make_passing_reports()
    v3["v21_baseline"] = v21
    v3["gates"] = ev.evaluate_omni_v3_gates(v3, v21, arm="gated_lora")

    md = ev.render_omni_v3_markdown(v3)
    assert "# Herb-Omni v3 (No-Bridge) vs v2.1 Eval Scorecard — **GO**" in md
    assert "## GO / NO-GO Release Gates" in md
    assert "`text_zero_regression`" in md
    assert "`multi_image_box_lift`" in md
    assert "`mm_parity_or_lift`" in md
    assert "`unified_calibration`" in md
    assert "## Suite A: Text Zero-Regression" in md
    assert "## Suite B: Multi-Image Cross-Reference `box`" in md
    assert "## Suite C: Multimodal Understanding OOD" in md
    assert "## Suite D: Unified Single-Temperature vs Modality-Specific Calibration" in md
    assert "Modality-Temp Gap" in md


def test_main_cli_end_to_end_with_mocked_models(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cases = generate_multi_image_box_suite(tmp_path / "box_suite", n_present=4, n_absent=2, seed=7, split="tiny")
    manifest = tmp_path / "box_suite" / "manifest_tiny.jsonl"
    oracle_map = {
        c.case_id: ({"box": c.gt_box, "confidence": 0.95} if c.present else {"box": [0, 0, 0.1, 0.1], "confidence": 0.05})
        for c in cases
    }

    baseline_path = tmp_path / "v21_baseline.json"
    baseline_path.write_text(
        json.dumps(
            {
                "benchmarks": {"mme": {"accuracy": 0.80}, "mmstar": {"accuracy": 0.50}, "adb_v0": {"accuracy": 0.70}},
                "box_acc50": 0.2833,
            }
        ),
        encoding="utf-8",
    )

    cand_model = MockOmniModel(
        logit_shift=2.5,
        ex418_unpaid_logit=-6.5,
        box_map=oracle_map,
        cal_config={"text_cal_a": [0.0, 0.0, 0.0], "text_cal_b": [0.0, 0.0, 0.0]},
    )
    anchor_model = MockOmniModel(logit_shift=2.5, ex418_unpaid_logit=-6.5)

    def _fake_load(ref: str, *, revision: str | None = None, device: str = "cuda"):
        return anchor_model if "herb-150m" in ref else cand_model

    monkeypatch.setattr(ev, "load_herb_model", _fake_load)
    monkeypatch.setattr(ev, "unload_herb_model", lambda m: None)

    out_json = tmp_path / "report.json"
    out_md = tmp_path / "report.md"
    rc = ev.main(
        [
            "--candidate",
            "local/herb-omni-v3-pilot",
            "--v21-baseline-json",
            str(baseline_path),
            "--arm",
            "gated_lora",
            "--suites",
            "text,box",
            "--sealed-box-manifest",
            str(manifest),
            "--out",
            str(out_json),
            "--markdown-out",
            str(out_md),
        ]
    )
    assert rc == 0
    assert out_json.is_file()
    assert out_md.is_file()
    data = json.loads(out_json.read_text(encoding="utf-8"))
    assert data["schema_version"] == "omni_v3_vs_v21_eval_v1"
    assert data["gates"]["verdict"] == "GO"
    assert data["suites"]["text_zero_regression"]["max_abs_logit_diff"] == 0.0
    assert data["suites"]["multi_image_box"]["sealed"]["acc50"] == 1.0
    # Private `_raw_*` payloads must be stripped from persisted JSON
    assert "_raw_text_cal" not in data["suites"]["text_zero_regression"]


def test_extract_v21_baselines_real_mm_v211_ood_crossgrade_schema() -> None:
    """Verify exact compatibility with vp-evals's `mm_v211_ood_crossgrade.json` schema."""
    crossgrade = {
        "timestamp_utc": "2026-12-01T01:01:53Z",
        "models": {
            "omni_bf16": {
                "repo": "ericlewis/herb-omni@c9a286e3",
                "evals": {
                    "mme_ood_vision_noul": {"v211_staged": {"n": 600, "accuracy": 0.49167}},
                    "mmstar_ood_vision_choice": {"v211_staged": {"n": 500, "accuracy": 0.288}},
                    "adb_v0_full_audio": {"v211_staged": {"n": 1989, "accuracy": 0.37607}},
                },
            }
        },
    }
    base = ev.extract_v21_baselines(crossgrade)
    assert base["mme_acc"] == pytest.approx(0.49167)
    assert base["mmstar_acc"] == pytest.approx(0.288)
    assert base["adb_v0_acc"] == pytest.approx(0.37607)
    assert base["mm_macro_acc"] == pytest.approx((0.49167 + 0.288 + 0.37607) / 3.0, abs=1e-5)
    assert base["box_acc50"] == pytest.approx(0.2833)


def test_predict_box_single_fallback_and_formats() -> None:
    class PredictOnlyModel:
        def predict(self, state: Any, questions: Mapping[str, Any], *, images: Sequence[Any] = ()) -> dict[str, Any]:
            return {"answers": {"locate": {"box": [0.1, 0.2, 0.4, 0.6], "confidence": 0.88}}}

    out = ev.predict_box_single(PredictOnlyModel(), "<scene>", "Locate <ref>", images=["a.png", "b.png"])
    assert out["box"] == [0.1, 0.2, 0.4, 0.6]
    assert out["confidence"] == pytest.approx(0.88)

    # Dict-nested box format
    norm = ev._normalize_box_output({"box": {"top": 0.2, "left": 0.3, "bottom": 0.5, "right": 0.7, "confidence": 0.77}})
    assert norm["box"] == [0.2, 0.3, 0.5, 0.7]
    assert norm["confidence"] == pytest.approx(0.77)


def test_main_cli_all_4_suites_end_to_end(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cases = generate_multi_image_box_suite(tmp_path / "box_suite", n_present=4, n_absent=2, seed=11, split="tiny")
    manifest = tmp_path / "box_suite" / "manifest_tiny.jsonl"
    oracle_map = {
        c.case_id: ({"box": c.gt_box, "confidence": 0.95} if c.present else {"box": [0, 0, 0.1, 0.1], "confidence": 0.05})
        for c in cases
    }

    baseline_path = tmp_path / "mm_v211_ood_crossgrade.json"
    baseline_path.write_text(
        json.dumps(
            {
                "models": {
                    "omni_bf16": {
                        "evals": {
                            "mme_ood_vision_noul": {"v211_staged": {"n": 600, "accuracy": 0.49167}},
                            "mmstar_ood_vision_choice": {"v211_staged": {"n": 500, "accuracy": 0.288}},
                            "adb_v0_full_audio": {"v211_staged": {"n": 1989, "accuracy": 0.37607}},
                        }
                    }
                }
            }
        ),
        encoding="utf-8",
    )

    cand_model = MockOmniModel(
        logit_shift=2.5,
        ex418_unpaid_logit=-6.5,
        box_map=oracle_map,
        cal_config={"text_cal_a": [0.0, 0.0, 0.0], "text_cal_b": [0.0, 0.0, 0.0]},
    )
    anchor_model = MockOmniModel(logit_shift=2.5, ex418_unpaid_logit=-6.5)

    def _fake_load(ref: str, *, revision: str | None = None, device: str = "cuda"):
        return anchor_model if "herb-150m" in ref else cand_model

    mme_ds = [
        {"question_id": f"m{i}", "question": "Is sky blue?", "answer": "yes", "image": _dummy_img()}
        for i in range(6)
    ]
    mmstar_ds = [
        {"index": f"s{i}", "question": "Pick A gold=A\nOptions: A: one, B: two, C: three, D: four", "answer": "A", "image": _dummy_img()}
        for i in range(6)
    ]
    adb_ds = [
        {
            "id": f"a{i}",
            "audio": {"array": np.zeros(400, dtype=np.float32), "sampling_rate": 16000},
            "record_json": json.dumps(
                {
                    "id": f"a{i}",
                    "input": {"question": "Pick speech gold=speech", "options": {"speech": "s", "music": "m"}},
                    "supervision": {"probabilities": {"speech": 1.0, "music": 0.0}},
                }
            ),
        }
        for i in range(6)
    ]

    orig_suite_mm = ev.suite_mm_ood

    def _mocked_suite_mm(model: Any, **kwargs: Any) -> dict[str, Any]:
        return orig_suite_mm(model, mme_dataset=mme_ds, mmstar_dataset=mmstar_ds, adb_dataset=adb_ds, **kwargs)

    monkeypatch.setattr(ev, "load_herb_model", _fake_load)
    monkeypatch.setattr(ev, "unload_herb_model", lambda m: None)
    monkeypatch.setattr(ev, "suite_mm_ood", _mocked_suite_mm)

    out_json = tmp_path / "all_suites.json"
    out_md = tmp_path / "all_suites.md"
    rc = ev.main(
        [
            "--candidate",
            "local/herb-omni-v3-pilot",
            "--v21-baseline-json",
            str(baseline_path),
            "--arm",
            "gated_lora",
            "--suites",
            "all",
            "--sealed-box-manifest",
            str(manifest),
            "--mme-n",
            "6",
            "--mmstar-n",
            "6",
            "--adb-max",
            "6",
            "--out",
            str(out_json),
            "--markdown-out",
            str(out_md),
        ]
    )
    assert rc == 0
    data = json.loads(out_json.read_text(encoding="utf-8"))
    assert set(data["suites"].keys()) == {"text_zero_regression", "multi_image_box", "mm_ood", "unified_calibration"}
    assert data["gates"]["total_checked"] == 4
    assert data["gates"]["passed_count"] == 4
    assert data["gates"]["verdict"] == "GO"
    assert "_raw_by_modality" not in data["suites"]["mm_ood"]
    assert "_raw_by_benchmark" not in data["suites"]["mm_ood"]
    md_text = out_md.read_text(encoding="utf-8")
    assert "## Suite D: Unified Single-Temperature vs Modality-Specific Calibration" in md_text


# ---------------------------------------------------------------------------
# 7. Native `omni_v3_trainable.safetensors` Adapter & Arm C Gate Coverage
# ---------------------------------------------------------------------------


def test_is_omni_v3_trainable_dir_detection(tmp_path: Path) -> None:
    d = tmp_path / "armA_gated_lora_r32"
    d.mkdir()
    assert not ev.is_omni_v3_trainable_dir(d)
    (d / "config.json").write_text("{}", encoding="utf-8")
    assert not ev.is_omni_v3_trainable_dir(d)
    (d / "omni_v3_trainable.safetensors").write_bytes(b"stub")
    assert ev.is_omni_v3_trainable_dir(d)
    assert ev.is_omni_v3_trainable_dir(d / "omni_v3_trainable.safetensors")
    assert not ev.is_omni_v3_trainable_dir("ericlewis/herb-omni")

    # Wave 2 compact adapter dir (no config.json, only omni_v3_wave2_report.json + safetensors)
    d2 = tmp_path / "w2_cont_r64_hi256_noul15"
    d2.mkdir()
    (d2 / "omni_v3_trainable.safetensors").write_bytes(b"stub")
    (d2 / "omni_v3_wave2_report.json").write_text(
        json.dumps({"config": {"lora_rank": 64, "lora_alpha": 64.0, "highres_image_tokens": 256}}),
        encoding="utf-8",
    )
    assert ev.is_omni_v3_trainable_dir(d2)
    cfg = ev._resolve_omni_v3_config_dict(d2, {"backbone.layers.0.q_proj.lora_A": np.zeros((64, 768))})
    assert cfg["fusion_mode"] == "early_inline"
    assert cfg["modality_lora"]["rank"] == 64
    assert cfg["modality_lora"]["alpha"] == 64.0
    assert cfg["highres_box_tokens"] == 256


def test_omni_v3_adapter_media_normalization_and_resample() -> None:
    adapter = ev.HerbOmniV3EvalAdapter(
        model=None,
        base_model=type("B", (), {"config": {}})(),
        tokenizer=None,
        preproc_mod=None,
        device="cpu",
    )
    # Existing placeholders bound in order (Payload 2 style)
    st, imgs, auds = adapter._normalize_media_inputs(
        "<shelf_liquids>",
        "Does <shelf_liquids> contain <water_molecule>?",
        images=[_dummy_img(), _dummy_img()],
    )
    assert st == "<shelf_liquids>"
    assert [k for k, _ in imgs] == ["shelf_liquids", "water_molecule"]
    assert auds == []

    # Missing placeholders auto-prepended + audio resampling 48kHz -> 16kHz
    wav_48k = np.linspace(-1.0, 1.0, 480, dtype=np.float32)
    st2, imgs2, auds2 = adapter._normalize_media_inputs(
        "Listen carefully.",
        "What sound is heard?",
        images=_dummy_img(),
        audio=wav_48k,
        sampling_rate=48000,
    )
    assert "<image>" in st2 and "<audio>" in st2
    assert [k for k, _ in imgs2] == ["image"]
    assert len(auds2) == 1 and auds2[0][0] == "audio"
    resamp = ev._resample_audio_16k(auds2[0][1], auds2[0][2])
    assert resamp.shape == (160,)


def test_omni_v3_adapter_box_wires_all_raw_vision_skips_and_full_bidir() -> None:
    import torch

    captured: dict[str, Any] = {}

    class _FakeSpan:
        def __init__(self, key: str) -> None:
            self.key = key

    class _FakeModel:
        def forward_inline(self, **kwargs: Any) -> dict[str, Any]:
            captured.update(kwargs)
            return {
                "box_output": {
                    "box": torch.tensor([0.1, 0.2, 0.5, 0.8]),
                    "confidence": torch.tensor(0.91),
                }
            }

    class _FakeTok:
        def encode(self, text: str, add_special_tokens: bool = True) -> list[int]:
            return list(range(1, min(32, len(text.split()) + 3)))

    adapter = ev.HerbOmniV3EvalAdapter(
        model=_FakeModel(),
        base_model=type("B", (), {"config": {}})(),
        tokenizer=_FakeTok(),
        preproc_mod=None,
        device=torch.device("cpu"),
    )

    encoded_calls: list[tuple[str, bool]] = []

    def _fake_encode(img: Any, key: str, *, high_res: bool) -> tuple[Any, Any]:
        encoded_calls.append((key, high_res))
        return _FakeSpan(key), torch.zeros(4, 8)

    adapter._encode_image = _fake_encode  # type: ignore[method-assign]

    fixture = ev.build_payload2_canary_fixture()
    out = adapter.box(
        fixture["state"],
        fixture["locate_instructions"],
        assets=fixture["assets"],
    )
    assert out["box"] == pytest.approx([0.1, 0.2, 0.5, 0.8])
    assert out["confidence"] == pytest.approx(0.91)
    # Target is high_res=True, referenced exemplar is high_res=False, unreferenced distractors excluded
    assert encoded_calls == [("shelf_liquids", True), ("water_molecule", False)]
    # CRITICAL (#282): BOTH target AND exemplar raw_vision_skips passed + full-bidirectional attention_mask=None
    assert set(captured["raw_vision_skips"].keys()) == {"shelf_liquids", "water_molecule"}
    assert captured["target_box_key"] == "shelf_liquids"
    assert captured["attention_mask"] is None


def test_evaluate_omni_v3_gates_supports_ultravbert_warmstart() -> None:
    v3, v21 = _make_passing_reports()
    g_pass = ev.evaluate_omni_v3_gates(v3, v21, arm="ultravbert_warmstart")
    assert g_pass["verdict"] == "GO"
    text_gate = next(c for c in g_pass["checks"] if c["name"] == "text_zero_regression")
    assert text_gate["passed"] is True
    assert text_gate["arm"] == "ultravbert_warmstart"

    v3_fail, v21_fail = _make_passing_reports()
    v3_fail["suites"]["text_zero_regression"]["max_abs_logit_diff"] = 1e-3
    g_fail = ev.evaluate_omni_v3_gates(v3_fail, v21_fail, arm="ultravbert_warmstart")
    assert g_fail["verdict"] == "NO-GO"


