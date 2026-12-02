"""Unit tests for Diagnostic 1: Sealed Invariance, Repeatability & Counterfactual Suite (#1300)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

import eval_invariance_stress_v1 as inv
from testforge.eval.eval_firewall import audit_training_rows, build_firewall_index


def test_build_split_rows_schema_and_disjointness() -> None:
    gate = inv.build_split_rows(split="sealed_gate", per_area=4, seed=20261202)
    cal = inv.build_split_rows(split="calibration_split", per_area=2, seed=20261202)

    assert len(gate) == 4 * 5 * 9
    assert len(cal) == 2 * 5 * 9

    gate_fids = {r["family_id"] for r in gate}
    cal_fids = {r["family_id"] for r in cal}
    assert gate_fids.isdisjoint(cal_fids)
    assert all(fid.startswith("gate_") for fid in gate_fids)
    assert all(fid.startswith("cal_") for fid in cal_fids)

    # All 3 typed modes (choice, noul, score) and all 5 areas covered
    assert {r["kind"] for r in gate} == {"choice", "noul", "score"}
    assert {r["area"] for r in gate} == set(inv.AREAS)

    # Verify per-family invariants: genuine choice slot permutation, rename, repeat, CF gold flip
    by_fam: dict[str, dict[str, dict]] = {}
    for r in gate:
        by_fam.setdefault(r["family_id"], {})[r["view_id"]] = r

    for fid, views in by_fam.items():
        assert set(views.keys()) == {
            "base",
            "repeat_base",
            "shuffle_1",
            "shuffle_2",
            "shuffle_3",
            "option_rename",
            "paraphrase",
            "uuid_noise",
            "counterfactual",
        }
        base = views["base"]
        rep = views["repeat_base"]
        cf = views["counterfactual"]
        assert rep["state"] == base["state"]
        assert rep["question"] == base["question"]
        assert rep["options"] == base["options"]
        assert cf["gold_id"] != base["gold_id"], f"{fid} counterfactual did not flip gold_id"

        if base["kind"] == "choice":
            # Choice shuffles must genuinely permute slot_key -> text (respecting sorted key order)
            base_opt_a = base["options"]["A"]
            shuf_opt_as = [views[f"shuffle_{k}"]["options"]["A"] for k in (1, 2, 3)]
            assert len({base_opt_a, *shuf_opt_as}) == 4
            # Option rename switches A/B/C/D -> 1/2/3/4 while preserving choice_id mapping
            ren = views["option_rename"]
            assert list(ren["options"].keys()) == ["1", "2", "3", "4"]
            assert set(ren["slot_to_choice_id"].values()) == set(base["slot_to_choice_id"].values())
        elif base["kind"] == "score":
            # Ordinal scale order must stay strictly preserved across shuffles and rename
            assert list(views["shuffle_1"]["options"].keys()) == list(base["options"].keys())
            ren_keys = list(views["option_rename"]["options"].keys())
            assert ren_keys != list(base["options"].keys())
            assert list(views["option_rename"]["slot_to_choice_id"].values()) == ["s0", "s1", "s2", "s3"]


def test_score_invariance_predictions_perfect_and_broken_models() -> None:
    rows = inv.build_split_rows(split="sealed_gate", per_area=2, seed=20261202)

    # 1. Perfect invariant calibrated model -> 0% flips, 100% CF both-ok, 0.0 AURC, GO verdict
    perfect_preds: dict[str, dict[str, float]] = {}
    for r in rows:
        cids = sorted(set(r["slot_to_choice_id"].values()))
        perfect_preds[r["id"]] = {c: (0.97 if c == r["gold_id"] else 0.03 / (len(cids) - 1)) for c in cids}

    rep_ok = inv.score_invariance_predictions(rows, perfect_preds)
    ov = rep_ok["overall"]
    assert ov["repeat_top_flip_rate"] == 0.0
    assert ov["repeat_max_tv"] == 0.0
    assert ov["order_flip_rate"] == 0.0
    assert ov["rename_flip_rate"] == 0.0
    assert ov["uuid_flip_rate"] == 0.0
    assert ov["paraphrase_flip_rate"] == 0.0
    assert ov["cf_both_correct_flip_rate"] == 1.0
    assert ov["acc_all"] == 1.0
    assert ov["nll_all"] > 0.0
    assert ov["risk_coverage_o1"]["aurc"] == 0.0
    assert rep_ok["gates"]["verdict"] == "GO"

    # Verify score index-string ("0","1","2","3") extraction maps onto ordinal level labels
    score_probs = inv.extract_slot_probs_from_answer(
        {"type": "score", "probabilities": {"0": 0.05, "1": 0.10, "2": 0.25, "3": 0.60}},
        "score",
        {"low": "low", "moderate": "moderate", "high": "high", "critical": "critical"},
    )
    assert score_probs == {"low": 0.05, "moderate": 0.10, "high": 0.25, "critical": 0.60}
    assert set(rep_ok["by_mode"].keys()) == {"choice", "noul", "score"}
    assert len(ov["reliability_curve_10bin"]) == 10

    # 2. Shortcut/collapsed model (always predicts base gold_id, flips on shuffle_1 and uuid_noise)
    broken_preds = {k: dict(v) for k, v in perfect_preds.items()}
    by_fam: dict[str, list[dict]] = {}
    for r in rows:
        by_fam.setdefault(r["family_id"], []).append(r)
    for frows in by_fam.values():
        base_r = next(x for x in frows if x["view_id"] == "base")
        cf_r = next(x for x in frows if x["view_id"] == "counterfactual")
        sh1_r = next(x for x in frows if x["view_id"] == "shuffle_1")
        # Refuse to flip on counterfactual
        broken_preds[cf_r["id"]] = dict(perfect_preds[base_r["id"]])
        # Flip erroneously on shuffle_1
        broken_preds[sh1_r["id"]] = dict(perfect_preds[cf_r["id"]])

    rep_bad = inv.score_invariance_predictions(rows, broken_preds)
    assert rep_bad["overall"]["order_flip_rate"] == 1.0
    assert rep_bad["overall"]["cf_any_flip_rate"] == 0.0
    assert rep_bad["overall"]["cf_both_correct_flip_rate"] == 0.0
    assert rep_bad["gates"]["verdict"] == "NO-GO"
    assert rep_bad["forensics"]["n_cf_failed_families"] == 10


def test_mint_bundle_and_firewall_blocks_gate_family_ids(tmp_path: Path) -> None:
    gate_dir = tmp_path / "eval_harness/eval_invariance_gate_v1"
    info = inv.mint_sealed_gate_bundle(gate_dir, per_area_gate=2, per_area_cal=1, seed=20261202)
    assert info["sealed_gate_families"] == 10
    assert info["calibration_families"] == 5
    assert (gate_dir / "preregistered_thresholds.json").is_file()

    idx = build_firewall_index(tmp_path)
    assert idx.suite_files["eval_invariance_gate_v1"]["present"] is True
    assert idx.suite_files["eval_invariance_cal_v1"]["present"] is True

    # Any training row reusing a sealed family_id or text must trigger NO-GO
    leaked_row = json.loads((gate_dir / "sealed_gate.jsonl").read_text(encoding="utf-8").splitlines()[0])
    audit = audit_training_rows([{"family_id": leaked_row["family_id"], "state": {"x": 1}, "question": "clean?"}], idx)
    assert audit["verdict"] == "NO-GO"
    assert audit["counts"]["sealed_case_id_collisions"] == 1

    # Clean disjoint training row passes GO
    clean = audit_training_rows(
        [{"family_id": "train_routing_9999", "state": {"unique_case": 999999}, "question": "Unique unrelated query?", "license": "MIT"}],
        idx,
    )
    assert clean["verdict"] == "GO"
