"""Unit tests for HER-20 Frozen herb-380m Packing & Question-Grounding Swap Control."""

from __future__ import annotations

import copy
import json
import sys
from pathlib import Path
from typing import Any

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(REPO_ROOT / "src"), str(REPO_ROOT / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import eval_her20_packing_swap_control as sc  # noqa: E402


def test_build_swap_quadruples_symmetry_and_fixed_invariants() -> None:
    q32_a = sc.build_question_grounding_swap_quadruples(n=32, seed=20261203)
    q32_b = sc.build_question_grounding_swap_quadruples(n=32, seed=20261203)
    assert q32_a == q32_b

    inv32 = sc.validate_swap_quadruple_invariants(q32_a)
    assert inv32["n_quadruples"] == 32
    assert inv32["n_queries"] == 128
    assert set(inv32["domains"].keys()) == set(sc.SWAP_DOMAINS)

    q64 = sc.build_question_grounding_swap_quadruples(n=64, seed=20261203)
    inv64 = sc.validate_swap_quadruple_invariants(q64)
    assert inv64["n_quadruples"] == 64
    assert inv64["n_queries"] == 256
    assert sum(inv64["domains"].values()) == 64
    assert all(cnt >= 12 for cnt in inv64["domains"].values())

    # Check exact State A vs State B entity->outcome swap while holding key structure fixed
    for q in q64:
        e1, e2 = q["entity_1"], q["entity_2"]
        o1, o2 = q["options"]["opt_1"], q["options"]["opt_2"]
        sa_dump = repr(q["state_a"])
        sb_dump = repr(q["state_b"])
        assert e1 in sa_dump and e2 in sa_dump
        assert o1 in sa_dump and o2 in sa_dump
        assert sa_dump.index(e1) < sa_dump.index(e2)
        assert sb_dump.index(e1) < sb_dump.index(e2)
        assert sa_dump.index(o1) < sa_dump.index(o2)
        assert sb_dump.index(o2) < sb_dump.index(o1)


def test_validate_invariants_rejects_option_or_gold_drift() -> None:
    quads = sc.build_question_grounding_swap_quadruples(n=5, seed=99)

    bad_text = copy.deepcopy(quads)
    bad_text[0]["evaluations"][1]["options"]["opt_2"] = "Altered text"
    with pytest.raises(AssertionError):
        sc.validate_swap_quadruple_invariants(bad_text)

    bad_gold = copy.deepcopy(quads)
    bad_gold[0]["evaluations"][2]["gold_id"] = "opt_1"
    with pytest.raises(AssertionError):
        sc.validate_swap_quadruple_invariants(bad_gold)


def test_signed_matched_id_delta_math_oracle_prior_asymmetric_and_inverted() -> None:
    quads = sc.build_question_grounding_swap_quadruples(n=10, seed=123)

    # 1. Oracle assigning 0.95 to gold_id and 0.05 to distractor
    oracle_preds = {
        ev["eval_id"]: (
            {"opt_1": 0.95, "opt_2": 0.05}
            if ev["gold_id"] == "opt_1"
            else {"opt_1": 0.05, "opt_2": 0.95}
        )
        for q in quads
        for ev in q["evaluations"]
    }
    res_oracle = sc.score_question_grounding_swap_control(quads, oracle_preds)
    assert res_oracle["all_four_correct_count"] == 10
    assert res_oracle["all_four_correct_rate"] == pytest.approx(1.0)
    assert res_oracle["per_query_acc"] == pytest.approx(1.0)
    assert res_oracle["state_swap"]["count"] == 20
    assert res_oracle["state_swap"]["mean"] == pytest.approx(0.9)
    assert res_oracle["state_swap"]["median"] == pytest.approx(0.9)
    assert res_oracle["state_swap"]["min"] == pytest.approx(0.9)
    assert res_oracle["state_swap"]["max"] == pytest.approx(0.9)
    assert res_oracle["state_swap"]["frac_positive"] == pytest.approx(1.0)
    assert res_oracle["question_swap"]["mean"] == pytest.approx(0.9)
    assert res_oracle["question_swap"]["frac_positive"] == pytest.approx(1.0)

    # 2. Collapsed blind prior (predicts opt_2=0.98 regardless of state or question)
    collapsed_preds = {
        ev["eval_id"]: {"opt_1": 0.02, "opt_2": 0.98}
        for q in quads
        for ev in q["evaluations"]
    }
    res_col = sc.score_question_grounding_swap_control(quads, collapsed_preds)
    assert res_col["all_four_correct_count"] == 0
    assert res_col["all_four_correct_rate"] == pytest.approx(0.0)
    assert res_col["per_query_acc"] == pytest.approx(0.5)
    assert res_col["state_swap"]["mean"] == pytest.approx(0.0)
    assert res_col["state_swap"]["frac_positive"] == pytest.approx(0.0)
    assert res_col["question_swap"]["mean"] == pytest.approx(0.0)
    assert res_col["question_swap"]["frac_positive"] == pytest.approx(0.0)

    # 3. Ignores State B (correctly grounds State A, freezes same probs onto State B)
    state_a_only_preds = {}
    for q in quads:
        for ev in q["evaluations"]:
            qkey = ev["question_key"]
            state_a_only_preds[ev["eval_id"]] = (
                {"opt_1": 0.9, "opt_2": 0.1} if qkey == "q1" else {"opt_1": 0.1, "opt_2": 0.9}
            )
    res_asym = sc.score_question_grounding_swap_control(quads, state_a_only_preds)
    assert res_asym["all_four_correct_rate"] == pytest.approx(0.0)
    assert res_asym["per_query_acc"] == pytest.approx(0.5)
    assert res_asym["state_swap"]["mean"] == pytest.approx(0.0)
    assert res_asym["question_swap_components"]["stateA_id1_Q1_minus_Q2"]["mean"] == pytest.approx(0.8)
    assert res_asym["question_swap_components"]["stateB_id2_Q1_minus_Q2"]["mean"] == pytest.approx(-0.8)
    assert res_asym["question_swap"]["mean"] == pytest.approx(0.0)
    assert res_asym["question_swap"]["frac_positive"] == pytest.approx(0.5)

    # 4. Completely inverted grounding (predicts opposite of gold_id)
    inv_preds = {
        ev["eval_id"]: (
            {"opt_1": 0.1, "opt_2": 0.9}
            if ev["gold_id"] == "opt_1"
            else {"opt_1": 0.9, "opt_2": 0.1}
        )
        for q in quads
        for ev in q["evaluations"]
    }
    res_inv = sc.score_question_grounding_swap_control(quads, inv_preds)
    assert res_inv["per_query_acc"] == pytest.approx(0.0)
    assert res_inv["state_swap"]["mean"] == pytest.approx(-0.8)
    assert res_inv["state_swap"]["frac_positive"] == pytest.approx(0.0)
    assert res_inv["question_swap"]["mean"] == pytest.approx(-0.8)
    assert res_inv["question_swap"]["frac_positive"] == pytest.approx(0.0)


def test_control2_separation_and_slot_remap_scoring() -> None:
    quads = sc.build_question_grounding_swap_quadruples(n=16, seed=20261203)
    c2 = sc.build_her20_slot_content_remap_control(include_sealed_gate_choice=False)
    her20_rows = c2["her20_disjoint_choice"]
    assert len(her20_rows) == 50 * 4  # 40 evidence_grounding + 10 routing choice families x 4 slot remaps

    c1_ids = {ev["eval_id"] for q in quads for ev in q["evaluations"]}
    c2_ids = {r["id"] for r in her20_rows}
    assert c1_ids.isdisjoint(c2_ids)

    # Slot-biased predictor (always picks slot "A") flips semantic choice across every cyclic remap
    slot_biased_preds = {}
    for r in her20_rows:
        chosen_cid = r["slot_to_choice_id"]["A"]
        slot_biased_preds[r["id"]] = {
            cid: (0.85 if cid == chosen_cid else 0.05) for cid in set(r["slot_to_choice_id"].values())
        }
    scored_biased = sc.score_slot_content_remap_control(her20_rows, slot_biased_preds)
    assert scored_biased["control_type"] == "slot_content_remap"
    assert "not pure packer-order invariance with fixed semantic option IDs" in scored_biased["control_label"]
    assert scored_biased["n_families"] == 50
    assert scored_biased["n_queries"] == 200
    assert scored_biased["slot_remap_flip_rate"] == pytest.approx(1.0)
    assert scored_biased["all_four_views_correct_rate"] == pytest.approx(0.0)


def test_run_frozen_comparison_on_mock_model_switches_modes_cleanly() -> None:
    class _FakeHerbModel:
        def __init__(self) -> None:
            self.sequence_mode = "sequential"
            self._sw_band_cache = {"dummy": 1}
            self.seen_modes: list[str] = []
            self.recorded_orders: list[int] = []
            self.recorded_batch_sizes: list[int] = []

        def ask_many(
            self,
            state: Any,
            questions: list[dict[str, Any]],
            *,
            orders: int = 1,
            batch_size: int = 32,
            calibrate: bool = True,
        ) -> list[dict[str, Any]]:
            assert len(questions) == 1
            self.seen_modes.append(self.sequence_mode)
            self.recorded_orders.append(orders)
            self.recorded_batch_sizes.append(batch_size)
            opts = dict(questions[0]["options"])
            if self.sequence_mode == "tree":
                # Simulate collapsed constant prior on opt_2 (or second option key)
                keys = list(opts.keys())
                probs = {k: (0.9 if i == len(keys) - 1 else 0.1 / max(1, len(keys) - 1)) for i, k in enumerate(keys)}
            else:
                # Correctly ground to the entity mentioned in question if Control 1, else deterministic
                qtext = str(questions[0]["instructions"])
                st_str = repr(state)
                if set(opts.keys()) == {"opt_1", "opt_2"}:
                    # Infer entity binding cleanly from structured mock state entries
                    p1, p2 = 0.5, 0.5
                    for eid in qtext.replace("?", "").split():
                        if "-" not in eid:
                            continue
                        for val in state.values():
                            if isinstance(val, list):
                                for entry in val:
                                    if eid in entry.values():
                                        p1 = 0.9 if opts["opt_1"] in entry.values() else 0.1
                                        p2 = 1.0 - p1
                            elif isinstance(val, dict) and eid in val:
                                p1 = 0.9 if opts["opt_1"] in val[eid].values() else 0.1
                                p2 = 1.0 - p1
                    probs = {"opt_1": p1, "opt_2": p2}
                else:
                    keys = sorted(opts.keys())
                    probs = {k: (0.85 if i == 0 else 0.05) for i, k in enumerate(keys)}
            best = max(probs, key=lambda k: probs[k])
            return [{"type": "choice", "choice": best, "probabilities": probs, "truncated": False}]

    fake = _FakeHerbModel()
    report = sc.run_frozen_comparison_on_model(
        fake,
        modes=sc.MODES,
        n_quadruples=8,
        seed=777,
        include_sealed_gate_choice=False,
        warmup_iters=1,
        checkpoint_metadata={"model_path": "/mock/herb380m_v3", "trained_sequence_mode": "sequential"},
    )

    assert fake.sequence_mode == "sequential"  # restored cleanly
    assert set(fake.seen_modes) == set(sc.MODES)
    assert set(fake.recorded_orders) == {1}
    assert set(fake.recorded_batch_sizes) == {1}

    by_mode = report["results_by_mode"]
    assert by_mode["sequential"]["control1_question_grounding_swap"]["all_four_correct_rate"] == pytest.approx(1.0)
    assert by_mode["sequential"]["control1_question_grounding_swap"]["state_swap"]["mean"] > 0.7
    assert by_mode["tree"]["control1_question_grounding_swap"]["all_four_correct_rate"] == pytest.approx(0.0)
    assert by_mode["tree"]["control1_question_grounding_swap"]["state_swap"]["mean"] == pytest.approx(0.0)

    assert report["config"]["control2_control_type"] == "slot_content_remap"
    assert "not pure packer-order invariance with fixed semantic option IDs" in report["config"]["control2_label"]
    assert report["summary"]["rejected_frozen_weight_switches"] == ["shared_flat", "tree"]
    assert report["summary"]["eval_policy"]["retain_control1_question_swap_as_eval_gate"] is True
    assert report["summary"]["eval_policy"]["production_unchanged"] is True

    md = sc.format_swap_control_markdown(report)
    assert "Control 1" in md and "slot_content_remap" in md
    assert "option-order permutation" not in md.lower()
    assert "`sequential`" in md and "`shared_flat`" in md and "`tree`" in md


def test_committed_swap_control_receipt_integrity() -> None:
    receipt_path = REPO_ROOT / "receipts" / "her20_frozen_380m_swap_control_20261203.json"
    assert receipt_path.is_file()
    raw_text = receipt_path.read_text(encoding="utf-8")
    assert "option-order permutation" not in raw_text.lower()
    assert "control2_option_order_permutation" not in raw_text

    data = json.loads(raw_text)
    assert data["schema_version"] == "her20_frozen_380m_swap_control_v1"
    assert data["config"]["control1_n_quadruples"] == 64
    assert data["config"]["control1_invariants"]["verified"] is True
    assert data["config"]["control2_control_type"] == "slot_content_remap"
    assert data["config"]["control2_label"] == sc.CONTROL2_LABEL

    summary = data["summary"]
    assert summary["verdict"] == "REJECT_SHARED_FLAT_AND_TREE_FROZEN_WEIGHT_SWITCHES"
    assert summary["rejected_frozen_weight_switches"] == ["shared_flat", "tree"]
    assert summary["control1_all_four_correct_by_mode"]["sequential"]["all_four_correct_count"] == 64
    assert summary["control1_all_four_correct_by_mode"]["shared_flat"]["all_four_correct_count"] == 46
    assert summary["control1_all_four_correct_by_mode"]["tree"]["all_four_correct_count"] == 5
    assert "not isolated" in summary["causal_isolation_note"].lower()
    assert summary["eval_policy"]["retain_control1_question_swap_as_eval_gate"] is True
    assert summary["eval_policy"]["further_expansion_for_rejected_layouts"] is False
    assert summary["eval_policy"]["production_unchanged"] is True

    assert list(data["results_by_mode"].keys()) == ["sequential", "shared_flat", "tree"]
    ckpt = data["checkpoint"]
    assert ckpt["sha256"]["model.safetensors"].startswith("9c02978ecdc88578")
    for mode in sc.MODES:
        mblk = data["results_by_mode"][mode]
        assert "control2_slot_content_remap" in mblk
        c1 = mblk["control1_question_grounding_swap"]
        assert c1["n_quadruples"] == 64
        assert c1["n_queries"] == 256
        assert c1["state_swap"]["count"] == 128
        assert c1["question_swap"]["count"] == 128
        c2 = mblk["control2_slot_content_remap"]
        for sblk in c2.values():
            assert sblk["control_type"] == "slot_content_remap"
            assert sblk["control_label"] == sc.CONTROL2_LABEL
        assert c2["her20_disjoint_choice"]["n_families"] == 50
        assert c2["her20_disjoint_choice"]["n_queries"] == 200
