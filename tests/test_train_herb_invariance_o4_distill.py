"""Unit tests for Phase 3 Failure-Family Invariance + o4->o1 Distillation + Calibration (`#1295`/`#1300`)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import torch

_REPO = Path(__file__).resolve().parent.parent
for _p in (str(_REPO / "src"), str(_REPO / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from testforge.training.invariance_losses import (  # noqa: E402
    FamilyView,
    align_logits_by_choice_ids,
    align_prob_dict_to_tensor,
    assert_disjoint_family_splits,
    compute_calibration_loss,
    compute_counterfactual_loss,
    compute_family_total_loss,
    compute_multiview_invariance_loss,
    compute_o4_distill_loss,
    group_rows_into_families,
    verify_failure_pack_firewall_go,
)
from train_herb_invariance_o4_distill import (  # noqa: E402
    ABLATION_ARMS,
    build_arg_parser,
    forward_herb_view_logits,
    load_failure_families_from_dir,
    repack_herb_export_dir,
    run_synthetic_smoke,
)


def test_slot_to_choice_id_alignment_and_sorted_herb_order() -> None:
    """Verifies `#1299` slot_to_choice_id alignment when choice_shuffle permutes slot keys A/B/C/D."""
    rows = [
        {
            "family_id": "fam_001",
            "slice": "arcC",
            "split": "train",
            "kind": "choice",
            "view_type": "base",
            "state": {"fact": "water boils at 100C"},
            "question": "Boiling point?",
            "options": {"B": "50C", "A": "100C", "C": "0C"},  # intentionally unsorted dict order
            "slot_to_choice_id": {"A": "c0", "B": "c1", "C": "c2"},
            "gold_id": "c0",
            "gold_slot": "A",
            "p_o4": {"c0": 0.85, "c1": 0.10, "c2": 0.05},
        },
        {
            "family_id": "fam_001",
            "slice": "arcC",
            "split": "train",
            "kind": "choice",
            "view_type": "choice_shuffle",
            "view_id": "shuffle_1",
            "state": {"fact": "water boils at 100C"},
            "question": "Boiling point?",
            "options": {"A": "0C", "B": "100C", "C": "50C"},
            "slot_to_choice_id": {"A": "c2", "B": "c0", "C": "c1"},
            "gold_id": "c0",
            "gold_slot": "B",
        },
    ]
    fams = group_rows_into_families(rows)
    assert len(fams) == 1
    fam = fams[0]
    # HerbForDecisions sorts slot keys A < B < C -> base option_ids = [c0, c1, c2], shuffle = [c2, c0, c1]
    assert fam.base_view.ordered_slot_keys == ["A", "B", "C"]
    assert fam.base_view.option_ids == ["c0", "c1", "c2"]
    shuf = fam.invariant_views[1]
    assert shuf.option_ids == ["c2", "c0", "c1"]

    # Raw logits for identical predictions in permuted slots must yield EXACT 0.0 invariance loss!
    base_logits = torch.tensor([3.0, 0.5, -1.0], requires_grad=True)
    shuf_logits = torch.tensor([-1.0, 3.0, 0.5], requires_grad=True)  # A=c2(-1), B=c0(3), C=c1(0.5)
    al_base = align_logits_by_choice_ids(base_logits, fam.base_view.option_ids, fam.canonical_option_ids)
    al_shuf = align_logits_by_choice_ids(shuf_logits, shuf.option_ids, fam.canonical_option_ids)
    assert torch.allclose(al_base, al_shuf, atol=1e-7)

    inv = compute_multiview_invariance_loss([al_base, al_shuf], metric="js")
    assert inv["loss"].item() < 1e-6 and inv["max_tv"].item() < 1e-6


def test_invariance_and_o4_never_touch_counterfactual_views() -> None:
    """Hard `#1300`/`#1302` invariant: invariance loss and base p_o4 NEVER pull counterfactual flips toward base."""
    base_l = torch.tensor([2.5, -1.0, -1.5], requires_grad=True)
    shuf_l = torch.tensor([2.2, -0.8, -1.4], requires_grad=True)
    cf_l = torch.tensor([-2.0, 3.0, -1.0], requires_grad=True)  # decisively flipped to gold_cf=1!
    p_o4 = torch.tensor([0.90, 0.06, 0.04])

    # With w_cf=0, counterfactual logits MUST have exact None / 0.0 gradient!
    ld_no_cf = compute_family_total_loss(
        [base_l, shuf_l],
        base_gold_idx=0,
        p_o4_canonical=p_o4,
        counterfactual_logits=[(cf_l, 1)],
        w_cal=1.0,
        w_brier=0.5,
        w_o4_kl=1.0,
        w_inv=1.0,
        w_cf=0.0,
    )
    ld_no_cf["loss"].backward()
    assert cf_l.grad is None, "Counterfactual logits must receive ZERO gradient from cal/inv/o4_kl!"

    # With w_cf=1 and unflipped counterfactual (predicting old gold 0 instead of 1), margin loss fires strongly
    base_l2 = torch.tensor([2.5, -1.0, -1.5], requires_grad=True)
    cf_collapsed = torch.tensor([2.5, -1.0, -1.5], requires_grad=True)
    cf_flipped = torch.tensor([-2.5, 3.0, -1.5], requires_grad=True)
    c_bad = compute_counterfactual_loss(base_l2, cf_collapsed, base_gold_idx=0, cf_gold_idx=1)
    c_good = compute_counterfactual_loss(base_l2, cf_flipped, base_gold_idx=0, cf_gold_idx=1)
    assert c_bad["loss"].item() > c_good["loss"].item() + 2.0
    assert c_bad["flipped_decisively"].item() == 0.0
    assert c_good["flipped_decisively"].item() == 1.0


def test_ttech_brier_control_and_rlcd_brier_proper_scoring() -> None:
    """Verifies T-Tech `CE + 0.5*Brier` arm has zero teacher/inv weights and RLCD-Brier emphasizes worst view."""
    arm_ce = ABLATION_ARMS["arm0_ce_only"]
    arm_brier = ABLATION_ARMS["arm0_ce_brier_05"]
    arm_cons = ABLATION_ARMS["arm1_consistency_no_teacher"]
    assert arm_ce.w_brier == 0.0 and arm_ce.w_o4_kl == 0.0 and arm_ce.w_inv == 0.0
    assert arm_brier.w_brier == 0.5 and arm_brier.w_o4_kl == 0.0 and arm_brier.w_inv == 0.0
    assert arm_cons.w_brier == 0.5 and arm_cons.w_o4_kl == 0.0 and arm_cons.w_inv == 1.0

    good_v = torch.tensor([3.0, -1.0, -1.0], requires_grad=True)
    bad_v = torch.tensor([-1.5, 2.5, -1.0], requires_grad=True)
    cal_std = compute_calibration_loss([good_v, bad_v], gold_idx=0, mode="nll_brier", brier_weight=0.5)
    cal_rlcd = compute_calibration_loss([good_v, bad_v], gold_idx=0, mode="rlcd_brier", brier_weight=0.5)
    assert cal_rlcd["loss"].item() > cal_std["loss"].item()  # worst-view penalty active!

    # Offline o4 distill is strictly non-negative and ~0 when student matches p_o4
    p_o4 = torch.tensor([0.70, 0.20, 0.10])
    kl_match = compute_o4_distill_loss([p_o4.log()], p_o4, tau=1.0)
    kl_wrong = compute_o4_distill_loss([torch.tensor([-2.0, 2.0, 0.0])], p_o4, tau=1.0)
    assert 0.0 <= kl_match.item() < 1e-5
    assert kl_wrong.item() > 0.5


def test_fail_closed_firewall_and_disjoint_family_splits(tmp_path: Path) -> None:
    """Rejects sealed `gate_*` family IDs, train/val family overlap, and missing/non-GO firewall receipts."""
    sealed_row = {
        "family_id": "gate_arcC_0001",
        "slice": "arcC",
        "split": "train",
        "kind": "choice",
        "view_type": "base",
        "state": {},
        "question": "q",
        "options": {"A": "x", "B": "y"},
        "gold_id": "A",
    }
    try:
        group_rows_into_families([sealed_row])
        raise AssertionError("Expected ValueError for sealed gate_* family_id")
    except ValueError:
        pass

    row_tr = {**sealed_row, "family_id": "train_001", "split": "train"}
    row_va = {**sealed_row, "family_id": "train_001", "split": "val"}
    try:
        assert_disjoint_family_splits(group_rows_into_families([row_tr]), group_rows_into_families([row_va]))
        raise AssertionError("Expected ValueError for family_id overlap")
    except ValueError:
        pass

    # Missing firewall fails closed
    try:
        verify_failure_pack_firewall_go(tmp_path)
        raise AssertionError("Expected FileNotFoundError")
    except FileNotFoundError:
        pass

    # Valid pack loads cleanly
    (tmp_path / "eval_firewall_receipt.json").write_text(
        json.dumps({"verdict": "GO", "total_violations": 0}), encoding="utf-8"
    )
    (tmp_path / "train.jsonl").write_text(json.dumps(row_tr) + "\n", encoding="utf-8")
    (tmp_path / "val.jsonl").write_text(json.dumps({**row_va, "family_id": "val_001"}) + "\n", encoding="utf-8")
    tr_f, va_f, fw = load_failure_families_from_dir(tmp_path)
    assert len(tr_f) == 1 and len(va_f) == 1 and fw["verdict"] == "GO"


def test_all_5_ablation_arms_synthetic_smoke_and_lora_merge() -> None:
    """Runs end-to-end CPU synthetic smoke across all 5 preregistered ablation arms + CLI parser check."""
    for arm_name in ABLATION_ARMS:
        res = run_synthetic_smoke(arm_name=arm_name, steps=6)
        assert res["loss_decreased"], f"{arm_name} failed to decrease loss: {res}"
        assert res["n_merged_lora"] == 6
        assert res["lora_merge_max_abs_diff"] < 1e-4, f"{arm_name} merge mismatch: {res}"

    parsed = build_arg_parser().parse_args(["--smoke-synthetic", "--ablation-arm", "arm0_ce_brier_05"])
    assert parsed.smoke_synthetic is True and parsed.ablation_arm == "arm0_ce_brier_05"


def test_forward_herb_view_logits_without_omni_or_soundfile(monkeypatch: object) -> None:
    """Ensures `forward_herb_view_logits` runs standalone without `run_omni_v3_spark_gpu` or `soundfile`."""
    monkeypatch.setitem(sys.modules, "soundfile", None)  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "run_omni_v3_spark_gpu", None)  # type: ignore[attr-defined]

    class _DummyBackbone(torch.nn.Module):
        def forward(self, input_ids: torch.Tensor, output_hidden_states: bool = True) -> object:
            hs = torch.ones((input_ids.shape[0], input_ids.shape[1], 4), dtype=torch.float32)
            return type("Out", (), {"hidden_states": (hs,)})()

    class _DummyHead:
        scalar_mix = None

        def score_from_spans(self, mixed: torch.Tensor, records: list[object]) -> torch.Tensor:
            q_rec = records[0].questions[0]  # type: ignore[attr-defined]
            assert q_rec.question_type == 1  # choice -> clef 1
            return torch.tensor([[1.5, -0.5]], dtype=torch.float32)

    class _DummyHerb:
        backbone = _DummyBackbone()
        head = _DummyHead()

        def _tokenize_state(self, state: object, tokenizer: object = None) -> list[int]:
            return [10, 11]

        def _tokenize_question_and_options(
            self, question: object, opt_pairs: list[tuple[str, object]], tokenizer: object = None
        ) -> tuple[list[int], list[list[int]]]:
            return [20, 21], [[30, 31], [32, 33]]

        def _assemble_sequence(
            self,
            raw_state_ids: list[int],
            q_ids: list[int],
            o_ids: list[list[int]],
            **_kw: object,
        ) -> tuple[list[int], tuple[int, int], list[tuple[int, int]], int, bool, int]:
            ids = list(raw_state_ids) + list(q_ids) + [x for oi in o_ids for x in oi]
            return ids, (2, 4), [(4, 6), (6, 8)], len(ids), False, 0

    view = FamilyView(
        family_id="fam_standalone",
        slice_name="router",
        split="train",
        kind="choice",
        view_type="base",
        state={"k": "v"},
        question="Pick one",
        options={"A": "opt a", "B": "opt b"},
        gold_id="A",
        slot_to_choice_id={"A": "A", "B": "B"},
        gold_slot="A",
    )
    logits = forward_herb_view_logits(_DummyHerb(), None, view, device=torch.device("cpu"), max_seq_len=64)
    assert tuple(logits.shape) == (2,)
    assert torch.allclose(logits, torch.tensor([1.5, -0.5]))


def test_repack_herb_export_dir_splits_head_and_backbone(tmp_path: Path) -> None:
    """Ensures monolithic `save_pretrained()` (`backbone.*` + `head.*`) repacks into a canonical bundle."""
    from safetensors import safe_open
    from safetensors.torch import save_file

    base_dir = tmp_path / "base"
    out_dir = tmp_path / "hf_export"
    base_dir.mkdir()
    out_dir.mkdir()

    save_file({"embed.weight": torch.zeros((4, 4), dtype=torch.bfloat16)}, str(base_dir / "model.safetensors"))
    save_file(
        {"rank_gate": torch.tensor(0.5, dtype=torch.float32), "lin.weight": torch.zeros((2, 4), dtype=torch.float32)},
        str(base_dir / "joint_head.safetensors"),
    )
    (base_dir / "decision_config.json").write_text('{"cal_a": [0.0, 0.0, 0.0]}\n', encoding="utf-8")
    (base_dir / "joint_head_config.json").write_text('{"d_model": 4}\n', encoding="utf-8")

    # Simulate PreTrainedModel.save_pretrained() monolithic safetensors using `head.*`
    save_file(
        {
            "backbone.embed.weight": torch.ones((4, 4), dtype=torch.float32),
            "head.rank_gate": torch.tensor([0.25], dtype=torch.bfloat16),
            "head.lin.weight": torch.ones((2, 4), dtype=torch.float32),
        },
        str(out_dir / "model.safetensors"),
    )

    assert repack_herb_export_dir(out_dir, base_dir) is True
    assert (out_dir / "decision_config.json").is_file()
    assert (out_dir / "joint_head_config.json").is_file()
    assert (out_dir / "joint_head.safetensors").is_file()
    with safe_open(str(out_dir / "model.safetensors"), framework="pt") as f:
        assert set(f.keys()) == {"embed.weight"}
        assert f.get_tensor("embed.weight").dtype == torch.bfloat16
    with safe_open(str(out_dir / "joint_head.safetensors"), framework="pt") as f:
        assert set(f.keys()) == {"rank_gate", "lin.weight"}
        rg = f.get_tensor("rank_gate")
        assert tuple(rg.shape) == () and rg.dtype == torch.float32
    # Idempotent on already canonical dir
    assert repack_herb_export_dir(out_dir, base_dir) is False


def test_score_ordered_slot_keys_and_ordinal_rps() -> None:
    """Preserves insertion order on `score` rubric keys (preventing alphabetical scramble) & ordinal RPS."""
    score_rows = [
        {
            "family_id": "score_ord_001",
            "slice": "ordinal_scoring",
            "split": "train",
            "kind": "score",
            "view_type": "base",
            "state": {"incident": "Staging UI tweak"},
            "question": "Rate severity",
            "options": {"low": "low", "moderate": "moderate", "high": "high", "critical": "critical"},
            "slot_to_choice_id": {"low": "s0", "moderate": "s1", "high": "s2", "critical": "s3"},
            "gold_id": "s0",
            "gold_slot": "low",
        },
        {
            "family_id": "score_ord_001",
            "slice": "ordinal_scoring",
            "split": "train",
            "kind": "score",
            "view_type": "option_rename",
            "state": {"incident": "Staging UI tweak"},
            "question": "Rate severity",
            "options": {"1_low": "1_low", "2_moderate": "2_moderate", "3_high": "3_high", "4_critical": "4_critical"},
            "slot_to_choice_id": {"1_low": "s0", "2_moderate": "s1", "3_high": "s2", "4_critical": "s3"},
            "gold_id": "s0",
            "gold_slot": "1_low",
        },
    ]
    fams = group_rows_into_families(score_rows)
    assert len(fams) == 1
    assert fams[0].base_view.ordered_slot_keys == ["low", "moderate", "high", "critical"]
    assert fams[0].base_view.option_ids == ["s0", "s1", "s2", "s3"]
    assert fams[0].invariant_views[1].ordered_slot_keys == ["1_low", "2_moderate", "3_high", "4_critical"]
    assert fams[0].invariant_views[1].option_ids == ["s0", "s1", "s2", "s3"]

    adj_logits = torch.tensor([0.0, 2.5, 0.0, 0.0])
    far_logits = torch.tensor([0.0, 0.0, 0.0, 2.5])
    cal_adj = compute_calibration_loss([adj_logits], gold_idx=0, is_score=True, w_rps=0.5)
    cal_far = compute_calibration_loss([far_logits], gold_idx=0, is_score=True, w_rps=0.5)
    assert cal_far["rps"].item() > cal_adj["rps"].item() + 0.15
    assert cal_far["loss"].item() > cal_adj["loss"].item()

