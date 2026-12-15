"""Unit tests for counterfactual losses, executable curriculum disjointness, and preflight guard."""

from __future__ import annotations

import sys
from pathlib import Path

import torch

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT / "scripts"))

from build_counterfactual_curriculum import (  # noqa: E402
    EVAL_FAMILIES,
    TRAIN_FAMILIES,
    build_sealed_eval_holdout,
    build_training_curriculum,
    _write_jsonl,
)
from preflight_loop_guard import check_dataset_jsonl  # noqa: E402
from testforge.training.counterfactual_loss import (  # noqa: E402
    decisive_flip_margin_loss,
    invariance_kl_loss,
    whole_case_contradiction_loss,
)


def test_invariance_kl_and_decisive_flip_margin() -> None:
    base = torch.tensor([[2.0, 0.5, -1.0]], requires_grad=True)
    same = torch.tensor([[2.0, 0.5, -1.0]], requires_grad=True)
    diff = torch.tensor([[-1.0, 0.5, 2.0]], requires_grad=True)

    assert float(invariance_kl_loss(base, same).item()) < 1e-6
    kl_diff = invariance_kl_loss(base, diff)
    assert float(kl_diff.item()) > 0.5
    kl_diff.backward()
    assert diff.grad is not None and float(diff.grad.abs().sum()) > 0.0

    flip_bad = torch.tensor([[2.5, -0.5, 0.0], [0.5, 3.0, 0.0]], requires_grad=True)
    m_loss = decisive_flip_margin_loss(
        flip_bad,
        gold_flip=torch.tensor([1, 1]),
        gold_base=torch.tensor([0, 0]),
        margin=1.0,
    )
    # Row 0 margin violation: 1.0 - (-0.5 - 2.5) = 4.0; row 1 satisfies margin (0.0) -> mean = 2.0
    assert abs(float(m_loss.item()) - 2.0) < 1e-5
    m_loss.backward()
    assert flip_bad.grad is not None and float(flip_bad.grad.abs().sum()) > 0.0


def test_whole_case_contradiction_penalty_and_gradients() -> None:
    forbidden = [(0, 1), (1, 0)]
    consistent_a = torch.tensor([[6.0, -4.0]], requires_grad=True)
    consistent_b = torch.tensor([[6.0, -4.0]], requires_grad=True)
    low_pen = whole_case_contradiction_loss(consistent_a, consistent_b, forbidden)
    assert float(low_pen.item()) < 1e-3

    bad_a = torch.tensor([[6.0, -4.0]], requires_grad=True)
    bad_b = torch.tensor([[-4.0, 6.0]], requires_grad=True)
    high_pen = whole_case_contradiction_loss(bad_a, bad_b, forbidden)
    assert float(high_pen.item()) > 1.0
    high_pen.backward()
    assert bad_a.grad is not None and float(bad_a.grad.abs().sum()) > 0.0
    assert bad_b.grad is not None and float(bad_b.grad.abs().sum()) > 0.0


def test_curriculum_disjointness_and_preflight_guard(tmp_path: Path) -> None:
    assert TRAIN_FAMILIES.isdisjoint(EVAL_FAMILIES)
    tr = build_training_curriculum(n_triplets=40, seed=7)
    ev = build_sealed_eval_holdout(n_triplets=20, seed=17)

    tr_fams = {r["source_family"] for r in tr}
    ev_fams = {r["source_family"] for r in ev}
    assert tr_fams == TRAIN_FAMILIES
    assert ev_fams == EVAL_FAMILIES
    assert tr_fams.isdisjoint(ev_fams)

    # Verify every triplet contains base, decisive_flip, and irrelevant_perturbation with flip != base
    by_gid: dict[str, dict[str, dict]] = {}
    for r in ev:
        m = r["metadata"]
        by_gid.setdefault(m["cf_group_id"], {})[m["cf_relation"]] = r
    for gid, parts in by_gid.items():
        assert set(parts.keys()) == {"base", "decisive_flip", "irrelevant_perturbation"}, gid
        assert parts["irrelevant_perturbation"]["gold"] == parts["base"]["gold"]
        assert parts["decisive_flip"]["gold"] != parts["base"]["gold"]

    tr_p = tmp_path / "train.jsonl"
    ev_p = tmp_path / "eval.jsonl"
    _write_jsonl(tr_p, tr)
    _write_jsonl(ev_p, ev)
    assert check_dataset_jsonl(tr_p)[0] is True
    assert check_dataset_jsonl(ev_p)[0] is True
