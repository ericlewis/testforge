"""Unit tests for 10-grammar procedural counterfactual worlds and 4 unseen holdout families."""

from __future__ import annotations

import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT / "scripts"))

from build_procedural_cf_worlds import (  # noqa: E402
    EVAL_WORLD_FAMILIES,
    TRAIN_WORLD_FAMILIES,
    _write_jsonl,
    build_procedural_eval_holdout,
    build_procedural_train_worlds,
)
from preflight_loop_guard import check_dataset_jsonl  # noqa: E402


def _check_triplets(rows: list[dict]) -> None:
    by_gid: dict[str, dict[str, dict]] = {}
    for r in rows:
        m = r["metadata"]
        by_gid.setdefault(m["cf_group_id"], {})[m["cf_relation"]] = r

    for gid, parts in by_gid.items():
        assert set(parts.keys()) == {"base", "decisive_flip", "irrelevant_perturbation"}, gid
        assert parts["irrelevant_perturbation"]["gold"] == parts["base"]["gold"], gid
        assert parts["decisive_flip"]["gold"] != parts["base"]["gold"], gid
        for p in parts.values():
            rules = p.get("case_consistency_rules") or {}
            forbid = rules.get("forbidden_pairs") or []
            if forbid and len(p["gold"]) >= 2:
                vals = list(p["gold"].values())
                assert [vals[0], vals[1]] not in forbid, f"Gold violates forbidden_pairs in {p['id']}"


def test_procedural_worlds_disjoint_valid_and_preflight_clean(tmp_path: Path) -> None:
    assert len(TRAIN_WORLD_FAMILIES) == 10
    assert len(EVAL_WORLD_FAMILIES) == 4
    assert TRAIN_WORLD_FAMILIES.isdisjoint(EVAL_WORLD_FAMILIES)

    tr = build_procedural_train_worlds(n_triplets=100, seed=11)
    ev = build_procedural_eval_holdout(n_triplets=40, seed=99)

    assert {r["source_family"] for r in tr} == TRAIN_WORLD_FAMILIES
    assert {r["source_family"] for r in ev} == EVAL_WORLD_FAMILIES
    _check_triplets(tr)
    _check_triplets(ev)

    tr_p = tmp_path / "cf_train.jsonl"
    ev_p = tmp_path / "cf_eval.jsonl"
    _write_jsonl(tr_p, tr)
    _write_jsonl(ev_p, ev)
    assert check_dataset_jsonl(tr_p)[0] is True
    assert check_dataset_jsonl(ev_p)[0] is True
