"""Unit tests for expanded 14-train / 6-eval procedural CF generator and trainer helpers."""

from __future__ import annotations

import py_compile
import sys
from pathlib import Path

SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import build_procedural_cf_worlds as cf
import train_herb_r_cf_joint as trainer_cf


def test_procedural_cf_v3_families_disjoint_and_valid() -> None:
    assert len(cf.TRAIN_WORLD_FAMILIES) == 14
    assert len(cf.EVAL_WORLD_FAMILIES) == 6
    assert cf.TRAIN_WORLD_FAMILIES.isdisjoint(cf.EVAL_WORLD_FAMILIES)

    tr = cf.build_procedural_train_worlds(n_triplets=140, seed=123)
    assert len(tr) == 140 * 3
    seen_train = {r["source_family"] for r in tr}
    assert seen_train == cf.TRAIN_WORLD_FAMILIES

    ev = cf.build_procedural_eval_holdout(n_triplets=36, seed=456)
    assert len(ev) == 36 * 3
    seen_eval = {r["source_family"] for r in ev}
    assert seen_eval == cf.EVAL_WORLD_FAMILIES

    for dataset in (tr, ev):
        groups: dict[str, dict[str, dict]] = {}
        for row in dataset:
            gid = row["metadata"]["cf_group_id"]
            rel = row["metadata"]["cf_relation"]
            groups.setdefault(gid, {})[rel] = row
        for gid, parts in groups.items():
            assert set(parts.keys()) == {"base", "decisive_flip", "irrelevant_perturbation"}, gid
            assert parts["base"]["gold"] != parts["decisive_flip"]["gold"], (gid, parts["base"]["source_family"])
            assert parts["irrelevant_perturbation"]["gold"] == parts["base"]["gold"], gid


def test_replay_extract_soft_probs_and_scripts_compile() -> None:
    for name in (
        "build_procedural_cf_worlds.py",
        "train_herb_r_cf_joint.py",
        "train_herb150m_v2.py",
        "serve_kestrel_playground.py",
    ):
        py_compile.compile(str(SCRIPTS_DIR / name), doraise=True)

    sp_choice = trainer_cf._extract_soft_probs({"a": 0.2, "b": 0.6, "c": 0.2}, ["a", "b", "c"], "choice")
    assert sp_choice is not None and abs(sum(sp_choice) - 1.0) < 1e-6 and sp_choice[1] == 0.6

    sp_noul = trainer_cf._extract_soft_probs({"false": 0.25, "true": 0.75}, ["no", "yes"], "noul")
    assert sp_noul == [0.25, 0.75]
