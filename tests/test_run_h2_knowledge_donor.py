"""CPU unit tests for scripts/run_h2_knowledge_donor.py."""

from __future__ import annotations

import importlib.util
from pathlib import Path


def _load_module():
    script_path = Path(__file__).resolve().parents[1] / "scripts" / "run_h2_knowledge_donor.py"
    spec = importlib.util.spec_from_file_location("run_h2_knowledge_donor", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_split_disjoint_rows_seed_9115_zero_overlap():
    mod = _load_module()
    rows = [{"id": f"r{i}"} for i in range(1000)]
    holdout, train = mod.split_disjoint_rows(rows, seed=9115, holdout_n=300, max_train=500)
    assert len(holdout) == 300
    assert len(train) == 500
    h_ids = {r["id"] for r in holdout}
    t_ids = {r["id"] for r in train}
    assert h_ids.isdisjoint(t_ids)
    # Deterministic across repeated calls
    holdout2, train2 = mod.split_disjoint_rows(rows, seed=9115, holdout_n=300, max_train=500)
    assert holdout2 == holdout
    assert train2 == train
