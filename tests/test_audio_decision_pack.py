"""Unit tests for `build_audio_decision_pack.py` (disjointness, firewall, AV/WAV integrity)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pyarrow.parquet as pq

_REPO = Path(__file__).resolve().parent.parent
for _p in (str(_REPO / "src"), str(_REPO / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from build_audio_decision_pack import build_audio_decision_packs  # noqa: E402


def _write_dummy_firewall(path: Path) -> None:
    fw = {
        "schema_version": "eval_firewall_v1",
        "text_hashes": ["0" * 64],
        "case_ids": ["__dummy_sealed_case__"],
    }
    path.write_text(json.dumps(fw), encoding="utf-8")


def test_build_audio_decision_packs_disjoint_and_firewall_go(tmp_path: Path) -> None:
    fw_path = tmp_path / "eval_firewall_v1.json"
    _write_dummy_firewall(fw_path)
    train_dir = tmp_path / "train"
    eval_dir = tmp_path / "eval"

    summary = build_audio_decision_packs(
        train_out=train_dir,
        eval_out=eval_dir,
        firewall_path=fw_path,
        n_train_per_family=12,
        n_eval_per_family=8,
        seed=20261201,
    )
    assert summary["train_rows"] == 48
    assert summary["eval_rows"] == 32
    assert summary["audio_sha256_train_eval_overlap"] == 0
    assert summary["train_receipt"]["verdict"] == "GO"
    assert summary["eval_receipt"]["verdict"] == "GO"

    eval_tbl = pq.read_table(str(eval_dir / "eval_sealed.parquet")).to_pylist()
    assert len(eval_tbl) == 32
    for row in eval_tbl:
        assert (eval_dir / row["audio_path"]).is_file()
        if row["image_path"] is not None:
            assert (eval_dir / row["image_path"]).is_file()
