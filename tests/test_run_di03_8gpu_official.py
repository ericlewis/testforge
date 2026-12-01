"""Unit tests for `scripts/run_di03_8gpu_official.py`."""

from __future__ import annotations

import gzip
import json
from pathlib import Path

from scripts.run_di03_8gpu_official import (
    build_shard_command,
    merge_shard_results,
    shard_jsonl_round_robin,
)

VALID_SHA = "6bff1d3c61164c958b8fb79771b16278b7862b41"


def test_shard_and_deterministic_merge_preserves_order(tmp_path: Path):
    rows = [{"run_id": f"bench:{i}", "state": f"s{i}"} for i in range(17)]
    shard_paths, canonical_ids = shard_jsonl_round_robin(rows, num_shards=4, shard_dir=tmp_path / "shards")
    assert len(shard_paths) == 4
    assert canonical_ids == [f"bench:{i}" for i in range(17)]

    # Simulate each shard writing results.jsonl (even in shuffled order)
    shard_results = []
    for idx, sp in enumerate(shard_paths):
        out_res = tmp_path / f"res_{idx}.jsonl"
        with gzip.open(sp, "rt", encoding="utf-8") as fh:
            shard_rows = [json.loads(line) for line in fh]
        shard_rows.reverse()
        with out_res.open("w", encoding="utf-8") as out_fh:
            for r in shard_rows:
                out_fh.write(json.dumps({"run_id": r["run_id"], "status": "ok"}) + "\n")
        shard_results.append(out_res)

    jsonl_path, gz_path, counts = merge_shard_results(shard_results, canonical_ids, tmp_path / "merged")
    assert counts == {"ok": 17, "unsupported": 0, "error": 0, "other": 0}
    merged_ids = [json.loads(line)["run_id"] for line in jsonl_path.read_text(encoding="utf-8").splitlines()]
    assert merged_ids == canonical_ids
    with gzip.open(gz_path, "rt", encoding="utf-8") as fh:
        gz_ids = [json.loads(line)["run_id"] for line in fh]
    assert gz_ids == canonical_ids


def test_merge_detects_missing_and_duplicate_ids(tmp_path: Path):
    f0 = tmp_path / "r0.jsonl"
    f1 = tmp_path / "r1.jsonl"
    f0.write_text(json.dumps({"run_id": "a", "status": "ok"}) + "\n", encoding="utf-8")
    f1.write_text(json.dumps({"run_id": "a", "status": "ok"}) + "\n", encoding="utf-8")

    # Missing 'b'
    try:
        merge_shard_results([f0, f1], ["a", "b"], tmp_path / "m1")
        assert False, "expected RuntimeError for missing run_id"
    except RuntimeError as exc:
        assert "Missing 1" in str(exc)

    # Duplicate 'a'
    try:
        merge_shard_results([f0, f1], ["a"], tmp_path / "m2")
        assert False, "expected RuntimeError for duplicate run_id"
    except RuntimeError as exc:
        assert "duplicate" in str(exc)


def test_build_shard_command_pins_revision_and_32k(tmp_path: Path):
    cmd = build_shard_command(
        python_exe="/usr/bin/python3",
        shard_rows_path=tmp_path / "s0.jsonl.gz",
        shard_out_dir=tmp_path / "o0",
        model="ericlewis/herb-150m",
        revision=VALID_SHA,
        max_seq_len=32768,
        orders=1,
    )
    joined = " ".join(cmd)
    assert "--edition 0.3" in joined
    assert f"revision={VALID_SHA}" in joined
    assert "max_seq_len=32768" in joined
    assert "testforge.eval.di_herb_engine:HerbEngine" in joined
