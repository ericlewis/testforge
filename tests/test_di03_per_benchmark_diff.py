"""Unit tests for `scripts/di03_per_benchmark_diff.py`."""

from __future__ import annotations

import json
from pathlib import Path

from scripts.di03_per_benchmark_diff import compute_di03_diff, format_markdown


def _write_run(d: Path, di: float, b1: float, b2: float) -> None:
    d.mkdir(parents=True, exist_ok=True)
    (d / "scores.json").write_text(
        json.dumps(
            {
                "decision_index": di,
                "areas": [{"id": "tools", "skill": 0.60}, {"id": "knowledge", "skill": 0.14}],
            }
        ),
        encoding="utf-8",
    )
    (d / "benchmark-summary.json").write_text(
        json.dumps(
            {
                "benchmarks": [
                    {"catalog_id": 3, "dataset": "API-Bank", "metric": "acc", "score": b1},
                    {"catalog_id": 1, "dataset": "BFCL", "metric": "acc", "score": b2},
                ]
            }
        ),
        encoding="utf-8",
    )


def test_compute_di03_diff_go_and_nogo(tmp_path: Path):
    base = tmp_path / "base"
    cand = tmp_path / "cand"
    _write_run(base, 42.94, 0.70, 0.89)
    _write_run(cand, 42.50, 0.66, 0.91)
    rep = compute_di03_diff(base, cand)
    assert rep.verdict == "NO-GO"
    assert rep.delta_di == -0.44
    assert rep.benchmark_deltas[0].dataset == "API-Bank"
    assert round(rep.benchmark_deltas[0].delta_pp, 2) == -4.00
    assert rep.benchmark_deltas[-1].dataset == "BFCL"
    md = format_markdown(rep, top_k=2)
    assert "NO-GO" in md and "API-Bank" in md and "BFCL" in md

    cand2 = tmp_path / "cand2"
    _write_run(cand2, 43.30, 0.73, 0.92)
    rep2 = compute_di03_diff(base, cand2)
    assert rep2.verdict == "GO"
    assert rep2.delta_di == 0.36
