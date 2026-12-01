"""Unit tests for `scripts/package_di_submission.py`."""

from __future__ import annotations

import gzip
import json
from pathlib import Path

from scripts.package_di_submission import main, render_submission_files, validate_run_dir

VALID_SHA = "6bff1d3c61164c958b8fb79771b16278b7862b41"


def _write_fake_run(
    run_dir: Path,
    *,
    complete: bool = True,
    on_overflow: str = "error",
    rows: list[dict] | None = None,
) -> None:
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "scores.json").write_text(
        json.dumps(
            {
                "edition": "0.3",
                "decision_index": 43.03,
                "scores": {"balanced_skill": 43.03, "balanced_raw": 57.25, "breadth_skill": 38.61},
                "completed": 140178,
                "complete": complete,
            }
        ),
        encoding="utf-8",
    )
    (run_dir / "environment.json").write_text(
        json.dumps({"provenance": {"on_overflow": on_overflow, "max_seq_len": 32768}}),
        encoding="utf-8",
    )
    rows = rows if rows is not None else [{"run_id": "r1", "status": "ok"}, {"run_id": "r2", "status": "ok"}]
    with gzip.open(run_dir / "results.jsonl.gz", "wt", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r) + "\n")


def test_validate_and_render_happy_path(tmp_path: Path):
    run_dir = tmp_path / "run"
    _write_fake_run(run_dir)
    report = validate_run_dir(run_dir, model_revision=VALID_SHA)
    assert report.ok is True
    assert report.public_index == 43.03
    assert report.ok_rows == 2
    assert report.error_rows == 0

    files = render_submission_files(
        report,
        model_name="Herb-150M",
        model_repo="ericlewis/herb-150m",
        model_revision=VALID_SHA,
        release_tag="v1.1.4",
        results_dataset="ericlewis/herb-150m-decision-index-results",
        results_dataset_sha="abcdef1234567890",
        run_subdir="runs/herb-150m-v1.1.4",
        kit_commit="25c6ec7",
        hardware_summary="1x NVIDIA GB10",
    )
    assert "43.03" in files["submissions_table_row.md"]
    assert VALID_SHA in files["submissions_herb150m_README.md"]
    assert "Decision Index 0.4" in files["space_post.md"]


def test_rejects_short_sha_incomplete_overflow_and_errors(tmp_path: Path):
    run_dir = tmp_path / "bad_run"
    _write_fake_run(
        run_dir,
        complete=False,
        on_overflow="truncate",
        rows=[{"run_id": "r1", "status": "ok"}, {"run_id": "r2", "status": "error"}],
    )
    report = validate_run_dir(run_dir, model_revision="6bff1d3c")
    assert report.ok is False
    joined = "\n".join(report.errors)
    assert "40-char" in joined
    assert "complete=False" in joined
    assert "on_overflow" in joined
    assert "status='error'" in joined


def test_cli_end_to_end(tmp_path: Path):
    run_dir = tmp_path / "run"
    out_dir = tmp_path / "out"
    _write_fake_run(run_dir)
    rc = main(["--run-dir", str(run_dir), "--out-dir", str(out_dir), "--model-revision", VALID_SHA])
    assert rc == 0
    assert (out_dir / "submissions_table_row.md").is_file()
    assert (out_dir / "submissions_herb150m_README.md").is_file()
    assert (out_dir / "pr_body.md").is_file()
    assert (out_dir / "space_post.md").is_file()
