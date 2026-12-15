"""Unit & receipt regression tests for `scripts/preflight_loop_guard.py`."""

from __future__ import annotations

import json
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT / "scripts"))

from preflight_loop_guard import check_calib_json, check_dataset_jsonl, check_di_run_dir  # noqa: E402


def test_dataset_guard_blocks_toxic_and_pure_gold_overwrite(tmp_path: Path) -> None:
    clean_p = tmp_path / "clean.jsonl"
    clean_p.write_text(
        json.dumps({"id": "row_1", "source": "wave8_1_email_hygiene", "gold": {"q": "yes"}}) + "\n"
        + json.dumps({"id": "row_2", "source": "cfcolor", "gold": {"q": "A"}, "teacher_probs": {}}) + "\n",
        encoding="utf-8",
    )
    ok, rep = check_dataset_jsonl(clean_p)
    assert ok is True
    assert rep["toxic_rows"] == 0
    assert rep["protected_gold_overwrites"] == 0

    toxic_p = tmp_path / "toxic.jsonl"
    toxic_p.write_text(
        json.dumps({"id": "stage13_cladder_1", "source": "stage13_cladder_prob", "gold": {"q": "yes"}}) + "\n",
        encoding="utf-8",
    )
    ok, rep = check_dataset_jsonl(toxic_p)
    assert ok is False
    assert rep["toxic_rows"] == 1

    overwrite_p = tmp_path / "overwrite.jsonl"
    overwrite_p.write_text(
        json.dumps(
            {
                "id": "email_1",
                "source": "wave8_1_email_hygiene",
                "gold": {"q": "yes"},
                "teacher_probs": {"q": {"yes": 0.68, "no": 0.32}},
            }
        )
        + "\n",
        encoding="utf-8",
    )
    ok, rep = check_dataset_jsonl(overwrite_p)
    assert ok is False
    assert rep["protected_gold_overwrites"] == 1


def test_calib_guard_enforces_zero_bias(tmp_path: Path) -> None:
    good_p = tmp_path / "calib_ok.json"
    good_p.write_text(json.dumps({"choice": {"T": 0.95}, "noul": {"T": 2.8, "b": 0.0}}), encoding="utf-8")
    ok, _ = check_calib_json(good_p)
    assert ok is True

    bad_p = tmp_path / "calib_bad.json"
    bad_p.write_text(json.dumps({"choice": {"T": 1.0}, "noul": {"T": 2.8, "b": -0.45}}), encoding="utf-8")
    ok, rep = check_calib_json(bad_p)
    assert ok is False
    assert any("zero_bias" in e for e in rep["errors"])


def test_di_run_guard_and_committed_release_receipts(tmp_path: Path) -> None:
    rel_dir = _REPO_ROOT / "receipts" / "herb_r_150m_v1"
    cal_ok, _ = check_calib_json(rel_dir / "calib.json")
    assert cal_ok is True

    run_dir = tmp_path / "di_run"
    run_dir.mkdir()
    (run_dir / "scores.json").write_text(
        (rel_dir / "official_di03_140k" / "scores.json").read_text(encoding="utf-8"),
        encoding="utf-8",
    )
    (run_dir / "benchmark-summary.json").write_text(
        (rel_dir / "official_di03_140k" / "benchmark-summary.json").read_text(encoding="utf-8"),
        encoding="utf-8",
    )
    (run_dir / "environment.json").write_text(
        json.dumps({"provenance": {"on_overflow": "error", "max_seq_len": 32768}}),
        encoding="utf-8",
    )
    ok, rep = check_di_run_dir(run_dir, revision="a" * 40, skip_results_scan=True)
    assert ok is True
    assert rep["completed"] == 140178
    assert rep["error_rows"] == 0

    bad_ok, bad_rep = check_di_run_dir(run_dir, revision="not-a-sha", skip_results_scan=True)
    assert bad_ok is False
    assert any("40-char" in e for e in bad_rep["errors"])
