"""Unit tests for `scripts/render_benchmark_scorecard.py`."""

from __future__ import annotations

import json
from pathlib import Path

from scripts.render_benchmark_scorecard import main, render_scorecard


def test_render_scorecard_with_all_receipts(tmp_path: Path):
    (tmp_path / "eval_harness").mkdir(parents=True)
    (tmp_path / "research" / "multi_image_box_pilot_20261201").mkdir(parents=True)
    (tmp_path / "decision_index_submissions" / "herb150m_v114").mkdir(parents=True)

    (tmp_path / "eval_harness" / "vela3_head_to_head_20261201.json").write_text(
        json.dumps(
            {
                "vela3_fast_380m": {
                    "entity_other_v1_overall": {"accuracy": 0.753},
                    "entity_other_v1_by_workflow": {
                        "invoice_matching": {"accuracy": 0.5667},
                        "repair_triage": {"accuracy": 0.925},
                        "other_sink_demo01_sealed": {"accuracy": 0.9091},
                    },
                    "h2a_seed9115_macro_acc": 0.52,
                },
                "vela3_fast_vision": {
                    "multi_image_box_sealed_v1": {
                        "acc50": 0.0667,
                        "point_acc": 0.1583,
                        "miou": 0.0741,
                        "absent_fp_rate": 0.9333,
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    (tmp_path / "research" / "multi_image_box_pilot_20261201" / "pilot2_report.json").write_text(
        json.dumps(
            {
                "experiment_1_zeroshot": {
                    "zs_a_prod_single": {"acc50": 0.0083, "acc75": 0.0083, "point_acc": 0.0333, "miou": 0.0548, "absent_fp_rate": 0.0333}
                },
                "experiment_2_v25_pilot": {
                    "v25_cross_ref_rust_spec": {"acc50": 0.60, "acc75": 0.425, "point_acc": 0.725, "miou": 0.5584, "absent_fp_rate": 0.1333},
                    "v25_full_adapter": {"acc50": 0.625, "acc75": 0.125, "point_acc": 0.817, "miou": 0.5102, "absent_fp_rate": 0.10},
                },
            }
        ),
        encoding="utf-8",
    )
    (tmp_path / "decision_index_submissions" / "herb150m_v114" / "scores.json").write_text(
        json.dumps(
            {
                "complete": True,
                "decision_index": 43.03,
                "scores": {"balanced_skill": 43.03, "balanced_raw": 57.25, "breadth_skill": 38.61},
                "completed": 140178,
            }
        ),
        encoding="utf-8",
    )

    md = render_scorecard(tmp_path)
    assert "60.00%" in md
    assert "0.5584" in md
    assert "75.30%" in md
    assert "43.03" in md
    assert "140,178" in md


def test_render_scorecard_handles_empty_bucket_cleanly(tmp_path: Path):
    out = tmp_path / "SCORECARD.md"
    rc = main(["--bucket-dir", str(tmp_path), "--out", str(out)])
    assert rc == 0
    text = out.read_text(encoding="utf-8")
    assert "Pending" in text
    assert "running on `bliss`" in text
