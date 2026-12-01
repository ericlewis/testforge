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
    assert "Pending `ablation_20261129/herb150m_cluster_e_di435_campaign/di03_full_o1_winner/scored/`" in text
    assert "Pending `eval_harness/clairic_flash_foil_20261201.json`" in text


def test_render_scorecard_cluster_e_post_run_diff_and_clairic(tmp_path: Path):
    base_dir = tmp_path / "decision_index_submissions" / "herb150m_v114"
    ce_o1_dir = tmp_path / "ablation_20261129" / "herb150m_cluster_e_di435_campaign" / "di03_full_o1_winner" / "scored"
    ce_o4_dir = tmp_path / "ablation_20261129" / "herb150m_cluster_e_di435_campaign" / "di03_full_o4_winner" / "scored"
    eval_dir = tmp_path / "eval_harness"
    for d in (base_dir, ce_o1_dir, ce_o4_dir, eval_dir):
        d.mkdir(parents=True)

    (base_dir / "scores.json").write_text(
        json.dumps(
            {
                "complete": True,
                "decision_index": 43.03,
                "scores": {"balanced_skill": 43.03, "balanced_raw": 57.25, "breadth_skill": 38.61},
                "areas": [{"id": "tools", "skill": 0.60}, {"id": "knowledge", "skill": 0.16}],
                "completed": 140178,
            }
        ),
        encoding="utf-8",
    )
    (base_dir / "benchmark-summary.json").write_text(
        json.dumps(
            {
                "benchmarks": [
                    {"catalog_id": 1, "dataset": "BFCL", "metric": "acc", "score": 0.88},
                    {"catalog_id": 3, "dataset": "API-Bank", "metric": "acc", "score": 0.70},
                ]
            }
        ),
        encoding="utf-8",
    )

    for cdir, di_val, bfcl_val, api_val in (
        (ce_o1_dir, 44.62, 0.91, 0.74),
        (ce_o4_dir, 44.85, 0.92, 0.75),
    ):
        (cdir / "scores.json").write_text(
            json.dumps(
                {
                    "complete": True,
                    "decision_index": di_val,
                    "scores": {"balanced_skill": di_val, "balanced_raw": 59.10, "breadth_skill": 40.20},
                    "areas": [{"id": "tools", "skill": 0.63}, {"id": "knowledge", "skill": 0.18}],
                    "completed": 140178,
                }
            ),
            encoding="utf-8",
        )
        (cdir / "benchmark-summary.json").write_text(
            json.dumps(
                {
                    "benchmarks": [
                        {"catalog_id": 1, "dataset": "BFCL", "metric": "acc", "score": bfcl_val},
                        {"catalog_id": 3, "dataset": "API-Bank", "metric": "acc", "score": api_val},
                    ]
                }
            ),
            encoding="utf-8",
        )

    (eval_dir / "clairic_flash_foil_20261201.json").write_text(
        json.dumps(
            {
                "schema_version": "clairic_flash_foil_v1",
                "model": "Cloudflare/clairic-flash",
                "span_eval_sealed_v1": {
                    "pii": {
                        "exact_text_f1": 0.8966,
                        "median_ms": 23218.3,
                        "p95_ms": 24290.5,
                        "mean_output_tokens": 301.0,
                    }
                },
            }
        ),
        encoding="utf-8",
    )

    md = render_scorecard(tmp_path)
    assert "Cluster E di435 winner" in md
    assert "44.62" in md
    assert "44.85" in md
    assert "DI 0.3 Diff Verdict: **GO** (`43.03 -> 44.62`, `+1.59`)" in md
    assert "DI 0.3 Diff Verdict: **GO** (`43.03 -> 44.85`, `+1.82`)" in md
    assert "API-Bank" in md
    assert "BFCL" in md
    assert "Cloudflare/clairic-flash" in md
    assert "60x smaller" in md
