"""Unit tests for `scripts/render_clairic_vs_herb_card.py`."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from scripts.render_clairic_vs_herb_card import (
    SCHEMA_VERSION,
    build_comparison_card,
    main,
    render_markdown,
)


def _sample_clairic_v1() -> dict:
    return {
        "schema_version": "clairic_flash_foil_v1",
        "model": "Cloudflare/clairic-flash",
        "revision": "main",
        "license": "Apache-2.0",
        "architecture": "qwen2_5_9b_xgrammar",
        "device": "gb10",
        "load_sec": 78.34,
        "idle_vram_mib": 18198.3,
        "peak_vram_mib": 21400.0,
        "demo_ner_1to1": {
            "median_ms": 1088.5,
            "runs_ms": [1088.5, 1102.0],
            "usage": {
                "state_tokens": 120,
                "image_tokens": 0,
                "schema_tokens": 90,
                "input_tokens": 210,
                "output_tokens": 31,
                "passes": 9,
            },
        },
        "span_eval_sealed_v1": {
            "pii": {
                "n_cases": 10,
                "n_pos": 8,
                "n_absent": 2,
                "exact_text_precision": 1.0,
                "exact_text_recall": 0.8125,
                "exact_text_f1": 0.8966,
                "absent_fpr": 0.0,
                "median_ms": 23218.3,
                "p95_ms": 24290.5,
                "mean_output_tokens": 301.0,
            }
        },
        "realworld_vision_demo": {
            "n": 11,
            "real_acc": 0.7273,
            "blank_acc": 0.3636,
            "real_minus_blank_lift_pp": 36.36,
            "flip_rate": 0.3636,
            "median_ms": 1450.0,
            "p95_ms": 1890.0,
        },
    }


def _sample_herb150m_perf() -> dict:
    return {
        "model": "herb-150m",
        "base_off_adapter": {
            "infer_ms": {"p50": 5.39, "p95": 5.68},
            "e2e_ms": {"p50": 5.972, "p95": 6.517},
            "usage": {"input_tokens": 373},
            "has_output_tokens": False,
        },
        "span": {
            "span_pii": {
                "infer_ms": {"p50": 8.54, "p95": 9.28},
                "usage": {"input_tokens": 39},
                "has_output_tokens": False,
            }
        },
    }


def test_build_comparison_card_clairic_v1_vs_herb():
    card = build_comparison_card(
        clairic_data=_sample_clairic_v1(),
        herb150m_data={"accuracy": 1.0, "p50_ms": 10.29, "p95_ms": 11.40},
        herb_omni_data={
            "candidate": {"schema_version": "omni_realworld_demo_v1", "real_acc": 0.8182},
            "p50_ms": 12.10,
            "p95_ms": 15.80,
        },
        herb150m_perf_data=None,
        clairic_source="clairic_flash_foil_20261201.json",
        herb150m_source="herb150m_span_receipt.json",
        herb_omni_source="herb_omni_demo_receipt.json",
    )

    assert card["schema_version"] == SCHEMA_VERSION
    rows = {r["model_id"]: r for r in card["rows"]}

    clairic = rows["Cloudflare/clairic-flash"]
    assert clairic["params_label"] == "9B"
    assert clairic["params_ratio_vs_foil"] == "1.0x"
    assert clairic["accuracy"] == pytest.approx(0.8966)
    assert clairic["p50_ms"] == pytest.approx(23218.3)
    assert clairic["p95_ms"] == pytest.approx(24290.5)
    assert clairic["output_tokens"] == 301.0
    assert clairic["cost_per_1m_reqs_usd"] is not None

    h150 = rows["ericlewis/herb-150m"]
    assert h150["params_label"] == "150M"
    assert h150["params_ratio_vs_foil"] == "60x smaller"
    assert h150["accuracy"] == pytest.approx(1.0)
    assert h150["p50_ms"] == pytest.approx(10.29)
    assert h150["p95_ms"] == pytest.approx(11.40)
    assert h150["output_tokens"] == 0
    assert h150["cost_per_1m_reqs_usd"] < clairic["cost_per_1m_reqs_usd"]

    homni = rows["ericlewis/herb-omni"]
    assert homni["params_label"] == "340M"
    assert homni["params_ratio_vs_foil"] == "26.5x smaller"
    assert homni["accuracy"] == pytest.approx(0.8182)
    assert homni["output_tokens"] == 0

    md = render_markdown(card)
    assert "60x smaller" in md
    assert "`0`" in md
    assert "`301`" in md
    assert "Cloudflare/clairic-flash" in md


def test_cli_end_to_end_and_pending_mode(tmp_path: Path):
    out_md = tmp_path / "CARD.md"
    out_json = tmp_path / "CARD.json"

    # Strict mode raises when clairic JSON is missing
    with pytest.raises(FileNotFoundError):
        main(["--bucket-dir", str(tmp_path), "--out-md", str(out_md), "--out-json", str(out_json)])

    # --allow-pending renders clean placeholders
    rc = main(["--bucket-dir", str(tmp_path), "--out-md", str(out_md), "--out-json", str(out_json), "--allow-pending"])
    assert rc == 0
    payload = json.loads(out_json.read_text(encoding="utf-8"))
    assert payload["rows"][0]["status"] == "pending"
    assert "Cloudflare/clairic-flash" in out_md.read_text(encoding="utf-8")

    # With clairic JSON present, writes full card
    eval_dir = tmp_path / "eval_harness"
    eval_dir.mkdir(parents=True)
    (eval_dir / "clairic_flash_foil_20261201.json").write_text(
        json.dumps(_sample_clairic_v1()),
        encoding="utf-8",
    )
    rc2 = main(["--bucket-dir", str(tmp_path), "--out-md", str(out_md), "--out-json", str(out_json)])
    assert rc2 == 0
    payload2 = json.loads(out_json.read_text(encoding="utf-8"))
    assert payload2["rows"][0]["status"] == "ready"
    assert payload2["rows"][0]["output_tokens"] == 301.0


def test_apples_to_apples_span_f1_and_live_l4_latency_never_mixes_scores_json(tmp_path: Path):
    eval_dir = tmp_path / "eval_harness"
    perf_dir = tmp_path / "perf" / "live_adapters_20261201"
    span_dir = tmp_path / "research" / "span_lora_v1"
    di_dir = tmp_path / "decision_index_submissions" / "herb150m_v114"
    for d in (eval_dir, perf_dir, span_dir, di_dir):
        d.mkdir(parents=True)

    clairic = _sample_clairic_v1()
    clairic["span_eval_sealed_v1"]["ner"] = {"exact_text_f1": 1.0, "median_ms": 20666.0, "p95_ms": 20696.1, "mean_output_tokens": 258.1}
    clairic["span_eval_sealed_v1"]["hallucination"] = {"exact_text_f1": 0.08, "median_ms": 6505.5, "p95_ms": 6718.5, "mean_output_tokens": 85.2}
    (eval_dir / "clairic_flash_foil_20261201.json").write_text(json.dumps(clairic), encoding="utf-8")

    perf = _sample_herb150m_perf()
    perf["span"]["span_pii"]["infer_ms"] = {"p50": 6.82, "p95": 7.14}
    (perf_dir / "live_l4_track2_router_and_span_herb_sha_1f3163d.json").write_text(json.dumps(perf), encoding="utf-8")

    (span_dir / "span_pii_report.json").write_text(
        json.dumps({"adapter_path": "span_pii.safetensors", "sealed_eval": {"pii": {"exact_f1": 1.0}, "ner": {"exact_f1": 0.6409}}}),
        encoding="utf-8",
    )
    (span_dir / "span_ner_report.json").write_text(
        json.dumps({"mode": "ner", "sealed_eval": {"mode": "ner", "exact_f1": 0.8667}}),
        encoding="utf-8",
    )
    (span_dir / "span_hallucination_report.json").write_text(
        json.dumps({"mode": "hallucination", "sealed_eval": {"mode": "hallucination", "exact_f1": 0.7838}}),
        encoding="utf-8",
    )
    (di_dir / "scores.json").write_text(
        json.dumps({"decision_index": 42.94, "latency_ms": {"median": 46.3, "p95": 134.1}}),
        encoding="utf-8",
    )

    out_md = tmp_path / "CARD.md"
    out_json = tmp_path / "CARD.json"
    rc = main(["--bucket-dir", str(tmp_path), "--out-md", str(out_md), "--out-json", str(out_json)])
    assert rc == 0

    card = json.loads(out_json.read_text(encoding="utf-8"))
    h150 = {r["model_id"]: r for r in card["rows"]}["ericlewis/herb-150m"]
    assert h150["accuracy"] == pytest.approx(0.8835)
    assert h150["accuracy_metric"] == "3-Mode Span F1"
    assert h150["di03_score"] == pytest.approx(42.94)
    assert h150["p50_ms"] == pytest.approx(6.82)
    assert h150["p95_ms"] == pytest.approx(7.14)
    assert card["summary"]["herb150m_span_f1_delta_pp"] == pytest.approx(22.46)
    assert card["summary"]["herb150m_di03_score"] == pytest.approx(42.94)

    md = out_md.read_text(encoding="utf-8")
    assert "88.35%" in md
    assert "42.94" in md
    assert "7.14" in md
    assert "134.10" not in md
    assert "+22.46 pp" in md
