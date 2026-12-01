"""Tests for Workbench Live Benchmark & Latency Scorecard (`GET /api/benchmarks/scorecard`)."""

from __future__ import annotations

import json
import threading
import urllib.request
from pathlib import Path

from testforge.box.scorecard import build_benchmarks_scorecard
from testforge.box.workbench import WorkbenchApp, create_workbench_server


def test_scorecard_safe_fallbacks_when_bucket_missing(tmp_path: Path) -> None:
    sc = build_benchmarks_scorecard(bucket_root=tmp_path / "does_not_exist")
    for key in ("latency_wave1", "router_suite", "router_lora_v2", "adapters_live", "multi_image_box", "mm_v211_cal"):
        assert key in sc
        assert sc[key]["available"] is False
    assert sc["updated_at"]


def test_scorecard_parses_track1_and_track2_adapter_receipts(tmp_path: Path) -> None:
    b = tmp_path / "bucket"
    (b / "eval_harness").mkdir(parents=True)
    (b / "perf" / "live_adapters_20261201").mkdir(parents=True)
    (b / "perf" / "track2_router_lora_20261201").mkdir(parents=True)

    (b / "eval_harness" / "live_track1_span_cert_20261201.json").write_text(
        json.dumps({"url": "https://herb.ericlewis.ai/v1/systemone", "tracks": {"span": {"verdict": "GO", "passed": "5/5"}}}),
        encoding="utf-8",
    )
    (b / "perf" / "live_adapters_20261201" / "live_l4_track1_span_herb_sha_4059360.json").write_text(
        json.dumps({
            "timestamp_utc": "2026-12-01T05:08:33Z",
            "base_off_adapter": {"infer_ms": {"p50": 4.76}},
            "span": {"span_pii": {"infer_ms": {"p50": 10.29}}},
        }),
        encoding="utf-8",
    )
    (b / "perf" / "track2_router_lora_20261201" / "blossom_router_and_span_premerged_receipt.json").write_text(
        json.dumps({
            "timestamp_utc": "2026-12-01T05:12:34Z",
            "capabilities": {"span": True, "router": True},
            "off_adapter_exact_zero": True,
            "off_adapter_max_abs_diff": 0.0,
            "router": {"router_1q": {"gpu_infer_ms": {"p50": 3.47}}},
        }),
        encoding="utf-8",
    )
    sc = build_benchmarks_scorecard(bucket_root=b)
    assert sc["adapters_live"]["available"] is True
    assert sc["adapters_live"]["track1_span_cert"]["verdict"] == "GO"
    assert sc["adapters_live"]["live_l4_track1_span"]["span_pii_p50_ms"] == 10.29
    assert sc["adapters_live"]["track2_premerged_router"]["router_1q_gpu_infer_p50_ms"] == 3.47
    assert sc["adapters_live"]["track2_premerged_router"]["off_adapter_exact_zero"] is True


def test_scorecard_parses_all_four_receipt_types_and_serves_http(
    tmp_path: Path, monkeypatch
) -> None:
    b = tmp_path / "bucket"
    (b / "perf" / "live_post_wave1_20261201").mkdir(parents=True)
    (b / "eval_harness").mkdir(parents=True)
    (b / "research" / "multi_image_box_pilot_20261201").mkdir(parents=True)
    (b / "calibration" / "mm_v21_evals_crosscheck_20261201").mkdir(parents=True)

    (b / "perf" / "live_post_wave1_20261201" / "herb150m_live_post_wave1.json").write_text(
        json.dumps(
            {
                "schema_version": 1,
                "meta": {"model": "herb-150m"},
                "results": [
                    {
                        "suite": "short",
                        "name": "short_1q_noul",
                        "requests": 10,
                        "ok_count": 10,
                        "error_count": 0,
                        "qps": 19.0,
                        "e2e_ms": {"p50": 46.01, "p95": 90.66},
                        "x_herb_upstream_ms": {"p50": 16.0, "min": 10.0},
                        "server_timing": {"parse": {"p50": 0.01, "max": 0.02}, "infer": {"p50": 3.64}, "total": {"p50": 4.1}},
                        "parse_spike_rate": 0.0,
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    (b / "perf" / "live_post_wave1_20261201" / "omni_live_post_wave1.json").write_text(
        json.dumps(
            {
                "schema_version": 1,
                "meta": {"model": "herb-omni"},
                "results": [
                    {
                        "suite": "short",
                        "name": "short_1q_noul",
                        "requests": 10,
                        "ok_count": 10,
                        "error_count": 0,
                        "qps": 20.0,
                        "e2e_ms": {"p50": 50.05, "p95": 91.65},
                        "x_herb_upstream_ms": {"p50": 13.0, "min": 10.0},
                        "server_timing": {"parse": {"p50": 0.01, "max": 0.03}, "infer": {"p50": 3.73}, "total": {"p50": 4.2}},
                        "parse_spike_rate": 0.0,
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    (b / "eval_harness" / "router_signal_suite_v114.json").write_text(
        json.dumps(
            {
                "model": "ericlewis/herb-150m",
                "revision": "6bff1d3c",
                "signals": ["tool_need", "feedback"],
                "results": [
                    {
                        "signal": "tool_need",
                        "split": "hold-bfcl",
                        "n": 800,
                        "metric": "f1",
                        "herb_score": 0.942,
                        "competitors": {"Decision-1.0-Route-0.6B": {"score": 0.896}},
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    (b / "research" / "multi_image_box_pilot_20261201" / "pilot2_report.json").write_text(
        json.dumps(
            {
                "experiment_1_zeroshot": {
                    "zs_a_prod_single": {"acc50": 0.008, "miou": 0.055, "point_acc": 0.033}
                },
                "experiment_2_v25_pilot": {
                    "single_image_chart_canary": {"exact_zero_regression": True, "canary_acc50": 1.0},
                    "v25_cross_ref_rust_spec": {
                        "trainable_params": 117126,
                        "sealed_v1_metrics": {"acc50": 0.60, "acc75": 0.425, "point_acc": 0.725, "miou": 0.558},
                    },
                },
            }
        ),
        encoding="utf-8",
    )
    (b / "calibration" / "mm_v21_evals_crosscheck_20261201" / "mm_v211_ood_crossgrade.json").write_text(
        json.dumps(
            {
                "timestamp_utc": "2026-12-01T01:14:00Z",
                "models": {
                    "omni_bf16": {
                        "repo": "ericlewis/herb-omni@239a25d6",
                        "evals": {
                            "adb_v0_full_audio": {
                                "v21_prod_inherited_text": {"n": 1989, "nll": 1.9836, "ece": 0.3220},
                                "v211_staged": {"n": 1989, "nll": 1.5051, "ece": 0.1604},
                            }
                        },
                    }
                },
            }
        ),
        encoding="utf-8",
    )

    monkeypatch.setenv("TESTFORGE_BUCKET_ROOT", str(b))
    repo_root = Path(__file__).resolve().parent.parent
    app = WorkbenchApp(repo_root / "workflows", tmp_path / "box")
    srv = create_workbench_server(app, host="127.0.0.1", port=0)
    base_url = f"http://127.0.0.1:{srv.server_address[1]}"
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        with urllib.request.urlopen(f"{base_url}/api/benchmarks/scorecard", timeout=5.0) as resp:
            assert resp.status == 200
            sc = json.loads(resp.read().decode("utf-8"))
        assert sc["latency_wave1"]["available"] is True
        assert sc["latency_wave1"]["endpoints"]["herb-150m"]["short_1q_e2e_p50_ms"] == 46.01
        assert sc["latency_wave1"]["endpoints"]["herb-omni"]["parse_spike_rate"] == 0.0
        assert sc["router_suite"]["available"] is True
        assert sc["router_suite"]["wins_count"] == 1
        assert sc["multi_image_box"]["arms"]["v25_cross_ref_rust_spec"]["acc50"] == 0.60
        assert sc["mm_v211_cal"]["models"]["omni_bf16"]["evals"]["adb_v0_full_audio"]["v211_ece"] == 0.1604
    finally:
        srv.shutdown()
        srv.server_close()
