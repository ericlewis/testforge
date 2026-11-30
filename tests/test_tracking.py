from __future__ import annotations

import json
from pathlib import Path

from testforge.tracking import TrackerSession, backfill_di03_runs, extract_di03_metrics


def test_extract_di03_metrics() -> None:
    scores = {
        "engine": "v36_early600_di03_v2",
        "completed": 140178,
        "complete": True,
        "decision_index": 42.33,
        "raw_index": 56.80,
        "scores": {"balanced_skill": 42.33, "balanced_raw": 56.80, "breadth_skill": 38.04},
        "latency_ms": {"median": 2.9, "p95": 25.1},
        "areas": [
            {"id": "knowledge", "skill": 0.1394},
            {"id": "arts", "skill": 0.3150},
        ],
        "benchmarks": {
            "44": {"index_skill": 0.1144},
            "22": {"skill": 0.1826},
            "9": {"index_skill": 0.1250},
        },
    }
    summary = {"elapsed_s": 199.5, "breadth_skill": 38.04}
    m = extract_di03_metrics(scores, summary)
    assert m["di03/decision_index"] == 42.33
    assert m["di03/raw_index"] == 56.80
    assert m["di03/breadth_skill"] == 38.04
    assert m["di03/latency_median_ms"] == 2.9
    assert m["di03/elapsed_s"] == 199.5
    assert abs(m["di03/area/knowledge"] - 13.94) < 1e-6
    assert abs(m["di03/area/arts"] - 31.50) < 1e-6
    assert abs(m["di03/bm/cladder"] - 11.44) < 1e-6
    assert abs(m["di03/bm/pop909"] - 18.26) < 1e-6
    assert abs(m["di03/bm/home_appliance"] - 12.50) < 1e-6


def test_tracker_session_noop_when_disabled() -> None:
    sess = TrackerSession(enabled=False, project="test-proj", name="unit")
    assert sess.active is False
    sess.log({"loss": 0.5, "bad": float("nan")}, step=1)
    sess.log_table("tbl", ["a", "b"], [[1, 2]])
    sess.finish()

    sess_none = TrackerSession(enabled=True, backend="none")
    assert sess_none.active is False


def test_backfill_di03_runs_filters_and_deduplicates(tmp_path: Path) -> None:
    r1 = tmp_path / "rtx6000_v36_20261125" / "full_di03" / "m1"
    r1_dup = tmp_path / "rtx6000_v36_20261125" / "full_di03" / "m1_di03_v2"
    r_inc = tmp_path / "rtx6000_v36_20261125" / "full_di03" / "m_partial"
    for d in (r1, r1_dup, r_inc):
        d.mkdir(parents=True, exist_ok=True)

    payload = {
        "engine": "m1_di03_v2",
        "completed": 140178,
        "complete": True,
        "decision_index": 42.12,
        "raw_index": 56.65,
        "generated_utc": "2026-11-26T01:00:00+00:00",
        "scores": {"breadth_skill": 37.9},
        "areas": [{"id": "knowledge", "skill": 0.13}],
        "benchmarks": {},
    }
    (r1 / "scores.json").write_text(json.dumps(payload), encoding="utf-8")
    (r1_dup / "scores.json").write_text(json.dumps(payload), encoding="utf-8")
    (r_inc / "scores.json").write_text(json.dumps({**payload, "engine": "partial", "completed": 1000, "complete": False}), encoding="utf-8")

    res = backfill_di03_runs(tmp_path, backend="none")
    assert res["total_complete_files"] == 2
    assert res["unique_runs"] == 1
    assert res["unique_150m"] == 1
    assert res["individual_logged"] == 1


def test_chunk_timing_omits_fake_request_latency_and_backfills_o2_orders(tmp_path: Path) -> None:
    from testforge.tracking import _infer_orders

    scores = {
        "engine": "native_typed_flash_attention_2",
        "completed": 140178,
        "complete": True,
        "decision_index": 42.20,
        "raw_index": 56.70,
        "latency_ms": {"median": 1.1, "p95": 4.2},
        "scores": {"breadth_skill": 38.0},
        "areas": [],
        "benchmarks": {},
    }
    chunk_summary = {
        "elapsed_s": 197.3,
        "requests": 140178,
        "timing_granularity": "chunk",
        "per_request_timing_available": False,
        "throughput_rows_per_sec": 710.48,
        "chunk_wall_ms_total": 197300.0,
        "orders": 2,
    }
    m = extract_di03_metrics(scores, chunk_summary)
    assert "di03/latency_median_ms" not in m
    assert "di03/latency_p95_ms" not in m
    assert m["di03/throughput_rows_per_sec"] == 710.48
    assert m["di03/chunk_wall_ms_total"] == 197300.0

    assert _infer_orders("herb_150m_o2_di03_v2") == 2
    assert _infer_orders("herb_150m_orders2") == 2
    assert _infer_orders("herb_150m_o4_di03") == 4
    assert _infer_orders("herb_150m_plain", {"orders": 2}) == 2
    assert _infer_orders("herb_150m_plain") == 1

    r_o2 = tmp_path / "rtx6000_v36_20261125" / "full_di03" / "herb_v36_o2_di03_v2"
    r_o2.mkdir(parents=True, exist_ok=True)
    orig_payload = {
        "engine": "herb_v36_o2_di03_v2",
        "completed": 140178,
        "complete": True,
        "decision_index": 42.40,
        "raw_index": 56.90,
        "generated_utc": "2026-11-26T02:00:00+00:00",
        "scores": {"breadth_skill": 38.1},
        "areas": [],
        "benchmarks": {},
    }
    sc_file = r_o2 / "scores.json"
    orig_text = json.dumps(orig_payload)
    sc_file.write_text(orig_text, encoding="utf-8")

    logged_cfgs: list[dict] = []
    from unittest.mock import patch
    import testforge.tracking as tr_mod

    orig_init = tr_mod.TrackerSession.__init__

    def _spy_init(self, *a, **kw):
        if kw.get("job_type") == "di03_eval":
            logged_cfgs.append(dict(kw.get("config") or {}))
        orig_init(self, *a, **kw)

    with patch.object(tr_mod.TrackerSession, "__init__", _spy_init):
        res = backfill_di03_runs(tmp_path, backend="none")
    assert res["unique_runs"] == 1
    assert len(logged_cfgs) == 1
    assert logged_cfgs[0]["orders"] == 2
    # Historical receipt file must remain unmodified
    assert sc_file.read_text(encoding="utf-8") == orig_text
