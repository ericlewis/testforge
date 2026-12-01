import json

import numpy as np
import pytest

import extract_vela3_kd_logits as E


def test_average_order_unperm_and_bias_cancel():
    true = np.array([2.0, 0.0, -1.0, 1.0])
    bias = 0.7 * np.arange(4)
    z1 = true + bias
    z2 = (true[::-1]) + bias  # scored in reversed order
    avg = E.average_order_logits(z1, z2)
    assert np.allclose(avg, true + bias.mean() * 0 + 0.5 * (bias + bias[::-1]))
    assert np.allclose(avg - avg.mean(), true - true.mean())


def test_blend_modes():
    k = np.array([0.6, 0.3, 0.1]); v = np.array([0.2, 0.7, 0.1])
    p, s = E.blend_teacher_distributions(k, v, 1, "vela_only")
    assert np.allclose(p, v) and s == "vela"
    p, _ = E.blend_teacher_distributions(k, v, 0, "ensemble_50_50")
    assert np.allclose(p, 0.5 * k + 0.5 * v)
    p, s = E.blend_teacher_distributions(k, v, 1)  # agree
    assert np.allclose(p, 0.5 * k + 0.5 * v) and "agree" in s
    p, s = E.blend_teacher_distributions(k, v, 0)  # disagree, v[0]=.2<.5
    assert np.allclose(p, k) and s == "karpo_fallback"
    p, s = E.blend_teacher_distributions(None, v, 0)
    assert s == "gold_fallback" and p.argmax() == 0 and np.isclose(p.sum(), 1)
    p, _ = E.blend_teacher_distributions(k, np.array([0.45, 0.4, 0.15]), 1, min_gold_prob=0.4)
    assert np.isclose(p.sum(), 1)


@pytest.mark.parametrize("name", ["hold-domain.jsonl", "test-safety.jsonl", "eval_sealed.jsonl", "dev.jsonl"])
def test_leak_paths_rejected(name):
    with pytest.raises(ValueError):
        E.assert_no_eval_split_leakage(path=f"data/{name}")
    E.assert_no_eval_split_leakage(path=f"data/{name}", allow_eval_probe=True)


def test_leak_rows_and_allowed():
    with pytest.raises(ValueError):
        E.assert_no_eval_split_leakage(rows=[{"split": "hold"}])
    E.assert_no_eval_split_leakage(path="x/train.jsonl", rows=[{"split": "train"}])
    E.assert_no_eval_split_leakage(path="bucket/stage3_ready/a.parquet")


def test_dry_run_roundtrip(tmp_path):
    import pyarrow.parquet as pq
    (tmp_path / "data").mkdir()
    inp = tmp_path / "data" / "train.jsonl"
    rows = [{"state": f"s{i}", "question": "q", "options": ["a", "b", "c"], "gold_idx": i % 3,
             "karpo_probs": [0.5, 0.3, 0.2], "split": "train", "source_slice": "x"} for i in range(6)]
    inp.write_text("\n".join(json.dumps(r) for r in rows))
    out = tmp_path / "o.parquet"
    assert E.main(["--inputs", str(inp), "--output", str(out), "--dry-run"]) == 0
    t = pq.read_table(out).to_pylist()
    assert len(t) == 6
    for c in ["state", "question", "options", "kind", "teacher_probs", "gold_idx", "source_slice",
              "vela_correct", "vela_gold_prob", "vela_entropy", "teacher_source"]:
        assert c in t[0]
    for r in t:
        assert np.isclose(sum(r["teacher_probs"]), 1.0) and min(r["teacher_probs"]) >= 0


def test_dry_run_rejects_leak(tmp_path):
    (tmp_path / "data").mkdir()
    p = tmp_path / "data" / "dev.jsonl"; p.write_text("{}")
    with pytest.raises(ValueError):
        E.main(["--inputs", str(p), "--output", str(tmp_path / "o.parquet"), "--dry-run"])


def test_weak_vela3_slice_guard():
    for bad in ("v38_pyexec_karpo_kd.parquet", "v39_arts_math_karpo_kd.parquet", "v41_causal_karpo_kd.parquet"):
        with pytest.raises(ValueError):
            E.assert_no_weak_vela3_slices(path=f"stage3_ready/{bad}")
    with pytest.raises(ValueError):
        E.assert_no_weak_vela3_slices(rows=[{"workflow": "invoice_matching"}])
    # Allowed strong slices
    E.assert_no_weak_vela3_slices(path="stage3_ready/v45_real_causal_math_karpo_kd.parquet", rows=[{"workflow": "repair_triage"}])
    # Explicit override works
    E.assert_no_weak_vela3_slices(path="stage3_ready/v38_pyexec_karpo_kd.parquet", allow_weak_slices=True)


def test_nested_stage3_ready_parquet_schema(tmp_path):
    """Regression test for #291/#292: nested questions/gold JSON strings in stage3_ready parquets."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    (tmp_path / "data").mkdir()
    inp = tmp_path / "data" / "v45_real_causal_train.parquet"
    nested_rows = [
        {
            "state": json.dumps({"premise": "Rain caused wet grass."}),
            "questions": json.dumps({
                "q0": {
                    "type": "choice",
                    "instructions": "Which happened first?",
                    "criteria": {"a": "Rain", "b": "Wet grass"},
                }
            }),
            "gold": json.dumps({"q0": {"probabilities": {"a": 1.0, "b": 0.0}}}),
            "teacher_probs": json.dumps({"q0": {"a": 0.85, "b": 0.15}}),
            "source_family": "v45_real_causal",
        }
    ]
    pq.write_table(pa.Table.from_pylist(nested_rows), inp)
    out = tmp_path / "out_nested.parquet"
    assert E.main(["--inputs", str(inp), "--output", str(out), "--dry-run"]) == 0
    recs = pq.read_table(out).to_pylist()
    assert len(recs) == 1
    assert recs[0]["gold_idx"] == 0
    assert len(recs[0]["options"]) == 2
    assert np.isclose(sum(recs[0]["teacher_probs"]), 1.0)
