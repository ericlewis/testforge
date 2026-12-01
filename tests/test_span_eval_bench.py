"""Unit tests for sealed `/v1/systemone` `"type": "span"` evaluation benchmark & contract verifier."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from testforge.eval.span_eval_bench import (
    SPAN_MODES,
    compute_auroc,
    evaluate_span_gates,
    generate_sealed_span_cases,
    main,
    materialize_sealed_span_bench,
    render_span_scorecard_markdown,
    resolve_target_text,
    scalar_to_utf16_offset,
    score_span_predictions,
    span_char_iou,
    verify_span_contract,
)


def _oracle_predictions(cases):
    preds = {}
    for c in cases:
        target_text = resolve_target_text(c["state"], c["target"])
        spans = []
        for sp in c["gold_spans"]:
            out_sp = dict(sp)
            out_sp["confidence"] = 0.96
            spans.append(out_sp)
        preds[c["case_id"]] = {
            "case_id": c["case_id"],
            "type": "span",
            "mode": c["mode"],
            "target": c["target"],
            "target_char_len": len(target_text),
            "present_prob": 0.97 if c["present"] else 0.03,
            "spans": spans,
        }
    return preds


def test_generate_sealed_span_cases_determinism_and_gold_invariants():
    cases_a = generate_sealed_span_cases(seed=20261201)
    cases_b = generate_sealed_span_cases(seed=20261201)
    assert cases_a == cases_b
    assert len(cases_a) == 160

    for m in SPAN_MODES:
        m_cases = [c for c in cases_a if c["mode"] == m]
        assert len(m_cases) == 40
        assert sum(1 for c in m_cases if c["present"]) == 30
        assert sum(1 for c in m_cases if not c["present"]) == 10
        assert sum(1 for c in m_cases if c["has_non_bmp"]) >= 10
        assert sum(1 for c in m_cases if c["has_json_escape_chars"]) >= 15

    # Every gold span must strictly satisfy verbatim slicing & non-BMP UTF-16 offset parity
    non_bmp_checked = 0
    for c in cases_a:
        txt = resolve_target_text(c["state"], c["target"])
        for sp in c["gold_spans"]:
            assert txt[sp["start"] : sp["end"]] == sp["text"]
            u16_s = scalar_to_utf16_offset(txt, sp["start"])
            u16_e = scalar_to_utf16_offset(txt, sp["end"])
            if u16_s != sp["start"] or u16_e != sp["end"]:
                non_bmp_checked += 1
                assert sp["utf16_start"] == u16_s
                assert sp["utf16_end"] == u16_e
    assert non_bmp_checked > 50


def test_verify_span_contract_catches_non_bmp_utf16_and_verbatim_and_bpe_bugs():
    doc = '🚀 Dr. Maya Lin — "INV-418"\nAmount: $4,200'
    case = {
        "case_id": "test_emoji_1",
        "mode": "ner",
        "present": True,
        "state": {"document": doc},
        "target": "document",
        "gold_spans": [{"text": "Dr. Maya Lin", "start": 2, "end": 14, "label": "person"}],
    }
    # Emoji '🚀' is 1 Unicode scalar (len=1) but 2 UTF-16 code units -> utf16_start = 3, utf16_end = 15
    assert scalar_to_utf16_offset(doc, 2) == 3
    assert scalar_to_utf16_offset(doc, 14) == 15

    good_pred = {
        "target_char_len": len(doc),
        "present_prob": 0.95,
        "spans": [
            {
                "text": "Dr. Maya Lin",
                "start": 2,
                "end": 14,
                "utf16_start": 3,
                "utf16_end": 15,
                "label": "person",
                "confidence": 0.94,
            }
        ],
    }
    res_ok = verify_span_contract(case, good_pred)
    assert res_ok["valid"] is True
    assert res_ok["verbatim_ok"] == 1
    assert res_ok["utf16_ok"] == 1

    # Missing utf16_start/utf16_end on non-BMP string -> contract violation
    missing_u16 = {
        "target_char_len": len(doc),
        "present_prob": 0.95,
        "spans": [{"text": "Dr. Maya Lin", "start": 2, "end": 14, "label": "person", "confidence": 0.94}],
    }
    res_u16 = verify_span_contract(case, missing_u16)
    assert res_u16["valid"] is False
    assert any("utf16_mismatch" in v for v in res_u16["violations"])

    # JSON-escaped offset shift / BPE marker leak -> caught!
    bad_bpe = {
        "target_char_len": len(doc),
        "present_prob": 0.95,
        "spans": [{"text": "ĠDr. Maya Lin", "start": 2, "end": 14, "utf16_start": 3, "utf16_end": 15, "label": "person", "confidence": 0.9}],
    }
    res_bpe = verify_span_contract(case, bad_bpe)
    assert res_bpe["valid"] is False
    assert res_bpe["bpe_leaks"] == 1
    assert any("verbatim_mismatch" in v for v in res_bpe["violations"])


def test_score_span_predictions_oracle_and_soft_iou_and_gates():
    cases = generate_sealed_span_cases(seed=20261201, positive_per_mode=6, absent_per_mode=4)
    oracle = _oracle_predictions(cases)
    rep = score_span_predictions(cases, oracle)

    ov = rep["overall"]
    assert ov["n_cases"] == 40
    assert ov["exact_span"]["f1"] == 1.0
    assert ov["soft_span_iou50"]["f1"] == 1.0
    assert ov["char_micro"]["f1"] == 1.0
    assert ov["abstention"]["auroc"] == 1.0
    assert ov["abstention"]["absent_fp_rate"] == 0.0
    assert ov["contract"]["violation_count"] == 0
    assert ov["contract"]["verbatim_slice_ok_rate"] == 1.0
    assert ov["contract"]["utf16_parity_ok_rate"] == 1.0

    gate_go = evaluate_span_gates(rep, base_text_max_abs_logit_diff=0.0)
    assert gate_go["verdict"] == "GO"
    assert all(c["passed"] for c in gate_go["checks"])

    # Verify non-zero text regression diff triggers NO-GO even with oracle span F1
    gate_nogo_diff = evaluate_span_gates(rep, base_text_max_abs_logit_diff=1e-3)
    assert gate_nogo_diff["verdict"] == "NO-GO"

    md = render_span_scorecard_markdown(rep, gate_go)
    assert "`GO`" in md
    assert "`hallucination`" in md
    assert "`OVERALL`" in md


def test_soft_iou_and_abstention_fp_and_auroc_math():
    assert span_char_iou(0, 10, 0, 8) == pytest.approx(0.8)
    assert span_char_iou(0, 5, 5, 10) == 0.0
    assert compute_auroc([1, 1, 0, 0], [0.9, 0.8, 0.2, 0.1]) == pytest.approx(1.0)
    assert compute_auroc([1, 0], [0.5, 0.5]) == pytest.approx(0.5)
    assert compute_auroc([1, 1], [0.8, 0.9]) is None

    doc = "Dr. Maya Lin approved INV-418."
    cases = [
        {
            "case_id": "c_pos",
            "mode": "ner",
            "present": True,
            "state": {"document": doc},
            "target": "document",
            "gold_spans": [{"text": "Dr. Maya Lin", "start": 0, "end": 12, "label": "person"}],
        },
        {
            "case_id": "c_abs",
            "mode": "ner",
            "present": False,
            "state": {"document": "No entities here."},
            "target": "document",
            "gold_spans": [],
        },
    ]
    # Slightly trimmed span "Maya Lin" [4, 12) has char IoU = 8/12 = 0.667 >= 0.5 -> fails exact, passes soft!
    preds = {
        "c_pos": {
            "target_char_len": len(doc),
            "present_prob": 0.85,
            "spans": [{"text": "Maya Lin", "start": 4, "end": 12, "label": "person", "confidence": 0.85}],
        },
        "c_abs": {
            "target_char_len": 17,
            "present_prob": 0.70,  # false positive on absent control!
            "spans": [],
        },
    }
    rep = score_span_predictions(cases, preds)
    ov = rep["overall"]
    assert ov["exact_span"]["f1"] == 0.0
    assert ov["soft_span_iou50"]["f1"] == 1.0
    assert ov["abstention"]["absent_fp_rate"] == 1.0
    assert ov["abstention"]["auroc"] == 1.0
    assert ov["contract"]["violation_count"] == 0
    gate = evaluate_span_gates(rep)
    assert gate["verdict"] == "NO-GO"


def test_materialize_and_cli_roundtrip(tmp_path: Path):
    summary = materialize_sealed_span_bench(tmp_path, seed=20261201, positive_per_mode=5, absent_per_mode=2)
    assert summary["total_cases"] == 28
    manifest_path = Path(summary["manifest_path"])
    sha_line = (tmp_path / "manifest_sealed_v1.sha256").read_text(encoding="utf-8").strip()
    assert sha_line.startswith(hashlib.sha256(manifest_path.read_bytes()).hexdigest())

    cases = [json.loads(l) for l in manifest_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    preds = _oracle_predictions(cases)
    pred_path = tmp_path / "preds.jsonl"
    pred_path.write_text("\n".join(json.dumps(v) for v in preds.values()) + "\n", encoding="utf-8")
    out_json = tmp_path / "score.json"
    out_md = tmp_path / "score.md"

    rc = main(
        [
            "score",
            "--manifest",
            str(manifest_path),
            "--predictions",
            str(pred_path),
            "--out",
            str(out_json),
            "--markdown-out",
            str(out_md),
        ]
    )
    assert rc == 0
    parsed = json.loads(out_json.read_text(encoding="utf-8"))
    assert parsed["gate"]["verdict"] == "GO"
    assert parsed["report"]["overall"]["exact_span"]["f1"] == 1.0
    assert out_md.exists()
