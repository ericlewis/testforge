"""Unit tests for Apache-2.0 Cloudflare/clairic teacher distillation adapter (`#437`)."""

from __future__ import annotations

from testforge.data.clairic_teacher import (
    CLAIRIC_TEACHER_MODELS,
    convert_clairic_evidence_record,
    convert_clairic_vision_noul_pair,
    locate_verbatim_span,
    parse_clairic_json_output,
)


def test_locate_verbatim_span_unicode_and_emoji_utf16_offsets() -> None:
    text = "👋 Notice: Acme Corp settled invoice INV-902 for $14,200 on May 3."
    m = locate_verbatim_span(text, "INV-902", label="evidence")
    assert m is not None
    assert text[m.start : m.end] == "INV-902"
    # Emoji 👋 is 1 Unicode scalar but 2 UTF-16 code units -> utf16_start == start + 1
    assert m.utf16_start == m.start + 1
    assert m.utf16_end == m.end + 1

    # Non-verbatim paraphrase MUST return None
    assert locate_verbatim_span(text, "settled INV-902 for fourteen thousand", label="evidence") is None

    # Flexible whitespace recovery when enabled
    m_ws = locate_verbatim_span("Line one.\n\n  Exact   phrase here.", "Exact phrase here.", allow_whitespace_norm=True)
    assert m_ws is not None
    assert m_ws.text == "Exact   phrase here."


def test_convert_clairic_evidence_record_enforces_verbatim_gate() -> None:
    ctx = "Policy 4.2 states that refunds are issued within 30 calendar days of purchase."
    # Valid verbatim extraction (with fenced markdown JSON from xgrammar)
    raw = '```json\n{"supported": true, "quotes": [{"label": "evidence", "text": "refunds are issued within 30 calendar days"}]}\n```'
    rec = convert_clairic_evidence_record(
        doc_id="doc-42",
        context=ctx,
        question="What is the refund window?",
        clairic_output=raw,
        teacher_model="Cloudflare/clairic",
    )
    assert rec is not None
    assert rec["present"] is True
    assert rec["license"] == "Apache-2.0"
    assert rec["license_tier"] == "commercial_clean"
    assert len(rec["spans"]) == 1
    sp = rec["spans"][0]
    assert ctx[sp["start"] : sp["end"]] == "refunds are issued within 30 calendar days"

    # Paraphrased quote with supported=True MUST be rejected (anti-paraphrase gate!)
    bad = {"supported": True, "quotes": [{"label": "evidence", "text": "30-day money back guarantee"}]}
    assert convert_clairic_evidence_record(doc_id="doc-42", context=ctx, question="Refund?", clairic_output=bad) is None

    # Clean absent example (supported=False) -> present=False, empty spans
    absent = convert_clairic_evidence_record(
        doc_id="doc-43",
        context=ctx,
        question="What is the warranty period?",
        clairic_output={"supported": False, "quotes": [{"label": "evidence", "text": "ignored"}]},
    )
    assert absent is not None
    assert absent["present"] is False
    assert absent["spans"] == []


def test_convert_clairic_vision_noul_pair_strictly_balanced_and_infonce_safe() -> None:
    out = convert_clairic_vision_noul_pair(
        image_id="img_phone_001",
        clairic_output={
            "positive_claim": "The smartphone screen has spiderweb shatter cracks across the upper glass.",
            "negative_claim": "The smartphone screen is pristine with zero cracks or scratches.",
            "caption": "Close-up photo of a smartphone with a cracked upper glass screen.",
        },
        teacher_model="Cloudflare/clairic",
    )
    assert len(out) == 2
    pos, neg = out
    assert pos["gold_key"] == "true"
    assert neg["gold_key"] == "false"
    assert pos["infonce_caption"] == "Close-up photo of a smartphone with a cracked upper glass screen."
    # Negative noul claim MUST NEVER be used as a positive InfoNCE caption!
    assert neg["infonce_caption"] is None
    assert pos["license"] == "Apache-2.0"
    assert pos["license_tier"] == "commercial_clean"

    # Degenerate identical claims rejected
    assert convert_clairic_vision_noul_pair(
        image_id="img_bad",
        clairic_output={"positive_claim": "Same claim text here", "negative_claim": "Same claim text here"},
    ) == []


def test_parse_clairic_json_output_and_catalog() -> None:
    assert "Cloudflare/clairic" in CLAIRIC_TEACHER_MODELS
    assert CLAIRIC_TEACHER_MODELS["Cloudflare/clairic"]["license"] == "Apache-2.0"
    assert parse_clairic_json_output("not json") is None
    assert parse_clairic_json_output("[1, 2, 3]") is None
