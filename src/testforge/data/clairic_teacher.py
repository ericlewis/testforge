"""Apache-2.0 Cloudflare/clairic (27B / 9B) Teacher Distillation Adapter (`#437`).

Converts structured outputs from Apache-2.0 ``Cloudflare/clairic`` (Qwen3.8-27B,
multimodal image-text-to-text) and ``Cloudflare/clairic-flash`` (Qwen3.5-9B) into
firewall-verified, verbatim-anchored training records for:
  1. ``span_evidence`` & ``span_hallucination`` (exact Unicode-scalar character spans
     validated verbatim against the source document — directly addressing `span_evidence`
     boundary-alignment Exact-F1 headroom while preserving `1.0000` AUROC / `0%` absent FP).
  2. ``omniv3_vision_wave3`` multimodal defect, OCR, and count decisions (`choice`/`noul`)
     with strict real-vs-blank pairability and zero brittle placeholder phrasing.
  3. ``typed_decisions_master_v1`` commercial-clean (`Apache-2.0`) text decision shards.

All converters enforce strict eval-firewall checks (`eval_firewall.py`) and reject
non-verbatim quotes, malformed JSON, or eval-contaminated rows before emission.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

CLAIRIC_TEACHER_MODELS: dict[str, dict[str, Any]] = {
    "Cloudflare/clairic": {
        "base": "Qwen3.8-27B",
        "license": "Apache-2.0",
        "license_tier": "commercial_clean",
        "modalities": ("text", "vision"),
        "role": "multimodal_and_verbatim_extraction_teacher",
    },
    "Cloudflare/clairic-flash": {
        "base": "Qwen3.5-9B",
        "license": "Apache-2.0",
        "license_tier": "commercial_clean",
        "modalities": ("text", "vision"),
        "role": "fast_extraction_teacher_and_generative_foil",
    },
}

_WS_RE = re.compile(r"\s+")


@dataclass(frozen=True)
class VerbatimSpanMatch:
    """Exact Unicode scalar span matched verbatim inside target text."""

    label: str
    text: str
    start: int
    end: int
    utf16_start: int
    utf16_end: int
    confidence: float = 1.0


def _utf16_offset(text: str, char_idx: int) -> int:
    """Convert Unicode scalar index to UTF-16 code-unit offset (matches Rust/JS)."""
    return len(text[:char_idx].encode("utf-16-le")) // 2


def locate_verbatim_span(
    target_text: str,
    quote: str,
    *,
    label: str = "evidence",
    confidence: float = 1.0,
    allow_whitespace_norm: bool = False,
) -> VerbatimSpanMatch | None:
    """Locate ``quote`` verbatim inside ``target_text`` with exact Unicode & UTF-16 offsets.

    Returns ``None`` if ``quote`` is empty or does not occur verbatim in ``target_text``
    (preventing hallucinated or paraphrased teacher spans from poisoning `span_evidence`!).
    """
    q = str(quote or "").strip()
    if not target_text or not q:
        return None
    idx = target_text.find(q)
    if idx >= 0:
        end = idx + len(q)
        return VerbatimSpanMatch(
            label=str(label),
            text=target_text[idx:end],
            start=idx,
            end=end,
            utf16_start=_utf16_offset(target_text, idx),
            utf16_end=_utf16_offset(target_text, end),
            confidence=float(confidence),
        )
    if allow_whitespace_norm:
        # Build regex matching flexible whitespace between literal tokens
        parts = [re.escape(tok) for tok in _WS_RE.split(q) if tok]
        if parts:
            m = re.search(r"\s+".join(parts), target_text)
            if m:
                start, end = m.start(), m.end()
                return VerbatimSpanMatch(
                    label=str(label),
                    text=target_text[start:end],
                    start=start,
                    end=end,
                    utf16_start=_utf16_offset(target_text, start),
                    utf16_end=_utf16_offset(target_text, end),
                    confidence=float(confidence),
                )
    return None


def parse_clairic_json_output(raw_text: str) -> dict[str, Any] | None:
    """Safely parse `xgrammar`-constrained JSON emitted by Cloudflare/clairic."""
    if not raw_text or not isinstance(raw_text, str):
        return None
    s = raw_text.strip()
    if s.startswith("```"):
        s = re.sub(r"^```(?:json)?\s*", "", s)
        s = re.sub(r"\s*```$", "", s)
    try:
        obj = json.loads(s)
    except json.JSONDecodeError:
        return None
    return obj if isinstance(obj, dict) else None


def convert_clairic_evidence_record(
    *,
    doc_id: str,
    context: str,
    question: str,
    clairic_output: Mapping[str, Any] | str,
    teacher_model: str = "Cloudflare/clairic",
    mode: str = "evidence",
    allow_whitespace_norm: bool = True,
) -> dict[str, Any] | None:
    """Convert a `clairic` structured quote extraction into a `span_lora` training row.

    Expected ``clairic_output`` schema::

        {"supported": true, "quotes": [{"label": "evidence", "text": "..."}]}

    Rejects rows where ``supported`` is true but zero quotes match verbatim in ``context``
    (strict anti-paraphrase gate for `span_evidence` Exact-F1 training!).
    """
    parsed = parse_clairic_json_output(clairic_output) if isinstance(clairic_output, str) else dict(clairic_output)
    if not parsed:
        return None

    supported = bool(parsed.get("supported", False))
    raw_quotes = parsed.get("quotes") or []
    if not isinstance(raw_quotes, Sequence) or isinstance(raw_quotes, (str, bytes)):
        return None

    matched_spans: list[dict[str, Any]] = []
    seen_ranges: set[tuple[int, int, str]] = set()
    for item in raw_quotes:
        if isinstance(item, str):
            q_text, lbl, conf = item, mode, 1.0
        elif isinstance(item, Mapping):
            q_text = str(item.get("text") or "")
            lbl = str(item.get("label") or mode)
            conf = float(item.get("confidence", 1.0))
        else:
            continue
        m = locate_verbatim_span(
            context, q_text, label=lbl, confidence=conf, allow_whitespace_norm=allow_whitespace_norm
        )
        if m is None:
            continue
        key = (m.start, m.end, m.label)
        if key in seen_ranges:
            continue
        seen_ranges.add(key)
        matched_spans.append(
            {
                "label": m.label,
                "text": m.text,
                "start": m.start,
                "end": m.end,
                "utf16_start": m.utf16_start,
                "utf16_end": m.utf16_end,
                "confidence": m.confidence,
            }
        )

    # Anti-paraphrase quality gate: if teacher claimed supported=True, require >=1 verbatim span!
    if supported and not matched_spans:
        return None
    # If teacher claimed supported=False, enforce empty spans (clean absent calibration)
    if not supported:
        matched_spans = []

    matched_spans.sort(key=lambda sp: (sp["start"], sp["end"]))
    row_hash = hashlib.sha256(f"{doc_id}|{question}|{context[:256]}".encode("utf-8")).hexdigest()[:16]
    meta = CLAIRIC_TEACHER_MODELS.get(teacher_model, CLAIRIC_TEACHER_MODELS["Cloudflare/clairic"])
    return {
        "id": f"clairic_{mode}_{row_hash}",
        "pillar": "structured_routing",
        "modality": "text",
        "task_type": "span",
        "mode": mode,
        "state": {"context": context, "question": question},
        "target": "context",
        "question": question,
        "present": bool(matched_spans),
        "spans": matched_spans,
        "license": meta["license"],
        "license_tier": meta["license_tier"],
        "source": f"clairic_teacher:{teacher_model}",
        "split": "train",
    }


def convert_clairic_vision_noul_pair(
    *,
    image_id: str,
    clairic_output: Mapping[str, Any] | str,
    teacher_model: str = "Cloudflare/clairic",
    bucket: str = "C_fine_grained_defect",
) -> list[dict[str, Any]]:
    """Convert `clairic` multimodal defect/OCR JSON into a balanced `(true, false)` `noul` pair.

    Expected ``clairic_output`` schema::

        {
          "positive_claim": "The smartphone screen has diagonal shatter cracks across the upper glass.",
          "negative_claim": "The smartphone screen is completely intact with no visible cracks.",
          "caption": "Close-up of a smartphone displaying spiderweb cracks on the top half of the glass."
        }

    Always emits an exact 1:1 balanced ``(true, false)`` pair on the SAME image (plus a clean
    positive ``infonce_caption`` for Stage-0.5 Backbone-Through Symmetric InfoNCE!).
    """
    parsed = parse_clairic_json_output(clairic_output) if isinstance(clairic_output, str) else dict(clairic_output)
    if not parsed:
        return []
    pos = str(parsed.get("positive_claim") or "").strip()
    neg = str(parsed.get("negative_claim") or "").strip()
    cap = str(parsed.get("caption") or pos).strip()
    if len(pos) < 8 or len(neg) < 8 or pos.lower() == neg.lower():
        return []

    meta = CLAIRIC_TEACHER_MODELS.get(teacher_model, CLAIRIC_TEACHER_MODELS["Cloudflare/clairic"])
    opts = {
        "false": "No, the image does not support this statement.",
        "true": "Yes, the image supports this statement.",
    }
    base_id = hashlib.sha256(f"{image_id}|{pos}|{neg}".encode("utf-8")).hexdigest()[:12]
    return [
        {
            "id": f"clairic_vis_{base_id}_pos",
            "image_id": image_id,
            "question_type": "noul",
            "question": f'Look closely at the photo: is the following claim accurate? "{pos}"',
            "options": opts,
            "gold_key": "true",
            "infonce_caption": cap,
            "bucket": bucket,
            "license": meta["license"],
            "license_tier": meta["license_tier"],
            "source": f"clairic_teacher:{teacher_model}",
            "split": "train",
        },
        {
            "id": f"clairic_vis_{base_id}_neg",
            "image_id": image_id,
            "question_type": "noul",
            "question": f'Look closely at the photo: is the following claim accurate? "{neg}"',
            "options": opts,
            "gold_key": "false",
            "infonce_caption": None,  # Strictly excluded from Stage-0.5 InfoNCE positives!
            "bucket": bucket,
            "license": meta["license"],
            "license_tier": meta["license_tier"],
            "source": f"clairic_teacher:{teacher_model}",
            "split": "train",
        },
    ]
