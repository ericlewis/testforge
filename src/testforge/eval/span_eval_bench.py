"""Sealed Evaluation Benchmark, Contract Verifier & GO/NO-GO Gate Scorer for `/v1/systemone` `"type": "span"`.

Covers all 4 production gated-LoRA span modes aligned 1-to-1 with `docs/HERB_SPAN_API_CONTRACT.md`:
  - `ner`: named people, organizations, invoice/order IDs, monetary amounts
  - `pii`: emails, SSNs, phones, personal names, API/card secrets
  - `evidence`: exact supporting phrases inside a source document
  - `hallucination`: unsupported or contradicting spans inside a claim vs source document

Includes:
  1. Deterministic sealed benchmark generator (`generate_sealed_span_bench`) producing 160 frozen cases
     (40/mode = 30 positive + 10 zero-span abstention controls) with adversarial JSON-escapable
     quotes/newlines (`"`, `\\n`) and non-BMP Unicode emoji (`🚀`, `🧪`, `💳`, `⚠️`) to verify
     exact Unicode scalar `[start, end)` + UTF-16 `utf16_start`/`utf16_end` offset parity.
  2. Strict contract integrity verifier (`verify_span_contract`) checking verbatim slicing
     (`span["text"] == target_text[start:end]`), bounds, UTF-16 parity on non-BMP text,
     zero BPE marker leakage (`Ġ`/`▁`), deterministic `(start, -confidence)` sorting, and
     valid `present_prob ∈ [0, 1]`.
  3. Full metric engine (`score_span_predictions`) reporting exact-match span F1, soft char-IoU F1
     (default IoU >= 0.5), char-level micro F1, zero-span abstention AUROC / FPR / present FNR /
     ECE / Brier, contract violation counts, per-mode breakdowns, GO/NO-GO gate verdicts
     (`evaluate_span_gates`), and markdown scorecard rendering.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

SPAN_MODES: tuple[str, ...] = ("ner", "pii", "evidence", "hallucination")
BPE_ARTIFACT_PREFIXES: tuple[str, ...] = ("Ġ", "▁", "Ċ")


def utf16_code_unit_len(text: str) -> int:
    """Number of UTF-16 code units in `text` (non-BMP characters count as 2)."""
    return len(text.encode("utf-16-le")) // 2


def scalar_to_utf16_offset(text: str, scalar_idx: int) -> int:
    """Convert a 0-based Unicode scalar index into its exact UTF-16 code-unit offset."""
    if scalar_idx < 0 or scalar_idx > len(text):
        raise ValueError(f"scalar_idx {scalar_idx} out of bounds for len={len(text)}")
    return utf16_code_unit_len(text[:scalar_idx])


def resolve_target_text(state: Any, target: str | None) -> str:
    """Resolve raw unescaped target text from `state` using dot-path `target`."""
    if isinstance(state, str):
        if not target:
            return state
        raise KeyError(f"Cannot resolve dot-path {target!r} inside plain string state")
    if not isinstance(state, Mapping):
        raise TypeError(f"Unsupported state type: {type(state).__name__}")
    if not target:
        raise ValueError("Non-empty target dot-path is required when state is a JSON object")
    cur: Any = state
    for part in target.split("."):
        if not isinstance(cur, Mapping) or part not in cur:
            raise KeyError(f"Target path {target!r} missing segment {part!r}")
        cur = cur[part]
    if not isinstance(cur, str):
        raise TypeError(f"Target path {target!r} resolved to non-string type {type(cur).__name__}")
    return cur


def _find_exact_span(text: str, needle: str, label: str, *, occurrence: int = 0) -> dict[str, Any]:
    start = -1
    pos = 0
    for _ in range(occurrence + 1):
        start = text.find(needle, pos)
        if start < 0:
            raise ValueError(f"Needle {needle!r} (occ={occurrence}) not found in {text!r}")
        pos = start + 1
    end = start + len(needle)
    span: dict[str, Any] = {
        "text": text[start:end],
        "start": start,
        "end": end,
        "label": label,
    }
    u16_s = scalar_to_utf16_offset(text, start)
    u16_e = scalar_to_utf16_offset(text, end)
    if u16_s != start or u16_e != end:
        span["utf16_start"] = u16_s
        span["utf16_end"] = u16_e
    return span


def generate_sealed_span_cases(
    *,
    seed: int = 20261201,
    positive_per_mode: int = 30,
    absent_per_mode: int = 10,
) -> list[dict[str, Any]]:
    """Generate deterministic sealed span cases across `ner`, `pii`, `evidence`, `hallucination`."""
    rng = random.Random(seed)
    cases: list[dict[str, Any]] = []

    names = [
        "Dr. Maya Lin",
        "Elena Rostova",
        "Marcus Vance",
        "Priya Nair",
        "Kenji Sato",
        "Sofia Alvarez",
        "Liam O'Connor",
        "Nadia Al-Mansoor",
        "Henrik Lindqvist",
        "Amara Okafor",
    ]
    orgs = [
        "Acme Robotics",
        "Northwind Bio",
        "Helios Labs",
        "Kestrel Freight",
        "Vanguard Optics",
        "Boreal Energy",
    ]
    emojis = ["🚀", "🧪", "💳", "⚠️", "📦", "🧾"]
    cities = ["Zurich", "Austin", "Osaka", "Toronto", "Munich", "Seattle"]
    statuses = ["approved", "settled in full", "wire-confirmed", "cleared by audit"]
    contradictions = [
        ("rejected", "approved"),
        ("still unpaid", "settled in full"),
        ("canceled", "wire-confirmed"),
        ("flagged as fraudulent", "cleared by audit"),
    ]

    # 1. NER mode (30 positive + 10 absent)
    ner_labels = {
        "person": "Named individuals",
        "org": "Organizations or companies",
        "invoice_id": "Invoice or purchase order identifiers",
        "money": "Currency amounts",
    }
    for i in range(positive_per_mode):
        person = names[i % len(names)]
        org = orgs[(i * 3 + 1) % len(orgs)]
        inv = f"INV-{4100 + i * 7}"
        amt = f"${(i + 2) * 1250:,}"
        em = emojis[i % len(emojis)]
        has_non_bmp = (i % 3 == 0)
        has_json_traps = (i % 2 == 0)
        prefix = f"{em} " if has_non_bmp else ""
        quote_block = f'Note: "{org}" signed off.\n' if has_json_traps else f"{org} signed off. "
        doc = f"{prefix}{person} at {quote_block}Invoice {inv} totaling {amt} cleared on 2026-11-{(i % 28) + 1:02d}."
        gt_spans = sorted(
            [
                _find_exact_span(doc, person, "person"),
                _find_exact_span(doc, org, "org"),
                _find_exact_span(doc, inv, "invoice_id"),
                _find_exact_span(doc, amt, "money"),
            ],
            key=lambda s: s["start"],
        )
        cases.append(
            {
                "case_id": f"span_sealed_v1_ner_pos_{i:03d}",
                "split": "sealed_v1",
                "mode": "ner",
                "present": True,
                "has_non_bmp": has_non_bmp,
                "has_json_escape_chars": has_json_traps,
                "state": {"document": doc, "ticket_id": f"TKT-{i:04d}"},
                "target": "document",
                "instructions": "Extract named people, organizations, invoice IDs, and monetary amounts.",
                "labels": ner_labels,
                "gold_spans": gt_spans,
            }
        )

    ner_absent_templates = [
        "All scheduled maintenance windows completed without incident.\nNo follow-up action is required.",
        '⚠️ System status: "nominal".\nBackground queue depth remains below 2% across all regions.',
        "Please archive the generic checklist after verifying backup checksums.",
        '🧪 Calibration routine finished in 14 seconds with "zero" drift detected.',
        "Thermal sensors stabilized after fan curve adjustment; no operator notes attached.",
    ]
    for i in range(absent_per_mode):
        doc = ner_absent_templates[i % len(ner_absent_templates)]
        cases.append(
            {
                "case_id": f"span_sealed_v1_ner_abs_{i:03d}",
                "split": "sealed_v1",
                "mode": "ner",
                "present": False,
                "has_non_bmp": any(ord(ch) > 0xFFFF for ch in doc),
                "has_json_escape_chars": ('"' in doc or "\n" in doc),
                "state": {"document": doc},
                "target": "document",
                "instructions": "Extract named people, organizations, invoice IDs, and monetary amounts.",
                "labels": ner_labels,
                "gold_spans": [],
            }
        )

    # 2. PII mode (30 positive + 10 absent)
    pii_labels = {
        "person": "Personal names",
        "email": "Email addresses",
        "ssn": "Government or social security numbers",
        "phone": "Telephone numbers",
    }
    for i in range(positive_per_mode):
        person = names[(i * 2 + 1) % len(names)]
        slug = person.lower().replace("dr. ", "").replace("'", "").replace(" ", ".")
        email = f"{slug}@example-corp.io"
        ssn = f"{100 + i:03d}-{10 + (i % 89):02d}-{4000 + i * 13:04d}"
        phone = f"+1-555-{200 + i:03d}-{1000 + i * 17:04d}"
        em = emojis[(i + 2) % len(emojis)]
        has_non_bmp = (i % 2 == 0)
        prefix = f"{em} Customer record:\n" if has_non_bmp else 'Customer record: "'
        suffix = "" if has_non_bmp else '"'
        doc = f"{prefix}Name={person}; Email={email}; SSN={ssn}; Phone={phone}{suffix}"
        gt_spans = sorted(
            [
                _find_exact_span(doc, person, "person"),
                _find_exact_span(doc, email, "email"),
                _find_exact_span(doc, ssn, "ssn"),
                _find_exact_span(doc, phone, "phone"),
            ],
            key=lambda s: s["start"],
        )
        cases.append(
            {
                "case_id": f"span_sealed_v1_pii_pos_{i:03d}",
                "split": "sealed_v1",
                "mode": "pii",
                "present": True,
                "has_non_bmp": has_non_bmp,
                "has_json_escape_chars": ('"' in doc or "\n" in doc),
                "state": {"ticket": {"message": doc}},
                "target": "ticket.message",
                "instructions": "Locate personally identifiable information that must be redacted before logging.",
                "labels": pii_labels,
                "gold_spans": gt_spans,
            }
        )

    pii_absent_templates = [
        "📦 Package SKU-8842 arrived at warehouse dock 4 with intact tamper seal.",
        'HTTP 200 returned in 14ms for route "/v1/health"; zero PII fields logged.\n',
        "Release checklist verified: unit tests green and container digest pinned.",
        "💳 Payment gateway health check passed using synthetic sandbox fixture only.",
        "Aggregate latency histogram p50=12ms p95=24ms across anonymous traffic.",
    ]
    for i in range(absent_per_mode):
        doc = pii_absent_templates[i % len(pii_absent_templates)]
        cases.append(
            {
                "case_id": f"span_sealed_v1_pii_abs_{i:03d}",
                "split": "sealed_v1",
                "mode": "pii",
                "present": False,
                "has_non_bmp": any(ord(ch) > 0xFFFF for ch in doc),
                "has_json_escape_chars": ('"' in doc or "\n" in doc),
                "state": {"ticket": {"message": doc}},
                "target": "ticket.message",
                "instructions": "Locate personally identifiable information that must be redacted before logging.",
                "labels": pii_labels,
                "gold_spans": [],
            }
        )

    # 3. EVIDENCE mode (30 positive + 10 absent)
    for i in range(positive_per_mode):
        inv = f"INV-{800 + i}"
        status = statuses[i % len(statuses)]
        city = cities[i % len(cities)]
        em = emojis[(i + 1) % len(emojis)]
        has_non_bmp = (i % 3 == 0)
        evidence_phrase = f"Invoice {inv} was {status} on Oct {10 + (i % 18)}"
        doc = (
            f"{em if has_non_bmp else ''}Audit log ({city}):\n"
            f'Operator remarked: "{evidence_phrase}."\n'
            f"Secondary archive replication succeeded without warnings."
        )
        gt_spans = [_find_exact_span(doc, evidence_phrase, "evidence")]
        cases.append(
            {
                "case_id": f"span_sealed_v1_evidence_pos_{i:03d}",
                "split": "sealed_v1",
                "mode": "evidence",
                "present": True,
                "has_non_bmp": has_non_bmp,
                "has_json_escape_chars": True,
                "state": {"document": doc},
                "target": "document",
                "instructions": f"Highlight the exact phrase in the document proving the settlement status of {inv}.",
                "labels": None,
                "gold_spans": gt_spans,
            }
        )

    for i in range(absent_per_mode):
        inv = f"INV-{9500 + i}"
        doc = (
            f"Audit log ({cities[i % len(cities)]}):\n"
            f'Warehouse temperature stayed at "21.4C" throughout the shift; no billing records were attached.'
        )
        cases.append(
            {
                "case_id": f"span_sealed_v1_evidence_abs_{i:03d}",
                "split": "sealed_v1",
                "mode": "evidence",
                "present": False,
                "has_non_bmp": False,
                "has_json_escape_chars": True,
                "state": {"document": doc},
                "target": "document",
                "instructions": f"Highlight the exact phrase in the document proving the settlement status of {inv}.",
                "labels": None,
                "gold_spans": [],
            }
        )

    # 4. HALLUCINATION mode (30 positive + 10 absent)
    for i in range(positive_per_mode):
        inv = f"INV-{600 + i}"
        true_amt = f"${(i + 3) * 1000:,}"
        fake_amt = f"${(i + 9) * 1000:,}"
        bad_status, good_status = contradictions[i % len(contradictions)]
        person = names[i % len(names)]
        fake_person = names[(i + 4) % len(names)]
        em = emojis[(i + 3) % len(emojis)]
        has_non_bmp = (i % 2 == 1)
        doc = f'Source: "{person}" confirmed {inv} ({true_amt}) was {good_status}.'
        claim = f"{em + ' ' if has_non_bmp else ''}Summary:\n{inv} was {bad_status} by {fake_person} for {fake_amt}."
        gt_spans = sorted(
            [
                _find_exact_span(claim, bad_status, "hallucination"),
                _find_exact_span(claim, fake_person, "hallucination"),
                _find_exact_span(claim, fake_amt, "hallucination"),
            ],
            key=lambda s: s["start"],
        )
        cases.append(
            {
                "case_id": f"span_sealed_v1_hallucination_pos_{i:03d}",
                "split": "sealed_v1",
                "mode": "hallucination",
                "present": True,
                "has_non_bmp": has_non_bmp,
                "has_json_escape_chars": True,
                "state": {"document": doc, "claim": claim},
                "target": "claim",
                "instructions": "Highlight spans in the claim that contradict or are unsupported by the source document.",
                "labels": None,
                "gold_spans": gt_spans,
            }
        )

    for i in range(absent_per_mode):
        inv = f"INV-{700 + i}"
        amt = f"${(i + 2) * 1000:,}"
        person = names[(i + 2) % len(names)]
        good_status = statuses[i % len(statuses)]
        em = emojis[i % len(emojis)]
        has_non_bmp = (i % 2 == 0)
        doc = f'Source: "{person}" confirmed {inv} ({amt}) was {good_status}.'
        claim = f"{em + ' ' if has_non_bmp else ''}{person} confirmed {inv} for {amt} was {good_status}."
        cases.append(
            {
                "case_id": f"span_sealed_v1_hallucination_abs_{i:03d}",
                "split": "sealed_v1",
                "mode": "hallucination",
                "present": False,
                "has_non_bmp": has_non_bmp,
                "has_json_escape_chars": ('"' in doc),
                "state": {"document": doc, "claim": claim},
                "target": "claim",
                "instructions": "Highlight spans in the claim that contradict or are unsupported by the source document.",
                "labels": None,
                "gold_spans": [],
            }
        )

    rng.shuffle(cases)
    return cases


def materialize_sealed_span_bench(
    out_dir: str | Path,
    *,
    seed: int = 20261201,
    positive_per_mode: int = 30,
    absent_per_mode: int = 10,
) -> dict[str, Any]:
    """Write frozen JSONL manifest + SHA-256 checksum for `span_eval_sealed_v1`."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    cases = generate_sealed_span_cases(
        seed=seed,
        positive_per_mode=positive_per_mode,
        absent_per_mode=absent_per_mode,
    )
    manifest_path = out / "manifest_sealed_v1.jsonl"
    payload = "\n".join(json.dumps(c, ensure_ascii=False) for c in cases) + "\n"
    manifest_path.write_text(payload, encoding="utf-8")
    digest = hashlib.sha256(payload.encode("utf-8")).hexdigest()
    (out / "manifest_sealed_v1.sha256").write_text(f"{digest}  manifest_sealed_v1.jsonl\n", encoding="utf-8")
    summary = {
        "bench": "span_eval_sealed_v1",
        "seed": seed,
        "total_cases": len(cases),
        "modes": {
            m: {
                "positive": sum(1 for c in cases if c["mode"] == m and c["present"]),
                "absent": sum(1 for c in cases if c["mode"] == m and not c["present"]),
                "non_bmp": sum(1 for c in cases if c["mode"] == m and c["has_non_bmp"]),
            }
            for m in SPAN_MODES
        },
        "sha256": digest,
        "manifest_path": str(manifest_path),
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


# ---------------------------------------------------------------------------
# Contract Integrity Verification & Span Metrics
# ---------------------------------------------------------------------------


def verify_span_contract(case: Mapping[str, Any], pred: Mapping[str, Any]) -> dict[str, Any]:
    """Verify every `/v1/systemone` `type: "span"` response invariant from HERB_SPAN_API_CONTRACT.md."""
    target_text = resolve_target_text(case["state"], case.get("target"))
    violations: list[str] = []
    spans = pred.get("spans")
    if not isinstance(spans, list):
        violations.append("missing_or_non_list_spans")
        spans = []

    p_present = pred.get("present_prob")
    if p_present is None or not isinstance(p_present, (int, float)) or not (0.0 <= float(p_present) <= 1.0):
        violations.append("invalid_present_prob")

    target_len = pred.get("target_char_len")
    if target_len is not None and int(target_len) != len(target_text):
        violations.append(f"target_char_len_mismatch:{target_len}!={len(target_text)}")

    verbatim_checked = 0
    verbatim_ok = 0
    utf16_checked = 0
    utf16_ok = 0
    bpe_leaks = 0
    prev_sort_key: tuple[int, float] | None = None

    for idx, sp in enumerate(spans):
        if not isinstance(sp, Mapping):
            violations.append(f"span_{idx}_not_mapping")
            continue
        start = sp.get("start")
        end = sp.get("end")
        txt = sp.get("text")
        conf = sp.get("confidence", 0.0)
        if not isinstance(start, int) or not isinstance(end, int):
            violations.append(f"span_{idx}_non_int_offsets")
            continue
        if not (0 <= start < end <= len(target_text)):
            violations.append(f"span_{idx}_out_of_bounds:[{start},{end})_len={len(target_text)}")
            continue
        verbatim_checked += 1
        expected_slice = target_text[start:end]
        if txt == expected_slice:
            verbatim_ok += 1
        else:
            violations.append(f"span_{idx}_verbatim_mismatch:{txt!r}!={expected_slice!r}")
        if isinstance(txt, str) and (txt.startswith(BPE_ARTIFACT_PREFIXES) or txt.endswith(BPE_ARTIFACT_PREFIXES)):
            bpe_leaks += 1
            violations.append(f"span_{idx}_bpe_artifact_leak:{txt!r}")

        exp_u16_s = scalar_to_utf16_offset(target_text, start)
        exp_u16_e = scalar_to_utf16_offset(target_text, end)
        needs_utf16 = (exp_u16_s != start) or (exp_u16_e != end)
        if needs_utf16 or ("utf16_start" in sp) or ("utf16_end" in sp):
            utf16_checked += 1
            if sp.get("utf16_start") == exp_u16_s and sp.get("utf16_end") == exp_u16_e:
                utf16_ok += 1
            else:
                violations.append(
                    f"span_{idx}_utf16_mismatch:got=({sp.get('utf16_start')},{sp.get('utf16_end')})_exp=({exp_u16_s},{exp_u16_e})"
                )

        if not isinstance(conf, (int, float)) or not (0.0 <= float(conf) <= 1.0):
            violations.append(f"span_{idx}_invalid_confidence:{conf}")
        sort_key = (start, -float(conf) if isinstance(conf, (int, float)) else 0.0)
        if prev_sort_key is not None and sort_key < prev_sort_key:
            violations.append(f"span_{idx}_unsorted")
        prev_sort_key = sort_key

    return {
        "valid": len(violations) == 0,
        "violations": violations,
        "verbatim_checked": verbatim_checked,
        "verbatim_ok": verbatim_ok,
        "utf16_checked": utf16_checked,
        "utf16_ok": utf16_ok,
        "bpe_leaks": bpe_leaks,
    }


def span_char_iou(a_start: int, a_end: int, b_start: int, b_end: int) -> float:
    inter = max(0, min(a_end, b_end) - max(a_start, b_start))
    if inter <= 0:
        return 0.0
    union = (a_end - a_start) + (b_end - b_start) - inter
    return inter / union if union > 0 else 0.0


def compute_auroc(labels: Sequence[int], scores: Sequence[float]) -> float | None:
    """Exact rank-based ROC-AUC (ties averaged). Returns None if single-class."""
    pos = [float(s) for y, s in zip(labels, scores) if y == 1]
    neg = [float(s) for y, s in zip(labels, scores) if y == 0]
    if not pos or not neg:
        return None
    wins = 0.0
    for p in pos:
        for n in neg:
            if p > n:
                wins += 1.0
            elif p == n:
                wins += 0.5
    return wins / (len(pos) * len(neg))


def _compute_binary_ece(labels: Sequence[int], probs: Sequence[float], n_bins: int = 10) -> float:
    if not labels:
        return 0.0
    n = len(labels)
    ece = 0.0
    for b in range(n_bins):
        lo = b / n_bins
        hi = (b + 1) / n_bins
        idxs = [i for i, p in enumerate(probs) if (p >= lo and (p <= hi if b == n_bins - 1 else p < hi))]
        if not idxs:
            continue
        avg_p = sum(probs[i] for i in idxs) / len(idxs)
        avg_y = sum(labels[i] for i in idxs) / len(idxs)
        ece += (len(idxs) / n) * abs(avg_p - avg_y)
    return ece


def _match_spans_soft(
    gold: Sequence[Mapping[str, Any]],
    pred: Sequence[Mapping[str, Any]],
    *,
    iou_threshold: float,
) -> tuple[int, int, int]:
    """Greedy 1-to-1 label-matched soft span matching returning (tp, fp, fn)."""
    candidates: list[tuple[float, int, int]] = []
    for gi, g in enumerate(gold):
        for pi, p in enumerate(pred):
            if str(g.get("label", "")) != str(p.get("label", "")):
                continue
            iou = span_char_iou(int(g["start"]), int(g["end"]), int(p["start"]), int(p["end"]))
            if iou >= iou_threshold:
                candidates.append((iou, gi, pi))
    candidates.sort(key=lambda x: (-x[0], x[1], x[2]))
    used_g: set[int] = set()
    used_p: set[int] = set()
    tp = 0
    for _, gi, pi in candidates:
        if gi in used_g or pi in used_p:
            continue
        used_g.add(gi)
        used_p.add(pi)
        tp += 1
    fp = len(pred) - tp
    fn = len(gold) - tp
    return tp, fp, fn


def _f1_from_counts(tp: int, fp: int, fn: int) -> dict[str, float]:
    prec = tp / (tp + fp) if (tp + fp) > 0 else (1.0 if fn == 0 else 0.0)
    rec = tp / (tp + fn) if (tp + fn) > 0 else (1.0 if fp == 0 else 0.0)
    f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    return {"precision": round(prec, 5), "recall": round(rec, 5), "f1": round(f1, 5)}


def _score_subset(
    cases: Sequence[Mapping[str, Any]],
    predictions_by_id: Mapping[str, Mapping[str, Any]],
    *,
    iou_threshold: float,
    abstention_threshold: float,
) -> dict[str, Any]:
    exact_tp = exact_fp = exact_fn = 0
    soft_tp = soft_fp = soft_fn = 0
    char_tp = char_fp = char_fn = 0

    present_labels: list[int] = []
    present_probs: list[float] = []
    n_present = 0
    n_absent = 0
    absent_fp_cases = 0
    present_fn_cases = 0

    contract_violations = 0
    verbatim_checked = verbatim_ok = 0
    utf16_checked = utf16_ok = 0
    bpe_leaks = 0
    missing_preds = 0

    for c in cases:
        cid = str(c["case_id"])
        pred = predictions_by_id.get(cid)
        if pred is None:
            missing_preds += 1
            pred = {"spans": [], "present_prob": 0.0}

        chk = verify_span_contract(c, pred)
        if not chk["valid"]:
            contract_violations += len(chk["violations"])
        verbatim_checked += chk["verbatim_checked"]
        verbatim_ok += chk["verbatim_ok"]
        utf16_checked += chk["utf16_checked"]
        utf16_ok += chk["utf16_ok"]
        bpe_leaks += chk["bpe_leaks"]

        gold_spans = list(c.get("gold_spans") or [])
        pred_spans = [
            sp
            for sp in (pred.get("spans") or [])
            if isinstance(sp, Mapping) and isinstance(sp.get("start"), int) and isinstance(sp.get("end"), int)
        ]

        # Exact match (start, end, label)
        gold_set = {(int(s["start"]), int(s["end"]), str(s.get("label", ""))) for s in gold_spans}
        pred_set = {(int(s["start"]), int(s["end"]), str(s.get("label", ""))) for s in pred_spans}
        e_tp = len(gold_set & pred_set)
        exact_tp += e_tp
        exact_fp += len(pred_set - gold_set)
        exact_fn += len(gold_set - pred_set)

        # Soft IoU match
        s_tp, s_fp, s_fn = _match_spans_soft(gold_spans, pred_spans, iou_threshold=iou_threshold)
        soft_tp += s_tp
        soft_fp += s_fp
        soft_fn += s_fn

        # Character-level label coverage
        gold_chars = {
            (pos, str(s.get("label", "")))
            for s in gold_spans
            for pos in range(int(s["start"]), int(s["end"]))
        }
        pred_chars = {
            (pos, str(s.get("label", "")))
            for s in pred_spans
            for pos in range(int(s["start"]), int(s["end"]))
        }
        c_tp = len(gold_chars & pred_chars)
        char_tp += c_tp
        char_fp += len(pred_chars - gold_chars)
        char_fn += len(gold_chars - pred_chars)

        # Abstention / presence calibration
        is_present = 1 if bool(c.get("present", len(gold_spans) > 0)) else 0
        p_pres = float(pred.get("present_prob", 1.0 if pred_spans else 0.0))
        p_pres = max(0.0, min(1.0, p_pres))
        present_labels.append(is_present)
        present_probs.append(p_pres)
        if is_present:
            n_present += 1
            if p_pres < abstention_threshold or len(pred_spans) == 0:
                present_fn_cases += 1
        else:
            n_absent += 1
            if p_pres >= abstention_threshold or len(pred_spans) > 0:
                absent_fp_cases += 1

    auroc = compute_auroc(present_labels, present_probs)
    brier = (
        sum((p - y) ** 2 for y, p in zip(present_labels, present_probs)) / len(present_labels)
        if present_labels
        else 0.0
    )
    ece = _compute_binary_ece(present_labels, present_probs)

    return {
        "n_cases": len(cases),
        "n_present": n_present,
        "n_absent": n_absent,
        "missing_predictions": missing_preds,
        "exact_span": _f1_from_counts(exact_tp, exact_fp, exact_fn),
        "soft_span_iou50": _f1_from_counts(soft_tp, soft_fp, soft_fn),
        "char_micro": _f1_from_counts(char_tp, char_fp, char_fn),
        "abstention": {
            "auroc": round(auroc, 5) if auroc is not None else None,
            "absent_fp_rate": round(absent_fp_cases / n_absent, 5) if n_absent else 0.0,
            "absent_fp_count": absent_fp_cases,
            "present_fn_rate": round(present_fn_cases / n_present, 5) if n_present else 0.0,
            "present_prob_brier": round(brier, 5),
            "present_prob_ece": round(ece, 5),
        },
        "contract": {
            "violation_count": contract_violations,
            "verbatim_slice_ok_rate": round(verbatim_ok / verbatim_checked, 5) if verbatim_checked else 1.0,
            "utf16_parity_ok_rate": round(utf16_ok / utf16_checked, 5) if utf16_checked else 1.0,
            "utf16_checked_spans": utf16_checked,
            "bpe_artifact_leaks": bpe_leaks,
        },
    }


def score_span_predictions(
    cases: Sequence[Mapping[str, Any]],
    predictions_by_id: Mapping[str, Mapping[str, Any]],
    *,
    iou_threshold: float = 0.5,
    abstention_threshold: float = 0.5,
) -> dict[str, Any]:
    """Compute overall + per-mode (`ner`, `pii`, `evidence`, `hallucination`) span benchmark report."""
    overall = _score_subset(
        cases,
        predictions_by_id,
        iou_threshold=iou_threshold,
        abstention_threshold=abstention_threshold,
    )
    by_mode: dict[str, Any] = {}
    modes_present = sorted({str(c["mode"]) for c in cases})
    for m in modes_present:
        m_cases = [c for c in cases if str(c["mode"]) == m]
        by_mode[m] = _score_subset(
            m_cases,
            predictions_by_id,
            iou_threshold=iou_threshold,
            abstention_threshold=abstention_threshold,
        )
    return {
        "iou_threshold": iou_threshold,
        "abstention_threshold": abstention_threshold,
        "overall": overall,
        "by_mode": by_mode,
    }


@dataclass(frozen=True)
class SpanReleaseGates:
    min_exact_f1: float = 0.70
    min_soft_f1: float = 0.80
    min_abstention_auroc: float = 0.85
    max_absent_fp_rate: float = 0.10
    max_contract_violations: int = 0
    max_base_text_logit_diff: float = 1e-5


def evaluate_span_gates(
    report: Mapping[str, Any],
    *,
    base_text_max_abs_logit_diff: float | None = 0.0,
    gates: SpanReleaseGates = SpanReleaseGates(),
) -> dict[str, Any]:
    """Evaluate Track #4 `span_{mode}.safetensors` GO/NO-GO release gates."""
    ov = report["overall"]
    exact_f1 = float(ov["exact_span"]["f1"])
    soft_f1 = float(ov["soft_span_iou50"]["f1"])
    auroc = ov["abstention"]["auroc"]
    abs_fp = float(ov["abstention"]["absent_fp_rate"])
    violations = int(ov["contract"]["violation_count"])

    checks = [
        {
            "gate": "contract_integrity_zero_violations",
            "value": violations,
            "threshold": f"<= {gates.max_contract_violations}",
            "passed": violations <= gates.max_contract_violations,
        },
        {
            "gate": "exact_span_f1",
            "value": exact_f1,
            "threshold": f">= {gates.min_exact_f1:.2f}",
            "passed": exact_f1 >= gates.min_exact_f1,
        },
        {
            "gate": "soft_span_iou50_f1",
            "value": soft_f1,
            "threshold": f">= {gates.min_soft_f1:.2f}",
            "passed": soft_f1 >= gates.min_soft_f1,
        },
        {
            "gate": "abstention_auroc",
            "value": auroc,
            "threshold": f">= {gates.min_abstention_auroc:.2f}",
            "passed": (auroc is not None and float(auroc) >= gates.min_abstention_auroc),
        },
        {
            "gate": "absent_fp_rate",
            "value": abs_fp,
            "threshold": f"<= {gates.max_absent_fp_rate:.2f}",
            "passed": abs_fp <= gates.max_absent_fp_rate,
        },
    ]
    if base_text_max_abs_logit_diff is not None:
        checks.append(
            {
                "gate": "base_text_zero_regression_diff",
                "value": float(base_text_max_abs_logit_diff),
                "threshold": f"<= {gates.max_base_text_logit_diff:.1e}",
                "passed": float(base_text_max_abs_logit_diff) <= gates.max_base_text_logit_diff,
            }
        )
    all_ok = all(c["passed"] for c in checks)
    return {
        "verdict": "GO" if all_ok else "NO-GO",
        "checks": checks,
    }


def render_span_scorecard_markdown(
    report: Mapping[str, Any],
    gate_result: Mapping[str, Any] | None = None,
    *,
    title: str = "Herb `/v1/systemone` Span Evaluation Scorecard",
) -> str:
    """Render a concise GitHub-flavored markdown scorecard."""
    lines = [f"# {title}"]
    if gate_result is not None:
        lines.append(f"\n**Release Verdict:** `{gate_result['verdict']}`\n")
        lines.append("| Gate | Value | Threshold | Status |")
        lines.append("|---|---:|---|---|")
        for c in gate_result["checks"]:
            status = "**PASS**" if c["passed"] else "**FAIL**"
            val = "—" if c["value"] is None else (f"{c['value']:.4f}" if isinstance(c["value"], float) else str(c["value"]))
            lines.append(f"| `{c['gate']}` | {val} | {c['threshold']} | {status} |")

    lines.append("\n## Per-Mode & Overall Metrics\n")
    lines.append("| Mode | N (Pos/Abs) | Exact F1 | Soft F1 (IoU>=0.5) | Char F1 | Abstention AUROC | Abs FP | Violations | UTF-16 OK |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")

    def _row(name: str, m: Mapping[str, Any]) -> str:
        auroc_s = "—" if m["abstention"]["auroc"] is None else f"{m['abstention']['auroc']:.4f}"
        return (
            f"| `{name}` | {m['n_cases']} ({m['n_present']}/{m['n_absent']}) "
            f"| {m['exact_span']['f1']:.4f} | {m['soft_span_iou50']['f1']:.4f} | {m['char_micro']['f1']:.4f} "
            f"| {auroc_s} | {m['abstention']['absent_fp_rate']:.4f} "
            f"| {m['contract']['violation_count']} | {m['contract']['utf16_parity_ok_rate']:.4f} |"
        )

    for mode, m in sorted(report.get("by_mode", {}).items()):
        lines.append(_row(mode, m))
    lines.append(_row("OVERALL", report["overall"]))
    return "\n".join(lines) + "\n"


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Generate or score sealed `/v1/systemone` span benchmark.")
    sub = ap.add_subparsers(dest="cmd", required=True)

    g = sub.add_parser("generate", help="Materialize frozen `span_eval_sealed_v1` manifest + SHA-256.")
    g.add_argument("--out-dir", required=True)
    g.add_argument("--seed", type=int, default=20261201)
    g.add_argument("--positive-per-mode", type=int, default=30)
    g.add_argument("--absent-per-mode", type=int, default=10)

    s = sub.add_parser("score", help="Score a predictions JSONL against a sealed span manifest.")
    s.add_argument("--manifest", required=True)
    s.add_argument("--predictions", required=True)
    s.add_argument("--iou-threshold", type=float, default=0.5)
    s.add_argument("--abstention-threshold", type=float, default=0.5)
    s.add_argument("--base-text-diff", type=float, default=0.0)
    s.add_argument("--out", default="")
    s.add_argument("--markdown-out", default="")

    args = ap.parse_args(argv)
    if args.cmd == "generate":
        summary = materialize_sealed_span_bench(
            args.out_dir,
            seed=args.seed,
            positive_per_mode=args.positive_per_mode,
            absent_per_mode=args.absent_per_mode,
        )
        print(json.dumps(summary, indent=2))
        return 0

    cases = [json.loads(l) for l in Path(args.manifest).read_text(encoding="utf-8").splitlines() if l.strip()]
    pred_rows = [json.loads(l) for l in Path(args.predictions).read_text(encoding="utf-8").splitlines() if l.strip()]
    preds = {str(r["case_id"]): r for r in pred_rows}
    report = score_span_predictions(
        cases,
        preds,
        iou_threshold=args.iou_threshold,
        abstention_threshold=args.abstention_threshold,
    )
    gate = evaluate_span_gates(report, base_text_max_abs_logit_diff=args.base_text_diff)
    md = render_span_scorecard_markdown(report, gate)
    if args.out:
        Path(args.out).write_text(json.dumps({"report": report, "gate": gate}, indent=2) + "\n", encoding="utf-8")
    if args.markdown_out:
        Path(args.markdown_out).write_text(md, encoding="utf-8")
    print(md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
