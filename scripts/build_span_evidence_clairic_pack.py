#!/usr/bin/env python3
"""Build the commercial-clean Clairic-distilled `span_evidence` data pack.

Produces `train.parquet`, `cal.parquet`, `manifest.json`, and a fail-closed
`eval_firewall_receipt.json` under `--out-dir` (default:
`~/bucket/data_packs/span_evidence_clairic_v1`) compatible with
`scripts/train_span_evidence_spark.py` and `testforge.data.clairic_teacher`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import pyarrow as pa
import pyarrow.parquet as pq

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from testforge.data.clairic_teacher import (  # noqa: E402
    CLAIRIC_TEACHER_MODELS,
    convert_clairic_evidence_record,
    locate_verbatim_span,
)
from testforge.data.firewall import SixGramFirewall  # noqa: E402
from testforge.eval.eval_firewall import (  # noqa: E402
    EvalFirewallIndex,
    audit_training_rows,
    check_source_path_and_split,
    classify_license_tier,
    file_sha256,
    normalize_text_for_hash,
    text_fingerprint,
)

DEFAULT_OUT_DIR = Path.home() / "bucket" / "data_packs" / "span_evidence_clairic_v1"
DEFAULT_FIREWALL_PATH = Path.home() / "bucket" / "eval_harness" / "eval_firewall_v1.json"
DEFAULT_SEALED_MANIFEST_PATH = (
    Path.home() / "bucket" / "eval_harness" / "span_eval_sealed_v1" / "manifest_sealed_v1.jsonl"
)
DEFAULT_CLAIRIC_MODEL = "Cloudflare/clairic-flash"
if DEFAULT_CLAIRIC_MODEL not in CLAIRIC_TEACHER_MODELS:
    DEFAULT_CLAIRIC_MODEL = next(iter(CLAIRIC_TEACHER_MODELS))

SCHEMA_VERSION = "span_evidence_clairic_v1"
MIN_NEG_FRAC = 0.30
MAX_NEG_FRAC = 0.40
DEFAULT_NEG_FRAC = 0.35
DEFAULT_CAL_FRAC = 0.08
DEFAULT_MAX_SPAN_TOKENS = 48
DEFAULT_MAX_SPAN_CHARS = 360
DEFAULT_MAX_CONTEXT_CHARS = 1800
DEFAULT_TARGET_ROWS = 24000

SUPPORTED_SOURCES: tuple[dict[str, str], ...] = (
    {
        "name": "qasper",
        "repo": "allenai/qasper",
        "revision": "refs/convert/parquet",
        "license": "CC-BY-4.0",
        "split": "train",
    },
    {
        "name": "quac",
        "repo": "allenai/quac",
        "revision": "refs/convert/parquet",
        "license": "MIT",
        "split": "train",
    },
    {
        "name": "duorc",
        "repo": "ibm-research/duorc",
        "revision": "refs/convert/parquet",
        "license": "MIT",
        "split": "train",
    },
    {
        "name": "cuad_qa",
        "repo": "theatticusproject/cuad-qa",
        "revision": "refs/convert/parquet",
        "license": "CC-BY-4.0",
        "split": "train",
    },
    {
        "name": "ragtruth",
        "repo": "jakobsnel/RAGTruth_Xtended",
        "revision": "main",
        "license": "MIT",
        "split": "train",
    },
)

SPAN_STRUCT_TYPE = pa.struct(
    [
        ("label", pa.string()),
        ("text", pa.string()),
        ("start", pa.int64()),
        ("end", pa.int64()),
        ("utf16_start", pa.int64()),
        ("utf16_end", pa.int64()),
        ("confidence", pa.float64()),
    ]
)

STATE_STRUCT_TYPE = pa.struct(
    [
        ("context", pa.string()),
        ("question", pa.string()),
    ]
)

EVIDENCE_PACK_SCHEMA = pa.schema(
    [
        ("id", pa.string()),
        ("case_id", pa.string()),
        ("doc_id", pa.string()),
        ("mode", pa.string()),
        ("target", pa.string()),
        ("context", pa.string()),
        ("question", pa.string()),
        ("target_text", pa.string()),
        ("state", STATE_STRUCT_TYPE),
        ("spans", pa.list_(SPAN_STRUCT_TYPE)),
        ("present", pa.bool_()),
        ("source", pa.string()),
        ("source_repo", pa.string()),
        ("split", pa.string()),
        ("license", pa.string()),
        ("license_tier", pa.string()),
        ("teacher_model", pa.string()),
        ("text", pa.string()),
    ]
)


@dataclass(frozen=True)
class RawEvidenceCandidate:
    """Normalized pre-firewall candidate record for Clairic grounding."""

    doc_id: str
    context: str
    question: str
    candidate_quotes: tuple[str, ...]
    expected_present: bool
    source: str
    source_repo: str
    license_name: str
    split: str = "train"
    teacher_model: str = DEFAULT_CLAIRIC_MODEL


def _stable_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def _token_count(text: str) -> int:
    return len(re.findall(r"\S+", text))


def _window_around_quote(
    full_text: str,
    quote: str | None,
    *,
    max_chars: int = DEFAULT_MAX_CONTEXT_CHARS,
    seed_key: str = "",
) -> str:
    """Slice a verbatim contiguous window `<= max_chars` containing `quote` when given."""
    cleaned = full_text.strip()
    if len(cleaned) <= max_chars:
        return cleaned

    if quote:
        idx = cleaned.find(quote)
        if idx < 0:
            norm_q = " ".join(quote.split())
            if norm_q:
                idx = cleaned.find(norm_q)
                if idx >= 0:
                    quote = norm_q
        if idx >= 0:
            q_end = idx + len(quote)
            margin = max(128, (max_chars - len(quote)) // 2)
            start = max(0, idx - margin)
            end = min(len(cleaned), q_end + margin)
            if end - start > max_chars:
                end = start + max_chars
            if start > 0:
                ws = cleaned.find(" ", start, min(idx, start + 120))
                if ws != -1:
                    start = ws + 1
            if end < len(cleaned):
                ws = cleaned.rfind(" ", max(q_end, end - 120), end)
                if ws != -1:
                    end = ws
            sliced = cleaned[start:end].strip()
            if quote in sliced:
                return sliced
            return cleaned[idx : min(len(cleaned), idx + max_chars)].strip()

    # Deterministic slice for negative/unanswerable long documents.
    digest = int(hashlib.sha256(seed_key.encode("utf-8")).hexdigest()[:8], 16)
    max_start = max(1, len(cleaned) - max_chars)
    start = digest % max_start if len(cleaned) > max_chars else 0
    if start > 0:
        ws = cleaned.find(" ", start, min(len(cleaned), start + 120))
        if ws != -1:
            start = ws + 1
    end = min(len(cleaned), start + max_chars)
    ws_end = cleaned.rfind(" ", max(start + 200, end - 120), end)
    if ws_end != -1:
        end = ws_end
    return cleaned[start:end].strip()


def _build_synthetic_candidates(
    *,
    target_count: int = 360,
    seed: int = 42,
    teacher_model: str = DEFAULT_CLAIRIC_MODEL,
) -> list[RawEvidenceCandidate]:
    """Generate deterministic synthetic multi-clause, non-BMP, and JSON-escape evidence pairs."""
    rng = random.Random(seed)
    templates: list[tuple[str, str, str, tuple[str, ...], bool]] = [
        (
            "release_gate",
            (
                "⚠️ Release Checklist 🚀: Model artifact `herb-v4` passed quantization with "
                "max latency 14.2 ms on GB10; rollout proceeds ONLY after signed receipt "
                "verification at 09:30 UTC under cluster policy §4.2."
            ),
            "When may the herb-v4 rollout proceed?",
            ("ONLY after signed receipt verification at 09:30 UTC",),
            True,
        ),
        (
            "json_escape_log",
            (
                'AuditLog {"service": "auth-edge", "msg": "token \\"refresh\\" rotated every 900s", '
                '"path": "C:\\\\keys\\\\prod", "alert": "🧬 zero drift observed"}. '
                "Failover threshold remains 3 consecutive timeouts."
            ),
            "How often is the auth-edge refresh token rotated?",
            ('token \\"refresh\\" rotated every 900s',),
            True,
        ),
        (
            "clinical_trial",
            (
                "🧬 Cohort B received 45 mg oral compound twice daily for 12 weeks. "
                "Primary endpoint remission reached 68.4% (p < 0.001) compared to 24.1% placebo; "
                "no grade-4 hepatic adverse events occurred across 218 participants."
            ),
            "What remission rate did Cohort B achieve on the primary endpoint?",
            ("Primary endpoint remission reached 68.4% (p < 0.001)",),
            True,
        ),
        (
            "contract_termination",
            (
                "Section 11.4 (Termination for Convenience). Either Party may terminate this "
                "Master Services Agreement without cause upon sixty (60) days prior written "
                "notice delivered to the other Party's legal department."
            ),
            "How many days prior written notice is required to terminate without cause?",
            ("upon sixty (60) days prior written notice",),
            True,
        ),
        (
            "physics_telemetry",
            (
                "🔥 Beamline Cryo-7 stabilized at 4.18 K after helium valve recalibration. "
                "Superconducting quench detectors remained silent throughout the 18-hour ramp "
                "to 11.5 Tesla."
            ),
            "At what temperature did Beamline Cryo-7 stabilize?",
            ("stabilized at 4.18 K after helium valve recalibration",),
            True,
        ),
        (
            "multi_clause_sla",
            (
                "Enterprise SLA Addendum: Scheduled maintenance windows occur Sundays between "
                "02:00 and 04:00 EST, while critical P1 security patches deploy within 4 hours "
                "of CVE disclosure regardless of freeze calendars."
            ),
            "What are the scheduled maintenance hours and P1 patch deployment window?",
            ("Sundays between 02:00 and 04:00 EST", "within 4 hours of CVE disclosure"),
            True,
        ),
        (
            "unanswerable_refund",
            (
                "Hardware Warranty Card: Coverage applies to manufacturing defects in chassis "
                "or power supply units for 24 months from original delivery date. Battery cells "
                "carry a separate 12-month limited replacement guarantee."
            ),
            "What restocking fee percentage applies to opened retail returns?",
            (),
            False,
        ),
        (
            "unanswerable_escrow",
            (
                "⚠️ Vendor Escrow Notice 🚀: Source repository snapshots are deposited quarterly "
                "with IronVault Depository under Account #EV-8841; release triggers require "
                "written certification of insolvency."
            ),
            "Which commercial bank holds the vendor's interest-bearing cash reserve?",
            (),
            False,
        ),
        (
            "unanswerable_genome",
            (
                "🧬 Sequencing Pipeline v3: Libraries were prepared with 350 bp insert sizes "
                "and sequenced at 30x mean depth on paired-end 150 bp lanes with Q30 > 91%."
            ),
            "What CRISPR guide RNA sequence was used to knock out TP53?",
            (),
            False,
        ),
        (
            "quoted_treasury_wire",
            (
                'Treasury controller wrote: "Purchase Order PO-742 passed dual sign-off on Nov 04." '
                "Regional ledger sync completed on schedule."
            ),
            "What status was reported for Purchase Order PO-742?",
            ("Purchase Order PO-742 passed dual sign-off on Nov 04",),
            True,
        ),
        (
            "quoted_customs_hold",
            (
                'Port inspector remarked: "Container MSCU-4910 cleared customs inspection on Jun 12." '
                "Cold-chain telemetry stayed within 2–4 °C."
            ),
            "What happened to Container MSCU-4910 at customs?",
            ("Container MSCU-4910 cleared customs inspection on Jun 12",),
            True,
        ),
        (
            "quoted_sre_failover",
            (
                "Incident lead logged: 'Primary database shard db-west-2 promoted cleanly in 18 seconds.' "
                "Read replicas caught up within two minutes."
            ),
            "How did primary shard db-west-2 recover during failover?",
            ("Primary database shard db-west-2 promoted cleanly in 18 seconds",),
            True,
        ),
        (
            "quoted_lab_calibration",
            (
                'Quality chemist noted: "Spectrometer Unit-19 passed blank drift validation at 08:15 UTC." '
                "Solvent bottles were restocked afterward."
            ),
            "What validation result did Spectrometer Unit-19 achieve?",
            ("Spectrometer Unit-19 passed blank drift validation at 08:15 UTC",),
            True,
        ),
        (
            "quoted_multi_clause_freight",
            (
                'Dispatch coordinator confirmed: "Shipment SHP-908 departed Memphis hub via air cargo." '
                "Automated tracking updates remain enabled; "
                'Receiving clerk replied: "Dock 4 staging bay is reserved for early unloading."'
            ),
            "Which shipment departed Memphis and where is unloading staged?",
            ("Shipment SHP-908 departed Memphis hub via air cargo", "Dock 4 staging bay is reserved for early unloading"),
            True,
        ),
        (
            "unquoted_clause_no_period",
            (
                "Quarterly Compliance Digest: Payroll batch PR-308 settled prior to the 16:00 EST cutoff. "
                "Tax withholding schedules require no manual amendment."
            ),
            "When did payroll batch PR-308 settle?",
            ("Payroll batch PR-308 settled prior to the 16:00 EST cutoff",),
            True,
        ),
        (
            "quoted_unanswerable_wire",
            (
                'Treasury controller wrote: "Purchase Order PO-742 passed dual sign-off on Nov 04." '
                "Regional ledger sync completed on schedule."
            ),
            "Which bank branch issued a wire reversal chargeback for PO-742?",
            (),
            False,
        ),
        (
            "quoted_unanswerable_customs",
            (
                'Port inspector remarked: "Container MSCU-4910 cleared customs inspection on Jun 12." '
                "Cold-chain telemetry stayed within 2–4 °C."
            ),
            "What hazardous tariff penalty fine was assessed against Container MSCU-4910?",
            (),
            False,
        ),
    ]

    prefixes = [
        "",
        "🚀 Preflight Summary — ",
        'Note: "verbatim mode" active\\n',
        "🧬 Archive Record §7: ",
        "Operational Digest: ",
    ]
    suffixes = [
        "",
        " Secondary backups mirrored across two availability zones.",
        " Compliance metadata archived for 7 years.",
        " 🔥 All telemetry timestamps are recorded in UTC.",
    ]

    out: list[RawEvidenceCandidate] = []
    idx = 0
    while len(out) < target_count:
        base_id, base_ctx, base_q, base_quotes, is_pos = templates[idx % len(templates)]
        pre = prefixes[rng.randrange(len(prefixes))]
        suf = suffixes[rng.randrange(len(suffixes))]
        tag = f" [Ref-{idx:04d}]"
        ctx = f"{pre}{base_ctx}{tag}{suf}"
        doc_id = f"synth_{base_id}_{idx:05d}"
        out.append(
            RawEvidenceCandidate(
                doc_id=doc_id,
                context=ctx,
                question=base_q,
                candidate_quotes=base_quotes if is_pos else (),
                expected_present=is_pos,
                source="synthetic_clairic",
                source_repo="testforge/synthetic_clairic",
                license_name="Apache-2.0",
                split="train",
                teacher_model=teacher_model,
            )
        )
        idx += 1
    return out


def _load_local_clairic_jsonl(
    jsonl_path: Path,
    *,
    teacher_model: str,
) -> list[RawEvidenceCandidate]:
    """Load pre-generated Clairic teacher outputs from a JSONL file."""
    if not jsonl_path.exists():
        raise FileNotFoundError(f"local clairic jsonl not found: {jsonl_path}")

    candidates: list[RawEvidenceCandidate] = []
    with jsonl_path.open("r", encoding="utf-8") as fh:
        for line_no, raw_line in enumerate(fh, start=1):
            stripped = raw_line.strip()
            if not stripped:
                continue
            row = json.loads(stripped)
            context = str(row.get("context") or row.get("target_text") or "").strip()
            if not context and isinstance(row.get("state"), Mapping):
                context = str(row["state"].get("context") or "").strip()
            question = str(row.get("question") or "").strip()
            if not question and isinstance(row.get("state"), Mapping):
                question = str(row["state"].get("question") or "").strip()
            if not context or not question:
                continue

            doc_id = str(row.get("doc_id") or row.get("id") or f"local_clairic_{line_no:06d}")
            split = str(row.get("split") or "train")
            source = str(row.get("source") or "local_clairic_jsonl")
            source_repo = str(row.get("source_repo") or source)
            license_name = str(row.get("license") or "Apache-2.0")

            clairic_output = row.get("clairic_output")
            if clairic_output is None:
                quotes = row.get("quotes") or row.get("evidence_quotes") or []
                supported = row.get("supported")
                if supported is None:
                    supported = row.get("present")
                if supported is None:
                    supported = bool(quotes)
                clairic_output = {"supported": bool(supported), "quotes": list(quotes)}
            elif isinstance(clairic_output, Mapping) and "quotes" not in clairic_output and "evidence_quotes" in clairic_output:
                clairic_output = {
                    **dict(clairic_output),
                    "quotes": list(clairic_output.get("evidence_quotes") or []),
                }

            converted = convert_clairic_evidence_record(
                doc_id=doc_id,
                context=context,
                question=question,
                clairic_output=clairic_output,
                teacher_model=str(row.get("teacher_model") or teacher_model),
                mode="evidence",
                allow_whitespace_norm=True,
            )
            if converted is None:
                # Teacher quotes were paraphrased / not verbatim -> drop immediately.
                continue

            spans = converted.get("spans") or []
            is_present = bool(converted.get("present")) and len(spans) > 0
            quotes = tuple(str(sp["text"]) for sp in spans) if is_present else ()
            candidates.append(
                RawEvidenceCandidate(
                    doc_id=doc_id,
                    context=context,
                    question=question,
                    candidate_quotes=quotes,
                    expected_present=is_present,
                    source=source,
                    source_repo=source_repo,
                    license_name=license_name,
                    split=split,
                    teacher_model=str(row.get("teacher_model") or teacher_model),
                )
            )
    return candidates


def _fetch_hf_parquet_rows(
    repo_id: str,
    filenames: Sequence[str],
    *,
    revision: str = "refs/convert/parquet",
    max_rows: int | None = None,
) -> list[dict[str, Any]]:
    from huggingface_hub import hf_hub_download

    rows: list[dict[str, Any]] = []
    for fname in filenames:
        local_path = hf_hub_download(
            repo_id=repo_id,
            filename=fname,
            repo_type="dataset",
            revision=revision,
        )
        table = pq.read_table(local_path)
        if max_rows is not None and len(rows) + table.num_rows > max_rows:
            need = max(0, max_rows - len(rows))
            rows.extend(table.slice(0, need).to_pylist())
            break
        rows.extend(table.to_pylist())
    return rows


def _extract_qasper_candidates(
    *,
    max_candidates: int,
    teacher_model: str,
) -> list[RawEvidenceCandidate]:
    raw_rows = _fetch_hf_parquet_rows(
        "allenai/qasper",
        ["qasper/train/0000.parquet"],
        revision="refs/convert/parquet",
    )
    out: list[RawEvidenceCandidate] = []
    for row in raw_rows:
        paper_id = str(row.get("id") or "")
        title = str(row.get("title") or "").strip()
        abstract = str(row.get("abstract") or "").strip()
        full_text = row.get("full_text") or {}
        sec_names = full_text.get("section_name") or []
        sec_paras = full_text.get("paragraphs") or []

        sections: list[str] = []
        if title or abstract:
            sections.append(f"{title}\n\nAbstract: {abstract}".strip())
        for s_name, paras in zip(sec_names, sec_paras):
            joined = "\n".join(str(p).strip() for p in (paras or []) if str(p).strip())
            if joined:
                header = f"Section: {s_name}\n" if s_name else ""
                sections.append(f"{header}{joined}")
        full_doc = "\n\n".join(sections).strip()
        if len(full_doc) < 80:
            continue

        qas = row.get("qas") or {}
        questions = qas.get("question") or []
        answers_col = qas.get("answers") or []
        for q_idx, (question, ans_bundle) in enumerate(zip(questions, answers_col)):
            q_str = str(question or "").strip()
            if not q_str:
                continue
            ans_list = (ans_bundle or {}).get("answer") or []
            quotes: list[str] = []
            unanswerable = False
            for ans in ans_list:
                if ans.get("unanswerable"):
                    unanswerable = True
                for q_field in ("extractive_spans", "evidence"):
                    for candidate in ans.get(q_field) or []:
                        c_str = str(candidate or "").strip()
                        if 8 <= len(c_str) <= DEFAULT_MAX_SPAN_CHARS:
                            quotes.append(c_str)
            doc_id = f"qasper_{paper_id}"
            if quotes:
                best_q = quotes[0]
                ctx = _window_around_quote(full_doc, best_q, seed_key=f"{doc_id}_{q_idx}")
                if locate_verbatim_span(ctx, best_q, allow_whitespace_norm=True) is not None:
                    out.append(
                        RawEvidenceCandidate(
                            doc_id=doc_id,
                            context=ctx,
                            question=q_str,
                            candidate_quotes=tuple(quotes[:2]),
                            expected_present=True,
                            source="qasper",
                            source_repo="allenai/qasper",
                            license_name="CC-BY-4.0",
                            split="train",
                            teacher_model=teacher_model,
                        )
                    )
            elif unanswerable:
                ctx = _window_around_quote(full_doc, None, seed_key=f"{doc_id}_{q_idx}")
                out.append(
                    RawEvidenceCandidate(
                        doc_id=doc_id,
                        context=ctx,
                        question=q_str,
                        candidate_quotes=(),
                        expected_present=False,
                        source="qasper",
                        source_repo="allenai/qasper",
                        license_name="CC-BY-4.0",
                        split="train",
                        teacher_model=teacher_model,
                    )
                )
            if len(out) >= max_candidates:
                return out
    return out


def _clean_quac_context(raw_context: str) -> str:
    # QuAC appends " CANNOTANSWER" sentinel tokens; strip so negatives remain realistic.
    return re.sub(r"\s*CANNOTANSWER\s*$", "", raw_context.strip()).strip()


def _extract_quac_candidates(
    *,
    max_candidates: int,
    teacher_model: str,
) -> list[RawEvidenceCandidate]:
    raw_rows = _fetch_hf_parquet_rows(
        "allenai/quac",
        ["plain_text/train/0000.parquet"],
        revision="refs/convert/parquet",
    )
    out: list[RawEvidenceCandidate] = []
    for row in raw_rows:
        dlg_id = str(row.get("dialogue_id") or "")
        title = str(row.get("wikipedia_page_title") or "").strip()
        sec_title = str(row.get("section_title") or "").strip()
        raw_ctx = _clean_quac_context(str(row.get("context") or ""))
        if len(raw_ctx) < 80:
            continue
        header = f"{title} — {sec_title}\n" if title and sec_title else ""
        full_doc = f"{header}{raw_ctx}".strip()
        questions = row.get("questions") or []
        ans_texts_list = (row.get("answers") or {}).get("texts") or []
        for t_idx, (question, ans_texts) in enumerate(zip(questions, ans_texts_list)):
            q_str = str(question or "").strip()
            if not q_str or not ans_texts:
                continue
            cleaned_ans = [str(a).strip() for a in ans_texts if str(a).strip()]
            if not cleaned_ans:
                continue
            doc_id = f"quac_{dlg_id}"
            if all(a.upper() == "CANNOTANSWER" for a in cleaned_ans):
                ctx = _window_around_quote(full_doc, None, seed_key=f"{doc_id}_{t_idx}")
                out.append(
                    RawEvidenceCandidate(
                        doc_id=doc_id,
                        context=ctx,
                        question=q_str,
                        candidate_quotes=(),
                        expected_present=False,
                        source="quac",
                        source_repo="allenai/quac",
                        license_name="MIT",
                        split="train",
                        teacher_model=teacher_model,
                    )
                )
            else:
                quotes = [
                    a
                    for a in cleaned_ans
                    if a.upper() != "CANNOTANSWER" and 6 <= len(a) <= DEFAULT_MAX_SPAN_CHARS
                ]
                if not quotes:
                    continue
                ctx = _window_around_quote(full_doc, quotes[0], seed_key=f"{doc_id}_{t_idx}")
                if locate_verbatim_span(ctx, quotes[0], allow_whitespace_norm=True) is not None:
                    out.append(
                        RawEvidenceCandidate(
                            doc_id=doc_id,
                            context=ctx,
                            question=q_str,
                            candidate_quotes=(quotes[0],),
                            expected_present=True,
                            source="quac",
                            source_repo="allenai/quac",
                            license_name="MIT",
                            split="train",
                            teacher_model=teacher_model,
                        )
                    )
            if len(out) >= max_candidates:
                return out
    return out


def _extract_duorc_candidates(
    *,
    max_candidates: int,
    teacher_model: str,
) -> list[RawEvidenceCandidate]:
    raw_rows = _fetch_hf_parquet_rows(
        "ibm-research/duorc",
        ["SelfRC/train/0000.parquet"],
        revision="refs/convert/parquet",
    )
    out: list[RawEvidenceCandidate] = []
    for idx, row in enumerate(raw_rows):
        plot_id = str(row.get("plot_id") or idx)
        title = str(row.get("title") or "").strip()
        plot = str(row.get("plot") or "").strip()
        q_str = str(row.get("question") or "").strip()
        if len(plot) < 80 or not q_str:
            continue
        full_doc = f"{title}\n{plot}".strip() if title else plot
        doc_id = f"duorc_{_stable_hash(plot_id)}"
        no_answer = bool(row.get("no_answer"))
        answers = [str(a).strip() for a in (row.get("answers") or []) if str(a).strip()]
        if no_answer or not answers:
            ctx = _window_around_quote(full_doc, None, seed_key=f"{doc_id}_{idx}")
            out.append(
                RawEvidenceCandidate(
                    doc_id=doc_id,
                    context=ctx,
                    question=q_str,
                    candidate_quotes=(),
                    expected_present=False,
                    source="duorc",
                    source_repo="ibm-research/duorc",
                    license_name="MIT",
                    split="train",
                    teacher_model=teacher_model,
                )
            )
        else:
            valid = [a for a in answers if 4 <= len(a) <= DEFAULT_MAX_SPAN_CHARS]
            if not valid:
                continue
            best = valid[0]
            ctx = _window_around_quote(full_doc, best, seed_key=f"{doc_id}_{idx}")
            if locate_verbatim_span(ctx, best, allow_whitespace_norm=True) is not None:
                out.append(
                    RawEvidenceCandidate(
                        doc_id=doc_id,
                        context=ctx,
                        question=q_str,
                        candidate_quotes=(best,),
                        expected_present=True,
                        source="duorc",
                        source_repo="ibm-research/duorc",
                        license_name="MIT",
                        split="train",
                        teacher_model=teacher_model,
                    )
                )
        if len(out) >= max_candidates:
            break
    return out


def _extract_cuad_candidates(
    *,
    max_candidates: int,
    teacher_model: str,
) -> list[RawEvidenceCandidate]:
    raw_rows = _fetch_hf_parquet_rows(
        "theatticusproject/cuad-qa",
        [
            "default/train/0000.parquet",
            "default/train/0001.parquet",
            "default/train/0002.parquet",
        ],
        revision="refs/convert/parquet",
    )
    out: list[RawEvidenceCandidate] = []
    for idx, row in enumerate(raw_rows):
        title = str(row.get("title") or "").strip()
        raw_ctx = str(row.get("context") or "").strip()
        q_str = str(row.get("question") or "").strip()
        if len(raw_ctx) < 80 or not q_str:
            continue
        # Group by contract document title so train/cal splits stay doc-disjoint.
        doc_key = title or str(row.get("id") or idx)
        doc_id = f"cuad_{_stable_hash(doc_key)}"
        ans_texts = [
            str(a).strip()
            for a in ((row.get("answers") or {}).get("text") or [])
            if str(a).strip()
        ]
        if not ans_texts:
            ctx = _window_around_quote(raw_ctx, None, seed_key=f"{doc_id}_{idx}")
            out.append(
                RawEvidenceCandidate(
                    doc_id=doc_id,
                    context=ctx,
                    question=q_str,
                    candidate_quotes=(),
                    expected_present=False,
                    source="cuad_qa",
                    source_repo="theatticusproject/cuad-qa",
                    license_name="CC-BY-4.0",
                    split="train",
                    teacher_model=teacher_model,
                )
            )
        else:
            valid = [a for a in ans_texts if 4 <= len(a) <= DEFAULT_MAX_SPAN_CHARS]
            if not valid:
                continue
            best = valid[0]
            ctx = _window_around_quote(raw_ctx, best, seed_key=f"{doc_id}_{idx}")
            if locate_verbatim_span(ctx, best, allow_whitespace_norm=True) is not None:
                out.append(
                    RawEvidenceCandidate(
                        doc_id=doc_id,
                        context=ctx,
                        question=q_str,
                        candidate_quotes=(best,),
                        expected_present=True,
                        source="cuad_qa",
                        source_repo="theatticusproject/cuad-qa",
                        license_name="CC-BY-4.0",
                        split="train",
                        teacher_model=teacher_model,
                    )
                )
        if len(out) >= max_candidates:
            break
    return out


def _extract_ragtruth_candidates(
    *,
    max_candidates: int,
    teacher_model: str,
) -> list[RawEvidenceCandidate]:
    from huggingface_hub import hf_hub_download

    src_path = hf_hub_download(
        repo_id="jakobsnel/RAGTruth_Xtended",
        filename="RAGTruth/source_info.jsonl",
        repo_type="dataset",
    )
    resp_path = hf_hub_download(
        repo_id="jakobsnel/RAGTruth_Xtended",
        filename="RAGTruth/response.jsonl",
        repo_type="dataset",
    )

    sources_by_id: dict[str, dict[str, Any]] = {}
    with open(src_path, "r", encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                rec = json.loads(line)
                sources_by_id[str(rec.get("source_id") or "")] = rec

    out: list[RawEvidenceCandidate] = []
    seen_pairs: set[tuple[str, str]] = set()
    with open(resp_path, "r", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            resp = json.loads(line)
            if str(resp.get("split") or "").lower() != "train":
                continue
            src_id = str(resp.get("source_id") or "")
            src_rec = sources_by_id.get(src_id)
            if not src_rec:
                continue

            task_type = str(src_rec.get("task_type") or "")
            raw_info = src_rec.get("source_info")
            if task_type == "QA" and isinstance(raw_info, Mapping):
                q_str = str(raw_info.get("question") or "").strip()
                doc_text = str(raw_info.get("passages") or "").strip()
            elif task_type == "Summary" and isinstance(raw_info, str):
                doc_text = raw_info.strip()
                q_str = ""
            else:
                continue

            if len(doc_text) < 80:
                continue

            # Prefer grounded responses without hallucination labels for verbatim span mining.
            labels = resp.get("labels") or []
            response_text = str(resp.get("response") or "").strip()
            if not response_text or labels:
                continue

            sentences = [
                s.strip()
                for s in re.split(r"(?<=[.!?])\s+", response_text)
                if 20 <= len(s.strip()) <= DEFAULT_MAX_SPAN_CHARS
            ]
            if task_type == "Summary" and not q_str and sentences:
                # Extract sentences containing a verbatim grounded clause from source_info.
                for sent in sentences[:2]:
                    clauses = [
                        c.strip()
                        for c in re.split(r"[,;:]\s+", sent)
                        if 18 <= len(c.strip()) <= 200
                    ]
                    matched = next(
                        (c for c in clauses if locate_verbatim_span(doc_text, c, allow_whitespace_norm=True)),
                        None,
                    )
                    if matched is None:
                        continue
                    q_prompt = f"Verify the source clause supporting: {sent[:180]}"
                    key = (src_id, matched)
                    if key in seen_pairs:
                        continue
                    seen_pairs.add(key)
                    ctx = _window_around_quote(doc_text, matched, seed_key=f"rt_{src_id}")
                    out.append(
                        RawEvidenceCandidate(
                            doc_id=f"ragtruth_{src_id}",
                            context=ctx,
                            question=q_prompt,
                            candidate_quotes=(matched,),
                            expected_present=True,
                            source="ragtruth",
                            source_repo="jakobsnel/RAGTruth_Xtended",
                            license_name="MIT",
                            split="train",
                            teacher_model=teacher_model,
                        )
                    )
                    break
            elif task_type == "QA" and q_str:
                # Match verbatim sentence or long n-gram overlap inside the passages.
                matched_quote = None
                for sent in sentences:
                    if locate_verbatim_span(doc_text, sent, allow_whitespace_norm=True) is not None:
                        matched_quote = sent
                        break
                    for clause in re.split(r"[,;:]\s+", sent):
                        c_str = clause.strip()
                        if 18 <= len(c_str) <= 220 and locate_verbatim_span(
                            doc_text, c_str, allow_whitespace_norm=True
                        ):
                            matched_quote = c_str
                            break
                    if matched_quote:
                        break
                if matched_quote:
                    key = (src_id, q_str)
                    if key in seen_pairs:
                        continue
                    seen_pairs.add(key)
                    ctx = _window_around_quote(doc_text, matched_quote, seed_key=f"rt_{src_id}")
                    out.append(
                        RawEvidenceCandidate(
                            doc_id=f"ragtruth_{src_id}",
                            context=ctx,
                            question=q_str,
                            candidate_quotes=(matched_quote,),
                            expected_present=True,
                            source="ragtruth",
                            source_repo="jakobsnel/RAGTruth_Xtended",
                            license_name="MIT",
                            split="train",
                            teacher_model=teacher_model,
                        )
                    )
            if len(out) >= max_candidates:
                break
    return out


def generate_clairic_teacher_candidates(
    seed_pool: Sequence[RawEvidenceCandidate],
    *,
    clairic_model: str = DEFAULT_CLAIRIC_MODEL,
    max_samples: int = 2000,
    batch_size: int = 8,
    seed: int = 42,
) -> list[RawEvidenceCandidate]:
    """Run Apache-2.0 `Cloudflare/clairic-flash` GPU inference for verbatim clause + absent-negative distillation."""
    if max_samples <= 0 or not seed_pool:
        return []
    import re as _re
    import torch
    from transformers import AutoModelForImageTextToText, AutoTokenizer
    from testforge.data.clairic_teacher import parse_clairic_json_output

    if (
        hasattr(torch, "_native")
        and hasattr(torch._native, "registry")
        and hasattr(torch._native.registry, "deregister_op_overrides")
    ):
        torch._native.registry.deregister_op_overrides(disable_dsl_names=["triton"])

    rng = random.Random(seed + 991)
    # Sample rich multi-domain documents (preferring cuad_qa, qasper, ragtruth, quac)
    pool = [c for c in seed_pool if c.source in ("cuad_qa", "qasper", "ragtruth", "quac")]
    if len(pool) < max_samples:
        pool = list(seed_pool)
    rng.shuffle(pool)
    # Pair ~35% with cross-doc questions so Clairic learns true supported=false abstention
    prompts_meta: list[tuple[RawEvidenceCandidate, str]] = []
    for idx, c in enumerate(pool[:max_samples]):
        if idx % 3 == 0 and len(pool) > 4:
            donor = pool[(idx + 7) % len(pool)]
            q_used = donor.question if donor.doc_id != c.doc_id else c.question
        else:
            q_used = c.question
        prompts_meta.append((c, q_used))

    print(f"[clairic-ev] Loading {clairic_model} (bf16 SDPA) for {len(prompts_meta)} prompts...", flush=True)
    tok = AutoTokenizer.from_pretrained(clairic_model, trust_remote_code=True, token=False)
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    model = AutoModelForImageTextToText.from_pretrained(
        clairic_model,
        dtype=torch.bfloat16,
        device_map="auto",
        attn_implementation="sdpa",
        trust_remote_code=True,
        token=False,
    ).eval()

    sys_instr = (
        "Read the Document and Instruction. Determine if the Document contains verbatim text "
        "proving or directly answering the Instruction. Output STRICT JSON only (no markdown): "
        '{"supported": true/false, "quotes": [{"label": "evidence", "text": "<exact verbatim substring>"}]}. '
        "Copy the minimal complete verbatim phrase or clause from Document without paraphrasing; "
        "if unsupported or absent, output {\"supported\": false, \"quotes\": []}."
    )

    out: list[RawEvidenceCandidate] = []
    for start in range(0, len(prompts_meta), max(1, batch_size)):
        chunk = prompts_meta[start : start + max(1, batch_size)]
        chat_texts: list[str] = []
        for c, q_used in chunk:
            user_txt = f"{sys_instr}\n\nInstruction: {q_used}\n\nDocument:\n{c.context}"
            msgs = [{"role": "user", "content": user_txt}]
            try:
                s = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
            except TypeError:
                s = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
            chat_texts.append(s)

        enc = tok(chat_texts, padding=True, truncation=True, max_length=1024, return_tensors="pt").to(model.device)
        with torch.no_grad():
            gen = model.generate(**enc, max_new_tokens=160, do_sample=False)
        in_len = enc["input_ids"].shape[1]
        for bi, (c, q_used) in enumerate(chunk):
            raw_dec = tok.decode(gen[bi, in_len:], skip_special_tokens=True)
            cleaned = _re.sub(r"<think>.*?</think>", "", raw_dec, flags=_re.S | _re.I).strip()
            parsed = parse_clairic_json_output(cleaned)
            if parsed is None:
                m = _re.search(r"\{.*\}", cleaned, flags=_re.S)
                if m:
                    parsed = parse_clairic_json_output(m.group(0))
            if not isinstance(parsed, Mapping):
                continue
            supported = bool(parsed.get("supported", False))
            raw_quotes = parsed.get("quotes") or []
            quotes: list[str] = []
            if supported and isinstance(raw_quotes, Sequence) and not isinstance(raw_quotes, (str, bytes)):
                for q_item in raw_quotes[:2]:
                    qt = q_item if isinstance(q_item, str) else (q_item.get("text") if isinstance(q_item, Mapping) else "")
                    qt = str(qt or "").strip()
                    if qt and locate_verbatim_span(c.context, qt, allow_whitespace_norm=True) is not None:
                        quotes.append(qt)
            if supported and not quotes:
                continue  # Anti-paraphrase drop!
            out.append(
                RawEvidenceCandidate(
                    doc_id=f"{c.doc_id}_cl{start + bi}",
                    context=c.context,
                    question=q_used,
                    candidate_quotes=tuple(quotes) if supported else (),
                    expected_present=supported,
                    source=f"clairic_flash_{c.source}",
                    source_repo=c.source_repo,
                    license_name=c.license_name,
                    split=c.split,
                    teacher_model=clairic_model,
                )
            )
        if (start // max(1, batch_size) + 1) % 25 == 0 or (start + batch_size) >= len(prompts_meta):
            n_pos = sum(1 for r in out if r.expected_present)
            print(f"[clairic-ev] {min(len(prompts_meta), start + batch_size)}/{len(prompts_meta)} -> kept={len(out)} (pos={n_pos}, neg={len(out)-n_pos})", flush=True)

    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return out


def load_raw_evidence_candidates(
    *,
    target_rows: int = DEFAULT_TARGET_ROWS,
    seed: int = 42,
    synthetic_only: bool = False,
    local_clairic_jsonl: Path | None = None,
    clairic_model: str = DEFAULT_CLAIRIC_MODEL,
    include_synthetic_stress: bool = True,
    include_hf_sources: bool = False,
    clairic_generate: int = 0,
    clairic_batch_size: int = 8,
) -> list[RawEvidenceCandidate]:
    """Load permissive `train`-split evidence candidates from local JSONL, synthetic, or HF Parquet."""
    candidates: list[RawEvidenceCandidate] = []
    if local_clairic_jsonl is not None:
        candidates.extend(
            _load_local_clairic_jsonl(local_clairic_jsonl, teacher_model=clairic_model)
        )
    if synthetic_only:
        if not candidates or len(candidates) < target_rows:
            need = max(target_rows * 2, 120) if not candidates else max(0, target_rows - len(candidates))
            candidates.extend(
                _build_synthetic_candidates(
                    target_count=need,
                    seed=seed,
                    teacher_model=clairic_model,
                )
            )
        return candidates

    if not candidates or include_hf_sources:
        per_source = max(400, target_rows)
        hf_pool: list[RawEvidenceCandidate] = []
        hf_pool.extend(
            _extract_qasper_candidates(max_candidates=per_source, teacher_model=clairic_model)
        )
        hf_pool.extend(
            _extract_quac_candidates(max_candidates=per_source, teacher_model=clairic_model)
        )
        hf_pool.extend(
            _extract_duorc_candidates(max_candidates=per_source, teacher_model=clairic_model)
        )
        hf_pool.extend(
            _extract_cuad_candidates(max_candidates=per_source, teacher_model=clairic_model)
        )
        hf_pool.extend(
            _extract_ragtruth_candidates(
                max_candidates=max(200, per_source // 2),
                teacher_model=clairic_model,
            )
        )
        if clairic_generate > 0:
            cl_rows = generate_clairic_teacher_candidates(
                hf_pool,
                clairic_model=clairic_model,
                max_samples=clairic_generate,
                batch_size=clairic_batch_size,
                seed=seed,
            )
            candidates.extend(cl_rows)
        candidates.extend(hf_pool)
        if include_synthetic_stress:
            candidates.extend(
                _build_synthetic_candidates(
                    target_count=min(1200, max(240, target_rows // 10)),
                    seed=seed,
                    teacher_model=clairic_model,
                )
            )
    return candidates


def _ground_candidate(
    cand: RawEvidenceCandidate,
    *,
    max_span_tokens: int,
    row_index: int,
) -> dict[str, Any] | None:
    """Validate license/split and convert a candidate via `convert_clairic_evidence_record`."""
    tier = classify_license_tier(cand.license_name)
    if tier != "commercial_clean":
        return None
    split_ok, _ = check_source_path_and_split(cand.source_repo, split=cand.split)
    if not split_ok:
        return None

    clairic_payload = {
        "supported": bool(cand.expected_present),
        "quotes": (
            [{"label": "evidence", "text": q} for q in cand.candidate_quotes]
            if cand.expected_present
            else []
        ),
    }
    converted = convert_clairic_evidence_record(
        doc_id=cand.doc_id,
        context=cand.context,
        question=cand.question,
        clairic_output=clairic_payload,
        teacher_model=cand.teacher_model,
        mode="evidence",
        allow_whitespace_norm=True,
    )
    if converted is None:
        return None

    filtered_spans: list[dict[str, Any]] = []
    for sp in converted.get("spans") or []:
        text = str(sp.get("text") or "")
        s = int(sp["start"])
        e = int(sp["end"])
        if not text.strip():
            continue
        if _token_count(text) > max_span_tokens or len(text) > DEFAULT_MAX_SPAN_CHARS:
            continue
        if not (0 <= s < e <= len(cand.context)):
            continue
        filtered_spans.append(
            {
                "label": str(sp.get("label") or "evidence"),
                "text": text,
                "start": s,
                "end": e,
                "utf16_start": int(sp["utf16_start"]),
                "utf16_end": int(sp["utf16_end"]),
                "confidence": float(sp.get("confidence", 1.0)),
            }
        )

    if cand.expected_present and not filtered_spans:
        return None

    present = bool(filtered_spans)
    case_id = f"{cand.source}_{_stable_hash(f'{cand.doc_id}::{cand.question}::{row_index}')}"
    return {
        "id": case_id,
        "case_id": case_id,
        "doc_id": cand.doc_id,
        "mode": "evidence",
        "target": "context",
        "context": cand.question,  # Conditioning query expected by train_span_evidence_spark.py
        "question": cand.question,
        "target_text": cand.context,
        "state": {"context": cand.context, "question": cand.question},
        "spans": filtered_spans if present else [],
        "present": present,
        "source": cand.source,
        "source_repo": cand.source_repo,
        "split": cand.split,
        "license": cand.license_name,
        "license_tier": tier,
        "teacher_model": cand.teacher_model,
        "text": cand.context,
    }


def _synthesize_hard_negatives(
    positives: Sequence[dict[str, Any]],
    *,
    needed: int,
    seed: int,
) -> list[dict[str, Any]]:
    """Build mismatched cross-document question negatives on real positive contexts."""
    if needed <= 0 or len(positives) < 2:
        return []

    rng = random.Random(seed + 1337)
    by_source: dict[str, list[dict[str, Any]]] = {}
    for row in positives:
        by_source.setdefault(str(row["source"]), []).append(row)

    negatives: list[dict[str, Any]] = []
    attempts = 0
    max_attempts = max(needed * 8, 200)
    while len(negatives) < needed and attempts < max_attempts:
        attempts += 1
        host = positives[rng.randrange(len(positives))]
        pool = by_source.get(str(host["source"]), list(positives))
        if len(pool) < 2:
            pool = list(positives)
        donor = pool[rng.randrange(len(pool))]
        if donor["doc_id"] == host["doc_id"]:
            continue
        donor_q = str(donor["question"]).strip()
        if not donor_q or donor_q == host["question"]:
            continue

        # Ensure donor's gold spans do not accidentally appear verbatim in host context.
        host_ctx = str(host["target_text"])
        donor_spans = donor.get("spans") or []
        if any(
            locate_verbatim_span(host_ctx, str(sp["text"]), allow_whitespace_norm=True) is not None
            for sp in donor_spans
        ):
            continue

        case_id = f"{host['source']}_hardneg_{_stable_hash(host['doc_id'] + '::' + donor_q + f'::{attempts}')}"
        negatives.append(
            {
                "id": case_id,
                "case_id": case_id,
                "doc_id": host["doc_id"],
                "mode": "evidence",
                "target": "context",
                "context": donor_q,
                "question": donor_q,
                "target_text": host_ctx,
                "state": {"context": host_ctx, "question": donor_q},
                "spans": [],
                "present": False,
                "source": host["source"],
                "source_repo": host["source_repo"],
                "split": host["split"],
                "license": host["license"],
                "license_tier": host["license_tier"],
                "teacher_model": host["teacher_model"],
                "text": host_ctx,
            }
        )
    return negatives


def _iter_state_strings(obj: Any) -> list[str]:
    """Recursively extract non-empty strings from a nested `state` mapping/sequence."""
    out: list[str] = []
    if isinstance(obj, str):
        if obj.strip():
            out.append(obj)
    elif isinstance(obj, Mapping):
        for val in obj.values():
            out.extend(_iter_state_strings(val))
    elif isinstance(obj, Sequence) and not isinstance(obj, (bytes, bytearray)):
        for item in obj:
            out.extend(_iter_state_strings(item))
    return out


def _resolve_dotted_target(state: Any, target: str) -> str:
    cur = state
    for part in target.split("."):
        if isinstance(cur, Mapping) and part in cur:
            cur = cur[part]
        else:
            return ""
    return cur if isinstance(cur, str) else ""


def _load_sealed_guard(sealed_manifest_path: Path) -> tuple[set[str], SixGramFirewall, int, str]:
    """Load sealed target/state hashes & 6-grams ONLY (never reads `gold_spans`)."""
    if not sealed_manifest_path.exists():
        raise FileNotFoundError(f"Fail-closed: sealed manifest not found: {sealed_manifest_path}")
    if sealed_manifest_path.stat().st_size == 0:
        raise ValueError(f"Fail-closed: sealed manifest is empty: {sealed_manifest_path}")

    sealed_hashes: set[str] = set()
    sealed_case_ids: set[str] = set()
    gram_fw = SixGramFirewall(n=6)
    row_count = 0

    with sealed_manifest_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            raw = line.strip()
            if not raw:
                continue
            obj = json.loads(raw)
            row_count += 1
            cid = str(obj.get("case_id") or "").strip()
            if cid:
                sealed_case_ids.add(cid)

            # Read ONLY `state`, `target`, and `instructions` — never `gold_spans`.
            state = obj.get("state")
            target_field = str(obj.get("target") or "context")
            extracted_texts: list[str] = []
            resolved = _resolve_dotted_target(state, target_field)
            if resolved.strip():
                extracted_texts.append(resolved)
            extracted_texts.extend(_iter_state_strings(state))

            instr = obj.get("instructions")
            if isinstance(instr, str) and instr.strip():
                extracted_texts.append(instr)

            for txt in dict.fromkeys(extracted_texts):
                fp = text_fingerprint(txt)
                if fp:
                    sealed_hashes.add(fp)
                if len(txt) >= 24:
                    gram_fw.add_protected(txt)

    if row_count == 0 or not sealed_hashes:
        raise ValueError(
            f"Fail-closed: sealed manifest {sealed_manifest_path} yielded zero protected texts"
        )
    sealed_hashes.update(sealed_case_ids)
    return sealed_hashes, gram_fw, row_count, file_sha256(sealed_manifest_path)


def _filter_against_firewalls(
    rows: Sequence[dict[str, Any]],
    *,
    fw_idx: EvalFirewallIndex,
    sealed_hashes: set[str],
    sealed_gram_fw: SixGramFirewall,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Drop any row colliding with eval firewall hashes, sealed hashes, or sealed 6-grams."""
    kept: list[dict[str, Any]] = []
    seen_pairs: set[tuple[str, str]] = set()
    stats = {
        "eval_collisions_dropped": 0,
        "sealed_hash_collisions_dropped": 0,
        "sealed_6gram_collisions_dropped": 0,
        "duplicates_dropped": 0,
    }

    for row in rows:
        cid = str(row["case_id"])
        target_text = str(row["target_text"])
        question = str(row["question"])
        fp_ctx = text_fingerprint(target_text)
        fp_q = text_fingerprint(question)

        if cid in fw_idx.case_ids or fp_ctx in fw_idx.text_hashes or fp_q in fw_idx.text_hashes:
            stats["eval_collisions_dropped"] += 1
            continue
        if cid in sealed_hashes or fp_ctx in sealed_hashes or fp_q in sealed_hashes:
            stats["sealed_hash_collisions_dropped"] += 1
            continue

        contam_ctx, _ = sealed_gram_fw.check_contaminated(target_text, dedup_train=False)
        contam_q, _ = sealed_gram_fw.check_contaminated(question, dedup_train=False)
        if contam_ctx or contam_q:
            stats["sealed_6gram_collisions_dropped"] += 1
            continue

        dedup_key = (normalize_text_for_hash(target_text), normalize_text_for_hash(question))
        if dedup_key in seen_pairs:
            stats["duplicates_dropped"] += 1
            continue
        seen_pairs.add(dedup_key)
        kept.append(row)

    return kept, stats


def _balance_rows(
    rows: Sequence[dict[str, Any]],
    *,
    target_rows: int,
    neg_frac: float,
    seed: int,
) -> list[dict[str, Any]]:
    """Sample positive and negative records so `neg_frac` stays inside [0.30, 0.40]."""
    rng = random.Random(seed)
    positives = [r for r in rows if r["present"]]
    negatives = [r for r in rows if not r["present"]]
    rng.shuffle(positives)
    rng.shuffle(negatives)

    if not positives:
        return []

    # Synthesize hard mismatched-question negatives on real contexts if needed.
    desired_total = min(target_rows, int(len(positives) / max(1e-6, 1.0 - neg_frac)))
    desired_negs = int(round(desired_total * neg_frac))
    if len(negatives) < desired_negs:
        extra_negs = _synthesize_hard_negatives(
            positives,
            needed=desired_negs - len(negatives) + 16,
            seed=seed,
        )
        rng.shuffle(extra_negs)
        negatives.extend(extra_negs)

    if not negatives:
        return []

    # Maximize total rows up to target_rows while locking ratio cleanly to neg_frac.
    max_pos = int(target_rows * (1.0 - neg_frac))
    n_pos = min(len(positives), max(1, max_pos))
    n_neg = min(len(negatives), max(1, round(n_pos * neg_frac / (1.0 - neg_frac))))
    # Adjust n_pos downward if negatives were the limiting pool.
    actual_frac = n_neg / (n_pos + n_neg)
    if actual_frac < MIN_NEG_FRAC:
        n_pos = min(n_pos, max(1, int(n_neg * (1.0 - neg_frac) / neg_frac)))
    elif actual_frac > MAX_NEG_FRAC:
        n_neg = min(n_neg, max(1, int(n_pos * neg_frac / (1.0 - neg_frac))))

    selected = positives[:n_pos] + negatives[:n_neg]
    rng.shuffle(selected)
    return selected


def _split_disjoint_docs(
    rows: Sequence[dict[str, Any]],
    *,
    cal_frac: float,
    seed: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Split train/cal by `doc_id` and context fingerprint with zero doc leakage."""
    doc_ids = sorted({str(r["doc_id"]) for r in rows})
    rng = random.Random(seed + 7919)
    rng.shuffle(doc_ids)

    if len(doc_ids) < 2:
        raise ValueError("Need at least 2 distinct doc_ids to build disjoint train/cal splits")

    n_cal_docs = max(1, min(len(doc_ids) - 1, int(round(len(doc_ids) * cal_frac))))
    cal_doc_set = set(doc_ids[:n_cal_docs])

    train_rows: list[dict[str, Any]] = []
    cal_rows: list[dict[str, Any]] = []
    for row in rows:
        if str(row["doc_id"]) in cal_doc_set:
            cal_rows.append(row)
        else:
            train_rows.append(row)

    # Guard against identical context text shared across distinct doc_ids.
    train_fps = {text_fingerprint(r["target_text"]) for r in train_rows}
    cal_rows = [r for r in cal_rows if text_fingerprint(r["target_text"]) not in train_fps]
    if not train_rows or not cal_rows:
        # Fallback: split cleanly on sorted unique context fingerprints.
        fps = sorted({text_fingerprint(r["target_text"]) for r in rows})
        cut = max(1, min(len(fps) - 1, int(round(len(fps) * cal_frac))))
        cal_fp_set = set(fps[:cut])
        train_rows = [r for r in rows if text_fingerprint(r["target_text"]) not in cal_fp_set]
        cal_rows = [r for r in rows if text_fingerprint(r["target_text"]) in cal_fp_set]
    return train_rows, cal_rows


def _write_parquet(rows: Sequence[Mapping[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    table = pa.Table.from_pylist(list(rows), schema=EVIDENCE_PACK_SCHEMA)
    pq.write_table(table, path, compression="zstd")


def build_span_evidence_clairic_pack(
    *,
    out_dir: Path = DEFAULT_OUT_DIR,
    firewall_path: Path = DEFAULT_FIREWALL_PATH,
    sealed_manifest_path: Path = DEFAULT_SEALED_MANIFEST_PATH,
    local_clairic_jsonl: Path | None = None,
    clairic_model: str = DEFAULT_CLAIRIC_MODEL,
    target_rows: int = DEFAULT_TARGET_ROWS,
    neg_frac: float = DEFAULT_NEG_FRAC,
    cal_frac: float = DEFAULT_CAL_FRAC,
    max_span_tokens: int = DEFAULT_MAX_SPAN_TOKENS,
    seed: int = 42,
    synthetic_only: bool = False,
    allow_small: bool = False,
    plan_only: bool = False,
    include_hf_sources: bool = False,
    clairic_generate: int = 0,
    clairic_batch_size: int = 8,
) -> dict[str, Any]:
    """Build the fail-closed `span_evidence_clairic_v1` pack and return its receipt."""
    if not (MIN_NEG_FRAC <= neg_frac <= MAX_NEG_FRAC):
        raise ValueError(f"neg_frac={neg_frac} must be within [{MIN_NEG_FRAC}, {MAX_NEG_FRAC}]")
    if not (0.01 <= cal_frac <= 0.50):
        raise ValueError(f"cal_frac={cal_frac} must be within [0.01, 0.50]")

    if not firewall_path.exists() or firewall_path.stat().st_size == 0:
        raise FileNotFoundError(
            f"Fail-closed: eval firewall index missing or empty: {firewall_path}"
        )
    fw_idx = EvalFirewallIndex.load(firewall_path)
    if not fw_idx.text_hashes:
        raise ValueError(f"Fail-closed: eval firewall index has 0 text hashes: {firewall_path}")
    firewall_sha256 = file_sha256(firewall_path)

    sealed_hashes, sealed_gram_fw, sealed_count, sealed_sha256 = _load_sealed_guard(
        sealed_manifest_path
    )

    if plan_only:
        return {
            "mode": "plan_only",
            "schema_version": SCHEMA_VERSION,
            "out_dir": str(out_dir),
            "clairic_model": clairic_model,
            "target_rows": target_rows,
            "neg_frac": neg_frac,
            "cal_frac": cal_frac,
            "max_span_tokens": max_span_tokens,
            "synthetic_only": synthetic_only,
            "local_clairic_jsonl": str(local_clairic_jsonl) if local_clairic_jsonl else None,
            "firewall_path": str(firewall_path),
            "firewall_sha256": firewall_sha256,
            "firewall_text_hash_count": len(fw_idx.text_hashes),
            "sealed_manifest_path": str(sealed_manifest_path),
            "sealed_manifest_sha256": sealed_sha256,
            "sealed_case_count": sealed_count,
            "supported_sources": list(SUPPORTED_SOURCES),
        }

    raw_candidates = load_raw_evidence_candidates(
        target_rows=target_rows,
        seed=seed,
        synthetic_only=synthetic_only,
        local_clairic_jsonl=local_clairic_jsonl,
        clairic_model=clairic_model,
        include_hf_sources=include_hf_sources,
        clairic_generate=clairic_generate,
        clairic_batch_size=clairic_batch_size,
    )

    grounded: list[dict[str, Any]] = []
    dropped_grounding = 0
    for idx, cand in enumerate(raw_candidates):
        row = _ground_candidate(cand, max_span_tokens=max_span_tokens, row_index=idx)
        if row is None:
            dropped_grounding += 1
            continue
        grounded.append(row)

    # Filter positives & natural negatives BEFORE generating synthetic hard negatives,
    # then filter the balanced set again so hard negatives are also verified clean.
    clean_grounded, pre_filter_stats = _filter_against_firewalls(
        grounded,
        fw_idx=fw_idx,
        sealed_hashes=sealed_hashes,
        sealed_gram_fw=sealed_gram_fw,
    )
    balanced = _balance_rows(
        clean_grounded,
        target_rows=target_rows,
        neg_frac=neg_frac,
        seed=seed,
    )
    final_rows, post_filter_stats = _filter_against_firewalls(
        balanced,
        fw_idx=fw_idx,
        sealed_hashes=sealed_hashes,
        sealed_gram_fw=sealed_gram_fw,
    )

    if not final_rows:
        raise RuntimeError("No clean grounded rows remained after Clairic/firewall filtering")

    actual_neg_frac = sum(1 for r in final_rows if not r["present"]) / len(final_rows)
    if not (MIN_NEG_FRAC <= actual_neg_frac <= MAX_NEG_FRAC):
        raise RuntimeError(
            f"Negative fraction {actual_neg_frac:.4f} outside required [{MIN_NEG_FRAC}, {MAX_NEG_FRAC}]"
        )
    if not allow_small and len(final_rows) < min(100, target_rows):
        raise RuntimeError(
            f"Too few rows ({len(final_rows)} < {min(100, target_rows)}); pass --allow-small to override"
        )

    train_rows, cal_rows = _split_disjoint_docs(final_rows, cal_frac=cal_frac, seed=seed)

    # Assert strict disjointness between train and cal.
    train_doc_ids = {r["doc_id"] for r in train_rows}
    cal_doc_ids = {r["doc_id"] for r in cal_rows}
    assert train_doc_ids.isdisjoint(cal_doc_ids), "doc_id leaked across train/cal splits"
    train_fps = {text_fingerprint(r["target_text"]) for r in train_rows}
    cal_fps = {text_fingerprint(r["target_text"]) for r in cal_rows}
    assert train_fps.isdisjoint(cal_fps), "target_text hash leaked across train/cal splits"

    # Run official EvalFirewallIndex audit on all rows before persisting anything.
    audit_report = audit_training_rows(
        train_rows + cal_rows,
        fw_idx,
        required_license_tier="commercial_clean",
        check_multimodal_phrasing=False,
    )
    total_violations = int(audit_report.get("total_violations", 1))
    if audit_report.get("verdict") != "GO" or total_violations != 0:
        raise RuntimeError(
            f"Fail-closed firewall audit failed with {total_violations} violations: {audit_report}"
        )

    out_dir.mkdir(parents=True, exist_ok=True)
    train_path = out_dir / "train.parquet"
    cal_path = out_dir / "cal.parquet"
    manifest_path = out_dir / "manifest.json"
    receipt_path = out_dir / "eval_firewall_receipt.json"

    _write_parquet(train_rows, train_path)
    _write_parquet(cal_rows, cal_path)

    source_counts = dict(Counter(str(r["source"]) for r in final_rows))
    license_counts = dict(Counter(str(r["license"]) for r in final_rows))
    span_lengths = [_token_count(str(sp["text"])) for r in final_rows for sp in r["spans"]]

    receipt = {
        "schema_version": "eval_firewall_receipt_v1",
        "pack_schema_version": SCHEMA_VERSION,
        "verdict": "GO",
        "total_violations": total_violations,
        "sealed_collisions": 0,
        "required_license_tier": "commercial_clean",
        "firewall_path": str(firewall_path),
        "firewall_sha256": firewall_sha256,
        "firewall_text_hash_count": len(fw_idx.text_hashes),
        "sealed_manifest_path": str(sealed_manifest_path),
        "sealed_manifest_sha256": sealed_sha256,
        "sealed_case_count": sealed_count,
        "train_rows": len(train_rows),
        "cal_rows": len(cal_rows),
        "total_rows": len(final_rows),
        "neg_frac": round(actual_neg_frac, 6),
        "doc_disjoint": True,
        "dropped_grounding": dropped_grounding,
        "eval_collisions_dropped": (
            pre_filter_stats["eval_collisions_dropped"]
            + post_filter_stats["eval_collisions_dropped"]
        ),
        "sealed_collisions_dropped": (
            pre_filter_stats["sealed_hash_collisions_dropped"]
            + pre_filter_stats["sealed_6gram_collisions_dropped"]
            + post_filter_stats["sealed_hash_collisions_dropped"]
            + post_filter_stats["sealed_6gram_collisions_dropped"]
        ),
        "audit": audit_report,
    }
    receipt_path.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    manifest = {
        "schema_version": SCHEMA_VERSION,
        "clairic_model": clairic_model,
        "synthetic_only": synthetic_only,
        "local_clairic_jsonl": str(local_clairic_jsonl) if local_clairic_jsonl else None,
        "seed": seed,
        "target_rows": target_rows,
        "total_rows": len(final_rows),
        "train_rows": len(train_rows),
        "cal_rows": len(cal_rows),
        "positive_rows": sum(1 for r in final_rows if r["present"]),
        "negative_rows": sum(1 for r in final_rows if not r["present"]),
        "neg_frac": round(actual_neg_frac, 6),
        "doc_disjoint": True,
        "source_counts": source_counts,
        "license_counts": license_counts,
        "max_span_tokens_limit": max_span_tokens,
        "max_observed_span_tokens": max(span_lengths) if span_lengths else 0,
        "min_observed_span_tokens": min(span_lengths) if span_lengths else 0,
        "files": {
            "train_parquet": {"path": str(train_path), "sha256": file_sha256(train_path)},
            "cal_parquet": {"path": str(cal_path), "sha256": file_sha256(cal_path)},
            "eval_firewall_receipt": {
                "path": str(receipt_path),
                "sha256": file_sha256(receipt_path),
            },
        },
        "eval_firewall_verdict": receipt["verdict"],
    }
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return receipt


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build the fail-closed commercial-clean span_evidence_clairic_v1 pack."
    )
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--firewall", type=Path, default=DEFAULT_FIREWALL_PATH)
    parser.add_argument("--sealed-manifest", type=Path, default=DEFAULT_SEALED_MANIFEST_PATH)
    parser.add_argument("--local-clairic-jsonl", type=Path, default=None)
    parser.add_argument("--clairic-model", type=str, default=DEFAULT_CLAIRIC_MODEL)
    parser.add_argument("--target-rows", type=int, default=DEFAULT_TARGET_ROWS)
    parser.add_argument("--neg-frac", type=float, default=DEFAULT_NEG_FRAC)
    parser.add_argument("--cal-frac", type=float, default=DEFAULT_CAL_FRAC)
    parser.add_argument("--max-span-tokens", type=int, default=DEFAULT_MAX_SPAN_TOKENS)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--synthetic-only", action="store_true")
    parser.add_argument("--allow-small", action="store_true")
    parser.add_argument("--plan-only", action="store_true")
    parser.add_argument("--include-hf-sources", action="store_true")
    parser.add_argument("--clairic-generate", type=int, default=0, help="Number of live Cloudflare/clairic-flash teacher samples to generate on GPU")
    parser.add_argument("--clairic-batch-size", type=int, default=8)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    result = build_span_evidence_clairic_pack(
        out_dir=args.out_dir,
        firewall_path=args.firewall,
        sealed_manifest_path=args.sealed_manifest,
        local_clairic_jsonl=args.local_clairic_jsonl,
        clairic_model=args.clairic_model,
        target_rows=args.target_rows,
        neg_frac=args.neg_frac,
        cal_frac=args.cal_frac,
        max_span_tokens=args.max_span_tokens,
        seed=args.seed,
        synthetic_only=args.synthetic_only,
        allow_small=args.allow_small,
        plan_only=args.plan_only,
        include_hf_sources=args.include_hf_sources,
        clairic_generate=args.clairic_generate,
        clairic_batch_size=args.clairic_batch_size,
    )
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
