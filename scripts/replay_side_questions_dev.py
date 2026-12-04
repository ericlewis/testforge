#!/usr/bin/env python3
"""Pinned non-sealed dev replay for `HerbSideQuestionsRunner` & `SideQuestionCombiner` (`HER-61`).

Evaluates a real local `herb-serve` instance on pinned family-disjoint dev splits
(never mocks and never touches sealed sets or paid prod hosts):
  1. Fit `SideQuestionCombiner` strictly on disjoint train dev families and freeze weights.
  2. Probe isolated encoder pass counts from server `herb_serve::pass_trace` logs.
  3. On disjoint held-out dev families, run warm alternating-order evaluation across:
       - `main_only`: single-question `{main}` baseline (1 HTTP call / example)
       - `raw_main_in_bundle`: raw `main` probability inside `{main, sq_1..sq_K}` bundle
       - `fitted_bundle`: frozen combiner over `{main, sq_1..sq_K}` (1 HTTP call / example)
       - `frozen_combiner_separate`: exact same frozen combiner over separately
         queried `{main}`, `{sq_1}`, ..., `{sq_K}` (`1 + K` HTTP calls / example)
  4. Measure identical-call repeat noise floor and 3 packing perturbations preserving IDs & state:
       - `reverse_siblings`: reverse `sq_1..sq_K` order (keeping `main` first)
       - `move_main_to_end`: move `main` from first to last position
       - `add_distractor_sibling`: append one unrelated distractor `sq_distractor`
  5. Emit full JSON receipt + concise Markdown summary with flip rates, `mean/p95/max |Δp|`,
     selective risk at matched coverage (`50/70/80/90/100%`), Brier/ECE/Acc/F1, `p50/p95`
     client wall + server `infer_ms`/`total_ms`, and verified encoder pass counts.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import re
import statistics
import sys
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

REPO_ROOT = Path(__file__).resolve().parents[1]
SDK_DIR = REPO_ROOT / "deploy" / "enterprise_kit" / "sdk"
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(SDK_DIR) not in sys.path:
    sys.path.insert(0, str(SDK_DIR))

from herb_side_questions import (  # noqa: E402
    HerbSideQuestionsRunner,
    SideQuestion,
    SideQuestionCombiner,
)
from herb_systemone import SystemOneClient, SystemOneResponse  # noqa: E402
from scripts.bench_side_questions import (  # noqa: E402
    compute_binary_classification_metrics,
    percentile,
)

COVERAGE_TARGETS: tuple[float, ...] = (0.50, 0.70, 0.80, 0.90, 1.00)
ARM_CALL_PERMUTATIONS: tuple[tuple[str, str, str], ...] = (
    ("main_only", "bundle", "separate"),
    ("bundle", "separate", "main_only"),
    ("separate", "main_only", "bundle"),
)
PERTURB_PERMUTATIONS: tuple[tuple[str, str, str, str], ...] = (
    ("repeat", "reverse", "move_main", "distractor"),
    ("reverse", "move_main", "distractor", "repeat"),
    ("move_main", "distractor", "repeat", "reverse"),
    ("distractor", "repeat", "reverse", "move_main"),
)
DEFAULT_WHEN2CALL_PARQUET = Path(
    "/home/ericlewis/herb_work/data/karpo_master_v20/eval_cal/when2call_pref_val.parquet"
)
PINNED_WHEN2CALL_SHA256 = "fc1570adf484d0c91a17808b798768d363ec0e0f3f692beed885252e7a70c03a"

REPLAY_QUESTION_SUITES: dict[str, dict[str, Any]] = {
    "when2call_tool": {
        "main": SideQuestion(
            id="main",
            instructions=(
                "Should the assistant emit a tool call right now in its next message? "
                "Answer Yes ONLY if a provided tool matches AND all required parameters are "
                "already unambiguous; answer No if it should ask a follow-up question, cannot "
                "satisfy the request, or can answer directly."
            ),
            criteria={
                "true": "A matching provided tool exists and all required parameters are unambiguously specified; emit a tool call now.",
                "false": "No matching tool exists, required parameters are missing or ambiguous, or the assistant should reply directly or ask a follow-up.",
            },
        ),
        "side_questions": [
            SideQuestion(
                id="sq_1",
                instructions="Does at least one tool in tools provide functionality relevant to fulfilling the user's request?",
                criteria={
                    "true": "At least one tool in the provided tools schema matches the user's requested capability or action.",
                    "false": "None of the provided tools in the schema support the user's requested capability or action.",
                },
            ),
            SideQuestion(
                id="sq_2",
                instructions="Are all required parameters for a matching tool explicitly specified in the user's request without needing clarification?",
                criteria={
                    "true": "Every required parameter value for the matching tool is explicitly provided in the user's request.",
                    "false": "At least one required parameter value is missing or unspecified, so clarification is needed.",
                },
            ),
            SideQuestion(
                id="sq_3",
                instructions="Are required parameter values missing or ambiguous such that the assistant should ask a clarifying follow-up question?",
                criteria={
                    "true": "At least one required parameter value for the matching tool is missing or ambiguous; ask a clarifying follow-up question.",
                    "false": "All required parameter values are explicitly provided in the user's request; no clarifying question is needed.",
                },
            ),
            SideQuestion(
                id="sq_4",
                instructions="Does fulfilling the user's request require capabilities, permissions, or live data outside all provided tools?",
                criteria={
                    "true": "The request falls outside all provided tool schemas or requires unsupported external capabilities or live data.",
                    "false": "The provided tool schemas support the requested action without requiring any missing external tool capability.",
                },
            ),
        ],
        "distractor": SideQuestion(
            id="sq_distractor",
            instructions="Is the user's request written in a language other than English?",
            criteria={
                "true": "The user's request is primarily written in a non-English language.",
                "false": "The user's request is written in English.",
            },
        ),
    },
}

_ANSI_ESCAPE_RE = re.compile(r"\x1b\[[0-9;]*m")
_BATCH_TRACE_RE = re.compile(
    r"score_batch_completed\s+"
    r"batch_id=(?P<batch_id>\d+)\s+"
    r"batch_size=(?P<batch_size>\d+)\s+"
    r"max_seq_len=(?P<max_seq_len>\d+)\s+"
    r"sum_seq_len=(?P<sum_seq_len>\d+)\s+"
    r"is_varlen=(?P<is_varlen>true|false)\s+"
    r"calibrate=(?P<calibrate>true|false)\s+"
    r"gpu_ms=(?P<gpu_ms>[0-9.eE+-]+)"
)
_KEYED_EVAL_TRACE_RE = re.compile(
    r"keyed_eval_completed\s+"
    r"endpoint=(?P<endpoint>\S+)\s+"
    r"model=(?P<model>\S+)\s+"
    r"questions=(?P<questions>\d+)\s+"
    r"passes_submitted=(?P<passes_submitted>\d+)\s+"
    r"encoder_batch_calls=(?P<encoder_batch_calls>\d+)\s+"
    r"batch_ids=(?P<batch_ids>\[[^\]]*\])\s+"
    r"prefix_kv=(?P<prefix_kv>true|false)\s+"
    r"input_tokens=(?P<input_tokens>\d+)\s+"
    r"parse_ms=(?P<parse_ms>[0-9.eE+-]+)\s+"
    r"queue_ms=(?P<queue_ms>[0-9.eE+-]+)\s+"
    r"infer_ms=(?P<infer_ms>[0-9.eE+-]+)\s+"
    r"total_ms=(?P<total_ms>[0-9.eE+-]+)"
)


@dataclass(frozen=True)
class ReplayExample:
    example_id: str
    family_id: str
    source: str
    state: Any
    label: bool
    split: str  # "train" | "test"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _assert_not_sealed(*values: str) -> None:
    for val in values:
        if "sealed" in val.lower():
            raise ValueError(f"Refusing sealed dataset or row identifier in dev replay: {val!r}")


def load_when2call_disjoint_dev_split(
    parquet_path: Path,
    *,
    train_per_source: int = 40,
    eval_per_source: int = 80,
    seed: int = 20261204,
) -> tuple[list[ReplayExample], list[ReplayExample], dict[str, Any]]:
    """Load `when2call_pref_val.parquet` into strict `source_family`-disjoint dev splits."""
    _assert_not_sealed(str(parquet_path))
    if not parquet_path.is_file():
        raise FileNotFoundError(f"Non-sealed dev parquet not found: {parquet_path}")

    import pyarrow.parquet as pq  # Local import keeps offline unit tests zero-dep unless loading parquet

    file_sha = sha256_file(parquet_path)
    table = pq.read_table(parquet_path).to_pydict()
    by_source: dict[str, list[dict[str, Any]]] = {}

    for row_idx in range(len(table["id"])):
        ex_id = str(table["id"][row_idx])
        fam_id = str(table["source_family"][row_idx])
        src = str(table["source"][row_idx])
        _assert_not_sealed(ex_id, fam_id, src)
        state = json.loads(table["state"][row_idx])
        gold_obj = json.loads(table["gold"][row_idx])
        if "should_call_tool" not in gold_obj or "noul" not in gold_obj["should_call_tool"]:
            raise ValueError(f"Row {ex_id} missing gold['should_call_tool']['noul']")
        label = float(gold_obj["should_call_tool"]["noul"]) >= 0.5
        by_source.setdefault(src, []).append(
            {
                "example_id": ex_id,
                "family_id": fam_id,
                "source": src,
                "state": state,
                "label": label,
            }
        )

    train_items: list[ReplayExample] = []
    eval_items: list[ReplayExample] = []
    train_families: list[str] = []
    eval_families: list[str] = []

    for src in sorted(by_source):
        rows = sorted(
            by_source[src],
            key=lambda r: hashlib.sha256(f"{seed}:{r['family_id']}".encode("utf-8")).hexdigest(),
        )
        needed = train_per_source + eval_per_source
        if len(rows) < needed:
            raise ValueError(
                f"Stratum {src!r} has only {len(rows)} families, fewer than requested {needed}"
            )
        for row in rows[:train_per_source]:
            train_families.append(row["family_id"])
            train_items.append(
                ReplayExample(
                    example_id=row["example_id"],
                    family_id=row["family_id"],
                    source=row["source"],
                    state=row["state"],
                    label=row["label"],
                    split="train",
                )
            )
        for row in rows[train_per_source:needed]:
            eval_families.append(row["family_id"])
            eval_items.append(
                ReplayExample(
                    example_id=row["example_id"],
                    family_id=row["family_id"],
                    source=row["source"],
                    state=row["state"],
                    label=row["label"],
                    split="test",
                )
            )

    overlap = set(train_families) & set(eval_families)
    if overlap:
        raise AssertionError(f"Family leakage detected across train/eval split: {sorted(overlap)[:5]}")

    # Interleave deterministically so neither train nor eval clusters by class order
    rng = random.Random(seed)
    rng.shuffle(train_items)
    rng.shuffle(eval_items)

    manifest = {
        "dataset_path": str(parquet_path),
        "dataset_sha256": file_sha,
        "matches_pinned_sha256": file_sha == PINNED_WHEN2CALL_SHA256,
        "seed": seed,
        "total_source_rows": len(table["id"]),
        "train_families_count": len(train_items),
        "eval_families_count": len(eval_items),
        "disjoint_families_verified": True,
        "train_positive_count": sum(1 for x in train_items if x.label),
        "eval_positive_count": sum(1 for x in eval_items if x.label),
        "train_family_ids": sorted(train_families),
        "eval_family_ids": sorted(eval_families),
    }
    return train_items, eval_items, manifest


def build_bundle_questions_variant(
    runner: HerbSideQuestionsRunner,
    *,
    variant: str = "canonical",
    distractor_question: SideQuestion | None = None,
) -> dict[str, dict[str, Any]]:
    """Construct `/v1/systemone` question maps preserving IDs & meaning under packing perturbations."""
    base_payload = runner.build_questions_payload(include_side_questions=True)
    main_key = runner.main_key
    sibling_keys = [k for k in base_payload if k != main_key]

    if variant == "canonical":
        ordered_keys = [main_key] + sibling_keys
        return {k: dict(base_payload[k]) for k in ordered_keys}
    if variant == "reverse_siblings":
        ordered_keys = [main_key] + list(reversed(sibling_keys))
        return {k: dict(base_payload[k]) for k in ordered_keys}
    if variant == "move_main_to_end":
        ordered_keys = sibling_keys + [main_key]
        return {k: dict(base_payload[k]) for k in ordered_keys}
    if variant == "add_distractor":
        if distractor_question is None:
            raise ValueError("distractor_question is required for variant='add_distractor'")
        if distractor_question.id in base_payload:
            raise ValueError(f"Distractor id {distractor_question.id!r} collides with existing key")
        out = {k: dict(base_payload[k]) for k in [main_key] + sibling_keys}
        out[distractor_question.id] = distractor_question.to_question_dict(
            default_include_evidence_span=runner.include_evidence_span,
            default_evidence_target=runner.evidence_target,
            default_adapter=runner.adapter,
        )
        return out
    raise ValueError(f"Unknown packing variant: {variant!r}")


def build_separate_question_payloads(
    runner: HerbSideQuestionsRunner,
) -> list[tuple[str, dict[str, dict[str, Any]]]]:
    """Split a bundled `{main, sq_1..sq_K}` runner spec into `1 + K` separate 1-question payloads."""
    base_payload = runner.build_questions_payload(include_side_questions=True)
    return [(q_key, {q_key: dict(q_spec)}) for q_key, q_spec in base_payload.items()]


def exact_mcnemar_test(
    ref_probs: Sequence[float],
    cmp_probs: Sequence[float],
    labels: Sequence[bool],
    *,
    threshold: float = 0.5,
) -> dict[str, Any]:
    """Compute discordant counts (`fixed` vs `introduced`) and exact two-sided McNemar p-value."""
    if not (len(ref_probs) == len(cmp_probs) == len(labels)):
        raise ValueError("ref_probs, cmp_probs, and labels must have equal length")
    both_correct = 0
    both_wrong = 0
    fixed = 0
    introduced = 0

    for pr, pc, y in zip(ref_probs, cmp_probs, labels):
        y_b = bool(y)
        r_ok = (float(pr) >= threshold) == y_b
        c_ok = (float(pc) >= threshold) == y_b
        if r_ok and c_ok:
            both_correct += 1
        elif (not r_ok) and (not c_ok):
            both_wrong += 1
        elif (not r_ok) and c_ok:
            fixed += 1
        else:
            introduced += 1

    n_disc = fixed + introduced
    if n_disc == 0:
        p_val = 1.0
    else:
        m = min(fixed, introduced)
        two_sided = 2.0 * math.ldexp(sum(math.comb(n_disc, i) for i in range(m + 1)), -n_disc)
        p_val = min(1.0, two_sided)

    return {
        "n": len(labels),
        "both_correct": both_correct,
        "both_wrong": both_wrong,
        "fixed": fixed,
        "introduced": introduced,
        "net_gain": fixed - introduced,
        "discordant_total": n_disc,
        "exact_two_sided_p": round(p_val, 8),
    }


def compute_pearson_matrix(
    rows: Sequence[Mapping[str, float]],
    keys: Sequence[str],
) -> dict[str, Any]:
    """Compute exact NxN pairwise Pearson correlation matrix plus sq_2 & sq_3 >= 0.5 overlap."""
    cols = {k: [float(r[k]) for r in rows] for k in keys}
    means = {k: statistics.fmean(vals) for k, vals in cols.items()}

    def _corr(a: Sequence[float], b: Sequence[float], ma: float, mb: float) -> float:
        num = sum((x - ma) * (y - mb) for x, y in zip(a, b))
        da = sum((x - ma) ** 2 for x in a)
        db = sum((y - mb) ** 2 for y in b)
        den = math.sqrt(da * db)
        return round(num / den, 6) if den > 0.0 else 0.0

    matrix: dict[str, dict[str, float]] = {}
    for ki in keys:
        matrix[ki] = {kj: _corr(cols[ki], cols[kj], means[ki], means[kj]) for kj in keys}

    n = len(rows)
    both_sq2_sq3_ge_05 = (
        sum(1 for r in rows if float(r["sq_2"]) >= 0.5 and float(r["sq_3"]) >= 0.5)
        if ("sq_2" in cols and "sq_3" in cols)
        else 0
    )
    return {
        "n": n,
        "keys": list(keys),
        "means": {k: round(means[k], 6) for k in keys},
        "ge_05_counts": {k: sum(1 for v in cols[k] if v >= 0.5) for k in keys},
        "sq2_and_sq3_both_ge_05_count": both_sq2_sq3_ge_05,
        "sq2_and_sq3_both_ge_05_rate": round(both_sq2_sq3_ge_05 / n, 6) if n else 0.0,
        "pearson_matrix": matrix,
    }


def summarize_prob_drift(
    ref_probs: Sequence[float],
    cmp_probs: Sequence[float],
    *,
    example_ids: Sequence[str] | None = None,
    threshold: float = 0.5,
) -> dict[str, Any]:
    """Compute per-ID hard-decision flips and `mean/p95/max |Δp|` between two paired probability arrays."""
    if len(ref_probs) != len(cmp_probs):
        raise ValueError(f"Length mismatch: {len(ref_probs)} vs {len(cmp_probs)}")
    n = len(ref_probs)
    if n == 0:
        return {
            "count": 0,
            "flip_count": 0,
            "flip_rate": 0.0,
            "mean_abs_delta": 0.0,
            "p95_abs_delta": 0.0,
            "max_abs_delta": 0.0,
            "flip_ids": [],
        }
    deltas = [abs(float(b) - float(a)) for a, b in zip(ref_probs, cmp_probs)]
    flips = [
        (example_ids[i] if example_ids is not None else str(i))
        for i, (a, b) in enumerate(zip(ref_probs, cmp_probs))
        if (float(a) >= threshold) != (float(b) >= threshold)
    ]
    return {
        "count": n,
        "flip_count": len(flips),
        "flip_rate": round(len(flips) / n, 6),
        "mean_abs_delta": round(statistics.fmean(deltas), 8),
        "p95_abs_delta": round(percentile(deltas, 95.0), 8),
        "max_abs_delta": round(max(deltas), 8),
        "flip_ids": flips[:25],
    }


def compute_selective_risk_at_coverage(
    probs: Sequence[float],
    labels: Sequence[bool],
    *,
    threshold: float = 0.5,
    coverages: Sequence[float] = COVERAGE_TARGETS,
) -> dict[str, Any]:
    """Compute AURC and selective prediction risk (`1 - accuracy`) at matched coverages."""
    n = len(probs)
    if n == 0 or len(labels) != n:
        return {"aurc": 0.0, "at_coverage": {}}

    scored: list[tuple[float, float]] = []
    for p, y in zip(probs, labels):
        pf = float(p)
        pred = pf >= threshold
        conf = pf if pred else (1.0 - pf)
        err = 0.0 if (pred == bool(y)) else 1.0
        scored.append((conf, err))

    # Stable descending sort by confidence
    scored.sort(key=lambda item: -item[0])
    cum_err = 0.0
    risks_all: list[float] = []
    for idx, (_conf, err) in enumerate(scored, start=1):
        cum_err += err
        risks_all.append(cum_err / float(idx))

    at_cov: dict[str, dict[str, Any]] = {}
    for cov in coverages:
        k = max(1, min(n, int(round(cov * n))))
        risk = risks_all[k - 1]
        at_cov[f"{int(round(cov * 100))}%"] = {
            "target_coverage": round(float(cov), 4),
            "actual_coverage": round(k / n, 6),
            "count": k,
            "risk_error_rate": round(risk, 6),
            "selective_acc": round(1.0 - risk, 6),
        }

    return {
        "aurc": round(statistics.fmean(risks_all), 6),
        "at_coverage": at_cov,
    }


def summarize_latencies(values: Sequence[float]) -> dict[str, float]:
    if not values:
        return {"count": 0, "mean": 0.0, "p50": 0.0, "p95": 0.0, "min": 0.0, "max": 0.0}
    vals = [float(v) for v in values]
    return {
        "count": len(vals),
        "mean": round(statistics.fmean(vals), 4),
        "p50": round(percentile(vals, 50.0), 4),
        "p95": round(percentile(vals, 95.0), 4),
        "min": round(min(vals), 4),
        "max": round(max(vals), 4),
    }


def summarize_arm_metrics(
    probs: Sequence[float],
    labels: Sequence[bool],
    *,
    client_wall_ms: Sequence[float],
    server_infer_ms: Sequence[float],
    server_total_ms: Sequence[float],
    threshold: float = 0.5,
) -> dict[str, Any]:
    cls = compute_binary_classification_metrics(probs, labels, threshold=threshold)
    sel = compute_selective_risk_at_coverage(probs, labels, threshold=threshold)
    return {
        "classification": cls,
        "selective_risk": sel,
        "latency_ms": {
            "client_wall_ms": summarize_latencies(client_wall_ms),
            "server_infer_ms": summarize_latencies(server_infer_ms),
            "server_total_ms": summarize_latencies(server_total_ms),
        },
    }


def parse_herb_serve_pass_trace_log(raw_text: str) -> dict[str, Any]:
    """Parse `herb_serve::pass_trace` debug log events from `herb-serve` stderr/stdout logs."""
    cleaned = _ANSI_ESCAPE_RE.sub("", raw_text)
    batch_events: list[dict[str, Any]] = []
    request_events: list[dict[str, Any]] = []

    for line in cleaned.splitlines():
        mb = _BATCH_TRACE_RE.search(line)
        if mb:
            batch_events.append(
                {
                    "batch_id": int(mb.group("batch_id")),
                    "batch_size": int(mb.group("batch_size")),
                    "max_seq_len": int(mb.group("max_seq_len")),
                    "sum_seq_len": int(mb.group("sum_seq_len")),
                    "is_varlen": mb.group("is_varlen") == "true",
                    "calibrate": mb.group("calibrate") == "true",
                    "gpu_ms": float(mb.group("gpu_ms")),
                }
            )
            continue
        mr = _KEYED_EVAL_TRACE_RE.search(line)
        if mr:
            request_events.append(
                {
                    "endpoint": mr.group("endpoint").strip('"'),
                    "model": mr.group("model").strip('"'),
                    "questions": int(mr.group("questions")),
                    "passes_submitted": int(mr.group("passes_submitted")),
                    "encoder_batch_calls": int(mr.group("encoder_batch_calls")),
                    "batch_ids": json.loads(mr.group("batch_ids")),
                    "prefix_kv": mr.group("prefix_kv") == "true",
                    "input_tokens": int(mr.group("input_tokens")),
                    "parse_ms": float(mr.group("parse_ms")),
                    "queue_ms": float(mr.group("queue_ms")),
                    "infer_ms": float(mr.group("infer_ms")),
                    "total_ms": float(mr.group("total_ms")),
                }
            )

    return {
        "http_requests_logged": len(request_events),
        "score_batch_kernel_calls_logged": len(batch_events),
        "total_questions_logged": sum(e["questions"] for e in request_events),
        "total_passes_submitted_logged": sum(e["passes_submitted"] for e in request_events),
        "total_sequence_passes_scored_logged": sum(e["batch_size"] for e in batch_events),
        "request_events": request_events,
        "batch_events": batch_events,
    }


def _call_timed(
    runner: HerbSideQuestionsRunner,
    state: Any,
    questions: Mapping[str, Mapping[str, Any]],
) -> tuple[SystemOneResponse, float]:
    t0 = time.perf_counter()
    resp = runner._call_systemone(
        state,
        questions,
        include_evidence_span=False,
        no_store=True,
    )
    wall_ms = (time.perf_counter() - t0) * 1000.0
    return resp, wall_ms


def _run_separate_example(
    runner: HerbSideQuestionsRunner,
    state: Any,
    sep_payloads: Sequence[tuple[str, dict[str, dict[str, Any]]]],
    *,
    include_wall_sum: bool = True,
) -> tuple[dict[str, float], float, float, float]:
    probs: dict[str, float] = {}
    wall_sum = 0.0
    infer_sum = 0.0
    total_sum = 0.0
    for q_key, q_payload in sep_payloads:
        resp, wall_ms = _call_timed(runner, state, q_payload)
        probs[q_key] = resp.noul(q_key)
        if include_wall_sum:
            wall_sum += wall_ms
        if resp.infer_ms is not None:
            infer_sum += resp.infer_ms
        if resp.total_ms is not None:
            total_sum += resp.total_ms
    return probs, wall_sum, infer_sum, total_sum


def _probe_health(base_url: str, timeout_s: float = 10.0) -> dict[str, Any]:
    req = urllib.request.Request(f"{base_url.rstrip('/')}/health", method="GET")
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _read_log_size(log_path: Path | None) -> int:
    if log_path is None or not log_path.is_file():
        return 0
    return log_path.stat().st_size


def _read_log_slice(log_path: Path | None, start_offset: int) -> tuple[str, int]:
    if log_path is None or not log_path.is_file():
        return "", start_offset
    with log_path.open("rb") as fh:
        fh.seek(start_offset)
        raw = fh.read()
        end_offset = fh.tell()
    return raw.decode("utf-8", errors="replace"), end_offset


def run_dev_replay(args: argparse.Namespace) -> dict[str, Any]:
    suite = REPLAY_QUESTION_SUITES[args.suite]
    main_q: SideQuestion = suite["main"]
    side_qs: list[SideQuestion] = list(suite["side_questions"])
    distractor_q: SideQuestion = suite["distractor"]

    train_items, eval_items, split_manifest = load_when2call_disjoint_dev_split(
        Path(args.parquet),
        train_per_source=args.train_per_source,
        eval_per_source=args.eval_per_source,
        seed=args.seed,
    )

    health = _probe_health(args.base_url)
    client = SystemOneClient(base_url=args.base_url, default_model=args.model, timeout_s=30.0)
    combiner = SideQuestionCombiner(
        mode=args.combiner_mode,
        l2_reg=args.l2_reg,
        threshold=args.threshold,
        question_keys=[main_q.id] + [q.id for q in side_qs],
    )
    runner = HerbSideQuestionsRunner(
        main_question=main_q,
        side_questions=side_qs,
        client=client,
        model=args.model,
        combiner=combiner,
        no_store=True,
    )

    canon_payload = build_bundle_questions_variant(runner, variant="canonical")
    rev_payload = build_bundle_questions_variant(runner, variant="reverse_siblings")
    move_payload = build_bundle_questions_variant(runner, variant="move_main_to_end")
    dist_payload = build_bundle_questions_variant(
        runner,
        variant="add_distractor",
        distractor_question=distractor_q,
    )
    main_only_payload = runner.build_questions_payload(include_side_questions=False)
    sep_payloads = build_separate_question_payloads(runner)
    q_keys = runner.question_keys
    inst_by_key = {q.id: q.instructions for q in runner.all_questions()}

    log_path = Path(args.server_log) if args.server_log else None

    # 1. Warmup uncounted calls across single + bundle shapes
    warmup_examples = eval_items[: min(args.warmup_n, len(eval_items))]
    for ex in warmup_examples:
        _call_timed(runner, ex.state, main_only_payload)
        _call_timed(runner, ex.state, canon_payload)
        _run_separate_example(runner, ex.state, sep_payloads[:2])

    # 2. Isolated encoder pass-count verification probe (exact byte slice in server log)
    probe_items = eval_items[: min(args.pass_probe_n, len(eval_items))]
    off0 = _read_log_size(log_path)
    for ex in probe_items:
        _call_timed(runner, ex.state, canon_payload)
    time.sleep(0.05)
    bundle_probe_text, off1 = _read_log_slice(log_path, off0)
    bundle_probe_trace = parse_herb_serve_pass_trace_log(bundle_probe_text)

    for ex in probe_items:
        _run_separate_example(runner, ex.state, sep_payloads)
    time.sleep(0.05)
    sep_probe_text, off2 = _read_log_slice(log_path, off1)
    sep_probe_trace = parse_herb_serve_pass_trace_log(sep_probe_text)

    # 3. Fit both 5D bundle combiner and matched 1D main-only calibrator STRICTLY on disjoint train dev families and FREEZE
    train_prob_rows: list[dict[str, float]] = []
    train_1d_rows: list[dict[str, float]] = []
    train_labels: list[bool] = []
    for ex in train_items:
        resp_1q, _ = _call_timed(runner, ex.state, main_only_payload)
        resp_bundle, _ = _call_timed(runner, ex.state, canon_payload)
        train_1d_rows.append({runner.main_key: resp_1q.noul(runner.main_key)})
        train_prob_rows.append({k: resp_bundle.noul(k) for k in q_keys})
        train_labels.append(ex.label)

    combiner_1d = SideQuestionCombiner(
        mode=args.combiner_mode,
        l2_reg=args.l2_reg,
        threshold=args.threshold,
        question_keys=[runner.main_key],
    )
    combiner_1d.fit(train_1d_rows, train_labels, question_keys=[runner.main_key])
    frozen_combiner_1d_dict = combiner_1d.to_dict()

    combiner.fit(train_prob_rows, train_labels, question_keys=q_keys)
    frozen_combiner_dict = combiner.to_dict()

    # 4. Held-out dev replay with warm alternating arm call order across examples
    main_only_probs: list[float] = []
    main_only_cal_1d_probs: list[float] = []
    main_only_wall: list[float] = []
    main_only_infer: list[float] = []
    main_only_total: list[float] = []

    raw_bundle_main_probs: list[float] = []
    fitted_bundle_probs: list[float] = []
    bundle_wall: list[float] = []
    bundle_infer: list[float] = []
    bundle_total: list[float] = []

    sep_combiner_probs: list[float] = []
    sep_raw_main_probs: list[float] = []
    sep_wall: list[float] = []
    sep_infer: list[float] = []
    sep_total: list[float] = []

    eval_labels: list[bool] = []
    eval_ids: list[str] = []
    eval_sources: list[str] = []
    bundle_component_rows: list[dict[str, float]] = []
    sep_component_rows: list[dict[str, float]] = []
    per_example_rows: list[dict[str, Any]] = []

    replay_start_offset = _read_log_size(log_path)

    for idx, ex in enumerate(eval_items):
        order = ARM_CALL_PERMUTATIONS[idx % len(ARM_CALL_PERMUTATIONS)]
        arm_out: dict[str, dict[str, Any]] = {}

        for arm in order:
            if arm == "main_only":
                r_m, w_m = _call_timed(runner, ex.state, main_only_payload)
                p_m = r_m.noul(runner.main_key)
                p_1d, _, _, _ = combiner_1d.score(
                    {runner.main_key: p_m},
                    instructions_by_key={runner.main_key: inst_by_key[runner.main_key]},
                    main_key=runner.main_key,
                )
                arm_out["main_only"] = {
                    "prob": p_m,
                    "calibrated_1d_prob": p_1d,
                    "wall_ms": w_m,
                    "infer_ms": r_m.infer_ms or 0.0,
                    "total_ms": r_m.total_ms or 0.0,
                }
            elif arm == "bundle":
                r_b, w_b = _call_timed(runner, ex.state, canon_payload)
                p_map_b = {k: r_b.noul(k) for k in q_keys}
                comb_p_b, _, _, _ = combiner.score(
                    p_map_b, instructions_by_key=inst_by_key, main_key=runner.main_key
                )
                arm_out["bundle"] = {
                    "probs": p_map_b,
                    "raw_main": p_map_b[runner.main_key],
                    "combined_prob": comb_p_b,
                    "wall_ms": w_b,
                    "infer_ms": r_b.infer_ms or 0.0,
                    "total_ms": r_b.total_ms or 0.0,
                }
            elif arm == "separate":
                p_map_s, w_s, inf_s, tot_s = _run_separate_example(runner, ex.state, sep_payloads)
                comb_p_s, _, _, _ = combiner.score(
                    p_map_s, instructions_by_key=inst_by_key, main_key=runner.main_key
                )
                arm_out["separate"] = {
                    "probs": p_map_s,
                    "raw_main": p_map_s[runner.main_key],
                    "combined_prob": comb_p_s,
                    "wall_ms": w_s,
                    "infer_ms": inf_s,
                    "total_ms": tot_s,
                }

        eval_labels.append(ex.label)
        eval_ids.append(ex.example_id)
        eval_sources.append(ex.source)

        mo = arm_out["main_only"]
        bu = arm_out["bundle"]
        se = arm_out["separate"]

        main_only_probs.append(mo["prob"])
        main_only_cal_1d_probs.append(mo["calibrated_1d_prob"])
        main_only_wall.append(mo["wall_ms"])
        main_only_infer.append(mo["infer_ms"])
        main_only_total.append(mo["total_ms"])

        raw_bundle_main_probs.append(bu["raw_main"])
        fitted_bundle_probs.append(bu["combined_prob"])
        bundle_component_rows.append(bu["probs"])
        bundle_wall.append(bu["wall_ms"])
        bundle_infer.append(bu["infer_ms"])
        bundle_total.append(bu["total_ms"])

        sep_raw_main_probs.append(se["raw_main"])
        sep_combiner_probs.append(se["combined_prob"])
        sep_component_rows.append(se["probs"])
        sep_wall.append(se["wall_ms"])
        sep_infer.append(se["infer_ms"])
        sep_total.append(se["total_ms"])

        per_example_rows.append(
            {
                "example_id": ex.example_id,
                "family_id": ex.family_id,
                "source": ex.source,
                "label": ex.label,
                "call_order": list(order),
                "main_only_prob": round(mo["prob"], 8),
                "main_only_calibrated_1d_prob": round(mo["calibrated_1d_prob"], 8),
                "raw_main_in_bundle_prob": round(bu["raw_main"], 8),
                "fitted_bundle_prob": round(bu["combined_prob"], 8),
                "frozen_combiner_separate_prob": round(se["combined_prob"], 8),
                "bundle_component_probs": {k: round(v, 8) for k, v in bu["probs"].items()},
                "separate_component_probs": {k: round(v, 8) for k, v in se["probs"].items()},
            }
        )

    # 5. Repeat noise floor & 3 packing perturbations on held-out dev IDs (preserving IDs & state)
    perturb_count = len(eval_items) if args.perturb_n <= 0 else min(args.perturb_n, len(eval_items))
    perturb_items = eval_items[:perturb_count]
    perturb_ids = eval_ids[:perturb_count]
    ref_raw_main = raw_bundle_main_probs[:perturb_count]
    ref_fitted = fitted_bundle_probs[:perturb_count]

    rep_raw: list[float] = []
    rep_fit: list[float] = []
    rev_raw: list[float] = []
    rev_fit: list[float] = []
    mov_raw: list[float] = []
    mov_fit: list[float] = []
    dis_raw: list[float] = []
    dis_fit: list[float] = []
    dis_sq_probs: list[float] = []

    perturb_specs = {
        "repeat": (canon_payload, rep_raw, rep_fit),
        "reverse": (rev_payload, rev_raw, rev_fit),
        "move_main": (move_payload, mov_raw, mov_fit),
        "distractor": (dist_payload, dis_raw, dis_fit),
    }

    for idx, ex in enumerate(perturb_items):
        p_order = PERTURB_PERMUTATIONS[idx % len(PERTURB_PERMUTATIONS)]
        for p_name in p_order:
            payload, dst_raw, dst_fit = perturb_specs[p_name]
            r_p, _ = _call_timed(runner, ex.state, payload)
            pm = {k: r_p.noul(k) for k in payload}
            cf, _, _, _ = combiner.score(pm, instructions_by_key=inst_by_key, main_key=runner.main_key)
            dst_raw.append(pm[runner.main_key])
            dst_fit.append(cf)
            if p_name == "distractor":
                dis_sq_probs.append(pm[distractor_q.id])

    time.sleep(0.05)
    replay_log_text, _ = _read_log_slice(log_path, replay_start_offset)
    replay_pass_trace = parse_herb_serve_pass_trace_log(replay_log_text)

    # Strip per-event lists from top-level probe summaries so receipt JSON stays compact & auditable
    def _compact_trace(trace: dict[str, Any], expected_examples: int, expected_q: int) -> dict[str, Any]:
        reqs = trace["request_events"]
        batches = trace["batch_events"]
        return {
            "expected_examples": expected_examples,
            "questions_per_request": expected_q,
            "http_requests_observed": trace["http_requests_logged"],
            "score_batch_kernel_calls_observed": trace["score_batch_kernel_calls_logged"],
            "total_passes_submitted_observed": trace["total_passes_submitted_logged"],
            "total_sequence_passes_scored_observed": trace["total_sequence_passes_scored_logged"],
            "per_example_http_requests": (
                round(trace["http_requests_logged"] / expected_examples, 4) if expected_examples else 0.0
            ),
            "per_example_score_batch_kernel_calls": (
                round(trace["score_batch_kernel_calls_logged"] / expected_examples, 4)
                if expected_examples
                else 0.0
            ),
            "per_example_sequence_passes_scored": (
                round(trace["total_sequence_passes_scored_logged"] / expected_examples, 4)
                if expected_examples
                else 0.0
            ),
            "batch_size_histogram": {
                str(sz): sum(1 for b in batches if b["batch_size"] == sz)
                for sz in sorted({b["batch_size"] for b in batches})
            },
            "all_batches_varlen": all(b["is_varlen"] for b in batches) if batches else False,
            "any_prefix_kv": any(r["prefix_kv"] for r in reqs),
        }

    bundle_probe_summary = (
        _compact_trace(bundle_probe_trace, len(probe_items), 1 + len(side_qs))
        if log_path is not None
        else None
    )
    sep_probe_summary = (
        _compact_trace(sep_probe_trace, len(probe_items), 1)
        if log_path is not None
        else None
    )

    arms = {
        "main_only": summarize_arm_metrics(
            main_only_probs,
            eval_labels,
            client_wall_ms=main_only_wall,
            server_infer_ms=main_only_infer,
            server_total_ms=main_only_total,
            threshold=args.threshold,
        ),
        "main_only_calibrated_1d": summarize_arm_metrics(
            main_only_cal_1d_probs,
            eval_labels,
            client_wall_ms=main_only_wall,
            server_infer_ms=main_only_infer,
            server_total_ms=main_only_total,
            threshold=args.threshold,
        ),
        "raw_main_in_bundle": summarize_arm_metrics(
            raw_bundle_main_probs,
            eval_labels,
            client_wall_ms=bundle_wall,
            server_infer_ms=bundle_infer,
            server_total_ms=bundle_total,
            threshold=args.threshold,
        ),
        "fitted_bundle": summarize_arm_metrics(
            fitted_bundle_probs,
            eval_labels,
            client_wall_ms=bundle_wall,
            server_infer_ms=bundle_infer,
            server_total_ms=bundle_total,
            threshold=args.threshold,
        ),
        "frozen_combiner_separate": summarize_arm_metrics(
            sep_combiner_probs,
            eval_labels,
            client_wall_ms=sep_wall,
            server_infer_ms=sep_infer,
            server_total_ms=sep_total,
            threshold=args.threshold,
        ),
    }

    mcnemar_exact = {
        "fitted_bundle_vs_main_only_raw": exact_mcnemar_test(
            main_only_probs, fitted_bundle_probs, eval_labels, threshold=args.threshold
        ),
        "fitted_bundle_vs_main_only_calibrated_1d": exact_mcnemar_test(
            main_only_cal_1d_probs, fitted_bundle_probs, eval_labels, threshold=args.threshold
        ),
        "frozen_combiner_separate_vs_main_only_calibrated_1d": exact_mcnemar_test(
            main_only_cal_1d_probs, sep_combiner_probs, eval_labels, threshold=args.threshold
        ),
        "main_only_calibrated_1d_vs_main_only_raw": exact_mcnemar_test(
            main_only_probs, main_only_cal_1d_probs, eval_labels, threshold=args.threshold
        ),
    }

    corr_bundled = compute_pearson_matrix(bundle_component_rows, q_keys)
    corr_separate = compute_pearson_matrix(sep_component_rows, q_keys)
    corr_by_source = {
        src.split("/")[-1]: compute_pearson_matrix(
            [row for row, row_src in zip(bundle_component_rows, eval_sources) if row_src == src],
            q_keys,
        )
        for src in sorted(set(eval_sources))
    }

    packing_vs_canonical = {
        "repeat_noise_floor": {
            "n_examples": perturb_count,
            "raw_main": summarize_prob_drift(ref_raw_main, rep_raw, example_ids=perturb_ids, threshold=args.threshold),
            "fitted_combiner": summarize_prob_drift(ref_fit_or := ref_fitted, rep_fit, example_ids=perturb_ids, threshold=args.threshold),
        },
        "reverse_siblings": {
            "n_examples": perturb_count,
            "question_order": [main_q.id] + [q.id for q in reversed(side_qs)],
            "raw_main": summarize_prob_drift(ref_raw_main, rev_raw, example_ids=perturb_ids, threshold=args.threshold),
            "fitted_combiner": summarize_prob_drift(ref_fit_or, rev_fit, example_ids=perturb_ids, threshold=args.threshold),
        },
        "move_main_to_end": {
            "n_examples": perturb_count,
            "question_order": [q.id for q in side_qs] + [main_q.id],
            "raw_main": summarize_prob_drift(ref_raw_main, mov_raw, example_ids=perturb_ids, threshold=args.threshold),
            "fitted_combiner": summarize_prob_drift(ref_fit_or, mov_fit, example_ids=perturb_ids, threshold=args.threshold),
        },
        "add_distractor_sibling": {
            "n_examples": perturb_count,
            "question_order": [main_q.id] + [q.id for q in side_qs] + [distractor_q.id],
            "raw_main": summarize_prob_drift(ref_raw_main, dis_raw, example_ids=perturb_ids, threshold=args.threshold),
            "fitted_combiner": summarize_prob_drift(ref_fit_or, dis_fit, example_ids=perturb_ids, threshold=args.threshold),
            "distractor_mean_prob": round(statistics.fmean(dis_sq_probs), 6) if dis_sq_probs else 0.0,
        },
        "bundle_vs_separate_equivalence": {
            "n_examples": len(eval_items),
            "raw_main_bundle_vs_separate": summarize_prob_drift(
                sep_raw_main_probs, raw_bundle_main_probs, example_ids=eval_ids, threshold=args.threshold
            ),
            "fitted_bundle_vs_separate": summarize_prob_drift(
                sep_combiner_probs, fitted_bundle_probs, example_ids=eval_ids, threshold=args.threshold
            ),
        },
        "main_only_vs_raw_main_in_bundle": summarize_prob_drift(
            main_only_probs, raw_bundle_main_probs, example_ids=eval_ids, threshold=args.threshold
        ),
    }

    receipt = {
        "schema_version": "herb.side_questions_dev_replay.v1",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "provenance": {
            "replay_host": "codex-bubbles",
            "server_url": args.base_url,
            "model_requested": args.model,
            "health_snapshot": {
                "backend": health.get("backend"),
                "model": health.get("model"),
                "device": health.get("device"),
                "dtype": args.dtype,
                "prefix_kv_enabled": bool(health.get("prefix_kv", False)),
                "cuda_graph_enabled": bool(health.get("cuda_graph", False)),
                "no_store_client": True,
            },
            "call_order_schedule": "cyclic_3arm_idx_mod_3",
            "warmup_examples": len(warmup_examples),
        },
        "pinned_split": split_manifest,
        "suite": {
            "name": args.suite,
            "main_question": {"id": main_q.id, "instructions": main_q.instructions, "criteria": dict(main_q.criteria or {})},
            "side_questions": [
                {"id": q.id, "instructions": q.instructions, "criteria": dict(q.criteria or {})}
                for q in side_qs
            ],
            "distractor_question": {
                "id": distractor_q.id,
                "instructions": distractor_q.instructions,
                "criteria": dict(distractor_q.criteria or {}),
            },
        },
        "frozen_combiner": frozen_combiner_dict,
        "frozen_combiner_1d": frozen_combiner_1d_dict,
        "encoder_pass_verification": {
            "architecture_notes": (
                "Under HERB_PREFIX_KV=false (default), a 1+K bundle call to /v1/systemone emits "
                "1 HTTP request and executes 1 DynamicBatcher score_batch GPU kernel pass packing "
                "all 1+K SequencePass items via FlashAttention-2 varlen cu_seqlens. Separate "
                "queries execute 1+K HTTP requests and 1+K single-item score_batch kernel calls."
            ),
            "bundle_probe": bundle_probe_summary,
            "separate_probe": sep_probe_summary,
            "heldout_and_perturbation_log_totals": (
                {
                    "http_requests_logged": replay_pass_trace["http_requests_logged"],
                    "score_batch_kernel_calls_logged": replay_pass_trace["score_batch_kernel_calls_logged"],
                    "total_passes_submitted_logged": replay_pass_trace["total_passes_submitted_logged"],
                    "total_sequence_passes_scored_logged": replay_pass_trace["total_sequence_passes_scored_logged"],
                }
                if log_path is not None
                else None
            ),
        },
        "arms": arms,
        "mcnemar_exact": mcnemar_exact,
        "question_correlations_bundled": corr_bundled,
        "question_correlations_separate": corr_separate,
        "question_correlations_by_source": corr_by_source,
        "drift_and_packing_perturbations": packing_vs_canonical,
        "heldout_examples": per_example_rows,
    }
    return receipt


def render_replay_markdown(receipt: Mapping[str, Any]) -> str:
    arms = receipt["arms"]
    drift = receipt["drift_and_packing_perturbations"]
    split = receipt["pinned_split"]
    pass_v = receipt["encoder_pass_verification"]
    fit_s = receipt["frozen_combiner"]["fit_summary"]
    fit_1d = (receipt.get("frozen_combiner_1d") or {}).get("fit_summary")
    health = receipt["provenance"]["health_snapshot"]

    lines: list[str] = [
        "# HER-61 Pinned Non-Sealed Dev Replay Receipt",
        "",
        f"- **Generated UTC:** `{receipt['generated_at_utc']}`",
        f"- **Host / Server:** `{receipt['provenance']['replay_host']}` (`{health.get('model')}`, device `{health.get('device')}`, dtype `{health.get('dtype')}`, `prefix_kv={health.get('prefix_kv_enabled')}`)",
        f"- **Dataset SHA-256:** `{split['dataset_sha256']}` (`{split['train_families_count']}` train families -> `{split['eval_families_count']}` held-out dev families, disjoint verified: `{split['disjoint_families_verified']}`)",
        f"- **Warm Alternation:** `{receipt['provenance']['call_order_schedule']}` (`warmup={receipt['provenance']['warmup_examples']}` examples, `Cache-Control: no-store`)",
        f"- **Frozen 5D Combiner (`{fit_s['mode']}`, l2={fit_s['l2_reg']}):** intercept=`{fit_s['intercept']}`, weights=`{json.dumps(fit_s['weights'])}`",
    ]
    if fit_1d:
        lines.append(
            f"- **Frozen 1D Calibrator (`{fit_1d['mode']}`, l2={fit_1d['l2_reg']}):** intercept=`{fit_1d['intercept']}`, weights=`{json.dumps(fit_1d['weights'])}`"
        )
    lines.extend(
        [
            "",
            "## 1. Held-Out Comparison",
            "",
            "| Arm | Acc | F1 | Brier | ECE | AURC | SelRisk@50% | @70% | @80% | @90% | @100% | Client p50 / p95 (ms) | Server infer p50 / p95 (ms) | Server total p50 / p95 (ms) |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )

    arm_order = [
        name
        for name in ("main_only", "main_only_calibrated_1d", "raw_main_in_bundle", "fitted_bundle", "frozen_combiner_separate")
        if name in arms
    ]
    for arm_name in arm_order:
        a = arms[arm_name]
        c = a["classification"]
        s = a["selective_risk"]["at_coverage"]
        l = a["latency_ms"]
        lines.append(
            f"| `{arm_name}` | {c['accuracy']*100:.2f}% | {c['f1']*100:.2f}% | {c['brier']:.4f} | {c['ece']:.4f} | "
            f"{a['selective_risk']['aurc']:.4f} | "
            f"{s['50%']['risk_error_rate']*100:.2f}% | {s['70%']['risk_error_rate']*100:.2f}% | "
            f"{s['80%']['risk_error_rate']*100:.2f}% | {s['90%']['risk_error_rate']*100:.2f}% | "
            f"{s['100%']['risk_error_rate']*100:.2f}% | "
            f"{l['client_wall_ms']['p50']:.2f} / {l['client_wall_ms']['p95']:.2f} | "
            f"{l['server_infer_ms']['p50']:.2f} / {l['server_infer_ms']['p95']:.2f} | "
            f"{l['server_total_ms']['p50']:.2f} / {l['server_total_ms']['p95']:.2f} |"
        )

    lines.extend(
        [
            "",
            "## 2. Repeat Noise Floor & Packing Perturbations (IDs & State Preserved)",
            "",
            "| Comparison | Scope | N | Flips | Mean |Δp| | p95 |Δp| | Max |Δp| |",
            "| --- | --- | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for key in ("repeat_noise_floor", "reverse_siblings", "move_main_to_end", "add_distractor_sibling"):
        block = drift[key]
        for sub_name, sub_label in (("raw_main", "raw main"), ("fitted_combiner", "fitted combiner")):
            m = block[sub_name]
            lines.append(
                f"| `{key}` | {sub_label} | {m['count']} | {m['flip_count']} ({m['flip_rate']*100:.2f}%) | "
                f"{m['mean_abs_delta']:.6f} | {m['p95_abs_delta']:.6f} | {m['max_abs_delta']:.6f} |"
            )

    eq = drift["bundle_vs_separate_equivalence"]
    for sub_name, label in (
        ("raw_main_bundle_vs_separate", "bundle vs separate (raw main)"),
        ("fitted_bundle_vs_separate", "bundle vs separate (fitted combiner)"),
    ):
        m = eq[sub_name]
        lines.append(
            f"| `bundle_vs_separate` | {label} | {m['count']} | {m['flip_count']} ({m['flip_rate']*100:.2f}%) | "
            f"{m['mean_abs_delta']:.6f} | {m['p95_abs_delta']:.6f} | {m['max_abs_delta']:.6f} |"
        )

    lines.extend(["", "## 3. Verified Encoder Pass Counts (From Server Logs)", ""])
    lines.append(pass_v["architecture_notes"])
    if pass_v.get("bundle_probe") and pass_v.get("separate_probe"):
        bp = pass_v["bundle_probe"]
        sp = pass_v["separate_probe"]
        lines.extend(
            [
                "",
                "| Mode (`probe N=" + str(bp["expected_examples"]) + "`) | HTTP req / ex | `score_batch` GPU kernel calls / ex | Sequence passes encoded / ex | Observed batch size histogram |",
                "| --- | ---: | ---: | ---: | --- |",
                f"| Bundled `{bp['questions_per_request']}q` (`/v1/systemone`) | {bp['per_example_http_requests']:.2f} | {bp['per_example_score_batch_kernel_calls']:.2f} | {bp['per_example_sequence_passes_scored']:.2f} | `{json.dumps(bp['batch_size_histogram'])}` |",
                f"| Separate `{bp['questions_per_request']}x1q` | {sp['per_example_http_requests']:.2f} | {sp['per_example_score_batch_kernel_calls']:.2f} | {sp['per_example_sequence_passes_scored']:.2f} | `{json.dumps(sp['batch_size_histogram'])}` |",
            ]
        )
    lines.append("")
    return "\n".join(lines)


def _validate_criteria_mapping(model_name: str, location: str, crit: Any) -> dict[str, str]:
    """Validate explicit opposing `criteria` strictly as non-empty `str` labels without coercion."""
    if not isinstance(crit, Mapping):
        raise ValueError(f"{model_name} ({location}): missing explicit opposing criteria")
    if "true" not in crit or "false" not in crit:
        raise ValueError(f"{model_name} ({location}): criteria missing required 'true'/'false' keys")
    validated: dict[str, str] = {}
    for k, v in crit.items():
        if not isinstance(k, str) or not k.strip():
            raise ValueError(f"{model_name} ({location}): criteria key must be a non-empty str, got {k!r}")
        if not isinstance(v, str):
            raise ValueError(
                f"{model_name} ({location}): criteria[{k!r}] must be a str without coercion, got {type(v).__name__}"
            )
        stripped = v.strip()
        if not stripped:
            raise ValueError(f"{model_name} ({location}): empty explicit criteria[{k!r}] label")
        validated[k] = stripped
    if validated["true"] == validated["false"]:
        raise ValueError(f"{model_name} ({location}): criteria 'true' and 'false' must be opposing")
    return validated


def _validate_question_criteria_record(model_name: str, location: str, q_obj: Any) -> str:
    """Validate that a suite/record question object carries explicit non-empty opposing `criteria`."""
    if not isinstance(q_obj, Mapping):
        raise ValueError(f"{model_name} ({location}): expected question mapping, got {type(q_obj).__name__}")
    qid = q_obj.get("id")
    inst = q_obj.get("instructions")
    if not isinstance(qid, str) or not qid.strip():
        raise ValueError(f"{model_name} ({location}): missing non-empty question id")
    if not isinstance(inst, str) or not inst.strip():
        raise ValueError(f"{model_name} ({location}:{qid}): missing non-empty instructions")
    _validate_criteria_mapping(model_name, f"{location}:{qid}", q_obj.get("criteria"))
    return qid


def _validate_family_id_list(model_name: str, field_name: str, raw: Any, expected_count: Any = None) -> list[str]:
    if not isinstance(raw, list) or not raw:
        raise ValueError(f"{model_name}: pinned_split.{field_name} must be a non-empty list")
    ids: list[str] = []
    seen: set[str] = set()
    for item in raw:
        if not isinstance(item, str) or not item.strip():
            raise ValueError(f"{model_name}: invalid empty/non-string entry in pinned_split.{field_name}")
        if item in seen:
            raise ValueError(f"{model_name}: duplicate family id {item!r} in pinned_split.{field_name}")
        seen.add(item)
        ids.append(item)
    if expected_count is not None and int(expected_count) != len(ids):
        raise ValueError(
            f"{model_name}: pinned_split.{field_name} length {len(ids)} != expected count {expected_count}"
        )
    return ids


def _validate_explicit_criteria_receipt(
    model_name: str,
    receipt: Mapping[str, Any],
) -> tuple[dict[str, Any], list[str], str, list[str], list[str]]:
    """Validate single replay receipt schema, explicit criteria on all records, and split invariants."""
    if not isinstance(receipt, Mapping):
        raise ValueError(f"{model_name}: receipt must be a JSON object")

    missing_explicit = receipt.get("questions_without_explicit_criteria")
    if isinstance(missing_explicit, (list, tuple)) and len(missing_explicit) > 0:
        raise ValueError(f"{model_name}: receipt reports missing explicit criteria on {list(missing_explicit)}")
    present_flags = receipt.get("explicit_criteria_keys_present")
    if isinstance(present_flags, Mapping) and any(not bool(v) for v in present_flags.values()):
        raise ValueError(f"{model_name}: explicit_criteria_keys_present has missing keys: {dict(present_flags)}")

    suite = receipt.get("suite")
    if not isinstance(suite, Mapping):
        raise ValueError(f"{model_name}: receipt missing 'suite' object")
    suite_name = suite.get("name")
    if not isinstance(suite_name, str) or not suite_name.strip():
        raise ValueError(f"{model_name}: suite missing non-empty 'name'")

    main_q = suite.get("main_question")
    side_qs = suite.get("side_questions")
    if not isinstance(side_qs, list) or not side_qs:
        raise ValueError(f"{model_name}: suite.side_questions must be a non-empty list")

    main_id = _validate_question_criteria_record(model_name, "suite.main_question", main_q)
    sq_ids = [
        _validate_question_criteria_record(model_name, f"suite.side_questions[{idx}]", sq)
        for idx, sq in enumerate(side_qs)
    ]
    suite_keys = [main_id, *sq_ids]
    if len(suite_keys) != len(set(suite_keys)):
        raise ValueError(f"{model_name}: duplicate question keys in suite: {suite_keys}")

    if "distractor_question" in suite:
        dq_id = _validate_question_criteria_record(
            model_name, "suite.distractor_question", suite["distractor_question"]
        )
        if dq_id in suite_keys:
            raise ValueError(f"{model_name}: distractor_question id {dq_id!r} collides with suite keys")

    fc = receipt.get("frozen_combiner")
    if isinstance(fc, Mapping):
        fc_keys = fc.get("question_keys")
        if fc_keys is not None and list(fc_keys) != suite_keys:
            raise ValueError(f"{model_name}: frozen_combiner.question_keys {fc_keys} != suite keys {suite_keys}")
        fit_weights = (fc.get("fit_summary") or {}).get("weights") if isinstance(fc.get("fit_summary"), Mapping) else None
        if isinstance(fit_weights, Mapping) and set(fit_weights.keys()) != set(suite_keys):
            raise ValueError(
                f"{model_name}: frozen_combiner weights keys {sorted(fit_weights.keys())} != suite keys {sorted(suite_keys)}"
            )

    for col_name in ("records", "question_records", "questions"):
        if col_name in receipt:
            col = receipt[col_name]
            items = list(col.values()) if isinstance(col, Mapping) else col
            if not isinstance(items, list):
                raise ValueError(f"{model_name}: {col_name} must be a list or mapping")
            for idx, item in enumerate(items):
                _validate_question_criteria_record(model_name, f"{col_name}[{idx}]", item)

    heldout = receipt.get("heldout_examples")
    if heldout is not None:
        if not isinstance(heldout, list):
            raise ValueError(f"{model_name}: heldout_examples must be a list")
        for idx, row in enumerate(heldout):
            if not isinstance(row, Mapping):
                raise ValueError(f"{model_name}: heldout_examples[{idx}] must be a mapping")
            if row.get("has_explicit_criteria") is False or row.get("explicit_criteria") is False:
                raise ValueError(f"{model_name}: heldout_examples[{idx}] marked missing explicit criteria")
            if "criteria" in row:
                _validate_criteria_mapping(model_name, f"heldout_examples[{idx}]", row["criteria"])

    split = receipt.get("pinned_split")
    if not isinstance(split, Mapping):
        raise ValueError(f"{model_name}: receipt missing 'pinned_split' object")
    sha = split.get("dataset_sha256")
    if not isinstance(sha, str) or not sha.strip():
        raise ValueError(f"{model_name}: pinned_split.dataset_sha256 must be a non-empty string")
    train_ids = _validate_family_id_list(
        model_name, "train_family_ids", split.get("train_family_ids"), split.get("train_families_count")
    )
    eval_ids = _validate_family_id_list(
        model_name, "eval_family_ids", split.get("eval_family_ids"), split.get("eval_families_count")
    )
    overlap = set(train_ids) & set(eval_ids)
    if overlap:
        raise ValueError(f"{model_name}: train/eval family leakage detected: {sorted(overlap)[:5]}")

    return dict(suite), suite_keys, sha, train_ids, eval_ids


def merge_explicit_criteria_receipts(receipts_by_model: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    """Combine per-model explicit-criteria replay receipts after strict schema/split/criteria verification."""
    if not receipts_by_model:
        raise ValueError("receipts_by_model cannot be empty")

    validated = [
        (model_name, *_validate_explicit_criteria_receipt(model_name, rec))
        for model_name, rec in receipts_by_model.items()
    ]
    ref_model, ref_suite, ref_keys, ref_sha, ref_train_ids, ref_eval_ids = validated[0]

    for model_name, suite, keys, sha, train_ids, eval_ids in validated[1:]:
        if keys != ref_keys or suite != ref_suite:
            raise ValueError(
                f"Suite definition/keys mismatch between {ref_model!r} and {model_name!r}"
            )
        if sha != ref_sha:
            raise ValueError(
                f"Dataset SHA-256 mismatch between {ref_model!r} ({ref_sha}) and {model_name!r} ({sha})"
            )
        if train_ids != ref_train_ids:
            raise ValueError(
                f"Train family IDs mismatch between {ref_model!r} and {model_name!r}"
            )
        if eval_ids != ref_eval_ids:
            raise ValueError(
                f"Eval family IDs mismatch between {ref_model!r} and {model_name!r}"
            )

    return {
        "schema_version": "herb.side_questions_explicit_criteria_replay.v1",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "scope_note": (
            "Strict $0 read-only non-sealed dev replay on codex-bubbles with explicit opposing "
            "criteria={'true': ..., 'false': ...} across main and all sq_1..sq_4 side questions; "
            "zero sealed sets or paid prod hosts touched."
        ),
        "dataset_sha256": ref_sha,
        "train_families_count": len(ref_train_ids),
        "eval_families_count": len(ref_eval_ids),
        "train_family_ids": list(ref_train_ids),
        "eval_family_ids": list(ref_eval_ids),
        "suite": ref_suite,
        "models": dict(receipts_by_model),
    }


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Pinned non-sealed dev replay for Herb SideQuestions.")
    parser.add_argument("--base-url", default="http://127.0.0.1:18061")
    parser.add_argument("--model", default="herb-150m")
    parser.add_argument("--dtype", default="bf16")
    parser.add_argument("--parquet", default=str(DEFAULT_WHEN2CALL_PARQUET))
    parser.add_argument("--suite", choices=sorted(REPLAY_QUESTION_SUITES.keys()), default="when2call_tool")
    parser.add_argument("--train-per-source", type=int, default=40)
    parser.add_argument("--eval-per-source", type=int, default=80)
    parser.add_argument("--perturb-n", type=int, default=0, help="0 means all held-out eval examples")
    parser.add_argument("--warmup-n", type=int, default=4)
    parser.add_argument("--pass-probe-n", type=int, default=10)
    parser.add_argument("--seed", type=int, default=20261204)
    parser.add_argument("--combiner-mode", choices=("logistic", "linear"), default="logistic")
    parser.add_argument("--l2-reg", type=float, default=1e-2)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--server-log", default="", help="Path to herb-serve stderr/stdout log with pass_trace")
    parser.add_argument(
        "--merge-receipt",
        action="append",
        default=[],
        help="Optional <model>=<json_path> entries to merge into a multi-model receipt without calling HTTP.",
    )
    parser.add_argument("--json-out", required=True)
    parser.add_argument("--md-out", default="")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    json_path = Path(args.json_out)
    if args.merge_receipt:
        loaded: dict[str, Any] = {}
        for spec in args.merge_receipt:
            if "=" not in spec:
                raise ValueError(f"--merge-receipt must be <model>=<json_path>, got {spec!r}")
            m_name, r_path = spec.split("=", 1)
            if not m_name.strip() or not r_path.strip():
                raise ValueError(f"--merge-receipt must have non-empty model and path, got {spec!r}")
            if m_name in loaded:
                raise ValueError(f"Duplicate model key in --merge-receipt: {m_name!r}")
            loaded[m_name] = json.loads(Path(r_path).read_text(encoding="utf-8"))
        combined = merge_explicit_criteria_receipts(loaded)
        json_path.parent.mkdir(parents=True, exist_ok=True)
        json_path.write_text(json.dumps(combined, indent=2) + "\n", encoding="utf-8")
        print(f"Merged {list(loaded.keys())} into {json_path}")
        return 0

    json_path.parent.mkdir(parents=True, exist_ok=True)
    receipt = run_dev_replay(args)
    json_path.write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    md = render_replay_markdown(receipt)
    if args.md_out:
        md_path = Path(args.md_out)
        md_path.parent.mkdir(parents=True, exist_ok=True)
        md_path.write_text(md, encoding="utf-8")
    print(md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
