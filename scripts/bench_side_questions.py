#!/usr/bin/env python3
"""Reproducible SideQuestions Benchmark Harness (`1q baseline` vs `1+Kq SideQuestions`).

Measures accuracy, F1, Brier, ECE, p50/p95 latency overhead (% vs 1q), token usage,
and transparent GPU $/1k cost estimates against any `/v1/systemone` HTTP endpoint
(or an optional offline `--mock-server` smoke mode).

Supports:
  - Custom JSONL datasets (`--input-jsonl`) including deceptive hotel reviews,
    Beemo / Ghostbuster AI-text detection splits, or generic binary `noul` splits.
  - Self-contained synthetic domain suites (`--preset deceptive_hotel | ai_detection | generic`).
  - Zero-leakage train/test separation for fitting `SideQuestionCombiner`.
"""

from __future__ import annotations

import argparse
import hashlib
import http.server
import json
import math
import os
import random
import statistics
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

REPO_ROOT = Path(__file__).resolve().parents[1]
SDK_DIR = REPO_ROOT / "deploy" / "enterprise_kit" / "sdk"
if str(SDK_DIR) not in sys.path:
    sys.path.insert(0, str(SDK_DIR))

from herb_side_questions import (  # noqa: E402
    HerbSideQuestionsRunner,
    SideQuestion,
    SideQuestionCombiner,
    coerce_side_question,
)
from herb_systemone import SystemOneClient  # noqa: E402

BUILTIN_QUESTION_SUITES: dict[str, dict[str, Any]] = {
    "deceptive_hotel": {
        "main": SideQuestion(
            id="main",
            instructions="Is this hotel review deceptive or fabricated rather than a genuine guest stay?",
            criteria={
                "true": "Review reads as fabricated, promotional, or lacking genuine experiential grounding.",
                "false": "Review reflects a genuine, specific guest stay experience.",
            },
        ),
        "side_questions": [
            SideQuestion(
                id="sq_1",
                instructions="Does the review focus heavily on people, travel companions, or emotional framing rather than room layout details?",
                criteria={
                    "true": "Review emphasizes interpersonal experience, family/friends, or emotional feelings instead of physical room structure.",
                    "false": "Review prioritizes physical room details or factual logistics over companion/emotional framing.",
                },
            ),
            SideQuestion(
                id="sq_2",
                instructions="Does the review lack concrete spatial details about the bathroom, furniture arrangement, or building layout?",
                criteria={
                    "true": "Concrete spatial details about the bathroom, furniture, or layout are absent or vague.",
                    "false": "Review provides concrete spatial details about the bathroom, furniture arrangement, or building layout.",
                },
            ),
            SideQuestion(
                id="sq_3",
                instructions="Are there exaggerated superlatives or promotional slogans uncommon in ordinary guest feedback?",
                criteria={
                    "true": "Text contains exaggerated superlatives or ad-like slogans atypical of ordinary guest feedback.",
                    "false": "Tone is measured and factual without exaggerated promotional slogans.",
                },
            ),
            SideQuestion(
                id="sq_4",
                instructions="Does the review mention the full formal hotel name repeatedly in an unnatural marketing style?",
                criteria={
                    "true": "Full formal hotel name is repeated in a branded, marketing-copy manner.",
                    "false": "Hotel is referenced casually or concisely without repetitive branded naming.",
                },
            ),
            SideQuestion(
                id="sq_5",
                instructions="Are specific sensory or logistical friction points (street noise, elevator wait, water pressure) absent?",
                criteria={
                    "true": "Specific minor sensory or logistical friction details (noise, wait times, fixtures) are absent.",
                    "false": "Review notes concrete sensory or logistical friction details from an actual stay.",
                },
            ),
            SideQuestion(
                id="sq_6",
                instructions="Does the text rely on generic praise adjectives ('wonderful', 'luxurious', 'unforgettable') without verifiable specifics?",
                criteria={
                    "true": "Praise relies on broad generic adjectives without verifiable stay specifics.",
                    "false": "Assertions are grounded in concrete, verifiable stay details rather than generic praise.",
                },
            ),
            SideQuestion(
                id="sq_7",
                instructions="Is first-person pronoun density ('I', 'my', 'we') unusually high compared to concrete object descriptions?",
                criteria={
                    "true": "First-person narrative pronouns dominate over concrete descriptions of room objects.",
                    "false": "Text focuses primarily on tangible room/property observations rather than self-referential narration.",
                },
            ),
            SideQuestion(
                id="sq_8",
                instructions="Does the timeline of arrival, check-in, stay, and departure feel implausibly brief or templated?",
                criteria={
                    "true": "Stay chronology reads like a rushed or generic template lacking lived day-to-day detail.",
                    "false": "Chronology includes realistic, specific timing or event details from the stay.",
                },
            ),
            SideQuestion(
                id="sq_9",
                instructions="Are price, neighborhood landmarks, or transit details completely omitted?",
                criteria={
                    "true": "Room rates, paid fees, local landmarks, and transit proximity details are all omitted.",
                    "false": "Review includes specific price, fee, neighborhood, or transit details.",
                },
            ),
            SideQuestion(
                id="sq_10",
                instructions="Would an experienced hospitality auditor flag this review as suspicious or paid copywriting?",
                criteria={
                    "true": "Review exhibits promotional hallmarks that a fraud auditor would flag as suspicious or paid.",
                    "false": "Review reads as an authentic firsthand guest account that would pass audit.",
                },
            ),
        ],
    },
    "ai_detection": {
        "main": SideQuestion(
            id="main",
            instructions="Was this passage primarily written or polished by an AI language model rather than an unassisted human?",
            criteria={
                "true": "Text exhibits synthetic uniformity, cliché transitions, or LLM-typical structure.",
                "false": "Text reads as authentic unassisted human writing with natural irregularity.",
            },
        ),
        "side_questions": [
            SideQuestion(
                id="sq_1",
                instructions="Are sentence lengths and clause structures unusually uniform with low rhythmic burstiness?",
                criteria={
                    "true": "Sentence cadence and syntactic length show artificial uniformity with low burstiness.",
                    "false": "Sentence lengths and structures vary organically with natural human rhythm.",
                },
            ),
            SideQuestion(
                id="sq_2",
                instructions="Does the passage rely on formulaic transitional phrases ('Furthermore', 'In conclusion', 'Moreover', 'It is worth noting')?",
                criteria={
                    "true": "Text uses formulaic LLM-style discourse markers ('Furthermore', 'Moreover', 'It is worth noting').",
                    "false": "Transitions are informal, implicit, or varied without formulaic essay signposts.",
                },
            ),
            SideQuestion(
                id="sq_3",
                instructions="Does the passage adopt an overly balanced, hedging tone that avoids sharp personal stances?",
                criteria={
                    "true": "Tone hedges in a diplomatic both-sides summary style without sharp personal commitment.",
                    "false": "Passage expresses direct, specific, or idiosyncratic viewpoints without diplomatic hedging.",
                },
            ),
            SideQuestion(
                id="sq_4",
                instructions="Are examples generic textbook archetypes rather than quirky, lived, or idiosyncratic particulars?",
                criteria={
                    "true": "Examples are generic textbook abstractions lacking specific lived details.",
                    "false": "Examples cite concrete, quirky, or personal lived particulars.",
                },
            ),
            SideQuestion(
                id="sq_5",
                instructions="Is punctuation and grammatical polish suspiciously spotless across complex clauses?",
                criteria={
                    "true": "Punctuation and formal grammar are uniformly spotless across every clause.",
                    "false": "Text shows casual fragments, minor quirks, or informal human punctuation.",
                },
            ),
            SideQuestion(
                id="sq_6",
                instructions="Does the conclusion restate earlier points using parallel three-part summary phrasing?",
                criteria={
                    "true": "Ending wraps up with neat, parallel multi-part summary rhetoric.",
                    "false": "Ending stops abruptly, informally, or without tidy parallel summary framing.",
                },
            ),
            SideQuestion(
                id="sq_7",
                instructions="Are rare domain idioms, colloquial fragments, or informal asides conspicuously absent?",
                criteria={
                    "true": "Colloquial fragments, slang, and unpolished informal asides are absent.",
                    "false": "Passage contains natural colloquialisms, conversational fragments, or informal asides.",
                },
            ),
            SideQuestion(
                id="sq_8",
                instructions="Does word choice favor high-frequency polished abstractions ('tapestry', 'testament', 'delve', 'landscape', 'underscore')?",
                criteria={
                    "true": "Vocabulary leans on polished AI cliché abstractions ('tapestry', 'delve', 'underscore', 'landscape').",
                    "false": "Vocabulary uses plain concrete words or natural domain-specific terms.",
                },
            ),
            SideQuestion(
                id="sq_9",
                instructions="Is emotional texture described from the outside rather than enacted through concrete detail?",
                criteria={
                    "true": "Attitude or emotion is summarized externally in abstract prose.",
                    "false": "Emotion or urgency is conveyed directly through concrete detail or voice.",
                },
            ),
            SideQuestion(
                id="sq_10",
                instructions="Are formatting or rhetorical cadence patterns typical of default instruction-tuned assistant prose?",
                criteria={
                    "true": "Rhetorical cadence matches default instruction-tuned assistant output.",
                    "false": "Rhetorical cadence reads like spontaneous unassisted human writing.",
                },
            ),
        ],
    },
    "generic": {
        "main": SideQuestion(
            id="main",
            instructions="Does the state satisfy the primary positive verification condition?",
            criteria={
                "true": "The primary verification condition holds true for the given state.",
                "false": "The primary verification condition does not hold for the given state.",
            },
        ),
        "side_questions": [
            SideQuestion(
                id=f"sq_{idx}",
                instructions=f"Verify supporting observable signal #{idx} in the state.",
                criteria={
                    "true": f"Supporting observable signal #{idx} is present and satisfied in the state.",
                    "false": f"Supporting observable signal #{idx} is absent or contradicted in the state.",
                },
            )
            for idx in range(1, 11)
        ],
    },
}


@dataclass(frozen=True)
class BenchmarkExample:
    example_id: str
    state: Any
    label: bool
    split: str  # "train" | "test"


def percentile(values: Sequence[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(float(v) for v in values)
    if len(ordered) == 1:
        return ordered[0]
    rank = (pct / 100.0) * (len(ordered) - 1)
    lo = int(math.floor(rank))
    hi = int(math.ceil(rank))
    if lo == hi:
        return ordered[lo]
    frac = rank - lo
    return ordered[lo] * (1.0 - frac) + ordered[hi] * frac


def _coerce_bool_label(raw: Any) -> bool:
    if isinstance(raw, bool):
        return raw
    if isinstance(raw, (int, float)):
        return float(raw) >= 0.5
    text = str(raw).strip().lower()
    if text in ("1", "true", "yes", "deceptive", "fake", "ai", "synthetic", "positive", "pos"):
        return True
    if text in ("0", "false", "no", "truthful", "genuine", "human", "negative", "neg"):
        return False
    raise ValueError(f"Cannot coerce label {raw!r} to boolean.")


def load_jsonl_dataset(
    path: Path,
    *,
    train_fraction: float = 0.4,
    seed: int = 20261203,
    limit: int | None = None,
) -> tuple[list[BenchmarkExample], list[BenchmarkExample]]:
    """Load JSONL records with deterministic train/test partitioning."""
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line_no, raw in enumerate(fh, start=1):
            cleaned = raw.strip()
            if not cleaned:
                continue
            obj = json.loads(cleaned)
            if not isinstance(obj, Mapping):
                raise ValueError(f"{path}:{line_no}: expected JSON object row")
            rows.append(dict(obj))
            if limit is not None and len(rows) >= limit:
                break

    if not rows:
        raise ValueError(f"No rows loaded from {path}")

    has_explicit_split = all(
        str(r.get("split") or "").strip().lower() in ("train", "dev", "cal", "test", "eval", "val")
        for r in rows
    )

    train_items: list[BenchmarkExample] = []
    test_items: list[BenchmarkExample] = []
    indices = list(range(len(rows)))
    if not has_explicit_split:
        rng = random.Random(seed)
        rng.shuffle(indices)

    split_cutoff = max(2, int(round(len(rows) * train_fraction))) if len(rows) >= 4 else max(1, len(rows) // 2)

    for order_idx, row_idx in enumerate(indices):
        row = rows[row_idx]
        ex_id = str(row.get("id") or row.get("example_id") or f"row_{row_idx}")
        if "state" in row:
            state = row["state"]
        elif "text" in row:
            state = {"text": str(row["text"])}
        elif "document" in row:
            state = {"document": str(row["document"])}
        elif "review" in row:
            state = {"review": str(row["review"])}
        else:
            raise ValueError(f"Row {ex_id} missing 'state'/'text'/'document'/'review' field.")

        label_key = next((k for k in ("label", "deceptive", "is_ai", "target", "y") if k in row), None)
        if label_key is None:
            raise ValueError(f"Row {ex_id} missing boolean label field ('label'/'deceptive'/'is_ai').")
        label = _coerce_bool_label(row[label_key])

        if has_explicit_split:
            raw_split = str(row["split"]).strip().lower()
            is_train = raw_split in ("train", "dev", "cal")
        else:
            is_train = order_idx < split_cutoff

        ex = BenchmarkExample(
            example_id=ex_id,
            state=state,
            label=label,
            split="train" if is_train else "test",
        )
        if is_train:
            train_items.append(ex)
        else:
            test_items.append(ex)

    if not train_items or not test_items:
        raise ValueError(f"Dataset must have both train ({len(train_items)}) and test ({len(test_items)}) splits.")
    return train_items, test_items


def build_synthetic_dataset(
    preset: str,
    *,
    num_train: int = 24,
    num_test: int = 36,
    seed: int = 20261203,
) -> tuple[list[BenchmarkExample], list[BenchmarkExample]]:
    """Build deterministic domain-realistic synthetic examples for local/CI benchmark validation."""
    rng = random.Random(seed)
    all_items: list[BenchmarkExample] = []
    total = num_train + num_test

    hotel_pos_phrases = [
        "unforgettable luxury stay at Grand Harbor Suite Hotel",
        "amazing weekend with my family and closest friends",
        "I truly felt like royalty from arrival to departure",
        "absolutely breathtakingly flawless comfort in every way",
    ]
    hotel_neg_phrases = [
        "Room 412 faced the alley above the service dumpster; faucet leaked slightly",
        "Bathroom tile near the tub was newly caulked, two outlets beside desk",
        "Paid $189/night plus $24 parking; 4-minute walk to Red Line station",
        "Elevator B rattled on floors 3 to 5, though breakfast started promptly at 6:30",
    ]
    ai_pos_phrases = [
        "Furthermore, it is worth noting that this multifaceted tapestry underscores innovation.",
        "Moreover, a balanced perspective highlights both opportunities and challenges.",
        "In conclusion, stakeholders must delve into sustainable frameworks moving forward.",
    ]
    ai_neg_phrases = [
        "My bike chain snapped on 4th St right before rain hit — ended up late again.",
        "Honestly, we tossed half the spreadsheet after realizing Q1 invoices didn't reconcile.",
        "Wait why did the coffee maker beep twice? Anyway, here's the quick breakdown:",
    ]

    for i in range(total):
        is_pos = (i % 2 == 1)
        split = "train" if i < num_train else "test"
        ambiguous = (i % 5 == 0)
        if preset == "deceptive_hotel":
            phrase = rng.choice(hotel_pos_phrases if is_pos else hotel_neg_phrases)
            tag = "[cues: promo_superlatives high_first_person no_layout]" if is_pos else "[cues: room_layout_details transit_price]"
            if ambiguous:
                phrase += " (short stay)"
            state = {"review": f"{phrase}. {tag}"}
        elif preset == "ai_detection":
            phrase = rng.choice(ai_pos_phrases if is_pos else ai_neg_phrases)
            tag = "[cues: uniform_cadence transition_cliche balanced_hedge]" if is_pos else "[cues: colloquial_aside uneven_rhythm concrete_typo]"
            state = {"document": f"{phrase} {tag}"}
        else:
            state = {
                "signal": "positive_multi_cue" if is_pos else "negative_multi_cue",
                "noise": "ambiguous_main" if ambiguous else "clear_main",
                "seed_idx": i,
            }
        all_items.append(
            BenchmarkExample(
                example_id=f"{preset}_{i:04d}",
                state=state,
                label=is_pos,
                split=split,
            )
        )
    return [x for x in all_items if x.split == "train"], [x for x in all_items if x.split == "test"]


def load_question_suite(
    preset: str,
    side_questions_json: Path | None = None,
) -> tuple[SideQuestion, list[SideQuestion]]:
    if side_questions_json is not None:
        raw = json.loads(side_questions_json.read_text(encoding="utf-8"))
        if isinstance(raw, Mapping):
            main_q = coerce_side_question(raw["main"], default_id="main")
            sqs = [
                coerce_side_question(sq, default_id=f"sq_{i}")
                for i, sq in enumerate(raw.get("side_questions") or [], start=1)
            ]
            return main_q, sqs
        raise ValueError(f"Expected JSON object with 'main' and 'side_questions' in {side_questions_json}")

    suite = BUILTIN_QUESTION_SUITES.get(preset) or BUILTIN_QUESTION_SUITES["generic"]
    return suite["main"], list(suite["side_questions"])


def compute_binary_classification_metrics(
    probs: Sequence[float],
    labels: Sequence[bool],
    *,
    threshold: float = 0.5,
    ece_bins: int = 10,
) -> dict[str, float]:
    n = len(labels)
    if n == 0:
        return {"accuracy": 0.0, "f1": 0.0, "brier": 0.0, "ece": 0.0}

    tp = fp = fn = tn = 0
    brier_sum = 0.0
    bin_counts = [0] * ece_bins
    bin_conf = [0.0] * ece_bins
    bin_acc = [0.0] * ece_bins

    for p_raw, y_bool in zip(probs, labels):
        p = min(1.0, max(0.0, float(p_raw)))
        y = 1.0 if y_bool else 0.0
        pred = p >= threshold
        if pred and y_bool:
            tp += 1
        elif pred and not y_bool:
            fp += 1
        elif not pred and y_bool:
            fn += 1
        else:
            tn += 1
        brier_sum += (p - y) ** 2

        pred_conf = p if pred else (1.0 - p)
        pred_correct = 1.0 if (pred == y_bool) else 0.0
        b_idx = min(ece_bins - 1, int(pred_conf * ece_bins))
        bin_counts[b_idx] += 1
        bin_conf[b_idx] += pred_conf
        bin_acc[b_idx] += pred_correct

    acc = (tp + tn) / n
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    ece = sum(
        (bin_counts[b] / n) * abs((bin_acc[b] / bin_counts[b]) - (bin_conf[b] / bin_counts[b]))
        for b in range(ece_bins)
        if bin_counts[b] > 0
    )
    return {
        "accuracy": round(acc, 6),
        "f1": round(f1, 6),
        "brier": round(brier_sum / n, 6),
        "ece": round(ece, 6),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
    }


def estimate_cost_per_1k_usd(
    latency_ms: float,
    *,
    gpu_hourly_usd: float = 0.80,
    effective_concurrency: float = 1.0,
) -> float:
    """Estimate transparent GPU USD cost per 1,000 `/v1/systemone` calls from request latency."""
    eff_ms = max(0.05, float(latency_ms))
    rps = (1000.0 / eff_ms) * max(1.0, float(effective_concurrency))
    cost_per_call = (float(gpu_hourly_usd) / 3600.0) / rps
    return round(cost_per_call * 1000.0, 6)


def _start_builtin_mock_server() -> tuple[http.server.ThreadingHTTPServer, str]:
    """Spin up an in-process mock `/v1/systemone` server for offline benchmark smoke verification."""

    class _MockHandler(http.server.BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            return

        def do_POST(self) -> None:  # noqa: N802
            if self.path != "/v1/systemone":
                self.send_response(404)
                self.end_headers()
                return
            length = int(self.headers.get("Content-Length", "0"))
            req = json.loads(self.rfile.read(length).decode("utf-8"))
            state_str = json.dumps(req.get("state", ""), sort_keys=True)
            digest = hashlib.sha256(state_str.encode("utf-8")).digest()
            jitter = (digest[0] / 255.0 - 0.5) * 0.08

            is_pos = (
                "promo_superlatives" in state_str
                or "uniform_cadence" in state_str
                or "positive_multi_cue" in state_str
            )
            noisy_main = "short stay" in state_str or "ambiguous_main" in state_str

            questions = req.get("questions") or {}
            answers: dict[str, Any] = {}
            for idx, (qid, _qspec) in enumerate(questions.items()):
                if qid == "main":
                    # Make `main` deliberately fallible on ambiguous examples so side questions help!
                    if noisy_main:
                        p = 0.34 if is_pos else 0.66
                    else:
                        p = 0.78 if is_pos else 0.22
                else:
                    # Informative side questions + occasional weaker/opposite correlation
                    q_hash = (digest[(idx + 1) % len(digest)] / 255.0 - 0.5) * 0.10
                    if idx in (2, 7):
                        p = 0.18 if is_pos else 0.82
                    else:
                        p = 0.84 if is_pos else 0.16
                    p += q_hash
                p = min(0.99, max(0.01, p + jitter * (0.5 if qid != "main" else 1.0)))
                answers[qid] = {"type": "noul", "noul": round(p, 6)}

            k = len(questions)
            infer_ms = 2.45 + 0.18 * max(0, k - 1)
            total_ms = infer_ms + 0.35
            body = json.dumps(
                {
                    "model": str(req.get("model") or "herb-150m"),
                    "answers": answers,
                    "usage": {"input_tokens": 96 + 8 * k},
                }
            ).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Server-Timing", f"infer;dur={infer_ms:.2f}, total;dur={total_ms:.2f}")
            self.send_header("X-Herb-Truncated", "false")
            self.end_headers()
            self.wfile.write(body)

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _MockHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    host, port = server.server_address
    return server, f"http://{host}:{port}"


def run_side_questions_benchmark(
    *,
    base_url: str,
    model: str = "herb-150m",
    api_key: str | None = None,
    preset: str = "deceptive_hotel",
    input_jsonl: Path | None = None,
    side_questions_json: Path | None = None,
    train_fraction: float = 0.4,
    num_train: int = 24,
    num_test: int = 36,
    limit: int | None = None,
    combiner_mode: str = "logistic",
    l2_reg: float = 1e-2,
    gpu_hourly_usd: float = 0.80,
    effective_concurrency: float = 1.0,
    warmup: int = 2,
    long_context: bool = False,
    no_store: bool = True,
    seed: int = 20261203,
) -> dict[str, Any]:
    """Execute paired `1q baseline` vs `1+Kq SideQuestions` evaluation on `/v1/systemone`."""
    main_q, side_qs = load_question_suite(preset, side_questions_json)
    if input_jsonl is not None:
        train_items, test_items = load_jsonl_dataset(
            input_jsonl,
            train_fraction=train_fraction,
            seed=seed,
            limit=limit,
        )
    else:
        train_items, test_items = build_synthetic_dataset(
            preset,
            num_train=num_train,
            num_test=num_test,
            seed=seed,
        )

    client = SystemOneClient(base_url=base_url, api_key=api_key, default_model=model, timeout_s=30.0)
    combiner = SideQuestionCombiner(mode=combiner_mode, l2_reg=l2_reg)
    runner = HerbSideQuestionsRunner(
        main_q,
        side_qs,
        client=client,
        model=model,
        combiner=combiner,
        no_store=no_store,
    )

    # Warmup (excluded from metrics)
    for ex in train_items[: max(0, warmup)]:
        runner.run_baseline_main_only(ex.state, long_context=long_context, no_store=no_store)
        runner.run(ex.state, long_context=long_context, no_store=no_store)

    # 1) Fit combiner strictly on train split (zero test leakage)
    fit_summary = runner.fit_combiner(
        [ex.state for ex in train_items],
        [ex.label for ex in train_items],
        mode=combiner_mode,
        l2_reg=l2_reg,
        long_context=long_context,
        no_store=no_store,
    )

    # 2) Evaluate paired held-out test split: Arm A (1q) vs Arm B (1+Kq SideQuestions)
    base_wall_ms: list[float] = []
    base_infer_ms: list[float] = []
    base_total_ms: list[float] = []
    base_probs: list[float] = []
    base_tokens: list[int] = []

    sq_wall_ms: list[float] = []
    sq_infer_ms: list[float] = []
    sq_total_ms: list[float] = []
    sq_combined_probs: list[float] = []
    sq_mean_probs: list[float] = []
    sq_raw_main_probs: list[float] = []
    sq_tokens: list[int] = []
    test_labels: list[bool] = [ex.label for ex in test_items]

    for ex in test_items:
        t0 = time.perf_counter()
        res_1q = runner.run_baseline_main_only(ex.state, long_context=long_context, no_store=no_store)
        wall_1q = (time.perf_counter() - t0) * 1000.0
        base_wall_ms.append(wall_1q)
        base_infer_ms.append(float(res_1q.infer_ms if res_1q.infer_ms is not None else wall_1q))
        base_total_ms.append(float(res_1q.total_ms if res_1q.total_ms is not None else wall_1q))
        base_probs.append(res_1q.noul(runner.main_key))
        base_tokens.append(int(res_1q.usage.get("input_tokens", 0)))

        t1 = time.perf_counter()
        res_sq = runner.run(ex.state, long_context=long_context, no_store=no_store)
        wall_sq = (time.perf_counter() - t1) * 1000.0
        sq_wall_ms.append(wall_sq)
        sq_infer_ms.append(float(res_sq.systemone.infer_ms if res_sq.systemone.infer_ms is not None else wall_sq))
        sq_total_ms.append(float(res_sq.systemone.total_ms if res_sq.systemone.total_ms is not None else wall_sq))
        sq_combined_probs.append(res_sq.probability)
        sq_raw_main_probs.append(res_sq.raw_main_probability)
        sq_mean_probs.append(statistics.fmean(res_sq.question_probabilities.values()))
        sq_tokens.append(int(res_sq.systemone.usage.get("input_tokens", 0)))

    base_metrics = compute_binary_classification_metrics(base_probs, test_labels)
    sq_combined_metrics = compute_binary_classification_metrics(sq_combined_probs, test_labels)
    sq_mean_metrics = compute_binary_classification_metrics(sq_mean_probs, test_labels)
    sq_raw_main_metrics = compute_binary_classification_metrics(sq_raw_main_probs, test_labels)

    def _latency_summary(wall: Sequence[float], infer: Sequence[float], total: Sequence[float], tokens: Sequence[int]) -> dict[str, Any]:
        p50_w = percentile(wall, 50.0)
        p95_w = percentile(wall, 95.0)
        p50_t = percentile(total, 50.0)
        p95_t = percentile(total, 95.0)
        p50_i = percentile(infer, 50.0)
        p95_i = percentile(infer, 95.0)
        mean_t = statistics.fmean(total) if total else 0.0
        return {
            "client_wall_p50_ms": round(p50_w, 3),
            "client_wall_p95_ms": round(p95_w, 3),
            "server_infer_p50_ms": round(p50_i, 3),
            "server_infer_p95_ms": round(p95_i, 3),
            "server_total_p50_ms": round(p50_t, 3),
            "server_total_p95_ms": round(p95_t, 3),
            "server_total_mean_ms": round(mean_t, 3),
            "mean_input_tokens": round(statistics.fmean(tokens), 2) if tokens else 0.0,
            "estimated_cost_per_1k_usd_p50": estimate_cost_per_1k_usd(
                p50_t, gpu_hourly_usd=gpu_hourly_usd, effective_concurrency=effective_concurrency
            ),
            "estimated_cost_per_1k_usd_mean": estimate_cost_per_1k_usd(
                mean_t, gpu_hourly_usd=gpu_hourly_usd, effective_concurrency=effective_concurrency
            ),
        }

    lat_1q = _latency_summary(base_wall_ms, base_infer_ms, base_total_ms, base_tokens)
    lat_sq = _latency_summary(sq_wall_ms, sq_infer_ms, sq_total_ms, sq_tokens)

    def _pct_overhead(new_v: float, base_v: float) -> float:
        return round(((new_v - base_v) / base_v) * 100.0, 2) if base_v > 0.0 else 0.0

    overhead = {
        "client_wall_p50_pct": _pct_overhead(lat_sq["client_wall_p50_ms"], lat_1q["client_wall_p50_ms"]),
        "client_wall_p95_pct": _pct_overhead(lat_sq["client_wall_p95_ms"], lat_1q["client_wall_p95_ms"]),
        "server_infer_p50_pct": _pct_overhead(lat_sq["server_infer_p50_ms"], lat_1q["server_infer_p50_ms"]),
        "server_infer_p95_pct": _pct_overhead(lat_sq["server_infer_p95_ms"], lat_1q["server_infer_p95_ms"]),
        "server_total_p50_pct": _pct_overhead(lat_sq["server_total_p50_ms"], lat_1q["server_total_p50_ms"]),
        "server_total_p95_pct": _pct_overhead(lat_sq["server_total_p95_ms"], lat_1q["server_total_p95_ms"]),
        "cost_per_1k_delta_usd": round(
            lat_sq["estimated_cost_per_1k_usd_p50"] - lat_1q["estimated_cost_per_1k_usd_p50"],
            6,
        ),
    }

    inst_map = {q.id: q.instructions for q in runner.all_questions()}
    ranked_weights = sorted(
        (
            {
                "key": k,
                "weight": round(float(w), 6),
                "abs_weight": round(abs(float(w)), 6),
                "instructions": inst_map.get(k, k),
            }
            for k, w in runner.combiner.weights.items()
        ),
        key=lambda row: row["abs_weight"],
        reverse=True,
    )

    return {
        "schema_version": "herb.side_questions_benchmark.v1",
        "config": {
            "base_url": base_url,
            "model": model,
            "preset": preset,
            "input_jsonl": str(input_jsonl) if input_jsonl is not None else None,
            "num_train": len(train_items),
            "num_test": len(test_items),
            "num_side_questions": len(side_qs),
            "total_questions_per_batch": 1 + len(side_qs),
            "combiner_mode": combiner_mode,
            "l2_reg": l2_reg,
            "no_store": no_store,
            "cost_assumptions": {
                "gpu_hourly_usd": gpu_hourly_usd,
                "effective_concurrency": effective_concurrency,
                "formula": "(gpu_hourly_usd / 3600) / ((1000 / latency_ms) * effective_concurrency) * 1000",
            },
        },
        "1q_baseline": {
            "metrics": base_metrics,
            "latency": lat_1q,
        },
        "side_questions": {
            "metrics_combined": sq_combined_metrics,
            "metrics_unweighted_mean": sq_mean_metrics,
            "metrics_raw_main_in_batch": sq_raw_main_metrics,
            "accuracy_lift_pp": round((sq_combined_metrics["accuracy"] - base_metrics["accuracy"]) * 100.0, 2),
            "f1_lift_pp": round((sq_combined_metrics["f1"] - base_metrics["f1"]) * 100.0, 2),
            "brier_delta": round(sq_combined_metrics["brier"] - base_metrics["brier"], 6),
            "latency": lat_sq,
        },
        "latency_overhead_pct": overhead,
        "combiner_fit": {
            "summary": fit_summary,
            "combiner": runner.combiner.to_dict(),
            "ranked_weights": ranked_weights,
        },
    }


def render_markdown_summary(report: Mapping[str, Any]) -> str:
    cfg = report["config"]
    b = report["1q_baseline"]
    sq = report["side_questions"]
    ov = report["latency_overhead_pct"]
    bm, bl = b["metrics"], b["latency"]
    sm, sl = sq["metrics_combined"], sq["latency"]

    lines = [
        f"## SideQuestions Benchmark (`1q baseline` vs `1+{cfg['num_side_questions']}q SideQuestions`)",
        f"- **Model / Endpoint:** `{cfg['model']}` @ `{cfg['base_url']}` (train={cfg['num_train']}, test={cfg['num_test']}, mode=`{cfg['combiner_mode']}`)",
        "",
        "| Arm | Acc | F1 | Brier | ECE | Client p50 | Client p95 | Server Total p50 | Est $/1k (p50) |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        (
            f"| `1q_baseline` | {bm['accuracy']*100:.2f}% | {bm['f1']:.4f} | {bm['brier']:.4f} | {bm['ece']:.4f} "
            f"| {bl['client_wall_p50_ms']:.2f} ms | {bl['client_wall_p95_ms']:.2f} ms "
            f"| {bl['server_total_p50_ms']:.2f} ms | ${bl['estimated_cost_per_1k_usd_p50']:.4f} |"
        ),
        (
            f"| `1+{cfg['num_side_questions']}q_side_questions` ({cfg['combiner_mode']}) "
            f"| {sm['accuracy']*100:.2f}% ({sq['accuracy_lift_pp']:+.2f} pp) | {sm['f1']:.4f} "
            f"| {sm['brier']:.4f} | {sm['ece']:.4f} "
            f"| {sl['client_wall_p50_ms']:.2f} ms ({ov['client_wall_p50_pct']:+.1f}%) "
            f"| {sl['client_wall_p95_ms']:.2f} ms ({ov['client_wall_p95_pct']:+.1f}%) "
            f"| {sl['server_total_p50_ms']:.2f} ms ({ov['server_total_p50_pct']:+.1f}%) "
            f"| ${sl['estimated_cost_per_1k_usd_p50']:.4f} |"
        ),
        "",
        "### Top Glass-Box Combiner Weights",
        "| Key | Signed Weight | Instruction |",
        "| :--- | ---: | :--- |",
    ]
    for w in report["combiner_fit"]["ranked_weights"][:6]:
        lines.append(f"| `{w['key']}` | {w['weight']:+.4f} | {w['instructions']} |")
    return "\n".join(lines)


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Benchmark `1q baseline` vs `1+Kq SideQuestions` on `/v1/systemone`.")
    p.add_argument("--base-url", default=os.environ.get("HERB_BASE_URL", "http://127.0.0.1:8000"))
    p.add_argument("--api-key", default=os.environ.get("HERB_API_KEY", ""))
    p.add_argument("--model", default="herb-150m")
    p.add_argument("--preset", choices=sorted(BUILTIN_QUESTION_SUITES.keys()), default="deceptive_hotel")
    p.add_argument("--input-jsonl", type=Path, default=None)
    p.add_argument("--side-questions-json", type=Path, default=None)
    p.add_argument("--train-fraction", type=float, default=0.4)
    p.add_argument("--num-train", type=int, default=24)
    p.add_argument("--num-test", type=int, default=36)
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--combiner-mode", choices=("logistic", "linear"), default="logistic")
    p.add_argument("--l2-reg", type=float, default=1e-2)
    p.add_argument("--gpu-hourly-usd", type=float, default=0.80)
    p.add_argument("--effective-concurrency", type=float, default=1.0)
    p.add_argument("--warmup", type=int, default=2)
    p.add_argument("--long-context", action="store_true")
    p.add_argument("--no-store", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--seed", type=int, default=20261203)
    p.add_argument("--mock-server", action="store_true", help="Run against an in-process localhost mock `/v1/systemone`.")
    p.add_argument("--output-json", type=Path, default=None)
    p.add_argument("--save-combiner", type=Path, default=None)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    mock_srv = None
    base_url = args.base_url
    try:
        if args.mock_server:
            mock_srv, base_url = _start_builtin_mock_server()
        report = run_side_questions_benchmark(
            base_url=base_url,
            model=args.model,
            api_key=args.api_key or None,
            preset=args.preset,
            input_jsonl=args.input_jsonl,
            side_questions_json=args.side_questions_json,
            train_fraction=args.train_fraction,
            num_train=args.num_train,
            num_test=args.num_test,
            limit=args.limit,
            combiner_mode=args.combiner_mode,
            l2_reg=args.l2_reg,
            gpu_hourly_usd=args.gpu_hourly_usd,
            effective_concurrency=args.effective_concurrency,
            warmup=args.warmup,
            long_context=args.long_context,
            no_store=args.no_store,
            seed=args.seed,
        )
    finally:
        if mock_srv is not None:
            mock_srv.shutdown()
            mock_srv.server_close()

    print(render_markdown_summary(report))
    if args.output_json is not None:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    if args.save_combiner is not None:
        args.save_combiner.parent.mkdir(parents=True, exist_ok=True)
        args.save_combiner.write_text(
            json.dumps(report["combiner_fit"]["combiner"], indent=2) + "\n",
            encoding="utf-8",
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
