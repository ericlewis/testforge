#!/usr/bin/env python3
"""GB10 Hardware, Logprob-KD Feasibility, and Teacher Quality Benchmark for Qwen4-35B-A3B.

Runs directly against a local llama.cpp OpenAI-compatible server on `codex-bliss`
(`127.0.0.1:8096`) and compares `Qwen4-35B-A3B` (`UD-Q4_K_XL` + `IQ4_NL` Engram + `mmproj-BF16`)
head-to-head against saved `herb-380m` and `herb-150m` per-row outputs on a stratified 200-row
`fixed-1k` (`DI 0.3`) slice, plus saved `herb-omni-v3` and `arm_2g_modulewise` baselines on 40
SHA-256-matched `realworld_multimodal_v2` VQA items (real image vs blank control).
"""

from __future__ import annotations

import argparse
import base64
import collections
import gzip
import hashlib
import io
import json
import math
import statistics
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence

DEFAULT_TARGET_DATASETS: tuple[str, ...] = (
    "MMLU-Pro",
    "GSM8K",
    "Home appliance simulator",
    "RouterBench",
    "When2Call MCQ",
    "BFCL",
)

# 13 diverse auxiliary benchmarks (x 4 rows each = 52 rows) -> 148 + 52 = 200 rows.
DEFAULT_AUX_DATASETS: tuple[str, ...] = (
    "MMLU",
    "GPQA Diamond",
    "ARC-Challenge",
    "ARC-Easy",
    "WinoGrande",
    "HellaSwag",
    "CLadder",
    "MuSR",
    "SimpleBench",
    "ANLI",
    "HoVer claim verification",
    "RAGTruth response-level hallucination",
    "Amazon ESCI",
)

OPTION_ALPHABET = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"


def post_chat_completion(
    base_url: str,
    payload: Mapping[str, Any],
    *,
    timeout: float = 180.0,
) -> tuple[float, dict[str, Any]]:
    """Send a JSON POST request to `/v1/chat/completions` and return `(wall_ms, body)`."""
    url = f"{base_url.rstrip('/')}/v1/chat/completions"
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    return (time.perf_counter() - t0) * 1000.0, data


def _http_get_json(url: str, timeout: float = 10.0) -> dict[str, Any]:
    with urllib.request.urlopen(url, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _evenly_spaced(items: Sequence[dict[str, Any]], k: int) -> list[dict[str, Any]]:
    ordered = sorted(items, key=lambda r: str(r["_evaluation"]["run_id"]))
    if k >= len(ordered):
        return list(ordered)
    if k <= 0:
        return []
    return [ordered[(i * len(ordered)) // k] for i in range(k)]


def select_stratified_fixed1k(
    rows: Sequence[dict[str, Any]],
    *,
    target_datasets: Sequence[str] = DEFAULT_TARGET_DATASETS,
    aux_datasets: Sequence[str] = DEFAULT_AUX_DATASETS,
    aux_per_dataset: int = 4,
    total_target: int = 200,
) -> list[dict[str, Any]]:
    """Select a deterministic stratified slice (`200` rows) from `fixed-1k`."""
    by_ds: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    for r in rows:
        by_ds[str(r["_evaluation"]["dataset"])].append(r)

    selected: list[dict[str, Any]] = []
    seen_rids: set[str] = set()

    for ds in target_datasets:
        for r in sorted(by_ds.get(ds, []), key=lambda x: str(x["_evaluation"]["run_id"])):
            rid = str(r["_evaluation"]["run_id"])
            if rid not in seen_rids:
                selected.append(r)
                seen_rids.add(rid)

    for ds in aux_datasets:
        for r in _evenly_spaced(by_ds.get(ds, []), aux_per_dataset):
            rid = str(r["_evaluation"]["run_id"])
            if rid not in seen_rids and len(selected) < total_target:
                selected.append(r)
                seen_rids.add(rid)

    if len(selected) < total_target:
        for ds in sorted(by_ds):
            for r in sorted(by_ds[ds], key=lambda x: str(x["_evaluation"]["run_id"])):
                rid = str(r["_evaluation"]["run_id"])
                if rid not in seen_rids:
                    selected.append(r)
                    seen_rids.add(rid)
                    if len(selected) >= total_target:
                        break
            if len(selected) >= total_target:
                break

    return selected[:total_target]


def format_state_text(state: Any) -> str:
    """Format a row's `state` cleanly while avoiding noise when empty."""
    if state is None or state == "" or state == {}:
        return ""
    if isinstance(state, str):
        return state.strip()
    return json.dumps(state, ensure_ascii=False, separators=(",", ":"))


def question_option_mapping(question_spec: Mapping[str, Any]) -> tuple[list[tuple[str, Any, str]], str]:
    """Map question `criteria` (`choice` or `noul`) onto single-token option letters `A..Z`.

    Returns `(items, kind)` where each item is `(letter, canonical_value, description)`.
    """
    qtype = str(question_spec.get("type", "choice")).strip().lower()
    criteria = question_spec.get("criteria") or {}
    items: list[tuple[str, Any, str]] = []
    if qtype == "noul":
        t_desc = str(criteria.get("true", "True — supported / condition holds"))
        f_desc = str(criteria.get("false", "False — unsupported / condition does not hold"))
        items.append(("A", True, f"TRUE: {t_desc}"))
        items.append(("B", False, f"FALSE: {f_desc}"))
        return items, "noul"

    keys = list(criteria.keys())
    if len(keys) > len(OPTION_ALPHABET):
        raise ValueError(f"Criteria length {len(keys)} exceeds {len(OPTION_ALPHABET)} single-letter options")
    for idx, k in enumerate(keys):
        items.append((OPTION_ALPHABET[idx], k, str(criteria[k])))
    return items, "choice"


def build_question_prompt(
    state_text: str,
    question_spec: Mapping[str, Any],
    option_items: Sequence[tuple[str, Any, str]],
    *,
    cot_mode: bool = False,
) -> list[dict[str, str]]:
    """Build OpenAI chat messages with shared `(system, state)` prefix for llama.cpp KV reuse."""
    letters = ", ".join(letter for letter, _, _ in option_items)
    if cot_mode:
        sys_msg = (
            "You are a precise reasoning evaluator. Solve the problem concisely in 2-5 short lines, "
            f"then end on a new line with exactly `FINAL: <LETTER>` choosing one of [{letters}]."
        )
    else:
        sys_msg = (
            "You are a precise decision evaluator. Reply with ONLY the single capital option letter "
            f"from [{letters}] with no punctuation or explanation."
        )

    q_inst = str(question_spec.get("instructions") or "").strip()
    opts_block = "\n".join(f"{letter}) {desc}" for letter, _, desc in option_items)
    suffix = (
        f"Question:\n{q_inst}\n\nOptions:\n{opts_block}\n\nShow concise steps, then `FINAL: <LETTER>`."
        if cot_mode
        else f"Question:\n{q_inst}\n\nOptions:\n{opts_block}\n\nAnswer:"
    )
    user_text = f"Context:\n{state_text}\n\n{suffix}" if state_text else suffix
    return [
        {"role": "system", "content": sys_msg},
        {"role": "user", "content": user_text},
    ]


def _logsumexp(xs: Sequence[float]) -> float:
    m = max(xs)
    return m + math.log(sum(math.exp(x - m) for x in xs))


def extract_logprob_distribution(
    completion_resp: Mapping[str, Any],
    option_items: Sequence[tuple[str, Any, str]],
    *,
    floor_logprob: float = -30.0,
) -> dict[str, Any]:
    """Extract calibrated probability distribution over valid option letters from `top_logprobs`."""
    choice_obj = (completion_resp.get("choices") or [{}])[0]
    msg = choice_obj.get("message") or {}
    raw_content = str(msg.get("content") or "")
    lp_content = (choice_obj.get("logprobs") or {}).get("content") or []

    letter_logprobs: dict[str, float] = {}
    raw_mass = 0.0
    if lp_content:
        # Take first non-whitespace token position if leading whitespace emitted, else position 0.
        top_list = lp_content[0].get("top_logprobs") or []
        for idx, step in enumerate(lp_content[:3]):
            if str(step.get("token") or "").strip():
                top_list = step.get("top_logprobs") or top_list
                break
        by_letter: dict[str, list[float]] = collections.defaultdict(list)
        valid_letters = {letter for letter, _, _ in option_items}
        for cand in top_list:
            tok_norm = str(cand.get("token") or "").strip()
            lp = float(cand.get("logprob", floor_logprob))
            if tok_norm in valid_letters:
                by_letter[tok_norm].append(lp)
                raw_mass += math.exp(lp)
        for letter, _, _ in option_items:
            letter_logprobs[letter] = _logsumexp(by_letter[letter]) if letter in by_letter else floor_logprob
    else:
        picked = parse_final_choice_letter(raw_content, [l for l, _, _ in option_items])
        for letter, _, _ in option_items:
            letter_logprobs[letter] = 0.0 if letter == picked else floor_logprob
        raw_mass = 1.0 if picked else 0.0

    lse = _logsumexp(list(letter_logprobs.values()))
    probs = {letter: math.exp(lp - lse) for letter, lp in letter_logprobs.items()}
    best_letter = max(probs, key=lambda k: (probs[k], -OPTION_ALPHABET.index(k) if k in OPTION_ALPHABET else 0))
    entropy = -sum(p * math.log(max(p, 1e-12)) for p in probs.values())
    canonical_probs = {canon: probs[letter] for letter, canon, _ in option_items}
    best_canon = next(canon for letter, canon, _ in option_items if letter == best_letter)
    return {
        "best_letter": best_letter,
        "best_canonical": best_canon,
        "probs_by_letter": probs,
        "probs_by_canonical": canonical_probs,
        "valid_raw_mass": round(min(1.0, raw_mass), 6),
        "entropy_nats": round(entropy, 6),
        "raw_content": raw_content,
        "reasoning_present": bool(msg.get("reasoning_content")) or ("<think>" in raw_content),
    }


def parse_final_choice_letter(text: str, valid_letters: Sequence[str]) -> str | None:
    """Parse `FINAL: X` or trailing option letter from a brief CoT completion."""
    valid_set = set(valid_letters)
    s = str(text or "").strip()
    for line in reversed(s.splitlines()):
        up = line.strip().upper()
        for prefix in ("FINAL:", "ANSWER:", "CHOICE:"):
            if prefix in up:
                tail = up.split(prefix, 1)[1].strip()
                for ch in tail:
                    if ch in valid_set:
                        return ch
    for ch in s.strip()[:8]:
        if ch.upper() in valid_set and (len(s.strip()) == 1 or not s.strip()[1:2].isalpha()):
            return ch.upper()
    for ch in reversed(s):
        if ch.upper() in valid_set:
            return ch.upper()
    return None


def _percentile(xs: Sequence[float], q: float) -> float:
    if not xs:
        return 0.0
    s = sorted(xs)
    idx = min(len(s) - 1, max(0, math.ceil(len(s) * q) - 1))
    return round(float(s[idx]), 2)


def bench_throughput(
    base_url: str,
    *,
    prompt_target_words: Sequence[int] = (320, 1400, 5600),
    iterations: int = 3,
    max_tokens: int = 128,
    post_fn: Callable[[str, Mapping[str, Any]], tuple[float, dict[str, Any]]] = post_chat_completion,
) -> dict[str, Any]:
    """Measure uncached prompt eval tok/s and generation tok/s across multiple context lengths."""
    # Warmup (excluded from stats)
    post_fn(
        base_url,
        {
            "model": "qwen4",
            "messages": [{"role": "user", "content": "Warmup token throughput check. Reply OK."}],
            "temperature": 0.0,
            "max_tokens": 8,
            "chat_template_kwargs": {"enable_thinking": False},
        },
    )
    profiles: list[dict[str, Any]] = []
    for words in prompt_target_words:
        runs: list[dict[str, Any]] = []
        for it in range(iterations):
            nonce = f"bench-{words}-{it}-{time.time_ns()}"
            body = " ".join(
                f"Nonce {nonce} row {i}: Qwen4 sparse MoE latency telemetry item value={(i * 17) % 97}."
                for i in range(max(8, words // 12))
            )
            wall_ms, resp = post_fn(
                base_url,
                {
                    "model": "qwen4",
                    "messages": [
                        {
                            "role": "user",
                            "content": f"{body}\n\nWrite a structured 110-word technical summary covering the key metrics.",
                        }
                    ],
                    "temperature": 0.7,
                    "top_p": 0.8,
                    "top_k": 20,
                    "max_tokens": max_tokens,
                    "cache_prompt": False,
                    "chat_template_kwargs": {"enable_thinking": False},
                },
            )
            tm = resp.get("timings") or {}
            msg = (resp.get("choices") or [{}])[0].get("message") or {}
            runs.append(
                {
                    "wall_ms": round(wall_ms, 2),
                    "prompt_n": int(tm.get("prompt_n", (resp.get("usage") or {}).get("prompt_tokens", 0))),
                    "predicted_n": int(tm.get("predicted_n", (resp.get("usage") or {}).get("completion_tokens", 0))),
                    "prompt_tok_s": round(float(tm.get("prompt_per_second", 0.0)), 2),
                    "gen_tok_s": round(float(tm.get("predicted_per_second", 0.0)), 2),
                    "reasoning_leaked": bool(msg.get("reasoning_content")),
                }
            )
        profiles.append(
            {
                "approx_words": words,
                "prompt_tokens_mean": round(statistics.mean(r["prompt_n"] for r in runs), 1),
                "gen_tokens_mean": round(statistics.mean(r["predicted_n"] for r in runs), 1),
                "prompt_tok_s_median": round(statistics.median(r["prompt_tok_s"] for r in runs), 2),
                "gen_tok_s_median": round(statistics.median(r["gen_tok_s"] for r in runs), 2),
                "wall_ms_median": round(statistics.median(r["wall_ms"] for r in runs), 2),
                "runs": runs,
            }
        )
    return {"max_tokens": max_tokens, "iterations": iterations, "profiles": profiles}


def _answer_from_prediction(row: Mapping[str, Any], pred_map: Mapping[str, Any], key: str) -> Any:
    q = row["questions"][key]
    ans = pred_map.get(key)
    if ans is None:
        return None
    if q.get("type") == "noul":
        if isinstance(ans, bool):
            return ans
        if isinstance(ans, Mapping):
            if "noul" in ans:
                return float(ans["noul"]) >= 0.5
            if "choice" in ans:
                return str(ans["choice"]).lower() == "true"
        return str(ans).lower() == "true"
    if isinstance(ans, Mapping):
        return ans.get("choice")
    return ans


def _router_quality_score(row: Mapping[str, Any], choice: Any, qname: str) -> tuple[bool, float, float]:
    """Match `decision_index.scoring.metrics.router_score` for RouterBench."""
    outcomes = (row.get("scoring") or {}).get("outcomes") or {}
    if choice not in outcomes:
        return False, 0.0, 0.0
    o = outcomes[choice]
    penalty = 0.0 if qname == "quality" else float((row.get("scoring") or {}).get("cost_penalty_per_usd", 10.0))
    util = float(o["quality"]) - penalty * float(o["cost_usd"])
    best = max(float(v["quality"]) - penalty * float(v["cost_usd"]) for v in outcomes.values())
    return math.isclose(util, best, abs_tol=1e-12), float(o["quality"]), util


def score_dataset_slice(
    rows: Sequence[Mapping[str, Any]],
    preds_by_rid: Mapping[str, Mapping[str, Any]],
) -> dict[str, Any]:
    """Compute per-dataset & overall scores across a `fixed-1k` slice identically for all models."""
    by_ds: dict[str, list[Mapping[str, Any]]] = collections.defaultdict(list)
    for r in rows:
        by_ds[str(r["_evaluation"]["dataset"])].append(r)

    per_dataset: dict[str, dict[str, Any]] = {}
    overall_row_scores: list[float] = []
    overall_field_hits: list[bool] = []

    for ds in sorted(by_ds):
        sub = by_ds[ds]
        row_scores: list[float] = []
        field_hits: list[bool] = []
        case_exact_hits: list[bool] = []
        router_qualities: list[float] = []
        router_cost_utils: list[float] = []
        sub_tracks: dict[str, list[bool]] = collections.defaultdict(list)

        for r in sub:
            rid = str(r["_evaluation"]["run_id"])
            pred_map = preds_by_rid.get(rid) or {}
            sc_type = (r.get("scoring") or {}).get("type")
            if sc_type == "routing_outcome":
                q_pred = _answer_from_prediction(r, pred_map, "quality")
                c_pred = _answer_from_prediction(r, pred_map, "cost_aware")
                _, q_val, _ = _router_quality_score(r, q_pred, "quality")
                _, _, c_util = _router_quality_score(r, c_pred, "cost_aware")
                router_qualities.append(q_val)
                router_cost_utils.append(c_util)
                row_scores.append(q_val)
                field_hits.append(q_pred == r["expected"]["quality"])
                field_hits.append(c_pred == r["expected"]["cost_aware"])
                continue

            row_field_hits: list[bool] = []
            for key in r["expected"]:
                pred_val = _answer_from_prediction(r, pred_map, key)
                gold_val = r["expected"][key]
                accepted = (r.get("scoring") or {}).get("accepted")
                if accepted and r["_evaluation"]["catalog_id"] in (31, 50):
                    hit = pred_val in accepted
                else:
                    hit = pred_val == gold_val
                row_field_hits.append(hit)
                field_hits.append(hit)
            exact = bool(row_field_hits) and all(row_field_hits)
            case_exact_hits.append(exact)
            if ds == "GSM8K":
                sub_tracks[str(r.get("family", "GSM8K"))].append(exact)
            if r["_evaluation"]["catalog_id"] in (1, 9, 33, 38):
                row_scores.append(1.0 if exact else 0.0)
            else:
                row_scores.append(sum(row_field_hits) / max(1, len(row_field_hits)))

        overall_row_scores.extend(row_scores)
        overall_field_hits.extend(field_hits)
        metric_name = "router_quality" if ds == "RouterBench" else (
            "case_exact_accuracy" if sub[0]["_evaluation"]["catalog_id"] in (1, 9, 33, 38) else "accuracy"
        )
        entry: dict[str, Any] = {
            "n_rows": len(sub),
            "metric": metric_name,
            "score": round(statistics.mean(row_scores) if row_scores else 0.0, 4),
            "field_accuracy": round(sum(field_hits) / max(1, len(field_hits)), 4),
            "n_fields": len(field_hits),
        }
        if case_exact_hits and ds in ("Home appliance simulator", "BFCL"):
            entry["case_exact_accuracy"] = round(sum(case_exact_hits) / len(case_exact_hits), 4)
        if router_qualities:
            entry["router_quality"] = round(statistics.mean(router_qualities), 4)
            entry["router_cost_aware_utility"] = round(statistics.mean(router_cost_utils), 4)
        if sub_tracks:
            entry["tracks"] = {k: round(sum(v) / len(v), 4) for k, v in sorted(sub_tracks.items())}
        per_dataset[ds] = entry

    return {
        "n_rows": len(rows),
        "n_fields": len(overall_field_hits),
        "macro_row_score": round(statistics.mean(overall_row_scores) if overall_row_scores else 0.0, 4),
        "micro_field_accuracy": round(sum(overall_field_hits) / max(1, len(overall_field_hits)), 4),
        "per_dataset": per_dataset,
    }


def evaluate_fixed1k_qwen4(
    base_url: str,
    rows: Sequence[Mapping[str, Any]],
    *,
    cot_datasets: frozenset[str] = frozenset(),
    cot_max_tokens: int = 384,
    post_fn: Callable[[str, Mapping[str, Any]], tuple[float, dict[str, Any]]] = post_chat_completion,
) -> dict[str, Any]:
    """Run Qwen4-35B-A3B on all rows via 1-tok option logprobs (+ optional brief non-thinking CoT)."""
    preds_logprob: dict[str, dict[str, Any]] = {}
    preds_cot: dict[str, dict[str, Any]] = {}
    lat_ms: list[float] = []
    prompt_tok_rates: list[float] = []
    valid_masses: list[float] = []
    entropies: list[float] = []
    reasoning_leaks = 0
    cot_lat_ms: list[float] = []
    cot_gen_rates: list[float] = []
    cot_parse_failures = 0

    for idx, row in enumerate(rows):
        rid = str(row["_evaluation"]["run_id"])
        ds = str(row["_evaluation"]["dataset"])
        state_txt = format_state_text(row.get("state"))
        row_ans_lp: dict[str, Any] = {}
        row_ans_cot: dict[str, Any] = {}

        for key, qspec in row["questions"].items():
            opt_items, qtype = question_option_mapping(qspec)
            msgs = build_question_prompt(state_txt, qspec, opt_items, cot_mode=False)
            wall_ms, resp = post_fn(
                base_url,
                {
                    "model": "qwen4",
                    "messages": msgs,
                    "temperature": 0.0,
                    "max_tokens": 1,
                    "logprobs": True,
                    "top_logprobs": 20,
                    "cache_prompt": True,
                    "chat_template_kwargs": {"enable_thinking": False},
                },
            )
            lat_ms.append(wall_ms)
            tm = resp.get("timings") or {}
            if tm.get("prompt_per_second"):
                prompt_tok_rates.append(float(tm["prompt_per_second"]))
            dist = extract_logprob_distribution(resp, opt_items)
            valid_masses.append(dist["valid_raw_mass"])
            entropies.append(dist["entropy_nats"])
            if dist["reasoning_present"]:
                reasoning_leaks += 1
            if qtype == "noul":
                p_true = float(dist["probs_by_canonical"].get(True, 0.0))
                row_ans_lp[key] = {"type": "noul", "noul": p_true}
            else:
                row_ans_lp[key] = {
                    "type": "choice",
                    "choice": dist["best_canonical"],
                    "probabilities": dist["probs_by_canonical"],
                }

            if ds in cot_datasets:
                cot_msgs = build_question_prompt(state_txt, qspec, opt_items, cot_mode=True)
                c_ms, c_resp = post_fn(
                    base_url,
                    {
                        "model": "qwen4",
                        "messages": cot_msgs,
                        "temperature": 0.0,
                        "max_tokens": cot_max_tokens,
                        "cache_prompt": True,
                        "chat_template_kwargs": {"enable_thinking": False},
                    },
                )
                cot_lat_ms.append(c_ms)
                c_tm = c_resp.get("timings") or {}
                if c_tm.get("predicted_per_second"):
                    cot_gen_rates.append(float(c_tm["predicted_per_second"]))
                c_txt = str(((c_resp.get("choices") or [{}])[0].get("message") or {}).get("content") or "")
                picked = parse_final_choice_letter(c_txt, [l for l, _, _ in opt_items])
                if picked is None:
                    cot_parse_failures += 1
                    canon = dist["best_canonical"]
                else:
                    canon = next(c for l, c, _ in opt_items if l == picked)
                row_ans_cot[key] = (
                    {"type": "noul", "noul": 1.0 if canon else 0.0}
                    if qtype == "noul"
                    else {"type": "choice", "choice": canon}
                )

        preds_logprob[rid] = row_ans_lp
        if row_ans_cot:
            preds_cot[rid] = row_ans_cot
        if (idx + 1) % 25 == 0:
            print(f"[fixed-1k] progress {idx + 1}/{len(rows)} rows (valid_mass_mean={statistics.mean(valid_masses):.4f})", flush=True)

    return {
        "preds_logprob": preds_logprob,
        "preds_cot": preds_cot,
        "telemetry": {
            "n_subquestions": len(lat_ms),
            "subquestion_wall_ms_p50": _percentile(lat_ms, 0.50),
            "subquestion_wall_ms_p95": _percentile(lat_ms, 0.95),
            "prompt_tok_s_median": round(statistics.median(prompt_tok_rates), 2) if prompt_tok_rates else 0.0,
            "logprob_valid_mass_mean": round(statistics.mean(valid_masses), 4) if valid_masses else 0.0,
            "logprob_valid_mass_p10": round(_percentile(valid_masses, 0.10), 4) if valid_masses else 0.0,
            "mean_entropy_nats": round(statistics.mean(entropies), 4) if entropies else 0.0,
            "reasoning_leaks": reasoning_leaks,
            "cot_subquestions": len(cot_lat_ms),
            "cot_wall_ms_p50": _percentile(cot_lat_ms, 0.50),
            "cot_gen_tok_s_median": round(statistics.median(cot_gen_rates), 2) if cot_gen_rates else 0.0,
            "cot_parse_failures": cot_parse_failures,
        },
    }


def load_rwv2_matched_slice(
    manifest_path: Path,
    hf_hub_cache: Path,
    *,
    per_benchmark: int = 10,
) -> list[dict[str, Any]]:
    """Load `per_benchmark` items per benchmark from `manifest_path` with bytes from local HF parquets."""
    import pyarrow.parquet as pq  # local dependency on spark host

    man = [json.loads(ln) for ln in manifest_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    by_bm: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    for r in man:
        by_bm[str(r["benchmark"])].append(r)

    chosen: list[dict[str, Any]] = []
    for bm in sorted(by_bm):
        chosen.extend(sorted(by_bm[bm], key=lambda x: str(x["item_id"]))[:per_benchmark])

    wanted = {r["image_raw_sha256"]: None for r in chosen}
    pq_paths = sorted(
        list((hf_hub_cache / "datasets--HuggingFaceM4--ChartQA").rglob("val-*.parquet"))
        + list((hf_hub_cache / "datasets--Lin-Chen--MMStar").rglob("*.parquet"))
        + list((hf_hub_cache / "datasets--lmms-lab--MME").rglob("*.parquet"))
        + list((hf_hub_cache / "datasets--lmms-lab--textvqa").rglob("validation-*.parquet"))
    )
    for p in pq_paths:
        pf = pq.ParquetFile(p)
        if "image" not in pf.schema_arrow.names:
            continue
        for batch in pf.iter_batches(batch_size=256, columns=["image"]):
            for im in batch.column("image").to_pylist():
                b = im.get("bytes") if isinstance(im, dict) else im
                if b:
                    sha = hashlib.sha256(b).hexdigest()
                    if sha in wanted and wanted[sha] is None:
                        wanted[sha] = b
        if all(v is not None for v in wanted.values()):
            break

    missing = [r["item_id"] for r in chosen if wanted.get(r["image_raw_sha256"]) is None]
    if missing:
        raise RuntimeError(f"Failed to recover image bytes for {len(missing)} rwv2 items: {missing[:3]}")

    out: list[dict[str, Any]] = []
    for r in chosen:
        rec = dict(r)
        rec["image_bytes"] = wanted[r["image_raw_sha256"]]
        out.append(rec)
    return out


def make_blank_png_bytes(width: int = 384, height: int = 384) -> bytes:
    """Create a deterministic uniform gray `(128, 128, 128)` PNG control image."""
    from PIL import Image

    buf = io.BytesIO()
    Image.new("RGB", (width, height), (128, 128, 128)).save(buf, format="PNG")
    return buf.getvalue()


def _detect_mime(raw: bytes) -> str:
    if raw[:8] == b"\x89PNG\r\n\x1a\n":
        return "image/png"
    if raw[:2] == b"\xff\xd8":
        return "image/jpeg"
    return "image/png"


def evaluate_rwv2_qwen4(
    base_url: str,
    items: Sequence[Mapping[str, Any]],
    rwv2_baselines: Mapping[str, Any],
    *,
    blank_png_bytes: bytes | None = None,
    post_fn: Callable[[str, Mapping[str, Any]], tuple[float, dict[str, Any]]] = post_chat_completion,
) -> dict[str, Any]:
    """Evaluate real vs blank-control accuracy on `realworld_multimodal_v2` against baselines."""
    blank_raw = blank_png_bytes if blank_png_bytes is not None else make_blank_png_bytes()
    blank_b64 = base64.b64encode(blank_raw).decode("ascii")

    per_item: list[dict[str, Any]] = []
    by_bm: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    vqa_lat_ms: list[float] = []
    vqa_prompt_tok_s: list[float] = []

    for item in items:
        img_raw = item["image_bytes"]
        img_b64 = base64.b64encode(img_raw).decode("ascii")
        img_mime = _detect_mime(img_raw)

        if item["kind"] == "noul":
            option_items = [("A", "true", "True — yes, the statement matches the image"), ("B", "false", "False — no, the statement does not match the image")]
            gold = str(item["gold_label"]).lower()
        else:
            opts = item.get("options") or {}
            option_items = [(str(k), str(k), str(opts[k])) for k in item["option_keys"]]
            gold = str(item["gold_label"])

        letters = ", ".join(l for l, _, _ in option_items)
        opts_txt = "\n".join(f"{l}) {desc}" for l, _, desc in option_items)
        prompt_txt = f"{item['state']}\n{item['question']}\n\nOptions:\n{opts_txt}\n\nAnswer:"
        sys_msg = (
            "You are a visual decision evaluator. Inspect the image and reply with ONLY one capital "
            f"option letter from [{letters}] without explanation."
        )

        def _query(mime: str, b64_str: str) -> tuple[str, float, float, dict[str, Any]]:
            ms, resp = post_fn(
                base_url,
                {
                    "model": "qwen4",
                    "messages": [
                        {"role": "system", "content": sys_msg},
                        {
                            "role": "user",
                            "content": [
                                {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{b64_str}"}},
                                {"type": "text", "text": prompt_txt},
                            ],
                        },
                    ],
                    "temperature": 0.0,
                    "max_tokens": 1,
                    "logprobs": True,
                    "top_logprobs": 16,
                    "cache_prompt": False,
                    "chat_template_kwargs": {"enable_thinking": False},
                },
            )
            tm = resp.get("timings") or {}
            dist = extract_logprob_distribution(resp, option_items)
            return str(dist["best_canonical"]), ms, float(tm.get("prompt_per_second") or 0.0), dist

        real_pred, ms_real, pt_s, real_dist = _query(img_mime, img_b64)
        blank_pred, _, _, _ = _query("image/png", blank_b64)
        vqa_lat_ms.append(ms_real)
        if pt_s > 0:
            vqa_prompt_tok_s.append(pt_s)

        iid = str(item["item_id"])
        rec = {
            "item_id": iid,
            "benchmark": str(item["benchmark"]),
            "subtask": str(item["subtask"]),
            "gold": gold,
            "qwen4_real_pred": real_pred,
            "qwen4_blank_pred": blank_pred,
            "qwen4_real_ok": real_pred == gold,
            "qwen4_blank_ok": blank_pred == gold,
            "qwen4_flipped": real_pred != blank_pred,
            "qwen4_valid_mass": real_dist["valid_raw_mass"],
            "herb_omni_v3_real_ok": bool(((rwv2_baselines.get("herb_omni_v3") or {}).get("examples") or {}).get(iid, {}).get("real_ok", False)),
            "arm_2g_modulewise_real_ok": bool(((rwv2_baselines.get("arm_2g_modulewise") or {}).get("examples") or {}).get(iid, {}).get("real_ok", False)),
        }
        per_item.append(rec)
        by_bm[rec["benchmark"]].append(rec)

    def _agg(rs: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
        n = len(rs)
        real_acc = sum(1 for r in rs if r["qwen4_real_ok"]) / max(1, n)
        blank_acc = sum(1 for r in rs if r["qwen4_blank_ok"]) / max(1, n)
        flip = sum(1 for r in rs if r["qwen4_flipped"]) / max(1, n)
        omni_v3 = sum(1 for r in rs if r["herb_omni_v3_real_ok"]) / max(1, n)
        arm2g = sum(1 for r in rs if r["arm_2g_modulewise_real_ok"]) / max(1, n)
        return {
            "n": n,
            "qwen4_real_acc": round(real_acc, 4),
            "qwen4_blank_acc": round(blank_acc, 4),
            "qwen4_lift_pp": round((real_acc - blank_acc) * 100.0, 2),
            "qwen4_flip_rate": round(flip, 4),
            "herb_omni_v3_real_acc_same_slice": round(omni_v3, 4),
            "arm_2g_modulewise_real_acc_same_slice": round(arm2g, 4),
        }

    return {
        "overall": _agg(per_item),
        "by_benchmark": {bm: _agg(rs) for bm, rs in sorted(by_bm.items())},
        "telemetry": {
            "real_vqa_wall_ms_p50": _percentile(vqa_lat_ms, 0.50),
            "real_vqa_wall_ms_p95": _percentile(vqa_lat_ms, 0.95),
            "vqa_prompt_tok_s_median": round(statistics.median(vqa_prompt_tok_s), 2) if vqa_prompt_tok_s else 0.0,
        },
        "items": per_item,
    }


def _collect_node_telemetry() -> dict[str, Any]:
    mem_out = subprocess.run(["free", "-m"], capture_output=True, text=True, check=False).stdout
    gpu_out = subprocess.run(
        ["nvidia-smi", "--query-compute-apps=pid,process_name,used_memory", "--format=csv,noheader"],
        capture_output=True,
        text=True,
        check=False,
    ).stdout
    rss_out = subprocess.run(
        ["ps", "-C", "llama-server", "-o", "pid=,rss=,vsz=,%mem="],
        capture_output=True,
        text=True,
        check=False,
    ).stdout
    return {"free_m": mem_out.strip(), "nvidia_compute_apps": gpu_out.strip(), "llama_server_ps": rss_out.strip()}


def _load_saved_results(path: Path, wanted_rids: set[str]) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    with path.open("r", encoding="utf-8") as fh:
        for ln in fh:
            if not ln.strip():
                continue
            r = json.loads(ln)
            rid = str(r.get("run_id") or "")
            if rid in wanted_rids:
                out[rid] = (r.get("response") or {}).get("answers") or {}
    return out


def format_markdown_report(report: Mapping[str, Any]) -> str:
    tp = report["throughput"]["profiles"]
    q4_s = report["fixed1k_comparison"]["qwen4_logprob"]
    h380_s = report["fixed1k_comparison"]["herb_380m"]
    h150_s = report["fixed1k_comparison"]["herb_150m"]
    cot_s = report.get("fixed1k_cot_ablation") or {}
    vqa = report["realworld_vqa"]

    lines = [
        "# Qwen4-35B-A3B (`UD-Q4_K_XL` + Engram `IQ4_NL` + `mmproj-BF16`) GB10 Spark Benchmark",
        "",
        f"- **Timestamp (UTC):** `{report['timestamp_utc']}`",
        f"- **Server Binary:** `{report['server_version']}` (`{report['base_url']}`)",
        f"- **Fixed-1k Stratified Slice:** `{q4_s['n_rows']}` rows / `{q4_s['n_fields']}` sub-questions (100% of 6 target suites = 148 rows + 52 stratified aux rows)",
        "",
        "## 1. GB10 Prompt & Generation Throughput",
        "",
        "| Prompt Tokens (mean) | Output Tokens (mean) | Prompt Eval (tok/s) | Generation (tok/s) | E2E Median (ms) |",
        "| ---: | ---: | ---: | ---: | ---: |",
    ]
    for p in tp:
        lines.append(
            f"| {p['prompt_tokens_mean']} | {p['gen_tokens_mean']} | {p['prompt_tok_s_median']} | {p['gen_tok_s_median']} | {p['wall_ms_median']} |"
        )

    lines.extend(
        [
            "",
            "## 2. Stratified 200-Row `fixed-1k` (`DI 0.3`) Teacher Quality vs `herb-380m` & `herb-150m`",
            "",
            f"- **Overall 200-Row Macro Row Score:** `Qwen4-35B-A3B (1-tok logprob)` = **{q4_s['macro_row_score']:.4f}** vs `herb-380m` = **{h380_s['macro_row_score']:.4f}** vs `herb-150m` = **{h150_s['macro_row_score']:.4f}**",
            f"- **Micro Field Accuracy ({q4_s['n_fields']} sub-questions):** `Qwen4` = **{q4_s['micro_field_accuracy']:.4f}** vs `herb-380m` = **{h380_s['micro_field_accuracy']:.4f}** vs `herb-150m` = **{h150_s['micro_field_accuracy']:.4f}**",
            "",
            "| Dataset | Rows | Metric | Qwen4 (1-tok LP) | Qwen4 (Brief CoT) | `herb-380m` | `herb-150m` |",
            "| :--- | ---: | :--- | ---: | ---: | ---: | ---: |",
        ]
    )
    for ds in list(DEFAULT_TARGET_DATASETS) + sorted(d for d in q4_s["per_dataset"] if d not in DEFAULT_TARGET_DATASETS):
        if ds not in q4_s["per_dataset"]:
            continue
        q4e = q4_s["per_dataset"][ds]
        h3e = h380_s["per_dataset"][ds]
        h1e = h150_s["per_dataset"][ds]
        cote = (cot_s.get("qwen4_cot", {}).get("per_dataset") or {}).get(ds)
        cot_str = f"{cote['score']:.4f}" if cote else "—"
        q4_val = f"{q4e['score']:.4f}"
        h3_val = f"{h3e['score']:.4f}"
        h1_val = f"{h1e['score']:.4f}"
        if ds in ("Home appliance simulator", "BFCL"):
            q4_val = f"{q4e['score']:.4f} (field {q4e['field_accuracy']:.4f})"
            h3_val = f"{h3e['score']:.4f} (field {h3e['field_accuracy']:.4f})"
            h1_val = f"{h1e['score']:.4f} (field {h1e['field_accuracy']:.4f})"
        elif ds == "GSM8K" and "tracks" in q4e:
            q4t, h3t, h1t = q4e["tracks"], h3e["tracks"], h1e["tracks"]
            q4_val = f"{q4e['score']:.4f} (4ch {q4t.get('GSM8K-4', 0):.3f} / 10ch {q4t.get('GSM8K-10', 0):.3f})"
            h3_val = f"{h3e['score']:.4f} (4ch {h3t.get('GSM8K-4', 0):.3f} / 10ch {h3t.get('GSM8K-10', 0):.3f})"
            h1_val = f"{h1e['score']:.4f} (4ch {h1t.get('GSM8K-4', 0):.3f} / 10ch {h1t.get('GSM8K-10', 0):.3f})"
            if cote and "tracks" in cote:
                ct = cote["tracks"]
                cot_str = f"{cote['score']:.4f} (4ch {ct.get('GSM8K-4', 0):.3f} / 10ch {ct.get('GSM8K-10', 0):.3f})"
        lines.append(f"| `{ds}` | {q4e['n_rows']} | `{q4e['metric']}` | {q4_val} | {cot_str} | {h3_val} | {h1_val} |")

    ov = vqa["overall"]
    lines.extend(
        [
            "",
            "## 3. Matched 40-Item `realworld_multimodal_v2` VQA Slice (Real vs Blank Control)",
            "",
            f"- **Overall (`n={ov['n']}`):** Qwen4 Real = **{ov['qwen4_real_acc']:.4f}** (Blank = `{ov['qwen4_blank_acc']:.4f}`, Lift = **`{ov['qwen4_lift_pp']:+.2f} pp`**, Flip = `{ov['qwen4_flip_rate']:.4f}`) vs `herb-omni-v3` = **{ov['herb_omni_v3_real_acc_same_slice']:.4f}** vs `arm_2g_modulewise` = **{ov['arm_2g_modulewise_real_acc_same_slice']:.4f}**",
            "",
            "| Benchmark | N | Qwen4 Real | Qwen4 Blank | Lift (pp) | `herb-omni-v3` Real | `arm_2g_modulewise` Real |",
            "| :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for bm, st in vqa["by_benchmark"].items():
        lines.append(
            f"| `{bm}` | {st['n']} | {st['qwen4_real_acc']:.4f} | {st['qwen4_blank_acc']:.4f} | {st['qwen4_lift_pp']:+.2f} | {st['herb_omni_v3_real_acc_same_slice']:.4f} | {st['arm_2g_modulewise_real_acc_same_slice']:.4f} |"
        )
    return "\n".join(lines) + "\n"


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Benchmark Qwen4-35B-A3B on GB10 llama-server for herb-380m v3 KD feasibility.")
    ap.add_argument("--base-url", default="http://127.0.0.1:8096")
    ap.add_argument("--fixed1k", type=Path, default=Path("/home/ericlewis/herb_work/eval/fixed-1k.jsonl.gz"))
    ap.add_argument("--herb380-results", type=Path, default=Path("/tmp/herb380m_fixed1k_results.jsonl"))
    ap.add_argument(
        "--herb150-results",
        type=Path,
        default=Path("/home/ericlewis/herb_work/autoresearch_pilot_v2_20261129/di03_baseline_herb150m/results.jsonl"),
    )
    ap.add_argument("--rwv2-manifest", type=Path, default=Path("/tmp/rwv2_manifest.jsonl"))
    ap.add_argument("--rwv2-baselines", type=Path, default=Path("/tmp/rwv2_baselines.json"))
    ap.add_argument("--hf-hub-cache", type=Path, default=Path("/home/ericlewis/.cache/huggingface/hub"))
    ap.add_argument("--cot-datasets", default="GSM8K,MMLU-Pro,GPQA Diamond,SimpleBench")
    ap.add_argument("--cot-max-tokens", type=int, default=384)
    ap.add_argument("--out-json", type=Path, required=True)
    ap.add_argument("--out-md", type=Path, required=True)
    args = ap.parse_args(argv)

    health = _http_get_json(f"{args.base_url.rstrip('/')}/health")
    if health.get("status") != "ok":
        raise RuntimeError(f"Unexpected server health: {health}")

    throughput = bench_throughput(args.base_url)

    with gzip.open(args.fixed1k, "rt", encoding="utf-8") as fh:
        all_rows = [json.loads(ln) for ln in fh if ln.strip()]
    slice_rows = select_stratified_fixed1k(all_rows)
    wanted_rids = {str(r["_evaluation"]["run_id"]) for r in slice_rows}

    cot_ds = frozenset(x.strip() for x in args.cot_datasets.split(",") if x.strip())
    q4_eval = evaluate_fixed1k_qwen4(
        args.base_url,
        slice_rows,
        cot_datasets=cot_ds,
        cot_max_tokens=args.cot_max_tokens,
    )

    h380_preds = _load_saved_results(args.herb380_results, wanted_rids)
    h150_preds = _load_saved_results(args.herb150_results, wanted_rids)

    fixed1k_comparison = {
        "qwen4_logprob": score_dataset_slice(slice_rows, q4_eval["preds_logprob"]),
        "herb_380m": score_dataset_slice(slice_rows, h380_preds),
        "herb_150m": score_dataset_slice(slice_rows, h150_preds),
    }

    cot_rows = [r for r in slice_rows if str(r["_evaluation"]["dataset"]) in cot_ds]
    fixed1k_cot_ablation = (
        {
            "qwen4_cot": score_dataset_slice(cot_rows, q4_eval["preds_cot"]),
            "qwen4_logprob_same_rows": score_dataset_slice(cot_rows, q4_eval["preds_logprob"]),
            "herb_380m_same_rows": score_dataset_slice(cot_rows, h380_preds),
            "herb_150m_same_rows": score_dataset_slice(cot_rows, h150_preds),
        }
        if cot_rows
        else {}
    )

    rwv2_items = load_rwv2_matched_slice(args.rwv2_manifest, args.hf_hub_cache, per_benchmark=10)
    rwv2_baselines = json.loads(args.rwv2_baselines.read_text(encoding="utf-8"))
    realworld_vqa = evaluate_rwv2_qwen4(args.base_url, rwv2_items, rwv2_baselines)

    report = {
        "schema_version": "qwen4_35b_a3b_spark_bench_v1",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "base_url": args.base_url,
        "server_version": "unslothai/llama.cpp b12966-mix-e49c75f (cuda13-portable arm64)",
        "model_quant": "unsloth/Qwen4-35B-A3B-GGUF UD-Q4_K_XL + engram/IQ4_NL (--ple) + mmproj-BF16",
        "node_telemetry": _collect_node_telemetry(),
        "throughput": throughput,
        "logprob_kd_telemetry": q4_eval["telemetry"],
        "fixed1k_comparison": fixed1k_comparison,
        "fixed1k_cot_ablation": fixed1k_cot_ablation,
        "realworld_vqa": realworld_vqa,
        "slice_run_ids": [str(r["_evaluation"]["run_id"]) for r in slice_rows],
    }

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    args.out_md.parent.mkdir(parents=True, exist_ok=True)
    args.out_md.write_text(format_markdown_report(report), encoding="utf-8")
    print(json.dumps({"ok": True, "out_json": str(args.out_json), "out_md": str(args.out_md)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
