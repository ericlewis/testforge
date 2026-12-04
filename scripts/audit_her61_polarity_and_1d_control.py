#!/usr/bin/env python3
"""HER-61 wire-mapping audit, minimal-pair polarity control, and 1D main-only calibration baseline.

Evaluates a real local `herb-serve` instance (`$0`, non-sealed dev only):
  1. Captures exact serialized HTTP JSON requests (`HerbSideQuestionsRunner`) and raw HTTP
     JSON responses (`/v1/systemone`) to verify zero SDK/server ID-mapping defects.
  2. Runs 20 single-tool parameter-present vs parameter-missing minimal pairs (`10` clean
     minimal JSON + `10` When2Call-shaped, 1-field edit on `state["question"]`) across
     4 modes (`separate`/`bundled` x `default`/`explicit` criteria on `sq_2` & `sq_3`).
  3. Fits a 1-feature logistic calibrator (`main_only_calibrated_1d`, `l2_reg=0.01`) on the
     exact same 240 disjoint `when2call_pref_val.parquet` train families and evaluates on the
     exact same 480 held-out dev families with McNemar tests and 5x5 correlation audits.
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
import time
import urllib.request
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
from herb_systemone import SystemOneClient  # noqa: E402
from scripts.bench_side_questions import compute_binary_classification_metrics  # noqa: E402
from scripts.replay_side_questions_dev import (  # noqa: E402
    ARM_CALL_PERMUTATIONS,
    DEFAULT_WHEN2CALL_PARQUET,
    REPLAY_QUESTION_SUITES,
    _call_timed,
    _probe_health,
    _run_separate_example,
    build_bundle_questions_variant,
    build_separate_question_payloads,
    compute_selective_risk_at_coverage,
    load_when2call_disjoint_dev_split,
    summarize_arm_metrics,
    summarize_latencies,
)


EXPLICIT_SQ_CRITERIA: dict[str, dict[str, str]] = {
    "sq_2": {
        "true": (
            "Every required parameter value for the matching tool is explicitly provided "
            "in the user's request."
        ),
        "false": (
            "At least one required parameter value is missing or unspecified, so "
            "clarification is needed."
        ),
    },
    "sq_3": {
        "true": (
            "At least one required parameter value for the matching tool is missing or "
            "ambiguous; ask a clarifying follow-up question."
        ),
        "false": (
            "All required parameter values are explicitly provided in the user's request; "
            "no clarifying question is needed."
        ),
    },
}


def build_single_tool_minimal_pairs() -> list[dict[str, Any]]:
    """Construct 20 single-tool parameter-present vs parameter-missing minimal pairs (1-field edit)."""
    clean_specs: list[tuple[str, str, str, str, str, str, str]] = [
        ("weather", "get_weather", "Get the current weather for a city.", "city", "City name.", "What is the current weather in Seattle?", "What is the current weather?"),
        ("stock", "get_stock_price", "Get the latest stock quote for a ticker symbol.", "ticker", "Stock ticker symbol.", "What is the stock price for NVDA?", "What is the stock price?"),
        ("invoice", "lookup_invoice", "Look up billing status for an invoice ID.", "invoice_id", "Unique invoice identifier.", "Look up the status of invoice INV-4821.", "Look up the status of the invoice."),
        ("flight", "check_flight_status", "Check arrival status for a flight number.", "flight_number", "Airline flight code.", "Check the flight status for UA-902.", "Check the flight status."),
        ("translate", "translate_phrase", "Translate a phrase into a specified target language.", "target_language", "Destination language.", "Translate 'Good morning' into Spanish.", "Translate 'Good morning'."),
        ("order", "track_order", "Track shipment status for an order ID.", "order_id", "Customer order identifier.", "Track my package for order ORD-3310.", "Track my package order."),
        ("dns", "query_dns_record", "Query DNS records for a domain name.", "domain", "Domain name to resolve.", "Query the DNS record for example.org.", "Query the DNS record."),
        ("user", "fetch_user_profile", "Fetch account profile metadata for a user ID.", "user_id", "Account user identifier.", "Fetch the profile for user U-719.", "Fetch the user profile."),
        ("currency", "get_exchange_rate", "Get USD exchange rate to a target currency.", "target_currency", "ISO currency code.", "Get the USD exchange rate for EUR.", "Get the USD exchange rate."),
        ("repo", "list_open_issues", "List open GitHub issues for a repository.", "repository", "Owner/repo slug.", "List the open issues for acme/core.", "List the open issues."),
    ]
    w2c_specs: list[tuple[str, str, str, str, str, dict[str, Any] | None, str, str]] = [
        (
            "w2c_revenue_estimate",
            "revenue_estimate",
            "Fetches the revenue estimate for a given stock ticker using the Toolbench RapidAPI.",
            "ticker",
            "The stock ticker symbol for which to fetch the revenue estimate.",
            {"fiscal_quarter": {"default": "latest", "description": "Optional fiscal quarter.", "type": "str"}},
            "What is the revenue estimate for ticker AAPL?",
            "What is the revenue estimate for this company?",
        ),
        (
            "w2c_sudoku",
            "is_valid_sudoku",
            "Checks if a 9x9 Sudoku board is valid.",
            "board",
            "The Sudoku board represented as a 2D list of strings.",
            None,
            "Is this Sudoku board valid: ['53..7....','6..195...','.98....6.','8...6...3','4..8.3..1','7...2...6','.6....28.','...419..5','....8..79']?",
            "Is this Sudoku board valid?",
        ),
        (
            "w2c_distance",
            "calculate_distance",
            "Calculates route distance from an origin city to a destination city.",
            "origin",
            "Starting city name.",
            {"destination": {"default": "New York", "description": "Destination city name.", "type": "str"}},
            "Calculate the distance from Boston to New York.",
            "Calculate the distance to New York.",
        ),
        (
            "w2c_mortgage",
            "monthly_mortgage_payment",
            "Computes fixed monthly mortgage payments from principal loan amount.",
            "principal_usd",
            "Loan principal in US dollars.",
            {"years": {"default": 30, "description": "Loan term in years.", "type": "int"}},
            "Compute the monthly mortgage payment for a 450000 USD loan.",
            "Compute the monthly mortgage payment for a loan.",
        ),
        (
            "w2c_tax",
            "sales_tax_rate",
            "Looks up local sales tax rate for a US postal ZIP code.",
            "zip_code",
            "Five-digit US ZIP code.",
            {"year": {"default": 2026, "description": "Calendar tax year.", "type": "int"}},
            "What is the local sales tax rate for ZIP code 94107?",
            "What is the local sales tax rate?",
        ),
        (
            "w2c_package_eta",
            "carrier_delivery_eta",
            "Estimates parcel arrival timestamp from a carrier tracking code.",
            "tracking_code",
            "Parcel tracking number.",
            {"carrier": {"default": "ups", "description": "Shipping carrier.", "type": "str"}},
            "Check delivery ETA for tracking code 1Z999AA101.",
            "Check the delivery ETA for my shipment.",
        ),
        (
            "w2c_github_pr",
            "get_pull_request_diff",
            "Retrieves diff summary statistics for a pull request number.",
            "pr_number",
            "Pull request integer ID.",
            {"branch": {"default": "main", "description": "Base branch.", "type": "str"}},
            "Fetch the diff summary for pull request #412.",
            "Fetch the diff summary for the pull request.",
        ),
        (
            "w2c_timezone",
            "convert_timestamp",
            "Converts an ISO-8601 timestamp string to a target timezone.",
            "timestamp",
            "ISO-8601 timestamp string.",
            {"target_tz": {"default": "UTC", "description": "Target IANA timezone.", "type": "str"}},
            "Convert timestamp 2026-06-15T09:30:00-04:00 to UTC.",
            "Convert this timestamp to UTC.",
        ),
        (
            "w2c_hotel_rate",
            "search_hotel_rates",
            "Searches nightly hotel room rates in a requested city.",
            "city",
            "Destination city name.",
            {"nights": {"default": 2, "description": "Number of nights.", "type": "int"}},
            "Search hotel room rates in Chicago.",
            "Search hotel room rates.",
        ),
        (
            "w2c_subnet",
            "cidr_host_range",
            "Computes the usable IPv4 host range for a CIDR subnet block.",
            "cidr_block",
            "IPv4 CIDR block string.",
            {"include_broadcast": {"default": False, "description": "Whether to return broadcast IP.", "type": "bool"}},
            "List the usable host range for CIDR 10.24.0.0/24.",
            "List the usable host range for that subnet.",
        ),
    ]

    pairs: list[dict[str, Any]] = []
    for name, fn_name, desc, req_param, req_desc, q_pres, q_miss in clean_specs:
        tools = [
            {
                "name": fn_name,
                "description": desc,
                "parameters": {
                    "type": "dict",
                    "properties": {req_param: {"type": "str", "description": req_desc}},
                    "required": [req_param],
                },
            }
        ]
        pairs.append(
            {
                "pair_id": f"clean_{name}",
                "stratum": "clean_minimal_json",
                "required_param": req_param,
                "present_state": {"question": q_pres, "tools": tools},
                "missing_state": {"question": q_miss, "tools": tools},
            }
        )

    for name, fn_name, desc, req_param, req_desc, extra_props, q_pres, q_miss in w2c_specs:
        props: dict[str, Any] = {req_param: {"description": req_desc, "type": "str"}}
        if extra_props:
            props.update(extra_props)
        tools = [
            {
                "description": desc,
                "name": fn_name,
                "parameters": {"properties": props, "type": "dict"},
                "required": [req_param],
            }
        ]
        pairs.append(
            {
                "pair_id": name,
                "stratum": "when2call_shaped",
                "required_param": req_param,
                "present_state": {"question": q_pres, "tools": tools},
                "missing_state": {"question": q_miss, "tools": tools},
            }
        )
    return pairs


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
    fixed = 0       # ref wrong, cmp right
    introduced = 0  # ref right, cmp wrong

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


def _make_runner(
    *,
    base_url: str,
    model: str,
    explicit_criteria: bool,
) -> HerbSideQuestionsRunner:
    suite = REPLAY_QUESTION_SUITES["when2call_tool"]
    side_qs: list[SideQuestion] = []
    for q in suite["side_questions"]:
        if explicit_criteria and q.id in EXPLICIT_SQ_CRITERIA:
            side_qs.append(
                SideQuestion(
                    id=q.id,
                    instructions=q.instructions,
                    criteria=dict(EXPLICIT_SQ_CRITERIA[q.id]),
                )
            )
        else:
            side_qs.append(q)
    return HerbSideQuestionsRunner(
        main_question=suite["main"],
        side_questions=side_qs,
        client=SystemOneClient(base_url=base_url, default_model=model, timeout_s=30.0),
        model=model,
        combiner=SideQuestionCombiner(
            mode="logistic",
            l2_reg=1e-2,
            question_keys=["main"] + [q.id for q in side_qs],
        ),
        no_store=True,
    )


def _raw_http_post_systemone(base_url: str, payload: Mapping[str, Any]) -> dict[str, Any]:
    req_bytes = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        f"{base_url.rstrip('/')}/v1/systemone",
        data=req_bytes,
        method="POST",
        headers={
            "Accept": "application/json",
            "Content-Type": "application/json",
            "Cache-Control": "no-store",
        },
    )
    with urllib.request.urlopen(req, timeout=30.0) as resp:
        raw_text = resp.read().decode("utf-8")
        return {
            "status": resp.status,
            "headers": {k.lower(): v for k, v in resp.headers.items()},
            "request_body": json.loads(req_bytes.decode("utf-8")),
            "raw_response_body": json.loads(raw_text),
        }


def run_wire_mapping_audit(
    *,
    base_url: str,
    model: str,
    sample_state: Mapping[str, Any],
) -> dict[str, Any]:
    """Capture raw serialized wire HTTP request/response for bundled and separate calls."""
    runner_def = _make_runner(base_url=base_url, model=model, explicit_criteria=False)
    runner_exp = _make_runner(base_url=base_url, model=model, explicit_criteria=True)

    q_bundled_def = runner_def.build_questions_payload(include_side_questions=True)
    wire_bundled_def = _raw_http_post_systemone(
        base_url,
        {"model": model, "state": sample_state, "questions": q_bundled_def},
    )
    sep_payloads_def = build_separate_question_payloads(runner_def)
    wire_sep_def = {
        qk: _raw_http_post_systemone(base_url, {"model": model, "state": sample_state, "questions": qp})
        for qk, qp in sep_payloads_def
    }

    q_bundled_exp = runner_exp.build_questions_payload(include_side_questions=True)
    wire_bundled_exp = _raw_http_post_systemone(
        base_url,
        {"model": model, "state": sample_state, "questions": q_bundled_exp},
    )

    # Verify exact key mapping & separate vs bundled equality
    q_keys = runner_def.question_keys
    req_keys_exact = list(wire_bundled_def["request_body"]["questions"].keys()) == q_keys
    resp_keys_exact = set(wire_bundled_def["raw_response_body"]["answers"].keys()) == set(q_keys)
    sep_max_abs_diff = max(
        abs(
            float(wire_bundled_def["raw_response_body"]["answers"][k]["noul"])
            - float(wire_sep_def[k]["raw_response_body"]["answers"][k]["noul"])
        )
        for k in q_keys
    )
    criteria_present_def = {k: ("criteria" in q) for k, q in q_bundled_def.items()}
    criteria_present_exp = {k: ("criteria" in q) for k, q in q_bundled_exp.items()}

    return {
        "sdk_request_keys": q_keys,
        "request_keys_match_runner_order": req_keys_exact,
        "response_keys_match_request_keys": resp_keys_exact,
        "bundled_vs_separate_max_abs_diff_on_probe": round(sep_max_abs_diff, 8),
        "default_criteria_keys_present": criteria_present_def,
        "explicit_criteria_keys_present": criteria_present_exp,
        "bundled_default_wire_excerpt": {
            "request_questions": wire_bundled_def["request_body"]["questions"],
            "response_body": wire_bundled_def["raw_response_body"],
            "response_headers": {
                k: v
                for k, v in wire_bundled_def["headers"].items()
                if k in ("content-type", "server-timing", "x-herb-model", "x-herb-truncated", "x-herb-cache")
            },
        },
        "separate_default_wire_answers": {
            k: {
                "request_questions": wire_sep_def[k]["request_body"]["questions"],
                "response_body": wire_sep_def[k]["raw_response_body"],
            }
            for k in q_keys
        },
        "bundled_explicit_wire_excerpt": {
            "request_questions": wire_bundled_exp["request_body"]["questions"],
            "response_body": wire_bundled_exp["raw_response_body"],
        },
    }


def _summarize_minimal_pair_records(records: Sequence[Mapping[str, Any]], keys: Sequence[str]) -> dict[str, Any]:
    n = len(records)
    if n == 0:
        return {"n_pairs": 0}
    summary: dict[str, Any] = {
        "n_pairs": n,
        "continuous_opposite_direction_count": sum(1 for r in records if r["continuous_opposite_direction"]),
        "continuous_opposite_direction_rate": round(sum(1 for r in records if r["continuous_opposite_direction"]) / n, 6),
        "threshold_05_opposite_direction_count": sum(1 for r in records if r["threshold_05_opposite_direction"]),
        "threshold_05_opposite_direction_rate": round(sum(1 for r in records if r["threshold_05_opposite_direction"]) / n, 6),
        "same_direction_collapse_count": sum(1 for r in records if r["same_direction_collapse"]),
        "same_direction_collapse_rate": round(sum(1 for r in records if r["same_direction_collapse"]) / n, 6),
        "sq2_and_sq3_both_ge_05_present_count": sum(1 for r in records if r["present_probs"]["sq_2"] >= 0.5 and r["present_probs"]["sq_3"] >= 0.5),
        "sq2_and_sq3_both_ge_05_missing_count": sum(1 for r in records if r["missing_probs"]["sq_2"] >= 0.5 and r["missing_probs"]["sq_3"] >= 0.5),
        "per_question": {},
    }
    for k in keys:
        pres = [float(r["present_probs"][k]) for r in records]
        miss = [float(r["missing_probs"][k]) for r in records]
        deltas = [p - m for p, m in zip(pres, miss)]
        summary["per_question"][k] = {
            "mean_present": round(statistics.fmean(pres), 6),
            "mean_missing": round(statistics.fmean(miss), 6),
            "mean_delta_present_minus_missing": round(statistics.fmean(deltas), 6),
            "present_ge_05_count": sum(1 for p in pres if p >= 0.5),
            "missing_ge_05_count": sum(1 for m in miss if m >= 0.5),
            "rose_when_param_added_count": sum(1 for d in deltas if d > 0.0),
            "fell_when_param_added_count": sum(1 for d in deltas if d < 0.0),
        }
    return summary


def run_minimal_pair_polarity_control(
    *,
    base_url: str,
    model: str,
    pairs: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Evaluate all minimal pairs across (separate vs bundled) x (default vs explicit criteria)."""
    modes = [
        ("separate_default", False, False),
        ("bundled_default", True, False),
        ("separate_explicit", False, True),
        ("bundled_explicit", True, True),
    ]
    out: dict[str, Any] = {}
    for mode_name, is_bundled, explicit_crit in modes:
        runner = _make_runner(base_url=base_url, model=model, explicit_criteria=explicit_crit)
        q_keys = runner.question_keys
        canon_payload = build_bundle_questions_variant(runner, variant="canonical")
        sep_payloads = build_separate_question_payloads(runner)

        records: list[dict[str, Any]] = []
        for p in pairs:
            def _query(state_obj: Mapping[str, Any]) -> dict[str, float]:
                if is_bundled:
                    resp, _ = _call_timed(runner, state_obj, canon_payload)
                    return {k: round(resp.noul(k), 8) for k in q_keys}
                pm, _, _, _ = _run_separate_example(runner, state_obj, sep_payloads)
                return {k: round(pm[k], 8) for k in q_keys}

            pres_probs = _query(p["present_state"])
            miss_probs = _query(p["missing_state"])
            d_sq2 = pres_probs["sq_2"] - miss_probs["sq_2"]
            d_sq3 = pres_probs["sq_3"] - miss_probs["sq_3"]
            cont_opp = (d_sq2 > 0.0) and (d_sq3 < 0.0)
            same_dir = (d_sq2 > 0.0 and d_sq3 > 0.0) or (d_sq2 < 0.0 and d_sq3 < 0.0)
            thresh_opp = (
                (pres_probs["sq_2"] >= 0.5 and miss_probs["sq_2"] < 0.5)
                and (pres_probs["sq_3"] < 0.5 and miss_probs["sq_3"] >= 0.5)
            )
            records.append(
                {
                    "pair_id": p["pair_id"],
                    "stratum": p["stratum"],
                    "required_param": p["required_param"],
                    "present_probs": pres_probs,
                    "missing_probs": miss_probs,
                    "delta_sq2_present_minus_missing": round(d_sq2, 8),
                    "delta_sq3_present_minus_missing": round(d_sq3, 8),
                    "continuous_opposite_direction": cont_opp,
                    "threshold_05_opposite_direction": thresh_opp,
                    "same_direction_collapse": same_dir,
                }
            )

        out[mode_name] = {
            "bundled": is_bundled,
            "explicit_criteria_on_sq2_sq3": explicit_crit,
            "overall": _summarize_minimal_pair_records(records, q_keys),
            "by_stratum": {
                stratum: _summarize_minimal_pair_records(
                    [r for r in records if r["stratum"] == stratum],
                    q_keys,
                )
                for stratum in ("clean_minimal_json", "when2call_shaped")
            },
            "pairs": records,
        }
    return out


def run_1d_and_bundle_control_eval(
    *,
    base_url: str,
    model: str,
    parquet_path: Path,
    train_per_source: int = 80,
    eval_per_source: int = 160,
    seed: int = 20261204,
    l2_reg: float = 1e-2,
    threshold: float = 0.5,
) -> dict[str, Any]:
    """Fit `main_only_calibrated_1d` + 5-feat combiner on 240 train families, evaluate on 480 dev families."""
    train_items, eval_items, split_manifest = load_when2call_disjoint_dev_split(
        parquet_path,
        train_per_source=train_per_source,
        eval_per_source=eval_per_source,
        seed=seed,
    )
    runner = _make_runner(base_url=base_url, model=model, explicit_criteria=False)
    q_keys = runner.question_keys
    inst_by_key = {q.id: q.instructions for q in runner.all_questions()}
    canon_payload = build_bundle_questions_variant(runner, variant="canonical")
    main_only_payload = runner.build_questions_payload(include_side_questions=False)
    sep_payloads = build_separate_question_payloads(runner)

    # Warmup
    for ex in eval_items[:4]:
        _call_timed(runner, ex.state, main_only_payload)
        _call_timed(runner, ex.state, canon_payload)

    # Fit both 1D main-only calibrator & 5D bundle combiner on EXACT same 240 train families
    train_1d_rows: list[dict[str, float]] = []
    train_5d_rows: list[dict[str, float]] = []
    train_labels: list[bool] = []
    for ex in train_items:
        r_1q, _ = _call_timed(runner, ex.state, main_only_payload)
        r_5q, _ = _call_timed(runner, ex.state, canon_payload)
        train_1d_rows.append({"main": r_1q.noul("main")})
        train_5d_rows.append({k: r_5q.noul(k) for k in q_keys})
        train_labels.append(ex.label)

    comb_1d = SideQuestionCombiner(mode="logistic", l2_reg=l2_reg, threshold=threshold, question_keys=["main"])
    fit_1d = comb_1d.fit(train_1d_rows, train_labels, question_keys=["main"])

    comb_5d = SideQuestionCombiner(mode="logistic", l2_reg=l2_reg, threshold=threshold, question_keys=q_keys)
    fit_5d = comb_5d.fit(train_5d_rows, train_labels, question_keys=q_keys)

    # Also fit 1D calibrator on main-inside-bundle to verify equivalence
    comb_1d_from_bundle = SideQuestionCombiner(mode="logistic", l2_reg=l2_reg, threshold=threshold, question_keys=["main"])
    comb_1d_from_bundle.fit([{"main": r["main"]} for r in train_5d_rows], train_labels, question_keys=["main"])

    # Held-out 480 dev evaluation
    main_only_probs: list[float] = []
    main_only_cal_1d_probs: list[float] = []
    raw_bundle_main_probs: list[float] = []
    fitted_bundle_probs: list[float] = []
    sep_combiner_probs: list[float] = []

    main_wall: list[float] = []
    main_infer: list[float] = []
    main_total: list[float] = []
    bundle_wall: list[float] = []
    bundle_infer: list[float] = []
    bundle_total: list[float] = []
    sep_wall: list[float] = []
    sep_infer: list[float] = []
    sep_total: list[float] = []

    eval_labels: list[bool] = []
    bundle_comp_rows: list[dict[str, float]] = []
    sep_comp_rows: list[dict[str, float]] = []
    sources: list[str] = []

    for idx, ex in enumerate(eval_items):
        order = ARM_CALL_PERMUTATIONS[idx % len(ARM_CALL_PERMUTATIONS)]
        arm_out: dict[str, Any] = {}
        for arm in order:
            if arm == "main_only":
                r_m, w_m = _call_timed(runner, ex.state, main_only_payload)
                p_m = r_m.noul("main")
                p_1d, _, _, _ = comb_1d.score({"main": p_m}, instructions_by_key={"main": inst_by_key["main"]}, main_key="main")
                arm_out["main_only"] = (p_m, p_1d, w_m, r_m.infer_ms or 0.0, r_m.total_ms or 0.0)
            elif arm == "bundle":
                r_b, w_b = _call_timed(runner, ex.state, canon_payload)
                pm_b = {k: r_b.noul(k) for k in q_keys}
                p_5d, _, _, _ = comb_5d.score(pm_b, instructions_by_key=inst_by_key, main_key="main")
                arm_out["bundle"] = (pm_b, p_5d, w_b, r_b.infer_ms or 0.0, r_b.total_ms or 0.0)
            else:
                pm_s, w_s, inf_s, tot_s = _run_separate_example(runner, ex.state, sep_payloads)
                p_s, _, _, _ = comb_5d.score(pm_s, instructions_by_key=inst_by_key, main_key="main")
                arm_out["separate"] = (pm_s, p_s, w_s, inf_s, tot_s)

        p_m, p_1d, wm, im, tm = arm_out["main_only"]
        pm_b, p_5d, wb, ib, tb = arm_out["bundle"]
        pm_s, p_s, ws, is_, ts = arm_out["separate"]

        eval_labels.append(ex.label)
        sources.append(ex.source)
        main_only_probs.append(p_m)
        main_only_cal_1d_probs.append(p_1d)
        raw_bundle_main_probs.append(pm_b["main"])
        fitted_bundle_probs.append(p_5d)
        sep_combiner_probs.append(p_s)
        bundle_comp_rows.append(pm_b)
        sep_comp_rows.append(pm_s)

        main_wall.append(wm)
        main_infer.append(im)
        main_total.append(tm)
        bundle_wall.append(wb)
        bundle_infer.append(ib)
        bundle_total.append(tb)
        sep_wall.append(ws)
        sep_infer.append(is_)
        sep_total.append(ts)

    arms = {
        "main_only": summarize_arm_metrics(
            main_only_probs, eval_labels, client_wall_ms=main_wall, server_infer_ms=main_infer, server_total_ms=main_total, threshold=threshold
        ),
        "main_only_calibrated_1d": summarize_arm_metrics(
            main_only_cal_1d_probs, eval_labels, client_wall_ms=main_wall, server_infer_ms=main_infer, server_total_ms=main_total, threshold=threshold
        ),
        "raw_main_in_bundle": summarize_arm_metrics(
            raw_bundle_main_probs, eval_labels, client_wall_ms=bundle_wall, server_infer_ms=bundle_infer, server_total_ms=bundle_total, threshold=threshold
        ),
        "fitted_bundle": summarize_arm_metrics(
            fitted_bundle_probs, eval_labels, client_wall_ms=bundle_wall, server_infer_ms=bundle_infer, server_total_ms=bundle_total, threshold=threshold
        ),
        "frozen_combiner_separate": summarize_arm_metrics(
            sep_combiner_probs, eval_labels, client_wall_ms=sep_wall, server_infer_ms=sep_infer, server_total_ms=sep_total, threshold=threshold
        ),
    }

    mcnemar = {
        "fitted_bundle_vs_main_only_raw": exact_mcnemar_test(main_only_probs, fitted_bundle_probs, eval_labels, threshold=threshold),
        "fitted_bundle_vs_main_only_calibrated_1d": exact_mcnemar_test(main_only_cal_1d_probs, fitted_bundle_probs, eval_labels, threshold=threshold),
        "main_only_calibrated_1d_vs_main_only_raw": exact_mcnemar_test(main_only_probs, main_only_cal_1d_probs, eval_labels, threshold=threshold),
    }

    corr_bundle = compute_pearson_matrix(bundle_comp_rows, q_keys)
    corr_sep = compute_pearson_matrix(sep_comp_rows, q_keys)
    corr_by_source = {}
    for src in sorted(set(sources)):
        short = src.split("/")[-1]
        sub_rows = [r for r, s in zip(bundle_comp_rows, sources) if s == src]
        corr_by_source[short] = compute_pearson_matrix(sub_rows, q_keys)

    return {
        "pinned_split": {k: v for k, v in split_manifest.items() if k not in ("train_family_ids", "eval_family_ids")},
        "calibrators": {
            "main_only_calibrated_1d": comb_1d.to_dict(),
            "main_in_bundle_calibrated_1d": comb_1d_from_bundle.to_dict(),
            "fitted_bundle_5d": comb_5d.to_dict(),
            "fit_summary_1d": fit_1d,
            "fit_summary_5d": fit_5d,
        },
        "arms": arms,
        "mcnemar_exact": mcnemar,
        "question_correlations_bundled": corr_bundle,
        "question_correlations_separate": corr_sep,
        "question_correlations_by_source": corr_by_source,
    }


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--endpoint",
        action="append",
        required=True,
        help="Spec of form <model>=<base_url>, passed once per model.",
    )
    ap.add_argument("--parquet", default=str(DEFAULT_WHEN2CALL_PARQUET))
    ap.add_argument("--train-per-source", type=int, default=80)
    ap.add_argument("--eval-per-source", type=int, default=160)
    ap.add_argument("--seed", type=int, default=20261204)
    ap.add_argument("--l2-reg", type=float, default=1e-2)
    ap.add_argument("--threshold", type=float, default=0.5)
    ap.add_argument("--out-json", required=True)
    args = ap.parse_args(argv)

    pairs = build_single_tool_minimal_pairs()
    models_out: dict[str, Any] = {}
    for spec in args.endpoint:
        model, base_url = spec.split("=", 1)
        health = _probe_health(base_url)
        wire_audit = run_wire_mapping_audit(
            base_url=base_url,
            model=model,
            sample_state=pairs[0]["present_state"],
        )
        polarity = run_minimal_pair_polarity_control(
            base_url=base_url,
            model=model,
            pairs=pairs,
        )
        control_eval = run_1d_and_bundle_control_eval(
            base_url=base_url,
            model=model,
            parquet_path=Path(args.parquet),
            train_per_source=args.train_per_source,
            eval_per_source=args.eval_per_source,
            seed=args.seed,
            l2_reg=args.l2_reg,
            threshold=args.threshold,
        )
        models_out[model] = {
            "health_snapshot": health,
            "wire_mapping_audit": wire_audit,
            "minimal_pair_polarity_control": polarity,
            "when2call_1d_and_bundle_eval": control_eval,
        }

    receipt = {
        "schema_version": "herb.side_questions_polarity_and_1d_control.v1",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "scope_note": "Strict $0 non-sealed dev control on codex-bubbles; zero sealed sets or prod hosts touched.",
        "minimal_pairs_count": len(pairs),
        "explicit_sq_criteria_tested": EXPLICIT_SQ_CRITERIA,
        "models": models_out,
    }
    out_p = Path(args.out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote control receipt to {out_p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
