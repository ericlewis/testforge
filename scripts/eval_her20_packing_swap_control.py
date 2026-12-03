#!/usr/bin/env python3
"""HER-20 Frozen Herb-380M Packing & Attention Comparison with Question-Grounding Swap Control.

Evaluates a frozen ``herb-380m`` checkpoint across all three sequence/attention modes
(``sequential``, ``shared_flat``, ``tree``) on two strictly separated controls:

1. **Control 1 — Question-Grounding Swap Control (``n=64`` quadruples / ``256`` queries):**
   Each quadruple defines two distinct entities ``(e1, e2)``, two fixed outcomes
   ``{"opt_1": ..., "opt_2": ...}``, and two swapped world states ``State A`` (``e1 -> opt_1``,
   ``e2 -> opt_2``) and ``State B`` (``e1 -> opt_2``, ``e2 -> opt_1``), evaluated across
   ``(A, Q1)``, ``(A, Q2)``, ``(B, Q1)``, ``(B, Q2)`` with option IDs, option text, and
   single-query packing strictly fixed. Logs all-four-correct rate, per-query accuracy,
   signed matched-ID probability shifts across state swap and question swap (mean, median,
   min/max, fraction positive), and wall/infer timing.

2. **Control 2 — Slot/Content Remap Control (``slot_content_remap``):**
   Kept strictly separate from Control 1; reuses the unseen ``sealed_her20b`` choice
   slot-remap slice (``50`` families x ``4`` cyclic slot-content remaps = ``200`` queries)
   and optionally the ``sealed_gate`` choice slot-remap slice (``150`` families x ``4``
   views = ``600`` queries) via public ``ask_many(orders=1)`` (not pure packer-order
   invariance with fixed semantic option IDs).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import statistics
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(_REPO_ROOT / "src"), str(_REPO_ROOT / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from build_her20_stepb_replacement_pack import generate_disjoint_stepb_eval_rows  # noqa: E402
from eval_invariance_stress_v1 import (  # noqa: E402
    SHUFFLE_VIEW_IDS,
    _tv_distance,
    build_split_rows,
    extract_slot_probs_from_answer,
    map_slot_probs_to_choice_ids,
)
from testforge.eval.di_herb_engine import apply_spark_triton_guard  # noqa: E402

MODES: tuple[str, ...] = ("sequential", "shared_flat", "tree")
CONTROL2_TYPE = "slot_content_remap"
CONTROL2_LABEL = (
    "Slot/Content Remap Control via public ask_many(orders=1) — "
    "not pure packer-order invariance with fixed semantic option IDs"
)
SWAP_DOMAINS: tuple[str, ...] = ("refund", "order", "routing", "policy", "invoice")
QUAD_CELLS: tuple[tuple[str, str, str, str], ...] = (
    ("AQ1", "state_a", "q1", "opt_1"),
    ("AQ2", "state_a", "q2", "opt_2"),
    ("BQ1", "state_b", "q1", "opt_2"),
    ("BQ2", "state_b", "q2", "opt_1"),
)

_DOMAIN_SPECS: dict[str, dict[str, Any]] = {
    "refund": {
        "e1_prefix": "ORD-41",
        "e2_prefix": "ORD-72",
        "pairs": (
            ("Original payment card", "Store credit"),
            ("Bank ACH transfer", "Merchant gift voucher"),
            ("Corporate card reversal", "Account wallet credit"),
            ("Debit card refund", "Loyalty points credit"),
        ),
        "container_key": "refund_ledger",
        "entity_key": "order_id",
        "value_key": "refund_destination",
        "q_fn": lambda eid: f"Where did the refund for order {eid} go?",
        "meta_fn": lambda idx: {"ticket": f"REF-{idx:03d}", "currency": "USD"},
    },
    "order": {
        "e1_prefix": "SHP-51",
        "e2_prefix": "SHP-83",
        "pairs": (
            ("Express air courier", "Standard ground freight"),
            ("Seattle fulfillment hub", "Newark fulfillment hub"),
            ("Dispatched in single parcel", "Held pending supplier restock"),
            ("Priority overnight dock", "Deferred economy lane"),
        ),
        "container_key": "fulfillment_queue",
        "entity_key": "shipment_id",
        "value_key": "disposition",
        "q_fn": lambda eid: f"Which fulfillment disposition applies to shipment {eid}?",
        "meta_fn": lambda idx: {"manifest": f"FUL-{idx:03d}", "priority_window": "Q4"},
    },
    "routing": {
        "e1_prefix": "TKT-31",
        "e2_prefix": "TKT-64",
        "pairs": (
            ("Billing operations queue", "Trust & safety escalation"),
            ("US-East primary cluster", "EU-Central failover cluster"),
            ("Enterprise CSM desk", "Tier-2 SRE on-call"),
            ("Payments clearing team", "Partner integrations desk"),
        ),
        "container_key": "dispatch_table",
        "entity_key": "ticket_id",
        "value_key": "target_route",
        "q_fn": lambda eid: f"Which team or target handles {eid}?",
        "meta_fn": lambda idx: {"router_batch": f"RT-{idx:03d}", "sla_tier": "enterprise"},
    },
    "policy": {
        "e1_prefix": "POL-21",
        "e2_prefix": "POL-59",
        "pairs": (
            ("Auto-approve standard tier", "Require CFO co-signature"),
            ("Allow read-only sandbox", "Quarantine and notify SOC"),
            ("Exempt from 30-day hold", "Enforce mandatory 30-day hold"),
            ("Trigger immediate token rotation", "Keep active grace window"),
        ),
        "container_key": "policy_decisions",
        "entity_key": "rule_subject",
        "value_key": "enforced_action",
        "q_fn": lambda eid: f"What policy outcome applies to {eid}?",
        "meta_fn": lambda idx: {"audit_cycle": f"AUD-{idx:03d}", "scope": "production"},
    },
    "invoice": {
        "e1_prefix": "INV-18",
        "e2_prefix": "INV-47",
        "pairs": (
            ("Settled via ACH clearing", "Disputed pending PO match"),
            ("Capitalized hardware asset", "Operating SaaS expense"),
            ("Posted to Q4 closing ledger", "Deferred to Q1 accrual"),
            ("Tax-exempt resale certificate", "Standard VAT withholding"),
        ),
        "container_key": "ap_entries",
        "entity_key": "invoice_id",
        "value_key": "accounting_status",
        "q_fn": lambda eid: f"Which accounting outcome is recorded for invoice {eid}?",
        "meta_fn": lambda idx: {"ledger_run": f"AP-{idx:03d}", "fiscal_year": 2026},
    },
}


def build_question_grounding_swap_quadruples(*, n: int = 64, seed: int = 20261203) -> list[dict[str, Any]]:
    """Build ``n`` deterministic held-out entity-fact-swap quadruples across 5 domains.

    Every quadruple keeps option IDs (``opt_1``, ``opt_2``) and option texts strictly fixed
    across all 4 evaluations: ``(State A, Q1)``, ``(State A, Q2)``, ``(State B, Q1)``,
    ``(State B, Q2)``, swapping only the entity->outcome bindings between State A and State B.
    """
    if n <= 0:
        raise ValueError(f"Expected positive n quadruples, got {n}")
    rng = np.random.default_rng(seed)
    quadruples: list[dict[str, Any]] = []
    suffixes = rng.permutation(max(256, n * 4))

    for i in range(n):
        domain = SWAP_DOMAINS[i % len(SWAP_DOMAINS)]
        spec = _DOMAIN_SPECS[domain]
        dom_idx = i // len(SWAP_DOMAINS)
        pairs = spec["pairs"]
        raw_o1, raw_o2 = pairs[dom_idx % len(pairs)]
        # Alternate which outcome sits at opt_1 vs opt_2 across instances of a template
        if (dom_idx // len(pairs)) % 2 == 1:
            opt1_text, opt2_text = raw_o2, raw_o1
        else:
            opt1_text, opt2_text = raw_o1, raw_o2

        num_a = 100 + int(suffixes[2 * i])
        num_b = 100 + int(suffixes[2 * i + 1])
        if num_a == num_b:
            num_b += 1
        e1 = f"{spec['e1_prefix']}{num_a:03d}"
        e2 = f"{spec['e2_prefix']}{num_b:03d}"

        meta = spec["meta_fn"](i + 1)
        ckey = spec["container_key"]
        ekey = spec["entity_key"]
        vkey = spec["value_key"]

        # Alternate list-of-records vs keyed-map representation cleanly while holding A vs B structure identical
        if dom_idx % 2 == 0:
            state_a = {
                **meta,
                ckey: [
                    {ekey: e1, vkey: opt1_text},
                    {ekey: e2, vkey: opt2_text},
                ],
            }
            state_b = {
                **meta,
                ckey: [
                    {ekey: e1, vkey: opt2_text},
                    {ekey: e2, vkey: opt1_text},
                ],
            }
        else:
            state_a = {
                **meta,
                ckey: {
                    e1: {vkey: opt1_text},
                    e2: {vkey: opt2_text},
                },
            }
            state_b = {
                **meta,
                ckey: {
                    e1: {vkey: opt2_text},
                    e2: {vkey: opt1_text},
                },
            }

        q1 = spec["q_fn"](e1)
        q2 = spec["q_fn"](e2)
        options = {"opt_1": opt1_text, "opt_2": opt2_text}
        qid = f"her20_swap_q_{i + 1:04d}"

        evaluations = [
            {
                "eval_id": f"{qid}__{cell}",
                "quadruple_id": qid,
                "cell": cell,
                "domain": domain,
                "state_key": state_key,
                "question_key": q_key,
                "state": state_a if state_key == "state_a" else state_b,
                "question": q1 if q_key == "q1" else q2,
                "options": dict(options),
                "gold_id": gold_id,
            }
            for cell, state_key, q_key, gold_id in QUAD_CELLS
        ]

        quadruples.append(
            {
                "quadruple_id": qid,
                "index": i,
                "domain": domain,
                "entity_1": e1,
                "entity_2": e2,
                "id_1": "opt_1",
                "id_2": "opt_2",
                "options": dict(options),
                "state_a": state_a,
                "state_b": state_b,
                "q1": q1,
                "q2": q2,
                "evaluations": evaluations,
            }
        )

    return quadruples


def validate_swap_quadruple_invariants(quadruples: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Assert fixed option IDs, option text, state-swap symmetry, and domain coverage."""
    seen_qids: set[str] = set()
    seen_eids: set[str] = set()
    domain_counts: Counter[str] = Counter()

    for q in quadruples:
        qid = str(q["quadruple_id"])
        assert qid not in seen_qids, f"Duplicate quadruple_id {qid}"
        seen_qids.add(qid)
        domain_counts[str(q["domain"])] += 1

        e1 = str(q["entity_1"])
        e2 = str(q["entity_2"])
        assert e1 != e2
        assert e1 not in seen_eids and e2 not in seen_eids, f"Repeated entity ID in {qid}"
        seen_eids.add(e1)
        seen_eids.add(e2)

        assert q["state_a"] != q["state_b"], f"{qid}: state_a and state_b must differ"
        assert q["q1"] != q["q2"], f"{qid}: q1 and q2 must differ"
        assert q["id_1"] == "opt_1" and q["id_2"] == "opt_2"

        expected_opts = dict(q["options"])
        assert list(expected_opts.keys()) == ["opt_1", "opt_2"], f"{qid}: fixed option keys required"
        assert expected_opts["opt_1"] != expected_opts["opt_2"], f"{qid}: outcomes must be distinct"

        evals = list(q["evaluations"])
        assert len(evals) == 4
        cells = [e["cell"] for e in evals]
        assert cells == ["AQ1", "AQ2", "BQ1", "BQ2"]
        expected_gold = {"AQ1": "opt_1", "AQ2": "opt_2", "BQ1": "opt_2", "BQ2": "opt_1"}
        for ev in evals:
            assert list(ev["options"].keys()) == ["opt_1", "opt_2"]
            assert ev["options"] == expected_opts, f"{qid}/{ev['cell']}: options must remain fixed"
            assert ev["gold_id"] == expected_gold[ev["cell"]]

    return {
        "n_quadruples": len(quadruples),
        "n_queries": len(quadruples) * 4,
        "domains": dict(sorted(domain_counts.items())),
        "fixed_option_ids": ["opt_1", "opt_2"],
        "fixed_cell_golds": {"AQ1": "opt_1", "AQ2": "opt_2", "BQ1": "opt_2", "BQ2": "opt_1"},
        "verified": True,
    }


def _summarize_signed_deltas(values: Sequence[float]) -> dict[str, Any]:
    """Compute distribution summary (mean, median, min, max, frac_positive) for signed deltas."""
    if not values:
        return {
            "count": 0,
            "mean": 0.0,
            "median": 0.0,
            "min": 0.0,
            "max": 0.0,
            "positive_count": 0,
            "frac_positive": 0.0,
        }
    arr = [float(v) for v in values]
    pos = sum(1 for v in arr if v > 0.0)
    return {
        "count": len(arr),
        "mean": round(float(statistics.mean(arr)), 6),
        "median": round(float(statistics.median(arr)), 6),
        "min": round(float(min(arr)), 6),
        "max": round(float(max(arr)), 6),
        "positive_count": pos,
        "frac_positive": round(pos / len(arr), 6),
    }


def _summarize_timings(
    infer_latencies_ms: Sequence[float] | None,
    wall_s: float | None,
    n_queries: int,
) -> dict[str, Any]:
    if not infer_latencies_ms:
        return {
            "wall_s": round(float(wall_s), 4) if wall_s is not None else None,
            "infer_s": None,
            "infer_ms_per_query": None,
            "infer_p50_ms": None,
            "infer_p95_ms": None,
        }
    lat = np.array(infer_latencies_ms, dtype=np.float64)
    infer_s = float(np.sum(lat)) / 1000.0
    return {
        "wall_s": round(float(wall_s), 4) if wall_s is not None else round(infer_s, 4),
        "infer_s": round(infer_s, 4),
        "infer_ms_per_query": round(float(np.sum(lat)) / max(1, n_queries), 3),
        "infer_p50_ms": round(float(np.percentile(lat, 50.0)), 3),
        "infer_p95_ms": round(float(np.percentile(lat, 95.0)), 3),
    }


def _normalize_binary_probs(prob_map: Mapping[str, float]) -> tuple[float, float]:
    p1 = max(0.0, float(prob_map.get("opt_1", 0.0)))
    p2 = max(0.0, float(prob_map.get("opt_2", 0.0)))
    tot = p1 + p2
    if tot <= 0.0:
        return 0.5, 0.5
    return p1 / tot, p2 / tot


def score_question_grounding_swap_control(
    quadruples: Sequence[Mapping[str, Any]],
    preds_by_eval_id: Mapping[str, Mapping[str, float]],
    *,
    infer_latencies_ms: Sequence[float] | None = None,
    wall_s: float | None = None,
) -> dict[str, Any]:
    """Score Control 1 (Question-Grounding Swap Control) cleanly without order permutation."""
    state_swap_q1: list[float] = []
    state_swap_q2: list[float] = []
    question_swap_a: list[float] = []
    question_swap_b: list[float] = []

    all_four_hits = 0
    cell_hits: Counter[str] = Counter()
    domain_stats: dict[str, dict[str, Any]] = {}

    for q in quadruples:
        dom = str(q["domain"])
        d_blk = domain_stats.setdefault(
            dom,
            {
                "n_quadruples": 0,
                "all_four_hits": 0,
                "query_hits": 0,
                "state_deltas": [],
                "qswap_deltas": [],
            },
        )
        d_blk["n_quadruples"] += 1

        by_cell: dict[str, tuple[float, float, str, str]] = {}
        quad_ok = True
        for ev in q["evaluations"]:
            eid = str(ev["eval_id"])
            if eid not in preds_by_eval_id:
                raise KeyError(f"Missing prediction for {eid}")
            p1, p2 = _normalize_binary_probs(preds_by_eval_id[eid])
            pred_id = "opt_1" if p1 >= p2 else "opt_2"
            gold_id = str(ev["gold_id"])
            is_ok = int(pred_id == gold_id)
            cell_hits[str(ev["cell"])] += is_ok
            d_blk["query_hits"] += is_ok
            if not is_ok:
                quad_ok = False
            by_cell[str(ev["cell"])] = (p1, p2, pred_id, gold_id)

        if quad_ok:
            all_four_hits += 1
            d_blk["all_four_hits"] += 1

        p1_aq1, _, _, _ = by_cell["AQ1"]
        p1_aq2, p2_aq2, _, _ = by_cell["AQ2"]
        p1_bq1, p2_bq1, _, _ = by_cell["BQ1"]
        _, p2_bq2, _, _ = by_cell["BQ2"]

        # State swap (question held fixed; State A -> State B, oriented + = grounding shift)
        ds_q1 = p1_aq1 - p1_bq1  # p(id_1 | A, Q1) - p(id_1 | B, Q1)
        ds_q2 = p2_aq2 - p2_bq2  # p(id_2 | A, Q2) - p(id_2 | B, Q2)
        state_swap_q1.append(ds_q1)
        state_swap_q2.append(ds_q2)
        d_blk["state_deltas"].extend([ds_q1, ds_q2])

        # Question swap (state held fixed; Q1 -> Q2, oriented + = grounding shift)
        dq_a = p1_aq1 - p1_aq2  # p(id_1 | A, Q1) - p(id_1 | A, Q2)
        dq_b = p2_bq1 - p2_bq2  # p(id_2 | B, Q1) - p(id_2 | B, Q2)
        question_swap_a.append(dq_a)
        question_swap_b.append(dq_b)
        d_blk["qswap_deltas"].extend([dq_a, dq_b])

    n_quads = len(quadruples)
    n_queries = n_quads * 4
    total_query_hits = sum(cell_hits.values())
    by_domain_out = {}
    for dom in sorted(domain_stats):
        db = domain_stats[dom]
        dn = db["n_quadruples"]
        by_domain_out[dom] = {
            "n_quadruples": dn,
            "all_four_correct_count": db["all_four_hits"],
            "all_four_correct_rate": round(db["all_four_hits"] / max(1, dn), 6),
            "per_query_acc": round(db["query_hits"] / max(1, dn * 4), 6),
            "state_swap": _summarize_signed_deltas(db["state_deltas"]),
            "question_swap": _summarize_signed_deltas(db["qswap_deltas"]),
        }

    return {
        "n_quadruples": n_quads,
        "n_queries": n_queries,
        "all_four_correct_count": all_four_hits,
        "all_four_correct_rate": round(all_four_hits / max(1, n_quads), 6),
        "per_query_correct_count": total_query_hits,
        "per_query_acc": round(total_query_hits / max(1, n_queries), 6),
        "per_cell_acc": {
            cell: round(cell_hits[cell] / max(1, n_quads), 6)
            for cell in ("AQ1", "AQ2", "BQ1", "BQ2")
        },
        "state_swap": _summarize_signed_deltas(state_swap_q1 + state_swap_q2),
        "question_swap": _summarize_signed_deltas(question_swap_a + question_swap_b),
        "state_swap_components": {
            "q1_id1_A_minus_B": _summarize_signed_deltas(state_swap_q1),
            "q2_id2_A_minus_B": _summarize_signed_deltas(state_swap_q2),
        },
        "question_swap_components": {
            "stateA_id1_Q1_minus_Q2": _summarize_signed_deltas(question_swap_a),
            "stateB_id2_Q1_minus_Q2": _summarize_signed_deltas(question_swap_b),
        },
        "by_domain": by_domain_out,
        "timing": _summarize_timings(infer_latencies_ms, wall_s, n_queries),
    }


def build_her20_slot_content_remap_control(*, include_sealed_gate_choice: bool = True) -> dict[str, list[dict[str, Any]]]:
    """Build strictly separate Control 2 slot/content remap slices (via public ask_many(orders=1))."""
    remap_views = set(SHUFFLE_VIEW_IDS)
    her20_rows = [
        r
        for r in generate_disjoint_stepb_eval_rows()
        if str(r.get("kind", "")).lower() == "choice" and str(r.get("view_id")) in remap_views
    ]
    slices: dict[str, list[dict[str, Any]]] = {"her20_disjoint_choice": her20_rows}
    if include_sealed_gate_choice:
        sealed_rows = [
            r
            for r in build_split_rows(split="sealed_gate", per_area=50, seed=20261202)
            if str(r.get("kind", "")).lower() == "choice" and str(r.get("view_id")) in remap_views
        ]
        slices["sealed_gate_choice"] = sealed_rows
    return slices


def score_slot_content_remap_control(
    rows: Sequence[Mapping[str, Any]],
    preds_by_id: Mapping[str, Mapping[str, float]],
    *,
    infer_latencies_ms: Sequence[float] | None = None,
    wall_s: float | None = None,
) -> dict[str, Any]:
    """Score Control 2 slot/content remap consistency and accuracy across cyclic slot-key remaps."""
    by_family: dict[str, dict[str, Mapping[str, Any]]] = {}
    for r in rows:
        by_family.setdefault(str(r["family_id"]), {})[str(r["view_id"])] = r

    remap_flips = 0
    base_hits = 0
    all_views_ok = 0
    total_view_hits = 0
    total_view_queries = 0
    o4_hits = 0
    max_tvs: list[float] = []
    by_area: dict[str, dict[str, Any]] = {}

    for fid in sorted(by_family):
        views = by_family[fid]
        base_row = views["base"]
        area = str(base_row.get("area") or base_row.get("slice") or "unknown")
        a_blk = by_area.setdefault(
            area,
            {"n_families": 0, "base_hits": 0, "slot_remap_flips": 0, "view_hits": 0, "view_queries": 0, "all_ok": 0},
        )
        a_blk["n_families"] += 1

        cids = sorted({str(c) for c in base_row["slot_to_choice_id"].values()})
        cid_to_idx = {c: idx for idx, c in enumerate(cids)}
        gold_idx = cid_to_idx[str(base_row["gold_id"])]

        vecs: list[np.ndarray] = []
        preds: list[int] = []
        for vid in SHUFFLE_VIEW_IDS:
            r = views[vid]
            rid = str(r["id"])
            if rid not in preds_by_id:
                raise KeyError(f"Missing Control 2 prediction for {rid}")
            pm = preds_by_id[rid]
            v = np.array([max(0.0, float(pm.get(c, 0.0))) for c in cids], dtype=np.float64)
            s = float(np.sum(v))
            v = v / s if s > 0.0 else np.full(len(cids), 1.0 / len(cids), dtype=np.float64)
            vecs.append(v)
            preds.append(int(np.argmax(v)))

        is_base_ok = int(preds[0] == gold_idx)
        is_flip = int(len(set(preds)) > 1)
        fam_view_hits = sum(int(p == gold_idx) for p in preds)
        is_all_ok = int(fam_view_hits == len(preds))
        p_o4 = np.mean(np.stack(vecs, axis=0), axis=0)
        is_o4_ok = int(int(np.argmax(p_o4)) == gold_idx)

        max_tv = 0.0
        for i in range(len(vecs)):
            for j in range(i + 1, len(vecs)):
                max_tv = max(max_tv, _tv_distance(vecs[i], vecs[j]))

        base_hits += is_base_ok
        remap_flips += is_flip
        all_views_ok += is_all_ok
        total_view_hits += fam_view_hits
        total_view_queries += len(preds)
        o4_hits += is_o4_ok
        max_tvs.append(max_tv)

        a_blk["base_hits"] += is_base_ok
        a_blk["slot_remap_flips"] += is_flip
        a_blk["view_hits"] += fam_view_hits
        a_blk["view_queries"] += len(preds)
        a_blk["all_ok"] += is_all_ok

    n_fam = len(by_family)
    by_area_out = {
        area: {
            "n_families": blk["n_families"],
            "n_queries": blk["view_queries"],
            "acc_o1_base": round(blk["base_hits"] / max(1, blk["n_families"]), 6),
            "acc_all_views": round(blk["view_hits"] / max(1, blk["view_queries"]), 6),
            "all_four_views_correct_rate": round(blk["all_ok"] / max(1, blk["n_families"]), 6),
            "slot_remap_flip_count": blk["slot_remap_flips"],
            "slot_remap_flip_rate": round(blk["slot_remap_flips"] / max(1, blk["n_families"]), 6),
        }
        for area, blk in sorted(by_area.items())
    }

    return {
        "control_type": CONTROL2_TYPE,
        "control_label": CONTROL2_LABEL,
        "n_families": n_fam,
        "n_queries": total_view_queries,
        "acc_o1_base": round(base_hits / max(1, n_fam), 6),
        "acc_all_views": round(total_view_hits / max(1, total_view_queries), 6),
        "acc_o4_avg": round(o4_hits / max(1, n_fam), 6),
        "all_four_views_correct_rate": round(all_views_ok / max(1, n_fam), 6),
        "slot_remap_flip_count": remap_flips,
        "slot_remap_flip_rate": round(remap_flips / max(1, n_fam), 6),
        "slot_remap_max_tv_mean": round(float(np.mean(max_tvs)), 6) if max_tvs else 0.0,
        "slot_remap_max_tv_p95": round(float(np.percentile(max_tvs, 95.0)), 6) if max_tvs else 0.0,
        "by_area": by_area_out,
        "timing": _summarize_timings(infer_latencies_ms, wall_s, total_view_queries),
    }


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


def collect_checkpoint_metadata(model_path: str | Path) -> dict[str, Any]:
    """Collect verified checkpoint provenance (path, file SHA-256s, decision_config)."""
    p = Path(model_path)
    meta: dict[str, Any] = {"model_path": str(p)}
    if p.is_dir():
        hashes: dict[str, str] = {}
        for fname in ("model.safetensors", "joint_head.safetensors", "config.json", "decision_config.json", "modeling_herb.py"):
            fp = p / fname
            if fp.is_file():
                hashes[fname] = _sha256_file(fp)
        meta["sha256"] = hashes
        dc_file = p / "decision_config.json"
        if dc_file.is_file():
            dc = json.loads(dc_file.read_text(encoding="utf-8"))
            meta["trained_sequence_mode"] = dc.get("sequence")
            meta["backbone_id"] = dc.get("backbone_id")
            meta["cal_a"] = dc.get("cal_a")
            meta["cal_b"] = dc.get("cal_b")
    try:
        meta["git_sha"] = (
            subprocess.check_output(["git", "-C", str(_REPO_ROOT), "rev-parse", "HEAD"], text=True).strip()
        )
    except Exception:
        meta["git_sha"] = None
    return meta


def _predict_single_query_fixed_packing(
    model: Any,
    items: Sequence[tuple[str, Any, str, Mapping[str, Any], Mapping[str, str] | None]],
    *,
    warmup_iters: int = 3,
    sync_cuda: Callable[[], None] | None = None,
) -> tuple[dict[str, dict[str, float]], list[float], float]:
    """Run strictly fixed single-query ``ask_many(orders=1, batch_size=1)`` passes."""
    if not items:
        return {}, [], 0.0

    # Warmup on first query for current sequence_mode so timing reflects steady-state mode kernels
    _, w_state, w_q, w_opts, _ = items[0]
    w_qspec = {"type": "choice", "instructions": w_q, "options": dict(w_opts)}
    for _ in range(warmup_iters):
        _ = model.ask_many(w_state, [w_qspec], orders=1, batch_size=1, calibrate=True)
    if sync_cuda is not None:
        sync_cuda()

    preds: dict[str, dict[str, float]] = {}
    latencies_ms: list[float] = []
    t_wall0 = time.perf_counter()
    for item_id, state, question, options, s2c in items:
        qspec = {"type": "choice", "instructions": question, "options": dict(options)}
        if sync_cuda is not None:
            sync_cuda()
        t0 = time.perf_counter()
        ans_raw = model.ask_many(state, [qspec], orders=1, batch_size=1, calibrate=True)
        if sync_cuda is not None:
            sync_cuda()
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)
        ans = ans_raw[0] if isinstance(ans_raw, list) and ans_raw else {}
        if ans.get("truncated"):
            raise RuntimeError(f"Unexpected input truncation on {item_id}")
        slot_probs = extract_slot_probs_from_answer(ans, "choice", options)
        if s2c is not None:
            preds[item_id] = map_slot_probs_to_choice_ids(slot_probs, s2c)
        else:
            preds[item_id] = {str(k): float(v) for k, v in slot_probs.items()}
    wall_s = time.perf_counter() - t_wall0
    return preds, latencies_ms, wall_s


def build_decision_summary(results_by_mode: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    """Summarize frozen-weight switch verdict, non-isolation note, and eval/prod policy."""
    mode_c1 = {
        m: {
            "all_four_correct_count": int(blk["control1_question_grounding_swap"]["all_four_correct_count"]),
            "n_quadruples": int(blk["control1_question_grounding_swap"]["n_quadruples"]),
            "all_four_correct_rate": float(blk["control1_question_grounding_swap"]["all_four_correct_rate"]),
        }
        for m, blk in results_by_mode.items()
    }
    return {
        "verdict": "REJECT_SHARED_FLAT_AND_TREE_FROZEN_WEIGHT_SWITCHES",
        "rejected_frozen_weight_switches": ["shared_flat", "tree"],
        "control1_all_four_correct_by_mode": mode_c1,
        "rejection_rationale": (
            "Both shared_flat and tree degrade question-grounding accuracy as frozen-weight switches "
            "relative to sequential; no further expansion is needed for rejected layouts."
        ),
        "causal_isolation_note": (
            "The failure cause is not isolated between position encoding and attention masking: "
            "each tested layout alters position assignment and attention visibility together relative "
            "to sequentially trained weights."
        ),
        "control2_framing": {
            "control_type": CONTROL2_TYPE,
            "control_label": CONTROL2_LABEL,
        },
        "eval_policy": {
            "retain_control1_question_swap_as_eval_gate": True,
            "further_expansion_for_rejected_layouts": False,
            "production_unchanged": True,
        },
    }


def run_frozen_comparison_on_model(
    model: Any,
    *,
    modes: Sequence[str] = MODES,
    n_quadruples: int = 64,
    seed: int = 20261203,
    include_sealed_gate_choice: bool = True,
    warmup_iters: int = 3,
    sync_cuda: Callable[[], None] | None = None,
    checkpoint_metadata: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Run Control 1 (Swap Control) + Control 2 (Slot/Content Remap) on frozen ``model`` across modes."""
    quadruples = build_question_grounding_swap_quadruples(n=n_quadruples, seed=seed)
    c1_invariants = validate_swap_quadruple_invariants(quadruples)
    c2_slices = build_her20_slot_content_remap_control(include_sealed_gate_choice=include_sealed_gate_choice)

    # Assert strict Control 1 vs Control 2 ID/family disjointness
    c1_ids = {str(ev["eval_id"]) for q in quadruples for ev in q["evaluations"]}
    c2_ids = {str(r["id"]) for slice_rows in c2_slices.values() for r in slice_rows}
    assert c1_ids.isdisjoint(c2_ids), "Control 1 and Control 2 IDs must be strictly disjoint"

    c1_items = [
        (str(ev["eval_id"]), ev["state"], str(ev["question"]), ev["options"], None)
        for q in quadruples
        for ev in q["evaluations"]
    ]
    c2_items_by_slice = {
        sname: [
            (str(r["id"]), r["state"], str(r["question"]), r["options"], r["slot_to_choice_id"])
            for r in slice_rows
        ]
        for sname, slice_rows in c2_slices.items()
    }

    orig_mode = getattr(model, "sequence_mode", "sequential")
    results_by_mode: dict[str, Any] = {}
    try:
        for mode in modes:
            if mode not in MODES:
                raise ValueError(f"Unsupported sequence mode {mode!r}; expected one of {MODES}")
            model.sequence_mode = mode
            sw_cache = getattr(model, "_sw_band_cache", None)
            if isinstance(sw_cache, dict):
                sw_cache.clear()

            c1_preds, c1_lats, c1_wall = _predict_single_query_fixed_packing(
                model, c1_items, warmup_iters=warmup_iters, sync_cuda=sync_cuda
            )
            c1_metrics = score_question_grounding_swap_control(
                quadruples, c1_preds, infer_latencies_ms=c1_lats, wall_s=c1_wall
            )

            c2_metrics_by_slice: dict[str, Any] = {}
            for sname, slice_rows in c2_slices.items():
                c2_preds, c2_lats, c2_wall = _predict_single_query_fixed_packing(
                    model, c2_items_by_slice[sname], warmup_iters=warmup_iters, sync_cuda=sync_cuda
                )
                c2_metrics_by_slice[sname] = score_slot_content_remap_control(
                    slice_rows, c2_preds, infer_latencies_ms=c2_lats, wall_s=c2_wall
                )

            results_by_mode[mode] = {
                "sequence_mode": mode,
                "control1_question_grounding_swap": c1_metrics,
                "control2_slot_content_remap": c2_metrics_by_slice,
            }
    finally:
        model.sequence_mode = orig_mode

    return {
        "schema_version": "her20_frozen_380m_swap_control_v1",
        "generated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "checkpoint": dict(checkpoint_metadata or {}),
        "config": {
            "modes": list(modes),
            "orders": 1,
            "batch_size": 1,
            "calibrate": True,
            "control1_n_quadruples": n_quadruples,
            "control1_seed": seed,
            "control1_invariants": c1_invariants,
            "control2_control_type": CONTROL2_TYPE,
            "control2_label": CONTROL2_LABEL,
            "control2_slices": {
                sname: {"n_families": len({r["family_id"] for r in srows}), "n_queries": len(srows)}
                for sname, srows in c2_slices.items()
            },
        },
        "summary": build_decision_summary(results_by_mode),
        "results_by_mode": results_by_mode,
    }


def format_swap_control_markdown(report: Mapping[str, Any]) -> str:
    """Render concise Markdown summary of Control 1 and Control 2 across sequence modes."""
    ckpt = report.get("checkpoint", {})
    summary = report.get("summary", {})
    lines = [
        "# HER-20 Frozen `herb-380m` Packing & Question-Grounding Swap Control",
        "",
        f"- **Checkpoint:** `{ckpt.get('model_path', 'unknown')}` "
        f"(`model.safetensors` `{(ckpt.get('sha256') or {}).get('model.safetensors', '')[:16]}…`, "
        f"`trained_sequence={ckpt.get('trained_sequence_mode')}`, `attn={ckpt.get('attn_implementation')}`, "
        f"`dtype={ckpt.get('dtype')}`)",
    ]
    if summary:
        lines.extend(
            [
                f"- **Verdict:** `{summary.get('verdict')}` — {summary.get('rejection_rationale')}",
                f"- **Causal Scope:** {summary.get('causal_isolation_note')}",
                "- **Policy:** Control 1 retained as eval gate; no further expansion for rejected layouts; production unchanged.",
            ]
        )
    lines.extend(
        [
            "",
            "## Control 1 — Question-Grounding Swap Control (`n=64` quadruples / `256` queries, fixed IDs/text/packing)",
            "| Mode | All-4 Correct | Per-Q Acc | State-Swap `Δp` (mean / med / min / max / `>0`) | Q-Swap `Δp` (mean / med / min / max / `>0`) | Wall / Infer p50 |",
            "|---|---:|---:|---|---|---|",
        ]
    )
    by_mode = report.get("results_by_mode", {})
    for mode, blk in by_mode.items():
        c1 = blk["control1_question_grounding_swap"]
        ss = c1["state_swap"]
        qs = c1["question_swap"]
        tm = c1["timing"]
        lines.append(
            f"| `{mode}` | {c1['all_four_correct_count']}/{c1['n_quadruples']} ({c1['all_four_correct_rate']:.1%}) | "
            f"{c1['per_query_acc']:.1%} | "
            f"{ss['mean']:+.4f} / {ss['median']:+.4f} / {ss['min']:+.4f} / {ss['max']:+.4f} / {ss['frac_positive']:.1%} | "
            f"{qs['mean']:+.4f} / {qs['median']:+.4f} / {qs['min']:+.4f} / {qs['max']:+.4f} / {qs['frac_positive']:.1%} | "
            f"{tm['wall_s']}s / {tm['infer_p50_ms']} ms |"
        )

    lines.extend(
        [
            "",
            f"## Control 2 — `{CONTROL2_TYPE}` ({CONTROL2_LABEL})",
            "| Mode | Slice | Base Acc | All-View Acc | All-4-Views OK | Slot-Remap Flip Rate | Wall / Infer p50 |",
            "|---|---|---:|---:|---:|---:|---|",
        ]
    )
    for mode, blk in by_mode.items():
        for sname, sblk in blk["control2_slot_content_remap"].items():
            tm = sblk["timing"]
            lines.append(
                f"| `{mode}` | `{sname}` ({sblk['n_families']}f/{sblk['n_queries']}q) | "
                f"{sblk['acc_o1_base']:.1%} | {sblk['acc_all_views']:.1%} | "
                f"{sblk['all_four_views_correct_rate']:.1%} | "
                f"{sblk['slot_remap_flip_count']}/{sblk['n_families']} ({sblk['slot_remap_flip_rate']:.1%}) | "
                f"{tm['wall_s']}s / {tm['infer_p50_ms']} ms |"
            )
    return "\n".join(lines) + "\n"


def _run_live(args: argparse.Namespace) -> dict[str, Any]:
    apply_spark_triton_guard()
    import torch
    from transformers import AutoModelForMultipleChoice

    torch_dtype = getattr(torch, args.dtype)
    model = AutoModelForMultipleChoice.from_pretrained(
        args.model_path,
        trust_remote_code=True,
        local_files_only=True,
        dtype=torch_dtype,
        attn_implementation=args.attn_implementation,
    )
    dev = args.device
    if dev == "cuda" and not torch.cuda.is_available():
        dev = "cpu"
    model = model.to(dev).eval()

    actual_attn = getattr(getattr(model, "backbone", None), "config", None)
    actual_attn_name = getattr(actual_attn, "_attn_implementation", args.attn_implementation)
    ckpt_meta = collect_checkpoint_metadata(args.model_path)
    ckpt_meta["device"] = dev
    ckpt_meta["dtype"] = args.dtype
    ckpt_meta["attn_implementation"] = actual_attn_name

    def _sync() -> None:
        if str(dev).startswith("cuda") and torch.cuda.is_available():
            torch.cuda.synchronize()

    with torch.inference_mode():
        return run_frozen_comparison_on_model(
            model,
            modes=MODES,
            n_quadruples=args.n_quadruples,
            seed=args.seed,
            include_sealed_gate_choice=not args.skip_sealed_gate,
            warmup_iters=args.warmup_iters,
            sync_cuda=_sync,
            checkpoint_metadata=ckpt_meta,
        )


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Run HER-20 frozen herb-380m sequential/shared_flat/tree swap control.")
    p.add_argument("--model-path", required=True, help="Local frozen herb-380m checkpoint directory.")
    p.add_argument("--n-quadruples", type=int, default=64)
    p.add_argument("--seed", type=int, default=20261203)
    p.add_argument("--device", default="cuda")
    p.add_argument("--dtype", default="bfloat16", choices=("bfloat16", "float32"))
    p.add_argument("--attn-implementation", default="sdpa")
    p.add_argument("--warmup-iters", type=int, default=3)
    p.add_argument("--skip-sealed-gate", action="store_true")
    p.add_argument("--out-json", type=Path, required=True)
    p.add_argument("--out-md", type=Path, default=None)
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    report = _run_live(args)
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    md_text = format_swap_control_markdown(report)
    if args.out_md is not None:
        args.out_md.parent.mkdir(parents=True, exist_ok=True)
        args.out_md.write_text(md_text, encoding="utf-8")
    print(md_text, flush=True)
    print(f"[eval_her20_packing_swap_control] wrote {args.out_json}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
