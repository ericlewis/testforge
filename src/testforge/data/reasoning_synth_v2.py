"""Pod 4A Frontier Commercial-Clean Reasoning Synthesizers (`#916`).

Provides deterministic, mathematically verified, strictly ``commercial_clean``
(`synthetic-internal` / `Apache-2.0`) generators and teacher converters for
the 5 weak DI `0.3` slices targeted by ``commercial_clean_reasoning_v2``:
  1. ``ragtruth_long_ctx_noul`` — long-context grounded vs subtly perturbed hallucination `noul`.
  2. ``causal_dag`` — exact Bayes-Ball d-separation, backdoor adjustment, ``do(X)`` ATE, and counterfactuals.
  3. ``python_exec_trace`` — safe restricted Python execution tracing & AST-mutated distractors.
  4. ``sci_clinical_nli`` — quantitative clinical/scientific trial NLI (entailment/contradiction/neutral).
  5. ``irony_sarcasm`` — contrastive sarcastic/ironic vs literal pragmatic interpretation.
"""

from __future__ import annotations

import ast
import copy
import json
import random
import re
import warnings
from collections import deque
from typing import Any, Mapping, Sequence

from testforge.eval.eval_firewall import classify_license_tier

DOMAIN_BUCKETS: tuple[str, ...] = (
    "ragtruth_long_ctx_noul",
    "causal_dag",
    "python_exec_trace",
    "sci_clinical_nli",
    "irony_sarcasm",
)

_FORBIDDEN_AST_NAMES = frozenset(
    {"__import__", "eval", "exec", "compile", "open", "input", "breakpoint", "globals", "locals", "vars", "dir"}
)

_SAFE_BUILTINS: dict[str, Any] = {
    "abs": abs,
    "all": all,
    "any": any,
    "bool": bool,
    "chr": chr,
    "dict": dict,
    "divmod": divmod,
    "enumerate": enumerate,
    "filter": filter,
    "float": float,
    "int": int,
    "isinstance": isinstance,
    "len": len,
    "list": list,
    "map": map,
    "max": max,
    "min": min,
    "ord": ord,
    "pow": pow,
    "range": range,
    "repr": repr,
    "reversed": reversed,
    "round": round,
    "set": set,
    "sorted": sorted,
    "str": str,
    "sum": sum,
    "tuple": tuple,
    "zip": zip,
    "Exception": Exception,
    "ValueError": ValueError,
    "KeyError": KeyError,
    "IndexError": IndexError,
    "ZeroDivisionError": ZeroDivisionError,
    "TypeError": TypeError,
}

_NUMBER_TOKEN_RE = re.compile(r"\b(\d+(?:\.\d+)?)(%?)\b")


def make_reasoning_stage_row(
    *,
    row_id: str,
    source_family: str,
    source: str,
    workflow: str,
    state: Any,
    q_type: str,
    instructions: str,
    criteria: Mapping[str, str],
    probs: Mapping[str, float],
    gold_choice: str | float,
    domain_bucket: str,
    license_str: str = "synthetic-internal",
    teacher_probs: Mapping[str, float] | None = None,
) -> dict[str, Any]:
    """Build a canonical `stage_decision_v1` training row with strict commercial_clean checks."""
    tier = classify_license_tier(license_str)
    if tier != "commercial_clean":
        raise ValueError(f"Disallowed license {license_str!r} (tier={tier!r}); commercial_clean required.")
    if domain_bucket not in DOMAIN_BUCKETS:
        raise ValueError(f"Unknown domain_bucket {domain_bucket!r}; expected one of {DOMAIN_BUCKETS}.")
    if q_type not in ("choice", "noul", "score"):
        raise ValueError(f"Unsupported task_type {q_type!r}.")
    if len(criteria) < 2:
        raise ValueError("Need at least 2 criteria options.")

    clean_probs = {str(k): float(v) for k, v in probs.items()}
    total_mass = sum(max(0.0, v) for v in clean_probs.values())
    if total_mass <= 0.0:
        raise ValueError("Zero probability mass in gold distribution.")

    state_str = state if isinstance(state, str) else json.dumps(state, ensure_ascii=False, sort_keys=True)
    questions_obj = {
        "q0": {
            "type": q_type,
            "instructions": str(instructions).strip(),
            "criteria": {str(k): str(v) for k, v in criteria.items()},
        }
    }
    gold_inner: dict[str, Any] = {
        "type": q_type,
        "probabilities": clean_probs,
    }
    if q_type == "noul":
        gold_inner["noul"] = float(gold_choice)
    elif q_type == "score":
        gold_inner["score"] = str(gold_choice)
    else:
        gold_inner["choice"] = str(gold_choice)

    return {
        "id": str(row_id),
        "source_family": str(source_family),
        "source": str(source),
        "workflow": str(workflow),
        "state": state_str,
        "questions": json.dumps(questions_obj, ensure_ascii=False),
        "gold": json.dumps({"q0": gold_inner}, ensure_ascii=False),
        "teacher_probs": json.dumps({"q0": dict(teacher_probs)}, ensure_ascii=False) if teacher_probs else None,
        "teacher_logits": None,
        "license": license_str,
        "license_tier": "commercial_clean",
        "split": "train",
        "task_type": q_type,
        "domain_bucket": domain_bucket,
    }


def _make_noul_row(
    *,
    row_id: str,
    source_family: str,
    source: str,
    workflow: str,
    state: Any,
    instructions: str,
    is_true: bool,
    true_desc: str,
    false_desc: str,
    domain_bucket: str,
    license_str: str = "synthetic-internal",
) -> dict[str, Any]:
    return make_reasoning_stage_row(
        row_id=row_id,
        source_family=source_family,
        source=source,
        workflow=workflow,
        state=state,
        q_type="noul",
        instructions=instructions,
        criteria={"false": false_desc, "true": true_desc},
        probs={"false": 0.0 if is_true else 1.0, "true": 1.0 if is_true else 0.0},
        gold_choice=1.0 if is_true else 0.0,
        domain_bucket=domain_bucket,
        license_str=license_str,
    )


# ---------------------------------------------------------------------------
# 1. Exact Causal DAG / SCM Solver (`causal_dag`)
# ---------------------------------------------------------------------------


def is_d_separated(
    edges: Sequence[tuple[str, str]],
    x: str,
    y: str,
    conditioned: Sequence[str] = (),
) -> bool:
    """Compute exact Bayes-Ball d-separation between ``x`` and ``y`` given ``conditioned``."""
    if x == y:
        return False
    parents: dict[str, set[str]] = {}
    children: dict[str, set[str]] = {}
    for u, v in edges:
        children.setdefault(u, set()).add(v)
        parents.setdefault(v, set()).add(u)
        parents.setdefault(u, set())
        children.setdefault(v, set())

    cond_set = set(conditioned)
    ancestors_of_cond: set[str] = set()
    q_anc: deque[str] = deque(cond_set)
    while q_anc:
        cur = q_anc.popleft()
        if cur in ancestors_of_cond:
            continue
        ancestors_of_cond.add(cur)
        for p in parents.get(cur, ()):
            if p not in ancestors_of_cond:
                q_anc.append(p)

    # State: (node, came_from_child: bool)
    visited: set[tuple[str, bool]] = set()
    reachable: set[str] = set()
    queue: deque[tuple[str, bool]] = deque([(x, True), (x, False)])
    while queue:
        node, from_child = queue.popleft()
        if (node, from_child) in visited:
            continue
        visited.add((node, from_child))
        if node not in cond_set:
            reachable.add(node)

        if from_child and node not in cond_set:
            for p in parents.get(node, ()):
                queue.append((p, True))
            for ch in children.get(node, ()):
                queue.append((ch, False))
        elif not from_child:
            if node not in cond_set:
                for ch in children.get(node, ()):
                    queue.append((ch, False))
            if node in ancestors_of_cond:
                for p in parents.get(node, ()):
                    queue.append((p, True))

    return y not in reachable


def is_valid_backdoor_set(
    edges: Sequence[tuple[str, str]],
    treatment: str,
    outcome: str,
    z: Sequence[str],
) -> bool:
    """Return True iff ``z`` satisfies Pearl's backdoor criterion for ``(treatment, outcome)``."""
    children: dict[str, set[str]] = {}
    for u, v in edges:
        children.setdefault(u, set()).add(v)

    descendants: set[str] = set()
    q_desc: deque[str] = deque(children.get(treatment, ()))
    while q_desc:
        cur = q_desc.popleft()
        if cur in descendants:
            continue
        descendants.add(cur)
        for ch in children.get(cur, ()):
            if ch not in descendants:
                q_desc.append(ch)

    z_set = set(z)
    if treatment in z_set or outcome in z_set or (z_set & descendants):
        return False

    manipulated_edges = [(u, v) for u, v in edges if u != treatment]
    return is_d_separated(manipulated_edges, treatment, outcome, tuple(z))


_CAUSAL_DOMAINS: tuple[tuple[str, dict[str, str]], ...] = (
    (
        "clinical_operations",
        {
            "C": "patient_severity",
            "X": "protocol_assignment",
            "M": "biomarker_response",
            "Y": "recovery_30d",
            "K": "post_discharge_survey",
            "Z": "clinic_region",
        },
    ),
    (
        "distributed_systems",
        {
            "C": "traffic_burst",
            "X": "cache_eviction_policy",
            "M": "cache_hit_ratio",
            "Y": "tail_latency_sla",
            "K": "incident_alert_fired",
            "Z": "cluster_az",
        },
    ),
    (
        "saas_growth",
        {
            "C": "account_size",
            "X": "onboarding_concierge",
            "M": "feature_adoption",
            "Y": "annual_renewal",
            "K": "support_ticket_volume",
            "Z": "signup_quarter",
        },
    ),
    (
        "manufacturing_qa",
        {
            "C": "ambient_humidity",
            "X": "annealing_temp",
            "M": "crystal_density",
            "Y": "wafer_pass_yield",
            "K": "manual_reinspection",
            "Z": "foundry_line",
        },
    ),
    (
        "supply_chain",
        {
            "C": "seasonal_demand",
            "X": "express_routing",
            "M": "port_dwell_hours",
            "Y": "on_time_delivery",
            "K": "claims_audit_flag",
            "Z": "carrier_tier",
        },
    ),
    (
        "fintech_risk",
        {
            "C": "macro_volatility",
            "X": "step_up_auth",
            "M": "session_friction",
            "Y": "chargeback_loss",
            "K": "manual_review_queue",
            "Z": "merchant_vertical",
        },
    ),
    (
        "energy_grid",
        {
            "C": "peak_temperature",
            "X": "battery_dispatch",
            "M": "feeder_voltage",
            "Y": "substation_stability",
            "K": "emergency_shed_log",
            "Z": "grid_region",
        },
    ),
    (
        "edtech_learning",
        {
            "C": "prior_mastery",
            "X": "adaptive_tutor",
            "M": "practice_streak",
            "Y": "exam_pass",
            "K": "advisor_checkin",
            "Z": "cohort_term",
        },
    ),
    (
        "ecommerce_search",
        {
            "C": "query_specificity",
            "X": "semantic_reranker",
            "M": "top3_relevance",
            "Y": "cart_conversion",
            "K": "post_order_review",
            "Z": "device_os",
        },
    ),
    (
        "agriculture_yield",
        {
            "C": "soil_moisture",
            "X": "drip_irrigation",
            "M": "root_nitrate_uptake",
            "Y": "bushel_harvest",
            "K": "crop_insurance_claim",
            "Z": "plot_elevation",
        },
    ),
)


def _format_dag_text(edges: Sequence[tuple[str, str]]) -> str:
    return "; ".join(f"{u} -> {v}" for u, v in edges)


def _build_causal_dsep_item(idx: int, rng: random.Random) -> dict[str, Any]:
    dom_name, mapping = rng.choice(_CAUSAL_DOMAINS)
    c, x, m, y, k, z = mapping["C"], mapping["X"], mapping["M"], mapping["Y"], mapping["K"], mapping["Z"]

    topology = idx % 4
    if topology == 0:
        # Confounder + mediator + collider on X & Y
        edges = [(c, x), (c, y), (x, m), (m, y), (x, k), (y, k)]
        pair = (x, y)
        cand_sets = [(), (c,), (m,), (c, m), (k,), (c, k)]
    elif topology == 1:
        # Pure fork + collider descendant (M-bias style)
        edges = [(z, x), (z, k), (c, k), (c, y), (x, m), (m, y)]
        pair = (x, y)
        cand_sets = [(), (k,), (z,), (c,), (z, k), (m,)]
    elif topology == 2:
        # Unconfounded chain + collider
        edges = [(x, m), (m, y), (x, k), (y, k), (z, c), (c, x)]
        pair = (x, y)
        cand_sets = [(m,), (), (k,), (m, k), (c,), (z,)]
    else:
        # Independent ancestors colliding at K (Berkson's trap)
        edges = [(z, x), (c, y), (x, k), (y, k), (k, m)]
        pair = (x, y)
        cand_sets = [(), (k,), (m,), (z,), (c,), (z, k)]

    want_true = ((idx // 4) % 2) == 0
    matching = [s for s in cand_sets if is_d_separated(edges, pair[0], pair[1], s) == want_true]
    chosen_z = rng.choice(matching) if matching else rng.choice(cand_sets)
    truth = is_d_separated(edges, pair[0], pair[1], chosen_z)
    z_desc = ", ".join(chosen_z) if chosen_z else "none (empty set {})"

    return _make_noul_row(
        row_id=f"cc_r2_causal_dsep_{idx:06d}",
        source_family="reasoning_v2_causal_dag",
        source=f"synthetic-internal/causal_dag/{dom_name}",
        workflow="causal_d_separation_noul",
        state={
            "domain": dom_name,
            "causal_graph_edges": _format_dag_text(edges),
            "conditioned_variables": list(chosen_z),
            "target_pair": list(pair),
        },
        instructions=(
            f"Under the causal DAG [{_format_dag_text(edges)}], conditioned on [{z_desc}], "
            f"are {pair[0]} and {pair[1]} d-separated?"
        ),
        is_true=truth,
        true_desc=f"Yes, {pair[0]} and {pair[1]} are d-separated given [{z_desc}].",
        false_desc=f"No, at least one active d-connecting path remains open between {pair[0]} and {pair[1]}.",
        domain_bucket="causal_dag",
    )


def _build_causal_backdoor_item(idx: int, rng: random.Random) -> dict[str, Any]:
    dom_name, mapping = rng.choice(_CAUSAL_DOMAINS)
    c, x, m, y, k, z = mapping["C"], mapping["X"], mapping["M"], mapping["Y"], mapping["K"], mapping["Z"]

    variant = idx % 3
    if variant == 0:
        edges = [(c, x), (c, y), (x, m), (m, y), (x, k), (y, k)]
        options = [
            f"{{{c}}}",
            f"{{{c}, {m}}}",
            f"{{{c}, {k}}}",
            "{}",
        ]
        raw_sets = [(c,), (c, m), (c, k), ()]
    elif variant == 1:
        edges = [(z, c), (c, x), (z, y), (x, m), (m, y), (y, k)]
        options = [
            f"{{{z}}}",
            f"{{{z}, {m}}}",
            f"{{{k}}}",
            "{}",
        ]
        raw_sets = [(z,), (z, m), (k,), ()]
    else:
        # M-bias backdoor: empty set valid vs conditioning on collider k invalid!
        edges = [(z, x), (z, k), (c, k), (c, y), (x, m), (m, y)]
        options = [
            "{}",
            f"{{{k}}}",
            f"{{{m}}}",
            f"{{{k}, {m}}}",
        ]
        raw_sets = [(), (k,), (m,), (k, m)]

    valid_idx = next(i for i, zs in enumerate(raw_sets) if is_valid_backdoor_set(edges, x, y, zs))
    order = list(range(len(options)))
    rng.shuffle(order)
    shuffled_opts = [options[i] for i in order]
    gold_pos = order.index(valid_idx)
    criteria = {f"opt_{i}": opt for i, opt in enumerate(shuffled_opts)}
    probs = {f"opt_{i}": (1.0 if i == gold_pos else 0.0) for i in range(len(shuffled_opts))}

    return make_reasoning_stage_row(
        row_id=f"cc_r2_causal_bd_{idx:06d}",
        source_family="reasoning_v2_causal_dag",
        source=f"synthetic-internal/causal_dag/{dom_name}",
        workflow="causal_backdoor_choice",
        state={
            "domain": dom_name,
            "causal_graph_edges": _format_dag_text(edges),
            "treatment": x,
            "outcome": y,
        },
        q_type="choice",
        instructions=(
            f"Which adjustment set satisfies Pearl's backdoor criterion to identify the total causal effect "
            f"of {x} on {y} in [{_format_dag_text(edges)}]?"
        ),
        criteria=criteria,
        probs=probs,
        gold_choice=f"opt_{gold_pos}",
        domain_bucket="causal_dag",
    )


def _build_causal_ate_item(idx: int, rng: random.Random) -> dict[str, Any]:
    dom_name, mapping = rng.choice(_CAUSAL_DOMAINS)
    c, x, y = mapping["C"], mapping["X"], mapping["Y"]

    # Force strong confounding so observational association often misleads or opposes true ATE
    simpson_flip = ((idx // 4) % 2) == 0
    p_c1 = round(rng.uniform(0.20, 0.80), 2)
    p_x_c0 = round(rng.uniform(0.10, 0.35), 2)
    p_x_c1 = round(rng.uniform(0.65, 0.90), 2)
    if simpson_flip:
        # Higher C makes X=1 much more likely AND reduces baseline Y, creating Simpson reversal
        delta = round(rng.uniform(0.12, 0.32), 2)
        base_c0 = round(rng.uniform(0.45, 0.65), 2)
        base_c1 = round(rng.uniform(0.10, 0.32), 2)
        p_y = {
            (0, 0): base_c0,
            (1, 0): round(base_c0 + delta, 4),
            (0, 1): base_c1,
            (1, 1): round(base_c1 + delta, 4),
        }
    else:
        # True causal effect negative even if confounded observational delta is positive
        delta = -round(rng.uniform(0.12, 0.32), 2)
        base_c0 = round(rng.uniform(0.35, 0.55), 2)
        base_c1 = round(rng.uniform(0.65, 0.88), 2)
        p_y = {
            (0, 0): base_c0,
            (1, 0): round(base_c0 + delta, 4),
            (0, 1): base_c1,
            (1, 1): round(base_c1 + delta, 4),
        }

    # Exact backdoor do(X) expectation
    do_x1 = (1.0 - p_c1) * p_y[(1, 0)] + p_c1 * p_y[(1, 1)]
    do_x0 = (1.0 - p_c1) * p_y[(0, 0)] + p_c1 * p_y[(0, 1)]
    ate = round(do_x1 - do_x0, 4)

    # Exact observational difference P(Y=1|X=1) - P(Y=1|X=0)
    p_c0 = 1.0 - p_c1
    p_x1_c0 = p_c0 * p_x_c0
    p_x1_c1 = p_c1 * p_x_c1
    px1 = p_x1_c0 + p_x1_c1
    px0 = 1.0 - px1
    obs_y1_x1 = (p_x1_c0 * p_y[(1, 0)] + p_x1_c1 * p_y[(1, 1)]) / px1
    obs_y1_x0 = (p_c0 * (1.0 - p_x_c0) * p_y[(0, 0)] + p_c1 * (1.0 - p_x_c1) * p_y[(0, 1)]) / px0
    obs_diff = round(obs_y1_x1 - obs_y1_x0, 4)

    spec_text = (
        f"Graph: {c} -> {x}, {c} -> {y}, {x} -> {y}. "
        f"P({c}=1)={p_c1:.2f}; P({x}=1|{c}=0)={p_x_c0:.2f}, P({x}=1|{c}=1)={p_x_c1:.2f}; "
        f"P({y}=1|{x}=0,{c}=0)={p_y[(0,0)]:.2f}, P({y}=1|{x}=1,{c}=0)={p_y[(1,0)]:.2f}, "
        f"P({y}=1|{x}=0,{c}=1)={p_y[(0,1)]:.2f}, P({y}=1|{x}=1,{c}=1)={p_y[(1,1)]:.2f}."
    )

    if (idx // 4) % 4 == 0:
        is_pos = ate > 0.0
        return _make_noul_row(
            row_id=f"cc_r2_causal_ate_noul_{idx:06d}",
            source_family="reasoning_v2_causal_dag",
            source=f"synthetic-internal/causal_scm/{dom_name}",
            workflow="causal_do_ate_noul",
            state={"domain": dom_name, "scm_specification": spec_text, "observational_diff": obs_diff},
            instructions=(
                f"In this structural causal model, does setting do({x}=1) vs do({x}=0) strictly increase "
                f"the interventional probability P({y}=1 | do({x}))?"
            ),
            is_true=is_pos,
            true_desc=f"Yes, the true causal ATE P({y}=1|do({x}=1)) - P({y}=1|do({x}=0)) is positive ({ate:+.2f}).",
            false_desc=f"No, intervening do({x}=1) reduces P({y}=1) ({ate:+.2f}).",
            domain_bucket="causal_dag",
        )

    gold_str = f"{do_x1:.3f}"
    raw_cands = [
        gold_str,
        f"{obs_y1_x1:.3f}",
        f"{do_x0:.3f}",
        f"{min(0.99, max(0.01, do_x1 + 0.14)):.3f}",
    ]
    # Deduplicate numeric candidates cleanly
    seen_c: set[str] = set()
    opts: list[str] = []
    for c_val in raw_cands:
        if c_val not in seen_c:
            seen_c.add(c_val)
            opts.append(c_val)
    bump = 0.07
    while len(opts) < 4:
        alt = f"{min(0.98, max(0.02, do_x1 - bump)):.3f}"
        if alt not in seen_c:
            seen_c.add(alt)
            opts.append(alt)
        bump += 0.06
    rng.shuffle(opts)
    gold_pos = opts.index(gold_str)
    return make_reasoning_stage_row(
        row_id=f"cc_r2_causal_ate_choice_{idx:06d}",
        source_family="reasoning_v2_causal_dag",
        source=f"synthetic-internal/causal_scm/{dom_name}",
        workflow="causal_do_prob_choice",
        state={"domain": dom_name, "scm_specification": spec_text},
        q_type="choice",
        instructions=f"Compute the exact interventional probability P({y}=1 | do({x}=1)) via backdoor adjustment.",
        criteria={f"opt_{i}": v for i, v in enumerate(opts)},
        probs={f"opt_{i}": (1.0 if i == gold_pos else 0.0) for i in range(len(opts))},
        gold_choice=f"opt_{gold_pos}",
        domain_bucket="causal_dag",
    )


def _build_causal_counterfactual_item(idx: int, rng: random.Random) -> dict[str, Any]:
    dom_name, mapping = rng.choice(_CAUSAL_DOMAINS)
    c, x, m, y, _, z = mapping["C"], mapping["X"], mapping["M"], mapping["Y"], mapping["K"], mapping["Z"]

    want_cf_one = ((idx // 4) % 2) == 0
    u_c = u_z = u_x = u_m = u_y = 0
    c_obs = z_obs = x_obs = m_obs = y_obs = x_cf = m_cf = y_cf = 0
    for _ in range(32):
        u_c = rng.randint(0, 1)
        u_z = rng.randint(0, 1)
        u_x = rng.randint(0, 1)
        u_m = rng.randint(0, 1)
        u_y = rng.randint(0, 1)
        c_obs = u_c
        z_obs = u_z
        # Structural equations (abducible from observed values!)
        x_obs = int((c_obs == 1) ^ (u_x == 1))
        m_obs = int((x_obs == 1) and (u_m == 1))
        y_obs = int((m_obs == 1) or (z_obs == 1 and u_y == 1))
        # Counterfactual intervention do(X := 1 - x_obs)
        x_cf = 1 - x_obs
        m_cf = int((x_cf == 1) and (u_m == 1))
        y_cf = int((m_cf == 1) or (z_obs == 1 and u_y == 1))
        if (y_cf == 1) == want_cf_one:
            break

    state = {
        "domain": dom_name,
        "structural_equations": (
            f"{c}=U_{c}; {z}=U_{z}; {x}=({c} XOR U_{x}); "
            f"{m}=({x} AND U_{m}); {y}=({m} OR ({z} AND U_{y}))"
        ),
        "exogenous_noise": {f"U_{c}": u_c, f"U_{z}": u_z, f"U_{x}": u_x, f"U_{m}": u_m, f"U_{y}": u_y},
        "factual_observation": {c: c_obs, z: z_obs, x: x_obs, m: m_obs, y: y_obs},
        "intervention": f"do({x}={x_cf})",
    }
    return _make_noul_row(
        row_id=f"cc_r2_causal_cf_{idx:06d}",
        source_family="reasoning_v2_causal_dag",
        source=f"synthetic-internal/causal_counterfactual/{dom_name}",
        workflow="causal_counterfactual_noul",
        state=state,
        instructions=(
            f"Given the factual observation and structural equations, under counterfactual intervention "
            f"do({x}={x_cf}), would {y} equal 1?"
        ),
        is_true=bool(y_cf == 1),
        true_desc=f"Yes, under do({x}={x_cf}) the counterfactual value of {y} is 1.",
        false_desc=f"No, under do({x}={x_cf}) the counterfactual value of {y} is 0.",
        domain_bucket="causal_dag",
    )


def generate_causal_dag_rows(n: int, *, seed: int = 20261201) -> list[dict[str, Any]]:
    """Generate ``n`` exact Bayes-Ball, backdoor, ``do(X)`` ATE, and counterfactual reasoning rows."""
    rng = random.Random(int(seed))
    rows: list[dict[str, Any]] = []
    for i in range(n):
        kind = i % 4
        if kind == 0:
            rows.append(_build_causal_dsep_item(i, rng))
        elif kind == 1:
            rows.append(_build_causal_backdoor_item(i, rng))
        elif kind == 2:
            rows.append(_build_causal_ate_item(i, rng))
        else:
            rows.append(_build_causal_counterfactual_item(i, rng))
    return rows


# ---------------------------------------------------------------------------
# 2. Safe Deterministic Python Execution Tracer (`python_exec_trace`)
# ---------------------------------------------------------------------------


def _assert_safe_ast(source_code: str) -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", SyntaxWarning)
        tree = ast.parse(source_code)
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            raise ValueError("Imports are forbidden in safe Python tracer.")
        if isinstance(node, ast.Name) and node.id in _FORBIDDEN_AST_NAMES:
            raise ValueError(f"Forbidden builtin {node.id!r} in safe Python tracer.")
        if isinstance(node, ast.Attribute) and node.attr.startswith("__"):
            raise ValueError(f"Dunder attribute {node.attr!r} forbidden in safe Python tracer.")


def safe_exec_python_call(source_code: str, call_expr: str) -> str:
    """Safely execute pure Python function + expression and return ``repr(result)``."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", SyntaxWarning)
        _assert_safe_ast(source_code)
        _assert_safe_ast(call_expr)
        ns: dict[str, Any] = {"__builtins__": _SAFE_BUILTINS}
        exec(compile(source_code, "<reasoning_v2_trace>", "exec"), ns, ns)  # noqa: S102
        val = eval(compile(call_expr, "<reasoning_v2_call>", "eval"), ns, ns)  # noqa: S307
    return repr(val)


def _sample_python_program(idx: int, rng: random.Random) -> tuple[str, str, list[str], str]:
    """Return ``(code, call_expr, semantic_distractor_calls, concept_tag)``."""
    family = idx % 8
    a = rng.randint(2, 6)
    b = rng.randint(1, 5)
    nums = [rng.randint(-4, 12) for _ in range(rng.randint(5, 7))]
    words = rng.sample(["alpha", "beta", "delta", "gamma", "theta", "omega", "kappa"], 5)

    if family == 0:
        # List aliasing & shallow slice copy
        code = (
            "def trace_alias(items, k):\n"
            "    alias = items\n"
            "    copied = items[:]\n"
            "    alias.append(k)\n"
            "    copied.insert(0, k + 1)\n"
            "    return (len(items), copied[0] + items[-1])"
        )
        call = f"trace_alias({nums}, {a})"
        bad_calls = [
            f"(len({nums}), {a + 1} + {nums[-1]})",
            f"(len({nums}) + 1, {a} + {nums[-1]})",
            f"(len({nums}) + 2, {a + 1} + {a})",
        ]
        tag = "list_aliasing_copy"
    elif family == 1:
        # Comprehension + ternary filter
        code = (
            "def fold_vals(xs, cut):\n"
            "    out = [x * 2 if x > cut else -x for x in xs if x % 2 == 0]\n"
            "    return sum(out)"
        )
        call = f"fold_vals({nums}, {b})"
        alt_bug1 = f"sum([x * 2 if x >= {b} else x for x in {nums} if x % 2 == 0])"
        alt_bug2 = f"sum([x * 2 if x > {b} else -x for x in {nums}])"
        alt_bug3 = f"sum([x if x > {b} else -x for x in {nums} if x % 2 == 0])"
        bad_calls = [alt_bug1, alt_bug2, alt_bug3]
        tag = "comprehension_filter"
    elif family == 2:
        # String stride slicing & join
        joined = "-".join(words)
        step = rng.choice([2, 3])
        code = (
            "def slice_words(text, step):\n"
            "    parts = text.split('-')\n"
            "    picked = parts[::-step]\n"
            "    return '|'.join(p[:2].upper() for p in picked)"
        )
        call = f"slice_words({joined!r}, {step})"
        bad_calls = [
            f"'|'.join(p[:2].upper() for p in {joined!r}.split('-')[::{step}])",
            f"'|'.join(p[:3].upper() for p in {joined!r}.split('-')[::-{step}])",
            f"'-'.join(p[:2].lower() for p in {joined!r}.split('-')[::-{step}])",
        ]
        tag = "string_stride_slice"
    elif family == 3:
        # Dict frequency + multi-key sort
        pairs = [(w[:3], (i * a + b) % 5) for i, w in enumerate(words)]
        code = (
            "def rank_buckets(pairs):\n"
            "    totals = {}\n"
            "    for k, v in pairs:\n"
            "        totals[k] = totals.get(k, 0) + v\n"
            "    ordered = sorted(totals.items(), key=lambda kv: (-kv[1], kv[0]))\n"
            "    return [kv[0] for kv in ordered[:2]]"
        )
        call = f"rank_buckets({pairs})"
        bad_calls = [
            f"[kv[0] for kv in sorted({pairs}, key=lambda kv: (kv[1], kv[0]))[:2]]",
            f"sorted({[k for k, _ in pairs]})[:2]",
            f"[kv[0] for kv in sorted(dict({pairs}).items(), key=lambda kv: (-kv[1], kv[0]))[-2:]]",
        ]
        tag = "dict_sort_tiebreak"
    elif family == 4:
        # try / except / else / finally return order
        d = rng.choice([0, b])
        code = (
            "def guard_div(num, den):\n"
            "    log = []\n"
            "    try:\n"
            "        q = num // den\n"
            "        log.append('ok')\n"
            "    except ZeroDivisionError:\n"
            "        q = -1\n"
            "        log.append('err')\n"
            "    else:\n"
            "        q += 10\n"
            "        log.append('else')\n"
            "    finally:\n"
            "        log.append('fin')\n"
            "    return (q, ':'.join(log))"
        )
        call = f"guard_div({a * 5 + 3}, {d})"
        bad_calls = [
            f"({(a * 5 + 3) // max(1, d)}, 'ok:fin')",
            "(-1, 'err')",
            f"({(a * 5 + 3) // max(1, d) + 10}, 'ok:else')",
        ]
        tag = "try_except_else_finally"
    elif family == 5:
        # Recursion / dynamic programming trace
        n_steps = rng.randint(4, 7)
        code = (
            "def climb_mod(n, skip):\n"
            "    dp = [0] * (n + 1)\n"
            "    dp[0] = 1\n"
            "    for i in range(1, n + 1):\n"
            "        if i == skip:\n"
            "            dp[i] = 0\n"
            "        else:\n"
            "            dp[i] = dp[i - 1] + (dp[i - 2] if i >= 2 else 0)\n"
            "    return dp[n]"
        )
        skip = rng.randint(2, n_steps - 1)
        call = f"climb_mod({n_steps}, {skip})"
        bad_calls = [
            f"climb_mod({n_steps}, {skip}) + 1",
            f"climb_mod({n_steps}, {skip}) - 1",
            f"climb_mod({n_steps}, -1)",
        ]
        tag = "dp_blocked_ways"
    elif family == 6:
        # Mutable default arg subtle trap
        code = (
            "def acc_bucket(x, bag=[]):\n"
            "    bag.append(x)\n"
            "    return list(bag)\n\n"
            "def run_seq(vals):\n"
            "    r1 = acc_bucket(vals[0])\n"
            "    r2 = acc_bucket(vals[1], [])\n"
            "    r3 = acc_bucket(vals[2])\n"
            "    return (r1, r2, r3)"
        )
        seq = [a, b, a + b]
        call = f"run_seq({seq})"
        bad_calls = [
            f"([{a}], [{b}], [{a + b}])",
            f"([{a}], [{a}, {b}], [{a}, {b}, {a + b}])",
            f"([{a}, {a + b}], [{b}], [{a}, {a + b}])",
        ]
        tag = "mutable_default_arg"
    else:
        # Iterator exhaustion & zip
        code = (
            "def iter_trace(xs):\n"
            "    gen = (x + 1 for x in xs)\n"
            "    first = next_two = [v for _, v in zip(range(2), gen)]\n"
            "    rest = list(gen)\n"
            "    return (len(first), sum(rest))"
        )
        call = f"iter_trace({nums})"
        bad_calls = [
            f"(2, sum([x + 1 for x in {nums}]))",
            f"(2, sum({nums}))",
            f"(len({nums}), sum([x + 1 for x in {nums}[2:]]))",
        ]
        tag = "generator_exhaustion"

    return code, call, bad_calls, tag


def trace_python_function_call(
    code: str,
    call_expr: str,
    *,
    distractor_reprs: Sequence[str] = (),
    row_id: str,
    source: str,
    workflow: str = "python_exec_trace",
    license_str: str = "synthetic-internal",
    as_noul: bool = False,
    want_true: bool = True,
    rng: random.Random | None = None,
) -> dict[str, Any] | None:
    """Execute ``code`` + ``call_expr`` safely and emit a verified ``choice`` or ``noul`` row."""
    r = rng or random.Random(0)
    try:
        actual_repr = safe_exec_python_call(code, call_expr)
    except Exception:
        return None

    clean_distractors: list[str] = []
    seen = {actual_repr}
    for d in distractor_reprs:
        ds = str(d).strip()
        if ds and ds not in seen:
            seen.add(ds)
            clean_distractors.append(ds)

    if as_noul:
        if not want_true and not clean_distractors:
            return None
        shown = actual_repr if want_true else clean_distractors[0]
        return _make_noul_row(
            row_id=row_id,
            source_family="reasoning_v2_python_trace",
            source=source,
            workflow=f"{workflow}_noul",
            state={"python_code": code, "call_expression": call_expr, "candidate_output": shown},
            instructions=f"Does evaluating `{call_expr}` in the Python code above produce `{shown}`?",
            is_true=want_true,
            true_desc=f"Yes, `{call_expr}` evaluates exactly to `{shown}`.",
            false_desc=f"No, `{call_expr}` evaluates to `{actual_repr}`, not `{shown}`.",
            domain_bucket="python_exec_trace",
            license_str=license_str,
        )

    if len(clean_distractors) < 3:
        return None
    opts = [actual_repr, *clean_distractors[:3]]
    r.shuffle(opts)
    gold_pos = opts.index(actual_repr)
    return make_reasoning_stage_row(
        row_id=row_id,
        source_family="reasoning_v2_python_trace",
        source=source,
        workflow=f"{workflow}_choice",
        state={"python_code": code, "call_expression": call_expr},
        q_type="choice",
        instructions=f"Trace the Python execution and select the exact return value (`repr`) of `{call_expr}`.",
        criteria={f"opt_{i}": v for i, v in enumerate(opts)},
        probs={f"opt_{i}": (1.0 if i == gold_pos else 0.0) for i in range(len(opts))},
        gold_choice=f"opt_{gold_pos}",
        domain_bucket="python_exec_trace",
        license_str=license_str,
    )


def generate_python_trace_rows(n: int, *, seed: int = 20261201) -> list[dict[str, Any]]:
    """Generate ``n`` safe, sandbox-executed Python trace rows (mix of 4-way ``choice`` & 50/50 ``noul``)."""
    rng = random.Random(int(seed) + 17)
    rows: list[dict[str, Any]] = []
    attempt = 0
    while len(rows) < n and attempt < n * 4:
        idx = attempt
        attempt += 1
        code, call_expr, bad_calls, tag = _sample_python_program(idx, rng)
        ns_eval: dict[str, Any] = {"__builtins__": _SAFE_BUILTINS}
        distractor_reprs: list[str] = []
        try:
            _assert_safe_ast(code)
            exec(compile(code, "<py_trace_dist>", "exec"), ns_eval, ns_eval)  # noqa: S102
            for bc in bad_calls:
                _assert_safe_ast(bc)
                val = eval(compile(bc, "<py_trace_bad>", "eval"), ns_eval, ns_eval)  # noqa: S307
                distractor_reprs.append(repr(val))
        except Exception:
            continue

        as_noul = (len(rows) % 3) == 0
        want_true = ((len(rows) // 3) % 2) == 0
        row = trace_python_function_call(
            code,
            call_expr,
            distractor_reprs=distractor_reprs,
            row_id=f"cc_r2_pytrace_{idx:06d}",
            source=f"synthetic-internal/python_trace/{tag}",
            workflow=f"python_{tag}",
            as_noul=as_noul,
            want_true=want_true,
            rng=rng,
        )
        if row is not None:
            rows.append(row)
    return rows


# ---------------------------------------------------------------------------
# 3. Long-Context Grounded vs Perturbed Hallucination `noul` (`ragtruth_long_ctx_noul`)
# ---------------------------------------------------------------------------

_ANTONYM_SUBS: tuple[tuple[str, str], ...] = (
    ("increased", "decreased"),
    ("decreased", "increased"),
    ("higher", "lower"),
    ("lower", "higher"),
    ("significant", "negligible"),
    ("approved", "rejected"),
    ("supports", "contradicts"),
    ("positive", "negative"),
    ("reduced", "amplified"),
    ("exceeded", "fell below"),
    ("always", "never"),
    ("all", "none"),
    ("before", "after"),
)


def perturb_claim_for_hallucination(claim: str, rng: random.Random) -> str | None:
    """Create a subtle, plausible hallucinated distortion of ``claim`` (number/polarity/quantifier)."""
    s = str(claim or "").strip()
    if len(s.split()) < 5:
        return None

    # 1. Subtle numeric drift (e.g. 14% -> 29%, 2021 -> 2019, 3.5 -> 8.5)
    matches = list(_NUMBER_TOKEN_RE.finditer(s))
    if matches:
        m = rng.choice(matches)
        raw_num, pct = m.group(1), m.group(2)
        if "." in raw_num:
            val = float(raw_num)
            new_val = round(val * 1.6 + 1.3, 1)
            new_num = f"{new_val:.1f}"
        else:
            val_i = int(raw_num)
            if 1900 <= val_i <= 2100:
                new_num = str(val_i - rng.choice([2, 3, 5]))
            elif pct:
                new_num = str((val_i + rng.choice([17, 23, 31])) % 97 or 12)
            else:
                new_num = str(val_i + rng.choice([3, 7, 11]))
        if new_num != raw_num:
            return s[: m.start(1)] + new_num + s[m.end(1) :]

    # 2. Polarity / directional swap
    for src_w, dst_w in _ANTONYM_SUBS:
        pat = re.compile(rf"\b{re.escape(src_w)}\b", re.IGNORECASE)
        m2 = pat.search(s)
        if m2:
            repl = dst_w.capitalize() if m2.group(0)[0].isupper() else dst_w
            return pat.sub(repl, s, count=1)

    # 3. Negation insertion after first auxiliary verb
    aux_pat = re.compile(r"\b(is|was|are|were|has|have|did|can|will|does)\b(?!\s+not\b)", re.IGNORECASE)
    m3 = aux_pat.search(s)
    if m3:
        return s[: m3.end()] + " not" + s[m3.end() :]

    return None


def build_grounded_noul_pair(
    *,
    doc_id: str,
    passage: str,
    grounded_claim: str,
    source: str,
    license_str: str,
    domain_bucket: str,
    rng: random.Random,
    emit_true: bool,
) -> dict[str, Any] | None:
    """Emit either a grounded (``true=1.0``) or subtly hallucinated (``false=0.0``) ``noul`` row."""
    p = str(passage or "").strip()
    c = str(grounded_claim or "").strip()
    if len(p.split()) < 25 or len(c.split()) < 5:
        return None
    if emit_true:
        claim_text = c
        truth = True
    else:
        perturbed = perturb_claim_for_hallucination(c, rng)
        if not perturbed or perturbed == c:
            return None
        claim_text = perturbed
        truth = False

    return _make_noul_row(
        row_id=f"cc_r2_{domain_bucket}_{doc_id}_{'t' if truth else 'f'}",
        source_family=f"reasoning_v2_{domain_bucket}",
        source=source,
        workflow=f"{domain_bucket}_noul",
        state={"context": p, "claim": claim_text},
        instructions="Is every detail of the claim strictly supported by the provided context without contradiction or fabrication?",
        is_true=truth,
        true_desc="Yes, the claim is fully grounded in the context.",
        false_desc="No, the claim contains an unsupported distortion or contradiction.",
        domain_bucket=domain_bucket,
        license_str=license_str,
    )


# ---------------------------------------------------------------------------
# 4. Scientific / Clinical NLI & Irony / Sarcasm Generators
# ---------------------------------------------------------------------------

_CLINICAL_TRIAL_PROFILES: tuple[tuple[str, str, str, str], ...] = (
    ("Cardiovascular Phase-III", "atorvastatin 40mg", "major adverse cardiac events", "LDL-C reduction"),
    ("Oncology Cohort-II", "pembrolizumab + platinum chemo", "progression-free survival", "grade-3 neutropenia"),
    ("Metabolic Trial-B", "semaglutide 2.4mg", "HbA1c decline >= 1.0%", "gastrointestinal discontinuation"),
    ("Respiratory RCT", "dupilumab 300mg q2w", "annualized exacerbation rate", "FEV1 gain at week 24"),
    ("Renal Protection Study", "empagliflozin 10mg", "eGFR slope preservation", "volume depletion"),
    ("Neurology Biomarker Study", "lecanemab infusion", "CDR-SB clinical decline slowing", "ARIA-E imaging events"),
)


def generate_sci_clinical_nli_rows(n: int, *, seed: int = 20261201) -> list[dict[str, Any]]:
    """Generate ``n`` quantitative clinical/scientific protocol NLI items (``choice`` + 50/50 ``noul``)."""
    rng = random.Random(int(seed) + 31)
    rows: list[dict[str, Any]] = []
    for i in range(n):
        trial_name, drug, primary_ep, secondary_ep = _CLINICAL_TRIAL_PROFILES[i % len(_CLINICAL_TRIAL_PROFILES)]
        n_total = rng.randint(180, 1400)
        p_tx = rng.randint(22, 68)
        p_ctrl = max(5, p_tx - rng.randint(7, 18))
        p_val = rng.choice(["0.002", "0.014", "0.038", "0.19", "0.42"])
        sig = float(p_val) < 0.05
        sec_tx = rng.randint(8, 24)
        sec_ctrl = rng.randint(4, 20)
        age_cutoff = rng.choice([60, 65, 70])

        premise = (
            f"[{trial_name}] A randomized double-blind study enrolled N={n_total} adult participants comparing "
            f"{drug} against matched placebo over 24 weeks. Primary endpoint ({primary_ep}): {p_tx}% in the "
            f"{drug} arm vs {p_ctrl}% in placebo (p={p_val}). Secondary outcome ({secondary_ep}): {sec_tx}% vs "
            f"{sec_ctrl}% in controls. Eligibility excluded patients under age 18; exploratory subgroup analysis "
            f"above age {age_cutoff} was underpowered and not adjusted for multiplicity."
        )

        # True entailed vs contradicted vs neutral hypotheses
        entailed_h = (
            f"The {drug} arm recorded a numerically higher {primary_ep} rate ({p_tx}% vs {p_ctrl}%) in a trial of {n_total} adults, "
            + (f"reaching statistical significance at p={p_val}." if sig else f"without reaching p<0.05 statistical significance (p={p_val}).")
        )
        contradicted_h = (
            f"Placebo outperformed {drug} on {primary_ep} ({p_ctrl + 25}% vs {p_tx}%), and pediatric patients under age 18 formed the majority."
        )
        neutral_h = (
            f"Patients above age {age_cutoff} will exhibit superior 5-year overall survival under {drug} compared with standard surgery."
        )

        mode = i % 3
        if mode == 0:
            is_entailed = (i // 3) % 2 == 0
            hyp = entailed_h if is_entailed else (contradicted_h if (i // 6) % 2 == 0 else neutral_h)
            rows.append(
                _make_noul_row(
                    row_id=f"cc_r2_scinli_noul_{i:06d}",
                    source_family="reasoning_v2_sci_clinical_nli",
                    source="synthetic-internal/clinical_trial_nli",
                    workflow="clinical_nli_noul",
                    state={"premise": premise, "hypothesis": hyp},
                    instructions="Does the clinical trial premise strictly entail the hypothesis?",
                    is_true=is_entailed,
                    true_desc="Yes, the premise strictly entails every claim in the hypothesis.",
                    false_desc="No, the hypothesis either contradicts the trial data or makes an unverified leap.",
                    domain_bucket="sci_clinical_nli",
                )
            )
        else:
            lbl_idx = i % 3
            hyp = (entailed_h, contradicted_h, neutral_h)[lbl_idx]
            gold_key = ("entailment", "contradiction", "neutral")[lbl_idx]
            criteria = {
                "entailment": "The hypothesis logically follows from the trial findings.",
                "contradiction": "The hypothesis conflicts with stated counts, arms, or eligibility.",
                "neutral": "The hypothesis extrapolates beyond stated duration, endpoints, or power.",
            }
            rows.append(
                make_reasoning_stage_row(
                    row_id=f"cc_r2_scinli_choice_{i:06d}",
                    source_family="reasoning_v2_sci_clinical_nli",
                    source="synthetic-internal/clinical_trial_nli",
                    workflow="clinical_nli_choice",
                    state={"premise": premise, "hypothesis": hyp},
                    q_type="choice",
                    instructions="Classify the NLI relationship between the clinical trial premise and hypothesis.",
                    criteria=criteria,
                    probs={k: (1.0 if k == gold_key else 0.0) for k in criteria},
                    gold_choice=gold_key,
                    domain_bucket="sci_clinical_nli",
                )
            )
    return rows


_IRONY_OPENERS = (
    "Oh fantastic,",
    "What a relief—",
    "Love how",
    "Brilliant work:",
    "Just wonderful,",
    "Sure, nothing beats",
    "Peak efficiency:",
    "Gotta appreciate when",
)
_IRONY_SLOT_EVENTS: tuple[tuple[str, str, str, str], ...] = (
    ("eng_oncall", "canary schema rollback", "waking {k} teams at {hh}:45 PM", "automated pre-flight caught the schema mismatch in staging with zero alerts"),
    ("transit_commute", "downtown express line", "turning a {m}-minute commute into {h} hours inside a stalled tunnel", "bypassing three local stops on schedule and arriving {m2} minutes early"),
    ("product_review", "waterproof field watch", "fogging up completely after washing dishes for {m2} seconds", "staying crystal clear through a {m}-minute lap swim"),
    ("finance_ops", "quarterly invoice bot", "sending {k} duplicate overdue warnings for wires settled Tuesday", "reconciling all {k} wire receipts cleanly with zero duplicate notices"),
    ("weather_travel", "coastal weekend forecast", "delivering sideways sleet and {m}-knot freezing gusts", "holding a steady 22C breeze under clear skies all afternoon"),
    ("customer_support", "priority 15-minute callback", "leaving callers on hold {h} hours before dropping the line", "connecting a specialist in {m2} minutes and resolving the ticket on one call"),
    ("code_review", "production config patch", "disabling linter checks and committing plain tokens to main", "blocking the credential pattern in pre-commit before push"),
    ("office_ops", "executive alignment sync", "taking {h} hours solely to schedule next week's agenda sync", "closing all {k} milestones in {m} minutes and canceling follow-ups"),
    ("warehouse_ops", "automated barcode scanner", "flagging empty pallets as {k}00 surplus units in bay {b}", "reconciling bay {b} pallet counts within {m2} seconds of dock arrival"),
    ("cloud_infra", "predictive autoscaler", "spinning up {k}0 idle nodes two hours after traffic subsided", "right-sizing cluster capacity within {m2} minutes of the burst ending"),
)


def generate_irony_sarcasm_rows(n: int, *, seed: int = 20261201) -> list[dict[str, Any]]:
    """Generate ``n`` contrastive ironic/sarcastic vs sincere literal interpretation items."""
    rng = random.Random(int(seed) + 59)
    rows: list[dict[str, Any]] = []
    speakers = ("ops_lead", "commuter", "verified_buyer", "analyst", "developer", "reviewer", "sre", "pm")
    channels = ("incident_slack", "support_ticket", "product_forum", "team_standup", "status_update", "pr_comment")
    subtypes = ("verbal_irony", "sarcastic_critique", "hyperbolic_irony")
    for i in range(n):
        genre, subj, bad_evt, good_evt = _IRONY_SLOT_EVENTS[i % len(_IRONY_SLOT_EVENTS)]
        k = rng.randint(2, 9)
        hh = rng.randint(8, 11)
        m = rng.randint(15, 45)
        m2 = rng.randint(3, 12)
        h = rng.randint(2, 5)
        b = rng.choice(["A", "B", "C", "D", "E", "F"])
        fmt = {"k": k, "hh": hh, "m": m, "m2": m2, "h": h, "b": b}
        bad_filled = bad_evt.format(**fmt)
        good_filled = good_evt.format(**fmt)

        is_ironic = (i % 2) == 0
        opener = rng.choice(_IRONY_OPENERS)
        subtype = subtypes[(i // len(_IRONY_SLOT_EVENTS)) % len(subtypes)]
        if is_ironic:
            utterance = f"{opener} the {subj} is {bad_filled}."
        else:
            utterance = f"Glad to confirm the {subj} succeeded by {good_filled}."

        speaker = speakers[(i + rng.randint(0, 7)) % len(speakers)]
        channel = channels[(i + rng.randint(0, 5)) % len(channels)]
        context = f"[{genre}] {channel} note from {speaker} regarding {subj}"

        if (i // 2) % 3 == 0:
            gold_key = subtype if is_ironic else "literal"
            criteria = {
                "verbal_irony": "Expresses frustration or absurdity by praising a negative event.",
                "sarcastic_critique": "Uses mock approval to criticize a failure or broken promise.",
                "hyperbolic_irony": "Uses exaggerated positive framing for unpleasant conditions.",
                "literal": "Sincere, straightforward statement matching its surface wording.",
            }
            rows.append(
                make_reasoning_stage_row(
                    row_id=f"cc_r2_irony_choice_{i:06d}",
                    source_family="reasoning_v2_irony_sarcasm",
                    source=f"synthetic-internal/irony_contrast/{genre}",
                    workflow="irony_subtype_choice",
                    state={"context": context, "utterance": utterance},
                    q_type="choice",
                    instructions="Determine whether the utterance is literal or a specific form of sarcasm/irony.",
                    criteria=criteria,
                    probs={k_opt: (1.0 if k_opt == gold_key else 0.0) for k_opt in criteria},
                    gold_choice=gold_key,
                    domain_bucket="irony_sarcasm",
                )
            )
        else:
            rows.append(
                _make_noul_row(
                    row_id=f"cc_r2_irony_noul_{i:06d}",
                    source_family="reasoning_v2_irony_sarcasm",
                    source=f"synthetic-internal/irony_contrast/{genre}",
                    workflow="irony_sarcasm_noul",
                    state={"context": context, "utterance": utterance},
                    instructions="Is the speaker being sarcastic or ironic rather than meaning the literal praise?",
                    is_true=is_ironic,
                    true_desc="Yes, the utterance uses sarcasm or verbal irony opposite its literal surface.",
                    false_desc="No, the utterance is sincere and meant literally.",
                    domain_bucket="irony_sarcasm",
                )
            )
    return rows


# ---------------------------------------------------------------------------
# 5. Apache-2.0 Cloudflare/clairic-flash Reasoning Record Converter
# ---------------------------------------------------------------------------


def convert_clairic_reasoning_record(
    raw: Mapping[str, Any],
    *,
    idx: int,
    default_license: str = "Apache-2.0",
) -> dict[str, Any] | None:
    """Convert an ``Apache-2.0`` `Cloudflare/clairic-flash` JSONL item into ``stage_decision_v1``."""
    lic = str(raw.get("license") or default_license)
    if classify_license_tier(lic) != "commercial_clean":
        return None
    bucket = str(raw.get("domain_bucket") or "").strip()
    if bucket not in DOMAIN_BUCKETS:
        return None

    # Already canonical stage_decision_v1
    if "questions" in raw and "gold" in raw and "state" in raw:
        qs = json.loads(raw["questions"]) if isinstance(raw["questions"], str) else raw["questions"]
        g = json.loads(raw["gold"]) if isinstance(raw["gold"], str) else raw["gold"]
        q0 = qs.get("q0") if isinstance(qs, Mapping) else None
        g0 = g.get("q0") if isinstance(g, Mapping) else None
        if not isinstance(q0, Mapping) or not isinstance(g0, Mapping):
            return None
        q_type = str(q0.get("type") or "choice")
        gold_val = g0.get("noul") if q_type == "noul" else g0.get(q_type)
        if gold_val is None:
            return None
        return make_reasoning_stage_row(
            row_id=str(raw.get("id") or f"cc_r2_clairic_{bucket}_{idx:06d}"),
            source_family=f"clairic_{bucket}",
            source=str(raw.get("source") or "Cloudflare/clairic-flash"),
            workflow=str(raw.get("workflow") or f"clairic_{bucket}"),
            state=raw["state"],
            q_type=q_type,
            instructions=str(q0.get("instructions") or ""),
            criteria=q0.get("criteria") or {},
            probs=g0.get("probabilities") or {},
            gold_choice=gold_val,
            domain_bucket=bucket,
            license_str=lic,
        )

    state = raw.get("state")
    instr = str(raw.get("instructions") or raw.get("question") or "").strip()
    if state is None or not instr:
        return None
    q_type = str(raw.get("task_type") or "noul").lower()
    if q_type == "noul":
        label_val = raw.get("label")
        if label_val is None:
            return None
        is_true = bool(label_val) if isinstance(label_val, bool) else str(label_val).strip().lower() in ("1", "true", "yes")
        return _make_noul_row(
            row_id=str(raw.get("id") or f"cc_r2_clairic_{bucket}_{idx:06d}"),
            source_family=f"clairic_{bucket}",
            source=str(raw.get("source") or "Cloudflare/clairic-flash"),
            workflow=f"clairic_{bucket}_noul",
            state=state,
            instructions=instr,
            is_true=is_true,
            true_desc=str(raw.get("true_desc") or "Yes, true."),
            false_desc=str(raw.get("false_desc") or "No, false."),
            domain_bucket=bucket,
            license_str=lic,
        )

    if q_type == "choice":
        opts = raw.get("options") or raw.get("criteria")
        gold_key = str(raw.get("gold_choice") or raw.get("label") or "").strip()
        if isinstance(opts, Mapping) and gold_key in opts and len(opts) >= 2:
            probs = {str(k): (1.0 if str(k) == gold_key else 0.0) for k in opts}
            return make_reasoning_stage_row(
                row_id=str(raw.get("id") or f"cc_r2_clairic_{bucket}_{idx:06d}"),
                source_family=f"clairic_{bucket}",
                source=str(raw.get("source") or "Cloudflare/clairic-flash"),
                workflow=f"clairic_{bucket}_choice",
                state=state,
                q_type="choice",
                instructions=instr,
                criteria={str(k): str(v) for k, v in opts.items()},
                probs=probs,
                gold_choice=gold_key,
                domain_bucket=bucket,
                license_str=lic,
            )

    return None


__all__ = [
    "DOMAIN_BUCKETS",
    "build_grounded_noul_pair",
    "convert_clairic_reasoning_record",
    "generate_causal_dag_rows",
    "generate_irony_sarcasm_rows",
    "generate_python_trace_rows",
    "generate_sci_clinical_nli_rows",
    "is_d_separated",
    "is_valid_backdoor_set",
    "make_reasoning_stage_row",
    "perturb_claim_for_hallucination",
    "safe_exec_python_call",
]
