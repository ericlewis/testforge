#!/usr/bin/env python3
"""Procedural Multi-Domain Counterfactual World Engine (10 Train Grammars + 4 Unseen Eval Families).

Every generated triplet contains `(base, decisive_flip, irrelevant_perturbation)` solved by an
exact executable rule evaluator. Randomizes domain skins, option descriptions, render format
(JSON dict vs prose lines), and irrelevant distractor fields so models learn executable rule
reasoning and counterfactual invariance instead of prompt memorization.
"""

from __future__ import annotations

import argparse
import copy
import json
import random
import sys
from pathlib import Path
from typing import Any

_SCRIPTS_DIR = Path(__file__).resolve().parent
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))

from build_counterfactual_curriculum import (  # noqa: E402
    _make_unseen_clinical_override_eval_triplet,
    _make_unseen_warehouse_eval_triplet,
)

TRAIN_WORLD_FAMILIES = frozenset({
    "proc_state_machine_actuator",
    "proc_state_machine_scheduler",
    "proc_nested_override_precedence",
    "proc_resource_budget_arithmetic",
    "proc_temporal_window_scheduling",
    "proc_causal_do_dag",
    "proc_evidence_entailment_multi",
    "proc_symbolic_rule_mapping",
    "proc_multi_doc_conflict_resolution",
    "proc_boolean_dnf_interlock",
    "proc_home_appliance_action_outcome",
    "proc_causal_counterfactual_ladder",
    "proc_rule_reversal_arb_symbol",
    "proc_clinical_evidence_conflict",
})

EVAL_WORLD_FAMILIES = frozenset({
    "unseen_warehouse_automation_transitions",
    "unseen_clinical_protocol_override",
    "unseen_contract_clause_precedence_cf",
    "unseen_multistep_routing_transition_cf",
    "unseen_finance_covenant_breach_cf",
    "unseen_grid_dispatch_consequence_cf",
})

_ACTUATOR_SKINS = [
    {
        "skin": "hvac",
        "primary_var": "room_temp_f",
        "low_th": 66,
        "high_th": 74,
        "barrier_key": "vent_flap",
        "barrier_bad": "stuck_open",
        "barrier_ok": "sealed",
        "power_key": "compressor_rail",
        "act_up": "engage_heater_coil",
        "act_down": "run_chiller_fan",
        "act_fix": "close_vent_flap",
        "act_idle": "standby_monitor",
        "out_up": "temperature_rises",
        "out_down": "temperature_drops",
        "out_fix": "airflow_sealed_stabilizes",
        "out_idle": "state_remains_unchanged",
    },
    {
        "skin": "irrigation",
        "primary_var": "soil_moisture_pct",
        "low_th": 30,
        "high_th": 60,
        "barrier_key": "drain_gate",
        "barrier_bad": "stuck_open",
        "barrier_ok": "closed",
        "power_key": "pump_breaker",
        "act_up": "open_drip_valve",
        "act_down": "start_sump_drain",
        "act_fix": "seal_drain_gate",
        "act_idle": "standby_monitor",
        "out_up": "moisture_increases",
        "out_down": "moisture_decreases",
        "out_fix": "runoff_halted_moisture_holds",
        "out_idle": "state_remains_unchanged",
    },
    {
        "skin": "microgrid",
        "primary_var": "bus_voltage_v",
        "low_th": 225,
        "high_th": 245,
        "barrier_key": "tie_breaker",
        "barrier_bad": "stuck_open",
        "barrier_ok": "engaged",
        "power_key": "inverter_bus",
        "act_up": "boost_battery_discharge",
        "act_down": "shed_dump_load",
        "act_fix": "close_tie_breaker",
        "act_idle": "standby_monitor",
        "out_up": "voltage_rises",
        "out_down": "voltage_drops",
        "out_fix": "bus_synced_voltage_holds",
        "out_idle": "state_remains_unchanged",
    },
    {
        "skin": "greenhouse",
        "primary_var": "humidity_pct",
        "low_th": 45,
        "high_th": 75,
        "barrier_key": "roof_louver",
        "barrier_bad": "stuck_open",
        "barrier_ok": "latched",
        "power_key": "mister_pump",
        "act_up": "trigger_mist_nozzles",
        "act_down": "activate_dehumidifier",
        "act_fix": "latch_roof_louver",
        "act_idle": "standby_monitor",
        "out_up": "humidity_rises",
        "out_down": "humidity_drops",
        "out_fix": "envelope_sealed_stabilizes",
        "out_idle": "state_remains_unchanged",
    },
    {
        "skin": "aquarium",
        "primary_var": "dissolved_o2_mg",
        "low_th": 6,
        "high_th": 10,
        "barrier_key": "skimmer_lid",
        "barrier_bad": "stuck_open",
        "barrier_ok": "sealed",
        "power_key": "aerator_relay",
        "act_up": "increase_airstone_flow",
        "act_down": "reduce_o2_injection",
        "act_fix": "close_skimmer_lid",
        "act_idle": "standby_monitor",
        "out_up": "oxygen_level_rises",
        "out_down": "oxygen_level_drops",
        "out_fix": "pressure_sealed_holds",
        "out_idle": "state_remains_unchanged",
    },
    {
        "skin": "cooling_loop",
        "primary_var": "coolant_psi",
        "low_th": 35,
        "high_th": 55,
        "barrier_key": "bleed_valve",
        "barrier_bad": "stuck_open",
        "barrier_ok": "seated",
        "power_key": "circulator_relay",
        "act_up": "ramp_feed_pump",
        "act_down": "open_relief_bypass",
        "act_fix": "seat_bleed_valve",
        "act_idle": "standby_monitor",
        "out_up": "pressure_rises",
        "out_down": "pressure_drops",
        "out_fix": "loop_sealed_pressure_holds",
        "out_idle": "state_remains_unchanged",
    },
]

_SCHEDULER_SKINS = [
    ("ci_runners", "pending_jobs", "quota_token", "fast_pool", "queue_backlog_clears", "jobs_throttled", "jobs_drained_safely", "queue_unchanged"),
    ("print_farm", "queued_plates", "filament_spool", "high_temp_bay", "print_backlog_clears", "plates_paused", "farm_idled_safely", "queue_unchanged"),
    ("ev_chargers", "waiting_evs", "grid_permit", "dc_fast_bay", "charge_queue_clears", "chargers_throttled", "bays_isolated_safely", "queue_unchanged"),
    ("freight_dock", "inbound_trailers", "customs_clearance", "express_gate", "dock_backlog_clears", "trailers_held", "gate_locked_safely", "queue_unchanged"),
    ("lab_centrifuge", "sample_racks", "rotor_balance", "cold_rotor", "sample_queue_clears", "runs_deferred", "rotor_halted_safely", "queue_unchanged"),
]

_DISTRACTORS = [
    ("chassis_paint", ["matte_black", "industrial_gray", "cobalt"]),
    ("operator_badge", ["OP-114", "OP-402", "OP-789"]),
    ("firmware_build", ["v4.2.1-rc1", "v4.9.0", "v5.0.3"]),
    ("cabinet_label", ["Bay-East", "Rack-09", "Shelf-C"]),
]


def _render_state(d: dict[str, Any], rng: random.Random) -> Any:
    if rng.random() < 0.55:
        return d
    return "\n".join(f"{k}: {v}" for k, v in d.items())


def _apply_irrel(base: dict[str, Any], rng: random.Random) -> dict[str, Any]:
    out = copy.deepcopy(base)
    k, vals = rng.choice(_DISTRACTORS)
    cur = out.get(k)
    choices = [v for v in vals if v != cur]
    out[k] = rng.choice(choices)
    out["telemetry_seq"] = rng.randint(1000, 9999)
    return out


def _wrap_triplet(
    gid: str,
    family: str,
    base_state: dict[str, Any],
    flip_state: dict[str, Any],
    irrel_state: dict[str, Any],
    qs: dict[str, Any],
    gold_base: dict[str, str],
    gold_flip: dict[str, str],
    rng: random.Random,
    forbidden: list[list[str]] | None = None,
) -> list[dict[str, Any]]:
    use_prose = rng.random() < 0.45

    def _fmt(st: dict[str, Any]) -> Any:
        return "\n".join(f"{k}: {v}" for k, v in st.items()) if use_prose else st

    rows: list[dict[str, Any]] = []
    for rel, st, g in (
        ("base", base_state, gold_base),
        ("decisive_flip", flip_state, gold_flip),
        ("irrelevant_perturbation", irrel_state, gold_base),
    ):
        row: dict[str, Any] = {
            "id": f"{gid}_{rel}",
            "source": family,
            "source_family": family,
            "state": _fmt(st),
            "questions": copy.deepcopy(qs),
            "gold": dict(g),
            "metadata": {"family": family, "cf_group_id": gid, "cf_relation": rel},
        }
        if forbidden is not None:
            row["case_consistency_rules"] = {"forbidden_pairs": forbidden}
        rows.append(row)
    return rows


def _gen_state_machine_actuator(idx: int, rng: random.Random) -> list[dict[str, Any]]:
    skin = _ACTUATOR_SKINS[idx % len(_ACTUATOR_SKINS)]
    gid = f"p_act_{skin['skin']}_{idx:05d}"
    lo, hi = skin["low_th"], skin["high_th"]
    val = rng.choice([lo - 6, hi + 6, (lo + hi) // 2])
    barrier_bad = idx % 3 == 0
    power_ok = idx % 4 != 1

    def _solve(v: int, b_bad: bool, p_ok: bool) -> tuple[str, str]:
        if b_bad:
            return skin["act_fix"], skin["out_fix"]
        if not p_ok:
            return skin["act_idle"], skin["out_idle"]
        if v < lo:
            return skin["act_up"], skin["out_up"]
        if v > hi:
            return skin["act_down"], skin["out_down"]
        return skin["act_idle"], skin["out_idle"]

    a_b, o_b = _solve(val, barrier_bad, power_ok)
    # Force a clean decisive flip across transitions
    if barrier_bad:
        fv, fb, fp = lo - 5, False, True
    elif not power_ok:
        fv, fb, fp = hi + 5, False, True
    elif val < lo:
        fv, fb, fp = hi + 5, False, True
    elif val > hi:
        fv, fb, fp = lo - 5, False, True
    else:
        fv, fb, fp = hi + 6, False, True
    a_f, o_f = _solve(fv, fb, fp)

    policy = (
        f"Controller ({skin['skin']}): If {skin['barrier_key']}=={skin['barrier_bad']}, execute {skin['act_fix']}. "
        f"Else if {skin['power_key']}!=online, execute {skin['act_idle']}. "
        f"Else if {skin['primary_var']}<{lo}, execute {skin['act_up']}; "
        f"if >{hi}, execute {skin['act_down']}; else {skin['act_idle']}."
    )
    base_st = {
        "rule": policy,
        skin["primary_var"]: val,
        skin["barrier_key"]: skin["barrier_bad"] if barrier_bad else skin["barrier_ok"],
        skin["power_key"]: "online" if power_ok else "tripped",
        "chassis_paint": "industrial_gray",
    }
    flip_st = copy.deepcopy(base_st)
    flip_st[skin["primary_var"]] = fv
    flip_st[skin["barrier_key"]] = skin["barrier_bad"] if fb else skin["barrier_ok"]
    flip_st[skin["power_key"]] = "online" if fp else "tripped"
    irrel_st = _apply_irrel(base_st, rng)

    qs = {
        "action": {
            "type": "choice",
            "instructions": f"Select the required {skin['skin']} control action.",
            "criteria": {
                skin["act_up"]: "Increase controlled quantity toward setpoint",
                skin["act_down"]: "Decrease controlled quantity toward setpoint",
                skin["act_fix"]: "Close/seal mechanical barrier before actuation",
                skin["act_idle"]: "Hold actuation idle and monitor",
            },
        },
        "outcome": {
            "type": "choice",
            "instructions": f"Predict the resulting {skin['skin']} state transition.",
            "criteria": {
                skin["out_up"]: "Controlled variable measurably increases",
                skin["out_down"]: "Controlled variable measurably decreases",
                skin["out_fix"]: "Mechanical barrier seals and level stabilizes",
                skin["out_idle"]: "No actuation happens and state remains unchanged",
            },
        },
    }
    forbidden = [
        [skin["act_up"], skin["out_down"]],
        [skin["act_up"], skin["out_idle"]],
        [skin["act_down"], skin["out_up"]],
        [skin["act_down"], skin["out_idle"]],
        [skin["act_idle"], skin["out_up"]],
        [skin["act_idle"], skin["out_down"]],
        [skin["act_fix"], skin["out_up"]],
        [skin["act_fix"], skin["out_down"]],
    ]
    return _wrap_triplet(
        gid, "proc_state_machine_actuator", base_st, flip_st, irrel_st, qs,
        {"action": a_b, "outcome": o_b}, {"action": a_f, "outcome": o_f}, rng, forbidden=forbidden,
    )


def _gen_state_machine_scheduler(idx: int, rng: random.Random) -> list[dict[str, Any]]:
    sk, qkey, tok_k, pool_k, o_run, o_thr, o_halt, o_idle = _SCHEDULER_SKINS[idx % len(_SCHEDULER_SKINS)]
    gid = f"p_sched_{sk}_{idx:05d}"
    qlen = rng.choice([0, 4, 15])
    has_tok = idx % 2 == 0
    thermal_ok = idx % 3 != 0

    def _solve(q: int, tk: bool, th: bool) -> tuple[str, str]:
        if not th:
            return "emergency_drain_pool", o_halt
        if q == 0:
            return "keep_idle", o_idle
        if tk:
            return "dispatch_burst", o_run
        return "throttle_queue", o_thr

    a_b, o_b = _solve(qlen, has_tok, thermal_ok)
    if not thermal_ok:
        fq, ftk, fth = 12, True, True
    elif qlen == 0:
        fq, ftk, fth = 10, False, True
    elif has_tok:
        fq, ftk, fth = qlen, False, True
    else:
        fq, ftk, fth = qlen, True, True
    a_f, o_f = _solve(fq, ftk, fth)

    rule = (
        f"Scheduler ({sk}): If thermal!=nominal -> emergency_drain_pool. "
        f"Else if {qkey}==0 -> keep_idle. Else if {tok_k}==valid -> dispatch_burst; else throttle_queue."
    )
    base_st = {
        "rule": rule,
        "thermal": "nominal" if thermal_ok else "overheat",
        qkey: qlen,
        tok_k: "valid" if has_tok else "missing",
        pool_k: "ready",
        "operator_badge": "OP-114",
    }
    flip_st = copy.deepcopy(base_st)
    flip_st["thermal"] = "nominal" if fth else "overheat"
    flip_st[qkey] = fq
    flip_st[tok_k] = "valid" if ftk else "missing"
    irrel_st = _apply_irrel(base_st, rng)

    qs = {
        "schedule_op": {
            "type": "choice",
            "instructions": f"Choose {sk} scheduler operation.",
            "criteria": {
                "dispatch_burst": "Allocate full burst workers immediately",
                "throttle_queue": "Cap concurrency and hold backlog",
                "emergency_drain_pool": "Abort queue and isolate pool hardware",
                "keep_idle": "Leave scheduler idle with no dispatch",
            },
        },
        "queue_outcome": {
            "type": "choice",
            "instructions": f"Predict the resulting {sk} queue transition.",
            "criteria": {
                o_run: "Active backlog clears at peak rate",
                o_thr: "Pending items remain queued under throttle",
                o_halt: "Hardware isolates cleanly and stops accepting load",
                o_idle: "Zero work scheduled and queue state stays unchanged",
            },
        },
    }
    forbidden = [
        ["dispatch_burst", o_thr],
        ["dispatch_burst", o_halt],
        ["dispatch_burst", o_idle],
        ["throttle_queue", o_run],
        ["throttle_queue", o_halt],
        ["emergency_drain_pool", o_run],
        ["keep_idle", o_run],
        ["keep_idle", o_halt],
    ]
    return _wrap_triplet(
        gid, "proc_state_machine_scheduler", base_st, flip_st, irrel_st, qs,
        {"schedule_op": a_b, "queue_outcome": o_b}, {"schedule_op": a_f, "queue_outcome": o_f}, rng, forbidden=forbidden,
    )


def _gen_nested_override(idx: int, rng: random.Random) -> list[dict[str, Any]]:
    gid = f"p_ovr_{idx:05d}"
    role = rng.choice(["guest", "analyst", "admin"])
    mfa = idx % 2 == 0
    sec_lock = idx % 3 == 0
    breakglass = idx % 5 == 0

    def _solve(r: str, m: bool, lock: bool, bg: bool) -> str:
        if lock and not bg:
            return "deny_locked"
        if r == "admin" and (m or bg):
            return "allow_full"
        if r == "analyst" and m:
            return "allow_readonly"
        return "require_step_up"

    crit = {
        "allow_full": "Grant read/write execution",
        "allow_readonly": "Grant read-only query access",
        "require_step_up": "Require higher role or MFA verification",
        "deny_locked": "Hard deny under active security lockdown",
    }
    gb = _solve(role, mfa, sec_lock, breakglass)
    if sec_lock and not breakglass:
        fr, fm, fl, fbg = "admin", True, True, True
    elif gb == "allow_full":
        fr, fm, fl, fbg = "guest", False, False, False
    else:
        fr, fm, fl, fbg = "admin", True, False, False
    gf = _solve(fr, fm, fl, fbg)

    rule = "If sec_lock and not breakglass: deny_locked. Else if admin and (mfa or breakglass): allow_full. Else if analyst and mfa: allow_readonly. Else: require_step_up."
    base_st = {"rule": rule, "role": role, "mfa": mfa, "sec_lock": sec_lock, "breakglass": breakglass, "firmware_build": "v4.9.0"}
    flip_st = {**base_st, "role": fr, "mfa": fm, "sec_lock": fl, "breakglass": fbg}
    irrel_st = _apply_irrel(base_st, rng)
    qs = {"q": {"type": "choice", "instructions": "Resolve the access decision.", "criteria": crit}}
    return _wrap_triplet(gid, "proc_nested_override_precedence", base_st, flip_st, irrel_st, qs, {"q": gb}, {"q": gf}, rng)


def _gen_budget_arith(idx: int, rng: random.Random) -> list[dict[str, Any]]:
    gid = f"p_bud_{idx:05d}"
    cost = rng.choice([250, 600, 1200])
    cap = rng.choice([500, 1000])
    remaining = rng.choice([200, 800, 1500])
    critical = idx % 2 == 0

    def _solve(c: int, cp: int, rem: int, crit_flag: bool) -> str:
        if c > rem:
            return "reject_insufficient_budget"
        if c <= cp:
            return "approve_full"
        if crit_flag:
            return "approve_exception"
        return "cap_to_limit"

    gb = _solve(cost, cap, remaining, critical)
    if gb == "reject_insufficient_budget":
        fc, fcp, frem, fcr = 400, 500, 1000, critical
    elif gb == "approve_full":
        fc, fcp, frem, fcr = 900, 500, 200, False
    else:
        fc, fcp, frem, fcr = 300, 500, 1000, True
    gf = _solve(fc, fcp, frem, fcr)

    crit = {
        "approve_full": "Approve full requested amount",
        "approve_exception": "Approve above per-item cap due to critical tag",
        "cap_to_limit": "Cap expenditure to item limit",
        "reject_insufficient_budget": "Reject because remaining budget is insufficient",
    }
    rule = "If cost > remaining: reject_insufficient_budget. Else if cost <= item_cap: approve_full. Else if is_critical: approve_exception. Else: cap_to_limit."
    base_st = {"rule": rule, "cost": cost, "item_cap": cap, "remaining": remaining, "is_critical": critical, "cabinet_label": "Bay-East"}
    flip_st = {**base_st, "cost": fc, "item_cap": fcp, "remaining": frem, "is_critical": fcr}
    irrel_st = _apply_irrel(base_st, rng)
    qs = {"q": {"type": "choice", "instructions": "Compute the compliant budget action.", "criteria": crit}}
    return _wrap_triplet(gid, "proc_resource_budget_arithmetic", base_st, flip_st, irrel_st, qs, {"q": gb}, {"q": gf}, rng)


def _gen_temporal_window(idx: int, rng: random.Random) -> list[dict[str, Any]]:
    gid = f"p_time_{idx:05d}"
    eta_h = rng.choice([2, 6, 11])
    sla_h = 8
    in_blackout = idx % 2 == 0

    def _solve(eta: int, sla: int, blk: bool) -> str:
        if eta > sla:
            return "escalate_sla_breach"
        if blk:
            return "defer_post_blackout"
        return "execute_now"

    gb = _solve(eta_h, sla_h, in_blackout)
    if gb == "escalate_sla_breach":
        feta, fblk = 3, False
    elif gb == "defer_post_blackout":
        feta, fblk = 3, False
    else:
        feta, fblk = 10, False
    gf = _solve(feta, sla_h, fblk)

    crit = {
        "execute_now": "Run job immediately inside SLA and open window",
        "defer_post_blackout": "Hold until blackout window ends within SLA",
        "escalate_sla_breach": "Trigger SLA breach escalation immediately",
    }
    rule = "If eta_hours > sla_hours: escalate_sla_breach. Else if in_blackout: defer_post_blackout. Else: execute_now."
    base_st = {"rule": rule, "eta_hours": eta_h, "sla_hours": sla_h, "in_blackout": in_blackout, "operator_badge": "OP-402"}
    flip_st = {**base_st, "eta_hours": feta, "in_blackout": fblk}
    irrel_st = _apply_irrel(base_st, rng)
    qs = {"q": {"type": "choice", "instructions": "Select the compliant scheduling action.", "criteria": crit}}
    return _wrap_triplet(gid, "proc_temporal_window_scheduling", base_st, flip_st, irrel_st, qs, {"q": gb}, {"q": gf}, rng)


def _gen_causal_do_dag(idx: int, rng: random.Random) -> list[dict[str, Any]]:
    gid = f"p_dag_{idx:05d}"
    do_x = idx % 2 == 0
    z_conf = rng.choice([0, 1])
    w_noise = rng.choice(["low", "high"])
    # Graph: Z -> X, Z -> Y_bias, do(X=x) cuts Z -> X; Y = (X == 1) XOR (edge_mode == 'invert')
    inv_mode = (idx // 2) % 2 == 1

    def _solve(x_val: int, invert: bool) -> str:
        out = (x_val == 1) ^ invert
        return "yes" if out else "no"

    gb = _solve(1 if do_x else 0, inv_mode)
    gf = _solve(0 if do_x else 1, inv_mode)
    base_st = {
        "structural_equations": "Intervention cuts parent edge Z->X. Downstream output Y = (X == 1) XOR (mode == 'invert'). Variable W is exogenous display noise.",
        "intervention": f"do(X={1 if do_x else 0})",
        "observed_Z": z_conf,
        "mode": "invert" if inv_mode else "direct",
        "exogenous_W": w_noise,
    }
    flip_st = {**base_st, "intervention": f"do(X={0 if do_x else 1})"}
    irrel_st = {**base_st, "observed_Z": 1 - z_conf, "exogenous_W": ("high" if w_noise == "low" else "low")}
    qs = {"q": {"type": "noul", "instructions": "Does downstream Y evaluate to True under this intervention?"}}
    return _wrap_triplet(gid, "proc_causal_do_dag", base_st, flip_st, irrel_st, qs, {"q": gb}, {"q": gf}, rng)


def _gen_evidence_entailment(idx: int, rng: random.Random) -> list[dict[str, Any]]:
    gid = f"p_ent_{idx:05d}"
    biomarker_pos = idx % 2 == 0
    missing_screen = idx % 3 == 0
    conflicting_lab = idx % 4 == 0

    def _solve(bio: bool, miss: bool, conf: bool) -> str:
        if conf:
            return "contradicted"
        if miss:
            return "insufficient"
        return "entailed" if bio else "contradicted"

    gb = _solve(biomarker_pos, missing_screen, conflicting_lab)
    if gb == "entailed":
        fb, fm, fc = False, False, True
    elif gb == "insufficient":
        fb, fm, fc = True, False, False
    else:
        fb, fm, fc = True, False, False
    gf = _solve(fb, fm, fc)

    crit = {
        "entailed": "All required criteria positively supported with zero conflict",
        "contradicted": "At least one criterion or lab explicitly refutes claim",
        "insufficient": "Required screen missing without contradiction",
    }
    rule = "If conflicting_lab: contradicted. Else if missing_baseline_screen: insufficient. Else entailed iff biomarker_positive."
    base_st = {"rule": rule, "biomarker_positive": biomarker_pos, "missing_baseline_screen": missing_screen, "conflicting_lab": conflicting_lab, "chassis_paint": "cobalt"}
    flip_st = {**base_st, "biomarker_positive": fb, "missing_baseline_screen": fm, "conflicting_lab": fc}
    irrel_st = _apply_irrel(base_st, rng)
    qs = {"q": {"type": "choice", "instructions": "Determine hypothesis verification status.", "criteria": crit}}
    return _wrap_triplet(gid, "proc_evidence_entailment_multi", base_st, flip_st, irrel_st, qs, {"q": gb}, {"q": gf}, rng)


def _gen_symbolic_mapping(idx: int, rng: random.Random) -> list[dict[str, Any]]:
    gid = f"p_sym_{idx:05d}"
    tokens = ["SIG_ALPHA", "SIG_BETA", "SIG_GAMMA", "SIG_DELTA"]
    actions = ["ACT_BLUE", "ACT_GREEN", "ACT_AMBER", "ACT_RED"]
    perm = list(actions)
    rng.shuffle(perm)
    mapping = dict(zip(tokens, perm))
    active_tok = tokens[idx % len(tokens)]
    flip_tok = tokens[(idx + 1) % len(tokens)]

    gb = mapping[active_tok]
    gf = mapping[flip_tok]
    crit = {a: f"Emit symbolic code {a}" for a in actions}
    base_st = {"rule_table": mapping, "observed_signal": active_tok, "firmware_build": "v5.0.3"}
    flip_st = {**base_st, "observed_signal": flip_tok}
    irrel_st = _apply_irrel(base_st, rng)
    qs = {"q": {"type": "choice", "instructions": "Look up the action bound to observed_signal in rule_table.", "criteria": crit}}
    return _wrap_triplet(gid, "proc_symbolic_rule_mapping", base_st, flip_st, irrel_st, qs, {"q": gb}, {"q": gf}, rng)


def _gen_multi_doc_conflict(idx: int, rng: random.Random) -> list[dict[str, Any]]:
    gid = f"p_doc_{idx:05d}"
    # Doc A vs Doc B conflict; higher authority wins, ties broken by newer effective_year
    auth_a = rng.choice([1, 2])
    auth_b = rng.choice([1, 2])
    yr_a, yr_b = (2025, 2024) if idx % 2 == 0 else (2023, 2026)

    def _solve(aa: int, ab: int, ya: int, yb: int) -> str:
        if (aa, ya) > (ab, yb):
            return "follow_doc_a"
        return "follow_doc_b"

    gb = _solve(auth_a, auth_b, yr_a, yr_b)
    if gb == "follow_doc_a":
        faa, fab, fya, fyb = 1, 3, 2023, 2026
    else:
        faa, fab, fya, fyb = 3, 1, 2026, 2023
    gf = _solve(faa, fab, fya, fyb)

    crit = {
        "follow_doc_a": "Enforce Directive A requirement",
        "follow_doc_b": "Enforce Directive B requirement",
    }
    base_st = {
        "precedence": "Higher authority rank overrides; tie broken by newer effective_year.",
        "doc_a": {"authority_rank": auth_a, "effective_year": yr_a},
        "doc_b": {"authority_rank": auth_b, "effective_year": yr_b},
        "cabinet_label": "Rack-09",
    }
    flip_st = copy.deepcopy(base_st)
    flip_st["doc_a"] = {"authority_rank": faa, "effective_year": fya}
    flip_st["doc_b"] = {"authority_rank": fab, "effective_year": fyb}
    irrel_st = _apply_irrel(base_st, rng)
    qs = {"q": {"type": "choice", "instructions": "Which conflicting directive governs?", "criteria": crit}}
    return _wrap_triplet(gid, "proc_multi_doc_conflict_resolution", base_st, flip_st, irrel_st, qs, {"q": gb}, {"q": gf}, rng)


def _gen_boolean_dnf(idx: int, rng: random.Random) -> list[dict[str, Any]]:
    gid = f"p_dnf_{idx:05d}"
    a, b, c, d = (bool((idx >> k) & 1) for k in range(4))

    def _solve(va: bool, vb: bool, vc: bool, vd: bool) -> str:
        return "yes" if ((va and not vb) or (vc and vd)) else "no"

    gb = _solve(a, b, c, d)
    if gb == "yes":
        fa, fb, fc, fd = False, True, False, False
    else:
        fa, fb, fc, fd = True, False, True, True
    gf = _solve(fa, fb, fc, fd)

    base_st = {"formula": "(A AND NOT B) OR (C AND D)", "A": a, "B": b, "C": c, "D": d, "operator_badge": "OP-789"}
    flip_st = {**base_st, "A": fa, "B": fb, "C": fc, "D": fd}
    irrel_st = _apply_irrel(base_st, rng)
    qs = {"q": {"type": "noul", "instructions": "Does the boolean interlock formula evaluate to True?"}}
    return _wrap_triplet(gid, "proc_boolean_dnf_interlock", base_st, flip_st, irrel_st, qs, {"q": gb}, {"q": gf}, rng)


def _make_unseen_contract_clause_eval_triplet(idx: int, rng: random.Random) -> list[dict[str, Any]]:
    gid = f"eval_contract_{idx:05d}"
    addendum_signed = idx % 2 == 0
    sow_cap_override = rng.choice([True, False])

    def _solve(add_ok: bool, sow_ok: bool) -> str:
        if add_ok:
            return "apply_addendum_tier"
        if sow_ok:
            return "apply_sow_tier"
        return "apply_msa_default"

    gb = _solve(addendum_signed, sow_cap_override)
    if gb == "apply_addendum_tier":
        fa, fs = False, False
    elif gb == "apply_sow_tier":
        fa, fs = True, False
    else:
        fa, fs = True, True
    gf = _solve(fa, fs)

    crit = {
        "apply_addendum_tier": "Governing SLA comes from signed Addendum",
        "apply_sow_tier": "Governing SLA comes from SOW override",
        "apply_msa_default": "Governing SLA falls back to base MSA",
    }
    base_st = {
        "clause_hierarchy": "Signed Addendum supersedes SOW override, which supersedes base MSA default.",
        "signed_addendum_present": addendum_signed,
        "sow_override_active": sow_cap_override,
        "msa_default_active": True,
        "billing_zip": "10011",
    }
    flip_st = {**base_st, "signed_addendum_present": fa, "sow_override_active": fs}
    irrel_st = {**base_st, "billing_zip": "98101", "pdf_page_count": 42}
    qs = {"q": {"type": "choice", "instructions": "Identify the controlling contract tier.", "criteria": crit}}
    return _wrap_triplet(gid, "unseen_contract_clause_precedence_cf", base_st, flip_st, irrel_st, qs, {"q": gb}, {"q": gf}, rng)


def _make_unseen_routing_transition_eval_triplet(idx: int, rng: random.Random) -> list[dict[str, Any]]:
    gid = f"eval_route_{idx:05d}"
    cold_cargo = idx % 2 == 0
    bridge_closed = idx % 3 == 0
    express_ok = not cold_cargo

    def _solve(cold: bool, b_closed: bool, exp_ok: bool) -> tuple[str, str]:
        if cold:
            return "assign_reefer_hub", "temp_controlled_delivery"
        if b_closed:
            return "detour_ferry_corridor", "delayed_safe_arrival"
        if exp_ok:
            return "route_express_highway", "on_time_arrival"
        return "hold_at_depot", "shipment_held_no_transit"

    ab, ob = _solve(cold_cargo, bridge_closed, express_ok)
    if cold_cargo:
        fc, fbr, fex = False, False, True
    elif bridge_closed:
        fc, fbr, fex = True, False, False
    else:
        fc, fbr, fex = False, True, False
    af, of = _solve(fc, fbr, fex)

    act_crit = {
        "assign_reefer_hub": "Dispatch refrigerated hub line",
        "detour_ferry_corridor": "Reroute around closed bridge via ferry corridor",
        "route_express_highway": "Use primary express highway",
        "hold_at_depot": "Hold freight at origin depot",
    }
    out_crit = {
        "temp_controlled_delivery": "Cargo arrives chilled under active refrigeration",
        "delayed_safe_arrival": "Cargo reaches destination later via detour",
        "on_time_arrival": "Cargo arrives on schedule via highway",
        "shipment_held_no_transit": "Cargo remains stationary at depot",
    }
    forbidden = [
        ["assign_reefer_hub", "shipment_held_no_transit"],
        ["detour_ferry_corridor", "on_time_arrival"],
        ["detour_ferry_corridor", "shipment_held_no_transit"],
        ["route_express_highway", "delayed_safe_arrival"],
        ["route_express_highway", "shipment_held_no_transit"],
        ["hold_at_depot", "on_time_arrival"],
        ["hold_at_depot", "temp_controlled_delivery"],
    ]
    base_st = {
        "dispatch_rules": (
            "If requires_cold_chain -> assign_reefer_hub. Else if north_bridge == closed -> detour_ferry_corridor. "
            "Else if express_lane == open -> route_express_highway; else hold_at_depot."
        ),
        "requires_cold_chain": cold_cargo,
        "north_bridge": "closed" if bridge_closed else "open",
        "express_lane": "open" if express_ok else "closed",
        "truck_decal": "blue-7",
    }
    flip_st = {
        **base_st,
        "requires_cold_chain": fc,
        "north_bridge": "closed" if fbr else "open",
        "express_lane": "open" if fex else "closed",
    }
    irrel_st = {**base_st, "truck_decal": "silver-2", "manifest_font": "mono"}
    qs = {
        "action": {"type": "choice", "instructions": "Select the dispatch route.", "criteria": act_crit},
        "outcome": {"type": "choice", "instructions": "Predict the delivery transition outcome.", "criteria": out_crit},
    }
    return _wrap_triplet(
        gid, "unseen_multistep_routing_transition_cf", base_st, flip_st, irrel_st, qs,
        {"action": ab, "outcome": ob}, {"action": af, "outcome": of}, rng, forbidden=forbidden,
    )


def _gen_home_appliance_action_outcome(idx: int, rng: random.Random) -> list[dict[str, Any]]:
    gid = f"p_app_{idx:05d}"
    skins = [
        ("smart_washer", "lid_latch", "locked", "open", "water_supply", "ready", "drain_blocked", "start_wash_cycle", "latch_washer_lid", "clear_drain_pump", "hold_standby", "cycle_washes_clothes", "lid_seals_safely", "drain_clears_idle", "machine_stays_idle"),
        ("smart_oven", "door_gasket", "sealed", "ajar", "heating_element", "ready", "thermal_trip", "preheat_bake_mode", "seat_oven_door", "reset_thermal_breaker", "hold_standby", "cavity_heats_to_target", "door_seals_safely", "breaker_resets_idle", "machine_stays_idle"),
        ("espresso_bot", "portafilter", "locked", "unlocked", "boiler_tank", "ready", "empty", "pull_espresso_shot", "lock_portafilter", "refill_boiler_tank", "hold_standby", "espresso_brews_cup", "portafilter_locks_safely", "boiler_refills_idle", "machine_stays_idle"),
        ("garage_opener", "photo_sensor", "clear", "obstructed", "motor_clutch", "ready", "jammed", "close_garage_door", "clear_sensor_beam", "disengage_motor_jam", "hold_standby", "door_closes_fully", "sensor_beam_cleared", "clutch_freed_idle", "machine_stays_idle"),
    ]
    sk, bar_k, bar_ok, bar_bad, sub_k, sub_ok, sub_bad, a_go, a_bar, a_sub, a_idle, o_go, o_bar, o_sub, o_idle = skins[idx % len(skins)]
    schedule_armed = idx % 2 == 0
    b_bad = idx % 3 == 0
    s_bad = (idx % 5 == 0) and not b_bad

    def _solve(sched: bool, bb: bool, sb: bool) -> tuple[str, str]:
        if not sched:
            return a_idle, o_idle
        if bb:
            return a_bar, o_bar
        if sb:
            return a_sub, o_sub
        return a_go, o_go

    ab, ob = _solve(schedule_armed, b_bad, s_bad)
    if not schedule_armed:
        fs, fb, fsub = True, False, False
    elif b_bad:
        fs, fb, fsub = True, False, False
    elif s_bad:
        fs, fb, fsub = True, True, False
    else:
        fs, fb, fsub = True, True, False
    af, of = _solve(fs, fb, fsub)

    rule = (
        f"Automation ({sk}): If schedule_armed==False -> {a_idle}. "
        f"Else if {bar_k}=={bar_bad} -> {a_bar}. Else if {sub_k}=={sub_bad} -> {a_sub}. Else -> {a_go}."
    )
    base_st = {
        "automation_rule": rule,
        "schedule_armed": schedule_armed,
        bar_k: bar_bad if b_bad else bar_ok,
        sub_k: sub_bad if s_bad else sub_ok,
        "chassis_paint": "slate",
    }
    flip_st = {**base_st, "schedule_armed": fs, bar_k: bar_bad if fb else bar_ok, sub_k: sub_bad if fsub else sub_ok}
    irrel_st = _apply_irrel(base_st, rng)
    qs = {
        "action": {
            "type": "choice",
            "instructions": f"Choose the scheduled {sk} command.",
            "criteria": {a_go: f"Run primary {sk} task", a_bar: f"Fix {bar_k} fault first", a_sub: f"Resolve {sub_k} condition", a_idle: "Keep appliance idle"},
        },
        "outcome": {
            "type": "choice",
            "instructions": f"Predict the exact physical transition after executing the {sk} command.",
            "criteria": {o_go: "Primary cycle executes cleanly", o_bar: f"{bar_k} fault is remedied safely", o_sub: f"{sub_k} subsystem is restored while idle", o_idle: "Appliance stays powered down/idle"},
        },
    }
    pairs = [(a_go, o_go), (a_bar, o_bar), (a_sub, o_sub), (a_idle, o_idle)]
    forbidden = [[a, o] for a, _ in pairs for _, o in pairs if (a, o) not in pairs]
    return _wrap_triplet(gid, "proc_home_appliance_action_outcome", base_st, flip_st, irrel_st, qs, {"action": ab, "outcome": ob}, {"action": af, "outcome": of}, rng, forbidden=forbidden)


def _gen_causal_counterfactual_ladder(idx: int, rng: random.Random) -> list[dict[str, Any]]:
    gid = f"p_clad_{idx:05d}"
    domains = [
        ("rain", "sprinkler_off", "pavement_wet", "traction_slippery", "wet_weather_chain"),
        ("backlog_spike", "autoscale_on", "queue_saturated", "sla_breach", "compute_latency_scm"),
        ("antigen_high", "enzyme_inhibited", "pathway_active", "fever_present", "biomarker_cascade"),
        ("solar_drop", "battery_bypass", "bus_undervolt", "relay_trip", "microgrid_cascade"),
    ]
    v1, v2, v3, v4, tag = domains[idx % len(domains)]
    invert_edge = idx % 3 == 0
    x1_obs = idx % 2 == 0
    do_val = not x1_obs if (idx % 4 < 2) else x1_obs

    def _eval_do(do_v: bool, inv: bool) -> bool:
        # Intervening on v1 (do(v1=do_v)) controls downstream v3 -> v4; if inv=True, inverted link flips polarity.
        mid = (not do_v) if inv else do_v
        return mid

    yb = _eval_do(do_val, invert_edge)
    # Decisive flip: either flip intervention value do(v1) or toggle causal edge polarity
    if idx % 2 == 0:
        do_f, inv_f = (not do_val), invert_edge
    else:
        do_f, inv_f = do_val, (not invert_edge)
    yf = _eval_do(do_f, inv_f)

    desc_base = (
        f"Structural Causal Model ({tag}): Normally {v1} drives {v3} in the {'OPPOSITE (inverted)' if invert_edge else 'SAME'} direction, "
        f"and {v3} directly causes {v4}. Under intervention do({v1}={do_val}), incoming confounding into {v1} is cut "
        f"regardless of the un-intervened observation ({v1}_observed={x1_obs}, {v2}=True)."
    )
    desc_flip = (
        f"Structural Causal Model ({tag}): Normally {v1} drives {v3} in the {'OPPOSITE (inverted)' if inv_f else 'SAME'} direction, "
        f"and {v3} directly causes {v4}. Under intervention do({v1}={do_f}), incoming confounding into {v1} is cut "
        f"regardless of the un-intervened observation ({v1}_observed={x1_obs}, {v2}=True)."
    )
    base_st = {"scm": desc_base, f"do_{v1}": do_val, "edge_inverted": invert_edge, f"observed_{v1}": x1_obs, "node_tag": "SCM-A"}
    flip_st = {"scm": desc_flip, f"do_{v1}": do_f, "edge_inverted": inv_f, f"observed_{v1}": x1_obs, "node_tag": "SCM-A"}
    irrel_st = _apply_irrel(base_st, rng)
    qs = {
        "q": {
            "type": "noul",
            "instructions": f"After the intervention do({v1}), will downstream outcome {v4} be True?",
            "criteria": {"false": f"No, {v4} will be False", "true": f"Yes, {v4} will be True"},
        }
    }
    gb = "yes" if yb else "no"
    gf = "yes" if yf else "no"
    return _wrap_triplet(gid, "proc_causal_counterfactual_ladder", base_st, flip_st, irrel_st, qs, {"q": gb}, {"q": gf}, rng)


def _gen_rule_reversal_arb_symbol(idx: int, rng: random.Random) -> list[dict[str, Any]]:
    gid = f"p_symrev_{idx:05d}"
    codes = [("KEX", "VORN", "ZUL", "MIRA"), ("TAV", "BREN", "SYL", "QOR"), ("DRA", "PEL", "NYX", "VEX")][idx % 3]
    c_a, c_b, c_c, c_d = codes
    score = rng.choice([25, 65, 90])
    override_flag = idx % 3 == 0
    rule_reversed = idx % 2 == 1

    def _solve(sc: int, ov: bool, rev: bool) -> str:
        if ov:
            return c_d if not rev else c_a
        high = sc >= 50
        if rev:
            high = not high
        return c_b if high else c_c

    gb = _solve(score, override_flag, rule_reversed)
    # Flip rule reversal polarity (keeping score deterministic when high) -> guaranteed label change
    if override_flag:
        f_sc, f_ov, f_rev = score, override_flag, not rule_reversed
    else:
        f_sc, f_ov, f_rev = score, False, not rule_reversed
    gf = _solve(f_sc, f_ov, f_rev)

    base_st = {
        "arbitrary_policy": (
            f"Symbolic routing table: rule_reversed={rule_reversed}. When rule_reversed=False: override==True -> {c_d}; "
            f"else score>=50 -> {c_b}; else -> {c_c}. When rule_reversed=True: override==True -> {c_a}; "
            f"else score>=50 -> {c_c}; else -> {c_b}."
        ),
        "score": score,
        "override": override_flag,
        "rule_reversed": rule_reversed,
        "audit_label": "sym-1",
    }
    flip_st = {**base_st, "arbitrary_policy": base_st["arbitrary_policy"].replace(f"rule_reversed={rule_reversed}", f"rule_reversed={f_rev}", 1), "override": f_ov, "rule_reversed": f_rev}
    irrel_st = _apply_irrel(base_st, rng)
    qs = {
        "q": {
            "type": "choice",
            "instructions": "Evaluate the symbolic routing rule and return the active code.",
            "criteria": {
                c_a: f"Emit symbol {c_a}",
                c_b: f"Emit symbol {c_b}",
                c_c: f"Emit symbol {c_c}",
                c_d: f"Emit symbol {c_d}",
            },
        }
    }
    return _wrap_triplet(gid, "proc_rule_reversal_arb_symbol", base_st, flip_st, irrel_st, qs, {"q": gb}, {"q": gf}, rng)


def _gen_clinical_evidence_conflict(idx: int, rng: random.Random) -> list[dict[str, Any]]:
    gid = f"p_clin_ev_{idx:05d}"
    drugs = [("Drug A (cardio)", "Study-RCT-2025"), ("Agent B (renal)", "Trial-Phase3"), ("Regimen C (pulm)", "Cohort-Multi")]
    dname, sname = drugs[idx % len(drugs)]
    rct_supports = idx % 2 == 0
    rct_present = idx % 3 != 2
    obs_supports = not rct_supports

    def _solve(pres: bool, rct_ok: bool, obs_ok: bool) -> str:
        if not pres:
            return "insufficient_evidence"
        if rct_ok:
            return "supports_efficacy"
        return "refutes_efficacy"

    gb = _solve(rct_present, rct_supports, obs_supports)
    if not rct_present:
        fp, fr, fo = True, True, False
    else:
        fp, fr, fo = True, not rct_supports, rct_supports
    gf = _solve(fp, fr, fo)

    def _mk_st(pres: bool, rct_ok: bool, obs_ok: bool) -> dict[str, Any]:
        ev_rct = f"Blinded RCT (n=2400) {'SUPPORTS' if rct_ok else 'FAILS benefit on'} {dname}." if pres else "Blinded RCT missing/incomplete."
        ev_obs = f"Small observational series (n=65) {'supports' if obs_ok else 'shows null effect for'} {dname}."
        return {
            "evidence_rule": "Decision rule: Randomized Controlled Trial overrides small observational reports; if RCT is missing, answer insufficient_evidence.",
            "rct_finding": ev_rct,
            "observational_finding": ev_obs,
            "trial_id": sname,
            "journal_layout": "two_column",
        }

    base_st = _mk_st(rct_present, rct_supports, obs_supports)
    flip_st = _mk_st(fp, fr, fo)
    irrel_st = _apply_irrel(base_st, rng)
    qs = {
        "q": {
            "type": "choice",
            "instructions": "Determine what the governing clinical evidence establishes.",
            "criteria": {
                "supports_efficacy": "RCT establishes therapeutic efficacy",
                "refutes_efficacy": "RCT finds no therapeutic benefit / refutes efficacy",
                "insufficient_evidence": "Missing pivotal RCT evidence; hold judgment",
            },
        }
    }
    return _wrap_triplet(gid, "proc_clinical_evidence_conflict", base_st, flip_st, irrel_st, qs, {"q": gb}, {"q": gf}, rng)


def _make_unseen_finance_covenant_eval_triplet(idx: int, rng: random.Random) -> list[dict[str, Any]]:
    gid = f"eval_fincov_{idx:05d}"
    dscr = rng.choice([1.05, 1.38])
    waiver = idx % 3 == 0
    cure_funded = idx % 2 == 0

    def _solve(ratio: float, waiv: bool, cure: bool) -> str:
        if ratio >= 1.25:
            return "compliant_in_good_standing"
        if waiv:
            return "technical_breach_waived"
        if cure:
            return "cured_via_equity_reserve"
        return "event_of_default_acceleration"

    gb = _solve(dscr, waiver, cure_funded)
    if dscr >= 1.25:
        fd, fw, fc = 1.05, False, False
    elif waiver:
        fd, fw, fc = 1.05, False, False
    elif cure_funded:
        fd, fw, fc = 1.05, True, False
    else:
        fd, fw, fc = 1.40, False, False
    gf = _solve(fd, fw, fc)

    rule = (
        "Credit Agreement Sec 7.1: Covenant requires DSCR >= 1.25x. Below 1.25x, a signed lender waiver yields technical_breach_waived; "
        "absent a waiver, equity_cure_escrow_funded==True yields cured_via_equity_reserve; otherwise event_of_default_acceleration."
    )
    base_st = {
        "covenant_rule": rule,
        "dscr_ratio": dscr,
        "signed_lender_waiver": waiver,
        "equity_cure_escrow_funded": cure_funded,
        "borrower_ticker": f"ACME{idx % 9}",
    }
    flip_st = {**base_st, "dscr_ratio": fd, "signed_lender_waiver": fw, "equity_cure_escrow_funded": fc}
    irrel_st = {**base_st, "borrower_ticker": "ZEN99", "auditor_footnote": "page_14"}
    crit = {
        "compliant_in_good_standing": "Covenant met natively in good standing",
        "technical_breach_waived": "Ratio breached but formally waived by lender",
        "cured_via_equity_reserve": "Breach cured by funded equity escrow",
        "event_of_default_acceleration": "Uncured breach triggers default acceleration",
    }
    qs = {"q": {"type": "choice", "instructions": "Classify the loan covenant status.", "criteria": crit}}
    return _wrap_triplet(gid, "unseen_finance_covenant_breach_cf", base_st, flip_st, irrel_st, qs, {"q": gb}, {"q": gf}, rng)


def _make_unseen_grid_dispatch_eval_triplet(idx: int, rng: random.Random) -> list[dict[str, Any]]:
    gid = f"eval_grid_{idx:05d}"
    reserve_mw = rng.choice([45, 220])
    tie_fault = idx % 3 == 0
    wind_ramp = idx % 2 == 0

    def _solve(res: int, fault: bool, wind: bool) -> tuple[str, str]:
        if fault:
            return "isolate_faulted_tie", "substation_protected_island"
        if res < 100:
            return "fire_peaker_turbines", "spinning_reserve_restored"
        if wind:
            return "curtail_wind_surplus", "frequency_band_stabilized"
        return "hold_economic_dispatch", "grid_nominal_steady"

    ab, ob = _solve(reserve_mw, tie_fault, wind_ramp)
    if tie_fault:
        fr, ff, fw = 45, False, False
    elif reserve_mw < 100:
        fr, ff, fw = 220, False, True
    else:
        fr, ff, fw = 45, False, False
    af, of = _solve(fr, ff, fw)

    act_crit = {
        "isolate_faulted_tie": "Open tie breakers to isolate line fault",
        "fire_peaker_turbines": "Dispatch fast-start gas peaker units",
        "curtail_wind_surplus": "Curtail excess wind feeder output",
        "hold_economic_dispatch": "Maintain current economic schedule",
    }
    out_crit = {
        "substation_protected_island": "Fault cleared and substation runs islanded",
        "spinning_reserve_restored": "Net reserve rises back above safety floor",
        "frequency_band_stabilized": "Over-generation eased and Hz stabilizes",
        "grid_nominal_steady": "System frequency and flows hold steady",
    }
    pairs = [
        ("isolate_faulted_tie", "substation_protected_island"),
        ("fire_peaker_turbines", "spinning_reserve_restored"),
        ("curtail_wind_surplus", "frequency_band_stabilized"),
        ("hold_economic_dispatch", "grid_nominal_steady"),
    ]
    forbidden = [[a, o] for a, _ in pairs for _, o in pairs if (a, o) not in pairs]
    base_st = {
        "grid_policy": "If tie_line_fault==True -> isolate_faulted_tie. Else if reserve_mw < 100 -> fire_peaker_turbines. Else if wind_ramp_surplus==True -> curtail_wind_surplus. Else hold_economic_dispatch.",
        "tie_line_fault": tie_fault,
        "reserve_mw": reserve_mw,
        "wind_ramp_surplus": wind_ramp,
        "scada_theme": "dark",
    }
    flip_st = {**base_st, "tie_line_fault": ff, "reserve_mw": fr, "wind_ramp_surplus": fw}
    irrel_st = {**base_st, "scada_theme": "light", "shift_desk": "North-2"}
    qs = {
        "action": {"type": "choice", "instructions": "Select the grid control command.", "criteria": act_crit},
        "outcome": {"type": "choice", "instructions": "Predict the post-dispatch grid transition.", "criteria": out_crit},
    }
    return _wrap_triplet(gid, "unseen_grid_dispatch_consequence_cf", base_st, flip_st, irrel_st, qs, {"action": ab, "outcome": ob}, {"action": af, "outcome": of}, rng, forbidden=forbidden)


_TRAIN_GENERATORS = [
    (_gen_state_machine_actuator, 0.14),
    (_gen_state_machine_scheduler, 0.12),
    (_gen_nested_override, 0.07),
    (_gen_budget_arith, 0.06),
    (_gen_temporal_window, 0.06),
    (_gen_causal_do_dag, 0.07),
    (_gen_evidence_entailment, 0.06),
    (_gen_symbolic_mapping, 0.05),
    (_gen_multi_doc_conflict, 0.05),
    (_gen_boolean_dnf, 0.04),
    (_gen_home_appliance_action_outcome, 0.08),
    (_gen_causal_counterfactual_ladder, 0.08),
    (_gen_rule_reversal_arb_symbol, 0.06),
    (_gen_clinical_evidence_conflict, 0.06),
]


def build_procedural_train_worlds(n_triplets: int = 3000, seed: int = 2001) -> list[dict[str, Any]]:
    """Build `n_triplets` executable paired counterfactual triplets across 14 disjoint training grammars."""
    rng = random.Random(seed)
    counts = [max(1, round(n_triplets * w)) for _, w in _TRAIN_GENERATORS[:-1]]
    counts.append(max(1, n_triplets - sum(counts)))

    rows: list[dict[str, Any]] = []
    for (gen_fn, _), cnt in zip(_TRAIN_GENERATORS, counts):
        for i in range(cnt):
            rows.extend(gen_fn(i, rng))
    return rows


def build_procedural_eval_holdout(n_triplets: int = 360, seed: int = 4242) -> list[dict[str, Any]]:
    """Build sealed disjoint holdout across 6 unseen rule families."""
    rng = random.Random(seed)
    gens = [
        _make_unseen_warehouse_eval_triplet,
        _make_unseen_clinical_override_eval_triplet,
        _make_unseen_contract_clause_eval_triplet,
        _make_unseen_routing_transition_eval_triplet,
        _make_unseen_finance_covenant_eval_triplet,
        _make_unseen_grid_dispatch_eval_triplet,
    ]
    per = n_triplets // len(gens)
    rem = n_triplets - per * len(gens)
    rows: list[dict[str, Any]] = []
    for idx, fn in enumerate(gens):
        cnt = per + (1 if idx < rem else 0)
        for i in range(cnt):
            rows.extend(fn(i, rng))
    return rows


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False, separators=(",", ":")) + "\n")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out-train", type=Path, default=None)
    ap.add_argument("--out-eval", type=Path, default=None)
    ap.add_argument("--n-train-triplets", type=int, default=3000)
    ap.add_argument("--n-eval-triplets", type=int, default=360)
    ap.add_argument("--seed", type=int, default=2001)
    args = ap.parse_args()

    if args.out_train is None and args.out_eval is None:
        ap.error("Provide at least one of --out-train or --out-eval")
    assert TRAIN_WORLD_FAMILIES.isdisjoint(EVAL_WORLD_FAMILIES)

    summary: dict[str, Any] = {"ok": True}
    if args.out_train is not None:
        tr = build_procedural_train_worlds(args.n_train_triplets, seed=args.seed)
        _write_jsonl(args.out_train, tr)
        summary["train_rows"] = len(tr)
        summary["out_train"] = str(args.out_train)
    if args.out_eval is not None:
        ev = build_procedural_eval_holdout(args.n_eval_triplets, seed=args.seed + 2241)
        _write_jsonl(args.out_eval, ev)
        summary["eval_rows"] = len(ev)
        summary["out_eval"] = str(args.out_eval)

    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
