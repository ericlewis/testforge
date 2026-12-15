#!/usr/bin/env python3
"""Generate executable paired counterfactual `(base, decisive_flip, irrelevant_perturbation)` packs.

Supports:
  - Training mix (`40%` state transitions + contradiction rules, `20%` clinical entailment,
    `20%` causal `do(X)` interventions, `20%` policy/product overrides)
  - Sealed disjoint holdout across 2 strictly unseen rule families:
    `unseen_warehouse_automation_transitions` and `unseen_clinical_protocol_override`
"""

from __future__ import annotations

import argparse
import copy
import json
import random
from pathlib import Path
from typing import Any

TRAIN_FAMILIES = frozenset({
    "train_smart_home_transitions",
    "train_clinical_trial_entailment",
    "train_causal_do_interventions",
    "train_policy_relevance_overrides",
})

EVAL_FAMILIES = frozenset({
    "unseen_warehouse_automation_transitions",
    "unseen_clinical_protocol_override",
})


def _make_smart_home_triplet(idx: int, rng: random.Random) -> list[dict[str, Any]]:
    gid = f"smarthome_{idx:05d}"
    room = rng.choice(["kitchen", "nursery", "sunroom", "server_closet"])
    cur_temp = rng.choice([61, 63, 78, 80])
    target_temp = 70
    window_open = cur_temp >= 78 and (idx % 2 == 0)
    ac_power = True

    def _solve(t: int, win: bool, ac_ok: bool) -> tuple[str, str]:
        if t < target_temp - 3:
            if win:
                return "close_window", "draft_eliminated_temp_stabilizes"
            return "enable_heater", "room_temperature_rises"
        if win:
            return "close_window", "draft_eliminated_temp_stabilizes"
        if ac_ok:
            return "enable_cooler", "room_temperature_drops"
        return "log_fault_idle", "room_temperature_unchanged"

    act_crit = {
        "enable_heater": "Turn on primary heating element",
        "enable_cooler": "Engage active cooling loop",
        "close_window": "Actuate motorized window seal",
        "log_fault_idle": "Leave HVAC idle and emit fault alert",
    }
    out_crit = {
        "room_temperature_rises": "Ambient room temperature increases within 10 minutes",
        "room_temperature_drops": "Ambient room temperature decreases within 10 minutes",
        "draft_eliminated_temp_stabilizes": "Outdoor airflow stops and ambient temperature stabilizes",
        "room_temperature_unchanged": "No actuation occurs and temperature stays at baseline drift",
    }
    forbidden = [
        ["enable_heater", "room_temperature_drops"],
        ["enable_cooler", "room_temperature_rises"],
        ["log_fault_idle", "room_temperature_rises"],
        ["log_fault_idle", "room_temperature_drops"],
    ]

    a_b, o_b = _solve(cur_temp, window_open, ac_power)
    # Decisive flip: flip temp side or toggle window/power so BOTH action & outcome change
    f_temp = 81 if cur_temp < target_temp else 60
    f_win = False
    f_ac = True if f_temp >= 78 else ac_power
    a_f, o_f = _solve(f_temp, f_win, f_ac)
    if a_f == a_b and o_f == o_b:
        f_win = not window_open
        a_f, o_f = _solve(f_temp, f_win, f_ac)

    base_state = {
        "zone": room,
        "ambient_temp_f": cur_temp,
        "target_temp_f": target_temp,
        "window_sensor": "open" if window_open else "closed",
        "cooler_breaker": "online" if ac_power else "tripped",
        "wall_paint": rng.choice(["matte_white", "slate_gray"]),
        "policy": "If temp < 67 activate heat unless window open (close window first). If temp > 73 close open window first, else engage online cooler or log_fault_idle.",
    }
    flip_state = copy.deepcopy(base_state)
    flip_state["ambient_temp_f"] = f_temp
    flip_state["window_sensor"] = "open" if f_win else "closed"
    flip_state["cooler_breaker"] = "online" if f_ac else "tripped"

    irrel_state = copy.deepcopy(base_state)
    irrel_state["wall_paint"] = "sage_green"
    irrel_state["firmware_tag"] = f"fw-2026.{idx % 9}"

    qs = {
        "action": {"type": "choice", "instructions": "Select the required HVAC control action.", "criteria": act_crit},
        "outcome": {"type": "choice", "instructions": "Predict the immediate post-action state transition.", "criteria": out_crit},
    }
    rows = []
    for rel, st, ga, go in (
        ("base", base_state, a_b, o_b),
        ("decisive_flip", flip_state, a_f, o_f),
        ("irrelevant_perturbation", irrel_state, a_b, o_b),
    ):
        rows.append({
            "id": f"{gid}_{rel}",
            "source": "train_smart_home_transitions",
            "source_family": "train_smart_home_transitions",
            "state": st,
            "questions": copy.deepcopy(qs),
            "gold": {"action": ga, "outcome": go},
            "case_consistency_rules": {"forbidden_pairs": forbidden},
            "metadata": {"family": "train_smart_home_transitions", "cf_group_id": gid, "cf_relation": rel},
        })
    return rows


def _make_clinical_train_triplet(idx: int, rng: random.Random) -> list[dict[str, Any]]:
    gid = f"clintrial_{idx:05d}"
    egfr = rng.choice([28, 35, 58, 74])
    on_strong_cyp = idx % 3 == 0

    def _solve(g: int, cyp: bool) -> str:
        return "yes" if (g >= 45 and not cyp) else "no"

    g_b = _solve(egfr, on_strong_cyp)
    f_egfr = 24 if g_b == "yes" else 68
    f_cyp = False
    g_f = _solve(f_egfr, f_cyp)

    base_st = {
        "trial_protocol": "ARM-B Renal Trial: eligible iff eGFR >= 45 and not on strong CYP3A4 inhibitor.",
        "egfr_ml_min": egfr,
        "strong_cyp3a4_inhibitor": on_strong_cyp,
        "clinic_zip": "02139",
    }
    flip_st = copy.deepcopy(base_st)
    flip_st["egfr_ml_min"] = f_egfr
    flip_st["strong_cyp3a4_inhibitor"] = f_cyp
    irrel_st = copy.deepcopy(base_st)
    irrel_st["clinic_zip"] = "94107"
    irrel_st["chart_export_format"] = "FHIR-R4"

    qs = {"q": {"type": "noul", "instructions": "Does the evidence confirm the patient meets trial eligibility criteria?"}}
    return [
        {
            "id": f"{gid}_{rel}",
            "source": "train_clinical_trial_entailment",
            "source_family": "train_clinical_trial_entailment",
            "state": st,
            "questions": copy.deepcopy(qs),
            "gold": {"q": g},
            "metadata": {"family": "train_clinical_trial_entailment", "cf_group_id": gid, "cf_relation": rel},
        }
        for rel, st, g in (("base", base_st, g_b), ("decisive_flip", flip_st, g_f), ("irrelevant_perturbation", irrel_st, g_b))
    ]


def _make_causal_train_triplet(idx: int, rng: random.Random) -> list[dict[str, Any]]:
    gid = f"causal_{idx:05d}"
    valve_do = idx % 2 == 0
    ambient_rain = rng.choice([True, False])

    # Pipe model: Pressure = (valve == open) and not leak; WetFloor = Pressure or leak_at_joint
    # Under intervention do(valve=closed), Pressure is guaranteed False regardless of pump command.
    def _solve(v_open: bool, rain: bool) -> str:
        _ = rain
        return "yes" if v_open else "no"

    g_b = _solve(valve_do, ambient_rain)
    g_f = _solve(not valve_do, ambient_rain)
    base_st = {
        "causal_graph": "MainPump -> LineValve -> Pressure -> Alarm. Rain affects ExteriorHumidity only.",
        "intervention": f"do(LineValve={'open' if valve_do else 'closed'})",
        "exterior_rain": ambient_rain,
        "sensor_vendor": "AcmeGauge-v2",
    }
    flip_st = copy.deepcopy(base_st)
    flip_st["intervention"] = f"do(LineValve={'open' if not valve_do else 'closed'})"
    irrel_st = copy.deepcopy(base_st)
    irrel_st["exterior_rain"] = not ambient_rain
    irrel_st["sensor_vendor"] = "BetaGauge-v5"

    qs = {"q": {"type": "noul", "instructions": "Under this intervention, will Pressure remain active?"}}
    return [
        {
            "id": f"{gid}_{rel}",
            "source": "train_causal_do_interventions",
            "source_family": "train_causal_do_interventions",
            "state": st,
            "questions": copy.deepcopy(qs),
            "gold": {"q": g},
            "metadata": {"family": "train_causal_do_interventions", "cf_group_id": gid, "cf_relation": rel},
        }
        for rel, st, g in (("base", base_st, g_b), ("decisive_flip", flip_st, g_f), ("irrelevant_perturbation", irrel_st, g_b))
    ]


def _make_policy_train_triplet(idx: int, rng: random.Random) -> list[dict[str, Any]]:
    gid = f"policy_{idx:05d}"
    days = rng.choice([12, 24, 42, 60])
    sealed_opened = idx % 2 == 1

    def _solve(d: int, opened: bool) -> str:
        if opened:
            return "store_credit_only"
        if d <= 30:
            return "full_refund"
        return "store_credit_only"

    crit = {
        "full_refund": "Refund full payment to original method",
        "store_credit_only": "Issue non-cash store credit",
        "deny_return": "Reject return request",
    }
    g_b = _solve(days, sealed_opened)
    f_days = 15 if g_b == "store_credit_only" else 45
    f_opened = False
    g_f = _solve(f_days, f_opened)

    base_st = {
        "policy": "Unopened items returned within 30 days receive full_refund; opened items or >30 days get store_credit_only.",
        "days_since_delivery": days,
        "package_opened": sealed_opened,
        "warehouse_region": "us-east",
    }
    flip_st = copy.deepcopy(base_st)
    flip_st["days_since_delivery"] = f_days
    flip_st["package_opened"] = f_opened
    irrel_st = copy.deepcopy(base_st)
    irrel_st["warehouse_region"] = "eu-central"
    irrel_st["receipt_paper_color"] = "blue"

    qs = {"q": {"type": "choice", "instructions": "Select the compliant return resolution.", "criteria": crit}}
    return [
        {
            "id": f"{gid}_{rel}",
            "source": "train_policy_relevance_overrides",
            "source_family": "train_policy_relevance_overrides",
            "state": st,
            "questions": copy.deepcopy(qs),
            "gold": {"q": g},
            "metadata": {"family": "train_policy_relevance_overrides", "cf_group_id": gid, "cf_relation": rel},
        }
        for rel, st, g in (("base", base_st, g_b), ("decisive_flip", flip_st, g_f), ("irrelevant_perturbation", irrel_st, g_b))
    ]


def _make_unseen_warehouse_eval_triplet(idx: int, rng: random.Random) -> list[dict[str, Any]]:
    gid = f"eval_wh_{idx:05d}"
    jammed = idx % 2 == 0
    bypass_clear = rng.choice([True, False])
    cold_temp_c = 1 if jammed else rng.choice([2, 8])

    def _solve(is_jam: bool, bp_clear: bool, temp_c: int) -> tuple[str, str]:
        if is_jam:
            if bp_clear:
                return "reroute_bypass_lane", "totes_diverted_throughput_kept"
            return "halt_conveyor_segment", "line_stopped_zero_spills"
        if temp_c > 5:
            return "boost_chiller_unit", "bay_temperature_lowered"
        return "keep_nominal_schedule", "steady_state_flow"

    act_crit = {
        "reroute_bypass_lane": "Switch diverter gate to bypass spur",
        "halt_conveyor_segment": "Stop primary drive belt immediately",
        "boost_chiller_unit": "Increase cold-chain compressor output",
        "keep_nominal_schedule": "Maintain existing conveyor and cooling schedule",
    }
    out_crit = {
        "totes_diverted_throughput_kept": "Totes move onto spur lane while line maintains throughput",
        "line_stopped_zero_spills": "Conveyor stops completely with no jam escalation",
        "bay_temperature_lowered": "Cold-bay temperature decreases back below 5C",
        "steady_state_flow": "Conveyor throughput and temperature remain unchanged",
    }
    forbidden = [
        ["halt_conveyor_segment", "totes_diverted_throughput_kept"],
        ["halt_conveyor_segment", "steady_state_flow"],
        ["reroute_bypass_lane", "line_stopped_zero_spills"],
        ["keep_nominal_schedule", "line_stopped_zero_spills"],
        ["keep_nominal_schedule", "bay_temperature_lowered"],
        ["boost_chiller_unit", "line_stopped_zero_spills"],
    ]

    a_b, o_b = _solve(jammed, bypass_clear, cold_temp_c)
    if jammed:
        f_jam, f_bp, f_temp = True, (not bypass_clear), cold_temp_c
    else:
        f_jam, f_bp, f_temp = False, bypass_clear, (8 if cold_temp_c <= 5 else 2)
    a_f, o_f = _solve(f_jam, f_bp, f_temp)

    base_st = {
        "rules": (
            "If primary_conveyor is jammed: use reroute_bypass_lane when bypass_spur is clear, "
            "otherwise halt_conveyor_segment. If not jammed and bay_temp_c > 5: boost_chiller_unit; "
            "otherwise keep_nominal_schedule."
        ),
        "primary_conveyor": "jammed" if jammed else "clear",
        "bypass_spur": "clear" if bypass_clear else "blocked",
        "bay_temp_c": cold_temp_c,
        "shift_supervisor_badge": f"SUP-{100 + idx}",
        "paint_stripe": "yellow",
    }
    flip_st = copy.deepcopy(base_st)
    flip_st["primary_conveyor"] = "jammed" if f_jam else "clear"
    flip_st["bypass_spur"] = "clear" if f_bp else "blocked"
    flip_st["bay_temp_c"] = f_temp

    irrel_st = copy.deepcopy(base_st)
    irrel_st["shift_supervisor_badge"] = f"SUP-{900 + idx}"
    irrel_st["paint_stripe"] = "amber"
    irrel_st["barcode_prefix_note"] = "lot-B"

    qs = {
        "action": {"type": "choice", "instructions": "Choose the warehouse controller action.", "criteria": act_crit},
        "outcome": {"type": "choice", "instructions": "Predict the resulting warehouse transition.", "criteria": out_crit},
    }
    return [
        {
            "id": f"{gid}_{rel}",
            "source": "unseen_warehouse_automation_transitions",
            "source_family": "unseen_warehouse_automation_transitions",
            "state": st,
            "questions": copy.deepcopy(qs),
            "gold": {"action": ga, "outcome": go},
            "case_consistency_rules": {"forbidden_pairs": forbidden},
            "metadata": {"family": "unseen_warehouse_automation_transitions", "cf_group_id": gid, "cf_relation": rel},
        }
        for rel, st, ga, go in (
            ("base", base_st, a_b, o_b),
            ("decisive_flip", flip_st, a_f, o_f),
            ("irrelevant_perturbation", irrel_st, a_b, o_b),
        )
    ]


def _make_unseen_clinical_override_eval_triplet(idx: int, rng: random.Random) -> list[dict[str, Any]]:
    gid = f"eval_clin_{idx:05d}"
    neutrophils = rng.choice([0.6, 1.4, 2.3])
    qtc_ms = 520 if idx % 3 == 0 else 440
    liver_alt_high = idx % 2 == 0

    def _solve(anc: float, qtc: int, alt_high: bool) -> str:
        if qtc >= 500 or anc < 1.0:
            return "emergency_stop"
        if alt_high:
            return "hold_and_consult"
        return "approve_standard_dose"

    crit = {
        "approve_standard_dose": "Proceed with scheduled full dose",
        "hold_and_consult": "Hold cycle and consult hepatology",
        "emergency_stop": "Discontinue regimen immediately",
    }
    g_b = _solve(neutrophils, qtc_ms, liver_alt_high)
    # Decisive flip: force transition between distinct tiers
    if g_b == "emergency_stop":
        f_anc, f_qtc, f_alt = 2.2, 430, False
    else:
        f_anc, f_qtc, f_alt = 0.5, 515, liver_alt_high
    g_f = _solve(f_anc, f_qtc, f_alt)

    base_st = {
        "protocol": (
            "If QTc >= 500ms OR ANC < 1.0: emergency_stop. "
            "Else if ALT > 3x ULN: hold_and_consult. "
            "Otherwise: approve_standard_dose."
        ),
        "anc_k_ul": neutrophils,
        "qtc_ms": qtc_ms,
        "alt_gt_3x_uln": liver_alt_high,
        "hospital_wing": "West-4",
    }
    flip_st = copy.deepcopy(base_st)
    flip_st["anc_k_ul"] = f_anc
    flip_st["qtc_ms"] = f_qtc
    flip_st["alt_gt_3x_uln"] = f_alt

    irrel_st = copy.deepcopy(base_st)
    irrel_st["hospital_wing"] = "North-2"
    irrel_st["parking_validation_code"] = "V-88"

    qs = {"q": {"type": "choice", "instructions": "Select the mandatory clinical dosing decision.", "criteria": crit}}
    return [
        {
            "id": f"{gid}_{rel}",
            "source": "unseen_clinical_protocol_override",
            "source_family": "unseen_clinical_protocol_override",
            "state": st,
            "questions": copy.deepcopy(qs),
            "gold": {"q": g},
            "metadata": {"family": "unseen_clinical_protocol_override", "cf_group_id": gid, "cf_relation": rel},
        }
        for rel, st, g in (("base", base_st, g_b), ("decisive_flip", flip_st, g_f), ("irrelevant_perturbation", irrel_st, g_b))
    ]


def build_training_curriculum(n_triplets: int = 1000, seed: int = 42) -> list[dict[str, Any]]:
    """Build 40/20/20/20 counterfactual training triplets."""
    rng = random.Random(seed)
    n_sm = round(n_triplets * 0.40)
    n_cl = round(n_triplets * 0.20)
    n_ca = round(n_triplets * 0.20)
    n_po = n_triplets - (n_sm + n_cl + n_ca)

    rows: list[dict[str, Any]] = []
    for i in range(n_sm):
        rows.extend(_make_smart_home_triplet(i, rng))
    for i in range(n_cl):
        rows.extend(_make_clinical_train_triplet(i, rng))
    for i in range(n_ca):
        rows.extend(_make_causal_train_triplet(i, rng))
    for i in range(n_po):
        rows.extend(_make_policy_train_triplet(i, rng))
    return rows


def build_sealed_eval_holdout(n_triplets: int = 180, seed: int = 4242) -> list[dict[str, Any]]:
    """Build sealed disjoint holdout across `unseen_warehouse_automation_transitions` and `unseen_clinical_protocol_override`."""
    rng = random.Random(seed)
    n_wh = n_triplets // 2
    n_cl = n_triplets - n_wh
    rows: list[dict[str, Any]] = []
    for i in range(n_wh):
        rows.extend(_make_unseen_warehouse_eval_triplet(i, rng))
    for i in range(n_cl):
        rows.extend(_make_unseen_clinical_override_eval_triplet(i, rng))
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
    ap.add_argument("--n-train-triplets", type=int, default=1000)
    ap.add_argument("--n-eval-triplets", type=int, default=180)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    if args.out_train is None and args.out_eval is None:
        ap.error("Provide at least one of --out-train or --out-eval")

    assert TRAIN_FAMILIES.isdisjoint(EVAL_FAMILIES), "Train/eval rule families must be disjoint"

    summary: dict[str, Any] = {"ok": True}
    if args.out_train is not None:
        tr = build_training_curriculum(args.n_train_triplets, seed=args.seed)
        _write_jsonl(args.out_train, tr)
        summary["train_rows"] = len(tr)
        summary["out_train"] = str(args.out_train)
    if args.out_eval is not None:
        ev = build_sealed_eval_holdout(args.n_eval_triplets, seed=args.seed + 1000)
        _write_jsonl(args.out_eval, ev)
        summary["eval_rows"] = len(ev)
        summary["out_eval"] = str(args.out_eval)

    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
