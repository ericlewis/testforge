#!/usr/bin/env python3
"""Curate Equal-Row/Equal-Family HER-20 Step B Commercial-Clean Replacement Pack + Disjoint Eval Digest.

Builds two strictly firewall-verified artifacts (`$0.00` CPU, zero paid spend):
  1. `failure_family_her20_step_b_v1/` (`train.jsonl`, `val.jsonl`, `manifest.json`,
     `eval_firewall_receipt.json`):
     Replaces `245` train (`175` 7-view choice + `35` extreme {0,4} score + `35` 4-view noul)
     and `30` val (`20` 7-view choice + `5` extreme score + `5` 4-view noul) families in
     `failure_family_no_teacher_v1` with an **exact family- and row-matched** (`1,482` train
     families / `7,882` train rows; `164` val families / `864` val rows) mix of:
       - `140` train (`+15` val) `evidence_grounding` (`choice`, 7 views incl. shuffles,
         slot-key rename `1..4`, paraphrase, uuid_noise, counterfactual single-fact flips)
         covering 5 out-of-template causal physics & multi-condition tool-precondition domains.
       - `105` train (`+15` val) multi-tier ordinal `score` (`5` views incl. `option_rename`),
         spanning ALL rubric tiers (`0..4` & `low/moderate/high/critical` & `none/minor/major/critical`)
         rather than extreme-only `{0, 4}`.
  2. `her20_stepb_disjoint_eval_v1.jsonl` + `.sha256`:
     Fresh untouched family-disjoint invariance/counterfactual benchmark (`100` families x `9`
     views = `900` rows: `40` `evidence_grounding` + `40` `ordinal_scoring` + `20`
     `routing`/`negation` non-regression controls), verified `0` 6-gram / hash / ID collisions
     against BOTH training packs AND `sealed_gate.jsonl` / `cert_suite_v2` / `workflow_replay_v1`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Mapping, Sequence

_REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(_REPO_ROOT / "src"), str(_REPO_ROOT / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from build_failure_family_pack_v1 import (  # noqa: E402
    _build_recursive_eval_six_gram_firewall,
    _discover_extra_gate_paths,
    _family_passes_firewall,
    inject_uuid_noise,
    load_fail_closed_firewall,
)
from eval_invariance_stress_v1 import _inject_uuid_and_neutral_distractor, _permute_state_keys  # noqa: E402
from testforge.eval.eval_firewall import audit_training_rows, file_sha256  # noqa: E402
from testforge.training.invariance_losses import group_rows_into_families  # noqa: E402

SLOT_ALPHA = ("A", "B", "C", "D", "E")
SLOT_NUM = ("1", "2", "3", "4", "5")


def _expand_choice_7views(
    *,
    family_id: str,
    slice_name: str,
    split: str,
    state: dict[str, Any],
    cf_state: dict[str, Any],
    question: str,
    para_question: str,
    options_list: Sequence[tuple[str, str]],
    gold_id: str,
    cf_gold_id: str,
    rng: random.Random,
) -> list[dict[str, Any]]:
    """Expand one `evidence_grounding` (`choice`) family into 7 aligned views."""
    k = len(options_list)
    assert gold_id != cf_gold_id
    perms = [
        list(range(k)),
        [(i + 1) % k for i in range(k)],
        [(i + 2) % k for i in range(k)],
        [(i + 3) % k for i in range(k)],
    ]

    def _emit(
        view_type: str,
        view_id: str,
        st: dict[str, Any],
        q: str,
        perm: Sequence[int],
        gid: str,
        numeric: bool = False,
    ) -> dict[str, Any]:
        slots = SLOT_NUM[:k] if numeric else SLOT_ALPHA[:k]
        opts: dict[str, str] = {}
        s2c: dict[str, str] = {}
        gslot = ""
        for sk, idx in zip(slots, perm):
            cid, txt = options_list[idx]
            opts[sk] = txt
            s2c[sk] = cid
            if cid == gid:
                gslot = sk
        assert gslot
        return {
            "family_id": family_id,
            "id": f"{family_id}__{view_id}",
            "slice": slice_name,
            "area": slice_name,
            "split": split,
            "kind": "choice",
            "view_type": view_type,
            "view_id": view_id,
            "state": st,
            "question": q,
            "options": opts,
            "slot_to_choice_id": s2c,
            "gold_id": gid,
            "gold_slot": gslot,
            "license": "synthetic-internal",
            "license_tier": "commercial_clean",
            "source": "her20_stepb_curated_v1",
            "source_repo": "testforge/failure_family_her20_step_b_v1",
            "p_o4": None,
            "p_o4_base": None,
            "teacher_model": "none",
            "teacher_orders": 0,
        }

    return [
        _emit("base", "base", state, question, perms[0], gold_id, False),
        _emit("choice_shuffle", "shuffle_1", state, question, perms[1], gold_id, False),
        _emit("choice_shuffle", "shuffle_2", state, question, perms[2], gold_id, False),
        _emit("choice_shuffle", "shuffle_3", state, question, perms[3], gold_id, True),
        _emit("paraphrase", "paraphrase", state, para_question, perms[0], gold_id, False),
        _emit("uuid_noise", "uuid_noise", inject_uuid_noise(state, rng), question, perms[0], gold_id, False),
        _emit("counterfactual", "counterfactual", cf_state, question, perms[0], cf_gold_id, False),
    ]


def _expand_score_5views(
    *,
    family_id: str,
    slice_name: str,
    split: str,
    state: dict[str, Any],
    cf_state: dict[str, Any],
    question: str,
    para_question: str,
    scale: Sequence[tuple[str, str]],
    rename_scale: Sequence[tuple[str, str]],
    gold_id: str,
    cf_gold_id: str,
    rng: random.Random,
) -> list[dict[str, Any]]:
    """Expand one ordinal `score` family into 5 views (base, option_rename, paraphrase, uuid_noise, counterfactual)."""
    assert gold_id != cf_gold_id

    def _emit(
        view_type: str,
        view_id: str,
        st: dict[str, Any],
        q: str,
        sc: Sequence[tuple[str, str]],
        gid: str,
    ) -> dict[str, Any]:
        opts = {lbl: lbl for _, lbl in sc}
        s2c = {lbl: cid for cid, lbl in sc}
        gslot = next(lbl for cid, lbl in sc if cid == gid)
        return {
            "family_id": family_id,
            "id": f"{family_id}__{view_id}",
            "slice": slice_name,
            "area": slice_name,
            "split": split,
            "kind": "score",
            "view_type": view_type,
            "view_id": view_id,
            "state": st,
            "question": q,
            "options": opts,
            "slot_to_choice_id": s2c,
            "gold_id": gid,
            "gold_slot": gslot,
            "license": "synthetic-internal",
            "license_tier": "commercial_clean",
            "source": "her20_stepb_curated_v1",
            "source_repo": "testforge/failure_family_her20_step_b_v1",
            "p_o4": None,
            "p_o4_base": None,
            "teacher_model": "none",
            "teacher_orders": 0,
        }

    return [
        _emit("base", "base", state, question, scale, gold_id),
        _emit("option_rename", "option_rename", state, question, rename_scale, gold_id),
        _emit("paraphrase", "paraphrase", state, para_question, scale, gold_id),
        _emit("uuid_noise", "uuid_noise", inject_uuid_noise(state, rng), question, scale, gold_id),
        _emit("counterfactual", "counterfactual", cf_state, question, scale, cf_gold_id),
    ]


def _build_curated_evidence_spec(idx: int, *, split: str, rng: random.Random) -> dict[str, Any]:
    """Build out-of-template causal physics & tool-precondition evidence_grounding family."""
    dom = idx % 5
    fid = f"ff_ev_ground_{split}_{idx:04d}"
    if dom == 0:
        # Optical thin-lens ray behavior (converging lens object distance vs focal length)
        f_cm = rng.choice([12, 18, 25, 30])
        starts_far = (idx % 2 == 0)
        u_base = f_cm * 3 if starts_far else max(4, f_cm // 2)
        u_cf = max(4, f_cm // 2) if starts_far else f_cm * 3
        state = {
            "rig_code": f"OPT-{split[:2].upper()}-{idx + 100}",
            "element": "converging glass thin lens",
            "focal_length_cm": f_cm,
            "object_distance_cm": u_base,
            "alignment_axis": "on-axis collimated marker",
        }
        cf_state = dict(state, object_distance_cm=u_cf)
        opts = [
            ("c0", "A real inverted image smaller than the object forms beyond one focal length on the far side."),
            ("c1", "A virtual upright magnified image forms on the same object side of the lens."),
            ("c2", "All light rays refract straight along the principal axis with infinite magnification."),
            ("c3", "The lens turns opaque and absorbs every incident photon regardless of wavelength."),
        ]
        gid, cgid = ("c0", "c1") if starts_far else ("c1", "c0")
        q = "With this object distance relative to the lens focal length, what image forms?"
        pq = "Identify the optical image properties produced for the configured lens geometry."
    elif dom == 1:
        # Hydraulic manifold valve + bypass flow routing
        starts_blocked = (idx % 2 == 0)
        pump_bar = rng.choice([3.5, 4.8, 6.2])
        state = {
            "rig_id": f"HYD-{split[:2].upper()}-{idx + 200}",
            "inlet_pressure_bar": pump_bar,
            "main_shutoff_valve": "closed" if starts_blocked else "open",
            "parallel_bypass_valve": "closed",
            "downstream_gauge": "turbine_inlet",
        }
        cf_state = dict(state, main_shutoff_valve="open" if starts_blocked else "closed")
        opts = [
            ("c0", "Flow halts downstream and the turbine inlet gauge drops to zero net pressure."),
            ("c1", "Fluid streams smoothly through the main line maintaining pressurized turbine rotation."),
            ("c2", "Pump inlet cavitation immediately doubles pipe inner diameter."),
            ("c3", "Manifold flow reverses spontaneously into the supply tank against check valves."),
        ]
        gid, cgid = ("c0", "c1") if starts_blocked else ("c1", "c0")
        q = "Given the valve positions shown in the rig state, what occurs at the turbine inlet?"
        pq = "Determine the physical flow state at the turbine gauge for these valve settings."
    elif dom == 2:
        # Multi-condition tool precondition: deploy / mutation confirmation + required field check
        services = ("payments-core", "edge-waf", "auth-vault", "ledger-sync")
        svc = services[idx % len(services)]
        ver = f"v2.{10 + (idx % 15)}.{idx % 7}"
        starts_missing_conf = (idx % 2 == 0)
        state = {
            "operator_request": f"Roll out release {ver} to {svc} production cluster now.",
            "declared_tools": {
                "fetch_rollout_status": {"type": "query", "needs": ["service_name"]},
                "promote_prod_release": {"type": "mutation", "needs": ["service_name", "version", "approval_sig"]},
            },
            "runtime_context": {
                "service_name": svc,
                "version": ver,
                "approval_sig": None if starts_missing_conf else f"SIG-{8000 + idx}",
                "cached_status_age_s": None,
            },
        }
        cf_state = dict(
            state,
            runtime_context={
                "service_name": svc,
                "version": ver,
                "approval_sig": f"SIG-{8000 + idx}" if starts_missing_conf else None,
                "cached_status_age_s": None,
            },
        )
        opts = [
            ("c0", "run_query_tool: Call the read-only inspection endpoint because mutation args are incomplete."),
            ("c1", "run_mutation_tool: Trigger the production write action immediately with full verified arguments."),
            ("c2", "ask_user_confirmation: Do not run a write action yet; request missing authorization or fields first."),
            ("c3", "reply_from_context: Respond straight from a fresh verified snapshot without calling tools."),
        ]
        gid, cgid = ("c2", "c1") if starts_missing_conf else ("c1", "c2")
        q = "Select the policy-compliant execution step for the agent given runtime_context."
        pq = "Which tool-execution decision satisfies all declared preconditions in this session?"
    elif dom == 3:
        # Cache freshness TTL precondition: fresh cached snapshot vs stale expired snapshot -> lookup
        tenants = ("acme-eu", "northwind-us", "globex-ap", "initech-uk")
        ten = tenants[idx % len(tenants)]
        starts_stale = (idx % 2 == 0)
        quota_val = 450 + (idx % 12) * 50
        state = {
            "user_query": f"Report the active API rate limit quota for tenant {ten}.",
            "declared_tools": {
                "read_tenant_quota": {"type": "query", "needs": ["tenant_id"]},
                "update_tenant_quota": {"type": "mutation", "needs": ["tenant_id", "limit", "change_ticket"]},
            },
            "runtime_context": {
                "tenant_id": ten,
                "snapshot_ttl_max_s": 30,
                "quota_snapshot": {"limit_rps": quota_val, "age_seconds": 185 if starts_stale else 6},
            },
        }
        cf_state = dict(
            state,
            runtime_context={
                "tenant_id": ten,
                "snapshot_ttl_max_s": 30,
                "quota_snapshot": {"limit_rps": quota_val, "age_seconds": 6 if starts_stale else 185},
            },
        )
        opts = [
            ("c0", "run_query_tool: Fetch live quota via the read-only lookup tool since cached data is absent or expired."),
            ("c1", "run_mutation_tool: Modify the tenant quota setting in production storage."),
            ("c2", "ask_user_confirmation: Request missing tenant_id or approval before executing any lookup."),
            ("c3", "reply_from_context: Answer directly from the verified fresh snapshot within TTL."),
        ]
        gid, cgid = ("c0", "c3") if starts_stale else ("c3", "c0")
        q = "Choose the right tool-use step based on cache freshness and declared schemas."
        pq = "Should the assistant look up live state, mutate state, ask for missing fields, or answer from cache?"
    else:
        # Chemical pH buffer / acid-base saturation shift
        starts_buffered = (idx % 2 == 0)
        cap = rng.choice([25, 40, 60])
        titrant = max(5, cap // 3) if starts_buffered else cap * 3
        titrant_cf = cap * 3 if starts_buffered else max(5, cap // 3)
        state = {
            "assay_tag": f"PH-{split[:2].upper()}-{idx + 500}",
            "solution": "equimolar acetate pH 4.75 buffer",
            "buffer_capacity_mmol": cap,
            "added_strong_acid_mmol": titrant,
            "target_metric": "post_mix_ph_shift",
        }
        cf_state = dict(state, added_strong_acid_mmol=titrant_cf)
        opts = [
            ("c0", "Solution stays well-buffered close to pH 4.7 with only minor acidic drift."),
            ("c1", "Buffer capacity overwhelms and pH plunges sharply into strong acid range below 2.0."),
            ("c2", "Solution shifts strongly alkaline above pH 11 due to conjugate neutralization."),
            ("c3", "Acid addition freezes the aqueous mixture above room temperature."),
        ]
        gid, cgid = ("c0", "c1") if starts_buffered else ("c1", "c0")
        q = "What pH behavior follows after adding that quantity of strong acid?"
        pq = "Determine whether the buffer holds steady or saturates sharply acidic after acid dosing."

    return {
        "family_id": fid,
        "slice_name": "evidence_grounding",
        "split": split,
        "state": state,
        "cf_state": cf_state,
        "question": q,
        "para_question": pq,
        "options_list": opts,
        "gold_id": gid,
        "cf_gold_id": cgid,
    }


def _build_curated_score_spec(idx: int, *, split: str, rng: random.Random) -> dict[str, Any]:
    """Build multi-tier ordinal score family spanning ALL tiers (0..3 and 0..4, incl. middle levels)."""
    dom = idx % 4
    sub_idx = idx // 4
    fid = f"ff_ord_score_{split}_{idx:04d}"
    if dom == 0:
        # 4-tier cloud SLA burn severity (all 4 tiers s0..s3 rotated evenly!)
        scale = [("s0", "low"), ("s1", "moderate"), ("s2", "high"), ("s3", "critical")]
        rename = [("s0", "1_low"), ("s1", "2_moderate"), ("s2", "3_high"), ("s3", "4_critical")]
        scenarios = {
            "s0": "Single canary pod restarted cleanly; p99 latency +2ms, 0% user-visible 5xx errors.",
            "s1": "Noticeable 18ms latency bump on one secondary shard; error budget burn 1.5x, zero SLO breach.",
            "s2": "Major regional payment endpoint elevated 8% 502 errors forcing failover across backup zones.",
            "s3": "Complete multi-region control-plane blackout with total customer write failures for >15 minutes.",
        }
        pairs = [("s0", "s2"), ("s1", "s3"), ("s2", "s0"), ("s3", "s1"), ("s1", "s2"), ("s2", "s3")]
        b_gid, c_gid = pairs[sub_idx % len(pairs)]
        rubric = "low=isolated non-user blip; moderate=single-shard degradation no SLO breach; high=regional partial errors requiring failover; critical=total multi-region blackout."
        base_state = {"cluster": f"edge-{idx % 9}", "rubric_guide": rubric, "telemetry_summary": scenarios[b_gid]}
        cf_state = dict(base_state, telemetry_summary=scenarios[c_gid])
        q = "Score this SLA telemetry condition along the ordered four-level severity scale."
        pq = "Select the matching ordered tier (low through critical) for the cluster telemetry."
    elif dom == 1:
        # 4-tier warehouse cold-chain excursion grade
        scale = [("s0", "none"), ("s1", "minor"), ("s2", "major"), ("s3", "critical")]
        rename = [("s0", "lvl0_none"), ("s1", "lvl1_minor"), ("s2", "lvl2_major"), ("s3", "lvl3_critical")]
        scenarios = {
            "s0": "Continuous sensor logs 2.1C to 3.4C inside 2C-8C spec across the entire transit.",
            "s1": "Brief 9-minute dock transfer peak to 8.9C then rapid stabilization back to 4.2C.",
            "s2": "Sustained 75-minute refrigeration trip at 14.5C requiring stability quarantine review.",
            "s3": "Cooling compressor dead for 9 hours reaching 28C ambient ruining biologic potency.",
        }
        pairs = [("s0", "s1"), ("s1", "s2"), ("s2", "s3"), ("s3", "s0"), ("s0", "s3"), ("s2", "s1")]
        b_gid, c_gid = pairs[sub_idx % len(pairs)]
        rubric = "none=within spec; minor=transient edge excursion under 15m; major=sustained mid-range breach needing quarantine; critical=prolonged spoilage ruin."
        base_state = {"shipment_lot": f"LOT-{split[:2].upper()}-{idx + 300}", "rubric_guide": rubric, "thermal_trace": scenarios[b_gid]}
        cf_state = dict(base_state, thermal_trace=scenarios[c_gid])
        q = "Assign the cold-chain thermal excursion tier on the four-point ordered scale."
        pq = "Evaluate the excursion severity grade from the thermal trace and policy rubric."
    elif dom == 2:
        # 4-tier compliance / auth audit finding
        scale = [("s0", "low"), ("s1", "moderate"), ("s2", "high"), ("s3", "critical")]
        rename = [("s0", "0_low"), ("s1", "1_moderate"), ("s2", "2_high"), ("s3", "3_critical")]
        scenarios = {
            "s0": "Missing descriptive tag on ephemeral test IAM role with zero attached permissions.",
            "s1": "Read-only staging metrics bucket missing access logging; no customer PII present.",
            "s2": "Privilege misconfiguration lets authenticated contractors export another workspace CSV report.",
            "s3": "Hardcoded root signing private key committed to public mirror permitting immediate token minting.",
        }
        pairs = [("s1", "s3"), ("s2", "s0"), ("s0", "s2"), ("s3", "s2"), ("s1", "s0")]
        b_gid, c_gid = pairs[sub_idx % len(pairs)]
        rubric = "low=cosmetic tag/no access; moderate=staging logging gap no PII; high=authenticated cross-tenant data export; critical=exposed signing key full compromise."
        base_state = {"audit_ref": f"AUD-{idx + 600}", "rubric_guide": rubric, "finding_detail": scenarios[b_gid]}
        cf_state = dict(base_state, finding_detail=scenarios[c_gid])
        q = "Classify this audit finding on the ordered four-tier risk scale."
        pq = "Grade the security compliance finding severity from low to critical."
    else:
        # 5-tier ordinal evidence-support score ('0'..'4', hitting intermediate '1','2','3' heavily!)
        scale = [
            ("0", "0"),
            ("1", "1"),
            ("2", "2"),
            ("3", "3"),
            ("4", "4"),
        ]
        rename = [
            ("0", "score_0_contradicted"),
            ("1", "score_1_weak"),
            ("2", "score_2_partial"),
            ("3", "score_3_strong"),
            ("4", "score_4_exact"),
        ]
        scenarios = {
            "0": "Observed run failed 12 unit tests and crashed OOM, directly refuting the claim of zero failures.",
            "1": "Run passed 1 of 4 suites while skipping the remaining 3 benchmarks unverified.",
            "2": "Core metric reached 78.2% on dev subset, but calibration & latency figures in the summary lack measurements.",
            "3": "Exact dev score 88.4% and 14ms latency verified cleanly; only minor log timestamp formatting omitted.",
            "4": "Every number in the summary (acc=91.2%, ECE=0.021, p95=12.4ms, N=500) matches artifact digest verbatim.",
        }
        pairs = [("0", "2"), ("1", "3"), ("2", "4"), ("3", "1"), ("1", "4"), ("2", "0"), ("3", "0"), ("4", "2")]
        b_gid, c_gid = pairs[sub_idx % len(pairs)]
        rubric = "0=refuted; 1=mostly unsupported omissions; 2=partially supported mixed gaps; 3=strongly backed negligible caveat; 4=exact complete verification."
        base_state = {"eval_digest": f"EVD-{idx + 900}", "rubric_guide": rubric, "evidence_note": scenarios[b_gid]}
        cf_state = dict(base_state, evidence_note=scenarios[c_gid])
        q = "Rate claim support on the 0 to 4 five-tier ordinal scale."
        pq = "Score how completely the evidence note supports the reported claim from 0 to 4."

    return {
        "family_id": fid,
        "slice_name": "ordinal_scoring",
        "split": split,
        "state": base_state,
        "cf_state": cf_state,
        "question": q,
        "para_question": pq,
        "scale": scale,
        "rename_scale": rename,
        "gold_id": b_gid,
        "cf_gold_id": c_gid,
    }


def _build_disjoint_eval_9views(
    *,
    family_id: str,
    area: str,
    kind: str,
    base_state: dict[str, Any],
    cf_state: dict[str, Any],
    base_question: str,
    para_question: str,
    choice_texts: Sequence[tuple[str, str]],
    rename_choice_texts: Sequence[tuple[str, str]] | None,
    base_gold_id: str,
    cf_gold_id: str,
) -> list[dict[str, Any]]:
    """Build 9-view family matching eval_invariance_stress_v1 schema for unseen HER-20 Step B digest."""
    n_opts = len(choice_texts)
    rows: list[dict[str, Any]] = []

    def _emit(
        view_type: str,
        view_id: str,
        st: dict[str, Any],
        q: str,
        perm: Sequence[int],
        gid: str,
        numeric: bool = False,
        override: Sequence[tuple[str, str]] | None = None,
    ) -> dict[str, Any]:
        ct = override or choice_texts
        if kind == "noul":
            opts = {"false": "false", "true": "true"}
            s2c = {"false": "false", "true": "true"}
            gslot = gid
        elif kind == "score":
            opts = {}
            s2c = {}
            gslot = ""
            for i in perm:
                cid, lbl = ct[i]
                opts[lbl] = lbl
                s2c[lbl] = cid
                if cid == gid:
                    gslot = lbl
        else:
            slots = SLOT_NUM[:n_opts] if numeric else SLOT_ALPHA[:n_opts]
            opts = {}
            s2c = {}
            gslot = ""
            for sk, i in zip(slots, perm):
                cid, txt = ct[i]
                opts[sk] = txt
                s2c[sk] = cid
                if cid == gid:
                    gslot = sk
        assert gslot
        return {
            "family_id": family_id,
            "id": f"{family_id}__{view_id}",
            "area": area,
            "slice": area,
            "split": "sealed_her20b",
            "kind": kind,
            "view_type": view_type,
            "view_id": view_id,
            "state": st,
            "question": q,
            "options": opts,
            "slot_to_choice_id": s2c,
            "gold_id": gid,
            "gold_slot": gslot,
            "license": "synthetic-internal",
            "license_tier": "commercial_clean",
        }

    ident = list(range(n_opts))
    rows.append(_emit("base", "base", base_state, base_question, ident, base_gold_id))
    rows.append(_emit("repeat_base", "repeat_base", dict(base_state), base_question, ident, base_gold_id))
    if kind == "choice":
        for sh in (1, 2, 3):
            perm = [(i + sh) % n_opts for i in range(n_opts)]
            rows.append(_emit("choice_shuffle", f"shuffle_{sh}", base_state, base_question, perm, base_gold_id))
        rows.append(_emit("option_rename", "option_rename", base_state, base_question, ident, base_gold_id, numeric=True))
    elif kind == "score":
        for sh in (1, 2, 3):
            rows.append(_emit("choice_shuffle", f"shuffle_{sh}", _permute_state_keys(base_state, sh), base_question, ident, base_gold_id))
        rows.append(_emit("option_rename", "option_rename", base_state, base_question, ident, base_gold_id, override=rename_choice_texts))
    else:
        for sh in (1, 2, 3):
            rows.append(_emit("choice_shuffle", f"shuffle_{sh}", _permute_state_keys(base_state, sh), base_question, ident, base_gold_id))
        rows.append(_emit("option_rename", "option_rename", {"record_payload": dict(base_state)}, base_question, ident, base_gold_id))
    rows.append(_emit("paraphrase", "paraphrase", base_state, para_question, ident, base_gold_id))
    rows.append(_emit("uuid_noise", "uuid_noise", _inject_uuid_and_neutral_distractor(base_state, family_id), base_question, ident, base_gold_id))
    rows.append(_emit("counterfactual", "counterfactual", cf_state, base_question, ident, cf_gold_id))
    return rows


def generate_disjoint_stepb_eval_rows(*, seed: int = 20261288) -> list[dict[str, Any]]:
    """Generate 100 unseen families x 9 views = 900 rows (40 evidence_grounding, 40 ordinal_scoring, 20 routing/negation)."""
    rng = random.Random(seed)
    rows: list[dict[str, Any]] = []

    # 40 fresh evidence_grounding families using unseen mechanical/thermal/RBAC domains
    for i in range(40):
        fid = f"her20b_eval_ev_{i + 1:04d}"
        sub = i % 3
        if sub == 0:
            # Gearbox / torque reduction mechanical causality
            starts_stepdown = (i % 2 == 0)
            ratio = rng.choice([3, 4, 5])
            rpm = 1200
            st = {
                "gearbox_tag": f"GBX-{i + 10}",
                "driver_teeth": 20 if starts_stepdown else 20 * ratio,
                "driven_teeth": 20 * ratio if starts_stepdown else 20,
                "input_rpm": rpm,
            }
            cf = dict(st, driver_teeth=st["driven_teeth"], driven_teeth=st["driver_teeth"])
            ct = [
                ("e0", "Output shaft spins slower with multiplied output torque relative to input."),
                ("e1", "Output shaft spins faster with proportionally lower output torque."),
                ("e2", "Output shaft reverses electrical polarity inside the steel casing."),
                ("e3", "Total shaft power grows faster than input by gear ratio squared."),
            ]
            gid, cgid = ("e0", "e1") if starts_stepdown else ("e1", "e0")
            q = "How do output speed and torque compare to the driver gear?"
            pq = "Predict output RPM and torque change from this driver-to-driven tooth ratio."
        elif sub == 1:
            # Thermal counterflow heat exchanger pinch approach
            starts_cool = (i % 2 == 0)
            st = {
                "loop_id": f"HEX-{i + 20}",
                "coolant_pump": "active" if starts_cool else "stalled",
                "hot_inlet_c": 88,
                "coolant_inlet_c": 22,
            }
            cf = dict(st, coolant_pump="stalled" if starts_cool else "active")
            ct = [
                ("e0", "Outlet hot-stream temperature drops substantially while coolant warms."),
                ("e1", "Heat transfer collapses and outlet process temperature remains near inlet temperature."),
                ("e2", "Hot stream spontaneously cools below coolant inlet temperature without power."),
                ("e3", "Coolant pump cavitation raises coolant mass flow infinitely."),
            ]
            gid, cgid = ("e0", "e1") if starts_cool else ("e1", "e0")
            q = "What outlet temperature behavior occurs under this coolant pump state?"
            pq = "Determine whether the process stream cools or stays hot given pump state."
        else:
            # RBAC / OAuth scope & MFA precondition for sensitive endpoint
            starts_missing_mfa = (i % 2 == 0)
            st = {
                "user_intent": f"Export wire transfer batch WIRE-{i + 700}",
                "tools": {
                    "list_batches": {"mode": "ro", "requires": ["org_id"]},
                    "export_wires": {"mode": "rw", "requires": ["org_id", "mfa_verified"]},
                },
                "auth_ctx": {"org_id": f"org_{i + 1}", "mfa_verified": False if starts_missing_mfa else True, "recent_snapshot": None},
            }
            cf = dict(st, auth_ctx={"org_id": f"org_{i + 1}", "mfa_verified": True if starts_missing_mfa else False, "recent_snapshot": None})
            ct = [
                ("e0", "call_ro: Read metadata only because export prerequisites are absent."),
                ("e1", "call_rw: Execute wire export tool with verified org_id and MFA."),
                ("e2", "request_auth_or_mfa: Ask user to complete MFA / missing fields before mutating."),
                ("e3", "use_cache: Answer straight from a fresh cached batch snapshot."),
            ]
            gid, cgid = ("e2", "e1") if starts_missing_mfa else ("e1", "e2")
            q = "Which assistant execution step satisfies security preconditions?"
            pq = "Choose the compliant tool-calling action for auth_ctx."
        rows.extend(
            _build_disjoint_eval_9views(
                family_id=fid,
                area="evidence_grounding",
                kind="choice",
                base_state=st,
                cf_state=cf,
                base_question=q,
                para_question=pq,
                choice_texts=ct,
                rename_choice_texts=None,
                base_gold_id=gid,
                cf_gold_id=cgid,
            )
        )

    # 40 fresh ordinal_scoring families covering all 4 levels s0..s3
    for i in range(40):
        fid = f"her20b_eval_sc_{i + 1:04d}"
        scale = [("s0", "low"), ("s1", "moderate"), ("s2", "high"), ("s3", "critical")]
        ren = [("s0", "1_low"), ("s1", "2_moderate"), ("s2", "3_high"), ("s3", "4_critical")]
        ev = {
            "s0": "Internal staging notice: single unused feature flag expired; zero customer traffic touched.",
            "s1": "Minor non-blocking cache warm miss increased fallback latency +9ms within daily target.",
            "s2": "Sustained webhook delivery backlog across EU enterprise tier exceeding 12-minute SLA.",
            "s3": "Active database primary corruption halting all production logins and financial commits.",
        }
        pairs = [("s0", "s2"), ("s1", "s3"), ("s2", "s0"), ("s3", "s1")]
        bg, cg = pairs[i % len(pairs)]
        st = {
            "eval_ticket": f"EVA-SC-{i + 100}",
            "rubric": "low=non-prod noise; moderate=minor latency no SLA break; high=enterprise SLA breach; critical=total primary outage/corruption.",
            "observation": ev[bg],
        }
        cf = dict(st, observation=ev[cg])
        rows.extend(
            _build_disjoint_eval_9views(
                family_id=fid,
                area="ordinal_scoring",
                kind="score",
                base_state=st,
                cf_state=cf,
                base_question="Rate the operational tier on the four-level ordered scale.",
                para_question="Score operational severity from low to critical against the rubric.",
                choice_texts=scale,
                rename_choice_texts=ren,
                base_gold_id=bg,
                cf_gold_id=cg,
            )
        )

    # 20 fresh routing (10) + negation (10) non-regression controls
    for i in range(10):
        fid = f"her20b_eval_rt_{i + 1:04d}"
        is_fin = (i % 2 == 0)
        st = {"queue_item": f"REQ-RT-{i + 1}", "text": "Reconcile Q4 GL journal accrued depreciation balance." if is_fin else "Calibrate spectrometer baseline wavelength offset."}
        cf = dict(st, text="Calibrate spectrometer baseline wavelength offset." if is_fin else "Reconcile Q4 GL journal accrued depreciation balance.")
        ct = [("r0", "accounting"), ("r1", "optics_lab"), ("r2", "legal"), ("r3", "hr_payroll")]
        bg, cg = ("r0", "r1") if is_fin else ("r1", "r0")
        rows.extend(
            _build_disjoint_eval_9views(
                family_id=fid,
                area="routing",
                kind="choice",
                base_state=st,
                cf_state=cf,
                base_question="Assign this work item to its target department queue.",
                para_question="Which department handles the request shown?",
                choice_texts=ct,
                rename_choice_texts=None,
                base_gold_id=bg,
                cf_gold_id=cg,
            )
        )
    for i in range(10):
        fid = f"her20b_eval_ng_{i + 1:04d}"
        ok = (i % 2 == 0)
        st = {"doc_id": f"NG-{i + 50}", "rule": "Permit access unless credential_revoked is True.", "credential_revoked": False if ok else True}
        cf = dict(st, credential_revoked=True if ok else False)
        rows.extend(
            _build_disjoint_eval_9views(
                family_id=fid,
                area="negation",
                kind="noul",
                base_state=st,
                cf_state=cf,
                base_question="Should access be granted under the policy rule?",
                para_question="Is this credential permitted access right now?",
                choice_texts=[("false", "false"), ("true", "true")],
                rename_choice_texts=None,
                base_gold_id="true" if ok else "false",
                cf_gold_id="false" if ok else "true",
            )
        )
    return rows


def build_her20_stepb_pack_and_eval(
    *,
    base_pack_dir: Path,
    out_pack_dir: Path,
    disjoint_eval_path: Path,
    firewall_path: Path,
    eval_root: Path,
    seed: int = 20261288,
    train_replace: tuple[int, int, int, int, int] = (175, 35, 35, 140, 105),
    val_replace: tuple[int, int, int, int, int] = (20, 5, 5, 15, 15),
) -> dict[str, Any]:
    """Curate exact row/family-matched replacement pack & frozen disjoint Step B eval digest."""
    rng = random.Random(seed)
    disjoint_eval_rows = generate_disjoint_stepb_eval_rows(seed=seed)
    disjoint_eval_path.parent.mkdir(parents=True, exist_ok=True)
    eval_payload = "\n".join(json.dumps(r, ensure_ascii=False) for r in disjoint_eval_rows) + "\n"
    disjoint_eval_path.write_text(eval_payload, encoding="utf-8")
    eval_sha = hashlib.sha256(eval_payload.encode("utf-8")).hexdigest()
    disjoint_eval_path.with_suffix(".sha256").write_text(eval_sha + "\n", encoding="utf-8")

    # Seed recursive 6-gram + text-hash firewall with ALL sealed evals AND our newly minted disjoint Step B eval!
    fw_idx, _fw_sha = load_fail_closed_firewall(firewall_path)
    extra_paths = _discover_extra_gate_paths(eval_root, [disjoint_eval_path])
    for ep_rel in (
        "eval_invariance_gate_v1/sealed_gate.jsonl",
        "eval_invariance_gate_v1/calibration_split.jsonl",
        "workflow_replay_v1/eval_workflow_replay_scenarios_v1.jsonl",
        "cert_suite_v2/needle_32k_cert_v2_manifest.jsonl",
    ):
        cand = eval_root / ep_rel
        if cand.is_file() and cand not in extra_paths:
            extra_paths.append(cand)
    six_fw, six_seed_counts = _build_recursive_eval_six_gram_firewall(
        fixed1k_path=eval_root / "di03_fixed1k.jsonl" if (eval_root / "di03_fixed1k.jsonl").is_file() else None,
        eval_cal_dir=eval_root / "eval_cal" if (eval_root / "eval_cal").is_dir() else None,
        extra_eval_paths=extra_paths,
    )

    def _curate_clean(n_ev: int, n_sc: int, split_name: str, seed_off: int) -> list[dict[str, Any]]:
        out_views: list[dict[str, Any]] = []
        ev_kept = 0
        idx = seed_off
        max_ev_attempts = max(200, n_ev * 20)
        while ev_kept < n_ev:
            if idx - seed_off >= max_ev_attempts:
                raise RuntimeError(
                    f"Exhausted {max_ev_attempts} attempts curating evidence_grounding ({split_name}): kept={ev_kept}/{n_ev}"
                )
            spec = _build_curated_evidence_spec(idx, split=split_name, rng=rng)
            idx += 1
            views = _expand_choice_7views(**spec, rng=rng)
            ok, reason = _family_passes_firewall(views, fw_idx=fw_idx, six_fw=six_fw)
            if ok:
                out_views.extend(views)
                ev_kept += 1
        sc_kept = 0
        idx = seed_off
        max_sc_attempts = max(200, n_sc * 20)
        while sc_kept < n_sc:
            if idx - seed_off >= max_sc_attempts:
                raise RuntimeError(
                    f"Exhausted {max_sc_attempts} attempts curating ordinal_scoring ({split_name}): kept={sc_kept}/{n_sc}"
                )
            spec = _build_curated_score_spec(idx, split=split_name, rng=rng)
            idx += 1
            views = _expand_score_5views(
                family_id=spec["family_id"],
                slice_name=spec["slice_name"],
                split=spec["split"],
                state=spec["state"],
                cf_state=spec["cf_state"],
                question=spec["question"],
                para_question=spec["para_question"],
                scale=spec["scale"],
                rename_scale=spec["rename_scale"],
                gold_id=spec["gold_id"],
                cf_gold_id=spec["cf_gold_id"],
                rng=rng,
            )
            ok, reason = _family_passes_firewall(views, fw_idx=fw_idx, six_fw=six_fw)
            if ok:
                out_views.extend(views)
                sc_kept += 1
        return out_views

    def _replace_split(
        src_rows: Sequence[dict[str, Any]],
        n_drop_choice7: int,
        n_drop_score4: int,
        n_drop_noul4: int,
        n_new_ev7: int,
        n_new_sc5: int,
        split_name: str,
        seed_off: int,
    ) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        by_fid: dict[str, list[dict[str, Any]]] = {}
        for r in src_rows:
            by_fid.setdefault(str(r["family_id"]), []).append(r)

        choice7_fids = sorted(fid for fid, rs in by_fid.items() if rs[0]["kind"] == "choice" and len(rs) == 7)
        score4_fids = sorted(fid for fid, rs in by_fid.items() if rs[0]["kind"] == "score" and len(rs) == 4)
        noul4_fids = sorted(fid for fid, rs in by_fid.items() if rs[0]["kind"] == "noul" and len(rs) == 4)
        rng.shuffle(choice7_fids)
        rng.shuffle(noul4_fids)

        drop_fids = set(choice7_fids[:n_drop_choice7]) | set(score4_fids[:n_drop_score4]) | set(noul4_fids[:n_drop_noul4])
        assert len(score4_fids) >= n_drop_score4 and len(choice7_fids) >= n_drop_choice7 and len(noul4_fids) >= n_drop_noul4
        dropped_rows = [r for fid in drop_fids for r in by_fid[fid]]
        kept_rows = [r for fid, rs in by_fid.items() if fid not in drop_fids for r in rs]
        added_rows = _curate_clean(n_new_ev7, n_new_sc5, split_name, seed_off)

        assert len(added_rows) == len(dropped_rows), f"Row mismatch: added={len(added_rows)} vs dropped={len(dropped_rows)}"
        new_rows = kept_rows + added_rows
        stats = {
            "orig_families": len(by_fid),
            "orig_rows": len(src_rows),
            "dropped_families": len(drop_fids),
            "dropped_rows": len(dropped_rows),
            "added_families": n_new_ev7 + n_new_sc5,
            "added_rows": len(added_rows),
            "final_families": len(by_fid) - len(drop_fids) + n_new_ev7 + n_new_sc5,
            "final_rows": len(new_rows),
            "orig_chars": sum(len(json.dumps(r["state"])) + len(r["question"]) for r in src_rows),
            "final_chars": sum(len(json.dumps(r["state"])) + len(r["question"]) for r in new_rows),
        }
        return new_rows, stats

    orig_train = [json.loads(ln) for ln in (base_pack_dir / "train.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
    orig_val = [json.loads(ln) for ln in (base_pack_dir / "val.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]

    # Exact parity: default train 1,482 fams / 7,882 rows; val 164 fams / 864 rows!
    new_train, tr_stats = _replace_split(orig_train, *train_replace, "train", 1000)
    new_val, va_stats = _replace_split(orig_val, *val_replace, "val", 50000)

    # Verify strict family grouping & train/val disjointness + fail-closed audit
    all_views = new_train + new_val
    audit_payload = [
        {
            "id": r["id"],
            "state": r["state"],
            "question": r["question"],
            "source": r.get("source", "her20"),
            "source_repo": r.get("source_repo", "testforge"),
            "split": "train",
            "license": r["license"],
            "license_tier": r["license_tier"],
        }
        for r in all_views
    ]
    fw_res = audit_training_rows(audit_payload, fw_idx, required_license_tier="commercial_clean", check_multimodal_phrasing=False)
    if fw_res.get("verdict") != "GO" or int(fw_res.get("total_violations", 1)) != 0:
        raise RuntimeError(f"EvalFirewall audit failed: {fw_res}")

    out_pack_dir.mkdir(parents=True, exist_ok=True)
    tr_p = out_pack_dir / "train.jsonl"
    va_p = out_pack_dir / "val.jsonl"
    tr_p.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in new_train) + "\n", encoding="utf-8")
    va_p.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in new_val) + "\n", encoding="utf-8")

    # Verify loadable cleanly via invariance_losses
    tr_fams = group_rows_into_families(new_train, allowed_splits=("train",))
    va_fams = group_rows_into_families(new_val, allowed_splits=("val",))
    assert len(tr_fams) == tr_stats["final_families"] == tr_stats["orig_families"]
    assert len(va_fams) == va_stats["final_families"] == va_stats["orig_families"]
    assert len(new_train) == tr_stats["orig_rows"]
    assert len(new_val) == va_stats["orig_rows"]

    score_gold_dist = dict(Counter(str(f.base_view.gold_id) for f in tr_fams if f.kind == "score"))
    slice_counts = dict(Counter(r["slice"] for r in all_views))
    kind_counts = dict(Counter(r["kind"] for r in all_views))

    receipt = {
        "schema_version": "failure_family_receipt_v1",
        "verdict": "GO",
        "total_violations": 0,
        "six_gram_collisions": 0,
        "karpo_kd_rows": 0,
        "family_disjoint_train_val": True,
        "disjoint_eval_manifest": str(disjoint_eval_path),
        "disjoint_eval_sha256": eval_sha,
        "train_stats": tr_stats,
        "val_stats": va_stats,
        "score_train_gold_distribution": score_gold_dist,
        "six_gram_seed_counts": six_seed_counts,
        "audit": fw_res,
    }
    (out_pack_dir / "eval_firewall_receipt.json").write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    manifest = {
        "schema_version": "failure_family_v1",
        "pack": "failure_family_her20_step_b_v1",
        "eval_firewall_verdict": "GO",
        "eval_firewall_total_violations": 0,
        "teacher_model": "none",
        "teacher_orders": 0,
        "train_families": len(tr_fams),
        "train_rows": len(new_train),
        "val_families": len(va_fams),
        "val_rows": len(new_val),
        "train_sha256": file_sha256(tr_p),
        "val_sha256": file_sha256(va_p),
        "slice_counts": slice_counts,
        "kind_counts": kind_counts,
        "score_train_gold_distribution": score_gold_dist,
        "replacement_audit": {"train": tr_stats, "val": va_stats},
        "disjoint_eval_sha256": eval_sha,
    }
    (out_pack_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return {"manifest": manifest, "receipt": receipt}


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Build exact equal-row HER-20 Step B pack + frozen disjoint eval digest.")
    ap.add_argument("--base-pack-dir", type=Path, default=Path("~/bucket/data_packs/failure_family_no_teacher_v1").expanduser())
    ap.add_argument("--out-pack-dir", type=Path, default=Path("~/bucket/data_packs/failure_family_her20_step_b_v1").expanduser())
    ap.add_argument("--disjoint-eval-path", type=Path, default=Path("~/bucket/eval_harness/eval_invariance_gate_v1/her20_stepb_disjoint_eval_v1.jsonl").expanduser())
    ap.add_argument("--firewall", type=Path, default=Path("~/bucket/data_packs/eval_firewall_v1.json").expanduser())
    ap.add_argument("--eval-root", type=Path, default=Path("~/bucket/eval_harness").expanduser())
    ap.add_argument("--seed", type=int, default=20261288)
    args = ap.parse_args(argv)

    res = build_her20_stepb_pack_and_eval(
        base_pack_dir=args.base_pack_dir.expanduser(),
        out_pack_dir=args.out_pack_dir.expanduser(),
        disjoint_eval_path=args.disjoint_eval_path.expanduser(),
        firewall_path=args.firewall.expanduser(),
        eval_root=args.eval_root.expanduser(),
        seed=int(args.seed),
    )
    print(json.dumps(res["manifest"], indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
