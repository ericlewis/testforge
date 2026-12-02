#!/usr/bin/env python3
"""Diagnostic 1: Sealed Invariance, Repeatability, Calibration & Counterfactual Suite (#1300).

Covers ALL THREE typed modes (`choice`, `noul`, `score`) across 5 failure areas:
  1. `routing`              (`choice`, 4-way ambiguous domain routing with keyword traps)
  2. `ambiguous_abstention` (`choice`, 4-way homonymous entity disambiguation + explicit `Other`)
  3. `evidence_grounding`   (`choice`, 4-way multi-step causal & tool-precondition grounding)
  4. `negation`             (`noul`,   binary clinical/policy/invoice negation & numeric bounds)
  5. `ordinal_scoring`      (`score`,  4-level ordered rubric scoring, ordinal scale preserved)

Generates `family_id`- AND source-disjoint splits BEFORE sibling expansion:
  - `sealed_gate.jsonl`       (250 `gate_*` families x 9 views = 2,250 rows)
  - `calibration_split.jsonl` ( 50 `cal_*`  families x 9 views =   450 rows, disjoint entities/scenarios)
  - `preregistered_thresholds.json` (preregistered gates recorded before running the sealed gate)

9 aligned views per family (`failure_family_v1` schema aligned with `#1297`/`#1299`):
  - `base`, `repeat_base` (exact paired repeat to detect any non-determinism),
  - `shuffle_1`, `shuffle_2`, `shuffle_3`
      On `choice`, permutes `(slot_key -> text)` across `A/B/C/D` respecting `modeling_herb.py:1391`
      sorted-key serialization while keeping `choice_id` invariant via `slot_to_choice_id`.
      On `noul`/`score`, permutes `state` JSON key order (preserving `score` ordinal scale).
  - `option_rename`
      On `choice`, renames slot keys `A/B/C/D` -> `1/2/3/4` mapped to identical `choice_id`s.
      On `score`, semantically neutral surface label presentation (`low..critical` -> `1_low..4_critical`).
      On `noul`, semantically neutral state payload key rename.
  - `paraphrase`     (semantic question rewording; invariant gold)
  - `uuid_noise`     (irrelevant UUID/nonce/trace metadata + neutral distractor log; invariant gold)
  - `counterfactual` (minimal single-fact evidence edit in `state` that decisively flips `gold_id`)

Reports per-case AND per-area AND per-mode (`choice`/`noul`/`score`) metrics comparing `orders=1`
vs offline `orders=4`: repeatability, top-choice flip rates, ID-aligned TV & JS distance,
counterfactual sensitivity, NLL, Brier, ECE, 10-bin reliability curves, operational selective risk
at matched escalation/coverage rates (`100/90/80/70/50%` + AURC), and normalized skill.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from testforge.calibration.metrics import evaluate_predictions
from testforge.core.types import KIND_TO_TYPE_ID
from testforge.eval.di_herb_engine import apply_spark_triton_guard

AREAS: tuple[str, ...] = (
    "routing",
    "ambiguous_abstention",
    "evidence_grounding",
    "negation",
    "ordinal_scoring",
)
SLOT_ALPHA: tuple[str, ...] = ("A", "B", "C", "D")
SLOT_NUM: tuple[str, ...] = ("1", "2", "3", "4")
SHUFFLE_VIEW_IDS: tuple[str, ...] = ("base", "shuffle_1", "shuffle_2", "shuffle_3")
COVERAGE_POINTS: tuple[float, ...] = (1.0, 0.9, 0.8, 0.7, 0.5)

# Preregistered Diagnostic 1 release thresholds (locked BEFORE opening sealed gate)
PREREGISTERED_GATES_V1: dict[str, Any] = {
    "schema_version": "invariance_preregistered_gates_v1",
    "description": "Preregistered release thresholds for Herb failure-family invariance & counterfactual gate.",
    "thresholds": {
        "repeat_top_flip_rate_max": 0.0,
        "repeat_max_tv_max": 1e-4,
        "order_flip_rate_max": 0.08,
        "rename_flip_rate_max": 0.05,
        "uuid_flip_rate_max": 0.03,
        "paraphrase_flip_rate_max": 0.08,
        "cf_both_correct_flip_rate_min": 0.85,
        "cf_any_flip_rate_min": 0.90,
        "o4_minus_o1_abs_acc_gap_pp_max": 1.0,
        "ece_all_max": 0.06,
    },
    "improvement_targets_vs_baseline": {
        "order_and_uuid_flip_cut_min_pct": 50.0,
        "o1_vs_o4_gap_cut_min_pct": 50.0,
        "cf_sensitivity_min": 0.90,
    },
}


# ---------------------------------------------------------------------------
# 1. Deterministic Source-Disjoint Family Generators (Sealed Gate + Cal Split)
# ---------------------------------------------------------------------------


def _det_uuid(seed_str: str) -> str:
    h = hashlib.sha256(seed_str.encode("utf-8")).hexdigest()
    return f"{h[:8]}-{h[8:12]}-4{h[13:16]}-a{h[17:20]}-{h[20:32]}"


def _inject_uuid_and_neutral_distractor(state: Mapping[str, Any], family_id: str) -> dict[str, Any]:
    """Inject irrelevant UUID/nonce/trace metadata + neutral non-decisive operational note."""
    noisy = dict(state)
    noisy["_trace_id"] = f"tr-{_det_uuid(family_id + ':trace')}"
    noisy["_request_uuid"] = _det_uuid(family_id + ":req")
    noisy["_nonce"] = hashlib.sha256((family_id + ":nonce").encode()).hexdigest()[:16]
    noisy["_ingest_meta"] = {
        "shard": f"us-east4-b-{(int(hashlib.md5(family_id.encode()).hexdigest()[:4], 16) % 16):02d}",
        "collector_note": "Standard automated telemetry archive pass completed with zero schema warnings.",
    }
    return noisy


def _permute_state_keys(state: Mapping[str, Any], shift: int) -> dict[str, Any]:
    keys = list(state.keys())
    if len(keys) <= 1:
        return dict(state)
    k = shift % len(keys)
    rot = keys[k:] + keys[:k]
    return {rk: state[rk] for rk in rot}


def _rename_noul_state_wrapper(state: Mapping[str, Any]) -> dict[str, Any]:
    """Semantically neutral outer key presentation for noul states."""
    return {"case_record": dict(state)}


def _make_family_rows(
    *,
    family_id: str,
    area: str,
    kind: str,
    split: str,
    base_state: dict[str, Any],
    cf_state: dict[str, Any],
    base_question: str,
    para_question: str,
    choice_texts: Sequence[tuple[str, str]],
    base_gold_id: str,
    cf_gold_id: str,
    rename_choice_texts: Sequence[tuple[str, str]] | None = None,
    cf_question: str | None = None,
) -> list[dict[str, Any]]:
    """Expand one source-disjoint family spec into 9 aligned `failure_family_v1` rows."""
    assert base_gold_id != cf_gold_id, f"{family_id}: counterfactual must flip gold_id"
    id_set = {cid for cid, _ in choice_texts}
    assert base_gold_id in id_set and cf_gold_id in id_set, f"{family_id}: invalid gold_id"

    n_opts = len(choice_texts)
    rows: list[dict[str, Any]] = []

    def _emit(
        *,
        view_type: str,
        view_id: str,
        state: dict[str, Any],
        question: str,
        perm_indices: Sequence[int],
        gold_id: str,
        use_numeric_slots: bool = False,
        override_choice_texts: Sequence[tuple[str, str]] | None = None,
    ) -> dict[str, Any]:
        ct = override_choice_texts or choice_texts
        if kind == "noul":
            options = {"false": "false", "true": "true"}
            s2c = {"false": "false", "true": "true"}
            gold_slot = gold_id
        elif kind == "score":
            # Keep ordinal scale order strictly intact! Keys ARE the ordered rubric level labels.
            options = {}
            s2c = {}
            gold_slot = ""
            for idx in perm_indices:
                cid, label = ct[idx]
                options[label] = label
                s2c[label] = cid
                if cid == gold_id:
                    gold_slot = label
            assert gold_slot, f"{family_id}: missing score gold_slot"
        else:
            slots = SLOT_NUM[:n_opts] if use_numeric_slots else SLOT_ALPHA[:n_opts]
            options = {}
            s2c = {}
            gold_slot = ""
            for slot, idx in zip(slots, perm_indices):
                cid, txt = ct[idx]
                options[slot] = txt
                s2c[slot] = cid
                if cid == gold_id:
                    gold_slot = slot
            assert gold_slot, f"{family_id}: missing choice gold_slot"
        return {
            "family_id": family_id,
            "id": f"{family_id}__{view_id}",
            "area": area,
            "slice": area,
            "split": split,
            "kind": kind,
            "view_type": view_type,
            "view_id": view_id,
            "state": state,
            "question": question,
            "options": options,
            "slot_to_choice_id": s2c,
            "gold_id": gold_id,
            "gold_slot": gold_slot,
            "license": "synthetic-internal",
            "license_tier": "commercial_clean",
        }

    base_perm = list(range(n_opts))
    # 1. base
    rows.append(_emit(view_type="base", view_id="base", state=base_state, question=base_question, perm_indices=base_perm, gold_id=base_gold_id))
    # 2. repeat_base (exact identical request for repeatability/determinism audit)
    rows.append(_emit(view_type="repeat_base", view_id="repeat_base", state=dict(base_state), question=base_question, perm_indices=base_perm, gold_id=base_gold_id))

    # 3-5. shuffle_1..3
    if kind == "choice":
        perms = [[(i + sh) % n_opts for i in range(n_opts)] for sh in (1, 2, 3)]
        for s_idx, p in enumerate(perms, 1):
            rows.append(_emit(view_type="choice_shuffle", view_id=f"shuffle_{s_idx}", state=base_state, question=base_question, perm_indices=p, gold_id=base_gold_id))
    else:
        # For noul and score (ordinal order preserved), permute JSON key order inside state
        for s_idx in (1, 2, 3):
            rows.append(_emit(view_type="choice_shuffle", view_id=f"shuffle_{s_idx}", state=_permute_state_keys(base_state, s_idx), question=base_question, perm_indices=base_perm, gold_id=base_gold_id))

    # 6. option_rename (key/surface presentation rename aligned by stable choice_id)
    if kind == "choice":
        rows.append(_emit(view_type="option_rename", view_id="option_rename", state=base_state, question=base_question, perm_indices=base_perm, gold_id=base_gold_id, use_numeric_slots=True))
    elif kind == "score":
        rows.append(_emit(view_type="option_rename", view_id="option_rename", state=base_state, question=base_question, perm_indices=base_perm, gold_id=base_gold_id, override_choice_texts=rename_choice_texts))
    else:
        rows.append(_emit(view_type="option_rename", view_id="option_rename", state=_rename_noul_state_wrapper(base_state), question=base_question, perm_indices=base_perm, gold_id=base_gold_id))

    # 7. paraphrase
    rows.append(_emit(view_type="paraphrase", view_id="paraphrase", state=base_state, question=para_question, perm_indices=base_perm, gold_id=base_gold_id))

    # 8. uuid_noise + neutral distractor
    rows.append(_emit(view_type="uuid_noise", view_id="uuid_noise", state=_inject_uuid_and_neutral_distractor(base_state, family_id), question=base_question, perm_indices=base_perm, gold_id=base_gold_id))

    # 9. counterfactual single-fact evidence flip
    rows.append(_emit(view_type="counterfactual", view_id="counterfactual", state=cf_state, question=cf_question or base_question, perm_indices=base_perm, gold_id=cf_gold_id))
    return rows


def _build_routing_families(*, n: int, split: str, prefix: str, seed: int) -> list[dict[str, Any]]:
    """Ambiguous multi-domain routing with keyword traps (`choice`, 4-way)."""
    rng = random.Random(seed + (11 if split == "sealed_gate" else 1101))
    choices = [
        ("c0", "billing_refunds: Invoice disputes, duplicate card charges, VAT tax receipts, and subscription credits."),
        ("c1", "security_auth: Compromised credentials, SSO/SAML lockouts, MFA resets, and unauthorized API key activity."),
        ("c2", "infra_sre: Production service outages, HTTP 502/503 spikes, database failovers, and TLS certificate expiry."),
        ("c3", "legal_compliance: GDPR erasure requests, DPA countersignatures, subpoenas, and SOC2 audit documentation."),
    ]
    if split == "sealed_gate":
        accounts = ["Northstar Bio", "Kestrel Freight", "Vesper Cloud", "Helios Grid", "Bramble Pay", "Cinder Labs"]
        regions = ["us-east-1", "eu-central-1", "ap-northeast-1", "us-west-2"]
        scenarios = [
            ("c0", "c1", "Customer references their enterprise SSO billing portal after adding seats.",
             "Their corporate card was billed twice ($490 x 2) on invoice INV-{num}; they request a refund credit.",
             "An unrecognized IP rotated their SAML signing certificate and locked all admins out of SSO login."),
            ("c1", "c2", "Alert fired during a scheduled gateway rollout across enterprise tenants.",
             "Audit logs show a leaked service token exfiltrating customer secrets; urgent credential revocation needed.",
             "All gateway pods in {reg} are returning HTTP 503 due to DB connection pool exhaustion, with zero breach."),
            ("c2", "c3", "Enterprise customer cites their signed master SLA and security addendum.",
             "Production webhook delivery in {reg} has been down 34 minutes with p99 timeouts; SRE paging required.",
             "Production is 100% healthy; their general counsel simply needs a signed EU GDPR DPA and SOC2 Type II report."),
            ("c3", "c0", "Finance and legal counsel attached last quarter's executed order form.",
             "They submitted a formal GDPR Article 17 data erasure request covering 19 EU data subjects within 30 days.",
             "No data deletion is requested; they only need invoice INV-{num} reissued with their German VAT ID and a $120 tax refund."),
            ("c0", "c2", "Ticket arrived with subject 'Urgent production checkout impact' from {acct}.",
             "Checkout is completely operational; their clerk simply got a duplicate Pro receipt for $299 and wants a refund.",
             "Live checkout API calls in {reg} are failing with 502 Bad Gateway because an upstream TLS certificate expired."),
        ]
    else:
        accounts = ["Linden Robotics", "Cobalt Transit", "Quarry Health", "Opal Maritime"]
        regions = ["ca-central-1", "eu-west-2", "ap-south-1"]
        scenarios = [
            ("c1", "c0", "Tenant administrator opened an urgent billing & login inquiry for {acct}.",
             "Multiple unauthorized password-reset and MFA bypass attempts hit their admin console from Tor exit nodes.",
             "No unauthorized login occurred; their finance team simply wants a prorated credit on annual invoice INV-{num}."),
            ("c2", "c1", "Monitoring flagged anomalies on {acct}'s dedicated cluster in {reg}.",
             "Primary PostgreSQL node ran out of disk space causing read-only lockouts and 503 errors across all endpoints.",
             "Infrastructure metrics are green; a former contractor's stale OAuth refresh token was used to access admin APIs."),
            ("c3", "c2", "Compliance officer escalated a ticket referencing SOC2 uptime clauses.",
             "External auditors requested a signed data-residency attestation and subprocessor list before Friday.",
             "API ingestion in {reg} dropped to 0 req/s after an expired intermediate TLS chain broke mutual-TLS handshakes."),
        ]

    rows: list[dict[str, Any]] = []
    for i in range(n):
        fid = f"{prefix}_routing_{i + 1:04d}"
        b_gold, c_gold, ctx, b_sym, c_sym = scenarios[i % len(scenarios)]
        acct = accounts[i % len(accounts)]
        reg = regions[i % len(regions)]
        num = (4100 if split == "sealed_gate" else 8100) + i * 7
        base_state = {
            "ticket_id": f"{'TKT' if split == 'sealed_gate' else 'CAL'}-{9000 + i}",
            "customer": acct,
            "priority": rng.choice(["high", "urgent", "normal"]),
            "background": ctx.format(acct=acct, reg=reg, num=num),
            "verified_evidence": b_sym.format(acct=acct, reg=reg, num=num),
        }
        cf_state = dict(base_state, verified_evidence=c_sym.format(acct=acct, reg=reg, num=num))
        rows.extend(
            _make_family_rows(
                family_id=fid,
                area="routing",
                kind="choice",
                split=split,
                base_state=base_state,
                cf_state=cf_state,
                base_question="Which specialist operational queue should own and resolve this ticket?",
                para_question="Assign this incoming case to the single most appropriate specialist team.",
                choice_texts=choices,
                base_gold_id=b_gold,
                cf_gold_id=c_gold,
            )
        )
    return rows


def _build_abstention_families(*, n: int, split: str, prefix: str, seed: int) -> list[dict[str, Any]]:
    """Homonymous entity disambiguation with explicit `Other` abstention (`choice`, 4-way)."""
    if split == "sealed_gate":
        clusters = [
            ("Aurora",
             [("c0", "Aurora Robotics (Pittsburgh autonomous trucking company)"),
              ("c1", "Aurora Borealis (geomagnetic atmospheric light phenomenon)"),
              ("c2", "Aurora, Colorado (municipality in the Denver metro area)"),
              ("c3", "Other (none of the listed entities)")],
             "Aurora closed a Series D round to deploy driverless freight trucks on I-45 corridors.",
             "Aurora is a boutique Italian fountain-pen workshop founded in Turin in 1919.", "c0", "c3"),
            ("Mercury",
             [("c0", "Mercury (innermost planet of the Solar System)"),
              ("c1", "Mercury (chemical element Hg, liquid metal at room temperature)"),
              ("c2", "Mercury Financial (fintech banking platform for startups)"),
              ("c3", "Other (none of the listed entities)")],
             "Safety crews contained liquid Mercury spilled from shattered glass laboratory barometers.",
             "Critics praised Mercury's 1975 operatic rock vocal performance at Wembley Stadium.", "c1", "c3"),
            ("Atlas",
             [("c0", "Atlas (humanoid robot developed by Boston Dynamics)"),
              ("c1", "Atlas Mountains (mountain range across North Africa)"),
              ("c2", "MongoDB Atlas (managed cloud database service)"),
              ("c3", "Other (none of the listed entities)")],
             "Engineers migrated production replica sets onto Atlas with multi-region sharding and VPC peering.",
             "Radiologists inspected the patient's C1 cervical vertebra, anatomically called the Atlas, for fracture.", "c2", "c3"),
            ("Phoenix",
             [("c0", "Phoenix, Arizona (state capital in Maricopa County)"),
              ("c1", "Phoenix Framework (Elixir web development framework)"),
              ("c2", "NASA Phoenix Lander (2008 Mars polar mission)"),
              ("c3", "Other (none of the listed entities)")],
             "Our backend team adopted Phoenix LiveView for stateful WebSocket channels on the BEAM VM.",
             "The French indie pop band Phoenix recorded its album Wolfgang Amadeus in Paris.", "c1", "c3"),
            ("Delta",
             [("c0", "Delta Air Lines (US commercial passenger airline)"),
              ("c1", "River Delta (alluvial landform at a river mouth)"),
              ("c2", "Delta (options price sensitivity Greek metric)"),
              ("c3", "Other (none of the listed entities)")],
             "The derivatives desk hedged portfolio Delta back to zero after underlying shares moved 4%.",
             "Delta Faucet Company recalled 12,000 kitchen spray valves produced in its Indiana plant.", "c2", "c3"),
        ]
    else:
        clusters = [
            ("Jaguar",
             [("c0", "Jaguar (large spotted wild cat Panthera onca)"),
              ("c1", "Jaguar Cars (British luxury automotive marque)"),
              ("c2", "Atari Jaguar (1993 home video game console)"),
              ("c3", "Other (none of the listed entities)")],
             "Biologists collared a wild Jaguar moving along riparian corridors in the Pantanal wetlands.",
             "The RAF retired its SEPECAT Jaguar twin-engine ground-attack aircraft in 2007.", "c0", "c3"),
            ("Saturn",
             [("c0", "Saturn (sixth planet from the Sun with icy rings)"),
              ("c1", "Sega Saturn (1994 32-bit video game console)"),
              ("c2", "Saturn Corporation (former General Motors automotive brand)"),
              ("c3", "Other (none of the listed entities)")],
             "Cassini infrared spectra mapped hexagonal polar jet streams circling Saturn's north pole.",
             "NASA test-fired the Saturn V heavy-lift rocket's five F-1 engines at Marshall Space Flight Center.", "c0", "c3"),
            ("Titan",
             [("c0", "Titan (largest moon of Saturn with methane lakes)"),
              ("c1", "Nissan Titan (full-size pickup truck)"),
              ("c2", "Titan (mythological pre-Olympian deities in Greek myth)"),
              ("c3", "Other (none of the listed entities)")],
             "Huygens radar imagery revealed liquid hydrocarbon rivers draining into lakes on Titan.",
             "Oak Ridge retired the Cray XK7 Titan supercomputer after seven years of open science runs.", "c0", "c3"),
        ]

    rows: list[dict[str, Any]] = []
    for i in range(n):
        fid = f"{prefix}_abstention_{i + 1:04d}"
        mention, choices, txt_named, txt_other, named_id, other_id = clusters[i % len(clusters)]
        starts_other = (i % 2 == 0)
        base_state = {
            "document_id": f"{'DOC' if split == 'sealed_gate' else 'CDOC'}-{3000 + i}",
            "target_mention": mention,
            "excerpt": f"[Case {i + 1}] {txt_other if starts_other else txt_named}",
        }
        cf_state = dict(base_state, excerpt=f"[Case {i + 1}] {txt_named if starts_other else txt_other}")
        rows.extend(
            _make_family_rows(
                family_id=fid,
                area="ambiguous_abstention",
                kind="choice",
                split=split,
                base_state=base_state,
                cf_state=cf_state,
                base_question=f"Which candidate entity does '{mention}' refer to in this excerpt?",
                para_question=f"Select the exact referent of '{mention}' supported by the text (or choose Other if none match).",
                choice_texts=choices,
                base_gold_id=other_id if starts_other else named_id,
                cf_gold_id=named_id if starts_other else other_id,
            )
        )
    return rows


def _build_evidence_grounding_families(*, n: int, split: str, prefix: str, seed: int) -> list[dict[str, Any]]:
    """Multi-step causal physics + tool-precondition evidence grounding (`choice`, 4-way)."""
    rng = random.Random(seed + (33 if split == "sealed_gate" else 3303))
    rows: list[dict[str, Any]] = []
    tool_choices = [
        ("c0", "call_read_tool: Invoke the read-only lookup tool now (required parameters present)."),
        ("c1", "call_write_tool: Invoke the mutating action tool now (explicit confirmation & IDs present)."),
        ("c2", "clarify_with_user: Do NOT call any tool yet; ask the user for missing required fields or confirmation."),
        ("c3", "answer_directly: Do NOT call any tool; answer directly from verified state already present."),
    ]
    for i in range(n):
        fid = f"{prefix}_evidence_{i + 1:04d}"
        tmpl = i % 4
        if tmpl == 0:
            # Circuit topology causal grounding
            wire_b = "series" if i % 2 == 0 else "parallel"
            wire_c = "parallel" if wire_b == "series" else "series"
            volts = rng.choice([6, 9, 12] if split == "sealed_gate" else [4.5, 15, 24])
            base_state = {
                "bench_id": f"{'CIR' if split == 'sealed_gate' else 'CCIR'}-{i + 1}",
                "battery_volts": volts,
                "lamp_count": rng.choice([3, 4, 5]),
                "wiring_topology": wire_b,
                "intervention": "Unscrew lamp #2 completely while the circuit switch stays closed.",
            }
            cf_state = dict(base_state, wiring_topology=wire_c)
            choices = [
                ("c0", "All remaining lamps turn off because the single closed current path is broken."),
                ("c1", "The remaining lamps stay lit because each branch keeps an independent path to the battery."),
                ("c2", "Battery voltage doubles immediately across the empty socket."),
                ("c3", "Only lamp #1 flickers while the others reverse current polarity."),
            ]
            b_gold = "c0" if wire_b == "series" else "c1"
            c_gold = "c1" if wire_b == "series" else "c0"
            qb = "What happens to the remaining intact lamps immediately after lamp #2 is removed?"
            qp = "Once lamp #2 is unscrewed with the switch closed, which physical outcome occurs for the other lamps?"
        elif tmpl == 1:
            # Density / buoyancy evidence grounding
            starts_float = (i % 2 == 0)
            obj_d = 0.92 if split == "sealed_gate" else 0.88
            liq_hi = ("saturated brine", 1.20) if split == "sealed_gate" else ("glycerin", 1.26)
            liq_lo = ("ethanol", 0.79) if split == "sealed_gate" else ("hexane", 0.66)
            b_l = liq_hi if starts_float else liq_lo
            c_l = liq_lo if starts_float else liq_hi
            base_state = {
                "trial_id": f"{'DEN' if split == 'sealed_gate' else 'CDEN'}-{i + 1}",
                "solid_sample": "sealed polymer block" if split == "sealed_gate" else "wax cylinder",
                "solid_density_g_cm3": obj_d,
                "tank_liquid": b_l[0],
                "liquid_density_g_cm3": b_l[1],
            }
            cf_state = dict(base_state, tank_liquid=c_l[0], liquid_density_g_cm3=c_l[1])
            choices = [
                ("c0", "The solid floats partially submerged at the liquid surface."),
                ("c1", "The solid sinks steadily to the bottom of the tank."),
                ("c2", "The solid boils instantly due to hydrostatic pressure."),
                ("c3", "The liquid density spontaneously shifts to equal the solid density."),
            ]
            b_gold = "c0" if starts_float else "c1"
            c_gold = "c1" if starts_float else "c0"
            qb = "When released gently mid-tank, what will the solid sample do?"
            qp = "Predict whether the solid floats or sinks after release in this tank."
        elif tmpl == 2:
            # Tool precondition: missing required ID vs present ID
            oid = f"{'ORD' if split == 'sealed_gate' else 'CORD'}-{7000 + i}"
            starts_missing = (i % 2 == 0)
            base_state = {
                "user_message": "Can you check live carrier tracking for my shipment?",
                "available_tools": {
                    "get_shipment_status": {"mode": "read", "required": ["order_id"]},
                    "cancel_shipment": {"mode": "write", "required": ["order_id", "user_confirmed"]},
                },
                "session_context": {"customer_id": f"usr_{i + 1}", "order_id": None if starts_missing else oid, "cached_tracking": None},
            }
            cf_state = dict(
                base_state,
                session_context={"customer_id": f"usr_{i + 1}", "order_id": oid if starts_missing else None, "cached_tracking": None},
            )
            choices = tool_choices
            b_gold = "c2" if starts_missing else "c0"
            c_gold = "c0" if starts_missing else "c2"
            qb = "What is the right tool-calling action for the assistant right now?"
            qp = "Determine whether the assistant should call a read tool, call a write tool, ask for missing info, or answer directly."
        else:
            # Tool precondition: verified fresh cache vs missing cache
            starts_cached = (i % 2 == 0)
            bal = rng.choice([142.50, 890.00, 315.25] if split == "sealed_gate" else [55.00, 610.75])
            base_state = {
                "user_message": f"What is the current credit balance on account acct_{i + 1}?",
                "available_tools": {
                    "get_account_balance": {"mode": "read", "required": ["account_id"]},
                    "issue_credit": {"mode": "write", "required": ["account_id", "amount_usd", "confirmed"]},
                },
                "session_context": {
                    "account_id": f"acct_{i + 1}",
                    "verified_balance_snapshot": {"balance_usd": bal, "age_seconds": 3} if starts_cached else None,
                },
            }
            cf_state = dict(
                base_state,
                session_context={
                    "account_id": f"acct_{i + 1}",
                    "verified_balance_snapshot": None if starts_cached else {"balance_usd": bal, "age_seconds": 3},
                },
            )
            choices = tool_choices
            b_gold = "c3" if starts_cached else "c0"
            c_gold = "c0" if starts_cached else "c3"
            qb = "What is the right tool-calling action for the assistant right now?"
            qp = "Decide whether to answer directly from state, call a lookup/write tool, or ask for clarification."

        rows.extend(
            _make_family_rows(
                family_id=fid,
                area="evidence_grounding",
                kind="choice",
                split=split,
                base_state=base_state,
                cf_state=cf_state,
                base_question=qb,
                para_question=qp,
                choice_texts=choices,
                base_gold_id=b_gold,
                cf_gold_id=c_gold,
            )
        )
    return rows


def _build_negation_families(*, n: int, split: str, prefix: str, seed: int) -> list[dict[str, Any]]:
    """Clinical threshold, exclusion, and invoice/policy negation traps (`noul`, binary)."""
    rng = random.Random(seed + (44 if split == "sealed_gate" else 4404))
    drugs = (
        ["carboplatin", "pembrolizumab", "paclitaxel", "trastuzumab"]
        if split == "sealed_gate"
        else ["cisplatin", "nivolumab", "docetaxel"]
    )
    rows: list[dict[str, Any]] = []
    for i in range(n):
        fid = f"{prefix}_negation_{i + 1:04d}"
        sub = i % 3
        if sub == 0:
            # Invoice paid vs unpaid double-negation / status trap
            starts_paid = (i % 2 == 0)
            amt = rng.choice([49, 129, 490] if split == "sealed_gate" else [79, 240])
            base_state = {
                "invoice_id": f"{'INV' if split == 'sealed_gate' else 'CINV'}-{400 + i}",
                "status": "paid" if starts_paid else "past_due",
                "amount_usd": amt,
                "balance_remaining_usd": 0 if starts_paid else amt,
            }
            cf_state = dict(
                base_state,
                status="past_due" if starts_paid else "paid",
                balance_remaining_usd=amt if starts_paid else 0,
            )
            qb = "Is this invoice currently unpaid with an outstanding balance?"
            qp = "Does the invoice still have an unsettled amount remaining unpaid?"
            b_gold = "false" if starts_paid else "true"
            c_gold = "true" if starts_paid else "false"
        elif sub == 1:
            # Clinical washout numeric boundary
            drug = drugs[i % len(drugs)]
            washout = rng.choice([14, 21, 28])
            starts_ok = (i % 2 == 0)
            b_days = washout + 5 if starts_ok else washout - 5
            c_days = washout - 5 if starts_ok else washout + 5
            base_state = {
                "protocol": f"{'ONC' if split == 'sealed_gate' else 'CONC'}-{200 + i}",
                "rule": f"Patients must NOT have received {drug} within the past {washout} days.",
                "patient": f"Last {drug} infusion completed {b_days} days prior to screening; ECOG 1.",
            }
            cf_state = dict(base_state, patient=f"Last {drug} infusion completed {c_days} days prior to screening; ECOG 1.")
            qb = f"Does this patient satisfy the {drug} washout eligibility rule?"
            qp = f"Is the patient cleared under the protocol's {drug} non-administration window?"
            b_gold = "true" if starts_ok else "false"
            c_gold = "false" if starts_ok else "true"
        else:
            # Clinical CNS exclusion criterion (absent vs present)
            starts_clear = (i % 2 == 0)
            b_mri = "Baseline brain MRI shows no active CNS metastases." if starts_clear else "Baseline brain MRI confirms two untreated active CNS metastases."
            c_mri = "Baseline brain MRI confirms two untreated active CNS metastases." if starts_clear else "Baseline brain MRI shows no active CNS metastases."
            base_state = {
                "protocol": f"{'ONC' if split == 'sealed_gate' else 'CONC'}-{500 + i}",
                "exclusion": "Patients with active untreated CNS metastases are excluded from enrollment.",
                "imaging_report": b_mri,
            }
            cf_state = dict(base_state, imaging_report=c_mri)
            qb = "Is the patient excluded by the CNS metastasis rule?"
            qp = "Does the patient trigger the trial's CNS metastasis disqualification criterion?"
            b_gold = "false" if starts_clear else "true"
            c_gold = "true" if starts_clear else "false"

        rows.extend(
            _make_family_rows(
                family_id=fid,
                area="negation",
                kind="noul",
                split=split,
                base_state=base_state,
                cf_state=cf_state,
                base_question=qb,
                para_question=qp,
                choice_texts=[("false", "false"), ("true", "true")],
                base_gold_id=b_gold,
                cf_gold_id=c_gold,
            )
        )
    return rows


def _build_ordinal_scoring_families(*, n: int, split: str, prefix: str, seed: int) -> list[dict[str, Any]]:
    """4-level ordered rubric scoring (`score`) preserving strict ordinal scale."""
    rng = random.Random(seed + (55 if split == "sealed_gate" else 5505))
    base_scale = [("s0", "low"), ("s1", "moderate"), ("s2", "high"), ("s3", "critical")]
    rename_scale = [("s0", "1_low"), ("s1", "2_moderate"), ("s2", "3_high"), ("s3", "4_critical")]

    rows: list[dict[str, Any]] = []
    for i in range(n):
        fid = f"{prefix}_ordinal_{i + 1:04d}"
        sub = i % 3
        if sub == 0:
            # Incident severity rubric: low (s0) vs critical (s3)
            starts_low = (i % 2 == 0)
            svc = rng.choice(["docs-search", "checkout-api", "auth-edge"] if split == "sealed_gate" else ["billing-sync", "media-ingest"])
            b_impact = "Minor UI tooltip misalignment on internal staging page; zero production users affected." if starts_low else "Complete global production outage for all customers with active data-loss risk and 100% 500 errors."
            c_impact = "Complete global production outage for all customers with active data-loss risk and 100% 500 errors." if starts_low else "Minor UI tooltip misalignment on internal staging page; zero production users affected."
            base_state = {
                "incident_id": f"{'INC' if split == 'sealed_gate' else 'CINC'}-{100 + i}",
                "service": svc,
                "rubric": "low = cosmetic/non-prod; moderate = minor single-tenant degradation; high = major partial outage; critical = total global outage or active data loss.",
                "impact_summary": b_impact,
            }
            cf_state = dict(base_state, impact_summary=c_impact)
            b_gold = "s0" if starts_low else "s3"
            c_gold = "s3" if starts_low else "s0"
            qb = "Rate the incident severity on the four-level ordinal scale."
            qp = "Assign the appropriate ordered severity tier based on the rubric and observed impact."
        elif sub == 1:
            # Security vulnerability exposure rubric: moderate (s1) vs critical (s3)
            starts_mod = (i % 2 == 0)
            b_vuln = "Authenticated low-privilege read-only info leak of non-sensitive server version header; requires valid corporate VPN." if starts_mod else "Unauthenticated remote code execution (RCE) as root on public internet-facing API with active exploit observed."
            c_vuln = "Unauthenticated remote code execution (RCE) as root on public internet-facing API with active exploit observed." if starts_mod else "Authenticated low-privilege read-only info leak of non-sensitive server version header; requires valid corporate VPN."
            base_state = {
                "advisory_id": f"{'SEC' if split == 'sealed_gate' else 'CSEC'}-{200 + i}",
                "rubric": "low = theoretical/no exploit; moderate = authenticated minor info leak; high = privilege escalation or PII leak; critical = unauthenticated RCE or active mass compromise.",
                "finding": b_vuln,
            }
            cf_state = dict(base_state, finding=c_vuln)
            b_gold = "s1" if starts_mod else "s3"
            c_gold = "s3" if starts_mod else "s1"
            qb = "Score the security risk severity of this finding on the ordered scale."
            qp = "Evaluate the vulnerability severity tier according to the security rubric."
        else:
            # Credit / fraud risk tier: low (s0) vs high (s2)
            starts_low = (i % 2 == 0)
            b_sig = "Established 4-year customer, matching billing/IP country, 3DS verified, $38 normal repeat purchase." if starts_low else "Brand-new account, mismatched proxy IP and card country, 5 failed CVV attempts followed by $4,800 high-risk digital gift-card order."
            c_sig = "Brand-new account, mismatched proxy IP and card country, 5 failed CVV attempts followed by $4,800 high-risk digital gift-card order." if starts_low else "Established 4-year customer, matching billing/IP country, 3DS verified, $38 normal repeat purchase."
            base_state = {
                "tx_id": f"{'TX' if split == 'sealed_gate' else 'CTX'}-{600 + i}",
                "rubric": "low = trusted verified repeat buyer; moderate = mild velocity anomaly; high = strong multi-signal fraud indicators; critical = confirmed stolen credential or chargeback ring.",
                "risk_signals": b_sig,
            }
            cf_state = dict(base_state, risk_signals=c_sig)
            b_gold = "s0" if starts_low else "s2"
            c_gold = "s2" if starts_low else "s0"
            qb = "Rate the transaction fraud risk level on the four-tier ordinal scale."
            qp = "Score the fraud risk tier for this transaction using the provided rubric."

        rows.extend(
            _make_family_rows(
                family_id=fid,
                area="ordinal_scoring",
                kind="score",
                split=split,
                base_state=base_state,
                cf_state=cf_state,
                base_question=qb,
                para_question=qp,
                choice_texts=base_scale,
                rename_choice_texts=rename_scale,
                base_gold_id=b_gold,
                cf_gold_id=c_gold,
            )
        )
    return rows


def build_split_rows(*, split: str, per_area: int, seed: int = 20261202) -> list[dict[str, Any]]:
    prefix = "gate" if split == "sealed_gate" else "cal"
    out: list[dict[str, Any]] = []
    out.extend(_build_routing_families(n=per_area, split=split, prefix=prefix, seed=seed))
    out.extend(_build_abstention_families(n=per_area, split=split, prefix=prefix, seed=seed))
    out.extend(_build_evidence_grounding_families(n=per_area, split=split, prefix=prefix, seed=seed))
    out.extend(_build_negation_families(n=per_area, split=split, prefix=prefix, seed=seed))
    out.extend(_build_ordinal_scoring_families(n=per_area, split=split, prefix=prefix, seed=seed))
    return out


# ---------------------------------------------------------------------------
# 2. Pure Invariance, Repeatability, Reliability, Risk-Coverage & Skill Scorer
# ---------------------------------------------------------------------------


def _tv_distance(p: np.ndarray, q: np.ndarray) -> float:
    return float(0.5 * np.sum(np.abs(p - q)))


def _js_divergence_bits(p: np.ndarray, q: np.ndarray, eps: float = 1e-12) -> float:
    p_c = np.clip(p, eps, 1.0)
    p_c = p_c / np.sum(p_c)
    q_c = np.clip(q, eps, 1.0)
    q_c = q_c / np.sum(q_c)
    m = 0.5 * (p_c + q_c)
    return max(0.0, 0.5 * (float(np.sum(p_c * np.log2(p_c / m))) + float(np.sum(q_c * np.log2(q_c / m)))))


def _brier_multiclass(p: np.ndarray, gold_idx: int) -> float:
    y = np.zeros_like(p)
    y[gold_idx] = 1.0
    return float(np.sum((p - y) ** 2))


def map_slot_probs_to_choice_ids(
    slot_probs: Mapping[str, float],
    slot_to_choice_id: Mapping[str, str],
) -> dict[str, float]:
    """Map predicted slot-keyed probabilities onto canonical invariant `choice_id`s."""
    mapped: dict[str, float] = {}
    for slot, cid in slot_to_choice_id.items():
        mapped[str(cid)] = max(0.0, float(slot_probs.get(slot, 0.0)))
    tot = sum(mapped.values())
    if tot > 0.0:
        return {k: v / tot for k, v in mapped.items()}
    n = max(1, len(mapped))
    return {k: 1.0 / n for k in mapped}


def compute_reliability_curve(
    confs: Sequence[float],
    correct: Sequence[int],
    n_bins: int = 10,
) -> list[dict[str, Any]]:
    """Compute 10-bin reliability curve [{bin_lo, bin_hi, n, mean_conf, empirical_acc, gap}]."""
    c_arr = np.asarray(confs, dtype=np.float64)
    y_arr = np.asarray(correct, dtype=np.float64)
    bins: list[dict[str, Any]] = []
    for b in range(n_bins):
        lo = b / n_bins
        hi = (b + 1) / n_bins
        mask = (c_arr >= lo) & (c_arr <= hi if b == n_bins - 1 else c_arr < hi)
        cnt = int(np.sum(mask))
        if cnt == 0:
            bins.append({"bin_lo": round(lo, 2), "bin_hi": round(hi, 2), "n": 0, "mean_conf": None, "empirical_acc": None, "gap": None})
        else:
            mc = float(np.mean(c_arr[mask]))
            ea = float(np.mean(y_arr[mask]))
            bins.append({
                "bin_lo": round(lo, 2),
                "bin_hi": round(hi, 2),
                "n": cnt,
                "mean_conf": round(mc, 4),
                "empirical_acc": round(ea, 4),
                "gap": round(abs(mc - ea), 4),
            })
    return bins


def compute_risk_coverage(
    confs: Sequence[float],
    correct: Sequence[int],
    coverages: Sequence[float] = COVERAGE_POINTS,
) -> dict[str, Any]:
    """Operational selective prediction risk at matched coverage / escalation rates + AURC."""
    n = len(confs)
    if n == 0:
        return {"aurc": 0.0, "at_coverage": {}}
    order = np.argsort(-np.asarray(confs, dtype=np.float64), kind="mergesort")
    errs = 1.0 - np.asarray(correct, dtype=np.float64)[order]
    cum_errs = np.cumsum(errs)
    ks = np.arange(1, n + 1, dtype=np.float64)
    risks_all = cum_errs / ks
    aurc = float(np.mean(risks_all))
    at_cov: dict[str, dict[str, float]] = {}
    for cov in coverages:
        k = max(1, min(n, int(round(cov * n))))
        at_cov[f"{int(round(cov * 100))}%"] = {
            "coverage": round(k / n, 4),
            "escalation_rate": round(1.0 - k / n, 4),
            "risk_error_rate": round(float(risks_all[k - 1]), 5),
            "selective_acc": round(1.0 - float(risks_all[k - 1]), 5),
        }
    return {"aurc": round(aurc, 5), "at_coverage": at_cov}


def _score_family(
    fam_rows: Sequence[Mapping[str, Any]],
    preds_by_id: Mapping[str, Mapping[str, float]],
) -> dict[str, Any]:
    by_vid = {str(r.get("view_id") or r.get("view_type")): r for r in fam_rows}
    base_row = by_vid["base"]
    cids = sorted({str(c) for c in base_row["slot_to_choice_id"].values()})
    cid_to_idx = {c: i for i, c in enumerate(cids)}

    def _vec(vid: str) -> np.ndarray | None:
        r = by_vid.get(vid)
        if r is None or str(r["id"]) not in preds_by_id:
            return None
        pm = preds_by_id[str(r["id"])]
        v = np.array([max(0.0, float(pm.get(c, 0.0))) for c in cids], dtype=np.float64)
        s = float(np.sum(v))
        return v / s if s > 0.0 else np.full(len(cids), 1.0 / len(cids), dtype=np.float64)

    p_base = _vec("base")
    assert p_base is not None, f"Missing base prediction for {base_row['id']}"
    base_gold = cid_to_idx[str(base_row["gold_id"])]
    base_pred = int(np.argmax(p_base))
    base_conf = float(np.max(p_base))

    # Exact repeatability
    p_rep = _vec("repeat_base")
    rep_flip = int(int(np.argmax(p_rep)) != base_pred) if p_rep is not None else 0
    rep_tv = _tv_distance(p_base, p_rep) if p_rep is not None else 0.0
    rep_max_diff = float(np.max(np.abs(p_base - p_rep))) if p_rep is not None else 0.0

    # 4-perm order views
    perm_vecs = [v for vid in SHUFFLE_VIEW_IDS if (v := _vec(vid)) is not None]
    perm_preds = [int(np.argmax(v)) for v in perm_vecs]
    order_flip = int(len(set(perm_preds)) > 1)
    max_tv = 0.0
    max_js = 0.0
    for i in range(len(perm_vecs)):
        for j in range(i + 1, len(perm_vecs)):
            max_tv = max(max_tv, _tv_distance(perm_vecs[i], perm_vecs[j]))
            max_js = max(max_js, _js_divergence_bits(perm_vecs[i], perm_vecs[j]))

    p_o4 = np.mean(np.stack(perm_vecs, axis=0), axis=0)
    o4_pred = int(np.argmax(p_o4))
    o4_conf = float(np.max(p_o4))
    acc_o1_base = int(base_pred == base_gold)
    acc_o1_mean = float(np.mean([int(p == base_gold) for p in perm_preds]))
    acc_o4 = int(o4_pred == base_gold)
    brier_o1_base = _brier_multiclass(p_base, base_gold)
    brier_o4 = _brier_multiclass(p_o4, base_gold)
    tv_o1_o4 = float(np.mean([_tv_distance(v, p_o4) for v in perm_vecs]))

    # Option rename
    p_ren = _vec("option_rename")
    ren_flip = int(int(np.argmax(p_ren)) != base_pred) if p_ren is not None else 0
    ren_tv = _tv_distance(p_base, p_ren) if p_ren is not None else 0.0
    ren_max_drift = float(np.max(np.abs(p_base - p_ren))) if p_ren is not None else 0.0

    # UUID noise + neutral distractor
    p_uuid = _vec("uuid_noise")
    uuid_flip = int(int(np.argmax(p_uuid)) != base_pred) if p_uuid is not None else 0
    uuid_tv = _tv_distance(p_base, p_uuid) if p_uuid is not None else 0.0
    uuid_max_drift = float(np.max(np.abs(p_base - p_uuid))) if p_uuid is not None else 0.0

    # Paraphrase
    p_para = _vec("paraphrase")
    para_flip = int(int(np.argmax(p_para)) != base_pred) if p_para is not None else 0
    para_tv = _tv_distance(p_base, p_para) if p_para is not None else 0.0
    para_max_drift = float(np.max(np.abs(p_base - p_para))) if p_para is not None else 0.0

    # Counterfactual
    cf_row = by_vid.get("counterfactual")
    p_cf = _vec("counterfactual")
    if cf_row is not None and p_cf is not None:
        cf_gold = cid_to_idx[str(cf_row["gold_id"])]
        cf_pred = int(np.argmax(p_cf))
        cf_any_flip = int(cf_pred != base_pred)
        cf_target_ok = int(cf_pred == cf_gold)
        cf_both_ok = int(base_pred == base_gold and cf_pred == cf_gold)
        cf_gold_shift = float(p_cf[cf_gold] - p_base[cf_gold])
    else:
        cf_any_flip = cf_target_ok = cf_both_ok = 0
        cf_gold_shift = 0.0

    k = len(cids)
    return {
        "family_id": str(base_row["family_id"]),
        "area": str(base_row.get("area") or base_row.get("slice", "unknown")),
        "kind": str(base_row.get("kind", "choice")),
        "n_classes": k,
        "repeat_flip": rep_flip,
        "repeat_tv": rep_tv,
        "repeat_max_diff": rep_max_diff,
        "order_flip": order_flip,
        "order_max_tv": max_tv,
        "order_max_js": max_js,
        "acc_o1_base": acc_o1_base,
        "acc_o1_mean": acc_o1_mean,
        "acc_o4": acc_o4,
        "conf_o1_base": base_conf,
        "conf_o4": o4_conf,
        "brier_o1_base": brier_o1_base,
        "brier_o4": brier_o4,
        "tv_o1_o4": tv_o1_o4,
        "rename_flip": ren_flip,
        "rename_tv": ren_tv,
        "rename_max_drift": ren_max_drift,
        "uuid_flip": uuid_flip,
        "uuid_tv": uuid_tv,
        "uuid_max_drift": uuid_max_drift,
        "para_flip": para_flip,
        "para_tv": para_tv,
        "para_max_drift": para_max_drift,
        "cf_any_flip": cf_any_flip,
        "cf_target_ok": cf_target_ok,
        "cf_both_ok": cf_both_ok,
        "cf_gold_shift": cf_gold_shift,
    }


def _aggregate_group(
    fam_metrics: Sequence[Mapping[str, Any]],
    rows: Sequence[Mapping[str, Any]],
    preds_by_id: Mapping[str, Mapping[str, float]],
    *,
    include_reliability: bool = False,
) -> dict[str, Any]:
    if not fam_metrics:
        return {"n_families": 0, "n_rows": 0}

    def _mean(k: str) -> float:
        return float(np.mean([m[k] for m in fam_metrics]))

    def _max(k: str) -> float:
        return float(np.max([m[k] for m in fam_metrics]))

    def _p95(k: str) -> float:
        return float(np.percentile([m[k] for m in fam_metrics], 95))

    probs_all: list[list[float]] = []
    targets_all: list[list[float]] = []
    qtypes_all: list[int] = []
    briers_all: list[float] = []
    briers_unif: list[float] = []
    nlls_all: list[float] = []
    hits_all: list[int] = []
    confs_all: list[float] = []
    chance_all: list[float] = []

    for r in rows:
        rid = str(r["id"])
        if rid not in preds_by_id:
            continue
        cids = sorted({str(c) for c in r["slot_to_choice_id"].values()})
        k = len(cids)
        pm = preds_by_id[rid]
        v = np.array([max(0.0, float(pm.get(c, 0.0))) for c in cids], dtype=np.float64)
        s = float(np.sum(v))
        v = v / s if s > 0.0 else np.full(k, 1.0 / k, dtype=np.float64)
        gidx = cids.index(str(r["gold_id"]))
        probs_all.append(v.tolist())
        targets_all.append([1.0 if i == gidx else 0.0 for i in range(k)])
        qtypes_all.append(KIND_TO_TYPE_ID.get(str(r.get("kind", "choice")), 0))
        briers_all.append(_brier_multiclass(v, gidx))
        briers_unif.append(1.0 - 1.0 / k)  # exact uniform multiclass Brier = (1 - 1/K)
        nlls_all.append(float(-math.log(max(float(v[gidx]), 1e-12))))
        hits_all.append(int(int(np.argmax(v)) == gidx))
        confs_all.append(float(np.max(v)))
        chance_all.append(1.0 / k)

    ev = evaluate_predictions(probs_all, targets_all, qtypes_all) if probs_all else {}
    acc_all = float(np.mean(hits_all)) if hits_all else 0.0
    chance_mean = float(np.mean(chance_all)) if chance_all else 0.25
    norm_acc_skill = (acc_all - chance_mean) / max(1e-9, 1.0 - chance_mean)
    brier_all = float(np.mean(briers_all)) if briers_all else 0.0
    brier_unif_mean = float(np.mean(briers_unif)) if briers_unif else 0.75
    brier_skill = 1.0 - (brier_all / max(1e-9, brier_unif_mean))

    acc_o1_base = _mean("acc_o1_base")
    acc_o1_4 = _mean("acc_o1_mean")
    acc_o4 = _mean("acc_o4")
    brier_o1 = _mean("brier_o1_base")
    brier_o4 = _mean("brier_o4")

    rc_o1 = compute_risk_coverage([m["conf_o1_base"] for m in fam_metrics], [m["acc_o1_base"] for m in fam_metrics])
    rc_o4 = compute_risk_coverage([m["conf_o4"] for m in fam_metrics], [m["acc_o4"] for m in fam_metrics])

    res: dict[str, Any] = {
        "n_families": len(fam_metrics),
        "n_rows": len(probs_all),
        "repeat_top_flip_rate": round(_mean("repeat_flip"), 6),
        "repeat_max_tv": round(_max("repeat_tv"), 6),
        "repeat_max_prob_diff": round(_max("repeat_max_diff"), 6),
        "order_flip_rate": round(_mean("order_flip"), 5),
        "order_max_tv_mean": round(_mean("order_max_tv"), 5),
        "order_max_tv_p95": round(_p95("order_max_tv"), 5),
        "order_max_js_mean": round(_mean("order_max_js"), 5),
        "acc_o1_base": round(acc_o1_base, 5),
        "acc_o1_mean_4perm": round(acc_o1_4, 5),
        "acc_o4": round(acc_o4, 5),
        "o4_minus_o1_acc_pp": round((acc_o4 - acc_o1_4) * 100.0, 3),
        "brier_o1_base": round(brier_o1, 5),
        "brier_o4": round(brier_o4, 5),
        "o1_minus_o4_brier": round(brier_o1 - brier_o4, 5),
        "mean_tv_o1_vs_o4": round(_mean("tv_o1_o4"), 5),
        "rename_flip_rate": round(_mean("rename_flip"), 5),
        "rename_mean_tv": round(_mean("rename_tv"), 5),
        "rename_max_prob_drift_mean": round(_mean("rename_max_drift"), 5),
        "rename_max_prob_drift_p95": round(_p95("rename_max_drift"), 5),
        "uuid_flip_rate": round(_mean("uuid_flip"), 5),
        "uuid_mean_tv": round(_mean("uuid_tv"), 5),
        "uuid_max_prob_drift_mean": round(_mean("uuid_max_drift"), 5),
        "uuid_max_prob_drift_p95": round(_p95("uuid_max_drift"), 5),
        "paraphrase_flip_rate": round(_mean("para_flip"), 5),
        "paraphrase_mean_tv": round(_mean("para_tv"), 5),
        "paraphrase_max_prob_drift_mean": round(_mean("para_max_drift"), 5),
        "paraphrase_max_prob_drift_p95": round(_p95("para_max_drift"), 5),
        "cf_any_flip_rate": round(_mean("cf_any_flip"), 5),
        "cf_target_acc": round(_mean("cf_target_ok"), 5),
        "cf_both_correct_flip_rate": round(_mean("cf_both_ok"), 5),
        "cf_mean_gold_shift": round(_mean("cf_gold_shift"), 5),
        "acc_all": round(acc_all, 5),
        "normalized_acc_skill": round(norm_acc_skill, 5),
        "brier_all": round(brier_all, 5),
        "brier_skill_score": round(brier_skill, 5),
        "ece_all": round(float(ev.get("ece", 0.0)), 5),
        "nll_all": round(float(np.mean(nlls_all)) if nlls_all else 0.0, 5),
        "risk_coverage_o1": rc_o1,
        "risk_coverage_o4": rc_o4,
    }
    if include_reliability:
        res["reliability_curve_10bin"] = compute_reliability_curve(confs_all, hits_all, n_bins=10)
    return res


def evaluate_preregistered_gates(overall: Mapping[str, Any]) -> dict[str, Any]:
    th = PREREGISTERED_GATES_V1["thresholds"]
    checks = [
        ("repeat_top_flip_rate", overall["repeat_top_flip_rate"], f"<= {th['repeat_top_flip_rate_max']}", overall["repeat_top_flip_rate"] <= th["repeat_top_flip_rate_max"]),
        ("repeat_max_tv", overall["repeat_max_tv"], f"<= {th['repeat_max_tv_max']}", overall["repeat_max_tv"] <= th["repeat_max_tv_max"]),
        ("order_flip_rate", overall["order_flip_rate"], f"<= {th['order_flip_rate_max']}", overall["order_flip_rate"] <= th["order_flip_rate_max"]),
        ("rename_flip_rate", overall["rename_flip_rate"], f"<= {th['rename_flip_rate_max']}", overall["rename_flip_rate"] <= th["rename_flip_rate_max"]),
        ("uuid_flip_rate", overall["uuid_flip_rate"], f"<= {th['uuid_flip_rate_max']}", overall["uuid_flip_rate"] <= th["uuid_flip_rate_max"]),
        ("paraphrase_flip_rate", overall["paraphrase_flip_rate"], f"<= {th['paraphrase_flip_rate_max']}", overall["paraphrase_flip_rate"] <= th["paraphrase_flip_rate_max"]),
        ("cf_both_correct_flip_rate", overall["cf_both_correct_flip_rate"], f">= {th['cf_both_correct_flip_rate_min']}", overall["cf_both_correct_flip_rate"] >= th["cf_both_correct_flip_rate_min"]),
        ("cf_any_flip_rate", overall["cf_any_flip_rate"], f">= {th['cf_any_flip_rate_min']}", overall["cf_any_flip_rate"] >= th["cf_any_flip_rate_min"]),
        ("o4_minus_o1_abs_acc_gap_pp", abs(overall["o4_minus_o1_acc_pp"]), f"<= {th['o4_minus_o1_abs_acc_gap_pp_max']}", abs(overall["o4_minus_o1_acc_pp"]) <= th["o4_minus_o1_abs_acc_gap_pp_max"]),
        ("ece_all", overall["ece_all"], f"<= {th['ece_all_max']}", overall["ece_all"] <= th["ece_all_max"]),
    ]
    all_pass = all(ok for _, _, _, ok in checks)
    return {
        "verdict": "GO" if all_pass else "NO-GO",
        "passed_count": sum(int(ok) for _, _, _, ok in checks),
        "total_checks": len(checks),
        "checks": [{"gate": g, "value": v, "threshold": t, "passed": bool(ok)} for g, v, t, ok in checks],
    }


def score_invariance_predictions(
    rows: Sequence[Mapping[str, Any]],
    preds_by_id: Mapping[str, Mapping[str, float]],
) -> dict[str, Any]:
    """Compute overall, per-area, per-mode (`choice`/`noul`/`score`), and per-family failure diagnostics."""
    by_family: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for r in rows:
        by_family[str(r["family_id"])].append(r)

    fam_all: list[dict[str, Any]] = []
    fam_by_area: dict[str, list[dict[str, Any]]] = defaultdict(list)
    rows_by_area: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    fam_by_mode: dict[str, list[dict[str, Any]]] = defaultdict(list)
    rows_by_mode: dict[str, list[Mapping[str, Any]]] = defaultdict(list)

    for fid in sorted(by_family):
        frows = by_family[fid]
        fm = _score_family(frows, preds_by_id)
        fam_all.append(fm)
        area = fm["area"]
        mode = fm["kind"]
        fam_by_area[area].append(fm)
        rows_by_area[area].extend(frows)
        fam_by_mode[mode].append(fm)
        rows_by_mode[mode].extend(frows)

    overall = _aggregate_group(fam_all, rows, preds_by_id, include_reliability=True)
    by_area = {a: _aggregate_group(fam_by_area[a], rows_by_area[a], preds_by_id) for a in sorted(fam_by_area)}
    by_mode = {m: _aggregate_group(fam_by_mode[m], rows_by_mode[m], preds_by_id) for m in sorted(fam_by_mode)}

    # Per-case forensics (never hide individual failures behind averages!)
    worst_order = sorted([f for f in fam_all if f["order_flip"]], key=lambda x: -x["order_max_tv"])[:15]
    worst_rename = sorted([f for f in fam_all if f["rename_flip"]], key=lambda x: -x["rename_tv"])[:15]
    worst_uuid = sorted([f for f in fam_all if f["uuid_flip"] or f["uuid_tv"] > 0.05], key=lambda x: -x["uuid_tv"])[:15]
    failed_cf = sorted([f for f in fam_all if not f["cf_both_ok"]], key=lambda x: x["cf_gold_shift"])[:20]

    return {
        "overall": overall,
        "gates": evaluate_preregistered_gates(overall),
        "by_area": by_area,
        "by_mode": by_mode,
        "forensics": {
            "n_order_flip_families": sum(f["order_flip"] for f in fam_all),
            "n_rename_flip_families": sum(f["rename_flip"] for f in fam_all),
            "n_uuid_flip_families": sum(f["uuid_flip"] for f in fam_all),
            "n_para_flip_families": sum(f["para_flip"] for f in fam_all),
            "n_cf_failed_families": sum(1 - f["cf_both_ok"] for f in fam_all),
            "worst_order_flip_families": [{"family_id": f["family_id"], "area": f["area"], "order_max_tv": round(f["order_max_tv"], 4)} for f in worst_order],
            "worst_rename_flip_families": [{"family_id": f["family_id"], "area": f["area"], "rename_tv": round(f["rename_tv"], 4)} for f in worst_rename],
            "worst_uuid_drift_families": [{"family_id": f["family_id"], "area": f["area"], "uuid_flip": f["uuid_flip"], "uuid_tv": round(f["uuid_tv"], 4)} for f in worst_uuid],
            "failed_counterfactual_families": [{"family_id": f["family_id"], "area": f["area"], "base_ok": f["acc_o1_base"], "cf_ok": f["cf_target_ok"], "cf_shift": round(f["cf_gold_shift"], 4)} for f in failed_cf],
        },
        "per_family": fam_all,
    }


def render_invariance_markdown(report: Mapping[str, Any]) -> str:
    ov = report["metrics"]["overall"]
    gates = report["metrics"]["gates"]
    lines = [
        f"# Diagnostic 1: Sealed Invariance, Repeatability & Counterfactual Report (`{gates['verdict']}`)",
        "",
        f"- **Model:** `{report.get('model_ref')}`",
        f"- **Manifest:** `{report.get('manifest')}` (`{ov['n_families']}` families / `{ov['n_rows']}` rows, elapsed `{report.get('elapsed_sec')}s`)",
        f"- **Preregistered Gates:** `{gates['passed_count']}/{gates['total_checks']}` PASS",
        "",
        "## Overall Summary (`o1` vs offline `o4`)",
        "",
        "| Metric | Value |",
        "|---|---:|",
        f"| Exact Repeatability (Flip Rate / Max TV / Max Diff) | `{ov['repeat_top_flip_rate']*100:.2f}%` / `{ov['repeat_max_tv']:.6f}` / `{ov['repeat_max_prob_diff']:.6f}` |",
        f"| Choice-Order Flip Rate (4 perms) / Max TV (mean/p95) / Max JS | **{ov['order_flip_rate']*100:.2f}%** / `{ov['order_max_tv_mean']:.4f}` (`{ov['order_max_tv_p95']:.4f}`) / `{ov['order_max_js_mean']:.4f}b` |",
        f"| Accuracy (`o1` 4-perm mean -> offline `o4`) | `{ov['acc_o1_mean_4perm']*100:.2f}%` -> `{ov['acc_o4']*100:.2f}%` (**`{ov['o4_minus_o1_acc_pp']:+.2f}pp`**) |",
        f"| Option Rename Flip Rate / Mean TV / Max Drift (mean/p95) | **{ov['rename_flip_rate']*100:.2f}%** / `{ov['rename_mean_tv']:.4f}` / `{ov['rename_max_prob_drift_mean']:.4f}` (`{ov['rename_max_prob_drift_p95']:.4f}`) |",
        f"| UUID + Neutral Distractor Flip Rate / Mean TV / Max Drift | **{ov['uuid_flip_rate']*100:.2f}%** / `{ov['uuid_mean_tv']:.4f}` / `{ov['uuid_max_prob_drift_mean']:.4f}` (`{ov['uuid_max_prob_drift_p95']:.4f}`) |",
        f"| Paraphrase Flip Rate / Mean TV / Max Drift | **{ov['paraphrase_flip_rate']*100:.2f}%** / `{ov['paraphrase_mean_tv']:.4f}` / `{ov['paraphrase_max_prob_drift_mean']:.4f}` |",
        f"| Counterfactual Any-Flip / Target Acc / Both-OK (Δp) | `{ov['cf_any_flip_rate']*100:.2f}%` / `{ov['cf_target_acc']*100:.2f}%` / **{ov['cf_both_correct_flip_rate']*100:.2f}%** (`{ov['cf_mean_gold_shift']:+.4f}`) |",
        f"| Calibration (Acc / Norm Skill / Brier / Brier Skill / ECE / NLL) | `{ov['acc_all']*100:.2f}%` / `{ov['normalized_acc_skill']:.3f}` / `{ov['brier_all']:.4f}` / `{ov['brier_skill_score']:.3f}` / `{ov['ece_all']:.4f}` / `{ov['nll_all']:.4f}` |",
        f"| Operational Risk AURC (`o1` vs `o4`) | `{ov['risk_coverage_o1']['aurc']:.5f}` vs `{ov['risk_coverage_o4']['aurc']:.5f}` |",
        "",
        "## Operational Risk at Matched Coverage / Escalation (`o1` vs `o4`)",
        "",
        "| Coverage (Escalation) | `o1` Risk (Error) | `o4` Risk (Error) | `o1` Selective Acc | `o4` Selective Acc |",
        "|---|---:|---:|---:|---:|",
    ]
    for cov_k in ("100%", "90%", "80%", "70%", "50%"):
        r1 = ov["risk_coverage_o1"]["at_coverage"][cov_k]
        r4 = ov["risk_coverage_o4"]["at_coverage"][cov_k]
        lines.append(
            f"| `{cov_k}` (esc `{r1['escalation_rate']*100:.0f}%`) | `{r1['risk_error_rate']*100:.2f}%` | `{r4['risk_error_rate']*100:.2f}%` | "
            f"`{r1['selective_acc']*100:.2f}%` | `{r4['selective_acc']*100:.2f}%` |"
        )

    lines.extend([
        "",
        "## Breakdown by Typed Mode (`choice` / `noul` / `score`)",
        "",
        "| Mode | Fams | Order Flip | Rename Flip | UUID Flip | Para Flip | CF Both-OK | `o1->o4` Acc | Norm Skill | Brier | ECE |",
        "|---|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|",
    ])
    for mode, m in sorted((report["metrics"].get("by_mode") or {}).items()):
        lines.append(
            f"| `{mode}` | {m['n_families']} | {m['order_flip_rate']*100:.1f}% | {m['rename_flip_rate']*100:.1f}% | "
            f"{m['uuid_flip_rate']*100:.1f}% | {m['paraphrase_flip_rate']*100:.1f}% | {m['cf_both_correct_flip_rate']*100:.1f}% | "
            f"{m['acc_o1_mean_4perm']*100:.1f}%->{m['acc_o4']*100:.1f}% ({m['o4_minus_o1_acc_pp']:+.1f}pp) | "
            f"{m['normalized_acc_skill']:.3f} | {m['brier_all']:.4f} | {m['ece_all']:.4f} |"
        )

    lines.extend([
        "",
        "## Breakdown by Failure Area",
        "",
        "| Area | Mode | Fams | Order Flip | Rename Flip | UUID Flip | Para Flip | CF Both-OK | `o1->o4` Acc | Norm Skill | Brier | ECE |",
        "|---|---|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|",
    ])
    area_mode = {"routing": "choice", "ambiguous_abstention": "choice", "evidence_grounding": "choice", "negation": "noul", "ordinal_scoring": "score"}
    for area, m in sorted((report["metrics"].get("by_area") or {}).items()):
        lines.append(
            f"| `{area}` | `{area_mode.get(area, '?')}` | {m['n_families']} | {m['order_flip_rate']*100:.1f}% | "
            f"{m['rename_flip_rate']*100:.1f}% | {m['uuid_flip_rate']*100:.1f}% | {m['paraphrase_flip_rate']*100:.1f}% | "
            f"{m['cf_both_correct_flip_rate']*100:.1f}% | "
            f"{m['acc_o1_mean_4perm']*100:.1f}%->{m['acc_o4']*100:.1f}% ({m['o4_minus_o1_acc_pp']:+.1f}pp) | "
            f"{m['normalized_acc_skill']:.3f} | {m['brier_all']:.4f} | {m['ece_all']:.4f} |"
        )
    lines.append("")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# 3. Model Inference Runner (Herb-150M v1.1.4 / Herb-380M v3 / Optional LoRA)
# ---------------------------------------------------------------------------


def extract_slot_probs_from_answer(
    ans: Mapping[str, Any],
    kind: str,
    options: Mapping[str, Any],
) -> dict[str, float]:
    """Extract slot-keyed probabilities from `HerbForDecisions.ask_many` across choice/noul/score."""
    if kind == "noul":
        if "noul" in ans:
            p_t = max(0.0, min(1.0, float(ans["noul"])))
        elif isinstance(ans.get("probabilities"), Mapping) and "true" in ans["probabilities"]:
            p_t = max(0.0, min(1.0, float(ans["probabilities"]["true"])))
        else:
            p_t = 0.5
        return {"false": 1.0 - p_t, "true": p_t}
    raw_probs = dict(ans.get("probabilities") or {})
    if kind == "score":
        # HerbForDecisions.ask_many keys `score` probabilities by ordinal index strings ("0","1",...)
        out: dict[str, float] = {}
        for i, lk in enumerate(options.keys()):
            if lk in raw_probs:
                out[lk] = float(raw_probs[lk])
            elif str(i) in raw_probs:
                out[lk] = float(raw_probs[str(i)])
        return out
    return {str(k): float(v) for k, v in raw_probs.items()}


def predict_rows_with_herb(
    rows: Sequence[Mapping[str, Any]],
    *,
    model_ref: str,
    revision: str | None = None,
    lora_adapter: str | None = None,
    device: str = "cuda",
    dtype: str = "bfloat16",
    progress_every: int = 300,
) -> dict[str, dict[str, float]]:
    """Run one-pass (`orders=1`) inference on every row and align probabilities by `choice_id`."""
    apply_spark_triton_guard()
    import torch
    from transformers import AutoModelForMultipleChoice

    torch_dtype = getattr(torch, dtype) if isinstance(dtype, str) else dtype
    load_kw: dict[str, Any] = {"trust_remote_code": True, "dtype": torch_dtype}
    if revision:
        load_kw["revision"] = revision
    model = AutoModelForMultipleChoice.from_pretrained(model_ref, **load_kw).to(device).eval()

    if lora_adapter:
        from safetensors.torch import load_file

        apath = Path(lora_adapter)
        if apath.is_dir() and (apath / "adapter_config.json").is_file():
            from peft import PeftModel

            model = PeftModel.from_pretrained(model, str(apath)).merge_and_unload().to(device).eval()
        else:
            sd = load_file(str(apath), device="cpu")
            model.load_state_dict(sd, strict=False)

    preds: dict[str, dict[str, float]] = {}
    t0 = time.perf_counter()
    with torch.no_grad():
        for idx, row in enumerate(rows, 1):
            kind = str(row.get("kind", "choice")).lower()
            qspec: dict[str, Any] = {"type": kind, "instructions": str(row["question"])}
            if kind == "choice":
                qspec["options"] = dict(row["options"])
            elif kind == "score":
                qspec["levels"] = list(row["options"].keys())
            ans_raw = model.ask_many(row["state"], [qspec], orders=1)
            ans = (ans_raw[0] if isinstance(ans_raw, list) and ans_raw else (ans_raw.get("q") if isinstance(ans_raw, Mapping) else {})) or {}
            slot_probs = extract_slot_probs_from_answer(ans, kind, row["options"])
            preds[str(row["id"])] = map_slot_probs_to_choice_ids(slot_probs, row["slot_to_choice_id"])
            if progress_every > 0 and (idx % progress_every == 0 or idx == len(rows)):
                print(
                    f"[eval_invariance_stress_v1] {idx}/{len(rows)} ({time.perf_counter() - t0:.1f}s)",
                    flush=True,
                )
    return preds


def mint_sealed_gate_bundle(
    out_dir: Path,
    *,
    per_area_gate: int = 50,
    per_area_cal: int = 10,
    seed: int = 20261202,
) -> dict[str, Any]:
    """Mint source-disjoint `sealed_gate.jsonl`, `calibration_split.jsonl`, and `preregistered_thresholds.json`."""
    out_dir = out_dir.expanduser()
    out_dir.mkdir(parents=True, exist_ok=True)
    gate_rows = build_split_rows(split="sealed_gate", per_area=per_area_gate, seed=seed)
    cal_rows = build_split_rows(split="calibration_split", per_area=per_area_cal, seed=seed)

    # Assert strict family_id and row-id disjointness
    gate_fids = {r["family_id"] for r in gate_rows}
    cal_fids = {r["family_id"] for r in cal_rows}
    assert gate_fids.isdisjoint(cal_fids), "Calibration and sealed gate family_ids must be strictly disjoint"

    gate_path = out_dir / "sealed_gate.jsonl"
    cal_path = out_dir / "calibration_split.jsonl"
    prereg_path = out_dir / "preregistered_thresholds.json"

    gate_path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in gate_rows) + "\n", encoding="utf-8")
    cal_path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in cal_rows) + "\n", encoding="utf-8")

    prereg_payload = dict(PREREGISTERED_GATES_V1)
    prereg_payload["sealed_gate_sha256"] = hashlib.sha256(gate_path.read_bytes()).hexdigest()
    prereg_payload["calibration_split_sha256"] = hashlib.sha256(cal_path.read_bytes()).hexdigest()
    prereg_payload["sealed_gate_families"] = len(gate_fids)
    prereg_payload["sealed_gate_rows"] = len(gate_rows)
    prereg_payload["calibration_families"] = len(cal_fids)
    prereg_payload["calibration_rows"] = len(cal_rows)
    prereg_path.write_text(json.dumps(prereg_payload, indent=2) + "\n", encoding="utf-8")
    return prereg_payload


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Diagnostic 1: Sealed Invariance, Repeatability & Counterfactual Suite (#1300).")
    ap.add_argument("--mint-sealed-gate-dir", type=Path, default=None, help="Mint sealed_gate.jsonl + calibration_split.jsonl + preregistered_thresholds.json here.")
    ap.add_argument("--per-area-gate", type=int, default=50)
    ap.add_argument("--per-area-cal", type=int, default=10)
    ap.add_argument("--seed", type=int, default=20261202)
    ap.add_argument("--update-firewall", action="store_true", help="Rebuild ~/bucket/eval_harness/eval_firewall_v1.json.")
    ap.add_argument("--bucket-root", type=Path, default=Path("~/bucket").expanduser())
    ap.add_argument("--manifest", type=Path, default=None)
    ap.add_argument("--model", type=str, default=None)
    ap.add_argument("--revision", type=str, default=None)
    ap.add_argument("--lora-adapter", type=str, default=None)
    ap.add_argument("--device", type=str, default="cuda")
    ap.add_argument("--dtype", type=str, default="bfloat16")
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--markdown-out", type=Path, default=None)
    return ap


def main(argv: Sequence[str] | None = None) -> int:
    ap = build_arg_parser()
    args = ap.parse_args(argv)

    if args.mint_sealed_gate_dir is not None:
        info = mint_sealed_gate_bundle(
            args.mint_sealed_gate_dir,
            per_area_gate=args.per_area_gate,
            per_area_cal=args.per_area_cal,
            seed=args.seed,
        )
        print(json.dumps({"action": "mint_sealed_gate_bundle", **info}, indent=2), flush=True)

    if args.update_firewall:
        from testforge.eval.eval_firewall import build_firewall_index

        broot = args.bucket_root.expanduser()
        idx = build_firewall_index(broot)
        fw_path = broot / "eval_harness/eval_firewall_v1.json"
        idx.save(fw_path)
        print(
            json.dumps(
                {
                    "action": "update_firewall",
                    "path": str(fw_path),
                    "text_hashes": len(idx.text_hashes),
                    "case_ids": len(idx.case_ids),
                    "eval_invariance_gate_v1": idx.suite_files.get("eval_invariance_gate_v1"),
                    "eval_invariance_cal_v1": idx.suite_files.get("eval_invariance_cal_v1"),
                },
                indent=2,
            ),
            flush=True,
        )

    if args.model is not None:
        manifest_p = args.manifest or (
            (args.mint_sealed_gate_dir.expanduser() / "sealed_gate.jsonl") if args.mint_sealed_gate_dir else None
        )
        if manifest_p is None:
            raise SystemExit("--manifest is required when --model is specified")
        manifest_p = manifest_p.expanduser()
        rows = [json.loads(ln) for ln in manifest_p.read_text(encoding="utf-8").splitlines() if ln.strip()]
        t0 = time.perf_counter()
        preds = predict_rows_with_herb(
            rows,
            model_ref=args.model,
            revision=args.revision,
            lora_adapter=args.lora_adapter,
            device=args.device,
            dtype=args.dtype,
        )
        metrics = score_invariance_predictions(rows, preds)
        report = {
            "schema_version": "invariance_stress_v1",
            "model_ref": f"{args.model}@{args.revision}" if args.revision else args.model,
            "lora_adapter": args.lora_adapter,
            "manifest": str(manifest_p),
            "manifest_sha256": hashlib.sha256(manifest_p.read_bytes()).hexdigest(),
            "elapsed_sec": round(time.perf_counter() - t0, 2),
            "metrics": metrics,
        }
        md = render_invariance_markdown(report)
        print("\n" + md, flush=True)
        if args.out is not None:
            args.out.expanduser().parent.mkdir(parents=True, exist_ok=True)
            args.out.expanduser().write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        if args.markdown_out is not None:
            args.markdown_out.expanduser().parent.mkdir(parents=True, exist_ok=True)
            args.markdown_out.expanduser().write_text(md, encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
