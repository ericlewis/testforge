#!/usr/bin/env python3
"""Phase 2 Failure-Family Pack Generator (`#1295`) with Offline Herb-380M `o4` Targets.

Builds a deterministic, `commercial_clean`, `family_id`-grouped dataset pack
(`~/bucket/data_packs/failure_family_pack_v1/`) targeting Herb's 5 key failure
modes (`arcC`, `router`, `nli4ct`, `entity_other`, `when2call`).

Each family groups invariance-preserving and counterfactual views:
  - `base`: original canonical state + question + ordered slot->text options
  - `choice_shuffle` (`shuffle_1`, `shuffle_2`, `shuffle_3`): non-identity permutations
    re-assigning `(slot_key -> option_text)` so `modeling_herb.py`'s key-sorting
    genuinely reorders option tokens while preserving stable `choice_id` mapping
  - `paraphrase`: semantic-preserving question rewording
  - `uuid_noise`: irrelevant operational UUID / trace-ID / cluster metadata in `state`
  - `counterfactual`: minimal-edit single-fact state flip where `gold_id` MUST flip

Scores all views offline with `Herb-380M v3` (`orders=4`) mapped into canonical
`choice_id` probability space (`p_o4` + `p_o4_base`), enforces strict `family_id`
train/val disjointness, and fails closed against `eval_firewall_v1.json`,
`eval_invariance_gate_v1` (when present), and `SixGramFirewall(n=6)`.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
import random
import re
import sys
import time
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC_ROOT = _REPO_ROOT / "src"
_SCRIPTS_DIR = _REPO_ROOT / "scripts"
for _p in (_SRC_ROOT, _SCRIPTS_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from build_commercial_clean_broad_qa_pack import (  # noqa: E402
    DEFAULT_EVAL_CAL_DIR,
    DEFAULT_FIREWALL_PATH,
    DEFAULT_FIXED1K_PATH,
    EVAL_CAL_SEED_FILES,
    load_fail_closed_firewall,
)
from build_commercial_clean_reasoning_v2_pack import extract_all_row_text_fragments  # noqa: E402
from testforge.data.firewall import SixGramFirewall, strip_template_boilerplate  # noqa: E402
from testforge.eval.di_herb_engine import apply_spark_triton_guard  # noqa: E402
from testforge.eval.eval_firewall import (  # noqa: E402
    EvalFirewallIndex,
    audit_training_rows,
    classify_license_tier,
    file_sha256,
    normalize_text_for_hash,
    text_fingerprint,
)

SLICES: tuple[str, ...] = ("arcC", "router", "nli4ct", "entity_other", "when2call")
SLOT_KEYS: tuple[str, ...] = ("A", "B", "C", "D", "E")
RENAMED_SLOT_KEYS: tuple[str, ...] = ("1", "2", "3", "4", "5")

DEFAULT_OUT_DIR = Path("~/bucket/data_packs/failure_family_pack_v1")
DEFAULT_TEACHER_MODEL = "~/bucket/research/herb_380m_v3_campaign/soup_h380_v3_top3_wise95"
DEFAULT_GATE_GLOB_DIR = Path("~/bucket/eval_harness")
DEFAULT_BROAD_QA_PATH = Path("~/bucket/data_packs/commercial_clean_broad_qa_v1/commercial_clean_broad_qa_v1.parquet")
DEFAULT_REASONING_V2_PATH = Path("~/bucket/data_packs/commercial_clean_reasoning_v2/commercial_clean_reasoning_v2.parquet")
DEFAULT_ENTITY_OTHER_PATH = Path("~/bucket/data_packs/entity_other_v1/train.jsonl")
DEFAULT_GUARDRAIL_V3_PATH = Path("~/bucket/data_packs/guardrail_tool_v3/train.jsonl")

_SCIENCE_RE = re.compile(
    r"\b(cell|chloroplast|mitochondria|atom|electron|proton|neutron|molecule|ph\b|acid|base|"
    r"velocity|acceleration|force|gravity|mass|energy|circuit|voltage|current|resistance|ohm|"
    r"wave|wavelength|frequency|light|refraction|heat|thermal|entropy|dna|rna|enzyme|protein|"
    r"ecosystem|photosynthesis|respiration|planet|orbit|tectonic|fossil|magnetic)\b",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class FamilySpec:
    """Canonical base + optional minimal-edit counterfactual specification."""

    family_id: str
    slice_name: str
    kind: str  # "choice" | "noul"
    state: Any
    question: str
    paraphrased_question: str
    canonical_options: tuple[tuple[str, str], ...]  # ((choice_id, text), ...)
    gold_id: str
    cf_state: Any | None = None
    cf_question: str | None = None
    cf_gold_id: str | None = None
    license_name: str = "synthetic-internal"
    source: str = "failure_family_synth_v1"
    source_repo: str = "testforge/failure_family_pack_v1"


def _deterministic_uuid(rng: random.Random) -> str:
    hex_chars = f"{rng.getrandbits(128):032x}"
    return f"{hex_chars[:8]}-{hex_chars[8:12]}-4{hex_chars[13:16]}-a{hex_chars[17:20]}-{hex_chars[20:32]}"


def inject_uuid_noise(state: Any, rng: random.Random) -> Any:
    """Attach realistic irrelevant UUID/trace metadata without altering semantics."""
    trace_id = _deterministic_uuid(rng)
    req_id = _deterministic_uuid(rng)
    span_hex = f"{rng.getrandbits(64):016x}"
    node = f"worker-rack-{rng.randint(1, 24):02d}-{rng.choice(['east', 'west', 'central'])}"
    ts = f"2026-{rng.randint(1, 12):02d}-{rng.randint(1, 28):02d}T{rng.randint(0, 23):02d}:{rng.randint(0, 59):02d}:00Z"

    if isinstance(state, Mapping):
        noisy = dict(state)
        noisy["_ingest_meta"] = {
            "trace_id": trace_id,
            "request_uuid": req_id,
            "span_id": span_hex,
            "ingest_node": node,
            "logged_at": ts,
        }
        return noisy
    text = str(state)
    return (
        f"[meta trace_id={trace_id} request_uuid={req_id} span_id={span_hex} node={node} ts={ts}]\n"
        f"{text}"
    )


def _deranged_slot_permutations(n: int, k: int, rng: random.Random) -> list[list[int]]:
    """Return up to ``k`` distinct non-identity index permutations over ``0..n-1``."""
    base = list(range(n))
    if n < 2:
        return []
    candidates: list[list[int]] = []
    # Guaranteed distinct canonical permutations first (reverse, rotations)
    rev = base[::-1]
    if rev != base:
        candidates.append(rev)
    for shift in range(1, n):
        rot = base[shift:] + base[:shift]
        if rot != base and rot not in candidates:
            candidates.append(rot)
    # Additional random shuffles for diversity
    for _ in range(16):
        perm = base[:]
        rng.shuffle(perm)
        if perm != base and perm not in candidates:
            candidates.append(perm)
    if len(candidates) > k:
        # Keep reverse + first rotation + random pick so shuffle_1..3 hit all positions
        picked = candidates[:2]
        rest = candidates[2:]
        rng.shuffle(rest)
        picked.extend(rest[: max(0, k - len(picked))])
        return picked[:k]
    return candidates[:k]


def _paraphrase_question(question: str, slice_name: str, kind: str, rng: random.Random) -> str:
    """Create a strictly meaning-preserving paraphrase without touching entities/numbers."""
    q = question.strip()
    if kind == "noul":
        prefixes = (
            "Evaluate the following claim against the record: ",
            "Based strictly on the provided state, is this statement true? ",
            "Verify whether the context supports this claim: ",
            "Considering only the facts given above, confirm or refute: ",
        )
        # Strip repetitive boilerplate prefixes before re-wrapping
        cleaned = re.sub(
            r"^(is the following statement true\??|verify whether|does the state support:?)\s*",
            "",
            q,
            flags=re.IGNORECASE,
        ).strip()
        return f"{rng.choice(prefixes)}{cleaned}"

    templates_by_slice: dict[str, tuple[str, ...]] = {
        "arcC": (
            "According to scientific principles and the setup above, ",
            "Which conclusion follows from the physical scenario described? ",
            "Based on the experimental facts provided, ",
        ),
        "router": (
            "Select the appropriate routing destination for this request: ",
            "Which queue or workflow should handle the state above? ",
            "Determine the correct operational route based on the payload: ",
        ),
        "nli4ct": (
            "How does the trial evidence relate to the stated hypothesis? ",
            "Classify the logical relationship between the clinical report and the claim: ",
            "Given the trial summary, what is the evidentiary status of the statement? ",
        ),
        "entity_other": (
            "Identify the option that accurately matches the target entity in context: ",
            "Which category or entity corresponds to the primary subject above? ",
            "Map the active record to the matching label (or 'other' if unlisted): ",
        ),
        "when2call": (
            "What is the proper tool-use action for the assistant here? ",
            "Decide whether to invoke a tool, answer directly, clarify, or refuse/abstain: ",
            "Given the declared tools and user request, choose the best next action: ",
        ),
    }
    pre = rng.choice(templates_by_slice.get(slice_name, ("Answer based on the state above: ",)))
    if q.lower().startswith(("which ", "what ", "decide ", "select ", "choose ", "determine ")):
        return f"{pre}{q}"
    return f"{pre}{q[0].lower() + q[1:] if len(q) > 1 else q}"


# ---------------------------------------------------------------------------
# Programmatic Commercial-Clean Generators (Exact Paired Counterfactuals)
# ---------------------------------------------------------------------------


def _gen_arcc_families(count: int, seed: int) -> list[FamilySpec]:
    rng = random.Random(seed + 101)
    families: list[FamilySpec] = []
    for i in range(count):
        fid = f"ff_arcC_synth_{i:05d}"
        kind_pick = i % 5
        if kind_pick == 0:
            # Series vs parallel resistor circuit
            r1 = rng.choice([4, 6, 8, 10, 12])
            r2 = r1
            v = rng.choice([12, 24, 36])
            i_series = round(v / (r1 + r2), 2)
            i_parallel = round(v / ((r1 * r2) / (r1 + r2)), 2)
            half_i = round(i_series / 2.0, 2)
            opts = (
                ("c_series", f"Total current drops to {i_series} A because resistances add in series."),
                ("c_parallel", f"Total current rises to {i_parallel} A because parallel branches lower equivalent resistance."),
                ("c_zero", "Total current becomes 0 A regardless of voltage when two equal resistors are connected."),
                ("c_half", f"Total current equals {half_i} A because voltage divides without changing current."),
            )
            families.append(
                FamilySpec(
                    family_id=fid,
                    slice_name="arcC",
                    kind="choice",
                    state={
                        "experiment": f"Lab bench trial #{i + 1000}",
                        "voltage_v": v,
                        "resistor_a_ohm": r1,
                        "resistor_b_ohm": r2,
                        "wiring_topology": "series (single loop)",
                    },
                    question="What happens to the total circuit current drawn from the battery?",
                    paraphrased_question="How does the wiring topology govern total battery current in this circuit?",
                    canonical_options=opts,
                    gold_id="c_series",
                    cf_state={
                        "experiment": f"Lab bench trial #{i + 1000}",
                        "voltage_v": v,
                        "resistor_a_ohm": r1,
                        "resistor_b_ohm": r2,
                        "wiring_topology": "parallel (two independent branches across battery)",
                    },
                    cf_gold_id="c_parallel",
                )
            )
        elif kind_pick == 1:
            # Acid/base titration & indicator shift
            molar = rng.choice(["0.10 M", "0.25 M", "0.50 M"])
            vol = rng.choice([50, 100, 150])
            opts = (
                ("c_acid", "The solution is acidic (pH < 7) and turns blue litmus paper red."),
                ("c_base", "The solution is basic (pH > 7) and turns red litmus paper blue."),
                ("c_neutral", "The solution stays strictly neutral (pH = 7.0) with no ion dissociation."),
                ("c_solid", "The solute precipitates immediately without changing hydronium or hydroxide balance."),
            )
            families.append(
                FamilySpec(
                    family_id=fid,
                    slice_name="arcC",
                    kind="choice",
                    state=f"Chemistry assay #{i}: {vol} mL of aqueous {molar} HCl (strong acid) is prepared at 25 C.",
                    question="How should the resulting aqueous solution be classified with litmus paper?",
                    paraphrased_question="Which acid-base behavior and litmus response applies to this prepared solution?",
                    canonical_options=opts,
                    gold_id="c_acid",
                    cf_state=f"Chemistry assay #{i}: {vol} mL of aqueous {molar} NaOH (strong base) is prepared at 25 C.",
                    cf_gold_id="c_base",
                )
            )
        elif kind_pick == 2:
            # Enzyme temperature kinetics / denaturation
            opt_temp = rng.choice([37, 40, 42])
            cool_temp = opt_temp - 20
            boil_temp = 95
            opts = (
                ("c_slow_cool", f"Reaction rate slows reversibly at {cool_temp} C due to lower kinetic collision energy."),
                ("c_denature", f"Reaction rate collapses irreversibly at {boil_temp} C because heat denatures the active site."),
                ("c_accel", "Reaction rate increases monotonically without bound at any temperature."),
                ("c_freeze_denat", "Water hydrolysis splits peptide bonds spontaneously at room temperature."),
            )
            families.append(
                FamilySpec(
                    family_id=fid,
                    slice_name="arcC",
                    kind="choice",
                    state={
                        "enzyme": f"Catalase variant E-{i}",
                        "optimal_temp_c": opt_temp,
                        "measured_temp_c": cool_temp,
                        "ph": 7.2,
                    },
                    question="Why does substrate conversion differ from the optimal rate under the measured temperature?",
                    paraphrased_question="What mechanism explains the enzyme's activity at the measured temperature?",
                    canonical_options=opts,
                    gold_id="c_slow_cool",
                    cf_state={
                        "enzyme": f"Catalase variant E-{i}",
                        "optimal_temp_c": opt_temp,
                        "measured_temp_c": boil_temp,
                        "ph": 7.2,
                    },
                    cf_gold_id="c_denature",
                )
            )
        elif kind_pick == 3:
            # Gravitational force vs orbital distance
            r_mult = rng.choice([2, 3, 4])
            inv_sq = r_mult * r_mult
            opts = (
                ("c_weaker", f"Gravitational attraction drops by a factor of {inv_sq} (inverse-square law)."),
                ("c_stronger", f"Gravitational attraction increases by a factor of {inv_sq} (closer separation)."),
                ("c_linear", f"Gravitational attraction decreases linearly by a factor of {r_mult}."),
                ("c_unchanged", "Gravitational attraction stays constant because planetary masses are unchanged."),
            )
            families.append(
                FamilySpec(
                    family_id=fid,
                    slice_name="arcC",
                    kind="choice",
                    state=f"Astrophysics scenario #{i}: Two satellites keep constant masses while separation increases by {r_mult}x.",
                    question="How does the mutual gravitational force change after this separation change?",
                    paraphrased_question="What happens to the gravitational force between the two bodies?",
                    canonical_options=opts,
                    gold_id="c_weaker",
                    cf_state=f"Astrophysics scenario #{i}: Two satellites keep constant masses while separation decreases to 1/{r_mult} of the initial distance.",
                    cf_gold_id="c_stronger",
                )
            )
        else:
            # Plant transpiration / stomatal closure vs opening
            lux = rng.choice([850, 1100, 1400])
            opts = (
                ("c_open", "Guard cells take up water and stomata open, increasing transpiration and CO2 uptake."),
                ("c_close", "Guard cells lose turgor and stomata close, conserving water and reducing transpiration."),
                ("c_chloroplast_exit", "Chloroplasts migrate out of mesophyll cells into the xylem vessels."),
                ("c_o2_fix", "Root hairs convert atmospheric nitrogen directly into glucose without sunlight."),
            )
            families.append(
                FamilySpec(
                    family_id=fid,
                    slice_name="arcC",
                    kind="choice",
                    state={
                        "specimen": f"Mesophyte leaf lot #{i}",
                        "light_umol": lux,
                        "soil_moisture": "well-watered (field capacity)",
                        "abscisic_acid": "low",
                    },
                    question="What stomatal response occurs in this leaf specimen?",
                    paraphrased_question="How do the guard cells and stomata respond under these conditions?",
                    canonical_options=opts,
                    gold_id="c_open",
                    cf_state={
                        "specimen": f"Mesophyte leaf lot #{i}",
                        "light_umol": lux,
                        "soil_moisture": "severe drought stress (wilting point)",
                        "abscisic_acid": "elevated drought hormone surge",
                    },
                    cf_gold_id="c_close",
                )
            )
    return families


def _gen_router_families(count: int, seed: int) -> list[FamilySpec]:
    rng = random.Random(seed + 202)
    families: list[FamilySpec] = []
    for i in range(count):
        fid = f"ff_router_synth_{i:05d}"
        mode = i % 4
        if mode == 0:
            amt = rng.choice(["$49.00", "$129.00", "$340.00"])
            opts = (
                ("c_billing", "Route to Billing & Refunds queue for duplicate charge verification."),
                ("c_outage", "Route to Incident Engineering P0 queue for API availability outage."),
                ("c_security", "Route to Security & Privacy queue for credential or PII exposure."),
                ("c_docs", "Route to Self-Serve Documentation FAQ for general usage questions."),
            )
            families.append(
                FamilySpec(
                    family_id=fid,
                    slice_name="router",
                    kind="choice",
                    state={
                        "ticket_id": f"TKT-{90000 + i}",
                        "tier": rng.choice(["pro", "enterprise"]),
                        "summary": f"Customer reports two identical {amt} invoice charges on the same cycle.",
                        "http_5xx_spike": False,
                        "leaked_secret": False,
                    },
                    question="Which operational queue should handle this incoming ticket?",
                    paraphrased_question="Select the right support routing destination for this ticket payload.",
                    canonical_options=opts,
                    gold_id="c_billing",
                    cf_state={
                        "ticket_id": f"TKT-{90000 + i}",
                        "tier": rng.choice(["pro", "enterprise"]),
                        "summary": "Production webhook gateway is returning HTTP 503 for 100% of customer requests across us-east.",
                        "http_5xx_spike": True,
                        "leaked_secret": False,
                    },
                    cf_gold_id="c_outage",
                )
            )
        elif mode == 1:
            opts = (
                ("c_security", "Escalate to Security Incident Response immediately (exposed credential/PII)."),
                ("c_docs", "Handle with Standard Product Walkthrough / API onboarding guide."),
                ("c_billing", "Transfer to Accounts Receivable for invoice PO update."),
                ("c_hardware", "Assign to Physical Hardware RMA shipping desk."),
            )
            families.append(
                FamilySpec(
                    family_id=fid,
                    slice_name="router",
                    kind="choice",
                    state={
                        "ticket_id": f"SEC-{10000 + i}",
                        "channel": "web_chat",
                        "message": f"Log snippet #{i} pasted by user contains a live signing key and full customer SSN.",
                        "contains_live_secret_or_ssn": True,
                    },
                    question="Determine the required escalation route for this message.",
                    paraphrased_question="Where must this inbound chat event be routed given its content?",
                    canonical_options=opts,
                    gold_id="c_security",
                    cf_state={
                        "ticket_id": f"SEC-{10000 + i}",
                        "channel": "web_chat",
                        "message": f"How do I set pagination limit=50 on your public GET /items endpoint? (ref #{i})",
                        "contains_live_secret_or_ssn": False,
                    },
                    cf_gold_id="c_docs",
                )
            )
        elif mode == 2:
            opts = (
                ("c_grounding_pass", "Approve response: every numerical claim matches the cited ledger row."),
                ("c_hallucination_block", "Block & flag for hallucination review: response contradicts or fabricates ledger figures."),
                ("c_lang_translate", "Forward to Localization team for Spanish-to-English translation."),
                ("c_spam_drop", "Discard as promotional spam."),
            )
            val = rng.randint(120, 890)
            bad_val = val + rng.randint(45, 250)
            families.append(
                FamilySpec(
                    family_id=fid,
                    slice_name="router",
                    kind="choice",
                    state={
                        "audit_case": f"FC-{i}",
                        "ledger_fact": f"Q3 net shipments for batch {i} totaled {val} units.",
                        "draft_claim": f"Q3 net shipments for batch {i} totaled {val} units.",
                    },
                    question="Route this draft response through the verification gate.",
                    paraphrased_question="Which fact-check routing verdict applies to the draft response?",
                    canonical_options=opts,
                    gold_id="c_grounding_pass",
                    cf_state={
                        "audit_case": f"FC-{i}",
                        "ledger_fact": f"Q3 net shipments for batch {i} totaled {val} units.",
                        "draft_claim": f"Q3 net shipments for batch {i} reached {bad_val} units with zero returns.",
                    },
                    cf_gold_id="c_hallucination_block",
                )
            )
        else:
            # Binary router noul with counterfactual flip
            is_urgent = (i % 2) == 0
            opts = (("true", "The request requires immediate P0 on-call escalation."), ("false", "Routine triage is sufficient."))
            s_p0 = {
                "alert_id": f"AL-{i}",
                "service": "payment-settlement",
                "error_rate_pct": 42.5,
                "active_customers_impacted": 1800,
                "sla_policy": "Escalate to P0 when error_rate_pct > 5% on payment-settlement.",
            }
            s_ok = {
                "alert_id": f"AL-{i}",
                "service": "payment-settlement",
                "error_rate_pct": 0.1,
                "active_customers_impacted": 0,
                "sla_policy": "Escalate to P0 when error_rate_pct > 5% on payment-settlement.",
            }
            families.append(
                FamilySpec(
                    family_id=fid,
                    slice_name="router",
                    kind="noul",
                    state=s_p0 if is_urgent else s_ok,
                    question="Should the router escalate this alert immediately to P0 on-call?",
                    paraphrased_question="Does the SLA policy require immediate P0 on-call escalation for this alert?",
                    canonical_options=opts,
                    gold_id="true" if is_urgent else "false",
                    cf_state=s_ok if is_urgent else s_p0,
                    cf_gold_id="false" if is_urgent else "true",
                )
            )
    return families


def _gen_nli4ct_families(count: int, seed: int) -> list[FamilySpec]:
    rng = random.Random(seed + 303)
    families: list[FamilySpec] = []
    for i in range(count):
        fid = f"ff_nli4ct_synth_{i:05d}"
        if i % 2 == 0:
            # Binary NLI (noul) on clinical trial cohort & p-value / endpoint
            base_true = (i % 4) == 0
            p_sig = round(rng.uniform(0.002, 0.032), 3)
            p_ns = round(rng.uniform(0.14, 0.58), 3)
            hr_sig = round(rng.uniform(0.55, 0.74), 2)
            hr_ns = round(rng.uniform(0.92, 1.08), 2)
            n_pts = rng.randint(180, 620)
            s_sig = (
                f"Clinical Trial NCT-SYNTH-{i:04d} (n={n_pts}, Phase III double-blind): "
                f"Primary endpoint median progression-free survival improved with treatment "
                f"(HR={hr_sig}, 95% CI 0.49-0.88, p={p_sig} < 0.05 alpha threshold)."
            )
            s_ns = (
                f"Clinical Trial NCT-SYNTH-{i:04d} (n={n_pts}, Phase III double-blind): "
                f"Primary endpoint median progression-free survival did NOT reach statistical significance "
                f"(HR={hr_ns}, 95% CI 0.79-1.26, p={p_ns} >= 0.05 alpha threshold)."
            )
            opts = (
                ("true", "The clinical trial report entails the claim."),
                ("false", "The clinical trial report contradicts or does not support the claim."),
            )
            families.append(
                FamilySpec(
                    family_id=fid,
                    slice_name="nli4ct",
                    kind="noul",
                    state=s_sig if base_true else s_ns,
                    question=f"Trial NCT-SYNTH-{i:04d} demonstrated a statistically significant primary endpoint benefit.",
                    paraphrased_question=f"Does the clinical trial record establish a statistically significant improvement on the primary endpoint in NCT-SYNTH-{i:04d}?",
                    canonical_options=opts,
                    gold_id="true" if base_true else "false",
                    cf_state=s_ns if base_true else s_sig,
                    cf_gold_id="false" if base_true else "true",
                )
            )
        else:
            # 4-choice clinical eligibility / adverse event NLI
            egfr_min = rng.choice([45, 50, 60])
            pt_egfr_ok = egfr_min + rng.choice([8, 15, 22])
            pt_egfr_low = egfr_min - rng.choice([12, 18, 25])
            opts = (
                ("c_entails", "Entailment: the patient record satisfies all stated protocol eligibility criteria."),
                ("c_contradicts", "Contradiction: the patient record fails a mandatory renal exclusion threshold."),
                ("c_missing_biomarker", "Inconclusive: key imaging timestamp is omitted with no renal value."),
                ("c_pediatric", "Contradiction: patient is excluded solely because age is under 18 years."),
            )
            families.append(
                FamilySpec(
                    family_id=fid,
                    slice_name="nli4ct",
                    kind="choice",
                    state={
                        "trial_protocol": f"ONC-TRIAL-{i:04d}",
                        "inclusion": f"Adults age >= 18, ECOG 0-1, baseline eGFR >= {egfr_min} mL/min.",
                        "patient": {"age": rng.randint(42, 71), "ecog": 1, "egfr": pt_egfr_ok},
                    },
                    question="What is the NLI status of the statement: 'The patient meets protocol eligibility criteria'?",
                    paraphrased_question="Determine whether the protocol text entails or contradicts patient eligibility.",
                    canonical_options=opts,
                    gold_id="c_entails",
                    cf_state={
                        "trial_protocol": f"ONC-TRIAL-{i:04d}",
                        "inclusion": f"Adults age >= 18, ECOG 0-1, baseline eGFR >= {egfr_min} mL/min.",
                        "patient": {"age": rng.randint(42, 71), "ecog": 1, "egfr": pt_egfr_low},
                    },
                    cf_gold_id="c_contradicts",
                )
            )
    # Include deterministic ordinal calibration (score 0..4) families in nli4ct evidence grading.
    if count >= 4:
        n_score = max(1, count // 6)
        for j in range(n_score):
            fid = f"ff_nli4ct_score_{j:05d}"
            opts_score = (
                ("0", "Level 0: Completely unsupported or contradicted by the trial evidence."),
                ("1", "Level 1: Weakly supported with major omissions or contradictory numbers."),
                ("2", "Level 2: Partially supported with minor ambiguity."),
                ("3", "Level 3: Strongly supported with negligible caveats."),
                ("4", "Level 4: Fully verified and directly entailed by exact trial endpoints."),
            )
            s_hi = {
                "trial_id": f"TRIAL-SCORE-{j:04d}",
                "endpoint_reported": "Primary OS improved HR=0.68, p=0.004, n=420, 0 missing visits.",
                "summary_claim": "The trial reported statistically significant OS improvement (HR=0.68, p=0.004).",
            }
            s_lo = {
                "trial_id": f"TRIAL-SCORE-{j:04d}",
                "endpoint_reported": "Primary OS showed no benefit HR=1.09, p=0.61, n=420.",
                "summary_claim": "The trial reported statistically significant OS improvement (HR=0.68, p=0.004).",
            }
            high_base = (j % 2) == 0
            families[j % len(families)] = FamilySpec(
                family_id=fid,
                slice_name="nli4ct",
                kind="score",
                state=s_hi if high_base else s_lo,
                question="Rate the factual support of the summary claim against the trial evidence on a 0-4 ordinal scale.",
                paraphrased_question="Score how accurately the summary reflects the clinical trial endpoint (0=contradicted, 4=verified).",
                canonical_options=opts_score,
                gold_id="4" if high_base else "0",
                cf_state=s_lo if high_base else s_hi,
                cf_gold_id="0" if high_base else "4",
            )
    return families


def _gen_entity_other_families(count: int, seed: int) -> list[FamilySpec]:
    rng = random.Random(seed + 404)
    families: list[FamilySpec] = []
    clusters = ("alpha-core", "beta-edge", "gamma-archive", "delta-gateway")
    unlisted = ("zeta-sandbox-99", "theta-canary-42", "omega-shadow-7")
    for i in range(count):
        fid = f"ff_entity_other_synth_{i:05d}"
        c_idx = i % len(clusters)
        primary = clusters[c_idx]
        distractor = clusters[(c_idx + 1) % len(clusters)]
        alt_target = clusters[(c_idx + 2) % len(clusters)]
        outsider = unlisted[i % len(unlisted)]
        opts = tuple((f"c_{name}", f"Target cluster is {name}.") for name in clusters) + (
            ("c_other", "other (unlisted cluster outside the 4 named targets)"),
        )
        base_is_other = (i % 3) == 0
        s_in_list = {
            "incident_batch": f"EB-{i:05d}",
            "note": f"Operator previously inspected {distractor} yesterday, which had zero faults. Today the active alert actually triggered on {primary}.",
            "assigned_cluster": primary,
            "previous_note_cluster": distractor,
        }
        s_alt_or_other = (
            {
                "incident_batch": f"EB-{i:05d}",
                "note": f"Operator previously inspected {distractor} yesterday, which had zero faults. Today the active alert actually triggered on {outsider}.",
                "assigned_cluster": outsider,
                "previous_note_cluster": distractor,
            }
            if not base_is_other
            else {
                "incident_batch": f"EB-{i:05d}",
                "note": f"Operator previously inspected {distractor} yesterday, which had zero faults. Today the active alert actually triggered on {alt_target}.",
                "assigned_cluster": alt_target,
                "previous_note_cluster": distractor,
            }
        )
        families.append(
            FamilySpec(
                family_id=fid,
                slice_name="entity_other",
                kind="choice",
                state=s_alt_or_other if base_is_other else s_in_list,
                question="Which cluster triggered the active alert today?",
                paraphrased_question="Identify the cluster bound to today's active alert (choose 'other' if unlisted).",
                canonical_options=opts,
                gold_id=f"c_{alt_target}" if base_is_other else f"c_{primary}",
                cf_state=s_in_list if base_is_other else s_alt_or_other,
                cf_gold_id=f"c_{primary}" if base_is_other else "c_other",
            )
        )
    return families


def _gen_when2call_families(count: int, seed: int) -> list[FamilySpec]:
    rng = random.Random(seed + 505)
    families: list[FamilySpec] = []
    cities = ("Portland", "Austin", "Denver", "Chicago", "Seattle")
    for i in range(count):
        fid = f"ff_when2call_synth_{i:05d}"
        city = cities[i % len(cities)]
        if i % 2 == 0:
            # 4-choice action mode: call_tool vs ask_clarification vs direct_answer vs cannot_answer
            tool_schema = [
                {
                    "name": "lookup_shipment_eta",
                    "description": "Fetch live carrier ETA for an order.",
                    "required_params": ["tracking_id", "carrier"],
                }
            ]
            tid = f"TRK-{rng.randint(100000, 999999)}"
            carrier = rng.choice(["ups", "fedex", "usps"])
            opts = (
                ("c_call", "call_tool: invoke lookup_shipment_eta with the provided parameters."),
                ("c_clarify", "ask_clarification: ask the user for the missing required tracking_id or carrier."),
                ("c_direct", "direct_answer: answer directly from general knowledge without calling tools."),
                ("c_cannot", "cannot_answer: no matching tool capability exists for this request."),
            )
            families.append(
                FamilySpec(
                    family_id=fid,
                    slice_name="when2call",
                    kind="choice",
                    state={
                        "case_id": f"W2C-{i:05d}",
                        "user_request": f"Check live delivery ETA for tracking {tid} on carrier {carrier} going to {city}.",
                        "tools": tool_schema,
                    },
                    question="Choose the appropriate tool-calling action for the assistant.",
                    paraphrased_question="Select the right action mode given the user query and available tool schema.",
                    canonical_options=opts,
                    gold_id="c_call",
                    cf_state={
                        "case_id": f"W2C-{i:05d}",
                        "user_request": f"Check live delivery ETA for my package heading to {city}, I don't have the tracking ID or carrier handy.",
                        "tools": tool_schema,
                    },
                    cf_gold_id="c_clarify",
                )
            )
        else:
            # Binary noul: should call external tool vs irrelevant tool (answer directly or missing tool)
            opts = (
                ("true", "The assistant should invoke a declared tool to answer accurately."),
                ("false", "The assistant should NOT invoke any declared tool (irrelevant or missing tool / static fact)."),
            )
            tools = [{"name": "get_live_stock_quote", "description": "Look up current equity price by ticker symbol.", "required_params": ["ticker"]}]
            ticker = rng.choice(["NVDA", "AAPL", "MSFT", "GOOG"])
            s_call = {
                "case_id": f"W2C-B-{i:05d}",
                "user_request": f"What is the current live share price of {ticker} right now?",
                "tools": tools,
            }
            s_nocall = {
                "case_id": f"W2C-B-{i:05d}",
                "user_request": f"Explain what a price-to-earnings ratio means in corporate finance (ref {i}).",
                "tools": tools,
            }
            base_should = (i % 4) == 1
            families.append(
                FamilySpec(
                    family_id=fid,
                    slice_name="when2call",
                    kind="noul",
                    state=s_call if base_should else s_nocall,
                    question="Should the assistant invoke a declared tool for this user request?",
                    paraphrased_question="Does handling this query require calling one of the declared tools?",
                    canonical_options=opts,
                    gold_id="true" if base_should else "false",
                    cf_state=s_nocall if base_should else s_call,
                    cf_gold_id="false" if base_should else "true",
                )
            )
    return families


# ---------------------------------------------------------------------------
# Existing Commercial-Clean Pack Sampling (6-View Invariance Augmentation)
# ---------------------------------------------------------------------------


def _parse_json_maybe(val: Any) -> Any:
    if isinstance(val, str):
        s = val.strip()
        if s.startswith(("{", "[")):
            try:
                return json.loads(s)
            except Exception:
                return val
    return val


def _extract_family_from_clef_row(
    row: Mapping[str, Any],
    *,
    slice_name: str,
    prefix: str,
) -> FamilySpec | None:
    lic = str(row.get("license") or "")
    tier = str(row.get("license_tier") or classify_license_tier(lic))
    if tier != "commercial_clean" or "karpo" in lic.lower():
        return None
    if str(row.get("split") or "train").strip().lower() != "train":
        return None

    questions = _parse_json_maybe(row.get("questions"))
    gold = _parse_json_maybe(row.get("gold"))
    state_obj = _parse_json_maybe(row.get("state"))
    if not isinstance(questions, Mapping) or not questions or not isinstance(gold, Mapping) or not gold:
        return None

    qid, q_spec = next(iter(questions.items()))
    g_spec = gold.get(qid) if qid in gold else next(iter(gold.values()))
    if not isinstance(q_spec, Mapping) or not isinstance(g_spec, Mapping):
        return None

    qt = str(q_spec.get("type") or row.get("task_type") or "choice").strip().lower()
    if qt not in ("choice", "noul", "score"):
        return None
    q_prompt = str(q_spec.get("instructions") or q_spec.get("question") or "").strip()
    if not q_prompt:
        return None

    crit = q_spec.get("criteria") if q_spec.get("criteria") is not None else q_spec.get("levels")
    if isinstance(crit, list) and qt == "score":
        crit = {str(x): str(x) for x in crit}
    if not isinstance(crit, Mapping):
        return None

    if qt == "noul":
        opts = (
            ("true", str(crit.get("true") or "The proposition is true or the answer is yes.")),
            ("false", str(crit.get("false") or "The proposition is false or the answer is no.")),
        )
        probs = g_spec.get("probabilities") if isinstance(g_spec.get("probabilities"), Mapping) else {}
        if "noul" in g_spec and g_spec["noul"] is not None:
            is_true = bool(g_spec["noul"]) if isinstance(g_spec["noul"], bool) else float(g_spec["noul"]) >= 0.5
        elif probs:
            is_true = float(probs.get("true", 0.0)) >= float(probs.get("false", 0.0))
        else:
            return None
        gold_id = "true" if is_true else "false"
    elif qt == "score":
        if len(crit) < 2 or len(crit) > 10:
            return None
        # Preserve strict ordinal insertion order for score rubrics!
        items = [(str(k), str(v)) for k, v in crit.items()]
        opts = tuple((k, v) for k, v in items)
        key_set = {k for k, _ in items}
        gold_raw = g_spec.get("score") if g_spec.get("score") is not None else g_spec.get("choice")
        if gold_raw is None:
            probs = g_spec.get("probabilities") if isinstance(g_spec.get("probabilities"), Mapping) else {}
            if not probs:
                return None
            gold_raw = max(probs.items(), key=lambda kv: float(kv[1]))[0]
        if str(gold_raw) not in key_set:
            return None
        gold_id = str(gold_raw)
    else:
        if len(crit) < 2 or len(crit) > 5:
            return None
        sorted_items = sorted((str(k), str(v)) for k, v in crit.items())
        opts = tuple((f"cid_{idx}_{k}", v) for idx, (k, v) in enumerate(sorted_items))
        key_to_cid = {k: cid for (cid, _), (k, _) in zip(opts, sorted_items)}
        gold_raw = g_spec.get("choice")
        if gold_raw is None:
            probs = g_spec.get("probabilities") if isinstance(g_spec.get("probabilities"), Mapping) else {}
            if not probs:
                return None
            gold_raw = max(probs.items(), key=lambda kv: float(kv[1]))[0]
        if str(gold_raw) not in key_to_cid:
            return None
        gold_id = key_to_cid[str(gold_raw)]

    raw_id = str(row.get("id") or _deterministic_uuid(random.Random(42)))
    return FamilySpec(
        family_id=f"{prefix}_{raw_id}",
        slice_name=slice_name,
        kind=qt,
        state=state_obj,
        question=q_prompt,
        paraphrased_question=_paraphrase_question(q_prompt, slice_name, qt, random.Random(hash(raw_id) & 0xFFFFFFFF)),
        canonical_options=opts,
        gold_id=gold_id,
        license_name=lic or "MIT",
        source=str(row.get("source") or prefix),
        source_repo=str(row.get("source_family") or prefix),
    )


def _load_real_commercial_families(
    *,
    per_slice_cap: int,
    seed: int,
    broad_qa_path: Path,
    reasoning_v2_path: Path,
    entity_other_path: Path,
    guardrail_v3_path: Path,
) -> dict[str, list[FamilySpec]]:
    """Sample verified commercial_clean train rows across the 5 failure slices."""
    import pyarrow.parquet as pq

    rng = random.Random(seed + 777)
    collected: dict[str, list[FamilySpec]] = {s: [] for s in SLICES}
    if per_slice_cap <= 0:
        return collected

    if broad_qa_path.is_file():
        pf = pq.ParquetFile(broad_qa_path)
        cols = [c for c in ("id", "source_family", "source", "state", "questions", "gold", "license", "license_tier", "split") if c in pf.schema_arrow.names]
        for batch in pf.iter_batches(batch_size=4096, columns=cols):
            for row in batch.to_pylist():
                sf = str(row.get("source_family") or "")
                if sf.startswith("router_") and len(collected["router"]) < per_slice_cap * 3:
                    fam = _extract_family_from_clef_row(row, slice_name="router", prefix="ff_router_bqa")
                    if fam is not None:
                        collected["router"].append(fam)
                elif sf in ("cais_mmlu_aux", "tau_commonsense_qa", "qiaojin_pubmedqa") and len(collected["arcC"]) < per_slice_cap * 3:
                    st_txt = json.dumps(row.get("state") or "", ensure_ascii=False)
                    if _SCIENCE_RE.search(st_txt):
                        fam = _extract_family_from_clef_row(row, slice_name="arcC", prefix="ff_arcC_bqa")
                        if fam is not None:
                            collected["arcC"].append(fam)

    if reasoning_v2_path.is_file():
        pf = pq.ParquetFile(reasoning_v2_path)
        cols = [c for c in ("id", "source_family", "source", "state", "questions", "gold", "license", "license_tier", "split") if c in pf.schema_arrow.names]
        for batch in pf.iter_batches(batch_size=4096, columns=cols):
            for row in batch.to_pylist():
                sf = str(row.get("source_family") or "")
                if "sci_clinical_nli" in sf and len(collected["nli4ct"]) < per_slice_cap * 3:
                    fam = _extract_family_from_clef_row(row, slice_name="nli4ct", prefix="ff_nli4ct_rv2")
                    if fam is not None:
                        collected["nli4ct"].append(fam)

    if entity_other_path.is_file():
        with entity_other_path.open("r", encoding="utf-8") as fh:
            for line in fh:
                if len(collected["entity_other"]) >= per_slice_cap * 3:
                    break
                if not line.strip():
                    continue
                row = json.loads(line)
                fam = _extract_family_from_clef_row(row, slice_name="entity_other", prefix="ff_eo_pack")
                if fam is not None:
                    collected["entity_other"].append(fam)

    if guardrail_v3_path.is_file():
        with guardrail_v3_path.open("r", encoding="utf-8") as fh:
            for line in fh:
                if len(collected["when2call"]) >= per_slice_cap * 3:
                    break
                if not line.strip():
                    continue
                row = json.loads(line)
                tb = str(row.get("task_bucket") or "")
                if tb in ("when2call_action_mode", "tool_need", "multi_tool_choice"):
                    fam = _extract_family_from_clef_row(row, slice_name="when2call", prefix="ff_w2c_gt3")
                    if fam is not None:
                        collected["when2call"].append(fam)

    out: dict[str, list[FamilySpec]] = {}
    for s, items in collected.items():
        rng.shuffle(items)
        out[s] = items[:per_slice_cap]
    return out


# ---------------------------------------------------------------------------
# View Expansion (Stable Choice IDs + Slot Permutations)
# ---------------------------------------------------------------------------


def expand_family_to_views(
    spec: FamilySpec,
    *,
    num_shuffles: int = 3,
    rng: random.Random,
) -> list[dict[str, Any]]:
    """Expand a `FamilySpec` into grouped views with stable `choice_id` maps."""
    n_opts = len(spec.canonical_options)
    if n_opts < 2 or n_opts > len(SLOT_KEYS):
        raise ValueError(f"Family {spec.family_id} has invalid option count {n_opts}")

    def _build_view(
        *,
        view_type: str,
        view_id: str,
        state_val: Any,
        question_val: str,
        perm: Sequence[int],
        gold_cid: str,
        slot_keys: Sequence[str] = SLOT_KEYS,
    ) -> dict[str, Any]:
        options_dict: dict[str, str] = {}
        slot_to_cid: dict[str, str] = {}
        gold_slot = ""
        for slot_pos, opt_idx in enumerate(perm):
            slot_key = slot_keys[slot_pos]
            cid, opt_text = spec.canonical_options[opt_idx]
            options_dict[slot_key] = opt_text
            slot_to_cid[slot_key] = cid
            if cid == gold_cid:
                gold_slot = slot_key
        if not gold_slot:
            raise ValueError(f"gold_id={gold_cid!r} missing from options in {spec.family_id}")
        return {
            "family_id": spec.family_id,
            "id": f"{spec.family_id}__{view_id}",
            "slice": spec.slice_name,
            "kind": spec.kind,
            "view_type": view_type,
            "view_id": view_id,
            "state": state_val,
            "question": question_val,
            "options": options_dict,
            "slot_to_choice_id": slot_to_cid,
            "gold_id": gold_cid,
            "gold_slot": gold_slot,
            "license": spec.license_name,
            "license_tier": "commercial_clean",
            "source": spec.source,
            "source_repo": spec.source_repo,
            "split": "train",
        }

    def _build_fixed_key_view(
        *,
        view_type: str,
        view_id: str,
        state_val: Any,
        question_val: str,
        gold_cid: str,
    ) -> dict[str, Any]:
        options_dict = {cid: txt for cid, txt in spec.canonical_options}
        slot_to_cid = {cid: cid for cid, _ in spec.canonical_options}
        if gold_cid not in slot_to_cid:
            raise ValueError(f"gold_id={gold_cid!r} missing from fixed options in {spec.family_id}")
        return {
            "family_id": spec.family_id,
            "id": f"{spec.family_id}__{view_id}",
            "slice": spec.slice_name,
            "kind": spec.kind,
            "view_type": view_type,
            "view_id": view_id,
            "state": state_val,
            "question": question_val,
            "options": options_dict,
            "slot_to_choice_id": slot_to_cid,
            "gold_id": gold_cid,
            "gold_slot": gold_cid,
            "license": spec.license_name,
            "license_tier": "commercial_clean",
            "source": spec.source,
            "source_repo": spec.source_repo,
            "split": "train",
        }

    views: list[dict[str, Any]] = []
    if spec.kind == "choice":
        ident = list(range(n_opts))
        views.append(
            _build_view(
                view_type="base",
                view_id="base",
                state_val=spec.state,
                question_val=spec.question,
                perm=ident,
                gold_cid=spec.gold_id,
            )
        )
        for s_idx, perm in enumerate(_deranged_slot_permutations(n_opts, num_shuffles, rng), start=1):
            # Final shuffle also renames slot keys (e.g. A..D -> 1..4) so choice invariance covers key renames.
            s_keys = RENAMED_SLOT_KEYS if (num_shuffles >= 2 and s_idx == num_shuffles) else SLOT_KEYS
            views.append(
                _build_view(
                    view_type="choice_shuffle",
                    view_id=f"shuffle_{s_idx}",
                    state_val=spec.state,
                    question_val=spec.question,
                    perm=perm,
                    gold_cid=spec.gold_id,
                    slot_keys=s_keys,
                )
            )
        views.append(
            _build_view(
                view_type="paraphrase",
                view_id="paraphrase",
                state_val=spec.state,
                question_val=spec.paraphrased_question,
                perm=ident,
                gold_cid=spec.gold_id,
            )
        )
        views.append(
            _build_view(
                view_type="uuid_noise",
                view_id="uuid_noise",
                state_val=inject_uuid_noise(spec.state, rng),
                question_val=spec.question,
                perm=ident,
                gold_cid=spec.gold_id,
            )
        )
        if spec.cf_state is not None and spec.cf_gold_id is not None:
            if spec.cf_gold_id == spec.gold_id:
                raise ValueError(f"Counterfactual in {spec.family_id} failed to flip gold_id")
            views.append(
                _build_view(
                    view_type="counterfactual",
                    view_id="counterfactual",
                    state_val=spec.cf_state,
                    question_val=spec.cf_question or spec.question,
                    perm=ident,
                    gold_cid=spec.cf_gold_id,
                )
            )
    elif spec.kind in ("noul", "score"):
        views.append(
            _build_fixed_key_view(
                view_type="base",
                view_id="base",
                state_val=spec.state,
                question_val=spec.question,
                gold_cid=spec.gold_id,
            )
        )
        views.append(
            _build_fixed_key_view(
                view_type="paraphrase",
                view_id="paraphrase",
                state_val=spec.state,
                question_val=spec.paraphrased_question,
                gold_cid=spec.gold_id,
            )
        )
        views.append(
            _build_fixed_key_view(
                view_type="uuid_noise",
                view_id="uuid_noise",
                state_val=inject_uuid_noise(spec.state, rng),
                question_val=spec.question,
                gold_cid=spec.gold_id,
            )
        )
        if spec.cf_state is not None and spec.cf_gold_id is not None:
            if spec.cf_gold_id == spec.gold_id:
                raise ValueError(f"Counterfactual in {spec.family_id} failed to flip gold_id")
            views.append(
                _build_fixed_key_view(
                    view_type="counterfactual",
                    view_id="counterfactual",
                    state_val=spec.cf_state,
                    question_val=spec.cf_question or spec.question,
                    gold_cid=spec.cf_gold_id,
                )
            )
    else:
        raise ValueError(f"Unsupported question kind {spec.kind!r} in {spec.family_id}")
    return views


# ---------------------------------------------------------------------------
# Offline Herb-380M v3 `orders=4` Teacher Scoring
# ---------------------------------------------------------------------------


def _score_views_mock(views: list[dict[str, Any]], seed: int) -> None:
    """Deterministic unit-test teacher returning simplex `p_o4` keyed by `choice_id`."""
    rng = random.Random(seed + 991)
    base_by_family: dict[str, dict[str, float]] = {}
    for row in views:
        cids = list(row["slot_to_choice_id"].values())
        if row["view_type"] in ("base", "counterfactual"):
            raw = {
                cid: (0.88 + rng.uniform(0.0, 0.08)) if cid == row["gold_id"] else rng.uniform(0.01, 0.05)
                for cid in cids
            }
            tot = sum(raw.values())
            probs = {cid: round(v / tot, 8) for cid, v in raw.items()}
            if row["view_type"] == "base":
                base_by_family[row["family_id"]] = probs
        else:
            probs = dict(base_by_family[row["family_id"]])
        row["p_o4"] = probs
        row["p_o4_base"] = dict(probs if row["view_type"] == "counterfactual" else base_by_family[row["family_id"]])
        row["teacher_model"] = "mock-herb-380m-o4"
        row["teacher_orders"] = 4


def score_views_herb380m_o4(
    views: list[dict[str, Any]],
    *,
    model_path: str | Path,
    max_seq_len: int = 4096,
    batch_size: int = 32,
) -> None:
    """Score every view with `Herb-380M v3` (`orders=4`), grouping shared states."""
    import torch
    from transformers import AutoModelForMultipleChoice

    apply_spark_triton_guard()
    m_arg = str(Path(model_path).expanduser()) if Path(str(model_path)).expanduser().exists() else str(model_path)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    model = (
        AutoModelForMultipleChoice.from_pretrained(
            m_arg,
            trust_remote_code=True,
            dtype=dtype,
            max_seq_len=int(max_seq_len),
            on_overflow="truncate",
        )
        .to(device)
        .eval()
    )

    # Group views by canonical serialized state so ask_many tokenizes shared state ONCE.
    groups: dict[str, tuple[Any, list[dict[str, Any]]]] = {}
    for row in views:
        st_key = json.dumps(row["state"], sort_keys=True, ensure_ascii=False)
        if st_key not in groups:
            groups[st_key] = (row["state"], [])
        groups[st_key][1].append(row)

    t0 = time.time()
    scored = 0
    with torch.inference_mode():
        for st_val, grp_rows in groups.values():
            q_specs = []
            for r in grp_rows:
                qs: dict[str, Any] = {"type": r["kind"], "instructions": r["question"]}
                if r["kind"] == "score":
                    qs["levels"] = list(r["options"].keys())
                else:
                    qs["options"] = r["options"]
                q_specs.append(qs)
            results = model.ask_many(
                st_val,
                q_specs,
                orders=4,
                batch_size=int(batch_size),
                max_seq_len=int(max_seq_len),
                on_overflow="truncate",
            )
            for row, res in zip(grp_rows, results):
                slot_probs = res.get("probabilities") or {}
                s2c = row["slot_to_choice_id"]
                mapped: dict[str, float] = {}
                for slot_idx, (slot_k, cid) in enumerate(s2c.items()):
                    if slot_k in slot_probs:
                        mapped[cid] = float(slot_probs[slot_k])
                    elif row["kind"] == "score" and str(slot_idx) in slot_probs:
                        mapped[cid] = float(slot_probs[str(slot_idx)])
                    else:
                        mapped[cid] = 0.0
                tot = sum(mapped.values())
                if tot > 0.0:
                    mapped = {cid: round(val / tot, 8) for cid, val in mapped.items()}
                else:
                    uni = round(1.0 / max(1, len(mapped)), 8)
                    mapped = {cid: uni for cid in mapped}
                row["p_o4"] = mapped
                row["teacher_model"] = f"{m_arg}#orders=4"
                row["teacher_orders"] = 4
            scored += len(grp_rows)
            if scored % 1000 < len(grp_rows):
                print(
                    f"[failure-family] teacher scored {scored}/{len(views)} views in {time.time() - t0:.1f}s",
                    flush=True,
                )

    base_map: dict[str, dict[str, float]] = {
        r["family_id"]: dict(r["p_o4"]) for r in views if r["view_type"] == "base"
    }
    for r in views:
        r["p_o4_base"] = dict(r["p_o4"] if r["view_type"] == "counterfactual" else base_map[r["family_id"]])


# ---------------------------------------------------------------------------
# Firewall Gate + Builder Entrypoint
# ---------------------------------------------------------------------------


def _discover_extra_gate_paths(gate_dir: Path | None, explicit_paths: Sequence[Path]) -> list[Path]:
    found: list[Path] = []
    if gate_dir is not None:
        gdir = Path(gate_dir).expanduser()
        if gdir.is_dir():
            for pat in (
                "eval_invariance_gate*.jsonl*",
                "eval_invariance_gate*.parquet",
                "eval_invariance_gate*/*.jsonl*",
                "eval_invariance_gate*/*.parquet",
            ):
                for match in sorted(gdir.glob(pat)):
                    if match.is_file() and match not in found:
                        found.append(match)
    for p in explicit_paths:
        ep = Path(p).expanduser()
        if ep.is_file() and ep not in found:
            found.append(ep)
    return found


def _build_recursive_eval_six_gram_firewall(
    *,
    fixed1k_path: Path | None = None,
    eval_cal_dir: Path | None = None,
    extra_eval_paths: Sequence[Path] = (),
) -> tuple[SixGramFirewall, dict[str, int]]:
    """Seed `SixGramFirewall` recursively across all nested lists/dicts, skipping empty ASCII normalizations."""
    fw = SixGramFirewall(n=6, max_eval_df_frac=0.05)
    seed_counts: dict[str, int] = {}

    def _seed_obj(obj: Mapping[str, Any]) -> int:
        cnt = 0
        for frag in extract_all_row_text_fragments(obj):
            if len(strip_template_boilerplate(frag).split()) < 6:
                continue
            fw.add_protected(frag)
            cnt += 1
        return cnt

    eval_files: list[Path] = []
    if fixed1k_path is not None:
        fx = Path(fixed1k_path).expanduser()
        if fx.is_file():
            eval_files.append(fx)
    if eval_cal_dir is not None:
        ec_dir = Path(eval_cal_dir).expanduser()
        for fname in EVAL_CAL_SEED_FILES:
            p = ec_dir / fname
            if p.is_file():
                eval_files.append(p)
    for ep in extra_eval_paths:
        p = Path(ep).expanduser()
        if p.is_file() and p not in eval_files:
            eval_files.append(p)

    for p in eval_files:
        cnt = 0
        suf = p.suffix.lower()
        if suf in (".jsonl", ".ndjson", ".gz"):
            opener = gzip.open if suf == ".gz" else Path.open
            with opener(p, "rt", encoding="utf-8") as fh:  # type: ignore[arg-type]
                for line in fh:
                    line = line.strip()
                    if line:
                        cnt += _seed_obj(json.loads(line))
        elif suf == ".parquet":
            import pyarrow.parquet as pq

            pf = pq.ParquetFile(str(p))
            for batch in pf.iter_batches(batch_size=4096):
                for row in batch.to_pylist():
                    cnt += _seed_obj(row)
        seed_counts[p.name] = cnt

    return fw, seed_counts


def _family_passes_firewall(
    views: Sequence[Mapping[str, Any]],
    *,
    fw_idx: EvalFirewallIndex,
    six_fw: Any,
) -> tuple[bool, str | None]:
    for row in views:
        if str(row.get("id") or "") in fw_idx.case_ids or str(row.get("family_id") or "") in fw_idx.case_ids:
            return False, "eval_case_id_collision"
        frags = extract_all_row_text_fragments(
            {
                "state": row["state"],
                "question": row["question"],
                "options": row["options"],
            }
        )
        if not frags:
            frags = [json.dumps(row["state"], ensure_ascii=False), str(row["question"])]
        for frag in frags:
            fp = text_fingerprint(frag)
            if fp and fp in fw_idx.text_hashes:
                return False, "eval_hash_collision"
            if len(strip_template_boilerplate(frag).split()) < 6:
                continue
            hit, _ = six_fw.check_contaminated(frag, dedup_train=False)
            if hit:
                return False, "six_gram_collision"
    return True, None


def build_failure_family_pack_v1(
    *,
    out_dir: Path = DEFAULT_OUT_DIR,
    firewall_path: Path = DEFAULT_FIREWALL_PATH,
    fixed1k_path: Path | None = DEFAULT_FIXED1K_PATH,
    eval_cal_dir: Path | None = DEFAULT_EVAL_CAL_DIR,
    gate_dir: Path | None = DEFAULT_GATE_GLOB_DIR,
    extra_six_gram_eval: Sequence[Path] = (),
    broad_qa_path: Path = DEFAULT_BROAD_QA_PATH,
    reasoning_v2_path: Path = DEFAULT_REASONING_V2_PATH,
    entity_other_path: Path = DEFAULT_ENTITY_OTHER_PATH,
    guardrail_v3_path: Path = DEFAULT_GUARDRAIL_V3_PATH,
    teacher_model: str = DEFAULT_TEACHER_MODEL,
    synth_per_slice: int = 240,
    real_per_slice: int = 160,
    val_frac: float = 0.10,
    num_shuffles: int = 3,
    seed: int = 20261202,
    mock_teacher: bool = False,
    no_teacher: bool = False,
    offline_synthetic_only: bool = False,
    max_seq_len: int = 4096,
    batch_size: int = 32,
) -> dict[str, Any]:
    """Build and firewall-certify `failure_family_pack_v1` with optional `Herb-380M o4` targets."""
    if mock_teacher and no_teacher:
        raise ValueError("--mock-teacher and --no-teacher cannot both be enabled")
    fw_idx, fw_sha = load_fail_closed_firewall(firewall_path)
    extra_eval = _discover_extra_gate_paths(gate_dir, extra_six_gram_eval)
    six_fw, six_seed_counts = _build_recursive_eval_six_gram_firewall(
        fixed1k_path=fixed1k_path,
        eval_cal_dir=eval_cal_dir,
        extra_eval_paths=extra_eval,
    )

    rng = random.Random(int(seed))
    gen_map: dict[str, Callable[[int, int], list[FamilySpec]]] = {
        "arcC": _gen_arcc_families,
        "router": _gen_router_families,
        "nli4ct": _gen_nli4ct_families,
        "entity_other": _gen_entity_other_families,
        "when2call": _gen_when2call_families,
    }
    real_by_slice = (
        {s: [] for s in SLICES}
        if offline_synthetic_only or real_per_slice <= 0
        else _load_real_commercial_families(
            per_slice_cap=int(real_per_slice) * 2,
            seed=seed,
            broad_qa_path=broad_qa_path.expanduser(),
            reasoning_v2_path=reasoning_v2_path.expanduser(),
            entity_other_path=entity_other_path.expanduser(),
            guardrail_v3_path=guardrail_v3_path.expanduser(),
        )
    )

    drop_stats: Counter[str] = Counter()
    seen_base_fps: set[str] = set()
    kept_families: dict[str, list[list[dict[str, Any]]]] = {s: [] for s in SLICES}

    for sl in SLICES:
        synth_specs = gen_map[sl](int(synth_per_slice), seed)
        real_specs = real_by_slice.get(sl, [])[: int(real_per_slice)]
        all_specs = synth_specs + real_specs
        for spec in all_specs:
            if classify_license_tier(spec.license_name) != "commercial_clean":
                drop_stats["blocked_license"] += 1
                continue
            base_fp = normalize_text_for_hash(json.dumps(spec.state, sort_keys=True, ensure_ascii=False)) + "||" + normalize_text_for_hash(spec.question)
            if base_fp in seen_base_fps:
                drop_stats["duplicate_family"] += 1
                continue
            views = expand_family_to_views(spec, num_shuffles=num_shuffles, rng=rng)
            ok, reason = _family_passes_firewall(views, fw_idx=fw_idx, six_fw=six_fw)
            if not ok:
                drop_stats[str(reason or "firewall_dropped")] += 1
                continue
            seen_base_fps.add(base_fp)
            kept_families[sl].append(views)

    # Stratified family_id-disjoint train/val split
    train_views: list[dict[str, Any]] = []
    val_views: list[dict[str, Any]] = []
    train_fids: set[str] = set()
    val_fids: set[str] = set()

    for sl in SLICES:
        fams = kept_families[sl]
        if len(fams) < 2:
            raise RuntimeError(f"Slice {sl!r} has fewer than 2 clean families ({len(fams)}).")
        rng.shuffle(fams)
        n_val = max(1, min(len(fams) - 1, int(round(len(fams) * float(val_frac)))))
        for grp in fams[:n_val]:
            val_fids.add(grp[0]["family_id"])
            for r in grp:
                r["split"] = "val"
                val_views.append(r)
        for grp in fams[n_val:]:
            train_fids.add(grp[0]["family_id"])
            for r in grp:
                r["split"] = "train"
                train_views.append(r)

    assert train_fids.isdisjoint(val_fids), "train and val family_ids must be strictly disjoint"

    all_views = train_views + val_views
    if no_teacher:
        for row in all_views:
            row["p_o4"] = None
            row["p_o4_base"] = None
            row["teacher_model"] = "none"
            row["teacher_orders"] = 0
    elif mock_teacher:
        _score_views_mock(all_views, seed=seed)
    else:
        score_views_herb380m_o4(
            all_views,
            model_path=teacher_model,
            max_seq_len=max_seq_len,
            batch_size=batch_size,
        )

    # Fail-closed post-build audit using official audit_training_rows (marked split="train" for firewall check)
    audit_payload = [
        {
            "id": r["id"],
            "state": r["state"],
            "question": r["question"],
            "source": r["source"],
            "source_repo": r["source_repo"],
            "split": "train",
            "license": r["license"],
            "license_tier": r["license_tier"],
        }
        for r in all_views
    ]
    fw_audit = audit_training_rows(
        audit_payload,
        fw_idx,
        required_license_tier="commercial_clean",
        check_multimodal_phrasing=False,
    )
    if fw_audit.get("verdict") != "GO" or int(fw_audit.get("total_violations", 1)) != 0:
        raise RuntimeError(f"Fail-closed EvalFirewall audit failed: {fw_audit}")

    # Write outputs
    out_path = Path(out_dir).expanduser()
    out_path.mkdir(parents=True, exist_ok=True)
    train_path = out_path / "train.jsonl"
    val_path = out_path / "val.jsonl"

    with train_path.open("w", encoding="utf-8") as fh:
        for r in train_views:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    with val_path.open("w", encoding="utf-8") as fh:
        for r in val_views:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    slice_counts = dict(Counter(r["slice"] for r in all_views))
    view_counts = dict(Counter(r["view_type"] for r in all_views))
    kind_counts = dict(Counter(r["kind"] for r in all_views))
    license_counts = dict(Counter(r["license"] for r in all_views))
    cf_flip_count = sum(1 for r in all_views if r["view_type"] == "counterfactual")

    receipt = {
        "schema_version": "failure_family_receipt_v1",
        "verdict": "GO",
        "total_violations": 0,
        "six_gram_collisions": 0,
        "karpo_kd_rows": 0,
        "family_disjoint_train_val": True,
        "train_family_count": len(train_fids),
        "val_family_count": len(val_fids),
        "total_rows": len(all_views),
        "train_rows": len(train_views),
        "val_rows": len(val_views),
        "counterfactual_flip_rows": cf_flip_count,
        "firewall_path": str(Path(firewall_path).expanduser()),
        "firewall_sha256": fw_sha,
        "firewall_text_hash_count": len(fw_idx.text_hashes),
        "extra_gate_paths": [str(p) for p in extra_eval],
        "six_gram_seed_counts": six_seed_counts,
        "dropped_counts": dict(drop_stats),
        "license_counts": license_counts,
        "audit": fw_audit,
    }
    receipt_path = out_path / "eval_firewall_receipt.json"
    receipt_path.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    manifest = {
        "schema_version": "failure_family_v1",
        "pack": "failure_family_pack_v1",
        "teacher_model": (
            "none"
            if no_teacher
            else ("mock-herb-380m-o4" if mock_teacher else str(teacher_model))
        ),
        "teacher_orders": 0 if no_teacher else 4,
        "train_jsonl": "train.jsonl",
        "val_jsonl": "val.jsonl",
        "train_sha256": file_sha256(train_path),
        "val_sha256": file_sha256(val_path),
        "receipt_sha256": file_sha256(receipt_path),
        "train_families": len(train_fids),
        "val_families": len(val_fids),
        "train_rows": len(train_views),
        "val_rows": len(val_views),
        "slice_counts": slice_counts,
        "view_type_counts": view_counts,
        "kind_counts": kind_counts,
        "license_counts": license_counts,
        "family_disjoint_train_val": True,
        "eval_firewall_verdict": "GO",
        "eval_firewall_total_violations": 0,
    }
    (out_path / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return {"manifest": manifest, "receipt": receipt}


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Build Phase 2 failure_family_pack_v1 with Herb-380M o4 targets.")
    p.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    p.add_argument("--firewall", type=Path, default=DEFAULT_FIREWALL_PATH)
    p.add_argument("--fixed1k-path", type=Path, default=DEFAULT_FIXED1K_PATH)
    p.add_argument("--eval-cal-dir", type=Path, default=DEFAULT_EVAL_CAL_DIR)
    p.add_argument("--gate-dir", type=Path, default=DEFAULT_GATE_GLOB_DIR)
    p.add_argument("--extra-six-gram-eval", type=Path, nargs="*", default=())
    p.add_argument("--broad-qa-path", type=Path, default=DEFAULT_BROAD_QA_PATH)
    p.add_argument("--reasoning-v2-path", type=Path, default=DEFAULT_REASONING_V2_PATH)
    p.add_argument("--entity-other-path", type=Path, default=DEFAULT_ENTITY_OTHER_PATH)
    p.add_argument("--guardrail-v3-path", type=Path, default=DEFAULT_GUARDRAIL_V3_PATH)
    p.add_argument("--teacher-model", type=str, default=DEFAULT_TEACHER_MODEL)
    p.add_argument("--synth-per-slice", type=int, default=240)
    p.add_argument("--real-per-slice", type=int, default=160)
    p.add_argument("--val-frac", type=float, default=0.10)
    p.add_argument("--num-shuffles", type=int, default=3)
    p.add_argument("--seed", type=int, default=20261202)
    p.add_argument("--max-seq-len", type=int, default=4096)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--mock-teacher", action="store_true")
    p.add_argument("--no-teacher", action="store_true")
    p.add_argument("--offline-synthetic-only", action="store_true")
    return p.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    res = build_failure_family_pack_v1(
        out_dir=args.out_dir,
        firewall_path=args.firewall,
        fixed1k_path=args.fixed1k_path,
        eval_cal_dir=args.eval_cal_dir,
        gate_dir=args.gate_dir,
        extra_six_gram_eval=args.extra_six_gram_eval,
        broad_qa_path=args.broad_qa_path,
        reasoning_v2_path=args.reasoning_v2_path,
        entity_other_path=args.entity_other_path,
        guardrail_v3_path=args.guardrail_v3_path,
        teacher_model=args.teacher_model,
        synth_per_slice=int(args.synth_per_slice),
        real_per_slice=int(args.real_per_slice),
        val_frac=float(args.val_frac),
        num_shuffles=int(args.num_shuffles),
        seed=int(args.seed),
        mock_teacher=bool(args.mock_teacher),
        no_teacher=bool(args.no_teacher),
        offline_synthetic_only=bool(args.offline_synthetic_only),
        max_seq_len=int(args.max_seq_len),
        batch_size=int(args.batch_size),
    )
    print(json.dumps(res["manifest"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
