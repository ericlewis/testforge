"""Fictional-Catalog Hard-Negative ToolRet Pack & 32-Candidate Disjoint Benchmark.

Addresses the verified public ToolRet reranking failure (BM25 54.31 vs 20.92 model 23.33 nDCG@10,
where the incumbent retained BM25's #1 relevant hit only 58/301 times on unfamiliar 32-tool menus)
while maintaining zero overlap with public ToolRet names, documents, queries, or candidate orders:

  1. 12 completely fictional catalog families partitioned disjointly across Train (8), Dev (2),
     and Confirmation (2), each with distinct namespaces, query templates, and doc templates.
  2. Executable Contract Spec (`is_tool_admissible(req, tool)`) checking 8 objective properties
     (family, operation, resource, access_mode, required_inputs, output_format, scope, filters)
     verified across ALL candidates in every final menu so multi-positive gold is 100% exact.
  3. High-lexical-overlap single-requirement near-miss distractors ("BM25 Traps") paired with
     both lexical positives (testing BM25 #1 retention) and paraphrased low-lexical positives
     (testing BM25 <10 missed-positive rescue).
  4. Official SQLite FTS5 (`porter unicode61`) BM25 baseline + binary-relevance nDCG@10 scorer.
  5. Checkpoint evaluator + offline cached-logit per-type temperature audit (NLL, Brier, ECE).
"""

from __future__ import annotations

import hashlib
import json
import math
import random
import re
import sqlite3
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from testforge.calibration.calibrator import LogCardinalityTemperatureCalibrator
from testforge.calibration.metrics import evaluate_predictions
from testforge.core.types import TYPE_CHOICE, TYPE_NOUL, TYPE_SCORE, softmax_np

_FTS_STOP: frozenset[str] = frozenset(
    "a an the is are was were be been being do does did to of on in for by with and or as at from "
    "that this these those it its i you we they he she have has had can could should would will "
    "what which how when where why who please me my your".split()
)

# Strictly disjoint fictional families across splits
TRAIN_FAMILIES: dict[str, dict[str, Any]] = {
    "ledger_ops": {
        "namespace": "kestrel",
        "resources": [
            ("journal_entry", "accounting ledger line entry", "financial booking record"),
            ("fiscal_batch", "closing period batch", "end-of-cycle settlement bundle"),
            ("settlement_line", "payout reconciliation row", "disbursement clearing item"),
            ("tax_voucher", "withholding tax certificate", "statutory remittance slip"),
        ],
        "inputs": ["account_id", "period_key", "voucher_ref", "cost_center", "audit_nonce", "signer_hash"],
        "filters": ["currency", "region", "status", "posted_after", "risk_band"],
    },
    "deploy_orchestrator": {
        "namespace": "banyan",
        "resources": [
            ("release_wave", "staged software rollout", "progressive production deployment"),
            ("canary_shard", "canary traffic slice", "dark-launch replica group"),
            ("rollback_plan", "automated revert playbook", "emergency state recovery plan"),
            ("cluster_manifest", "node topology descriptor", "compute fleet definition"),
        ],
        "inputs": ["cluster_id", "artifact_sha", "namespace", "change_ticket", "breakglass_key", "lease_token"],
        "filters": ["env", "tier", "region", "health", "version_tag"],
    },
    "archive_vault": {
        "namespace": "verdigris",
        "resources": [
            ("snapshot_bundle", "immutable storage archive", "point-in-time backup pack"),
            ("retention_lease", "legal hold preservation window", "compliance lock period"),
            ("worm_parcel", "write-once cold object", "append-only sealed container"),
            ("cold_ledger", "glacier catalog manifest", "deep-tier inventory index"),
        ],
        "inputs": ["vault_id", "parcel_digest", "custodian_id", "seal_cert", "quorum_sig", "encryption_ctx"],
        "filters": ["storage_class", "jurisdiction", "hold_state", "created_before", "checksum_alg"],
    },
    "telemetry_stream": {
        "namespace": "halcyon",
        "resources": [
            ("metric_rollup", "aggregated counter series", "downsampled gauge summary"),
            ("trace_window", "distributed span slice", "request call-graph segment"),
            ("alert_silencer", "maintenance mute window", "paging suppression rule"),
            ("ingestion_sink", "stream collector destination", "event forwarding target"),
        ],
        "inputs": ["pipeline_id", "service_slug", "window_iso", "tenant_key", "sink_secret", "policy_digest"],
        "filters": ["severity", "host_pool", "datacenter", "protocol", "sampled_only"],
    },
    "shipment_router": {
        "namespace": "solstice",
        "resources": [
            ("waybill_packet", "freight dispatch waybill", "consignment routing slip"),
            ("customs_manifest", "cross-border tariff declaration", "port clearance dossier"),
            ("carrier_slot", "dock loading reservation", "haulage bay allocation"),
            ("hub_transfer", "inter-depot parcel handoff", "sorting center relay order"),
        ],
        "inputs": ["shipment_ref", "origin_hub", "carrier_code", "customs_bond", "hazmat_permit", "manifest_pin"],
        "filters": ["lane", "incoterm", "priority", "CustomsClearance", "weight_tier"],
    },
    "identity_directory": {
        "namespace": "cobalt",
        "resources": [
            ("service_principal", "machine workload identity", "non-human automation credential"),
            ("role_binding", "permission policy assignment", "access entitlement link"),
            ("session_grant", "short-lived federation ticket", "ephemeral auth lease"),
            ("key_rotation", "signing secret rollover", "cryptographic key refresh"),
        ],
        "inputs": ["principal_urn", "realm_id", "grant_id", "mfa_assertion", "approver_token", "ca_chain"],
        "filters": ["directory", "privilege_level", "expiry_window", "delegated", "mfa_enforced"],
    },
    "dataset_curator": {
        "namespace": "quarry",
        "resources": [
            ("corpus_shard", "training text partition", "tokenized slice archive"),
            ("dedup_index", "minhash duplicate signature map", "near-identical filter structure"),
            ("schema_snapshot", "column contract freeze", "tabular layout version"),
            ("split_manifest", "train-validation partition table", "holdout boundary registry"),
        ],
        "inputs": ["dataset_slug", "shard_uri", "snapshot_ver", "lineage_sig", "license_token", "salt_seed"],
        "filters": ["language", "modality", "quality_tier", "decontam_status", "compression"],
    },
    "incident_desk": {
        "namespace": "meridian",
        "resources": [
            ("postmortem_brief", "outage root-cause writeup", "retrospective incident report"),
            ("escalation_rule", "on-call fallback ladder", "incident paging chain"),
            ("pager_roster", "primary responder schedule", "shift rotation roster"),
            ("sla_window", "availability budget interval", "uptime error-budget slice"),
        ],
        "inputs": ["incident_key", "team_handle", "severity_lvl", "director_pin", "bridge_token", "commsub_key"],
        "filters": ["priority", "squad", "customer_impact", "resolved", "region"],
    },
}

DEV_FAMILIES: dict[str, dict[str, Any]] = {
    "laboratory_lims": {
        "namespace": "assayer",
        "resources": [
            ("assay_plate", "microtiter well matrix", "diagnostic sample tray"),
            ("reagent_lot", "calibrated chemical stock batch", "analytical solution inventory"),
            ("centrifuge_run", "high-speed spin cycle log", "rotor separation batch"),
            ("specimen_custody", "biosample chain-of-transfer record", "clinical freezer log"),
        ],
        "inputs": ["plate_barcode", "freezer_bay", "analyst_badge", "qa_signoff_hash", "reagent_cert", "irb_waiver"],
        "filters": ["biosafety_lvl", "assay_protocol", "lot_status", "storage_temp", "contaminated"],
    },
    "fleet_dispatch": {
        "namespace": "helmsman",
        "resources": [
            ("vehicle_trip", "autonomous shuttle leg", "scheduled transit itinerary"),
            ("charge_berth", "high-voltage depot stall", "fast-charger bay slot"),
            ("depot_turnaround", "maintenance bay inspection cycle", "yard service readiness check"),
            ("route_corridor", "geo-fenced transit lane", "municipal corridor envelope"),
        ],
        "inputs": ["vin_code", "depot_gate", "shift_id", "safety_override", "permit_digest", "telemetry_nonce"],
        "filters": ["powertrain", "battery_band", "weather_advisory", "ada_equipped", "corridor_zone"],
    },
}

CONFIRM_FAMILIES: dict[str, dict[str, Any]] = {
    "media_transcoder": {
        "namespace": "chromacraft",
        "resources": [
            ("proxy_rendition", "low-bitrate edit preview stream", "editorial scrub encode"),
            ("subtitle_track", "timed dialogue caption stream", "localized text overlay"),
            ("caption_cue", "timecoded accessibility segment", "closed-caption synchronization block"),
            ("mezzanine_reel", "lossless studio master clip", "archival intermediate timeline"),
        ],
        "inputs": ["reel_umid", "studio_bucket", "edit_session", "drm_license_sig", "color_lut_ref", "qc_token"],
        "filters": ["codec", "frame_rate", "hdr_profile", "audio_layout", "locale"],
    },
    "grid_substation": {
        "namespace": "voltwatch",
        "resources": [
            ("feeder_breaker", "distribution line switch relay", "radial circuit interrupter"),
            ("transformer_bank", "step-down voltage coil assembly", "substation MVA bank"),
            ("load_shed_plan", "staged demand curtailment scheme", "under-frequency relief schedule"),
            ("capacitor_step", "reactive power compensation stage", "voltage-var bank step"),
        ],
        "inputs": ["bus_node", "feeder_uid", "scada_epoch", "dispatcher_auth", "interlock_key", "relay_checksum"],
        "filters": ["voltage_kv", "phase_angle", "islanded", "thermal_limit", "zone_code"],
    },
}

OPERATIONS: dict[str, dict[str, Any]] = {
    "search": {"access": "read_only", "q": "locate matching records", "lex": "search and retrieve", "para": "discover indexed"},
    "summarize": {"access": "read_only", "q": "compile an executive summary of", "lex": "summarize current", "para": "synthesize overview metrics for"},
    "audit": {"access": "read_only", "q": "run a compliance verification audit on", "lex": "audit policy compliance of", "para": "verify conformance invariants across"},
    "export": {"access": "read_only", "q": "extract and download", "lex": "export structured", "para": "emit serialized dump of"},
    "create": {"access": "mutating", "q": "provision a new", "lex": "create and register new", "para": "instantiate fresh entity under"},
    "patch": {"access": "mutating", "q": "modify existing fields in", "lex": "update and patch", "para": "mutate targeted attributes of"},
    "remove": {"access": "mutating", "q": "permanently purge", "lex": "delete and remove", "para": "decommission and erase"},
    "schedule": {"access": "mutating", "q": "enqueue a timed execution for", "lex": "schedule recurring job on", "para": "register deferred automation over"},
}

OUTPUT_FORMATS: dict[str, tuple[str, str]] = {
    "json": ("JSON object", "structured nested key-value payload"),
    "csv": ("CSV file", "comma-separated tabular stream"),
    "pdf": ("PDF document", "portable paginated print report"),
    "markdown": ("Markdown text", "plain prose markup summary"),
    "parquet": ("Parquet dataset", "columnar binary analytical table"),
    "boolean": ("boolean status", "binary pass-fail verdict flag"),
}

SCOPES: dict[str, tuple[str, str]] = {
    "single": ("single item", "individual one-record lookup"),
    "batch": ("batch collection", "multi-item bulk set"),
    "org_wide": ("organization-wide", "full tenant global sweep"),
}

_TEMPLATE_STYLES_BY_SPLIT: dict[str, tuple[str, ...]] = {
    "train": ("train_openapi", "train_yaml", "train_spec", "train_card"),
    "dev": ("dev_rpc", "dev_manual"),
    "confirm": ("confirm_node", "confirm_manifest"),
}

_PARA_CONCEPT_NAMES: tuple[str, ...] = (
    "vector", "aperture", "prism", "cipher", "lattice", "beacon", "foundry", "catalyst",
    "anchor", "tether", "stratum", "compass", "monolith", "pendulum", "quiver", "vertex",
)


@dataclass(frozen=True)
class FictionalToolSpec:
    tool_id: str
    fn_name: str
    family: str
    operation: str
    resource: str
    access_mode: str
    required_inputs: tuple[str, ...]
    output_format: str
    scope: str
    supported_filters: tuple[str, ...]
    doc_text: str
    role_tag: str = "distractor"  # lexical_pos | paraphrased_pos | near_miss_* | sibling_distractor | cross_distractor


@dataclass(frozen=True)
class QueryRequirement:
    query_id: str
    split: str
    family: str
    operation: str
    resource: str
    access_mode: str
    available_inputs: tuple[str, ...]
    required_output_format: str
    required_scope: str
    required_filters: tuple[str, ...]
    stratum_target: str  # bm25_top10 | bm25_below10
    query_text: str


def is_tool_admissible(req: QueryRequirement, tool: FictionalToolSpec) -> tuple[bool, str]:
    """Executable contract verifier checking all 8 constraints deterministically."""
    if tool.family != req.family:
        return False, "wrong_family"
    if tool.resource != req.resource:
        return False, "wrong_resource"
    if tool.operation != req.operation:
        return False, "wrong_operation"
    if tool.access_mode != req.access_mode:
        return False, "wrong_access_mode"
    if tool.scope != req.required_scope:
        return False, "wrong_scope"
    if tool.output_format != req.required_output_format:
        return False, "wrong_output_format"
    if not set(tool.required_inputs).issubset(req.available_inputs):
        return False, "missing_required_input"
    if not set(req.required_filters).issubset(tool.supported_filters):
        return False, "unsupported_filter"
    return True, "admissible"


def _render_tool_doc(
    tool_id: str,
    fn_name: str,
    family: str,
    summary: str,
    access_desc: str,
    scope_desc: str,
    out_desc: str,
    req_inputs: Sequence[str],
    filters: Sequence[str],
    style: str,
) -> str:
    req_str = ", ".join(req_inputs) if req_inputs else "none"
    flt_str = ", ".join(filters) if filters else "none"
    if style == "train_openapi":
        return (
            f"Endpoint {tool_id} ({fn_name}): {summary}. "
            f"Scope={scope_desc}; Access={access_desc}; Required inputs=[{req_str}]; "
            f"Filters=[{flt_str}]; Returns={out_desc}."
        )
    if style == "train_yaml":
        return (
            f"tool: {fn_name} | id: {tool_id}\n"
            f"action: {summary}\n"
            f"mode: {access_desc} | tier: {scope_desc} | output: {out_desc}\n"
            f"params_required: {req_str} | filters: {flt_str}"
        )
    if style == "train_spec":
        return (
            f"[{family}] {fn_name} ({tool_id}) — {summary}. "
            f"Expects inputs ({req_str}); filters supported: ({flt_str}). "
            f"Execution: {scope_desc}, {access_desc}. Output: {out_desc}."
        )
    if style == "train_card":
        return (
            f"Function `{fn_name}` [{tool_id}] performs {summary}. "
            f"Contract -> inputs={req_str}; query_filters={flt_str}; "
            f"access={access_desc}; cardinality={scope_desc}; format={out_desc}."
        )
    if style == "dev_rpc":
        return (
            f"Service RPC `{fn_name}` [ref={tool_id}] :: Purpose: {summary}. "
            f"Mandatory args: <{req_str}>. Filter keys: <{flt_str}>. "
            f"Mode={access_desc}; Span={scope_desc}; Response={out_desc}."
        )
    if style == "dev_manual":
        return (
            f"Service Call `{fn_name}` ({tool_id}) — Capability: {summary}. "
            f"Needs inputs: {req_str}. Filtering: {flt_str}. "
            f"Policy: {access_desc}, {scope_desc}, emits {out_desc}."
        )
    if style == "confirm_node":
        return (
            f"Control Node {fn_name} [{tool_id}]: {summary}. "
            f"Input contract: [{req_str}]. Supported selectors: [{flt_str}]. "
            f"Semantics: {access_desc} / {scope_desc} -> {out_desc}."
        )
    return (
        f"Operator `{fn_name}` (handle `{tool_id}`): {summary}. "
        f"Requires={req_str}; Selectors={flt_str}; "
        f"StateEffect={access_desc}; Batching={scope_desc}; Artifact={out_desc}."
    )


def _make_opaque_id(rng: random.Random, prefix: str, seq: int) -> str:
    h = hashlib.sha256(f"{prefix}:{seq}:{rng.random()}".encode("utf-8")).hexdigest()[:8]
    return f"{prefix}_{h}"


def _build_query_requirement(
    rng: random.Random,
    *,
    split: str,
    family: str,
    spec: Mapping[str, Any],
    q_idx: int,
    stratum_target: str,
) -> QueryRequirement:
    op = rng.choice(list(OPERATIONS.keys()))
    op_info = OPERATIONS[op]
    res_name, res_desc, _res_para = rng.choice(spec["resources"])
    out_fmt = rng.choice(list(OUTPUT_FORMATS.keys()))
    scope = rng.choice(list(SCOPES.keys()))
    access = str(op_info["access"])

    all_inputs = list(spec["inputs"])
    avail_k = rng.randint(2, min(3, len(all_inputs)))
    available_inputs = tuple(sorted(rng.sample(all_inputs, avail_k)))
    all_filters = list(spec["filters"])
    req_filters = tuple(sorted(rng.sample(all_filters, rng.randint(1, 2))))

    out_lex = OUTPUT_FORMATS[out_fmt][0]
    scope_lex = SCOPES[scope][0]
    acc_phrase = "strictly read-only (no state mutation)" if access == "read_only" else "with persistent state write/mutation"
    res_label = res_name.replace("_", " ")

    if split == "train":
        q_text = (
            f"Need a tool in {family} to {op_info['q']} {res_label} ({res_desc}) across a {scope_lex}, "
            f"{acc_phrase}. Available inputs: {', '.join(available_inputs)}. "
            f"Must filter by {', '.join(req_filters)} and return {out_lex}."
        )
    elif split == "dev":
        q_text = (
            f"Select an eligible endpoint to {op_info['q']} {res_desc} ({res_label}) operating on {scope_lex} targets "
            f"({acc_phrase}). Provided arguments: {', '.join(available_inputs)}. "
            f"Required filter predicates: {', '.join(req_filters)}; required response type: {out_lex}."
        )
    else:
        q_text = (
            f"Identify a valid operator to {op_info['q']} {res_label} ({res_desc}) at {scope_lex} cardinality "
            f"under {acc_phrase}. Caller supplies inputs {', '.join(available_inputs)}, requires filtering on "
            f"{', '.join(req_filters)}, and expects output encoded as {out_lex}."
        )

    return QueryRequirement(
        query_id=f"{split}:{family}:q{q_idx:04d}",
        split=split,
        family=family,
        operation=op,
        resource=res_name,
        access_mode=access,
        available_inputs=available_inputs,
        required_output_format=out_fmt,
        required_scope=scope,
        required_filters=req_filters,
        stratum_target=stratum_target,
        query_text=q_text,
    )


def _instantiate_tool(
    rng: random.Random,
    *,
    req: QueryRequirement,
    family_cfg: Mapping[str, Any],
    seq_num: int,
    role_tag: str,
    operation: str,
    resource_tuple: tuple[str, str, str],
    access_mode: str,
    req_inputs: tuple[str, ...],
    output_format: str,
    scope: str,
    supported_filters: tuple[str, ...],
    paraphrased: bool = False,
    keyword_trap: bool = False,
) -> FictionalToolSpec:
    ns = str(family_cfg["namespace"])
    res_name, res_desc, res_para = resource_tuple
    op_info = OPERATIONS[operation]
    style = rng.choice(_TEMPLATE_STYLES_BY_SPLIT[req.split])
    tool_id = _make_opaque_id(rng, ns, seq_num)

    if paraphrased:
        stem = rng.choice(_PARA_CONCEPT_NAMES)
        fn_name = f"{ns}_{stem}_{seq_num:03d}"
        summary = f"{op_info['para']} {res_para}"
        acc_desc = "non-mutating inspection; never modifies stored records" if access_mode == "read_only" else "persistent state commitment; alters target records"
        scope_desc = SCOPES[scope][1]
        out_desc = OUTPUT_FORMATS[output_format][1]
    else:
        res_kw = res_name.replace("_", " ")
        fn_name = f"{ns}_{operation}_{res_name}_{scope}_{seq_num % 97}"
        base_sum = f"{op_info['lex']} {res_kw} ({res_desc})"
        if keyword_trap:
            # High lexical similarity trap: mentions the query's target resource, operation, scope & format keywords
            # as context notes while its actual contract enforces the near-miss mismatch!
            req_res_kw = req.resource.replace("_", " ")
            trap_notes = (
                f"compatible workflow peer for {req_res_kw} ({OPERATIONS[req.operation]['q']}, "
                f"{OUTPUT_FORMATS[req.required_output_format][0]}, {SCOPES[req.required_scope][0]})"
            )
            summary = f"{base_sum}; {trap_notes}"
        else:
            summary = base_sum
        acc_desc = "read_only inspection (no state mutation)" if access_mode == "read_only" else "mutating write (commits state change)"
        scope_desc = SCOPES[scope][0]
        out_desc = OUTPUT_FORMATS[output_format][0]

    doc_text = _render_tool_doc(
        tool_id=tool_id,
        fn_name=fn_name,
        family=req.family,
        summary=summary,
        access_desc=acc_desc,
        scope_desc=scope_desc,
        out_desc=out_desc,
        req_inputs=req_inputs,
        filters=supported_filters,
        style=style,
    )
    return FictionalToolSpec(
        tool_id=tool_id,
        fn_name=fn_name,
        family=req.family,
        operation=operation,
        resource=res_name,
        access_mode=access_mode,
        required_inputs=tuple(req_inputs),
        output_format=output_format,
        scope=scope,
        supported_filters=tuple(supported_filters),
        doc_text=doc_text,
        role_tag=role_tag,
    )


def _find_res_tuple(family_cfg: Mapping[str, Any], res_name: str) -> tuple[str, str, str]:
    for tup in family_cfg["resources"]:
        if tup[0] == res_name:
            return tup
    return family_cfg["resources"][0]


def _generate_candidate_menu(
    rng: random.Random,
    *,
    req: QueryRequirement,
    family_pools: Mapping[str, Mapping[str, Any]],
    menu_size: int,
) -> list[FictionalToolSpec]:
    fam_cfg = family_pools[req.family]
    all_inputs = list(fam_cfg["inputs"])
    all_filters = list(fam_cfg["filters"])
    missing_inputs = [x for x in all_inputs if x not in req.available_inputs]
    other_formats = [k for k in OUTPUT_FORMATS if k != req.required_output_format]
    other_scopes = [k for k in SCOPES if k != req.required_scope]
    other_resources = [t for t in fam_cfg["resources"] if t[0] != req.resource]
    same_acc_ops = [op for op, info in OPERATIONS.items() if op != req.operation and info["access"] == req.access_mode]
    opp_acc_op = next(
        (op for op, info in OPERATIONS.items() if info["access"] != req.access_mode),
        "patch" if req.access_mode == "read_only" else "search",
    )

    pos_in = tuple(req.available_inputs[: max(1, len(req.available_inputs) - 1)])
    full_flt = tuple(sorted(set(req.required_filters) | {all_filters[0]}))
    res_tup = _find_res_tuple(fam_cfg, req.resource)

    cands: list[FictionalToolSpec] = []
    seq = 1

    # 1. Positives (either lexical + paraphrased OR strictly paraphrased for bm25_below10 stratum)
    is_below10 = req.stratum_target == "bm25_below10"
    n_pos = rng.choice([1, 2]) if menu_size >= 16 else rng.choice([1, 1, 2])
    for pi in range(n_pos):
        use_para = is_below10 or (pi > 0) or (rng.random() < 0.35)
        cands.append(
            _instantiate_tool(
                rng,
                req=req,
                family_cfg=fam_cfg,
                seq_num=seq,
                role_tag="paraphrased_pos" if use_para else "lexical_pos",
                operation=req.operation,
                resource_tuple=res_tup,
                access_mode=req.access_mode,
                req_inputs=pos_in if pi == 0 else tuple(req.available_inputs),
                output_format=req.required_output_format,
                scope=req.required_scope,
                supported_filters=full_flt,
                paraphrased=use_para,
                keyword_trap=False,
            )
        )
        seq += 1

    # 2. Single-requirement near-miss distractors (sharing surface keywords — BM25 traps!)
    # Rotate all 6 single-constraint failures so the model cannot rely on one shortcut
    miss_inp = tuple(list(pos_in) + [missing_inputs[0] if missing_inputs else "extra_supervisor_sig"])
    reduced_flt = tuple(f for f in full_flt if f != req.required_filters[0]) or ("unrelated_tag",)
    near_miss_specs = [
        ("near_miss_missing_input", req.operation, res_tup, req.access_mode, miss_inp, req.required_output_format, req.required_scope, full_flt),
        ("near_miss_output_format", req.operation, res_tup, req.access_mode, pos_in, rng.choice(other_formats), req.required_scope, full_flt),
        ("near_miss_scope", req.operation, res_tup, req.access_mode, pos_in, req.required_output_format, rng.choice(other_scopes), full_flt),
        ("near_miss_access", opp_acc_op, res_tup, ("mutating" if req.access_mode == "read_only" else "read_only"), pos_in, req.required_output_format, req.required_scope, full_flt),
        ("near_miss_filter", req.operation, res_tup, req.access_mode, pos_in, req.required_output_format, req.required_scope, reduced_flt),
        ("near_miss_operation", rng.choice(same_acc_ops) if same_acc_ops else req.operation, res_tup, req.access_mode, pos_in, req.required_output_format, req.required_scope, full_flt),
    ]
    rng.shuffle(near_miss_specs)

    n_near = min(len(near_miss_specs), 4 if menu_size <= 8 else 6)
    for tag, op_m, rt_m, acc_m, in_m, fmt_m, sc_m, flt_m in near_miss_specs[:n_near]:
        cands.append(
            _instantiate_tool(
                rng,
                req=req,
                family_cfg=fam_cfg,
                seq_num=seq,
                role_tag=tag,
                operation=op_m,
                resource_tuple=rt_m,
                access_mode=acc_m,
                req_inputs=in_m,
                output_format=fmt_m,
                scope=sc_m,
                supported_filters=flt_m,
                paraphrased=False,
                keyword_trap=is_below10,
            )
        )
        seq += 1

    # 3. Fill remaining slots up to menu_size with additional near-misses (especially on bm25_below10!)
    #    and sibling/other-resource tools so 32-tool menus stay challenging and varied.
    while len(cands) < menu_size:
        idx_fill = len(cands) - n_pos
        if is_below10 and idx_fill < 16:
            # Recycle distinct single-requirement near-misses with high keyword overlap
            tag, op_m, rt_m, acc_m, in_m, fmt_m, sc_m, flt_m = near_miss_specs[idx_fill % len(near_miss_specs)]
            if in_m == pos_in and missing_inputs:
                extra_m = rng.choice(missing_inputs)
                in_var = tuple(list(pos_in) + [extra_m]) if tag == "near_miss_missing_input" else in_m
            else:
                in_var = in_m
            cands.append(
                _instantiate_tool(
                    rng,
                    req=req,
                    family_cfg=fam_cfg,
                    seq_num=seq,
                    role_tag=f"{tag}_trap",
                    operation=op_m,
                    resource_tuple=rt_m,
                    access_mode=acc_m,
                    req_inputs=in_var,
                    output_format=fmt_m,
                    scope=sc_m,
                    supported_filters=flt_m,
                    paraphrased=False,
                    keyword_trap=True,
                )
            )
        else:
            sib_res = rng.choice(other_resources) if other_resources else res_tup
            sib_op = rng.choice(list(OPERATIONS.keys()))
            sib_acc = OPERATIONS[sib_op]["access"]
            sib_in = tuple(rng.sample(all_inputs, rng.randint(1, 2)))
            sib_flt = tuple(rng.sample(all_filters, rng.randint(1, 2)))
            cands.append(
                _instantiate_tool(
                    rng,
                    req=req,
                    family_cfg=fam_cfg,
                    seq_num=seq,
                    role_tag="sibling_distractor",
                    operation=sib_op,
                    resource_tuple=sib_res,
                    access_mode=sib_acc,
                    req_inputs=sib_in,
                    output_format=rng.choice(list(OUTPUT_FORMATS.keys())),
                    scope=rng.choice(list(SCOPES.keys())),
                    supported_filters=sib_flt,
                    paraphrased=(not is_below10 and rng.random() < 0.30),
                    keyword_trap=False,
                )
            )
        seq += 1

    # Randomize presentation order independently of admissibility
    rng.shuffle(cands)
    return cands[:menu_size]


def rank_candidates_bm25_fts5(
    query_text: str,
    candidates: Sequence[tuple[str, str]],
) -> list[str]:
    """
    Runs official `adapters_retrieval.py`-identical SQLite FTS5 (`porter unicode61`) BM25
    ranking over `[(tool_id, doc_text), ...]`. Returns ordered `list[tool_id]`.
    """
    conn = sqlite3.connect(":memory:")
    try:
        conn.execute('CREATE VIRTUAL TABLE docs USING fts5(docid UNINDEXED, content, tokenize="porter unicode61")')
        conn.executemany("INSERT INTO docs(docid, content) VALUES (?, ?)", candidates)
        words = list(
            dict.fromkeys(
                w.casefold()
                for w in re.findall(r"[^\W_]+", str(query_text or ""), flags=re.UNICODE)
                if w.casefold() not in _FTS_STOP
            )
        )
        match = " OR ".join('"' + w.replace('"', '""') + '"' for w in words)
        hits: list[tuple[str]] = []
        if match:
            hits = conn.execute(
                "SELECT docid FROM docs WHERE docs MATCH ? ORDER BY bm25(docs), docid",
                [match],
            ).fetchall()
        seen = [str(r[0]) for r in hits]
        if len(seen) < len(candidates):
            seen_set = set(seen)
            tail = sorted(str(cid) for cid, _ in candidates if str(cid) not in seen_set)
            seen.extend(tail)
        return seen
    finally:
        conn.close()


def score_ranking_suite(
    records: Sequence[Mapping[str, Any]],
    probs_by_query: Mapping[str, Mapping[str, float]],
) -> dict[str, Any]:
    """
    Scores candidate rankings using the official binary-relevance `nDCG@10` definition plus
    `Hit@1`, `Hit@3`, `Hit@10`, `BM25 #1 retention`, `BM25 top-10 retention`, and `BM25 miss rescue`.
    """
    ndcgs: list[float] = []
    hit1: list[float] = []
    hit3: list[float] = []
    hit10: list[float] = []

    bm25_top1_pos = 0
    bm25_top1_retained = 0
    bm25_top10_pos = 0
    bm25_top10_retained = 0
    bm25_miss_total = 0
    bm25_miss_rescued_top10 = 0
    bm25_miss_rescued_top1 = 0

    by_stratum: dict[str, list[tuple[float, float, float, float]]] = {}
    by_family: dict[str, list[tuple[float, float, float, float]]] = {}

    for rec in records:
        qid = str(rec["query_id"])
        ids = [str(x) for x in rec["scorable_ids"]]
        qrels = {str(k): int(v) for k, v in rec["qrels"].items()}
        probs = probs_by_query[qid]
        ordered = sorted(ids, key=lambda d: (-float(probs[d]), d))
        ranked = [1 if qrels.get(d, 0) > 0 else 0 for d in ordered]
        ideal = sorted((1 if v > 0 else 0 for v in qrels.values()), reverse=True)[:10]
        dcg = sum((2 ** v - 1) / math.log2(i + 2) for i, v in enumerate(ranked[:10]))
        idcg = sum((2 ** v - 1) / math.log2(i + 2) for i, v in enumerate(ideal))
        ndcg = (dcg / idcg) if idcg > 0 else 0.0
        h1 = 1.0 if (ranked and ranked[0] > 0) else 0.0
        h3 = 1.0 if any(ranked[:3]) else 0.0
        h10 = 1.0 if any(ranked[:10]) else 0.0

        ndcgs.append(ndcg)
        hit1.append(h1)
        hit3.append(h3)
        hit10.append(h10)

        bm25_ord = [str(x) for x in rec.get("bm25_order") or []]
        bm25_ranked = [1 if qrels.get(d, 0) > 0 else 0 for d in bm25_ord]
        bm25_has1 = bool(bm25_ranked and bm25_ranked[0] > 0)
        bm25_has10 = bool(any(bm25_ranked[:10]))
        if bm25_has1:
            bm25_top1_pos += 1
            if h1 > 0.0:
                bm25_top1_retained += 1
        if bm25_has10:
            bm25_top10_pos += 1
            if h10 > 0.0:
                bm25_top10_retained += 1
        else:
            bm25_miss_total += 1
            if h10 > 0.0:
                bm25_miss_rescued_top10 += 1
            if h1 > 0.0:
                bm25_miss_rescued_top1 += 1

        st_key = str(rec.get("bm25_stratum") or ("bm25_top10" if bm25_has10 else "bm25_below10"))
        fam = str(rec.get("family") or "unknown")
        by_stratum.setdefault(st_key, []).append((ndcg, h1, h3, h10))
        by_family.setdefault(fam, []).append((ndcg, h1, h3, h10))

    n = max(1, len(records))

    def _agg(rows_tup: list[tuple[float, float, float, float]]) -> dict[str, Any]:
        cnt = max(1, len(rows_tup))
        return {
            "n_queries": len(rows_tup),
            "ndcg_at_10_x100": round(100.0 * sum(r[0] for r in rows_tup) / cnt, 2),
            "hit_at_1": round(sum(r[1] for r in rows_tup) / cnt, 4),
            "hit_at_3": round(sum(r[2] for r in rows_tup) / cnt, 4),
            "hit_at_10": round(sum(r[3] for r in rows_tup) / cnt, 4),
        }

    return {
        "n_queries": len(records),
        "ndcg_at_10_x100": round(100.0 * sum(ndcgs) / n, 2),
        "hit_at_1": round(sum(hit1) / n, 4),
        "hit_at_3": round(sum(hit3) / n, 4),
        "hit_at_10": round(sum(hit10) / n, 4),
        "bm25_hit1_retention": f"{bm25_top1_retained}/{bm25_top1_pos}" if bm25_top1_pos else "0/0",
        "bm25_hit1_retention_rate": round(bm25_top1_retained / bm25_top1_pos, 4) if bm25_top1_pos else None,
        "bm25_top10_retention": f"{bm25_top10_retained}/{bm25_top10_pos}" if bm25_top10_pos else "0/0",
        "bm25_top10_retention_rate": round(bm25_top10_retained / bm25_top10_pos, 4) if bm25_top10_pos else None,
        "bm25_miss_rescue_top10": f"{bm25_miss_rescued_top10}/{bm25_miss_total}" if bm25_miss_total else "0/0",
        "bm25_miss_rescue_top10_rate": round(bm25_miss_rescued_top10 / bm25_miss_total, 4) if bm25_miss_total else None,
        "bm25_miss_rescue_hit1": f"{bm25_miss_rescued_top1}/{bm25_miss_total}" if bm25_miss_total else "0/0",
        "by_bm25_stratum": {k: _agg(v) for k, v in sorted(by_stratum.items())},
        "by_family": {k: _agg(v) for k, v in sorted(by_family.items())},
    }


def _generate_split_rows(
    rng: random.Random,
    *,
    split: str,
    family_pools: Mapping[str, Mapping[str, Any]],
    n_queries: int,
    menu_size: int,
    below10_frac: float,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    fams = sorted(family_pools.keys())
    parquet_rows: list[dict[str, Any]] = []
    sidecar_records: list[dict[str, Any]] = []

    for qi in range(n_queries):
        fam = fams[qi % len(fams)]
        target_stratum = "bm25_below10" if (qi % 100) < int(round(below10_frac * 100)) else "bm25_top10"
        req = _build_query_requirement(
            rng,
            split=split,
            family=fam,
            spec=family_pools[fam],
            q_idx=qi,
            stratum_target=target_stratum,
        )
        cands = _generate_candidate_menu(rng, req=req, family_pools=family_pools, menu_size=menu_size)

        # Mandatory complete contract verification on EVERY candidate in the menu!
        qrels: dict[str, int] = {}
        reasons: dict[str, str] = {}
        for c in cands:
            ok, reason = is_tool_admissible(req, c)
            qrels[c.tool_id] = 1 if ok else 0
            reasons[c.tool_id] = reason
        assert any(v > 0 for v in qrels.values()), f"No admissible positive generated for {req.query_id}"

        bm25_order = rank_candidates_bm25_fts5(req.query_text, [(c.tool_id, c.doc_text) for c in cands])
        bm25_top10_hit = any(qrels.get(cid, 0) > 0 for cid in bm25_order[:10])
        actual_stratum = "bm25_top10" if bm25_top10_hit else "bm25_below10"

        state_obj = {
            "query": req.query_text,
            "task": "Rank candidate documents/tools by relevance to this query.",
        }
        q_dict: dict[str, Any] = {}
        g_dict: dict[str, Any] = {}
        field_to_tool: dict[str, str] = {}
        for ci, cand in enumerate(cands):
            fkey = f"doc_{ci}"
            field_to_tool[fkey] = cand.tool_id
            q_dict[fkey] = {
                "type": "choice",
                "instructions": {
                    "task": "Assess whether this candidate is relevant/useful to the query. Use the full text below; return the probability of relevance.",
                    "candidate": cand.doc_text,
                },
                "criteria": {
                    "no": "Not relevant/useful to the query.",
                    "yes": "Relevant/useful to the query.",
                },
            }
            g_dict[fkey] = {"label": "yes" if qrels[cand.tool_id] > 0 else "no"}

        parquet_rows.append(
            {
                "id": req.query_id,
                "source_family": f"{split}:{fam}",
                "source": f"toolret_fictional/{split}/{fam}",
                "workflow": f"toolret_hardneg_{split}",
                "triplet_id": req.query_id,
                "state": json.dumps(state_obj, ensure_ascii=False, sort_keys=True, separators=(",", ":")),
                "questions": json.dumps(q_dict, ensure_ascii=False),
                "gold": json.dumps(g_dict, ensure_ascii=False),
            }
        )
        sidecar_records.append(
            {
                "query_id": req.query_id,
                "split": split,
                "family": fam,
                "bm25_stratum": actual_stratum,
                "scorable_ids": [c.tool_id for c in cands],
                "field_to_tool": field_to_tool,
                "qrels": qrels,
                "reasons": reasons,
                "bm25_order": bm25_order,
                "positive_count": sum(1 for v in qrels.values() if v > 0),
                "candidate_docs_hash": hashlib.sha256(
                    json.dumps([c.tool_id for c in cands]).encode("utf-8")
                ).hexdigest()[:16],
            }
        )

    return parquet_rows, sidecar_records


def build_toolret_hardneg_pack(
    *,
    out_dir: str | Path = "data_packs/flywheel_toolret_hardneg",
    train_queries: int = 1200,
    train_candidates: int = 8,
    dev_queries: int = 300,
    confirm_queries: int = 300,
    eval_candidates: int = 32,
    below10_frac: float = 0.30,
    seed: int = 20261120,
) -> dict[str, Any]:
    """Builds strictly disjoint fictional hard-negative ToolRet train (8-cand) & dev/confirm (32-cand) packs."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    assert set(TRAIN_FAMILIES).isdisjoint(DEV_FAMILIES)
    assert set(TRAIN_FAMILIES).isdisjoint(CONFIRM_FAMILIES)
    assert set(DEV_FAMILIES).isdisjoint(CONFIRM_FAMILIES)

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    rng = random.Random(int(seed))

    specs = (
        ("train", "train.parquet", TRAIN_FAMILIES, int(train_queries), int(train_candidates)),
        ("dev", "dev_32.parquet", DEV_FAMILIES, int(dev_queries), int(eval_candidates)),
        ("confirm", "confirm_32.parquet", CONFIRM_FAMILIES, int(confirm_queries), int(eval_candidates)),
    )

    bm25_report: dict[str, Any] = {}
    files_meta: dict[str, Any] = {}
    cols = ("id", "source_family", "source", "workflow", "triplet_id", "state", "questions", "gold")

    for split, fname, fpools, n_q, m_c in specs:
        p_rows, recs = _generate_split_rows(
            rng,
            split=split,
            family_pools=fpools,
            n_queries=n_q,
            menu_size=m_c,
            below10_frac=below10_frac,
        )
        fpath = out / fname
        pq.write_table(pa.table({c: [r[c] for r in p_rows] for c in cols}), str(fpath), compression="zstd")
        rec_path = out / f"{split}_records.jsonl"
        with rec_path.open("w", encoding="utf-8") as fh:
            for rec in recs:
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")

        bm25_probs = {
            r["query_id"]: {cid: 1.0 - (idx / float(len(r["bm25_order"]) + 1)) for idx, cid in enumerate(r["bm25_order"])}
            for r in recs
        }
        bm25_report[split] = score_ranking_suite(recs, bm25_probs)
        files_meta[fname] = {
            "rows": len(p_rows),
            "questions": len(p_rows) * m_c,
            "candidates_per_query": m_c,
            "families": sorted(fpools.keys()),
            "bytes": fpath.stat().st_size,
            "sha256": hashlib.sha256(fpath.read_bytes()).hexdigest(),
            "records_jsonl": str(rec_path.name),
        }

    (out / "bm25_baseline.json").write_text(json.dumps(bm25_report, indent=2), encoding="utf-8")
    manifest = {
        "pack_id": "flywheel_toolret_hardneg_v1",
        "seed": int(seed),
        "disjoint_families": {
            "train": sorted(TRAIN_FAMILIES.keys()),
            "dev": sorted(DEV_FAMILIES.keys()),
            "confirm": sorted(CONFIRM_FAMILIES.keys()),
        },
        "files": files_meta,
        "bm25_baseline": bm25_report,
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def evaluate_temperature_modes_offline(
    *,
    fit_logits: Sequence[Sequence[float]],
    fit_targets: Sequence[Sequence[float]],
    fit_q_types: Sequence[int],
    eval_logits: Sequence[Sequence[float]],
    eval_targets: Sequence[Sequence[float]],
    eval_q_types: Sequence[int],
) -> dict[str, Any]:
    """
    Fits post-hoc `unit`, `global`, `type` (3-param), and `type_width` (6-param) temperatures
    purely offline on cached `fit_*` logits and evaluates per-type NLL, Brier, and ECE on
    disjoint `eval_*` predictions without altering any checkpoint file.
    """
    from scipy.optimize import minimize

    fit_z = [np.asarray(z, dtype=np.float64) for z in fit_logits]
    fit_y = [np.asarray(y, dtype=np.float64) for y in fit_targets]
    fit_t = [int(t) for t in fit_q_types]
    eval_z = [np.asarray(z, dtype=np.float64) for z in eval_logits]
    eval_y = [np.asarray(y, dtype=np.float64) for y in eval_targets]
    eval_t = [int(t) for t in eval_q_types]

    def _fit_single_temp(indices: Sequence[int]) -> float:
        if not indices:
            return 1.0
        max_k = max(len(fit_z[i]) for i in indices)
        Z = np.zeros((len(indices), max_k), dtype=np.float64)
        Y = np.zeros((len(indices), max_k), dtype=np.float64)
        M = np.zeros((len(indices), max_k), dtype=bool)
        for r, idx in enumerate(indices):
            w = len(fit_z[idx])
            Z[r, :w] = fit_z[idx]
            Y[r, :w] = fit_y[idx]
            M[r, :w] = True

        def _obj(p: np.ndarray) -> float:
            temp = math.exp(max(-2.5, min(2.5, float(p[0]))))
            sc = np.where(M, Z / temp, -np.inf)
            rm = np.max(sc, axis=-1, keepdims=True)
            sh = np.where(M, sc - rm, 0.0)
            es = np.where(M, np.exp(sh), 0.0)
            lse = np.log(np.clip(np.sum(es, axis=-1, keepdims=True), 1e-300, None))
            lp = np.where(M, sh - lse, 0.0)
            return float(-np.mean(np.sum(np.where(M, Y * lp, 0.0), axis=-1)) + 1e-4 * float(p[0]) ** 2)

        res = minimize(_obj, x0=np.array([0.0]), method="L-BFGS-B", bounds=[(-2.5, 2.5)], options={"maxiter": 150})
        return math.exp(float(res.x[0]))

    t_global = _fit_single_temp(list(range(len(fit_z))))
    t_by_type = {
        qt: _fit_single_temp([i for i, t in enumerate(fit_t) if t == qt])
        for qt in (TYPE_CHOICE, TYPE_SCORE, TYPE_NOUL)
    }
    cal_tw = LogCardinalityTemperatureCalibrator()
    cal_tw.fit(fit_logits, fit_targets, fit_q_types, brier_weight=0.0, max_iter=150)

    def _score_mode(probs_all: list[list[float]]) -> dict[str, Any]:
        out: dict[str, Any] = {
            "overall": {k: round(v, 5) for k, v in evaluate_predictions(probs_all, eval_targets, eval_q_types).items()}
        }
        names = {TYPE_CHOICE: "choice", TYPE_SCORE: "score", TYPE_NOUL: "noul"}
        for qt, nm in names.items():
            sub = [i for i, t in enumerate(eval_t) if t == qt]
            if sub:
                m = evaluate_predictions([probs_all[i] for i in sub], [eval_y[i] for i in sub], [qt] * len(sub))
                out[nm] = {k: round(v, 5) for k, v in m.items()}
        return out

    return {
        "fitted_params": {
            "global_T": round(t_global, 5),
            "per_type_T": {k: round(v, 5) for k, v in t_by_type.items()},
            "type_width": cal_tw.to_dict(),
        },
        "unit": _score_mode([softmax_np(z).tolist() for z in eval_z]),
        "global": _score_mode([softmax_np(z / t_global).tolist() for z in eval_z]),
        "per_type": _score_mode([softmax_np(z / t_by_type[t]).tolist() for z, t in zip(eval_z, eval_t)]),
        "type_width": _score_mode([cal_tw.calibrate_probs(z, t).tolist() for z, t in zip(eval_z, eval_t)]),
    }


def evaluate_toolret_checkpoint(
    *,
    checkpoint_dir: str | Path,
    parquet_path: str | Path,
    records_jsonl: str | Path,
    layout: str | None = None,
    render_format: str = "lean_start",
    max_seq_len: int = 2048,
    max_questions_per_seq: int = 8,
    batch_size: int = 4,
    use_cpu: bool = False,
) -> dict[str, Any]:
    """
    Evaluates any `TypedDecisionModel` checkpoint on a 32-candidate ToolRet hard-negative split
    using official binary `nDCG@10`, BM25 #1 retention, missed-positive rescue, and calibration metrics.
    """
    import pyarrow.parquet as pq
    import torch
    import torch.nn.functional as F
    from transformers import AutoTokenizer

    from testforge.modeling.decision_model import TypedDecisionModel
    from testforge.training.train_from_scratch import (
        collate_tree_batch,
        parse_tern_parquet_row,
        pretokenize_examples,
    )

    device = torch.device("cuda" if torch.cuda.is_available() and not use_cpu else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(str(checkpoint_dir), trust_remote_code=True, local_files_only=True)
    pad_id = int(tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0)
    sep_id = tokenizer.sep_token_id if tokenizer.sep_token_id is not None else tokenizer.eos_token_id
    bos_id = tokenizer.bos_token_id

    model = TypedDecisionModel.from_hf_pretrained(
        str(checkpoint_dir), trust_remote_code=True, local_files_only=True
    ).to(device)
    model.eval()
    eff_layout = str(layout if layout is not None else model.decision_config.layout)

    records = [
        json.loads(line)
        for line in Path(records_jsonl).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    rec_by_id = {str(r["query_id"]): r for r in records}

    examples: list[dict[str, Any]] = []
    meta_keys: list[tuple[str, str]] = []
    for row in pq.read_table(str(parquet_path)).to_pylist():
        rid = str(row["id"])
        admitted, q_cnt = parse_tern_parquet_row(row, render_format=render_format)
        if q_cnt > 0:
            raise RuntimeError(f"Unexpected quarantine on {rid}")
        for ex in admitted:
            fkey = ex["question"].qid
            examples.append(ex)
            meta_keys.append((rid, fkey))

    items, vis = pretokenize_examples(
        examples,
        tokenizer,
        max_seq_len=max_seq_len,
        pad_token_id=pad_id,
        sep_token_id=sep_id,
        bos_token_id=bos_id,
        render_format=render_format,
        layout=eff_layout,
        pack_shared_state=True,
        max_questions_per_seq=max_questions_per_seq,
    )
    if vis.get("skipped_qo_exceeds_max_seq_len", 0) != 0:
        raise RuntimeError(f"Questions skipped at max_seq_len={max_seq_len}: {vis}")

    # Collect flat question probabilities mapped cleanly by original example index
    flat_logits: list[list[float]] = []
    flat_probs: list[list[float]] = []
    flat_targets: list[list[float]] = []
    flat_q_types: list[int] = []
    flat_source_indices: list[int] = []
    loc_rad = model.backbone_spec.local_window_radius
    s2q = model.decision_config.allow_state_to_single_q

    with torch.no_grad():
        for start in range(0, len(items), batch_size):
            chunk = items[start : start + batch_size]
            batch = collate_tree_batch(
                chunk,
                local_window_radius=loc_rad,
                pad_token_id=pad_id,
                option_pad_multiple=1,
                allow_state_to_single_q=s2q,
                attention_mode="tree",
                device=device,
            )
            logits = model.forward_tree_batch(batch).cpu().float()
            q_row = 0
            for it in chunk:
                for qt, tgt, src_idx in zip(it.resolved_q_types, it.resolved_targets, it.resolved_source_indices):
                    assert src_idx is not None, "Missing source_index on TokenizedTreeItem"
                    z = logits[q_row, : len(tgt)]
                    # FP64 softmax avoids float32 exact-1.0 tie collisions at large positive margins
                    p = F.softmax(z.double(), dim=-1)
                    flat_logits.append(z.tolist())
                    flat_probs.append(p.tolist())
                    flat_targets.append(list(tgt))
                    flat_q_types.append(int(qt))
                    flat_source_indices.append(int(src_idx))
                    q_row += 1

    assert len(flat_probs) == len(meta_keys), f"Shape alignment mismatch: {len(flat_probs)} vs {len(meta_keys)}"
    assert len(set(flat_source_indices)) == len(meta_keys), (
        f"Duplicate/missing source indices during packed eval: {len(set(flat_source_indices))} vs {len(meta_keys)}"
    )

    probs_by_query: dict[str, dict[str, float]] = {}
    for src_idx, p_vec in zip(flat_source_indices, flat_probs):
        qid, fkey = meta_keys[src_idx]
        rec = rec_by_id[qid]
        tool_id = str(rec["field_to_tool"][fkey])
        # "yes" is index 1 matching criteria {"no": ..., "yes": ...}
        probs_by_query.setdefault(qid, {})[tool_id] = float(p_vec[1])

    ranking = score_ranking_suite(records, probs_by_query)
    cal_eval = {k: round(v, 5) for k, v in evaluate_predictions(flat_probs, flat_targets, flat_q_types).items()}
    return {
        "checkpoint": str(checkpoint_dir),
        "parquet": str(parquet_path),
        "layout": eff_layout,
        "visibility": vis,
        "ranking": ranking,
        "classification_metrics": cal_eval,
        "_cache": {
            "logits": flat_logits,
            "targets": flat_targets,
            "q_types": flat_q_types,
        },
    }
