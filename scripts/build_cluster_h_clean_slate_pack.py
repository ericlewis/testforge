#!/usr/bin/env python3
"""Cluster H Clean-Slate Unified Pack Builder (`#710` / `#716` / `#718`).

Implements a memory-safe streaming Two-Tier Hierarchical dataset builder
sampling `250k–500k` firewall-cleared rows (`default=400,000`, `seed=20261201`)
from `configs/from_scratch_mixture_v1.json` + `typed_decisions_master_v1`:
  - Tier 1 (0.72 Broad Multi-Domain Core):
      * p1_stage1_v19_820k (0.28)
      * p1_stage2_v20_260k (0.14)
      * p1_stage3_v11_1_stage{1,2}_kd (0.06)
      * stage3_ready broad/headroom shards (0.24)
  - Tier 2 (0.28 Specialist & #343 Protected Replay):
      * state_machine_16k (0.075 >= 0.06 floor)
      * high_k_intent (0.065 >= 0.05 floor)
      * tool_calling (0.055 >= 0.04 floor)
      * calibration_hallucination (0.045 >= 0.03 floor)
      * negation_entity (0.040: entity_other_v1 + negation_noul_v1)

Enforces strict `eval_firewall_v1.json` row-level filtering, zero-mass gold
quarantine, exact deduplication, and explicit exclusion of
`vela3_gold_gated_32k_cluster_e.parquet`, `stage2/`, `stage3_pending/`,
`stage3_unscored/`, and all `eval_only` shards.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC_ROOT = _REPO_ROOT / "src"
if str(_SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(_SRC_ROOT))

from testforge.data.from_scratch_mix import (  # noqa: E402
    _row_has_zero_mass_or_incomplete_gold,
    is_path_explicitly_blocked,
    load_from_scratch_mixture_config,
)
from testforge.data.master_pack import (  # noqa: E402
    DEFAULT_MANIFEST_PATH,
    MASTER_SCHEMA_VERSION,
    PROTECTED_REPLAY_FLOORS,
    adapt_row_to_canonical,
)
from testforge.eval.eval_firewall import (  # noqa: E402
    EvalFirewallIndex,
    audit_training_rows,
    classify_license_tier,
    file_sha256,
)
from testforge.flywheel.negation_noul_pack import generate_negation_noul_train_pack  # noqa: E402

DEFAULT_CONFIG_PATH = _REPO_ROOT / "configs" / "from_scratch_mixture_v1.json"
DEFAULT_PLAN_OUT = _REPO_ROOT / "configs" / "cluster_h_clean_slate_manifest_v1.json"
DEFAULT_FIREWALL_PATH = Path("~/bucket/eval_harness/eval_firewall_v1.json")

MIN_TOTAL_ROWS = 250_000
MAX_TOTAL_ROWS = 500_000
DEFAULT_TOTAL_ROWS = 400_000
DEFAULT_SEED = 20261201

OUTPUT_COLUMNS: tuple[str, ...] = (
    "id",
    "source_family",
    "source",
    "workflow",
    "state",
    "questions",
    "gold",
    "teacher_probs",
    "teacher_logits",
    "license",
    "license_tier",
    "cluster_h_tier",
    "cluster_h_bucket",
    "protected_replay_bucket",
)


@dataclass(frozen=True)
class BucketSpec:
    name: str
    tier: str  # "tier1_broad_core" | "tier2_specialist_replay"
    weight: float
    shard_ids: tuple[str, ...]
    protected_replay_bucket: str = ""


CLUSTER_H_BUCKETS: tuple[BucketSpec, ...] = (
    # --- Tier 1: 0.72 Broad Multi-Domain Core ---
    BucketSpec(
        name="broad_v19_stage1",
        tier="tier1_broad_core",
        weight=0.28,
        shard_ids=("p1_stage1_v19_820k",),
    ),
    BucketSpec(
        name="broad_v20_stage2",
        tier="tier1_broad_core",
        weight=0.14,
        shard_ids=("p1_stage2_v20_260k",),
    ),
    BucketSpec(
        name="broad_v11_1_kd",
        tier="tier1_broad_core",
        weight=0.06,
        shard_ids=(
            "p1_stage3_v11_1_stage1_kd",
            "p1_stage3_v11_1_stage2_kd",
        ),
    ),
    BucketSpec(
        name="broad_stage3_headroom",
        tier="tier1_broad_core",
        weight=0.24,
        shard_ids=(
            "p1_stage3_v26_knowledge_arts_120k_karpo_kd",
            "p1_stage3_v37_arts_knowledge_prog_80k",
            "p1_stage3_v39_arts_math_60k_karpo_kd",
            "p1_stage3_v41_causal_clinical_sarcasm_musr_60k_karpo_kd",
            "p1_stage3_v43_real_esci_anli_hella_wino_arts_60k_karpo_kd",
            "p1_stage3_v47c_born_again_4x2ord_120k",
            "p1_stage3_v51_tr_o4_part1",
            "p1_stage3_v51_tr_o4_part2",
            "p1_stage3_v52_alltypes_allow380_320k",
            "p1_stage3_v53_gen2_alltypes_allow380_440k",
            "p1_stage3_v54_gen3_v46_alltypes_allow380_460k",
            "p1_stage3_v55_gen4_v47_alltypes_allow380_500k",
        ),
    ),
    # --- Tier 2: 0.28 Specialist & #343 Protected Replay ---
    BucketSpec(
        name="protected_state_machine_16k",
        tier="tier2_specialist_replay",
        weight=0.075,
        protected_replay_bucket="state_machine_16k",
        shard_ids=(
            "p1_stage3_v34_statemachine_policy_48k",
            "p1_stage3_v35_statemachine_policy_96k",
            "p1_stage3_v36_universal_statemachine_96k",
            "p1_stage3_v21_longctx_16k_32k_karpo_kd",
            "p1_stage3_v38_pyexec_32k_karpo_kd",
        ),
    ),
    BucketSpec(
        name="protected_high_k_intent",
        tier="tier2_specialist_replay",
        weight=0.065,
        protected_replay_bucket="high_k_intent",
        shard_ids=(
            "p1_stage3_v21_stage3_longctx_mix",
            "p1_stage3_v51_tr_o4_part1",
            "p1_stage3_v51_tr_o4_part2",
            "p1_stage3_v52_alltypes_allow380_320k",
            "p1_stage3_v53_gen2_alltypes_allow380_440k",
            "p1_stage3_v54_gen3_v46_alltypes_allow380_460k",
            "p1_stage3_v55_gen4_v47_alltypes_allow380_500k",
        ),
    ),
    BucketSpec(
        name="protected_tool_calling",
        tier="tier2_specialist_replay",
        weight=0.055,
        protected_replay_bucket="tool_calling",
        shard_ids=(
            "p1_stage3_v21_tsj_clean_204_karpo_kd",
            "p1_stage3_v42_tools_retrieval_arts_60k_karpo_kd",
        ),
    ),
    BucketSpec(
        name="protected_calibration_hallucination",
        tier="tier2_specialist_replay",
        weight=0.045,
        protected_replay_bucket="calibration_hallucination",
        shard_ids=(
            "p1_stage3_v43_real_esci_anli_hella_wino_arts_60k_karpo_kd",
            "p1_stage3_v45_real_causal_halluc_math_irony_pref_60k_karpo_kd",
        ),
    ),
    BucketSpec(
        name="specialist_negation_entity",
        tier="tier2_specialist_replay",
        weight=0.040,
        protected_replay_bucket="",
        shard_ids=("p1_entity_other_v1_train",),
    ),
)


def _allocate_counts(total: int, weights: Sequence[float]) -> list[int]:
    """Largest-remainder integer apportionment summing exactly to `total`."""
    if total <= 0 or not weights:
        return [0] * len(weights)
    w_sum = sum(float(w) for w in weights)
    if w_sum <= 0:
        return [0] * len(weights)
    exact = [float(total) * (float(w) / w_sum) for w in weights]
    floors = [int(x) for x in exact]
    rem = int(total) - sum(floors)
    order = sorted(range(len(weights)), key=lambda i: (exact[i] - floors[i]), reverse=True)
    for idx in order[:rem]:
        floors[idx] += 1
    return floors


def _filter_cleared_manifest_shards(
    cfg: Mapping[str, Any],
    manifest: Mapping[str, Any],
) -> tuple[dict[str, dict[str, Any]], list[dict[str, str]]]:
    """Index all firewall-cleared text train shards by `id`, tracking blocked exclusions."""
    cleared_by_id: dict[str, dict[str, Any]] = {}
    blocked_list: list[dict[str, str]] = []

    for sh in manifest.get("shards", ()):
        sid = str(sh.get("id", ""))
        role = str(sh.get("role", "train")).lower()
        rel_path = str(sh.get("rel_path", ""))
        split = str(sh.get("split", "train" if role == "train" else "eval"))

        if role != "train":
            blocked_list.append({"id": sid, "rel_path": rel_path, "reason": f"role={role}"})
            continue
        is_blk, reason = is_path_explicitly_blocked(rel_path, cfg, split=split)
        if is_blk:
            blocked_list.append({"id": sid, "rel_path": rel_path, "reason": reason})
            continue
        tier = str(sh.get("license_tier", "")).lower()
        cls_tier = classify_license_tier(sh.get("license"))
        if tier == "blocked" or cls_tier == "blocked":
            blocked_list.append({"id": sid, "rel_path": rel_path, "reason": f"blocked_license:{tier}/{cls_tier}"})
            continue
        if sh.get("external_reference") or not rel_path or rel_path.startswith(("hf://", "procedural://")):
            continue
        if str(sh.get("modality", "text")).lower() != "text":
            continue
        cleared_by_id[sid] = dict(sh)

    return cleared_by_id, blocked_list


def build_cluster_h_plan(
    *,
    cfg: Mapping[str, Any],
    manifest: Mapping[str, Any],
    total_rows: int = DEFAULT_TOTAL_ROWS,
    seed: int = DEFAULT_SEED,
    bucket_root: Path | None = None,
) -> dict[str, Any]:
    """Build deterministic Two-Tier Hierarchical plan & shard quota table (`--plan-only`)."""
    cleared_by_id, blocked_shards = _filter_cleared_manifest_shards(cfg, manifest)
    if not cleared_by_id:
        raise RuntimeError("No readable firewall-cleared text train shards found in manifest.")

    bucket_targets = _allocate_counts(int(total_rows), [b.weight for b in CLUSTER_H_BUCKETS])
    root = (bucket_root or Path("~/bucket")).expanduser()

    bucket_plans: list[dict[str, Any]] = []
    shard_rel_paths_needed: set[str] = set()
    shard_totals: dict[str, int] = {}
    tier_totals = {"tier1_broad_core": 0, "tier2_specialist_replay": 0}
    protected_totals: dict[str, int] = {k: 0 for k in PROTECTED_REPLAY_FLOORS}

    fallback_ids = tuple(sorted(cleared_by_id.keys()))

    for spec, b_target in zip(CLUSTER_H_BUCKETS, bucket_targets):
        matched_ids = [sid for sid in spec.shard_ids if sid in cleared_by_id]
        used_fallback = False
        if not matched_ids and spec.name != "specialist_negation_entity":
            matched_ids = list(fallback_ids)
            used_fallback = True

        tier_totals[spec.tier] += int(b_target)
        if spec.protected_replay_bucket:
            protected_totals[spec.protected_replay_bucket] += int(b_target)

        shard_allocs: list[dict[str, Any]] = []
        procedural_negation_rows = 0

        if spec.name == "specialist_negation_entity":
            ent_id = "p1_entity_other_v1_train"
            if ent_id in cleared_by_id:
                ent_avail = int(cleared_by_id[ent_id].get("num_rows", 4380))
                ent_take = min(int(b_target), ent_avail)
                rel = str(cleared_by_id[ent_id]["rel_path"])
                shard_rel_paths_needed.add(rel)
                shard_totals[rel] = shard_totals.get(rel, 0) + ent_take
                shard_allocs.append(
                    {
                        "id": ent_id,
                        "rel_path": rel,
                        "path": str(root / rel),
                        "schema_adapter": cleared_by_id[ent_id].get("schema_adapter", "entity_other_v1"),
                        "license": cleared_by_id[ent_id].get("license", "synthetic-internal"),
                        "license_tier": cleared_by_id[ent_id].get("license_tier", "commercial_clean"),
                        "available_rows": ent_avail,
                        "target_rows": ent_take,
                    }
                )
                procedural_negation_rows = max(0, int(b_target) - ent_take)
            else:
                procedural_negation_rows = int(b_target)
        else:
            # Weight shards proportionally by available num_rows (or sqrt for broad multi-shard headroom)
            avail_list = [max(1, int(cleared_by_id[sid].get("num_rows", 10000))) for sid in matched_ids]
            per_sh_targets = _allocate_counts(int(b_target), avail_list)
            for sid, stgt in zip(matched_ids, per_sh_targets):
                if stgt <= 0:
                    continue
                sh = cleared_by_id[sid]
                rel = str(sh["rel_path"])
                shard_rel_paths_needed.add(rel)
                shard_totals[rel] = shard_totals.get(rel, 0) + int(stgt)
                shard_allocs.append(
                    {
                        "id": sid,
                        "rel_path": rel,
                        "path": str(root / rel),
                        "schema_adapter": sh.get("schema_adapter", "stage_decision_v1"),
                        "license": sh.get("license", "Karpo-31B-KD"),
                        "license_tier": sh.get("license_tier", "research_kd"),
                        "available_rows": int(sh.get("num_rows", 0)),
                        "target_rows": int(stgt),
                    }
                )

        bucket_plans.append(
            {
                "name": spec.name,
                "tier": spec.tier,
                "weight": spec.weight,
                "target_rows": int(b_target),
                "protected_replay_bucket": spec.protected_replay_bucket or None,
                "used_fallback_shards": used_fallback,
                "procedural_negation_rows": int(procedural_negation_rows),
                "shards": shard_allocs,
            }
        )

    protected_fracs = {
        k: round(v / max(1, int(total_rows)), 6) for k, v in protected_totals.items()
    }
    tier_fracs = {
        k: round(v / max(1, int(total_rows)), 6) for k, v in tier_totals.items()
    }

    return {
        "schema_version": "cluster_h_clean_slate_manifest_v1",
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "seed": int(seed),
        "total_rows": int(total_rows),
        "two_tier_summary": {
            "tier1_broad_core_rows": tier_totals["tier1_broad_core"],
            "tier2_specialist_replay_rows": tier_totals["tier2_specialist_replay"],
            "tier_fractions": tier_fracs,
        },
        "protected_replay_summary": {
            "rows": protected_totals,
            "fractions": protected_fracs,
            "floors": dict(PROTECTED_REPLAY_FLOORS),
            "all_floors_met": all(
                protected_fracs[k] >= float(v) - 1e-6 for k, v in PROTECTED_REPLAY_FLOORS.items()
            ),
        },
        "staging_shards": sorted(shard_rel_paths_needed),
        "selected_shards": [
            {"rel_path": rel, "target_rows": int(shard_totals[rel])}
            for rel in sorted(shard_rel_paths_needed)
        ],
        "staging_shard_target_rows": dict(sorted(shard_totals.items())),
        "blocked_shards_excluded": blocked_shards,
        "buckets": bucket_plans,
    }


def _to_json_str(val: Any) -> str | None:
    if val is None:
        return None
    if isinstance(val, str):
        return val
    return json.dumps(val, ensure_ascii=False)


def _validate_and_normalize_row(
    raw_row: Mapping[str, Any],
    *,
    schema_adapter: str,
    shard_meta: Mapping[str, Any],
    fw_idx: EvalFirewallIndex,
    cfg: Mapping[str, Any],
    seen_hashes: set[str],
    seen_ids: set[str],
    drop_stats: Counter[str],
    cluster_h_tier: str,
    cluster_h_bucket: str,
    protected_replay_bucket: str,
) -> dict[str, Any] | None:
    """Validate one row against schema, zero-mass, dedup, and `eval_firewall_v1`."""
    src_path = raw_row.get("source_path") or raw_row.get("source_repo") or shard_meta.get("rel_path")
    split = raw_row.get("split") or raw_row.get("eval_split") or shard_meta.get("split") or "train"
    if src_path is not None:
        blk, _ = is_path_explicitly_blocked(str(src_path), cfg, split=str(split))
        if blk:
            drop_stats["blocked_path"] += 1
            return None

    if _row_has_zero_mass_or_incomplete_gold(raw_row):
        drop_stats["zero_mass_or_incomplete"] += 1
        return None

    try:
        canon = adapt_row_to_canonical(raw_row, schema_adapter=schema_adapter, source_meta=shard_meta)
    except Exception:
        drop_stats["adapt_error"] += 1
        return None

    tt = str(canon.get("task_type") or "").lower()
    if tt not in ("choice", "noul", "score"):
        drop_stats["invalid_task_type"] += 1
        return None

    opts = canon.get("options")
    if not isinstance(opts, (Mapping, Sequence)) or isinstance(opts, (str, bytes)) or len(opts) < 2:
        drop_stats["lt_2_options"] += 1
        return None

    # Enforce strict eval_firewall_v1 (text hashes, case IDs, license tier, path)
    row_for_fw = dict(raw_row)
    row_for_fw.setdefault("license", shard_meta.get("license") or canon.get("license"))
    row_for_fw.setdefault("license_tier", shard_meta.get("license_tier") or canon.get("license_tier"))
    fw_res = audit_training_rows([row_for_fw], fw_idx, required_license_tier="research_kd")
    if int(fw_res["total_violations"]) > 0:
        drop_stats["eval_firewall_collision"] += 1
        return None

    rid = str(raw_row.get("id") or canon.get("id") or "")
    state_str = _to_json_str(raw_row.get("state") if "state" in raw_row else canon.get("state")) or ""
    q_str = _to_json_str(raw_row.get("questions") if "questions" in raw_row else canon.get("question")) or ""
    dedup_h = hashlib.blake2b(f"{state_str}||{q_str}".encode("utf-8"), digest_size=16).hexdigest()
    if dedup_h in seen_hashes or (rid and rid in seen_ids):
        drop_stats["exact_duplicate"] += 1
        return None
    seen_hashes.add(dedup_h)
    if rid:
        seen_ids.add(rid)

    gold_str = _to_json_str(raw_row.get("gold") if "gold" in raw_row else canon.get("gold")) or "{}"
    if "questions" not in raw_row:
        q_key = "q0"
        opts_dict = dict(opts) if isinstance(opts, Mapping) else {f"opt_{i}": str(o) for i, o in enumerate(opts)}
        q_str = json.dumps({q_key: {"type": tt, "instructions": str(canon.get("question") or ""), "criteria": opts_dict}}, ensure_ascii=False)
        if isinstance(canon.get("gold"), Mapping) and q_key not in canon["gold"]:
            gold_str = json.dumps({q_key: dict(canon["gold"])}, ensure_ascii=False)

    return {
        "id": rid or dedup_h[:16],
        "source_family": str(raw_row.get("source_family") or canon.get("source") or shard_meta.get("id") or ""),
        "source": str(raw_row.get("source") or canon.get("source") or ""),
        "workflow": str(raw_row.get("workflow") or raw_row.get("source_family") or cluster_h_bucket),
        "state": state_str,
        "questions": q_str,
        "gold": gold_str,
        "teacher_probs": _to_json_str(raw_row.get("teacher_probs") or raw_row.get("karpo_probs")),
        "teacher_logits": _to_json_str(raw_row.get("teacher_logits")),
        "license": str(row_for_fw["license"]),
        "license_tier": str(row_for_fw["license_tier"]),
        "cluster_h_tier": cluster_h_tier,
        "cluster_h_bucket": cluster_h_bucket,
        "protected_replay_bucket": protected_replay_bucket,
    }


def _stream_sample_shard(
    shard_info: Mapping[str, Any],
    *,
    target_rows: int,
    seed: int,
    fw_idx: EvalFirewallIndex,
    cfg: Mapping[str, Any],
    seen_hashes: set[str],
    seen_ids: set[str],
    drop_stats: Counter[str],
    cluster_h_tier: str,
    cluster_h_bucket: str,
    protected_replay_bucket: str,
) -> list[dict[str, Any]]:
    """Stream-sample `target_rows` via `ParquetFile.iter_batches(4096)` + reservoir Algorithm R."""
    path = Path(str(shard_info["path"]))
    if not path.is_file():
        raise FileNotFoundError(f"Shard missing on disk: {path}")

    rng = random.Random(seed)
    adapter = str(shard_info.get("schema_adapter") or "stage_decision_v1")
    reservoir: list[dict[str, Any]] = []
    valid_seen = 0

    def _consider(raw: Mapping[str, Any]) -> None:
        nonlocal valid_seen
        norm = _validate_and_normalize_row(
            raw,
            schema_adapter=adapter,
            shard_meta=shard_info,
            fw_idx=fw_idx,
            cfg=cfg,
            seen_hashes=seen_hashes,
            seen_ids=seen_ids,
            drop_stats=drop_stats,
            cluster_h_tier=cluster_h_tier,
            cluster_h_bucket=cluster_h_bucket,
            protected_replay_bucket=protected_replay_bucket,
        )
        if norm is None:
            return
        valid_seen += 1
        if len(reservoir) < target_rows:
            reservoir.append(norm)
        else:
            j = rng.randint(0, valid_seen - 1)
            if j < target_rows:
                reservoir[j] = norm

    if path.suffix.lower() in (".jsonl", ".ndjson"):
        with path.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                except Exception:
                    continue
                if isinstance(obj, Mapping):
                    _consider(obj)
        return reservoir

    import pyarrow.parquet as pq

    pf = pq.ParquetFile(str(path))
    n_total = max(1, int(pf.metadata.num_rows))
    # Pre-filter batches probabilistically only when shard >> target_rows, keeping >=2.2x headroom
    # so reservoir hits exact target_rows after dedup and eval_firewall_v1 filtering.
    keep_prob = 1.0 if n_total <= target_rows * 3 else min(1.0, (target_rows * 2.2) / float(n_total))
    for batch in pf.iter_batches(batch_size=4096):
        for raw in batch.to_pylist():
            if keep_prob < 1.0 and rng.random() > keep_prob:
                continue
            _consider(raw)
    return reservoir


def build_cluster_h_clean_slate_pack(
    *,
    cfg: Mapping[str, Any],
    manifest: Mapping[str, Any],
    out_dir: Path,
    total_rows: int = DEFAULT_TOTAL_ROWS,
    seed: int = DEFAULT_SEED,
    bucket_root: Path | None = None,
    firewall_index: EvalFirewallIndex | None = None,
    firewall_path: Path | None = None,
    firewall_sha256: str | None = None,
) -> dict[str, Any]:
    """Stream-sample, firewall-filter, and write `cluster_h_clean_slate_v1.parquet` + receipts."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    if firewall_index is None or len(firewall_index.text_hashes) == 0:
        raise RuntimeError(
            "Fail-closed firewall guard: a non-empty EvalFirewallIndex (text_hashes > 0) is required."
        )
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    fw_idx = firewall_index
    fw_sha = firewall_sha256 or (file_sha256(firewall_path) if (firewall_path is not None and firewall_path.is_file()) else "")
    plan = build_cluster_h_plan(
        cfg=cfg,
        manifest=manifest,
        total_rows=total_rows,
        seed=seed,
        bucket_root=bucket_root,
    )

    seen_hashes: set[str] = set()
    seen_ids: set[str] = set()
    drop_stats: Counter[str] = Counter()
    all_rows: list[dict[str, Any]] = []
    bucket_actual_counts: Counter[str] = Counter()
    tier_actual_counts: Counter[str] = Counter()
    protected_actual_counts: Counter[str] = Counter()

    for b_idx, b_plan in enumerate(plan["buckets"]):
        b_name = str(b_plan["name"])
        b_tier = str(b_plan["tier"])
        b_prot = str(b_plan.get("protected_replay_bucket") or "")
        b_rows: list[dict[str, Any]] = []

        for s_idx, sh in enumerate(b_plan["shards"]):
            stgt = int(sh["target_rows"])
            if stgt <= 0:
                continue
            sampled = _stream_sample_shard(
                sh,
                target_rows=stgt,
                seed=int(seed) + b_idx * 1009 + s_idx * 37,
                fw_idx=fw_idx,
                cfg=cfg,
                seen_hashes=seen_hashes,
                seen_ids=seen_ids,
                drop_stats=drop_stats,
                cluster_h_tier=b_tier,
                cluster_h_bucket=b_name,
                protected_replay_bucket=b_prot,
            )
            b_rows.extend(sampled)

        neg_tgt = int(b_plan.get("procedural_negation_rows", 0))
        if neg_tgt > 0:
            # 22 specs * 10 rows per family = 220 rows/family-step
            n_fam = max(1, (neg_tgt // 220) + 4)
            neg_pool = generate_negation_noul_train_pack(n_families_per_spec=n_fam, seed=int(seed) + 77)
            rng_neg = random.Random(int(seed) + 88)
            rng_neg.shuffle(neg_pool)
            neg_meta = {
                "id": "procedural_negation_noul_v1",
                "rel_path": "procedural/negation_noul_v1/train.jsonl",
                "license": "synthetic-internal",
                "license_tier": "commercial_clean",
                "split": "train",
            }
            taken = 0
            for raw_neg in neg_pool:
                if taken >= neg_tgt:
                    break
                norm = _validate_and_normalize_row(
                    raw_neg,
                    schema_adapter="stage_decision_v1",
                    shard_meta=neg_meta,
                    fw_idx=fw_idx,
                    cfg=cfg,
                    seen_hashes=seen_hashes,
                    seen_ids=seen_ids,
                    drop_stats=drop_stats,
                    cluster_h_tier=b_tier,
                    cluster_h_bucket=b_name,
                    protected_replay_bucket=b_prot,
                )
                if norm is not None:
                    b_rows.append(norm)
                    taken += 1

        bucket_actual_counts[b_name] += len(b_rows)
        tier_actual_counts[b_tier] += len(b_rows)
        if b_prot:
            protected_actual_counts[b_prot] += len(b_rows)
        all_rows.extend(b_rows)

    if not all_rows:
        raise RuntimeError("Zero rows admitted after firewall filtering.")

    rng_out = random.Random(int(seed) + 999)
    rng_out.shuffle(all_rows)

    # Full-pack post-build zero-leakage verification
    post_audit = audit_training_rows(all_rows, fw_idx, required_license_tier="research_kd")
    if int(post_audit["total_violations"]) != 0:
        raise RuntimeError(f"Post-build firewall check failed: {post_audit}")

    parquet_path = out_dir / "cluster_h_clean_slate_v1.parquet"
    schema = pa.schema([(col, pa.string()) for col in OUTPUT_COLUMNS])
    columns_data = {col: [r.get(col) for r in all_rows] for col in OUTPUT_COLUMNS}
    table = pa.Table.from_pydict(columns_data, schema=schema)
    pq.write_table(table, str(parquet_path), compression="zstd")

    pq_sha = file_sha256(parquet_path)
    pq_bytes = parquet_path.stat().st_size

    task_counts: Counter[str] = Counter()
    teacher_prob_rows = 0
    for r in all_rows:
        try:
            q_obj = json.loads(r["questions"])
            first_q = next(iter(q_obj.values()))
            task_counts[str(first_q.get("type", "choice")).lower()] += 1
        except Exception:
            task_counts["unknown"] += 1
        if r.get("teacher_probs"):
            teacher_prob_rows += 1

    # Resolve rel_path cleanly whether out_dir is inside bucket_root or a temp/local dir
    resolved_bucket = (bucket_root or Path("~/bucket")).expanduser().resolve()
    try:
        rel_path = str(parquet_path.resolve().relative_to(resolved_bucket))
    except ValueError:
        rel_path = parquet_path.name

    out_manifest = {
        "schema_version": MASTER_SCHEMA_VERSION,
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "bucket_uri": "hf://buckets/ericlewis/tern-decisions-master-v20-bucket",
        "cluster_h_plan_seed": int(seed),
        "recipes": {
            "text_full_kd": {
                "description": "Cluster H Clean-Slate Unified Two-Tier Hierarchical pack (0.72 broad core / 0.28 #343 replay + negation/entity).",
                "license_tier": "all",
                "pillars": ["text_core"],
                "modalities": ["text"],
                "include_eval": False,
                "protected_replay_floors": dict(PROTECTED_REPLAY_FLOORS),
            }
        },
        "shards": [
            {
                "id": "cluster_h_clean_slate_v1",
                "rel_path": rel_path,
                "path": str(parquet_path),
                "role": "train",
                "split": "train",
                "pillar": "text_core",
                "modality": "text",
                "modalities": ["text"],
                "task_types": sorted(k for k in task_counts if k in ("choice", "noul", "score")) or ["choice", "noul", "score"],
                "schema_adapter": "stage_decision_v1",
                "license": "Karpo-31B-KD",
                "license_tier": "research_kd",
                "num_rows": len(all_rows),
                "size_bytes": pq_bytes,
                "sha256": pq_sha,
                "firewall_status": "PASS",
                "protected_replay": True,
                "protected_replay_bucket": "all_floors_combined",
            }
        ],
    }
    manifest_out_path = out_dir / "manifest.json"
    manifest_out_path.write_text(json.dumps(out_manifest, indent=2) + "\n", encoding="utf-8")

    n_final = len(all_rows)
    receipt = {
        "schema_version": "cluster_h_eval_firewall_receipt_v1",
        "verdict": "GO",
        "total_violations": 0,
        "firewall_path": str(firewall_path) if firewall_path is not None else "",
        "firewall_sha256": fw_sha,
        "firewall_text_hash_count": len(fw_idx.text_hashes),
        "firewall_case_id_count": len(fw_idx.case_ids),
        "rows_emitted": n_final,
        "parquet_path": str(parquet_path),
        "parquet_size_bytes": pq_bytes,
        "parquet_sha256": pq_sha,
        "manifest_path": str(manifest_out_path),
        "tier_counts": dict(tier_actual_counts),
        "tier_fractions": {k: round(v / n_final, 6) for k, v in tier_actual_counts.items()},
        "bucket_counts": dict(bucket_actual_counts),
        "protected_replay_counts": dict(protected_actual_counts),
        "protected_replay_fractions": {k: round(v / n_final, 6) for k, v in protected_actual_counts.items()},
        "task_type_counts": dict(task_counts),
        "teacher_probs_rows": teacher_prob_rows,
        "teacher_probs_frac": round(teacher_prob_rows / n_final, 6),
        "dropped_counts": dict(drop_stats),
        "blocked_shards_excluded_count": len(plan["blocked_shards_excluded"]),
        "post_audit": post_audit,
    }
    receipt_path = out_dir / "eval_firewall_receipt.json"
    receipt_path.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    return receipt


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build Cluster H Clean-Slate Two-Tier Unified Pack.")
    parser.add_argument("--total-rows", type=int, default=DEFAULT_TOTAL_ROWS, help="Target total rows (250000..500000)")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    parser.add_argument("--manifest", type=Path, default=None)
    parser.add_argument("--bucket-root", type=Path, default=Path("~/bucket"))
    parser.add_argument("--firewall-path", "--firewall", dest="firewall_path", type=Path, default=DEFAULT_FIREWALL_PATH)
    parser.add_argument("--plan-only", action="store_true", help="Emit configs/cluster_h_clean_slate_manifest_v1.json only")
    parser.add_argument("--plan-out", type=Path, default=DEFAULT_PLAN_OUT)
    parser.add_argument("--out-dir", type=Path, default=None, help="Output directory for parquet + manifest.json + receipt")
    parser.add_argument("--allow-small-total", action="store_true", help="Allow total_rows outside 250k..500k for smoke tests")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    if not args.allow_small_total and not (MIN_TOTAL_ROWS <= int(args.total_rows) <= MAX_TOTAL_ROWS):
        raise SystemExit(
            f"--total-rows must be in [{MIN_TOTAL_ROWS}, {MAX_TOTAL_ROWS}] (got {args.total_rows}); pass --allow-small-total for smoke tests."
        )

    cfg = load_from_scratch_mixture_config(args.config)
    bucket_root = args.bucket_root.expanduser()
    manifest_path = (
        args.manifest.expanduser()
        if args.manifest is not None
        else (bucket_root / "data_packs" / "typed_decisions_master_v1" / "manifest.json")
    )
    if not manifest_path.is_file():
        manifest_path = DEFAULT_MANIFEST_PATH.expanduser()
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    if args.plan_only:
        plan = build_cluster_h_plan(
            cfg=cfg,
            manifest=manifest,
            total_rows=int(args.total_rows),
            seed=int(args.seed),
            bucket_root=bucket_root,
        )
        args.plan_out.parent.mkdir(parents=True, exist_ok=True)
        args.plan_out.write_text(json.dumps(plan, indent=2) + "\n", encoding="utf-8")
        print(json.dumps({"ok": True, "plan_out": str(args.plan_out), "total_rows": plan["total_rows"], "staging_shards": len(plan["staging_shards"]), "two_tier_summary": plan["two_tier_summary"], "protected_replay_summary": plan["protected_replay_summary"]}, indent=2))
        return 0

    if args.out_dir is None:
        raise SystemExit("--out-dir is required unless --plan-only is set.")

    fw_path = args.firewall_path.expanduser()
    if not fw_path.is_file():
        raise SystemExit(
            f"FATAL: --firewall file does not exist ({fw_path}); refusing fail-open build without eval_firewall_v1!"
        )
    fw_idx = EvalFirewallIndex.load(fw_path)
    if len(fw_idx.text_hashes) == 0:
        raise SystemExit(
            f"FATAL: --firewall file ({fw_path}) has 0 text_hashes; refusing fail-open build!"
        )
    fw_sha = file_sha256(fw_path)
    receipt = build_cluster_h_clean_slate_pack(
        cfg=cfg,
        manifest=manifest,
        out_dir=args.out_dir.expanduser(),
        total_rows=int(args.total_rows),
        seed=int(args.seed),
        bucket_root=bucket_root,
        firewall_index=fw_idx,
        firewall_path=fw_path,
        firewall_sha256=fw_sha,
    )
    print(json.dumps(receipt, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
