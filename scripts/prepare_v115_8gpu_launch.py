#!/usr/bin/env python3
"""Turnkey 8-GPU Vast.ai campaign planner & dry-run launcher for Herb-150M v1.1.5.

Wires `v115_curriculum.py` (452k free `stage3_ready/` Karpo-KD rows across 10
proven DI 0.3 headroom slices, excluding zero-CoT walls `#45` HLE / `#30` GSM8K)
together with the orthogonal Spark & Vast donor intake registry:
  - `H1_entity_other` (`buttercup`): entity_other_v1 anti-sink / entity-binding
  - `H2a_code_causal` (`bubbles`): v38/v39/v41/v45 deep-unfrozen (`freeze<4`)
  - `H2b_broad_stem_nli` (`banana`): v26/v42/v43 deep-unfrozen (`freeze<4`)
  - `R5_born_again_know` (`63106434`): Cross-Basin Born-Again Knowledge donor

Safety rails:
  - **DRY-RUN ONLY** for Vast.ai infrastructure: this script NEVER invokes
    `vastai create`, NEVER spends budget, and NEVER launches or destroys
    clusters. Cluster launch/teardown remains a CEO/Coordinator gate via
    `scripts/vast_fleet.py`.
  - Validates every campaign invariant (`anchor_kl_on_all=False`, zero-CoT wall
    exclusion, Vast $/hr & total budget caps, and donor architecture parity).
"""

from __future__ import annotations

import argparse
import json
import shlex
import sys
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

_REPO_ROOT = Path(__file__).resolve().parent.parent
_SRC_DIR = _REPO_ROOT / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from testforge.training.lwf_lab import LwFTrainConfig  # noqa: E402

DEFAULT_HF_BUCKET = "ericlewis/tern-decisions-master-v20-bucket"
DEFAULT_HF_BUCKET_URI = f"hf://buckets/{DEFAULT_HF_BUCKET}"
DEFAULT_BUCKET_DIR = Path.home() / "bucket"
DEFAULT_BASE_REL = "ablation_20261129/herb150m_v114_campaign_r2/release_v114_staged"
DEFAULT_CAMPAIGN_BUCKET_REL = "ablation_20261129/herb150m_v115_campaign"
DEFAULT_REPLAY_REL = (
    "ablation_20261129/herb150m_v114_campaign_r2/goal_artifacts/replay_longctx_48000.parquet"
)
DEFAULT_ENTITY_TRAIN_REL = "data_packs/entity_other_v1/train.jsonl"
DEFAULT_ENTITY_EVAL_REL = "data_packs/entity_other_v1/eval_sealed.jsonl"

DEFAULT_STAGE3_FILES: tuple[str, ...] = (
    "v26_knowledge_arts_120k_karpo_kd.parquet",
    "v38_pyexec_32k_karpo_kd.parquet",
    "v39_arts_math_60k_karpo_kd.parquet",
    "v41_causal_clinical_sarcasm_musr_60k_karpo_kd.parquet",
    "v42_tools_retrieval_arts_60k_karpo_kd.parquet",
    "v43_real_esci_anli_hella_wino_arts_60k_karpo_kd.parquet",
    "v45_real_causal_halluc_math_irony_pref_60k_karpo_kd.parquet",
)

DEFAULT_EVAL_CAL_FILES: tuple[str, ...] = (
    "v11_val_balanced.parquet",
    "amber_gold_val.parquet",
    "v11_ood_cal.parquet",
    "nli_144_confirmation.parquet",
    "when2call_pref_val.parquet",
)

DEFAULT_DONOR_PATHS: dict[str, str] = {
    "H1_entity_other": "research/v115_pilot_20261201",
    "H2a_code_causal": "research/v115_h2_know_donor/donor_f4_s600",
    "H2b_broad_stem_nli": "research/v115_h2b_broad_donor/donor_f4_s600",
    "R5_born_again_know": "ablation_20261129/ub_rerank_born_again_r5/model/best_ema",
}

DEFAULT_ZERO_COT_WALL_CIDS: tuple[str, ...] = ("45", "30")

_FALLBACK_HEADROOM_TABLE: tuple[dict[str, Any], ...] = (
    {
        "catalog_id": "43",
        "benchmark_name": "CRUXEval",
        "area": "knowledge",
        "v114_skill_pct": 0.00,
        "proven_ceiling_pct": 11.21,
        "ceiling_source": "Herb-150M-EmbedDonor",
        "stage3_file": "v38_pyexec_32k_karpo_kd.parquet",
        "source_families": ("v38_pyexec", "v42_code_trace_verified"),
        "recommended_weight": 0.15,
    },
    {
        "catalog_id": "44",
        "benchmark_name": "CLadder",
        "area": "knowledge",
        "v114_skill_pct": 9.92,
        "proven_ceiling_pct": 26.88,
        "ceiling_source": "Herb-380M",
        "stage3_file": "v41_causal_clinical_sarcasm_musr_60k_karpo_kd.parquet",
        "source_families": ("v41_causal_cladder", "v45_narrative_causal_social", "corr2cause"),
        "recommended_weight": 0.13,
    },
    {
        "catalog_id": "28",
        "benchmark_name": "WinoGrande",
        "area": "knowledge",
        "v114_skill_pct": 35.12,
        "proven_ceiling_pct": 59.28,
        "ceiling_source": "Herb-380M",
        "stage3_file": "v26_knowledge_arts_120k_karpo_kd.parquet",
        "source_families": ("coref_commonsense", "v43_winogrande_train", "commonsense_qa"),
        "recommended_weight": 0.11,
    },
    {
        "catalog_id": "32",
        "benchmark_name": "MuSR",
        "area": "knowledge",
        "v114_skill_pct": 24.74,
        "proven_ceiling_pct": 34.47,
        "ceiling_source": "Herb-380M",
        "stage3_file": "v41_causal_clinical_sarcasm_musr_60k_karpo_kd.parquet",
        "source_families": ("v41_musr_deduction", "narrative_deduction_v37", "reclor", "logiqa"),
        "recommended_weight": 0.07,
    },
    {
        "catalog_id": "57",
        "benchmark_name": "MMLU-Pro",
        "area": "knowledge",
        "v114_skill_pct": 10.18,
        "proven_ceiling_pct": 18.28,
        "ceiling_source": "Herb-380M",
        "stage3_file": "v26_knowledge_arts_120k_karpo_kd.parquet",
        "source_families": (
            "hard_stem_multiopt",
            "knowledge_reasoning",
            "stem_10opt_v37",
            "v45_multihop_stem_qasc_arc",
        ),
        "recommended_weight": 0.11,
    },
    {
        "catalog_id": "29",
        "benchmark_name": "HellaSwag",
        "area": "language",
        "v114_skill_pct": 55.91,
        "proven_ceiling_pct": 82.23,
        "ceiling_source": "Herb-380M",
        "stage3_file": "v43_real_esci_anli_hella_wino_arts_60k_karpo_kd.parquet",
        "source_families": ("v43_hellaswag_train",),
        "recommended_weight": 0.11,
    },
    {
        "catalog_id": "42",
        "benchmark_name": "NLI4CT",
        "area": "language",
        "v114_skill_pct": 19.67,
        "proven_ceiling_pct": 39.96,
        "ceiling_source": "Herb-380M",
        "stage3_file": "v41_causal_clinical_sarcasm_musr_60k_karpo_kd.parquet",
        "source_families": ("v41_clinical_nli4ct",),
        "recommended_weight": 0.10,
    },
    {
        "catalog_id": "12",
        "benchmark_name": "ANLI",
        "area": "language",
        "v114_skill_pct": 26.30,
        "proven_ceiling_pct": 40.11,
        "ceiling_source": "Herb-380M",
        "stage3_file": "v43_real_esci_anli_hella_wino_arts_60k_karpo_kd.parquet",
        "source_families": ("v43_anli_train",),
        "recommended_weight": 0.08,
    },
    {
        "catalog_id": "59",
        "benchmark_name": "RAGTruth",
        "area": "language",
        "v114_skill_pct": 30.96,
        "proven_ceiling_pct": 41.03,
        "ceiling_source": "Herb-380M",
        "stage3_file": "v45_real_causal_halluc_math_irony_pref_60k_karpo_kd.parquet",
        "source_families": ("v41_ragtruth_hallucination", "v45_halluc_fact_verify"),
        "recommended_weight": 0.07,
    },
    {
        "catalog_id": "20",
        "benchmark_name": "BPoMP / Arts-Pref",
        "area": "arts",
        "v114_skill_pct": 59.74,
        "proven_ceiling_pct": 80.59,
        "ceiling_source": "Herb-380M",
        "stage3_file": "v26_knowledge_arts_120k_karpo_kd.parquet",
        "source_families": (
            "deliberative_consensus_pref",
            "human_writing_pref",
            "oasst2/creativity",
            "oasst2/humor",
        ),
        "recommended_weight": 0.07,
    },
)


def _fallback_campaign_arms(seed: int = 1150) -> list[dict[str, Any]]:
    """Mirror of `testforge.training.v115_curriculum.build_v115_8gpu_campaign_arms`."""
    return [
        {
            "name": "v115_arm1_entity_antisink",
            "role": "workflow_entity_binding_and_demo01_antisink",
            "data_mix": {
                "entity_other_v1": 1.0,
                "replay_longctx_48k": 12000,
                "negation_noul_train": 1500,
            },
            "cfg": LwFTrainConfig(
                max_steps=320,
                batch_size=16,
                grad_accum=2,
                max_seq_len=16384,
                max_tokens_per_batch=24576,
                encoder_lr=6.0e-6,
                head_lr=4.0e-5,
                llrd=0.80,
                slice_upsample_ratio=0.32,
                distill_mode="switch_dual_t",
                alpha_kd=0.75,
                tau=1.8,
                beta_lwf=1.2,
                tau_lwf=2.0,
                replay_kd_weight=0.5,
                freeze_below_layer=8,
                ema_mode="polyak",
                polyak_decay=0.992,
                perm_consistency_weight=0.35,
                perm_consistency_frac=0.50,
                perm_consistency_temp=1.0,
                anchor_kl_on_all=False,
                seed=seed + 11,
            ).to_dict(),
        },
        {
            "name": "v115_arm2_know_code_causal_deep",
            "role": "knowledge_43_44_28_32_57_deep_unfrozen_donor",
            "data_mix": {
                "headroom_knowledge_cids": ["43", "44", "28", "32", "57"],
                "target_rows": 64000,
                "replay_longctx_48k": 24000,
                "negation_noul_train": 1500,
            },
            "cfg": LwFTrainConfig(
                max_steps=700,
                batch_size=16,
                grad_accum=2,
                max_seq_len=16384,
                max_tokens_per_batch=24576,
                encoder_lr=1.0e-5,
                head_lr=5.0e-5,
                llrd=0.84,
                slice_upsample_ratio=0.45,
                distill_mode="switch_dual_t",
                alpha_kd=0.78,
                tau=1.8,
                beta_lwf=0.8,
                tau_lwf=2.0,
                replay_kd_weight=0.4,
                freeze_below_layer=4,
                ema_mode="polyak",
                polyak_decay=0.994,
                perm_consistency_weight=0.25,
                perm_consistency_frac=0.35,
                perm_consistency_temp=1.0,
                anchor_kl_on_all=False,
                seed=seed + 22,
            ).to_dict(),
        },
        {
            "name": "v115_arm3_lang_nli_halluc_deep",
            "role": "language_29_42_12_59_headroom_donor",
            "data_mix": {
                "headroom_language_cids": ["29", "42", "12", "59"],
                "target_rows": 48000,
                "replay_longctx_48k": 24000,
                "negation_noul_train": 1500,
            },
            "cfg": LwFTrainConfig(
                max_steps=600,
                batch_size=16,
                grad_accum=2,
                max_seq_len=16384,
                max_tokens_per_batch=24576,
                encoder_lr=9.0e-6,
                head_lr=4.5e-5,
                llrd=0.82,
                slice_upsample_ratio=0.42,
                distill_mode="switch_dual_t",
                alpha_kd=0.78,
                tau=1.8,
                beta_lwf=0.9,
                tau_lwf=2.0,
                replay_kd_weight=0.4,
                freeze_below_layer=6,
                ema_mode="polyak",
                polyak_decay=0.994,
                perm_consistency_weight=0.25,
                perm_consistency_frac=0.35,
                perm_consistency_temp=1.0,
                anchor_kl_on_all=False,
                seed=seed + 33,
            ).to_dict(),
        },
        {
            "name": "v115_arm4_joint_all_headroom",
            "role": "joint_entity_knowledge_language_32k",
            "data_mix": {
                "entity_other_v1": 2.0,
                "headroom_all_cids": ["43", "44", "28", "32", "57", "29", "42", "12", "59"],
                "target_rows": 80000,
                "replay_longctx_48k": 32000,
                "negation_noul_train": 2000,
            },
            "cfg": LwFTrainConfig(
                max_steps=800,
                batch_size=16,
                grad_accum=2,
                max_seq_len=32768,
                max_tokens_per_batch=32768,
                encoder_lr=8.0e-6,
                head_lr=4.5e-5,
                llrd=0.82,
                slice_upsample_ratio=0.42,
                distill_mode="switch_dual_t",
                alpha_kd=0.78,
                tau=1.8,
                beta_lwf=1.0,
                tau_lwf=2.0,
                replay_kd_weight=0.4,
                freeze_below_layer=6,
                ema_mode="polyak",
                polyak_decay=0.994,
                perm_consistency_weight=0.35,
                perm_consistency_frac=0.45,
                perm_consistency_temp=1.0,
                anchor_kl_on_all=False,
                seed=seed + 44,
            ).to_dict(),
        },
    ]


def load_v115_curriculum_spec(seed: int = 1150) -> dict[str, Any]:
    """Loads the canonical `v115_curriculum` module if present, else mirror spec."""
    try:
        from testforge.training import v115_curriculum as cur  # type: ignore[import-not-found]

        headroom_rows = [
            {
                **asdict(s),
                "headroom_pp": round(float(s.proven_ceiling_pct) - float(s.v114_skill_pct), 2),
            }
            for s in cur.V115_HEADROOM_TABLE
        ]
        arms = cur.build_v115_8gpu_campaign_arms(seed=seed)
        zero_cot = tuple(str(c) for c in cur.ZERO_COT_WALL_CIDS)
        source = "testforge.training.v115_curriculum"
    except ImportError:
        headroom_rows = [
            {
                **dict(s),
                "source_families": list(s["source_families"]),
                "headroom_pp": round(float(s["proven_ceiling_pct"]) - float(s["v114_skill_pct"]), 2),
            }
            for s in _FALLBACK_HEADROOM_TABLE
        ]
        arms = _fallback_campaign_arms(seed=seed)
        zero_cot = DEFAULT_ZERO_COT_WALL_CIDS
        source = "builtin_v115_curriculum_mirror"

    return {
        "source": source,
        "headroom_table": headroom_rows,
        "zero_cot_wall_cids": list(zero_cot),
        "arms": arms,
    }


def _extract_arch_signature(config_path: Path) -> dict[str, Any] | None:
    if not config_path.is_file():
        return None
    try:
        cfg = json.loads(config_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    dec = cfg.get("decision_config") if isinstance(cfg.get("decision_config"), dict) else {}
    return {
        "model_type": cfg.get("model_type"),
        "hidden_size": cfg.get("hidden_size"),
        "num_hidden_layers": cfg.get("num_hidden_layers"),
        "num_attention_heads": cfg.get("num_attention_heads"),
        "vocab_size": cfg.get("vocab_size"),
        "head_type": dec.get("head_type"),
        "head_width": dec.get("head_width"),
        "scalar_mix_stride": dec.get("scalar_mix_stride"),
        "per_type_scalar_mix": dec.get("per_type_scalar_mix"),
    }


def _resolve_checkpoint_dir(path: Path) -> Path | None:
    """Resolves a donor directory (supports direct checkpoint or known subdirs)."""
    if (path / "config.json").is_file():
        return path
    for sub in ("best_ema", "final_ema", "donor_f4_s600", "model/best_ema"):
        cand = path / sub
        if (cand / "config.json").is_file():
            return cand
    return None


def inspect_donor_intake(
    bucket_dir: Path,
    *,
    base_rel: str = DEFAULT_BASE_REL,
    donor_rel_paths: Mapping[str, str] = DEFAULT_DONOR_PATHS,
    bucket_uri: str = DEFAULT_HF_BUCKET_URI,
) -> dict[str, Any]:
    """Checks Spark/Vast donor readiness and architectural compatibility vs v1.1.4."""
    base_dir = bucket_dir / base_rel
    base_sig = _extract_arch_signature(base_dir / "config.json")
    donors: dict[str, Any] = {}

    for name, rel in donor_rel_paths.items():
        raw_dir = bucket_dir / rel
        resolved = _resolve_checkpoint_dir(raw_dir)
        if resolved is None:
            donors[name] = {
                "status": "pending",
                "bucket_rel": rel,
                "bucket_uri": f"{bucket_uri}/{rel}",
                "resolved_rel": None,
                "has_weights": False,
                "shape_compatible": None,
                "intake_mode": "pending_completion",
            }
            continue

        resolved_rel = str(resolved.relative_to(bucket_dir))
        has_weights = (resolved / "model.safetensors").is_file() or any(
            resolved.glob("model-*.safetensors")
        )
        sig = _extract_arch_signature(resolved / "config.json")
        mismatches: list[str] = []
        encoder_mismatches: list[str] = []
        head_mismatches: list[str] = []
        if base_sig is not None and sig is not None:
            for k in ("hidden_size", "num_hidden_layers", "vocab_size"):
                if base_sig.get(k) != sig.get(k):
                    msg = f"{k}: base={base_sig.get(k)!r} vs donor={sig.get(k)!r}"
                    encoder_mismatches.append(msg)
                    mismatches.append(msg)
            for k in ("head_type", "head_width", "scalar_mix_stride"):
                if base_sig.get(k) != sig.get(k):
                    msg = f"{k}: base={base_sig.get(k)!r} vs donor={sig.get(k)!r}"
                    head_mismatches.append(msg)
                    mismatches.append(msg)
            encoder_compat = len(encoder_mismatches) == 0
            compat = len(mismatches) == 0
        else:
            encoder_compat = None
            compat = None

        if has_weights and compat is True:
            intake_mode = "weight_merge_dsbm_ties"
        elif has_weights and encoder_compat is True and compat is False:
            intake_mode = "asymcb_encoder_only"
        elif has_weights and encoder_compat is False:
            intake_mode = "kd_teacher_only"
        else:
            intake_mode = "inspect_required"

        donors[name] = {
            "status": "ready" if has_weights else "incomplete",
            "bucket_rel": rel,
            "bucket_uri": f"{bucket_uri}/{resolved_rel}",
            "resolved_rel": resolved_rel,
            "has_weights": has_weights,
            "encoder_compatible": encoder_compat,
            "shape_compatible": compat,
            "arch_mismatches": mismatches,
            "head_mismatches": head_mismatches,
            "arch_signature": sig,
            "intake_mode": intake_mode,
        }

    return {
        "base_rel": base_rel,
        "base_uri": f"{bucket_uri}/{base_rel}",
        "base_ready": base_sig is not None and (base_dir / "model.safetensors").is_file(),
        "base_arch_signature": base_sig,
        "donors": donors,
    }


def audit_bucket_inputs(
    bucket_dir: Path,
    *,
    stage3_files: Sequence[str] = DEFAULT_STAGE3_FILES,
    eval_cal_files: Sequence[str] = DEFAULT_EVAL_CAL_FILES,
    replay_rel: str = DEFAULT_REPLAY_REL,
    entity_train_rel: str = DEFAULT_ENTITY_TRAIN_REL,
    entity_eval_rel: str = DEFAULT_ENTITY_EVAL_REL,
    bucket_uri: str = DEFAULT_HF_BUCKET_URI,
) -> dict[str, Any]:
    """Audits required `stage3_ready/`, replay, `entity_other_v1`, and `eval_cal/` files."""
    required_rels: list[tuple[str, str]] = []
    for fname in stage3_files:
        required_rels.append(("stage3_ready", f"stage3_ready/{fname}"))
    required_rels.append(("replay", replay_rel))
    required_rels.append(("entity_other_v1", entity_train_rel))
    required_rels.append(("entity_other_v1", entity_eval_rel))
    for fname in eval_cal_files:
        required_rels.append(("eval_cal", f"eval_cal/{fname}"))

    entries: list[dict[str, Any]] = []
    missing: list[str] = []
    total_bytes = 0
    for group, rel in required_rels:
        p = bucket_dir / rel
        exists = p.is_file()
        size = p.stat().st_size if exists else 0
        if not exists:
            missing.append(rel)
        total_bytes += size
        entries.append(
            {
                "group": group,
                "bucket_rel": rel,
                "bucket_uri": f"{bucket_uri}/{rel}",
                "exists": exists,
                "size_bytes": size,
            }
        )

    return {
        "bucket_dir": str(bucket_dir),
        "total_files": len(entries),
        "present_files": len(entries) - len(missing),
        "missing_files": missing,
        "all_present": len(missing) == 0,
        "total_size_mb": round(total_bytes / (1024 * 1024), 2),
        "entries": entries,
    }


def estimate_8gpu_budget(
    arms: Sequence[Mapping[str, Any]],
    *,
    topology: str = "parallel_4x2",
    dph_usd: float = 14.50,
    eval_minutes: float = 30.0,
    sync_minutes: float = 8.0,
    sec_per_step_2gpu: float = 2.6,
    sec_per_step_8gpu: float = 0.85,
) -> dict[str, Any]:
    """Estimates wall-clock runtime and total USD burn for an 8x RTX PRO 6000 run."""
    step_counts = [int(a["cfg"]["max_steps"]) for a in arms]
    if topology == "parallel_4x2":
        # 4 arms run simultaneously on 4 disjoint 2-GPU groups -> wall time = max arm
        train_minutes = (max(step_counts) * sec_per_step_2gpu) / 60.0 if step_counts else 0.0
    elif topology == "sequential_8gpu":
        train_minutes = (sum(step_counts) * sec_per_step_8gpu) / 60.0
    else:
        raise ValueError(f"Unsupported topology: {topology!r}")

    total_minutes = train_minutes + float(eval_minutes) + float(sync_minutes)
    total_hours = total_minutes / 60.0
    total_usd = total_hours * float(dph_usd)
    return {
        "topology": topology,
        "num_gpus": 8,
        "assumed_dph_usd": round(float(dph_usd), 2),
        "train_minutes": round(train_minutes, 1),
        "eval_minutes": round(float(eval_minutes), 1),
        "sync_minutes": round(float(sync_minutes), 1),
        "total_minutes": round(total_minutes, 1),
        "estimated_total_usd": round(total_usd, 2),
    }


def validate_campaign_invariants(
    *,
    arms: Sequence[Mapping[str, Any]],
    headroom_table: Sequence[Mapping[str, Any]],
    zero_cot_wall_cids: Sequence[str],
    budget: Mapping[str, Any],
    max_dph: float = 16.0,
    max_budget_usd: float = 50.0,
) -> list[str]:
    """Returns a list of invariant violations (empty list == all checks pass)."""
    violations: list[str] = []
    walls = {str(c) for c in zero_cot_wall_cids}

    if not arms:
        violations.append("Campaign must define at least one arm.")
    for arm in arms:
        name = str(arm.get("name") or "<unnamed>")
        cfg = arm.get("cfg") or {}
        if cfg.get("anchor_kl_on_all", True) is not False:
            violations.append(f"Arm {name} must enforce anchor_kl_on_all=False (replay-only LwF).")
        if int(cfg.get("max_steps", 0)) <= 0:
            violations.append(f"Arm {name} has non-positive max_steps.")
        data_mix = arm.get("data_mix") or {}
        for key, val in data_mix.items():
            if "cids" in str(key) and isinstance(val, (list, tuple)):
                overlap = walls.intersection({str(x) for x in val})
                if overlap:
                    violations.append(
                        f"Arm {name} upsamples excluded zero-CoT wall CIDs: {sorted(overlap)}."
                    )

    weight_sum = sum(float(row.get("recommended_weight", 0.0)) for row in headroom_table)
    if weight_sum <= 0.0:
        violations.append("Headroom table weights must sum to > 0.")
    for row in headroom_table:
        cid = str(row.get("catalog_id"))
        if cid in walls:
            violations.append(f"Headroom table includes excluded zero-CoT wall CID #{cid}.")

    if int(budget.get("num_gpus", 0)) != 8:
        violations.append(f"Expected 8 GPUs, got {budget.get('num_gpus')}.")
    if float(budget.get("assumed_dph_usd", 0.0)) > float(max_dph):
        violations.append(
            f"Hourly rate ${budget.get('assumed_dph_usd')}/hr exceeds max_dph=${max_dph}/hr."
        )
    if float(budget.get("estimated_total_usd", 0.0)) > float(max_budget_usd):
        violations.append(
            f"Estimated total ${budget.get('estimated_total_usd')} exceeds cap ${max_budget_usd}."
        )
    return violations


def build_vast_dry_run_command(
    *,
    gpu: str = "RTX_PRO_6000",
    num_gpus: int = 8,
    max_dph: float = 15.0,
    disk_gb: int = 200,
    label: str = "herb150m_v115_8gpu",
    git_ref: str = "main",
) -> list[str]:
    """Builds the guarded `scripts/vast_fleet.py launch` DRY-RUN command (no --execute)."""
    return [
        ".venv/bin/python",
        "scripts/vast_fleet.py",
        "launch",
        "--auto-pick",
        "--gpu",
        str(gpu),
        "--num-gpus",
        str(int(num_gpus)),
        "--max-dph",
        f"{float(max_dph):.2f}",
        "--disk",
        str(int(disk_gb)),
        "--label",
        str(label),
        "--git-ref",
        str(git_ref),
    ]


def render_remote_launcher_script(manifest: Mapping[str, Any]) -> str:
    """Renders a zero-hub-relay `/dev/shm` Vast 8-GPU campaign bash script."""
    bucket_uri = str(manifest["hf_bucket_uri"])
    out_bucket_rel = str(manifest["campaign_bucket_rel"])
    base_rel = str(manifest["donor_intake"]["base_rel"])
    topology = str(manifest["budget"]["topology"])
    data_entries = manifest["data_audit"]["entries"]
    arms = manifest["curriculum"]["arms"]
    ready_donors = {
        k: v
        for k, v in manifest["donor_intake"]["donors"].items()
        if v.get("status") == "ready" and v.get("resolved_rel")
    }

    lines: list[str] = [
        "#!/usr/bin/env bash",
        "# Auto-generated by scripts/prepare_v115_8gpu_launch.py (DRY-RUN artifact).",
        "# Direct Vast <-> HF Bucket /dev/shm pipeline (ZERO testforge-hub relay).",
        "set -euo pipefail",
        'WORK_ROOT="/dev/shm/v115_8gpu"',
        'mkdir -p "$WORK_ROOT/data/stage3_ready" "$WORK_ROOT/data/eval_cal" '
        '"$WORK_ROOT/data/data_packs/entity_other_v1" "$WORK_ROOT/data/replay" '
        '"$WORK_ROOT/base_v114" "$WORK_ROOT/donors" "$WORK_ROOT/out"',
        'trap \'echo FAIL > "$WORK_ROOT/campaign.done"\' ERR',
        "",
        "export PYTHONUNBUFFERED=1",
        "export PYTHONPATH=/workspace/testforge/src",
        "export HF_HOME=/dev/shm/work/hf_cache",
        "export HF_XET_HIGH_PERFORMANCE=1",
        "export TOKENIZERS_PARALLELISM=false",
        f'HF_BUCKET_URI={shlex.quote(bucket_uri)}',
        f'OUT_BUCKET_URI="{bucket_uri}/{out_bucket_rel}"',
        'HF_BIN="${HF_BIN:-/venv/main/bin/hf}"',
        'PY_BIN="${PY_BIN:-/venv/main/bin/python}"',
        "",
        'echo "[v115] Stage 1: Direct HF Bucket -> /dev/shm sync at $(date -u +%Y-%m-%dT%H:%M:%SZ)"',
        f'"$HF_BIN" buckets sync "$HF_BUCKET_URI/{base_rel}" "$WORK_ROOT/base_v114"',
    ]

    for entry in data_entries:
        rel = str(entry["bucket_rel"])
        lines.append(f'mkdir -p "$WORK_ROOT/data/$(dirname {shlex.quote(rel)})"')
        lines.append(
            f'"$HF_BIN" buckets cp "$HF_BUCKET_URI/{rel}" "$WORK_ROOT/data/{rel}"'
        )

    for donor_name, donor_info in sorted(ready_donors.items()):
        rel = str(donor_info["resolved_rel"])
        lines.append(
            f'"$HF_BIN" buckets sync "$HF_BUCKET_URI/{rel}" "$WORK_ROOT/donors/{donor_name}"'
        )

    lines.extend(
        [
            "",
            'echo "[v115] Stage 2: Launch 4-arm headroom-weighted LwF campaign '
            f'(topology={topology})"',
            f'cat > "$WORK_ROOT/campaign_manifest.json" << \'MANIFEST_EOF\'',
            json.dumps(manifest, indent=2),
            "MANIFEST_EOF",
            "",
        ]
    )

    if topology == "parallel_4x2":
        lines.append("PIDS=()")
        for idx, arm in enumerate(arms):
            g0 = (idx * 2) % 8
            g1 = (idx * 2 + 1) % 8
            arm_name = str(arm["name"])
            lines.append(
                f'CUDA_VISIBLE_DEVICES={g0},{g1} "$PY_BIN" -m testforge.training.lwf_lab '
                f'--manifest "$WORK_ROOT/campaign_manifest.json" --arm {shlex.quote(arm_name)} '
                f'--data-root "$WORK_ROOT/data" --base-dir "$WORK_ROOT/base_v114" '
                f'--out-dir "$WORK_ROOT/out/{arm_name}" '
                f'> "$WORK_ROOT/out/{arm_name}.log" 2>&1 &'
            )
            lines.append("PIDS+=($!)")
        lines.extend(
            [
                'for pid in "${PIDS[@]}"; do',
                '  wait "$pid"',
                "done",
            ]
        )
    else:
        for arm in arms:
            arm_name = str(arm["name"])
            lines.append(
                f'"$PY_BIN" -m testforge.training.lwf_lab '
                f'--manifest "$WORK_ROOT/campaign_manifest.json" --arm {shlex.quote(arm_name)} '
                f'--data-root "$WORK_ROOT/data" --base-dir "$WORK_ROOT/base_v114" '
                f'--out-dir "$WORK_ROOT/out/{arm_name}" '
                f'2>&1 | tee "$WORK_ROOT/out/{arm_name}.log"'
            )

    lines.extend(
        [
            "",
            'echo "[v115] Stage 3: Multi-donor DSBM/TIES merge + GO/NO-GO gate + DI 0.3"',
            'if [ -f /workspace/testforge/scripts/merge_v115_donors.py ]; then',
            '  "$PY_BIN" /workspace/testforge/scripts/merge_v115_donors.py '
            '--base "$WORK_ROOT/base_v114" --donors-dir "$WORK_ROOT/out" '
            '--external-donors-dir "$WORK_ROOT/donors" --out-dir "$WORK_ROOT/out/merged_soup"',
            "fi",
            'BEST_CAND="$WORK_ROOT/out/merged_soup/best"',
            'if [ ! -d "$BEST_CAND" ]; then BEST_CAND="$WORK_ROOT/out/v115_arm4_joint_all_headroom"; fi',
            'if [ -f /workspace/testforge/scripts/grade_v115_candidate.py ]; then',
            '  "$PY_BIN" /workspace/testforge/scripts/grade_v115_candidate.py '
            '--candidate "$BEST_CAND" --incumbent "$WORK_ROOT/base_v114" '
            '--out "$WORK_ROOT/out/v115_gate_report.json"',
            "fi",
            "",
            'for TAG_SPEC in "fixed1k:1" "full:1" "full:2"; do',
            '  MODE="${TAG_SPEC%%:*}"',
            '  ORDERS="${TAG_SPEC##*:}"',
            '  "$PY_BIN" -m testforge.eval.native_di03_8gpu '
            '--mode "$MODE" --model-dir "$BEST_CAND" '
            '--name "herb150m_v115_${MODE}_o${ORDERS}" '
            '--out-dir "$WORK_ROOT/out/di03_${MODE}_o${ORDERS}" '
            '--eval-dir /dev/shm/work/eval --kit-dir /dev/shm/work/eval/kit '
            '--gpus 8 --attn-implementation sdpa --orders "$ORDERS" --no-wandb',
            "done",
            "",
            'echo "[v115] Stage 4: Direct Vast -> HF Bucket sync (excluding shards/raw jsonl)"',
            '"$HF_BIN" buckets sync "$WORK_ROOT/out" "$OUT_BUCKET_URI" '
            '--exclude "**/results*.jsonl*" --exclude "**/shards/**" --exclude "**/step_*"',
            'echo "OK" > "$WORK_ROOT/campaign.done"',
            'echo "[v115] ALL DONE at $(date -u +%Y-%m-%dT%H:%M:%SZ)"',
            "",
        ]
    )
    return "\n".join(lines)


def build_launch_plan(
    *,
    bucket_dir: Path = DEFAULT_BUCKET_DIR,
    bucket_uri: str = DEFAULT_HF_BUCKET_URI,
    campaign_bucket_rel: str = DEFAULT_CAMPAIGN_BUCKET_REL,
    base_rel: str = DEFAULT_BASE_REL,
    donor_rel_paths: Mapping[str, str] = DEFAULT_DONOR_PATHS,
    seed: int = 1150,
    topology: str = "parallel_4x2",
    dph_usd: float = 14.50,
    max_dph: float = 16.0,
    max_budget_usd: float = 50.0,
    gpu: str = "RTX_PRO_6000",
    disk_gb: int = 200,
    label: str = "herb150m_v115_8gpu",
    git_ref: str = "main",
) -> dict[str, Any]:
    """Builds and validates the complete Herb-150M v1.1.5 8-GPU dry-run plan."""
    curriculum = load_v115_curriculum_spec(seed=seed)
    data_audit = audit_bucket_inputs(bucket_dir, bucket_uri=bucket_uri)
    donor_intake = inspect_donor_intake(
        bucket_dir,
        base_rel=base_rel,
        donor_rel_paths=donor_rel_paths,
        bucket_uri=bucket_uri,
    )
    budget = estimate_8gpu_budget(
        curriculum["arms"],
        topology=topology,
        dph_usd=dph_usd,
    )
    violations = validate_campaign_invariants(
        arms=curriculum["arms"],
        headroom_table=curriculum["headroom_table"],
        zero_cot_wall_cids=curriculum["zero_cot_wall_cids"],
        budget=budget,
        max_dph=max_dph,
        max_budget_usd=max_budget_usd,
    )
    vast_cmd = build_vast_dry_run_command(
        gpu=gpu,
        num_gpus=8,
        max_dph=min(max_dph, dph_usd + 0.50),
        disk_gb=disk_gb,
        label=label,
        git_ref=git_ref,
    )

    ready_donors = [k for k, v in donor_intake["donors"].items() if v["status"] == "ready"]
    pending_donors = [k for k, v in donor_intake["donors"].items() if v["status"] != "ready"]

    return {
        "schema_version": "v115_8gpu_launch_plan_v1",
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "dry_run_only": True,
        "ceo_gate_required": True,
        "hf_bucket_uri": bucket_uri,
        "campaign_bucket_rel": campaign_bucket_rel,
        "curriculum": curriculum,
        "data_audit": data_audit,
        "donor_intake": donor_intake,
        "budget": budget,
        "invariants": {
            "passed": len(violations) == 0,
            "violations": violations,
        },
        "readiness_summary": {
            "data_ready": data_audit["all_present"],
            "base_v114_ready": donor_intake["base_ready"],
            "ready_donors": ready_donors,
            "pending_donors": pending_donors,
            "ready_for_ceo_launch_proposal": (
                len(violations) == 0
                and data_audit["all_present"]
                and donor_intake["base_ready"]
            ),
        },
        "vast_fleet_dry_run_cmd": vast_cmd,
        "vast_fleet_dry_run_shell": " ".join(shlex.quote(tok) for tok in vast_cmd),
    }


def write_launch_artifacts(plan: Mapping[str, Any], out_dir: Path) -> dict[str, Path]:
    """Writes `campaign_manifest.json` and `run_v115_8gpu_campaign.sh` to `out_dir`."""
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = out_dir / "campaign_manifest.json"
    script_path = out_dir / "run_v115_8gpu_campaign.sh"
    manifest_path.write_text(json.dumps(plan, indent=2) + "\n", encoding="utf-8")
    script_path.write_text(render_remote_launcher_script(plan), encoding="utf-8")
    script_path.chmod(0o755)
    return {"manifest": manifest_path, "script": script_path}


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Prepare & validate Herb-150M v1.1.5 8-GPU Vast.ai launch plan (DRY-RUN ONLY)."
    )
    p.add_argument("--bucket-dir", type=Path, default=DEFAULT_BUCKET_DIR)
    p.add_argument("--bucket-uri", default=DEFAULT_HF_BUCKET_URI)
    p.add_argument("--campaign-bucket-rel", default=DEFAULT_CAMPAIGN_BUCKET_REL)
    p.add_argument("--base-rel", default=DEFAULT_BASE_REL)
    p.add_argument("--seed", type=int, default=1150)
    p.add_argument(
        "--topology",
        choices=("parallel_4x2", "sequential_8gpu"),
        default="parallel_4x2",
    )
    p.add_argument("--dph-usd", type=float, default=14.50)
    p.add_argument("--max-dph", type=float, default=16.00)
    p.add_argument("--max-budget-usd", type=float, default=50.00)
    p.add_argument("--gpu", default="RTX_PRO_6000")
    p.add_argument("--disk-gb", type=int, default=200)
    p.add_argument("--label", default="herb150m_v115_8gpu")
    p.add_argument("--git-ref", default="main")
    p.add_argument(
        "--dry-run",
        action="store_true",
        default=True,
        help="Dry-run mode (always enforced; Vast clusters are never launched by this script).",
    )
    p.add_argument(
        "--write-dir",
        type=Path,
        default=None,
        help="Optional directory to write campaign_manifest.json + run_v115_8gpu_campaign.sh.",
    )
    p.add_argument("--json", action="store_true", help="Emit full JSON plan to stdout.")
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    plan = build_launch_plan(
        bucket_dir=args.bucket_dir,
        bucket_uri=args.bucket_uri,
        campaign_bucket_rel=args.campaign_bucket_rel,
        base_rel=args.base_rel,
        seed=args.seed,
        topology=args.topology,
        dph_usd=args.dph_usd,
        max_dph=args.max_dph,
        max_budget_usd=args.max_budget_usd,
        gpu=args.gpu,
        disk_gb=args.disk_gb,
        label=args.label,
        git_ref=args.git_ref,
    )

    written: dict[str, Path] = {}
    if args.write_dir is not None:
        written = write_launch_artifacts(plan, args.write_dir)

    if args.json:
        print(json.dumps(plan, indent=2))
    else:
        rs = plan["readiness_summary"]
        da = plan["data_audit"]
        bd = plan["budget"]
        print(f"=== Herb-150M v1.1.5 8-GPU Launch Plan (DRY-RUN ONLY) ===")
        print(f"Curriculum source : {plan['curriculum']['source']}")
        print(f"Arms              : {len(plan['curriculum']['arms'])} ({bd['topology']})")
        print(
            f"Data audit        : {da['present_files']}/{da['total_files']} present "
            f"({da['total_size_mb']} MB)"
        )
        if da["missing_files"]:
            print(f"  Missing         : {da['missing_files']}")
        print(f"Base v1.1.4 ready : {rs['base_v114_ready']}")
        print(f"Ready donors      : {rs['ready_donors']}")
        print(f"Pending donors    : {rs['pending_donors']}")
        print(
            f"Budget estimate   : {bd['total_minutes']} min @ ${bd['assumed_dph_usd']}/hr "
            f"= ${bd['estimated_total_usd']}"
        )
        print(f"Invariants        : {'PASS' if plan['invariants']['passed'] else 'FAIL'}")
        for v in plan["invariants"]["violations"]:
            print(f"  [VIOLATION] {v}")
        print(f"Vast dry-run cmd  : {plan['vast_fleet_dry_run_shell']}")
        if written:
            print(f"Wrote artifacts   : {written['manifest']}, {written['script']}")

    return 0 if plan["invariants"]["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
