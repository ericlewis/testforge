"""Headroom-Weighted Curriculum & 8-GPU Campaign Spec for Herb-150M v1.1.5.

Derived from forensic Official DI 0.3 ceiling analysis (`tab_per_benchmark.tex`:
Herb-150M v1.1.4 vs. 150M EmbedDonor vs. Herb-380M):
  - Single-pass encoders without CoT hit hard depth walls on `#45` HLE (0.00% even at 380M)
    and `#30` GSM8K (3.59% at 380M).
  - By contrast, 10 benchmarks show +8pp to +26pp proven headroom at 150M/380M AND have
    452,000 free Karpo-KD teacher-scored rows in `~/bucket/stage3_ready/` (332k `v38..v45`
    + 120k newly promoted `v26_knowledge_arts_120k`, which also restores `noul`/`score` mix!):
      * Knowledge (25.8% area wt): #43 CRUXEval (+11.2pp at 150M), #44 CLadder (+17.0pp),
        #28 WinoGrande (+24.2pp), #32 MuSR (+9.7pp), #57 MMLU-Pro (+8.1pp).
      * Language (25.8% area wt): #29 HellaSwag (+26.3pp), #42 NLI4CT (+20.3pp),
        #12 ANLI (+13.8pp), #59 RAGTruth (+10.1pp).
      * Arts (10.0% area wt): #20 BPoMP / #50 Habermas (+20.9pp BPoMP headroom;
        30k `deliberative_consensus_pref` + `human_writing_pref` in `v26`).
  - Combined with `entity_other_v1` (fixing INC-repair-001 entity-binding & Demo01 'other' sink)
    and `negation_noul_v1` replay protection (holding 99.06% sealed negation).
"""

from __future__ import annotations

import random
from dataclasses import asdict, dataclass
from typing import Any, Mapping, Sequence

from testforge.training.lwf_lab import LwFTrainConfig


@dataclass(frozen=True)
class SliceHeadroomSpec:
    """DI 0.3 ceiling & free-data mapping for one target benchmark slice."""

    catalog_id: str
    benchmark_name: str
    area: str
    v114_skill_pct: float
    proven_ceiling_pct: float
    ceiling_source: str
    stage3_file: str
    source_families: tuple[str, ...]
    recommended_weight: float
    rationale: str


V115_HEADROOM_TABLE: tuple[SliceHeadroomSpec, ...] = (
    SliceHeadroomSpec(
        catalog_id="43",
        benchmark_name="CRUXEval",
        area="knowledge",
        v114_skill_pct=0.00,
        proven_ceiling_pct=11.21,
        ceiling_source="Herb-150M-EmbedDonor (same 150M scale!)",
        stage3_file="v38_pyexec_32k_karpo_kd.parquet",
        source_families=("v38_pyexec", "v42_code_trace_verified"),
        recommended_weight=0.15,
        rationale="Proves 0.00% on v1.1.4 is forgetting/freezing, not 150M capacity.",
    ),
    SliceHeadroomSpec(
        catalog_id="44",
        benchmark_name="CLadder",
        area="knowledge",
        v114_skill_pct=9.92,
        proven_ceiling_pct=26.88,
        ceiling_source="Herb-380M",
        stage3_file="v41_causal_clinical_sarcasm_musr_60k_karpo_kd.parquet",
        source_families=("v41_causal_cladder", "v45_narrative_causal_social", "corr2cause"),
        recommended_weight=0.13,
        rationale="+17.0pp single-pass headroom; 32.4k free Karpo-KD rows incl. v26 corr2cause.",
    ),
    SliceHeadroomSpec(
        catalog_id="28",
        benchmark_name="WinoGrande",
        area="knowledge",
        v114_skill_pct=35.12,
        proven_ceiling_pct=59.28,
        ceiling_source="Herb-380M",
        stage3_file="v26_knowledge_arts_120k_karpo_kd.parquet",
        source_families=("coref_commonsense", "v43_winogrande_train", "commonsense_qa"),
        recommended_weight=0.11,
        rationale="+24.2pp headroom in Knowledge; 24.8k coref/WinoGrande rows across v26 + v43.",
    ),
    SliceHeadroomSpec(
        catalog_id="32",
        benchmark_name="MuSR",
        area="knowledge",
        v114_skill_pct=24.74,
        proven_ceiling_pct=34.47,
        ceiling_source="Herb-380M",
        stage3_file="v41_causal_clinical_sarcasm_musr_60k_karpo_kd.parquet",
        source_families=("v41_musr_deduction", "narrative_deduction_v37", "reclor", "logiqa"),
        recommended_weight=0.07,
        rationale="+9.7pp headroom; 17.3k deduction/logic rows across v39 + v41 + v26.",
    ),
    SliceHeadroomSpec(
        catalog_id="57",
        benchmark_name="MMLU-Pro",
        area="knowledge",
        v114_skill_pct=10.18,
        proven_ceiling_pct=18.28,
        ceiling_source="Herb-380M",
        stage3_file="v26_knowledge_arts_120k_karpo_kd.parquet",
        source_families=("hard_stem_multiopt", "knowledge_reasoning", "stem_10opt_v37", "v45_multihop_stem_qasc_arc"),
        recommended_weight=0.11,
        rationale="+8.1pp headroom on 10-option STEM; 43.4k rows across v26 + v39 + v45.",
    ),
    SliceHeadroomSpec(
        catalog_id="29",
        benchmark_name="HellaSwag",
        area="language",
        v114_skill_pct=55.91,
        proven_ceiling_pct=82.23,
        ceiling_source="Herb-380M",
        stage3_file="v43_real_esci_anli_hella_wino_arts_60k_karpo_kd.parquet",
        source_families=("v43_hellaswag_train",),
        recommended_weight=0.11,
        rationale="+26.3pp single-largest Language headroom; 10k Karpo-KD rows.",
    ),
    SliceHeadroomSpec(
        catalog_id="42",
        benchmark_name="NLI4CT",
        area="language",
        v114_skill_pct=19.67,
        proven_ceiling_pct=39.96,
        ceiling_source="Herb-380M",
        stage3_file="v41_causal_clinical_sarcasm_musr_60k_karpo_kd.parquet",
        source_families=("v41_clinical_nli4ct",),
        recommended_weight=0.10,
        rationale="+20.3pp headroom; 15k clinical NLI rows (mean_maxp=0.985).",
    ),
    SliceHeadroomSpec(
        catalog_id="12",
        benchmark_name="ANLI",
        area="language",
        v114_skill_pct=26.30,
        proven_ceiling_pct=40.11,
        ceiling_source="Herb-380M",
        stage3_file="v43_real_esci_anli_hella_wino_arts_60k_karpo_kd.parquet",
        source_families=("v43_anli_train",),
        recommended_weight=0.08,
        rationale="+13.8pp adversarial NLI headroom; 10k Karpo-KD rows.",
    ),
    SliceHeadroomSpec(
        catalog_id="59",
        benchmark_name="RAGTruth",
        area="language",
        v114_skill_pct=30.96,
        proven_ceiling_pct=41.03,
        ceiling_source="Herb-380M",
        stage3_file="v45_real_causal_halluc_math_irony_pref_60k_karpo_kd.parquet",
        source_families=("v41_ragtruth_hallucination", "v45_halluc_fact_verify"),
        recommended_weight=0.07,
        rationale="+10.1pp hallucination headroom; 16k rows across v41 + v45.",
    ),
    SliceHeadroomSpec(
        catalog_id="20",
        benchmark_name="BPoMP / Arts-Pref",
        area="arts",
        v114_skill_pct=59.74,
        proven_ceiling_pct=80.59,
        ceiling_source="Herb-380M",
        stage3_file="v26_knowledge_arts_120k_karpo_kd.parquet",
        source_families=("deliberative_consensus_pref", "human_writing_pref", "oasst2/creativity", "oasst2/humor"),
        recommended_weight=0.07,
        rationale="+20.9pp Arts headroom; 42k fresh v26 preference/arts rows restoring noul/score balance.",
    ),
)

# Depth-limited zero-CoT walls intentionally excluded from heavy upsampling
ZERO_COT_WALL_CIDS: tuple[str, ...] = ("45", "30")


def sample_headroom_weighted_rows(
    rows_by_family: Mapping[str, Sequence[Mapping[str, Any]]],
    *,
    total_target_rows: int,
    exclude_ids: set[str] | None = None,
    seed: int = 1150,
    specs: Sequence[SliceHeadroomSpec] = V115_HEADROOM_TABLE,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Deterministically samples target rows in proportion to proven DI 0.3 headroom.

    Filters out any row whose `id` is in `exclude_ids` (enforcing strict train/probe
    disjointness) and returns `(sampled_rows, counts_by_catalog_id)`.
    """
    if total_target_rows <= 0:
        return [], {}
    rng = random.Random(int(seed))
    excl = exclude_ids or set()
    w_sum = sum(max(0.0, float(s.recommended_weight)) for s in specs)
    if w_sum <= 0.0:
        raise ValueError("Headroom weights must sum to a positive value.")

    sampled: list[dict[str, Any]] = []
    counts: dict[str, int] = {}

    for spec in specs:
        quota = int(round(total_target_rows * (float(spec.recommended_weight) / w_sum)))
        if quota <= 0:
            counts[spec.catalog_id] = 0
            continue
        pool: list[dict[str, Any]] = []
        for fam in spec.source_families:
            for r in rows_by_family.get(fam, ()):
                rid = str(r.get("id") or "")
                if rid and rid in excl:
                    continue
                pool.append(dict(r))
        rng.shuffle(pool)
        take = pool[:quota]
        counts[spec.catalog_id] = len(take)
        sampled.extend(take)

    rng.shuffle(sampled)
    return sampled, counts


def build_v115_8gpu_campaign_arms(seed: int = 1150) -> list[dict[str, Any]]:
    """Returns the 4-arm 8-GPU v1.1.5 campaign spec for `vp-training` scale-up.

    All arms enforce `anchor_kl_on_all=False` (replay-only LwF) so newly targeted
    slices are never pulled back toward v1.1.4's zero-skill or 'other'-sink priors.
    """
    arms = [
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
    return arms


def export_headroom_summary() -> list[dict[str, Any]]:
    """Returns JSON-serializable headroom summary sorted by proven uplift potential."""
    out = []
    for s in V115_HEADROOM_TABLE:
        d = asdict(s)
        d["headroom_pp"] = round(s.proven_ceiling_pct - s.v114_skill_pct, 2)
        out.append(d)
    out.sort(key=lambda x: x["headroom_pp"], reverse=True)
    return out
