"""Unit tests for the Herb-380M v2 Two-Tier Pack Builder (`scripts/build_herb_380m_v2_pack.py`)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

_REPO = Path(__file__).resolve().parent.parent
for _p in (str(_REPO / "src"), str(_REPO / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from build_herb_380m_v2_pack import (  # noqa: E402
    _extract_noul_polarity,
    build_herb_380m_v2_pack,
)
from testforge.data.from_scratch_mix import load_from_scratch_mixture_config  # noqa: E402
from testforge.eval.eval_firewall import EvalFirewallIndex  # noqa: E402
from train_herb_380m_8gpu import resolve_training_shards  # noqa: E402


def test_extract_noul_polarity_canonical() -> None:
    assert _extract_noul_polarity(True) == "true"
    assert _extract_noul_polarity(False) == "false"
    assert _extract_noul_polarity(1) == "true"
    assert _extract_noul_polarity(0) == "false"
    assert _extract_noul_polarity({"label": "true"}) == "true"
    assert _extract_noul_polarity({"label": "false"}) == "false"
    assert _extract_noul_polarity({"probabilities": {"true": 0.9, "false": 0.1}}) == "true"
    assert _extract_noul_polarity({"probabilities": {"true": 0.2, "false": 0.8}}) == "false"
    assert _extract_noul_polarity("maybe") is None


def test_build_herb_380m_v2_pack_dual_tier_firewall_and_noul_balance(tmp_path: Path) -> None:
    bucket_root = tmp_path / "bucket"
    (bucket_root / "comm").mkdir(parents=True)
    (bucket_root / "kd").mkdir(parents=True)

    # Create a commercial_clean shard including router-signal-suite rows (requires split="train")
    # AND one deliberately poisoned row whose case_id is in EvalFirewallIndex.
    poisoned_state = {"context": "SEALED_EVAL_CANARY_DO_NOT_ADMIT_99999"}
    poisoned_q = "Is this sealed canary row leaked?"
    poisoned_hash = "00000000000000000000000000000000"

    comm_rows = [
        {
            "id": "poison_0",
            "source": "cais/mmlu",
            "split": "train",
            "state": json.dumps(poisoned_state),
            "questions": json.dumps({"q0": {"type": "noul", "instructions": poisoned_q, "criteria": {"true": "yes", "false": "no"}}}),
            "gold": json.dumps({"q0": {"label": "true"}}),
            "license": "MIT",
            "license_tier": "commercial_clean",
        }
    ]
    for i in range(40):
        is_noul = i < 16
        pol = "true" if i % 2 == 0 else "false"
        if is_noul:
            q_obj = {"q0": {"type": "noul", "instructions": f"Router check #{i}?", "criteria": {"true": "yes", "false": "no"}}}
            g_obj = {"q0": {"label": pol}}
        else:
            q_obj = {"q0": {"type": "choice", "instructions": f"Pick MMLU option #{i}?", "criteria": {"a": "alpha", "b": "beta"}}}
            g_obj = {"q0": {"label": "a"}}
        comm_rows.append(
            {
                "id": f"comm_{i}",
                "source": "vllm-sr/router-signal-suite:ragtruth" if is_noul else "cais/mmlu",
                "split": "train",
                "state": json.dumps({"doc": f"Clean commercial document #{i}"}),
                "questions": json.dumps(q_obj),
                "gold": json.dumps(g_obj),
                "license": "Apache-2.0" if is_noul else "MIT",
                "license_tier": "commercial_clean",
            }
        )
    comm_path = bucket_root / "comm" / "comm.jsonl"
    comm_path.write_text("\n".join(json.dumps(r) for r in comm_rows) + "\n", encoding="utf-8")

    # Create a research_kd shard with choice + noul + score + teacher_probs
    kd_rows = []
    for i in range(60):
        if i < 20:
            pol = "true" if i % 2 == 0 else "false"
            q_obj = {"q0": {"type": "noul", "instructions": f"KD verify #{i}?", "criteria": {"true": "yes", "false": "no"}}}
            g_obj = {"q0": {"label": pol}}
            tp = {"q0": {"true": 0.9, "false": 0.1}} if pol == "true" else {"q0": {"true": 0.1, "false": 0.9}}
        elif i < 26:
            q_obj = {"q0": {"type": "score", "instructions": f"KD rate #{i}?", "criteria": {"low": "1", "mid": "2", "high": "3"}}}
            g_obj = {"q0": {"label": "high"}}
            tp = {"q0": {"low": 0.05, "mid": 0.15, "high": 0.80}}
        else:
            q_obj = {"q0": {"type": "choice", "instructions": f"KD choose #{i}?", "criteria": {"a": "one", "b": "two"}}}
            g_obj = {"q0": {"label": "b"}}
            tp = {"q0": {"a": 0.15, "b": 0.85}}
        kd_rows.append(
            {
                "id": f"kd_{i}",
                "source": "karpo_v20",
                "split": "train",
                "state": json.dumps({"text": f"KD passage #{i}"}),
                "questions": json.dumps(q_obj),
                "gold": json.dumps(g_obj),
                "teacher_probs": json.dumps(tp),
                "license": "Karpo-31B-KD",
                "license_tier": "research_kd",
            }
        )
    kd_path = bucket_root / "kd" / "kd.jsonl"
    kd_path.write_text("\n".join(json.dumps(r) for r in kd_rows) + "\n", encoding="utf-8")

    mix_cfg = {
        "schema_version": "herb_380m_v2_mixture_v1",
        "seed": 42,
        "task_type_targets": {"noul_target_frac": 0.25, "score_target_frac": 0.08},
        "buckets": [
            {
                "name": "broad_commercial_clean_qa_v1",
                "tier": "tier1_broad_core",
                "weight": 0.35,
                "target_rows": 30,
                "license_tier": "commercial_clean",
                "shards": [
                    {
                        "id": "comm_shard",
                        "rel_path": "comm/comm.jsonl",
                        "schema_adapter": "stage_decision_v1",
                        "license": "MIT",
                        "license_tier": "commercial_clean",
                        "target_rows": 30,
                    }
                ],
            },
            {
                "name": "broad_v19_stage1",
                "tier": "tier1_broad_core",
                "weight": 0.50,
                "target_rows": 50,
                "license_tier": "research_kd",
                "shards": [
                    {
                        "id": "kd_shard",
                        "rel_path": "kd/kd.jsonl",
                        "schema_adapter": "stage_decision_v1",
                        "license": "Karpo-31B-KD",
                        "license_tier": "research_kd",
                        "target_rows": 50,
                    }
                ],
            },
            {
                "name": "specialist_negation_entity_noul",
                "tier": "tier2_specialist_replay",
                "weight": 0.15,
                "target_rows": 12,
                "license_tier": "commercial_clean",
                "procedural_negation_rows": 12,
                "shards": [],
            },
        ],
    }

    fw_idx = EvalFirewallIndex(
        text_hashes=frozenset({poisoned_hash}),
        case_ids=frozenset({"poison_0"}),
        image_hashes=frozenset(),
    )
    block_cfg = load_from_scratch_mixture_config(_REPO / "configs" / "from_scratch_mixture_v1.json")
    out_dir = tmp_path / "herb_380m_v2_pack"

    receipt = build_herb_380m_v2_pack(
        mix_cfg=mix_cfg,
        block_cfg=block_cfg,
        bucket_root=bucket_root,
        out_dir=out_dir,
        firewall_index=fw_idx,
    )

    assert receipt["verdict"] == "GO"
    assert receipt["total_violations"] == 0
    assert receipt["firewall_text_hash_count"] == 1
    assert receipt["dropped_counts"].get("eval_firewall_collision", 0) == 1
    assert receipt["task_type_fractions"].get("noul", 0.0) >= 0.20
    noul_pol = receipt["noul_polarity_counts"]
    assert noul_pol.get("true", 0) > 0 and noul_pol.get("false", 0) > 0

    # Verify launcher parity: train_herb_380m_8gpu.resolve_training_shards on BOTH tiers!
    manifest_path = out_dir / "manifest.json"
    all_shards = resolve_training_shards(manifest_path, license_tier="all", bucket_root=out_dir)
    comm_shards = resolve_training_shards(manifest_path, license_tier="commercial_clean", bucket_root=out_dir)
    assert len(all_shards) == 2
    assert all(Path(s["path"]).is_file() for s in all_shards)
    assert len(comm_shards) == 1
    assert comm_shards[0]["id"] == "herb_380m_v2_commercial_clean"
    assert Path(comm_shards[0]["path"]).is_file()
