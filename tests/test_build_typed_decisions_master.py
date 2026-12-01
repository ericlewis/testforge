"""Tests for `typed_decisions_master_v1` loader, schema adapters, and materialized manifest."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

_REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (_REPO_ROOT / "src", _REPO_ROOT / "scripts"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from build_typed_decisions_master import build_master_manifest  # noqa: E402
from testforge.data.master_pack import (  # noqa: E402
    CANONICAL_FIELDS,
    DEFAULT_MANIFEST_PATH,
    adapt_row_to_canonical,
    check_natural_phrasing,
    filter_shards,
    load_master_manifest,
    validate_master_manifest,
)


def _synthetic_manifest() -> dict:
    return {
        "schema_version": "typed_decisions_master_v1",
        "recipes": {
            "text_commercial_clean": {
                "license_tier": "commercial_clean",
                "include_eval": False,
                "protected_replay_floors": {
                    "tool_calling": 0.04,
                    "high_k_intent": 0.05,
                    "state_machine_16k": 0.06,
                },
            },
            "text_full_kd": {
                "license_tier": "all",
                "include_eval": False,
                "protected_replay_floors": {
                    "tool_calling": 0.04,
                    "high_k_intent": 0.05,
                    "state_machine_16k": 0.06,
                },
            },
        },
        "shards": [
            {
                "id": "clean_sm",
                "rel_path": "stage3_ready/v34_statemachine_policy_48k.parquet",
                "role": "train",
                "split": "train",
                "pillar": "text_core",
                "modality": "text",
                "modalities": ["text"],
                "task_types": ["choice", "noul"],
                "schema_adapter": "stage_decision_v1",
                "license": "synthetic-internal",
                "license_tier": "commercial_clean",
                "num_rows": 48000,
                "size_bytes": 123,
                "sha256": "a" * 64,
                "firewall_status": "train_cleared",
                "protected_replay": True,
                "protected_replay_bucket": "state_machine_16k",
                "min_mixture_weight": 0.06,
            },
            {
                "id": "kd_tools",
                "rel_path": "stage3_ready/v42_tools_retrieval_arts_60k_karpo_kd.parquet",
                "role": "train",
                "split": "train",
                "pillar": "text_core",
                "modality": "text",
                "modalities": ["text"],
                "task_types": ["choice", "noul"],
                "schema_adapter": "stage_decision_v1",
                "license": "Karpo-31B-KD",
                "license_tier": "research_kd",
                "num_rows": 60000,
                "size_bytes": 456,
                "sha256": "b" * 64,
                "firewall_status": "train_cleared",
                "protected_replay": True,
                "protected_replay_bucket": "tool_calling",
                "min_mixture_weight": 0.04,
            },
            {
                "id": "nc_blocked_test",
                "rel_path": "stage3_ready/sharealike_bad.parquet",
                "role": "train",
                "split": "train",
                "pillar": "text_core",
                "modality": "text",
                "modalities": ["text"],
                "task_types": ["choice"],
                "schema_adapter": "stage_decision_v1",
                "license": "CC-BY-SA-4.0",
                "license_tier": "blocked",
                "num_rows": 100,
                "size_bytes": 10,
                "sha256": "c" * 64,
                "firewall_status": "train_cleared",
                "protected_replay": False,
            },
            {
                "id": "sealed_eval_cal",
                "rel_path": "eval_cal/v11_val_balanced.parquet",
                "role": "eval_only",
                "split": "eval",
                "pillar": "eval_sealed",
                "modality": "text",
                "modalities": ["text"],
                "task_types": ["choice"],
                "schema_adapter": "stage_decision_v1",
                "license": "synthetic-internal",
                "license_tier": "commercial_clean",
                "num_rows": 3475,
                "size_bytes": 789,
                "sha256": "d" * 64,
                "firewall_status": "sealed_eval_only",
                "protected_replay": False,
            },
            {
                "id": "sealed_di03",
                "rel_path": "di03/decision_index_v3.parquet",
                "role": "eval_only",
                "split": "eval",
                "pillar": "eval_sealed",
                "modality": "text",
                "modalities": ["text"],
                "task_types": ["choice"],
                "schema_adapter": "stage_decision_v1",
                "license": "synthetic-internal",
                "license_tier": "commercial_clean",
                "num_rows": 1000,
                "size_bytes": 100,
                "sha256": "e" * 64,
                "firewall_status": "sealed_eval_only",
                "protected_replay": False,
            },
        ],
    }


def test_commercial_clean_excludes_kd_and_blocked() -> None:
    manifest = _synthetic_manifest()
    clean = filter_shards(manifest, license_tier="commercial_clean")
    assert [s["id"] for s in clean] == ["clean_sm"]

    all_shards = filter_shards(manifest, license_tier="all")
    assert [s["id"] for s in all_shards] == ["clean_sm", "kd_tools"]


def test_eval_only_never_returned_by_training_filter() -> None:
    manifest = _synthetic_manifest()
    # Even if an eval_only shard were mislabeled role='train', path firewall blocks eval_cal/ and di03/
    manifest["shards"].append(
        {
            **manifest["shards"][3],
            "id": "mislabeled_eval_cal",
            "role": "train",
            "split": "train",
        }
    )
    shards = filter_shards(manifest, license_tier="all")
    ids = {s["id"] for s in shards}
    assert "sealed_eval_cal" not in ids
    assert "sealed_di03" not in ids
    assert "mislabeled_eval_cal" not in ids


def test_natural_phrasing_invariant_rejects_placeholders() -> None:
    ok_good, hits_good = check_natural_phrasing("Based on this picture, what is the man awaiting?")
    assert ok_good and hits_good == []

    ok_bad1, hits_bad1 = check_natural_phrasing("Look at `photo` and answer.")
    assert not ok_bad1 and "`photo`" in hits_bad1

    ok_bad2, hits_bad2 = check_natural_phrasing("Inspect <asset_key> carefully.")
    assert not ok_bad2 and "<asset_key>" in hits_bad2


def test_adapt_row_to_canonical_normalizes_all_formats() -> None:
    stage3_row = {
        "id": "s3_1",
        "source_family": "v38_pyexec",
        "source": "v38_pyexec/test",
        "state": json.dumps({"python_code": "def f(): return 1"}),
        "questions": json.dumps({"q": {"type": "choice", "instructions": "Pick output", "criteria": {"a": "1", "b": "2"}}}),
        "gold": json.dumps({"q": {"type": "choice", "choice": "a", "probabilities": {"a": 1.0, "b": 0.0}}}),
    }
    entity_row = {
        "id": "ent_1",
        "source_family": "entity_binding_v1",
        "source": "entity_binding_train",
        "state": json.dumps({"assigned_vin": "VIN-1"}),
        "questions": json.dumps({"q": {"type": "choice", "instructions": "Which vehicle?", "criteria": {"a": "assigned"}}}),
        "gold": json.dumps({"q": {"type": "choice", "choice": "a"}}),
        "family_id": "fam_0",
        "eval_split": "train",
    }
    vision_row = {
        "uid": "w2_aok_0",
        "source": "aokvqa_train",
        "split": "train",
        "question_type": "choice",
        "image_path": "",
        "state": json.dumps({"task": "real_image_vqa_mcq"}),
        "question": "Based on this picture, what is shown?",
        "options_json": json.dumps({"opt_0": "cat", "opt_1": "dog"}),
        "gold_key": "opt_0",
        "bucket": "A_general_vqa",
        "license": "Apache-2.0",
        "image_width": 640,
        "image_height": 480,
    }
    span_row = {
        "id": "span_1",
        "source": "ragtruth",
        "split": "train",
        "state": "The contract was signed on May 1, 2025.",
        "question": "Extract the signing date.",
        "spans": [{"start": 27, "end": 38, "text": "May 1, 2025"}],
        "license": "MIT",
    }

    for raw in (stage3_row, entity_row, vision_row, span_row):
        canon = adapt_row_to_canonical(raw)
        assert tuple(canon.keys()) == CANONICAL_FIELDS
        assert canon["id"]
        assert canon["license_tier"] in ("commercial_clean", "research_kd")


def test_materialized_manifest_is_valid() -> None:
    manifest_path = DEFAULT_MANIFEST_PATH.expanduser()
    if not manifest_path.is_file():
        pytest.skip(f"Materialized manifest not found at {manifest_path}")

    manifest = load_master_manifest(manifest_path)
    report = validate_master_manifest(
        manifest,
        bucket_root=manifest_path.parents[2],
        check_files_exist=True,
    )
    assert report["valid"], f"Manifest validation failed: {report['errors']}"
    assert manifest["summary"]["train_shards"] > 0
    assert manifest["summary"]["eval_only_shards"] > 0

    # Verify #343 protected replay buckets are present in training shards
    replay_buckets = {
        s.get("protected_replay_bucket")
        for s in filter_shards(manifest, license_tier="all", protected_replay_only=True)
    }
    assert {"tool_calling", "high_k_intent", "calibration_hallucination", "state_machine_16k"}.issubset(replay_buckets)
