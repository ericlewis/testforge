"""Tests for Division 4 From-Scratch Corpus Audit & Zero-Leakage Eval Firewall."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

_REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (_REPO_ROOT / "src", _REPO_ROOT / "scripts"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from audit_from_scratch_corpus import (  # noqa: E402
    BOILERPLATE_METADATA_HASHES,
    audit_blocked_artifacts,
    audit_rows_against_firewall,
    check_row_zero_mass_quarantine,
    filter_cleared_train_shards,
    is_blocked_corpus_path,
    summarize_manifest_inventory,
)
from testforge.data.master_pack import load_master_manifest  # noqa: E402
from testforge.eval import eval_firewall as ef  # noqa: E402
from testforge.flywheel import negation_noul_pack as nnp  # noqa: E402


def test_blocklist_enforces_vela3_stage2_pending_unscored_and_eval_only() -> None:
    blocked_cases = [
        ("data_packs/vela3_gold_gated_32k_cluster_e.parquet", "train", "train"),
        ("stage2/v16_stage2_karpo_kd.parquet", "train", "train"),
        ("stage2/v20_stage2_260k_karpo_kd.parquet", "train", "train"),
        ("stage3_pending/v21_longctx_16k_32k_unscored.parquet", "train", "train"),
        ("stage3_unscored/v47_real_alltypes_tools_arts_logic_60k_unscored.parquet", "train", "train"),
        ("eval_cal/v11_val_balanced.parquet", "eval_only", "eval"),
        ("data_packs/entity_other_v1/eval_sealed.jsonl", "train", "eval"),
        ("stage3_ready/some_random_train.parquet", "eval_only", "eval"),
    ]
    for rel, role, split in blocked_cases:
        blocked, reason = is_blocked_corpus_path(rel, role=role, split=split)
        assert blocked, f"Expected {rel!r} (role={role}, split={split}) to be blocked, got reason={reason!r}"

    cleared_cases = [
        ("stage1/v19_stage1_820k_karpo_kd.parquet", "train", "train"),
        ("stage2_ready/v20_stage2_260k_karpo_kd.parquet", "train", "train"),
        ("stage3_ready/v34_statemachine_policy_48k.parquet", "train", "train"),
        ("data_packs/entity_other_v1/train.jsonl", "train", "train"),
        ("data_packs/omniv3_vision_wave2/vision_wave2_train_0000.parquet", "train", "train"),
    ]
    for rel, role, split in cleared_cases:
        blocked, reason = is_blocked_corpus_path(rel, role=role, split=split)
        assert not blocked, f"Expected {rel!r} to be cleared, got blocked ({reason})"


def test_zero_mass_quarantine_and_firewall_boilerplate_separation(tmp_path: Path) -> None:
    # Zero-mass / incomplete probability checks
    assert check_row_zero_mass_quarantine(
        {"gold": json.dumps({"q": {"probabilities": {"a": 0.0, "b": 0.0}}})}
    )[0]
    assert check_row_zero_mass_quarantine(
        {"gold": json.dumps({"q": {"score_complete": False, "probabilities": {"a": 1.0}}})}
    )[0]
    assert not check_row_zero_mass_quarantine(
        {"gold": json.dumps({"q": {"probabilities": {"a": 0.85, "b": 0.15}}})}
    )[0]

    # Build minimal synthetic firewall index containing 1 genuine sealed doc + 1 boilerplate hash
    sealed_dir = tmp_path / "eval_harness" / "span_eval_sealed_v1"
    sealed_dir.mkdir(parents=True)
    sealed_doc = "Confidential NDA between Vanguard Optics and Helios Labs effective January 2026."
    (sealed_dir / "manifest_sealed_v1.jsonl").write_text(
        json.dumps({"case_id": "sealed_case_001", "state": sealed_doc}) + "\n",
        encoding="utf-8",
    )
    idx = ef.build_firewall_index(tmp_path)
    bp_hash = next(iter(BOILERPLATE_METADATA_HASHES))
    idx.text_hashes.add(bp_hash)

    rows = [
        {
            "id": "clean_train_1",
            "license": "Apache-2.0",
            "state": "Routine warehouse manifest check for pallet 42.",
            "questions": json.dumps({"q": {"type": "choice", "instructions": "Select status."}}),
            "gold": json.dumps({"q": {"probabilities": {"ok": 1.0, "hold": 0.0}}}),
        },
        {
            "id": "leak_train_2",
            "license": "Apache-2.0",
            "state": sealed_doc,
            "questions": json.dumps({"q": {"type": "choice", "instructions": "Classify."}}),
            "gold": json.dumps({"q": {"probabilities": {"a": 0.0, "b": 0.0}}}),
        },
    ]
    res = audit_rows_against_firewall(rows, idx, required_license_tier="commercial_clean")
    assert res["rows_checked"] == 2
    assert res["raw_verdict"] == "NO-GO"
    assert res["genuine_text_hash_collisions"] == 1
    assert res["quarantined_zero_mass_rows"] == 1


def test_negation_noul_pack_clears_firewall_zero_violations() -> None:
    fw_path = Path("~/bucket/eval_harness/eval_firewall_v1.json").expanduser()
    if not fw_path.is_file():
        pytest.skip(f"eval_firewall_v1.json not present at {fw_path}")
    fw_idx = ef.EvalFirewallIndex.load(fw_path)
    train_rows = nnp.generate_negation_noul_train_pack(n_families_per_spec=4)
    res = audit_rows_against_firewall(
        train_rows,
        fw_idx,
        required_license_tier="commercial_clean",
        shard_license="synthetic-internal",
        shard_license_tier="commercial_clean",
    )
    assert res["raw_verdict"] == "GO"
    assert res["raw_total_violations"] == 0
    assert res["genuine_text_hash_collisions"] == 0
    assert res["quarantined_zero_mass_rows"] == 0


def test_live_bucket_manifest_inventory_and_blocked_proof() -> None:
    bucket_root = Path("~/bucket").expanduser()
    manifest_path = bucket_root / "data_packs/typed_decisions_master_v1/manifest.json"
    fw_path = bucket_root / "eval_harness/eval_firewall_v1.json"
    if not manifest_path.is_file() or not fw_path.is_file():
        pytest.skip("Bucket manifest or firewall index unavailable in current environment")

    manifest = load_master_manifest(manifest_path)
    inv = summarize_manifest_inventory(manifest)
    assert inv["total_shards"] == 91
    assert inv["train_shards"] == 79
    assert inv["eval_only_shards"] == 12
    assert inv["text_plus_routing_shards"] == 61
    assert inv["multimodal_train_shards"] == 18
    assert inv["commercial_clean_train_shards"] == 27
    assert inv["research_kd_train_shards"] == 52
    assert inv["commercial_clean_train_rows"] == 583899
    assert inv["research_kd_train_rows"] == 7323951

    # All #343 replay buckets exist in manifest, but high_k_intent has 0 commercial_clean shards
    pr = inv["protected_replay_343"]
    assert set(pr.keys()) == {"tool_calling", "high_k_intent", "calibration_hallucination", "state_machine_16k"}
    assert pr["high_k_intent"]["commercial_clean_shards"] == 0

    cleared_all = filter_cleared_train_shards(manifest, license_tier="all")
    assert len(cleared_all) == 79
    cleared_comm = filter_cleared_train_shards(manifest, license_tier="commercial_clean")
    assert len(cleared_comm) == 27

    # Blocked artifacts proof (vela3_gold_gated_32k_cluster_e.parquet, stage2/, stage3_pending/, stage3_unscored/)
    fw_idx = ef.EvalFirewallIndex.load(fw_path)
    blocked = audit_blocked_artifacts(bucket_root, fw_idx, sample_per_shard=200)
    vela = blocked["vela3_gold_gated_32k_cluster_e"]
    assert vela["blocked"] is True
    assert vela["has_license_metadata"] is False
    assert vela["eval_firewall_v1"]["raw_verdict"] == "NO-GO"
    assert vela["eval_firewall_v1"]["genuine_text_hash_collisions"] > 0
    assert vela["sixgram_hits_vs_v11_val_balanced"] > 0

    s2_map = {Path(x["rel_path"]).name: x for x in blocked["legacy_stage2"]}
    assert s2_map["v20_stage2_260k_karpo_kd.parquet"]["sha256_matches_stage2_ready"] is True
    assert s2_map["v16_stage2_karpo_kd.parquet"]["blocked"] is True
    assert s2_map["v20_stage2_karpo_kd.parquet"]["blocked"] is True
    assert blocked["stage3_pending"]["parquet_files"] == 21
    assert blocked["stage3_unscored"]["parquet_files"] == 1


def test_live_bucket_cleared_commercial_clean_shards_have_zero_collisions() -> None:
    bucket_root = Path("~/bucket").expanduser()
    manifest_path = bucket_root / "data_packs/typed_decisions_master_v1/manifest.json"
    fw_path = bucket_root / "eval_harness/eval_firewall_v1.json"
    if not manifest_path.is_file() or not fw_path.is_file():
        pytest.skip("Bucket manifest or firewall index unavailable in current environment")

    manifest = load_master_manifest(manifest_path)
    fw_idx = ef.EvalFirewallIndex.load(fw_path)
    cleared_comm = [s for s in filter_cleared_train_shards(manifest, license_tier="commercial_clean") if not s.get("external_reference")]
    assert len(cleared_comm) == 23  # 6 text_core + 14 vision_wave2 + 3 mm_v2

    for s in cleared_comm:
        p = bucket_root / s["rel_path"]
        from audit_from_scratch_corpus import _stream_file_rows

        _, rows = _stream_file_rows(p, max_rows=50 if s["pillar"] == "multimodal" else 200)
        res = audit_rows_against_firewall(
            rows,
            fw_idx,
            required_license_tier="commercial_clean",
            check_multimodal_phrasing=(s["pillar"] == "multimodal"),
            shard_license=s["license"],
            shard_license_tier=s["license_tier"],
        )
        assert res["raw_verdict"] == "GO", f"{s['id']} failed firewall: {res}"
        assert res["genuine_text_hash_collisions"] == 0
        assert res["quarantined_zero_mass_rows"] == 0
