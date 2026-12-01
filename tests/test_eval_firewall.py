"""Unit tests for the Zero-Leakage Eval Firewall Registry (`eval_firewall.py`)."""

from __future__ import annotations

import json
from pathlib import Path

from testforge.eval import eval_firewall as ef


def test_source_path_and_split_firewall_blocks_all_sealed_evals() -> None:
    # Blocked paths & repos
    assert not ef.check_source_path_and_split("eval_cal/v11_val_balanced.parquet")[0]
    assert not ef.check_source_path_and_split("data_packs/entity_other_v1/eval_sealed.jsonl")[0]
    assert not ef.check_source_path_and_split("eval_harness/span_eval_sealed_v1/manifest_sealed_v1.jsonl")[0]
    assert not ef.check_source_path_and_split("vllm-sr/router-signal-suite", split="hold-ailuminate")[0]
    assert not ef.check_source_path_and_split("lmms-lab/MME", split="test")[0]
    assert not ef.check_source_path_and_split("Lin-Chen/MMStar", split="val")[0]
    assert not ef.check_source_path_and_split("lmms-lab/GQA", split="testdev_balanced_instructions")[0]
    assert not ef.check_source_path_and_split("HuggingFaceM4/ChartQA", split="test")[0]
    assert not ef.check_source_path_and_split("decagon-ai/AudioDecisionBench-v0", split="train")[0]

    # Allowed strictly train splits
    assert ef.check_source_path_and_split("lmms-lab/GQA", split="train_balanced_instructions")[0]
    assert ef.check_source_path_and_split("HuggingFaceM4/ChartQA", split="train")[0]
    assert ef.check_source_path_and_split("vllm-sr/router-signal-suite", split="train")[0]
    assert ef.check_source_path_and_split("data_packs/omniv3_vision_wave2/train.parquet", split="train")[0]


def test_license_tier_classifier_enforces_commercial_clean_vs_research_kd_vs_blocked() -> None:
    assert ef.classify_license_tier("Apache-2.0") == "commercial_clean"
    assert ef.classify_license_tier("MIT") == "commercial_clean"
    assert ef.classify_license_tier("CC-BY-4.0") == "commercial_clean"
    assert ef.classify_license_tier("CC0-1.0") == "commercial_clean"
    assert ef.classify_license_tier("BSD-3-Clause") == "commercial_clean"

    assert ef.classify_license_tier("CC-BY-NC-4.0") == "research_kd"
    assert ef.classify_license_tier("Karpo-31B KD") == "research_kd"
    assert ef.classify_license_tier("ODC-BY") == "research_kd"

    # Must NEVER leak into commercial_clean
    assert ef.classify_license_tier("CC-BY-SA-4.0") == "blocked"
    assert ef.classify_license_tier("CC-BY-NC-ND-4.0") == "blocked"
    assert ef.classify_license_tier("LMSYS-Chat-1M") == "blocked"
    assert ef.classify_license_tier("GPL-3.0") == "blocked"
    assert ef.classify_license_tier("MIT", gated=True) == "blocked"
    assert ef.classify_license_tier(None) == "blocked"


def test_natural_phrasing_guard_blocks_brittle_placeholders() -> None:
    ok1, hits1 = ef.check_natural_phrasing("Does the image show a cracked phone screen?")
    assert ok1 and hits1 == []

    ok2, hits2 = ef.check_natural_phrasing("Does the photo support `claim`?")
    assert ok2 and hits2 == []  # non-media backtick stays allowed

    bad1, hits3 = ef.check_natural_phrasing("How severe is the damage in `photo`?")
    assert not bad1 and "`photo`" in hits3

    bad2, hits4 = ef.check_natural_phrasing("Where is <ref_exemplar> in <scene_image>?")
    assert not bad2 and "<ref_exemplar>" in hits4


def test_build_and_audit_cryptographic_eval_firewall_roundtrip(tmp_path: Path) -> None:
    sealed_dir = tmp_path / "eval_harness" / "span_eval_sealed_v1"
    sealed_dir.mkdir(parents=True)
    sealed_file = sealed_dir / "manifest_sealed_v1.jsonl"
    sealed_rows = [
        {"case_id": "span_sealed_v1_pii_pos_000", "state": "Contact Priya Nair at priya.nair@example-corp.io immediately."},
        {"case_id": "span_sealed_v1_ner_pos_001", "state": "Vanguard Optics issued invoice INV-4100 for $2,500."},
    ]
    sealed_file.write_text("\n".join(json.dumps(r) for r in sealed_rows) + "\n", encoding="utf-8")

    idx = ef.build_firewall_index(tmp_path)
    idx_path = tmp_path / "eval_firewall_v1.json"
    idx.save(idx_path)
    reloaded = ef.EvalFirewallIndex.load(idx_path)
    assert reloaded.suite_files["span_eval_sealed_v1"]["rows"] == 2
    assert len(reloaded.text_hashes) == 2

    # Clean commercial training batch -> GO
    clean_batch = [
        {
            "id": "train_row_0001",
            "source_repo": "lmms-lab/GQA",
            "split": "train_balanced",
            "license": "CC-BY-4.0",
            "modality": "vision",
            "state": "Inspect the kitchen counter in the attached photo.",
            "question": "Is there a red mug next to the sink?",
        }
    ]
    res_ok = ef.audit_training_rows(clean_batch, reloaded, required_license_tier="commercial_clean")
    assert res_ok["verdict"] == "GO"
    assert res_ok["total_violations"] == 0

    # Contaminated batch (text leak + ID leak + NC license + brittle `photo` phrasing) -> NO-GO
    dirty_batch = [
        {
            "id": "span_sealed_v1_pii_pos_000",
            "source_repo": "lmms-lab/MME",
            "split": "test",
            "license": "CC-BY-NC-4.0",
            "modality": "vision",
            "state": "  contact priya nair at priya.nair@example-corp.io immediately. ",
            "question": "What color is `photo`?",
        }
    ]
    res_bad = ef.audit_training_rows(dirty_batch, reloaded, required_license_tier="commercial_clean")
    assert res_bad["verdict"] == "NO-GO"
    assert res_bad["counts"]["sealed_text_hash_collisions"] == 1
    assert res_bad["counts"]["sealed_case_id_collisions"] == 1
    assert res_bad["counts"]["forbidden_eval_source_paths"] == 1
    assert res_bad["counts"]["license_tier_violations"] == 1
    assert res_bad["counts"]["brittle_placeholder_phrasing"] == 1
