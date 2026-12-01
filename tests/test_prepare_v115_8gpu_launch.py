"""Unit tests for `scripts/prepare_v115_8gpu_launch.py`."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

_SCRIPTS_DIR = Path(__file__).resolve().parent.parent / "scripts"
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))

import prepare_v115_8gpu_launch as prep  # noqa: E402


def _write_fake_ckpt(
    ckpt_dir: Path,
    *,
    hidden_size: int = 768,
    head_width: int = 384,
    scalar_mix_stride: int = 2,
) -> None:
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    cfg = {
        "model_type": "ultrabert",
        "hidden_size": hidden_size,
        "num_hidden_layers": 22,
        "num_attention_heads": 12,
        "vocab_size": 50368,
        "decision_config": {
            "head_type": "hybrid_sab",
            "head_width": head_width,
            "scalar_mix_stride": scalar_mix_stride,
            "per_type_scalar_mix": True,
        },
    }
    (ckpt_dir / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
    (ckpt_dir / "model.safetensors").write_bytes(b"fake-weights")


def _populate_fake_bucket(bucket_dir: Path) -> None:
    for fname in prep.DEFAULT_STAGE3_FILES:
        p = bucket_dir / "stage3_ready" / fname
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b"PAR1")
    for fname in prep.DEFAULT_EVAL_CAL_FILES:
        p = bucket_dir / "eval_cal" / fname
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b"PAR1")
    for rel in (
        prep.DEFAULT_REPLAY_REL,
        prep.DEFAULT_ENTITY_TRAIN_REL,
        prep.DEFAULT_ENTITY_EVAL_REL,
    ):
        p = bucket_dir / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b"{}\n")
    _write_fake_ckpt(bucket_dir / prep.DEFAULT_BASE_REL)


def test_curriculum_spec_and_invariants_pass(tmp_path: Path) -> None:
    _populate_fake_bucket(tmp_path)
    plan = prep.build_launch_plan(bucket_dir=tmp_path)
    assert plan["dry_run_only"] is True
    assert plan["ceo_gate_required"] is True
    assert plan["invariants"]["passed"] is True
    assert plan["invariants"]["violations"] == []
    assert plan["readiness_summary"]["data_ready"] is True
    assert plan["readiness_summary"]["base_v114_ready"] is True
    assert plan["readiness_summary"]["ready_for_ceo_launch_proposal"] is True
    assert len(plan["curriculum"]["headroom_table"]) == 10
    assert len(plan["curriculum"]["arms"]) == 4
    assert set(plan["curriculum"]["zero_cot_wall_cids"]) == {"45", "30"}
    assert "--execute" not in plan["vast_fleet_dry_run_cmd"]


def test_donor_intake_detects_compatible_asymcb_mismatch_and_pending(tmp_path: Path) -> None:
    _populate_fake_bucket(tmp_path)
    _write_fake_ckpt(tmp_path / "research/v115_h2_know_donor/donor_f4_s600", hidden_size=768, scalar_mix_stride=2)
    _write_fake_ckpt(
        tmp_path / "ablation_20261129/ub_rerank_born_again_r5/model/best_ema",
        hidden_size=768,
        scalar_mix_stride=1,
    )
    _write_fake_ckpt(
        tmp_path / "research/v115_h2b_broad_donor/donor_f4_s600",
        hidden_size=1024,
        scalar_mix_stride=2,
    )
    intake = prep.inspect_donor_intake(tmp_path)
    assert intake["base_ready"] is True

    h2a = intake["donors"]["H2a_code_causal"]
    assert h2a["status"] == "ready"
    assert h2a["encoder_compatible"] is True
    assert h2a["shape_compatible"] is True
    assert h2a["intake_mode"] == "weight_merge_dsbm_ties"

    r5 = intake["donors"]["R5_born_again_know"]
    assert r5["status"] == "ready"
    assert r5["encoder_compatible"] is True
    assert r5["shape_compatible"] is False
    assert r5["intake_mode"] == "asymcb_encoder_only"
    assert any("scalar_mix_stride" in m for m in r5["head_mismatches"])

    h2b = intake["donors"]["H2b_broad_stem_nli"]
    assert h2b["status"] == "ready"
    assert h2b["encoder_compatible"] is False
    assert h2b["intake_mode"] == "kd_teacher_only"
    assert any("hidden_size" in m for m in h2b["arch_mismatches"])

    h1 = intake["donors"]["H1_entity_other"]
    assert h1["status"] == "pending"
    assert h1["intake_mode"] == "pending_completion"


def test_validate_campaign_invariants_catches_violations() -> None:
    spec = prep.load_v115_curriculum_spec()
    bad_arms = [dict(spec["arms"][0])]
    bad_arms[0]["cfg"] = dict(bad_arms[0]["cfg"], anchor_kl_on_all=True)
    bad_arms[0]["data_mix"] = {"headroom_knowledge_cids": ["43", "45"]}

    budget = prep.estimate_8gpu_budget(bad_arms, dph_usd=20.0)
    violations = prep.validate_campaign_invariants(
        arms=bad_arms,
        headroom_table=spec["headroom_table"],
        zero_cot_wall_cids=spec["zero_cot_wall_cids"],
        budget=budget,
        max_dph=16.0,
        max_budget_usd=10.0,
    )
    joined = "\n".join(violations)
    assert "anchor_kl_on_all=False" in joined
    assert "zero-CoT wall CIDs" in joined
    assert "exceeds max_dph" in joined
    assert "exceeds cap" in joined


def test_audit_bucket_inputs_flags_missing_files(tmp_path: Path) -> None:
    audit = prep.audit_bucket_inputs(tmp_path)
    assert audit["all_present"] is False
    assert audit["present_files"] == 0
    assert len(audit["missing_files"]) == audit["total_files"]


@pytest.mark.parametrize("topology", ["parallel_4x2", "sequential_8gpu"])
def test_rendered_launcher_script_valid_bash_and_safe(tmp_path: Path, topology: str) -> None:
    _populate_fake_bucket(tmp_path)
    _write_fake_ckpt(tmp_path / "research/v115_h2_know_donor/donor_f4_s600")
    plan = prep.build_launch_plan(bucket_dir=tmp_path, topology=topology)
    out_dir = tmp_path / f"artifacts_{topology}"
    written = prep.write_launch_artifacts(plan, out_dir)

    script_text = written["script"].read_text(encoding="utf-8")
    assert "HF_XET_HIGH_PERFORMANCE=1" in script_text
    assert "/dev/shm/v115_8gpu" in script_text
    assert 'echo "OK" > "$WORK_ROOT/campaign.done"' in script_text
    assert "vastai create" not in script_text
    assert "--execute" not in script_text
    assert "H2a_code_causal" in script_text
    if topology == "parallel_4x2":
        assert "CUDA_VISIBLE_DEVICES=0,1" in script_text
        assert "CUDA_VISIBLE_DEVICES=6,7" in script_text
    else:
        assert "CUDA_VISIBLE_DEVICES=" not in script_text

    res = subprocess.run(["bash", "-n", str(written["script"])], capture_output=True, text=True)
    assert res.returncode == 0, res.stderr


def test_cli_dry_run_json_and_write_dir(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    _populate_fake_bucket(tmp_path)
    out_dir = tmp_path / "out"
    rc = prep.main(["--bucket-dir", str(tmp_path), "--write-dir", str(out_dir), "--json"])
    assert rc == 0
    parsed = json.loads(capsys.readouterr().out)
    assert parsed["invariants"]["passed"] is True
    assert (out_dir / "campaign_manifest.json").is_file()
    assert (out_dir / "run_v115_8gpu_campaign.sh").is_file()
