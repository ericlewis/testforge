"""Pure-CPU unit tests for `scripts/train_omni_v3_pilot.py` (Herb-Omni v3 Spark Pilot Trainer)."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest

_SCRIPTS_DIR = Path(__file__).resolve().parent.parent / "scripts"
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))

import train_omni_v3_pilot as pilot  # noqa: E402


# ---------------------------------------------------------------------------
# 1. Config & CLI parsing
# ---------------------------------------------------------------------------


def test_parse_args_defaults_and_overrides() -> None:
    cfg = pilot.parse_args([])
    assert cfg.arm == "gated_lora"
    assert cfg.stage1_steps == 250
    assert cfg.stage2_steps == 600
    assert cfg.lora_rank == 32
    assert cfg.lora_alpha == 32.0
    assert cfg.text_replay_frac == 0.40
    assert cfg.effective_text_replay_frac == 0.0  # frozen text path for gated_lora
    assert cfg.lwf_beta == 0.8
    assert cfg.lwf_tau == 2.0
    assert cfg.max_image_tokens == 128
    assert cfg.default_image_tokens == 64
    assert cfg.highres_box_tokens == 144
    assert cfg.shared_state_max_len == 1024
    assert cfg.local_cache_dir == "/tmp/omniv3_local"
    assert cfg.seed == 20261201
    assert cfg.dry_run is False
    assert "omni_v3_spark_pilot_gated_lora" in cfg.out_dir

    cfg_b = pilot.parse_args(
        [
            "--arm",
            "full_unfreeze",
            "--stage1-steps",
            "50",
            "--stage2-steps",
            "200",
            "--text-replay-frac",
            "0.40",
            "--lwf-beta",
            "0.9",
            "--lwf-tau",
            "2.5",
            "--max-image-tokens",
            "144",
            "--freeze-below-layer",
            "4",
            "--dry-run",
        ]
    )
    assert cfg_b.arm == "full_unfreeze"
    assert cfg_b.effective_text_replay_frac == 0.40
    assert cfg_b.stage1_steps == 50
    assert cfg_b.stage2_steps == 200
    assert cfg_b.max_image_tokens == 144
    assert cfg_b.freeze_below_layer == 4
    assert cfg_b.dry_run is True
    assert "omni_v3_spark_pilot_full_unfreeze" in cfg_b.out_dir


def test_config_validation_rejects_bad_values() -> None:
    with pytest.raises(ValueError, match="Unsupported arm"):
        pilot.OmniV3PilotConfig(arm="invalid_arm")
    with pytest.raises(ValueError, match="text_replay_frac"):
        pilot.OmniV3PilotConfig(text_replay_frac=1.0)
    with pytest.raises(ValueError, match="lora_rank"):
        pilot.OmniV3PilotConfig(lora_rank=0)
    with pytest.raises(ValueError, match="max_image_tokens"):
        pilot.OmniV3PilotConfig(max_image_tokens=-16)


# ---------------------------------------------------------------------------
# 2. Stage 1 — Projector-Only Warmup Freeze Invariants
# ---------------------------------------------------------------------------


def test_stage1_freezes_backbone_joint_head_encoders_and_unfreezes_projectors() -> None:
    model = pilot.SyntheticOmniV3Model(num_layers=22, hidden_size=32, intermediate_size=48, lora_rank=8)
    summary = pilot.configure_stage1_trainable_params(model, include_box_head=True)

    assert summary["stage"] == "stage1_projector_warmup"
    assert summary["backbone_base_trainable"] == 0
    assert summary["joint_head_base_trainable"] == 0
    assert summary["encoder_trainable"] == 0
    assert summary["lora_trainable"] == 0
    assert summary["trainable_params"] > 0

    # Exhaustive parameter check
    for name, param in model.named_parameters():
        if name.startswith(("backbone.", "joint_head.", "head.", "vision_encoder.", "audio_encoder.")):
            assert param.requires_grad is False, f"Expected frozen in Stage 1: {name}"
        elif name.startswith(("vision_projector.", "audio_projector.", "box_head.")) or any(
            tok in name for tok in ("img_start", "img_end", "aud_start", "aud_end")
        ):
            assert param.requires_grad is True, f"Expected trainable in Stage 1: {name}"

    # Optional box_head=False freezes box_head too
    summary_no_box = pilot.configure_stage1_trainable_params(model, include_box_head=False)
    assert summary_no_box["trainable_params"] < summary["trainable_params"]
    for name, param in model.named_parameters():
        if name.startswith("box_head."):
            assert param.requires_grad is False


def test_stage1_freeze_invariant_assertion_catches_leaks() -> None:
    model = pilot.SyntheticOmniV3Model(num_layers=4, hidden_size=16, intermediate_size=24, lora_rank=4)
    pilot.configure_stage1_trainable_params(model)
    # Deliberately corrupt a backbone param to require_grad=True
    model._params["backbone.layers.0.self_attn.q_proj.weight"].requires_grad_(True)
    with pytest.raises(AssertionError, match="Stage 1 freeze invariant violated"):
        pilot.assert_stage1_freeze_invariants(model)

    # Restore backbone and corrupt joint_head
    model._params["backbone.layers.0.self_attn.q_proj.weight"].requires_grad_(False)
    model._params["joint_head.lin_readout.weight"].requires_grad_(True)
    with pytest.raises(AssertionError, match="joint_head_trainable"):
        pilot.assert_stage1_freeze_invariants(model)


# ---------------------------------------------------------------------------
# 3. Stage 2 — Arm A (`gated_lora`) Freeze Invariants & 0.000000 Text Parity
# ---------------------------------------------------------------------------


def test_stage2_gated_lora_only_unfreezes_all_layer_lora_and_projectors() -> None:
    model = pilot.SyntheticOmniV3Model(num_layers=22, hidden_size=32, intermediate_size=48, lora_rank=8)
    summary = pilot.configure_stage2_gated_lora_params(model, include_box_head=True)

    assert summary["stage"] == "stage2_gated_lora"
    assert summary["backbone_base_trainable"] == 0
    assert summary["joint_head_base_trainable"] == 0
    assert summary["encoder_trainable"] == 0
    assert summary["lora_trainable"] > 0
    assert summary["lora_num_layers"] == 22
    assert summary["lora_layer_indices"] == list(range(22))
    assert set(summary["lora_target_projections"]) == set(pilot.LORA_TARGET_PROJECTIONS)

    for name, param in model.named_parameters():
        is_lora = name.endswith((".lora_A", ".lora_B"))
        if name.startswith("backbone.") and not is_lora:
            assert param.requires_grad is False, f"Base UltraBERT weight must stay frozen: {name}"
        elif is_lora:
            assert param.requires_grad is True, f"LoRA weight must be trainable: {name}"
        elif name.startswith(("joint_head.", "vision_encoder.", "audio_encoder.")):
            assert param.requires_grad is False, f"Joint head / encoder must stay frozen: {name}"
        elif name.startswith(("vision_projector.", "audio_projector.", "box_head.")) or any(
            tok in name for tok in ("img_start", "img_end", "aud_start", "aud_end")
        ):
            assert param.requires_grad is True


def test_stage2_gated_lora_invariant_catches_unfrozen_base_weight() -> None:
    model = pilot.SyntheticOmniV3Model(num_layers=4, hidden_size=16, intermediate_size=24, lora_rank=4)
    pilot.configure_stage2_gated_lora_params(model)
    model._params["backbone.layers.2.mlp.up_proj.weight"].requires_grad_(True)
    with pytest.raises(AssertionError, match="Stage 2 Arm A"):
        pilot.assert_stage2_gated_lora_invariants(model)


def test_text_zero_regression_parity_passes_at_exact_zero_and_fails_on_drift() -> None:
    model = pilot.SyntheticOmniV3Model(num_layers=6, hidden_size=32, intermediate_size=48, lora_rank=8)
    probe = np.random.RandomState(7).normal(size=(5, 32)).astype(np.float32)
    base_logits = model(probe, images=None, audio=None)

    # Simulate aggressive LoRA training updates on lora_B matrices
    pilot.configure_stage2_gated_lora_params(model)
    for name, param in model.named_parameters():
        if name.endswith(".lora_B"):
            param.data[:] = 3.14159

    # Text-only forward (`images=None, audio=None`) must remain exact 0.000000 diff!
    ok = pilot.verify_text_zero_regression_parity(
        model, base_logits, text_inputs=probe, max_abs_tol=1e-6, raise_on_fail=True
    )
    assert ok["passed"] is True
    assert ok["exact_zero"] is True
    assert ok["max_abs_logit_diff"] == 0.0

    # Multimodal forward DOES reflect the LoRA update (confirming LoRA is non-trivial)
    mm_logits = model(probe, images=np.zeros((1, 4)), audio=None)
    assert float(np.max(np.abs(mm_logits - base_logits))) > 1.0

    # Negative test: simulate leakage into text-only path -> gate MUST fail
    model.simulate_text_leak_scale = 1e-4
    bad = pilot.verify_text_zero_regression_parity(
        model, base_logits, text_inputs=probe, max_abs_tol=1e-6, raise_on_fail=False
    )
    assert bad["passed"] is False
    assert bad["exact_zero"] is False
    assert bad["max_abs_logit_diff"] > 1e-6

    with pytest.raises(AssertionError, match="parity gate FAILED"):
        pilot.verify_text_zero_regression_parity(
            model, base_logits, text_inputs=probe, max_abs_tol=1e-6, raise_on_fail=True
        )


# ---------------------------------------------------------------------------
# 4. Stage 2 — Arm B (`full_unfreeze`) LLRD & Replay-Only LwF KL Anchor
# ---------------------------------------------------------------------------


def test_stage2_full_unfreeze_layer_cutoff_and_llrd_param_groups() -> None:
    model = pilot.SyntheticOmniV3Model(
        num_layers=12, hidden_size=32, intermediate_size=48, include_lora=False
    )
    summary = pilot.configure_stage2_full_unfreeze_params(
        model,
        freeze_below_layer=4,
        backbone_lr=2.0e-5,
        head_lr=4.0e-5,
        projector_lr=8.0e-5,
        llrd=0.85,
        weight_decay=0.01,
        freeze_embeddings=True,
    )

    assert summary["stage"] == "stage2_full_unfreeze"
    assert summary["frozen_layers"] == [0, 1, 2, 3]
    assert summary["unfrozen_layers"] == list(range(4, 12))
    assert summary["encoder_trainable"] == 0
    assert model._params["backbone.embed_tokens.weight"].requires_grad is False
    assert model._params["backbone.layers.3.self_attn.q_proj.weight"].requires_grad is False
    assert model._params["backbone.layers.4.self_attn.q_proj.weight"].requires_grad is True
    assert model._params["backbone.layers.11.mlp.down_proj.weight"].requires_grad is True
    assert model._params["joint_head.lin_readout.weight"].requires_grad is True
    assert model._params["vision_projector.proj_in.weight"].requires_grad is True

    # Verify LLRD monotonic decay: top layer (11) has highest backbone LR, layer 4 has lowest
    lr_by_group = {g["name"]: g["lr"] for g in summary["group_summaries"] if g["weight_decay"] > 0}
    assert lr_by_group["backbone_layer_11"] == pytest.approx(2.0e-5)
    assert lr_by_group["backbone_layer_10"] == pytest.approx(2.0e-5 * 0.85)
    assert lr_by_group["backbone_layer_04"] == pytest.approx(2.0e-5 * (0.85 ** 7))
    assert lr_by_group["joint_head"] == pytest.approx(4.0e-5)
    assert lr_by_group["projectors_and_box"] == pytest.approx(8.0e-5)

    # Verify no-decay group exists for bias / norm / boundary embeds
    no_decay_groups = [g for g in summary["group_summaries"] if g["weight_decay"] == 0.0]
    assert len(no_decay_groups) >= 2


def test_replay_only_lwf_loss_strictly_zero_on_multimodal_rows() -> None:
    anchor = np.array(
        [
            [2.0, 0.5, -1.0, 0.0],  # multimodal row 0
            [-0.5, 1.8, 0.2, -0.3],  # text replay row 1
            [1.0, -1.0, 0.5, 0.1],  # multimodal row 2
            [0.3, 0.4, 2.2, -0.8],  # text replay row 3
        ],
        dtype=np.float64,
    )

    # Case 1: All multimodal rows -> strictly 0.0 even with massive logit divergence
    student_wild = anchor.copy()
    student_wild += np.array([[50.0, -50.0, 10.0, -5.0]] * 4)
    loss_all_mm = pilot.compute_replay_only_lwf_loss(
        student_wild,
        anchor,
        is_text_replay=[False, False, False, False],
        tau=2.0,
        beta=0.8,
    )
    assert loss_all_mm == 0.0

    # Case 2: Mixed batch — perturb ONLY multimodal rows -> loss stays exactly 0.0
    student_mm_only_drift = anchor.copy()
    student_mm_only_drift[0] += np.array([15.0, -12.0, 8.0, -4.0])
    student_mm_only_drift[2] += np.array([-9.0, 11.0, -7.0, 6.0])
    loss_mm_drift = pilot.compute_replay_only_lwf_loss(
        student_mm_only_drift,
        anchor,
        is_text_replay=[False, True, False, True],
        tau=2.0,
        beta=0.8,
    )
    assert loss_mm_drift == pytest.approx(0.0, abs=1e-12)

    # Case 3: Perturb text replay rows -> positive KL loss, invariant to multimodal row perturbations!
    student_a = anchor.copy()
    student_a[1] += np.array([1.2, -1.5, 0.4, 0.0])
    student_a[3] += np.array([-0.8, 0.7, -1.4, 1.1])
    loss_a = pilot.compute_replay_only_lwf_loss(
        student_a, anchor, is_text_replay=[False, True, False, True], tau=2.0, beta=0.8
    )
    assert loss_a > 0.0

    student_b = student_a.copy()
    student_b[0] += np.array([99.0, -99.0, 42.0, -42.0])
    student_b[2] -= np.array([33.0, 22.0, -11.0, 5.0])
    loss_b = pilot.compute_replay_only_lwf_loss(
        student_b, anchor, is_text_replay=[False, True, False, True], tau=2.0, beta=0.8
    )
    assert loss_b == pytest.approx(loss_a, rel=1e-12, abs=1e-12)

    # Case 4: opt_mask masks out padded options
    opt_mask = np.array(
        [
            [True, True, False, False],
            [True, True, False, False],
            [True, True, True, True],
            [True, True, True, False],
        ]
    )
    student_pad_drift = anchor.copy()
    student_pad_drift[1, 2:] = 999.0  # masked out options on replay row 1
    student_pad_drift[3, 3] = -999.0  # masked out option on replay row 3
    loss_masked = pilot.compute_replay_only_lwf_loss(
        student_pad_drift,
        anchor,
        is_text_replay=[False, True, False, True],
        opt_mask=opt_mask,
        tau=2.0,
        beta=0.8,
    )
    assert loss_masked == pytest.approx(0.0, abs=1e-12)


# ---------------------------------------------------------------------------
# 5. Multi-Stream Deterministic Mixing & Synthetic Box Disjointness
# ---------------------------------------------------------------------------


def test_multistream_schedule_enforces_40pct_text_replay_for_arm_b_and_0pct_for_arm_a() -> None:
    sched_b1 = pilot.build_multistream_schedule(
        600, arm="full_unfreeze", text_replay_frac=0.40, seed=20261201
    )
    sched_b2 = pilot.build_multistream_schedule(
        600, arm="full_unfreeze", text_replay_frac=0.40, seed=20261201
    )
    assert sched_b1["schedule"] == sched_b2["schedule"]
    assert len(sched_b1["schedule"]) == 600
    assert sched_b1["stream_counts"]["text_replay"] == 240  # exact 40.0%
    assert sum(sched_b1["stream_counts"].values()) == 600
    assert sum(sched_b1["is_text_replay_flags"]) == 240
    for mm_stream in ("vision", "audio", "av", "multi_image_box"):
        assert sched_b1["stream_counts"][mm_stream] > 0

    # Different seed changes permutation while keeping exact quotas
    sched_b_diff = pilot.build_multistream_schedule(
        600, arm="full_unfreeze", text_replay_frac=0.40, seed=999
    )
    assert sched_b_diff["stream_counts"] == sched_b1["stream_counts"]
    assert sched_b_diff["schedule"] != sched_b1["schedule"]

    # Arm A (`gated_lora`) and `stage1_only` strictly enforce 0% text replay
    for arm in ("gated_lora", "stage1_only"):
        sched = pilot.build_multistream_schedule(
            600, arm=arm, text_replay_frac=0.40, seed=20261201
        )
        assert sched["effective_text_replay_frac"] == 0.0
        assert sched["stream_counts"]["text_replay"] == 0
        assert not any(sched["is_text_replay_flags"])
        assert sum(sched["stream_counts"].values()) == 600


def test_synthetic_multi_image_box_sampler_and_sealed_disjointness(tmp_path: Path) -> None:
    sealed_manifest = tmp_path / "manifest_sealed_v1.jsonl"
    sealed_manifest.write_text(
        json.dumps(
            {
                "case_id": "mib_sealed_v1_0000",
                "scene_path": "/bucket/eval_harness/multi_image_box_sealed_v1/images/mib_sealed_v1_0000_scene.png",
                "exemplar_path": "/bucket/eval_harness/multi_image_box_sealed_v1/images/mib_sealed_v1_0000_ref.png",
                "split": "sealed_v1",
            }
        )
        + "\n",
        encoding="utf-8",
    )

    s1 = pilot.generate_synthetic_multi_image_box_samples(
        40, seed=20261201, absent_frac=0.25, sealed_manifest=sealed_manifest
    )
    s2 = pilot.generate_synthetic_multi_image_box_samples(
        40, seed=20261201, absent_frac=0.25, sealed_manifest=sealed_manifest
    )
    assert s1 == s2
    assert len(s1) == 40
    assert sum(1 for r in s1 if not r["present"]) == 10
    assert sum(1 for r in s1 if r["present"]) == 30
    for row in s1:
        if row["present"]:
            x1, y1, x2, y2 = row["gt_box"]
            assert 0.0 <= x1 < x2 <= 1.0
            assert 0.0 <= y1 < y2 <= 1.0
        else:
            assert row["gt_box"] is None

    # Disjointness guard MUST raise if a sealed case_id or image path slips in
    leaked = [
        {
            "case_id": "mib_sealed_v1_0000",
            "split": "sealed_v1",
            "scene_path": "/bucket/eval_harness/multi_image_box_sealed_v1/images/mib_sealed_v1_0000_scene.png",
            "exemplar_path": "/bucket/eval_harness/multi_image_box_sealed_v1/images/mib_sealed_v1_0000_ref.png",
        }
    ]
    exclusions = pilot.load_sealed_box_exclusions(sealed_manifest)
    with pytest.raises(AssertionError, match="overlaps multi_image_box_sealed_v1"):
        pilot.verify_disjoint_from_sealed_box_eval(
            leaked,
            sealed_case_ids=exclusions["case_ids"],
            sealed_image_paths=exclusions["image_paths"],
        )


# ---------------------------------------------------------------------------
# 6. Local ext4 Sync Plan & Spark GB10 Triton Guard
# ---------------------------------------------------------------------------


def test_local_ext4_sync_plan_commands_and_nfs_guard() -> None:
    cfg_a = pilot.OmniV3PilotConfig(arm="gated_lora", local_cache_dir="/tmp/omniv3_local")
    plan_a = pilot.build_local_ext4_sync_plan(cfg_a)
    assert plan_a["nfs_bypass_verified"] is True
    assert plan_a["local_cache_dir"] == "/tmp/omniv3_local"
    assert all(cmd.startswith("hf buckets cp ") for cmd in plan_a["stage_in_commands"])
    assert any("release_v114_staged" in cmd for cmd in plan_a["stage_in_commands"])
    assert any("stage_omni_v21_bf16" in cmd for cmd in plan_a["stage_in_commands"])
    assert not any("stage3_ready" in cmd for cmd in plan_a["stage_in_commands"])
    assert plan_a["sync_out_command"].startswith("hf buckets sync /tmp/omniv3_local/out_gated_lora ")
    assert plan_a["sync_out_command"].endswith("/research/omni_v3_spark_pilot_gated_lora")

    cfg_b = pilot.OmniV3PilotConfig(arm="full_unfreeze", local_cache_dir="/tmp/omniv3_local")
    plan_b = pilot.build_local_ext4_sync_plan(cfg_b)
    assert any("stage3_ready" in cmd for cmd in plan_b["stage_in_commands"])
    assert any("replay_combined_40000.parquet" in cmd for cmd in plan_b["stage_in_commands"])
    assert plan_b["sync_out_command"].endswith("/research/omni_v3_spark_pilot_full_unfreeze")

    # Rejects putting local cache inside ~/bucket (NFS stall prevention)
    bad_cfg = pilot.OmniV3PilotConfig(
        arm="gated_lora", local_cache_dir=str(Path.home() / "bucket" / "bad_cache")
    )
    with pytest.raises(ValueError, match="local ext4 disk"):
        pilot.build_local_ext4_sync_plan(bad_cfg)


def test_spark_triton_guard_sets_env_and_deregisters_triton() -> None:
    calls: list[Any] = []

    def fake_deregister(backends: list[str]) -> None:
        calls.append(backends)

    preflight = pilot.apply_spark_triton_guard(
        deregister_fn=fake_deregister, disable_flex_attn=False
    )
    assert preflight["torch_disable_native_jit"] == "1"
    assert preflight["attn_implementation"] == "sdpa"
    assert preflight["deregistered_backends"] == ["triton"]
    assert preflight["deregister_status"] == "deregistered_via_hook"
    assert calls == [["triton"]]


# ---------------------------------------------------------------------------
# 7. End-to-End Dry-Run CLI & Structured Receipt Schema
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("arm", ["gated_lora", "full_unfreeze", "stage1_only"])
def test_dry_run_cli_and_receipt_output(tmp_path: Path, arm: str) -> None:
    out_dir = tmp_path / f"pilot_{arm}"
    cmd = [
        sys.executable,
        str(_SCRIPTS_DIR / "train_omni_v3_pilot.py"),
        "--arm",
        arm,
        "--out-dir",
        str(out_dir),
        "--stage1-steps",
        "20",
        "--stage2-steps",
        "50",
        "--max-image-tokens",
        "64",
        "--dry-run",
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"stderr={proc.stderr}\nstdout={proc.stdout}"
    assert f"arm={arm}" in proc.stdout
    assert "TORCH_DISABLE_NATIVE_JIT=1" in proc.stdout
    assert "attn=sdpa" in proc.stdout

    rep_path = out_dir / "omni_v3_pilot_report.json"
    assert rep_path.is_file()
    report = json.loads(rep_path.read_text(encoding="utf-8"))

    # Required receipt keys from charter
    for key in (
        "arm",
        "stage1_stats",
        "stage2_stats",
        "trainable_param_counts",
        "text_zero_diff_check",
        "stream_counts",
        "checkpoint_paths",
    ):
        assert key in report, f"Missing required receipt key: {key}"

    assert report["arm"] == arm
    assert report["stage1_stats"]["backbone_base_trainable"] == 0
    assert report["stage1_stats"]["joint_head_base_trainable"] == 0
    assert report["text_zero_diff_check"]["passed"] is True
    assert report["text_zero_diff_check"]["max_abs_logit_diff"] == 0.0

    if arm == "full_unfreeze":
        assert report["stream_counts"]["stage2"]["text_replay"] == 20  # 40% of 50
        assert report["stage2_stats"]["skipped"] is False
    elif arm == "gated_lora":
        assert report["stream_counts"]["stage2"]["text_replay"] == 0
        assert report["stage2_stats"]["backbone_base_trainable"] == 0
        assert report["stage2_stats"]["lora_trainable"] > 0
    else:
        assert report["stage2_stats"]["skipped"] is True
        assert sum(report["stream_counts"]["stage2"].values()) == 0


def test_run_pilot_with_custom_step_executor_end_to_end(tmp_path: Path) -> None:
    executed_stages: list[tuple[str, int]] = []

    def fake_executor(
        stage: str, model: Any, schedule: list[str], cfg: pilot.OmniV3PilotConfig
    ) -> dict[str, Any]:
        executed_stages.append((stage, len(schedule)))
        if stage == "stage2":
            # Simulate updating LoRA B weights during Stage 2 Arm A
            for name, param in model.named_parameters():
                if name.endswith(".lora_B") and param.requires_grad:
                    param.data[:] = 0.25
        return {"steps_completed": len(schedule), "final_loss": 0.42, "lwf_loss": 0.0}

    cfg = pilot.OmniV3PilotConfig(
        arm="gated_lora",
        out_dir=str(tmp_path / "live_mock"),
        stage1_steps=12,
        stage2_steps=24,
        dry_run=False,
    )
    report = pilot.run_pilot(
        cfg,
        model_factory=lambda c: pilot.SyntheticOmniV3Model(
            num_layers=6, hidden_size=24, intermediate_size=32, lora_rank=4, seed=c.seed
        ),
        step_executor=fake_executor,
        write_report=True,
    )

    assert executed_stages == [("stage1", 12), ("stage2", 24)]
    assert report["stage1_stats"]["final_loss"] == 0.42
    assert report["stage2_stats"]["final_loss"] == 0.42
    assert report["text_zero_diff_check"]["passed"] is True
    assert report["text_zero_diff_check"]["exact_zero"] is True
    assert Path(report["checkpoint_paths"]["report_path"]).is_file()
