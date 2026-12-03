"""Unit & synthetic integration tests for HerbEmbeddingGemma2 and Vast trainer/eval."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(_ROOT / "src"), str(_ROOT / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from testforge.eval.eg2_omni_eval import (  # noqa: E402
    eval_eg2_latency_ms,
    eval_eg2_needle_32k,
    eval_eg2_vision_real_blank_swapped,
)
from testforge.modeling.herb_embeddinggemma2 import (  # noqa: E402
    HerbEmbeddingGemma2,
    HerbEmbeddingGemma2Config,
    build_eg2_param_groups,
    configure_trainable_arm,
    extract_image_grid_shapes,
    format_eg2_prompt,
    prepare_eg2_box_input,
    prepare_eg2_decision_batch,
    save_eg2_checkpoint,
)
from testforge.training.losses import audit_zero_wd_names  # noqa: E402
from train_embeddinggemma2_omni import (  # noqa: E402
    ARMS,
    _SyntheticMultimodalProcessor,
    _build_tiny_eg2_config,
    run_synthetic_smoke,
    verify_pack_firewalls,
)


def _has_eg2_transformers() -> bool:
    try:
        from transformers.models.embedding_gemma2.modeling_embedding_gemma2 import EmbeddingGemma2Model  # noqa: F401

        return True
    except ImportError:
        return False


def test_prompt_truncation_and_span_alignment() -> None:
    hf_cfg = _build_tiny_eg2_config() if _has_eg2_transformers() else None
    if hf_cfg is None:
        pytest.skip("transformers without embedding_gemma2 module in this venv")
    proc = _SyntheticMultimodalProcessor(hf_cfg)
    img = Image.new("RGB", (64, 64), (100, 120, 140))

    long_state = "noise entry " * 200 + " <image>"
    batch = prepare_eg2_decision_batch(
        proc,
        [
            {
                "state": long_state,
                "question": "Which option wins?",
                "options": {"B": "Second choice", "A": "First choice"},
                "kind": "choice",
                "images": [img],
            },
            {
                "state": {"invoice": "paid"},
                "question": "Is settled?",
                "options": {"false": "No", "true": "Yes"},
                "kind": "noul",
                "images": [img],
            },
        ],
        max_seq_len=96,
    )
    assert batch["opt_keys"][0] == ["A", "B"]
    assert batch["opt_keys"][1] == ["false", "true"]
    assert batch["model_inputs"]["input_ids"].shape[1] <= 96
    for bi in range(2):
        qs, qe = batch["question_spans"][bi]
        assert 0 <= qs < qe <= batch["model_inputs"]["input_ids"].shape[1]
        for os_, oe_ in batch["option_spans"][bi]:
            assert 0 <= os_ < oe_ <= batch["model_inputs"]["input_ids"].shape[1]
        # Verify inline image block was NOT truncated away
        assert (batch["model_inputs"]["input_ids"][bi] == proc.boi_token_id).sum().item() == 1

    box_in = prepare_eg2_box_input(proc, scene_image=img, exemplar_image=img, instructions="Find red square")
    assert box_in["scene_image_idx"] == 0
    assert box_in["ref_image_indices"] == (1,)
    assert (box_in["model_inputs"]["input_ids"][0] == proc.boi_token_id).sum().item() == 2
    grids = extract_image_grid_shapes(box_in["model_inputs"]["image_position_ids"], pooling_kernel_size=3)
    assert [(g[0], g[1], g[2], g[3]) for g in grids] == [(6, 6, 2, 2), (6, 6, 2, 2)]


@pytest.mark.parametrize("use_gc", [False, True])
def test_uniform_512d_hooks_box_and_gradient_flow(use_gc: bool) -> None:
    if not _has_eg2_transformers():
        pytest.skip("transformers without embedding_gemma2 module in this venv")
    from transformers.models.embedding_gemma2.modeling_embedding_gemma2 import EmbeddingGemma2Model

    hf_cfg = _build_tiny_eg2_config()
    backbone = EmbeddingGemma2Model(hf_cfg)
    if use_gc:
        backbone.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    proc = _SyntheticMultimodalProcessor(hf_cfg)
    cfg = HerbEmbeddingGemma2Config.from_backbone_config(
        hf_cfg,
        head_width=32,
        sab_heads=2,
        sab_ffn=64,
        box_head_dim=32,
        scalar_mix_stride=2,
    )
    assert cfg.text_hidden_size == 32 and cfg.embedding_dim == 48
    model = HerbEmbeddingGemma2(backbone, cfg)
    configure_trainable_arm(model, "full_unified")

    img = Image.new("RGB", (64, 64), (200, 30, 30))
    wav = np.zeros(800, dtype=np.float32)

    dec_batch = prepare_eg2_decision_batch(
        proc,
        [{"state": "Check <image> <audio>", "question": "Color?", "options": {"r": "Red", "b": "Blue"}, "kind": "choice", "images": [img], "audio": wav}],
    )
    dec_out = model(
        mode="decisions",
        model_inputs=dec_batch["model_inputs"],
        question_spans=dec_batch["question_spans"],
        option_spans=dec_batch["option_spans"],
        q_types=dec_batch["q_types"],
    )
    assert dec_out["logits"].shape == (1, 2)
    assert dec_out["pooled_emb"].shape == (1, 48)

    box_in = prepare_eg2_box_input(proc, scene_image=img, exemplar_image=img, instructions="Find box")
    box_out = model(
        mode="box",
        model_inputs=box_in["model_inputs"],
        scene_image_idx=box_in["scene_image_idx"],
        ref_image_indices=box_in["ref_image_indices"],
        question_span=box_in["question_span"],
    )
    box = box_out["box"]
    assert box.shape == (4,)
    assert 0.0 <= box[0] <= box[2] <= 1.0
    assert 0.0 <= box[1] <= box[3] <= 1.0

    loss = dec_out["logits"].sum() + box_out["box"].sum() + box_out["conf_logit"].sum()
    loss.backward()

    # Every layer (including hooked intermediate layer 1 and last layer 5) must receive gradients
    assert any(p.grad is not None and p.grad.abs().sum().item() > 0 for p in model.backbone.language_model.layers[0].parameters())
    assert any(p.grad is not None and p.grad.abs().sum().item() > 0 for p in model.backbone.language_model.layers[-1].parameters())
    assert any(p.grad is not None and p.grad.abs().sum().item() > 0 for p in model.backbone.vision_tower.parameters())
    assert any(p.grad is not None and p.grad.abs().sum().item() > 0 for p in model.backbone.audio_tower.parameters())
    assert any(p.grad is not None and p.grad.abs().sum().item() > 0 for p in model.head.parameters())
    assert any(p.grad is not None and p.grad.abs().sum().item() > 0 for p in model.box_head.parameters())


def test_arms_zero_wd_audit_and_save_checkpoint(tmp_path: Path) -> None:
    if not _has_eg2_transformers():
        pytest.skip("transformers without embedding_gemma2 module in this venv")
    from transformers.models.embedding_gemma2.modeling_embedding_gemma2 import EmbeddingGemma2Model

    hf_cfg = _build_tiny_eg2_config()
    cfg = HerbEmbeddingGemma2Config.from_backbone_config(hf_cfg, head_width=32, sab_heads=2, sab_ffn=64, box_head_dim=32)

    m1 = HerbEmbeddingGemma2(EmbeddingGemma2Model(hf_cfg), cfg)
    c_head = configure_trainable_arm(m1, "head_only")
    assert c_head["trainable_params"] < c_head["total_params"]
    assert not any(p.requires_grad for p in m1.backbone.parameters())
    pg1 = build_eg2_param_groups(m1)
    assert audit_zero_wd_names(pg1) == []
    d1 = save_eg2_checkpoint(m1, tmp_path / "head_only")
    assert (d1 / "herb_eg2_config.json").is_file()
    assert (d1 / "herb_eg2_heads.safetensors").is_file()
    assert not (d1 / "backbone").exists()

    c_full = configure_trainable_arm(m1, "full_unified_contrastive")
    assert c_full["trainable_params"] == c_full["total_params"]
    pg2 = build_eg2_param_groups(m1)
    assert audit_zero_wd_names(pg2) == []
    d2 = save_eg2_checkpoint(m1, tmp_path / "full_unified")
    assert (d2 / "backbone").is_dir()


def test_all_4_ablation_arms_synthetic_smoke_and_evals() -> None:
    if not _has_eg2_transformers():
        pytest.skip("transformers without embedding_gemma2 module in this venv")
    for arm in ARMS:
        res = run_synthetic_smoke(arm, steps=2)
        assert np.isfinite(res["loss_start"])
        assert np.isfinite(res["loss_end"])

    from transformers.models.embedding_gemma2.modeling_embedding_gemma2 import EmbeddingGemma2Model

    hf_cfg = _build_tiny_eg2_config()
    model = HerbEmbeddingGemma2(
        EmbeddingGemma2Model(hf_cfg),
        HerbEmbeddingGemma2Config.from_backbone_config(hf_cfg, head_width=32, sab_heads=2, sab_ffn=64, box_head_dim=32),
    )
    proc = _SyntheticMultimodalProcessor(hf_cfg)
    dev = torch.device("cpu")

    vis_eval = eval_eg2_vision_real_blank_swapped(model, proc, device=dev, batch_size=2, include_ood_hf=False)
    assert vis_eval["realworld_demo"]["n"] == 11
    assert "real_minus_swap_lift_pp" in vis_eval["realworld_demo"]
    assert vis_eval["sanity_noul"]["n"] == 32

    needle = eval_eg2_needle_32k(model, proc, device=dev, long_tokens=256)
    assert set(needle.keys()) == {"short_control", "start", "middle", "end"}

    lat = eval_eg2_latency_ms(model, proc, device=dev, seq_lengths=(128,), reps=1)
    assert "text_128" in lat and lat["text_128"]["median_ms"] >= 0.0


def test_firewall_verifier_fail_closed(tmp_path: Path) -> None:
    bad_dir = tmp_path / "bad_pack"
    bad_dir.mkdir()
    (bad_dir / "eval_firewall_receipt.json").write_text(
        json.dumps({"verdict": "NO-GO", "total_violations": 2}), encoding="utf-8"
    )
    with pytest.raises(ValueError, match="Firewall gate rejected"):
        verify_pack_firewalls([bad_dir])


def test_stage2_diagnostics_platt_sampling_wilson_and_clopper_pearson() -> None:
    from diag_eg2_stage2_ab import compute_arm2_vs_arm3_sampling_audit, fit_dev_and_transfer_to_sealed
    from diag_eg2_stage2_c import wilson_ci_95
    from diag_eg2_stage2_d import clopper_pearson_one_sided_upper

    # Clopper-Pearson exact 95% upper bounds
    assert clopper_pearson_one_sided_upper(0, 30, 0.05) == 0.09503
    assert clopper_pearson_one_sided_upper(0, 320, 0.05) <= 0.01
    assert clopper_pearson_one_sided_upper(1, 320, 0.05) > 0.01

    # Wilson 95% binomial CI
    lo, hi = wilson_ci_95(57, 60)
    assert 0.85 < lo < 0.95 < hi <= 1.0

    # Sampling audit & zero-leak dev Platt scaling
    sa = compute_arm2_vs_arm3_sampling_audit(None)
    assert sa["relative_changes_arm3_vs_arm2"]["box_weight_share_pp"] < 0.0
    dev = [
        {"present": True, "difficulty": "easy", "iou": 0.8, "point_in": True, "conf_logit": 2.0, "confidence": 0.88, "mask_max": 0.9},
        {"present": True, "difficulty": "hard_distractor", "iou": 0.7, "point_in": True, "conf_logit": 1.6, "confidence": 0.83, "mask_max": 0.85},
        {"present": False, "difficulty": "absent", "iou": 0.0, "point_in": False, "conf_logit": 0.5, "confidence": 0.62, "mask_max": 0.3},
    ]
    sealed = [
        {"present": True, "difficulty": "easy", "iou": 0.75, "point_in": True, "conf_logit": 1.8, "confidence": 0.86, "mask_max": 0.88},
        {"present": False, "difficulty": "absent", "iou": 0.0, "point_in": False, "conf_logit": 0.4, "confidence": 0.60, "mask_max": 0.3},
    ]
    tr = fit_dev_and_transfer_to_sealed(dev, sealed)
    assert tr["platt_params_fit_on_dev"]["a"] > 0.0
    assert tr["sealed_zero_leak_transfer"]["tau_dev_0fp_frozen"]["absent_fp_rate"] == 0.0


def test_her20_score_and_evidence_wire_trace() -> None:
    if not _has_eg2_transformers():
        pytest.skip("transformers without embedding_gemma2 module in this venv")
    from diag_her20_wire_trace import trace_wire_end_to_end
    from transformers.models.embedding_gemma2.modeling_embedding_gemma2 import EmbeddingGemma2Model

    hf_cfg = _build_tiny_eg2_config()
    cfg = HerbEmbeddingGemma2Config.from_backbone_config(hf_cfg, head_width=32, sab_heads=2, sab_ffn=64, box_head_dim=32)
    model = HerbEmbeddingGemma2(EmbeddingGemma2Model(hf_cfg), cfg)
    proc = _SyntheticMultimodalProcessor(hf_cfg)
    wt = trace_wire_end_to_end(model, proc, device=torch.device("cpu"), train_probe_steps=3)
    assert wt["status"] == "PASS"
    assert wt["head_probe_loss_decreased"] is True
    assert wt["rps_ordinal_distance_delta"] > 0.15
    assert wt["track1a_clef_score_preserved_order"] == ["low", "moderate", "high", "critical"]
    assert wt["eval_scorer_areas"] == ["evidence_grounding", "ordinal_scoring"]
    assert all(t["new_target_kept"] for t in wt["stage_edge_traces"])
    assert not wt["stage_edge_traces"][0]["old_target_kept"]  # proves pre-fix score={"score":"2"} silently dropped


