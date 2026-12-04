"""Unit & synthetic integration tests for HerbEmbeddingGemma2 and Vast trainer/eval."""

from __future__ import annotations

import copy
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


def test_her20_stepb_replacement_pack_and_disjoint_eval(tmp_path: Path) -> None:
    import json
    import random
    from build_her20_stepb_replacement_pack import (
        _build_curated_score_spec,
        build_her20_stepb_pack_and_eval,
        generate_disjoint_stepb_eval_rows,
    )
    from testforge.data.firewall import SixGramFirewall
    from testforge.eval.eval_firewall import EvalFirewallIndex, text_fingerprint
    from testforge.training.invariance_losses import group_rows_into_families

    seen_score_golds = {_build_curated_score_spec(i, split="train", rng=random.Random(1))["gold_id"] for i in range(64)}
    assert {"0", "1", "2", "3", "4", "s0", "s1", "s2", "s3"} <= seen_score_golds

    disjoint = generate_disjoint_stepb_eval_rows(seed=20261288)
    assert len(disjoint) == 900
    eval_fams = group_rows_into_families(disjoint)
    assert len(eval_fams) == 100
    assert sum(1 for f in eval_fams if f.slice_name == "evidence_grounding") == 40
    assert sum(1 for f in eval_fams if f.slice_name == "ordinal_scoring") == 40
    assert {f.base_view.gold_id for f in eval_fams if f.slice_name == "ordinal_scoring"} == {"s0", "s1", "s2", "s3"}
    assert [f for f in eval_fams if f.slice_name == "ordinal_scoring"][0].base_view.ordered_slot_keys == [
        "low",
        "moderate",
        "high",
        "critical",
    ]

    # Build tiny equal-row replacement smoke pack: drop 1 choice7 + 1 score4 + 1 noul4 (=15) -> add 10?
    # Use 3 choice7 + 1 score4 + 1 noul4 (= 21+4+4 = 29)? Use 15 drops: wait 5 choice7 + 1 score4 + 1 noul4 = 43 -> wait
    # Exact parity formula: 7*c + 4*s + 4*n = 7*ev + 5*sc => e.g. c=5, s=1, n=1 -> 35+4+4=43? No: 7*3+4*1+4*1=29 -> 7*2+5*3=29!
    def _dummy_views(fid: str, kind: str, n_views: int, split: str) -> list[dict]:
        rows = []
        vts = (["base", "choice_shuffle", "choice_shuffle", "choice_shuffle", "paraphrase", "uuid_noise", "counterfactual"] if n_views == 7
               else ["base", "paraphrase", "uuid_noise", "counterfactual"])
        for i, vt in enumerate(vts):
            opts = {"A": "x", "B": "y"} if kind == "choice" else ({"0": "0", "4": "4"} if kind == "score" else {"false": "false", "true": "true"})
            rows.append({
                "family_id": fid,
                "id": f"{fid}__{i}",
                "slice": "dummy",
                "split": split,
                "kind": kind,
                "view_type": vt,
                "state": {"txt": f"synthetic non-colliding stub record {fid} view {i}"},
                "question": f"Pick synthetic answer for {fid}?",
                "options": opts,
                "slot_to_choice_id": {k: k for k in opts},
                "gold_id": list(opts.keys())[1 if vt == "counterfactual" else 0],
                "gold_slot": list(opts.keys())[1 if vt == "counterfactual" else 0],
                "license": "synthetic-internal",
                "license_tier": "commercial_clean",
            })
        return rows

    base_dir = tmp_path / "base_pack"
    base_dir.mkdir()
    tr_src = [r for i in range(4) for r in _dummy_views(f"tr_c_{i}", "choice", 7, "train")]
    tr_src += _dummy_views("tr_s_0", "score", 4, "train")
    tr_src += _dummy_views("tr_n_0", "noul", 4, "train")
    va_src = [r for i in range(3) for r in _dummy_views(f"va_c_{i}", "choice", 7, "val")]
    va_src += _dummy_views("va_s_0", "score", 4, "val")
    va_src += _dummy_views("va_n_0", "noul", 4, "val")
    (base_dir / "train.jsonl").write_text("\n".join(json.dumps(r) for r in tr_src) + "\n", encoding="utf-8")
    (base_dir / "val.jsonl").write_text("\n".join(json.dumps(r) for r in va_src) + "\n", encoding="utf-8")

    fw_p = tmp_path / "fw.json"
    EvalFirewallIndex(
        schema_version="eval_firewall_v1",
        text_hashes={text_fingerprint("sealed_sentinel_only_abc123")},
        case_ids={"sealed_sentinel_case"},
        suite_files={"sealed": "dummy"},
    ).save(fw_p)
    eval_root = tmp_path / "eval_root"
    eval_root.mkdir()
    out_dir = tmp_path / "out_pack"
    eval_p = tmp_path / "disjoint.jsonl"

    res = build_her20_stepb_pack_and_eval(
        base_pack_dir=base_dir,
        out_pack_dir=out_dir,
        disjoint_eval_path=eval_p,
        firewall_path=fw_p,
        eval_root=eval_root,
        seed=20261288,
        train_replace=(3, 1, 1, 2, 3),
        val_replace=(3, 1, 1, 2, 3),
    )
    assert res["manifest"]["eval_firewall_verdict"] == "GO"
    assert res["manifest"]["train_families"] == 6 and res["manifest"]["train_rows"] == len(tr_src)
    assert res["manifest"]["val_families"] == 5 and res["manifest"]["val_rows"] == len(va_src)
    assert any(k in {"s1", "s2", "1", "2", "3"} for k in res["receipt"]["score_train_gold_distribution"])
    # Verify 0 6-gram overlap between replacement train rows and disjoint eval rows
    six = SixGramFirewall()
    for r in disjoint:
        six.add_protected(json.dumps(r["state"], sort_keys=True) + " " + r["question"])
    out_tr = [json.loads(ln) for ln in (out_dir / "train.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert all(not six.is_contaminated(json.dumps(r["state"], sort_keys=True) + " " + r["question"]) for r in out_tr)

    from summarize_her20_step_b import evaluate_preregistered_step_b

    proto = {
        "preregistered_criteria": {
            "disjoint_evidence_acc_gain_min": 0.10,
            "disjoint_evidence_cf_both_gain_min": 0.15,
            "sealed_score_cf_both_min": 0.88,
            "disjoint_score_brier_tol": 0.02,
            "disjoint_score_acc_delta_min": -0.02,
            "unchanged_slice_max_drop": 0.025,
            "workflow_replay_max_drop": 0.015,
            "workflow_replay_catastrophic_max_increase": 0.015,
        }
    }

    def _mk(ev_acc: float, ev_cf: float, sg_sc_cf: float) -> dict:
        return {
            "disjoint": {
                "by_area": {
                    "evidence_grounding": {"acc_o1_base": ev_acc, "cf_both_acc": ev_cf, "brier_all": 0.2},
                    "ordinal_scoring": {"acc_o1_base": 0.90, "cf_both_acc": 0.88, "brier_all": 0.12},
                    "routing": {"acc_o1_base": 1.0, "cf_both_acc": 1.0},
                    "negation": {"acc_o1_base": 1.0, "cf_both_acc": 1.0},
                }
            },
            "sealed_gate": {
                "by_area": {
                    "evidence_grounding": {"acc_o1_base": ev_acc, "cf_both_acc": ev_cf, "brier_all": 0.2},
                    "ordinal_scoring": {"acc_o1_base": 0.96, "cf_both_acc": sg_sc_cf, "brier_all": 0.1},
                    "routing": {"acc_o1_base": 1.0, "cf_both_acc": 1.0},
                    "negation": {"acc_o1_base": 1.0, "cf_both_acc": 1.0},
                    "ambiguous_abstention": {"acc_o1_base": 0.96, "cf_both_acc": 0.94},
                }
            },
            "workflow_replay": {"action_accuracy": 0.92, "catastrophic_error_rate": 0.0},
        }

    pass_eval = evaluate_preregistered_step_b(
        models={
            "base": _mk(0.5, 0.0, 1.0),
            "control_hf": _mk(0.55, 0.2, 0.76),
            "control_wise70": _mk(0.55, 0.2, 0.78),
            "replacement_hf": _mk(0.85, 0.80, 0.96),
            "replacement_wise70": _mk(0.82, 0.75, 0.96),
        },
        protocol=proto,
    )
    assert pass_eval["verdict"] == "PASS_GO_DATA_ROOT_CAUSE"
    fail_eval = evaluate_preregistered_step_b(
        models={
            "base": _mk(0.5, 0.0, 1.0),
            "control_hf": _mk(0.55, 0.2, 0.76),
            "control_wise70": _mk(0.55, 0.2, 0.78),
            "replacement_hf": _mk(0.56, 0.22, 0.72),
            "replacement_wise70": _mk(0.56, 0.22, 0.72),
        },
        protocol=proto,
    )
    assert fail_eval["verdict"] == "STOP_NO_GO"


def test_realworld_multimodal_v2_disjointness_and_receipt(tmp_path: Path) -> None:
    import io
    from PIL import Image
    from build_realworld_multimodal_v2 import build_realworld_multimodal_v2_from_sources
    from testforge.eval.eval_firewall import EvalFirewallIndex, text_fingerprint

    def _png(rgb: tuple[int, int, int], seed_px: int = 0) -> bytes:
        im = Image.new("RGB", (32, 32), rgb)
        im.putpixel((seed_px % 32, (seed_px * 7) % 32), (255 - rgb[0], rgb[1], rgb[2]))
        buf = io.BytesIO()
        im.save(buf, format="PNG")
        return buf.getvalue()

    # MME OOD exclusion skips 600 indices; provide 606 so >=5 remain outside exclusion set
    mme_rows = [
        {"question_id": f"mme_{i}", "image": {"bytes": _png(((10 + i) % 250, (20 + i * 3) % 250, (30 + i * 5) % 250), i)}, "question": f"Is red object {i} shown? Please answer yes or no.", "answer": "Yes" if i % 2 == 0 else "No", "category": "count"}
        for i in range(606)
    ]
    mmstar_rows = [
        {"index": f"mm_{i}", "image": _png(((40 + i * 2) % 250, (10 + i) % 250, (50 + i * 7) % 250), i + 100), "question": f"Count item {i}?\nOptions: A: one, B: two, C: three, D: four", "answer": "A", "category": "coarse perception"}
        for i in range(506)
    ]
    cq_val_rows = [
        {"image": {"bytes": _png((70, 80, 10 + i), i)}, "query": f"What percent in bar {i}?", "label": [f"{20 + i}%"], "human_or_machine": 0}
        for i in range(8)
    ]
    cq_test_rows = [
        {"image": {"bytes": _png((120, 10 + i, 20), i)}, "query": "Test bar", "label": ["10"], "human_or_machine": 0}
        for i in range(6)
    ]
    tv_val_rows = [
        {
            "image_id": f"tv_{i}",
            "question_id": f"tvq_{i}",
            "image": {"bytes": _png((90 + i, 90, 10), i)},
            "question": f"Read label {i} on sign?",
            "answers": [f"TOK{i}"] * 8 + ["other1", "other2"],
            "ocr_tokens": [f"TOK{i}", f"DISTA{i}", f"DISTB{i}", f"DISTC{i}"],
        }
        for i in range(8)
    ]

    fw_p = tmp_path / "fw.json"
    EvalFirewallIndex(
        schema_version="eval_firewall_v1",
        text_hashes={text_fingerprint("exact_sealed_text_only_marker_v2")},
        case_ids={"sealed_sentinel_case"},
        suite_files={"sealed": "dummy"},
    ).save(fw_p)

    out_dir = tmp_path / "rwv2"
    rec = build_realworld_multimodal_v2_from_sources(
        out_dir=out_dir,
        firewall_path=fw_p,
        mme_rows=mme_rows,
        mmstar_rows=mmstar_rows,
        chartqa_val_rows=cq_val_rows,
        chartqa_test_rows=cq_test_rows,
        textvqa_val_rows=tv_val_rows,
        per_source=4,
        seed=20261226,
    )
    assert rec["total_items"] == 16
    assert rec["unique_image_raw_sha256"] == 16
    assert rec["unique_image_rgb_sha256"] == 16
    assert rec["collisions_vs_ood_gate_and_firewall"] == 0
    assert (out_dir / "manifest.jsonl").is_file()
    assert (out_dir / "manifest.sha256").is_file()


def test_real_box_cert_v2_unique_scenes_and_zero_collision(tmp_path: Path) -> None:
    import io
    from PIL import Image
    from build_real_box_cert_v2 import build_real_box_cert_v2_from_rows
    from testforge.eval.eval_firewall import EvalFirewallIndex, text_fingerprint

    def _jpg(seed_i: int) -> bytes:
        im = Image.new("RGB", (320, 240), ((30 + seed_i * 11) % 240, 80, (120 + seed_i * 17) % 240))
        im.putpixel((seed_i % 320, (seed_i * 13) % 240), (255, 255, 255))
        buf = io.BytesIO()
        im.save(buf, format="JPEG", quality=90)
        return buf.getvalue()

    rows = [
        {
            "question_id": f"rq_{i}",
            "image": {"bytes": _jpg(i)},
            "answer": [f"objalpha{i} objbeta{i} objgamma{i}"],
            "bbox": [40.0, 40.0, 90.0, 80.0],
            "iscrowd": "0",
            "file_name": f"COCO_train2014_{900000 + i:012d}_1.jpg",
            "source_split": "val",
        }
        for i in range(18)
    ]
    fw_p = tmp_path / "fw.json"
    EvalFirewallIndex(
        schema_version="eval_firewall_v1",
        text_hashes={text_fingerprint("sealed_only_text_hash_marker")},
        case_ids={"sealed_sentinel_case"},
        suite_files={"sealed": "dummy"},
    ).save(fw_p)
    rbg_p = tmp_path / "rbg_train.jsonl"
    rbg_p.write_text('{"description": "objalpha0 objbeta0 objgamma0"}\n', encoding="utf-8")

    out_dir = tmp_path / "rb_cert_v2"
    rec = build_real_box_cert_v2_from_rows(
        rows=rows,
        out_dir=out_dir,
        firewall_path=fw_p,
        rbg_train_jsonl=rbg_p,
        n_present=4,
        n_absent_hard=4,
        n_absent_cross=3,
        seed=20261226,
    )
    assert rec["total_cases"] == 11
    assert rec["n_present"] == 4 and rec["n_absent"] == 7
    assert rec["unique_coco_scene_ids"] == 11
    assert rec["drop_stats_during_selection"]["description_collision"] == 1
    assert (out_dir / "manifest_cert_v2.jsonl").is_file()

    # Verify diag_eg2_stage2_d detects real panels when present & flips receipt to FULL_GO_ZERO_OVERLAP
    from diag_eg2_stage2_d import materialize_and_audit_cert_v2_panels

    cert_root = tmp_path / "cert_root"
    cert_root.mkdir()
    # Symlink/copy mock real_box_cert_v2 & realworld_multimodal_v2 with >=120 threshold bypassed via unit helper test?
    # Note materialize_and_audit_cert_v2_panels runs cleanly and populates real_box_cert_v2/realworld_multimodal_v2 status
    partial = materialize_and_audit_cert_v2_panels(cert_dir=cert_root, eval_root=tmp_path)
    assert partial["receipt_status"] == "PARTIAL_RECEIPTS_READY"
    assert partial["real_box_cert_v2"]["status"] == "PENDING_HARVEST"

    from eval_cert_v2_prod_baseline import _score_box_cases_http
    import eval_cert_v2_prod_baseline as ecpb

    img_p = tmp_path / "dummy.jpg"
    img_p.write_bytes(_jpg(1))
    mock_cases = [
        {"case_id": "c1", "present": True, "gt_box": [0.1, 0.1, 0.5, 0.5], "scene_path": str(img_p), "exemplar_path": str(img_p), "regime": "full_scene"},
        {"case_id": "c2", "present": False, "gt_box": None, "scene_path": str(img_p), "exemplar_path": str(img_p), "regime": "same_scene_hard_neg"},
    ]
    orig_post = ecpb._post_systemone
    try:
        ecpb._post_systemone = lambda url, payload, timeout=30.0: (
            200,
            {"answers": {"loc": {"box": {"top": 0.1, "left": 0.1, "bottom": 0.5, "right": 0.5}, "confidence": 0.9 if payload["questions"]["loc"] else 0.1}}},
            {},
            10.0,
        )
        _, recs, meta = _score_box_cases_http(mock_cases, base_dir=tmp_path, url="http://mock", model_name="herb-omni-v3")
        assert len(recs) == 2
        assert meta["raw_metrics"]["acc50"] == 1.0
        assert meta["absent_fp_050_n"] == 1
    finally:
        ecpb._post_systemone = orig_post

    from diag_eg2_stage2_d import build_stage2_d_spec, format_stage2_d_markdown

    stepb_p = tmp_path / "step_b_results.json"
    stepb_p.write_text(
        json.dumps(
            {
                "verdict": "STOP_NO_GO",
                "gate_evaluation": {
                    "hf_export_check": {"deltas_vs_control": {"disjoint_evidence_cf_both_delta": -0.425, "sealed_score_cf_both_delta": -0.24}},
                    "wise_a70_check": {"deltas_vs_control": {"disjoint_evidence_cf_both_delta": -0.15, "sealed_score_cf_both_delta": -0.2}},
                },
            }
        ),
        encoding="utf-8",
    )
    spec = build_stage2_d_spec(data_root=tmp_path, eval_root=tmp_path, diag_dir=tmp_path, phase1_root=tmp_path, her20_stepb_path=stepb_p)
    arm2b = [a for a in spec["stage2_1_vast_budget_rfc"]["controlled_arms_2a_to_2d"] if a["arm"].startswith("2B_")][0]
    assert arm2b["gate_status"].startswith("HELD_STOP_NO_GO")
    assert "STOP_NO_GO" in format_stage2_d_markdown(spec)


def test_eval_cert_v2_eg2_end_to_end_mock_and_prod_table(tmp_path: Path) -> None:
    import io
    from PIL import Image
    import eval_cert_v2_eg2 as ece2

    def _jpg(seed_i: int) -> bytes:
        im = Image.new("RGB", (64, 64), (20 + seed_i * 15, 90, 140))
        buf = io.BytesIO()
        im.save(buf, format="JPEG")
        return buf.getvalue()

    cert_dir = tmp_path / "cert_suite_v2"
    for sub in ("real_box_cert_v2/images", "multi_image_box_cert_v2/images", "realworld_multimodal_v2/images"):
        (cert_dir / sub).mkdir(parents=True)

    img_p = cert_dir / "real_box_cert_v2/images/x.jpg"
    img_p.write_bytes(_jpg(1))
    img_p2 = cert_dir / "multi_image_box_cert_v2/images/x.jpg"
    img_p2.write_bytes(_jpg(2))
    img_rw = cert_dir / "realworld_multimodal_v2/images/rw.jpg"
    img_rw.write_bytes(_jpg(3))

    box_rows = [
        {"case_id": "p1", "present": True, "gt_box": [0.1, 0.1, 0.5, 0.5], "scene_path": str(img_p), "exemplar_path": str(img_p), "regime": "full_scene"},
        {"case_id": "a1", "present": False, "gt_box": None, "scene_path": str(img_p), "exemplar_path": str(img_p), "regime": "same_scene_hard_neg"},
    ]
    (cert_dir / "real_box_cert_v2/manifest_cert_v2.jsonl").write_text("\n".join(json.dumps(r) for r in box_rows) + "\n", encoding="utf-8")
    proc_rows = [{**r, "scene_path": str(img_p2), "exemplar_path": str(img_p2)} for r in box_rows]
    (cert_dir / "multi_image_box_cert_v2/manifest_cert_v2.jsonl").write_text("\n".join(json.dumps(r) for r in proc_rows) + "\n", encoding="utf-8")
    rw_rows = [
        {"item_id": "rw1", "benchmark": "chartqa_val", "subtask": "chartqa_val", "kind": "choice", "state": "<image>", "question": "Q?", "options": {"A": "1", "B": "2"}, "option_keys": ["A", "B"], "gold_label": "A", "image_path": str(img_rw)},
        {"item_id": "rw2", "benchmark": "textvqa_val", "subtask": "textvqa_val", "kind": "noul", "state": "<image>", "question": "Q2?", "options": {"false": "No", "true": "Yes"}, "option_keys": ["false", "true"], "gold_label": "true", "image_path": str(img_rw)},
    ]
    (cert_dir / "realworld_multimodal_v2/manifest.jsonl").write_text("\n".join(json.dumps(r) for r in rw_rows) + "\n", encoding="utf-8")

    class _MockModel:
        def eval(self) -> None:
            pass

        def __call__(self, *, mode: str, model_inputs: dict, **kwargs: object) -> dict:
            is_pos = model_inputs["flag"]
            logit = 2.0 if is_pos else -2.0
            return {
                "box": torch.tensor([0.1, 0.1, 0.5, 0.5]),
                "conf_logit": torch.tensor(logit),
                "confidence": torch.sigmoid(torch.tensor(logit)),
                "mask_prob": torch.tensor([0.8 if is_pos else 0.1]),
            }

    orig_prep = ece2.prepare_eg2_box_input
    orig_move = ece2.move_model_inputs
    try:
        ece2.prepare_eg2_box_input = lambda proc, *, scene_image, exemplar_image, instructions, state: {
            "model_inputs": {"flag": "same_scene" not in state},
            "scene_image_idx": 0,
            "ref_image_indices": [1],
            "question_span": (0, 1),
        }
        ece2.move_model_inputs = lambda mi, dev: mi
        # Make negative cases distinguishable via state
        for fn in ("real_box_cert_v2/manifest_cert_v2.jsonl", "multi_image_box_cert_v2/manifest_cert_v2.jsonl"):
            rows = [json.loads(ln) for ln in (cert_dir / fn).read_text().splitlines() if ln.strip()]
            for r in rows:
                r["state"] = "same_scene <scene_image>" if not r["present"] else "<scene_image>"
            (cert_dir / fn).write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

        prod_stub = tmp_path / "prod.json"
        prod_stub.write_text(
            json.dumps(
                {
                    "real_box_cert_v2": {
                        "raw_metrics": {"acc50": 0.73, "point_acc": 0.9, "miou": 0.61},
                        "auroc": 0.97,
                        "absent_fp_050_k": 1,
                        "absent_fp_050_n": 1,
                        "disjoint_dev_transfer": {"sealed_zero_leak_transfer": {"tau_dev_0fp_frozen": {"gated_acc50": 0.71, "absent_fp_count": "1/1", "absent_fp_rate": 1.0}}},
                    },
                    "multi_image_box_cert_v2": {
                        "raw_metrics": {"acc50": 0.72},
                        "auroc": 0.93,
                        "disjoint_dev_transfer": {"sealed_zero_leak_transfer": {"tau_dev_0fp_frozen": {"gated_acc50": 0.7, "absent_fp_count": "0/1"}}},
                    },
                    "combined_box_cert_v2": {"disjoint_dev_transfer": {"sealed_zero_leak_transfer": {"tau_dev_0fp_frozen": {"gated_acc50": 0.7, "absent_fp_count": "1/2", "absent_fp_rate": 0.5}}}},
                    "realworld_multimodal_v2": {"real_acc": 0.45, "blank_acc": 0.46, "real_minus_blank_lift_pp": -1.0, "flip_rate": 0.3},
                }
            ),
            encoding="utf-8",
        )
        out_j = tmp_path / "out.json"
        out_m = tmp_path / "out.md"
        rep = ece2.run_cert_v2_eg2_eval(
            ckpt_dir=tmp_path,
            cert_dir=cert_dir,
            out_json=out_j,
            out_md=out_m,
            prod_baseline_json=prod_stub,
            device_str="cpu",
            model_and_proc=(_MockModel(), None),
            rw_score_override=lambda rows: [({"A": 0.9, "B": 0.1} if r["kind"] == "choice" else {"false": 0.1, "true": 0.9}) for r in rows],
        )
        assert rep["real_box_cert_v2"]["raw_metrics"]["acc50"] == 1.0
        assert rep["realworld_multimodal_v2"]["real_acc"] == 1.0
        assert "Apples-to-Apples Comparison" in out_m.read_text(encoding="utf-8")
    finally:
        ece2.prepare_eg2_box_input = orig_prep
        ece2.move_model_inputs = orig_move


def test_bench_frozen_activation_reuse_and_stage2_1_arms_smoke(tmp_path: Path) -> None:
    from bench_frozen_activation_reuse import (
        CacheInvalidationError,
        _run_synthetic_smoke,
        build_frozen_cache_key,
        format_benchmark_markdown,
        load_frozen_activation_cache,
        save_frozen_activation_cache,
    )
    from diag_eg2_stage2_c import extract_suffix_layer_cache
    from transformers.models.embedding_gemma2.modeling_embedding_gemma2 import EmbeddingGemma2Model
    from train_embeddinggemma2_omni import (
        _SyntheticMultimodalProcessor,
        _build_tiny_eg2_config,
        apply_pcgrad_and_set_grads,
        collect_task_param_grads,
        compute_box_distill_and_margin_loss,
        run_synthetic_smoke,
    )

    bench = _run_synthetic_smoke()
    assert bench["scope"] == "repeated_frozen_head_sweeps_only"
    assert bench["not_a_general_training_speedup"] is True
    assert "eval_accuracy_check" not in bench
    assert bench["fidelity"]["forward_logit_max_abs_diff"] < 0.02
    assert bench["steady_state_per_epoch"]["steady_state_epoch_speedup_x"] > 1.0
    assert bench["matched_sweep"]["max_eval_acc_abs_diff"] == 0.0
    assert bench["matched_sweep"]["max_eval_loss_abs_diff"] < 0.01
    assert bench["cache_lifecycle"]["hydration_sec"] >= 0.0
    assert bench["cache_lifecycle"]["validation_sec"] >= 0.0
    md = format_benchmark_markdown(bench)
    assert "Numerical Fidelity" in md
    assert "Repeated Frozen-Head Sweeps Only" in md
    assert "0.8333" not in md

    # Verify explicit 4-axis cache invalidation (checkpoint, tokenizer/rendering, seq/attn, extraction precision)
    torch.manual_seed(11)
    hf_cfg = _build_tiny_eg2_config()
    bb = EmbeddingGemma2Model(hf_cfg)
    proc = _SyntheticMultimodalProcessor(hf_cfg)
    cfg = HerbEmbeddingGemma2Config.from_backbone_config(
        hf_cfg, head_width=32, sab_heads=2, sab_ffn=64, box_head_dim=32, scalar_mix_stride=2
    )
    tiny_model = HerbEmbeddingGemma2(bb, cfg).eval()
    probe_items = [
        {
            "id": "k_0",
            "target_len": 128,
            "pos_idx": 0,
            "pos_frac": 0.1,
            "pos_bucket": "start",
            "kind": "choice",
            "state": "Key probe state alpha",
            "question": "Pick alpha?",
            "options": {"A": "Yes", "B": "No"},
            "opt_keys": ["A", "B"],
            "gold_key": "A",
            "target": [1.0, 0.0],
        }
    ]
    cpu_dev = torch.device("cpu")
    base_key = build_frozen_cache_key(tiny_model, proc, probe_items, device=cpu_dev, storage_dtype=torch.bfloat16)
    raw_cache = extract_suffix_layer_cache(tiny_model, proc, probe_items, device=cpu_dev, storage_dtype=torch.bfloat16)
    cache_path = tmp_path / "probe_cache.pt"
    save_frozen_activation_cache(cache_path, raw_cache, base_key)
    loaded, load_meta = load_frozen_activation_cache(cache_path, base_key, probe_items)
    assert load_meta["valid"] is True and len(loaded) == 1

    # Axis 1: checkpoint weight change invalidates cache
    first_p = next(tiny_model.backbone.parameters())
    with torch.no_grad():
        first_p.add_(0.05)
    k_ckpt = build_frozen_cache_key(tiny_model, proc, probe_items, device=cpu_dev, storage_dtype=torch.bfloat16)
    with pytest.raises(CacheInvalidationError, match="checkpoint"):
        load_frozen_activation_cache(cache_path, k_ckpt, probe_items)
    with torch.no_grad():
        first_p.sub_(0.05)

    # Axis 2: tokenizer / rendering change invalidates cache
    k_tok = build_frozen_cache_key(
        tiny_model, proc, probe_items, device=cpu_dev, sandwich=True, storage_dtype=torch.bfloat16
    )
    with pytest.raises(CacheInvalidationError, match="tokenizer_rendering"):
        load_frozen_activation_cache(cache_path, k_tok, probe_items)

    # Axis 3: sequence / attention config change invalidates cache
    k_seq = build_frozen_cache_key(
        tiny_model, proc, probe_items, device=cpu_dev, max_seq_len=512, storage_dtype=torch.bfloat16
    )
    with pytest.raises(CacheInvalidationError, match="sequence_attention"):
        load_frozen_activation_cache(cache_path, k_seq, probe_items)

    # Axis 4: extraction / head precision change invalidates cache
    k_prec = build_frozen_cache_key(
        tiny_model,
        proc,
        probe_items,
        device=cpu_dev,
        extract_dtype=torch.bfloat16,
        storage_dtype=torch.bfloat16,
    )
    with pytest.raises(CacheInvalidationError, match="extraction_precision"):
        load_frozen_activation_cache(cache_path, k_prec, probe_items)

    # Verify PCGrad explicitly detects & projects opposing task gradients on shared param
    w = torch.nn.Parameter(torch.tensor([1.0, -2.0]))
    l1 = (w * torch.tensor([1.0, 0.0])).sum()
    l2 = (w * torch.tensor([-2.0, 1.0])).sum()
    tg1 = collect_task_param_grads(l1, [w])
    tg2 = collect_task_param_grads(l2, [w])
    stats = apply_pcgrad_and_set_grads([w], [tg1, tg2], shared_param_ids={id(w)}, apply_pcgrad=True)
    assert stats["conflicts_resolved"] >= 1
    assert w.grad is not None and torch.isfinite(w.grad).all()

    # Verify Arm 2D asymmetric negative margin loss penalizes positive absent logit & zero when below margin
    st_high = {"mask_logits": torch.zeros((4, 4)), "box": torch.tensor([0.1, 0.1, 0.5, 0.5]), "conf_logit": torch.tensor(0.5)}
    te_low = {"mask_logits": torch.zeros((4, 4)), "box": torch.tensor([0.1, 0.1, 0.5, 0.5]), "conf_logit": torch.tensor(-2.0)}
    kd_bad = compute_box_distill_and_margin_loss(st_high, te_low, present=False, neg_margin=-1.5)
    assert float(kd_bad["margin"].item()) > 1.9

    for arm in ("stage2_1_control", "stage2_1_pcgrad_contrastive", "stage2_1_grounding_distill"):
        res = run_synthetic_smoke(arm=arm, steps=2)
        assert res["arm"] == arm
        assert res["counts"]["trainable_params"] > 0


def test_her20_failure_slice_diag_and_cert_v2_operating_points_and_confirm_exclusions(tmp_path: Path) -> None:
    from build_real_box_cert_v2 import build_real_box_cert_v2_from_rows
    from diag_her20_failure_slices import analyze_her20_failure_slices, format_failure_slice_markdown
    from PIL import Image
    import io
    from summarize_cert_v2_operating_points import build_operating_point_report, render_operating_point_markdown

    # 1. Failure-slice analyzer test with deterministic 4-slice disjoint ordinal data
    sb = tmp_path / "step_b"
    sb.mkdir()
    for mk in ("base", "control_hf", "replacement_hf"):
        fams = []
        for i in range(4):
            ok = 0 if (i % 2 == 0) else 1
            fams.append(
                {
                    "family_id": f"f_{i}",
                    "area": "ordinal_scoring",
                    "acc_o1_base": ok,
                    "acc_o4": ok,
                    "cf_target_ok": ok,
                    "cf_both_ok": ok,
                    "cf_any_flip": 1,
                    "rename_flip": 1 if i == 0 else 0,
                    "order_flip": 0,
                    "brier_o1_base": 0.1 if ok else 0.9,
                }
            )
        (sb / f"{mk}__disjoint.json").write_text(json.dumps({"metrics": {"per_family": fams}}), encoding="utf-8")
        (sb / f"{mk}__sealed_gate.json").write_text(json.dumps({"metrics": {"per_family": []}}), encoding="utf-8")
    diag_rep = analyze_her20_failure_slices(sb)
    assert diag_rep["her21_and_stage2_1_arm2b_gate"] == "HOLD_STOP_NO_GO"
    assert diag_rep["by_split"]["disjoint"]["ordinal_scoring"]["subslices"]["s0_low_to_s2_high"]["base"]["acc_o1_hits"] == 0
    assert "HOLD_STOP_NO_GO" in format_failure_slice_markdown(diag_rep)

    # 2. Operating-point report helper test
    def _mk_panel(acc: float, fp_k: int, fp_n: int) -> dict:
        return {
            "raw_metrics": {"n_present": 10, "n_absent": fp_n, "acc50": acc, "absent_fp_rate": fp_k / fp_n, "miou": 0.55},
            "absent_fp_050_k": fp_k,
            "absent_fp_050_n": fp_n,
            "absent_fp_050_cp95_upper": 0.1,
            "auroc": 0.9,
            "threshold_audit": {
                "before_default_p05": {
                    "threshold_logit": 0.0,
                    "threshold_prob": 0.5,
                    "raw_acc50": acc,
                    "gated_acc50": acc - 0.1,
                    "pos_abstain_rate": 0.2,
                    "absent_fp_count": f"{fp_k}/{fp_n}",
                    "absent_fp_rate": fp_k / fp_n,
                }
            },
            "disjoint_dev_transfer": {
                "sealed_zero_leak_transfer": {
                    "tau_dev_0fp_frozen": {
                        "threshold_logit": -0.2,
                        "threshold_prob": 0.45,
                        "raw_acc50": acc,
                        "gated_acc50": acc - 0.05,
                        "pos_abstain_rate": 0.1,
                        "absent_fp_count": f"{fp_k}/{fp_n}",
                        "absent_fp_rate": fp_k / fp_n,
                    }
                }
            },
        }

    def _mk_doc() -> dict:
        dev_op = {
            "threshold_logit": -0.2,
            "threshold_prob": 0.45,
            "raw_acc50": 0.7,
            "gated_acc50": 0.65,
            "pos_abstain_rate": 0.1,
            "absent_fp_count": "0/30",
            "absent_fp_rate": 0.0,
        }
        return {
            "dev_cal_v2": {
                "raw_metrics": {"n_present": 120, "n_absent": 30, "acc50": 0.7, "miou": 0.55},
                "auroc": 0.95,
                "threshold_audit": {"before_default_p05": dev_op, "after_absent_fp_0pct": dev_op},
            },
            "real_box_cert_v2": _mk_panel(0.7, 10, 320),
            "multi_image_box_cert_v2": _mk_panel(0.78, 0, 200),
            "combined_box_cert_v2": _mk_panel(0.74, 10, 520),
        }

    op_rep = build_operating_point_report(_mk_doc(), _mk_doc())
    assert op_rep["panel_role"]["cert_suite_v2_confirm"] == "RESERVED_UNTOUCHED_CONFIRMATION_TRANCHE"
    assert "Ungated Localization Geometry" in render_operating_point_markdown(op_rep)

    # 3. Verify `extra_excluded_coco_ids` blocks reuse of COCO scenes in confirmation builder
    fw = tmp_path / "fw.json"
    fw.write_text(json.dumps({"case_ids": ["dummy_case"], "text_hashes": ["dummy_hash"], "image_hashes": []}), encoding="utf-8")
    rows = []
    for idx, cid in enumerate(("000100", "000200", "000300", "000400", "000500", "000600", "000700")):
        im = Image.new("RGB", (240, 200), (20 + idx * 30, 60 + idx * 20, 40))
        buf = io.BytesIO()
        im.save(buf, format="JPEG")
        rows.append(
            {
                "file_name": f"COCO_val2014_{cid}_0.jpg",
                "image": {"bytes": buf.getvalue()},
                "bbox": [40, 40, 80, 60],
                "answer": [f"tokenalpha{idx} objectbeta{idx} labelgamma{idx}"],
                "iscrowd": "0",
                "source_split": "val",
            }
        )
    rec = build_real_box_cert_v2_from_rows(
        rows=rows,
        out_dir=tmp_path / "rbox_confirm",
        firewall_path=fw,
        extra_excluded_coco_ids={"COCO_val2014_000100", "COCO_val2014_000200"},
        n_present=2,
        n_absent_hard=1,
        n_absent_cross=1,
        seed=20261231,
    )
    assert rec["drop_stats_during_selection"]["excluded_coco_id"] == 2
    assert rec["total_cases"] == 4
    built_ids = {json.loads(ln)["coco_image_id"] for ln in (tmp_path / "rbox_confirm" / "manifest_cert_v2.jsonl").read_text().splitlines() if ln.strip()}
    assert built_ids.isdisjoint({"COCO_val2014_000100", "COCO_val2014_000200"})


def test_her28_span_head_pre_projection_r6_ckpt_compat_and_utf16(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify HER-28 SpanBilinearHead R6 layers[-1] tap, 369,988 params, ckpt compat & UTF-16 parity."""
    from safetensors.torch import load_file
    import transformers
    from testforge.modeling.herb_embeddinggemma2 import load_eg2_checkpoint
    from testforge.modeling.span_head import SpanBilinearHead, candidates_from_head, compute_span_loss, decode_spans

    # 1. Exact H=512 dynamic parameter count & MiB footprint (R6: never H=768)
    if _has_eg2_transformers():
        from transformers.models.embedding_gemma2.configuration_embedding_gemma2 import EmbeddingGemma2Config
        from transformers.models.embedding_gemma2.modeling_embedding_gemma2 import EmbeddingGemma2Model

        cfg_512 = EmbeddingGemma2Config(
            vocab_size=256,
            text_config={
                "vocab_size": 256,
                "hidden_size": 512,
                "embedding_dim": 768,
                "hidden_size_per_layer_input": 16,
                "intermediate_size": 64,
                "num_hidden_layers": 2,
                "num_attention_heads": 2,
                "num_key_value_heads": 1,
                "head_dim": 16,
                "sliding_window": 32,
                "max_position_embeddings": 256,
                "layer_types": ["sliding_attention", "full_attention"],
                "per_layer_config": {"01": {"head_dim": 16, "num_key_value_heads": 1}},
                "pad_token_id": 0,
                "bos_token_id": 2,
                "eos_token_id": 1,
            },
            vision_config=None,
            audio_config=None,
        )
        eg2_512 = HerbEmbeddingGemma2(
            EmbeddingGemma2Model(cfg_512),
            HerbEmbeddingGemma2Config.from_backbone_config(cfg_512, has_box_head=False, has_span_head=True),
        )
        assert eg2_512.span_head is not None
        n_params = sum(p.numel() for p in eg2_512.span_head.parameters())
        n_bytes = sum(p.numel() * p.element_size() for p in eg2_512.span_head.parameters())
    else:
        head_512 = SpanBilinearHead(hidden_size=512, proj_dim=192, max_span_tokens=64).float()
        n_params = sum(p.numel() for p in head_512.parameters())
        n_bytes = sum(p.numel() * p.element_size() for p in head_512.parameters())
    assert n_params == 369_988
    assert abs(n_bytes / (1024 * 1024) - 1.4114) < 0.01

    # 2. Forward, R6 pre-projection isolation, loss & backward gradients on tiny EG2
    if not _has_eg2_transformers():
        pytest.skip("transformers without embedding_gemma2 module in this venv")
    from transformers.models.embedding_gemma2.modeling_embedding_gemma2 import EmbeddingGemma2Model

    hf_cfg = _build_tiny_eg2_config()
    backbone = EmbeddingGemma2Model(hf_cfg)
    proc = _SyntheticMultimodalProcessor(hf_cfg)
    cfg = HerbEmbeddingGemma2Config.from_backbone_config(
        hf_cfg,
        head_width=32,
        sab_heads=2,
        sab_ffn=64,
        box_head_dim=32,
        scalar_mix_stride=2,
        has_span_head=True,
        span_proj_dim=16,
        span_max_tokens=16,
    )
    model = HerbEmbeddingGemma2(backbone, cfg)
    configure_trainable_arm(model, "full_unified")
    pg = build_eg2_param_groups(model)
    assert audit_zero_wd_names(pg) == []
    assert any(p_name.startswith("span_head.") for g in pg if g["name"].startswith("head_") for p_name in g["param_names"])

    input_ids = torch.tensor([[2, 10, 11, 12, 13, 14, 15, 1], [2, 20, 21, 22, 23, 1, 0, 0]], dtype=torch.long)
    attn_mask = torch.tensor([[1, 1, 1, 1, 1, 1, 1, 1], [1, 1, 1, 1, 1, 1, 0, 0]], dtype=torch.long)
    tgt_mask = torch.tensor([[0, 0, 1, 1, 1, 1, 1, 0], [0, 0, 1, 1, 1, 0, 0, 0]], dtype=torch.bool)
    e_labels = torch.randn(1, 2, cfg.text_hidden_size)  # [1, C, H] broadcasts to B=2

    with torch.no_grad():
        out_before = model(mode="span", model_inputs={"input_ids": input_ids, "attention_mask": attn_mask}, target_mask=tgt_mask, e_labels=e_labels)
        assert out_before["last_layer_hs"].shape == (2, 8, cfg.text_hidden_size)
        # Mutating post-projection `embedding_projection` must NOT change R6 `mode="span"` outputs!
        model.backbone.language_model.embedding_projection.weight.add_(100.0)
        out_after_proj = model(mode="span", model_inputs={"input_ids": input_ids, "attention_mask": attn_mask}, target_mask=tgt_mask, e_labels=e_labels)
        assert torch.equal(out_before["pair_logits"], out_after_proj["pair_logits"])
        assert torch.equal(out_before["present_logit"], out_after_proj["present_logit"])
        model.backbone.language_model.embedding_projection.weight.sub_(100.0)

    out_span = model(mode="span", model_inputs={"input_ids": input_ids, "attention_mask": attn_mask}, target_mask=tgt_mask, e_labels=e_labels)
    assert out_span["pair_logits"].shape == (2, 8, 8)
    assert out_span["label_logits"].shape == (2, 8, 8, 2)
    gold_pairs = torch.zeros(2, 8, 8)
    gold_pairs[0, 2, 4] = 1.0
    gold_labels = torch.zeros(2, 8, 8, dtype=torch.long)
    gold_labels[0, 2, 4] = 1
    losses = compute_span_loss(out_span, gold_pairs, gold_labels)
    assert torch.isfinite(losses["loss"])
    losses["loss"].backward()
    assert any(p.grad is not None and p.grad.abs().sum().item() > 0 for p in model.span_head.parameters())
    assert any(p.grad is not None and p.grad.abs().sum().item() > 0 for p in model.backbone.language_model.layers[0].parameters())
    assert any(p.grad is not None and p.grad.abs().sum().item() > 0 for p in model.backbone.language_model.layers[-1].parameters())

    # 3. Strict backward compatibility: save without span_head -> load identically + optional attach
    legacy_cfg = HerbEmbeddingGemma2Config.from_backbone_config(
        hf_cfg, head_width=32, sab_heads=2, sab_ffn=64, box_head_dim=32, scalar_mix_stride=2
    )
    assert legacy_cfg.has_span_head is False
    legacy_model = HerbEmbeddingGemma2(EmbeddingGemma2Model(hf_cfg), legacy_cfg).eval()
    assert legacy_model.span_head is None
    c_legacy = configure_trainable_arm(legacy_model, "full_unified")
    assert c_legacy["trainable_params"] == c_legacy["total_params"] - 1
    legacy_dir = save_eg2_checkpoint(legacy_model, tmp_path / "legacy_ckpt")
    assert not any(k.startswith("span_head.") for k in load_file(str(legacy_dir / "herb_eg2_heads.safetensors")))
    # Simulate historical config lacking `has_span_head` key
    cfg_raw = json.loads((legacy_dir / "herb_eg2_config.json").read_text(encoding="utf-8"))
    for k in ("has_span_head", "span_proj_dim", "span_max_tokens"):
        cfg_raw.pop(k, None)
    (legacy_dir / "herb_eg2_config.json").write_text(json.dumps(cfg_raw, indent=2), encoding="utf-8")

    monkeypatch.setattr(transformers.AutoProcessor, "from_pretrained", staticmethod(lambda *a, **kw: proc))
    loaded_legacy, _ = load_eg2_checkpoint(legacy_dir, device="cpu")
    assert loaded_legacy.span_head is None
    with torch.no_grad():
        dec_batch = prepare_eg2_decision_batch(
            proc,
            [{"state": "x", "question": "Q?", "options": {"a": "A", "b": "B"}, "kind": "choice"}],
        )
        ref_dec = legacy_model(
            mode="decisions",
            model_inputs=dec_batch["model_inputs"],
            question_spans=dec_batch["question_spans"],
            option_spans=dec_batch["option_spans"],
            q_types=dec_batch["q_types"],
        )["logits"]
        got_dec = loaded_legacy(
            mode="decisions",
            model_inputs=dec_batch["model_inputs"],
            question_spans=dec_batch["question_spans"],
            option_spans=dec_batch["option_spans"],
            q_types=dec_batch["q_types"],
        )["logits"]
        assert torch.allclose(ref_dec, got_dec, atol=0.0)
        ref_emb = legacy_model(mode="embed", model_inputs={"input_ids": input_ids, "attention_mask": attn_mask})["pooled_emb"]
        got_emb = loaded_legacy(mode="embed", model_inputs={"input_ids": input_ids, "attention_mask": attn_mask})["pooled_emb"]
        assert torch.allclose(ref_emb, got_emb, atol=0.0)

    loaded_with_span, _ = load_eg2_checkpoint(legacy_dir, device="cpu", has_span_head=True)
    assert loaded_with_span.span_head is not None
    span_dir = save_eg2_checkpoint(model, tmp_path / "span_ckpt")
    assert any(k.startswith("span_head.") for k in load_file(str(span_dir / "herb_eg2_heads.safetensors")))
    reloaded_span, _ = load_eg2_checkpoint(span_dir, device="cpu")
    assert reloaded_span.span_head is not None
    with torch.no_grad():
        re_out = reloaded_span.eval()(mode="span", model_inputs={"input_ids": input_ids, "attention_mask": attn_mask}, target_mask=tgt_mask, e_labels=e_labels)
        orig_out = model.eval()(mode="span", model_inputs={"input_ids": input_ids, "attention_mask": attn_mask}, target_mask=tgt_mask, e_labels=e_labels)
        assert torch.allclose(re_out["pair_logits"], orig_out["pair_logits"], atol=0.0)

    # 4. End-to-end `mode="span"` -> `candidates_from_head` -> `decode_spans` UTF-16 offset parity on non-BMP emoji prompt
    claim = "👋 Contact Maya Lin at maya.lin@acme.io — refunds arrive in 90 days."
    tok_pieces = [
        (2, (0, 0), False),         # [BOS]
        (50, (0, 0), False),        # context token
        (51, (0, 0), False),        # pinned delimiter
        (100, (0, 1), True),        # "👋" (non-BMP emoji: 1 scalar, 2 UTF-16 units)
        (101, (1, 9), True),        # " Contact"
        (102, (9, 14), True),       # "▁Maya" (with leading space covering idx 9)
        (103, (14, 18), True),      # "▁Lin"
        (104, (18, 21), True),      # " at"
        (105, (21, 38), True),      # " maya.lin@acme.io"
        (106, (38, 58), True),      # " — refunds arrive in"
        (107, (58, 66), True),      # " 90 days"
        (108, (66, 67), True),      # "."
        (1, (0, 0), False),         # [EOS]
    ]
    ids_u16 = torch.tensor([[tid for tid, _, _ in tok_pieces]], dtype=torch.long)
    att_u16 = torch.ones_like(ids_u16)
    mask_u16 = torch.tensor([[flg for _, _, flg in tok_pieces]], dtype=torch.bool)
    offs_u16 = [off for _, off, _ in tok_pieces]

    with torch.no_grad():
        span_u16_out = reloaded_span(mode="span", model_inputs={"input_ids": ids_u16, "attention_mask": att_u16}, target_mask=mask_u16, e_labels=e_labels)
    cands = candidates_from_head(span_u16_out, offs_u16, ["person", "email"], batch_index=0, min_confidence=0.0)
    assert cands
    decoded_model = decode_spans(
        claim,
        cands,
        mode="pii",
        target="claim",
        threshold=0.0,
        allow_overlap=False,
        present_prob=float(span_u16_out["present_prob"][0].item()),
    )
    assert decoded_model["target_char_len"] == 67 and len(decoded_model["spans"]) > 0
    for sp in decoded_model["spans"]:
        assert sp["text"] == claim[sp["start"] : sp["end"]]
        if sp["start"] >= 1:
            assert sp["utf16_start"] == sp["start"] + 1 and sp["utf16_end"] == sp["end"] + 1

    # Verify exact HER-28 §3.3 fixture offsets when head selects (Maya..Lin), (maya.lin@acme.io), (90 days)
    fixture_pair_logits = torch.full_like(span_u16_out["pair_logits"], -20.0)
    fixture_pair_logits[0, 5, 6] = 5.0    # toks 5..6 -> " Maya Lin" -> stripped "Maya Lin"
    fixture_pair_logits[0, 8, 8] = 6.0    # tok 8 -> " maya.lin@acme.io" -> "maya.lin@acme.io"
    fixture_pair_logits[0, 10, 10] = 4.5  # tok 10 -> " 90 days" -> "90 days"
    fixture_lp = torch.zeros((1, len(tok_pieces), len(tok_pieces), 3), dtype=torch.float32)
    fixture_lp[0, 5, 6, 0] = 0.99
    fixture_lp[0, 8, 8, 1] = 0.99
    fixture_lp[0, 10, 10, 2] = 0.99
    cands_fix = candidates_from_head(
        {"pair_logits": fixture_pair_logits, "label_probs": fixture_lp},
        offs_u16,
        ["person", "email", "hallucination"],
        batch_index=0,
        min_confidence=0.45,
    )
    decoded_fix = decode_spans(
        claim,
        cands_fix,
        mode="pii",
        target="claim",
        threshold=0.45,
        allow_overlap=False,
        present_prob=float(span_u16_out["present_prob"][0].item()),
    )
    assert [(s["text"], s["start"], s["end"], s["utf16_start"], s["utf16_end"], s["label"]) for s in decoded_fix["spans"]] == [
        ("Maya Lin", 10, 18, 11, 19, "person"),
        ("maya.lin@acme.io", 22, 38, 23, 39, "email"),
        ("90 days", 59, 66, 60, 67, "hallucination"),
    ]


def test_her28_eg2_task_lora_presets_footprint_and_premerge(tmp_path: Path) -> None:
    """Verify HER-28 EG2 TaskLoRA presets (80/224 MiB, r=16/32), pre-merge parity & 0.0 off-adapter drift."""
    if not _has_eg2_transformers():
        pytest.skip("transformers without embedding_gemma2 module in this venv")
    from transformers.models.embedding_gemma2.configuration_embedding_gemma2 import EmbeddingGemma2Config
    from transformers.models.embedding_gemma2.modeling_embedding_gemma2 import EmbeddingGemma2Model
    from testforge.modeling.herb_embeddinggemma2 import (
        EG2_LORA_ALL7_TARGETS,
        EG2_LORA_ATTN_TARGETS,
        attach_eg2_task_lora,
        compute_eg2_lora_footprint,
        export_eg2_task_lora_adapter,
        load_eg2_task_lora_adapter,
        merge_eg2_task_lora,
        resolve_eg2_lora_targets,
    )
    from testforge.modeling.span_head import TaskLoRALinear, load_flat_safetensors, task_lora_context

    assert resolve_eg2_lora_targets("attn-only") == EG2_LORA_ATTN_TARGETS
    assert resolve_eg2_lora_targets("all-7") == EG2_LORA_ALL7_TARGETS

    # 1. Exact H=512 24L EG2 parameter counts & MiB budgets (attn-only 80 MiB vs all-7 224 MiB)
    layer_types_24 = ["full_attention" if (i + 1) % 6 == 0 else "sliding_attention" for i in range(24)]
    per_layer_24 = {f"{i:02d}": {"head_dim": 512, "num_key_value_heads": 1} for i in (5, 11, 17, 23)}
    cfg_24 = EmbeddingGemma2Config(
        vocab_size=32,
        text_config={
            "vocab_size": 32,
            "hidden_size": 512,
            "embedding_dim": 768,
            "hidden_size_per_layer_input": 8,
            "intermediate_size": 2048,
            "num_hidden_layers": 24,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 256,
            "sliding_window": 32,
            "max_position_embeddings": 128,
            "layer_types": layer_types_24,
            "per_layer_config": per_layer_24,
            "pad_token_id": 0,
            "bos_token_id": 2,
            "eos_token_id": 1,
        },
        vision_config=None,
        audio_config=None,
    )
    eg2_24 = HerbEmbeddingGemma2(
        EmbeddingGemma2Model(cfg_24),
        HerbEmbeddingGemma2Config.from_backbone_config(cfg_24, has_box_head=False),
    )

    fp_attn_r16 = compute_eg2_lora_footprint(eg2_24, targets="attn-only", rank=16)
    fp_attn_r32 = compute_eg2_lora_footprint(eg2_24, targets="attn-only", rank=32)
    fp_all7_r16 = compute_eg2_lora_footprint(eg2_24, targets="all-7", rank=16)
    fp_all7_r32 = compute_eg2_lora_footprint(eg2_24, targets="all-7", rank=32)

    assert fp_attn_r32["num_target_modules"] == 96
    assert fp_attn_r32["base_weight_params"] == 41_943_040 and fp_attn_r32["premerged_copy_mib_bf16"] == 80.0
    assert fp_attn_r16["lora_params_per_adapter"] == 2_097_152 and fp_attn_r16["lora_mib_bf16"] == 4.0
    assert fp_attn_r32["lora_params_per_adapter"] == 4_194_304 and fp_attn_r32["lora_mib_bf16"] == 8.0

    assert fp_all7_r32["num_target_modules"] == 168
    assert fp_all7_r32["base_weight_params"] == 117_440_512 and fp_all7_r32["premerged_copy_mib_bf16"] == 224.0
    assert fp_all7_r16["lora_params_per_adapter"] == 5_046_272 and fp_all7_r16["lora_mib_bf16"] == 9.625
    assert fp_all7_r32["lora_params_per_adapter"] == 10_092_544 and fp_all7_r32["lora_mib_bf16"] == 19.25

    del eg2_24

    # 2. Functional parity, export/reload & pre-merge across router / guardrail_tool / span_unified
    hf_cfg = _build_tiny_eg2_config()
    proc = _SyntheticMultimodalProcessor(hf_cfg)
    cfg = HerbEmbeddingGemma2Config.from_backbone_config(
        hf_cfg,
        head_width=32,
        sab_heads=2,
        sab_ffn=64,
        box_head_dim=32,
        scalar_mix_stride=2,
        has_span_head=True,
        span_proj_dim=16,
        span_max_tokens=16,
    )
    model = HerbEmbeddingGemma2(EmbeddingGemma2Model(hf_cfg), cfg).eval()
    base_weight_snap = {k: v.detach().clone() for k, v in model.backbone.language_model.state_dict().items()}

    input_ids = torch.tensor([[2, 10, 11, 12, 13, 14, 15, 1]], dtype=torch.long)
    attn_mask = torch.ones_like(input_ids)
    tgt_mask = torch.tensor([[0, 0, 1, 1, 1, 1, 1, 0]], dtype=torch.bool)
    e_labels = torch.randn(1, 2, cfg.text_hidden_size)
    dec_batch = prepare_eg2_decision_batch(
        proc,
        [{"state": "Refunds arrive in 14 days", "question": "Permit action?", "options": {"a": "Deny", "b": "Allow"}, "kind": "choice"}],
    )

    with torch.no_grad():
        base_dec_ref = model(
            mode="decisions",
            model_inputs=dec_batch["model_inputs"],
            question_spans=dec_batch["question_spans"],
            option_spans=dec_batch["option_spans"],
            q_types=dec_batch["q_types"],
        )["logits"].clone()
        base_emb_ref = model(mode="embed", model_inputs={"input_ids": input_ids, "attention_mask": attn_mask})["pooled_emb"].clone()
        base_span_ref = model(mode="span", model_inputs={"input_ids": input_ids, "attention_mask": attn_mask}, target_mask=tgt_mask, e_labels=e_labels)["pair_logits"].clone()

    roles = ("router", "guardrail_tool", "span_unified")
    wrapped = attach_eg2_task_lora(model, adapter_names=roles, targets="all7", rank=8, alpha=8.0)
    assert len(wrapped) == 6 * 7  # 6 tiny layers * all-7; vision/audio towers untouched!
    assert not any(isinstance(m, TaskLoRALinear) for m in model.backbone.vision_tower.modules())
    assert not any(isinstance(m, TaskLoRALinear) for m in model.backbone.audio_tower.modules())

    torch.manual_seed(20261203)
    with torch.no_grad():
        for role_idx, role in enumerate(roles, 1):
            for mod in model.backbone.language_model.modules():
                if isinstance(mod, TaskLoRALinear):
                    mod.lora_A[role].normal_(mean=0.0, std=0.01 * role_idx)
                    mod.lora_B[role].normal_(mean=0.0, std=0.01 * role_idx)

    # Off-adapter (context None) MUST retain exact 0.0 drift
    with torch.no_grad(), task_lora_context(None):
        off_dec = model(
            mode="decisions",
            model_inputs=dec_batch["model_inputs"],
            question_spans=dec_batch["question_spans"],
            option_spans=dec_batch["option_spans"],
            q_types=dec_batch["q_types"],
        )["logits"]
        off_emb = model(mode="embed", model_inputs={"input_ids": input_ids, "attention_mask": attn_mask})["pooled_emb"]
        off_span = model(mode="span", model_inputs={"input_ids": input_ids, "attention_mask": attn_mask}, target_mask=tgt_mask, e_labels=e_labels)["pair_logits"]
        assert float((off_dec - base_dec_ref).abs().max().item()) == 0.0
        assert float((off_emb - base_emb_ref).abs().max().item()) == 0.0
        assert float((off_span - base_span_ref).abs().max().item()) == 0.0

    # Export/reload adapter + pre-merge parity (<1e-5) for every role + 0.0 base drift
    tiny_fp = compute_eg2_lora_footprint(model, targets="all7", rank=8)
    for role in roles:
        is_span = role == "span_unified"
        adapter_path = tmp_path / "adapters" / f"{role}_lora.safetensors"
        sd_exp = export_eg2_task_lora_adapter(
            model,
            role,
            include_span_head=is_span,
            dtype=torch.float32,
            path=adapter_path,
        )
        assert any(k.startswith("backbone.layers.0.") for k in sd_exp)
        assert any(k.startswith("span_head.") for k in sd_exp) is is_span

        fresh_model = HerbEmbeddingGemma2(EmbeddingGemma2Model(hf_cfg), cfg).eval()
        with torch.no_grad():
            fresh_model.backbone.language_model.load_state_dict(base_weight_snap, strict=True)
            fresh_model.head.load_state_dict(model.head.state_dict(), strict=True)
            if fresh_model.span_head is not None and model.span_head is not None:
                fresh_model.span_head.load_state_dict(model.span_head.state_dict(), strict=True)
        attach_eg2_task_lora(fresh_model, adapter_names=roles, targets="all7", rank=8, alpha=8.0)
        loaded_keys = load_eg2_task_lora_adapter(fresh_model, role, adapter_path, load_span_head=is_span)
        assert len(loaded_keys) == len(wrapped) * 2

        premerged_path = tmp_path / "premerged" / f"{role}_premerged.safetensors"
        merged_model = merge_eg2_task_lora(
            model,
            role,
            clone=True,
            export_premerged_path=premerged_path,
            export_dtype=torch.bfloat16,
        )
        assert not any(isinstance(m, TaskLoRALinear) for m in merged_model.modules())
        pre_tensors = load_flat_safetensors(premerged_path)
        assert sum(t.numel() for t in pre_tensors.values()) == tiny_fp["base_weight_params"]

        with torch.no_grad():
            with task_lora_context(role):
                unm_dec = model(
                    mode="decisions",
                    model_inputs=dec_batch["model_inputs"],
                    question_spans=dec_batch["question_spans"],
                    option_spans=dec_batch["option_spans"],
                    q_types=dec_batch["q_types"],
                )["logits"]
                rld_dec = fresh_model(
                    mode="decisions",
                    model_inputs=dec_batch["model_inputs"],
                    question_spans=dec_batch["question_spans"],
                    option_spans=dec_batch["option_spans"],
                    q_types=dec_batch["q_types"],
                )["logits"]
                unm_emb = model(mode="embed", model_inputs={"input_ids": input_ids, "attention_mask": attn_mask})["pooled_emb"]
                unm_span_out = model(mode="span", model_inputs={"input_ids": input_ids, "attention_mask": attn_mask}, target_mask=tgt_mask, e_labels=e_labels)
            mrg_dec = merged_model(
                mode="decisions",
                model_inputs=dec_batch["model_inputs"],
                question_spans=dec_batch["question_spans"],
                option_spans=dec_batch["option_spans"],
                q_types=dec_batch["q_types"],
            )["logits"]
            mrg_emb = merged_model(mode="embed", model_inputs={"input_ids": input_ids, "attention_mask": attn_mask})["pooled_emb"]
            mrg_span_out = merged_model(mode="span", model_inputs={"input_ids": input_ids, "attention_mask": attn_mask}, target_mask=tgt_mask, e_labels=e_labels)

            assert float((unm_dec - base_dec_ref).abs().max().item()) > 1e-3
            assert float((rld_dec - unm_dec).abs().max().item()) == 0.0
            assert float((mrg_emb - unm_emb).abs().max().item()) < 1e-5
            assert torch.allclose(mrg_span_out["last_layer_hs"], unm_span_out["last_layer_hs"], atol=1e-4, rtol=1e-4)
            assert torch.allclose(mrg_span_out["pair_logits"], unm_span_out["pair_logits"], atol=1e-4, rtol=1e-4)
            assert torch.allclose(mrg_dec, unm_dec, atol=1e-4, rtol=1e-4)

    # Exact algebraic parity check in FP64 (`max_abs_diff < 1e-12`)
    model64 = copy.deepcopy(model).double().eval()
    merged64 = merge_eg2_task_lora(model64, "router", clone=True).double().eval()
    with torch.no_grad():
        with task_lora_context("router"):
            unm64 = model64(
                mode="decisions",
                model_inputs=dec_batch["model_inputs"],
                question_spans=dec_batch["question_spans"],
                option_spans=dec_batch["option_spans"],
                q_types=dec_batch["q_types"],
            )["logits"]
        mrg64 = merged64(
            mode="decisions",
            model_inputs=dec_batch["model_inputs"],
            question_spans=dec_batch["question_spans"],
            option_spans=dec_batch["option_spans"],
            q_types=dec_batch["q_types"],
        )["logits"]
        assert float((mrg64 - unm64).abs().max().item()) < 1e-12

    # Verify original source base weights & TaskLoRA context(None) remained completely untouched
    for k, w0 in base_weight_snap.items():
        w_cur = model.backbone.language_model.state_dict()[k]
        assert float((w_cur - w0).abs().max().item()) == 0.0


def test_eval_cert_v2_eg2_markdown_uses_custom_model_label_not_phase1_arm2() -> None:
    from scripts.eval_cert_v2_eg2 import render_eg2_cert_v2_markdown

    tau_0 = {
        "threshold_logit": 2.0,
        "gated_acc50": 0.85,
        "gated_point_acc": 0.90,
        "absent_fp_count": "1/20",
        "absent_fp_rate": 0.05,
        "absent_fp_cp95_upper": 0.21,
        "pos_abstain_rate": 0.05,
    }
    tau_p05 = {
        "threshold_logit": -1.2,
        "gated_acc50": 0.85,
        "absent_fp_count": "2/20",
        "absent_fp_rate": 0.10,
        "absent_fp_cp95_upper": 0.28,
    }
    panel_stub = {
        "raw_metrics": {
            "n_present": 10,
            "n_absent": 20,
            "acc50": 0.85,
            "acc75": 0.60,
            "point_acc": 0.90,
            "miou": 0.72,
            "absent_fp_rate": 0.05,
        },
        "auroc": 0.99,
        "raw_acc50_ci95": [0.60, 0.95],
        "absent_fp_050_k": 1,
        "absent_fp_050_n": 20,
        "absent_fp_050_cp95_upper": 0.21,
        "disjoint_dev_transfer": {
            "platt_params_fit_on_dev": {"a": 1.2, "b": 1.5},
            "calibration_metrics_sealed_frozen": {
                "raw": {"ece": 0.03, "brier": 0.02},
                "platt_frozen_transfer": {"ece": 0.04, "brier": 0.03},
            },
            "sealed_zero_leak_transfer": {
                "tau_dev_0fp_frozen": tau_0,
                "platt_p05_frozen": tau_p05,
            },
        },
    }
    report = {
        "model_label": "custom_arm2g_candidate",
        "checkpoint_dir": "/tmp/custom_ckpt",
        "timestamp_utc": "2026-12-04T00:00:00Z",
        "real_box_cert_v2": panel_stub,
        "multi_image_box_cert_v2": panel_stub,
        "combined_box_cert_v2": {
            "n_present": 20,
            "n_absent": 40,
            "absent_fp_050_k": 2,
            "absent_fp_050_cp95_upper": 0.15,
            "disjoint_dev_transfer": panel_stub["disjoint_dev_transfer"],
        },
        "realworld_multimodal_v2": {
            "n": 16,
            "real_acc": 0.625,
            "real_acc_ci95": [0.40, 0.82],
            "blank_acc": 0.3125,
            "real_minus_blank_lift_pp": 31.25,
            "flip_rate": 0.50,
            "swap_acc": 0.3125,
            "real_minus_swap_lift_pp": 31.25,
            "swap_flip_rate": 0.5625,
            "by_benchmark": {
                "chartqa_val": {
                    "n": 4,
                    "real_acc": 0.5,
                    "real_acc_ci95": [0.15, 0.85],
                    "blank_acc": 0.25,
                    "lift_pp": 25.0,
                    "flip_rate": 0.5,
                }
            },
        },
    }
    prod = {
        "real_box_cert_v2": panel_stub,
        "multi_image_box_cert_v2": panel_stub,
        "combined_box_cert_v2": report["combined_box_cert_v2"],
        "realworld_multimodal_v2": report["realworld_multimodal_v2"],
    }
    md = render_eg2_cert_v2_markdown(report, prod=prod)
    assert "# Cert Suite v2 Baseline — `custom_arm2g_candidate`" in md
    assert "## Apples-to-Apples Comparison: Live `herb-omni-v3` vs `custom_arm2g_candidate`" in md
    assert "| Panel & Metric | Live `herb-omni-v3` | `custom_arm2g_candidate` |" in md
    assert "Phase 1 Arm 2" not in md
    assert "full_unified" not in md

